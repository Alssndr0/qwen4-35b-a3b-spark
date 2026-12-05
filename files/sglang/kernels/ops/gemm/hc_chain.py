# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/kernels/ops/gemm/hc_chain.py; see PATCHES.md.
"""Campaign kernels (qwen4-35b-spark, patch hcchain-v3 = v2 + out_r arguments for the serve; v1 history below): the hyper-connection chain for decode-size batches.

Stock decode chain per sublayer (hidden 2048 on sm_121, where the upstream gate-stream path is off):
  hc_combine (one CTA per row, gate GEMV + residual update) -> grouped_gemma_rmsnorm -> _hc_mix_persistent_kernel
  (zero-init + grid barrier, split-K down projection with fp32 atomics, grid barrier, up projection + gate + mean).
This module replaces it with two kernels:
  hc_mix2: one persistent CTA per SM.
    - Prefetches its own w_down tile and its phase-2 w_up rows into L2 first (PDL: before griddepcontrol.wait, so the
      weight stream can start while the previous kernel still runs).
    - Phase 1: split-K down projection, one (n-block, k-range) tile per CTA, plain stores of partials (deterministic,
      no zero-init). It also computes the combine gate partials (block_inject_weight, 4 x 8192) of this sublayer.
    - One grid barrier, then the up projection reads w_up from L2.
  hc_combine_norm2: one CTA per (row, branch): residual += 2 sigmoid(gate / hc) * block_output, then the next
    sublayer's grouped Gemma RMSNorm on the BF16 result (same rounding points as stock: combine in fp32 -> bf16,
    norm from the bf16 values in fp32 -> bf16).
Summation orders differ from stock (class T); the chain is bitwise deterministic run to run.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROWS = 16  # padded row count (tl.dot needs >= 16); rows <= 16 only
_BLOCK_N = 32
_BLOCK_K = 128
_BLOCK_J = 16


@triton.jit
def _prefetch_l2(ptrs, LAST: tl.constexpr):
    if LAST:
        tl.inline_asm_elementwise(
            "prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1
        )
    else:
        tl.inline_asm_elementwise(
            "prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _prefetch_up(w_up_ptr, pid, num_ctas, HS: tl.constexpr, HC: tl.constexpr, LOWRANK: tl.constexpr,
                 BLOCK_J: tl.constexpr, J_BLOCKS: tl.constexpr, LAST: tl.constexpr):
    offs_g = tl.arange(0, HC)
    offs_jj = tl.arange(0, BLOCK_J)
    offs_rl = tl.arange(0, LOWRANK // 64) * 64
    for jb in range(pid, J_BLOCKS, num_ctas):
        rows = tl.reshape(offs_g[:, None] * HS + jb * BLOCK_J + offs_jj[None, :], (HC * BLOCK_J,))
        _prefetch_l2(w_up_ptr + rows[:, None] * LOWRANK + offs_rl[None, :], LAST)


@triton.jit
def _up_block(jb, w, tb, x_ptr, out_ptr, offs_m, mask_m, inv_hc, K: tl.constexpr, HS: tl.constexpr,
              HC: tl.constexpr, ROWS: tl.constexpr, BLOCK_J: tl.constexpr):
    offs_g2 = tl.arange(0, HC)
    j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    accu = tl.dot(tb, tl.trans(w))
    gate = tl.sigmoid(tl.reshape(accu, (ROWS, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr + offs_m[:, None, None] * K + offs_g2[None, :, None] * HS + j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    o = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(out_ptr + offs_m[:, None] * HS + j[None, :], o.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _hc_mix2_kernel(
    x_ptr,  # [rows, K] bf16, normed hyper input
    w_down_ptr,  # [LOWRANK, K]
    w_up_ptr,  # [HC * HS, LOWRANK]
    w_inj_ptr,  # [HC, K] or dummy
    part_ptr,  # [KS, ROWS, LOWRANK] fp32 scratch
    gate_ptr,  # [KS, ROWS, HC] fp32 out (gate partials)
    out_ptr,  # [rows, HS]
    counters_ptr,  # [2] int32: barrier, exit ticket
    num_rows,
    num_ctas,
    KS,
    inv_hc,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    HAS_GATE: tl.constexpr,
    PF_DOWN: tl.constexpr,
    PF_UP: tl.constexpr,
    PF_LAST: tl.constexpr,
    PHASES: tl.constexpr,
    PRELOAD: tl.constexpr,
    PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    NB: tl.constexpr = LOWRANK // BLOCK_N
    KU: tl.constexpr = K // BLOCK_K
    J_BLOCKS: tl.constexpr = HS // BLOCK_J
    nb = pid % NB
    s = pid // NB
    u0 = s * KU // KS
    u1 = (s + 1) * KU // KS
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    if PF_DOWN:
        # this CTA's w_down tile: BLOCK_N rows x [u0, u1) units, 128-byte lines (64 bf16)
        offs_l = tl.arange(0, BLOCK_K // 64) * 64
        for u in range(u0, u1):
            _prefetch_l2(w_down_ptr + offs_n[:, None] * K + (u * BLOCK_K + offs_l)[None, :], PF_LAST)
    if PF_UP == 1:
        _prefetch_up(w_up_ptr, pid, num_ctas, HS, HC, LOWRANK, BLOCK_J, J_BLOCKS, PF_LAST)
    offs_r = tl.arange(0, LOWRANK)
    offs_g2 = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    if PRELOAD:
        # this CTA's first phase-2 w_up block, held in registers across phase 1 (pid < J_BLOCKS always)
        gj0 = tl.reshape(offs_g2[:, None] * HS + pid * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
        w0 = tl.load(w_up_ptr + gj0[:, None] * LOWRANK + offs_r[None, :])

    if PDL:
        tl.extra.cuda.gdc_wait()

    # phase 1: down projection partial over k units [u0, u1)
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    gacc = tl.zeros((ROWS,), dtype=tl.float32)
    gate_col = nb < HC  # CTAs of n-blocks 0..HC-1 also take gate column nb (masked off elsewhere: no loads)
    for u in range(u0, u1):
        k = u * BLOCK_K + offs_k
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(w_down_ptr + offs_n[:, None] * K + k[None, :])
        acc = tl.dot(xt, tl.trans(w), acc)
        if HAS_GATE:
            wi = tl.load(w_inj_ptr + nb * K + k, mask=gate_col & (k < K), other=0.0).to(tl.float32)
            gacc += tl.sum(xt.to(tl.float32) * wi[None, :], axis=1)
    tl.store(part_ptr + s * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :], acc, mask=mask_m[:, None])
    if HAS_GATE:
        tl.store(gate_ptr + s * ROWS * HC + offs_m * HC + nb, gacc, mask=mask_m & gate_col)
    if PF_UP == 2:
        _prefetch_up(w_up_ptr, pid, num_ctas, HS, HC, LOWRANK, BLOCK_J, J_BLOCKS, PF_LAST)
    if PHASES == 1:
        return

    # grid barrier (all CTAs resident: one per SM)
    tl.debug_barrier()
    tl.atomic_add(counters_ptr + 0, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counters_ptr + 0, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass
    tl.debug_barrier()

    # phase 2: t = silu(sum_s partials / hc) in bf16, then gate = sigmoid(t @ w_up^T), out = mean_g gate * x
    t = tl.zeros((ROWS, LOWRANK), dtype=tl.float32)
    for si in range(0, KS):
        t += tl.load(
            part_ptr + si * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_r[None, :],
            mask=mask_m[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
    a = t * inv_hc
    tb = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
    jstart = pid
    if PRELOAD:
        _up_block(pid, w0, tb, x_ptr, out_ptr, offs_m, mask_m, inv_hc, K, HS, HC, ROWS, BLOCK_J)
        jstart = pid + num_ctas
    for jb in range(jstart, J_BLOCKS, num_ctas):
        gj = tl.reshape(offs_g2[:, None] * HS + jb * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
        w = tl.load(w_up_ptr + gj[:, None] * LOWRANK + offs_r[None, :])
        _up_block(jb, w, tb, x_ptr, out_ptr, offs_m, mask_m, inv_hc, K, HS, HC, ROWS, BLOCK_J)

    ticket = tl.atomic_add(counters_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)


@triton.jit
def _hc_combine_norm2_kernel(
    y_ptr,  # [rows, HS] block output
    r_ptr,  # [rows, HC * HS] residual streams
    gate_ptr,  # [KS, ROWS, HC] fp32 gate partials
    w_ptr,  # [HC * HS] next norm weight (or dummy)
    out_r_ptr,  # [rows, HC * HS]
    out_n_ptr,  # [rows, HC * HS] (or dummy)
    KS,
    inv_hc,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    ROWS: tl.constexpr,
    KSP: tl.constexpr,
    DO_NORM: tl.constexpr,
    PDL: tl.constexpr,
):
    m = tl.program_id(0)
    g = tl.program_id(1)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offs_s = tl.arange(0, KSP)
    gp = tl.load(gate_ptr + offs_s * ROWS * HC + m * HC + g, mask=offs_s < KS, other=0.0)
    tot = tl.sum(gp, axis=0)
    a = 2.0 / (1.0 + tl.exp(-tot * inv_hc))
    offs = tl.arange(0, HS)
    base = m * HC * HS + g * HS
    r = tl.load(r_ptr + base + offs).to(tl.float32)
    y = tl.load(y_ptr + m * HS + offs).to(tl.float32)
    rn = (r + a * y).to(out_r_ptr.dtype.element_ty)
    tl.store(out_r_ptr + base + offs, rn)
    if DO_NORM:
        x = rn.to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        nf = tl.math.rsqrt(ss / HS + eps)
        w = tl.load(w_ptr + g * HS + offs).to(tl.float32)
        tl.store(out_n_ptr + base + offs, (x * nf * (1.0 + w)).to(out_n_ptr.dtype.element_ty))


_state = {}


def _bufs(device: torch.device, lowrank: int, ks: int):
    key = (device, lowrank, ks)
    st = _state.get(key)
    if st is None:
        st = (
            torch.empty((ks, _ROWS, lowrank), dtype=torch.float32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
        )
        _state[key] = st
    return st


def _grid_ctas(device: torch.device, lowrank: int) -> tuple[int, int]:
    nsm = torch.cuda.get_device_properties(device).multi_processor_count
    nb = lowrank // _BLOCK_N
    ks = max(1, nsm // nb)
    return nb * ks, ks


def supported(x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= _ROWS
        and x.dtype == torch.bfloat16
        and w_down.dtype == x.dtype
        and w_up.dtype == x.dtype
        and x.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and x.shape[1] == hc * hs
        and x.shape[1] % _BLOCK_K == 0
        and w_down.shape[0] % _BLOCK_N == 0
        and w_down.shape[0] % 64 == 0
        and hs % _BLOCK_J == 0
        and hs & (hs - 1) == 0
    )


def hc_mix2(x, w_down, w_up, w_inj, hc: int, hs: int, pf_down: int = 0, pf_up: int = 0, pf_last: int = 0,
            pdl: bool = False, phases: int = 3, preload: bool = False, num_warps: int = 8, num_stages: int = 3,
            block_j: int = _BLOCK_J, block_k: int = _BLOCK_K):
    """mixed [rows, hs] and gate partials [KS, 16, hc] fp32 (None without w_inj)."""
    rows, k = x.shape
    lowrank = w_down.shape[0]
    num_ctas, ks = _grid_ctas(x.device, lowrank)
    part, counters = _bufs(x.device, lowrank, ks)
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    has_gate = w_inj is not None
    gate = torch.empty((ks, _ROWS, hc), dtype=torch.float32, device=x.device) if has_gate else part
    _hc_mix2_kernel[(num_ctas,)](
        x, w_down, w_up, w_inj if has_gate else w_down, part, gate, out, counters,
        rows, num_ctas, ks, 1.0 / hc,
        K=k, LOWRANK=lowrank, HS=hs, HC=hc, ROWS=_ROWS, BLOCK_N=_BLOCK_N, BLOCK_K=block_k, BLOCK_J=block_j,
        HAS_GATE=has_gate, PF_DOWN=pf_down, PF_UP=pf_up, PF_LAST=pf_last, PHASES=phases, PRELOAD=preload, PDL=pdl,
        num_warps=num_warps, num_stages=num_stages,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out, (gate if has_gate else None)


def hc_combine_norm2(y, residual, gate, norm_weight, eps: float, hc: int, hs: int, pdl: bool = False, out_r=None):
    """(combined residual, next normed input or None)."""
    rows = residual.shape[0]
    ks = gate.shape[0]
    if out_r is None:
        out_r = torch.empty_like(residual)
    do_norm = norm_weight is not None
    out_n = torch.empty_like(residual) if do_norm else out_r
    _hc_combine_norm2_kernel[(rows, hc)](
        y, residual, gate, norm_weight if do_norm else residual, out_r, out_n,
        ks, 1.0 / hc, eps,
        HS=hs, HC=hc, ROWS=_ROWS, KSP=triton.next_power_of_2(ks), DO_NORM=do_norm, PDL=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out_r, (out_n if do_norm else None)


# ---------------------------------------------------------------------------------------------------------------
# Design B (hc_mix3): two kernels, no grid barrier. K1 = down projection + gate GEMV over (n-block, k-split) tiles;
# the last CTA of each n-block (atomic ticket) sums the KS partials in a fixed order and writes t = silu(sum / hc)
# in BF16 (deterministic). K2 = up projection + gate + mean over j-blocks; its w_up block is loaded before the PDL
# wait. Optional: K1 prefetches a share of w_up into L2 (PF_UP) so K2's loads hit L2.
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _hc_down3_kernel(
    x_ptr, w_down_ptr, w_inj_ptr, w_up_ptr, part_ptr, gpart_ptr, t_ptr, gate_ptr, cnt_ptr,
    num_rows, inv_hc,
    K: tl.constexpr, LOWRANK: tl.constexpr, HC: tl.constexpr, HS: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr, KS: tl.constexpr, HAS_GATE: tl.constexpr, PF_UP: tl.constexpr, PDL: tl.constexpr,
    EARLY_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KR: tl.constexpr = K // KS
    NB: tl.constexpr = LOWRANK // BLOCK_N
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_s * KR + tl.arange(0, KR)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    gate_col = pid_n < HC
    if EARLY_W:
        w = tl.load(w_down_ptr + offs_n[:, None] * K + offs_k[None, :])
        if HAS_GATE:
            wi = tl.load(w_inj_ptr + pid_n * K + offs_k, mask=gate_col & (offs_k < K), other=0.0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    if not EARLY_W:
        w = tl.load(w_down_ptr + offs_n[:, None] * K + offs_k[None, :])
        if HAS_GATE:
            wi = tl.load(w_inj_ptr + pid_n * K + offs_k, mask=gate_col & (offs_k < K), other=0.0)
    xt = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
    acc = tl.dot(xt, tl.trans(w))
    tl.store(part_ptr + pid_s * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :], acc,
             mask=mask_m[:, None])
    if HAS_GATE:
        gsum = tl.sum(xt.to(tl.float32) * wi.to(tl.float32)[None, :], axis=1)
        tl.store(gpart_ptr + pid_s * ROWS * HC + offs_m * HC + pid_n, gsum, mask=mask_m & gate_col)
    if PF_UP:
        # this CTA's share of w_up rows: (HC * HS) / (NB * KS) rows, 128-byte lines
        RPC: tl.constexpr = (HC * HS) // (NB * KS)
        c = pid_s * NB + pid_n
        rows = c * RPC + tl.arange(0, RPC)
        offs_l = tl.arange(0, LOWRANK // 64) * 64
        _prefetch_l2(w_up_ptr + rows[:, None] * LOWRANK + offs_l[None, :], False)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if ticket == KS - 1:
        tl.debug_barrier()
        tot = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for si in tl.static_range(KS):
            tot += tl.load(part_ptr + si * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
                           mask=mask_m[:, None], other=0.0, cache_modifier=".cg")
        a = tot * inv_hc
        tl.store(t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :], (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty),
                 mask=mask_m[:, None])
        if HAS_GATE:
            gs = tl.zeros((ROWS,), dtype=tl.float32)
            for si in tl.static_range(KS):
                gs += tl.load(gpart_ptr + si * ROWS * HC + offs_m * HC + pid_n, mask=mask_m & gate_col, other=0.0,
                              cache_modifier=".cg")
            tl.store(gate_ptr + offs_m * HC + pid_n, gs, mask=mask_m & gate_col)
        tl.store(cnt_ptr + pid_n, 0)


@triton.jit
def _hc_up3_kernel(
    x_ptr, w_up_ptr, t_ptr, out_ptr, num_rows, inv_hc,
    K: tl.constexpr, HS: tl.constexpr, HC: tl.constexpr, LOWRANK: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr, PDL: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_r = tl.arange(0, LOWRANK)
    offs_g = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    gj = tl.reshape(offs_g[:, None] * HS + jb * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
    w = tl.load(w_up_ptr + gj[:, None] * LOWRANK + offs_r[None, :])
    if PDL:
        tl.extra.cuda.gdc_wait()
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    tb = tl.load(t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :], mask=mask_m[:, None], other=0.0)
    _up_block(jb, w, tb, x_ptr, out_ptr, offs_m, mask_m, inv_hc, K, HS, HC, ROWS, BLOCK_J)


_state3 = {}


def _bufs3(device, lowrank, hc, ks, dtype):
    key = (device, lowrank, hc, ks, dtype)
    st = _state3.get(key)
    if st is None:
        st = (
            torch.empty((ks, _ROWS, lowrank), dtype=torch.float32, device=device),
            torch.empty((ks, _ROWS, hc), dtype=torch.float32, device=device),
            torch.empty((_ROWS, lowrank), dtype=dtype, device=device),
            torch.zeros(lowrank // _BLOCK_N, dtype=torch.int32, device=device),
        )
        _state3[key] = st
    return st


def hc_mix3(x, w_down, w_up, w_inj, hc: int, hs: int, ks: int = 16, warps1: int = 4, warps2: int = 4,
            block_j: int = _BLOCK_J, pdl: bool = False, early_w: bool = True, pf_up: bool = False):
    """mixed [rows, hs] and the gate sums [1, 16, hc] fp32 (for hc_combine_norm2; None without w_inj)."""
    rows, k = x.shape
    lowrank = w_down.shape[0]
    part, gpart, t, cnt = _bufs3(x.device, lowrank, hc, ks, x.dtype)
    has_gate = w_inj is not None
    gate = torch.empty((1, _ROWS, hc), dtype=torch.float32, device=x.device) if has_gate else gpart
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    extra = {"launch_pdl": True} if pdl else {}
    _hc_down3_kernel[(lowrank // _BLOCK_N, ks)](
        x, w_down, w_inj if has_gate else w_down, w_up, part, gpart, t, gate, cnt, rows, 1.0 / hc,
        K=k, LOWRANK=lowrank, HC=hc, HS=hs, ROWS=_ROWS, BLOCK_N=_BLOCK_N, KS=ks, HAS_GATE=has_gate, PF_UP=pf_up,
        PDL=pdl, EARLY_W=early_w, num_warps=warps1, **extra,
    )
    _hc_up3_kernel[(hs // block_j,)](
        x, w_up, t, out, rows, 1.0 / hc,
        K=k, HS=hs, HC=hc, LOWRANK=lowrank, ROWS=_ROWS, BLOCK_J=block_j, PDL=pdl, num_warps=warps2, **extra,
    )
    return out, (gate if has_gate else None)


# ---------------------------------------------------------------------------------------------------------------
# HC3 (hcchain-v2, DECISIONS HC3): the previous sublayer's combine and this sublayer's grouped norm folded into the
# mix (hc_mix4), so hc_combine_norm2 and its launch boundary go away. Per K1 CTA (n-block, k-split; the k-split lies
# inside one stream g because HS % (K / KS) == 0):
#   rn = bf16(r + a_g y) on its k-slice (a_g = 2 sigmoid(gate_prev_g / hc), the stock combine), stored once (n-block 0);
#   ss partial = sum rn^2 over the slice; the dot runs on xs = bf16(rn (1 + w_norm)), and the last CTA per n-block
#   scales each split's partial by nf_g = rsqrt(sum_g ss / HS + eps) before the fixed-order sum (the norm factor is
#   per row and stream, so it factors out of the k-sum). Rounding point moved: stock rounds rn nf (1 + w) to BF16,
#   this rounds rn (1 + w) (class T). The gate GEMV of this sublayer gets the same per-split scaling.
# K2 rebuilds the normed input exactly as stock rounds it, bf16(rn nf_g (1 + w)), from rn, nf and w.
# Optional NXT: K2 issues L2 prefetches for the first NXT_LINES 128-byte lines of the next kernel's weight (HC5).
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _hc_down4_kernel(
    r_ptr, y_ptr, gprev_ptr, wn_ptr, out_r_ptr,
    w_down_ptr, w_inj_ptr, w_up_ptr, part_ptr, gpart_ptr, ss_ptr, t_ptr, gate_ptr, nf_ptr, cnt_ptr,
    num_rows, inv_hc, eps,
    K: tl.constexpr, LOWRANK: tl.constexpr, HC: tl.constexpr, HS: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr, KS: tl.constexpr, HAS_GATE: tl.constexpr, PF_UP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KR: tl.constexpr = K // KS
    SPS: tl.constexpr = HS // KR
    NB: tl.constexpr = LOWRANK // BLOCK_N
    g = pid_s // SPS
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_s * KR + tl.arange(0, KR)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    gate_col = pid_n < HC
    w = tl.load(w_down_ptr + offs_n[:, None] * K + offs_k[None, :])
    if HAS_GATE:
        wi = tl.load(w_inj_ptr + pid_n * K + offs_k, mask=gate_col & (offs_k < K), other=0.0)
    gp = tl.load(gprev_ptr + offs_m * HC + g, mask=mask_m, other=0.0)
    a = 2.0 / (1.0 + tl.exp(-gp * inv_hc))
    r = tl.load(r_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + offs_m[:, None] * HS + (offs_k - g * HS)[None, :], mask=mask_m[:, None],
                 other=0.0).to(tl.float32)
    rn = (r + a[:, None] * yv).to(out_r_ptr.dtype.element_ty)
    if pid_n == 0:
        tl.store(out_r_ptr + offs_m[:, None] * K + offs_k[None, :], rn, mask=mask_m[:, None])
    x = rn.to(tl.float32)
    tl.store(ss_ptr + (pid_n * KS + pid_s) * ROWS + offs_m, tl.sum(x * x, axis=1))
    wn = tl.load(wn_ptr + offs_k).to(tl.float32)
    xs = (x * (1.0 + wn)[None, :]).to(w.dtype)
    acc = tl.dot(xs, tl.trans(w))
    tl.store(part_ptr + pid_s * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :], acc)
    if HAS_GATE:
        gsum = tl.sum(xs.to(tl.float32) * wi.to(tl.float32)[None, :], axis=1)
        tl.store(gpart_ptr + pid_s * ROWS * HC + offs_m * HC + pid_n, gsum, mask=gate_col)
    if PF_UP:
        RPC: tl.constexpr = (HC * HS) // (NB * KS)
        c = pid_s * NB + pid_n
        rows = c * RPC + tl.arange(0, RPC)
        offs_l = tl.arange(0, LOWRANK // 64) * 64
        _prefetch_l2(w_up_ptr + rows[:, None] * LOWRANK + offs_l[None, :], False)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if ticket == KS - 1:
        tl.debug_barrier()
        tot = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        gs = tl.zeros((ROWS,), dtype=tl.float32)
        for gi in tl.static_range(HC):
            ssg = tl.zeros((ROWS,), dtype=tl.float32)
            for j in tl.static_range(SPS):
                ssg += tl.load(ss_ptr + (pid_n * KS + gi * SPS + j) * ROWS + offs_m, cache_modifier=".cg")
            nf = tl.math.rsqrt(ssg / HS + eps)
            if pid_n == 0:
                tl.store(nf_ptr + offs_m * HC + gi, nf)
            sub = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
            for j in tl.static_range(SPS):
                si = gi * SPS + j
                sub += tl.load(part_ptr + si * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
                               cache_modifier=".cg")
            tot += sub * nf[:, None]
            if HAS_GATE:
                gsub = tl.zeros((ROWS,), dtype=tl.float32)
                for j in tl.static_range(SPS):
                    si = gi * SPS + j
                    gsub += tl.load(gpart_ptr + si * ROWS * HC + offs_m * HC + pid_n, mask=gate_col, other=0.0,
                                    cache_modifier=".cg")
                gs += gsub * nf
        a2 = tot * inv_hc
        tl.store(t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :],
                 (a2 * tl.sigmoid(a2)).to(t_ptr.dtype.element_ty))
        if HAS_GATE:
            tl.store(gate_ptr + offs_m * HC + pid_n, gs, mask=gate_col)
        tl.store(cnt_ptr + pid_n, 0)


@triton.jit
def _hc_up4_kernel(
    rn_ptr, nf_ptr, wn_ptr, w_up_ptr, t_ptr, out_ptr, nxt_ptr, num_rows, inv_hc,
    K: tl.constexpr, HS: tl.constexpr, HC: tl.constexpr, LOWRANK: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr, NXT_LINES: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_r = tl.arange(0, LOWRANK)
    offs_g = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    gj = tl.reshape(offs_g[:, None] * HS + jb * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
    w = tl.load(w_up_ptr + gj[:, None] * LOWRANK + offs_r[None, :])
    if NXT_LINES > 0:
        offs_l = (jb * NXT_LINES + tl.arange(0, NXT_LINES)).to(tl.int64) * 64
        _prefetch_l2(nxt_ptr + offs_l, False)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    tb = tl.load(t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :])
    accu = tl.dot(tb, tl.trans(w))
    gate = tl.sigmoid(tl.reshape(accu, (ROWS, HC, BLOCK_J)))
    j = jb * BLOCK_J + offs_j
    col = offs_g[None, :, None] * HS + j[None, None, :]
    rn = tl.load(rn_ptr + offs_m[:, None, None] * K + col, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
    nf = tl.load(nf_ptr + offs_m[:, None] * HC + offs_g[None, :])
    wn = tl.load(wn_ptr + col).to(tl.float32)
    xg = (rn * nf[:, :, None] * (1.0 + wn)).to(rn_ptr.dtype.element_ty).to(tl.float32)
    o = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(out_ptr + offs_m[:, None] * HS + j[None, :], o.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


_state4 = {}


def _bufs4(device, lowrank, hc, ks, dtype):
    key = (device, lowrank, hc, ks, dtype)
    st = _state4.get(key)
    if st is None:
        nb = lowrank // _BLOCK_N
        st = (
            torch.empty((ks, _ROWS, lowrank), dtype=torch.float32, device=device),
            torch.empty((ks, _ROWS, hc), dtype=torch.float32, device=device),
            torch.empty((nb, ks, _ROWS), dtype=torch.float32, device=device),
            torch.empty((_ROWS, lowrank), dtype=dtype, device=device),
            torch.empty((_ROWS, hc), dtype=torch.float32, device=device),
            torch.zeros(nb, dtype=torch.int32, device=device),
        )
        _state4[key] = st
    return st


def supported4(residual, y, w_down, hc: int, hs: int, ks: int = 16) -> bool:
    k = hc * hs
    return (
        residual.is_cuda
        and residual.dim() == 2
        and 0 < residual.shape[0] <= _ROWS
        and residual.dtype == torch.bfloat16
        and y.dtype == residual.dtype
        and residual.is_contiguous()
        and y.is_contiguous()
        and y.dim() == 2
        and y.shape[0] == residual.shape[0]
        and y.shape[1] == hs
        and residual.shape[1] == k
        and k % ks == 0
        and hs % (k // ks) == 0
        and w_down.shape[0] % _BLOCK_N == 0
        and hs % _BLOCK_J == 0
    )


def hc_mix4(residual, y, gate_prev, norm_weight, eps: float, w_down, w_up, w_inj, hc: int, hs: int, ks: int = 16,
            warps1: int = 4, warps2: int = 4, block_j: int = _BLOCK_J, pf_up: bool = True, nxt=None,
            nxt_lines: int = 0, out_r=None):
    """Previous combine + this sublayer's norm + mix in two kernels.
    residual [rows, hc*hs] (the previous sublayer's input streams), y [rows, hs] (its block output), gate_prev
    [1, 16, hc] fp32 (its gate sums from hc_mix3 / hc_mix4), norm_weight [hc*hs] (this sublayer's hc_norm).
    Returns (mixed [rows, hs], gate [1, 16, hc] fp32 for this sublayer's combine or None, combined residual)."""
    rows, k = residual.shape
    lowrank = w_down.shape[0]
    part, gpart, ss, t, nf, cnt = _bufs4(residual.device, lowrank, hc, ks, residual.dtype)
    has_gate = w_inj is not None
    gate = torch.empty((1, _ROWS, hc), dtype=torch.float32, device=residual.device) if has_gate else gpart
    if out_r is None:
        out_r = torch.empty_like(residual)
    out = torch.empty((rows, hs), dtype=residual.dtype, device=residual.device)
    _hc_down4_kernel[(lowrank // _BLOCK_N, ks)](
        residual, y, gate_prev, norm_weight, out_r,
        w_down, w_inj if has_gate else w_down, w_up, part, gpart, ss, t, gate, nf, cnt,
        rows, 1.0 / hc, eps,
        K=k, LOWRANK=lowrank, HC=hc, HS=hs, ROWS=_ROWS, BLOCK_N=_BLOCK_N, KS=ks, HAS_GATE=has_gate, PF_UP=pf_up,
        num_warps=warps1,
    )
    nl = nxt_lines if nxt is not None else 0
    _hc_up4_kernel[(hs // block_j,)](
        out_r, nf, norm_weight, w_up, t, out, nxt if nl else out, rows, 1.0 / hc,
        K=k, HS=hs, HC=hc, LOWRANK=lowrank, ROWS=_ROWS, BLOCK_J=block_j, NXT_LINES=nl, num_warps=warps2,
    )
    return out, (gate if has_gate else None), out_r


# ---------------------------------------------------------------------------------------------------------------
# hcchain-w8v1 (DECISIONS HXW8): the same kernels on the INT8 hyper-connection weights of the c3l3 serve (hcmix-v1's
# per-row symmetric INT8 copies: w = q * s, s = row absmax / 127). The INT8 values convert exactly to BF16 for the
# MMA; the row scale multiplies the fp32 dot product (as hcmix-v1's kernel does). w_inj stays BF16.
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _hc_down3w8_kernel(
    x_ptr, qd_ptr, sd_ptr, w_inj_ptr, qu_ptr, part_ptr, gpart_ptr, t_ptr, gate_ptr, cnt_ptr,
    num_rows, inv_hc,
    K: tl.constexpr, LOWRANK: tl.constexpr, HC: tl.constexpr, HS: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr, KS: tl.constexpr, HAS_GATE: tl.constexpr, PF_UP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KR: tl.constexpr = K // KS
    NB: tl.constexpr = LOWRANK // BLOCK_N
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_s * KR + tl.arange(0, KR)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    gate_col = pid_n < HC
    w = tl.load(qd_ptr + offs_n[:, None] * K + offs_k[None, :])
    if HAS_GATE:
        wi = tl.load(w_inj_ptr + pid_n * K + offs_k, mask=gate_col & (offs_k < K), other=0.0)
    sd = tl.load(sd_ptr + offs_n)
    xt = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
    acc = tl.dot(xt, tl.trans(w.to(xt.dtype))) * sd[None, :]
    tl.store(part_ptr + pid_s * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :], acc)
    if HAS_GATE:
        gsum = tl.sum(xt.to(tl.float32) * wi.to(tl.float32)[None, :], axis=1)
        tl.store(gpart_ptr + pid_s * ROWS * HC + offs_m * HC + pid_n, gsum, mask=gate_col)
    if PF_UP:
        RPC: tl.constexpr = (HC * HS) // (NB * KS)
        c = pid_s * NB + pid_n
        rows = c * RPC + tl.arange(0, RPC)
        offs_l = tl.arange(0, LOWRANK // 128) * 128
        _prefetch_l2(qu_ptr + rows[:, None] * LOWRANK + offs_l[None, :], False)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if ticket == KS - 1:
        tl.debug_barrier()
        tot = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for si in tl.static_range(KS):
            tot += tl.load(part_ptr + si * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
                           cache_modifier=".cg")
        a = tot * inv_hc
        tl.store(t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :], (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty))
        if HAS_GATE:
            gs = tl.zeros((ROWS,), dtype=tl.float32)
            for si in tl.static_range(KS):
                gs += tl.load(gpart_ptr + si * ROWS * HC + offs_m * HC + pid_n, mask=gate_col, other=0.0,
                              cache_modifier=".cg")
            tl.store(gate_ptr + offs_m * HC + pid_n, gs, mask=gate_col)
        tl.store(cnt_ptr + pid_n, 0)


@triton.jit
def _hc_up3w8_kernel(
    x_ptr, qu_ptr, su_ptr, t_ptr, out_ptr, num_rows, inv_hc,
    K: tl.constexpr, HS: tl.constexpr, HC: tl.constexpr, LOWRANK: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_r = tl.arange(0, LOWRANK)
    offs_g = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    gj = tl.reshape(offs_g[:, None] * HS + jb * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
    w = tl.load(qu_ptr + gj[:, None] * LOWRANK + offs_r[None, :])
    su = tl.load(su_ptr + gj)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    tb = tl.load(t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :])
    accu = tl.dot(tb, tl.trans(w.to(tb.dtype))) * su[None, :]
    gate = tl.sigmoid(tl.reshape(accu, (ROWS, HC, BLOCK_J)))
    j = jb * BLOCK_J + offs_j
    xg = tl.load(x_ptr + offs_m[:, None, None] * K + offs_g[None, :, None] * HS + j[None, None, :],
                 mask=mask_m[:, None, None], other=0.0).to(tl.float32)
    o = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(out_ptr + offs_m[:, None] * HS + j[None, :], o.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def hc_mix3w8(x, qd, sd, qu, su, w_inj, hc: int, hs: int, ks: int = 16, warps1: int = 4, warps2: int = 4,
              block_j: int = _BLOCK_J, pf_up: bool = True):
    """hc_mix3 on INT8 weights: (mixed [rows, hs], gate sums [1, 16, hc] fp32 or None)."""
    rows, k = x.shape
    lowrank = qd.shape[0]
    part, gpart, t, cnt = _bufs3(x.device, lowrank, hc, ks, x.dtype)
    has_gate = w_inj is not None
    gate = torch.empty((1, _ROWS, hc), dtype=torch.float32, device=x.device) if has_gate else gpart
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    _hc_down3w8_kernel[(lowrank // _BLOCK_N, ks)](
        x, qd, sd, w_inj if has_gate else x, qu, part, gpart, t, gate, cnt, rows, 1.0 / hc,
        K=k, LOWRANK=lowrank, HC=hc, HS=hs, ROWS=_ROWS, BLOCK_N=_BLOCK_N, KS=ks, HAS_GATE=has_gate, PF_UP=pf_up,
        num_warps=warps1,
    )
    _hc_up3w8_kernel[(hs // block_j,)](
        x, qu, su, t, out, rows, 1.0 / hc,
        K=k, HS=hs, HC=hc, LOWRANK=lowrank, ROWS=_ROWS, BLOCK_J=block_j, num_warps=warps2,
    )
    return out, (gate if has_gate else None)


@triton.jit
def _hc_down4w8_kernel(
    r_ptr, y_ptr, gprev_ptr, wn_ptr, out_r_ptr,
    qd_ptr, sd_ptr, w_inj_ptr, qu_ptr, part_ptr, gpart_ptr, ss_ptr, t_ptr, gate_ptr, nf_ptr, cnt_ptr,
    num_rows, inv_hc, eps,
    K: tl.constexpr, LOWRANK: tl.constexpr, HC: tl.constexpr, HS: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr, KS: tl.constexpr, HAS_GATE: tl.constexpr, PF_UP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KR: tl.constexpr = K // KS
    SPS: tl.constexpr = HS // KR
    NB: tl.constexpr = LOWRANK // BLOCK_N
    g = pid_s // SPS
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_s * KR + tl.arange(0, KR)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    gate_col = pid_n < HC
    w = tl.load(qd_ptr + offs_n[:, None] * K + offs_k[None, :])
    if HAS_GATE:
        wi = tl.load(w_inj_ptr + pid_n * K + offs_k, mask=gate_col & (offs_k < K), other=0.0)
    sd = tl.load(sd_ptr + offs_n)
    gp = tl.load(gprev_ptr + offs_m * HC + g, mask=mask_m, other=0.0)
    a = 2.0 / (1.0 + tl.exp(-gp * inv_hc))
    r = tl.load(r_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + offs_m[:, None] * HS + (offs_k - g * HS)[None, :], mask=mask_m[:, None],
                 other=0.0).to(tl.float32)
    rn = (r + a[:, None] * yv).to(out_r_ptr.dtype.element_ty)
    if pid_n == 0:
        tl.store(out_r_ptr + offs_m[:, None] * K + offs_k[None, :], rn, mask=mask_m[:, None])
    x = rn.to(tl.float32)
    tl.store(ss_ptr + (pid_n * KS + pid_s) * ROWS + offs_m, tl.sum(x * x, axis=1))
    wn = tl.load(wn_ptr + offs_k).to(tl.float32)
    xs = (x * (1.0 + wn)[None, :]).to(out_r_ptr.dtype.element_ty)
    acc = tl.dot(xs, tl.trans(w.to(xs.dtype))) * sd[None, :]
    tl.store(part_ptr + pid_s * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :], acc)
    if HAS_GATE:
        gsum = tl.sum(xs.to(tl.float32) * wi.to(tl.float32)[None, :], axis=1)
        tl.store(gpart_ptr + pid_s * ROWS * HC + offs_m * HC + pid_n, gsum, mask=gate_col)
    if PF_UP:
        RPC: tl.constexpr = (HC * HS) // (NB * KS)
        c = pid_s * NB + pid_n
        rows = c * RPC + tl.arange(0, RPC)
        offs_l = tl.arange(0, LOWRANK // 128) * 128
        _prefetch_l2(qu_ptr + rows[:, None] * LOWRANK + offs_l[None, :], False)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if ticket == KS - 1:
        tl.debug_barrier()
        tot = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        gs = tl.zeros((ROWS,), dtype=tl.float32)
        for gi in tl.static_range(HC):
            ssg = tl.zeros((ROWS,), dtype=tl.float32)
            for j in tl.static_range(SPS):
                ssg += tl.load(ss_ptr + (pid_n * KS + gi * SPS + j) * ROWS + offs_m, cache_modifier=".cg")
            nf = tl.math.rsqrt(ssg / HS + eps)
            if pid_n == 0:
                tl.store(nf_ptr + offs_m * HC + gi, nf)
            sub = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
            for j in tl.static_range(SPS):
                si = gi * SPS + j
                sub += tl.load(part_ptr + si * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
                               cache_modifier=".cg")
            tot += sub * nf[:, None]
            if HAS_GATE:
                gsub = tl.zeros((ROWS,), dtype=tl.float32)
                for j in tl.static_range(SPS):
                    si = gi * SPS + j
                    gsub += tl.load(gpart_ptr + si * ROWS * HC + offs_m * HC + pid_n, mask=gate_col, other=0.0,
                                    cache_modifier=".cg")
                gs += gsub * nf
        a2 = tot * inv_hc
        tl.store(t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :],
                 (a2 * tl.sigmoid(a2)).to(t_ptr.dtype.element_ty))
        if HAS_GATE:
            tl.store(gate_ptr + offs_m * HC + pid_n, gs, mask=gate_col)
        tl.store(cnt_ptr + pid_n, 0)


@triton.jit
def _hc_up4w8_kernel(
    rn_ptr, nf_ptr, wn_ptr, qu_ptr, su_ptr, t_ptr, out_ptr, num_rows, inv_hc,
    K: tl.constexpr, HS: tl.constexpr, HC: tl.constexpr, LOWRANK: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_r = tl.arange(0, LOWRANK)
    offs_g = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    gj = tl.reshape(offs_g[:, None] * HS + jb * BLOCK_J + offs_j[None, :], (HC * BLOCK_J,))
    w = tl.load(qu_ptr + gj[:, None] * LOWRANK + offs_r[None, :])
    su = tl.load(su_ptr + gj)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    tb = tl.load(t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :])
    accu = tl.dot(tb, tl.trans(w.to(tb.dtype))) * su[None, :]
    gate = tl.sigmoid(tl.reshape(accu, (ROWS, HC, BLOCK_J)))
    j = jb * BLOCK_J + offs_j
    col = offs_g[None, :, None] * HS + j[None, None, :]
    rn = tl.load(rn_ptr + offs_m[:, None, None] * K + col, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
    nf = tl.load(nf_ptr + offs_m[:, None] * HC + offs_g[None, :])
    wn = tl.load(wn_ptr + col).to(tl.float32)
    xg = (rn * nf[:, :, None] * (1.0 + wn)).to(rn_ptr.dtype.element_ty).to(tl.float32)
    o = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(out_ptr + offs_m[:, None] * HS + j[None, :], o.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def hc_mix4w8(residual, y, gate_prev, norm_weight, eps: float, qd, sd, qu, su, w_inj, hc: int, hs: int,
              ks: int = 16, warps1: int = 4, warps2: int = 4, block_j: int = _BLOCK_J, pf_up: bool = True,
              out_r=None):
    """hc_mix4 on INT8 weights: (mixed, gate [1, 16, hc] fp32 or None, combined residual)."""
    rows, k = residual.shape
    lowrank = qd.shape[0]
    part, gpart, ss, t, nf, cnt = _bufs4(residual.device, lowrank, hc, ks, residual.dtype)
    has_gate = w_inj is not None
    gate = torch.empty((1, _ROWS, hc), dtype=torch.float32, device=residual.device) if has_gate else gpart
    if out_r is None:
        out_r = torch.empty_like(residual)
    out = torch.empty((rows, hs), dtype=residual.dtype, device=residual.device)
    _hc_down4w8_kernel[(lowrank // _BLOCK_N, ks)](
        residual, y, gate_prev, norm_weight, out_r,
        qd, sd, w_inj if has_gate else residual, qu, part, gpart, ss, t, gate, nf, cnt,
        rows, 1.0 / hc, eps,
        K=k, LOWRANK=lowrank, HC=hc, HS=hs, ROWS=_ROWS, BLOCK_N=_BLOCK_N, KS=ks, HAS_GATE=has_gate, PF_UP=pf_up,
        num_warps=warps1,
    )
    _hc_up4w8_kernel[(hs // block_j,)](
        out_r, nf, norm_weight, qu, su, t, out, rows, 1.0 / hc,
        K=k, HS=hs, HC=hc, LOWRANK=lowrank, ROWS=_ROWS, BLOCK_J=block_j, num_warps=warps2,
    )
    return out, (gate if has_gate else None), out_r
