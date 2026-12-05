# Modified by github.com/Alssndr0/qwen4-35b-a3b-spark from SGLang's python/sglang/kernels/ops/gemm/sm12x_bf16_gemv.py (Apache-2.0); changes listed in PATCHES.md.
"""Low-M BF16 GEMVs for NVIDIA SM120/SM121 (RTX PRO 6000, RTX 5090, DGX Spark GB10).

b12x_bf16_gemv runs FlashInfer's b12x SIMT GEMV with one row per tile and no bias.
sm12x_bf16_gemv streams the weights through a Triton kernel, one CTA per 32 output
columns, for at most MAX_M rows and at least MIN_N columns. At one row cuBLAS
streams wide BF16 projections at ~175 GB/s on GB10 against ~240 GB/s for it; on
RTX PRO 6000 cuBLAS takes up to 1.4x as long at two to sixteen rows (3072 -> 2304).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once

# RTX PRO 6000, RTX 5090: at 17-32 rows this kernel takes 0.63-1.00x cuBLAS's time
# on inkling2's projections and LM head (2048 to 201024 columns).
MAX_M = 32
# RTX PRO 6000: at 1024 columns cuBLAS is up to 1.25x faster (K 2048-14336);
# from 2048 columns this kernel takes 0.56-1.03x cuBLAS's time.
# Campaign patch gemv-route-v1 (GB10, cold weights, 8 rows): from 256 columns this kernel beats cuBLAS's sm80 WMMA
# (router 256x2048 x1.26, 512 x1.23, 640 x1.19, 1024 x1.25); BN 16 / BK 512 is bitwise identical to BN 32 / BK 256
# and 2-3 % faster on every shape (kernels/bench_gemv_smalln.py). Stock: MIN_N 2048, BN 32, BK 256.
MIN_N = 256
_BN, _BK = 16, 512
# Campaign patch gemv-route-v2 (qwen4-35b-spark, DECISIONS BA1): narrow projections (in_proj_ba 64 x 2048, the router
# 256 x 2048, the QSA indexer 640 x 2048) give the one-CTA-per-16-columns grid 4 to 40 CTAs on a 48-SM part, so each
# CTA streams 64 KB alone (in_proj_ba: cuBLAS's sm80 WMMA, 4 CTAs, 27 us against a ~1 us floor). Calls whose column
# tiles number below SPLIT_CTAS split K over a second grid axis: every CTA stores its fp32 partial, and the last CTA
# of each column tile (an atomic ticket) sums the partials in split order (deterministic) and writes the output.
# SGLANG_CAMPAIGN_GEMV_MIN_N (default 16) and SGLANG_CAMPAIGN_GEMV_SPLIT_CTAS (default 64; 0 = off) set the route.
# Calls with at least SPLIT_CTAS tiles run the v1 kernel unchanged (bitwise as before).
import os as _os

MIN_N = int(_os.environ.get("SGLANG_CAMPAIGN_GEMV_MIN_N", "16"))
SPLIT_CTAS = int(_os.environ.get("SGLANG_CAMPAIGN_GEMV_SPLIT_CTAS", "64"))
_SPLIT_BUFS = {}


@cache_once
def _b12x_projection(device: int, n: int, k: int, out_dtype: torch.dtype):
    from flashinfer.experimental.b12x.gemm.bf16_gemv._kernel import (
        compile_projection,
    )

    # One row per tile: fastest at 1-3 rows on inkling2's 2304 -> 32 and 2304 -> 128
    # projections, and at one row on the 2304 -> 201024 LM head.
    out_name = str(out_dtype).removeprefix("torch.")
    return compile_projection(
        device, "simt", 1, n, k, "bfloat16", "bfloat16", out_name, None
    )


def b12x_bf16_gemv(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """out[M, N] = x[M, K] @ weight[N, K]^T with FP32 accumulation: BF16 operands, a
    contiguous BF16 or FP32 out, no bias. Compiles once per (N, K, out dtype) on first
    use, so run it outside CUDA graph capture first."""
    _b12x_projection(x.device.index, *weight.shape, out.dtype)(x, weight, out)
    return out


@triton.jit
def _gemv_kernel(
    X,
    W,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _gemv_splitk_kernel(
    X,
    W,
    B,
    Y,
    P,
    C,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SPLIT: tl.constexpr,
    KC: tl.constexpr,
):
    pid = tl.program_id(0)
    sid = tl.program_id(1)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for kk in range(0, KC, BK):
        ks = sid * KC + kk + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    pofs = rows[:, None] * N + cols[None, :]
    tl.store(P + sid * MP * N + pofs, acc, cols[None, :] < N)
    tl.debug_barrier()
    ticket = tl.atomic_add(C + pid, 1, sem="acq_rel", scope="gpu")
    if ticket == SPLIT - 1:
        tl.debug_barrier()
        tot = tl.zeros((MP, BN), tl.float32)
        for si in tl.static_range(SPLIT):
            tot += tl.load(P + si * MP * N + pofs, cols[None, :] < N, other=0.0, cache_modifier=".cg")
        if HAS_BIAS:
            tot += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
        tl.store(
            Y + rows[:, None] * SY + cols[None, :],
            tot.to(Y.dtype.element_ty),
            (rows[:, None] < M) & (cols[None, :] < N),
        )
        tl.store(C + pid, 0)


def _split_for(tiles: int, k: int, split_ctas: int) -> int:
    """K splits for a call of `tiles` column tiles: the largest power of two with tiles * split <= split_ctas,
    at least 128 K per split and K divisible by 128 * split; 1 = the v1 kernel."""
    if split_ctas <= 0 or tiles >= split_ctas:
        return 1
    split = 1
    while tiles * split * 2 <= split_ctas and k % (128 * split * 2) == 0:
        split *= 2
    return split


def _split_bufs(device, stream: int, mp: int, n: int, tiles: int, split: int):
    """fp32 partials [split, mp, n] and zeroed tickets [tiles] per (stream, shape): calls on one stream are
    sequential and every ticket is reset by its reducer, so a buffer is reused by every call of its key."""
    key = (device, stream, mp, n, split)
    st = _SPLIT_BUFS.get(key)
    if st is None:
        st = (
            torch.empty((split, mp, n), dtype=torch.float32, device=device),
            torch.zeros(tiles, dtype=torch.int32, device=device),
        )
        _SPLIT_BUFS[key] = st
    return st


def sm12x_bf16_gemv_split(x2, weight, bias, out, split: int, bk: int = _BK, num_warps: int = 4):
    """The split-K launch (2-D x2 [M, K], out [M, N])."""
    m, k = x2.shape
    n = weight.shape[0]
    mp = 16 if m <= 16 else MAX_M
    tiles = triton.cdiv(n, _BN)
    kc = k // split
    bk = min(bk, kc)
    part, tick = _split_bufs(x2.device, torch.cuda.current_stream(x2.device).cuda_stream, mp, n, tiles, split)
    _gemv_splitk_kernel[(tiles, split)](
        x2,
        weight,
        bias,
        out,
        part,
        tick,
        m,
        n,
        k,
        x2.stride(0),
        weight.stride(0),
        out.stride(0),
        HAS_BIAS=bias is not None,
        BN=_BN,
        BK=bk,
        MP=mp,
        SPLIT=split,
        KC=kc,
        num_warps=num_warps,
    )
    return out


def use_sm12x_bf16_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> bool:
    """Whether sm12x_bf16_gemv takes these operands: BF16 x[..., K] of at most MAX_M
    rows with unit last stride, a BF16 weight[N, K] with unit column stride and
    N >= MIN_N on x's device, and an optional unit-stride BF16 bias[N]."""
    return (
        x.is_cuda
        and x.ndim >= 2
        and weight.dim() == 2
        and weight.device == x.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.stride(-1) == weight.stride(1) == 1
        and weight.shape[0] >= MIN_N
        and 0 < x.shape[-1] == weight.shape[1]
        and x.numel() // x.shape[-1] <= MAX_M
        and (
            bias is None
            or (
                bias.shape == (weight.shape[0],)
                and bias.dtype == torch.bfloat16
                and bias.device == x.device
                and bias.stride(0) == 1
            )
        )
    )


def sm12x_bf16_gemv(x, weight, bias=None, out_dtype=None, out=None):
    """x[..., K] @ weight[N, K]^T (+ bias) with FP32 accumulation, in out_dtype (BF16
    by default) or into out, an [M, N] view with unit column stride."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    assert m <= MAX_M, f"one program covers at most {MAX_M} rows, got {m}"
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    split = _split_for(triton.cdiv(n, _BN), k, SPLIT_CTAS) if m else 1
    if m and split > 1:
        sm12x_bf16_gemv_split(x2, weight, bias, out, split)
    elif m:
        _gemv_kernel[(triton.cdiv(n, _BN),)](
            x2,
            weight,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            BN=_BN,
            BK=_BK,
            MP=16 if m <= 16 else MAX_M,
            num_warps=4,
        )
    return out.view(*lead, n)
