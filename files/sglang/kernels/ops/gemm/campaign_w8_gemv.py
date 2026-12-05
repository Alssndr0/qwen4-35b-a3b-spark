# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/kernels/ops/gemm/campaign_w8_gemv.py; see PATCHES.md.
"""Campaign patch w8gemv-v3 (= v2 + measured GEMM launches; qwen4-35b-spark, DECISIONS W8G / W8G2): decode-size INT8 W8A16 GEMV for the c3l3 serve's
per-output-channel INT8 dense layers. Weight: plain row-major INT8 [N, K] (q = round(w / s), s = row absmax / 127),
scale s as BF16-rounded fp32 [N] (the value GPTQ-Marlin's channelwise scale holds). INT8 -> BF16 is exact; the dot runs
in fp32 (tl.dot, BF16 operands) and the scale multiplies the fp32 result, as Marlin's channelwise path does. Summation
order differs from Marlin (class T). One CTA per BN output columns, at most 16 rows."""
import torch
import triton
import triton.language as tl

MAX_M = 16


@triton.jit
def _w8_gemv_kernel(X, Q, S, Y, M, N, K, SX, SQ, SY, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(Q + cols[None, :].to(tl.int64) * SQ + ks[:, None], (cols[None, :] < N) & (ks[:, None] < K),
                    other=0)
        x = tl.load(X + rows[:, None] * SX + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
        acc += tl.dot(x, w.to(x.dtype))
    s = tl.load(S + cols, cols < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc.to(Y.dtype.element_ty),
             (rows[:, None] < M) & (cols[None, :] < N))


def quantize(w: torch.Tensor):
    """(q int8 [N, K], s fp32 [N]) exactly as w8dense-v3 quantizes (s rounded to BF16 as Marlin stores it)."""
    s = w.float().abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w.float() / s[:, None]), -128, 127).to(torch.int8).contiguous()
    return q, s.to(torch.bfloat16).float().contiguous()


def supported(x: torch.Tensor, q: torch.Tensor) -> bool:
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and 0 < x.shape[0] <= MAX_M
            and x.stride(-1) == 1 and q.dtype == torch.int8 and q.stride(1) == 1 and x.shape[1] == q.shape[1])


def w8_gemv(x, q, s, bn: int = 32, bk: int = 512, warps: int = 4, stages: int = 3, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _w8_gemv_kernel[(triton.cdiv(n, bn),)](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0),
                                            BN=bn, BK=bk, MP=16, num_warps=warps,
                                            num_stages=stages)
    return out


# w8gemv-v2 (DECISIONS W8G2): one plain INT8 copy for every row count, so the Marlin layout (and W8G's +1.4 GB) goes:
# at most MAX_M rows the GEMV above (best launch per shape from kernels/bench_w8gemv.py), more rows a tiled Triton
# W8A16 GEMM (INT8 -> BF16 in registers, exact; tl.dot BF16 with fp32 accumulation; the per-row scale on the fp32
# result). Class T relative to Marlin's channelwise W8A16 (summation order only).
GEMV_LAUNCH = {(12288, 2048): (32, 512, 4, 3), (2048, 4096): (64, 512, 4, 3), (9216, 2048): (32, 512, 4, 3),
               (1024, 2048): (32, 512, 4, 3), (2048, 512): (64, 256, 4, 3)}
GEMV_DEFAULT = (32, 512, 4, 3)
# w8gemv-v3: GEMM launches from logs/kbench-w8gemm.log (W8G2 rung 1, 2026-12-05 01:2x): the 512-row winners for up to
# GEMM_SMALL_M rows (agent-turn tails, batched decode), the 8192-row winners above (prefill chunks).
GEMM_SMALL_M = 1024
GEMM_LAUNCH_SMALL = {(12288, 2048): (64, 128, 64, 4, 4), (2048, 4096): (64, 128, 64, 4, 4),
                     (9216, 2048): (128, 128, 32, 4, 4), (1024, 2048): (64, 64, 64, 4, 4),
                     (2048, 512): (64, 128, 64, 4, 4)}
GEMM_LAUNCH = {(12288, 2048): (128, 128, 32, 4, 4), (2048, 4096): (128, 128, 32, 4, 4),
               (9216, 2048): (128, 128, 32, 4, 4), (1024, 2048): (64, 128, 64, 4, 4),
               (2048, 512): (64, 128, 64, 4, 4)}
GEMM_DEFAULT = (128, 128, 32, 4, 4)
GEMM_DEFAULT_SMALL = (64, 128, 64, 4, 4)


@triton.jit
def _w8_gemm_kernel(X, Q, S, Y, M, N, K, SX, SQ, SY, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    first = gid * GROUP_M
    gsz = tl.minimum(npm - first, GROUP_M)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = X + rm[:, None].to(tl.int64) * SX + rk[None, :]
    qp = Q + rn[None, :].to(tl.int64) * SQ + rk[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(xp, (rm[:, None] < M) & (rk[None, :] + k0 < K), other=0.0)
        w = tl.load(qp, (rn[None, :] < N) & (rk[:, None] + k0 < K), other=0)
        acc += tl.dot(x, w.to(x.dtype))
        xp += BK
        qp += BK
    s = tl.load(S + rn, rn < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


def w8_gemm(x, q, s, bm: int = 128, bn: int = 128, bk: int = 64, warps: int = 8, stages: int = 3, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8_gemm_kernel[grid](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0), BM=bm, BN=bn, BK=bk,
                          GROUP_M=8, num_warps=warps, num_stages=stages)
    return out


def w8_linear(x, q, s, out=None):
    """x [..., K] BF16 @ (q [N, K] INT8 x s [N])^T in BF16: the GEMV up to MAX_M rows, the GEMM above."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    n, k = q.shape
    if m == 0:
        return torch.empty((*lead, n), dtype=x.dtype, device=x.device)
    if m <= MAX_M:
        bn, bk, w, st = GEMV_LAUNCH.get((n, k), GEMV_DEFAULT)
        y = w8_gemv(x2, q, s, bn, min(bk, k), w, st, out=out)
    else:
        if m <= GEMM_SMALL_M:
            bm, bn, bk, w, st = GEMM_LAUNCH_SMALL.get((n, k), GEMM_DEFAULT_SMALL)
        else:
            bm, bn, bk, w, st = GEMM_LAUNCH.get((n, k), GEMM_DEFAULT)
        y = w8_gemm(x2, q, s, bm, bn, bk, w, st, out=out)
    return y.view(*lead, n)
