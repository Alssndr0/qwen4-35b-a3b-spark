# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/kernels/ops/speculative/campaign_sparse_verify.py; see PATCHES.md.
"""Campaign SS1 (DECISIONS 2026-12-04 21:05): DFLASH block verification on the top-k support only.

The stock sampling verify (dspark_accept._accept_sampling_core, truncated sampling, block verification) builds a dense
[rows, vocab] target-probability matrix (radix top-k, a full-vocabulary temperature division, a full-vocabulary
exp-sum for the top-p adjustment, FlashInfer top-p renorm on the k values, a zero-fill and a scatter) and then runs
three full-vocabulary block-verification passes over it and the dense draft q. With top_k = k every row of that
matrix is zero outside the k ids radix_topk returns, and the residual max(r p - q, 0) is zero wherever p is, so the
same decisions need only the k values per row plus one full-vocabulary sum. This module computes them in two
kernels after the same radix_topk call: _fullsum_kernel (the exp-sum of the scaled logits against the top-k max,
in tiles) and _sparse_verify_kernel (one program per request: softmax over the k, the top-p adjustment, FlashInfer's
top-p pivot rule, the block-verification prefix probabilities, residual masses and accept walk on the k-id support,
and the residual draw in vocabulary order; the same coins, the same stores as _block_split_final_kernel).

Same random numbers (the caller draws them as stock does), same token ids; only fp32 summation orders differ
(softmax and mass sums over k terms instead of tiles of the dense rows), so a decision can differ only when a coin
falls within rounding of a boundary.
"""
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

MAX_K = 64
FS_BLOCK = 8192
_counts = {"sparse": 0, "fallback": 0, "logged": 0}


def ineligible_reason(*, candidates, target_logits, draft_probs, sampling_info, draft_input, block_verification):
    """None when the sparse path reproduces the stock decision for this batch, else why not."""
    if not block_verification:
        return "no block verification"
    if not (target_logits.is_cuda and target_logits.dtype == torch.float32 and target_logits.ndim == 2):
        return "logits not 2D fp32 CUDA"
    if draft_probs.dtype != torch.float32 or draft_probs.ndim != 3:
        return "draft probs not 3D fp32"
    if not getattr(sampling_info, "need_top_k_sampling", False):
        return "no top-k"
    if getattr(sampling_info, "need_min_p_sampling", False):
        return "min-p"
    if getattr(sampling_info, "sampling_seed", None) is not None:
        return "seeded"
    k, u = getattr(draft_input, "max_top_k", None), getattr(draft_input, "uniform_top_k_value", None)
    if k is None or u is None or int(k) != int(u) or not 1 <= int(k) <= MAX_K:
        return "top-k not uniform or > MAX_K"
    bs, slots = candidates.shape
    if bs >= 128 or slots < 2:
        return "batch or block shape"
    if draft_probs.shape[0] < bs or draft_probs.shape[1] != slots - 1 or draft_probs.stride(2) != 1:
        return "draft probs shape"
    if target_logits.shape[0] != bs * slots or int(k) >= target_logits.shape[1]:
        return "logits rows"
    return None


def note(sparse):
    _counts["sparse" if sparse else "fallback"] += 1
    n = _counts["sparse"] + _counts["fallback"]
    if _counts["logged"] == 0 or n % 5000 == 0:
        _counts["logged"] += 1
        logger.info("campaign sparse verify: %d sparse, %d stock calls", _counts["sparse"], _counts["fallback"])


@triton.jit
def _fullsum_kernel(L, TV, TEMP, PART, V, stride_l, ROWS_PER_REQ, K: tl.constexpr, KP: tl.constexpr,
                    BLOCK: tl.constexpr, NT: tl.constexpr):
    n = tl.program_id(0)
    t = tl.program_id(1)
    temp = tl.load(TEMP + n // ROWS_PER_REQ)
    kk = tl.arange(0, KP)
    tv = tl.load(TV + n * K + kk, mask=kk < K, other=float("-inf"))
    m = tl.max(tl.math.div_rn(tv, temp), axis=0)
    offs = t * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(L + n.to(tl.int64) * stride_l + offs, mask=offs < V, other=float("-inf"))
    e = tl.exp(tl.math.div_rn(x, temp) - m)
    tl.store(PART + n * NT + t, tl.sum(e, axis=0))


@triton.jit
def _pick(vec, rows, i):
    """vec[i] of a 1D tensor, as a scalar."""
    return tl.sum(tl.where(rows == i, vec, 0.0), axis=0)


@triton.jit
def _sparse_verify_kernel(TV, TI, TEMP, TOPP, PART, DP, CAND, RIDX, UNI, UNIF, PRED, AIDX, ANUM, POUT,
                          stride_dp_b, stride_dp_s, stride_cand_b, stride_cand_s, stride_ridx_b, stride_ridx_s,
                          stride_aidx_b, stride_aidx_s, stride_uni_b, stride_uni_s, V,
                          NEED_TOP_P: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, S: tl.constexpr,
                          SP: tl.constexpr, NT: tl.constexpr, NTP: tl.constexpr, STORE_P: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, SP)
    kk = tl.arange(0, KP)
    rmask = rows < S
    m2 = rmask[:, None] & (kk[None, :] < K)
    n2 = pid * S + rows
    temp = tl.load(TEMP + pid)
    tv = tl.load(TV + n2[:, None] * K + kk[None, :], mask=m2, other=float("-inf"))
    ti = tl.load(TI + n2[:, None] * K + kk[None, :], mask=m2, other=-1)
    # softmax over the k scaled values (build_speculative_verify_target_probs: topk_logits / T, F.softmax)
    x = tl.math.div_rn(tv, temp)
    x = tl.where(m2, x, float("-inf"))
    mx = tl.max(x, axis=1)
    mx = tl.where(rmask, mx, 0.0)
    e = tl.where(m2, tl.exp(x - mx[:, None]), 0.0)
    s = tl.sum(e, axis=1)
    s = tl.where(rmask, s, 1.0)
    probs = e / s[:, None]
    if NEED_TOP_P:
        tt = tl.arange(0, NTP)
        part = tl.load(PART + n2[:, None] * NT + tt[None, :], mask=rmask[:, None] & (tt[None, :] < NT), other=0.0)
        full = tl.sum(part, axis=1)
        topp = tl.load(TOPP + pid)
        adj = tl.minimum(topp * (full / s), 1.0)  # _adjust_top_p_for_top_k
        # FlashInfer TopPRenormProb: keep {p >= w}, w the largest value whose mass of values >= it reaches adj;
        # nothing reaches it -> keep all, normalizer 1; adj >= 1 -> plain renormalization
        ge = probs[:, None, :] >= probs[:, :, None]
        c = tl.sum(tl.where(ge & m2[:, None, :], probs[:, None, :], 0.0), axis=2)
        qual = m2 & (probs > 0.0) & (c >= adj[:, None])
        w = tl.max(tl.where(qual, probs, -1.0), axis=1)
        keep_all = w < 0.0
        kept = m2 & tl.where(keep_all[:, None], probs > 0.0, probs >= w[:, None])
        ssum = tl.sum(tl.where(kept, probs, 0.0), axis=1)
        norm = tl.where(keep_all, 1.0, 1.0 / tl.maximum(ssum, 1e-8))
        fsum = tl.sum(probs, axis=1)
        fden = tl.where(fsum <= 1e-8, 1.0, fsum)
        p_fast = probs * (1.0 / fden)[:, None]
        p_cut = tl.where(kept, probs * norm[:, None], 0.0)
        p = tl.where((adj >= 1.0)[:, None], p_fast, p_cut)
    else:
        p = probs
    p = tl.where(m2, p, 0.0)
    if STORE_P:
        tl.store(POUT + n2[:, None] * K + kk[None, :], p, mask=m2)

    # block verification (reject_sampling._block_accept / _block_split_* on the k-id support)
    dpb = DP + pid.to(tl.int64) * stride_dp_b
    r = tl.zeros([SP], dtype=tl.float32)
    prefix = 1.0
    for step in tl.static_range(1, S):
        d = tl.load(CAND + pid * stride_cand_b + step * stride_cand_s).to(tl.int64)
        p_at = tl.sum(tl.sum(tl.where((rows[:, None] == step - 1) & (ti == d), p, 0.0), axis=1), axis=0)
        q = tl.load(dpb + (step - 1) * stride_dp_s + d)
        q_is_prob = (q > 0.0) & (q <= 1.0)
        prefix = tl.where(q_is_prob, tl.minimum(prefix * p_at / q, 1.0), 0.0)
        r = tl.where(rows == step, prefix, r)
    # residual masses sum(max(r_i p_i - q_i, 0)) of prefixes 1 .. S - 2 (rows of the draft q: 0 .. S - 2)
    qmask = m2 & (rows[:, None] < S - 1) & (ti >= 0)
    qg = tl.load(dpb + rows[:, None] * stride_dp_s + tl.where(qmask, ti, 0), mask=qmask, other=0.0)
    mass = tl.sum(tl.where(qmask, tl.maximum(r[:, None] * p - qg, 0.0), 0.0), axis=1)

    num_accept = tl.full([], 0, tl.int32)
    residual_scale = tl.full([], 1.0, tl.float32)
    norm_sum = tl.full([], -1.0, tl.float32)
    for step in tl.static_range(S - 1, 0, -1):
        rp = _pick(r, rows, step)
        coin = tl.load(UNI + pid * stride_uni_b + (step - 1) * stride_uni_s)
        undecided = num_accept == 0
        accept_prob = rp
        residual_mass = -1.0
        if step < S - 1:
            has_mass = (rp > 0.0) & (rp < 1.0)
            rm = _pick(mass, rows, step)
            residual_mass = tl.where(has_mass, rm, -1.0)
            accept_prob = tl.where(has_mass, rm / (rm + 1.0 - rp), rp)
        take = undecided & (coin < rp) & (coin < accept_prob)
        num_accept = tl.where(take, step, num_accept)
        residual_scale = tl.where(take, rp, residual_scale)
        norm_sum = tl.where(take, residual_mass, norm_sum)

    # residual (or, with every draft accepted, target) distribution of row num_accept, on its k ids
    sel = rows == num_accept
    p_row = tl.sum(tl.where(sel[:, None], p, 0.0), axis=0)
    ti_row = tl.sum(tl.where(sel[:, None], ti, 0), axis=0)
    kvalid = (kk < K) & (ti_row >= 0)
    all_acc = num_accept == S - 1
    qrm = kvalid & (num_accept < S - 1)
    q_row = tl.load(dpb + num_accept * stride_dp_s + tl.where(qrm, ti_row, 0), mask=qrm, other=0.0)
    q_row = tl.where((q_row >= 0.0) & (q_row <= 1.0), q_row, 0.0)
    diff = residual_scale * p_row - q_row
    val = tl.where(all_acc, p_row, tl.where(diff > 0.0, diff, 0.0))
    val = tl.where(kvalid, val, 0.0)
    norm_sum = tl.where(norm_sum < 0.0, tl.sum(val, axis=0), norm_sum)
    target_u = tl.load(UNIF + pid) * norm_sum
    # CDF in vocabulary order: cumulative mass of every id <= this one
    le = ti_row[None, :] <= ti_row[:, None]
    cum = tl.sum(tl.where(le & kvalid[None, :], val[None, :], 0.0), axis=1)
    hit = kvalid & (cum > target_u)
    final_token = tl.min(tl.where(hit, ti_row, V - 1), axis=0)

    last = tl.load(RIDX + pid * stride_ridx_b)
    tl.store(AIDX + pid * stride_aidx_b, last.to(AIDX.dtype.element_ty))
    for step in range(1, num_accept + 1):
        draft_token = tl.load(CAND + pid * stride_cand_b + step * stride_cand_s)
        tl.store(PRED + last, draft_token.to(PRED.dtype.element_ty))
        last = tl.load(RIDX + pid * stride_ridx_b + step * stride_ridx_s)
        tl.store(AIDX + pid * stride_aidx_b + step * stride_aidx_s, last.to(AIDX.dtype.element_ty))
    tl.store(ANUM + pid, num_accept.to(ANUM.dtype.element_ty))
    tl.store(PRED + last, final_token.to(PRED.dtype.element_ty))


def sparse_block_accept(*, topk, target_logits, candidates, draft_probs, sampling_info, retrieve_index, predicts,
                        accept_index, accept_token_num, uniform_samples, uniform_samples_final, p_out=None):
    """The stock block-verification decision from radix_topk's (values, ids) of every verify row. Writes predicts,
    accept_index and accept_token_num like _block_split_final_kernel."""
    tv, ti = topk
    bs, S = candidates.shape
    N, V = target_logits.shape
    K = tv.shape[1]
    tv = tv.contiguous()
    ti = ti.contiguous()
    temps = sampling_info.temperatures.reshape(-1)[:bs].to(torch.float32).contiguous()
    need_top_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    topp = (sampling_info.top_ps.reshape(-1)[:bs].to(torch.float32).contiguous() if need_top_p else temps)
    NT = triton.cdiv(V, FS_BLOCK)
    part = torch.empty((N, NT), dtype=torch.float32, device=target_logits.device)
    KP = max(16, triton.next_power_of_2(K))
    if need_top_p:
        _fullsum_kernel[(N, NT)](target_logits, tv, temps, part, V, target_logits.stride(0), S, K=K, KP=KP,
                                 BLOCK=FS_BLOCK, NT=NT, num_warps=8)
    _sparse_verify_kernel[(bs,)](
        tv, ti, temps, topp, part, draft_probs, candidates, retrieve_index, uniform_samples, uniform_samples_final,
        predicts, accept_index, accept_token_num, p_out if p_out is not None else part,
        draft_probs.stride(0), draft_probs.stride(1), candidates.stride(0), candidates.stride(1),
        retrieve_index.stride(0), retrieve_index.stride(1), accept_index.stride(0), accept_index.stride(1),
        uniform_samples.stride(0), uniform_samples.stride(1), V,
        NEED_TOP_P=need_top_p, K=K, KP=KP, S=S, SP=triton.next_power_of_2(S), NT=NT,
        NTP=triton.next_power_of_2(NT), STORE_P=p_out is not None, num_warps=4)
