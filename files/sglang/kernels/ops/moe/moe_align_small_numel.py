# Modified by github.com/Alssndr0/qwen4-35b-a3b-spark from SGLang's python/sglang/kernels/ops/moe/moe_align_small_numel.py (Apache-2.0); changes listed in PATCHES.md.
"""Single-launch moe_align for tiny batches with many experts.

Campaign patch sk1-v1 (qwen4-35b-spark, DECISIONS SK1): vl1-v3's file (the cut, used only when the mounted
campaign_vl1 has align_cut) plus _moe_align_fast_kernel, on with SGLANG_CAMPAIGN_FAST_ALIGN=1: the same outputs on
the region consumers read (num_tokens_post_pad and the inactive-prefix count, expert_ids of the used blocks,
sorted_token_ids below the total), without the stock kernel's [NB, NP] block-ownership matrix (NB = 256 here) and
its fill-then-scatter pass: each bucket's representative pair writes its own blocks' expert id and its own pad slots
(disjoint addresses, no barrier). Interpreter check: scripts/sk1_align_check.py.

Campaign patch vl1-v3 (qwen4-35b-spark, DECISIONS VL2): with HAS_CUT, pairs of rows >= LEN[0] (VL1's device-side verify
length) are bucketed under row LEN - 1's expert id of the same slot, so the step's expert union is the union of its
first LEN rows (vl1-v1 did this with a separate reroute kernel between route_warp and this kernel). LEN = NO_CUT
outside a verify: unchanged behaviour.

The CUDA small-batch align kernel is gated to ``num_experts <= 64`` (its shared
memory grows as O(threads x experts)), so bs=1 decode on a MoE with a wider
expert dimension always paid the generic two-kernel (align + count_and_sort)
path. This kernel covers that corner in a single launch, at any expert count,
for ``numel <= SMALL_NUMEL_LIMIT``.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

# Largest numel routed to this kernel. Its [NP, NP] pairwise tensors fit in
# registers at NP=64 (~4 us, on par with the two CUDA launches it replaces) but
# spill to local memory at NP=256 (~230 us measured).
SMALL_NUMEL_LIMIT = 64

import logging as _logging  # noqa: E402
import os as _os  # noqa: E402

_FAST = _os.environ.get("SGLANG_CAMPAIGN_FAST_ALIGN", "0") == "1"  # campaign sk1-v1
_FAST_WARPS = int(_os.environ.get("SGLANG_CAMPAIGN_FAST_ALIGN_WARPS", "4"))
_fast_logged = False


def _log_fast():
    global _fast_logged
    if not _fast_logged:
        _fast_logged = True
        _logging.getLogger(__name__).info("campaign sk1-v1: fast moe_align (no block-ownership matrix), %d warps",
                                          _FAST_WARPS)


@triton.jit
def _moe_align_small_numel_kernel(
    topk_ids_ptr,  # [numel] int, flattened (token, slot) expert ids, -1 = filtered
    sorted_token_ids_ptr,  # [max_num_tokens_padded] int32
    expert_ids_ptr,  # [max_num_m_blocks] int32
    num_tokens_post_pad_ptr,  # [1] or [2] int32
    num_experts,  # E + 1 (the "+1 offset" convention's bucket count)
    block_size,
    numel,
    NP: tl.constexpr,  # power-of-2 >= numel
    NB: tl.constexpr,  # power-of-2 >= max blocks used
    USE_GDC: tl.constexpr = False,
    WRITE_INACTIVE_PREFIX_COUNT: tl.constexpr = False,
    CUT_LEN_ptr=None,
    TOPK: tl.constexpr = 1,
    HAS_CUT: tl.constexpr = False,
):
    """Single-CTA moe_align for tiny batches with MANY experts.

    Everything works on the PAIR axis ([NP, NP] pairwise comparisons plus a
    rank-0 representative per bucket) -- an expert-axis formulation (histogram
    / cumsum over ~1k buckets) is ~3x more single-SM work and measured slower
    than the two-kernel path it replaces.

    Reference semantics reproduced:
    - "+1 offset" convention: expert -1 (EP-filtered) maps to bucket 0 and its
      blocks get expert_ids = -1 (skipped by fused_moe's filter_expert);
    - every bucket is padded to a block_size multiple, offsets in bucket order;
    - pad slots inside [0, num_tokens_post_pad) hold `numel`.

    Intended deviations, both invisible to fused_moe:
    - intra-bucket order is stable in pair index (the reference's atomicAdd
      order is scheduling-dependent; every pair writes its own output row);
    - sorted_token_ids beyond num_tokens_post_pad is left unwritten (the
      reference pre-fills the whole buffer; consumers only read below the
      published total).
    """
    if USE_GDC:
        # Consumer side of the router top-k that produced topk_ids.
        tl.extra.cuda.gdc_wait()

    offs_p = tl.arange(0, NP)
    mask_p = offs_p < numel
    if HAS_CUT:
        n_cut = tl.load(CUT_LEN_ptr).to(tl.int32)
        row = offs_p // TOPK
        src = tl.where(row >= n_cut, (n_cut - 1) * TOPK + offs_p % TOPK, offs_p)
        ids = tl.load(topk_ids_ptr + src, mask=mask_p, other=-2)
    else:
        ids = tl.load(topk_ids_ptr + offs_p, mask=mask_p, other=-2)
    # Padded lanes get an out-of-range bucket and are masked out everywhere.
    bucket = tl.where(mask_p, (ids + 1).to(tl.int32), num_experts)

    # Pairwise stats: stable rank within the bucket and bucket population.
    same = (bucket[None, :] == bucket[:, None]) & mask_p[None, :] & mask_p[:, None]
    earlier = offs_p[None, :] < offs_p[:, None]
    rank = tl.sum((same & earlier).to(tl.int32), axis=1)  # [NP]
    cnt = tl.sum(same.to(tl.int32), axis=1)  # [NP], own-bucket population
    padded_cnt = ((cnt + block_size - 1) // block_size) * block_size
    is_rep = (rank == 0) & mask_p  # one representative pair per bucket

    # Bucket-ordered exclusive offsets: sum the padded counts of every
    # representative with a strictly smaller bucket id.
    smaller_rep = (bucket[None, :] < bucket[:, None]) & is_rep[None, :]
    excl = tl.sum(smaller_rep.to(tl.int32) * padded_cnt[None, :], axis=1)  # [NP]

    total = tl.sum(tl.where(is_rep, padded_cnt, 0), axis=0)
    tl.store(num_tokens_post_pad_ptr, total.to(tl.int32))
    if WRITE_INACTIVE_PREFIX_COUNT:
        inactive_blocks = tl.sum(
            tl.where(is_rep & (bucket == 0), padded_cnt // block_size, 0), axis=0
        )
        tl.store(num_tokens_post_pad_ptr + 1, inactive_blocks.to(tl.int32))

    # expert_ids per used block: representative r owns blocks
    # [excl[r], excl[r] + padded_cnt[r]); the written id is bucket - 1
    # (bucket 0 = filtered -> -1).
    offs_b = tl.arange(0, NB)
    block_start = offs_b * block_size
    in_range = (
        (block_start[:, None] >= excl[None, :])
        & (block_start[:, None] < (excl + padded_cnt)[None, :])
        & is_rep[None, :]
    )
    eid = tl.sum(in_range.to(tl.int32) * (bucket[None, :] - 1), axis=1)
    tl.store(expert_ids_ptr + offs_b, eid.to(tl.int32), mask=block_start < total)

    # Fill the used region's pad slots with `numel`, then scatter the real
    # pair indices over them. The barrier is required: fill and scatter run on
    # different warps of this CTA, and a scatter store must not be overtaken
    # by a later-warp fill store to the same address.
    n_fill = (total + NP - 1) // NP
    for it in range(n_fill):
        f_offs = it * NP + offs_p
        tl.store(
            sorted_token_ids_ptr + f_offs,
            tl.full([NP], 0, tl.int32) + numel,
            mask=f_offs < total,
        )
    tl.debug_barrier()
    pos = excl + rank
    tl.store(sorted_token_ids_ptr + pos, offs_p.to(tl.int32), mask=mask_p)

    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()



@triton.jit
def _moe_align_fast_kernel(
    topk_ids_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_pad_ptr, num_experts, numel,
    CUT_LEN_ptr, NP: tl.constexpr, BS: tl.constexpr, MAXB: tl.constexpr, TOPK: tl.constexpr,
    HAS_CUT: tl.constexpr, USE_GDC: tl.constexpr, WRITE_INACTIVE_PREFIX_COUNT: tl.constexpr,
):
    """sk1-v1: the stock kernel's semantics (see _moe_align_small_numel_kernel), block size BS constexpr."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    offs_p = tl.arange(0, NP)
    mask_p = offs_p < numel
    if HAS_CUT:
        n_cut = tl.load(CUT_LEN_ptr).to(tl.int32)
        row = offs_p // TOPK
        src = tl.where(row >= n_cut, (n_cut - 1) * TOPK + offs_p % TOPK, offs_p)
        ids = tl.load(topk_ids_ptr + src, mask=mask_p, other=-2)
    else:
        ids = tl.load(topk_ids_ptr + offs_p, mask=mask_p, other=-2)
    bucket = tl.where(mask_p, (ids + 1).to(tl.int32), num_experts)
    same = (bucket[None, :] == bucket[:, None]) & mask_p[None, :] & mask_p[:, None]
    earlier = offs_p[None, :] < offs_p[:, None]
    rank = tl.sum((same & earlier).to(tl.int32), axis=1)
    cnt = tl.sum(same.to(tl.int32), axis=1)
    padded_cnt = ((cnt + BS - 1) // BS) * BS
    is_rep = (rank == 0) & mask_p
    smaller_rep = (bucket[None, :] < bucket[:, None]) & is_rep[None, :]
    excl = tl.sum(smaller_rep.to(tl.int32) * padded_cnt[None, :], axis=1)
    total = tl.sum(tl.where(is_rep, padded_cnt, 0), axis=0)
    tl.store(num_tokens_post_pad_ptr, total.to(tl.int32))
    if WRITE_INACTIVE_PREFIX_COUNT:
        inactive_blocks = tl.sum(tl.where(is_rep & (bucket == 0), padded_cnt // BS, 0), axis=0)
        tl.store(num_tokens_post_pad_ptr + 1, inactive_blocks.to(tl.int32))
    # each representative owns blocks [excl / BS, (excl + padded_cnt) / BS) and the pad slots
    # [excl + cnt, excl + padded_cnt) of its bucket; every pair writes its own slot excl + rank
    eid = (bucket - 1).to(tl.int32)
    first_blk = excl // BS
    nblk = padded_cnt // BS
    for j in tl.static_range(MAXB):
        tl.store(expert_ids_ptr + first_blk + j, eid, mask=is_rep & (j < nblk))
    pad0 = excl + cnt
    npad = padded_cnt - cnt
    for t in tl.static_range(BS - 1):
        tl.store(sorted_token_ids_ptr + pad0 + t, tl.full([NP], 0, tl.int32) + numel, mask=is_rep & (t < npad))
    tl.store(sorted_token_ids_ptr + excl + rank, offs_p.to(tl.int32), mask=mask_p)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def moe_align_small_numel(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    *,
    write_inactive_prefix_count: bool = False,
) -> None:
    """Align and sort expert token ids into block-padded buffers, in one launch.

    Buffer contract matches ``sglang.kernels.ops.moe.moe_align_block_size``
    (minus its ``cumsum_buffer``, which a single CTA does not need):
    ``num_experts`` is the bucket count ``E + 1`` under the "+1 offset"
    convention, and the three output buffers are written in place.

    Callers gate on ``topk_ids.numel() <= SMALL_NUMEL_LIMIT``; the kernel stays
    correct above it, but its pairwise tensors spill and it stops being faster
    than the two-kernel path.
    """
    if write_inactive_prefix_count:
        assert num_tokens_post_pad.shape == (2,)
        assert num_tokens_post_pad.dtype == torch.int32
        assert num_tokens_post_pad.device == topk_ids.device
        assert num_tokens_post_pad.is_contiguous()
        assert num_tokens_post_pad.data_ptr() % 8 == 0
    numel = topk_ids.numel()
    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    try:  # campaign vl1-v3's cut (align_cut absent before vl1-v3, the module absent without VL1)
        from sglang.srt.layers.moe import campaign_vl1 as _vl1

        _align_cut = getattr(_vl1, "align_cut", None)
    except ImportError:
        _align_cut = None
    cut = _align_cut(topk_ids) if _align_cut is not None else None
    if _FAST and block_size <= 16:  # campaign sk1-v1
        _log_fast()
        _moe_align_fast_kernel[(1,)](
            topk_ids, sorted_token_ids, expert_ids, num_tokens_post_pad, num_experts, numel,
            cut[0] if cut is not None else topk_ids,
            NP=triton.next_power_of_2(max(numel, 2)), BS=block_size,
            MAXB=triton.cdiv(triton.next_power_of_2(max(numel, 2)), block_size),
            TOPK=cut[1] if cut is not None else 1, HAS_CUT=cut is not None,
            USE_GDC="USE_GDC" in pdl_kwargs, WRITE_INACTIVE_PREFIX_COUNT=write_inactive_prefix_count,
            num_warps=_FAST_WARPS, **({"launch_pdl": True} if "launch_pdl" in pdl_kwargs else {}),
        )
        return
    if cut is not None:
        pdl_kwargs.update(CUT_LEN_ptr=cut[0], TOPK=cut[1], HAS_CUT=True)
    _moe_align_small_numel_kernel[(1,)](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        num_experts,
        block_size,
        numel,
        NP=triton.next_power_of_2(max(numel, 2)),
        NB=triton.next_power_of_2(max(expert_ids.numel(), 2)),
        WRITE_INACTIVE_PREFIX_COUNT=write_inactive_prefix_count,
        num_warps=4,
        **pdl_kwargs,
    )
