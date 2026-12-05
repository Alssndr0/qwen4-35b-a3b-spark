# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/layers/moe/campaign_ms1.py; see PATCHES.md.
"""MS1 (campaign patch ms1-v1, qwen4-35b-spark, DECISIONS MS1): the routed experts' top-k sum folded into the shared-
expert gate kernel. Mounted at sglang/srt/layers/moe/campaign_ms1.py; on with SGLANG_CAMPAIGN_MS1=1.

Stock decode / verify MoE tail, per layer: moe_sum_reduce_kernel<bf16, 8> (out = bf16(scale x sum_k fp32(cache3[k])),
k in order) then _fused_gate_sigmoid_mul_add_kernel (out = gate x shared + out, gate = sigmoid(<h, w>)). Two launches;
here one: the gate kernel's program per token also sums its 8 expert rows in the same order and rounds to bf16 the
same way before the add, so the result is bitwise the stock one (same BLOCK_SIZE / num_warps for the dot's reduction
tree, the same expression for the gated add).

Plumbing: the MoE block (ms1-v1/qwen2_moe.py) arms a deferral before its routed experts run, when it will finish with
the fused gate (rows <= MAX_ROWS); fused_marlin_moe (ms1-v1/fused_marlin_moe.py) then skips moe_sum_reduce, parks
(cache3, scale) here and returns its unwritten output tensor; the block calls gate_sum_add() with that tensor as the
destination, or finish_sum() when it does not run the fused gate after all. Nothing else reads the routed output in
between on this path (TP 1, no reduce, no deferred finalize)."""

import logging
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_CAMPAIGN_MS1", "0") == "1"
MAX_ROWS = int(os.environ.get("SGLANG_CAMPAIGN_MS1_MAX_ROWS", "64"))
_armed = False
_pending = None
_logged = False
_log = logging.getLogger(__name__)


def arm(rows: int) -> bool:
    global _armed, _pending
    _pending = None
    _armed = ENABLED and 0 < rows <= MAX_ROWS
    return _armed


def take(cache3: torch.Tensor, scale, output: torch.Tensor) -> bool:
    """Called by fused_marlin_moe instead of moe_sum_reduce: park the expert rows when armed and supported."""
    global _armed, _pending
    if not _armed:
        return False
    _armed = False
    if not (cache3.dtype == torch.bfloat16 and cache3.dim() == 3 and cache3.is_contiguous()
            and cache3.shape[1] == 8 and output.is_contiguous() and output.dtype == torch.bfloat16
            and output.shape[0] == cache3.shape[0] and output.shape[-1] == cache3.shape[-1]):
        return False
    _pending = (cache3, 1.0 if scale is None else float(scale), output)
    return True


def pop():
    global _armed, _pending
    p, _pending, _armed = _pending, None, False
    return p


@triton.jit
def _ms1_gate_sum_add_kernel(
    hidden_states_ptr, gate_weight_ptr, shared_output_ptr, cache3_ptr, output_ptr, scale,
    hidden_dim: tl.constexpr, TOPK: tl.constexpr, BLOCK_SIZE: tl.constexpr, USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    row_offset = pid * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    w = tl.load(gate_weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if USE_PDL:  # the stock gate kernel's ordering: weight before the wait, activations after
        tl.extra.cuda.gdc_wait()
    h = tl.load(hidden_states_ptr + row_offset + offsets, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(shared_output_ptr + row_offset + offsets, mask=mask, other=0.0).to(tl.float32)
    # moe_sum_reduce_kernel<bf16, TOPK>: fp32 accumulation over k in order, x scale, round to bf16
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = pid * TOPK * hidden_dim
    for k in tl.static_range(TOPK):
        acc += tl.load(cache3_ptr + base + k * hidden_dim + offsets, mask=mask, other=0.0).to(tl.float32)
    acc = acc * scale
    f = acc.to(tl.bfloat16).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # _fused_gate_sigmoid_mul_add_kernel (DO_ADD, not GATE_ONLY)
    gate_val = tl.sigmoid(tl.sum(h * w, axis=0))
    result = gate_val * s
    result += f
    tl.store(output_ptr + row_offset + offsets, result, mask=mask)


def gate_sum_add(hidden_states, gate_weight, shared_output, pending):
    """out (the parked routed output tensor) = sigmoid(<h, w>) x shared + bf16(scale x sum_k cache3[:, k])."""
    global _logged
    cache3, scale, out = pending
    num_tokens, hidden_dim = hidden_states.shape
    assert hidden_states.is_contiguous() and gate_weight.is_contiguous() and shared_output.is_contiguous()
    assert shared_output.shape == out.shape == (num_tokens, hidden_dim)
    # the stock launch's config (_launch_fused_gate_sigmoid_mul): same BLOCK_SIZE and num_warps
    nw = max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4)
    from sglang.kernels.jit.utils import is_arch_support_pdl
    use_pdl = is_arch_support_pdl()
    _ms1_gate_sum_add_kernel[(num_tokens,)](
        hidden_states, gate_weight, shared_output, cache3, out, scale,
        hidden_dim=hidden_dim, TOPK=cache3.shape[1], BLOCK_SIZE=triton.next_power_of_2(hidden_dim), USE_PDL=use_pdl,
        num_warps=nw, **({"launch_pdl": True} if use_pdl else {}))
    if not _logged:
        _logged = True
        _log.info("campaign ms1-v1: routed top-k sum folded into the shared-expert gate kernel (rows <= %d)",
                  MAX_ROWS)
    return out


_warned = False


def warn_fallback():
    global _warned
    if not _warned:
        _warned = True
        _log.warning("campaign ms1-v1: routed output came back in other storage; stock sum + copy fallback")


def finish_sum(pending):
    """The stock sum, when the block does not end with the fused gate after all."""
    from sgl_kernel import moe_sum_reduce
    cache3, scale, out = pending
    moe_sum_reduce(cache3, out, scale)
    return out
