# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/layers/moe/campaign_mo1.py; see PATCHES.md.
"""MO1 (campaign patch mo1-v1, qwen4-35b-spark, DECISIONS MO1): the shared expert enqueued behind a point of the routed
chain. Mounted at sglang/srt/layers/moe/campaign_mo1.py; on with SGLANG_CAMPAIGN_MO1=1; the point with
SGLANG_CAMPAIGN_MO1_AT=gate (default: right after the router GEMV) or align (right after moe_align).

Stock decode / verify MoE fork (qwen2_moe.py forward_normal_dual_stream): the shared expert (INT8 Marlin gate_up 2 MB,
act, down 1 MB, 48 CTAs) starts on the main stream with the routed chain on the alt stream (router GEMV 1 MB, 16 CTAs
-> route_warp -> reroute -> workspace fill -> moe_align -> Marlin MoE). c4hbvg trace, per MoE layer: the router GEMV
takes 14.6 us sharing DRAM with the shared gate_up (3 MB in ~17 us), then the latency-bound routing tail (~9 us of
one-CTA kernels) runs while DRAM carries only the shared down (1 MB in 14 us); the first Marlin MoE kernel starts
26.8 us after the router. With AT=gate the router GEMV runs alone and the shared expert streams during the routing
tail; with AT=align the shared expert waits for the whole chain (its bytes then compete with the expert GEMMs).
The main stream waits on an event recorded on the routed stream at that point. Only the order of independent work
changes: outputs are bitwise the stock ones."""

import logging
import os

import torch

ENABLED = os.environ.get("SGLANG_CAMPAIGN_MO1", "0") == "1"
AT = os.environ.get("SGLANG_CAMPAIGN_MO1_AT", "gate")
_armed = False
_event = None
_logged = False
_log = logging.getLogger(__name__)


def arm() -> bool:
    global _armed, _event
    _event = None
    _armed = ENABLED
    return _armed


def mark(point: str):
    """Called on the routed stream after the router GEMV (point "gate", qwen2_moe) and after the alignment (point
    "align", fused_marlin_moe): record the event on the current (routed) stream at the configured point."""
    global _armed, _event
    if not _armed or point != AT:
        return
    _armed = False
    _event = torch.cuda.Event()
    _event.record(torch.cuda.current_stream())


def pop():
    global _armed, _event, _logged
    e, _event, _armed = _event, None, False
    if e is not None and not _logged:
        _logged = True
        _log.info("campaign mo1-v1: shared expert enqueued after the routed chain's %s", AT)
    return e
