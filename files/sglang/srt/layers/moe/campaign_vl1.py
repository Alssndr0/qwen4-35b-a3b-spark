# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/layers/moe/campaign_vl1.py; see PATCHES.md.
"""Device-side verify length for one request (campaign patch vl1-v2 = vl1-v1 + a live switch, qwen4-35b-spark, DECISIONS VL1).
Mounted at sglang/srt/layers/moe/campaign_vl1.py.

The DFLASH worker (vl1-v1/dflash_worker_v2.py) picks, per decode step and on the device, how many of the 7 drafts
the target verifies (m), from the drafter's per-draft acceptance confidences (the online estimator of cap-accept):
  - threshold policy (SGLANG_CAMPAIGN_VL1_TAU=t): m = number of drafts whose survival (cumulative product) >= t;
  - rate policy (SGLANG_CAMPAIGN_VL1_LAM=l): m = argmax_m sum_{i<=m} survival_i - l x COST[m] (COST from
    SGLANG_CAMPAIGN_VL1_COST, 8 comma-separated ms values for 1..8 verified rows).
It writes LEN[0] = m + 1 before the target verify and resets it to NO_CUT after. TopK (vl1-v1/topk.py) calls
reroute() on every 8-row routing: rows r >= LEN copy row LEN - 1's expert ids and weights, so the routed-expert union
of the step is the union of its first LEN rows (rows past the cut feed nothing the accept step keeps: the worker
caps acceptance at m and takes the bonus from row m; rows < LEN are unchanged because attention and GDN are causal).
Outside a verify LEN is NO_CUT and reroute() changes nothing.

vl1-v2 adds a live switch for in-boot class D checks (DECISIONS VL1 amendment 3): with SGLANG_CAMPAIGN_VL1_LIVE=PATH
the policy is read from PATH (JSON {"tau": t} or {"lam": l}) when its mtime changes, checked at most once a second
from choose(). tau 0 verifies every draft (survival >= 0 always), the static baseline with the VL1 code path on."""

import json
import logging
import os
import time

import torch
import triton
import triton.language as tl

NO_CUT = 1 << 30
ROWS = 8


def _env_float(name):
    v = os.environ.get(name)
    return None if v in (None, "") else float(v)


TAU = _env_float("SGLANG_CAMPAIGN_VL1_TAU")
LAM = _env_float("SGLANG_CAMPAIGN_VL1_LAM")
COST = [float(x) for x in os.environ.get("SGLANG_CAMPAIGN_VL1_COST", "").split(",") if x] or None
LIVE = os.environ.get("SGLANG_CAMPAIGN_VL1_LIVE") or None
ENABLED = TAU is not None or LAM is not None or LIVE is not None
if LIVE is not None and TAU is None and LAM is None:
    TAU = 0.0
_live_check = 0.0
_live_mtime = None
_log = logging.getLogger(__name__)


def _poll_live():
    global TAU, LAM, _live_check, _live_mtime
    now = time.monotonic()
    if now - _live_check < 1.0:
        return
    _live_check = now
    try:
        mt = os.stat(LIVE).st_mtime_ns
        if mt == _live_mtime:
            return
        cfg = json.load(open(LIVE))
    except (OSError, ValueError):
        return
    _live_mtime = mt
    if "tau" in cfg:
        TAU, LAM = float(cfg["tau"]), None
    elif "lam" in cfg:
        TAU, LAM = None, float(cfg["lam"])
    _log.info("campaign vl1-v2: live policy tau %s lam %s", TAU, LAM)
_LEN = None
_COST_T = None


def len_buffer(device) -> torch.Tensor:
    global _LEN
    if _LEN is None:
        _LEN = torch.full((1,), NO_CUT, dtype=torch.int32, device=device)
    return _LEN


@triton.jit
def _reroute_kernel(IDS, W, LEN, ROWS_: tl.constexpr, K: tl.constexpr):
    n = tl.load(LEN).to(tl.int32)
    r = tl.arange(0, ROWS_)
    k = tl.arange(0, K)
    src = tl.minimum(r, n - 1)
    take = (r >= n)[:, None] & (k[None, :] < K)
    ids = tl.load(IDS + src[:, None] * K + k[None, :])
    w = tl.load(W + src[:, None] * K + k[None, :])
    tl.store(IDS + r[:, None] * K + k[None, :], ids, mask=take)
    tl.store(W + r[:, None] * K + k[None, :], w, mask=take)


def reroute(topk_output):
    """In place on an 8-row standard top-k output; returns it."""
    ids, w = topk_output.topk_ids, topk_output.topk_weights
    if ids.shape[0] != ROWS or not ids.is_contiguous() or not w.is_contiguous():
        return topk_output
    k = ids.shape[1]
    if k & (k - 1):
        return topk_output
    _reroute_kernel[(1,)](ids, w, len_buffer(ids.device), ROWS_=ROWS, K=k, num_warps=1)
    return topk_output


def choose(confidence: torch.Tensor) -> torch.Tensor:
    """confidence [1, 7] (conditional acceptance probability per draft) -> verify rows [1] int32, on the device."""
    global _COST_T
    if LIVE is not None:
        _poll_live()
    s = torch.cumprod(confidence.float(), dim=1)
    if TAU is not None:
        m = (s >= TAU).sum(dim=1)
    else:
        if _COST_T is None:
            _COST_T = torch.tensor(COST, dtype=torch.float32, device=confidence.device)
        gain = torch.cat((torch.zeros_like(s[:, :1]), torch.cumsum(s, dim=1)), dim=1)  # [1, 8]: m = 0..7
        m = torch.argmax(gain - LAM * _COST_T[None, :], dim=1)
    return (m + 1).to(torch.int32)
