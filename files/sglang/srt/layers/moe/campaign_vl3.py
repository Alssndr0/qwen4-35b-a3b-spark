# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/layers/moe/campaign_vl3.py; see PATCHES.md.
"""Learned verify-length predictor for VL1's cut (campaign patch vl3-v1, qwen4-35b-spark, DECISIONS VL3 rung 2).
Mounted at sglang/srt/layers/moe/campaign_vl3.py, next to campaign_vl1.py (any revision).

With SGLANG_CAMPAIGN_VL3_MODEL=PATH (a scripts/vl3_fit.py --save file; SGLANG_CAMPAIGN_VL3_NAME picks the model,
default the file's best), the DFLASH selector draft sampler (vl3-v1/dflash_worker_v2.py) runs predict() inside its
captured graph, right after the online estimator: per draft i (1..7) the conditional acceptance probability
p_i = sigmoid(bias_i + slope_i x logit(conf_i) + w_ent x H(q_i) + w_mar x margin(q_i) + w_prev x log q_{i-1}(d_{i-1})
              + <w_h, hidden[i - 1 + SHIFT]>),
the fitted logistic model of vl3_fit.py with its standardization folded into the weights. Every input is known before
d_i is drawn: the estimator's confidence of draft i, the selector row d_i is drawn from (it depends on d_{i-1}), the
probability of the previous draft, and the drafter's block hidden state (one parallel pass before any sampling). VL1's
choose() then reads these probabilities instead of the estimator's (same survival threshold; tau from the config).

reference() is vl3_fit.py's feats() + design() in torch, for the offline check (scripts/vl3_check.py)."""

import logging
import os

import torch
import triton
import triton.language as tl

MODEL = os.environ.get("SGLANG_CAMPAIGN_VL3_MODEL") or None
NAME = os.environ.get("SGLANG_CAMPAIGN_VL3_NAME") or None
ENABLED = MODEL is not None
_P = None
_log = logging.getLogger(__name__)


def fold(m, hidden_size):
    """Fitted model (vl3_fit.py --save entry) -> (bias [7], slope [7], wx [3], wh [H] or None, shift)."""
    w, b, mean, std = m["w"].double(), m["b"].double(), m["mean"].double(), m["std"].double()
    which = m["which"]
    bias = b + w[:7]
    slope = w[7:14]
    wx = torch.zeros(3, dtype=torch.float64)
    wh = None
    if which in ("B", "C"):
        wx = w[14:17] / std[14:17]
        bias = bias - (w[14:17] * mean[14:17] / std[14:17]).sum()
    if which == "C":
        assert w.numel() == 17 + hidden_size, (w.numel(), hidden_size)
        wh = w[17:] / std[17:]
        bias = bias - (w[17:] * mean[17:] / std[17:]).sum()
    return bias.float(), slope.float(), wx.float(), None if wh is None else wh.float(), int(m["shift"])


def load(device, hidden_size):
    """Load and fold the model once; returns its tau. Called from the sampler's __init__ (before graph capture)."""
    global _P
    if _P is not None:
        return _P["tau"]
    blob = torch.load(MODEL, map_location="cpu", weights_only=False)
    name = NAME or blob["best"]
    m = blob["models"][name]
    bias, slope, wx, wh, shift = fold(m, hidden_size)
    _P = {"bias": bias.to(device), "slope": slope.to(device), "wx": wx.to(device),
          "wh": (wh if wh is not None else torch.zeros(1)).to(device), "has_h": wh is not None, "shift": shift,
          "tau": float(m["tau"]), "name": name}
    _log.info("campaign vl3-v1: learned verify-length predictor %s from %s (hidden %s, shift %d, fitted tau %.2f)",
              name, MODEL, "yes" if wh is not None else "no", shift, _P["tau"])
    return _P["tau"]


@triton.jit
def _vl3_kernel(HS, CONF, Q, CAND, TOK, BIAS, SLOPE, WX, WH, OUT,
                s_hb, s_hr, s_cb, s_ck, s_qb, s_qk, s_qj, s_ab, s_ak, s_aj, s_tb, s_tk, s_ob, s_ok,
                H: tl.constexpr, BH: tl.constexpr, TOPK: tl.constexpr, SHIFT: tl.constexpr, HAS_H: tl.constexpr):
    b = tl.program_id(0)
    k = tl.program_id(1)
    c = tl.load(CONF + b * s_cb + k * s_ck).to(tl.float32)
    c = tl.minimum(tl.maximum(c, 1e-4), 1.0 - 1e-4)
    lg = tl.log(c / (1.0 - c))
    j = tl.arange(0, TOPK)
    q = tl.maximum(tl.load(Q + b * s_qb + k * s_qk + j * s_qj).to(tl.float32), 1e-9)
    ent = -tl.sum(q * tl.log(q), axis=0)
    m1 = tl.max(q, axis=0)
    i1 = tl.argmax(q, axis=0)
    m2 = tl.max(tl.where(j == i1, -1.0, q), axis=0)
    margin = m1 - m2
    # log q of the previous draft: draft k (1-based) = TOK[k - 1], drawn from selector row k - 1
    kp = tl.maximum(k - 1, 0)
    d = tl.load(TOK + b * s_tb + kp * s_tk)
    qp = tl.maximum(tl.load(Q + b * s_qb + kp * s_qk + j * s_qj).to(tl.float32), 1e-9)
    cp = tl.load(CAND + b * s_ab + kp * s_ak + j * s_aj)
    hit = cp == d
    nhit = tl.sum(hit.to(tl.int32), axis=0)
    pq = tl.where(nhit > 0, tl.sum(tl.where(hit, qp, 0.0), axis=0), 1.0)
    pq = tl.where(k > 0, tl.log(tl.maximum(pq, 1e-9)), 0.0)
    z = tl.load(BIAS + k) + tl.load(SLOPE + k) * lg + tl.load(WX) * ent + tl.load(WX + 1) * margin \
        + tl.load(WX + 2) * pq
    if HAS_H:
        acc = tl.zeros((BH,), dtype=tl.float32)
        row = HS + b * s_hb + (k + SHIFT) * s_hr
        for h0 in range(0, H, BH):
            hh = h0 + tl.arange(0, BH)
            acc += tl.load(row + hh).to(tl.float32) * tl.load(WH + hh)
        z += tl.sum(acc, axis=0)
    p = 1.0 / (1.0 + tl.exp(-z))
    tl.store(OUT + b * s_ob + k * s_ok, p)


def predict(hidden, conf, q_rows, cand, tokens, out):
    """hidden [bs, 8, H] (row-contiguous), conf [bs, 7], q_rows [bs, 7, K], cand [bs, 7, K], tokens [bs, 7] (drafts
    1..7) -> out [bs, 7] float32, conditional acceptance probability per draft. Graph-capturable (one launch)."""
    P = _P
    bs, gamma = conf.shape
    H = hidden.shape[-1]
    assert hidden.stride(-1) == 1 and H % 512 == 0
    _vl3_kernel[(bs, gamma)](
        hidden, conf, q_rows, cand, tokens, P["bias"], P["slope"], P["wx"], P["wh"], out,
        hidden.stride(0), hidden.stride(1), conf.stride(0), conf.stride(1),
        q_rows.stride(0), q_rows.stride(1), q_rows.stride(2), cand.stride(0), cand.stride(1), cand.stride(2),
        tokens.stride(0), tokens.stride(1), out.stride(0), out.stride(1),
        H=H, BH=512, TOPK=q_rows.shape[-1], SHIFT=P["shift"], HAS_H=P["has_h"], num_warps=4)
    return out


def reference(m, hidden, conf, q_rows, cand, drafts):
    """vl3_fit.py's math on one batch of dumped steps: hidden [n, 8, H], conf [n, 7], q [n, 7, K], cand [n, 7, K],
    drafts [n, 8] (anchor + 7) -> p [n, 7]."""
    n = conf.shape[0]
    conf = conf.float().clamp(1e-4, 1 - 1e-4)
    q = q_rows.float().clamp_min(1e-9)
    ent = -(q * q.log()).sum(-1)
    top2 = q.topk(2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    drafts = drafts.view(n, -1).long()
    cand = cand.long()
    prevq = torch.zeros(n, 7)
    for k in range(1, 7):
        hit = cand[:, k - 1] == drafts[:, k].unsqueeze(-1)
        prevq[:, k] = torch.where(hit.any(-1), (q[:, k - 1] * hit).sum(-1), torch.ones(n)).clamp_min(1e-9).log()
    x = torch.stack([conf.logit(), ent, margin, prevq], dim=2).reshape(n * 7, 4)
    h = hidden[:, m["shift"]:m["shift"] + 7].reshape(n * 7, -1)
    pos = torch.arange(7).repeat(n)
    oh = torch.nn.functional.one_hot(pos, 7).float()
    parts = [oh, oh * x[:, :1]]
    if m["which"] in "BC":
        parts.append(x[:, 1:4])
    if m["which"] == "C":
        parts.append(h.float())
    X = (torch.cat(parts, dim=1) - m["mean"]) / m["std"]
    return torch.sigmoid(X @ m["w"] + m["b"]).view(n, 7)
