# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/speculative/campaign_eg1.py; see PATCHES.md.
"""EG1 graph B (campaign patch eg1-v1, qwen4-35b-spark, DECISIONS EG1): the DFLASH worker's post-verify GDN / PLE state
commit (_update_target_mamba_state_after_verify: index math, cursor advance, compact commit, finish, conv-window and
PLE scatters, ~25 small eager kernels per step) replayed as one CUDA graph.
Mounted at sglang/srt/speculative/campaign_eg1.py; on with SGLANG_CAMPAIGN_EG1_GRAPH_B=1.

Safety: the commit reads the verify's state slots from the linear backend's forward metadata. A graph bakes their
addresses, so it is used only when every slot tensor IS one of the backend's persistent cuda-graph buffers
(state_indices_list[j], mamba_track_indices_buf, replayssm_ring_indices_list[j]): the verify ran as a captured graph
and refreshed those buffers in place. Everything else the commit touches is a persistent pool tensor. The step's
three inputs (seq lens before and after, commit lengths) are copied into static buffers before each replay. Any
other case (eager verify, pipeline-parallel source rows, commit-metadata mode, an unknown buffer) runs the stock
eager commit. Graphs are keyed by (bs, buffer index j, has_track); each key runs eager WARM times first, then is
captured once (capture records without executing) and replayed from then on."""

import logging
import os
from types import SimpleNamespace

import torch

ENABLED = os.environ.get("SGLANG_CAMPAIGN_EG1_GRAPH_B", "0") == "1"
WARM = int(os.environ.get("SGLANG_CAMPAIGN_EG1_WARM", "3"))
MAX_GRAPHS = 16
_log = logging.getLogger(__name__)
_graphs = {}
_seen = {}
_pool = None
_stream = None
_index = None
_stats = {"replay": 0, "eager": 0}


def _buffer_index(lb):
    """{data_ptr: ("work" | "ring", j)} of the linear backend's persistent graph buffers, built once."""
    global _index
    if _index is None:
        idx = {}
        for j, t in enumerate(getattr(lb, "state_indices_list", None) or []):
            idx[t.data_ptr()] = ("work", j)
        for j, t in enumerate(getattr(lb, "replayssm_ring_indices_list", None) or []):
            idx[t.data_ptr()] = ("ring", j)
        tb = getattr(lb, "mamba_track_indices_buf", None)
        if tb is not None:
            idx[tb.data_ptr()] = ("track", 0)
        _index = idx
    return _index


def _key(worker, batch, bs):
    """The graph key when the commit's slots are all persistent graph buffers, else None."""
    attn = worker.target_worker.model_runner.attn_backend
    lb = getattr(attn, "linear_attn_backend", None)
    if lb is None or not getattr(lb, "state_indices_list", None):
        return None
    has_track = batch.mamba_track_indices is not None
    try:
        slots = attn.forward_state_slots(bs, batch.mamba_track_indices)
    except AssertionError:
        return None
    idx = _buffer_index(lb)
    w = idx.get(slots.working.data_ptr())
    if w is None or w[0] != "work":
        return None
    if has_track and (slots.track is None or idx.get(slots.track.data_ptr(), ("", 0))[0] != "track"):
        return None
    if slots.ring is not None:
        r = idx.get(slots.ring.data_ptr())
        if r is None or r[0] != "ring" or r[1] != w[1]:
            return None
    return (bs, w[1], has_track)


def _capture(worker, batch, key, pre, post, cl, eager_fn):
    global _pool, _stream
    st = SimpleNamespace(pre=pre.clone(), post=post.clone(), cl=cl.clone(), graph=torch.cuda.CUDAGraph())
    if _pool is None:
        _pool = torch.cuda.graph_pool_handle()
        _stream = torch.cuda.Stream()
    _stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(st.graph, pool=_pool, stream=_stream, capture_error_mode="thread_local"):
        eager_fn(batch=batch, seq_lens_pre_verify=st.pre, seq_lens_post_verify=st.post, commit_lens=st.cl)
    torch.cuda.current_stream().wait_stream(_stream)
    _log.info("campaign eg1-v1: graph B captured for (bs %d, buffer %d, track %s); %d graphs", key[0], key[1],
              key[2], len(_graphs) + 1)
    return st


def commit(worker, batch, seq_lens_pre_verify, seq_lens_post_verify, commit_lens, eager_fn):
    """Run the post-verify state commit through graph B when safe; returns False when the caller must run it eagerly."""
    if not ENABLED or getattr(worker, "_use_commit_metadata", False) or torch.cuda.is_current_stream_capturing():
        return False
    from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
    if pp_spec_stable_rows_enabled():
        return False
    bs = int(commit_lens.shape[0])
    key = _key(worker, batch, bs)
    if key is None:
        _stats["eager"] += 1
        return False
    sig = (key, seq_lens_pre_verify.dtype, seq_lens_post_verify.dtype, commit_lens.dtype)
    st = _graphs.get(sig)
    if st is None:
        n = _seen[sig] = _seen.get(sig, 0) + 1
        if n <= WARM or len(_graphs) >= MAX_GRAPHS:
            _stats["eager"] += 1
            return False
        st = _graphs[sig] = _capture(worker, batch, key, seq_lens_pre_verify, seq_lens_post_verify, commit_lens,
                                     eager_fn)
    st.pre.copy_(seq_lens_pre_verify)
    st.post.copy_(seq_lens_post_verify)
    st.cl.copy_(commit_lens)
    st.graph.replay()
    _stats["replay"] += 1
    if _stats["replay"] in (1, 1000, 100000):
        _log.info("campaign eg1-v1: graph B replays %d, eager commits %d", _stats["replay"], _stats["eager"])
    return True
