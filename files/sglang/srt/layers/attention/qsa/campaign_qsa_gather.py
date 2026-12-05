# New file in github.com/Alssndr0/qwen4-35b-a3b-spark (Apache-2.0), loaded by SGLang as python/sglang/srt/layers/attention/qsa/campaign_qsa_gather.py; see PATCHES.md.
"""QSA sparse decode / verify attention that reads the selected K/V in place from the KV pool (campaign
qwen4-35b-spark, revision qsa-gather-v1).

Stock path (qwen_sparse_attn_backend._forward_paged_attention on GB10): per row, count the valid indices, copy the
row's ~2,051 selected tokens of K and V into a packed scratch (_compact_kv: 8 verify rows x 2 KV heads x 2,051 x
256 x 2 tensors, read and written) and run FA varlen over it. Here: flash-decoding with a gather. Grid (row x KV head,
split): each program walks a slice of the row's index list, looks the token's slot up in req_to_token and reads K
and V straight from the pool, keeping an online softmax for the GQA group's query heads; a second kernel merges the
splits. Same math as the stock path (masked columns get exp2(-inf) = 0, P is rounded to the value dtype before P V
like FA), but a different summation order: not bitwise equal.

Semantics kept from the stock path: column j of row r is used iff 0 <= indices[r, j] < seq_lens[r] (the stock
compaction counts these and assumes they sit at the front, which expand_qsa_block_indices guarantees); causal with
one query per row is no mask; BF16 / FP16 pools only (FP8 and FP4 pools keep the stock path)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_gather_split(Q, K, V, R2T, RREQ, IDX, LENS, PO, PML, qk_scale, topk, split_cols,
                      sq_r, sq_h, sk_t, sk_h, sv_t, sv_h, sr2t, sidx,
                      KVH: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
                      S: tl.constexpr, H: tl.constexpr):
    rh = tl.program_id(0)
    sp = tl.program_id(1)
    row = rh // KVH
    kvh = rh % KVH
    length = tl.load(LENS + row)
    req = tl.load(RREQ + row).to(tl.int64)
    mi = tl.arange(0, BM)
    d = tl.arange(0, D)
    qh = kvh * G + mi
    q = tl.load(Q + row.to(tl.int64) * sq_r + qh[:, None] * sq_h + d[None, :], mask=(mi < G)[:, None], other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    c0 = sp * split_cols
    c1 = tl.minimum(c0 + split_cols, topk)
    for start in range(c0, c1, BN):
        cols = start + tl.arange(0, BN)
        pos = tl.load(IDX + row.to(tl.int64) * sidx + cols, mask=cols < c1, other=-1)
        valid = (pos >= 0) & (pos < length)
        slot = tl.load(R2T + req * sr2t + tl.where(valid, pos, 0), mask=valid, other=0).to(tl.int64)
        k = tl.load(K + slot[:, None] * sk_t + kvh * sk_h + d[None, :], mask=valid[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = tl.where(valid[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_use)
        p = tl.exp2(qk - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + slot[:, None] * sv_t + kvh * sv_h + d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = (row.to(tl.int64) * H + qh) * S + sp
    tl.store(PO + base[:, None] * D + d[None, :], acc, mask=(mi < G)[:, None])
    tl.store(PML + base * 2, m_i, mask=mi < G)
    tl.store(PML + base * 2 + 1, l_i, mask=mi < G)


@triton.jit
def _qsa_gather_merge(PO, PML, OUT, so_r, so_h, H: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                      D: tl.constexpr):
    rh = tl.program_id(0)
    row = rh // H
    h = rh % H
    s = tl.arange(0, SP)
    d = tl.arange(0, D)
    base = rh.to(tl.int64) * S + s
    m = tl.load(PML + base * 2, mask=s < S, other=float("-inf"))
    l = tl.load(PML + base * 2 + 1, mask=s < S, other=0.0)
    mx = tl.max(m, 0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    w = tl.exp2(m - mx)
    acc = tl.load(PO + base[:, None] * D + d[None, :], mask=(s < S)[:, None], other=0.0)
    num = tl.sum(acc * w[:, None], 0)
    den = tl.sum(l * w, 0)
    out = tl.where(den > 0, num / den, 0.0)
    tl.store(OUT + row.to(tl.int64) * so_r + h * so_h + d, out.to(OUT.dtype.element_ty))


def qsa_gather_attention(q, k_buffer, v_buffer, req_to_token, row_req, indices, seq_lens, scale,
                         split_cols=128, block_n=32, num_warps=4, num_stages=3):
    """q [rows, H, D]; k_buffer / v_buffer [pool tokens, KVH, D]; req_to_token [reqs, ctx]; row_req [rows] (the
    request pool index of each row); indices [rows, topk] logical positions (-1 or >= seq_len: unused);
    seq_lens [rows]. Returns [rows, H, D] in q's dtype. Graph-safe: no host sync, shapes fixed by rows and topk."""
    rows, H, D = q.shape
    KVH = k_buffer.shape[1]
    G = H // KVH
    topk = indices.shape[1]
    S = triton.cdiv(topk, split_cols)
    po = torch.empty((rows * H * S, D), dtype=torch.float32, device=q.device)
    pml = torch.empty((rows * H * S, 2), dtype=torch.float32, device=q.device)
    out = torch.empty((rows, H, D), dtype=q.dtype, device=q.device)
    _qsa_gather_split[(rows * KVH, S)](
        q, k_buffer, v_buffer, req_to_token, row_req, indices, seq_lens, po, pml,
        float(scale) * 1.4426950408889634, topk, split_cols,
        q.stride(0), q.stride(1), k_buffer.stride(0), k_buffer.stride(1), v_buffer.stride(0), v_buffer.stride(1),
        req_to_token.stride(0), indices.stride(0),
        KVH=KVH, G=G, BM=max(16, triton.next_power_of_2(G)), BN=block_n, D=D, S=S, H=H,
        num_warps=num_warps, num_stages=num_stages)
    _qsa_gather_merge[(rows * H,)](po, pml, out, out.stride(0), out.stride(1), H=H, S=S,
                                   SP=max(2, triton.next_power_of_2(S)), D=D, num_warps=4)
    return out
