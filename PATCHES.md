# What is changed

Every change to SGLang in this recipe: the environment switches `run.sh` sets, the launch flags they depend on, the 27
mounted code files and the two data files, the code that is present but switched off, and what each change does to
the model's outputs. Line counts are `diff -u` against the same file in the pinned image
(`lmsysorg/sglang:qwen4-arm64-ee7b5f2`), without the one-line notice at the top of each file. The short tags in
brackets (GA1, VL1...) are the names the changes had during tuning; the code comments use them too.

## Environment switches

Apart from `SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES`, which stock SGLang reads, every `SGLANG_CAMPAIGN_*` and
`SGLANG_DFLASH_HOT_TOKENS` switch is read only by the files in `files/sglang/`.

| Switch | Value | What it does | Files |
|---|---|---|---|
| `HF_HUB_OFFLINE` | 1 | No Hugging Face lookups: both models load from the mounted folders. | (library setting) |
| `PYTHONUNBUFFERED` | 1 | Log output is not buffered. | |
| `SGLANG_DFLASH_HOT_TOKENS` | `/draftvocab/hot49152_mix.pt` | The drafter scores only these 49,152 of the 248,320 target tokens, with a copy of those rows of the target LM head, and maps its candidates back to target ids [D1]. | `srt/models/dflash.py`, `srt/layers/quantization/modelopt_quant.py` |
| `SGLANG_CAMPAIGN_QSA_GATHER` | 1 | Sparse attention (QSA) in decode and verify reads the selected K/V rows in place from the KV pool with a Triton flash-decoding kernel, instead of copying them to a scratch buffer first [GA1]. | `qwen_sparse_attn_backend.py`, `qsa/campaign_qsa_gather.py` |
| `SGLANG_CAMPAIGN_DRAFT_FP8` | 1 | The drafter's MLP, o_proj and pruned head run as per-channel FP8 weights through FP8 Marlin (W8A16) [DF2]. | `dflash.py` |
| `SGLANG_CAMPAIGN_W8_DENSE` | a regex (see `run.sh`) | Target linears whose names match become per-channel INT8 weights with BF16 activations at load: the linear-attention and full-attention projections, the shared-expert MLP, the per-layer-embedding key and value projections and the sparse-attention indexer projection; never the vision tower or MTP. 172 layers in the boot log [C2, W8X]. | `modelopt_quant.py` |
| `SGLANG_CAMPAIGN_W8_FORMAT` | int8 | INT8 rather than FP8 for those layers. | `modelopt_quant.py` |
| `SGLANG_CAMPAIGN_W8_LMHEAD` | 1 | The target LM head becomes per-row INT8 too. Its BF16 rows for the drafter's tokens are kept first, so the drafter's head is unchanged [C2]. | `modelopt_quant.py`, `dflash.py` |
| `SGLANG_CAMPAIGN_HC_W8` | 1 | Per-row INT8 copies of the hyper-connection mix weights, used for batches of up to 16 rows; prefill keeps BF16 [C3]. | `kernels/ops/gemm/hc_mix.py`, `srt/layers/hyperconnection.py` |
| `SGLANG_CAMPAIGN_PUBLISH_EARLY` | 1 | The DFlash worker publishes the new sequence lengths right after acceptance, before it launches the linear-attention state commit, so the host prepares the next step while the commit runs [PE1]. | `speculative/dflash_worker_v2.py` |
| `SGLANG_CAMPAIGN_SWA_FAST_PLAN` | 1 | The drafter's two sliding-window FlashInfer wrappers use the sync-free `fast_prefill_plan`, with lengths computed on the host instead of three device-to-host reads per plan [SP1]. | `layers/attention/flashinfer_backend.py` |
| `SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES` | 3 | Stock switch (default 2): pipeline stages of the linear-attention (GDN) ReplaySSM verify kernel [GV1]. | stock `linear/gdn_backend.py` |
| `SGLANG_CAMPAIGN_GDN_VERIFY_WARPS` | 2 | Warps for that verify kernel (stock 1) [GV1]. | `linear/gdn_backend.py` |
| `SGLANG_CAMPAIGN_HC_CHAIN` | 1 | Hyper-connection mix and combine for batches of up to 16 rows run as two deterministic mix kernels plus one kernel that fuses the combine with the next RMSNorm; with `HC_W8`, the INT8 versions [HXW8]. | `hyperconnection.py`, `kernels/ops/gemm/hc_chain.py` |
| `SGLANG_CAMPAIGN_GEMV_SPLIT_CTAS` | 0 | Turns off the GEMV's split-K kernel. With the file's new minimum width of 16 columns, narrow BF16 projections such as `in_proj_ba` (64 columns) move from cuBLAS to the plain Triton GEMV [BA1]. | `kernels/ops/gemm/sm12x_bf16_gemv.py` |
| `SGLANG_CAMPAIGN_VL1_TAU` | 0.11 | Verify length chosen on the GPU [VL1]. With one request running, the target verifies only the drafted tokens whose predicted survival is at least 0.11, plus one more. Rows past that cut copy the last kept row's expert routing, and acceptance stops there. | `moe/campaign_vl1.py`, `moe/topk.py`, `dflash_worker_v2.py` |
| `SGLANG_CAMPAIGN_VL3_MODEL` | `/vl3/vl3_models.pt` | A small fitted logistic model predicts each drafted token's acceptance inside the drafter's CUDA graph; VL1's cut uses these predictions [VL3]. | `moe/campaign_vl3.py`, `dflash_worker_v2.py` |
| `SGLANG_CAMPAIGN_DRAFT_FC` | fp8 | The drafter's context projection `fc` (2048 x 10240) runs in FP8 Marlin [DF5]. | `dflash.py` |
| `SGLANG_CAMPAIGN_DRAFT_FC_MAX_ROWS` | 64 | Keeps `fc`'s BF16 weights for inputs over 64 rows (prefill chunks), so FP8 is used for decode-size inputs only [DF5b]. | `dflash.py` |
| `SGLANG_CAMPAIGN_EG1_GRAPH_B` | 1 | The state commit after each verify (about 25 small kernels) is captured once per shape and replayed as one CUDA graph whenever the verify itself ran as a graph [EG1]. | `speculative/campaign_eg1.py`, `dflash_worker_v2.py` |
| `SGLANG_CAMPAIGN_FAST_ALIGN` | 1 | A faster single-block `moe_align` kernel for tiny batches [SK1]. | `kernels/ops/moe/moe_align_small_numel.py` |
| `SGLANG_CAMPAIGN_GDN_DEFER_FOLD` | 1 | The commit folds the 30 fp32 linear-attention checkpoints only when the replay ring fills, not every step. Needs `--linear-replayssm-cache-len 32` [GR1]. | `layers/attention/hybrid_linear_attn_backend.py` |
| `SGLANG_CAMPAIGN_MOE_WS` | 1 | The Marlin MoE runner reuses one zeroed lock workspace per device instead of allocating and zeroing one per call [SK1]. | `moe/moe_runner/marlin.py` |
| `SGLANG_CAMPAIGN_MS1` | 1 | For batches of up to 64 rows, the sum over the routed experts moves into the shared-expert gate kernel: one launch instead of two [MS1]. | `moe/campaign_ms1.py`, `models/qwen2_moe.py`, `moe/fused_moe_triton/fused_marlin_moe.py` |
| `SGLANG_CAMPAIGN_SMP2` | 1 | The sparse-attention indexer runs on its own high-priority CUDA stream, enqueued before the qkv projection [SMP2]. | `models/qwen4_exp.py` |
| `SGLANG_CAMPAIGN_SPARSE_VERIFY` | 1 | Sampled block verification works on the top-k candidates only (two Triton kernels after the same radix top-k) instead of full-vocabulary probability matrices. It applies only with block verification, a uniform top_k of at most 64, no min_p and no seed; greedy decoding is untouched [SS1]. | `kernels/ops/speculative/dspark/dspark_accept.py`, `kernels/ops/speculative/campaign_sparse_verify.py` |
| `SGLANG_CAMPAIGN_W8_PLAIN` | 1 | The INT8 layers and LM head stay row-major (no Marlin repack): a Triton INT8 GEMV serves up to 16 rows and a Triton INT8 GEMM serves more, prefill included [W8G2]. | `modelopt_quant.py`, `kernels/ops/gemm/campaign_w8_gemv.py` |

Stock launch flags these changes rely on: `--enable-linear-replayssm-spec` (GV1 and GR1 build on it),
`--linear-replayssm-cache-len 32` (GR1), `--speculative-use-block-verification` (SS1),
`--hybrid-cache-checkpoints-level 3` (keeps the state checkpoints later agent turns need, so the prefix cache is
reused) and `--kv-cache-dtype bf16` (GA1 needs a BF16 or FP16 pool).

## Mounted files

Paths are under `files/sglang/` here and `sglang/` in the image.

| File | New or modified | What changed |
|---|---|---|
| `srt/layers/quantization/unquant.py` | modified, +4 | The BF16 GEMM dispatch tries the sm12x Triton GEMV before cuBLAS. It has no switch. Its intended caller, a fused BF16 projection, is INT8 in this recipe, so this branch is probably never reached (not checked at run time). |
| `srt/layers/attention/qwen_sparse_attn_backend.py` | modified, +34 | With `QSA_GATHER`, a BF16 or FP16 pool and no KV scales, paged attention calls `qsa_gather_attention`; otherwise the stock path runs. |
| `srt/layers/attention/qsa/campaign_qsa_gather.py` | new, 105 lines | Triton flash-decoding kernel: each (row, KV head, split) walks the row's top-k index list, looks up the slots and reads K/V straight from the pool with an online softmax; a second kernel merges the splits. |
| `kernels/ops/gemm/hc_mix.py` | modified, +188 -5 | Per-row INT8 copies of the hyper-connection mix weights (built on the first eager call, cached), an INT8 version of the stock mix kernel and a launch-parameter override (unset). Here the copies feed `hc_chain`; the INT8 stock-style kernel is a fallback that is probably not used. |
| `srt/layers/attention/flashinfer_backend.py` | modified, +58 -2 | Allows `fast_prefill_plan` for the drafter's sliding-window wrappers in verify mode, with host-side lengths per wrapper. Also an optional check mode (off). |
| `srt/layers/attention/linear/gdn_backend.py` | modified, +6 | Passes `GDN_VERIFY_WARPS` to the ReplaySSM verify launch. |
| `kernels/ops/gemm/hc_chain.py` | new, 865 lines | Triton kernels for the decode hyper-connection chain. Used here: the INT8 two-kernel mix (down projection with the combine gate, then up projection with gate and mean; fixed summation order, no grid barrier) and the fused combine plus RMSNorm. Also unused variants from closed experiments. |
| `srt/layers/hyperconnection.py` | modified, +271 | With `HC_CHAIN`, mixes of up to 16 rows go to `hc_chain` and the combine to the fused combine plus norm. Also a deferred-combine path from a closed experiment (off). |
| `kernels/ops/gemm/sm12x_bf16_gemv.py` | modified, +137 -3 | Minimum width from 2,048 to 16 columns (switchable), tiles from 32/256 to 16/512 (bitwise equal to the stock tiles in a benchmark), and a deterministic split-K kernel (off). In effect, BF16 linears with at least 16 output columns and up to 32 rows use this GEMV instead of cuBLAS: mainly `in_proj_ba` and the MoE router, and probably the drafter's BF16 linears (the exact list was not checked). |
| `srt/layers/moe/topk.py` | modified, +6 | After routing an 8-row verify batch it calls VL1's `reroute()`, so rows past the cut copy the last kept row's experts. Outside a verify it does nothing. |
| `kernels/ops/gemm/campaign_w8_gemv.py` | new, 134 lines | Triton INT8 W8A16 GEMV (up to 16 rows) and tiled GEMM (more rows) on row-major INT8 weights with an fp32 per-row scale. |
| `kernels/ops/moe/moe_align_small_numel.py` | modified, +107 -1 | The fast align kernel. Also a routing cut from a closed experiment, inert because the mounted `campaign_vl1.py` lacks the function it needs. |
| `kernels/ops/speculative/campaign_sparse_verify.py` | new, 230 lines | Two Triton kernels: a full-vocabulary exp-sum against the top-k maximum, then per request the softmax, top-p, block-verification accept walk and residual draw on the top-k ids. Also an eligibility check. |
| `kernels/ops/speculative/dspark/dspark_accept.py` | modified, +87 | When `SPARSE_VERIFY` is on and the batch is eligible: the same radix top-k and the same two `torch.rand` draws as stock, then the sparse kernels. Also a live-file switch (unset). |
| `srt/layers/attention/hybrid_linear_attn_backend.py` | modified, +24 -1 | The DFlash commit passes `fold_every_commit=False` when `GDN_DEFER_FOLD=1` and the checkpoints are fp32; otherwise stock. |
| `srt/layers/moe/campaign_mo1.py` | new, 52 lines | Event plumbing for a closed experiment (off). Mounted only because two files import it. |
| `srt/layers/moe/campaign_ms1.py` | new, 125 lines | MS1 state and a Triton kernel that sums the parked expert rows in the stock order and rounding, then adds the gated shared expert. Falls back to the stock sum. |
| `srt/layers/moe/campaign_vl1.py` | new, 117 lines | VL1: a threshold (or a rate rule, unused) on the running product of draft confidences, a device-side length buffer and the reroute kernel. |
| `srt/layers/moe/campaign_vl3.py` | new, 144 lines | Loads the fitted predictor and folds its standardization into the weights. One Triton kernel per (request, drafted token) computes the acceptance probability from the drafter's confidence, entropy, top-2 margin, the previous token's log probability and the drafter's hidden row. |
| `srt/layers/moe/fused_moe_triton/fused_marlin_moe.py` | modified, +16 | When MS1 is armed, parks the expert output rows and skips the separate sum. |
| `srt/layers/moe/moe_runner/marlin.py` | modified, +27 -1 | With `MOE_WS=1`, one persistent workspace per device; otherwise the stock per-call workspace. |
| `srt/layers/quantization/modelopt_quant.py` | modified, +141 -1 | BF16 linears matching `W8_DENSE` get the INT8 (or FP8) method; with `W8_LMHEAD` the LM head becomes INT8 after the drafter's rows are kept; with `W8_PLAIN`, row-major INT8 served by `campaign_w8_gemv`, otherwise a Marlin repack path (unused). |
| `srt/models/dflash.py` | modified, +346 | Drafter: the pruned head built from the kept BF16 rows and the mapping back to target ids; FP8 Marlin for the MLP, o_proj and the pruned head; `fc` in FP8 with BF16 kept for inputs over 64 rows. Also NVFP4, INT8 and qkv variants from closed experiments (off). |
| `srt/models/qwen2_moe.py` | modified, +45 -1 | The MoE block arms MS1 and calls the fused sum plus gate kernel, with a stock fallback. Also an inert branch for a closed experiment. |
| `srt/models/qwen4_exp.py` | modified, +50 -6 | SMP2: a priority stream per sparse-attention layer, with the indexer enqueued on it before the qkv projection and the same joins. Also a prefetch path from a closed experiment (off). |
| `srt/speculative/campaign_eg1.py` | new, 116 lines | After three eager runs, captures the state commit per shape and replays it with the step's inputs copied into static buffers; eager when the slot tensors are not the backend's persistent graph buffers. |
| `srt/speculative/dflash_worker_v2.py` | modified, +118 -7 | Worker hooks: the pruned draft vocabulary, PE1's early publish, VL1 (estimator, cut on the GPU, cap at the cut), the VL3 call inside the draft sampler's graph, EG1's commit graph. Also a hook for a closed experiment (off). |
| `files/data/hot49152_mix.pt` | data | The 49,152 token ids the drafter scores (`/draftvocab/` in the container). |
| `files/data/vl3_models.pt` | data | VL3's fitted logistic model, threshold 0.11 (`/vl3/` in the container). |

## Present but switched off

These code paths come from experiments that were tried and closed, or are test aids. They stay off because `run.sh`
does not set their switches (or the mounted files lack what they need):

- `modelopt_quant.py`: the FP8 dense format and the INT8 Marlin repack.
- `dflash.py`: the INT8 Triton drafter, the NVFP4 drafter body and head, the FP8 qkv copy, `fc` in FP4, and the
  BF16-head branch of the pruned head (unused because the target head is INT8).
- `dflash_worker_v2.py`: an LM-head screen hook (its module is not mounted) and a guard for a routing-cut variant.
- `campaign_vl1.py`: a live-file switch and the rate rule; `campaign_vl3.py`: a model selector (the file's best model
  is used).
- `moe_align_small_numel.py`: a routing cut (inert, see above).
- `campaign_mo1.py` and its hooks in `qwen2_moe.py` and `fused_marlin_moe.py`.
- `qwen4_exp.py`: next-weight prefetch.
- `hyperconnection.py` and `hc_chain.py`: a deferred combine and its kernels, two other mix variants, programmatic
  dependent launch; the BF16 chain kernel runs only if an INT8 copy were missing.
- `hc_mix.py`: the launch override and probably the INT8 stock-style kernel (see above).
- `sm12x_bf16_gemv.py`: the split-K kernel.
- `flashinfer_backend.py`: the plan check mode. `dspark_accept.py`: the live-file switch.
- `unquant.py`: the new route is mounted but probably not reached.

## Effect on outputs

**Bit-identical by design** (same kernels on the same inputs; only ordering, launches, streams or graph capture
change): PE1 early publish; SP1 fast plan (8,000 plans compared, no mismatch); GV1 verify launch settings (output
and every ring write bitwise equal); EG1 commit graph; SMP2 indexer stream; MS1 (240 of 240 bitwise) and the fast
align (200 of 200); the GEMV's new tiles. The persistent MoE workspace could not be checked bitwise, because stock
Marlin MoE is not bitwise equal run to run.

**Exact math, rounding-level differences** (summation order changes; checked by next-token KL against the stock
settings on a fixed corpus): GA1 sparse-attention gather; K1 and BA1 (projections moved from cuBLAS to the Triton
GEMV); the hyper-connection chain (deterministic run to run); GR1 deferred fold; W8G2 (same INT8 values, Triton
instead of Marlin sums).

**Draft side; the target's distribution stays exact** (every drafted token is still accepted or rejected against
the target): D1 pruned draft vocabulary, DF2 and DF5b FP8 drafter weights, VL1 verify length and VL3 predictor.
VL1 changes how many drafted tokens are verified and reroutes experts only for rows that are discarded. D1, VL1 and
VL3 each passed a sampling test (many sampled continuations per prompt, chi-square per position against the
unchanged setting, with an A/A control and a top_p 0.9 control the test must catch).

**Target sampling, exact up to fp32 summation order:** SS1 sparse verification, which passed the same sampling test
twice.

**Changes the target's numerics:** the INT8 weights (`W8_DENSE` with `W8_FORMAT=int8`, `W8_LMHEAD`, `HC_W8`). 160
dense layers, the LM head and the hyper-connection weights passed a task battery against the unchanged model
(README, [Quality](README.md#quality)). The 12 layers added later (W8X: the per-layer-embedding key and value
projections and the ten indexer projections) passed only the next-token drift checks. The full battery on this
exact configuration, which covers the whole stack, has not run yet.
