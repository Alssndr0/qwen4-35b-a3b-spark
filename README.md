# Qwen4-35B-A3B on one DGX Spark

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), on a single DGX Spark through an OpenAI-compatible API. It runs on SGLang with 27 changed engine files. On recorded coding-agent sessions it generates about 1.9 times faster than the SGLang settings from the model card, and the agent waits about 65 % less in total.

The same models also have a [vLLM recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm) from the same tuning campaign. With several requests at once it gives 14 to 33 % more total output (at 4 and 12 requests), keeps other streams decoding while a new prompt is read, and holds far more context (300,000 tokens, a KV pool of about 6.9 million). For one agent working alone this recipe is still a little ahead. Its [Which recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm#which-recipe) section compares the two side by side.

**Status: work in progress.** This is the best configuration so far of an ongoing tuning campaign, published as it stands. Speed and next-token drift are measured; the full quality battery on this exact configuration has not run yet (see [Quality](#quality)). The numbers and files will be updated as the campaign continues.

## Run it

On a DGX Spark with Docker and the NVIDIA container runtime, with nothing else on the GPU:

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark.git
cd qwen4-35b-a3b-spark
./run.sh
```

The first run downloads the models at the measured revisions (45 GB, checked by sha256) and the pinned SGLang image (38 GB). Boot takes about 4 minutes once the kernel caches are warm; the first boot compiles kernels and takes longer. The API is then at `http://127.0.0.1:8000/v1`, serving `qwen4-35b-a3b`.

- `PORT=8001 ./run.sh` changes the port. `HOST=0.0.0.0 ./run.sh` exposes the API on your network (it listens on 127.0.0.1 by default).
- `TARGET_DIR=/path/to/Qwen4-35B-A3B-NVFP4 DRAFT_DIR=/path/to/Qwen4-35B-A3B-Dflash2 ./run.sh` reuses model copies you already have (they are checked against the same sha256 list).
- `PREPARE_ONLY=1 ./run.sh` fetches and checks only. `DRY_RUN=1 ./run.sh` prints the `docker run` command and changes nothing.
- `./stop.sh` stops the serve, and `./view.sh` follows its log.
- `python3 bench/speedcard.py mine` measures the speed card below on your box.

Thinking is on by default (the model's template). Per request, `"chat_template_kwargs": {"enable_thinking": false}` turns it off, and `"chat_template_kwargs": {"reasoning_effort": "low"}` (or `"off"`, `"high"`, `"xhigh"`) sets its effort. Tool calls use SGLang's `qwen4` parser. Context is 131,072 tokens, up to 16 requests at once, and the KV pool holds about 470,000 tokens.

## Speed

### Speed card

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s Decode bench, ported to Python in [`bench/speedcard.py`](bench/speedcard.py) with its own prompts. All requests start at once, with thinking off, temperature 0 and exactly 400 tokens each. Speed is counted from each stream's first to last token, so prompt reading is not included. Each level runs three times and the median is reported.

| Parallel requests | Code, per stream | Code, total | Prose, per stream | Prose, total |
|---|---|---|---|---|
| 1 | 216 tok/s | 216 tok/s | 130 tok/s | 130 tok/s |
| 2 | 190 | 375 | 100 | 186 |
| 4 | 121 | 436 | 67 | 260 |
| 8 | 88 | 638 | 51 | 387 |
| 12 | 67 | 701 | 41 | 470 |

sparkDash's other two prompt types, total tok/s at 1, 2, 4, 8 and 12 requests: structured (counting to 200) 308, 534, 780, 1,191 and 1,447; JSON 191, 330, 392, 578 and 737.

Read these as a best case. The prompts are about 30 tokens long, so decoding runs at almost no context. Temperature 0 with forced output favours speculative decoding. On the code type, each extra stream adds a different task, so that curve mixes content with batching. A single wave varies by about 10 %.

### Real agent work

38 recorded requests (30 OpenCode, 8 Pi) from five coding-agent sessions on coding tasks, replayed in order at temperature 1, one at a time. Prompts total 649,211 tokens:

| Measure | SGLang settings from the model card | This recipe |
|---|---|---|
| Total time the agent waited | 463 s | 151 to 165 s |
| Of which, waiting for the first token | 183 s (no prefix-cache reuse) | 6 to 17 s |
| Generation speed | 62.7 tok/s | 118 to 119 tok/s |
| Recorded agent prompts at temperature 0, one stream | 72 to 74 tok/s | 132 to 138 tok/s |
| Time per decode step | 47 ms | 24 ms |

The two figures for this recipe are two runs on separate boots. The model card's settings were measured on the same image and models. Cold prefill on recorded prompts runs at about 4,200 tok/s.

Speed depends on the text, because it is tokens accepted per step divided by time per step. Code accepts more drafted tokens per step than prose.

## What is changed

A decode step on this box is mostly bytes read over memory bandwidth, so most changes remove bytes or idle time from each step. [PATCHES.md](PATCHES.md) lists every switch and file. In short:

- **INT8 weights for the dense BF16 layers.** The linear-attention and attention projections, the shared-expert MLP, the per-layer-embedding key and value projections, the sparse-attention indexer projection, the LM head and the hyper-connection mix weights are stored as INT8 with BF16 activations. This reads fewer bytes, and it is the one group that changes the model's numerics slightly (see [Quality](#quality)).
- **Faster kernels and less idle time for the same math:** BF16 and INT8 GEMV routing, fused hyper-connection kernels, the routed-expert sum fused into the shared-expert gate, Marlin MoE workspace and alignment, a sparse-attention gather kernel, the sparse-attention indexer on its own stream, linear-attention verify launch settings, a CUDA graph for the state commit, state folding only when the replay ring fills, attention planning without device syncs, and the next step prepared while the commit runs.
- **Shorter verification at one request:** the number of drafted tokens the target checks is chosen on the GPU from the drafter's confidence, by a fixed rule plus a small learned predictor (`files/data/vl3_models.pt`). Verification itself stays exact.
- **A lighter drafter:** FP8 weights, and a draft vocabulary pruned to 49,152 frequent tokens (`files/data/hot49152_mix.pt`). The target still verifies every token.
- **Sampled verification on the top-k candidates only,** instead of full-vocabulary probability matrices, when a request samples with top_k up to 64 (the model's default is 20). Greedy decoding is untouched.
- **Prefix caching that works for this hybrid model:** the state checkpoints a later turn needs are kept, so agent turns reuse the cache.

Some files also contain code for experiments that were tried and closed. Those code paths stay off, because `run.sh` does not set their switches.

## Quality

What is checked so far:

- **The draft side is exact by design.** That covers the drafter, the draft vocabulary and how many drafted tokens are verified. Every token is still accepted or rejected against the target's own distribution, so the drafter's FP8 weights change only what is proposed. Sampled verification on the top-k candidates computes the same distribution, up to the order of fp32 sums. The changes to the verification path (the pruned vocabulary, the verified length rule and predictor, sampled verification on the top-k candidates) each passed a sampling test: many sampled continuations per prompt, compared position by position against the unchanged setting by chi-square. An A/A control and a deliberately changed setting (top_p 0.9) checked that the test works.
- **Next-token drift of the whole stack.** On a fixed text corpus, the KL divergence against the model card's settings is 0.025 per token. The model card's settings against themselves on another boot give about 0.021. That baseline is not zero because the stock MoE kernels are not deterministic run to run.
- **Task scores for the INT8 layer set.** These were measured on an earlier configuration with 160 of the INT8 dense layers, the INT8 LM head and the INT8 hyper-connection weights, against the unchanged model on the same engine. The 12 INT8 layers added later (the per-layer-embedding key and value projections and the ten indexer projections) have passed only the next-token drift check above.

  | Test | Unchanged model | INT8 layers |
  |---|---|---|
  | Arithmetic tasks, two runs of 400 | 329 and 318 solved | 324 and 326 solved |
  | HumanEval+ | 144 | 147 |
  | MBPP+ | 296 | 292 |

  No difference was significant (sign test p = 0.46; McNemar p = 0.45 and 0.54). No reply contained Chinese text, and needles at 55K and 106K tokens were all found.
- **Agent replays:** tool calls were valid in 100 % of the recorded replays, with no empty replies.

Not yet done on this exact configuration: the full battery (code tests, arithmetic, language, long-context needles, agentic tasks) and a gate run from a clean checkout of this repository.

## Pinned versions

- **Image:** `lmsysorg/sglang:qwen4-arm64-ee7b5f2`, pinned by digest `sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`.
- **Models:** `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac` and `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`. The sha256 of every file is in `assets.sha256`.
- **Launch:** the launch in `run.sh` matches the measured one argument by argument. Every mounted file's content is the same, apart from the one-line notice at the top of each code file. Container name, port, and a local admin key used only for profiling differ.

Measured in December 2026 on one DGX Spark.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter.
- [SGLang](https://github.com/sgl-project/sglang) for the engine. The changed files are modified copies of SGLang files, or new files that SGLang loads. The image also bundles FlashInfer, Marlin and Triton kernels.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by Mia's AI Lab for the Decode bench and its prompts.
- The choice of benchmark follows the published [myllmbox Qwen4-35B-A3B recipes](https://github.com/myllmbox/qwen4-35B-A3B-recipe), which report their numbers with it. No code was taken from them.

## License

Apache 2.0 for this repository. See [NOTICE](NOTICE) for the models, SGLang and sparkDash. This project is not affiliated with Qwen, RadixArk, the SGLang project or sparkDash.
