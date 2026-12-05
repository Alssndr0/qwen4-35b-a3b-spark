#!/usr/bin/env python3
"""The speed card: a Python port of the Decode bench of sparkDash (https://github.com/MiaAI-Lab/sparkDash,
Apache-2.0, Copyright 2026 Mia's AI Lab), following its server/collectors/DecodeBench.js and LlmStreaming.js at
commit e6bf136. The prompts in sparkdash_prompts.json are copied from its src/shared/llmPrompts.js.

  python3 bench/speedcard.py LABEL [--types code,prose] [--levels 1,2,4,8,12] [--max-tokens 400]
                             [--temperature 0] [--repeats 3] [--url http://127.0.0.1:8000] [--model qwen4-35b-a3b]

- /v1/chat/completions, one user message, top_p 1, stream with include_usage, thinking off through
  chat_template_kwargs {enable_thinking: false, thinking: false, thinking_mode: "disabled"} (sparkDash's flags;
  the script warns if any reasoning text comes back), min_tokens = max_tokens, ignore_eos, stop [].
- Prompts (sparkdash_prompts.json, from sparkDash's llmPrompts.js): code = one Python task per
  stream (C1 = binary_search); other types = the type's prompt, prefixed "Request ID: decode-i" when N > 1.
- One warm-up per type (32 tokens; code uses its warmup_noop task). A wave = N simultaneous streams.
- Per stream: decode tok/s = (completion_tokens - 1) / (last token chunk - first token chunk).
  Wave aggregate = sum of (completion_tokens - 1) / (latest last chunk - earliest first chunk).
- Each level runs --repeats waves; reported: the median aggregate and the median of the waves' median per-stream
  rates, and TTFT. Writes results/LABEL.json."""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--types", default="code,prose")
ap.add_argument("--levels", default="1,2,4,8,12")
ap.add_argument("--max-tokens", type=int, default=400)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--url", default=os.environ.get("URL", "http://127.0.0.1:8000"))
ap.add_argument("--model", default=os.environ.get("SERVED", "qwen4-35b-a3b"))
ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparkdash_prompts.json"))
ap.add_argument("--out-dir", default="results")
a = ap.parse_args()
P = json.load(open(a.prompts))


def prompts_for(kind, n):
    if kind == "code":
        tasks = P["code_tasks"]
        return [tasks[i % len(tasks)] if i < len(tasks) else f"[stream {i + 1}]\n{tasks[i % len(tasks)]}" for i in range(n)]
    base = P[kind]
    return [base] if n <= 1 else [f"Request ID: decode-{i + 1}\n{base}" for i in range(n)]


def body(prompt, max_tokens, force):
    b = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
         "temperature": a.temperature, "top_p": 1, "stream": True, "stream_options": {"include_usage": True},
         "chat_template_kwargs": {"enable_thinking": False, "thinking": False, "thinking_mode": "disabled"}}
    if force:
        b.update(min_tokens=max_tokens, ignore_eos=True, stop=[])
    return b


def stream(b):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    usage_ct, chunks, reasoning = None, 0, 0
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            d = json.loads(line[5:].strip())
            if d.get("usage") and d["usage"].get("completion_tokens") is not None:
                usage_ct = int(d["usage"]["completion_tokens"])
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece:
                    now = time.perf_counter()
                    t_first = now if t_first is None else t_first
                    t_last = now
                    chunks += 1
                    reasoning += bool(delta.get("reasoning_content") or delta.get("reasoning"))
    ct = usage_ct if usage_ct else chunks
    dec = max(0, ct - 1)
    dms = (t_last - t_first) if t_first is not None and t_last > t_first else 0
    return {"t0": t0, "t_first": t_first, "t_last": t_last, "completion_tokens": ct, "decode_tokens": dec,
            "decode_tps": dec / dms if dms > 0 and dec > 0 else 0.0, "ttft_s": (t_first - t0) if t_first else None,
            "reasoning_chunks": reasoning}


def wave(kind, n):
    ps = prompts_for(kind, n)
    res = [None] * n

    def run(i):
        try:
            res[i] = stream(body(ps[i], a.max_tokens, True))
        except Exception as e:
            res[i] = {"error": repr(e)}
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = [r for r in res if "error" not in r and r["decode_tokens"] > 0]
    agg = 0.0
    if ok:
        win = max(r["t_last"] for r in ok) - min(r["t_first"] for r in ok)
        agg = sum(r["decode_tokens"] for r in ok) / win if win > 0 else 0.0
    return {"n": n, "aggregate_tps": agg, "median_stream_tps": statistics.median([r["decode_tps"] for r in ok]) if ok else 0.0,
            "min_stream_tps": min([r["decode_tps"] for r in ok]) if ok else 0.0,
            "median_ttft_s": statistics.median([r["ttft_s"] for r in ok]) if ok else None,
            "completion_tokens": [r.get("completion_tokens") for r in res], "failed": n - len(ok),
            "reasoning_chunks": sum(r.get("reasoning_chunks", 0) for r in ok)}


os.makedirs(a.out_dir, exist_ok=True)
out = {"label": a.label, "args": vars(a), "types": {}}
for kind in a.types.split(","):
    try:
        stream(body(P["code_warmup"] if kind == "code" else P[kind], 32, False))
    except Exception as e:
        print("warm-up failed:", repr(e))
    print(f"\n{kind}: {a.max_tokens} tokens, temperature {a.temperature}, thinking off, median of {a.repeats} waves")
    print(f"{'N':>3s} {'aggregate tok/s':>16s} {'per stream tok/s':>17s} {'slowest stream':>15s} {'TTFT s':>7s} {'failed':>6s}  waves (aggregate)")
    rows = []
    for n in map(int, a.levels.split(",")):
        ws = [wave(kind, n) for _ in range(a.repeats)]
        row = {"n": n, "aggregate_tps": statistics.median(w["aggregate_tps"] for w in ws),
               "stream_tps": statistics.median(w["median_stream_tps"] for w in ws),
               "slowest_stream_tps": statistics.median(w["min_stream_tps"] for w in ws),
               "ttft_s": statistics.median(w["median_ttft_s"] or 0 for w in ws), "failed": sum(w["failed"] for w in ws),
               "reasoning_chunks": sum(w["reasoning_chunks"] for w in ws), "waves": ws}
        rows.append(row)
        print(f"{n:3d} {row['aggregate_tps']:16.1f} {row['stream_tps']:17.1f} {row['slowest_stream_tps']:15.1f} {row['ttft_s']:7.2f} "
              f"{row['failed']:6d}  {' '.join(f'{w['aggregate_tps']:.1f}' for w in ws)}", flush=True)
        if row["reasoning_chunks"]:
            print(f"    WARNING: {row['reasoning_chunks']} reasoning chunks: thinking was not off")
    out["types"][kind] = rows
json.dump(out, open(os.path.join(a.out_dir, f"{a.label}.json"), "w"), indent=1)
print(f"-> {os.path.join(a.out_dir, a.label)}.json")
