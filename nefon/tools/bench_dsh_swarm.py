#!/usr/bin/env python3
"""
DeepSeek Harness (dsh) Multi-Agent Swarm Benchmark for nefon-dsv41.

Simulates the 4 core real-world dsh workloads:
  S1: Fork fan-out (1 parent @ 32K + 4 concurrent forked subagents sharing parent prefix)
  S2: Spawn swarm + background session-title micro-call (4 spawn subagents, mixed temp + 1 micro title call)
  S3: DSML tool-call storm (4-turn realistic dsh tools schema: str_replace_editor, bash, fs_search, subagent)
  S4: Prefill interference / Sarathi check (2 active decode streams interrupted by 2x 24K cold prefills -> ITL P99/max)

Usage:
  NEFON_API_KEY=... python3 nefon/tools/bench_dsh_swarm.py --url http://127.0.0.1:8080 --out /tmp/swarm_out.json
"""
import argparse
import concurrent.futures
import glob
import json
import os
import random
import statistics
import time
import urllib.request

DSH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": "View, create, or edit files in the workspace by exact string replacement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert"]},
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                    "file_text": {"type": "string"},
                },
                "required": ["command", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_ms": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_search",
            "description": "Search workspace files with ripgrep regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subagent",
            "description": "Delegate an independent subtask to a fork or spawn child agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["fork", "spawn"]},
                    "role": {"type": "string"},
                    "task": {"type": "string"},
                    "reasoning_effort": {"type": "string", "enum": ["off", "low", "medium", "high"]},
                },
                "required": ["mode", "role", "task"],
            },
        },
    },
]


def load_corpus(limit_chars=2_500_000):
    rng = random.Random(42)
    files = glob.glob("/usr/lib/python3*/*.py") + glob.glob("/usr/lib/python3*/*/*.py")
    rng.shuffle(files)
    parts, total = [], 0
    for f in files:
        if total > limit_chars:
            break
        try:
            if os.path.getsize(f) < 250_000:
                txt = open(f, errors="ignore").read()
                parts.append(f"# FILE: {f}\n" + txt)
                total += len(txt)
        except OSError:
            pass
    return "\n\n".join(parts)


def ask_stream(url, api_key, model, msgs, max_tokens, thinking=False, effort=None,
               temperature=0.0, tools=None, extra_headers=None):
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": msgs,
    }
    if not thinking:
        payload["reasoning_effort"] = "none"
    elif effort is not None:
        payload["reasoning_effort"] = effort
    if tools:
        payload["tools"] = tools

    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        hdrs.update(extra_headers)

    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        hdrs,
    )
    t0 = time.monotonic()
    first = None
    prev_tok_t = None
    itls_ms = []
    usage = None
    timings = None
    content_parts = []
    tc_deltas = 0

    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("timings"):
                timings = d["timings"]
            for c in d.get("choices") or []:
                dl = c.get("delta") or {}
                piece = dl.get("content") or dl.get("reasoning_content")
                tcs = dl.get("tool_calls")
                if tcs:
                    tc_deltas += len(tcs)
                if piece or tcs:
                    now = time.monotonic()
                    if first is None:
                        first = now
                    elif prev_tok_t is not None:
                        itls_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    if piece:
                        content_parts.append(piece)

    end = time.monotonic()
    if first is None:
        first = end
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = first - t0
    dec_s = max(1e-6, end - first)
    itls_sorted = sorted(itls_ms)
    p99_itl = itls_sorted[int(0.99 * (len(itls_sorted) - 1))] if itls_sorted else 0.0
    max_itl = itls_sorted[-1] if itls_sorted else 0.0
    return {
        "in": pt,
        "cached": cached,
        "out": ct,
        "ttft_s": round(ttft, 3),
        "wall_s": round(end - t0, 3),
        "dec_tps": round(max(0, ct - 1) / dec_s, 1),
        "srv_dec_tps": round((timings or {}).get("predicted_per_second", 0.0), 1),
        "avg_acc": round((timings or {}).get("avg_accepted", 0.0), 2),
        "itl_p99_ms": round(p99_itl, 1),
        "itl_max_ms": round(max_itl, 1),
        "tc_deltas": tc_deltas,
        "text": "".join(content_parts),
    }


def run_s1_fork_fanout(url, api_key, model, corpus, tag, n_forks=4):
    print(f"\n=== S1: Fork Fan-out (1 parent ~32K + {n_forks} concurrent forked subagents) ===", flush=True)
    parent_ctx = corpus[:105_000]  # ~32K tokens
    parent_msgs = [
        {"role": "developer", "content": f"You are DeepSeek Harness main engineer [{tag}]. Use tools cleanly and write production code."},
        {"role": "user", "content": f"Repository context snapshot:\n{parent_ctx}\n\nAcknowledge receipt in one sentence."},
    ]
    p_res = ask_stream(url, api_key, model, parent_msgs, 32, thinking=False, tools=DSH_TOOLS,
                       extra_headers={"x-deepseek-harness-session-id": f"{tag}-parent"})
    print(f"  parent prime: in={p_res['in']} cached={p_res['cached']} ttft={p_res['ttft_s']}s", flush=True)

    base_hist = parent_msgs + [{"role": "assistant", "content": p_res["text"] or "Acknowledged."}]
    tasks = [
        "Write a Python class `TokenBucketLimiter` with async acquire(), refill logic, and unit tests (~220 tokens).",
        "Write a Rust struct `RingBuffer<T>` with push, pop, len, and wraparound tests (~220 tokens).",
        "Write a TypeScript `LRUCache<K, V>` with TTL expiry and clean generics (~220 tokens).",
        "Write a C++20 `SpinBarrier` using std::atomic with release/acquire ordering and usage example (~220 tokens).",
        "Write a Python `CircuitBreaker` decorator with closed/open/half-open states (~220 tokens).",
        "Write a Go `WorkerPool` with context cancellation and bounded queue (~220 tokens).",
        "Write a SQL + Python migration helper with idempotent checksum tracking (~220 tokens).",
        "Write a CUDA C++ warp-level block reduction kernel for FP32 max and sum (~220 tokens).",
    ][:n_forks]

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_forks) as ex:
        futs = []
        for idx, task in enumerate(tasks):
            cm = base_hist + [{"role": "user", "content": f"[fork-{idx}] {task}"}]
            futs.append(ex.submit(
                ask_stream, url, api_key, model, cm, 256, False, None, 0.0, DSH_TOOLS,
                {"x-deepseek-harness-session-id": f"{tag}-fork-{idx}",
                 "x-deepseek-harness-parent-session-id": f"{tag}-parent"}
            ))
        rows = [f.result() for f in futs]
    wall = time.monotonic() - t0
    tot_out = sum(r["out"] for r in rows)
    avg_ttft = statistics.mean(r["ttft_s"] for r in rows)
    max_ttft = max(r["ttft_s"] for r in rows)
    hit_pct = 100.0 * sum(r["cached"] for r in rows) / max(1, sum(r["in"] for r in rows))
    agg_tps = tot_out / max(1e-6, wall)
    print(f"  {n_forks}x fork wall={wall:.2f}s | out={tot_out} | agg={agg_tps:.1f} tok/s | "
          f"ttft avg={avg_ttft:.2f}s max={max_ttft:.2f}s | cache_hit={hit_pct:.1f}%", flush=True)
    for i, r in enumerate(rows):
        print(f"    fork[{i}]: in={r['in']} hit={r['cached']} ttft={r['ttft_s']}s out={r['out']} dec={r['dec_tps']} acc={r['avg_acc']}", flush=True)
    return {"parent": {k: v for k, v in p_res.items() if k != "text"},
            "wall_s": round(wall, 2), "tot_out": tot_out, "agg_tps": round(agg_tps, 1),
            "ttft_avg_s": round(avg_ttft, 3), "ttft_max_s": round(max_ttft, 3),
            "cache_hit_pct": round(hit_pct, 1),
            "children": [{k: v for k, v in r.items() if k != "text"} for r in rows]}


def run_s2_spawn_swarm_and_title(url, api_key, model, corpus, tag):
    print("\n=== S2: Spawn Swarm (4x ~2K uncached, mixed temp) + Concurrent Session-Title Micro-Call ===", flush=True)
    slices = [corpus[200_000 + i * 7_000 : 200_000 + (i + 1) * 7_000] for i in range(4)]
    specs = [
        ("coder-0", 0.0, f"[{tag}-s0] Review this module and write an optimized typed Python refactor:\n{slices[0]}"),
        ("coder-1", 0.0, f"[{tag}-s1] Write comprehensive pytest fixtures and edge-case tests for:\n{slices[1]}"),
        ("explore-0", 0.3, f"[{tag}-s2] Summarize all exported classes, functions, and invariants in:\n{slices[2]}"),
        ("explore-1", 0.3, f"[{tag}-s3] Identify potential concurrency or error-handling bugs in:\n{slices[3]}"),
    ]
    title_msgs = [
        {"role": "developer", "content": "Create a concise 4-word plain-text session title. No quotes or markdown."},
        {"role": "user", "content": f"[{tag}-title] Build a high-performance multi-agent scheduler for DeepSeek Harness on 4x RTX 3090."},
    ]

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = []
        for role, temp, prompt in specs:
            ms = [
                {"role": "developer", "content": f"You are a focused {role} subagent. Be thorough and concise."},
                {"role": "user", "content": prompt},
            ]
            futs.append(ex.submit(
                ask_stream, url, api_key, model, ms, 256, False, None, temp, DSH_TOOLS,
                {"x-deepseek-harness-session-id": f"{tag}-{role}"}
            ))
        time.sleep(0.05)
        f_title = ex.submit(
            ask_stream, url, api_key, model, title_msgs, 24, False, None, 0.0, None,
            {"x-deepseek-harness-priority": "background"}
        )
        rows = [f.result() for f in futs]
        r_title = f_title.result()
    wall = time.monotonic() - t0
    tot_out = sum(r["out"] for r in rows) + r_title["out"]
    tot_in = sum(r["in"] for r in rows)
    agg_tps = tot_out / max(1e-6, wall)
    print(f"  swarm wall={wall:.2f}s | in={tot_in} out={tot_out} | agg={agg_tps:.1f} tok/s | "
          f"title wall={r_title['wall_s']}s ttft={r_title['ttft_s']}s ({r_title['text'].strip()!r})", flush=True)
    for (role, temp, _), r in zip(specs, rows):
        print(f"    {role:10s} (T={temp}): in={r['in']} ttft={r['ttft_s']}s out={r['out']} dec={r['dec_tps']} acc={r['avg_acc']}", flush=True)
    return {"wall_s": round(wall, 2), "tot_in": tot_in, "tot_out": tot_out, "agg_tps": round(agg_tps, 1),
            "title": {k: v for k, v in r_title.items() if k != "text"},
            "agents": [{k: v for k, v in r.items() if k != "text"} for r in rows]}


def run_s3_dsml_tool_storm(url, api_key, model, tag):
    print("\n=== S3: DSML Tool-Call Storm (4 turns: parallel calls + exact path/code edits) ===", flush=True)
    msgs = [
        {"role": "developer", "content": f"You are DeepSeek Harness coding agent [{tag}]. Always invoke tools when asked to inspect or edit files. Do not explain unnecessarily."},
        {"role": "user", "content": (
            "In workspace `nefon/csrc/dsv41`, inspect `dsv41_http_server.cpp` with `str_replace_editor` (command=view) "
            "AND simultaneously search for `decode_batch_tp4` with `fs_search` AND run `git status -s` with `bash`. Issue all 3 tool calls in parallel."
        )},
    ]
    r1 = ask_stream(url, api_key, model, msgs, 384, thinking=False, tools=DSH_TOOLS)
    print(f"  turn1 (3x parallel TC): out={r1['out']} dec={r1['dec_tps']} t/s (srv={r1['srv_dec_tps']}, acc={r1['avg_acc']}) tc_deltas={r1['tc_deltas']} ttft={r1['ttft_s']}s", flush=True)

    # Turn 2: feed realistic code snippet from file and request exact str_replace_editor edit
    code_snip = (
        "void Dsv41HttpServer::batch_loop() {\n"
        "    const int max_b = engine_.max_batch_slots();\n"
        "    const int32_t eos_id = tok_.eos_token_id();\n"
        "    const int vocab = engine_.config().vocab_size;\n"
        "    const int max_seq = engine_.options().max_seq_len;\n"
        "    std::vector<std::shared_ptr<BatchJob>> active(static_cast<size_t>(max_b));\n"
        "    int active_cnt = 0;\n"
        "}\n"
    )
    msgs2 = [
        {"role": "developer", "content": f"You are DeepSeek Harness coding agent [{tag}]. Call `str_replace_editor` directly to apply the requested edit."},
        {"role": "user", "content": f"Here is `nefon/csrc/dsv41/dsv41_http_server.cpp`:\n```cpp\n{code_snip}```\n"
                                    "Call `str_replace_editor` (command=`str_replace`, path=`nefon/csrc/dsv41/dsv41_http_server.cpp`) "
                                    "to add `int parked_cnt = 0;` right after `int active_cnt = 0;`, keeping exact surrounding lines."},
    ]
    r2 = ask_stream(url, api_key, model, msgs2, 384, thinking=False, tools=DSH_TOOLS)
    print(f"  turn2 (str_replace TC): out={r2['out']} dec={r2['dec_tps']} t/s (srv={r2['srv_dec_tps']}, acc={r2['avg_acc']}) tc_deltas={r2['tc_deltas']} ttft={r2['ttft_s']}s", flush=True)

    # Turn 3: spawn 4 subagents via parallel subagent tool calls
    msgs3 = [
        {"role": "developer", "content": f"You are DeepSeek Harness orchestrator [{tag}]. Invoke `subagent` tool calls in parallel."},
        {"role": "user", "content": "Spawn 4 parallel `fork` subagents (roles: `kv-auditor`, `sched-auditor`, `kernel-auditor`, `e2e-auditor`, reasoning_effort=`low`) to audit the 4 modules."},
    ]
    r3 = ask_stream(url, api_key, model, msgs3, 512, thinking=False, tools=DSH_TOOLS)
    print(f"  turn3 (4x subagent TC): out={r3['out']} dec={r3['dec_tps']} t/s (srv={r3['srv_dec_tps']}, acc={r3['avg_acc']}) tc_deltas={r3['tc_deltas']} ttft={r3['ttft_s']}s", flush=True)
    return {"turns": [{k: v for k, v in r.items() if k != "text"} for r in (r1, r2, r3)]}


def run_s4_prefill_interference(url, api_key, model, corpus, tag):
    print("\n=== S4: Prefill Interference (2 active decodes interrupted by 2x 24K cold prefills) ===", flush=True)
    dec_prompts = [
        f"[{tag}-dec0] Write a detailed, complete Rust implementation of an async work-stealing thread pool with deque, parker, and unit tests.",
        f"[{tag}-dec1] Write a detailed, complete C++20 implementation of a lock-free MPMC ring buffer with memory ordering analysis and tests.",
    ]
    pf_slices = [
        corpus[500_000:578_000],  # ~24K tok
        corpus[600_000:678_000],  # ~24K tok
    ]

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_dec = [
            ex.submit(ask_stream, url, api_key, model, [{"role": "user", "content": p}], 512, False)
            for p in dec_prompts
        ]
        time.sleep(1.0)
        f_pf = [
            ex.submit(
                ask_stream, url, api_key, model,
                [{"role": "user", "content": f"[{tag}-pf{i}]\n{sl}\n\nList 3 module names appearing above."}],
                48, False
            )
            for i, sl in enumerate(pf_slices)
        ]
        dec_rows = [f.result() for f in f_dec]
        pf_rows = [f.result() for f in f_pf]
    wall = time.monotonic() - t0
    max_itl = max(r["itl_max_ms"] for r in dec_rows)
    p99_itl = max(r["itl_p99_ms"] for r in dec_rows)
    print(f"  total wall={wall:.2f}s | decode ITL P99={p99_itl:.1f}ms MAX={max_itl:.1f}ms", flush=True)
    for i, r in enumerate(dec_rows):
        print(f"    dec[{i}]: out={r['out']} dec={r['dec_tps']} t/s ttft={r['ttft_s']}s itl_p99={r['itl_p99_ms']}ms itl_max={r['itl_max_ms']}ms", flush=True)
    for i, r in enumerate(pf_rows):
        print(f"    pf [{i}]: in={r['in']} ttft={r['ttft_s']}s ({r['in']/max(1e-6,r['ttft_s']):.0f} t/s) out={r['out']}", flush=True)
    return {
        "wall_s": round(wall, 2),
        "decode_itl_p99_ms": round(p99_itl, 1),
        "decode_itl_max_ms": round(max_itl, 1),
        "decodes": [{k: v for k, v in r.items() if k != "text"} for r in dec_rows],
        "prefills": [{k: v for k, v in r.items() if k != "text"} for r in pf_rows],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("NEFON_API_KEY", ""))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--forks", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    corpus = load_corpus()
    tag = f"swarm-{int(time.time())}"
    want = set(x.strip().upper() for x in args.only.split(",") if x.strip())
    res = {"tag": tag, "time": time.strftime("%F %T"), "model": args.model}

    if not want or "S1" in want:
        res["S1"] = run_s1_fork_fanout(args.url, args.api_key, args.model, corpus, tag, args.forks)
    if not want or "S2" in want:
        res["S2"] = run_s2_spawn_swarm_and_title(args.url, args.api_key, args.model, corpus, tag)
    if not want or "S3" in want:
        res["S3"] = run_s3_dsml_tool_storm(args.url, args.api_key, args.model, tag)
    if not want or "S4" in want:
        res["S4"] = run_s4_prefill_interference(args.url, args.api_key, args.model, corpus, tag)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print("\n=== SWARM BENCH DONE ===", flush=True)


if __name__ == "__main__":
    main()
