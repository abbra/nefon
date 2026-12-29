#!/usr/bin/env python3
"""Long-context prefill, decode, needle-in-a-haystack, and multi-session benchmark for nefon-serve.

Stdlib-only (no external pip dependencies). Supports five benchmark modes:
  - single:      2k..1M solo scaling sweep with verbatim mid-context needle checks
  - side-probe:  64k main thread interrupted between turns by short 3k/6k utility prompts
  - interleaved: N sessions alternating turns sequentially (host-RAM / L3 prefix cache stress)
  - parallel:    N concurrent sessions with Turn-1 warmup barrier and SSE streaming metrics
  - agent-mix:   1 dominant 64k main session + staggered shorter subagents under SSE streaming

Examples:
  # Single-session long-context sweep (2k -> 1M)
  ./nefon/scripts/model_performance.py --url http://127.0.0.1:8902 \\
      --lengths 2k,8k,32k,64k,128k,256k,512k,1m --max-tokens 512

  # Steady-state 4x32K parallel streaming benchmark (T1 barrier -> T2-T3 x 512 tok)
  ./nefon/scripts/model_performance.py --url http://127.0.0.1:8902 \\
      --mode parallel --lengths 32k --sessions 4 --turns 3 --max-tokens 512

  # Realistic coding-agent mix (Main 64K x 5 turns + 3 staggered 16K subagents)
  ./nefon/scripts/model_performance.py --url http://127.0.0.1:8902 \\
      --mode agent-mix --lengths 64k --turns 5 --max-tokens 512 --think-delay-ms 300 \\
      --subagents 3 --subagent-length 16k --subagent-turns 2 --subagent-max-tokens 256 --stagger-ms 1500
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request


FILLER = (
    "In modern sparse mixture-of-experts language models, hybrid recurrent layers "
    "such as gated delta networks combine with block-sparse attention layers to "
    "balance linear-time long-context compression with exact token retrieval. "
)

_COMPONENTS = [
    "scheduler", "kv_cache", "prefix_ring", "tokenizer", "http_router",
    "spec_drafter", "arena_alloc", "tensor_loader", "rope_kernel", "moe_dispatch",
    "session_store", "stream_mux", "quant_packer", "checkpoint_mgr", "metrics_sink",
]
_VERBS = [
    "validates", "dispatches", "compresses", "realigns", "serializes",
    "partitions", "prefetches", "rebalances", "checkpoints", "evicts",
    "normalizes", "quantizes", "schedules", "verifies", "aggregates",
]
_NOUNS = [
    "page_table", "ring_buffer", "logit_slice", "batch_slot", "token_span",
    "block_header", "scale_factor", "delta_state", "window_mask", "work_queue",
    "gram_cache", "tile_offset", "draft_tree", "host_stage", "audit_record",
]
_TOPICS = [
    "memory bandwidth saturation under concurrent multi-turn tool calls",
    "page-aligned sliding-window attention checkpoints across long sessions",
    "register pressure and LDS bank conflicts in fused INT8 WMMA kernels",
    "deterministic SSE chunking for streaming JSON and UTF-8 boundaries",
    "dynamic compression gating when incoming diffs have high token entropy",
    "speculative acceptance variance between prose summaries and structured patches",
    "pinned host staging buffers for zero-copy weight streaming over PCIe",
    "cache-hit accounting across interleaved client sessions and retries",
]


def _word(seed: int, idx: int) -> str:
    h = hashlib.blake2b(f"{seed}:{idx}".encode(), digest_size=6).hexdigest()
    a = int(h[:4], 16)
    b = int(h[4:8], 16)
    c = int(h[8:12], 16)
    return f"{_COMPONENTS[a % len(_COMPONENTS)]}_{_NOUNS[b % len(_NOUNS)]}_{c & 0xfff:03x}"


def _make_code_chunk(i: int, seed: int = 0) -> str:
    fn = _word(101 + seed * 997, i)
    mod = _COMPONENTS[(i + seed * 3) % len(_COMPONENTS)]
    cls = "".join(w.capitalize() for w in _NOUNS[(i * 3 + seed * 5) % len(_NOUNS)].split("_"))
    h = hashlib.sha1(f"code:{seed}:{i}".encode()).hexdigest()[:10]
    line_base = 100 + ((i + seed * 13) * 17) % 4000
    return (
        f"// file: nefon/csrc/{mod}/{fn}.cpp (commit {h}, lines {line_base}-{line_base + 14})\n"
        f"struct {cls}_{seed}_{i} {{\n"
        f"    uint64_t id_{i} = 0x{h}ULL;\n"
        f"    float scale_{i} = {(((i + seed) % 97) + 1) * 0.0125:.4f}f;\n"
        f"    size_t align_{i} = {(((i + seed) % 8) + 1) * 128};\n"
        f"}};\n"
        f"int {fn}_step(const {cls}_{seed}_{i}& ctx, int32_t* out_{i}, int len) {{\n"
        f"    if (len <= 0 || ctx.align_{i} == 0) return -{((i + seed) % 19) + 1};\n"
        f"    int acc = int(ctx.id_{i} & 0xffu);\n"
        f"    for (int k = 0; k < len; ++k) out_{i}[k] = (acc + k * {((i + seed) % 11) + 3}) ^ 0x{((i + seed * 31) * 2654435761) & 0xffff:04x};\n"
        f"    return acc + len;\n"
        f"}}\n\n"
    )


def _make_prose_chunk(i: int, seed: int = 0) -> str:
    comp = _COMPONENTS[(i * 5 + seed * 7) % len(_COMPONENTS)]
    verb = _VERBS[(i * 7 + seed * 11) % len(_VERBS)]
    noun = _NOUNS[(i * 11 + seed * 13) % len(_NOUNS)]
    topic = _TOPICS[(i * 3 + seed * 5) % len(_TOPICS)]
    h = hashlib.sha1(f"prose:{seed}:{i}".encode()).hexdigest()[:8]
    tps = 45.0 + (((i + seed * 5) * 13) % 140) + ((i + seed) % 9) * 0.17
    lat = 8.4 + (((i + seed * 3) * 7) % 65) + ((i + seed) % 5) * 0.13
    return (
        f"Section {i + 1} [sess {seed} ref {h}]: During benchmark pass #{1000 + i + seed * 100}, the {comp} subsystem "
        f"{verb} each {noun} to address {topic}. Observed throughput reached {tps:.2f} tok/s "
        f"with p95 step latency of {lat:.2f} ms across {((i + seed) % 16) + 1} active slots and "
        f"{(((i + seed) % 32) + 1) * 1024} cached tokens. Follow-up trace #{2000 + i * 3 + seed} confirmed "
        f"zero numerical drift (max_rel={((i + seed) % 7) * 0.0011 + 0.0004:.4f}) after checkpoint restore.\n\n"
    )


def parse_length(spec: str) -> int:
    s = spec.strip().lower()
    if s.endswith("m"):
        return int(float(s[:-1]) * 1024 * 1024)
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def make_prompt(
    target_tokens: int,
    workload: str = "mixed",
    seed: int = 0,
    tag: str = "",
    max_tokens: int = 512,
) -> tuple[str, str]:
    label = f"{target_tokens // 1024}K" if target_tokens % 1024 == 0 else str(target_tokens)
    suffix = f"-S{seed}" if (seed > 0 or tag) else ""
    if tag:
        suffix = f"-{tag}"
    expected = f"ALPHA-{label}{suffix}-OMEGA"
    key = f"BUILD_REFERENCE_TAG_{target_tokens}{suffix.replace('-', '_')}"
    needle = f"{key} = {expected}.\n\n"
    if max_tokens >= 256:
        question = (
            f"\nQuestion: What is the exact value of {key}? "
            "On line 1, state the exact code verbatim. Then write a detailed engineering response (~400-500 tokens) "
            "with: (1) a concise architectural summary of the subsystems, scheduling, and memory trade-offs described "
            "above, (2) a clean, self-contained C++20 helper struct and step function with bounds validation and "
            "deterministic accumulation matching the patterns in the code blocks, and (3) three short unit-test "
            "assertions verifying boundary cases."
        )
    else:
        question = (
            f"\nQuestion: What is the exact value of {key}? "
            + "First state the exact code, then write one short paragraph summarizing the passage."
        )
    if workload == "repetitive":
        repeats = max(1, (target_tokens - 60) // 34)
        prefix = f"[Session {seed} {tag}] " if (seed > 0 or tag) else ""
        body = prefix + (FILLER * (repeats // 2)) + needle + (FILLER * (repeats - repeats // 2))
        return body + question, expected

    chars_per_tok = 2.90 if workload == "code" else (3.45 if workload == "prose" else 3.15)
    target_chars = max(256, int((target_tokens - 80) * chars_per_tok))
    chunks: list[str] = []
    cur_chars = 0
    idx = 0
    inserted_needle = False
    while cur_chars < target_chars:
        if not inserted_needle and cur_chars >= target_chars // 2:
            chunks.append(needle)
            inserted_needle = True
        if workload == "code":
            c = _make_code_chunk(idx, seed=seed)
        elif workload == "prose":
            c = _make_prose_chunk(idx, seed=seed)
        else:
            c = _make_code_chunk(idx, seed=seed) if (idx % 2 == 0) else _make_prose_chunk(idx, seed=seed)
        chunks.append(c)
        cur_chars += len(c)
        idx += 1
    if not inserted_needle:
        chunks.append(needle)
    return "".join(chunks) + question, expected


def make_followup(
    delta_tokens: int,
    workload: str,
    seed: int,
    turn_idx: int,
    needle_key: str,
    max_tokens: int = 512,
) -> str:
    chars_per_tok = 2.90 if workload == "code" else (3.45 if workload == "prose" else 3.15)
    target_chars = max(128, int(max(32, delta_tokens - 60) * chars_per_tok))
    chunks: list[str] = [f"Follow-up turn {turn_idx} diff for session {seed}:\n\n"]
    cur_chars = len(chunks[0])
    idx = 10000 + turn_idx * 500
    while cur_chars < target_chars:
        if workload == "code":
            c = _make_code_chunk(idx, seed=seed)
        elif workload == "prose":
            c = _make_prose_chunk(idx, seed=seed)
        else:
            c = _make_code_chunk(idx, seed=seed) if (idx % 2 == 0) else _make_prose_chunk(idx, seed=seed)
        chunks.append(c)
        cur_chars += len(c)
        idx += 1
    if max_tokens >= 256:
        chunks.append(
            f"\nFollow-up question (turn {turn_idx}): On line 1, restate the exact original value of {needle_key} "
            "from turn 1. Then review this follow-up diff in detail (~300-450 tokens), noting any invariants or edge "
            "cases and providing an updated C++20 function snippet with test checks."
        )
    else:
        chunks.append(
            f"\nFollow-up question (turn {turn_idx}): Restate the exact original value of {needle_key} "
            "from turn 1, then briefly summarize what changed in this follow-up diff."
        )
    return "".join(chunks)


def normalize_chat_url(url: str) -> str:
    p = urllib.parse.urlparse(url)
    path = p.path.rstrip("/")
    if not path or path == "/v1":
        return f"{p.scheme}://{p.netloc}/v1/chat/completions"
    return url


def derive_endpoint_url(chat_url: str, path: str) -> str:
    p = urllib.parse.urlparse(chat_url)
    return f"{p.scheme}://{p.netloc}{path}"


def detect_model_id(chat_url: str, api_key: str = "", timeout: int = 10) -> str:
    models_url = derive_endpoint_url(chat_url, "/v1/models")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(models_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        items = data.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except Exception:
        pass
    return "default"


def fetch_stats(stats_url: str, api_key: str = "", timeout: int = 10) -> dict | None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(stats_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _compute_peak_1s_tps(
    events: list[tuple[float, float]],
    t_start: float | None = None,
    t_end: float | None = None,
) -> float:
    """Compute peak aggregate output tokens/sec in any 1.0-second sliding window."""
    pts = [
        (ts, wt) for ts, wt in events
        if (t_start is None or ts >= t_start) and (t_end is None or ts <= t_end)
    ]
    if len(pts) < 2:
        return 0.0
    pts.sort(key=lambda x: x[0])
    span = pts[-1][0] - pts[0][0]
    if span < 0.25:
        return 0.0
    win = min(1.0, span)
    best = 0.0
    acc = 0.0
    left = 0
    for right in range(len(pts)):
        acc += pts[right][1]
        while pts[right][0] - pts[left][0] > win:
            acc -= pts[left][1]
            left += 1
        if pts[right][0] - pts[0][0] >= win * 0.5:
            best = max(best, acc / win)
    return best


def send_chat(
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: int,
    expected: str,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    session_id: str | None = None,
    api_key: str = "",
    extra_headers: dict[str, str] | None = None,
    stream: bool = False,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "enable_thinking": enable_thinking,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    payload = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if session_id:
        headers["X-Session-Id"] = session_id
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=payload, headers=headers)
    t0 = time.monotonic()

    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            d = json.loads(resp.read())
        t_end = time.monotonic()
        wall_ms = (t_end - t0) * 1000.0
        tm = d.get("timings", {})
        us = d.get("usage", {})
        msg = d["choices"][0]["message"]
        ans = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        needle_ok = (expected in ans) or (enable_thinking and expected in reasoning)
        preview = (ans if ans else reasoning).replace("\n", " ")
        cached_tokens = us.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        if cached_tokens == 0 and "x-nefon-prefix-hit" in hdrs:
            try:
                cached_tokens = int(hdrs["x-nefon-prefix-hit"])
            except ValueError:
                pass
        miss_reason = hdrs.get("x-nefon-prefix-miss-reason", "") or ("hit" if cached_tokens > 0 else "cold")
        prompt_tokens = us.get("prompt_tokens", 0)
        completion_tokens = us.get("completion_tokens", 0)
        prompt_ms = float(tm.get("prompt_ms", wall_ms))
        pred_ms = float(tm.get("predicted_ms", max(0.0, wall_ms - prompt_ms)))
        pred_tps = float(tm.get("predicted_per_second", 0.0))
        return {
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "hit_pct": (100.0 * cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0,
            "miss_reason": miss_reason,
            "completion_tokens": completion_tokens,
            "prompt_ms": prompt_ms,
            "ttft_ms": prompt_ms,
            "queue_ms": 0.0,
            "prompt_per_second": float(tm.get("prompt_per_second", 0.0)),
            "predicted_ms": pred_ms,
            "predicted_per_second": pred_tps,
            "client_decode_ms": pred_ms,
            "client_decode_tps": pred_tps,
            "itl_p50_ms": (1000.0 / pred_tps) if pred_tps > 0 else 0.0,
            "itl_p95_ms": 0.0,
            "max_stall_ms": 0.0,
            "wall_ms": wall_ms,
            "t_send": t0,
            "t_first_tok": t0 + prompt_ms / 1000.0,
            "t_end": t_end,
            "token_events": [],
            "spec_steps": tm.get("spec_steps", 0),
            "m1_steps": tm.get("m1_steps", 0),
            "avg_accepted": tm.get("avg_accepted", 0.0),
            "needle_ok": needle_ok,
            "expected": expected,
            "assistant_content": ans,
            "answer_preview": preview[:60],
            "streamed": False,
        }

    # SSE streaming path: measures real client-perceived TTFT, ITL p50/p95, max stall, and token arrival timestamps
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_times: list[float] = []
    t_first_tok: float | None = None
    us: dict = {}
    tm: dict = {}
    hdrs: dict[str, str] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            now = time.monotonic()
            if "usage" in ev and isinstance(ev["usage"], dict):
                us = ev["usage"]
            if "timings" in ev and isinstance(ev["timings"], dict):
                tm = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
                if c or rc:
                    if t_first_tok is None:
                        t_first_tok = now
                    chunk_times.append(now)

    t_end = time.monotonic()
    wall_ms = (t_end - t0) * 1000.0
    if t_first_tok is None:
        t_first_tok = t_end
    ttft_ms = (t_first_tok - t0) * 1000.0
    client_decode_ms = max(0.0, (t_end - t_first_tok) * 1000.0)

    ans = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    needle_ok = (expected in ans) or (enable_thinking and expected in reasoning)
    preview = (ans if ans else reasoning).replace("\n", " ")

    prompt_tokens = int(us.get("prompt_tokens", 0))
    completion_tokens = int(us.get("completion_tokens", len(chunk_times)))
    cached_tokens = int((us.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    if cached_tokens == 0 and "x-nefon-prefix-hit" in hdrs:
        try:
            cached_tokens = int(hdrs["x-nefon-prefix-hit"])
        except ValueError:
            pass
    miss_reason = hdrs.get("x-nefon-prefix-miss-reason", "") or ("hit" if cached_tokens > 0 else "cold")

    # Client decode throughput: tokens after first token / (t_end - t_first_tok)
    if completion_tokens > 1 and client_decode_ms > 0.0:
        client_decode_tps = (completion_tokens - 1) * 1000.0 / client_decode_ms
    elif completion_tokens == 1 and client_decode_ms > 0.0:
        client_decode_tps = 1000.0 / client_decode_ms
    else:
        client_decode_tps = 0.0

    # Inter-token / inter-chunk latency distribution (ms)
    gaps_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    itl_p50_ms = _percentile(gaps_ms, 50.0)
    itl_p95_ms = _percentile(gaps_ms, 95.0)
    max_stall_ms = max(gaps_ms) if gaps_ms else 0.0

    # Weight each SSE chunk so sum(weights) == completion_tokens for 1s aggregate peak calculation
    tok_per_chunk = (float(completion_tokens) / float(len(chunk_times))) if chunk_times else 0.0
    token_events = [(ts, tok_per_chunk) for ts in chunk_times]

    server_prompt_ms = float(tm["prompt_ms"]) if "prompt_ms" in tm else ttft_ms
    queue_ms = max(0.0, ttft_ms - server_prompt_ms) if "prompt_ms" in tm else 0.0
    uncached_prompt = max(1, prompt_tokens - cached_tokens)
    prompt_tps = float(tm.get("prompt_per_second", (uncached_prompt * 1000.0 / server_prompt_ms) if server_prompt_ms > 0 else 0.0))
    pred_ms = float(tm["predicted_ms"]) if "predicted_ms" in tm else client_decode_ms
    pred_tps = float(tm["predicted_per_second"]) if "predicted_per_second" in tm else client_decode_tps

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "hit_pct": (100.0 * cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0,
        "miss_reason": miss_reason,
        "completion_tokens": completion_tokens,
        "prompt_ms": server_prompt_ms,
        "ttft_ms": ttft_ms,
        "queue_ms": queue_ms,
        "prompt_per_second": prompt_tps,
        "predicted_ms": pred_ms,
        "predicted_per_second": pred_tps,
        "client_decode_ms": client_decode_ms,
        "client_decode_tps": client_decode_tps,
        "itl_p50_ms": itl_p50_ms,
        "itl_p95_ms": itl_p95_ms,
        "max_stall_ms": max_stall_ms,
        "wall_ms": wall_ms,
        "t_send": t0,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "token_events": token_events,
        "spec_steps": tm.get("spec_steps", 0),
        "m1_steps": tm.get("m1_steps", 0),
        "avg_accepted": tm.get("avg_accepted", 0.0),
        "needle_ok": needle_ok,
        "expected": expected,
        "assistant_content": ans,
        "answer_preview": preview[:60],
        "streamed": True,
    }


def run_one(
    url: str,
    model: str,
    target_tokens: int,
    max_tokens: int,
    timeout: int,
    workload: str = "mixed",
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    api_key: str = "",
    stream: bool = False,
) -> dict:
    prompt, expected = make_prompt(target_tokens, workload=workload, max_tokens=max_tokens)
    r = send_chat(
        url=url,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        timeout=timeout,
        expected=expected,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        api_key=api_key,
        stream=stream,
    )
    r["target_tokens"] = target_tokens
    return r


def _strip_record_for_json(r: dict) -> dict:
    out = dict(r)
    out.pop("token_events", None)
    out.pop("assistant_content", None)
    return out


def _print_multi_header(streamed: bool = True) -> None:
    if streamed:
        print(
            f"{'Step':>4} | {'Sess':>6} | {'Turn':>4} | {'Prompt':>7} | {'Cached':>7} | {'Hit%':>6} | "
            f"{'TTFT':>8} | {'Decode':>9} | {'ITLp95':>7} | {'MaxStall':>8} | {'Wall':>7} | {'Needle':>6}",
            flush=True,
        )
        print("-" * 116, flush=True)
    else:
        print(
            f"{'Step':>4} | {'Sess':>6} | {'Turn':>4} | {'Prompt':>7} | {'Cached':>7} | {'Hit%':>6} | "
            f"{'Reason':<21} | {'Prefill':>8} | {'Decode':>9} | {'Wall':>7} | {'Needle':>6}",
            flush=True,
        )
        print("-" * 116, flush=True)


def _print_multi_row(step: int, sess_label: str, turn: int, r: dict) -> None:
    if r.get("streamed", False):
        print(
            f"{step:4d} | {sess_label:>6} | {turn:4d} | {r['prompt_tokens']:7d} | {r['cached_tokens']:7d} | "
            f"{r['hit_pct']:5.1f}% | {r['ttft_ms']:6.0f}ms | {r['client_decode_tps']:6.2f} t/s | "
            f"{r['itl_p95_ms']:5.1f}ms | {r['max_stall_ms']:6.0f}ms | {r['wall_ms']/1000.0:6.2f}s | "
            f"{'PASS' if r['needle_ok'] else 'FAIL':>6}",
            flush=True,
        )
    else:
        print(
            f"{step:4d} | {sess_label:>6} | {turn:4d} | {r['prompt_tokens']:7d} | {r['cached_tokens']:7d} | "
            f"{r['hit_pct']:5.1f}% | {r['miss_reason'][:21]:<21} | {r['prompt_ms']:6.0f}ms | "
            f"{r['predicted_per_second']:6.2f} t/s | {r['wall_ms']/1000.0:6.2f}s | "
            f"{'PASS' if r['needle_ok'] else 'FAIL':>6}",
            flush=True,
        )


def _summarize_multi(
    mode: str,
    records: list[dict],
    total_wall_s: float,
    stats_after: dict | None,
    json_out: bool,
    cold_phase_wall_s: float | None = None,
    warm_phase_window: tuple[float, float] | None = None,
    extra_summary: dict | None = None,
) -> dict:
    cold = [r for r in records if r["turn"] == 1 and not r.get("is_side", False)]
    warm = [r for r in records if r["turn"] > 1 and not r.get("is_side", False)]
    sides = [r for r in records if r.get("is_side", False)]

    tot_prompt = sum(r["prompt_tokens"] for r in records)
    tot_cached = sum(r["cached_tokens"] for r in records)
    tot_out = sum(r["completion_tokens"] for r in records)
    warm_prompt = sum(r["prompt_tokens"] for r in warm)
    warm_cached = sum(r["cached_tokens"] for r in warm)
    warm_out = sum(r["completion_tokens"] for r in warm)

    cold_pre_ms = statistics.mean(r["prompt_ms"] for r in cold) if cold else 0.0
    warm_pre_ms = statistics.mean(r["prompt_ms"] for r in warm) if warm else 0.0
    cold_ttfts = [r.get("ttft_ms", r["prompt_ms"]) for r in cold]
    warm_ttfts = [r.get("ttft_ms", r["prompt_ms"]) for r in warm]
    cold_ttft_p50 = _percentile(cold_ttfts, 50.0)
    cold_ttft_p95 = _percentile(cold_ttfts, 95.0)
    warm_ttft_p50 = _percentile(warm_ttfts, 50.0)
    warm_ttft_p95 = _percentile(warm_ttfts, 95.0)
    warm_p95_ms = _percentile([r["prompt_ms"] for r in warm], 95.0)

    # Prefer client-observed decode speed when streamed (reflects real token delivery rate)
    dec_key = "client_decode_tps" if any(r.get("streamed", False) for r in records) else "predicted_per_second"
    mean_dec_tps = statistics.mean(r[dec_key] for r in records) if records else 0.0
    warm_dec_vals = [r[dec_key] for r in warm]
    warm_dec_tps = statistics.mean(warm_dec_vals) if warm_dec_vals else mean_dec_tps
    warm_dec_p50 = _percentile(warm_dec_vals, 50.0)
    warm_dec_min = min(warm_dec_vals) if warm_dec_vals else 0.0

    warm_itl_p95 = _percentile([r.get("itl_p95_ms", 0.0) for r in warm if r.get("streamed", False)], 95.0)
    warm_max_stall = max((r.get("max_stall_ms", 0.0) for r in warm if r.get("streamed", False)), default=0.0)

    # Cold phase prefill throughput (input tok/s)
    cold_uncached = sum(max(0, r["prompt_tokens"] - r["cached_tokens"]) for r in cold)
    if cold_phase_wall_s is None and cold:
        cold_phase_wall_s = max(r["t_end"] for r in cold) - min(r["t_send"] for r in cold)
    cold_prefill_window_s = (
        max(r["t_first_tok"] for r in cold) - min(r["t_send"] for r in cold)
        if cold else 0.0
    )
    cold_input_tps = (cold_uncached / cold_prefill_window_s) if cold_prefill_window_s > 0 else 0.0

    # Warm steady-state phase aggregate output throughput (excludes Turn 1 cold prefill)
    if warm_phase_window is not None:
        w_t0, w_t1 = warm_phase_window
        warm_phase_wall_s = max(0.0, w_t1 - w_t0)
        warm_win_out = sum(
            r["completion_tokens"] for r in records
            if r.get("t_send", 0.0) >= w_t0 - 0.05
        )
    elif warm:
        w_t0 = min(r["t_send"] for r in warm)
        w_t1 = max(r["t_end"] for r in warm)
        warm_phase_wall_s = max(0.0, w_t1 - w_t0)
        warm_win_out = warm_out
    else:
        w_t0, w_t1 = None, None
        warm_phase_wall_s = 0.0
        warm_win_out = 0

    warm_agg_out_tps = (warm_win_out / warm_phase_wall_s) if warm_phase_wall_s > 0 else 0.0
    if warm:
        wd_t0 = min(r["t_first_tok"] for r in warm)
        wd_t1 = max(r["t_end"] for r in warm)
        warm_decode_window_s = max(0.0, wd_t1 - wd_t0)
    else:
        warm_decode_window_s = 0.0
    warm_pure_decode_agg_tps = (warm_out / warm_decode_window_s) if warm_decode_window_s > 0 else 0.0

    all_events: list[tuple[float, float]] = []
    for r in records:
        all_events.extend(r.get("token_events") or [])
    peak_1s_agg_tps = _compute_peak_1s_tps(all_events, w_t0, w_t1) if warm else _compute_peak_1s_tps(all_events)

    agg_out_tps = (tot_out / total_wall_s) if total_wall_s > 0 else 0.0
    warm_wall_s = sum(r["wall_ms"] for r in warm) / 1000.0
    host_cache = (stats_after or {}).get("host_prefix_cache", {})
    vram = (stats_after or {}).get("vram", {})

    summary = {
        "mode": mode,
        "requests": len(records),
        "cold_turns": len(cold),
        "warm_turns": len(warm),
        "side_turns": len(sides),
        "all_needles_pass": all(r["needle_ok"] for r in records),
        "needles_passed": sum(1 for r in records if r["needle_ok"]),
        "total_wall_s": round(total_wall_s, 3),
        "cold_phase_wall_s": round(cold_phase_wall_s or 0.0, 3),
        "warm_phase_wall_s": round(warm_phase_wall_s, 3),
        "total_prompt_tokens": tot_prompt,
        "total_cached_tokens": tot_cached,
        "overall_hit_pct": round((100.0 * tot_cached / tot_prompt) if tot_prompt else 0.0, 2),
        "warm_hit_pct": round((100.0 * warm_cached / warm_prompt) if warm_prompt else 0.0, 2),
        "cold_prefill_mean_ms": round(cold_pre_ms, 1),
        "warm_prefill_mean_ms": round(warm_pre_ms, 1),
        "warm_prefill_p95_ms": round(warm_p95_ms, 1),
        "cold_ttft_p50_ms": round(cold_ttft_p50, 1),
        "cold_ttft_p95_ms": round(cold_ttft_p95, 1),
        "warm_ttft_p50_ms": round(warm_ttft_p50, 1),
        "warm_ttft_p95_ms": round(warm_ttft_p95, 1),
        "cold_input_tps": round(cold_input_tps, 1),
        "prefill_speedup_x": round((cold_ttft_p50 / warm_ttft_p50) if warm_ttft_p50 > 0 else 0.0, 2),
        "mean_stream_decode_tps": round(mean_dec_tps, 2),
        "warm_stream_decode_tps": round(warm_dec_tps, 2),
        "warm_stream_decode_p50_tps": round(warm_dec_p50, 2),
        "warm_stream_decode_min_tps": round(warm_dec_min, 2),
        "warm_itl_p95_ms": round(warm_itl_p95, 2),
        "warm_max_stall_ms": round(warm_max_stall, 1),
        "warm_agg_output_tps": round(warm_agg_out_tps, 2),
        "warm_pure_decode_agg_tps": round(warm_pure_decode_agg_tps, 2),
        "peak_1s_agg_tps": round(peak_1s_agg_tps, 2),
        "total_output_tokens": tot_out,
        "aggregate_output_tps": round(agg_out_tps, 2),
        "warm_output_tokens": warm_out,
        "warm_sum_wall_s": round(warm_wall_s, 3),
        "host_prefix_cache": host_cache,
        "vram": vram,
        "kv_cache": (stats_after or {}).get("kv_cache", ""),
        "max_batch_slots": (stats_after or {}).get("max_batch_slots", 0),
        "drafter": (stats_after or {}).get("drafter", ""),
    }
    if extra_summary:
        summary.update(extra_summary)
    if json_out:
        print(json.dumps({"summary": summary}), flush=True)
    else:
        print("-" * 116, flush=True)
        print(
            f"SUMMARY [{mode}] reqs={summary['requests']} needles={summary['needles_passed']}/{summary['requests']} "
            f"wall={summary['total_wall_s']:.2f}s (cold={summary['cold_phase_wall_s']:.2f}s, warm={summary['warm_phase_wall_s']:.2f}s) "
            f"warm_hit={summary['warm_hit_pct']:.1f}%",
            flush=True,
        )
        print(
            f"  Cold Phase (T1):   TTFT p50={summary['cold_ttft_p50_ms']:.0f}ms  p95={summary['cold_ttft_p95_ms']:.0f}ms  "
            f"input_throughput={summary['cold_input_tps']:.0f} tok/s ({cold_uncached} prompt tok)",
            flush=True,
        )
        if warm:
            print(
                f"  Warm Steady-State: TTFT p50={summary['warm_ttft_p50_ms']:.0f}ms  p95={summary['warm_ttft_p95_ms']:.0f}ms  "
                f"speedup={summary['prefill_speedup_x']:.1f}x  ITL_p95={summary['warm_itl_p95_ms']:.1f}ms  "
                f"max_stall={summary['warm_max_stall_ms']:.0f}ms",
                flush=True,
            )
            print(
                f"  Warm Decode:       per_stream={summary['warm_stream_decode_tps']:.2f} t/s "
                f"(p50={summary['warm_stream_decode_p50_tps']:.2f}, min={summary['warm_stream_decode_min_tps']:.2f})  "
                f"warm_agg={summary['warm_agg_output_tps']:.2f} t/s ({warm_win_out} tok / {warm_phase_wall_s:.2f}s)  "
                f"peak_1s={summary['peak_1s_agg_tps']:.2f} t/s",
                flush=True,
            )
        print(
            f"  End-to-End (All):  e2e_out={summary['aggregate_output_tps']:.2f} t/s "
            f"({tot_out} tok / {total_wall_s:.2f}s incl. cold prefill)",
            flush=True,
        )
        if extra_summary and "main_solo_decode_tps" in extra_summary:
            print(
                f"  Main Impact:       solo={extra_summary['main_solo_decode_tps']:.2f} t/s (TTFT={extra_summary['main_solo_ttft_ms']:.0f}ms) -> "
                f"under_load={extra_summary['main_loaded_decode_tps']:.2f} t/s ({extra_summary['main_retention_pct']:.1f}% of solo, "
                f"TTFT_p95={extra_summary['main_loaded_ttft_p95_ms']:.0f}ms, max_stall={extra_summary['main_loaded_max_stall_ms']:.0f}ms)",
                flush=True,
            )
            print(
                f"  Subagents:         reqs={extra_summary['subagent_reqs']} needles={extra_summary['subagent_needles_passed']}/{extra_summary['subagent_reqs']}  "
                f"cold_TTFT_p50={extra_summary['subagent_cold_ttft_p50_ms']:.0f}ms  "
                f"warm_TTFT_p50={extra_summary['subagent_warm_ttft_p50_ms']:.0f}ms  "
                f"warm_decode={extra_summary['subagent_warm_decode_tps']:.2f} t/s",
                flush=True,
            )
        if host_cache or vram:
            print(
                f"  Memory:            VRAM={vram.get('used_mib', 0):.0f}/{vram.get('total_mib', 0):.0f} MiB  "
                f"HostCache={host_cache.get('entries', 0)} entries "
                f"({host_cache.get('used_mib', 0):.1f}/{host_cache.get('budget_mib', 0):.1f} MiB)  "
                f"kv={summary['kv_cache']} batch={summary['max_batch_slots']} drafter={summary['drafter']}",
                flush=True,
            )
    return summary


def run_side_probe_mode(args: argparse.Namespace, main_len: int) -> int:
    side_lens = [parse_length(x) for x in args.side_lengths.split(",") if x.strip()]
    stats_url = derive_endpoint_url(args.url, "/api/stats")
    use_stream = True if args.stream is None else args.stream
    needle_key = f"BUILD_REFERENCE_TAG_{main_len}_MAIN"
    prompt1, expected_main = make_prompt(main_len, workload=args.workload, seed=1, tag="MAIN", max_tokens=args.max_tokens)
    messages: list[dict] = [{"role": "user", "content": prompt1}]
    main_sid = "bench-main-session"
    records: list[dict] = []

    if not args.json:
        _print_multi_header(streamed=use_stream)

    t_all = time.monotonic()
    step = 0
    for turn in range(1, args.turns + 1):
        if turn > 1:
            for si, slen in enumerate(side_lens):
                step += 1
                sprompt, sexpected = make_prompt(
                    slen, workload=args.workload, seed=100 + turn * 10 + si, tag=f"SIDE{turn}_{si}",
                    max_tokens=args.max_tokens,
                )
                ssid = main_sid if args.same_session_id else f"bench-side-{turn}-{si}"
                sr = send_chat(
                    url=args.url,
                    model=args.model,
                    messages=[{"role": "user", "content": sprompt}],
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    expected=sexpected,
                    enable_thinking=args.thinking,
                    reasoning_effort=args.reasoning_effort,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    session_id=ssid,
                    api_key=args.api_key,
                    stream=use_stream,
                )
                sr.update({"step": step, "session": f"side{si}", "turn": 1, "is_side": True})
                records.append(sr)
                if args.json:
                    print(json.dumps(_strip_record_for_json(sr)), flush=True)
                else:
                    _print_multi_row(step, f"side{si}", 1, sr)

            messages.append({
                "role": "user",
                "content": make_followup(
                    args.turn_delta, args.workload, seed=1, turn_idx=turn,
                    needle_key=needle_key, max_tokens=args.max_tokens,
                ),
            })

        step += 1
        mr = send_chat(
            url=args.url,
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            expected=expected_main,
            enable_thinking=args.thinking,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            session_id=main_sid,
            api_key=args.api_key,
            stream=use_stream,
        )
        messages.append({"role": "assistant", "content": mr["assistant_content"]})
        mr.update({"step": step, "session": "main", "turn": turn, "is_side": False})
        records.append(mr)
        if args.json:
            print(json.dumps(_strip_record_for_json(mr)), flush=True)
        else:
            _print_multi_row(step, "main", turn, mr)

    total_wall_s = time.monotonic() - t_all
    summary = _summarize_multi("side-probe", records, total_wall_s, fetch_stats(stats_url, args.api_key), args.json)
    return 0 if summary["all_needles_pass"] else 1


def run_interleaved_mode(args: argparse.Namespace, ctx_len: int) -> int:
    stats_url = derive_endpoint_url(args.url, "/api/stats")
    use_stream = True if args.stream is None else args.stream
    sessions = []
    for s in range(args.sessions):
        tag = f"S{s}"
        needle_key = f"BUILD_REFERENCE_TAG_{ctx_len}_{tag}"
        p1, exp = make_prompt(ctx_len, workload=args.workload, seed=s + 1, tag=tag, max_tokens=args.max_tokens)
        sessions.append({
            "id": s,
            "label": tag,
            "sid": f"bench-sess-{s}",
            "needle_key": needle_key,
            "expected": exp,
            "messages": [{"role": "user", "content": p1}],
        })

    records: list[dict] = []
    if not args.json:
        _print_multi_header(streamed=use_stream)

    t_all = time.monotonic()
    t_warm_start: float | None = None
    cold_wall_s: float | None = None
    step = 0
    for turn in range(1, args.turns + 1):
        if turn == 2:
            t_warm_start = time.monotonic()
            cold_wall_s = t_warm_start - t_all
        for sess in sessions:
            if turn > 1:
                sess["messages"].append({
                    "role": "user",
                    "content": make_followup(
                        args.turn_delta, args.workload, seed=sess["id"] + 1,
                        turn_idx=turn, needle_key=sess["needle_key"], max_tokens=args.max_tokens,
                    ),
                })
            step += 1
            r = send_chat(
                url=args.url,
                model=args.model,
                messages=sess["messages"],
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                expected=sess["expected"],
                enable_thinking=args.thinking,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                session_id=sess["sid"],
                api_key=args.api_key,
                stream=use_stream,
            )
            sess["messages"].append({"role": "assistant", "content": r["assistant_content"]})
            r.update({"step": step, "session": sess["label"], "turn": turn, "is_side": False})
            records.append(r)
            if args.json:
                print(json.dumps(_strip_record_for_json(r)), flush=True)
            else:
                _print_multi_row(step, sess["label"], turn, r)

    t_end = time.monotonic()
    total_wall_s = t_end - t_all
    warm_win = (t_warm_start, t_end) if t_warm_start is not None else None
    summary = _summarize_multi(
        f"interleaved-{args.sessions}x{ctx_len//1024}k",
        records, total_wall_s, fetch_stats(stats_url, args.api_key), args.json,
        cold_phase_wall_s=cold_wall_s,
        warm_phase_window=warm_win,
    )
    return 0 if summary["all_needles_pass"] else 1


def run_parallel_mode(args: argparse.Namespace, ctx_len: int) -> int:
    stats_url = derive_endpoint_url(args.url, "/api/stats")
    use_stream = True if args.stream is None else args.stream
    conc = args.concurrency if args.concurrency > 0 else args.sessions
    use_barrier = bool(args.warmup_barrier and args.turns >= 2 and conc >= args.sessions)
    barrier = threading.Barrier(args.sessions) if use_barrier else None
    records: list[dict] = []
    lock = threading.Lock()
    step_counter = [0]
    warm_t0_box: list[float | None] = [None]
    cold_wall_box: list[float | None] = [None]

    if not args.json:
        _print_multi_header(streamed=use_stream)

    t_all = time.monotonic()

    def worker(s_idx: int) -> list[dict]:
        tag = f"P{s_idx}"
        needle_key = f"BUILD_REFERENCE_TAG_{ctx_len}_{tag}"
        p1, exp = make_prompt(ctx_len, workload=args.workload, seed=s_idx + 1, tag=tag, max_tokens=args.max_tokens)
        messages: list[dict] = [{"role": "user", "content": p1}]
        sid = f"bench-par-{s_idx}"
        local_recs: list[dict] = []
        if args.stagger_ms > 0 and s_idx > 0:
            time.sleep((s_idx * args.stagger_ms) / 1000.0)
        for turn in range(1, args.turns + 1):
            if turn == 2 and barrier is not None:
                idx = barrier.wait()
                if idx == 0:
                    now = time.monotonic()
                    warm_t0_box[0] = now
                    cold_wall_box[0] = now - t_all
            if turn > 1:
                if args.think_delay_ms > 0:
                    time.sleep(args.think_delay_ms / 1000.0)
                messages.append({
                    "role": "user",
                    "content": make_followup(
                        args.turn_delta, args.workload, seed=s_idx + 1,
                        turn_idx=turn, needle_key=needle_key, max_tokens=args.max_tokens,
                    ),
                })
            r = send_chat(
                url=args.url,
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                expected=exp,
                enable_thinking=args.thinking,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                session_id=sid,
                api_key=args.api_key,
                stream=use_stream,
            )
            messages.append({"role": "assistant", "content": r["assistant_content"]})
            with lock:
                step_counter[0] += 1
                st = step_counter[0]
                r.update({"step": st, "session": tag, "turn": turn, "is_side": False})
                records.append(r)
                if args.json:
                    print(json.dumps(_strip_record_for_json(r)), flush=True)
                else:
                    _print_multi_row(st, tag, turn, r)
            local_recs.append(r)
        return local_recs

    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(worker, s) for s in range(args.sessions)]
        for f in as_completed(futs):
            f.result()
    t_end = time.monotonic()
    total_wall_s = t_end - t_all
    warm_win = (warm_t0_box[0], t_end) if warm_t0_box[0] is not None else None
    summary = _summarize_multi(
        f"parallel-{args.sessions}s-c{conc}-{ctx_len//1024}k",
        records, total_wall_s, fetch_stats(stats_url, args.api_key), args.json,
        cold_phase_wall_s=cold_wall_box[0],
        warm_phase_window=warm_win,
    )
    return 0 if summary["all_needles_pass"] else 1


def run_agent_mix_mode(args: argparse.Namespace, main_len: int) -> int:
    """Realistic coding-agent workload: 1 dominant main session + staggered shorter subagents.

    Timeline:
      1. Main session M0 runs Turn 1 (cold warmup) + Turn 2 (solo warm baseline).
      2. Subagents SA0..SA{K-1} launch staggered (--stagger-ms) while M0 continues Turns 3..T.
      3. Reports Main Solo vs Main Under Load (% speed retention, TTFT p95, max stall) + Subagent metrics.
    """
    stats_url = derive_endpoint_url(args.url, "/api/stats")
    use_stream = True if args.stream is None else args.stream
    sub_len = parse_length(args.subagent_length)
    num_sub = args.subagents if args.subagents > 0 else max(1, args.sessions - 1)
    main_turns = max(3, args.turns)
    sub_turns = max(1, args.subagent_turns)
    sub_max_tok = args.subagent_max_tokens if args.subagent_max_tokens > 0 else min(args.max_tokens, 256)
    stagger_ms = args.stagger_ms if args.stagger_ms > 0 else 1500

    records: list[dict] = []
    lock = threading.Lock()
    step_counter = [0]

    if not args.json:
        _print_multi_header(streamed=use_stream)

    def record_row(tag: str, turn: int, r: dict, is_side: bool, role: str) -> None:
        with lock:
            step_counter[0] += 1
            st = step_counter[0]
            r.update({"step": st, "session": tag, "turn": turn, "is_side": is_side, "role": role})
            records.append(r)
            if args.json:
                print(json.dumps(_strip_record_for_json(r)), flush=True)
            else:
                _print_multi_row(st, tag, turn, r)

    t_all = time.monotonic()

    # Phase 1: Main session cold warmup (T1) + solo warm baseline (T2)
    main_key = f"BUILD_REFERENCE_TAG_{main_len}_MAIN"
    p1, exp_main = make_prompt(main_len, workload=args.workload, seed=1, tag="MAIN", max_tokens=args.max_tokens)
    main_msgs: list[dict] = [{"role": "user", "content": p1}]
    main_sid = "bench-agent-main"

    r_m1 = send_chat(
        url=args.url, model=args.model, messages=main_msgs, max_tokens=args.max_tokens,
        timeout=args.timeout, expected=exp_main, enable_thinking=args.thinking,
        reasoning_effort=args.reasoning_effort, temperature=args.temperature,
        top_p=args.top_p, top_k=args.top_k, session_id=main_sid, api_key=args.api_key, stream=use_stream,
    )
    main_msgs.append({"role": "assistant", "content": r_m1["assistant_content"]})
    record_row("MAIN", 1, r_m1, is_side=False, role="main_cold")

    cold_wall_s = time.monotonic() - t_all

    # Turn 2: solo warm baseline
    main_msgs.append({
        "role": "user",
        "content": make_followup(args.turn_delta, args.workload, seed=1, turn_idx=2,
                                 needle_key=main_key, max_tokens=args.max_tokens),
    })
    r_m2 = send_chat(
        url=args.url, model=args.model, messages=main_msgs, max_tokens=args.max_tokens,
        timeout=args.timeout, expected=exp_main, enable_thinking=args.thinking,
        reasoning_effort=args.reasoning_effort, temperature=args.temperature,
        top_p=args.top_p, top_k=args.top_k, session_id=main_sid, api_key=args.api_key, stream=use_stream,
    )
    main_msgs.append({"role": "assistant", "content": r_m2["assistant_content"]})
    record_row("MAIN", 2, r_m2, is_side=False, role="main_solo")

    # Phase 2: Main continues Turns 3..main_turns while staggered subagents run concurrently
    t_mix_start = time.monotonic()

    def run_main_loaded() -> None:
        for turn in range(3, main_turns + 1):
            if args.think_delay_ms > 0:
                time.sleep(args.think_delay_ms / 1000.0)
            main_msgs.append({
                "role": "user",
                "content": make_followup(args.turn_delta, args.workload, seed=1, turn_idx=turn,
                                         needle_key=main_key, max_tokens=args.max_tokens),
            })
            rm = send_chat(
                url=args.url, model=args.model, messages=main_msgs, max_tokens=args.max_tokens,
                timeout=args.timeout, expected=exp_main, enable_thinking=args.thinking,
                reasoning_effort=args.reasoning_effort, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k, session_id=main_sid, api_key=args.api_key, stream=use_stream,
            )
            main_msgs.append({"role": "assistant", "content": rm["assistant_content"]})
            record_row("MAIN", turn, rm, is_side=False, role="main_loaded")

    def run_subagent(idx: int) -> None:
        if stagger_ms > 0:
            time.sleep(((idx + 1) * stagger_ms) / 1000.0)
        tag = f"SA{idx}"
        skey = f"BUILD_REFERENCE_TAG_{sub_len}_{tag}"
        sp1, sexp = make_prompt(sub_len, workload=args.workload, seed=200 + idx, tag=tag, max_tokens=sub_max_tok)
        smsgs: list[dict] = [{"role": "user", "content": sp1}]
        ssid = f"bench-agent-sub-{idx}"
        for sturn in range(1, sub_turns + 1):
            if sturn > 1:
                if args.think_delay_ms > 0:
                    time.sleep(args.think_delay_ms / 1000.0)
                smsgs.append({
                    "role": "user",
                    "content": make_followup(args.turn_delta, args.workload, seed=200 + idx,
                                             turn_idx=sturn, needle_key=skey, max_tokens=sub_max_tok),
                })
            rs = send_chat(
                url=args.url, model=args.model, messages=smsgs, max_tokens=sub_max_tok,
                timeout=args.timeout, expected=sexp, enable_thinking=args.thinking,
                reasoning_effort=args.reasoning_effort, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k, session_id=ssid, api_key=args.api_key, stream=use_stream,
            )
            smsgs.append({"role": "assistant", "content": rs["assistant_content"]})
            record_row(tag, sturn, rs, is_side=True, role="subagent")

    with ThreadPoolExecutor(max_workers=1 + num_sub) as ex:
        futs = [ex.submit(run_main_loaded)]
        for i in range(num_sub):
            futs.append(ex.submit(run_subagent, i))
        for f in as_completed(futs):
            f.result()

    t_end = time.monotonic()
    total_wall_s = t_end - t_all

    dec_key = "client_decode_tps" if use_stream else "predicted_per_second"
    main_loaded = [r for r in records if r.get("role") == "main_loaded"]
    sub_all = [r for r in records if r.get("role") == "subagent"]
    sub_cold = [r for r in sub_all if r["turn"] == 1]
    sub_warm = [r for r in sub_all if r["turn"] > 1]

    solo_tps = r_m2[dec_key]
    loaded_tps = statistics.mean(r[dec_key] for r in main_loaded) if main_loaded else 0.0
    extra = {
        "main_solo_ttft_ms": round(r_m2["ttft_ms"], 1),
        "main_solo_decode_tps": round(solo_tps, 2),
        "main_loaded_decode_tps": round(loaded_tps, 2),
        "main_retention_pct": round((100.0 * loaded_tps / solo_tps) if solo_tps > 0 else 0.0, 1),
        "main_loaded_ttft_p95_ms": round(_percentile([r["ttft_ms"] for r in main_loaded], 95.0), 1),
        "main_loaded_max_stall_ms": round(max((r["max_stall_ms"] for r in main_loaded), default=0.0), 1),
        "subagent_reqs": len(sub_all),
        "subagent_needles_passed": sum(1 for r in sub_all if r["needle_ok"]),
        "subagent_cold_ttft_p50_ms": round(_percentile([r["ttft_ms"] for r in sub_cold], 50.0), 1),
        "subagent_warm_ttft_p50_ms": round(_percentile([r["ttft_ms"] for r in sub_warm], 50.0), 1),
        "subagent_warm_decode_tps": round(statistics.mean(r[dec_key] for r in sub_warm), 2) if sub_warm else 0.0,
    }
    summary = _summarize_multi(
        f"agent-mix-main{main_len//1024}k+{num_sub}x{sub_len//1024}k",
        records, total_wall_s, fetch_stats(stats_url, args.api_key), args.json,
        cold_phase_wall_s=cold_wall_s,
        warm_phase_window=(t_mix_start, t_end),
        extra_summary=extra,
    )
    return 0 if summary["all_needles_pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark long-context prefill/decode, needle recall, and parallel sessions")
    ap.add_argument("--url", default="http://127.0.0.1:8902/v1/chat/completions",
                    help="Server base URL or /v1/chat/completions endpoint (default: http://127.0.0.1:8902/v1/chat/completions)")
    ap.add_argument("--model", default="", help="Model ID (default: auto-detect from /v1/models)")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--mode", default="single",
                    choices=["single", "side-probe", "interleaved", "parallel", "agent-mix"],
                    help="Benchmark mode: single (default), side-probe, interleaved, parallel, or agent-mix")
    ap.add_argument("--lengths", default="2k,4k,16k,32k,64k,128k",
                    help="Comma-separated context lengths (first length used for multi-session modes)")
    ap.add_argument("--workload", default="mixed", choices=["mixed", "code", "prose", "repetitive"],
                    help="Prompt workload type (default: mixed unique code+prose)")
    ap.add_argument("--sessions", type=int, default=4, help="Number of distinct sessions (interleaved/parallel)")
    ap.add_argument("--turns", type=int, default=3, help="Turns per session (side-probe/interleaved/parallel/agent-mix)")
    ap.add_argument("--turn-delta", type=int, default=384, help="Incremental tokens appended on turns 2..T")
    ap.add_argument("--concurrency", type=int, default=0, help="Worker threads for parallel mode (0 = --sessions)")
    ap.add_argument("--think-delay-ms", type=int, default=0, help="Simulated tool/user pause between turns (ms)")
    ap.add_argument("--stagger-ms", type=int, default=0,
                    help="Stagger launch delay between sessions/subagents in ms (default: 0 for parallel, 1500 for agent-mix)")
    ap.add_argument("--warmup-barrier", action=argparse.BooleanOptionalAction, default=True,
                    help="Synchronize sessions after Turn 1 in parallel mode to isolate warm steady-state throughput (default: true)")
    ap.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                    help="Use SSE streaming for true client TTFT/ITL/stall metrics (default: on for multi-session modes, off for single)")
    ap.add_argument("--subagents", type=int, default=0,
                    help="Number of background subagents for agent-mix mode (default: max(1, --sessions - 1))")
    ap.add_argument("--subagent-length", default="16k",
                    help="Context length per subagent in agent-mix mode (default: 16k)")
    ap.add_argument("--subagent-turns", type=int, default=2,
                    help="Turns per subagent in agent-mix mode (default: 2)")
    ap.add_argument("--subagent-max-tokens", type=int, default=256,
                    help="Max output tokens per subagent turn in agent-mix mode (default: 256)")
    ap.add_argument("--side-lengths", default="3k,6k", help="Comma-separated side prompt lengths for side-probe mode")
    ap.add_argument("--same-session-id", action=argparse.BooleanOptionalAction, default=True,
                    help="Reuse main X-Session-Id for side prompts in side-probe mode (default: true)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--thinking", action="store_true", help="Enable thinking/reasoning mode")
    ap.add_argument("--reasoning-effort", default=None, help="Reasoning effort (low, medium, high, xhigh)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="Emit JSON lines")
    args = ap.parse_args()

    args.url = normalize_chat_url(args.url)
    if not args.model:
        args.model = detect_model_id(args.url, api_key=args.api_key)

    lengths = [parse_length(x) for x in args.lengths.split(",") if x.strip()]
    if args.mode == "side-probe":
        return run_side_probe_mode(args, lengths[0])
    if args.mode == "interleaved":
        return run_interleaved_mode(args, lengths[0])
    if args.mode == "parallel":
        return run_parallel_mode(args, lengths[0])
    if args.mode == "agent-mix":
        return run_agent_mix_mode(args, lengths[0])

    use_stream = False if args.stream is None else args.stream
    if not args.json:
        print(
            f"{'Target':>7} | {'Prompt':>7} | {'Prefill':>10} | {'Time':>7} | "
            f"{'Out':>4} | {'Decode':>9} | {'Spec/M1':>9} | {'Acc':>5} | {'Needle':>6}",
            flush=True,
        )
        print("-" * 85, flush=True)

    results = []
    for tgt in lengths:
        r = run_one(
            args.url,
            args.model,
            tgt,
            args.max_tokens,
            args.timeout,
            workload=args.workload,
            enable_thinking=args.thinking,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            api_key=args.api_key,
            stream=use_stream,
        )
        results.append(r)
        if args.json:
            print(json.dumps(_strip_record_for_json(r)), flush=True)
        else:
            dec_val = r["client_decode_tps"] if use_stream else r["predicted_per_second"]
            print(
                f"{tgt:7d} | {r['prompt_tokens']:7d} | "
                f"{r['prompt_per_second']:7.1f} t/s | {r['ttft_ms']/1000:6.1f}s | "
                f"{r['completion_tokens']:4d} | {dec_val:6.2f} t/s | "
                f"{r['spec_steps']:4d}/{r['m1_steps']:<4d} | "
                f"{r['avg_accepted']:5.2f} | {'PASS' if r['needle_ok'] else 'FAIL':>6}",
                flush=True,
            )
    return 0 if all(r["needle_ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
