#!/usr/bin/env python3
"""Unified benchmark & needle-in-a-haystack verification script for nefon-serve.

Stdlib-only (no external pip dependencies). Measures TTFT, decode tok/s,
X-Nefon-Prefix-Hit, X-Nefon-Prefix-Miss-Reason, and X-Nefon-Spec-Acc across:
  - struct: structured JSON / code generation
  - conv:   multi-turn conversational / tool-use style prompt
  - prose:  long-form technical prose
  - needle: 2k..64k verbatim passkey recall check
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


PROMPTS = {
    "struct": (
        "Emit a valid JSON object (no markdown fences) describing a 3-stage CUDA/HIP "
        "inference pipeline with keys: stages (array of {name, latency_ms, memory_mb}), "
        "bottleneck, and recommended_kv_mode."
    ),
    "conv": (
        "You are assisting a systems engineer debugging a 52-layer LLM server. "
        "Explain in 4 concise bullet points why prefix-cache misses happen on sliding-window "
        "attention layers and how to diagnose them using HTTP response headers."
    ),
    "prose": (
        "Write a clear, detailed technical overview of speculative decoding with a "
        "5-layer DFlash2 drafter, covering verification batch size, acceptance rate, "
        "and why token-level KV cache alignment matters."
    ),
}


def post_chat(base_url: str, model: str, messages: list, max_tokens: int,
              temperature: float, api_key: str, timeout_s: float,
              extra_body: dict | None = None) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body_obj = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if extra_body:
        body_obj.update(extra_body)
    payload = json.dumps(body_obj).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(raw)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    return {
        "elapsed_ms": elapsed_ms,
        "finish_reason": choice.get("finish_reason", "unknown"),
        "content": msg.get("content") or "",
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "prefill_ms": timings.get("prefill_ms", 0.0),
        "decode_tps": timings.get("decode_tok_per_s", timings.get("predicted_per_second", 0.0)),
        "avg_accepted": timings.get("avg_accepted", 0.0),
        "hdr_prefix_hit": hdrs.get("x-nefon-prefix-hit", "-"),
        "hdr_miss_reason": hdrs.get("x-nefon-prefix-miss-reason", "-"),
        "hdr_spec_acc": hdrs.get("x-nefon-spec-acc", "-"),
    }


def make_needle_prompt(target_tokens: int, passkey: str) -> str:
    filler = (
        "Systems telemetry log entry: node=gpu0, ring_buffer=ok, kv_pages=aligned, "
        "thermals=nominal, dma_channel=pinned. "
    )
    # ~24 tokens per filler sentence
    repeats = max(16, target_tokens // 24)
    half = repeats // 2
    front = filler * half
    back = filler * (repeats - half)
    return (
        f"{front}\n"
        f"CRITICAL PASSKEY RECORD: The exact verification passkey is {passkey} .\n"
        f"{back}\n"
        "Question: What is the exact verification passkey stated in the text above? "
        "Reply with ONLY the passkey."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified benchmark & needle suite for nefon-serve")
    ap.add_argument("--url", default="http://127.0.0.1:8902", help="Server base URL")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b", help="Model ID")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--suites", default="struct,conv,prose,needle",
                    help="Comma-separated suites: struct,conv,prose,needle")
    ap.add_argument("--needle-sizes", default="2048,8192,32768,65536",
                    help="Comma-separated approximate token lengths for needle checks")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout (s)")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON results")
    ap.add_argument("--baseline", default="", help="Optional baseline JSON from a previous run to compare deltas")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    results = []

    print(f"Benchmarking {args.url} (model={args.model})")
    print("-" * 96)
    print(f"{'Suite':<14} {'InTok':>7} {'OutTok':>7} {'Dec(t/s)':>9} {'Prefill(ms)':>11} "
          f"{'PrefixHit':>10} {'MissReason':<18} {'SpecAcc':>7} {'Status'}")
    print("-" * 96)

    for suite in suites:
        if suite in PROMPTS:
            res = post_chat(
                args.url, args.model,
                [{"role": "user", "content": PROMPTS[suite]}],
                args.max_tokens, args.temperature, args.api_key, args.timeout,
            )
            res["suite"] = suite
            res["ok"] = (res["completion_tokens"] > 0)
            results.append(res)
            print(f"{suite:<14} {res['prompt_tokens']:>7} {res['completion_tokens']:>7} "
                  f"{res['decode_tps']:>9.2f} {res['prefill_ms']:>11.1f} "
                  f"{res['hdr_prefix_hit']:>10} {res['hdr_miss_reason']:<18} "
                  f"{res['hdr_spec_acc']:>7} {'OK' if res['ok'] else 'EMPTY'}")
        elif suite == "needle":
            sizes = [int(x.strip()) for x in args.needle_sizes.split(",") if x.strip()]
            for sz in sizes:
                passkey = f"NEFON-{sz}-7391"
                prompt = make_needle_prompt(sz, passkey)
                res = post_chat(
                    args.url, args.model,
                    [{"role": "user", "content": prompt}],
                    256, 0.0, args.api_key, args.timeout,
                    extra_body={"think_budget": 128},
                )
                matched = passkey in res["content"]
                label = f"needle-{sz//1024}k"
                res["suite"] = label
                res["ok"] = matched
                results.append(res)
                print(f"{label:<14} {res['prompt_tokens']:>7} {res['completion_tokens']:>7} "
                      f"{res['decode_tps']:>9.2f} {res['prefill_ms']:>11.1f} "
                      f"{res['hdr_prefix_hit']:>10} {res['hdr_miss_reason']:<18} "
                      f"{res['hdr_spec_acc']:>7} {'PASS' if matched else 'FAIL'}")
        else:
            print(f"Unknown suite '{suite}' (expected struct,conv,prose,needle)", file=sys.stderr)
            return 2

    if args.baseline:
        with open(args.baseline, "r", encoding="utf-8") as bf:
            base_rows = {r["suite"]: r for r in json.load(bf) if "suite" in r}
        print("\nComparison vs baseline:")
        print(f"{'Suite':<14} {'DecDelta':>10} {'PrefillDelta':>13} {'SpecDelta':>10} {'Status'}")
        print("-" * 60)
        for r in results:
            b = base_rows.get(r["suite"])
            if not b:
                continue
            dec_d = ((r["decode_tps"] - b.get("decode_tps", 0.0)) / b["decode_tps"] * 100.0) if b.get("decode_tps", 0.0) > 0 else 0.0
            pre_d = ((r["prefill_ms"] - b.get("prefill_ms", 0.0)) / b["prefill_ms"] * 100.0) if b.get("prefill_ms", 0.0) > 0 else 0.0
            acc_d = r.get("avg_accepted", 0.0) - b.get("avg_accepted", 0.0)
            reg = (b.get("ok") and not r.get("ok"))
            print(f"{r['suite']:<14} {dec_d:>+9.1f}% {pre_d:>+12.1f}% {acc_d:>+10.2f} {'REGRESSED' if reg else 'OK'}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {args.json_out}")

    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
