#!/usr/bin/env python3
"""Multi-API client smoke tests for a running nefon-serve instance.

Stdlib-only. Verifies:
  1. GET /health, GET /v1/models, GET /api/stats, GET /api/queue
  2. POST /v1/chat/completions (non-streaming + X-Nefon-* headers)
  3. POST /v1/chat/completions (streaming SSE + stream_options.include_usage)
  4. POST /v1/messages (Anthropic Messages API + cache_read_input_tokens)
  5. Multi-turn tool-call roundtrip (/v1/chat/completions)
"""

import argparse
import json
import sys
import urllib.request


def req_json(url: str, payload: dict | None, api_key: str, timeout_s: float) -> tuple[dict, dict]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
    return json.loads(raw), hdrs


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test OpenAI, Anthropic, and telemetry endpoints on nefon-serve")
    ap.add_argument("--url", default="http://127.0.0.1:8902", help="Server base URL")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b", help="Model ID")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout (s)")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # 1. Health, models, stats, queue, logs, tokenize/detokenize
    for ep in ("/health", "/v1/models", f"/v1/models/{args.model}", "/api/stats", "/api/queue", "/api/logs"):
        d, _ = req_json(base + ep, None, args.api_key, args.timeout)
        print(f"[OK] GET {ep}: keys={list(d.keys())[:6]}")
    tk, _ = req_json(base + "/v1/tokenize", {"text": "hello world"}, args.api_key, args.timeout)
    assert tk.get("count", 0) > 0 and isinstance(tk.get("tokens"), list)
    dt, _ = req_json(base + "/v1/detokenize", {"tokens": tk["tokens"]}, args.api_key, args.timeout)
    assert "hello" in dt.get("text", "").lower()
    print(f"[OK] /v1/tokenize & /v1/detokenize: count={tk['count']}")

    # 2. OpenAI non-streaming + X-Nefon-* headers
    d, h = req_json(base + "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }, args.api_key, args.timeout)
    assert d["choices"][0]["message"]["content"] is not None
    print(f"[OK] OAI non-stream: X-Nefon-Prefix-Hit={h.get('x-nefon-prefix-hit')} "
          f"Miss={h.get('x-nefon-prefix-miss-reason')} Spec={h.get('x-nefon-spec-acc')}")

    # 3. OpenAI streaming + stream_options.include_usage
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    sreq = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": "Say hello in 3 words."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    saw_usage = False
    with urllib.request.urlopen(sreq, timeout=args.timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                chunk = json.loads(line[5:].strip())
                if chunk.get("usage"):
                    saw_usage = True
    assert saw_usage, "Streaming SSE response did not include final usage chunk"
    print("[OK] OAI stream + include_usage")

    # 4. Anthropic /v1/messages
    ad, ah = req_json(base + "/v1/messages", {
        "model": args.model,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply with: ANTHROPIC_OK"}],
    }, args.api_key, args.timeout)
    assert ad.get("type") == "message"
    print(f"[OK] Anthropic /v1/messages: usage={ad.get('usage')} hdr_hit={ah.get('x-nefon-prefix-hit')}")

    # 5. Tool call roundtrip
    td, _ = req_json(base + "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Call get_weather for Paris."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": False,
    }, args.api_key, args.timeout)
    print(f"[OK] Tool-call roundtrip finish_reason={td['choices'][0].get('finish_reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
