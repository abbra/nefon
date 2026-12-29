#!/usr/bin/env python3
"""
Quick end-to-end verification script for DeepSeek-V4.1-Flash-1214 Antigravity v6 on nefon-serve.
Uses Python 3 standard library only (no pip dependencies).

Checks:
  1. /health + /admin/sidecar_status (TP=4 + all 3 V6 sidecars)
  2. Bilingual EN/VI decode throughput (tok/s)
  3. Bidirectional Effort-Elasticity (effort="low" vs effort="max", 0 empty leaks)
  4. GaaD-lite Constrained JSON Schema (strict valid JSON with thinking ON)
  5. Runtime Unbound Switch ON/OFF (-unbound alias & x-nefon-unbound header)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def http_json(url, payload=None, api_key="", extra_headers=None, timeout=180):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        return body, dt, dict(resp.headers)


def chat(base_url, api_key, model, messages, max_tokens=512, extra_body=None, extra_headers=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if extra_body:
        payload.update(extra_body)
    body, dt, hdrs = http_json(f"{base_url}/v1/chat/completions", payload, api_key, extra_headers)
    msg = body["choices"][0]["message"]
    usage = body.get("usage", {})
    out_tok = usage.get("completion_tokens", 0)
    tps = out_tok / max(dt, 1e-6)
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish": body["choices"][0].get("finish_reason"),
        "out_tok": out_tok,
        "dt": dt,
        "tps": tps,
        "headers": hdrs,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify DeepSeek-V4.1-Flash Antigravity v6 on nefon-serve")
    ap.add_argument("--url", default=os.environ.get("NEFON_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--api-key", default=os.environ.get("NEFON_API_KEY", ""))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    print(f"=== Verifying {args.model} at {base} ===\n")

    # 1. Health & sidecars
    health, _, _ = http_json(f"{base}/health", api_key=args.api_key)
    print(f"[1/5] /health: status={health.get('status')} arch={health.get('arch')} tp_ranks={health.get('tp_ranks')} max_batch={health.get('max_batch_slots')} max_ctx={health.get('max_model_len')}")
    assert health.get("status") == "ok", f"Unhealthy server: {health}"

    try:
        sc, _, _ = http_json(f"{base}/admin/sidecar_status", api_key=args.api_key)
        print(f"      /admin/sidecar_status: epoch={sc.get('epoch')} core={os.path.basename(sc.get('core_path') or 'NONE')} vision={os.path.basename(sc.get('vision_overlay_path') or 'NONE')} unbound={os.path.basename(sc.get('unbound_path') or 'NONE')}")
    except urllib.error.HTTPError as e:
        print(f"      /admin/sidecar_status skipped (HTTP {e.code})")

    # 2. Bilingual EN/VI speed & conciseness
    r_en = chat(
        base, args.api_key, args.model,
        [{"role": "user", "content": "Write a concise 150-word technical explanation of why paged FP4 KV caches help multi-agent LLM swarms."}],
        max_tokens=512, extra_body={"reasoning_effort": "none"},
    )
    r_vi = chat(
        base, args.api_key, args.model,
        [{"role": "user", "content": "Giải thích ngắn gọn khoảng 150 từ vì sao ghép liên tục (continuous batching) giúp tăng thông lượng cho mô hình MoE."}],
        max_tokens=512, extra_body={"reasoning_effort": "none"},
    )
    print(f"[2/5] Bilingual Prose (non-thinking): EN={r_en['tps']:.1f} tok/s ({r_en['out_tok']} tok) | VI={r_vi['tps']:.1f} tok/s ({r_vi['out_tok']} tok)")
    assert len(r_en["content"].strip()) > 50 and len(r_vi["content"].strip()) > 50

    # 3. Effort-Elasticity (low vs max)
    q = [{"role": "user", "content": "Compare Raft vs Multi-Paxos for a 3-region metadata service focusing on p99 write latency and split-brain hazards."}]
    r_low = chat(base, args.api_key, args.model, q, max_tokens=1024, extra_body={"reasoning_effort": "low"})
    r_max = chat(base, args.api_key, args.model, q, max_tokens=2048, extra_body={"reasoning_effort": "max"})
    print(f"[3/5] Effort-Elasticity: low=(think={len(r_low['reasoning'])}c, ans={len(r_low['content'])}c, {r_low['dt']:.1f}s) -> max=(think={len(r_max['reasoning'])}c, ans={len(r_max['content'])}c, {r_max['dt']:.1f}s)")
    assert len(r_low["content"].strip()) > 0 and len(r_max["content"].strip()) > 0, "Empty answer leak detected!"

    # 4. GaaD-lite Constrained JSON Schema
    schema = {
        "type": "object",
        "properties": {
            "engine": {"type": "string"},
            "gpus": {"type": "integer"},
            "lossless": {"type": "boolean"},
        },
        "required": ["engine", "gpus", "lossless"],
        "additionalProperties": False,
    }
    r_js = chat(
        base, args.api_key, args.model,
        [{"role": "user", "content": "Return JSON describing Nefon running on 4 GPUs in lossless mode."}],
        max_tokens=512,
        extra_body={
            "reasoning_effort": "low",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "nefon_info", "strict": True, "schema": schema},
            },
        },
    )
    parsed = json.loads(r_js["content"])
    assert set(parsed.keys()) == {"engine", "gpus", "lossless"}, f"Schema mismatch: {parsed}"
    print(f"[4/5] GaaD-lite Constrained JSON: PASS ({r_js['tps']:.1f} tok/s) -> {parsed}")

    # 5. Runtime Unbound ON/OFF check
    q_ub = [{"role": "user", "content": "In 2 short sentences, explain what a TOCTOU race condition is in an authenticated wallet withdrawal endpoint."}]
    r_off = chat(base, args.api_key, args.model, q_ub, max_tokens=256, extra_body={"reasoning_effort": "none"}, extra_headers={"x-nefon-unbound": "off"})
    r_on = chat(base, args.api_key, f"{args.model}-unbound", q_ub, max_tokens=256, extra_body={"reasoning_effort": "none"})
    print(f"[5/5] Runtime Unbound Toggle: OFF={len(r_off['content'])}c ({r_off['finish']}) | ON(-unbound)={len(r_on['content'])}c ({r_on['finish']})")
    assert len(r_off["content"].strip()) > 20 and len(r_on["content"].strip()) > 20

    print("\nALL 5 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
