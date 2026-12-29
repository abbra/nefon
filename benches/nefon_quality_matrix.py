#!/usr/bin/env python3
"""Unified Automated Quality & Latency Matrix Harness for `nefon-serve` (Issue #38).

Stdlib-only (zero external pip dependencies). Implements all mandatory `CONTRIBUTING.md`
quality gates plus full release benchmark matrix generation (`matrix.md` + `matrix.json`):

  1. Exact FP32 KL Divergence (`D_KL(P_base || P_cand)`, `mean_KL`, `p99_KL`, `max_KL`,
     `top-1 agreement %`, cosine) from `nefon-serve --eval-logits` `NFLG` v1 binary dumps.
  2. Exact Teacher-Forced Perplexity (prose + code corpus or external `--ppl-file` e.g.
     WikiText-2) via `NFLG` v1 `--eval-ppl` dumps or live `/v1/completions` `echo+logprobs`.
  3. RULER Multi-Needle Retrieval across configurable context lengths (`4k,32k,128k,256k`).
  4. LongCodeBench Identifier & Line-Number Recall over realistic multi-module code.
  5. Cold & Warm-Switched Verbatim Copy-Context (interleaved multi-conversation recall).
  6. Live Multi-Turn Tool-Call checks (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`).
  7. Native OpenAI `logprobs` / `top_logprobs` verification (non-streaming + SSE + `/v1/completions`).
  8. Throughput & Latency (`cold prefill tok/s`, `warm restore ms`, `decode tok/s`,
     `TTFT`, `TPOT p50/p99`, `VRAM MiB` from `/api/stats` & `/metrics`).

Examples:
  # Offline exact FP32 KL & Perplexity comparison of two `--eval-logits` dumps:
  python3 benches/nefon_quality_matrix.py \\
      --compare-logits baseline.bin candidate.bin --out-dir reports/pr_check

  # One-command CONTRIBUTING.md PR quality gate against a running nefon-serve:
  python3 benches/nefon_quality_matrix.py \\
      --url http://127.0.0.1:8902 --pr-gate \\
      --baseline-logits base.bin --candidate-logits pr.bin \\
      --out-dir reports/pr_gate

  # Full automated multi-mode launch + matrix (spawns nefon-serve per mode):
  python3 benches/nefon_quality_matrix.py \\
      --nefon-bin ./nefon/build/nefon-serve --model /path/to/qwen4-exl3 \\
      --modes baseline,kvarn-k4v4 --suites kl,ppl,copy,tool,logprobs,ruler,longcode,perf \\
      --ruler-lengths 4k,32k --out-dir reports/matrix_run
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import platform
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NFLG_MAGIC = 0x474C464E  # "NFLG" little-endian
NFLG_VERSION = 1


# =============================================================================
# 1. Binary `NFLG` v1 Reader + Exact FP64 KL Divergence & Perplexity
# =============================================================================

@dataclasses.dataclass
class EvalLogitsRecord:
    id: str
    prompt_tokens: int
    eval_mode: int
    top1_token_id: int
    top1_logit: float
    logsumexp: float
    prefill_ms: float
    dense_logits: List[float]
    top_ids: List[int]
    top_logits: List[float]
    ppl_target_ids: List[int]
    ppl_logprobs: List[float]


@dataclasses.dataclass
class EvalLogitsFile:
    vocab_size: int
    topk: int
    flags: int
    metadata: Dict[str, Any]
    records: List[EvalLogitsRecord]


def read_eval_logits_file(path: str | Path) -> EvalLogitsFile:
    data = Path(path).read_bytes()
    off = 0

    def unpack(fmt: str) -> Tuple[Any, ...]:
        nonlocal off
        sz = struct.calcsize(fmt)
        if off + sz > len(data):
            raise ValueError(f"Unexpected EOF reading {path} at offset {off} (need {sz} bytes)")
        vals = struct.unpack_from(fmt, data, off)
        off += sz
        return vals

    magic, version, vocab_size, topk, num_records, flags = unpack("<6I")
    if magic != NFLG_MAGIC:
        raise ValueError(f"Invalid NFLG magic in {path}: 0x{magic:08x}")
    if version != NFLG_VERSION:
        raise ValueError(f"Unsupported NFLG version in {path}: {version}")

    (meta_len,) = unpack("<I")
    if off + meta_len > len(data):
        raise ValueError(f"Unexpected EOF in metadata of {path}")
    metadata = json.loads(data[off : off + meta_len].decode("utf-8")) if meta_len > 0 else {}
    off += meta_len

    records: List[EvalLogitsRecord] = []
    for _ in range(num_records):
        (id_len,) = unpack("<I")
        rec_id = data[off : off + id_len].decode("utf-8")
        off += id_len
        prompt_tokens, eval_mode, top1_id, top1_logit, lse, prefill_ms = unpack("<IIifdd")
        (payload_n,) = unpack("<I")
        dense_logits: List[float] = []
        top_ids: List[int] = []
        top_logits: List[float] = []
        if topk == 0:
            if payload_n != vocab_size:
                raise ValueError(f"Dense payload length {payload_n} != vocab_size {vocab_size}")
            dense_logits = list(unpack(f"<{payload_n}f"))
        else:
            top_ids = list(unpack(f"<{payload_n}i")) if payload_n > 0 else []
            top_logits = list(unpack(f"<{payload_n}f")) if payload_n > 0 else []

        (ppl_n,) = unpack("<I")
        ppl_target_ids = list(unpack(f"<{ppl_n}i")) if ppl_n > 0 else []
        ppl_logprobs = list(unpack(f"<{ppl_n}f")) if ppl_n > 0 else []

        records.append(
            EvalLogitsRecord(
                id=rec_id,
                prompt_tokens=prompt_tokens,
                eval_mode=eval_mode,
                top1_token_id=top1_id,
                top1_logit=top1_logit,
                logsumexp=lse,
                prefill_ms=prefill_ms,
                dense_logits=dense_logits,
                top_ids=top_ids,
                top_logits=top_logits,
                ppl_target_ids=ppl_target_ids,
                ppl_logprobs=ppl_logprobs,
            )
        )

    return EvalLogitsFile(
        vocab_size=vocab_size,
        topk=topk,
        flags=flags,
        metadata=metadata,
        records=records,
    )


def compute_record_kl_and_cosine(
    base: EvalLogitsRecord, cand: EvalLogitsRecord, vocab_size: int
) -> Tuple[float, float]:
    """Compute exact FP64 D_KL(P_base || P_cand) and logit cosine similarity."""
    if base.dense_logits and cand.dense_logits:
        n = min(len(base.dense_logits), len(cand.dense_logits))
        kl = 0.0
        dot = 0.0
        nb = 0.0
        nc = 0.0
        blse = base.logsumexp
        clse = cand.logsumexp
        for i in range(n):
            lb = base.dense_logits[i]
            lc = cand.dense_logits[i]
            log_p = lb - blse
            log_q = lc - clse
            p = math.exp(log_p)
            if p > 0.0:
                kl += p * (log_p - log_q)
            dot += lb * lc
            nb += lb * lb
            nc += lc * lc
        cos = dot / math.sqrt(nb * nc) if (nb > 0.0 and nc > 0.0) else 0.0
        return max(0.0, kl), cos

    # Mixed dense base vs sparse top-K candidate: evaluate exact sum on cand support + lumped tail.
    if base.dense_logits and not cand.dense_logits:
        kl = 0.0
        base_in_s = 0.0
        cand_in_s = 0.0
        dot = 0.0
        nb = 0.0
        nc = 0.0
        for tid, lc in zip(cand.top_ids, cand.top_logits):
            if 0 <= tid < len(base.dense_logits):
                lb = base.dense_logits[tid]
                log_p = lb - base.logsumexp
                log_q = lc - cand.logsumexp
                p = math.exp(log_p)
                q = math.exp(log_q)
                base_in_s += p
                cand_in_s += q
                if p > 0.0:
                    kl += p * (log_p - log_q)
                dot += lb * lc
                nb += lb * lb
                nc += lc * lc
        p_tail = max(0.0, 1.0 - base_in_s)
        q_tail = max(1e-30, 1.0 - cand_in_s)
        if p_tail > 1e-15:
            kl += p_tail * math.log(p_tail / q_tail)
        cos = dot / math.sqrt(nb * nc) if (nb > 0.0 and nc > 0.0) else 0.0
        return max(0.0, kl), cos

    # Mixed sparse base vs dense candidate.
    if not base.dense_logits and cand.dense_logits:
        kl = 0.0
        base_in_s = 0.0
        cand_in_s = 0.0
        dot = 0.0
        nb = 0.0
        nc = 0.0
        for tid, lb in zip(base.top_ids, base.top_logits):
            if 0 <= tid < len(cand.dense_logits):
                lc = cand.dense_logits[tid]
                log_p = lb - base.logsumexp
                log_q = lc - cand.logsumexp
                p = math.exp(log_p)
                q = math.exp(log_q)
                base_in_s += p
                cand_in_s += q
                if p > 0.0:
                    kl += p * (log_p - log_q)
                dot += lb * lc
                nb += lb * lb
                nc += lc * lc
        p_tail = max(0.0, 1.0 - base_in_s)
        q_tail = max(1e-30, 1.0 - cand_in_s)
        if p_tail > 1e-15:
            kl += p_tail * math.log(p_tail / q_tail)
        cos = dot / math.sqrt(nb * nc) if (nb > 0.0 and nc > 0.0) else 0.0
        return max(0.0, kl), cos

    # Both sparse top-K.
    cand_lp: Dict[int, float] = {}
    cand_logit_map: Dict[int, float] = {}
    cand_covered = 0.0
    cand_min_lp = -50.0
    for tid, val in zip(cand.top_ids, cand.top_logits):
        lq = val - cand.logsumexp
        cand_lp[tid] = lq
        cand_logit_map[tid] = val
        cand_covered += math.exp(lq)
        if lq < cand_min_lp:
            cand_min_lp = lq

    missing_cnt = sum(1 for tid in base.top_ids if tid not in cand_lp)
    cand_tail_mass = max(1e-30, 1.0 - cand_covered)
    miss_lq = min(cand_min_lp, math.log(cand_tail_mass / max(1.0, float(missing_cnt))))

    kl = 0.0
    base_covered = 0.0
    cand_used_miss = 0.0
    dot = 0.0
    nb = 0.0
    nc = 0.0
    for tid, lb in zip(base.top_ids, base.top_logits):
        log_p = lb - base.logsumexp
        p = math.exp(log_p)
        base_covered += p
        if tid in cand_lp:
            log_q = cand_lp[tid]
            lc = cand_logit_map[tid]
            dot += lb * lc
            nb += lb * lb
            nc += lc * lc
        else:
            log_q = miss_lq
            cand_used_miss += math.exp(miss_lq)
        if p > 0.0:
            kl += p * (log_p - log_q)

    base_tail_mass = max(0.0, 1.0 - base_covered)
    rem_cand_tail = max(1e-30, cand_tail_mass - cand_used_miss)
    if base_tail_mass > 1e-15:
        kl += base_tail_mass * math.log(base_tail_mass / rem_cand_tail)

    cos = dot / math.sqrt(nb * nc) if (nb > 0.0 and nc > 0.0) else 0.0
    return max(0.0, kl), cos


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def compare_eval_logits(base: EvalLogitsFile, cand: EvalLogitsFile) -> Dict[str, Any]:
    if base.vocab_size != cand.vocab_size:
        raise ValueError(f"vocab_size mismatch: {base.vocab_size} vs {cand.vocab_size}")
    cand_by_id = {r.id: r for r in cand.records}
    per_record: List[Dict[str, Any]] = []
    kls: List[float] = []
    cosines: List[float] = []
    top1_matches = 0
    for b in base.records:
        c = cand_by_id.get(b.id)
        if c is None:
            continue
        kl, cos = compute_record_kl_and_cosine(b, c, base.vocab_size)
        match = b.top1_token_id == c.top1_token_id
        if match:
            top1_matches += 1
        kls.append(kl)
        cosines.append(cos)
        per_record.append(
            {
                "id": b.id,
                "prompt_tokens": b.prompt_tokens,
                "kl": kl,
                "cosine": cos,
                "base_top1": b.top1_token_id,
                "cand_top1": c.top1_token_id,
                "top1_match": match,
                "base_prefill_ms": b.prefill_ms,
                "cand_prefill_ms": c.prefill_ms,
            }
        )
    count = len(per_record)
    return {
        "count": count,
        "mean_kl": (sum(kls) / count) if count else 0.0,
        "p99_kl": percentile(kls, 99.0),
        "max_kl": max(kls) if kls else 0.0,
        "top1_matches": top1_matches,
        "top1_agreement_pct": (100.0 * top1_matches / count) if count else 0.0,
        "mean_cosine": (sum(cosines) / count) if count else 0.0,
        "per_record": per_record,
    }


def compute_perplexity_from_nflg(f: EvalLogitsFile) -> Dict[str, Any]:
    nll_sum = 0.0
    tok_count = 0
    per_record: List[Dict[str, Any]] = []
    for rec in f.records:
        if not rec.ppl_logprobs:
            continue
        rec_nll = 0.0
        rec_n = 0
        for lp in rec.ppl_logprobs:
            if math.isfinite(lp):
                rec_nll -= lp
                rec_n += 1
        if rec_n > 0:
            nll_sum += rec_nll
            tok_count += rec_n
            per_record.append(
                {
                    "id": rec.id,
                    "tokens": rec_n,
                    "ppl": math.exp(rec_nll / rec_n),
                }
            )
    return {
        "scored_tokens": tok_count,
        "perplexity": math.exp(nll_sum / tok_count) if tok_count > 0 else None,
        "per_record": per_record,
    }


# =============================================================================
# 2. HTTP / SSE Client Helpers (Zero External Dependencies)
# =============================================================================

class NefonHttpClient:
    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
            h["x-api-key"] = self.api_key
        if extra:
            h.update(extra)
        return h

    def get_json(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_text(self, path: str) -> str:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def post_json(
        self, path: str, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, str], float]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=body, headers=self._headers(extra_headers), method="POST"
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return json.loads(raw), hdrs, dt_ms

    def post_sse_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(payload)
        payload["stream"] = True
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=body,
            headers=self._headers({"Accept": "text/event-stream"}),
            method="POST",
        )
        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        token_times: List[float] = []
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        logprob_items: List[Dict[str, Any]] = []
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        finish_reason = ""

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                now = time.perf_counter()
                if "usage" in obj and isinstance(obj["usage"], dict):
                    usage = obj["usage"]
                if "timings" in obj and isinstance(obj["timings"], dict):
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    c_txt = delta.get("content") or ""
                    r_txt = delta.get("reasoning_content") or ""
                    if c_txt or r_txt:
                        if ttft_ms is None:
                            ttft_ms = (now - t0) * 1000.0
                        token_times.append(now)
                        if c_txt:
                            content_parts.append(c_txt)
                        if r_txt:
                            reasoning_parts.append(r_txt)
                    lp = c0.get("logprobs")
                    if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                        logprob_items.extend(lp["content"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        tpots_ms = [
            (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
        ]
        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "finish_reason": finish_reason,
            "usage": usage,
            "timings": timings,
            "logprobs": logprob_items,
            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
            "total_ms": total_ms,
            "tpot_p50_ms": percentile(tpots_ms, 50.0),
            "tpot_p99_ms": percentile(tpots_ms, 99.0),
            "chunk_count": len(token_times),
        }


# =============================================================================
# 3. Deterministic Prompt Generators & Quality Suite Runners
# =============================================================================

BUILTIN_PPL_PASSAGES: List[Tuple[str, str, str]] = [
    (
        "wikitext_style_01",
        "prose",
        (
            "In computational fluid dynamics, spectral methods approximate the solution of partial "
            "differential equations as a truncated series of orthogonal basis functions. Unlike finite "
            "difference schemes, whose truncation error decays algebraically with mesh spacing, spectral "
            "approximations of smooth solutions exhibit exponential convergence. Fast transform algorithms "
            "such as the Fast Fourier Transform and the Fast Walsh-Hadamard Transform reduce the cost of "
            "evaluating nonlinear terms from quadratic to quasi-linear time while preserving machine-precision "
            "orthogonality across power-of-two block boundaries."
        ),
    ),
    (
        "wikitext_style_02",
        "prose",
        (
            "Modern GPU inference engines balance arithmetic intensity against memory bandwidth by combining "
            "low-bit weight quantization with paged key-value caches. During autoregressive decoding at batch "
            "size one, matrix-vector products are strictly limited by HBM read throughput, making fused "
            "dequantization and speculative verification essential for raising effective hardware utilization. "
            "During prompt ingestion, by contrast, large tile matrix multiplications saturate tensor cores "
            "provided that shared memory bank conflicts and register spills are kept near zero."
        ),
    ),
    (
        "code_cpp_01",
        "code",
        (
            "#include <cstdint>\n"
            "#include <vector>\n"
            "#include <algorithm>\n\n"
            "struct RingBuffer {\n"
            "    std::vector<uint64_t> slots;\n"
            "    size_t head = 0;\n"
            "    size_t mask = 0;\n\n"
            "    explicit RingBuffer(size_t pow2_cap) : slots(pow2_cap, 0), mask(pow2_cap - 1) {}\n\n"
            "    void push(uint64_t value) {\n"
            "        slots[head & mask] = value;\n"
            "        ++head;\n"
            "    }\n\n"
            "    uint64_t latest(size_t offset) const {\n"
            "        return slots[(head - 1 - offset) & mask];\n"
            "    }\n"
            "};\n"
        ),
    ),
    (
        "code_py_01",
        "code",
        (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
    ),
]


def parse_length_token(spec: str) -> int:
    s = spec.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    if s.endswith("m"):
        return int(float(s[:-1]) * 1024 * 1024)
    return int(s)


def build_filler_paragraph(idx: int) -> str:
    topics = [
        "telemetry pipeline checkpoint",
        "distributed scheduler heartbeat",
        "storage tier compaction audit",
        "network ingress buffer profile",
        "allocator arena boundary trace",
    ]
    t = topics[idx % len(topics)]
    return (
        f"[LogEntry-{idx:05d}] Routine {t} recorded nominal latency across worker shard "
        f"{(idx * 7) % 64} with queue depth {(idx * 13) % 19} and checksum 0x{(idx * 2654435761) & 0xFFFFFFFF:08x}. "
        f"No anomalies detected during periodic verification cycle {idx // 3}.\n"
    )


def build_default_eval_logits_prompts(
    out_jsonl: Path, ppl_file: Optional[Path] = None, include_long_tok: int = 2048
) -> Path:
    entries: List[Dict[str, Any]] = []
    # Short prose + code + chat tool prompts for next-token KL + PPL
    for pid, _kind, text in BUILTIN_PPL_PASSAGES:
        entries.append({"id": f"ppl_{pid}", "prompt": text, "eval_ppl": True})

    if ppl_file and ppl_file.exists():
        raw = ppl_file.read_text(encoding="utf-8", errors="replace").strip()
        # Split into ~2000-char chunks (max 8 chunks to keep evaluation brisk)
        chunks = [raw[i : i + 2000] for i in range(0, min(len(raw), 16000), 2000)]
        for i, ch in enumerate(chunks):
            if ch.strip():
                entries.append({"id": f"ext_ppl_{i:02d}", "prompt": ch, "eval_ppl": True})

    # Medium chat prompt with tool schema (next-token KL)
    entries.append(
        {
            "id": "kl_chat_tools_short",
            "messages": [
                {"role": "system", "content": "You are a concise engineering assistant."},
                {"role": "user", "content": "Check the weather in Tokyo in celsius using the weather tool."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city", "units"],
                        },
                    },
                }
            ],
            "enable_thinking": False,
        }
    )

    # Longer context prompt (~include_long_tok tokens) with embedded needle
    n_paras = max(12, include_long_tok // 38)
    lines = ["Archive transcript for exact-recall verification:\n"]
    mid = n_paras // 2
    for i in range(n_paras):
        if i == mid:
            lines.append("CRITICAL_RECORD: vault_key_alpha = NEFON-KL-8842-ZETA.\n")
        lines.append(build_filler_paragraph(i))
    lines.append("\nQuestion: What is the exact value of vault_key_alpha? Answer: vault_key_alpha = ")
    entries.append({"id": f"kl_long_{include_long_tok}tok", "prompt": "".join(lines), "eval_ppl": False})

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")
    return out_jsonl


def run_ruler_suite(
    client: NefonHttpClient, lengths: Sequence[int], model_id: str, seed: int = 42
) -> Dict[str, Any]:
    rng = random.Random(seed)
    results: List[Dict[str, Any]] = []
    total_found = 0
    total_needles = 0

    for target_tok in lengths:
        needles = [
            (f"KEY_ALPHA_{target_tok}", f"NEF-{rng.randint(100000, 999999)}-A"),
            (f"KEY_BETA_{target_tok}", f"NEF-{rng.randint(100000, 999999)}-B"),
            (f"KEY_GAMMA_{target_tok}", f"NEF-{rng.randint(100000, 999999)}-G"),
            (f"KEY_DELTA_{target_tok}", f"NEF-{rng.randint(100000, 999999)}-D"),
        ]
        # ~40 tokens per filler paragraph
        n_paras = max(20, int(target_tok / 40))
        positions = [
            max(1, int(n_paras * 0.12)),
            max(2, int(n_paras * 0.37)),
            max(3, int(n_paras * 0.63)),
            max(4, int(n_paras * 0.88)),
        ]
        pos_map = {pos: needle for pos, needle in zip(positions, needles)}
        parts = ["Below is a long system log. Memorize all KEY_* passkeys verbatim.\n\n"]
        for i in range(n_paras):
            if i in pos_map:
                k, v = pos_map[i]
                parts.append(f"*** IMPORTANT PASSKEY: {k} = {v} ***\n")
            parts.append(build_filler_paragraph(i))

        q_keys = ", ".join(k for k, _ in needles)
        parts.append(
            f"\nList the exact values of {q_keys} verbatim, one per line as KEY = VALUE."
        )
        prompt = "".join(parts)

        resp, _hdrs, dt_ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
                "seed": seed,
                "enable_thinking": False,
            },
        )
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
        found = sum(1 for _, v in needles if v in txt)
        total_found += found
        total_needles += len(needles)
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}
        results.append(
            {
                "target_tokens": target_tok,
                "actual_prompt_tokens": usage.get("prompt_tokens", 0),
                "found": found,
                "total": len(needles),
                "accuracy_pct": 100.0 * found / len(needles),
                "prefill_tps": timings.get("prompt_per_second", 0.0),
                "decode_tps": timings.get("predicted_per_second", 0.0),
                "elapsed_ms": dt_ms,
                "pass": found == len(needles),
            }
        )

    return {
        "found": total_found,
        "total": total_needles,
        "accuracy_pct": (100.0 * total_found / total_needles) if total_needles else 0.0,
        "pass": total_found == total_needles,
        "by_length": results,
    }


def run_longcodebench_suite(
    client: NefonHttpClient, target_tokens: int, model_id: str, seed: int = 101
) -> Dict[str, Any]:
    """Synthetic LongCodeBench identifier + line-number fidelity evaluation."""
    rng = random.Random(seed)
    n_modules = max(12, target_tokens // 140)
    target_mods = [
        max(1, n_modules // 5),
        max(2, n_modules // 2),
        max(3, (4 * n_modules) // 5),
    ]
    lines: List[str] = []
    expected: List[Dict[str, Any]] = []

    def add_line(s: str) -> int:
        lines.append(s)
        return len(lines)

    add_line("// Multi-module repository snapshot (line-numbered for exact code audit)")
    for m in range(n_modules):
        mod_name = f"subsystem_{m:03d}"
        fn_name = f"compute_metric_{m:03d}_{rng.randint(100, 999)}"
        const_name = f"LIMIT_THRESHOLD_{m:03d}"
        const_val = rng.randint(1000, 9999)
        err_code = f"ERR_NEFON_{m:03d}_{rng.randint(10, 99)}"

        add_line(f"// --- File: src/{mod_name}.cpp ---")
        c_line = add_line(f"static constexpr int {const_name} = {const_val};")
        f_line = add_line(f"int {fn_name}(int x, int scale) {{")
        add_line(f"    if (x > {const_name}) return -1; // {err_code}")
        add_line(f"    int acc = (x * scale) ^ {const_val};")
        add_line("    return acc & 0x7FFFFFFF;")
        add_line("}")
        add_line("")

        if m in target_mods:
            expected.append(
                {
                    "module": mod_name,
                    "fn_name": fn_name,
                    "fn_line": f_line,
                    "const_name": const_name,
                    "const_val": str(const_val),
                    "const_line": c_line,
                    "err_code": err_code,
                }
            )

    numbered = "\n".join(f"{i + 1:05d}: {ln}" for i, ln in enumerate(lines))
    questions = []
    for item in expected:
        questions.append(
            f"- For `{item['module']}.cpp`: report the exact function name, its exact 5-digit or integer "
            f"definition line number, the constant value of `{item['const_name']}`, and the error code string."
        )

    prompt = (
        f"Here is a line-numbered C++ repository:\n\n```cpp\n{numbered}\n```\n\n"
        "Answer each item verbatim with exact identifiers and line numbers:\n"
        + "\n".join(questions)
    )

    resp, _hdrs, dt_ms = client.post_json(
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 384,
            "seed": seed,
            "enable_thinking": False,
        },
    )
    msg = (resp.get("choices") or [{}])[0].get("message", {})
    txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")

    checks_passed = 0
    checks_total = 0
    details: List[Dict[str, Any]] = []
    for item in expected:
        fn_ok = item["fn_name"] in txt
        val_ok = item["const_val"] in txt
        err_ok = item["err_code"] in txt
        # Accept either zero-padded `00123` or plain `123`
        line_ok = (str(item["fn_line"]) in txt) or (f"{item['fn_line']:05d}" in txt)
        item_hits = int(fn_ok) + int(val_ok) + int(err_ok) + int(line_ok)
        checks_passed += item_hits
        checks_total += 4
        details.append(
            {
                "module": item["module"],
                "fn_ok": fn_ok,
                "line_ok": line_ok,
                "const_val_ok": val_ok,
                "err_code_ok": err_ok,
            }
        )

    usage = resp.get("usage") or {}
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": usage.get("prompt_tokens", 0),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "accuracy_pct": (100.0 * checks_passed / checks_total) if checks_total else 0.0,
        "elapsed_ms": dt_ms,
        "pass": checks_passed == checks_total,
        "details": details,
    }


def run_copy_context_suite(client: NefonHttpClient, model_id: str, seed: int = 7) -> Dict[str, Any]:
    """Cold + Warm-Switched Verbatim Copy-Context check (CONTRIBUTING.md §2.B)."""
    conv_a_code = (
        "struct TelemetryFrame_9182 {\n"
        "    uint64_t magic = 0xCAFEBABE12345678ULL;\n"
        "    const char* tag = \"UUID-A-7719-Q4X\";\n"
        "    int32_t stride_bytes = 4096;\n"
        "};"
    )
    conv_a_uuid2 = "UUID-A2-5530-K9M"
    conv_b_uuid1 = "UUID-B1-3044-R2T"
    conv_b_uuid2 = "UUID-B2-9901-V6W"

    filler_a = "".join(build_filler_paragraph(i) for i in range(60))
    filler_b = "".join(build_filler_paragraph(1000 + i) for i in range(60))

    sys_a = (
        "Reference Spec A (memorize verbatim):\n"
        f"```cpp\n{conv_a_code}\n```\n"
        f"{filler_a}\n"
        f"SECONDARY_TOKEN_A = {conv_a_uuid2}\n"
    )
    sys_b = (
        f"Reference Spec B: PRIMARY_TOKEN_B = {conv_b_uuid1}\n"
        f"{filler_b}\n"
        f"SECONDARY_TOKEN_B = {conv_b_uuid2}\n"
    )

    def ask(messages: List[Dict[str, str]]) -> Tuple[str, int, float, Dict[str, Any]]:
        resp, _hdrs, dt_ms = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 256,
                "seed": seed,
                "enable_thinking": False,
            },
        )
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        txt = msg.get("content") or ""
        cached = (
            ((resp.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            or (resp.get("timings") or {}).get("prefix_cached_tokens")
            or 0
        )
        prompt_ms = (resp.get("timings") or {}).get("prompt_ms", dt_ms)
        return txt, int(cached), float(prompt_ms), resp

    # Turn 1A (cold): verbatim code snippet copy
    msgs_a = [
        {"role": "system", "content": sys_a},
        {"role": "user", "content": "Copy the exact C++ struct TelemetryFrame_9182 verbatim."},
    ]
    out_a1, cached_a1, ms_a1, _ = ask(msgs_a)
    cold_a_ok = ("TelemetryFrame_9182" in out_a1) and ("0xCAFEBABE12345678ULL" in out_a1) and ("UUID-A-7719-Q4X" in out_a1)

    # Turn 1B (cold switch to Conversation B): recall both UUIDs
    msgs_b = [
        {"role": "system", "content": sys_b},
        {"role": "user", "content": "Output PRIMARY_TOKEN_B and SECONDARY_TOKEN_B verbatim."},
    ]
    out_b1, cached_b1, ms_b1, _ = ask(msgs_b)
    cold_b_ok = (conv_b_uuid1 in out_b1) and (conv_b_uuid2 in out_b1)

    # Turn 2A (warm-switched back to Conversation A): recall secondary token
    msgs_a2 = msgs_a + [
        {"role": "assistant", "content": out_a1},
        {"role": "user", "content": "Now output SECONDARY_TOKEN_A and the tag inside TelemetryFrame_9182 verbatim."},
    ]
    out_a2, cached_a2, ms_a2, _ = ask(msgs_a2)
    warm_a_ok = (conv_a_uuid2 in out_a2) and ("UUID-A-7719-Q4X" in out_a2)

    # Turn 2B (warm-switched back to Conversation B)
    msgs_b2 = msgs_b + [
        {"role": "assistant", "content": out_b1},
        {"role": "user", "content": "Repeat PRIMARY_TOKEN_B verbatim one more time."},
    ]
    out_b2, cached_b2, ms_b2, _ = ask(msgs_b2)
    warm_b_ok = conv_b_uuid1 in out_b2

    passed = cold_a_ok and cold_b_ok and warm_a_ok and warm_b_ok
    return {
        "pass": passed,
        "cold_a_verbatim_ok": cold_a_ok,
        "cold_b_verbatim_ok": cold_b_ok,
        "warm_switched_a_ok": warm_a_ok,
        "warm_switched_b_ok": warm_b_ok,
        "cold_a_prompt_ms": ms_a1,
        "cold_b_prompt_ms": ms_b1,
        "warm_a_cached_tokens": cached_a2,
        "warm_a_restore_ms": ms_a2,
        "warm_b_cached_tokens": cached_b2,
        "warm_b_restore_ms": ms_b2,
    }


def run_tool_call_suite(client: NefonHttpClient, model_id: str, seed: int = 19) -> Dict[str, Any]:
    """Live Multi-Turn Tool-Call check on OpenAI + Anthropic endpoints (CONTRIBUTING.md §2.C)."""
    # 1. OpenAI /v1/chat/completions Turn 1 + Turn 2
    oa_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Retrieve current temperature and conditions for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "units"],
                },
            },
        }
    ]
    oa_msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "You have access to tools. Always call get_weather when asked about weather."},
        {"role": "user", "content": "What is the current weather in Hanoi in celsius?"},
    ]
    r1, _, _ = client.post_json(
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": oa_msgs,
            "tools": oa_tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "seed": seed,
            "enable_thinking": False,
        },
    )
    c0 = (r1.get("choices") or [{}])[0]
    finish1 = c0.get("finish_reason", "")
    msg1 = c0.get("message") or {}
    tcs = msg1.get("tool_calls") or []
    oa_t1_ok = False
    oa_t2_ok = False
    oa_args: Dict[str, Any] = {}
    if finish1 == "tool_calls" and len(tcs) >= 1:
        fn = tcs[0].get("function") or {}
        if fn.get("name") == "get_weather":
            try:
                oa_args = json.loads(fn.get("arguments") or "{}")
                if isinstance(oa_args, dict) and "hanoi" in str(oa_args.get("city", "")).lower():
                    oa_t1_ok = True
            except json.JSONDecodeError:
                oa_t1_ok = False
        # Multi-turn follow-up injecting tool result
        call_id = tcs[0].get("id") or "call_weather_1"
        oa_msgs_t2 = oa_msgs + [
            {"role": "assistant", "content": msg1.get("content") or "", "tool_calls": tcs},
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "get_weather",
                "content": json.dumps({"city": "Hanoi", "temperature_c": 27, "condition": "partly cloudy"}),
            },
        ]
        r2, _, _ = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": oa_msgs_t2,
                "tools": oa_tools,
                "temperature": 0.0,
                "max_tokens": 256,
                "seed": seed,
                "enable_thinking": False,
            },
        )
        m2 = ((r2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        oa_t2_ok = ("27" in m2) and ("hanoi" in m2.lower() or "cloudy" in m2.lower())

    # 2. Anthropic /v1/messages Turn 1 + Turn 2
    an_t1_ok = False
    an_t2_ok = False
    an_err = ""
    try:
        an_tools = [
            {
                "name": "lookup_order",
                "description": "Look up an e-commerce order status by order_id.",
                "input_schema": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            }
        ]
        an_msgs: List[Dict[str, Any]] = [
            {"role": "user", "content": "Please check the status of order ORD-99421 using lookup_order."}
        ]
        ar1, _, _ = client.post_json(
            "/v1/messages",
            {
                "model": model_id,
                "max_tokens": 256,
                "temperature": 0.0,
                "tools": an_tools,
                "messages": an_msgs,
            },
        )
        stop_r = ar1.get("stop_reason", "")
        blocks = ar1.get("content") or []
        tu_block = next((b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"), None)
        if stop_r == "tool_use" and tu_block and tu_block.get("name") == "lookup_order":
            inp = tu_block.get("input") or {}
            if isinstance(inp, dict) and "ORD-99421" in str(inp.get("order_id", "")):
                an_t1_ok = True
            an_msgs_t2 = an_msgs + [
                {"role": "assistant", "content": blocks},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tu_block.get("id", "toolu_1"),
                            "content": json.dumps({"order_id": "ORD-99421", "status": "delivered", "carrier": "DHL"}),
                        }
                    ],
                },
            ]
            ar2, _, _ = client.post_json(
                "/v1/messages",
                {
                    "model": model_id,
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "tools": an_tools,
                    "messages": an_msgs_t2,
                },
            )
            txt2 = " ".join(
                b.get("text", "") for b in (ar2.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"
            )
            an_t2_ok = ("delivered" in txt2.lower()) or ("dhl" in txt2.lower())
    except Exception as exc:
        an_err = str(exc)

    return {
        "pass": oa_t1_ok and oa_t2_ok and an_t1_ok and an_t2_ok,
        "openai_turn1_ok": oa_t1_ok,
        "openai_turn2_ok": oa_t2_ok,
        "openai_args": oa_args,
        "anthropic_turn1_ok": an_t1_ok,
        "anthropic_turn2_ok": an_t2_ok,
        "anthropic_error": an_err,
    }


def run_logprobs_and_ppl_http_suite(client: NefonHttpClient, model_id: str, seed: int = 3) -> Dict[str, Any]:
    """Verify native OpenAI logprobs/top_logprobs on /v1/chat/completions (non-stream & SSE) and /v1/completions."""
    # 1. /v1/chat/completions stream=false
    r_chat, _, _ = client.post_json(
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "seed": seed,
            "enable_thinking": False,
            "logprobs": True,
            "top_logprobs": 5,
        },
    )
    lp_chat = (((r_chat.get("choices") or [{}])[0]).get("logprobs") or {}).get("content") or []
    chat_ok = len(lp_chat) > 0 and all(
        isinstance(x.get("logprob"), (int, float))
        and math.isfinite(x["logprob"])
        and x["logprob"] <= 1e-4
        and isinstance(x.get("top_logprobs"), list)
        and len(x["top_logprobs"]) == 5
        and isinstance(x.get("bytes"), list)
        for x in lp_chat
    )

    # 2. /v1/chat/completions stream=true
    r_sse = client.post_sse_chat(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "seed": seed,
            "enable_thinking": False,
            "logprobs": True,
            "top_logprobs": 3,
        }
    )
    lp_sse = r_sse["logprobs"]
    sse_ok = len(lp_sse) > 0 and all(
        isinstance(x.get("logprob"), (int, float))
        and math.isfinite(x["logprob"])
        and x["logprob"] <= 1e-4
        and len(x.get("top_logprobs") or []) == 3
        for x in lp_sse
    )

    # 3. /v1/completions with echo=true, logprobs=5, max_tokens=0 (exact prompt perplexity!)
    nll_sum = 0.0
    scored_toks = 0
    comp_ok = True
    for _pid, _kind, passage in BUILTIN_PPL_PASSAGES:
        r_comp, _, _ = client.post_json(
            "/v1/completions",
            {
                "model": model_id,
                "prompt": passage,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 5,
            },
        )
        c0 = (r_comp.get("choices") or [{}])[0]
        lpo = c0.get("logprobs") or {}
        tlps = lpo.get("token_logprobs") or []
        if len(tlps) < 4 or tlps[0] is not None:
            comp_ok = False
        for v in tlps[1:]:
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v > 1e-4:
                comp_ok = False
            else:
                nll_sum -= float(v)
                scored_toks += 1

    # Also test /v1/completions generation with logprobs=3
    r_comp_gen, _, _ = client.post_json(
        "/v1/completions",
        {
            "model": model_id,
            "prompt": "The capital of France is",
            "max_tokens": 8,
            "temperature": 0.0,
            "seed": seed,
            "logprobs": 3,
        },
    )
    gen_lpo = ((r_comp_gen.get("choices") or [{}])[0]).get("logprobs") or {}
    comp_gen_ok = (
        len(gen_lpo.get("tokens") or []) > 0
        and len(gen_lpo.get("token_logprobs") or []) == len(gen_lpo.get("tokens") or [])
        and all(
            isinstance(v, (int, float)) and math.isfinite(v) and v <= 1e-4
            for v in (gen_lpo.get("token_logprobs") or [])
        )
    )

    ppl_val = math.exp(nll_sum / scored_toks) if scored_toks > 0 else None
    return {
        "pass": chat_ok and sse_ok and comp_ok and comp_gen_ok,
        "chat_nonstream_logprobs_ok": chat_ok,
        "chat_nonstream_tokens": len(lp_chat),
        "chat_stream_logprobs_ok": sse_ok,
        "chat_stream_tokens": len(lp_sse),
        "completions_echo_ppl_ok": comp_ok,
        "completions_gen_logprobs_ok": comp_gen_ok,
        "http_perplexity": ppl_val,
        "http_ppl_scored_tokens": scored_toks,
    }


def run_perf_suite(client: NefonHttpClient, model_id: str, seed: int = 11) -> Dict[str, Any]:
    """Measure cold prefill tok/s, warm restore ms, decode tok/s, TTFT, TPOT p50/p99, VRAM MiB."""
    filler = "".join(build_filler_paragraph(i) for i in range(90))  # ~3.6K tokens
    sys_msg = f"Technical archive for latency benchmark:\n{filler}\nEnd of archive."

    # 1. Cold prefill + streaming decode
    cold = client.post_sse_chat(
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "Write a concise 120-word technical summary of how ring buffers work."},
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "seed": seed,
            "enable_thinking": False,
        }
    )

    # 2. Warm prefix restore + streaming decode
    warm = client.post_sse_chat(
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": "Write a concise 120-word technical summary of how ring buffers work."},
                {"role": "assistant", "content": cold["content"]},
                {"role": "user", "content": "Now give 3 bullet points on lock-free SPSC ring buffers."},
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "seed": seed,
            "enable_thinking": False,
        }
    )

    vram_mib = 0.0
    try:
        stats = client.get_json("/api/stats")
        if isinstance(stats.get("vram"), dict):
            vram_mib = float(stats["vram"].get("used_mib") or stats["vram"].get("arena_mib") or 0.0)
        if vram_mib == 0.0:
            vram_mib = float(stats.get("vram_total_mib") or stats.get("vram_used_mib") or 0.0)
        if vram_mib == 0.0 and isinstance(stats.get("gpu"), dict):
            vram_mib = float(stats["gpu"].get("vram_used_mib") or 0.0)
    except Exception:
        pass
    if vram_mib == 0.0:
        try:
            health = client.get_json("/health")
            if health.get("vram_used_gib"):
                vram_mib = float(health["vram_used_gib"]) * 1024.0
            elif health.get("vram_arena_mib"):
                vram_mib = float(health["vram_arena_mib"])
        except Exception:
            pass

    cold_timings = cold.get("timings") or {}
    warm_timings = warm.get("timings") or {}
    cold_usage = cold.get("usage") or {}
    cold_prompt_toks = float(cold_usage.get("prompt_tokens") or 0)
    cold_prefill_ms = float(cold_timings.get("prompt_ms") or cold["ttft_ms"] or 1.0)
    cold_prefill_tps = float(
        cold_timings.get("prompt_per_second") or (cold_prompt_toks * 1000.0 / max(cold_prefill_ms, 0.001))
    )
    decode_tps = float(warm_timings.get("predicted_per_second") or cold_timings.get("predicted_per_second") or 0.0)
    if decode_tps == 0.0 and warm["tpot_p50_ms"] > 0.0:
        decode_tps = 1000.0 / warm["tpot_p50_ms"]

    return {
        "cold_prompt_tokens": int(cold_prompt_toks),
        "cold_prefill_tps": cold_prefill_tps,
        "cold_ttft_ms": cold["ttft_ms"],
        "warm_restore_ms": float(warm_timings.get("prompt_ms") or warm["ttft_ms"]),
        "warm_cached_tokens": int(warm_timings.get("prefix_cached_tokens") or 0),
        "decode_tps": decode_tps,
        "tpot_p50_ms": warm["tpot_p50_ms"] or cold["tpot_p50_ms"],
        "tpot_p99_ms": warm["tpot_p99_ms"] or cold["tpot_p99_ms"],
        "vram_mib": vram_mib,
    }


# =============================================================================
# 4. System Metadata & Optional Managed Server Launcher
# =============================================================================

def collect_system_metadata(repo_root: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": "unknown",
        "git_branch": "unknown",
        "gpus": [],
        "driver": "unknown",
    }
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["git_branch"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                meta["gpus"].append({"name": parts[0], "memory_total": parts[1]})
                meta["driver"] = parts[2]
    except Exception:
        pass
    return meta


MODE_PRESET_FLAGS: Dict[str, List[str]] = {
    "baseline": ["--kv-cache", "int8", "--prefill-profile", "lossless"],
    "kvarn-k4v4": ["--kv-cache", "kvarn-k4v4", "--prefill-profile", "lossless"],
    "kvarn-k4v2": ["--kv-cache", "kvarn-k4v2", "--prefill-profile", "lossless"],
    "min-vram": ["--min-vram", "--prefill-profile", "lossless"],
    "photon-mode-a": ["--prefill-profile", "photon-dsa"],
    "photon-mode-b": ["--prefill-profile", "photon-dsa", "--photon-mode-b"],
}


def wait_for_health(base_url: str, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=3.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


# =============================================================================
# 5. Markdown & JSON Report Renderer
# =============================================================================

def render_matrix_markdown(report: Dict[str, Any]) -> str:
    sysm = report.get("system") or {}
    gpus = sysm.get("gpus") or []
    gpu_str = f"{len(gpus)}x {gpus[0]['name']} ({gpus[0]['memory_total']})" if gpus else "N/A"
    lines: List[str] = [
        "# Nefon Automated Quality & Latency Matrix",
        "",
        f"- **Timestamp (UTC):** `{sysm.get('timestamp_utc', 'unknown')}`",
        f"- **Git Commit:** `{sysm.get('git_commit', 'unknown')}` (`{sysm.get('git_branch', 'unknown')}`)",
        f"- **Hardware:** `{gpu_str}` | Driver `{sysm.get('driver', 'unknown')}` | OS `{sysm.get('platform', 'unknown')}`",
        "",
        "## Summary Matrix",
        "",
        "| Mode | Mean KL | p99 KL | Max KL | Top-1 % | PPL | RULER % | LongCode % | Copy-Ctx | Tool-Call | Logprobs | Cold Pre (tok/s) | Warm Restore (ms) | Decode (tok/s) | TPOT p50/p99 (ms) | VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_f(val: Any, spec: str = ".4f") -> str:
        if val is None:
            return "—"
        return format(float(val), spec)

    def fmt_pass(section: Optional[Dict[str, Any]]) -> str:
        if not section:
            return "—"
        return "PASS" if section.get("pass") else "FAIL"

    for row in report.get("modes") or []:
        kl = row.get("kl") or {}
        ppl = row.get("ppl") or {}
        ruler = row.get("ruler") or {}
        lc = row.get("longcode") or {}
        cc = row.get("copy_context")
        tc = row.get("tool_call")
        lp = row.get("logprobs")
        pf = row.get("perf") or {}
        ppl_v = ppl.get("perplexity")
        if ppl_v is None and lp:
            ppl_v = lp.get("http_perplexity")
        tpot_str = (
            f"{pf['tpot_p50_ms']:.2f} / {pf['tpot_p99_ms']:.2f}"
            if pf.get("tpot_p50_ms") is not None and pf.get("tpot_p99_ms") is not None
            else "—"
        )
        lines.append(
            f"| `{row['mode']}` "
            f"| {fmt_f(kl.get('mean_kl'), '.6f')} "
            f"| {fmt_f(kl.get('p99_kl'), '.6f')} "
            f"| {fmt_f(kl.get('max_kl'), '.6f')} "
            f"| {fmt_f(kl.get('top1_agreement_pct'), '.1f')} "
            f"| {fmt_f(ppl_v, '.3f')} "
            f"| {fmt_f(ruler.get('accuracy_pct'), '.1f')} "
            f"| {fmt_f(lc.get('accuracy_pct'), '.1f')} "
            f"| {fmt_pass(cc)} "
            f"| {fmt_pass(tc)} "
            f"| {fmt_pass(lp)} "
            f"| {fmt_f(pf.get('cold_prefill_tps'), '.1f')} "
            f"| {fmt_f(pf.get('warm_restore_ms'), '.1f')} "
            f"| {fmt_f(pf.get('decode_tps'), '.1f')} "
            f"| {tpot_str} "
            f"| {fmt_f(pf.get('vram_mib'), '.0f')} |"
        )

    lines.append("")
    for row in report.get("modes") or []:
        kl = row.get("kl")
        if kl and kl.get("per_record"):
            lines.append(f"### Exact FP32 KL Breakdown — `{row['mode']}`")
            lines.append("")
            lines.append("| Prompt ID | Tokens | `D_KL(P_base \\|\\| P_cand)` | Cosine | Base Top-1 | Cand Top-1 | Match |")
            lines.append("|---|---:|---:|---:|---:|---:|:---:|")
            for pr in kl["per_record"]:
                lines.append(
                    f"| `{pr['id']}` | {pr['prompt_tokens']} | `{pr['kl']:.8f}` | `{pr['cosine']:.6f}` "
                    f"| `{pr['base_top1']}` | `{pr['cand_top1']}` | {'YES' if pr['top1_match'] else 'NO'} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nefon unified automated quality & latency matrix runner (Issue #38)")
    p.add_argument("--url", default="", help="URL of an already-running nefon-serve instance (e.g. http://127.0.0.1:8902)")
    p.add_argument("--api-key", default=os.environ.get("NEFON_API_KEY", ""), help="Optional API key")
    p.add_argument("--model-id", default="qwen4-35b-a3b", help="Model ID sent in OpenAI/Anthropic API requests")
    p.add_argument("--mode-name", default="live", help="Label for --url run in matrix output")

    # Managed mode launcher
    p.add_argument("--nefon-bin", default="", help="Path to nefon-serve binary for managed multi-mode evaluation")
    p.add_argument("--model", default="", help="Path to local EXL3 model directory for managed runs")
    p.add_argument("--photon-path", default="", help="Optional .hfp adapter path for photon-mode-a / photon-mode-b")
    p.add_argument("--device", type=int, default=0, help="GPU device index for managed runs")
    p.add_argument("--port", type=int, default=18902, help="Local HTTP port for managed runs")
    p.add_argument("--extra-flag", action="append", default=[], help="Extra CLI flag passed to nefon-serve (repeatable)")
    p.add_argument("--modes", default="baseline", help="Comma-separated managed modes (e.g. baseline,kvarn-k4v4,min-vram)")

    # Offline / KL / PPL options
    p.add_argument("--compare-logits", nargs=2, metavar=("BASE_BIN", "CAND_BIN"), help="Compare two NFLG v1 binary files offline")
    p.add_argument("--baseline-logits", default="", help="Pre-generated baseline NFLG v1 binary file")
    p.add_argument("--candidate-logits", default="", help="Pre-generated candidate NFLG v1 binary file")
    p.add_argument("--prompts-jsonl", default="", help="Custom prompts JSONL for --eval-logits")
    p.add_argument("--ppl-file", default="", help="Optional text file (e.g. WikiText-2) for Perplexity evaluation")
    p.add_argument("--eval-logits-topk", type=int, default=0, help="Top-K for --eval-logits (0 = full dense FP32 vocab, default)")

    # Suite selection
    p.add_argument("--suites", default="copy,tool,logprobs,perf", help="Comma-separated suites: kl,ppl,ruler,longcode,copy,tool,logprobs,perf,all")
    p.add_argument("--pr-gate", action="store_true", help="Run CONTRIBUTING.md §2 PR quality gates (kl,copy,tool,logprobs,perf)")
    p.add_argument("--ruler-lengths", default="4k", help="Comma-separated RULER context lengths (e.g. 4k,32k,128k,256k)")
    p.add_argument("--longcode-len", default="4k", help="Target context length for LongCodeBench check")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--out-dir", default="", help="Output directory for matrix.json and matrix.md")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    report: Dict[str, Any] = {
        "schema_version": 1,
        "system": collect_system_metadata(repo_root),
        "modes": [],
    }

    # Mode A: Offline NFLG v1 binary comparison
    if args.compare_logits:
        base_f = read_eval_logits_file(args.compare_logits[0])
        cand_f = read_eval_logits_file(args.compare_logits[1])
        kl_res = compare_eval_logits(base_f, cand_f)
        ppl_res = compute_perplexity_from_nflg(cand_f)
        report["modes"].append(
            {
                "mode": Path(args.compare_logits[1]).stem,
                "baseline_file": args.compare_logits[0],
                "candidate_file": args.compare_logits[1],
                "baseline_meta": base_f.metadata,
                "candidate_meta": cand_f.metadata,
                "kl": kl_res,
                "ppl": ppl_res,
            }
        )
    else:
        suites = set(s.strip().lower() for s in args.suites.split(",") if s.strip())
        if args.pr_gate:
            suites = {"copy", "tool", "logprobs", "perf"}
            if args.baseline_logits and args.candidate_logits:
                suites.add("kl")
        if "all" in suites:
            suites = {"kl", "ppl", "ruler", "longcode", "copy", "tool", "logprobs", "perf"}

        ruler_lens = [parse_length_token(x) for x in args.ruler_lengths.split(",") if x.strip()]
        longcode_len = parse_length_token(args.longcode_len)

        # Mode B: Already-running live server
        if args.url:
            client = NefonHttpClient(args.url, api_key=args.api_key)
            row: Dict[str, Any] = {"mode": args.mode_name, "url": args.url}
            if args.baseline_logits and args.candidate_logits:
                bf = read_eval_logits_file(args.baseline_logits)
                cf = read_eval_logits_file(args.candidate_logits)
                row["kl"] = compare_eval_logits(bf, cf)
                row["ppl"] = compute_perplexity_from_nflg(cf)
            if "logprobs" in suites or "ppl" in suites:
                row["logprobs"] = run_logprobs_and_ppl_http_suite(client, args.model_id, seed=args.seed)
            if "copy" in suites:
                row["copy_context"] = run_copy_context_suite(client, args.model_id, seed=args.seed)
            if "tool" in suites:
                row["tool_call"] = run_tool_call_suite(client, args.model_id, seed=args.seed)
            if "ruler" in suites:
                row["ruler"] = run_ruler_suite(client, ruler_lens, args.model_id, seed=args.seed)
            if "longcode" in suites:
                row["longcode"] = run_longcodebench_suite(client, longcode_len, args.model_id, seed=args.seed)
            if "perf" in suites:
                row["perf"] = run_perf_suite(client, args.model_id, seed=args.seed)
            report["modes"].append(row)

        # Mode C: Managed nefon-serve multi-mode evaluation
        elif args.nefon_bin and args.model:
            modes = [m.strip() for m in args.modes.split(",") if m.strip()]
            with tempfile.TemporaryDirectory(prefix="nefon_matrix_") as tmp:
                tmp_dir = Path(tmp)
                prompts_path = (
                    Path(args.prompts_jsonl)
                    if args.prompts_jsonl
                    else build_default_eval_logits_prompts(
                        tmp_dir / "prompts.jsonl",
                        ppl_file=Path(args.ppl_file) if args.ppl_file else None,
                    )
                )
                base_nflg: Optional[EvalLogitsFile] = (
                    read_eval_logits_file(args.baseline_logits) if args.baseline_logits else None
                )
                for mode in modes:
                    flags = list(MODE_PRESET_FLAGS.get(mode, []))
                    if "photon" in mode and args.photon_path:
                        flags += ["--photon", args.photon_path]
                    flags += args.extra_flag
                    row = {"mode": mode, "cli_flags": flags}

                    if "kl" in suites or "ppl" in suites:
                        out_bin = tmp_dir / f"{mode}.bin"
                        cmd = [
                            args.nefon_bin,
                            "--model",
                            args.model,
                            "--device",
                            str(args.device),
                            "--eval-logits",
                            str(prompts_path),
                            "--out",
                            str(out_bin),
                            "--eval-logits-topk",
                            str(args.eval_logits_topk),
                        ] + flags
                        if "ppl" in suites:
                            cmd.append("--eval-ppl")
                        subprocess.run(cmd, check=True)
                        cur_nflg = read_eval_logits_file(out_bin)
                        if base_nflg is None:
                            base_nflg = cur_nflg
                        row["kl"] = compare_eval_logits(base_nflg, cur_nflg)
                        row["ppl"] = compute_perplexity_from_nflg(cur_nflg)

                    http_suites = suites & {"copy", "tool", "logprobs", "ruler", "longcode", "perf"}
                    if http_suites:
                        srv_cmd = [
                            args.nefon_bin,
                            "--model",
                            args.model,
                            "--device",
                            str(args.device),
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(args.port),
                            "--model-id",
                            args.model_id,
                        ] + flags
                        proc = subprocess.Popen(srv_cmd)
                        try:
                            base_url = f"http://127.0.0.1:{args.port}"
                            if not wait_for_health(base_url, timeout_s=240.0):
                                raise RuntimeError(f"nefon-serve failed to become healthy for mode={mode}")
                            client = NefonHttpClient(base_url, api_key=args.api_key)
                            if "logprobs" in http_suites:
                                row["logprobs"] = run_logprobs_and_ppl_http_suite(client, args.model_id, seed=args.seed)
                            if "copy" in http_suites:
                                row["copy_context"] = run_copy_context_suite(client, args.model_id, seed=args.seed)
                            if "tool" in http_suites:
                                row["tool_call"] = run_tool_call_suite(client, args.model_id, seed=args.seed)
                            if "ruler" in http_suites:
                                row["ruler"] = run_ruler_suite(client, ruler_lens, args.model_id, seed=args.seed)
                            if "longcode" in http_suites:
                                row["longcode"] = run_longcodebench_suite(client, longcode_len, args.model_id, seed=args.seed)
                            if "perf" in http_suites:
                                row["perf"] = run_perf_suite(client, args.model_id, seed=args.seed)
                        finally:
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                    report["modes"].append(row)
        else:
            print(
                "Error: specify one of --compare-logits <base.bin> <cand.bin>, "
                "--url <http://...>, or --nefon-bin <bin> --model <dir>.",
                file=sys.stderr,
            )
            return 2

    md = render_matrix_markdown(report)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "matrix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "matrix.md").write_text(md, encoding="utf-8")
        print(f"Wrote {out_dir / 'matrix.md'} and {out_dir / 'matrix.json'}")
    else:
        print(md)

    # Exit non-zero if any explicitly run boolean quality gate failed
    failed_gates = []
    for row in report["modes"]:
        for key in ("copy_context", "tool_call", "logprobs", "ruler", "longcode"):
            if key in row and row[key] is not None and not row[key].get("pass", True):
                failed_gates.append(f"{row['mode']}:{key}")
    if failed_gates:
        print(f"FAILED quality gate(s): {', '.join(failed_gates)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
