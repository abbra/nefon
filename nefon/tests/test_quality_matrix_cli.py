#!/usr/bin/env python3
"""CPU unit test for `benches/nefon_quality_matrix.py` (Issue #38).

Verifies:
  1. NFLG v1 binary reader (both dense topk=0 and sparse topk=8) matches analytical FP64 KL & PPL.
  2. `--compare-logits` CLI generates valid `matrix.md` and `matrix.json`.
  3. Live HTTP quality suites (`--pr-gate`, RULER, LongCodeBench, Copy-Context, Tool-Call,
     OpenAI `logprobs` non-stream + SSE + `/v1/completions` echo PPL) pass against a local mock server.
"""

from __future__ import annotations

import http.server
import json
import math
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benches"))

import nefon_quality_matrix as qm  # noqa: E402


def write_test_nflg(
    path: Path,
    vocab_size: int,
    topk: int,
    records: list[tuple[str, list[float], list[float]]],
) -> None:
    meta = json.dumps({"source": "unit_test", "topk": topk}).encode("utf-8")
    buf = bytearray()
    buf += struct.pack("<6I", qm.NFLG_MAGIC, qm.NFLG_VERSION, vocab_size, topk, len(records), 0)
    buf += struct.pack("<I", len(meta))
    buf += meta
    for rec_id, logits, ppl_lps in records:
        mx = max(logits)
        top1_id = logits.index(mx)
        lse = mx + math.log(sum(math.exp(x - mx) for x in logits))
        id_b = rec_id.encode("utf-8")
        buf += struct.pack("<I", len(id_b))
        buf += id_b
        buf += struct.pack("<IIifdd", 16, 1 if ppl_lps else 0, top1_id, mx, lse, 1.25)
        if topk == 0:
            buf += struct.pack("<I", len(logits))
            buf += struct.pack(f"<{len(logits)}f", *logits)
        else:
            pairs = sorted(enumerate(logits), key=lambda kv: (-kv[1], kv[0]))[:topk]
            buf += struct.pack("<I", len(pairs))
            buf += struct.pack(f"<{len(pairs)}i", *[p[0] for p in pairs])
            buf += struct.pack(f"<{len(pairs)}f", *[p[1] for p in pairs])
        buf += struct.pack("<I", len(ppl_lps))
        if ppl_lps:
            buf += struct.pack(f"<{len(ppl_lps)}i", *list(range(len(ppl_lps))))
            buf += struct.pack(f"<{len(ppl_lps)}f", *ppl_lps)
    path.write_bytes(bytes(buf))


class MockNefonHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, obj: dict, code: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json({"status": "ok"})
        elif self.path == "/api/stats":
            self._send_json({"vram_total_mib": 23800})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/v1/completions":
            prompt = body.get("prompt", "")
            if body.get("echo") and body.get("max_tokens", 1) == 0:
                toks = prompt.split()[:10]
                lps = [None] + [-math.log(2.0)] * (len(toks) - 1)
                self._send_json(
                    {
                        "id": "cmpl-mock",
                        "object": "text_completion",
                        "choices": [
                            {
                                "text": prompt,
                                "index": 0,
                                "finish_reason": "stop",
                                "logprobs": {
                                    "tokens": toks,
                                    "token_logprobs": lps,
                                    "top_logprobs": [None] + [{t: -math.log(2.0)} for t in toks[1:]],
                                    "text_offset": list(range(len(toks))),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": len(toks), "completion_tokens": 0, "total_tokens": len(toks)},
                    }
                )
            else:
                self._send_json(
                    {
                        "id": "cmpl-mock",
                        "object": "text_completion",
                        "choices": [
                            {
                                "text": " Paris.",
                                "index": 0,
                                "finish_reason": "stop",
                                "logprobs": {
                                    "tokens": [" Paris", "."],
                                    "token_logprobs": [-0.05, -0.02],
                                    "top_logprobs": [{" Paris": -0.05}, {".": -0.02}],
                                    "text_offset": [0, 6],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
                    }
                )
            return

        if self.path == "/v1/messages":
            msgs = body.get("messages") or []
            if len(msgs) == 1:
                self._send_json(
                    {
                        "id": "msg_mock_1",
                        "type": "message",
                        "role": "assistant",
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_mock_1",
                                "name": "lookup_order",
                                "input": {"order_id": "ORD-99421"},
                            }
                        ],
                    }
                )
            else:
                self._send_json(
                    {
                        "id": "msg_mock_2",
                        "type": "message",
                        "role": "assistant",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "Order ORD-99421 was delivered via DHL."}],
                    }
                )
            return

        if self.path == "/v1/chat/completions":
            msgs = body.get("messages") or []
            full_text = "\n".join(str(m.get("content", "")) for m in msgs)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                lp_on = bool(body.get("logprobs"))
                top_k = int(body.get("top_logprobs") or 0)
                for tok in ["Hello", " world", "!"]:
                    c0: dict = {"index": 0, "delta": {"content": tok}, "finish_reason": None}
                    if lp_on:
                        c0["logprobs"] = {
                            "content": [
                                {
                                    "token": tok,
                                    "logprob": -0.1,
                                    "bytes": list(tok.encode("utf-8")),
                                    "top_logprobs": [
                                        {"token": f"t{i}", "logprob": -0.1 - 0.1 * i, "bytes": [65]}
                                        for i in range(top_k)
                                    ],
                                }
                            ]
                        }
                    chunk = {"id": "chat-mock", "object": "chat.completion.chunk", "choices": [c0]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                fin = {
                    "id": "chat-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 512, "completion_tokens": 3, "total_tokens": 515},
                    "timings": {
                        "prompt_ms": 25.0,
                        "prompt_per_second": 20480.0,
                        "predicted_ms": 30.0,
                        "predicted_per_second": 100.0,
                        "prefix_cached_tokens": 256,
                    },
                }
                self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                return

            # Tool call check
            if body.get("tools"):
                has_tool_res = any(m.get("role") == "tool" for m in msgs)
                if not has_tool_res:
                    self._send_json(
                        {
                            "id": "chat-tc-1",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "get_weather",
                                                    "arguments": json.dumps({"city": "Hanoi", "units": "celsius"}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                        }
                    )
                else:
                    self._send_json(
                        {
                            "id": "chat-tc-2",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "Hanoi is 27 C and partly cloudy."},
                                }
                            ],
                        }
                    )
                return

            # Echo back verbatim tokens/lines needed by copy-context, RULER, and LongCodeBench
            reply = full_text[:800]
            if "TelemetryFrame_9182" in full_text:
                reply = "struct TelemetryFrame_9182 { uint64_t magic = 0xCAFEBABE12345678ULL; const char* tag = \"UUID-A-7719-Q4X\"; }; UUID-A2-5530-K9M"
            elif "PRIMARY_TOKEN_B" in full_text:
                reply = "UUID-B1-3044-R2T UUID-B2-9901-V6W"
            elif "IMPORTANT PASSKEY:" in full_text:
                reply = "\n".join(ln for ln in full_text.splitlines() if "IMPORTANT PASSKEY:" in ln)
            elif "line-numbered C++ repository" in full_text:
                reply = full_text

            choice0: dict = {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": reply},
            }
            if body.get("logprobs"):
                top_k = int(body.get("top_logprobs") or 0)
                choice0["logprobs"] = {
                    "content": [
                        {
                            "token": "Hello",
                            "logprob": -0.05,
                            "bytes": [72, 101, 108, 108, 111],
                            "top_logprobs": [
                                {"token": f"t{i}", "logprob": -0.05 - 0.1 * i, "bytes": [65]}
                                for i in range(top_k)
                            ],
                        }
                    ]
                }
            self._send_json(
                {
                    "id": "chat-mock",
                    "object": "chat.completion",
                    "choices": [choice0],
                    "usage": {
                        "prompt_tokens": 512,
                        "completion_tokens": 16,
                        "total_tokens": 528,
                        "prompt_tokens_details": {"cached_tokens": 256},
                    },
                    "timings": {
                        "prompt_ms": 20.0,
                        "prompt_per_second": 25600.0,
                        "predicted_ms": 150.0,
                        "predicted_per_second": 106.7,
                        "prefix_cached_tokens": 256,
                    },
                }
            )


class TestQualityMatrix(unittest.TestCase):
    def test_nflg_kl_and_ppl_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            v = 64
            lp = [-20.0] * v
            lp[0] = 0.0
            lp[1] = 0.0
            lq = [-20.0] * v
            lq[0] = math.log(3.0)
            lq[1] = 0.0
            ppl_lps = [-math.log(2.0)] * 4

            b_dense = td / "base_dense.bin"
            c_dense = td / "cand_dense.bin"
            write_test_nflg(b_dense, v, 0, [("p0", lp, ppl_lps)])
            write_test_nflg(c_dense, v, 0, [("p0", lq, ppl_lps)])

            out_dir = td / "out"
            rc = qm.main(["--compare-logits", str(b_dense), str(c_dense), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            data = json.loads((out_dir / "matrix.json").read_text())
            md = (out_dir / "matrix.md").read_text()
            self.assertIn("Summary Matrix", md)
            self.assertAlmostEqual(data["modes"][0]["kl"]["mean_kl"], 0.5 * math.log(4.0 / 3.0), places=6)
            self.assertAlmostEqual(data["modes"][0]["ppl"]["perplexity"], 2.0, places=6)

            # Sparse top-8 must also match analytical KL, and mixed dense-vs-sparse self-KL == 0.0
            b_sp = td / "base_sp.bin"
            c_sp = td / "cand_sp.bin"
            write_test_nflg(b_sp, v, 8, [("p0", lp, ppl_lps)])
            write_test_nflg(c_sp, v, 8, [("p0", lq, ppl_lps)])
            kl_sp = qm.compare_eval_logits(qm.read_eval_logits_file(b_sp), qm.read_eval_logits_file(c_sp))
            self.assertAlmostEqual(kl_sp["mean_kl"], 0.5 * math.log(4.0 / 3.0), places=6)
            kl_mixed_self = qm.compare_eval_logits(qm.read_eval_logits_file(b_dense), qm.read_eval_logits_file(b_sp))
            self.assertLess(kl_mixed_self["mean_kl"], 1e-12)

    def test_live_suites_against_mock_server(self) -> None:
        with socketserver.TCPServer(("127.0.0.1", 0), MockNefonHandler) as httpd:
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp) / "live_out"
                    rc = qm.main(
                        [
                            "--url",
                            f"http://127.0.0.1:{port}",
                            "--suites",
                            "copy,tool,logprobs,ruler,longcode,perf",
                            "--ruler-lengths",
                            "1k",
                            "--longcode-len",
                            "1k",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                    self.assertEqual(rc, 0)
                    rep = json.loads((out_dir / "matrix.json").read_text())
                    m0 = rep["modes"][0]
                    self.assertTrue(m0["copy_context"]["pass"])
                    self.assertTrue(m0["tool_call"]["pass"])
                    self.assertTrue(m0["logprobs"]["pass"])
                    self.assertTrue(m0["ruler"]["pass"])
                    self.assertTrue(m0["longcode"]["pass"])
                    self.assertAlmostEqual(m0["logprobs"]["http_perplexity"], 2.0, places=5)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
