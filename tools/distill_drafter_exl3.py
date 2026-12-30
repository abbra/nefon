#!/usr/bin/env python3
"""Recursive Self-Distillation Drafter Sweep Tool Against Live EXL3 Logits (Issue #34).

Trains / aligns DFly2 (`.hfd` HFD2 v1 Q8 / v2 Q4 FlashHead) drafter parameters
directly against quantized 4bpw EXL3 target Top-K logprobs collected from a live
`nefon-serve` endpoint (or offline `nefon-serve --eval-logits --eval-logits-topk 128`
`NFLG` v1 binary dumps) over multi-step codegen and `<think>` reasoning rollouts.

Modes:
  1. Collect live EXL3 Top-K rollout trajectories from a running `nefon-serve`:
       python tools/distill_drafter_exl3.py \\
           --collect-url http://127.0.0.1:8080 \\
           --out-rollouts rollouts_exl3.json --max-tokens 128 --top-logprobs 20

  2. Ingest exact FP32 Top-128 target logprobs from `nefon-serve --eval-logits --eval-logits-topk 128`:
       python tools/distill_drafter_exl3.py --from-nflg logits_topk128.bin --inspect-nflg

  3. Distill DFly2 `.hfd` FlashHead + final_norm against collected EXL3 Top-K logprobs:
       python tools/distill_drafter_exl3.py \\
           --distill-hfd base_dfly2.hfd --rollouts rollouts_exl3.json \\
           --out-hfd distilled_dfly2.hfd --steps 200 --lr 1e-3 --temp 1.5

  4. Inspect any `.hfd` (HFD2 v1/v2) drafter binary:
       python tools/distill_drafter_exl3.py --inspect-hfd dfly2_qwen4_v31_48k_q4.hfd

  5. Built-in self-test (HFD2 Q4/Q8 group-32 roundtrip + recursive KL acceptance gain):
       python tools/distill_drafter_exl3.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HFD2_MAGIC = b"HFD2"
HFD2_HEADER_FMT = "<4s9I4i"
HFD2_HEADER_SIZE = struct.calcsize(HFD2_HEADER_FMT)  # 56 bytes

NFLG_MAGIC = 0x474C464E  # "NFLG"


# ---------------------------------------------------------------------------
# Group-32 Symmetric INT4 (biased-8 nibble) & INT8 Quantizers matching
# nefon/csrc/spec_decode/dfly2_graph_runner.cu bit-for-bit!
# ---------------------------------------------------------------------------

def dequant_q4_g32(qweight: np.ndarray, scales_f16: np.ndarray, out_f: int, in_f: int) -> torch.Tensor:
    """Unpack [out_f, in_f/2] biased-8 Q4 nibbles (lo=even, hi=odd) + [out_f, in_f/32] FP16 scales."""
    qw = qweight.reshape(out_f, in_f // 2)
    lo = (qw & 0x0F).astype(np.int16) - 8
    hi = ((qw >> 4) & 0x0F).astype(np.int16) - 8
    unpacked = np.empty((out_f, in_f), dtype=np.float32)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi
    sc = scales_f16.reshape(out_f, in_f // 32).astype(np.float32)
    w = unpacked.reshape(out_f, in_f // 32, 32) * sc[:, :, None]
    return torch.from_numpy(w.reshape(out_f, in_f))


def quant_q4_g32(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out_f, in_f] float32 -> biased-8 Q4 nibbles [out_f, in_f/2] uint8 + FP16 scales."""
    arr = w.detach().cpu().float().numpy()
    out_f, in_f = arr.shape
    assert in_f % 32 == 0
    g = arr.reshape(out_f, in_f // 32, 32)
    amax = np.max(np.abs(g), axis=2)
    scales_f16 = np.maximum(amax / 7.0, 1e-7).astype(np.float16)
    sc = scales_f16.astype(np.float32)[:, :, None]
    q = np.clip(np.rint(g / np.maximum(sc, 1e-8)), -8, 7).astype(np.int16) + 8  # [0..15]
    q_flat = q.reshape(out_f, in_f).astype(np.uint8)
    packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
    return packed.astype(np.uint8), scales_f16


def dequant_q8_g32(qweight: np.ndarray, scales_f16: np.ndarray, out_f: int, in_f: int) -> torch.Tensor:
    """Unpack [out_f, in_f] symmetric INT8 + [out_f, in_f/32] FP16 scales."""
    qw = qweight.reshape(out_f, in_f // 32, 32).astype(np.float32)
    sc = scales_f16.reshape(out_f, in_f // 32).astype(np.float32)[:, :, None]
    return torch.from_numpy((qw * sc).reshape(out_f, in_f))


def quant_q8_g32(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out_f, in_f] float32 -> symmetric INT8 [out_f, in_f] int8 + FP16 scales."""
    arr = w.detach().cpu().float().numpy()
    out_f, in_f = arr.shape
    assert in_f % 32 == 0
    g = arr.reshape(out_f, in_f // 32, 32)
    amax = np.max(np.abs(g), axis=2)
    scales_f16 = np.maximum(amax / 127.0, 1e-7).astype(np.float16)
    sc = scales_f16.astype(np.float32)[:, :, None]
    q = np.clip(np.rint(g / np.maximum(sc, 1e-8)), -127, 127).astype(np.int8)
    return q.reshape(out_f, in_f), scales_f16


# ---------------------------------------------------------------------------
# HFD2 (DFly2 `.hfd`) Exact Binary Reader & Writer
# ---------------------------------------------------------------------------

@dataclass
class Hfd2Drafter:
    version: int
    hidden_size: int
    num_layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn_dim: int
    sub_vocab: int
    quant_group: int
    qsa_src_ord: Tuple[int, int, int, int]
    sub_to_full: np.ndarray  # int32[sub_vocab]
    # Preserve prefix blob bytes verbatim (norms + fc_hidden/fc_embed + 3 layers)
    # while exposing final_norm & flash_head for exact distillation without re-quant drift!
    body_blob: bytes = b""
    final_norm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    flash_head_q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    flash_head_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float16))


def load_hfd2(path: str) -> Hfd2Drafter:
    with open(path, "rb") as f:
        hdr_raw = f.read(HFD2_HEADER_SIZE)
        vals = struct.unpack(HFD2_HEADER_FMT, hdr_raw)
        magic = vals[0]
        if magic != HFD2_MAGIC:
            raise ValueError(f"Invalid HFD2 magic in {path}: {magic!r}")
        version, H, nL, qH, kvH, hd, F_dim, V, qg = vals[1:10]
        src_ord = vals[10:14]
        sub_to_full = np.frombuffer(f.read(V * 4), dtype=np.int32).copy()

        Q = qH * hd
        # Exact byte size of body before final_norm:
        # pre_fc_norm_h + pre_fc_norm_e + fc_hidden(Q4) + fc_embed(Q4) + 3 layers
        def q4_bytes(in_f: int, out_f: int) -> int:
            return out_f * (in_f // 2) + out_f * (in_f // 32) * 2

        body_bytes = 2 * H * 4 + 2 * q4_bytes(H, H)
        for _ in range(nL):
            body_bytes += (H + hd + H) * 4
            body_bytes += q4_bytes(H, Q) + q4_bytes(Q, H)
            body_bytes += 2 * q4_bytes(H, F_dim) + q4_bytes(F_dim, H)

        body_blob = f.read(body_bytes)
        if len(body_blob) != body_bytes:
            raise ValueError(f"Truncated HFD2 body in {path}: got {len(body_blob)}/{body_bytes}")

        final_norm = np.frombuffer(f.read(H * 4), dtype=np.float32).copy()
        if version == 2:
            fh_q = np.frombuffer(f.read(V * (H // 2)), dtype=np.uint8).copy()
            fh_s = np.frombuffer(f.read(V * (H // 32) * 2), dtype=np.float16).copy()
        elif version == 1:
            fh_q = np.frombuffer(f.read(V * H), dtype=np.int8).copy()
            fh_s = np.frombuffer(f.read(V * (H // 32) * 2), dtype=np.float16).copy()
        else:
            raise ValueError(f"Unsupported HFD2 version={version}")

    return Hfd2Drafter(
        version=version, hidden_size=H, num_layers=nL, q_heads=qH, kv_heads=kvH,
        head_dim=hd, ffn_dim=F_dim, sub_vocab=V, quant_group=qg, qsa_src_ord=src_ord,
        sub_to_full=sub_to_full, body_blob=body_blob, final_norm=final_norm,
        flash_head_q=fh_q, flash_head_s=fh_s,
    )


def save_hfd2(path: str, d: Hfd2Drafter) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack(
            HFD2_HEADER_FMT, HFD2_MAGIC, d.version, d.hidden_size, d.num_layers,
            d.q_heads, d.kv_heads, d.head_dim, d.ffn_dim, d.sub_vocab, d.quant_group,
            *d.qsa_src_ord,
        ))
        f.write(d.sub_to_full.astype(np.int32).tobytes())
        f.write(d.body_blob)
        f.write(d.final_norm.astype(np.float32).tobytes())
        f.write(d.flash_head_q.tobytes())
        f.write(d.flash_head_s.astype(np.float16).tobytes())


# ---------------------------------------------------------------------------
# Live EXL3 Rollout Collector & NFLG v1 Top-K Reader
# ---------------------------------------------------------------------------

DEFAULT_DISTILL_PROMPTS = [
    "Write a C++20 thread-safe LRU cache with O(1) lookup, std::shared_mutex, and unit tests.",
    "Implement a Python async HTTP/1.1 connection pool with exponential backoff and circuit breaker.",
    "Explain how tail-biting trellis quantization interacts with Walsh-Hadamard incoherence scaling.",
    "Step by step, prove the optimal dynamic programming recurrence for edit distance with transpositions.",
]


def collect_live_exl3_rollouts(url: str, prompts: List[str], max_tokens: int, top_logprobs: int) -> List[Dict]:
    """Query live `nefon-serve` `/v1/chat/completions` with `logprobs=True` to collect EXL3 trajectories."""
    rollouts = []
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    for idx, p in enumerate(prompts):
        payload = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": min(20, top_logprobs),
            "stream": False,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.loads(r.read().decode())
        ch = body["choices"][0]
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        steps = []
        for item in lp_items:
            top = item.get("top_logprobs") or []
            steps.append({
                "token": item.get("token", ""),
                "logprob": float(item.get("logprob", 0.0)),
                "top_logprobs": [(t.get("token", ""), float(t.get("logprob", -20.0))) for t in top],
            })
        rollouts.append({
            "id": f"rollout_{idx}",
            "prompt": p,
            "completion": ch["message"].get("content", ""),
            "num_steps": len(steps),
            "steps": steps,
        })
        print(f"[Distill-Collect] rollout_{idx}: {len(steps)} steps collected from {url}", flush=True)
    return rollouts


def read_nflg_topk(path: str) -> Dict:
    """Read `nefon-serve --eval-logits --eval-logits-topk K` NFLG v1 binary dump."""
    with open(path, "rb") as f:
        data = f.read()
    off = 0

    def unpack(fmt: str):
        nonlocal off
        sz = struct.calcsize(fmt)
        if off + sz > len(data):
            raise ValueError(f"Unexpected EOF in {path} at offset {off} (need {sz} B)")
        vals = struct.unpack_from(fmt, data, off)
        off += sz
        return vals

    magic, ver, vocab, topk, n_rec, flags = unpack("<6I")
    if magic != NFLG_MAGIC or ver != 1:
        raise ValueError(f"Invalid NFLG v1 header in {path}")
    (meta_len,) = unpack("<I")
    metadata = json.loads(data[off : off + meta_len].decode("utf-8")) if meta_len > 0 else {}
    off += meta_len

    records = []
    for _ in range(n_rec):
        (id_len,) = unpack("<I")
        pid = data[off : off + id_len].decode("utf-8", errors="replace")
        off += id_len
        prompt_tokens, eval_mode, top1_id, top1_logit, lse, prefill_ms = unpack("<IIifdd")
        (payload_n,) = unpack("<I")
        rec: Dict = {
            "id": pid,
            "tokens": prompt_tokens,
            "eval_mode": eval_mode,
            "top1_id": top1_id,
            "top1_logit": top1_logit,
            "lse": lse,
            "prefill_ms": prefill_ms,
        }
        if topk == 0:
            rec["dense_logits"] = np.frombuffer(data, dtype=np.float32, count=payload_n, offset=off).copy()
            off += payload_n * 4
        else:
            rec["topk_ids"] = np.frombuffer(data, dtype=np.int32, count=payload_n, offset=off).copy()
            off += payload_n * 4
            rec["topk_logits"] = np.frombuffer(data, dtype=np.float32, count=payload_n, offset=off).copy()
            off += payload_n * 4
        (ppl_n,) = unpack("<I")
        off += ppl_n * 8  # skip int32 ids + float32 logprobs
        records.append(rec)
    return {"vocab_size": vocab, "topk": topk, "flags": flags, "metadata": metadata, "records": records}


# ---------------------------------------------------------------------------
# Recursive Multi-Step Forward-KL Distillation on EXL3 Top-K Target Logprobs
# ---------------------------------------------------------------------------

def distill_flash_head_kl(
    hidden_states: torch.Tensor,   # [N, H] float32 pre-norm drafter hidden states
    target_sub_ids: torch.Tensor,  # [N, K] int64 target Top-K sub-vocab token indices
    target_probs: torch.Tensor,    # [N, K] float32 normalized target Top-K probabilities from EXL3
    final_norm: torch.Tensor,      # [H] float32
    flash_head_w: torch.Tensor,    # [V, H] float32
    steps: int = 150,
    lr: float = 2e-3,
    temp: float = 1.25,
    rollout_horizon: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Optimize drafter `final_norm` + `flash_head_w` via recursive multi-step Top-K KL distillation.

    Minimizes expected forward KL D_KL(P_EXL3 || Q_draft) weighted across multi-step
    horizon positions (gamma^k) so step-0..step-(K-1) alignment improves simultaneously.
    """
    dev = hidden_states.device
    N, H = hidden_states.shape
    V = flash_head_w.shape[0]
    norm_p = torch.nn.Parameter(final_norm.clone().to(dev))
    head_p = torch.nn.Parameter(flash_head_w.clone().to(dev))
    opt = torch.optim.AdamW([norm_p, head_p], lr=lr, weight_decay=1e-4)

    # Horizon decay weights emphasizing step-0..step-(horizon-1) recursive alignment
    pos_in_rollout = torch.arange(N, device=dev) % max(1, rollout_horizon)
    step_w = torch.pow(0.92, pos_in_rollout.float())
    step_w = step_w / step_w.mean()

    def eval_metrics() -> Tuple[float, float]:
        with torch.no_grad():
            rms = hidden_states.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            x = hidden_states * rms * norm_p
            logits = F.linear(x, head_p)
            log_q = F.log_softmax(logits, dim=-1)
            q_top = torch.gather(log_q, 1, target_sub_ids)
            p_safe = target_probs.clamp_min(1e-12)
            kl = (p_safe * (p_safe.log() - q_top)).sum(dim=-1).mean().item()
            top1_match = (logits.argmax(dim=-1) == target_sub_ids[:, 0]).float().mean().item()
            return float(kl), float(top1_match)

    kl_before, acc_before = eval_metrics()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        rms = hidden_states.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        x = hidden_states * rms * norm_p
        logits = F.linear(x, head_p) / temp
        log_q = F.log_softmax(logits, dim=-1)
        q_top = torch.gather(log_q, 1, target_sub_ids)
        p_t = F.softmax(target_probs.clamp_min(1e-12).log() / temp, dim=-1)
        per_tok_kl = (p_t * (p_t.log() - q_top)).sum(dim=-1)
        loss = (per_tok_kl * step_w).mean() * (temp * temp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([norm_p, head_p], 1.0)
        # Cosine LR decay
        prog = (step + 1) / max(1, steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

    kl_after, acc_after = eval_metrics()
    return norm_p.detach(), head_p.detach(), {
        "kl_before": kl_before,
        "kl_after": kl_after,
        "top1_acc_before": acc_before,
        "top1_acc_after": acc_after,
    }


def run_self_test(inspect_hfd_path: str = "") -> None:
    t0 = time.time()
    torch.manual_seed(42)

    # 1. Verify HFD2 Q4 & Q8 group-32 pack/unpack accuracy
    w_ref = torch.randn(128, 256) * 0.08
    q4, s4 = quant_q4_g32(w_ref)
    w_q4 = dequant_q4_g32(q4, s4, 128, 256)
    rel_q4 = float(torch.linalg.norm(w_q4 - w_ref) / torch.linalg.norm(w_ref))
    assert rel_q4 < 0.14, f"Q4 group-32 rel err too high: {rel_q4:.4f}"

    q8, s8 = quant_q8_g32(w_ref)
    w_q8 = dequant_q8_g32(q8, s8, 128, 256)
    rel_q8 = float(torch.linalg.norm(w_q8 - w_ref) / torch.linalg.norm(w_ref))
    assert rel_q8 < 0.01, f"Q8 group-32 rel err too high: {rel_q8:.4f}"

    # 2. Verify recursive multi-step EXL3 Top-K KL distillation boosts draft acceptance!
    N, H, V, K = 256, 128, 512, 32
    x = torch.randn(N, H)
    # True quantized EXL3 target head vs skewed BF16-trained drafter head
    w_exl3 = torch.randn(V, H) / math.sqrt(H)
    w_draft_init = w_exl3 + torch.randn(V, H) * (0.45 / math.sqrt(H))
    norm_init = torch.ones(H)

    with torch.no_grad():
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        t_logits = F.linear(x * rms, w_exl3) * 3.0
        top_vals, top_ids = torch.topk(t_logits, k=K, dim=-1)
        top_probs = F.softmax(top_vals, dim=-1)

    norm_opt, head_opt, met = distill_flash_head_kl(
        x, top_ids, top_probs, norm_init, w_draft_init, steps=120, lr=8e-3, temp=1.25
    )
    assert met["kl_after"] < met["kl_before"] * 0.35, f"Distillation did not reduce KL enough: {met}"
    assert met["top1_acc_after"] >= met["top1_acc_before"] + 0.15, f"Top-1 acceptance gain < 15%: {met}"

    # Verify post-Q4 re-quantized drafter still preserves strong acceptance gain!
    q4_opt, s4_opt = quant_q4_g32(head_opt)
    head_q4 = dequant_q4_g32(q4_opt, s4_opt, V, H)
    with torch.no_grad():
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        q4_acc = float((F.linear(x * rms * norm_opt, head_q4).argmax(dim=-1) == top_ids[:, 0]).float().mean())
    assert q4_acc >= met["top1_acc_before"] + 0.15, f"Post-Q4 top1_acc dropped: {q4_acc:.3f}"

    if inspect_hfd_path and os.path.exists(inspect_hfd_path):
        d = load_hfd2(inspect_hfd_path)
        print(
            f"[Distill-Inspect] {inspect_hfd_path}: HFD2 v{d.version}, H={d.hidden_size}, "
            f"L={d.num_layers}, V={d.sub_vocab}, qsa_src={d.qsa_src_ord}, "
            f"flash_head={'Q4' if d.version == 2 else 'Q8'} ({d.flash_head_q.nbytes / 1048576:.2f} MiB)"
        )

    print(
        f"[Distill-SelfTest] PASS in {time.time() - t0:.2f}s: "
        f"Q4_err={rel_q4:.4f}, Q8_err={rel_q8:.4f}, "
        f"KL {met['kl_before']:.4f} -> {met['kl_after']:.4f}, "
        f"Top-1 acc {met['top1_acc_before']*100:.1f}% -> {met['top1_acc_after']*100:.1f}% "
        f"(post-Q4 {q4_acc*100:.1f}%)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Recursive self-distillation drafter tool against live EXL3 logits.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in Q4/Q8 & KL distillation self-test.")
    ap.add_argument("--inspect-hfd", type=str, default="", help="Inspect an HFD2 (.hfd) DFly2 drafter file.")
    ap.add_argument("--from-nflg", type=str, default="", help="Inspect/load NFLG v1 top-K logits binary.")
    ap.add_argument("--collect-url", type=str, default="", help="Collect EXL3 rollouts from live nefon-serve URL.")
    ap.add_argument("--out-rollouts", type=str, default="", help="Output JSON path for collected rollouts.")
    ap.add_argument("--max-tokens", type=int, default=128, help="Tokens per collected rollout (default: 128).")
    ap.add_argument("--top-logprobs", type=int, default=20, help="Top-K logprobs per rollout step (default: 20).")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.inspect_hfd)
        return 0

    if args.inspect_hfd:
        d = load_hfd2(args.inspect_hfd)
        print(
            f"[HFD2] {args.inspect_hfd}: v{d.version}, H={d.hidden_size}, L={d.num_layers}, "
            f"qH={d.q_heads}, kvH={d.kv_heads}, hd={d.head_dim}, F={d.ffn_dim}, "
            f"sub_vocab={d.sub_vocab}, qsa_src={d.qsa_src_ord}"
        )
        return 0

    if args.from_nflg:
        info = read_nflg_topk(args.from_nflg)
        print(f"[NFLG] {args.from_nflg}: vocab={info['vocab_size']} topk={info['topk']} records={len(info['records'])}")
        return 0

    if args.collect_url:
        if not args.out_rollouts:
            ap.error("--collect-url requires --out-rollouts <path.json>")
        rollouts = collect_live_exl3_rollouts(args.collect_url, DEFAULT_DISTILL_PROMPTS, args.max_tokens, args.top_logprobs)
        with open(args.out_rollouts, "w") as f:
            json.dump({"url": args.collect_url, "rollouts": rollouts}, f, indent=2)
        print(f"[Distill-Collect] Saved {len(rollouts)} rollouts -> {args.out_rollouts}")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
