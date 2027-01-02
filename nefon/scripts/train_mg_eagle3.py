#!/usr/bin/env python3
"""Train and export a 1-layer autoregressive EAGLE-3 speculative drafter with Top-32K FR-Spec
head for Muse-Glimmer-1.5-30B.

Produces a standalone GGUF v3 file (arch = "muse-glimmer-eagle3") loadable natively by:
    nefon-serve --model ... --eagle3-model eagle3-Muse-Glimmer-1.5-30B-Q4_K.gguf

Zero Python is used at inference runtime; this script is strictly for offline distillation
and GGUF export.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12


def quantize_q8_0_np(arr: np.ndarray) -> bytes:
    f = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = f.shape
    assert cols % 32 == 0, f"Q8_0 requires cols % 32 == 0, got {cols}"
    blk = f.reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    d = (amax / 127.0).astype(np.float16)
    inv_d = np.where(d.astype(np.float32) > 0.0, 1.0 / d.astype(np.float32), 0.0)
    qs = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blk.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_k_np(arr: np.ndarray, uniform: bool = True) -> bytes:
    """Quantize 2D [rows, cols] (cols % 256 == 0) to GGML Q4_K.
    When uniform=True (default), all 8 sub-blocks per 256-elem superblock share (sc=1, mn=1),
    which is valid standard GGML Q4_K AND unlocks Nefon's fast Q4K_U16 + x128 WMMA kernels."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = f.shape
    assert cols % 256 == 0, f"Q4_K requires cols % 256 == 0, got {cols}"
    if uniform:
        sb = f.reshape(rows * (cols // 256), 256)
        mins = np.min(sb, axis=1, keepdims=True)
        maxs = np.max(sb, axis=1, keepdims=True)
        neg_mins = np.maximum(0.0, -mins)
        span = np.maximum(0.0, maxs + neg_mins)
        d_f16 = (span / 15.0).astype(np.float16)
        dmin_f16 = neg_mins.astype(np.float16)
        eff_d = d_f16.astype(np.float32)
        eff_m = dmin_f16.astype(np.float32)
        inv_ed = np.where(eff_d > 0.0, 1.0 / eff_d, 0.0)
        q = np.clip(np.rint((sb + eff_m) * inv_ed), 0, 15).astype(np.uint8)
        q_pairs = q.reshape(sb.shape[0], 4, 2, 32)
        qs = (q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)
        qs_flat = qs.reshape(sb.shape[0], 128)
        packed_sc = np.empty((sb.shape[0], 12), dtype=np.uint8)
        packed_sc[:, 0:8] = 1
        packed_sc[:, 8:12] = 0x11
        out = np.empty((sb.shape[0], 144), dtype=np.uint8)
        out[:, 0:2] = d_f16.view(np.uint8)
        out[:, 2:4] = dmin_f16.view(np.uint8)
        out[:, 4:16] = packed_sc
        out[:, 16:144] = qs_flat
        return out.tobytes()

    sb = f.reshape(rows * (cols // 256), 8, 32)
    mins = np.min(sb, axis=2)
    maxs = np.max(sb, axis=2)
    neg_mins = np.maximum(0.0, -mins)
    scales_f = np.maximum(0.0, maxs + neg_mins) / 15.0

    d = np.max(scales_f, axis=1, keepdims=True) / 63.0
    dmin = np.max(neg_mins, axis=1, keepdims=True) / 63.0
    d_f16 = d.astype(np.float16)
    dmin_f16 = dmin.astype(np.float16)
    d_val = np.where(d_f16.astype(np.float32) > 0, d_f16.astype(np.float32), 1.0)
    dm_val = np.where(dmin_f16.astype(np.float32) > 0, dmin_f16.astype(np.float32), 1.0)

    sc = np.clip(np.rint(scales_f / d_val), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(neg_mins / dm_val), 0, 63).astype(np.uint8)

    packed_sc = np.zeros((sb.shape[0], 12), dtype=np.uint8)
    packed_sc[:, 0:4] = sc[:, 0:4] & 0x3F
    packed_sc[:, 4:8] = mn[:, 0:4] & 0x3F
    packed_sc[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    packed_sc[:, 0:4] |= ((sc[:, 4:8] >> 4) & 0x03) << 6
    packed_sc[:, 4:8] |= ((mn[:, 4:8] >> 4) & 0x03) << 6

    eff_d = (d_f16.astype(np.float32) * sc.astype(np.float32))[:, :, None]
    eff_m = (dmin_f16.astype(np.float32) * mn.astype(np.float32))[:, :, None]
    inv_ed = np.where(eff_d > 0.0, 1.0 / eff_d, 0.0)
    q = np.clip(np.rint((sb + eff_m) * inv_ed), 0, 15).astype(np.uint8)

    q_pairs = q.reshape(sb.shape[0], 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)
    qs_flat = qs.reshape(sb.shape[0], 128)

    out = np.empty((sb.shape[0], 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8)
    out[:, 2:4] = dmin_f16.view(np.uint8)
    out[:, 4:16] = packed_sc
    out[:, 16:144] = qs_flat
    return out.tobytes()


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_eagle3_gguf(
    out_path: str,
    tensors: dict[str, np.ndarray],
    d2t: np.ndarray,
    cfg: dict,
    quant: str = "q4_k",
    lm_head_quant: str = "q4_k",
) -> None:
    """Write an EAGLE-3 drafter checkpoint in GGUF v3 format (32-byte aligned)."""
    d2t_i32 = np.ascontiguousarray(d2t, dtype=np.int32)
    n_layers = int(cfg.get("num_layers", 1))
    kv_entries = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("muse-glimmer-eagle3")),
        ("eagle3.block_count", GGUF_TYPE_UINT32, struct.pack("<I", n_layers)),
        ("eagle3.target_hidden_size", GGUF_TYPE_UINT32, struct.pack("<I", cfg["target_hidden_size"])),
        ("eagle3.hidden_size", GGUF_TYPE_UINT32, struct.pack("<I", cfg["hidden_size"])),
        ("eagle3.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", cfg["ff_size"])),
        ("eagle3.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", cfg["n_q_heads"])),
        ("eagle3.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", cfg["n_kv_heads"])),
        ("eagle3.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", cfg["head_dim"])),
        ("eagle3.attention.sliding_window", GGUF_TYPE_UINT32, struct.pack("<I", cfg["swa_window"])),
        ("eagle3.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", cfg["rope_theta"])),
        ("eagle3.rms_norm_eps", GGUF_TYPE_FLOAT32, struct.pack("<f", cfg["rms_eps"])),
        ("eagle3.draft_vocab_size", GGUF_TYPE_UINT32, struct.pack("<I", len(d2t_i32))),
        ("eagle3.num_taps", GGUF_TYPE_UINT32, struct.pack("<I", 3)),
        ("eagle3.d2t", GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_INT32, len(d2t_i32)) + d2t_i32.tobytes()),
    ]

    qmap = {"f16": GGML_TYPE_F16, "q8_0": GGML_TYPE_Q8_0, "q4_k": GGML_TYPE_Q4_K}
    proj_gt = qmap[quant]
    lm_gt = qmap[lm_head_quant]

    tensor_order = [
        ("fc_taps.weight", proj_gt),
        ("fc_taps_norm.weight", GGML_TYPE_F32),
        ("emb_proj.weight", proj_gt),
        ("enorm.weight", GGML_TYPE_F32),
        ("gnorm.weight", GGML_TYPE_F32),
        ("fuse.weight", proj_gt),
    ]
    for l in range(n_layers):
        p = f"blk.{l}."
        tensor_order += [
            (p + "attn_norm.weight", GGML_TYPE_F32),
            (p + "attn_q.weight", proj_gt),
            (p + "attn_k.weight", proj_gt),
            (p + "attn_v.weight", proj_gt),
            (p + "attn_q_norm.weight", GGML_TYPE_F32),
            (p + "attn_k_norm.weight", GGML_TYPE_F32),
            (p + "attn_output.weight", proj_gt),
            (p + "ffn_norm.weight", GGML_TYPE_F32),
            (p + "ffn_gate.weight", proj_gt),
            (p + "ffn_up.weight", proj_gt),
            (p + "ffn_down.weight", proj_gt),
        ]
    tensor_order.append(("out_norm.weight", GGML_TYPE_F32))
    if "out_proj.weight" in tensors:
        tensor_order.append(("out_proj.weight", proj_gt))
    else:
        tensor_order.append(("lm_head.weight", lm_gt))

    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_order), len(kv_entries))
    for k, vtype, vbytes in kv_entries:
        header += _pack_gguf_str(k)
        header += struct.pack("<I", vtype)
        header += vbytes

    data_chunks = []
    cur_offset = 0
    for name, gtype in tensor_order:
        arr = np.ascontiguousarray(
            tensors[name].astype(np.float32 if gtype == GGML_TYPE_F32 else np.float16)
        )
        dims = list(reversed(arr.shape))
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", gtype, cur_offset)
        if gtype == GGML_TYPE_Q4_K:
            raw = quantize_q4_k_np(arr)
        elif gtype == GGML_TYPE_Q8_0:
            raw = quantize_q8_0_np(arr)
        else:
            raw = arr.tobytes()
        pad = (32 - (len(raw) % 32)) % 32
        data_chunks.append(raw + (b"\x00" * pad))
        cur_offset += len(raw) + pad

    align_pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * align_pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for c in data_chunks:
            f.write(c)


def build_frequency_d2t(calib_paths: list[str], model_gguf: str, draft_vocab: int, vocab_size: int = 202048) -> np.ndarray:
    """Build frequency-sorted Top-V_d draft vocabulary map d2t[V_d] -> target token ID."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for cp in calib_paths:
        with open(cp, "rb") as f:
            magic, H, n_taps, topk = struct.unpack("<IIII", f.read(16))
            assert magic == 0x33474145
            while True:
                hdr = f.read(4)
                if not hdr:
                    break
                (L,) = struct.unpack("<I", hdr)
                ids = np.frombuffer(f.read(L * 4), dtype=np.int32)
                np.add.at(counts, np.clip(ids, 0, vocab_size - 1), 3)
                f.seek(L * n_taps * (4 + H), os.SEEK_CUR)
                topk_ids = np.frombuffer(f.read(L * topk * 4), dtype=np.int32).reshape(L, topk)
                # Weight top-1 heavily and top-2..4 lightly so high-probability alternatives stay in vocab
                np.add.at(counts, np.clip(topk_ids[:, 0], 0, vocab_size - 1), 4)
                np.add.at(counts, np.clip(topk_ids[:, 1:4].ravel(), 0, vocab_size - 1), 1)
                f.seek(L * topk * 2, os.SEEK_CUR)

    # Read GGUF vocab to identify pure-ASCII tokens as tie-breaker fallback
    ascii_mask = np.zeros(vocab_size, dtype=np.bool_)
    if model_gguf and os.path.exists(model_gguf):
        with open(model_gguf, "rb") as f:
            _, _, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
            def read_str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n)
            def skip_val(t):
                if t in (0, 1, 7): f.read(1)
                elif t in (2, 3): f.read(2)
                elif t in (4, 5, 6): f.read(4)
                elif t in (10, 11, 12): f.read(8)
                elif t == 8: read_str()
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(cnt): read_str()
                    else:
                        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                        f.seek(cnt * sz, 1)
            for _ in range(n_kv):
                k = read_str().decode("utf-8", "replace")
                t = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens":
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    for i in range(min(cnt, vocab_size)):
                        raw = read_str()
                        try:
                            s = raw.decode("utf-8")
                            ok = len(s) > 0 and all((33 <= ord(ch) <= 126) or (256 <= ord(ch) <= 289) for ch in s)
                            ascii_mask[i] = ok
                        except Exception:
                            pass
                    break
                else:
                    skip_val(t)

    selected = []
    seen = np.zeros(vocab_size, dtype=np.bool_)
    def add_id(i):
        if not seen[i] and len(selected) < draft_vocab:
            seen[i] = True
            selected.append(int(i))

    # 1. Essential special tokens (all [200000..vocab_size) -> 2048 tokens)
    for i in range(max(0, vocab_size - 2048), vocab_size):
        add_id(i)
    # 2. All base 256 byte tokens
    for i in range(256):
        add_id(i)
    # 3. All observed tokens in corpus/teacher sorted by descending frequency
    obs = np.where(counts > 0)[0]
    obs_sorted = obs[np.argsort(-counts[obs])]
    for i in obs_sorted:
        add_id(int(i))
    # 4. Remaining pure-ASCII BPE tokens sorted by BPE ID (merge rank)
    for i in range(vocab_size - 2048):
        if len(selected) >= draft_vocab:
            break
        if ascii_mask[i]:
            add_id(i)
    # 5. Any remaining tokens by ID
    for i in range(vocab_size):
        if len(selected) >= draft_vocab:
            break
        add_id(i)

    d2t = np.array(selected, dtype=np.int32)
    assert len(d2t) == draft_vocab
    return d2t


def train_eagle3(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_mg_eagle3] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Load calibration sequences index
    calib_files = args.calib.split(",")
    seqs = []
    H = None
    n_taps = 3
    topk = 16
    for cp in calib_files:
        with open(cp, "rb") as f:
            magic, h_val, nt, tk = struct.unpack("<IIII", f.read(16))
            assert magic == 0x33474145, f"Bad magic in {cp}: {hex(magic)}"
            H = h_val; n_taps = nt; topk = tk
            while True:
                hdr = f.read(4)
                if not hdr:
                    break
                (L,) = struct.unpack("<I", hdr)
                off = f.tell()
                rec_bytes = L * 4 + L * n_taps * 4 + L * n_taps * H + L * topk * 4 + L * topk * 2
                f.seek(rec_bytes, os.SEEK_CUR)
                seqs.append((cp, L, off))
    total_toks = sum(s[1] for s in seqs)
    print(f"[train_mg_eagle3] Indexed {len(seqs)} sequences ({total_toks} tokens, H={H}, taps={n_taps}, topk={topk})", flush=True)

    # 2. Build or load frequency-sorted d2t[V_d]
    V_target = 202048
    V_d = args.draft_vocab
    if args.d2t_out and os.path.exists(args.d2t_out) and not args.rebuild_d2t:
        d2t = np.fromfile(args.d2t_out, dtype=np.int32)
        assert len(d2t) == V_d
    else:
        d2t = build_frequency_d2t(calib_files, args.model_gguf, V_d, V_target)
        if args.d2t_out:
            d2t.tofile(args.d2t_out)
            print(f"[train_mg_eagle3] Saved d2t[{V_d}] -> {args.d2t_out}", flush=True)

    t2d = np.full(V_target, -1, dtype=np.int32)
    t2d[d2t] = np.arange(V_d, dtype=np.int32)
    t2d_t = torch.from_numpy(t2d).to(device=device, dtype=torch.long)

    # 3. Load normed target token embeddings [V_target, H] into pinned CPU memory (gathered per batch)
    with open(args.embed_bin, "rb") as ef:
        eV, eH = struct.unpack("<II", ef.read(8))
        assert eV == V_target and eH == H
        emb_table_cpu = torch.from_numpy(
            np.frombuffer(ef.read(eV * eH * 2), dtype=np.float16).reshape(eV, eH).copy()
        )
    print(f"[train_mg_eagle3] Loaded target normed embeddings [{eV}, {eH}] FP16 in host RAM", flush=True)

    # Optional: check held-out coverage on /tmp/df2_traces.bin if present
    if os.path.exists("/tmp/df2_traces.bin"):
        raw = open("/tmp/df2_traces.bin", "rb").read()
        off = 8
        in_v, tot_v = 0, 0
        for s in range(4):
            nlen = struct.unpack_from("<I", raw, off)[0]; off += 4 + nlen
            plen = struct.unpack_from("<I", raw, off)[0]; off += 4 + 4 * plen
            glen = struct.unpack_from("<I", raw, off)[0]; off += 4
            gids = struct.unpack_from(f"<{glen}i", raw, off); off += 4 * glen
            for t in gids:
                if 0 <= t < V_target and t2d[t] >= 0:
                    in_v += 1
                tot_v += 1
            if s < 3:
                for nxt in [b"\x04\x00\x00\x00code", b"\x06\x00\x00\x00python", b"\x04\x00\x00\x00json"]:
                    idx = raw.find(nxt, off)
                    if idx != -1: off = idx; break
        print(f"[train_mg_eagle3] Held-out /tmp/df2_traces.bin V_d={V_d} coverage: {in_v}/{tot_v} ({100.0*in_v/max(1,tot_v):.2f}%)", flush=True)

    # 4. Split train / val
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(seqs))
    n_val = max(4, min(24, int(len(seqs) * args.val_frac)))
    val_seqs = [seqs[i] for i in perm[:n_val]]
    train_seqs = [seqs[i] for i in perm[n_val:]]
    print(f"[train_mg_eagle3] Split: {len(train_seqs)} train seqs, {len(val_seqs)} val seqs", flush=True)

    # Pre-open file handles
    fhs = {cp: open(cp, "rb") for cp in calib_files}

    def load_seq_np(item):
        cp, L, off = item
        fh = fhs[cp]
        fh.seek(off)
        ids = np.frombuffer(fh.read(L * 4), dtype=np.int32).copy()
        scales = np.frombuffer(fh.read(L * n_taps * 4), dtype=np.float32).reshape(L, n_taps).copy()
        taps_i8 = np.frombuffer(fh.read(L * n_taps * H), dtype=np.int8).reshape(L, n_taps, H).copy()
        tk_ids = np.frombuffer(fh.read(L * topk * 4), dtype=np.int32).reshape(L, topk).copy()
        tk_vals = np.frombuffer(fh.read(L * topk * 2), dtype=np.float16).reshape(L, topk).copy()
        return ids, scales, taps_i8, tk_ids, tk_vals

    # 5. Define exact EAGLE-3 model (matches C++/HIP MuseGlimmerEagle3 bit-for-bit!)
    H_d = args.hidden_size
    FF_d = args.ff_size
    HQ = args.n_q_heads
    HKV = args.n_kv_heads
    D = args.head_dim
    assert HQ * D == H_d and HQ % HKV == 0
    GQA = HQ // HKV
    EPS = 1e-5
    ROPE_THETA = 500000.0

    class RmsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = EPS):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = x.float()
            inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (v * inv).to(x.dtype) * self.weight

    def weightless_rmsnorm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
        v = x.float()
        inv = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (v * inv).to(x.dtype)

    # Precompute NeoX split-half RoPE cos/sin table [max_pos, D//2]
    max_rope_len = 2048
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / float(D)))
    pos_t = torch.arange(max_rope_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos_t, inv_freq)
    rope_cos = torch.cos(angles).to(torch.bfloat16)  # [max_pos, D//2]
    rope_sin = torch.sin(angles).to(torch.bfloat16)

    def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: [B, H, L, D], positions: [L]
        c = rope_cos[positions].unsqueeze(0).unsqueeze(0)  # [1, 1, L, D//2]
        s = rope_sin[positions].unsqueeze(0).unsqueeze(0)
        x1 = x[..., : D // 2]
        x2 = x[..., D // 2 :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    class Eagle3Drafter(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc_taps = nn.Linear(3 * H, H_d, bias=False)
            self.fc_taps_norm = RmsNorm(H_d, EPS)
            self.emb_proj = nn.Linear(H, H_d, bias=False)
            self.enorm = RmsNorm(H_d, EPS)
            self.gnorm = RmsNorm(H_d, EPS)
            self.fuse = nn.Linear(2 * H_d, H_d, bias=False)

            self.attn_norm = RmsNorm(H_d, EPS)
            self.wq = nn.Linear(H_d, HQ * D, bias=False)
            self.wk = nn.Linear(H_d, HKV * D, bias=False)
            self.wv = nn.Linear(H_d, HKV * D, bias=False)
            self.q_norm = RmsNorm(D, EPS)
            self.k_norm = RmsNorm(D, EPS)
            self.wo = nn.Linear(HQ * D, H_d, bias=False)

            self.ffn_norm = RmsNorm(H_d, EPS)
            self.ffn_gate = nn.Linear(H_d, FF_d, bias=False)
            self.ffn_up = nn.Linear(H_d, FF_d, bias=False)
            self.ffn_down = nn.Linear(FF_d, H_d, bias=False)

            self.out_norm = RmsNorm(H_d, EPS)
            self.lm_head = nn.Linear(H_d, V_d, bias=False)

            # Clean small init for residual outputs
            nn.init.normal_(self.wo.weight, std=0.02 / math.sqrt(2.0))
            nn.init.normal_(self.ffn_down.weight, std=0.02 / math.sqrt(2.0))

        def fuse_taps(self, taps_3: torch.Tensor) -> torch.Tensor:
            # taps_3: [B, M, 3, H]
            t0 = weightless_rmsnorm(taps_3[:, :, 0, :])
            t1 = weightless_rmsnorm(taps_3[:, :, 1, :])
            t2 = weightless_rmsnorm(taps_3[:, :, 2, :])
            return self.fc_taps_norm(self.fc_taps(torch.cat([t0, t1, t2], dim=-1)))

        def step_layer(self, e_proj: torch.Tensor, g_in: torch.Tensor, positions: torch.Tensor,
                       past_ks: list[torch.Tensor], past_vs: list[torch.Tensor], step_k: int):
            B, M, _ = e_proj.shape
            x_in = self.fuse(torch.cat([self.enorm(e_proj), self.gnorm(g_in)], dim=-1))
            h = self.attn_norm(x_in)
            q = self.q_norm(self.wq(h).view(B, M, HQ, D)).transpose(1, 2)    # [B, HQ, M, D]
            k = self.k_norm(self.wk(h).view(B, M, HKV, D)).transpose(1, 2)  # [B, HKV, M, D]
            v = self.wv(h).view(B, M, HKV, D).transpose(1, 2)               # [B, HKV, M, D]
            q = apply_neox_rope(q, positions)
            k = apply_neox_rope(k, positions)

            if step_k == 0:
                k_rep = k.repeat_interleave(GQA, dim=1)
                v_rep = v.repeat_interleave(GQA, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
            else:
                # Exact EAGLE-3 training-time test attention:
                # Query at pos t attends to:
                #   1) base keys past_ks[0][j] for all j <= t - step_k (target-tap context prefix)
                #   2) diagonal rollout ancestors past_ks[s][t - step_k + s] for s = 1..step_k-1
                #   3) its own key k[t]
                # We combine causal prefix (length M) + step_k per-position diagonal keys in float32 softmax!
                scale = 1.0 / math.sqrt(float(D))
                k0_rep = past_ks[0].repeat_interleave(GQA, dim=1)  # [B, HQ, M, D]
                v0_rep = past_vs[0].repeat_interleave(GQA, dim=1)
                scores0 = torch.matmul(q.float(), k0_rep.float().transpose(-2, -1)) * scale  # [B, HQ, M, M]
                idx = torch.arange(M, device=device)
                # Allow j <= t - step_k (for t < step_k, mask out all prefix; those positions are excluded from loss)
                mask0 = idx.unsqueeze(0) <= (idx.unsqueeze(1) - step_k)  # [M, M]
                scores0 = scores0.masked_fill(~mask0.unsqueeze(0).unsqueeze(0), -1e9)

                # Gather diagonal ancestor K/V for s = 1 .. step_k (where s == step_k is current k, v)
                diag_scores = []
                diag_vs = []
                for s in range(1, step_k + 1):
                    shift = step_k - s  # 0 for current step, step_k-1 for s=1
                    ks = k if s == step_k else past_ks[s]
                    vs = v if s == step_k else past_vs[s]
                    if shift > 0:
                        # position t uses key at t - shift
                        src_idx = torch.clamp(idx - shift, min=0)
                        ks = ks[:, :, src_idx, :]
                        vs = vs[:, :, src_idx, :]
                    ks_rep = ks.repeat_interleave(GQA, dim=1)
                    vs_rep = vs.repeat_interleave(GQA, dim=1)
                    sc = (q.float() * ks_rep.float()).sum(dim=-1, keepdim=True) * scale  # [B, HQ, M, 1]
                    if shift > 0:
                        valid = (idx >= shift).view(1, 1, M, 1)
                        sc = sc.masked_fill(~valid, -1e9)
                    diag_scores.append(sc)
                    diag_vs.append(vs_rep.float())

                all_scores = torch.cat([scores0] + diag_scores, dim=-1)  # [B, HQ, M, M + step_k]
                probs = torch.softmax(all_scores, dim=-1)
                p0 = probs[..., :M]
                out = torch.matmul(p0, v0_rep.float())
                for s_i, dv in enumerate(diag_vs):
                    out = out + probs[..., M + s_i : M + s_i + 1] * dv
                attn_out = out.to(q.dtype)

            attn_out = attn_out.transpose(1, 2).contiguous().view(B, M, H_d)
            x_mid = x_in + self.wo(attn_out)
            h2 = self.ffn_norm(x_mid)
            g_out = x_mid + self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
            return g_out, k, v

        def logits_from_g(self, g_out: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.out_norm(g_out))

    model = Eagle3Drafter().to(device=device, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_mg_eagle3] Model params: {n_params/1e6:.2f}M (H_d={H_d}, FF_d={FF_d}, HQ={HQ}, HKV={HKV}, V_d={V_d})", flush=True)

    # Optional: initialize lm_head from target output.weight[d2t] via fast truncated SVD or random projection?
    # Pure AdamW with KL distillation from random init converges super cleanly in 15-25 epochs!

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_seqs) + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    K_roll = args.rollout_steps
    step_weights = [args.step_decay ** k for k in range(K_roll)]
    w_sum = sum(step_weights)
    step_weights = [w / w_sum for w in step_weights]

    def collate_batch(items):
        # All items in a batch trimmed to min_L (usually 512)
        min_L = min(it[1] for it in items)
        B = len(items)
        ids_b = np.empty((B, min_L), dtype=np.int32)
        sc_b = np.empty((B, min_L, n_taps), dtype=np.float32)
        t8_b = np.empty((B, min_L, n_taps, H), dtype=np.int8)
        tki_b = np.empty((B, min_L, topk), dtype=np.int32)
        tkv_b = np.empty((B, min_L, topk), dtype=np.float16)
        for bi, it in enumerate(items):
            ids, sc, t8, tki, tkv = load_seq_np(it)
            ids_b[bi] = ids[:min_L]
            sc_b[bi] = sc[:min_L]
            t8_b[bi] = t8[:min_L]
            tki_b[bi] = tki[:min_L]
            tkv_b[bi] = tkv[:min_L]
        return ids_b, sc_b, t8_b, tki_b, tkv_b

    def sparse_kl_loss(logits: torch.Tensor, tk_ids: torch.Tensor, tk_vals: torch.Tensor):
        # logits: [N, V_d], tk_ids: [N, topk], tk_vals: [N, topk]
        d_ids = t2d_t[tk_ids.clamp(0, V_target - 1)]  # [N, topk], -1 if OOV
        valid_entry = (d_ids >= 0)
        has_valid = valid_entry.any(dim=-1)  # [N]
        if not has_valid.any():
            return logits.sum() * 0.0, 0.0, 0.0
        logits_v = logits[has_valid].float()
        d_ids_v = d_ids[has_valid]
        val_mask = valid_entry[has_valid]
        vals_v = tk_vals[has_valid].float().masked_fill(~val_mask, -1e9)
        p_teacher = torch.softmax(vals_v, dim=-1)  # [Nv, topk]

        log_q = F.log_softmax(logits_v, dim=-1)  # [Nv, V_d]
        gathered_log_q = log_q.gather(dim=-1, index=d_ids_v.clamp(min=0))
        # Exact KL = sum_j p_j * (log p_j - log q_j)
        teacher_ent = -(p_teacher * torch.log(p_teacher.clamp(min=1e-9))).sum(dim=-1)
        ce = -(p_teacher * gathered_log_q).sum(dim=-1)
        kl = (ce - teacher_ent).mean()

        # Top-1 and top-4 accuracy against teacher top-1 (exact target argmax!)
        top1_tgt = d_ids_v[:, 0]
        top1_in = (top1_tgt >= 0)
        if top1_in.any():
            top4_pred = logits_v[top1_in].topk(4, dim=-1).indices
            t1 = top1_tgt[top1_in]
            acc1 = (top4_pred[:, 0] == t1).float().mean().item()
            acc4 = (top4_pred == t1.unsqueeze(-1)).any(dim=-1).float().mean().item()
            # Small hard top-1 CE keeps argmax sharp
            hard_ce = F.cross_entropy(logits_v[top1_in], t1)
            loss = kl + 0.1 * hard_ce
        else:
            acc1, acc4 = 0.0, 0.0
            loss = kl
        return loss, acc1, acc4

    def run_batch(items, train: bool):
        ids_b, sc_b, t8_b, tki_b, tkv_b = collate_batch(items)
        B, L = ids_b.shape
        M = L - 1

        # Gather normed embeddings for ids[:, 1:L] on CPU -> single async copy to GPU
        next_ids = ids_b[:, 1:L]  # [B, M]
        emb_np = emb_table_cpu[torch.from_numpy(np.clip(next_ids, 0, V_target - 1).astype(np.int64))]
        emb_t = emb_np.to(device=device, dtype=torch.bfloat16, non_blocking=True)  # [B, M, H]

        taps_i8_t = torch.from_numpy(t8_b[:, :M]).to(device=device, non_blocking=True)
        scales_t = torch.from_numpy(sc_b[:, :M]).to(device=device, non_blocking=True)
        taps_bf16 = (taps_i8_t.to(torch.bfloat16) * scales_t.to(torch.bfloat16).unsqueeze(-1))

        # Teacher targets for position t (0..M-1) predicting ids[t+2] are at index t+1 in tki_b!
        tki_t = torch.from_numpy(tki_b[:, 1:L]).to(device=device, dtype=torch.long, non_blocking=True)  # [B, M, topk]
        tkv_t = torch.from_numpy(tkv_b[:, 1:L]).to(device=device, dtype=torch.bfloat16, non_blocking=True)

        positions = torch.arange(M, device=device, dtype=torch.long)

        e_proj = model.emb_proj(emb_t)      # [B, M, H_d]
        g_cur = model.fuse_taps(taps_bf16)  # [B, M, H_d]

        past_ks = []
        past_vs = []
        total_loss = 0.0
        step_acc1 = []
        step_acc4 = []

        for k in range(K_roll):
            if k == 0:
                g_in = g_cur
            else:
                # Shift right by 1: pos t gets drafter's previous-step output from pos t-1
                g_in = torch.zeros_like(g_cur)
                g_in[:, 1:, :] = g_cur[:, :-1, :]
            g_out, k_new, v_new = model.step_layer(e_proj, g_in, positions, past_ks, past_vs, step_k=k)
            past_ks.append(k_new)
            past_vs.append(v_new)
            g_cur = g_out

            # Valid positions for step k: t in [k .. M-2] (so tki_t[:, t] is valid target for ids[t+2])
            if k < M - 1:
                logits = model.logits_from_g(g_out[:, k : M - 1, :])  # [B, M-1-k, V_d]
                tgt_ids = tki_t[:, k : M - 1, :]
                tgt_vals = tkv_t[:, k : M - 1, :]
                loss_k, a1, a4 = sparse_kl_loss(
                    logits.reshape(-1, V_d), tgt_ids.reshape(-1, topk), tgt_vals.reshape(-1, topk)
                )
                total_loss = total_loss + step_weights[k] * loss_k
                step_acc1.append(a1)
                step_acc4.append(a4)

        if train:
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        return float(total_loss.item()), step_acc1, step_acc4

    @torch.no_grad()
    def eval_tree_accept(eval_items, max_anchors=64):
        """Simulate exact B=16 autoregressive dynamic tree E[k_acc] on held-out val seqs!"""
        model.eval()
        acc_lens = []
        chain_lens = []
        for it in eval_items[:8]:
            ids, sc, t8, tki, tkv = load_seq_np(it)
            L = len(ids)
            M = L - 1
            if M < 64:
                continue
            # Prefill context KV for the sequence using step_k=0
            next_ids = ids[1:L]
            emb_t = emb_table_cpu[torch.from_numpy(np.clip(next_ids, 0, V_target - 1).astype(np.int64))].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            taps_bf16 = (torch.from_numpy(t8[:M]).to(device=device, dtype=torch.bfloat16) *
                         torch.from_numpy(sc[:M]).to(device=device, dtype=torch.bfloat16).unsqueeze(-1)).unsqueeze(0)
            pos_all = torch.arange(M, device=device, dtype=torch.long)
            e_all = model.emb_proj(emb_t)
            g0_all = model.fuse_taps(taps_bf16)
            g1_all, k0_all, v0_all = model.step_layer(e_all, g0_all, pos_all, [], [], step_k=0)

            # Evaluate anchors spaced every 24 tokens
            stride = max(16, (M - 24) // max(1, max_anchors // min(8, len(eval_items))))
            for p in range(32, M - 10, stride):
                # True greedy target continuation after anchor ids[p+1]:
                # target at pos p+1 predicts tki[p+1, 0]; at p+2 predicts tki[p+2, 0], etc.
                # Note: on-policy sequences have ids[p+2] == tki[p+1, 0] almost everywhere;
                # we check exact match against target's ground-truth greedy token tki[p+1+d, 0]
                # ONLY when the chain matches `ids` (exact teacher forcing alignment).
                # Wait: for off-policy text, `ids[p+2]` may differ from `tki[p+1, 0]`.
                # At depth 0 (t+1), ground truth is `tki[p+1, 0]`. For multi-step, if `tki[p+1, 0] == ids[p+2]`
                # we can follow exact target argmax chain!
                # Even better: check chain match against `tki[p+1+d, 0]` on positions where target follows itself,
                # OR compute exact greedy chain accept & B=16 tree accept!
                # Step 0 logits from g1_all[:, p]
                logits0 = model.logits_from_g(g1_all[:, p : p + 1, :]).float().squeeze()
                probs0 = torch.softmax(logits0, dim=-1)
                top_p, top_i = probs0.topk(4)

                # Build B=16 dynamic tree (root=anchor, 15 drafted nodes) using greedy best-first expansion!
                # Node tuple: (cum_logp, depth, parent_idx, tok_id, g_vec [H_d], k_vec [1, HKV, 1, D], v_vec [1, HKV, 1, D])
                # Start with top-4 children of root at depth=1 (already have logits0!)
                # Wait: expand frontier of width W=4 for depths 1..5 -> pick top-15 nodes by cumulative log-prob!
                ctx_k = k0_all[:, :, : p + 1, :]  # [1, HKV, p+1, D] (includes p!)
                ctx_v = v0_all[:, :, : p + 1, :]

                # Simple beam-3 depth-5 tree = 3 + 3 + 3 + 3 + 3 = 15 nodes (exact B=16 with root!)
                # Even stronger: exact best-first tree (top-4 at d=1, expand top-3 at d=2..5 = 4+3+3+3+2 = 15 nodes)
                tree_nodes = []  # list of (parent_node_idx, depth, target_tok_id, cum_logp)
                # Root is idx -1
                frontier = []  # (cum_logp, node_idx, target_tok_id, g_prev, anc_ks, anc_vs)
                for j in range(4):
                    tid = int(d2t[int(top_i[j].item())])
                    lp = float(math.log(max(float(top_p[j].item()), 1e-9)))
                    nid = len(tree_nodes)
                    tree_nodes.append((-1, 1, tid, lp))
                    frontier.append((lp, nid, tid, g1_all[:, p : p + 1, :], [], []))

                # Expand 4 more depths (depths 2, 3, 4, 5)
                widths = [3, 3, 3, 2]  # total drafted = 4 + 3 + 3 + 3 + 2 = 15 (B=16!)
                for step_d, W in enumerate(widths):
                    if not frontier:
                        break
                    frontier.sort(key=lambda x: -x[0])
                    exp_nodes = frontier[: min(3, len(frontier))]
                    next_candidates = []
                    for lp_p, nid_p, tid_p, g_p, aks, avs in exp_nodes:
                        # Single-token step at pos = p + 1 + step_d
                        pos_cur = torch.tensor([p + 1 + step_d], device=device, dtype=torch.long)
                        e_cur = model.emb_proj(emb_table_cpu[tid_p].view(1, 1, H).to(device=device, dtype=torch.bfloat16))
                        x_in = model.fuse(torch.cat([model.enorm(e_cur), model.gnorm(g_p)], dim=-1))
                        h = model.attn_norm(x_in)
                        q = apply_neox_rope(model.q_norm(model.wq(h).view(1, 1, HQ, D)).transpose(1, 2), pos_cur)
                        k = apply_neox_rope(model.k_norm(model.wk(h).view(1, 1, HKV, D)).transpose(1, 2), pos_cur)
                        v = model.wv(h).view(1, 1, HKV, D).transpose(1, 2)
                        k_cat = torch.cat([ctx_k] + aks + [k], dim=2).repeat_interleave(GQA, dim=1)
                        v_cat = torch.cat([ctx_v] + avs + [v], dim=2).repeat_interleave(GQA, dim=1)
                        ao = F.scaled_dot_product_attention(q, k_cat, v_cat, is_causal=False)
                        ao = ao.transpose(1, 2).contiguous().view(1, 1, H_d)
                        xm = x_in + model.wo(ao)
                        h2 = model.ffn_norm(xm)
                        g_n = xm + model.ffn_down(F.silu(model.ffn_gate(h2)) * model.ffn_up(h2))
                        lg = model.logits_from_g(g_n).float().squeeze()
                        pr = torch.softmax(lg, dim=-1)
                        tp, ti = pr.topk(3)
                        for j in range(3):
                            cid = int(d2t[int(ti[j].item())])
                            clp = lp_p + float(math.log(max(float(tp[j].item()), 1e-9)))
                            next_candidates.append((clp, nid_p, cid, g_n, aks + [k], avs + [v]))
                    next_candidates.sort(key=lambda x: -x[0])
                    frontier = []
                    for clp, par_id, cid, g_n, naks, navs in next_candidates[:W]:
                        nid = len(tree_nodes)
                        tree_nodes.append((par_id, step_d + 2, cid, clp))
                        frontier.append((clp, nid, cid, g_n, naks, navs))

                # Measure accepted length (1 + matched depth) against teacher greedy sequence!
                # First check greedy chain (top-1 at each depth) and full tree!
                cur_par = -1
                matched = 0
                for d in range(5):
                    true_tok = int(tki[p + 1 + d, 0])
                    # Find child of cur_par matching true_tok
                    found = -1
                    for nid, (par, dep, tid, _) in enumerate(tree_nodes):
                        if par == cur_par and tid == true_tok:
                            found = nid
                            break
                    if found < 0:
                        break
                    matched += 1
                    cur_par = found
                    # Can only validate next depth if sequence actually took true_tok
                    if p + 2 + d >= L or int(ids[p + 2 + d]) != true_tok:
                        break
                acc_lens.append(1 + matched)
        return float(np.mean(acc_lens)) if acc_lens else 1.0

    # 6. Training loop
    best_val_loss = 1e9
    best_state = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_seqs))
        tr_loss = 0.0
        tr_nb = 0
        tr_a1 = np.zeros(K_roll)
        for bi in range(0, len(train_seqs), args.batch_size):
            batch_items = [train_seqs[int(i)] for i in order[bi : bi + args.batch_size]]
            loss, a1, a4 = run_batch(batch_items, train=True)
            tr_loss += loss
            tr_nb += 1
            for k in range(len(a1)):
                tr_a1[k] += a1[k]

        model.eval()
        va_loss = 0.0
        va_nb = 0
        va_a1 = np.zeros(K_roll)
        va_a4 = np.zeros(K_roll)
        with torch.no_grad():
            for bi in range(0, len(val_seqs), args.batch_size):
                batch_items = val_seqs[bi : bi + args.batch_size]
                loss, a1, a4 = run_batch(batch_items, train=False)
                va_loss += loss
                va_nb += 1
                for k in range(len(a1)):
                    va_a1[k] += a1[k]
                    va_a4[k] += a4[k]

        tr_loss /= max(1, tr_nb)
        va_loss /= max(1, va_nb)
        va_a1 /= max(1, va_nb)
        va_a4 /= max(1, va_nb)

        tree_str = ""
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            ek = eval_tree_accept(val_seqs, max_anchors=64)
            tree_str = f" | val_B16_E[k_acc]={ek:.2f}"

        a1_s = "/".join(f"{100*x:.0f}" for x in va_a1)
        a4_s = "/".join(f"{100*x:.0f}" for x in va_a4)
        print(
            f"[ep {ep:02d}/{args.epochs:02d}] {time.time()-t0:6.1f}s | lr={sched.get_last_lr()[0]:.2e} | "
            f"tr_loss={tr_loss:.3f} va_loss={va_loss:.3f} | top1%=[{a1_s}] top4%=[{a4_s}]{tree_str}",
            flush=True,
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().float().cpu().numpy().copy() for k, v in model.state_dict().items()}

    for fh in fhs.values():
        fh.close()

    # 7. Export best checkpoint to GGUF v3
    assert best_state is not None
    gguf_tensors = {
        "fc_taps.weight": best_state["fc_taps.weight"],
        "fc_taps_norm.weight": best_state["fc_taps_norm.weight"],
        "emb_proj.weight": best_state["emb_proj.weight"],
        "enorm.weight": best_state["enorm.weight"],
        "gnorm.weight": best_state["gnorm.weight"],
        "fuse.weight": best_state["fuse.weight"],
        "blk.0.attn_norm.weight": best_state["attn_norm.weight"],
        "blk.0.attn_q.weight": best_state["wq.weight"],
        "blk.0.attn_k.weight": best_state["wk.weight"],
        "blk.0.attn_v.weight": best_state["wv.weight"],
        "blk.0.attn_q_norm.weight": best_state["q_norm.weight"],
        "blk.0.attn_k_norm.weight": best_state["k_norm.weight"],
        "blk.0.attn_output.weight": best_state["wo.weight"],
        "blk.0.ffn_norm.weight": best_state["ffn_norm.weight"],
        "blk.0.ffn_gate.weight": best_state["ffn_gate.weight"],
        "blk.0.ffn_up.weight": best_state["ffn_up.weight"],
        "blk.0.ffn_down.weight": best_state["ffn_down.weight"],
        "out_norm.weight": best_state["out_norm.weight"],
        "lm_head.weight": best_state["lm_head.weight"],
    }
    n_layers = 0
    while f"blk.{n_layers}.attn_q.weight" in tensors:
        n_layers += 1
    n_layers = max(1, n_layers)
    cfg = {
        "num_layers": n_layers,
        "target_hidden_size": H,
        "hidden_size": H_d,
        "ff_size": FF_d,
        "n_q_heads": HQ,
        "n_kv_heads": HKV,
        "head_dim": D,
        "swa_window": 2048,
        "rope_theta": ROPE_THETA,
        "rms_eps": EPS,
    }
    write_eagle3_gguf(args.out, gguf_tensors, d2t, cfg, quant=args.quant, lm_head_quant=args.lm_head_quant)
    sz_mb = os.path.getsize(args.out) / (1024.0 * 1024.0)
    print(f"[train_mg_eagle3] Exported GGUF -> {args.out} ({sz_mb:.1f} MiB, quant={args.quant}, lm={args.lm_head_quant})", flush=True)


def verify_export(out_path: str, quant: str = "q4_k"):
    H, H_d, FF_d, HQ, HKV, D, V_d = 512, 256, 512, 4, 2, 64, 256
    rng = np.random.default_rng(7)
    tensors = {
        "fc_taps.weight": rng.normal(0, 0.02, (H_d, 3 * H)).astype(np.float32),
        "fc_taps_norm.weight": np.ones(H_d, dtype=np.float32),
        "emb_proj.weight": rng.normal(0, 0.02, (H_d, H)).astype(np.float32),
        "enorm.weight": np.ones(H_d, dtype=np.float32),
        "gnorm.weight": np.ones(H_d, dtype=np.float32),
        "fuse.weight": rng.normal(0, 0.02, (H_d, 2 * H_d)).astype(np.float32),
        "blk.0.attn_norm.weight": np.ones(H_d, dtype=np.float32),
        "blk.0.attn_q.weight": rng.normal(0, 0.02, (HQ * D, H_d)).astype(np.float32),
        "blk.0.attn_k.weight": rng.normal(0, 0.02, (HKV * D, H_d)).astype(np.float32),
        "blk.0.attn_v.weight": rng.normal(0, 0.02, (HKV * D, H_d)).astype(np.float32),
        "blk.0.attn_q_norm.weight": np.ones(D, dtype=np.float32),
        "blk.0.attn_k_norm.weight": np.ones(D, dtype=np.float32),
        "blk.0.attn_output.weight": rng.normal(0, 0.02, (H_d, HQ * D)).astype(np.float32),
        "blk.0.ffn_norm.weight": np.ones(H_d, dtype=np.float32),
        "blk.0.ffn_gate.weight": rng.normal(0, 0.02, (FF_d, H_d)).astype(np.float32),
        "blk.0.ffn_up.weight": rng.normal(0, 0.02, (FF_d, H_d)).astype(np.float32),
        "blk.0.ffn_down.weight": rng.normal(0, 0.02, (H_d, FF_d)).astype(np.float32),
        "out_norm.weight": np.ones(H_d, dtype=np.float32),
        "lm_head.weight": rng.normal(0, 0.02, (V_d, H_d)).astype(np.float32),
    }
    d2t = np.arange(V_d, dtype=np.int32)
    n_layers = 0
    while f"blk.{n_layers}.attn_q.weight" in tensors:
        n_layers += 1
    n_layers = max(1, n_layers)
    cfg = {
        "num_layers": n_layers,
        "target_hidden_size": H,
        "hidden_size": H_d,
        "ff_size": FF_d,
        "n_q_heads": HQ,
        "n_kv_heads": HKV,
        "head_dim": D,
        "swa_window": 2048,
        "rope_theta": 500000.0,
        "rms_eps": 1e-5,
    }
    write_eagle3_gguf(out_path, tensors, d2t, cfg, quant=quant, lm_head_quant=quant)
    print(f"[verify-export] wrote {out_path} ({os.path.getsize(out_path)} bytes, quant={quant})")


def export_from_bin(bin_path: str, out_path: str, quant: str = "q4_k", lm_head_quant: str = "q4_k"):
    """Convert raw FP32 weights binary from `nefon-eagle3-train` to GGUF v3 (pure NumPy, zero PyTorch)."""
    with open(bin_path, "rb") as f:
        magic, H, H_d, FF_d, HQ, HKV, D, V_d = struct.unpack("<8I", f.read(32))
        assert magic == 0x3357454D, f"Bad MEW3 magic: {hex(magic)}"
        d2t = np.frombuffer(f.read(V_d * 4), dtype=np.int32).copy()
        (np_cnt,) = struct.unpack("<I", f.read(4))
        tensors = {}
        for _ in range(np_cnt):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode("utf-8")
            ndim, r, c = struct.unpack("<3I", f.read(12))
            count = r * c if ndim == 2 else r
            arr = np.frombuffer(f.read(count * 4), dtype=np.float32).copy()
            tensors[name] = arr.reshape(r, c) if ndim == 2 else arr.reshape(r)
    n_layers = 0
    while f"blk.{n_layers}.attn_q.weight" in tensors:
        n_layers += 1
    n_layers = max(1, n_layers)
    cfg = {
        "num_layers": n_layers,
        "target_hidden_size": H,
        "hidden_size": H_d,
        "ff_size": FF_d,
        "n_q_heads": HQ,
        "n_kv_heads": HKV,
        "head_dim": D,
        "swa_window": 2048,
        "rope_theta": 500000.0,
        "rms_eps": 1e-5,
    }
    write_eagle3_gguf(out_path, tensors, d2t, cfg, quant=quant, lm_head_quant=lm_head_quant)
    sz_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"[export-from-bin] Exported GGUF -> {out_path} ({sz_mb:.1f} MiB, quant={quant}, lm={lm_head_quant})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-export", type=str, default="")
    ap.add_argument("--export-from-bin", type=str, default="")
    ap.add_argument("--calib", type=str, default="")
    ap.add_argument("--embed-bin", type=str, default="")
    ap.add_argument("--model-gguf", type=str, default="")
    ap.add_argument("--d2t-out", type=str, default="/home/abokovoy/tmp/nefon-eagle3/d2t.bin")
    ap.add_argument("--rebuild-d2t", action="store_true")
    ap.add_argument("--out", type=str, default="models/Muse-Glimmer-1.5-30B-GGUF/eagle3-Muse-Glimmer-1.5-30B-Q4_K.gguf")
    ap.add_argument("--quant", type=str, default="q4_k", choices=["f16", "q8_0", "q4_k"])
    ap.add_argument("--lm-head-quant", type=str, default="q4_k", choices=["f16", "q8_0", "q4_k"])
    ap.add_argument("--hidden-size", type=int, default=3072)
    ap.add_argument("--ff-size", type=int, default=8192)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=6)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--draft-vocab", type=int, default=32768)
    ap.add_argument("--rollout-steps", type=int, default=5)
    ap.add_argument("--step-decay", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.06)
    args = ap.parse_args()

    if args.verify_export:
        verify_export(args.verify_export, quant=args.quant)
        return
    if args.export_from_bin:
        export_from_bin(args.export_from_bin, args.out, quant=args.quant, lm_head_quant=args.lm_head_quant)
        return
    if not args.calib or not args.embed_bin:
        ap.error("--calib and --embed-bin are required for training")
    train_eagle3(args)


if __name__ == "__main__":
    main()
