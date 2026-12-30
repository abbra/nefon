#!/usr/bin/env python3
"""Standalone EXL3 MTP sidecar converter, extractor, and validator for Nefon.

Produces a self-contained ~432 MiB EXL3 4bpw `mul1` safetensors sidecar containing
all 3,131 `mtp.*` tensors for Qwen4-35B-A3B, loadable via:

    nefon-serve --model <any_exl3_dir> --mtp-model <qwen4_mtp_exl3_4bpw.safetensors>

Three modes:
  1. Extract from an EXL3 checkpoint that already bundles `mtp.*`:
       python tools/quantize_mtp_exl3.py \\
           --extract-from-exl3 /path/to/exl3_model \\
           --out qwen4_mtp_exl3_4bpw.safetensors --verify

  2. Quantize from a BF16/FP16 HuggingFace checkpoint (`1.72 GB -> ~432 MiB`):
       python tools/quantize_mtp_exl3.py \\
           --bf16-dir /path/to/hf_bf16_model \\
           --out qwen4_mtp_exl3_4bpw.safetensors \\
           --bpw 4 --beam 64 --device cuda:0 --verify

  3. Validate an existing MTP sidecar against Nefon's exact schema:
       python tools/quantize_mtp_exl3.py --verify qwen4_mtp_exl3_4bpw.safetensors

  4. Run built-in self-test (roundtrip WHT128 + mul1 4bpw encode/decode RMSE check):
       python tools/quantize_mtp_exl3.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXL3_MUL1_CONST_U32 = 0x83DCD12D
EXL3_MUL1_CONST_I32 = EXL3_MUL1_CONST_U32 - (1 << 32)  # -2082680531
EXL3_MCG_CONST_U32 = 0xCBAC1FED
EXL3_MCG_CONST_I32 = EXL3_MCG_CONST_U32 - (1 << 32)

# Exact Qwen4-35B-A3B MTP schema expected by nefon/csrc/runtime/model_weights.cu
MTP_NON_EXL3_WEIGHTS: Dict[str, Tuple[int, ...]] = {
    "mtp.pre_fc_norm_hidden.weight": (8192,),
    "mtp.pre_fc_norm_embedding.weight": (2048,),
    "mtp.hyper_connection_mixer.hc_norm.weight": (8192,),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (256, 8192),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (8192, 256),
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (4, 8192),
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (8192,),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (256, 8192),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (8192, 256),
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (4, 8192),
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (8192,),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (256, 8192),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (8192, 256),
    "mtp.layers.0.self_attn.q_norm.weight": (256,),
    "mtp.layers.0.self_attn.k_norm.weight": (256,),
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": (128,),
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": (128,),
    "mtp.layers.0.mlp.gate.weight": (256, 2048),
    "mtp.layers.0.mlp.shared_expert_gate.weight": (1, 2048),
}

# (in_features, out_features) matching Exl3Linear in model_weights.cu
def expected_exl3_linears(num_experts: int = 256) -> Dict[str, Tuple[int, int]]:
    mods: Dict[str, Tuple[int, int]] = {
        "mtp.fc_hidden": (2048, 2048),
        "mtp.fc_embedding": (2048, 2048),
        "mtp.layers.0.self_attn.q_proj": (2048, 8192),
        "mtp.layers.0.self_attn.k_proj": (2048, 512),
        "mtp.layers.0.self_attn.v_proj": (2048, 512),
        "mtp.layers.0.self_attn.o_proj": (4096, 2048),
        "mtp.layers.0.self_attn.indexer.index_qk_proj": (2048, 640),
        "mtp.layers.0.mlp.shared_expert.gate_proj": (2048, 512),
        "mtp.layers.0.mlp.shared_expert.up_proj": (2048, 512),
        "mtp.layers.0.mlp.shared_expert.down_proj": (512, 2048),
    }
    for e in range(num_experts):
        base = f"mtp.layers.0.mlp.experts.{e}"
        mods[f"{base}.gate_proj"] = (2048, 512)
        mods[f"{base}.up_proj"] = (2048, 512)
        mods[f"{base}.down_proj"] = (512, 2048)
    return mods


# ---------------------------------------------------------------------------
# Bit-exact EXL3 mul1 codebook + WHT-128 + 16x16 mma_a tile permutation
# Matches nefon/csrc/exl3_sm86/mcg_codebook.cuh and test_exl3_multi_bpw.cu.
# ---------------------------------------------------------------------------

def build_mul1_lut() -> np.ndarray:
    """Return float32[65536] bit-exact EXL3 mul1 codebook table."""
    states = np.arange(65536, dtype=np.uint32)
    x = (states * np.uint32(EXL3_MUL1_CONST_U32)) & np.uint32(0xFFFFFFFF)
    u = x.view(np.uint8).reshape(-1, 4).astype(np.uint32)
    s = (u.sum(axis=1) + np.uint32(0x6400)).astype(np.uint16)
    h = s.view(np.float16).astype(np.float32)
    ki = np.uint16(0x1EEE).view(np.float16).astype(np.float32)
    kb = np.uint16(0xC931).view(np.float16).astype(np.float32)
    return (h * ki + kb).astype(np.float32)


def build_wht128_matrix(device: torch.device) -> torch.Tensor:
    """Normalized orthogonal 128x128 Walsh-Hadamard matrix (H @ H == I)."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    return h / math.sqrt(128.0)


def build_tile_perm_256() -> Tuple[np.ndarray, np.ndarray]:
    """Return (k_idx[256], n_idx[256]) mapping trellis step t -> (k, n) in a 16x16 tile."""
    t = np.arange(256, dtype=np.int64)
    lane = t >> 3
    idx = t & 7
    n = (lane >> 2) + np.where((idx & 4) != 0, 8, 0)
    k = ((lane & 3) << 1) + np.where((idx & 2) != 0, 8, 0) + (idx & 1)
    return k, n


def wht128_rows(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal WHT-128 along the last dimension (must be divisible by 128)."""
    orig = x.shape
    return torch.matmul(x.reshape(*orig[:-1], orig[-1] // 128, 128), h128).reshape(orig)


def decode_exl3_linear_4bpw(
    trellis_i16: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    lut_t: Optional[torch.Tensor] = None,
    h128: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact Python/PyTorch dequantization of an EXL3 4bpw mul1 linear -> W_eff [out, in]."""
    dev = trellis_i16.device
    if lut_t is None:
        lut_t = torch.from_numpy(build_mul1_lut()).to(dev)
    if h128 is None:
        h128 = build_wht128_matrix(dev)

    kt, nt, words16 = trellis_i16.shape
    assert words16 == 64, f"Expected 4bpw trellis dim2=64, got {words16}"
    in_f, out_f = kt * 16, nt * 16

    # Reinterpret [kt, nt, 64] int16 little-endian -> [kt*nt, 32] uint32 -> [kt*nt, 256] nibbles MSB-first
    raw_u32 = trellis_i16.contiguous().cpu().numpy().view(np.uint32).reshape(kt * nt, 32)
    nibbles = np.empty((kt * nt, 256), dtype=np.int32)
    for j in range(8):
        shift = 28 - 4 * j
        nibbles[:, j::8] = (raw_u32 >> shift) & 0xF

    # Tail-biting 16-bit window: step t uses nibbles (t-3, t-2, t-1, t) mod 256
    n_m3 = np.roll(nibbles, 3, axis=1)
    n_m2 = np.roll(nibbles, 2, axis=1)
    n_m1 = np.roll(nibbles, 1, axis=1)
    states = (n_m3 << 12) | (n_m2 << 8) | (n_m1 << 4) | nibbles
    vals = lut_t[torch.from_numpy(states).to(dev, dtype=torch.long)]  # [T, 256]

    k_idx, n_idx = build_tile_perm_256()
    k_t = torch.from_numpy(k_idx).to(dev)
    n_t = torch.from_numpy(n_idx).to(dev)
    w_q = torch.empty((kt, nt, 16, 16), dtype=torch.float32, device=dev)
    w_q.view(kt * nt, 16, 16)[:, k_t, n_t] = vals
    # Reshape to [in_f, out_f]
    w_q = w_q.permute(0, 2, 1, 3).contiguous().reshape(in_f, out_f)

    # Effective weight W_eff^T = diag(suh) @ H128 @ W_q @ H128 @ diag(svh)
    w_rot = wht128_rows(w_q, h128)
    w_rot = wht128_rows(w_rot.t().contiguous(), h128).t().contiguous()
    w_eff_t = (suh.to(dev, dtype=torch.float32)[:, None] * w_rot) * svh.to(dev, dtype=torch.float32)[None, :]
    return w_eff_t.t().contiguous()  # [out_f, in_f]


def _pack_nibbles_4bpw_to_i16(nibbles: torch.Tensor, kt: int, nt: int) -> torch.Tensor:
    """Pack [kt*nt, 256] uint8/int32 nibbles (0..15) into [kt, nt, 64] int16 EXL3 trellis."""
    n = nibbles.detach().cpu().numpy().astype(np.uint32).reshape(kt * nt, 32, 8)
    u32 = (
        (n[:, :, 0] << 28)
        | (n[:, :, 1] << 24)
        | (n[:, :, 2] << 20)
        | (n[:, :, 3] << 16)
        | (n[:, :, 4] << 12)
        | (n[:, :, 5] << 8)
        | (n[:, :, 6] << 4)
        | n[:, :, 7]
    )
    i16 = u32.view(np.int16).reshape(kt, nt, 64)
    return torch.from_numpy(i16.copy())


@torch.no_grad()
def quantize_linear_4bpw_mul1(
    weight_out_in: torch.Tensor,
    name: str,
    lut_t: torch.Tensor,
    h128: torch.Tensor,
    beam_width: int = 64,
    tile_batch: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize a linear weight [out_f, in_f] to EXL3 4bpw mul1 (.trellis, .suh, .svh, .mul1).

    Uses randomized Rademacher signs + 2-step RMS balancing (suh/svh), double-sided
    WHT-128 incoherence processing, and 2-pass exact tail-biting Viterbi beam search
    over the 16-bit EXL3 mul1 trellis.
    """
    dev = lut_t.device
    out_f, in_f = weight_out_in.shape
    assert in_f % 128 == 0 and out_f % 128 == 0, f"{name}: dims ({out_f}, {in_f}) must be multiples of 128"
    kt, nt = in_f // 16, out_f // 16

    w_t = weight_out_in.to(dev, dtype=torch.float32).t().contiguous()  # [in_f, out_f]

    # Deterministic per-module Rademacher sign flips for suh/svh
    seed_in = int.from_bytes(hashlib.sha256((name + ".suh").encode()).digest()[:4], "little")
    seed_out = int.from_bytes(hashlib.sha256((name + ".svh").encode()).digest()[:4], "little")
    g_in = torch.Generator(device="cpu").manual_seed(seed_in)
    g_out = torch.Generator(device="cpu").manual_seed(seed_out)
    sign_in = (torch.randint(0, 2, (in_f,), generator=g_in, dtype=torch.int8).float() * 2.0 - 1.0).to(dev)
    sign_out = (torch.randint(0, 2, (out_f,), generator=g_out, dtype=torch.int8).float() * 2.0 - 1.0).to(dev)

    # Smooth 2-step RMS balancing into suh (input) and svh (output) so post-WHT variance ~= 1.0.
    eps = 1e-6
    col_rms = w_t.pow(2).mean(dim=1).sqrt().clamp_min(eps)
    w_bal = w_t / col_rms[:, None]
    row_rms = w_bal.pow(2).mean(dim=0).sqrt().clamp_min(eps)
    w_bal = w_bal / row_rms[None, :]
    # Normalize global variance so mul1 unit-Gaussian codebook has optimal scale
    g_scale = w_bal.pow(2).mean().sqrt().clamp_min(eps)
    w_bal = w_bal / g_scale
    scale_in = col_rms * g_scale.sqrt()
    scale_out = row_rms * g_scale.sqrt()

    suh_f32 = sign_in * scale_in
    svh_f32 = sign_out * scale_out
    suh_f16 = suh_f32.to(torch.float16)
    svh_f16 = svh_f32.to(torch.float16)
    # Re-normalize using the rounded FP16 suh/svh so trellis compensates FP16 scale rounding
    suh_eff = suh_f16.float()
    svh_eff = svh_f16.float()
    suh_safe = torch.where(suh_eff.abs() > 1e-7, suh_eff, torch.ones_like(suh_eff))
    svh_safe = torch.where(svh_eff.abs() > 1e-7, svh_eff, torch.ones_like(svh_eff))
    w_scaled = (w_t / suh_safe[:, None]) / svh_safe[None, :]

    # Double-sided orthogonal WHT-128: W_rot = H128 @ W_scaled @ H128
    w_rot = wht128_rows(w_scaled, h128)
    w_rot = wht128_rows(w_rot.t().contiguous(), h128).t().contiguous()

    # Slice into [T, 256] tiles in exact trellis step order t = 0..255
    k_idx, n_idx = build_tile_perm_256()
    k_t = torch.from_numpy(k_idx).to(dev)
    n_t = torch.from_numpy(n_idx).to(dev)
    tiles = (
        w_rot.reshape(kt, 16, nt, 16)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(kt * nt, 16, 16)[:, k_t, n_t]
    )  # [T, 256]

    n_tiles = kt * nt
    out_nibbles = torch.empty((n_tiles, 256), dtype=torch.int16, device=dev)
    sym_range = torch.arange(16, dtype=torch.int32, device=dev)  # [16]
    beam = max(1, min(int(beam_width), 256))

    def run_beam_pass(target: torch.Tensor, init_states: torch.Tensor, close_tail: bool) -> torch.Tensor:
        """Batched beam search over T tiles of length 256.

        target: [B_tiles, 256] float32
        init_states: [B_tiles] int32 (12-bit initial state for step 0)
        close_tail: if True, force steps 253..255 to close back to init_states (exact tail-biting).
        """
        bt = target.shape[0]
        # Beam state tensors: [bt, cur_b]
        cur_states = init_states[:, None]  # [bt, 1]
        cur_cost = torch.zeros((bt, 1), dtype=torch.float32, device=dev)
        back_parent = torch.empty((256, bt, beam), dtype=torch.int16, device=dev)
        back_sym = torch.empty((256, bt, beam), dtype=torch.int8, device=dev)
        forced_syms = [
            ((init_states >> 8) & 0xF).to(torch.int32),
            ((init_states >> 4) & 0xF).to(torch.int32),
            (init_states & 0xF).to(torch.int32),
        ]

        for t in range(256):
            cur_b = cur_states.shape[1]
            tgt = target[:, t : t + 1]  # [bt, 1]
            if close_tail and t >= 253:
                fs = forced_syms[t - 253][:, None]  # [bt, 1]
                next_st = ((cur_states << 4) | fs) & 0xFFFF
                emit = lut_t[next_st.long()]
                cand_cost = cur_cost + (emit - tgt).square()
                # Keep top min(cur_b, beam)
                next_b = min(cur_b, beam)
                if cur_b > next_b:
                    top_cost, top_idx = torch.topk(cand_cost, k=next_b, dim=1, largest=False)
                    cur_cost = top_cost
                    cur_states = torch.gather(next_st, 1, top_idx)
                    back_parent[t, :, :next_b] = top_idx.to(torch.int16)
                else:
                    cur_cost = cand_cost
                    cur_states = next_st
                    back_parent[t, :, :next_b] = torch.arange(next_b, device=dev, dtype=torch.int16)[None, :]
                back_sym[t, :, :next_b] = fs.to(torch.int8).expand(bt, next_b)
            else:
                # Expand all 16 symbols: [bt, cur_b, 16]
                next_st = (((cur_states[:, :, None] << 4) | sym_range[None, None, :]) & 0xFFFF)
                emit = lut_t[next_st.long()]
                cand_cost = cur_cost[:, :, None] + (emit - tgt[:, :, None]).square()
                flat_cost = cand_cost.reshape(bt, cur_b * 16)
                next_b = min(cur_b * 16, beam)
                top_cost, top_idx = torch.topk(flat_cost, k=next_b, dim=1, largest=False)
                parent_idx = top_idx >> 4
                sym_idx = top_idx & 0xF
                cur_cost = top_cost
                cur_states = torch.gather(next_st.reshape(bt, cur_b * 16), 1, top_idx)
                back_parent[t, :, :next_b] = parent_idx.to(torch.int16)
                back_sym[t, :, :next_b] = sym_idx.to(torch.int8)

        # Backtrack best path
        best_idx = torch.argmin(cur_cost, dim=1)  # [bt]
        seq = torch.empty((bt, 256), dtype=torch.int16, device=dev)
        ar = torch.arange(bt, device=dev)
        idx = best_idx
        for t in range(255, -1, -1):
            seq[:, t] = back_sym[t, ar, idx].to(torch.int16)
            idx = back_parent[t, ar, idx].long()
        return seq

    for s0 in range(0, n_tiles, tile_batch):
        s1 = min(n_tiles, s0 + tile_batch)
        batch_tgt = tiles[s0:s1]
        # Pass 1: warm start from zero to find optimal tail nibbles (253, 254, 255)
        init0 = torch.zeros((s1 - s0,), dtype=torch.int32, device=dev)
        seq1 = run_beam_pass(batch_tgt, init0, close_tail=False)
        # Pass 2: exact tail-biting pass closing cleanly back to (seq1[:, 253..255])
        tail12 = (
            (seq1[:, 253].to(torch.int32) << 8)
            | (seq1[:, 254].to(torch.int32) << 4)
            | seq1[:, 255].to(torch.int32)
        )
        seq2 = run_beam_pass(batch_tgt, tail12, close_tail=True)
        out_nibbles[s0:s1] = seq2

    trellis_i16 = _pack_nibbles_4bpw_to_i16(out_nibbles, kt, nt)
    mul1_i32 = torch.tensor(EXL3_MUL1_CONST_I32, dtype=torch.int32)

    # Closed-form per-output-row least-squares optimal rescale into svh (0 extra bits, -1..2% RMSE)
    w_ref = weight_out_in.to(dev, dtype=torch.float32)
    w_dq = decode_exl3_linear_4bpw(trellis_i16.to(dev), suh_f16, svh_f16, lut_t=lut_t, h128=h128)
    denom = (w_dq * w_dq).sum(dim=1)
    alpha = torch.where(denom > 1e-12, (w_ref * w_dq).sum(dim=1) / denom.clamp_min(1e-12), torch.ones_like(denom))
    alpha = alpha.clamp(0.5, 1.5)
    svh_f16 = (svh_f16.float() * alpha).to(torch.float16)
    w_dq = decode_exl3_linear_4bpw(trellis_i16.to(dev), suh_f16, svh_f16, lut_t=lut_t, h128=h128)
    rel_rmse = float(torch.linalg.norm(w_dq - w_ref) / torch.linalg.norm(w_ref).clamp_min(1e-8))
    return trellis_i16, suh_f16.cpu(), svh_f16.cpu(), mul1_i32, rel_rmse


# ---------------------------------------------------------------------------
# Extract, BF16->EXL3 Quantize, Verify, and Self-Test
# ---------------------------------------------------------------------------

def _iter_safetensors_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    return [p for p in files if "ngram" not in os.path.basename(p).lower()]


def extract_mtp_from_exl3(exl3_dir: str, out_path: str) -> None:
    files = _iter_safetensors_files(exl3_dir)
    if not files:
        raise FileNotFoundError(f"No .safetensors shards found in {exl3_dir}")
    t0 = time.time()
    tensors: Dict[str, torch.Tensor] = {}
    for p in files:
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    tensors[k] = f.get_tensor(k).contiguous()
    if "mtp.fc_hidden.trellis" not in tensors:
        raise RuntimeError(
            f"Source EXL3 directory '{exl3_dir}' does not contain bundled 'mtp.fc_hidden.trellis'. "
            "Use --bf16-dir to quantize from a BF16 checkpoint instead."
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(tensors, out_path, metadata={"format": "exl3_mtp_sidecar", "source": "extract_from_exl3"})
    mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"[MTP-Extract] Wrote {len(tensors)} tensors ({mb:.2f} MiB) -> {out_path} in {time.time() - t0:.2f}s")


def _load_bf16_mtp_map(bf16_dir: str) -> Dict[str, Tuple[str, str]]:
    """Index all mtp.* tensors across safetensors shards -> {key: (file_path, orig_key)}."""
    files = _iter_safetensors_files(bf16_dir)
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {bf16_dir}")
    index: Dict[str, Tuple[str, str]] = {}
    for p in files:
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    index[k] = (p, k)
    return index


def quantize_mtp_from_bf16(
    bf16_dir: str,
    out_path: str,
    bpw: int = 4,
    beam: int = 64,
    device_str: str = "cuda:0",
    tile_batch: int = 2048,
) -> None:
    if bpw != 4:
        raise ValueError(f"Built-in EXL3 quantizer currently supports --bpw 4 (got {bpw})")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[MTP-Quant] CUDA not available; falling back to CPU", file=sys.stderr)
        device_str = "cpu"
    dev = torch.device(device_str)

    index = _load_bf16_mtp_map(bf16_dir)
    if not index:
        raise RuntimeError(f"No 'mtp.*' tensors found in BF16 checkpoint '{bf16_dir}'")

    lut_t = torch.from_numpy(build_mul1_lut()).to(dev)
    h128 = build_wht128_matrix(dev)
    out_tensors: Dict[str, torch.Tensor] = {}

    t0 = time.time()
    # 1. Copy all 19 non-EXL3 norm/HC/router tensors in their native/FP16/BF16 dtype
    for key, expected_shape in MTP_NON_EXL3_WEIGHTS.items():
        if key not in index:
            raise KeyError(f"Missing required non-EXL3 tensor '{key}' in {bf16_dir}")
        fpath, orig = index[key]
        with safe_open(fpath, framework="pt", device="cpu") as f:
            t = f.get_tensor(orig).contiguous()
        if tuple(t.shape) != expected_shape:
            raise ValueError(f"{key}: expected shape {expected_shape}, got {tuple(t.shape)}")
        if t.dtype == torch.float32:
            t = t.to(torch.float16)
        out_tensors[key] = t

    # Check if BF16 checkpoint packs experts as fused 3D tensors (Qwen3.5/4 HF format)
    fused_gu_key = "mtp.layers.0.mlp.experts.gate_up_proj"
    fused_dn_key = "mtp.layers.0.mlp.experts.down_proj"
    fused_gu = None
    fused_dn = None
    if fused_gu_key in index and fused_dn_key in index:
        with safe_open(index[fused_gu_key][0], framework="pt", device="cpu") as f:
            fused_gu = f.get_tensor(fused_gu_key)
        with safe_open(index[fused_dn_key][0], framework="pt", device="cpu") as f:
            fused_dn = f.get_tensor(fused_dn_key)

    # 2. Quantize all 778 EXL3 4bpw mul1 linear modules
    linears = expected_exl3_linears(256)
    rmses: List[float] = []
    for idx_m, (prefix, (in_f, out_f)) in enumerate(linears.items(), 1):
        w_key = prefix + ".weight"
        w: Optional[torch.Tensor] = None
        if w_key in index:
            fpath, orig = index[w_key]
            with safe_open(fpath, framework="pt", device="cpu") as f:
                w = f.get_tensor(orig)
        elif ".mlp.experts." in prefix and fused_gu is not None and fused_dn is not None:
            parts = prefix.split(".")
            e_idx = int(parts[parts.index("experts") + 1])
            proj = parts[-1]
            if proj == "gate_proj":
                w = fused_gu[e_idx, :out_f, :]
            elif proj == "up_proj":
                w = fused_gu[e_idx, out_f : 2 * out_f, :]
            elif proj == "down_proj":
                w = fused_dn[e_idx]
        if w is None:
            raise KeyError(f"Missing linear weight '{w_key}' (and no fused expert tensor) in {bf16_dir}")
        if tuple(w.shape) != (out_f, in_f):
            if tuple(w.shape) == (in_f, out_f):
                w = w.t().contiguous()
            else:
                raise ValueError(f"{w_key}: expected shape {(out_f, in_f)}, got {tuple(w.shape)}")

        trellis, suh, svh, mul1, rel_rmse = quantize_linear_4bpw_mul1(
            w, prefix, lut_t=lut_t, h128=h128, beam_width=beam, tile_batch=tile_batch
        )
        out_tensors[prefix + ".trellis"] = trellis
        out_tensors[prefix + ".suh"] = suh
        out_tensors[prefix + ".svh"] = svh
        out_tensors[prefix + ".mul1"] = mul1
        rmses.append(rel_rmse)
        if idx_m <= 10 or idx_m % 64 == 0 or idx_m == len(linears):
            elapsed = time.time() - t0
            print(
                f"[MTP-Quant] {idx_m:3d}/{len(linears)} {prefix:48s} "
                f"rel_rmse={rel_rmse:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(
        out_tensors,
        out_path,
        metadata={
            "format": "exl3_mtp_sidecar",
            "bpw": str(bpw),
            "codebook": "mul1",
            "beam": str(beam),
            "mean_rel_rmse": f"{float(np.mean(rmses)):.5f}",
        },
    )
    mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(
        f"[MTP-Quant] Done: {len(out_tensors)} tensors ({mb:.2f} MiB), "
        f"mean_rel_rmse={np.mean(rmses):.4f}, max_rel_rmse={np.max(rmses):.4f} "
        f"in {time.time() - t0:.1f}s -> {out_path}"
    )


def verify_mtp_sidecar(path: str) -> None:
    """Validate that a standalone EXL3 MTP sidecar matches all 3,131 expected tensors."""
    files = _iter_safetensors_files(path)
    if not files:
        raise FileNotFoundError(f"No .safetensors found at {path}")

    meta: Dict[str, Tuple[Tuple[int, ...], str, str]] = {}
    for p in files:
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                meta[k] = (tuple(sl.get_shape()), str(sl.get_dtype()), p)

    errors: List[str] = []
    # 1. Non-EXL3 weights
    for key, exp_shape in MTP_NON_EXL3_WEIGHTS.items():
        if key not in meta:
            errors.append(f"missing {key}")
        elif meta[key][0] != exp_shape:
            errors.append(f"{key}: shape {meta[key][0]} != {exp_shape}")

    # 2. EXL3 linears
    linears = expected_exl3_linears(256)
    bpws_seen = set()
    codebooks_seen = set()
    for prefix, (in_f, out_f) in linears.items():
        tk = prefix + ".trellis"
        sk = prefix + ".suh"
        vk = prefix + ".svh"
        mk = prefix + ".mul1"
        gk = prefix + ".mcg"
        if tk not in meta:
            errors.append(f"missing {tk}")
            continue
        t_shape, t_dtype, _ = meta[tk]
        if len(t_shape) != 3 or t_shape[0] != in_f // 16 or t_shape[1] != out_f // 16 or t_shape[2] % 8 != 0:
            errors.append(f"{tk}: bad trellis shape {t_shape} for ({in_f}, {out_f})")
        else:
            bpws_seen.add(t_shape[2] / 16.0)
        if t_dtype not in ("I16", "U16"):
            errors.append(f"{tk}: bad dtype {t_dtype}")
        if sk not in meta or meta[sk][0] != (in_f,):
            errors.append(f"{sk}: missing or bad shape {meta.get(sk)}")
        if vk not in meta or meta[vk][0] != (out_f,):
            errors.append(f"{vk}: missing or bad shape {meta.get(vk)}")
        if mk in meta and gk in meta:
            errors.append(f"{prefix}: both .mul1 and .mcg present")
        elif mk in meta:
            codebooks_seen.add("mul1")
        elif gk in meta:
            codebooks_seen.add("mcg")
        else:
            codebooks_seen.add("mul1(implicit)")

    # Spot-check mul1 scalar constant on mtp.fc_hidden.mul1
    if "mtp.fc_hidden.mul1" in meta:
        with safe_open(meta["mtp.fc_hidden.mul1"][2], framework="pt", device="cpu") as f:
            v = int(f.get_tensor("mtp.fc_hidden.mul1").item()) & 0xFFFFFFFF
            if v != EXL3_MUL1_CONST_U32:
                errors.append(f"mtp.fc_hidden.mul1=0x{v:08X} != 0x{EXL3_MUL1_CONST_U32:08X}")

    if errors:
        preview = "\n  ".join(errors[:20])
        raise AssertionError(f"MTP sidecar verification failed ({len(errors)} errors):\n  {preview}")

    total_bytes = sum(os.path.getsize(p) for p in files)
    print(
        f"[MTP-Verify] PASS: {path} — {len(meta)} tensors "
        f"(19 dense + {len(linears)} EXL3 linears), bpws={sorted(bpws_seen)}, "
        f"codebooks={sorted(codebooks_seen)}, size={total_bytes / (1024.0 * 1024.0):.2f} MiB"
    )


def run_self_test(device_str: str = "cpu") -> None:
    """Verify bit-exact mul1 LUT, WHT-128 orthogonality, and 4bpw tail-biting roundtrip RMSE."""
    t0 = time.time()
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    lut = build_mul1_lut()
    assert abs(float(lut.mean())) < 0.01 and abs(float(lut.std()) - 1.0) < 0.01, (
        f"Bad mul1 LUT stats: mean={lut.mean():.5f} std={lut.std():.5f}"
    )

    h128 = build_wht128_matrix(dev)
    eye_err = float((h128 @ h128 - torch.eye(128, device=dev)).abs().max())
    assert eye_err < 1e-5, f"WHT-128 not involutory: err={eye_err}"

    g = torch.Generator(device="cpu").manual_seed(42)
    w = torch.randn((256, 256), generator=g, dtype=torch.float32) * 0.05
    w += torch.eye(256) * 0.5  # strong diagonal outlier stress test (like mtp.fc_hidden)
    lut_t = torch.from_numpy(lut).to(dev)
    trellis, suh, svh, mul1, rel_rmse = quantize_linear_4bpw_mul1(
        w, "selftest.linear", lut_t=lut_t, h128=h128, beam_width=64, tile_batch=256
    )
    assert tuple(trellis.shape) == (16, 16, 64) and trellis.dtype == torch.int16
    assert tuple(suh.shape) == (256,) and suh.dtype == torch.float16
    assert tuple(svh.shape) == (256,) and svh.dtype == torch.float16
    assert (int(mul1.item()) & 0xFFFFFFFF) == EXL3_MUL1_CONST_U32
    assert rel_rmse < 0.095, f"4bpw roundtrip rel_rmse too high: {rel_rmse:.4f}"

    # Verify independent decode matches quantizer's internal RMSE
    w_dq = decode_exl3_linear_4bpw(trellis.to(dev), suh, svh, lut_t=lut_t, h128=h128).cpu()
    rel_rmse2 = float(torch.linalg.norm(w_dq - w) / torch.linalg.norm(w))
    assert abs(rel_rmse - rel_rmse2) < 1e-6, f"Decode mismatch: {rel_rmse} vs {rel_rmse2}"
    print(
        f"[MTP-SelfTest] PASS on {dev}: lut_std={lut.std():.4f}, wht_err={eye_err:.2e}, "
        f"4bpw_rel_rmse={rel_rmse:.4f} (strong-diagonal 256x256) in {time.time() - t0:.2f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone EXL3 MTP sidecar tool for Nefon.")
    ap.add_argument("--extract-from-exl3", type=str, default="",
                    help="Extract bundled mtp.* tensors from an EXL3 checkpoint directory.")
    ap.add_argument("--bf16-dir", type=str, default="",
                    help="Quantize mtp.* weights from a BF16/FP16 HuggingFace checkpoint to EXL3 4bpw.")
    ap.add_argument("--out", type=str, default="",
                    help="Output .safetensors path for --extract-from-exl3 or --bf16-dir.")
    ap.add_argument("--bpw", type=int, default=4, help="EXL3 bits per weight (default: 4).")
    ap.add_argument("--beam", type=int, default=64, help="Viterbi beam width for --bf16-dir (default: 64).")
    ap.add_argument("--tile-batch", type=int, default=2048, help="Tiles quantized per batch (default: 2048).")
    ap.add_argument("--device", type=str, default="cuda:0", help="Compute device for --bf16-dir / --self-test.")
    ap.add_argument("--verify", nargs="?", const="__OUT__", default="",
                    help="Verify schema of an MTP sidecar file/dir (or --out when given without value).")
    ap.add_argument("--self-test", action="store_true",
                    help="Run built-in bit-exact EXL3 4bpw mul1 encode/decode self-test.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(device_str="cpu" if args.device == "cpu" else args.device)
        return 0

    if args.extract_from_exl3:
        if not args.out:
            ap.error("--extract-from-exl3 requires --out <path.safetensors>")
        extract_mtp_from_exl3(args.extract_from_exl3, args.out)
    elif args.bf16_dir:
        if not args.out:
            ap.error("--bf16-dir requires --out <path.safetensors>")
        quantize_mtp_from_bf16(
            args.bf16_dir,
            args.out,
            bpw=args.bpw,
            beam=args.beam,
            device_str=args.device,
            tile_batch=args.tile_batch,
        )

    if args.verify:
        target = args.out if args.verify == "__OUT__" else args.verify
        if not target:
            ap.error("--verify requires a path (or --out)")
        verify_mtp_sidecar(target)
        return 0

    if not args.extract_from_exl3 and not args.bf16_dir:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
