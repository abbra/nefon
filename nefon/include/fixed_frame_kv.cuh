#pragma once

// ============================================================================
// Clean-Room O(1) Fixed-Frame Global KV Compaction (CUDA + ROCm/HIP)
//
// Provides an opt-in fixed-budget global KV frame:
//   [ anchor | gist (cosine-merged wells) | recalled | bridge | window ]
//
// Invariants:
//  - Zero runtime cudaMalloc after arena freeze (all buffers come from caller's
//    StaticGpuArena).
//  - Works for both NoPE global layers (Muse-Glimmer: rotary_dim == 0) and
//    Pre-RoPE global layers (Qwen4-35B-A3B: RotateHalf partial rotary_dim == 64).
//  - Exposes host launch_* wrappers only (no cross-TU __global__ launches).
//  - Opt-in via `--kv-cache fixed-frame` or `NEFON_FIXED_FRAME_KV=1`
//    (`NEFON_FIXED_FRAME_KV=0` explicitly disables).
// ============================================================================

#include "fixed_frame_controller.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hf {
namespace fixed_frame {

// Fill `d_gist_mass[0..total_wells)` with 1.0f.
void launch_fixed_frame_init_mass(
    float* d_gist_mass,
    int total_wells,
    cudaStream_t stream);

// Apply inverse or forward partial RotateHalf (NeoX) RoPE in-place on FP16 keys.
// Layout of `d_k`: `[n_layers, layer_stride_tokens, n_kv_heads, head_dim]`,
// starting at token offset `slot_base_tok` inside each layer.
// When `d_positions != nullptr`, token `i in [0, count)` uses position `d_positions[i]`;
// otherwise uses `base_rope_pos + i`.
void launch_fixed_frame_rope_f16(
    __half* d_k,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int start_pos,
    int count,
    const int32_t* d_positions,
    int base_rope_pos,
    float rope_theta,
    bool inverse,
    cudaStream_t stream);

// Same for BF16 keys (used by Qwen4-35B-A3B / BF16 global caches).
void launch_fixed_frame_rope_bf16(
    __nv_bfloat16* d_k,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int start_pos,
    int count,
    const int32_t* d_positions,
    int base_rope_pos,
    float rope_theta,
    bool inverse,
    cudaStream_t stream);

// In-VRAM NoPE fixed-frame compaction for FP16 KV caches:
//  1. Absorbs `bridge_count` tokens at `[tail_start, tail_start + bridge_count)` into
//     `[gist_start, gist_start + gist_cap)` using cosine similarity with logarithmic
//     mass damping + monopoly sharpness guard, updating `(K, V)` by mass-weighted average.
//  2. Updates `d_logit_bias` at `[gist_start, gist_start + gist_cap)` with bounded
//     `min(alpha * ln(mean_mass), max_bias)` (if `d_logit_bias != nullptr`).
//     When `d_page_table != nullptr`, writes bias to `(d_page_table[p >> 7] << 7) + (p & 127)`.
//  3. Shifts the remaining exact window `[tail_start + bridge_count, cur_pos)` left by
//     `bridge_count` into `[tail_start, cur_pos - bridge_count)` and zeroes the freed
//     bias tail `[cur_pos - bridge_count, cur_pos)`.
//
// `d_k` / `d_v` layout: `[n_layers, layer_stride_tokens, n_kv_heads, head_dim]` where this
// slot occupies contiguous tokens `[slot_base_tok, slot_base_tok + cfg.frame_cap())` in each layer.
// `d_gist_mass` layout: `[n_layers, n_kv_heads, cfg.gist_cap]`.
void launch_fixed_frame_compact_f16(
    __half* d_k,
    __half* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream);

// Same for BF16 KV caches.
void launch_fixed_frame_compact_bf16(
    __nv_bfloat16* d_k,
    __nv_bfloat16* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream);

// Pre-RoPE Fixed-Frame compaction (for Qwen4-35B-A3B / RoPE global attention):
//  1. Un-rotates `[gist]` (at canonical positions `gist_start..gist_end`) and `[bridge]`
//     (at positions `tail_start..tail_start+bridge_count`) via inverse RotateHalf RoPE.
//  2. Runs cosine-similarity well merge + bounded log-mass bias + window shift.
//  3. Re-applies forward RotateHalf RoPE to `[gist]` at canonical positions and re-rotates
//     the shifted `[window]` from old positions `(tail_start + bridge_count + i)` to new
//     positions `(tail_start + i)` via delta `-bridge_count`!
void launch_fixed_frame_compact_rope_f16(
    __half* d_k,
    __half* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream);

void launch_fixed_frame_compact_rope_bf16(
    __nv_bfloat16* d_k,
    __nv_bfloat16* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream);

} // namespace fixed_frame
} // namespace hf
