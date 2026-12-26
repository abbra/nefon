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

#include "bounded_log_mass_bias.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hf {
namespace fixed_frame {

struct FixedFrameConfig {
    int anchor_cap   = 128;   // Permanent attention sinks / system prefix (never merged)
    int gist_cap     = 1536;  // Cosine-merged persistent memory wells
    int recalled_cap = 1024;  // Per-turn orbital verbatim rehydration band
    int bridge_cap   = 256;   // Eviction staging band absorbed into gist on compaction
    int window_cap   = 1152;  // Exact verbatim recent sliding window

    float lambda_mass        = 0.08f;  // Logarithmic anti-monopoly damping on well mass
    float sharpness_mass_cap = 64.0f;  // Extra monopoly penalty once mass exceeds this cap
    float sharpness_penalty  = 0.15f;  // Penalty applied when mass >= sharpness_mass_cap
    float mass_bias_alpha    = 0.55f;  // Bounded log-mass bias slope
    float mass_bias_max      = 1.25f;  // Bounded log-mass bias cap

    int frame_cap() const {
        return anchor_cap + gist_cap + recalled_cap + bridge_cap + window_cap;
    }
    int gist_start() const { return anchor_cap; }
    int recalled_start() const { return anchor_cap + gist_cap; }
    int tail_start() const { return anchor_cap + gist_cap + recalled_cap; }
    int window_start() const { return anchor_cap + gist_cap + recalled_cap + bridge_cap; }

    static FixedFrameConfig muse_glimmer_default() {
        // Total = 4096 tokens (exact multiple of 128-token KV page -> 32 pages/slot = ~52 MiB/slot)
        FixedFrameConfig c;
        c.anchor_cap   = 128;
        c.gist_cap     = 1536;
        c.recalled_cap = 1024;
        c.bridge_cap   = 256;
        c.window_cap   = 1152;
        return c;
    }

    static FixedFrameConfig qwen4_default() {
        // Total = 2048 tokens (10 global QSA layers x 2 KV heads x 256D x 2B x 2 = ~40 MiB/slot)
        FixedFrameConfig c;
        c.anchor_cap   = 64;
        c.gist_cap     = 768;
        c.recalled_cap = 512;
        c.bridge_cap   = 128;
        c.window_cap   = 576;
        return c;
    }

    static FixedFrameConfig from_env(const FixedFrameConfig& base) {
        FixedFrameConfig c = base;
        auto env_i = [](const char* k, int cur, int lo, int hi) -> int {
            const char* v = std::getenv(k);
            if (!v || !v[0]) return cur;
            return std::clamp(std::atoi(v), lo, hi);
        };
        auto env_f = [](const char* k, float cur, float lo, float hi) -> float {
            const char* v = std::getenv(k);
            if (!v || !v[0]) return cur;
            return std::clamp(static_cast<float>(std::atof(v)), lo, hi);
        };
        c.anchor_cap   = env_i("NEFON_FIXED_FRAME_ANCHOR",   c.anchor_cap,   16, 2048);
        c.gist_cap     = env_i("NEFON_FIXED_FRAME_GIST",     c.gist_cap,     64, 16384);
        c.recalled_cap = env_i("NEFON_FIXED_FRAME_RECALLED", c.recalled_cap, 0,  8192);
        c.bridge_cap   = env_i("NEFON_FIXED_FRAME_BRIDGE",   c.bridge_cap,   16, 4096);
        c.window_cap   = env_i("NEFON_FIXED_FRAME_WINDOW",   c.window_cap,   64, 32768);
        c.lambda_mass        = env_f("NEFON_FIXED_FRAME_LAMBDA",     c.lambda_mass,        0.0f, 2.0f);
        c.sharpness_mass_cap = env_f("NEFON_FIXED_FRAME_MASS_CAP",   c.sharpness_mass_cap, 2.0f, 1e6f);
        c.mass_bias_alpha    = env_f("NEFON_FIXED_FRAME_BIAS_ALPHA", c.mass_bias_alpha,    0.0f, 2.0f);
        c.mass_bias_max      = env_f("NEFON_FIXED_FRAME_BIAS_MAX",   c.mass_bias_max,      0.0f, 4.0f);

        // Optional total-cap override scales gist+window cleanly while staying 128-aligned.
        if (const char* cap_s = std::getenv("NEFON_FIXED_FRAME_CAP"); cap_s && cap_s[0]) {
            int target = std::clamp(std::atoi(cap_s), 512, 65536);
            target = ((target + 127) / 128) * 128;
            int fixed = c.anchor_cap + c.recalled_cap + c.bridge_cap;
            if (target > fixed + 128) {
                int rem = target - fixed;
                c.gist_cap   = ((rem * 3 / 5) / 16) * 16;
                c.gist_cap   = std::max(64, c.gist_cap);
                c.window_cap = std::max(64, rem - c.gist_cap);
            }
        }
        return c;
    }

    // Exact per-slot global KV + gist mass + logit bias VRAM footprint in bytes.
    static size_t bytes_per_slot(int n_global_layers, int n_kv_heads, int head_dim,
                                 const FixedFrameConfig& cfg, size_t elem_bytes = 2) {
        const size_t kv_bytes = 2ULL * static_cast<size_t>(n_global_layers) *
                                static_cast<size_t>(cfg.frame_cap()) *
                                static_cast<size_t>(n_kv_heads) *
                                static_cast<size_t>(head_dim) * elem_bytes;
        const size_t mass_bytes = static_cast<size_t>(n_global_layers) *
                                  static_cast<size_t>(n_kv_heads) *
                                  static_cast<size_t>(cfg.gist_cap) * sizeof(float);
        const size_t bias_bytes = static_cast<size_t>(cfg.frame_cap()) * sizeof(float);
        return kv_bytes + mass_bytes + bias_bytes;
    }
};

inline bool fixed_frame_env_enabled() {
    const char* v = std::getenv("NEFON_FIXED_FRAME_KV");
    if (v && v[0]) return std::atoi(v) != 0;
    const char* kv = std::getenv("NEFON_KV_CACHE");
    if (kv && (std::strcmp(kv, "fixed-frame") == 0 || std::strcmp(kv, "fixed_frame") == 0)) {
        return true;
    }
    return false;
}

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
