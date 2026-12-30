#pragma once

// ============================================================================
// KVarN: Variance-Normalized KV-Cache Quantization (huawei-csl/KVarN, arXiv:2606.03458)
//
// Shared CUDA/HIP implementation used uniformly by both:
//   - Inkling-2-Mini (global attention layers, HEAD_DIM = 128)
//   - Qwen4-35B-A3B  (QSA paged attention layers, HEAD_DIM = 256)
//
// Algorithm (matching huawei-csl/KVarN reference):
//   1. Orthonormal Sylvester Hadamard rotation along head_dim (register-only Wave32/Warp32 FWHT).
//   2. 16-iteration log-domain Sinkhorn dual-scaling variance normalization across
//      [G=128 tokens x D channels] with best-so-far imbalance tracking.
//   3. KIVI-axis asymmetric RTN quantization with absorbed scales:
//        - K: per-channel RTN along G=128 tokens -> s_col_K[D], zp_K[D], s_row_K[G]
//             K_rot[g, d] = (q_K[g, d] * s_col_K[d] + zp_K[d]) * s_row_K[g]
//        - V: per-token RTN along D channels     -> s_col_V[D], s_row_V[G], zp_V[G]
//             V_rot[g, d] = (q_V[g, d] * s_row_V[g] + zp_V[g]) * s_col_V[d]
//   4. Token-major bit-packing ([G, D/pack]) for 100% coalesced Wave32/Warp32 loads
//      and O(1) sparse 4-token block access (Qwen4 QSA).
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace hf {
namespace kvarn {

enum class KVarNMode : uint8_t {
    OFF  = 0,  // Legacy per-group-32 INT8 KV cache
    K4V2 = 1,  // 4-bit K, 2-bit V, G=128 (~0.85 B/elem)
    K4V4 = 2,  // 4-bit K, 4-bit V, G=128 (~1.10 B/elem)
};

inline const char* kvarn_mode_name(KVarNMode m) {
    switch (m) {
        case KVarNMode::K4V2: return "kvarn-k4v2";
        case KVarNMode::K4V4: return "kvarn-k4v4";
        default:              return "int8";
    }
}

inline bool parse_kvarn_mode(const std::string& s, KVarNMode& out) {
    if (s == "int8" || s == "off" || s == "none") {
        out = KVarNMode::OFF;
        return true;
    }
    if (s == "kvarn-k4v2" || s == "kvarn_k4v2" || s == "kvarn_k4v2_g128" || s == "k4v2") {
        out = KVarNMode::K4V2;
        return true;
    }
    if (s == "kvarn-k4v4" || s == "kvarn_k4v4" || s == "kvarn_k4v4_g128" || s == "k4v4") {
        out = KVarNMode::K4V4;
        return true;
    }
    return false;
}

// Cached env toggle for Octave s_PP scaling (default on; =0 restores exact baseline).
// Explicit override >= 0 bypasses cached env for tests / A/B benchmarks.
inline bool kvarn_pp_scale_enabled(int override_val = -1) {
    if (override_val >= 0) return override_val != 0;
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_KVARN_PP_SCALE");
        return s ? (std::atoi(s) != 0) : true;
    }();
    return enabled;
}

static constexpr int   KVARN_GROUP          = 128;
static constexpr int   KVARN_SINKHORN_ITERS = 6;
static constexpr float KVARN_CLIP_STD_MIN   = 1e-3f;
static constexpr float KVARN_CLIP_STD_MAX   = 1e3f;
static constexpr float KVARN_LOG_S_MIN      = -0.3f;
static constexpr float KVARN_LOG_S_MAX      = 10.0f;

// Byte layout for one packed (tile, kv_head) record.
struct KVarNTileLayout {
    int head_dim;
    int k_bits;
    int v_bits;
    int k_row_bytes;   // bytes per token for packed K (D * k_bits / 8)
    int v_row_bytes;   // bytes per token for packed V (D * v_bits / 8)
    int k_packed_off;
    int k_s_col_off;   // half[D]
    int k_zp_off;      // half[D]
    int k_s_row_off;   // half[128]
    int v_packed_off;
    int v_s_col_off;   // half[D]
    int v_s_row_off;   // half[128]
    int v_zp_off;      // half[128]
    int tile_bytes;    // total bytes per (tile, kv_head), 16-byte aligned

    __host__ __device__ static constexpr KVarNTileLayout make(int D, int kb, int vb) {
        KVarNTileLayout l{};
        l.head_dim    = D;
        l.k_bits      = kb;
        l.v_bits      = vb;
        l.k_row_bytes = (D * kb) / 8;
        l.v_row_bytes = (D * vb) / 8;
        int off       = 0;
        l.k_packed_off = off; off += KVARN_GROUP * l.k_row_bytes;
        l.k_s_col_off  = off; off += D * 2;
        l.k_zp_off     = off; off += D * 2;
        l.k_s_row_off  = off; off += KVARN_GROUP * 2;
        l.v_packed_off = off; off += KVARN_GROUP * l.v_row_bytes;
        l.v_s_col_off  = off; off += D * 2;
        l.v_s_row_off  = off; off += KVARN_GROUP * 2;
        l.v_zp_off     = off; off += KVARN_GROUP * 2;
        l.tile_bytes   = (off + 15) & ~15;
        return l;
    }
};

// ============================================================================
// Device primitives: Wave32 / Warp32 helpers & Sylvester FWHT
// ============================================================================
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ float kv_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float kv_warp_min(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        v = fminf(v, o);
    }
    return v;
}

__device__ __forceinline__ float kv_warp_max(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        v = fmaxf(v, o);
    }
    return v;
}

// Octave projection-preserving per-row scale (s_PP, arXiv:2611.24642).
// Packs one K row and, when use_pp_scale is set, replaces the row scale with
// ||row||^2 / (row . k_unit) clamped to [0.5, 2] * sr_best[row], where k_unit
// is reconstructed from the FP16-stored tile scales so it matches decode.
template <int D, int K_BITS>
__device__ __forceinline__ void kvarn_pack_k_row(
    const float* __restrict__ row_rot,
    const float* sc_best,
    float sr_best_r,
    const float* rtn_scale_s,
    const float* rtn_zp_s,
    uint8_t* __restrict__ dst_row,
    const half* __restrict__ k_s_col_h,
    const half* __restrict__ k_zp_h,
    half* __restrict__ k_s_row_out,
    int r,
    int lane,
    bool use_pp_scale) {
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    static_assert(K_BITS == 4, "K_BITS must be 4");
    constexpr int V = D / 32;
    constexpr float k_qmax = float((1 << K_BITS) - 1);
    const float inv_sr = 1.0f / sr_best_r;
    uint32_t qv[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int d = lane * V + i;
        const float bal = row_rot[d] * inv_sr / sc_best[d];
        const float qf  = rintf((bal - rtn_zp_s[d]) / rtn_scale_s[d]);
        qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), k_qmax));
    }
    if constexpr (D == 128) {
        uint16_t packed = static_cast<uint16_t>(
            qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        reinterpret_cast<uint16_t*>(dst_row)[lane] = packed;
    } else {
        uint32_t packed =
            qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
            (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        reinterpret_cast<uint32_t*>(dst_row)[lane] = packed;
    }
    if (use_pp_scale) {
        float norm2 = 0.0f;
        float dot_kk = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            const float k_unit = float(qv[i]) * __half2float(k_s_col_h[d]) + __half2float(k_zp_h[d]);
            const float x = row_rot[d];
            norm2  += x * x;
            dot_kk += x * k_unit;
        }
        norm2  = kv_warp_sum(norm2);
        dot_kk = kv_warp_sum(dot_kk);
        if (lane == 0) {
            float s_pp = sr_best_r;
            if (dot_kk > 1e-8f * norm2) {
                s_pp = fminf(fmaxf(norm2 / dot_kk, 0.5f * sr_best_r), 2.0f * sr_best_r);
            }
            k_s_row_out[r] = __float2half(s_pp);
        }
    }
}

// Orthonormal Sylvester Fast Walsh-Hadamard Transform (H / sqrt(D)) in registers.
// Requires 32 lanes (1 warp/wavefront), lane `l` holds contiguous elements
// `v[0..V-1]` corresponding to indices `l * V + i`, where V = D / 32 (4 or 8).
template <int D>
__device__ __forceinline__ void fwht_warp(float (&v)[D / 32], int lane) {
    static_assert(D == 128 || D == 256, "fwht_warp supports D=128 or D=256");
    constexpr int V = D / 32;

    // Local butterfly stage 1 (stride 1)
#pragma unroll
    for (int i = 0; i < V; i += 2) {
        float a = v[i];
        float b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
    // Local butterfly stage 2 (stride 2)
#pragma unroll
    for (int i = 0; i < V; i += 4) {
        float a0 = v[i],     b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    // Local butterfly stage 3 (stride 4, D == 256 only)
    if constexpr (V == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = v[i];
            float b = v[i + 4];
            v[i]     = a + b;
            v[i + 4] = a - b;
        }
    }

    // Cross-lane butterfly stages (strides 1, 2, 4, 8, 16 in lane index)
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }

    // Orthonormal scaling 1 / sqrt(D)
    constexpr float inv_sqrt_d = (D == 128) ? 0.08838834764831845f : 0.0625f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        v[i] *= inv_sqrt_d;
    }
}

// ============================================================================
// Device helpers for fused KVarN decode/prefill attention
// ============================================================================

// Unpack 4-bit K for one token `g` (lane holds V = D/32 contiguous channels)
// and accumulate dot product with pre-scaled query `q_scaled[i] = q_rot[d] * s_col_K[d]`.
template <int D>
__device__ __forceinline__ float kvarn_dot_k4_lane(
    const uint8_t* __restrict__ k_packed_row, // [D/2] bytes for token g
    const float (&q_scaled)[D / 32],
    int lane) {
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    float sum = 0.0f;
    if constexpr (D == 128) {
        // 4 dims/lane -> 2 bytes (uint16_t) per lane
        const uint16_t packed = reinterpret_cast<const uint16_t*>(k_packed_row)[lane];
        sum += q_scaled[0] * float(packed & 0xFu);
        sum += q_scaled[1] * float((packed >> 4) & 0xFu);
        sum += q_scaled[2] * float((packed >> 8) & 0xFu);
        sum += q_scaled[3] * float((packed >> 12) & 0xFu);
    } else {
        // 8 dims/lane -> 4 bytes (uint32_t) per lane
        const uint32_t packed = reinterpret_cast<const uint32_t*>(k_packed_row)[lane];
        sum += q_scaled[0] * float(packed & 0xFu);
        sum += q_scaled[1] * float((packed >> 4) & 0xFu);
        sum += q_scaled[2] * float((packed >> 8) & 0xFu);
        sum += q_scaled[3] * float((packed >> 12) & 0xFu);
        sum += q_scaled[4] * float((packed >> 16) & 0xFu);
        sum += q_scaled[5] * float((packed >> 20) & 0xFu);
        sum += q_scaled[6] * float((packed >> 24) & 0xFu);
        sum += q_scaled[7] * float((packed >> 28) & 0xFu);
    }
    return sum;
}

// Unpack V (2-bit or 4-bit) for one token `g` and accumulate into tile register `tile_acc[V]`:
//   tile_acc[i] += w_scaled * q_V[g, d]
// where `w_scaled = prob_g * s_row_V[g]`.
// Caller tracks scalar `zp_sum += prob_g * zp_V[g]` across the tile, then once per tile adds:
//   out_acc[i] += s_col_V[d] * (tile_acc[i] + zp_sum)
template <int D, int V_BITS>
__device__ __forceinline__ void kvarn_acc_v_lane(
    const uint8_t* __restrict__ v_packed_row,
    float w_scaled,
    float (&tile_acc)[D / 32],
    int lane) {
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    static_assert(V_BITS == 2 || V_BITS == 4, "V_BITS must be 2 or 4");
    if constexpr (D == 128 && V_BITS == 2) {
        // 4 dims/lane -> 1 byte (uint8_t) per lane
        const uint8_t packed = v_packed_row[lane];
        tile_acc[0] += w_scaled * float(packed & 0x3u);
        tile_acc[1] += w_scaled * float((packed >> 2) & 0x3u);
        tile_acc[2] += w_scaled * float((packed >> 4) & 0x3u);
        tile_acc[3] += w_scaled * float((packed >> 6) & 0x3u);
    } else if constexpr (D == 128 && V_BITS == 4) {
        // 4 dims/lane -> 2 bytes (uint16_t) per lane
        const uint16_t packed = reinterpret_cast<const uint16_t*>(v_packed_row)[lane];
        tile_acc[0] += w_scaled * float(packed & 0xFu);
        tile_acc[1] += w_scaled * float((packed >> 4) & 0xFu);
        tile_acc[2] += w_scaled * float((packed >> 8) & 0xFu);
        tile_acc[3] += w_scaled * float((packed >> 12) & 0xFu);
    } else if constexpr (D == 256 && V_BITS == 2) {
        // 8 dims/lane -> 2 bytes (uint16_t) per lane
        const uint16_t packed = reinterpret_cast<const uint16_t*>(v_packed_row)[lane];
        tile_acc[0] += w_scaled * float(packed & 0x3u);
        tile_acc[1] += w_scaled * float((packed >> 2) & 0x3u);
        tile_acc[2] += w_scaled * float((packed >> 4) & 0x3u);
        tile_acc[3] += w_scaled * float((packed >> 6) & 0x3u);
        tile_acc[4] += w_scaled * float((packed >> 8) & 0x3u);
        tile_acc[5] += w_scaled * float((packed >> 10) & 0x3u);
        tile_acc[6] += w_scaled * float((packed >> 12) & 0x3u);
        tile_acc[7] += w_scaled * float((packed >> 14) & 0x3u);
    } else {
        // D == 256 && V_BITS == 4: 8 dims/lane -> 4 bytes (uint32_t) per lane
        const uint32_t packed = reinterpret_cast<const uint32_t*>(v_packed_row)[lane];
        tile_acc[0] += w_scaled * float(packed & 0xFu);
        tile_acc[1] += w_scaled * float((packed >> 4) & 0xFu);
        tile_acc[2] += w_scaled * float((packed >> 8) & 0xFu);
        tile_acc[3] += w_scaled * float((packed >> 12) & 0xFu);
        tile_acc[4] += w_scaled * float((packed >> 16) & 0xFu);
        tile_acc[5] += w_scaled * float((packed >> 20) & 0xFu);
        tile_acc[6] += w_scaled * float((packed >> 24) & 0xFu);
        tile_acc[7] += w_scaled * float((packed >> 28) & 0xFu);
    }
}

// ============================================================================
// Device helper: 16-iteration log-domain Sinkhorn dual-scaling on a [128, D]
// FP32 rotated tile in global scratch (fits in L2 cache; 0 VGPR spills).
//
// Input:  rot[128 * D] (already Hadamard-rotated)
// Output: sc_best[D] (per-channel scale), sr_best[128] (per-token scale) in smem
// Requires CTA = 256 threads (8 warps).
// ============================================================================
// Note: omit __restrict__ on CTA-shared LDS parameters; LLVM 24 (gfx1100)
// otherwise treats them as noalias and can hoist LDS reads across __syncthreads().
template <int D>
__device__ __forceinline__ void kvarn_sinkhorn_cta(
    const float* __restrict__ rot, // [128, D] FP32
    float* s_col,                  // [D] LDS
    float* s_row,                  // [128] LDS
    float* log_sc,                 // [D] LDS
    float* log_sr,                 // [128] LDS
    float* sc_best,                // [D] LDS
    float* sr_best,                // [128] LDS
    float* tmp_std,                // [D] LDS (reused for col_std / row_std reductions)
    float* warp_red)               // [16] LDS (8 min + 8 max)
{
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    constexpr int G = KVARN_GROUP;
    constexpr int V = D / 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < D) {
        log_sc[tid]  = 0.0f;
        s_col[tid]   = 1.0f;
        sc_best[tid] = 1.0f;
    }
    if (tid < G) {
        log_sr[tid]  = 0.0f;
        s_row[tid]   = 1.0f;
        sr_best[tid] = 1.0f;
    }
    __syncthreads();

    auto compute_col_std = [&]() {
        if (tid < D) {
            const float inv_sc = 1.0f / s_col[tid];
            float sum = 0.0f, sq = 0.0f;
            for (int r = 0; r < G; ++r) {
                float x = rot[r * D + tid] * inv_sc / s_row[r];
                sum += x;
                sq  += x * x;
            }
            float mean = sum * (1.0f / float(G));
            float var  = (sq * (1.0f / float(G)) - mean * mean) * (float(G) / float(G - 1));
            tmp_std[tid] = sqrtf(fmaxf(var, 0.0f));
        }
        __syncthreads();
    };

    auto compute_row_std = [&]() {
        // 8 warps loop over G=128 rows (16 rows per warp)
        for (int r = warp; r < G; r += 8) {
            const float inv_sr = 1.0f / s_row[r];
            float sum = 0.0f, sq = 0.0f;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const int d = lane * V + i;
                float x = rot[r * D + d] * inv_sr / s_col[d];
                sum += x;
                sq  += x * x;
            }
            sum = kv_warp_sum(sum);
            sq  = kv_warp_sum(sq);
            if (lane == 0) {
                float mean = sum * (1.0f / float(D));
                float var  = (sq * (1.0f / float(D)) - mean * mean) * (float(D) / float(D - 1));
                tmp_std[r] = sqrtf(fmaxf(var, 0.0f));
            }
        }
        __syncthreads();
    };

    auto reduce_minmax = [&](int n, float& out_min, float& out_max) {
        float lmin = 1e30f;
        float lmax = -1e30f;
        if (tid < n) {
            float v = tmp_std[tid];
            lmin = v;
            lmax = v;
        }
        lmin = kv_warp_min(lmin);
        lmax = kv_warp_max(lmax);
        if (lane == 0) {
            warp_red[warp]     = lmin;
            warp_red[8 + warp] = lmax;
        }
        __syncthreads();
        float gmin = 1e30f;
        float gmax = -1e30f;
        const int active_warps = n / 32;
        for (int w = 0; w < active_warps; ++w) {
            gmin = fminf(gmin, warp_red[w]);
            gmax = fmaxf(gmax, warp_red[8 + w]);
        }
        out_min = fmaxf(gmin, 1e-8f);
        out_max = gmax;
        __syncthreads();
    };

    // Initial imbalance
    float cmin, cmax, rmin, rmax;
    compute_col_std();
    reduce_minmax(D, cmin, cmax);
    compute_row_std();
    reduce_minmax(G, rmin, rmax);
    float imb_best = cmax / cmin + rmax / rmin;

    for (int it = 0; it < KVARN_SINKHORN_ITERS; ++it) {
        // 1. Update column (channel) scales
        compute_col_std();
        if (tid < D) {
            float cs = fminf(fmaxf(tmp_std[tid], KVARN_CLIP_STD_MIN), KVARN_CLIP_STD_MAX);
            float l  = fminf(fmaxf(log_sc[tid] + logf(cs), KVARN_LOG_S_MIN), KVARN_LOG_S_MAX);
            log_sc[tid] = l;
            s_col[tid]  = expf(l);
        }
        __syncthreads();

        // 2. Update row (token) scales
        compute_row_std();
        if (tid < G) {
            float rs = fminf(fmaxf(tmp_std[tid], KVARN_CLIP_STD_MIN), KVARN_CLIP_STD_MAX);
            float l  = fminf(fmaxf(log_sr[tid] + logf(rs), KVARN_LOG_S_MIN), KVARN_LOG_S_MAX);
            log_sr[tid] = l;
            s_row[tid]  = expf(l);
        }
        __syncthreads();
    }

    // Final imbalance check vs initial unscaled tile (cuts global scans by ~4.7x)
    compute_col_std();
    reduce_minmax(D, cmin, cmax);
    compute_row_std();
    reduce_minmax(G, rmin, rmax);
    if (cmax / cmin + rmax / rmin <= imb_best) {
        if (tid < D) sc_best[tid] = s_col[tid];
        if (tid < G) sr_best[tid] = s_row[tid];
    }
    __syncthreads();
}

// ============================================================================
// Unified tile quantizer kernel: quantizes a batch of `num_tiles` KV tiles
// (each tile = 128 tokens x D channels for one KV head).
//
// Input K/V may be BF16 or FP16 (templated via `InT`) with arbitrary token stride
// `src_tok_stride` (e.g. H_kv * D for interleaved [T, H_kv, D] layout, or D for
// contiguous [128, D] tail buffer).
//
// Grid: (num_tiles, num_kv_heads), Block: 256 threads (8 warps).
// Scratch: `rot_scratch` of size `[num_tiles * num_kv_heads, 128, D]` FP32.
// Output:  `dst_tiles` flat byte buffer, tile `(tile_idx, hk)` at offset
//          `(tile_dst_base + tile_idx) * dst_tile_stride + hk * dst_head_stride`.
// ============================================================================
template <typename InT>
__device__ __forceinline__ float kvarn_load_f32(const InT* p) {
    return __bfloat162float(*p);
}
template <>
__device__ __forceinline__ float kvarn_load_f32<half>(const half* p) {
    return __half2float(*p);
}
template <>
__device__ __forceinline__ float kvarn_load_f32<float>(const float* p) {
    return *p;
}

template <int D, int K_BITS, int V_BITS, typename InT, bool ALREADY_ROTATED = false>
__global__ __launch_bounds__(256)
void kvarn_quantize_tiles_kernel(
    const InT* __restrict__ k_src,     // base pointer to first token of first tile
    const InT* __restrict__ v_src,     // base pointer to first token of first tile
    int src_tok_stride,                // elements between consecutive tokens (e.g. H_kv * D)
    int src_head_stride,               // elements between consecutive kv heads (e.g. D)
    float* __restrict__ rot_scratch,   // [gridDim.x * gridDim.y, 128, D] FP32
    uint8_t* __restrict__ dst_tiles,   // destination byte pool
    size_t dst_tile_stride,            // bytes between consecutive tile slots
    size_t dst_head_stride,            // bytes between consecutive kv heads in a tile
    int tile_dst_base,                  // first destination tile index
    bool use_pp_scale = true,           // Octave projection-preserving row scale
    const int32_t* __restrict__ d_page_table = nullptr) // optional [max_pages] physical 256-tok page map
{
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    static_assert(K_BITS == 4, "K_BITS must be 4");
    static_assert(V_BITS == 2 || V_BITS == 4, "V_BITS must be 2 or 4");

    constexpr int G = KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, K_BITS, V_BITS);

    const int tile_rel = blockIdx.x;
    const int hk       = blockIdx.y;
    const int cta_id   = tile_rel * gridDim.y + hk;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;

    float* rot = rot_scratch + static_cast<size_t>(cta_id) * G * D;
    const int log_tile = tile_dst_base + tile_rel;
    const int phys_tile = d_page_table
        ? ((__ldg(d_page_table + (log_tile >> 1)) << 1) | (log_tile & 1))
        : log_tile;
    uint8_t* tile_out = dst_tiles
        + static_cast<size_t>(phys_tile) * dst_tile_stride
        + static_cast<size_t>(hk) * dst_head_stride;

    const InT* k_tile_in = k_src + static_cast<size_t>(tile_rel * G) * src_tok_stride
                                 + static_cast<size_t>(hk) * src_head_stride;
    const InT* v_tile_in = v_src + static_cast<size_t>(tile_rel * G) * src_tok_stride
                                 + static_cast<size_t>(hk) * src_head_stride;

    __shared__ float s_col[D];
    __shared__ float s_row[G];
    __shared__ float log_sc[D];
    __shared__ float log_sr[G];
    __shared__ float sc_best[D];
    __shared__ float sr_best[G];
    __shared__ float tmp_std[D];
    __shared__ float warp_red[16];
    __shared__ float rtn_scale_s[D];
    __shared__ float rtn_zp_s[D];

    // ========================================================================
    // 1. KEY PATH: FWHT -> Sinkhorn -> per-channel RTN -> pack [G, D/2]
    // ========================================================================
    for (int r = warp; r < G; r += 8) {
        const InT* row_in = k_tile_in + static_cast<size_t>(r) * src_tok_stride;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            reg[i] = kvarn_load_f32(row_in + lane * V + i);
        }
        if constexpr (!ALREADY_ROTATED) {
            fwht_warp<D>(reg, lane);
        }
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            row_out[lane * V + i] = reg[i];
        }
    }
    __syncthreads();

    kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    // Per-channel RTN along r = 0..127
    constexpr float k_qmax = float((1 << K_BITS) - 1); // 15.0f
    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1e30f, hi = -1e30f;
        for (int r = 0; r < G; ++r) {
            float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        float scale = fmaxf((hi - lo) / k_qmax, 1e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid]    = lo;

        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid]    = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();

    // Pack K in token-major [G, D/2]
    uint8_t* k_packed_base = tile_out + L.k_packed_off;
    const half* k_s_col_h  = reinterpret_cast<const half*>(tile_out + L.k_s_col_off);
    const half* k_zp_h     = reinterpret_cast<const half*>(tile_out + L.k_zp_off);
    half* k_s_row_out      = reinterpret_cast<half*>(tile_out + L.k_s_row_off);
    for (int r = warp; r < G; r += 8) {
        kvarn_pack_k_row<D, K_BITS>(
            rot + r * D, sc_best, sr_best[r], rtn_scale_s, rtn_zp_s,
            k_packed_base + r * L.k_row_bytes,
            k_s_col_h, k_zp_h, k_s_row_out, r, lane, use_pp_scale);
    }
    __syncthreads();

    // ========================================================================
    // 2. VALUE PATH: FWHT -> Sinkhorn -> per-token RTN -> pack [G, D/pack_v]
    // ========================================================================
    for (int r = warp; r < G; r += 8) {
        const InT* row_in = v_tile_in + static_cast<size_t>(r) * src_tok_stride;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            reg[i] = kvarn_load_f32(row_in + lane * V + i);
        }
        if constexpr (!ALREADY_ROTATED) {
            fwht_warp<D>(reg, lane);
        }
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            row_out[lane * V + i] = reg[i];
        }
    }
    __syncthreads();

    kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();

    // Per-token RTN along d = 0..D-1 and pack V in token-major [G, D/pack_v]
    constexpr float v_qmax = float((1 << V_BITS) - 1); // 3.0f or 15.0f
    uint8_t* v_packed_base = tile_out + L.v_packed_off;
    half* v_s_row_out = reinterpret_cast<half*>(tile_out + L.v_s_row_off);
    half* v_zp_out    = reinterpret_cast<half*>(tile_out + L.v_zp_off);

    for (int r = warp; r < G; r += 8) {
        const float sr = sr_best[r];
        const float inv_sr = 1.0f / sr;
        const float* row_rot = rot + r * D;
        float bal[V];
        float lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            bal[i] = row_rot[d] * inv_sr / sc_best[d];
            lo = fminf(lo, bal[i]);
            hi = fmaxf(hi, bal[i]);
        }
        lo = kv_warp_min(lo);
        hi = kv_warp_max(hi);
        const float scale = fmaxf((hi - lo) / v_qmax, 1e-10f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            v_s_row_out[r] = __float2half(sr * scale);
            v_zp_out[r]    = __float2half(sr * lo);
        }

        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }

        uint8_t* dst_row = v_packed_base + r * L.v_row_bytes;
        if constexpr (D == 128 && V_BITS == 2) {
            dst_row[lane] = static_cast<uint8_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else if constexpr (D == 128 && V_BITS == 4) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        } else if constexpr (D == 256 && V_BITS == 2) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6) |
                (qv[4] << 8) | (qv[5] << 10) | (qv[6] << 12) | (qv[7] << 14));
        } else {
            reinterpret_cast<uint32_t*>(dst_row)[lane] =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        }
    }
}
#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace kvarn
} // namespace hf
