#include "muse_glimmer_vision.hpp"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace hf {
namespace muse_glimmer {

namespace {

inline size_t raw_matrix_nbytes(uint32_t type, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (type == uint32_t(GgmlType::F32))  return n * 4ULL;
    if (type == uint32_t(GgmlType::F16) || type == uint32_t(GgmlType::BF16)) return n * 2ULL;
    if (type == uint32_t(GgmlType::Q4_1)) return static_cast<size_t>(rows) * static_cast<size_t>(cols / 32) * 20ULL;
    if (type == uint32_t(GgmlType::Q8_0)) return static_cast<size_t>(rows) * static_cast<size_t>(cols / 32) * 34ULL;
    return 0;
}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
    const uint16_t u = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(u));
}

__global__ void mg_vit_dequant_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void mg_vit_dequant_f16_to_bf16_kernel(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}

__global__ void mg_vit_dequant_q4_1_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int total_blocks)
{
    // 16 threads per Q4_1 block (32 elements -> 2 elements/thread, coalesced writes).
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = tid >> 4;
    if (b >= total_blocks) return;
    const int j = tid & 15;
    const uint8_t* bp = src + static_cast<size_t>(b) * 20ULL;
    const float d = load_f16_unaligned(bp);
    const float m = load_f16_unaligned(bp + 2);
    const uint8_t byte = bp[4 + j];
    const float v0 = static_cast<float>(byte & 0x0Fu) * d + m;
    const float v1 = static_cast<float>(byte >> 4) * d + m;
    const size_t base = static_cast<size_t>(b) * 32ULL;
    dst[base + j]      = __float2bfloat16(v0);
    dst[base + j + 16] = __float2bfloat16(v1);
}

__global__ void mg_vit_dequant_q8_0_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int total_blocks)
{
    // 32 threads per Q8_0 block (32 elements -> 1 element/thread, coalesced writes).
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = tid >> 5;
    if (b >= total_blocks) return;
    const int j = tid & 31;
    const uint8_t* bp = src + static_cast<size_t>(b) * 34ULL;
    const float d = load_f16_unaligned(bp);
    const int8_t q = static_cast<int8_t>(bp[2 + j]);
    dst[static_cast<size_t>(b) * 32ULL + j] = __float2bfloat16(static_cast<float>(q) * d);
}

// Step 1: Patch embed Conv3d (C=3, tp=2, P x P) + interpolated pos_embed -> x_raster[N, H] FP32.
// Grid: N blocks (1 block per patch), Block: 256 threads, Dynamic SMEM: 2 * w_plane * sizeof(float).
__global__ void mg_vit_patch_embed_kernel(
    const float* __restrict__ pixels,
    const float* __restrict__ w0,
    const float* __restrict__ w1, // nullptr if single temporal weight
    const float* __restrict__ pos_embed, // [seg_len, H]
    float* __restrict__ x_raster,        // [N, H]
    int N, int seg_len, int gw, int width, int height,
    int TP, int P, int C, int H)
{
    const int p = blockIdx.x;
    if (p >= N) return;
    const int tid = threadIdx.x;
    const int w_plane = C * P * P;

    extern __shared__ float smem[];
    float* patch0 = smem;
    float* patch1 = smem + w_plane;

    const int t = p / seg_len;
    const int rem = p % seg_len;
    const int gy = rem / gw;
    const int gx = rem % gw;
    const size_t frame_elems = static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL;
    const float* f0 = pixels + static_cast<size_t>(t) * static_cast<size_t>(TP) * frame_elems;
    const float* f1 = (TP >= 2) ? (f0 + frame_elems) : f0;

    const int pp_area = P * P;
    for (int idx = tid; idx < w_plane; idx += blockDim.x) {
        const int c = idx / pp_area;
        const int pi = idx % pp_area;
        const int py = pi / P;
        const int px = pi % P;
        const size_t off = (static_cast<size_t>(gy * P + py) * static_cast<size_t>(width) +
                            static_cast<size_t>(gx * P + px)) * 3ULL + static_cast<size_t>(c);
        patch0[idx] = f0[off];
        patch1[idx] = f1[off];
    }
    __syncthreads();

    float* xrow = x_raster + static_cast<size_t>(p) * static_cast<size_t>(H);
    const float* prow = pos_embed + static_cast<size_t>(rem) * static_cast<size_t>(H);
    for (int o = tid; o < H; o += blockDim.x) {
        const float* rw0 = w0 + static_cast<size_t>(o) * static_cast<size_t>(w_plane);
        float acc = 0.0f;
        if (w1 != nullptr) {
            const float* rw1 = w1 + static_cast<size_t>(o) * static_cast<size_t>(w_plane);
            for (int j = 0; j < w_plane; ++j) {
                acc = fmaf(rw0[j], patch0[j], acc);
                acc = fmaf(rw1[j], patch1[j], acc);
            }
        } else {
            for (int j = 0; j < w_plane; ++j) {
                acc = fmaf(rw0[j], 0.5f * (patch0[j] + patch1[j]), acc);
            }
        }
        xrow[o] = acc + prow[o];
    }
}

// LayerNorm(x) with optional gather (`perm_gather != nullptr`: read row perm[wi], write row wi)
// or scatter (`perm_scatter != nullptr`: read row wi, write row perm[wi]).
// Writes to `out_f32` (if non-null) and/or `out_bf16` (if non-null).
// Grid: N blocks, Block: 256 threads.
__global__ void mg_vit_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ perm_gather,
    const int32_t* __restrict__ perm_scatter,
    int N, int H, float eps)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;

    const int src_row = perm_gather ? perm_gather[row] : row;
    const int dst_row = perm_scatter ? perm_scatter[row] : row;
    const float* xr = x + static_cast<size_t>(src_row) * static_cast<size_t>(H);

    __shared__ float s_sum[256];
    float local_sum = 0.0f;
    for (int c = tid; c < H; c += 256) local_sum += xr[c];
    s_sum[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    const float mean = s_sum[0] / static_cast<float>(H);

    float local_var = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float d = xr[c] - mean;
        local_var += d * d;
    }
    s_sum[tid] = local_var;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s_sum[0] / static_cast<float>(H) + eps);

    float* yf = out_f32 ? (out_f32 + static_cast<size_t>(dst_row) * static_cast<size_t>(H)) : nullptr;
    __nv_bfloat16* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(dst_row) * static_cast<size_t>(H)) : nullptr;
    for (int c = tid; c < H; c += 256) {
        const float v = (xr[c] - mean) * inv * w[c] + b[c];
        if (yf) yf[c] = v;
        if (yb) yb[c] = __float2bfloat16(v);
    }
}

// Add bias to V[N, H] in-place, and add bias + apply 1-indexed 2D axial RoPE to Q[N, H] and K[N, H].
// Grid: dim3(N, nheads), Block: 64 threads (handles up to hd <= 128, n_freq <= 32).
__global__ void mg_vit_qkv_bias_rope2d_kernel(
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ q_b,
    const float* __restrict__ k_b,
    const float* __restrict__ v_b,
    const float* __restrict__ rope_cos, // [N, hd_half]
    const float* __restrict__ rope_sin, // [N, hd_half]
    int N, int H, int nheads, int hd)
{
    const int wi = blockIdx.x;
    const int h = blockIdx.y;
    if (wi >= N || h >= nheads) return;
    const int tid = threadIdx.x;
    const int hd_half = hd >> 1;
    const int n_freq = hd_half >> 1;
    const int h_off = h * hd;
    const size_t base = static_cast<size_t>(wi) * static_cast<size_t>(H) + static_cast<size_t>(h_off);

    // Add V bias across all hd elements.
    for (int d = tid; d < hd; d += blockDim.x) {
        v_buf[base + d] += v_b[h_off + d];
    }

    // Add Q/K bias and apply 2D axial RoPE in pairs (2i, 2i+1) for first half & second half.
    if (tid < n_freq) {
        const float* cs = rope_cos + static_cast<size_t>(wi) * static_cast<size_t>(hd_half);
        const float* sn = rope_sin + static_cast<size_t>(wi) * static_cast<size_t>(hd_half);

        const int d0 = 2 * tid;
        const int d1 = d0 + 1;
        const float cw = cs[tid], sw = sn[tid];
        const float q0 = q_buf[base + d0] + q_b[h_off + d0];
        const float q1 = q_buf[base + d1] + q_b[h_off + d1];
        q_buf[base + d0] = q0 * cw - q1 * sw;
        q_buf[base + d1] = q0 * sw + q1 * cw;
        const float k0 = k_buf[base + d0] + k_b[h_off + d0];
        const float k1 = k_buf[base + d1] + k_b[h_off + d1];
        k_buf[base + d0] = k0 * cw - k1 * sw;
        k_buf[base + d1] = k0 * sw + k1 * cw;

        const int e0 = hd_half + 2 * tid;
        const int e1 = e0 + 1;
        const float ch = cs[n_freq + tid], sh = sn[n_freq + tid];
        const float qh0 = q_buf[base + e0] + q_b[h_off + e0];
        const float qh1 = q_buf[base + e1] + q_b[h_off + e1];
        q_buf[base + e0] = qh0 * ch - qh1 * sh;
        q_buf[base + e1] = qh0 * sh + qh1 * ch;
        const float kh0 = k_buf[base + e0] + k_b[h_off + e0];
        const float kh1 = k_buf[base + e1] + k_b[h_off + e1];
        k_buf[base + e0] = kh0 * ch - kh1 * sh;
        k_buf[base + e1] = kh0 * sh + kh1 * ch;
    }
}

__device__ __forceinline__ float subwarp32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    // XOR with 16,8,4,2,1 never crosses the 32-lane boundary on wave32 or wave64.
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
#else
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
#endif
    return v;
}

// Flash-style tiled bidirectional attention over variable-length segments.
// `tile_meta`: [num_tiles, 3] = (seg_begin, seg_end, q_start) where q_start..min(q_start+4, seg_end)
// all belong to the exact same segment [seg_begin, seg_end).
// Grid: dim3(num_tiles, nheads), Block: 128 threads (4 x 32-lane query rows).
// Dynamic SMEM: 2 * 32 * hd * sizeof(float).
__global__ void mg_vit_segment_attn_to_bf16_kernel(
    const float* __restrict__ q_buf, // [N, H]
    const float* __restrict__ k_buf, // [N, H]
    const float* __restrict__ v_buf, // [N, H]
    const int32_t* __restrict__ tile_meta, // [num_tiles * 3]
    __nv_bfloat16* __restrict__ out_bf16,  // [N, H]
    int num_tiles, int H, int nheads, int hd, float inv_sqrt_hd)
{
    const int tile_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tile_idx >= num_tiles || h >= nheads) return;

    const int sb = tile_meta[tile_idx * 3 + 0];
    const int se = tile_meta[tile_idx * 3 + 1];
    const int q0 = tile_meta[tile_idx * 3 + 2];

    const int tid = threadIdx.x;
    const int q_local = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int q_idx = q0 + q_local;
    const bool q_valid = (q_idx < se);
    const int h_off = h * hd;

    constexpr int kKTile = 32;
    extern __shared__ float smem[];
    float* s_k = smem;                     // [32, hd]
    float* s_v = smem + kKTile * hd;       // [32, hd]

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_r = 0;
    for (int d = lane; d < hd && n_r < 4; d += 32, ++n_r) {
        if (q_valid) {
            q_reg[n_r] = q_buf[static_cast<size_t>(q_idx) * static_cast<size_t>(H) + h_off + d] * inv_sqrt_hd;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int kt = sb; kt < se; kt += kKTile) {
        const int klen = min(kKTile, se - kt);
        const int total_elems = klen * hd;
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int ki = idx / hd;
            const int d = idx - ki * hd;
            const size_t src_off = static_cast<size_t>(kt + ki) * static_cast<size_t>(H) + h_off + d;
            s_k[idx] = k_buf[src_off];
            s_v[idx] = v_buf[src_off];
        }
        __syncthreads();

        if (q_valid) {
            for (int ki = 0; ki < klen; ++ki) {
                const float* kr = s_k + ki * hd;
                float dot = 0.0f;
                for (int r = 0; r < n_r; ++r) {
                    dot = fmaf(q_reg[r], kr[lane + r * 32], dot);
                }
                dot = subwarp32_sum(dot);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                const float* vr = s_v + ki * hd;
                for (int r = 0; r < n_r; ++r) {
                    acc[r] = fmaf(acc[r], alpha, p * vr[lane + r * 32]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid && l_i > 0.0f) {
        const float inv_l = 1.0f / l_i;
        __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(q_idx) * static_cast<size_t>(H) + h_off;
        for (int r = 0; r < n_r; ++r) {
            dst[lane + r * 32] = __float2bfloat16(acc[r] * inv_l);
        }
    }
}

// x[i] += y[i] + bias[i % cols]
__global__ void mg_vit_add_bias_residual_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ bias,
    int rows, int cols)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (idx >= total) return;
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));
    x[idx] += y[idx] + (bias ? bias[c] : 0.0f);
}

// dst_bf16[i] = gelu_exact(src_f32[i] + bias[i % cols])
__global__ void mg_vit_gelu_bias_f32_to_bf16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst,
    int rows, int cols)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (idx >= total) return;
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));
    const float v = src[idx] + (bias ? bias[c] : 0.0f);
    const float g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    dst[idx] = __float2bfloat16(g);
}

// Optional video pf x pf average pool + channel-outer 2x2 pixel_shuffle -> BF16 [N_out, M4].
// Grid: N_out blocks, Block: 256 threads.
__global__ void mg_vit_pool_shuffle_to_bf16_kernel(
    const float* __restrict__ x_raster, // [T * gh * gw, H]
    __nv_bfloat16* __restrict__ merged, // [N_out, H * merge * merge]
    int T, int gh, int gw, int pf, int merge, int H)
{
    const int pgh = gh / pf;
    const int pgw = gw / pf;
    const int mgh = pgh / merge;
    const int mgw = pgw / merge;
    const int N_out = T * mgh * mgw;
    const int q = blockIdx.x;
    if (q >= N_out) return;

    const int t = q / (mgh * mgw);
    const int rem = q % (mgh * mgw);
    const int my = rem / mgw;
    const int mx = rem % mgw;
    const int m2 = merge * merge;
    const int M4 = H * m2;
    const int seg_len = gh * gw;
    const float inv_pf2 = 1.0f / static_cast<float>(pf * pf);

    __nv_bfloat16* dst = merged + static_cast<size_t>(q) * static_cast<size_t>(M4);
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        for (int sy = 0; sy < merge; ++sy) {
            for (int sx = 0; sx < merge; ++sx) {
                const int py = my * merge + sy;
                const int px = mx * merge + sx;
                float val = 0.0f;
                if (pf == 1) {
                    val = x_raster[static_cast<size_t>(t * seg_len + py * gw + px) * static_cast<size_t>(H) + c];
                } else {
                    for (int dy = 0; dy < pf; ++dy) {
                        for (int dx = 0; dx < pf; ++dx) {
                            val += x_raster[static_cast<size_t>(t * seg_len + (py * pf + dy) * gw + (px * pf + dx)) * static_cast<size_t>(H) + c];
                        }
                    }
                    val *= inv_pf2;
                }
                dst[c * m2 + (sy * merge + sx)] = __float2bfloat16(val);
            }
        }
    }
}

// Weightless RMSNorm in-place on [N_out, H_out] FP32 (perception_emb_norm).
// Grid: N_out blocks, Block: 256 threads.
__global__ void mg_vit_rmsnorm_weightless_f32_kernel(
    float* __restrict__ x, int N_out, int H_out, float eps)
{
    const int row = blockIdx.x;
    if (row >= N_out) return;
    const int tid = threadIdx.x;
    float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(H_out);

    __shared__ float s_ss[256];
    float local_ss = 0.0f;
    for (int c = tid; c < H_out; c += 256) {
        const float v = xr[c];
        local_ss += v * v;
    }
    s_ss[tid] = local_ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_ss[tid] += s_ss[tid + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s_ss[0] / static_cast<float>(H_out) + eps);
    for (int c = tid; c < H_out; c += 256) {
        xr[c] *= inv;
    }
}

} // namespace

struct MuseGlimmerVisionTower::GpuContext {
    int device_id = 0;
    int max_patches = 0;
    int mlp_strip = 1024;
    size_t max_raw_bytes = 0;
    size_t max_w_elems = 0;
    size_t arena_bytes = 0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    StaticGpuArena arena;

    // Weight streaming scratch
    uint8_t* d_w_raw = nullptr;
    __nv_bfloat16* d_w_bf16 = nullptr;

    // Static small F32 tensors uploaded once at init_gpu()
    float* d_patch_w0 = nullptr;
    float* d_patch_w1 = nullptr; // nullptr if patch_embed_w1_ empty
    float* d_pre_ln_w = nullptr;
    float* d_pre_ln_b = nullptr;
    float* d_post_ln_w = nullptr;
    float* d_post_ln_b = nullptr;
    struct BlockBufs {
        float* norm1_w = nullptr;
        float* norm1_b = nullptr;
        float* norm2_w = nullptr;
        float* norm2_b = nullptr;
        float* q_b = nullptr;
        float* k_b = nullptr;
        float* v_b = nullptr;
        float* out_b = nullptr;
        float* fc1_b = nullptr;
        float* fc2_b = nullptr;
    };
    std::vector<BlockBufs> blocks;

    // Activation & per-call metadata buffers
    float* d_x = nullptr;            // [max_patches, H]
    float* d_normed = nullptr;       // [max_patches, H] (also x_raster / proj_out)
    float* d_qkv_pool = nullptr;     // [>= max(3*max_patches*H, mlp_strip*I, (max_patches/4)*H_out)]
    __nv_bfloat16* d_a_bf16 = nullptr; // [max(max_patches*H, mlp_strip*I, (max_patches/4)*M4)]
    float* d_pos = nullptr;          // [max_patches, H]
    float* d_rope_cos = nullptr;     // [max_patches, hd/2]
    float* d_rope_sin = nullptr;     // [max_patches, hd/2]
    int32_t* d_sp_perm = nullptr;    // [max_patches]
    int32_t* d_win_tiles = nullptr;  // [max_patches * 3]
    int32_t* d_full_tiles = nullptr; // [max_patches * 3]

    ~GpuContext() {
        if (cublas) { (void)cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    }
};

void MuseGlimmerVisionTower::release_gpu() {
    if (gpu_ctx_ != nullptr) {
        (void)cudaSetDevice(gpu_ctx_->device_id);
        delete gpu_ctx_;
        gpu_ctx_ = nullptr;
    }
}

bool MuseGlimmerVisionTower::init_gpu(int device_id) {
    release_gpu();
    if (!loaded_) return false;
    if (const char* env_cpu = std::getenv("NEFON_VISION_CPU"); env_cpu && env_cpu[0] && std::atoi(env_cpu) != 0) {
        return false;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || device_id < 0 || device_id >= dev_count) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaSetDevice(device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int P = cfg_.patch_size;
    const int C = cfg_.in_channels;
    const int hd = H / std::max(1, cfg_.num_heads);
    const int merge = cfg_.spatial_merge_size;
    const int M4 = merge * merge * H;
    const int PH = cfg_.projector_hidden_size;
    const int H_out = cfg_.out_hidden_size;
    if (hd > 128 || (hd & 3) != 0) {
        return false;
    }

    size_t max_raw_bytes = 0;
    size_t max_w_elems = 0;
    auto track_mat = [&](const RawMatrix& m) {
        const size_t nb = raw_matrix_nbytes(m.type, m.rows, m.cols);
        const size_t ne = static_cast<size_t>(std::max(0, m.rows)) * static_cast<size_t>(std::max(0, m.cols));
        if (nb > max_raw_bytes) max_raw_bytes = nb;
        if (ne > max_w_elems) max_w_elems = ne;
    };
    for (const auto& b : blocks_) {
        track_mat(b.q_w); track_mat(b.k_w); track_mat(b.v_w); track_mat(b.out_w);
        track_mat(b.fc1_w); track_mat(b.fc2_w);
    }
    track_mat(mm0_w_); track_mat(mm1_w_); track_mat(mm2_w_);
    if (max_raw_bytes == 0 || max_w_elems == 0) return false;

    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const size_t static_f32_elems =
        patch_embed_w0_.size() + patch_embed_w1_.size() +
        pre_ln_w_.size() + pre_ln_b_.size() + post_ln_w_.size() + post_ln_b_.size() +
        blocks_.size() * (8ULL * static_cast<size_t>(H) + static_cast<size_t>(I) + static_cast<size_t>(H));

    auto mlp_strip_for = [](int np) -> int {
        return (np >= 6144) ? 3072 : 1536;
    };

    auto estimate_arena = [&](int np) -> size_t {
        const int mlp_strip = mlp_strip_for(np);
        const int n_out_max = std::max(1, np / (merge * merge));
        const size_t qkv_elems = std::max<size_t>({
            size_t(3) * static_cast<size_t>(np) * static_cast<size_t>(H),
            static_cast<size_t>(mlp_strip) * static_cast<size_t>(I),
            static_cast<size_t>(n_out_max) * static_cast<size_t>(std::max(PH, H_out)),
            static_cast<size_t>(np) * static_cast<size_t>(cfg_.temporal_patch_size) *
                static_cast<size_t>(P) * static_cast<size_t>(P) * static_cast<size_t>(C)
        });
        const size_t a_bf16_elems = std::max({
            static_cast<size_t>(np) * static_cast<size_t>(H),
            static_cast<size_t>(mlp_strip) * static_cast<size_t>(I),
            static_cast<size_t>(n_out_max) * static_cast<size_t>(std::max(M4, PH))
        });
        const size_t bytes =
            max_raw_bytes +
            max_w_elems * sizeof(__nv_bfloat16) +
            static_f32_elems * sizeof(float) +
            3ULL * static_cast<size_t>(np) * static_cast<size_t>(H) * sizeof(float) + // x, normed, pos
            qkv_elems * sizeof(float) +
            a_bf16_elems * sizeof(__nv_bfloat16) +
            2ULL * static_cast<size_t>(np) * static_cast<size_t>(hd / 2) * sizeof(float) + // rope cos/sin
            7ULL * static_cast<size_t>(np) * sizeof(int32_t) + // sp_perm + win_tiles + full_tiles
            (8ULL << 20); // alignment headroom
        return (bytes + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
    };

    int want_patches = 6144;
    if (const char* ep = std::getenv("NEFON_VISION_GPU_MAX_PATCHES"); ep && ep[0]) {
        want_patches = std::clamp(std::atoi(ep), 256, 16384);
    } else if (free_mem >= (1200ULL << 20)) {
        want_patches = 8192;
    } else if (free_mem < (640ULL << 20)) {
        want_patches = 4096;
    }

    const size_t safety_margin = 96ULL << 20;
    size_t arena_bytes = estimate_arena(want_patches);
    while (want_patches > 2048 && arena_bytes + safety_margin > free_mem) {
        want_patches = std::max(2048, want_patches - 1024);
        arena_bytes = estimate_arena(want_patches);
    }
    if (arena_bytes + safety_margin > free_mem) {
        std::fprintf(stderr,
            "[MuseGlimmerVision] GPU ViT skipped: need %.1f MiB (+96 MiB margin), free=%.1f MiB -> staying on CPU\n",
            double(arena_bytes) / (1024.0 * 1024.0), double(free_mem) / (1024.0 * 1024.0));
        return false;
    }

    const int mlp_strip = mlp_strip_for(want_patches);
    std::unique_ptr<GpuContext> ctx(new GpuContext());
    ctx->device_id = device_id;
    ctx->max_patches = want_patches;
    ctx->mlp_strip = mlp_strip;
    ctx->max_raw_bytes = max_raw_bytes;
    ctx->max_w_elems = max_w_elems;
    ctx->arena_bytes = arena_bytes;

    try {
        HF_CUDA_CHECK(cudaStreamCreate(&ctx->stream));
        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
        if (cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasSetStream failed");
        }

        ctx->arena.init(device_id, arena_bytes);

        ctx->d_w_raw  = ctx->arena.alloc_typed<uint8_t>(max_raw_bytes, "mg_vit_wraw", 256);
        ctx->d_w_bf16 = ctx->arena.alloc_typed<__nv_bfloat16>(max_w_elems, "mg_vit_wbf16", 256);

        auto upload_vec = [&](const std::vector<float>& v, const char* tag) -> float* {
            if (v.empty()) return nullptr;
            float* p = ctx->arena.alloc_typed<float>(v.size(), tag, 256);
            HF_CUDA_CHECK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
            return p;
        };

        ctx->d_patch_w0 = upload_vec(patch_embed_w0_, "mg_vit_pw0");
        ctx->d_patch_w1 = upload_vec(patch_embed_w1_, "mg_vit_pw1");
        ctx->d_pre_ln_w = upload_vec(pre_ln_w_, "mg_vit_prelnw");
        ctx->d_pre_ln_b = upload_vec(pre_ln_b_, "mg_vit_prelnb");
        ctx->d_post_ln_w = upload_vec(post_ln_w_, "mg_vit_postlnw");
        ctx->d_post_ln_b = upload_vec(post_ln_b_, "mg_vit_postlnb");

        ctx->blocks.resize(blocks_.size());
        for (size_t l = 0; l < blocks_.size(); ++l) {
            const auto& b = blocks_[l];
            auto& db = ctx->blocks[l];
            db.norm1_w = upload_vec(b.norm1_w, "mg_vit_n1w");
            db.norm1_b = upload_vec(b.norm1_b, "mg_vit_n1b");
            db.norm2_w = upload_vec(b.norm2_w, "mg_vit_n2w");
            db.norm2_b = upload_vec(b.norm2_b, "mg_vit_n2b");
            db.q_b     = upload_vec(b.q_b,     "mg_vit_qb");
            db.k_b     = upload_vec(b.k_b,     "mg_vit_kb");
            db.v_b     = upload_vec(b.v_b,     "mg_vit_vb");
            db.out_b   = upload_vec(b.out_b,   "mg_vit_ob");
            db.fc1_b   = upload_vec(b.fc1_b,   "mg_vit_f1b");
            db.fc2_b   = upload_vec(b.fc2_b,   "mg_vit_f2b");
        }

        const int n_out_max = std::max(1, want_patches / (merge * merge));
        const size_t qkv_elems = std::max<size_t>({
            size_t(3) * static_cast<size_t>(want_patches) * static_cast<size_t>(H),
            static_cast<size_t>(mlp_strip) * static_cast<size_t>(I),
            static_cast<size_t>(n_out_max) * static_cast<size_t>(std::max(PH, H_out)),
            static_cast<size_t>(want_patches) * static_cast<size_t>(cfg_.temporal_patch_size) *
                static_cast<size_t>(P) * static_cast<size_t>(P) * static_cast<size_t>(C)
        });
        const size_t a_bf16_elems = std::max({
            static_cast<size_t>(want_patches) * static_cast<size_t>(H),
            static_cast<size_t>(mlp_strip) * static_cast<size_t>(I),
            static_cast<size_t>(n_out_max) * static_cast<size_t>(std::max(M4, PH))
        });

        ctx->d_x          = ctx->arena.alloc_typed<float>(static_cast<size_t>(want_patches) * static_cast<size_t>(H), "mg_vit_x", 256);
        ctx->d_normed     = ctx->arena.alloc_typed<float>(static_cast<size_t>(want_patches) * static_cast<size_t>(H), "mg_vit_norm", 256);
        ctx->d_qkv_pool   = ctx->arena.alloc_typed<float>(qkv_elems, "mg_vit_qkv", 256);
        ctx->d_a_bf16     = ctx->arena.alloc_typed<__nv_bfloat16>(a_bf16_elems, "mg_vit_abf16", 256);
        ctx->d_pos        = ctx->arena.alloc_typed<float>(static_cast<size_t>(want_patches) * static_cast<size_t>(H), "mg_vit_pos", 256);
        ctx->d_rope_cos   = ctx->arena.alloc_typed<float>(static_cast<size_t>(want_patches) * static_cast<size_t>(hd / 2), "mg_vit_rcos", 256);
        ctx->d_rope_sin   = ctx->arena.alloc_typed<float>(static_cast<size_t>(want_patches) * static_cast<size_t>(hd / 2), "mg_vit_rsin", 256);
        ctx->d_sp_perm    = ctx->arena.alloc_typed<int32_t>(static_cast<size_t>(want_patches), "mg_vit_perm", 256);
        ctx->d_win_tiles  = ctx->arena.alloc_typed<int32_t>(static_cast<size_t>(want_patches) * 3ULL, "mg_vit_wtiles", 256);
        ctx->d_full_tiles = ctx->arena.alloc_typed<int32_t>(static_cast<size_t>(want_patches) * 3ULL, "mg_vit_ftiles", 256);

        ctx->arena.freeze();
        HF_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[MuseGlimmerVision] GPU ViT init failed (%s) -> falling back to CPU\n", e.what());
        return false;
    }

    gpu_ctx_ = ctx.release();
    std::fprintf(stderr,
        "[MuseGlimmerVision] GPU ViT ready on device %d (streaming BF16 GEMM, max_patches=%d, arena=%.1f MiB)\n",
        device_id, want_patches, double(gpu_ctx_->arena.used()) / (1024.0 * 1024.0));
    return true;
}

bool MuseGlimmerVisionTower::embed_gpu(const PreprocessedClip& pp, bool is_video, std::vector<float>& out) const {
    if (!gpu_ctx_ || !loaded_) return false;

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int P = cfg_.patch_size;
    const int TP = cfg_.temporal_patch_size;
    const int C = cfg_.in_channels;
    const int gh = pp.height / P;
    const int gw = pp.width / P;
    const int T = pp.temporal_patches;
    const int seg_len = gh * gw;
    const int N = T * seg_len;
    const int merge = cfg_.spatial_merge_size;

    if (N <= 0 || N > gpu_ctx_->max_patches) {
        return false; // oversized video -> seamless CPU fallback
    }
    if (gh < merge || gw < merge || (gh % merge) != 0 || (gw % merge) != 0 || T < 1) {
        return false;
    }

    const int pf = (is_video && cfg_.video_pool_factor > 1 &&
                    (gh % (merge * cfg_.video_pool_factor) == 0) &&
                    (gw % (merge * cfg_.video_pool_factor) == 0))
                   ? cfg_.video_pool_factor : 1;
    const int pgh = gh / pf;
    const int pgw = gw / pf;
    const int mgh = pgh / merge;
    const int mgw = pgw / merge;
    const int M4 = merge * merge * H;
    const int PH = cfg_.projector_hidden_size;
    const int N_out = T * mgh * mgw;
    const int H_out = cfg_.out_hidden_size;

    const int nheads = cfg_.num_heads;
    const int hd = H / nheads;
    const int hd_half = hd / 2;
    const int n_freq = hd_half / 2;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));

    const auto t0 = std::chrono::steady_clock::now();
    HF_CUDA_CHECK(cudaSetDevice(gpu_ctx_->device_id));
    cudaStream_t st = gpu_ctx_->stream;

    // Host-side lightweight metadata precompute (< 1 ms)
    std::vector<float> pos;
    interp_pos_embed_muse(pos_embed_.data(), cfg_.pos_grid, H, gh, gw, pos, cfg_.swap_pos_wh);

    std::vector<int> sp_perm;
    std::vector<std::pair<int, int>> win_bounds;
    build_window_perm(T, gh, gw, cfg_.pos_grid, sp_perm, win_bounds);

    std::vector<std::pair<int, int>> full_bounds;
    full_bounds.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) full_bounds.push_back({t * seg_len, (t + 1) * seg_len});

    auto build_tiles = [](const std::vector<std::pair<int, int>>& bounds) {
        std::vector<int32_t> meta;
        for (const auto& b : bounds) {
            for (int q0 = b.first; q0 < b.second; q0 += 4) {
                meta.push_back(static_cast<int32_t>(b.first));
                meta.push_back(static_cast<int32_t>(b.second));
                meta.push_back(static_cast<int32_t>(q0));
            }
        }
        return meta;
    };
    const std::vector<int32_t> win_tiles = build_tiles(win_bounds);
    const std::vector<int32_t> full_tiles = build_tiles(full_bounds);
    const int n_win_tiles = static_cast<int>(win_tiles.size() / 3);
    const int n_full_tiles = static_cast<int>(full_tiles.size() / 3);
    if (n_win_tiles > gpu_ctx_->max_patches || n_full_tiles > gpu_ctx_->max_patches) {
        return false;
    }

    std::vector<float> inv_freq(static_cast<size_t>(n_freq));
    for (int i = 0; i < n_freq; ++i) {
        inv_freq[static_cast<size_t>(i)] = std::pow(
            cfg_.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd_half));
    }
    std::vector<float> rope_cos(static_cast<size_t>(N) * static_cast<size_t>(hd_half));
    std::vector<float> rope_sin(static_cast<size_t>(N) * static_cast<size_t>(hd_half));
    for (int wi = 0; wi < N; ++wi) {
        const int p = sp_perm[static_cast<size_t>(wi)];
        const int rem = p % seg_len;
        const int gy = rem / gw;
        const int gx = rem % gw;
        const float pos_w = static_cast<float>(gx + 1);
        const float pos_h = static_cast<float>(gy + 1);
        for (int d = 0; d < hd_half; ++d) {
            const float coord = (d < n_freq) ? pos_w : pos_h;
            const float ang = coord * inv_freq[static_cast<size_t>(d % n_freq)];
            rope_cos[static_cast<size_t>(wi) * static_cast<size_t>(hd_half) + static_cast<size_t>(d)] = std::cos(ang);
            rope_sin[static_cast<size_t>(wi) * static_cast<size_t>(hd_half) + static_cast<size_t>(d)] = std::sin(ang);
        }
    }

    std::vector<int32_t> sp_perm32(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) sp_perm32[static_cast<size_t>(i)] = static_cast<int32_t>(sp_perm[static_cast<size_t>(i)]);

    // Upload pixels (into d_qkv_pool, unused during Step 1) and per-call metadata
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_qkv_pool, pp.pixels.data(),
                                  pp.pixels.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_pos, pos.data(),
                                  pos.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_rope_cos, rope_cos.data(),
                                  rope_cos.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_rope_sin, rope_sin.data(),
                                  rope_sin.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_sp_perm, sp_perm32.data(),
                                  sp_perm32.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_win_tiles, win_tiles.data(),
                                  win_tiles.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_full_tiles, full_tiles.data(),
                                  full_tiles.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Step 1: Patch embed Conv3d + pos_embed -> d_normed (x_raster)
    {
        const size_t smem_bytes = 2ULL * static_cast<size_t>(C * P * P) * sizeof(float);
        mg_vit_patch_embed_kernel<<<N, 256, smem_bytes, st>>>(
            gpu_ctx_->d_qkv_pool, gpu_ctx_->d_patch_w0, gpu_ctx_->d_patch_w1,
            gpu_ctx_->d_pos, gpu_ctx_->d_normed,
            N, seg_len, gw, pp.width, pp.height, TP, P, C, H);
    }

    // Step 2: ln_pre + gather permute into window order -> d_x
    mg_vit_layernorm_kernel<<<N, 256, 0, st>>>(
        gpu_ctx_->d_normed, gpu_ctx_->d_pre_ln_w, gpu_ctx_->d_pre_ln_b,
        gpu_ctx_->d_x, nullptr,
        gpu_ctx_->d_sp_perm, nullptr,
        N, H, cfg_.ln_eps);

    // Helper: stream raw quantized weight matrix [W.rows, W.cols] -> dequant to d_w_bf16 -> BF16 GEMM to F32 out.
    auto stream_gemm_bf16_to_f32 = [&](const RawMatrix& W, const __nv_bfloat16* d_A, int M, float* d_C) {
        const size_t nbytes = raw_matrix_nbytes(W.type, W.rows, W.cols);
        const size_t nelems = static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols);
        if (W.type == uint32_t(GgmlType::BF16)) {
            HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_w_bf16, W.ptr, nbytes, cudaMemcpyHostToDevice, st));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(gpu_ctx_->d_w_raw, W.ptr, nbytes, cudaMemcpyHostToDevice, st));
            if (W.type == uint32_t(GgmlType::Q4_1)) {
                const int nblk = W.rows * (W.cols / 32);
                const int total_thr = nblk * 16;
                mg_vit_dequant_q4_1_to_bf16_kernel<<<(total_thr + 255) / 256, 256, 0, st>>>(
                    gpu_ctx_->d_w_raw, gpu_ctx_->d_w_bf16, nblk);
            } else if (W.type == uint32_t(GgmlType::Q8_0)) {
                const int nblk = W.rows * (W.cols / 32);
                const int total_thr = nblk * 32;
                mg_vit_dequant_q8_0_to_bf16_kernel<<<(total_thr + 255) / 256, 256, 0, st>>>(
                    gpu_ctx_->d_w_raw, gpu_ctx_->d_w_bf16, nblk);
            } else if (W.type == uint32_t(GgmlType::F16)) {
                mg_vit_dequant_f16_to_bf16_kernel<<<static_cast<int>((nelems + 255) / 256), 256, 0, st>>>(
                    reinterpret_cast<const __half*>(gpu_ctx_->d_w_raw), gpu_ctx_->d_w_bf16, nelems);
            } else if (W.type == uint32_t(GgmlType::F32)) {
                mg_vit_dequant_f32_to_bf16_kernel<<<static_cast<int>((nelems + 255) / 256), 256, 0, st>>>(
                    reinterpret_cast<const float*>(gpu_ctx_->d_w_raw), gpu_ctx_->d_w_bf16, nelems);
            } else {
                throw std::runtime_error("MuseGlimmerVisionTower GPU: unsupported GGUF weight dtype");
            }
        }
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasGemmEx(
                gpu_ctx_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                W.rows, M, W.cols, &alpha,
                gpu_ctx_->d_w_bf16, CUDA_R_16BF, W.cols,
                d_A, CUDA_R_16BF, W.cols,
                &beta, d_C, CUDA_R_32F, W.rows,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("MuseGlimmerVisionTower GPU: cublasGemmEx failed");
        }
    };

    float* d_q = gpu_ctx_->d_qkv_pool;
    float* d_k = gpu_ctx_->d_qkv_pool + static_cast<size_t>(N) * static_cast<size_t>(H);
    float* d_v = gpu_ctx_->d_qkv_pool + 2ULL * static_cast<size_t>(N) * static_cast<size_t>(H);
    const size_t attn_smem_bytes = 2ULL * 32ULL * static_cast<size_t>(hd) * sizeof(float);

    // Step 3: 50 transformer layers
    for (int l = 0; l < cfg_.depth; ++l) {
        const auto& b = blocks_[static_cast<size_t>(l)];
        const auto& db = gpu_ctx_->blocks[static_cast<size_t>(l)];
        const bool is_global = (l == cfg_.depth - 1) || (((l + 1) % cfg_.sparse_factor) == 0);

        // norm1 -> d_a_bf16
        mg_vit_layernorm_kernel<<<N, 256, 0, st>>>(
            gpu_ctx_->d_x, db.norm1_w, db.norm1_b,
            nullptr, gpu_ctx_->d_a_bf16, nullptr, nullptr, N, H, cfg_.ln_eps);

        // Q, K, V projections
        stream_gemm_bf16_to_f32(b.q_w, gpu_ctx_->d_a_bf16, N, d_q);
        stream_gemm_bf16_to_f32(b.k_w, gpu_ctx_->d_a_bf16, N, d_k);
        stream_gemm_bf16_to_f32(b.v_w, gpu_ctx_->d_a_bf16, N, d_v);

        // Fused Q/K/V bias + 2D axial RoPE on Q/K
        mg_vit_qkv_bias_rope2d_kernel<<<dim3(N, nheads), 64, 0, st>>>(
            d_q, d_k, d_v, db.q_b, db.k_b, db.v_b,
            gpu_ctx_->d_rope_cos, gpu_ctx_->d_rope_sin, N, H, nheads, hd);

        // Segment bidirectional attention -> d_a_bf16
        const int n_tiles = is_global ? n_full_tiles : n_win_tiles;
        const int32_t* d_tiles = is_global ? gpu_ctx_->d_full_tiles : gpu_ctx_->d_win_tiles;
        mg_vit_segment_attn_to_bf16_kernel<<<dim3(n_tiles, nheads), 128, attn_smem_bytes, st>>>(
            d_q, d_k, d_v, d_tiles, gpu_ctx_->d_a_bf16,
            n_tiles, H, nheads, hd, inv_sqrt_hd);

        // Out projection -> d_normed, then x += d_normed + out_b
        stream_gemm_bf16_to_f32(b.out_w, gpu_ctx_->d_a_bf16, N, gpu_ctx_->d_normed);
        {
            const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(H);
            mg_vit_add_bias_residual_f32_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(
                gpu_ctx_->d_x, gpu_ctx_->d_normed, db.out_b, N, H);
        }

        // MLP: norm2 -> d_normed (FP32)
        mg_vit_layernorm_kernel<<<N, 256, 0, st>>>(
            gpu_ctx_->d_x, db.norm2_w, db.norm2_b,
            gpu_ctx_->d_normed, nullptr, nullptr, nullptr, N, H, cfg_.ln_eps);

        // Stream fc1 once, run across strips; wait — streaming fc1 once and fc2 once per strip would
        // re-stream fc1/fc2 if N > mlp_strip! Instead, dequant fc1 ONCE into d_w_bf16? Even better:
        // we can stream fc1 ONCE for strip 0..end if we store all strips, OR since we want zero
        // re-upload of fc1/fc2, check if N <= mlp_strip (1024) vs N > 1024:
        // Wait: upload fc1 ONCE -> compute all strips? We only have mlp_strip * I buffer in d_qkv_pool!
        // Let's upload fc1 and fc2 in strips of `strip` rows: at N=2916, `3` strips x 14 MiB = 42 MiB (~1.5 ms) —
        // OR even better: check how many strips fit in `d_qkv_pool`!
        // At N_max=8192, d_qkv_pool = 3*8192*1536 = 37.7M floats -> fits 4,213 rows of I=8960 (ALL 2,916 rows in 1 SINGLE STRIP!!)!
        // At N_max=6144, d_qkv_pool = 3*6144*1536 = 28.3M floats -> fits 3,160 rows of I=8960 (ALL 2,916 rows in 1 SINGLE STRIP!!)!
        const int max_f32_rows = std::max(1, static_cast<int>(
            (std::max<size_t>(size_t(3) * static_cast<size_t>(gpu_ctx_->max_patches) * static_cast<size_t>(H),
                              static_cast<size_t>(gpu_ctx_->mlp_strip) * static_cast<size_t>(I))) / static_cast<size_t>(I)));
        const int max_bf16_rows = std::max(1, static_cast<int>(
            (std::max<size_t>(static_cast<size_t>(gpu_ctx_->max_patches) * static_cast<size_t>(H),
                              static_cast<size_t>(gpu_ctx_->mlp_strip) * static_cast<size_t>(I))) / static_cast<size_t>(I)));
        const int eff_strip = std::min(N, std::min(max_f32_rows, max_bf16_rows));

        for (int s0 = 0; s0 < N; s0 += eff_strip) {
            const int sm = std::min(eff_strip, N - s0);
            const size_t in_elems = static_cast<size_t>(sm) * static_cast<size_t>(H);
            mg_vit_dequant_f32_to_bf16_kernel<<<static_cast<int>((in_elems + 255) / 256), 256, 0, st>>>(
                gpu_ctx_->d_normed + static_cast<size_t>(s0) * static_cast<size_t>(H),
                gpu_ctx_->d_a_bf16, in_elems);
            stream_gemm_bf16_to_f32(b.fc1_w, gpu_ctx_->d_a_bf16, sm, gpu_ctx_->d_qkv_pool);

            const size_t mid_elems = static_cast<size_t>(sm) * static_cast<size_t>(I);
            mg_vit_gelu_bias_f32_to_bf16_kernel<<<static_cast<int>((mid_elems + 255) / 256), 256, 0, st>>>(
                gpu_ctx_->d_qkv_pool, db.fc1_b, gpu_ctx_->d_a_bf16, sm, I);

            stream_gemm_bf16_to_f32(b.fc2_w, gpu_ctx_->d_a_bf16, sm, gpu_ctx_->d_qkv_pool);
            const size_t out_elems = static_cast<size_t>(sm) * static_cast<size_t>(H);
            mg_vit_add_bias_residual_f32_kernel<<<static_cast<int>((out_elems + 255) / 256), 256, 0, st>>>(
                gpu_ctx_->d_x + static_cast<size_t>(s0) * static_cast<size_t>(H),
                gpu_ctx_->d_qkv_pool, db.fc2_b, sm, H);
        }
    }

    // Step 4: ln_post + scatter un-permute back to raster grid -> d_normed
    mg_vit_layernorm_kernel<<<N, 256, 0, st>>>(
        gpu_ctx_->d_x, gpu_ctx_->d_post_ln_w, gpu_ctx_->d_post_ln_b,
        gpu_ctx_->d_normed, nullptr,
        nullptr, gpu_ctx_->d_sp_perm,
        N, H, cfg_.ln_eps);

    // Steps 5 & 6: Optional video pf x pf avg pool + channel-outer 2x2 pixel_shuffle -> d_a_bf16 [N_out, M4]
    mg_vit_pool_shuffle_to_bf16_kernel<<<N_out, 256, 0, st>>>(
        gpu_ctx_->d_normed, gpu_ctx_->d_a_bf16, T, gh, gw, pf, merge, H);

    // Step 7: Projector mm.0 (6144->4096) -> GELU -> mm.1 (4096->4096) -> GELU -> mm.2 (4096->6656)
    stream_gemm_bf16_to_f32(mm0_w_, gpu_ctx_->d_a_bf16, N_out, gpu_ctx_->d_qkv_pool);
    {
        const size_t tot = static_cast<size_t>(N_out) * static_cast<size_t>(PH);
        mg_vit_gelu_bias_f32_to_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(
            gpu_ctx_->d_qkv_pool, nullptr, gpu_ctx_->d_a_bf16, N_out, PH);
    }
    stream_gemm_bf16_to_f32(mm1_w_, gpu_ctx_->d_a_bf16, N_out, gpu_ctx_->d_qkv_pool);
    {
        const size_t tot = static_cast<size_t>(N_out) * static_cast<size_t>(PH);
        mg_vit_gelu_bias_f32_to_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, st>>>(
            gpu_ctx_->d_qkv_pool, nullptr, gpu_ctx_->d_a_bf16, N_out, PH);
    }
    stream_gemm_bf16_to_f32(mm2_w_, gpu_ctx_->d_a_bf16, N_out, gpu_ctx_->d_qkv_pool);

    // Step 8: perception_emb_norm (weightless RMSNorm)
    mg_vit_rmsnorm_weightless_f32_kernel<<<N_out, 256, 0, st>>>(
        gpu_ctx_->d_qkv_pool, N_out, H_out, cfg_.text_rms_eps);

    // Copy [N_out, H_out] FP32 embeddings back to host
    out.resize(static_cast<size_t>(N_out) * static_cast<size_t>(H_out));
    HF_CUDA_CHECK(cudaMemcpyAsync(out.data(), gpu_ctx_->d_qkv_pool,
                                  out.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    HF_CUDA_CHECK(cudaStreamSynchronize(st));

    if (std::getenv("NEFON_VISION_DEBUG") != nullptr) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[MuseGlimmerVision] GPU embed %dx%d (%d patches -> %d tokens) in %.1f ms\n",
                     pp.width, pp.height, N, N_out, ms);
    }
    return true;
}

} // namespace muse_glimmer
} // namespace hf
