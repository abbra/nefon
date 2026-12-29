#include "inkling2_dspark.cuh"
#include "gguf_loader.hpp"
#include "inkling2_kernels.cuh"
#include "safetensors_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace hf {
namespace inkling2 {

namespace {

constexpr float kDsparkRmsEps = 1e-6f;
constexpr int kH = 2304;
constexpr int kHQ = 24;
constexpr int kHKV = 8;
constexpr int kD = 128;
constexpr int kInter = 9216;
constexpr int kRank = 256;

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t((u + rounding_bias) >> 16);
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

// GPU group-32 symmetric Q4_0 quantizer for BF16 [rows, cols] -> (w[rows, cols/2], scale[rows, cols/32]).
// Grid = (rows), Block = 128 threads (4 warps; each warp quantizes 32-element blocks in strides of 4).
__global__ void __launch_bounds__(128) k_dspark_quantize_bf16_to_q4(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_scale,
    int rows,
    int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = cols >> 5;
    const __nv_bfloat16* s_row = src + static_cast<size_t>(row) * cols;
    uint8_t* w_row = dst_w + static_cast<size_t>(row) * (cols >> 1);
    __nv_bfloat16* sc_row = dst_scale + static_cast<size_t>(row) * n_blk;

    for (int blk = warp; blk < n_blk; blk += 4) {
        const float v = __bfloat162float(s_row[blk * 32 + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float sc  = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) sc_row[blk] = __float2bfloat16(sc);
        int q = __float2int_rn(v * inv);
        if (q > 7) q = 7;
        else if (q < -7) q = -7;
        const uint32_t uq = static_cast<uint32_t>(q + 8) & 0x0Fu;
        const uint32_t uq_hi = __shfl_xor_sync(0xFFFFFFFFu, uq, 1);
        if ((lane & 1) == 0) {
            w_row[blk * 16 + (lane >> 1)] = static_cast<uint8_t>(uq | (uq_hi << 4));
        }
    }
}

// GPU per-row symmetric INT8 quantizer for BF16 [rows, cols] -> (int8[rows, cols], float scale[rows]).
// Grid = (rows), Block = 256 threads. Halves D-Spark layer weight bandwidth & VRAM (~230 MiB saved).
__global__ void __launch_bounds__(256) k_dspark_quantize_bf16_to_i8(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_w,
    float* __restrict__ dst_scale,
    int rows,
    int cols)
{
    __shared__ float s_max[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* s_row = src + static_cast<size_t>(row) * cols;
    int8_t* w_row = dst_w + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(s_row[i])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = s_max[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);
        s_max[0] = gmax;
        dst_scale[row] = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    }
    __syncthreads();
    const float gmax = s_max[0];
    const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    for (int i = tid; i < cols; i += 256) {
        int q = __float2int_rn(__bfloat162float(s_row[i]) * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        w_row[i] = static_cast<int8_t>(q);
    }
}

// Dequantize a Q8_0 GGUF tensor (34 bytes per 32 elements: fp16 scale + 32 int8) to BF16 on host.
void dequant_q8_0_to_bf16(const void* src_raw, size_t n_elems, uint16_t* dst_bf16) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_raw);
    const size_t n_blocks = n_elems / 32;
#pragma omp parallel for schedule(static)
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        uint16_t* out = dst_bf16 + b * 32;
        for (int i = 0; i < 32; ++i) {
            out[i] = f32_to_bf16_bits(d * float(qs[i]));
        }
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

// Mix 4 target taps [4, M, H] with softmax(fuse_w[row]) + RMSNorm(norm_w) -> out_bf16 [M, H]
__global__ void __launch_bounds__(256) k_dspark_mix_taps_bf16(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ fuse_w,
    int row,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sw[4];
    __shared__ float sh[8];
    if (tid == 0) {
        const float* fw = fuse_w + row * 4;
        float mx = fmaxf(fmaxf(fw[0], fw[1]), fmaxf(fw[2], fw[3]));
        float e0 = expf(fw[0] - mx), e1 = expf(fw[1] - mx), e2 = expf(fw[2] - mx), e3 = expf(fw[3] - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        sw[0] = e0 * inv; sw[1] = e1 * inv; sw[2] = e2 * inv; sw[3] = e3 * inv;
    }
    __syncthreads();

    const size_t off = (size_t)m * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        float v = sw[0] * tap0[off + d] + sw[1] * tap1[off + d] + sw[2] * tap2[off + d] + sw[3] * tap3[off + d];
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDsparkRmsEps);
    __nv_bfloat16* dst = out + off;
    for (int d = tid; d < kH; d += 256) {
        float v = sw[0] * tap0[off + d] + sw[1] * tap1[off + d] + sw[2] * tap2[off + d] + sw[3] * tap3[off + d];
        dst[d] = __float2bfloat16(v * inv * norm_w[d]);
    }
}

// Ring-buffered FP32 tap mixer for f_rnn [ring_cap, H]
__global__ void __launch_bounds__(256) k_dspark_mix_taps_ring_f32(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ fuse_w,
    int row,
    const float* __restrict__ norm_w,
    float* __restrict__ out_ring,
    int p0, int ring_cap, int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sw[4];
    __shared__ float sh[8];
    if (tid == 0) {
        const float* fw = fuse_w + row * 4;
        float mx = fmaxf(fmaxf(fw[0], fw[1]), fmaxf(fw[2], fw[3]));
        float e0 = expf(fw[0] - mx), e1 = expf(fw[1] - mx), e2 = expf(fw[2] - mx), e3 = expf(fw[3] - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        sw[0] = e0 * inv; sw[1] = e1 * inv; sw[2] = e2 * inv; sw[3] = e3 * inv;
    }
    __syncthreads();

    const size_t src_off = (size_t)m * kH;
    const int dst_slot = (p0 + m) % ring_cap;
    float* dst = out_ring + (size_t)dst_slot * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        float v = sw[0] * tap0[src_off + d] + sw[1] * tap1[src_off + d] + sw[2] * tap2[src_off + d] + sw[3] * tap3[src_off + d];
        dst[d] = v;
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDsparkRmsEps);
    for (int d = tid; d < kH; d += 256) {
        dst[d] = dst[d] * inv * norm_w[d];
    }
}

// Per-head RMSNorm + NeoX half-split RoPE (theta=1e6) on BF16 tensor [M, H_heads, 128]
// Optionally scatters directly into KV cache ring/linear buffer if dst_cache != nullptr.
__global__ void __launch_bounds__(128) k_dspark_rmsnorm_rope_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ nw,
    int p0,
    float theta,
    int M, int num_heads,
    bool is_swa, int cache_slots,
    const int32_t* __restrict__ d_meta = nullptr)
{
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= num_heads) return;

    __shared__ float s_x[kD];
    __shared__ float sh[4];
    const __nv_bfloat16* xp = src + ((size_t)m * num_heads + h) * kD;
    float v = __bfloat162float(xp[d]);
    float ss = block_sum<128>(v * v, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kD)) + kDsparkRmsEps);
    s_x[d] = v * inv * nw[d];
    __syncthreads();

    if (d < 64) {
        const int base_p0 = d_meta ? d_meta[1] : p0;
        const int pos = base_p0 + m;
        const float freq = 1.0f / powf(theta, float(2 * d) * (1.0f / float(kD)));
        const float ang = float(pos) * freq;
        float s_val, c_val;
        __sincosf(ang, &s_val, &c_val);
        const float x0 = s_x[d];
        const float x1 = s_x[d + 64];
        const int dst_m = (cache_slots > 0) ? (is_swa ? (pos % cache_slots) : pos) : m;
        __nv_bfloat16* dp = dst + ((size_t)dst_m * num_heads + h) * kD;
        dp[d]      = __float2bfloat16(x0 * c_val - x1 * s_val);
        dp[d + 64] = __float2bfloat16(x0 * s_val + x1 * c_val);
    }
}

// Scatter V context [M, H_KV * D] BF16 into KV cache ring/linear buffer
__global__ void __launch_bounds__(256) k_dspark_scatter_v_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_cache,
    int p0, int M, bool is_swa, int cache_slots)
{
    const int m = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    constexpr int KV_DIM = kHKV * kD;
    if (m >= M || idx >= KV_DIM) return;
    const int pos = p0 + m;
    const int dst_m = is_swa ? (pos % cache_slots) : pos;
    dst_cache[(size_t)dst_m * KV_DIM + idx] = src[(size_t)m * KV_DIM + idx];
}

// Build initial d_cur[B, H] FP32: slot 0 = RMSNorm(target_embed[anchor_tok], target_embed_norm),
// slots 1..B-1 = mask_embd[H].
__global__ void __launch_bounds__(256) k_dspark_init_cur(
    int32_t anchor_tok,
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    const float* __restrict__ mask_embd,
    float* __restrict__ cur,
    int B,
    const int32_t* __restrict__ d_meta = nullptr,
    float* __restrict__ rnn_state = nullptr,
    int32_t* __restrict__ prev_tok = nullptr)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;
    const int32_t tok = d_meta ? d_meta[0] : anchor_tok;
    float* dst = cur + (size_t)b * kH;
    if (b == 0) {
        if (rnn_state) rnn_state[tid] = 0.0f;
        if (prev_tok && tid == 0) *prev_tok = tok;
        __shared__ float sh[8];
        const __nv_bfloat16* row = target_embed + (size_t)tok * kH;
        float ss = 0.0f;
        for (int d = tid; d < kH; d += 256) {
            float v = __bfloat162float(row[d]);
            ss += v * v;
        }
        ss = block_sum<256>(ss, sh);
        const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDsparkRmsEps);
        for (int d = tid; d < kH; d += 256) {
            float v = __bfloat162float(row[d]);
            float w = __bfloat162float(target_embed_norm[d]);
            dst[d] = v * inv * w;
        }
    } else {
        for (int d = tid; d < kH; d += 256) {
            dst[d] = mask_embd[d];
        }
    }
}

// RMSNorm FP32 -> BF16 with FP32 weight [H]
__global__ void __launch_bounds__(256) k_dspark_rmsnorm_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int B)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const float* xp = x + (size_t)b * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        float v = xp[d];
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDsparkRmsEps);
    __nv_bfloat16* dp = out + (size_t)b * kH;
    for (int d = tid; d < kH; d += 256) {
        dp[d] = __float2bfloat16(xp[d] * inv * w[d]);
    }
}

// In-place RMSNorm FP32 -> FP32 (for final cur output_norm) + BF16 copy for base logits GEMM
__global__ void __launch_bounds__(256) k_dspark_final_norm(
    float* __restrict__ cur,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ cur_bf16,
    int B)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    float* xp = cur + (size_t)b * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        float v = xp[d];
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDsparkRmsEps);
    __nv_bfloat16* dp = cur_bf16 + (size_t)b * kH;
    for (int d = tid; d < kH; d += 256) {
        float v = xp[d] * inv * w[d];
        xp[d] = v;
        dp[d] = __float2bfloat16(v);
    }
}

// Non-causal Block-8 Attention: attends to ctx_k/v[c0..c_end-1] + block_k/v[0..B-1]
// Grid = (H_Q=24, B=8), 128 threads/CTA (4 warps x 32 lanes, each lane owns 4 dims).
__global__ void __launch_bounds__(128) k_dspark_block_attn_bf16(
    const __nv_bfloat16* __restrict__ q,      // [B, 24, 128]
    const __nv_bfloat16* __restrict__ kd,     // [B, 8, 128]
    const __nv_bfloat16* __restrict__ vd,     // [B, 8, 128]
    const __nv_bfloat16* __restrict__ ctx_k,  // [ctx_cap, 8, 128]
    const __nv_bfloat16* __restrict__ ctx_v,  // [ctx_cap, 8, 128]
    int apos,
    int ctx_min_pos,
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int B,
    __nv_bfloat16* __restrict__ out,          // [B, 24, 128]
    const int32_t* __restrict__ d_meta = nullptr)
{
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= B || h >= kHQ) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = h / 3;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const __nv_bfloat16* qp = q + ((size_t)b * kHQ + h) * kD + lane * 4;
    const float q0 = __bfloat162float(qp[0]);
    const float q1 = __bfloat162float(qp[1]);
    const float q2 = __bfloat162float(qp[2]);
    const float q3 = __bfloat162float(qp[3]);

    const int ap = d_meta ? d_meta[1] : apos;
    const int cm = d_meta ? d_meta[2] : ctx_min_pos;
    const int win = is_swa ? swa_win : ctx_cap;
    const int c0  = max(cm, max(0, ap - win));
    const int c_end = ap;

    float mw = -1e30f, lw = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int kp = c0 + warp; kp < c_end; kp += 4) {
        const int p_idx = kp % ctx_cap;
        const size_t base = ((size_t)p_idx * kHKV + kh) * kD + lane * 4;
        const __nv_bfloat16* kv_k = ctx_k + base;
        const __nv_bfloat16* kv_v = ctx_v + base;
        float dot = q0 * __bfloat162float(kv_k[0]) + q1 * __bfloat162float(kv_k[1]) +
                    q2 * __bfloat162float(kv_k[2]) + q3 * __bfloat162float(kv_k[3]);
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(mw, dot);
        const float al = __expf(mw - mn);
        const float p  = __expf(dot - mn);
        lw = lw * al + p;
        a0 = a0 * al + p * __bfloat162float(kv_v[0]);
        a1 = a1 * al + p * __bfloat162float(kv_v[1]);
        a2 = a2 * al + p * __bfloat162float(kv_v[2]);
        a3 = a3 * al + p * __bfloat162float(kv_v[3]);
        mw = mn;
    }
    for (int j = warp; j < B; j += 4) {
        const size_t base = ((size_t)j * kHKV + kh) * kD + lane * 4;
        const __nv_bfloat16* kv_k = kd + base;
        const __nv_bfloat16* kv_v = vd + base;
        float dot = q0 * __bfloat162float(kv_k[0]) + q1 * __bfloat162float(kv_k[1]) +
                    q2 * __bfloat162float(kv_k[2]) + q3 * __bfloat162float(kv_k[3]);
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(mw, dot);
        const float al = __expf(mw - mn);
        const float p  = __expf(dot - mn);
        lw = lw * al + p;
        a0 = a0 * al + p * __bfloat162float(kv_v[0]);
        a1 = a1 * al + p * __bfloat162float(kv_v[1]);
        a2 = a2 * al + p * __bfloat162float(kv_v[2]);
        a3 = a3 * al + p * __bfloat162float(kv_v[3]);
        mw = mn;
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kD];
    if (lane == 0) { sm_m[warp] = mw; sm_l[warp] = lw; }
    sm_a[warp][lane * 4 + 0] = a0;
    sm_a[warp][lane * 4 + 1] = a1;
    sm_a[warp][lane * 4 + 2] = a2;
    sm_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
        const float inv = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
        __nv_bfloat16* ob = out + ((size_t)b * kHQ + h) * kD + lane * 4;
        ob[0] = __float2bfloat16((sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv);
        ob[1] = __float2bfloat16((sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv);
        ob[2] = __float2bfloat16((sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv);
        ob[3] = __float2bfloat16((sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv);
    }
}

__global__ void __launch_bounds__(256) k_dspark_swiglu_bf16(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int n)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        gate[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
}

__device__ __forceinline__ uint32_t dspark_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// 4-pass radix Top-K_cand selector over [7, V] FP32 -> cand_ids [7, K_cand], cand_base [7, K_cand]
__global__ void __launch_bounds__(1024) k_dspark_top_cand(
    const float* __restrict__ base_logits,
    int V, int K_cand,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_base)
{
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s, thr_s;
    __shared__ int need_s, cnt;

    const float* lg = base_logits + (size_t)blockIdx.x * V;
    int32_t* o_id = cand_ids + (size_t)blockIdx.x * K_cand;
    float* o_val = cand_base + (size_t)blockIdx.x * K_cand;

    if (threadIdx.x == 0) { prefix_s = 0; need_s = K_cand; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < V; i += 1024) {
            const uint32_t k = dspark_f2key(lg[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) {
                atomicAdd(&hist[(k >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | (uint32_t(d) << shift);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;

    for (int i = threadIdx.x; i < V; i += 1024) {
        if (dspark_f2key(lg[i]) > thr) {
            int p = atomicAdd(&cnt, 1);
            if (p < K_cand) { o_id[p] = i; o_val[p] = lg[i]; }
        }
    }
    __syncthreads();
    if (cnt < K_cand) {
        for (int i = threadIdx.x; i < V; i += 1024) {
            if (dspark_f2key(lg[i]) == thr) {
                int p = atomicAdd(&cnt, 1);
                if (p < K_cand) { o_id[p] = i; o_val[p] = lg[i]; }
            }
        }
    }
}

// Markov RNN step 1: assemble joint[5120] BF16 = [state[256], markov_w1[prev_tok, 256], cur[s+1, 2304], f_rnn[fidx, 2304]]
__global__ void __launch_bounds__(256) k_dspark_markov_prep(
    const int32_t* __restrict__ prev_tok_ptr,
    const float* __restrict__ state,
    const float* __restrict__ hidden,
    const float* __restrict__ f_rnn_base,
    int fidx,
    const __nv_bfloat16* __restrict__ markov_w1,
    __nv_bfloat16* __restrict__ joint_out,
    const int32_t* __restrict__ d_meta = nullptr)
{
    const int tid = threadIdx.x;
    const int32_t pt = *prev_tok_ptr;
    const int fi = d_meta ? d_meta[3] : fidx;
    const float* ctx = f_rnn_base + (size_t)fi * kH;

    joint_out[tid] = __float2bfloat16(state[tid]);
    joint_out[kRank + tid] = markov_w1[(size_t)pt * kRank + tid];
    for (int d = tid; d < kH; d += 256) {
        joint_out[2 * kRank + d]      = __float2bfloat16(hidden[d]);
        joint_out[2 * kRank + kH + d] = __float2bfloat16(ctx[d]);
    }
}

// Fast BF16 GEMV + FP32 bias: out[N] = W[N, K] @ x[K] + bias[N]
// Grid = (N + 7) / 8, 256 threads/CTA (8 warps = 8 output rows).
__global__ void __launch_bounds__(256) k_dspark_gemv_bf16_bias(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const __nv_bfloat16* wrow = W + (size_t)row * K;
    float acc = 0.0f;
    // Vectorized 8-BF16 (16-byte) loads
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    for (int i = lane; i < K8; i += 32) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += __bfloat162float(xb[j]) * __bfloat162float(wb[j]);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[row] = acc + (bias ? bias[row] : 0.0f);
    }
}

// Markov RNN step 2: GRU state update + latent tanh -> lat_out[256] BF16
__global__ void __launch_bounds__(256) k_dspark_markov_gru_upd(
    const float* __restrict__ proj,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ lat_out)
{
    const int tid = threadIdx.x;
    const float p0 = proj[tid];
    const float p1 = proj[kRank + tid];
    const float p2 = proj[2 * kRank + tid];
    const float g = 1.0f / (1.0f + __expf(-p0));
    const float cand = tanhf(p1);
    state[tid] = cand + g * (state[tid] - cand);
    lat_out[tid] = __float2bfloat16(tanhf(p2));
}

// Score K_cand=256 candidates: score[k] = cand_base[k] + dot(corr[2304], target_unembed[cand_ids[k]])
// Grid = (K_cand / 8 = 32), 256 threads/CTA (8 warps = 8 candidates).
__global__ void __launch_bounds__(256) k_dspark_score_cand(
    const __nv_bfloat16* __restrict__ unembed,
    const float* __restrict__ corr,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_base,
    int K_cand,
    float* __restrict__ cand_scores)
{
    __shared__ float s_corr[kH];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int d = tid; d < kH; d += 256) s_corr[d] = corr[d];
    __syncthreads();

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[k];
    const uint4* u4 = reinterpret_cast<const uint4*>(unembed + (size_t)row * kH);
    float acc = 0.0f;
    constexpr int H8 = kH / 8;
    for (int i = lane; i < H8; i += 32) {
        const uint4 uv = u4[i];
        const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
        const int base = i * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += s_corr[base + j] * __bfloat162float(ub[j]);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        cand_scores[k] = cand_base[k] + acc;
    }
}

__global__ void __launch_bounds__(256) k_dspark_score_cand_i8(
    const int8_t* __restrict__ unembed_i8,
    const float* __restrict__ unembed_scale,
    const float* __restrict__ corr,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_base,
    int K_cand,
    float* __restrict__ cand_scores)
{
    __shared__ float s_corr[kH];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int d = tid; d < kH; d += 256) s_corr[d] = corr[d];
    __syncthreads();

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[k];
    const uint4* u16 = reinterpret_cast<const uint4*>(unembed_i8 + (size_t)row * kH);
    float acc = 0.0f;
    constexpr int H16 = kH / 16;
    for (int i = lane; i < H16; i += 32) {
        const uint4 uv = u16[i];
        const int8_t* ub = reinterpret_cast<const int8_t*>(&uv);
        const int base = i * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += s_corr[base + j] * float(ub[j]);
        }
    }
    acc = warp_sum(acc) * unembed_scale[row];
    if (lane == 0) {
        cand_scores[k] = cand_base[k] + acc;
    }
}

__global__ void __launch_bounds__(256) k_dspark_score_cand_q4(
    const uint8_t* __restrict__ unembed_q4,
    const __nv_bfloat16* __restrict__ unembed_scale,
    const float* __restrict__ corr,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_base,
    int K_cand,
    float* __restrict__ cand_scores)
{
    __shared__ float s_corr[kH];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int d = tid; d < kH; d += 256) s_corr[d] = corr[d];
    __syncthreads();

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[k];
    constexpr int H32 = kH / 32;
    const uint4* w32 = reinterpret_cast<const uint4*>(unembed_q4 + (size_t)row * (kH / 2));
    const __nv_bfloat16* sc_row = unembed_scale + (size_t)row * H32;
    float acc = 0.0f;
    for (int blk = lane; blk < H32; blk += 32) {
        const uint4 wv = w32[blk];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        const float sc = __bfloat162float(sc_row[blk]);
        const int base = blk * 32;
        float bacc = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = words[p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (w >> (j * 8)) & 0xFFu;
                bacc += float(int(byte & 0x0Fu) - 8) * s_corr[base + p * 8 + j * 2 + 0];
                bacc += float(int(byte >> 4) - 8)    * s_corr[base + p * 8 + j * 2 + 1];
            }
        }
        acc += bacc * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        cand_scores[k] = cand_base[k] + acc;
    }
}

// Argmax (greedy) OR exact Top-K_cand softmax sampling (stochastic) over K_cand=256 scores ->
// writes winning/sampled token ID to draft_out[step], prev_tok[0], confidence to conf_out[step],
// and exact Top-256 q_probs to cand_probs_out[step * K_cand ..] when inv_temp > 0.
__global__ void __launch_bounds__(256) k_dspark_argmax_cand(
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_ids,
    int K_cand,
    int step,
    int32_t* __restrict__ draft_out,
    int32_t* __restrict__ prev_tok,
    float* __restrict__ conf_out,
    float* __restrict__ cand_probs_out,
    const int32_t* __restrict__ d_meta,
    int32_t* __restrict__ alt_out = nullptr,
    float* __restrict__ alt_conf_out = nullptr)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float my_score = (tid < K_cand) ? cand_scores[tid] : -1e30f;
    float best_v = my_score;
    int32_t best_id = (tid < K_cand) ? cand_ids[tid] : 0;

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
        if (ov > best_v) { best_v = ov; best_id = oid; }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_id[8];
    __shared__ float sm_max;
    __shared__ float sm_alt_v;
    __shared__ int32_t sm_alt_id;
    __shared__ float sm_q[256];
    if (lane == 0) { sm_v[warp] = best_v; sm_id[warp] = best_id; }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sm_v[lane] : -1e30f;
        int32_t id = (lane < 8) ? sm_id[lane] : 0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
            int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
            if (ov > v) { v = ov; id = oid; }
        }
        if (lane == 0) {
            sm_max = v;
            sm_id[0] = id;
        }
    }
    __syncthreads();

    // Runner-up candidate (second-best distinct token ID for zero-cost 2-branch tree verify)
    const int32_t top1_id = sm_id[0];
    const bool valid_alt = (tid < K_cand && cand_ids[tid] != top1_id);
    float av = valid_alt ? my_score : -1e30f;
    int32_t aid = valid_alt ? cand_ids[tid] : -1;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, av, offset);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, aid, offset);
        if (ov > av) { av = ov; aid = oid; }
    }
    if (lane == 0) { sm_v[warp] = av; sm_id[warp] = aid; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_v[lane] : -1e30f;
        int32_t id = (lane < 8) ? sm_id[lane] : -1;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
            int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
            if (ov > v) { v = ov; id = oid; }
        }
        if (lane == 0) {
            sm_alt_v = v;
            sm_alt_id = id;
        }
    }
    __syncthreads();

    const float inv_temp = d_meta ? __int_as_float(d_meta[4]) : 0.0f;
    // Match Inkling-2 target logit softcap (30.0 * tanh(x / 30.0)) for calibrated probabilities
    constexpr float kSoftcap = 30.0f;
    const float sc_score = (tid < K_cand) ? (kSoftcap * tanhf(my_score * (1.0f / kSoftcap))) : -1e30f;
    const float max_v = kSoftcap * tanhf(sm_max * (1.0f / kSoftcap));
    const float scale = (inv_temp > 0.0f) ? inv_temp : 1.0f;
    const float e_val = (tid < K_cand) ? __expf((sc_score - max_v) * scale) : 0.0f;
    float e = e_val;
    for (int offset = 16; offset > 0; offset >>= 1) {
        e += __shfl_xor_sync(0xFFFFFFFFu, e, offset);
    }
    if (lane == 0) sm_v[warp] = e;
    __syncthreads();

    __shared__ float sm_z;
    if (warp == 0) {
        float z = (lane < 8) ? sm_v[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            z += __shfl_xor_sync(0xFFFFFFFFu, z, offset);
        }
        if (lane == 0) sm_z = z;
    }
    __syncthreads();

    const float z = sm_z;
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    const float sc_alt = (sm_alt_id >= 0) ? (kSoftcap * tanhf(sm_alt_v * (1.0f / kSoftcap))) : -1e30f;
    const float alt_p = (sm_alt_id >= 0) ? (__expf((sc_alt - max_v) * scale) * inv_z) : 0.0f;

    if (inv_temp <= 0.0f) {
        if (tid == 0) {
            draft_out[step] = top1_id;
            *prev_tok = top1_id;
            if (conf_out) conf_out[step] = inv_z;
            if (alt_out) alt_out[step] = sm_alt_id;
            if (alt_conf_out) alt_conf_out[step] = alt_p;
        }
    } else {
        const float q = e_val * inv_z;
        if (tid < K_cand) {
            sm_q[tid] = q;
            if (cand_probs_out) {
                cand_probs_out[(size_t)step * K_cand + tid] = q;
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t st = uint32_t(d_meta[5]) ^ (uint32_t(step + 1) * 0x9E3779B9u);
            if (st == 0u) st = 0x12345678u;
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            const float u = float(st & 0xFFFFFFu) * (1.0f / float(0x1000000u));
            float cum = 0.0f;
            int chosen = K_cand - 1;
            for (int k = 0; k < K_cand; ++k) {
                cum += sm_q[k];
                if (u <= cum) { chosen = k; break; }
            }
            const int32_t id = cand_ids[chosen];
            draft_out[step] = id;
            *prev_tok = id;
            if (conf_out) conf_out[step] = sm_q[chosen];
            if (alt_out) alt_out[step] = (id != top1_id) ? top1_id : sm_alt_id;
            if (alt_conf_out) alt_conf_out[step] = (id != top1_id) ? inv_z : alt_p;
        }
    }
}

} // namespace

#define DSPARK_CUBLAS_CHECK(call) do {                                        \
    cublasStatus_t _st = (call);                                              \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
        throw std::runtime_error("DSpark cuBLAS error: " + std::to_string(int(_st))); \
    }                                                                         \
} while (0)

void DSparkDrafter::gemm_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_bf16(A, B, C, N, K, engine_->stream());
        return;
    }
    if (M >= 2 && M <= 8 && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_bf16(A, B, C, M, N, K, engine_->stream());
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    DSPARK_CUBLAS_CHECK(cublasGemmEx(
        engine_->cublas(),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void DSparkDrafter::gemm_bf16_to_f32(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_f32(A, B, C, N, K, engine_->stream());
        return;
    }
    if (M >= 2 && M <= 8 && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_f32(A, B, C, M, N, K, engine_->stream());
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    DSPARK_CUBLAS_CHECK(cublasGemmEx(
        engine_->cublas(),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

bool DSparkDrafter::has_embedded_safetensors(const std::string& model_dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(model_dir, ec)) return false;
    try {
        SafetensorsLoader st;
        st.open_directory(model_dir);
        return st.has_tensor("fuse_weight") &&
               st.has_tensor("mask_embed") &&
               st.has_tensor("layers.0.dflare_norm.weight") &&
               st.has_tensor("markov_head.markov_w1.weight");
    } catch (...) {
        return false;
    }
}

void DSparkDrafter::init(const std::string& weights_path, Inkling2Engine& engine, int max_seq_len) {
    engine_ = &engine;
    vocab_unpadded_ = engine.vocab_size();
    max_chunk_ = 256;
    for (int s = 0; s < MAX_SLOTS; ++s) ctx_min_pos_[s] = -1;

    StaticGpuArena& arena = engine.arena();
    cudaStream_t stream = engine.stream();
    const int vocab_padded = engine.config().vocab_size;

    std::error_code ec;
    const bool is_st_dir = std::filesystem::is_directory(weights_path, ec);
    const bool swa_pat[NUM_LAYERS] = {true, false, true};

    if (is_st_dir) {
        SafetensorsLoader st;
        st.open_directory(weights_path);

        auto st_load_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
            const auto& info = st.get_info(name);
            size_t nelems = 1;
            for (int64_t d : info.shape) nelems *= size_t(d);
            if (nelems != expected_elems) {
                throw std::runtime_error("DSpark ST: size mismatch for " + name);
            }
            float* dst = arena.alloc_typed<float>(expected_elems, ("dspark." + name).c_str());
            if (info.dtype == "F32") {
                st.copy_to_gpu(name, dst, expected_elems * sizeof(float), stream);
            } else if (info.dtype == "BF16" || info.dtype == "F16") {
                std::vector<uint16_t> raw(expected_elems);
                std::vector<float> f32(expected_elems);
                st.copy_to_host(name, raw.data(), expected_elems * 2);
                const bool is_f16 = (info.dtype == "F16");
                for (size_t i = 0; i < expected_elems; ++i) {
                    f32[i] = is_f16 ? fp16_to_f32(raw[i]) : bf16_bits_to_f32(raw[i]);
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(dst, f32.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                throw std::runtime_error("DSpark ST: unsupported F32 dtype " + info.dtype + " for " + name);
            }
            return dst;
        };

        auto st_load_bf16 = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
            const auto& info = st.get_info(name);
            size_t nelems = 1;
            for (int64_t d : info.shape) nelems *= size_t(d);
            if (nelems != expected_elems) {
                throw std::runtime_error("DSpark ST: size mismatch for " + name);
            }
            __nv_bfloat16* dst = arena.alloc_typed<__nv_bfloat16>(expected_elems, ("dspark." + name).c_str());
            if (info.dtype == "BF16") {
                st.copy_to_gpu(name, dst, expected_elems * 2, stream);
            } else if (info.dtype == "F16") {
                std::vector<uint16_t> raw(expected_elems);
                st.copy_to_host(name, raw.data(), expected_elems * 2);
                for (size_t i = 0; i < expected_elems; ++i) {
                    raw[i] = f32_to_bf16_bits(fp16_to_f32(raw[i]));
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), expected_elems * 2, cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else if (info.dtype == "F32") {
                std::vector<float> f32(expected_elems);
                std::vector<uint16_t> bf(expected_elems);
                st.copy_to_host(name, f32.data(), expected_elems * 4);
                for (size_t i = 0; i < expected_elems; ++i) bf[i] = f32_to_bf16_bits(f32[i]);
                HF_CUDA_CHECK(cudaMemcpyAsync(dst, bf.data(), expected_elems * 2, cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                throw std::runtime_error("DSpark ST: unsupported BF16 dtype " + info.dtype + " for " + name);
            }
            return dst;
        };

        auto st_load_f16_host = [&](const std::string& name, half* dst, size_t expected_elems) {
            const auto& info = st.get_info(name);
            if (info.dtype == "F16") {
                st.copy_to_host(name, dst, expected_elems * sizeof(half));
            } else if (info.dtype == "BF16") {
                std::vector<uint16_t> raw(expected_elems);
                st.copy_to_host(name, raw.data(), expected_elems * 2);
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = __float2half(bf16_bits_to_f32(raw[i]));
            } else if (info.dtype == "F32") {
                std::vector<float> f32(expected_elems);
                st.copy_to_host(name, f32.data(), expected_elems * 4);
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = __float2half(f32[i]);
            } else {
                throw std::runtime_error("DSpark ST: unsupported F16 dtype " + info.dtype + " for " + name);
            }
        };

        auto st_load_linear_bf16 = [&](const std::string& prefix, int N, int K) -> __nv_bfloat16* {
            if (st.has_tensor(prefix + ".weight")) {
                return st_load_bf16(prefix + ".weight", size_t(N) * K);
            }
            const auto& ti = st.get_info(prefix + ".trellis");
            const int bits = static_cast<int>(ti.shape[2]) / 16;
            uint16_t* d_tr = nullptr;
            half* d_suh = nullptr;
            half* d_svh = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&d_tr, ti.nbytes));
            HF_CUDA_CHECK(cudaMalloc(&d_suh, size_t(K) * sizeof(half)));
            HF_CUDA_CHECK(cudaMalloc(&d_svh, size_t(N) * sizeof(half)));
            st.copy_to_gpu(prefix + ".trellis", d_tr, ti.nbytes, stream);
            std::vector<half> h_su(K), h_sv(N);
            st_load_f16_host(prefix + ".suh", h_su.data(), K);
            st_load_f16_host(prefix + ".svh", h_sv.data(), N);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_suh, h_su.data(), size_t(K) * sizeof(half), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_svh, h_sv.data(), size_t(N) * sizeof(half), cudaMemcpyHostToDevice, stream));
            __nv_bfloat16* dst = arena.alloc_typed<__nv_bfloat16>(size_t(N) * K, ("dspark." + prefix).c_str());
            launch_exl3_dequant_to_bf16(d_tr, d_suh, d_svh, dst, K, N, bits, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaFree(d_tr));
            HF_CUDA_CHECK(cudaFree(d_suh));
            HF_CUDA_CHECK(cudaFree(d_svh));
            return dst;
        };

        auto st_load_linear_i8 = [&](const std::string& prefix, int N, int K) -> Int8Matrix {
            __nv_bfloat16* tmp_bf16 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&tmp_bf16, size_t(N) * K * sizeof(__nv_bfloat16)));
            if (st.has_tensor(prefix + ".weight")) {
                const auto& info = st.get_info(prefix + ".weight");
                if (info.dtype == "BF16") {
                    st.copy_to_gpu(prefix + ".weight", tmp_bf16, size_t(N) * K * 2, stream);
                } else {
                    std::vector<uint16_t> raw(size_t(N) * K);
                    if (info.dtype == "F16") {
                        st.copy_to_host(prefix + ".weight", raw.data(), size_t(N) * K * 2);
                        for (size_t i = 0; i < size_t(N) * K; ++i) raw[i] = f32_to_bf16_bits(fp16_to_f32(raw[i]));
                    } else if (info.dtype == "F32") {
                        std::vector<float> f32(size_t(N) * K);
                        st.copy_to_host(prefix + ".weight", f32.data(), size_t(N) * K * 4);
                        for (size_t i = 0; i < size_t(N) * K; ++i) raw[i] = f32_to_bf16_bits(f32[i]);
                    } else {
                        HF_CUDA_CHECK(cudaFree(tmp_bf16));
                        throw std::runtime_error("DSpark ST: unsupported dtype " + info.dtype + " for " + prefix);
                    }
                    HF_CUDA_CHECK(cudaMemcpyAsync(tmp_bf16, raw.data(), size_t(N) * K * 2, cudaMemcpyHostToDevice, stream));
                }
            } else {
                const auto& ti = st.get_info(prefix + ".trellis");
                const int bits = static_cast<int>(ti.shape[2]) / 16;
                uint16_t* d_tr = nullptr;
                half* d_suh = nullptr;
                half* d_svh = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&d_tr, ti.nbytes));
                HF_CUDA_CHECK(cudaMalloc(&d_suh, size_t(K) * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&d_svh, size_t(N) * sizeof(half)));
                st.copy_to_gpu(prefix + ".trellis", d_tr, ti.nbytes, stream);
                std::vector<half> h_su(K), h_sv(N);
                st_load_f16_host(prefix + ".suh", h_su.data(), K);
                st_load_f16_host(prefix + ".svh", h_sv.data(), N);
                HF_CUDA_CHECK(cudaMemcpyAsync(d_suh, h_su.data(), size_t(K) * sizeof(half), cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(d_svh, h_sv.data(), size_t(N) * sizeof(half), cudaMemcpyHostToDevice, stream));
                launch_exl3_dequant_to_bf16(d_tr, d_suh, d_svh, tmp_bf16, K, N, bits, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                HF_CUDA_CHECK(cudaFree(d_tr));
                HF_CUDA_CHECK(cudaFree(d_suh));
                HF_CUDA_CHECK(cudaFree(d_svh));
            }
            Int8Matrix m{};
            m.w     = arena.alloc_typed<int8_t>(size_t(N) * K, ("dspark." + prefix + ".i8").c_str());
            m.scale = arena.alloc_typed<float>(size_t(N), ("dspark." + prefix + ".sc").c_str());
            k_dspark_quantize_bf16_to_i8<<<N, 256, 0, stream>>>(tmp_bf16, m.w, m.scale, N, K);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaFree(tmp_bf16));
            return m;
        };

        d_fuse_w_      = st_load_f32("fuse_weight", 4 * 4);
        d_mask_embd_   = st_load_f32("mask_embed", H);
        d_output_norm_ = st_load_f32("norm.weight", H);
        d_dspark_norm_ = st_load_f32("markov_head.dflare_norm.weight", H);
        d_markov_w1_   = st_load_bf16("markov_head.markov_w1.weight", size_t(vocab_padded) * MARKOV_RANK);
        d_joint_w_     = st_load_bf16("markov_head.rnn_proj.weight", size_t(3 * MARKOV_RANK) * (2 * MARKOV_RANK + 2 * H));
        d_joint_b_     = st_load_f32("markov_head.rnn_proj.bias", 3 * MARKOV_RANK);
        d_hout_w_      = st_load_bf16("markov_head.hidden_out.weight", size_t(H) * MARKOV_RANK);
        d_hout_b_      = st_load_f32("markov_head.hidden_out.bias", H);

        for (int il = 0; il < NUM_LAYERS; ++il) {
            const std::string p = "layers." + std::to_string(il) + ".";
            auto& lw = layers_[il];
            lw.is_swa = swa_pat[il];
            lw.cache_slots = lw.is_swa ? (swa_window_ + 1) : std::min(max_seq_len, full_window_);

            lw.dflare_norm = st_load_f32(p + "dflare_norm.weight", H);
            lw.attn_norm   = st_load_f32(p + "input_layernorm.weight", H);
            lw.ffn_norm    = st_load_f32(p + "post_attention_layernorm.weight", H);
            lw.q_norm      = st_load_f32(p + "self_attn.q_norm.weight", D);
            lw.k_norm      = st_load_f32(p + "self_attn.k_norm.weight", D);
            lw.k_ctx_norm  = st_load_f32(p + "self_attn.k_norm_ctx.weight", D);

            lw.wq     = st_load_linear_i8(p + "self_attn.q_proj",     H_Q * D, H);
            lw.wk     = st_load_linear_i8(p + "self_attn.k_proj",     H_KV * D, H);
            lw.wv     = st_load_linear_i8(p + "self_attn.v_proj",     H_KV * D, H);
            lw.wo     = st_load_linear_i8(p + "self_attn.o_proj",     H, H_Q * D);
            lw.wk_ctx = st_load_linear_bf16(p + "self_attn.k_proj_ctx", H_KV * D, H);
            lw.wv_ctx = st_load_linear_bf16(p + "self_attn.v_proj_ctx", H_KV * D, H);
            lw.w_gate = st_load_linear_i8(p + "mlp.gate_proj",        INTER, H);
            lw.w_up   = st_load_linear_i8(p + "mlp.up_proj",          INTER, H);
            lw.w_down = st_load_linear_i8(p + "mlp.down_proj",        H, INTER);
        }
    } else {
        GgufLoader gguf;
        gguf.open(weights_path);

        auto load_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
            const auto& ti = gguf.get_tensor(name);
            if (ti.type != uint32_t(GgmlType::F32)) {
                throw std::runtime_error("DSpark: expected F32 for " + name);
            }
            float* dst = arena.alloc_typed<float>(expected_elems);
            HF_CUDA_CHECK(cudaMemcpy(dst, gguf.raw_ptr(name), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
            return dst;
        };

        std::vector<uint16_t> tmp_bf16;
        auto load_bf16 = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
            const auto& ti = gguf.get_tensor(name);
            __nv_bfloat16* dst = arena.alloc_typed<__nv_bfloat16>(expected_elems);
            if (ti.type == uint32_t(GgmlType::BF16)) {
                HF_CUDA_CHECK(cudaMemcpy(dst, gguf.raw_ptr(name), expected_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            } else if (ti.type == uint32_t(GgmlType::Q8_0)) {
                tmp_bf16.resize(expected_elems);
                dequant_q8_0_to_bf16(gguf.raw_ptr(name), expected_elems, tmp_bf16.data());
                HF_CUDA_CHECK(cudaMemcpy(dst, tmp_bf16.data(), expected_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            } else {
                throw std::runtime_error("DSpark: unsupported type for " + name);
            }
            return dst;
        };

        auto load_i8 = [&](const std::string& name, int N, int K) -> Int8Matrix {
            const size_t expected_elems = size_t(N) * K;
            const auto& ti = gguf.get_tensor(name);
            __nv_bfloat16* d_tmp = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&d_tmp, expected_elems * sizeof(__nv_bfloat16)));
            if (ti.type == uint32_t(GgmlType::BF16)) {
                HF_CUDA_CHECK(cudaMemcpy(d_tmp, gguf.raw_ptr(name), expected_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            } else if (ti.type == uint32_t(GgmlType::Q8_0)) {
                tmp_bf16.resize(expected_elems);
                dequant_q8_0_to_bf16(gguf.raw_ptr(name), expected_elems, tmp_bf16.data());
                HF_CUDA_CHECK(cudaMemcpy(d_tmp, tmp_bf16.data(), expected_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            } else {
                HF_CUDA_CHECK(cudaFree(d_tmp));
                throw std::runtime_error("DSpark: unsupported type for " + name);
            }
            Int8Matrix m{};
            m.w     = arena.alloc_typed<int8_t>(expected_elems);
            m.scale = arena.alloc_typed<float>(size_t(N));
            k_dspark_quantize_bf16_to_i8<<<N, 256, 0, stream>>>(d_tmp, m.w, m.scale, N, K);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaFree(d_tmp));
            return m;
        };

        d_fuse_w_      = load_f32("dspark_fuse.weight", 4 * 4);
        d_mask_embd_   = load_f32("mask_embd.weight", H);
        d_output_norm_ = load_f32("output_norm.weight", H);
        d_dspark_norm_ = load_f32("dspark_norm.weight", H);
        d_markov_w1_   = load_bf16("markov_w1.weight", size_t(vocab_padded) * MARKOV_RANK);
        d_joint_w_     = load_bf16("joint_proj.weight", size_t(3 * MARKOV_RANK) * (2 * MARKOV_RANK + 2 * H));
        d_joint_b_     = load_f32("joint_proj.bias", 3 * MARKOV_RANK);
        d_hout_w_      = load_bf16("dspark_hidden_out.weight", size_t(H) * MARKOV_RANK);
        d_hout_b_      = load_f32("dspark_hidden_out.bias", H);

        for (int il = 0; il < NUM_LAYERS; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& lw = layers_[il];
            lw.is_swa = swa_pat[il];
            lw.cache_slots = lw.is_swa ? (swa_window_ + 1) : std::min(max_seq_len, full_window_);

            lw.dflare_norm = load_f32(p + "dflare_norm.weight", H);
            lw.attn_norm   = load_f32(p + "attn_norm.weight", H);
            lw.ffn_norm    = load_f32(p + "ffn_norm.weight", H);
            lw.q_norm      = load_f32(p + "attn_q_norm.weight", D);
            lw.k_norm      = load_f32(p + "attn_k_norm.weight", D);
            lw.k_ctx_norm  = load_f32(p + "attn_k_ctx_norm.weight", D);

            lw.wq     = load_i8(p + "attn_q.weight", H_Q * D, H);
            lw.wk     = load_i8(p + "attn_k.weight", H_KV * D, H);
            lw.wv     = load_i8(p + "attn_v.weight", H_KV * D, H);
            lw.wo     = load_i8(p + "attn_output.weight", H, H_Q * D);
            lw.wk_ctx = load_bf16(p + "attn_k_ctx.weight", size_t(H_KV * D) * H);
            lw.wv_ctx = load_bf16(p + "attn_v_ctx.weight", size_t(H_KV * D) * H);
            lw.w_gate = load_i8(p + "ffn_gate.weight", INTER, H);
            lw.w_up   = load_i8(p + "ffn_up.weight", INTER, H);
            lw.w_down = load_i8(p + "ffn_down.weight", H, INTER);
        }
    }

    // If the target model stores unembed exclusively in EXL3 format, build a compact Q4_0 (~259 MiB)
    // or INT8 (~440 MiB, via NEFON_DSPARK_UNEMBED_I8=1) shadow on GPU in 4096-row chunks (~18 MiB temp)
    // so 24 GB CUDA GPUs never OOM outside the static arena.
    if (engine.unembed_weight() == nullptr &&
        engine.unembed_q4().w == nullptr &&
        engine.unembed_i8().w == nullptr &&
        engine.unembed_exl3().trellis != nullptr) {
        const auto& ux = engine.unembed_exl3();
        const bool use_i8_unembed = (std::getenv("NEFON_DSPARK_UNEMBED_I8") != nullptr);
        if (use_i8_unembed) {
            d_u_i8_.w     = arena.alloc_typed<int8_t>(size_t(vocab_unpadded_) * H, "dspark.unembed_i8.w");
            d_u_i8_.scale = arena.alloc_typed<float>(size_t(vocab_unpadded_), "dspark.unembed_i8.s");
        } else {
            d_u_q4_.w     = arena.alloc_typed<uint8_t>(size_t(vocab_unpadded_) * (H / 2), "dspark.unembed_q4.w");
            d_u_q4_.scale = arena.alloc_typed<__nv_bfloat16>(size_t(vocab_unpadded_) * (H / 32), "dspark.unembed_q4.s");
        }
        constexpr int kChunkRows = 4096; // 128-aligned; ~18 MiB BF16 for H=2304
        const int alloc_rows = std::min(ux.out_features, kChunkRows);
        __nv_bfloat16* tmp_u_bf16 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&tmp_u_bf16, size_t(alloc_rows) * ux.in_features * sizeof(__nv_bfloat16)));
        for (int row0 = 0; row0 < vocab_unpadded_; row0 += alloc_rows) {
            const int n_chunk = std::min(alloc_rows, ux.out_features - row0);
            const int valid_rows = std::min(n_chunk, vocab_unpadded_ - row0);
            launch_exl3_dequant_rows_to_bf16(
                ux.trellis, ux.suh, ux.svh, tmp_u_bf16,
                ux.in_features, ux.out_features, row0, n_chunk, ux.bits, stream);
            if (use_i8_unembed) {
                k_dspark_quantize_bf16_to_i8<<<valid_rows, 256, 0, stream>>>(
                    tmp_u_bf16, d_u_i8_.w + size_t(row0) * H, d_u_i8_.scale + size_t(row0), valid_rows, H);
            } else {
                k_dspark_quantize_bf16_to_q4<<<valid_rows, 128, 0, stream>>>(
                    tmp_u_bf16, d_u_q4_.w + size_t(row0) * (H / 2),
                    d_u_q4_.scale + size_t(row0) * (H / 32), valid_rows, H);
            }
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        HF_CUDA_CHECK(cudaFree(tmp_u_bf16));
    }

    // Size multi-slot DSpark KV + f_rnn buffers dynamically to fit arena headroom cleanly.
    size_t per_slot_bytes = size_t(FRNN_CAP) * H * sizeof(float);
    for (int il = 0; il < NUM_LAYERS; ++il) {
        per_slot_bytes += 2ULL * size_t(layers_[il].cache_slots) * H_KV * D * sizeof(__nv_bfloat16);
    }
    const size_t scratch_reserve = 32ULL << 20; // scratch buffers + safety margin
    const int req_slots = std::clamp(engine.max_batch_slots(), 1, MAX_SLOTS);
    if (arena.capacity() > arena.used() + scratch_reserve + per_slot_bytes) {
        const size_t avail = arena.capacity() - arena.used() - scratch_reserve;
        max_slots_ = std::clamp(static_cast<int>(avail / per_slot_bytes), 1, req_slots);
    } else {
        max_slots_ = 1;
    }
    for (int il = 0; il < NUM_LAYERS; ++il) {
        auto& lw = layers_[il];
        const size_t kv_elems = size_t(lw.cache_slots) * H_KV * D * size_t(max_slots_);
        lw.k_cache = arena.alloc_typed<__nv_bfloat16>(kv_elems, "dspark.k_cache");
        lw.v_cache = arena.alloc_typed<__nv_bfloat16>(kv_elems, "dspark.v_cache");
    }
    for (int s = 0; s < MAX_SLOTS; ++s) ctx_min_pos_[s] = -1;

    // Ring buffer & scratch allocations
    d_f_rnn_       = arena.alloc_typed<float>(size_t(max_slots_) * FRNN_CAP * H, "dspark.f_rnn");
    d_ctx_bf16_    = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H);
    d_kc_tmp_      = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H_KV * D);
    d_vc_tmp_      = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H_KV * D);

    d_anchor_id_   = arena.alloc_typed<int32_t>(1);
    d_cur_         = arena.alloc_typed<float>(size_t(B) * H);
    d_h_           = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H);
    d_q_           = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_Q * D);
    d_k_           = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_KV * D);
    d_v_           = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_KV * D);
    d_attn_out_    = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_Q * D);
    d_proj_        = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H);
    d_gate_        = arena.alloc_typed<__nv_bfloat16>(size_t(B) * INTER);
    d_up_          = arena.alloc_typed<__nv_bfloat16>(size_t(B) * INTER);

    d_base_logits_ = arena.alloc_typed<float>(size_t(B - 1) * vocab_unpadded_);
    d_cand_ids_    = arena.alloc_typed<int32_t>(size_t(B - 1) * K_CAND);
    d_cand_base_   = arena.alloc_typed<float>(size_t(B - 1) * K_CAND);

    d_rnn_state_   = arena.alloc_typed<float>(MARKOV_RANK);
    d_rnn_joint_   = arena.alloc_typed<__nv_bfloat16>(2 * MARKOV_RANK + 2 * H);
    d_rnn_proj_    = arena.alloc_typed<float>(3 * MARKOV_RANK);
    d_rnn_lat_     = arena.alloc_typed<__nv_bfloat16>(MARKOV_RANK);
    d_corr_        = arena.alloc_typed<float>(H);
    d_cand_scores_ = arena.alloc_typed<float>(K_CAND);
    d_cand_probs_  = arena.alloc_typed<float>(size_t(B - 1) * K_CAND);
    d_draft_out_   = arena.alloc_typed<int32_t>(B - 1);
    d_draft_conf_  = arena.alloc_typed<float>(B - 1);
    d_alt_out_     = arena.alloc_typed<int32_t>(B - 1);
    d_alt_conf_    = arena.alloc_typed<float>(B - 1);
    d_draft_meta_  = arena.alloc_typed<int32_t>(6);

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    ready_ = true;

    std::printf("[DSpark] Loaded 3-layer Block-8 neural drafter from %s (slots=%d, arena used=%.2f GiB / %.2f GiB)\n",
                weights_path.c_str(), max_slots_,
                double(arena.used()) / double(1ULL << 30),
                double(arena.capacity()) / double(1ULL << 30));
}

DSparkDrafter::~DSparkDrafter() {
    for (int s = 0; s < MAX_SLOTS; ++s) {
        if (graph_draft_exec_[s]) {
            (void)cudaGraphExecDestroy(graph_draft_exec_[s]);
            graph_draft_exec_[s] = nullptr;
        }
        if (graph_draft_[s]) {
            (void)cudaGraphDestroy(graph_draft_[s]);
            graph_draft_[s] = nullptr;
        }
    }
}

void DSparkDrafter::reset() {
    reset_slot(0);
}

void DSparkDrafter::reset_slot(int slot) {
    if (!ready_ || slot < 0 || slot >= max_slots_) return;
    ctx_min_pos_[slot] = -1;
    float* slot_frnn = d_f_rnn_ + size_t(slot) * FRNN_CAP * H;
    HF_CUDA_CHECK(cudaMemsetAsync(slot_frnn, 0, size_t(FRNN_CAP) * H * sizeof(float), engine_->stream()));
}

void DSparkDrafter::ingest_taps(float* const taps[4], int p0, int M) {
    ingest_taps_slot(0, taps, p0, M, 0);
}

void DSparkDrafter::ingest_taps_slot(int slot, float* const taps[4], int p0, int M, int tap_row_offset) {
    if (!ready_ || M <= 0 || slot < 0 || slot >= max_slots_) return;
    if (ctx_min_pos_[slot] < 0 || p0 < ctx_min_pos_[slot]) ctx_min_pos_[slot] = p0;
    cudaStream_t stream = engine_->stream();
    float* slot_frnn = d_f_rnn_ + size_t(slot) * FRNN_CAP * H;

    int offset = 0;
    while (offset < M) {
        const int chunk = std::min(max_chunk_, M - offset);
        const int cp0 = p0 + offset;
        const size_t tap_off = size_t(tap_row_offset + offset) * H;
        const float* t0 = taps[0] + tap_off;
        const float* t1 = taps[1] + tap_off;
        const float* t2 = taps[2] + tap_off;
        const float* t3 = taps[3] + tap_off;

        for (int il = 0; il < NUM_LAYERS; ++il) {
            auto& lw = layers_[il];
            const size_t kv_slot_off = size_t(slot) * size_t(lw.cache_slots) * H_KV * D;
            __nv_bfloat16* slot_kc = lw.k_cache + kv_slot_off;
            __nv_bfloat16* slot_vc = lw.v_cache + kv_slot_off;

            k_dspark_mix_taps_bf16<<<chunk, 256, 0, stream>>>(
                t0, t1, t2, t3, d_fuse_w_, il, lw.dflare_norm, d_ctx_bf16_, chunk);

            gemm_bf16(d_ctx_bf16_, lw.wk_ctx, d_kc_tmp_, chunk, H_KV * D, H);
            gemm_bf16(d_ctx_bf16_, lw.wv_ctx, d_vc_tmp_, chunk, H_KV * D, H);

            dim3 k_grid(H_KV, chunk);
            k_dspark_rmsnorm_rope_bf16<<<k_grid, 128, 0, stream>>>(
                d_kc_tmp_, slot_kc, lw.k_ctx_norm, cp0, rope_theta_, chunk, H_KV, true, lw.cache_slots);

            dim3 v_grid((H_KV * D + 255) / 256, chunk);
            k_dspark_scatter_v_bf16<<<v_grid, 256, 0, stream>>>(
                d_vc_tmp_, slot_vc, cp0, chunk, true, lw.cache_slots);
        }

        // Row 3 of dspark_fuse -> per-slot f_rnn ring buffer
        k_dspark_mix_taps_ring_f32<<<chunk, 256, 0, stream>>>(
            t0, t1, t2, t3, d_fuse_w_, 3, d_dspark_norm_, slot_frnn, cp0, FRNN_CAP, chunk);

        offset += chunk;
    }
}

int DSparkDrafter::draft_block8(
    int32_t anchor_tok, int anchor_pos, int32_t out_draft[7],
    float out_conf[7], float temperature, uint32_t rng_seed, StochasticOut* stoch_out)
{
    return draft_block8_slot(0, anchor_tok, anchor_pos, out_draft, out_conf, temperature, rng_seed, stoch_out);
}

int DSparkDrafter::draft_block8_slot(
    int slot, int32_t anchor_tok, int anchor_pos, int32_t out_draft[7],
    float out_conf[7], float temperature, uint32_t rng_seed, StochasticOut* stoch_out)
{
    if (!ready_ || slot < 0 || slot >= max_slots_) return 0;
    cudaStream_t stream = engine_->stream();

    static int prof_calls = 0;
    const bool prof = (std::getenv("NEFON_DSPARK_PROF") != nullptr && prof_calls < 5);
    const bool use_graph = (!prof && std::getenv("NEFON_NO_GRAPH") == nullptr);
    const float inv_temp = (temperature > 1e-5f) ? (1.0f / temperature) : 0.0f;
    int32_t inv_temp_bits = 0;
    std::memcpy(&inv_temp_bits, &inv_temp, sizeof(int32_t));
    const int32_t h_meta[6] = {
        anchor_tok,
        anchor_pos,
        (ctx_min_pos_[slot] >= 0 ? ctx_min_pos_[slot] : 0),
        (anchor_pos > 0 ? (anchor_pos - 1) : 0) % FRNN_CAP,
        inv_temp_bits,
        static_cast<int32_t>(rng_seed)
    };
    HF_CUDA_CHECK(cudaMemcpyAsync(d_draft_meta_, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice, stream));

    const auto& u_q4 = (engine_->unembed_q4().w != nullptr) ? engine_->unembed_q4() : d_u_q4_;
    const auto& u_i8 = (engine_->unembed_i8().w != nullptr) ? engine_->unembed_i8() : d_u_i8_;
    float* slot_frnn = d_f_rnn_ + size_t(slot) * FRNN_CAP * H;

    auto launch_body = [&](bool with_prof_events, cudaEvent_t ev[5]) {
        auto mark = [&](int i) {
            if (with_prof_events) {
                HF_CUDA_CHECK(cudaEventCreate(&ev[i]));
                HF_CUDA_CHECK(cudaEventRecord(ev[i], stream));
            }
        };
        mark(0);

        // 1. Initialize cur[0] = RMSNorm(embed[anchor_tok], embed_norm), cur[1..7] = mask_embd,
        //    zero d_rnn_state_[0..255], and seed d_anchor_id_[0] = anchor_tok.
        k_dspark_init_cur<<<B, 256, 0, stream>>>(
            0, engine_->embed_weight(), engine_->embed_norm(), d_mask_embd_, d_cur_, B,
            d_draft_meta_, d_rnn_state_, d_anchor_id_);

        // 2. 3 non-causal Block-8 transformer layers (per-row INT8 weights -> WMMA on RDNA3!)
        for (int il = 0; il < NUM_LAYERS; ++il) {
            auto& lw = layers_[il];
            const size_t kv_slot_off = size_t(slot) * size_t(lw.cache_slots) * H_KV * D;
            const __nv_bfloat16* slot_kc = lw.k_cache + kv_slot_off;
            const __nv_bfloat16* slot_vc = lw.v_cache + kv_slot_off;

            k_dspark_rmsnorm_f32_to_bf16<<<B, 256, 0, stream>>>(d_cur_, lw.attn_norm, d_h_, B);
            launch_gemv_int8_to_bf16(d_h_, lw.wq.w, lw.wq.scale, d_q_, B, H_Q * D, H, stream);
            launch_gemv_int8_to_bf16(d_h_, lw.wk.w, lw.wk.scale, d_k_, B, H_KV * D, H, stream);
            launch_gemv_int8_to_bf16(d_h_, lw.wv.w, lw.wv.scale, d_v_, B, H_KV * D, H, stream);

            k_dspark_rmsnorm_rope_bf16<<<dim3(H_Q, B), 128, 0, stream>>>(
                d_q_, d_q_, lw.q_norm, 0, rope_theta_, B, H_Q, false, 0, d_draft_meta_);
            k_dspark_rmsnorm_rope_bf16<<<dim3(H_KV, B), 128, 0, stream>>>(
                d_k_, d_k_, lw.k_norm, 0, rope_theta_, B, H_KV, false, 0, d_draft_meta_);

            k_dspark_block_attn_bf16<<<dim3(H_Q, B), 128, 0, stream>>>(
                d_q_, d_k_, d_v_, slot_kc, slot_vc,
                0, 0, lw.is_swa, swa_window_, lw.cache_slots, B, d_attn_out_, d_draft_meta_);

            launch_gemv_int8_to_bf16(d_attn_out_, lw.wo.w, lw.wo.scale, d_proj_, B, H, H_Q * D, stream);
            launch_add_f32_bf16(d_cur_, d_proj_, d_cur_, B * H, stream);

            k_dspark_rmsnorm_f32_to_bf16<<<B, 256, 0, stream>>>(d_cur_, lw.ffn_norm, d_h_, B);
            launch_gemv_int8_to_bf16(d_h_, lw.w_gate.w, lw.w_gate.scale, d_gate_, B, INTER, H, stream);
            launch_gemv_int8_to_bf16(d_h_, lw.w_up.w, lw.w_up.scale, d_up_, B, INTER, H, stream);
            k_dspark_swiglu_bf16<<<(B * INTER + 255) / 256, 256, 0, stream>>>(d_gate_, d_up_, B * INTER);
            launch_gemv_int8_to_bf16(d_gate_, lw.w_down.w, lw.w_down.scale, d_proj_, B, H, INTER, stream);
            launch_add_f32_bf16(d_cur_, d_proj_, d_cur_, B * H, stream);
        }

        // 3. Final output_norm -> d_cur_ (FP32) and d_h_ (BF16)
        k_dspark_final_norm<<<B, 256, 0, stream>>>(d_cur_, d_output_norm_, d_h_, B);
        mark(1);

        // 4. Base logits for slots 1..7: [7, H] @ target_unembed[V, H]^T -> [7, V] FP32
        if (u_q4.w != nullptr) {
            launch_gemv_q4_to_f32(d_h_ + H, u_q4.w, u_q4.scale, d_base_logits_, B - 1, vocab_unpadded_, H, stream);
        } else if (u_i8.w != nullptr) {
            launch_gemv_int8_to_f32(d_h_ + H, u_i8.w, u_i8.scale, d_base_logits_, B - 1, vocab_unpadded_, H, stream);
        } else {
            gemm_bf16_to_f32(d_h_ + H, engine_->unembed_weight(), d_base_logits_, B - 1, vocab_unpadded_, H);
        }
        mark(2);

        // 5. Exact Top-256 candidates per slot via 4-pass radix select
        k_dspark_top_cand<<<B - 1, 1024, 0, stream>>>(
            d_base_logits_, vocab_unpadded_, K_CAND, d_cand_ids_, d_cand_base_);
        mark(3);

        // 6. 7-step recurrent Markov GRU head (100% on-GPU, zero host syncs between steps)
        for (int s = 0; s < B - 1; ++s) {
            const float* hs = d_cur_ + size_t(s + 1) * H;
            k_dspark_markov_prep<<<1, 256, 0, stream>>>(
                d_anchor_id_, d_rnn_state_, hs, slot_frnn, 0, d_markov_w1_, d_rnn_joint_, d_draft_meta_);

            k_dspark_gemv_bf16_bias<<<(3 * MARKOV_RANK + 7) / 8, 256, 0, stream>>>(
                d_rnn_joint_, d_joint_w_, d_joint_b_, d_rnn_proj_, 3 * MARKOV_RANK, 2 * MARKOV_RANK + 2 * H);

            k_dspark_markov_gru_upd<<<1, 256, 0, stream>>>(
                d_rnn_proj_, d_rnn_state_, d_rnn_lat_);

            k_dspark_gemv_bf16_bias<<<(H + 7) / 8, 256, 0, stream>>>(
                d_rnn_lat_, d_hout_w_, d_hout_b_, d_corr_, H, MARKOV_RANK);

            const int32_t* cids = d_cand_ids_ + size_t(s) * K_CAND;
            const float* cbase  = d_cand_base_ + size_t(s) * K_CAND;
            if (u_q4.w != nullptr) {
                k_dspark_score_cand_q4<<<K_CAND / 8, 256, 0, stream>>>(
                    u_q4.w, u_q4.scale, d_corr_, cids, cbase, K_CAND, d_cand_scores_);
            } else if (u_i8.w != nullptr) {
                k_dspark_score_cand_i8<<<K_CAND / 8, 256, 0, stream>>>(
                    u_i8.w, u_i8.scale, d_corr_, cids, cbase, K_CAND, d_cand_scores_);
            } else {
                k_dspark_score_cand<<<K_CAND / 8, 256, 0, stream>>>(
                    engine_->unembed_weight(), d_corr_, cids, cbase, K_CAND, d_cand_scores_);
            }

            k_dspark_argmax_cand<<<1, 256, 0, stream>>>(
                d_cand_scores_, cids, K_CAND, s, d_draft_out_, d_anchor_id_,
                d_draft_conf_, d_cand_probs_, d_draft_meta_, d_alt_out_, d_alt_conf_);
        }
        mark(4);
    };

    cudaEvent_t ev[5]{};
    if (use_graph) {
        if (!graph_draft_exec_[slot]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            launch_body(false, ev);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph_draft_[slot]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&graph_draft_exec_[slot], graph_draft_[slot], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(graph_draft_exec_[slot], stream));
    } else {
        launch_body(prof, ev);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(out_draft, d_draft_out_, (B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (out_conf != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(out_conf, d_draft_conf_, (B - 1) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_alt_out_, d_alt_out_, (B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_alt_conf_, d_alt_conf_, (B - 1) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (stoch_out != nullptr && inv_temp > 0.0f) {
        HF_CUDA_CHECK(cudaMemcpyAsync(stoch_out->cand_ids, d_cand_ids_,
                                      size_t(B - 1) * K_CAND * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(stoch_out->cand_probs, d_cand_probs_,
                                      size_t(B - 1) * K_CAND * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (prof) {
        float ms[4]{};
        for (int i = 0; i < 4; ++i) HF_CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
        for (int i = 0; i < 5; ++i) HF_CUDA_CHECK(cudaEventDestroy(ev[i]));
        std::printf("[DSPARK_PROF #%d pos=%d] layers=%.2fms base=%.2fms top=%.2fms markov=%.2fms TOT=%.2fms\n",
                    prof_calls++, anchor_pos, ms[0], ms[1], ms[2], ms[3], ms[0] + ms[1] + ms[2] + ms[3]);
        std::fflush(stdout);
    }
    return B - 1;
}

} // namespace inkling2
} // namespace hf
