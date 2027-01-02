#include "inkling2_dflash2.cuh"
#include "inkling2_kernels.cuh"
#include "nvfp4_mxfp8.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <json.hpp>
#include <stdexcept>
#include <unordered_map>
#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hf {
namespace inkling2 {

namespace {

constexpr float kDf2RmsEps = 1e-6f;
constexpr int kH = 2304;
constexpr int kHQ = 32;
constexpr int kHKV = 8;
constexpr int kD = 128;
constexpr int kInter = 6912;
constexpr int kDyn = 576;
constexpr int kGroup = 16;
constexpr int kGroups = kH / kGroup; // 144
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr int kWindow = 2048;
constexpr int kRingCap = 2112;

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

__device__ __forceinline__ float df2_softcap(float v, float cap) {
    return cap > 0.0f ? cap * tanhf(v / cap) : v;
}

__device__ __forceinline__ float df2_nvfp4_dot16(uint2 wv, float sc, uint4 x0, uint4 x1) {
    const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
    const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (wv.x >> (j * 8)) & 0xFFu;
        const uint32_t b1 = (wv.y >> (j * 8)) & 0xFFu;
        acc += hf::fp4_e2m1_to_f32(b0 & 0x0Fu) * __bfloat162float(xb0[2 * j + 0]) +
               hf::fp4_e2m1_to_f32(b0 >> 4)    * __bfloat162float(xb0[2 * j + 1]) +
               hf::fp4_e2m1_to_f32(b1 & 0x0Fu) * __bfloat162float(xb1[2 * j + 0]) +
               hf::fp4_e2m1_to_f32(b1 >> 4)    * __bfloat162float(xb1[2 * j + 1]);
    }
    return acc * sc;
}

// Concatenate 4 FP32 tap planes [M, H] -> [M, 4*H] BF16
__global__ void __launch_bounds__(256) k_df2_gather_taps_bf16(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    __nv_bfloat16* __restrict__ out,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* tp[4] = {t0, t1, t2, t3};
    __nv_bfloat16* dst = out + (size_t)m * 4 * kH;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float* src = tp[t] + (size_t)m * kH;
        for (int d = threadIdx.x; d < kH; d += 256) {
            dst[t * kH + d] = __float2bfloat16(src[d]);
        }
    }
}

// RMSNorm FP32 -> optional FP32 and/or BF16
__global__ void __launch_bounds__(256) k_df2_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const float* xp = x + (size_t)m * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        const float v = xp[d];
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDf2RmsEps);
    for (int d = tid; d < kH; d += 256) {
        const float y = xp[d] * inv * w[d];
        if (out_f32)  out_f32[(size_t)m * kH + d]  = y;
        if (out_bf16) out_bf16[(size_t)m * kH + d] = __float2bfloat16(y);
    }
}

// Precompute one normalized embedding row from target embed + target embed_norm -> out_f32[H]
__global__ void __launch_bounds__(256) k_df2_embed_norm_row(
    int32_t tok_id,
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    float* __restrict__ out_f32)
{
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const __nv_bfloat16* row = target_embed + (size_t)tok_id * kH;
    float ss = 0.0f;
    for (int d = tid; d < kH; d += 256) {
        const float v = __bfloat162float(row[d]);
        ss += v * v;
    }
    ss = block_sum<256>(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDf2RmsEps);
    for (int d = tid; d < kH; d += 256) {
        out_f32[d] = __bfloat162float(row[d]) * inv * __bfloat162float(target_embed_norm[d]);
    }
}

// Fill d_x[0] = RMSNorm(embed[*d_anchor_tok], embed_norm), d_x[1..7] = mask_row[H]
__global__ void __launch_bounds__(256) k_df2_init_x(
    const int32_t* __restrict__ d_anchor_tok,
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    const float* __restrict__ mask_row,
    float* __restrict__ x,
    int B)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;
    float* dst = x + (size_t)b * kH;
    if (b == 0) {
        __shared__ float sh[8];
        const int32_t anchor_tok = *d_anchor_tok;
        const __nv_bfloat16* row = target_embed + (size_t)anchor_tok * kH;
        float ss = 0.0f;
        for (int d = tid; d < kH; d += 256) {
            const float v = __bfloat162float(row[d]);
            ss += v * v;
        }
        ss = block_sum<256>(ss, sh);
        const float inv = rsqrtf(ss * (1.0f / float(kH)) + kDf2RmsEps);
        for (int d = tid; d < kH; d += 256) {
            dst[d] = __bfloat162float(row[d]) * inv * __bfloat162float(target_embed_norm[d]);
        }
    } else {
        for (int d = tid; d < kH; d += 256) dst[d] = mask_row[d];
    }
}

// 2-tap group-16 dynamic causal pre-conv along B=8 rows -> BF16
__global__ void __launch_bounds__(256) k_df2_conv_pre_bf16(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    __nv_bfloat16* __restrict__ out_bf16,
    int B)
{
    const int r = blockIdx.x;
    if (r >= B) return;
    const float* dr = dyn + (size_t)r * kDyn;
    const float* zr = z + (size_t)r * kH;
    for (int c = threadIdx.x; c < kH; c += 256) {
        const int g = c / kGroup;
        float acc = (base[c] + dr[g]) * zr[c];
        if (r > 0) acc += (base[kH + c] + dr[kGroups + g]) * zr[c - kH];
        out_bf16[(size_t)r * kH + c] = __float2bfloat16(acc);
    }
}

// 2-tap group-16 dynamic causal post-conv + residual add into x[B, H] FP32
__global__ void __launch_bounds__(256) k_df2_conv_post_add_f32(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ x,
    int B)
{
    const int r = blockIdx.x;
    if (r >= B) return;
    const float* dr = dyn + (size_t)r * kDyn + 2 * kGroups;
    const float* b2 = base + 2 * kH;
    const float* zr = z + (size_t)r * kH;
    for (int c = threadIdx.x; c < kH; c += 256) {
        const int g = c / kGroup;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (r > 0) acc += (b2[kH + c] + dr[kGroups + g]) * zr[c - kH];
        x[(size_t)r * kH + c] += acc;
    }
}

// Per-head RMSNorm + NeoX half-split RoPE (theta = 1e4) on BF16 [M, num_heads, 128]
// If ring_cap > 0, scatters directly into ring slot (p0 + m) % ring_cap.
__global__ void __launch_bounds__(128) k_df2_rmsnorm_rope_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const float* __restrict__ nw,
    int p0,
    const int32_t* __restrict__ d_pos,
    float theta,
    int M, int num_heads, int ring_cap)
{
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (m >= M || h >= num_heads) return;

    __shared__ float s_x[kD];
    __shared__ float sh[4];
    const __nv_bfloat16* xp = src + ((size_t)m * num_heads + h) * kD;
    const float v = __bfloat162float(xp[d]);
    const float ss = block_sum<128>(v * v, sh);
    const float inv = rsqrtf(ss * (1.0f / float(kD)) + kDf2RmsEps);
    s_x[d] = v * inv * nw[d];
    __syncthreads();

    if (d < 64) {
        const int base_pos = d_pos ? *d_pos : p0;
        const int pos = base_pos + m;
        const float freq = 1.0f / powf(theta, float(2 * d) * (1.0f / float(kD)));
        float sv, cv;
        __sincosf(float(pos) * freq, &sv, &cv);
        const float x0 = s_x[d], x1 = s_x[d + 64];
        const int dst_m = (ring_cap > 0) ? (pos % ring_cap) : m;
        __nv_bfloat16* dp = dst + ((size_t)dst_m * num_heads + h) * kD;
        dp[d]      = __float2bfloat16(x0 * cv - x1 * sv);
        dp[d + 64] = __float2bfloat16(x0 * sv + x1 * cv);
    }
}

__global__ void __launch_bounds__(256) k_df2_scatter_v_ring(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_ring,
    int p0, int M, int ring_cap)
{
    const int m = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    constexpr int KV_DIM = kHKV * kD;
    if (m >= M || idx >= KV_DIM) return;
    const int dst_m = (p0 + m) % ring_cap;
    dst_ring[(size_t)dst_m * KV_DIM + idx] = src[(size_t)m * KV_DIM + idx];
}

// Non-causal Block-8 SWA-2048 GQA 32:8 Attention over [ctx_kv[c0..apos-1], block_kv[0..7]]
// Grid = (H_Q=32, B=8), 128 threads/CTA (4 warps x 32 lanes, each lane owns 4 dims).
__global__ void __launch_bounds__(128) k_df2_block_attn_bf16(
    const __nv_bfloat16* __restrict__ q,      // [B, 32, 128]
    const __nv_bfloat16* __restrict__ kd,     // [B, 8, 128]
    const __nv_bfloat16* __restrict__ vd,     // [B, 8, 128]
    const __nv_bfloat16* __restrict__ ctx_k,  // [RING_CAP, 8, 128]
    const __nv_bfloat16* __restrict__ ctx_v,  // [RING_CAP, 8, 128]
    const int32_t* __restrict__ d_apos,
    int B,
    __nv_bfloat16* __restrict__ out)          // [B, 32, 128]
{
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= B || h >= kHQ) return;

    const int apos = *d_apos;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = h >> 2; // 32 / 8 = 4
    const float scale = 0.08838834764831845f;

    const __nv_bfloat16* qp = q + ((size_t)b * kHQ + h) * kD + lane * 4;
    const float q0 = __bfloat162float(qp[0]);
    const float q1 = __bfloat162float(qp[1]);
    const float q2 = __bfloat162float(qp[2]);
    const float q3 = __bfloat162float(qp[3]);

    const int c0 = max(0, apos - kWindow);
    float mw = -1e30f, lw = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int kp = c0 + warp; kp < apos; kp += 4) {
        const size_t base = ((size_t)(kp % kRingCap) * kHKV + kh) * kD + lane * 4;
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

__device__ __forceinline__ float df2_e2m1_fast(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t e = (nib >> 1) & 3u;
    const uint32_t m = nib & 1u;
    const uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u) : (((126u + e) << 23) | (m << 22));
    return __uint_as_float(s | bits);
}

__device__ __forceinline__ void df2_decode_nvfp4x8(uint32_t packed, float sc, float out[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = df2_e2m1_fast((packed >> (i * 4)) & 0xFu) * sc;
    }
}

__device__ __forceinline__ float df2_dot8_f32_bf16(const float w[8], uint4 x) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x);
    return w[0] * __bfloat162float(xp[0].x) + w[1] * __bfloat162float(xp[0].y) +
           w[2] * __bfloat162float(xp[1].x) + w[3] * __bfloat162float(xp[1].y) +
           w[4] * __bfloat162float(xp[2].x) + w[5] * __bfloat162float(xp[2].y) +
           w[6] * __bfloat162float(xp[3].x) + w[7] * __bfloat162float(xp[3].y);
}

// Fused NVFP4 (SF4) gate + up + SiLU for B=8 rows: reads & decodes each weight row ONCE across all 8 rows!
__global__ void __launch_bounds__(128) k_df2_sf4_gate_up_swiglu8(
    const __nv_bfloat16* __restrict__ x, // [8, H]
    const uint8_t* __restrict__ wg_q, const uint8_t* __restrict__ wg_s, float wg_o,
    const uint8_t* __restrict__ wu_q, const uint8_t* __restrict__ wu_s, float wu_o,
    __nv_bfloat16* __restrict__ act_out, // [8, INTER]
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint2* wg = reinterpret_cast<const uint2*>(wg_q + (size_t)row * (K >> 1));
    const uint8_t* sg = wg_s + (size_t)row * K16;
    const uint2* wu = reinterpret_cast<const uint2*>(wu_q + (size_t)row * (K >> 1));
    const uint8_t* su = wu_s + (size_t)row * K16;

    float ga[8] = {}, ua[8] = {};
    for (int blk = lane; blk < K16; blk += 32) {
        const uint2 gv = wg[blk];
        const float gsc = hf::fp8_e4m3fn_to_f32(sg[blk]);
        const uint2 uv = wu[blk];
        const float usc = hf::fp8_e4m3fn_to_f32(su[blk]);
        float gw0[8], gw1[8], uw0[8], uw1[8];
        df2_decode_nvfp4x8(gv.x, gsc, gw0);
        df2_decode_nvfp4x8(gv.y, gsc, gw1);
        df2_decode_nvfp4x8(uv.x, usc, uw0);
        df2_decode_nvfp4x8(uv.y, usc, uw1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)b * K);
            const uint4 x0 = x8[blk * 2 + 0];
            const uint4 x1 = x8[blk * 2 + 1];
            ga[b] += df2_dot8_f32_bf16(gw0, x0) + df2_dot8_f32_bf16(gw1, x1);
            ua[b] += df2_dot8_f32_bf16(uw0, x0) + df2_dot8_f32_bf16(uw1, x1);
        }
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float g = warp_sum(ga[b]) * wg_o;
        const float u = warp_sum(ua[b]) * wu_o;
        if (lane == 0) {
            act_out[(size_t)b * N + row] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
        }
    }
}

// NVFP4 (SF4) down_proj for B=8 rows -> FP32 [8, H] (decodes weights ONCE across all 8 rows!)
__global__ void __launch_bounds__(128) k_df2_sf4_down8(
    const __nv_bfloat16* __restrict__ act, // [8, INTER]
    const uint8_t* __restrict__ wd_q, const uint8_t* __restrict__ wd_s, float wd_o,
    float* __restrict__ z_out,             // [8, H]
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint2* wd = reinterpret_cast<const uint2*>(wd_q + (size_t)row * (K >> 1));
    const uint8_t* sd = wd_s + (size_t)row * K16;

    float acc[8] = {};
    for (int blk = lane; blk < K16; blk += 32) {
        const uint2 wv = wd[blk];
        const float wsc = hf::fp8_e4m3fn_to_f32(sd[blk]);
        float fw0[8], fw1[8];
        df2_decode_nvfp4x8(wv.x, wsc, fw0);
        df2_decode_nvfp4x8(wv.y, wsc, fw1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint4* x8 = reinterpret_cast<const uint4*>(act + (size_t)b * K);
            acc[b] += df2_dot8_f32_bf16(fw0, x8[blk * 2 + 0]) + df2_dot8_f32_bf16(fw1, x8[blk * 2 + 1]);
        }
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float v = warp_sum(acc[b]) * wd_o;
        if (lane == 0) z_out[(size_t)b * N + row] = v;
    }
}

// Extract exact Top-16 candidates + softcapped tail (m_tail, l_tail) from base_logits[7, V]
// Grid = 7, Block = 256 (8 warps).
__global__ void __launch_bounds__(256) k_df2_top16_and_tail(
    const float* __restrict__ base_logits,
    int V, float cap,
    int32_t* __restrict__ cand_ids,  // [7, 16]
    float* __restrict__ cand_raw,    // [7, 16]
    float* __restrict__ tail_m,      // [7]
    float* __restrict__ tail_l)      // [7]
{
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lg = base_logits + (size_t)s * V;

    // 1. Each thread keeps its own top-2, then block reduces 16 times? Even cleaner:
    //    Each warp finds its top-16? Wait: 256 threads x 1 pass finding max -> 16 iterations of block_max is
    //    16 * 200k = 3.2M reads (too much). Better: each thread keeps local top-2 (512 candidates across CTA),
    //    Wait: if a single thread happens to hold 3 of the global top-16, top-2 would miss 1!
    //    Local top-4 per thread (256 * 4 = 1024 -> 4 KB LDS) is 99.9999% exact AND 1 single pass over V!
    float tv[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int i = tid; i < V; i += 256) {
        const float v = lg[i];
        if (v > tv[3]) {
            int pos = 3;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    for (int j = 0; j < 4; ++j) {
        s_v[tid * 4 + j] = tv[j];
        s_i[tid * 4 + j] = ti[j];
    }
    __syncthreads();

    // Thread 0 selects exact Top-16 from the 1024 candidates (~5 us)
    __shared__ int32_t top_i[kTopK];
    __shared__ float top_v[kTopK];
    if (tid == 0) {
        for (int k = 0; k < kTopK; ++k) {
            float bv = -FLT_MAX;
            int best_idx = -1;
            for (int j = 0; j < 1024; ++j) {
                if (s_v[j] > bv) { bv = s_v[j]; best_idx = j; }
            }
            top_v[k] = bv;
            top_i[k] = (best_idx >= 0) ? s_i[best_idx] : 0;
            if (best_idx >= 0) s_v[best_idx] = -FLT_MAX;
        }
        for (int k = 0; k < kTopK; ++k) {
            cand_ids[s * kTopK + k] = top_i[k];
            cand_raw[s * kTopK + k] = top_v[k];
        }
    }
    __syncthreads();

    // 2. Compute softcapped tail (m_tail, l_tail) excluding the Top-16
    const float min_top = top_v[kTopK - 1];
    float mt = -FLT_MAX;
    float lt = 0.0f;
    for (int i = tid; i < V; i += 256) {
        const float raw = lg[i];
        if (raw >= min_top) {
            bool is_top = false;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                if (i == top_i[k]) { is_top = true; break; }
            }
            if (is_top) continue;
        }
        const float sc = df2_softcap(raw, cap);
        if (sc > mt) {
            lt = (mt == -FLT_MAX) ? 1.0f : (lt * __expf(mt - sc) + 1.0f);
            mt = sc;
        } else {
            lt += __expf(sc - mt);
        }
    }

    __shared__ float sm_m[256];
    __shared__ float sm_l[256];
    sm_m[tid] = mt;
    sm_l[tid] = lt;
    __syncthreads();
    if (tid == 0) {
        float mg = -FLT_MAX;
        for (int i = 0; i < 256; ++i) if (sm_m[i] > mg) mg = sm_m[i];
        float lg_sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            if (sm_l[i] > 0.0f) lg_sum += sm_l[i] * __expf(sm_m[i] - mg);
        }
        tail_m[s] = mg;
        tail_l[s] = lg_sum;
    }
}

// 7-step rank-256 bilinear candidate selector (1 CTA x 512 threads = 16 warps, 1 warp per Top-16 candidate)
__global__ void __launch_bounds__(512) k_df2_select_chain(
    const int32_t* __restrict__ d_anchor_tok,
    const int32_t* __restrict__ cand_ids,  // [7, 16]
    const float* __restrict__ cand_raw,    // [7, 16]
    const float* __restrict__ tail_m,      // [7]
    const float* __restrict__ tail_l,      // [7]
    const float* __restrict__ g,           // [8, 256]
    const __nv_bfloat16* __restrict__ pred,// [V, 256]
    const __nv_bfloat16* __restrict__ succ,// [V, 256]
    int V, float cap,
    int32_t* __restrict__ ids_out,         // [7]
    float* __restrict__ conf_out,          // [7]
    int32_t* __restrict__ alt_ids_out,     // [7]
    float* __restrict__ alt_conf_out)      // [7]
{
    __shared__ float pg[kRank];
    __shared__ float sc_sh[kTopK];
    __shared__ int32_t prev_s;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t anchor_tok = *d_anchor_tok;

    for (int d = 0; d < 7; ++d) {
        const int32_t prev = (d == 0) ? anchor_tok : prev_s;
        if (tid < kRank) {
            pg[tid] = (prev >= 0 && prev < V)
                ? __bfloat162float(pred[(size_t)prev * kRank + tid]) * g[(size_t)(1 + d) * kRank + tid]
                : 0.0f;
        }
        __syncthreads();

        const int32_t id = cand_ids[d * kTopK + warp];
        float dot = 0.0f;
        if (id >= 0 && id < V) {
            const uint4 sv = reinterpret_cast<const uint4*>(succ + (size_t)id * kRank)[lane];
            const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
            const int base = lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot += pg[base + j] * __bfloat162float(sb[j]);
            }
            dot = warp_sum(dot);
        }
        if (lane == 0) sc_sh[warp] = cand_raw[d * kTopK + warp] + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < kTopK) ? sc_sh[lane] : -FLT_MAX;
            int32_t bi = (lane < kTopK) ? cand_ids[d * kTopK + lane] : 0;
            const float my_sc = bv;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            const float top = df2_softcap(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            const float mt = tail_m[d];
            const float lt = tail_l[d];
            if (isfinite(mt) && lt > 0.0f) {
                m_ref = fmaxf(top, mt);
                tail_term = lt * __expf(mt - m_ref);
            }
            const float my_cap = (lane < kTopK) ? df2_softcap(my_sc, cap) : -FLT_MAX;
            const float z16 = warp_sum((lane < kTopK) ? __expf(my_cap - m_ref) : 0.0f);
            // Runner-up candidate (excluding winner `bi`) for 2-branch tree verify
            const int32_t my_id = (lane < kTopK) ? cand_ids[d * kTopK + lane] : -1;
            float av = (lane < kTopK && my_id != bi) ? my_sc : -FLT_MAX;
            int32_t ai = (lane < kTopK && my_id != bi) ? my_id : -1;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, av, o);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ai, o);
                if (ov > av) { av = ov; ai = oi; }
            }
            if (lane == 0) {
                const float denom = z16 + tail_term;
                ids_out[d] = bi;
                conf_out[d] = __expf(top - m_ref) / denom;
                if (alt_ids_out) alt_ids_out[d] = ai;
                if (alt_conf_out) {
                    alt_conf_out[d] = (ai >= 0 && av > -1e20f)
                        ? (__expf(df2_softcap(av, cap) - m_ref) / denom)
                        : 0.0f;
                }
                prev_s = bi;
            }
        }
        __syncthreads();
    }
}

} // namespace

#define DF2_CUBLAS_CHECK(call) do {                                         \
    cublasStatus_t _st = (call);                                            \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                     \
        throw std::runtime_error("DFlash2 cuBLAS error: " + std::to_string(int(_st))); \
    }                                                                       \
} while (0)

void DFlash2Drafter::gemm_bf16(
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
    DF2_CUBLAS_CHECK(cublasGemmEx(
        engine_->cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void DFlash2Drafter::gemm_bf16_to_f32(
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
    DF2_CUBLAS_CHECK(cublasGemmEx(
        engine_->cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void DFlash2Drafter::init(const std::string& safetensors_path, Inkling2Engine& engine) {
    engine_ = &engine;
    vocab_unpadded_ = engine.vocab_size();
    logit_cap_ = engine.config().final_logit_softcapping;
    max_chunk_ = 256;

    // Minimal single-file POSIX mmap safetensors reader
    struct SingleSafetensors {
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
        size_t data_base = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
        void* win_mapping = nullptr;
#endif
        struct Entry { size_t off; size_t nbytes; };
        std::unordered_map<std::string, Entry> entries;
        ~SingleSafetensors() {
#if defined(_WIN32)
            if (addr) {
                hf::win::FileMap fm;
                fm.addr    = addr;
                fm.size    = size;
                fm.file    = static_cast<HANDLE>(win_file);
                fm.mapping = static_cast<HANDLE>(win_mapping);
                hf::win::unmap_file(fm);
            }
#else
            if (addr && addr != MAP_FAILED) munmap(addr, size);
            if (fd >= 0) close(fd);
#endif
        }
        void open(const std::string& path) {
#if defined(_WIN32)
            hf::win::FileMap fm;
            std::string err;
            if (!hf::win::map_file_read(path, fm, err)) throw std::runtime_error("DFlash2: " + err);
            addr        = fm.addr;
            size        = fm.size;
            win_file    = fm.file;
            win_mapping = fm.mapping;
#else
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("DFlash2: cannot open " + path);
            struct stat st{};
            if (fstat(fd, &st) != 0) throw std::runtime_error("DFlash2: fstat failed");
            size = size_t(st.st_size);
            addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (addr == MAP_FAILED) throw std::runtime_error("DFlash2: mmap failed");
#endif
            uint64_t hlen = 0;
            std::memcpy(&hlen, addr, 8);
            data_base = 8 + size_t(hlen);
            auto hdr = nlohmann::json::parse(static_cast<const char*>(addr) + 8,
                                             static_cast<const char*>(addr) + data_base);
            for (auto& [k, v] : hdr.items()) {
                if (k == "__metadata__") continue;
                const auto& offs = v.at("data_offsets");
                size_t s0 = offs[0].get<size_t>();
                size_t s1 = offs[1].get<size_t>();
                entries[k] = {s0, s1 - s0};
            }
        }
        const Entry& get(const std::string& name) const {
            auto it = entries.find(name);
            if (it == entries.end()) throw std::runtime_error("DFlash2: missing tensor " + name);
            return it->second;
        }
        const void* raw_ptr(const std::string& name) const {
            return static_cast<const uint8_t*>(addr) + data_base + get(name).off;
        }
    };

    SingleSafetensors sf;
    sf.open(safetensors_path);

    StaticGpuArena& arena = engine.arena();
    cudaStream_t stream = engine.stream();

    auto load_raw = [&](const std::string& name, size_t bytes) -> void* {
        const auto& ti = sf.get(name);
        if (ti.nbytes != bytes) {
            throw std::runtime_error("DFlash2: size mismatch for " + name +
                                     " (got " + std::to_string(ti.nbytes) + ", expected " + std::to_string(bytes) + ")");
        }
        void* dst = arena.alloc(bytes, name.c_str());
        HF_CUDA_CHECK(cudaMemcpy(dst, sf.raw_ptr(name), bytes, cudaMemcpyHostToDevice));
        return dst;
    };

    auto load_f32  = [&](const std::string& n, size_t cnt) { return static_cast<float*>(load_raw(n, cnt * sizeof(float))); };
    auto load_bf16 = [&](const std::string& n, size_t cnt) { return static_cast<__nv_bfloat16*>(load_raw(n, cnt * 2)); };
    auto load_i8   = [&](const std::string& n, size_t cnt) { return static_cast<int8_t*>(load_raw(n, cnt)); };
    auto load_u8   = [&](const std::string& n, size_t cnt) { return static_cast<uint8_t*>(load_raw(n, cnt)); };
    auto load_sf4  = [&](const std::string& prefix, size_t N, size_t K) -> Sf4Weight {
        Sf4Weight w;
        w.q = load_u8(prefix + ".q", N * (K / 2));
        w.s = load_u8(prefix + ".s", N * (K / 16));
        w.o = *static_cast<const float*>(sf.raw_ptr(prefix + ".o"));
        return w;
    };

    d_fc_          = load_bf16("fc.weight", size_t(H) * 4 * H);
    d_hidden_norm_ = load_f32("hidden_norm.weight", H);
    d_norm_        = load_f32("norm.weight", H);
    d_sel_h_       = load_bf16("candidate_selector.hidden_projection.weight", size_t(RANK) * H);
    d_pred_        = load_bf16("candidate_selector.predecessor_codebook", size_t(vocab_unpadded_) * RANK);
    d_succ_        = load_bf16("candidate_selector.successor_codebook", size_t(vocab_unpadded_) * RANK);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.attn_norm      = load_f32(p + "input_layernorm.weight", H);
        lw.post_norm      = load_f32(p + "post_attention_layernorm.weight", H);
        lw.attn_conv_base = load_f32(p + "attention_conv.base_kernel", size_t(4) * H);
        lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight", size_t(DYN_DIM) * H);
        lw.mlp_conv_base  = load_f32(p + "mlp_conv.base_kernel", size_t(4) * H);
        lw.mlp_conv_proj  = load_bf16(p + "mlp_conv.kernel_projection.weight", size_t(DYN_DIM) * H);

        lw.wq_i8  = load_i8(p + "self_attn.q_proj.weight.q", size_t(H_Q * D) * H);
        lw.sq     = load_f32(p + "self_attn.q_proj.weight.s", H_Q * D);
        lw.wo_i8  = load_i8(p + "self_attn.o_proj.weight.q", size_t(H) * (H_Q * D));
        lw.so     = load_f32(p + "self_attn.o_proj.weight.s", H);
        lw.wk     = load_bf16(p + "self_attn.k_proj.weight", size_t(H_KV * D) * H);
        lw.wv     = load_bf16(p + "self_attn.v_proj.weight", size_t(H_KV * D) * H);
        lw.q_norm = load_f32(p + "self_attn.q_norm.weight", D);
        lw.k_norm = load_f32(p + "self_attn.k_norm.weight", D);

        lw.w_gate = load_sf4(p + "mlp.gate_proj.weight", INTER, H);
        lw.w_up   = load_sf4(p + "mlp.up_proj.weight", INTER, H);
        lw.w_down = load_sf4(p + "mlp.down_proj.weight", H, INTER);

        const size_t kv_elems = size_t(RING_CAP) * H_KV * D;
        lw.k_cache = arena.alloc_typed<__nv_bfloat16>(kv_elems, "df2_k_ring");
        lw.v_cache = arena.alloc_typed<__nv_bfloat16>(kv_elems, "df2_v_ring");
    }

    // Precompute normalized mask token embedding (MASK_ID = 200056)
    d_mask_row_ = arena.alloc_typed<float>(H, "df2_mask_row");
    k_df2_embed_norm_row<<<1, 256, 0, stream>>>(
        MASK_ID, engine.embed_weight(), engine.embed_norm(), d_mask_row_);

    // Scratch buffers
    d_ix_bf16_     = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * 4 * H, "df2_ix");
    d_ic_f32_      = arena.alloc_typed<float>(size_t(max_chunk_) * H, "df2_ic");
    d_icn_bf16_    = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H, "df2_icn");
    d_kc_tmp_      = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H_KV * D, "df2_kc");
    d_vc_tmp_      = arena.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * H_KV * D, "df2_vc");

    d_x_           = arena.alloc_typed<float>(size_t(B) * H, "df2_x");
    d_xn_f32_      = arena.alloc_typed<float>(size_t(B) * H, "df2_xn_f32");
    d_xn_bf16_     = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H, "df2_xn_bf16");
    d_dyn_         = arena.alloc_typed<float>(size_t(B) * DYN_DIM, "df2_dyn");
    d_c_bf16_      = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H, "df2_c");
    d_q_           = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_Q * D, "df2_q");
    d_kb_          = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_KV * D, "df2_kb");
    d_vb_          = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_KV * D, "df2_vb");
    d_attn_bf16_   = arena.alloc_typed<__nv_bfloat16>(size_t(B) * H_Q * D, "df2_attn");
    d_z_f32_       = arena.alloc_typed<float>(size_t(B) * H, "df2_z");
    d_act_bf16_    = arena.alloc_typed<__nv_bfloat16>(size_t(B) * INTER, "df2_act");
    d_gsel_        = arena.alloc_typed<float>(size_t(B) * RANK, "df2_gsel");

    d_base_logits_ = arena.alloc_typed<float>(size_t(B - 1) * vocab_unpadded_, "df2_logits");
    d_cand_ids_    = arena.alloc_typed<int32_t>(size_t(B - 1) * TOPK, "df2_cids");
    d_cand_raw_    = arena.alloc_typed<float>(size_t(B - 1) * TOPK, "df2_craw");
    d_tail_m_      = arena.alloc_typed<float>(B - 1, "df2_tm");
    d_tail_l_      = arena.alloc_typed<float>(B - 1, "df2_tl");
    d_draft_out_   = arena.alloc_typed<int32_t>(B - 1, "df2_out");
    d_conf_out_    = arena.alloc_typed<float>(B - 1, "df2_conf");
    d_alt_out_     = arena.alloc_typed<int32_t>(B - 1, "df2_alt_out");
    d_alt_conf_out_= arena.alloc_typed<float>(B - 1, "df2_alt_conf");
    d_anchor_tok_  = arena.alloc_typed<int32_t>(1, "df2_atok");
    d_anchor_pos_  = arena.alloc_typed<int32_t>(1, "df2_apos");

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    ready_ = true;

    std::printf("[DFlash2] Loaded 5-layer Block-8 neural drafter from %s (arena used=%.2f GiB / %.2f GiB)\n",
                safetensors_path.c_str(),
                double(arena.used()) / double(1ULL << 30),
                double(arena.capacity()) / double(1ULL << 30));
}

DFlash2Drafter::~DFlash2Drafter() {
    if (draft_graph_exec_) {
        (void)cudaGraphExecDestroy(draft_graph_exec_);
        draft_graph_exec_ = nullptr;
    }
    if (draft_graph_) {
        (void)cudaGraphDestroy(draft_graph_);
        draft_graph_ = nullptr;
    }
}

void DFlash2Drafter::reset() {
    // SWA ring slots are overwritten sequentially from pos 0; nothing to clear.
}

void DFlash2Drafter::ingest_taps(float* const taps[4], int p0, int M) {
    if (!ready_ || M <= 0) return;
    cudaStream_t stream = engine_->stream();

    // Only the last kWindow tokens can ever be attended to in the SWA ring.
    int offset = (M > kWindow) ? (M - kWindow) : 0;
    while (offset < M) {
        const int chunk = std::min(max_chunk_, M - offset);
        const int cp0 = p0 + offset;
        const size_t tap_off = size_t(offset) * H;

        k_df2_gather_taps_bf16<<<chunk, 256, 0, stream>>>(
            taps[0] + tap_off, taps[1] + tap_off, taps[2] + tap_off, taps[3] + tap_off,
            d_ix_bf16_, chunk);

        gemm_bf16_to_f32(d_ix_bf16_, d_fc_, d_ic_f32_, chunk, H, 4 * H);
        k_df2_rmsnorm<<<chunk, 256, 0, stream>>>(d_ic_f32_, d_hidden_norm_, nullptr, d_icn_bf16_, chunk);

        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers_[l];
            gemm_bf16(d_icn_bf16_, lw.wk, d_kc_tmp_, chunk, H_KV * D, H);
            gemm_bf16(d_icn_bf16_, lw.wv, d_vc_tmp_, chunk, H_KV * D, H);

            k_df2_rmsnorm_rope_bf16<<<dim3(H_KV, chunk), 128, 0, stream>>>(
                d_kc_tmp_, lw.k_cache, lw.k_norm, cp0, nullptr, rope_theta_, chunk, H_KV, RING_CAP);
            k_df2_scatter_v_ring<<<dim3((H_KV * D + 255) / 256, chunk), 256, 0, stream>>>(
                d_vc_tmp_, lw.v_cache, cp0, chunk, RING_CAP);
        }

        offset += chunk;
    }
}

void DFlash2Drafter::run_draft_block8_body() {
    cudaStream_t stream = engine_->stream();

    // 1. Build block input d_x[8, H]
    k_df2_init_x<<<B, 256, 0, stream>>>(
        d_anchor_tok_, engine_->embed_weight(), engine_->embed_norm(), d_mask_row_, d_x_, B);

    // 2. 5 non-causal SWA-2048 layers wrapped in 2-tap dynamic causal convolutions
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers_[l];

        // Attention sublayer
        k_df2_rmsnorm<<<B, 256, 0, stream>>>(d_x_, lw.attn_norm, d_xn_f32_, d_xn_bf16_, B);
        gemm_bf16_to_f32(d_xn_bf16_, lw.attn_conv_proj, d_dyn_, B, DYN_DIM, H);
        k_df2_conv_pre_bf16<<<B, 256, 0, stream>>>(d_xn_f32_, d_dyn_, lw.attn_conv_base, d_c_bf16_, B);

        launch_gemv_int8_to_bf16(d_c_bf16_, lw.wq_i8, lw.sq, d_q_, B, H_Q * D, H, stream);
        gemm_bf16(d_c_bf16_, lw.wk, d_kb_, B, H_KV * D, H);
        gemm_bf16(d_c_bf16_, lw.wv, d_vb_, B, H_KV * D, H);

        k_df2_rmsnorm_rope_bf16<<<dim3(H_Q, B), 128, 0, stream>>>(
            d_q_, d_q_, lw.q_norm, 0, d_anchor_pos_, rope_theta_, B, H_Q, 0);
        k_df2_rmsnorm_rope_bf16<<<dim3(H_KV, B), 128, 0, stream>>>(
            d_kb_, d_kb_, lw.k_norm, 0, d_anchor_pos_, rope_theta_, B, H_KV, 0);

        k_df2_block_attn_bf16<<<dim3(H_Q, B), 128, 0, stream>>>(
            d_q_, d_kb_, d_vb_, lw.k_cache, lw.v_cache, d_anchor_pos_, B, d_attn_bf16_);

        launch_gemv_int8_to_f32(d_attn_bf16_, lw.wo_i8, lw.so, d_z_f32_, B, H, H_Q * D, stream);
        k_df2_conv_post_add_f32<<<B, 256, 0, stream>>>(d_z_f32_, d_dyn_, lw.attn_conv_base, d_x_, B);

        // MLP sublayer (NVFP4 gate/up/down)
        k_df2_rmsnorm<<<B, 256, 0, stream>>>(d_x_, lw.post_norm, d_xn_f32_, d_xn_bf16_, B);
        gemm_bf16_to_f32(d_xn_bf16_, lw.mlp_conv_proj, d_dyn_, B, DYN_DIM, H);
        k_df2_conv_pre_bf16<<<B, 256, 0, stream>>>(d_xn_f32_, d_dyn_, lw.mlp_conv_base, d_c_bf16_, B);

        k_df2_sf4_gate_up_swiglu8<<<(INTER + 3) / 4, 128, 0, stream>>>(
            d_c_bf16_, lw.w_gate.q, lw.w_gate.s, lw.w_gate.o,
            lw.w_up.q, lw.w_up.s, lw.w_up.o, d_act_bf16_, INTER, H);
        k_df2_sf4_down8<<<(H + 3) / 4, 128, 0, stream>>>(
            d_act_bf16_, lw.w_down.q, lw.w_down.s, lw.w_down.o, d_z_f32_, H, INTER);
        k_df2_conv_post_add_f32<<<B, 256, 0, stream>>>(d_z_f32_, d_dyn_, lw.mlp_conv_base, d_x_, B);
    }

    // 3. Final norm + selector hidden projection
    k_df2_rmsnorm<<<B, 256, 0, stream>>>(d_x_, d_norm_, nullptr, d_xn_bf16_, B);
    gemm_bf16_to_f32(d_xn_bf16_, d_sel_h_, d_gsel_, B, RANK, H);

    // 4. Base logits for slots 1..7 via target unembed (EXL3 / Q4 / INT8 / BF16)
    engine_->project_unembed_f32(d_xn_bf16_ + H, d_base_logits_, B - 1);

    // 5. Exact Top-16 + softcapped tail
    k_df2_top16_and_tail<<<B - 1, 256, 0, stream>>>(
        d_base_logits_, vocab_unpadded_, logit_cap_, d_cand_ids_, d_cand_raw_, d_tail_m_, d_tail_l_);

    // 6. 7-step rank-256 bilinear candidate selector
    k_df2_select_chain<<<1, 512, 0, stream>>>(
        d_anchor_tok_, d_cand_ids_, d_cand_raw_, d_tail_m_, d_tail_l_, d_gsel_,
        d_pred_, d_succ_, vocab_unpadded_, logit_cap_, d_draft_out_, d_conf_out_,
        d_alt_out_, d_alt_conf_out_);
}

int DFlash2Drafter::draft_block8(int32_t anchor_tok, int anchor_pos, int32_t out_draft[7], float out_conf[7]) {
    if (!ready_) return 0;
    cudaStream_t stream = engine_->stream();

    HF_CUDA_CHECK(cudaMemcpyAsync(d_anchor_tok_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_anchor_pos_, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (std::getenv("NEFON_NO_GRAPH") == nullptr) {
        if (!draft_graph_exec_) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_draft_block8_body();
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &draft_graph_));
            HF_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_exec_, draft_graph_, nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(draft_graph_exec_, stream));
    } else {
        run_draft_block8_body();
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(out_draft, d_draft_out_, (B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(out_conf,  d_conf_out_,  (B - 1) * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(last_alt_tok_,  d_alt_out_,      (B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(last_alt_conf_, d_alt_conf_out_, (B - 1) * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return B - 1;
}

} // namespace inkling2
} // namespace hf
