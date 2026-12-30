#include "qwen4_dflash2.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <stdexcept>

namespace hf {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

inline uint16_t host_f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float host_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

// 1. Capture collapsed 4-stream HyperConnection hidden state into interleaved d_taps[t, tap_slot, d]
__global__ void __launch_bounds__(256) k_q4df2_capture_tap(
    const float* __restrict__ streams,    // [M, 4, 2048]
    const float* __restrict__ pend_y,     // nullable [M, 2048]
    const float* __restrict__ pend_post,  // nullable [M, 4]
    __nv_bfloat16* __restrict__ taps_out, // [M, 5 * 2048]
    int tap_slot,
    int num_taps,
    int H)
{
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float* st = streams + (size_t)t * 4 * H + d;
    float sum = st[0 * H] + st[1 * H] + st[2 * H] + st[3 * H];
    if (pend_y != nullptr && pend_post != nullptr) {
        const float* pp = pend_post + (size_t)t * 4;
        const float y = pend_y[(size_t)t * H + d];
        sum += (pp[0] + pp[1] + pp[2] + pp[3]) * y;
    }
    taps_out[((size_t)t * num_taps + tap_slot) * H + d] = f32_to_bf16(sum);
}

// 2. Group-32 symmetric Q4_0 helper: dot 32 packed nibbles with 32 BF16 activations
__device__ __forceinline__ float q4_dot32_bf16(
    uint4 wv, float sc, uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4 xs[4] = {x0, x1, x2, x3};
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xs[p]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (j * 8)) & 0xFFu;
            const float w_lo = float(int(byte & 0x0Fu) - 8);
            const float w_hi = float(int(byte >> 4) - 8);
            acc += w_lo * bf16_to_f32(xb[j * 2 + 0]) + w_hi * bf16_to_f32(xb[j * 2 + 1]);
        }
    }
    return acc * sc;
}

// 2b. Fast Q4_0 -> BF16 dequantization for prefill hipBLAS/cuBLAS Tensor Core GEMM (M > 8)
__global__ void __launch_bounds__(256) k_q4df2_dequant_q4_to_bf16(
    const uint8_t* __restrict__ w_q4,
    const __nv_bfloat16* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K)
{
    const size_t total_bytes = size_t(N) * size_t(K >> 1);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;
    const uint8_t byte = w_q4[idx];
    const float sc = bf16_to_f32(w_sc[idx >> 4]); // 16 bytes = 32 weights per scale group
    const float v0 = float(int(byte & 0x0Fu) - 8) * sc;
    const float v1 = float(int(byte >> 4) - 8) * sc;
    out_bf16[idx * 2 + 0] = f32_to_bf16(v0);
    out_bf16[idx * 2 + 1] = f32_to_bf16(v1);
}

// 2c. Fast Q8_0 -> BF16 dequantization for prefill hipBLAS/cuBLAS Tensor Core GEMM (M > 8)
__global__ void __launch_bounds__(256) k_q4df2_dequant_q8_to_bf16(
    const int8_t* __restrict__ w_q8,
    const __nv_bfloat16* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K)
{
    const size_t total = size_t(N) * size_t(K);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float sc = bf16_to_f32(w_sc[idx >> 5]);
    out_bf16[idx] = f32_to_bf16(float(w_q8[idx]) * sc);
}

// 2d. Group-32 symmetric Q8_0 helper: dot 32 int8 weights with 32 BF16 activations
__device__ __forceinline__ float q8_dot32_bf16(
    uint4 w0, uint4 w1, float sc, uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    const int8_t* wb0 = reinterpret_cast<const int8_t*>(&w0);
    const int8_t* wb1 = reinterpret_cast<const int8_t*>(&w1);
    const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
    const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
    const __nv_bfloat16* xb2 = reinterpret_cast<const __nv_bfloat16*>(&x2);
    const __nv_bfloat16* xb3 = reinterpret_cast<const __nv_bfloat16*>(&x3);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc += float(wb0[i])     * bf16_to_f32(xb0[i]);
        acc += float(wb0[i + 8]) * bf16_to_f32(xb1[i]);
        acc += float(wb1[i])     * bf16_to_f32(xb2[i]);
        acc += float(wb1[i + 8]) * bf16_to_f32(xb3[i]);
    }
    return acc * sc;
}

// 3b. Vectorized Wave32 Q8_0 GEMM (1 <= M <= 8, K % 32 == 0):
//     Hoists int8->float weight dequantization ONCE per 32-weight block across all M tokens (8x fewer converts!)
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_q8(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_q8,
    const __nv_bfloat16* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m0  = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) return;

    const int cnt = min(TILE_M, M - m0);
    const int K32 = K >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + (size_t)row * K);
    const __nv_bfloat16* sc_row = W_sc + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 w0 = w16[blk * 2 + 0];
        const uint4 w1 = w16[blk * 2 + 1];
        const float sc = bf16_to_f32(sc_row[blk]);
        const int8_t* wb0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* wb1 = reinterpret_cast<const int8_t*>(&w1);
        float wf[32];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            wf[i]      = float(wb0[i]) * sc;
            wf[i + 16] = float(wb1[i]) * sc;
        }
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)(m0 + m) * K) + blk * 4;
                float d = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint4 xv = x8[g];
                    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        d = fmaf(wf[g * 8 + i], bf16_to_f32(xb[i]), d);
                    }
                }
                acc[m] += d;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)(m0 + m) * N + row] = f32_to_bf16(v);
        }
    }
}

// 3b-fast. Dynamic group-32 symmetric INT8 activation quantizer [M, K] BF16 -> (int8[M, K], float[M, K/32])
//          1 warp per 32-element group (8 warps = 256 threads/CTA). < 3 us for [8, 2048] or [8, 6144].
__global__ void __launch_bounds__(256) k_q4df2_quant_act_q8(
    const __nv_bfloat16* __restrict__ A,
    int8_t* __restrict__ A_q8,
    float* __restrict__ A_sc,
    int M, int K)
{
    const int K32 = K >> 5;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= M * K32) return;
    const int lane = threadIdx.x & 31;
    const int base = wg << 5;

    const float v = bf16_to_f32(A[base + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) A_sc[wg] = sc;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    A_q8[base + lane] = static_cast<int8_t>(q);
}

// 3b-dp4a. Hardware INT8 __dp4a GEMM (W_q8 x A_q8 -> BF16, 1 <= M <= 8, K % 32 == 0):
//          8x fewer VALU ops (v_dot4_i32_i8 / sudot4), 4x fewer VGPRs, 2x less L1 activation traffic!
template <int TILE_M, int ROWS_PER_CTA = 4>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32) k_q4df2_gemm_q8_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const int8_t* __restrict__ W_q8,
    const __nv_bfloat16* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ROWS_PER_CTA + warp;
    const int m0   = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) return;

    const int cnt = min(TILE_M, M - m0);
    const int K32 = K >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + (size_t)row * K);
    const __nv_bfloat16* wsc_row = W_sc + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 w0 = w16[blk * 2 + 0];
        const uint4 w1 = w16[blk * 2 + 1];
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)(m0 + m) * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), isum);
                isum = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), isum);
                isum = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), isum);
                isum = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), isum);
                isum = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), isum);
                isum = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), isum);
                isum = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), isum);
                isum = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)(m0 + m) * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)(m0 + m) * N + row] = f32_to_bf16(v);
        }
    }
}

// Fused QKV __dp4a GEMM (1 launch instead of 3, shared quantized A_q8)
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_qkv_q8_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const int8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq, __nv_bfloat16* __restrict__ Cq,
    const int8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk, __nv_bfloat16* __restrict__ Ck,
    const int8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv, __nv_bfloat16* __restrict__ Cv,
    int M, int Nq, int Nkv, int K)
{
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= Nq + 2 * Nkv) return;

    const int8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int row, N;
    if (g_row < Nq) {
        W = Wq; S = Sq; C = Cq; row = g_row; N = Nq;
    } else if (g_row < Nq + Nkv) {
        W = Wk; S = Sk; C = Ck; row = g_row - Nq; N = Nkv;
    } else {
        W = Wv; S = Sv; C = Cv; row = g_row - Nq - Nkv; N = Nkv;
    }

    const int K32 = K >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const __nv_bfloat16* wsc_row = S + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 w0 = w16[blk * 2 + 0];
        const uint4 w1 = w16[blk * 2 + 1];
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), isum);
                isum = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), isum);
                isum = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), isum);
                isum = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), isum);
                isum = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), isum);
                isum = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), isum);
                isum = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), isum);
                isum = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)m * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)m * N + row] = f32_to_bf16(v);
        }
    }
}

// Fused K+V __dp4a GEMM (1 launch instead of 2, shared quantized A_q8)
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_kv_q8_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const int8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk, __nv_bfloat16* __restrict__ Ck,
    const int8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv, __nv_bfloat16* __restrict__ Cv,
    int M, int Nkv, int K)
{
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= 2 * Nkv) return;

    const int8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int row;
    if (g_row < Nkv) {
        W = Wk; S = Sk; C = Ck; row = g_row;
    } else {
        W = Wv; S = Sv; C = Cv; row = g_row - Nkv;
    }

    const int K32 = K >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const __nv_bfloat16* wsc_row = S + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 w0 = w16[blk * 2 + 0];
        const uint4 w1 = w16[blk * 2 + 1];
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(static_cast<int>(w0.x), static_cast<int>(a0.x), isum);
                isum = __dp4a(static_cast<int>(w0.y), static_cast<int>(a0.y), isum);
                isum = __dp4a(static_cast<int>(w0.z), static_cast<int>(a0.z), isum);
                isum = __dp4a(static_cast<int>(w0.w), static_cast<int>(a0.w), isum);
                isum = __dp4a(static_cast<int>(w1.x), static_cast<int>(a1.x), isum);
                isum = __dp4a(static_cast<int>(w1.y), static_cast<int>(a1.y), isum);
                isum = __dp4a(static_cast<int>(w1.z), static_cast<int>(a1.z), isum);
                isum = __dp4a(static_cast<int>(w1.w), static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)m * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)m * Nkv + row] = f32_to_bf16(v);
        }
    }
}

// Fused Gate + Up + SiLU*Mul __dp4a GEMM (eliminates d_up write/read & silu launch, reads A_q8 once!)
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_gate_up_silu_q8_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const int8_t* __restrict__ Wg, const __nv_bfloat16* __restrict__ Sg,
    const int8_t* __restrict__ Wu, const __nv_bfloat16* __restrict__ Su,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + (size_t)row * K);
    const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + (size_t)row * K);
    const __nv_bfloat16* sg_row = Sg + (size_t)row * K32;
    const __nv_bfloat16* su_row = Su + (size_t)row * K32;

    float g_acc[TILE_M];
    float u_acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wg0 = wg16[blk * 2 + 0];
        const uint4 wg1 = wg16[blk * 2 + 1];
        const uint4 wu0 = wu16[blk * 2 + 0];
        const uint4 wu1 = wu16[blk * 2 + 1];
        const float gsc = bf16_to_f32(sg_row[blk]);
        const float usc = bf16_to_f32(su_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                const float asc = A_sc[(size_t)m * K32 + blk];
                int gs = 0, us = 0;
                gs = __dp4a(static_cast<int>(wg0.x), static_cast<int>(a0.x), gs);
                gs = __dp4a(static_cast<int>(wg0.y), static_cast<int>(a0.y), gs);
                gs = __dp4a(static_cast<int>(wg0.z), static_cast<int>(a0.z), gs);
                gs = __dp4a(static_cast<int>(wg0.w), static_cast<int>(a0.w), gs);
                gs = __dp4a(static_cast<int>(wg1.x), static_cast<int>(a1.x), gs);
                gs = __dp4a(static_cast<int>(wg1.y), static_cast<int>(a1.y), gs);
                gs = __dp4a(static_cast<int>(wg1.z), static_cast<int>(a1.z), gs);
                gs = __dp4a(static_cast<int>(wg1.w), static_cast<int>(a1.w), gs);
                g_acc[m] = fmaf(float(gs), gsc * asc, g_acc[m]);

                us = __dp4a(static_cast<int>(wu0.x), static_cast<int>(a0.x), us);
                us = __dp4a(static_cast<int>(wu0.y), static_cast<int>(a0.y), us);
                us = __dp4a(static_cast<int>(wu0.z), static_cast<int>(a0.z), us);
                us = __dp4a(static_cast<int>(wu0.w), static_cast<int>(a0.w), us);
                us = __dp4a(static_cast<int>(wu1.x), static_cast<int>(a1.x), us);
                us = __dp4a(static_cast<int>(wu1.y), static_cast<int>(a1.y), us);
                us = __dp4a(static_cast<int>(wu1.z), static_cast<int>(a1.z), us);
                us = __dp4a(static_cast<int>(wu1.w), static_cast<int>(a1.w), us);
                u_acc[m] = fmaf(float(us), usc * asc, u_acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float g = warp_sum(g_acc[m]);
            const float u = warp_sum(u_acc[m]);
            if (lane == 0) {
                C_out[(size_t)m * N + row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
            }
        }
    }
}

// 3c. Vectorized Wave32 BF16 GEMM (1 <= M <= 8, K % 8 == 0): lossless reference precision!
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W_bf16,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m0  = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) return;

    const int cnt = min(TILE_M, M - m0);
    const int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K8; blk += 32) {
        const uint4 wv = w8[blk];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)(m0 + m) * K)[blk];
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += bf16_to_f32(wb[i]) * bf16_to_f32(xb[i]);
                acc[m] += d;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)(m0 + m) * N + row] = f32_to_bf16(v);
        }
    }
}

// 3. Vectorized Wave32 Q4 GEMM (1 <= M <= 8, K % 32 == 0): hoists nibble unpack across all M rows!
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_q4(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int m0  = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) return;

    const int cnt = min(TILE_M, M - m0);
    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = W_sc + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const float sc = bf16_to_f32(sc_row[blk]);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[32];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = words[p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (w >> (j * 8)) & 0xFFu;
                wf[p * 8 + j * 2 + 0] = float(int(byte & 0x0Fu) - 8) * sc;
                wf[p * 8 + j * 2 + 1] = float(int(byte >> 4) - 8) * sc;
            }
        }
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)(m0 + m) * K) + blk * 4;
                float d = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint4 xv = x8[g];
                    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        d = fmaf(wf[g * 8 + i], bf16_to_f32(xb[i]), d);
                    }
                }
                acc[m] += d;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)(m0 + m) * N + row] = f32_to_bf16(v);
        }
    }
}

// 3c-dp4a. Hardware INT8 __dp4a Q4 GEMMs (W_q4 unpacked to 8x int32 -> __dp4a vs A_q8):
//          Eliminates float wf[32]/wf[64] VGPR scratch spill on RDNA3 and uses v_dot4_i32_i8 / dp4a!
static inline bool df2_q4_dp4a_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_DF2_Q4_DP4A");
        if (s && *s) return std::atoi(s) != 0;
        return true;
    }();
    return enabled;
}

__device__ __forceinline__ int q4_unpack4_i8(uint32_t u16) {
    const uint32_t p = (u16 & 0x000Fu)
                     | ((u16 & 0x00F0u) << 4)
                     | ((u16 & 0x0F00u) << 8)
                     | ((u16 & 0xF000u) << 12);
    const uint32_t neg = ((~p) & 0x08080808u) >> 3;
    return static_cast<int>((p & 0x07070707u) | (neg * 0xF8u));
}

template <int TILE_M, int ROWS_PER_CTA = 4>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32) k_q4df2_gemm_q4_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * ROWS_PER_CTA + warp;
    const int m0   = blockIdx.y * TILE_M;
    if (row >= N || m0 >= M) return;

    const int cnt = min(TILE_M, M - m0);
    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* wsc_row = W_sc + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const int w0 = q4_unpack4_i8(wv.x & 0xFFFFu);
        const int w1 = q4_unpack4_i8(wv.x >> 16);
        const int w2 = q4_unpack4_i8(wv.y & 0xFFFFu);
        const int w3 = q4_unpack4_i8(wv.y >> 16);
        const int w4 = q4_unpack4_i8(wv.z & 0xFFFFu);
        const int w5 = q4_unpack4_i8(wv.z >> 16);
        const int w6 = q4_unpack4_i8(wv.w & 0xFFFFu);
        const int w7 = q4_unpack4_i8(wv.w >> 16);
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)(m0 + m) * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(w0, static_cast<int>(a0.x), isum);
                isum = __dp4a(w1, static_cast<int>(a0.y), isum);
                isum = __dp4a(w2, static_cast<int>(a0.z), isum);
                isum = __dp4a(w3, static_cast<int>(a0.w), isum);
                isum = __dp4a(w4, static_cast<int>(a1.x), isum);
                isum = __dp4a(w5, static_cast<int>(a1.y), isum);
                isum = __dp4a(w6, static_cast<int>(a1.z), isum);
                isum = __dp4a(w7, static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)(m0 + m) * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)(m0 + m) * N + row] = f32_to_bf16(v);
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_qkv_q4_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq, __nv_bfloat16* __restrict__ Cq,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk, __nv_bfloat16* __restrict__ Ck,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv, __nv_bfloat16* __restrict__ Cv,
    int M, int Nq, int Nkv, int K)
{
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= Nq + 2 * Nkv) return;

    const uint8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int row, N;
    if (g_row < Nq) {
        W = Wq; S = Sq; C = Cq; row = g_row; N = Nq;
    } else if (g_row < Nq + Nkv) {
        W = Wk; S = Sk; C = Ck; row = g_row - Nq; N = Nkv;
    } else {
        W = Wv; S = Sv; C = Cv; row = g_row - Nq - Nkv; N = Nkv;
    }

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
    const __nv_bfloat16* wsc_row = S + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const int w0 = q4_unpack4_i8(wv.x & 0xFFFFu);
        const int w1 = q4_unpack4_i8(wv.x >> 16);
        const int w2 = q4_unpack4_i8(wv.y & 0xFFFFu);
        const int w3 = q4_unpack4_i8(wv.y >> 16);
        const int w4 = q4_unpack4_i8(wv.z & 0xFFFFu);
        const int w5 = q4_unpack4_i8(wv.z >> 16);
        const int w6 = q4_unpack4_i8(wv.w & 0xFFFFu);
        const int w7 = q4_unpack4_i8(wv.w >> 16);
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(w0, static_cast<int>(a0.x), isum);
                isum = __dp4a(w1, static_cast<int>(a0.y), isum);
                isum = __dp4a(w2, static_cast<int>(a0.z), isum);
                isum = __dp4a(w3, static_cast<int>(a0.w), isum);
                isum = __dp4a(w4, static_cast<int>(a1.x), isum);
                isum = __dp4a(w5, static_cast<int>(a1.y), isum);
                isum = __dp4a(w6, static_cast<int>(a1.z), isum);
                isum = __dp4a(w7, static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)m * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)m * N + row] = f32_to_bf16(v);
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_kv_q4_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk, __nv_bfloat16* __restrict__ Ck,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv, __nv_bfloat16* __restrict__ Cv,
    int M, int Nkv, int K)
{
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= 2 * Nkv) return;

    const bool is_v = (g_row >= Nkv);
    const int row = is_v ? (g_row - Nkv) : g_row;
    const uint8_t* W = is_v ? Wv : Wk;
    const __nv_bfloat16* S = is_v ? Sv : Sk;
    __nv_bfloat16* C = is_v ? Cv : Ck;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
    const __nv_bfloat16* wsc_row = S + (size_t)row * K32;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const int w0 = q4_unpack4_i8(wv.x & 0xFFFFu);
        const int w1 = q4_unpack4_i8(wv.x >> 16);
        const int w2 = q4_unpack4_i8(wv.y & 0xFFFFu);
        const int w3 = q4_unpack4_i8(wv.y >> 16);
        const int w4 = q4_unpack4_i8(wv.z & 0xFFFFu);
        const int w5 = q4_unpack4_i8(wv.z >> 16);
        const int w6 = q4_unpack4_i8(wv.w & 0xFFFFu);
        const int w7 = q4_unpack4_i8(wv.w >> 16);
        const float wsc = bf16_to_f32(wsc_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                int isum = 0;
                isum = __dp4a(w0, static_cast<int>(a0.x), isum);
                isum = __dp4a(w1, static_cast<int>(a0.y), isum);
                isum = __dp4a(w2, static_cast<int>(a0.z), isum);
                isum = __dp4a(w3, static_cast<int>(a0.w), isum);
                isum = __dp4a(w4, static_cast<int>(a1.x), isum);
                isum = __dp4a(w5, static_cast<int>(a1.y), isum);
                isum = __dp4a(w6, static_cast<int>(a1.z), isum);
                isum = __dp4a(w7, static_cast<int>(a1.w), isum);
                acc[m] = fmaf(float(isum), wsc * A_sc[(size_t)m * K32 + blk], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) C[(size_t)m * Nkv + row] = f32_to_bf16(v);
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_gate_up_silu_q4_dp4a(
    const int8_t* __restrict__ A_q8,
    const float* __restrict__ A_sc,
    const uint8_t* __restrict__ Wg, const __nv_bfloat16* __restrict__ Sg,
    const uint8_t* __restrict__ Wu, const __nv_bfloat16* __restrict__ Su,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* wg32 = reinterpret_cast<const uint4*>(Wg + (size_t)row * (K >> 1));
    const uint4* wu32 = reinterpret_cast<const uint4*>(Wu + (size_t)row * (K >> 1));
    const __nv_bfloat16* sg_row = Sg + (size_t)row * K32;
    const __nv_bfloat16* su_row = Su + (size_t)row * K32;

    float g_acc[TILE_M];
    float u_acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wgv = wg32[blk];
        const int wg0 = q4_unpack4_i8(wgv.x & 0xFFFFu);
        const int wg1 = q4_unpack4_i8(wgv.x >> 16);
        const int wg2 = q4_unpack4_i8(wgv.y & 0xFFFFu);
        const int wg3 = q4_unpack4_i8(wgv.y >> 16);
        const int wg4 = q4_unpack4_i8(wgv.z & 0xFFFFu);
        const int wg5 = q4_unpack4_i8(wgv.z >> 16);
        const int wg6 = q4_unpack4_i8(wgv.w & 0xFFFFu);
        const int wg7 = q4_unpack4_i8(wgv.w >> 16);

        const uint4 wuv = wu32[blk];
        const int wu0 = q4_unpack4_i8(wuv.x & 0xFFFFu);
        const int wu1 = q4_unpack4_i8(wuv.x >> 16);
        const int wu2 = q4_unpack4_i8(wuv.y & 0xFFFFu);
        const int wu3 = q4_unpack4_i8(wuv.y >> 16);
        const int wu4 = q4_unpack4_i8(wuv.z & 0xFFFFu);
        const int wu5 = q4_unpack4_i8(wuv.z >> 16);
        const int wu6 = q4_unpack4_i8(wuv.w & 0xFFFFu);
        const int wu7 = q4_unpack4_i8(wuv.w >> 16);

        const float gsc = bf16_to_f32(sg_row[blk]);
        const float usc = bf16_to_f32(su_row[blk]);
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4* a16 = reinterpret_cast<const uint4*>(A_q8 + (size_t)m * K) + blk * 2;
                const uint4 a0 = a16[0];
                const uint4 a1 = a16[1];
                const float asc = A_sc[(size_t)m * K32 + blk];
                int gs = 0, us = 0;
                gs = __dp4a(wg0, static_cast<int>(a0.x), gs);
                gs = __dp4a(wg1, static_cast<int>(a0.y), gs);
                gs = __dp4a(wg2, static_cast<int>(a0.z), gs);
                gs = __dp4a(wg3, static_cast<int>(a0.w), gs);
                gs = __dp4a(wg4, static_cast<int>(a1.x), gs);
                gs = __dp4a(wg5, static_cast<int>(a1.y), gs);
                gs = __dp4a(wg6, static_cast<int>(a1.z), gs);
                gs = __dp4a(wg7, static_cast<int>(a1.w), gs);
                g_acc[m] = fmaf(float(gs), gsc * asc, g_acc[m]);

                us = __dp4a(wu0, static_cast<int>(a0.x), us);
                us = __dp4a(wu1, static_cast<int>(a0.y), us);
                us = __dp4a(wu2, static_cast<int>(a0.z), us);
                us = __dp4a(wu3, static_cast<int>(a0.w), us);
                us = __dp4a(wu4, static_cast<int>(a1.x), us);
                us = __dp4a(wu5, static_cast<int>(a1.y), us);
                us = __dp4a(wu6, static_cast<int>(a1.z), us);
                us = __dp4a(wu7, static_cast<int>(a1.w), us);
                u_acc[m] = fmaf(float(us), usc * asc, u_acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            const float g = warp_sum(g_acc[m]);
            const float u = warp_sum(u_acc[m]);
            if (lane == 0) {
                C_out[(size_t)m * N + row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
            }
        }
    }
}

// 3c. Fused Q4 Gate+Up+SiLU GEMM (1 <= M <= 8, K % 32 == 0): reads A once, computes silu(gate)*up in registers
template <int TILE_M>
__global__ void __launch_bounds__(128) k_q4df2_gemm_gate_up_silu_q4(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ Wg_q4,
    const __nv_bfloat16* __restrict__ Wg_sc,
    const uint8_t* __restrict__ Wu_q4,
    const __nv_bfloat16* __restrict__ Wu_sc,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int cnt = min(TILE_M, M);
    const int K32 = K >> 5;
    const uint4* wg32 = reinterpret_cast<const uint4*>(Wg_q4 + (size_t)row * (K >> 1));
    const uint4* wu32 = reinterpret_cast<const uint4*>(Wu_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* scg_row = Wg_sc + (size_t)row * K32;
    const __nv_bfloat16* scu_row = Wu_sc + (size_t)row * K32;

    float acc_g[TILE_M], acc_u[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wgv = wg32[blk];
        const uint4 wuv = wu32[blk];
        const float scg = bf16_to_f32(scg_row[blk]);
        const float scu = bf16_to_f32(scu_row[blk]);
        const uint32_t wg_w[4] = {wgv.x, wgv.y, wgv.z, wgv.w};
        const uint32_t wu_w[4] = {wuv.x, wuv.y, wuv.z, wuv.w};
        float wgf[32], wuf[32];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t gw = wg_w[p];
            const uint32_t uw = wu_w[p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t gb = (gw >> (j * 8)) & 0xFFu;
                const uint32_t ub = (uw >> (j * 8)) & 0xFFu;
                wgf[p * 8 + j * 2 + 0] = float(int(gb & 0x0Fu) - 8) * scg;
                wgf[p * 8 + j * 2 + 1] = float(int(gb >> 4) - 8) * scg;
                wuf[p * 8 + j * 2 + 0] = float(int(ub & 0x0Fu) - 8) * scu;
                wuf[p * 8 + j * 2 + 1] = float(int(ub >> 4) - 8) * scu;
            }
        }
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < cnt) {
                const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K) + blk * 4;
                float dg = 0.0f, du = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint4 xv = x8[g];
                    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float xf = bf16_to_f32(xb[i]);
                        dg = fmaf(wgf[g * 8 + i], xf, dg);
                        du = fmaf(wuf[g * 8 + i], xf, du);
                    }
                }
                acc_g[m] += dg;
                acc_u[m] += du;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < cnt) {
            const float g = warp_sum(acc_g[m]);
            const float u = warp_sum(acc_u[m]);
            if (lane == 0) {
                const float sg = g / (1.0f + expf(-g));
                C[(size_t)m * N + row] = f32_to_bf16(sg * u);
            }
        }
    }
}

// 4. Weighted RMSNorm [M, H] BF16 -> [M, H] BF16
__global__ void __launch_bounds__(256) k_q4df2_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H,
    float eps)
{
    __shared__ float smem[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * H;
    __nv_bfloat16* yr = out + (size_t)t * H;

    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? smem[tid] : 0.0f;
        s = warp_sum(s);
        if (tid == 0) smem[0] = rsqrtf(s / float(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < H; i += 256) {
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]));
    }
}

// 5. DFlashGroupedConv (side 0 = input, side 1 = output, taps=2, group_size=16, block_size=8):
//    out[b, c] = (base[side,0,c] + delta[b,side,0,c>>4]) * x[b,c]
//              + (b >= 1 ? (base[side,1,c] + delta[b,side,1,c>>4]) * x[b-1,c] : 0)
__global__ void __launch_bounds__(256) k_q4df2_grouped_conv(
    const __nv_bfloat16* __restrict__ x,     // [8, H]
    const __nv_bfloat16* __restrict__ delta, // [8, 2, 2, 128] (= [8, 512])
    const __nv_bfloat16* __restrict__ base,  // [2, 2, H]
    __nv_bfloat16* __restrict__ out,         // [8, H]
    int side,
    int H)
{
    const int b = blockIdx.y; // 0..7
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const int g = c >> 4; // group_size = 16 -> 0..127
    const int num_groups = H >> 4;
    const __nv_bfloat16* d_b = delta + ((size_t)b * 2 + side) * (2 * num_groups);
    const __nv_bfloat16* b_s = base + (size_t)side * (2 * H);

    const float w0 = bf16_to_f32(b_s[0 * H + c]) + bf16_to_f32(d_b[0 * num_groups + g]);
    float acc = w0 * bf16_to_f32(x[(size_t)b * H + c]);
    if (b >= 1) {
        const float w1 = bf16_to_f32(b_s[1 * H + c]) + bf16_to_f32(d_b[1 * num_groups + g]);
        acc += w1 * bf16_to_f32(x[(size_t)(b - 1) * H + c]);
    }
    out[(size_t)b * H + c] = f32_to_bf16(acc);
}

// 5b. Fused output grouped-conv (side=1) + residual add + RMSNorm (+ optional slots 1..7 FP16 output):
//     Replaces grouped_conv(side=1) + add_inplace + rmsnorm (+ bf16_to_fp16) in 1 kernel!
//     Grid: (BLOCK_SIZE=8), Block: 256 threads (each thread handles 8 channels of H=2048).
__global__ void __launch_bounds__(256) k_q4df2_conv_finish_add_rmsnorm(
    const __nv_bfloat16* __restrict__ proj,     // [8, H]
    const __nv_bfloat16* __restrict__ delta,    // [8, 2, 2, 128]
    const __nv_bfloat16* __restrict__ base,     // [2, 2, H]
    __nv_bfloat16* __restrict__ residual,       // [8, H] in/out
    const __nv_bfloat16* __restrict__ norm_w,   // [H]
    __nv_bfloat16* __restrict__ norm_out,       // [8, H] (or [7, H] for slots 1..7 when out_fp16 != nullptr)
    half* __restrict__ out_fp16,                // nullable [7, H] for final norm slots 1..7
    int H,
    float eps)
{
    __shared__ float smem[8];
    const int b = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const int num_groups = H >> 4;
    const __nv_bfloat16* d_b = delta + ((size_t)b * 2 + 1) * (2 * num_groups);
    const __nv_bfloat16* b_s = base + (size_t)1 * (2 * H);

    float h_vals[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = k * 256 + tid;
        if (c < H) {
            const int g = c >> 4;
            const float w0 = bf16_to_f32(b_s[0 * H + c]) + bf16_to_f32(d_b[0 * num_groups + g]);
            float acc = w0 * bf16_to_f32(proj[(size_t)b * H + c]);
            if (b >= 1) {
                const float w1 = bf16_to_f32(b_s[1 * H + c]) + bf16_to_f32(d_b[1 * num_groups + g]);
                acc += w1 * bf16_to_f32(proj[(size_t)(b - 1) * H + c]);
            }
            const float h_new = bf16_to_f32(residual[(size_t)b * H + c]) + acc;
            residual[(size_t)b * H + c] = f32_to_bf16(h_new);
            h_vals[k] = h_new;
            sq += h_new * h_new;
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? smem[tid] : 0.0f;
        s = warp_sum(s);
        if (tid == 0) smem[0] = rsqrtf(s / float(H) + eps);
    }
    __syncthreads();
    if (out_fp16 != nullptr && b == 0) return;

    const float inv = smem[0];
    const int out_row = (out_fp16 != nullptr) ? (b - 1) : b;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = k * 256 + tid;
        if (c < H) {
            const float y = h_vals[k] * inv * bf16_to_f32(norm_w[c]);
            norm_out[(size_t)out_row * H + c] = f32_to_bf16(y);
            if (out_fp16 != nullptr) {
                out_fp16[(size_t)out_row * H + c] = __float2half(y);
            }
        }
    }
}

// 6. Per-head Q/K RMSNorm (dim=128) + NeoX RoPE (half-split [d, d+64])
__global__ void __launch_bounds__(64) k_q4df2_headnorm_rope(
    __nv_bfloat16* __restrict__ x,          // [M, num_heads, 128]
    const __nv_bfloat16* __restrict__ norm, // [128]
    int num_heads,
    int start_pos,
    const int32_t* __restrict__ d_pos,      // optional device scalar
    float rope_theta,
    float eps)
{
    __shared__ float s_x[128];
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int i = threadIdx.x; // 0..63 (handles pair (i, i+64))
    __nv_bfloat16* row = x + ((size_t)t * num_heads + h) * 128;

    const float v0 = bf16_to_f32(row[i]);
    const float v1 = bf16_to_f32(row[i + 64]);
    float sq = v0 * v0 + v1 * v1;
    // Reduce across 2 warps (64 threads)
    __shared__ float s_w[2];
    sq = warp_sum(sq);
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float n0 = v0 * inv * bf16_to_f32(norm[i]);
    const float n1 = v1 * inv * bf16_to_f32(norm[i + 64]);

    const int pos = (d_pos ? d_pos[0] : start_pos) + t;
    const float freq = powf(rope_theta, -float(2 * i) / 128.0f);
    const float ang = float(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    row[i]      = f32_to_bf16(n0 * c - n1 * s);
    row[i + 64] = f32_to_bf16(n1 * c + n0 * s);
}

// 7. Write context K/V [M, 2, 128] into SWA-2048 ring buffer
__global__ void __launch_bounds__(256) k_q4df2_kv_write_ring(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int M,
    int start_pos,
    int swa,
    const int32_t* __restrict__ d_meta = nullptr)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = 2 * 128;
    if (idx >= M * stride) return;
    const int t = idx / stride;
    const int rem = idx % stride;
    const int sp = d_meta ? d_meta[0] : start_pos;
    const int slot = (sp + t) % swa;
    k_ring[(size_t)slot * stride + rem] = k_in[idx];
    v_ring[(size_t)slot * stride + rem] = v_in[idx];
}

// 8. Block-8 non-causal SWA-2048 attention (16 Q heads, 2 KV heads, D=128):
//    Each block = 4 warps (128 threads) per (q_head, b in 0..7).
//    Attends to all active context slots [max(0, ctx_len - 2048) .. ctx_len - 1] PLUS all 8 block slots!
__global__ void __launch_bounds__(128) k_q4df2_block_attn(
    const __nv_bfloat16* __restrict__ q,      // [8, 16, 128]
    const __nv_bfloat16* __restrict__ k_ring, // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_ring, // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,  // [8, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,  // [8, 2, 128]
    __nv_bfloat16* __restrict__ out,          // [8, 16, 128]
    const int32_t* __restrict__ d_meta,       // [2] = {cur_pos, ctx_len}
    int swa)
{
    constexpr int NW = 4;
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_a[NW][128];

    const int qh   = blockIdx.x; // 0..15
    const int b    = blockIdx.y; // 0..7
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31 (4 dims/lane)
    const int kvh  = qh >> 3;          // 16 / 2 = 8 Q heads per KV head

    const uint2 qv = reinterpret_cast<const uint2*>(q + ((size_t)b * 16 + qh) * 128)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = bf16_to_f32(qp[0].x);
    const float q1 = bf16_to_f32(qp[0].y);
    const float q2 = bf16_to_f32(qp[1].x);
    const float q3 = bf16_to_f32(qp[1].y);

    const int ctx_len   = d_meta[1];
    const int ctx_start = d_meta[2];
    const int ctx_cnt   = (ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0;
    const int total_k   = ctx_cnt + 8;

    const uint2* kr_base = reinterpret_cast<const uint2*>(k_ring);
    const uint2* vr_base = reinterpret_cast<const uint2*>(v_ring);
    const uint2* kb_base = reinterpret_cast<const uint2*>(k_blk);
    const uint2* vb_base = reinterpret_cast<const uint2*>(v_blk);

    constexpr float INV_SQRT128 = 0.08838834764831844f;
    float m = -FLT_MAX, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = warp; idx < total_k; idx += NW) {
        uint2 kv, vv;
        if (idx < ctx_cnt) {
            const int slot = (ctx_start + idx) % swa;
            const size_t off = ((size_t)slot * 2 + kvh) * 32 + lane;
            kv = kr_base[off];
            vv = vr_base[off];
        } else {
            const int bj = idx - ctx_cnt;
            const size_t off = ((size_t)bj * 2 + kvh) * 32 + lane;
            kv = kb_base[off];
            vv = vb_base[off];
        }
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float dot = q0 * bf16_to_f32(kp[0].x) + q1 * bf16_to_f32(kp[0].y) +
                    q2 * bf16_to_f32(kp[1].x) + q3 * bf16_to_f32(kp[1].y);
        float sc = warp_sum(dot) * INV_SQRT128;
        const float m_new = fmaxf(m, sc);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float p = expf(sc - m_new);
        l  = l  * alpha + p;
        a0 = a0 * alpha + p * bf16_to_f32(vp[0].x);
        a1 = a1 * alpha + p * bf16_to_f32(vp[0].y);
        a2 = a2 * alpha + p * bf16_to_f32(vp[1].x);
        a3 = a3 * alpha + p * bf16_to_f32(vp[1].y);
        m  = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    s_a[warp][lane * 4 + 0] = a0;
    s_a[warp][lane * 4 + 1] = a1;
    s_a[warp][lane * 4 + 2] = a2;
    s_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float mf = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) mf = fmaxf(mf, s_m[w]);
        float lf = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - mf);
                lf += s_l[w] * sc;
                o0 += s_a[w][lane * 4 + 0] * sc;
                o1 += s_a[w][lane * 4 + 1] * sc;
                o2 += s_a[w][lane * 4 + 2] * sc;
                o3 += s_a[w][lane * 4 + 3] * sc;
            }
        }
        const float inv = (lf > 0.0f) ? (1.0f / lf) : 0.0f;
        uint2 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        op[0].x = f32_to_bf16(o0 * inv);
        op[0].y = f32_to_bf16(o1 * inv);
        op[1].x = f32_to_bf16(o2 * inv);
        op[1].y = f32_to_bf16(o3 * inv);
        reinterpret_cast<uint2*>(out + ((size_t)b * 16 + qh) * 128)[lane] = ov;
    }
}

// 9. Elementwise helpers (embed lookup, SiLU*up, residual add, BF16->FP16)
__global__ void __launch_bounds__(256) k_q4df2_embed_lookup(
    const int64_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int H)
{
    const int b = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const int64_t tid = ids[b];
    out[(size_t)b * H + d] = embed_table[(size_t)tid * H + d];
}

__global__ void __launch_bounds__(256) k_q4df2_silu_mul(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = bf16_to_f32(gate[i]);
    const float u = bf16_to_f32(up[i]);
    gate[i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

__global__ void __launch_bounds__(256) k_q4df2_add_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

__global__ void __launch_bounds__(256) k_q4df2_bf16_to_fp16(
    const __nv_bfloat16* __restrict__ src,
    half* __restrict__ dst,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half(bf16_to_f32(src[i]));
}

// 10. Two-stage Top-16 extraction from target lm_head logits [7, V] FP32
// Stage 1: Grid (64, 7), Block 256 -> each block finds top-16 in its slice of V
__global__ void __launch_bounds__(256) k_q4df2_topk16_stage1(
    const float* __restrict__ logits,
    int32_t* __restrict__ blk_ids,
    float* __restrict__ blk_vals,
    int V)
{
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];

    const int slot = blockIdx.y;
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int num_blk = gridDim.x;
    const int per_blk = (V + num_blk - 1) / num_blk;
    const int beg = blk * per_blk;
    const int end = min(V, beg + per_blk);

    const float* row = logits + (size_t)slot * V;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    // Vectorized float4 __ldg scan (4x memory throughput on V = 248,320)
    const int beg4 = (beg + 3) >> 2;
    const int end4 = end >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = beg4 + tid; i4 < end4; i4 += 256) {
        const float4 f = __ldg(row4 + i4);
        const int base = i4 << 2;
        if (f.x > best_v) { best_v = f.x; best_i = base + 0; }
        if (f.y > best_v) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v) { best_v = f.w; best_i = base + 3; }
    }
    if (tid == 0) {
        for (int i = beg; i < (beg4 << 2) && i < end; ++i) {
            const float v = __ldg(row + i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
        for (int i = end4 << 2; i < end; ++i) {
            const float v = __ldg(row + i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    // Parallel 8-warp top-4 extraction (32 total) -> warp-0 top-16 merge (eliminates 4096-compare serial loop!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float   s_wv[32];
    __shared__ int32_t s_wi[32];
    float wv = best_v;
    int32_t wi = best_i;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float mv = wv;
        int32_t mi = wi;
        int ml = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            int ol = __shfl_xor_sync(0xFFFFFFFFu, ml, off);
            if (ov > mv || (ov == mv && ol < ml)) { mv = ov; mi = oi; ml = ol; }
        }
        if (lane == 0) {
            s_wv[warp * 4 + k] = mv;
            s_wi[warp * 4 + k] = mi;
        }
        if (lane == ml) wv = -FLT_MAX;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = s_wv[lane];
        int32_t ti = s_wi[lane];
        int32_t* oi = blk_ids  + ((size_t)slot * num_blk + blk) * 16;
        float*   ov = blk_vals + ((size_t)slot * num_blk + blk) * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float mv = tv;
            int32_t mi = ti;
            int ml = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov2 = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                int ol2 = __shfl_xor_sync(0xFFFFFFFFu, ml, off);
                if (ov2 > mv || (ov2 == mv && ol2 < ml)) { mv = ov2; mi = oi2; ml = ol2; }
            }
            if (lane == 0) {
                oi[k] = mi;
                ov[k] = mv;
            }
            if (lane == ml) tv = -FLT_MAX;
        }
    }
}

// Stage 2: Grid (draft_k), Block 32 -> warp-parallel merge of 64 * 16 = 1024 candidates into final top-16
__global__ void __launch_bounds__(32) k_q4df2_topk16_stage2(
    const int32_t* __restrict__ blk_ids,
    const float* __restrict__ blk_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int num_blk)
{
    const int slot  = blockIdx.x;
    const int lane  = threadIdx.x; // 0..31
    const int total = num_blk * 16;
    const int32_t* bi = blk_ids  + (size_t)slot * total;
    const float*   bv = blk_vals + (size_t)slot * total;
    int32_t* oi = out_ids  + (size_t)slot * 16;
    float*   ov = out_vals + (size_t)slot * 16;

    // Each lane keeps its own sorted top-16 across its strided 32 candidates (total/32 = 32 iters/lane)
    float   lv[16];
    int32_t li[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { lv[k] = -FLT_MAX; li[k] = 0; }
    for (int j = lane; j < total; j += 32) {
        const float v = bv[j];
        if (v <= lv[15]) continue;
        const int32_t id = bi[j];
        int pos = 15;
        while (pos > 0 && v > lv[pos - 1]) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            --pos;
        }
        lv[pos] = v;
        li[pos] = id;
    }

    // Pop 16 global maxima across the 32 lanes via warp shuffle
    int head = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        float   mv = (head < 16) ? lv[head] : -FLT_MAX;
        int32_t mi = (head < 16) ? li[head] : 0;
        int     ml = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov2 = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            const int     ol2 = __shfl_xor_sync(0xFFFFFFFFu, ml, off);
            if (ov2 > mv || (ov2 == mv && ol2 < ml)) { mv = ov2; mi = oi2; ml = ol2; }
        }
        if (lane == 0) {
            oi[k] = mi;
            ov[k] = mv;
        }
        if (lane == ml) ++head;
    }

}

// Cached runtime opt-out for the fused Q8 K/V projection (default on).
bool df2_fused_kv_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_DF2_FUSED_KV");
        return s == nullptr || s[0] != '0';
    }();
    return enabled;
}

} // namespace

Qwen4DFlash2::~Qwen4DFlash2() {
    release();
}

void Qwen4DFlash2::release() {
    if (graph_blk8_exec_) {
        (void)cudaGraphExecDestroy(graph_blk8_exec_);
        graph_blk8_exec_ = nullptr;
    }
    for (int m = 0; m < 9; ++m) {
        if (graph_ingest_exec_[m]) {
            (void)cudaGraphExecDestroy(graph_ingest_exec_[m]);
            graph_ingest_exec_[m] = nullptr;
        }
    }
    graph_embed_ = nullptr;
    graph_out_fp16_ = nullptr;
    if (h_stage_) {
        (void)cudaFreeHost(h_stage_);
        h_stage_ = nullptr;
    }
    st_.close();
    h_pred_codebook_ = nullptr;
    h_succ_codebook_ = nullptr;
    codebook_vocab_ = 0;
    loaded_ = false;
    ctx_len_ = 0;
}

void Qwen4DFlash2::reset() {
    ctx_len_ = 0;
    ctx_valid_start_ = 0;
}

void Qwen4DFlash2::init(const std::string& path, StaticGpuArena& arena, int max_tap_chunk, cudaStream_t stream) {
    release();
    max_tap_chunk_ = std::max(8, max_tap_chunk);

    std::string dir = path;
    if (std::filesystem::is_regular_file(path)) {
        dir = std::filesystem::path(path).parent_path().string();
    }

    // Parse optional config.json
    const std::string cfg_path = dir + "/config.json";
    if (std::filesystem::exists(cfg_path)) {
        std::ifstream f(cfg_path);
        if (f.is_open()) {
            nlohmann::json j;
            f >> j;
            rms_eps_ = j.value("rms_norm_eps", 1e-6f);
            rope_theta_ = j.value("rope_theta", 10000000.0f);
            if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
                const auto& dc = j["dflash_config"];
                mask_token_id_ = dc.value("mask_token_id", MASK_TOKEN_ID);
                if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() &&
                    dc["target_layer_ids"].size() == NUM_TAPS) {
                    for (int i = 0; i < NUM_TAPS; ++i) {
                        tap_layers_[i] = dc["target_layer_ids"][i].get<int>();
                    }
                }
            }
        }
    }

    st_.open_directory(dir);
    const size_t arena_before = arena.used();

    auto resolve_name = [&](const std::string& base) -> std::string {
        if (st_.has_tensor(base)) return base;
        if (st_.has_tensor("model." + base)) return "model." + base;
        throw std::runtime_error("Qwen4DFlash2: missing tensor " + base);
    };

    auto load_bf16 = [&](const std::string& base) -> __nv_bfloat16* {
        const std::string name = resolve_name(base);
        const auto& ti = st_.get_info(name);
        size_t ne = 1;
        for (int64_t d : ti.shape) ne *= size_t(d);
        auto* d_ptr = arena.alloc_typed<__nv_bfloat16>(ne, name.c_str());
        st_.copy_to_gpu(name, d_ptr, ne * 2, stream);
        return d_ptr;
    };

    prec_ = WeightPrec::Q8;
#if defined(__HIP_PLATFORM_AMD__)
    {
        int dev_id = 0;
        cudaDeviceProp p_df{};
        if (cudaGetDevice(&dev_id) == cudaSuccess &&
            cudaGetDeviceProperties(&p_df, dev_id) == cudaSuccess &&
            p_df.integrated != 0 && p_df.multiProcessorCount <= 16) {
            prec_ = WeightPrec::Q4;
        }
    }
#endif
    if (const char* ps = std::getenv("HF_DFLASH2_PREC")) {
        std::string s(ps);
        if (s == "q4" || s == "Q4") prec_ = WeightPrec::Q4;
        else if (s == "q8" || s == "Q8") prec_ = WeightPrec::Q8;
        else if (s == "bf16" || s == "BF16") prec_ = WeightPrec::BF16;
    }

    auto load_mat = [&](const std::string& base, int N, int K) -> WeightMat {
        const std::string name = resolve_name(base);
        const uint16_t* src = static_cast<const uint16_t*>(st_.raw_ptr(name));
        if (prec_ == WeightPrec::BF16) {
            WeightMat m;
            auto* d_w = arena.alloc_typed<__nv_bfloat16>(size_t(N) * size_t(K), (name + ".bf16").c_str());
            st_.copy_to_gpu(name, d_w, size_t(N) * size_t(K) * 2, stream);
            m.w = d_w;
            m.scale = nullptr;
            return m;
        }
        const size_t n_blk = size_t(K) / 32;
        if (prec_ == WeightPrec::Q8) {
            std::vector<int8_t>   h_w(size_t(N) * size_t(K));
            std::vector<uint16_t> h_s(size_t(N) * n_blk);
#pragma omp parallel for schedule(static)
            for (int r = 0; r < N; ++r) {
                const uint16_t* row = src + size_t(r) * K;
                int8_t*   dst_w = h_w.data() + size_t(r) * K;
                uint16_t* dst_s = h_s.data() + size_t(r) * n_blk;
                for (size_t b = 0; b < n_blk; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        vals[i] = host_bf16_bits_to_f32(row[b * 32 + i]);
                        float av = std::fabs(vals[i]);
                        if (av > amax) amax = av;
                    }
                    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    dst_s[b] = host_f32_to_bf16_bits(sc);
                    int8_t* out = dst_w + b * 32;
                    for (int i = 0; i < 32; ++i) {
                        out[i] = int8_t(std::max(-127, std::min(127, int(std::lrintf(vals[i] * inv)))));
                    }
                }
            }
            WeightMat m;
            auto* d_w = arena.alloc_typed<int8_t>(h_w.size(), (name + ".q8").c_str());
            m.scale = arena.alloc_typed<__nv_bfloat16>(h_s.size(), (name + ".q8s").c_str());
            HF_CUDA_CHECK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(m.scale, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            m.w = d_w;
            return m;
        }
        std::vector<uint8_t>  h_w(size_t(N) * (size_t(K) / 2));
        std::vector<uint16_t> h_s(size_t(N) * n_blk);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < N; ++r) {
            const uint16_t* row = src + size_t(r) * K;
            uint8_t*  dst_w = h_w.data() + size_t(r) * (K / 2);
            uint16_t* dst_s = h_s.data() + size_t(r) * n_blk;
            for (size_t b = 0; b < n_blk; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    vals[i] = host_bf16_bits_to_f32(row[b * 32 + i]);
                    float av = std::fabs(vals[i]);
                    if (av > amax) amax = av;
                }
                const float sc  = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                dst_s[b] = host_f32_to_bf16_bits(sc);
                uint8_t* out = dst_w + b * 16;
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::max(-7, std::min(7, int(std::lrintf(vals[2 * i + 0] * inv)))) + 8;
                    int q1 = std::max(-7, std::min(7, int(std::lrintf(vals[2 * i + 1] * inv)))) + 8;
                    out[i] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        WeightMat m;
        auto* d_w = arena.alloc_typed<uint8_t>(h_w.size(), (name + ".q4").c_str());
        m.scale = arena.alloc_typed<__nv_bfloat16>(h_s.size(), (name + ".q4s").c_str());
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(m.scale, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        m.w = d_w;
        return m;
    };

    fc_              = load_mat("fc.weight", H, NUM_TAPS * H);
    hidden_norm_     = load_bf16("hidden_norm.weight");
    final_norm_      = load_bf16("norm.weight");
    sel_hidden_proj_ = load_mat("candidate_selector.hidden_projection.weight", SEL_RANK, H);

    // Zero-VRAM mmap pointers for candidate_selector codebooks (read only 119 rows/step on host!)
    {
        const std::string pk = resolve_name("candidate_selector.predecessor_codebook");
        const std::string sk = resolve_name("candidate_selector.successor_codebook");
        h_pred_codebook_ = static_cast<const uint16_t*>(st_.raw_ptr(pk));
        h_succ_codebook_ = static_cast<const uint16_t*>(st_.raw_ptr(sk));
        codebook_vocab_  = int(st_.get_info(pk).shape[0]);
    }

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.input_ln       = load_bf16(p + "input_layernorm.weight");
        lw.post_attn_ln   = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm         = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm         = load_bf16(p + "self_attn.k_norm.weight");
        lw.q_proj         = load_mat(p + "self_attn.q_proj.weight", H, H);
        lw.k_proj         = load_mat(p + "self_attn.k_proj.weight", H_KV * HEAD_DIM, H);
        lw.v_proj         = load_mat(p + "self_attn.v_proj.weight", H_KV * HEAD_DIM, H);
        lw.o_proj         = load_mat(p + "self_attn.o_proj.weight", H, H);
        lw.gate_proj      = load_mat(p + "mlp.gate_proj.weight", INTER, H);
        lw.up_proj        = load_mat(p + "mlp.up_proj.weight", INTER, H);
        lw.down_proj      = load_mat(p + "mlp.down_proj.weight", H, INTER);
        lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
        lw.attn_conv_proj = load_mat(p + "attention_conv.kernel_projection.weight", CONV_PROJ_OUT, H);
        lw.mlp_conv_base  = load_bf16(p + "mlp_conv.base_kernel");
        lw.mlp_conv_proj  = load_mat(p + "mlp_conv.kernel_projection.weight", CONV_PROJ_OUT, H);
        lw.k_ring         = arena.alloc_typed<__nv_bfloat16>(size_t(SWA) * H_KV * HEAD_DIM, "df2_k_ring");
        lw.v_ring         = arena.alloc_typed<__nv_bfloat16>(size_t(SWA) * H_KV * HEAD_DIM, "df2_v_ring");
    }

    // Scratch buffers
    d_taps_        = arena.alloc_typed<__nv_bfloat16>(size_t(max_tap_chunk_) * NUM_TAPS * H, "df2_taps");
    d_ctx_h_       = arena.alloc_typed<__nv_bfloat16>(size_t(max_tap_chunk_) * H, "df2_ctx_h");
    d_ctx_k_       = arena.alloc_typed<__nv_bfloat16>(size_t(max_tap_chunk_) * H_KV * HEAD_DIM, "df2_ctx_k");
    d_ctx_v_       = arena.alloc_typed<__nv_bfloat16>(size_t(max_tap_chunk_) * H_KV * HEAD_DIM, "df2_ctx_v");

    d_block_ids_   = arena.alloc_typed<int64_t>(BLOCK_SIZE, "df2_blk_ids");
    d_block_meta_  = arena.alloc_typed<int32_t>(4, "df2_blk_meta"); // [0..2]=block8 meta, [3]=ingest_pos
    d_h_           = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_h");
    d_norm_        = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_norm");
    d_conv_coeff_  = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * CONV_PROJ_OUT, "df2_cc");
    d_conv_out_    = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_co");
    d_q_           = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_q");
    d_k_blk_       = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H_KV * HEAD_DIM, "df2_kb");
    d_v_blk_       = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H_KV * HEAD_DIM, "df2_vb");
    d_attn_out_    = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_ao");
    d_proj_        = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * H, "df2_proj");
    d_gate_        = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * INTER, "df2_gate");
    d_up_          = arena.alloc_typed<__nv_bfloat16>(BLOCK_SIZE * INTER, "df2_up");
    d_sel_h_       = arena.alloc_typed<__nv_bfloat16>(MAX_DRAFT * SEL_RANK, "df2_selh");
    const size_t max_q8_k = std::max(size_t(INTER), size_t(NUM_TAPS) * H);
    d_act_q8_      = arena.alloc_typed<int8_t>(BLOCK_SIZE * max_q8_k, "df2_act_q8");
    d_act_sc_      = arena.alloc_typed<float>(BLOCK_SIZE * (max_q8_k / 32), "df2_act_sc");

    d_topk_blk_id_ = arena.alloc_typed<int32_t>(MAX_DRAFT * 64 * SEL_TOP_K, "df2_tk1_i");
    d_topk_blk_v_  = arena.alloc_typed<float>(MAX_DRAFT * 64 * SEL_TOP_K, "df2_tk1_v");
    d_cand_ids_    = arena.alloc_typed<int32_t>(MAX_DRAFT * SEL_TOP_K, "df2_cid");
    d_cand_vals_   = arena.alloc_typed<float>(MAX_DRAFT * SEL_TOP_K, "df2_cval");
    d_branch_b_probs_ = arena.alloc_typed<float>(MAX_DRAFT * SEL_TOP_K, "df2_bbp");

    HF_CUDA_CHECK(cudaMallocHost(&h_stage_, sizeof(PinnedStage)));
    std::memset(h_stage_, 0, sizeof(PinnedStage));

    vram_bytes_ = arena.used() - arena_before;
    loaded_ = true;
    ctx_len_ = 0;
    ctx_valid_start_ = 0;

    const char* prec_name = (prec_ == WeightPrec::BF16) ? "BF16" : (prec_ == WeightPrec::Q8 ? "Q8" : "Q4");
    std::printf("[Qwen4DFlash2] Loaded 5-layer Block-8 drafter (%s) from %s (%.1f MiB VRAM, taps=[%d,%d,%d,%d,%d], mask=%d)\n",
                prec_name, dir.c_str(), double(vram_bytes_) / (1024.0 * 1024.0),
                tap_layers_[0], tap_layers_[1], tap_layers_[2], tap_layers_[3], tap_layers_[4],
                mask_token_id_);
}

void Qwen4DFlash2::capture_tap(
    int tap_slot,
    const float* d_streams,
    const float* pend_y,
    const float* pend_post,
    int M,
    cudaStream_t stream)
{
    if (!loaded_ || tap_slot < 0 || tap_slot >= NUM_TAPS || M <= 0) return;
    if (M > max_tap_chunk_) M = max_tap_chunk_;
    dim3 grid((H + 255) / 256, M);
    k_q4df2_capture_tap<<<grid, 256, 0, stream>>>(
        d_streams, pend_y, pend_post, d_taps_, tap_slot, NUM_TAPS, H);
}

void Qwen4DFlash2::copy_tap_slot(int src_slot, int dst_slot, cudaStream_t stream) {
    if (!loaded_ || src_slot == dst_slot || src_slot < 0 || dst_slot < 0 ||
        src_slot >= max_tap_chunk_ || dst_slot >= max_tap_chunk_) {
        return;
    }
    const size_t stride = size_t(NUM_TAPS) * H;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_taps_ + size_t(dst_slot) * stride,
        d_taps_ + size_t(src_slot) * stride,
        stride * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream));
}

void Qwen4DFlash2::ingest_taps(
    int start_pos,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas,
    void* d_work_scratch,
    int tap_offset)
{
    if (!loaded_ || M <= 0) return;
    if (tap_offset < 0) tap_offset = 0;
    if (tap_offset + M > max_tap_chunk_) M = max_tap_chunk_ - tap_offset;
    if (M <= 0) return;

    const int kv_dim = H_KV * HEAD_DIM;
    const bool q4_dp4a = (prec_ == WeightPrec::Q4) && df2_q4_dp4a_enabled();
    const bool use_fused_kv = df2_fused_kv_enabled() && (prec_ == WeightPrec::Q8 || q4_dp4a) &&
                              M <= 8 && (H & 31) == 0;

    auto gemm_mat = [&](const __nv_bfloat16* A, const WeightMat& mat, __nv_bfloat16* C, int m, int n, int k) {
        if (m > 8 && cublas != nullptr && (prec_ == WeightPrec::BF16 || d_work_scratch != nullptr)) {
            const __nv_bfloat16* w_bf16 = nullptr;
            if (prec_ == WeightPrec::BF16) {
                w_bf16 = static_cast<const __nv_bfloat16*>(mat.w);
            } else if (prec_ == WeightPrec::Q8) {
                auto* dst = static_cast<__nv_bfloat16*>(d_work_scratch);
                const size_t total = size_t(n) * size_t(k);
                k_q4df2_dequant_q8_to_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(
                    static_cast<const int8_t*>(mat.w), mat.scale, dst, n, k);
                w_bf16 = dst;
            } else {
                auto* dst = static_cast<__nv_bfloat16*>(d_work_scratch);
                const size_t total_bytes = size_t(n) * size_t(k >> 1);
                k_q4df2_dequant_q4_to_bf16<<<int((total_bytes + 255) / 256), 256, 0, stream>>>(
                    static_cast<const uint8_t*>(mat.w), mat.scale, dst, n, k);
                w_bf16 = dst;
            }
            const float alpha = 1.0f, beta = 0.0f;
            if (cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    n, m, k, &alpha,
                    w_bf16, CUDA_R_16BF, k,
                    A, CUDA_R_16BF, k,
                    &beta,
                    C, CUDA_R_16BF, n,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("Qwen4DFlash2::ingest_taps cublasGemmEx failed");
            }
        } else {
            dim3 g((n + 3) / 4, (m + 7) / 8);
            if (prec_ == WeightPrec::BF16) {
                k_q4df2_gemm_bf16<8><<<g, 128, 0, stream>>>(A, static_cast<const __nv_bfloat16*>(mat.w), C, m, n, k);
            } else if (prec_ == WeightPrec::Q8) {
                if (m <= 8 && (k & 31) == 0) {
                    const int total_warps = m * (k >> 5);
                    k_q4df2_quant_act_q8<<<(total_warps + 7) / 8, 256, 0, stream>>>(A, d_act_q8_, d_act_sc_, m, k);
                    if (n <= 512) {
                        k_q4df2_gemm_q8_dp4a<8, 2><<<dim3((n + 1) / 2, 1), 64, 0, stream>>>(
                            d_act_q8_, d_act_sc_, static_cast<const int8_t*>(mat.w), mat.scale, C, m, n, k);
                    } else {
                        k_q4df2_gemm_q8_dp4a<8, 4><<<g, 128, 0, stream>>>(
                            d_act_q8_, d_act_sc_, static_cast<const int8_t*>(mat.w), mat.scale, C, m, n, k);
                    }
                } else {
                    k_q4df2_gemm_q8<8><<<g, 128, 0, stream>>>(A, static_cast<const int8_t*>(mat.w), mat.scale, C, m, n, k);
                }
            } else if (q4_dp4a && m <= 8 && (k & 31) == 0) {
                const int total_warps = m * (k >> 5);
                k_q4df2_quant_act_q8<<<(total_warps + 7) / 8, 256, 0, stream>>>(A, d_act_q8_, d_act_sc_, m, k);
                if (n <= 512) {
                    k_q4df2_gemm_q4_dp4a<8, 2><<<dim3((n + 1) / 2, 1), 64, 0, stream>>>(
                        d_act_q8_, d_act_sc_, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
                } else {
                    k_q4df2_gemm_q4_dp4a<8, 4><<<g, 128, 0, stream>>>(
                        d_act_q8_, d_act_sc_, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
                }
            } else {
                k_q4df2_gemm_q4<8><<<g, 128, 0, stream>>>(A, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
            }
        }
    };

    auto quant_ctx_q8 = [&](int m) {
        const int total_warps = m * (H >> 5);
        k_q4df2_quant_act_q8<<<(total_warps + 7) / 8, 256, 0, stream>>>(d_ctx_h_, d_act_q8_, d_act_sc_, m, H);
    };
    auto gemm_kv_fused_q8 = [&](const LayerWeights& lw, int m) {
        if (q4_dp4a) {
            k_q4df2_gemm_kv_q4_dp4a<8><<<(2 * kv_dim + 3) / 4, 128, 0, stream>>>(
                d_act_q8_, d_act_sc_,
                static_cast<const uint8_t*>(lw.k_proj.w), lw.k_proj.scale, d_ctx_k_,
                static_cast<const uint8_t*>(lw.v_proj.w), lw.v_proj.scale, d_ctx_v_,
                m, kv_dim, H);
        } else {
            k_q4df2_gemm_kv_q8_dp4a<8><<<(2 * kv_dim + 3) / 4, 128, 0, stream>>>(
                d_act_q8_, d_act_sc_,
                static_cast<const int8_t*>(lw.k_proj.w), lw.k_proj.scale, d_ctx_k_,
                static_cast<const int8_t*>(lw.v_proj.w), lw.v_proj.scale, d_ctx_v_,
                m, kv_dim, H);
        }
    };

    // Fast HIP/CUDA graph path for decode commit ingest (M in 1..8, tap_offset == 0): 1 launch!
    if (tap_offset == 0 && M >= 1 && M <= 8) {
        h_stage_->ingest_pos = start_pos;
        int32_t* d_ingest_pos = d_block_meta_ + 3;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ingest_pos, &h_stage_->ingest_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (graph_ingest_exec_[M] == nullptr) {
            dim3 g_rope(H_KV, M);
            const int wr_blocks = (M * kv_dim + 255) / 256;
            cudaGraph_t g = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            gemm_mat(d_taps_, fc_, d_ctx_h_, M, H, NUM_TAPS * H);
            k_q4df2_rmsnorm<<<M, 256, 0, stream>>>(d_ctx_h_, hidden_norm_, d_ctx_h_, H, rms_eps_);
            if (use_fused_kv) quant_ctx_q8(M);
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers_[l];
                if (use_fused_kv) {
                    gemm_kv_fused_q8(lw, M);
                } else {
                    gemm_mat(d_ctx_h_, lw.k_proj, d_ctx_k_, M, kv_dim, H);
                    gemm_mat(d_ctx_h_, lw.v_proj, d_ctx_v_, M, kv_dim, H);
                }
                k_q4df2_headnorm_rope<<<g_rope, 64, 0, stream>>>(d_ctx_k_, lw.k_norm, H_KV, 0, d_ingest_pos, rope_theta_, rms_eps_);
                k_q4df2_kv_write_ring<<<wr_blocks, 256, 0, stream>>>(d_ctx_k_, d_ctx_v_, lw.k_ring, lw.v_ring, M, 0, SWA, d_ingest_pos);
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            HF_CUDA_CHECK(cudaGraphInstantiate(&graph_ingest_exec_[M], g, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(g));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(graph_ingest_exec_[M], stream));
        ctx_len_ = start_pos + M;
        return;
    }

    // Project [M, 5*H] -> [M, H] via fc_ + hidden_norm_
    const __nv_bfloat16* taps_ptr = d_taps_ + size_t(tap_offset) * NUM_TAPS * H;
    gemm_mat(taps_ptr, fc_, d_ctx_h_, M, H, NUM_TAPS * H);
    k_q4df2_rmsnorm<<<M, 256, 0, stream>>>(d_ctx_h_, hidden_norm_, d_ctx_h_, H, rms_eps_);

    // Project K/V into each draft layer's SWA-2048 ring buffer
    dim3 g_rope(H_KV, M);
    const int wr_blocks = (M * kv_dim + 255) / 256;
    if (use_fused_kv) quant_ctx_q8(M);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers_[l];
        if (use_fused_kv) {
            gemm_kv_fused_q8(lw, M);
        } else {
            gemm_mat(d_ctx_h_, lw.k_proj, d_ctx_k_, M, kv_dim, H);
            gemm_mat(d_ctx_h_, lw.v_proj, d_ctx_v_, M, kv_dim, H);
        }
        k_q4df2_headnorm_rope<<<g_rope, 64, 0, stream>>>(d_ctx_k_, lw.k_norm, H_KV, start_pos, nullptr, rope_theta_, rms_eps_);
        k_q4df2_kv_write_ring<<<wr_blocks, 256, 0, stream>>>(d_ctx_k_, d_ctx_v_, lw.k_ring, lw.v_ring, M, start_pos, SWA);
    }
    ctx_len_ = start_pos + M;
}

// Test-only entry point (nefon/tests/test_df2_fused_kv.cu): runs the Q8 K/V
// projection dispatch used by Qwen4DFlash2::ingest_taps for M in 1..8.
// fused=true uses k_q4df2_gemm_kv_q8_dp4a with one shared activation quant;
// fused=false reproduces the baseline separate quant + gemm path for K and V.
void test_launch_df2_kv_q8(
    const __nv_bfloat16* A,
    int8_t* A_q8,
    float* A_sc,
    const int8_t* Wk_q8,
    const __nv_bfloat16* Sk,
    __nv_bfloat16* Ck,
    const int8_t* Wv_q8,
    const __nv_bfloat16* Sv,
    __nv_bfloat16* Cv,
    int M,
    int Nkv,
    int K,
    bool fused,
    cudaStream_t stream)
{
    const int total_warps = M * (K >> 5);
    const int qgrid = (total_warps + 7) / 8;
    if (fused) {
        k_q4df2_quant_act_q8<<<qgrid, 256, 0, stream>>>(A, A_q8, A_sc, M, K);
        k_q4df2_gemm_kv_q8_dp4a<8><<<(2 * Nkv + 3) / 4, 128, 0, stream>>>(
            A_q8, A_sc, Wk_q8, Sk, Ck, Wv_q8, Sv, Cv, M, Nkv, K);
        return;
    }
    for (int which = 0; which < 2; ++which) {
        k_q4df2_quant_act_q8<<<qgrid, 256, 0, stream>>>(A, A_q8, A_sc, M, K);
        const int8_t* W = which == 0 ? Wk_q8 : Wv_q8;
        const __nv_bfloat16* S = which == 0 ? Sk : Sv;
        __nv_bfloat16* C = which == 0 ? Ck : Cv;
        if (Nkv <= 512) {
            k_q4df2_gemm_q8_dp4a<8, 2><<<dim3((Nkv + 1) / 2, 1), 64, 0, stream>>>(
                A_q8, A_sc, W, S, C, M, Nkv, K);
        } else {
            k_q4df2_gemm_q8_dp4a<8, 4><<<dim3((Nkv + 3) / 4, 1), 128, 0, stream>>>(
                A_q8, A_sc, W, S, C, M, Nkv, K);
        }
    }
}

void Qwen4DFlash2::forward_block8_hidden(
    int64_t pending_token,
    int cur_pos,
    const __nv_bfloat16* d_embed_mapped,
    half* d_out_fp16,
    cudaStream_t stream)
{
    h_stage_->block_ids[0] = pending_token;
    for (int b = 1; b < BLOCK_SIZE; ++b) h_stage_->block_ids[b] = mask_token_id_;
    const int ctx_start = std::max(ctx_valid_start_, std::max(0, ctx_len_ - SWA));
    h_stage_->block_meta[0] = cur_pos;
    h_stage_->block_meta[1] = ctx_len_;
    h_stage_->block_meta[2] = ctx_start;

    HF_CUDA_CHECK(cudaMemcpyAsync(d_block_ids_, h_stage_->block_ids, sizeof(h_stage_->block_ids), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_block_meta_, h_stage_->block_meta, sizeof(h_stage_->block_meta), cudaMemcpyHostToDevice, stream));

    if (graph_blk8_exec_ && graph_embed_ == d_embed_mapped && graph_out_fp16_ == d_out_fp16) {
        HF_CUDA_CHECK(cudaGraphLaunch(graph_blk8_exec_, stream));
        return;
    }

    auto emit_kernels = [&]() {
        auto quant_act = [&](const __nv_bfloat16* A, int m, int k) {
            const int total_warps = m * (k >> 5);
            k_q4df2_quant_act_q8<<<(total_warps + 7) / 8, 256, 0, stream>>>(A, d_act_q8_, d_act_sc_, m, k);
        };
        auto launch_gemm_q8_prequant = [&](const WeightMat& mat, __nv_bfloat16* C, int m, int n, int k) {
            if (n <= 512) {
                k_q4df2_gemm_q8_dp4a<8, 2><<<dim3((n + 1) / 2, 1), 64, 0, stream>>>(
                    d_act_q8_, d_act_sc_, static_cast<const int8_t*>(mat.w), mat.scale, C, m, n, k);
            } else {
                k_q4df2_gemm_q8_dp4a<8, 4><<<dim3((n + 3) / 4, 1), 128, 0, stream>>>(
                    d_act_q8_, d_act_sc_, static_cast<const int8_t*>(mat.w), mat.scale, C, m, n, k);
            }
        };
        const bool q4_dp4a = (prec_ == WeightPrec::Q4) && df2_q4_dp4a_enabled();
        auto launch_gemm = [&](const __nv_bfloat16* A, const WeightMat& mat, __nv_bfloat16* C, int m, int n, int k) {
            dim3 g((n + 3) / 4, 1);
            if (prec_ == WeightPrec::BF16) {
                k_q4df2_gemm_bf16<8><<<g, 128, 0, stream>>>(A, static_cast<const __nv_bfloat16*>(mat.w), C, m, n, k);
            } else if (prec_ == WeightPrec::Q8) {
                quant_act(A, m, k);
                launch_gemm_q8_prequant(mat, C, m, n, k);
            } else if (q4_dp4a && (k & 31) == 0) {
                quant_act(A, m, k);
                if (n <= 512) {
                    k_q4df2_gemm_q4_dp4a<8, 2><<<dim3((n + 1) / 2, 1), 64, 0, stream>>>(
                        d_act_q8_, d_act_sc_, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
                } else {
                    k_q4df2_gemm_q4_dp4a<8, 4><<<g, 128, 0, stream>>>(
                        d_act_q8_, d_act_sc_, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
                }
            } else {
                k_q4df2_gemm_q4<8><<<g, 128, 0, stream>>>(A, static_cast<const uint8_t*>(mat.w), mat.scale, C, m, n, k);
            }
        };

        dim3 g_emb((H + 255) / 256, BLOCK_SIZE);
        k_q4df2_embed_lookup<<<g_emb, 256, 0, stream>>>(d_block_ids_, d_embed_mapped, d_h_, H);

        const int kv_dim = H_KV * HEAD_DIM;
        dim3 g_conv((H + 255) / 256, BLOCK_SIZE);
        dim3 g_rq(H_Q, BLOCK_SIZE);
        dim3 g_rk(H_KV, BLOCK_SIZE);
        dim3 g_attn(H_Q, BLOCK_SIZE);

        k_q4df2_rmsnorm<<<BLOCK_SIZE, 256, 0, stream>>>(d_h_, layers_[0].input_ln, d_norm_, H, rms_eps_);

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers_[l];
            // Pre-attention grouped conv prepare (d_norm_ already holds input_ln(d_h_))
            launch_gemm(d_norm_, lw.attn_conv_proj, d_conv_coeff_, BLOCK_SIZE, CONV_PROJ_OUT, H);
            k_q4df2_grouped_conv<<<g_conv, 256, 0, stream>>>(d_norm_, d_conv_coeff_, lw.attn_conv_base, d_conv_out_, 0, H);

            // Self-attention (Q/K/V + QK-Norm + RoPE + Block-8 SWA-2048 non-causal attention + O)
            if (prec_ == WeightPrec::Q8) {
                quant_act(d_conv_out_, BLOCK_SIZE, H);
                k_q4df2_gemm_qkv_q8_dp4a<8><<<(H + 2 * kv_dim + 3) / 4, 128, 0, stream>>>(
                    d_act_q8_, d_act_sc_,
                    static_cast<const int8_t*>(lw.q_proj.w), lw.q_proj.scale, d_q_,
                    static_cast<const int8_t*>(lw.k_proj.w), lw.k_proj.scale, d_k_blk_,
                    static_cast<const int8_t*>(lw.v_proj.w), lw.v_proj.scale, d_v_blk_,
                    BLOCK_SIZE, H, kv_dim, H);
            } else if (q4_dp4a) {
                quant_act(d_conv_out_, BLOCK_SIZE, H);
                k_q4df2_gemm_qkv_q4_dp4a<8><<<(H + 2 * kv_dim + 3) / 4, 128, 0, stream>>>(
                    d_act_q8_, d_act_sc_,
                    static_cast<const uint8_t*>(lw.q_proj.w), lw.q_proj.scale, d_q_,
                    static_cast<const uint8_t*>(lw.k_proj.w), lw.k_proj.scale, d_k_blk_,
                    static_cast<const uint8_t*>(lw.v_proj.w), lw.v_proj.scale, d_v_blk_,
                    BLOCK_SIZE, H, kv_dim, H);
            } else {
                launch_gemm(d_conv_out_, lw.q_proj, d_q_,     BLOCK_SIZE, H, H);
                launch_gemm(d_conv_out_, lw.k_proj, d_k_blk_, BLOCK_SIZE, kv_dim, H);
                launch_gemm(d_conv_out_, lw.v_proj, d_v_blk_, BLOCK_SIZE, kv_dim, H);
            }
            k_q4df2_headnorm_rope<<<g_rq, 64, 0, stream>>>(d_q_,     lw.q_norm, H_Q,  0, d_block_meta_, rope_theta_, rms_eps_);
            k_q4df2_headnorm_rope<<<g_rk, 64, 0, stream>>>(d_k_blk_, lw.k_norm, H_KV, 0, d_block_meta_, rope_theta_, rms_eps_);
            k_q4df2_block_attn<<<g_attn, 128, 0, stream>>>(d_q_, lw.k_ring, lw.v_ring, d_k_blk_, d_v_blk_, d_attn_out_, d_block_meta_, SWA);
            launch_gemm(d_attn_out_, lw.o_proj, d_proj_, BLOCK_SIZE, H, H);

            // Fused attention grouped-conv finish + residual add + post_attn_ln
            k_q4df2_conv_finish_add_rmsnorm<<<BLOCK_SIZE, 256, 0, stream>>>(
                d_proj_, d_conv_coeff_, lw.attn_conv_base, d_h_, lw.post_attn_ln, d_norm_, nullptr, H, rms_eps_);

            // Pre-MLP grouped conv prepare
            launch_gemm(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, BLOCK_SIZE, CONV_PROJ_OUT, H);
            k_q4df2_grouped_conv<<<g_conv, 256, 0, stream>>>(d_norm_, d_conv_coeff_, lw.mlp_conv_base, d_conv_out_, 0, H);

            // SwiGLU MLP + fused grouped-conv finish + residual add + next layer input_ln (or final_norm + FP16)
            if (prec_ == WeightPrec::Q8) {
                quant_act(d_conv_out_, BLOCK_SIZE, H);
                k_q4df2_gemm_gate_up_silu_q8_dp4a<8><<<(INTER + 3) / 4, 128, 0, stream>>>(
                    d_act_q8_, d_act_sc_,
                    static_cast<const int8_t*>(lw.gate_proj.w), lw.gate_proj.scale,
                    static_cast<const int8_t*>(lw.up_proj.w),   lw.up_proj.scale,
                    d_gate_, BLOCK_SIZE, INTER, H);
            } else if (prec_ == WeightPrec::Q4) {
                if (q4_dp4a) {
                    quant_act(d_conv_out_, BLOCK_SIZE, H);
                    k_q4df2_gemm_gate_up_silu_q4_dp4a<8><<<(INTER + 3) / 4, 128, 0, stream>>>(
                        d_act_q8_, d_act_sc_,
                        static_cast<const uint8_t*>(lw.gate_proj.w), lw.gate_proj.scale,
                        static_cast<const uint8_t*>(lw.up_proj.w),   lw.up_proj.scale,
                        d_gate_, BLOCK_SIZE, INTER, H);
                } else {
                    k_q4df2_gemm_gate_up_silu_q4<8><<<(INTER + 3) / 4, 128, 0, stream>>>(
                        d_conv_out_,
                        static_cast<const uint8_t*>(lw.gate_proj.w), lw.gate_proj.scale,
                        static_cast<const uint8_t*>(lw.up_proj.w),   lw.up_proj.scale,
                        d_gate_, BLOCK_SIZE, INTER, H);
                }
            } else {
                launch_gemm(d_conv_out_, lw.gate_proj, d_gate_, BLOCK_SIZE, INTER, H);
                launch_gemm(d_conv_out_, lw.up_proj,   d_up_,   BLOCK_SIZE, INTER, H);
                k_q4df2_silu_mul<<<(BLOCK_SIZE * INTER + 255) / 256, 256, 0, stream>>>(d_gate_, d_up_, BLOCK_SIZE * INTER);
            }
            launch_gemm(d_gate_, lw.down_proj, d_proj_, BLOCK_SIZE, H, INTER);
            if (l + 1 < NUM_LAYERS) {
                k_q4df2_conv_finish_add_rmsnorm<<<BLOCK_SIZE, 256, 0, stream>>>(
                    d_proj_, d_conv_coeff_, lw.mlp_conv_base, d_h_, layers_[l + 1].input_ln, d_norm_, nullptr, H, rms_eps_);
            } else {
                k_q4df2_conv_finish_add_rmsnorm<<<BLOCK_SIZE, 256, 0, stream>>>(
                    d_proj_, d_conv_coeff_, lw.mlp_conv_base, d_h_, final_norm_, d_norm_, d_out_fp16, H, rms_eps_);
            }
        }

        // Selector hidden projection on slots 1..7 (d_norm_[0..6] & d_out_fp16[0..6] already written above)
        launch_gemm(d_norm_, sel_hidden_proj_, d_sel_h_, MAX_DRAFT, SEL_RANK, H);
    };

    if (graph_blk8_exec_) {
        (void)cudaGraphExecDestroy(graph_blk8_exec_);
        graph_blk8_exec_ = nullptr;
    }
    for (int m = 0; m < 9; ++m) {
        if (graph_ingest_exec_[m]) {
            (void)cudaGraphExecDestroy(graph_ingest_exec_[m]);
            graph_ingest_exec_[m] = nullptr;
        }
    }
    cudaGraph_t g = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    emit_kernels();
    HF_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    HF_CUDA_CHECK(cudaGraphInstantiate(&graph_blk8_exec_, g, nullptr, nullptr, 0));
    HF_CUDA_CHECK(cudaGraphDestroy(g));
    graph_embed_ = d_embed_mapped;
    graph_out_fp16_ = d_out_fp16;
    HF_CUDA_CHECK(cudaGraphLaunch(graph_blk8_exec_, stream));
}

void Qwen4DFlash2::launch_topk16(
    const float* d_logits_7xV,
    int vocab_size,
    int draft_k,
    cudaStream_t stream)
{
    draft_k = std::max(1, std::min(draft_k, MAX_DRAFT));
    dim3 g1(64, draft_k);
    k_q4df2_topk16_stage1<<<g1, 256, 0, stream>>>(d_logits_7xV, d_topk_blk_id_, d_topk_blk_v_, vocab_size);
    k_q4df2_topk16_stage2<<<draft_k, 32, 0, stream>>>(d_topk_blk_id_, d_topk_blk_v_, d_cand_ids_, d_cand_vals_, 64);
}

int Qwen4DFlash2::select_candidates(
    int64_t anchor_token,
    const float* d_logits_7xV,
    int vocab_size,
    int draft_k,
    float temperature,
    uint64_t rng_seed,
    int64_t* h_draft_out,
    cudaStream_t stream,
    float top_p,
    int top_k,
    bool skip_topk)
{
    draft_k = std::max(1, std::min(draft_k, MAX_DRAFT));

    if (!skip_topk) {
        launch_topk16(d_logits_7xV, vocab_size, draft_k, stream);
    }

    auto& h_cids     = h_stage_->cids;
    auto& h_cvals    = h_stage_->cvals;
    auto& h_sel_bf16 = h_stage_->sel_bf16;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_cids, d_cand_ids_, size_t(draft_k) * SEL_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_cvals, d_cand_vals_, size_t(draft_k) * SEL_TOP_K * sizeof(float), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_sel_bf16, d_sel_h_, size_t(draft_k) * SEL_RANK * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Bilinear CandidateSelector lattice walk on host (< 30 us, 0 VRAM for codebooks):
    //   score[e, c] = unary[e, c] + <predecessor[prev_tok] * project(h[e]), successor[cand[e, c]]>
    uint64_t rng = rng_seed ? rng_seed : 0x9E3779B97F4A7C15ULL;
    auto next_u01 = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return float(rng & 0xFFFFFFu) / float(0x1000000u);
    };

    static const float min_conf = []() {
        if (const char* s = std::getenv("HF_DFLASH2_MIN_CONF")) {
            return float(std::atof(s));
        }
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.integrated == 0 && prop.multiProcessorCount >= 32) {
            return 0.08f; // Discrete RDNA3/4 verify cost is nearly flat for M=3..8 (~0.25 ms/extra tok)
        }
#endif
        return 0.25f;
    }();

    int64_t prev_tok = anchor_token;
    float cum_conf = 1.0f;
    int actual_k = 0;
    last_draft_k_ = draft_k;
    for (int e = 0; e < MAX_DRAFT; ++e) {
        last_slot_alt_tok_[e] = -1;
        last_slot_p1_[e] = 1.0f;
        last_slot_p2_[e] = 0.0f;
        last_slot_confs_[e] = 0.0f;
    }
    for (int e = 0; e < draft_k; ++e) {
        float pred_mul[SEL_RANK];
        const bool valid_prev = (h_pred_codebook_ && prev_tok >= 0 && prev_tok < codebook_vocab_);
        if (valid_prev) {
            const uint16_t* prow = h_pred_codebook_ + size_t(prev_tok) * SEL_RANK;
            for (int r = 0; r < SEL_RANK; ++r) {
                pred_mul[r] = host_bf16_bits_to_f32(prow[r]) * host_bf16_bits_to_f32(h_sel_bf16[e][r]);
            }
        }

        float scores[SEL_TOP_K];
        float max_sc = -FLT_MAX;
        int best_c = 0;
        for (int c = 0; c < SEL_TOP_K; ++c) {
            float sc = h_cvals[e][c];
            const int32_t cid = h_cids[e][c];
            if (valid_prev && h_succ_codebook_ && cid >= 0 && cid < codebook_vocab_) {
                const uint16_t* srow = h_succ_codebook_ + size_t(cid) * SEL_RANK;
                float dot = 0.0f;
                for (int r = 0; r < SEL_RANK; ++r) {
                    dot += pred_mul[r] * host_bf16_bits_to_f32(srow[r]);
                }
                sc += dot;
            }
            scores[c] = sc;
            if (sc > max_sc) {
                max_sc = sc;
                best_c = c;
            }
        }

        int chosen = best_c;
        float p_chosen = 1.0f;
        if (temperature > 1e-5f) {
            const float inv_t = 1.0f / temperature;
            float probs[SEL_TOP_K];
            float sum = 0.0f;
            for (int c = 0; c < SEL_TOP_K; ++c) {
                probs[c] = std::exp((scores[c] - max_sc) * inv_t);
                sum += probs[c];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / float(SEL_TOP_K));
            for (int c = 0; c < SEL_TOP_K; ++c) probs[c] *= inv_sum;

            // Align draft q distribution with request top_k / top_p truncation for higher Leviathan acceptance
            const int eff_k = (top_k > 0 && top_k < SEL_TOP_K) ? top_k : SEL_TOP_K;
            const bool do_top_p = (top_p > 0.0f && top_p < 0.9999f);
            if (eff_k < SEL_TOP_K || do_top_p) {
                int order[SEL_TOP_K];
                for (int c = 0; c < SEL_TOP_K; ++c) order[c] = c;
                std::sort(order, order + SEL_TOP_K, [&](int a, int b) { return probs[a] > probs[b]; });
                float kept_sum = 0.0f;
                int keep_n = 0;
                for (int i = 0; i < eff_k; ++i) {
                    kept_sum += probs[order[i]];
                    ++keep_n;
                    if (do_top_p && kept_sum >= top_p) break;
                }
                for (int i = keep_n; i < SEL_TOP_K; ++i) probs[order[i]] = 0.0f;
                const float inv_k = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
                for (int c = 0; c < SEL_TOP_K; ++c) probs[c] *= inv_k;
            }

            for (int c = 0; c < SEL_TOP_K; ++c) {
                h_stage_->q_probs[e][c] = probs[c];
            }
            float r = next_u01();
            float cum = 0.0f;
            chosen = best_c;
            for (int c = 0; c < SEL_TOP_K; ++c) {
                if (probs[c] <= 0.0f) continue;
                cum += probs[c];
                chosen = c;
                if (r <= cum) break;
            }
            p_chosen = probs[chosen];
            last_slot_p1_[e] = probs[chosen];
            {
                float best_alt_p = -1.0f;
                int alt_c = -1;
                for (int c = 0; c < SEL_TOP_K; ++c) {
                    if (c != chosen && probs[c] > best_alt_p) {
                        best_alt_p = probs[c];
                        alt_c = c;
                    }
                }
                if (alt_c >= 0 && best_alt_p > 0.0f) {
                    last_slot_alt_tok_[e] = int64_t(h_cids[e][alt_c]);
                    last_slot_p2_[e] = best_alt_p;
                }
            }
        } else {
            float ssum = 0.0f;
            int second_c = -1;
            float second_sc = -FLT_MAX;
            for (int c = 0; c < SEL_TOP_K; ++c) {
                ssum += std::exp(scores[c] - max_sc);
                if (c != chosen && scores[c] > second_sc) {
                    second_sc = scores[c];
                    second_c = c;
                }
            }
            p_chosen = (ssum > 0.0f) ? (1.0f / ssum) : 1.0f;
            last_slot_p1_[e] = p_chosen;
            if (second_c >= 0 && ssum > 0.0f) {
                last_slot_alt_tok_[e] = int64_t(h_cids[e][second_c]);
                last_slot_p2_[e] = std::exp(second_sc - max_sc) / ssum;
            }
        }
        prev_tok = int64_t(h_cids[e][chosen]);
        h_draft_out[e] = prev_tok;
        last_slot_confs_[e] = p_chosen;
        actual_k = e + 1;
        cum_conf *= p_chosen;
        if (min_conf > 0.0f && cum_conf < min_conf) {
            break;
        }
    }
    if (temperature > 1e-5f) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_cand_vals_, h_stage_->q_probs, size_t(actual_k) * SEL_TOP_K * sizeof(float),
            cudaMemcpyHostToDevice, stream));
    }
    return actual_k;
}

int Qwen4DFlash2::rollout_branch_b(
    int fork_depth,
    int64_t alt_tok,
    int max_b_len,
    float temperature,
    uint64_t rng_seed,
    int64_t* out_branch_b,
    float* out_branch_confs,
    float top_p,
    int top_k)
{
    if (!loaded_ || !h_stage_ || fork_depth < 0 || fork_depth >= last_draft_k_ || max_b_len <= 0) {
        return 0;
    }
    out_branch_b[0] = alt_tok;
    if (out_branch_confs) out_branch_confs[0] = last_slot_p2_[fork_depth];
    int b_len = 1;
    const int max_e = std::min(last_draft_k_, fork_depth + max_b_len);
    if (b_len >= max_b_len || fork_depth + 1 >= max_e) return b_len;

    const auto& h_cids     = h_stage_->cids;
    const auto& h_cvals    = h_stage_->cvals;
    const auto& h_sel_bf16 = h_stage_->sel_bf16;

    uint64_t rng = rng_seed ? (rng_seed ^ 0xA5A5A5A59E3779B9ULL) : 0x517CC1B727220A95ULL;
    auto next_u01 = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return float(rng & 0xFFFFFFu) / float(0x1000000u);
    };

    int64_t prev_tok = alt_tok;
    float cum_conf = 1.0f;
    for (int e = fork_depth + 1; e < max_e; ++e) {
        float pred_mul[SEL_RANK];
        const bool valid_prev = (h_pred_codebook_ && prev_tok >= 0 && prev_tok < codebook_vocab_);
        if (valid_prev) {
            const uint16_t* prow = h_pred_codebook_ + size_t(prev_tok) * SEL_RANK;
            for (int r = 0; r < SEL_RANK; ++r) {
                pred_mul[r] = host_bf16_bits_to_f32(prow[r]) * host_bf16_bits_to_f32(h_sel_bf16[e][r]);
            }
        }
        float scores[SEL_TOP_K];
        float max_sc = -FLT_MAX;
        int best_c = 0;
        for (int c = 0; c < SEL_TOP_K; ++c) {
            float sc = h_cvals[e][c];
            const int32_t cid = h_cids[e][c];
            if (valid_prev && h_succ_codebook_ && cid >= 0 && cid < codebook_vocab_) {
                const uint16_t* srow = h_succ_codebook_ + size_t(cid) * SEL_RANK;
                float dot = 0.0f;
                for (int r = 0; r < SEL_RANK; ++r) {
                    dot += pred_mul[r] * host_bf16_bits_to_f32(srow[r]);
                }
                sc += dot;
            }
            scores[c] = sc;
            if (sc > max_sc) { max_sc = sc; best_c = c; }
        }

        int chosen = best_c;
        float p_chosen = 1.0f;
        if (temperature > 1e-5f) {
            const float inv_t = 1.0f / temperature;
            float probs[SEL_TOP_K];
            float sum = 0.0f;
            for (int c = 0; c < SEL_TOP_K; ++c) {
                probs[c] = std::exp((scores[c] - max_sc) * inv_t);
                sum += probs[c];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / float(SEL_TOP_K));
            for (int c = 0; c < SEL_TOP_K; ++c) probs[c] *= inv_sum;

            const int eff_k = (top_k > 0 && top_k < SEL_TOP_K) ? top_k : SEL_TOP_K;
            const bool do_top_p = (top_p > 0.0f && top_p < 0.9999f);
            if (eff_k < SEL_TOP_K || do_top_p) {
                int order[SEL_TOP_K];
                for (int c = 0; c < SEL_TOP_K; ++c) order[c] = c;
                std::sort(order, order + SEL_TOP_K, [&](int a, int b) { return probs[a] > probs[b]; });
                float kept_sum = 0.0f;
                int keep_n = 0;
                for (int i = 0; i < eff_k; ++i) {
                    kept_sum += probs[order[i]];
                    ++keep_n;
                    if (do_top_p && kept_sum >= top_p) break;
                }
                for (int i = keep_n; i < SEL_TOP_K; ++i) probs[order[i]] = 0.0f;
                const float inv_k = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
                for (int c = 0; c < SEL_TOP_K; ++c) probs[c] *= inv_k;
            }
            for (int c = 0; c < SEL_TOP_K; ++c) h_branch_b_probs_[b_len - 1][c] = probs[c];
            float r = next_u01();
            float cum = 0.0f;
            for (int c = 0; c < SEL_TOP_K; ++c) {
                if (probs[c] <= 0.0f) continue;
                cum += probs[c];
                chosen = c;
                if (r <= cum) break;
            }
            p_chosen = probs[chosen];
        } else {
            float ssum = 0.0f;
            for (int c = 0; c < SEL_TOP_K; ++c) ssum += std::exp(scores[c] - max_sc);
            p_chosen = (ssum > 0.0f) ? (1.0f / ssum) : 1.0f;
        }
        cum_conf *= p_chosen;
        if (cum_conf < 0.12f) break;
        prev_tok = int64_t(h_cids[e][chosen]);
        out_branch_b[b_len] = prev_tok;
        if (out_branch_confs) out_branch_confs[b_len] = p_chosen;
        ++b_len;
    }
    return b_len;
}

void Qwen4DFlash2::upload_branch_b_probs(int /*fork_depth*/, int b_len, cudaStream_t stream) {
    if (b_len <= 1 || !d_branch_b_probs_) return;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_branch_b_probs_, h_branch_b_probs_,
        static_cast<size_t>(b_len - 1) * SEL_TOP_K * sizeof(float),
        cudaMemcpyHostToDevice, stream));
}

} // namespace hf
