#include "ggml_quants.cuh"
#include "gguf_loader.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

#define E3_CHECK(call)                                                                  \
    do {                                                                                \
        cudaError_t err = (call);                                                       \
        if (err != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA/HIP error %d (%s) at %s:%d\n",                   \
                         int(err), cudaGetErrorString(err), __FILE__, __LINE__);        \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

#define E3_BLAS_CHECK(call)                                                             \
    do {                                                                                \
        cublasStatus_t st = (call);                                                     \
        if (st != CUBLAS_STATUS_SUCCESS) {                                              \
            std::fprintf(stderr, "cuBLAS/hipBLAS error %d at %s:%d\n",                  \
                         int(st), __FILE__, __LINE__);                                  \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

// ---------------- Basic Elementwise & Conversion Kernels ----------------

__global__ __launch_bounds__(256)
void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ __launch_bounds__(256)
void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ __launch_bounds__(256)
void k_bf16_add_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) dst[i] += __bfloat162float(src[i]);
}

__global__ __launch_bounds__(256)
void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) dst[i] += src[i];
}

__global__ __launch_bounds__(256)
void k_add2(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) out[i] = a[i] + b[i];
}

__global__ __launch_bounds__(256)
void k_concat2(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int M, int H) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const float* ar = a + size_t(m) * size_t(H);
    const float* br = b + size_t(m) * size_t(H);
    float* yr = out + size_t(m) * size_t(2 * H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        yr[d] = ar[d];
        yr[H + d] = br[d];
    }
}

__global__ __launch_bounds__(256)
void k_split2(const float* __restrict__ src, float* __restrict__ a, float* __restrict__ b, int M, int H) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const float* sr = src + size_t(m) * size_t(2 * H);
    float* ar = a + size_t(m) * size_t(H);
    float* br = b + size_t(m) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        ar[d] = sr[d];
        br[d] = sr[H + d];
    }
}

// Shift right by 1 along sequence dim: dst[0] = 0, dst[t] = src[t-1]
__global__ __launch_bounds__(256)
void k_shift_right1(const float* __restrict__ src, float* __restrict__ dst, int M, int H) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    float* dr = dst + size_t(m) * size_t(H);
    if (m == 0) {
        for (int d = int(threadIdx.x); d < H; d += 256) dr[d] = 0.0f;
    } else {
        const float* sr = src + size_t(m - 1) * size_t(H);
        for (int d = int(threadIdx.x); d < H; d += 256) dr[d] = sr[d];
    }
}

// Adjoint of shift_right1: dst[t] += src[t+1] for t < M-1
__global__ __launch_bounds__(256)
void k_shift_left1_add(const float* __restrict__ src, float* __restrict__ dst, int M, int H) {
    const int m = int(blockIdx.x);
    if (m >= M - 1) return;
    const float* sr = src + size_t(m + 1) * size_t(H);
    float* dr = dst + size_t(m) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) dr[d] += sr[d];
}

// Dequantize per-token INT8 taps [M, 3, H] + weightless RMSNorm each tap -> [M, 3*H] FP32
__global__ __launch_bounds__(256)
void k_dequant_norm_taps3(
    const int8_t* __restrict__ taps_i8,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int M, int H, float eps)
{
    const int idx = int(blockIdx.x); // m * 3 + c
    const int m = idx / 3;
    const int c = idx - m * 3;
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const int8_t* src = taps_i8 + size_t(idx) * size_t(H);
    const float sc = scales[idx];
    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = float(src[d]) * sc;
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);
    float* dst = out + size_t(m) * size_t(3 * H) + size_t(c) * size_t(H);
    for (int d = tid; d < H; d += 256) {
        dst[d] = (float(src[d]) * sc) * inv;
    }
}

// Dequantize per-64 symmetric INT4 taps (EAG4) [M, 3, H/2] + [M, 3, H/64] FP16 scales
// + weightless RMSNorm each tap -> [M, 3*H] FP32 directly on GPU!
__global__ __launch_bounds__(256)
void k_dequant_norm_taps3_q4(
    const uint8_t* __restrict__ taps_q4,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out,
    int M, int H, float eps)
{
    const int idx = int(blockIdx.x); // m * 3 + c
    const int m = idx / 3;
    const int c = idx - m * 3;
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const int nb64 = H >> 6;
    const int half_h = H >> 1;
    const uint8_t* src = taps_q4 + size_t(idx) * size_t(half_h);
    const uint16_t* sc_row = scales_f16 + size_t(idx) * size_t(nb64);

    float sq = 0.0f;
    for (int p = tid; p < half_h; p += 256) {
        const uint8_t b = src[p];
        const int blk = p >> 5; // p in [0..H/2), 32 bytes per 64-elem block
        __half hv;
        memcpy(&hv, &sc_row[blk], sizeof(__half));
        const float sc = __half2float(hv);
        const float v0 = float(int(b & 0x0Fu) - 8) * sc;
        const float v1 = float(int(b >> 4) - 8) * sc;
        sq = fmaf(v0, v0, sq);
        sq = fmaf(v1, v1, sq);
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);
    float* dst = out + size_t(m) * size_t(3 * H) + size_t(c) * size_t(H);
    for (int p = tid; p < half_h; p += 256) {
        const uint8_t b = src[p];
        const int blk = p >> 5;
        __half hv;
        memcpy(&hv, &sc_row[blk], sizeof(__half));
        const float sc = __half2float(hv) * inv;
        dst[2 * p + 0] = float(int(b & 0x0Fu) - 8) * sc;
        dst[2 * p + 1] = float(int(b >> 4) - 8) * sc;
    }
}

// ---------------- RMSNorm Forward & Backward ----------------

__global__ __launch_bounds__(256)
void k_rmsnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w, // may be nullptr for weightless
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int M, int H, float eps)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* xr = x + size_t(m) * size_t(H);
    float* yr = y + size_t(m) * size_t(H);
    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);
    if (tid == 0 && inv_rms_out) inv_rms_out[m] = inv;
    for (int d = tid; d < H; d += 256) {
        yr[d] = xr[d] * inv * (w ? w[d] : 1.0f);
    }
}

// Zero-atomic column reduction: dst[c] += sum_{r=0..R-1} src[r * C + c]
__global__ __launch_bounds__(256)
void k_reduce_rows_add(const float* __restrict__ src, float* __restrict__ dst, int R, int C) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= C) return;
    float sum = 0.0f;
    for (int r = 0; r < R; ++r) sum += src[size_t(r) * size_t(C) + size_t(c)];
    dst[c] += sum;
}

__global__ __launch_bounds__(256)
void k_rmsnorm_bwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ dy,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ dw_part, // [M, H] per-row output (zero atomic contention!) or nullptr
    int M, int H, bool add_to_dx)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* xr = x + size_t(m) * size_t(H);
    const float* dyr = dy + size_t(m) * size_t(H);
    float* dxr = dx + size_t(m) * size_t(H);
    float* dwr = dw_part ? (dw_part + size_t(m) * size_t(H)) : nullptr;
    const float inv = inv_rms[m];

    float dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float wv = w ? w[d] : 1.0f;
        dot = fmaf(dyr[d] * wv, xr[d], dot);
    }
    __shared__ float s_red[256];
    s_red[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float coeff = (s_red[0] / float(H)) * inv * inv;
    for (int d = tid; d < H; d += 256) {
        const float wv = w ? w[d] : 1.0f;
        const float gx = inv * (dyr[d] * wv - xr[d] * coeff);
        if (add_to_dx) dxr[d] += gx;
        else dxr[d] = gx;
        if (dwr) dwr[d] = dyr[d] * xr[d] * inv;
    }
}

// ---------------- Per-Head QK-RMSNorm + NeoX Split-Half RoPE ----------------

__global__ __launch_bounds__(128)
void k_head_rmsnorm_rope_fwd(
    const float* __restrict__ x,    // [M, NH, D]
    const float* __restrict__ w,    // [D]
    float* __restrict__ y,          // [M, NH, D]
    float* __restrict__ inv_rms,    // [M, NH]
    int M, int NH, int D, float eps, float rope_theta)
{
    const int row = int(blockIdx.x); // m * NH + h
    if (row >= M * NH) return;
    const int m = row / NH;
    const int d = int(threadIdx.x);
    if (d >= D) return;

    const float* xr = x + size_t(row) * size_t(D);
    float* yr = y + size_t(row) * size_t(D);

    __shared__ float s_x[128];
    __shared__ float s_sq[128];
    const float xv = xr[d];
    s_x[d] = xv;
    s_sq[d] = xv * xv;
    __syncthreads();
    for (int st = D >> 1; st > 0; st >>= 1) {
        if (d < st) s_sq[d] += s_sq[d + st];
        __syncthreads();
    }
    const float inv = rsqrtf(s_sq[0] / float(D) + eps);
    if (d == 0) inv_rms[row] = inv;
    s_x[d] = xv * inv * w[d];
    __syncthreads();

    const int half = D >> 1;
    if (d < half) {
        const float freq = powf(rope_theta, -float(2 * d) / float(D));
        const float ang = float(m) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const float v1 = s_x[d];
        const float v2 = s_x[d + half];
        yr[d] = v1 * c - v2 * s;
        yr[d + half] = v2 * c + v1 * s;
    }
}

__global__ __launch_bounds__(128)
void k_head_rmsnorm_rope_bwd(
    const float* __restrict__ x,        // [M, NH, D] pre-norm
    const float* __restrict__ w,        // [D]
    const float* __restrict__ dy,       // [M, NH, D] post-rope grad
    const float* __restrict__ inv_rms,  // [M, NH]
    float* __restrict__ dx,             // [M, NH, D]
    float* __restrict__ dw_part,        // [M*NH, D] per-row output (zero atomic contention!)
    int M, int NH, int D, float rope_theta)
{
    const int row = int(blockIdx.x);
    if (row >= M * NH) return;
    const int m = row / NH;
    const int d = int(threadIdx.x);
    if (d >= D) return;

    const float* xr = x + size_t(row) * size_t(D);
    const float* dyr = dy + size_t(row) * size_t(D);
    float* dxr = dx + size_t(row) * size_t(D);
    const float inv = inv_rms[row];

    __shared__ float s_dy_pre[128];
    __shared__ float s_dot[128];

    const int half = D >> 1;
    if (d < half) {
        const float freq = powf(rope_theta, -float(2 * d) / float(D));
        const float ang = float(m) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const float g1 = dyr[d];
        const float g2 = dyr[d + half];
        s_dy_pre[d] = g1 * c + g2 * s;
        s_dy_pre[d + half] = -g1 * s + g2 * c;
    }
    __syncthreads();

    const float dy_p = s_dy_pre[d];
    const float xv = xr[d];
    const float wv = w[d];
    s_dot[d] = dy_p * wv * xv;
    __syncthreads();
    for (int st = D >> 1; st > 0; st >>= 1) {
        if (d < st) s_dot[d] += s_dot[d + st];
        __syncthreads();
    }
    const float coeff = (s_dot[0] / float(D)) * inv * inv;
    dxr[d] = inv * (dy_p * wv - xv * coeff);
    dw_part[size_t(row) * size_t(D) + size_t(d)] = dy_p * xv * inv;
}

// ---------------- SwiGLU Forward & Backward ----------------

__global__ __launch_bounds__(256)
void k_swiglu_fwd(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) {
        const float gv = g[i];
        const float s = 1.0f / (1.0f + expf(-gv));
        y[i] = (gv * s) * u[i];
    }
}

__global__ __launch_bounds__(256)
void k_swiglu_bwd(
    const float* __restrict__ g,
    const float* __restrict__ u,
    const float* __restrict__ dy,
    float* __restrict__ dg,
    float* __restrict__ du,
    size_t n)
{
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) {
        const float gv = g[i];
        const float uv = u[i];
        const float gy = dy[i];
        const float s = 1.0f / (1.0f + expf(-gv));
        const float silu = gv * s;
        du[i] = gy * silu;
        dg[i] = gy * uv * (s * (1.0f + gv * (1.0f - s)));
    }
}

// ---------------- Exact EAGLE-3 Rollout Attention (Forward & Backward) ----------------
// Layouts:
//   Q: [M, HQ, D], K_s / V_s: [M, HKV, D]
//   Probs P: [HQ, M, M + step_k] (cols 0..M-1 are K_0[j] for j <= t - step_k; cols M..M+step_k-1 are K_s[t-step_k+s] for s=1..step_k)

// Fast D=128 warp-only (32 threads x float4, ZERO __syncthreads()!) EAGLE-3 rollout attention forward.
// 4 warps/CTA -> 1 warp per (t, qh). ~50x faster than 128-thread barrier loop!
__global__ __launch_bounds__(128)
void k_e3_attn_fwd_d128(
    const float* __restrict__ Q,          // [M, HQ, 128]
    const float* __restrict__ K0,         // [M, HKV, 128]
    const float* __restrict__ V0,         // [M, HKV, 128]
    const float* const* __restrict__ Ks,
    const float* const* __restrict__ Vs,
    float* __restrict__ P_out,            // [HQ, M, P_stride]
    float* __restrict__ O_out,            // [M, HQ, 128]
    int M, int HQ, int HKV, int step_k, int P_stride)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (wg >= M * HQ) return;
    const int t = wg / HQ;
    const int qh = wg - t * HQ;
    const int kvh = qh / (HQ / HKV);

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(Q + size_t(wg) * 128ULL)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    float* prow = P_out + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);
    const int j_end = t - step_k;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j <= j_end; ++j) {
        const size_t kv_off = (size_t(j) * size_t(HKV) + size_t(kvh)) * 128ULL;
        const float4 k4 = reinterpret_cast<const float4*>(K0 + kv_off)[lane];
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) prow[j] = dot;
        const float nm = fmaxf(m_max, dot);
        const float a = __expf(m_max - nm);
        const float p = __expf(dot - nm);
        l_sum = l_sum * a + p;
        const float4 v4 = reinterpret_cast<const float4*>(V0 + kv_off)[lane];
        acc.x = acc.x * a + p * v4.x;
        acc.y = acc.y * a + p * v4.y;
        acc.z = acc.z * a + p * v4.z;
        acc.w = acc.w * a + p * v4.w;
        m_max = nm;
    }

    for (int s = 1; s <= step_k; ++s) {
        const int shift = step_k - s;
        if (t >= shift) {
            const int src_t = t - shift;
            const size_t kv_off = (size_t(src_t) * size_t(HKV) + size_t(kvh)) * 128ULL;
            const float4 k4 = reinterpret_cast<const float4*>(Ks[s] + kv_off)[lane];
            float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) prow[M + s - 1] = dot;
            const float nm = fmaxf(m_max, dot);
            const float a = __expf(m_max - nm);
            const float p = __expf(dot - nm);
            l_sum = l_sum * a + p;
            const float4 v4 = reinterpret_cast<const float4*>(Vs[s] + kv_off)[lane];
            acc.x = acc.x * a + p * v4.x;
            acc.y = acc.y * a + p * v4.y;
            acc.z = acc.z * a + p * v4.z;
            acc.w = acc.w * a + p * v4.w;
            m_max = nm;
        } else if (lane == 0) {
            prow[M + s - 1] = -1e30f;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(O_out + size_t(wg) * 128ULL)[lane] = acc;

    // Parallelize normalizing P_out across all 32 lanes of the warp!
    for (int j = lane; j < M; j += 32) {
        prow[j] = (j <= j_end) ? (__expf(prow[j] - m_max) * inv_l) : 0.0f;
    }
    if (lane < step_k) {
        const int s = lane + 1;
        const int shift = step_k - s;
        prow[M + lane] = (t >= shift) ? (__expf(prow[M + lane] - m_max) * inv_l) : 0.0f;
    }
}

// Fast D=128 warp-only (32 threads x float4, ZERO __syncthreads()!) backward dQ + dS + diag dKs/dVs.
__global__ __launch_bounds__(128)
void k_e3_attn_bwd_dq_ds_d128(
    const float* __restrict__ Q,
    const float* __restrict__ K0,
    const float* __restrict__ V0,
    const float* const* __restrict__ Ks,
    const float* const* __restrict__ Vs,
    const float* __restrict__ P_in,
    const float* __restrict__ O_in,
    const float* __restrict__ dO_in,
    float* __restrict__ dS_out,
    float* __restrict__ dQ_out,
    float* const* __restrict__ dKs,
    float* const* __restrict__ dVs,
    int M, int HQ, int HKV, int step_k, int P_stride)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (wg >= M * HQ) return;
    const int t = wg / HQ;
    const int qh = wg - t * HQ;
    const int kvh = qh / (HQ / HKV);

    constexpr float kScale = 0.08838834764831844f;
    const float4 q4 = reinterpret_cast<const float4*>(Q + size_t(wg) * 128ULL)[lane];
    const float4 o4 = reinterpret_cast<const float4*>(O_in + size_t(wg) * 128ULL)[lane];
    const float4 do4 = reinterpret_cast<const float4*>(dO_in + size_t(wg) * 128ULL)[lane];

    float D_val = do4.x * o4.x + do4.y * o4.y + do4.z * o4.z + do4.w * o4.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) D_val += __shfl_xor_sync(0xFFFFFFFFu, D_val, off);

    const float* prow = P_in + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);
    float* dsrow = dS_out + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);

    float4 dq4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int j_end = t - step_k;

    for (int j = 0; j <= j_end; ++j) {
        const size_t kv_off = (size_t(j) * size_t(HKV) + size_t(kvh)) * 128ULL;
        const float4 v4 = reinterpret_cast<const float4*>(V0 + kv_off)[lane];
        float dp = do4.x * v4.x + do4.y * v4.y + do4.z * v4.z + do4.w * v4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
        const float ds = prow[j] * (dp - D_val);
        if (lane == 0) dsrow[j] = ds;
        const float ds_sc = ds * kScale;
        const float4 k4 = reinterpret_cast<const float4*>(K0 + kv_off)[lane];
        dq4.x = fmaf(ds_sc, k4.x, dq4.x);
        dq4.y = fmaf(ds_sc, k4.y, dq4.y);
        dq4.z = fmaf(ds_sc, k4.z, dq4.z);
        dq4.w = fmaf(ds_sc, k4.w, dq4.w);
    }
    for (int j = max(0, j_end + 1) + lane; j < M; j += 32) dsrow[j] = 0.0f;

    for (int s = 1; s <= step_k; ++s) {
        const int shift = step_k - s;
        if (t >= shift) {
            const int src_t = t - shift;
            const size_t kv_off = (size_t(src_t) * size_t(HKV) + size_t(kvh)) * 128ULL;
            const float4 v4 = reinterpret_cast<const float4*>(Vs[s] + kv_off)[lane];
            float dp = do4.x * v4.x + do4.y * v4.y + do4.z * v4.z + do4.w * v4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
            const float p = prow[M + s - 1];
            const float ds = p * (dp - D_val);
            if (lane == 0) dsrow[M + s - 1] = ds;
            const float ds_sc = ds * kScale;
            const float4 k4 = reinterpret_cast<const float4*>(Ks[s] + kv_off)[lane];
            dq4.x = fmaf(ds_sc, k4.x, dq4.x);
            dq4.y = fmaf(ds_sc, k4.y, dq4.y);
            dq4.z = fmaf(ds_sc, k4.z, dq4.z);
            dq4.w = fmaf(ds_sc, k4.w, dq4.w);
            float* dkp = dKs[s] + kv_off + size_t(lane * 4);
            float* dvp = dVs[s] + kv_off + size_t(lane * 4);
            atomicAdd(dkp + 0, ds_sc * q4.x); atomicAdd(dkp + 1, ds_sc * q4.y);
            atomicAdd(dkp + 2, ds_sc * q4.z); atomicAdd(dkp + 3, ds_sc * q4.w);
            atomicAdd(dvp + 0, p * do4.x);    atomicAdd(dvp + 1, p * do4.y);
            atomicAdd(dvp + 2, p * do4.z);    atomicAdd(dvp + 3, p * do4.w);
        } else if (lane == 0) {
            dsrow[M + s - 1] = 0.0f;
        }
    }
    reinterpret_cast<float4*>(dQ_out + size_t(wg) * 128ULL)[lane] = dq4;
}

// Fast D=128 warp-only float4 dK0 / dV0 backward (4 warps/CTA -> 1 warp per (j, kvh))
__global__ __launch_bounds__(128)
void k_e3_attn_bwd_dkv0_d128(
    const float* __restrict__ Q,
    const float* __restrict__ P_in,
    const float* __restrict__ dS_in,
    const float* __restrict__ dO_in,
    float* __restrict__ dK0_out,
    float* __restrict__ dV0_out,
    int M, int HQ, int HKV, int step_k, int P_stride)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (wg >= M * HKV) return;
    const int j = wg / HKV;
    const int kvh = wg - j * HKV;

    const int gqa = HQ / HKV;
    constexpr float kScale = 0.08838834764831844f;
    float4 dk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int t_start = j + step_k;
    for (int g = 0; g < gqa; ++g) {
        const int qh = kvh * gqa + g;
        for (int t = t_start; t < M; ++t) {
            const size_t p_idx = (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride) + size_t(j);
            const size_t qoff = (size_t(t) * size_t(HQ) + size_t(qh)) * 128ULL;
            const float ds = dS_in[p_idx];
            const float p = P_in[p_idx];
            const float4 q4 = reinterpret_cast<const float4*>(Q + qoff)[lane];
            const float4 do4 = reinterpret_cast<const float4*>(dO_in + qoff)[lane];
            dk.x = fmaf(ds, q4.x, dk.x); dk.y = fmaf(ds, q4.y, dk.y);
            dk.z = fmaf(ds, q4.z, dk.z); dk.w = fmaf(ds, q4.w, dk.w);
            dv.x = fmaf(p, do4.x, dv.x); dv.y = fmaf(p, do4.y, dv.y);
            dv.z = fmaf(p, do4.z, dv.z); dv.w = fmaf(p, do4.w, dv.w);
        }
    }
    const size_t kv_off = size_t(wg) * 128ULL;
    float4 ok = reinterpret_cast<const float4*>(dK0_out + kv_off)[lane];
    float4 ov = reinterpret_cast<const float4*>(dV0_out + kv_off)[lane];
    ok.x += dk.x * kScale; ok.y += dk.y * kScale; ok.z += dk.z * kScale; ok.w += dk.w * kScale;
    ov.x += dv.x; ov.y += dv.y; ov.z += dv.z; ov.w += dv.w;
    reinterpret_cast<float4*>(dK0_out + kv_off)[lane] = ok;
    reinterpret_cast<float4*>(dV0_out + kv_off)[lane] = ov;
}

// Generic D<=128 reference kernel (used for tiny-shape unit tests when D != 128)
__global__ __launch_bounds__(128)
void k_e3_attn_fwd(
    const float* __restrict__ Q,          // [M, HQ, D]
    const float* __restrict__ K0,         // [M, HKV, D]
    const float* __restrict__ V0,         // [M, HKV, D]
    const float* const* __restrict__ Ks,  // array of step_k+1 pointers (Ks[s] for s=1..step_k)
    const float* const* __restrict__ Vs,
    float* __restrict__ P_out,            // [HQ, M, P_stride]
    float* __restrict__ O_out,            // [M, HQ, D]
    int M, int HQ, int HKV, int D, int step_k, int P_stride)
{
    const int qh = int(blockIdx.y);
    const int t  = int(blockIdx.x);
    if (qh >= HQ || t >= M) return;
    const int kvh = qh / (HQ / HKV);
    const int d = int(threadIdx.x);
    if (d >= D) return;

    const float scale = rsqrtf(float(D));
    const float qv = Q[(size_t(t) * size_t(HQ) + size_t(qh)) * size_t(D) + size_t(d)] * scale;

    float* prow = P_out + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);

    __shared__ float s_dot[128];
    __shared__ float s_max;
    __shared__ float s_sum;

    const int j_end = t - step_k; // inclusive max base key index
    float local_max = -1e30f;

    // 1. Base prefix scores j in [0 .. j_end]
    for (int j = 0; j < M; ++j) {
        if (j <= j_end) {
            const float kv = K0[(size_t(j) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d)];
            s_dot[d] = qv * kv;
            __syncthreads();
            for (int st = D >> 1; st > 0; st >>= 1) {
                if (d < st) s_dot[d] += s_dot[d + st];
                __syncthreads();
            }
            if (d == 0) {
                const float sc = s_dot[0];
                prow[j] = sc;
                if (sc > local_max) local_max = sc;
            }
            __syncthreads();
        } else {
            if (d == 0) prow[j] = -1e30f;
        }
    }

    // 2. Diagonal rollout keys s = 1 .. step_k
    for (int s = 1; s <= step_k; ++s) {
        const int shift = step_k - s;
        if (t >= shift) {
            const int src_t = t - shift;
            const float kv = Ks[s][(size_t(src_t) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d)];
            s_dot[d] = qv * kv;
            __syncthreads();
            for (int st = D >> 1; st > 0; st >>= 1) {
                if (d < st) s_dot[d] += s_dot[d + st];
                __syncthreads();
            }
            if (d == 0) {
                const float sc = s_dot[0];
                prow[M + s - 1] = sc;
                if (sc > local_max) local_max = sc;
            }
            __syncthreads();
        } else {
            if (d == 0) prow[M + s - 1] = -1e30f;
        }
    }

    // 3. Softmax over P_stride = M + step_k
    if (d == 0) {
        s_max = local_max;
        float sum = 0.0f;
        for (int c = 0; c < P_stride; ++c) {
            const float v = prow[c];
            const float e = (v > -1e20f) ? expf(v - local_max) : 0.0f;
            prow[c] = e;
            sum += e;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int c = 0; c < P_stride; ++c) prow[c] *= inv;
        s_sum = inv;
    }
    __syncthreads();

    // 4. Weighted sum over V0 + diagonal Vs
    float acc = 0.0f;
    for (int j = 0; j <= j_end; ++j) {
        const float p = prow[j];
        if (p != 0.0f) {
            acc = fmaf(p, V0[(size_t(j) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d)], acc);
        }
    }
    for (int s = 1; s <= step_k; ++s) {
        const int shift = step_k - s;
        if (t >= shift) {
            const float p = prow[M + s - 1];
            const int src_t = t - shift;
            acc = fmaf(p, Vs[s][(size_t(src_t) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d)], acc);
        }
    }
    O_out[(size_t(t) * size_t(HQ) + size_t(qh)) * size_t(D) + size_t(d)] = acc;
}

// Backward pass for EAGLE-3 rollout attention:
//   Step A: compute dQ, dS (overwriting P_buf with dS!), and accumulate diagonal dK_s/dV_s
__global__ __launch_bounds__(128)
void k_e3_attn_bwd_dq_ds(
    const float* __restrict__ Q,
    const float* __restrict__ K0,
    const float* __restrict__ V0,
    const float* const* __restrict__ Ks,
    const float* const* __restrict__ Vs,
    const float* __restrict__ P_in,       // [HQ, M, P_stride]
    const float* __restrict__ O_in,       // [M, HQ, D]
    const float* __restrict__ dO_in,      // [M, HQ, D]
    float* __restrict__ dS_out,           // [HQ, M, P_stride] (base dS stored for dK0)
    float* __restrict__ dQ_out,           // [M, HQ, D]
    float* const* __restrict__ dKs,       // atomicAdd into dKs[1..step_k]
    float* const* __restrict__ dVs,       // atomicAdd into dVs[1..step_k]
    int M, int HQ, int HKV, int D, int step_k, int P_stride)
{
    const int qh = int(blockIdx.y);
    const int t  = int(blockIdx.x);
    if (qh >= HQ || t >= M) return;
    const int kvh = qh / (HQ / HKV);
    const int d = int(threadIdx.x);
    if (d >= D) return;

    const float scale = rsqrtf(float(D));
    const size_t qoff = (size_t(t) * size_t(HQ) + size_t(qh)) * size_t(D) + size_t(d);
    const float qv = Q[qoff];
    const float ov = O_in[qoff];
    const float dov = dO_in[qoff];

    __shared__ float s_red[128];
    s_red[d] = dov * ov;
    __syncthreads();
    for (int st = D >> 1; st > 0; st >>= 1) {
        if (d < st) s_red[d] += s_red[d + st];
        __syncthreads();
    }
    const float D_val = s_red[0];

    const float* prow = P_in + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);
    float* dsrow = dS_out + (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride);

    float dq_acc = 0.0f;
    const int j_end = t - step_k;

    for (int j = 0; j < M; ++j) {
        if (j <= j_end) {
            const size_t kvoff = (size_t(j) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d);
            s_red[d] = dov * V0[kvoff];
            __syncthreads();
            for (int st = D >> 1; st > 0; st >>= 1) {
                if (d < st) s_red[d] += s_red[d + st];
                __syncthreads();
            }
            const float dp = s_red[0];
            const float ds = prow[j] * (dp - D_val);
            if (d == 0) dsrow[j] = ds;
            dq_acc = fmaf(ds * scale, K0[kvoff], dq_acc);
            __syncthreads();
        } else {
            if (d == 0) dsrow[j] = 0.0f;
        }
    }

    for (int s = 1; s <= step_k; ++s) {
        const int shift = step_k - s;
        if (t >= shift) {
            const int src_t = t - shift;
            const size_t kvoff = (size_t(src_t) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d);
            s_red[d] = dov * Vs[s][kvoff];
            __syncthreads();
            for (int st = D >> 1; st > 0; st >>= 1) {
                if (d < st) s_red[d] += s_red[d + st];
                __syncthreads();
            }
            const float p = prow[M + s - 1];
            const float ds = p * (s_red[0] - D_val);
            if (d == 0) dsrow[M + s - 1] = ds;
            dq_acc = fmaf(ds * scale, Ks[s][kvoff], dq_acc);
            atomicAdd(&dKs[s][kvoff], (ds * scale) * qv);
            atomicAdd(&dVs[s][kvoff], p * dov);
            __syncthreads();
        } else {
            if (d == 0) dsrow[M + s - 1] = 0.0f;
        }
    }

    dQ_out[qoff] = dq_acc;
}

// Step B: accumulate base dK0[j, kvh, d] and dV0[j, kvh, d] across all Q heads in the GQA group!
__global__ __launch_bounds__(128)
void k_e3_attn_bwd_dkv0(
    const float* __restrict__ Q,
    const float* __restrict__ P_in,
    const float* __restrict__ dS_in,
    const float* __restrict__ dO_in,
    float* __restrict__ dK0_out, // += accumulated
    float* __restrict__ dV0_out, // += accumulated
    int M, int HQ, int HKV, int D, int step_k, int P_stride)
{
    const int j = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    if (j >= M || kvh >= HKV) return;
    const int d = int(threadIdx.x);
    if (d >= D) return;

    const int gqa = HQ / HKV;
    const float scale = rsqrtf(float(D));
    float dk = 0.0f;
    float dv = 0.0f;
    const int t_start = j + step_k;
    for (int g = 0; g < gqa; ++g) {
        const int qh = kvh * gqa + g;
        for (int t = t_start; t < M; ++t) {
            const size_t p_idx = (size_t(qh) * size_t(M) + size_t(t)) * size_t(P_stride) + size_t(j);
            const size_t qoff  = (size_t(t) * size_t(HQ) + size_t(qh)) * size_t(D) + size_t(d);
            dk = fmaf(dS_in[p_idx], Q[qoff], dk);
            dv = fmaf(P_in[p_idx], dO_in[qoff], dv);
        }
    }
    const size_t kvoff = (size_t(j) * size_t(HKV) + size_t(kvh)) * size_t(D) + size_t(d);
    dK0_out[kvoff] += dk * scale;
    dV0_out[kvoff] += dv;
}

// ---------------- Fused Sparse Top-16 KL + 0.1*Hard-CE Loss & dLogits ----------------

__global__ __launch_bounds__(256)
void k_sparse_kl_ce_fwd_bwd(
    const float* __restrict__ logits,      // [M, V_d]
    const int32_t* __restrict__ tk_d_ids,  // [M, topk] mapped to draft IDs (-1 if OOV)
    const float* __restrict__ tk_vals,     // [M, topk] raw target logits
    float* __restrict__ dlogits,           // [M, V_d]
    float* __restrict__ metrics_out,       // [4]: loss_sum, valid_cnt, top1_hits, top4_hits
    int M, int V_d, int topk,
    int valid_start, int valid_end,
    float loss_weight, float hard_ce_weight)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    float* drow = dlogits + size_t(m) * size_t(V_d);

    if (m < valid_start || m >= valid_end) {
        for (int v = tid; v < V_d; v += 256) drow[v] = 0.0f;
        return;
    }

    const int32_t* ids = tk_d_ids + size_t(m) * size_t(topk);
    const float* vals = tk_vals + size_t(m) * size_t(topk);

    __shared__ float s_p_tgt[16];
    __shared__ int32_t s_id_tgt[16];
    __shared__ float s_t_ent;
    __shared__ int s_has_valid;
    __shared__ int s_top1_id;
    __shared__ float s_red[256];

    if (tid == 0) {
        float tmax = -1e30f;
        int n_ok = 0;
        for (int k = 0; k < topk; ++k) {
            const int32_t id = ids[k];
            s_id_tgt[k] = id;
            if (id >= 0 && id < V_d) {
                ++n_ok;
                if (vals[k] > tmax) tmax = vals[k];
            }
        }
        s_has_valid = (n_ok > 0) ? 1 : 0;
        s_top1_id = (ids[0] >= 0 && ids[0] < V_d) ? ids[0] : -1;
        float tsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (s_id_tgt[k] >= 0 && s_id_tgt[k] < V_d) {
                const float e = expf(vals[k] - tmax);
                s_p_tgt[k] = e;
                tsum += e;
            } else {
                s_p_tgt[k] = 0.0f;
            }
        }
        float ent = 0.0f;
        if (tsum > 0.0f) {
            const float inv = 1.0f / tsum;
            for (int k = 0; k < topk; ++k) {
                s_p_tgt[k] *= inv;
                if (s_p_tgt[k] > 1e-9f) ent -= s_p_tgt[k] * logf(s_p_tgt[k]);
            }
        }
        s_t_ent = ent;
    }
    __syncthreads();

    if (!s_has_valid) {
        for (int v = tid; v < V_d; v += 256) drow[v] = 0.0f;
        return;
    }

    const float* lrow = logits + size_t(m) * size_t(V_d);

    // 1. Find max logit
    float lmax = -1e30f;
    for (int v = tid; v < V_d; v += 256) {
        const float lv = lrow[v];
        if (lv > lmax) lmax = lv;
    }
    s_red[tid] = lmax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float row_max = s_red[0];

    // 2. Sum exp
    float lsum = 0.0f;
    for (int v = tid; v < V_d; v += 256) {
        lsum += expf(lrow[v] - row_max);
    }
    s_red[tid] = lsum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    const float lse = row_max + logf(fmaxf(s_red[0], 1e-12f));

    // 3. Write dlogits = scale * (p_q * (1 + hw_if_top1) - p_tgt)
    const float hw = (s_top1_id >= 0) ? hard_ce_weight : 0.0f;
    const float norm_scale = loss_weight / float(max(1, valid_end - valid_start));
    const float pq_mult = norm_scale * (1.0f + hw);
    for (int v = tid; v < V_d; v += 256) {
        const float pq = expf(lrow[v] - row_max) * inv_sum;
        drow[v] = pq * pq_mult;
    }
    __syncthreads();

    // 4. Subtract sparse teacher targets & compute loss + top1/top4 rank of s_top1_id!
    if (tid == 0) {
        float ce = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int32_t id = s_id_tgt[k];
            if (id >= 0 && id < V_d) {
                const float pt = s_p_tgt[k];
                const float logq = lrow[id] - lse;
                ce -= pt * logq;
                drow[id] -= pt * norm_scale;
            }
        }
        float loss = ce - s_t_ent;
        if (s_top1_id >= 0) {
            drow[s_top1_id] -= hw * norm_scale;
            loss += hw * (lse - lrow[s_top1_id]);
        }
        atomicAdd(&metrics_out[0], loss * loss_weight);
        atomicAdd(&metrics_out[1], 1.0f);
    }
    __syncthreads();

    // Count how many tokens have strictly higher logit than s_top1_id (for exact top1 & top4!)
    if (s_top1_id >= 0) {
        const float t1_l = lrow[s_top1_id];
        int greater = 0;
        for (int v = tid; v < V_d; v += 256) {
            if (lrow[v] > t1_l) ++greater;
        }
        s_red[tid] = float(greater);
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const int rank = int(s_red[0] + 0.5f);
            if (rank == 0) atomicAdd(&metrics_out[2], 1.0f);
            if (rank < 4)  atomicAdd(&metrics_out[3], 1.0f);
        }
    }
}

// ---------------- AdamW & Grad Norm Kernels ----------------

__global__ __launch_bounds__(256)
void k_grad_norm_sq(const float* __restrict__ g, float* __restrict__ out_sq, size_t n) {
    float s = 0.0f;
    for (size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x); i < n; i += size_t(gridDim.x) * 256ULL) {
        const float v = g[i];
        s = fmaf(v, v, s);
    }
    __shared__ float s_red[256];
    const int tid = int(threadIdx.x);
    s_red[tid] = s;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sq, s_red[0]);
}

__global__ __launch_bounds__(256)
void k_adamw_step(
    float* __restrict__ p,
    __nv_bfloat16* __restrict__ p_bf16, // may be nullptr for 1D norms
    float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t n,
    float lr, float beta1, float beta2, float eps,
    float wd, float grad_scale, float inv_bc1, float inv_bc2)
{
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i >= n) return;
    const float gv = g[i] * grad_scale;
    g[i] = 0.0f;
    float mv = beta1 * m[i] + (1.0f - beta1) * gv;
    float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
    m[i] = mv;
    v[i] = vv;
    float pv = p[i];
    pv -= lr * (wd * pv + (mv * inv_bc1) / (sqrtf(vv * inv_bc2) + eps));
    p[i] = pv;
    if (p_bf16) p_bf16[i] = __float2bfloat16(pv);
}

// ---------------- Parameter & Trainer Structures ----------------

struct Param {
    std::string name;
    int rows = 0;
    int cols = 0;
    bool is_2d = false;
    bool decay = true;
    size_t n = 0;
    float* w = nullptr;
    __nv_bfloat16* w_bf16 = nullptr;
    float* dw = nullptr;
    float* m = nullptr;
    float* v = nullptr;
};

struct SeqIndexEntry {
    int file_idx = 0;
    int L = 0;
    size_t offset = 0;
    int weight = 1; // upsampling factor (e.g., 3x for on-policy)
};

class Eagle3Trainer {
public:
    int H = 6656;
    int H_d = 3072;
    int FF_d = 8192;
    int num_layers = 1;
    int HQ = 24;
    int HKV = 6;
    int D = 128;
    int V_d = 32768;
    int V_target = 202048;
    int max_M = 512;
    int K_roll = 5;
    int topk = 16;
    float eps = 1e-5f;
    float rope_theta = 500000.0f;
    float step_decay = 0.8f;
    float hard_ce_w = 0.1f;
    bool use_bf16_gemm = true;

    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;

    // Parameters
    Param p_fc_taps, p_fc_taps_norm;
    Param p_emb_proj, p_enorm, p_gnorm, p_fuse;
    struct LayerParams {
        Param attn_norm, wq, wk, wv, q_norm, k_norm, wo;
        Param ffn_norm, ffn_gate, ffn_up, ffn_down;
    };
    std::vector<LayerParams> layers;
    Param p_out_norm, p_out_proj; // projects H_d -> target H into FROZEN pretrained target output.weight[d2t]!
    std::vector<Param*> all_params;

    // Frozen pretrained target output head (output_norm * logit_scale + output.weight[d2t])
    float* d_tgt_out_norm = nullptr;       // [H] (output_norm * logit_scale)
    float* d_tgt_lm_f32 = nullptr;         // [V_d, H] (only allocated when !use_bf16_gemm for grad-check)
    __nv_bfloat16* d_tgt_lm_bf16 = nullptr;// [V_d, H] (frozen pretrained BF16, ~416 MiB)
    float tgt_eps = 1e-5f;

    float* d_h_proj = nullptr;    // [M, H]
    float* d_h_tgt = nullptr;     // [M, H]
    float* d_h_tgt_inv = nullptr; // [M]
    float* d_tmp_h = nullptr;     // [M, H]
    float* d_dw_part = nullptr;   // [max(M*HQ*D, M*H_d)] zero-atomic norm dw scratch

    // Shared input/tap activations
    int8_t*   d_taps_i8 = nullptr;     // [M, 3, H] (also holds Q4 nibbles [M, 3, H/2] for EAG4!)
    float*    d_taps_sc = nullptr;     // [M, 3] for EAG3
    uint16_t* d_taps_sc_f16 = nullptr; // [M, 3, H/64] for EAG4
    float*    d_taps_norm3 = nullptr;  // [M, 3*H]
    float*   d_emb = nullptr;        // [M, H]
    float*   d_g0_pre = nullptr;     // [M, H_d]
    float*   d_g0_inv = nullptr;     // [M]
    float*   d_g0 = nullptr;         // [M, H_d]
    float*   d_e_proj = nullptr;     // [M, H_d]
    float*   d_enorm_out = nullptr;  // [M, H_d]
    float*   d_enorm_inv = nullptr;  // [M]
    float*   d_d_e_proj = nullptr;   // [M, H_d]
    float*   d_d_enorm_out = nullptr;// [M, H_d]

    // Per-layer per-rollout-step activations
    struct LayerStepActs {
        float* x_in = nullptr;       // [M, H_d] (for l=0: output of fuse; for l>0: previous layer's x_out)
        float* h_attn = nullptr;     // [M, H_d]
        float* attn_inv = nullptr;   // [M]
        float* q_pre = nullptr;      // [M, HQ*D]
        float* k_pre = nullptr;      // [M, HKV*D]
        float* q = nullptr;          // [M, HQ*D]
        float* k = nullptr;          // [M, HKV*D]
        float* v = nullptr;          // [M, HKV*D]
        float* q_inv = nullptr;      // [M*HQ]
        float* k_inv = nullptr;      // [M*HKV]
        float* P = nullptr;          // [HQ, M, M+K_roll]
        float* attn_out = nullptr;   // [M, HQ*D]
        float* x_mid = nullptr;      // [M, H_d]
        float* h_ffn = nullptr;      // [M, H_d]
        float* ffn_inv = nullptr;    // [M]
        float* gate = nullptr;       // [M, FF_d]
        float* up = nullptr;         // [M, FF_d]
        float* swiglu = nullptr;     // [M, FF_d]
        float* x_out = nullptr;      // [M, H_d]
        // Accumulated grads into K_s / V_s from future rollout steps
        float* dk_acc = nullptr;     // [M, HKV*D]
        float* dv_acc = nullptr;     // [M, HKV*D]
    };

    // Per-rollout-step activations (0..K_roll-1)
    struct StepActs {
        float* g_in = nullptr;
        float* gnorm_out = nullptr;
        float* gnorm_inv = nullptr;
        float* cat2 = nullptr;       // [M, 2*H_d]
        std::vector<LayerStepActs> ly; // [num_layers]
        float* g_out = nullptr;      // alias to ly[num_layers - 1].x_out
        float* out_n = nullptr;      // [M, H_d]
        float* out_inv = nullptr;    // [M]
    };
    std::vector<StepActs> st;

    // Per-layer pointer arrays on device for Ks / Vs / dKs / dVs ([num_layers] vectors of device float**)
    std::vector<float**> d_Ks_ptrs;
    std::vector<float**> d_Vs_ptrs;
    std::vector<float**> d_dKs_ptrs;
    std::vector<float**> d_dVs_ptrs;

    // Shared backward scratch
    float* d_logits = nullptr;   // [M, V_d]
    float* d_dlogits = nullptr;  // [M, V_d]
    float* d_dS = nullptr;       // [HQ, M, M+K_roll]
    float* d_dg_cur = nullptr;   // [M, H_d]
    float* d_dg_next = nullptr;  // [M, H_d]
    float* d_tmp_hd1 = nullptr;  // [M, H_d]
    float* d_tmp_hd2 = nullptr;  // [M, H_d]
    float* d_tmp_cat2 = nullptr; // [M, 2*H_d]
    float* d_tmp_ff1 = nullptr;  // [M, FF_d]
    float* d_tmp_ff2 = nullptr;  // [M, FF_d]
    float* d_tmp_q = nullptr;    // [M, HQ*D] (dO)
    float* d_tmp_q2 = nullptr;   // [M, HQ*D] (dQ)
    float* d_tmp_k = nullptr;    // [M, HKV*D]
    float* d_tmp_3h = nullptr;   // [M, 3*H]
    __nv_bfloat16* d_bf16_a = nullptr; // scratch for BF16 conversion
    __nv_bfloat16* d_bf16_b = nullptr;
    __nv_bfloat16* d_bf16_c = nullptr; // BF16 GEMM output scratch (fast WMMA Tensile path on RDNA3!)

    int32_t* d_tk_d_ids = nullptr; // [M, topk]
    float*   d_tk_vals = nullptr;  // [M, topk]
    float*   d_metrics = nullptr;  // [4]
    float*   d_gnorm_sq = nullptr; // [1]

    static float* alloc_f32(size_t n) {
        float* p = nullptr;
        E3_CHECK(cudaMalloc(&p, n * sizeof(float)));
        E3_CHECK(cudaMemset(p, 0, n * sizeof(float)));
        return p;
    }

    void init_param(Param& p, const std::string& name, int rows, int cols, bool is_2d, bool decay,
                    std::mt19937& rng, float init_std) {
        p.name = name; p.rows = rows; p.cols = cols; p.is_2d = is_2d; p.decay = decay;
        p.n = is_2d ? size_t(rows) * size_t(cols) : size_t(rows);
        p.w = alloc_f32(p.n);
        p.dw = alloc_f32(p.n);
        p.m = alloc_f32(p.n);
        p.v = alloc_f32(p.n);
        std::vector<float> h(p.n);
        if (!is_2d) {
            std::fill(h.begin(), h.end(), 1.0f);
        } else {
            std::normal_distribution<float> dist(0.0f, init_std);
            for (size_t i = 0; i < p.n; ++i) h[i] = dist(rng);
        }
        E3_CHECK(cudaMemcpy(p.w, h.data(), p.n * sizeof(float), cudaMemcpyHostToDevice));
        if (is_2d) {
            E3_CHECK(cudaMalloc(&p.w_bf16, p.n * sizeof(__nv_bfloat16)));
            k_f32_to_bf16<<<(p.n + 255) / 256, 256, 0, stream>>>(p.w, p.w_bf16, p.n);
        }
        all_params.push_back(&p);
    }

    void init(int seed = 42) {
        E3_CHECK(cudaStreamCreate(&stream));
        E3_BLAS_CHECK(cublasCreate(&blas));
        E3_BLAS_CHECK(cublasSetStream(blas, stream));

        std::mt19937 rng(seed);
        const float std_def = 0.02f;
        const float std_res = 0.02f / std::sqrt(2.0f * float(std::max(1, num_layers)));
        const int QD = HQ * D;
        const int KVD = HKV * D;

        layers.resize(size_t(num_layers));
        init_param(p_fc_taps,      "fc_taps.weight",          H_d, 3 * H,   true,  true,  rng, std_def);
        init_param(p_fc_taps_norm, "fc_taps_norm.weight",     H_d, 1,       false, false, rng, 0.0f);
        init_param(p_emb_proj,     "emb_proj.weight",         H_d, H,       true,  true,  rng, std_def);
        init_param(p_enorm,        "enorm.weight",            H_d, 1,       false, false, rng, 0.0f);
        init_param(p_gnorm,        "gnorm.weight",            H_d, 1,       false, false, rng, 0.0f);
        init_param(p_fuse,         "fuse.weight",             H_d, 2 * H_d, true,  true,  rng, std_def);
        for (int l = 0; l < num_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            auto& lp = layers[size_t(l)];
            init_param(lp.attn_norm, pre + "attn_norm.weight",  H_d, 1,    false, false, rng, 0.0f);
            init_param(lp.wq,        pre + "attn_q.weight",     QD,  H_d,  true,  true,  rng, std_def);
            init_param(lp.wk,        pre + "attn_k.weight",     KVD, H_d,  true,  true,  rng, std_def);
            init_param(lp.wv,        pre + "attn_v.weight",     KVD, H_d,  true,  true,  rng, std_def);
            init_param(lp.q_norm,    pre + "attn_q_norm.weight",D,   1,    false, false, rng, 0.0f);
            init_param(lp.k_norm,    pre + "attn_k_norm.weight",D,   1,    false, false, rng, 0.0f);
            init_param(lp.wo,        pre + "attn_output.weight",H_d, QD,   true,  true,  rng, std_res);
            init_param(lp.ffn_norm,  pre + "ffn_norm.weight",   H_d, 1,    false, false, rng, 0.0f);
            init_param(lp.ffn_gate,  pre + "ffn_gate.weight",   FF_d,H_d,  true,  true,  rng, std_def);
            init_param(lp.ffn_up,    pre + "ffn_up.weight",     FF_d,H_d,  true,  true,  rng, std_def);
            init_param(lp.ffn_down,  pre + "ffn_down.weight",   H_d, FF_d, true,  true,  rng, std_res);
        }
        init_param(p_out_norm,     "out_norm.weight",         H_d, 1,       false, false, rng, 0.0f);
        init_param(p_out_proj,     "out_proj.weight",         H,   H_d,     true,  true,  rng, std_def);

        // Allocate frozen target head buffers (populated via set_frozen_target_head)
        d_tgt_out_norm = alloc_f32(size_t(H));
        if (use_bf16_gemm) {
            E3_CHECK(cudaMalloc(&d_tgt_lm_bf16, size_t(V_d) * size_t(H) * sizeof(__nv_bfloat16)));
        } else {
            d_tgt_lm_f32 = alloc_f32(size_t(V_d) * size_t(H));
        }
        d_h_proj = alloc_f32(size_t(max_M) * size_t(H));
        d_h_tgt = alloc_f32(size_t(max_M) * size_t(H));
        d_h_tgt_inv = alloc_f32(size_t(max_M));
        d_tmp_h = alloc_f32(size_t(max_M) * size_t(H));
        d_dw_part = alloc_f32(std::max(size_t(max_M) * size_t(HQ) * size_t(D), size_t(max_M) * size_t(H_d)));

        // Allocate activation buffers
        E3_CHECK(cudaMalloc(&d_taps_i8, size_t(max_M) * 3ULL * size_t(H)));
        d_taps_sc = alloc_f32(size_t(max_M) * 3ULL);
        E3_CHECK(cudaMalloc(&d_taps_sc_f16, size_t(max_M) * 3ULL * size_t((H + 63) / 64) * sizeof(uint16_t)));
        d_taps_norm3 = alloc_f32(size_t(max_M) * size_t(3 * H));
        d_emb = alloc_f32(size_t(max_M) * size_t(H));
        d_g0_pre = alloc_f32(size_t(max_M) * size_t(H_d));
        d_g0_inv = alloc_f32(size_t(max_M));
        d_g0 = alloc_f32(size_t(max_M) * size_t(H_d));
        d_e_proj = alloc_f32(size_t(max_M) * size_t(H_d));
        d_enorm_out = alloc_f32(size_t(max_M) * size_t(H_d));
        d_enorm_inv = alloc_f32(size_t(max_M));
        d_d_e_proj = alloc_f32(size_t(max_M) * size_t(H_d));
        d_d_enorm_out = alloc_f32(size_t(max_M) * size_t(H_d));

        const int P_max = max_M + K_roll;
        st.resize(size_t(K_roll));
        for (int k = 0; k < K_roll; ++k) {
            auto& s = st[size_t(k)];
            s.g_in = alloc_f32(size_t(max_M) * size_t(H_d));
            s.gnorm_out = alloc_f32(size_t(max_M) * size_t(H_d));
            s.gnorm_inv = alloc_f32(size_t(max_M));
            s.cat2 = alloc_f32(size_t(max_M) * size_t(2 * H_d));
            s.ly.resize(size_t(num_layers));
            for (int l = 0; l < num_layers; ++l) {
                auto& ls = s.ly[size_t(l)];
                ls.x_in = (l == 0) ? alloc_f32(size_t(max_M) * size_t(H_d)) : s.ly[size_t(l - 1)].x_out;
                ls.h_attn = alloc_f32(size_t(max_M) * size_t(H_d));
                ls.attn_inv = alloc_f32(size_t(max_M));
                ls.q_pre = alloc_f32(size_t(max_M) * size_t(QD));
                ls.k_pre = alloc_f32(size_t(max_M) * size_t(KVD));
                ls.q = alloc_f32(size_t(max_M) * size_t(QD));
                ls.k = alloc_f32(size_t(max_M) * size_t(KVD));
                ls.v = alloc_f32(size_t(max_M) * size_t(KVD));
                ls.q_inv = alloc_f32(size_t(max_M) * size_t(HQ));
                ls.k_inv = alloc_f32(size_t(max_M) * size_t(HKV));
                ls.P = alloc_f32(size_t(HQ) * size_t(max_M) * size_t(P_max));
                ls.attn_out = alloc_f32(size_t(max_M) * size_t(QD));
                ls.x_mid = alloc_f32(size_t(max_M) * size_t(H_d));
                ls.h_ffn = alloc_f32(size_t(max_M) * size_t(H_d));
                ls.ffn_inv = alloc_f32(size_t(max_M));
                ls.gate = alloc_f32(size_t(max_M) * size_t(FF_d));
                ls.up = alloc_f32(size_t(max_M) * size_t(FF_d));
                ls.swiglu = alloc_f32(size_t(max_M) * size_t(FF_d));
                ls.x_out = alloc_f32(size_t(max_M) * size_t(H_d));
                ls.dk_acc = alloc_f32(size_t(max_M) * size_t(KVD));
                ls.dv_acc = alloc_f32(size_t(max_M) * size_t(KVD));
            }
            s.g_out = s.ly[size_t(num_layers - 1)].x_out;
            s.out_n = alloc_f32(size_t(max_M) * size_t(H_d));
            s.out_inv = alloc_f32(size_t(max_M));
        }
        d_Ks_ptrs.resize(size_t(num_layers), nullptr);
        d_Vs_ptrs.resize(size_t(num_layers), nullptr);
        d_dKs_ptrs.resize(size_t(num_layers), nullptr);
        d_dVs_ptrs.resize(size_t(num_layers), nullptr);
        for (int l = 0; l < num_layers; ++l) {
            std::vector<float*> h_Ks(static_cast<size_t>(K_roll)), h_Vs(static_cast<size_t>(K_roll)),
                                h_dKs(static_cast<size_t>(K_roll)), h_dVs(static_cast<size_t>(K_roll));
            for (int k = 0; k < K_roll; ++k) {
                h_Ks[size_t(k)]  = st[size_t(k)].ly[size_t(l)].k;
                h_Vs[size_t(k)]  = st[size_t(k)].ly[size_t(l)].v;
                h_dKs[size_t(k)] = st[size_t(k)].ly[size_t(l)].dk_acc;
                h_dVs[size_t(k)] = st[size_t(k)].ly[size_t(l)].dv_acc;
            }
            E3_CHECK(cudaMalloc(&d_Ks_ptrs[size_t(l)], size_t(K_roll) * sizeof(float*)));
            E3_CHECK(cudaMalloc(&d_Vs_ptrs[size_t(l)], size_t(K_roll) * sizeof(float*)));
            E3_CHECK(cudaMalloc(&d_dKs_ptrs[size_t(l)], size_t(K_roll) * sizeof(float*)));
            E3_CHECK(cudaMalloc(&d_dVs_ptrs[size_t(l)], size_t(K_roll) * sizeof(float*)));
            E3_CHECK(cudaMemcpy(d_Ks_ptrs[size_t(l)], h_Ks.data(), size_t(K_roll) * sizeof(float*), cudaMemcpyHostToDevice));
            E3_CHECK(cudaMemcpy(d_Vs_ptrs[size_t(l)], h_Vs.data(), size_t(K_roll) * sizeof(float*), cudaMemcpyHostToDevice));
            E3_CHECK(cudaMemcpy(d_dKs_ptrs[size_t(l)], h_dKs.data(), size_t(K_roll) * sizeof(float*), cudaMemcpyHostToDevice));
            E3_CHECK(cudaMemcpy(d_dVs_ptrs[size_t(l)], h_dVs.data(), size_t(K_roll) * sizeof(float*), cudaMemcpyHostToDevice));
        }

        d_logits = alloc_f32(size_t(max_M) * size_t(V_d));
        d_dlogits = alloc_f32(size_t(max_M) * size_t(V_d));
        d_dS = alloc_f32(size_t(HQ) * size_t(max_M) * size_t(P_max));
        d_dg_cur = alloc_f32(size_t(max_M) * size_t(H_d));
        d_dg_next = alloc_f32(size_t(max_M) * size_t(H_d));
        d_tmp_hd1 = alloc_f32(size_t(max_M) * size_t(H_d));
        d_tmp_hd2 = alloc_f32(size_t(max_M) * size_t(H_d));
        d_tmp_cat2 = alloc_f32(size_t(max_M) * size_t(2 * H_d));
        d_tmp_ff1 = alloc_f32(size_t(max_M) * size_t(FF_d));
        d_tmp_ff2 = alloc_f32(size_t(max_M) * size_t(FF_d));
        d_tmp_q = alloc_f32(size_t(max_M) * size_t(QD));
        d_tmp_q2 = alloc_f32(size_t(max_M) * size_t(QD));
        d_tmp_k = alloc_f32(size_t(max_M) * size_t(KVD));
        d_tmp_3h = alloc_f32(size_t(max_M) * size_t(3 * H));

        const size_t max_bf16 = std::max({
            size_t(max_M) * size_t(V_d),
            size_t(max_M) * size_t(3 * H),
            size_t(max_M) * size_t(FF_d),
            size_t(H_d) * size_t(3 * H),
            size_t(H_d) * size_t(FF_d)
        });
        E3_CHECK(cudaMalloc(&d_bf16_a, max_bf16 * sizeof(__nv_bfloat16)));
        E3_CHECK(cudaMalloc(&d_bf16_b, max_bf16 * sizeof(__nv_bfloat16)));
        E3_CHECK(cudaMalloc(&d_bf16_c, max_bf16 * sizeof(__nv_bfloat16)));

        E3_CHECK(cudaMalloc(&d_tk_d_ids, size_t(max_M) * size_t(topk) * sizeof(int32_t)));
        d_tk_vals = alloc_f32(size_t(max_M) * size_t(topk));
        d_metrics = alloc_f32(size_t(K_roll) * 4ULL);
        d_gnorm_sq = alloc_f32(1);
        E3_CHECK(cudaStreamSynchronize(stream));
    }

    void set_frozen_target_head(const std::vector<float>& h_out_norm_scaled, const std::vector<float>& h_lm_f32) {
        E3_CHECK(cudaMemcpy(d_tgt_out_norm, h_out_norm_scaled.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        if (use_bf16_gemm) {
            std::vector<__nv_bfloat16> h_bf(h_lm_f32.size());
            for (size_t i = 0; i < h_lm_f32.size(); ++i) h_bf[i] = __float2bfloat16(h_lm_f32[i]);
            E3_CHECK(cudaMemcpy(d_tgt_lm_bf16, h_bf.data(), h_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        } else {
            E3_CHECK(cudaMemcpy(d_tgt_lm_f32, h_lm_f32.data(), h_lm_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    // Frozen lm_head forward: logits[M, V_d] = X[M, H] @ W_tgt[V_d, H]^T
    void frozen_lm_fwd(const float* X, float* Y, int M) {
        const float one = 1.0f, zero = 0.0f;
        if (use_bf16_gemm) {
            const size_t nx = size_t(M) * size_t(H);
            const size_t ny = size_t(M) * size_t(V_d);
            k_f32_to_bf16<<<(nx + 255) / 256, 256, 0, stream>>>(X, d_bf16_a, nx);
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, V_d, M, H, &one,
                d_tgt_lm_bf16, CUDA_R_16BF, H, d_bf16_a, CUDA_R_16BF, H,
                &zero, d_bf16_c, CUDA_R_16BF, V_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_bf16_to_f32<<<(ny + 255) / 256, 256, 0, stream>>>(d_bf16_c, Y, ny);
        } else {
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, V_d, M, H, &one,
                d_tgt_lm_f32, CUDA_R_32F, H, X, CUDA_R_32F, H,
                &zero, Y, CUDA_R_32F, V_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    // Frozen lm_head backward (dX ONLY — ZERO dW GEMM!): dX[M, H] = dY[M, V_d] @ W_tgt[V_d, H]
    void frozen_lm_bwd_dx(const float* dY, float* dX, int M) {
        const float one = 1.0f, zero = 0.0f;
        if (use_bf16_gemm) {
            const size_t ny = size_t(M) * size_t(V_d);
            const size_t nx = size_t(M) * size_t(H);
            k_f32_to_bf16<<<(ny + 255) / 256, 256, 0, stream>>>(dY, d_bf16_b, ny);
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_N, H, M, V_d, &one,
                d_tgt_lm_bf16, CUDA_R_16BF, H, d_bf16_b, CUDA_R_16BF, V_d,
                &zero, d_bf16_c, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_bf16_to_f32<<<(nx + 255) / 256, 256, 0, stream>>>(d_bf16_c, dX, nx);
        } else {
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_N, H, M, V_d, &one,
                d_tgt_lm_f32, CUDA_R_32F, H, dY, CUDA_R_32F, V_d,
                &zero, dX, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void rmsnorm_bwd_reduce(const float* x, const float* w, const float* dy, const float* inv,
                            float* dx, float* dw, int M, int dim, bool add_dx) {
        k_rmsnorm_bwd<<<M, 256, 0, stream>>>(x, w, dy, inv, dx, dw ? d_dw_part : nullptr, M, dim, add_dx);
        if (dw) {
            k_reduce_rows_add<<<(dim + 255) / 256, 256, 0, stream>>>(d_dw_part, dw, M, dim);
        }
    }

    void head_rmsnorm_rope_bwd_reduce(const float* x, const float* w, const float* dy, const float* inv,
                                      float* dx, float* dw, int M, int NH) {
        k_head_rmsnorm_rope_bwd<<<M * NH, D, 0, stream>>>(x, w, dy, inv, dx, d_dw_part, M, NH, D, rope_theta);
        k_reduce_rows_add<<<(D + 255) / 256, 256, 0, stream>>>(d_dw_part, dw, M * NH, D);
    }

    // Y[M, N] = X[M, K] @ W[N, K]^T
    void linear_fwd(const Param& p, const float* X, float* Y, int M, int N, int K) {
        const float one = 1.0f, zero = 0.0f;
        if (use_bf16_gemm) {
            const size_t nx = size_t(M) * size_t(K);
            const size_t ny = size_t(M) * size_t(N);
            k_f32_to_bf16<<<(nx + 255) / 256, 256, 0, stream>>>(X, d_bf16_a, nx);
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                p.w_bf16, CUDA_R_16BF, K, d_bf16_a, CUDA_R_16BF, K,
                &zero, d_bf16_c, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_bf16_to_f32<<<(ny + 255) / 256, 256, 0, stream>>>(d_bf16_c, Y, ny);
        } else {
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                p.w, CUDA_R_32F, K, X, CUDA_R_32F, K,
                &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    // dX[M, K] (+)= dY[M, N] @ W[N, K], dW[N, K] += dY[M, N]^T @ X[M, K]
    void linear_bwd(Param& p, const float* X, const float* dY, float* dX, int M, int N, int K, bool add_dx = false) {
        const float one = 1.0f, zero = 0.0f, beta_dx = add_dx ? 1.0f : 0.0f;
        if (use_bf16_gemm) {
            const size_t nx = size_t(M) * size_t(K);
            const size_t ny = size_t(M) * size_t(N);
            const size_t nw = size_t(N) * size_t(K);
            k_f32_to_bf16<<<(nx + 255) / 256, 256, 0, stream>>>(X, d_bf16_a, nx);
            k_f32_to_bf16<<<(ny + 255) / 256, 256, 0, stream>>>(dY, d_bf16_b, ny);
            if (dX) {
                E3_BLAS_CHECK(cublasGemmEx(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &one,
                    p.w_bf16, CUDA_R_16BF, K, d_bf16_b, CUDA_R_16BF, N,
                    &zero, d_bf16_c, CUDA_R_16BF, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (add_dx) k_bf16_add_to_f32<<<(nx + 255) / 256, 256, 0, stream>>>(d_bf16_c, dX, nx);
                else        k_bf16_to_f32<<<(nx + 255) / 256, 256, 0, stream>>>(d_bf16_c, dX, nx);
            }
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &one,
                d_bf16_a, CUDA_R_16BF, K, d_bf16_b, CUDA_R_16BF, N,
                &zero, d_bf16_c, CUDA_R_16BF, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_bf16_add_to_f32<<<(nw + 255) / 256, 256, 0, stream>>>(d_bf16_c, p.dw, nw);
        } else {
            if (dX) {
                E3_BLAS_CHECK(cublasGemmEx(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &one,
                    p.w, CUDA_R_32F, K, dY, CUDA_R_32F, N,
                    &beta_dx, dX, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            E3_BLAS_CHECK(cublasGemmEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &one,
                X, CUDA_R_32F, K, dY, CUDA_R_32F, N,
                &one, p.dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void zero_grads() {
        for (Param* p : all_params) {
            E3_CHECK(cudaMemsetAsync(p->dw, 0, p->n * sizeof(float), stream));
        }
    }

    // Run full forward (+ optional backward) on 1 sequence of length M (= L - 1).
    // Returns {loss, top1_acc[0..K-1], top4_acc[0..K-1]}
    struct StepResult {
        float loss = 0.0f;
        std::vector<float> top1;
        std::vector<float> top4;
    };

    StepResult forward_backward_seq(
        int M,
        const int8_t* h_taps_i8,   // [M, 3, H] (EAG3) or [M, 3, H/2] uint8 nibbles (EAG4)
        const float*  h_taps_sc,   // [M, 3] (EAG3)
        const float*  h_emb,       // [M, H] already weightless RMSNormed
        const int32_t* h_tk_d_ids, // [M, topk] (targets for t+1 -> predicting ids[t+2])
        const float*  h_tk_vals,   // [M, topk]
        bool do_backward,
        bool is_q4 = false,
        const uint16_t* h_taps_sc_f16 = nullptr)
    {
        const int QD = HQ * D;
        const int KVD = HKV * D;
        const int valid_end = M - 1; // pos t in [k .. M-2]

        if (is_q4) {
            E3_CHECK(cudaMemcpyAsync(d_taps_i8, h_taps_i8, size_t(M) * 3ULL * size_t(H >> 1), cudaMemcpyHostToDevice, stream));
            E3_CHECK(cudaMemcpyAsync(d_taps_sc_f16, h_taps_sc_f16,
                                     size_t(M) * 3ULL * size_t(H >> 6) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        } else {
            E3_CHECK(cudaMemcpyAsync(d_taps_i8, h_taps_i8, size_t(M) * 3ULL * size_t(H), cudaMemcpyHostToDevice, stream));
            E3_CHECK(cudaMemcpyAsync(d_taps_sc, h_taps_sc, size_t(M) * 3ULL * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        E3_CHECK(cudaMemcpyAsync(d_emb, h_emb, size_t(M) * size_t(H) * sizeof(float), cudaMemcpyHostToDevice, stream));
        E3_CHECK(cudaMemcpyAsync(d_tk_d_ids, h_tk_d_ids, size_t(M) * size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        E3_CHECK(cudaMemcpyAsync(d_tk_vals, h_tk_vals, size_t(M) * size_t(topk) * sizeof(float), cudaMemcpyHostToDevice, stream));

        // 1. Tap fusion & embedding projection
        if (is_q4) {
            k_dequant_norm_taps3_q4<<<M * 3, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(d_taps_i8), d_taps_sc_f16, d_taps_norm3, M, H, eps);
        } else {
            k_dequant_norm_taps3<<<M * 3, 256, 0, stream>>>(d_taps_i8, d_taps_sc, d_taps_norm3, M, H, eps);
        }
        linear_fwd(p_fc_taps, d_taps_norm3, d_g0_pre, M, H_d, 3 * H);
        k_rmsnorm_fwd<<<M, 256, 0, stream>>>(d_g0_pre, p_fc_taps_norm.w, d_g0, d_g0_inv, M, H_d, eps);

        linear_fwd(p_emb_proj, d_emb, d_e_proj, M, H_d, H);
        k_rmsnorm_fwd<<<M, 256, 0, stream>>>(d_e_proj, p_enorm.w, d_enorm_out, d_enorm_inv, M, H_d, eps);

        // Compute normalized rollout weights
        std::vector<float> sw(static_cast<size_t>(K_roll));
        float wsum = 0.0f;
        for (int k = 0; k < K_roll; ++k) { sw[size_t(k)] = std::pow(step_decay, float(k)); wsum += sw[size_t(k)]; }
        for (int k = 0; k < K_roll; ++k) sw[size_t(k)] /= wsum;

        // 2. Forward rollout k = 0 .. K_roll-1 across all `num_layers` transformer blocks
        for (int k = 0; k < K_roll; ++k) {
            auto& s = st[size_t(k)];
            if (k == 0) {
                E3_CHECK(cudaMemcpyAsync(s.g_in, d_g0, size_t(M) * size_t(H_d) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else {
                k_shift_right1<<<M, 256, 0, stream>>>(st[size_t(k - 1)].g_out, s.g_in, M, H_d);
            }
            k_rmsnorm_fwd<<<M, 256, 0, stream>>>(s.g_in, p_gnorm.w, s.gnorm_out, s.gnorm_inv, M, H_d, eps);
            k_concat2<<<M, 256, 0, stream>>>(d_enorm_out, s.gnorm_out, s.cat2, M, H_d);
            linear_fwd(p_fuse, s.cat2, s.ly[0].x_in, M, H_d, 2 * H_d);

            const int P_stride = M + k;
            for (int l = 0; l < num_layers; ++l) {
                const auto& lp = layers[size_t(l)];
                auto& ls = s.ly[size_t(l)];
                k_rmsnorm_fwd<<<M, 256, 0, stream>>>(ls.x_in, lp.attn_norm.w, ls.h_attn, ls.attn_inv, M, H_d, eps);
                linear_fwd(lp.wq, ls.h_attn, ls.q_pre, M, QD, H_d);
                linear_fwd(lp.wk, ls.h_attn, ls.k_pre, M, KVD, H_d);
                linear_fwd(lp.wv, ls.h_attn, ls.v, M, KVD, H_d);

                k_head_rmsnorm_rope_fwd<<<M * HQ, D, 0, stream>>>(ls.q_pre, lp.q_norm.w, ls.q, ls.q_inv, M, HQ, D, eps, rope_theta);
                k_head_rmsnorm_rope_fwd<<<M * HKV, D, 0, stream>>>(ls.k_pre, lp.k_norm.w, ls.k, ls.k_inv, M, HKV, D, eps, rope_theta);

                if (D == 128) {
                    const int w = M * HQ;
                    k_e3_attn_fwd_d128<<<(w + 3) / 4, 128, 0, stream>>>(
                        ls.q, st[0].ly[size_t(l)].k, st[0].ly[size_t(l)].v,
                        d_Ks_ptrs[size_t(l)], d_Vs_ptrs[size_t(l)], ls.P, ls.attn_out, M, HQ, HKV, k, P_stride);
                } else {
                    k_e3_attn_fwd<<<dim3(M, HQ), D, 0, stream>>>(
                        ls.q, st[0].ly[size_t(l)].k, st[0].ly[size_t(l)].v,
                        d_Ks_ptrs[size_t(l)], d_Vs_ptrs[size_t(l)], ls.P, ls.attn_out, M, HQ, HKV, D, k, P_stride);
                }

                linear_fwd(lp.wo, ls.attn_out, d_tmp_hd1, M, H_d, QD);
                k_add2<<<(size_t(M) * H_d + 255) / 256, 256, 0, stream>>>(ls.x_in, d_tmp_hd1, ls.x_mid, size_t(M) * H_d);

                k_rmsnorm_fwd<<<M, 256, 0, stream>>>(ls.x_mid, lp.ffn_norm.w, ls.h_ffn, ls.ffn_inv, M, H_d, eps);
                linear_fwd(lp.ffn_gate, ls.h_ffn, ls.gate, M, FF_d, H_d);
                linear_fwd(lp.ffn_up, ls.h_ffn, ls.up, M, FF_d, H_d);
                k_swiglu_fwd<<<(size_t(M) * FF_d + 255) / 256, 256, 0, stream>>>(ls.gate, ls.up, ls.swiglu, size_t(M) * FF_d);
                linear_fwd(lp.ffn_down, ls.swiglu, d_tmp_hd1, M, H_d, FF_d);
                k_add2<<<(size_t(M) * H_d + 255) / 256, 256, 0, stream>>>(ls.x_mid, d_tmp_hd1, ls.x_out, size_t(M) * H_d);
            }

            k_rmsnorm_fwd<<<M, 256, 0, stream>>>(s.g_out, p_out_norm.w, s.out_n, s.out_inv, M, H_d, eps);
        }

        // 3. Loss + Reverse Rollout Backward k = K_roll-1 .. 0
        StepResult res;
        res.top1.resize(size_t(K_roll), 0.0f);
        res.top4.resize(size_t(K_roll), 0.0f);

        if (do_backward) {
            E3_CHECK(cudaMemsetAsync(d_dg_cur, 0, size_t(M) * size_t(H_d) * sizeof(float), stream));
            E3_CHECK(cudaMemsetAsync(d_d_enorm_out, 0, size_t(M) * size_t(H_d) * sizeof(float), stream));
            for (int k = 0; k < K_roll; ++k) {
                for (int l = 0; l < num_layers; ++l) {
                    E3_CHECK(cudaMemsetAsync(st[size_t(k)].ly[size_t(l)].dk_acc, 0, size_t(M) * size_t(KVD) * sizeof(float), stream));
                    E3_CHECK(cudaMemsetAsync(st[size_t(k)].ly[size_t(l)].dv_acc, 0, size_t(M) * size_t(KVD) * sizeof(float), stream));
                }
            }
        }

        E3_CHECK(cudaMemsetAsync(d_metrics, 0, size_t(K_roll) * 4ULL * sizeof(float), stream));

        for (int k = K_roll - 1; k >= 0; --k) {
            auto& s = st[size_t(k)];
            // Project H_d -> target H -> frozen target out_norm*logit_scale -> frozen target output.weight[d2t]
            linear_fwd(p_out_proj, s.out_n, d_h_proj, M, H, H_d);
            k_rmsnorm_fwd<<<M, 256, 0, stream>>>(d_h_proj, d_tgt_out_norm, d_h_tgt, d_h_tgt_inv, M, H, tgt_eps);
            frozen_lm_fwd(d_h_tgt, d_logits, M);

            k_sparse_kl_ce_fwd_bwd<<<M, 256, 0, stream>>>(
                d_logits, d_tk_d_ids, d_tk_vals, d_dlogits, d_metrics + size_t(k) * 4ULL,
                M, V_d, topk, k, valid_end, sw[size_t(k)], hard_ce_w);

            if (!do_backward) continue;

            // Backprop frozen target lm_head (dX only!) -> frozen out_norm -> trainable out_proj -> out_norm
            frozen_lm_bwd_dx(d_dlogits, d_h_tgt, M);
            rmsnorm_bwd_reduce(d_h_proj, d_tgt_out_norm, d_h_tgt, d_h_tgt_inv, d_tmp_h, nullptr, M, H, false);
            linear_bwd(p_out_proj, s.out_n, d_tmp_h, d_tmp_hd1, M, H, H_d, false);
            rmsnorm_bwd_reduce(s.g_out, p_out_norm.w, d_tmp_hd1, s.out_inv, d_dg_cur, p_out_norm.dw, M, H_d, true);

            const int P_stride = M + k;
            for (int l = num_layers - 1; l >= 0; --l) {
                auto& lp = layers[size_t(l)];
                auto& ls = s.ly[size_t(l)];

                // Backprop FFN residual: x_out = x_mid + ffn_down(swiglu(gate, up))
                linear_bwd(lp.ffn_down, ls.swiglu, d_dg_cur, d_tmp_ff1, M, H_d, FF_d, false);
                k_swiglu_bwd<<<(size_t(M) * FF_d + 255) / 256, 256, 0, stream>>>(ls.gate, ls.up, d_tmp_ff1, d_tmp_ff2, d_tmp_ff1, size_t(M) * FF_d);
                linear_bwd(lp.ffn_gate, ls.h_ffn, d_tmp_ff2, d_tmp_hd1, M, FF_d, H_d, false);
                linear_bwd(lp.ffn_up, ls.h_ffn, d_tmp_ff1, d_tmp_hd1, M, FF_d, H_d, true);
                rmsnorm_bwd_reduce(ls.x_mid, lp.ffn_norm.w, d_tmp_hd1, ls.ffn_inv, d_dg_cur, lp.ffn_norm.dw, M, H_d, true);

                // Backprop Attn residual: x_mid = x_in + wo(attn_out)
                linear_bwd(lp.wo, ls.attn_out, d_dg_cur, d_tmp_q, M, H_d, QD, false);
                if (D == 128) {
                    const int wq_tot = M * HQ;
                    const int wkv_tot = M * HKV;
                    k_e3_attn_bwd_dq_ds_d128<<<(wq_tot + 3) / 4, 128, 0, stream>>>(
                        ls.q, st[0].ly[size_t(l)].k, st[0].ly[size_t(l)].v,
                        d_Ks_ptrs[size_t(l)], d_Vs_ptrs[size_t(l)], ls.P, ls.attn_out, d_tmp_q,
                        d_dS, d_tmp_q2, d_dKs_ptrs[size_t(l)], d_dVs_ptrs[size_t(l)], M, HQ, HKV, k, P_stride);
                    k_e3_attn_bwd_dkv0_d128<<<(wkv_tot + 3) / 4, 128, 0, stream>>>(
                        ls.q, ls.P, d_dS, d_tmp_q, st[0].ly[size_t(l)].dk_acc, st[0].ly[size_t(l)].dv_acc, M, HQ, HKV, k, P_stride);
                } else {
                    k_e3_attn_bwd_dq_ds<<<dim3(M, HQ), D, 0, stream>>>(
                        ls.q, st[0].ly[size_t(l)].k, st[0].ly[size_t(l)].v,
                        d_Ks_ptrs[size_t(l)], d_Vs_ptrs[size_t(l)], ls.P, ls.attn_out, d_tmp_q,
                        d_dS, d_tmp_q2, d_dKs_ptrs[size_t(l)], d_dVs_ptrs[size_t(l)], M, HQ, HKV, D, k, P_stride);
                    k_e3_attn_bwd_dkv0<<<dim3(M, HKV), D, 0, stream>>>(
                        ls.q, ls.P, d_dS, d_tmp_q, st[0].ly[size_t(l)].dk_acc, st[0].ly[size_t(l)].dv_acc, M, HQ, HKV, D, k, P_stride);
                }

                // Backprop Q & K norm + RoPE (zero-atomic!)
                head_rmsnorm_rope_bwd_reduce(ls.q_pre, lp.q_norm.w, d_tmp_q2, ls.q_inv, d_tmp_q, lp.q_norm.dw, M, HQ);
                head_rmsnorm_rope_bwd_reduce(ls.k_pre, lp.k_norm.w, ls.dk_acc, ls.k_inv, d_tmp_k, lp.k_norm.dw, M, HKV);

                // Backprop wq, wk, wv -> accumulate into d_tmp_hd1
                linear_bwd(lp.wq, ls.h_attn, d_tmp_q, d_tmp_hd1, M, QD, H_d, false);
                linear_bwd(lp.wk, ls.h_attn, d_tmp_k, d_tmp_hd1, M, KVD, H_d, true);
                linear_bwd(lp.wv, ls.h_attn, ls.dv_acc, d_tmp_hd1, M, KVD, H_d, true);

                rmsnorm_bwd_reduce(ls.x_in, lp.attn_norm.w, d_tmp_hd1, ls.attn_inv, d_dg_cur, lp.attn_norm.dw, M, H_d, true);
            }

            linear_bwd(p_fuse, s.cat2, d_dg_cur, d_tmp_cat2, M, H_d, 2 * H_d, false);
            k_split2<<<M, 256, 0, stream>>>(d_tmp_cat2, d_tmp_hd1, d_tmp_hd2, M, H_d);
            k_add_inplace<<<(size_t(M) * H_d + 255) / 256, 256, 0, stream>>>(d_d_enorm_out, d_tmp_hd1, size_t(M) * H_d);

            rmsnorm_bwd_reduce(s.g_in, p_gnorm.w, d_tmp_hd2, s.gnorm_inv, d_dg_next, p_gnorm.dw, M, H_d, false);

            if (k > 0) {
                E3_CHECK(cudaMemsetAsync(d_dg_cur, 0, size_t(M) * size_t(H_d) * sizeof(float), stream));
                k_shift_left1_add<<<M, 256, 0, stream>>>(d_dg_next, d_dg_cur, M, H_d);
            } else {
                rmsnorm_bwd_reduce(d_g0_pre, p_fc_taps_norm.w, d_dg_next, d_g0_inv, d_tmp_hd1, p_fc_taps_norm.dw, M, H_d, false);
                linear_bwd(p_fc_taps, d_taps_norm3, d_tmp_hd1, nullptr, M, H_d, 3 * H, false);
            }
        }

        if (do_backward) {
            rmsnorm_bwd_reduce(d_e_proj, p_enorm.w, d_d_enorm_out, d_enorm_inv, d_d_e_proj, p_enorm.dw, M, H_d, false);
            linear_bwd(p_emb_proj, d_emb, d_d_e_proj, nullptr, M, H_d, H, false);
        }

        // Single sync per sequence to collect metrics for all K_roll steps!
        std::vector<float> h_met(static_cast<size_t>(K_roll) * 4ULL, 0.0f);
        E3_CHECK(cudaMemcpyAsync(h_met.data(), d_metrics, h_met.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        E3_CHECK(cudaStreamSynchronize(stream));
        for (int k = 0; k < K_roll; ++k) {
            const float cnt = std::max(1.0f, h_met[size_t(k) * 4ULL + 1]);
            res.loss += h_met[size_t(k) * 4ULL + 0] / cnt;
            res.top1[size_t(k)] = h_met[size_t(k) * 4ULL + 2] / cnt;
            res.top4[size_t(k)] = h_met[size_t(k) * 4ULL + 3] / cnt;
        }
        return res;
    }

    float adamw_step(int step_num, float lr, float wd, float max_grad_norm, float inv_accum) {
        // Compute global gradient L2 norm
        E3_CHECK(cudaMemsetAsync(d_gnorm_sq, 0, sizeof(float), stream));
        for (Param* p : all_params) {
            const int blk = std::min(1024, int((p->n + 255) / 256));
            k_grad_norm_sq<<<blk, 256, 0, stream>>>(p->dw, d_gnorm_sq, p->n);
        }
        float h_sq = 0.0f;
        E3_CHECK(cudaMemcpyAsync(&h_sq, d_gnorm_sq, sizeof(float), cudaMemcpyDeviceToHost, stream));
        E3_CHECK(cudaStreamSynchronize(stream));
        const float gnorm = std::sqrt(std::max(0.0f, h_sq)) * inv_accum;
        float scale = inv_accum;
        if (gnorm > max_grad_norm && gnorm > 0.0f) {
            scale *= (max_grad_norm / gnorm);
        }
        const float beta1 = 0.9f, beta2 = 0.95f, adam_eps = 1e-8f;
        const float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, float(step_num)));
        const float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, float(step_num)));
        for (Param* p : all_params) {
            const int blk = int((p->n + 255) / 256);
            k_adamw_step<<<blk, 256, 0, stream>>>(
                p->w, p->w_bf16, p->dw, p->m, p->v, p->n,
                lr, beta1, beta2, adam_eps, p->decay ? wd : 0.0f, scale, inv_bc1, inv_bc2);
        }
        return gnorm;
    }

    void sync_bf16_weights() {
        for (Param* p : all_params) {
            if (p->w_bf16) {
                k_f32_to_bf16<<<(p->n + 255) / 256, 256, 0, stream>>>(p->w, p->w_bf16, p->n);
            }
        }
    }

    // Load weights from an existing MEW3 binary checkpoint (--resume)
    void load_weights_bin(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open resume weights " + path);
        uint32_t hdr[8] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 0x3357454Du || int(hdr[2]) != H_d || int(hdr[3]) != FF_d || int(hdr[7]) != V_d) {
            throw std::runtime_error("Resume weights shape mismatch in " + path);
        }
        f.seekg(std::streamoff(size_t(V_d) * sizeof(int32_t)), std::ios::cur);
        uint32_t np = 0;
        f.read(reinterpret_cast<char*>(&np), sizeof(np));
        int loaded = 0;
        for (uint32_t i = 0; i < np; ++i) {
            uint32_t nlen = 0;
            f.read(reinterpret_cast<char*>(&nlen), sizeof(nlen));
            std::string name(nlen, '\0');
            f.read(name.data(), nlen);
            uint32_t dims[3] = {};
            f.read(reinterpret_cast<char*>(dims), sizeof(dims));
            const size_t cnt = (dims[0] == 2) ? (size_t(dims[1]) * size_t(dims[2])) : size_t(dims[1]);
            std::vector<float> h(cnt);
            f.read(reinterpret_cast<char*>(h.data()), cnt * sizeof(float));
            for (Param* p : all_params) {
                if (p->name == name && p->n == cnt) {
                    E3_CHECK(cudaMemcpy(p->w, h.data(), cnt * sizeof(float), cudaMemcpyHostToDevice));
                    ++loaded;
                    break;
                }
            }
        }
        sync_bf16_weights();
        E3_CHECK(cudaStreamSynchronize(stream));
        std::printf("[nefon-eagle3-train] Resumed %d/%zu tensors from %s\n", loaded, all_params.size(), path.c_str());
    }

    // Export all FP32 parameters + d2t to compact binary for train_mg_eagle3.py --export-from-bin
    void save_weights_bin(const std::string& path, const std::vector<int32_t>& d2t) {
        E3_CHECK(cudaStreamSynchronize(stream));
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open " + path + " for writing");
        const uint32_t hdr[8] = {
            0x3357454Du, // "MEW3"
            uint32_t(H), uint32_t(H_d), uint32_t(FF_d),
            uint32_t(HQ), uint32_t(HKV), uint32_t(D), uint32_t(V_d)
        };
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(d2t.data()), d2t.size() * sizeof(int32_t));
        const uint32_t np = uint32_t(all_params.size());
        f.write(reinterpret_cast<const char*>(&np), sizeof(np));
        for (const Param* p : all_params) {
            const uint32_t nlen = uint32_t(p->name.size());
            const uint32_t dims[3] = {uint32_t(p->is_2d ? 2 : 1), uint32_t(p->rows), uint32_t(p->cols)};
            f.write(reinterpret_cast<const char*>(&nlen), sizeof(nlen));
            f.write(p->name.data(), nlen);
            f.write(reinterpret_cast<const char*>(dims), sizeof(dims));
            std::vector<float> h(p->n);
            E3_CHECK(cudaMemcpy(h.data(), p->w, p->n * sizeof(float), cudaMemcpyDeviceToHost));
            f.write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
        }
    }
};

// ---------------- Numerical Finite-Difference Gradient Check ----------------

int run_grad_check(int n_layers = 1) {
    Eagle3Trainer tr;
    tr.H = 64; tr.H_d = 256; tr.FF_d = 128; tr.num_layers = n_layers; tr.HQ = 2; tr.HKV = 1; tr.D = 128;
    tr.V_d = 32; tr.V_target = 32; tr.max_M = 16; tr.K_roll = 3; tr.topk = 4;
    tr.use_bf16_gemm = false; // Pure FP32 for tight finite-difference verification on fast D=128 warp kernels!
    tr.init(123);

    const int M = 8;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> id_dist(0, tr.V_d - 1);
    std::normal_distribution<float> fdist(0.0f, 1.0f);

    std::vector<float> fake_out_norm(static_cast<size_t>(tr.H), 0.25f);
    std::vector<float> fake_lm(size_t(tr.V_d) * size_t(tr.H));
    for (auto& x : fake_lm) x = fdist(rng) * 0.1f;
    tr.set_frozen_target_head(fake_out_norm, fake_lm);

    std::vector<int8_t> taps_i8(size_t(M) * 3ULL * size_t(tr.H));
    std::vector<float> taps_sc(size_t(M) * 3ULL, 0.05f);
    std::vector<float> emb(size_t(M) * size_t(tr.H));
    std::vector<int32_t> tk_ids(size_t(M) * size_t(tr.topk));
    std::vector<float> tk_vals(size_t(M) * size_t(tr.topk));
    for (auto& x : taps_i8) x = int8_t(std::clamp(int(std::lrintf(fdist(rng) * 30.0f)), -127, 127));
    for (auto& x : emb) x = fdist(rng);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < tr.topk; ++k) {
            tk_ids[size_t(m * tr.topk + k)] = (m * 3 + k * 5) % tr.V_d;
            tk_vals[size_t(m * tr.topk + k)] = 4.0f - float(k) * 0.7f;
        }
    }

    tr.zero_grads();
    auto r0 = tr.forward_backward_seq(M, taps_i8.data(), taps_sc.data(), emb.data(), tk_ids.data(), tk_vals.data(), true);
    E3_CHECK(cudaStreamSynchronize(tr.stream));
    std::printf("[grad-check] base loss = %.6f\n", r0.loss);

    const float eps_fd = 1e-2f;
    float worst_rel = 0.0f;
    bool all_ok = true;
    for (Param* p : tr.all_params) {
        std::vector<float> h_w(p->n), h_dw(p->n);
        E3_CHECK(cudaMemcpy(h_w.data(), p->w, p->n * sizeof(float), cudaMemcpyDeviceToHost));
        E3_CHECK(cudaMemcpy(h_dw.data(), p->dw, p->n * sizeof(float), cudaMemcpyDeviceToHost));
        float max_rel = 0.0f;
        float max_abs = 0.0f;
        float w_ana = 0.0f, w_num = 0.0f;
        // Pick the 4 largest-magnitude gradient entries so signal >> FP32 loss rounding noise!
        std::vector<size_t> order(p->n);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + std::min<size_t>(4, p->n), order.end(),
                          [&](size_t a, size_t b) { return std::fabs(h_dw[a]) > std::fabs(h_dw[b]); });
        for (int s = 0; s < std::min<int>(4, int(p->n)); ++s) {
            const size_t idx = order[size_t(s)];
            const float orig = h_w[idx];
            const float ana = h_dw[idx];

            float vp = orig + eps_fd;
            E3_CHECK(cudaMemcpy(p->w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
            float lp = tr.forward_backward_seq(M, taps_i8.data(), taps_sc.data(), emb.data(), tk_ids.data(), tk_vals.data(), false).loss;

            float vm = orig - eps_fd;
            E3_CHECK(cudaMemcpy(p->w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
            float lm = tr.forward_backward_seq(M, taps_i8.data(), taps_sc.data(), emb.data(), tk_ids.data(), tk_vals.data(), false).loss;

            E3_CHECK(cudaMemcpy(p->w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));

            const float num = (lp - lm) / (2.0f * eps_fd);
            const float diff = std::fabs(ana - num);
            const float denom = std::max({std::fabs(ana), std::fabs(num), 1e-4f});
            const float rel = diff / denom;
            if (rel > max_rel) { max_rel = rel; w_ana = ana; w_num = num; }
            max_abs = std::max(max_abs, diff);
        }
        worst_rel = std::max(worst_rel, max_rel);
        const bool ok = (max_rel < 5e-3f || max_abs < 5e-5f);
        if (!ok) all_ok = false;
        std::printf("  %-26s max_rel=%.5f max_abs=%.6f (ana=%+.6f num=%+.6f) %s\n",
                    p->name.c_str(), max_rel, max_abs, w_ana, w_num, ok ? "PASS" : "FAIL");
    }
    std::printf("[grad-check] overall=%s (worst_rel=%.5f)\n", all_ok ? "PASS" : "FAIL", worst_rel);
    return all_ok ? 0 : 1;
}

static bool is_gpt2_pure_ascii(const std::string& tok) {
    if (tok.empty()) return false;
    size_t i = 0;
    while (i < tok.size()) {
        const uint8_t c = static_cast<uint8_t>(tok[i]);
        uint32_t cp = 0;
        if (c < 0x80u) { cp = c; i += 1; }
        else if ((c & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((uint32_t(c & 0x1Fu) << 6) | uint32_t(uint8_t(tok[i + 1]) & 0x3Fu));
            i += 2;
        } else return false;
        if (!((cp >= 33u && cp <= 126u) || (cp >= 256u && cp <= 289u))) return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool grad_check = false;
    std::string model_gguf;
    std::string resume_weights;
    std::vector<std::string> calib_files;
    std::vector<int> calib_weights;
    std::string out_weights = "/home/abokovoy/tmp/nefon-eagle3/e3_weights.bin";
    int H_d = 3072, FF_d = 8192, num_layers = 1, HQ = 24, HKV = 6, D = 128, V_d = 32768;
    int K_roll = 5;
    int epochs = 18;
    int accum = 8;
    float lr = 4e-4f;
    float wd = 0.01f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") grad_check = true;
        else if (a == "--model" && i + 1 < argc) model_gguf = argv[++i];
        else if (a == "--calib" && i + 1 < argc) { calib_files.push_back(argv[++i]); calib_weights.push_back(1); }
        else if (a == "--calib-up" && i + 2 < argc) {
            calib_files.push_back(argv[++i]);
            calib_weights.push_back(std::max(1, std::atoi(argv[++i])));
        }
        else if (a == "--out" && i + 1 < argc) out_weights = argv[++i];
        else if (a == "--resume" && i + 1 < argc) resume_weights = argv[++i];
        else if (a == "--hidden" && i + 1 < argc) H_d = std::atoi(argv[++i]);
        else if (a == "--ff" && i + 1 < argc) FF_d = std::atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) num_layers = std::max(1, std::atoi(argv[++i]));
        else if (a == "--hq" && i + 1 < argc) HQ = std::atoi(argv[++i]);
        else if (a == "--hkv" && i + 1 < argc) HKV = std::atoi(argv[++i]);
        else if (a == "--draft-vocab" && i + 1 < argc) V_d = std::atoi(argv[++i]);
        else if (a == "--rollout" && i + 1 < argc) K_roll = std::atoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
        else if (a == "--accum" && i + 1 < argc) accum = std::atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
    }

    if (grad_check) {
        return run_grad_check(num_layers);
    }
    if (model_gguf.empty() || calib_files.empty()) {
        std::fprintf(stderr,
            "Usage: %s --grad-check\n"
            "   or: %s --model <target.gguf> --calib-up <onpolicy.bin> 3 --calib <repo.bin> [--out <weights.bin>] [--epochs 18]\n",
            argv[0], argv[0]);
        return 2;
    }

    // 1. Open target GGUF (mmap, zero extra disk/RAM!) to read token_embd.weight & vocab strings
    hf::GgufLoader gguf;
    gguf.open(model_gguf);
    const auto& emb_ti = gguf.get_tensor("token_embd.weight");
    const uint8_t* emb_raw_base = static_cast<const uint8_t*>(gguf.raw_ptr("token_embd.weight"));
    const int H = int(gguf.get_int("muse-glimmer.embedding_length", 6656));
    const int V_target = int(emb_ti.dims[1]);
    const float tgt_eps = float(gguf.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    const float tgt_logit_scale = float(gguf.get_float("muse-glimmer.logit_scale", 0.1961161345243454));
    const size_t emb_rb = hf::ggml_q::row_bytes(emb_ti.type, H);

    // 2. Index calibration files (supports both EAG3 INT8 and EAG4 per-64 INT4!) & count token frequencies
    std::vector<SeqIndexEntry> all_seqs;
    std::vector<bool> file_is_q4(calib_files.size(), false);
    std::vector<int64_t> counts(size_t(V_target), 0);
    int topk = 16;
    int max_L = 0;

    for (size_t fi = 0; fi < calib_files.size(); ++fi) {
        std::ifstream f(calib_files[fi], std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open " + calib_files[fi]);
        uint32_t hdr[4] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        const bool is_q4 = (hdr[0] == 0x34474145u);
        if ((hdr[0] != 0x33474145u && !is_q4) || int(hdr[1]) != H || hdr[2] != 3u) {
            throw std::runtime_error("Invalid EAG3/EAG4 header in " + calib_files[fi]);
        }
        file_is_q4[fi] = is_q4;
        topk = int(hdr[3]);
        const size_t tap_bytes_per_tok = is_q4
            ? (3ULL * (size_t(H >> 6) * sizeof(uint16_t) + size_t(H >> 1)))
            : (3ULL * (sizeof(float) + size_t(H)));
        while (true) {
            uint32_t uL = 0;
            f.read(reinterpret_cast<char*>(&uL), sizeof(uL));
            if (!f) break;
            const int L = int(uL);
            const size_t off = size_t(f.tellg());
            max_L = std::max(max_L, L);
            all_seqs.push_back({int(fi), L, off, calib_weights[fi]});

            std::vector<int32_t> ids(static_cast<size_t>(L));
            f.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int32_t));
            for (int32_t id : ids) if (id >= 0 && id < V_target) counts[size_t(id)] += 3 * calib_weights[fi];
            f.seekg(std::streamoff(size_t(L) * tap_bytes_per_tok), std::ios::cur);
            std::vector<int32_t> tk(size_t(L) * size_t(topk));
            f.read(reinterpret_cast<char*>(tk.data()), tk.size() * sizeof(int32_t));
            for (int t = 0; t < L; ++t) {
                const int32_t t0 = tk[size_t(t * topk)];
                if (t0 >= 0 && t0 < V_target) counts[size_t(t0)] += 4 * calib_weights[fi];
                for (int k = 1; k < std::min(4, topk); ++k) {
                    const int32_t tki = tk[size_t(t * topk + k)];
                    if (tki >= 0 && tki < V_target) counts[size_t(tki)] += calib_weights[fi];
                }
            }
            f.seekg(std::streamoff(size_t(L) * size_t(topk) * sizeof(uint16_t)), std::ios::cur);
        }
    }

    // Build frequency-sorted d2t[V_d]
    std::vector<int32_t> d2t;
    d2t.reserve(size_t(V_d));
    std::vector<uint8_t> seen(size_t(V_target), 0);
    auto add_id = [&](int32_t id) {
        if (id >= 0 && id < V_target && !seen[size_t(id)] && int(d2t.size()) < V_d) {
            seen[size_t(id)] = 1;
            d2t.push_back(id);
        }
    };
    const int spec_start = std::max(0, V_target - 2048);
    for (int id = spec_start; id < V_target; ++id) add_id(id);
    for (int id = 0; id < 256; ++id) add_id(id);
    std::vector<int32_t> obs;
    for (int id = 0; id < V_target; ++id) if (counts[size_t(id)] > 0) obs.push_back(id);
    std::sort(obs.begin(), obs.end(), [&](int32_t a, int32_t b) { return counts[size_t(a)] > counts[size_t(b)]; });
    for (int32_t id : obs) add_id(id);
    const auto toks = gguf.read_string_array("tokenizer.ggml.tokens");
    if (int(toks.size()) >= spec_start) {
        for (int id = 0; id < spec_start && int(d2t.size()) < V_d; ++id) {
            if (is_gpt2_pure_ascii(toks[size_t(id)])) add_id(id);
        }
    }
    for (int id = 0; id < V_target && int(d2t.size()) < V_d; ++id) add_id(id);

    std::vector<int32_t> t2d(size_t(V_target), -1);
    for (int i = 0; i < V_d; ++i) t2d[size_t(d2t[size_t(i)])] = i;

    // Split train / val using contiguous tail 6% of each calib file (document-level holdout, no same-file chunk leakage!)
    std::vector<size_t> file_counts(calib_files.size(), 0);
    for (const auto& e : all_seqs) file_counts[size_t(e.file_idx)]++;
    std::vector<size_t> file_seen(calib_files.size(), 0);
    std::vector<SeqIndexEntry> train_list, val_list;
    for (size_t i = 0; i < all_seqs.size(); ++i) {
        const auto& e = all_seqs[i];
        const size_t fi = size_t(e.file_idx);
        const size_t idx_in_file = file_seen[fi]++;
        const size_t n_val = std::min<size_t>(256, std::max<size_t>(1, file_counts[fi] / 16));
        const bool is_val = (idx_in_file >= file_counts[fi] - n_val);
        if (is_val) {
            val_list.push_back(e);
        } else {
            for (int w = 0; w < e.weight; ++w) train_list.push_back(e);
        }
    }
    std::printf("[nefon-eagle3-train] %zu unique seqs -> %zu train entries (with upsampling), %zu val seqs (max_L=%d, obs_vocab=%zu, V_d=%d)\n",
                all_seqs.size(), train_list.size(), val_list.size(), max_L, obs.size(), V_d);

    // 3. Init trainer + upload FROZEN pretrained target output_norm*logit_scale & output.weight[d2t]!
    Eagle3Trainer tr;
    tr.H = H; tr.H_d = H_d; tr.FF_d = FF_d; tr.num_layers = num_layers; tr.HQ = HQ; tr.HKV = HKV; tr.D = D;
    tr.V_d = V_d; tr.V_target = V_target; tr.max_M = max_L; tr.K_roll = K_roll; tr.topk = topk;
    tr.tgt_eps = tgt_eps;
    tr.use_bf16_gemm = true;
    tr.init(42);
    if (!resume_weights.empty()) {
        tr.load_weights_bin(resume_weights);
    }

    {
        const auto& on_ti = gguf.get_tensor("output_norm.weight");
        std::vector<float> h_on(static_cast<size_t>(H));
        if (on_ti.type == 0u) {
            std::memcpy(h_on.data(), gguf.raw_ptr("output_norm.weight"), size_t(H) * sizeof(float));
        } else {
            hf::ggml_q::dequant_row_cpu(on_ti.type, gguf.raw_ptr("output_norm.weight"), h_on.data(), H);
        }
        for (int c = 0; c < H; ++c) h_on[size_t(c)] *= tgt_logit_scale;

        const auto& lm_ti = gguf.get_tensor("output.weight");
        const uint8_t* lm_base = static_cast<const uint8_t*>(gguf.raw_ptr("output.weight"));
        const size_t lm_rb = hf::ggml_q::row_bytes(lm_ti.type, H);
        std::vector<float> h_lm(size_t(V_d) * size_t(H));
        for (int i = 0; i < V_d; ++i) {
            const int r = std::clamp(d2t[size_t(i)], 0, V_target - 1);
            hf::ggml_q::dequant_row_cpu(lm_ti.type, lm_base + size_t(r) * lm_rb, h_lm.data() + size_t(i) * size_t(H), H);
        }
        tr.set_frozen_target_head(h_on, h_lm);
        std::printf("[nefon-eagle3-train] Loaded FROZEN pretrained target output.weight[%d x %d] (logit_scale=%.6f)\n",
                    V_d, H, tgt_logit_scale);
    }

    size_t total_params = 0;
    for (const Param* p : tr.all_params) total_params += p->n;
    std::printf("[nefon-eagle3-train] Trainable params: %.2fM (L=%d, H_d=%d, FF_d=%d, HQ=%d, HKV=%d, V_d=%d, K_roll=%d, frozen target lm_head)\n",
                double(total_params) / 1e6, num_layers, H_d, FF_d, HQ, HKV, V_d, K_roll);

    // Open calibration streams
    std::vector<std::ifstream> fhs(calib_files.size());
    for (size_t fi = 0; fi < calib_files.size(); ++fi) {
        fhs[fi].open(calib_files[fi], std::ios::binary);
    }

    // Double-buffered host slots for overlapped CPU prefetch + GPU compute!
    struct HostSeqBuf {
        int M = 0;
        bool is_q4 = false;
        std::vector<int32_t>  h_ids;
        std::vector<float>    h_sc;
        std::vector<uint16_t> h_sc_f16;
        std::vector<int8_t>   h_t8;
        std::vector<int32_t>  h_tki_raw;
        std::vector<uint16_t> h_tkv_f16;
        std::vector<int32_t>  h_tki_d;
        std::vector<float>    h_tkv_f32;
        std::vector<float>    h_emb;
        void alloc(int max_L_, int H_, int topk_) {
            h_ids.resize(size_t(max_L_));
            h_sc.resize(size_t(max_L_) * 3ULL);
            h_sc_f16.resize(size_t(max_L_) * 3ULL * size_t((H_ + 63) / 64));
            h_t8.resize(size_t(max_L_) * 3ULL * size_t(H_));
            h_tki_raw.resize(size_t(max_L_) * size_t(topk_));
            h_tkv_f16.resize(size_t(max_L_) * size_t(topk_));
            h_tki_d.resize(size_t(max_L_) * size_t(topk_));
            h_tkv_f32.resize(size_t(max_L_) * size_t(topk_));
            h_emb.resize(size_t(max_L_) * size_t(H_));
        }
    };
    HostSeqBuf hbuf[2];
    hbuf[0].alloc(max_L, H, topk);
    hbuf[1].alloc(max_L, H, topk);

    // Pre-cache RMSNormed FP32 embeddings for all observed tokens in host RAM ONCE!
    std::vector<int32_t> emb_slot(size_t(V_target), -1);
    std::vector<float> emb_cache(obs.size() * size_t(H));
    for (size_t oi = 0; oi < obs.size(); ++oi) {
        const int tid = obs[oi];
        emb_slot[size_t(tid)] = int32_t(oi);
        float* dst = emb_cache.data() + oi * size_t(H);
        hf::ggml_q::dequant_row_cpu(emb_ti.type, emb_raw_base + size_t(tid) * emb_rb, dst, H);
        double sq = 0.0;
        for (int c = 0; c < H; ++c) sq += double(dst[c]) * double(dst[c]);
        const float inv = float(1.0 / std::sqrt(sq / double(H) + double(tgt_eps)));
        for (int c = 0; c < H; ++c) dst[c] *= inv;
    }
    std::printf("[nefon-eagle3-train] Pre-cached %zu normed token embeddings (%.1f MiB)\n",
                obs.size(), double(emb_cache.size() * sizeof(float)) / (1024.0 * 1024.0));

    auto load_and_prep = [&](const SeqIndexEntry& e, HostSeqBuf& b) -> int {
        const int L = e.L;
        const int M = L - 1;
        const bool is_q4 = file_is_q4[size_t(e.file_idx)];
        b.M = M;
        b.is_q4 = is_q4;
        auto& f = fhs[size_t(e.file_idx)];
        f.clear();
        f.seekg(std::streamoff(e.offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(b.h_ids.data()), size_t(L) * sizeof(int32_t));
        if (is_q4) {
            f.read(reinterpret_cast<char*>(b.h_sc_f16.data()), size_t(L) * 3ULL * size_t(H >> 6) * sizeof(uint16_t));
            f.read(reinterpret_cast<char*>(b.h_t8.data()), size_t(L) * 3ULL * size_t(H >> 1));
        } else {
            f.read(reinterpret_cast<char*>(b.h_sc.data()), size_t(L) * 3ULL * sizeof(float));
            f.read(reinterpret_cast<char*>(b.h_t8.data()), size_t(L) * 3ULL * size_t(H));
        }
        f.read(reinterpret_cast<char*>(b.h_tki_raw.data()), size_t(L) * size_t(topk) * sizeof(int32_t));
        f.read(reinterpret_cast<char*>(b.h_tkv_f16.data()), size_t(L) * size_t(topk) * sizeof(uint16_t));

        for (int m = 0; m < M; ++m) {
            const int tid = std::clamp(b.h_ids[size_t(m + 1)], 0, V_target - 1);
            float* dst = b.h_emb.data() + size_t(m) * size_t(H);
            const int32_t sl = emb_slot[size_t(tid)];
            if (sl >= 0) {
                std::memcpy(dst, emb_cache.data() + size_t(sl) * size_t(H), size_t(H) * sizeof(float));
            } else {
                hf::ggml_q::dequant_row_cpu(emb_ti.type, emb_raw_base + size_t(tid) * emb_rb, dst, H);
                double sq = 0.0;
                for (int c = 0; c < H; ++c) sq += double(dst[c]) * double(dst[c]);
                const float inv = float(1.0 / std::sqrt(sq / double(H) + double(tgt_eps)));
                for (int c = 0; c < H; ++c) dst[c] *= inv;
            }
        }

        // Teacher targets for position m (predicting ids[m+2]) are at row m+1 in h_tki_raw / h_tkv_f16!
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                const size_t src_i = size_t(m + 1) * size_t(topk) + size_t(k);
                const size_t dst_i = size_t(m) * size_t(topk) + size_t(k);
                const int32_t raw_id = b.h_tki_raw[src_i];
                b.h_tki_d[dst_i] = (raw_id >= 0 && raw_id < V_target) ? t2d[size_t(raw_id)] : -1;
                __half hv;
                std::memcpy(&hv, &b.h_tkv_f16[src_i], sizeof(__half));
                b.h_tkv_f32[dst_i] = __half2float(hv);
            }
        }
        return M;
    };

    // 4. Training loop (with async background prefetch thread!)
    std::mt19937 shuf_rng(42);
    const int opt_steps_per_ep = std::max(1, int((train_list.size() + size_t(accum) - 1) / size_t(accum)));
    const int total_opt_steps = epochs * opt_steps_per_ep;
    const int warmup_steps = std::max(5, total_opt_steps / 20);
    int opt_step = 0;
    float best_val_loss = 1e9f;

    auto t_start = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(train_list.begin(), train_list.end(), shuf_rng);
        tr.zero_grads();
        float tr_loss = 0.0f;
        float win_loss = 0.0f;
        int tr_cnt = 0;
        int win_cnt = 0;
        int acc_in = 0;
        float last_lr = lr;
        int64_t ep_toks = 0;
        const auto t_ep = std::chrono::steady_clock::now();

        if (!train_list.empty()) {
            load_and_prep(train_list[0], hbuf[0]);
        }
        for (size_t i = 0; i < train_list.size(); ++i) {
            const int cur = int(i & 1ULL);
            const int nxt = cur ^ 1;
            std::thread prefetch_th;
            if (i + 1 < train_list.size()) {
                prefetch_th = std::thread([&, i, nxt]() { load_and_prep(train_list[i + 1], hbuf[nxt]); });
            }

            const auto& cb = hbuf[cur];
            auto r = tr.forward_backward_seq(cb.M, cb.h_t8.data(), cb.h_sc.data(), cb.h_emb.data(),
                                             cb.h_tki_d.data(), cb.h_tkv_f32.data(), true,
                                             cb.is_q4, cb.h_sc_f16.data());
            tr_loss += r.loss;
            win_loss += r.loss;
            ++tr_cnt;
            ++win_cnt;
            ++acc_in;
            ep_toks += cb.M;

            if (acc_in >= accum || i + 1 == train_list.size()) {
                ++opt_step;
                float cur_lr = lr;
                if (opt_step <= warmup_steps) {
                    cur_lr = lr * float(opt_step) / float(warmup_steps);
                } else {
                    const float prog = float(opt_step - warmup_steps) / float(std::max(1, total_opt_steps - warmup_steps));
                    cur_lr = lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
                }
                last_lr = cur_lr;
                (void)tr.adamw_step(opt_step, cur_lr, wd, 1.0f, 1.0f / float(acc_in));
                acc_in = 0;
            }
            if (prefetch_th.joinable()) prefetch_th.join();

            if (train_list.size() >= 4000 && ((i + 1) % 2000) == 0) {
                const double esec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep).count();
                std::printf("  [ep %02d | %zu/%zu seqs] %.0f tok/s | lr=%.2e | win_tr=%.3f (%.1fs)\n",
                            ep, i + 1, train_list.size(), double(ep_toks) / std::max(0.01, esec),
                            last_lr, win_loss / float(std::max(1, win_cnt)), esec);
                std::fflush(stdout);
                win_loss = 0.0f;
                win_cnt = 0;
            }
        }

        // Validation pass
        float va_loss = 0.0f;
        std::vector<float> va_a1(size_t(K_roll), 0.0f), va_a4(size_t(K_roll), 0.0f);
        for (const auto& ve : val_list) {
            load_and_prep(ve, hbuf[0]);
            const auto& cb = hbuf[0];
            auto r = tr.forward_backward_seq(cb.M, cb.h_t8.data(), cb.h_sc.data(), cb.h_emb.data(),
                                             cb.h_tki_d.data(), cb.h_tkv_f32.data(), false,
                                             cb.is_q4, cb.h_sc_f16.data());
            va_loss += r.loss;
            for (int k = 0; k < K_roll; ++k) {
                va_a1[size_t(k)] += r.top1[size_t(k)];
                va_a4[size_t(k)] += r.top4[size_t(k)];
            }
        }
        const float n_va = float(std::max<size_t>(1, val_list.size()));
        va_loss /= n_va;
        tr_loss /= float(std::max(1, tr_cnt));

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("[ep %02d/%02d] %6.1fs | lr=%.2e | tr=%.3f va=%.3f | top1%%=[",
                    ep, epochs, sec, last_lr, tr_loss, va_loss);
        for (int k = 0; k < K_roll; ++k) std::printf("%s%.0f", k ? "/" : "", 100.0f * va_a1[size_t(k)] / n_va);
        std::printf("] top4%%=[");
        for (int k = 0; k < K_roll; ++k) std::printf("%s%.0f", k ? "/" : "", 100.0f * va_a4[size_t(k)] / n_va);
        std::printf("]");
        if (va_loss < best_val_loss) {
            best_val_loss = va_loss;
            tr.save_weights_bin(out_weights, d2t);
            std::printf("  *saved*");
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    std::printf("[nefon-eagle3-train] DONE! Best val loss=%.4f -> %s\n", best_val_loss, out_weights.c_str());
    return 0;
}

