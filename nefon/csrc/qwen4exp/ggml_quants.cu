#include "ggml_quants_common.cuh"

namespace hf {
namespace ggml_q {

namespace {
// ============================================================================
// Runtime Type Dispatch Macro (covers all 19 GGML quant types cleanly)
// ============================================================================
#define DISPATCH_GGML_TYPE(TYPE_VAR, FN, ...)                                    \
    do {                                                                         \
        switch (TYPE_VAR) {                                                      \
            case uint32_t(GgmlType::F32):     FN<uint32_t(GgmlType::F32)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::F16):     FN<uint32_t(GgmlType::F16)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::BF16):    FN<uint32_t(GgmlType::BF16)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_0):    FN<uint32_t(GgmlType::Q4_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_0):    FN<uint32_t(GgmlType::Q5_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q8_0):    FN<uint32_t(GgmlType::Q8_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_0):    FN<uint32_t(GgmlType::Q2_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_K):    FN<uint32_t(GgmlType::Q2_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q3_K):    FN<uint32_t(GgmlType::Q3_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_K):    FN<uint32_t(GgmlType::Q4_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_K):    FN<uint32_t(GgmlType::Q5_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q6_K):    FN<uint32_t(GgmlType::Q6_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::IQ4_NL):  FN<uint32_t(GgmlType::IQ4_NL)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ4_XS):  FN<uint32_t(GgmlType::IQ4_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ3_XXS): FN<uint32_t(GgmlType::IQ3_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ3_S):   FN<uint32_t(GgmlType::IQ3_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ2_XXS): FN<uint32_t(GgmlType::IQ2_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ2_XS):  FN<uint32_t(GgmlType::IQ2_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ2_S):   FN<uint32_t(GgmlType::IQ2_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ1_S):   FN<uint32_t(GgmlType::IQ1_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ1_M):   FN<uint32_t(GgmlType::IQ1_M)>(__VA_ARGS__); break;   \
            default:                                                             \
                throw std::runtime_error("ggml_q: unsupported GGML type " + std::to_string(TYPE_VAR)); \
        }                                                                        \
    } while (0)

template <uint32_t TYPE>
void dequant_row_cpu_impl(const void* src, float* dst, int K) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        dequant_group32<TYPE>(p, g, dst + g * 32);
    }
}

template <uint32_t TYPE>
void vec_dot_cpu_impl(const void* w_row, const float* x, int K, float* out) {
    const uint8_t* p = static_cast<const uint8_t*>(w_row);
    const int ng = K / 32;
    float sum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        sum += dot_group32<TYPE>(p, g, x + g * 32);
    }
    *out = sum;
}

template <uint32_t TYPE>
void gemv_rows_cpu_impl(const void* W, const float* x, float* y, int r0, int r1, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = base + size_t(r) * rb;
        float sum = 0.0f;
        for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, x + g * 32);
        y[r] = sum;
    }
}

template <uint32_t TYPE>
void moe_down_accum_rows_cpu_impl(
    const void* const* down_ptrs, const float* weights, const float* inter_all,
    int num_experts, float* y_out, int d0, int d1, int FF)
{
    const size_t rb = row_bytes(TYPE, FF);
    const int ng = FF / 32;
    for (int d = d0; d < d1; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(d) * rb;
            const float* inter = inter_all + size_t(e) * size_t(FF);
            float sum = 0.0f;
            for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, inter + g * 32);
            acc += weights[e] * sum;
        }
        y_out[d] = acc;
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

// M=1 GEMV: 128 threads (4 warps) per CTA, 1 warp = 1 output row (4 rows/CTA).
// Each lane processes strided 32-element groups g32 = lane, lane+32, ...
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_warp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast vectorized BF16 GEMV: 128-bit coalesced uint4 loads (8 BF16 weights + 2x float4 x per step)
// Accelerates HC down/up/inject (97x/tok), router (48x/tok), and GDN alpha/beta (72x/tok) by ~2.5x!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// M=1 GEMV for K with (ng <= 20) or ((ng & 31) == 16) (e.g. K=640, K=2560):
// 16-lane half-warp per row (8 rows/128-thread CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row0 = blockIdx.x * 16 + hw * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast 4-warp Split-K BF16 GEMV (1 block per row) for small/medium N <= 512, K >= 2048
// Saturates all 48 WGPs on router (512x2560), gdn_alpha/beta (48x2560), shexp_gate_inp (1x2560)!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_splitk_f32_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    const int which = blockIdx.y;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = ((which == 0) ? W0 : W1) + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (which == 0) y0[row] = val;
        else            y1[row] = val;
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_halfwarp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_warp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_splitk_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fused LM-Head M=1 GEMV + CTA-level Argmax (16-lane half-warps, 8 rows/CTA, ZERO x-LDS overhead!):
// Reduces 248,320 rows -> 31,040 (max_val, max_idx) pairs without writing/reading full logits in VRAM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_argmax_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    const int ng   = K >> 5;

    float val = -3.402823466e+38f;
    const uint8_t* w_row = W + size_t(min(row, N - 1)) * rbytes;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (row < N) {
        val = acc;
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[hw] = val;
        s_i[hw] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (s_v[j] > bv) { bv = s_v[j]; bi = s_i[j]; }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(256)
void ggml_argmax_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_argmax,
    int nblocks)
{
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < nblocks; i += 256) {
        const float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        }
        *out_argmax = fi;
    }
}

template <uint32_t TYPE>
void launch_gemv_impl(const void* W, const float* x, float* y, int N, int K,
                      cudaStream_t stream, bool add_to_y, float scale) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemv_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int blocks = (N + 3) / 4;
            ggml_gemv_bf16_vec8_kernel<<<blocks, 128, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        ggml_gemv_splitk_f32_kernel<TYPE><<<N, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    // Use 16-lane half-warps when ng is not a multiple of 32 (e.g. K=640 ng=20, K=2560 ng=80 -> 5 exact iters, 0 idle lanes!)
    if ((ng <= 20) || ((ng & 31) == 16)) {
        if (N >= 4096 && (N & 15) == 0) {
            const int blocks = N / 16;
            ggml_gemv_f32_halfwarp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int blocks = (N + 7) / 8;
        ggml_gemv_f32_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 4096 && (N & 7) == 0) {
        const int blocks = N / 8;
        ggml_gemv_f32_warp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_f32_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_pair_impl(const void* W0, const void* W1, const float* x,
                           float* y0, float* y1, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        dim3 grid(N, 2);
        ggml_gemv_pair_splitk_f32_kernel<TYPE><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_pair_warp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
        x, y0, y1, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_argmax_impl(const void* W, const float* x, float* d_scratch, int32_t* d_argmax,
                             int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int blocks = (N + 7) / 8;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    ggml_gemv_argmax_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, b_vals, b_idxs, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    ggml_argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_argmax, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// GPU Dequantize W[N, K] -> BF16 [N, K]: 1 thread per 32-element group, vectorized 4x uint4 (128-bit) stores!
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_bf16_kernel(
    const uint8_t* __restrict__ W,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, size_t rbytes)
{
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_bf16_impl(const void* W, __nv_bfloat16* dst, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    const int blocks = int((total_g + 255) / 256);
    ggml_dequant_bf16_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W), dst, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = src[idx];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[idx] = out;
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, tile_N]
    float* __restrict__ dst,               // [M, N]
    int M, int N, int n0, int tile_N)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N));
    const int j = int(idx - size_t(m) * size_t(tile_N));
    dst[size_t(m) * size_t(N) + size_t(n0 + j)] = __bfloat162float(src[idx]);
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4, // [M, tile_N/4]
    float4* __restrict__ dst4,      // [M, N/4]
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    dst4[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Embed lookup for M tokens: 1 thread per 32-element group
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_embed_lookup_kernel(
    const uint8_t* __restrict__ embd,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int M, int H, size_t rbytes)
{
    const int ng = H >> 5;
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= size_t(M) * size_t(ng)) return;
    const int m = int(gid / size_t(ng));
    const int g = int(gid - size_t(m) * size_t(ng));
    const int tok = tok_ids[m];
    float vals[32];
    dequant_group32<TYPE>(embd + size_t(tok) * rbytes, g, vals);
    float* dst = out + size_t(m) * size_t(H) + size_t(g) * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = vals[j];
}

template <uint32_t TYPE>
void launch_embed_impl(const void* embd, const int32_t* tok_ids, float* out, int M, int H, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    const size_t tot = size_t(M) * size_t(H >> 5);
    const int blocks = int((tot + 255) / 256);
    ggml_embed_lookup_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(embd), tok_ids, out, M, H, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Gate+Up+SiLU across `num_active` experts (16-lane half-warp, 0 idle lanes for H=2560!)
template <uint32_t GTYPE, uint32_t UTYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_m1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int num_active, int H, int FF,
    size_t g_rbytes, size_t u_rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int hw   = threadIdx.x >> 4; // 0..7 (16-lane half-warp: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (e >= n_act || row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(gate_ptrs[e]) + size_t(row) * g_rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(up_ptrs[e])   + size_t(row) * u_rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<GTYPE>(g_row, g, x32);
        u_acc += dot_group32<UTYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        inter[e * FF + row] = silu_g * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[e * FF + row] = acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_up_mul_silu_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[e * FF + row];
        gate_inout[e * FF + row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_same_impl(const void* const* g_ptrs, const void* const* u_ptrs,
                                  const float* x, float* inter, int num_active, int H, int FF,
                                  const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_active);
    ggml_moe_gate_up_silu_m1_kernel<TYPE, TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, x, inter, num_active, H, FF, rb, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_gate_only_impl(const void* const* g_ptrs, const float* x, float* inter,
                               int num_active, int H, int FF,
                               const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_proj_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_up_mul_impl(const void* const* u_ptrs, const float* x, float* inter,
                            int num_active, int H, int FF,
                            const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_up_mul_silu_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        u_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Down+Accumulate across `num_active` experts (16-lane half-warps, 8 rows/CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_accum_m1_hw_kernel(
    const void* const* __restrict__ down_ptrs,
    const float* __restrict__ weights,
    const float* __restrict__ inter,
    float* __restrict__ y_out,
    int num_active, int H, int FF, size_t rbytes, bool add_to_y,
    const int32_t* __restrict__ d_num_active)
{
    const int n_act = d_num_active ? *d_num_active : num_active;
    if (n_act <= 0 && add_to_y) return;
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int e = 0; e < n_act; ++e) {
        const uint8_t* w_row = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(row) * rbytes;
        const float* in_e = inter + size_t(e) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_e + (g << 5));
        }
        total = fmaf(weights[e], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        if (add_to_y) y_out[row] += total;
        else          y_out[row]  = total;
    }
}

template <uint32_t TYPE>
void launch_moe_down_impl(const void* const* d_ptrs, const float* weights, const float* inter,
                          float* y_out, int num_active, int H, int FF, bool add_to_y,
                          const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    const int blocks = (H + 7) / 8;
    ggml_moe_down_accum_m1_hw_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        d_ptrs, weights, inter, y_out, num_active, H, FF, rb, add_to_y, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 Shared Expert Gate+Up+SiLU (16-lane half-warps: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gate_up_silu_single_same_m1_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int H, int FF, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= FF) return;
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter[row] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_up_mul_silu_single_m1_kernel(
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int H, int FF, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= FF) return;
    const uint8_t* u_row = up_w + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(u_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[row];
        gate_inout[row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_shexp_down_gated_m1_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter,
    const float* __restrict__ d_logit,
    float* __restrict__ y_out,
    int H, int FF, size_t rbytes, bool add_to_y)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;
    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) acc += dot_group32<TYPE>(w_row, g, inter + (g << 5));
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-d_logit[0]));
        const float val = g * acc;
        if (add_to_y) y_out[row] += val;
        else          y_out[row]  = val;
    }
}

template <uint32_t TYPE>
void launch_gate_up_single_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                     float* inter, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_gate_up_silu_single_same_m1_kernel<TYPE><<<(FF + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_up_mul_silu_single_impl(const void* u_dev, const float* x, float* inter,
                                    int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_up_mul_silu_single_m1_kernel<TYPE><<<(FF + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_shexp_down_gated_impl(const void* d_dev, const float* inter, const float* d_logit,
                                  float* y_out, int H, int FF, bool add_to_y, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    ggml_shexp_down_gated_m1_kernel<TYPE><<<(H + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, d_logit, y_out, H, FF, rb, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Batched M>1 direct-quant MoE across many (expert, token) pairs in 2 total GPU launches!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_gate_up_silu_same_kernel(
    const void* const* __restrict__ pair_gate_ptrs,
    const void* const* __restrict__ pair_up_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_pairs, int H, int FF, size_t rbytes)
{
    const int p    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* g_row = static_cast<const uint8_t*>(pair_gate_ptrs[p]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(pair_up_ptrs[p])   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter_f32[size_t(p) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_proj_kernel(
    const void* const* __restrict__ pair_w_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_pairs, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int p    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* w_row = static_cast<const uint8_t*>(pair_w_ptrs[p]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(p) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_down_accum_kernel(
    const void* const* __restrict__ tok_down_ptrs,
    const int32_t* __restrict__ tok_pair_idx,
    const float* __restrict__ tok_weights,
    const int32_t* __restrict__ tok_offsets,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int M, int H, int FF, size_t rbytes)
{
    const int m    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (m >= M || row >= H) return;

    const int beg = tok_offsets[m];
    const int end = tok_offsets[m + 1];
    if (beg >= end) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int j = beg; j < end; ++j) {
        const uint8_t* w_row = static_cast<const uint8_t*>(tok_down_ptrs[j]) + size_t(row) * rbytes;
        const float* in_p = inter_f32 + size_t(tok_pair_idx[j]) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_p + (g << 5));
        }
        total = fmaf(tok_weights[j], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        y_out_f32[size_t(m) * size_t(H) + size_t(row)] += total;
    }
}

template <uint32_t TYPE>
void launch_moe_batched_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs, const int32_t* pair_tok,
    const float* x, float* inter, int num_pairs, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_pairs);
    ggml_moe_batched_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, pair_tok, x, inter, num_pairs, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_proj_impl(
    const void* const* w_ptrs, const int32_t* pair_tok,
    const float* x, float* out, int num_pairs, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_pairs);
    ggml_moe_batched_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, pair_tok, x, out, num_pairs, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_down_impl(
    const void* const* d_ptrs, const int32_t* pair_idx, const float* weights,
    const int32_t* tok_offsets, const float* inter, float* y_out,
    int M, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, M);
    ggml_moe_batched_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, pair_idx, weights, tok_offsets, inter, y_out, M, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Direct-quant small-M (cnt <= 8) MoE kernels for prefill: avoids 10 MB BF16 dequant + 3x rocBLAS GEMM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_small_m_same_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ inter_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        inter_f32[size_t(t) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_small_m_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ out_f32,
    int cnt, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(t) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_scatter_small_m_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter_f32,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= H) return;

    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const float* in_t = inter_f32 + size_t(t) * size_t(FF);
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, in_t + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        y_out_f32[size_t(tok_idx[t]) * size_t(H) + size_t(row)] += tok_w[t] * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_small_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                        const int32_t* tok_idx, float* inter, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_gate_up_silu_small_m_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev),
        x, tok_idx, inter, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_proj_small_impl(const void* w_dev, const float* x, const int32_t* tok_idx,
                                float* out, int cnt, int H, int FF, bool mul_silu, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_proj_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_dev), x, tok_idx, out, cnt, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_down_scatter_small_impl(const void* d_dev, const float* inter, const int32_t* tok_idx,
                                        const float* tok_w, float* y_out, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 3) / 4, cnt);
    ggml_moe_down_scatter_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, tok_idx, tok_w, y_out, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Expert-Grouped Multi-Token (TILE_T=8) Direct-Quant MoE Kernels
// Reads & dequantizes each expert weight matrix ONCE per tile of up to 8 tokens!
// ============================================================================
__device__ __forceinline__ float dot32_w_x_f4(const float w[32], const float* __restrict__ x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = x4[k];
        acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
    }
    return acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_gate_up_silu_same_kernel(
    const void* const* __restrict__ tile_gate_ptrs,
    const void* const* __restrict__ tile_up_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(tile_gate_ptrs[tile]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(tile_up_ptrs[tile])   + size_t(row) * rbytes;
    const int ng = H >> 5;

    if (cnt == 1) {
        const float* x0 = s_x[0];
        float ga = 0.0f, ua = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            const float* x32 = x0 + (g << 5);
            ga += dot_group32<TYPE>(g_row, g, x32);
            ua += dot_group32<TYPE>(u_row, g, x32);
        }
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
        return;
    }

    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(g_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            g_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
        dequant_group32<TYPE>(u_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            u_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float ga = g_acc[t], ua = u_acc[t];
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0 + t) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_proj_kernel(
    const void* const* __restrict__ tile_w_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_tiles, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_w_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cnt == 1) {
        const float* x0 = s_x[0];
        for (int g = lane; g < ng; g += 16) acc[0] += dot_group32<TYPE>(w_row, g, x0 + (g << 5));
    } else {
        float w[32];
        for (int g = lane; g < ng; g += 16) {
            const int xoff = g << 5;
            dequant_group32<TYPE>(w_row, g, w);
            for (int t = 0; t < cnt; ++t) acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            const size_t idx = size_t(p0 + t) * size_t(FF) + size_t(row);
            if (mul_silu) {
                const float gv = out_f32[idx];
                out_f32[idx] = (gv / (1.0f + __expf(-gv))) * a;
            } else {
                out_f32[idx] = a;
            }
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_down_accum_kernel(
    const void* const* __restrict__ tile_down_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ pair_w,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ int s_tok[8];
    __shared__ float s_w[8];
    if (threadIdx.x < cnt) {
        s_tok[threadIdx.x] = pair_tok[p0 + threadIdx.x];
        s_w[threadIdx.x]   = pair_w[p0 + threadIdx.x];
    }
    __syncthreads();
    if (row >= H) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_down_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = FF >> 5;
    if (cnt == 1) {
        const float* in0 = inter_f32 + size_t(p0) * size_t(FF);
        float a = 0.0f;
        for (int g = lane; g < ng; g += 16) a += dot_group32<TYPE>(w_row, g, in0 + (g << 5));
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[0]) * size_t(H) + size_t(row)], s_w[0] * a);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int ioff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            acc[t] += dot32_w_x_f4(w, inter_f32 + size_t(p0 + t) * size_t(FF) + ioff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[t]) * size_t(H) + size_t(row)], s_w[t] * a);
        }
    }
}

template <uint32_t TYPE>
void launch_moe_grouped_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs,
    const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_tok,
    const float* x, float* inter, int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, tile_off, tile_cnt, pair_tok, x, inter, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_proj_impl(
    const void* const* w_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* x, float* out,
    int num_tiles, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, tile_off, tile_cnt, pair_tok, x, out, num_tiles, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_down_impl(
    const void* const* d_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* pair_w, const float* inter, float* y_out,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, num_tiles);
    ggml_moe_grouped_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, tile_off, tile_cnt, pair_tok, pair_w, inter, y_out, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Multi-M MoE helper kernels
__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ dst,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    dst[idx] = __float2bfloat16(x[size_t(tok_idx[t]) * size_t(H) + size_t(d)]);
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float v = __bfloat162float(src[idx]) * tok_w[t];
    y_out[size_t(tok_idx[t]) * size_t(H) + size_t(d)] += v;
}

// Vectorized Wave-Batched BF16 WMMA MoE helpers (122 TFLOPS RDNA3 prefill!)
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_batch_bf16_kernel(
    const void* const* __restrict__ w_ptrs,
    __nv_bfloat16* __restrict__ dst_base,
    int B, int N, int K, size_t rbytes)
{
    const int b = blockIdx.y;
    if (b >= B) return;
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    const uint8_t* W = static_cast<const uint8_t*>(w_ptrs[b]);
    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    __nv_bfloat16* dst = dst_base + size_t(b) * size_t(N) * size_t(K);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_batch_bf16_impl(
    const void* const* w_ptrs, __nv_bfloat16* dst, int B, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    dim3 grid(int((total_g + 255) / 256), B);
    ggml_dequant_batch_bf16_kernel<TYPE><<<grid, 256, 0, stream>>>(w_ptrs, dst, B, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_vec4_kernel(
    const float4* __restrict__ x4,
    const int32_t* __restrict__ tok_idx,
    uint2* __restrict__ dst4,
    int total_pairs, int H4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d = int(idx - size_t(p) * size_t(H4));
    const float4 v = x4[size_t(tok_idx[p]) * size_t(H4) + size_t(d)];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst4[idx] = out;
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_vec4_kernel(
    const uint2* __restrict__ gate4,
    const uint2* __restrict__ up4,
    uint2* __restrict__ out4,
    size_t n4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const uint2 g = gate4[idx];
    const uint2 u = up4[idx];
    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
    const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float r0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
    const float r1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
    const float r2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
    const float r3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(r2), __float2bfloat16(r3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4[idx] = out;
}

__device__ __forceinline__ uint32_t bf16_silu_mul2(uint32_t gp, uint32_t up) {
    const __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162 ub = *reinterpret_cast<const __nv_bfloat162*>(&up);
    const float2 gf = __bfloat1622float2(gb);
    const float2 uf = __bfloat1622float2(ub);
    const float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
    const float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
    const __nv_bfloat162 rb = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    return *reinterpret_cast<const uint32_t*>(&rb);
}

__global__ __launch_bounds__(256)
void bf16_gate_up_silu_strided_vec4_kernel(
    const uint2* __restrict__ gate_tile,
    const uint2* __restrict__ up_tile,
    uint2* __restrict__ dst_bf16,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 g2 = gate_tile[idx];
    const uint2 u2 = up_tile[idx];
    uint2 out;
    out.x = bf16_silu_mul2(g2.x, u2.x);
    out.y = bf16_silu_mul2(g2.y, u2.y);
    dst_bf16[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = out;
}

__global__ __launch_bounds__(256)
void bf16_pair_split_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4,
    float4* __restrict__ y0_4,
    float4* __restrict__ y1_4,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const size_t row_base = size_t(m) * size_t(tile_N4 * 2);
    const uint2 p0 = src4[row_base + size_t(j)];
    const uint2 p1 = src4[row_base + size_t(tile_N4 + j)];
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.y));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.y));
    const size_t dst_off = size_t(m) * size_t(N4) + size_t(n0_4 + j);
    y0_4[dst_off] = make_float4(a0.x, a0.y, a1.x, a1.y);
    y1_4[dst_off] = make_float4(b0.x, b0.y, b1.x, b1.y);
}

__global__ __launch_bounds__(256)
void f32_pair_split_strided_vec4_kernel(
    const float4* __restrict__ src4,
    float4* __restrict__ y0_4,
    float4* __restrict__ y1_4,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const size_t row_base = size_t(m) * size_t(tile_N4 * 2);
    const size_t dst_off = size_t(m) * size_t(N4) + size_t(n0_4 + j);
    y0_4[dst_off] = src4[row_base + size_t(j)];
    y1_4[dst_off] = src4[row_base + size_t(tile_N4 + j)];
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_atomic_f32_kernel(
    const uint2* __restrict__ src4,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int total_pairs, int H)
{
    const int H4 = H >> 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d4 = int(idx - size_t(p) * size_t(H4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float w = tok_w[p];
    float* dst = y_out + size_t(tok_idx[p]) * size_t(H) + size_t(d4 << 2);
    atomicAdd(dst + 0, f0.x * w);
    atomicAdd(dst + 1, f0.y * w);
    atomicAdd(dst + 2, f1.x * w);
    atomicAdd(dst + 3, f1.y * w);
}

// ============================================================================
// Direct-Quant Small-M (2 <= M <= 8) FP32 GEMM
// Reads & dequantizes each weight row ONCE across all M tokens (zero BF16 scratch
// write+read, zero rocBLAS overhead, and exact FP32 parity with M=1 GEMV!).
// ============================================================================
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

__device__ __forceinline__ float dot32_w_x_bf16(const float w[32], const __nv_bfloat16* __restrict__ x32) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 u = x_u4[k];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        const int base = k * 8;
        acc = fmaf(w[base + 0], f0.x,
              fmaf(w[base + 1], f0.y,
              fmaf(w[base + 2], f1.x,
              fmaf(w[base + 3], f1.y,
              fmaf(w[base + 4], f2.x,
              fmaf(w[base + 5], f2.y,
              fmaf(w[base + 6], f3.x,
              fmaf(w[base + 7], f3.y, acc))))))));
    }
    return acc;
}

template <uint32_t TYPE, typename X_T, int MAX_M>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_kernel(
    const uint8_t* __restrict__ W,
    const X_T* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (sizeof(X_T) == 4) {
                    acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
                } else {
                    acc[m] += dot32_w_x_bf16(w, X + size_t(m) * size_t(K) + xoff);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float a = acc[m];
            a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
            if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
        }
    }
}

template <uint32_t TYPE, typename X_T, int MAX_M>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_splitk_kernel(
    const uint8_t* __restrict__ W,
    const X_T* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    float w[32];
    for (int g = tid; g < ng; g += 128) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (sizeof(X_T) == 4) {
                    acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
                } else {
                    acc[m] += dot32_w_x_bf16(w, X + size_t(m) * size_t(K) + xoff);
                }
            }
        }
    }
    __shared__ float s_w[4][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0) s_w[warp][m] = a;
        }
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
void launch_gemm_small_m_impl(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if (M <= 8 && (K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemm_small_m_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            } else {
                ggml_gemm_small_m_bf16_vec8_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 4) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 4><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 4><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else if (M <= 8) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 8><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 8><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 16><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 16><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemm_small_m_bf16_in_impl(const void* W, const __nv_bfloat16* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 4) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 4><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 4><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else if (M <= 8) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 8><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 8><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 16><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 16><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace


void launch_bf16_tile_to_f32_strided_vec4(
    const __nv_bfloat16* y_bf16_scratch, float* y_f32,
    int M, int N, int n0, int tn, cudaStream_t stream)
{
    const size_t tot4 = size_t(M) * size_t(tn >> 2);
    bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_bf16_scratch),
        reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_bf16_gate_up_silu_strided_vec4(
    const __nv_bfloat16* gate_tile_bf16, const __nv_bfloat16* up_tile_bf16,
    __nv_bfloat16* y_bf16_out,
    int M, int N, int n0, int tn, cudaStream_t stream)
{
    const size_t tot4 = size_t(M) * size_t(tn >> 2);
    bf16_gate_up_silu_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_tile_bf16),
        reinterpret_cast<const uint2*>(up_tile_bf16),
        reinterpret_cast<uint2*>(y_bf16_out), M, N >> 2, n0 >> 2, tn >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


// ============================================================================
// Public CPU & GPU Entry Points
// ============================================================================

void dequant_row_cpu(uint32_t type, const void* src, float* dst, int K) {
    DISPATCH_GGML_TYPE(type, dequant_row_cpu_impl, src, dst, K);
}

float vec_dot_cpu(uint32_t type, const void* w_row, const float* x, int K) {
    float out = 0.0f;
    DISPATCH_GGML_TYPE(type, vec_dot_cpu_impl, w_row, x, K, &out);
    return out;
}

void gemv_cpu(uint32_t type, const void* W, const float* x, float* y, int N, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(type, K);
    for (int r = 0; r < N; ++r) {
        y[r] = vec_dot_cpu(type, base + size_t(r) * rb, x, K);
    }
}

void moe_expert_accum_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    uint32_t down_type, const void* down_w,
    const float* x, float* y_accum,
    float weight, int H, int FF)
{
    std::vector<float> inter(static_cast<size_t>(FF));
    const uint8_t* g_base = static_cast<const uint8_t*>(gate_w);
    const uint8_t* u_base = static_cast<const uint8_t*>(up_w);
    const uint8_t* d_base = static_cast<const uint8_t*>(down_w);
    const size_t g_rb = row_bytes(gate_type, H);
    const size_t u_rb = row_bytes(up_type, H);
    const size_t d_rb = row_bytes(down_type, FF);
    for (int j = 0; j < FF; ++j) {
        const float gv = vec_dot_cpu(gate_type, g_base + size_t(j) * g_rb, x, H);
        const float uv = vec_dot_cpu(up_type,   u_base + size_t(j) * u_rb, x, H);
        inter[j] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    for (int r = 0; r < H; ++r) {
        y_accum[r] += weight * vec_dot_cpu(down_type, d_base + size_t(r) * d_rb, inter.data(), FF);
    }
}

void moe_gate_up_silu_rows_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    const float* x, float* inter_out,
    int j0, int j1, int H)
{
    if (j0 >= j1) return;
    float up_tmp[640];
    const int cnt = j1 - j0;
    DISPATCH_GGML_TYPE(gate_type, gemv_rows_cpu_impl, gate_w, x, inter_out, j0, j1, H);
    if (cnt <= 640) {
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, up_tmp - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * up_tmp[j - j0];
        }
    } else {
        std::vector<float> uvec(static_cast<size_t>(cnt));
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, uvec.data() - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * uvec[size_t(j - j0)];
        }
    }
}

void moe_down_accum_rows_cpu(
    uint32_t down_type,
    const void* const* down_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0, int d1, int FF)
{
    if (d0 >= d1 || num_experts <= 0) return;
    DISPATCH_GGML_TYPE(down_type, moe_down_accum_rows_cpu_impl,
                       down_ptrs, weights, inter_all, num_experts, y_out, d0, d1, FF);
}

void launch_ggml_gemv_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int N, int K, cudaStream_t stream, bool add_to_y, float scale)
{
    DISPATCH_GGML_TYPE(type, launch_gemv_impl, W_dev, x_f32, y_f32, N, K, stream, add_to_y, scale);
}

void launch_ggml_gemv_pair_f32(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const float* x_f32, float* y0_f32, float* y1_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if (type0 == type1) {
        DISPATCH_GGML_TYPE(type0, launch_gemv_pair_impl, W0_dev, W1_dev, x_f32, y0_f32, y1_f32, N, K, stream);
        return;
    }
    launch_ggml_gemv_f32(type0, W0_dev, x_f32, y0_f32, N, K, stream, false, 1.0f);
    launch_ggml_gemv_f32(type1, W1_dev, x_f32, y1_f32, N, K, stream, false, 1.0f);
}

bool launch_ggml_q4k_gate_up_silu_f32(
    const void* W_gate_dev, const void* W_up_dev,
    const float* x_f32, float* out_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    const int ng = K >> 5;
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    } else {
        const int blocks = (N + 3) / 4;
        ggml_gemv_pair_warp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
void launch_ggml_gemv_argmax_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* d_scratch,
    int32_t* d_argmax_out, int N, int K, cudaStream_t stream)
{
    if ((K & 255) == 0 && K <= 8192 && N >= 256) {
        DISPATCH_GGML_TYPE(type, launch_gemv_argmax_impl, W_dev, x_f32, d_scratch, d_argmax_out, N, K, stream);
        return;
    }
    // Fallback for tiny/unaligned shapes: materialize logits then argmax via caller's scratch
    launch_ggml_gemv_f32(type, W_dev, x_f32, d_scratch, N, K, stream, false, 1.0f);
    // Simple 1-block argmax fallback
    const int blocks = (N + 255) / 256;
    (void)blocks;
    // Note: callers only invoke launch_ggml_gemv_argmax_f32 for LM head (K=2560, N=248320 -> always hits fast path!)
    throw std::runtime_error("launch_ggml_gemv_argmax_f32: requires K%256==0, K<=6144, N>=256");
}

void launch_ggml_dequant_bf16(
    uint32_t type, const void* W_dev, __nv_bfloat16* dst_bf16,
    int N, int K, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_dequant_bf16_impl, W_dev, dst_bf16, N, K, stream);
}


#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream);

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_quant_bm16_f32in_gfx11_impl(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_quant_bm16_bf16in_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);
#endif

#if !defined(__HIP_PLATFORM_AMD__)
static bool cuda_can_use_bf16_mma();
static bool launch_ggml_bf16_linear_m16_cuda(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);
#endif

void launch_ggml_linear(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M == 1) {
        launch_ggml_gemv_f32(type, W_dev, x_f32, y_f32, N, K, stream, false, 1.0f);
        return;
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (type == uint32_t(GgmlType::BF16) && M >= 2 && M <= 16 && (N & 15) == 0 && (K & 127) == 0 &&
        x_bf16_buf != nullptr && ((reinterpret_cast<uintptr_t>(W_dev) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0) && cuda_can_use_bf16_mma()) {
        const size_t x_elems = size_t(M) * size_t(K);
        if ((x_elems & 3ULL) == 0) {
            const size_t n4 = x_elems >> 2;
            f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
        } else {
            f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        if (launch_ggml_bf16_linear_m16_cuda(W_dev, x_bf16_buf, y_f32, M, N, K, stream)) return;
    }
#endif
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 9 && M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        const size_t x_elems = size_t(M) * size_t(K);
        if ((x_elems & 3ULL) == 0) {
            const size_t n4 = x_elems >> 2;
            f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
        } else {
            f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M >= 9 && M <= 16 && N > 512 && (K & 63) == 0 &&
        type != uint32_t(GgmlType::BF16) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        DISPATCH_GGML_TYPE(type, launch_linear_quant_bm16_f32in_gfx11_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
#endif
    if (M >= 2 && M <= 16 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
    // Convert X [M, K] FP32 -> BF16 (vectorized float4->uint2 when 4-aligned)
    const size_t x_elems = size_t(M) * size_t(K);
    if ((x_elems & 3ULL) == 0) {
        const size_t n4 = x_elems >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
    } else {
        f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    launch_ggml_linear_bf16_in(type, W_dev, x_bf16_buf, y_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

#if !defined(__HIP_PLATFORM_AMD__)
static inline bool ggml_cuda_has_sm80() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    static int cache[32] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    if (dev < 32 && cache[dev] >= 0) return cache[dev] != 0;
    int major = 0;
    const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (major >= 8);
    if (dev < 32) cache[dev] = ok ? 1 : 0;
    return ok;
}
#endif

void launch_ggml_linear_bf16_in(
    uint32_t type, const void* W_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::BF16)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_bf16_bm16_gfx11_impl(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M >= 9 && M <= 16 && N > 512 && (K & 63) == 0 &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        DISPATCH_GGML_TYPE(type, launch_linear_quant_bm16_bf16in_gfx11_impl, W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
#endif
#if !defined(__HIP_PLATFORM_AMD__)
    if (type == uint32_t(GgmlType::BF16) && M >= 1 && M <= 16 && (N & 15) == 0 && (K & 127) == 0) {
        if (launch_ggml_bf16_linear_m16_cuda(W_dev, x_bf16_buf, y_f32, M, N, K, stream)) return;
    }
#endif
    if (M <= 16 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_bf16_in_impl, W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }

    const int max_tile_n = std::max(1, int(w_bf16_scratch_elems / size_t(K)));
    const size_t rb = row_bytes(type, K);
    const uint8_t* w_base = static_cast<const uint8_t*>(W_dev);

#if !defined(__HIP_PLATFORM_AMD__)
    const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                 (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#endif
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* w_ptr = nullptr;
        if (type == uint32_t(GgmlType::BF16)) {
            w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_base + size_t(n0) * rb);
        } else {
            launch_ggml_dequant_bf16(type, w_base + size_t(n0) * rb, w_bf16_scratch, tn, K, stream);
            w_ptr = w_bf16_scratch;
        }
        // Row-major Y[M, tn] = X[M, K] @ W[tn, K]^T  <=>  Col-major Y^T[tn, M] = W^T[tn, K] @ X^T[K, M]
#if !defined(__HIP_PLATFORM_AMD__)
        if (cuda_direct_f32) {
            // On NVIDIA sm_80+, cuBLAS natively writes FP32 strided directly into y_f32 + n0 (ldc = N),
            // avoiding the intermediate y_bf16_scratch round-trip and BF16->F32 conversion kernel.
            cublasStatus_t st = cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tn, M, K,
                &alpha,
                w_ptr, CUDA_R_16BF, K,
                x_bf16_buf, CUDA_R_16BF, K,
                &beta,
                y_f32 + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("launch_ggml_linear(direct_f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
            }
            continue;
        }
#endif
        // Output BF16 with CUBLAS_COMPUTE_32F (avoids rocBLAS BF16->F32 fallback on AMD RDNA3).
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K,
            &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta,
            y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if (((tn & 3) == 0) && ((N & 3) == 0) && ((n0 & 3) == 0)) {
            const size_t tot4 = size_t(M) * size_t(tn >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        } else {
            const size_t y_elems = size_t(M) * size_t(tn);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_f32, M, N, n0, tn);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_linear_pair_bf16_in(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const __nv_bfloat16* x_bf16_buf,
    float* y0_f32, float* y1_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    size_t y_bf16_scratch_elems)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 &&
        type0 == uint32_t(GgmlType::Q4_K) && type1 == uint32_t(GgmlType::Q4_K) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_pair_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(
            W0_dev, W1_dev, x_bf16_buf, y0_f32, y1_f32, M, N, K, stream);
        return;
    }
#endif

    // Cross-platform tiled fused 2N cublasGemmEx: dequantizes W0[tn, K] and W1[tn, K] side-by-side
    // into w_bf16_scratch so X_bf16[M, K] is read ONCE across both projections.
    if (M > 16 && (N & 3) == 0 && cublas != nullptr &&
        w_bf16_scratch != nullptr && y_bf16_scratch != nullptr && y_bf16_scratch_elems > 0 &&
        type0 != uint32_t(GgmlType::BF16) && type1 != uint32_t(GgmlType::BF16) &&
        std::getenv("NEFON_NO_FUSED_PAIR_BF16") == nullptr) {
#if !defined(__HIP_PLATFORM_AMD__)
        const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                     (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#else
        const bool cuda_direct_f32 = false;
#endif
        const size_t tn_w = w_bf16_scratch_elems / (2ULL * size_t(K));
        const size_t y_per_tn = size_t(M) * (cuda_direct_f32 ? 4ULL : 2ULL);
        const size_t tn_y = y_bf16_scratch_elems / y_per_tn;
        const int max_tile_n = int(std::min<size_t>(size_t(N), std::min(tn_w, tn_y))) & ~3;
        if (max_tile_n >= 64) {
            const size_t rb0 = row_bytes(type0, K);
            const size_t rb1 = row_bytes(type1, K);
            const uint8_t* w0_base = static_cast<const uint8_t*>(W0_dev);
            const uint8_t* w1_base = static_cast<const uint8_t*>(W1_dev);
            const float alpha = 1.0f, beta = 0.0f;
            for (int n0 = 0; n0 < N; n0 += max_tile_n) {
                const int tn = std::min(max_tile_n, N - n0);
                launch_ggml_dequant_bf16(type0, w0_base + size_t(n0) * rb0, w_bf16_scratch, tn, K, stream);
                launch_ggml_dequant_bf16(type1, w1_base + size_t(n0) * rb1, w_bf16_scratch + size_t(tn) * size_t(K), tn, K, stream);
                const size_t tot4 = size_t(M) * size_t(tn >> 2);
                if (cuda_direct_f32) {
                    float* y_pair_f32 = reinterpret_cast<float*>(y_bf16_scratch);
                    cublasStatus_t st = cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tn * 2, M, K, &alpha,
                        w_bf16_scratch, CUDA_R_16BF, K,
                        x_bf16_buf, CUDA_R_16BF, K, &beta,
                        y_pair_f32, CUDA_R_32F, tn * 2,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("launch_ggml_linear_pair_bf16_in(f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
                    }
                    f32_pair_split_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(y_pair_f32),
                        reinterpret_cast<float4*>(y0_f32),
                        reinterpret_cast<float4*>(y1_f32),
                        M, N >> 2, n0 >> 2, tn >> 2);
                } else {
                    cublasStatus_t st = cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tn * 2, M, K, &alpha,
                        w_bf16_scratch, CUDA_R_16BF, K,
                        x_bf16_buf, CUDA_R_16BF, K, &beta,
                        y_bf16_scratch, CUDA_R_16BF, tn * 2,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("launch_ggml_linear_pair_bf16_in: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
                    }
                    bf16_pair_split_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const uint2*>(y_bf16_scratch),
                        reinterpret_cast<float4*>(y0_f32),
                        reinterpret_cast<float4*>(y1_f32),
                        M, N >> 2, n0 >> 2, tn >> 2);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            return;
        }
    }

    launch_ggml_linear_bf16_in(type0, W0_dev, x_bf16_buf, y0_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
    launch_ggml_linear_bf16_in(type1, W1_dev, x_bf16_buf, y1_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

bool launch_ggml_linear_gate_up_silu_bf16_in(
    uint32_t type_gate, const void* W_gate_dev,
    uint32_t type_up, const void* W_up_dev,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* gate_tile_bf16, __nv_bfloat16* up_tile_bf16,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 16 || N <= 0 || K <= 0 || (N & 3) != 0) return false;
    if (!cublas || !w_bf16_scratch || !gate_tile_bf16 || !up_tile_bf16) return false;
    if (std::getenv("NEFON_NO_FUSED_BF16_GU") != nullptr) return false;

    int max_tile_n = int(std::min<size_t>(size_t(N), w_bf16_scratch_elems / size_t(K))) & ~3;
    if (max_tile_n < 4) return false;
    // Keep per-tile gate+up BF16 footprints L2-cache-friendly (<= 4096 cols at large M)
    if (M >= 128 && max_tile_n > 4096) max_tile_n = 4096;

    const size_t rb_g = row_bytes(type_gate, K);
    const size_t rb_u = row_bytes(type_up, K);
    const uint8_t* wg_base = static_cast<const uint8_t*>(W_gate_dev);
    const uint8_t* wu_base = static_cast<const uint8_t*>(W_up_dev);
    const float alpha = 1.0f, beta = 0.0f;

    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* wg_ptr = nullptr;
        if (type_gate == uint32_t(GgmlType::BF16)) {
            wg_ptr = reinterpret_cast<const __nv_bfloat16*>(wg_base + size_t(n0) * rb_g);
        } else {
            launch_ggml_dequant_bf16(type_gate, wg_base + size_t(n0) * rb_g, w_bf16_scratch, tn, K, stream);
            wg_ptr = w_bf16_scratch;
        }
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            wg_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            gate_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_gate_up_silu_bf16_in(gate): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }

        const __nv_bfloat16* wu_ptr = nullptr;
        if (type_up == uint32_t(GgmlType::BF16)) {
            wu_ptr = reinterpret_cast<const __nv_bfloat16*>(wu_base + size_t(n0) * rb_u);
        } else {
            launch_ggml_dequant_bf16(type_up, wu_base + size_t(n0) * rb_u, w_bf16_scratch, tn, K, stream);
            wu_ptr = w_bf16_scratch;
        }
        st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            wu_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            up_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_gate_up_silu_bf16_in(up): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }

        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_gate_up_silu_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(gate_tile_bf16),
            reinterpret_cast<const uint2*>(up_tile_bf16),
            reinterpret_cast<uint2*>(y_bf16_out),
            M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    return true;
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if ((n & 3ULL) == 0) {
        const size_t n4 = n >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_linear_tiled_m(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, int tile_m,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= tile_m || size_t(N) * size_t(K) > w_bf16_scratch_elems) {
        for (int off = 0; off < M; off += tile_m) {
            const int m = std::min(tile_m, M - off);
            launch_ggml_linear(type, W_dev, x_f32 + size_t(off) * size_t(K),
                               y_f32 + size_t(off) * size_t(N), m, N, K,
                               x_bf16_buf, w_bf16_scratch, w_bf16_scratch_elems,
                               y_bf16_scratch, cublas, stream);
        }
        return;
    }

    // Dequantize W[N, K] ONCE into w_bf16_scratch, then stream X/Y in tile_m slices!
    const __nv_bfloat16* w_ptr = nullptr;
    if (type == uint32_t(GgmlType::BF16)) {
        w_ptr = reinterpret_cast<const __nv_bfloat16*>(W_dev);
    } else {
        launch_ggml_dequant_bf16(type, W_dev, w_bf16_scratch, N, K, stream);
        w_ptr = w_bf16_scratch;
    }

#if !defined(__HIP_PLATFORM_AMD__)
    const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                 (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#endif
    const float alpha = 1.0f, beta = 0.0f;
    for (int off = 0; off < M; off += tile_m) {
        const int m = std::min(tile_m, M - off);
        const float* x_s = x_f32 + size_t(off) * size_t(K);
        float* y_s = y_f32 + size_t(off) * size_t(N);
        launch_f32_to_bf16(x_s, x_bf16_buf, size_t(m) * size_t(K), stream);
#if !defined(__HIP_PLATFORM_AMD__)
        if (cuda_direct_f32) {
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, m, K, &alpha,
                w_ptr, CUDA_R_16BF, K,
                x_bf16_buf, CUDA_R_16BF, K, &beta,
                y_s, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("launch_ggml_linear_tiled_m(direct_f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
            }
            continue;
        }
#endif
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, m, K, &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            y_bf16_scratch, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_tiled_m: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if ((N & 3) == 0) {
            const size_t tot4 = size_t(m) * size_t(N >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_s), m, N >> 2, 0, N >> 2);
        } else {
            const size_t y_elems = size_t(m) * size_t(N);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_s, m, N, 0, N);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_embed_lookup(
    uint32_t type, const void* embd_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int H, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_embed_impl, embd_dev, d_token_ids, out_f32, M, H, stream);
}

void launch_ggml_moe_gate_up_silu_m1(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const float* x_f32, float* inter_f32,
    int num_active, int H, int FF, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_same_impl,
                           d_gate_ptrs, d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_only_impl,
                           d_gate_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_up_mul_impl,
                           d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    }
}

void launch_ggml_moe_down_accum_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs, const float* d_weights,
    const float* inter_f32, float* y_out_f32,
    int num_active, int H, int FF, bool add_to_y, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_down_impl,
                       d_down_ptrs, d_weights, inter_f32, y_out_f32, num_active, H, FF, add_to_y, d_num_active, stream);
}

void launch_ggml_moe_expert_multi_m(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    uint32_t down_type, const void* down_dev,
    const float* x_f32, float* y_out_f32,
    const int32_t* d_tok_idx, const float* d_tok_weight,
    int cnt, int H, int FF,
    __nv_bfloat16* scratch_bf16,
    float* /*scratch_f32*/,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (cnt <= 0) return;
    // Fast direct-quant path for small token counts per expert (typical for 512-expert MoE prefill!)
    if (cnt <= 8) {
        float* inter = reinterpret_cast<float*>(scratch_bf16);
        if (gate_type == up_type) {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_small_same_impl,
                               gate_dev, up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, stream);
        } else {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_proj_small_impl,
                               gate_dev, x_f32, d_tok_idx, inter, cnt, H, FF, false, stream);
            DISPATCH_GGML_TYPE(up_type, launch_moe_proj_small_impl,
                               up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, true, stream);
        }
        DISPATCH_GGML_TYPE(down_type, launch_moe_down_scatter_small_impl,
                           down_dev, inter, d_tok_idx, d_tok_weight, y_out_f32, cnt, H, FF, stream);
        return;
    }
    // Partition scratch_bf16:
    //   x_g    [cnt, H]
    //   gate_o [cnt, FF]
    //   up_o   [cnt, FF]
    //   w_buf  [H * FF]  (reused for gate [FF, H], up [FF, H], down [H, FF])
    //   y_g    [cnt, H]  (aliased over x_g after gate & up finish!)
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(cnt) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(cnt) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(cnt) * size_t(FF);

    const size_t x_n = size_t(cnt) * size_t(H);
    gather_rows_f32_to_bf16_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_f32, d_tok_idx, x_g, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 1. Gate: [cnt, FF] = x_g[cnt, H] @ gate[FF, H]^T
    launch_ggml_dequant_bf16(gate_type, gate_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 gate_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 2. Up: [cnt, FF] = x_g[cnt, H] @ up[FF, H]^T
    launch_ggml_dequant_bf16(up_type, up_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 up_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. SiLU(gate) * up -> gate_o
    const size_t f_n = size_t(cnt) * size_t(FF);
    silu_mul_bf16_kernel<<<int((f_n + 255) / 256), 256, 0, stream>>>(gate_o, up_o, gate_o, f_n);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4. Down: y_g[cnt, H] = gate_o[cnt, FF] @ down[H, FF]^T (reuse x_g as y_g!)
    launch_ggml_dequant_bf16(down_type, down_dev, w_buf, H, FF, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
                 w_buf, CUDA_R_16BF, FF, gate_o, CUDA_R_16BF, FF, &beta,
                 x_g, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. Weighted scatter-add into y_out_f32[tok_idx[t], :]
    scatter_weighted_add_bf16_to_f32_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_g, d_tok_idx, d_tok_weight, y_out_f32, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_batched_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_pair_gate_ptrs,
    const void* const* d_pair_up_ptrs,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_pairs, int H, int FF, cudaStream_t stream)
{
    if (num_pairs <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_gate_up_same_impl,
                           d_pair_gate_ptrs, d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32,
                           num_pairs, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_proj_impl,
                           d_pair_gate_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_batched_proj_impl,
                           d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, true, stream);
    }
}

void launch_ggml_moe_batched_down_accum(
    uint32_t down_type,
    const void* const* d_tok_down_ptrs,
    const int32_t* d_tok_pair_idx,
    const float* d_tok_weights,
    const int32_t* d_tok_offsets,
    const float* inter_f32, float* y_out_f32,
    int M, int H, int FF, cudaStream_t stream)
{
    if (M <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_batched_down_impl,
                       d_tok_down_ptrs, d_tok_pair_idx, d_tok_weights, d_tok_offsets,
                       inter_f32, y_out_f32, M, H, FF, stream);
}

void launch_ggml_moe_grouped_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_tile_gate_ptrs,
    const void* const* d_tile_up_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_gate_up_same_impl,
                           d_tile_gate_ptrs, d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt,
                           d_pair_tok, x_f32, inter_f32, num_tiles, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_proj_impl,
                           d_tile_gate_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_grouped_proj_impl,
                           d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, true, stream);
    }
}

void launch_ggml_moe_grouped_down_accum(
    uint32_t down_type,
    const void* const* d_tile_down_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* inter_f32, float* y_out_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_grouped_down_impl,
                       d_tile_down_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                       d_pair_w, inter_f32, y_out_f32, num_tiles, H, FF, stream);
}

void launch_ggml_moe_batched_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int* h_pair_off,
    const int* h_cnt,
    int B, int total_pairs,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* x_f32, float* y_out_f32,
    int H, int FF,
    __nv_bfloat16* scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (B <= 0 || total_pairs <= 0) return;
    // Scratch layout (guaranteed <= 55 MiB < 64 MiB for B <= 12, total_pairs <= 2048):
    //   x_g    [total_pairs, H]   (aliased with y_g after gate+up finish!)
    //   gate_o [total_pairs, FF]
    //   up_o   [total_pairs, FF]
    //   w_buf  [B, H * FF]
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(total_pairs) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(total_pairs) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(total_pairs) * size_t(FF);
    const size_t w_stride = size_t(H) * size_t(FF);

    // 1. Vectorized gather X[pair_tok] F32 -> x_g BF16 (1 launch for all B experts!)
    const size_t x_n4 = size_t(total_pairs) * size_t(H >> 2);
    gather_rows_f32_to_bf16_vec4_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x_f32), d_pair_tok, reinterpret_cast<uint2*>(x_g), total_pairs, H >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 2. Batch-dequant all B gate matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(gate_type, launch_dequant_batch_bf16_impl, d_gate_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: gate GEMM failed");
        }
    }

    // 3. Batch-dequant all B up matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(up_type, launch_dequant_batch_bf16_impl, d_up_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            up_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: up GEMM failed");
        }
    }

    // 4. Vectorized fused SiLU(gate) * up across all pairs in 1 launch!
    const size_t i_n4 = (size_t(total_pairs) * size_t(FF)) >> 2;
    silu_mul_bf16_vec4_kernel<<<int((i_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_o), reinterpret_cast<const uint2*>(up_o),
        reinterpret_cast<uint2*>(gate_o), i_n4);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 5. Batch-dequant all B down matrices in 1 launch + B back-to-back BF16 WMMA GEMMs -> y_g (aliased over x_g)!
    DISPATCH_GGML_TYPE(down_type, launch_dequant_batch_bf16_impl, d_down_ptrs, w_buf, B, H, FF, stream);
    __nv_bfloat16* y_g = x_g;
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, FF,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF, &beta,
            y_g + size_t(off) * size_t(H), CUDA_R_16BF, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: down GEMM failed");
        }
    }

    // 6. Single vectorized atomic scatter-add into y_out_f32!
    scatter_weighted_add_bf16_atomic_f32_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_g), d_pair_tok, d_pair_w, y_out_f32, total_pairs, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
namespace {

__device__ __forceinline__ void prefetch_q4k_pair_u4(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, uint4& hdr, uint4& my_q)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    hdr = *reinterpret_cast<const uint4*>(b);
    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
}

__device__ __forceinline__ void unpack_q4k_pair_u4_to_bf16_lds(
    int k0, int b_g, uint4 hdr, uint4 my_q, __nv_bfloat16* __restrict__ dst)
{
    const int g32 = (k0 >> 5) + b_g;
    const int ib = g32 & 7;
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    const float ds = d * float(sc);
    const float dm = dmin * float(m);

    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    float vals[32];
    const int nib_shift = b_g * 4;
    auto unpack4 = [&](uint32_t w, int base) {
        vals[base + 0] = ds * float((w >> (0  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 1] = ds * float((w >> (8  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 2] = ds * float((w >> (16 + nib_shift)) & 0x0Fu) - dm;
        vals[base + 3] = ds * float((w >> (24 + nib_shift)) & 0x0Fu) - dm;
    };
    unpack4(q0.x, 0);
    unpack4(q0.y, 4);
    unpack4(q0.z, 8);
    unpack4(q0.w, 12);
    unpack4(q1.x, 16);
    unpack4(q1.y, 20);
    unpack4(q1.z, 24);
    unpack4(q1.w, 28);
    store_f32x32_to_bf16_lds(vals, dst);
}

__device__ __forceinline__ void dequant_q4k_pair_u4_to_bf16_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, __nv_bfloat16* __restrict__ dst)
{
    uint4 hdr, my_q;
    prefetch_q4k_pair_u4(w_row_ptr, k0, b_g, hdr, my_q);
    unpack_q4k_pair_u4_to_bf16_lds(k0, b_g, hdr, my_q, dst);
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = (tid < 128) ? (W + size_t(min(cta_n + b_r, N - 1)) * rbytes) : nullptr;

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 + l16][ks * 16]);
                const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                acc1 = wmma_bf16_16x16x16(a, b1, acc1);
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
            if (n1 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)] = acc1[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_bn128_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 128;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (64 cols of N each -> 128)

    const int b_r = tid >> 1; // 0..127
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, &s_B[b_r][b_g * 32]);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, &s_B[b_r][b_g * 32]);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 + l16;
    const int n1 = n0 + 16;
    const int n2 = n0 + 32;
    const int n3 = n0 + 48;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr = Y_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) yr[n0] = acc0[i];
            if (n1 < N) yr[n1] = acc1[i];
            if (n2 < N) yr[n2] = acc2[i];
            if (n3 < N) yr[n3] = acc3[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_pair_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W0 : W1;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_B0[b_r][b_g * 32] : &s_B1[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc0_w1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W0) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W1) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, s_B_dst);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr0 = Y0_f32 + size_t(m_idx) * size_t(N);
            float* yr1 = Y1_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) { yr0[n0] = acc0_w0[i]; yr1[n0] = acc0_w1[i]; }
            if (n1 < N) { yr0[n1] = acc1_w0[i]; yr1[n1] = acc1_w1[i]; }
        }
    }
}

__device__ __forceinline__ void dequant_q4k_pair_u4_to_u8_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g,
    uint8_t* __restrict__ dst, float& out_ds, float& out_dm)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    out_ds = d * float(sc);
    out_dm = dmin * float(m);

    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    const uint4 my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    const int shift = b_g * 4;
    uint4 u0, u1;
    u0.x = (q0.x >> shift) & 0x0F0F0F0Fu;
    u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
    u0.z = (q0.z >> shift) & 0x0F0F0F0Fu;
    u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
    u1.x = (q1.x >> shift) & 0x0F0F0F0Fu;
    u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
    u1.z = (q1.z >> shift) & 0x0F0F0F0Fu;
    u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
    *reinterpret_cast<uint4*>(dst)      = u0;
    *reinterpret_cast<uint4*>(dst + 16) = u1;
}

__device__ __forceinline__ void quant_x_bf16_to_i8_lds(
    const __nv_bfloat16* __restrict__ X_bf16,
    int M, int K, int k0, int tid,
    int8_t s_A[16][72], float s_xs[16][2], float s_xsum[16][2])
{
    const int mg  = tid >> 2; // 0..31 -> (row 0..15, grp 0..1)
    const int sub = tid & 3;  // 0..3  -> 8 elements each
    const int a_r = mg >> 1;  // 0..15
    const int a_g = mg & 1;   // 0..1
    const __nv_bfloat16* xp = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K) + size_t(k0 + a_g * 32 + sub * 8);
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __bfloat1622float2(b2[j]);
        f[j * 2 + 0] = p.x;
        f[j * 2 + 1] = p.y;
        mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    const float inv_xs = 1.0f / xs;
    int8_t q[8];
    int qsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
        q[j] = static_cast<int8_t>(qi);
        qsum += qi;
    }
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    *reinterpret_cast<uint2*>(&s_A[a_r][a_g * 32 + sub * 8]) = *reinterpret_cast<const uint2*>(q);
    if (sub == 0) {
        s_xs[a_r][a_g] = xs;
        s_xsum[a_r][a_g] = float(qsum) * xs;
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3; // 0..31
    const int b_g = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int mg  = tid >> 1; // 0..127
    const int sub = tid & 1;  // 0..1
    const int a_r = mg >> 3;  // 0..15
    const int a_g = mg & 7;   // 0..7
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint4 my_q = make_uint4(0, 0, 0, 0);
    uint4 xv0 = make_uint4(0, 0, 0, 0);
    uint4 xv1 = make_uint4(0, 0, 0, 0);
    if (sb_start < sb_end) {
        const uint8_t* blk0 = w_row_ptr + size_t(sb_start) * 144;
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk0);
        my_q = *reinterpret_cast<const uint4*>(blk0 + 16 + b_g * 16);
        const __nv_bfloat16* xp0 = x_base + size_t(sb_start * 256 + a_g * 32 + sub * 16);
        xv0 = *reinterpret_cast<const uint4*>(xp0);
        xv1 = *reinterpret_cast<const uint4*>(xp0 + 8);
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;

        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }
        __syncthreads();

        uint4 hdr_next = make_uint4(0, 0, 0, 0);
        uint4 my_q_next = make_uint4(0, 0, 0, 0);
        uint4 xv0_next = make_uint4(0, 0, 0, 0);
        uint4 xv1_next = make_uint4(0, 0, 0, 0);
        if (sb + 1 < sb_end) {
            const uint8_t* blk_n = w_row_ptr + size_t(sb + 1) * 144;
            if (b_g == 0) hdr_next = *reinterpret_cast<const uint4*>(blk_n);
            my_q_next = *reinterpret_cast<const uint4*>(blk_n + 16 + b_g * 16);
            const __nv_bfloat16* xpn = x_base + size_t((sb + 1) * 256 + a_g * 32 + sub * 16);
            xv0_next = *reinterpret_cast<const uint4*>(xpn);
            xv1_next = *reinterpret_cast<const uint4*>(xpn + 8);
        }

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        hdr = hdr_next; my_q = my_q_next; xv0 = xv0_next; xv1 = xv1_next;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wk][wn][lane][i] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float tot = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] + s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], tot);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = tot;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm64_bn64_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B[64][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 2; // 0..1 (32 M-rows per warp)
    const int wn    = warp & 3;  // 0..3 (16 N-cols per warp)

    const int row   = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3 (2 sub-blocks per thread)
    const int leader = tid & ~3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + row, N - 1)) * rbytes;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + row, M - 1)) * size_t(K);

    float acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;
    }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(p * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(p * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[row][p * 2 + 0] = d * float(sc0);
        s_dm[row][p * 2 + 0] = dmin * float(m0);
        s_ds[row][p * 2 + 1] = d * float(sc1);
        s_dm[row][p * 2 + 1] = dmin * float(m1);

        const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 0);
        const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 16);
        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 48]) = u3;

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[row][g] = xs;
            s_xsum[row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int a_row = wm * 32 + mt * 16 + l16;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_loc = wm * 32 + mt * 16 + 2 * i + hi;
                    acc[mt][i] += (s_xs[m_loc][g] * ds) * float(iacc[i]) - dm * s_xsum[m_loc][g];
                }
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = cta_m + wm * 32 + mt * 16 + 2 * i + hi;
                if (m_idx < M) {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[mt][i];
                }
            }
        }
    }
}

template <bool FUSED_SILU>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm64_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B0[32][264];
    __shared__ uint8_t s_B1[32][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds0[32][8], s_dm0[32][8];
    __shared__ float   s_ds1[32][8], s_dm1[32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 M-rows per warp)
    const int wn    = warp & 1;  // 0..1 (16 N-cols per warp)

    const int b_r    = tid >> 3; // 0..31
    const int b_g    = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_row = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + a_row, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto load_w_tile = [&](const uint8_t* w_ptr, uint8_t s_B[32][264],
                           float s_ds[32][8], float s_dm[32][8], int sb) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
    };

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        load_w_tile(w0_ptr, s_B0, s_ds0, s_dm0, sb);
        load_w_tile(w1_ptr, s_B1, s_ds1, s_dm1, sb);

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[a_row][g] = xs;
            s_xsum[a_row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int a_r = wm * 16 + l16;
        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc0 = wmma_iu8_16x16x16(a0, b00, iacc0);
            iacc0 = wmma_iu8_16x16x16(a1, b01, iacc0);
            iacc1 = wmma_iu8_16x16x16(a0, b10, iacc1);
            iacc1 = wmma_iu8_16x16x16(a1, b11, iacc1);
            const float ds0 = s_ds0[col][g], dm0 = s_dm0[col][g];
            const float ds1 = s_ds1[col][g], dm1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_loc = wm * 16 + 2 * i + hi;
                const float xs = s_xs[m_loc][g];
                const float xsum = s_xsum[m_loc][g];
                acc0[i] += (xs * ds0) * float(iacc0[i]) - dm0 * xsum;
                acc1[i] += (xs * ds1) * float(iacc1[i]) - dm1 * xsum;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                if constexpr (FUSED_SILU) {
                    const float g = acc0[i];
                    const float silu_g = g / (1.0f + __expf(-g));
                    out_bf16[off] = __float2bfloat16(silu_g * acc1[i]);
                } else {
                    Y0_f32[off] = acc0[i];
                    Y1_f32[off] = acc1[i];
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds[64][2];
    __shared__ float   s_dm[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds_v = 0.0f, dm_v = 0.0f;
        dequant_q4k_pair_u4_to_u8_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32], ds_v, dm_v);
        s_ds[b_r][b_g] = ds_v;
        s_dm[b_r][b_g] = dm_v;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        // 1) Quantize X [16, 256] + load W_gate [32, 256]
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        const uint8_t* blk_g = wg_row + size_t(sb) * 144;
        const uint8_t* blk_u = wu_row + size_t(sb) * 144;
        uint4 hdr_g = make_uint4(0, 0, 0, 0);
        uint4 hdr_u = make_uint4(0, 0, 0, 0);
        if (b_g == 0) {
            hdr_g = *reinterpret_cast<const uint4*>(blk_g);
            hdr_u = *reinterpret_cast<const uint4*>(blk_u);
        }
        const uint4 my_qg = *reinterpret_cast<const uint4*>(blk_g + 16 + b_g * 16);
        const uint4 my_qu = *reinterpret_cast<const uint4*>(blk_u + 16 + b_g * 16);

        auto unpack_sb_u8 = [&](uint4 hdr, const uint4& my_q) {
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        unpack_sb_u8(hdr_g, my_qg);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_g[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        // 2) Unpack prefetched W_up [32, 256] from registers into shared s_B
        unpack_sb_u8(hdr_u, my_qu);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_u[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    float g_tot[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_g[i];
    __syncthreads();
    if (wk == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            g_tot[i] = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                       s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_u[i];
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float g = g_tot[i];
                    const float u = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                                    s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    const float silu = g / (1.0f + __expf(-g));
                    out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * u);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_Bg[64][72];
    __shared__ uint8_t s_Bu[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_dsg[64][2], s_dmg[64][2];
    __shared__ float   s_dsu[64][2], s_dmu[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        float dsg = 0, dmg = 0, dsu = 0, dmu = 0;
        dequant_q4k_pair_u4_to_u8_lds(wg_row, k0, b_g, &s_Bg[b_r][b_g * 32], dsg, dmg);
        dequant_q4k_pair_u4_to_u8_lds(wu_row, k0, b_g, &s_Bu[b_r][b_g * 32], dsu, dmu);
        s_dsg[b_r][b_g] = dsg; s_dmg[b_r][b_g] = dmg;
        s_dsu[b_r][b_g] = dsu; s_dmu[b_r][b_g] = dmu;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t bg0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 0]));
            const wmma_iu8x16_t bg1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 16]));
            const wmma_iu8x16_t bu0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 0]));
            const wmma_iu8x16_t bu1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 16]));
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, bg0, ig);
            ig = wmma_iu8_16x16x16(a1, bg1, ig);
            iu = wmma_iu8_16x16x16(a0, bu0, iu);
            iu = wmma_iu8_16x16x16(a1, bu1, iu);
            const float dsg_c = s_dsg[col][g], dmg_c = s_dmg[col][g];
            const float dsu_c = s_dsu[col][g], dmu_c = s_dmu[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc_g[i] += (xs_m * dsg_c) * float(ig[i]) - dmg_c * xsum_m;
                acc_u[i] += (xs_m * dsu_c) * float(iu[i]) - dmu_c * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3; // 0..15
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
        } else {
            float vals[32];
            dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
            store_f32x32_to_bf16_lds(vals, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                } else {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
                }
            }
        }
    }
}


template <uint32_t TYPE, bool SPLIT_K, bool T32 = false>
__global__ __launch_bounds__(64)
void ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[32][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int a_r0 = tid >> 2;
    const int a_k8 = (tid & 3) * 2;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w0_row) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(w1_row) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32]);
                dequant_q4k_pair_u4_to_bf16_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32]);
            } else {
                float v0[32], v1[32];
                dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
                dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
                store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
                store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
            }
        } else {
            float v0[32], v1[32];
            dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
            dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
            store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
            store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
        }
        const int k8 = (k0 >> 3) + a_k8;
        *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])       = x_row[k8];
        *reinterpret_cast<uint4*>(&s_A[a_r0][(a_k8 + 1) * 8]) = x_row[k8 + 1];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B0[warp * 16 + l16][ks * 16]);
            const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B1[warp * 16 + l16][ks * 16]);
            acc0 = wmma_bf16_16x16x16(a, b0, acc0);
            acc1 = wmma_bf16_16x16x16(a, b1, acc1);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if ((reinterpret_cast<uintptr_t>(wg_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wg_row, k0, b_g, s_B_dst);
        } else {
            float vg[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wg_row, (k0 >> 5) + b_g, vg);
            store_f32x32_to_bf16_lds(vg, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_g = wmma_bf16_16x16x16(a, bg, acc_g);
        }
        __syncthreads();

        if ((reinterpret_cast<uintptr_t>(wu_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wu_row, k0, b_g, s_B_dst);
        } else {
            float vu[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wu_row, (k0 >> 5) + b_g, vu);
            store_f32x32_to_bf16_lds(vu, s_B_dst);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_u = wmma_bf16_16x16x16(a, bu, acc_u);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

} // namespace


template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B0[64][72];
    __shared__ uint8_t s_B1[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds0[64][2], s_dm0[64][2];
    __shared__ float   s_ds1[64][2], s_dm1[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds0 = 0, dm0 = 0, ds1 = 0, dm1 = 0;
        dequant_q4k_pair_u4_to_u8_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32], ds0, dm0);
        dequant_q4k_pair_u4_to_u8_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32], ds1, dm1);
        s_ds0[b_r][b_g] = ds0; s_dm0[b_r][b_g] = dm0;
        s_ds1[b_r][b_g] = ds1; s_dm1[b_r][b_g] = dm1;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t i0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t i1 = {0, 0, 0, 0, 0, 0, 0, 0};
            i0 = wmma_iu8_16x16x16(a0, b00, i0);
            i0 = wmma_iu8_16x16x16(a1, b01, i0);
            i1 = wmma_iu8_16x16x16(a0, b10, i1);
            i1 = wmma_iu8_16x16x16(a1, b11, i1);
            const float d0 = s_ds0[col][g], m0 = s_dm0[col][g];
            const float d1 = s_ds1[col][g], m1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc0[i] += (xs_m * d0) * float(i0[i]) - m0 * xsum_m;
                acc1[i] += (xs_m * d1) * float(i1[i]) - m1 * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_linear_bf16_bm16_bn64_gfx11_kernel(
    const __nv_bfloat16* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r  = tid >> 1; // 0..63
    const int b_k8 = (tid & 1) * 4; // 0 or 4
    const uint4* w_row = reinterpret_cast<const uint4*>(W_dev + size_t(min(cta_n + b_r, N - 1)) * size_t(K));

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int wk8 = (k0 >> 3) + b_k8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint4*>(&s_B[b_r][(b_k8 + j) * 8]) = w_row[wk8 + j];
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    dim3 grid((N + 63) / 64);
    ggml_linear_bf16_bm16_bn64_gfx11_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE, typename X_T, int BK>
__global__ __launch_bounds__((BK == 128) ? 128 : 64)
void ggml_linear_quant_bm16_bn32_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const X_T* __restrict__ X_in,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = BK + 8;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[32][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r   = (BK == 128) ? (tid >> 2) : (tid >> 1); // 0..31
    const int g_off = (BK == 128) ? (tid & 3)  : (tid & 1);  // 0..3 or 0..1
    const bool b_valid = (cta_n + b_r) < N;
    const uint8_t* w_row = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r   = (BK == 128) ? (tid >> 3) : (tid >> 2); // 0..15
    const int a_k16 = (BK == 128) ? (tid & 7)  : (tid & 3);  // 0..7 or 0..3
    const bool a_valid = a_r < M;
    const X_T* x_row = X_in + size_t(min(a_r, M - 1)) * size_t(K);

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    auto fast_bf16x2 = [](float a, float b) -> uint32_t {
        const uint32_t ua = __float_as_uint(a);
        const uint32_t ub = __float_as_uint(b);
        const uint32_t ba = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
        const uint32_t bb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
        return ba | (bb << 16);
    };

    auto store_b32 = [&](int dst_k, const float vals[32]) {
        uint4* sb4 = reinterpret_cast<uint4*>(&s_B[b_r][dst_k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 out;
            out.x = fast_bf16x2(vals[j * 8 + 0], vals[j * 8 + 1]);
            out.y = fast_bf16x2(vals[j * 8 + 2], vals[j * 8 + 3]);
            out.z = fast_bf16x2(vals[j * 8 + 4], vals[j * 8 + 5]);
            out.w = fast_bf16x2(vals[j * 8 + 6], vals[j * 8 + 7]);
            sb4[j] = out;
        }
    };

    auto load_a16 = [&](int k_base_elem) {
        uint4 a_u4_0 = {0, 0, 0, 0};
        uint4 a_u4_1 = {0, 0, 0, 0};
        if (a_valid) {
            const int base_k8 = (k_base_elem >> 3) + a_k16 * 2;
            if constexpr (sizeof(X_T) == 2) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
                a_u4_0 = x_u4[base_k8 + 0];
                a_u4_1 = x_u4[base_k8 + 1];
            } else {
                const float4* x_f4 = reinterpret_cast<const float4*>(x_row);
                auto cvt = [&](float4 v0, float4 v1) -> uint4 {
                    uint4 u;
                    u.x = fast_bf16x2(v0.x, v0.y);
                    u.y = fast_bf16x2(v0.z, v0.w);
                    u.z = fast_bf16x2(v1.x, v1.y);
                    u.w = fast_bf16x2(v1.z, v1.w);
                    return u;
                };
                a_u4_0 = cvt(x_f4[base_k8 * 2 + 0], x_f4[base_k8 * 2 + 1]);
                a_u4_1 = cvt(x_f4[base_k8 * 2 + 2], x_f4[base_k8 * 2 + 3]);
            }
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k16 * 16 + 0]) = a_u4_0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k16 * 16 + 8]) = a_u4_1;
    };

    const int n_warp = (BK == 128) ? (warp & 1) : warp;
    const int k_warp = (BK == 128) ? (warp >> 1) : 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (b_valid) {
            float vals[32];
            dequant_group32<TYPE>(w_row, (k0 >> 5) + g_off, vals);
            store_b32(g_off * 32, vals);
        }
        load_a16(k0);
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_tile = (k_warp * 4 + ks) * 16;
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][k_tile]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[n_warp * 16 + l16][k_tile]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    if constexpr (BK == 128) {
        float* s_red = reinterpret_cast<float*>(&s_A[0][0]);
        const int n_local = n_warp * 16 + l16;
        if (k_warp == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                s_red[m_idx * 32 + n_local] = acc[i];
            }
        }
        __syncthreads();
        if (k_warp == 0) {
            const int n0 = cta_n + n_local;
            if (n0 < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    if (m_idx < M) {
                        Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i] + s_red[m_idx * 32 + n_local];
                    }
                }
            }
        }
    } else {
        const int n0 = cta_n + warp * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
                }
            }
        }
    }
}

template <uint32_t TYPE>
void launch_linear_quant_bm16_f32in_gfx11_impl(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    dim3 grid((N + 31) / 32);
    if ((K & 127) == 0) {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, float, 128><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_f32, y_f32, M, N, K, rb);
    } else {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, float, 64><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_f32, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_linear_quant_bm16_bf16in_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    dim3 grid((N + 31) / 32);
    if ((K & 127) == 0) {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, __nv_bfloat16, 128><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    } else {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, __nv_bfloat16, 64><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red0[4][2][32][8];
    __shared__ float   s_red1[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        auto load_sb_u8 = [&](const uint8_t* w_row) {
            const uint8_t* blk = w_row + size_t(sb) * 144;
            uint4 hdr = make_uint4(0, 0, 0, 0);
            if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        load_sb_u8(w0_row);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc0[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        load_sb_u8(w1_row);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc1[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][wn][lane][i] = acc0[i];
        s_red1[wk][wn][lane][i] = acc1[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float t0 = s_red0[0][wn][lane][i] + s_red0[1][wn][lane][i] +
                                     s_red0[2][wn][lane][i] + s_red0[3][wn][lane][i];
                    const float t1 = s_red1[0][wn][lane][i] + s_red1[1][wn][lane][i] +
                                     s_red1[2][wn][lane][i] + s_red1[3][wn][lane][i];
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t0);
                        atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t1);
                    } else {
                        Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t0;
                        Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t1;
                    }
                }
            }
        }
    }
}

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        if (TYPE == uint32_t(GgmlType::Q4_K) &&
            ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int gx = (N + 63) / 64;
            const int k_chunks = K >> 6;
            const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int gx = (N + 31) / 32;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, true><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, false><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ggml_linear_pair_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W0_dev),
        static_cast<const uint8_t*>(W1_dev),
        x_bf16, y0_f32, y1_f32, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        const int gx = (N + 63) / 64;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        const bool use_w4a8 = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                              ((reinterpret_cast<uintptr_t>(W_dev) & 15u) == 0) &&
                              ((rb & 15u) == 0) &&
                              (std::getenv("NEFON_NO_W4A8") == nullptr);
        if (use_w4a8) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 1024) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        ggml_linear_wmma_bn128_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_linear_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (16 cols of N each -> 32)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_n + b_r, N - 1);
        w_row_ptr = (is_up ? W_up : W_gate) + size_t(gr) * rbytes;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, dst);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M && cta_n + wn * 16 < N) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
            }
        }
        __syncthreads();
    }

    const int n_idx = cta_n + wn * 16 + l16;
    if (n_idx < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const float g = g_acc[i];
                const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n_idx)] = __float2bfloat16(act);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W_gate : W_up;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t g_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = ((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) {
                const float g = g_acc0[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc0[i]);
            }
            if (n1 < N) {
                const float g = g_acc1[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n1)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc1[i]);
            }
        }
    }
}

bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void* W_gate, const void* W_up,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* out_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    if (M < 16 || (K & 63) != 0 || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (M <= 16) {
        if (((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                dim3 grid((N + 31) / 32);
                ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_gate),
                    static_cast<const uint8_t*>(W_up),
                    x_bf16, out_bf16, M, N, K, rb);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            dim3 grid((N + 63) / 64);
            ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate),
                static_cast<const uint8_t*>(W_up),
                x_bf16, out_bf16, M, N, K, rb);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        dim3 grid((N + 63) / 64);
        ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (N >= 1024) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    } else {
        dim3 grid((N + 31) / 32, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

namespace {

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_gate_up_silu_wmma_gfx11_kernel(
    const void* const* __restrict__ d_gate_ptrs,
    const void* const* __restrict__ d_up_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ inter_bf16,
    int H, int FF, size_t row_bytes_h)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];
    __shared__ int32_t s_tok[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];

    const uint8_t* gate_base = static_cast<const uint8_t*>(d_gate_ptrs[e]);
    const uint8_t* up_base   = static_cast<const uint8_t*>(d_up_ptrs[e]);

    const int cta_row = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (16 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (16 rows/warp   -> 32 rows/CTA)

    // Precompute weight row pointers for warps 0..3 (gate: 0..63, up: 64..127)
    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_row + b_r, FF - 1);
        w_row_ptr = (is_up ? up_base : gate_base) + size_t(gr) * row_bytes_h;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? d_pair_tok[p_base + p0 + tid] : d_pair_tok[p_base + p0];
        }
        __syncthreads();

        const uint4* x_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                x_rows[t4] = reinterpret_cast<const uint4*>(x_bf16 + size_t(s_tok[t4 * 16 + a_r0]) * size_t(H));
            }
        }

        wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < H; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
                store_f32x32_to_bf16_lds(vals, dst);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_row + wn * 16 < FF && wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                    u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
                }
            }
            __syncthreads();
        }

        const int out_row = cta_row + wn * 16 + l16;
        if (out_row < FF) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = wm * 16 + 2 * i + hi;
                if (ti < cnt) {
                    const float g = g_acc[i];
                    const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                    inter_bf16[size_t(p_base + p0 + ti) * size_t(FF) + size_t(out_row)] = __float2bfloat16(act);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_down_scatter_wmma_gfx11_kernel(
    const void* const* __restrict__ d_down_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const float* __restrict__ d_pair_w,
    const __nv_bfloat16* __restrict__ inter_bf16,
    float* __restrict__ y_out_f32,
    int H, int FF, size_t row_bytes_ff)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];
    __shared__ int32_t s_tok[64];
    __shared__ float s_w[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];
    const uint8_t* down_base = static_cast<const uint8_t*>(d_down_ptrs[e]);

    const int cta_col = blockIdx.x * 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 2; // 0..1 (32 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 3;  // 0..3 (16 cols/warp   -> 64 cols/CTA)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        b_r = tid >> 1; // 0..63
        b_g = tid & 1;  // 0..1
        const int gc = min(cta_col + b_r, H - 1);
        w_row_ptr = down_base + size_t(gc) * row_bytes_ff;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            const int pidx = p_base + p0 + ((tid < cnt) ? tid : 0);
            s_tok[tid] = d_pair_tok[pidx];
            s_w[tid]   = d_pair_w[pidx];
        }
        __syncthreads();

        const uint4* a_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int r = t4 * 16 + a_r0;
                const int pr = p_base + p0 + ((r < cnt) ? r : 0);
                a_rows[t4] = reinterpret_cast<const uint4*>(inter_bf16 + size_t(pr) * size_t(FF));
            }
        }

        wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < FF; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = a_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_col + wn * 16 < H && wm * 32 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b  = ld_bf16x16_wmma(&s_B[wn * 16 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a0, b, acc0);
                    acc1 = wmma_bf16_16x16x16(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        const int out_col = cta_col + wn * 16 + l16;
        if (out_col < H) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti0]) * size_t(H) + size_t(out_col)], s_w[ti0] * acc0[i]);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti1]) * size_t(H) + size_t(out_col)], s_w[ti1] * acc1[i]);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
void launch_moe_fused_gu_wmma_impl(
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt, const int32_t* d_pair_tok,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* inter_bf16,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((FF + 31) / 32, num_exps);
    moe_ggml_gate_up_silu_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
        x_bf16, inter_bf16, H, FF, row_bytes(TYPE, H));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_fused_down_wmma_impl(
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt,
    const int32_t* d_pair_tok, const float* d_pair_w,
    const __nv_bfloat16* inter_bf16, float* y_out_f32,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((H + 63) / 64, num_exps);
    moe_ggml_down_scatter_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
        inter_bf16, y_out_f32, H, FF, row_bytes(TYPE, FF));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace

#else
bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t) {
    return false;
}
#endif

__global__ void ggml_q4k_init_flag_kernel(int32_t* d_flag, int32_t val) {
    *d_flag = val;
}

__global__ __launch_bounds__(256)
void ggml_q4k_check_uniform_kernel(
    const uint8_t* __restrict__ src_q4k,
    size_t n_sb_total,
    int32_t* __restrict__ d_flag)
{
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx >= n_sb_total) return;
    if (*d_flag == 0) return;
    const uint8_t* sc_bytes = src_q4k + idx * 144ULL + 4ULL;
    uint8_t sc0, mn0;
    get_scale_min_k4(0, sc_bytes, sc0, mn0);
    #pragma unroll
    for (int g = 1; g < 8; ++g) {
        uint8_t sc, mn;
        get_scale_min_k4(g, sc_bytes, sc, mn);
        if (sc != sc0 || mn != mn0) {
            *d_flag = 0;
            return;
        }
    }
}

bool launch_ggml_q4k_check_uniform(
    const void* src_q4k, int N, int K, int32_t* d_flag, cudaStream_t stream)
{
    if (!src_q4k || !d_flag || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    const size_t n_sb_total = size_t(N) * size_t(K >> 8);
    ggml_q4k_init_flag_kernel<<<1, 1, 0, stream>>>(d_flag, 1);
    const size_t blocks = (n_sb_total + 255ULL) / 256ULL;
    ggml_q4k_check_uniform_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), n_sb_total, d_flag);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

#if !defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// CUDA Q4_K Q8-input GEMM kernels (runtime-dispatched by compute capability):
//   1. sm_80+ (Ampere/Ada/Hopper/Blackwell): INT8 Tensor Core
//      `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, BN=64 single / BN=32 pair,
//      plus fused gate+up+SiLU -> Q8_32 (`launch_ggml_q4k_gate_up_silu_q8_in`).
//   2. Universal sm_75+ fallback (or NEFON_CUDA_DP4A_ONLY=1): tiled BN=32 single /
//      BN=16 pair coalesced, bank-conflict-free `__dp4a` with 4x activation register reuse.
// ============================================================================

__device__ __forceinline__ void cuda_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(zero), "r"(zero), "r"(zero), "r"(zero));
#else
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
#endif
}

// Pure-register Q4_K 6-bit scale/min pair decode from the 12-byte scales field
// packed into (hy=q[0..3], hz=q[4..7], hw=q[8..11]), avoiding any local-memory array.
__device__ __forceinline__ void decode_q4k_scale_min_pair_u32(
    int gp, uint32_t hy, uint32_t hz, uint32_t hw,
    uint32_t& sc0, uint32_t& m0, uint32_t& sc1, uint32_t& m1)
{
    if (gp < 2) {
        const uint32_t sh0 = uint32_t(gp) * 16u;
        const uint32_t sh1 = sh0 + 8u;
        sc0 = (hy >> sh0) & 63u;
        m0  = (hz >> sh0) & 63u;
        sc1 = (hy >> sh1) & 63u;
        m1  = (hz >> sh1) & 63u;
    } else {
        const uint32_t sh0 = uint32_t(gp - 2) * 16u;
        const uint32_t sh1 = sh0 + 8u;
        sc0 = ((hw >> sh0) & 0x0Fu) | (((hy >> (sh0 + 6u)) & 0x03u) << 4);
        m0  = ((hw >> (sh0 + 4u)) & 0x0Fu) | (((hz >> (sh0 + 6u)) & 0x03u) << 4);
        sc1 = ((hw >> sh1) & 0x0Fu) | (((hy >> (sh1 + 6u)) & 0x03u) << 4);
        m1  = ((hw >> (sh1 + 4u)) & 0x0Fu) | (((hz >> (sh1 + 6u)) & 0x03u) << 4);
    }
}

__device__ __forceinline__ void cuda_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cuda_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cuda_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cuda_prefetch_l1(const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("prefetch.global.L1 [%0];\n" :: "l"(gmem_ptr));
#else
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cuda_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// sm_80+ INT8 Tensor Core Q4_K linear / pair kernel:
//   - 256 threads = 8 warps, each warp computes a 16x8 output tile (4 float acc regs/thread).
//   - IS_PAIR=false: BN=64 (8 warps x 8 rows of W0) -> 16x less X_i8 L2 traffic vs BN=4.
//   - IS_PAIR=true : BN=32 (warps 0..3 -> 32 rows of W0, warps 4..7 -> matching 32 rows of W1).
//   - Double-buffered cp.async s_A[2][16][272] + packed float2 s_xsm[2][16][9] (11.0 KB total ->
//     keeps 4 CTAs/SM), halving barriers to 1/super-block, halving scale/sum LDS MIO traffic,
//     issuing all 8 qs loads upfront, and L1-prefetching super-block sb+1 weights.
template <bool IS_PAIR, bool SPLIT_K>
__global__ __launch_bounds__(256, 4)
void ggml_linear_q4k_pair_q8in_tc_cuda_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    struct alignas(16) Staging {
        int8_t s_A[2][16][272];
        float2 s_xsm[2][16][9];
    };
    __shared__ Staging smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    constexpr int BN = IS_PAIR ? 32 : 64;
    const bool is_w1 = IS_PAIR && (warp >= 4);
    const int wn = IS_PAIR ? (warp & 3) : warp;
    const int n_base = int(blockIdx.x) * BN + wn * 8;
    const int n_load = min(n_base + gid, N - 1);
    const uint8_t* w_row = (is_w1 ? W1_dev : W0_dev) + size_t(n_load) * rbytes;

    const int a_r = tid >> 4; // 0..15
    const int a_u = tid & 15; // 0..15 (16 bytes each = 256 bytes/row)
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int g_base_lane = gid * 4;
    const int src_c0 = (t4 * 2 + 0) * 4;
    const int src_c1 = (t4 * 2 + 1) * 4;

    if (sb_start < sb_end) {
        cuda_cp_async_16b(&smem.s_A[0][a_r][a_u * 16], x_row + size_t(sb_start) * 256ULL + size_t(a_u) * 16ULL);
        cuda_cp_async_commit();
        if (a_u < 8) {
            smem.s_xsm[0][a_r][a_u] = make_float2(
                xs_row[size_t(sb_start) * 8ULL + size_t(a_u)],
                xsum_row[size_t(sb_start) * 8ULL + size_t(a_u)]);
        }
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int cur = (sb - sb_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (sb + 1 < sb_end);
        if (has_next) {
            cuda_cp_async_16b(&smem.s_A[nxt][a_r][a_u * 16], x_row + size_t(sb + 1) * 256ULL + size_t(a_u) * 16ULL);
            cuda_cp_async_commit();
            if (a_u < 8) {
                smem.s_xsm[nxt][a_r][a_u] = make_float2(
                    xs_row[size_t(sb + 1) * 8ULL + size_t(a_u)],
                    xsum_row[size_t(sb + 1) * 8ULL + size_t(a_u)]);
            }
        }

        const uint8_t* blk = w_row + size_t(sb) * 144ULL;
        const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(blk) + t4);
        uint32_t q0_all[4], q1_all[4];
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const uint8_t* qp = blk + 16 + gp * 32;
            q0_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + t4 * 4));
            q1_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + 16 + t4 * 4));
        }
        if (has_next) {
            const uint8_t* blk_next = blk + 144;
            cuda_prefetch_l1(blk_next + t4 * 32);
            if (t4 == 0) cuda_prefetch_l1(blk_next + 128);
        }

        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 0);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 1);
        const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 2);
        const uint32_t hww = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 3);
        const float d_row  = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
        const float dm_row = fp16_bits_to_f32(uint16_t(hx >> 16));

        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const int g0 = gp * 2 + 0;
            const int g1 = gp * 2 + 1;
            uint32_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair_u32(gp, hy, hz, hww, sc0, m0, sc1, m1);
            const float ds0_r = d_row * float(sc0), dm0_r = dm_row * float(m0);
            const float ds1_r = d_row * float(sc1), dm1_r = dm_row * float(m1);

            const float ds0_c0 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c0);
            const float dm0_c0 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c0);
            const float ds0_c1 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c1);
            const float dm0_c1 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c1);
            const float ds1_c0 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c0);
            const float dm1_c0 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c0);
            const float ds1_c1 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c1);
            const float dm1_c1 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c1);

            const uint32_t q0 = q0_all[gp];
            const uint32_t q1 = q1_all[gp];

            // Sub-group g0 (low nibbles)
            {
                const int32_t b0 = int32_t(q0 & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t(q1 & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g0 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g0 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g0 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g0 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s_xsm[cur][gid    ][g0];
                const float2 xm1 = smem.s_xsm[cur][gid + 8][g0];
                acc0 = fmaf(float(d0), xm0.x * ds0_c0, fmaf(-dm0_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds0_c1, fmaf(-dm0_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds0_c0, fmaf(-dm0_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds0_c1, fmaf(-dm0_c1, xm1.y, acc3));
            }
            // Sub-group g1 (high nibbles)
            {
                const int32_t b0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g1 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g1 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g1 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g1 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s_xsm[cur][gid    ][g1];
                const float2 xm1 = smem.s_xsm[cur][gid + 8][g1];
                acc0 = fmaf(float(d0), xm0.x * ds1_c0, fmaf(-dm1_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds1_c1, fmaf(-dm1_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds1_c0, fmaf(-dm1_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds1_c1, fmaf(-dm1_c1, xm1.y, acc3));
            }
        }
        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }

    float* Yp = is_w1 ? Y1_f32 : Y0_f32;
    const int m0 = gid, m1 = gid + 8;
    const int n0 = n_base + t4 * 2 + 0, n1 = n_base + t4 * 2 + 1;
    auto write_val = [&](int m, int n, float v) {
        if (m < M && n < N) {
            if constexpr (SPLIT_K) atomicAdd(&Yp[size_t(m) * size_t(N) + size_t(n)], v);
            else Yp[size_t(m) * size_t(N) + size_t(n)] = v;
        }
    };
    write_val(m0, n0, acc0);
    write_val(m0, n1, acc1);
    write_val(m1, n0, acc2);
    write_val(m1, n1, acc3);
}

// sm_80+ fused Q4_K Gate + Up + SiLU -> Q8_32 Tensor Core kernel (BN=32, 256 threads).
// Eliminates FP32 gate/up HBM round-trips and the separate silu_mul_i8 launch across all 52 FFNs.
// Double-buffered cp.async s_A[2][16][272] + float2 s_xsm[2][16][9] + upfront qs loads + L1 prefetch.
__global__ __launch_bounds__(256, 4)
void ggml_q4k_gate_up_silu_tc_cuda_kernel(
    const uint8_t* __restrict__ W_gate_dev,
    const uint8_t* __restrict__ W_up_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    struct Staging {
        int8_t s_A[2][16][272];
        float2 s_xsm[2][16][9];
    };
    struct Epi {
        float g[16][33];
        float u[16][33];
    };
    union alignas(16) Smem {
        Staging s;
        Epi epi;
    };
    __shared__ Smem smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int bx   = int(blockIdx.x);

    const bool is_up = (warp >= 4);
    const int wn = warp & 3;
    const int n_base = bx * 32 + wn * 8;
    const int n_load = min(n_base + gid, N - 1);
    const uint8_t* w_row = (is_up ? W_up_dev : W_gate_dev) + size_t(n_load) * rbytes;

    const int a_r = tid >> 4;
    const int a_u = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    const int n_sb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int g_base_lane = gid * 4;
    const int src_c0 = (t4 * 2 + 0) * 4;
    const int src_c1 = (t4 * 2 + 1) * 4;

    if (n_sb > 0) {
        cuda_cp_async_16b(&smem.s.s_A[0][a_r][a_u * 16], x_row + size_t(a_u) * 16ULL);
        cuda_cp_async_commit();
        if (a_u < 8) {
            smem.s.s_xsm[0][a_r][a_u] = make_float2(xs_row[size_t(a_u)], xsum_row[size_t(a_u)]);
        }
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (sb + 1 < n_sb);
        if (has_next) {
            cuda_cp_async_16b(&smem.s.s_A[nxt][a_r][a_u * 16], x_row + size_t(sb + 1) * 256ULL + size_t(a_u) * 16ULL);
            cuda_cp_async_commit();
            if (a_u < 8) {
                smem.s.s_xsm[nxt][a_r][a_u] = make_float2(
                    xs_row[size_t(sb + 1) * 8ULL + size_t(a_u)],
                    xsum_row[size_t(sb + 1) * 8ULL + size_t(a_u)]);
            }
        }

        const uint8_t* blk = w_row + size_t(sb) * 144ULL;
        const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(blk) + t4);
        uint32_t q0_all[4], q1_all[4];
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const uint8_t* qp = blk + 16 + gp * 32;
            q0_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + t4 * 4));
            q1_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + 16 + t4 * 4));
        }
        if (has_next) {
            const uint8_t* blk_next = blk + 144;
            cuda_prefetch_l1(blk_next + t4 * 32);
            if (t4 == 0) cuda_prefetch_l1(blk_next + 128);
        }

        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 0);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 1);
        const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 2);
        const uint32_t hww = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 3);
        const float d_row  = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
        const float dm_row = fp16_bits_to_f32(uint16_t(hx >> 16));

        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const int g0 = gp * 2 + 0;
            const int g1 = gp * 2 + 1;
            uint32_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair_u32(gp, hy, hz, hww, sc0, m0, sc1, m1);
            const float ds0_r = d_row * float(sc0), dm0_r = dm_row * float(m0);
            const float ds1_r = d_row * float(sc1), dm1_r = dm_row * float(m1);

            const float ds0_c0 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c0);
            const float dm0_c0 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c0);
            const float ds0_c1 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c1);
            const float dm0_c1 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c1);
            const float ds1_c0 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c0);
            const float dm1_c0 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c0);
            const float ds1_c1 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c1);
            const float dm1_c1 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c1);

            const uint32_t q0 = q0_all[gp];
            const uint32_t q1 = q1_all[gp];

            {
                const int32_t b0 = int32_t(q0 & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t(q1 & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g0 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g0 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g0 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g0 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s.s_xsm[cur][gid    ][g0];
                const float2 xm1 = smem.s.s_xsm[cur][gid + 8][g0];
                acc0 = fmaf(float(d0), xm0.x * ds0_c0, fmaf(-dm0_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds0_c1, fmaf(-dm0_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds0_c0, fmaf(-dm0_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds0_c1, fmaf(-dm0_c1, xm1.y, acc3));
            }
            {
                const int32_t b0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g1 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g1 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g1 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g1 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s.s_xsm[cur][gid    ][g1];
                const float2 xm1 = smem.s.s_xsm[cur][gid + 8][g1];
                acc0 = fmaf(float(d0), xm0.x * ds1_c0, fmaf(-dm1_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds1_c1, fmaf(-dm1_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds1_c0, fmaf(-dm1_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds1_c1, fmaf(-dm1_c1, xm1.y, acc3));
            }
        }
        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }
    // Synchronize before aliasing union smem.s with smem.epi!
    __syncthreads();

    const int col0 = wn * 8 + t4 * 2 + 0;
    const int col1 = wn * 8 + t4 * 2 + 1;
    if (!is_up) {
        smem.epi.g[gid    ][col0] = acc0;
        smem.epi.g[gid    ][col1] = acc1;
        smem.epi.g[gid + 8][col0] = acc2;
        smem.epi.g[gid + 8][col1] = acc3;
    } else {
        smem.epi.u[gid    ][col0] = acc0;
        smem.epi.u[gid    ][col1] = acc1;
        smem.epi.u[gid + 8][col0] = acc2;
        smem.epi.u[gid + 8][col1] = acc3;
    }
    __syncthreads();

    const int ng_out = N >> 5;
    for (int m = warp; m < M; m += 8) {
        const float g = smem.epi.g[m][lane];
        const float u = smem.epi.u[m][lane];
        const float val = (g / (1.0f + __expf(-g))) * u;
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
            out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
        }
    }
}

// sm_80+ direct BF16 M<=16 Tensor Core GEMM (mma.sync m16n8k16, FP32 acc, zero cuBLAS, CUDA-Graph safe):
//   - Replaces scalar ggml_gemm_small_m_kernel<30, float, 16> on DFlash-2 conv_proj (10x 1664x6656) & selector.
//   - 256 threads = 8 warps = 2 N-warps (BN=16) x 4 K-slices (BK=128 = 256B/row).
//   - Double-buffered cp.async s_A[2][16][136] (8,704 B -> 4 CTAs/SM, 0 bank conflicts) + L1 prefetch.
template <bool SPLIT_K>
__global__ __launch_bounds__(256, 4)
void ggml_bf16_linear_m16_tc_cuda_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    float* __restrict__ Y_f32,                // [M, N]
    int M, int N, int K)
{
    union alignas(16) Smem {
        __nv_bfloat16 s_A[2][16][136]; // 2 * 16 * 136 * 2B = 8,704 B (272 B stride = 68 banks = 4 mod 32)
        float red[4][16][17];          // 4 * 16 * 17 * 4B = 4,352 B
    };
    __shared__ Smem smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    const int wn = warp & 1;    // 0..1 (2 x 8 rows = 16 output rows)
    const int wk = warp >> 1;   // 0..3 (4 K-slices of 32 BF16 each = 128 K/iter)
    const int n_base = int(blockIdx.x) * 16;
    const int n_row  = min(n_base + wn * 8 + gid, N - 1);
    const __nv_bfloat16* w_row = W_bf16 + size_t(n_row) * size_t(K);

    const int a_r = tid >> 4;   // 0..15
    const int a_u = tid & 15;   // 0..15 (8 BF16 = 16 bytes each = 128 BF16/row)
    const int m_clamped = min(a_r, M - 1);
    const __nv_bfloat16* x_row = X_bf16 + size_t(m_clamped) * size_t(K);

    const int n_kb = K >> 7;
    int kb_start = 0, kb_end = n_kb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        kb_start = (sid * n_kb) / ns;
        kb_end   = ((sid + 1) * n_kb) / ns;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (kb_start < kb_end) {
        cuda_cp_async_16b(&smem.s_A[0][a_r][a_u * 8], x_row + size_t(kb_start) * 128ULL + size_t(a_u) * 8ULL);
        cuda_cp_async_commit();
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + 1 < kb_end);
        if (has_next) {
            cuda_cp_async_16b(&smem.s_A[nxt][a_r][a_u * 8], x_row + size_t(kb + 1) * 128ULL + size_t(a_u) * 8ULL);
            cuda_cp_async_commit();
        }

        const size_t k_off = size_t(kb) * 128ULL + size_t(wk) * 32ULL;
        const __nv_bfloat16* wp = w_row + k_off;
        const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(wp + t4 * 2));
        const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(wp + 8 + t4 * 2));
        const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 16 + t4 * 2));
        const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 24 + t4 * 2));
        if (has_next && t4 < 2) {
            cuda_prefetch_l1(wp + 128 + t4 * 16);
        }

        const int kl0 = wk * 32 + t4 * 2;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl0]);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl0]);
        const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl0 + 8]);
        const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl0 + 8]);
        cuda_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);

        const int kl1 = wk * 32 + 16 + t4 * 2;
        const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl1]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl1]);
        const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl1 + 8]);
        const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl1 + 8]);
        cuda_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);

        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    const int col0 = wn * 8 + t4 * 2 + 0;
    const int col1 = wn * 8 + t4 * 2 + 1;
    smem.red[wk][gid    ][col0] = acc0;
    smem.red[wk][gid    ][col1] = acc1;
    smem.red[wk][gid + 8][col0] = acc2;
    smem.red[wk][gid + 8][col1] = acc3;
    __syncthreads();

    const int out_m = tid >> 4; // 0..15
    const int out_c = tid & 15; // 0..15
    const int out_n = n_base + out_c;
    if (out_m < M && out_n < N) {
        const float sum = smem.red[0][out_m][out_c] + smem.red[1][out_m][out_c] +
                          smem.red[2][out_m][out_c] + smem.red[3][out_m][out_c];
        if constexpr (SPLIT_K) {
            atomicAdd(&Y_f32[size_t(out_m) * size_t(N) + size_t(out_n)], sum);
        } else {
            Y_f32[size_t(out_m) * size_t(N) + size_t(out_n)] = sum;
        }
    }
}

// Universal CUDA sm_75+ tiled BN=32 (single) / BN=16 (pair) coalesced bank-conflict-free dp4a kernel:
//   - 512 threads = 16 warps = 2 M-halves (wm=0..1) x 8 N-groups (wn=0..7), 4 rows/warp.
//   - Contiguous uint2 global X_i8 staging (32/32 B sector efficiency).
//   - Split s_Alo + 64B bank shift + s_Ahi -> 0-way bank conflicts on both staging and compute reads.
//   - 4x activation register reuse across 4 output rows/warp; max 32 float acc regs -> 0 spills.
template <bool IS_PAIR, int MAX_M>
__global__ __launch_bounds__(512, 2)
void ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int M_HALF = MAX_M / 2;
    constexpr int BN = IS_PAIR ? 16 : 32;
    struct alignas(16) Smem {
        int8_t   s_Alo[MAX_M][128];
        uint32_t pad_bank[16]; // +64B = +16 banks -> 0 bank conflicts on half-warp uint2 stores
        int8_t   s_Ahi[MAX_M][128];
        float    s_xs[MAX_M][8];
        float    s_xsum[MAX_M][8];
    };
    __shared__ Smem smem;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 3;        // 0..1 (M-half)
    const int wn_raw = warp & 7;         // 0..7
    const bool is_w1 = IS_PAIR && (wn_raw >= 4);
    const int wn     = IS_PAIR ? (wn_raw & 3) : wn_raw;
    const int m_base = wm * M_HALF;
    const int n_base = int(blockIdx.x) * BN + wn * 4;
    const uint8_t* Wp = is_w1 ? W1_dev : W0_dev;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int g0 = gp * 2 + 0;
    const int g1 = gp * 2 + 1;

    const int a_r = tid >> 5; // 0..15 (1 warp per row)
    const int ng_tot = K >> 5;
    const int m_clamped = min(a_r, M - 1);
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);
    const int chunk_gp = lane >> 3;
    const int is_hi    = (lane >> 2) & 1;
    const int dst_u2   = chunk_gp * 4 + (lane & 3);

    const uint8_t* w_hdr_ptr = Wp + size_t(min(n_base + (lane & 3), N - 1)) * rbytes;
    const uint8_t* w_ptrs[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        w_ptrs[r] = Wp + size_t(min(n_base + r, N - 1)) * rbytes;
    }

    float acc[4][M_HALF];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < M_HALF; ++m) acc[r][m] = 0.0f;
    }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        if (a_r < MAX_M) {
            const uint2 xv = *reinterpret_cast<const uint2*>(x_row + size_t(sb) * 256ULL + size_t(lane) * 8ULL);
            if (!is_hi) reinterpret_cast<uint2*>(&smem.s_Alo[a_r][0])[dst_u2] = xv;
            else        reinterpret_cast<uint2*>(&smem.s_Ahi[a_r][0])[dst_u2] = xv;
            if (lane < 8) {
                smem.s_xs[a_r][lane]   = xs_row[size_t(sb) * 8ULL + size_t(lane)];
                smem.s_xsum[a_r][lane] = xsum_row[size_t(sb) * 8ULL + size_t(lane)];
            }
        }
        __syncthreads();

        if (m_base < M && n_base < N) {
            uint4 hdr_l = make_uint4(0, 0, 0, 0);
            if (lane < 4) {
                hdr_l = __ldg(reinterpret_cast<const uint4*>(w_hdr_ptr + size_t(sb) * 144ULL));
            }
            int32_t w_lo[4], w_hi[4];
            float ds0[4], dm0[4], ds1[4], dm1[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hdr_l.x, r);
                const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hdr_l.y, r);
                const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hdr_l.z, r);
                const uint32_t hw = __shfl_sync(0xFFFFFFFFu, hdr_l.w, r);
                const float d    = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hx >> 16));
                uint32_t sc0, m0, sc1, m1;
                decode_q4k_scale_min_pair_u32(gp, hy, hz, hw, sc0, m0, sc1, m1);
                ds0[r] = d * float(sc0); dm0[r] = dmin * float(m0);
                ds1[r] = d * float(sc1); dm1[r] = dmin * float(m1);
                const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(w_ptrs[r] + size_t(sb) * 144ULL + 16) + lane);
                w_lo[r] = int32_t(q & 0x0F0F0F0Fu);
                w_hi[r] = int32_t((q >> 4) & 0x0F0F0F0Fu);
            }

            #pragma unroll
            for (int m = 0; m < M_HALF; ++m) {
                const int32_t a_lo = reinterpret_cast<const int32_t*>(&smem.s_Alo[m_base + m][0])[lane];
                const int32_t a_hi = reinterpret_cast<const int32_t*>(&smem.s_Ahi[m_base + m][0])[lane];
                const float xs0 = smem.s_xs[m_base + m][g0];
                const float xs1 = smem.s_xs[m_base + m][g1];
                const float xm0 = smem.s_xsum[m_base + m][g0];
                const float xm1 = smem.s_xsum[m_base + m][g1];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t d0 = __dp4a(w_lo[r], a_lo, 0);
                    const int32_t d1 = __dp4a(w_hi[r], a_hi, 0);
                    float a = acc[r][m];
                    a = fmaf(float(d0), xs0 * ds0[r], a);
                    a = fmaf(float(d1), xs1 * ds1[r], a);
                    if (k4 == 0) {
                        a = fmaf(-dm0[r], xm0, fmaf(-dm1[r], xm1, a));
                    }
                    acc[r][m] = a;
                }
            }
        }
        __syncthreads();
    }

    if (m_base < M && n_base < N) {
        float* Yp = is_w1 ? Y1_f32 : Y0_f32;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row_n = n_base + r;
            #pragma unroll
            for (int m = 0; m < M_HALF; ++m) {
                float v = acc[r][m];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0 && row_n < N && (m_base + m) < M) {
                    Yp[size_t(m_base + m) * size_t(N) + size_t(row_n)] = v;
                }
            }
        }
    }
}

static inline bool cuda_can_use_int8_tc() {
    const bool forced_dp4a = (std::getenv("NEFON_CUDA_DP4A_ONLY") != nullptr);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::atomic<int> cc_cache[32]{};
    if (!forced_dp4a && dev >= 0 && dev < 32) {
        const int cached = cc_cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0, minor = 0;
    bool ok = false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (!forced_dp4a && major >= 8) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(
                ggml_linear_q4k_pair_q8in_tc_cuda_kernel<false, false>)) == cudaSuccess &&
            attr.binaryVersion >= 80) {
            ok = true;
        }
    }
    if (!forced_dp4a && dev >= 0 && dev < 32) {
        cc_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[ggml_quants] CUDA Q4_K Q8-in dispatch (dev=%d sm_%d%d): %s%s\n",
                     dev, major, minor,
                     ok ? "INT8 Tensor Core (mma.sync m16n8k32, BN=64/32)" : "tiled BN=32/16 coalesced dp4a",
                     forced_dp4a ? " [NEFON_CUDA_DP4A_ONLY]" : "");
    }
    return ok;
}

static bool cuda_can_use_bf16_mma() {
    if (std::getenv("NEFON_NO_CUDA_BF16_MMA") != nullptr) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::atomic<int> cc_cache[32]{};
    if (dev >= 0 && dev < 32) {
        const int cached = cc_cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0;
    bool ok = false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major >= 8) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(
                ggml_bf16_linear_m16_tc_cuda_kernel<false>)) == cudaSuccess &&
            attr.binaryVersion >= 80) {
            ok = true;
        }
    }
    if (dev >= 0 && dev < 32) {
        cc_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

static bool launch_ggml_bf16_linear_m16_cuda(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    if (!W_dev || !x_bf16 || !y_f32 || M <= 0 || M > 16 || N <= 0 || (N & 15) != 0 || (K & 127) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0) ||
        !cuda_can_use_bf16_mma()) {
        return false;
    }
    const int n_ctas = N >> 4;
    const int n_kb = K >> 7;
    int sk = 1;
    if (std::getenv("NEFON_CUDA_NO_SPLITK") == nullptr) {
        if (n_ctas <= 32 && n_kb >= 16) sk = 4;
        else if (n_ctas <= 128 && n_kb >= 16) sk = 2;
    }
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(n_ctas, sk);
        ggml_bf16_linear_m16_tc_cuda_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    } else {
        dim3 grid(n_ctas);
        ggml_bf16_linear_m16_tc_cuda_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool IS_PAIR>
static inline void launch_q4k_dp4a_cuda_dispatch(
    const void* W0_dev, const void* W1_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32,
    int M, int N, int K, size_t rb, cudaStream_t stream)
{
    if (cuda_can_use_int8_tc()) {
        constexpr int BN = IS_PAIR ? 32 : 64;
        const int n_ctas = (N + BN - 1) / BN;
        const int n_sb = K >> 8;
        int sk = 1;
        if (std::getenv("NEFON_CUDA_NO_SPLITK") == nullptr) {
            if (n_ctas <= 16 && n_sb >= 16) sk = 8;
            else if (n_ctas <= 64 && n_sb >= 16) sk = 4;
            else if (n_ctas <= 128 && n_sb >= 32) sk = 4;
            else if (n_ctas <= 128 && n_sb >= 8) sk = 2;
        }
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            if constexpr (IS_PAIR) {
                HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            }
            dim3 grid(n_ctas, sk);
            ggml_linear_q4k_pair_q8in_tc_cuda_kernel<IS_PAIR, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
        } else {
            dim3 grid(n_ctas);
            ggml_linear_q4k_pair_q8in_tc_cuda_kernel<IS_PAIR, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    constexpr int BN = IS_PAIR ? 16 : 32;
    dim3 grid((N + BN - 1) / BN);
    if (M <= 4) {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 4><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    } else if (M <= 8) {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 8><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    } else {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 16><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void* W_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    launch_q4k_dp4a_cuda_dispatch<false>(W_dev, nullptr, x_i8, x_scale, x_sum, y_f32, nullptr, M, N, K, rb, stream);
    return true;
}
bool launch_ggml_q4k_pair_q8_in(
    const void* W0_dev, const void* W1_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    launch_q4k_dp4a_cuda_dispatch<true>(W0_dev, W1_dev, x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb, stream);
    return true;
}
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void* W_gate_dev, const void* W_up_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream) {
    if (!W_gate_dev || !W_up_dev || M <= 0 || M > 16 || N <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        std::getenv("NEFON_NO_Q8IN") != nullptr || std::getenv("NEFON_NO_CUDA_FUSED_GU") != nullptr ||
        !cuda_can_use_int8_tc()) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_gate_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    dim3 grid(N >> 5);
    ggml_q4k_gate_up_silu_tc_cuda_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
#endif

bool has_fused_moe_wmma() {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    return true;
#else
    return false;
#endif
}

void launch_ggml_moe_fused_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off,
    const int32_t* d_cnt,
    int num_exps,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* inter_bf16,
    float* y_out_f32,
    int H, int FF,
    cudaStream_t stream)
{
    if (num_exps <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (gate_type != up_type || (H & 63) != 0 || (FF & 63) != 0) {
        throw std::runtime_error("launch_ggml_moe_fused_wmma: requires gate_type==up_type and H,FF % 64 == 0");
    }
    DISPATCH_GGML_TYPE(gate_type, launch_moe_fused_gu_wmma_impl,
                       d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
                       x_bf16, inter_bf16, num_exps, H, FF, stream);
    DISPATCH_GGML_TYPE(down_type, launch_moe_fused_down_wmma_impl,
                       d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
                       inter_bf16, y_out_f32, num_exps, H, FF, stream);
#else
    (void)gate_type; (void)up_type; (void)down_type;
    (void)d_gate_ptrs; (void)d_up_ptrs; (void)d_down_ptrs;
    (void)d_pair_off; (void)d_cnt; (void)num_exps;
    (void)d_pair_tok; (void)d_pair_w; (void)x_bf16;
    (void)inter_bf16; (void)y_out_f32; (void)H; (void)FF; (void)stream;
    throw std::runtime_error("launch_ggml_moe_fused_wmma: unsupported on this architecture");
#endif
}

void launch_ggml_gate_up_silu_single_m1(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    const float* x_f32, float* inter_f32,
    int H, int FF, cudaStream_t stream)
{
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_gate_up_single_same_impl,
                           gate_dev, up_dev, x_f32, inter_f32, H, FF, stream);
    } else {
        launch_ggml_gemv_f32(gate_type, gate_dev, x_f32, inter_f32, FF, H, stream, false, 1.0f);
        DISPATCH_GGML_TYPE(up_type, launch_up_mul_silu_single_impl,
                           up_dev, x_f32, inter_f32, H, FF, stream);
    }
}

void launch_ggml_shexp_down_gated_m1(
    uint32_t down_type, const void* down_dev,
    const float* inter_f32, const float* d_shexp_logit,
    float* y_out_f32, int H, int FF, bool add_to_y, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(down_type, launch_shexp_down_gated_impl,
                       down_dev, inter_f32, d_shexp_logit, y_out_f32, H, FF, add_to_y, stream);
}

void repack_iq_to_t32_cpu(uint32_t type, const void* src, void* dst, int N, int K) {
    const size_t rb = row_bytes(type, K);
    const size_t n_sb = size_t(K) >> 8;
    const size_t sb_bytes = rb / n_sb;
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    const int n_tiles = N / 32;
    auto copy_u16 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 2); };
    auto copy_u32 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 4); };
    auto copy_u64 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 8); };
    for (int tn = 0; tn < n_tiles; ++tn) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t* tile = d + iq_t32_tile_index(tn, int(sb), n_tiles, int(n_sb)) * (32 * sb_bytes);
            for (int r = 0; r < 32; ++r) {
                const uint8_t* sr = s + size_t(tn * 32 + r) * rb + sb * sb_bytes;
                switch (type) {
                    case uint32_t(GgmlType::IQ3_XXS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64   + (g * 32 + r) * 8, sr + 2  + g * 8);
                            copy_u32(tile + 2112 + (g * 32 + r) * 4, sr + 66 + g * 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ3_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        copy_u32(tile + 64 + r * 4, sr + 106);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 192  + (g * 32 + r) * 8, sr + 2  + g * 8);
                            copy_u32(tile + 2240 + (g * 32 + r) * 4, sr + 74 + g * 4);
                            tile[3264 + g * 32 + r] = sr[66 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 64 + (g * 32 + r) * 8 + 0, sr + 2  + g * 4);
                            copy_u32(tile + 64 + (g * 32 + r) * 8 + 4, sr + 34 + g * 4);
                            tile[2112 + (g * 32 + r) * 2 + 0] = sr[66 + g];
                            tile[2112 + (g * 32 + r) * 2 + 1] = sr[74 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q3_K): {
                        copy_u16(tile + r * 2, sr + 108);
                        copy_u32(tile + 64  + r * 4, sr + 96);
                        copy_u32(tile + 192 + r * 4, sr + 100);
                        copy_u32(tile + 320 + r * 4, sr + 104);
                        const uint8_t* hmask = sr + 0;
                        for (int g = 0; g < 8; ++g) {
                            const int half128 = g >> 2;
                            const int sub = g & 3;
                            const int sh = sub * 2;
                            const uint8_t* qptr = sr + 32 + half128 * 32;
                            uint32_t ql0 = 0, ql1 = 0, hmv = 0;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const int j0 = k * 4 + b;
                                    const int j1 = 16 + k * 4 + b;
                                    const uint32_t v0 = (uint32_t(qptr[j0]) >> sh) & 3u;
                                    const uint32_t v1 = (uint32_t(qptr[j1]) >> sh) & 3u;
                                    ql0 |= (v0 << (b * 8 + k * 2));
                                    ql1 |= (v1 << (b * 8 + k * 2));
                                    const uint32_t hb0 = (uint32_t(hmask[j0]) >> g) & 1u;
                                    const uint32_t hb1 = (uint32_t(hmask[j1]) >> g) & 1u;
                                    hmv |= (hb0 << (b * 8 + k)) | (hb1 << (b * 8 + 4 + k));
                                }
                            }
                            std::memcpy(tile + 448  + (g * 32 + r) * 8 + 0, &ql0, 4);
                            std::memcpy(tile + 448  + (g * 32 + r) * 8 + 4, &ql1, 4);
                            std::memcpy(tile + 2496 + (g * 32 + r) * 4,     &hmv, 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ4_XS): {
                        copy_u16(tile + r * 2, sr + 0);
                        copy_u16(tile + 64  + r * 2, sr + 2);
                        copy_u32(tile + 128 + r * 4, sr + 4);
                        for (int g = 0; g < 8; ++g) {
                            std::memcpy(tile + 256 + (g * 32 + r) * 16, sr + 8 + g * 16, 16);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q2_K): {
                        copy_u32(tile + r * 4, sr + 80);
                        for (int g = 0; g < 8; ++g) {
                            copy_u16(tile + 128 + (g * 32 + r) * 2, sr + g * 2);
                            const int half128 = g >> 2;
                            const int sub = g & 3;
                            const int sh = sub * 2;
                            const uint8_t* qptr = sr + 16 + half128 * 32;
                            uint32_t ql0 = 0, ql1 = 0;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const int j0 = k * 4 + b;
                                    const int j1 = 16 + k * 4 + b;
                                    ql0 |= (((uint32_t(qptr[j0]) >> sh) & 3u) << (b * 8 + k * 2));
                                    ql1 |= (((uint32_t(qptr[j1]) >> sh) & 3u) << (b * 8 + k * 2));
                                }
                            }
                            std::memcpy(tile + 640 + (g * 32 + r) * 8 + 0, &ql0, 4);
                            std::memcpy(tile + 640 + (g * 32 + r) * 8 + 4, &ql1, 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q8_0): {
                        for (int g = 0; g < 8; ++g) {
                            copy_u16(tile + (g * 32 + r) * 2, sr + g * 34);
                            std::memcpy(tile + 512  + (g * 32 + r) * 16, sr + g * 34 + 2,  16);
                            std::memcpy(tile + 4608 + (g * 32 + r) * 16, sr + g * 34 + 18, 16);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_XXS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64 + (g * 32 + r) * 8, sr + 2 + g * 8);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_XS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64 + (g * 32 + r) * 8, sr + 2 + g * 8);
                            tile[2112 + g * 32 + r] = sr[66 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ1_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 64   + (g * 32 + r) * 4, sr + 2  + g * 4);
                            copy_u16(tile + 1088 + (g * 32 + r) * 2, sr + 34 + g * 2);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ1_M): {
                        for (int k = 0; k < 4; ++k) {
                            copy_u16(tile + (k * 32 + r) * 2, sr + 48 + k * 2);
                        }
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 256  + (g * 32 + r) * 4, sr + g * 4);
                            copy_u16(tile + 1280 + (g * 32 + r) * 2, sr + 32 + g * 2);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q2_0): {
                        for (int k = 0; k < 4; ++k) {
                            copy_u16(tile + (k * 32 + r) * 2, sr + k * 18);
                        }
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 256 + (g * 32 + r) * 8, sr + (g >> 1) * 18 + 2 + (g & 1) * 8);
                        }
                        break;
                    }
                    default: {
                        std::memcpy(tile + size_t(r) * sb_bytes, sr, sb_bytes);
                        break;
                    }
                }
            }
        }
    }
}



} // namespace ggml_q
} // namespace hf
