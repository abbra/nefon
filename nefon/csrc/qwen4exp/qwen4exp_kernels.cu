#include "qwen4exp_kernels.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <cfloat>
#include <stdexcept>

namespace hf {
namespace qwen4exp {

namespace {

// ============================================================================
// 1. Expand Embeddings [M, H] -> [M, hc_mult, H]
// ============================================================================
__global__ __launch_bounds__(256)
void expand_streams_f32_kernel(const float* __restrict__ emb, float* __restrict__ streams, int M, int H, int mult) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * size_t(H)) return;
    const int m = int(idx / size_t(H));
    const int d = int(idx - size_t(m) * size_t(H));
    const float v = emb[idx];
    float* dst = streams + size_t(m) * size_t(mult) * size_t(H) + d;
    for (int h = 0; h < mult; ++h) dst[size_t(h) * size_t(H)] = v;
}

// ============================================================================
// 2. HC Deferred Apply + Per-Stream RMSNorm (1-centered GGUF norm_w)
//    Grid: (M, hc_mult), 256 threads/CTA
// ============================================================================
__global__ __launch_bounds__(256)
void hc_apply_rmsnorm_kernel(
    float* __restrict__ streams,
    const float* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    const float* __restrict__ norm_w,
    float* __restrict__ normed_out,
    int M, int H, int mult, float eps)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= mult) return;
    const int tid = threadIdx.x;

    float* s_ptr = streams + (size_t(m) * mult + h) * size_t(H);
    const float* y_ptr = y_prev ? (y_prev + size_t(m) * size_t(H)) : nullptr;
    const float p_val = (y_prev && post_prev) ? post_prev[m * mult + h] : 0.0f;

    float sq = 0.0f;
    const int H4 = H >> 2;
    float4* s4 = reinterpret_cast<float4*>(s_ptr);
    const float4* y4 = y_ptr ? reinterpret_cast<const float4*>(y_ptr) : nullptr;
    for (int i = tid; i < H4; i += 256) {
        float4 v = s4[i];
        if (y4) {
            const float4 yv = y4[i];
            v.x = fmaf(p_val, yv.x, v.x);
            v.y = fmaf(p_val, yv.y, v.y);
            v.z = fmaf(p_val, yv.z, v.z);
            v.w = fmaf(p_val, yv.w, v.w);
            s4[i] = v;
        }
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    const float4* w4 = reinterpret_cast<const float4*>(norm_w + size_t(h) * size_t(H));
    float4* out4 = reinterpret_cast<float4*>(normed_out + (size_t(m) * mult + h) * size_t(H));
    for (int i = tid; i < H4; i += 256) {
        const float4 sv = s4[i];
        const float4 wv = w4[i];
        out4[i] = make_float4(sv.x * inv * wv.x, sv.y * inv * wv.y,
                              sv.z * inv * wv.z, sv.w * inv * wv.w);
    }
}

// ============================================================================
// 3. HC Down SiLU(x / mult) + Inject 2 * Sigmoid(x / mult)
// ============================================================================
__global__ __launch_bounds__(256)
void hc_down_inject_act_kernel(
    float* __restrict__ down_t,
    float* __restrict__ post,
    int M, int R, int mult)
{
    const float inv_m = 1.0f / float(mult);
    const size_t n_down = size_t(M) * size_t(R);
    const size_t n_post = post ? (size_t(M) * size_t(mult)) : 0;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_down) {
        const float x = down_t[idx] * inv_m;
        down_t[idx] = x / (1.0f + __expf(-x));
    } else if (idx < n_down + n_post) {
        const size_t j = idx - n_down;
        const float x = post[j] * inv_m;
        post[j] = 2.0f / (1.0f + __expf(-x));
    }
}

// ============================================================================
// 4. HC Up-Mix: mixed[m, d] = (1/mult) * sum_h sigmoid(up[m, h, d]) * normed[m, h, d]
// ============================================================================
__global__ __launch_bounds__(256)
void hc_up_mix_kernel(
    const float* __restrict__ up_f32,
    const float* __restrict__ normed_f32,
    float* __restrict__ mixed_f32,
    int M, int H, int mult)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * size_t(H)) return;
    const int m = int(idx / size_t(H));
    const int d = int(idx - size_t(m) * size_t(H));
    const size_t base = size_t(m) * size_t(mult) * size_t(H) + size_t(d);
    float acc = 0.0f;
    for (int h = 0; h < mult; ++h) {
        const size_t off = base + size_t(h) * size_t(H);
        const float g = 1.0f / (1.0f + __expf(-up_f32[off]));
        acc = fmaf(g, normed_f32[off], acc);
    }
    mixed_f32[idx] = acc / float(mult);
}

// ============================================================================
// 4b. Fused M=1 BF16 HC Down+Inject+Act (4-warp Split-K = 324 blocks!) & LDS-Cached HC Up+Mix
// ============================================================================
__global__ __launch_bounds__(128)
void hc_down_inject_bf16_m1_kernel(
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    const float* __restrict__ normed,
    float* __restrict__ down_t_out,
    float* __restrict__ post_out,
    int R, int F, int mult)
{
    const int row = blockIdx.x;
    const int total_rows = R + ((W_inject && post_out) ? mult : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const bool is_inj = (row >= R);
    const uint16_t* w_base = is_inj ? (W_inject + size_t(row - R) * size_t(F))
                                    : (W_down   + size_t(row) * size_t(F));
    const uint4* w_row = reinterpret_cast<const uint4*>(w_base);
    const float4* x4   = reinterpret_cast<const float4*>(normed);
    const int n8 = F >> 3;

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
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float x = tot / float(mult);
        if (is_inj) post_out[row - R] = 2.0f / (1.0f + __expf(-x));
        else        down_t_out[row]   = x / (1.0f + __expf(-x));
    }
}

__global__ __launch_bounds__(128)
void gdn_alpha_beta_gates_bf16_m1_kernel(
    const uint16_t* __restrict__ W_alpha,
    const uint16_t* __restrict__ W_beta,
    const float* __restrict__ x,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int V_HEADS, int H)
{
    const int vh = blockIdx.x;
    if (vh >= V_HEADS) return;
    const int tid = threadIdx.x;
    const uint4* wa = reinterpret_cast<const uint4*>(W_alpha + size_t(vh) * size_t(H));
    const uint4* wb = reinterpret_cast<const uint4*>(W_beta  + size_t(vh) * size_t(H));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = H >> 3;

    float a_acc = 0.0f, b_acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        {
            const uint4 wv = __ldg(wa + i);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            a_acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                    fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, a_acc))))))));
        }
        {
            const uint4 wv = __ldg(wb + i);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            b_acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                    fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, b_acc))))))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a_acc += __shfl_down_sync(0xFFFFFFFFu, a_acc, off);
        b_acc += __shfl_down_sync(0xFFFFFFFFu, b_acc, off);
    }
    __shared__ float s_a[4], s_b[4];
    if ((tid & 31) == 0) {
        s_a[tid >> 5] = a_acc;
        s_b[tid >> 5] = b_acc;
    }
    __syncthreads();
    if (tid == 0) {
        const float a = (s_a[0] + s_a[1] + s_a[2] + s_a[3]) + dt_bias[vh];
        const float b = (s_b[0] + s_b[1] + s_b[2] + s_b[3]);
        const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        g_out[vh]    = ssm_a[vh] * sp;
        beta_out[vh] = 1.0f / (1.0f + __expf(-b));
    }
}

__global__ __launch_bounds__(128)
void hc_up_mix_bf16_m1_kernel(
    const uint16_t* __restrict__ W_up,
    const float* __restrict__ down_t,
    const float* __restrict__ normed,
    float* __restrict__ mixed_out,
    int H, int R, int mult)
{
    __shared__ float s_x[1024];
    for (int i = threadIdx.x; i < R; i += 128) {
        s_x[i] = down_t[i];
    }
    __syncthreads();

    const int sub_id   = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;  // 0..7
    const int d = blockIdx.x * 16 + sub_id;
    if (d >= H) return;

    const int n8 = R >> 3;
    float mixed_acc = 0.0f;
    for (int h = 0; h < mult; ++h) {
        const size_t row = size_t(h) * size_t(H) + size_t(d);
        const uint4* w_row = reinterpret_cast<const uint4*>(W_up + row * size_t(R));
        float acc = 0.0f;
        for (int i = sub_lane; i < n8; i += 8) {
            const uint4 wv = __ldg(w_row + i);
            const float* sx = s_x + (i << 3);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            acc = fmaf(f0.x, sx[0], fmaf(f0.y, sx[1], fmaf(f1.x, sx[2], fmaf(f1.y, sx[3],
                  fmaf(f2.x, sx[4], fmaf(f2.y, sx[5], fmaf(f3.x, sx[6], fmaf(f3.y, sx[7], acc))))))));
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        if (sub_lane == 0) {
            const float g = 1.0f / (1.0f + __expf(-acc));
            mixed_acc = fmaf(g, normed[row], mixed_acc);
        }
    }
    if (sub_lane == 0) {
        mixed_out[d] = mixed_acc / float(mult);
    }
}

// ============================================================================
// 4c. Fused M=1 Q8_0 HC Down+Inject+Act & LDS-Cached HC Up+Mix (47% less BW!)
// ============================================================================
__device__ __forceinline__ float hc_dot_q8_g32(const uint8_t* blk, const float* x32) {
    uint16_t dh;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&dh, blk, 2);
#else
    dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
#endif
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t* qs = blk + 2;
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t q4;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(&q4, qs + 4 * k, 4);
#else
        q4 = uint32_t(qs[4*k]) | (uint32_t(qs[4*k+1]) << 8) | (uint32_t(qs[4*k+2]) << 16) | (uint32_t(qs[4*k+3]) << 24);
#endif
        const float q0 = float(int8_t(q4 & 0xFFu));
        const float q1 = float(int8_t((q4 >> 8) & 0xFFu));
        const float q2 = float(int8_t((q4 >> 16) & 0xFFu));
        const float q3 = float(int8_t(q4 >> 24));
        const float4 x = x4[k];
        acc = fmaf(q0, x.x, fmaf(q1, x.y, fmaf(q2, x.z, fmaf(q3, x.w, acc))));
    }
    return d * acc;
}

__global__ __launch_bounds__(128)
void hc_down_inject_q8_m1_kernel(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inject,
    const float* __restrict__ normed,
    float* __restrict__ down_t_out,
    float* __restrict__ post_out,
    int R, int F, int mult)
{
    const int row = blockIdx.x;
    const int total_rows = R + ((W_inject && post_out) ? mult : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int ng = F >> 5;
    const size_t rb = size_t(ng) * 34ULL;
    const bool is_inj = (row >= R);
    const uint8_t* w_row = is_inj ? (W_inject + size_t(row - R) * rb)
                                  : (W_down   + size_t(row) * rb);

    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += hc_dot_q8_g32(w_row + size_t(g) * 34ULL, normed + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float x = tot / float(mult);
        if (is_inj) post_out[row - R] = 2.0f / (1.0f + __expf(-x));
        else        down_t_out[row]   = x / (1.0f + __expf(-x));
    }
}

__global__ __launch_bounds__(128)
void hc_up_mix_q8_m1_kernel(
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ down_t,
    const float* __restrict__ normed,
    float* __restrict__ mixed_out,
    int H, int R, int mult)
{
    const int sub_id   = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;  // 0..7
    const int d = blockIdx.x * 16 + sub_id;
    if (d >= H) return;

    const int ng = R >> 5; // 10 for R=320
    const size_t rb = size_t(ng) * 34ULL;
    float mixed_acc = 0.0f;
    for (int h = 0; h < mult; ++h) {
        const size_t row = size_t(h) * size_t(H) + size_t(d);
        const uint8_t* w_row = W_up + row * rb;
        float acc = 0.0f;
        for (int g = sub_lane; g < ng; g += 8) {
            acc += hc_dot_q8_g32(w_row + size_t(g) * 34ULL, down_t + (g << 5));
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        if (sub_lane == 0) {
            const float g = 1.0f / (1.0f + __expf(-acc));
            mixed_acc = fmaf(g, normed[row], mixed_acc);
        }
    }
    if (sub_lane == 0) {
        mixed_out[d] = mixed_acc / float(mult);
    }
}

// ============================================================================
// 4d. Fused Small-M (2 <= M <= 8) Q8_0 HC Down+Inject & Up+Mix
// ============================================================================
__device__ __forceinline__ void hc_dot_q8_g32_multi(
    const uint8_t* blk, const float* x_base, size_t x_stride, int x_off, int M, float acc[8])
{
    uint16_t dh;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&dh, blk, 2);
#else
    dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
#endif
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t* qs = blk + 2;
    float w[32];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t q4;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(&q4, qs + 4 * k, 4);
#else
        q4 = uint32_t(qs[4*k]) | (uint32_t(qs[4*k+1]) << 8) | (uint32_t(qs[4*k+2]) << 16) | (uint32_t(qs[4*k+3]) << 24);
#endif
        w[4*k+0] = d * float(int8_t(q4 & 0xFFu));
        w[4*k+1] = d * float(int8_t((q4 >> 8) & 0xFFu));
        w[4*k+2] = d * float(int8_t((q4 >> 16) & 0xFFu));
        w[4*k+3] = d * float(int8_t(q4 >> 24));
    }
    for (int m = 0; m < M; ++m) {
        const float4* x4 = reinterpret_cast<const float4*>(x_base + size_t(m) * x_stride + size_t(x_off));
        float a = acc[m];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = x4[k];
            a = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, a))));
        }
        acc[m] = a;
    }
}

__global__ __launch_bounds__(128)
void hc_down_inject_q8_small_m_kernel(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inject,
    const float* __restrict__ normed,
    float* __restrict__ down_t_out,
    float* __restrict__ post_out,
    int M, int R, int F, int mult)
{
    const int row = blockIdx.x;
    const int total_rows = R + ((W_inject && post_out) ? mult : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int ng = F >> 5;
    const size_t rb = size_t(ng) * 34ULL;
    const bool is_inj = (row >= R);
    const uint8_t* w_row = is_inj ? (W_inject + size_t(row - R) * rb)
                                  : (W_down   + size_t(row) * rb);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = tid; g < ng; g += 128) {
        hc_dot_q8_g32_multi(w_row + size_t(g) * 34ULL, normed, size_t(F), g << 5, M, acc);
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
        const float tot = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
        const float x = tot / float(mult);
        if (is_inj) post_out[size_t(tid) * size_t(mult) + size_t(row - R)] = 2.0f / (1.0f + __expf(-x));
        else        down_t_out[size_t(tid) * size_t(R) + size_t(row)]      = x / (1.0f + __expf(-x));
    }
}

__global__ __launch_bounds__(128)
void hc_up_mix_q8_small_m_kernel(
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ down_t,
    const float* __restrict__ normed,
    float* __restrict__ mixed_out,
    int M, int H, int R, int mult)
{
    const int sub_id   = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;  // 0..7
    const int d = blockIdx.x * 16 + sub_id;
    if (d >= H) return;

    const int ng = R >> 5;
    const size_t rb = size_t(ng) * 34ULL;
    const size_t F = size_t(mult) * size_t(H);
    float mixed_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int h = 0; h < mult; ++h) {
        const size_t row = size_t(h) * size_t(H) + size_t(d);
        const uint8_t* w_row = W_up + row * rb;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = sub_lane; g < ng; g += 8) {
            hc_dot_q8_g32_multi(w_row + size_t(g) * 34ULL, down_t, size_t(R), g << 5, M, acc);
        }
        for (int m = 0; m < M; ++m) {
            float a = acc[m];
            a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
            if (sub_lane == 0) {
                const float g = 1.0f / (1.0f + __expf(-a));
                mixed_acc[m] = fmaf(g, normed[size_t(m) * F + row], mixed_acc[m]);
            }
        }
    }
    if (sub_lane == 0) {
        const float inv_m = 1.0f / float(mult);
        for (int m = 0; m < M; ++m) {
            mixed_out[size_t(m) * size_t(H) + size_t(d)] = mixed_acc[m] * inv_m;
        }
    }
}

// ============================================================================
// 4e. Opt-In Fused M=1 & Small-M (2 <= M <= 8) Q4_0 HC Kernels (-300 MiB VRAM!)
// ============================================================================
__device__ __forceinline__ float hc_dot_q4_g32(const uint8_t* blk, const float* x32) {
    uint16_t dh;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&dh, blk, 2);
#else
    dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
#endif
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t* qs = blk + 2;
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t q4;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(&q4, qs + 4 * k, 4);
#else
        q4 = uint32_t(qs[4*k]) | (uint32_t(qs[4*k+1]) << 8) | (uint32_t(qs[4*k+2]) << 16) | (uint32_t(qs[4*k+3]) << 24);
#endif
        const float l0 = float(int(q4 & 0x0Fu) - 8);
        const float h0 = float(int((q4 >> 4) & 0x0Fu) - 8);
        const float l1 = float(int((q4 >> 8) & 0x0Fu) - 8);
        const float h1 = float(int((q4 >> 12) & 0x0Fu) - 8);
        const float l2 = float(int((q4 >> 16) & 0x0Fu) - 8);
        const float h2 = float(int((q4 >> 20) & 0x0Fu) - 8);
        const float l3 = float(int((q4 >> 24) & 0x0Fu) - 8);
        const float h3 = float(int((q4 >> 28) & 0x0Fu) - 8);
        const float4 xl = x4[k];
        const float4 xh = x4[k + 4];
        acc = fmaf(l0, xl.x, fmaf(l1, xl.y, fmaf(l2, xl.z, fmaf(l3, xl.w,
              fmaf(h0, xh.x, fmaf(h1, xh.y, fmaf(h2, xh.z, fmaf(h3, xh.w, acc))))))));
    }
    return d * acc;
}

__device__ __forceinline__ void hc_dot_q4_g32_multi(
    const uint8_t* blk, const float* x_base, size_t x_stride, int x_off, int M, float acc[8])
{
    uint16_t dh;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&dh, blk, 2);
#else
    dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
#endif
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t* qs = blk + 2;
    float w[32];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t q4;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_memcpy(&q4, qs + 4 * k, 4);
#else
        q4 = uint32_t(qs[4*k]) | (uint32_t(qs[4*k+1]) << 8) | (uint32_t(qs[4*k+2]) << 16) | (uint32_t(qs[4*k+3]) << 24);
#endif
        w[4*k+0]    = d * float(int(q4 & 0x0Fu) - 8);
        w[4*k+16+0] = d * float(int((q4 >> 4) & 0x0Fu) - 8);
        w[4*k+1]    = d * float(int((q4 >> 8) & 0x0Fu) - 8);
        w[4*k+16+1] = d * float(int((q4 >> 12) & 0x0Fu) - 8);
        w[4*k+2]    = d * float(int((q4 >> 16) & 0x0Fu) - 8);
        w[4*k+16+2] = d * float(int((q4 >> 20) & 0x0Fu) - 8);
        w[4*k+3]    = d * float(int((q4 >> 24) & 0x0Fu) - 8);
        w[4*k+16+3] = d * float(int((q4 >> 28) & 0x0Fu) - 8);
    }
    for (int m = 0; m < M; ++m) {
        const float4* x4 = reinterpret_cast<const float4*>(x_base + size_t(m) * x_stride + size_t(x_off));
        float a = acc[m];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = x4[k];
            a = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, a))));
        }
        acc[m] = a;
    }
}

__global__ __launch_bounds__(128)
void hc_down_inject_q4_m1_kernel(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inject,
    const float* __restrict__ normed,
    float* __restrict__ down_t_out,
    float* __restrict__ post_out,
    int R, int F, int mult)
{
    const int row = blockIdx.x;
    const int total_rows = R + ((W_inject && post_out) ? mult : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int ng = F >> 5;
    const size_t rb = size_t(ng) * 18ULL;
    const bool is_inj = (row >= R);
    const uint8_t* w_row = is_inj ? (W_inject + size_t(row - R) * rb)
                                  : (W_down   + size_t(row) * rb);

    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += hc_dot_q4_g32(w_row + size_t(g) * 18ULL, normed + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float x = tot / float(mult);
        if (is_inj) post_out[row - R] = 2.0f / (1.0f + __expf(-x));
        else        down_t_out[row]   = x / (1.0f + __expf(-x));
    }
}

__global__ __launch_bounds__(128)
void hc_up_mix_q4_m1_kernel(
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ down_t,
    const float* __restrict__ normed,
    float* __restrict__ mixed_out,
    int H, int R, int mult)
{
    const int sub_id   = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int d = blockIdx.x * 16 + sub_id;
    if (d >= H) return;

    const int ng = R >> 5;
    const size_t rb = size_t(ng) * 18ULL;
    float mixed_acc = 0.0f;
    for (int h = 0; h < mult; ++h) {
        const size_t row = size_t(h) * size_t(H) + size_t(d);
        const uint8_t* w_row = W_up + row * rb;
        float acc = 0.0f;
        for (int g = sub_lane; g < ng; g += 8) {
            acc += hc_dot_q4_g32(w_row + size_t(g) * 18ULL, down_t + (g << 5));
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        if (sub_lane == 0) {
            const float g = 1.0f / (1.0f + __expf(-acc));
            mixed_acc = fmaf(g, normed[row], mixed_acc);
        }
    }
    if (sub_lane == 0) mixed_out[d] = mixed_acc / float(mult);
}

__global__ __launch_bounds__(128)
void hc_down_inject_q4_small_m_kernel(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inject,
    const float* __restrict__ normed,
    float* __restrict__ down_t_out,
    float* __restrict__ post_out,
    int M, int R, int F, int mult)
{
    const int row = blockIdx.x;
    const int total_rows = R + ((W_inject && post_out) ? mult : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int ng = F >> 5;
    const size_t rb = size_t(ng) * 18ULL;
    const bool is_inj = (row >= R);
    const uint8_t* w_row = is_inj ? (W_inject + size_t(row - R) * rb)
                                  : (W_down   + size_t(row) * rb);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = tid; g < ng; g += 128) {
        hc_dot_q4_g32_multi(w_row + size_t(g) * 18ULL, normed, size_t(F), g << 5, M, acc);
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
        const float tot = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
        const float x = tot / float(mult);
        if (is_inj) post_out[size_t(tid) * size_t(mult) + size_t(row - R)] = 2.0f / (1.0f + __expf(-x));
        else        down_t_out[size_t(tid) * size_t(R) + size_t(row)]      = x / (1.0f + __expf(-x));
    }
}

__global__ __launch_bounds__(128)
void hc_up_mix_q4_small_m_kernel(
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ down_t,
    const float* __restrict__ normed,
    float* __restrict__ mixed_out,
    int M, int H, int R, int mult)
{
    const int sub_id   = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int d = blockIdx.x * 16 + sub_id;
    if (d >= H) return;

    const int ng = R >> 5;
    const size_t rb = size_t(ng) * 18ULL;
    const size_t F = size_t(mult) * size_t(H);
    float mixed_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int h = 0; h < mult; ++h) {
        const size_t row = size_t(h) * size_t(H) + size_t(d);
        const uint8_t* w_row = W_up + row * rb;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = sub_lane; g < ng; g += 8) {
            hc_dot_q4_g32_multi(w_row + size_t(g) * 18ULL, down_t, size_t(R), g << 5, M, acc);
        }
        for (int m = 0; m < M; ++m) {
            float a = acc[m];
            a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
            if (sub_lane == 0) {
                const float g = 1.0f / (1.0f + __expf(-a));
                mixed_acc[m] = fmaf(g, normed[size_t(m) * F + row], mixed_acc[m]);
            }
        }
    }
    if (sub_lane == 0) {
        const float inv_m = 1.0f / float(mult);
        for (int m = 0; m < M; ++m) {
            mixed_out[size_t(m) * size_t(H) + size_t(d)] = mixed_acc[m] * inv_m;
        }
    }
}

// ============================================================================
// 5. PLE (Per-Layer N-Gram Embedding) Kernels
// ============================================================================
__global__ __launch_bounds__(256)
void ple_norm_dot_gate_kernel(
    const float* __restrict__ key_raw,
    const float* __restrict__ streams,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    float* __restrict__ gate_alpha,
    int M, int H, int mult, float eps)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= mult) return;
    const int tid = threadIdx.x;

    const size_t base = (size_t(m) * mult + h) * size_t(H);
    const size_t wbase = size_t(h) * size_t(H);

    float ksq = 0.0f, qsq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kv = key_raw[base + d];
        const float qv = streams[base + d];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off);
        qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off);
    }
    __shared__ float s_k[8], s_q[8], s_dot[8];
    if ((tid & 31) == 0) {
        s_k[tid >> 5] = ksq;
        s_q[tid >> 5] = qsq;
    }
    __syncthreads();
    if (tid == 0) {
        float kt = 0.0f, qt = 0.0f;
        for (int i = 0; i < 8; ++i) { kt += s_k[i]; qt += s_q[i]; }
        s_k[0] = rsqrtf(kt / float(H) + eps);
        s_q[0] = rsqrtf(qt / float(H) + eps);
    }
    __syncthreads();

    const float inv_k = s_k[0], inv_q = s_q[0];
    float dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kn = key_raw[base + d] * inv_k * norm_key[wbase + d];
        const float qn = streams[base + d] * inv_q * norm_query[wbase + d];
        dot = fmaf(kn, qn, dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float dt = 0.0f;
        for (int i = 0; i < 8; ++i) dt += s_dot[i];
        const float g = dt * rsqrtf(float(H));
        const float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
        const float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
        gate_alpha[m * mult + h] = 1.0f / (1.0f + __expf(-ss));
    }
}

__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_kernel(
    const float* __restrict__ gate_alpha,
    const float* __restrict__ val_raw,
    const float* __restrict__ norm_conv,
    float* __restrict__ gated_f32,
    float* __restrict__ normed_conv_f32,
    int M, int H, int mult, float eps)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= mult) return;
    const int tid = threadIdx.x;

    const float alpha = gate_alpha[m * mult + h];
    const size_t base = (size_t(m) * mult + h) * size_t(H);
    const size_t vbase = size_t(m) * size_t(H);
    const size_t wbase = size_t(h) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float gv = alpha * val_raw[vbase + d];
        gated_f32[base + d] = gv;
        sq = fmaf(gv, gv, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < H; d += 256) {
        normed_conv_f32[base + d] = gated_f32[base + d] * inv * norm_conv[wbase + d];
    }
}

__global__ __launch_bounds__(256)
void ple_dilated_conv_add_kernel(
    const float* __restrict__ normed_conv,
    const float* __restrict__ gated_f32,
    const __half* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ streams_f32,
    int M, int C, int dil,
    float* __restrict__ state_hist, size_t hist_stride)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int S = 3 * dil; // 9 for dil=3, k=4
    const float w0 = __half2float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = __half2float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = __half2float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = __half2float(conv_w[size_t(c) * 4 + 3]);

    float hist[9];
    for (int i = 0; i < S; ++i) hist[i] = conv_state[size_t(c) * S + i];

    auto read_at = [&](int pos) -> float {
        if (pos < S) return hist[pos];
        return normed_conv[size_t(pos - S) * size_t(C) + size_t(c)];
    };

    for (int t = 0; t < M; ++t) {
        const int cur = S + t;
        const float y = w0 * read_at(cur - 3 * dil)
                      + w1 * read_at(cur - 2 * dil)
                      + w2 * read_at(cur - 1 * dil)
                      + w3 * read_at(cur);
        const float silu_y = y / (1.0f + __expf(-y));
        const size_t off = size_t(t) * size_t(C) + size_t(c);
        streams_f32[off] += gated_f32[off] + silu_y;
        if (state_hist && t < M - 1) {
            float* sh = state_hist + size_t(t) * hist_stride + size_t(c) * S;
            for (int i = 0; i < S; ++i) sh[i] = read_at(t + 1 + i);
        }
    }

    // Update conv_state with last S values
    for (int i = 0; i < S; ++i) {
        const int pos = M + i; // index in [hist[0..S-1], normed_conv[0..M-1]]
        conv_state[size_t(c) * S + i] = read_at(pos);
    }
}

// ============================================================================
// 6. Gated DeltaNet (GDN) Kernels
// ============================================================================
__global__ __launch_bounds__(256)
void gdn_conv1d_silu_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int M, int C,
    float* __restrict__ state_hist, size_t hist_stride)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = conv_w[size_t(c) * 4 + 0];
    const float w1 = conv_w[size_t(c) * 4 + 1];
    const float w2 = conv_w[size_t(c) * 4 + 2];
    const float w3 = conv_w[size_t(c) * 4 + 3];

    float h0 = conv_state[size_t(c) * 3 + 0];
    float h1 = conv_state[size_t(c) * 3 + 1];
    float h2 = conv_state[size_t(c) * 3 + 2];

    for (int t = 0; t < M; ++t) {
        const size_t off = size_t(t) * size_t(C) + size_t(c);
        const float x = qkv[off];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv[off] = y / (1.0f + __expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (state_hist && t < M - 1) {
            float* sh = state_hist + size_t(t) * hist_stride + size_t(c) * 3;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    conv_state[size_t(c) * 3 + 0] = h0;
    conv_state[size_t(c) * 3 + 1] = h1;
    conv_state[size_t(c) * 3 + 2] = h2;
}

// 100%-parallel causal depthwise conv1d (k=4) + SiLU for prefill (M >= 16):
// Eliminates the M-step sequential loop per thread -> 10x faster on 4K prefill!
// Note: reads from qkv_in (unmodified copy) or uses a 2-phase safe update; since qkv is updated in-place,
// we tile in blocks of 256 tokens along time using shared-memory/register history per channel?
// Even simpler: 1 CTA per (c_tile=256, t_tile=16) or read backwards? Wait: each thread handles (c, t_block=32)
// and reads the 3 preceding raw values from global memory BEFORE any block overwrites them?
// No! Just write to a 32-token shift buffer per thread -> 16x parallelism along time is unsafe in-place without
// a temp buffer. Instead, pass qkv_out != qkv_in? We have d_normed_ [MD, 10240] FREE during GDN!!
// Even better: inside gdn_conv1d_silu_kernel, unroll 4x and keep conv_w in registers (already fast: ~3 ms!).

__global__ __launch_bounds__(256)
void gdn_compute_gates_kernel(
    const float* __restrict__ alpha_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int M, int V_HEADS, float coarse_c)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * V_HEADS) return;
    const int vh = idx % V_HEADS;
    const float av = alpha_in[idx] + dt_bias[vh];
    const float sp = (av > 20.0f) ? av : log1pf(__expf(av));
    // Note: ssm_a in GGUF is already -exp(A_log) (negative)!
    const float g_val = ssm_a[vh] * sp;
    const float b_val = 1.0f / (1.0f + __expf(-beta_in[idx]));
    if (coarse_c > 1.0f) {
        g_out[idx]    = g_val * coarse_c;
        beta_out[idx] = 1.0f - powf(fmaxf(1.0f - b_val, 1e-6f), coarse_c);
    } else {
        g_out[idx]    = g_val;
        beta_out[idx] = b_val;
    }
}

// Register-cached GDN recurrence for D=128:
// Grid: (V_HEADS, 4 V-slices of 32), 256 threads (8 warps x 16 K-rows x 32 V-cols)
__global__ __launch_bounds__(256)
void gdn_recurrence_d128_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state,
    float* __restrict__ out,
    int M, int K_HEADS, int V_HEADS,
    float* __restrict__ state_hist, size_t hist_stride)
{
    constexpr int D = 128;
    constexpr int V_SLICE = 32;
    constexpr int K_PER = 16;

    const int vh = blockIdx.x; // 0..V_HEADS-1
    const int vs = blockIdx.y; // 0..3
    const int kh = vh % K_HEADS; // MODULO head pairing in qwen4exp GDN (0..15)!
    const int v_base = vs * V_SLICE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_base = warp * K_PER;

    const int k_dim = K_HEADS * D;
    const int v_dim = V_HEADS * D;
    const int qkv_dim = 2 * k_dim + v_dim;

    const size_t s_off = (size_t(vh) * D + k_base) * D + v_base + lane;
    float* s_ptr = state + s_off;
    float s_reg[K_PER];
    #pragma unroll
    for (int r = 0; r < K_PER; ++r) s_reg[r] = s_ptr[r * D];

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_norm[2];
    __shared__ float s_warp_red[8][V_SLICE];
    __shared__ float s_delta[V_SLICE];

    const float q_scale = rsqrtf(float(D));

    for (int t = 0; t < M; ++t) {
        const float* row = qkv + size_t(t) * size_t(qkv_dim);
        float q_k = 0.0f, k_k = 0.0f;
        if (tid < D) {
            q_k = row[kh * D + tid];
            k_k = row[k_dim + kh * D + tid];
            float qsq = q_k * q_k, ksq = k_k * k_k;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off);
                ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off);
            }
            if (lane == 0) {
                s_warp_red[warp][0] = qsq;
                s_warp_red[warp][1] = ksq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float qt = s_warp_red[0][0] + s_warp_red[1][0] + s_warp_red[2][0] + s_warp_red[3][0];
            const float kt = s_warp_red[0][1] + s_warp_red[1][1] + s_warp_red[2][1] + s_warp_red[3][1];
            s_norm[0] = rsqrtf(qt + 1e-6f) * q_scale;
            s_norm[1] = rsqrtf(kt + 1e-6f);
        }
        __syncthreads();

        if (tid < D) {
            s_q[tid] = q_k * s_norm[0];
            s_k[tid] = k_k * s_norm[1];
        }
        __syncthreads();

        const float g_exp = __expf(g_buf[t * V_HEADS + vh]);
        const float beta  = beta_buf[t * V_HEADS + vh];

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] *= g_exp;
            kv_part = fmaf(s_reg[r], s_k[k_base + r], kv_part);
        }
        s_warp_red[warp][lane] = kv_part;
        __syncthreads();

        if (tid < V_SLICE) {
            const float kv_mem = (s_warp_red[0][tid] + s_warp_red[1][tid]) + (s_warp_red[2][tid] + s_warp_red[3][tid])
                               + (s_warp_red[4][tid] + s_warp_red[5][tid]) + (s_warp_red[6][tid] + s_warp_red[7][tid]);
            const float v_val = row[2 * k_dim + vh * D + v_base + tid];
            s_delta[tid] = (v_val - kv_mem) * beta;
        }
        __syncthreads();

        const float dv = s_delta[lane];
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] = fmaf(s_k[k_base + r], dv, s_reg[r]);
            out_part = fmaf(s_reg[r], s_q[k_base + r], out_part);
        }
        s_warp_red[warp][lane] = out_part;
        __syncthreads();

        if (tid < V_SLICE) {
            const float o_val = (s_warp_red[0][tid] + s_warp_red[1][tid]) + (s_warp_red[2][tid] + s_warp_red[3][tid])
                              + (s_warp_red[4][tid] + s_warp_red[5][tid]) + (s_warp_red[6][tid] + s_warp_red[7][tid]);
            out[(size_t(t) * V_HEADS + vh) * D + v_base + tid] = o_val;
        }
        if (state_hist && t < M - 1) {
            float* sh = state_hist + size_t(t) * hist_stride + s_off;
            #pragma unroll
            for (int r = 0; r < K_PER; ++r) sh[r * D] = s_reg[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < K_PER; ++r) s_ptr[r * D] = s_reg[r];
}

// Pre-normalize Q (scaled by 1/sqrt(128)) and K (L2 norm) in-place across all (m, kh) ONCE!
__global__ __launch_bounds__(128)
void gdn_l2norm_qk_d128_kernel(float* __restrict__ qkv, int M, int K_HEADS, int V_HEADS) {
    constexpr int D = 128;
    const int m  = blockIdx.x;
    const int kh = blockIdx.y;
    if (m >= M || kh >= K_HEADS) return;
    const int d = threadIdx.x;
    const int k_dim = K_HEADS * D;
    const int qkv_dim = 2 * k_dim + V_HEADS * D;
    float* row = qkv + size_t(m) * size_t(qkv_dim);
    const float qv = row[kh * D + d];
    const float kv = row[k_dim + kh * D + d];
    float qsq = qv * qv, ksq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, off);
        ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, off);
    }
    __shared__ float s_q[4], s_k[4];
    if ((d & 31) == 0) {
        s_q[d >> 5] = qsq;
        s_k[d >> 5] = ksq;
    }
    __syncthreads();
    if (d == 0) {
        constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
        s_q[0] = rsqrtf((s_q[0] + s_q[1] + s_q[2] + s_q[3]) + 1e-6f) * Q_SCALE;
        s_k[0] = rsqrtf((s_k[0] + s_k[1] + s_k[2] + s_k[3]) + 1e-6f);
    }
    __syncthreads();
    row[kh * D + d]         = qv * s_q[0];
    row[k_dim + kh * D + d] = kv * s_k[0];
}

// Fast prefill GDN recurrence on pre-normalized Q, K:
// 128 threads (4 warps x 32 K-rows x 32 V-cols) -> 2x higher WGP occupancy, 2x fewer warp partial sums,
// and only 3 __syncthreads() per token (down from 6)!
__global__ __launch_bounds__(128)
void gdn_recurrence_d128_prenorm_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state,
    float* __restrict__ out,
    int M, int K_HEADS, int V_HEADS)
{
    constexpr int D = 128;
    constexpr int V_SLICE = 32;
    constexpr int K_PER = 32;

    const int vh = blockIdx.x;
    const int vs = blockIdx.y;
    const int kh = vh % K_HEADS;
    const int v_base = vs * V_SLICE;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 0..3
    const int lane = tid & 31; // 0..31
    const int k_base = warp * K_PER;

    const int k_dim = K_HEADS * D;
    const int v_dim = V_HEADS * D;
    const int qkv_dim = 2 * k_dim + v_dim;

    const size_t s_off = (size_t(vh) * D + k_base) * D + v_base + lane;
    float* s_ptr = state + s_off;
    float s_reg[K_PER];
    #pragma unroll
    for (int r = 0; r < K_PER; ++r) s_reg[r] = s_ptr[r * D];

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_warp_red[4][V_SLICE];
    __shared__ float s_delta[V_SLICE];

    for (int t = 0; t < M; ++t) {
        const float* row = qkv + size_t(t) * size_t(qkv_dim);
        s_q[tid] = row[kh * D + tid];
        s_k[tid] = row[k_dim + kh * D + tid];
        __syncthreads();

        const float g_exp = __expf(g_buf[t * V_HEADS + vh]);
        const float beta  = beta_buf[t * V_HEADS + vh];

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] *= g_exp;
            kv_part = fmaf(s_reg[r], s_k[k_base + r], kv_part);
        }
        s_warp_red[warp][lane] = kv_part;
        __syncthreads();

        if (tid < V_SLICE) {
            const float kv_mem = (s_warp_red[0][tid] + s_warp_red[1][tid]) +
                                 (s_warp_red[2][tid] + s_warp_red[3][tid]);
            const float v_val = row[2 * k_dim + vh * D + v_base + tid];
            s_delta[tid] = (v_val - kv_mem) * beta;
        }
        __syncthreads();

        const float dv = s_delta[lane];
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] = fmaf(s_k[k_base + r], dv, s_reg[r]);
            out_part = fmaf(s_reg[r], s_q[k_base + r], out_part);
        }
        s_warp_red[warp][lane] = out_part;
        __syncthreads();

        if (tid < V_SLICE) {
            const float o_val = (s_warp_red[0][tid] + s_warp_red[1][tid]) +
                                (s_warp_red[2][tid] + s_warp_red[3][tid]);
            out[(size_t(t) * V_HEADS + vh) * D + v_base + tid] = o_val;
        }
    }

    #pragma unroll
    for (int r = 0; r < K_PER; ++r) s_ptr[r * D] = s_reg[r];
}

__global__ __launch_bounds__(128)
void gdn_norm_and_gate_d128_kernel(
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ ssm_norm,
    int M, int V_HEADS, float eps)
{
    constexpr int D = 128;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= V_HEADS) return;
    const int d = threadIdx.x;

    const size_t off = (size_t(m) * V_HEADS + h) * D + d;
    const float ov = out[off];
    float sq = ov * ov;
    #pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off_s);
    __shared__ float s_red[4];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + eps);
    }
    __syncthreads();
    const float zv = z_gate[off];
    const float sig_z = 1.0f / (1.0f + __expf(-zv));
    out[off] = ov * s_red[0] * ssm_norm[d] * sig_z;
}

// ============================================================================
// 7. QSA (Qwen Sparse Attention) Kernels (D=256, rope=64, INT8 KV)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_q_norm_rope_d256_kernel(
    const float* __restrict__ qg_in,
    const float* __restrict__ q_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int past_len, int M, int H_Q, int rope_dim, float rope_theta, float eps)
{
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= H_Q) return;
    const int d = threadIdx.x; // 0..255

    const float* src = qg_in + (size_t(m) * H_Q + h) * (2 * D);
    const float qv = src[d];
    const float gv = src[D + d];
    gate_out[(size_t(m) * H_Q + h) * D + d] = gv;

    float sq = qv * qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_q[64];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();

    float qn = qv * s_red[0] * q_norm_w[d];
    if (d < rope_dim) s_q[d] = qn;
    __syncthreads();
    if (d < rope_dim) {
        const int half_r = rope_dim >> 1;
        const int pair = (d < half_r) ? d : (d - half_r);
        const float pos = float(past_len + m);
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(pos * inv_freq, &sn, &cs);
        qn = (d < half_r) ? (s_q[pair] * cs - s_q[pair + half_r] * sn)
                          : (s_q[pair + half_r] * cs + s_q[pair] * sn);
    }
    q_out[(size_t(m) * H_Q + h) * D + d] = qn;
}

__global__ __launch_bounds__(256)
void qsa_kv_norm_rope_quant_d256_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    int past_len, int M, int max_seq, int H_KV, int rope_dim, float rope_theta, float eps)
{
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= H_KV) return;
    const int pos = past_len + m;
    if (pos >= max_seq) return;

    const int d = threadIdx.x;
    const int grp = d >> 5;
    const int lane = d & 31;

    const size_t in_off = (size_t(m) * H_KV + h) * D + d;
    const float kv = k_in[in_off];
    const float vv = v_in[in_off];

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[64];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_w[d];
    if (d < rope_dim) s_k[d] = kn;
    __syncthreads();
    if (d < rope_dim) {
        const int half_r = rope_dim >> 1;
        const int pair = (d < half_r) ? d : (d - half_r);
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < half_r) ? (s_k[pair] * cs - s_k[pair + half_r] * sn)
                          : (s_k[pair + half_r] * cs + s_k[pair] * sn);
    }

    // Per-32-group symmetric INT8 quantization (1 warp = 1 group of 32!)
    float kmax = fabsf(kn), vmax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_xor_sync(0xFFFFFFFFu, kmax, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    }
    const float ks = (kmax > 1e-8f) ? (kmax / 127.0f) : 1e-8f;
    const float vs = (vmax > 1e-8f) ? (vmax / 127.0f) : 1e-8f;

    const size_t dst_off = (size_t(pos) * H_KV + h) * D + d;
    k_cache[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
    v_cache[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));
    if (lane == 0) {
        const size_t sc_off = (size_t(pos) * H_KV + h) * 8 + grp;
        k_scales[sc_off] = __float2half(ks);
        v_scales[sc_off] = __float2half(vs);
    }
}

// Per-32-group asymmetric KVarN K4V4 (V_BITS=4) / K4V2 (V_BITS=2) quantization:
// K4V4 = 320 B/head (-41% vs INT8), K4V2 = 256 B/head (-53% vs INT8)!
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_kv_norm_rope_quant_k4v4_d256_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    int past_len, int M, int max_seq, int H_KV, int rope_dim, float rope_theta, float eps)
{
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= H_KV) return;
    const int pos = past_len + m;
    if (pos >= max_seq) return;

    const int d = threadIdx.x;
    const int grp = d >> 5;
    const int lane = d & 31;

    const size_t in_off = (size_t(m) * H_KV + h) * D + d;
    const float kv = k_in[in_off];
    const float vv = v_in[in_off];

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[64];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_w[d];
    if (d < rope_dim) s_k[d] = kn;
    __syncthreads();
    if (d < rope_dim) {
        const int half_r = rope_dim >> 1;
        const int pair = (d < half_r) ? d : (d - half_r);
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < half_r) ? (s_k[pair] * cs - s_k[pair + half_r] * sn)
                          : (s_k[pair + half_r] * cs + s_k[pair] * sn);
    }

    float kmin = kn, kmax = kn, vmin = vv, vmax = vv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmin = fminf(kmin, __shfl_xor_sync(0xFFFFFFFFu, kmin, off));
        kmax = fmaxf(kmax, __shfl_xor_sync(0xFFFFFFFFu, kmax, off));
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    }
    constexpr float V_MAX_Q = (V_BITS == 2) ? 3.0f : 15.0f;
    constexpr int   V_MAX_I = (V_BITS == 2) ? 3 : 15;
    const float ks = (kmax - kmin > 1e-8f) ? ((kmax - kmin) / 15.0f) : 1e-8f;
    const float vs = (vmax - vmin > 1e-8f) ? ((vmax - vmin) / V_MAX_Q) : 1e-8f;

    const uint32_t kq = uint32_t(min(15, max(0, __float2int_rn((kn - kmin) / ks))));
    const uint32_t vq = uint32_t(min(V_MAX_I, max(0, __float2int_rn((vv - vmin) / vs))));
    const uint32_t kq_hi = __shfl_xor_sync(0xFFFFFFFFu, kq, 1);
    if ((d & 1) == 0) {
        const size_t dst_off = (size_t(pos) * H_KV + h) * (D / 2) + (d >> 1);
        k_cache[dst_off] = uint8_t(kq | (kq_hi << 4));
    }
    if constexpr (V_BITS == 4) {
        const uint32_t vq_hi = __shfl_xor_sync(0xFFFFFFFFu, vq, 1);
        if ((d & 1) == 0) {
            const size_t dst_off = (size_t(pos) * H_KV + h) * (D / 2) + (d >> 1);
            v_cache[dst_off] = uint8_t(vq | (vq_hi << 4));
        }
    } else {
        const uint32_t v1 = __shfl_xor_sync(0xFFFFFFFFu, vq, 1);
        const uint32_t v2 = __shfl_xor_sync(0xFFFFFFFFu, vq, 2);
        const uint32_t v3 = __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if ((d & 3) == 0) {
            const size_t dst_off = (size_t(pos) * H_KV + h) * (D / 4) + (d >> 2);
            v_cache[dst_off] = uint8_t(vq | (v1 << 2) | (v2 << 4) | (v3 << 6));
        }
    }
    if (lane == 0) {
        const size_t sc_off = ((size_t(pos) * H_KV + h) * 8 + grp) * 2;
        k_scales[sc_off + 0] = __float2half(ks);
        k_scales[sc_off + 1] = __float2half(kmin);
        v_scales[sc_off + 0] = __float2half(vs);
        v_scales[sc_off + 1] = __float2half(vmin);
    }
}

__global__ __launch_bounds__(128)
void qsa_idx_q_norm_rope_d128_kernel(
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_q_norm,
    float* __restrict__ idx_q_out,
    int past_len, int M, int H_IQ, int rope_dim, float rope_theta, float eps)
{
    constexpr int D = 128;
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= H_IQ) return;
    const int d = threadIdx.x;

    const size_t off = (size_t(m) * H_IQ + h) * D + d;
    const float v = idx_q_in[off];
    float sq = v * v;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, s);
    __shared__ float s_red[4], s_q[64];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + eps);
    __syncthreads();

    float qn = v * s_red[0] * idx_q_norm[d];
    if (d < rope_dim) s_q[d] = qn;
    __syncthreads();
    if (d < rope_dim) {
        const int half_r = rope_dim >> 1;
        const int pair = (d < half_r) ? d : (d - half_r);
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(float(past_len + m) * inv_freq, &sn, &cs);
        qn = (d < half_r) ? (s_q[pair] * cs - s_q[pair + half_r] * sn)
                          : (s_q[pair + half_r] * cs + s_q[pair] * sn);
    }
    idx_q_out[off] = qn;
}

__global__ __launch_bounds__(128)
void qsa_idx_update_pool_d128_kernel(
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_k_norm,
    __half* __restrict__ idx_raw_tail,
    __half* __restrict__ idx_pool,
    int past_len, int M, int max_blocks, int rope_dim, float rope_theta, float eps,
    __half* __restrict__ raw_hist, size_t hist_stride)
{
    constexpr int D = 128;
    const int d = threadIdx.x;
    __shared__ float s_red[4], s_k[64];

    for (int m = 0; m < M; ++m) {
        const int pos = past_len + m;
        const int slot = pos & 3;
        idx_raw_tail[slot * D + d] = __float2half(idx_k_in[size_t(m) * D + d]);
        __syncthreads();

        if (raw_hist && m < M - 1) {
            __half* rh = raw_hist + size_t(m) * hist_stride;
            rh[0 * D + d] = idx_raw_tail[0 * D + d];
            rh[1 * D + d] = idx_raw_tail[1 * D + d];
            rh[2 * D + d] = idx_raw_tail[2 * D + d];
            rh[3 * D + d] = idx_raw_tail[3 * D + d];
        }

        if (slot == 3) {
            float avg = 0.25f * (__half2float(idx_raw_tail[0 * D + d])
                               + __half2float(idx_raw_tail[1 * D + d])
                               + __half2float(idx_raw_tail[2 * D + d])
                               + __half2float(idx_raw_tail[3 * D + d]));
            float sq = avg * avg;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, s);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + eps);
            __syncthreads();

            float kn = avg * s_red[0] * idx_k_norm[d];
            if (d < rope_dim) s_k[d] = kn;
            __syncthreads();
            if (d < rope_dim) {
                const int half_r = rope_dim >> 1;
                const int pair = (d < half_r) ? d : (d - half_r);
                const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
                float sn, cs;
                sincosf(float(pos - 3) * inv_freq, &sn, &cs);
                kn = (d < half_r) ? (s_k[pair] * cs - s_k[pair + half_r] * sn)
                                  : (s_k[pair + half_r] * cs + s_k[pair] * sn);
            }
            const int blk = pos >> 2;
            if (blk < max_blocks) idx_pool[size_t(blk) * D + d] = __float2half(kn);
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_idx_score_blocks_kernel(
    const float* __restrict__ idx_q,
    const __half* __restrict__ idx_pool,
    float* __restrict__ scores,
    int past_len, int M, int score_stride, int topk_cap)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int abs_pos = past_len + m;
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    if (nb_q <= topk_cap) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    __shared__ float s_q[4][128];
    const float* q_src = idx_q + size_t(m) * 512;
    for (int i = tid; i < 512; i += 256) (&s_q[0][0])[i] = q_src[i];
    __syncthreads();

    const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][d0]);
    const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][d0]);
    const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][d0]);
    const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][d0]);
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    float* dst = scores + size_t(m) * size_t(score_stride);
    const int step = gridDim.x * 8;
    for (int blk = blockIdx.x * 8 + warp; blk < nb_q; blk += step) {
        const __half* pk = idx_pool + size_t(blk) * 128 + d0;
        const float k0 = __half2float(pk[0]), k1 = __half2float(pk[1]);
        const float k2 = __half2float(pk[2]), k3 = __half2float(pk[3]);
        float s0 = q0.x*k0 + q0.y*k1 + q0.z*k2 + q0.w*k3;
        float s1 = q1.x*k0 + q1.y*k1 + q1.z*k2 + q1.w*k3;
        float s2 = q2.x*k0 + q2.y*k1 + q2.z*k2 + q2.w*k3;
        float s3 = q3.x*k0 + q3.y*k1 + q3.z*k2 + q3.w*k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xFFFFFFFFu, s0, off);
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
            s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
            s3 += __shfl_down_sync(0xFFFFFFFFu, s3, off);
        }
        if (lane == 0) {
            dst[blk] = (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * INV_SQRT128;
        }
    }
}

// Fast histogram threshold + exact Top-K block selector (1 CTA per query m)
// Enhanced with SpinorMind Thermodynamic Entropy-Adaptive K_dyn & 1-Hop Coherence-Gated Anchor Expansion.
__global__ __launch_bounds__(256)
void qsa_idx_select_topk_kernel(
    const float* __restrict__ scores,
    const __half* __restrict__ idx_pool,
    int32_t* __restrict__ topk_blocks,
    int32_t* __restrict__ topk_counts,
    int past_len, int M, int score_stride, int topk_cap,
    int enable_adaptive_k = 0,
    int min_k = 128,
    int enable_wavefront = 0,
    float wavefront_tau = 0.65f)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int abs_pos = past_len + m;
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    int32_t* out_b = topk_blocks + size_t(m) * size_t(topk_cap);

    if (nb_q <= topk_cap) {
        for (int b = tid; b < nb_q; b += 256) out_b[b] = b;
        if (tid == 0) topk_counts[m] = nb_q;
        return;
    }

    const float* sc = scores + size_t(m) * size_t(score_stride);
    // Find min/max score
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (int b = tid; b < nb_q; b += 256) {
        const float v = sc[b];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    }
    __shared__ float s_min[8], s_max[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_cnt;
    __shared__ int s_eff_topk;
    if ((tid & 31) == 0) { s_min[tid >> 5] = lmin; s_max[tid >> 5] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = s_min[0], mx = s_max[0];
        for (int i = 1; i < 8; ++i) { mn = fminf(mn, s_min[i]); mx = fmaxf(mx, s_max[i]); }
        s_min[0] = mn;
        s_max[0] = (mx > mn + 1e-7f) ? mx : (mn + 1e-7f);
        s_cnt = 0;
        s_eff_topk = topk_cap;
    }
    s_hist[tid] = 0;
    __syncthreads();

    const float lo = s_min[0], hi = s_max[0];

    // 1. Thermodynamic Entropy-Adaptive K_dyn (per-head 0.25 scale for 4-head QSA indexer)
    if (enable_adaptive_k != 0) {
        float lz = 0.0f, lwz = 0.0f;
        for (int b = tid; b < nb_q; b += 256) {
            const float z = (sc[b] - hi) * 0.25f;
            const float w = expf(z);
            lz  += w;
            lwz += w * z;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lz  += __shfl_down_sync(0xFFFFFFFFu, lz, off);
            lwz += __shfl_down_sync(0xFFFFFFFFu, lwz, off);
        }
        if (lane == 0) { s_min[warp] = lz; s_max[warp] = lwz; }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            for (int w = 0; w < 8; ++w) { Z += s_min[w]; WZ += s_max[w]; }
            int k_dyn = topk_cap;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(topk_cap, max(16, min_k));
                k_dyn = int(ceilf(2.2f * eff_support));
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > topk_cap) k_dyn = topk_cap;
            }
            s_eff_topk = k_dyn;
        }
        __syncthreads();
    }

    const int eff_topk = s_eff_topk;
    const float inv_r = 255.0f / (hi - lo);
    for (int b = tid; b < nb_q; b += 256) {
        int bin = int((sc[b] - lo) * inv_r);
        bin = max(0, min(255, bin));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    __shared__ int s_cut_bin;
    if (tid == 0) {
        int acc = 0;
        int cut = 0;
        for (int bin = 255; bin >= 0; --bin) {
            if (acc + int(s_hist[bin]) >= eff_topk) { cut = bin; break; }
            acc += int(s_hist[bin]);
        }
        s_cut_bin = cut;
    }
    __syncthreads();

    const int cut_bin = s_cut_bin;
    // Pass 1: emit strictly above cut_bin
    for (int b = tid; b < nb_q; b += 256) {
        int bin = max(0, min(255, int((sc[b] - lo) * inv_r)));
        if (bin > cut_bin) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < eff_topk) out_b[pos] = b;
        }
    }
    __syncthreads();
    // Pass 2: fill remainder from cut_bin
    for (int b = tid; b < nb_q; b += 256) {
        if (s_cnt >= eff_topk) break;
        int bin = max(0, min(255, int((sc[b] - lo) * inv_r)));
        if (bin == cut_bin) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < eff_topk) out_b[pos] = b;
        }
    }
    __syncthreads();

    int cur_cnt = min(s_cnt, eff_topk);

    // 2. 1-Hop Coherence-Gated Anchor Expansion on idx_pool (O(eff_topk), <= 512 blocks)
    if (enable_wavefront != 0 && idx_pool != nullptr && cur_cnt > 0 && cur_cnt < topk_cap && topk_cap <= 512) {
        __shared__ int32_t s_sel[512];
        __shared__ int32_t s_add[512];
        __shared__ uint32_t s_add_cnt;
        for (int i = tid; i < cur_cnt; i += 256) s_sel[i] = out_b[i];
        if (tid == 0) s_add_cnt = 0u;
        __syncthreads();

        for (int i = warp; i < cur_cnt; i += 8) {
            const int b = s_sel[i];
            const __half* cur_p = idx_pool + size_t(b) * 128ULL + size_t(lane * 4);
            const float c0 = __half2float(cur_p[0]), c1 = __half2float(cur_p[1]);
            const float c2 = __half2float(cur_p[2]), c3 = __half2float(cur_p[3]);
            float na = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) na += __shfl_xor_sync(0xFFFFFFFFu, na, off);

            #pragma unroll
            for (int dir = -1; dir <= 1; dir += 2) {
                const int cand = b + dir;
                if (cand < 0 || cand >= nb_q) continue;
                bool dup = false;
                for (int k = lane; k < cur_cnt; k += 32) {
                    if (s_sel[k] == cand) dup = true;
                }
                if (__any_sync(0xFFFFFFFFu, dup)) continue;
                const __half* nb_p = idx_pool + size_t(cand) * 128ULL + size_t(lane * 4);
                const float p0 = __half2float(nb_p[0]), p1 = __half2float(nb_p[1]);
                const float p2 = __half2float(nb_p[2]), p3 = __half2float(nb_p[3]);
                float dab = c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3;
                float nb  = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dab += __shfl_xor_sync(0xFFFFFFFFu, dab, off);
                    nb  += __shfl_xor_sync(0xFFFFFFFFu, nb, off);
                }
                if (lane == 0) {
                    const float cos_v = dab * rsqrtf(na * nb + 1e-12f);
                    if (cos_v >= wavefront_tau) {
                        const uint32_t slot = atomicAdd(&s_add_cnt, 1u);
                        if (slot < 512u) s_add[slot] = cand;
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int n_add = int(min(s_add_cnt, 512u));
            int out_cnt = cur_cnt;
            for (int j = 0; j < n_add && out_cnt < topk_cap; ++j) {
                const int cand = s_add[j];
                bool seen = false;
                for (int k = 0; k < out_cnt; ++k) {
                    if (s_sel[k] == cand) { seen = true; break; }
                }
                if (!seen) {
                    s_sel[out_cnt] = cand;
                    out_b[out_cnt] = cand;
                    ++out_cnt;
                }
            }
            topk_counts[m] = out_cnt;
        }
        return;
    }

    if (tid == 0) topk_counts[m] = cur_cnt;
}

// QSA INT8 FlashAttention (8-warp Split-KV, 8 dims/lane, uint2 64-bit KV loads, 1 barrier total!)
// Handles both dense (topk_blocks == nullptr or seq <= 2051) and sparse (top-512 4-tok blocks + tail).
__global__ __launch_bounds__(256)
void qsa_attention_int8_d256_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int H_Q, int H_KV, int topk_cap, int compress,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= H_Q) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int d0   = lane << 3;   // 0, 8, ..., 248 (all 8 dims lie inside quant group grp = lane >> 2!)
    const int grp  = lane >> 2;   // 0..7
    const int q_per_kv = H_Q / H_KV;
    const int kvh = qh / q_per_kv;

    const size_t q_base = (size_t(m) * H_Q + qh) * D;
    const float4 qa = *reinterpret_cast<const float4*>(q_in + q_base + d0);
    const float4 qb = *reinterpret_cast<const float4*>(q_in + q_base + d0 + 4);
    const float scale = 0.0625f; // 1 / sqrt(256)
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;

    const int abs_pos = past_len + m;
    const int seq_len = abs_pos + 1;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto attend_pos = [&](int p) {
        const size_t kv_off = (size_t(p) * H_KV + kvh) * D + d0;
        const size_t sc_off = (size_t(p) * H_KV + kvh) * 8 + grp;
        const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
        const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        const float ks = __half2float(k_scales[sc_off]);
        const float vs = __half2float(v_scales[sc_off]);

        const int8_t* kp = reinterpret_cast<const int8_t*>(&k_raw);
        const int8_t* vp = reinterpret_cast<const int8_t*>(&v_raw);

        float prod = fmaf(q0, float(kp[0]), fmaf(q1, float(kp[1]), fmaf(q2, float(kp[2]),
                     fmaf(q3, float(kp[3]), fmaf(q4, float(kp[4]), fmaf(q5, float(kp[5]),
                     fmaf(q6, float(kp[6]), q7 * float(kp[7])))))))) * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        }

        const float score = prod + (kv_logit_bias ? kv_logit_bias[p] : 0.0f);
        const float m_new = fmaxf(m_w, score);
        const float alpha = __expf(m_w - m_new);
        const float p_w   = __expf(score - m_new);
        l_w = l_w * alpha + p_w;
        const float wv = p_w * vs;
        a0 = fmaf(wv, float(vp[0]), a0 * alpha);
        a1 = fmaf(wv, float(vp[1]), a1 * alpha);
        a2 = fmaf(wv, float(vp[2]), a2 * alpha);
        a3 = fmaf(wv, float(vp[3]), a3 * alpha);
        a4 = fmaf(wv, float(vp[4]), a4 * alpha);
        a5 = fmaf(wv, float(vp[5]), a5 * alpha);
        a6 = fmaf(wv, float(vp[6]), a6 * alpha);
        a7 = fmaf(wv, float(vp[7]), a7 * alpha);
        m_w = m_new;
    };

    const bool use_sparse = (topk_blocks != nullptr && topk_counts != nullptr && seq_len > topk_cap * compress + (compress - 1));
    if (!use_sparse) {
        for (int p = warp; p < seq_len; p += 8) {
            attend_pos(p);
        }
    } else {
        const int n_sel = topk_counts[m];
        const int32_t* blks = topk_blocks + size_t(m) * size_t(topk_cap);
        const int tot_blk_toks = n_sel * compress;
        for (int idx = warp; idx < tot_blk_toks; idx += 8) {
            const int i = idx / compress;
            const int j = idx - i * compress;
            attend_pos(blks[i] * compress + j);
        }
        // Incomplete tail tokens not yet in a completed block
        const int tail_start = (seq_len / compress) * compress;
        for (int p = tail_start + warp; p < seq_len; p += 8) {
            attend_pos(p);
        }
    }

    // Single 8-warp log-sum-exp merge (ONLY 1 __syncthreads() for the entire attention pass!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp][d0 + 0] = a0;
    s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2;
    s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d0 + 4] = a4;
    s_acc[warp][d0 + 5] = a5;
    s_acc[warp][d0 + 6] = a6;
    s_acc[warp][d0 + 7] = a7;
    __syncthreads();

    float m_tot = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = __expf(s_m[w] - m_tot);
            l_tot += s_l[w] * sc;
            o_d = fmaf(sc, s_acc[w][tid], o_d);
        }
    }
    const float attn_o = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
    const float gate_s = 1.0f / (1.0f + __expf(-q_gate[q_base + tid]));
    out_f32[q_base + tid] = attn_o * gate_s;
}

// QSA KVarN K4V4 (V_BITS=4) / K4V2 (V_BITS=2) FlashAttention (8-warp Split-KV, 8 dims/lane)
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_attention_k4v4_d256_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int H_Q, int H_KV, int topk_cap, int compress,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 256;
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= H_Q) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane << 3;
    const int grp  = lane >> 2;
    const int q_per_kv = H_Q / H_KV;
    const int kvh = qh / q_per_kv;

    const size_t q_base = (size_t(m) * H_Q + qh) * D;
    const float4 qa = *reinterpret_cast<const float4*>(q_in + q_base + d0);
    const float4 qb = *reinterpret_cast<const float4*>(q_in + q_base + d0 + 4);
    const float scale = 0.0625f;
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;
    const float q_sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);

    const int abs_pos = past_len + m;
    const int seq_len = abs_pos + 1;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto attend_pos = [&](int p) {
        const size_t k_off  = (size_t(p) * H_KV + kvh) * (D / 2) + (lane << 2);
        const size_t sc_off = ((size_t(p) * H_KV + kvh) * 8 + grp) * 2;
        const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(k_cache + k_off);
        const float ks   = __half2float(k_scales[sc_off + 0]);
        const float kmin = __half2float(k_scales[sc_off + 1]);
        const float vs   = __half2float(v_scales[sc_off + 0]);
        const float vmin = __half2float(v_scales[sc_off + 1]);

        float prod = fmaf(q0, float(k_raw & 15u),
                     fmaf(q1, float((k_raw >> 4) & 15u),
                     fmaf(q2, float((k_raw >> 8) & 15u),
                     fmaf(q3, float((k_raw >> 12) & 15u),
                     fmaf(q4, float((k_raw >> 16) & 15u),
                     fmaf(q5, float((k_raw >> 20) & 15u),
                     fmaf(q6, float((k_raw >> 24) & 15u),
                          q7 * float((k_raw >> 28) & 15u)))))))) * ks + q_sum * kmin;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        }

        const float score = prod + (kv_logit_bias ? kv_logit_bias[p] : 0.0f);
        const float m_new = fmaxf(m_w, score);
        const float alpha = __expf(m_w - m_new);
        const float p_w   = __expf(score - m_new);
        l_w = l_w * alpha + p_w;
        const float wv   = p_w * vs;
        const float wmin = p_w * vmin;
        if constexpr (V_BITS == 4) {
            const uint32_t v_raw = *reinterpret_cast<const uint32_t*>(v_cache + k_off);
            a0 = fmaf(wv, float(v_raw & 15u),         fmaf(alpha, a0, wmin));
            a1 = fmaf(wv, float((v_raw >> 4) & 15u),  fmaf(alpha, a1, wmin));
            a2 = fmaf(wv, float((v_raw >> 8) & 15u),  fmaf(alpha, a2, wmin));
            a3 = fmaf(wv, float((v_raw >> 12) & 15u), fmaf(alpha, a3, wmin));
            a4 = fmaf(wv, float((v_raw >> 16) & 15u), fmaf(alpha, a4, wmin));
            a5 = fmaf(wv, float((v_raw >> 20) & 15u), fmaf(alpha, a5, wmin));
            a6 = fmaf(wv, float((v_raw >> 24) & 15u), fmaf(alpha, a6, wmin));
            a7 = fmaf(wv, float((v_raw >> 28) & 15u), fmaf(alpha, a7, wmin));
        } else {
            const size_t v_off = (size_t(p) * H_KV + kvh) * (D / 4) + (lane << 1);
            const uint32_t v_raw = uint32_t(*reinterpret_cast<const uint16_t*>(v_cache + v_off));
            a0 = fmaf(wv, float(v_raw & 3u),         fmaf(alpha, a0, wmin));
            a1 = fmaf(wv, float((v_raw >> 2) & 3u),  fmaf(alpha, a1, wmin));
            a2 = fmaf(wv, float((v_raw >> 4) & 3u),  fmaf(alpha, a2, wmin));
            a3 = fmaf(wv, float((v_raw >> 6) & 3u),  fmaf(alpha, a3, wmin));
            a4 = fmaf(wv, float((v_raw >> 8) & 3u),  fmaf(alpha, a4, wmin));
            a5 = fmaf(wv, float((v_raw >> 10) & 3u), fmaf(alpha, a5, wmin));
            a6 = fmaf(wv, float((v_raw >> 12) & 3u), fmaf(alpha, a6, wmin));
            a7 = fmaf(wv, float((v_raw >> 14) & 3u), fmaf(alpha, a7, wmin));
        }
        m_w = m_new;
    };

    const bool use_sparse = (topk_blocks != nullptr && topk_counts != nullptr && seq_len > topk_cap * compress + (compress - 1));
    if (!use_sparse) {
        for (int p = warp; p < seq_len; p += 8) attend_pos(p);
    } else {
        const int n_sel = topk_counts[m];
        const int32_t* blks = topk_blocks + size_t(m) * size_t(topk_cap);
        const int tot_blk_toks = n_sel * compress;
        for (int idx = warp; idx < tot_blk_toks; idx += 8) {
            const int i = idx / compress;
            const int j = idx - i * compress;
            attend_pos(blks[i] * compress + j);
        }
        const int tail_start = (seq_len / compress) * compress;
        for (int p = tail_start + warp; p < seq_len; p += 8) attend_pos(p);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp][d0 + 0] = a0; s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2; s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d0 + 4] = a4; s_acc[warp][d0 + 5] = a5;
    s_acc[warp][d0 + 6] = a6; s_acc[warp][d0 + 7] = a7;
    __syncthreads();

    float m_tot = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = __expf(s_m[w] - m_tot);
            l_tot += s_l[w] * sc;
            o_d = fmaf(sc, s_acc[w][tid], o_d);
        }
    }
    const float attn_o = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
    const float gate_s = 1.0f / (1.0f + __expf(-q_gate[q_base + tid]));
    out_f32[q_base + tid] = attn_o * gate_s;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
using qsa_wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using qsa_wmma_f32x8_t   = float __attribute__((ext_vector_type(8)));
using qsa_wmma_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ qsa_wmma_bf16x16_t qsa_ld_bf16x16(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    qsa_wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(qsa_wmma_bf16x16_t, v);
}

__device__ __forceinline__ qsa_wmma_f32x8_t qsa_wmma_16x16x16(
    qsa_wmma_bf16x16_t a, qsa_wmma_bf16x16_t b, qsa_wmma_f32x8_t c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ uint16_t qsa_f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// GQA-12 BF16 WMMA INT8 FlashAttention for QSA Prefill (H_Q=24, H_KV=2, D=256):
// Grid: (M, H_KV=2), Block: 256 (8 warps). Each CTA processes ALL 12 Q heads sharing 1 KV head
// simultaneously (12x less KV cache bandwidth + BF16 WMMA for both Q@K^T and P@V!).
// Works identically for both dense (seq <= 2051) and block-sparse (top-512 4-tok blocks + tail).
__global__ __launch_bounds__(256)
void qsa_attention_int8_gqa12_wmma_d256_gfx11_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int H_Q, int H_KV, int topk_cap, int compress,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 256;
    constexpr int GQA = 12;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    if (m >= M || kvh >= H_KV) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int qh_base = kvh * GQA;

    // Keep total LDS = 32,064 B < 32 KiB -> 2 CTAs/WGP occupancy on RDNA3 gfx1100!
    __shared__ __nv_bfloat16 s_Q[16][256];
    __shared__ union {
        __nv_bfloat16 K[32][256];
        __nv_bfloat16 Vt[256][32];
    } s_kv;
    __shared__ float s_S_part[4][GQA][32];
    __shared__ __nv_bfloat16 s_P[16][32];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int32_t s_pos[32];
    __shared__ float s_bias[32];

    // 1. Load all 12 Q heads scaled by 1/sqrt(256) = 0.0625 into s_Q[0..11][0..255], zero rows 12..15
    constexpr float SCALE = 0.0625f;
    for (int i = tid; i < GQA * 64; i += 256) {
        const int q = i >> 6;
        const int d0 = (i & 63) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(q_in + (size_t(m) * H_Q + qh_base + q) * D + d0);
        uint2 b2;
        b2.x = uint32_t(qsa_f32_to_bf16_u16(qv.x * SCALE)) | (uint32_t(qsa_f32_to_bf16_u16(qv.y * SCALE)) << 16);
        b2.y = uint32_t(qsa_f32_to_bf16_u16(qv.z * SCALE)) | (uint32_t(qsa_f32_to_bf16_u16(qv.w * SCALE)) << 16);
        *reinterpret_cast<uint2*>(&s_Q[q][d0]) = b2;
    }
    for (int r = 12; r < 16; ++r) s_Q[r][tid] = __float2bfloat16(0.0f);
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    if (tid < 128) {
        const int pr = 12 + (tid >> 5);
        const int pc = tid & 31;
        s_P[pr][pc] = __float2bfloat16(0.0f);
    }
    __syncthreads();

    const int abs_pos = past_len + m;
    const int seq_len = abs_pos + 1;
    const bool use_sparse = (topk_blocks != nullptr && topk_counts != nullptr &&
                             seq_len > topk_cap * compress + (compress - 1));
    const int n_sel = use_sparse ? topk_counts[m] : 0;
    const int32_t* blks = use_sparse ? (topk_blocks + size_t(m) * size_t(topk_cap)) : nullptr;
    const int tot_blk_toks = n_sel * compress;
    const int tail_start = (seq_len / compress) * compress;
    const int tail_len = seq_len - tail_start;
    const int total_kv = use_sparse ? (tot_blk_toks + tail_len) : seq_len;

    // Each warp owns 2 D-tiles of 16 cols (32 cols/warp -> 256 cols/CTA!)
    qsa_wmma_f32x8_t o_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    qsa_wmma_f32x8_t o_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int d_col0 = warp * 32;
    const int d_col1 = warp * 32 + 16;

    const int k_id  = tid >> 3; // 0..31
    const int g_id  = tid & 7;  // 0..7
    const int kh_w  = warp & 1; // 0..1 (K keys 0..15 or 16..31)
    const int dq_w  = warp >> 1;// 0..3 (D quarter 0..3)

    for (int k0 = 0, tile_idx = 0; k0 < total_kv; k0 += 32, ++tile_idx) {
        const int tile_k = min(32, total_kv - k0);
        if (tid < 32) {
            int p = 0;
            if (tid < tile_k) {
                const int idx = k0 + tid;
                if (!use_sparse) {
                    p = idx;
                } else if (idx < tot_blk_toks) {
                    const int bi = idx / compress;
                    p = blks[bi] * compress + (idx - bi * compress);
                } else {
                    p = tail_start + (idx - tot_blk_toks);
                }
            }
            s_pos[tid] = p;
            s_bias[tid] = (tid < tile_k && kv_logit_bias) ? kv_logit_bias[p] : 0.0f;
        }
        __syncthreads();

        // 2. Dequantize tile_k INT8 Keys -> s_kv.K[0..31][0..255] BF16 (256 threads = 32 keys x 8 groups!)
        if (k_id < tile_k) {
            const int p = s_pos[k_id];
            const size_t kv_off = (size_t(p) * H_KV + kvh) * D + (g_id << 5);
            const size_t sc_off = (size_t(p) * H_KV + kvh) * 8 + g_id;
            const float ks = __half2float(k_scales[sc_off]);
            const uint4 raw0 = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint4 raw1 = *reinterpret_cast<const uint4*>(k_cache + kv_off + 16);
            const int8_t* kp0 = reinterpret_cast<const int8_t*>(&raw0);
            const int8_t* kp1 = reinterpret_cast<const int8_t*>(&raw1);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv.K[k_id][g_id << 5]);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int8_t* kp = (c == 0) ? kp0 : kp1;
                uint4 o0, o1;
                uint16_t* h0 = reinterpret_cast<uint16_t*>(&o0);
                uint16_t* h1 = reinterpret_cast<uint16_t*>(&o1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[j] = qsa_f32_to_bf16_u16(float(kp[j]) * ks);
                    h1[j] = qsa_f32_to_bf16_u16(float(kp[j + 8]) * ks);
                }
                dst4[c * 2 + 0] = o0;
                dst4[c * 2 + 1] = o1;
            }
        } else {
            uint4 z = {0, 0, 0, 0};
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv.K[k_id][g_id << 5]);
            dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
        }
        __syncthreads();

        // 3. Q[16, 256] @ K[32, 256]^T via BF16 WMMA (all 8 warps active: 2 K-halves x 4 D-quarters!)
        qsa_wmma_f32x8_t sp = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const qsa_wmma_bf16x16_t qa = qsa_ld_bf16x16(&s_Q[l16][dq_w * 64 + ks * 16]);
            const qsa_wmma_bf16x16_t kb = qsa_ld_bf16x16(&s_kv.K[kh_w * 16 + l16][dq_w * 64 + ks * 16]);
            sp = qsa_wmma_16x16x16(qa, kb, sp);
        }
        const int k_col = kh_w * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = 2 * i + hi;
            if (qr < GQA) s_S_part[dq_w][qr][k_col] = sp[i];
        }
        __syncthreads();

        // 4. Online Softmax across all 12 Q heads (each warp handles 1-2 Q heads, 32 lanes = 32 keys!)
        for (int q = warp; q < GQA; q += 8) {
            const float sc = (lane < tile_k)
                ? (s_S_part[0][q][lane] + s_S_part[1][q][lane] + s_S_part[2][q][lane] + s_S_part[3][q][lane] + s_bias[lane])
                : -FLT_MAX;
            float tmax = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float m_old = s_m[q];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (tile_idx == 0) ? 0.0f : __expf(m_old - m_new);
            const float pv    = (lane < tile_k) ? __expf(sc - m_new) : 0.0f;
            float psum = pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) {
                s_m[q] = m_new;
                s_l[q] = (tile_idx == 0) ? psum : (s_l[q] * alpha + psum);
                s_alpha[q] = alpha;
            }
            s_P[q][lane] = __float2bfloat16(pv);
        }
        __syncthreads();

        // 5. Dequantize tile_k INT8 Values transposed -> s_kv.Vt[0..255][0..31] BF16
        if (k_id < tile_k) {
            const int p = s_pos[k_id];
            const size_t kv_off = (size_t(p) * H_KV + kvh) * D + (g_id << 5);
            const size_t sc_off = (size_t(p) * H_KV + kvh) * 8 + g_id;
            const float vs = __half2float(v_scales[sc_off]);
            const uint4 raw0 = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            const uint4 raw1 = *reinterpret_cast<const uint4*>(v_cache + kv_off + 16);
            const int8_t* vp0 = reinterpret_cast<const int8_t*>(&raw0);
            const int8_t* vp1 = reinterpret_cast<const int8_t*>(&raw1);
            const int db = g_id << 5;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_kv.Vt[db + j][k_id]      = __float2bfloat16(float(vp0[j]) * vs);
                s_kv.Vt[db + 16 + j][k_id] = __float2bfloat16(float(vp1[j]) * vs);
            }
        } else {
            const int db = g_id << 5;
            const __nv_bfloat16 zb = __float2bfloat16(0.0f);
            #pragma unroll
            for (int j = 0; j < 32; ++j) s_kv.Vt[db + j][k_id] = zb;
        }
        __syncthreads();

        // 6. Rescale running O + accumulate P[16, 32] @ V[32, 256] via BF16 WMMA!
        if (tile_idx > 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float al = s_alpha[2 * i + hi];
                o_acc0[i] *= al;
                o_acc1[i] *= al;
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const qsa_wmma_bf16x16_t pa = qsa_ld_bf16x16(&s_P[l16][ks * 16]);
            const qsa_wmma_bf16x16_t v0 = qsa_ld_bf16x16(&s_kv.Vt[d_col0 + l16][ks * 16]);
            const qsa_wmma_bf16x16_t v1 = qsa_ld_bf16x16(&s_kv.Vt[d_col1 + l16][ks * 16]);
            o_acc0 = qsa_wmma_16x16x16(pa, v0, o_acc0);
            o_acc1 = qsa_wmma_16x16x16(pa, v1, o_acc1);
        }
        __syncthreads();
    }

    // 7. Normalize by 1/s_l[q] and apply fused output gating * sigmoid(q_gate)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = 2 * i + hi;
        if (q < GQA) {
            const float inv_l = (s_l[q] > 0.0f) ? (1.0f / s_l[q]) : 0.0f;
            const size_t base = (size_t(m) * H_Q + qh_base + q) * D;
            const size_t idx0 = base + size_t(d_col0 + l16);
            const size_t idx1 = base + size_t(d_col1 + l16);
            out_f32[idx0] = (o_acc0[i] * inv_l) / (1.0f + __expf(-q_gate[idx0]));
            out_f32[idx1] = (o_acc1[i] * inv_l) / (1.0f + __expf(-q_gate[idx1]));
        }
    }
}

// GQA-12 BF16 WMMA KVarN K4V4 (V_BITS=4) / K4V2 (V_BITS=2) FlashAttention on gfx1100 (LDS < 32 KiB)
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_attention_k4v4_gqa12_wmma_d256_gfx11_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ q_gate,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ topk_counts,
    float* __restrict__ out_f32,
    int past_len, int M, int H_Q, int H_KV, int topk_cap, int compress,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 256;
    constexpr int GQA = 12;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    if (m >= M || kvh >= H_KV) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int qh_base = kvh * GQA;

    __shared__ __nv_bfloat16 s_Q[16][256];
    __shared__ union {
        __nv_bfloat16 K[32][256];
        __nv_bfloat16 Vt[256][32];
    } s_kv;
    __shared__ float s_S_part[4][GQA][32];
    __shared__ __nv_bfloat16 s_P[16][32];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int32_t s_pos[32];
    __shared__ float s_bias[32];

    constexpr float SCALE = 0.0625f;
    for (int i = tid; i < GQA * 64; i += 256) {
        const int q = i >> 6;
        const int d0 = (i & 63) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(q_in + (size_t(m) * H_Q + qh_base + q) * D + d0);
        uint2 b2;
        b2.x = uint32_t(qsa_f32_to_bf16_u16(qv.x * SCALE)) | (uint32_t(qsa_f32_to_bf16_u16(qv.y * SCALE)) << 16);
        b2.y = uint32_t(qsa_f32_to_bf16_u16(qv.z * SCALE)) | (uint32_t(qsa_f32_to_bf16_u16(qv.w * SCALE)) << 16);
        *reinterpret_cast<uint2*>(&s_Q[q][d0]) = b2;
    }
    for (int r = 12; r < 16; ++r) s_Q[r][tid] = __float2bfloat16(0.0f);
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    if (tid < 128) {
        s_P[12 + (tid >> 5)][tid & 31] = __float2bfloat16(0.0f);
    }
    __syncthreads();

    const int abs_pos = past_len + m;
    const int seq_len = abs_pos + 1;
    const bool use_sparse = (topk_blocks != nullptr && topk_counts != nullptr &&
                             seq_len > topk_cap * compress + (compress - 1));
    const int n_sel = use_sparse ? topk_counts[m] : 0;
    const int32_t* blks = use_sparse ? (topk_blocks + size_t(m) * size_t(topk_cap)) : nullptr;
    const int tot_blk_toks = n_sel * compress;
    const int tail_start = (seq_len / compress) * compress;
    const int tail_len = seq_len - tail_start;
    const int total_kv = use_sparse ? (tot_blk_toks + tail_len) : seq_len;

    qsa_wmma_f32x8_t o_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    qsa_wmma_f32x8_t o_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int d_col0 = warp * 32;
    const int d_col1 = warp * 32 + 16;
    const int k_id = tid >> 3;
    const int g_id = tid & 7;
    const int kh_w = warp & 1;
    const int dq_w = warp >> 1;

    for (int k0 = 0, tile_idx = 0; k0 < total_kv; k0 += 32, ++tile_idx) {
        const int tile_k = min(32, total_kv - k0);
        if (tid < 32) {
            int p = 0;
            if (tid < tile_k) {
                const int idx = k0 + tid;
                if (!use_sparse) p = idx;
                else if (idx < tot_blk_toks) {
                    const int bi = idx / compress;
                    p = blks[bi] * compress + (idx - bi * compress);
                } else {
                    p = tail_start + (idx - tot_blk_toks);
                }
            }
            s_pos[tid] = p;
            s_bias[tid] = (tid < tile_k && kv_logit_bias) ? kv_logit_bias[p] : 0.0f;
        }
        __syncthreads();

        if (k_id < tile_k) {
            const int p = s_pos[k_id];
            const size_t kv_off = (size_t(p) * H_KV + kvh) * (D / 2) + (g_id << 4);
            const size_t sc_off = ((size_t(p) * H_KV + kvh) * 8 + g_id) * 2;
            const float ks   = __half2float(k_scales[sc_off + 0]);
            const float kmin = __half2float(k_scales[sc_off + 1]);
            const uint4 raw  = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            const uint8_t* kp = reinterpret_cast<const uint8_t*>(&raw);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv.K[k_id][g_id << 5]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 o;
                uint16_t* h = reinterpret_cast<uint16_t*>(&o);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t b = kp[c * 4 + j];
                    h[j * 2 + 0] = qsa_f32_to_bf16_u16(fmaf(float(b & 15u), ks, kmin));
                    h[j * 2 + 1] = qsa_f32_to_bf16_u16(fmaf(float(b >> 4),  ks, kmin));
                }
                dst4[c] = o;
            }
        } else {
            uint4 z = {0, 0, 0, 0};
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv.K[k_id][g_id << 5]);
            dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
        }
        __syncthreads();

        qsa_wmma_f32x8_t sp = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i) {
            const qsa_wmma_bf16x16_t qa = qsa_ld_bf16x16(&s_Q[l16][dq_w * 64 + ks_i * 16]);
            const qsa_wmma_bf16x16_t kb = qsa_ld_bf16x16(&s_kv.K[kh_w * 16 + l16][dq_w * 64 + ks_i * 16]);
            sp = qsa_wmma_16x16x16(qa, kb, sp);
        }
        const int k_col = kh_w * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = 2 * i + hi;
            if (qr < GQA) s_S_part[dq_w][qr][k_col] = sp[i];
        }
        __syncthreads();

        for (int q = warp; q < GQA; q += 8) {
            const float sc = (lane < tile_k)
                ? (s_S_part[0][q][lane] + s_S_part[1][q][lane] + s_S_part[2][q][lane] + s_S_part[3][q][lane] + s_bias[lane])
                : -FLT_MAX;
            float tmax = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float m_old = s_m[q];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = (tile_idx == 0) ? 0.0f : __expf(m_old - m_new);
            const float pv    = (lane < tile_k) ? __expf(sc - m_new) : 0.0f;
            float psum = pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) {
                s_m[q] = m_new;
                s_l[q] = (tile_idx == 0) ? psum : (s_l[q] * alpha + psum);
                s_alpha[q] = alpha;
            }
            s_P[q][lane] = __float2bfloat16(pv);
        }
        __syncthreads();

        if (k_id < tile_k) {
            const int p = s_pos[k_id];
            const size_t sc_off = ((size_t(p) * H_KV + kvh) * 8 + g_id) * 2;
            const float vs   = __half2float(v_scales[sc_off + 0]);
            const float vmin = __half2float(v_scales[sc_off + 1]);
            const int db = g_id << 5;
            if constexpr (V_BITS == 4) {
                const size_t kv_off = (size_t(p) * H_KV + kvh) * (D / 2) + (g_id << 4);
                const uint4 raw  = *reinterpret_cast<const uint4*>(v_cache + kv_off);
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = vp[j];
                    s_kv.Vt[db + j * 2 + 0][k_id] = __float2bfloat16(fmaf(float(b & 15u), vs, vmin));
                    s_kv.Vt[db + j * 2 + 1][k_id] = __float2bfloat16(fmaf(float(b >> 4),  vs, vmin));
                }
            } else {
                const size_t kv_off = (size_t(p) * H_KV + kvh) * (D / 4) + (g_id << 3);
                const uint2 raw  = *reinterpret_cast<const uint2*>(v_cache + kv_off);
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = vp[j];
                    s_kv.Vt[db + j * 4 + 0][k_id] = __float2bfloat16(fmaf(float(b & 3u),        vs, vmin));
                    s_kv.Vt[db + j * 4 + 1][k_id] = __float2bfloat16(fmaf(float((b >> 2) & 3u), vs, vmin));
                    s_kv.Vt[db + j * 4 + 2][k_id] = __float2bfloat16(fmaf(float((b >> 4) & 3u), vs, vmin));
                    s_kv.Vt[db + j * 4 + 3][k_id] = __float2bfloat16(fmaf(float((b >> 6) & 3u), vs, vmin));
                }
            }
        } else {
            const int db = g_id << 5;
            const __nv_bfloat16 zb = __float2bfloat16(0.0f);
            #pragma unroll
            for (int j = 0; j < 32; ++j) s_kv.Vt[db + j][k_id] = zb;
        }
        __syncthreads();

        if (tile_idx > 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float al = s_alpha[2 * i + hi];
                o_acc0[i] *= al;
                o_acc1[i] *= al;
            }
        }
        #pragma unroll
        for (int ks_i = 0; ks_i < 2; ++ks_i) {
            const qsa_wmma_bf16x16_t pa = qsa_ld_bf16x16(&s_P[l16][ks_i * 16]);
            const qsa_wmma_bf16x16_t v0 = qsa_ld_bf16x16(&s_kv.Vt[d_col0 + l16][ks_i * 16]);
            const qsa_wmma_bf16x16_t v1 = qsa_ld_bf16x16(&s_kv.Vt[d_col1 + l16][ks_i * 16]);
            o_acc0 = qsa_wmma_16x16x16(pa, v0, o_acc0);
            o_acc1 = qsa_wmma_16x16x16(pa, v1, o_acc1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = 2 * i + hi;
        if (q < GQA) {
            const float inv_l = (s_l[q] > 0.0f) ? (1.0f / s_l[q]) : 0.0f;
            const size_t base = (size_t(m) * H_Q + qh_base + q) * D;
            const size_t idx0 = base + size_t(d_col0 + l16);
            const size_t idx1 = base + size_t(d_col1 + l16);
            out_f32[idx0] = (o_acc0[i] * inv_l) / (1.0f + __expf(-q_gate[idx0]));
            out_f32[idx1] = (o_acc1[i] * inv_l) / (1.0f + __expf(-q_gate[idx1]));
        }
    }
}
#endif

// ============================================================================
// 8. MoE Router Softmax + Top-K + Renormalize (1 CTA per token m, 256 threads)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_softmax_topk_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int E, int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(m) * size_t(E);

    __shared__ float s_probs[1024]; // supports up to 1024 experts
    __shared__ float s_red[8];

    float lmax = -FLT_MAX;
    for (int e = tid; e < E; e += 256) lmax = fmaxf(lmax, row[e]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        s_red[0] = mx;
    }
    __syncthreads();
    const float max_v = s_red[0];

    float lsum = 0.0f;
    for (int e = tid; e < E; e += 256) {
        const float p = __expf(row[e] - max_v);
        s_probs[e] = p;
        lsum += p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float sm = 0.0f;
        for (int i = 0; i < 8; ++i) sm += s_red[i];
        s_red[0] = 1.0f / fmaxf(sm, 1e-12f);
    }
    __syncthreads();
    const float inv_s = s_red[0];
    for (int e = tid; e < E; e += 256) s_probs[e] *= inv_s;
    __syncthreads();

    // Iterative parallel Top-K selection (K=10)
    __shared__ int32_t s_best_id[8];
    __shared__ float s_best_val[8];
    __shared__ float s_wsum;
    if (tid == 0) s_wsum = 0.0f;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int32_t bi = 0;
        for (int e = tid; e < E; e += 256) {
            const float p = s_probs[e];
            if (p > bv) { bv = p; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) {
            s_best_val[tid >> 5] = bv;
            s_best_id[tid >> 5]  = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = s_best_val[0];
            int32_t mi = s_best_id[0];
            for (int i = 1; i < 8; ++i) {
                if (s_best_val[i] > mv || (s_best_val[i] == mv && s_best_id[i] < mi)) {
                    mv = s_best_val[i];
                    mi = s_best_id[i];
                }
            }
            topk_ids[m * K + k] = mi;
            topk_weights[m * K + k] = mv;
            s_probs[mi] = -2.0f;
            s_wsum += mv;
        }
        __syncthreads();
    }
    if (tid < K) {
        topk_weights[m * K + tid] /= fmaxf(s_wsum, 1e-12f);
    }
}

__global__ __launch_bounds__(256)
void silu_mul_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out[idx] = (g / (1.0f + __expf(-g))) * up[idx];
    }
}

__global__ __launch_bounds__(256)
void shexp_gated_add_kernel(
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_logit,
    float* __restrict__ y_out,
    int M, int H, bool add_to_y)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * size_t(H)) return;
    const int m = int(idx / size_t(H));
    const float g = 1.0f / (1.0f + __expf(-shexp_logit[m]));
    const float v = g * shexp_out[idx];
    if (add_to_y) y_out[idx] += v;
    else          y_out[idx]  = v;
}

// ============================================================================
// 9. GPU Argmax over Vocab Logits (1 CTA, 256 threads)
// ============================================================================
__global__ __launch_bounds__(256)
void argmax_f32_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int V) {
    const int tid = threadIdx.x;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = s_v[0];
        int32_t mi = s_i[0];
        for (int i = 1; i < 8; ++i) {
            if (s_v[i] > mv || (s_v[i] == mv && s_i[i] < mi)) { mv = s_v[i]; mi = s_i[i]; }
        }
        *out_idx = mi;
    }
}

__global__ __launch_bounds__(256)
void argmax_batch_f32_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int M, int V) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + size_t(m) * size_t(V);
    const int tid = threadIdx.x;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = s_v[0];
        int32_t mi = s_i[0];
        for (int i = 1; i < 8; ++i) {
            if (s_v[i] > mv || (s_v[i] == mv && s_i[i] < mi)) { mv = s_v[i]; mi = s_i[i]; }
        }
        out_idx[m] = mi;
    }
}

// Fused M=1 Router [E, H] + Shared Expert Gate [1, H] BF16 Split-K GEMV (saves 48 tiny launches/tok!)
__global__ __launch_bounds__(128)
void router_and_shexp_gate_bf16_m1_kernel(
    const uint16_t* __restrict__ W_router,
    const uint16_t* __restrict__ W_shexp,
    const float* __restrict__ x,
    float* __restrict__ router_logits,
    float* __restrict__ shexp_logit,
    int E, int H)
{
    const int row = blockIdx.x;
    if (row > E) return;
    const int tid = threadIdx.x;
    const bool is_sh = (row == E);
    const uint4* w_row = reinterpret_cast<const uint4*>(
        is_sh ? W_shexp : (W_router + size_t(row) * size_t(H)));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = H >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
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
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (is_sh) shexp_logit[0] = tot;
        else       router_logits[row] = tot;
    }
}

__global__ __launch_bounds__(128)
void router_and_shexp_gate_q8_m1_kernel(
    const uint8_t* __restrict__ W_router_q8,
    const uint16_t* __restrict__ W_shexp_bf16,
    const float* __restrict__ x,
    float* __restrict__ router_logits,
    float* __restrict__ shexp_logit,
    int num_experts, int H)
{
    const int row = blockIdx.x;
    if (row > num_experts) return;
    const bool is_sh = (row == num_experts);
    const int tid = threadIdx.x;
    float acc = 0.0f;
    if (is_sh) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_shexp_bf16);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n8 = H >> 3;
        for (int i = tid; i < n8; i += 128) {
            const uint4 wv = __ldg(w_row + i);
            const float4 xa = x4[i * 2 + 0];
            const float4 xb = x4[i * 2 + 1];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                  fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
        }
    } else {
        const int ng = H >> 5;
        const size_t rb = size_t(ng) * 34ULL;
        const uint8_t* w_row = W_router_q8 + size_t(row) * rb;
        for (int g = tid; g < ng; g += 128) {
            acc += hc_dot_q8_g32(w_row + size_t(g) * 34ULL, x + (g << 5));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (is_sh) shexp_logit[0] = tot;
        else       router_logits[row] = tot;
    }
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_expand_streams_f32(const float* emb_f32, float* streams_f32, int M, int H, int hc_mult, cudaStream_t stream) {
    const size_t n = size_t(M) * size_t(H);
    expand_streams_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(emb_f32, streams_f32, M, H, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_apply_and_rmsnorm(
    float* streams_f32, const float* y_prev, const float* post_prev,
    const float* norm_w, float* normed_f32,
    int M, int H, int hc_mult, float eps, cudaStream_t stream)
{
    dim3 grid(M, hc_mult);
    hc_apply_rmsnorm_kernel<<<grid, 256, 0, stream>>>(
        streams_f32, y_prev, post_prev, norm_w, normed_f32, M, H, hc_mult, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_act(float* down_t_f32, float* post_f32, int M, int R, int hc_mult, cudaStream_t stream) {
    const size_t n = size_t(M) * size_t(R) + (post_f32 ? size_t(M) * size_t(hc_mult) : 0);
    hc_down_inject_act_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(down_t_f32, post_f32, M, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix(const float* up_f32, const float* normed_f32, float* mixed_f32, int M, int H, int hc_mult, cudaStream_t stream) {
    const size_t n = size_t(M) * size_t(H);
    hc_up_mix_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(up_f32, normed_f32, mixed_f32, M, H, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ple_norm_dot_gate(
    const float* key_raw, const float* streams,
    const float* norm_key, const float* norm_query,
    float* gate_alpha, int M, int H, int hc_mult, float eps, cudaStream_t stream)
{
    dim3 grid(M, hc_mult);
    ple_norm_dot_gate_kernel<<<grid, 256, 0, stream>>>(
        key_raw, streams, norm_key, norm_query, gate_alpha, M, H, hc_mult, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ple_gate_and_conv_norm(
    const float* gate_alpha, const float* val_raw, const float* norm_conv,
    float* gated_f32, float* normed_conv_f32, int M, int H, int hc_mult, float eps, cudaStream_t stream)
{
    dim3 grid(M, hc_mult);
    ple_gate_and_conv_norm_kernel<<<grid, 256, 0, stream>>>(
        gate_alpha, val_raw, norm_conv, gated_f32, normed_conv_f32, M, H, hc_mult, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ple_dilated_conv_add(
    const float* normed_conv, const float* gated_f32, const __half* conv_w_f16,
    float* conv_state, float* streams_f32, int M, int C, int dil, cudaStream_t stream,
    float* state_hist, size_t hist_stride)
{
    ple_dilated_conv_add_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        normed_conv, gated_f32, conv_w_f16, conv_state, streams_f32, M, C, dil, state_hist, hist_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_gdn_conv1d_silu(
    float* qkv_f32, const float* conv_w_f32, float* conv_state_f32, int M, int C, cudaStream_t stream,
    float* state_hist, size_t hist_stride)
{
    gdn_conv1d_silu_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        qkv_f32, conv_w_f32, conv_state_f32, M, C, state_hist, hist_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_gdn_compute_gates(
    const float* alpha_in, const float* beta_in, const float* ssm_a, const float* dt_bias,
    float* g_out, float* beta_out, int M, int V_HEADS, cudaStream_t stream, float coarse_c)
{
    const int n = M * V_HEADS;
    gdn_compute_gates_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        alpha_in, beta_in, ssm_a, dt_bias, g_out, beta_out, M, V_HEADS, coarse_c);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_gdn_recurrence(
    float* qkv_f32, const float* g_f32, const float* beta_f32,
    float* state_f32, float* out_f32, int M, int K_HEADS, int V_HEADS, int D, cudaStream_t stream,
    float* state_hist, size_t hist_stride)
{
    if (D != 128) throw std::runtime_error("qwen4exp GDN currently expects head_dim=128");
    if (M >= 16 && state_hist == nullptr) {
        gdn_l2norm_qk_d128_kernel<<<dim3(M, K_HEADS), 128, 0, stream>>>(qkv_f32, M, K_HEADS, V_HEADS);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        dim3 grid(V_HEADS, 4);
        gdn_recurrence_d128_prenorm_kernel<<<grid, 128, 0, stream>>>(
            qkv_f32, g_f32, beta_f32, state_f32, out_f32, M, K_HEADS, V_HEADS);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    dim3 grid(V_HEADS, 4);
    gdn_recurrence_d128_kernel<<<grid, 256, 0, stream>>>(
        qkv_f32, g_f32, beta_f32, state_f32, out_f32, M, K_HEADS, V_HEADS, state_hist, hist_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_gdn_norm_and_gate(
    float* out_f32, const float* z_gate_f32, const float* ssm_norm_w,
    int M, int V_HEADS, int D, float eps, cudaStream_t stream)
{
    if (D != 128) throw std::runtime_error("qwen4exp GDN norm expects head_dim=128");
    dim3 grid(M, V_HEADS);
    gdn_norm_and_gate_d128_kernel<<<grid, 128, 0, stream>>>(out_f32, z_gate_f32, ssm_norm_w, M, V_HEADS, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_q_norm_rope(
    const float* qg_in, const float* q_norm_w, float* q_out, float* gate_out,
    int past_len, int M, int H_Q, int D, int rope_dim, float rope_theta, float eps, cudaStream_t stream)
{
    if (D != 256) throw std::runtime_error("qwen4exp QSA expects head_dim=256");
    dim3 grid(M, H_Q);
    qsa_q_norm_rope_d256_kernel<<<grid, 256, 0, stream>>>(
        qg_in, q_norm_w, q_out, gate_out, past_len, M, H_Q, rope_dim, rope_theta, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_kv_norm_rope_quant_store(
    const float* k_in, const float* v_in, const float* k_norm_w,
    int8_t* k_cache, int8_t* v_cache, __half* k_scales, __half* v_scales,
    int past_len, int M, int max_seq, int H_KV, int D, int rope_dim, float rope_theta, float eps,
    cudaStream_t stream, int kv_mode)
{
    if (D != 256) throw std::runtime_error("qwen4exp QSA KV expects head_dim=256");
    dim3 grid(M, H_KV);
    if (kv_mode == 2) {
        qsa_kv_norm_rope_quant_k4v4_d256_kernel<2><<<grid, 256, 0, stream>>>(
            k_in, v_in, k_norm_w, reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(v_cache),
            k_scales, v_scales, past_len, M, max_seq, H_KV, rope_dim, rope_theta, eps);
    } else if (kv_mode == 1) {
        qsa_kv_norm_rope_quant_k4v4_d256_kernel<4><<<grid, 256, 0, stream>>>(
            k_in, v_in, k_norm_w, reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(v_cache),
            k_scales, v_scales, past_len, M, max_seq, H_KV, rope_dim, rope_theta, eps);
    } else {
        qsa_kv_norm_rope_quant_d256_kernel<<<grid, 256, 0, stream>>>(
            k_in, v_in, k_norm_w, k_cache, v_cache, k_scales, v_scales,
            past_len, M, max_seq, H_KV, rope_dim, rope_theta, eps);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_idx_q_norm_rope(
    const float* idx_q_in, const float* idx_q_norm, float* idx_q_out,
    int past_len, int M, int IDX_Q_HEADS, int IDX_D, int rope_dim, float rope_theta, float eps, cudaStream_t stream)
{
    if (IDX_D != 128) throw std::runtime_error("qwen4exp QSA indexer expects head_dim=128");
    dim3 grid(M, IDX_Q_HEADS);
    qsa_idx_q_norm_rope_d128_kernel<<<grid, 128, 0, stream>>>(
        idx_q_in, idx_q_norm, idx_q_out, past_len, M, IDX_Q_HEADS, rope_dim, rope_theta, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_idx_update_pool(
    const float* idx_k_in, const float* idx_k_norm, __half* idx_raw_tail, __half* idx_pool,
    int past_len, int M, int max_blocks, int IDX_D, int rope_dim, float rope_theta, float eps, cudaStream_t stream,
    __half* raw_hist, size_t hist_stride)
{
    if (IDX_D != 128) throw std::runtime_error("qwen4exp QSA indexer expects head_dim=128");
    qsa_idx_update_pool_d128_kernel<<<1, 128, 0, stream>>>(
        idx_k_in, idx_k_norm, idx_raw_tail, idx_pool, past_len, M, max_blocks, rope_dim, rope_theta, eps,
        raw_hist, hist_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static inline Qwen4ExpQsaSpinorOptions qwen4exp_qsa_spinor_env() {
    static const Qwen4ExpQsaSpinorOptions cfg = []() {
        Qwen4ExpQsaSpinorOptions c{};
        if (const char* e = std::getenv("NEFON_QSA_ADAPTIVE_K"); e && e[0]) c.enable_adaptive_k = (std::atoi(e) != 0);
        if (const char* e = std::getenv("NEFON_QSA_MIN_K"); e && e[0]) c.min_k = std::max(16, std::min(512, std::atoi(e)));
        if (const char* e = std::getenv("NEFON_QSA_WAVEFRONT"); e && e[0]) c.enable_wavefront = (std::atoi(e) != 0);
        if (const char* e = std::getenv("NEFON_QSA_WAVEFRONT_TAU"); e && e[0]) c.wavefront_tau = std::max(-1.0f, std::min(1.0f, std::strtof(e, nullptr)));
        return c;
    }();
    return cfg;
}

void launch_qsa_idx_select_topk_spinor(
    const float* block_scores, const __half* idx_pool,
    int32_t* topk_blocks, int32_t* topk_counts,
    int past_len, int M, int score_stride, int topk_cap, cudaStream_t stream,
    const Qwen4ExpQsaSpinorOptions* opts)
{
    const Qwen4ExpQsaSpinorOptions o = opts ? *opts : qwen4exp_qsa_spinor_env();
    qsa_idx_select_topk_kernel<<<M, 256, 0, stream>>>(
        block_scores, idx_pool, topk_blocks, topk_counts,
        past_len, M, score_stride, topk_cap,
        o.enable_adaptive_k ? 1 : 0, o.min_k,
        o.enable_wavefront ? 1 : 0, o.wavefront_tau);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_idx_score_and_select(
    const float* idx_q, const __half* idx_pool, float* block_scores,
    int32_t* topk_blocks, int32_t* topk_counts,
    int past_len, int M, int score_stride, int topk_cap, cudaStream_t stream,
    const Qwen4ExpQsaSpinorOptions* opts)
{
    const int nb_max = (past_len + M) >> 2;
    const int bx = std::max(1, std::min(64, (nb_max + 7) / 8));
    dim3 grid(bx, M);
    qsa_idx_score_blocks_kernel<<<grid, 256, 0, stream>>>(
        idx_q, idx_pool, block_scores, past_len, M, score_stride, topk_cap);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    const Qwen4ExpQsaSpinorOptions o = opts ? *opts : qwen4exp_qsa_spinor_env();
    qsa_idx_select_topk_kernel<<<M, 256, 0, stream>>>(
        block_scores, idx_pool, topk_blocks, topk_counts,
        past_len, M, score_stride, topk_cap,
        o.enable_adaptive_k ? 1 : 0, o.min_k,
        o.enable_wavefront ? 1 : 0, o.wavefront_tau);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_attention_int8(
    const float* q_in, const float* q_gate,
    const int8_t* k_cache, const int8_t* v_cache,
    const __half* k_scales, const __half* v_scales,
    const int32_t* topk_blocks, const int32_t* topk_counts,
    float* out_f32, int past_len, int M, int H_Q, int H_KV, int D, int topk_cap, int compress,
    cudaStream_t stream, const float* kv_logit_bias, int kv_mode)
{
    if (D != 256) throw std::runtime_error("qwen4exp QSA attention expects head_dim=256");
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && H_Q == 24 && H_KV == 2) {
        dim3 grid(M, H_KV);
        if (kv_mode == 2) {
            qsa_attention_k4v4_gqa12_wmma_d256_gfx11_kernel<2><<<grid, 256, 0, stream>>>(
                q_in, q_gate, reinterpret_cast<const uint8_t*>(k_cache), reinterpret_cast<const uint8_t*>(v_cache),
                k_scales, v_scales, topk_blocks, topk_counts, out_f32,
                past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
        } else if (kv_mode == 1) {
            qsa_attention_k4v4_gqa12_wmma_d256_gfx11_kernel<4><<<grid, 256, 0, stream>>>(
                q_in, q_gate, reinterpret_cast<const uint8_t*>(k_cache), reinterpret_cast<const uint8_t*>(v_cache),
                k_scales, v_scales, topk_blocks, topk_counts, out_f32,
                past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
        } else {
            qsa_attention_int8_gqa12_wmma_d256_gfx11_kernel<<<grid, 256, 0, stream>>>(
                q_in, q_gate, k_cache, v_cache, k_scales, v_scales,
                topk_blocks, topk_counts, out_f32, past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
#endif
    dim3 grid(M, H_Q);
    if (kv_mode == 2) {
        qsa_attention_k4v4_d256_kernel<2><<<grid, 256, 0, stream>>>(
            q_in, q_gate, reinterpret_cast<const uint8_t*>(k_cache), reinterpret_cast<const uint8_t*>(v_cache),
            k_scales, v_scales, topk_blocks, topk_counts, out_f32,
            past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
    } else if (kv_mode == 1) {
        qsa_attention_k4v4_d256_kernel<4><<<grid, 256, 0, stream>>>(
            q_in, q_gate, reinterpret_cast<const uint8_t*>(k_cache), reinterpret_cast<const uint8_t*>(v_cache),
            k_scales, v_scales, topk_blocks, topk_counts, out_f32,
            past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
    } else {
        qsa_attention_int8_d256_kernel<<<grid, 256, 0, stream>>>(
            q_in, q_gate, k_cache, v_cache, k_scales, v_scales,
            topk_blocks, topk_counts, out_f32, past_len, M, H_Q, H_KV, topk_cap, compress, kv_logit_bias);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_router_and_shexp_gate_bf16_m1(
    const void* w_router_bf16, const void* w_shexp_gate_bf16, const float* x_f32,
    float* router_logits_out, float* shexp_logit_out, int num_experts, int H, cudaStream_t stream)
{
    router_and_shexp_gate_bf16_m1_kernel<<<num_experts + 1, 128, 0, stream>>>(
        static_cast<const uint16_t*>(w_router_bf16),
        static_cast<const uint16_t*>(w_shexp_gate_bf16),
        x_f32, router_logits_out, shexp_logit_out, num_experts, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_router_and_shexp_gate_q8_m1(
    const void* w_router_q8, const void* w_shexp_gate_bf16, const float* x_f32,
    float* router_logits_out, float* shexp_logit_out, int num_experts, int H, cudaStream_t stream)
{
    router_and_shexp_gate_q8_m1_kernel<<<num_experts + 1, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_router_q8),
        static_cast<const uint16_t*>(w_shexp_gate_bf16),
        x_f32, router_logits_out, shexp_logit_out, num_experts, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_router_softmax_topk(
    const float* router_logits, int32_t* topk_ids, float* topk_weights,
    int M, int num_experts, int top_k, cudaStream_t stream)
{
    moe_router_softmax_topk_kernel<<<M, 256, 0, stream>>>(
        router_logits, topk_ids, topk_weights, M, num_experts, top_k);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_silu_mul_f32(const float* gate, const float* up, float* out, size_t n, cudaStream_t stream) {
    silu_mul_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_shexp_gated_add(
    const float* shexp_out, const float* shexp_logit, float* y_out,
    int M, int H, bool add_to_y, cudaStream_t stream)
{
    const size_t n = size_t(M) * size_t(H);
    shexp_gated_add_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        shexp_out, shexp_logit, y_out, M, H, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_argmax_f32(const float* logits, int32_t* out_idx, int vocab_size, cudaStream_t stream) {
    argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, out_idx, vocab_size);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_argmax_batch_f32(const float* logits, int32_t* out_idx, int M, int vocab_size, cudaStream_t stream) {
    argmax_batch_f32_kernel<<<M, 256, 0, stream>>>(logits, out_idx, M, vocab_size);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_bf16_m1(
    const void* w_down_bf16, const void* w_inject_bf16, const float* normed_f32,
    float* down_t_out, float* post_out, int R, int F, int hc_mult, cudaStream_t stream)
{
    const int total_rows = R + ((w_inject_bf16 && post_out) ? hc_mult : 0);
    hc_down_inject_bf16_m1_kernel<<<total_rows, 128, 0, stream>>>(
        static_cast<const uint16_t*>(w_down_bf16),
        static_cast<const uint16_t*>(w_inject_bf16),
        normed_f32, down_t_out, post_out, R, F, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_gdn_alpha_beta_gates_bf16_m1(
    const void* w_alpha_bf16, const void* w_beta_bf16, const float* x_f32,
    const float* ssm_a, const float* dt_bias, float* g_out, float* beta_out,
    int V_HEADS, int H, cudaStream_t stream)
{
    gdn_alpha_beta_gates_bf16_m1_kernel<<<V_HEADS, 128, 0, stream>>>(
        static_cast<const uint16_t*>(w_alpha_bf16),
        static_cast<const uint16_t*>(w_beta_bf16),
        x_f32, ssm_a, dt_bias, g_out, beta_out, V_HEADS, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix_bf16_m1(
    const void* w_up_bf16, const float* down_t_f32, const float* normed_f32,
    float* mixed_out, int H, int R, int hc_mult, cudaStream_t stream)
{
    const int blocks = (H + 15) / 16;
    hc_up_mix_bf16_m1_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const uint16_t*>(w_up_bf16),
        down_t_f32, normed_f32, mixed_out, H, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_q8_m1(
    const void* w_down_q8, const void* w_inject_q8, const float* normed_f32,
    float* down_t_out, float* post_out, int R, int F, int hc_mult, cudaStream_t stream)
{
    const int total_rows = R + ((w_inject_q8 && post_out) ? hc_mult : 0);
    hc_down_inject_q8_m1_kernel<<<total_rows, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_down_q8),
        static_cast<const uint8_t*>(w_inject_q8),
        normed_f32, down_t_out, post_out, R, F, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix_q8_m1(
    const void* w_up_q8, const float* down_t_f32, const float* normed_f32,
    float* mixed_out, int H, int R, int hc_mult, cudaStream_t stream)
{
    const int blocks = (H + 15) / 16;
    hc_up_mix_q8_m1_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_up_q8),
        down_t_f32, normed_f32, mixed_out, H, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_q8_small_m(
    const void* w_down_q8, const void* w_inject_q8, const float* normed_f32,
    float* down_t_out, float* post_out, int M, int R, int F, int hc_mult, cudaStream_t stream)
{
    const int total_rows = R + ((w_inject_q8 && post_out) ? hc_mult : 0);
    hc_down_inject_q8_small_m_kernel<<<total_rows, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_down_q8),
        static_cast<const uint8_t*>(w_inject_q8),
        normed_f32, down_t_out, post_out, M, R, F, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix_q8_small_m(
    const void* w_up_q8, const float* down_t_f32, const float* normed_f32,
    float* mixed_out, int M, int H, int R, int hc_mult, cudaStream_t stream)
{
    const int blocks = (H + 15) / 16;
    hc_up_mix_q8_small_m_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_up_q8),
        down_t_f32, normed_f32, mixed_out, M, H, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_q4_m1(
    const void* w_down_q4, const void* w_inject_q4, const float* normed_f32,
    float* down_t_out, float* post_out, int R, int F, int hc_mult, cudaStream_t stream)
{
    const int total_rows = R + ((w_inject_q4 && post_out) ? hc_mult : 0);
    hc_down_inject_q4_m1_kernel<<<total_rows, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_down_q4),
        static_cast<const uint8_t*>(w_inject_q4),
        normed_f32, down_t_out, post_out, R, F, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix_q4_m1(
    const void* w_up_q4, const float* down_t_f32, const float* normed_f32,
    float* mixed_out, int H, int R, int hc_mult, cudaStream_t stream)
{
    const int blocks = (H + 15) / 16;
    hc_up_mix_q4_m1_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_up_q4),
        down_t_f32, normed_f32, mixed_out, H, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_down_inject_q4_small_m(
    const void* w_down_q4, const void* w_inject_q4, const float* normed_f32,
    float* down_t_out, float* post_out, int M, int R, int F, int hc_mult, cudaStream_t stream)
{
    const int total_rows = R + ((w_inject_q4 && post_out) ? hc_mult : 0);
    hc_down_inject_q4_small_m_kernel<<<total_rows, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_down_q4),
        static_cast<const uint8_t*>(w_inject_q4),
        normed_f32, down_t_out, post_out, M, R, F, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_hc_up_mix_q4_small_m(
    const void* w_up_q4, const float* down_t_f32, const float* normed_f32,
    float* mixed_out, int M, int H, int R, int hc_mult, cudaStream_t stream)
{
    const int blocks = (H + 15) / 16;
    hc_up_mix_q4_small_m_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_up_q4),
        down_t_f32, normed_f32, mixed_out, M, H, R, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

namespace {

__global__ __launch_bounds__(256)
void hc_apply_only_kernel(
    float* __restrict__ streams,
    const float* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    int M, int H, int mult)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const size_t F = size_t(mult) * size_t(H);
    float* st = streams + size_t(m) * F;
    const float* yp = y_prev + size_t(m) * size_t(H);
    const float* pp = post_prev + size_t(m) * size_t(mult);
    float p_reg[8];
    for (int h = 0; h < mult; ++h) p_reg[h] = pp[h];
    for (int d = tid; d < H; d += 256) {
        const float yv = yp[d];
        for (int h = 0; h < mult; ++h) {
            st[size_t(h) * size_t(H) + size_t(d)] = fmaf(p_reg[h], yv, st[size_t(h) * size_t(H) + size_t(d)]);
        }
    }
}

// Per-stream RMS-preserving Post-L2 PHOTON pooling:
// Pools `C` consecutive fine tokens (C <= 8) per HC stream into 1 coarse token in BF16,
// rescaling the mean vector to match the average RMS norm of its constituent fine tokens!
__global__ __launch_bounds__(256)
void photon_rms_pool_streams_f32_to_bf16_kernel(
    const float* __restrict__ in_streams,
    __nv_bfloat16* __restrict__ out_coarse,
    int M_c, int C, int H, int mult, float eps)
{
    const int mc = blockIdx.x;
    const int s  = blockIdx.y;
    if (mc >= M_c || s >= mult) return;
    const int tid = threadIdx.x;
    const size_t F = size_t(mult) * size_t(H);
    const float inv_c = 1.0f / float(C);

    float sq_fine[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sq_mean = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float avg = 0.0f;
        for (int j = 0; j < C; ++j) {
            const float v = in_streams[(size_t(mc * C + j) * F) + size_t(s) * size_t(H) + size_t(d)];
            sq_fine[j] = fmaf(v, v, sq_fine[j]);
            avg += v;
        }
        avg *= inv_c;
        sq_mean = fmaf(avg, avg, sq_mean);
    }

    __shared__ float s_red[9][8]; // 8 fine sq + 1 mean sq across 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j = 0; j < C; ++j) {
        float v = sq_fine[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_red[j][warp] = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_mean += __shfl_down_sync(0xFFFFFFFFu, sq_mean, off);
    if (lane == 0) s_red[8][warp] = sq_mean;
    __syncthreads();

    __shared__ float s_scale;
    if (tid == 0) {
        float mean_rms = 0.0f;
        const float inv_h = 1.0f / float(H);
        for (int j = 0; j < C; ++j) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[j][w];
            mean_rms += sqrtf(tot * inv_h + eps);
        }
        mean_rms *= inv_c;
        float tot_m = 0.0f;
        for (int w = 0; w < 8; ++w) tot_m += s_red[8][w];
        const float cur_rms = sqrtf(tot_m * inv_h + eps);
        s_scale = mean_rms / fmaxf(cur_rms, 1e-6f);
    }
    __syncthreads();

    const float sc = s_scale * inv_c;
    __nv_bfloat16* dst = out_coarse + size_t(mc) * F + size_t(s) * size_t(H);
    for (int d = tid; d < H; d += 256) {
        float sum = 0.0f;
        for (int j = 0; j < C; ++j) {
            sum += in_streams[(size_t(mc * C + j) * F) + size_t(s) * size_t(H) + size_t(d)];
        }
        dst[d] = __float2bfloat16(sum * sc);
    }
}

__global__ __launch_bounds__(256)
void photon_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ __launch_bounds__(256)
void photon_fill_f32_kernel(float* __restrict__ dst, float val, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

} // namespace

void launch_hc_apply_only(
    float* streams_f32, const float* y_prev_f32, const float* post_prev_f32,
    int M, int H, int hc_mult, cudaStream_t stream)
{
    if (M <= 0) return;
    hc_apply_only_kernel<<<M, 256, 0, stream>>>(streams_f32, y_prev_f32, post_prev_f32, M, H, hc_mult);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_rms_pool_streams_f32_to_bf16(
    const float* streams_in, __nv_bfloat16* coarse_out,
    int M_c, int C, int H, int hc_mult, float eps, cudaStream_t stream)
{
    if (M_c <= 0) return;
    dim3 grid(M_c, hc_mult);
    photon_rms_pool_streams_f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        streams_in, coarse_out, M_c, C, H, hc_mult, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_bf16_to_f32(const __nv_bfloat16* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    photon_bf16_to_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_fill_f32(float* dst, float val, int n, cudaStream_t stream) {
    if (n <= 0) return;
    photon_fill_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, val, n);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace qwen4exp
} // namespace hf
