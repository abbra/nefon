#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace hf {
namespace fused_norm {

namespace detail {

__device__ __forceinline__ float warp_reduce_sum32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* s_red) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    val = warp_reduce_sum32(val);
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_sum32(v);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ void fwht128_warp(float (&v)[4], int lane) {
    // Randomized Walsh-Hadamard Transform (RHT-128 = H_128 * D):
    // Deterministic low-crest-factor 128-bit Rademacher sign flip before natural-order 7-stage FWHT.
    // Prevents DC spikes on non-zero-mean activations (e.g. SiLU/RMSNorm) while remaining strictly
    // orthogonal (D^T H^T H D = I) and matching ggml_q4k_to_q2_u16_kernel(..., wht128=true) bit-for-bit.
    constexpr uint32_t kRhtMask[4] = {0xBDC4E756u, 0x0DC2A961u, 0xF2AC7A92u, 0xA914A3BFu};
    const uint32_t m4 = (kRhtMask[lane >> 3] >> ((lane & 7) << 2)) & 0xFu;
    if (m4 & 1u) v[0] = -v[0];
    if (m4 & 2u) v[1] = -v[1];
    if (m4 & 4u) v[2] = -v[2];
    if (m4 & 8u) v[3] = -v[3];
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
      v[0] = a0 + b0; v[2] = a0 - b0; v[1] = a1 + b1; v[3] = a1 - b1; }
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

__global__ void rmsnorm_res_add_norm_i8_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int H, float eps, bool per128 = false, bool wht128 = false)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);
    int8_t* yr = out_i8 + size_t(m) * size_t(H);
    const int ng = H >> 5;
    float* sr = out_scale + size_t(m) * size_t(ng);
    float* sumr = out_sum + size_t(m) * size_t(ng);

    float sq_x = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq_x = fmaf(v, v, sq_x);
    }
    __shared__ float s_red[256];
    const float tot_x = block_reduce_sum_256(sq_x, s_red);
    const float inv_x = rsqrtf(tot_x / float(H) + eps);

    float sq_r = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float r_new = rr[d] + xr[d] * inv_x * w_post[d];
        rr[d] = r_new;
        sq_r = fmaf(r_new, r_new, sq_r);
    }
    __syncthreads();
    const float tot_r = block_reduce_sum_256(sq_r, s_red);
    const float inv_r = rsqrtf(tot_r / float(H) + eps);

    if ((per128 || wht128) && (H & 127) == 0) {
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int d0 = g128 * 128 + lane * 4;
            const float4 r4 = *reinterpret_cast<const float4*>(rr + d0);
            const float4 w4 = *reinterpret_cast<const float4*>(w_next + d0);
            float vr[4] = {
                r4.x * inv_r * w4.x,
                r4.y * inv_r * w4.y,
                r4.z * inv_r * w4.z,
                r4.w * inv_r * w4.w
            };
            if (wht128) fwht128_warp(vr, lane);
            float mx = fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3])));
            mx = warp_reduce_max32(mx);
            mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            const int q0 = max(-127, min(127, __float2int_rn(vr[0] * inv_xs)));
            const int q1 = max(-127, min(127, __float2int_rn(vr[1] * inv_xs)));
            const int q2 = max(-127, min(127, __float2int_rn(vr[2] * inv_xs)));
            const int q3 = max(-127, min(127, __float2int_rn(vr[3] * inv_xs)));
            const uint32_t packed = uint32_t(uint8_t(int8_t(q0))) |
                                    (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                    (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                    (uint32_t(uint8_t(int8_t(q3))) << 24);
            reinterpret_cast<uint32_t*>(yr + g128 * 128)[lane] = packed;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if ((lane & 7) == 0) {
                const int sg = g128 * 4 + (lane >> 3);
                sr[sg] = xs;
                sumr[sg] = float(qsum) * xs;
            }
        }
        return;
    }

    for (int g = warp; g < ng; g += 8) {
        const int d = g * 32 + lane;
        const float val = rr[d] * inv_r * w_next[d];
        float mx = warp_reduce_max32(fabsf(val));
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        yr[d] = static_cast<int8_t>(qi);
        const float qsum = warp_reduce_sum32(float(qi));
        if (lane == 0) {
            sr[g] = xs;
            sumr[g] = qsum * xs;
        }
    }
}

template <typename OutT>
__global__ void rmsnorm_res_add_norm_t_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    OutT* __restrict__ out_norm,
    int M, int H, float eps, bool wht128 = false)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);
    OutT* yr = out_norm + size_t(m) * size_t(H);

    float sq_x = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq_x = fmaf(v, v, sq_x);
    }
    __shared__ float s_red[256];
    const float tot_x = block_reduce_sum_256(sq_x, s_red);
    const float inv_x = rsqrtf(tot_x / float(H) + eps);

    float sq_r = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float r_new = rr[d] + xr[d] * inv_x * w_post[d];
        rr[d] = r_new;
        sq_r = fmaf(r_new, r_new, sq_r);
    }
    __syncthreads();
    const float tot_r = block_reduce_sum_256(sq_r, s_red);
    const float inv_r = rsqrtf(tot_r / float(H) + eps);
    if (wht128 && (H & 127) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int d0 = g128 * 128 + lane * 4;
            const float4 r4 = *reinterpret_cast<const float4*>(rr + d0);
            const float4 w4 = *reinterpret_cast<const float4*>(w_next + d0);
            float vr[4] = {
                r4.x * inv_r * w4.x,
                r4.y * inv_r * w4.y,
                r4.z * inv_r * w4.z,
                r4.w * inv_r * w4.w
            };
            fwht128_warp(vr, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (std::is_same_v<OutT, __half>) yr[d0 + i] = __float2half(vr[i]);
                else yr[d0 + i] = __float2bfloat16(vr[i]);
            }
        }
        return;
    }
    for (int d = tid; d < H; d += 256) {
        const float val = rr[d] * inv_r * w_next[d];
        if constexpr (std::is_same_v<OutT, __half>) {
            yr[d] = __float2half(val);
        } else {
            yr[d] = __float2bfloat16(val);
        }
    }
}

} // namespace detail

inline void launch_rmsnorm_res_add_norm_i8(
    float* residual, const float* x, const float* w_post, const float* w_next,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, float eps, cudaStream_t stream, bool per128 = false, bool wht128 = false)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_i8_kernel<<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_i8, out_scale, out_sum, M, H, eps, per128, wht128);
}

inline void launch_rmsnorm_res_add_norm_bf16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __nv_bfloat16* out_bf16, int M, int H, float eps, cudaStream_t stream, bool wht128 = false)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_t_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_bf16, M, H, eps, wht128);
}

inline void launch_rmsnorm_res_add_norm_f16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __half* out_f16, int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_t_kernel<__half><<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_f16, M, H, eps);
}

} // namespace fused_norm
} // namespace hf
