#include "muse_glimmer_kernels.cuh"
#include "fused_norm.cuh"
#include "kvarn_kv.cuh"
#include "rdna_barrier.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>

namespace hf {
namespace muse_glimmer {

namespace {

__device__ __forceinline__ float warp_reduce_sum32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ int mg_kv_slot_index(
    int t, int cache_capacity, const int32_t* __restrict__ page_table)
{
    if (page_table != nullptr) {
        return page_table[t >> MG_KV_PAGE_SHIFT] * MG_KV_PAGE_SIZE + (t & MG_KV_PAGE_MASK);
    }
    return (t >= cache_capacity) ? (t % cache_capacity) : t;
}

__device__ __forceinline__ float warp_reduce_max32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

__device__ __forceinline__ int32_t pack_f4_i8(const float4& f, float inv_scale) {
    const int i0 = max(-127, min(127, __float2int_rn(f.x * inv_scale)));
    const int i1 = max(-127, min(127, __float2int_rn(f.y * inv_scale)));
    const int i2 = max(-127, min(127, __float2int_rn(f.z * inv_scale)));
    const int i3 = max(-127, min(127, __float2int_rn(f.w * inv_scale)));
    return (i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24);
}

__device__ __forceinline__ float4 unpack_i8x4(int32_t pk) {
    const int8_t b0 = static_cast<int8_t>(pk & 0xFF);
    const int8_t b1 = static_cast<int8_t>((pk >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((pk >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((pk >> 24) & 0xFF);
    return make_float4(float(b0), float(b1), float(b2), float(b3));
}

// Fast 256-thread block sum reduction using warp shuffles + 1 barrier (on wave32/warp32).
__device__ __forceinline__ float block_reduce_sum_256(float val, float* s_red) {
    const int tid = threadIdx.x;
    if (warpSize == 32) {
        val = warp_reduce_sum32(val);
        if ((tid & 31) == 0) s_red[tid >> 5] = val;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                    s_red[4] + s_red[5] + s_red[6] + s_red[7];
        return tot;
    } else {
        s_red[tid] = val;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        return s_red[0];
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* yr = out + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    const float tot = block_reduce_sum_256(sq, s_red);
    const float inv = rsqrtf(tot / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        yr[d] = xr[d] * inv * (w != nullptr ? w[d] : 1.0f);
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    __nv_bfloat16* yr = out_bf16 + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    const float tot = block_reduce_sum_256(sq, s_red);
    const float inv = rsqrtf(tot / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        yr[d] = __float2bfloat16(xr[d] * inv * w[d]);
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __half* __restrict__ out_f16,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    __half* yr = out_f16 + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    const float tot = block_reduce_sum_256(sq, s_red);
    const float inv = rsqrtf(tot / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        yr[d] = __float2half(xr[d] * inv * w[d]);
    }
}

__device__ __forceinline__ void mg_store_attn_res4(
    float4 res, float* out, __nv_bfloat16* out_bf16, __half* out_f16, size_t off, int lane,
    int8_t* out_i8 = nullptr, float* out_scale = nullptr, float* out_sum = nullptr,
    bool per128 = false)
{
    if (out_i8 != nullptr && out_scale != nullptr) {
        // 32-lane warp holds D=128 (4 contiguous floats per lane):
        // lanes 0..7, 8..15, 16..23, 24..31 form 4 exact 32-element int8 quant groups.
        float mx = fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w)));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        if (per128) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
        }
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        const int q0 = max(-127, min(127, __float2int_rn(res.x * inv_xs)));
        const int q1 = max(-127, min(127, __float2int_rn(res.y * inv_xs)));
        const int q2 = max(-127, min(127, __float2int_rn(res.z * inv_xs)));
        const int q3 = max(-127, min(127, __float2int_rn(res.w * inv_xs)));
        const uint32_t packed = uint32_t(uint8_t(int8_t(q0))) |
                                (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                (uint32_t(uint8_t(int8_t(q3))) << 24);
        reinterpret_cast<uint32_t*>(out_i8 + off)[lane] = packed;
        int qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        if ((lane & 7) == 0) {
            const size_t sg = (off >> 5) + size_t(lane >> 3);
            out_scale[sg] = xs;
            if (out_sum != nullptr) out_sum[sg] = float(qsum) * xs;
        }
        return;
    }
    if (out_f16 != nullptr) {
        const __half2 h0 = __floats2half2_rn(res.x, res.y);
        const __half2 h1 = __floats2half2_rn(res.z, res.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(out_f16 + off)[lane] = u;
    } else if (out_bf16 != nullptr) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(res.x), __float2bfloat16(res.y));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(res.z), __float2bfloat16(res.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(out_bf16 + off)[lane] = u;
    } else {
        reinterpret_cast<float4*>(out + off)[lane] = res;
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_i8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int H, float eps, float out_scale_mult, bool per128 = false)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + size_t(m) * size_t(H);
    int8_t* yr = out_i8 + size_t(m) * size_t(H);
    const int ng = H >> 5;
    float* sr = out_scale + size_t(m) * size_t(ng);
    float* sumr = out_sum + size_t(m) * size_t(ng);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    const float tot = block_reduce_sum_256(sq, s_red);
    const float inv = rsqrtf(tot / float(H) + eps) * out_scale_mult;

    if (per128 && (H & 127) == 0) {
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int d0 = g128 * 128 + lane * 4;
            const float4 x4 = *reinterpret_cast<const float4*>(xr + d0);
            float v0, v1, v2, v3;
            if (w != nullptr) {
                const float4 w4 = *reinterpret_cast<const float4*>(w + d0);
                v0 = x4.x * inv * w4.x; v1 = x4.y * inv * w4.y;
                v2 = x4.z * inv * w4.z; v3 = x4.w * inv * w4.w;
            } else {
                v0 = x4.x * inv; v1 = x4.y * inv; v2 = x4.z * inv; v3 = x4.w * inv;
            }
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            mx = warp_reduce_max32(mx);
            mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_xs)));
            const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_xs)));
            const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_xs)));
            const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_xs)));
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
        const float val = xr[d] * inv * (w != nullptr ? w[d] : 1.0f);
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

__global__ __launch_bounds__(256)
void mg_f32_to_i8_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int H)
{
    const int m = blockIdx.y;
    const int g = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int ng = H >> 5;
    if (m >= M || g >= ng) return;
    const int lane = int(threadIdx.x) & 31;
    const int d = g * 32 + lane;
    const float val = x[size_t(m) * size_t(H) + size_t(d)];
    float mx = warp_reduce_max32(fabsf(val));
    mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
    const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    const int qi = max(-127, min(127, __float2int_rn(val / xs)));
    out_i8[size_t(m) * size_t(H) + size_t(d)] = static_cast<int8_t>(qi);
    const float qsum = warp_reduce_sum32(float(qi));
    if (lane == 0) {
        const size_t sg = size_t(m) * size_t(ng) + size_t(g);
        out_scale[sg] = xs;
        out_sum[sg] = qsum * xs;
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_res_add_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    const float tot = block_reduce_sum_256(sq, s_red);
    const float inv = rsqrtf(tot / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        rr[d] += xr[d] * inv * w[d];
    }
}

__global__ __launch_bounds__(256)
void mg_rmsnorm_res_add_norm_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ out_norm,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);
    float* yr = out_norm + size_t(m) * size_t(H);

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
    for (int d = tid; d < H; d += 256) {
        yr[d] = rr[d] * inv_r * w_next[d];
    }
}

__global__ void mg_silu_mul_f16_in_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        out[i] = __float2half((g / (1.0f + expf(-g))) * u);
    }
}

__device__ __forceinline__ float apply_rope_elem(
    const float* s_buf, int d, float pos, int rope_dim, float rope_theta, bool neox)
{
    if (d >= rope_dim) return s_buf[d];
    if (neox) {
        const int half = rope_dim >> 1;
        const int pair = (d < half) ? d : (d - half);
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(pos * inv_freq, &sn, &cs);
        return (d < half) ? (s_buf[pair] * cs - s_buf[pair + half] * sn)
                          : (s_buf[pair + half] * cs + s_buf[pair] * sn);
    } else {
        const int pair = d >> 1;
        const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
        float sn, cs;
        sincosf(pos * inv_freq, &sn, &cs);
        const float x0 = s_buf[pair * 2];
        const float x1 = s_buf[pair * 2 + 1];
        return ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
}

// Fast 1-warp-per-head D=128 Q-norm + RoPE (4 warps/CTA, zero barriers, zero shared mem).
__global__ __launch_bounds__(128)
void mg_q_norm_rope_d128_kernel(
    float* __restrict__ q,
    const float* __restrict__ q_norm,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_heads, float rope_theta, float eps,
    bool apply_rope, bool neox,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = M * n_heads;
    if (warp_global >= total_heads) return;

    const int m = warp_global / n_heads;
    const int q_pos_int = d_batch_pos ? d_batch_pos[m] : ((d_past_len ? *d_past_len : past_len_arg) + (d_tree_depth ? d_tree_depth[m] : m));

    float4* q4 = reinterpret_cast<float4*>(q + size_t(warp_global) * 128);
    float4 v = q4[lane];

    if (q_norm != nullptr) {
        const float4 w = reinterpret_cast<const float4*>(q_norm)[lane];
        float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        sq = warp_reduce_sum32(sq);
        const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / 128.0f + eps);
        v.x *= inv * w.x;
        v.y *= inv * w.y;
        v.z *= inv * w.z;
        v.w *= inv * w.w;
    }

    if (apply_rope) {
        const float pos = float(q_pos_int);
        if (!neox) {
            // Interleaved pairs: (0,1) and (2,3) in each lane's float4
            const float f0 = powf(rope_theta, -2.0f * float(lane * 2 + 0) / 128.0f);
            const float f1 = powf(rope_theta, -2.0f * float(lane * 2 + 1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(pos * f0, &s0, &c0);
            sincosf(pos * f1, &s1, &c1);
            const float vx = v.x, vy = v.y, vz = v.z, vw = v.w;
            v.x = vx * c0 - vy * s0;
            v.y = vy * c0 + vx * s0;
            v.z = vz * c1 - vw * s1;
            v.w = vw * c1 + vz * s1;
        } else {
            // NeoX split-half: lane 0..15 pairs with lane 16..31
            const int half_lane = lane & 15;
            const bool second = (lane >= 16);
            const float4 peer = {
                __shfl_xor_sync(0xFFFFFFFFu, v.x, 16),
                __shfl_xor_sync(0xFFFFFFFFu, v.y, 16),
                __shfl_xor_sync(0xFFFFFFFFu, v.z, 16),
                __shfl_xor_sync(0xFFFFFFFFu, v.w, 16)
            };
            auto rot = [&](float a, float b, int idx) -> float {
                const float freq = powf(rope_theta, -2.0f * float(idx) / 128.0f);
                float sn, cs;
                sincosf(pos * freq, &sn, &cs);
                return second ? (a * cs + b * sn) : (a * cs - b * sn);
            };
            v.x = rot(v.x, peer.x, half_lane * 4 + 0);
            v.y = rot(v.y, peer.y, half_lane * 4 + 1);
            v.z = rot(v.z, peer.z, half_lane * 4 + 2);
            v.w = rot(v.w, peer.w, half_lane * 4 + 3);
        }
    }

    q4[lane] = v;
}

// Fast 1-warp-per-head D=128 KV-norm + RoPE + FP16 store (4 warps/CTA, zero barriers).
__global__ __launch_bounds__(128)
void mg_kv_norm_rope_store_d128_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_batch_slots = nullptr,
    size_t slot_kv_stride = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    int page_table_stride = 0,
    const int32_t* __restrict__ d_tree_depth = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = M * n_kv_heads;
    if (warp_global >= total_heads) return;

    const int m = warp_global / n_kv_heads;
    const int h = warp_global - m * n_kv_heads;
    const int base_pos_int = d_past_len ? *d_past_len : past_len_arg;
    const int k_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + (d_tree_depth ? d_tree_depth[m] : m));
    const int slot_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + m);
    const int32_t* pt = d_page_table;
    if (d_batch_slots != nullptr) {
        const size_t b_slot = size_t(d_batch_slots[m]);
        if (d_page_table != nullptr) {
            pt = d_page_table + b_slot * size_t(page_table_stride);
        } else {
            const size_t s_off = b_slot * slot_kv_stride;
            k_cache += s_off;
            v_cache += s_off;
        }
    }

    float4 kv = reinterpret_cast<const float4*>(k + size_t(warp_global) * 128)[lane];
    const float4 vv = reinterpret_cast<const float4*>(v + size_t(warp_global) * 128)[lane];

    if (k_norm != nullptr) {
        const float4 w = reinterpret_cast<const float4*>(k_norm)[lane];
        float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        sq = warp_reduce_sum32(sq);
        const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / 128.0f + eps);
        kv.x *= inv * w.x;
        kv.y *= inv * w.y;
        kv.z *= inv * w.z;
        kv.w *= inv * w.w;
    }

    if (apply_rope) {
        const float pos = float(k_pos_int);
        if (!neox) {
            const float f0 = powf(rope_theta, -2.0f * float(lane * 2 + 0) / 128.0f);
            const float f1 = powf(rope_theta, -2.0f * float(lane * 2 + 1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(pos * f0, &s0, &c0);
            sincosf(pos * f1, &s1, &c1);
            const float kx = kv.x, ky = kv.y, kz = kv.z, kw = kv.w;
            kv.x = kx * c0 - ky * s0;
            kv.y = ky * c0 + kx * s0;
            kv.z = kz * c1 - kw * s1;
            kv.w = kw * c1 + kz * s1;
        } else {
            const int half_lane = lane & 15;
            const bool second = (lane >= 16);
            const float4 peer = {
                __shfl_xor_sync(0xFFFFFFFFu, kv.x, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.y, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.z, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.w, 16)
            };
            auto rot = [&](float a, float b, int idx) -> float {
                const float freq = powf(rope_theta, -2.0f * float(idx) / 128.0f);
                float sn, cs;
                sincosf(pos * freq, &sn, &cs);
                return second ? (a * cs + b * sn) : (a * cs - b * sn);
            };
            kv.x = rot(kv.x, peer.x, half_lane * 4 + 0);
            kv.y = rot(kv.y, peer.y, half_lane * 4 + 1);
            kv.z = rot(kv.z, peer.z, half_lane * 4 + 2);
            kv.w = rot(kv.w, peer.w, half_lane * 4 + 3);
        }
    }

    const int slot = mg_kv_slot_index(slot_pos_int, cache_capacity, pt);
    const size_t dst_off = (size_t(slot) * size_t(n_kv_heads) + size_t(h)) * 128;

    auto pack_h4 = [](const float4& f) -> uint2 {
        const __half2 h0 = __halves2half2(__float2half(f.x), __float2half(f.y));
        const __half2 h1 = __halves2half2(__float2half(f.z), __float2half(f.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        return u;
    };
    reinterpret_cast<uint2*>(k_cache + dst_off)[lane] = pack_h4(kv);
    reinterpret_cast<uint2*>(v_cache + dst_off)[lane] = pack_h4(vv);
}

// Fused 1-warp-per-head D=128 Q-norm+RoPE + KV-norm+RoPE+FP16 store (zero intra-warp divergence).
// Warps [0 .. M*n_q_heads) handle Q; warps [M*n_q_heads .. M*(n_q_heads+n_kv_heads)) handle K/V.
__global__ __launch_bounds__(128)
void mg_qkv_norm_rope_store_d128_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_batch_slots = nullptr,
    size_t slot_kv_stride = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    int page_table_stride = 0,
    const int32_t* __restrict__ d_tree_depth = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int q_warps = M * n_q_heads;
    const int kv_warps = M * n_kv_heads;
    if (warp_global >= q_warps + kv_warps) return;

    auto apply_rope_f4 = [&](float4& vec, int pos_int) {
        const float pos = float(pos_int);
        if (!neox) {
            const float f0 = powf(rope_theta, -2.0f * float(lane * 2 + 0) / 128.0f);
            const float f1 = powf(rope_theta, -2.0f * float(lane * 2 + 1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(pos * f0, &s0, &c0);
            sincosf(pos * f1, &s1, &c1);
            const float vx = vec.x, vy = vec.y, vz = vec.z, vw = vec.w;
            vec.x = vx * c0 - vy * s0;
            vec.y = vy * c0 + vx * s0;
            vec.z = vz * c1 - vw * s1;
            vec.w = vw * c1 + vz * s1;
        } else {
            const int half_lane = lane & 15;
            const bool second = (lane >= 16);
            const float4 peer = {
                __shfl_xor_sync(0xFFFFFFFFu, vec.x, 16),
                __shfl_xor_sync(0xFFFFFFFFu, vec.y, 16),
                __shfl_xor_sync(0xFFFFFFFFu, vec.z, 16),
                __shfl_xor_sync(0xFFFFFFFFu, vec.w, 16)
            };
            auto rot = [&](float a, float b, int idx) -> float {
                const float freq = powf(rope_theta, -2.0f * float(idx) / 128.0f);
                float sn, cs;
                sincosf(pos * freq, &sn, &cs);
                return second ? (a * cs + b * sn) : (a * cs - b * sn);
            };
            vec.x = rot(vec.x, peer.x, half_lane * 4 + 0);
            vec.y = rot(vec.y, peer.y, half_lane * 4 + 1);
            vec.z = rot(vec.z, peer.z, half_lane * 4 + 2);
            vec.w = rot(vec.w, peer.w, half_lane * 4 + 3);
        }
    };

    if (warp_global < q_warps) {
        const int m = warp_global / n_q_heads;
        const int q_pos_int = d_batch_pos ? d_batch_pos[m] : ((d_past_len ? *d_past_len : past_len_arg) + (d_tree_depth ? d_tree_depth[m] : m));
        float4* q4 = reinterpret_cast<float4*>(q + size_t(warp_global) * 128);
        float4 vec = q4[lane];
        if (q_norm != nullptr) {
            const float4 w = reinterpret_cast<const float4*>(q_norm)[lane];
            float sq = vec.x * vec.x + vec.y * vec.y + vec.z * vec.z + vec.w * vec.w;
            sq = warp_reduce_sum32(sq);
            const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / 128.0f + eps);
            vec.x *= inv * w.x;
            vec.y *= inv * w.y;
            vec.z *= inv * w.z;
            vec.w *= inv * w.w;
        }
        if (apply_rope) apply_rope_f4(vec, q_pos_int);
        q4[lane] = vec;
        return;
    }

    const int kv_idx = warp_global - q_warps;
    const int m = kv_idx / n_kv_heads;
    const int h = kv_idx - m * n_kv_heads;
    const int base_pos_int = d_past_len ? *d_past_len : past_len_arg;
    const int k_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + (d_tree_depth ? d_tree_depth[m] : m));
    const int slot_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + m);
    const int32_t* pt = d_page_table;
    if (d_batch_slots != nullptr) {
        const size_t b_slot = size_t(d_batch_slots[m]);
        if (d_page_table != nullptr) {
            pt = d_page_table + b_slot * size_t(page_table_stride);
        } else {
            const size_t s_off = b_slot * slot_kv_stride;
            k_cache += s_off;
            v_cache += s_off;
        }
    }

    float4 kv = reinterpret_cast<const float4*>(k + size_t(kv_idx) * 128)[lane];
    const float4 vv = reinterpret_cast<const float4*>(v + size_t(kv_idx) * 128)[lane];
    if (k_norm != nullptr) {
        const float4 w = reinterpret_cast<const float4*>(k_norm)[lane];
        float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        sq = warp_reduce_sum32(sq);
        const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / 128.0f + eps);
        kv.x *= inv * w.x;
        kv.y *= inv * w.y;
        kv.z *= inv * w.z;
        kv.w *= inv * w.w;
    }
    if (apply_rope) apply_rope_f4(kv, k_pos_int);

    const int slot = mg_kv_slot_index(slot_pos_int, cache_capacity, pt);
    const size_t dst_off = (size_t(slot) * size_t(n_kv_heads) + size_t(h)) * 128;
    auto pack_h4 = [](const float4& f) -> uint2 {
        const __half2 h0 = __halves2half2(__float2half(f.x), __float2half(f.y));
        const __half2 h1 = __halves2half2(__float2half(f.z), __float2half(f.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        return u;
    };
    reinterpret_cast<uint2*>(k_cache + dst_off)[lane] = pack_h4(kv);
    reinterpret_cast<uint2*>(v_cache + dst_off)[lane] = pack_h4(vv);
}

__global__ __launch_bounds__(256)
void mg_q_norm_rope_kernel(
    float* __restrict__ q,
    const float* __restrict__ q_norm,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_heads, int D,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= n_heads) return;
    const int d = threadIdx.x;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;

    float* qr = q + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(D);
    float val = (d < D) ? qr[d] : 0.0f;

    __shared__ float s_red[256];
    __shared__ float s_buf[256];
    if (q_norm != nullptr) {
        const float tot = block_reduce_sum_256(val * val, s_red);
        const float inv = rsqrtf(tot / float(D) + eps);
        if (d < D) val = val * inv * q_norm[d];
    }

    if (d < D) s_buf[d] = val;
    __syncthreads();
    if (d >= D) return;

    if (apply_rope) {
        val = apply_rope_elem(s_buf, d, float(past_len + m), rope_dim, rope_theta, neox);
    }
    qr[d] = val;
}

__global__ __launch_bounds__(256)
void mg_kv_norm_rope_store_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_kv_heads, int D,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= n_kv_heads) return;
    const int d = threadIdx.x;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;

    const size_t src_off = (size_t(m) * size_t(n_kv_heads) + size_t(h)) * size_t(D);
    float val = (d < D) ? k[src_off + d] : 0.0f;

    __shared__ float s_red[256];
    __shared__ float s_buf[256];
    if (k_norm != nullptr) {
        const float tot = block_reduce_sum_256(val * val, s_red);
        const float inv = rsqrtf(tot / float(D) + eps);
        if (d < D) val = val * inv * k_norm[d];
    }

    if (d < D) s_buf[d] = val;
    __syncthreads();
    if (d >= D) return;

    if (apply_rope) {
        val = apply_rope_elem(s_buf, d, float(past_len + m), rope_dim, rope_theta, neox);
    }

    const int slot = mg_kv_slot_index(past_len + m, cache_capacity, d_page_table);
    const size_t dst_off = (size_t(slot) * size_t(n_kv_heads) + size_t(h)) * size_t(D) + size_t(d);
    k_cache[dst_off] = __float2half(val);
    v_cache[dst_off] = __float2half(v[src_off + d]);
}

__device__ __forceinline__ float4 unpack_h4(const uint2& u) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Fast 1-warp-per-(m, qh) D=128 GQA Attention (4 warps/CTA, zero barriers, uint2 KV loads, fused sigmoid gate).
__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_batch_slots = nullptr,
    size_t slot_kv_stride = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    int page_table_stride = 0,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = M * n_q_heads;
    if (warp_global >= total) return;

    const int m = warp_global / n_q_heads;
    const int qh = warp_global - m * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);
    const int q_pos = d_batch_pos ? d_batch_pos[m] : ((d_past_len ? *d_past_len : past_len_arg) + m);
    const int32_t* pt = d_page_table;
    if (d_batch_slots != nullptr) {
        const size_t b_slot = size_t(d_batch_slots[m]);
        if (d_page_table != nullptr) {
            pt = d_page_table + b_slot * size_t(page_table_stride);
        } else {
            const size_t s_off = b_slot * slot_kv_stride;
            k_cache += s_off;
            v_cache += s_off;
        }
    }
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window)
                            : 0;
    const int k_end = q_pos + 1;

    constexpr float kScale = 0.08838834764831844f; // 1 / sqrt(128)
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(warp_global) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = k_start; kp < k_end; ++kp) {
        const int slot = mg_kv_slot_index(kp, cache_capacity, pt);
        const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(k_cache + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        dot = warp_reduce_sum32(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        if (d_kv_logit_bias != nullptr) score += d_kv_logit_bias[slot];

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(v_cache + kv_off)[lane]);
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    if (gate != nullptr) {
        const float4 g4 = reinterpret_cast<const float4*>(gate + size_t(warp_global) * 128)[lane];
        acc.x *= 1.0f / (1.0f + __expf(-g4.x));
        acc.y *= 1.0f / (1.0f + __expf(-g4.y));
        acc.z *= 1.0f / (1.0f + __expf(-g4.z));
        acc.w *= 1.0f / (1.0f + __expf(-g4.w));
    }
    reinterpret_cast<float4*>(out + size_t(warp_global) * 128)[lane] = acc;
}

// Flash-style GQA Tiled Prefill for D=128 (q_per_kv == 16):
// 1 block = (m, kvh), 4 warps (128 threads), 4 Q heads per warp.
// Cooperatively loads Bc=16 KV tokens into 8KB LDS, cutting global KV reads by 16x!
__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_gqa16_prefill_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    __half* __restrict__ out_f16 = nullptr)
{
    const int m = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    if (m >= M || kvh >= n_kv_heads) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int q_pos = past_len + m;
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window)
                            : 0;
    const int k_end = q_pos + 1;

    constexpr float kScale = 0.08838834764831844f; // 1 / sqrt(128)
    float4 q4[4];
    float m_max[4];
    float l_sum[4];
    float4 acc[4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int qh = kvh * 16 + wid * 4 + qi;
        const size_t q_off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        q4[qi] = reinterpret_cast<const float4*>(q + q_off)[lane];
        q4[qi].x *= kScale; q4[qi].y *= kScale; q4[qi].z *= kScale; q4[qi].w *= kScale;
        m_max[qi] = -1e30f;
        l_sum[qi] = 0.0f;
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ uint2 s_k[16][32]; // 16 * 128 halfs = 4 KB
    __shared__ uint2 s_v[16][32]; // 16 * 128 halfs = 4 KB

    for (int kp_base = k_start; kp_base < k_end; kp_base += 16) {
        const int tile_len = min(16, k_end - kp_base);
        // 128 threads load 16 rows * 32 uint2s = 512 uint2s (4 iterations per thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 128 + tid;
            const int t = idx >> 5;
            const int l = idx & 31;
            if (t < tile_len) {
                const int slot = mg_kv_slot_index(kp_base + t, cache_capacity, d_page_table);
                const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
                s_k[t][l] = reinterpret_cast<const uint2*>(k_cache + kv_off)[l];
                s_v[t][l] = reinterpret_cast<const uint2*>(v_cache + kv_off)[l];
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_len; ++t) {
            const float4 k4 = unpack_h4(s_k[t][lane]);
            const float4 v4 = unpack_h4(s_v[t][lane]);
            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                float dot = q4[qi].x * k4.x + q4[qi].y * k4.y + q4[qi].z * k4.z + q4[qi].w * k4.w;
                dot = warp_reduce_sum32(dot);
                const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
                const float new_max = fmaxf(m_max[qi], score);
                const float alpha = __expf(m_max[qi] - new_max);
                const float p = __expf(score - new_max);
                l_sum[qi] = l_sum[qi] * alpha + p;
                acc[qi].x = acc[qi].x * alpha + p * v4.x;
                acc[qi].y = acc[qi].y * alpha + p * v4.y;
                acc[qi].z = acc[qi].z * alpha + p * v4.z;
                acc[qi].w = acc[qi].w * alpha + p * v4.w;
                m_max[qi] = new_max;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int qh = kvh * 16 + wid * 4 + qi;
        const size_t off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        const float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
        float4 res = make_float4(acc[qi].x * inv_l, acc[qi].y * inv_l, acc[qi].z * inv_l, acc[qi].w * inv_l);
        if (gate != nullptr) {
            const float4 g4 = reinterpret_cast<const float4*>(gate + off)[lane];
            res.x *= 1.0f / (1.0f + __expf(-g4.x));
            res.y *= 1.0f / (1.0f + __expf(-g4.y));
            res.z *= 1.0f / (1.0f + __expf(-g4.z));
            res.w *= 1.0f / (1.0f + __expf(-g4.w));
        }
        mg_store_attn_res4(res, out, out_bf16, out_f16, off, lane);
    }
}

// FlashDecoding Split-K for M=1, D=128: 16 splits per Q head (512 warps = 128 CTAs).
static constexpr int MG_SPLIT_K = 16;

__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ d_partial, // [n_q_heads, MG_SPLIT_K, 130] -> [m_max, l_sum, acc[128]]
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_warps = n_q_heads * MG_SPLIT_K;
    if (warp_global >= total_warps) return;

    const int qh = warp_global / MG_SPLIT_K;
    const int split = warp_global - qh * MG_SPLIT_K;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int k_start = (sliding_window > 0 && past_len + 1 > sliding_window)
                            ? (past_len + 1 - sliding_window)
                            : 0;
    const int k_end = past_len + 1;
    const int k_len = k_end - k_start;
    const int chunk = (k_len + MG_SPLIT_K - 1) / MG_SPLIT_K;
    const int kp0 = k_start + split * chunk;
    const int kp1 = min(k_end, kp0 + chunk);

    float* p_out = d_partial + size_t(warp_global) * 130;
    if (kp0 >= kp1) {
        if (lane == 0) {
            p_out[0] = -1e30f;
            p_out[1] = 0.0f;
        }
        return;
    }

    constexpr float kScale = 0.08838834764831844f; // 1 / sqrt(128)
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(qh) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = kp0; kp < kp1; ++kp) {
        const int slot = mg_kv_slot_index(kp, cache_capacity, d_page_table);
        const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(k_cache + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        dot = warp_reduce_sum32(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        if (d_kv_logit_bias != nullptr) score += d_kv_logit_bias[slot];

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(v_cache + kv_off)[lane]);
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
    }

    if (lane == 0) {
        p_out[0] = m_max;
        p_out[1] = l_sum;
    }
    mg_store_f4_a8(p_out + 2 + 4 * lane, acc);
}

__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_combine_kernel(
    const float* __restrict__ d_partial,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_q_heads)
{
    const int qh = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (qh >= n_q_heads) return;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int s = 0; s < MG_SPLIT_K; ++s) {
        const float* p_in = d_partial + (size_t(qh) * MG_SPLIT_K + size_t(s)) * 130;
        const float l_s = p_in[1];
        if (l_s <= 0.0f) continue;
        const float m_s = p_in[0];
        const float new_max = fmaxf(m_max, m_s);
        const float a0 = __expf(m_max - new_max);
        const float a1 = __expf(m_s - new_max);
        l_sum = l_sum * a0 + l_s * a1;
        const float4 v4 = mg_load_f4_a8(p_in + 2 + 4 * lane);
        acc.x = acc.x * a0 + v4.x * a1;
        acc.y = acc.y * a0 + v4.y * a1;
        acc.z = acc.z * a0 + v4.z * a1;
        acc.w = acc.w * a0 + v4.w * a1;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    if (gate != nullptr) {
        const float4 g4 = reinterpret_cast<const float4*>(gate + size_t(qh) * 128)[lane];
        acc.x *= 1.0f / (1.0f + __expf(-g4.x));
        acc.y *= 1.0f / (1.0f + __expf(-g4.y));
        acc.z *= 1.0f / (1.0f + __expf(-g4.z));
        acc.w *= 1.0f / (1.0f + __expf(-g4.w));
    }
    reinterpret_cast<float4*>(out + size_t(qh) * 128)[lane] = acc;
}

__global__ __launch_bounds__(256)
void mg_gqa_attention_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads, int D,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr)
{
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    if (m >= M || qh >= n_q_heads) return;
    const int tid = threadIdx.x;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;

    const int q_per_kv = n_q_heads / n_kv_heads;
    const int kvh = qh / q_per_kv;
    const int q_pos = past_len + m;
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window)
                            : 0;
    const int k_end = q_pos + 1;
    const float scale = rsqrtf(float(D));

    const float* q_ptr = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(D);
    float q_val = (tid < D) ? (q_ptr[tid] * scale) : 0.0f;

    __shared__ float s_red[256];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int kp = k_start; kp < k_end; ++kp) {
        const int slot = mg_kv_slot_index(kp, cache_capacity, d_page_table);
        const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * size_t(D);
        const float k_val = (tid < D) ? __half2float(k_cache[kv_off + tid]) : 0.0f;
        const float score = block_reduce_sum_256(q_val * k_val, s_red);

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float v_val = (tid < D) ? __half2float(v_cache[kv_off + tid]) : 0.0f;
        acc = acc * alpha + p * v_val;
        m_max = new_max;
    }

    if (tid < D) {
        const size_t off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(D) + size_t(tid);
        float res = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
        if (gate != nullptr) {
            res *= 1.0f / (1.0f + __expf(-gate[off]));
        }
        out[off] = res;
    }
}

__global__ __launch_bounds__(256)
void mg_sigmoid_gate_mul_kernel(float* __restrict__ out, const float* __restrict__ gate, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        out[idx] *= 1.0f / (1.0f + __expf(-gate[idx]));
    }
}

__global__ __launch_bounds__(256)
void mg_silu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        gate[idx] = (g / (1.0f + __expf(-g))) * up[idx];
    }
}

__global__ __launch_bounds__(256)
void mg_silu_mul_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ out_f16, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out_f16[idx] = __float2half((g / (1.0f + __expf(-g))) * up[idx]);
    }
}

__global__ __launch_bounds__(256)
void mg_silu_mul_i8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int FF)
{
    const int m = blockIdx.y;
    const int g = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int ng = FF >> 5;
    if (m >= M || g >= ng) return;
    const int lane = int(threadIdx.x) & 31;
    const size_t idx = size_t(m) * size_t(FF) + size_t(g) * 32 + size_t(lane);
    const float gv = gate[idx];
    const float uv = up[idx];
    const float val = (gv / (1.0f + __expf(-gv))) * uv;
    float mx = warp_reduce_max32(fabsf(val));
    mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
    const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    const int qi = max(-127, min(127, __float2int_rn(val / xs)));
    out_i8[idx] = static_cast<int8_t>(qi);
    const float qsum = warp_reduce_sum32(float(qi));
    if (lane == 0) {
        const size_t sg = size_t(m) * size_t(ng) + size_t(g);
        out_scale[sg] = xs;
        out_sum[sg] = qsum * xs;
    }
}

__global__ __launch_bounds__(256)
void mg_scale_f32_kernel(float* __restrict__ x, float scale, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        x[idx] *= scale;
    }
}

__global__ __launch_bounds__(256)
void mg_softcap_f32_kernel(float* __restrict__ logits, float softcap, int vocab_size) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < vocab_size) {
        logits[idx] = softcap * tanhf(logits[idx] / softcap);
    }
}

template <typename T>
__global__ __launch_bounds__(256)
void mg_argmax_kernel(const T* __restrict__ logits, int vocab_size, int32_t* __restrict__ out, int row_stride = 0) {
    const int tid = threadIdx.x;
    const int stride = (row_stride > 0) ? row_stride : vocab_size;
    const T* row = logits + size_t(blockIdx.x) * size_t(stride);
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += 256) {
        float v;
        if constexpr (std::is_same_v<T, __half>) {
            v = __half2float(row[i]);
        } else {
            v = row[i];
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = s_idx[0];
    }
}

__device__ __forceinline__ void mg_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Coalesced Q4_K super-block dot product for 1 warp (32 lanes) over 1 row.
// Each super-block = 144 bytes (256 elements): 16B header + 128B qs.
// 32 lanes read qs[128] in one contiguous 128-byte coalesced transaction!
__device__ __forceinline__ float mg_q4k_row_dot_warp(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    int num_sb,
    int lane)
{
    const int c = lane >> 3; // 0..3 (32-byte chunk of qs)
    const int j = lane & 7;  // 0..7 (uint32 word within chunk)
    const int ib_lo = c * 2;
    const int ib_hi = c * 2 + 1;

    float acc = 0.0f;
    for (int sb = 0; sb < num_sb; ++sb) {
        const uint8_t* b = w_row + size_t(sb) * 144;

        // Broadcast 16B header from lane 0 via 4x uint32 shuffles (zero redundant global loads)
        uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        if (lane == 0) {
            const uint4 hdr = *reinterpret_cast<const uint4*>(b);
            h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
        }
        h0 = __shfl_sync(0xFFFFFFFFu, h0, 0);
        h1 = __shfl_sync(0xFFFFFFFFu, h1, 0);
        h2 = __shfl_sync(0xFFFFFFFFu, h2, 0);
        h3 = __shfl_sync(0xFFFFFFFFu, h3, 0);

        const __half2 dd = *reinterpret_cast<const __half2*>(&h0);
        const float2 ddf = __half22float2(dd);
        const float d = ddf.x;
        const float dmin = ddf.y;

        uint32_t sc_words[3] = {h1, h2, h3};
        const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sc_words);
        uint8_t sc0, m0, sc1, m1;
        mg_get_scale_min_k4(ib_lo, sc_bytes, sc0, m0);
        mg_get_scale_min_k4(ib_hi, sc_bytes, sc1, m1);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b + 16 + c * 32 + j * 4);
        const float4 x_lo = *reinterpret_cast<const float4*>(x + size_t(sb) * 256 + c * 64 + j * 4);
        const float4 x_hi = *reinterpret_cast<const float4*>(x + size_t(sb) * 256 + c * 64 + 32 + j * 4);

        const float sum_q_lo =
            fmaf(float(q4 & 0x0Fu), x_lo.x,
            fmaf(float((q4 >> 8) & 0x0Fu), x_lo.y,
            fmaf(float((q4 >> 16) & 0x0Fu), x_lo.z,
                 float((q4 >> 24) & 0x0Fu) * x_lo.w)));
        const float sum_x_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);

        const float sum_q_hi =
            fmaf(float((q4 >> 4) & 0x0Fu), x_hi.x,
            fmaf(float((q4 >> 12) & 0x0Fu), x_hi.y,
            fmaf(float((q4 >> 20) & 0x0Fu), x_hi.z,
                 float((q4 >> 28) & 0x0Fu) * x_hi.w)));
        const float sum_x_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        acc = fmaf(d * float(sc0), sum_q_lo, fmaf(-dmin * float(m0), sum_x_lo, acc));
        acc = fmaf(d * float(sc1), sum_q_hi, fmaf(-dmin * float(m1), sum_x_hi, acc));
    }
    return warp_reduce_sum32(acc);
}

__global__ __launch_bounds__(128)
void mg_q4k_gemv_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K)
{
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int num_sb = K >> 8;
    const size_t rbytes = size_t(num_sb) * 144;
    const float dot = mg_q4k_row_dot_warp(W + size_t(row) * rbytes, x, num_sb, lane);
    if (lane == 0) {
        y[row] = dot;
    }
}

__global__ __launch_bounds__(128)
void mg_q4k_gate_up_silu_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N, int K)
{
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int num_sb = K >> 8;
    const size_t rbytes = size_t(num_sb) * 144;
    const int c = lane >> 3;
    const int j = lane & 7;
    const int ib_lo = c * 2;
    const int ib_hi = c * 2 + 1;

    const uint8_t* bg_row = W_gate + size_t(row) * rbytes;
    const uint8_t* bu_row = W_up   + size_t(row) * rbytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int sb = 0; sb < num_sb; ++sb) {
        const float4 x_lo = *reinterpret_cast<const float4*>(x + size_t(sb) * 256 + c * 64 + j * 4);
        const float4 x_hi = *reinterpret_cast<const float4*>(x + size_t(sb) * 256 + c * 64 + 32 + j * 4);
        const float sum_x_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
        const float sum_x_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

        // Gate block
        {
            const uint8_t* b = bg_row + size_t(sb) * 144;
            uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            if (lane == 0) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
            }
            h0 = __shfl_sync(0xFFFFFFFFu, h0, 0);
            h1 = __shfl_sync(0xFFFFFFFFu, h1, 0);
            h2 = __shfl_sync(0xFFFFFFFFu, h2, 0);
            h3 = __shfl_sync(0xFFFFFFFFu, h3, 0);
            const float2 ddf = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            uint32_t sc_words[3] = {h1, h2, h3};
            const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sc_words);
            uint8_t sc0, m0, sc1, m1;
            mg_get_scale_min_k4(ib_lo, sc_bytes, sc0, m0);
            mg_get_scale_min_k4(ib_hi, sc_bytes, sc1, m1);

            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b + 16 + c * 32 + j * 4);
            const float sum_q_lo =
                fmaf(float(q4 & 0x0Fu), x_lo.x,
                fmaf(float((q4 >> 8) & 0x0Fu), x_lo.y,
                fmaf(float((q4 >> 16) & 0x0Fu), x_lo.z,
                     float((q4 >> 24) & 0x0Fu) * x_lo.w)));
            const float sum_q_hi =
                fmaf(float((q4 >> 4) & 0x0Fu), x_hi.x,
                fmaf(float((q4 >> 12) & 0x0Fu), x_hi.y,
                fmaf(float((q4 >> 20) & 0x0Fu), x_hi.z,
                     float((q4 >> 28) & 0x0Fu) * x_hi.w)));
            acc_g = fmaf(ddf.x * float(sc0), sum_q_lo, fmaf(-ddf.y * float(m0), sum_x_lo, acc_g));
            acc_g = fmaf(ddf.x * float(sc1), sum_q_hi, fmaf(-ddf.y * float(m1), sum_x_hi, acc_g));
        }

        // Up block
        {
            const uint8_t* b = bu_row + size_t(sb) * 144;
            uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            if (lane == 0) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                h0 = hdr.x; h1 = hdr.y; h2 = hdr.z; h3 = hdr.w;
            }
            h0 = __shfl_sync(0xFFFFFFFFu, h0, 0);
            h1 = __shfl_sync(0xFFFFFFFFu, h1, 0);
            h2 = __shfl_sync(0xFFFFFFFFu, h2, 0);
            h3 = __shfl_sync(0xFFFFFFFFu, h3, 0);
            const float2 ddf = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            uint32_t sc_words[3] = {h1, h2, h3};
            const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sc_words);
            uint8_t sc0, m0, sc1, m1;
            mg_get_scale_min_k4(ib_lo, sc_bytes, sc0, m0);
            mg_get_scale_min_k4(ib_hi, sc_bytes, sc1, m1);

            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b + 16 + c * 32 + j * 4);
            const float sum_q_lo =
                fmaf(float(q4 & 0x0Fu), x_lo.x,
                fmaf(float((q4 >> 8) & 0x0Fu), x_lo.y,
                fmaf(float((q4 >> 16) & 0x0Fu), x_lo.z,
                     float((q4 >> 24) & 0x0Fu) * x_lo.w)));
            const float sum_q_hi =
                fmaf(float((q4 >> 4) & 0x0Fu), x_hi.x,
                fmaf(float((q4 >> 12) & 0x0Fu), x_hi.y,
                fmaf(float((q4 >> 20) & 0x0Fu), x_hi.z,
                     float((q4 >> 28) & 0x0Fu) * x_hi.w)));
            acc_u = fmaf(ddf.x * float(sc0), sum_q_lo, fmaf(-ddf.y * float(m0), sum_x_lo, acc_u));
            acc_u = fmaf(ddf.x * float(sc1), sum_q_hi, fmaf(-ddf.y * float(m1), sum_x_hi, acc_u));
        }
    }

    acc_g = warp_reduce_sum32(acc_g);
    acc_u = warp_reduce_sum32(acc_u);
    if (lane == 0) {
        out[row] = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
    }
}

__global__ __launch_bounds__(256)
void mg_photon_pool_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int M_out, int H, int C)
{
    const int m = int(blockIdx.x);
    if (m >= M_out) return;
    const int tid = int(threadIdx.x);

    const float inv_c = 1.0f / float(C);
    const float* base = x + size_t(m) * size_t(C) * size_t(H);
    float* yr = out + size_t(m) * size_t(H);

    float sq_avg = 0.0f;
    float sq_mean = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float v = base[size_t(c) * size_t(H) + size_t(d)];
            sum += v;
            sum_sq += v * v;
        }
        const float avg = sum * inv_c;
        yr[d] = avg;
        sq_avg += avg * avg;
        sq_mean += sum_sq * inv_c;
    }
    __shared__ float s_a[256], s_b[256];
    const float tot_avg  = block_reduce_sum_256(sq_avg, s_a);
    const float tot_mean = block_reduce_sum_256(sq_mean, s_b);
    const float scale = (tot_avg > 1e-12f) ? sqrtf(tot_mean / tot_avg) : 1.0f;
    for (int d = tid; d < H; d += 256) {
        yr[d] *= scale;
    }
}

} // namespace

void launch_mg_rmsnorm(
    const float* x, const float* w, float* out,
    int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mg_rmsnorm_kernel<<<M, 256, 0, stream>>>(x, w, out, M, H, eps);
}

__global__ __launch_bounds__(256)
void mg_f32_to_i8_per128_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int H, bool wht128 = false)
{
    const int m = int(blockIdx.y);
    const int g128 = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int ng128 = H >> 7;
    if (m >= M || g128 >= ng128) return;
    const int lane = int(threadIdx.x) & 31;
    const int d0 = g128 * 128 + lane * 4;
    const float4 x4 = *reinterpret_cast<const float4*>(x + size_t(m) * size_t(H) + size_t(d0));
    float vr[4] = {x4.x, x4.y, x4.z, x4.w};
    if (wht128) hf::fused_norm::detail::fwht128_warp(vr, lane);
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
    reinterpret_cast<uint32_t*>(out_i8 + size_t(m) * size_t(H) + size_t(g128 * 128))[lane] = packed;
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    if ((lane & 7) == 0) {
        const size_t sg = size_t(m) * size_t(H >> 5) + size_t(g128 * 4 + (lane >> 3));
        out_scale[sg] = xs;
        out_sum[sg] = float(qsum) * xs;
    }
}

void launch_mg_rmsnorm_i8(
    const float* x, const float* w,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, float eps, cudaStream_t stream, float out_scale_mult, bool per128)
{
    if (M <= 0) return;
    mg_rmsnorm_i8_kernel<<<M, 256, 0, stream>>>(x, w, out_i8, out_scale, out_sum, M, H, eps, out_scale_mult, per128);
}

__global__ __launch_bounds__(256)
void mg_fwht128_bf16_inplace_kernel(__nv_bfloat16* __restrict__ x, int M, int H) {
    const int m = int(blockIdx.y);
    const int g128 = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int ng128 = H >> 7;
    if (m >= M || g128 >= ng128) return;
    const int lane = int(threadIdx.x) & 31;
    __nv_bfloat16* p = x + size_t(m) * size_t(H) + size_t(g128 * 128 + lane * 4);
    float vr[4] = {
        __bfloat162float(p[0]), __bfloat162float(p[1]),
        __bfloat162float(p[2]), __bfloat162float(p[3])
    };
    hf::fused_norm::detail::fwht128_warp(vr, lane);
    p[0] = __float2bfloat16(vr[0]);
    p[1] = __float2bfloat16(vr[1]);
    p[2] = __float2bfloat16(vr[2]);
    p[3] = __float2bfloat16(vr[3]);
}

void launch_mg_fwht128_bf16_inplace(
    __nv_bfloat16* x, int M, int H, cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || (H & 127) != 0) return;
    const int ng128 = H >> 7;
    dim3 grid((ng128 + 7) / 8, M);
    mg_fwht128_bf16_inplace_kernel<<<grid, 256, 0, stream>>>(x, M, H);
}

void launch_mg_f32_to_i8(
    const float* x,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, cudaStream_t stream, bool per128, bool wht128)
{
    if (M <= 0 || H <= 0) return;
    if ((per128 || wht128) && (H & 127) == 0) {
        const int ng128 = H >> 7;
        dim3 grid((ng128 + 7) / 8, M);
        mg_f32_to_i8_per128_kernel<<<grid, 256, 0, stream>>>(x, out_i8, out_scale, out_sum, M, H, wht128);
        return;
    }
    const int ng = H >> 5;
    dim3 grid((ng + 7) / 8, M);
    mg_f32_to_i8_kernel<<<grid, 256, 0, stream>>>(x, out_i8, out_scale, out_sum, M, H);
}

void launch_mg_rmsnorm_bf16(
    const float* x, const float* w, __nv_bfloat16* out_bf16,
    int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mg_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(x, w, out_bf16, M, H, eps);
}

void launch_mg_rmsnorm_f16(
    const float* x, const float* w, __half* out_f16,
    int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mg_rmsnorm_f16_kernel<<<M, 256, 0, stream>>>(x, w, out_f16, M, H, eps);
}

void launch_mg_rmsnorm_res_add(
    float* residual, const float* x, const float* w,
    int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mg_rmsnorm_res_add_kernel<<<M, 256, 0, stream>>>(residual, x, w, M, H, eps);
}

void launch_mg_rmsnorm_res_add_norm(
    float* residual, const float* x, const float* w_post, const float* w_next,
    float* out_norm, int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    mg_rmsnorm_res_add_norm_kernel<<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_norm, M, H, eps);
}

void launch_mg_rmsnorm_res_add_norm_i8(
    float* residual, const float* x, const float* w_post, const float* w_next,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, float eps, cudaStream_t stream, bool per128, bool wht128)
{
    hf::fused_norm::launch_rmsnorm_res_add_norm_i8(
        residual, x, w_post, w_next, out_i8, out_scale, out_sum, M, H, eps, stream, per128, wht128);
}

void launch_mg_rmsnorm_res_add_norm_bf16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __nv_bfloat16* out_bf16, int M, int H, float eps, cudaStream_t stream, bool wht128)
{
    hf::fused_norm::launch_rmsnorm_res_add_norm_bf16(
        residual, x, w_post, w_next, out_bf16, M, H, eps, stream, wht128);
}

void launch_mg_rmsnorm_res_add_norm_f16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __half* out_f16, int M, int H, float eps, cudaStream_t stream)
{
    hf::fused_norm::launch_rmsnorm_res_add_norm_f16(
        residual, x, w_post, w_next, out_f16, M, H, eps, stream);
}

void launch_mg_silu_mul_f16_in(const __half* gate, const __half* up, __half* out, size_t n, cudaStream_t stream)
{
    if (n == 0) return;
    mg_silu_mul_f16_in_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
}

void launch_mg_q_norm_rope(
    float* q, const float* q_norm,
    int past_len, int M, int n_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox, cudaStream_t stream,
    const int32_t* d_past_len, const int32_t* d_tree_depth)
{
    if (M <= 0) return;
    if (head_dim == 128 && rope_dim == 128) {
        const int warps = M * n_heads;
        const int blocks = (warps + 3) / 4;
        mg_q_norm_rope_d128_kernel<<<blocks, 128, 0, stream>>>(
            q, q_norm, past_len, d_past_len, M, n_heads, rope_theta, eps, apply_rope, neox,
            nullptr, d_tree_depth);
        return;
    }
    dim3 grid(M, n_heads);
    mg_q_norm_rope_kernel<<<grid, 256, 0, stream>>>(
        q, q_norm, past_len, d_past_len, M, n_heads, head_dim, rope_dim, rope_theta, eps, apply_rope, neox);
}

void launch_mg_kv_norm_rope_store(
    const float* k, const float* v, const float* k_norm,
    __half* k_cache, __half* v_cache,
    int past_len, int M, int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_past_len, const int32_t* d_page_table,
    const int32_t* d_tree_depth)
{
    if (M <= 0) return;
    if (head_dim == 128 && rope_dim == 128) {
        const int warps = M * n_kv_heads;
        const int blocks = (warps + 3) / 4;
        mg_kv_norm_rope_store_d128_kernel<<<blocks, 128, 0, stream>>>(
            k, v, k_norm, k_cache, v_cache, past_len, d_past_len,
            M, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
            nullptr, nullptr, 0, d_page_table, 0, d_tree_depth);
        return;
    }
    dim3 grid(M, n_kv_heads);
    mg_kv_norm_rope_store_kernel<<<grid, 256, 0, stream>>>(
        k, v, k_norm, k_cache, v_cache, past_len, d_past_len, M, n_kv_heads, head_dim,
        rope_dim, rope_theta, eps, apply_rope, neox, cache_capacity, d_page_table);
}

void launch_mg_qkv_norm_rope_store(
    float* q, const float* k, const float* v,
    const float* q_norm, const float* k_norm,
    __half* k_cache, __half* v_cache,
    int past_len, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_past_len, const int32_t* d_page_table,
    const int32_t* d_tree_depth)
{
    if (M <= 0) return;
    if (head_dim == 128 && rope_dim == 128 && std::getenv("NEFON_NO_FUSED_QKV_ROPE") == nullptr) {
        const int warps = M * (n_q_heads + n_kv_heads);
        mg_qkv_norm_rope_store_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            q, k, v, q_norm, k_norm, k_cache, v_cache, past_len, d_past_len,
            M, n_q_heads, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
            nullptr, nullptr, 0, d_page_table, 0, d_tree_depth);
        return;
    }
    launch_mg_q_norm_rope(q, q_norm, past_len, M, n_q_heads, head_dim, rope_dim, rope_theta, eps, apply_rope, neox, stream, d_past_len, d_tree_depth);
    launch_mg_kv_norm_rope_store(k, v, k_norm, k_cache, v_cache, past_len, M, n_kv_heads, head_dim, rope_dim, rope_theta, eps, apply_rope, neox, cache_capacity, stream, d_past_len, d_page_table, d_tree_depth);
}

__global__ __launch_bounds__(128)
void mg_kv_norm_rope_store_d128_i8_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_batch_slots = nullptr,
    size_t slot_kv_stride = 0,
    size_t slot_scale_stride = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    int page_table_stride = 0,
    const int32_t* __restrict__ d_tree_depth = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = M * n_kv_heads;
    if (warp_global >= total_heads) return;

    const int m = warp_global / n_kv_heads;
    const int h = warp_global - m * n_kv_heads;
    const int base_pos_int = d_past_len ? *d_past_len : past_len_arg;
    const int k_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + (d_tree_depth ? d_tree_depth[m] : m));
    const int slot_pos_int = d_batch_pos ? d_batch_pos[m] : (base_pos_int + m);
    const int32_t* pt = d_page_table;
    if (d_batch_slots != nullptr) {
        const size_t b_slot = size_t(d_batch_slots[m]);
        if (d_page_table != nullptr) {
            pt = d_page_table + b_slot * size_t(page_table_stride);
        } else {
            k_cache += b_slot * slot_kv_stride;
            v_cache += b_slot * slot_kv_stride;
            k_scale += b_slot * slot_scale_stride;
            v_scale += b_slot * slot_scale_stride;
        }
    }

    float4 kv = reinterpret_cast<const float4*>(k + size_t(warp_global) * 128)[lane];
    const float4 vv = reinterpret_cast<const float4*>(v + size_t(warp_global) * 128)[lane];

    if (k_norm != nullptr) {
        const float4 w = reinterpret_cast<const float4*>(k_norm)[lane];
        float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        sq = warp_reduce_sum32(sq);
        const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / 128.0f + eps);
        kv.x *= inv * w.x; kv.y *= inv * w.y; kv.z *= inv * w.z; kv.w *= inv * w.w;
    }

    if (apply_rope) {
        const float pos = float(k_pos_int);
        if (!neox) {
            const float f0 = powf(rope_theta, -2.0f * float(lane * 2 + 0) / 128.0f);
            const float f1 = powf(rope_theta, -2.0f * float(lane * 2 + 1) / 128.0f);
            float s0, c0, s1, c1;
            sincosf(pos * f0, &s0, &c0);
            sincosf(pos * f1, &s1, &c1);
            const float kx = kv.x, ky = kv.y, kz = kv.z, kw = kv.w;
            kv.x = kx * c0 - ky * s0; kv.y = ky * c0 + kx * s0;
            kv.z = kz * c1 - kw * s1; kv.w = kw * c1 + kz * s1;
        } else {
            const int half_lane = lane & 15;
            const bool second = (lane >= 16);
            const float4 peer = {
                __shfl_xor_sync(0xFFFFFFFFu, kv.x, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.y, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.z, 16),
                __shfl_xor_sync(0xFFFFFFFFu, kv.w, 16)
            };
            auto rot = [&](float a, float b, int idx) -> float {
                const float freq = powf(rope_theta, -2.0f * float(idx) / 128.0f);
                float sn, cs; sincosf(pos * freq, &sn, &cs);
                return second ? (a * cs + b * sn) : (a * cs - b * sn);
            };
            kv.x = rot(kv.x, peer.x, half_lane * 4 + 0);
            kv.y = rot(kv.y, peer.y, half_lane * 4 + 1);
            kv.z = rot(kv.z, peer.z, half_lane * 4 + 2);
            kv.w = rot(kv.w, peer.w, half_lane * 4 + 3);
        }
    }

    float mk = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
    float mv = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
    mk = warp_reduce_max32(mk);
    mv = warp_reduce_max32(mv);
    const float sk = fmaxf(__shfl_sync(0xFFFFFFFFu, mk, 0) / 127.0f, 1e-8f);
    const float sv = fmaxf(__shfl_sync(0xFFFFFFFFu, mv, 0) / 127.0f, 1e-8f);

    const int slot = mg_kv_slot_index(slot_pos_int, cache_capacity, pt);
    const size_t dst_off = (size_t(slot) * size_t(n_kv_heads) + size_t(h)) * 128;
    reinterpret_cast<int32_t*>(k_cache + dst_off)[lane] = pack_f4_i8(kv, 1.0f / sk);
    reinterpret_cast<int32_t*>(v_cache + dst_off)[lane] = pack_f4_i8(vv, 1.0f / sv);
    if (lane == 0) {
        const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(h);
        k_scale[s_off] = sk;
        v_scale[s_off] = sv;
    }
}

__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_gqa16_prefill_i8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    __half* __restrict__ out_f16 = nullptr)
{
    const int m = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    if (m >= M || kvh >= n_kv_heads) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int q_pos = past_len + m;
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window) : 0;
    const int k_end = q_pos + 1;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4[4];
    float m_max[4];
    float l_sum[4];
    float4 acc[4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int qh = kvh * 16 + wid * 4 + qi;
        const size_t q_off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        q4[qi] = reinterpret_cast<const float4*>(q + q_off)[lane];
        q4[qi].x *= kScale; q4[qi].y *= kScale; q4[qi].z *= kScale; q4[qi].w *= kScale;
        m_max[qi] = -1e30f;
        l_sum[qi] = 0.0f;
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ int32_t s_k[16][32];
    __shared__ int32_t s_v[16][32];
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];

    for (int kp_base = k_start; kp_base < k_end; kp_base += 16) {
        const int tile_len = min(16, k_end - kp_base);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 128 + tid;
            const int t = idx >> 5;
            const int l = idx & 31;
            if (t < tile_len) {
                const int slot = mg_kv_slot_index(kp_base + t, cache_capacity, d_page_table);
                const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
                const size_t kv_off = s_off * 128;
                s_k[t][l] = reinterpret_cast<const int32_t*>(k_cache + kv_off)[l];
                s_v[t][l] = reinterpret_cast<const int32_t*>(v_cache + kv_off)[l];
                if (l == 0) {
                    s_ks[t] = k_scale[s_off];
                    s_vs[t] = v_scale[s_off];
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_len; ++t) {
            const float4 k4 = unpack_i8x4(s_k[t][lane]);
            const float4 v4 = unpack_i8x4(s_v[t][lane]);
            const float ks = s_ks[t];
            const float vs = s_vs[t];
            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                float dot = q4[qi].x * k4.x + q4[qi].y * k4.y + q4[qi].z * k4.z + q4[qi].w * k4.w;
                dot = warp_reduce_sum32(dot);
                const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * ks;
                const float new_max = fmaxf(m_max[qi], score);
                const float alpha = __expf(m_max[qi] - new_max);
                const float p = __expf(score - new_max);
                const float p_vs = p * vs;
                l_sum[qi] = l_sum[qi] * alpha + p;
                acc[qi].x = acc[qi].x * alpha + p_vs * v4.x;
                acc[qi].y = acc[qi].y * alpha + p_vs * v4.y;
                acc[qi].z = acc[qi].z * alpha + p_vs * v4.z;
                acc[qi].w = acc[qi].w * alpha + p_vs * v4.w;
                m_max[qi] = new_max;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int qh = kvh * 16 + wid * 4 + qi;
        const size_t off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        const float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
        float4 res = make_float4(acc[qi].x * inv_l, acc[qi].y * inv_l, acc[qi].z * inv_l, acc[qi].w * inv_l);
        if (gate != nullptr) {
            const float4 g4 = reinterpret_cast<const float4*>(gate + off)[lane];
            res.x *= 1.0f / (1.0f + __expf(-g4.x));
            res.y *= 1.0f / (1.0f + __expf(-g4.y));
            res.z *= 1.0f / (1.0f + __expf(-g4.z));
            res.w *= 1.0f / (1.0f + __expf(-g4.w));
        }
        mg_store_attn_res4(res, out, out_bf16, out_f16, off, lane);
    }
}

__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_splitk_i8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ d_partial,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_warps = n_q_heads * MG_SPLIT_K;
    if (warp_global >= total_warps) return;

    const int qh = warp_global / MG_SPLIT_K;
    const int split = warp_global - qh * MG_SPLIT_K;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int k_start = (sliding_window > 0 && past_len + 1 > sliding_window)
                            ? (past_len + 1 - sliding_window) : 0;
    const int k_end = past_len + 1;
    const int k_len = k_end - k_start;
    const int chunk = (k_len + MG_SPLIT_K - 1) / MG_SPLIT_K;
    const int kp0 = k_start + split * chunk;
    const int kp1 = min(k_end, kp0 + chunk);

    float* p_out = d_partial + size_t(warp_global) * 130;
    if (kp0 >= kp1) {
        if (lane == 0) { p_out[0] = -1e30f; p_out[1] = 0.0f; }
        return;
    }

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(qh) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = kp0; kp < kp1; ++kp) {
        const int slot = mg_kv_slot_index(kp, cache_capacity, d_page_table);
        const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
        const size_t kv_off = s_off * 128;
        const float4 k4 = unpack_i8x4(reinterpret_cast<const int32_t*>(k_cache + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        dot = warp_reduce_sum32(dot);
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * k_scale[s_off];

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        const float p_vs = p * v_scale[s_off];
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_i8x4(reinterpret_cast<const int32_t*>(v_cache + kv_off)[lane]);
        acc.x = acc.x * alpha + p_vs * v4.x;
        acc.y = acc.y * alpha + p_vs * v4.y;
        acc.z = acc.z * alpha + p_vs * v4.z;
        acc.w = acc.w * alpha + p_vs * v4.w;
        m_max = new_max;
    }

    if (lane == 0) { p_out[0] = m_max; p_out[1] = l_sum; }
    mg_store_f4_a8(p_out + 2 + 4 * lane, acc);
}

__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_i8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    const int32_t* __restrict__ d_batch_slots = nullptr,
    size_t slot_kv_stride = 0,
    size_t slot_scale_stride = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    int page_table_stride = 0,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_warps = M * n_q_heads;
    if (warp_global >= total_warps) return;

    const int m = warp_global / n_q_heads;
    const int qh = warp_global - m * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);
    const int q_pos = d_batch_pos ? d_batch_pos[m] : ((d_past_len ? *d_past_len : past_len_arg) + m);
    const int32_t* pt = d_page_table;
    if (d_batch_slots != nullptr) {
        const size_t b_slot = size_t(d_batch_slots[m]);
        if (d_page_table != nullptr) {
            pt = d_page_table + b_slot * size_t(page_table_stride);
        } else {
            k_cache += b_slot * slot_kv_stride;
            v_cache += b_slot * slot_kv_stride;
            k_scale += b_slot * slot_scale_stride;
            v_scale += b_slot * slot_scale_stride;
        }
    }
    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window) : 0;
    const int k_end = q_pos + 1;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(warp_global) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = k_start; kp < k_end; ++kp) {
        const int slot = mg_kv_slot_index(kp, cache_capacity, pt);
        const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
        const size_t kv_off = s_off * 128;
        const float4 k4 = unpack_i8x4(reinterpret_cast<const int32_t*>(k_cache + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        dot = warp_reduce_sum32(dot);
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * k_scale[s_off];

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        const float p_vs = p * v_scale[s_off];
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_i8x4(reinterpret_cast<const int32_t*>(v_cache + kv_off)[lane]);
        acc.x = acc.x * alpha + p_vs * v4.x;
        acc.y = acc.y * alpha + p_vs * v4.y;
        acc.z = acc.z * alpha + p_vs * v4.z;
        acc.w = acc.w * alpha + p_vs * v4.w;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    if (gate != nullptr) {
        const float4 g4 = reinterpret_cast<const float4*>(gate + size_t(warp_global) * 128)[lane];
        acc.x *= 1.0f / (1.0f + __expf(-g4.x));
        acc.y *= 1.0f / (1.0f + __expf(-g4.y));
        acc.z *= 1.0f / (1.0f + __expf(-g4.z));
        acc.w *= 1.0f / (1.0f + __expf(-g4.w));
    }
    reinterpret_cast<float4*>(out + size_t(warp_global) * 128)[lane] = acc;
}

constexpr int MG_M_MAX_SPLIT_K = 32;

__device__ __forceinline__ bool mg_tree_k_ok(
    int k_pos, int past_len, int q_pos, uint32_t tree_mask, bool has_mask)
{
    // Branchless predicate: avoids control-flow splits between Q@K^T and softmax that
    // otherwise trigger AMDGPU VGPR spilling when q_vec[8] and o_acc[8] are both live.
    const int rel = k_pos - past_len;
    return (k_pos <= q_pos) & ((!has_mask) | (rel < 0) | (((tree_mask >> (rel & 31)) & 1u) != 0u));
}

__device__ __forceinline__ int mg_kv_slot_fast(
    int t, int cache_capacity, int cap_mask, const int32_t* __restrict__ page_table)
{
    if (page_table != nullptr) {
        return page_table[t >> MG_KV_PAGE_SHIFT] * MG_KV_PAGE_SIZE + (t & MG_KV_PAGE_MASK);
    }
    if (cap_mask >= 0) return t & cap_mask;
    return (t >= cache_capacity) ? (t % cache_capacity) : t;
}

template <bool IS_INT8, bool SPLIT_K>
__global__ __launch_bounds__(256)
void mg_gqa_attention_d128_gqa16_br4_prefill_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ d_partial,
    int split_k,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    const int m_base = int(blockIdx.x) * 4;
    const int kvh    = int(blockIdx.y);
    if (m_base >= M || kvh >= n_kv_heads) return;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wm   = warp >> 2;  // 0..1 (2 Q tokens per warp)
    const int wh   = warp & 3;   // 0..3 (4 Q heads per warp)
    const int past_len = d_past_len ? *d_past_len : past_len_arg;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4[2][4];
    float m_max[2][4];
    float l_sum[2][4];
    float4 acc[2][4];
    int q_pos[2];
    int k_start_m[2];
    uint32_t tree_mask[2];

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m = m_base + wm * 2 + mi;
        const bool valid = (m < M);
        q_pos[mi] = valid ? (past_len + m) : -1;
        const int q_depth_pos = valid ? (past_len + (d_tree_depth ? d_tree_depth[m] : m)) : -1;
        k_start_m[mi] = (valid && sliding_window > 0 && q_depth_pos + 1 > sliding_window)
                            ? (q_depth_pos + 1 - sliding_window) : 0;
        tree_mask[mi] = (valid && d_tree_mask) ? d_tree_mask[m] : 0u;
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            if (valid) {
                const int qh = kvh * 16 + wh * 4 + qi;
                const size_t q_off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
                q4[mi][qi] = reinterpret_cast<const float4*>(q + q_off)[lane];
                q4[mi][qi].x *= kScale; q4[mi][qi].y *= kScale;
                q4[mi][qi].z *= kScale; q4[mi][qi].w *= kScale;
            } else {
                q4[mi][qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            m_max[mi][qi] = -1e30f;
            l_sum[mi][qi] = 0.0f;
            acc[mi][qi]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const int blk_q_max = min(M - 1, m_base + 3) + past_len;
    const int blk_k_min_pos = d_tree_depth ? past_len : (past_len + m_base);
    const int blk_k_start = (sliding_window > 0 && blk_k_min_pos + 1 > sliding_window)
                                ? (blk_k_min_pos + 1 - sliding_window) : 0;
    const int blk_k_end = blk_q_max + 1;

    __shared__ uint2 s_k[32][32];
    __shared__ uint2 s_v[32][32];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ float s_bias[32];

    const int cap_mask = (cache_capacity > 0 && (cache_capacity & (cache_capacity - 1)) == 0)
                             ? (cache_capacity - 1) : -1;

    const int8_t* k_i8 = static_cast<const int8_t*>(k_cache_v);
    const int8_t* v_i8 = static_cast<const int8_t*>(v_cache_v);
    const __half* k_f16 = static_cast<const __half*>(k_cache_v);
    const __half* v_f16 = static_cast<const __half*>(v_cache_v);

    const int total_tiles = (blk_k_end > blk_k_start) ? ((blk_k_end - blk_k_start + 31) >> 5) : 0;
    const int sp = SPLIT_K ? int(blockIdx.z) : 0;
    const int t0 = SPLIT_K ? ((sp * total_tiles) / split_k) : 0;
    const int t1 = SPLIT_K ? (((sp + 1) * total_tiles) / split_k) : total_tiles;

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base = blk_k_start + (kt << 5);
        const int tile_len = min(32, blk_k_end - kp_base);
        // 256 threads load 32 rows * 32 lanes = 1024 items (4 iterations per thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int t = idx >> 5;
            const int l = idx & 31;
            if (t < tile_len) {
                const int slot = mg_kv_slot_fast(kp_base + t, cache_capacity, cap_mask, d_page_table);
                const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
                const size_t kv_off = s_off * 128;
                if (l == 0) {
                    s_bias[t] = (d_kv_logit_bias != nullptr) ? d_kv_logit_bias[slot] : 0.0f;
                }
                if constexpr (IS_INT8) {
                    int32_t pk_k = reinterpret_cast<const int32_t*>(k_i8 + kv_off)[l];
                    int32_t pk_v = reinterpret_cast<const int32_t*>(v_i8 + kv_off)[l];
                    s_k[t][l].x = static_cast<uint32_t>(pk_k);
                    s_v[t][l].x = static_cast<uint32_t>(pk_v);
                    if (l == 0) {
                        s_ks[t] = k_scale[s_off];
                        s_vs[t] = v_scale[s_off];
                    }
                } else {
                    s_k[t][l] = reinterpret_cast<const uint2*>(k_f16 + kv_off)[l];
                    s_v[t][l] = reinterpret_cast<const uint2*>(v_f16 + kv_off)[l];
                }
            } else if (l == 0) {
                s_bias[t] = 0.0f;
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_len; ++t) {
            const int k_pos = kp_base + t;
            const float kb = s_bias[t];
            const float4 k4 = IS_INT8 ? unpack_i8x4(static_cast<int32_t>(s_k[t][lane].x)) : unpack_h4(s_k[t][lane]);
            const float4 v4 = IS_INT8 ? unpack_i8x4(static_cast<int32_t>(s_v[t][lane].x)) : unpack_h4(s_v[t][lane]);
            const float ks = IS_INT8 ? s_ks[t] : 1.0f;
            const float vs = IS_INT8 ? s_vs[t] : 1.0f;

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (k_pos >= k_start_m[mi] && mg_tree_k_ok(k_pos, past_len, q_pos[mi], tree_mask[mi], d_tree_mask != nullptr)) {
                    #pragma unroll
                    for (int qi = 0; qi < 4; ++qi) {
                        float dot = q4[mi][qi].x * k4.x + q4[mi][qi].y * k4.y +
                                    q4[mi][qi].z * k4.z + q4[mi][qi].w * k4.w;
                        dot = warp_reduce_sum32(dot);
                        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * ks + kb;
                        const float new_max = fmaxf(m_max[mi][qi], score);
                        const float alpha = __expf(m_max[mi][qi] - new_max);
                        const float p = __expf(score - new_max);
                        const float p_vs = p * vs;
                        l_sum[mi][qi] = l_sum[mi][qi] * alpha + p;
                        acc[mi][qi].x = acc[mi][qi].x * alpha + p_vs * v4.x;
                        acc[mi][qi].y = acc[mi][qi].y * alpha + p_vs * v4.y;
                        acc[mi][qi].z = acc[mi][qi].z * alpha + p_vs * v4.z;
                        acc[mi][qi].w = acc[mi][qi].w * alpha + p_vs * v4.w;
                        m_max[mi][qi] = new_max;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m = m_base + wm * 2 + mi;
        if (m < M) {
            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                const int qh = kvh * 16 + wh * 4 + qi;
                const float inv_l = (l_sum[mi][qi] > 0.0f) ? (1.0f / l_sum[mi][qi]) : 0.0f;
                float4 res = make_float4(acc[mi][qi].x * inv_l, acc[mi][qi].y * inv_l,
                                         acc[mi][qi].z * inv_l, acc[mi][qi].w * inv_l);
                if constexpr (SPLIT_K) {
                    const size_t p_off = ((size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp)) * 130;
                    mg_store_f4_a8(d_partial + p_off + 4 * lane, res);
                    if (lane == 0) {
                        d_partial[p_off + 128] = m_max[mi][qi];
                        d_partial[p_off + 129] = l_sum[mi][qi];
                    }
                } else {
                    const size_t off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
                    if (gate != nullptr) {
                        const float4 g4 = reinterpret_cast<const float4*>(gate + off)[lane];
                        res.x *= 1.0f / (1.0f + __expf(-g4.x));
                        res.y *= 1.0f / (1.0f + __expf(-g4.y));
                        res.z *= 1.0f / (1.0f + __expf(-g4.z));
                        res.w *= 1.0f / (1.0f + __expf(-g4.w));
                    }
                    mg_store_attn_res4(res, out, out_bf16, out_f16, off, lane);
                }
            }
        }
    }
}

static __device__ __forceinline__ int mg_compute_active_sk(int total_tiles, int split_k, int min_tiles = 1) {
    const int mt = (min_tiles > 1) ? min_tiles : 1;
    int a = (total_tiles + mt - 1) / mt;
    if (a < 1) a = 1;
    if (a > split_k) a = split_k;
    return a;
}

static inline int mg_attn_min_tiles_per_split() {
    static const int val = []() -> int {
        const char* env = std::getenv("NEFON_ATTN_MIN_TILES");
        if (env && env[0] != '\0') {
            return std::max(1, std::min(64, std::atoi(env)));
        }
        return 1;
    }();
    return val;
}

__global__ __launch_bounds__(32)
void mg_gqa_attention_d128_m_combine_kernel(
    const float* __restrict__ d_partial,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_q_heads, int split_k,
    __half* __restrict__ out_f16 = nullptr,
    int8_t* __restrict__ out_i8 = nullptr,
    float* __restrict__ out_scale = nullptr,
    float* __restrict__ out_sum = nullptr,
    int active_mode = 0,
    int past_len_arg = 0,
    const int32_t* __restrict__ d_past_len = nullptr,
    int M_arg = 0,
    int sliding_window = 0,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    bool out_i8_per128 = false)
{
    const int m    = int(blockIdx.x);
    const int qh   = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const size_t base = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k);

    int eff_sk = split_k;
    const int amode = active_mode & 0xFF;
    const int min_tiles = (active_mode >> 8) > 0 ? (active_mode >> 8) : 1;
    if (amode == 1 || amode == 3) {
        const int past_len = d_past_len ? *d_past_len : past_len_arg;
        const int m_base = m & ~7;
        const int blk_q_max = min(M_arg - 1, m_base + 7) + past_len;
        const int blk_k_min_pos = d_tree_depth ? past_len : (past_len + m_base);
        const int blk_k_start = (sliding_window > 0 && blk_k_min_pos + 1 > sliding_window)
                                    ? (blk_k_min_pos + 1 - sliding_window) : 0;
        const int blk_k_end = blk_q_max + 1;
        const int total_tiles = (blk_k_end > blk_k_start)
            ? ((amode == 3) ? ((blk_k_end - blk_k_start + 31) >> 5) : ((blk_k_end - blk_k_start + 15) >> 4))
            : 0;
        eff_sk = mg_compute_active_sk(total_tiles, split_k, min_tiles);
    } else if (amode == 2) {
        const int past_len = d_past_len ? *d_past_len : past_len_arg;
        const int m_base = m & ~7;
        const int total_tokens = past_len + M_arg;
        const int total_full_pages = total_tokens >> 7;
        const int blk_q_max = min(M_arg - 1, m_base + 7) + past_len;
        const int quant_end = min(blk_q_max + 1, total_full_pages * hf::kvarn::KVARN_GROUP);
        const int total_tiles = (quant_end > 0) ? ((quant_end + 15) >> 4) : 0;
        eff_sk = mg_compute_active_sk(total_tiles, split_k, min_tiles);
    }

    float l_tot = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (eff_sk <= 32) {
        float m_sp = -1e30f;
        float l_sp = 0.0f;
        if (lane < eff_sk) {
            const float* p = d_partial + (base + size_t(lane)) * 130;
            l_sp = p[129];
            if (l_sp > 0.0f) m_sp = p[128];
        }
        float m_glob = m_sp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, off));
        }
        const float w_sp = (l_sp > 0.0f) ? (l_sp * __expf(m_sp - m_glob)) : 0.0f;
        l_tot = w_sp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, off);
        }
        uint32_t mask = static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, w_sp > 0.0f));
        while (mask != 0u) {
            const int sp = __ffs(int(mask)) - 1;
            mask &= (mask - 1u);
            const float w = __shfl_sync(0xFFFFFFFFu, w_sp, sp);
            const float* p = d_partial + (base + size_t(sp)) * 130;
            const float4 v = mg_load_f4_a8(p + 4 * lane);
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
    } else {
        float m_glob = -1e30f;
        for (int sp = 0; sp < eff_sk; ++sp) {
            const float* p = d_partial + (base + size_t(sp)) * 130;
            const float l_sp = p[129];
            if (l_sp > 0.0f) m_glob = fmaxf(m_glob, p[128]);
        }
        for (int sp = 0; sp < eff_sk; ++sp) {
            const float* p = d_partial + (base + size_t(sp)) * 130;
            const float l_sp = p[129];
            if (l_sp > 0.0f) {
                const float w = l_sp * __expf(p[128] - m_glob);
                const float4 v = mg_load_f4_a8(p + 4 * lane);
                acc.x += w * v.x;
                acc.y += w * v.y;
                acc.z += w * v.z;
                acc.w += w * v.w;
                l_tot += w;
            }
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 res = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
    const size_t off = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
    if (gate != nullptr) {
        const float4 g4 = reinterpret_cast<const float4*>(gate + off)[lane];
        res.x *= 1.0f / (1.0f + __expf(-g4.x));
        res.y *= 1.0f / (1.0f + __expf(-g4.y));
        res.z *= 1.0f / (1.0f + __expf(-g4.z));
        res.w *= 1.0f / (1.0f + __expf(-g4.w));
    }
    mg_store_attn_res4(res, out, out_bf16, out_f16, off, lane, out_i8, out_scale, out_sum, out_i8_per128);
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
template <bool IS_INT8, bool DIRECT_OUT = false, bool USE_F16_WMMA = true>
__global__ __launch_bounds__(256, 2)
void mg_gqa_attention_d128_gqa16_wmma_m8_kernel(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ d_partial,
    int split_k,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ gate = nullptr,
    float* __restrict__ out = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    int active_sk_en = 0)
{
    typedef short    wmma_bf16x16_t __attribute__((ext_vector_type(16)));
    typedef _Float16 wmma_f16x16_t  __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t   __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t   __attribute__((ext_vector_type(8)));
    using elem_t = typename std::conditional<USE_F16_WMMA, __half, __nv_bfloat16>::type;
    using wmma_vec_t = typename std::conditional<USE_F16_WMMA, wmma_f16x16_t, wmma_bf16x16_t>::type;

    auto cvt_f32_to_elem = [](float x) -> elem_t {
        if constexpr (USE_F16_WMMA) return __float2half(x);
        else return __float2bfloat16(x);
    };
    auto pack_f32x2_u32 = [](float a, float b) -> uint32_t {
        if constexpr (USE_F16_WMMA) {
            const __half2 h = __float22half2_rn(make_float2(a, b));
            return *reinterpret_cast<const uint32_t*>(&h);
        } else {
            const __nv_bfloat162 bf = __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
            return *reinterpret_cast<const uint32_t*>(&bf);
        }
    };
    auto wmma_mma = [](wmma_vec_t a, wmma_vec_t b, wmma_f32x8_t c) -> wmma_f32x8_t {
        if constexpr (USE_F16_WMMA) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    };

    const int m_base = int(blockIdx.x) * 8;
    const int kvh    = int(blockIdx.y);
    const int sp     = int(blockIdx.z);
    if (m_base >= M || kvh >= n_kv_heads) return;

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int blk_q_max = min(M - 1, m_base + 7) + past_len;
    const int blk_k_min_pos = d_tree_depth ? past_len : (past_len + m_base);
    const int blk_k_start = (sliding_window > 0 && blk_k_min_pos + 1 > sliding_window)
                                ? (blk_k_min_pos + 1 - sliding_window) : 0;
    const int blk_k_end = blk_q_max + 1;
    const int total_tiles = (blk_k_end > blk_k_start) ? ((blk_k_end - blk_k_start + 15) >> 4) : 0;
    const int eff_sk = active_sk_en ? mg_compute_active_sk(total_tiles, split_k) : split_k;
    if (sp >= eff_sk) return;
    const int t0 = (sp * total_tiles) / eff_sk;
    const int t1 = ((sp + 1) * total_tiles) / eff_sk;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int m    = m_base + warp;
    const bool valid_m = (m < M);

    constexpr float kScale = 0.08838834764831844f;
    wmma_u32x8_t q_vec[8];
    if (valid_m) {
        const int qh = kvh * 16 + l16;
        const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            wmma_u32x8_t qv;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f4 = reinterpret_cast<const float4*>(qp + kc * 16)[j];
                qv[j * 2 + 0] = pack_f32x2_u32(f4.x * kScale, f4.y * kScale);
                qv[j * 2 + 1] = pack_f32x2_u32(f4.z * kScale, f4.w * kScale);
            }
            q_vec[kc] = qv;
        }
    }

    const int q_pos = valid_m ? (past_len + m) : -1;
    const int q_depth_pos = valid_m ? (past_len + (d_tree_depth ? d_tree_depth[m] : m)) : -1;
    const int k_start_m = (valid_m && sliding_window > 0 && q_depth_pos + 1 > sliding_window)
                              ? (q_depth_pos + 1 - sliding_window) : 0;
    const uint32_t tree_mask_m = (valid_m && d_tree_mask) ? d_tree_mask[m] : 0u;

    float m_max[8];
    float l_sum[8];
    wmma_f32x8_t o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    struct alignas(16) VGroup {
        elem_t v[8][16];
        elem_t pad[8]; // 272 bytes = 68 banks (optimal 16B-aligned stride, eliminates 16-way s_V write conflict)
    };
    __shared__ elem_t s_K[16][136];
    __shared__ VGroup s_V[16];
    __shared__ elem_t s_P[8][16][24];

    const int8_t* k_i8  = static_cast<const int8_t*>(k_cache_v);
    const int8_t* v_i8  = static_cast<const int8_t*>(v_cache_v);
    const __half* k_f16 = static_cast<const __half*>(k_cache_v);
    const __half* v_f16 = static_cast<const __half*>(v_cache_v);

    auto load_lds_vec = [](const elem_t* p) -> wmma_vec_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_vec_t, v);
    };

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base = blk_k_start + (kt << 4);
        const int tile_len = min(16, blk_k_end - kp_base);
        const int lt = tid >> 4; // 0..15 (kv token)
        const int ld = tid & 15; // 0..15 (d chunk of 8)
        if (lt < tile_len) {
            const int slot = mg_kv_slot_index(kp_base + lt, cache_capacity, d_page_table);
            const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
            const size_t kv_off = s_off * 128 + size_t(ld) * 8;
            if constexpr (IS_INT8) {
                const float ks = k_scale[s_off];
                const float vs = v_scale[s_off];
                const int2 pk_k = *reinterpret_cast<const int2*>(k_i8 + kv_off);
                const int2 pk_v = *reinterpret_cast<const int2*>(v_i8 + kv_off);
                const float4 kf0 = unpack_i8x4(pk_k.x), kf1 = unpack_i8x4(pk_k.y);
                const float4 vf0 = unpack_i8x4(pk_v.x), vf1 = unpack_i8x4(pk_v.y);
                uint4 ku;
                ku.x = pack_f32x2_u32(kf0.x * ks, kf0.y * ks);
                ku.y = pack_f32x2_u32(kf0.z * ks, kf0.w * ks);
                ku.z = pack_f32x2_u32(kf1.x * ks, kf1.y * ks);
                ku.w = pack_f32x2_u32(kf1.z * ks, kf1.w * ks);
                *reinterpret_cast<uint4*>(&s_K[lt][ld * 8]) = ku;

                s_V[ld].v[0][lt] = cvt_f32_to_elem(vf0.x * vs);
                s_V[ld].v[1][lt] = cvt_f32_to_elem(vf0.y * vs);
                s_V[ld].v[2][lt] = cvt_f32_to_elem(vf0.z * vs);
                s_V[ld].v[3][lt] = cvt_f32_to_elem(vf0.w * vs);
                s_V[ld].v[4][lt] = cvt_f32_to_elem(vf1.x * vs);
                s_V[ld].v[5][lt] = cvt_f32_to_elem(vf1.y * vs);
                s_V[ld].v[6][lt] = cvt_f32_to_elem(vf1.z * vs);
                s_V[ld].v[7][lt] = cvt_f32_to_elem(vf1.w * vs);
            } else if constexpr (USE_F16_WMMA) {
                *reinterpret_cast<uint4*>(&s_K[lt][ld * 8]) = *reinterpret_cast<const uint4*>(k_f16 + kv_off);
                const uint4 vh = *reinterpret_cast<const uint4*>(v_f16 + kv_off);
                const __half* vh1 = reinterpret_cast<const __half*>(&vh);
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_V[ld].v[j][lt] = vh1[j];
            } else {
                const uint4 kh = *reinterpret_cast<const uint4*>(k_f16 + kv_off);
                const uint4 vh = *reinterpret_cast<const uint4*>(v_f16 + kv_off);
                const __half2* kh2 = reinterpret_cast<const __half2*>(&kh);
                const __half2* vh2 = reinterpret_cast<const __half2*>(&vh);
                uint4 ku;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(kh2[j]);
                    reinterpret_cast<uint32_t*>(&ku)[j] = pack_f32x2_u32(kf.x, kf.y);
                    const float2 vf = __half22float2(vh2[j]);
                    s_V[ld].v[j * 2 + 0][lt] = cvt_f32_to_elem(vf.x);
                    s_V[ld].v[j * 2 + 1][lt] = cvt_f32_to_elem(vf.y);
                }
                *reinterpret_cast<uint4*>(&s_K[lt][ld * 8]) = ku;
            }
        } else {
            const elem_t z = cvt_f32_to_elem(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_V[ld].v[j][lt] = z;
        }
        ::hf::nefon_lds_barrier();

        if (valid_m) {
            wmma_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const wmma_vec_t kb = load_lds_vec(&s_K[l16][kc * 16]);
                s_acc = wmma_mma(__builtin_bit_cast(wmma_vec_t, q_vec[kc]), kb, s_acc);
                if ((kc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }

            const int k_pos = kp_base + l16;
            const bool k_ok = (l16 < tile_len) & (k_pos >= k_start_m) &
                              mg_tree_k_ok(k_pos, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
            const float kb = (d_kv_logit_bias != nullptr && k_ok)
                ? d_kv_logit_bias[mg_kv_slot_index(k_pos, cache_capacity, d_page_table)]
                : 0.0f;
            float alpha_arr[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = k_ok ? (s_acc[i] + kb) : -1e30f;
                float tmax = s;
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
                const float new_max = fmaxf(m_max[i], tmax);
                const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                const float p = k_ok ? __expf(s - new_max) : 0.0f;
                float tsum = p;
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
                l_sum[i] = l_sum[i] * alpha + tsum;
                m_max[i] = new_max;
                alpha_arr[i] = alpha;
                s_P[warp][2 * i + hi][l16] = cvt_f32_to_elem(p);
            }
            __syncwarp();
            const wmma_vec_t pa = load_lds_vec(&s_P[warp][l16][0]);
            const int v_grp_off = l16 >> 3;
            const int v_row_in_grp = l16 & 7;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dc][i] *= alpha_arr[i];
                const wmma_vec_t vb = load_lds_vec(&s_V[dc * 2 + v_grp_off].v[v_row_in_grp][0]);
                o_acc[dc] = wmma_mma(pa, vb, o_acc[dc]);
                if ((dc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
        ::hf::nefon_lds_barrier();
    }

    if (valid_m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = kvh * 16 + 2 * i + hi;
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            if constexpr (DIRECT_OUT) {
                const size_t q_base = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128ULL;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int d = dc * 16 + l16;
                    float val = o_acc[dc][i] * inv_l;
                    if (gate) {
                        const float g = gate[q_base + d];
                        val *= 1.0f / (1.0f + __expf(-g));
                    }
                    if (out)      out[q_base + d]      = val;
                    if (out_bf16) out_bf16[q_base + d] = __float2bfloat16(val);
                    if (out_f16)  out_f16[q_base + d]  = __float2half(val);
                }
            } else {
                const size_t p_idx = ((size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp)) * 130;
                if (l16 == 0) {
                    d_partial[p_idx + 128] = m_max[i];
                    d_partial[p_idx + 129] = l_sum[i];
                }
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    d_partial[p_idx + dc * 16 + l16] = o_acc[dc][i] * inv_l;
                }
            }
        }
    }
}

// BN_KV=32 FP16 WMMA GQA-16 D=128 attention (27 KiB LDS -> 2 CTAs/CU).
// Processes 32 KV tokens per iteration: 2x fewer __syncthreads(), 2x fewer softmax shuffles,
// 2x fewer o_acc *= alpha rescalings, and 2x Q register reuse per K load.
template <bool DIRECT_OUT = false>
__global__ __launch_bounds__(256, 2)
void mg_gqa_attention_d128_gqa16_wmma_m8_kv32_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    float* __restrict__ d_partial,
    int split_k,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ gate = nullptr,
    float* __restrict__ out = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    int active_sk_en = 0)
{
    typedef _Float16 wmma_f16x16_t  __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t   __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t   __attribute__((ext_vector_type(8)));

    auto pack_f32x2_f16_u32 = [](float a, float b) -> uint32_t {
        const __half2 h = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    auto load_lds_vec = [](const __half* p) -> wmma_f16x16_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_f16x16_t, v);
    };

    const int m_base = int(blockIdx.x) * 8;
    const int kvh    = int(blockIdx.y);
    const int sp     = int(blockIdx.z);
    if (m_base >= M || kvh >= n_kv_heads) return;

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int blk_q_max = min(M - 1, m_base + 7) + past_len;
    const int blk_k_min_pos = d_tree_depth ? past_len : (past_len + m_base);
    const int blk_k_start = (sliding_window > 0 && blk_k_min_pos + 1 > sliding_window)
                                ? (blk_k_min_pos + 1 - sliding_window) : 0;
    const int blk_k_end = blk_q_max + 1;
    const int total_tiles = (blk_k_end > blk_k_start) ? ((blk_k_end - blk_k_start + 31) >> 5) : 0;
    const int eff_sk = active_sk_en ? mg_compute_active_sk(total_tiles, split_k, active_sk_en) : split_k;
    if (sp >= eff_sk) return;
    const int t0 = (sp * total_tiles) / eff_sk;
    const int t1 = ((sp + 1) * total_tiles) / eff_sk;
    const int cap_mask = (cache_capacity > 0 && (cache_capacity & (cache_capacity - 1)) == 0)
                             ? (cache_capacity - 1) : -1;
    auto fast_kv_slot = [&](int t) -> int {
        if (d_page_table != nullptr) {
            return d_page_table[t >> MG_KV_PAGE_SHIFT] * MG_KV_PAGE_SIZE + (t & MG_KV_PAGE_MASK);
        }
        if (cap_mask >= 0) return t & cap_mask;
        return (t >= cache_capacity) ? (t % cache_capacity) : t;
    };

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int m    = m_base + warp;
    const bool valid_m = (m < M);

    constexpr float kScale = 0.08838834764831844f;
    wmma_u32x8_t q_vec[8];
    if (valid_m) {
        const int qh = kvh * 16 + l16;
        const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            wmma_u32x8_t qv;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f4 = reinterpret_cast<const float4*>(qp + kc * 16)[j];
                qv[j * 2 + 0] = pack_f32x2_f16_u32(f4.x * kScale, f4.y * kScale);
                qv[j * 2 + 1] = pack_f32x2_f16_u32(f4.z * kScale, f4.w * kScale);
            }
            q_vec[kc] = qv;
        }
    }

    const int q_pos = valid_m ? (past_len + m) : -1;
    const int q_depth_pos = valid_m ? (past_len + (d_tree_depth ? d_tree_depth[m] : m)) : -1;
    const int k_start_m = (valid_m && sliding_window > 0 && q_depth_pos + 1 > sliding_window)
                              ? (q_depth_pos + 1 - sliding_window) : 0;
    const uint32_t tree_mask_m = (valid_m && d_tree_mask) ? d_tree_mask[m] : 0u;

    float m_max[8];
    float l_sum[8];
    wmma_f32x8_t o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    struct alignas(16) VGroup16 {
        __half v[8][16];
        __half pad[8]; // 272 bytes = 68 banks (optimal 16B-aligned stride)
    };
    __shared__ __half s_K[32][136];       // 8,704 B
    __shared__ VGroup16 s_V[2][16];       // 8,704 B
    __shared__ __half s_P[8][16][40];     // 10,240 B
    __shared__ float  s_bias[32];         //    128 B (total 27,776 B <= 32 KiB -> 2 CTAs/CU)

    const int lt = tid >> 4; // 0..15
    const int ld = tid & 15; // 0..15

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base = blk_k_start + (kt << 5);
        const int tile_len = min(32, blk_k_end - kp_base);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kv_i = h * 16 + lt;
            if (kv_i < tile_len) {
                const int slot = fast_kv_slot(kp_base + kv_i);
                if (ld == 0) s_bias[kv_i] = (d_kv_logit_bias != nullptr) ? d_kv_logit_bias[slot] : 0.0f;
                const size_t off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128 + size_t(ld) * 8;
                *reinterpret_cast<uint4*>(&s_K[kv_i][ld * 8]) = *reinterpret_cast<const uint4*>(k_f16 + off);
                const uint4 vu = *reinterpret_cast<const uint4*>(v_f16 + off);
                const __half* vh = reinterpret_cast<const __half*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_V[h][ld].v[j][lt] = vh[j];
            } else {
                if (ld == 0) s_bias[kv_i] = 0.0f;
                const __half z = __float2half(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_V[h][ld].v[j][lt] = z;
            }
        }
        ::hf::nefon_lds_barrier();

        if (valid_m) {
            wmma_f32x8_t s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_f32x8_t s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const wmma_f16x16_t qa = __builtin_bit_cast(wmma_f16x16_t, q_vec[kc]);
                s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, load_lds_vec(&s_K[l16][kc * 16]), s_acc0);
                __builtin_amdgcn_sched_barrier(0);
                s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, load_lds_vec(&s_K[16 + l16][kc * 16]), s_acc1);
                __builtin_amdgcn_sched_barrier(0);
            }

            const int k_pos0 = kp_base + l16;
            const int k_pos1 = kp_base + 16 + l16;
            const bool k_ok0 = (l16 < tile_len) & (k_pos0 >= k_start_m) &
                               mg_tree_k_ok(k_pos0, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
            const bool k_ok1 = (16 + l16 < tile_len) & (k_pos1 >= k_start_m) &
                               mg_tree_k_ok(k_pos1, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
            const float kb0 = s_bias[l16];
            const float kb1 = s_bias[16 + l16];

            float alpha_arr[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s0 = k_ok0 ? (s_acc0[i] + kb0) : -1e30f;
                const float s1 = k_ok1 ? (s_acc1[i] + kb1) : -1e30f;
                float tmax = fmaxf(s0, s1);
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
                const float new_max = fmaxf(m_max[i], tmax);
                const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                const float p0 = k_ok0 ? __expf(s0 - new_max) : 0.0f;
                const float p1 = k_ok1 ? __expf(s1 - new_max) : 0.0f;
                float tsum = p0 + p1;
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
                l_sum[i] = l_sum[i] * alpha + tsum;
                m_max[i] = new_max;
                alpha_arr[i] = alpha;
                s_P[warp][2 * i + hi][l16]      = __float2half(p0);
                s_P[warp][2 * i + hi][16 + l16] = __float2half(p1);
            }
            __syncwarp();
            const int v_grp_off = l16 >> 3;
            const int v_row_in_grp = l16 & 7;
            {
                const wmma_f16x16_t pa0 = load_lds_vec(&s_P[warp][l16][0]);
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[dc][i] *= alpha_arr[i];
                    const wmma_f16x16_t vb0 = load_lds_vec(&s_V[0][dc * 2 + v_grp_off].v[v_row_in_grp][0]);
                    o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, vb0, o_acc[dc]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            {
                const wmma_f16x16_t pa1 = load_lds_vec(&s_P[warp][l16][16]);
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const wmma_f16x16_t vb1 = load_lds_vec(&s_V[1][dc * 2 + v_grp_off].v[v_row_in_grp][0]);
                    o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, vb1, o_acc[dc]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        ::hf::nefon_lds_barrier();
    }

    if (valid_m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = kvh * 16 + 2 * i + hi;
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            if constexpr (DIRECT_OUT) {
                const size_t q_base = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128ULL;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int d = dc * 16 + l16;
                    float val = o_acc[dc][i] * inv_l;
                    if (gate) {
                        const float g = gate[q_base + d];
                        val *= 1.0f / (1.0f + __expf(-g));
                    }
                    if (out)      out[q_base + d]      = val;
                    if (out_bf16) out_bf16[q_base + d] = __float2bfloat16(val);
                    if (out_f16)  out_f16[q_base + d]  = __float2half(val);
                }
            } else {
                const size_t p_idx = ((size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp)) * 130;
                if (l16 == 0) {
                    d_partial[p_idx + 128] = m_max[i];
                    d_partial[p_idx + 129] = l_sum[i];
                }
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    d_partial[p_idx + dc * 16 + l16] = o_acc[dc][i] * inv_l;
                }
            }
        }
    }
}

template <int V_BITS, bool DIRECT_OUT = false, bool USE_F16_WMMA = true>
__global__ __launch_bounds__(256, 2)
void mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const __half* __restrict__ k_tail,
    const __half* __restrict__ v_tail,
    const int32_t* __restrict__ d_page_table,
    float* __restrict__ d_partial,
    int split_k,
    int past_len_arg,
    const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const float* __restrict__ gate = nullptr,
    float* __restrict__ out = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    int active_sk_en = 0,
    const float* __restrict__ d_ff_k = nullptr,
    const float* __restrict__ d_ff_v = nullptr,
    const float* __restrict__ d_ff_bias = nullptr)
{
    typedef short    wmma_bf16x16_t __attribute__((ext_vector_type(16)));
    typedef _Float16 wmma_f16x16_t  __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t   __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t   __attribute__((ext_vector_type(8)));
    using elem_t = typename std::conditional<USE_F16_WMMA, __half, __nv_bfloat16>::type;
    using wmma_vec_t = typename std::conditional<USE_F16_WMMA, wmma_f16x16_t, wmma_bf16x16_t>::type;

    auto cvt_f32_to_elem = [](float x) -> elem_t {
        if constexpr (USE_F16_WMMA) return __float2half(x);
        else return __float2bfloat16(x);
    };
    auto pack_f32x2_u32 = [](float a, float b) -> uint32_t {
        if constexpr (USE_F16_WMMA) {
            const __half2 h = __float22half2_rn(make_float2(a, b));
            return *reinterpret_cast<const uint32_t*>(&h);
        } else {
            const __nv_bfloat162 bf = __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
            return *reinterpret_cast<const uint32_t*>(&bf);
        }
    };
    auto wmma_mma = [](wmma_vec_t a, wmma_vec_t b, wmma_f32x8_t c) -> wmma_f32x8_t {
        if constexpr (USE_F16_WMMA) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    };

    constexpr int D = 128;
    constexpr int G = hf::kvarn::KVARN_GROUP;
    constexpr hf::kvarn::KVarNTileLayout L = hf::kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int m_base = int(blockIdx.x) * 8;
    const int kvh    = int(blockIdx.y);
    const int sp     = int(blockIdx.z);
    if (m_base >= M || kvh >= n_kv_heads) return;

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int total_tokens = past_len + M;
    const int total_full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;
    const int blk_q_max = min(M - 1, m_base + 7) + past_len;
    const int quant_end = min(blk_q_max + 1, total_full_pages * G);
    const int total_tiles = (quant_end > 0) ? ((quant_end + 15) >> 4) : 0;
    const int eff_sk = active_sk_en ? mg_compute_active_sk(total_tiles, split_k) : split_k;
    if (sp >= eff_sk) return;
    const int t0 = (sp * total_tiles) / eff_sk;
    const int t1 = ((sp + 1) * total_tiles) / eff_sk;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int m    = m_base + warp;
    const bool valid_m = (m < M);

    constexpr float kScale = 0.08838834764831844f;

    struct alignas(16) VGroup {
        elem_t v[8][16];
        elem_t pad[8];
    };
    union SharedUnion {
        struct {
            elem_t s_K[16][136];
            VGroup s_V[16];
            elem_t s_P[8][16][24];
            __half s_ksc[128];
            __half s_kzp[128];
            __half s_vsc[128];
            float  s_bias[16];
        } attn;
        elem_t s_Q_tmp[4][16][136];
        float  s_O_m[2][16][132];
    };
    __shared__ SharedUnion smem;

    auto load_lds_vec = [](const elem_t* p) -> wmma_vec_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_vec_t, v);
    };

    const int q_pos = valid_m ? (past_len + m) : -1;
    const uint32_t tree_mask_m = (valid_m && d_tree_mask) ? d_tree_mask[m] : 0u;
    float m_max[8];
    float l_sum[8];
    wmma_f32x8_t o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    wmma_u32x8_t q_vec[8];
    if (t0 < t1) {
        // Each warp runs FWHT on its own token's 16 heads (2 passes of 4 warps -> 2 barriers vs 16).
        // Keep outer pass/hr loops rolled (#pragma unroll 1) to avoid 32x FWHT code bloat & VGPR spikes.
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if ((warp >> 2) == pass && valid_m) {
                const int slot_w = warp & 3;
                #pragma unroll 1
                for (int hr = 0; hr < 16; ++hr) {
                    const int qh = kvh * 16 + hr;
                    const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
                    float qr[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qr[i] = qp[lane * 4 + i] * kScale;
                    hf::kvarn::fwht_warp<D>(qr, lane);
                    const uint32_t u0 = pack_f32x2_u32(qr[0], qr[1]);
                    const uint32_t u1 = pack_f32x2_u32(qr[2], qr[3]);
                    *reinterpret_cast<uint2*>(&smem.s_Q_tmp[slot_w][hr][lane * 4]) = make_uint2(u0, u1);
                }
                __syncwarp();
                #pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const uint4 a = *reinterpret_cast<const uint4*>(&smem.s_Q_tmp[slot_w][l16][kc * 16]);
                    const uint4 b = *(reinterpret_cast<const uint4*>(&smem.s_Q_tmp[slot_w][l16][kc * 16]) + 1);
                    q_vec[kc] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                }
            }
            ::hf::nefon_lds_barrier();
        }
    }

    const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;

    // Cache KVarN per-page column scales & zero points in LDS (768 B, 0 VGPRs) across the 8 tiles/page.
    int cached_p = -1;
    const uint8_t* cached_tbase = nullptr;

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base = kt << 4;
        const int tile_len = min(16, quant_end - kp_base);
        const int p = kp_base >> 7;
        const int g_base = kp_base & 127;

        const int lt = tid >> 4; // 0..15 (kv token)
        const int ld = tid & 15; // 0..15 (d chunk of 8)
        if (p != cached_p) {
            cached_p = p;
            const int pid = d_page_table[p];
            cached_tbase = kvarn_tiles + size_t(pid) * tile_stride + size_t(kvh) * tile_bytes;
            if (lt == 0) {
                *reinterpret_cast<uint4*>(&smem.attn.s_ksc[ld * 8]) =
                    *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(cached_tbase + L.k_s_col_off) + ld * 8);
                *reinterpret_cast<uint4*>(&smem.attn.s_kzp[ld * 8]) =
                    *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(cached_tbase + L.k_zp_off) + ld * 8);
                *reinterpret_cast<uint4*>(&smem.attn.s_vsc[ld * 8]) =
                    *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(cached_tbase + L.v_s_col_off) + ld * 8);
            }
            ::hf::nefon_lds_barrier();
        }
        const uint8_t* tbase = cached_tbase;
        if (lt < tile_len) {
            const int g = g_base + lt;
            if (ld == 0) {
                smem.attn.s_bias[lt] = (d_kv_logit_bias != nullptr)
                    ? d_kv_logit_bias[(d_page_table[p] << 7) + g] : 0.0f;
            }
            const float ksr = __half2float(reinterpret_cast<const __half*>(tbase + L.k_s_row_off)[g]);
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(tbase + L.k_packed_off + size_t(g) * L.k_row_bytes + ld * 4);
            const uint4 ksc_u = *reinterpret_cast<const uint4*>(&smem.attn.s_ksc[ld * 8]);
            const uint4 kzp_u = *reinterpret_cast<const uint4*>(&smem.attn.s_kzp[ld * 8]);
            const __half2* ksc2 = reinterpret_cast<const __half2*>(&ksc_u);
            const __half2* kzp2 = reinterpret_cast<const __half2*>(&kzp_u);
            uint4 ku;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sc = __half22float2(ksc2[j]);
                const float2 zp = __half22float2(kzp2[j]);
                const float k0 = (float((kp >> (j * 8 + 0)) & 0xFu) * sc.x + zp.x) * ksr;
                const float k1 = (float((kp >> (j * 8 + 4)) & 0xFu) * sc.y + zp.y) * ksr;
                reinterpret_cast<uint32_t*>(&ku)[j] = pack_f32x2_u32(k0, k1);
            }
            *reinterpret_cast<uint4*>(&smem.attn.s_K[lt][ld * 8]) = ku;
            // End K-dequant temporaries before starting V-dequant so both never overlap in VGPRs.
            __builtin_amdgcn_sched_barrier(0);

            const float vsr = __half2float(reinterpret_cast<const __half*>(tbase + L.v_s_row_off)[g]);
            const float vzp = __half2float(reinterpret_cast<const __half*>(tbase + L.v_zp_off)[g]);
            const uint4 vsc_u = *reinterpret_cast<const uint4*>(&smem.attn.s_vsc[ld * 8]);
            const __half2* vsc2 = reinterpret_cast<const __half2*>(&vsc_u);
            if constexpr (V_BITS == 2) {
                const uint16_t vp = *reinterpret_cast<const uint16_t*>(tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + ld * 2);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 sc = __half22float2(vsc2[j]);
                    smem.attn.s_V[ld].v[j * 2 + 0][lt] = cvt_f32_to_elem((float((vp >> (j * 4 + 0)) & 0x3u) * vsr + vzp) * sc.x);
                    smem.attn.s_V[ld].v[j * 2 + 1][lt] = cvt_f32_to_elem((float((vp >> (j * 4 + 2)) & 0x3u) * vsr + vzp) * sc.y);
                }
            } else {
                const uint32_t vp = *reinterpret_cast<const uint32_t*>(tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + ld * 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 sc = __half22float2(vsc2[j]);
                    smem.attn.s_V[ld].v[j * 2 + 0][lt] = cvt_f32_to_elem((float((vp >> (j * 8 + 0)) & 0xFu) * vsr + vzp) * sc.x);
                    smem.attn.s_V[ld].v[j * 2 + 1][lt] = cvt_f32_to_elem((float((vp >> (j * 8 + 4)) & 0xFu) * vsr + vzp) * sc.y);
                }
            }
        } else {
            const elem_t z = cvt_f32_to_elem(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem.attn.s_V[ld].v[j][lt] = z;
        }
        ::hf::nefon_lds_barrier();

        if (valid_m) {
            wmma_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const wmma_vec_t kb = load_lds_vec(&smem.attn.s_K[l16][kc * 16]);
                s_acc = wmma_mma(__builtin_bit_cast(wmma_vec_t, q_vec[kc]), kb, s_acc);
                if ((kc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            const int k_pos = kp_base + l16;
            const bool k_ok = (l16 < tile_len) & mg_tree_k_ok(k_pos, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
            const float kb = smem.attn.s_bias[l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = k_ok ? (s_acc[i] + kb) : -1e30f;
                float tmax = s;
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
                const float new_max = fmaxf(m_max[i], tmax);
                const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                const float p_val = k_ok ? __expf(s - new_max) : 0.0f;
                float tsum = p_val;
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
                l_sum[i] = l_sum[i] * alpha + tsum;
                m_max[i] = new_max;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) o_acc[dc][i] *= alpha;
                smem.attn.s_P[warp][2 * i + hi][l16] = cvt_f32_to_elem(p_val);
            }
            __syncwarp();
            const wmma_vec_t pa = load_lds_vec(&smem.attn.s_P[warp][l16][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const wmma_vec_t vb = load_lds_vec(&smem.attn.s_V[dc * 2 + (l16 >> 3)].v[l16 & 7][0]);
                o_acc[dc] = wmma_mma(pa, vb, o_acc[dc]);
                if ((dc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
        ::hf::nefon_lds_barrier();
    }

    // Inverse-FWHT o_acc from Hadamard space to unrotated space (4 passes of 2 warps -> 4 barriers vs 16).
    if (t0 < t1) {
        #pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            if ((warp >> 1) == pass && valid_m) {
                const int slot_w = warp & 1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hr = 2 * i + hi;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) smem.s_O_m[slot_w][hr][dc * 16 + l16] = o_acc[dc][i];
                }
                __syncwarp();
                #pragma unroll 1
                for (int hr = 0; hr < 16; ++hr) {
                    float ov[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) ov[i] = smem.s_O_m[slot_w][hr][lane * 4 + i];
                    hf::kvarn::fwht_warp<D>(ov, lane);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) smem.s_O_m[slot_w][hr][lane * 4 + i] = ov[i];
                }
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hr = 2 * i + hi;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) o_acc[dc][i] = smem.s_O_m[slot_w][hr][dc * 16 + l16];
                }
            }
            ::hf::nefon_lds_barrier();
        }
    }

    if (sp == 0 && tail_tokens > 0 && blk_q_max >= total_full_pages * G) {
        if (valid_m) {
            const int qh = kvh * 16 + l16;
            const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128;
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                wmma_u32x8_t qv;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 f4 = reinterpret_cast<const float4*>(qp + kc * 16)[j];
                    qv[j * 2 + 0] = pack_f32x2_u32(f4.x * kScale, f4.y * kScale);
                    qv[j * 2 + 1] = pack_f32x2_u32(f4.z * kScale, f4.w * kScale);
                }
                q_vec[kc] = qv;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        const int tail_base = total_full_pages * G;
        const int n_tail_tiles = (tail_tokens + 15) >> 4;
        const int kvd = n_kv_heads * D;
        for (int tt = 0; tt < n_tail_tiles; ++tt) {
            const int g0 = tt << 4;
            const int tile_len = min(16, tail_tokens - g0);
            const int lt = tid >> 4;
            const int ld = tid & 15;
            if (lt < tile_len) {
                const size_t kv_off = size_t(g0 + lt) * size_t(kvd) + size_t(kvh) * 128 + size_t(ld) * 8;
                if constexpr (USE_F16_WMMA) {
                    *reinterpret_cast<uint4*>(&smem.attn.s_K[lt][ld * 8]) = *reinterpret_cast<const uint4*>(k_tail + kv_off);
                    const uint4 vh = *reinterpret_cast<const uint4*>(v_tail + kv_off);
                    const __half* vh1 = reinterpret_cast<const __half*>(&vh);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smem.attn.s_V[ld].v[j][lt] = vh1[j];
                } else {
                    const uint4 kh = *reinterpret_cast<const uint4*>(k_tail + kv_off);
                    const uint4 vh = *reinterpret_cast<const uint4*>(v_tail + kv_off);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kh);
                    const __half2* vh2 = reinterpret_cast<const __half2*>(&vh);
                    uint4 ku;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf = __half22float2(kh2[j]);
                        reinterpret_cast<uint32_t*>(&ku)[j] = pack_f32x2_u32(kf.x, kf.y);
                        const float2 vf = __half22float2(vh2[j]);
                        smem.attn.s_V[ld].v[j * 2 + 0][lt] = cvt_f32_to_elem(vf.x);
                        smem.attn.s_V[ld].v[j * 2 + 1][lt] = cvt_f32_to_elem(vf.y);
                    }
                    *reinterpret_cast<uint4*>(&smem.attn.s_K[lt][ld * 8]) = ku;
                }
            } else {
                const elem_t z = cvt_f32_to_elem(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) smem.attn.s_V[ld].v[j][lt] = z;
            }
            ::hf::nefon_lds_barrier();
            if (valid_m) {
                wmma_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const wmma_vec_t kb = load_lds_vec(&smem.attn.s_K[l16][kc * 16]);
                    s_acc = wmma_mma(__builtin_bit_cast(wmma_vec_t, q_vec[kc]), kb, s_acc);
                    if ((kc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
                const int k_pos = tail_base + g0 + l16;
                const bool k_ok = (l16 < tile_len) && mg_tree_k_ok(k_pos, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s = k_ok ? s_acc[i] : -1e30f;
                    float tmax = s;
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
                    const float new_max = fmaxf(m_max[i], tmax);
                    const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                    const float p_val = k_ok ? __expf(s - new_max) : 0.0f;
                    float tsum = p_val;
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
                    tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
                    l_sum[i] = l_sum[i] * alpha + tsum;
                    m_max[i] = new_max;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) o_acc[dc][i] *= alpha;
                    smem.attn.s_P[warp][2 * i + hi][l16] = cvt_f32_to_elem(p_val);
                }
                __syncwarp();
                const wmma_vec_t pa = load_lds_vec(&smem.attn.s_P[warp][l16][0]);
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const wmma_vec_t vb = load_lds_vec(&smem.attn.s_V[dc * 2 + (l16 >> 3)].v[l16 & 7][0]);
                    o_acc[dc] = wmma_mma(pa, vb, o_acc[dc]);
                    if ((dc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            ::hf::nefon_lds_barrier();
        }
    }

    if (sp == 0 && valid_m && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr) {
        const float ff_bias = *d_ff_bias;
        if (ff_bias > -1e20f) {
            const float* ffk = d_ff_k + size_t(kvh) * 128ULL;
            const float* ffv = d_ff_v + size_t(kvh) * 128ULL;
            float ffk_r[8], ffv_r[8];
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + l16;
                ffk_r[dc] = ffk[d];
                ffv_r[dc] = ffv[d];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qh = kvh * 16 + 2 * i + hi;
                const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128ULL;
                float kd = 0.0f;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    kd += qp[dc * 16 + l16] * kScale * ffk_r[dc];
                }
                kd += __shfl_xor_sync(0xFFFFFFFFu, kd, 1);
                kd += __shfl_xor_sync(0xFFFFFFFFu, kd, 2);
                kd += __shfl_xor_sync(0xFFFFFFFFu, kd, 4);
                kd += __shfl_xor_sync(0xFFFFFFFFu, kd, 8);
                kd += ff_bias;
                const float new_max = fmaxf(m_max[i], kd);
                const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                const float prob = __expf(kd - new_max);
                l_sum[i] = l_sum[i] * alpha + prob;
                m_max[i] = new_max;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    o_acc[dc][i] = o_acc[dc][i] * alpha + prob * ffv_r[dc];
                }
            }
        }
    }

    if (valid_m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = kvh * 16 + 2 * i + hi;
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            if constexpr (DIRECT_OUT) {
                const size_t q_base = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * 128ULL;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    const int d = dc * 16 + l16;
                    float val = o_acc[dc][i] * inv_l;
                    if (gate) {
                        const float g = gate[q_base + d];
                        val *= 1.0f / (1.0f + __expf(-g));
                    }
                    if (out)      out[q_base + d]      = val;
                    if (out_bf16) out_bf16[q_base + d] = __float2bfloat16(val);
                    if (out_f16)  out_f16[q_base + d]  = __float2half(val);
                }
            } else {
                const size_t p_idx = ((size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp)) * 130;
                if (l16 == 0) {
                    d_partial[p_idx + 128] = m_max[i];
                    d_partial[p_idx + 129] = l_sum[i];
                }
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) {
                    d_partial[p_idx + dc * 16 + l16] = o_acc[dc][i] * inv_l;
                }
            }
        }
    }
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ uint32_t mg_pack_f32x2_f16_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

static inline bool mg_cuda_has_sm80() {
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

// NVIDIA sm_80+ (Ampere/Ada/Blackwell) Tensor Core KV32 FlashAttention-2 for GQA-16, D=128.
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix.sync.aligned.m8n8.x2.trans.
// 8 warps/CTA -> 8 Q tokens x 16 Q heads per warp, 32 KV tokens per iteration:
//   - Zero V transpose on SMEM load (ldmatrix .trans handles transpose in hardware)
//   - Zero s_P SMEM (P probabilities pack directly register-to-register from Q@K^T output!)
//   - Total SMEM = 17.1 KiB (high occupancy on sm_80/86/89/90/120)
//   - 2-shuffle online softmax per 32 keys (tig = 0..3 within gid)
template <bool DIRECT_OUT = false>
__global__ __launch_bounds__(256, 2)
void mg_gqa_attention_d128_gqa16_cuda_mma_m8_kv32_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    float* __restrict__ d_partial,
    int split_k,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_page_table = nullptr,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr,
    const float* __restrict__ gate = nullptr,
    float* __restrict__ out = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    int active_sk_en = 0)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int m_base = int(blockIdx.x) * 8;
    const int kvh    = int(blockIdx.y);
    const int sp     = int(blockIdx.z);
    if (m_base >= M || kvh >= n_kv_heads) return;

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int blk_q_max = min(M - 1, m_base + 7) + past_len;
    const int blk_k_min_pos = d_tree_depth ? past_len : (past_len + m_base);
    const int blk_k_start = (sliding_window > 0 && blk_k_min_pos + 1 > sliding_window)
                                ? (blk_k_min_pos + 1 - sliding_window) : 0;
    const int blk_k_end = blk_q_max + 1;
    const int total_tiles = (blk_k_end > blk_k_start) ? ((blk_k_end - blk_k_start + 31) >> 5) : 0;
    const int eff_sk = active_sk_en ? mg_compute_active_sk(total_tiles, split_k, active_sk_en) : split_k;
    if (sp >= eff_sk) return;
    const int t0 = (sp * total_tiles) / eff_sk;
    const int t1 = ((sp + 1) * total_tiles) / eff_sk;

    const int cap_mask = (cache_capacity > 0 && (cache_capacity & (cache_capacity - 1)) == 0)
                             ? (cache_capacity - 1) : -1;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> Q token index in block
    const int lane = tid & 31;   // 0..31
    const int gid  = lane >> 2;  // 0..7  -> Q heads {gid, gid+8}
    const int tig  = lane & 3;   // 0..3  -> pair index within 8-wide tile
    const int m    = m_base + warp;
    const bool valid_m = (m < M);

    constexpr float kScale = 0.08838834764831844f;
    uint32_t q_frag[8][4];
    if (valid_m) {
        const float* qp0 = q + (size_t(m) * size_t(n_q_heads) + size_t(kvh * 16 + gid)) * 128ULL;
        const float* qp1 = q + (size_t(m) * size_t(n_q_heads) + size_t(kvh * 16 + gid + 8)) * 128ULL;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            const float2 f00 = *reinterpret_cast<const float2*>(qp0 + d0);
            const float2 f10 = *reinterpret_cast<const float2*>(qp1 + d0);
            const float2 f01 = *reinterpret_cast<const float2*>(qp0 + d1);
            const float2 f11 = *reinterpret_cast<const float2*>(qp1 + d1);
            q_frag[kc][0] = mg_pack_f32x2_f16_u32(f00.x * kScale, f00.y * kScale);
            q_frag[kc][1] = mg_pack_f32x2_f16_u32(f10.x * kScale, f10.y * kScale);
            q_frag[kc][2] = mg_pack_f32x2_f16_u32(f01.x * kScale, f01.y * kScale);
            q_frag[kc][3] = mg_pack_f32x2_f16_u32(f11.x * kScale, f11.y * kScale);
        }
    }

    const int q_pos = valid_m ? (past_len + m) : -1;
    const int q_depth_pos = valid_m ? (past_len + (d_tree_depth ? d_tree_depth[m] : m)) : -1;
    const int k_start_m = (valid_m && sliding_window > 0 && q_depth_pos + 1 > sliding_window)
                              ? (q_depth_pos + 1 - sliding_window) : 0;
    const uint32_t tree_mask_m = (valid_m && d_tree_mask) ? d_tree_mask[m] : 0u;

    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }

    // 136 halfs/row = 272 B (16-byte aligned for ldmatrix at every dn*8, bank-conflict-free)
    alignas(16) __shared__ __half s_K[32][136]; // 8,704 B
    alignas(16) __shared__ __half s_V[32][136]; // 8,704 B
    __shared__ float              s_bias[32];   //   128 B (total 17,536 B = 17.1 KiB)

    const int lt = tid >> 4; // 0..15
    const int ld = tid & 15; // 0..15 (16 x 8 halfs = 128)
    const int ldm_row = lane & 15;

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base = blk_k_start + (kt << 5);
        const int tile_len = min(32, blk_k_end - kp_base);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kv_i = h * 16 + lt;
            if (kv_i < tile_len) {
                const int slot = mg_kv_slot_fast(kp_base + kv_i, cache_capacity, cap_mask, d_page_table);
                if (ld == 0) s_bias[kv_i] = (d_kv_logit_bias != nullptr) ? d_kv_logit_bias[slot] : 0.0f;
                const size_t off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL + size_t(ld) * 8ULL;
                *reinterpret_cast<uint4*>(&s_K[kv_i][ld * 8]) = *reinterpret_cast<const uint4*>(k_f16 + off);
                *reinterpret_cast<uint4*>(&s_V[kv_i][ld * 8]) = *reinterpret_cast<const uint4*>(v_f16 + off);
            } else {
                if (ld == 0) s_bias[kv_i] = 0.0f;
                *reinterpret_cast<uint4*>(&s_K[kv_i][ld * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_V[kv_i][ld * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (valid_m) {
            // 1. Q[16, 128] @ K[32, 128]^T -> s_acc[4][4]
            float s_acc[4][4];
            #pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                s_acc[kn][0] = 0.0f; s_acc[kn][1] = 0.0f;
                s_acc[kn][2] = 0.0f; s_acc[kn][3] = 0.0f;
            }
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const uint32_t qa0 = q_frag[kc][0];
                const uint32_t qa1 = q_frag[kc][1];
                const uint32_t qa2 = q_frag[kc][2];
                const uint32_t qa3 = q_frag[kc][3];
                const int kcol = kc * 16 + tig * 2;
                #pragma unroll
                for (int kn = 0; kn < 4; ++kn) {
                    const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&s_K[kn * 8 + gid][kcol]);
                    const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&s_K[kn * 8 + gid][kcol + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(s_acc[kn][0]), "+f"(s_acc[kn][1]), "+f"(s_acc[kn][2]), "+f"(s_acc[kn][3])
                        : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb0), "r"(kb1));
                }
            }

            // 2. Online softmax over all 32 keys for heads {gid, gid+8} (only 2 shuffles!)
            float tmax0 = -1e30f;
            float tmax1 = -1e30f;
            bool ok_a[4], ok_b[4];
            #pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                const int ki_a = kn * 8 + tig * 2;
                const int ki_b = ki_a + 1;
                const int kp_a = kp_base + ki_a;
                const int kp_b = kp_base + ki_b;
                ok_a[kn] = (ki_a < tile_len) & (kp_a >= k_start_m) &
                           mg_tree_k_ok(kp_a, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
                ok_b[kn] = (ki_b < tile_len) & (kp_b >= k_start_m) &
                           mg_tree_k_ok(kp_b, past_len, q_pos, tree_mask_m, d_tree_mask != nullptr);
                const float kb_a = s_bias[ki_a];
                const float kb_b = s_bias[ki_b];
                s_acc[kn][0] = ok_a[kn] ? (s_acc[kn][0] + kb_a) : -1e30f;
                s_acc[kn][1] = ok_b[kn] ? (s_acc[kn][1] + kb_b) : -1e30f;
                s_acc[kn][2] = ok_a[kn] ? (s_acc[kn][2] + kb_a) : -1e30f;
                s_acc[kn][3] = ok_b[kn] ? (s_acc[kn][3] + kb_b) : -1e30f;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[kn][0], s_acc[kn][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[kn][2], s_acc[kn][3]));
            }
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

            const float new_max0 = fmaxf(m_max0, tmax0);
            const float new_max1 = fmaxf(m_max1, tmax1);
            const float alpha0 = (m_max0 > -1e20f) ? __expf(m_max0 - new_max0) : 0.0f;
            const float alpha1 = (m_max1 > -1e20f) ? __expf(m_max1 - new_max1) : 0.0f;

            float p0[4][2], p1[4][2];
            float tsum0 = 0.0f, tsum1 = 0.0f;
            #pragma unroll
            for (int kn = 0; kn < 4; ++kn) {
                p0[kn][0] = ok_a[kn] ? __expf(s_acc[kn][0] - new_max0) : 0.0f;
                p0[kn][1] = ok_b[kn] ? __expf(s_acc[kn][1] - new_max0) : 0.0f;
                p1[kn][0] = ok_a[kn] ? __expf(s_acc[kn][2] - new_max1) : 0.0f;
                p1[kn][1] = ok_b[kn] ? __expf(s_acc[kn][3] - new_max1) : 0.0f;
                tsum0 += p0[kn][0] + p0[kn][1];
                tsum1 += p1[kn][0] + p1[kn][1];
            }
            tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
            tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
            tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
            tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);

            l_sum0 = l_sum0 * alpha0 + tsum0;
            l_sum1 = l_sum1 * alpha1 + tsum1;
            m_max0 = new_max0;
            m_max1 = new_max1;

            // 3. Pack P[16, 32] register-to-register (zero s_P SMEM!)
            const uint32_t pa_lo0 = mg_pack_f32x2_f16_u32(p0[0][0], p0[0][1]);
            const uint32_t pa_lo1 = mg_pack_f32x2_f16_u32(p1[0][0], p1[0][1]);
            const uint32_t pa_lo2 = mg_pack_f32x2_f16_u32(p0[1][0], p0[1][1]);
            const uint32_t pa_lo3 = mg_pack_f32x2_f16_u32(p1[1][0], p1[1][1]);

            const uint32_t pa_hi0 = mg_pack_f32x2_f16_u32(p0[2][0], p0[2][1]);
            const uint32_t pa_hi1 = mg_pack_f32x2_f16_u32(p1[2][0], p1[2][1]);
            const uint32_t pa_hi2 = mg_pack_f32x2_f16_u32(p0[3][0], p0[3][1]);
            const uint32_t pa_hi3 = mg_pack_f32x2_f16_u32(p1[3][0], p1[3][1]);

            // 4. Rescale o_acc once per 32 keys & accumulate P[16,32] @ V[32,128]
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o_acc[dn][0] *= alpha0;
                o_acc[dn][1] *= alpha0;
                o_acc[dn][2] *= alpha1;
                o_acc[dn][3] *= alpha1;

                uint32_t vb0, vb1;
                const uint32_t addr0 = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_V[ldm_row][dn * 8]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(vb0), "=r"(vb1)
                    : "r"(addr0));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[dn][0]), "+f"(o_acc[dn][1]), "+f"(o_acc[dn][2]), "+f"(o_acc[dn][3])
                    : "r"(pa_lo0), "r"(pa_lo1), "r"(pa_lo2), "r"(pa_lo3), "r"(vb0), "r"(vb1));

                const uint32_t addr1 = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_V[16 + ldm_row][dn * 8]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(vb0), "=r"(vb1)
                    : "r"(addr1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[dn][0]), "+f"(o_acc[dn][1]), "+f"(o_acc[dn][2]), "+f"(o_acc[dn][3])
                    : "r"(pa_hi0), "r"(pa_hi1), "r"(pa_hi2), "r"(pa_hi3), "r"(vb0), "r"(vb1));
            }
        }
        __syncthreads();
    }

    if (valid_m) {
        const float inv_l0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv_l1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        const int qh0 = kvh * 16 + gid;
        const int qh1 = kvh * 16 + gid + 8;
        if constexpr (DIRECT_OUT) {
            const size_t q_base0 = (size_t(m) * size_t(n_q_heads) + size_t(qh0)) * 128ULL;
            const size_t q_base1 = (size_t(m) * size_t(n_q_heads) + size_t(qh1)) * 128ULL;
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int col = dn * 8 + tig * 2;
                float v00 = o_acc[dn][0] * inv_l0;
                float v01 = o_acc[dn][1] * inv_l0;
                float v10 = o_acc[dn][2] * inv_l1;
                float v11 = o_acc[dn][3] * inv_l1;
                if (gate != nullptr) {
                    const float2 g0 = *reinterpret_cast<const float2*>(gate + q_base0 + col);
                    const float2 g1 = *reinterpret_cast<const float2*>(gate + q_base1 + col);
                    v00 *= 1.0f / (1.0f + __expf(-g0.x));
                    v01 *= 1.0f / (1.0f + __expf(-g0.y));
                    v10 *= 1.0f / (1.0f + __expf(-g1.x));
                    v11 *= 1.0f / (1.0f + __expf(-g1.y));
                }
                if (out != nullptr) {
                    *reinterpret_cast<float2*>(out + q_base0 + col) = make_float2(v00, v01);
                    *reinterpret_cast<float2*>(out + q_base1 + col) = make_float2(v10, v11);
                }
                if (out_bf16 != nullptr) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + q_base0 + col) =
                        __halves2bfloat162(__float2bfloat16(v00), __float2bfloat16(v01));
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + q_base1 + col) =
                        __halves2bfloat162(__float2bfloat16(v10), __float2bfloat16(v11));
                }
                if (out_f16 != nullptr) {
                    *reinterpret_cast<__half2*>(out_f16 + q_base0 + col) = __floats2half2_rn(v00, v01);
                    *reinterpret_cast<__half2*>(out_f16 + q_base1 + col) = __floats2half2_rn(v10, v11);
                }
            }
        } else {
            const size_t p_idx0 = ((size_t(m) * size_t(n_q_heads) + size_t(qh0)) * size_t(split_k) + size_t(sp)) * 130ULL;
            const size_t p_idx1 = ((size_t(m) * size_t(n_q_heads) + size_t(qh1)) * size_t(split_k) + size_t(sp)) * 130ULL;
            if (tig == 0) {
                d_partial[p_idx0 + 128] = m_max0;
                d_partial[p_idx0 + 129] = l_sum0;
                d_partial[p_idx1 + 128] = m_max1;
                d_partial[p_idx1 + 129] = l_sum1;
            }
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int col = dn * 8 + tig * 2;
                *reinterpret_cast<float2*>(d_partial + p_idx0 + col) =
                    make_float2(o_acc[dn][0] * inv_l0, o_acc[dn][1] * inv_l0);
                *reinterpret_cast<float2*>(d_partial + p_idx1 + col) =
                    make_float2(o_acc[dn][2] * inv_l1, o_acc[dn][3] * inv_l1);
            }
        }
    }
#else
    (void)q; (void)k_f16; (void)v_f16; (void)d_partial; (void)split_k;
    (void)past_len_arg; (void)d_past_len; (void)M; (void)n_q_heads; (void)n_kv_heads;
    (void)sliding_window; (void)cache_capacity; (void)d_page_table;
    (void)d_tree_mask; (void)d_tree_depth; (void)gate; (void)out;
    (void)out_bf16; (void)out_f16; (void)d_kv_logit_bias; (void)active_sk_en;
#endif
}
#endif

void launch_mg_kv_norm_rope_store_i8(
    const float* k, const float* v, const float* k_norm,
    int8_t* k_cache, int8_t* v_cache, float* k_scale, float* v_scale,
    int past_len, int M, int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_past_len, const int32_t* d_page_table,
    const int32_t* d_tree_depth)
{
    if (M <= 0) return;
    (void)head_dim; (void)rope_dim;
    const int warps = M * n_kv_heads;
    const int blocks = (warps + 3) / 4;
    mg_kv_norm_rope_store_d128_i8_kernel<<<blocks, 128, 0, stream>>>(
        k, v, k_norm, k_cache, v_cache, k_scale, v_scale, past_len, d_past_len,
        M, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
        nullptr, nullptr, 0, 0, d_page_table, 0, d_tree_depth);
}

void launch_mg_gqa_attention_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    int past_len, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int cache_capacity, cudaStream_t stream,
    const float* gate, float* d_partial, const int32_t* d_past_len, __nv_bfloat16* out_bf16,
    const int32_t* d_page_table, __half* out_f16,
    const uint32_t* d_tree_mask, const int32_t* d_tree_depth,
    int8_t* out_i8, float* out_scale, float* out_sum)
{
    if (M <= 0) return;
    (void)head_dim;
    auto finish_i8_fallback = [&]() {
        if (out_i8 != nullptr && out_scale != nullptr && out != nullptr) {
            launch_mg_f32_to_i8(out, out_i8, out_scale, out_sum, M, n_q_heads * 128, stream);
        }
    };
    if (M == 1 && d_partial != nullptr && (d_past_len != nullptr || past_len >= 128)) {
        const int warps = n_q_heads * MG_SPLIT_K;
        mg_gqa_attention_d128_splitk_i8_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, d_partial, past_len, d_past_len,
            n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table);
        mg_gqa_attention_d128_combine_kernel<<<(n_q_heads + 3) / 4, 128, 0, stream>>>(
            d_partial, gate, out, n_q_heads);
        finish_i8_fallback();
        return;
    }
    if (M > 1 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M > 16 && d_past_len == nullptr && d_tree_mask == nullptr && std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
            if (M >= 256 || d_partial == nullptr || (past_len + M) < 128) {
                dim3 grid((M + 7) / 8, n_kv_heads, 1);
                mg_gqa_attention_d128_gqa16_wmma_m8_kernel<true, true><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, k_scale, v_scale, nullptr, 1, past_len, nullptr,
                    M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                    nullptr, nullptr, gate, out, out_bf16, out_f16);
                finish_i8_fallback();
                return;
            }
            const int split_k = (M <= 32) ? 16 : ((M <= 64) ? 8 : ((M <= 128) ? 4 : 2));
            dim3 grid((M + 7) / 8, n_kv_heads, split_k);
            mg_gqa_attention_d128_gqa16_wmma_m8_kernel<true, false><<<grid, 256, 0, stream>>>(
                q, k_cache, v_cache, k_scale, v_scale, d_partial, split_k, past_len, nullptr,
                M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table);
            mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum);
            return;
        }
#endif
        if (M > 16 && M <= 1024 && sliding_window == 0 && past_len >= 1024 &&
            d_partial != nullptr && d_past_len == nullptr && d_tree_mask == nullptr) {
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int mc = (M - m0 < 16) ? (M - m0) : 16;
                const size_t q_off = size_t(m0) * size_t(n_q_heads) * 128ULL;
                launch_mg_gqa_attention_i8(
                    q + q_off, k_cache, v_cache, k_scale, v_scale,
                    out ? (out + q_off) : nullptr,
                    past_len + m0, mc, n_q_heads, n_kv_heads, head_dim,
                    sliding_window, cache_capacity, stream,
                    gate ? (gate + q_off) : nullptr, d_partial, nullptr,
                    out_bf16 ? (out_bf16 + q_off) : nullptr, d_page_table,
                    out_f16 ? (out_f16 + q_off) : nullptr, nullptr, nullptr,
                    out_i8 ? (out_i8 + q_off) : nullptr,
                    out_scale ? (out_scale + (q_off >> 5)) : nullptr,
                    out_sum ? (out_sum + (q_off >> 5)) : nullptr);
            }
            return;
        }
        if (M >= 2) {
            if (M <= 32 && d_partial != nullptr && (d_past_len != nullptr || past_len >= 64)) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                if (std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
                    const int split_k = (d_past_len != nullptr) ? ((sliding_window > 0 && sliding_window <= 2080) ? 12 : 24) : ((past_len >= 65536) ? 32 : ((past_len >= 4096) ? 24 : 16));
                    const int use_ask = (std::getenv("NEFON_NO_ACTIVE_SPLITK") == nullptr) ? 1 : 0;
                    dim3 grid((M + 7) / 8, n_kv_heads, split_k);
                    mg_gqa_attention_d128_gqa16_wmma_m8_kernel<true><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, k_scale, v_scale, d_partial, split_k, past_len, d_past_len,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                        d_tree_mask, d_tree_depth, nullptr, nullptr, nullptr, nullptr, nullptr, use_ask);
                    mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                        d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                        use_ask, past_len, d_past_len, M, sliding_window, d_tree_depth);
                    return;
                }
#endif
                const int split_k = (d_past_len != nullptr) ? 16 : ((past_len >= 65536) ? 32 : ((past_len >= 4096) ? 16 : 8));
                dim3 grid((M + 3) / 4, n_kv_heads, split_k);
                mg_gqa_attention_d128_gqa16_br4_prefill_kernel<true, true><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, k_scale, v_scale, gate, out, out_bf16, d_partial, split_k, past_len, d_past_len,
                    M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16,
                    d_tree_mask, d_tree_depth);
                mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                    d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum);
                return;
            }
            dim3 grid((M + 3) / 4, n_kv_heads);
            mg_gqa_attention_d128_gqa16_br4_prefill_kernel<true, false><<<grid, 256, 0, stream>>>(
                q, k_cache, v_cache, k_scale, v_scale, gate, out, out_bf16, nullptr, 1, past_len, d_past_len,
                M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16);
            finish_i8_fallback();
            return;
        }
        dim3 grid(M, n_kv_heads);
        mg_gqa_attention_d128_gqa16_prefill_i8_kernel<<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, gate, out, out_bf16, past_len, d_past_len,
            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16);
        finish_i8_fallback();
        return;
    }
    const int warps = M * n_q_heads;
    mg_gqa_attention_d128_i8_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, gate, out, past_len, d_past_len,
        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity,
        nullptr, nullptr, 0, 0, d_page_table, 0);
    finish_i8_fallback();
}

__global__ void mg_fill_paged_f32_kernel(
    float* __restrict__ d_buf,
    const int32_t* __restrict__ d_page_table,
    int start_pos, int count, float value, int capacity)
{
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= count) return;
    const int kp = start_pos + i;
    const int slot = mg_kv_slot_index(kp, capacity, d_page_table);
    if (slot >= 0 && slot < capacity) {
        d_buf[slot] = value;
    }
}

void launch_mg_fill_paged_f32(
    float* d_buf, const int32_t* d_page_table,
    int start_pos, int count, float value, int capacity,
    cudaStream_t stream)
{
    if (!d_buf || count <= 0 || capacity <= 0) return;
    const int blocks = (count + 255) / 256;
    mg_fill_paged_f32_kernel<<<blocks, 256, 0, stream>>>(
        d_buf, d_page_table, start_pos, count, value, capacity);
}

void launch_mg_gqa_attention(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    int past_len, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int cache_capacity, cudaStream_t stream,
    const float* gate, float* d_partial, const int32_t* d_past_len, __nv_bfloat16* out_bf16,
    const int32_t* d_page_table, __half* out_f16,
    const uint32_t* d_tree_mask, const int32_t* d_tree_depth,
    int8_t* out_i8, float* out_scale, float* out_sum,
    const float* d_kv_logit_bias,
    bool out_i8_per128)
{
    if (M <= 0) return;
    auto finish_i8_fallback = [&]() {
        if (out_i8 != nullptr && out_scale != nullptr && out != nullptr) {
            launch_mg_f32_to_i8(out, out_i8, out_scale, out_sum, M, n_q_heads * head_dim, stream, out_i8_per128);
        }
    };
    if (head_dim == 128) {
        if (M == 1 && d_partial != nullptr && (d_past_len != nullptr || past_len >= 128)) {
            const int warps = n_q_heads * MG_SPLIT_K;
            mg_gqa_attention_d128_splitk_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                q, k_cache, v_cache, d_partial, past_len, d_past_len,
                n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                nullptr, nullptr, d_kv_logit_bias);
            mg_gqa_attention_d128_combine_kernel<<<(n_q_heads + 3) / 4, 128, 0, stream>>>(
                d_partial, gate, out, n_q_heads);
            finish_i8_fallback();
            return;
        }
        if (M > 1 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
            if (M > 16 && d_past_len == nullptr && d_tree_mask == nullptr && std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
                const bool use_f16 = (std::getenv("NEFON_NO_WMMA_F16_ATTN") == nullptr);
                const bool use_kv32 = use_f16 && (std::getenv("NEFON_NO_KV32_ATTN") == nullptr);
                if (M >= 256 || d_partial == nullptr || (past_len + M) < 128) {
                    dim3 grid((M + 7) / 8, n_kv_heads, 1);
                    if (use_kv32) {
                        mg_gqa_attention_d128_gqa16_wmma_m8_kv32_kernel<true><<<grid, 256, 0, stream>>>(
                            q, k_cache, v_cache, nullptr, 1, past_len, nullptr,
                            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                            nullptr, nullptr, gate, out, out_bf16, out_f16, d_kv_logit_bias);
                    } else if (use_f16) {
                        mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, true, true><<<grid, 256, 0, stream>>>(
                            q, k_cache, v_cache, nullptr, nullptr, nullptr, 1, past_len, nullptr,
                            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                            nullptr, nullptr, gate, out, out_bf16, out_f16, d_kv_logit_bias);
                    } else {
                        mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, true, false><<<grid, 256, 0, stream>>>(
                            q, k_cache, v_cache, nullptr, nullptr, nullptr, 1, past_len, nullptr,
                            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                            nullptr, nullptr, gate, out, out_bf16, out_f16, d_kv_logit_bias);
                    }
                    finish_i8_fallback();
                    return;
                }
                const int split_k = (M <= 32) ? 16 : ((M <= 64) ? 8 : ((M <= 128) ? 4 : 2));
                dim3 grid((M + 7) / 8, n_kv_heads, split_k);
                if (use_kv32) {
                    mg_gqa_attention_d128_gqa16_wmma_m8_kv32_kernel<false><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, d_partial, split_k, past_len, nullptr,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias);
                } else if (use_f16) {
                    mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, nullptr, nullptr, d_partial, split_k, past_len, nullptr,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias);
                } else {
                    mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, false, false><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, nullptr, nullptr, d_partial, split_k, past_len, nullptr,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias);
                }
                mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                    d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                    0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
                return;
            }
#elif !defined(__HIP_PLATFORM_AMD__)
            if (M > 16 && d_past_len == nullptr && d_tree_mask == nullptr &&
                mg_cuda_has_sm80() &&
                std::getenv("NEFON_NO_CUDA_MMA_ATTN") == nullptr &&
                std::getenv("NEFON_NO_WMMA_ATTN") == nullptr &&
                std::getenv("NEFON_NO_KV32_ATTN") == nullptr) {
                if (M >= 256 || d_partial == nullptr || (past_len + M) < 128) {
                    dim3 grid((M + 7) / 8, n_kv_heads, 1);
                    mg_gqa_attention_d128_gqa16_cuda_mma_m8_kv32_kernel<true><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, nullptr, 1, past_len, nullptr,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                        nullptr, nullptr, gate, out, out_bf16, out_f16, d_kv_logit_bias);
                    finish_i8_fallback();
                    return;
                }
                const int split_k = (M <= 32) ? 16 : ((M <= 64) ? 8 : ((M <= 128) ? 4 : 2));
                dim3 grid((M + 7) / 8, n_kv_heads, split_k);
                mg_gqa_attention_d128_gqa16_cuda_mma_m8_kv32_kernel<false><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, d_partial, split_k, past_len, nullptr,
                    M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias);
                mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                    d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                    0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
                return;
            }
#endif
            if (M > 16 && M <= 1024 && sliding_window == 0 && past_len >= 1024 &&
                d_partial != nullptr && d_past_len == nullptr && d_tree_mask == nullptr) {
                for (int m0 = 0; m0 < M; m0 += 16) {
                    const int mc = (M - m0 < 16) ? (M - m0) : 16;
                    const size_t q_off = size_t(m0) * size_t(n_q_heads) * 128ULL;
                    launch_mg_gqa_attention(
                        q + q_off, k_cache, v_cache,
                        out ? (out + q_off) : nullptr,
                        past_len + m0, mc, n_q_heads, n_kv_heads, head_dim,
                        sliding_window, cache_capacity, stream,
                        gate ? (gate + q_off) : nullptr, d_partial, nullptr,
                        out_bf16 ? (out_bf16 + q_off) : nullptr, d_page_table,
                        out_f16 ? (out_f16 + q_off) : nullptr, nullptr, nullptr,
                        out_i8 ? (out_i8 + q_off) : nullptr,
                        out_scale ? (out_scale + (q_off >> 5)) : nullptr,
                        out_sum ? (out_sum + (q_off >> 5)) : nullptr,
                        d_kv_logit_bias, out_i8_per128);
                }
                return;
            }
            if (M >= 4) {
                if (M <= 32 && d_partial != nullptr && (d_past_len != nullptr || past_len >= 64)) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                    if (std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
                        const auto& gprof = ::hf::nefon_gpu_profile();
                        const int swa_wide_sk = (gprof.attn_base_sk >= 32 && std::getenv("NEFON_NO_SWA_SK32") != nullptr)
                            ? 24 : gprof.attn_base_sk;
                        const int split_k = (d_past_len != nullptr)
                            ? ((sliding_window > 0 && sliding_window <= 2080) ? std::min(12, swa_wide_sk) : swa_wide_sk)
                            : ((past_len >= 65536) ? std::min(32, swa_wide_sk * 2) : ((past_len >= 4096) ? swa_wide_sk : std::min(16, swa_wide_sk)));
                        const int use_ask = (std::getenv("NEFON_NO_ACTIVE_SPLITK") == nullptr) ? 1 : 0;
                        const bool use_f16 = (std::getenv("NEFON_NO_WMMA_F16_ATTN") == nullptr);
                        const bool use_kv32 = use_f16 && (std::getenv("NEFON_NO_KV32_ATTN") == nullptr);
                        dim3 grid((M + 7) / 8, n_kv_heads, split_k);
                        if (use_kv32) {
                            mg_gqa_attention_d128_gqa16_wmma_m8_kv32_kernel<false><<<grid, 256, 0, stream>>>(
                                q, k_cache, v_cache, d_partial, split_k, past_len, d_past_len,
                                M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                                d_tree_mask, d_tree_depth, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask);
                        } else if (use_f16) {
                            mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                                q, k_cache, v_cache, nullptr, nullptr, d_partial, split_k, past_len, d_past_len,
                                M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                                d_tree_mask, d_tree_depth, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask);
                        } else {
                            mg_gqa_attention_d128_gqa16_wmma_m8_kernel<false, false, false><<<grid, 256, 0, stream>>>(
                                q, k_cache, v_cache, nullptr, nullptr, d_partial, split_k, past_len, d_past_len,
                                M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                                d_tree_mask, d_tree_depth, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask);
                        }
                        const int amode_tag = use_kv32 ? 3 : 1;
                        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                            d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                            use_ask ? (amode_tag | (use_ask << 8)) : 0, past_len, d_past_len, M, sliding_window, d_tree_depth, out_i8_per128);
                        return;
                    }
#elif !defined(__HIP_PLATFORM_AMD__)
                    if (mg_cuda_has_sm80() &&
                        std::getenv("NEFON_NO_CUDA_MMA_ATTN") == nullptr &&
                        std::getenv("NEFON_NO_WMMA_ATTN") == nullptr &&
                        std::getenv("NEFON_NO_KV32_ATTN") == nullptr) {
                        const int split_k = (d_past_len != nullptr)
                            ? ((sliding_window > 0 && sliding_window <= 2080) ? 16 : 32)
                            : ((past_len >= 4096) ? 32 : ((past_len >= 1024) ? 16 : 8));
                        const int use_ask = (std::getenv("NEFON_NO_ACTIVE_SPLITK") == nullptr) ? mg_attn_min_tiles_per_split() : 0;
                        dim3 grid((M + 7) / 8, n_kv_heads, split_k);
                        mg_gqa_attention_d128_gqa16_cuda_mma_m8_kv32_kernel<false><<<grid, 256, 0, stream>>>(
                            q, k_cache, v_cache, d_partial, split_k, past_len, d_past_len,
                            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table,
                            d_tree_mask, d_tree_depth, nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask);
                        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                            d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                            use_ask ? (3 | (use_ask << 8)) : 0, past_len, d_past_len, M, sliding_window, d_tree_depth, out_i8_per128);
                        return;
                    }
#endif
                    const int split_k = (d_past_len != nullptr) ? 16 : ((past_len >= 65536) ? 32 : ((past_len >= 4096) ? 16 : 8));
                    dim3 grid((M + 3) / 4, n_kv_heads, split_k);
                    mg_gqa_attention_d128_gqa16_br4_prefill_kernel<false, true><<<grid, 256, 0, stream>>>(
                        q, k_cache, v_cache, nullptr, nullptr, gate, out, out_bf16, d_partial, split_k, past_len, d_past_len,
                        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16,
                        d_tree_mask, d_tree_depth, d_kv_logit_bias);
                    mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                        d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                        0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
                    return;
                }
                dim3 grid((M + 3) / 4, n_kv_heads);
                mg_gqa_attention_d128_gqa16_br4_prefill_kernel<false, false><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, nullptr, nullptr, gate, out, out_bf16, nullptr, 1, past_len, d_past_len,
                    M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16,
                    nullptr, nullptr, d_kv_logit_bias);
                finish_i8_fallback();
                return;
            }
            if (d_kv_logit_bias == nullptr) {
                dim3 grid(M, n_kv_heads);
                mg_gqa_attention_d128_gqa16_prefill_kernel<<<grid, 128, 0, stream>>>(
                    q, k_cache, v_cache, gate, out, out_bf16, past_len, d_past_len,
                    M, n_q_heads, n_kv_heads, sliding_window, cache_capacity, d_page_table, out_f16);
                finish_i8_fallback();
                return;
            }
        }
        const int warps = M * n_q_heads;
        mg_gqa_attention_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            q, k_cache, v_cache, gate, out, past_len, d_past_len,
            M, n_q_heads, n_kv_heads, sliding_window, cache_capacity,
            nullptr, nullptr, 0, d_page_table, 0, d_kv_logit_bias);
        finish_i8_fallback();
        return;
    }
    dim3 grid(M, n_q_heads);
    mg_gqa_attention_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, gate, out, past_len, d_past_len, M, n_q_heads, n_kv_heads, head_dim,
        sliding_window, cache_capacity, d_page_table);
    finish_i8_fallback();
}

void launch_mg_sigmoid_gate_mul(float* out, const float* gate, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    mg_sigmoid_gate_mul_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(out, gate, n);
}

void launch_mg_silu_mul(float* gate, const float* up, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    mg_silu_mul_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gate, up, n);
}

void launch_mg_silu_mul_f16(const float* gate, const float* up, __half* out_f16, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    mg_silu_mul_f16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gate, up, out_f16, n);
}

void launch_mg_silu_mul_i8(
    const float* gate,
    const float* up,
    int8_t* out_i8,
    float* out_scale,
    float* out_sum,
    int M,
    int FF,
    cudaStream_t stream)
{
    if (M <= 0 || FF <= 0) return;
    const int ng = FF >> 5;
    dim3 grid((ng + 7) / 8, M);
    mg_silu_mul_i8_kernel<<<grid, 256, 0, stream>>>(gate, up, out_i8, out_scale, out_sum, M, FF);
}

void launch_mg_scale_f32(float* x, float scale, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    mg_scale_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(x, scale, n);
}

void launch_mg_softcap_f32(float* logits, float softcap, int vocab_size, cudaStream_t stream) {
    if (vocab_size <= 0 || softcap <= 0.0f) return;
    mg_softcap_f32_kernel<<<(vocab_size + 255) / 256, 256, 0, stream>>>(logits, softcap, vocab_size);
}

void launch_mg_argmax_f32(const float* logits, int vocab_size, int32_t* d_argmax_out, cudaStream_t stream) {
    if (vocab_size <= 0) return;
    mg_argmax_kernel<float><<<1, 256, 0, stream>>>(logits, vocab_size, d_argmax_out);
}

__global__ void mg_topk64_rows_f32_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    int32_t* __restrict__ d_argmax_out,
    int32_t* __restrict__ d_topk_ids_out,
    float* __restrict__ d_topk_vals_out,
    int row_stride = 0)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = (row_stride > 0) ? row_stride : vocab_size;
    const float* row = logits + size_t(b) * size_t(stride);

    float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t li[4] = {0, 0, 0, 0};
    for (int i = tid; i < vocab_size; i += 256) {
        const float v = row[i];
        if (v > lv[3]) {
            lv[3] = v; li[3] = i;
            if (lv[3] > lv[2]) { float tv = lv[2]; lv[2] = lv[3]; lv[3] = tv; int32_t ti = li[2]; li[2] = li[3]; li[3] = ti; }
            if (lv[2] > lv[1]) { float tv = lv[1]; lv[1] = lv[2]; lv[2] = tv; int32_t ti = li[1]; li[1] = li[2]; li[2] = ti; }
            if (lv[1] > lv[0]) { float tv = lv[0]; lv[0] = lv[1]; lv[1] = tv; int32_t ti = li[0]; li[0] = li[1]; li[1] = ti; }
        }
    }

    __shared__ float s_val[1024];
    __shared__ int32_t s_idx[1024];
    for (int k = 0; k < 4; ++k) {
        s_val[tid * 4 + k] = lv[k];
        s_idx[tid * 4 + k] = li[k];
    }
    __syncthreads();

    __shared__ float r_val[256];
    __shared__ int32_t r_pos[256];

    int32_t* out_ids = d_topk_ids_out + size_t(b) * 64ULL;
    float* out_vals = d_topk_vals_out + size_t(b) * 64ULL;

    for (int k = 0; k < 64; ++k) {
        float bv = -1e30f;
        int32_t bp = 0;
        for (int j = 0; j < 4; ++j) {
            const int p = tid + j * 256;
            const float v = s_val[p];
            if (v > bv) { bv = v; bp = p; }
        }
        r_val[tid] = bv;
        r_pos[tid] = bp;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (r_val[tid + s] > r_val[tid]) {
                    r_val[tid] = r_val[tid + s];
                    r_pos[tid] = r_pos[tid + s];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const int win_pos = r_pos[0];
            out_ids[k] = s_idx[win_pos];
            out_vals[k] = r_val[0];
            if (k == 0) d_argmax_out[b] = s_idx[win_pos];
            s_val[win_pos] = -1e30f;
        }
        __syncthreads();
    }
}

void launch_mg_argmax_rows_f32(const float* logits, int M, int vocab_size, int32_t* d_argmax_out, cudaStream_t stream, int row_stride) {
    if (M <= 0 || vocab_size <= 0) return;
    mg_argmax_kernel<float><<<M, 256, 0, stream>>>(logits, vocab_size, d_argmax_out, row_stride);
}

void launch_mg_argmax_rows_f16(const __half* logits, int M, int vocab_size, int32_t* d_argmax_out, cudaStream_t stream, int row_stride) {
    if (M <= 0 || vocab_size <= 0) return;
    mg_argmax_kernel<__half><<<M, 256, 0, stream>>>(logits, vocab_size, d_argmax_out, row_stride);
}

void launch_mg_topk64_rows_f32(
    const float* logits, int M, int vocab_size,
    int32_t* d_argmax_out, int32_t* d_topk_ids_out, float* d_topk_vals_out, cudaStream_t stream, int row_stride)
{
    if (M <= 0 || vocab_size <= 0) return;
    mg_topk64_rows_f32_kernel<<<M, 256, 0, stream>>>(logits, vocab_size, d_argmax_out, d_topk_ids_out, d_topk_vals_out, row_stride);
}

void launch_mg_q_norm_rope_batched(
    float* q, const float* q_norm, const int32_t* d_batch_pos,
    int M, int n_heads, float rope_theta, float eps, bool apply_rope, bool neox,
    cudaStream_t stream)
{
    if (M <= 0) return;
    const int warps = M * n_heads;
    mg_q_norm_rope_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        q, q_norm, 0, nullptr, M, n_heads, rope_theta, eps, apply_rope, neox, d_batch_pos);
}

void launch_mg_kv_norm_rope_store_batched(
    const float* k, const float* v, const float* k_norm,
    __half* k_cache, __half* v_cache,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table, int page_table_stride)
{
    if (M <= 0) return;
    const int warps = M * n_kv_heads;
    mg_kv_norm_rope_store_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        k, v, k_norm, k_cache, v_cache, 0, nullptr,
        M, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
        d_batch_pos, d_batch_slots, slot_kv_stride, d_page_table, page_table_stride);
}

void launch_mg_qkv_norm_rope_store_batched(
    float* q, const float* k, const float* v,
    const float* q_norm, const float* k_norm,
    __half* k_cache, __half* v_cache,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_q_heads, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table, int page_table_stride)
{
    if (M <= 0) return;
    if (std::getenv("NEFON_NO_FUSED_QKV_ROPE") == nullptr) {
        const int warps = M * (n_q_heads + n_kv_heads);
        mg_qkv_norm_rope_store_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            q, k, v, q_norm, k_norm, k_cache, v_cache, 0, nullptr,
            M, n_q_heads, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
            d_batch_pos, d_batch_slots, slot_kv_stride, d_page_table, page_table_stride);
        return;
    }
    launch_mg_q_norm_rope_batched(q, q_norm, d_batch_pos, M, n_q_heads, rope_theta, eps, apply_rope, neox, stream);
    launch_mg_kv_norm_rope_store_batched(k, v, k_norm, k_cache, v_cache, d_batch_pos, d_batch_slots, slot_kv_stride,
                                         M, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity, stream,
                                         d_page_table, page_table_stride);
}

void launch_mg_kv_norm_rope_store_batched_i8(
    const float* k, const float* v, const float* k_norm,
    int8_t* k_cache, int8_t* v_cache, float* k_scale, float* v_scale,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    size_t slot_kv_stride, size_t slot_scale_stride,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table, int page_table_stride)
{
    if (M <= 0) return;
    const int warps = M * n_kv_heads;
    mg_kv_norm_rope_store_d128_i8_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        k, v, k_norm, k_cache, v_cache, k_scale, v_scale, 0, nullptr,
        M, n_kv_heads, rope_theta, eps, apply_rope, neox, cache_capacity,
        d_batch_pos, d_batch_slots, slot_kv_stride, slot_scale_stride,
        d_page_table, page_table_stride);
}

__global__ __launch_bounds__(256)
void mg_gqa_attention_d128_batched_gqa16_f16_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ d_partial,
    int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    size_t slot_kv_stride,
    const int32_t* __restrict__ d_page_table, int page_table_stride,
    const float* __restrict__ d_kv_logit_bias = nullptr)
{
    __shared__ __half s_K[16][128];
    __shared__ __half s_V[16][128];
    __shared__ float  s_B[16];

    const int m       = int(blockIdx.x);
    const int kvh     = int(blockIdx.y);
    const int sp      = int(blockIdx.z);
    const int split_k = int(gridDim.z);
    const int tid     = int(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int qh0 = kvh * 16 + warp * 2;
    const int qh1 = qh0 + 1;

    const int q_pos = d_batch_pos[m];
    const size_t b_slot = size_t(d_batch_slots[m]);
    const int32_t* pt = d_page_table;
    if (pt != nullptr) {
        pt += b_slot * size_t(page_table_stride);
    } else {
        k_cache += b_slot * slot_kv_stride;
        v_cache += b_slot * slot_kv_stride;
    }

    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window) : 0;
    const int k_end = q_pos + 1;
    const int total_k = k_end - k_start;
    const int sp_start = k_start + (sp * total_k) / split_k;
    const int sp_end   = k_start + ((sp + 1) * total_k) / split_k;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4_0 = reinterpret_cast<const float4*>(q + (size_t(m) * size_t(n_q_heads) + size_t(qh0)) * 128)[lane];
    float4 q4_1 = reinterpret_cast<const float4*>(q + (size_t(m) * size_t(n_q_heads) + size_t(qh1)) * 128)[lane];
    q4_0.x *= kScale; q4_0.y *= kScale; q4_0.z *= kScale; q4_0.w *= kScale;
    q4_1.x *= kScale; q4_1.y *= kScale; q4_1.z *= kScale; q4_1.w *= kScale;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int tk = tid >> 4;
    const int tc = (tid & 15) * 8;

    for (int k0 = sp_start; k0 < sp_end; k0 += 16) {
        const int kp = k0 + tk;
        if (kp < sp_end) {
            const int slot = mg_kv_slot_index(kp, cache_capacity, pt);
            const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
            *reinterpret_cast<uint4*>(&s_K[tk][tc]) = *reinterpret_cast<const uint4*>(k_cache + kv_off + tc);
            *reinterpret_cast<uint4*>(&s_V[tk][tc]) = *reinterpret_cast<const uint4*>(v_cache + kv_off + tc);
            if (tc == 0) {
                s_B[tk] = (d_kv_logit_bias != nullptr) ? d_kv_logit_bias[slot] : 0.0f;
            }
        }
        __syncthreads();

        const int lim = min(16, sp_end - k0);
        for (int t = 0; t < lim; ++t) {
            const uint2 k2 = reinterpret_cast<const uint2*>(s_K[t])[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));

            float dot0 = warp_reduce_sum32(q4_0.x * kf0.x + q4_0.y * kf0.y + q4_0.z * kf1.x + q4_0.w * kf1.y);
            float dot1 = warp_reduce_sum32(q4_1.x * kf0.x + q4_1.y * kf0.y + q4_1.z * kf1.x + q4_1.w * kf1.y);
            const float kb  = (d_kv_logit_bias != nullptr) ? s_B[t] : 0.0f;
            const float sc0 = __shfl_sync(0xFFFFFFFFu, dot0, 0) + kb;
            const float sc1 = __shfl_sync(0xFFFFFFFFu, dot1, 0) + kb;

            const uint2 v2 = reinterpret_cast<const uint2*>(s_V[t])[lane];
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));

            const float nm0 = fmaxf(m0, sc0);
            const float a0  = __expf(m0 - nm0);
            const float p0  = __expf(sc0 - nm0);
            l0 = l0 * a0 + p0;
            acc0.x = acc0.x * a0 + p0 * vf0.x;
            acc0.y = acc0.y * a0 + p0 * vf0.y;
            acc0.z = acc0.z * a0 + p0 * vf1.x;
            acc0.w = acc0.w * a0 + p0 * vf1.y;
            m0 = nm0;

            const float nm1 = fmaxf(m1, sc1);
            const float a1  = __expf(m1 - nm1);
            const float p1  = __expf(sc1 - nm1);
            l1 = l1 * a1 + p1;
            acc1.x = acc1.x * a1 + p1 * vf0.x;
            acc1.y = acc1.y * a1 + p1 * vf0.y;
            acc1.z = acc1.z * a1 + p1 * vf1.x;
            acc1.w = acc1.w * a1 + p1 * vf1.y;
            m1 = nm1;
        }
        __syncthreads();
    }

    auto store_partial = [&](int qh, float4 acc, float mx, float ls) {
        const size_t idx = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp);
        float* dst = d_partial + idx * 130;
        const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        mg_store_f4_a8(dst + 4 * lane, acc);
        if (lane == 0) {
            dst[128] = mx;
            dst[129] = ls;
        }
    };
    store_partial(qh0, acc0, m0, l0);
    store_partial(qh1, acc1, m1, l1);
}

void launch_mg_gqa_attention_batched(
    const float* q, const __half* k_cache, const __half* v_cache,
    const float* gate, float* out,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_q_heads, int n_kv_heads, int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_page_table, int page_table_stride,
    float* d_partial,
    int8_t* out_i8, float* out_scale, float* out_sum,
    const float* d_kv_logit_bias)
{
    if (M <= 0) return;
    if (d_partial != nullptr && M <= 16 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16 &&
        std::getenv("NEFON_NO_BATCHED_SPLITK") == nullptr) {
        const int split_k = 8;
        dim3 grid(M, n_kv_heads, split_k);
        mg_gqa_attention_d128_batched_gqa16_f16_kernel<<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, d_partial,
            n_q_heads, n_kv_heads, sliding_window, cache_capacity,
            d_batch_pos, d_batch_slots, slot_kv_stride,
            d_page_table, page_table_stride, d_kv_logit_bias);
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, nullptr, n_q_heads, split_k, nullptr, out_i8, out_scale, out_sum);
        return;
    }
    const int warps = M * n_q_heads;
    mg_gqa_attention_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        q, k_cache, v_cache, gate, out, 0, nullptr,
        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity,
        d_batch_pos, d_batch_slots, slot_kv_stride, d_page_table, page_table_stride,
        d_kv_logit_bias);
    if (out_i8 != nullptr && out_scale != nullptr && out != nullptr) {
        launch_mg_f32_to_i8(out, out_i8, out_scale, out_sum, M, n_q_heads * 128, stream);
    }
}

__global__ __launch_bounds__(256)
void mg_gqa_attention_d128_batched_gqa16_i8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ d_partial,
    int n_q_heads, int n_kv_heads,
    int sliding_window, int cache_capacity,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    size_t slot_kv_stride, size_t slot_scale_stride,
    const int32_t* __restrict__ d_page_table, int page_table_stride)
{
    __shared__ int8_t s_K[16][128];
    __shared__ int8_t s_V[16][128];
    __shared__ float  s_ks[16];
    __shared__ float  s_vs[16];

    const int m       = int(blockIdx.x);
    const int kvh     = int(blockIdx.y);
    const int sp      = int(blockIdx.z);
    const int split_k = int(gridDim.z);
    const int tid     = int(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int qh0 = kvh * 16 + warp * 2;
    const int qh1 = qh0 + 1;

    const int q_pos = d_batch_pos[m];
    const size_t b_slot = size_t(d_batch_slots[m]);
    const int32_t* pt = d_page_table;
    if (pt != nullptr) {
        pt += b_slot * size_t(page_table_stride);
    } else {
        k_cache += b_slot * slot_kv_stride;
        v_cache += b_slot * slot_kv_stride;
        k_scale += b_slot * slot_scale_stride;
        v_scale += b_slot * slot_scale_stride;
    }

    const int k_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                            ? (q_pos + 1 - sliding_window) : 0;
    const int k_end = q_pos + 1;
    const int total_k = k_end - k_start;
    const int sp_start = k_start + (sp * total_k) / split_k;
    const int sp_end   = k_start + ((sp + 1) * total_k) / split_k;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4_0 = reinterpret_cast<const float4*>(q + (size_t(m) * size_t(n_q_heads) + size_t(qh0)) * 128)[lane];
    float4 q4_1 = reinterpret_cast<const float4*>(q + (size_t(m) * size_t(n_q_heads) + size_t(qh1)) * 128)[lane];
    q4_0.x *= kScale; q4_0.y *= kScale; q4_0.z *= kScale; q4_0.w *= kScale;
    q4_1.x *= kScale; q4_1.y *= kScale; q4_1.z *= kScale; q4_1.w *= kScale;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int tk = tid >> 4;
    const int tc = (tid & 15) * 8;

    for (int k0 = sp_start; k0 < sp_end; k0 += 16) {
        const int kp = k0 + tk;
        if (kp < sp_end) {
            const int slot = mg_kv_slot_index(kp, cache_capacity, pt);
            const size_t s_off = size_t(slot) * size_t(n_kv_heads) + size_t(kvh);
            const size_t kv_off = s_off * 128;
            *reinterpret_cast<int2*>(&s_K[tk][tc]) = *reinterpret_cast<const int2*>(k_cache + kv_off + tc);
            *reinterpret_cast<int2*>(&s_V[tk][tc]) = *reinterpret_cast<const int2*>(v_cache + kv_off + tc);
            if ((tid & 15) == 0) {
                s_ks[tk] = k_scale[s_off];
                s_vs[tk] = v_scale[s_off];
            }
        }
        __syncthreads();

        const int lim = min(16, sp_end - k0);
        for (int t = 0; t < lim; ++t) {
            const float4 k4 = unpack_i8x4(reinterpret_cast<const int32_t*>(s_K[t])[lane]);
            const float ks = s_ks[t];
            const float vs = s_vs[t];

            float dot0 = warp_reduce_sum32(q4_0.x * k4.x + q4_0.y * k4.y + q4_0.z * k4.z + q4_0.w * k4.w);
            float dot1 = warp_reduce_sum32(q4_1.x * k4.x + q4_1.y * k4.y + q4_1.z * k4.z + q4_1.w * k4.w);
            const float sc0 = __shfl_sync(0xFFFFFFFFu, dot0, 0) * ks;
            const float sc1 = __shfl_sync(0xFFFFFFFFu, dot1, 0) * ks;

            const float4 v4 = unpack_i8x4(reinterpret_cast<const int32_t*>(s_V[t])[lane]);

            const float nm0 = fmaxf(m0, sc0);
            const float a0  = __expf(m0 - nm0);
            const float p0  = __expf(sc0 - nm0);
            const float pv0 = p0 * vs;
            l0 = l0 * a0 + p0;
            acc0.x = acc0.x * a0 + pv0 * v4.x;
            acc0.y = acc0.y * a0 + pv0 * v4.y;
            acc0.z = acc0.z * a0 + pv0 * v4.z;
            acc0.w = acc0.w * a0 + pv0 * v4.w;
            m0 = nm0;

            const float nm1 = fmaxf(m1, sc1);
            const float a1  = __expf(m1 - nm1);
            const float p1  = __expf(sc1 - nm1);
            const float pv1 = p1 * vs;
            l1 = l1 * a1 + p1;
            acc1.x = acc1.x * a1 + pv1 * v4.x;
            acc1.y = acc1.y * a1 + pv1 * v4.y;
            acc1.z = acc1.z * a1 + pv1 * v4.z;
            acc1.w = acc1.w * a1 + pv1 * v4.w;
            m1 = nm1;
        }
        __syncthreads();
    }

    auto store_partial = [&](int qh, float4 acc, float mx, float ls) {
        const size_t idx = (size_t(m) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp);
        float* dst = d_partial + idx * 130;
        const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        mg_store_f4_a8(dst + 4 * lane, acc);
        if (lane == 0) {
            dst[128] = mx;
            dst[129] = ls;
        }
    };
    store_partial(qh0, acc0, m0, l0);
    store_partial(qh1, acc1, m1, l1);
}

void launch_mg_gqa_attention_batched_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale,
    const float* gate, float* out,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    size_t slot_kv_stride, size_t slot_scale_stride,
    int M, int n_q_heads, int n_kv_heads, int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_page_table, int page_table_stride,
    float* d_partial,
    int8_t* out_i8, float* out_scale, float* out_sum)
{
    if (M <= 0) return;
    if (d_partial != nullptr && M <= 16 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16 &&
        std::getenv("NEFON_NO_BATCHED_SPLITK") == nullptr) {
        const int split_k = 8;
        dim3 grid(M, n_kv_heads, split_k);
        mg_gqa_attention_d128_batched_gqa16_i8_kernel<<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, d_partial,
            n_q_heads, n_kv_heads, sliding_window, cache_capacity,
            d_batch_pos, d_batch_slots, slot_kv_stride, slot_scale_stride,
            d_page_table, page_table_stride);
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, nullptr, n_q_heads, split_k, nullptr, out_i8, out_scale, out_sum);
        return;
    }
    const int warps = M * n_q_heads;
    mg_gqa_attention_d128_i8_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, gate, out, 0, nullptr,
        M, n_q_heads, n_kv_heads, sliding_window, cache_capacity,
        d_batch_pos, d_batch_slots, slot_kv_stride, slot_scale_stride,
        d_page_table, page_table_stride);
    if (out_i8 != nullptr && out_scale != nullptr && out != nullptr) {
        launch_mg_f32_to_i8(out, out_i8, out_scale, out_sum, M, n_q_heads * 128, stream);
    }
}

void launch_mg_q4k_gemv(const void* W_q4k, const float* x, float* y, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    mg_q4k_gemv_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_q4k), x, y, N, K);
}

void launch_mg_q4k_gate_up_silu(
    const void* W_gate_q4k, const void* W_up_q4k,
    const float* x, float* out, int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    mg_q4k_gate_up_silu_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_q4k),
        static_cast<const uint8_t*>(W_up_q4k),
        x, out, N, K);
}

void launch_mg_photon_pool_f32(const float* x, float* out, int M_out, int H, int C, cudaStream_t stream) {
    if (M_out <= 0 || H <= 0 || C <= 0) return;
    mg_photon_pool_f32_kernel<<<M_out, 256, 0, stream>>>(x, out, M_out, H, C);
}

namespace {

__global__ void mg_kv_norm_to_f16_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int M, int n_kv_heads, float eps,
    int past_len, const int32_t* __restrict__ d_past_len, int tail_mode)
{
    const int tok = blockIdx.x;
    const int hk = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (tok >= M || hk >= n_kv_heads) return;

    const int src_base = (tok * n_kv_heads + hk) * 128;
    const int dst_tok = tail_mode ? (((d_past_len ? *d_past_len : past_len) & 127) + tok) : tok;
    const int dst_base = (dst_tok * n_kv_heads + hk) * 128;
    float kv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = k_in[src_base + lane * 4 + i];
        kv[i] = x;
        ss += x * x;
    }
    ss = warp_reduce_sum32(ss);
    ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float w = k_norm ? k_norm[d] : 1.0f;
        k_out[dst_base + d] = __float2half(kv[i] * inv_rms * w);
        v_out[dst_base + d] = __float2half(v_in[src_base + d]);
    }
}

__global__ void mg_copy_kv_f16_kernel(
    const __half* __restrict__ k_src,
    const __half* __restrict__ v_src,
    __half* __restrict__ k_dst,
    __half* __restrict__ v_dst,
    int n_elems)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        k_dst[idx] = k_src[idx];
        v_dst[idx] = v_src[idx];
    }
}

template <int V_BITS, bool SPLIT_K>
__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_kvarn_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const __half* __restrict__ k_tail,
    const __half* __restrict__ v_tail,
    const int32_t* __restrict__ d_page_table,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,
    float* __restrict__ d_partial,
    int split_k,
    int past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int n_q_heads,
    int n_kv_heads,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    const float* __restrict__ d_ff_k = nullptr,
    const float* __restrict__ d_ff_v = nullptr,
    const float* __restrict__ d_ff_bias = nullptr)
{
    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = SPLIT_K ? blockIdx.x : ((blockIdx.x * 4 + wid) / n_q_heads);
    const int hq = SPLIT_K ? blockIdx.y : ((blockIdx.x * 4 + wid) % n_q_heads);
    const int split_id = SPLIT_K ? blockIdx.z : 0;
    if (m >= M || hq >= n_q_heads) return;

    const int eff_past = d_past_len ? *d_past_len : past_len;
    const int group_size = n_q_heads / n_kv_heads;
    const int hk = hq / group_size;
    const int q_pos = eff_past + m;
    const int total_tokens = eff_past + M;
    const int total_full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;

    const float scale = 1.0f / sqrtf(128.0f);
    const int q_base = (m * n_q_heads + hq) * D;
    float q_unrot[4];
    float q_rot[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv = q[q_base + lane * 4 + i] * scale;
        q_unrot[i] = qv;
        q_rot[i] = qv;
    }
    kvarn::fwht_warp<D>(q_rot, lane);

    __shared__ float s_scores[4][G];
    const int s_slot = SPLIT_K ? 0 : wid;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float out_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out_unrot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t tile_stride = static_cast<size_t>(n_kv_heads) * tile_bytes;
    const size_t head_stride = tile_bytes;
    const int step = SPLIT_K ? split_k : 1;

    for (int p = split_id; p < total_full_pages; p += step) {
        const int tok_end = min(G, (q_pos + 1) - p * G);
        if (tok_end <= 0) break;

        const int pid = d_page_table[p];
        const uint8_t* tbase = kvarn_tiles + static_cast<size_t>(pid) * tile_stride + static_cast<size_t>(hk) * head_stride;
        const uint8_t* k_packed = tbase + L.k_packed_off;
        const half* k_s_col = reinterpret_cast<const half*>(tbase + L.k_s_col_off);
        const half* k_zp    = reinterpret_cast<const half*>(tbase + L.k_zp_off);
        const half* k_s_row = reinterpret_cast<const half*>(tbase + L.k_s_row_off);

        float q_scaled[4];
        float q_zp_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            q_scaled[i] = q_rot[i] * __half2float(k_s_col[d]);
            q_zp_part += q_rot[i] * __half2float(k_zp[d]);
        }
        float q_zp_dot = warp_reduce_sum32(q_zp_part);
        q_zp_dot = __shfl_sync(0xFFFFFFFFu, q_zp_dot, 0);

        float tile_max = -1e30f;
        for (int g = 0; g < tok_end; ++g) {
            float kd = kvarn::kvarn_dot_k4_lane<D>(k_packed + static_cast<size_t>(g) * L.k_row_bytes, q_scaled, lane);
            kd = warp_reduce_sum32(kd);
            if (lane == 0) {
                float sc = __half2float(k_s_row[g]) * (kd + q_zp_dot);
                if (d_kv_logit_bias != nullptr) sc += d_kv_logit_bias[(pid << 7) + g];
                s_scores[s_slot][g] = sc;
                tile_max = fmaxf(tile_max, sc);
            }
        }
        __syncwarp();
        tile_max = __shfl_sync(0xFFFFFFFFu, tile_max, 0);

        const float m_new = fmaxf(m_max, tile_max);
        const float alpha = (m_max > -1e20f) ? expf(m_max - m_new) : 0.0f;
        l_sum *= alpha;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_rot[i] *= alpha;
            out_unrot[i] *= alpha;
        }
        m_max = m_new;

        const uint8_t* v_packed = tbase + L.v_packed_off;
        const half* v_s_col = reinterpret_cast<const half*>(tbase + L.v_s_col_off);
        const half* v_s_row = reinterpret_cast<const half*>(tbase + L.v_s_row_off);
        const half* v_zp    = reinterpret_cast<const half*>(tbase + L.v_zp_off);

        float tile_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float zp_sum = 0.0f;
        for (int g = 0; g < tok_end; ++g) {
            const float prob = expf(s_scores[s_slot][g] - m_new);
            l_sum += prob;
            zp_sum += prob * __half2float(v_zp[g]);
            kvarn::kvarn_acc_v_lane<D, V_BITS>(v_packed + static_cast<size_t>(g) * L.v_row_bytes,
                                               prob * __half2float(v_s_row[g]), tile_acc, lane);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_rot[i] += __half2float(v_s_col[lane * 4 + i]) * (tile_acc[i] + zp_sum);
        }
    }

    if (split_id == 0 && tail_tokens > 0) {
        const int tail_end = min(tail_tokens, (q_pos + 1) - total_full_pages * G);
        if (tail_end > 0) {
            const int kvd = n_kv_heads * D;
            float tail_max = -1e30f;
            for (int g = 0; g < tail_end; ++g) {
                const int kv_off = g * kvd + hk * D + lane * 4;
                float kd = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kd += q_unrot[i] * __half2float(k_tail[kv_off + i]);
                }
                kd = warp_reduce_sum32(kd);
                if (lane == 0) {
                    s_scores[s_slot][g] = kd;
                    tail_max = fmaxf(tail_max, kd);
                }
            }
            __syncwarp();
            tail_max = __shfl_sync(0xFFFFFFFFu, tail_max, 0);
            const float m_new = fmaxf(m_max, tail_max);
            const float alpha = (m_max > -1e20f) ? expf(m_max - m_new) : 0.0f;
            l_sum *= alpha;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_rot[i] *= alpha;
                out_unrot[i] *= alpha;
            }
            m_max = m_new;
            for (int g = 0; g < tail_end; ++g) {
                const float prob = expf(s_scores[s_slot][g] - m_new);
                l_sum += prob;
                const int kv_off = g * kvd + hk * D + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_unrot[i] += prob * __half2float(v_tail[kv_off + i]);
                }
            }
        }
    }

    if (split_id == 0 && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr) {
        const float ff_bias = *d_ff_bias;
        if (ff_bias > -1e20f) {
            const int ff_off = hk * D + lane * 4;
            float kd = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) kd += q_unrot[i] * d_ff_k[ff_off + i];
            kd = warp_reduce_sum32(kd);
            kd = __shfl_sync(0xFFFFFFFFu, kd, 0) + ff_bias;
            const float m_new = fmaxf(m_max, kd);
            const float alpha = (m_max > -1e20f) ? expf(m_max - m_new) : 0.0f;
            const float prob = expf(kd - m_new);
            l_sum = l_sum * alpha + prob;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_rot[i] *= alpha;
                out_unrot[i] = out_unrot[i] * alpha + prob * d_ff_v[ff_off + i];
            }
            m_max = m_new;
        }
    }

    kvarn::fwht_warp<D>(out_rot, lane);

    if constexpr (SPLIT_K) {
        const size_t p_off = ((static_cast<size_t>(m) * n_q_heads + hq) * split_k + split_id) * (D + 2);
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_partial[p_off + lane * 4 + i] = (out_rot[i] + out_unrot[i]) * inv_l;
        }
        if (lane == 0) {
            d_partial[p_off + D]     = m_max;
            d_partial[p_off + D + 1] = l_sum;
        }
    } else {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            float val = (out_rot[i] + out_unrot[i]) * inv_l;
            if (gate) {
                const float g = gate[q_base + d];
                val *= 1.0f / (1.0f + expf(-g));
            }
            out[q_base + d] = val;
            if (out_bf16) out_bf16[q_base + d] = __float2bfloat16(val);
            if (out_f16)  out_f16[q_base + d]  = __float2half(val);
        }
    }
}

template <int V_BITS, bool SPLIT_K>
__global__ __launch_bounds__(256)
void mg_gqa_attention_d128_gqa16_kvarn_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const __half* __restrict__ k_tail,
    const __half* __restrict__ v_tail,
    const int32_t* __restrict__ d_page_table,
    const float* __restrict__ gate,
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_f16,
    float* __restrict__ d_partial,
    int split_k,
    int past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int n_q_heads,
    int n_kv_heads,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const float* __restrict__ d_kv_logit_bias = nullptr,
    const float* __restrict__ d_ff_k = nullptr,
    const float* __restrict__ d_ff_v = nullptr,
    const float* __restrict__ d_ff_bias = nullptr)
{
    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int m_base = blockIdx.x * 2;
    const int hk = blockIdx.y;
    const int split_id = SPLIT_K ? blockIdx.z : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (m_base >= M || hk >= n_kv_heads) return;

    const int eff_past = d_past_len ? *d_past_len : past_len;
    const int total_tokens = eff_past + M;
    const int total_full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;
    const int q_pos_max = eff_past + min(M - 1, m_base + 1);

    __shared__ __half s_q_unrot[2][16][D];
    __shared__ __half s_q_rot[2][16][D];
    __shared__ __half s_kv[8][D];

    const float scale = 1.0f / sqrtf(128.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int mr = p >> 1;
        const int hr = warp * 2 + (p & 1);
        const int m = m_base + mr;
        if (m < M) {
            const int hq = hk * 16 + hr;
            const int q_base = (m * n_q_heads + hq) * D;
            float qr[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane * 4 + i;
                const float qv = q[q_base + d] * scale;
                s_q_unrot[mr][hr][d] = __float2half(qv);
                qr[i] = qv;
            }
            kvarn::fwht_warp<D>(qr, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_q_rot[mr][hr][lane * 4 + i] = __float2half(qr[i]);
            }
        }
    }
    __syncthreads();

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out_rot[4][4] = {{0}};
    float out_unrot[4][4] = {{0}};

    const size_t tile_stride = static_cast<size_t>(n_kv_heads) * tile_bytes;
    const int step = SPLIT_K ? split_k : 1;

    for (int p = split_id; p < total_full_pages; p += step) {
        const int page_start = p * G;
        if (page_start > q_pos_max) break;

        const int pid = d_page_table[p];
        const uint8_t* tbase = kvarn_tiles + static_cast<size_t>(pid) * tile_stride + static_cast<size_t>(hk) * tile_bytes;
        const uint8_t* k_packed = tbase + L.k_packed_off;
        const __half* k_s_col = reinterpret_cast<const __half*>(tbase + L.k_s_col_off);
        const __half* k_zp    = reinterpret_cast<const __half*>(tbase + L.k_zp_off);
        const __half* k_s_row = reinterpret_cast<const __half*>(tbase + L.k_s_row_off);
        const uint8_t* v_packed = tbase + L.v_packed_off;
        const __half* v_s_col = reinterpret_cast<const __half*>(tbase + L.v_s_col_off);
        const __half* v_s_row = reinterpret_cast<const __half*>(tbase + L.v_s_row_off);
        const __half* v_zp    = reinterpret_cast<const __half*>(tbase + L.v_zp_off);

        float ksc[4], kzp[4], vsc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            ksc[i] = __half2float(k_s_col[d]);
            kzp[i] = __half2float(k_zp[d]);
            vsc[i] = __half2float(v_s_col[d]);
        }

        for (int g0 = 0; g0 < G; g0 += 8) {
            if (page_start + g0 > q_pos_max) break;
            const int g = g0 + warp;
            {
                const float ksr = __half2float(k_s_row[g]);
                const uint16_t kp = reinterpret_cast<const uint16_t*>(k_packed + static_cast<size_t>(g) * L.k_row_bytes)[lane];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float qk = float((kp >> (i * 4)) & 0xFu);
                    s_kv[warp][lane * 4 + i] = __float2half((qk * ksc[i] + kzp[i]) * ksr);
                }
            }
            __syncthreads();

            float scores[4][8];
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int mr = pr >> 1;
                const int hr = warp * 2 + (pr & 1);
                const int m = m_base + mr;
                if (m < M) {
                    float qr[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qr[i] = __half2float(s_q_rot[mr][hr][lane * 4 + i]);
                    const int q_pos = eff_past + m;
                    const uint32_t tree_mask_m = d_tree_mask ? d_tree_mask[m] : 0u;
                    float sub_max = -1e30f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float kd = 0.0f;
                        if (mg_tree_k_ok(page_start + g0 + j, eff_past, q_pos, tree_mask_m, d_tree_mask != nullptr)) {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                kd += qr[i] * __half2float(s_kv[j][lane * 4 + i]);
                            }
                            kd = warp_reduce_sum32(kd);
                            kd = __shfl_sync(0xFFFFFFFFu, kd, 0);
                            if (d_kv_logit_bias != nullptr) kd += d_kv_logit_bias[(pid << 7) + g0 + j];
                            sub_max = fmaxf(sub_max, kd);
                        } else {
                            kd = -1e30f;
                        }
                        scores[pr][j] = kd;
                    }
                    const float m_new = fmaxf(m_max[pr], sub_max);
                    const float alpha = (m_max[pr] > -1e20f) ? expf(m_max[pr] - m_new) : 0.0f;
                    l_sum[pr] *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_rot[pr][i] *= alpha;
                        out_unrot[pr][i] *= alpha;
                    }
                    m_max[pr] = m_new;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float prob = mg_tree_k_ok(page_start + g0 + j, eff_past, q_pos, tree_mask_m, d_tree_mask != nullptr)
                                               ? expf(scores[pr][j] - m_new)
                                               : 0.0f;
                        scores[pr][j] = prob;
                        l_sum[pr] += prob;
                    }
                }
            }
            __syncthreads();

            {
                const float vsr = __half2float(v_s_row[g]);
                const float vzp = __half2float(v_zp[g]);
                const uint8_t* vrow = v_packed + static_cast<size_t>(g) * L.v_row_bytes;
                if constexpr (V_BITS == 2) {
                    const uint8_t vp = vrow[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float qv = float((vp >> (i * 2)) & 0x3u);
                        s_kv[warp][lane * 4 + i] = __float2half((qv * vsr + vzp) * vsc[i]);
                    }
                } else {
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(vrow)[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float qv = float((vp >> (i * 4)) & 0xFu);
                        s_kv[warp][lane * 4 + i] = __float2half((qv * vsr + vzp) * vsc[i]);
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int mr = pr >> 1;
                if (m_base + mr < M) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float prob = scores[pr][j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            out_rot[pr][i] += prob * __half2float(s_kv[j][lane * 4 + i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (split_id == 0 && tail_tokens > 0) {
        const int tail_base = total_full_pages * G;
        const int kvd = n_kv_heads * D;
        for (int g0 = 0; g0 < tail_tokens; g0 += 8) {
            if (tail_base + g0 > q_pos_max) break;
            const int cnt = min(8, tail_tokens - g0);
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int mr = pr >> 1;
                const int hr = warp * 2 + (pr & 1);
                const int m = m_base + mr;
                if (m < M) {
                    float qu[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qu[i] = __half2float(s_q_unrot[mr][hr][lane * 4 + i]);
                    const int q_pos = eff_past + m;
                    const uint32_t tree_mask_m = d_tree_mask ? d_tree_mask[m] : 0u;
                    float scores[8];
                    float sub_max = -1e30f;
                    for (int j = 0; j < cnt; ++j) {
                        float kd = 0.0f;
                        if (mg_tree_k_ok(tail_base + g0 + j, eff_past, q_pos, tree_mask_m, d_tree_mask != nullptr)) {
                            const int kv_off = (g0 + j) * kvd + hk * D + lane * 4;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) kd += qu[i] * __half2float(k_tail[kv_off + i]);
                            kd = warp_reduce_sum32(kd);
                            kd = __shfl_sync(0xFFFFFFFFu, kd, 0);
                            sub_max = fmaxf(sub_max, kd);
                        } else {
                            kd = -1e30f;
                        }
                        scores[j] = kd;
                    }
                    const float m_new = fmaxf(m_max[pr], sub_max);
                    const float alpha = (m_max[pr] > -1e20f) ? expf(m_max[pr] - m_new) : 0.0f;
                    l_sum[pr] *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_rot[pr][i] *= alpha;
                        out_unrot[pr][i] *= alpha;
                    }
                    m_max[pr] = m_new;
                    for (int j = 0; j < cnt; ++j) {
                        if (mg_tree_k_ok(tail_base + g0 + j, eff_past, q_pos, tree_mask_m, d_tree_mask != nullptr)) {
                            const float prob = expf(scores[j] - m_new);
                            l_sum[pr] += prob;
                            const int kv_off = (g0 + j) * kvd + hk * D + lane * 4;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                out_unrot[pr][i] += prob * __half2float(v_tail[kv_off + i]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (split_id == 0 && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr) {
        const float ff_bias = *d_ff_bias;
        if (ff_bias > -1e20f) {
            const int ff_off = hk * D + lane * 4;
            float ffk[4], ffv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ffk[i] = d_ff_k[ff_off + i];
                ffv[i] = d_ff_v[ff_off + i];
            }
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int mr = pr >> 1;
                const int hr = warp * 2 + (pr & 1);
                const int m = m_base + mr;
                if (m < M) {
                    float kd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) kd += __half2float(s_q_unrot[mr][hr][lane * 4 + i]) * ffk[i];
                    kd = warp_reduce_sum32(kd);
                    kd = __shfl_sync(0xFFFFFFFFu, kd, 0) + ff_bias;
                    const float m_new = fmaxf(m_max[pr], kd);
                    const float alpha = (m_max[pr] > -1e20f) ? expf(m_max[pr] - m_new) : 0.0f;
                    const float prob = expf(kd - m_new);
                    l_sum[pr] = l_sum[pr] * alpha + prob;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_rot[pr][i] *= alpha;
                        out_unrot[pr][i] = out_unrot[pr][i] * alpha + prob * ffv[i];
                    }
                    m_max[pr] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        const int mr = pr >> 1;
        const int hr = warp * 2 + (pr & 1);
        const int m = m_base + mr;
        if (m < M) {
            const int hq = hk * 16 + hr;
            kvarn::fwht_warp<D>(out_rot[pr], lane);
            if constexpr (SPLIT_K) {
                const size_t p_off = ((static_cast<size_t>(m) * n_q_heads + hq) * split_k + split_id) * (D + 2);
                const float inv_l = (l_sum[pr] > 0.0f) ? (1.0f / l_sum[pr]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d_partial[p_off + lane * 4 + i] = (out_rot[pr][i] + out_unrot[pr][i]) * inv_l;
                }
                if (lane == 0) {
                    d_partial[p_off + D]     = m_max[pr];
                    d_partial[p_off + D + 1] = l_sum[pr];
                }
            } else {
                const int q_base = (m * n_q_heads + hq) * D;
                const float inv_l = (l_sum[pr] > 0.0f) ? (1.0f / l_sum[pr]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane * 4 + i;
                    float val = (out_rot[pr][i] + out_unrot[pr][i]) * inv_l;
                    if (gate) {
                        const float g = gate[q_base + d];
                        val *= 1.0f / (1.0f + expf(-g));
                    }
                    if (out) out[q_base + d] = val;
                    if (out_bf16) out_bf16[q_base + d] = __float2bfloat16(val);
                    if (out_f16)  out_f16[q_base + d]  = __float2half(val);
                }
            }
        }
    }
}

} // namespace

__global__ __launch_bounds__(128)
void mg_kvarn_page_summary_kernel(
    const __half* __restrict__ k_page,
    __half* __restrict__ page_keys,
    const __half* __restrict__ v_page,
    __half* __restrict__ page_vals,
    int pid, int n_kv_heads)
{
    const int hk = int(blockIdx.x);
    const int d = int(threadIdx.x);
    const int kvd = n_kv_heads * 128;
    const size_t out_off = size_t(pid) * size_t(kvd) + size_t(hk) * 128ULL + size_t(d);
    if (page_keys != nullptr && k_page != nullptr) {
        float sum_k = 0.0f;
        #pragma unroll 8
        for (int t = 0; t < 128; ++t) {
            sum_k += __half2float(k_page[size_t(t) * size_t(kvd) + size_t(hk) * 128ULL + size_t(d)]);
        }
        page_keys[out_off] = __float2half(sum_k * (1.0f / 128.0f));
    }
    if (page_vals != nullptr && v_page != nullptr) {
        float sum_v = 0.0f;
        #pragma unroll 8
        for (int t = 0; t < 128; ++t) {
            sum_v += __half2float(v_page[size_t(t) * size_t(kvd) + size_t(hk) * 128ULL + size_t(d)]);
        }
        page_vals[out_off] = __float2half(sum_v * (1.0f / 128.0f));
    }
}

template <int V_BITS>
__global__ __launch_bounds__(32)
void mg_kvarn_reconstruct_page_vals_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const int32_t* __restrict__ d_page_table,
    __half* __restrict__ page_vals,
    int n_pages, int n_kv_heads)
{
    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int p = int(blockIdx.x);
    const int hk = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    if (p >= n_pages || hk >= n_kv_heads) return;

    const int pid = d_page_table[p];
    const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;
    const uint8_t* tbase = kvarn_tiles + size_t(pid) * tile_stride + size_t(hk) * tile_bytes;
    const uint8_t* v_packed = tbase + L.v_packed_off;
    const __half* v_s_col = reinterpret_cast<const __half*>(tbase + L.v_s_col_off);
    const __half* v_s_row = reinterpret_cast<const __half*>(tbase + L.v_s_row_off);
    const __half* v_zp    = reinterpret_cast<const __half*>(tbase + L.v_zp_off);

    float v_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float zp_sum = 0.0f;
    for (int g = 0; g < G; ++g) {
        const float vsr = __half2float(v_s_row[g]);
        zp_sum += __half2float(v_zp[g]);
        const uint8_t* vrow = v_packed + size_t(g) * L.v_row_bytes;
        if constexpr (V_BITS == 2) {
            const uint8_t vp = vrow[lane];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v_acc[i] += float((vp >> (i * 2)) & 0x3u) * vsr;
            }
        } else {
            const uint16_t vp = reinterpret_cast<const uint16_t*>(vrow)[lane];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v_acc[i] += float((vp >> (i * 4)) & 0xFu) * vsr;
            }
        }
    }
    const float inv_g = 1.0f / float(G);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v_acc[i] = __half2float(v_s_col[lane * 4 + i]) * (v_acc[i] + zp_sum) * inv_g;
    }
    kvarn::fwht_warp<D>(v_acc, lane);
    const int kvd = n_kv_heads * D;
    const size_t out_off = size_t(pid) * size_t(kvd) + size_t(hk) * 128ULL + size_t(lane * 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        page_vals[out_off + size_t(i)] = __float2half(v_acc[i]);
    }
}

void launch_mg_kvarn_reconstruct_page_vals(
    const uint8_t* kvarn_tiles, size_t tile_bytes,
    const int32_t* d_page_table, __half* page_vals,
    int n_pages, int n_kv_heads, int v_bits, cudaStream_t stream)
{
    if (n_pages <= 0 || n_kv_heads <= 0 || kvarn_tiles == nullptr ||
        d_page_table == nullptr || page_vals == nullptr) return;
    dim3 grid(n_pages, n_kv_heads);
    if (v_bits == 2) {
        mg_kvarn_reconstruct_page_vals_kernel<2><<<grid, 32, 0, stream>>>(
            kvarn_tiles, tile_bytes, d_page_table, page_vals, n_pages, n_kv_heads);
    } else {
        mg_kvarn_reconstruct_page_vals_kernel<4><<<grid, 32, 0, stream>>>(
            kvarn_tiles, tile_bytes, d_page_table, page_vals, n_pages, n_kv_heads);
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_fold_query_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ page_keys,
    const int32_t* __restrict__ d_page_table,
    float* __restrict__ d_q_fold,
    int past_len, const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk)
{
    const int cur_past = d_past_len ? *d_past_len : past_len;
    const int n_pages = (cur_past + M) >> 7;
    if (n_pages <= topk) return;

    const int hk = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..255 (8 warps)
    const int wid = tid >> 5;         // 0..7
    const int lane = tid & 31;        // 0..31
    const int gqa = n_q_heads / n_kv_heads;
    const int kvd = n_kv_heads * 128;
    const int q_base = hk * gqa;

    __shared__ float s_qmean[32][128];
    __shared__ float s_kp[2][128];
    __shared__ float s_head_act[32];
    __shared__ float s_w[32];

    const int d_load = tid & 127;
    const int h_pass = tid >> 7; // 0 or 1
    const float inv_m = 1.0f / float(M);
    for (int h = h_pass; h < gqa; h += 2) {
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            acc += q[(size_t(m) * size_t(n_q_heads) + size_t(q_base + h)) * 128ULL + size_t(d_load)];
        }
        s_qmean[h][d_load] = acc * inv_m;
    }
    if (tid < 32) s_head_act[tid] = 0.0f;
    __syncthreads();

    // DoSA++ probe: sample up to 64 evenly-spaced pages; 8 warps process GQA heads in parallel
    // with double-buffered s_kp (only 1 __syncthreads() per probe page -> 32x fewer barriers!).
    const int S = (n_pages < 64) ? n_pages : 64;
    const int stride = (n_pages > S) ? (n_pages / S) : 1;
    int buf = 0;
    if (tid < 128) {
        const int pid0 = d_page_table[0];
        s_kp[0][tid] = __half2float(page_keys[size_t(pid0) * size_t(kvd) + size_t(hk) * 128ULL + size_t(tid)]);
    }
    __syncthreads();

    for (int si = 0; si < S; ++si) {
        const int nxt = buf ^ 1;
        if (si + 1 < S && tid < 128) {
            const int pid_n = d_page_table[(si + 1) * stride];
            s_kp[nxt][tid] = __half2float(page_keys[size_t(pid_n) * size_t(kvd) + size_t(hk) * 128ULL + size_t(tid)]);
        }
        const float4 kv = *reinterpret_cast<const float4*>(&s_kp[buf][lane * 4]);
        for (int h = wid; h < gqa; h += 8) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_qmean[h][lane * 4]);
            float prod = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                prod += __shfl_xor_sync(0xffffffffu, prod, off);
            }
            if (lane == 0 && prod > 0.0f) s_head_act[h] += prod;
        }
        __syncthreads();
        buf = nxt;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int h = 0; h < gqa; ++h) wsum += s_head_act[h];
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        const float unif = 1.0f / float(gqa);
        for (int h = 0; h < gqa; ++h) {
            s_w[h] = (wsum > 0.0f) ? (s_head_act[h] * inv) : unif;
        }
    }
    __syncthreads();

    if (tid < 128) {
        float qf = 0.0f;
        for (int h = 0; h < gqa; ++h) {
            qf += s_w[h] * s_qmean[h][tid];
        }
        d_q_fold[size_t(hk) * 128ULL + size_t(tid)] = qf;
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_score_pages_kernel(
    const float* __restrict__ d_q_fold,
    const __half* __restrict__ page_keys,
    const int32_t* __restrict__ d_page_table,
    float* __restrict__ d_scores,
    uint8_t* __restrict__ d_coh,
    float wavefront_tau,
    int past_len, const int32_t* __restrict__ d_past_len,
    int M, int n_kv_heads, int topk)
{
    const int cur_past = d_past_len ? *d_past_len : past_len;
    const int n_pages = (cur_past + M) >> 7;
    if (n_pages <= topk) return;

    const int wid = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int total_warps = int(gridDim.x) * 8;
    const int warp_g = int(blockIdx.x) * 8 + wid;

    const int local_pages = max(4, ((M + 127) >> 7) + 3);
    if (n_kv_heads == 2) {
        // Fast coalesced path for HKV=2 (256 FP16 = 512 B/page = 32 lanes x 16 B uint4 -> 4 full cache lines).
        const float4 q0 = *reinterpret_cast<const float4*>(d_q_fold + size_t(lane) * 8ULL);
        const float4 q1 = *reinterpret_cast<const float4*>(d_q_fold + size_t(lane) * 8ULL + 4ULL);
        for (int p = warp_g; p < n_pages; p += total_warps) {
            if (p == 0 || p >= n_pages - local_pages) {
                if (lane == 0) {
                    d_scores[p] = 1e30f;
                    if (d_coh != nullptr) d_coh[p] = 0u;
                }
                continue;
            }
            const int pid = d_page_table[p];
            const uint4 pk = *reinterpret_cast<const uint4*>(
                page_keys + size_t(pid) * 256ULL + size_t(lane) * 8ULL);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            float s = fmaf(q0.x, f0.x, fmaf(q0.y, f0.y, fmaf(q0.z, f1.x, fmaf(q0.w, f1.y,
                      fmaf(q1.x, f2.x, fmaf(q1.y, f2.y, fmaf(q1.z, f3.x, q1.w * f3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, off);
            }
            if (lane == 0) d_scores[p] = s;
            if (d_coh != nullptr) {
                if (p <= 1) {
                    if (lane == 0) d_coh[p] = 0u;
                } else {
                    const int prev_pid = d_page_table[p - 1];
                    const uint4 pp = *reinterpret_cast<const uint4*>(
                        page_keys + size_t(prev_pid) * 256ULL + size_t(lane) * 8ULL);
                    const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&pp.x));
                    const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&pp.y));
                    const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&pp.z));
                    const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&pp.w));
                    float dot_ab = fmaf(f0.x, g0.x, fmaf(f0.y, g0.y, fmaf(f1.x, g1.x, fmaf(f1.y, g1.y,
                                   fmaf(f2.x, g2.x, fmaf(f2.y, g2.y, fmaf(f3.x, g3.x, f3.y * g3.y)))))));
                    float na = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
                    float nb = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y,
                               fmaf(g2.x, g2.x, fmaf(g2.y, g2.y, fmaf(g3.x, g3.x, g3.y * g3.y)))))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot_ab += __shfl_xor_sync(0xffffffffu, dot_ab, off);
                        na     += __shfl_xor_sync(0xffffffffu, na, off);
                        nb     += __shfl_xor_sync(0xffffffffu, nb, off);
                    }
                    if (lane == 0) {
                        const float cos_val = dot_ab * rsqrtf(na * nb + 1e-12f);
                        d_coh[p] = (cos_val >= wavefront_tau) ? 1u : 0u;
                    }
                }
            }
        }
        return;
    }

    const int kvd = n_kv_heads * 128;
    for (int p = warp_g; p < n_pages; p += total_warps) {
        if (p == 0 || p >= n_pages - local_pages) {
            if (lane == 0) {
                d_scores[p] = 1e30f;
                if (d_coh != nullptr) d_coh[p] = 0u;
            }
            continue;
        }
        const int pid = d_page_table[p];
        const __half* pk_base = page_keys + size_t(pid) * size_t(kvd);
        const __half* prev_base = (d_coh != nullptr && p > 1)
            ? (page_keys + size_t(d_page_table[p - 1]) * size_t(kvd))
            : nullptr;
        float s = 0.0f;
        float dot_ab = 0.0f, na = 0.0f, nb = 0.0f;
        for (int hk = 0; hk < n_kv_heads; ++hk) {
            const float4 qv = *reinterpret_cast<const float4*>(d_q_fold + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
            const uint2 pk2 = *reinterpret_cast<const uint2*>(pk_base + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk2.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk2.y));
            s = fmaf(qv.x, f0.x, fmaf(qv.y, f0.y, fmaf(qv.z, f1.x, fmaf(qv.w, f1.y, s))));
            if (prev_base != nullptr) {
                const uint2 pp2 = *reinterpret_cast<const uint2*>(prev_base + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&pp2.x));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&pp2.y));
                dot_ab = fmaf(f0.x, g0.x, fmaf(f0.y, g0.y, fmaf(f1.x, g1.x, fmaf(f1.y, g1.y, dot_ab))));
                na     = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, na))));
                nb     = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, nb))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
            if (prev_base != nullptr) {
                dot_ab += __shfl_xor_sync(0xffffffffu, dot_ab, off);
                na     += __shfl_xor_sync(0xffffffffu, na, off);
                nb     += __shfl_xor_sync(0xffffffffu, nb, off);
            }
        }
        if (lane == 0) {
            d_scores[p] = s;
            if (d_coh != nullptr) {
                if (prev_base == nullptr) {
                    d_coh[p] = 0u;
                } else {
                    const float cos_val = dot_ab * rsqrtf(na * nb + 1e-12f);
                    d_coh[p] = (cos_val >= wavefront_tau) ? 1u : 0u;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_select_topk_kernel(
    const float* __restrict__ d_scores,
    const uint8_t* __restrict__ d_coh,
    const __half* __restrict__ page_keys,
    const __half* __restrict__ page_vals,
    const int32_t* __restrict__ d_page_table,
    int32_t* __restrict__ d_out_page_table,
    int32_t* __restrict__ d_out_eff_past_len,
    float* __restrict__ d_ff_k,
    float* __restrict__ d_ff_v,
    float* __restrict__ d_ff_bias,
    int past_len, const int32_t* __restrict__ d_past_len,
    int M, int n_kv_heads, int topk,
    int enable_wavefront, int enable_adaptive_k, int min_k, int enable_far_field)
{
    const int cur_past = d_past_len ? *d_past_len : past_len;
    const int total_tok = cur_past + M;
    const int n_pages = total_tok >> 7;
    const int tid = int(threadIdx.x);

    if (n_pages <= topk) {
        for (int p = tid; p < n_pages; p += 256) {
            d_out_page_table[p] = d_page_table[p];
        }
        if (tid == 0) {
            if (d_out_eff_past_len != nullptr) *d_out_eff_past_len = cur_past;
            if (d_ff_bias != nullptr) *d_ff_bias = -1e30f;
        }
        return;
    }

    const int n_cap = (n_pages <= 8192) ? n_pages : 8192;
    __shared__ float s_scores[8192];
    __shared__ uint32_t s_pruned_mask[256];
    __shared__ float s_min_w[8];
    __shared__ float s_max_w[8];
    __shared__ float s_z_w[8];
    __shared__ float s_wz_w[8];
    __shared__ int s_cnt_w[8];
    __shared__ int s_eq_w[8];

    float lmin = 1e20f, lmax = -1e20f;
    int lpinned = 0;
    for (int p = tid; p < n_cap; p += 256) {
        const float v = d_scores[p];
        s_scores[p] = v;
        if (v < 1e29f) {
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        } else {
            ++lpinned;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        lpinned += __shfl_xor_sync(0xffffffffu, lpinned, off);
    }
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_min_w[wid] = lmin;
        s_max_w[wid] = lmax;
        s_cnt_w[wid] = lpinned;
    }
    __syncthreads();
    if (tid == 0) {
        float gmin = s_min_w[0], gmax = s_max_w[0];
        int tot_pinned = s_cnt_w[0];
        for (int w = 1; w < 8; ++w) {
            gmin = fminf(gmin, s_min_w[w]);
            gmax = fmaxf(gmax, s_max_w[w]);
            tot_pinned += s_cnt_w[w];
        }
        s_min_w[0] = gmin;
        s_max_w[0] = gmax;
        s_cnt_w[0] = tot_pinned;
    }
    __syncthreads();

    const float gmin = s_min_w[0];
    const float gmax = s_max_w[0];
    const int n_pinned = s_cnt_w[0];

    // 1. Coherence-Gated Wavefront Expansion (2-hop symmetric decay along coherent NoPE spans).
    if (enable_wavefront && d_coh != nullptr && gmin < gmax) {
        constexpr float kAlpha1 = 0.92f;
        constexpr float kAlpha2 = 0.85f;
        for (int p = tid; p < n_cap; p += 256) {
            float v = d_scores[p];
            if (v < 1e29f) {
                if (p >= 1 && d_coh[p] != 0u) {
                    const float s1 = d_scores[p - 1];
                    if (s1 < 1e29f) {
                        v = fmaxf(v, gmin + kAlpha1 * (s1 - gmin));
                    }
                    if (p >= 2 && d_coh[p - 1] != 0u) {
                        const float s2 = d_scores[p - 2];
                        if (s2 < 1e29f) {
                            v = fmaxf(v, gmin + kAlpha2 * (s2 - gmin));
                        }
                    }
                }
                if (p + 1 < n_cap && d_coh[p + 1] != 0u) {
                    const float s1 = d_scores[p + 1];
                    if (s1 < 1e29f) {
                        v = fmaxf(v, gmin + kAlpha1 * (s1 - gmin));
                    }
                    if (p + 2 < n_cap && d_coh[p + 2] != 0u) {
                        const float s2 = d_scores[p + 2];
                        if (s2 < 1e29f) {
                            v = fmaxf(v, gmin + kAlpha2 * (s2 - gmin));
                        }
                    }
                }
                s_scores[p] = v;
            }
        }
        __syncthreads();
    }

    // 2. Thermodynamic Entropy-Adaptive K_dyn: H = ln(Z) - W_z / Z.
    int eff_topk = topk;
    if (enable_adaptive_k && n_kv_heads > 0 && gmin < gmax) {
        const float temp_scale = 1.0f / (float(n_kv_heads) * 11.313708498984761f);
        float lz = 0.0f, lwz = 0.0f;
        for (int p = tid; p < n_cap; p += 256) {
            const float v = s_scores[p];
            if (v < 1e29f) {
                const float z = (v - gmax) * temp_scale;
                const float w = expf(z);
                lz  += w;
                lwz += w * z;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lz  += __shfl_xor_sync(0xffffffffu, lz, off);
            lwz += __shfl_xor_sync(0xffffffffu, lwz, off);
        }
        if (lane == 0) {
            s_z_w[wid]  = lz;
            s_wz_w[wid] = lwz;
        }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                Z  += s_z_w[w];
                WZ += s_wz_w[w];
            }
            int k_dyn = topk;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(topk, max(min_k, n_pinned + 1));
                k_dyn = int(ceilf(2.2f * eff_support)) + n_pinned;
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > topk) k_dyn = topk;
            }
            s_cnt_w[0] = k_dyn;
        }
        __syncthreads();
        eff_topk = s_cnt_w[0];
    }

    float lo = gmin, hi = gmax;
    for (int it = 0; it < 18; ++it) {
        const float mid = 0.5f * (lo + hi);
        int lcnt = 0;
        for (int p = tid; p < n_cap; p += 256) {
            if (s_scores[p] >= mid) ++lcnt;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lcnt += __shfl_xor_sync(0xffffffffu, lcnt, off);
        }
        if (lane == 0) s_cnt_w[wid] = lcnt;
        __syncthreads();
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_cnt_w[w];
        if (tot >= eff_topk) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float th = lo;

    // 100% parallel order-preserving compaction across 256 threads (<=32 pages/thread vs 24,576 serial).
    const int chunk = (n_cap + 255) >> 8; // <= 32 for n_cap <= 8192
    const int p_beg = tid * chunk;
    const int p_end = min(n_cap, p_beg + chunk);
    const int len = (p_beg < p_end) ? (p_end - p_beg) : 0;

    uint32_t gt_mask = 0u, eq_mask = 0u;
    int my_gt = 0, my_eq = 0;
    for (int i = 0; i < len; ++i) {
        const float v = s_scores[p_beg + i];
        if (v > th) { gt_mask |= (1u << i); ++my_gt; }
        else if (v == th) { eq_mask |= (1u << i); ++my_eq; }
    }

    // Exclusive prefix sum across 256 threads for both my_gt and my_eq
    int gt_scan = my_gt, eq_scan = my_eq;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xffffffffu, gt_scan, off);
        const int e_up = __shfl_up_sync(0xffffffffu, eq_scan, off);
        if (lane >= off) { gt_scan += g_up; eq_scan += e_up; }
    }
    if (lane == 31) { s_cnt_w[wid] = gt_scan; s_eq_w[wid] = eq_scan; }
    __syncthreads();

    int w_gt_off = 0, w_eq_off = 0, tot_gt = 0, tot_eq = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) { w_gt_off += s_cnt_w[w]; w_eq_off += s_eq_w[w]; }
        tot_gt += s_cnt_w[w];
        tot_eq += s_eq_w[w];
    }
    const int gt_off = w_gt_off + (gt_scan - my_gt);
    const int eq_off = w_eq_off + (eq_scan - my_eq);
    const int eq_budget = (eff_topk > tot_gt) ? (eff_topk - tot_gt) : 0;
    const int prev_eq_keep = (eq_off < eq_budget) ? eq_off : eq_budget;
    const int rem_eq = eq_budget - prev_eq_keep;
    const int my_eq_keep = (my_eq < rem_eq) ? my_eq : rem_eq;

    int out_idx = gt_off + prev_eq_keep;
    int eq_seen = 0;
    uint32_t kept_mask = 0u;
    for (int i = 0; i < len; ++i) {
        const bool is_gt = ((gt_mask >> i) & 1u) != 0u;
        const bool is_eq = ((eq_mask >> i) & 1u) != 0u;
        if (out_idx < eff_topk && (is_gt || (is_eq && eq_seen < my_eq_keep))) {
            d_out_page_table[out_idx++] = d_page_table[p_beg + i];
            kept_mask |= (1u << i);
        }
        if (is_eq) ++eq_seen;
    }
    const uint32_t valid_mask = (len == 32) ? 0xFFFFFFFFu : ((len > 0) ? ((1u << len) - 1u) : 0u);
    s_pruned_mask[tid] = (~kept_mask) & valid_mask;

    if (tid == 0 && d_out_eff_past_len != nullptr) {
        const int kept = min(eff_topk, tot_gt + tot_eq);
        *d_out_eff_past_len = (kept << 7) + (total_tok & 127) - M;
    }

    // 3. Fused Damped Far-Field Background Multipole over pruned pages (100% coalesced across kvd).
    if (enable_far_field && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr &&
        page_keys != nullptr && page_vals != nullptr && n_kv_heads > 0) {
        __syncthreads();
        const int kvd = n_kv_heads * 128;
        for (int d = tid; d < kvd; d += 256) {
            float acc_k = 0.0f;
            float acc_v = 0.0f;
            int n_pruned = 0;
            for (int blk = 0; blk < 256; ++blk) {
                uint32_t pm = s_pruned_mask[blk];
                if (pm == 0u) continue;
                const int base_p = blk * chunk;
                while (pm != 0u) {
                    const int bit = __ffs(static_cast<int>(pm)) - 1;
                    pm &= (pm - 1u);
                    const int pid = d_page_table[base_p + bit];
                    const size_t off = size_t(pid) * size_t(kvd) + size_t(d);
                    acc_k += __half2float(page_keys[off]);
                    acc_v += __half2float(page_vals[off]);
                    ++n_pruned;
                }
            }
            if (n_pruned > 0) {
                const float inv = 1.0f / float(n_pruned);
                d_ff_k[d] = acc_k * inv;
                d_ff_v[d] = acc_v * inv;
                if (d == 0) *d_ff_bias = 0.25f * logf(float(n_pruned) * 128.0f);
            } else if (d == 0) {
                *d_ff_bias = -1e30f;
            }
        }
    } else if (tid == 0 && d_ff_bias != nullptr) {
        *d_ff_bias = -1e30f;
    }
}

void launch_mg_kv_store_kvarn(
    const float* k, const float* v, const float* k_norm,
    __half* k_tail, __half* v_tail, __half* kv_f16_scratch, float* rot_scratch,
    uint8_t* kvarn_tiles, size_t tile_bytes, const int32_t* h_page_table,
    int past_len, int M, int n_kv_heads, float eps, int v_bits, cudaStream_t stream,
    const int32_t* d_past_len, __half* page_keys, __half* page_vals, int max_rot_pages)
{
    if (M <= 0) return;
    if (d_past_len != nullptr) {
        mg_kv_norm_to_f16_kernel<<<dim3(M, n_kv_heads), 32, 0, stream>>>(
            k, v, k_norm, k_tail, v_tail, M, n_kv_heads, eps, past_len, d_past_len, 1);
        return;
    }
    const int kvd = n_kv_heads * 128;
    __half* k_f16 = kv_f16_scratch;
    __half* v_f16 = kv_f16_scratch + static_cast<size_t>(M) * kvd;

    mg_kv_norm_to_f16_kernel<<<dim3(M, n_kv_heads), 32, 0, stream>>>(
        k, v, k_norm, k_f16, v_f16, M, n_kv_heads, eps, 0, nullptr, 0);

    const bool use_pp = kvarn::kvarn_pp_scale_enabled();
    int offset = 0;
    int cur_pos = past_len;
    const size_t tile_stride = static_cast<size_t>(n_kv_heads) * tile_bytes;

    while (offset < M) {
        const int tail_off = cur_pos & 127;
        const int take = std::min(M - offset, 128 - tail_off);
        const int n_elems = take * kvd;
        if (tail_off == 0 && take == 128) {
            const int p0 = cur_pos >> 7;
            const int pid0 = h_page_table[p0];
            int run_pages = 1;
            const int max_run = std::min(std::max(1, max_rot_pages), (M - offset) >> 7);
            while (run_pages < max_run && h_page_table[p0 + run_pages] == pid0 + run_pages) {
                ++run_pages;
            }
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __half><<<dim3(run_pages, n_kv_heads), 256, 0, stream>>>(
                    k_f16 + static_cast<size_t>(offset) * kvd,
                    v_f16 + static_cast<size_t>(offset) * kvd,
                    kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid0, use_pp);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __half><<<dim3(run_pages, n_kv_heads), 256, 0, stream>>>(
                    k_f16 + static_cast<size_t>(offset) * kvd,
                    v_f16 + static_cast<size_t>(offset) * kvd,
                    kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid0, use_pp);
            }
            if (page_keys != nullptr || page_vals != nullptr) {
                for (int rp = 0; rp < run_pages; ++rp) {
                    mg_kvarn_page_summary_kernel<<<n_kv_heads, 128, 0, stream>>>(
                        k_f16 + static_cast<size_t>(offset + rp * 128) * kvd, page_keys,
                        v_f16 + static_cast<size_t>(offset + rp * 128) * kvd, page_vals,
                        pid0 + rp, n_kv_heads);
                }
            }
            offset += run_pages * 128;
            cur_pos += run_pages * 128;
            continue;
        } else {
            mg_copy_kv_f16_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(
                k_f16 + static_cast<size_t>(offset) * kvd,
                v_f16 + static_cast<size_t>(offset) * kvd,
                k_tail + static_cast<size_t>(tail_off) * kvd,
                v_tail + static_cast<size_t>(tail_off) * kvd,
                n_elems);
            if (tail_off + take == 128) {
                const int pid = h_page_table[cur_pos >> 7];
                if (v_bits == 2) {
                    kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __half><<<dim3(1, n_kv_heads), 256, 0, stream>>>(
                        k_tail, v_tail, kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid, use_pp);
                } else {
                    kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __half><<<dim3(1, n_kv_heads), 256, 0, stream>>>(
                        k_tail, v_tail, kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid, use_pp);
                }
                if (page_keys != nullptr || page_vals != nullptr) {
                    mg_kvarn_page_summary_kernel<<<n_kv_heads, 128, 0, stream>>>(
                        k_tail, page_keys, v_tail, page_vals, pid, n_kv_heads);
                }
            }
        }
        offset += take;
        cur_pos += take;
    }
}

template <int V_BITS>
__global__ __launch_bounds__(256)
void mg_kvarn_dequant_pages_to_f16_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const int32_t* __restrict__ d_page_table,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int n_kv_heads)
{
    constexpr int D = 128;
    constexpr hf::kvarn::KVarNTileLayout L = hf::kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    const int p    = int(blockIdx.x);
    const int kvh  = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pid  = d_page_table[p];
    const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;
    const uint8_t* tbase = kvarn_tiles + size_t(pid) * tile_stride + size_t(kvh) * tile_bytes;

    const uint2 ksc_u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(tbase + L.k_s_col_off) + lane * 4);
    const uint2 kzp_u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(tbase + L.k_zp_off) + lane * 4);
    const uint2 vsc_u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(tbase + L.v_s_col_off) + lane * 4);
    const __half2* ksc2 = reinterpret_cast<const __half2*>(&ksc_u);
    const __half2* kzp2 = reinterpret_cast<const __half2*>(&kzp_u);
    const __half2* vsc2 = reinterpret_cast<const __half2*>(&vsc_u);
    const float2 ksc0 = __half22float2(ksc2[0]), ksc1 = __half22float2(ksc2[1]);
    const float2 kzp0 = __half22float2(kzp2[0]), kzp1 = __half22float2(kzp2[1]);
    const float2 vsc0 = __half22float2(vsc2[0]), vsc1 = __half22float2(vsc2[1]);

    const int kvd = n_kv_heads * D;
    const size_t page_base_tok = size_t(p) * 128ULL;

    for (int g = warp; g < 128; g += 8) {
        const float ksr = __half2float(reinterpret_cast<const __half*>(tbase + L.k_s_row_off)[g]);
        const uint16_t kp = *reinterpret_cast<const uint16_t*>(tbase + L.k_packed_off + size_t(g) * L.k_row_bytes + lane * 2);
        float kr[4];
        kr[0] = (float((kp >>  0) & 0xFu) * ksc0.x + kzp0.x) * ksr;
        kr[1] = (float((kp >>  4) & 0xFu) * ksc0.y + kzp0.y) * ksr;
        kr[2] = (float((kp >>  8) & 0xFu) * ksc1.x + kzp1.x) * ksr;
        kr[3] = (float((kp >> 12) & 0xFu) * ksc1.y + kzp1.y) * ksr;
        hf::kvarn::fwht_warp<D>(kr, lane);

        const float vsr = __half2float(reinterpret_cast<const __half*>(tbase + L.v_s_row_off)[g]);
        const float vzp = __half2float(reinterpret_cast<const __half*>(tbase + L.v_zp_off)[g]);
        float vr[4];
        if constexpr (V_BITS == 2) {
            const uint8_t vp = *(tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + lane);
            vr[0] = (float((vp >> 0) & 0x3u) * vsr + vzp) * vsc0.x;
            vr[1] = (float((vp >> 2) & 0x3u) * vsr + vzp) * vsc0.y;
            vr[2] = (float((vp >> 4) & 0x3u) * vsr + vzp) * vsc1.x;
            vr[3] = (float((vp >> 6) & 0x3u) * vsr + vzp) * vsc1.y;
        } else {
            const uint16_t vp = *reinterpret_cast<const uint16_t*>(tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + lane * 2);
            vr[0] = (float((vp >>  0) & 0xFu) * vsr + vzp) * vsc0.x;
            vr[1] = (float((vp >>  4) & 0xFu) * vsr + vzp) * vsc0.y;
            vr[2] = (float((vp >>  8) & 0xFu) * vsr + vzp) * vsc1.x;
            vr[3] = (float((vp >> 12) & 0xFu) * vsr + vzp) * vsc1.y;
        }
        hf::kvarn::fwht_warp<D>(vr, lane);

        const size_t dst_off = (page_base_tok + size_t(g)) * size_t(kvd) + size_t(kvh) * 128ULL + size_t(lane) * 4ULL;
        const __half2 kh0 = __float22half2_rn(make_float2(kr[0], kr[1]));
        const __half2 kh1 = __float22half2_rn(make_float2(kr[2], kr[3]));
        const __half2 vh0 = __float22half2_rn(make_float2(vr[0], vr[1]));
        const __half2 vh1 = __float22half2_rn(make_float2(vr[2], vr[3]));
        uint2 ku, vu;
        ku.x = *reinterpret_cast<const uint32_t*>(&kh0);
        ku.y = *reinterpret_cast<const uint32_t*>(&kh1);
        vu.x = *reinterpret_cast<const uint32_t*>(&vh0);
        vu.y = *reinterpret_cast<const uint32_t*>(&vh1);
        *reinterpret_cast<uint2*>(k_out + dst_off) = ku;
        *reinterpret_cast<uint2*>(v_out + dst_off) = vu;
    }
}

void launch_mg_kvarn_dequant_to_f16(
    const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail, const __half* v_tail,
    const int32_t* d_page_table,
    __half* k_out_f16, __half* v_out_f16,
    int total_tokens, int n_kv_heads, int v_bits, cudaStream_t stream)
{
    if (total_tokens <= 0) return;
    const int full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;
    const int kvd = n_kv_heads * 128;
    if (full_pages > 0) {
        dim3 grid(full_pages, n_kv_heads);
        if (v_bits == 2) {
            mg_kvarn_dequant_pages_to_f16_kernel<2><<<grid, 256, 0, stream>>>(
                kvarn_tiles, tile_bytes, d_page_table, k_out_f16, v_out_f16, n_kv_heads);
        } else {
            mg_kvarn_dequant_pages_to_f16_kernel<4><<<grid, 256, 0, stream>>>(
                kvarn_tiles, tile_bytes, d_page_table, k_out_f16, v_out_f16, n_kv_heads);
        }
    }
    if (tail_tokens > 0) {
        const size_t base = size_t(full_pages) * 128ULL * size_t(kvd);
        const int n_elems = tail_tokens * kvd;
        mg_copy_kv_f16_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(
            k_tail, v_tail, k_out_f16 + base, v_out_f16 + base, n_elems);
    }
}

__global__ void mg_kv_norm_to_f16_batched_tail_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_tail_base,
    __half* __restrict__ v_tail_base,
    size_t tail_slot_stride,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    int M, int n_kv_heads, float eps)
{
    const int tok = int(blockIdx.x);
    const int hk  = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    if (tok >= M || hk >= n_kv_heads) return;

    const int kvd = n_kv_heads * 128;
    const size_t src_base = (size_t(tok) * size_t(n_kv_heads) + size_t(hk)) * 128ULL;
    const size_t slot = size_t(d_batch_slots[tok]);
    const int dst_tok = d_batch_pos[tok] & 127;
    const size_t dst_base = slot * tail_slot_stride + (size_t(dst_tok) * size_t(n_kv_heads) + size_t(hk)) * 128ULL;

    float kv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = k_in[src_base + size_t(lane * 4 + i)];
        kv[i] = x;
        ss += x * x;
    }
    ss = warp_reduce_sum32(ss);
    ss = __shfl_sync(0xFFFFFFFFu, ss, 0);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float w = (k_norm != nullptr) ? k_norm[d] : 1.0f;
        k_tail_base[dst_base + size_t(d)] = __float2half(kv[i] * inv_rms * w);
        v_tail_base[dst_base + size_t(d)] = __float2half(v_in[src_base + size_t(d)]);
    }
    (void)kvd;
}

void launch_mg_kv_store_batched_kvarn(
    const float* k, const float* v, const float* k_norm,
    __half* k_tail_base, __half* v_tail_base, size_t tail_slot_stride,
    float* rot_scratch, uint8_t* kvarn_tiles, size_t tile_bytes,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    int M, int n_kv_heads, float eps, int v_bits, cudaStream_t stream,
    const int* h_batch_slots, const int* h_batch_pos,
    const int32_t* const* h_slot_page_tables,
    __half* page_keys, __half* page_vals)
{
    if (M <= 0) return;
    mg_kv_norm_to_f16_batched_tail_kernel<<<dim3(M, n_kv_heads), 32, 0, stream>>>(
        k, v, k_norm, k_tail_base, v_tail_base, tail_slot_stride,
        d_batch_pos, d_batch_slots, M, n_kv_heads, eps);

    if (h_batch_slots != nullptr && h_batch_pos != nullptr && h_slot_page_tables != nullptr) {
        const int kvd = n_kv_heads * 128;
        const bool use_pp = kvarn::kvarn_pp_scale_enabled();
        const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;
        for (int m = 0; m < M; ++m) {
            const int pos = h_batch_pos[m];
            if ((pos & 127) != 127) continue;
            const int s = h_batch_slots[m];
            const int pid = h_slot_page_tables[s][pos >> 7];
            __half* kt = k_tail_base + size_t(s) * tail_slot_stride;
            __half* vt = v_tail_base + size_t(s) * tail_slot_stride;
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __half><<<dim3(1, n_kv_heads), 256, 0, stream>>>(
                    kt, vt, kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid, use_pp);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __half><<<dim3(1, n_kv_heads), 256, 0, stream>>>(
                    kt, vt, kvd, 128, rot_scratch, kvarn_tiles, tile_stride, tile_bytes, pid, use_pp);
            }
            if (page_keys != nullptr || page_vals != nullptr) {
                mg_kvarn_page_summary_kernel<<<n_kv_heads, 128, 0, stream>>>(
                    kt, page_keys, vt, page_vals, pid, n_kv_heads);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_fold_query_batched_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ page_keys,
    const int32_t* __restrict__ d_page_table_all, int page_table_stride,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_batch_pos,
    float* __restrict__ d_q_fold_all,
    int n_q_heads, int n_kv_heads, int topk)
{
    const int hk = int(blockIdx.x);
    const int m  = int(blockIdx.y);
    const int pos = d_batch_pos[m];
    const int n_pages = (pos + 1) >> 7;
    if (n_pages <= topk) return;

    const int slot = d_batch_slots[m];
    const int32_t* d_page_table = d_page_table_all + size_t(slot) * size_t(page_table_stride);
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_q_heads / n_kv_heads;
    const int kvd = n_kv_heads * 128;
    const int q_base = hk * gqa;

    __shared__ float s_qmean[32][128];
    __shared__ float s_kp[2][128];
    __shared__ float s_head_act[32];
    __shared__ float s_w[32];

    const int d_load = tid & 127;
    const int h_pass = tid >> 7;
    for (int h = h_pass; h < gqa; h += 2) {
        s_qmean[h][d_load] = q[(size_t(m) * size_t(n_q_heads) + size_t(q_base + h)) * 128ULL + size_t(d_load)];
    }
    if (tid < 32) s_head_act[tid] = 0.0f;
    __syncthreads();

    const int S = (n_pages < 64) ? n_pages : 64;
    const int stride = (n_pages > S) ? (n_pages / S) : 1;
    int buf = 0;
    if (tid < 128) {
        const int pid0 = d_page_table[0];
        s_kp[0][tid] = __half2float(page_keys[size_t(pid0) * size_t(kvd) + size_t(hk) * 128ULL + size_t(tid)]);
    }
    __syncthreads();

    for (int si = 0; si < S; ++si) {
        const int nxt = buf ^ 1;
        if (si + 1 < S && tid < 128) {
            const int pid_n = d_page_table[(si + 1) * stride];
            s_kp[nxt][tid] = __half2float(page_keys[size_t(pid_n) * size_t(kvd) + size_t(hk) * 128ULL + size_t(tid)]);
        }
        const float4 kv = *reinterpret_cast<const float4*>(&s_kp[buf][lane * 4]);
        for (int h = wid; h < gqa; h += 8) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_qmean[h][lane * 4]);
            float prod = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                prod += __shfl_xor_sync(0xffffffffu, prod, off);
            }
            if (lane == 0 && prod > 0.0f) s_head_act[h] += prod;
        }
        __syncthreads();
        buf = nxt;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int h = 0; h < gqa; ++h) wsum += s_head_act[h];
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        const float unif = 1.0f / float(gqa);
        for (int h = 0; h < gqa; ++h) {
            s_w[h] = (wsum > 0.0f) ? (s_head_act[h] * inv) : unif;
        }
    }
    __syncthreads();

    if (tid < 128) {
        float qf = 0.0f;
        for (int h = 0; h < gqa; ++h) {
            qf += s_w[h] * s_qmean[h][tid];
        }
        d_q_fold_all[size_t(m) * size_t(kvd) + size_t(hk) * 128ULL + size_t(tid)] = qf;
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_score_pages_batched_kernel(
    const float* __restrict__ d_q_fold_all,
    const __half* __restrict__ page_keys,
    const int32_t* __restrict__ d_page_table_all, int page_table_stride,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_batch_pos,
    float* __restrict__ d_scores_all,
    uint8_t* __restrict__ d_coh_all,
    float wavefront_tau,
    int out_pt_stride,
    int n_kv_heads, int topk)
{
    const int m = int(blockIdx.y);
    const int pos = d_batch_pos[m];
    const int n_pages = (pos + 1) >> 7;
    if (n_pages <= topk) return;

    const int slot = d_batch_slots[m];
    const int32_t* d_page_table = d_page_table_all + size_t(slot) * size_t(page_table_stride);
    const int kvd = n_kv_heads * 128;
    const float* d_q_fold = d_q_fold_all + size_t(m) * size_t(kvd);
    float* d_scores = d_scores_all + size_t(m) * size_t(out_pt_stride);
    uint8_t* d_coh = (d_coh_all != nullptr) ? (d_coh_all + size_t(m) * size_t(out_pt_stride)) : nullptr;

    const int wid = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int total_warps = int(gridDim.x) * 8;
    const int warp_g = int(blockIdx.x) * 8 + wid;
    const int local_pages = 4;

    if (n_kv_heads == 2) {
        const float4 q0 = *reinterpret_cast<const float4*>(d_q_fold + size_t(lane) * 8ULL);
        const float4 q1 = *reinterpret_cast<const float4*>(d_q_fold + size_t(lane) * 8ULL + 4ULL);
        for (int p = warp_g; p < n_pages; p += total_warps) {
            if (p == 0 || p >= n_pages - local_pages) {
                if (lane == 0) {
                    d_scores[p] = 1e30f;
                    if (d_coh != nullptr) d_coh[p] = 0u;
                }
                continue;
            }
            const int pid = d_page_table[p];
            const uint4 pk = *reinterpret_cast<const uint4*>(
                page_keys + size_t(pid) * 256ULL + size_t(lane) * 8ULL);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            float s = fmaf(q0.x, f0.x, fmaf(q0.y, f0.y, fmaf(q0.z, f1.x, fmaf(q0.w, f1.y,
                      fmaf(q1.x, f2.x, fmaf(q1.y, f2.y, fmaf(q1.z, f3.x, q1.w * f3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, off);
            }
            if (lane == 0) d_scores[p] = s;
            if (d_coh != nullptr) {
                if (p <= 1) {
                    if (lane == 0) d_coh[p] = 0u;
                } else {
                    const int prev_pid = d_page_table[p - 1];
                    const uint4 pp = *reinterpret_cast<const uint4*>(
                        page_keys + size_t(prev_pid) * 256ULL + size_t(lane) * 8ULL);
                    const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&pp.x));
                    const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&pp.y));
                    const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&pp.z));
                    const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&pp.w));
                    float dot_ab = fmaf(f0.x, g0.x, fmaf(f0.y, g0.y, fmaf(f1.x, g1.x, fmaf(f1.y, g1.y,
                                   fmaf(f2.x, g2.x, fmaf(f2.y, g2.y, fmaf(f3.x, g3.x, f3.y * g3.y)))))));
                    float na = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
                    float nb = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y,
                               fmaf(g2.x, g2.x, fmaf(g2.y, g2.y, fmaf(g3.x, g3.x, g3.y * g3.y)))))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot_ab += __shfl_xor_sync(0xffffffffu, dot_ab, off);
                        na     += __shfl_xor_sync(0xffffffffu, na, off);
                        nb     += __shfl_xor_sync(0xffffffffu, nb, off);
                    }
                    if (lane == 0) {
                        const float cos_val = dot_ab * rsqrtf(na * nb + 1e-12f);
                        d_coh[p] = (cos_val >= wavefront_tau) ? 1u : 0u;
                    }
                }
            }
        }
        return;
    }

    for (int p = warp_g; p < n_pages; p += total_warps) {
        if (p == 0 || p >= n_pages - local_pages) {
            if (lane == 0) {
                d_scores[p] = 1e30f;
                if (d_coh != nullptr) d_coh[p] = 0u;
            }
            continue;
        }
        const int pid = d_page_table[p];
        const __half* pk_base = page_keys + size_t(pid) * size_t(kvd);
        const __half* prev_base = (d_coh != nullptr && p > 1)
            ? (page_keys + size_t(d_page_table[p - 1]) * size_t(kvd))
            : nullptr;
        float s = 0.0f;
        float dot_ab = 0.0f, na = 0.0f, nb = 0.0f;
        for (int hk = 0; hk < n_kv_heads; ++hk) {
            const float4 qv = *reinterpret_cast<const float4*>(d_q_fold + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
            const uint2 pk2 = *reinterpret_cast<const uint2*>(pk_base + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk2.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk2.y));
            s = fmaf(qv.x, f0.x, fmaf(qv.y, f0.y, fmaf(qv.z, f1.x, fmaf(qv.w, f1.y, s))));
            if (prev_base != nullptr) {
                const uint2 pp2 = *reinterpret_cast<const uint2*>(prev_base + size_t(hk) * 128ULL + size_t(lane) * 4ULL);
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&pp2.x));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&pp2.y));
                dot_ab = fmaf(f0.x, g0.x, fmaf(f0.y, g0.y, fmaf(f1.x, g1.x, fmaf(f1.y, g1.y, dot_ab))));
                na     = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, na))));
                nb     = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, nb))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
            if (prev_base != nullptr) {
                dot_ab += __shfl_xor_sync(0xffffffffu, dot_ab, off);
                na     += __shfl_xor_sync(0xffffffffu, na, off);
                nb     += __shfl_xor_sync(0xffffffffu, nb, off);
            }
        }
        if (lane == 0) {
            d_scores[p] = s;
            if (d_coh != nullptr) {
                if (prev_base == nullptr) {
                    d_coh[p] = 0u;
                } else {
                    const float cos_val = dot_ab * rsqrtf(na * nb + 1e-12f);
                    d_coh[p] = (cos_val >= wavefront_tau) ? 1u : 0u;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mg_dosa_select_topk_batched_kernel(
    const float* __restrict__ d_scores_all,
    const uint8_t* __restrict__ d_coh_all,
    const __half* __restrict__ page_keys,
    const __half* __restrict__ page_vals,
    const int32_t* __restrict__ d_page_table_all, int page_table_stride,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_batch_pos,
    int32_t* __restrict__ d_out_page_table_all, int out_pt_stride,
    int32_t* __restrict__ d_out_eff_pos,
    float* __restrict__ d_ff_k_all,
    float* __restrict__ d_ff_v_all,
    float* __restrict__ d_ff_bias_all,
    int n_kv_heads, int topk,
    int enable_wavefront, int enable_adaptive_k, int min_k, int enable_far_field)
{
    const int m = int(blockIdx.y);
    const int pos = d_batch_pos[m];
    const int total_tok = pos + 1;
    const int n_pages = total_tok >> 7;
    const int tid = int(threadIdx.x);
    const int slot = d_batch_slots[m];
    const int32_t* d_page_table = d_page_table_all + size_t(slot) * size_t(page_table_stride);
    int32_t* d_out_page_table = d_out_page_table_all + size_t(m) * size_t(out_pt_stride);

    if (n_pages <= topk) {
        for (int p = tid; p < n_pages; p += 256) {
            d_out_page_table[p] = d_page_table[p];
        }
        if (tid == 0) {
            d_out_eff_pos[m] = pos;
            if (d_ff_bias_all != nullptr) d_ff_bias_all[m] = -1e30f;
        }
        return;
    }

    const float* d_scores = d_scores_all + size_t(m) * size_t(out_pt_stride);
    const uint8_t* d_coh = (d_coh_all != nullptr) ? (d_coh_all + size_t(m) * size_t(out_pt_stride)) : nullptr;
    const int n_cap = (n_pages <= 8192) ? n_pages : 8192;
    __shared__ float s_scores[8192];
    __shared__ uint32_t s_pruned_mask[256];
    __shared__ float s_min_w[8];
    __shared__ float s_max_w[8];
    __shared__ float s_z_w[8];
    __shared__ float s_wz_w[8];
    __shared__ int s_cnt_w[8];
    __shared__ int s_eq_w[8];

    float lmin = 1e20f, lmax = -1e20f;
    int lpinned = 0;
    for (int p = tid; p < n_cap; p += 256) {
        const float v = d_scores[p];
        s_scores[p] = v;
        if (v < 1e29f) {
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        } else {
            ++lpinned;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        lpinned += __shfl_xor_sync(0xffffffffu, lpinned, off);
    }
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_min_w[wid] = lmin;
        s_max_w[wid] = lmax;
        s_cnt_w[wid] = lpinned;
    }
    __syncthreads();
    if (tid == 0) {
        float gmin = s_min_w[0], gmax = s_max_w[0];
        int tot_pinned = s_cnt_w[0];
        for (int w = 1; w < 8; ++w) {
            gmin = fminf(gmin, s_min_w[w]);
            gmax = fmaxf(gmax, s_max_w[w]);
            tot_pinned += s_cnt_w[w];
        }
        s_min_w[0] = gmin;
        s_max_w[0] = gmax;
        s_cnt_w[0] = tot_pinned;
    }
    __syncthreads();

    const float gmin = s_min_w[0];
    const float gmax = s_max_w[0];
    const int n_pinned = s_cnt_w[0];

    // 1. Coherence-Gated Wavefront Expansion
    if (enable_wavefront && d_coh != nullptr && gmin < gmax) {
        constexpr float kAlpha1 = 0.92f;
        constexpr float kAlpha2 = 0.85f;
        for (int p = tid; p < n_cap; p += 256) {
            float v = d_scores[p];
            if (v < 1e29f) {
                if (p >= 1 && d_coh[p] != 0u) {
                    const float s1 = d_scores[p - 1];
                    if (s1 < 1e29f) {
                        v = fmaxf(v, gmin + kAlpha1 * (s1 - gmin));
                    }
                    if (p >= 2 && d_coh[p - 1] != 0u) {
                        const float s2 = d_scores[p - 2];
                        if (s2 < 1e29f) {
                            v = fmaxf(v, gmin + kAlpha2 * (s2 - gmin));
                        }
                    }
                }
                if (p + 1 < n_cap && d_coh[p + 1] != 0u) {
                    const float s1 = d_scores[p + 1];
                    if (s1 < 1e29f) {
                        v = fmaxf(v, gmin + kAlpha1 * (s1 - gmin));
                    }
                    if (p + 2 < n_cap && d_coh[p + 2] != 0u) {
                        const float s2 = d_scores[p + 2];
                        if (s2 < 1e29f) {
                            v = fmaxf(v, gmin + kAlpha2 * (s2 - gmin));
                        }
                    }
                }
                s_scores[p] = v;
            }
        }
        __syncthreads();
    }

    // 2. Thermodynamic Entropy-Adaptive K_dyn
    int eff_topk = topk;
    if (enable_adaptive_k && n_kv_heads > 0 && gmin < gmax) {
        const float temp_scale = 1.0f / (float(n_kv_heads) * 11.313708498984761f);
        float lz = 0.0f, lwz = 0.0f;
        for (int p = tid; p < n_cap; p += 256) {
            const float v = s_scores[p];
            if (v < 1e29f) {
                const float z = (v - gmax) * temp_scale;
                const float w = expf(z);
                lz  += w;
                lwz += w * z;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lz  += __shfl_xor_sync(0xffffffffu, lz, off);
            lwz += __shfl_xor_sync(0xffffffffu, lwz, off);
        }
        if (lane == 0) {
            s_z_w[wid]  = lz;
            s_wz_w[wid] = lwz;
        }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                Z  += s_z_w[w];
                WZ += s_wz_w[w];
            }
            int k_dyn = topk;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(topk, max(min_k, n_pinned + 1));
                k_dyn = int(ceilf(2.2f * eff_support)) + n_pinned;
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > topk) k_dyn = topk;
            }
            s_cnt_w[0] = k_dyn;
        }
        __syncthreads();
        eff_topk = s_cnt_w[0];
    }

    float lo = gmin, hi = gmax;
    for (int it = 0; it < 18; ++it) {
        const float mid = 0.5f * (lo + hi);
        int lcnt = 0;
        for (int p = tid; p < n_cap; p += 256) {
            if (s_scores[p] >= mid) ++lcnt;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lcnt += __shfl_xor_sync(0xffffffffu, lcnt, off);
        }
        if (lane == 0) s_cnt_w[wid] = lcnt;
        __syncthreads();
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_cnt_w[w];
        if (tot >= eff_topk) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float th = lo;

    const int chunk = (n_cap + 255) >> 8;
    const int p_beg = tid * chunk;
    const int p_end = min(n_cap, p_beg + chunk);
    const int len = (p_beg < p_end) ? (p_end - p_beg) : 0;

    uint32_t gt_mask = 0u, eq_mask = 0u;
    int my_gt = 0, my_eq = 0;
    for (int i = 0; i < len; ++i) {
        const float v = s_scores[p_beg + i];
        if (v > th) { gt_mask |= (1u << i); ++my_gt; }
        else if (v == th) { eq_mask |= (1u << i); ++my_eq; }
    }

    int gt_scan = my_gt, eq_scan = my_eq;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g_up = __shfl_up_sync(0xffffffffu, gt_scan, off);
        const int e_up = __shfl_up_sync(0xffffffffu, eq_scan, off);
        if (lane >= off) { gt_scan += g_up; eq_scan += e_up; }
    }
    if (lane == 31) { s_cnt_w[wid] = gt_scan; s_eq_w[wid] = eq_scan; }
    __syncthreads();

    int w_gt_off = 0, w_eq_off = 0, tot_gt = 0, tot_eq = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) { w_gt_off += s_cnt_w[w]; w_eq_off += s_eq_w[w]; }
        tot_gt += s_cnt_w[w];
        tot_eq += s_eq_w[w];
    }
    const int gt_off = w_gt_off + (gt_scan - my_gt);
    const int eq_off = w_eq_off + (eq_scan - my_eq);
    const int eq_budget = (eff_topk > tot_gt) ? (eff_topk - tot_gt) : 0;
    const int prev_eq_keep = (eq_off < eq_budget) ? eq_off : eq_budget;
    const int rem_eq = eq_budget - prev_eq_keep;
    const int my_eq_keep = (my_eq < rem_eq) ? my_eq : rem_eq;

    int out_idx = gt_off + prev_eq_keep;
    int eq_seen = 0;
    uint32_t kept_mask = 0u;
    for (int i = 0; i < len; ++i) {
        const bool is_gt = ((gt_mask >> i) & 1u) != 0u;
        const bool is_eq = ((eq_mask >> i) & 1u) != 0u;
        if (out_idx < eff_topk && (is_gt || (is_eq && eq_seen < my_eq_keep))) {
            d_out_page_table[out_idx++] = d_page_table[p_beg + i];
            kept_mask |= (1u << i);
        }
        if (is_eq) ++eq_seen;
    }
    const uint32_t valid_mask = (len == 32) ? 0xFFFFFFFFu : ((len > 0) ? ((1u << len) - 1u) : 0u);
    s_pruned_mask[tid] = (~kept_mask) & valid_mask;

    if (tid == 0) {
        const int kept = min(eff_topk, tot_gt + tot_eq);
        d_out_eff_pos[m] = (kept << 7) + (total_tok & 127) - 1;
    }

    // 3. Fused Damped Far-Field Background Multipole over pruned pages
    if (enable_far_field && d_ff_k_all != nullptr && d_ff_v_all != nullptr && d_ff_bias_all != nullptr &&
        page_keys != nullptr && page_vals != nullptr && n_kv_heads > 0) {
        __syncthreads();
        const int kvd = n_kv_heads * 128;
        float* d_ff_k = d_ff_k_all + size_t(m) * size_t(kvd);
        float* d_ff_v = d_ff_v_all + size_t(m) * size_t(kvd);
        for (int d = tid; d < kvd; d += 256) {
            float acc_k = 0.0f;
            float acc_v = 0.0f;
            int n_pruned = 0;
            for (int blk = 0; blk < 256; ++blk) {
                uint32_t pm = s_pruned_mask[blk];
                if (pm == 0u) continue;
                const int base_p = blk * chunk;
                while (pm != 0u) {
                    const int bit = __ffs(static_cast<int>(pm)) - 1;
                    pm &= (pm - 1u);
                    const int pid = d_page_table[base_p + bit];
                    const size_t off = size_t(pid) * size_t(kvd) + size_t(d);
                    acc_k += __half2float(page_keys[off]);
                    acc_v += __half2float(page_vals[off]);
                    ++n_pruned;
                }
            }
            if (n_pruned > 0) {
                const float inv = 1.0f / float(n_pruned);
                d_ff_k[d] = acc_k * inv;
                d_ff_v[d] = acc_v * inv;
                if (d == 0) d_ff_bias_all[m] = 0.25f * logf(float(n_pruned) * 128.0f);
            } else if (d == 0) {
                d_ff_bias_all[m] = -1e30f;
            }
        }
    } else if (tid == 0 && d_ff_bias_all != nullptr) {
        d_ff_bias_all[m] = -1e30f;
    }
}

void launch_mg_dosa_select_pages_batched(
    const float* q, const __half* page_keys,
    const int32_t* d_page_table_all, int page_table_stride,
    const int32_t* d_batch_slots, const int32_t* d_batch_pos,
    int32_t* d_out_page_table_all, int out_pt_stride,
    float* d_q_fold_all, float* d_scores_all, int32_t* d_out_eff_pos,
    int M, int n_q_heads, int n_kv_heads, int topk, int max_pages_hint,
    cudaStream_t stream,
    const MgDosaOptions* opts)
{
    if (M <= 0 || topk <= 0 || n_kv_heads <= 0) return;
    const bool en_wf = (opts != nullptr && opts->enable_wavefront && opts->d_coh != nullptr);
    const float wf_tau = (opts != nullptr) ? opts->wavefront_tau : 0.65f;
    const bool en_ak = (opts != nullptr && opts->enable_adaptive_k);
    const int min_k = (opts != nullptr && opts->min_k > 0) ? opts->min_k : 48;
    const bool en_ff = (opts != nullptr && opts->enable_far_field &&
                        opts->page_vals != nullptr && opts->d_ff_k != nullptr &&
                        opts->d_ff_v != nullptr && opts->d_ff_bias != nullptr);

    mg_dosa_fold_query_batched_kernel<<<dim3(n_kv_heads, M), 256, 0, stream>>>(
        q, page_keys, d_page_table_all, page_table_stride,
        d_batch_slots, d_batch_pos, d_q_fold_all, n_q_heads, n_kv_heads, topk);
    const int score_blks = std::min(128, std::max(1, (max_pages_hint + 7) / 8));
    mg_dosa_score_pages_batched_kernel<<<dim3(score_blks, M), 256, 0, stream>>>(
        d_q_fold_all, page_keys, d_page_table_all, page_table_stride,
        d_batch_slots, d_batch_pos, d_scores_all,
        en_wf ? opts->d_coh : nullptr, wf_tau,
        out_pt_stride, n_kv_heads, topk);
    mg_dosa_select_topk_batched_kernel<<<dim3(1, M), 256, 0, stream>>>(
        d_scores_all, en_wf ? opts->d_coh : nullptr,
        page_keys, en_ff ? opts->page_vals : nullptr,
        d_page_table_all, page_table_stride,
        d_batch_slots, d_batch_pos, d_out_page_table_all, out_pt_stride,
        d_out_eff_pos,
        en_ff ? opts->d_ff_k : nullptr,
        en_ff ? opts->d_ff_v : nullptr,
        (opts != nullptr) ? opts->d_ff_bias : nullptr,
        n_kv_heads, topk,
        en_wf ? 1 : 0, en_ak ? 1 : 0, min_k, en_ff ? 1 : 0);
}

template <int V_BITS>
__global__ __launch_bounds__(256)
void mg_gqa_attention_d128_batched_gqa16_kvarn_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const __half* __restrict__ k_tail_base,
    const __half* __restrict__ v_tail_base,
    size_t tail_slot_stride,
    const int32_t* __restrict__ d_page_table,
    int page_table_stride,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_eff_pos,
    int pt_indexed_by_m,
    float* __restrict__ d_partial,
    int split_k,
    int n_q_heads,
    int n_kv_heads,
    const float* __restrict__ d_ff_k = nullptr,
    const float* __restrict__ d_ff_v = nullptr,
    const float* __restrict__ d_ff_bias = nullptr)
{
    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int m        = int(blockIdx.x);
    const int hk       = int(blockIdx.y);
    const int split_id = int(blockIdx.z);
    const int warp     = int(threadIdx.x) >> 5;
    const int lane     = int(threadIdx.x) & 31;

    const int slot = d_batch_slots[m];
    const int q_pos = (d_eff_pos != nullptr) ? d_eff_pos[m] : d_batch_pos[m];
    const int total_tokens = q_pos + 1;
    const int total_full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;

    const int32_t* pt = d_page_table + size_t(pt_indexed_by_m ? m : slot) * size_t(page_table_stride);
    const __half* k_tail = k_tail_base + size_t(slot) * tail_slot_stride;
    const __half* v_tail = v_tail_base + size_t(slot) * tail_slot_stride;

    constexpr float kScale = 0.08838834764831844f;
    float q_unrot[2][4];
    float q_rot[2][4];
    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int hq = hk * 16 + warp * 2 + pr;
        const size_t q_base = (size_t(m) * size_t(n_q_heads) + size_t(hq)) * D;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qv = q[q_base + size_t(lane * 4 + i)] * kScale;
            q_unrot[pr][i] = qv;
            q_rot[pr][i] = qv;
        }
        kvarn::fwht_warp<D>(q_rot[pr], lane);
    }

    __shared__ __half s_kv[8][D];

    float m_max[2] = {-1e30f, -1e30f};
    float l_sum[2] = {0.0f, 0.0f};
    float out_rot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float out_unrot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;

    for (int p = split_id; p < total_full_pages; p += split_k) {
        const int pid = pt[p];
        const uint8_t* tbase = kvarn_tiles + size_t(pid) * tile_stride + size_t(hk) * tile_bytes;
        const uint8_t* k_packed = tbase + L.k_packed_off;
        const __half* k_s_col = reinterpret_cast<const __half*>(tbase + L.k_s_col_off);
        const __half* k_zp    = reinterpret_cast<const __half*>(tbase + L.k_zp_off);
        const __half* k_s_row = reinterpret_cast<const __half*>(tbase + L.k_s_row_off);
        const uint8_t* v_packed = tbase + L.v_packed_off;
        const __half* v_s_col = reinterpret_cast<const __half*>(tbase + L.v_s_col_off);
        const __half* v_s_row = reinterpret_cast<const __half*>(tbase + L.v_s_row_off);
        const __half* v_zp    = reinterpret_cast<const __half*>(tbase + L.v_zp_off);

        float ksc[4], kzp[4], vsc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            ksc[i] = __half2float(k_s_col[d]);
            kzp[i] = __half2float(k_zp[d]);
            vsc[i] = __half2float(v_s_col[d]);
        }

        for (int g0 = 0; g0 < G; g0 += 8) {
            const int g = g0 + warp;
            {
                const float ksr = __half2float(k_s_row[g]);
                const uint16_t kp = reinterpret_cast<const uint16_t*>(k_packed + size_t(g) * L.k_row_bytes)[lane];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float qk = float((kp >> (i * 4)) & 0xFu);
                    s_kv[warp][lane * 4 + i] = __float2half((qk * ksc[i] + kzp[i]) * ksr);
                }
            }
            __syncthreads();

            float scores[2][8];
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                float sub_max = -1e30f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float kd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kd += q_rot[pr][i] * __half2float(s_kv[j][lane * 4 + i]);
                    }
                    kd = warp_reduce_sum32(kd);
                    kd = __shfl_sync(0xFFFFFFFFu, kd, 0);
                    scores[pr][j] = kd;
                    sub_max = fmaxf(sub_max, kd);
                }
                const float m_new = fmaxf(m_max[pr], sub_max);
                const float alpha = (m_max[pr] > -1e20f) ? __expf(m_max[pr] - m_new) : 0.0f;
                l_sum[pr] *= alpha;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_rot[pr][i] *= alpha;
                    out_unrot[pr][i] *= alpha;
                }
                m_max[pr] = m_new;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float prob = __expf(scores[pr][j] - m_new);
                    scores[pr][j] = prob;
                    l_sum[pr] += prob;
                }
            }
            __syncthreads();

            {
                const float vsr = __half2float(v_s_row[g]);
                const float vzp = __half2float(v_zp[g]);
                const uint8_t* vrow = v_packed + size_t(g) * L.v_row_bytes;
                if constexpr (V_BITS == 2) {
                    const uint8_t vp = vrow[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float qv = float((vp >> (i * 2)) & 0x3u);
                        s_kv[warp][lane * 4 + i] = __float2half((qv * vsr + vzp) * vsc[i]);
                    }
                } else {
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(vrow)[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float qv = float((vp >> (i * 4)) & 0xFu);
                        s_kv[warp][lane * 4 + i] = __float2half((qv * vsr + vzp) * vsc[i]);
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float prob = scores[pr][j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_rot[pr][i] += prob * __half2float(s_kv[j][lane * 4 + i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (split_id == 0 && tail_tokens > 0) {
        const int kvd = n_kv_heads * D;
        for (int g0 = 0; g0 < tail_tokens; g0 += 8) {
            const int cnt = min(8, tail_tokens - g0);
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                float scores[8];
                float sub_max = -1e30f;
                for (int j = 0; j < cnt; ++j) {
                    const size_t kv_off = size_t(g0 + j) * size_t(kvd) + size_t(hk) * D + size_t(lane * 4);
                    float kd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kd += q_unrot[pr][i] * __half2float(k_tail[kv_off + size_t(i)]);
                    }
                    kd = warp_reduce_sum32(kd);
                    kd = __shfl_sync(0xFFFFFFFFu, kd, 0);
                    scores[j] = kd;
                    sub_max = fmaxf(sub_max, kd);
                }
                const float m_new = fmaxf(m_max[pr], sub_max);
                const float alpha = (m_max[pr] > -1e20f) ? __expf(m_max[pr] - m_new) : 0.0f;
                l_sum[pr] *= alpha;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_rot[pr][i] *= alpha;
                    out_unrot[pr][i] *= alpha;
                }
                m_max[pr] = m_new;
                for (int j = 0; j < cnt; ++j) {
                    const float prob = __expf(scores[j] - m_new);
                    l_sum[pr] += prob;
                    const size_t kv_off = size_t(g0 + j) * size_t(kvd) + size_t(hk) * D + size_t(lane * 4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_unrot[pr][i] += prob * __half2float(v_tail[kv_off + size_t(i)]);
                    }
                }
            }
        }
    }

    if (split_id == 0 && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr) {
        const float ff_bias = d_ff_bias[m];
        if (ff_bias > -1e20f) {
            const size_t ff_off = (size_t(m) * size_t(n_kv_heads) + size_t(hk)) * D + size_t(lane * 4);
            float ffk[4], ffv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ffk[i] = d_ff_k[ff_off + size_t(i)];
                ffv[i] = d_ff_v[ff_off + size_t(i)];
            }
            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                float kd = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) kd += q_unrot[pr][i] * ffk[i];
                kd = warp_reduce_sum32(kd);
                kd = __shfl_sync(0xFFFFFFFFu, kd, 0) + ff_bias;
                const float m_new = fmaxf(m_max[pr], kd);
                const float alpha = (m_max[pr] > -1e20f) ? __expf(m_max[pr] - m_new) : 0.0f;
                const float prob = __expf(kd - m_new);
                l_sum[pr] = l_sum[pr] * alpha + prob;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_rot[pr][i] *= alpha;
                    out_unrot[pr][i] = out_unrot[pr][i] * alpha + prob * ffv[i];
                }
                m_max[pr] = m_new;
            }
        }
    }

    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int hq = hk * 16 + warp * 2 + pr;
        kvarn::fwht_warp<D>(out_rot[pr], lane);
        const size_t p_off = ((size_t(m) * size_t(n_q_heads) + size_t(hq)) * size_t(split_k) + size_t(split_id)) * (D + 2);
        const float inv_l = (l_sum[pr] > 0.0f) ? (1.0f / l_sum[pr]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_partial[p_off + size_t(lane * 4 + i)] = (out_rot[pr][i] + out_unrot[pr][i]) * inv_l;
        }
        if (lane == 0) {
            d_partial[p_off + D]     = m_max[pr];
            d_partial[p_off + D + 1] = l_sum[pr];
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
template <int V_BITS>
__global__ __launch_bounds__(128)
void mg_gqa_attention_d128_batched_gqa16_kvarn_wmma_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    size_t tile_bytes,
    const __half* __restrict__ k_tail_base,
    const __half* __restrict__ v_tail_base,
    size_t tail_slot_stride,
    const int32_t* __restrict__ d_page_table,
    int page_table_stride,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_eff_pos,
    int pt_indexed_by_m,
    float* __restrict__ d_partial,
    int split_k,
    int n_q_heads,
    int n_kv_heads,
    const float* __restrict__ d_ff_k = nullptr,
    const float* __restrict__ d_ff_v = nullptr,
    const float* __restrict__ d_ff_bias = nullptr)
{
    typedef short    wmma_bf16x16_t __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t   __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t   __attribute__((ext_vector_type(8)));

    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    constexpr float kScale = 0.08838834764831844f;

    const int m        = int(blockIdx.x);
    const int hk       = int(blockIdx.y);
    const int split_id = int(blockIdx.z);
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5; // 0..3
    const int lane     = tid & 31;
    const int l16      = lane & 15;
    const int hi       = lane >> 4;

    const int slot = d_batch_slots[m];
    const int q_pos = (d_eff_pos != nullptr) ? d_eff_pos[m] : d_batch_pos[m];
    const int total_tokens = q_pos + 1;
    const int total_full_pages = total_tokens >> 7;
    const int tail_tokens = total_tokens & 127;

    const int32_t* pt = d_page_table + size_t(pt_indexed_by_m ? m : slot) * size_t(page_table_stride);
    const __half* k_tail = k_tail_base + size_t(slot) * tail_slot_stride;
    const __half* v_tail = v_tail_base + size_t(slot) * tail_slot_stride;

    __shared__ union {
        union {
            __nv_bfloat16 k[16][136];
            __nv_bfloat16 v[128][24];
        } kv[4];
        float merge_o[4][8][128];
        float q_rot[16][128];
    } s_buf;
    __shared__ __nv_bfloat16 s_P[4][16][24];
    __shared__ float s_merge_m[4][16];
    __shared__ float s_merge_l[4][16];

    auto load_lds_bf16 = [](const __nv_bfloat16* p) -> wmma_bf16x16_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_bf16x16_t, v);
    };

    // Load 16 Q heads (4 per warp), scale + FWHT into s_buf.q_rot, keep unrotated Q for tail.
    float q_unrot[4][4];
    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        const int hr = warp * 4 + pr;
        const int hq = hk * 16 + hr;
        const float* qp = q + (size_t(m) * size_t(n_q_heads) + size_t(hq)) * D;
        float qr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qv = qp[lane * 4 + i] * kScale;
            q_unrot[pr][i] = qv;
            qr[i] = qv;
        }
        kvarn::fwht_warp<D>(qr, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_buf.q_rot[hr][lane * 4 + i] = qr[i];
        }
    }
    ::hf::nefon_lds_barrier();

    wmma_bf16x16_t q_bf16[8];
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        wmma_u32x8_t qv;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f0 = s_buf.q_rot[l16][kc * 16 + j * 4 + 0];
            const float f1 = s_buf.q_rot[l16][kc * 16 + j * 4 + 1];
            const float f2 = s_buf.q_rot[l16][kc * 16 + j * 4 + 2];
            const float f3 = s_buf.q_rot[l16][kc * 16 + j * 4 + 3];
            const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(f0), __float2bfloat16(f1));
            const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(f2), __float2bfloat16(f3));
            qv[j * 2 + 0] = *reinterpret_cast<const uint32_t*>(&b0);
            qv[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b1);
        }
        q_bf16[kc] = __builtin_bit_cast(wmma_bf16x16_t, qv);
    }
    ::hf::nefon_lds_barrier();

    float m_max[8];
    float l_sum[8];
    wmma_f32x8_t o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const size_t tile_stride = size_t(n_kv_heads) * tile_bytes;

    // Each page has 128 tokens = 2 passes x 4 warps x 16 tokens.
    // Each warp independently processes its own 16-token slice using private LDS slices.
    for (int p = split_id; p < total_full_pages; p += split_k) {
        const int pid = pt[p];
        const uint8_t* tbase = kvarn_tiles + size_t(pid) * tile_stride + size_t(hk) * tile_bytes;
        const __half* k_s_col = reinterpret_cast<const __half*>(tbase + L.k_s_col_off);
        const __half* k_zp    = reinterpret_cast<const __half*>(tbase + L.k_zp_off);
        const __half* k_s_row = reinterpret_cast<const __half*>(tbase + L.k_s_row_off);
        const __half* v_s_col = reinterpret_cast<const __half*>(tbase + L.v_s_col_off);
        const __half* v_s_row = reinterpret_cast<const __half*>(tbase + L.v_s_row_off);
        const __half* v_zp    = reinterpret_cast<const __half*>(tbase + L.v_zp_off);

        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int g_base = pass * 64 + warp * 16;
            const int g = g_base + l16;
            const float ksr = __half2float(k_s_row[g]);
            const uint8_t* krow = tbase + L.k_packed_off + size_t(g) * L.k_row_bytes + size_t(hi) * 32;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d_base = hi * 64 + c * 8;
                const uint32_t kp = *reinterpret_cast<const uint32_t*>(krow + c * 4);
                uint4 ku;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d0 = d_base + j * 2;
                    const float k0 = (float((kp >> (j * 8 + 0)) & 0xFu) * __half2float(k_s_col[d0 + 0]) + __half2float(k_zp[d0 + 0])) * ksr;
                    const float k1 = (float((kp >> (j * 8 + 4)) & 0xFu) * __half2float(k_s_col[d0 + 1]) + __half2float(k_zp[d0 + 1])) * ksr;
                    const __nv_bfloat162 kb = __halves2bfloat162(__float2bfloat16(k0), __float2bfloat16(k1));
                    reinterpret_cast<uint32_t*>(&ku)[j] = *reinterpret_cast<const uint32_t*>(&kb);
                }
                *reinterpret_cast<uint4*>(&s_buf.kv[warp].k[l16][d_base]) = ku;
                if ((c & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            __syncwarp();

            wmma_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const wmma_bf16x16_t kb = load_lds_bf16(&s_buf.kv[warp].k[l16][kc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_bf16[kc], kb, s_acc);
                if ((kc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = s_acc[i];
                float tmax = s;
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
                const float new_max = fmaxf(m_max[i], tmax);
                const float alpha = (m_max[i] > -1e20f) ? __expf(m_max[i] - new_max) : 0.0f;
                const float p_val = __expf(s - new_max);
                float tsum = p_val;
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
                l_sum[i] = l_sum[i] * alpha + tsum;
                m_max[i] = new_max;
                #pragma unroll
                for (int dc = 0; dc < 8; ++dc) o_acc[dc][i] *= alpha;
                s_P[warp][2 * i + hi][l16] = __float2bfloat16(p_val);
            }
            __syncwarp();

            // Overwrite private s_buf.kv[warp].v with this warp's 16 V tokens.
            const float vsr = __half2float(v_s_row[g]);
            const float vzp = __half2float(v_zp[g]);
            if constexpr (V_BITS == 2) {
                const uint8_t* vrow = tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + size_t(hi) * 16;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d_base = hi * 64 + c * 8;
                    const uint16_t vp = *reinterpret_cast<const uint16_t*>(vrow + c * 2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float vv = (float((vp >> (j * 2)) & 0x3u) * vsr + vzp) * __half2float(v_s_col[d_base + j]);
                        s_buf.kv[warp].v[d_base + j][l16] = __float2bfloat16(vv);
                    }
                    if ((c & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                const uint8_t* vrow = tbase + L.v_packed_off + size_t(g) * L.v_row_bytes + size_t(hi) * 32;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d_base = hi * 64 + c * 8;
                    const uint32_t vp = *reinterpret_cast<const uint32_t*>(vrow + c * 4);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float vv = (float((vp >> (j * 4)) & 0xFu) * vsr + vzp) * __half2float(v_s_col[d_base + j]);
                        s_buf.kv[warp].v[d_base + j][l16] = __float2bfloat16(vv);
                    }
                    if ((c & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncwarp();

            const wmma_bf16x16_t pa = load_lds_bf16(&s_P[warp][l16][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const wmma_bf16x16_t vb = load_lds_bf16(&s_buf.kv[warp].v[dc * 16 + l16][0]);
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa, vb, o_acc[dc]);
                if ((dc & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            __syncwarp();
        }
    }

    // Store per-warp (m_max, l_sum) for all 16 heads.
    if (l16 == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_merge_m[warp][2 * i + hi] = m_max[i];
            s_merge_l[warp][2 * i + hi] = l_sum[i];
        }
    }
    ::hf::nefon_lds_barrier();

    // Merge 4 warps into per-warp 4 Q heads (2 passes of 8 heads to keep LDS <= 28 KiB).
    float m_final[4];
    float l_final[4];
    float out_vec[4][4];
    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        m_final[pr] = -1e30f;
        l_final[pr] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out_vec[pr][i] = 0.0f;
    }

    #pragma unroll
    for (int half_h = 0; half_h < 2; ++half_h) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ii = half_h * 4 + i;
            const int hr_local = 2 * i + hi;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                s_buf.merge_o[warp][hr_local][dc * 16 + l16] = o_acc[dc][ii];
            }
        }
        ::hf::nefon_lds_barrier();

        // Warps 0,1 own half_h==0 (heads 0..7); warps 2,3 own half_h==1 (heads 8..15).
        if ((warp >> 1) == half_h) {
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int hr_local = (warp & 1) * 4 + pr;
                const int hr = half_h * 8 + hr_local;
                float mf = -1e30f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) mf = fmaxf(mf, s_merge_m[w][hr]);
                float lf = 0.0f;
                float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (mf > -1e20f) {
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float lw = s_merge_l[w][hr];
                        if (lw > 0.0f) {
                            const float sc = __expf(s_merge_m[w][hr] - mf);
                            lf += lw * sc;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                acc4[i] += s_buf.merge_o[w][hr_local][lane * 4 + i] * sc;
                            }
                        }
                    }
                }
                m_final[pr] = mf;
                l_final[pr] = lf;
                #pragma unroll
                for (int i = 0; i < 4; ++i) out_vec[pr][i] = acc4[i];
            }
        }
        ::hf::nefon_lds_barrier();
    }

    // Inverse-FWHT merged rotated output to unrotated space.
    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        if (l_final[pr] > 0.0f) {
            kvarn::fwht_warp<D>(out_vec[pr], lane);
        }
    }

    // Unrotated FP16 tail tokens (handled by split_id == 0).
    if (split_id == 0 && tail_tokens > 0) {
        const int kvd = n_kv_heads * D;
        for (int g0 = 0; g0 < tail_tokens; g0 += 8) {
            const int cnt = min(8, tail_tokens - g0);
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                float scores[8];
                float sub_max = -1e30f;
                for (int j = 0; j < cnt; ++j) {
                    const size_t kv_off = size_t(g0 + j) * size_t(kvd) + size_t(hk) * D + size_t(lane * 4);
                    float kd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kd += q_unrot[pr][i] * __half2float(k_tail[kv_off + size_t(i)]);
                    }
                    kd = warp_reduce_sum32(kd);
                    kd = __shfl_sync(0xFFFFFFFFu, kd, 0);
                    scores[j] = kd;
                    sub_max = fmaxf(sub_max, kd);
                }
                const float m_new = fmaxf(m_final[pr], sub_max);
                const float alpha = (m_final[pr] > -1e20f) ? __expf(m_final[pr] - m_new) : 0.0f;
                l_final[pr] *= alpha;
                #pragma unroll
                for (int i = 0; i < 4; ++i) out_vec[pr][i] *= alpha;
                m_final[pr] = m_new;
                for (int j = 0; j < cnt; ++j) {
                    const float prob = __expf(scores[j] - m_new);
                    l_final[pr] += prob;
                    const size_t kv_off = size_t(g0 + j) * size_t(kvd) + size_t(hk) * D + size_t(lane * 4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out_vec[pr][i] += prob * __half2float(v_tail[kv_off + size_t(i)]);
                    }
                }
            }
        }
    }

    if (split_id == 0 && d_ff_k != nullptr && d_ff_v != nullptr && d_ff_bias != nullptr) {
        const float ff_bias = d_ff_bias[m];
        if (ff_bias > -1e20f) {
            const size_t ff_off = (size_t(m) * size_t(n_kv_heads) + size_t(hk)) * D + size_t(lane * 4);
            float ffk[4], ffv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ffk[i] = d_ff_k[ff_off + size_t(i)];
                ffv[i] = d_ff_v[ff_off + size_t(i)];
            }
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                float kd = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) kd += q_unrot[pr][i] * ffk[i];
                kd = warp_reduce_sum32(kd);
                kd = __shfl_sync(0xFFFFFFFFu, kd, 0) + ff_bias;
                const float m_new = fmaxf(m_final[pr], kd);
                const float alpha = (m_final[pr] > -1e20f) ? __expf(m_final[pr] - m_new) : 0.0f;
                const float prob = __expf(kd - m_new);
                l_final[pr] = l_final[pr] * alpha + prob;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_vec[pr][i] = out_vec[pr][i] * alpha + prob * ffv[i];
                }
                m_final[pr] = m_new;
            }
        }
    }

    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        const int hq = hk * 16 + warp * 4 + pr;
        const size_t p_off = ((size_t(m) * size_t(n_q_heads) + size_t(hq)) * size_t(split_k) + size_t(split_id)) * (D + 2);
        const float inv_l = (l_final[pr] > 0.0f) ? (1.0f / l_final[pr]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_partial[p_off + size_t(lane * 4 + i)] = out_vec[pr][i] * inv_l;
        }
        if (lane == 0) {
            d_partial[p_off + D]     = m_final[pr];
            d_partial[p_off + D + 1] = l_final[pr];
        }
    }
}
#endif

void launch_mg_gqa_attention_batched_kvarn(
    const float* q, const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail_base, const __half* v_tail_base, size_t tail_slot_stride,
    const int32_t* d_page_table, int page_table_stride,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    const float* gate, float* out, float* d_partial,
    int M, int n_q_heads, int n_kv_heads, int v_bits,
    cudaStream_t stream,
    const int32_t* d_eff_pos,
    bool pt_indexed_by_m,
    int8_t* out_i8, float* out_scale, float* out_sum,
    bool out_i8_per128,
    const float* d_ff_k,
    const float* d_ff_v,
    const float* d_ff_bias)
{
    if (M <= 0 || d_partial == nullptr) return;
    const int split_k = (M <= 8) ? 16 : 8;
    dim3 grid(M, n_kv_heads, split_k);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    static const bool use_wmma = (std::getenv("NEFON_NO_BATCH_KVARN_WMMA") == nullptr);
    if (use_wmma && n_q_heads == n_kv_heads * 16) {
        if (v_bits == 2) {
            mg_gqa_attention_d128_batched_gqa16_kvarn_wmma_kernel<2><<<grid, 128, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail_base, v_tail_base, tail_slot_stride,
                d_page_table, page_table_stride, d_batch_pos, d_batch_slots,
                d_eff_pos, pt_indexed_by_m ? 1 : 0, d_partial, split_k, n_q_heads, n_kv_heads,
                d_ff_k, d_ff_v, d_ff_bias);
        } else {
            mg_gqa_attention_d128_batched_gqa16_kvarn_wmma_kernel<4><<<grid, 128, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail_base, v_tail_base, tail_slot_stride,
                d_page_table, page_table_stride, d_batch_pos, d_batch_slots,
                d_eff_pos, pt_indexed_by_m ? 1 : 0, d_partial, split_k, n_q_heads, n_kv_heads,
                d_ff_k, d_ff_v, d_ff_bias);
        }
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, nullptr, n_q_heads, split_k, nullptr, out_i8, out_scale, out_sum,
            0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
        return;
    }
#endif
    if (v_bits == 2) {
        mg_gqa_attention_d128_batched_gqa16_kvarn_kernel<2><<<grid, 256, 0, stream>>>(
            q, kvarn_tiles, tile_bytes, k_tail_base, v_tail_base, tail_slot_stride,
            d_page_table, page_table_stride, d_batch_pos, d_batch_slots,
            d_eff_pos, pt_indexed_by_m ? 1 : 0, d_partial, split_k, n_q_heads, n_kv_heads,
            d_ff_k, d_ff_v, d_ff_bias);
    } else {
        mg_gqa_attention_d128_batched_gqa16_kvarn_kernel<4><<<grid, 256, 0, stream>>>(
            q, kvarn_tiles, tile_bytes, k_tail_base, v_tail_base, tail_slot_stride,
            d_page_table, page_table_stride, d_batch_pos, d_batch_slots,
            d_eff_pos, pt_indexed_by_m ? 1 : 0, d_partial, split_k, n_q_heads, n_kv_heads,
            d_ff_k, d_ff_v, d_ff_bias);
    }
    mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
        d_partial, gate, out, nullptr, n_q_heads, split_k, nullptr, out_i8, out_scale, out_sum,
        0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
}

void launch_mg_dosa_select_pages(
    const float* q, const __half* page_keys,
    const int32_t* d_page_table, int32_t* d_out_page_table,
    float* d_q_fold, float* d_scores, int32_t* d_out_eff_past_len,
    int past_len, const int32_t* d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk,
    cudaStream_t stream,
    const MgDosaOptions* opts)
{
    if (M <= 0 || topk <= 0 || n_kv_heads <= 0) return;
    const int n_pages_hint = (d_past_len != nullptr) ? 8192 : ((past_len + M) >> 7);
    if (d_past_len == nullptr && n_pages_hint <= topk) return;
    const bool en_wf = (opts != nullptr && opts->enable_wavefront && opts->d_coh != nullptr);
    const float wf_tau = (opts != nullptr) ? opts->wavefront_tau : 0.65f;
    const bool en_ak = (opts != nullptr && opts->enable_adaptive_k);
    const int min_k = (opts != nullptr && opts->min_k > 0) ? opts->min_k : 48;
    const bool en_ff = (opts != nullptr && opts->enable_far_field &&
                        opts->page_vals != nullptr && opts->d_ff_k != nullptr &&
                        opts->d_ff_v != nullptr && opts->d_ff_bias != nullptr);

    mg_dosa_fold_query_kernel<<<n_kv_heads, 256, 0, stream>>>(
        q, page_keys, d_page_table, d_q_fold, past_len, d_past_len, M, n_q_heads, n_kv_heads, topk);
    const int score_blks = std::min(256, std::max(1, (n_pages_hint + 7) / 8));
    mg_dosa_score_pages_kernel<<<score_blks, 256, 0, stream>>>(
        d_q_fold, page_keys, d_page_table, d_scores,
        en_wf ? opts->d_coh : nullptr, wf_tau,
        past_len, d_past_len, M, n_kv_heads, topk);
    mg_dosa_select_topk_kernel<<<1, 256, 0, stream>>>(
        d_scores, en_wf ? opts->d_coh : nullptr,
        page_keys, en_ff ? opts->page_vals : nullptr,
        d_page_table, d_out_page_table, d_out_eff_past_len,
        en_ff ? opts->d_ff_k : nullptr,
        en_ff ? opts->d_ff_v : nullptr,
        (opts != nullptr) ? opts->d_ff_bias : nullptr,
        past_len, d_past_len, M, n_kv_heads, topk,
        en_wf ? 1 : 0, en_ak ? 1 : 0, min_k, en_ff ? 1 : 0);
}

void launch_mg_gqa_attention_kvarn(
    const float* q, const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail, const __half* v_tail,
    const int32_t* d_page_table, float* out,
    int past_len, int M, int n_q_heads, int n_kv_heads, int v_bits,
    cudaStream_t stream, const float* gate, float* d_partial,
    __nv_bfloat16* out_bf16, __half* out_f16, const int32_t* d_past_len,
    const uint32_t* d_tree_mask,
    int8_t* out_i8, float* out_scale, float* out_sum,
    const float* d_kv_logit_bias,
    bool out_i8_per128,
    const float* d_ff_k,
    const float* d_ff_v,
    const float* d_ff_bias)
{
    if (M <= 0) return;
    auto finish_i8_fallback = [&]() {
        if (out_i8 != nullptr && out_scale != nullptr && out != nullptr) {
            launch_mg_f32_to_i8(out, out_i8, out_scale, out_sum, M, n_q_heads * 128, stream, out_i8_per128);
        }
    };
    const int total_full_pages = (past_len + M) >> 7;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M > 16 && total_full_pages >= 4 &&
        n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16 &&
        d_past_len == nullptr && d_tree_mask == nullptr && std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
        const bool use_f16 = (std::getenv("NEFON_NO_WMMA_F16_ATTN") == nullptr);
        if (M >= 256 || d_partial == nullptr) {
            dim3 grid((M + 7) / 8, n_kv_heads, 1);
            if (v_bits == 2) {
                if (use_f16) {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, true, true><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                        gate, out, out_bf16, out_f16, d_kv_logit_bias, 0,
                        d_ff_k, d_ff_v, d_ff_bias);
                } else {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, true, false><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                        gate, out, out_bf16, out_f16, d_kv_logit_bias, 0,
                        d_ff_k, d_ff_v, d_ff_bias);
                }
            } else {
                if (use_f16) {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, true, true><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                        gate, out, out_bf16, out_f16, d_kv_logit_bias, 0,
                        d_ff_k, d_ff_v, d_ff_bias);
                } else {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, true, false><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                        gate, out, out_bf16, out_f16, d_kv_logit_bias, 0,
                        d_ff_k, d_ff_v, d_ff_bias);
                }
            }
            finish_i8_fallback();
            return;
        }
        const int split_k = (M <= 32) ? 16 : ((M <= 64) ? 8 : ((M <= 128) ? 4 : 2));
        dim3 grid((M + 7) / 8, n_kv_heads, split_k);
        if (v_bits == 2) {
            if (use_f16) {
                mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, false, true><<<grid, 256, 0, stream>>>(
                    q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                    d_partial, split_k, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                    nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, 0,
                    d_ff_k, d_ff_v, d_ff_bias);
            } else {
                mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, false, false><<<grid, 256, 0, stream>>>(
                    q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                    d_partial, split_k, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                    nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, 0,
                    d_ff_k, d_ff_v, d_ff_bias);
            }
        } else {
            if (use_f16) {
                mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, false, true><<<grid, 256, 0, stream>>>(
                    q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                    d_partial, split_k, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                    nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, 0,
                    d_ff_k, d_ff_v, d_ff_bias);
            } else {
                mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, false, false><<<grid, 256, 0, stream>>>(
                    q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                    d_partial, split_k, past_len, nullptr, M, n_q_heads, n_kv_heads, nullptr,
                    nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, 0,
                    d_ff_k, d_ff_v, d_ff_bias);
            }
        }
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
            0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
        return;
    }
#endif
    if (M > 16 && total_full_pages >= 4 &&
        n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16 &&
        d_past_len == nullptr && d_tree_mask == nullptr) {
        // NOTE: Do not recursively chunk M into M<=16 sub-calls. Sub-calls with (past_len + m0, mc=16)
        // compute total_full_pages = (past_len + m0 + 16) >> 7 instead of (past_len + M) >> 7, which
        // mis-indexes k_tail/v_tail whenever (past_len + M) crosses a 128-token page boundary.
        dim3 grid((M + 1) / 2, n_kv_heads, 1);
        if (v_bits == 2) {
            mg_gqa_attention_d128_gqa16_kvarn_kernel<2, false><<<grid, 256, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads,
                d_tree_mask, d_kv_logit_bias, d_ff_k, d_ff_v, d_ff_bias);
        } else {
            mg_gqa_attention_d128_gqa16_kvarn_kernel<4, false><<<grid, 256, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, nullptr, 1, past_len, nullptr, M, n_q_heads, n_kv_heads,
                d_tree_mask, d_kv_logit_bias, d_ff_k, d_ff_v, d_ff_bias);
        }
        finish_i8_fallback();
        return;
    }
    if (M >= 2 && M <= 32 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16 &&
        d_partial != nullptr) {
        const auto& gprof = ::hf::nefon_gpu_profile();
        const bool allow_sk32 = (gprof.attn_base_sk >= 32) && (std::getenv("NEFON_NO_KVARN_SK32") == nullptr);
        const int split_k = gprof.is_small_uma
            ? (d_past_len ? 8 : ((total_full_pages >= 512) ? 16 : 8))
            : (allow_sk32
                ? (d_past_len ? 32 : ((total_full_pages >= 64) ? 32 : ((total_full_pages >= 16) ? 16 : 8)))
                : (d_past_len ? gprof.attn_base_sk
                              : ((total_full_pages >= 512) ? std::min(32, gprof.attn_base_sk * 2)
                                                           : ((total_full_pages >= 8) ? gprof.attn_base_sk : 8))));
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (std::getenv("NEFON_NO_WMMA_ATTN") == nullptr) {
            const int use_ask = (std::getenv("NEFON_NO_ACTIVE_SPLITK") == nullptr) ? 1 : 0;
            // FP16 KVarN WMMA now compiles with 0 spills on both gfx1100 and gfx1150 (vgpr=249..250);
            // keep NEFON_NO_WMMA_F16_ATTN=1 as opt-out toggle to fall back to BF16 WMMA.
            const bool use_f16 = (std::getenv("NEFON_NO_WMMA_F16_ATTN") == nullptr);
            dim3 grid((M + 7) / 8, n_kv_heads, split_k);
            if (v_bits == 2) {
                if (use_f16) {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, false, true><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask,
                        nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask,
                        d_ff_k, d_ff_v, d_ff_bias);
                } else {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<2, false, false><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask,
                        nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask,
                        d_ff_k, d_ff_v, d_ff_bias);
                }
            } else {
                if (use_f16) {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, false, true><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask,
                        nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask,
                        d_ff_k, d_ff_v, d_ff_bias);
                } else {
                    mg_gqa_attention_d128_gqa16_kvarn_wmma_kernel<4, false, false><<<grid, 256, 0, stream>>>(
                        q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table,
                        d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask,
                        nullptr, nullptr, nullptr, nullptr, d_kv_logit_bias, use_ask,
                        d_ff_k, d_ff_v, d_ff_bias);
                }
            }
            mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
                d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
                use_ask ? 2 : 0, past_len, d_past_len, M, 0, nullptr, out_i8_per128);
            return;
        }
#endif
        dim3 grid((M + 1) / 2, n_kv_heads, split_k);
        if (v_bits == 2) {
            mg_gqa_attention_d128_gqa16_kvarn_kernel<2, true><<<grid, 256, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask, d_kv_logit_bias,
                d_ff_k, d_ff_v, d_ff_bias);
        } else {
            mg_gqa_attention_d128_gqa16_kvarn_kernel<4, true><<<grid, 256, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, d_tree_mask, d_kv_logit_bias,
                d_ff_k, d_ff_v, d_ff_bias);
        }
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
            0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
        return;
    }
    if (M <= 32 && d_partial != nullptr && (d_past_len != nullptr || total_full_pages >= 4)) {
        const int split_k = d_past_len ? 24 : ((total_full_pages >= 512) ? 32 : ((total_full_pages >= 32) ? 16 : 8));
        dim3 grid(M, n_q_heads, split_k);
        if (v_bits == 2) {
            mg_gqa_attention_d128_kvarn_kernel<2, true><<<grid, 32, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, nullptr, d_kv_logit_bias,
                d_ff_k, d_ff_v, d_ff_bias);
        } else {
            mg_gqa_attention_d128_kvarn_kernel<4, true><<<grid, 32, 0, stream>>>(
                q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
                out, out_bf16, out_f16, d_partial, split_k, past_len, d_past_len, M, n_q_heads, n_kv_heads, nullptr, d_kv_logit_bias,
                d_ff_k, d_ff_v, d_ff_bias);
        }
        mg_gqa_attention_d128_m_combine_kernel<<<dim3(M, n_q_heads), 32, 0, stream>>>(
            d_partial, gate, out, out_bf16, n_q_heads, split_k, out_f16, out_i8, out_scale, out_sum,
            0, 0, nullptr, 0, 0, nullptr, out_i8_per128);
        return;
    }

    const int warps = M * n_q_heads;
    if (v_bits == 2) {
        mg_gqa_attention_d128_kvarn_kernel<2, false><<<(warps + 3) / 4, 128, 0, stream>>>(
            q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
            out, out_bf16, out_f16, nullptr, 1, past_len, d_past_len, M, n_q_heads, n_kv_heads, nullptr, d_kv_logit_bias,
            d_ff_k, d_ff_v, d_ff_bias);
    } else {
        mg_gqa_attention_d128_kvarn_kernel<4, false><<<(warps + 3) / 4, 128, 0, stream>>>(
            q, kvarn_tiles, tile_bytes, k_tail, v_tail, d_page_table, gate,
            out, out_bf16, out_f16, nullptr, 1, past_len, d_past_len, M, n_q_heads, n_kv_heads, nullptr, d_kv_logit_bias,
            d_ff_k, d_ff_v, d_ff_bias);
    }
    finish_i8_fallback();
}

__device__ __forceinline__ void mg_merge_top2(
    float& v1, int32_t& i1, float& v2, int32_t& i2, float cv, int32_t ci)
{
    if (ci < 0 || ci == i1) {
        if (ci == i1 && cv > v1) v1 = cv;
        return;
    }
    if (cv > v1) {
        v2 = v1; i2 = i1;
        v1 = cv; i1 = ci;
    } else if (cv > v2) {
        v2 = cv; i2 = ci;
    }
}

template <typename T>
__global__ __launch_bounds__(256)
void mg_top2_rows_kernel(
    const T* __restrict__ logits,
    int V, int stride,
    int32_t* __restrict__ d_top2_ids)
{
    const int m = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const T* row = logits + size_t(m) * size_t(stride);

    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1, i2 = -1;
    for (int idx = tid; idx < V; idx += 256) {
        const float val = sizeof(T) == 2 ? __half2float(row[idx]) : float(row[idx]);
        mg_merge_top2(v1, i1, v2, i2, val, idx);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float   ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float   ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        const int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
        mg_merge_top2(v1, i1, v2, i2, ov1, oi1);
        mg_merge_top2(v1, i1, v2, i2, ov2, oi2);
    }

    __shared__ float   s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8], s_i2[8];
    if (lane == 0) {
        s_v1[warp] = v1; s_i1[warp] = i1;
        s_v2[warp] = v2; s_i2[warp] = i2;
    }
    __syncthreads();

    if (warp == 0) {
        float   wv1 = (lane < 8) ? s_v1[lane] : -1e30f;
        int32_t wi1 = (lane < 8) ? s_i1[lane] : -1;
        float   wv2 = (lane < 8) ? s_v2[lane] : -1e30f;
        int32_t wi2 = (lane < 8) ? s_i2[lane] : -1;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float   ov1 = __shfl_xor_sync(0xFFFFFFFFu, wv1, off);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, wi1, off);
            const float   ov2 = __shfl_xor_sync(0xFFFFFFFFu, wv2, off);
            const int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, wi2, off);
            mg_merge_top2(wv1, wi1, wv2, wi2, ov1, oi1);
            mg_merge_top2(wv1, wi1, wv2, wi2, ov2, oi2);
        }
        if (lane == 0) {
            d_top2_ids[m * 2 + 0] = wi1;
            d_top2_ids[m * 2 + 1] = wi2;
        }
    }
}

void launch_mg_top2_rows_f32(
    const float* logits, int M, int V, int32_t* d_top2_ids,
    cudaStream_t stream, int stride)
{
    if (M <= 0 || V <= 0) return;
    const int eff_stride = (stride > 0) ? stride : V;
    mg_top2_rows_kernel<float><<<M, 256, 0, stream>>>(logits, V, eff_stride, d_top2_ids);
}

void launch_mg_top2_rows_f16(
    const __half* logits, int M, int V, int32_t* d_top2_ids,
    cudaStream_t stream, int stride)
{
    if (M <= 0 || V <= 0) return;
    const int eff_stride = (stride > 0) ? stride : V;
    mg_top2_rows_kernel<__half><<<M, 256, 0, stream>>>(logits, V, eff_stride, d_top2_ids);
}

__global__ __launch_bounds__(256)
void mg_compact_tree_kv_f16_kernel(
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    size_t layer_stride,
    int base_pos, int cache_cap,
    const int32_t* __restrict__ d_src_slots,
    int k_acc, int kvd,
    const int32_t* __restrict__ d_page_table)
{
    const int layer = int(blockIdx.x);
    const size_t l_off = size_t(layer) * layer_stride;
    __half* kc = k_cache + l_off;
    __half* vc = v_cache + l_off;
    for (int dst_i = 1; dst_i < k_acc; ++dst_i) {
        const int src_i = d_src_slots[dst_i];
        if (src_i != dst_i) {
            const int src_slot = mg_kv_slot_index(base_pos + src_i, cache_cap, d_page_table);
            const int dst_slot = mg_kv_slot_index(base_pos + dst_i, cache_cap, d_page_table);
            const size_t s_off = size_t(src_slot) * size_t(kvd);
            const size_t d_off = size_t(dst_slot) * size_t(kvd);
            for (int d = int(threadIdx.x); d < kvd; d += 256) {
                kc[d_off + d] = kc[s_off + d];
                vc[d_off + d] = vc[s_off + d];
            }
            __syncthreads();
        }
    }
}

void launch_mg_compact_tree_kv_f16(
    __half* k_cache, __half* v_cache,
    int num_layers, size_t layer_stride, size_t slot_kv_stride,
    int slot_id, int base_pos, int cache_cap,
    const int32_t* d_src_slots, int k_acc, int kvd,
    const int32_t* d_page_table, cudaStream_t stream)
{
    (void)slot_kv_stride;
    (void)slot_id;
    if (num_layers <= 0 || k_acc <= 1 || kvd <= 0) return;
    mg_compact_tree_kv_f16_kernel<<<num_layers, 256, 0, stream>>>(
        k_cache, v_cache, layer_stride, base_pos, cache_cap, d_src_slots, k_acc, kvd, d_page_table);
}

__global__ __launch_bounds__(256)
void mg_compact_tree_kv_i8_kernel(
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    size_t layer_stride,
    size_t s_stride,
    int base_pos, int cache_cap,
    const int32_t* __restrict__ d_src_slots,
    int k_acc, int kvd, int n_kv_heads,
    const int32_t* __restrict__ d_page_table)
{
    const int layer = int(blockIdx.x);
    const size_t l_off = size_t(layer) * layer_stride;
    const size_t ls_off = size_t(layer) * s_stride;
    int8_t* kc = k_cache + l_off;
    int8_t* vc = v_cache + l_off;
    const int tid = int(threadIdx.x);
    for (int dst_i = 1; dst_i < k_acc; ++dst_i) {
        const int src_i = d_src_slots[dst_i];
        if (src_i != dst_i) {
            const int src_slot = mg_kv_slot_index(base_pos + src_i, cache_cap, d_page_table);
            const int dst_slot = mg_kv_slot_index(base_pos + dst_i, cache_cap, d_page_table);
            const size_t s_off = size_t(src_slot) * size_t(kvd);
            const size_t d_off = size_t(dst_slot) * size_t(kvd);
            for (int d = tid; d < kvd; d += 256) {
                kc[d_off + d] = kc[s_off + d];
                vc[d_off + d] = vc[s_off + d];
            }
            if (tid < n_kv_heads) {
                k_scale[ls_off + size_t(dst_slot) * size_t(n_kv_heads) + tid] =
                    k_scale[ls_off + size_t(src_slot) * size_t(n_kv_heads) + tid];
                v_scale[ls_off + size_t(dst_slot) * size_t(n_kv_heads) + tid] =
                    v_scale[ls_off + size_t(src_slot) * size_t(n_kv_heads) + tid];
            }
            __syncthreads();
        }
    }
}

void launch_mg_compact_tree_kv_i8(
    int8_t* k_cache, int8_t* v_cache, float* k_scale, float* v_scale,
    int num_layers, size_t layer_stride, size_t s_stride,
    int base_pos, int cache_cap,
    const int32_t* d_src_slots, int k_acc, int kvd, int n_kv_heads,
    const int32_t* d_page_table, cudaStream_t stream)
{
    if (num_layers <= 0 || k_acc <= 1 || kvd <= 0) return;
    mg_compact_tree_kv_i8_kernel<<<num_layers, 256, 0, stream>>>(
        k_cache, v_cache, k_scale, v_scale, layer_stride, s_stride,
        base_pos, cache_cap, d_src_slots, k_acc, kvd, n_kv_heads, d_page_table);
}

__global__ __launch_bounds__(256)
void mg_compact_tree_taps_kernel(
    float* __restrict__ d_taps,
    int taps_stride, int H,
    const int32_t* __restrict__ d_src_slots,
    int k_acc)
{
    const int tap = int(blockIdx.x);
    float* base = d_taps + size_t(tap) * size_t(taps_stride) * size_t(H);
    for (int dst_i = 1; dst_i < k_acc; ++dst_i) {
        const int src_i = d_src_slots[dst_i];
        if (src_i != dst_i) {
            const float* src = base + size_t(src_i) * size_t(H);
            float* dst = base + size_t(dst_i) * size_t(H);
            for (int d = int(threadIdx.x); d < H; d += 256) {
                dst[d] = src[d];
            }
            __syncthreads();
        }
    }
}

void launch_mg_compact_tree_taps(
    float* d_taps, int num_taps, int taps_stride, int H,
    const int32_t* d_src_slots, int k_acc, cudaStream_t stream)
{
    if (num_taps <= 0 || k_acc <= 1 || H <= 0) return;
    mg_compact_tree_taps_kernel<<<num_taps, 256, 0, stream>>>(d_taps, taps_stride, H, d_src_slots, k_acc);
}

template <bool GATHER, bool VEC16>
__global__ __launch_bounds__(256)
void mg_gather_scatter_pages_bytes_kernel(
    uint8_t* __restrict__ pool_base,
    uint8_t* __restrict__ packed_buf,
    const int32_t* __restrict__ d_page_ids,
    int n_pages,
    size_t layer_stride_bytes,
    size_t elem_bytes)
{
    const int p = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int32_t pid = d_page_ids[p];
    uint8_t* pool_ptr = pool_base + size_t(g) * layer_stride_bytes + size_t(pid) * elem_bytes;
    uint8_t* pack_ptr = packed_buf + (size_t(g) * size_t(n_pages) + size_t(p)) * elem_bytes;
    if constexpr (VEC16) {
        const size_t n16 = elem_bytes >> 4;
        uint4* p4 = reinterpret_cast<uint4*>(pool_ptr);
        uint4* k4 = reinterpret_cast<uint4*>(pack_ptr);
        for (size_t i = size_t(threadIdx.x); i < n16; i += 256) {
            if constexpr (GATHER) k4[i] = p4[i];
            else p4[i] = k4[i];
        }
    } else {
        for (size_t i = size_t(threadIdx.x); i < elem_bytes; i += 256) {
            if constexpr (GATHER) pack_ptr[i] = pool_ptr[i];
            else pool_ptr[i] = pack_ptr[i];
        }
    }
}

void launch_mg_gather_scatter_pages_bytes(
    uint8_t* pool_base, uint8_t* packed_buf,
    const int32_t* d_page_ids, int n_layers, int n_pages,
    size_t layer_stride_bytes, size_t elem_bytes,
    bool gather, cudaStream_t stream)
{
    if (n_layers <= 0 || n_pages <= 0 || elem_bytes == 0) return;
    const bool vec16 = ((elem_bytes & 15ULL) == 0) && ((layer_stride_bytes & 15ULL) == 0) &&
                       ((reinterpret_cast<uintptr_t>(pool_base) & 15ULL) == 0) &&
                       ((reinterpret_cast<uintptr_t>(packed_buf) & 15ULL) == 0);
    dim3 grid(n_pages, n_layers);
    if (gather) {
        if (vec16) mg_gather_scatter_pages_bytes_kernel<true, true><<<grid, 256, 0, stream>>>(pool_base, packed_buf, d_page_ids, n_pages, layer_stride_bytes, elem_bytes);
        else mg_gather_scatter_pages_bytes_kernel<true, false><<<grid, 256, 0, stream>>>(pool_base, packed_buf, d_page_ids, n_pages, layer_stride_bytes, elem_bytes);
    } else {
        if (vec16) mg_gather_scatter_pages_bytes_kernel<false, true><<<grid, 256, 0, stream>>>(pool_base, packed_buf, d_page_ids, n_pages, layer_stride_bytes, elem_bytes);
        else mg_gather_scatter_pages_bytes_kernel<false, false><<<grid, 256, 0, stream>>>(pool_base, packed_buf, d_page_ids, n_pages, layer_stride_bytes, elem_bytes);
    }
}

template <bool GATHER, bool VEC16>
__global__ __launch_bounds__(256)
void mg_gather_scatter_strided_bytes_kernel(
    uint8_t* __restrict__ pool_base,
    uint8_t* __restrict__ packed_buf,
    size_t slice_stride_bytes,
    size_t slice_offset_bytes,
    size_t elem_bytes)
{
    const int s = int(blockIdx.x);
    uint8_t* pool_ptr = pool_base + size_t(s) * slice_stride_bytes + slice_offset_bytes;
    uint8_t* pack_ptr = packed_buf + size_t(s) * elem_bytes;
    if constexpr (VEC16) {
        const size_t n16 = elem_bytes >> 4;
        uint4* p4 = reinterpret_cast<uint4*>(pool_ptr);
        uint4* k4 = reinterpret_cast<uint4*>(pack_ptr);
        for (size_t i = size_t(threadIdx.x); i < n16; i += 256) {
            if constexpr (GATHER) k4[i] = p4[i];
            else p4[i] = k4[i];
        }
    } else {
        for (size_t i = size_t(threadIdx.x); i < elem_bytes; i += 256) {
            if constexpr (GATHER) pack_ptr[i] = pool_ptr[i];
            else pool_ptr[i] = pack_ptr[i];
        }
    }
}

void launch_mg_gather_scatter_strided_bytes(
    uint8_t* pool_base, uint8_t* packed_buf,
    int n_slices, size_t slice_stride_bytes, size_t slice_offset_bytes,
    size_t elem_bytes, bool gather, cudaStream_t stream)
{
    if (n_slices <= 0 || elem_bytes == 0) return;
    const bool vec16 = ((elem_bytes & 15ULL) == 0) && ((slice_stride_bytes & 15ULL) == 0) &&
                       ((slice_offset_bytes & 15ULL) == 0) &&
                       ((reinterpret_cast<uintptr_t>(pool_base) & 15ULL) == 0) &&
                       ((reinterpret_cast<uintptr_t>(packed_buf) & 15ULL) == 0);
    if (gather) {
        if (vec16) mg_gather_scatter_strided_bytes_kernel<true, true><<<n_slices, 256, 0, stream>>>(pool_base, packed_buf, slice_stride_bytes, slice_offset_bytes, elem_bytes);
        else mg_gather_scatter_strided_bytes_kernel<true, false><<<n_slices, 256, 0, stream>>>(pool_base, packed_buf, slice_stride_bytes, slice_offset_bytes, elem_bytes);
    } else {
        if (vec16) mg_gather_scatter_strided_bytes_kernel<false, true><<<n_slices, 256, 0, stream>>>(pool_base, packed_buf, slice_stride_bytes, slice_offset_bytes, elem_bytes);
        else mg_gather_scatter_strided_bytes_kernel<false, false><<<n_slices, 256, 0, stream>>>(pool_base, packed_buf, slice_stride_bytes, slice_offset_bytes, elem_bytes);
    }
}

__global__ __launch_bounds__(128)
void mg_f16_update_page_keys_kernel(
    const __half* __restrict__ k_cache,
    __half* __restrict__ d_page_keys,
    const int32_t* __restrict__ d_page_table,
    size_t layer_kv_stride_elems,
    size_t layer_pk_stride_elems,
    int start_page,
    int n_kv_heads,
    const int32_t* __restrict__ d_past_len)
{
    const int lp = (d_past_len != nullptr)
        ? ((*d_past_len >> 7) - 1)
        : (start_page + int(blockIdx.x));
    if (lp < 0) return;
    const int32_t pid = d_page_table[lp];
    if (pid < 0) return;
    const int h = int(blockIdx.y);
    const int g = int(blockIdx.z);
    const int d = int(threadIdx.x);
    const size_t kvd = size_t(n_kv_heads) * 128ULL;
    const __half* k_base = k_cache + size_t(g) * layer_kv_stride_elems
                         + (size_t(pid) * 128ULL) * kvd
                         + size_t(h) * 128ULL + size_t(d);
    float sum = 0.0f;
    #pragma unroll 4
    for (int t = 0; t < 128; ++t) {
        sum += __half2float(k_base[size_t(t) * kvd]);
    }
    d_page_keys[size_t(g) * layer_pk_stride_elems + (size_t(pid) * size_t(n_kv_heads) + size_t(h)) * 128ULL + size_t(d)] =
        __float2half(sum * (1.0f / 128.0f));
}

void launch_mg_f16_update_page_keys(
    const __half* k_cache,
    __half* d_page_keys,
    const int32_t* d_page_table,
    int n_layers, size_t layer_kv_stride_elems, size_t layer_pk_stride_elems,
    int start_page, int n_pages, int n_kv_heads,
    const int32_t* d_past_len,
    cudaStream_t stream)
{
    if (n_layers <= 0 || n_pages <= 0 || n_kv_heads <= 0 || k_cache == nullptr ||
        d_page_keys == nullptr || d_page_table == nullptr) {
        return;
    }
    dim3 grid(d_past_len ? 1 : n_pages, n_kv_heads, n_layers);
    mg_f16_update_page_keys_kernel<<<grid, 128, 0, stream>>>(
        k_cache, d_page_keys, d_page_table,
        layer_kv_stride_elems, layer_pk_stride_elems,
        start_page, n_kv_heads, d_past_len);
}

__global__ __launch_bounds__(256)
void mg_ff_select_pages_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ page_keys,
    const int32_t* __restrict__ d_page_table,
    int32_t* __restrict__ d_out_page_table,
    int32_t* __restrict__ d_out_eff_past,
    int past_len_arg,
    const int32_t* __restrict__ d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk,
    int anchor_pages, int recalled_lo, int recalled_hi, int tail_pin_pages)
{
    const int tid = int(threadIdx.x);
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int prev_pages = past_len >> 7;
    const int last_page = (past_len + M - 1) >> 7;
    const int tail_pages = last_page - prev_pages + 1;
    const int total_pages = last_page + 1;

    if (total_pages <= topk || prev_pages <= 0 || prev_pages > 512 ||
        n_q_heads <= 0 || n_q_heads > 32 || n_kv_heads <= 0 ||
        (n_q_heads / n_kv_heads) > 16) {
        for (int p = tid; p < total_pages; p += 256) {
            d_out_page_table[p] = d_page_table[p];
        }
        if (tid == 0) *d_out_eff_past = past_len;
        return;
    }

    __shared__ float s_q_mean[32][128];
    __shared__ float s_scores[512];
    __shared__ uint8_t s_keep[512];

    const int q_elems = n_q_heads * 128;
    const float inv_m = 1.0f / float(M);
    for (int idx = tid; idx < q_elems; idx += 256) {
        const int h = idx >> 7;
        const int d = idx & 127;
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            acc += q[(size_t(m) * size_t(n_q_heads) + size_t(h)) * 128ULL + size_t(d)];
        }
        s_q_mean[h][d] = acc * inv_m;
    }
    __syncthreads();

    const int gqa = n_q_heads / n_kv_heads;
    const int tail_pin_lo = prev_pages - tail_pin_pages;
    for (int p = tid; p < prev_pages; p += 256) {
        if (p < anchor_pages) {
            s_scores[p] = 3e20f;
        } else if (p >= tail_pin_lo) {
            s_scores[p] = 2e20f;
        } else if (p >= recalled_lo && p < recalled_hi) {
            s_scores[p] = 1e20f;
        } else {
            const int32_t pid = d_page_table[p];
            float total_s = 0.0f;
            for (int hkv = 0; hkv < n_kv_heads; ++hkv) {
                const uint2* pk4 = reinterpret_cast<const uint2*>(
                    page_keys + (size_t(pid) * size_t(n_kv_heads) + size_t(hkv)) * 128ULL);
                float hdot[16];
                #pragma unroll
                for (int g = 0; g < 16; ++g) hdot[g] = 0.0f;
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 kv = unpack_h4(pk4[d4]);
                    const int d = d4 * 4;
                    for (int g = 0; g < gqa; ++g) {
                        const float* qp = &s_q_mean[hkv * gqa + g][d];
                        hdot[g] += qp[0] * kv.x + qp[1] * kv.y + qp[2] * kv.z + qp[3] * kv.w;
                    }
                }
                float hmax = -1e30f;
                for (int g = 0; g < gqa; ++g) hmax = fmaxf(hmax, hdot[g]);
                total_s += hmax;
            }
            s_scores[p] = total_s;
        }
    }
    __syncthreads();

    const int k_keep = max(1, min(prev_pages, topk - tail_pages));
    for (int p = tid; p < prev_pages; p += 256) {
        const float sp = s_scores[p];
        int rank = 0;
        for (int j = 0; j < prev_pages; ++j) {
            const float sj = s_scores[j];
            if (sj > sp || (sj == sp && j < p)) ++rank;
        }
        s_keep[p] = (rank < k_keep) ? uint8_t(1) : uint8_t(0);
    }
    __syncthreads();

    if (tid == 0) {
        int out_n = 0;
        for (int p = 0; p < prev_pages; ++p) {
            if (s_keep[p]) {
                d_out_page_table[out_n++] = d_page_table[p];
            }
        }
        for (int t = 0; t < tail_pages; ++t) {
            d_out_page_table[out_n + t] = d_page_table[prev_pages + t];
        }
        *d_out_eff_past = (out_n << 7) | (past_len & 127);
    }
}

void launch_mg_ff_select_pages(
    const float* q,
    const __half* page_keys,
    const int32_t* d_page_table,
    int32_t* d_out_page_table,
    int32_t* d_out_eff_past,
    int past_len, const int32_t* d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk,
    int anchor_pages, int recalled_lo, int recalled_hi, int tail_pin_pages,
    cudaStream_t stream)
{
    if (M <= 0 || topk <= 0 || d_page_table == nullptr || d_out_page_table == nullptr || d_out_eff_past == nullptr) {
        return;
    }
    mg_ff_select_pages_kernel<<<1, 256, 0, stream>>>(
        q, page_keys, d_page_table, d_out_page_table, d_out_eff_past,
        past_len, d_past_len, M, n_q_heads, n_kv_heads, topk,
        anchor_pages, recalled_lo, recalled_hi, tail_pin_pages);
}

} // namespace muse_glimmer
} // namespace hf
