#include "inkling2_kernels.cuh"
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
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

__device__ __forceinline__ float fast_tanhf(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return copysignf(1.0f, x);
    const float e = __expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}

// ---------------------------------------------------------------------------
// 1. Weighted RMSNorm (BF16 -> BF16 and F32 -> BF16)
// ---------------------------------------------------------------------------
template <typename InT, int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const InT* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x;
    const InT* x_row = x + (size_t)row * hidden_size;
    __nv_bfloat16* out_row = out + (size_t)row * hidden_size;

    float sq = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 v;
            if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
                const uint2 u = reinterpret_cast<const uint2*>(x_row)[i];
                v.x = __uint_as_float(u.x << 16);
                v.y = __uint_as_float(u.x & 0xFFFF0000u);
                v.z = __uint_as_float(u.y << 16);
                v.w = __uint_as_float(u.y & 0xFFFF0000u);
            } else {
                v = reinterpret_cast<const float4*>(x_row)[i];
            }
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float inv_rms = rsqrtf(sum_sq / float(hidden_size) + eps);

        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 v;
            if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
                const uint2 u = reinterpret_cast<const uint2*>(x_row)[i];
                v.x = __uint_as_float(u.x << 16);
                v.y = __uint_as_float(u.x & 0xFFFF0000u);
                v.z = __uint_as_float(u.y << 16);
                v.w = __uint_as_float(u.y & 0xFFFF0000u);
            } else {
                v = reinterpret_cast<const float4*>(x_row)[i];
            }
            const uint2 wu = reinterpret_cast<const uint2*>(weight)[i];
            const float wx = __uint_as_float(wu.x << 16);
            const float wy = __uint_as_float(wu.x & 0xFFFF0000u);
            const float wz = __uint_as_float(wu.y << 16);
            const float ww = __uint_as_float(wu.y & 0xFFFF0000u);
            __nv_bfloat16 b[4] = {
                f32_to_bf16(v.x * inv_rms * wx),
                f32_to_bf16(v.y * inv_rms * wy),
                f32_to_bf16(v.z * inv_rms * wz),
                f32_to_bf16(v.w * inv_rms * ww)
            };
            reinterpret_cast<uint2*>(out_row)[i] = *reinterpret_cast<const uint2*>(b);
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float v;
            if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
                v = bf16_to_f32(x_row[i]);
            } else {
                v = x_row[i];
            }
            sq += v * v;
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float inv_rms = rsqrtf(sum_sq / float(hidden_size) + eps);

        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float v;
            if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
                v = bf16_to_f32(x_row[i]);
            } else {
                v = x_row[i];
            }
            const float w = bf16_to_f32(weight[i]);
            out_row[i] = f32_to_bf16(v * inv_rms * w);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Unweighted RMSNorm (per head / row)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void unweighted_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int row_dim,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + (size_t)row * row_dim;
    __nv_bfloat16* out_row = out + (size_t)row * row_dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < row_dim; i += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[i]);
        sq += v * v;
    }
    const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
    const float inv_rms = rsqrtf(sum_sq / float(row_dim) + eps);

    for (int i = threadIdx.x; i < row_dim; i += BLOCK_THREADS) {
        out_row[i] = f32_to_bf16(bf16_to_f32(x_row[i]) * inv_rms);
    }
}

// ---------------------------------------------------------------------------
// 3. L2Clip / ScaledL2Clip / LogScaledL2Clip per head
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void l2_clip_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int num_heads,
    int head_dim,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x; // token * num_heads + head
    const int token = row / num_heads;
    const int head = row % num_heads;
    const int base_pos = d_batch_pos ? d_batch_pos[token] : (d_pos ? *d_pos : start_pos);
    const int bspec    = (d_batch_pos == nullptr && d_branch_b_spec) ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    const int log_tok  = d_batch_pos ? 0 : ((branch_b > 0 && token >= branch_b) ? (fork_d + 1 + (token - branch_b)) : token);
    const __nv_bfloat16* x_row = x + (size_t)row * head_dim;
    __nv_bfloat16* out_row = out + (size_t)row * head_dim;
    const __nv_bfloat16* s_row = scale ? (scale + (size_t)head * head_dim) : nullptr;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[d]);
        if (s_row) v *= bf16_to_f32(s_row[d]);
        sq += v * v;
    }
    const float norm = sqrtf(block_sum<BLOCK_THREADS>(sq, smem));
    float clip_factor = threshold / (norm + 1e-6f);
    if (clip_factor > 1.0f) clip_factor = 1.0f;

    float tau = 1.0f;
    if (log_scaling) {
        const float ratio = float(base_pos + log_tok + 1) / log_n_floor;
        if (ratio > 1.0f) {
            tau = 1.0f + log_alpha * logf(ratio);
        }
    }

    for (int d = threadIdx.x; d < head_dim; d += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[d]);
        if (s_row) v *= bf16_to_f32(s_row[d]);
        // Match PyTorch: clip -> bf16 -> log_scale -> bf16
        float clipped = bf16_to_f32(f32_to_bf16(v * clip_factor));
        out_row[d] = f32_to_bf16(clipped * tau);
    }
}

// ---------------------------------------------------------------------------
// 4. Static Short Convolution (K = 4, residual scaled by 1 / sqrt(5))
// ---------------------------------------------------------------------------
__global__ void sconv_static_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ hist_out,
    int num_tokens,
    int channels,
    const int32_t* __restrict__ d_branch_b_spec = nullptr)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    const float w0 = weight[c * 4 + 0]; // lag 3 (oldest)
    const float w1 = weight[c * 4 + 1]; // lag 2
    const float w2 = weight[c * 4 + 2]; // lag 1
    const float w3 = weight[c * 4 + 3]; // lag 0 (current)

    float s0 = state[c * 3 + 0]; // t - 3
    float s1 = state[c * 3 + 1]; // t - 2
    float s2 = state[c * 3 + 2]; // t - 1
    float fk0 = s0, fk1 = s1, fk2 = s2;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;

    for (int t = 0; t < num_tokens; ++t) {
        if (branch_b > 0 && t == branch_b) {
            s0 = fk0; s1 = fk1; s2 = fk2;
        }
        const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
        if (hist_out) hist_out[(size_t)t * channels + c] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (branch_b > 0 && t == fork_d) {
            fk0 = s0; fk1 = s1; fk2 = s2;
        }
    }

    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// ---------------------------------------------------------------------------
// 5. Dynamic Short Convolution (K = 4, residual scaled by 1 / 3)
// ---------------------------------------------------------------------------
__global__ void sconv_dynamic_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ hist_out,
    int num_tokens,
    int num_heads,
    int head_dim,
    const int32_t* __restrict__ d_branch_b_spec = nullptr)
{
    const int channels = num_heads * head_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int h = c / head_dim;

    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    // static_w: [4, C], lag 0 = current token
    const float sw0 = static_w[0 * channels + c];
    const float sw1 = static_w[1 * channels + c];
    const float sw2 = static_w[2 * channels + c];
    const float sw3 = static_w[3 * channels + c];

    float s0 = state[c * 3 + 0]; // t - 3 (lag 3)
    float s1 = state[c * 3 + 1]; // t - 2 (lag 2)
    float s2 = state[c * 3 + 2]; // t - 1 (lag 1)
    float fk0 = s0, fk1 = s1, fk2 = s2;

    constexpr float INV_3 = 1.0f / 3.0f;

    for (int t = 0; t < num_tokens; ++t) {
        if (branch_b > 0 && t == branch_b) {
            s0 = fk0; s1 = fk1; s2 = fk2;
        }
        const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
        if (hist_out) hist_out[(size_t)t * channels + c] = cur;
        const __nv_bfloat16* dw = dyn_w + ((size_t)t * num_heads + h) * 4;
        const float d0 = bf16_to_f32(dw[0]); // lag 0
        const float d1 = bf16_to_f32(dw[1]); // lag 1
        const float d2 = bf16_to_f32(dw[2]); // lag 2
        const float d3 = bf16_to_f32(dw[3]); // lag 3

        const float conv = (sw0 + d0) * cur +
                           (sw1 + d1) * s2  +
                           (sw2 + d2) * s1  +
                           (sw3 + d3) * s0;
        out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (branch_b > 0 && t == fork_d) {
            fk0 = s0; fk1 = s1; fk2 = s2;
        }
    }

    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// Parallel prefill ShortConv (T >= 16, x != out, hist_out == nullptr):
// 100% parallel across all (c, t) pairs, followed by 2 us state update.
__global__ void __launch_bounds__(256) sconv_static_parallel_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= num_tokens) return;

    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];

    const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
    const float s2 = (t >= 1) ? bf16_to_f32(x[(size_t)(t - 1) * channels + c]) : state[c * 3 + 2];
    const float s1 = (t >= 2) ? bf16_to_f32(x[(size_t)(t - 2) * channels + c]) : state[c * 3 + (t + 1)];
    const float s0 = (t >= 3) ? bf16_to_f32(x[(size_t)(t - 3) * channels + c]) : state[c * 3 + t];

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
}

__global__ void __launch_bounds__(256) sconv_dynamic_parallel_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    const float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int num_heads,
    int head_dim)
{
    const int channels = num_heads * head_dim;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= num_tokens) return;
    const int h = c / head_dim;

    const float sw0 = static_w[0 * channels + c];
    const float sw1 = static_w[1 * channels + c];
    const float sw2 = static_w[2 * channels + c];
    const float sw3 = static_w[3 * channels + c];

    const __nv_bfloat16* dw = dyn_w + ((size_t)t * num_heads + h) * 4;
    const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
    const float s2 = (t >= 1) ? bf16_to_f32(x[(size_t)(t - 1) * channels + c]) : state[c * 3 + 2];
    const float s1 = (t >= 2) ? bf16_to_f32(x[(size_t)(t - 2) * channels + c]) : state[c * 3 + (t + 1)];
    const float s0 = (t >= 3) ? bf16_to_f32(x[(size_t)(t - 3) * channels + c]) : state[c * 3 + t];

    constexpr float INV_3 = 1.0f / 3.0f;
    const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                       (sw1 + bf16_to_f32(dw[1])) * s2  +
                       (sw2 + bf16_to_f32(dw[2])) * s1  +
                       (sw3 + bf16_to_f32(dw[3])) * s0;
    out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_3);
}

__global__ void __launch_bounds__(256) sconv_update_state_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= channels) return;
    // num_tokens >= 3 guaranteed by caller
    state[c * 3 + 0] = bf16_to_f32(x[(size_t)(num_tokens - 3) * channels + c]);
    state[c * 3 + 1] = bf16_to_f32(x[(size_t)(num_tokens - 2) * channels + c]);
    state[c * 3 + 2] = bf16_to_f32(x[(size_t)(num_tokens - 1) * channels + c]);
}

__global__ void sconv_commit_state_kernel(
    const float* __restrict__ pre_state,
    const float* __restrict__ hist,
    float* __restrict__ state_out,
    int channels,
    int num_accepted)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // Stream is [pre_state[0], pre_state[1], pre_state[2], hist[0], ..., hist[num_accepted - 1]]
    // Final 3 elements are at indices (num_accepted), (num_accepted + 1), (num_accepted + 2)
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = num_accepted + k;
        state_out[c * 3 + k] = (idx < 3) ? pre_state[c * 3 + idx]
                                         : hist[static_cast<size_t>(idx - 3) * channels + c];
    }
}

__global__ void __launch_bounds__(256) sconv_commit_state_batched_kernel(
    const SconvCommitEntry* __restrict__ entries,
    int num_entries,
    int num_accepted)
{
    const int e_idx = blockIdx.y;
    if (e_idx >= num_entries) return;
    const SconvCommitEntry e = entries[e_idx];
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= e.channels) return;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = num_accepted + k;
        e.state_out[c * 3 + k] = (idx < 3) ? e.pre_state[c * 3 + idx]
                                           : e.hist[static_cast<size_t>(idx - 3) * e.channels + c];
    }
}

__global__ void __launch_bounds__(256) sconv_snapshot_state_batched_kernel(
    const SconvCommitEntry* __restrict__ entries,
    int num_entries)
{
    const int e_idx = blockIdx.y;
    if (e_idx >= num_entries) return;
    const SconvCommitEntry e = entries[e_idx];
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= e.channels) return;
    float* pre = const_cast<float*>(e.pre_state);
    pre[c * 3 + 0] = e.state_out[c * 3 + 0];
    pre[c * 3 + 1] = e.state_out[c * 3 + 1];
    pre[c * 3 + 2] = e.state_out[c * 3 + 2];
}

__global__ void __launch_bounds__(256) inkling2_compact_verify_branch_b_kernel(
    const Ink2BranchBCompactEntry* __restrict__ entries,
    int num_layers,
    int num_kv_heads,
    int hidden_size,
    int base_pos,
    int branch_b_idx,
    int fork_depth)
{
    const int l = blockIdx.x;
    if (l >= num_layers) return;
    const Ink2BranchBCompactEntry e = entries[l];
    const int tid = threadIdx.x;
    const int kv_ch = num_kv_heads * 128;
    const int src_t = branch_b_idx;
    const int dst_t = fork_depth + 1;

    // 1. Compact conv_hist[src_t] -> conv_hist[dst_t] for all 4 convs
    for (int c = tid; c < kv_ch; c += 256) {
        e.k_conv_hist[(size_t)dst_t * kv_ch + c] = e.k_conv_hist[(size_t)src_t * kv_ch + c];
        e.v_conv_hist[(size_t)dst_t * kv_ch + c] = e.v_conv_hist[(size_t)src_t * kv_ch + c];
    }
    for (int c = tid; c < hidden_size; c += 256) {
        e.attn_conv_hist[(size_t)dst_t * hidden_size + c] = e.attn_conv_hist[(size_t)src_t * hidden_size + c];
        e.mlp_conv_hist[(size_t)dst_t * hidden_size + c]  = e.mlp_conv_hist[(size_t)src_t * hidden_size + c];
    }

    // 2. Compact KV slot (base_pos + src_t) -> (base_pos + dst_t)
    const int src_pos = base_pos + src_t;
    const int dst_pos = base_pos + dst_t;
    const int src_slot = e.is_global ? src_pos : (src_pos % e.cache_slots);
    const int dst_slot = e.is_global ? dst_pos : (dst_pos % e.cache_slots);
    if (e.use_int8_kv) {
        for (int c = tid; c < kv_ch; c += 256) {
            e.k_cache_i8[(size_t)dst_slot * kv_ch + c] = e.k_cache_i8[(size_t)src_slot * kv_ch + c];
            e.v_cache_i8[(size_t)dst_slot * kv_ch + c] = e.v_cache_i8[(size_t)src_slot * kv_ch + c];
        }
        const int sc_ch = num_kv_heads * 4;
        for (int c = tid; c < sc_ch; c += 256) {
            e.k_scale[(size_t)dst_slot * sc_ch + c] = e.k_scale[(size_t)src_slot * sc_ch + c];
            e.v_scale[(size_t)dst_slot * sc_ch + c] = e.v_scale[(size_t)src_slot * sc_ch + c];
        }
        __syncthreads();
        // Recompute Quest K min/max box for the affected 64-token block up to dst_pos
        if (e.is_global && e.k_blk_min != nullptr && e.k_blk_max != nullptr) {
            const int blk = dst_pos / 64;
            const int p0  = blk * 64;
            const int p1  = min(dst_pos + 1, min(e.cache_slots, p0 + 64));
            for (int c = tid; c < kv_ch; c += 256) {
                const int h   = c >> 7;
                const int d   = c & 127;
                const int grp = d >> 5;
                float mn = 1e30f;
                float mx = -1e30f;
                for (int p = p0; p < p1; ++p) {
                    const size_t head_off = (size_t)p * num_kv_heads + h;
                    const float sc = bf16_to_f32(e.k_scale[head_off * 4 + grp]);
                    const float v  = float(e.k_cache_i8[head_off * 128 + d]) * sc;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                const size_t boff = ((size_t)blk * num_kv_heads + h) * 128 + d;
                e.k_blk_min[boff] = f32_to_bf16(mn);
                e.k_blk_max[boff] = f32_to_bf16(mx);
            }
        }
    } else if (e.k_cache != nullptr && e.v_cache != nullptr) {
        for (int c = tid; c < kv_ch; c += 256) {
            e.k_cache[(size_t)dst_slot * kv_ch + c] = e.k_cache[(size_t)src_slot * kv_ch + c];
            e.v_cache[(size_t)dst_slot * kv_ch + c] = e.v_cache[(size_t)src_slot * kv_ch + c];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Block Attention Residual (num_blocks <= 6, num_queries <= 4)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void block_attn_res_f32_kernel(
    const float* __restrict__ block_states, // [num_blocks, T, H]
    const float* __restrict__ partial,      // [T, H]
    const float* __restrict__ queries,      // [num_queries, H]
    float* __restrict__ out,                // [num_queries, T, H]
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps)
{
    constexpr int MAX_S = 8; // num_blocks + 1 <= 8
    constexpr int MAX_Q = 4; // num_queries <= 4
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float weights_qs[MAX_Q][MAX_S];

    const int t = blockIdx.x;
    const int num_states = num_blocks + 1;

    // Pass 1 (fused): compute inv_rms and dot(query[q], state[s]) in ONE read of block_states
    const float scale = rsqrtf(float(hidden_size));
    const bool vec4 = ((hidden_size & 3) == 0);
    const int h4 = hidden_size >> 2;
    for (int s = 0; s < num_states; ++s) {
        const float* src = (s < num_blocks)
            ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
            : (partial + (size_t)t * hidden_size);
        float sq = 0.0f;
        float dots[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dots[q] = 0.0f;

        if (vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 v = src4[i];
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * hidden_size)[i];
                        dots[q] += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float v = src[i];
                sq += v * v;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        dots[q] += queries[(size_t)q * hidden_size + i] * v;
                    }
                }
            }
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        if (threadIdx.x == 0) inv_rms_s[s] = ir;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                const float total = block_sum<BLOCK_THREADS>(dots[q], smem);
                if (threadIdx.x == 0) {
                    weights_qs[q][s] = total * ir * scale;
                }
            }
        }
        __syncthreads();
    }

    // Softmax over s for each query q
    if (threadIdx.x == 0) {
        for (int q = 0; q < num_queries; ++q) {
            float m = -FLT_MAX;
            for (int s = 0; s < num_states; ++s) {
                if (weights_qs[q][s] > m) m = weights_qs[q][s];
            }
            float denom = 0.0f;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] = expf(weights_qs[q][s] - m);
                denom += weights_qs[q][s];
            }
            const float inv_denom = 1.0f / denom;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] *= inv_denom;
            }
        }
    }
    __syncthreads();

    // Pass 2: weighted sum of normalized states -> out[q, t, i]
    if (vec4) {
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            for (int s = 0; s < num_states; ++s) {
                const float* src = (s < num_blocks)
                    ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
                    : (partial + (size_t)t * hidden_size);
                const float4 v = reinterpret_cast<const float4*>(src)[i];
                const float ir = inv_rms_s[s];
                const float vx = v.x * ir, vy = v.y * ir, vz = v.z * ir, vw = v.w * ir;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float w = weights_qs[q][s];
                        acc[q].x += w * vx;
                        acc[q].y += w * vy;
                        acc[q].z += w * vz;
                        acc[q].w += w * vw;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    reinterpret_cast<float4*>(out + ((size_t)q * num_tokens + t) * hidden_size)[i] = acc[q];
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.0f;

            for (int s = 0; s < num_states; ++s) {
                const float* src = (s < num_blocks)
                    ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
                    : (partial + (size_t)t * hidden_size);
                const float val = src[i] * inv_rms_s[s];
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        acc[q] += weights_qs[q][s] * val;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    out[((size_t)q * num_tokens + t) * hidden_size + i] = acc[q];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. MessageGate prep & apply
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void message_gate_prep_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    __nv_bfloat16* __restrict__ out_concat,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int t = blockIdx.x;
    const float* h_row = h + (size_t)t * hidden_size;
    const float* m_row = m + (size_t)t * hidden_size;
    __nv_bfloat16* out_row = out_concat + (size_t)t * (2 * hidden_size);

    float sq_h = 0.0f, sq_m = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* h4p = reinterpret_cast<const float4*>(h_row);
        const float4* m4p = reinterpret_cast<const float4*>(m_row);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = m4p[i];
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        uint2* out_h = reinterpret_cast<uint2*>(out_row);
        uint2* out_m = reinterpret_cast<uint2*>(out_row + hidden_size);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = m4p[i];
            __nv_bfloat16 bh[4] = {
                f32_to_bf16(vh.x * inv_h), f32_to_bf16(vh.y * inv_h),
                f32_to_bf16(vh.z * inv_h), f32_to_bf16(vh.w * inv_h)
            };
            __nv_bfloat16 bm[4] = {
                f32_to_bf16(vm.x * inv_m), f32_to_bf16(vm.y * inv_m),
                f32_to_bf16(vm.z * inv_m), f32_to_bf16(vm.w * inv_m)
            };
            out_h[i] = *reinterpret_cast<const uint2*>(bh);
            out_m[i] = *reinterpret_cast<const uint2*>(bm);
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float vh = h_row[i];
            float vm = m_row[i];
            sq_h += vh * vh;
            sq_m += vm * vm;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);

        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            out_row[i]               = f32_to_bf16(h_row[i] * inv_h);
            out_row[hidden_size + i] = f32_to_bf16(m_row[i] * inv_m);
        }
    }
}

__global__ void message_gate_apply_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const float* __restrict__ forget_raw,
    const float* __restrict__ gain_raw,
    float* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float f = tanhf(forget_raw[idx]);
    const float g = tanhf(gain_raw[idx]);
    out[idx] = (1.0f - f) * h[idx] + g * m[idx];
}

// Fast M=1 vectorized 128-bit Wave32 GEMV (8 BF16 elements per lane per step, 0 LDS, 0 syncthreads)
template <typename OutT>
__global__ void gemv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k8 = K >> 3;

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 xv = x8[i];
        const uint4 wv = w8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += bf16_to_f32(xp[j].x) * bf16_to_f32(wp[j].x) +
                   bf16_to_f32(xp[j].y) * bf16_to_f32(wp[j].y);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            y[row] = f32_to_bf16(acc);
        } else {
            y[row] = acc;
        }
    }
}

__global__ void gemv_f32_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int k4 = K >> 2;

    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fused M=1 MessageGate second stage: each thread computes 1 output element (R=64 -> 16 float4 loads)
__global__ void message_gate_fused_m1_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const float* __restrict__ m,
    float* __restrict__ out,
    int hidden_size,
    int gate_rank)
{
    extern __shared__ float s_z[];
    for (int i = threadIdx.x; i < gate_rank; i += blockDim.x) {
        s_z[i] = z[i];
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden_size) return;

    const float4* z4 = reinterpret_cast<const float4*>(s_z);
    const float4* fw4 = reinterpret_cast<const float4*>(forget_w + (size_t)row * gate_rank);
    const float4* gw4 = reinterpret_cast<const float4*>(gain_w + (size_t)row * gate_rank);
    const int r4 = gate_rank >> 2;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (int i = 0; i < r4; ++i) {
        const float4 zv = z4[i];
        const float4 fv = fw4[i];
        const float4 gv = gw4[i];
        f_acc += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
        g_acc += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
    }
    out[row] = (1.0f - tanhf(f_acc)) * h[row] + tanhf(g_acc) * m[row];
}

// Small-M (2 <= M <= 8) vectorized 128-bit Wave32 BF16 GEMM:
// reads each weight row B[row, 0..K-1] ONCE from DRAM and dots against all M rows of A.
template <typename OutT>
__global__ void __launch_bounds__(128) gemm_small_m_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(B + (size_t)row * K);

    float acc[16] = {};
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = w4[i];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = bf16_to_f32(wb[j]);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[i];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += wf[j] * bf16_to_f32(xb[j]);
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) {
                C[(size_t)m * N + row] = v;
            } else {
                C[(size_t)m * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Per-row INT8 vectorized 128-bit Wave32 GEMV (M=1, K % 16 == 0):
// 16 int8 weights per uint4 load -> 2x less DRAM bandwidth than BF16!
template <typename OutT>
__global__ void __launch_bounds__(128) gemv_int8_m1_vec16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    OutT* __restrict__ C,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + (size_t)row * K);
    const uint4* x8  = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const uint4 x0 = x8[i * 2 + 0];
        const uint4 x1 = x8[i * 2 + 1];
        const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
        const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += float(wb[j])     * bf16_to_f32(xb0[j]);
            acc += float(wb[j + 8]) * bf16_to_f32(xb1[j]);
        }
    }
    const float v = warp_sum(acc) * row_scale[row];
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, float>) C[row] = v;
        else C[row] = f32_to_bf16(v);
    }
}

// Per-row INT8 small-M (2 <= M <= 8, K % 16 == 0): reads W_i8 row ONCE from DRAM
template <typename OutT>
__global__ void __launch_bounds__(128) gemm_small_m_int8_vec16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + (size_t)row * K);
    float acc[16] = {};

    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = float(wb[j]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
            const uint4 x0 = x8[i * 2 + 0];
            const uint4 x1 = x8[i * 2 + 1];
            const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
            const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s += wf[j]     * bf16_to_f32(xb0[j]);
                s += wf[j + 8] * bf16_to_f32(xb1[j]);
            }
            acc[m] += s;
        }
    }
    const float sc = row_scale[row];
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) C[(size_t)m * N + row] = v;
            else C[(size_t)m * N + row] = f32_to_bf16(v);
        }
    }
}

// Group-32 symmetric Q4_0 helper: dot 32 packed nibbles (uint4, nibble - 8) with 32 BF16 activations (4 x uint4)
__device__ __forceinline__ float q4_dot32_bf16(
    uint4 wv, float sc,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4 xs[4] = {x0, x1, x2, x3};
    float acc = 0.0f;
    float xsum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        const uint32_t xw[4] = {xs[p].x, xs[p].y, xs[p].z, xs[p].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pair = xw[j];
            const float xl = __uint_as_float(pair << 16);
            const float xh = __uint_as_float(pair & 0xFFFF0000u);
            const uint32_t byte = (w >> (j * 8)) & 0xFFu;
            const float w_lo = static_cast<float>(byte & 0x0Fu);
            const float w_hi = static_cast<float>(byte >> 4);
            acc  = fmaf(w_lo, xl, fmaf(w_hi, xh, acc));
            xsum += xl + xh;
        }
    }
    return (acc - 8.0f * xsum) * sc;
}

#if defined(__HIP_PLATFORM_AMD__)
using ink2_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float ink2_dot2_f16(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(
        *reinterpret_cast<const ink2_f16x2_t*>(&a),
        *reinterpret_cast<const ink2_f16x2_t*>(&b), c, false);
}

__device__ __forceinline__ void q4_load_a_f16_xsum_lds(
    const __nv_bfloat16* __restrict__ A,
    int K,
    uint32_t* s_x_h2,
    float* s_xsum)
{
    const int tid = threadIdx.x;
    const int K4  = K >> 2;
    const int K32 = K >> 5;
    const uint2* a4 = reinterpret_cast<const uint2*>(A);
    for (int i = tid; i < K4; i += 128) {
        const uint2 u = a4[i];
        const half2 h0 = __floats2half2_rn(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u));
        const half2 h1 = __floats2half2_rn(__uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
        s_x_h2[i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
        s_x_h2[i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();
    if (tid < K32) {
        const uint4* xblk = reinterpret_cast<const uint4*>(s_x_h2 + tid * 16);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 xv = xblk[p];
            sum = ink2_dot2_f16(0x3C003C00u, xv.x, sum);
            sum = ink2_dot2_f16(0x3C003C00u, xv.y, sum);
            sum = ink2_dot2_f16(0x3C003C00u, xv.z, sum);
            sum = ink2_dot2_f16(0x3C003C00u, xv.w, sum);
        }
        s_xsum[tid] = sum;
    }
    __syncthreads();
}

__device__ __forceinline__ float q4_dot32_f16_lds(
    uint4 wv, float sc, const uint32_t* x_h2_16, float xsum_blk)
{
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4* x4 = reinterpret_cast<const uint4*>(x_h2_16);
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        const uint4 xv = x4[p];
        const uint32_t h0 = 0x64006400u | (w & 0x0000000Fu)          | ((w & 0x000000F0u) << 12);
        const uint32_t h1 = 0x64006400u | ((w >> 8)  & 0x0000000Fu)  | ((w & 0x0000F000u) << 4);
        const uint32_t h2 = 0x64006400u | ((w >> 16) & 0x0000000Fu)  | ((w & 0x00F00000u) >> 4);
        const uint32_t h3 = 0x64006400u | ((w >> 24) & 0x0000000Fu)  | ((w & 0xF0000000u) >> 12);
        acc = ink2_dot2_f16(h0, xv.x, acc);
        acc = ink2_dot2_f16(h1, xv.y, acc);
        acc = ink2_dot2_f16(h2, xv.z, acc);
        acc = ink2_dot2_f16(h3, xv.w, acc);
    }
    return (acc - 1032.0f * xsum_blk) * sc;
}

template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemv_q4_m1_fdot2_8lane_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int N, int K)
{
    __shared__ uint32_t s_x_h2[2048];
    __shared__ float    s_xsum[128];
    q4_load_a_f16_xsum_lds(A, K, s_x_h2, s_xsum);

    const int grp    = threadIdx.x >> 3; // 0..15 (16 rows/CTA)
    const int g_lane = threadIdx.x & 7;  // 0..7  (8 lanes/row -> 72/8=9, 64/8=8 exact!)
    const int row    = blockIdx.x * 16 + grp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;

    float acc = 0.0f;
    for (int blk = g_lane; blk < K32; blk += 8) {
        acc += q4_dot32_f16_lds(w32[blk], bf16_to_f32(sc_row[blk]), s_x_h2 + blk * 16, s_xsum[blk]);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (g_lane == 0) {
        if constexpr (SIGMOID_MUL_INPLACE) {
            const float g = 1.0f / (1.0f + expf(-acc));
            C[row] = f32_to_bf16(bf16_to_f32(C[row]) * g);
        } else if constexpr (std::is_same_v<OutT, float>) {
            C[row] = acc;
        } else {
            C[row] = f32_to_bf16(acc);
        }
    }
}

__global__ void __launch_bounds__(128) gemv_q4_sconv_add_m1_fdot2_8lane_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    const float* __restrict__ sconv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    __shared__ uint32_t s_x_h2[2048];
    __shared__ float    s_xsum[128];
    q4_load_a_f16_xsum_lds(A, K, s_x_h2, s_xsum);

    const int grp    = threadIdx.x >> 3;
    const int g_lane = threadIdx.x & 7;
    const int row    = blockIdx.x * 16 + grp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;

    float acc = 0.0f;
    for (int blk = g_lane; blk < K32; blk += 8) {
        acc += q4_dot32_f16_lds(w32[blk], bf16_to_f32(sc_row[blk]), s_x_h2 + blk * 16, s_xsum[blk]);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (g_lane == 0) {
        constexpr float INV_SQRT5 = 0.44721359549995793928f;
        const float cur = bf16_to_f32(f32_to_bf16(acc));
        const float s0 = conv_state[row * 3 + 0];
        const float s1 = conv_state[row * 3 + 1];
        const float s2 = conv_state[row * 3 + 2];
        const float conv = sconv_w[row * 4 + 0] * s0 + sconv_w[row * 4 + 1] * s1 +
                           sconv_w[row * 4 + 2] * s2 + sconv_w[row * 4 + 3] * cur;
        conv_state[row * 3 + 0] = s1;
        conv_state[row * 3 + 1] = s2;
        conv_state[row * 3 + 2] = cur;
        out_f32[row] = residual_f32[row] + bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    }
}

__global__ void __launch_bounds__(128) gemm_q4_qkv_m1_fdot2_8lane_kernel(
    const __nv_bfloat16* __restrict__ Aq,
    const __nv_bfloat16* __restrict__ Ak,
    const __nv_bfloat16* __restrict__ Av,
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv,
    __nv_bfloat16* __restrict__ Cq,
    __nv_bfloat16* __restrict__ Ck,
    __nv_bfloat16* __restrict__ Cv,
    int Nq, int Nkv, int K)
{
    __shared__ uint32_t s_x_h2[2048];
    __shared__ float    s_xsum[128];

    const int blk_row0 = blockIdx.x * 16;
    const __nv_bfloat16* A;
    const uint8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int base_row;
    if (blk_row0 < Nq) {
        A = Aq; W = Wq; S = Sq; C = Cq; base_row = blk_row0;
    } else if (blk_row0 < Nq + Nkv) {
        A = Ak; W = Wk; S = Sk; C = Ck; base_row = blk_row0 - Nq;
    } else {
        A = Av; W = Wv; S = Sv; C = Cv; base_row = blk_row0 - Nq - Nkv;
    }
    q4_load_a_f16_xsum_lds(A, K, s_x_h2, s_xsum);

    const int grp    = threadIdx.x >> 3;
    const int g_lane = threadIdx.x & 7;
    const int row    = base_row + grp;
    const int g_row  = blk_row0 + grp;
    if (g_row >= Nq + 2 * Nkv) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = S + (size_t)row * K32;

    float acc = 0.0f;
    for (int blk = g_lane; blk < K32; blk += 8) {
        acc += q4_dot32_f16_lds(w32[blk], bf16_to_f32(sc_row[blk]), s_x_h2 + blk * 16, s_xsum[blk]);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (g_lane == 0) C[row] = f32_to_bf16(acc);
}
#endif

template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemv_q4_m1_vec32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;
    const uint4* x8 = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int blk = lane; blk < K32; blk += 32) {
        acc += q4_dot32_bf16(
            w32[blk], bf16_to_f32(sc_row[blk]),
            x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
    }
    const float v = warp_sum(acc);
    if (lane == 0) {
        if constexpr (SIGMOID_MUL_INPLACE) {
            const float g = 1.0f / (1.0f + expf(-v));
            C[row] = f32_to_bf16(bf16_to_f32(C[row]) * g);
        } else if constexpr (std::is_same_v<OutT, float>) {
            C[row] = v;
        } else {
            C[row] = f32_to_bf16(v);
        }
    }
}

__global__ void __launch_bounds__(128) gemv_q4_sconv_add_m1_f32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    const float* __restrict__ sconv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;
    const uint4* x8 = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int blk = lane; blk < K32; blk += 32) {
        acc += q4_dot32_bf16(
            w32[blk], bf16_to_f32(sc_row[blk]),
            x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
    }
    const float v = warp_sum(acc);
    if (lane == 0) {
        constexpr float INV_SQRT5 = 0.44721359549995793928f;
        const float cur = bf16_to_f32(f32_to_bf16(v));
        const float s0 = conv_state[row * 3 + 0];
        const float s1 = conv_state[row * 3 + 1];
        const float s2 = conv_state[row * 3 + 2];
        const float conv = sconv_w[row * 4 + 0] * s0 + sconv_w[row * 4 + 1] * s1 +
                           sconv_w[row * 4 + 2] * s2 + sconv_w[row * 4 + 3] * cur;
        conv_state[row * 3 + 0] = s1;
        conv_state[row * 3 + 1] = s2;
        conv_state[row * 3 + 2] = cur;
        out_f32[row] = residual_f32[row] + bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    }
}

template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemm_small_m_q4_vec32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;
    float acc[16] = {};

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const float sc = bf16_to_f32(sc_row[blk]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
            acc[m] += q4_dot32_bf16(
                wv, sc,
                x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (SIGMOID_MUL_INPLACE) {
                const float g = 1.0f / (1.0f + expf(-v));
                C[(size_t)m * N + row] = f32_to_bf16(bf16_to_f32(C[(size_t)m * N + row]) * g);
            } else if constexpr (std::is_same_v<OutT, float>) {
                C[(size_t)m * N + row] = v;
            } else {
                C[(size_t)m * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Fused dual BF16 GEMM (1 <= M <= 8, K % 8 == 0): rows [0..N1-1] -> C1, [N1..N1+N2-1] -> C2
__global__ void __launch_bounds__(128) gemm_dual_bf16_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ W2,
    __nv_bfloat16* __restrict__ C1,
    __nv_bfloat16* __restrict__ C2,
    int M, int N1, int N2, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= N1 + N2) return;

    const bool is_second = (g_row >= N1);
    const int row = is_second ? (g_row - N1) : g_row;
    const uint4* w8 = reinterpret_cast<const uint4*>((is_second ? W2 : W1) + (size_t)row * K);
    const int K8 = K >> 3;

    float acc[16] = {};
    for (int blk = lane; blk < K8; blk += 32) {
        const uint4 wv = w8[blk];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[blk];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += bf16_to_f32(wb[i]) * bf16_to_f32(xb[i]);
            acc[m] += d;
        }
    }
    __nv_bfloat16* dst = is_second ? C2 : C1;
    const int stride = is_second ? N2 : N1;
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) dst[(size_t)m * stride + row] = f32_to_bf16(v);
    }
}

// High-occupancy 4-warps-per-row BF16 GEMV for small-N (e.g. N=64, K=4608 -> 64 blocks instead of 16)
template <typename OutT>
__global__ void __launch_bounds__(128) gemv_bf16_vec8_4w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N, int K)
{
    __shared__ float s_w[4];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k8 = K >> 3;

    float acc = 0.0f;
    for (int i = tid; i < k8; i += 128) {
        const uint4 xv = x8[i];
        const uint4 wv = w8[i];
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(__uint_as_float(xw[j] << 16), __uint_as_float(ww[j] << 16), acc);
            acc = fmaf(__uint_as_float(xw[j] & 0xFFFF0000u), __uint_as_float(ww[j] & 0xFFFF0000u), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            y[row] = f32_to_bf16(tot);
        } else {
            y[row] = tot;
        }
    }
}

// Fused BF16 input x FP32 weights -> FP32 output (1 <= M <= 8, K % 8 == 0)
// 1 block (4 warps = 128 threads) per output row -> 128 blocks for router (4x higher occupancy on 96-CU RDNA3!)
__global__ void __launch_bounds__(128) gemm_bf16_wf32_to_f32_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,
    const float* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float s_w[4][16];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int K8 = K >> 3;
    float acc[16] = {};

    for (int blk = tid; blk < K8; blk += 128) {
        const float4 wa = w4[blk * 2 + 0];
        const float4 wb = w4[blk * 2 + 1];
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[blk];
            acc[m] += wa.x * __uint_as_float(xv.x << 16) + wa.y * __uint_as_float(xv.x & 0xFFFF0000u) +
                      wa.z * __uint_as_float(xv.y << 16) + wa.w * __uint_as_float(xv.y & 0xFFFF0000u) +
                      wb.x * __uint_as_float(xv.z << 16) + wb.y * __uint_as_float(xv.z & 0xFFFF0000u) +
                      wb.z * __uint_as_float(xv.w << 16) + wb.w * __uint_as_float(xv.w & 0xFFFF0000u);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) s_w[warp][m] = v;
    }
    __syncthreads();
    if (tid < M) {
        C[(size_t)tid * N + row] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

// ---------------------------------------------------------------------------
// 8. Elementwise helpers: gated sigmoid mul, residual add, conversions, softcap, SwiGLU
// ---------------------------------------------------------------------------
__global__ void gated_sigmoid_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float a = bf16_to_f32(attn_out[idx]);
    const float g = bf16_to_f32(gate[idx]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(a * sig);
}

__global__ void add_f32_bf16_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    out[idx] = a[idx] + bf16_to_f32(b[idx]);
}

__global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    dst[idx] = bf16_to_f32(src[idx]);
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    dst[idx] = f32_to_bf16(src[idx]);
}

__global__ void softcap_f32_kernel(float* __restrict__ x, int num_elements, float cap, float inv_cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    x[idx] = tanhf(x[idx] * inv_cap) * cap;
}

__global__ void softcapped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int inter_size,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter_size) return;
    const __nv_bfloat16* row = gate_up + (size_t)t * (2 * inter_size);
    const float g = bf16_to_f32(row[i]);
    const float u = bf16_to_f32(row[inter_size + i]);
    const float g_cap = tanhf(g * inv_gate_cap) * gate_cap;
    const float g_sig = 1.0f / (1.0f + expf(-g));
    const float u_cap = tanhf(u * inv_up_cap) * up_cap;
    out[(size_t)t * inter_size + i] = f32_to_bf16(g_cap * g_sig * u_cap);
}

// ---------------------------------------------------------------------------
// 9. Top-K Router (128 experts, top-8, sigmoid + bias, route_scale)
// ---------------------------------------------------------------------------
template <typename LogitT = float>
__global__ void router_topk_kernel(
    const LogitT* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights,
    int num_experts,
    int top_k,
    float route_scale)
{
    const int t = blockIdx.x;
    const LogitT* row = logits + (size_t)t * num_experts;
    auto rd_logit = [&](int e) -> float {
        if constexpr (sizeof(LogitT) == 2) return bf16_to_f32(row[e]);
        else return row[e];
    };

    // Fast Wave32 register-only Top-K for num_experts <= 128 (4 experts/lane, 0 LDS, exact lower-index tie-break)
    if (num_experts <= 128 && top_k <= 16) {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        float sc[4], bi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + j * 32;
            if (e < num_experts) {
                const float s = 1.0f / (1.0f + __expf(-rd_logit(e)));
                sc[j] = s;
                bi[j] = s + (bias ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                bi[j] = -FLT_MAX;
            }
        }

        int32_t sel_e[16];
        float   sel_w[16];
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -FLT_MAX;
            int   be = 0;
            float bs = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = lane + j * 32;
                if (bi[j] > bv || (bi[j] == bv && e < be)) {
                    bv = bi[j];
                    be = e;
                    bs = sc[j];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int   oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov; be = oe; bs = os;
                }
            }
            if (lane == 0) {
                sel_e[k] = be;
                sel_w[k] = bs;
                sum_w += bs;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (lane + j * 32 == be) bi[j] = -FLT_MAX;
            }
        }
        if (lane == 0) {
            int32_t* idx_out = out_indices + (size_t)t * top_k;
            float* w_out = out_weights + (size_t)t * top_k;
            const float norm = route_scale / (sum_w + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                idx_out[k] = sel_e[k];
                w_out[k] = sel_w[k] * norm;
            }
        }
        return;
    }

    __shared__ float s_scores[256];
    __shared__ float s_biased[256];

    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        const float sc = 1.0f / (1.0f + expf(-rd_logit(e)));
        s_scores[e] = sc;
        s_biased[e] = sc + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t* idx_out = out_indices + (size_t)t * top_k;
        float* w_out = out_weights + (size_t)t * top_k;
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_val = -FLT_MAX;
            int best_e = 0;
            for (int e = 0; e < num_experts; ++e) {
                if (s_biased[e] > best_val) {
                    best_val = s_biased[e];
                    best_e = e;
                }
            }
            s_biased[best_e] = -FLT_MAX;
            idx_out[k] = best_e;
            const float w = s_scores[best_e];
            w_out[k] = w;
            sum_w += w;
        }
        const float norm = route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            w_out[k] *= norm;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. KV Cache Write & Inkling-2 Causal Attention (SWA / Full + RelBias + Sink)
// ---------------------------------------------------------------------------
__global__ void kv_cache_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_stride,
    int cache_slots,
    bool is_ring)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * kv_stride;
    if (idx >= total) return;
    const int t = idx / kv_stride;
    const int rem = idx % kv_stride;
    const int pos = (d_pos ? *d_pos : start_pos) + t;
    const int slot = is_ring ? (pos % cache_slots) : pos;
    k_cache[(size_t)slot * kv_stride + rem] = k_new[idx];
    v_cache[(size_t)slot * kv_stride + rem] = v_new[idx];
}

__global__ void kv_cache_write_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_tokens,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_pos,
    int slot_kv_cap,
    int kv_stride)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * kv_stride;
    if (idx >= total) return;
    const int t = idx / kv_stride;
    const int c = idx % kv_stride;
    const int slot_id = d_batch_slot_ids[t];
    const int pos = d_batch_pos[t];
    const size_t dst = (size_t)(slot_id * slot_kv_cap + pos) * (size_t)kv_stride + (size_t)c;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// Per-group-32 symmetric INT8 KV cache write (head_dim == 128 -> 4 warps = 4 groups of 32).
// Grid: num_tokens * num_kv_heads, Block: 128.
__global__ void __launch_bounds__(128) kv_cache_write_int8_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    bool is_ring)
{
    const int row = blockIdx.x;
    const int t   = row / num_kv_heads;
    const int kvh = row % num_kv_heads;
    const int grp  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int d    = threadIdx.x;       // 0..127

    const int pos  = (d_pos ? *d_pos : start_pos) + t;
    const int slot = is_ring ? (pos % cache_slots) : pos;

    const size_t src_off = (size_t)row * 128 + d;
    const float kf = bf16_to_f32(k_new[src_off]);
    const float vf = bf16_to_f32(v_new[src_off]);

    const float k_amax = warp_max(fabsf(kf));
    const float v_amax = warp_max(fabsf(vf));

    const float k_sc  = (k_amax > 1e-12f) ? (k_amax * (1.0f / 127.0f)) : 1.0f;
    const float v_sc  = (v_amax > 1e-12f) ? (v_amax * (1.0f / 127.0f)) : 1.0f;
    const float k_inv = (k_amax > 1e-12f) ? (127.0f / k_amax) : 0.0f;
    const float v_inv = (v_amax > 1e-12f) ? (127.0f / v_amax) : 0.0f;

    const int kq = static_cast<int>(rintf(fminf(fmaxf(kf * k_inv, -127.0f), 127.0f)));
    const int vq = static_cast<int>(rintf(fminf(fmaxf(vf * v_inv, -127.0f), 127.0f)));

    const size_t dst_head = (size_t)slot * num_kv_heads + kvh;
    k_cache_i8[dst_head * 128 + d] = static_cast<int8_t>(kq);
    v_cache_i8[dst_head * 128 + d] = static_cast<int8_t>(vq);

    if (lane == 0) {
        k_scale[dst_head * 4 + grp] = f32_to_bf16(k_sc);
        v_scale[dst_head * 4 + grp] = f32_to_bf16(v_sc);
    }
}

// 256 threads (8 Wave32 warps) per (token, q_head), head_dim == 128:
// Split-K FlashDecoding across 8 warps! Each warp handles a strided slice of keys with
// ZERO LDS / ZERO __syncthreads() in the K loop, then 1 final cross-warp merge + sink.
__global__ void inkling2_attention_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int NW = 8;
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_a[NW][128];

    const int t = blockIdx.y;
    const int qh = blockIdx.x;
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31 -> dims [lane*4 .. lane*4 + 3]
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int kv_stride_u2 = num_kv_heads * 32;

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + ((size_t)t * num_q_heads + qh) * 128);
    const uint2 qv = q_u2[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = bf16_to_f32(qp[0].x);
    const float q1 = bf16_to_f32(qp[0].y);
    const float q2 = bf16_to_f32(qp[1].x);
    const float q3 = bf16_to_f32(qp[1].y);

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache);
    const __nv_bfloat16* rel_row = rel_logits + ((size_t)t * num_q_heads + qh) * rel_extent;

    const int pos_q = (d_pos ? *d_pos : start_pos) + t;
    const int k_start = (sliding_window > 0 && pos_q >= sliding_window)
        ? (pos_q - sliding_window + 1)
        : 0;
    const int k_end = pos_q;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float m = -FLT_MAX;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int pos_k = k_start + warp; pos_k <= k_end; pos_k += NW) {
        const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
        const size_t kv_off = (size_t)slot * kv_stride_u2 + (size_t)kvh * 32 + lane;
        const uint2 kv = k_base[kv_off];
        const uint2 vv = v_base[kv_off];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);

        float dot = q0 * bf16_to_f32(kp[0].x) +
                    q1 * bf16_to_f32(kp[0].y) +
                    q2 * bf16_to_f32(kp[1].x) +
                    q3 * bf16_to_f32(kp[1].y);
        float score = warp_sum(dot) * INV_SQRT128;

        const int dist = pos_q - pos_k;
        if (dist >= 0 && dist < rel_extent) {
            score += bf16_to_f32(rel_row[dist]);
        }
        if (kv_logit_bias) {
            score += kv_logit_bias[pos_k];
        }

        const float m_new = fmaxf(m, score);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        a0 = a0 * alpha + p * bf16_to_f32(vp[0].x);
        a1 = a1 * alpha + p * bf16_to_f32(vp[0].y);
        a2 = a2 * alpha + p * bf16_to_f32(vp[1].x);
        a3 = a3 * alpha + p * bf16_to_f32(vp[1].y);
        m = m_new;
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
        const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
        float m_final = sink_logit;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_m[w] > m_final) m_final = s_m[w];
        }
        float l_final = expf(sink_logit - m_final);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_final);
                l_final += s_l[w] * sc;
                o0 += s_a[w][lane * 4 + 0] * sc;
                o1 += s_a[w][lane * 4 + 1] * sc;
                o2 += s_a[w][lane * 4 + 2] * sc;
                o3 += s_a[w][lane * 4 + 3] * sc;
            }
        }
        const float inv_l = 1.0f / l_final;
        uint2 out_u2;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        op[0].x = f32_to_bf16(o0 * inv_l);
        op[0].y = f32_to_bf16(o1 * inv_l);
        op[1].x = f32_to_bf16(o2 * inv_l);
        op[1].y = f32_to_bf16(o3 * inv_l);
        reinterpret_cast<uint2*>(out + ((size_t)t * num_q_heads + qh) * 128)[lane] = out_u2;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
using fa_bf16x16_t = short __attribute__((ext_vector_type(16)));
using fa_f32x8_t   = float __attribute__((ext_vector_type(8)));

using fa_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fa_bf16x16_t fa_ld_bf16x16(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    fa_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(fa_bf16x16_t, v);
}

__device__ __forceinline__ fa_f32x8_t fa_wmma_16x16x16(
    fa_bf16x16_t a, fa_bf16x16_t b, fa_f32x8_t c)
{
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ uint32_t q4_pack_bf16x2_rne(float f0, float f1) {
    uint32_t u0 = __float_as_uint(f0);
    uint32_t u1 = __float_as_uint(f1);
    u0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
    u1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16;
    return u0 | (u1 << 16);
}

__device__ __forceinline__ fa_bf16x16_t q4_unpack16_to_bf16x16(uint32_t w0, uint32_t w1, float sc) {
    fa_u32x8_t v;
    v[0] = q4_pack_bf16x2_rne(float(int(w0 & 0xFu) - 8) * sc,          float(int((w0 >> 4)  & 0xFu) - 8) * sc);
    v[1] = q4_pack_bf16x2_rne(float(int((w0 >> 8)  & 0xFu) - 8) * sc,  float(int((w0 >> 12) & 0xFu) - 8) * sc);
    v[2] = q4_pack_bf16x2_rne(float(int((w0 >> 16) & 0xFu) - 8) * sc,  float(int((w0 >> 20) & 0xFu) - 8) * sc);
    v[3] = q4_pack_bf16x2_rne(float(int((w0 >> 24) & 0xFu) - 8) * sc,  float(int((w0 >> 28) & 0xFu) - 8) * sc);
    v[4] = q4_pack_bf16x2_rne(float(int(w1 & 0xFu) - 8) * sc,          float(int((w1 >> 4)  & 0xFu) - 8) * sc);
    v[5] = q4_pack_bf16x2_rne(float(int((w1 >> 8)  & 0xFu) - 8) * sc,  float(int((w1 >> 12) & 0xFu) - 8) * sc);
    v[6] = q4_pack_bf16x2_rne(float(int((w1 >> 16) & 0xFu) - 8) * sc,  float(int((w1 >> 20) & 0xFu) - 8) * sc);
    v[7] = q4_pack_bf16x2_rne(float(int((w1 >> 24) & 0xFu) - 8) * sc,  float(int((w1 >> 28) & 0xFu) - 8) * sc);
    return __builtin_bit_cast(fa_bf16x16_t, v);
}

// RDNA3 Wave32 Native BF16 WMMA Q4_0 Small-M GEMM (3 <= M <= 16, K % 32 == 0):
// 4 warps (128t) split K across 16 output rows -> zero A conversion, 16 tokens in 1 WMMA tile!
template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemm_small_m_q4_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float s_red[3][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = blockIdx.x * 16;
    const int r_in = n0 + l16;
    const bool r_valid = (r_in < N);
    const bool m_valid = (l16 < M);

    const int K32 = K >> 5;
    const uint4* w32 = r_valid ? reinterpret_cast<const uint4*>(W_q4 + (size_t)r_in * (K >> 1)) : nullptr;
    const __nv_bfloat16* sc_row = r_valid ? (blk_scale + (size_t)r_in * K32) : nullptr;
    const __nv_bfloat16* a_row  = m_valid ? (A + (size_t)l16 * K) : nullptr;

    const fa_bf16x16_t zero_frag = {};
    fa_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = warp; blk < K32; blk += 4) {
        fa_bf16x16_t a0 = zero_frag, a1 = zero_frag;
        if (r_valid) {
            const uint4 wv = w32[blk];
            const float sc = bf16_to_f32(sc_row[blk]);
            a0 = q4_unpack16_to_bf16x16(wv.x, wv.y, sc);
            a1 = q4_unpack16_to_bf16x16(wv.z, wv.w, sc);
        }
        const fa_bf16x16_t b0 = m_valid ? fa_ld_bf16x16(a_row + blk * 32)      : zero_frag;
        const fa_bf16x16_t b1 = m_valid ? fa_ld_bf16x16(a_row + blk * 32 + 16) : zero_frag;
        acc = fa_wmma_16x16x16(a0, b0, acc);
        acc = fa_wmma_16x16x16(a1, b1, acc);
    }

    if (warp > 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp - 1][l16][2 * i + hi] = acc[i];
        }
    }
    __syncthreads();

    if (warp == 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = 2 * i + hi;
            const int row = n0 + r_loc;
            if (row < N) {
                const float v = acc[i] + s_red[0][l16][r_loc] + s_red[1][l16][r_loc] + s_red[2][l16][r_loc];
                if constexpr (SIGMOID_MUL_INPLACE) {
                    const float g = 1.0f / (1.0f + __expf(-v));
                    C[(size_t)l16 * N + row] = f32_to_bf16(bf16_to_f32(C[(size_t)l16 * N + row]) * g);
                } else if constexpr (std::is_same_v<OutT, float>) {
                    C[(size_t)l16 * N + row] = v;
                } else {
                    C[(size_t)l16 * N + row] = f32_to_bf16(v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) gemm_q4_qkv_small_m_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ Aq,
    const __nv_bfloat16* __restrict__ Ak,
    const __nv_bfloat16* __restrict__ Av,
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv,
    __nv_bfloat16* __restrict__ Cq,
    __nv_bfloat16* __restrict__ Ck,
    __nv_bfloat16* __restrict__ Cv,
    int M, int Nq, int Nkv, int K)
{
    __shared__ float s_red[3][16][16];
    const int blk_row0 = blockIdx.x * 16;
    const __nv_bfloat16* A;
    const uint8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int base_row, N;
    if (blk_row0 < Nq) {
        A = Aq; W = Wq; S = Sq; C = Cq; base_row = blk_row0; N = Nq;
    } else if (blk_row0 < Nq + Nkv) {
        A = Ak; W = Wk; S = Sk; C = Ck; base_row = blk_row0 - Nq; N = Nkv;
    } else {
        A = Av; W = Wv; S = Sv; C = Cv; base_row = blk_row0 - Nq - Nkv; N = Nkv;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_in = base_row + l16;
    const bool r_valid = (r_in < N);
    const bool m_valid = (l16 < M);

    const int K32 = K >> 5;
    const uint4* w32 = r_valid ? reinterpret_cast<const uint4*>(W + (size_t)r_in * (K >> 1)) : nullptr;
    const __nv_bfloat16* sc_row = r_valid ? (S + (size_t)r_in * K32) : nullptr;
    const __nv_bfloat16* a_row  = m_valid ? (A + (size_t)l16 * K) : nullptr;

    const fa_bf16x16_t zero_frag = {};
    fa_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = warp; blk < K32; blk += 4) {
        fa_bf16x16_t a0 = zero_frag, a1 = zero_frag;
        if (r_valid) {
            const uint4 wv = w32[blk];
            const float sc = bf16_to_f32(sc_row[blk]);
            a0 = q4_unpack16_to_bf16x16(wv.x, wv.y, sc);
            a1 = q4_unpack16_to_bf16x16(wv.z, wv.w, sc);
        }
        const fa_bf16x16_t b0 = m_valid ? fa_ld_bf16x16(a_row + blk * 32)      : zero_frag;
        const fa_bf16x16_t b1 = m_valid ? fa_ld_bf16x16(a_row + blk * 32 + 16) : zero_frag;
        acc = fa_wmma_16x16x16(a0, b0, acc);
        acc = fa_wmma_16x16x16(a1, b1, acc);
    }

    if (warp > 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp - 1][l16][2 * i + hi] = acc[i];
        }
    }
    __syncthreads();

    if (warp == 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = 2 * i + hi;
            const int row = base_row + r_loc;
            if (row < N) {
                const float v = acc[i] + s_red[0][l16][r_loc] + s_red[1][l16][r_loc] + s_red[2][l16][r_loc];
                C[(size_t)l16 * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Native RDNA3 BF16 WMMA 16x16x16 small-M per-row INT8 GEMM (3 <= M <= 16, K % 16 == 0).
// Every int8 value [-127..+127] is exact in BF16, and row_scale is applied once at epilogue.
template <typename OutT>
__global__ void __launch_bounds__(128) gemm_small_m_int8_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float s_red[3][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = blockIdx.x * 16;
    const int r_in = n0 + l16;
    const bool r_valid = (r_in < N);
    const bool m_valid = (l16 < M);

    const uint4* w16 = r_valid ? reinterpret_cast<const uint4*>(W_i8 + (size_t)r_in * K) : nullptr;
    const __nv_bfloat16* a_row = m_valid ? (A + (size_t)l16 * K) : nullptr;
    const int K16 = K >> 4;

    const fa_bf16x16_t zero_frag = {};
    fa_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = warp; blk < K16; blk += 4) {
        fa_bf16x16_t wa = zero_frag;
        if (r_valid) {
            const uint4 wv = w16[blk];
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wa[j] = static_cast<int16_t>(__float_as_uint(float(wb[j])) >> 16);
            }
        }
        const fa_bf16x16_t wb_frag = m_valid ? fa_ld_bf16x16(a_row + blk * 16) : zero_frag;
        acc = fa_wmma_16x16x16(wa, wb_frag, acc);
    }

    if (warp > 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp - 1][l16][2 * i + hi] = acc[i];
        }
    }
    __syncthreads();

    if (warp == 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = 2 * i + hi;
            const int row = n0 + r_loc;
            if (row < N) {
                const float v = (acc[i] + s_red[0][l16][r_loc] + s_red[1][l16][r_loc] + s_red[2][l16][r_loc]) * row_scale[row];
                if constexpr (std::is_same_v<OutT, float>) {
                    C[(size_t)l16 * N + row] = v;
                } else {
                    C[(size_t)l16 * N + row] = f32_to_bf16(v);
                }
            }
        }
    }
}

// Native RDNA3 BF16 WMMA 16x16x16 small-M BF16 GEMM (3 <= M <= 16, K % 16 == 0).
template <typename OutT, int NW = 4>
__global__ void __launch_bounds__(NW * 32) gemm_small_m_bf16_wmma_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float s_red[NW - 1][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n0   = blockIdx.x * 16;
    const int r_in = n0 + l16;
    const bool r_valid = (r_in < N);
    const bool m_valid = (l16 < M);

    const __nv_bfloat16* b_row = r_valid ? (B + (size_t)r_in * K) : nullptr;
    const __nv_bfloat16* a_row = m_valid ? (A + (size_t)l16 * K)  : nullptr;
    const int K16 = K >> 4;

    const fa_bf16x16_t zero_frag = {};
    fa_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = warp; blk < K16; blk += NW) {
        const fa_bf16x16_t wa = r_valid ? fa_ld_bf16x16(b_row + blk * 16) : zero_frag;
        const fa_bf16x16_t wb = m_valid ? fa_ld_bf16x16(a_row + blk * 16) : zero_frag;
        acc = fa_wmma_16x16x16(wa, wb, acc);
    }

    if (warp > 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp - 1][l16][2 * i + hi] = acc[i];
        }
    }
    __syncthreads();

    if (warp == 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = 2 * i + hi;
            const int row = n0 + r_loc;
            if (row < N) {
                float v = acc[i];
#pragma unroll
                for (int w = 0; w < NW - 1; ++w) v += s_red[w][l16][r_loc];
                if constexpr (std::is_same_v<OutT, float>) {
                    C[(size_t)l16 * N + row] = v;
                } else {
                    C[(size_t)l16 * N + row] = f32_to_bf16(v);
                }
            }
        }
    }
}

// Native RDNA3 BF16 WMMA 16x16x16 dual BF16 GEMM (3 <= M <= 16, K % 16 == 0).
__global__ void __launch_bounds__(128) gemm_dual_bf16_small_m_wmma_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ W2,
    __nv_bfloat16* __restrict__ C1,
    __nv_bfloat16* __restrict__ C2,
    int M, int N1, int N2, int K, int b1)
{
    __shared__ float s_red[3][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bid  = blockIdx.x;

    const bool is_second = (bid >= b1);
    const int base_row = is_second ? ((bid - b1) * 16) : (bid * 16);
    const int N = is_second ? N2 : N1;
    const __nv_bfloat16* W = is_second ? W2 : W1;
    __nv_bfloat16* C = is_second ? C2 : C1;

    const int r_in = base_row + l16;
    const bool r_valid = (r_in < N);
    const bool m_valid = (l16 < M);
    const __nv_bfloat16* w_row = r_valid ? (W + (size_t)r_in * K) : nullptr;
    const __nv_bfloat16* a_row = m_valid ? (A + (size_t)l16 * K)  : nullptr;
    const int K16 = K >> 4;

    const fa_bf16x16_t zero_frag = {};
    fa_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = warp; blk < K16; blk += 4) {
        const fa_bf16x16_t wa = r_valid ? fa_ld_bf16x16(w_row + blk * 16) : zero_frag;
        const fa_bf16x16_t wb = m_valid ? fa_ld_bf16x16(a_row + blk * 16) : zero_frag;
        acc = fa_wmma_16x16x16(wa, wb, acc);
    }

    if (warp > 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_red[warp - 1][l16][2 * i + hi] = acc[i];
        }
    }
    __syncthreads();

    if (warp == 0 && m_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = 2 * i + hi;
            const int row = base_row + r_loc;
            if (row < N) {
                const float v = acc[i] + s_red[0][l16][r_loc] + s_red[1][l16][r_loc] + s_red[2][l16][r_loc];
                C[(size_t)l16 * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Native RDNA3 BF16 WMMA fused L2Clip + rel_proj logits for d_rel == 16, (M * H_q) % 16 == 0.
// Grid: ((M * H_q) / 16, (rel_extent + 63) / 64), Block: 128 (4 warps x 16 cols = 64 cols/CTA).
__global__ void __launch_bounds__(128) rel_l2clip_logits_small_m_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ rel_st,
    const __nv_bfloat16* __restrict__ rel_l2_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ rel_log_out,
    int total_rows,
    int num_q_heads,
    int rel_extent,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr)
{
    __shared__ __nv_bfloat16 s_st[16][16];
    __shared__ __nv_bfloat16 s_out[4][16][17];

    const int tid = threadIdx.x;
    const int row_base = blockIdx.x * 16;

    if (tid < 16) {
        const int row = row_base + tid;
        if (row < total_rows) {
            const int t   = row / num_q_heads;
            const int qh  = row - t * num_q_heads;
            const uint4* st8 = reinterpret_cast<const uint4*>(rel_st + (size_t)row * 16);
            const uint4 v0 = st8[0];
            const uint4 v1 = st8[1];
            const __nv_bfloat16* bp0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
            const __nv_bfloat16* bp1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
            float vals[16];
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float x = bf16_to_f32(bp0[k]);
                if (rel_l2_scale) x *= bf16_to_f32(rel_l2_scale[(size_t)qh * 16 + k]);
                vals[k] = x;
                sum_sq += x * x;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float x = bf16_to_f32(bp1[k]);
                if (rel_l2_scale) x *= bf16_to_f32(rel_l2_scale[(size_t)qh * 16 + 8 + k]);
                vals[8 + k] = x;
                sum_sq += x * x;
            }
            float clip = threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            float tau = 1.0f;
            if (log_scaling) {
                const int eff_pos = d_batch_pos ? d_batch_pos[t] : [&]() {
                    const int base_pos = d_pos ? *d_pos : start_pos;
                    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
                    const int branch_b = bspec & 0xFF;
                    const int fork_d   = (bspec >> 8) & 0xFF;
                    const int log_t    = (branch_b > 0 && t >= branch_b) ? (fork_d + 1 + (t - branch_b)) : t;
                    return base_pos + log_t;
                }();
                const float ratio = float(eff_pos + 1) / log_n_floor;
                if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float clipped = bf16_to_f32(f32_to_bf16(vals[k] * clip));
                s_st[tid][k] = f32_to_bf16(clipped * tau);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) s_st[tid][k] = f32_to_bf16(0.0f);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int e_base = blockIdx.y * 64 + warp * 16;
    if (e_base >= rel_extent) return;

    const int e_col = e_base + l16;
    const bool e_valid = (e_col < rel_extent);
    const int16_t* proj_i16 = reinterpret_cast<const int16_t*>(rel_proj);
    fa_bf16x16_t a_frag = {};
    if (e_valid) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a_frag[k] = proj_i16[(size_t)k * rel_extent + e_col];
        }
    }
    const fa_bf16x16_t b_frag = fa_ld_bf16x16(&s_st[l16][0]);
    const fa_f32x8_t zero_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const fa_f32x8_t acc = fa_wmma_16x16x16(a_frag, b_frag, zero_acc);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_out[warp][l16][2 * i + hi] = f32_to_bf16(acc[i]);
    }
    __syncwarp();

    if (e_valid) {
#pragma unroll
        for (int rr = hi; rr < 16; rr += 2) {
            if (row_base + rr < total_rows) {
                rel_log_out[(size_t)(row_base + rr) * rel_extent + e_col] = s_out[warp][rr][l16];
            }
        }
    }
}

// RDNA 3/3.5/4 Wave32 BF16 WMMA FlashAttention-2 Prefill (BQ=64 or 128, BK=32, D=128)
// Keeps Q in LDS (s_q) instead of 64 VGPRs -> ZERO VGPR spills (down from 223 spills!), <=128 VGPRs, 2x less K/V DRAM!
// Grid: (num_q_heads, (num_tokens + BQ-1)/BQ), Block: BQ_WARPS*32 (4 or 8 warps x 16 Q rows)
// Exact parity with inkling2_attention_d128_kernel (causal, SWA ring, rel_logits, attention sinks).
// INT8_KV=true reads per-group-32 int8 KV cache + BF16 scales and dequantizes on LDS load.
template <bool INT8_KV, int BQ_WARPS = 4, bool SPARSE_PREFILL = false>
__global__ void __launch_bounds__(BQ_WARPS * 32) inkling2_flash_attn_wmma_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_void,
    const void* __restrict__ v_cache_void,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias,
    const __nv_bfloat16* __restrict__ k_blk_min = nullptr,
    const __nv_bfloat16* __restrict__ k_blk_max = nullptr)
{
    constexpr int BQ       = BQ_WARPS * 16;
    constexpr int BK       = 32;
    constexpr int THREADS  = BQ_WARPS * 32;
    constexpr int LD_ROWS  = THREADS / 16;     // 8 (BQ=64) or 16 (BQ=128)
    constexpr int Q_PASS   = BQ / LD_ROWS;     // 8 (BQ=64) or 8  (BQ=128)
    constexpr int KV_PASS  = BK / LD_ROWS;     // 4 (BQ=64) or 2  (BQ=128)
    constexpr int D_STRIDE = 136; // 128 + 8 BF16 padding for K (16B aligned)
    constexpr int Q_STRIDE = (BQ_WARPS == 4) ? 128 : 136; // <32 KiB LDS for BQ=64 (2 CTAs/WGP on RDNA3!)
    constexpr int K_STRIDE = 40;  // 32 + 8 BF16 padding for V^T (16B aligned)
    constexpr int P_STRIDE = (BQ_WARPS == 4) ? 32 : 40;
    union SharedKV {
        __nv_bfloat16 k[BK][D_STRIDE];
        __nv_bfloat16 vt[128][K_STRIDE];
    };
    __shared__ __nv_bfloat16 s_q[BQ][Q_STRIDE];
    __shared__ SharedKV s_kv;
    __shared__ __nv_bfloat16 s_p[BQ][P_STRIDE];
    __shared__ float s_kbias[BK];
    __shared__ int32_t s_sel_blks[SPARSE_PREFILL ? 192 : 1];
    __shared__ int s_n_sel;

    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * BQ;
    if (q_blk >= num_tokens) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int q_cnt = min(BQ, num_tokens - q_blk);

    // 1. Stage Q[BQ][128] into s_q (coalesced uint4 loads) — stays resident in LDS across all K tiles!
    const int ld_r0 = tid >> 4; // 0..LD_ROWS-1
    const int ld_d8 = tid & 15; // 0..15 (16 x 8 = 128 BF16s)
#pragma unroll
    for (int pass = 0; pass < Q_PASS; ++pass) {
        const int r = pass * LD_ROWS + ld_r0;
        const int t_idx = q_blk + min(r, q_cnt - 1);
        const uint4* q8 = reinterpret_cast<const uint4*>(q + ((size_t)t_idx * num_q_heads + qh) * 128);
        const int q_col = (Q_STRIDE == 128)
            ? (((ld_d8 >> 1) ^ (r & 3)) * 16 + (ld_d8 & 1) * 8)
            : (ld_d8 * 8);
        *reinterpret_cast<uint4*>(&s_q[r][q_col]) = q8[ld_d8];
    }
    __syncthreads();

    // Per-Q-row online softmax state (l16 = local Q row in warp; hi=0/1 split K & D indices)
    const int q_local = warp * 16 + l16;
    const int q_tok = q_blk + q_local;
    const bool q_valid = (q_tok < num_tokens);
    const int pos_q = start_pos + q_tok;
    const __nv_bfloat16* rel_row = q_valid
        ? (rel_logits + ((size_t)q_tok * num_q_heads + qh) * rel_extent)
        : nullptr;

    float m_row = -FLT_MAX;
    float l_row = 0.0f;
    fa_f32x8_t o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0,0,0,0,0,0,0,0};

    const int pos_q_first = start_pos + q_blk;
    const int pos_q_last  = start_pos + q_blk + q_cnt - 1;
    const int k_min = (sliding_window > 0 && pos_q_first >= sliding_window)
        ? (pos_q_first - sliding_window + 1)
        : 0;
    const int k_max = pos_q_last;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    int num_k_tiles = ((k_max - k_min) / BK) + 1;
    if constexpr (SPARSE_PREFILL) {
        // Quest per-Q-head interval upper-bound selection over 64-token INT8 KV blocks.
        // Reuses s_kv (10 KiB) & s_p (10 KiB) before the K-tile loop (0 extra DRAM scratch!).
        constexpr int SP_SINK    = 2;    // tokens 0..127
        constexpr int SP_REC     = 32;   // 2,048 recent tokens before pos_q_first
        constexpr int SP_TOPK    = 128;  // 8,192 highest-scoring middle tokens
        constexpr int SP_MAX_MID = 2560; // fits in s_p[128][40] (10,240 B = 2,560 floats -> 163,840+ tok)
        const int last_blk = k_max >> 6;
        const int rec_beg  = max(SP_SINK, (pos_q_first >> 6) - SP_REC);
        const int raw_mid  = rec_beg - SP_SINK;
        if (raw_mid <= SP_TOPK) {
            if (tid == 0) {
                const int nb = min(192, last_blk + 1);
                for (int b = 0; b < nb; ++b) s_sel_blks[b] = b;
                s_n_sel = nb;
            }
            __syncthreads();
        } else {
            float* s_qmin = reinterpret_cast<float*>(&s_kv);
            float* s_qmax = s_qmin + 128;
            float* heap_v = s_qmax + 128;
            int32_t* heap_i = reinterpret_cast<int32_t*>(heap_v + SP_TOPK);
            float* s_scores = reinterpret_cast<float*>(&s_p[0][0]);

            if (tid < 128) {
                float mn = FLT_MAX, mx = -FLT_MAX;
                for (int r = 0; r < q_cnt; ++r) {
                    const float v = bf16_to_f32(s_q[r][tid]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                s_qmin[tid] = mn;
                s_qmax[tid] = mx;
            }
            __syncthreads();

            const int mid_cnt  = min(SP_MAX_MID, raw_mid);
            const int mid_base = rec_beg - mid_cnt;
            const uint2* kmin_u2 = reinterpret_cast<const uint2*>(k_blk_min);
            const uint2* kmax_u2 = reinterpret_cast<const uint2*>(k_blk_max);
            const int d0 = lane * 4;
            const float qmn0 = s_qmin[d0 + 0], qmn1 = s_qmin[d0 + 1], qmn2 = s_qmin[d0 + 2], qmn3 = s_qmin[d0 + 3];
            const float qmx0 = s_qmax[d0 + 0], qmx1 = s_qmax[d0 + 1], qmx2 = s_qmax[d0 + 2], qmx3 = s_qmax[d0 + 3];

            for (int mi = warp; mi < mid_cnt; mi += BQ_WARPS) {
                const int blk = mid_base + mi;
                const size_t off = (static_cast<size_t>(blk) * num_kv_heads + kvh) * 32 + lane;
                const uint2 mnv = kmin_u2[off];
                const uint2 mxv = kmax_u2[off];
                const __nv_bfloat162* mnp = reinterpret_cast<const __nv_bfloat162*>(&mnv);
                const __nv_bfloat162* mxp = reinterpret_cast<const __nv_bfloat162*>(&mxv);
                const float kmn0 = bf16_to_f32(mnp[0].x), kmn1 = bf16_to_f32(mnp[0].y);
                const float kmn2 = bf16_to_f32(mnp[1].x), kmn3 = bf16_to_f32(mnp[1].y);
                const float kmx0 = bf16_to_f32(mxp[0].x), kmx1 = bf16_to_f32(mxp[0].y);
                const float kmx2 = bf16_to_f32(mxp[1].x), kmx3 = bf16_to_f32(mxp[1].y);

                auto hi_prod = [](float a0, float a1, float b0, float b1) -> float {
                    return fmaxf(fmaxf(a0 * b0, a0 * b1), fmaxf(a1 * b0, a1 * b1));
                };
                float dot = hi_prod(qmn0, qmx0, kmn0, kmx0) + hi_prod(qmn1, qmx1, kmn1, kmx1) +
                            hi_prod(qmn2, qmx2, kmn2, kmx2) + hi_prod(qmn3, qmx3, kmn3, kmx3);
                float sc = warp_sum(dot) * INV_SQRT128;
                if (lane == 0) {
                    if (kv_logit_bias) sc += kv_logit_bias[blk << 6];
                    s_scores[mi] = sc;
                }
            }
            __syncthreads();

            if (tid == 0) {
                for (int k = 0; k < SP_TOPK; ++k) {
                    heap_v[k] = -FLT_MAX;
                    heap_i[k] = mid_base + k;
                }
                for (int mi = 0; mi < mid_cnt; ++mi) {
                    const float v = s_scores[mi];
                    if (v <= heap_v[0]) continue;
                    heap_v[0] = v;
                    heap_i[0] = mid_base + mi;
                    int p = 0;
                    while (true) {
                        int l = 2 * p + 1;
                        if (l >= SP_TOPK) break;
                        int r = l + 1;
                        int sm = (r < SP_TOPK && heap_v[r] < heap_v[l]) ? r : l;
                        if (heap_v[p] <= heap_v[sm]) break;
                        float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                        int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                        p = sm;
                    }
                }
                int out_n = 0;
                for (int b = 0; b < SP_SINK; ++b) s_sel_blks[out_n++] = b;
                for (int k = 0; k < SP_TOPK; ++k) s_sel_blks[out_n++] = heap_i[k];
                for (int b = rec_beg; b <= last_blk && out_n < 192; ++b) s_sel_blks[out_n++] = b;
                s_n_sel = out_n;
            }
            __syncthreads();
        }
        num_k_tiles = s_n_sel * 2;
    }

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int k0 = SPARSE_PREFILL
            ? ((s_sel_blks[kt_idx >> 1] << 6) + ((kt_idx & 1) << 5))
            : (k_min + kt_idx * BK);
        if constexpr (SPARSE_PREFILL) {
            if (k0 > k_max) continue;
        }
        const int k_cnt = min(BK, k_max - k0 + 1);

        // 2. Coalesced load of K[BK][128] into s_kv.k (+ optional KV logit bias into LDS)
        if (tid < BK) {
            s_kbias[tid] = (kv_logit_bias && tid < k_cnt) ? kv_logit_bias[k0 + tid] : 0.0f;
        }
#pragma unroll
        for (int pass = 0; pass < KV_PASS; ++pass) {
            const int r = pass * LD_ROWS + ld_r0;
            const int pos_k = k0 + min(r, k_cnt - 1);
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t head_off = (size_t)slot * num_kv_heads + kvh;
            if constexpr (!INT8_KV) {
                const __nv_bfloat16* k_cache = reinterpret_cast<const __nv_bfloat16*>(k_cache_void);
                const uint4* k8 = reinterpret_cast<const uint4*>(k_cache + head_off * 128);
                *reinterpret_cast<uint4*>(&s_kv.k[r][ld_d8 * 8]) = k8[ld_d8];
            } else {
                const int8_t* k_cache_i8 = reinterpret_cast<const int8_t*>(k_cache_void);
                const uint2 ki = reinterpret_cast<const uint2*>(k_cache_i8 + head_off * 128)[ld_d8];
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ki);
                const float ks = bf16_to_f32(k_scale[head_off * 4 + (ld_d8 >> 2)]);
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) out8[j] = f32_to_bf16(float(kb[j]) * ks);
                *reinterpret_cast<uint4*>(&s_kv.k[r][ld_d8 * 8]) = *reinterpret_cast<const uint4*>(out8);
            }
        }
        __syncthreads();

        // 3. S^T = K @ Q^T: 2 tiles of 16 keys -> s_acc[2] (l16 = Q row, 2*i+hi = K col)
        //    Keep d-loop unrolled by 1 so q_frag & k_frag reuse the same 16 VGPRs (0 spills!).
        fa_f32x8_t s_acc0 = {0,0,0,0,0,0,0,0};
        fa_f32x8_t s_acc1 = {0,0,0,0,0,0,0,0};
#pragma unroll 1
        for (int d = 0; d < 8; ++d) {
            const int q_col = (Q_STRIDE == 128) ? ((d ^ (q_local & 3)) * 16) : (d * 16);
            const fa_bf16x16_t q_frag = fa_ld_bf16x16(&s_q[q_local][q_col]);
            const fa_bf16x16_t k_frag0 = fa_ld_bf16x16(&s_kv.k[l16][d * 16]);
            const fa_bf16x16_t k_frag1 = fa_ld_bf16x16(&s_kv.k[16 + l16][d * 16]);
            s_acc0 = fa_wmma_16x16x16(k_frag0, q_frag, s_acc0);
            s_acc1 = fa_wmma_16x16x16(k_frag1, q_frag, s_acc1);
        }
        __syncthreads();

        // 4. Online softmax + relative bias + causal/SWA mask (zero LDS reduction!)
        fa_f32x8_t s_acc[2] = { s_acc0, s_acc1 };
        float tile_max = -FLT_MAX;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                const int pos_k = k0 + k_off;
                const int dist = pos_q - pos_k;
                if (q_valid && k_off < k_cnt && pos_k <= pos_q &&
                    (sliding_window <= 0 || dist < sliding_window)) {
                    float sc = s_acc[kt][i] * INV_SQRT128;
                    if (dist >= 0 && dist < rel_extent) {
                        sc += bf16_to_f32(rel_row[dist]);
                    }
                    sc += s_kbias[k_off];
                    s_acc[kt][i] = sc;
                    if (sc > tile_max) tile_max = sc;
                } else {
                    s_acc[kt][i] = -FLT_MAX;
                }
            }
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 16));

        const float m_new = fmaxf(m_row, tile_max);
        const float alpha = (m_row == -FLT_MAX) ? 0.0f : __expf(m_row - m_new);

        float tile_sum = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                float p = (s_acc[kt][i] > -1e30f) ? __expf(s_acc[kt][i] - m_new) : 0.0f;
                tile_sum += p;
                s_p[q_local][k_off] = f32_to_bf16(p);
            }
        }
        tile_sum += __shfl_xor_sync(0xFFFFFFFFu, tile_sum, 16);

        if (alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[d][i] *= alpha;
            }
        }
        l_row = l_row * alpha + tile_sum;
        m_row = m_new;

        // 5. Coalesced load of V[BK][128] and transpose into s_kv.vt[128][BK]
#pragma unroll
        for (int pass = 0; pass < KV_PASS; ++pass) {
            const int r = pass * LD_ROWS + ld_r0;
            const int pos_k = k0 + min(r, k_cnt - 1);
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t head_off = (size_t)slot * num_kv_heads + kvh;
            const int d_base = ld_d8 * 8;
            if constexpr (!INT8_KV) {
                const __nv_bfloat16* v_cache = reinterpret_cast<const __nv_bfloat16*>(v_cache_void);
                const uint4* v8 = reinterpret_cast<const uint4*>(v_cache + head_off * 128);
                const uint4 vv = v8[ld_d8];
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jj = (j + ld_d8) & 7;
                    s_kv.vt[d_base + jj][r] = vb[jj];
                }
            } else {
                const int8_t* v_cache_i8 = reinterpret_cast<const int8_t*>(v_cache_void);
                const uint2 vi = reinterpret_cast<const uint2*>(v_cache_i8 + head_off * 128)[ld_d8];
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vi);
                const float vs = bf16_to_f32(v_scale[head_off * 4 + (ld_d8 >> 2)]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jj = (j + ld_d8) & 7;
                    s_kv.vt[d_base + jj][r] = f32_to_bf16(float(vb[jj]) * vs);
                }
            }
        }
        __syncthreads();

        // 6. O^T += V^T @ P^T: l16 = Q row, 2*i+hi = D col!
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const fa_bf16x16_t p_frag = fa_ld_bf16x16(&s_p[q_local][kt * 16]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const fa_bf16x16_t v_frag = fa_ld_bf16x16(&s_kv.vt[d * 16 + l16][kt * 16]);
                o_acc[d] = fa_wmma_16x16x16(v_frag, p_frag, o_acc[d]);
            }
        }
        __syncthreads();
    }

    // 7. Apply attention sink + final normalization and store O[q_tok, qh, 0..127]
    if (q_valid) {
        const float sink_logit = bf16_to_f32(sinks[(size_t)q_tok * num_q_heads + qh]);
        const float m_final = fmaxf(m_row, sink_logit);
        const float o_sc = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_final);
        const float l_final = l_row * o_sc + expf(sink_logit - m_final);
        const float inv_l = (l_final > 0.0f) ? (o_sc / l_final) : 0.0f;

        __nv_bfloat16* o_ptr = out + ((size_t)q_tok * num_q_heads + qh) * 128;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_ptr[d * 16 + 2 * i + hi] = f32_to_bf16(o_acc[d][i] * inv_l);
            }
        }
    }
}
#endif

// Tiled TILE_T=16 Fused MessageGate second stage (R <= 64, R % 4 == 0):
// Grid: ((H + 255)/256, (T + 15)/16), Block: 256.
// Loads forget_w and gain_w ONCE per 16 tokens -> eliminates 2x F32 hipBLAS GEMM + 37.6 MB DRAM/call!
__global__ void __launch_bounds__(256) message_gate_fused_batch_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const float* __restrict__ m,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int gate_rank)
{
    constexpr int TILE_T = 64;
    constexpr int TILE_N = 64;
    constexpr int T_PER_THR = 16;
    __shared__ float s_z[TILE_T][64];
    __shared__ float s_fw[TILE_N][20]; // +4 pad avoids 4-way LDS bank conflicts on float4 loads
    __shared__ float s_gw[TILE_N][20];

    const int tid = threadIdx.x;
    const int n0  = blockIdx.x * TILE_N;
    const int t0  = blockIdx.y * TILE_T;
    const int cnt = min(TILE_T, num_tokens - t0);

    const int total_z = cnt * gate_rank;
    for (int idx = tid; idx < total_z; idx += 256) {
        const int dt = idx / gate_rank;
        const int r  = idx - dt * gate_rank;
        s_z[dt][r] = z[(size_t)(t0 + dt) * gate_rank + r];
    }

    const int row_local = tid & 63; // 0..63 (coalesced across warp!)
    const int t_grp     = tid >> 6; // 0..3
    const int dt_base   = t_grp * T_PER_THR;
    const int row       = n0 + row_local;

    const int w_r   = tid >> 2; // 0..63
    const int w_k4  = tid & 3;  // 0..3 (4 float4s = 16 floats)
    const int w_glb = min(n0 + w_r, hidden_size - 1);

    float f_acc[T_PER_THR] = {};
    float g_acc[T_PER_THR] = {};

    for (int k0 = 0; k0 < gate_rank; k0 += 16) {
        const int k_off = k0 + w_k4 * 4;
        if (k_off < gate_rank) {
            *reinterpret_cast<float4*>(&s_fw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(forget_w + (size_t)w_glb * gate_rank + k_off);
            *reinterpret_cast<float4*>(&s_gw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(gain_w + (size_t)w_glb * gate_rank + k_off);
        }
        __syncthreads();

        if (row < hidden_size && dt_base < cnt) {
            const int k_iters = min(4, (gate_rank - k0) >> 2);
            for (int i4 = 0; i4 < k_iters; ++i4) {
                const float4 fv = reinterpret_cast<const float4*>(s_fw[row_local])[i4];
                const float4 gv = reinterpret_cast<const float4*>(s_gw[row_local])[i4];
                const int zk4 = (k0 >> 2) + i4;
#pragma unroll
                for (int dt = 0; dt < T_PER_THR; ++dt) {
                    const float4 zv = reinterpret_cast<const float4*>(s_z[dt_base + dt])[zk4];
                    f_acc[dt] += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
                    g_acc[dt] += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden_size) {
#pragma unroll
        for (int dt = 0; dt < T_PER_THR; ++dt) {
            const int t_loc = dt_base + dt;
            if (t_loc < cnt) {
                const size_t idx = (size_t)(t0 + t_loc) * hidden_size + row;
                out[idx] = (1.0f - tanhf(f_acc[dt])) * h[idx] + tanhf(g_acc[dt]) * m[idx];
            }
        }
    }
}

// Relative position logits: out[row, e] = sum_{r=0..d_rel-1} rel_st[row, r] * rel_proj[r, e]
// Grid: ((rel_extent + 255) / 256, num_rows), Block: 256
__global__ void rel_logits_bf16_kernel(
    const __nv_bfloat16* __restrict__ rel_st,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ out,
    int rel_extent,
    int d_rel)
{
    __shared__ float s_st[32];
    const int row = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < d_rel) {
        s_st[threadIdx.x] = bf16_to_f32(rel_st[(size_t)row * d_rel + threadIdx.x]);
    }
    __syncthreads();
    if (e >= rel_extent) return;

    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) {
        acc += s_st[r] * bf16_to_f32(rel_proj[(size_t)r * rel_extent + e]);
    }
    out[(size_t)row * rel_extent + e] = f32_to_bf16(acc);
}

// Helper: load/store 4 BF16s as float4
__device__ __forceinline__ float4 ld_bf16x4_as_f32(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
    return make_float4(bf16_to_f32(b[0]), bf16_to_f32(b[1]), bf16_to_f32(b[2]), bf16_to_f32(b[3]));
}

__device__ __forceinline__ void st_f32x4_as_bf16(__nv_bfloat16* p, float4 v) {
    __nv_bfloat16 b[4] = {f32_to_bf16(v.x), f32_to_bf16(v.y), f32_to_bf16(v.z), f32_to_bf16(v.w)};
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(b);
}

// GQA-shared Split-KV decode/verify attention (D = 128, 1 <= M <= 8, gqa <= 16):
// Each block handles 1 KV head x 1 KV-split x TILE_M query tokens across ALL gqa Q-heads
// simultaneously, loading each K/V token from DRAM into LDS ONCE for all gqa * TILE_M queries!
// Grid: (num_kv_heads, num_splits, (num_tokens + TILE_M - 1) / TILE_M), Block: gqa * 32
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    int num_splits,
    const float* __restrict__ kv_logit_bias,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_slot_ids = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    int slot_kv_cap = 0)
{
    constexpr int BK = 16;
    __shared__ uint2 s_K[BK][32];
    __shared__ uint2 s_V[BK][32];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..gqa-1
    const int lane = tid & 31;   // 0..31 -> dims [lane*4 .. lane*4 + 3]
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u2 = num_kv_heads * 32;
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x) * INV_SQRT128;
        q1[tm] = bf16_to_f32(qp[0].y) * INV_SQRT128;
        q2[tm] = bf16_to_f32(qp[1].x) * INV_SQRT128;
        q3[tm] = bf16_to_f32(qp[1].y) * INV_SQRT128;
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);
    const int batch_slot = is_batch ? d_batch_slot_ids[t0] : 0;
    const int base_pos = is_batch ? d_batch_pos[t0] : (d_pos ? *d_pos : start_pos);
    const int bspec    = (!is_batch && d_branch_b_spec) ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    const int max_pos_q = is_batch ? base_pos : (base_pos + t0 + cnt - 1);
    const int eff_t0 = is_batch ? 0 : ((branch_b > 0 && (t0 + cnt - 1) >= branch_b)
        ? min(t0, fork_d + 1) : t0);
    const int min_k = (sliding_window > 0 && (base_pos + eff_t0) >= sliding_window)
        ? (base_pos + eff_t0 - sliding_window + 1)
        : 0;
    const int total_k = max_pos_q - min_k + 1;
    const int sp_begin = min_k + (sp * total_k) / num_splits;
    const int sp_end   = min_k + ((sp + 1) * total_k) / num_splits;

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache);

    for (int kb = sp_begin; kb < sp_end; kb += BK) {
        const int bk_cnt = min(BK, sp_end - kb);
        for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
            const int j = idx >> 5;
            const int col = idx & 31;
            const int pos_k = kb + j;
            const int slot = (sliding_window > 0)
                ? (batch_slot * cache_slots + (pos_k % cache_slots))
                : (batch_slot * slot_kv_cap + pos_k);
            const size_t kv_off = (size_t)slot * kv_stride_u2 + (size_t)kvh * 32 + col;
            s_K[j][col] = k_base[kv_off];
            s_V[j][col] = v_base[kv_off];
        }
        __syncthreads();

        for (int j = 0; j < bk_cnt; ++j) {
            const int pos_k = kb + j;
            const uint2 kv = s_K[j][lane];
            const uint2 vv = s_V[j][lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            const float k0 = bf16_to_f32(kp[0].x);
            const float k1 = bf16_to_f32(kp[0].y);
            const float k2 = bf16_to_f32(kp[1].x);
            const float k3 = bf16_to_f32(kp[1].y);
            const float v0 = bf16_to_f32(vp[0].x);
            const float v1 = bf16_to_f32(vp[0].y);
            const float v2 = bf16_to_f32(vp[1].x);
            const float v3 = bf16_to_f32(vp[1].y);

#pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < cnt) {
                    const int t_q   = t0 + tm;
                    const int pos_q = is_batch ? base_pos : (base_pos + t_q);
                    int dist = pos_q - pos_k;
                    if (branch_b > 0 && t_q >= branch_b) {
                        if (pos_k > base_pos + fork_d && pos_k < base_pos + branch_b) {
                            dist = -1;
                        } else if (pos_k <= base_pos + fork_d) {
                            dist = (base_pos + fork_d + 1 + (t_q - branch_b)) - pos_k;
                        }
                    }
                    if (dist >= 0 && (sliding_window <= 0 || dist < sliding_window)) {
                        float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                        float score = warp_sum(dot);
                        if (dist < rel_extent) {
                            const __nv_bfloat16* rel_row =
                                rel_logits + ((size_t)t_q * num_q_heads + qh) * rel_extent;
                            score += bf16_to_f32(rel_row[dist]);
                        }
                        if (kv_logit_bias) {
                            score += kv_logit_bias[is_batch ? (batch_slot * slot_kv_cap + pos_k) : pos_k];
                        }
                        const float m_new = fmaxf(m[tm], score);
                        const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                        const float p = __expf(score - m_new);
                        l[tm]  = l[tm]  * alpha + p;
                        a0[tm] = a0[tm] * alpha + p * v0;
                        a1[tm] = a1[tm] * alpha + p * v1;
                        a2[tm] = a2[tm] * alpha + p * v2;
                        a3[tm] = a3[tm] * alpha + p * v3;
                        m[tm]  = m_new;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const int t = t0 + tm;
                const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
                const float m_final = fmaxf(m[tm], sink_logit);
                const float sc_a = (l[tm] > 0.0f) ? expf(m[tm] - m_final) : 0.0f;
                const float l_final = expf(sink_logit - m_final) + l[tm] * sc_a;
                const float inv_l = (l_final > 0.0f) ? (sc_a / l_final) : 0.0f;
                __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
                st_f32x4_as_bf16(o_row, make_float4(a0[tm] * inv_l, a1[tm] * inv_l,
                                                    a2[tm] * inv_l, a3[tm] * inv_l));
            }
        }
    } else {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
                float* dst = split_scratch + slot_idx * 130;
                if (lane == 0) {
                    dst[0] = m[tm];
                    dst[1] = l[tm];
                }
                dst[2 + lane * 4 + 0] = a0[tm];
                dst[2 + lane * 4 + 1] = a1[tm];
                dst[2 + lane * 4 + 2] = a2[tm];
                dst[2 + lane * 4 + 3] = a3[tm];
            }
        }
    }
}

// Merge Split-KV partials + sink -> out[M, H_q, 128] BF16
// When APPLY_INV_FWHT=true (KVarN hoisted inverse FWHT), applies a single warp FWHT after combining splits.
// Grid: (num_q_heads, num_tokens), Block: 32 (1 warp, 4 dims/lane)
template <bool APPLY_INV_FWHT = false>
__global__ void inkling2_attention_d128_gqa_reduce_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_q_heads,
    int num_splits)
{
    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
    float m_final = sink_logit;
    const size_t base_slot = ((size_t)t * num_q_heads + qh) * num_splits;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ms = split_scratch[(base_slot + sp) * 130 + 0];
        if (ms > m_final) m_final = ms;
    }

    float l_final = expf(sink_logit - m_final);
    float o_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* src = split_scratch + (base_slot + sp) * 130;
        const float ls = src[1];
        if (ls > 0.0f) {
            const float sc = expf(src[0] - m_final);
            l_final += ls * sc;
            o_vec[0] += src[2 + lane * 4 + 0] * sc;
            o_vec[1] += src[2 + lane * 4 + 1] * sc;
            o_vec[2] += src[2 + lane * 4 + 2] * sc;
            o_vec[3] += src[2 + lane * 4 + 3] * sc;
        }
    }
    const float inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
    o_vec[0] *= inv_l;
    o_vec[1] *= inv_l;
    o_vec[2] *= inv_l;
    o_vec[3] *= inv_l;
    if constexpr (APPLY_INV_FWHT) {
        if (l_final > 0.0f) {
            kvarn::fwht_warp<128>(o_vec, lane);
        }
    }
    __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
    st_f32x4_as_bf16(o_row, make_float4(o_vec[0], o_vec[1], o_vec[2], o_vec[3]));
}

// Per-group-32 INT8 KV fallback attention (8 Wave32 warps per (token, q_head), D=128)
__global__ void inkling2_attention_d128_int8kv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int NW = 8;
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_a[NW][128];

    const int t = blockIdx.y;
    const int qh = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 3; // 0..3
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int kv_stride_u32 = num_kv_heads * 32;

    const uint2 qv = reinterpret_cast<const uint2*>(q + ((size_t)t * num_q_heads + qh) * 128)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = bf16_to_f32(qp[0].x);
    const float q1 = bf16_to_f32(qp[0].y);
    const float q2 = bf16_to_f32(qp[1].x);
    const float q3 = bf16_to_f32(qp[1].y);

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);
    const __nv_bfloat16* rel_row = rel_logits + ((size_t)t * num_q_heads + qh) * rel_extent;

    const int pos_q = (d_pos ? *d_pos : start_pos) + t;
    const int k_start = (sliding_window > 0 && pos_q >= sliding_window)
        ? (pos_q - sliding_window + 1)
        : 0;
    const int k_end = pos_q;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float m = -FLT_MAX;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int pos_k = k_start + warp; pos_k <= k_end; pos_k += NW) {
        const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
        const size_t head_off = (size_t)slot * num_kv_heads + kvh;
        const size_t kv_off = (size_t)slot * kv_stride_u32 + (size_t)kvh * 32 + lane;
        const uint32_t kv = k_base[kv_off];
        const uint32_t vv = v_base[kv_off];
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
        const float ks = bf16_to_f32(k_scale[head_off * 4 + grp]);
        const float vs = bf16_to_f32(v_scale[head_off * 4 + grp]);

        float dot = (q0 * float(kb[0]) + q1 * float(kb[1]) +
                     q2 * float(kb[2]) + q3 * float(kb[3])) * ks;
        float score = warp_sum(dot) * INV_SQRT128;

        const int dist = pos_q - pos_k;
        if (dist >= 0 && dist < rel_extent) {
            score += bf16_to_f32(rel_row[dist]);
        }
        if (kv_logit_bias) {
            score += kv_logit_bias[pos_k];
        }

        const float m_new = fmaxf(m, score);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        const float pv = p * vs;
        l  = l  * alpha + p;
        a0 = a0 * alpha + pv * float(vb[0]);
        a1 = a1 * alpha + pv * float(vb[1]);
        a2 = a2 * alpha + pv * float(vb[2]);
        a3 = a3 * alpha + pv * float(vb[3]);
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
        const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
        float m_final = sink_logit;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_m[w] > m_final) m_final = s_m[w];
        }
        float l_final = expf(sink_logit - m_final);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_final);
                l_final += s_l[w] * sc;
                o0 += s_a[w][lane * 4 + 0] * sc;
                o1 += s_a[w][lane * 4 + 1] * sc;
                o2 += s_a[w][lane * 4 + 2] * sc;
                o3 += s_a[w][lane * 4 + 3] * sc;
            }
        }
        const float inv_l = 1.0f / l_final;
        __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
        st_f32x4_as_bf16(o_row, make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l));
    }
}

// GQA-shared Split-KV decode/verify attention reading per-group-32 INT8 KV cache:
// 1.88x less DRAM bandwidth per KV token than BF16!
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_int8kv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    int num_splits,
    const float* __restrict__ kv_logit_bias,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_slot_ids = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    int slot_kv_cap = 0)
{
    constexpr int BK = 16;
    __shared__ uint32_t s_K[BK][32];
    __shared__ uint32_t s_V[BK][32];
    __shared__ float s_KS[BK][4];
    __shared__ float s_VS[BK][4];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 3; // 0..3
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u32 = num_kv_heads * 32;
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x) * INV_SQRT128;
        q1[tm] = bf16_to_f32(qp[0].y) * INV_SQRT128;
        q2[tm] = bf16_to_f32(qp[1].x) * INV_SQRT128;
        q3[tm] = bf16_to_f32(qp[1].y) * INV_SQRT128;
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);
    const int batch_slot = is_batch ? d_batch_slot_ids[t0] : 0;
    const int base_pos = is_batch ? d_batch_pos[t0] : (d_pos ? *d_pos : start_pos);
    const int bspec    = (!is_batch && d_branch_b_spec) ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    const int max_pos_q = is_batch ? base_pos : (base_pos + t0 + cnt - 1);
    const int eff_t0 = is_batch ? 0 : ((branch_b > 0 && (t0 + cnt - 1) >= branch_b)
        ? min(t0, fork_d + 1) : t0);
    const int min_k = (sliding_window > 0 && (base_pos + eff_t0) >= sliding_window)
        ? (base_pos + eff_t0 - sliding_window + 1)
        : 0;
    const int total_k = max_pos_q - min_k + 1;
    const int sp_begin = min_k + (sp * total_k) / num_splits;
    const int sp_end   = min_k + ((sp + 1) * total_k) / num_splits;

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);

    for (int kb = sp_begin; kb < sp_end; kb += BK) {
        const int bk_cnt = min(BK, sp_end - kb);
        for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
            const int j = idx >> 5;
            const int col = idx & 31;
            const int pos_k = kb + j;
            const int slot = (sliding_window > 0)
                ? (batch_slot * cache_slots + (pos_k % cache_slots))
                : (batch_slot * slot_kv_cap + pos_k);
            const size_t kv_off = (size_t)slot * kv_stride_u32 + (size_t)kvh * 32 + col;
            s_K[j][col] = k_base[kv_off];
            s_V[j][col] = v_base[kv_off];
            if (col < 4) {
                const size_t sc_off = ((size_t)slot * num_kv_heads + kvh) * 4 + col;
                s_KS[j][col] = bf16_to_f32(k_scale[sc_off]);
                s_VS[j][col] = bf16_to_f32(v_scale[sc_off]);
            }
        }
        __syncthreads();

        for (int j = 0; j < bk_cnt; ++j) {
            const int pos_k = kb + j;
            const uint32_t kv = s_K[j][lane];
            const uint32_t vv = s_V[j][lane];
            const int8_t* kb_p = reinterpret_cast<const int8_t*>(&kv);
            const int8_t* vb_p = reinterpret_cast<const int8_t*>(&vv);
            const float ks = s_KS[j][grp];
            const float vs = s_VS[j][grp];
            const float k0 = float(kb_p[0]) * ks;
            const float k1 = float(kb_p[1]) * ks;
            const float k2 = float(kb_p[2]) * ks;
            const float k3 = float(kb_p[3]) * ks;
            const float v0 = float(vb_p[0]) * vs;
            const float v1 = float(vb_p[1]) * vs;
            const float v2 = float(vb_p[2]) * vs;
            const float v3 = float(vb_p[3]) * vs;

#pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < cnt) {
                    const int t_q   = t0 + tm;
                    const int pos_q = is_batch ? base_pos : (base_pos + t_q);
                    int dist = pos_q - pos_k;
                    if (branch_b > 0 && t_q >= branch_b) {
                        if (pos_k > base_pos + fork_d && pos_k < base_pos + branch_b) {
                            dist = -1;
                        } else if (pos_k <= base_pos + fork_d) {
                            dist = (base_pos + fork_d + 1 + (t_q - branch_b)) - pos_k;
                        }
                    }
                    if (dist >= 0 && (sliding_window <= 0 || dist < sliding_window)) {
                        float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                        float score = warp_sum(dot);
                        if (dist < rel_extent) {
                            const __nv_bfloat16* rel_row =
                                rel_logits + ((size_t)t_q * num_q_heads + qh) * rel_extent;
                            score += bf16_to_f32(rel_row[dist]);
                        }
                        if (kv_logit_bias) {
                            score += kv_logit_bias[is_batch ? (batch_slot * slot_kv_cap + pos_k) : pos_k];
                        }
                        const float m_new = fmaxf(m[tm], score);
                        const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                        const float p = __expf(score - m_new);
                        l[tm]  = l[tm]  * alpha + p;
                        a0[tm] = a0[tm] * alpha + p * v0;
                        a1[tm] = a1[tm] * alpha + p * v1;
                        a2[tm] = a2[tm] * alpha + p * v2;
                        a3[tm] = a3[tm] * alpha + p * v3;
                        m[tm]  = m_new;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const int t = t0 + tm;
                const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
                const float m_final = fmaxf(m[tm], sink_logit);
                const float sc_a = (l[tm] > 0.0f) ? expf(m[tm] - m_final) : 0.0f;
                const float l_final = expf(sink_logit - m_final) + l[tm] * sc_a;
                const float inv_l = (l_final > 0.0f) ? (sc_a / l_final) : 0.0f;
                __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
                st_f32x4_as_bf16(o_row, make_float4(a0[tm] * inv_l, a1[tm] * inv_l,
                                                    a2[tm] * inv_l, a3[tm] * inv_l));
            }
        }
    } else {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
                float* dst = split_scratch + slot_idx * 130;
                if (lane == 0) {
                    dst[0] = m[tm];
                    dst[1] = l[tm];
                }
                dst[2 + lane * 4 + 0] = a0[tm];
                dst[2 + lane * 4 + 1] = a1[tm];
                dst[2 + lane * 4 + 2] = a2[tm];
                dst[2 + lane * 4 + 3] = a3[tm];
            }
        }
    }
}

// ============================================================================
// Quest Min-Max Sparse Block Attention for INT8 Global KV Layers (B=64, D=128)
// ============================================================================
static constexpr int INK2_SPARSE_BLK       = 64;
static constexpr int INK2_SPARSE_SINK_BLKS = 2;    // first 128 tokens always exact
static constexpr int INK2_SPARSE_REC_BLKS  = 16;   // last 1,024 tokens always exact
static constexpr int INK2_SPARSE_TOPK_BLKS = 96;   // top 96 middle blocks = 6,144 tokens
static constexpr int INK2_SPARSE_MAX_SEL   = INK2_SPARSE_SINK_BLKS + INK2_SPARSE_TOPK_BLKS + INK2_SPARSE_REC_BLKS; // 114
static constexpr int INK2_SPARSE_STRIDE    = 128;  // ints per kv_head in sparse_blk_scratch

// Recompute exact elementwise min/max over each touched 64-token block directly from INT8 K cache.
// Grid: (num_kv_heads, num_touched_blocks), Block: 128 threads (1 thread per head_dim).
__global__ void __launch_bounds__(128) inkling2_update_k_minmax_int8_kernel(
    const int8_t* __restrict__ k_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots)
{
    const int kvh = blockIdx.x;
    const int d   = threadIdx.x; // 0..127
    const int grp = d >> 5;      // 0..3
    const int base_pos = d_pos ? *d_pos : start_pos;
    const int end_pos  = min(cache_slots, base_pos + num_tokens);
    const int blk0     = base_pos / INK2_SPARSE_BLK;
    const int blk      = blk0 + blockIdx.y;
    const int t_beg    = blk * INK2_SPARSE_BLK;
    if (t_beg >= end_pos) return;
    const int t_end    = min(end_pos, t_beg + INK2_SPARSE_BLK);

    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    for (int t = t_beg; t < t_end; ++t) {
        const size_t k_off  = ((size_t)t * num_kv_heads + kvh) * 128 + d;
        const size_t sc_off = ((size_t)t * num_kv_heads + kvh) * 4 + grp;
        const float v = float(k_cache_i8[k_off]) * bf16_to_f32(k_scale[sc_off]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const size_t out_off = ((size_t)blk * num_kv_heads + kvh) * 128 + d;
    k_blk_min[out_off] = f32_to_bf16(mn);
    k_blk_max[out_off] = f32_to_bf16(mx);
}

// Select up to INK2_SPARSE_MAX_SEL (114) blocks per KV head via Quest Min-Max upper bound,
// enhanced with SpinorMind Coherence-Gated Wavefront Expansion & Thermodynamic Entropy-Adaptive K_dyn.
// Grid: (num_kv_heads), Block: 256 threads (8 warps).
__global__ void __launch_bounds__(256) inkling2_sparse_select_blocks_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T, H_q, 128]
    const __nv_bfloat16* __restrict__ k_blk_min,  // [max_blks, H_kv, 128]
    const __nv_bfloat16* __restrict__ k_blk_max,  // [max_blks, H_kv, 128]
    const float* __restrict__ kv_logit_bias,      // nullable [max_seq]
    int32_t* __restrict__ out_blocks,             // [H_kv, 128]: [0]=cnt, [1..cnt]=blk_ids
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int enable_wavefront = 1,
    float wavefront_tau = 0.65f,
    int enable_adaptive_k = 1,
    int min_k = 24)
{
    __shared__ float s_q[8][128];
    __shared__ float s_scores[2048];
    __shared__ float s_scores_orig[2048];
    __shared__ uint8_t s_coh[2048];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    __shared__ int s_eff_topk;

    const int kvh  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa  = min(8, num_q_heads / num_kv_heads);

    const int base_pos  = d_pos ? *d_pos : start_pos;
    const int max_pos_q = base_pos + num_tokens - 1;
    const int total_blks = (max_pos_q / INK2_SPARSE_BLK) + 1;
    int32_t* dst = out_blocks + (size_t)kvh * INK2_SPARSE_STRIDE;

    if (total_blks <= INK2_SPARSE_MAX_SEL) {
        if (tid == 0) dst[0] = total_blks;
        for (int b = tid; b < total_blks; b += 256) dst[1 + b] = b;
        return;
    }

    // Load Q of anchor token (t=0) for all GQA heads in this KV group
    for (int idx = tid; idx < gqa * 128; idx += 256) {
        const int g = idx >> 7;
        const int d = idx & 127;
        const int qh = kvh * gqa + g;
        s_q[g][d] = bf16_to_f32(q[(size_t)qh * 128 + d]);
    }
    __syncthreads();

    const int rec_beg  = total_blks - INK2_SPARSE_REC_BLKS;
    const int mid_cnt  = min(2048, rec_beg - INK2_SPARSE_SINK_BLKS);
    const uint2* kmin_u2 = reinterpret_cast<const uint2*>(k_blk_min);
    const uint2* kmax_u2 = reinterpret_cast<const uint2*>(k_blk_max);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int mi = warp; mi < mid_cnt; mi += 8) {
        const int blk = INK2_SPARSE_SINK_BLKS + mi;
        const size_t off = ((size_t)blk * num_kv_heads + kvh) * 32 + lane;
        const uint2 mnv = kmin_u2[off];
        const uint2 mxv = kmax_u2[off];
        const __nv_bfloat162* mnp = reinterpret_cast<const __nv_bfloat162*>(&mnv);
        const __nv_bfloat162* mxp = reinterpret_cast<const __nv_bfloat162*>(&mxv);
        const float mn0 = bf16_to_f32(mnp[0].x), mn1 = bf16_to_f32(mnp[0].y);
        const float mn2 = bf16_to_f32(mnp[1].x), mn3 = bf16_to_f32(mnp[1].y);
        const float mx0 = bf16_to_f32(mxp[0].x), mx1 = bf16_to_f32(mxp[0].y);
        const float mx2 = bf16_to_f32(mxp[1].x), mx3 = bf16_to_f32(mxp[1].y);

        float best_g = -FLT_MAX;
        const int d0 = lane * 4;
        for (int g = 0; g < gqa; ++g) {
            const float q0 = s_q[g][d0 + 0], q1 = s_q[g][d0 + 1];
            const float q2 = s_q[g][d0 + 2], q3 = s_q[g][d0 + 3];
            float dot = fmaxf(q0 * mn0, q0 * mx0) + fmaxf(q1 * mn1, q1 * mx1) +
                        fmaxf(q2 * mn2, q2 * mx2) + fmaxf(q3 * mn3, q3 * mx3);
            float sc = warp_sum(dot) * INV_SQRT128;
            if (sc > best_g) best_g = sc;
        }
        uint8_t coh = 0u;
        if (enable_wavefront && mi > 0) {
            const size_t poff = ((size_t)(blk - 1) * num_kv_heads + kvh) * 32 + lane;
            const uint2 pmnv = kmin_u2[poff];
            const uint2 pmxv = kmax_u2[poff];
            const __nv_bfloat162* pmnp = reinterpret_cast<const __nv_bfloat162*>(&pmnv);
            const __nv_bfloat162* pmxp = reinterpret_cast<const __nv_bfloat162*>(&pmxv);
            const float c0 = 0.5f * (mn0 + mx0), c1 = 0.5f * (mn1 + mx1);
            const float c2 = 0.5f * (mn2 + mx2), c3 = 0.5f * (mn3 + mx3);
            const float p0 = 0.5f * (bf16_to_f32(pmnp[0].x) + bf16_to_f32(pmxp[0].x));
            const float p1 = 0.5f * (bf16_to_f32(pmnp[0].y) + bf16_to_f32(pmxp[0].y));
            const float p2 = 0.5f * (bf16_to_f32(pmnp[1].x) + bf16_to_f32(pmxp[1].x));
            const float p3 = 0.5f * (bf16_to_f32(pmnp[1].y) + bf16_to_f32(pmxp[1].y));
            const float dab = warp_sum(c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3);
            const float na  = warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            const float nb  = warp_sum(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
            if (lane == 0) {
                const float cos_v = dab * rsqrtf(na * nb + 1e-12f);
                coh = (cos_v >= wavefront_tau) ? 1u : 0u;
            }
        }
        if (lane == 0) {
            if (kv_logit_bias) best_g += kv_logit_bias[blk * INK2_SPARSE_BLK];
            s_scores_orig[mi] = best_g;
            s_scores[mi] = best_g;
            s_coh[mi] = coh;
        }
    }
    __syncthreads();

    // Find global min/max across middle blocks for wavefront range-normalization & Boltzmann entropy
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (int mi = tid; mi < mid_cnt; mi += 256) {
        const float v = s_scores_orig[mi];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) { s_red0[warp] = lmin; s_red1[warp] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float gmin = s_red0[0], gmax = s_red1[0];
        for (int w = 1; w < 8; ++w) {
            gmin = fminf(gmin, s_red0[w]);
            gmax = fmaxf(gmax, s_red1[w]);
        }
        s_red0[0] = gmin;
        s_red1[0] = gmax;
        s_eff_topk = min(INK2_SPARSE_TOPK_BLKS, mid_cnt);
    }
    __syncthreads();

    const float gmin = s_red0[0];
    const float gmax = s_red1[0];

    // 1. Coherence-Gated Wavefront Expansion (2-hop symmetric decay along coherent NoPE spans)
    if (enable_wavefront && gmin < gmax) {
        constexpr float kAlpha1 = 0.92f;
        constexpr float kAlpha2 = 0.85f;
        for (int mi = tid; mi < mid_cnt; mi += 256) {
            float v = s_scores_orig[mi];
            if (mi >= 1 && s_coh[mi] != 0u) {
                v = fmaxf(v, gmin + kAlpha1 * (s_scores_orig[mi - 1] - gmin));
                if (mi >= 2 && s_coh[mi - 1] != 0u) {
                    v = fmaxf(v, gmin + kAlpha2 * (s_scores_orig[mi - 2] - gmin));
                }
            }
            if (mi + 1 < mid_cnt && s_coh[mi + 1] != 0u) {
                v = fmaxf(v, gmin + kAlpha1 * (s_scores_orig[mi + 1] - gmin));
                if (mi + 2 < mid_cnt && s_coh[mi + 2] != 0u) {
                    v = fmaxf(v, gmin + kAlpha2 * (s_scores_orig[mi + 2] - gmin));
                }
            }
            s_scores[mi] = v;
        }
        __syncthreads();
    }

    // 2. Thermodynamic Entropy-Adaptive K_dyn: H = ln(Z) - W_z / Z
    if (enable_adaptive_k && gmin < gmax) {
        float lz = 0.0f, lwz = 0.0f;
        for (int mi = tid; mi < mid_cnt; mi += 256) {
            const float z = s_scores[mi] - gmax;
            const float w = expf(z);
            lz  += w;
            lwz += w * z;
        }
        lz  = warp_sum(lz);
        lwz = warp_sum(lwz);
        if (lane == 0) { s_red0[warp] = lz; s_red1[warp] = lwz; }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            for (int w = 0; w < 8; ++w) { Z += s_red0[w]; WZ += s_red1[w]; }
            const int max_k = min(INK2_SPARSE_TOPK_BLKS, mid_cnt);
            int k_dyn = max_k;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(max_k, max(1, min_k));
                k_dyn = int(ceilf(2.2f * eff_support));
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > max_k) k_dyn = max_k;
            }
            s_eff_topk = k_dyn;
        }
        __syncthreads();
    }

    const int eff_topk = s_eff_topk;

    // Thread 0 extracts exact top-eff_topk middle blocks via min-heap in shared memory (0 scratch!)
    __shared__ float   heap_v[INK2_SPARSE_TOPK_BLKS];
    __shared__ int32_t heap_i[INK2_SPARSE_TOPK_BLKS];
    if (tid == 0) {
        for (int k = 0; k < eff_topk; ++k) {
            heap_v[k] = -FLT_MAX;
            heap_i[k] = INK2_SPARSE_SINK_BLKS + k;
        }
        for (int mi = 0; mi < mid_cnt; ++mi) {
            const float v = s_scores[mi];
            if (v <= heap_v[0]) continue;
            heap_v[0] = v;
            heap_i[0] = INK2_SPARSE_SINK_BLKS + mi;
            int p = 0;
            while (true) {
                int l = 2 * p + 1;
                if (l >= eff_topk) break;
                int r = l + 1;
                int sm = (r < eff_topk && heap_v[r] < heap_v[l]) ? r : l;
                if (heap_v[p] <= heap_v[sm]) break;
                float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                p = sm;
            }
        }
        int out_n = 0;
        for (int b = 0; b < INK2_SPARSE_SINK_BLKS; ++b) dst[1 + out_n++] = b;
        for (int k = 0; k < eff_topk; ++k) dst[1 + out_n++] = heap_i[k];
        for (int b = rec_beg; b < total_blks; ++b) dst[1 + out_n++] = b;
        dst[0] = out_n;
    }
}

static inline Ink2SparseSelectOptions ink2_sparse_env_options(int def_min_k) {
    Ink2SparseSelectOptions o{};
    if (const char* e = std::getenv("NEFON_INK2_SPARSE_WAVEFRONT"); e && e[0]) {
        o.enable_wavefront = (std::atoi(e) != 0);
    }
    if (const char* e = std::getenv("NEFON_INK2_SPARSE_WAVEFRONT_TAU"); e && e[0]) {
        o.wavefront_tau = std::fmax(-1.0f, std::fmin(1.0f, std::strtof(e, nullptr)));
    }
    if (const char* e = std::getenv("NEFON_INK2_SPARSE_ADAPTIVE_K"); e && e[0]) {
        o.enable_adaptive_k = (std::atoi(e) != 0);
    }
    if (const char* e = std::getenv("NEFON_INK2_SPARSE_MIN_K"); e && e[0]) {
        o.min_k = std::max(1, std::atoi(e));
    } else {
        o.min_k = def_min_k;
    }
    return o;
}

// GQA-shared Split-KV Sparse Decode/Verify Attention over selected 64-token INT8 KV blocks
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_int8kv_sparse_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ sparse_blocks,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int num_splits,
    const float* __restrict__ kv_logit_bias,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_slot_ids = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    int slot_kv_cap = 0)
{
    constexpr int BK = 16;
    __shared__ uint32_t s_K[BK][32];
    __shared__ uint32_t s_V[BK][32];
    __shared__ float s_KS[BK][4];
    __shared__ float s_VS[BK][4];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 3;
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u32 = num_kv_heads * 32;
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x) * INV_SQRT128;
        q1[tm] = bf16_to_f32(qp[0].y) * INV_SQRT128;
        q2[tm] = bf16_to_f32(qp[1].x) * INV_SQRT128;
        q3[tm] = bf16_to_f32(qp[1].y) * INV_SQRT128;
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const int base_pos  = d_pos ? *d_pos : start_pos;
    const int bspec     = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b  = bspec & 0xFF;
    const int fork_d    = (bspec >> 8) & 0xFF;
    const int max_pos_q = base_pos + t0 + cnt - 1;
    const int32_t* blk_list = sparse_blocks + (size_t)kvh * INK2_SPARSE_STRIDE;
    const int num_sel   = blk_list[0];
    const int bi_beg    = (sp * num_sel) / num_splits;
    const int bi_end    = ((sp + 1) * num_sel) / num_splits;

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);

    for (int bi = bi_beg; bi < bi_end; ++bi) {
        const int blk = blk_list[1 + bi];
        const int b_start = blk * INK2_SPARSE_BLK;
        const int b_end   = min(max_pos_q + 1, b_start + INK2_SPARSE_BLK);
        for (int kb = b_start; kb < b_end; kb += BK) {
            const int bk_cnt = min(BK, b_end - kb);
            for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
                const int j = idx >> 5;
                const int col = idx & 31;
                const int pos_k = kb + j;
                const size_t kv_off = (size_t)pos_k * kv_stride_u32 + (size_t)kvh * 32 + col;
                s_K[j][col] = k_base[kv_off];
                s_V[j][col] = v_base[kv_off];
                if (col < 4) {
                    const size_t sc_off = ((size_t)pos_k * num_kv_heads + kvh) * 4 + col;
                    s_KS[j][col] = bf16_to_f32(k_scale[sc_off]);
                    s_VS[j][col] = bf16_to_f32(v_scale[sc_off]);
                }
            }
            __syncthreads();

            for (int j = 0; j < bk_cnt; ++j) {
                const int pos_k = kb + j;
                const uint32_t kv = s_K[j][lane];
                const uint32_t vv = s_V[j][lane];
                const int8_t* kb_p = reinterpret_cast<const int8_t*>(&kv);
                const int8_t* vb_p = reinterpret_cast<const int8_t*>(&vv);
                const float ks = s_KS[j][grp];
                const float vs = s_VS[j][grp];
                const float k0 = float(kb_p[0]) * ks, k1 = float(kb_p[1]) * ks;
                const float k2 = float(kb_p[2]) * ks, k3 = float(kb_p[3]) * ks;
                const float v0 = float(vb_p[0]) * vs, v1 = float(vb_p[1]) * vs;
                const float v2 = float(vb_p[2]) * vs, v3 = float(vb_p[3]) * vs;

#pragma unroll
                for (int tm = 0; tm < TILE_M; ++tm) {
                    if (tm < cnt) {
                        const int t_q   = t0 + tm;
                        const int pos_q = base_pos + t_q;
                        int dist = pos_q - pos_k;
                        if (branch_b > 0 && t_q >= branch_b) {
                            if (pos_k > base_pos + fork_d && pos_k < base_pos + branch_b) {
                                dist = -1;
                            } else if (pos_k <= base_pos + fork_d) {
                                dist = (base_pos + fork_d + 1 + (t_q - branch_b)) - pos_k;
                            }
                        }
                        if (dist >= 0) {
                            float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                            float score = warp_sum(dot);
                            if (dist < rel_extent) {
                                const __nv_bfloat16* rel_row =
                                    rel_logits + ((size_t)t_q * num_q_heads + qh) * rel_extent;
                                score += bf16_to_f32(rel_row[dist]);
                            }
                            if (kv_logit_bias) score += kv_logit_bias[pos_k];
                            const float m_new = fmaxf(m[tm], score);
                            const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                            const float p = __expf(score - m_new);
                            l[tm]  = l[tm]  * alpha + p;
                            a0[tm] = a0[tm] * alpha + p * v0;
                            a1[tm] = a1[tm] * alpha + p * v1;
                            a2[tm] = a2[tm] * alpha + p * v2;
                            a3[tm] = a3[tm] * alpha + p * v3;
                            m[tm]  = m_new;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < cnt) {
            const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
            float* dst = split_scratch + slot_idx * 130;
            if (lane == 0) {
                dst[0] = m[tm];
                dst[1] = l[tm];
            }
            dst[2 + lane * 4 + 0] = a0[tm];
            dst[2 + lane * 4 + 1] = a1[tm];
            dst[2 + lane * 4 + 2] = a2[tm];
            dst[2 + lane * 4 + 3] = a3[tm];
        }
    }
}

// Training-free PHOTON C=4 RMS-preserving pooling (4 consecutive tokens -> 1 coarse token)
template <int BLOCK_THREADS, typename T>
__global__ void photon_rms_pool4_kernel(
    const T* __restrict__ in,
    T* __restrict__ out,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int m = blockIdx.x;
    const T* r0 = in + (size_t)(4 * m + 0) * hidden_size;
    const T* r1 = in + (size_t)(4 * m + 1) * hidden_size;
    const T* r2 = in + (size_t)(4 * m + 2) * hidden_size;
    const T* r3 = in + (size_t)(4 * m + 3) * hidden_size;
    T* dst = out + (size_t)m * hidden_size;

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f, sqm = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v0, v1, v2, v3;
        if constexpr (sizeof(T) == 4) {
            v0 = r0[i]; v1 = r1[i]; v2 = r2[i]; v3 = r3[i];
        } else {
            v0 = bf16_to_f32(r0[i]); v1 = bf16_to_f32(r1[i]);
            v2 = bf16_to_f32(r2[i]); v3 = bf16_to_f32(r3[i]);
        }
        const float vm = 0.25f * (v0 + v1 + v2 + v3);
        sq0 += v0 * v0; sq1 += v1 * v1; sq2 += v2 * v2; sq3 += v3 * v3;
        sqm += vm * vm;
    }
    const float inv_h = 1.0f / float(hidden_size);
    const float rms0 = sqrtf(block_sum<BLOCK_THREADS>(sq0, smem) * inv_h + eps);
    const float rms1 = sqrtf(block_sum<BLOCK_THREADS>(sq1, smem) * inv_h + eps);
    const float rms2 = sqrtf(block_sum<BLOCK_THREADS>(sq2, smem) * inv_h + eps);
    const float rms3 = sqrtf(block_sum<BLOCK_THREADS>(sq3, smem) * inv_h + eps);
    const float rmsm = sqrtf(block_sum<BLOCK_THREADS>(sqm, smem) * inv_h + eps);
    const float gain = (0.25f * (rms0 + rms1 + rms2 + rms3)) / rmsm;

    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v0, v1, v2, v3;
        if constexpr (sizeof(T) == 4) {
            v0 = r0[i]; v1 = r1[i]; v2 = r2[i]; v3 = r3[i];
            dst[i] = 0.25f * (v0 + v1 + v2 + v3) * gain;
        } else {
            v0 = bf16_to_f32(r0[i]); v1 = bf16_to_f32(r1[i]);
            v2 = bf16_to_f32(r2[i]); v3 = bf16_to_f32(r3[i]);
            dst[i] = f32_to_bf16(0.25f * (v0 + v1 + v2 + v3) * gain);
        }
    }
}

__global__ void fill_f32_kernel(float* __restrict__ dst, float val, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// BF16 block_states BlockAttnRes (halves DRAM reads on block_states; partial remains FP32)
template <int BLOCK_THREADS, typename OutT>
__global__ void block_attn_res_bf16_states_kernel(
    const __nv_bfloat16* __restrict__ block_states, // [num_blocks, T, H] BF16
    const float* __restrict__ partial,              // [T, H] FP32
    const float* __restrict__ queries,              // [num_queries, H] FP32
    OutT* __restrict__ out,                         // [num_queries, T, H]
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps)
{
    constexpr int MAX_S = 8;
    constexpr int MAX_Q = 4;
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float weights_qs[MAX_Q][MAX_S];

    const int t = blockIdx.x;
    const int num_states = num_blocks + 1;
    const float scale = rsqrtf(float(hidden_size));
    const bool vec4 = ((hidden_size & 3) == 0);
    const int h4 = hidden_size >> 2;

    for (int s = 0; s < num_states; ++s) {
        const bool is_blk = (s < num_blocks);
        const __nv_bfloat16* b_src = is_blk ? (block_states + ((size_t)s * num_tokens + t) * hidden_size) : nullptr;
        const float* p_src = is_blk ? nullptr : (partial + (size_t)t * hidden_size);
        float sq = 0.0f;
        float dots[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dots[q] = 0.0f;

        if (vec4) {
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 v = is_blk ? ld_bf16x4_as_f32(b_src + i * 4)
                                        : reinterpret_cast<const float4*>(p_src)[i];
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * hidden_size)[i];
                        dots[q] += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float v = is_blk ? bf16_to_f32(b_src[i]) : p_src[i];
                sq += v * v;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        dots[q] += queries[(size_t)q * hidden_size + i] * v;
                    }
                }
            }
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        if (threadIdx.x == 0) inv_rms_s[s] = ir;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                const float total = block_sum<BLOCK_THREADS>(dots[q], smem);
                if (threadIdx.x == 0) weights_qs[q][s] = total * ir * scale;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < num_queries; ++q) {
            float m = -FLT_MAX;
            for (int s = 0; s < num_states; ++s) {
                if (weights_qs[q][s] > m) m = weights_qs[q][s];
            }
            float denom = 0.0f;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] = expf(weights_qs[q][s] - m);
                denom += weights_qs[q][s];
            }
            const float inv_denom = 1.0f / denom;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] *= inv_denom;
            }
        }
    }
    __syncthreads();

    if (vec4) {
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            for (int s = 0; s < num_states; ++s) {
                const bool is_blk = (s < num_blocks);
                const float4 v = is_blk
                    ? ld_bf16x4_as_f32(block_states + ((size_t)s * num_tokens + t) * hidden_size + i * 4)
                    : reinterpret_cast<const float4*>(partial + (size_t)t * hidden_size)[i];
                const float ir = inv_rms_s[s];
                const float vx = v.x * ir, vy = v.y * ir, vz = v.z * ir, vw = v.w * ir;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float w = weights_qs[q][s];
                        acc[q].x += w * vx;
                        acc[q].y += w * vy;
                        acc[q].z += w * vz;
                        acc[q].w += w * vw;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    OutT* dst = out + ((size_t)q * num_tokens + t) * hidden_size + i * 4;
                    if constexpr (sizeof(OutT) == 4) {
                        *reinterpret_cast<float4*>(dst) = acc[q];
                    } else {
                        st_f32x4_as_bf16(dst, acc[q]);
                    }
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.0f;

            for (int s = 0; s < num_states; ++s) {
                const float raw = (s < num_blocks)
                    ? bf16_to_f32(block_states[((size_t)s * num_tokens + t) * hidden_size + i])
                    : partial[(size_t)t * hidden_size + i];
                const float val = raw * inv_rms_s[s];
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) acc[q] += weights_qs[q][s] * val;
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    OutT* dst = out + ((size_t)q * num_tokens + t) * hidden_size + i;
                    if constexpr (sizeof(OutT) == 4) {
                        *dst = acc[q];
                    } else {
                        *dst = f32_to_bf16(acc[q]);
                    }
                }
            }
        }
    }
}

template <int BLOCK_THREADS>
__global__ void message_gate_prep_m_bf16_kernel(
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ out_concat,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int t = blockIdx.x;
    const __nv_bfloat16* m_row = m + (size_t)t * hidden_size;
    __nv_bfloat16* out_row = out_concat + (size_t)t * (2 * hidden_size);

    if (h == nullptr) {
        // Reuse already-normalized h in out_row[0..H-1]; only normalize m into out_row[H..2H-1].
        float sq_m = 0.0f;
        if ((hidden_size & 3) == 0) {
            const int h4 = hidden_size >> 2;
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
                sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
            }
            const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
                st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                                 make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float vm = bf16_to_f32(m_row[i]);
                sq_m += vm * vm;
            }
            const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                out_row[hidden_size + i] = f32_to_bf16(bf16_to_f32(m_row[i]) * inv_m);
            }
        }
        return;
    }

    const float* h_row = h + (size_t)t * hidden_size;
    float sq_h = 0.0f, sq_m = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* h4p = reinterpret_cast<const float4*>(h_row);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
            st_f32x4_as_bf16(out_row + i * 4,
                             make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
            st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                             make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            const float vh = h_row[i];
            const float vm = bf16_to_f32(m_row[i]);
            sq_h += vh * vh;
            sq_m += vm * vm;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            out_row[i]               = f32_to_bf16(h_row[i] * inv_h);
            out_row[hidden_size + i] = f32_to_bf16(bf16_to_f32(m_row[i]) * inv_m);
        }
    }
}

__global__ void message_gate_fused_m1_m_bf16_kernel(
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    float* __restrict__ out,
    int hidden_size,
    int gate_rank)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const float4* z4 = reinterpret_cast<const float4*>(z);
    const __nv_bfloat16* fw = forget_w + (size_t)row * gate_rank;
    const __nv_bfloat16* gw = gain_w   + (size_t)row * gate_rank;
    const int r4 = gate_rank >> 2;

    float f_acc = 0.0f, g_acc = 0.0f;
    for (int i = lane; i < r4; i += 32) {
        const float4 zv = z4[i];
        const float4 fv = ld_bf16x4_as_f32(fw + i * 4);
        const float4 gv = ld_bf16x4_as_f32(gw + i * 4);
        f_acc += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
        g_acc += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
    }
    f_acc = warp_sum(f_acc);
    g_acc = warp_sum(g_acc);
    if (lane == 0) {
        out[row] = (1.0f - tanhf(f_acc)) * h[row] + tanhf(g_acc) * bf16_to_f32(m[row]);
    }
}

__global__ void message_gate_fused_batch_bf16_sq_kernel(
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ sq_out,
    int num_tokens,
    int hidden_size,
    int gate_rank)
{
    constexpr int TILE_T = 64;
    constexpr int TILE_N = 64;
    constexpr int T_PER_THR = 16;
    __shared__ float s_z[TILE_T][64];
    __shared__ float s_fw[TILE_N][20]; // +4 pad avoids 4-way LDS bank conflicts on float4 loads
    __shared__ float s_gw[TILE_N][20];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int n0   = blockIdx.x * TILE_N;
    const int t0   = blockIdx.y * TILE_T;
    const int cnt  = min(TILE_T, num_tokens - t0);

    const int total_z = cnt * gate_rank;
    for (int idx = tid; idx < total_z; idx += 256) {
        const int dt = idx / gate_rank;
        const int r  = idx - dt * gate_rank;
        s_z[dt][r] = z[(size_t)(t0 + dt) * gate_rank + r];
    }

    const int row_local = tid & 63;
    const int t_grp     = tid >> 6;
    const int dt_base   = t_grp * T_PER_THR;
    const int row       = n0 + row_local;

    const int w_r   = tid >> 2;
    const int w_k4  = tid & 3;
    const int w_glb = min(n0 + w_r, hidden_size - 1);

    float f_acc[T_PER_THR] = {};
    float g_acc[T_PER_THR] = {};

    for (int k0 = 0; k0 < gate_rank; k0 += 16) {
        const int k_off = k0 + w_k4 * 4;
        if (k_off < gate_rank) {
            *reinterpret_cast<float4*>(&s_fw[w_r][w_k4 * 4]) =
                ld_bf16x4_as_f32(forget_w + (size_t)w_glb * gate_rank + k_off);
            *reinterpret_cast<float4*>(&s_gw[w_r][w_k4 * 4]) =
                ld_bf16x4_as_f32(gain_w + (size_t)w_glb * gate_rank + k_off);
        }
        __syncthreads();

        if (row < hidden_size && dt_base < cnt) {
            const int k_iters = min(4, (gate_rank - k0) >> 2);
            for (int i4 = 0; i4 < k_iters; ++i4) {
                const float4 fv = reinterpret_cast<const float4*>(s_fw[row_local])[i4];
                const float4 gv = reinterpret_cast<const float4*>(s_gw[row_local])[i4];
                const int zk4 = (k0 >> 2) + i4;
#pragma unroll
                for (int dt = 0; dt < T_PER_THR; ++dt) {
                    const float4 zv = reinterpret_cast<const float4*>(s_z[dt_base + dt])[zk4];
                    f_acc[dt] += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
                    g_acc[dt] += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
                }
            }
        }
        __syncthreads();
    }

    const bool valid_row = (row < hidden_size);
    const bool do_sq = (sq_out != nullptr);
#pragma unroll
    for (int dt = 0; dt < T_PER_THR; ++dt) {
        const int t_loc = dt_base + dt;
        if (t_loc < cnt) {
            float v = 0.0f;
            if (valid_row) {
                const size_t idx = (size_t)(t0 + t_loc) * hidden_size + row;
                v = (1.0f - fast_tanhf(f_acc[dt])) * h[idx] + fast_tanhf(g_acc[dt]) * bf16_to_f32(m[idx]);
                out_bf16[idx] = f32_to_bf16(v);
            }
            if (do_sq) {
                const float wsq = warp_sum(v * v);
                if (lane == 0) {
                    atomicAdd(&sq_out[t0 + t_loc], wsq);
                }
            }
        }
    }
}

__global__ void rmsnorm_scale_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ sq,
    const __nv_bfloat16* __restrict__ norm_w,
    int hidden_size,
    float eps)
{
    const int t = blockIdx.y;
    const float inv_rms = rsqrtf(sq[t] / float(hidden_size) + eps);
    __nv_bfloat16* row = x + (size_t)t * hidden_size;
    if ((hidden_size & 3) == 0) {
        const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int h4 = hidden_size >> 2;
        if (i4 >= h4) return;
        const float4 v = ld_bf16x4_as_f32(row + i4 * 4);
        const float4 w = ld_bf16x4_as_f32(norm_w + i4 * 4);
        st_f32x4_as_bf16(row + i4 * 4,
                         make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w));
    } else {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= hidden_size) return;
        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv_rms * bf16_to_f32(norm_w[i]));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    rmsnorm_kernel<__nv_bfloat16, 256><<<num_tokens, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
}

void launch_rmsnorm_f32_to_bf16(
    const float* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    rmsnorm_kernel<float, 256><<<num_tokens, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
}

void launch_unweighted_rmsnorm_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int num_rows,
    int row_dim,
    float eps,
    cudaStream_t stream)
{
    if (num_rows <= 0) return;
    if (row_dim <= 128) {
        unweighted_rmsnorm_bf16_kernel<128><<<num_rows, 128, 0, stream>>>(x, out, row_dim, eps);
    } else {
        unweighted_rmsnorm_bf16_kernel<256><<<num_rows, 256, 0, stream>>>(x, out, row_dim, eps);
    }
}

void launch_l2_clip_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* scale,
    __nv_bfloat16* out,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold,
    bool log_scaling,
    int start_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream,
    const int32_t* d_pos,
    const int32_t* d_branch_b_spec,
    const int32_t* d_batch_pos)
{
    const int rows = num_tokens * num_heads;
    if (rows <= 0) return;
    if (head_dim <= 32) {
        l2_clip_bf16_kernel<32><<<rows, 32, 0, stream>>>(
            x, scale, out, num_heads, head_dim, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor, d_branch_b_spec, d_batch_pos);
    } else {
        l2_clip_bf16_kernel<128><<<rows, 128, 0, stream>>>(
            x, scale, out, num_heads, head_dim, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor, d_branch_b_spec, d_batch_pos);
    }
}

void launch_sconv_static_bf16(
    const __nv_bfloat16* x,
    const float* weight,
    float* state,
    __nv_bfloat16* out,
    int num_tokens,
    int channels,
    cudaStream_t stream,
    float* hist_out,
    const int32_t* d_branch_b_spec)
{
    if (num_tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (num_tokens >= 16 && hist_out == nullptr && d_branch_b_spec == nullptr && x != out) {
        sconv_static_parallel_bf16_kernel<<<dim3(blocks, num_tokens), 256, 0, stream>>>(
            x, weight, state, out, num_tokens, channels);
        sconv_update_state_kernel<<<blocks, 256, 0, stream>>>(x, state, num_tokens, channels);
        return;
    }
    sconv_static_bf16_kernel<<<blocks, 256, 0, stream>>>(
        x, weight, state, out, hist_out, num_tokens, channels, d_branch_b_spec);
}

void launch_sconv_dynamic_bf16(
    const __nv_bfloat16* x,
    const float* static_w,
    const __nv_bfloat16* dyn_w,
    float* state,
    __nv_bfloat16* out,
    int num_tokens,
    int num_heads,
    int head_dim,
    cudaStream_t stream,
    float* hist_out,
    const int32_t* d_branch_b_spec)
{
    const int channels = num_heads * head_dim;
    if (num_tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (num_tokens >= 16 && hist_out == nullptr && d_branch_b_spec == nullptr && x != out) {
        sconv_dynamic_parallel_bf16_kernel<<<dim3(blocks, num_tokens), 256, 0, stream>>>(
            x, static_w, dyn_w, state, out, num_tokens, num_heads, head_dim);
        sconv_update_state_kernel<<<blocks, 256, 0, stream>>>(x, state, num_tokens, channels);
        return;
    }
    sconv_dynamic_bf16_kernel<<<blocks, 256, 0, stream>>>(
        x, static_w, dyn_w, state, out, hist_out, num_tokens, num_heads, head_dim, d_branch_b_spec);
}

void launch_sconv_commit_state(
    const float* pre_state,
    const float* hist,
    float* state_out,
    int channels,
    int num_accepted,
    cudaStream_t stream)
{
    if (channels <= 0 || num_accepted < 0) return;
    const int blocks = (channels + 255) / 256;
    sconv_commit_state_kernel<<<blocks, 256, 0, stream>>>(pre_state, hist, state_out, channels, num_accepted);
}

void launch_sconv_commit_state_batched(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    int num_accepted,
    cudaStream_t stream)
{
    if (d_entries == nullptr || num_entries <= 0 || max_channels <= 0 || num_accepted < 0) return;
    dim3 grid((max_channels + 255) / 256, num_entries);
    sconv_commit_state_batched_kernel<<<grid, 256, 0, stream>>>(d_entries, num_entries, num_accepted);
}

void launch_sconv_snapshot_state_batched(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    cudaStream_t stream)
{
    if (d_entries == nullptr || num_entries <= 0 || max_channels <= 0) return;
    dim3 grid((max_channels + 255) / 256, num_entries);
    sconv_snapshot_state_batched_kernel<<<grid, 256, 0, stream>>>(d_entries, num_entries);
}

void launch_inkling2_compact_verify_branch_b(
    const Ink2BranchBCompactEntry* d_entries,
    int num_layers,
    int num_kv_heads,
    int hidden_size,
    int base_pos,
    int branch_b_idx,
    int fork_depth,
    cudaStream_t stream)
{
    if (d_entries == nullptr || num_layers <= 0 || branch_b_idx <= fork_depth + 1) return;
    inkling2_compact_verify_branch_b_kernel<<<num_layers, 256, 0, stream>>>(
        d_entries, num_layers, num_kv_heads, hidden_size, base_pos, branch_b_idx, fork_depth);
}

void launch_block_attn_res_f32(
    const float* block_states,
    const float* partial,
    const float* queries,
    float* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_f32_kernel<256><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_message_gate_prep(
    const float* h,
    const float* m,
    __nv_bfloat16* out_concat,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    message_gate_prep_kernel<256><<<num_tokens, 256, 0, stream>>>(h, m, out_concat, hidden_size, eps);
}

void launch_message_gate_apply(
    const float* h,
    const float* m,
    const float* forget_raw,
    const float* gain_raw,
    float* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream)
{
    const int n = num_tokens * hidden_size;
    if (n <= 0) return;
    message_gate_apply_kernel<<<(n + 255) / 256, 256, 0, stream>>>(h, m, forget_raw, gain_raw, out, n);
}

void launch_gemv_bf16_to_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if (N <= 128 && K >= 1024) {
        gemv_bf16_vec8_4w_kernel<__nv_bfloat16><<<N, 128, 0, stream>>>(x, W, y, N, K);
    } else {
        gemv_bf16_vec8_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
    }
}

void launch_gemv_bf16_to_f32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if (N <= 128 && K >= 1024) {
        gemv_bf16_vec8_4w_kernel<float><<<N, 128, 0, stream>>>(x, W, y, N, K);
    } else {
        gemv_bf16_vec8_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
    }
}

void launch_gemm_small_m_bf16_to_bf16(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 3 && M <= 16 && (K & 15) == 0) {
        if (N <= 256 && K >= 1024) {
            gemm_small_m_bf16_wmma_kernel<__nv_bfloat16, 8><<<(N + 15) / 16, 256, 0, stream>>>(A, B, C, M, N, K);
        } else {
            gemm_small_m_bf16_wmma_kernel<__nv_bfloat16, 4><<<(N + 15) / 16, 128, 0, stream>>>(A, B, C, M, N, K);
        }
        return;
    }
#endif
    gemm_small_m_bf16_vec8_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemm_small_m_bf16_to_f32(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 3 && M <= 16 && (K & 15) == 0) {
        if (N <= 256 && K >= 1024) {
            gemm_small_m_bf16_wmma_kernel<float, 8><<<(N + 15) / 16, 256, 0, stream>>>(A, B, C, M, N, K);
        } else {
            gemm_small_m_bf16_wmma_kernel<float, 4><<<(N + 15) / 16, 128, 0, stream>>>(A, B, C, M, N, K);
        }
        return;
    }
#endif
    gemm_small_m_bf16_vec8_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemv_int8_to_bf16(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_int8_m1_vec16_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, N, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 15) == 0) {
            gemm_small_m_int8_wmma_bf16_kernel<__nv_bfloat16><<<(N + 15) / 16, 128, 0, stream>>>(
                A, W_i8, row_scale, C, M, N, K);
            return;
        }
#endif
        gemm_small_m_int8_vec16_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, M, N, K);
    }
}

void launch_gemv_int8_to_f32(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_int8_m1_vec16_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, N, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 15) == 0) {
            gemm_small_m_int8_wmma_bf16_kernel<float><<<(N + 15) / 16, 128, 0, stream>>>(
                A, W_i8, row_scale, C, M, N, K);
            return;
        }
#endif
        gemm_small_m_int8_vec16_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, M, N, K);
    }
}

void launch_gemv_q4_to_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
#if defined(__HIP_PLATFORM_AMD__)
        if (K <= 4096 && (K & 31) == 0) {
            gemv_q4_m1_fdot2_8lane_kernel<__nv_bfloat16><<<(N + 15) / 16, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
            return;
        }
#endif
        gemv_q4_m1_vec32_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 31) == 0) {
            gemm_small_m_q4_wmma_bf16_kernel<__nv_bfloat16, false><<<(N + 15) / 16, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
            return;
        }
#endif
        gemm_small_m_q4_vec32_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
    }
}

void launch_gemv_q4_to_f32(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
#if defined(__HIP_PLATFORM_AMD__)
        if (K <= 4096 && (K & 31) == 0) {
            gemv_q4_m1_fdot2_8lane_kernel<float><<<(N + 15) / 16, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
            return;
        }
#endif
        gemv_q4_m1_vec32_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 31) == 0) {
            gemm_small_m_q4_wmma_bf16_kernel<float, false><<<(N + 15) / 16, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
            return;
        }
#endif
        gemm_small_m_q4_vec32_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
    }
}

void launch_message_gate_fused_batch(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const float* m,
    float* out,
    int num_tokens,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hidden_size <= 0 || gate_rank <= 0 || gate_rank > 64) return;
    dim3 grid((hidden_size + 63) / 64, (num_tokens + 63) / 64);
    message_gate_fused_batch_kernel<<<grid, 256, 0, stream>>>(
        z, forget_w, gain_w, h, m, out, num_tokens, hidden_size, gate_rank);
}

void launch_gemv_f32_to_f32(
    const float* x,
    const float* W,
    float* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    gemv_f32_vec4_kernel<<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
}

void launch_message_gate_fused_m1(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const float* m,
    float* out,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (hidden_size <= 0 || gate_rank <= 0) return;
    message_gate_fused_m1_kernel<<<(hidden_size + 255) / 256, 256, (size_t)gate_rank * sizeof(float), stream>>>(
        z, forget_w, gain_w, h, m, out, hidden_size, gate_rank);
}

void launch_gemm_q4_sigmoid_mul_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* attn_out_inout,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    if (M == 1) {
#if defined(__HIP_PLATFORM_AMD__)
        if (K <= 4096 && (K & 31) == 0) {
            gemv_q4_m1_fdot2_8lane_kernel<__nv_bfloat16, true><<<(N + 15) / 16, 128, 0, stream>>>(
                A, W_q4, blk_scale, attn_out_inout, N, K);
            return;
        }
#endif
        gemv_q4_m1_vec32_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            A, W_q4, blk_scale, attn_out_inout, N, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 31) == 0) {
            gemm_small_m_q4_wmma_bf16_kernel<__nv_bfloat16, true><<<(N + 15) / 16, 128, 0, stream>>>(
                A, W_q4, blk_scale, attn_out_inout, M, N, K);
            return;
        }
#endif
        gemm_small_m_q4_vec32_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            A, W_q4, blk_scale, attn_out_inout, M, N, K);
    }
}

void launch_gemm_dual_bf16_small_m(
    const __nv_bfloat16* A,
    const __nv_bfloat16* W1,
    const __nv_bfloat16* W2,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    int M, int N1, int N2, int K,
    cudaStream_t stream)
{
    if (M <= 0 || (N1 + N2) <= 0 || K <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 3 && M <= 16 && (K & 15) == 0) {
        const int b1 = (N1 + 15) / 16;
        const int b2 = (N2 + 15) / 16;
        gemm_dual_bf16_small_m_wmma_kernel<<<b1 + b2, 128, 0, stream>>>(
            A, W1, W2, C1, C2, M, N1, N2, K, b1);
        return;
    }
#endif
    const int blocks = (N1 + N2 + 3) / 4;
    gemm_dual_bf16_small_m_kernel<<<blocks, 128, 0, stream>>>(
        A, W1, W2, C1, C2, M, N1, N2, K);
}

void launch_gemm_bf16_wf32_to_f32_small_m(
    const __nv_bfloat16* A_bf16,
    const float* W_f32,
    float* C_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_bf16_wf32_to_f32_small_m_kernel<<<N, 128, 0, stream>>>(
        A_bf16, W_f32, C_f32, M, N, K);
}

void launch_gated_sigmoid_mul_bf16(
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    gated_sigmoid_mul_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(attn_out, gate, out, num_elements);
}

void launch_add_f32_bf16(
    const float* a,
    const __nv_bfloat16* b,
    float* out,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    add_f32_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(a, b, out, num_elements);
}

void launch_bf16_to_f32(
    const __nv_bfloat16* src,
    float* dst,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    bf16_to_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
}

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    f32_to_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
}

void launch_router_topk_f32(
    const float* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    const int threads = (num_experts <= 128 && top_k <= 16) ? 32 : 128;
    router_topk_kernel<float><<<num_tokens, threads, 0, stream>>>(
        logits, bias, out_indices, out_weights, num_experts, top_k, route_scale);
}

namespace {

__device__ __forceinline__ float ld_coherent_f32(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

__device__ __forceinline__ __nv_bfloat16 ld_coherent_bf16(const __nv_bfloat16* p) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint16_t raw = __hip_atomic_load(reinterpret_cast<uint16_t*>(const_cast<__nv_bfloat16*>(p)),
                                           __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    const uint16_t raw = *reinterpret_cast<const volatile uint16_t*>(p);
#endif
    return *reinterpret_cast<const __nv_bfloat16*>(&raw);
}

// Fused M=1 BF16 Router GEMV + Wave32 Top-K (128 blocks x 128 threads, last-block-wins Top-K).
__global__ void __launch_bounds__(128) router_gemv_topk_m1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ router_w_bf16,
    const float* __restrict__ bias,
    float* __restrict__ logits_scratch,
    int32_t* __restrict__ done_cnt,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights,
    int num_experts,
    int hidden_size,
    int top_k,
    float route_scale)
{
    __shared__ float s_red[4];
    __shared__ int   s_last;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= num_experts) return;

    const uint4* x8 = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* w8 = reinterpret_cast<const uint4*>(router_w_bf16 + static_cast<size_t>(row) * hidden_size);
    const int K8 = hidden_size >> 3;
    float acc = 0.0f;
    for (int blk = tid; blk < K8; blk += 128) {
        const uint4 xv = x8[blk];
        const uint4 wv = w8[blk];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf16_to_f32(xb[i]) * bf16_to_f32(wb[i]);
    }
    acc = warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        logits_scratch[row] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __threadfence();
        s_last = (atomicAdd(done_cnt, 1) == num_experts - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    if (tid == 0) *done_cnt = 0;
    if (tid >= 32) return;

    float sc[4], bi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + j * 32;
        if (e < num_experts) {
            const float logit = ld_coherent_f32(&logits_scratch[e]);
            const float s = 1.0f / (1.0f + __expf(-logit));
            sc[j] = s;
            bi[j] = s + (bias ? bias[e] : 0.0f);
        } else {
            sc[j] = 0.0f;
            bi[j] = -FLT_MAX;
        }
    }

    int32_t sel_e[16];
    float   sel_w[16];
    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int   be = 0;
        float bs = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + j * 32;
            if (bi[j] > bv || (bi[j] == bv && e < be)) {
                bv = bi[j]; be = e; bs = sc[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov; be = oe; bs = os;
            }
        }
        if (lane == 0) {
            sel_e[k] = be;
            sel_w[k] = bs;
            sum_w += bs;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lane + j * 32 == be) bi[j] = -FLT_MAX;
        }
    }
    if (lane == 0) {
        const float norm = route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_indices[k] = sel_e[k];
            out_weights[k] = sel_w[k] * norm;
        }
    }
}

// Fused M=1 wr_du + sink_proj + L2Clip(d_rel=16) + rel_proj -> rel_logits & sinks in ONE launch.
// Grid: num_q_heads * 4 + (num_q_heads + 3) / 4, Block: 128 (4 warps).
__global__ void __launch_bounds__(128) rel_sinks_l2clip_logits_m1_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ wr_du,
    const __nv_bfloat16* __restrict__ sink_proj,
    const __nv_bfloat16* __restrict__ rel_l2_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ rel_st_scratch,
    __nv_bfloat16* __restrict__ sinks_out,
    __nv_bfloat16* __restrict__ rel_log_out,
    int32_t* __restrict__ done_cnts,
    int hidden_size,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n1_blks = num_q_heads * 4;
    const int K8 = hidden_size >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(q_in);

    if (blockIdx.x >= n1_blks) {
        const int s_row = (blockIdx.x - n1_blks) * 4 + warp;
        if (s_row >= num_q_heads) return;
        const uint4* w8 = reinterpret_cast<const uint4*>(sink_proj + static_cast<size_t>(s_row) * hidden_size);
        float acc = 0.0f;
        for (int blk = lane; blk < K8; blk += 32) {
            const uint4 wv = w8[blk];
            const uint4 xv = x8[blk];
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc += bf16_to_f32(wb[i]) * bf16_to_f32(xb[i]);
        }
        const float v = warp_sum(acc);
        if (lane == 0) sinks_out[s_row] = f32_to_bf16(v);
        return;
    }

    const int qh  = blockIdx.x >> 2;
    const int sub = blockIdx.x & 3;
    const int r_loc = sub * 4 + warp;
    const int row   = qh * d_rel + r_loc;
    const uint4* w8 = reinterpret_cast<const uint4*>(wr_du + static_cast<size_t>(row) * hidden_size);
    float acc = 0.0f;
    for (int blk = lane; blk < K8; blk += 32) {
        const uint4 wv = w8[blk];
        const uint4 xv = x8[blk];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf16_to_f32(wb[i]) * bf16_to_f32(xb[i]);
    }
    const float v = warp_sum(acc);
    if (lane == 0) rel_st_scratch[row] = f32_to_bf16(v);
    __threadfence();
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        s_last = (atomicAdd(&done_cnts[qh], 1) == 3) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ float s_st[32];
    if (tid == 0) done_cnts[qh] = 0;
    if (tid < 32) {
        float sv = 0.0f;
        if (tid < d_rel) {
            sv = bf16_to_f32(ld_coherent_bf16(&rel_st_scratch[static_cast<size_t>(qh) * d_rel + tid]));
            if (rel_l2_scale) sv *= bf16_to_f32(rel_l2_scale[static_cast<size_t>(qh) * d_rel + tid]);
        }
        const float sum_sq = warp_sum(sv * sv);
        float clip = threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        float tau = 1.0f;
        if (log_scaling) {
            const int base_pos = d_pos ? *d_pos : start_pos;
            const float ratio = float(base_pos + 1) / log_n_floor;
            if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
        }
        if (tid < d_rel) {
            const float clipped = bf16_to_f32(f32_to_bf16(sv * clip));
            s_st[tid] = bf16_to_f32(f32_to_bf16(clipped * tau));
        }
    }
    __syncthreads();

    __nv_bfloat16* out_row = rel_log_out + static_cast<size_t>(qh) * rel_extent;
    for (int e = tid; e < rel_extent; e += 128) {
        float ra = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            ra += s_st[r] * bf16_to_f32(rel_proj[static_cast<size_t>(r) * rel_extent + e]);
        }
        out_row[e] = f32_to_bf16(ra);
    }
}

} // namespace

void launch_router_topk_bf16(
    const __nv_bfloat16* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    const int threads = (num_experts <= 128 && top_k <= 16) ? 32 : 128;
    router_topk_kernel<__nv_bfloat16><<<num_tokens, threads, 0, stream>>>(
        logits, bias, out_indices, out_weights, num_experts, top_k, route_scale);
}

void launch_router_gemv_topk_m1_bf16(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* router_w_bf16,
    const float* bias,
    float* logits_scratch,
    int32_t* done_cnt,
    int32_t* out_indices,
    float* out_weights,
    int num_experts,
    int hidden_size,
    int top_k,
    float route_scale,
    cudaStream_t stream)
{
    if (num_experts <= 0 || hidden_size <= 0) return;
    router_gemv_topk_m1_bf16_kernel<<<num_experts, 128, 0, stream>>>(
        x_bf16, router_w_bf16, bias, logits_scratch, done_cnt,
        out_indices, out_weights, num_experts, hidden_size, top_k, route_scale);
}

void launch_rel_sinks_l2clip_logits_m1_bf16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* wr_du,
    const __nv_bfloat16* sink_proj,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_st_scratch,
    __nv_bfloat16* sinks_out,
    __nv_bfloat16* rel_log_out,
    int32_t* done_cnts,
    int hidden_size,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream)
{
    if (num_q_heads <= 0 || rel_extent <= 0) return;
    const int grid_blocks = num_q_heads * 4 + (num_q_heads + 3) / 4;
    rel_sinks_l2clip_logits_m1_bf16_kernel<<<grid_blocks, 128, 0, stream>>>(
        q_in, wr_du, sink_proj, rel_l2_scale, rel_proj,
        rel_st_scratch, sinks_out, rel_log_out, done_cnts,
        hidden_size, num_q_heads, rel_extent, d_rel,
        threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor);
}

void launch_softcap_f32(
    float* x,
    int num_elements,
    float cap,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    softcap_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(x, num_elements, cap, 1.0f / cap);
}

void launch_softcapped_swiglu_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int num_tokens,
    int inter_size,
    float gate_cap,
    float up_cap,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || inter_size <= 0) return;
    dim3 grid((inter_size + 255) / 256, num_tokens);
    softcapped_swiglu_bf16_kernel<<<grid, 256, 0, stream>>>(
        gate_up, out, inter_size, gate_cap, 1.0f / gate_cap, up_cap, 1.0f / up_cap);
}

void launch_kv_cache_write_bf16(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    const int kv_stride = num_kv_heads * head_dim;
    if (is_ring && num_tokens > cache_slots) {
        const int skip = num_tokens - cache_slots;
        k_new += (size_t)skip * kv_stride;
        v_new += (size_t)skip * kv_stride;
        start_pos += skip;
        num_tokens = cache_slots;
    }
    const int total = num_tokens * kv_stride;
    if (total <= 0) return;
    kv_cache_write_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, num_tokens, start_pos, d_pos, kv_stride, cache_slots, is_ring);
}

void launch_kv_cache_write_bf16_batch(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream)
{
    const int kv_stride = num_kv_heads * head_dim;
    const int total = num_tokens * kv_stride;
    if (total <= 0 || !d_batch_slot_ids || !d_batch_pos) return;
    kv_cache_write_bf16_batch_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, num_tokens, d_batch_slot_ids, d_batch_pos, slot_kv_cap, kv_stride);
}

void launch_kv_cache_write_int8(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    if (num_tokens <= 0 || head_dim != 128) return;
    if (is_ring && num_tokens > cache_slots) {
        const int skip = num_tokens - cache_slots;
        k_new += (size_t)skip * num_kv_heads * 128;
        v_new += (size_t)skip * num_kv_heads * 128;
        start_pos += skip;
        num_tokens = cache_slots;
    }
    kv_cache_write_int8_kernel<<<num_tokens * num_kv_heads, 128, 0, stream>>>(
        k_new, v_new, k_cache_i8, v_cache_i8, k_scale, v_scale,
        start_pos, d_pos, num_kv_heads, cache_slots, is_ring);
}

void launch_inkling2_attention_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias,
    int max_splits,
    const int32_t* d_branch_b_spec,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap)
{
    if (num_tokens <= 0 || head_dim != 128) return;
    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (!is_batch && num_tokens >= 16 && d_pos == nullptr) {
        static const int env_fa_bq = []() {
            const char* e = std::getenv("NEFON_INK2_FA_BQ");
            return e ? std::atoi(e) : 0;
        }();
        const bool use_bq128 = (env_fa_bq == 64) ? false : (num_tokens >= 128);
        if (use_bq128) {
            dim3 grid(num_q_heads, (num_tokens + 127) / 128);
            inkling2_flash_attn_wmma_d128_kernel<false, 8><<<grid, 256, 0, stream>>>(
                q, k_cache, v_cache, nullptr, nullptr, rel_logits, sinks, out,
                num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
        } else {
            dim3 grid(num_q_heads, (num_tokens + 63) / 64);
            inkling2_flash_attn_wmma_d128_kernel<false, 4><<<grid, 128, 0, stream>>>(
                q, k_cache, v_cache, nullptr, nullptr, rel_logits, sinks, out,
                num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
        }
        return;
    }
#endif
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    if (num_tokens <= 16 && gqa >= 2 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        const int S = (max_splits > 0) ? max_splits : 8;
        const int block_threads = gqa * 32;
        if (is_batch || num_tokens == 1) {
            dim3 grid(num_kv_heads, S, num_tokens);
            inkling2_attention_d128_gqa_split_kernel<1><<<grid, block_threads, 0, stream>>>(
                q, k_cache, v_cache, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S,
                kv_logit_bias, d_branch_b_spec, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
        } else {
            dim3 grid(num_kv_heads, S, (num_tokens + 3) / 4);
            inkling2_attention_d128_gqa_split_kernel<4><<<grid, block_threads, 0, stream>>>(
                q, k_cache, v_cache, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias, d_branch_b_spec);
        }
        dim3 gr(num_q_heads, num_tokens);
        inkling2_attention_d128_gqa_reduce_kernel<<<gr, 32, 0, stream>>>(
            split_scratch, sinks, out, num_q_heads, S);
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    inkling2_attention_d128_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, rel_logits, sinks, out,
        start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
}

void launch_kv_update_k_minmax_int8(
    const int8_t* k_cache_i8,
    const __nv_bfloat16* k_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    if (num_tokens <= 0 || k_blk_min == nullptr || k_blk_max == nullptr) return;
    int num_blks;
    if (d_pos != nullptr) {
        num_blks = (num_tokens + INK2_SPARSE_BLK - 1) / INK2_SPARSE_BLK + 1;
    } else {
        const int blk0 = start_pos / INK2_SPARSE_BLK;
        const int blk1 = (start_pos + num_tokens - 1) / INK2_SPARSE_BLK;
        num_blks = blk1 - blk0 + 1;
    }
    dim3 grid(num_kv_heads, num_blks);
    inkling2_update_k_minmax_int8_kernel<<<grid, 128, 0, stream>>>(
        k_cache_i8, k_scale, k_blk_min, k_blk_max,
        num_tokens, start_pos, d_pos, num_kv_heads, cache_slots);
}

void launch_inkling2_sparse_select_blocks(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_blk_min,
    const __nv_bfloat16* k_blk_max,
    const float* kv_logit_bias,
    int32_t* out_blocks,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_q_heads,
    int num_kv_heads,
    cudaStream_t stream,
    const Ink2SparseSelectOptions* opts)
{
    if (num_kv_heads <= 0 || out_blocks == nullptr) return;
    static const Ink2SparseSelectOptions env_def = ink2_sparse_env_options(24);
    const Ink2SparseSelectOptions o = opts ? *opts : env_def;
    const int eff_min_k = (o.min_k > 0) ? o.min_k : 24;
    inkling2_sparse_select_blocks_kernel<<<num_kv_heads, 256, 0, stream>>>(
        q, k_blk_min, k_blk_max, kv_logit_bias, out_blocks,
        num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads,
        o.enable_wavefront ? 1 : 0, o.wavefront_tau,
        o.enable_adaptive_k ? 1 : 0, eff_min_k);
}

void launch_inkling2_attention_int8kv(
    const __nv_bfloat16* q,
    const int8_t* k_cache_i8,
    const int8_t* v_cache_i8,
    const __nv_bfloat16* k_scale,
    const __nv_bfloat16* v_scale,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias,
    const __nv_bfloat16* k_blk_min,
    const __nv_bfloat16* k_blk_max,
    int32_t* sparse_blk_scratch,
    int max_splits,
    const int32_t* d_branch_b_spec,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap)
{
    if (num_tokens <= 0 || head_dim != 128) return;
    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (!is_batch && num_tokens >= 16 && d_pos == nullptr) {
        static const int env_fa_bq = []() {
            const char* e = std::getenv("NEFON_INK2_FA_BQ");
            return e ? std::atoi(e) : 0;
        }();
        static const bool env_sp_prefill = []() {
            const char* e = std::getenv("NEFON_INK2_SPARSE_PREFILL");
            return !(e && e[0] == '0');
        }();
        const bool use_bq128 = (env_fa_bq == 64) ? false : (num_tokens >= 128);
        if (use_bq128) {
            dim3 grid(num_q_heads, (num_tokens + 127) / 128);
            if (env_sp_prefill && sliding_window <= 0 && k_blk_min != nullptr && k_blk_max != nullptr && start_pos >= 12288) {
                inkling2_flash_attn_wmma_d128_kernel<true, 8, true><<<grid, 256, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
                    num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window,
                    kv_logit_bias, k_blk_min, k_blk_max);
            } else {
                inkling2_flash_attn_wmma_d128_kernel<true, 8, false><<<grid, 256, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
                    num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
            }
        } else {
            dim3 grid(num_q_heads, (num_tokens + 63) / 64);
            inkling2_flash_attn_wmma_d128_kernel<true, 4><<<grid, 128, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
                num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
        }
        return;
    }
#endif
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    if (num_tokens <= 16 && gqa >= 2 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        const int S = (max_splits > 0) ? max_splits : 8;
        const int block_threads = gqa * 32;
        if (!is_batch && sliding_window <= 0 && k_blk_min != nullptr && k_blk_max != nullptr && sparse_blk_scratch != nullptr) {
            launch_inkling2_sparse_select_blocks(
                q, k_blk_min, k_blk_max, kv_logit_bias, sparse_blk_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, stream, nullptr);
            if (num_tokens == 1) {
                dim3 grid(num_kv_heads, S, 1);
                inkling2_attention_d128_gqa_split_int8kv_sparse_kernel<1><<<grid, block_threads, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                    sparse_blk_scratch, 1, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias, d_branch_b_spec);
            } else {
                dim3 grid(num_kv_heads, S, (num_tokens + 3) / 4);
                inkling2_attention_d128_gqa_split_int8kv_sparse_kernel<4><<<grid, block_threads, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                    sparse_blk_scratch, num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias, d_branch_b_spec);
            }
            dim3 rgrid(num_q_heads, num_tokens);
            inkling2_attention_d128_gqa_reduce_kernel<<<rgrid, 32, 0, stream>>>(
                split_scratch, sinks, out, num_q_heads, S);
            return;
        }
        if (is_batch || num_tokens == 1) {
            dim3 grid(num_kv_heads, S, num_tokens);
            inkling2_attention_d128_gqa_split_int8kv_kernel<1><<<grid, block_threads, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S,
                is_batch ? nullptr : kv_logit_bias, d_branch_b_spec, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
        } else {
            dim3 grid(num_kv_heads, S, (num_tokens + 3) / 4);
            inkling2_attention_d128_gqa_split_int8kv_kernel<4><<<grid, block_threads, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias, d_branch_b_spec);
        }
        dim3 gr(num_q_heads, num_tokens);
        inkling2_attention_d128_gqa_reduce_kernel<<<gr, 32, 0, stream>>>(
            split_scratch, sinks, out, num_q_heads, S);
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    inkling2_attention_d128_int8kv_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
        start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
}

void launch_photon_rms_pool4_f32(
    const float* in,
    float* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_coarse <= 0) return;
    photon_rms_pool4_kernel<256, float><<<num_coarse, 256, 0, stream>>>(in, out, hidden_size, eps);
}

void launch_photon_rms_pool4_bf16(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_coarse <= 0) return;
    photon_rms_pool4_kernel<256, __nv_bfloat16><<<num_coarse, 256, 0, stream>>>(in, out, hidden_size, eps);
}

void launch_fill_f32(
    float* dst,
    float val,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    fill_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(dst, val, num_elements);
}

void launch_rel_logits_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* out,
    int num_rows,
    int rel_extent,
    int d_rel,
    cudaStream_t stream)
{
    if (num_rows <= 0 || rel_extent <= 0) return;
    dim3 grid((rel_extent + 255) / 256, num_rows);
    rel_logits_bf16_kernel<<<grid, 256, 0, stream>>>(rel_st, rel_proj, out, rel_extent, d_rel);
}

void launch_block_attn_res_bf16_to_f32(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    float* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_bf16_states_kernel<256, float><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_block_attn_res_bf16_to_bf16(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    __nv_bfloat16* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_bf16_states_kernel<256, __nv_bfloat16><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_message_gate_prep_m_bf16(
    const float* h,
    const __nv_bfloat16* m,
    __nv_bfloat16* out_concat,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    message_gate_prep_m_bf16_kernel<256><<<num_tokens, 256, 0, stream>>>(
        h, m, out_concat, hidden_size, eps);
}

void launch_message_gate_fused_m1_m_bf16(
    const float* z,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const float* h,
    const __nv_bfloat16* m,
    float* out,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (hidden_size <= 0 || gate_rank <= 0) return;
    message_gate_fused_m1_m_bf16_kernel<<<(hidden_size + 3) / 4, 128, 0, stream>>>(
        z, forget_w, gain_w, h, m, out, hidden_size, gate_rank);
}

void launch_message_gate_fused_batch_bf16_norm(
    const float* z,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* norm_w,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int num_tokens,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hidden_size <= 0 || gate_rank <= 0 || gate_rank > 64) return;
    dim3 g_mg((hidden_size + 63) / 64, (num_tokens + 63) / 64);
    if (num_tokens >= 32) {
        // Avoid contended global FP32 atomicAdd across 72 warps/token during prefill;
        // a single vectorized in-place RMSNorm pass over out_bf16 is faster and atomic-free.
        message_gate_fused_batch_bf16_sq_kernel<<<g_mg, 256, 0, stream>>>(
            z, forget_w, gain_w, h, m, out_bf16, nullptr, num_tokens, hidden_size, gate_rank);
        launch_rmsnorm_bf16(out_bf16, norm_w, out_bf16, num_tokens, hidden_size, eps, stream);
        return;
    }
    (void)cudaMemsetAsync(sq_scratch, 0, (size_t)num_tokens * sizeof(float), stream);
    message_gate_fused_batch_bf16_sq_kernel<<<g_mg, 256, 0, stream>>>(
        z, forget_w, gain_w, h, m, out_bf16, sq_scratch, num_tokens, hidden_size, gate_rank);
    const int n_units = ((hidden_size & 3) == 0) ? (hidden_size >> 2) : hidden_size;
    dim3 g_rn((n_units + 255) / 256, num_tokens);
    rmsnorm_scale_bf16_inplace_kernel<<<g_rn, 256, 0, stream>>>(
        out_bf16, sq_scratch, norm_w, hidden_size, eps);
}

// ============================================================================
// KVarN (K4V2 / K4V4, G=128) Global KV Cache Write, Flush & Causal Attention
// ============================================================================
namespace {

// Rotate (FWHT) and store BF16 K/V tokens into rotated sink [128] or tail ring [256].
// Grid: (num_tokens, num_kv_heads), Block: 32 (1 warp, 4 dims/lane).
__global__ void kvarn_rotate_copy_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int dst_start_pos,
    int dst_ring_mask,
    int num_kv_heads)
{
    const int t    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int lane = threadIdx.x;
    const int kv_stride = num_kv_heads * 128;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * 128 + lane * 4;
    const int slot = (dst_start_pos + t) & dst_ring_mask;
    const size_t d_off = static_cast<size_t>(slot) * kv_stride + hk * 128 + lane * 4;

    float kr[4] = {
        bf16_to_f32(k_src[s_off + 0]), bf16_to_f32(k_src[s_off + 1]),
        bf16_to_f32(k_src[s_off + 2]), bf16_to_f32(k_src[s_off + 3])
    };
    kvarn::fwht_warp<128>(kr, lane);
    st_f32x4_as_bf16(k_dst + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));

    float vr[4] = {
        bf16_to_f32(v_src[s_off + 0]), bf16_to_f32(v_src[s_off + 1]),
        bf16_to_f32(v_src[s_off + 2]), bf16_to_f32(v_src[s_off + 3])
    };
    kvarn::fwht_warp<128>(vr, lane);
    st_f32x4_as_bf16(v_dst + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
}

// Graph-capturable rotated write into sink [128] or 256-slot tail ring (pos & 255).
// Because the tail ring holds 2 tiles (even half [0..127], odd half [128..255]),
// writing up to 8 verify tokens across a 128-token boundary NEVER overwrites the
// completing tile's half and is 100% safe under speculative-verify rollback.
// Grid: (num_tokens, num_kv_heads), Block: 32.
__global__ void kvarn_write_dpos_rot_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_sink,
    __nv_bfloat16* __restrict__ v_sink,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ v_tail,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots)
{
    const int t    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos  = (*d_pos) + t;
    if (pos < 0 || pos >= cache_slots) return;

    const int kv_stride = num_kv_heads * 128;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * 128 + lane * 4;
    float kr[4] = {
        bf16_to_f32(k_new[s_off + 0]), bf16_to_f32(k_new[s_off + 1]),
        bf16_to_f32(k_new[s_off + 2]), bf16_to_f32(k_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(kr, lane);

    float vr[4] = {
        bf16_to_f32(v_new[s_off + 0]), bf16_to_f32(v_new[s_off + 1]),
        bf16_to_f32(v_new[s_off + 2]), bf16_to_f32(v_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(vr, lane);

    if (pos < 128) {
        const size_t d_off = static_cast<size_t>(pos) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_sink + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_sink + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    } else {
        const size_t d_off = static_cast<size_t>(pos & 255) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_tail + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_tail + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    }
}

// Batched multi-slot rotated K/V write (1 token per slot m in [0..B-1]).
// Grid: (B, num_kv_heads), Block: 32.
__global__ void kvarn_write_batch_rot_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_sink,
    __nv_bfloat16* __restrict__ v_sink,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ v_tail,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_pos,
    int num_kv_heads,
    int slot_kv_cap)
{
    const int m    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int lane = threadIdx.x;
    const int slot = d_batch_slot_ids[m];
    const int pos  = d_batch_pos[m];
    if (pos < 0 || pos >= slot_kv_cap) return;

    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * 128;
    const size_t s_off = static_cast<size_t>(m) * kv_stride + hk * 128 + lane * 4;
    float kr[4] = {
        bf16_to_f32(k_new[s_off + 0]), bf16_to_f32(k_new[s_off + 1]),
        bf16_to_f32(k_new[s_off + 2]), bf16_to_f32(k_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(kr, lane);

    float vr[4] = {
        bf16_to_f32(v_new[s_off + 0]), bf16_to_f32(v_new[s_off + 1]),
        bf16_to_f32(v_new[s_off + 2]), bf16_to_f32(v_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(vr, lane);

    if (pos < 128) {
        const size_t base = static_cast<size_t>(slot) * 128 * kv_stride;
        const size_t d_off = base + static_cast<size_t>(pos) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_sink + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_sink + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    } else {
        const size_t base = static_cast<size_t>(slot) * 256 * kv_stride;
        const size_t d_off = base + static_cast<size_t>(pos & 255) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_tail + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_tail + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    }
}

// Graph-capturable conditional tail flush for batched multi-slot KVarN decode.
// Grid: (B, num_kv_heads), Block: 256. Each batch item m uses its own slice of `rot_scratch`.
template <int V_BITS>
__global__ __launch_bounds__(256)
void kvarn_flush_tail_if_full_batch_kernel(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_pos,
    int num_kv_heads,
    int slot_kv_cap,
    bool use_pp_scale = true)
{
    const int m    = blockIdx.x;
    const int slot = d_batch_slot_ids[m];
    const int pos0 = d_batch_pos[m];
    const int tile0 = pos0 >> 7;
    const int tile_end = (pos0 + 1) >> 7;
    if (tile0 < 1 || tile_end <= tile0 || (tile0 * 128) >= slot_kv_cap) return;

    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int hk   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * D;
    const size_t slot_tiles = static_cast<size_t>(slot_kv_cap >> 7);

    float* rot = rot_scratch + (static_cast<size_t>(m) * num_kv_heads + hk) * G * D;
    uint8_t* tile_out = kvarn_tiles
        + ((static_cast<size_t>(slot) * slot_tiles + tile0) * num_kv_heads + hk) * L.tile_bytes;

    const size_t tail_slot_base = static_cast<size_t>(slot) * 256 * kv_stride;
    const int tail_half_off = (tile0 & 1) * 128;
    const __nv_bfloat16* k_tile_in = k_tail + tail_slot_base + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;
    const __nv_bfloat16* v_tile_in = v_tail + tail_slot_base + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;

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

    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = k_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1e30f, hi = -1e30f;
        for (int r = 0; r < G; ++r) {
            float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        float scale = fmaxf((hi - lo) / 15.0f, 1e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid]    = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid]    = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();

    uint8_t* k_packed_base = tile_out + L.k_packed_off;
    const half* k_s_col_h = reinterpret_cast<const half*>(tile_out + L.k_s_col_off);
    const half* k_zp_h = reinterpret_cast<const half*>(tile_out + L.k_zp_off);
    half* k_s_row_out = reinterpret_cast<half*>(tile_out + L.k_s_row_off);
    for (int r = warp; r < G; r += 8) {
        kvarn::kvarn_pack_k_row<D, 4>(
            rot + r * D, sc_best, sr_best[r], rtn_scale_s, rtn_zp_s,
            k_packed_base + r * L.k_row_bytes,
            k_s_col_h, k_zp_h, k_s_row_out, r, lane, use_pp_scale);
    }
    __syncthreads();

    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = v_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();

    constexpr float v_qmax = float((1 << V_BITS) - 1);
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
        lo = kvarn::kv_warp_min(lo);
        hi = kvarn::kv_warp_max(hi);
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
        if constexpr (V_BITS == 2) {
            dst_row[lane] = static_cast<uint8_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        }
    }
}

// Graph-capturable conditional tail flush: runs only when (pos0 >= 128) and a 128-token tile completes.
template <int V_BITS>
__global__ __launch_bounds__(256)
void kvarn_flush_tail_if_full_dpos_kernel(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ d_pos,
    int num_tokens,
    int num_kv_heads,
    int cache_slots,
    bool use_pp_scale = true)
{
    const int pos0 = *d_pos;
    const int end_pos = pos0 + num_tokens;
    const int tile0 = pos0 >> 7;
    const int tile_end = end_pos >> 7;
    if (tile0 < 1 || tile_end <= tile0 || (tile0 * 128) >= cache_slots) return;

    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int hk   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = num_kv_heads * D;

    float* rot = rot_scratch + static_cast<size_t>(hk) * G * D;
    uint8_t* tile_out = kvarn_tiles
        + (static_cast<size_t>(tile0) * num_kv_heads + hk) * L.tile_bytes;

    const int tail_half_off = (tile0 & 1) * 128;
    const __nv_bfloat16* k_tile_in = k_tail + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;
    const __nv_bfloat16* v_tile_in = v_tail + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;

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

    // 1. KEY PATH (k_tail is already Hadamard-rotated)
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = k_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1e30f, hi = -1e30f;
        for (int r = 0; r < G; ++r) {
            float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        float scale = fmaxf((hi - lo) / 15.0f, 1e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid]    = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid]    = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();

    uint8_t* k_packed_base = tile_out + L.k_packed_off;
    const half* k_s_col_h = reinterpret_cast<const half*>(tile_out + L.k_s_col_off);
    const half* k_zp_h = reinterpret_cast<const half*>(tile_out + L.k_zp_off);
    half* k_s_row_out = reinterpret_cast<half*>(tile_out + L.k_s_row_off);
    for (int r = warp; r < G; r += 8) {
        kvarn::kvarn_pack_k_row<D, 4>(
            rot + r * D, sc_best, sr_best[r], rtn_scale_s, rtn_zp_s,
            k_packed_base + r * L.k_row_bytes,
            k_s_col_h, k_zp_h, k_s_row_out, r, lane, use_pp_scale);
    }
    __syncthreads();

    // 2. VALUE PATH (v_tail is already Hadamard-rotated)
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = v_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();

    constexpr float v_qmax = float((1 << V_BITS) - 1);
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
        lo = kvarn::kv_warp_min(lo);
        hi = kvarn::kv_warp_max(hi);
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
        if constexpr (V_BITS == 2) {
            dst_row[lane] = static_cast<uint8_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        }
    }
}

// Helper: accumulate rotated BF16 KV slice [pos_base, pos_base + count) in Hadamard space.
__device__ __forceinline__ void kvarn_accum_bf16_slice(
    const float (&q_rot)[4],
    const __nv_bfloat16* __restrict__ k_buf,
    const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ rel_row,
    const float* __restrict__ kv_logit_bias,
    int pos_base,
    int count,
    int ring_mask,
    int pos_q,
    int rel_extent,
    int kvh,
    int num_kv_heads,
    int lane,
    float& m_val,
    float& l_val,
    float (&o_acc)[4])
{
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    const int kv_stride = num_kv_heads * 128;
    for (int j = 0; j < count; ++j) {
        const int pos_k = pos_base + j;
        const int dist  = pos_q - pos_k;
        if (dist < 0) break;
        const int slot = pos_k & ring_mask;
        const size_t off = static_cast<size_t>(slot) * kv_stride + kvh * 128 + lane * 4;
        float k0 = bf16_to_f32(k_buf[off + 0]);
        float k1 = bf16_to_f32(k_buf[off + 1]);
        float k2 = bf16_to_f32(k_buf[off + 2]);
        float k3 = bf16_to_f32(k_buf[off + 3]);
        float dot = q_rot[0] * k0 + q_rot[1] * k1 + q_rot[2] * k2 + q_rot[3] * k3;
        float score = warp_sum(dot) * INV_SQRT128;
        if (dist < rel_extent) score += bf16_to_f32(rel_row[dist]);
        if (kv_logit_bias) score += kv_logit_bias[pos_k];

        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : __expf(m_val - m_new);
        const float p     = __expf(score - m_new);
        l_val    = l_val * alpha + p;
        o_acc[0] = o_acc[0] * alpha + p * bf16_to_f32(v_buf[off + 0]);
        o_acc[1] = o_acc[1] * alpha + p * bf16_to_f32(v_buf[off + 1]);
        o_acc[2] = o_acc[2] * alpha + p * bf16_to_f32(v_buf[off + 2]);
        o_acc[3] = o_acc[3] * alpha + p * bf16_to_f32(v_buf[off + 3]);
        m_val    = m_new;
    }
}

// Helper: accumulate one KVarN quantized tile (128 tokens, `valid_cnt` <= 128) in Hadamard space.
template <int V_BITS>
__device__ __forceinline__ void kvarn_accum_tile_d128(
    const float (&q_rot)[4],
    const uint8_t* __restrict__ tile,
    const __nv_bfloat16* __restrict__ rel_row,
    const float* __restrict__ kv_logit_bias,
    int tile_pos_base,
    int valid_cnt,
    int pos_q,
    int rel_extent,
    int lane,
    float* __restrict__ s_scores,
    float& m_val,
    float& l_val,
    float (&o_rot)[4])
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    const half* k_s_col = reinterpret_cast<const half*>(tile + L.k_s_col_off);
    const half* k_zp    = reinterpret_cast<const half*>(tile + L.k_zp_off);
    const half* k_s_row = reinterpret_cast<const half*>(tile + L.k_s_row_off);
    const uint8_t* k_pk = tile + L.k_packed_off;

    const half* v_s_col = reinterpret_cast<const half*>(tile + L.v_s_col_off);
    const half* v_s_row = reinterpret_cast<const half*>(tile + L.v_s_row_off);
    const half* v_zp    = reinterpret_cast<const half*>(tile + L.v_zp_off);
    const uint8_t* v_pk = tile + L.v_packed_off;

    float q_scaled[4];
    float zp_part = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        q_scaled[i] = q_rot[i] * __half2float(k_s_col[d]);
        zp_part    += q_rot[i] * __half2float(k_zp[d]);
    }
    const float q_zp_bias = warp_sum(zp_part);

    float tile_max = -FLT_MAX;
    for (int g = 0; g < valid_cnt; ++g) {
        const int pos_k = tile_pos_base + g;
        const int dist  = pos_q - pos_k;
        float dot = warp_sum(kvarn::kvarn_dot_k4_lane<D>(k_pk + g * L.k_row_bytes, q_scaled, lane));
        float s   = __half2float(k_s_row[g]) * (dot + q_zp_bias) * INV_SQRT128;
        if (dist < rel_extent) s += bf16_to_f32(rel_row[dist]);
        if (kv_logit_bias) s += kv_logit_bias[pos_k];
        if (lane == 0) s_scores[g] = s;
        tile_max  = fmaxf(tile_max, s);
    }
    __syncwarp();

    const float m_new = fmaxf(m_val, tile_max);
    const float alpha = (m_val == -FLT_MAX) ? 0.0f : __expf(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_rot[i] *= alpha;

    float tile_v_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tile_zp_sum = 0.0f;
    float tile_l = 0.0f;
    for (int g = 0; g < valid_cnt; ++g) {
        const float p = __expf(s_scores[g] - m_new);
        tile_l += p;
        const float w_scaled = p * __half2float(v_s_row[g]);
        tile_zp_sum += p * __half2float(v_zp[g]);
        kvarn::kvarn_acc_v_lane<D, V_BITS>(v_pk + g * L.v_row_bytes, w_scaled, tile_v_acc, lane);
    }
    __syncwarp();

    l_val += tile_l;
    m_val  = m_new;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        o_rot[i] += __half2float(v_s_col[d]) * (tile_v_acc[i] + tile_zp_sum);
    }
}

// Zero-overhead Quest Min-Max tile selector in Hadamard space for Inkling-2 Global KVarN decode/verify.
// Uses each 128-token tile's existing (k_zp, k_s_col, k_s_row) metadata (0 extra VRAM, 0 write overhead).
// Keeps sink tile 0 + active tail (handled by split 0) + top-48 middle tiles + 8 recent tiles (7,296 tok budget).
// Grid: (num_kv_heads), Block: 256 (8 warps).
template <int V_BITS>
__global__ void __launch_bounds__(256) inkling2_kvarn_sparse_select_tiles_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kvarn_tiles,
    const float* __restrict__ kv_logit_bias,
    int32_t* __restrict__ out_tiles,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int enable_wavefront = 1,
    float wavefront_tau = 0.65f,
    int enable_adaptive_k = 1,
    int min_k = 16)
{
    constexpr int D = 128;
    constexpr int REC_TILES = 8;
    constexpr int TOPK_TILES = 48;
    constexpr int MAX_SEL_TILES = TOPK_TILES + REC_TILES; // 56 full quantized tiles = 7,168 tok (+ sink + tail)
    constexpr int MAX_MID_TILES = 4096;                   // up to 524K context
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    __shared__ float s_q_rot[8][D];
    __shared__ float s_scores[MAX_MID_TILES];
    __shared__ float s_scores_orig[MAX_MID_TILES];
    __shared__ uint8_t s_coh[MAX_MID_TILES];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    __shared__ int s_eff_topk;

    const int kvh  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa  = min(8, num_q_heads / num_kv_heads);

    const int base_pos       = d_pos ? *d_pos : start_pos;
    const int max_pos_q      = base_pos + num_tokens - 1;
    const int num_full_tiles = (base_pos + num_tokens) >> 7;
    const int max_q_tile     = min(max_pos_q >> 7, num_full_tiles - 1);
    int32_t* dst = out_tiles + static_cast<size_t>(kvh) * INK2_SPARSE_STRIDE;

    if (max_q_tile <= 0) {
        if (tid == 0) dst[0] = 0;
        return;
    }
    if (max_q_tile <= MAX_SEL_TILES) {
        if (tid == 0) dst[0] = max_q_tile;
        for (int i = tid; i < max_q_tile; i += 256) dst[1 + i] = 1 + i;
        return;
    }

    // Rotate anchor query q[t=0] into Hadamard space for all GQA heads in this KV group
    if (warp < gqa) {
        const int qh = kvh * (num_q_heads / num_kv_heads) + warp;
        const __nv_bfloat16* q_row = q + static_cast<size_t>(qh) * D + lane * 4;
        float qr[4] = {
            bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
            bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
        };
        kvarn::fwht_warp<D>(qr, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s_q_rot[warp][lane * 4 + i] = qr[i];
    }
    __syncthreads();

    const int rec_beg = max_q_tile - REC_TILES + 1; // inclusive: [rec_beg .. max_q_tile]
    const int mid_cnt = min(MAX_MID_TILES, rec_beg - 1); // tiles [1 .. 1 + mid_cnt - 1]
    const int d0 = lane * 4;

    for (int mi = warp; mi < mid_cnt; mi += 8) {
        const int tile_id = 1 + mi;
        const uint8_t* tp = kvarn_tiles + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
        const uint2 sc_u2 = reinterpret_cast<const uint2*>(tp + L.k_s_col_off)[lane];
        const uint2 zp_u2 = reinterpret_cast<const uint2*>(tp + L.k_zp_off)[lane];
        const uint2 sr_u2 = reinterpret_cast<const uint2*>(tp + L.k_s_row_off)[lane];
        const half* sc_h = reinterpret_cast<const half*>(&sc_u2);
        const half* zp_h = reinterpret_cast<const half*>(&zp_u2);
        const half* sr_h = reinterpret_cast<const half*>(&sr_u2);

        float sr_max = fmaxf(fmaxf(__half2float(sr_h[0]), __half2float(sr_h[1])),
                             fmaxf(__half2float(sr_h[2]), __half2float(sr_h[3])));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, off));
        }

        const float lo0 = __half2float(zp_h[0]), hi0 = lo0 + 15.0f * __half2float(sc_h[0]);
        const float lo1 = __half2float(zp_h[1]), hi1 = lo1 + 15.0f * __half2float(sc_h[1]);
        const float lo2 = __half2float(zp_h[2]), hi2 = lo2 + 15.0f * __half2float(sc_h[2]);
        const float lo3 = __half2float(zp_h[3]), hi3 = lo3 + 15.0f * __half2float(sc_h[3]);

        float best_g = -FLT_MAX;
        for (int g = 0; g < gqa; ++g) {
            const float q0 = s_q_rot[g][d0 + 0], q1 = s_q_rot[g][d0 + 1];
            const float q2 = s_q_rot[g][d0 + 2], q3 = s_q_rot[g][d0 + 3];
            float dot = fmaxf(q0 * lo0, q0 * hi0) + fmaxf(q1 * lo1, q1 * hi1) +
                        fmaxf(q2 * lo2, q2 * hi2) + fmaxf(q3 * lo3, q3 * hi3);
            float sc = warp_sum(dot) * sr_max * INV_SQRT128;
            if (sc > best_g) best_g = sc;
        }
        uint8_t coh = 0u;
        if (enable_wavefront && mi > 0) {
            // FWHT is orthogonal, so cosine similarity of Hadamard-space tile midpoints == NoPE cosine!
            const uint8_t* ptp = kvarn_tiles + (static_cast<size_t>(tile_id - 1) * num_kv_heads + kvh) * L.tile_bytes;
            const uint2 psc_u2 = reinterpret_cast<const uint2*>(ptp + L.k_s_col_off)[lane];
            const uint2 pzp_u2 = reinterpret_cast<const uint2*>(ptp + L.k_zp_off)[lane];
            const half* psc_h = reinterpret_cast<const half*>(&psc_u2);
            const half* pzp_h = reinterpret_cast<const half*>(&pzp_u2);
            const float c0 = 0.5f * (lo0 + hi0), c1 = 0.5f * (lo1 + hi1);
            const float c2 = 0.5f * (lo2 + hi2), c3 = 0.5f * (lo3 + hi3);
            const float p0 = __half2float(pzp_h[0]) + 7.5f * __half2float(psc_h[0]);
            const float p1 = __half2float(pzp_h[1]) + 7.5f * __half2float(psc_h[1]);
            const float p2 = __half2float(pzp_h[2]) + 7.5f * __half2float(psc_h[2]);
            const float p3 = __half2float(pzp_h[3]) + 7.5f * __half2float(psc_h[3]);
            const float dab = warp_sum(c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3);
            const float na  = warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            const float nb  = warp_sum(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
            if (lane == 0) {
                const float cos_v = dab * rsqrtf(na * nb + 1e-12f);
                coh = (cos_v >= wavefront_tau) ? 1u : 0u;
            }
        }
        if (lane == 0) {
            if (kv_logit_bias) best_g += kv_logit_bias[tile_id << 7];
            s_scores_orig[mi] = best_g;
            s_scores[mi] = best_g;
            s_coh[mi] = coh;
        }
    }
    __syncthreads();

    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (int mi = tid; mi < mid_cnt; mi += 256) {
        const float v = s_scores_orig[mi];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) { s_red0[warp] = lmin; s_red1[warp] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float gmin = s_red0[0], gmax = s_red1[0];
        for (int w = 1; w < 8; ++w) {
            gmin = fminf(gmin, s_red0[w]);
            gmax = fmaxf(gmax, s_red1[w]);
        }
        s_red0[0] = gmin;
        s_red1[0] = gmax;
        s_eff_topk = min(TOPK_TILES, mid_cnt);
    }
    __syncthreads();

    const float gmin = s_red0[0];
    const float gmax = s_red1[0];

    // 1. Coherence-Gated Wavefront Expansion
    if (enable_wavefront && gmin < gmax) {
        constexpr float kAlpha1 = 0.92f;
        constexpr float kAlpha2 = 0.85f;
        for (int mi = tid; mi < mid_cnt; mi += 256) {
            float v = s_scores_orig[mi];
            if (mi >= 1 && s_coh[mi] != 0u) {
                v = fmaxf(v, gmin + kAlpha1 * (s_scores_orig[mi - 1] - gmin));
                if (mi >= 2 && s_coh[mi - 1] != 0u) {
                    v = fmaxf(v, gmin + kAlpha2 * (s_scores_orig[mi - 2] - gmin));
                }
            }
            if (mi + 1 < mid_cnt && s_coh[mi + 1] != 0u) {
                v = fmaxf(v, gmin + kAlpha1 * (s_scores_orig[mi + 1] - gmin));
                if (mi + 2 < mid_cnt && s_coh[mi + 2] != 0u) {
                    v = fmaxf(v, gmin + kAlpha2 * (s_scores_orig[mi + 2] - gmin));
                }
            }
            s_scores[mi] = v;
        }
        __syncthreads();
    }

    // 2. Thermodynamic Entropy-Adaptive K_dyn
    if (enable_adaptive_k && gmin < gmax) {
        float lz = 0.0f, lwz = 0.0f;
        for (int mi = tid; mi < mid_cnt; mi += 256) {
            const float z = s_scores[mi] - gmax;
            const float w = expf(z);
            lz  += w;
            lwz += w * z;
        }
        lz  = warp_sum(lz);
        lwz = warp_sum(lwz);
        if (lane == 0) { s_red0[warp] = lz; s_red1[warp] = lwz; }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            for (int w = 0; w < 8; ++w) { Z += s_red0[w]; WZ += s_red1[w]; }
            const int max_k = min(TOPK_TILES, mid_cnt);
            int k_dyn = max_k;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(max_k, max(1, min_k));
                k_dyn = int(ceilf(2.2f * eff_support));
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > max_k) k_dyn = max_k;
            }
            s_eff_topk = k_dyn;
        }
        __syncthreads();
    }

    const int eff_topk = s_eff_topk;

    __shared__ float   heap_v[TOPK_TILES];
    __shared__ int32_t heap_i[TOPK_TILES];
    if (tid == 0) {
        for (int k = 0; k < eff_topk; ++k) {
            heap_v[k] = -FLT_MAX;
            heap_i[k] = 1 + k;
        }
        for (int mi = 0; mi < mid_cnt; ++mi) {
            const float v = s_scores[mi];
            if (v <= heap_v[0]) continue;
            heap_v[0] = v;
            heap_i[0] = 1 + mi;
            int p = 0;
            while (true) {
                int l = 2 * p + 1;
                if (l >= eff_topk) break;
                int r = l + 1;
                int sm = (r < eff_topk && heap_v[r] < heap_v[l]) ? r : l;
                if (heap_v[p] <= heap_v[sm]) break;
                float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                p = sm;
            }
        }
        int out_n = 0;
        for (int k = 0; k < eff_topk; ++k) dst[1 + out_n++] = heap_i[k];
        for (int t = rec_beg; t <= max_q_tile; ++t) dst[1 + out_n++] = t;
        dst[0] = out_n;
    }
}

// Split-K Decode / Speculative Verify / Multi-Slot Batch attention kernel for Inkling-2 Global KVarN (D=128).
// Grid: (num_kv_heads, num_splits, num_tokens), Block: gqa * 32 (one warp per Q head in group).
// When HOIST_WHT=true, leaves split partials in Hadamard space so `inkling2_attention_d128_gqa_reduce_kernel<true>`
// executes a single inverse FWHT per (token, q_head) instead of `num_splits` inverse FWHTs.
template <int V_BITS, bool HOIST_WHT = true>
__global__ void inkling2_attention_d128_kvarn_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int num_splits,
    const float* __restrict__ kv_logit_bias,
    const int32_t* __restrict__ sparse_tiles = nullptr,
    const int32_t* __restrict__ d_batch_slot_ids = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr,
    int slot_kv_cap = 0)
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t    = blockIdx.z;
    const int gqa  = num_q_heads / num_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= gqa || t >= num_tokens) return;

    const int qh = kvh * gqa + warp;
    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);
    const int batch_slot = is_batch ? d_batch_slot_ids[t] : 0;
    const int base_pos = is_batch ? d_batch_pos[t] : (d_pos ? *d_pos : start_pos);
    const int pos_q    = is_batch ? base_pos : (base_pos + t);
    const int total_end = is_batch ? (pos_q + 1) : (base_pos + num_tokens);
    const int num_full_tiles = total_end >> 7; // tiles [0 .. num_full_tiles - 1] are complete (tile 0 = sink)

    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * D;
    const size_t slot_tiles = is_batch ? static_cast<size_t>(slot_kv_cap >> 7) : 0ULL;
    const __nv_bfloat16* k_sink_s = is_batch ? (k_sink + static_cast<size_t>(batch_slot) * 128 * kv_stride) : k_sink;
    const __nv_bfloat16* v_sink_s = is_batch ? (v_sink + static_cast<size_t>(batch_slot) * 128 * kv_stride) : v_sink;
    const __nv_bfloat16* k_tail_s = is_batch ? (k_tail + static_cast<size_t>(batch_slot) * 256 * kv_stride) : k_tail;
    const __nv_bfloat16* v_tail_s = is_batch ? (v_tail + static_cast<size_t>(batch_slot) * 256 * kv_stride) : v_tail;
    const uint8_t* kvarn_tiles_s  = is_batch
        ? (kvarn_tiles + static_cast<size_t>(batch_slot) * slot_tiles * num_kv_heads * L.tile_bytes)
        : kvarn_tiles;

    const __nv_bfloat16* q_row = q + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    float q_orig[4] = {
        bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
        bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
    };
    float q_rot[4] = {q_orig[0], q_orig[1], q_orig[2], q_orig[3]};
    kvarn::fwht_warp<D>(q_rot, lane);

    const __nv_bfloat16* rel_row = rel_logits + (static_cast<size_t>(t) * num_q_heads + qh) * rel_extent;

    // 1. KVarN quantized tiles assigned to this split (tiles 1 .. min(pos_q/128, num_full_tiles-1))
    __shared__ float s_scores[16][kvarn::KVARN_GROUP];
    float* warp_scores = s_scores[warp];
    float m_q = -FLT_MAX;
    float l_q = 0.0f;
    float o_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int max_q_tile = min(pos_q >> 7, num_full_tiles - 1);
    if (!is_batch && sparse_tiles != nullptr) {
        const int32_t* t_list = sparse_tiles + static_cast<size_t>(kvh) * INK2_SPARSE_STRIDE;
        const int n_sel = t_list[0];
        for (int i = sp; i < n_sel; i += num_splits) {
            const int tile_id = t_list[1 + i];
            if (tile_id > max_q_tile) continue;
            const int tile_base = tile_id << 7;
            const int valid_cnt = min(128, pos_q + 1 - tile_base);
            const uint8_t* tile_ptr = kvarn_tiles_s
                + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
            kvarn_accum_tile_d128<V_BITS>(
                q_rot, tile_ptr, rel_row, kv_logit_bias,
                tile_base, valid_cnt, pos_q, rel_extent, lane, warp_scores, m_q, l_q, o_q);
        }
    } else {
        for (int tile_id = 1 + sp; tile_id <= max_q_tile; tile_id += num_splits) {
            const int tile_base = tile_id << 7;
            const int valid_cnt = min(128, pos_q + 1 - tile_base);
            const uint8_t* tile_ptr = kvarn_tiles_s
                + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
            kvarn_accum_tile_d128<V_BITS>(
                q_rot, tile_ptr, rel_row, kv_logit_bias,
                tile_base, valid_cnt, pos_q, rel_extent, lane, warp_scores, m_q, l_q, o_q);
        }
    }

    // 2. Split 0 also covers rotated BF16 sink tile 0 and active rotated BF16 tail ring (all in Hadamard space)
    if (sp == 0) {
        const int sink_cnt = min(pos_q + 1, 128);
        kvarn_accum_bf16_slice(
            q_rot, k_sink_s, v_sink_s, rel_row, kv_logit_bias,
            0, sink_cnt, 127, pos_q, rel_extent, kvh, num_kv_heads, lane, m_q, l_q, o_q);
        if (num_full_tiles >= 1) {
            const int tail_base = num_full_tiles << 7;
            if (pos_q >= tail_base) {
                const int tail_cnt = pos_q + 1 - tail_base;
                kvarn_accum_bf16_slice(
                    q_rot, k_tail_s, v_tail_s, rel_row, kv_logit_bias,
                    tail_base, tail_cnt, 255, pos_q, rel_extent, kvh, num_kv_heads, lane, m_q, l_q, o_q);
            }
        }
    }

    if constexpr (!HOIST_WHT) {
        if (l_q > 0.0f) {
            kvarn::fwht_warp<D>(o_q, lane);
        }
    }

    const size_t slot = (static_cast<size_t>(t) * num_q_heads + qh) * num_splits + sp;
    float* dst = split_scratch + slot * 130;
    if (lane == 0) {
        dst[0] = m_q;
        dst[1] = l_q;
    }
    dst[2 + lane * 4 + 0] = o_q[0];
    dst[2 + lane * 4 + 1] = o_q[1];
    dst[2 + lane * 4 + 2] = o_q[2];
    dst[2 + lane * 4 + 3] = o_q[3];
}

// Prefill causal attention kernel for Inkling-2 Global KVarN (D=128).
// Grid: (num_q_heads, num_tokens), Block: 32 (1 warp per (q_head, query_token)).
template <int V_BITS>
__global__ void inkling2_attention_d128_kvarn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int gqa  = num_q_heads / num_kv_heads;
    const int kvh  = qh / gqa;
    const int pos_q = start_pos + t;
    const int total_end = start_pos + num_tokens;
    const int num_full_tiles = total_end >> 7;

    const __nv_bfloat16* q_row = q + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    float q_orig[4] = {
        bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
        bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
    };
    float q_rot[4] = {q_orig[0], q_orig[1], q_orig[2], q_orig[3]};
    kvarn::fwht_warp<D>(q_rot, lane);

    const __nv_bfloat16* rel_row = rel_logits + (static_cast<size_t>(t) * num_q_heads + qh) * rel_extent;

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Quantized KVarN tiles 1 .. min(pos_q/128, num_full_tiles-1)
    __shared__ float s_scores[kvarn::KVARN_GROUP];
    const int max_q_tile = min(pos_q >> 7, num_full_tiles - 1);
    for (int tile_id = 1; tile_id <= max_q_tile; ++tile_id) {
        const int tile_base = tile_id << 7;
        const int valid_cnt = min(128, pos_q + 1 - tile_base);
        const uint8_t* tile_ptr = kvarn_tiles
            + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
        kvarn_accum_tile_d128<V_BITS>(
            q_rot, tile_ptr, rel_row, kv_logit_bias,
            tile_base, valid_cnt, pos_q, rel_extent, lane, s_scores, m_val, l_val, o_acc);
    }
    // 2. Rotated BF16 sink tile 0 (all in Hadamard space)
    kvarn_accum_bf16_slice(
        q_rot, k_sink, v_sink, rel_row, kv_logit_bias,
        0, min(pos_q + 1, 128), 127, pos_q, rel_extent, kvh, num_kv_heads, lane, m_val, l_val, o_acc);

    // 3. Rotated BF16 active tail ring (if any)
    if (num_full_tiles >= 1) {
        const int tail_base = num_full_tiles << 7;
        if (pos_q >= tail_base) {
            kvarn_accum_bf16_slice(
                q_rot, k_tail, v_tail, rel_row, kv_logit_bias,
                tail_base, pos_q + 1 - tail_base, 255, pos_q, rel_extent, kvh, num_kv_heads, lane, m_val, l_val, o_acc);
        }
    }

    if (l_val > 0.0f) {
        kvarn::fwht_warp<D>(o_acc, lane);
    }

    // 4. Merge learned attention sink logit and write BF16 output
    const float sink_logit = bf16_to_f32(sinks[static_cast<size_t>(t) * num_q_heads + qh]);
    const float m_final = fmaxf(m_val, sink_logit);
    const float sc_o    = (l_val > 0.0f) ? __expf(m_val - m_final) : 0.0f;
    const float l_final = l_val * sc_o + __expf(sink_logit - m_final);
    const float inv_l   = (l_final > 0.0f) ? (sc_o / l_final) : 0.0f;

    __nv_bfloat16* o_row = out + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    st_f32x4_as_bf16(o_row, make_float4(o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
// RDNA3.5 WMMA FlashAttention Prefill for Inkling-2 Global KVarN (D=128, K4V2 / K4V4).
// Grid: (num_q_heads, ceil(num_tokens/BQ)), Block: BQ_WARPS * 32 (4 or 8 Wave32 warps).
// Keeps Q in LDS (s_q[BQ][136]) with BK=32 so q_frag is loaded on the fly (0 VGPR spills!).
// Rotates Q once via FWHT, dequantizes KVarN 32-token quarter-tiles directly into LDS for WMMA,
// and un-rotates O once via FWHT at the end (~3x faster than spilling BK=64 kernel).
template <int V_BITS, int BQ_WARPS, bool SPARSE_PREFILL = false>
__global__ void __launch_bounds__(BQ_WARPS * 32)
inkling2_flash_attn_wmma_kvarn_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 128;
    constexpr int BQ = BQ_WARPS * 16; // 64 or 128
    constexpr int BK = 32;
    constexpr int D_STRIDE = 136;
    constexpr int K_STRIDE = 40;
    constexpr int LD_ROWS = BQ_WARPS * 2; // 8 (128t) or 16 (256t)
    constexpr int LD_PASSES = BK / LD_ROWS; // 4 or 2
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * BQ;
    if (q_blk >= num_tokens) return;
    const int q_cnt = min(BQ, num_tokens - q_blk);
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    __shared__ union {
        __nv_bfloat16 k[BK][D_STRIDE];
        __nv_bfloat16 vt[D][K_STRIDE];
    } s_kv;
    __shared__ __nv_bfloat16 s_q[BQ][D_STRIDE];
    __shared__ __nv_bfloat16 s_p[BQ][K_STRIDE];
    __shared__ float s_kbias[BK];
    __shared__ int32_t s_sel_tiles[96];
    __shared__ int32_t s_n_sel;

    const int ld_r0 = tid >> 4;   // 0..LD_ROWS-1
    const int ld_d8 = tid & 15;   // 0..15 -> 8 elems/thread

    // 1. Load Q[BQ][128] into s_q and Hadamard-rotate all BQ rows in-place
    for (int r = warp; r < BQ; r += BQ_WARPS) {
        const int t_idx = q_blk + min(r, q_cnt - 1);
        const __nv_bfloat16* q_row = q + (static_cast<size_t>(t_idx) * num_q_heads + qh) * D + lane * 4;
        float qr[4] = {
            bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
            bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
        };
        kvarn::fwht_warp<D>(qr, lane);
        st_f32x4_as_bf16(&s_q[r][lane * 4], make_float4(qr[0], qr[1], qr[2], qr[3]));
    }
    __syncthreads();

    const int q_local = warp * 16 + l16;
    const int q_tok = q_blk + q_local;
    const bool q_valid = (q_tok < num_tokens);
    const int pos_q = start_pos + q_tok;
    const __nv_bfloat16* rel_row = q_valid
        ? (rel_logits + (static_cast<size_t>(q_tok) * num_q_heads + qh) * rel_extent)
        : nullptr;

    float m_row = -FLT_MAX;
    float l_row = 0.0f;
    fa_f32x8_t o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0,0,0,0,0,0,0,0};

    const int k_max = start_pos + q_blk + q_cnt - 1;
    const int total_end = start_pos + num_tokens;
    const int num_full_tiles = total_end >> 7;
    const int kv_stride = num_kv_heads * D;

    int num_k_quarters = (k_max / BK) + 1;
    if constexpr (SPARSE_PREFILL) {
        // Quest-style Hadamard-space interval upper-bound selection over 128-token KVarN tiles.
        // Uses existing KVarN per-tile (k_s_col, k_zp, k_s_row) metadata + s_kv/s_p scratch (0 extra VRAM).
        constexpr int SP_SINK    = 1;    // tile 0 (tokens 0..127)
        constexpr int SP_REC     = 16;   // 2,048 recent tokens before pos_q_first
        constexpr int SP_TOPK    = 64;   // 8,192 highest-scoring middle tokens
        constexpr int SP_MAX_MID = 2560; // fits in s_p[128][40] (10,240 B = 2,560 floats -> 327,680+ tok)
        const int pos_q_first = start_pos + q_blk;
        const int last_tile = k_max >> 7;
        const int rec_beg   = max(SP_SINK, (pos_q_first >> 7) - SP_REC);
        const int raw_mid   = min(rec_beg, num_full_tiles) - SP_SINK;
        if (raw_mid <= SP_TOPK) {
            if (tid == 0) {
                const int nt = min(96, last_tile + 1);
                for (int t = 0; t < nt; ++t) s_sel_tiles[t] = t;
                s_n_sel = nt;
            }
            __syncthreads();
        } else {
            float* s_qmin = reinterpret_cast<float*>(&s_kv);
            float* s_qmax = s_qmin + 128;
            float* heap_v = s_qmax + 128;
            int32_t* heap_i = reinterpret_cast<int32_t*>(heap_v + SP_TOPK);
            float* s_scores = reinterpret_cast<float*>(&s_p[0][0]);

            if (tid < 128) {
                float mn = FLT_MAX, mx = -FLT_MAX;
                for (int r = 0; r < q_cnt; ++r) {
                    const float v = bf16_to_f32(s_q[r][tid]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                s_qmin[tid] = mn;
                s_qmax[tid] = mx;
            }
            __syncthreads();

            const int mid_cnt  = min(SP_MAX_MID, raw_mid);
            const int mid_base = min(rec_beg, num_full_tiles) - mid_cnt;
            const int d0 = lane * 4;
            const float qmn0 = s_qmin[d0 + 0], qmn1 = s_qmin[d0 + 1], qmn2 = s_qmin[d0 + 2], qmn3 = s_qmin[d0 + 3];
            const float qmx0 = s_qmax[d0 + 0], qmx1 = s_qmax[d0 + 1], qmx2 = s_qmax[d0 + 2], qmx3 = s_qmax[d0 + 3];

            for (int mi = warp; mi < mid_cnt; mi += BQ_WARPS) {
                const int tile_id = mid_base + mi;
                const uint8_t* tptr = kvarn_tiles + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
                const half* k_s_col = reinterpret_cast<const half*>(tptr + L.k_s_col_off);
                const half* k_zp    = reinterpret_cast<const half*>(tptr + L.k_zp_off);
                const half* k_s_row = reinterpret_cast<const half*>(tptr + L.k_s_row_off);

                // Exact max over all 128 positive row scales in the tile (4 per lane -> 5 shuffles).
                float sr_max = fmaxf(fmaxf(__half2float(k_s_row[d0 + 0]), __half2float(k_s_row[d0 + 1])),
                                     fmaxf(__half2float(k_s_row[d0 + 2]), __half2float(k_s_row[d0 + 3])));
                sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, 16));
                sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, 8));
                sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, 4));
                sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, 2));
                sr_max = fmaxf(sr_max, __shfl_xor_sync(0xFFFFFFFFu, sr_max, 1));

                auto hi_prod = [](float a0, float a1, float b0, float b1) -> float {
                    return fmaxf(fmaxf(a0 * b0, a0 * b1), fmaxf(a1 * b0, a1 * b1));
                };
                float dot = 0.0f;
                const float qmns[4] = {qmn0, qmn1, qmn2, qmn3};
                const float qmxs[4] = {qmx0, qmx1, qmx2, qmx3};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float zp = __half2float(k_zp[d0 + j]);
                    const float sc = __half2float(k_s_col[d0 + j]);
                    const float kmn = zp * sr_max;
                    const float kmx = (15.0f * sc + zp) * sr_max;
                    dot += hi_prod(qmns[j], qmxs[j], kmn, kmx);
                }
                float sc_tot = warp_sum(dot) * INV_SQRT128;
                if (lane == 0) {
                    if (kv_logit_bias) sc_tot += kv_logit_bias[tile_id << 7];
                    s_scores[mi] = sc_tot;
                }
            }
            __syncthreads();

            if (tid == 0) {
                for (int k = 0; k < SP_TOPK; ++k) {
                    heap_v[k] = -FLT_MAX;
                    heap_i[k] = mid_base + k;
                }
                for (int mi = 0; mi < mid_cnt; ++mi) {
                    const float v = s_scores[mi];
                    if (v <= heap_v[0]) continue;
                    heap_v[0] = v;
                    heap_i[0] = mid_base + mi;
                    int p = 0;
                    while (true) {
                        int l = 2 * p + 1;
                        if (l >= SP_TOPK) break;
                        int r = l + 1;
                        int sm = (r < SP_TOPK && heap_v[r] < heap_v[l]) ? r : l;
                        if (heap_v[p] <= heap_v[sm]) break;
                        float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                        int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                        p = sm;
                    }
                }
                int out_n = 0;
                for (int t = 0; t < SP_SINK; ++t) s_sel_tiles[out_n++] = t;
                for (int k = 0; k < SP_TOPK; ++k) s_sel_tiles[out_n++] = heap_i[k];
                for (int t = rec_beg; t <= last_tile && out_n < 96; ++t) s_sel_tiles[out_n++] = t;
                s_n_sel = out_n;
            }
            __syncthreads();
        }
        num_k_quarters = s_n_sel * 4;
    }

    for (int kq = 0; kq < num_k_quarters; ++kq) {
        const int k0 = SPARSE_PREFILL
            ? ((s_sel_tiles[kq >> 2] << 7) + ((kq & 3) << 5))
            : (kq * BK);
        if constexpr (SPARSE_PREFILL) {
            if (k0 > k_max) continue;
        }
        const int k_cnt = min(BK, k_max - k0 + 1);
        const int tile_id = k0 >> 7;
        const int quarter_off = k0 & 96; // 0, 32, 64, 96 within the 128-token tile
        const bool is_sink = (tile_id == 0);
        const bool is_quant = (!is_sink && tile_id < num_full_tiles);
        const uint8_t* tile_ptr = is_quant
            ? (kvarn_tiles + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes)
            : nullptr;

        if (tid < BK) {
            s_kbias[tid] = (kv_logit_bias && tid < k_cnt) ? kv_logit_bias[k0 + tid] : 0.0f;
        }

        // 2. Load / dequantize K[32][128] into s_kv.k (already in Hadamard basis)
        const int d_base = ld_d8 * 8;
        if (is_quant) {
            const half* k_s_col = reinterpret_cast<const half*>(tile_ptr + L.k_s_col_off);
            const half* k_zp    = reinterpret_cast<const half*>(tile_ptr + L.k_zp_off);
            const half* k_s_row = reinterpret_cast<const half*>(tile_ptr + L.k_s_row_off);
            const uint8_t* k_pk = tile_ptr + L.k_packed_off;
            const uint4 sc_u4 = reinterpret_cast<const uint4*>(k_s_col)[ld_d8];
            const uint4 zp_u4 = reinterpret_cast<const uint4*>(k_zp)[ld_d8];
            const half* sc_h = reinterpret_cast<const half*>(&sc_u4);
            const half* zp_h = reinterpret_cast<const half*>(&zp_u4);
#pragma unroll 1
            for (int pass = 0; pass < LD_PASSES; ++pass) {
                const int r = pass * LD_ROWS + ld_r0;
                const int g = quarter_off + min(r, k_cnt - 1);
                const uint32_t kp = reinterpret_cast<const uint32_t*>(k_pk + g * L.k_row_bytes)[ld_d8];
                const float sr = __half2float(k_s_row[g]);
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qk = float((kp >> (j * 4)) & 0xFu);
                    out8[j] = f32_to_bf16((qk * __half2float(sc_h[j]) + __half2float(zp_h[j])) * sr);
                }
                *reinterpret_cast<uint4*>(&s_kv.k[r][d_base]) = *reinterpret_cast<const uint4*>(out8);
            }
        } else {
            const __nv_bfloat16* k_buf = is_sink ? k_sink : k_tail;
            const int ring_mask = is_sink ? 127 : 255;
#pragma unroll 1
            for (int pass = 0; pass < LD_PASSES; ++pass) {
                const int r = pass * LD_ROWS + ld_r0;
                const int pos_k = k0 + min(r, k_cnt - 1);
                const int slot = pos_k & ring_mask;
                const uint4* k8 = reinterpret_cast<const uint4*>(k_buf + static_cast<size_t>(slot) * kv_stride + kvh * D);
                *reinterpret_cast<uint4*>(&s_kv.k[r][d_base]) = k8[ld_d8];
            }
        }
        __syncthreads();

        // 3. S^T = K @ Q^T via WMMA (BK=32 -> 2 kt tiles; keep d-loop unroll 1 for 0 spills!)
        fa_f32x8_t s_acc0 = {0,0,0,0,0,0,0,0};
        fa_f32x8_t s_acc1 = {0,0,0,0,0,0,0,0};
#pragma unroll 1
        for (int d = 0; d < 8; ++d) {
            const fa_bf16x16_t q_frag = fa_ld_bf16x16(&s_q[q_local][d * 16]);
            const fa_bf16x16_t k_frag0 = fa_ld_bf16x16(&s_kv.k[0  + l16][d * 16]);
            const fa_bf16x16_t k_frag1 = fa_ld_bf16x16(&s_kv.k[16 + l16][d * 16]);
            s_acc0 = fa_wmma_16x16x16(k_frag0, q_frag, s_acc0);
            s_acc1 = fa_wmma_16x16x16(k_frag1, q_frag, s_acc1);
        }
        __syncthreads();

        // 4. Online softmax + relative bias + causal mask
        float tile_max = -FLT_MAX;
        auto mask_tile = [&](fa_f32x8_t& acc, int kt_base) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt_base + 2 * i + hi;
                const int pos_k = k0 + k_off;
                const int dist = pos_q - pos_k;
                if (q_valid && k_off < k_cnt && pos_k <= pos_q) {
                    float sc = acc[i] * INV_SQRT128;
                    if (dist >= 0 && dist < rel_extent) sc += bf16_to_f32(rel_row[dist]);
                    sc += s_kbias[k_off];
                    acc[i] = sc;
                    if (sc > tile_max) tile_max = sc;
                } else {
                    acc[i] = -FLT_MAX;
                }
            }
        };
        mask_tile(s_acc0, 0);
        mask_tile(s_acc1, 16);
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 16));

        const float m_new = fmaxf(m_row, tile_max);
        const float alpha = (m_row == -FLT_MAX) ? 0.0f : __expf(m_row - m_new);

        float tile_sum = 0.0f;
        auto write_p = [&](const fa_f32x8_t& acc, int kt_base) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt_base + 2 * i + hi;
                float p = (acc[i] > -1e30f) ? __expf(acc[i] - m_new) : 0.0f;
                tile_sum += p;
                s_p[q_local][k_off] = f32_to_bf16(p);
            }
        };
        write_p(s_acc0, 0);
        write_p(s_acc1, 16);
        tile_sum += __shfl_xor_sync(0xFFFFFFFFu, tile_sum, 16);

        if (alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[d][i] *= alpha;
            }
        }
        l_row = l_row * alpha + tile_sum;
        m_row = m_new;

        // 5. Load / dequantize V[32][128] transposed into s_kv.vt[128][40] (staggered bank write)
        if (is_quant) {
            const half* v_s_col = reinterpret_cast<const half*>(tile_ptr + L.v_s_col_off);
            const half* v_s_row = reinterpret_cast<const half*>(tile_ptr + L.v_s_row_off);
            const half* v_zp    = reinterpret_cast<const half*>(tile_ptr + L.v_zp_off);
            const uint8_t* v_pk = tile_ptr + L.v_packed_off;
            const uint4 sc_u4 = reinterpret_cast<const uint4*>(v_s_col)[ld_d8];
            const half* sc_h = reinterpret_cast<const half*>(&sc_u4);
#pragma unroll 1
            for (int pass = 0; pass < LD_PASSES; ++pass) {
                const int r = pass * LD_ROWS + ld_r0;
                const int g = quarter_off + min(r, k_cnt - 1);
                const float sr = __half2float(v_s_row[g]);
                const float zp = __half2float(v_zp[g]);
                if constexpr (V_BITS == 2) {
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(v_pk + g * L.v_row_bytes)[ld_d8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int jj = (j + ld_d8) & 7;
                        const float qv = float((vp >> (jj * 2)) & 0x3u);
                        s_kv.vt[d_base + jj][r] = f32_to_bf16((qv * sr + zp) * __half2float(sc_h[jj]));
                    }
                } else {
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(v_pk + g * L.v_row_bytes)[ld_d8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int jj = (j + ld_d8) & 7;
                        const float qv = float((vp >> (jj * 4)) & 0xFu);
                        s_kv.vt[d_base + jj][r] = f32_to_bf16((qv * sr + zp) * __half2float(sc_h[jj]));
                    }
                }
            }
        } else {
            const __nv_bfloat16* v_buf = is_sink ? v_sink : v_tail;
            const int ring_mask = is_sink ? 127 : 255;
#pragma unroll 1
            for (int pass = 0; pass < LD_PASSES; ++pass) {
                const int r = pass * LD_ROWS + ld_r0;
                const int pos_k = k0 + min(r, k_cnt - 1);
                const int slot = pos_k & ring_mask;
                const uint4* v8 = reinterpret_cast<const uint4*>(v_buf + static_cast<size_t>(slot) * kv_stride + kvh * D);
                const uint4 vv = v8[ld_d8];
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jj = (j + ld_d8) & 7;
                    s_kv.vt[d_base + jj][r] = vb[jj];
                }
            }
        }
        __syncthreads();

        // 6. O^T += V^T @ P^T via WMMA
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            const fa_bf16x16_t p_frag = fa_ld_bf16x16(&s_p[q_local][kt * 16]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const fa_bf16x16_t v_frag = fa_ld_bf16x16(&s_kv.vt[d * 16 + l16][kt * 16]);
                o_acc[d] = fa_wmma_16x16x16(v_frag, p_frag, o_acc[d]);
            }
        }
        __syncthreads();
    }

    // 7. Normalize with sink logit -> reuse s_q[BQ][136] -> inverse FWHT -> store out
    if (q_valid) {
        const float sink_logit = bf16_to_f32(sinks[static_cast<size_t>(q_tok) * num_q_heads + qh]);
        const float m_final = fmaxf(m_row, sink_logit);
        const float o_sc = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_final);
        const float l_final = l_row * o_sc + expf(sink_logit - m_final);
        const float inv_l = (l_final > 0.0f) ? (o_sc / l_final) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_q[q_local][d * 16 + 2 * i + hi] = f32_to_bf16(o_acc[d][i] * inv_l);
            }
        }
    }
    __syncthreads();

    for (int r = warp; r < q_cnt; r += BQ_WARPS) {
        float orot[4] = {
            bf16_to_f32(s_q[r][lane * 4 + 0]), bf16_to_f32(s_q[r][lane * 4 + 1]),
            bf16_to_f32(s_q[r][lane * 4 + 2]), bf16_to_f32(s_q[r][lane * 4 + 3])
        };
        kvarn::fwht_warp<D>(orot, lane);
        __nv_bfloat16* o_ptr = out + (static_cast<size_t>(q_blk + r) * num_q_heads + qh) * D + lane * 4;
        st_f32x4_as_bf16(o_ptr, make_float4(orot[0], orot[1], orot[2], orot[3]));
    }
}
#endif

} // namespace

void launch_kv_cache_write_kvarn(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_sink,
    __nv_bfloat16* v_sink,
    __nv_bfloat16* k_tail,
    __nv_bfloat16* v_tail,
    uint8_t* kvarn_tiles,
    float* rot_scratch,
    int max_batch_tiles,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos,
    int pp_scale_override,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap)
{
    const bool use_pp_scale = kvarn::kvarn_pp_scale_enabled(pp_scale_override);
    if (num_tokens <= 0 || mode == kvarn::KVarNMode::OFF) return;
    const int kv_stride = num_kv_heads * 128;
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(128, 4, v_bits);
    const size_t tile_stride = static_cast<size_t>(num_kv_heads) * L.tile_bytes;

    // Graph-capturable multi-slot batch decode path (1 token per slot m in [0..num_tokens-1])
    if (d_batch_slot_ids != nullptr && d_batch_pos != nullptr) {
        const int eff_cap = (slot_kv_cap > 0) ? slot_kv_cap : cache_slots;
        dim3 g_wr(num_tokens, num_kv_heads);
        kvarn_write_batch_rot_kernel<<<g_wr, 32, 0, stream>>>(
            k_new, v_new, k_sink, v_sink, k_tail, v_tail,
            d_batch_slot_ids, d_batch_pos, num_kv_heads, eff_cap);
        dim3 g_fl(num_tokens, num_kv_heads);
        if (v_bits == 2) {
            kvarn_flush_tail_if_full_batch_kernel<2><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles,
                d_batch_slot_ids, d_batch_pos, num_kv_heads, eff_cap, use_pp_scale);
        } else {
            kvarn_flush_tail_if_full_batch_kernel<4><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles,
                d_batch_slot_ids, d_batch_pos, num_kv_heads, eff_cap, use_pp_scale);
        }
        return;
    }

    // Graph-capturable decode / verify path (d_pos != nullptr, num_tokens <= 8)
    if (d_pos != nullptr) {
        dim3 g_wr(num_tokens, num_kv_heads);
        kvarn_write_dpos_rot_kernel<<<g_wr, 32, 0, stream>>>(
            k_new, v_new, k_sink, v_sink, k_tail, v_tail, d_pos, num_kv_heads, cache_slots);
        dim3 g_fl(1, num_kv_heads);
        if (v_bits == 2) {
            kvarn_flush_tail_if_full_dpos_kernel<2><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_pos, num_tokens, num_kv_heads, cache_slots, use_pp_scale);
        } else {
            kvarn_flush_tail_if_full_dpos_kernel<4><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_pos, num_tokens, num_kv_heads, cache_slots, use_pp_scale);
        }
        return;
    }

    // Host-known prefill path: process tokens in [start_pos, end_pos)
    int pos = start_pos;
    int rem = num_tokens;
    int src_off = 0;

    // 1. Tokens in sink tile 0 ([0..127]) -> Hadamard-rotated BF16
    if (pos < 128 && rem > 0) {
        const int cnt = std::min(rem, 128 - pos);
        dim3 g_wr(cnt, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_sink, v_sink, pos, 127, num_kv_heads);
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
    }

    // 2. Finish any pre-existing partial tile in rotated 256-slot tail ring
    if (rem > 0 && (pos & 127) != 0) {
        const int slot = pos & 127;
        const int cnt  = std::min(rem, 128 - slot);
        dim3 g_wr(cnt, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255, num_kv_heads);
        const int tile_id = pos >> 7;
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
        if ((pos & 127) == 0 && (tile_id * 128) < cache_slots) {
            const int half_off = (tile_id & 1) * 128;
            dim3 grid(1, num_kv_heads);
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale);
            }
        }
    }

    // 3. Batch-quantize all full 128-token tiles directly from unrotated k_new/v_new
    const int max_tiles = cache_slots >> 7;
    while (rem >= 128) {
        const int avail_tiles = rem >> 7;
        const int batch_tiles = std::min(avail_tiles, std::max(1, max_batch_tiles));
        const int tile_id = pos >> 7;
        const int safe_tiles = (tile_id >= 0 && tile_id < max_tiles)
            ? std::min(batch_tiles, max_tiles - tile_id) : 0;
        if (safe_tiles > 0) {
            dim3 grid(safe_tiles, num_kv_heads);
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale);
            }
        }
        const int cnt = batch_tiles * 128;
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
    }

    // 4. Write trailing partial tokens (< 128) into rotated 256-slot tail ring
    if (rem > 0) {
        dim3 g_wr(rem, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255, num_kv_heads);
    }
}

static inline bool inkling2_kvarn_hoist_wht_enabled(int override_val = -1) {
    if (override_val >= 0) return override_val != 0;
    static const bool enabled = []() {
        const char* env = std::getenv("NEFON_INK2_KVARN_HOIST_WHT");
        return !(env != nullptr && env[0] == '0');
    }();
    return enabled;
}

void launch_inkling2_kvarn_sparse_select_tiles(
    const __nv_bfloat16* q,
    const uint8_t* kvarn_tiles,
    const float* kv_logit_bias,
    int32_t* out_tiles,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_q_heads,
    int num_kv_heads,
    int v_bits,
    cudaStream_t stream,
    const Ink2SparseSelectOptions* opts)
{
    if (num_kv_heads <= 0 || out_tiles == nullptr) return;
    static const Ink2SparseSelectOptions env_def = ink2_sparse_env_options(16);
    const Ink2SparseSelectOptions o = opts ? *opts : env_def;
    const int eff_min_k = (o.min_k > 0) ? o.min_k : 16;
    if (v_bits == 2) {
        inkling2_kvarn_sparse_select_tiles_kernel<2><<<num_kv_heads, 256, 0, stream>>>(
            q, kvarn_tiles, kv_logit_bias, out_tiles,
            num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads,
            o.enable_wavefront ? 1 : 0, o.wavefront_tau,
            o.enable_adaptive_k ? 1 : 0, eff_min_k);
    } else {
        inkling2_kvarn_sparse_select_tiles_kernel<4><<<num_kv_heads, 256, 0, stream>>>(
            q, kvarn_tiles, kv_logit_bias, out_tiles,
            num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads,
            o.enable_wavefront ? 1 : 0, o.wavefront_tau,
            o.enable_adaptive_k ? 1 : 0, eff_min_k);
    }
}

void launch_inkling2_attention_kvarn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_sink,
    const __nv_bfloat16* v_sink,
    const __nv_bfloat16* k_tail,
    const __nv_bfloat16* v_tail,
    const uint8_t* kvarn_tiles,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias,
    int max_splits,
    int32_t* sparse_tile_scratch,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int hoist_wht_override)
{
    (void)cache_slots;
    if (num_tokens <= 0 || mode == kvarn::KVarNMode::OFF) return;
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_pos != nullptr);

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (!is_batch && num_tokens >= 16 && d_pos == nullptr) {
        static const bool sparse_kvarn_prefill_en = (std::getenv("NEFON_NO_KVARN_SPARSE_PREFILL") == nullptr);
        const bool use_sp = sparse_kvarn_prefill_en && (sparse_tile_scratch != nullptr) &&
                            (start_pos + num_tokens > 12288);
        if (num_tokens >= 128) {
            dim3 grid(num_q_heads, (num_tokens + 127) / 128);
            if (use_sp) {
                if (v_bits == 2) {
                    inkling2_flash_attn_wmma_kvarn_d128_kernel<2, 8, true><<<grid, 256, 0, stream>>>(
                        q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                        num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
                } else {
                    inkling2_flash_attn_wmma_kvarn_d128_kernel<4, 8, true><<<grid, 256, 0, stream>>>(
                        q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                        num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
                }
            } else {
                if (v_bits == 2) {
                    inkling2_flash_attn_wmma_kvarn_d128_kernel<2, 8, false><<<grid, 256, 0, stream>>>(
                        q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                        num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
                } else {
                    inkling2_flash_attn_wmma_kvarn_d128_kernel<4, 8, false><<<grid, 256, 0, stream>>>(
                        q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                        num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
                }
            }
        } else {
            dim3 grid(num_q_heads, (num_tokens + 63) / 64);
            if (v_bits == 2) {
                inkling2_flash_attn_wmma_kvarn_d128_kernel<2, 4, false><<<grid, 128, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                    num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
            } else {
                inkling2_flash_attn_wmma_kvarn_d128_kernel<4, 4, false><<<grid, 128, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                    num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
            }
        }
        return;
    }
#endif

    if (num_tokens <= 16 && gqa >= 1 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        const int S = (max_splits > 0) ? max_splits : 8;
        const bool hoist_wht = inkling2_kvarn_hoist_wht_enabled(hoist_wht_override);
        dim3 grid(num_kv_heads, S, num_tokens);
        const int block_threads = gqa * 32;
        if (!is_batch && sparse_tile_scratch != nullptr) {
            launch_inkling2_kvarn_sparse_select_tiles(
                q, kvarn_tiles, kv_logit_bias, sparse_tile_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, v_bits, stream, nullptr);
        }
        const int32_t* eff_sparse = is_batch ? nullptr : sparse_tile_scratch;
        const float* eff_kbias = is_batch ? nullptr : kv_logit_bias;
        if (hoist_wht) {
            if (v_bits == 2) {
                inkling2_attention_d128_kvarn_split_kernel<2, true><<<grid, block_threads, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                    num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, eff_kbias,
                    eff_sparse, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
            } else {
                inkling2_attention_d128_kvarn_split_kernel<4, true><<<grid, block_threads, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                    num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, eff_kbias,
                    eff_sparse, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
            }
            dim3 gr(num_q_heads, num_tokens);
            inkling2_attention_d128_gqa_reduce_kernel<true><<<gr, 32, 0, stream>>>(
                split_scratch, sinks, out, num_q_heads, S);
        } else {
            if (v_bits == 2) {
                inkling2_attention_d128_kvarn_split_kernel<2, false><<<grid, block_threads, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                    num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, eff_kbias,
                    eff_sparse, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
            } else {
                inkling2_attention_d128_kvarn_split_kernel<4, false><<<grid, block_threads, 0, stream>>>(
                    q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                    num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, eff_kbias,
                    eff_sparse, d_batch_slot_ids, d_batch_pos, slot_kv_cap);
            }
            dim3 gr(num_q_heads, num_tokens);
            inkling2_attention_d128_gqa_reduce_kernel<false><<<gr, 32, 0, stream>>>(
                split_scratch, sinks, out, num_q_heads, S);
        }
        return;
    }

    dim3 grid(num_q_heads, num_tokens);
    if (v_bits == 2) {
        inkling2_attention_d128_kvarn_prefill_kernel<2><<<grid, 32, 0, stream>>>(
            q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
            start_pos, num_tokens, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
    } else {
        inkling2_attention_d128_kvarn_prefill_kernel<4><<<grid, 32, 0, stream>>>(
            q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
            start_pos, num_tokens, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
    }
}

// ============================================================================
// High-Occupancy / Fused Decode & Prefill Kernels (Step 4)
// ============================================================================
namespace {

// 1. Fused BlockAttnRes (BF16 block_states + FP32 partial) + RMSNorm -> BF16 (1 or 3 queries)
template <int BLOCK_THREADS, int MAX_Q>
__global__ void block_attn_res_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_states,
    const float* __restrict__ partial,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w0,
    const __nv_bfloat16* __restrict__ norm_w1,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps)
{
    constexpr int MAX_S = 8;
    extern __shared__ float s_y[]; // [num_queries * hidden_size]
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float weights_qs[MAX_Q][MAX_S];

    const int t = blockIdx.x;
    const int num_states = num_blocks + 1;
    const float scale = rsqrtf(float(hidden_size));
    const int h4 = hidden_size >> 2;

    for (int s = 0; s < num_states; ++s) {
        const bool is_blk = (s < num_blocks);
        const __nv_bfloat16* b_src = is_blk ? (block_states + ((size_t)s * num_tokens + t) * hidden_size) : nullptr;
        const float* p_src = is_blk ? nullptr : (partial + (size_t)t * hidden_size);
        float sq = 0.0f;
        float dots[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dots[q] = 0.0f;

        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 v = is_blk ? ld_bf16x4_as_f32(b_src + i * 4)
                                    : reinterpret_cast<const float4*>(p_src)[i];
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * hidden_size)[i];
                    dots[q] += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
                }
            }
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        if (threadIdx.x == 0) inv_rms_s[s] = ir;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                const float total = block_sum<BLOCK_THREADS>(dots[q], smem);
                if (threadIdx.x == 0) weights_qs[q][s] = total * ir * scale;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < num_queries; ++q) {
            float m = -FLT_MAX;
            for (int s = 0; s < num_states; ++s) {
                if (weights_qs[q][s] > m) m = weights_qs[q][s];
            }
            float denom = 0.0f;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] = __expf(weights_qs[q][s] - m);
                denom += weights_qs[q][s];
            }
            const float inv_denom = 1.0f / denom;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] *= inv_denom;
            }
        }
    }
    __syncthreads();

    float sq_q[MAX_Q];
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) sq_q[q] = 0.0f;

    for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
        float4 acc[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int s = 0; s < num_states; ++s) {
            const bool is_blk = (s < num_blocks);
            const float4 v = is_blk
                ? ld_bf16x4_as_f32(block_states + ((size_t)s * num_tokens + t) * hidden_size + i * 4)
                : reinterpret_cast<const float4*>(partial + (size_t)t * hidden_size)[i];
            const float ir = inv_rms_s[s];
            const float vx = v.x * ir, vy = v.y * ir, vz = v.z * ir, vw = v.w * ir;
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    const float w = weights_qs[q][s];
                    acc[q].x += w * vx;
                    acc[q].y += w * vy;
                    acc[q].z += w * vz;
                    acc[q].w += w * vw;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                reinterpret_cast<float4*>(s_y + (size_t)q * hidden_size)[i] = acc[q];
                sq_q[q] += acc[q].x * acc[q].x + acc[q].y * acc[q].y +
                           acc[q].z * acc[q].z + acc[q].w * acc[q].w;
            }
        }
    }

    const __nv_bfloat16* nw_arr[3] = {norm_w0, norm_w1, norm_w2};
    __nv_bfloat16* out_arr[3] = {out0, out1, out2};
#pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
        if (q < num_queries) {
            const float sum_sq = block_sum<BLOCK_THREADS>(sq_q[q], smem);
            const float inv_rms = rsqrtf(sum_sq / float(hidden_size) + eps);
            const __nv_bfloat16* nw = nw_arr[q];
            __nv_bfloat16* dst = out_arr[q] + (size_t)t * hidden_size;
            const float4* sy4 = reinterpret_cast<const float4*>(s_y + (size_t)q * hidden_size);
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 v = sy4[i];
                const float4 w = ld_bf16x4_as_f32(nw + i * 4);
                st_f32x4_as_bf16(dst + i * 4,
                                 make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                             v.z * inv_rms * w.z, v.w * inv_rms * w.w));
            }
        }
    }
}

// 2. Fused Q+K+V Q4 GEMM for small M (1 <= M <= 8, K % 32 == 0)
__global__ void __launch_bounds__(128) gemm_q4_qkv_m1_kernel(
    const __nv_bfloat16* __restrict__ Aq,
    const __nv_bfloat16* __restrict__ Ak,
    const __nv_bfloat16* __restrict__ Av,
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv,
    __nv_bfloat16* __restrict__ Cq,
    __nv_bfloat16* __restrict__ Ck,
    __nv_bfloat16* __restrict__ Cv,
    int Nq, int Nkv, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    const int total_n = Nq + 2 * Nkv;
    if (g_row >= total_n) return;

    const __nv_bfloat16* A;
    const uint8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int row;
    if (g_row < Nq) {
        A = Aq; W = Wq; S = Sq; C = Cq; row = g_row;
    } else if (g_row < Nq + Nkv) {
        A = Ak; W = Wk; S = Sk; C = Ck; row = g_row - Nq;
    } else {
        A = Av; W = Wv; S = Sv; C = Cv; row = g_row - Nq - Nkv;
    }

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = S + (size_t)row * K32;
    const uint4* x8 = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int blk = lane; blk < K32; blk += 32) {
        acc += q4_dot32_bf16(
            w32[blk], bf16_to_f32(sc_row[blk]),
            x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
    }
    const float v = warp_sum(acc);
    if (lane == 0) C[row] = f32_to_bf16(v);
}

__global__ void __launch_bounds__(128) gemm_q4_qkv_small_m_kernel(
    const __nv_bfloat16* __restrict__ Aq,
    const __nv_bfloat16* __restrict__ Ak,
    const __nv_bfloat16* __restrict__ Av,
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ Sq,
    const uint8_t* __restrict__ Wk, const __nv_bfloat16* __restrict__ Sk,
    const uint8_t* __restrict__ Wv, const __nv_bfloat16* __restrict__ Sv,
    __nv_bfloat16* __restrict__ Cq,
    __nv_bfloat16* __restrict__ Ck,
    __nv_bfloat16* __restrict__ Cv,
    int M, int Nq, int Nkv, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    const int total_n = Nq + 2 * Nkv;
    if (g_row >= total_n) return;

    const __nv_bfloat16* A;
    const uint8_t* W;
    const __nv_bfloat16* S;
    __nv_bfloat16* C;
    int row, N;
    if (g_row < Nq) {
        A = Aq; W = Wq; S = Sq; C = Cq; row = g_row; N = Nq;
    } else if (g_row < Nq + Nkv) {
        A = Ak; W = Wk; S = Sk; C = Ck; row = g_row - Nq; N = Nkv;
    } else {
        A = Av; W = Wv; S = Sv; C = Cv; row = g_row - Nq - Nkv; N = Nkv;
    }

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = S + (size_t)row * K32;
    float acc[16] = {};

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const float sc = bf16_to_f32(sc_row[blk]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
            acc[m] += q4_dot32_bf16(
                wv, sc,
                x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) C[(size_t)m * N + row] = f32_to_bf16(v);
    }
}

// 3. Fused M=1 SWA ShortConv + L2Clip(K) / RMSNorm(V) + KV Ring Write
// Grid: (num_kv_heads, 2), Block: 128 (1 thread per head_dim d in 0..127)
__global__ void __launch_bounds__(128) sconv_kv_write_m1_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    float* __restrict__ k_conv_state,
    float* __restrict__ v_conv_state,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int c    = h * 128 + d;
    const int pos  = d_pos ? *d_pos : start_pos;
    const int slot = pos % cache_slots;

    const __nv_bfloat16* x_in = is_v ? v_in : k_in;
    const float* w = is_v ? v_sconv_w : k_sconv_w;
    float* state   = is_v ? v_conv_state : k_conv_state;
    __nv_bfloat16* cache = is_v ? v_cache : k_cache;

    const float cur = bf16_to_f32(x_in[c]);
    const float s0 = state[c * 3 + 0];
    const float s1 = state[c * 3 + 1];
    const float s2 = state[c * 3 + 2];
    const float conv = w[c * 4 + 0] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * cur;
    state[c * 3 + 0] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = cur;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    // Exact BF16 round-trip to match separate sconv -> l2_clip / v_norm
    const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    const float sum_sq = block_sum<128>(val * val, smem);

    __nv_bfloat16 out_v;
    if (!is_v) {
        float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        out_v = f32_to_bf16(val * clip);
    } else {
        const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
        out_v = f32_to_bf16(val * inv_rms);
    }
    cache[((size_t)slot * num_kv_heads + h) * 128 + d] = out_v;
}

// 3b. Fused Small-M (2 <= M <= 16) SWA ShortConv + L2Clip(K) / RMSNorm(V) + KV Ring Write
// Replaces 5 launches/layer with 1 launch across all 40 SWA layers (-160 launches/verify step!).
__global__ void __launch_bounds__(128) sconv_kv_write_small_m_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    float* __restrict__ k_conv_state,
    float* __restrict__ v_conv_state,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    const int32_t* __restrict__ d_branch_b_spec = nullptr)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int d    = threadIdx.x;
    const int channels = num_kv_heads * 128;
    const int c    = h * 128 + d;
    const int base_pos = d_pos ? *d_pos : start_pos;
    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    const __nv_bfloat16* x_in = is_v ? v_in : k_in;
    const float* w = is_v ? v_sconv_w : k_sconv_w;
    float* state   = is_v ? v_conv_state : k_conv_state;
    float* hist    = is_v ? v_conv_hist : k_conv_hist;
    __nv_bfloat16* cache = is_v ? v_cache : k_cache;

    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float fk0 = s0, fk1 = s1, fk2 = s2;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    for (int t = 0; t < num_tokens; ++t) {
        if (branch_b > 0 && t == branch_b) {
            s0 = fk0; s1 = fk1; s2 = fk2;
        }
        const float cur = bf16_to_f32(x_in[(size_t)t * channels + c]);
        if (hist) hist[(size_t)t * channels + c] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (branch_b > 0 && t == fork_d) {
            fk0 = s0; fk1 = s1; fk2 = s2;
        }

        const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
        const float sum_sq = block_sum<128>(val * val, smem);
        __nv_bfloat16 out_v;
        if (!is_v) {
            float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            out_v = f32_to_bf16(val * clip);
        } else {
            const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
            out_v = f32_to_bf16(val * inv_rms);
        }
        const int slot = (base_pos + t) % cache_slots;
        cache[((size_t)slot * num_kv_heads + h) * 128 + d] = out_v;
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// 4. Fused Static ShortConv + Residual Add (FP32)
__global__ void sconv_static_add_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    float* __restrict__ hist_out,
    int num_tokens,
    int channels,
    const int32_t* __restrict__ d_branch_b_spec = nullptr)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float fk0 = s0, fk1 = s1, fk2 = s2;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    for (int t = 0; t < num_tokens; ++t) {
        if (branch_b > 0 && t == branch_b) {
            s0 = fk0; s1 = fk1; s2 = fk2;
        }
        const size_t idx = (size_t)t * channels + c;
        const float cur = bf16_to_f32(x[idx]);
        if (hist_out) hist_out[idx] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        const float sc_bf16 = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
        out_f32[idx] = residual_f32[idx] + sc_bf16;
        s0 = s1; s1 = s2; s2 = cur;
        if (branch_b > 0 && t == fork_d) {
            fk0 = s0; fk1 = s1; fk2 = s2;
        }
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

__global__ void sconv_static_parallel_add_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ state,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= num_tokens) return;

    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    const float x3 = (t >= 3) ? bf16_to_f32(x[(size_t)(t - 3) * channels + c]) : state[c * 3 + t];
    const float x2 = (t >= 2) ? bf16_to_f32(x[(size_t)(t - 2) * channels + c]) : state[c * 3 + t + 1];
    const float x1 = (t >= 1) ? bf16_to_f32(x[(size_t)(t - 1) * channels + c]) : state[c * 3 + 2];
    const size_t idx = (size_t)t * channels + c;
    const float cur = bf16_to_f32(x[idx]);
    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float conv = w0 * x3 + w1 * x2 + w2 * x1 + w3 * cur;
    const float sc_bf16 = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    out_f32[idx] = residual_f32[idx] + sc_bf16;
}

// 5. Fused M=1 L2Clip(d_rel<=32) + Relative Position Logits
// Grid: ((rel_extent + 255) / 256, num_q_heads), Block: 256
__global__ void __launch_bounds__(256) rel_l2clip_logits_m1_bf16_kernel(
    const __nv_bfloat16* __restrict__ rel_st,
    const __nv_bfloat16* __restrict__ rel_l2_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ rel_log_out,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor)
{
    __shared__ float s_st[32];
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 32) {
        float v = 0.0f;
        if (tid < d_rel) {
            v = bf16_to_f32(rel_st[(size_t)qh * d_rel + tid]);
            if (rel_l2_scale) v *= bf16_to_f32(rel_l2_scale[(size_t)qh * d_rel + tid]);
        }
        const float sum_sq = warp_sum(v * v);
        float clip = threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        float tau = 1.0f;
        if (log_scaling) {
            const int base_pos = d_pos ? *d_pos : start_pos;
            const float ratio = float(base_pos + 1) / log_n_floor;
            if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
        }
        if (tid < d_rel) {
            const float clipped = bf16_to_f32(f32_to_bf16(v * clip));
            s_st[tid] = bf16_to_f32(f32_to_bf16(clipped * tau));
        }
    }
    __syncthreads();

    const int e = blockIdx.x * 256 + tid;
    if (e >= rel_extent) return;
    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) {
        acc += s_st[r] * bf16_to_f32(rel_proj[(size_t)r * rel_extent + e]);
    }
    rel_log_out[(size_t)qh * rel_extent + e] = f32_to_bf16(acc);
}

__global__ void __launch_bounds__(256) rel_l2clip_logits_small_m_bf16_kernel(
    const __nv_bfloat16* __restrict__ rel_st,
    const __nv_bfloat16* __restrict__ rel_l2_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ rel_log_out,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor,
    const int32_t* __restrict__ d_branch_b_spec = nullptr,
    const int32_t* __restrict__ d_batch_pos = nullptr)
{
    __shared__ float s_st[32];
    const int row = blockIdx.y; // t * num_q_heads + qh
    const int t   = row / num_q_heads;
    const int qh  = row - t * num_q_heads;
    const int tid = threadIdx.x;
    if (tid < 32) {
        float v = 0.0f;
        if (tid < d_rel) {
            v = bf16_to_f32(rel_st[(size_t)row * d_rel + tid]);
            if (rel_l2_scale) v *= bf16_to_f32(rel_l2_scale[(size_t)qh * d_rel + tid]);
        }
        const float sum_sq = warp_sum(v * v);
        float clip = threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        float tau = 1.0f;
        if (log_scaling) {
            const int eff_pos = d_batch_pos ? d_batch_pos[t] : [&]() {
                const int base_pos = d_pos ? *d_pos : start_pos;
                const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
                const int branch_b = bspec & 0xFF;
                const int fork_d   = (bspec >> 8) & 0xFF;
                const int log_t    = (branch_b > 0 && t >= branch_b) ? (fork_d + 1 + (t - branch_b)) : t;
                return base_pos + log_t;
            }();
            const float ratio = float(eff_pos + 1) / log_n_floor;
            if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
        }
        if (tid < d_rel) {
            const float clipped = bf16_to_f32(f32_to_bf16(v * clip));
            s_st[tid] = bf16_to_f32(f32_to_bf16(clipped * tau));
        }
    }
    __syncthreads();

    const int e = blockIdx.x * 256 + tid;
    if (e >= rel_extent) return;
    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) {
        acc += s_st[r] * bf16_to_f32(rel_proj[(size_t)r * rel_extent + e]);
    }
    rel_log_out[(size_t)row * rel_extent + e] = f32_to_bf16(acc);
}

// 6. Batched M=1 MessageGate + RMSNorm (supports 1 or 3 controllers in parallel, BF16 or per-row INT8 weights)
struct MgM1Pack3 {
    const float* h[3];
    const __nv_bfloat16* m[3];
    const __nv_bfloat16* dw[3];
    const __nv_bfloat16* fw[3];
    const __nv_bfloat16* gw[3];
    const __nv_bfloat16* nw[3];
    __nv_bfloat16* out[3];
};

struct MgM1I8Pack3 {
    const float* h[3];
    const __nv_bfloat16* m[3];
    const int8_t* dw_i8[3];
    const float*  dw_sc[3];
    const int8_t* fw_i8[3];
    const float*  fw_sc[3];
    const int8_t* gw_i8[3];
    const float*  gw_sc[3];
    const __nv_bfloat16* nw[3];
    __nv_bfloat16* out[3];
};

__global__ void __launch_bounds__(256) quantize_bf16_to_i8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scales,
    int rows,
    int cols)
{
    __shared__ float s_max[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* s_row = src + (size_t)row * cols;
    int8_t* d_row = dst + (size_t)row * cols;

    float amax = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float av = fabsf(bf16_to_f32(s_row[c]));
        if (av > amax) amax = av;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (other > amax) amax = other;
    }
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, bm, off);
            if (other > bm) bm = other;
        }
        if (lane == 0) s_max[0] = bm;
    }
    __syncthreads();
    const float row_amax = s_max[0];
    const float sc  = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) scales[row] = sc;
    for (int c = tid; c < cols; c += 256) {
        int q = __float2int_rn(bf16_to_f32(s_row[c]) * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        d_row[c] = static_cast<int8_t>(q);
    }
}

// Fused M=1 BlockAttnRes + MessageGate prep: 1 CTA per gate (gridDim.x = num_gates = 1 or 3),
// 9.2 KiB LDS per CTA, full 3-CTA parallelism for QKV, eliminates separate block_attn_res launch + h DRAM roundtrip.
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) block_attn_res_mg_prep_m1_kernel(
    const __nv_bfloat16* __restrict__ block_states,
    const float* __restrict__ partial,
    const float* __restrict__ queries,
    int num_queries,
    float* __restrict__ h_out_buf,          // [num_queries, H]
    const __nv_bfloat16* __restrict__ m0,
    const __nv_bfloat16* __restrict__ m1,
    const __nv_bfloat16* __restrict__ m2,
    __nv_bfloat16* __restrict__ concat_all, // [num_gates, 2 * H]
    int num_blocks,
    int hidden_size,
    float eps)
{
    constexpr int MAX_S = 16;
    extern __shared__ float s_h[]; // [hidden_size]
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float w_eff_s[MAX_S];

    const int g = blockIdx.x;
    const int q = (num_queries == 1) ? 0 : g;
    const float* q_ptr = queries + (size_t)q * hidden_size;
    const __nv_bfloat16* m_row = (g == 0) ? m0 : ((g == 1) ? m1 : m2);

    const int num_states = num_blocks + 1;
    const float scale = rsqrtf(float(hidden_size));
    const int h4 = hidden_size >> 2;

    for (int s = 0; s < num_states; ++s) {
        const bool is_blk = (s < num_blocks);
        const __nv_bfloat16* b_src = is_blk ? (block_states + (size_t)s * hidden_size) : nullptr;
        float sq = 0.0f;
        float dot = 0.0f;

        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 v = is_blk ? ld_bf16x4_as_f32(b_src + i * 4)
                                    : reinterpret_cast<const float4*>(partial)[i];
            const float4 qv = reinterpret_cast<const float4*>(q_ptr)[i];
            sq  += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            dot += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        const float total = block_sum<BLOCK_THREADS>(dot, smem);
        if (threadIdx.x == 0) {
            inv_rms_s[s] = ir;
            w_eff_s[s]   = total * ir * scale;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mx = -FLT_MAX;
        for (int s = 0; s < num_states; ++s) {
            if (w_eff_s[s] > mx) mx = w_eff_s[s];
        }
        float denom = 0.0f;
        for (int s = 0; s < num_states; ++s) {
            w_eff_s[s] = expf(w_eff_s[s] - mx);
            denom += w_eff_s[s];
        }
        const float inv_denom = 1.0f / denom;
        for (int s = 0; s < num_states; ++s) {
            // Fold inv_rms_s[s] directly into effective weight (matches block_attn_res_bf16_states_kernel).
            w_eff_s[s] = (w_eff_s[s] * inv_denom) * inv_rms_s[s];
        }
    }
    __syncthreads();

    const bool write_h = (num_queries > 1) || (g == 0);
    float4* h_dst4 = reinterpret_cast<float4*>(h_out_buf + (size_t)q * hidden_size);
    float4* sh4    = reinterpret_cast<float4*>(s_h);
    float sq_h = 0.0f, sq_m = 0.0f;

    for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < num_states; ++s) {
            const bool is_blk = (s < num_blocks);
            const float4 v = is_blk ? ld_bf16x4_as_f32(block_states + (size_t)s * hidden_size + i * 4)
                                    : reinterpret_cast<const float4*>(partial)[i];
            const float w = w_eff_s[s];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        if (write_h) h_dst4[i] = acc;
        sh4[i] = acc;
        sq_h += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;

        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
    }

    const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
    const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
    __nv_bfloat16* out_row = concat_all + (size_t)g * (2 * hidden_size);
    for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
        const float4 vh = sh4[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        st_f32x4_as_bf16(out_row + i * 4,
                         make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
        st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                         make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
    }
}

__global__ void __launch_bounds__(128) mg_down_multi_m1_i8_kernel(
    MgM1I8Pack3 pk,
    const __nv_bfloat16* __restrict__ concat_all, // [num_gates, 2 * H]
    float* __restrict__ z_all,                    // [num_gates, R]
    float* __restrict__ sq_all,                   // [num_gates]
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_w[4];
    const int row  = blockIdx.x;
    const int g    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (row == 0 && tid == 0) sq_all[g] = 0.0f;

    const int K = 2 * hidden_size;
    const int k16 = K >> 4;
    const uint4* x8  = reinterpret_cast<const uint4*>(concat_all + (size_t)g * K);
    const uint4* w16 = reinterpret_cast<const uint4*>(pk.dw_i8[g] + (size_t)row * K);

    float acc = 0.0f;
    for (int i = tid; i < k16; i += 128) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const uint4 x0 = x8[i * 2 + 0];
        const uint4 x1 = x8[i * 2 + 1];
        const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
        const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(float(wb[j]),     bf16_to_f32(xb0[j]), acc);
            acc = fmaf(float(wb[j + 8]), bf16_to_f32(xb1[j]), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        z_all[(size_t)g * gate_rank + row] = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * pk.dw_sc[g][row];
    }
}

// Atomic-free INT8 mg_apply: 4 lanes/row x 32 rows/CTA (R <= 64, R % 16 == 0), 2x less DRAM than BF16.
__global__ void __launch_bounds__(128) mg_apply_multi_m1_i8_kernel(
    MgM1I8Pack3 pk,
    const float* __restrict__ z_all,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_z[64];
    const int tid = threadIdx.x;
    const int g   = blockIdx.y;
    if (tid < gate_rank) s_z[tid] = z_all[(size_t)g * gate_rank + tid];
    __syncthreads();

    const int grp    = tid >> 2; // 0..31 (32 rows per 128-thread block)
    const int g_lane = tid & 3;  // 0..3  (4 lanes x 16 INT8s = 64 = R)
    const int row    = blockIdx.x * 32 + grp;
    if (row < hidden_size) {
        const int r16 = gate_rank >> 4;
        float f_acc = 0.0f, g_acc = 0.0f;
        if (g_lane < r16) {
            const float* zp = s_z + g_lane * 16;
            const uint4 fwv = reinterpret_cast<const uint4*>(pk.fw_i8[g] + (size_t)row * gate_rank)[g_lane];
            const uint4 gwv = reinterpret_cast<const uint4*>(pk.gw_i8[g] + (size_t)row * gate_rank)[g_lane];
            const int8_t* fwb = reinterpret_cast<const int8_t*>(&fwv);
            const int8_t* gwb = reinterpret_cast<const int8_t*>(&gwv);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float zv = zp[j];
                f_acc = fmaf(zv, float(fwb[j]), f_acc);
                g_acc = fmaf(zv, float(gwb[j]), g_acc);
            }
        }
#pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, off);
            g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, off);
        }
        if (g_lane == 0) {
            const float fa = f_acc * pk.fw_sc[g][row];
            const float ga = g_acc * pk.gw_sc[g][row];
            const float v = (1.0f - fast_tanhf(fa)) * pk.h[g][row] +
                            fast_tanhf(ga) * bf16_to_f32(pk.m[g][row]);
            pk.out[g][row] = f32_to_bf16(v);
        }
    }
}

// Small-M (2 <= M <= 8) Fused BlockAttnRes + Batched INT8/BF16 MessageGate + RMSNorm:
// Eliminates rocBLAS BF16->F32 fallback (144 calls/verify step!) and reads each weight matrix ONCE across all M tokens.
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) block_attn_res_mg_prep_small_m_kernel(
    const __nv_bfloat16* __restrict__ block_states, // [num_blocks, M, H]
    const float* __restrict__ partial,              // [M, H]
    const float* __restrict__ queries,              // [num_queries, H]
    int num_queries,
    int M,
    float* __restrict__ h_out_buf,                  // [num_queries, M, H]
    const __nv_bfloat16* __restrict__ m0,
    const __nv_bfloat16* __restrict__ m1,
    const __nv_bfloat16* __restrict__ m2,
    __nv_bfloat16* __restrict__ concat_all,         // [num_gates, M, 2 * H]
    int num_blocks,
    int hidden_size,
    float eps)
{
    constexpr int MAX_S = 16;
    extern __shared__ float s_h[]; // [hidden_size]
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float w_eff_s[MAX_S];

    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int q = (num_queries == 1) ? 0 : g;
    const float* q_ptr = queries + (size_t)q * hidden_size;
    const float* p_row = partial + (size_t)t * hidden_size;
    const __nv_bfloat16* m_base = (g == 0) ? m0 : ((g == 1) ? m1 : m2);
    const __nv_bfloat16* m_row  = m_base + (size_t)t * hidden_size;

    const int num_states = num_blocks + 1;
    const float scale = rsqrtf(float(hidden_size));
    const int h4 = hidden_size >> 2;

    for (int s = 0; s < num_states; ++s) {
        const bool is_blk = (s < num_blocks);
        const __nv_bfloat16* b_src = is_blk ? (block_states + ((size_t)s * M + t) * hidden_size) : nullptr;
        float sq = 0.0f;
        float dot = 0.0f;
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 v = is_blk ? ld_bf16x4_as_f32(b_src + i * 4)
                                    : reinterpret_cast<const float4*>(p_row)[i];
            const float4 qv = reinterpret_cast<const float4*>(q_ptr)[i];
            sq  += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            dot += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        const float total = block_sum<BLOCK_THREADS>(dot, smem);
        if (threadIdx.x == 0) {
            inv_rms_s[s] = ir;
            w_eff_s[s]   = total * ir * scale;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mx = -FLT_MAX;
        for (int s = 0; s < num_states; ++s) {
            if (w_eff_s[s] > mx) mx = w_eff_s[s];
        }
        float denom = 0.0f;
        for (int s = 0; s < num_states; ++s) {
            w_eff_s[s] = expf(w_eff_s[s] - mx);
            denom += w_eff_s[s];
        }
        const float inv_denom = 1.0f / denom;
        for (int s = 0; s < num_states; ++s) {
            w_eff_s[s] = (w_eff_s[s] * inv_denom) * inv_rms_s[s];
        }
    }
    __syncthreads();

    const bool write_h = (num_queries > 1) || (g == 0);
    float4* h_dst4 = reinterpret_cast<float4*>(h_out_buf + ((size_t)q * M + t) * hidden_size);
    float4* sh4    = reinterpret_cast<float4*>(s_h);
    float sq_h = 0.0f, sq_m = 0.0f;

    for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < num_states; ++s) {
            const bool is_blk = (s < num_blocks);
            const float4 v = is_blk ? ld_bf16x4_as_f32(block_states + ((size_t)s * M + t) * hidden_size + i * 4)
                                    : reinterpret_cast<const float4*>(p_row)[i];
            const float w = w_eff_s[s];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        if (write_h) h_dst4[i] = acc;
        sh4[i] = acc;
        sq_h += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;

        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
    }

    const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
    const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
    __nv_bfloat16* out_row = concat_all + ((size_t)g * M + t) * (2 * hidden_size);
    for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
        const float4 vh = sh4[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        st_f32x4_as_bf16(out_row + i * 4,
                         make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
        st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                         make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
    }
}

__global__ void __launch_bounds__(256) mg_prep_multi_small_m_kernel(
    MgM1Pack3 pk,
    __nv_bfloat16* __restrict__ concat_all, // [num_gates, M, 2 * H]
    int M,
    int hidden_size,
    float eps)
{
    __shared__ float smem[8];
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const float* h_row = pk.h[g] + (size_t)t * hidden_size;
    const __nv_bfloat16* m_row = pk.m[g] + (size_t)t * hidden_size;
    __nv_bfloat16* out_row = concat_all + ((size_t)g * M + t) * (2 * hidden_size);
    const int h4 = hidden_size >> 2;
    const float4* h4p = reinterpret_cast<const float4*>(h_row);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 vh = h4p[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
        sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
    }
    const float inv_h = rsqrtf(block_sum<256>(sq_h, smem) / float(hidden_size) + eps);
    const float inv_m = rsqrtf(block_sum<256>(sq_m, smem) / float(hidden_size) + eps);
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 vh = h4p[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        st_f32x4_as_bf16(out_row + i * 4,
                         make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
        st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                         make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
    }
}

__global__ void __launch_bounds__(128) mg_down_multi_small_m_i8_kernel(
    MgM1I8Pack3 pk,
    const __nv_bfloat16* __restrict__ concat_all, // [num_gates, M, 2 * H]
    float* __restrict__ z_all,                    // [num_gates, M, R]
    int M,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_w[4][16];
    const int row  = blockIdx.x;
    const int g    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int K   = 2 * hidden_size;
    const int k16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(pk.dw_i8[g] + (size_t)row * K);
    const __nv_bfloat16* x_base = concat_all + (size_t)g * M * K;

    float acc[16] = {};
    for (int i = tid; i < k16; i += 128) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = float(wb[j]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(x_base + (size_t)m * K);
            const uint4 x0 = x8[i * 2 + 0];
            const uint4 x1 = x8[i * 2 + 1];
            const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
            const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
            float a = acc[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a = fmaf(wf[j],     bf16_to_f32(xb0[j]), a);
                a = fmaf(wf[j + 8], bf16_to_f32(xb1[j]), a);
            }
            acc[m] = a;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float ws = warp_sum(acc[m]);
        if (lane == 0) s_w[warp][m] = ws;
    }
    __syncthreads();
    if (tid < M) {
        const float tot = (s_w[0][tid] + s_w[1][tid]) + (s_w[2][tid] + s_w[3][tid]);
        z_all[((size_t)g * M + tid) * gate_rank + row] = tot * pk.dw_sc[g][row];
    }
}

__global__ void __launch_bounds__(128) mg_down_multi_small_m_bf16_kernel(
    MgM1Pack3 pk,
    const __nv_bfloat16* __restrict__ concat_all, // [num_gates, M, 2 * H]
    float* __restrict__ z_all,                    // [num_gates, M, R]
    int M,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_w[4][16];
    const int row  = blockIdx.x;
    const int g    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int K  = 2 * hidden_size;
    const int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(pk.dw[g] + (size_t)row * K);
    const __nv_bfloat16* x_base = concat_all + (size_t)g * M * K;

    float acc[16] = {};
    for (int i = tid; i < k8; i += 128) {
        const uint4 wv = w8[i];
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(x_base + (size_t)m * K)[i];
            float a = acc[m];
            a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
            a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
            a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
            a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
            a = fmaf(__uint_as_float(xv.z << 16),         w4, a);
            a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
            a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
            a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float ws = warp_sum(acc[m]);
        if (lane == 0) s_w[warp][m] = ws;
    }
    __syncthreads();
    if (tid < M) {
        z_all[((size_t)g * M + tid) * gate_rank + row] =
            (s_w[0][tid] + s_w[1][tid]) + (s_w[2][tid] + s_w[3][tid]);
    }
}

__global__ void __launch_bounds__(128) mg_apply_multi_small_m_i8_kernel(
    MgM1I8Pack3 pk,
    const float* __restrict__ z_all, // [num_gates, M, R]
    int M,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_z[16][64];
    const int tid = threadIdx.x;
    const int g   = blockIdx.y;
    for (int idx = tid; idx < M * gate_rank; idx += 128) {
        const int m = idx / gate_rank;
        const int r = idx - m * gate_rank;
        s_z[m][r] = z_all[((size_t)g * M + m) * gate_rank + r];
    }
    __syncthreads();

    const int grp    = tid >> 2; // 0..31 (32 rows/CTA)
    const int g_lane = tid & 3;  // 0..3  (4 lanes x 16 INT8s = 64 = R)
    const int row    = blockIdx.x * 32 + grp;
    if (row < hidden_size) {
        const int r16 = gate_rank >> 4;
        float f_acc[16] = {};
        float g_acc[16] = {};
        if (g_lane < r16) {
            const uint4 fwv = reinterpret_cast<const uint4*>(pk.fw_i8[g] + (size_t)row * gate_rank)[g_lane];
            const uint4 gwv = reinterpret_cast<const uint4*>(pk.gw_i8[g] + (size_t)row * gate_rank)[g_lane];
            const int8_t* fwb = reinterpret_cast<const int8_t*>(&fwv);
            const int8_t* gwb = reinterpret_cast<const int8_t*>(&gwv);
            float fwf[16], gwf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                fwf[j] = float(fwb[j]);
                gwf[j] = float(gwb[j]);
            }
            for (int m = 0; m < M; ++m) {
                const float* zp = &s_z[m][g_lane * 16];
                float fa = 0.0f, ga = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float zv = zp[j];
                    fa = fmaf(zv, fwf[j], fa);
                    ga = fmaf(zv, gwf[j], ga);
                }
                f_acc[m] = fa;
                g_acc[m] = ga;
            }
        }
        const float fsc = (g_lane == 0) ? pk.fw_sc[g][row] : 0.0f;
        const float gsc = (g_lane == 0) ? pk.gw_sc[g][row] : 0.0f;
        for (int m = 0; m < M; ++m) {
            float fa = f_acc[m], ga = g_acc[m];
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                fa += __shfl_xor_sync(0xFFFFFFFFu, fa, off);
                ga += __shfl_xor_sync(0xFFFFFFFFu, ga, off);
            }
            if (g_lane == 0) {
                const size_t off = (size_t)m * hidden_size + row;
                const float v = (1.0f - fast_tanhf(fa * fsc)) * pk.h[g][off] +
                                fast_tanhf(ga * gsc) * bf16_to_f32(pk.m[g][off]);
                pk.out[g][off] = f32_to_bf16(v);
            }
        }
    }
}

__global__ void __launch_bounds__(128) mg_apply_multi_small_m_bf16_kernel(
    MgM1Pack3 pk,
    const float* __restrict__ z_all, // [num_gates, M, R]
    int M,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_z[16][64];
    const int tid = threadIdx.x;
    const int g   = blockIdx.y;
    for (int idx = tid; idx < M * gate_rank; idx += 128) {
        const int m = idx / gate_rank;
        const int r = idx - m * gate_rank;
        s_z[m][r] = z_all[((size_t)g * M + m) * gate_rank + r];
    }
    __syncthreads();

    const int grp    = tid >> 3; // 0..15 (16 rows/CTA)
    const int g_lane = tid & 7;  // 0..7  (8 lanes x 8 BF16s = 64 = R)
    const int row    = blockIdx.x * 16 + grp;
    if (row < hidden_size) {
        const int r8 = gate_rank >> 3;
        float f_acc[16] = {};
        float g_acc[16] = {};
        if (g_lane < r8) {
            const uint4 fwv = reinterpret_cast<const uint4*>(pk.fw[g] + (size_t)row * gate_rank)[g_lane];
            const uint4 gwv = reinterpret_cast<const uint4*>(pk.gw[g] + (size_t)row * gate_rank)[g_lane];
            const float fw0 = __uint_as_float(fwv.x << 16), fw1 = __uint_as_float(fwv.x & 0xFFFF0000u);
            const float fw2 = __uint_as_float(fwv.y << 16), fw3 = __uint_as_float(fwv.y & 0xFFFF0000u);
            const float fw4 = __uint_as_float(fwv.z << 16), fw5 = __uint_as_float(fwv.z & 0xFFFF0000u);
            const float fw6 = __uint_as_float(fwv.w << 16), fw7 = __uint_as_float(fwv.w & 0xFFFF0000u);
            const float gw0 = __uint_as_float(gwv.x << 16), gw1 = __uint_as_float(gwv.x & 0xFFFF0000u);
            const float gw2 = __uint_as_float(gwv.y << 16), gw3 = __uint_as_float(gwv.y & 0xFFFF0000u);
            const float gw4 = __uint_as_float(gwv.z << 16), gw5 = __uint_as_float(gwv.z & 0xFFFF0000u);
            const float gw6 = __uint_as_float(gwv.w << 16), gw7 = __uint_as_float(gwv.w & 0xFFFF0000u);
            for (int m = 0; m < M; ++m) {
                const float4 zv0 = reinterpret_cast<const float4*>(s_z[m])[g_lane * 2 + 0];
                const float4 zv1 = reinterpret_cast<const float4*>(s_z[m])[g_lane * 2 + 1];
                f_acc[m] = fmaf(zv0.x, fw0, fmaf(zv0.y, fw1, fmaf(zv0.z, fw2, fmaf(zv0.w, fw3,
                           fmaf(zv1.x, fw4, fmaf(zv1.y, fw5, fmaf(zv1.z, fw6, zv1.w * fw7)))))));
                g_acc[m] = fmaf(zv0.x, gw0, fmaf(zv0.y, gw1, fmaf(zv0.z, gw2, fmaf(zv0.w, gw3,
                           fmaf(zv1.x, gw4, fmaf(zv1.y, gw5, fmaf(zv1.z, gw6, zv1.w * gw7)))))));
            }
        }
        for (int m = 0; m < M; ++m) {
            float fa = f_acc[m], ga = g_acc[m];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                fa += __shfl_xor_sync(0xFFFFFFFFu, fa, off);
                ga += __shfl_xor_sync(0xFFFFFFFFu, ga, off);
            }
            if (g_lane == 0) {
                const size_t off = (size_t)m * hidden_size + row;
                const float v = (1.0f - fast_tanhf(fa)) * pk.h[g][off] +
                                fast_tanhf(ga) * bf16_to_f32(pk.m[g][off]);
                pk.out[g][off] = f32_to_bf16(v);
            }
        }
    }
}

__global__ void __launch_bounds__(256) mg_rmsnorm_multi_small_m_kernel(
    MgM1Pack3 pk,
    int M,
    int hidden_size,
    float eps)
{
    __shared__ float smem[8];
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    __nv_bfloat16* row = pk.out[g] + (size_t)t * hidden_size;
    const __nv_bfloat16* nw = pk.nw[g];
    const int h4 = hidden_size >> 2;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 v = ld_bf16x4_as_f32(row + i * 4);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(block_sum<256>(sq, smem) / float(hidden_size) + eps);
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 v = ld_bf16x4_as_f32(row + i * 4);
        const float4 w = ld_bf16x4_as_f32(nw + i * 4);
        st_f32x4_as_bf16(row + i * 4,
                         make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w));
    }
}

__global__ void __launch_bounds__(256) mg_prep_multi_m1_kernel(
    MgM1Pack3 pk,
    __nv_bfloat16* __restrict__ concat_all, // [num_gates, 2 * H]
    int hidden_size,
    float eps)
{
    __shared__ float smem[8];
    const int g = blockIdx.x;
    const float* h_row = pk.h[g];
    const __nv_bfloat16* m_row = pk.m[g];
    __nv_bfloat16* out_row = concat_all + (size_t)g * (2 * hidden_size);
    const int h4 = hidden_size >> 2;
    const float4* h4p = reinterpret_cast<const float4*>(h_row);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 vh = h4p[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
        sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
    }
    const float inv_h = rsqrtf(block_sum<256>(sq_h, smem) / float(hidden_size) + eps);
    const float inv_m = rsqrtf(block_sum<256>(sq_m, smem) / float(hidden_size) + eps);
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 vh = h4p[i];
        const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
        st_f32x4_as_bf16(out_row + i * 4,
                         make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
        st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                         make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
    }
}

__global__ void __launch_bounds__(128) mg_down_multi_m1_kernel(
    MgM1Pack3 pk,
    const __nv_bfloat16* __restrict__ concat_all, // [num_gates, 2 * H]
    float* __restrict__ z_all,                    // [num_gates, R]
    float* __restrict__ sq_all,                   // [num_gates]
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_w[4];
    const int row  = blockIdx.x; // 0..R-1
    const int g    = blockIdx.y; // 0..num_gates-1
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (row == 0 && tid == 0) sq_all[g] = 0.0f;

    const int K = 2 * hidden_size;
    const int k8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(concat_all + (size_t)g * K);
    const uint4* w8 = reinterpret_cast<const uint4*>(pk.dw[g] + (size_t)row * K);

    float acc = 0.0f;
    for (int i = tid; i < k8; i += 128) {
        const uint4 xv = x8[i];
        const uint4 wv = w8[i];
        acc = fmaf(__uint_as_float(xv.x << 16),        __uint_as_float(wv.x << 16),        acc);
        acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u),__uint_as_float(wv.x & 0xFFFF0000u),acc);
        acc = fmaf(__uint_as_float(xv.y << 16),        __uint_as_float(wv.y << 16),        acc);
        acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u),__uint_as_float(wv.y & 0xFFFF0000u),acc);
        acc = fmaf(__uint_as_float(xv.z << 16),        __uint_as_float(wv.z << 16),        acc);
        acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u),__uint_as_float(wv.z & 0xFFFF0000u),acc);
        acc = fmaf(__uint_as_float(xv.w << 16),        __uint_as_float(wv.w << 16),        acc);
        acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u),__uint_as_float(wv.w & 0xFFFF0000u),acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        z_all[(size_t)g * gate_rank + row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

// 8 lanes per row x 16 rows per 128-thread block -> 128B-coalesced uint4 BF16 loads for R=64, 2x less DRAM!
__global__ void __launch_bounds__(128) mg_apply_multi_m1_kernel(
    MgM1Pack3 pk,
    const float* __restrict__ z_all,
    int hidden_size,
    int gate_rank)
{
    __shared__ float s_z[64];
    const int tid = threadIdx.x;
    const int g   = blockIdx.y;
    if (tid < gate_rank) s_z[tid] = z_all[(size_t)g * gate_rank + tid];
    __syncthreads();

    const int grp    = tid >> 3; // 0..15 (16 rows per 128-thread block)
    const int g_lane = tid & 7;  // 0..7  (8 lanes x 8 BF16s = 64 = R!)
    const int row    = blockIdx.x * 16 + grp;
    if (row < hidden_size) {
        const int r8 = gate_rank >> 3;
        float f_acc = 0.0f, g_acc = 0.0f;
        if (g_lane < r8) {
            const float4 zv0 = reinterpret_cast<const float4*>(s_z)[g_lane * 2 + 0];
            const float4 zv1 = reinterpret_cast<const float4*>(s_z)[g_lane * 2 + 1];
            const uint4 fwv = reinterpret_cast<const uint4*>(pk.fw[g] + (size_t)row * gate_rank)[g_lane];
            const uint4 gwv = reinterpret_cast<const uint4*>(pk.gw[g] + (size_t)row * gate_rank)[g_lane];
            f_acc = fmaf(zv0.x, __uint_as_float(fwv.x << 16),        f_acc);
            f_acc = fmaf(zv0.y, __uint_as_float(fwv.x & 0xFFFF0000u),f_acc);
            f_acc = fmaf(zv0.z, __uint_as_float(fwv.y << 16),        f_acc);
            f_acc = fmaf(zv0.w, __uint_as_float(fwv.y & 0xFFFF0000u),f_acc);
            f_acc = fmaf(zv1.x, __uint_as_float(fwv.z << 16),        f_acc);
            f_acc = fmaf(zv1.y, __uint_as_float(fwv.z & 0xFFFF0000u),f_acc);
            f_acc = fmaf(zv1.z, __uint_as_float(fwv.w << 16),        f_acc);
            f_acc = fmaf(zv1.w, __uint_as_float(fwv.w & 0xFFFF0000u),f_acc);

            g_acc = fmaf(zv0.x, __uint_as_float(gwv.x << 16),        g_acc);
            g_acc = fmaf(zv0.y, __uint_as_float(gwv.x & 0xFFFF0000u),g_acc);
            g_acc = fmaf(zv0.z, __uint_as_float(gwv.y << 16),        g_acc);
            g_acc = fmaf(zv0.w, __uint_as_float(gwv.y & 0xFFFF0000u),g_acc);
            g_acc = fmaf(zv1.x, __uint_as_float(gwv.z << 16),        g_acc);
            g_acc = fmaf(zv1.y, __uint_as_float(gwv.z & 0xFFFF0000u),g_acc);
            g_acc = fmaf(zv1.z, __uint_as_float(gwv.w << 16),        g_acc);
            g_acc = fmaf(zv1.w, __uint_as_float(gwv.w & 0xFFFF0000u),g_acc);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, off);
            g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, off);
        }
        if (g_lane == 0) {
            const float v = (1.0f - fast_tanhf(f_acc)) * pk.h[g][row] +
                            fast_tanhf(g_acc) * bf16_to_f32(pk.m[g][row]);
            pk.out[g][row] = f32_to_bf16(v);
        }
    }
}

// Atomic-free batched RMSNorm in-place for 1 or 3 outputs (reads 4.6 KiB straight from L2 cache!)
__global__ void __launch_bounds__(256) mg_rmsnorm_multi_m1_kernel(
    MgM1Pack3 pk,
    int hidden_size,
    float eps)
{
    __shared__ float smem[8];
    const int g = blockIdx.x;
    __nv_bfloat16* row = pk.out[g];
    const __nv_bfloat16* nw = pk.nw[g];
    const int h4 = hidden_size >> 2;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 v = ld_bf16x4_as_f32(row + i * 4);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(block_sum<256>(sq, smem) / float(hidden_size) + eps);
    for (int i = threadIdx.x; i < h4; i += 256) {
        const float4 v = ld_bf16x4_as_f32(row + i * 4);
        const float4 w = ld_bf16x4_as_f32(nw + i * 4);
        st_f32x4_as_bf16(row + i * 4,
                         make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w));
    }
}

// 1-pass fused MessageGate apply + RMSNorm -> BF16 (caches mixed row in dynamic LDS so inputs
// h, m, forget, gain are read only once from DRAM; replaces 3 separate global-memory passes).
__global__ void __launch_bounds__(256) mg_apply_rmsnorm_bf16_kernel(
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    const __nv_bfloat16* __restrict__ forget,
    const __nv_bfloat16* __restrict__ gain,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int hidden_size,
    float eps)
{
    extern __shared__ float s_buf[];
    __shared__ float smem[8];
    const int t = blockIdx.x;
    const size_t base = (size_t)t * hidden_size;
    const float* h_row = h + base;
    const __nv_bfloat16* m_row = m + base;
    const __nv_bfloat16* f_row = forget + base;
    const __nv_bfloat16* g_row = gain + base;
    __nv_bfloat16* out_row = out_bf16 + base;

    float sq = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* h4p = reinterpret_cast<const float4*>(h_row);
        float4* s4p = reinterpret_cast<float4*>(s_buf);
        for (int i = threadIdx.x; i < h4; i += 256) {
            const float4 hv = h4p[i];
            const float4 mv = ld_bf16x4_as_f32(m_row + i * 4);
            const float4 fv = ld_bf16x4_as_f32(f_row + i * 4);
            const float4 gv = ld_bf16x4_as_f32(g_row + i * 4);
            float4 v;
            v.x = (1.0f - fast_tanhf(fv.x)) * hv.x + fast_tanhf(gv.x) * mv.x;
            v.y = (1.0f - fast_tanhf(fv.y)) * hv.y + fast_tanhf(gv.y) * mv.y;
            v.z = (1.0f - fast_tanhf(fv.z)) * hv.z + fast_tanhf(gv.z) * mv.z;
            v.w = (1.0f - fast_tanhf(fv.w)) * hv.w + fast_tanhf(gv.w) * mv.w;
            s4p[i] = v;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv_rms = rsqrtf(block_sum<256>(sq, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < h4; i += 256) {
            const float4 v = s4p[i];
            const float4 w = ld_bf16x4_as_f32(norm_w + i * 4);
            st_f32x4_as_bf16(out_row + i * 4,
                             make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                         v.z * inv_rms * w.z, v.w * inv_rms * w.w));
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += 256) {
            const float v = (1.0f - fast_tanhf(bf16_to_f32(f_row[i]))) * h_row[i] +
                            fast_tanhf(bf16_to_f32(g_row[i])) * bf16_to_f32(m_row[i]);
            s_buf[i] = v;
            sq += v * v;
        }
        const float inv_rms = rsqrtf(block_sum<256>(sq, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < hidden_size; i += 256) {
            out_row[i] = f32_to_bf16(s_buf[i] * inv_rms * bf16_to_f32(norm_w[i]));
        }
    }
}

// 7. Fused M=1 Global Attention Dynamic ShortConv projection for both K and V in 1 launch.
// Grid: (num_kv_heads * 4, 2), Block: 128 threads.
__global__ void __launch_bounds__(128) sconv_dyn_proj_kv_m1_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_proj,
    const __nv_bfloat16* __restrict__ v_proj,
    __nv_bfloat16* __restrict__ dyn_w_kv, // [2, num_kv_heads * 4]
    int hidden_size,
    int out_rows)
{
    __shared__ float s_w[4];
    const int row  = blockIdx.x;
    const int is_v = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x = is_v ? v_in : k_in;
    const __nv_bfloat16* w = (is_v ? v_proj : k_proj) + (size_t)row * hidden_size;

    float acc = 0.0f;
    if ((hidden_size & 7) == 0) {
        const int h8 = hidden_size >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        for (int i = tid; i < h8; i += 128) {
            const uint4 xv = x8[i];
            const uint4 wv = w8[i];
            acc = fmaf(__uint_as_float(xv.x << 16),        __uint_as_float(wv.x << 16),        acc);
            acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u),__uint_as_float(wv.x & 0xFFFF0000u),acc);
            acc = fmaf(__uint_as_float(xv.y << 16),        __uint_as_float(wv.y << 16),        acc);
            acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u),__uint_as_float(wv.y & 0xFFFF0000u),acc);
            acc = fmaf(__uint_as_float(xv.z << 16),        __uint_as_float(wv.z << 16),        acc);
            acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u),__uint_as_float(wv.z & 0xFFFF0000u),acc);
            acc = fmaf(__uint_as_float(xv.w << 16),        __uint_as_float(wv.w << 16),        acc);
            acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u),__uint_as_float(wv.w & 0xFFFF0000u),acc);
        }
    } else {
        for (int i = tid; i < hidden_size; i += 128) {
            acc = fmaf(bf16_to_f32(x[i]), bf16_to_f32(w[i]), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        dyn_w_kv[is_v * out_rows + row] = f32_to_bf16(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
    }
}

// Fused M=1 Global Attention Dynamic ShortConv + L2Clip(K)/RMSNorm(V) + INT8 KV Cache Write + MinMax Update.
// Grid: (num_kv_heads, 2), Block: 128 threads (1 thread per head_dim d in 0..127).
__global__ void __launch_bounds__(128) sconv_dynamic_kv_write_int8_m1_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state,
    float* __restrict__ v_conv_state,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int grp  = d >> 5;      // 0..3
    const int lane = d & 31;      // 0..31
    const int channels = num_kv_heads * 128;
    const int c    = h * 128 + d;
    const int pos  = d_pos ? *d_pos : start_pos;

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    const __nv_bfloat16* dw = dyn_w_kv + (is_v * num_kv_heads + h) * 4;
    float* state = is_v ? v_conv_state : k_conv_state;

    const float cur = bf16_to_f32(x_in[c]);
    const float s0 = state[c * 3 + 0];
    const float s1 = state[c * 3 + 1];
    const float s2 = state[c * 3 + 2];
    const float d0 = bf16_to_f32(dw[0]);
    const float d1 = bf16_to_f32(dw[1]);
    const float d2 = bf16_to_f32(dw[2]);
    const float d3 = bf16_to_f32(dw[3]);
    const float conv = (sw[0 * channels + c] + d0) * cur +
                       (sw[1 * channels + c] + d1) * s2  +
                       (sw[2 * channels + c] + d2) * s1  +
                       (sw[3 * channels + c] + d3) * s0;
    state[c * 3 + 0] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = cur;

    constexpr float INV_3 = 1.0f / 3.0f;
    const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
    const float sum_sq = block_sum<128>(val * val, smem);

    float out_f;
    if (!is_v) {
        float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        out_f = bf16_to_f32(f32_to_bf16(val * clip));
    } else {
        const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
        out_f = bf16_to_f32(f32_to_bf16(val * inv_rms));
    }

    const float amax = warp_max(fabsf(out_f));
    const float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int qv     = static_cast<int>(rintf(fminf(fmaxf(out_f * inv, -127.0f), 127.0f)));

    const size_t dst_head = (size_t)pos * num_kv_heads + h;
    int8_t* cache_i8 = is_v ? v_cache_i8 : k_cache_i8;
    __nv_bfloat16* scale = is_v ? v_scale : k_scale;
    cache_i8[dst_head * 128 + d] = static_cast<int8_t>(qv);
    if (lane == 0) {
        scale[dst_head * 4 + grp] = f32_to_bf16(sc);
    }

    if (!is_v && k_blk_min != nullptr && k_blk_max != nullptr && pos < cache_slots) {
        const int blk   = pos / INK2_SPARSE_BLK;
        const int t_beg = blk * INK2_SPARSE_BLK;
        const float cur_dq = float(static_cast<int8_t>(qv)) * bf16_to_f32(f32_to_bf16(sc));
        float mn = cur_dq;
        float mx = cur_dq;
        for (int t = t_beg; t < pos; ++t) {
            const size_t k_off  = ((size_t)t * num_kv_heads + h) * 128 + d;
            const size_t sc_off = ((size_t)t * num_kv_heads + h) * 4 + grp;
            const float v = float(k_cache_i8[k_off]) * bf16_to_f32(k_scale[sc_off]);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        const size_t out_off = ((size_t)blk * num_kv_heads + h) * 128 + d;
        k_blk_min[out_off] = f32_to_bf16(mn);
        k_blk_max[out_off] = f32_to_bf16(mx);
    }
}

// Small-M (2 <= M <= 16) batched dynamic ShortConv weight projection for K and V.
// Grid: (num_kv_heads * 4, 2), Block: 128.
// Output layout: dyn_w_kv[(is_v * M + t) * out_rows + row].
__global__ void __launch_bounds__(128) sconv_dyn_proj_kv_small_m_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_proj,
    const __nv_bfloat16* __restrict__ v_proj,
    __nv_bfloat16* __restrict__ dyn_w_kv,
    int num_tokens,
    int hidden_size,
    int out_rows)
{
    __shared__ float s_w[4][16];
    const int row  = blockIdx.x;
    const int is_v = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_base = is_v ? v_in : k_in;
    const __nv_bfloat16* w = (is_v ? v_proj : k_proj) + (size_t)row * hidden_size;

    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    if ((hidden_size & 7) == 0) {
        const int h8 = hidden_size >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        for (int i = tid; i < h8; i += 128) {
            const uint4 wv = w8[i];
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            for (int t = 0; t < num_tokens; ++t) {
                const uint4 xv = reinterpret_cast<const uint4*>(x_base + (size_t)t * hidden_size)[i];
                float a = acc[t];
                a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
                a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
                a = fmaf(__uint_as_float(xv.z << 16),         w4, a);
                a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
                a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
                acc[t] = a;
            }
        }
    } else {
        for (int i = tid; i < hidden_size; i += 128) {
            const float wv = bf16_to_f32(w[i]);
            for (int t = 0; t < num_tokens; ++t) {
                acc[t] = fmaf(bf16_to_f32(x_base[(size_t)t * hidden_size + i]), wv, acc[t]);
            }
        }
    }

    for (int t = 0; t < num_tokens; ++t) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0) s_w[warp][t] = ws;
    }
    __syncthreads();
    if (tid < num_tokens) {
        const float tot = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
        dyn_w_kv[(size_t)(is_v * num_tokens + tid) * out_rows + row] = f32_to_bf16(tot);
    }
}

// Fused Small-M (2 <= M <= 16) Global Dynamic ShortConv + L2Clip(K)/RMSNorm(V) + INT8 KV Cache Write + MinMax Update.
// Grid: (num_kv_heads, 2), Block: 128 threads (1 thread per head_dim d in 0..127).
__global__ void __launch_bounds__(128) sconv_dynamic_kv_write_int8_small_m_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state,
    float* __restrict__ v_conv_state,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    const int32_t* __restrict__ d_branch_b_spec = nullptr)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int grp  = d >> 5;      // 0..3
    const int lane = d & 31;      // 0..31
    const int channels = num_kv_heads * 128;
    const int out_rows = num_kv_heads * 4;
    const int c    = h * 128 + d;
    const int base_pos = d_pos ? *d_pos : start_pos;
    const int bspec    = d_branch_b_spec ? *d_branch_b_spec : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    float* state = is_v ? v_conv_state : k_conv_state;
    float* hist  = is_v ? v_conv_hist  : k_conv_hist;
    int8_t* cache_i8 = is_v ? v_cache_i8 : k_cache_i8;
    __nv_bfloat16* scale = is_v ? v_scale : k_scale;

    const float sw0 = sw[0 * channels + c];
    const float sw1 = sw[1 * channels + c];
    const float sw2 = sw[2 * channels + c];
    const float sw3 = sw[3 * channels + c];

    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float fk0 = s0, fk1 = s1, fk2 = s2;

    constexpr float INV_3 = 1.0f / 3.0f;
    for (int t = 0; t < num_tokens; ++t) {
        if (branch_b > 0 && t == branch_b) {
            s0 = fk0; s1 = fk1; s2 = fk2;
        }
        const __nv_bfloat16* dw = dyn_w_kv + (size_t)(is_v * num_tokens + t) * out_rows + h * 4;
        const float cur = bf16_to_f32(x_in[(size_t)t * channels + c]);
        if (hist) hist[(size_t)t * channels + c] = cur;
        const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                           (sw1 + bf16_to_f32(dw[1])) * s2  +
                           (sw2 + bf16_to_f32(dw[2])) * s1  +
                           (sw3 + bf16_to_f32(dw[3])) * s0;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (branch_b > 0 && t == fork_d) {
            fk0 = s0; fk1 = s1; fk2 = s2;
        }
        const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
        const float sum_sq = block_sum<128>(val * val, smem);

        float out_f;
        if (!is_v) {
            float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            out_f = bf16_to_f32(f32_to_bf16(val * clip));
        } else {
            const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
            out_f = bf16_to_f32(f32_to_bf16(val * inv_rms));
        }

        const float amax = warp_max(fabsf(out_f));
        const float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        const int qv     = static_cast<int>(rintf(fminf(fmaxf(out_f * inv, -127.0f), 127.0f)));

        const int pos = base_pos + t;
        const size_t dst_head = (size_t)pos * num_kv_heads + h;
        cache_i8[dst_head * 128 + d] = static_cast<int8_t>(qv);
        if (lane == 0) {
            scale[dst_head * 4 + grp] = f32_to_bf16(sc);
        }
    }

    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;

    if (!is_v && k_blk_min != nullptr && k_blk_max != nullptr) {
        const int eff_n = (branch_b > 0) ? branch_b : num_tokens;
        const int pos_end = base_pos + eff_n - 1;
        const int blk_first = base_pos / INK2_SPARSE_BLK;
        const int blk_last  = (pos_end < cache_slots ? pos_end : (cache_slots - 1)) / INK2_SPARSE_BLK;
        for (int blk = blk_first; blk <= blk_last; ++blk) {
            const int t_beg = blk * INK2_SPARSE_BLK;
            const int t_end = ((t_beg + INK2_SPARSE_BLK - 1) < pos_end) ? (t_beg + INK2_SPARSE_BLK - 1) : pos_end;
            float mn = 1e30f;
            float mx = -1e30f;
            for (int t = t_beg; t <= t_end; ++t) {
                const size_t k_off  = ((size_t)t * num_kv_heads + h) * 128 + d;
                const size_t sc_off = ((size_t)t * num_kv_heads + h) * 4 + grp;
                const float v = float(k_cache_i8[k_off]) * bf16_to_f32(k_scale[sc_off]);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            const size_t out_off = ((size_t)blk * num_kv_heads + h) * 128 + d;
            k_blk_min[out_off] = f32_to_bf16(mn);
            k_blk_max[out_off] = f32_to_bf16(mx);
        }
    }
}

} // namespace

void launch_block_attn_res_rmsnorm_bf16(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    const __nv_bfloat16* norm_w0,
    const __nv_bfloat16* norm_w1,
    const __nv_bfloat16* norm_w2,
    __nv_bfloat16* out0,
    __nv_bfloat16* out1,
    __nv_bfloat16* out2,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || num_queries <= 0) return;
    const size_t smem_bytes = (size_t)num_queries * hidden_size * sizeof(float);
    if (num_queries == 1) {
        block_attn_res_rmsnorm_bf16_kernel<256, 1><<<num_tokens, 256, smem_bytes, stream>>>(
            block_states, partial, queries, norm_w0, nullptr, nullptr, out0, nullptr, nullptr,
            num_blocks, num_tokens, hidden_size, 1, eps);
    } else {
        block_attn_res_rmsnorm_bf16_kernel<256, 3><<<num_tokens, 256, smem_bytes, stream>>>(
            block_states, partial, queries, norm_w0, norm_w1, norm_w2, out0, out1, out2,
            num_blocks, num_tokens, hidden_size, num_queries, eps);
    }
}

void launch_gemm_q4_qkv_bf16(
    const __nv_bfloat16* Aq,
    const __nv_bfloat16* Ak,
    const __nv_bfloat16* Av,
    const uint8_t* Wq, const __nv_bfloat16* Sq,
    const uint8_t* Wk, const __nv_bfloat16* Sk,
    const uint8_t* Wv, const __nv_bfloat16* Sv,
    __nv_bfloat16* Cq,
    __nv_bfloat16* Ck,
    __nv_bfloat16* Cv,
    int M, int Nq, int Nkv, int K,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    const int blocks = (Nq + 2 * Nkv + 3) / 4;
    if (M == 1) {
#if defined(__HIP_PLATFORM_AMD__)
        if (K <= 4096 && (K & 31) == 0 && (Nq & 15) == 0 && (Nkv & 15) == 0) {
            gemm_q4_qkv_m1_fdot2_8lane_kernel<<<(Nq + 2 * Nkv + 15) / 16, 128, 0, stream>>>(
                Aq, Ak, Av, Wq, Sq, Wk, Sk, Wv, Sv, Cq, Ck, Cv, Nq, Nkv, K);
            return;
        }
#endif
        gemm_q4_qkv_m1_kernel<<<blocks, 128, 0, stream>>>(
            Aq, Ak, Av, Wq, Sq, Wk, Sk, Wv, Sv, Cq, Ck, Cv, Nq, Nkv, K);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (M >= 3 && M <= 16 && (K & 31) == 0 && (Nq & 15) == 0 && (Nkv & 15) == 0) {
            gemm_q4_qkv_small_m_wmma_bf16_kernel<<<(Nq + 2 * Nkv + 15) / 16, 128, 0, stream>>>(
                Aq, Ak, Av, Wq, Sq, Wk, Sk, Wv, Sv, Cq, Ck, Cv, M, Nq, Nkv, K);
            return;
        }
#endif
        gemm_q4_qkv_small_m_kernel<<<blocks, 128, 0, stream>>>(
            Aq, Ak, Av, Wq, Sq, Wk, Sk, Wv, Sv, Cq, Ck, Cv, M, Nq, Nkv, K);
    }
}

void launch_sconv_kv_write_small_m_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state,
    float* v_conv_state,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec)
{
    if (num_tokens <= 0 || num_kv_heads <= 0) return;
    dim3 grid(num_kv_heads, 2);
    sconv_kv_write_small_m_bf16_kernel<<<grid, 128, 0, stream>>>(
        k_in, v_in, k_sconv_w, v_sconv_w, k_conv_state, v_conv_state,
        k_conv_hist, v_conv_hist, k_cache, v_cache,
        num_tokens, start_pos, d_pos, num_kv_heads, cache_slots, qk_clip_threshold, rms_eps, d_branch_b_spec);
}

void launch_sconv_kv_write_m1_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state,
    float* v_conv_state,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int start_pos,
    const int32_t* d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (num_kv_heads <= 0) return;
    dim3 grid(num_kv_heads, 2);
    sconv_kv_write_m1_bf16_kernel<<<grid, 128, 0, stream>>>(
        k_in, v_in, k_sconv_w, v_sconv_w, k_conv_state, v_conv_state,
        k_cache, v_cache, start_pos, d_pos, num_kv_heads, cache_slots, qk_clip_threshold, rms_eps);
}

void launch_sconv_static_add_f32(
    const __nv_bfloat16* x,
    const float* weight,
    float* state,
    const float* residual_f32,
    float* out_f32,
    int num_tokens,
    int channels,
    cudaStream_t stream,
    float* hist_out,
    const int32_t* d_branch_b_spec)
{
    if (num_tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (num_tokens >= 16 && hist_out == nullptr && d_branch_b_spec == nullptr) {
        sconv_static_parallel_add_f32_kernel<<<dim3(blocks, num_tokens), 256, 0, stream>>>(
            x, weight, state, residual_f32, out_f32, num_tokens, channels);
        sconv_update_state_kernel<<<blocks, 256, 0, stream>>>(x, state, num_tokens, channels);
        return;
    }
    sconv_static_add_f32_kernel<<<blocks, 256, 0, stream>>>(
        x, weight, state, residual_f32, out_f32, hist_out, num_tokens, channels, d_branch_b_spec);
}

void launch_rel_l2clip_logits_m1_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_log_out,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream)
{
    if (num_q_heads <= 0 || rel_extent <= 0) return;
    dim3 grid((rel_extent + 255) / 256, num_q_heads);
    rel_l2clip_logits_m1_bf16_kernel<<<grid, 256, 0, stream>>>(
        rel_st, rel_l2_scale, rel_proj, rel_log_out,
        rel_extent, d_rel, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor);
}

void launch_rel_l2clip_logits_small_m_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_log_out,
    int num_tokens,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec,
    const int32_t* d_batch_pos)
{
    if (num_tokens <= 0 || num_q_heads <= 0 || rel_extent <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (d_rel == 16) {
        const int total_rows = num_tokens * num_q_heads;
        dim3 grid((total_rows + 15) / 16, (rel_extent + 63) / 64);
        rel_l2clip_logits_small_m_wmma_bf16_kernel<<<grid, 128, 0, stream>>>(
            rel_st, rel_l2_scale, rel_proj, rel_log_out,
            total_rows, num_q_heads, rel_extent, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor, d_branch_b_spec, d_batch_pos);
        return;
    }
#endif
    dim3 grid((rel_extent + 255) / 256, num_tokens * num_q_heads);
    rel_l2clip_logits_small_m_bf16_kernel<<<grid, 256, 0, stream>>>(
        rel_st, rel_l2_scale, rel_proj, rel_log_out,
        num_q_heads, rel_extent, d_rel, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor, d_branch_b_spec, d_batch_pos);
}

void launch_quantize_bf16_to_i8_rowwise(
    const __nv_bfloat16* src,
    int8_t* dst,
    float* scales,
    int rows,
    int cols,
    cudaStream_t stream)
{
    if (rows <= 0 || cols <= 0) return;
    quantize_bf16_to_i8_rowwise_kernel<<<rows, 256, 0, stream>>>(src, dst, scales, rows, cols);
}

void launch_bar_message_gate_qkv_small_m_norm(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    int num_blocks,
    int num_queries,
    int num_tokens,
    float* h_out_buf,
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2,
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const int8_t* dw0_i8, const float* dw0_sc,
    const int8_t* dw1_i8, const float* dw1_sc,
    const int8_t* dw2_i8, const float* dw2_sc,
    const int8_t* fw0_i8, const float* fw0_sc,
    const int8_t* fw1_i8, const float* fw1_sc,
    const int8_t* fw2_i8, const float* fw2_sc,
    const int8_t* gw0_i8, const float* gw0_sc,
    const int8_t* gw1_i8, const float* gw1_sc,
    const int8_t* gw2_i8, const float* gw2_sc,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    const size_t th = (size_t)num_tokens * hidden_size;
    const float* h0 = partial;
    const float* h1 = partial;
    const float* h2 = partial;
    const bool can_fused_bar = (queries != nullptr && num_blocks + 1 <= 16 &&
                                (hidden_size & 3) == 0 && hidden_size <= 3072 &&
                                (num_queries == 1 || num_queries == 3));
    if (can_fused_bar) {
        const size_t smem = (size_t)hidden_size * sizeof(float);
        block_attn_res_mg_prep_small_m_kernel<256><<<dim3(3, num_tokens), 256, smem, stream>>>(
            block_states, partial, queries, num_queries, num_tokens, h_out_buf, m0, m1, m2,
            concat_scratch, num_blocks, hidden_size, eps);
        h0 = h_out_buf;
        h1 = (num_queries == 3) ? (h_out_buf + th) : h_out_buf;
        h2 = (num_queries == 3) ? (h_out_buf + 2 * th) : h_out_buf;
    } else {
        if (queries != nullptr) {
            launch_block_attn_res_bf16_to_f32(
                block_states, partial, queries, h_out_buf,
                num_blocks, num_tokens, hidden_size, num_queries, eps, stream);
            h0 = h_out_buf;
            h1 = (num_queries == 3) ? (h_out_buf + th) : h_out_buf;
            h2 = (num_queries == 3) ? (h_out_buf + 2 * th) : h_out_buf;
        }
        MgM1Pack3 prep_pk{{h0, h1, h2}, {m0, m1, m2}, {dw0, dw1, dw2}, {fw0, fw1, fw2},
                          {gw0, gw1, gw2}, {nw0, nw1, nw2}, {out0, out1, out2}};
        mg_prep_multi_small_m_kernel<<<dim3(3, num_tokens), 256, 0, stream>>>(
            prep_pk, concat_scratch, num_tokens, hidden_size, eps);
    }

    MgM1Pack3 bpk{{h0, h1, h2}, {m0, m1, m2}, {dw0, dw1, dw2}, {fw0, fw1, fw2},
                  {gw0, gw1, gw2}, {nw0, nw1, nw2}, {out0, out1, out2}};
    const bool use_i8 = (dw0_i8 && dw1_i8 && dw2_i8 &&
                         fw0_i8 && fw1_i8 && fw2_i8 &&
                         gw0_i8 && gw1_i8 && gw2_i8 &&
                         ((2 * hidden_size) & 15) == 0 && (gate_rank & 15) == 0 && gate_rank <= 64);
    if (use_i8) {
        MgM1I8Pack3 pk{{h0, h1, h2}, {m0, m1, m2},
                       {dw0_i8, dw1_i8, dw2_i8}, {dw0_sc, dw1_sc, dw2_sc},
                       {fw0_i8, fw1_i8, fw2_i8}, {fw0_sc, fw1_sc, fw2_sc},
                       {gw0_i8, gw1_i8, gw2_i8}, {gw0_sc, gw1_sc, gw2_sc},
                       {nw0, nw1, nw2}, {out0, out1, out2}};
        mg_down_multi_small_m_i8_kernel<<<dim3(gate_rank, 3), 128, 0, stream>>>(
            pk, concat_scratch, z_scratch, num_tokens, hidden_size, gate_rank);
        mg_apply_multi_small_m_i8_kernel<<<dim3((hidden_size + 31) / 32, 3), 128, 0, stream>>>(
            pk, z_scratch, num_tokens, hidden_size, gate_rank);
    } else {
        mg_down_multi_small_m_bf16_kernel<<<dim3(gate_rank, 3), 128, 0, stream>>>(
            bpk, concat_scratch, z_scratch, num_tokens, hidden_size, gate_rank);
        mg_apply_multi_small_m_bf16_kernel<<<dim3((hidden_size + 15) / 16, 3), 128, 0, stream>>>(
            bpk, z_scratch, num_tokens, hidden_size, gate_rank);
    }
    mg_rmsnorm_multi_small_m_kernel<<<dim3(3, num_tokens), 256, 0, stream>>>(
        bpk, num_tokens, hidden_size, eps);
}

void launch_bar_message_gate_single_small_m_norm(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* query,
    int num_blocks,
    int num_tokens,
    float* h_out_buf,
    const __nv_bfloat16* m,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const int8_t* down_i8, const float* down_sc,
    const int8_t* forget_i8, const float* forget_sc,
    const int8_t* gain_i8, const float* gain_sc,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    __nv_bfloat16* out_bf16,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    const float* h = partial;
    const bool can_fused_bar = (query != nullptr && num_blocks + 1 <= 16 &&
                                (hidden_size & 3) == 0 && hidden_size <= 3072);
    if (can_fused_bar) {
        const size_t smem = (size_t)hidden_size * sizeof(float);
        block_attn_res_mg_prep_small_m_kernel<256><<<dim3(1, num_tokens), 256, smem, stream>>>(
            block_states, partial, query, 1, num_tokens, h_out_buf, m, nullptr, nullptr,
            concat_scratch, num_blocks, hidden_size, eps);
        h = h_out_buf;
    } else {
        if (query != nullptr) {
            launch_block_attn_res_bf16_to_f32(
                block_states, partial, query, h_out_buf,
                num_blocks, num_tokens, hidden_size, 1, eps, stream);
            h = h_out_buf;
        }
        MgM1Pack3 prep_pk{{h, nullptr, nullptr}, {m, nullptr, nullptr}, {down_w, nullptr, nullptr},
                          {forget_w, nullptr, nullptr}, {gain_w, nullptr, nullptr},
                          {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
        mg_prep_multi_small_m_kernel<<<dim3(1, num_tokens), 256, 0, stream>>>(
            prep_pk, concat_scratch, num_tokens, hidden_size, eps);
    }

    MgM1Pack3 bpk{{h, nullptr, nullptr}, {m, nullptr, nullptr}, {down_w, nullptr, nullptr},
                  {forget_w, nullptr, nullptr}, {gain_w, nullptr, nullptr},
                  {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
    const bool use_i8 = (down_i8 && forget_i8 && gain_i8 &&
                         ((2 * hidden_size) & 15) == 0 && (gate_rank & 15) == 0 && gate_rank <= 64);
    if (use_i8) {
        MgM1I8Pack3 pk{{h, nullptr, nullptr}, {m, nullptr, nullptr},
                       {down_i8, nullptr, nullptr}, {down_sc, nullptr, nullptr},
                       {forget_i8, nullptr, nullptr}, {forget_sc, nullptr, nullptr},
                       {gain_i8, nullptr, nullptr}, {gain_sc, nullptr, nullptr},
                       {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
        mg_down_multi_small_m_i8_kernel<<<dim3(gate_rank, 1), 128, 0, stream>>>(
            pk, concat_scratch, z_scratch, num_tokens, hidden_size, gate_rank);
        mg_apply_multi_small_m_i8_kernel<<<dim3((hidden_size + 31) / 32, 1), 128, 0, stream>>>(
            pk, z_scratch, num_tokens, hidden_size, gate_rank);
    } else {
        mg_down_multi_small_m_bf16_kernel<<<dim3(gate_rank, 1), 128, 0, stream>>>(
            bpk, concat_scratch, z_scratch, num_tokens, hidden_size, gate_rank);
        mg_apply_multi_small_m_bf16_kernel<<<dim3((hidden_size + 15) / 16, 1), 128, 0, stream>>>(
            bpk, z_scratch, num_tokens, hidden_size, gate_rank);
    }
    mg_rmsnorm_multi_small_m_kernel<<<dim3(1, num_tokens), 256, 0, stream>>>(
        bpk, num_tokens, hidden_size, eps);
}

void launch_bar_message_gate_qkv_m1_norm(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    int num_blocks,
    int num_queries,
    float* h_out_buf,
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2,
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const int8_t* dw0_i8, const float* dw0_sc,
    const int8_t* dw1_i8, const float* dw1_sc,
    const int8_t* dw2_i8, const float* dw2_sc,
    const int8_t* fw0_i8, const float* fw0_sc,
    const int8_t* fw1_i8, const float* fw1_sc,
    const int8_t* fw2_i8, const float* fw2_sc,
    const int8_t* gw0_i8, const float* gw0_sc,
    const int8_t* gw1_i8, const float* gw1_sc,
    const int8_t* gw2_i8, const float* gw2_sc,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    const float* h0 = partial;
    const float* h1 = partial;
    const float* h2 = partial;
    const bool can_fused_bar = (queries != nullptr && num_blocks + 1 <= 16 &&
                                (hidden_size & 3) == 0 && hidden_size <= 3072 &&
                                (num_queries == 1 || num_queries == 3));
    if (can_fused_bar) {
        const size_t smem = (size_t)hidden_size * sizeof(float);
        block_attn_res_mg_prep_m1_kernel<256><<<3, 256, smem, stream>>>(
            block_states, partial, queries, num_queries, h_out_buf, m0, m1, m2,
            concat_scratch, num_blocks, hidden_size, eps);
        h0 = h_out_buf;
        h1 = (num_queries == 3) ? (h_out_buf + hidden_size) : h_out_buf;
        h2 = (num_queries == 3) ? (h_out_buf + 2 * hidden_size) : h_out_buf;
    } else {
        if (queries != nullptr) {
            launch_block_attn_res_bf16_to_f32(
                block_states, partial, queries, h_out_buf,
                num_blocks, 1, hidden_size, num_queries, eps, stream);
            h0 = h_out_buf;
            h1 = (num_queries == 3) ? (h_out_buf + hidden_size) : h_out_buf;
            h2 = (num_queries == 3) ? (h_out_buf + 2 * hidden_size) : h_out_buf;
        }
        MgM1Pack3 prep_pk{{h0, h1, h2}, {m0, m1, m2}, {dw0, dw1, dw2}, {fw0, fw1, fw2},
                          {gw0, gw1, gw2}, {nw0, nw1, nw2}, {out0, out1, out2}};
        mg_prep_multi_m1_kernel<<<3, 256, 0, stream>>>(prep_pk, concat_scratch, hidden_size, eps);
    }

    MgM1Pack3 bpk{{h0, h1, h2}, {m0, m1, m2}, {dw0, dw1, dw2}, {fw0, fw1, fw2},
                  {gw0, gw1, gw2}, {nw0, nw1, nw2}, {out0, out1, out2}};
    const bool use_i8 = (dw0_i8 && dw1_i8 && dw2_i8 &&
                         fw0_i8 && fw1_i8 && fw2_i8 &&
                         gw0_i8 && gw1_i8 && gw2_i8 &&
                         ((2 * hidden_size) & 15) == 0 && (gate_rank & 15) == 0 && gate_rank <= 64);
    if (use_i8) {
        MgM1I8Pack3 pk{{h0, h1, h2}, {m0, m1, m2},
                       {dw0_i8, dw1_i8, dw2_i8}, {dw0_sc, dw1_sc, dw2_sc},
                       {fw0_i8, fw1_i8, fw2_i8}, {fw0_sc, fw1_sc, fw2_sc},
                       {gw0_i8, gw1_i8, gw2_i8}, {gw0_sc, gw1_sc, gw2_sc},
                       {nw0, nw1, nw2}, {out0, out1, out2}};
        mg_down_multi_m1_i8_kernel<<<dim3(gate_rank, 3), 128, 0, stream>>>(
            pk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
        mg_apply_multi_m1_i8_kernel<<<dim3((hidden_size + 31) / 32, 3), 128, 0, stream>>>(
            pk, z_scratch, hidden_size, gate_rank);
    } else {
        mg_down_multi_m1_kernel<<<dim3(gate_rank, 3), 128, 0, stream>>>(
            bpk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
        mg_apply_multi_m1_kernel<<<dim3((hidden_size + 15) / 16, 3), 128, 0, stream>>>(
            bpk, z_scratch, hidden_size, gate_rank);
    }
    mg_rmsnorm_multi_m1_kernel<<<3, 256, 0, stream>>>(bpk, hidden_size, eps);
}

void launch_bar_message_gate_single_m1_norm(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* query,
    int num_blocks,
    float* h_out_buf,
    const __nv_bfloat16* m,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const int8_t* down_i8, const float* down_sc,
    const int8_t* forget_i8, const float* forget_sc,
    const int8_t* gain_i8, const float* gain_sc,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    const float* h = partial;
    const bool can_fused_bar = (query != nullptr && num_blocks + 1 <= 16 &&
                                (hidden_size & 3) == 0 && hidden_size <= 3072);
    if (can_fused_bar) {
        const size_t smem = (size_t)hidden_size * sizeof(float);
        block_attn_res_mg_prep_m1_kernel<256><<<1, 256, smem, stream>>>(
            block_states, partial, query, 1, h_out_buf, m, nullptr, nullptr,
            concat_scratch, num_blocks, hidden_size, eps);
        h = h_out_buf;
    } else {
        if (query != nullptr) {
            launch_block_attn_res_bf16_to_f32(
                block_states, partial, query, h_out_buf,
                num_blocks, 1, hidden_size, 1, eps, stream);
            h = h_out_buf;
        }
        MgM1Pack3 prep_pk{{h, nullptr, nullptr}, {m, nullptr, nullptr}, {down_w, nullptr, nullptr},
                          {forget_w, nullptr, nullptr}, {gain_w, nullptr, nullptr},
                          {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
        mg_prep_multi_m1_kernel<<<1, 256, 0, stream>>>(prep_pk, concat_scratch, hidden_size, eps);
    }

    MgM1Pack3 bpk{{h, nullptr, nullptr}, {m, nullptr, nullptr}, {down_w, nullptr, nullptr},
                  {forget_w, nullptr, nullptr}, {gain_w, nullptr, nullptr},
                  {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
    const bool use_i8 = (down_i8 && forget_i8 && gain_i8 &&
                         ((2 * hidden_size) & 15) == 0 && (gate_rank & 15) == 0 && gate_rank <= 64);
    if (use_i8) {
        MgM1I8Pack3 pk{{h, nullptr, nullptr}, {m, nullptr, nullptr},
                       {down_i8, nullptr, nullptr}, {down_sc, nullptr, nullptr},
                       {forget_i8, nullptr, nullptr}, {forget_sc, nullptr, nullptr},
                       {gain_i8, nullptr, nullptr}, {gain_sc, nullptr, nullptr},
                       {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
        mg_down_multi_m1_i8_kernel<<<dim3(gate_rank, 1), 128, 0, stream>>>(
            pk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
        mg_apply_multi_m1_i8_kernel<<<dim3((hidden_size + 31) / 32, 1), 128, 0, stream>>>(
            pk, z_scratch, hidden_size, gate_rank);
    } else {
        mg_down_multi_m1_kernel<<<dim3(gate_rank, 1), 128, 0, stream>>>(
            bpk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
        mg_apply_multi_m1_kernel<<<dim3((hidden_size + 15) / 16, 1), 128, 0, stream>>>(
            bpk, z_scratch, hidden_size, gate_rank);
    }
    mg_rmsnorm_multi_m1_kernel<<<1, 256, 0, stream>>>(bpk, hidden_size, eps);
}

void launch_message_gate_qkv_m1_norm(
    const float* h0, const float* h1, const float* h2,
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2,
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    MgM1Pack3 pk{{h0, h1, h2}, {m0, m1, m2}, {dw0, dw1, dw2}, {fw0, fw1, fw2},
                 {gw0, gw1, gw2}, {nw0, nw1, nw2}, {out0, out1, out2}};
    mg_prep_multi_m1_kernel<<<3, 256, 0, stream>>>(pk, concat_scratch, hidden_size, eps);
    mg_down_multi_m1_kernel<<<dim3(gate_rank, 3), 128, 0, stream>>>(
        pk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
    mg_apply_multi_m1_kernel<<<dim3((hidden_size + 15) / 16, 3), 128, 0, stream>>>(
        pk, z_scratch, hidden_size, gate_rank);
    mg_rmsnorm_multi_m1_kernel<<<3, 256, 0, stream>>>(pk, hidden_size, eps);
}

void launch_message_gate_single_m1_norm(
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    MgM1Pack3 pk{{h, nullptr, nullptr}, {m, nullptr, nullptr}, {down_w, nullptr, nullptr},
                 {forget_w, nullptr, nullptr}, {gain_w, nullptr, nullptr},
                 {norm_w, nullptr, nullptr}, {out_bf16, nullptr, nullptr}};
    mg_prep_multi_m1_kernel<<<1, 256, 0, stream>>>(pk, concat_scratch, hidden_size, eps);
    mg_down_multi_m1_kernel<<<dim3(gate_rank, 1), 128, 0, stream>>>(
        pk, concat_scratch, z_scratch, sq_scratch, hidden_size, gate_rank);
    mg_apply_multi_m1_kernel<<<dim3((hidden_size + 15) / 16, 1), 128, 0, stream>>>(
        pk, z_scratch, hidden_size, gate_rank);
    mg_rmsnorm_multi_m1_kernel<<<1, 256, 0, stream>>>(pk, hidden_size, eps);
}

void launch_sconv_dynamic_kv_write_int8_m1_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state,
    float* v_conv_state,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int start_pos,
    const int32_t* d_pos,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_m1_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, hidden_size, out_rows);
    sconv_dynamic_kv_write_int8_m1_kernel<<<dim3(num_kv_heads, 2), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state, v_conv_state, k_cache_i8, v_cache_i8, k_scale, v_scale,
        k_blk_min, k_blk_max, start_pos, d_pos, num_kv_heads, cache_slots,
        qk_clip_threshold, rms_eps);
}

void launch_sconv_dynamic_kv_write_int8_small_m_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state,
    float* v_conv_state,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec)
{
    if (num_tokens <= 0 || num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_small_m_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, num_tokens, hidden_size, out_rows);
    sconv_dynamic_kv_write_int8_small_m_kernel<<<dim3(num_kv_heads, 2), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state, v_conv_state, k_conv_hist, v_conv_hist,
        k_cache_i8, v_cache_i8, k_scale, v_scale, k_blk_min, k_blk_max,
        num_tokens, start_pos, d_pos, num_kv_heads, cache_slots,
        qk_clip_threshold, rms_eps, d_branch_b_spec);
}

void launch_gemv_q4_sconv_add_m1_f32(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    const float* sconv_w,
    float* conv_state,
    const float* residual_f32,
    float* out_f32,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    if (K <= 4096 && (K & 31) == 0) {
        gemv_q4_sconv_add_m1_fdot2_8lane_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
            A, W_q4, blk_scale, sconv_w, conv_state, residual_f32, out_f32, N, K);
        return;
    }
#endif
    gemv_q4_sconv_add_m1_f32_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
        A, W_q4, blk_scale, sconv_w, conv_state, residual_f32, out_f32, N, K);
}

void launch_message_gate_apply_rmsnorm_bf16(
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* forget,
    const __nv_bfloat16* gain,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const size_t smem_bytes = (size_t)hidden_size * sizeof(float);
    mg_apply_rmsnorm_bf16_kernel<<<num_tokens, 256, smem_bytes, stream>>>(
        h, m, forget, gain, norm_w, out_bf16, hidden_size, eps);
}

// ============================================================================
// Continuous-Batching (B = 1..8 independent requests) ShortConv + KV Kernels
// ============================================================================
namespace {

__global__ void __launch_bounds__(128) sconv_kv_write_batch_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    __nv_bfloat16* __restrict__ k_cache_slots,
    __nv_bfloat16* __restrict__ v_cache_slots,
    int B,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int m    = blockIdx.z;
    if (m >= B) return;
    const int d    = threadIdx.x;
    const int channels = num_kv_heads * 128;
    const int c    = h * 128 + d;
    const int slot_id = d_batch_slot_ids[m];
    const int pos     = d_batch_pos[m];

    const __nv_bfloat16* x_in = is_v ? v_in : k_in;
    const float* w = is_v ? v_sconv_w : k_sconv_w;
    float* state   = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    __nv_bfloat16* cache = is_v ? v_cache_slots : k_cache_slots;

    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    const float s0 = state[c * 3 + 0];
    const float s1 = state[c * 3 + 1];
    const float s2 = state[c * 3 + 2];

    const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
    const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    state[c * 3 + 0] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = cur;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    const float sum_sq = block_sum<128>(val * val, smem);
    __nv_bfloat16 out_v;
    if (!is_v) {
        float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        out_v = f32_to_bf16(val * clip);
    } else {
        const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
        out_v = f32_to_bf16(val * inv_rms);
    }
    const int kv_slot = slot_id * cache_slots + (pos % cache_slots);
    cache[((size_t)kv_slot * num_kv_heads + h) * 128 + d] = out_v;
}

__global__ void __launch_bounds__(128) sconv_dynamic_kv_write_int8_batch_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int B,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_pos,
    int slot_kv_cap,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int m    = blockIdx.z;
    if (m >= B) return;
    const int d    = threadIdx.x;
    const int grp  = d >> 5;
    const int lane = d & 31;
    const int channels = num_kv_heads * 128;
    const int out_rows = num_kv_heads * 4;
    const int c    = h * 128 + d;
    const int slot_id = d_batch_slot_ids[m];
    const int pos     = d_batch_pos[m];
    const int phys_pos = slot_id * slot_kv_cap + pos;

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    float* state = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    int8_t* cache_i8 = is_v ? v_cache_i8 : k_cache_i8;
    __nv_bfloat16* scale = is_v ? v_scale : k_scale;

    const float sw0 = sw[0 * channels + c];
    const float sw1 = sw[1 * channels + c];
    const float sw2 = sw[2 * channels + c];
    const float sw3 = sw[3 * channels + c];
    const float s0 = state[c * 3 + 0];
    const float s1 = state[c * 3 + 1];
    const float s2 = state[c * 3 + 2];

    const __nv_bfloat16* dw = dyn_w_kv + (size_t)(is_v * B + m) * out_rows + h * 4;
    const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
    const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                       (sw1 + bf16_to_f32(dw[1])) * s2  +
                       (sw2 + bf16_to_f32(dw[2])) * s1  +
                       (sw3 + bf16_to_f32(dw[3])) * s0;
    state[c * 3 + 0] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = cur;

    constexpr float INV_3 = 1.0f / 3.0f;
    const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
    const float sum_sq = block_sum<128>(val * val, smem);

    float out_f;
    if (!is_v) {
        float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        out_f = bf16_to_f32(f32_to_bf16(val * clip));
    } else {
        const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
        out_f = bf16_to_f32(f32_to_bf16(val * inv_rms));
    }

    const float amax = warp_max(fabsf(out_f));
    const float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int qv     = static_cast<int>(rintf(fminf(fmaxf(out_f * inv, -127.0f), 127.0f)));

    if (phys_pos < cache_slots) {
        const size_t dst_head = (size_t)phys_pos * num_kv_heads + h;
        cache_i8[dst_head * 128 + d] = static_cast<int8_t>(qv);
        if (lane == 0) scale[dst_head * 4 + grp] = f32_to_bf16(sc);

        if (!is_v && k_blk_min != nullptr && k_blk_max != nullptr) {
            const int blk = phys_pos / INK2_SPARSE_BLK;
            const size_t out_off = ((size_t)blk * num_kv_heads + h) * 128 + d;
            const float dq = float(qv) * bf16_to_f32(f32_to_bf16(sc));
            if ((pos % INK2_SPARSE_BLK) == 0) {
                k_blk_min[out_off] = f32_to_bf16(dq);
                k_blk_max[out_off] = f32_to_bf16(dq);
            } else {
                const float cur_mn = bf16_to_f32(k_blk_min[out_off]);
                const float cur_mx = bf16_to_f32(k_blk_max[out_off]);
                if (dq < cur_mn) k_blk_min[out_off] = f32_to_bf16(dq);
                if (dq > cur_mx) k_blk_max[out_off] = f32_to_bf16(dq);
            }
        }
    }
}

__global__ void __launch_bounds__(128) sconv_dynamic_kv_batch_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    __nv_bfloat16* __restrict__ k_out_bf16,
    __nv_bfloat16* __restrict__ v_out_bf16,
    int B,
    const int32_t* __restrict__ d_batch_slot_ids,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int m    = blockIdx.z;
    if (m >= B) return;
    const int d    = threadIdx.x;
    const int channels = num_kv_heads * 128;
    const int out_rows = num_kv_heads * 4;
    const int c    = h * 128 + d;
    const int slot_id = d_batch_slot_ids[m];

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    float* state = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    __nv_bfloat16* y_out = is_v ? v_out_bf16 : k_out_bf16;

    const float sw0 = sw[0 * channels + c];
    const float sw1 = sw[1 * channels + c];
    const float sw2 = sw[2 * channels + c];
    const float sw3 = sw[3 * channels + c];
    const float s0 = state[c * 3 + 0];
    const float s1 = state[c * 3 + 1];
    const float s2 = state[c * 3 + 2];

    const __nv_bfloat16* dw = dyn_w_kv + (size_t)(is_v * B + m) * out_rows + h * 4;
    const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
    const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                       (sw1 + bf16_to_f32(dw[1])) * s2  +
                       (sw2 + bf16_to_f32(dw[2])) * s1  +
                       (sw3 + bf16_to_f32(dw[3])) * s0;
    state[c * 3 + 0] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = cur;

    constexpr float INV_3 = 1.0f / 3.0f;
    const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
    const float sum_sq = block_sum<128>(val * val, smem);

    __nv_bfloat16 out_bf;
    if (!is_v) {
        float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
        if (clip > 1.0f) clip = 1.0f;
        out_bf = f32_to_bf16(val * clip);
    } else {
        const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
        out_bf = f32_to_bf16(val * inv_rms);
    }
    y_out[(size_t)m * channels + c] = out_bf;
}

__global__ void __launch_bounds__(256) sconv_static_batch_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ out,
    int B,
    const int32_t* __restrict__ d_batch_slot_ids,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= channels || m >= B) return;
    const int slot_id = d_batch_slot_ids[m];
    float* st = state_slots + ((size_t)slot_id * channels + c) * 3;
    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float cur = bf16_to_f32(x[(size_t)m * channels + c]);
    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    out[(size_t)m * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
    st[0] = s1; st[1] = s2; st[2] = cur;
}

__global__ void __launch_bounds__(256) sconv_static_add_batch_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state_slots,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    int B,
    const int32_t* __restrict__ d_batch_slot_ids,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= channels || m >= B) return;
    const int slot_id = d_batch_slot_ids[m];
    float* st = state_slots + ((size_t)slot_id * channels + c) * 3;
    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const size_t off = (size_t)m * channels + c;
    const float cur = bf16_to_f32(x[off]);
    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    const float y = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
    out_f32[off] = residual_f32[off] + y;
    st[0] = s1; st[1] = s2; st[2] = cur;
}

} // namespace

void launch_sconv_kv_write_batch_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    __nv_bfloat16* k_cache_slots,
    __nv_bfloat16* v_cache_slots,
    int B,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (B <= 0 || num_kv_heads <= 0) return;
    sconv_kv_write_batch_bf16_kernel<<<dim3(num_kv_heads, 2, B), 128, 0, stream>>>(
        k_in, v_in, k_sconv_w, v_sconv_w, k_conv_state_slots, v_conv_state_slots,
        k_cache_slots, v_cache_slots, B, d_batch_slot_ids, d_batch_pos,
        num_kv_heads, cache_slots, qk_clip_threshold, rms_eps);
}

void launch_sconv_dynamic_kv_write_int8_batch_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int B,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (B <= 0 || num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_small_m_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, B, hidden_size, out_rows);
    sconv_dynamic_kv_write_int8_batch_kernel<<<dim3(num_kv_heads, 2, B), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state_slots, v_conv_state_slots,
        k_cache_i8, v_cache_i8, k_scale, v_scale, k_blk_min, k_blk_max,
        B, d_batch_slot_ids, d_batch_pos, slot_kv_cap, num_kv_heads, cache_slots,
        qk_clip_threshold, rms_eps);
}

void launch_sconv_dynamic_kv_batch_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    __nv_bfloat16* dyn_w_scratch,
    __nv_bfloat16* k_out_bf16,
    __nv_bfloat16* v_out_bf16,
    int B,
    const int32_t* d_batch_slot_ids,
    int hidden_size,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (B <= 0 || num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_small_m_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, B, hidden_size, out_rows);
    sconv_dynamic_kv_batch_bf16_kernel<<<dim3(num_kv_heads, 2, B), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state_slots, v_conv_state_slots, k_out_bf16, v_out_bf16,
        B, d_batch_slot_ids, num_kv_heads, qk_clip_threshold, rms_eps);
}

void launch_sconv_static_batch_bf16(
    const __nv_bfloat16* x,
    const float* weight,
    float* state_slots,
    __nv_bfloat16* out,
    int B,
    const int32_t* d_batch_slot_ids,
    int channels,
    cudaStream_t stream)
{
    if (B <= 0 || channels <= 0) return;
    sconv_static_batch_bf16_kernel<<<dim3((channels + 255) / 256, B), 256, 0, stream>>>(
        x, weight, state_slots, out, B, d_batch_slot_ids, channels);
}

void launch_sconv_static_add_batch_f32(
    const __nv_bfloat16* x,
    const float* weight,
    float* state_slots,
    const float* residual_f32,
    float* out_f32,
    int B,
    const int32_t* d_batch_slot_ids,
    int channels,
    cudaStream_t stream)
{
    if (B <= 0 || channels <= 0) return;
    sconv_static_add_batch_f32_kernel<<<dim3((channels + 255) / 256, B), 256, 0, stream>>>(
        x, weight, state_slots, residual_f32, out_f32, B, d_batch_slot_ids, channels);
}

// ============================================================================
// Multi-Slot Batched Speculative Verify ShortConv + KV + Rollback Kernels
// ============================================================================
namespace {

__global__ void __launch_bounds__(128) sconv_kv_write_batch_verify_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    float* __restrict__ k_conv_pre_slots,
    float* __restrict__ v_conv_pre_slots,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    __nv_bfloat16* __restrict__ k_cache_slots,
    __nv_bfloat16* __restrict__ v_cache_slots,
    int num_groups,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_lens,
    const int32_t* __restrict__ d_batch_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int g    = blockIdx.z;
    if (g >= num_groups) return;
    const int d    = threadIdx.x;
    const int channels = num_kv_heads * 128;
    const int c    = h * 128 + d;
    const int slot_id = d_group_slots[g];
    const int off     = d_group_offs[g];
    const int len     = d_group_lens[g];

    const __nv_bfloat16* x_in = is_v ? v_in : k_in;
    const float* w = is_v ? v_sconv_w : k_sconv_w;
    float* state   = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    float* pre     = (is_v ? v_conv_pre_slots : k_conv_pre_slots) + (size_t)slot_id * channels * 3;
    float* hist    = is_v ? v_conv_hist : k_conv_hist;
    __nv_bfloat16* cache = is_v ? v_cache_slots : k_cache_slots;

    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    pre[c * 3 + 0] = s0;
    pre[c * 3 + 1] = s1;
    pre[c * 3 + 2] = s2;

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    for (int k = 0; k < len; ++k) {
        const int m = off + k;
        const int pos = d_batch_pos[m];
        const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
        hist[(size_t)m * channels + c] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        s0 = s1; s1 = s2; s2 = cur;

        const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
        const float sum_sq = block_sum<128>(val * val, smem);
        __nv_bfloat16 out_v;
        if (!is_v) {
            float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            out_v = f32_to_bf16(val * clip);
        } else {
            const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
            out_v = f32_to_bf16(val * inv_rms);
        }
        const int kv_slot = slot_id * cache_slots + (pos % cache_slots);
        cache[((size_t)kv_slot * num_kv_heads + h) * 128 + d] = out_v;
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(128) sconv_dynamic_kv_batch_verify_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    float* __restrict__ k_conv_pre_slots,
    float* __restrict__ v_conv_pre_slots,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    __nv_bfloat16* __restrict__ k_out_bf16,
    __nv_bfloat16* __restrict__ v_out_bf16,
    int total_M,
    int num_groups,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_lens,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int g    = blockIdx.z;
    if (g >= num_groups) return;
    const int d    = threadIdx.x;
    const int channels = num_kv_heads * 128;
    const int out_rows = num_kv_heads * 4;
    const int c    = h * 128 + d;
    const int slot_id = d_group_slots[g];
    const int off     = d_group_offs[g];
    const int len     = d_group_lens[g];

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    float* state = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    float* pre   = (is_v ? v_conv_pre_slots : k_conv_pre_slots) + (size_t)slot_id * channels * 3;
    float* hist  = is_v ? v_conv_hist : k_conv_hist;
    __nv_bfloat16* y_out = is_v ? v_out_bf16 : k_out_bf16;

    const float sw0 = sw[0 * channels + c];
    const float sw1 = sw[1 * channels + c];
    const float sw2 = sw[2 * channels + c];
    const float sw3 = sw[3 * channels + c];
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    pre[c * 3 + 0] = s0;
    pre[c * 3 + 1] = s1;
    pre[c * 3 + 2] = s2;

    constexpr float INV_3 = 1.0f / 3.0f;
    for (int k = 0; k < len; ++k) {
        const int m = off + k;
        const __nv_bfloat16* dw = dyn_w_kv + (size_t)(is_v * total_M + m) * out_rows + h * 4;
        const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
        hist[(size_t)m * channels + c] = cur;
        const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                           (sw1 + bf16_to_f32(dw[1])) * s2  +
                           (sw2 + bf16_to_f32(dw[2])) * s1  +
                           (sw3 + bf16_to_f32(dw[3])) * s0;
        s0 = s1; s1 = s2; s2 = cur;

        const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
        const float sum_sq = block_sum<128>(val * val, smem);
        __nv_bfloat16 out_bf;
        if (!is_v) {
            float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            out_bf = f32_to_bf16(val * clip);
        } else {
            const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
            out_bf = f32_to_bf16(val * inv_rms);
        }
        y_out[(size_t)m * channels + c] = out_bf;
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(128) sconv_dynamic_kv_write_int8_batch_verify_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ k_sconv_static,
    const float* __restrict__ v_sconv_static,
    const __nv_bfloat16* __restrict__ dyn_w_kv,
    float* __restrict__ k_conv_state_slots,
    float* __restrict__ v_conv_state_slots,
    float* __restrict__ k_conv_pre_slots,
    float* __restrict__ v_conv_pre_slots,
    float* __restrict__ k_conv_hist,
    float* __restrict__ v_conv_hist,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int total_M,
    int num_groups,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_lens,
    const int32_t* __restrict__ d_batch_pos,
    int slot_kv_cap,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps)
{
    __shared__ float smem[4];
    const int h    = blockIdx.x;
    const int is_v = blockIdx.y;
    const int g    = blockIdx.z;
    if (g >= num_groups) return;
    const int d    = threadIdx.x;
    const int grp  = d >> 5;
    const int lane = d & 31;
    const int channels = num_kv_heads * 128;
    const int out_rows = num_kv_heads * 4;
    const int c    = h * 128 + d;
    const int slot_id = d_group_slots[g];
    const int off     = d_group_offs[g];
    const int len     = d_group_lens[g];

    const __nv_bfloat16* x_in = is_v ? v_raw : k_raw;
    const float* sw = is_v ? v_sconv_static : k_sconv_static;
    float* state = (is_v ? v_conv_state_slots : k_conv_state_slots) + (size_t)slot_id * channels * 3;
    float* pre   = (is_v ? v_conv_pre_slots : k_conv_pre_slots) + (size_t)slot_id * channels * 3;
    float* hist  = is_v ? v_conv_hist : k_conv_hist;
    int8_t* cache_i8     = is_v ? v_cache_i8 : k_cache_i8;
    __nv_bfloat16* scale = is_v ? v_scale : k_scale;

    const float sw0 = sw[0 * channels + c];
    const float sw1 = sw[1 * channels + c];
    const float sw2 = sw[2 * channels + c];
    const float sw3 = sw[3 * channels + c];
    float s0 = state[c * 3 + 0];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    pre[c * 3 + 0] = s0;
    pre[c * 3 + 1] = s1;
    pre[c * 3 + 2] = s2;

    constexpr float INV_3 = 1.0f / 3.0f;
    for (int k = 0; k < len; ++k) {
        const int m = off + k;
        const int pos = d_batch_pos[m];
        const int phys_pos = slot_id * slot_kv_cap + pos;
        const __nv_bfloat16* dw = dyn_w_kv + (size_t)(is_v * total_M + m) * out_rows + h * 4;
        const float cur = bf16_to_f32(x_in[(size_t)m * channels + c]);
        hist[(size_t)m * channels + c] = cur;
        const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                           (sw1 + bf16_to_f32(dw[1])) * s2  +
                           (sw2 + bf16_to_f32(dw[2])) * s1  +
                           (sw3 + bf16_to_f32(dw[3])) * s0;
        s0 = s1; s1 = s2; s2 = cur;

        const float val = bf16_to_f32(f32_to_bf16((conv + cur) * INV_3));
        const float sum_sq = block_sum<128>(val * val, smem);
        float out_f;
        if (!is_v) {
            float clip = qk_clip_threshold / (sqrtf(sum_sq) + 1e-6f);
            if (clip > 1.0f) clip = 1.0f;
            out_f = bf16_to_f32(f32_to_bf16(val * clip));
        } else {
            const float inv_rms = rsqrtf(sum_sq / 128.0f + rms_eps);
            out_f = bf16_to_f32(f32_to_bf16(val * inv_rms));
        }
        const float amax = warp_max(fabsf(out_f));
        const float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        const int qv     = static_cast<int>(rintf(fminf(fmaxf(out_f * inv, -127.0f), 127.0f)));
        if (phys_pos < cache_slots) {
            const size_t dst_head = (size_t)phys_pos * num_kv_heads + h;
            cache_i8[dst_head * 128 + d] = static_cast<int8_t>(qv);
            if (lane == 0) scale[dst_head * 4 + grp] = f32_to_bf16(sc);
            if (!is_v && k_blk_min != nullptr && k_blk_max != nullptr) {
                const int blk = phys_pos / INK2_SPARSE_BLK;
                const size_t out_off = ((size_t)blk * num_kv_heads + h) * 128 + d;
                const float dq = float(qv) * bf16_to_f32(f32_to_bf16(sc));
                if ((pos % INK2_SPARSE_BLK) == 0) {
                    k_blk_min[out_off] = f32_to_bf16(dq);
                    k_blk_max[out_off] = f32_to_bf16(dq);
                } else {
                    const float cur_mn = bf16_to_f32(k_blk_min[out_off]);
                    const float cur_mx = bf16_to_f32(k_blk_max[out_off]);
                    if (dq < cur_mn) k_blk_min[out_off] = f32_to_bf16(dq);
                    if (dq > cur_mx) k_blk_max[out_off] = f32_to_bf16(dq);
                }
            }
        }
    }
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(256) sconv_static_batch_verify_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state_slots,
    float* __restrict__ pre_slots,
    float* __restrict__ hist,
    __nv_bfloat16* __restrict__ out,
    int num_groups,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_lens,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (c >= channels || g >= num_groups) return;
    const int slot_id = d_group_slots[g];
    const int off     = d_group_offs[g];
    const int len     = d_group_lens[g];
    float* st  = state_slots + ((size_t)slot_id * channels + c) * 3;
    float* pre = pre_slots   + ((size_t)slot_id * channels + c) * 3;
    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    float s0 = st[0], s1 = st[1], s2 = st[2];
    pre[0] = s0; pre[1] = s1; pre[2] = s2;
    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    for (int k = 0; k < len; ++k) {
        const int m = off + k;
        const float cur = bf16_to_f32(x[(size_t)m * channels + c]);
        hist[(size_t)m * channels + c] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)m * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
        s0 = s1; s1 = s2; s2 = cur;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

__global__ void __launch_bounds__(256) sconv_static_add_batch_verify_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state_slots,
    float* __restrict__ pre_slots,
    float* __restrict__ hist,
    const float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    int num_groups,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_lens,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (c >= channels || g >= num_groups) return;
    const int slot_id = d_group_slots[g];
    const int off     = d_group_offs[g];
    const int len     = d_group_lens[g];
    float* st  = state_slots + ((size_t)slot_id * channels + c) * 3;
    float* pre = pre_slots   + ((size_t)slot_id * channels + c) * 3;
    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    float s0 = st[0], s1 = st[1], s2 = st[2];
    pre[0] = s0; pre[1] = s1; pre[2] = s2;
    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    for (int k = 0; k < len; ++k) {
        const int m = off + k;
        const size_t moff = (size_t)m * channels + c;
        const float cur = bf16_to_f32(x[moff]);
        hist[moff] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        const float y = bf16_to_f32(f32_to_bf16((conv + cur) * INV_SQRT5));
        out_f32[moff] = residual_f32[moff] + y;
        s0 = s1; s1 = s2; s2 = cur;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

__global__ void __launch_bounds__(256) sconv_commit_state_multi_slot_kernel(
    const SconvCommitEntry* __restrict__ entries,
    int num_entries,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_offs,
    const int32_t* __restrict__ d_group_accepted,
    int num_groups)
{
    const int e_idx = blockIdx.y;
    const int g     = blockIdx.z;
    if (e_idx >= num_entries || g >= num_groups) return;
    const SconvCommitEntry e = entries[e_idx];
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= e.channels) return;
    const int slot_id = d_group_slots[g];
    const int row_off = d_group_offs[g];
    const int num_acc = d_group_accepted[g];
    float* dst       = e.state_out + ((size_t)slot_id * e.channels + c) * 3;
    const float* pre = e.pre_state + ((size_t)slot_id * e.channels + c) * 3;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = num_acc + k;
        dst[k] = (idx < 3) ? pre[idx]
                           : e.hist[static_cast<size_t>(row_off + idx - 3) * e.channels + c];
    }
}

} // namespace

void launch_sconv_kv_write_batch_verify_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    float* k_conv_pre_slots,
    float* v_conv_pre_slots,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* k_cache_slots,
    __nv_bfloat16* v_cache_slots,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    const int32_t* d_batch_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (num_groups <= 0 || num_kv_heads <= 0) return;
    sconv_kv_write_batch_verify_bf16_kernel<<<dim3(num_kv_heads, 2, num_groups), 128, 0, stream>>>(
        k_in, v_in, k_sconv_w, v_sconv_w,
        k_conv_state_slots, v_conv_state_slots,
        k_conv_pre_slots, v_conv_pre_slots,
        k_conv_hist, v_conv_hist,
        k_cache_slots, v_cache_slots,
        num_groups, d_group_slots, d_group_offs, d_group_lens, d_batch_pos,
        num_kv_heads, cache_slots, qk_clip_threshold, rms_eps);
}

void launch_sconv_dynamic_kv_batch_verify_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    float* k_conv_pre_slots,
    float* v_conv_pre_slots,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    __nv_bfloat16* k_out_bf16,
    __nv_bfloat16* v_out_bf16,
    int total_M,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int hidden_size,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (total_M <= 0 || num_groups <= 0 || num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_small_m_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, total_M, hidden_size, out_rows);
    sconv_dynamic_kv_batch_verify_bf16_kernel<<<dim3(num_kv_heads, 2, num_groups), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state_slots, v_conv_state_slots,
        k_conv_pre_slots, v_conv_pre_slots,
        k_conv_hist, v_conv_hist,
        k_out_bf16, v_out_bf16,
        total_M, num_groups, d_group_slots, d_group_offs, d_group_lens,
        num_kv_heads, qk_clip_threshold, rms_eps);
}

void launch_sconv_dynamic_kv_write_int8_batch_verify_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    float* k_conv_pre_slots,
    float* v_conv_pre_slots,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int total_M,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream)
{
    if (total_M <= 0 || num_groups <= 0 || num_kv_heads <= 0 || hidden_size <= 0) return;
    const int out_rows = num_kv_heads * 4;
    sconv_dyn_proj_kv_small_m_kernel<<<dim3(out_rows, 2), 128, 0, stream>>>(
        k_in_norm, v_in_norm, k_proj_w, v_proj_w, dyn_w_scratch, total_M, hidden_size, out_rows);
    sconv_dynamic_kv_write_int8_batch_verify_kernel<<<dim3(num_kv_heads, 2, num_groups), 128, 0, stream>>>(
        k_raw, v_raw, k_sconv_static, v_sconv_static, dyn_w_scratch,
        k_conv_state_slots, v_conv_state_slots,
        k_conv_pre_slots, v_conv_pre_slots,
        k_conv_hist, v_conv_hist,
        k_cache_i8, v_cache_i8, k_scale, v_scale, k_blk_min, k_blk_max,
        total_M, num_groups, d_group_slots, d_group_offs, d_group_lens, d_batch_pos,
        slot_kv_cap, num_kv_heads, cache_slots, qk_clip_threshold, rms_eps);
}

void launch_sconv_static_batch_verify_bf16(
    const __nv_bfloat16* x,
    const float* weight,
    float* state_slots,
    float* pre_slots,
    float* hist,
    __nv_bfloat16* out,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int channels,
    cudaStream_t stream)
{
    if (num_groups <= 0 || channels <= 0) return;
    sconv_static_batch_verify_bf16_kernel<<<dim3((channels + 255) / 256, num_groups), 256, 0, stream>>>(
        x, weight, state_slots, pre_slots, hist, out,
        num_groups, d_group_slots, d_group_offs, d_group_lens, channels);
}

void launch_sconv_static_add_batch_verify_f32(
    const __nv_bfloat16* x,
    const float* weight,
    float* state_slots,
    float* pre_slots,
    float* hist,
    const float* residual_f32,
    float* out_f32,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int channels,
    cudaStream_t stream)
{
    if (num_groups <= 0 || channels <= 0) return;
    sconv_static_add_batch_verify_f32_kernel<<<dim3((channels + 255) / 256, num_groups), 256, 0, stream>>>(
        x, weight, state_slots, pre_slots, hist, residual_f32, out_f32,
        num_groups, d_group_slots, d_group_offs, d_group_lens, channels);
}

void launch_sconv_commit_state_multi_slot(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_accepted,
    int num_groups,
    cudaStream_t stream)
{
    if (d_entries == nullptr || num_entries <= 0 || max_channels <= 0 || num_groups <= 0) return;
    dim3 grid((max_channels + 255) / 256, num_entries, num_groups);
    sconv_commit_state_multi_slot_kernel<<<grid, 256, 0, stream>>>(
        d_entries, num_entries, d_group_slots, d_group_offs, d_group_accepted, num_groups);
}

} // namespace inkling2
} // namespace hf
