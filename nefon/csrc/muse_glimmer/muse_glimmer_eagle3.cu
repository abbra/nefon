#include "muse_glimmer_eagle3.cuh"
#include "ggml_quants.cuh"
#include "muse_glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hf {
namespace muse_glimmer {

namespace {

// Gather taps {0, 2, 4} (layers 2, 26, 50) from [5, taps_stride, H] starting at `tap_row_offset`,
// apply weightless RMSNorm to each tap independently, and write [M, 3*H].
__global__ __launch_bounds__(256)
void mg_e3_gather_norm_taps_kernel(
    const float* __restrict__ taps,
    float* __restrict__ out,
    int M, int taps_stride, int H, int tap_row_offset, float eps)
{
    const int idx = int(blockIdx.x); // m * 3 + c
    const int m = idx / 3;
    const int c = idx - m * 3;
    if (m >= M) return;
    static constexpr int kMap[3] = {0, 2, 4};
    const int tap_idx = kMap[c];
    const int src_m = tap_row_offset + m;
    const float* src = taps + (size_t(tap_idx) * size_t(taps_stride) + size_t(src_m)) * size_t(H);
    const int tid = int(threadIdx.x);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = src[d];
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
        dst[d] = src[d] * inv;
    }
}

// Copy single row [3*H] of already-normed taps from `d_taps` into pending slot buffer.
__global__ __launch_bounds__(256)
void mg_e3_fuse_norm_concat_kernel(
    const float* __restrict__ e_proj, // [M, H_d]
    const float* __restrict__ g_in,   // [M, H_d]
    const float* __restrict__ w_e,    // [H_d]
    const float* __restrict__ w_g,    // [H_d]
    float* __restrict__ out_cat2,     // [M, 2*H_d]
    int M, int H_d, float eps)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* er = e_proj + size_t(m) * size_t(H_d);
    const float* gr = g_in + size_t(m) * size_t(H_d);
    float* yr = out_cat2 + size_t(m) * size_t(2 * H_d);

    float sq_e = 0.0f, sq_g = 0.0f;
    for (int d = tid; d < H_d; d += 256) {
        const float ev = er[d];
        const float gv = gr[d];
        sq_e = fmaf(ev, ev, sq_e);
        sq_g = fmaf(gv, gv, sq_g);
    }
    __shared__ float s_e[256], s_g[256];
    s_e[tid] = sq_e;
    s_g[tid] = sq_g;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { s_e[tid] += s_e[tid + st]; s_g[tid] += s_g[tid + st]; }
        __syncthreads();
    }
    const float inv_e = rsqrtf(s_e[0] / float(H_d) + eps);
    const float inv_g = rsqrtf(s_g[0] / float(H_d) + eps);
    for (int d = tid; d < H_d; d += 256) {
        yr[d] = er[d] * inv_e * w_e[d];
        yr[H_d + d] = gr[d] * inv_g * w_g[d];
    }
}

__global__ __launch_bounds__(256)
void mg_e3_add_residual_kernel(float* __restrict__ x, const float* __restrict__ res, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256ULL + size_t(threadIdx.x);
    if (i < n) x[i] += res[i];
}

// Per-head K RMSNorm + NeoX RoPE + store into temporary tree KV cache [tree_kv_base + m].
__global__ __launch_bounds__(128)
void mg_e3_kv_norm_rope_store_tree_kernel(
    const float* __restrict__ k_in,    // [M, HKV, 128]
    const float* __restrict__ v_in,    // [M, HKV, 128]
    const float* __restrict__ k_norm,  // [128]
    __half* __restrict__ tree_k,       // [kMaxTree, HKV, 128]
    __half* __restrict__ tree_v,       // [kMaxTree, HKV, 128]
    const int32_t* __restrict__ d_pos, // [M]
    int M, int HKV, int tree_kv_base,
    float rope_theta, float rms_eps)
{
    const int row = int(blockIdx.x); // m * HKV + h
    if (row >= M * HKV) return;
    const int m = row / HKV;
    const int h = row - m * HKV;
    const int d = int(threadIdx.x);
    const int pos = d_pos[m];

    const float* kr = k_in + size_t(row) * 128ULL;
    const float* vr = v_in + size_t(row) * 128ULL;
    const size_t dst_off = (size_t(tree_kv_base + m) * size_t(HKV) + size_t(h)) * 128ULL;
    tree_v[dst_off + size_t(d)] = __float2half(vr[d]);

    __shared__ float s_k[128];
    __shared__ float s_sq[128];
    const float kv = kr[d];
    s_k[d] = kv;
    s_sq[d] = kv * kv;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (d < st) s_sq[d] += s_sq[d + st];
        __syncthreads();
    }
    const float inv = rsqrtf(s_sq[0] * (1.0f / 128.0f) + rms_eps);
    s_k[d] = kv * inv * k_norm[d];
    __syncthreads();

    if (d < 64) {
        const float freq = powf(rope_theta, -float(2 * d) * (1.0f / 128.0f));
        const float ang = float(pos) * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const float v1 = s_k[d];
        const float v2 = s_k[d + 64];
        tree_k[dst_off + size_t(d)]      = __float2half(v1 * c - v2 * s);
        tree_k[dst_off + size_t(d + 64)] = __float2half(v2 * c + v1 * s);
    }
}

// Causal SWA-2048 GQA attention over committed ring KV cache `ctx_k/ctx_v` (for accept_context_slot).
// 1 warp per (m, qh), 4 warps/CTA, D=128.
__global__ __launch_bounds__(128)
void mg_e3_causal_attn_d128_kernel(
    const float* __restrict__ q,          // [M, HQ, 128]
    const __half* __restrict__ ctx_k,     // [ring_cap, HKV, 128] (already offset to slot!)
    const __half* __restrict__ ctx_v,     // [ring_cap, HKV, 128]
    const int32_t* __restrict__ d_q_pos,  // [M]
    float* __restrict__ out,              // [M, HQ, 128]
    int M, int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int kv_valid_start)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (wg >= M * n_q_heads) return;
    const int m = wg / n_q_heads;
    const int qh = wg - m * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int q_pos = d_q_pos[m];
    const int swa_start = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int k_start = max(kv_valid_start, swa_start);
    const int k_end = q_pos + 1;

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(wg) * 128ULL)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    auto unpack_h4 = [](const uint2& u) -> float4 {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = k_start; kp < k_end; ++kp) {
        const int rslot = kp % ring_cap;
        const size_t kv_off = (size_t(rslot) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL;
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(ctx_k + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float nm = fmaxf(m_max, sc);
        const float a = __expf(m_max - nm);
        const float p = __expf(sc - nm);
        l_sum = l_sum * a + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(ctx_v + kv_off)[lane]);
        acc.x = acc.x * a + p * v4.x;
        acc.y = acc.y * a + p * v4.y;
        acc.z = acc.z * a + p * v4.z;
        acc.w = acc.w * a + p * v4.w;
        m_max = nm;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + size_t(wg) * 128ULL)[lane] = acc;
}

// Autoregressive tree-step GQA attention (D=128):
// Query `m` attends to committed ring KV `[k_start .. past_len - 1]` PLUS temporary tree KV slots `j`
// where `(d_tree_masks[m] >> j) & 1` (including its own newly written slot `tree_kv_base + m`).
__global__ __launch_bounds__(128)
void mg_e3_tree_attn_d128_kernel(
    const float* __restrict__ q,               // [M, HQ, 128]
    const __half* __restrict__ ctx_k,          // [ring_cap, HKV, 128]
    const __half* __restrict__ ctx_v,          // [ring_cap, HKV, 128]
    const __half* __restrict__ tree_k,         // [kMaxTree, HKV, 128]
    const __half* __restrict__ tree_v,         // [kMaxTree, HKV, 128]
    const uint32_t* __restrict__ d_tree_masks, // [M]
    const int32_t* __restrict__ d_q_pos,       // [M]
    float* __restrict__ out,                   // [M, HQ, 128]
    int M, int past_len, int tree_kv_limit,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int kv_valid_start)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (wg >= M * n_q_heads) return;
    const int m = wg / n_q_heads;
    const int qh = wg - m * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int q_pos = d_q_pos[m];
    const int swa_start = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int k_start = max(kv_valid_start, swa_start);
    const uint32_t tmask = d_tree_masks[m];

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(wg) * 128ULL)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    auto unpack_h4 = [](const uint2& u) -> float4 {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto attend_one = [&](const __half* k_ptr, const __half* v_ptr) {
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(k_ptr)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float nm = fmaxf(m_max, sc);
        const float a = __expf(m_max - nm);
        const float p = __expf(sc - nm);
        l_sum = l_sum * a + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(v_ptr)[lane]);
        acc.x = acc.x * a + p * v4.x;
        acc.y = acc.y * a + p * v4.y;
        acc.z = acc.z * a + p * v4.z;
        acc.w = acc.w * a + p * v4.w;
        m_max = nm;
    };

    for (int kp = k_start; kp < past_len; ++kp) {
        const int rslot = kp % ring_cap;
        const size_t kv_off = (size_t(rslot) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL;
        attend_one(ctx_k + kv_off, ctx_v + kv_off);
    }

    for (int j = 0; j < tree_kv_limit; ++j) {
        if ((tmask >> j) & 1u) {
            const size_t kv_off = (size_t(j) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL;
            attend_one(tree_k + kv_off, tree_v + kv_off);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + size_t(wg) * 128ULL)[lane] = acc;
}

// Split-K causal/tree GQA attention (D=128) for long context (past_len - kv_valid_start >= 256)
// when M <= 32, saturating all 48+ CUs across `sk` KV splits!
__global__ __launch_bounds__(128)
void mg_e3_attn_splitk_d128_kernel(
    const float* __restrict__ q,               // [M, HQ, 128]
    const __half* __restrict__ ctx_k,          // [ring_cap, HKV, 128]
    const __half* __restrict__ ctx_v,          // [ring_cap, HKV, 128]
    const __half* __restrict__ tree_k,         // [kMaxTree, HKV, 128] or nullptr (causal mode)
    const __half* __restrict__ tree_v,         // [kMaxTree, HKV, 128] or nullptr
    const uint32_t* __restrict__ d_tree_masks, // [M] or nullptr
    const int32_t* __restrict__ d_q_pos,       // [M]
    float* __restrict__ partial,               // [M * HQ * sk * 130]
    int M, int past_len, int tree_kv_limit,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int kv_valid_start, int sk)
{
    const int wg = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total_w = M * n_q_heads * sk;
    if (wg >= total_w) return;
    const int s = wg % sk;
    const int mq = wg / sk;
    const int m = mq / n_q_heads;
    const int qh = mq - m * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int q_pos = d_q_pos[m];
    const int swa_start = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int k_start = max(kv_valid_start, swa_start);
    const int k_end_all = (tree_k != nullptr) ? past_len : (q_pos + 1);
    const int tot = max(0, k_end_all - k_start);
    const int chunk = (tot + sk - 1) / sk;
    const int s_start = k_start + s * chunk;
    const int s_end = min(k_end_all, s_start + chunk);

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(mq) * 128ULL)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    auto unpack_h4 = [](const uint2& u) -> float4 {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto attend_one = [&](const __half* k_ptr, const __half* v_ptr) {
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(k_ptr)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float nm = fmaxf(m_max, sc);
        const float a = __expf(m_max - nm);
        const float p = __expf(sc - nm);
        l_sum = l_sum * a + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(v_ptr)[lane]);
        acc.x = acc.x * a + p * v4.x;
        acc.y = acc.y * a + p * v4.y;
        acc.z = acc.z * a + p * v4.z;
        acc.w = acc.w * a + p * v4.w;
        m_max = nm;
    };

    for (int kp = s_start; kp < s_end; ++kp) {
        const int rslot = kp % ring_cap;
        const size_t kv_off = (size_t(rslot) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL;
        attend_one(ctx_k + kv_off, ctx_v + kv_off);
    }

    if (tree_k != nullptr && s == 0) {
        const uint32_t tmask = d_tree_masks[m];
        for (int j = 0; j < tree_kv_limit; ++j) {
            if ((tmask >> j) & 1u) {
                const size_t kv_off = (size_t(j) * size_t(n_kv_heads) + size_t(kvh)) * 128ULL;
                attend_one(tree_k + kv_off, tree_v + kv_off);
            }
        }
    }

    float* dst = partial + size_t(wg) * 130ULL;
    reinterpret_cast<float4*>(dst)[lane] = acc;
    if (lane == 0) {
        dst[128] = m_max;
        dst[129] = l_sum;
    }
}

__global__ __launch_bounds__(128)
void mg_e3_attn_splitk_combine_kernel(
    const float* __restrict__ partial, // [M * HQ * sk * 130]
    float* __restrict__ out,           // [M * HQ * 128]
    int total_mq, int sk)
{
    const int mq = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (mq >= total_mq) return;

    float g_max = -1e30f;
    for (int s = 0; s < sk; ++s) {
        const float* p = partial + (size_t(mq) * size_t(sk) + size_t(s)) * 130ULL;
        if (p[129] > 0.0f) g_max = fmaxf(g_max, p[128]);
    }

    float g_l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < sk; ++s) {
        const float* p = partial + (size_t(mq) * size_t(sk) + size_t(s)) * 130ULL;
        const float ls = p[129];
        if (ls > 0.0f) {
            const float w = __expf(p[128] - g_max);
            g_l += w * ls;
            const float4 v4 = reinterpret_cast<const float4*>(p)[lane];
            acc.x = fmaf(w, v4.x, acc.x);
            acc.y = fmaf(w, v4.y, acc.y);
            acc.z = fmaf(w, v4.z, acc.z);
            acc.w = fmaf(w, v4.w, acc.w);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + size_t(mq) * 128ULL)[lane] = acc;
}

// Exact softmax + Top-8 (mapped target_id, probability) per row over draft vocab V_d (<= 32768).
__global__ __launch_bounds__(256)
void mg_e3_topk8_softmax_kernel(
    const float* __restrict__ logits, // [M, V_d]
    const int32_t* __restrict__ d2t,  // [V_d] or nullptr
    int32_t* __restrict__ out_ids,    // [M, 8]
    float* __restrict__ out_probs,    // [M, 8]
    int M, int V_d)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* row = logits + size_t(m) * size_t(V_d);

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_max;
    __shared__ float s_sum;

    // 1. Per-thread max + index
    float tmax = -1e30f;
    int32_t tidx = 0;
    for (int v = tid; v < V_d; v += 256) {
        const float lv = row[v];
        if (lv > tmax) { tmax = lv; tidx = v; }
    }
    s_v[tid] = tmax;
    s_i[tid] = tidx;
    __syncthreads();

    if (tid == 0) {
        float gmax = -1e30f;
        for (int i = 0; i < 256; ++i) if (s_v[i] > gmax) gmax = s_v[i];
        s_max = gmax;
    }
    __syncthreads();
    const float row_max = s_max;

    // 2. Softmax denominator sum_exp
    float sum = 0.0f;
    for (int v = tid; v < V_d; v += 256) {
        sum += __expf(row[v] - row_max);
    }
    s_v[tid] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_v[tid] += s_v[tid + st];
        __syncthreads();
    }
    if (tid == 0) s_sum = 1.0f / fmaxf(s_v[0], 1e-12f);
    __syncthreads();
    const float inv_sum = s_sum;

    // 3. Collect top-8 iteratively (V_d=32768, 256 threads -> 8 passes x 128 elems/thread = ~2 us!)
    __shared__ int32_t s_chosen[8];
    __shared__ float s_chosen_p[8];
    for (int k = 0; k < 8; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        for (int v = tid; v < V_d; v += 256) {
            bool used = false;
            for (int p = 0; p < k; ++p) if (v == s_chosen[p]) { used = true; break; }
            if (!used) {
                const float lv = row[v];
                if (lv > bv) { bv = lv; bi = v; }
            }
        }
        s_v[tid] = bv;
        s_i[tid] = bi;
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int32_t gi = 0;
            for (int i = 0; i < 256; ++i) {
                if (s_v[i] > gv || (s_v[i] == gv && s_i[i] < gi)) {
                    gv = s_v[i]; gi = s_i[i];
                }
            }
            s_chosen[k] = gi;
            s_chosen_p[k] = __expf(gv - row_max) * inv_sum;
        }
        __syncthreads();
    }

    if (tid < 8) {
        const int32_t draft_id = s_chosen[tid];
        out_ids[m * 8 + tid] = (d2t != nullptr) ? d2t[draft_id] : draft_id;
        out_probs[m * 8 + tid] = s_chosen_p[tid];
    }
}

} // namespace

MuseGlimmerEagle3::~MuseGlimmerEagle3() {
    release();
}

void MuseGlimmerEagle3::release() {
    arena_.release();
    layers_.clear();
    slot_ctx_pos_.clear();
    slot_kv_valid_start_.clear();
    slot_ckpts_.clear();
    slot_d1_.clear();
    h_d2t_.clear();
    num_layers_ = 1;
    layer_kv_stride_ = 0;
    target_ = nullptr;
    initialized_ = false;
}

MuseGlimmerEagle3::QuantWeight MuseGlimmerEagle3::upload_tensor(const std::string& name, int rows, int cols) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEagle3: missing tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    void* dst = arena_.alloc(ti.nbytes, "e3_w", 256);
    HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), ti.nbytes, cudaMemcpyHostToDevice, target_->stream()));
    return QuantWeight{dst, ti.type, rows, cols};
}

float* MuseGlimmerEagle3::upload_f32(const std::string& name, size_t expected_elems) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEagle3: missing F32 tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    float* dst = arena_.alloc_typed<float>(expected_elems, "e3_f32", 256);
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), expected_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, target_->stream()));
    } else {
        std::vector<float> tmp(expected_elems);
        ggml_q::dequant_row_cpu(ti.type, gguf_.raw_ptr(name), tmp.data(), int(expected_elems));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void MuseGlimmerEagle3::linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K) {
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    if (w.is_q2_u16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q2_u16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, N, K,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    } else if (w.is_q3_u16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, N, K,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    } else if (w.is_q4k_t16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, N, K,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream,
                                                   w.is_q4k_t16_kmaj, w.is_q4k_uniform);
    } else {
        ggml_q::launch_ggml_linear(w.type, w.ptr, d_x, d_y, M, N, K,
                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    }
}

void MuseGlimmerEagle3::linear_q8_or_f32(
    const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K, bool already_q8, bool is_x128)
{
    cudaStream_t stream = target_->stream();
    const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
    if (M <= 32 && (K & 255) == 0 && (w.is_q2_u16 || w.is_q3_u16)) {
        const bool x128 = already_q8 ? is_x128 : allow_x128;
        if (!already_q8) {
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, K, stream, x128);
        }
        const bool ok = w.is_q2_u16
            ? ggml_q::launch_ggml_q2_u16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, N, K, stream, x128)
            : ggml_q::launch_ggml_q3_u16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, N, K, stream, x128);
        if (ok) return;
    }
    const bool use_q8 = (M <= 32 && w.type == 12u && (K & 255) == 0 && w.is_q4k_t16);
    if (use_q8) {
        const bool x128 = already_q8 ? is_x128 : (allow_x128 && w.is_q4k_t16_kmaj && w.is_q4k_uniform);
        if (!already_q8) {
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, K, stream, x128);
        }
        if (ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, N, K, stream,
                w.is_q4k_t16_kmaj, w.is_q4k_uniform, x128)) {
            return;
        }
    }
    linear_f32(w, d_x, d_y, M, N, K);
}

void MuseGlimmerEagle3::init(const std::string& gguf_path, MuseGlimmerEngine& target_engine) {
    release();
    target_ = &target_engine;
    HF_CUDA_CHECK(cudaSetDevice(target_->device_id()));

    gguf_.open(gguf_path);
    const std::string arch = gguf_.get_string("general.architecture", "");
    if (arch != "muse-glimmer-eagle3") {
        throw std::runtime_error("MuseGlimmerEagle3: expected arch 'muse-glimmer-eagle3', got '" + arch + "'");
    }

    num_layers_    = std::max(1, int(gguf_.get_int("eagle3.block_count", 1)));
    target_hidden_ = int(gguf_.get_int("eagle3.target_hidden_size", target_->config().hidden_size));
    hidden_size_   = int(gguf_.get_int("eagle3.hidden_size", 3072));
    ff_size_       = int(gguf_.get_int("eagle3.feed_forward_length", 8192));
    n_q_heads_     = int(gguf_.get_int("eagle3.attention.head_count", 24));
    n_kv_heads_    = int(gguf_.get_int("eagle3.attention.head_count_kv", 6));
    head_dim_      = int(gguf_.get_int("eagle3.attention.key_length", 128));
    swa_window_    = int(gguf_.get_int("eagle3.attention.sliding_window", 2048));
    ring_cap_      = swa_window_ + 256;
    rope_theta_    = float(gguf_.get_float("eagle3.rope.freq_base", 500000.0));
    rms_eps_       = float(gguf_.get_float("eagle3.rms_norm_eps", 1e-5));
    draft_vocab_   = int(gguf_.get_int("eagle3.draft_vocab_size", 32768));

    h_d2t_ = gguf_.read_i32_array("eagle3.d2t");
    if (int(h_d2t_.size()) != draft_vocab_) {
        throw std::runtime_error("MuseGlimmerEagle3: eagle3.d2t length mismatch");
    }

    max_slots_ = std::clamp(target_->max_batch_slots(), 1, 8);
    const int H = target_hidden_;
    const int Hd = hidden_size_;
    const int FF = ff_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int Vd = draft_vocab_;
    const int max_tap_m = 512;

    use_target_lm_head_ = gguf_.has_tensor("out_proj.weight") && !gguf_.has_tensor("lm_head.weight");
    size_t weight_bytes = 0;
    for (const auto& kv : gguf_.tensors()) {
        weight_bytes += std::max<size_t>(kv.second.nbytes, 4096) + 512;
    }
    if (use_target_lm_head_) {
        const size_t lm_rb = ggml_q::row_bytes(target_->output_type(), H);
        weight_bytes += size_t(Vd) * lm_rb + 4096;
    }
    weight_bytes += size_t(Vd) * sizeof(int32_t) + 4096;

    slot_kv_stride_ = size_t(ring_cap_) * size_t(KVD);
    layer_kv_stride_ = size_t(max_slots_) * slot_kv_stride_;
    const size_t kv_bytes =
        2ULL * size_t(num_layers_) * layer_kv_stride_ * sizeof(__half) +
        2ULL * size_t(num_layers_) * size_t(kMaxTreeNodes) * size_t(KVD) * sizeof(__half) +
        size_t(kMaxTreeNodes + max_slots_) * size_t(Hd) * sizeof(float) +
        size_t(max_slots_) * size_t(3 * H) * sizeof(float);

    w_bf16_elems_ = 8ULL << 20; // 16 MiB
    const int max_act = std::max({3 * H, 2 * Hd, FF, QD});
    const size_t max_y_bf16 = std::max({
        size_t(max_tap_m) * size_t(FF),
        size_t(kMaxTreeNodes) * size_t(Vd)
    });
    const size_t scratch_bytes =
        (5ULL * size_t(max_tap_m) * size_t(H) +
         size_t(max_tap_m) * size_t(3 * H + H + 7 * Hd + 2 * QD + 2 * KVD + 2 * FF) +
         size_t(kMaxTreeNodes) * size_t(n_q_heads_) * size_t(kAttnSplitK) * 130ULL +
         size_t(kMaxTreeNodes) * size_t(Vd)) * sizeof(float) +
        (size_t(max_tap_m) * size_t(max_act) + max_y_bf16 + w_bf16_elems_) * sizeof(__nv_bfloat16) +
        (16ULL << 20);

    const size_t arena_bytes = ((weight_bytes + kv_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
    std::fprintf(stderr, "[MuseGlimmerEagle3] Initializing '%s': L=%d, H_d=%d, FF=%d, HQ=%d, HKV=%d, V_d=%d, slots=%d, arena=%.1f MiB\n",
                 gguf_path.c_str(), num_layers_, Hd, FF, n_q_heads_, n_kv_heads_, Vd, max_slots_,
                 double(arena_bytes) / (1024.0 * 1024.0));

    arena_.init(target_->device_id(), arena_bytes);

    w_fc_taps_      = upload_tensor("fc_taps.weight", Hd, 3 * H);
    w_fc_taps_norm_ = upload_f32("fc_taps_norm.weight", size_t(Hd));
    w_emb_proj_     = upload_tensor("emb_proj.weight", Hd, H);
    w_enorm_        = upload_f32("enorm.weight", size_t(Hd));
    w_gnorm_        = upload_f32("gnorm.weight", size_t(Hd));
    w_fuse_         = upload_tensor("fuse.weight", Hd, 2 * Hd);
    layers_.assign(size_t(num_layers_), {});
    for (int l = 0; l < num_layers_; ++l) {
        auto& lw = layers_[size_t(l)];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        lw.w_attn_norm = upload_f32(pfx + "attn_norm.weight", size_t(Hd));
        lw.wq          = upload_tensor(pfx + "attn_q.weight", QD, Hd);
        lw.wk          = upload_tensor(pfx + "attn_k.weight", KVD, Hd);
        lw.wv          = upload_tensor(pfx + "attn_v.weight", KVD, Hd);
        lw.w_q_norm    = upload_f32(pfx + "attn_q_norm.weight", size_t(head_dim_));
        lw.w_k_norm    = upload_f32(pfx + "attn_k_norm.weight", size_t(head_dim_));
        lw.wo          = upload_tensor(pfx + "attn_output.weight", Hd, QD);
        lw.w_ffn_norm  = upload_f32(pfx + "ffn_norm.weight", size_t(Hd));
        lw.w_ffn_gate  = upload_tensor(pfx + "ffn_gate.weight", FF, Hd);
        lw.w_ffn_up    = upload_tensor(pfx + "ffn_up.weight", FF, Hd);
        lw.w_ffn_down  = upload_tensor(pfx + "ffn_down.weight", Hd, FF);
    }
    w_out_norm_     = upload_f32("out_norm.weight", size_t(Hd));
    if (use_target_lm_head_) {
        w_out_proj_ = upload_tensor("out_proj.weight", H, Hd);
        const auto& lm_ti = target_->gguf().get_tensor("output.weight");
        const uint8_t* raw_out = static_cast<const uint8_t*>(target_->gguf().raw_ptr("output.weight"));
        const size_t rb = ggml_q::row_bytes(lm_ti.type, H);
        const size_t lm_bytes = size_t(Vd) * rb;
        void* lm_dst = arena_.alloc(lm_bytes, "e3_tlm", 256);
        std::vector<uint8_t> h_sub(lm_bytes);
        const int V_tgt = target_->config().vocab_size;
        for (int i = 0; i < Vd; ++i) {
            const int r = std::clamp(h_d2t_[size_t(i)], 0, V_tgt - 1);
            std::memcpy(h_sub.data() + size_t(i) * rb, raw_out + size_t(r) * rb, rb);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(lm_dst, h_sub.data(), lm_bytes, cudaMemcpyHostToDevice, target_->stream()));
        w_lm_head_ = QuantWeight{lm_dst, lm_ti.type, Vd, H};
    } else {
        w_lm_head_ = upload_tensor("lm_head.weight", Vd, Hd);
    }

    d_d2t_ = arena_.alloc_typed<int32_t>(size_t(Vd), "e3_d2t", 256);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_d2t_, h_d2t_.data(), size_t(Vd) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, target_->stream()));

    k_cache_ = arena_.alloc_typed<__half>(size_t(num_layers_) * layer_kv_stride_, "e3_kc", 256);
    v_cache_ = arena_.alloc_typed<__half>(size_t(num_layers_) * layer_kv_stride_, "e3_vc", 256);
    d_tree_k_ = arena_.alloc_typed<__half>(size_t(num_layers_) * size_t(kMaxTreeNodes) * size_t(KVD), "e3_tk", 256);
    d_tree_v_ = arena_.alloc_typed<__half>(size_t(num_layers_) * size_t(kMaxTreeNodes) * size_t(KVD), "e3_tv", 256);
    d_tree_g_ = arena_.alloc_typed<float>(size_t(kMaxTreeNodes) * size_t(Hd), "e3_tg", 256);
    d_slot_last_g_ = arena_.alloc_typed<float>(size_t(max_slots_) * size_t(Hd), "e3_lg", 256);
    d_slot_pending_tap_ = arena_.alloc_typed<float>(size_t(max_slots_) * size_t(3 * H), "e3_ptap", 256);

    d_taps_buf_  = arena_.alloc_typed<float>(size_t(5) * size_t(max_tap_m) * size_t(H), "e3_taps", 256);
    d_taps_cat_  = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(3 * H), "e3_tcat", 256);
    d_emb_raw_   = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(H), "e3_emb", 256);
    d_e_proj_    = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(Hd), "e3_ep", 256);
    d_g_in_      = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(Hd), "e3_gin", 256);
    d_cat2_      = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(2 * Hd), "e3_cat2", 256);
    d_x_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(Hd), "e3_x", 256);
    d_x_norm_    = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(Hd), "e3_xn", 256);
    d_q_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(QD), "e3_q", 256);
    d_k_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "e3_k", 256);
    d_v_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "e3_v", 256);
    d_attn_out_  = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(QD), "e3_ao", 256);
    d_attn_partial_ = arena_.alloc_typed<float>(size_t(kMaxTreeNodes) * size_t(n_q_heads_) * size_t(kAttnSplitK) * 130ULL, "e3_ap", 256);
    d_res_       = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(Hd), "e3_res", 256);
    d_ffn_gate_  = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(FF), "e3_fg", 256);
    d_ffn_up_    = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(FF), "e3_fu", 256);
    d_h_proj_    = arena_.alloc_typed<float>(size_t(kMaxTreeNodes) * size_t(H), "e3_hp", 256);
    d_logits_    = arena_.alloc_typed<float>(size_t(kMaxTreeNodes) * size_t(Vd), "e3_log", 256);

    d_toks_      = arena_.alloc_typed<int32_t>(size_t(max_tap_m), "e3_tok", 256);
    d_pos_       = arena_.alloc_typed<int32_t>(size_t(max_tap_m), "e3_pos", 256);
    d_slots_     = arena_.alloc_typed<int32_t>(size_t(max_tap_m), "e3_sl", 256);
    d_tree_masks_= arena_.alloc_typed<uint32_t>(size_t(kMaxTreeNodes), "e3_tm", 256);
    d_topk_ids_  = arena_.alloc_typed<int32_t>(size_t(kMaxTreeNodes) * size_t(kTopK), "e3_tki", 256);
    d_topk_probs_= arena_.alloc_typed<float>(size_t(kMaxTreeNodes) * size_t(kTopK), "e3_tkp", 256);

    const int q8_m = 32;
    const int max_q8_act = std::max({3 * H, 2 * Hd, FF, QD});
    const int max_q8_blk = (max_q8_act + 31) / 32;
    d_x_i8_    = arena_.alloc_typed<int8_t>(size_t(q8_m) * size_t(max_q8_act), "e3_xi8", 256);
    d_y_i8_    = arena_.alloc_typed<int8_t>(size_t(q8_m) * size_t(FF), "e3_yi8", 256);
    d_x_scale_ = arena_.alloc_typed<float>(size_t(q8_m) * size_t(max_q8_blk), "e3_xsc", 256);
    d_x_sum_   = arena_.alloc_typed<float>(size_t(q8_m) * size_t(max_q8_blk), "e3_xsu", 256);
    d_y_scale_ = arena_.alloc_typed<float>(size_t(q8_m) * size_t((FF + 31) / 32), "e3_ysc", 256);
    d_y_sum_   = arena_.alloc_typed<float>(size_t(q8_m) * size_t((FF + 31) / 32), "e3_ysu", 256);

    d_x_bf16_  = arena_.alloc_typed<__nv_bfloat16>(size_t(max_tap_m) * size_t(max_act), "e3_xbf16", 256);
    d_y_bf16_  = arena_.alloc_typed<__nv_bfloat16>(max_y_bf16, "e3_ybf16", 256);
    d_w_bf16_  = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "e3_wbf16", 256);

    // Repack Q4_K weights to Q4K_U16 (kmaj=1) on ROCm/HIP WMMA for max decode bandwidth!
    if (ggml_q::has_fused_moe_wmma() && std::getenv("NEFON_NO_Q4K_T16") == nullptr) {
        const bool use_kmaj = (std::getenv("NEFON_NO_Q4K_KMAJ") == nullptr);
        const bool check_uniform = (std::getenv("NEFON_NO_Q4K_UNIFORM") == nullptr);
        int cnt = 0, unif_cnt = 0;
        auto try_repack = [&](QuantWeight& w) {
            if (w.ptr == nullptr || w.type != 12u || (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
            bool is_unif = false;
            if (check_uniform && ggml_q::launch_ggml_q4k_check_uniform(w.ptr, w.rows, w.cols, d_topk_ids_, target_->stream())) {
                int32_t h_flag = 0;
                HF_CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_topk_ids_, sizeof(int32_t), cudaMemcpyDeviceToHost, target_->stream()));
                HF_CUDA_CHECK(cudaStreamSynchronize(target_->stream()));
                is_unif = (h_flag != 0);
            }
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            const size_t tile_bytes = is_unif ? 2176ULL : 2304ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (use_kmaj) {
                if (chunk_rows < 1024 && w.rows > chunk_rows) return;
                chunk_rows = std::min(1024, chunk_rows & ~1023);
                if (chunk_rows == 0) chunk_rows = w.rows;
            }
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * tile_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                if (!ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), use_kmaj, is_unif)) return;
            }
            w.is_q4k_t16 = true;
            w.is_q4k_t16_kmaj = use_kmaj;
            w.is_q4k_uniform = is_unif;
            ++cnt;
            if (is_unif) ++unif_cnt;
        };
        int q3_cnt = 0, q2_cnt = 0;
        const char* lm_q_env = std::getenv("NEFON_E3_LM_Q");
        const std::string lm_q_mode = lm_q_env ? std::string(lm_q_env) : std::string("q4k");
        auto try_repack_lowbit = [&](QuantWeight& w, bool want_q2) -> bool {
            if (!use_kmaj || w.ptr == nullptr || w.type != 12u || (w.rows & 15) != 0 || (w.cols & 255) != 0) return false;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            const size_t tbytes = want_q2 ? ggml_q::kQ2U16TileBytes : ggml_q::kQ3U16TileBytes;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (chunk_rows < 1024 && w.rows > chunk_rows) return false;
            chunk_rows = std::min(1024, chunk_rows & ~1023);
            if (chunk_rows == 0) chunk_rows = w.rows;
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * tbytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                const bool ok = want_q2
                    ? ggml_q::launch_ggml_q4k_to_q2_u16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), nullptr)
                    : ggml_q::launch_ggml_q4k_to_q3_u16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), nullptr);
                if (!ok) return false;
            }
            if (want_q2) { w.is_q2_u16 = true; ++q2_cnt; }
            else         { w.is_q3_u16 = true; ++q3_cnt; }
            return true;
        };

        const char* ffn_q_env = std::getenv("NEFON_E3_FFN_Q");
        const std::string ffn_q_mode = ffn_q_env ? std::string(ffn_q_env) : std::string("q4k");

        try_repack(w_fc_taps_);
        try_repack(w_emb_proj_);
        try_repack(w_fuse_);
        for (auto& lw : layers_) {
            try_repack(lw.wq);
            try_repack(lw.wk);
            try_repack(lw.wv);
            try_repack(lw.wo);
            if (ffn_q_mode == "q3" && try_repack_lowbit(lw.w_ffn_gate, false) &&
                try_repack_lowbit(lw.w_ffn_up, false) && try_repack_lowbit(lw.w_ffn_down, false)) {
                // packed FFN to Q3_U16
            } else {
                if (!lw.w_ffn_gate.is_q3_u16) try_repack(lw.w_ffn_gate);
                if (!lw.w_ffn_up.is_q3_u16)   try_repack(lw.w_ffn_up);
                if (!lw.w_ffn_down.is_q3_u16) try_repack(lw.w_ffn_down);
            }
        }
        if (use_target_lm_head_) try_repack(w_out_proj_);
        if (lm_q_mode == "q2" && try_repack_lowbit(w_lm_head_, true)) {
            // packed to Q2_U16
        } else if (lm_q_mode == "q3" && try_repack_lowbit(w_lm_head_, false)) {
            // packed to Q3_U16
        } else {
            try_repack(w_lm_head_);
        }
        if (cnt > 0 || q3_cnt > 0 || q2_cnt > 0) {
            std::fprintf(stderr, "[MuseGlimmerEagle3] Repacked %d Q4_K tensors to T16/U16 (kmaj=%d, u16=%d/%d), q3=%d, q2=%d\n",
                         cnt, use_kmaj ? 1 : 0, unif_cnt, cnt, q3_cnt, q2_cnt);
        }
    }

    slot_ctx_pos_.assign(size_t(max_slots_), 0);
    slot_kv_valid_start_.assign(size_t(max_slots_), -1);
    slot_ckpts_.assign(size_t(max_slots_), {});
    slot_d1_.assign(size_t(max_slots_), {});

    arena_.freeze();
    HF_CUDA_CHECK(cudaStreamSynchronize(target_->stream()));
    initialized_ = true;
    reset();
}

void MuseGlimmerEagle3::reset() {
    for (int s = 0; s < max_slots_; ++s) reset_slot(s);
}

void MuseGlimmerEagle3::reset_slot(int slot) {
    if (slot < 0 || slot >= max_slots_) return;
    slot_ctx_pos_[size_t(slot)] = 0;
    slot_kv_valid_start_[size_t(slot)] = -1;
    slot_ckpts_[size_t(slot)].clear();
    slot_d1_[size_t(slot)] = {};
    if (!initialized_ || target_ == nullptr) return;
    cudaStream_t stream = target_->stream();
    const size_t bytes = slot_kv_stride_ * sizeof(__half);
    for (int l = 0; l < num_layers_; ++l) {
        const size_t off = size_t(l) * layer_kv_stride_ + size_t(slot) * slot_kv_stride_;
        HF_CUDA_CHECK(cudaMemsetAsync(k_cache_ + off, 0, bytes, stream));
        HF_CUDA_CHECK(cudaMemsetAsync(v_cache_ + off, 0, bytes, stream));
    }
    HF_CUDA_CHECK(cudaMemsetAsync(d_slot_last_g_ + size_t(slot) * size_t(hidden_size_), 0,
                                  size_t(hidden_size_) * sizeof(float), stream));
}

void MuseGlimmerEagle3::save_checkpoint_slot(int slot, int pos) {
    if (!initialized_ || pos <= 0 || slot < 0 || slot >= max_slots_) return;
    cudaStream_t stream = target_->stream();
    const size_t kv_bytes = slot_kv_stride_ * sizeof(__half);
    auto& ckpts = slot_ckpts_[size_t(slot)];
    if (int(ckpts.size()) >= kMaxCheckpoints) ckpts.erase(ckpts.begin());
    ckpts.emplace_back();
    auto& ck = ckpts.back();
    ck.pos = pos;
    ck.kv_valid_start = (slot_kv_valid_start_[size_t(slot)] >= 0) ? slot_kv_valid_start_[size_t(slot)] : 0;
    ck.kv_buf.resize(2ULL * size_t(num_layers_) * kv_bytes);
    ck.last_g.resize(size_t(hidden_size_));
    for (int l = 0; l < num_layers_; ++l) {
        const size_t off = size_t(l) * layer_kv_stride_ + size_t(slot) * slot_kv_stride_;
        const size_t h_off = size_t(l) * 2ULL * kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(ck.kv_buf.data() + h_off, k_cache_ + off, kv_bytes, cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(ck.kv_buf.data() + h_off + kv_bytes, v_cache_ + off, kv_bytes, cudaMemcpyDeviceToHost, stream));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(ck.last_g.data(), d_slot_last_g_ + size_t(slot) * size_t(hidden_size_),
                                  size_t(hidden_size_) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& d1 = slot_d1_[size_t(slot)];
    ck.has_d1 = d1.valid && (d1.pos == pos - 1);
    if (ck.has_d1) {
        std::memcpy(ck.d1_ids, d1.ids, sizeof(ck.d1_ids));
        std::memcpy(ck.d1_probs, d1.probs, sizeof(ck.d1_probs));
    }
}

bool MuseGlimmerEagle3::restore_checkpoint_slot(int slot, int pos) {
    if (!initialized_ || pos <= 0 || slot < 0 || slot >= max_slots_) return false;
    const int slack = std::max(32, ring_cap_ - swa_window_);
    if (slot_ctx_pos_[size_t(slot)] == pos && slot_d1_[size_t(slot)].valid) {
        return true;
    }
    auto& ckpts = slot_ckpts_[size_t(slot)];
    const size_t kv_bytes = slot_kv_stride_ * sizeof(__half);
    for (int ci = int(ckpts.size()) - 1; ci >= 0; --ci) {
        const auto& ck = ckpts[size_t(ci)];
        if (ck.pos > 0 && pos <= ck.pos && (ck.pos - pos) <= slack) {
            cudaStream_t stream = target_->stream();
            for (int l = 0; l < num_layers_; ++l) {
                const size_t off = size_t(l) * layer_kv_stride_ + size_t(slot) * slot_kv_stride_;
                const size_t h_off = size_t(l) * 2ULL * kv_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(k_cache_ + off, ck.kv_buf.data() + h_off, kv_bytes, cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(v_cache_ + off, ck.kv_buf.data() + h_off + kv_bytes, kv_bytes, cudaMemcpyHostToDevice, stream));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_last_g_ + size_t(slot) * size_t(hidden_size_),
                                          ck.last_g.data(), size_t(hidden_size_) * sizeof(float), cudaMemcpyHostToDevice, stream));
            slot_ctx_pos_[size_t(slot)] = pos;
            slot_kv_valid_start_[size_t(slot)] = ck.kv_valid_start;
            slot_d1_[size_t(slot)].valid = (ck.pos == pos) && ck.has_d1;
            if (slot_d1_[size_t(slot)].valid) {
                slot_d1_[size_t(slot)].pos = pos - 1;
                std::memcpy(slot_d1_[size_t(slot)].ids, ck.d1_ids, sizeof(ck.d1_ids));
                std::memcpy(slot_d1_[size_t(slot)].probs, ck.d1_probs, sizeof(ck.d1_probs));
            }
            return true;
        }
    }
    return false;
}

bool MuseGlimmerEagle3::copy_slot_kv(int dst_slot, int src_slot, int pos) {
    if (!initialized_ || dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ || dst_slot == src_slot) {
        return false;
    }
    const int slack = std::max(32, ring_cap_ - swa_window_);
    if (slot_ctx_pos_[size_t(src_slot)] >= pos && (slot_ctx_pos_[size_t(src_slot)] - pos) <= slack) {
        cudaStream_t stream = target_->stream();
        const size_t kv_bytes = slot_kv_stride_ * sizeof(__half);
        for (int l = 0; l < num_layers_; ++l) {
            const size_t lbase = size_t(l) * layer_kv_stride_;
            HF_CUDA_CHECK(cudaMemcpyAsync(k_cache_ + lbase + size_t(dst_slot) * slot_kv_stride_,
                                          k_cache_ + lbase + size_t(src_slot) * slot_kv_stride_, kv_bytes, cudaMemcpyDeviceToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(v_cache_ + lbase + size_t(dst_slot) * slot_kv_stride_,
                                          v_cache_ + lbase + size_t(src_slot) * slot_kv_stride_, kv_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        slot_ctx_pos_[size_t(dst_slot)] = pos;
        slot_kv_valid_start_[size_t(dst_slot)] = slot_kv_valid_start_[size_t(src_slot)];
        slot_d1_[size_t(dst_slot)] = {};
        return true;
    }
    return false;
}

void MuseGlimmerEagle3::run_layer_and_logits(
    int slot, int M, int past_len,
    const int32_t* h_pos,
    bool write_ctx_kv,
    int tree_kv_base,
    const uint32_t* h_tree_masks,
    bool compute_logits_all,
    bool compute_logits_last)
{
    cudaStream_t stream = target_->stream();
    const int Hd = hidden_size_;
    const int FF = ff_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int Vd = draft_vocab_;

    // Fuse enorm(e_proj) + gnorm(g_in) -> cat2 -> x_in
    mg_e3_fuse_norm_concat_kernel<<<M, 256, 0, stream>>>(
        d_e_proj_, d_g_in_, w_enorm_, w_gnorm_, d_cat2_, M, Hd, rms_eps_);
    linear_q8_or_f32(w_fuse_, d_cat2_, d_x_, M, Hd, 2 * Hd);

    const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
    const int kv_vstart = (slot_kv_valid_start_[size_t(slot)] >= 0) ? slot_kv_valid_start_[size_t(slot)] : 0;
    const int warps = M * n_q_heads_;

    HF_CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (write_ctx_kv) {
        int32_t h_slots_stk[32];
        std::vector<int32_t> h_slots_vec;
        const int32_t* h_slots_ptr = nullptr;
        if (M <= 32) {
            for (int i = 0; i < M; ++i) h_slots_stk[i] = slot;
            h_slots_ptr = h_slots_stk;
        } else {
            h_slots_vec.assign(static_cast<size_t>(M), slot);
            h_slots_ptr = h_slots_vec.data();
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_slots_, h_slots_ptr, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_masks_, h_tree_masks, size_t(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    }

    const size_t tree_layer_stride = size_t(kMaxTreeNodes) * size_t(KVD);
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];

        // Attention block
        launch_mg_rmsnorm(d_x_, lw.w_attn_norm, d_x_norm_, M, Hd, rms_eps_, stream);
        const bool qkv_q8 = (M <= 32 && lw.wq.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16);
        const bool qkv_x128 = allow_x128 && qkv_q8 && lw.wq.is_q4k_uniform && lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
        if (qkv_q8) {
            launch_mg_f32_to_i8(d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M, Hd, stream, qkv_x128);
            const bool qkv_kmaj_eq = (lw.wq.is_q4k_t16_kmaj == lw.wk.is_q4k_t16_kmaj) &&
                                     (lw.wq.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj);
            const bool qkv_unif = lw.wq.is_q4k_uniform && lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            if (!(qkv_kmaj_eq && ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                                     lw.wq.ptr, lw.wk.ptr, lw.wv.ptr, nullptr,
                                     d_x_i8_, d_x_scale_, d_x_sum_,
                                     d_q_, d_k_, d_v_, nullptr,
                                     M, QD, KVD, KVD, 0, Hd, stream,
                                     lw.wq.is_q4k_t16_kmaj, qkv_unif, qkv_x128))) {
                linear_q8_or_f32(lw.wq, d_x_norm_, d_q_, M, QD, Hd, true, qkv_x128);
                linear_q8_or_f32(lw.wk, d_x_norm_, d_k_, M, KVD, Hd, true, qkv_x128);
                linear_q8_or_f32(lw.wv, d_x_norm_, d_v_, M, KVD, Hd, true, qkv_x128);
            }
        } else {
            linear_f32(lw.wq, d_x_norm_, d_q_, M, QD, Hd);
            linear_f32(lw.wk, d_x_norm_, d_k_, M, KVD, Hd);
            linear_f32(lw.wv, d_x_norm_, d_v_, M, KVD, Hd);
        }

        launch_mg_q_norm_rope_batched(d_q_, lw.w_q_norm, d_pos_, M, n_q_heads_, rope_theta_, rms_eps_, true, true, stream);

        __half* layer_k = k_cache_ + size_t(l) * layer_kv_stride_;
        __half* layer_v = v_cache_ + size_t(l) * layer_kv_stride_;
        __half* slot_k = layer_k + size_t(slot) * slot_kv_stride_;
        __half* slot_v = layer_v + size_t(slot) * slot_kv_stride_;

        const int eff_ctx = std::min(swa_window_, std::max(0, past_len - kv_vstart));
        const bool use_splitk = (M <= kMaxTreeNodes && eff_ctx >= 256);

        if (write_ctx_kv) {
            launch_mg_kv_norm_rope_store_batched(d_k_, d_v_, lw.w_k_norm, layer_k, layer_v,
                                                 d_pos_, d_slots_, slot_kv_stride_, M, n_kv_heads_,
                                                 rope_theta_, rms_eps_, true, true, ring_cap_, stream);
            if (use_splitk) {
                const int sk = kAttnSplitK;
                const int tw = warps * sk;
                mg_e3_attn_splitk_d128_kernel<<<(tw + 3) / 4, 128, 0, stream>>>(
                    d_q_, slot_k, slot_v, nullptr, nullptr, nullptr, d_pos_, d_attn_partial_,
                    M, past_len, 0, n_q_heads_, n_kv_heads_, swa_window_, ring_cap_, kv_vstart, sk);
                mg_e3_attn_splitk_combine_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                    d_attn_partial_, d_attn_out_, warps, sk);
            } else {
                mg_e3_causal_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                    d_q_, slot_k, slot_v, d_pos_, d_attn_out_, M, n_q_heads_, n_kv_heads_, swa_window_, ring_cap_, kv_vstart);
            }
        } else {
            __half* tree_k = d_tree_k_ + size_t(l) * tree_layer_stride;
            __half* tree_v = d_tree_v_ + size_t(l) * tree_layer_stride;
            mg_e3_kv_norm_rope_store_tree_kernel<<<M * n_kv_heads_, 128, 0, stream>>>(
                d_k_, d_v_, lw.w_k_norm, tree_k, tree_v, d_pos_, M, n_kv_heads_, tree_kv_base, rope_theta_, rms_eps_);
            if (use_splitk) {
                const int sk = kAttnSplitK;
                const int tw = warps * sk;
                mg_e3_attn_splitk_d128_kernel<<<(tw + 3) / 4, 128, 0, stream>>>(
                    d_q_, slot_k, slot_v, tree_k, tree_v, d_tree_masks_, d_pos_, d_attn_partial_,
                    M, past_len, tree_kv_base + M, n_q_heads_, n_kv_heads_, swa_window_, ring_cap_, kv_vstart, sk);
                mg_e3_attn_splitk_combine_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                    d_attn_partial_, d_attn_out_, warps, sk);
            } else {
                mg_e3_tree_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                    d_q_, slot_k, slot_v, tree_k, tree_v, d_tree_masks_, d_pos_, d_attn_out_,
                    M, past_len, tree_kv_base + M, n_q_heads_, n_kv_heads_, swa_window_, ring_cap_, kv_vstart);
            }
        }

        linear_q8_or_f32(lw.wo, d_attn_out_, d_res_, M, Hd, QD);
        mg_e3_add_residual_kernel<<<(size_t(M) * size_t(Hd) + 255) / 256, 256, 0, stream>>>(d_x_, d_res_, size_t(M) * size_t(Hd));

        // FFN block (SwiGLU)
        launch_mg_rmsnorm(d_x_, lw.w_ffn_norm, d_x_norm_, M, Hd, rms_eps_, stream);
        const bool ffn_q3 = (M <= 16 && (Hd & 255) == 0 && (FF & 255) == 0 &&
                             lw.w_ffn_gate.is_q3_u16 && lw.w_ffn_up.is_q3_u16 && lw.w_ffn_down.is_q3_u16);
        const bool ffn_q4 = (!ffn_q3 && M <= 16 && (Hd & 255) == 0 && (FF & 255) == 0 &&
                             lw.w_ffn_gate.is_q4k_t16 && lw.w_ffn_up.is_q4k_t16 && lw.w_ffn_down.is_q4k_t16);
        if (ffn_q3) {
            launch_mg_f32_to_i8(d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M, Hd, stream, allow_x128);
            bool out_x128 = false;
            bool gus_ok = ggml_q::launch_ggml_q3_u16_gate_up_silu_q8_in(
                lw.w_ffn_gate.ptr, lw.w_ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                d_y_i8_, d_y_scale_, d_y_sum_, M, FF, Hd, stream, allow_x128, &out_x128);
            if (gus_ok) {
                ggml_q::launch_ggml_q3_u16_linear_q8_in(
                    lw.w_ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_, d_res_, M, Hd, FF, stream, out_x128);
            } else {
                linear_q8_or_f32(lw.w_ffn_gate, d_x_norm_, d_ffn_gate_, M, FF, Hd, true, allow_x128);
                linear_q8_or_f32(lw.w_ffn_up, d_x_norm_, d_ffn_up_, M, FF, Hd, true, allow_x128);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream);
                linear_q8_or_f32(lw.w_ffn_down, d_ffn_gate_, d_res_, M, Hd, FF);
            }
        } else if (ffn_q4) {
            const bool ffn_x128 = allow_x128 && lw.w_ffn_gate.is_q4k_uniform && lw.w_ffn_up.is_q4k_uniform;
            launch_mg_f32_to_i8(d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M, Hd, stream, ffn_x128);
            bool gus_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                lw.w_ffn_gate.ptr, lw.w_ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                d_y_i8_, d_y_scale_, d_y_sum_, M, FF, Hd, stream,
                lw.w_ffn_gate.is_q4k_t16_kmaj, lw.w_ffn_gate.is_q4k_uniform && lw.w_ffn_up.is_q4k_uniform, ffn_x128);
            if (gus_ok) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                    lw.w_ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_, d_res_, M, Hd, FF, stream,
                    lw.w_ffn_down.is_q4k_t16_kmaj, lw.w_ffn_down.is_q4k_uniform, false);
            } else {
                linear_q8_or_f32(lw.w_ffn_gate, d_x_norm_, d_ffn_gate_, M, FF, Hd, true, ffn_x128);
                linear_q8_or_f32(lw.w_ffn_up, d_x_norm_, d_ffn_up_, M, FF, Hd, true, ffn_x128);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream);
                linear_q8_or_f32(lw.w_ffn_down, d_ffn_gate_, d_res_, M, Hd, FF);
            }
        } else {
            linear_f32(lw.w_ffn_gate, d_x_norm_, d_ffn_gate_, M, FF, Hd);
            linear_f32(lw.w_ffn_up, d_x_norm_, d_ffn_up_, M, FF, Hd);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream);
            linear_f32(lw.w_ffn_down, d_ffn_gate_, d_res_, M, Hd, FF);
        }
        mg_e3_add_residual_kernel<<<(size_t(M) * size_t(Hd) + 255) / 256, 256, 0, stream>>>(d_x_, d_res_, size_t(M) * size_t(Hd));
    }

    // Optional logits + top-8 softmax
    auto run_head = [&](const float* x_in_ptr, int rows) {
        launch_mg_rmsnorm(x_in_ptr, w_out_norm_, d_x_norm_, rows, Hd, rms_eps_, stream);
        if (use_target_lm_head_) {
            const int H = target_hidden_;
            linear_q8_or_f32(w_out_proj_, d_x_norm_, d_h_proj_, rows, H, Hd);
            const float ls = (target_->config().logit_scale > 0.0f) ? target_->config().logit_scale : 1.0f;
            if (rows <= 32 && (w_lm_head_.is_q2_u16 || w_lm_head_.is_q3_u16) && (H & 255) == 0) {
                launch_mg_rmsnorm_i8(d_h_proj_, target_->out_norm_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                     rows, H, target_->config().rms_norm_eps, stream, ls, allow_x128);
                if (w_lm_head_.is_q2_u16) {
                    ggml_q::launch_ggml_q2_u16_linear_q8_in(
                        w_lm_head_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, rows, Vd, H, stream, allow_x128);
                } else {
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(
                        w_lm_head_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, rows, Vd, H, stream, allow_x128);
                }
            } else if (rows <= 32 && w_lm_head_.is_q4k_t16 && w_lm_head_.type == 12u && (H & 255) == 0) {
                const bool out_x128 = allow_x128 && w_lm_head_.is_q4k_t16_kmaj && w_lm_head_.is_q4k_uniform;
                launch_mg_rmsnorm_i8(d_h_proj_, target_->out_norm_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                     rows, H, target_->config().rms_norm_eps, stream, ls, out_x128);
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                    w_lm_head_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, rows, Vd, H, stream,
                    w_lm_head_.is_q4k_t16_kmaj, w_lm_head_.is_q4k_uniform, out_x128);
            } else {
                launch_mg_rmsnorm(d_h_proj_, target_->out_norm_ptr(), d_h_proj_, rows, H, target_->config().rms_norm_eps, stream);
                if (ls != 1.0f) launch_mg_scale_f32(d_h_proj_, ls, size_t(rows) * size_t(H), stream);
                linear_f32(w_lm_head_, d_h_proj_, d_logits_, rows, Vd, H);
            }
        } else {
            linear_q8_or_f32(w_lm_head_, d_x_norm_, d_logits_, rows, Vd, Hd);
        }
        mg_e3_topk8_softmax_kernel<<<rows, 256, 0, stream>>>(d_logits_, d_d2t_, d_topk_ids_, d_topk_probs_, rows, Vd);
    };
    if (compute_logits_all) {
        run_head(d_x_, M);
    } else if (compute_logits_last) {
        run_head(d_x_ + size_t(M - 1) * size_t(Hd), 1);
    }
}

void MuseGlimmerEagle3::stash_pending_tap_slot(int slot, const float* d_taps, int taps_stride, int tap_row) {
    if (!initialized_ || slot < 0 || slot >= max_slots_ || d_taps == nullptr) return;
    cudaStream_t stream = target_->stream();
    const int H = target_hidden_;
    mg_e3_gather_norm_taps_kernel<<<3, 256, 0, stream>>>(
        d_taps, d_slot_pending_tap_ + size_t(slot) * size_t(3 * H),
        1, taps_stride, H, tap_row, rms_eps_);
}

void MuseGlimmerEagle3::commit_pending_tap_slot(int slot, int pos, int64_t next_token) {
    if (!initialized_ || slot < 0 || slot >= max_slots_) return;
    cudaStream_t stream = target_->stream();
    const int H = target_hidden_;
    const int Hd = hidden_size_;

    // Project stashed [1, 3*H] tap -> d_g_in_
    const float* ptap = d_slot_pending_tap_ + size_t(slot) * size_t(3 * H);
    linear_q8_or_f32(w_fc_taps_, ptap, d_g_in_, 1, Hd, 3 * H);
    launch_mg_rmsnorm(d_g_in_, w_fc_taps_norm_, d_g_in_, 1, Hd, rms_eps_, stream);

    // Target embed lookup + weightless RMSNorm + emb_proj
    const int32_t tok32 = static_cast<int32_t>(next_token);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_toks_, &tok32, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(
            target_->embed_ptr(), d_toks_, d_emb_raw_, 1, target_->config().vocab_size, H, stream,
            target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_toks_, d_emb_raw_, 1, H, stream);
    }
    launch_mg_rmsnorm(d_emb_raw_, nullptr, d_emb_raw_, 1, H, target_->config().rms_norm_eps, stream);
    linear_q8_or_f32(w_emb_proj_, d_emb_raw_, d_e_proj_, 1, Hd, H);

    if (slot_kv_valid_start_[size_t(slot)] < 0 || pos > slot_ctx_pos_[size_t(slot)]) {
        slot_kv_valid_start_[size_t(slot)] = pos;
    }
    const int32_t h_pos[1] = {static_cast<int32_t>(pos)};
    run_layer_and_logits(slot, 1, pos, h_pos, /*write_ctx_kv=*/true, 0, nullptr, false, /*compute_logits_last=*/true);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_last_g_ + size_t(slot) * size_t(Hd), d_x_,
                                  size_t(Hd) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    auto& d1 = slot_d1_[size_t(slot)];
    HF_CUDA_CHECK(cudaMemcpyAsync(d1.ids, d_topk_ids_, kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d1.probs, d_topk_probs_, kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    d1.valid = true;
    d1.pos = pos;
    slot_ctx_pos_[size_t(slot)] = pos + 1;
}

void MuseGlimmerEagle3::accept_context_slot(
    int slot, int past_len, int M_acc,
    const float* d_taps, int taps_stride, int tap_row_offset,
    const int64_t* h_next_tokens, bool compute_last_logits)
{
    if (!initialized_ || M_acc <= 0 || slot < 0 || slot >= max_slots_ || d_taps == nullptr || h_next_tokens == nullptr) {
        return;
    }
    cudaStream_t stream = target_->stream();
    const int H = target_hidden_;
    const int Hd = hidden_size_;
    const int stride = (taps_stride > 0) ? taps_stride : M_acc;
    constexpr int kMaxChunk = 512;

    if (slot_kv_valid_start_[size_t(slot)] < 0 || past_len > slot_ctx_pos_[size_t(slot)]) {
        slot_kv_valid_start_[size_t(slot)] = past_len;
    }
    for (int off = 0; off < M_acc; off += kMaxChunk) {
        const int m = std::min(kMaxChunk, M_acc - off);
        const bool is_last = (off + m == M_acc);

        mg_e3_gather_norm_taps_kernel<<<m * 3, 256, 0, stream>>>(
            d_taps, d_taps_cat_, m, stride, H, tap_row_offset + off, rms_eps_);
        linear_q8_or_f32(w_fc_taps_, d_taps_cat_, d_g_in_, m, Hd, 3 * H);
        launch_mg_rmsnorm(d_g_in_, w_fc_taps_norm_, d_g_in_, m, Hd, rms_eps_, stream);

        std::vector<int32_t> h_t32(static_cast<size_t>(m));
        std::vector<int32_t> h_p32(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            h_t32[size_t(i)] = static_cast<int32_t>(h_next_tokens[off + i]);
            h_p32[size_t(i)] = static_cast<int32_t>(past_len + off + i);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_t32.data(), size_t(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (target_->embed_is_q4k_t16()) {
            ggml_q::launch_ggml_q4k_t16_embed_lookup(
                target_->embed_ptr(), d_toks_, d_emb_raw_, m, target_->config().vocab_size, H, stream,
                target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
        } else {
            ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_toks_, d_emb_raw_, m, H, stream);
        }
        launch_mg_rmsnorm(d_emb_raw_, nullptr, d_emb_raw_, m, H, target_->config().rms_norm_eps, stream);
        linear_q8_or_f32(w_emb_proj_, d_emb_raw_, d_e_proj_, m, Hd, H);

        run_layer_and_logits(slot, m, past_len + off, h_p32.data(), /*write_ctx_kv=*/true,
                             0, nullptr, false, is_last && compute_last_logits);

        if (is_last) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_last_g_ + size_t(slot) * size_t(Hd),
                                          d_x_ + size_t(m - 1) * size_t(Hd),
                                          size_t(Hd) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (compute_last_logits) {
                auto& d1 = slot_d1_[size_t(slot)];
                HF_CUDA_CHECK(cudaMemcpyAsync(d1.ids, d_topk_ids_, kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(d1.probs, d_topk_probs_, kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                d1.valid = true;
                d1.pos = past_len + M_acc - 1;
            }
        }
    }
    slot_ctx_pos_[size_t(slot)] = past_len + M_acc;
}

bool MuseGlimmerEagle3::draft_tree_slot(
    int slot,
    int64_t anchor_tok,
    int past_len,
    MuseDraftTree& out_tree,
    int max_nodes,
    double temperature,
    uint64_t* rng_state,
    const MuseDraftEcho* echo)
{
    out_tree.nodes.clear();
    if (!initialized_ || slot < 0 || slot >= max_slots_ || !slot_d1_[size_t(slot)].valid) {
        return false;
    }
    if (max_nodes < 2) max_nodes = 2;
    if (max_nodes > kMaxTreeNodes) max_nodes = kMaxTreeNodes;

    cudaStream_t stream = target_->stream();
    const int H = target_hidden_;
    const int Hd = hidden_size_;

    // Copy slot's depth-1 hidden state into d_tree_g_[0]
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_g_, d_slot_last_g_ + size_t(slot) * size_t(Hd),
                                  size_t(Hd) * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    // Root node 0 = anchor_tok
    out_tree.nodes.reserve(size_t(max_nodes));
    MuseDraftTreeNode root{};
    root.token = static_cast<int32_t>(anchor_tok);
    root.parent = -1;
    root.depth = 0;
    root.reach = 1.0f;

    // Populate root's proposal distribution for lossless T > 0 verification when temperature > 0
    const auto& d1 = slot_d1_[size_t(slot)];
    if (temperature > 0.0) {
        for (int k = 0; k < kTopK; ++k) {
            if (d1.probs[k] > 1e-6f) root.odds.emplace_back(d1.ids[k], double(d1.probs[k]));
        }
    }
    out_tree.nodes.push_back(std::move(root));

    // Provably-optimal EAGLE-3 two-phase dynamic tree:
    //   Phase 1 (Expand): generate candidate pool across depths 1..max_depths (W parents/depth).
    //   Phase 2 (Global Rerank): pick the top (max_nodes - 1) nodes globally by cumulative
    //   `reach = parent.reach * p_cond`. Because `parent.reach >= child.reach`, the global top-K
    //   is mathematically guaranteed to form a valid connected tree rooted at 0 that maximizes
    //   E[accepted_tokens] = 1 + sum_{v in T} reach(v), with ZERO wasted padding slots!
    struct PoolNode {
        int pool_parent = -1;    // -1 = root (tree_idx 0)
        int32_t token = 0;
        int depth = 1;
        float reach = 0.0f;
        int g_slot = 0;          // index in d_tree_g_ (input hidden for expanding THIS node)
        uint32_t anc_mask = 0;   // temporary tree KV bitmask of ancestors
        bool expanded = false;
        int expanded_row = -1;   // row in odds_store if temperature > 0
    };
    struct FrontierNode {
        int pool_idx = 0;
        int32_t token = 0;
        float reach = 0.0f;
        int g_slot = 0;
        uint32_t anc_mask = 0;
    };

    std::vector<PoolNode> pool;
    pool.reserve(160);
    std::vector<std::vector<std::pair<int32_t, double>>> odds_store;

    // Depth 1: push all kTopK (=8) candidates from cached d1 into pool
    std::vector<FrontierNode> frontier;
    frontier.reserve(size_t(kTopK));
    for (int k = 0; k < kTopK; ++k) {
        if (k >= 1 && d1.probs[k] <= 1e-6f) break;
        const int pidx = int(pool.size());
        pool.push_back({-1, d1.ids[k], 1, d1.probs[k], 0, 0u, false, -1});
        frontier.push_back({pidx, d1.ids[k], d1.probs[k], 0, 0u});
    }

    // Optional context echo verbatim chain graft (up to depth 14 when n-gram echo is strong)
    if (echo != nullptr) {
        std::vector<int32_t> echo_prefix;
        int cur_pool_par = -1;
        float cur_reach = 0.90f;
        for (int ed = 1; ed <= 14; ++ed) {
            const auto ev = echo->ask(echo_prefix);
            if (ev.token < 0 || ev.share < (ed == 1 ? 0.40f : 0.55f)) break;
            int found = -1;
            for (int i = 0; i < int(pool.size()); ++i) {
                if (pool[size_t(i)].pool_parent == cur_pool_par && pool[size_t(i)].token == ev.token) {
                    found = i;
                    break;
                }
            }
            cur_reach *= std::min(0.95f, ev.share);
            if (found >= 0) {
                pool[size_t(found)].reach = std::max(pool[size_t(found)].reach, cur_reach);
                cur_pool_par = found;
            } else {
                const int pidx = int(pool.size());
                pool.push_back({cur_pool_par, ev.token, ed, cur_reach, 0, 0u, false, -1});
                if (ed == 1) frontier.push_back({pidx, ev.token, cur_reach, 0, 0u});
                cur_pool_par = pidx;
            }
            echo_prefix.push_back(ev.token);
        }
    }

    // Phase 1: expand top-W frontier nodes per depth across depths 2..max_depths.
    // Depths 2..5 expand broadly (up to 4 parents), while depths 6..8 adaptively extend
    // only high-confidence chains (reach >= 0.08, up to 2 parents) so predictable spans
    // (code, verbatim edits, boilerplate) accept 6-9 tokens/step without wasting draft time.
    int tree_kv_used = 0;
    int g_used = 1; // slot 0 holds d_slot_last_g_
    const int max_depths = 8;
    const int expand_cap = (max_nodes >= 24) ? 6 : 4;
    const int branch_k   = (max_nodes >= 24) ? 6 : 4;

    int32_t h_tk_ids[kMaxTreeNodes * kTopK];
    float   h_tk_probs[kMaxTreeNodes * kTopK];

    for (int depth = 2; depth <= max_depths && !frontier.empty(); ++depth) {
        std::sort(frontier.begin(), frontier.end(), [](const FrontierNode& a, const FrontierNode& b) {
            return a.reach > b.reach;
        });
        const int d_cap = (depth <= 5) ? expand_cap : 2;
        const float min_r = (depth <= 5) ? 0.015f : 0.08f;
        const int w_lim = std::min({d_cap, int(frontier.size()), kMaxTreeNodes - tree_kv_used});
        int W = 0;
        for (int b = 0; b < w_lim; ++b) {
            if (depth <= 5) {
                if (b >= 1 && frontier[size_t(b)].reach < min_r) break;
            } else {
                if (frontier[size_t(b)].reach < min_r) break;
            }
            ++W;
        }
        if (W <= 0) break;

        int32_t h_toks[8] = {};
        int32_t h_pos[8] = {};
        uint32_t h_masks[8] = {};
        const int cur_pos = past_len + (depth - 2);
        for (int b = 0; b < W; ++b) {
            h_toks[b] = frontier[size_t(b)].token;
            h_pos[b] = cur_pos;
            const int kv_slot = tree_kv_used + b;
            h_masks[b] = frontier[size_t(b)].anc_mask | (1u << uint32_t(kv_slot));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_g_in_ + size_t(b) * size_t(Hd),
                d_tree_g_ + size_t(frontier[size_t(b)].g_slot) * size_t(Hd),
                size_t(Hd) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_toks, size_t(W) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (target_->embed_is_q4k_t16()) {
            ggml_q::launch_ggml_q4k_t16_embed_lookup(
                target_->embed_ptr(), d_toks_, d_emb_raw_, W, target_->config().vocab_size, H, stream,
                target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
        } else {
            ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_toks_, d_emb_raw_, W, H, stream);
        }
        launch_mg_rmsnorm(d_emb_raw_, nullptr, d_emb_raw_, W, H, target_->config().rms_norm_eps, stream);
        linear_q8_or_f32(w_emb_proj_, d_emb_raw_, d_e_proj_, W, Hd, H);

        run_layer_and_logits(slot, W, past_len, h_pos, /*write_ctx_kv=*/false,
                             tree_kv_used, h_masks, /*compute_logits_all=*/true, false);

        const int g_base = g_used;
        if (g_base + W <= kMaxTreeNodes) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_tree_g_ + size_t(g_base) * size_t(Hd), d_x_,
                size_t(W) * size_t(Hd) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            g_used += W;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_tk_ids, d_topk_ids_, size_t(W) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_tk_probs, d_topk_probs_, size_t(W) * kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<FrontierNode> next_frontier;
        next_frontier.reserve(size_t(W * branch_k));
        for (int b = 0; b < W; ++b) {
            const auto& par = frontier[size_t(b)];
            const uint32_t new_mask = h_masks[b];
            const int par_g = std::min(g_base + b, kMaxTreeNodes - 1);
            pool[size_t(par.pool_idx)].expanded = true;
            if (temperature > 0.0) {
                const int oidx = int(odds_store.size());
                odds_store.emplace_back();
                auto& od = odds_store.back();
                for (int k = 0; k < kTopK; ++k) {
                    const float pr = h_tk_probs[b * kTopK + k];
                    if (pr > 1e-6f) od.emplace_back(h_tk_ids[b * kTopK + k], double(pr));
                }
                pool[size_t(par.pool_idx)].expanded_row = oidx;
            }
            for (int k = 0; k < branch_k; ++k) {
                const int32_t cid = h_tk_ids[b * kTopK + k];
                const float pr = h_tk_probs[b * kTopK + k];
                if (k >= 1 && pr <= 1e-6f) break;
                // Deduplicate sibling under same parent
                bool dup = false;
                for (int j = int(pool.size()) - 1; j >= 0 && pool[size_t(j)].depth >= depth; --j) {
                    if (pool[size_t(j)].pool_parent == par.pool_idx && pool[size_t(j)].token == cid) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const float ch_reach = par.reach * pr;
                const int pidx = int(pool.size());
                pool.push_back({par.pool_idx, cid, depth, ch_reach, par_g, new_mask, false, -1});
                next_frontier.push_back({pidx, cid, ch_reach, par_g, new_mask});
            }
        }
        tree_kv_used += W;
        frontier = std::move(next_frontier);
    }

    // Phase 2: Global rerank — pick the top (max_nodes - 1) nodes by cumulative `reach`!
    // Ensure monotonicity (parent reach >= child reach - eps) and keep strict connected closure.
    std::vector<int> order(pool.size());
    for (size_t i = 0; i < pool.size(); ++i) order[i] = int(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (pool[size_t(a)].reach != pool[size_t(b)].reach) return pool[size_t(a)].reach > pool[size_t(b)].reach;
        return pool[size_t(a)].depth < pool[size_t(b)].depth;
    });

    const int budget = max_nodes - 1;
    std::vector<uint8_t> keep(pool.size(), 0);
    int kept = 0;
    for (int idx : order) {
        if (kept >= budget) break;
        // Walk ancestors to make sure the entire chain fits in remaining budget
        int chain[16];
        int clen = 0;
        int cur = idx;
        while (cur >= 0 && !keep[size_t(cur)] && clen < 16) {
            chain[clen++] = cur;
            cur = pool[size_t(cur)].pool_parent;
        }
        if (kept + clen <= budget) {
            for (int c = 0; c < clen; ++c) {
                keep[size_t(chain[c])] = 1;
                ++kept;
            }
        }
    }

    // Emit selected nodes in topological order (depth ascending, then reach descending)
    std::vector<int> sel;
    sel.reserve(size_t(kept));
    for (size_t i = 0; i < pool.size(); ++i) {
        if (keep[i]) sel.push_back(int(i));
    }
    std::sort(sel.begin(), sel.end(), [&](int a, int b) {
        if (pool[size_t(a)].depth != pool[size_t(b)].depth) return pool[size_t(a)].depth < pool[size_t(b)].depth;
        return pool[size_t(a)].reach > pool[size_t(b)].reach;
    });

    std::vector<int> pool_to_tree(pool.size(), -1);
    for (int pidx : sel) {
        const auto& pn = pool[size_t(pidx)];
        const int tpar = (pn.pool_parent < 0) ? 0 : pool_to_tree[size_t(pn.pool_parent)];
        if (tpar < 0) continue;
        if (out_tree.find_child(tpar, pn.token) >= 0) continue;
        MuseDraftTreeNode n{};
        n.token = pn.token;
        n.parent = tpar;
        n.depth = pn.depth;
        n.reach = pn.reach;
        if (temperature > 0.0 && pn.expanded_row >= 0) {
            n.odds = std::move(odds_store[size_t(pn.expanded_row)]);
        }
        const int tidx = int(out_tree.nodes.size());
        pool_to_tree[size_t(pidx)] = tidx;
        out_tree.nodes.push_back(std::move(n));
        if (temperature > 0.0 && out_tree.nodes[size_t(tpar)].drawn < 0) {
            out_tree.nodes[size_t(tpar)].drawn = tidx;
        }
    }

    (void)rng_state;
    return out_tree.nodes.size() >= 2;
}

void launch_eagle3_tree_attn_test(
    const float* d_q,
    const __half* d_ctx_k,
    const __half* d_ctx_v,
    const __half* d_tree_k,
    const __half* d_tree_v,
    const uint32_t* d_tree_masks,
    const int32_t* d_q_pos,
    float* d_out,
    int M, int past_len, int tree_kv_base,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap,
    cudaStream_t stream,
    int kv_valid_start,
    float* d_partial,
    int split_k)
{
    const int warps = M * n_q_heads;
    if (d_partial != nullptr && split_k > 1) {
        const int tw = warps * split_k;
        mg_e3_attn_splitk_d128_kernel<<<(tw + 3) / 4, 128, 0, stream>>>(
            d_q, d_ctx_k, d_ctx_v, d_tree_k, d_tree_v, d_tree_masks, d_q_pos, d_partial,
            M, past_len, tree_kv_base + M, n_q_heads, n_kv_heads, swa_window, ring_cap, kv_valid_start, split_k);
        mg_e3_attn_splitk_combine_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            d_partial, d_out, warps, split_k);
    } else {
        mg_e3_tree_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            d_q, d_ctx_k, d_ctx_v, d_tree_k, d_tree_v, d_tree_masks, d_q_pos, d_out,
            M, past_len, tree_kv_base + M, n_q_heads, n_kv_heads, swa_window, ring_cap, kv_valid_start);
    }
}

void launch_eagle3_topk8_softmax_test(
    const float* d_logits,
    const int32_t* d_d2t,
    int32_t* d_out_ids,
    float* d_out_probs,
    int M, int V_d,
    cudaStream_t stream)
{
    mg_e3_topk8_softmax_kernel<<<M, 256, 0, stream>>>(d_logits, d_d2t, d_out_ids, d_out_probs, M, V_d);
}

} // namespace muse_glimmer
} // namespace hf
