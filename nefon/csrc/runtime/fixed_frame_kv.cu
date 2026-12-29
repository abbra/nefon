#include "fixed_frame_kv.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>

namespace hf {
namespace fixed_frame {

namespace {

template <typename T>
__device__ __forceinline__ float kv_to_f32(T x);

template <>
__device__ __forceinline__ float kv_to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float kv_to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T f32_to_kv(float x);

template <>
__device__ __forceinline__ __half f32_to_kv<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_kv<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

__global__ void ff_init_mass_kernel(float* __restrict__ d_mass, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) d_mass[idx] = 1.0f;
}

// Partial RotateHalf (NeoX) RoPE in-place on `d_k`.
// Grid: (count, n_layers * n_kv_heads), Block: min(256, rotary_dim / 2).
template <typename T>
__global__ void ff_rope_kernel(
    T* __restrict__ d_k,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int start_pos,
    int count,
    const int32_t* __restrict__ d_positions,
    int base_rope_pos,
    float rope_theta,
    float sign) // +1.0f for forward, -1.0f for inverse
{
    const int i = blockIdx.x;
    if (i >= count) return;
    const int lh = blockIdx.y;
    const int layer = lh / n_kv_heads;
    const int head  = lh % n_kv_heads;
    const int pair  = threadIdx.x;
    const int half_r = rotary_dim >> 1;
    if (pair >= half_r) return;

    const float pos = d_positions
        ? static_cast<float>(d_positions[i])
        : static_cast<float>(base_rope_pos + i);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim));
    const float angle = sign * pos * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    const size_t tok_idx = static_cast<size_t>(layer) * layer_stride_tokens +
                           static_cast<size_t>(slot_base_tok + start_pos + i);
    T* row = d_k + (tok_idx * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(head)) * static_cast<size_t>(head_dim);

    const float x0 = kv_to_f32(row[pair]);
    const float x1 = kv_to_f32(row[pair + half_r]);
    row[pair]          = f32_to_kv<T>(x0 * c - x1 * s);
    row[pair + half_r] = f32_to_kv<T>(x1 * c + x0 * s);
}

// ============================================================================
// Fixed-Frame Cosine-Similarity Well-Merging Kernel (Tiled B_TILE = 16)
//
// Grid: (n_layers * n_kv_heads), Block: 256 threads.
// Each block owns one independent (layer, kv_head) slice and absorbs
// `bridge_count` evicted tokens into `gist_cap` wells in micro-batches of
// `B_TILE = 16`:
//   Step A: Cache 16 unit-normalized bridge keys in shared memory (`16 * D` f32).
//           Each thread scans a strided subset of `g in [0, gist_cap)`, reading
//           each gist key ONCE for all 16 bridge tokens (16x bandwidth savings!)
//           and tracking the best `(score, well_idx)` per bridge token.
//   Step B: Block-wide deterministic argmax reduction for each of the `B_TILE`
//           bridge tokens (tie-breaking on lowest well index for bit-exact CPU
//           vs GPU parity).
//   Step C: For each `b in [0, cur_b)` in order, all threads cooperate across
//           `d in [0, head_dim)` to apply the FP32 mass-weighted merge into
//           `K[g*], V[g*]` and increment `mass[g*] += 1.0f`.
// ============================================================================
static constexpr int FF_B_TILE = 16;
static constexpr int FF_THREADS = 256;

template <typename T>
__global__ __launch_bounds__(FF_THREADS)
void ff_cosine_merge_kernel(
    T* __restrict__ d_k,
    T* __restrict__ d_v,
    float* __restrict__ d_gist_mass, // [n_layers, n_kv_heads, gist_cap]
    int n_kv_heads,
    int head_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int gist_start,
    int gist_cap,
    int bridge_start,
    int bridge_count,
    float lambda_mass,
    float sharpness_mass_cap,
    float sharpness_penalty)
{
    const int lh    = blockIdx.x;
    const int layer = lh / n_kv_heads;
    const int head  = lh % n_kv_heads;
    const int tid   = threadIdx.x;

    const size_t layer_tok_base = static_cast<size_t>(layer) * layer_stride_tokens +
                                  static_cast<size_t>(slot_base_tok);
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t head_off  = static_cast<size_t>(head) * static_cast<size_t>(head_dim);
    float* mass_lh = d_gist_mass + static_cast<size_t>(lh) * static_cast<size_t>(gist_cap);

    // Dynamic shared memory:
    //   float s_bk[FF_B_TILE * head_dim]         (unit-normalized bridge keys)
    //   float s_best_val[FF_THREADS]             (block reduction scratch)
    //   int   s_best_idx[FF_THREADS]             (block reduction scratch)
    //   int   s_winner[FF_B_TILE]                (selected gist well per bridge tok)
    extern __shared__ float smem[];
    float* s_bk       = smem;
    float* s_best_val = s_bk + FF_B_TILE * head_dim;
    int*   s_best_idx = reinterpret_cast<int*>(s_best_val + FF_THREADS);
    int*   s_winner   = s_best_idx + FF_THREADS;

    for (int b0 = 0; b0 < bridge_count; b0 += FF_B_TILE) {
        const int cur_b = min(FF_B_TILE, bridge_count - b0);

        // 1. Load & L2-normalize `cur_b` bridge keys into shared memory.
        for (int bi = 0; bi < cur_b; ++bi) {
            const size_t b_tok = layer_tok_base + static_cast<size_t>(bridge_start + b0 + bi);
            const T* kb_row = d_k + b_tok * kv_stride + head_off;
            float val = (tid < head_dim) ? kv_to_f32(kb_row[tid]) : 0.0f;
            float sq = val * val;
            s_best_val[tid] = sq;
            __syncthreads();
            for (int off = FF_THREADS >> 1; off > 0; off >>= 1) {
                if (tid < off) s_best_val[tid] += s_best_val[tid + off];
                __syncthreads();
            }
            const float inv_norm = rsqrtf(s_best_val[0] + 1e-12f);
            if (tid < head_dim) {
                s_bk[bi * head_dim + tid] = val * inv_norm;
            }
            __syncthreads();
        }

        // 2. Each thread tracks local best well across its assigned gist slots for all `cur_b` bridge tokens.
        float local_best_s[FF_B_TILE];
        int   local_best_g[FF_B_TILE];
        for (int bi = 0; bi < cur_b; ++bi) {
            local_best_s[bi] = -1e30f;
            local_best_g[bi] = 0;
        }

        for (int g = tid; g < gist_cap; g += FF_THREADS) {
            const size_t g_tok = layer_tok_base + static_cast<size_t>(gist_start + g);
            const T* kg_row = d_k + g_tok * kv_stride + head_off;

            float g_norm2 = 0.0f;
            float dots[FF_B_TILE];
            for (int bi = 0; bi < cur_b; ++bi) dots[bi] = 0.0f;

            for (int d = 0; d < head_dim; ++d) {
                const float kd = kv_to_f32(kg_row[d]);
                g_norm2 += kd * kd;
                for (int bi = 0; bi < cur_b; ++bi) {
                    dots[bi] = fmaf(kd, s_bk[bi * head_dim + d], dots[bi]);
                }
            }
            const float g_inv_norm = rsqrtf(g_norm2 + 1e-12f);
            const float mg = fmaxf(mass_lh[g], 1.0f);
            float damp = lambda_mass * log1pf(mg - 1.0f);
            if (mg >= sharpness_mass_cap) {
                damp += sharpness_penalty * (1.0f + logf(mg / sharpness_mass_cap));
            }
            for (int bi = 0; bi < cur_b; ++bi) {
                const float sc = dots[bi] * g_inv_norm - damp;
                if (sc > local_best_s[bi] || (sc == local_best_s[bi] && g < local_best_g[bi])) {
                    local_best_s[bi] = sc;
                    local_best_g[bi] = g;
                }
            }
        }

        // 3. Deterministic block-wide argmax for each bridge token in the micro-batch.
        for (int bi = 0; bi < cur_b; ++bi) {
            s_best_val[tid] = local_best_s[bi];
            s_best_idx[tid] = local_best_g[bi];
            __syncthreads();
            for (int off = FF_THREADS >> 1; off > 0; off >>= 1) {
                if (tid < off) {
                    const float v0 = s_best_val[tid];
                    const float v1 = s_best_val[tid + off];
                    const int   i0 = s_best_idx[tid];
                    const int   i1 = s_best_idx[tid + off];
                    if (v1 > v0 || (v1 == v0 && i1 < i0)) {
                        s_best_val[tid] = v1;
                        s_best_idx[tid] = i1;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                s_winner[bi] = s_best_idx[0];
            }
            __syncthreads();
        }

        // 4. Sequential mass-weighted merge into winning wells (threads parallelize across head_dim).
        for (int bi = 0; bi < cur_b; ++bi) {
            const int g_star = s_winner[bi];
            const float m_old = fmaxf(mass_lh[g_star], 1.0f);
            const float m_new = m_old + 1.0f;
            const float w_old = m_old / m_new;
            const float w_new = 1.0f / m_new;

            const size_t g_tok = layer_tok_base + static_cast<size_t>(gist_start + g_star);
            const size_t b_tok = layer_tok_base + static_cast<size_t>(bridge_start + b0 + bi);
            T* kg_row = d_k + g_tok * kv_stride + head_off;
            T* vg_row = d_v + g_tok * kv_stride + head_off;
            const T* kb_row = d_k + b_tok * kv_stride + head_off;
            const T* vb_row = d_v + b_tok * kv_stride + head_off;

            for (int d = tid; d < head_dim; d += FF_THREADS) {
                const float kn = w_old * kv_to_f32(kg_row[d]) + w_new * kv_to_f32(kb_row[d]);
                const float vn = w_old * kv_to_f32(vg_row[d]) + w_new * kv_to_f32(vb_row[d]);
                kg_row[d] = f32_to_kv<T>(kn);
                vg_row[d] = f32_to_kv<T>(vn);
            }
            __syncthreads();
            if (tid == 0) {
                mass_lh[g_star] = m_new;
            }
            __syncthreads();
        }
    }
}

// Update bounded log-mass attention bias for `[gist_start, gist_start + gist_cap)`
// from the mean mass across all `(n_layers, n_kv_heads)` at each gist well, and zero
// vacated tail positions `[new_cur_pos, old_cur_pos)`.
__global__ void ff_update_bias_kernel(
    const float* __restrict__ d_gist_mass, // [n_layers * n_kv_heads, gist_cap]
    float* __restrict__ d_logit_bias,
    const int32_t* __restrict__ d_page_table,
    int bias_capacity,
    int num_lh,
    int gist_start,
    int gist_cap,
    int new_cur_pos,
    int old_cur_pos,
    float alpha,
    float max_bias)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gist_cap) {
        float sum_m = 0.0f;
        for (int lh = 0; lh < num_lh; ++lh) {
            sum_m += d_gist_mass[static_cast<size_t>(lh) * static_cast<size_t>(gist_cap) + idx];
        }
        const float mean_m = sum_m / static_cast<float>(max(1, num_lh));
        float bias = 0.0f;
        if (mean_m > 1.0f && alpha > 0.0f && max_bias > 0.0f) {
            bias = fminf(alpha * logf(mean_m), max_bias);
        }
        const int logical_p = gist_start + idx;
        const int phys_p = d_page_table
            ? ((d_page_table[logical_p >> 7] << 7) + (logical_p & 127))
            : logical_p;
        if (phys_p >= 0 && phys_p < bias_capacity) {
            d_logit_bias[phys_p] = bias;
        }
    }
    const int tail_n = old_cur_pos - new_cur_pos;
    if (idx < tail_n) {
        const int logical_p = new_cur_pos + idx;
        const int phys_p = d_page_table
            ? ((d_page_table[logical_p >> 7] << 7) + (logical_p & 127))
            : logical_p;
        if (phys_p >= 0 && phys_p < bias_capacity) {
            d_logit_bias[phys_p] = 0.0f;
        }
    }
}

// Shift exact window `[tail_start + bridge_count, cur_pos)` left by `bridge_count`
// in-place (safe sequential copy per `(layer, elem_in_kv_dim)` since dst < src!).
// Grid: (n_layers, ceil(kv_dim / 256)), Block: 256.
template <typename T>
__global__ void ff_shift_window_left_kernel(
    T* __restrict__ d_k,
    T* __restrict__ d_v,
    int kv_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int tail_start,
    int bridge_count,
    int move_count)
{
    const int layer = blockIdx.x;
    const int col   = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= kv_dim) return;

    const size_t base = static_cast<size_t>(layer) * layer_stride_tokens +
                        static_cast<size_t>(slot_base_tok);
    for (int i = 0; i < move_count; ++i) {
        const size_t dst = (base + static_cast<size_t>(tail_start + i)) * static_cast<size_t>(kv_dim) + col;
        const size_t src = (base + static_cast<size_t>(tail_start + bridge_count + i)) * static_cast<size_t>(kv_dim) + col;
        d_k[dst] = d_k[src];
        d_v[dst] = d_v[src];
    }
}

// Shift per-token logit bias in `[tail_start + bridge_count, cur_pos)` left by `bridge_count`
// so PHOTON log-mass biases stay aligned with their tokens and never leak onto shifted dense
// window tokens. Sequential single-thread loop (move_count <= frame_cap, safe since dst < src).
__global__ void ff_shift_bias_left_kernel(
    float* __restrict__ d_logit_bias,
    const int32_t* __restrict__ d_page_table,
    int bias_capacity,
    int tail_start,
    int bridge_count,
    int move_count)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < move_count; ++i) {
        const int dst_l = tail_start + i;
        const int src_l = tail_start + bridge_count + i;
        const int dst_p = d_page_table
            ? ((d_page_table[dst_l >> 7] << 7) + (dst_l & 127))
            : dst_l;
        const int src_p = d_page_table
            ? ((d_page_table[src_l >> 7] << 7) + (src_l & 127))
            : src_l;
        if (dst_p >= 0 && dst_p < bias_capacity && src_p >= 0 && src_p < bias_capacity) {
            d_logit_bias[dst_p] = d_logit_bias[src_p];
        }
    }
}

template <typename T>
void launch_compact_impl(
    T* d_k,
    T* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    if (n_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0 || bridge_count <= 0) return;
    const int tail_start = cfg.tail_start();
    const int avail = std::max(0, cur_pos - tail_start);
    const int eff_bridge = std::min(bridge_count, avail);
    if (eff_bridge <= 0) return;

    const int num_lh = n_layers * n_kv_heads;
    const size_t smem_bytes =
        static_cast<size_t>(FF_B_TILE * head_dim) * sizeof(float) +
        static_cast<size_t>(FF_THREADS) * sizeof(float) +
        static_cast<size_t>(FF_THREADS + FF_B_TILE) * sizeof(int);

    ff_cosine_merge_kernel<T><<<num_lh, FF_THREADS, smem_bytes, stream>>>(
        d_k, d_v, d_gist_mass,
        n_kv_heads, head_dim, layer_stride_tokens, slot_base_tok,
        cfg.gist_start(), cfg.gist_cap,
        tail_start, eff_bridge,
        cfg.lambda_mass, cfg.sharpness_mass_cap, cfg.sharpness_penalty);

    const int move_count = cur_pos - (tail_start + eff_bridge);
    if (move_count > 0) {
        const int kv_dim = n_kv_heads * head_dim;
        dim3 grid(n_layers, (kv_dim + 255) / 256);
        ff_shift_window_left_kernel<T><<<grid, 256, 0, stream>>>(
            d_k, d_v, kv_dim, layer_stride_tokens, slot_base_tok,
            tail_start, eff_bridge, move_count);
        if (d_logit_bias != nullptr && bias_capacity > 0) {
            ff_shift_bias_left_kernel<<<1, 1, 0, stream>>>(
                d_logit_bias, d_page_table, bias_capacity,
                tail_start, eff_bridge, move_count);
        }
    }

    if (d_logit_bias != nullptr && bias_capacity > 0) {
        const int new_cur_pos = cur_pos - eff_bridge;
        const int work = std::max(cfg.gist_cap, eff_bridge);
        const int blocks = (work + 255) / 256;
        ff_update_bias_kernel<<<blocks, 256, 0, stream>>>(
            d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
            num_lh, cfg.gist_start(), cfg.gist_cap,
            new_cur_pos, cur_pos,
            cfg.mass_bias_alpha, cfg.mass_bias_max);
    }
}

template <typename T>
void launch_rope_impl(
    T* d_k,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int start_pos,
    int count,
    const int32_t* d_positions,
    int base_rope_pos,
    float rope_theta,
    bool inverse,
    cudaStream_t stream)
{
    if (rotary_dim <= 0 || count <= 0 || n_layers <= 0 || n_kv_heads <= 0) return;
    const int half_r = std::min(rotary_dim >> 1, head_dim >> 1);
    if (half_r <= 0) return;
    dim3 grid(count, n_layers * n_kv_heads);
    ff_rope_kernel<T><<<grid, half_r, 0, stream>>>(
        d_k, n_kv_heads, head_dim, half_r << 1,
        layer_stride_tokens, slot_base_tok,
        start_pos, count, d_positions, base_rope_pos,
        rope_theta, inverse ? -1.0f : 1.0f);
}

template <typename T>
void launch_compact_rope_impl(
    T* d_k,
    T* d_v,
    float* d_gist_mass,
    float* d_logit_bias,
    const int32_t* d_page_table,
    int bias_capacity,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    size_t layer_stride_tokens,
    int slot_base_tok,
    int cur_pos,
    int bridge_count,
    const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    const int tail_start = cfg.tail_start();
    const int eff_bridge = std::min(bridge_count, std::max(0, cur_pos - tail_start));
    if (eff_bridge <= 0) return;

    if (rotary_dim > 0) {
        // 1. Un-rotate gist wells (from canonical positions) and bridge tokens (from tail_start)
        //    into the shared Pre-RoPE semantic frame.
        launch_rope_impl<T>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                            layer_stride_tokens, slot_base_tok,
                            cfg.gist_start(), cfg.gist_cap,
                            nullptr, cfg.gist_start(), rope_theta, /*inverse=*/true, stream);
        launch_rope_impl<T>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                            layer_stride_tokens, slot_base_tok,
                            tail_start, eff_bridge,
                            nullptr, tail_start, rope_theta, /*inverse=*/true, stream);
    }

    // 2. Cosine-merge in Pre-RoPE space + update bias + shift remaining window left.
    launch_compact_impl<T>(d_k, d_v, d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
                           n_layers, n_kv_heads, head_dim, layer_stride_tokens, slot_base_tok,
                           cur_pos, eff_bridge, cfg, stream);

    if (rotary_dim > 0) {
        // 3. Re-rotate gist wells back to canonical positions, and apply relative RoPE shift
        //    of `-eff_bridge` to the shifted exact window so its relative distance to future
        //    query positions matches its new physical frame indices!
        launch_rope_impl<T>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                            layer_stride_tokens, slot_base_tok,
                            cfg.gist_start(), cfg.gist_cap,
                            nullptr, cfg.gist_start(), rope_theta, /*inverse=*/false, stream);
        const int move_count = cur_pos - (tail_start + eff_bridge);
        if (move_count > 0) {
            // Shifting position p -> p - eff_bridge is a single rotation by -eff_bridge!
            // Pass base_rope_pos = eff_bridge with inverse = true -> angle = -eff_bridge * inv_freq!
            // Wait: `ff_rope_kernel` adds `+ i` to `base_rope_pos` when `d_positions == nullptr`,
            // so for constant shift `-eff_bridge`, un-rotate from old pos then rotate to new pos:
            launch_rope_impl<T>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                                layer_stride_tokens, slot_base_tok,
                                tail_start, move_count,
                                nullptr, tail_start + eff_bridge, rope_theta, /*inverse=*/true, stream);
            launch_rope_impl<T>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                                layer_stride_tokens, slot_base_tok,
                                tail_start, move_count,
                                nullptr, tail_start, rope_theta, /*inverse=*/false, stream);
        }
    }
}

} // namespace

void launch_fixed_frame_init_mass(float* d_gist_mass, int total_wells, cudaStream_t stream) {
    if (!d_gist_mass || total_wells <= 0) return;
    const int blocks = (total_wells + 255) / 256;
    ff_init_mass_kernel<<<blocks, 256, 0, stream>>>(d_gist_mass, total_wells);
}

void launch_fixed_frame_rope_f16(
    __half* d_k, int n_layers, int n_kv_heads, int head_dim, int rotary_dim,
    size_t layer_stride_tokens, int slot_base_tok, int start_pos, int count,
    const int32_t* d_positions, int base_rope_pos, float rope_theta, bool inverse,
    cudaStream_t stream)
{
    launch_rope_impl<__half>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                             layer_stride_tokens, slot_base_tok, start_pos, count,
                             d_positions, base_rope_pos, rope_theta, inverse, stream);
}

void launch_fixed_frame_rope_bf16(
    __nv_bfloat16* d_k, int n_layers, int n_kv_heads, int head_dim, int rotary_dim,
    size_t layer_stride_tokens, int slot_base_tok, int start_pos, int count,
    const int32_t* d_positions, int base_rope_pos, float rope_theta, bool inverse,
    cudaStream_t stream)
{
    launch_rope_impl<__nv_bfloat16>(d_k, n_layers, n_kv_heads, head_dim, rotary_dim,
                                    layer_stride_tokens, slot_base_tok, start_pos, count,
                                    d_positions, base_rope_pos, rope_theta, inverse, stream);
}

void launch_fixed_frame_compact_f16(
    __half* d_k, __half* d_v, float* d_gist_mass, float* d_logit_bias,
    const int32_t* d_page_table, int bias_capacity,
    int n_layers, int n_kv_heads, int head_dim,
    size_t layer_stride_tokens, int slot_base_tok,
    int cur_pos, int bridge_count, const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    launch_compact_impl<__half>(d_k, d_v, d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
                                n_layers, n_kv_heads, head_dim, layer_stride_tokens, slot_base_tok,
                                cur_pos, bridge_count, cfg, stream);
}

void launch_fixed_frame_compact_bf16(
    __nv_bfloat16* d_k, __nv_bfloat16* d_v, float* d_gist_mass, float* d_logit_bias,
    const int32_t* d_page_table, int bias_capacity,
    int n_layers, int n_kv_heads, int head_dim,
    size_t layer_stride_tokens, int slot_base_tok,
    int cur_pos, int bridge_count, const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    launch_compact_impl<__nv_bfloat16>(d_k, d_v, d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
                                       n_layers, n_kv_heads, head_dim, layer_stride_tokens, slot_base_tok,
                                       cur_pos, bridge_count, cfg, stream);
}

void launch_fixed_frame_compact_rope_f16(
    __half* d_k, __half* d_v, float* d_gist_mass, float* d_logit_bias,
    const int32_t* d_page_table, int bias_capacity,
    int n_layers, int n_kv_heads, int head_dim, int rotary_dim, float rope_theta,
    size_t layer_stride_tokens, int slot_base_tok,
    int cur_pos, int bridge_count, const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    launch_compact_rope_impl<__half>(d_k, d_v, d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
                                     n_layers, n_kv_heads, head_dim, rotary_dim, rope_theta,
                                     layer_stride_tokens, slot_base_tok, cur_pos, bridge_count,
                                     cfg, stream);
}

void launch_fixed_frame_compact_rope_bf16(
    __nv_bfloat16* d_k, __nv_bfloat16* d_v, float* d_gist_mass, float* d_logit_bias,
    const int32_t* d_page_table, int bias_capacity,
    int n_layers, int n_kv_heads, int head_dim, int rotary_dim, float rope_theta,
    size_t layer_stride_tokens, int slot_base_tok,
    int cur_pos, int bridge_count, const FixedFrameConfig& cfg,
    cudaStream_t stream)
{
    launch_compact_rope_impl<__nv_bfloat16>(d_k, d_v, d_gist_mass, d_logit_bias, d_page_table, bias_capacity,
                                            n_layers, n_kv_heads, head_dim, rotary_dim, rope_theta,
                                            layer_stride_tokens, slot_base_tok, cur_pos, bridge_count,
                                            cfg, stream);
}

} // namespace fixed_frame
} // namespace hf
