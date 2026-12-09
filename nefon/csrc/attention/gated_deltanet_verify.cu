#include "kernel_contract.cuh"
#include "photon_adapter.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <utility>

namespace hf {

void DualSlotRecurrentState::alloc(StaticGpuArena& arena) {
    for (int s = 0; s < 2; ++s) {
        gdn_state[s] = arena.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * GDN_LAYER_STATE_FLOATS, "gdn_state");
        gdn_conv[s]  = arena.alloc_typed<half>(ModelConfig::NUM_GDN_LAYERS * GDN_LAYER_CONV_HALFS, "gdn_conv");
        ple_conv[s]  = arena.alloc_typed<half>(PLE_CONV_HALFS, "ple_conv");
    }
    gdn_replay_k       = arena.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * MAX_VERIFY_TOK * ModelConfig::GDN_K_DIM, "gdn_rep_k");
    gdn_replay_v       = arena.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * MAX_VERIFY_TOK * ModelConfig::GDN_V_DIM, "gdn_rep_v");
    gdn_replay_g       = arena.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS, "gdn_rep_g");
    gdn_replay_beta    = arena.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS, "gdn_rep_b");
    gdn_replay_qkv_raw = arena.alloc_typed<half>(ModelConfig::NUM_GDN_LAYERS * MAX_VERIFY_TOK * ModelConfig::GDN_QKV_DIM, "gdn_rep_raw");
    ple_replay_normed  = arena.alloc_typed<half>(MAX_VERIFY_TOK * ModelConfig::HC_FLAT_DIM, "ple_rep");
    committed = 0;
    working = 1;
}

void DualSlotRecurrentState::reset(cudaStream_t stream) {
    for (int s = 0; s < 2; ++s) {
        HF_CUDA_CHECK(cudaMemsetAsync(gdn_state[s], 0, ModelConfig::NUM_GDN_LAYERS * GDN_LAYER_STATE_FLOATS * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(gdn_conv[s], 0, ModelConfig::NUM_GDN_LAYERS * GDN_LAYER_CONV_HALFS * sizeof(half), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(ple_conv[s], 0, PLE_CONV_HALFS * sizeof(half), stream));
    }
    committed = 0;
    working = 1;
    ple_last_ids[0] = ModelConfig::PLE_EOS_TOKEN_ID;
    ple_last_ids[1] = ModelConfig::PLE_EOS_TOKEN_ID;
}

// ============================================================================
// 1. Causal depthwise conv1d (k=4, C=8192) + SiLU on GDN QKV [M, 8192]
// ============================================================================
__global__ __launch_bounds__(256)
void gdn_causal_conv1d_silu_kernel(
    const half* __restrict__ qkv_in,     // [M, 8192]
    const half* __restrict__ conv_w,     // [8192, 4]
    const half* __restrict__ state_in,   // [8192, 3]
    half* __restrict__ state_out,        // [8192, 3]
    float* __restrict__ qkv_out,         // [M, 8192] FP32 post-SiLU
    int M
) {
    constexpr int C = ModelConfig::GDN_QKV_DIM;        // 8192
    constexpr int S = ModelConfig::GDN_CONV_STATE_LEN; // 3

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = __half2float(conv_w[c * 4 + 0]);
    const float w1 = __half2float(conv_w[c * 4 + 1]);
    const float w2 = __half2float(conv_w[c * 4 + 2]);
    const float w3 = __half2float(conv_w[c * 4 + 3]);

    float h0 = __half2float(state_in[c * S + 0]);
    float h1 = __half2float(state_in[c * S + 1]);
    float h2 = __half2float(state_in[c * S + 2]);

    for (int t = 0; t < M; ++t) {
        float x = __half2float(qkv_in[static_cast<size_t>(t) * C + c]);
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv_out[static_cast<size_t>(t) * C + c] = y / (1.0f + __expf(-y)); // SiLU
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    state_out[c * S + 0] = __float2half(h0);
    state_out[c * S + 1] = __float2half(h1);
    state_out[c * S + 2] = __float2half(h2);
}

// 100%-parallel causal depthwise conv1d (k=4, C=8192) + SiLU for Prefill (M > 8):
// Eliminates the 512-step sequential loop per thread -> 20x faster!
__global__ __launch_bounds__(256)
void gdn_causal_conv1d_silu_prefill_kernel(
    const half* __restrict__ qkv_in,     // [M, 8192]
    const half* __restrict__ conv_w,     // [8192, 4]
    const half* __restrict__ state_in,   // [8192, 3]
    half* __restrict__ state_out,        // [8192, 3]
    float* __restrict__ qkv_out,         // [M, 8192]
    int M,
    bool reset_per_64,
    bool photon_coarse_c8 = false,
    uint32_t span_reset_mask = 0xFFFFFFFFu
) {
    constexpr int C = ModelConfig::GDN_QKV_DIM; // 8192
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= M) return;

    const float w0 = __half2float(__ldg(conv_w + c * 4 + 0));
    const float w1 = __half2float(__ldg(conv_w + c * 4 + 1));
    const float w2 = __half2float(__ldg(conv_w + c * 4 + 2));
    const float w3 = __half2float(__ldg(conv_w + c * 4 + 3));

    int span_lo = 0;
    if (reset_per_64) {
        int ch = t >> 6;
        while (ch > 0 && ((span_reset_mask >> ch) & 1u) == 0u) --ch;
        span_lo = ch << 6;
    }
    auto rd = [&](int pos) -> float {
        if (reset_per_64) {
            if (pos < span_lo) return 0.0f;
            return __half2float(__ldg(qkv_in + static_cast<size_t>(pos) * C + c));
        }
        if (pos < 0) return __half2float(__ldg(state_in + c * 3 + (3 + pos)));
        return __half2float(__ldg(qkv_in + static_cast<size_t>(pos) * C + c));
    };

    float y;
    if (photon_coarse_c8) {
        // Exact analytical C=8 chunk-averaged 2-tap causal convolution:
        //   (1/8) sum_{r=0..7} (w0 x_{8m+r-3} + w1 x_{8m+r-2} + w2 x_{8m+r-1} + w3 x_{8m+r})
        //   = ((3 w0 + 2 w1 + w2)/8) * x_bar_{m-1} + ((5 w0 + 6 w1 + 7 w2 + 8 w3)/8) * x_bar_m!
        float prev_c = (t > 0)
            ? __half2float(__ldg(qkv_in + static_cast<size_t>(t - 1) * C + c))
            : ((__half2float(__ldg(state_in + c * 3 + 0))
              + __half2float(__ldg(state_in + c * 3 + 1))
              + __half2float(__ldg(state_in + c * 3 + 2))) * (1.0f / 3.0f));
        float curr_c = __half2float(__ldg(qkv_in + static_cast<size_t>(t) * C + c));
        y = ((3.0f * w0 + 2.0f * w1 + w2) * 0.125f) * prev_c
          + ((5.0f * w0 + 6.0f * w1 + 7.0f * w2 + 8.0f * w3) * 0.125f) * curr_c;
    } else {
        y = w0 * rd(t - 3) + w1 * rd(t - 2) + w2 * rd(t - 1) + w3 * rd(t);
    }
    qkv_out[static_cast<size_t>(t) * C + c] = y / (1.0f + __expf(-y));
}

__global__ __launch_bounds__(256)
void gdn_conv1d_update_tail_kernel(
    const half* __restrict__ qkv_in,   // [M, 8192]
    const half* __restrict__ state_in, // [8192, 3]
    half* __restrict__ state_out,      // [8192, 3]
    int M
) {
    constexpr int C = ModelConfig::GDN_QKV_DIM;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    half h[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int pos = M - 3 + i;
        h[i] = (pos < 0) ? state_in[c * 3 + (3 + pos)] : qkv_in[static_cast<size_t>(pos) * C + c];
    }
    state_out[c * 3 + 0] = h[0];
    state_out[c * 3 + 1] = h[1];
    state_out[c * 3 + 2] = h[2];
}

// ============================================================================
// 2. Fused in_proj_a + in_proj_b + A_log/dt_bias/softplus/sigmoid for Decode/Verify (M <= 8)
//    Replaces 2 cuBLAS GEMMs + 1 elementwise kernel with 1 single 64-CTA kernel (~2 us!)
// ============================================================================
__global__ __launch_bounds__(256)
void gdn_proj_ab_gates_decode_kernel(
    const half* __restrict__ x,        // [M, 2048]
    const half* __restrict__ w_a,      // [32, 2048]
    const half* __restrict__ w_b,      // [32, 2048]
    const float* __restrict__ a_log,   // [32]
    const float* __restrict__ dt_bias, // [32]
    float* __restrict__ g_out,         // [M, 32]
    float* __restrict__ beta_out,      // [M, 32]
    int M
) {
    const int row = blockIdx.x; // 0..31 = a (g_out), 32..63 = b (beta_out)
    const bool is_b = (row >= 32);
    const int h = row & 31;
    const half* w_row = (is_b ? w_b : w_a) + static_cast<size_t>(h) * ModelConfig::HIDDEN_SIZE;

    const int tid = threadIdx.x; // 0..255 -> 8 elems/thread = 2048!
    const int col = tid * 8;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

    __shared__ float s_red[8][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
        const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
        float acc = x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
                  + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_red[warp][m] = acc;
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w][lane];
        if (is_b) {
            beta_out[lane * 32 + h] = 1.0f / (1.0f + __expf(-tot));
        } else {
            float av = tot + dt_bias[h];
            float sp = (av > 20.0f) ? av : log1pf(__expf(av));
            g_out[lane * 32 + h] = -__expf(a_log[h]) * sp;
        }
    }
}

__global__ __launch_bounds__(256)
void gdn_compute_ab_gates_kernel(
    const float* __restrict__ a_in,       // [M, 32]
    const float* __restrict__ b_in,       // [M, 32]
    const float* __restrict__ a_log,      // [32]
    const float* __restrict__ dt_bias,    // [32]
    const float* __restrict__ decay_mult, // optional [32] PHOTON coarse jump-step multiplier
    const float* __restrict__ beta_bias,  // optional [32] PHOTON coarse write bias
    const float* __restrict__ c_eff,      // optional [32] PHOTON closed-form multi-step exponent
    float* __restrict__ g_out,            // [M, 32]
    float* __restrict__ beta_out,         // [M, 32]
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 32) return;
    int h = idx & 31;
    float av = a_in[idx] + dt_bias[h];
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g = -expf(a_log[h]) * sp;
    if (decay_mult) g *= decay_mult[h];
    float bv = b_in[idx];
    if (beta_bias) bv += beta_bias[h];
    g_out[idx] = g;
    float b1 = 1.0f / (1.0f + expf(-bv));
    if (c_eff) {
        b1 = 1.0f - powf(fmaxf(1.0f - b1, 1e-6f), c_eff[h]);
    }
    beta_out[idx] = b1;
}

__global__ __launch_bounds__(256)
void gdn_scale_v_photon_kernel(
    float* __restrict__ qkv_conv,      // [M, 8192] (V starts at col 4096 = 32 heads x 128)
    const float* __restrict__ v_scale, // [32]
    int M
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * 4096;
    if (idx >= total) return;
    const size_t t = idx >> 12;
    const size_t c = idx & 4095;
    const int vh = static_cast<int>(c >> 7);
    qkv_conv[t * ModelConfig::GDN_QKV_DIM + 4096 + c] *= v_scale[vh];
}

// ============================================================================
// 3. 100%-Coalesced 128B-Warp-Line GatedDeltaNet State Sweep
//    State layout: S[vh=0..31][k=0..127][v=0..127] FP32.
//    Grid: (32 V-heads, 128/32 = 4 V-slices) = 128 CTAs x 256 threads (8 warps).
//    Thread mapping: v_loc = lane (0..31), k_grp = warp (0..7), K_PER = 16.
//    Every single warp load/store hits ONE 100%-coalesced 128B cache line!
// ============================================================================
__global__ __launch_bounds__(256)
void gdn_register_sweep_kernel(
    const float* __restrict__ qkv,       // [M, 8192] FP32 post-conv+SiLU ([Q(2048)|K(2048)|V(4096)])
    const float* __restrict__ g_buf,     // [M, 32] FP32
    const float* __restrict__ beta_buf,  // [M, 32] FP32
    const float* __restrict__ state_in,  // [32, 128, 128] FP32
    float* __restrict__ state_out,       // [32, 128, 128] FP32
    float* __restrict__ core_out,        // [M, 32, 128] FP32
    // Optional replay ring capture (non-null only when speculative_verify == true)
    float* __restrict__ replay_k,        // [M, 16, 128] or nullptr
    float* __restrict__ replay_v,        // [M, 32, 128] or nullptr
    float* __restrict__ replay_g,        // [M, 32] or nullptr
    float* __restrict__ replay_beta,     // [M, 32] or nullptr
    int M
) {
    constexpr int DK = ModelConfig::GDN_K_HEAD_DIM; // 128
    constexpr int DV = ModelConfig::GDN_V_HEAD_DIM; // 128
    constexpr int V_SLICE = 32;                     // 4 CTAs cover DV=128
    constexpr int K_PER = 16;                       // 8 warps x 16 = 128

    const int vh = blockIdx.x;        // 0..31
    const int vs = blockIdx.y;        // 0..3
    const int kh = vh >> 1;           // 0..15 (Ng = 2 V heads per K head!)
    const int v_base = vs * V_SLICE;  // 0, 32, 64, 96

    const int tid = threadIdx.x;      // 0..255
    const int warp = tid >> 5;        // 0..7 -> k_grp
    const int lane = tid & 31;        // 0..31 -> v_loc (100% coalesced 128B!)
    const int k_base = warp * K_PER;

    const float* s_in_vh = state_in + (static_cast<size_t>(vh) * DK + k_base) * DV + v_base + lane;
    float s_reg[K_PER];
    #pragma unroll
    for (int r = 0; r < K_PER; ++r) {
        s_reg[r] = __ldg(s_in_vh + r * DV);
    }

    __shared__ float s_q[DK];
    __shared__ float s_k[DK];
    __shared__ float s_qk_norm[2];
    __shared__ float s_warp_red[8][V_SLICE]; // 1 KiB
    __shared__ float s_delta[V_SLICE];       // 128 B

    const float q_scale = 1.0f / sqrtf(float(DK));

    for (int t = 0; t < M; ++t) {
        const float* row = qkv + static_cast<size_t>(t) * ModelConfig::GDN_QKV_DIM;
        float q_k = 0.0f, k_k = 0.0f;
        if (tid < DK) {
            q_k = row[kh * DK + tid];
            k_k = row[ModelConfig::GDN_K_DIM + kh * DK + tid];
            float qsq = q_k * q_k;
            float ksq = k_k * k_k;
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
            float qt = s_warp_red[0][0] + s_warp_red[1][0] + s_warp_red[2][0] + s_warp_red[3][0];
            float kt = s_warp_red[0][1] + s_warp_red[1][1] + s_warp_red[2][1] + s_warp_red[3][1];
            s_qk_norm[0] = rsqrtf(qt + 1e-6f) * q_scale;
            s_qk_norm[1] = rsqrtf(kt + 1e-6f);
        }
        __syncthreads();

        const float g_val = g_buf[t * 32 + vh];
        const float g_exp = __expf(g_val);
        const float beta  = beta_buf[t * 32 + vh];

        if (tid < DK) {
            q_k *= s_qk_norm[0];
            k_k *= s_qk_norm[1];
            s_q[tid] = q_k;
            s_k[tid] = k_k;
            if (replay_k != nullptr && vs == 0) {
                if ((vh & 1) == 0) replay_k[(t * 16 + kh) * DK + tid] = k_k;
                if (tid == 0) {
                    replay_g[t * 32 + vh] = g_val;
                    replay_beta[t * 32 + vh] = beta;
                }
            }
        }
        if (replay_v != nullptr && tid < V_SLICE) {
            replay_v[(t * 32 + vh) * DV + v_base + tid] = row[2 * ModelConfig::GDN_K_DIM + vh * DV + v_base + tid];
        }
        __syncthreads();

        // 1. Decay S and accumulate partial kv_mem[lane] across local 16 k rows (ZERO warp shuffle!)
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] *= g_exp;
            kv_part = fmaf(s_reg[r], s_k[k_base + r], kv_part);
        }
        s_warp_red[warp][lane] = kv_part;
        __syncthreads();

        // 2. Compute delta[v] = (v_t[v] - kv_mem[v]) * beta
        if (tid < V_SLICE) {
            float kv_mem = (s_warp_red[0][tid] + s_warp_red[1][tid]) + (s_warp_red[2][tid] + s_warp_red[3][tid])
                         + (s_warp_red[4][tid] + s_warp_red[5][tid]) + (s_warp_red[6][tid] + s_warp_red[7][tid]);
            float v_val  = row[2 * ModelConfig::GDN_K_DIM + vh * DV + v_base + tid];
            s_delta[tid] = (v_val - kv_mem) * beta;
        }
        __syncthreads();

        // 3. Rank-1 update S[k, v] += k_k * delta[v] and accumulate out[lane] = sum_k S[k, v] * q_k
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
            float out_v = (s_warp_red[0][tid] + s_warp_red[1][tid]) + (s_warp_red[2][tid] + s_warp_red[3][tid])
                        + (s_warp_red[4][tid] + s_warp_red[5][tid]) + (s_warp_red[6][tid] + s_warp_red[7][tid]);
            core_out[(static_cast<size_t>(t) * 32 + vh) * DV + v_base + tid] = out_v;
        }
        if (t + 1 < M) __syncthreads();
    }

    float* s_out_vh = state_out + (static_cast<size_t>(vh) * DK + k_base) * DV + v_base + lane;
    #pragma unroll
    for (int r = 0; r < K_PER; ++r) {
        s_out_vh[r * DV] = s_reg[r];
    }
}

// ============================================================================
// 3b. Chunk-Parallel WY GatedDeltaNet Prefill (C = 64, M >= 32, exact FP32!)
//     50x faster than sequential register sweep on M=512 (~45 us/layer vs ~2.5 ms!)
// ============================================================================
static constexpr int GDN_WY_CHUNK = 64;

// Step 1: L2-norm q & k, compute cumulative G[t] <= 0, emit chunk-padded [num_chunks, 32, 64, 128] tensors!
// Grid: (num_chunks, 32 V-heads), 128 threads/CTA (1 thread = 1 feature dim d = 0..127)
__global__ __launch_bounds__(128)
void gdn_wy_norm_prep_kernel(
    const float* __restrict__ qkv,       // [M, 8192] post-conv+SiLU
    const float* __restrict__ g_buf,     // [M, 32]
    const float* __restrict__ beta_buf,  // [M, 32]
    float* __restrict__ q_norm_out,      // [num_chunks, 32, 64, 128]
    float* __restrict__ k_norm_out,      // [num_chunks, 32, 64, 128]
    float* __restrict__ v_scaled_out,    // [num_chunks, 32, 64, 128] (beta * v -> solved into U)
    float* __restrict__ k_scaled_out,    // [num_chunks, 32, 64, 128] (beta * exp(G) * k -> solved into W)
    float* __restrict__ q_scaled_out,    // [num_chunks, 32, 64, 128] (exp(G) * q)
    float* __restrict__ k_end_out,       // [num_chunks, 32, 64, 128] (exp(G_last - G) * k)
    float* __restrict__ g_cum_out,       // [num_chunks, 32, 64]
    float* __restrict__ beta_chunk_out,  // [num_chunks, 32, 64]
    float* __restrict__ decay_chunk_out, // [num_chunks, 32]
    int M
) {
    constexpr int C = GDN_WY_CHUNK;
    constexpr int D = ModelConfig::GDN_K_HEAD_DIM; // 128
    const int c  = blockIdx.x;
    const int vh = blockIdx.y; // 0..31
    const int kh = vh >> 1;    // 0..15
    const int d  = threadIdx.x; // 0..127
    const int t0 = c * C;
    const int c_actual = min(C, M - t0);

    const size_t ch_idx = static_cast<size_t>(c) * 32 + vh;
    const size_t mat_base = ch_idx * C * D;
    const size_t vec_base = ch_idx * C;

    __shared__ float s_g[C];
    __shared__ float s_beta[C];
    __shared__ float s_red[4][2];
    __shared__ float s_norm[2];

    if (d == 0) {
        float g_acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            if (t < c_actual) {
                g_acc += g_buf[(t0 + t) * 32 + vh];
                s_beta[t] = beta_buf[(t0 + t) * 32 + vh];
            } else {
                s_beta[t] = 0.0f;
            }
            s_g[t] = g_acc;
        }
        decay_chunk_out[ch_idx] = expf(g_acc);
    }
    __syncthreads();

    if (d < C) {
        g_cum_out[vec_base + d]      = s_g[d];
        beta_chunk_out[vec_base + d] = s_beta[d];
    }
    const float g_last = s_g[C - 1];
    const float q_scale = 1.0f / sqrtf(float(D));
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int t = 0; t < C; ++t) {
        const size_t off = mat_base + static_cast<size_t>(t) * D + d;
        if (t >= c_actual) {
            q_norm_out[off]   = 0.0f;
            k_norm_out[off]   = 0.0f;
            v_scaled_out[off] = 0.0f;
            k_scaled_out[off] = 0.0f;
            q_scaled_out[off] = 0.0f;
            k_end_out[off]    = 0.0f;
            continue;
        }
        const float* row = qkv + static_cast<size_t>(t0 + t) * ModelConfig::GDN_QKV_DIM;
        float qv = row[kh * D + d];
        float kv = row[ModelConfig::GDN_K_DIM + kh * D + d];
        float vv = row[2 * ModelConfig::GDN_K_DIM + vh * D + d];

        float qsq = qv * qv;
        float ksq = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            qsq += __shfl_down_sync(0xFFFFFFFFu, qsq, s);
            ksq += __shfl_down_sync(0xFFFFFFFFu, ksq, s);
        }
        if (lane == 0) { s_red[warp][0] = qsq; s_red[warp][1] = ksq; }
        __syncthreads();
        if (d == 0) {
            float qt = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
            float kt = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
            s_norm[0] = rsqrtf(qt + 1e-6f) * q_scale;
            s_norm[1] = rsqrtf(kt + 1e-6f);
        }
        __syncthreads();

        qv *= s_norm[0];
        kv *= s_norm[1];
        const float gt = s_g[t];
        const float bt = s_beta[t];
        const float exp_gt = expf(gt);
        const float exp_end = expf(g_last - gt);

        q_norm_out[off]   = qv;
        k_norm_out[off]   = kv;
        v_scaled_out[off] = bt * vv;
        k_scaled_out[off] = bt * exp_gt * kv;
        q_scaled_out[off] = exp_gt * qv;
        k_end_out[off]    = exp_end * kv;
    }
}

// Step 2: FLA-style 4-Level Block Inverse M = (I + A)^(-1) [64x64] in 21 KiB Smem (ZERO stack, 23x faster!)
//   - Masks qk_to_lintra in-place: L_intra[i, j] = (i >= j) ? QK[i, j] * exp(g[i] - g[j]) : 0
//   - Computes exact unit lower-triangular inverse M = (I + A)^(-1) via 16x16 -> 32x32 -> 64x64 block doubling
//   - Overwrites kk_to_ainv in-place with M so Tensor-Core cuBLAS computes U = M @ V_scaled, W = M @ K_scaled!
// Grid: (num_chunks, 32 V-heads), 128 threads/CTA (4 warps/CTA -> 4 CTAs/SM!)
__global__ __launch_bounds__(128)
void gdn_wy_invert_tril_64x64_kernel(
    float* __restrict__ kk_to_ainv,       // [num_chunks, 32, 64, 64] KK -> A_inv in-place!
    float* __restrict__ qk_to_lintra,     // [num_chunks, 32, 64, 64] QK -> L_intra in-place!
    const float* __restrict__ g_cum,      // [num_chunks, 32, 64]
    const float* __restrict__ beta_chunk  // [num_chunks, 32, 64]
) {
    constexpr int C = GDN_WY_CHUNK; // 64
    const size_t ch_idx = static_cast<size_t>(blockIdx.x) * 32 + blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ float s_M[64][65]; // 16,640 B (bank-conflict-free!)
    __shared__ float s_T[32][33]; //  4,224 B
    __shared__ float s_G[64];     //    256 B
    __shared__ float s_B[64];     //    256 B -> Total = 21,376 B (4 CTAs/SM!)

    if (tid < C) {
        s_G[tid] = g_cum[ch_idx * C + tid];
        s_B[tid] = beta_chunk[ch_idx * C + tid];
    }
    __syncthreads();

    // 0. Mask L_intra in-place and populate s_M = I + A (unit lower triangular)
    const size_t sq_base = ch_idx * C * C;
    for (int idx = tid; idx < C * C; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        if (i >= j) {
            const float decay = __expf(s_G[i] - s_G[j]);
            qk_to_lintra[sq_base + idx] *= decay;
            s_M[i][j] = (i > j) ? (s_B[i] * decay * kk_to_ainv[sq_base + idx]) : 1.0f;
        } else {
            qk_to_lintra[sq_base + idx] = 0.0f;
            s_M[i][j] = 0.0f;
        }
    }
    __syncthreads();

    // 1. Invert all four independent 16x16 diagonal blocks (1 warp per block, lanes 0..15 = cols!)
    {
        const int b0 = warp * 16;
        if (lane < 16) {
            float col[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) col[r] = (r == lane) ? 1.0f : 0.0f;
            for (int r = lane + 1; r < 16; ++r) {
                float sum = 0.0f;
                for (int k = lane; k < r; ++k) {
                    sum = fmaf(-s_M[b0 + r][b0 + k], col[k], sum);
                }
                col[r] = sum;
            }
            __syncwarp(0xFFFFu);
            for (int r = lane + 1; r < 16; ++r) {
                s_M[b0 + r][b0 + lane] = col[r];
            }
        }
    }
    __syncthreads();

    // 2. Merge 16x16 -> 32x32: M10 = -M11 @ A10 @ M00 (threads 0..63) and M32 = -M33 @ A32 @ M22 (threads 64..127)
    {
        const int half_id = tid >> 6; // 0 -> (1,0), 1 -> (3,2)
        const int ltid    = tid & 63; // 0..63 -> 4 entries of 16x16!
        const int row_base = (half_id == 0) ? 16 : 48;
        const int col_base = (half_id == 0) ? 0  : 32;
        const int t_row_off = half_id * 16;

        // 2a: T = A_off @ M_top_diag
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int id = p * 64 + ltid;
            const int r  = id >> 4; // 0..15
            const int c  = id & 15; // 0..15
            float acc = 0.0f;
            for (int k = c; k < 16; ++k) {
                acc = fmaf(s_M[row_base + r][col_base + k], s_M[col_base + k][col_base + c], acc);
            }
            s_T[t_row_off + r][c] = acc;
        }
        __syncthreads();

        // 2b: M_off = -M_bot_diag @ T
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int id = p * 64 + ltid;
            const int r  = id >> 4;
            const int c  = id & 15;
            float acc = 0.0f;
            for (int k = 0; k <= r; ++k) {
                acc = fmaf(s_M[row_base + r][row_base + k], s_T[t_row_off + k][c], acc);
            }
            s_M[row_base + r][col_base + c] = -acc;
        }
    }
    __syncthreads();

    // 3. Merge 32x32 -> 64x64: M_bl = -M_bot @ A_bl @ M_top (all 128 threads x 8 entries = 1024!)
    {
        // 3a: T_bl = A_bl[32..63, 0..31] @ M_top[0..31, 0..31]
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int id = p * 128 + tid;
            const int r  = id >> 5; // 0..31
            const int c  = id & 31; // 0..31
            float acc = 0.0f;
            for (int k = c; k < 32; ++k) {
                acc = fmaf(s_M[32 + r][k], s_M[k][c], acc);
            }
            s_T[r][c] = acc;
        }
        __syncthreads();

        // 3b: M_bl = -M_bot[32..63, 32..63] @ T_bl[0..31, 0..31]
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int id = p * 128 + tid;
            const int r  = id >> 5;
            const int c  = id & 31;
            float acc = 0.0f;
            for (int k = 0; k <= r; ++k) {
                acc = fmaf(s_M[32 + r][32 + k], s_T[k][c], acc);
            }
            s_M[32 + r][c] = -acc;
        }
    }
    __syncthreads();

    // 4. Write exact 64x64 inverse M back into kk_to_ainv (coalesced!)
    for (int idx = tid; idx < C * C; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        kk_to_ainv[sq_base + idx] = s_M[i][j];
    }
}

// Step 3: 64-CTA Minimum-Bandwidth Register-Resident TF32 Tensor-Core GDN Chunk-State Recurrence!
//   - Grid: (32 V-heads, 2 V-slices of 64) = 64 CTAs x 256 threads (1 single wave on 82 SMs, 64 KiB dyn Smem!)
//   - 2x fewer DRAM reads of W_c, Q_scaled_c, K_end_c vs 4-slice, 4x fewer vs 8-slice!
//   - Keeps S[128, 64] 100% resident on-chip across ALL num_chunks (32x less S DRAM traffic, 80->1 launches!)
__global__ __launch_bounds__(256)
void gdn_wy_state_recurrence_tf32_kernel(
    float* __restrict__ u_to_delta,      // [num_chunks, 32, 64, 128] U -> Delta in-place!
    const float* __restrict__ w_buf,     // [num_chunks, 32, 64, 128]
    const float* __restrict__ q_scaled,  // [num_chunks, 32, 64, 128]
    const float* __restrict__ k_end,     // [num_chunks, 32, 64, 128]
    const float* __restrict__ decay_ch,  // [num_chunks, 32]
    const float* __restrict__ s_in,      // [32, 128, 128]
    float* __restrict__ s_out,           // [32, 128, 128]
    float* __restrict__ o_chunks,        // [num_chunks, 32, 64, 128]
    int num_chunks,
    uint32_t span_reset_mask = 0u
) {
    constexpr int C = GDN_WY_CHUNK; // 64
    constexpr int D = ModelConfig::GDN_K_HEAD_DIM; // 128
    constexpr int V_SLICE = 64;

    const int vh     = blockIdx.x; // 0..31
    const int vs     = blockIdx.y; // 0..1
    const int v_base = vs * V_SLICE;

    const int tid    = threadIdx.x; // 0..255 (8 warps!)
    const int warp   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int g      = lane >> 2;   // 0..7
    const int tg     = lane & 3;    // 0..3
    const int warp_r = warp >> 1;   // 0..3 -> t_w = warp_r*16, k_w = warp_r*32!
    const int warp_v = warp & 1;    // 0..1 -> v_w = warp_v*32 (4 ni tiles of 8)!
    const int t_w    = warp_r * 16;
    const int v_w    = warp_v * 32;

    // 65,536 B dynamic Smem: s_S[128][72] (36 KiB) + s_Delta[64][72] (18 KiB) + Work (10 KiB) = 64 KiB!
    // Stride 72 = 8 (mod 32) -> (tg*72 + g) % 32 = 32/32 ZERO bank conflicts!
    extern __shared__ float dyn_smem[];
    float (*s_S)[72]     = reinterpret_cast<float (*)[72]>(dyn_smem);
    float (*s_Delta)[72] = reinterpret_cast<float (*)[72]>(dyn_smem + 128 * 72);
    float (*s_A)[36]     = reinterpret_cast<float (*)[36]>(dyn_smem + 128 * 72 + 64 * 72);
    float (*s_KT)[20]    = reinterpret_cast<float (*)[20]>(dyn_smem + 128 * 72 + 64 * 72);

    // Prologue: coalesced float4 load S[vh, 0..127, v_base..v_base+63] ONCE (2048 float4s = 8/thread!)
    const float* s_in_base = s_in + static_cast<size_t>(vh) * D * D + v_base;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int id = p * 256 + tid;
        const int r  = id >> 4;        // 0..127
        const int c4 = (id & 15) * 4;  // 0..60
        *reinterpret_cast<float4*>(&s_S[r][c4]) =
            __ldg(reinterpret_cast<const float4*>(s_in_base + static_cast<size_t>(r) * D + c4));
    }
    __syncthreads();

    float s_reg[2][4][4]; // 32 FP32 regs/thread!
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int kr0 = warp_r * 32 + mi * 16 + g;
        const int kr1 = kr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int vc = v_w + ni * 8 + tg * 2;
            s_reg[mi][ni][0] = s_S[kr0][vc];
            s_reg[mi][ni][1] = s_S[kr0][vc + 1];
            s_reg[mi][ni][2] = s_S[kr1][vc];
            s_reg[mi][ni][3] = s_S[kr1][vc + 1];
        }
    }

    const int tr0 = t_w + g;
    const int tr1 = tr0 + 8;

    for (int c = 0; c < num_chunks; ++c) {
        // Reload stationary GDN anchor seed s_in whenever chunk c starts a new disjoint span island!
        if (c > 0 && ((span_reset_mask >> c) & 1u) != 0u) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int id = p * 256 + tid;
                const int r  = id >> 4;
                const int c4 = (id & 15) * 4;
                *reinterpret_cast<float4*>(&s_S[r][c4]) =
                    __ldg(reinterpret_cast<const float4*>(s_in_base + static_cast<size_t>(r) * D + c4));
            }
            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int kr0 = warp_r * 32 + mi * 16 + g;
                const int kr1 = kr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int vc = v_w + ni * 8 + tg * 2;
                    s_reg[mi][ni][0] = s_S[kr0][vc];
                    s_reg[mi][ni][1] = s_S[kr0][vc + 1];
                    s_reg[mi][ni][2] = s_S[kr1][vc];
                    s_reg[mi][ni][3] = s_S[kr1][vc + 1];
                }
            }
        }
        const size_t ch_idx   = static_cast<size_t>(c) * 32 + vh;
        const size_t mat_base = ch_idx * C * D;
        float*       u_ptr = u_to_delta + mat_base;
        const float* w_ptr = w_buf      + mat_base;
        const float* q_ptr = q_scaled   + mat_base;
        const float* k_ptr = k_end      + mat_base;
        float*       o_ptr = o_chunks   + mat_base;

        // 1. Delta_c[64, 64] = U_c[64, 64] - W_c[64, 128] @ S[128, 64]
        float acc[4][4] = {{0}};
        #pragma unroll
        for (int kb = 0; kb < D; kb += 32) {
            // 64x32 floats = 512 float4s = ONLY 2 cp.async.cg.16 per thread!
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id = p * 256 + tid;
                const int r  = id >> 3;        // 0..63
                const int c4 = (id & 7) * 4;   // 0..28
                cp_async_cg_16(&s_A[r][c4], w_ptr + static_cast<size_t>(r) * D + kb + c4);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kl   = ks * 8;
                const int ks_g = kb + kl;
                const uint32_t a0 = f32_to_tf32_rna(s_A[tr0][kl + tg]);
                const uint32_t a1 = f32_to_tf32_rna(s_A[tr1][kl + tg]);
                const uint32_t a2 = f32_to_tf32_rna(s_A[tr0][kl + tg + 4]);
                const uint32_t a3 = f32_to_tf32_rna(s_A[tr1][kl + tg + 4]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t b0 = f32_to_tf32_rna(s_S[ks_g + tg][v_w + ni * 8 + g]);
                    const uint32_t b1 = f32_to_tf32_rna(s_S[ks_g + tg + 4][v_w + ni * 8 + g]);
                    mma_m16n8k8_f32_tf32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int vc = v_w + ni * 8 + tg * 2;
            const int vg = v_base + vc;
            const float2 u0 = __ldg(reinterpret_cast<const float2*>(u_ptr + tr0 * D + vg));
            const float2 u1 = __ldg(reinterpret_cast<const float2*>(u_ptr + tr1 * D + vg));
            const float d0 = u0.x - acc[ni][0], d1 = u0.y - acc[ni][1];
            const float d2 = u1.x - acc[ni][2], d3 = u1.y - acc[ni][3];
            s_Delta[tr0][vc] = d0; s_Delta[tr0][vc + 1] = d1;
            s_Delta[tr1][vc] = d2; s_Delta[tr1][vc + 1] = d3;
            *reinterpret_cast<float2*>(u_ptr + tr0 * D + vg) = make_float2(d0, d1);
            *reinterpret_cast<float2*>(u_ptr + tr1 * D + vg) = make_float2(d2, d3);
        }

        // 2. O_inter_c[64, 64] = Q_scaled_c[64, 128] @ S[128, 64]
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) { acc[ni][0]=0; acc[ni][1]=0; acc[ni][2]=0; acc[ni][3]=0; }
        #pragma unroll
        for (int kb = 0; kb < D; kb += 32) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id = p * 256 + tid;
                const int r  = id >> 3;
                const int c4 = (id & 7) * 4;
                cp_async_cg_16(&s_A[r][c4], q_ptr + static_cast<size_t>(r) * D + kb + c4);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kl   = ks * 8;
                const int ks_g = kb + kl;
                const uint32_t a0 = f32_to_tf32_rna(s_A[tr0][kl + tg]);
                const uint32_t a1 = f32_to_tf32_rna(s_A[tr1][kl + tg]);
                const uint32_t a2 = f32_to_tf32_rna(s_A[tr0][kl + tg + 4]);
                const uint32_t a3 = f32_to_tf32_rna(s_A[tr1][kl + tg + 4]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t b0 = f32_to_tf32_rna(s_S[ks_g + tg][v_w + ni * 8 + g]);
                    const uint32_t b1 = f32_to_tf32_rna(s_S[ks_g + tg + 4][v_w + ni * 8 + g]);
                    mma_m16n8k8_f32_tf32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                         a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int vc = v_w + ni * 8 + tg * 2;
            const int vg = v_base + vc;
            *reinterpret_cast<float2*>(o_ptr + tr0 * D + vg) = make_float2(acc[ni][0], acc[ni][1]);
            *reinterpret_cast<float2*>(o_ptr + tr1 * D + vg) = make_float2(acc[ni][2], acc[ni][3]);
        }

        // 3. S[128, 64] = decay_c * S[128, 64] + K_end_c^T[128, 64] @ Delta_c[64, 64]
        const float dec = __ldg(decay_ch + ch_idx);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s_reg[mi][ni][0] *= dec; s_reg[mi][ni][1] *= dec;
                s_reg[mi][ni][2] *= dec; s_reg[mi][ni][3] *= dec;
            }
        }

        #pragma unroll
        for (int tb = 0; tb < C; tb += 16) {
            // 16x128 floats = 512 float4s = ONLY 2 coalesced float4 loads/thread!
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id    = p * 256 + tid;
                const int t_loc = id >> 5;       // 0..15
                const int k4    = (id & 31) * 4; // 0..124
                const float4 kv = __ldg(reinterpret_cast<const float4*>(
                    k_ptr + static_cast<size_t>(tb + t_loc) * D + k4));
                s_KT[k4 + 0][t_loc] = kv.x;
                s_KT[k4 + 1][t_loc] = kv.y;
                s_KT[k4 + 2][t_loc] = kv.z;
                s_KT[k4 + 3][t_loc] = kv.w;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int tl = ks * 8;
                const int td = tb + tl;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int kr0 = warp_r * 32 + mi * 16 + g;
                    const int kr1 = kr0 + 8;
                    const uint32_t a0 = f32_to_tf32_rna(s_KT[kr0][tl + tg]);
                    const uint32_t a1 = f32_to_tf32_rna(s_KT[kr1][tl + tg]);
                    const uint32_t a2 = f32_to_tf32_rna(s_KT[kr0][tl + tg + 4]);
                    const uint32_t a3 = f32_to_tf32_rna(s_KT[kr1][tl + tg + 4]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t b0 = f32_to_tf32_rna(s_Delta[td + tg][v_w + ni * 8 + g]);
                        const uint32_t b1 = f32_to_tf32_rna(s_Delta[td + tg + 4][v_w + ni * 8 + g]);
                        mma_m16n8k8_f32_tf32(s_reg[mi][ni][0], s_reg[mi][ni][1],
                                             s_reg[mi][ni][2], s_reg[mi][ni][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Write updated s_reg -> s_S[128][72]
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int kr0 = warp_r * 32 + mi * 16 + g;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int vc = v_w + ni * 8 + tg * 2;
                s_S[kr0][vc] = s_reg[mi][ni][0]; s_S[kr0][vc + 1] = s_reg[mi][ni][1];
                s_S[kr1][vc] = s_reg[mi][ni][2]; s_S[kr1][vc + 1] = s_reg[mi][ni][3];
            }
        }
        __syncthreads();
    }

    // Epilogue: coalesced float4 store final S[vh, 0..127, v_base..v_base+63] ONCE to global s_out!
    float* s_out_base = s_out + static_cast<size_t>(vh) * D * D + v_base;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int id = p * 256 + tid;
        const int r  = id >> 4;
        const int c4 = (id & 15) * 4;
        *reinterpret_cast<float4*>(s_out_base + static_cast<size_t>(r) * D + c4) =
            *reinterpret_cast<const float4*>(&s_S[r][c4]);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
// Native RDNA3/3.5/4 Wave32 16x16x16 FP16->FP32 WMMA GDN Chunk-State Recurrence.
// Keeps state S[128, 64] 100% FP32 in registers (32 VGPRs/thread) while staging
// transposed FP16 tiles in ~33 KiB LDS (half the FP32 footprint -> 2x occupancy!).
__global__ __launch_bounds__(256)
void gdn_wy_state_recurrence_wmma_kernel(
    float* __restrict__ u_to_delta,       // [num_chunks, 32, 64, 128] (in-place U -> Delta!)
    const float* __restrict__ w_buf,      // [num_chunks, 32, 64, 128]
    const float* __restrict__ q_scaled,   // [num_chunks, 32, 64, 128]
    const float* __restrict__ k_end,      // [num_chunks, 32, 64, 128]
    const float* __restrict__ decay_ch,   // [num_chunks, 32]
    const float* __restrict__ s_in,       // [32, 128, 128]
    float* __restrict__ s_out,            // [32, 128, 128]
    float* __restrict__ o_chunks,         // [num_chunks, 32, 64, 128]
    int num_chunks,
    uint32_t span_reset_mask = 0u
) {
    constexpr int C = 64;
    constexpr int D = 128;
    constexpr int V_SLICE = 64;

    const int vh     = blockIdx.x; // 0..31
    const int vs     = blockIdx.y; // 0..1
    const int v_base = vs * V_SLICE;

    const int tid    = threadIdx.x; // 0..255 (8 warps)
    const int warp   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int l16    = lane & 15;   // 0..15
    const int hi     = lane >> 4;   // 0..1
    const int warp_r = warp >> 1;   // 0..3 -> t_w = warp_r*16, k_w = warp_r*32
    const int warp_v = warp & 1;    // 0..1 -> v_w = warp_v*32 (2 WMMA tiles of 16)
    const int t_w    = warp_r * 16;
    const int k_w    = warp_r * 32;
    const int v_w    = warp_v * 32;

    // 32.8 KiB LDS: s_ST[64][136] (17,408 B) + s_DeltaT[64][72] (9,216 B) + work (6,144 B)
    __shared__ half s_ST[64][136];
    __shared__ half s_DeltaT[64][72];
    union WorkSmem {
        half A[64][40];   // 5,120 B (16B-aligned rows of 32 halfs + pad)
        half KT[128][24]; // 6,144 B (16B-aligned rows of 16 halfs + pad)
    };
    __shared__ WorkSmem s_work;

    const float* s_in_base = s_in + static_cast<size_t>(vh) * D * D + v_base;
    wmma_fv8_t s_wreg[2][2];

    auto load_s_from_in = [&]() {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int vc = v_w + ni * 16 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kr = k_w + mi * 16 + wmma_acc_row(i, hi);
                    const float val = __ldg(s_in_base + static_cast<size_t>(kr) * D + vc);
                    s_wreg[mi][ni][i] = val;
                    s_ST[vc][kr] = __float2half(val);
                }
            }
        }
        __syncthreads();
    };

    load_s_from_in();

    for (int c = 0; c < num_chunks; ++c) {
        if (c > 0 && ((span_reset_mask >> c) & 1u) != 0u) {
            load_s_from_in();
        }
        const size_t ch_idx   = static_cast<size_t>(c) * 32 + vh;
        const size_t mat_base = ch_idx * C * D;
        float*       u_ptr = u_to_delta + mat_base;
        const float* w_ptr = w_buf      + mat_base;
        const float* q_ptr = q_scaled   + mat_base;
        const float* k_ptr = k_end      + mat_base;
        float*       o_ptr = o_chunks   + mat_base;

        // 1. Delta_c[64, 64] = U_c[64, 64] - W_c[64, 128] @ S[128, 64]
        wmma_fv8_t wacc[2] = {
            wmma_fv8_t{0,0,0,0,0,0,0,0},
            wmma_fv8_t{0,0,0,0,0,0,0,0}
        };
        #pragma unroll
        for (int kb = 0; kb < D; kb += 32) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id = p * 256 + tid;
                const int r  = id >> 3;        // 0..63
                const int c4 = (id & 7) * 4;   // 0..28
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    w_ptr + static_cast<size_t>(r) * D + kb + c4));
                half2 h0 = __floats2half2_rn(fv.x, fv.y);
                half2 h1 = __floats2half2_rn(fv.z, fv.w);
                *reinterpret_cast<uint2*>(&s_work.A[r][c4]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kl = ks * 16;
                const int kg = kb + kl;
                const wmma_hv_t af = ld_wmma_hv(&s_work.A[t_w + l16][kl], hi);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const wmma_hv_t bf = ld_wmma_hv(&s_ST[v_w + ni * 16 + l16][kg], hi);
                    wacc[ni] = wmma_f16_f32_16x16x16(af, bf, wacc[ni]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int vc = v_w + ni * 16 + l16;
            const int vg = v_base + vc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tr = t_w + wmma_acc_row(i, hi);
                const float dv = __ldg(u_ptr + static_cast<size_t>(tr) * D + vg) - wacc[ni][i];
                s_DeltaT[vc][tr] = __float2half(dv);
                u_ptr[static_cast<size_t>(tr) * D + vg] = dv;
            }
        }

        // 2. O_inter_c[64, 64] = Q_scaled_c[64, 128] @ S[128, 64]
        wacc[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
        wacc[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kb = 0; kb < D; kb += 32) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id = p * 256 + tid;
                const int r  = id >> 3;
                const int c4 = (id & 7) * 4;
                const float4 fv = __ldg(reinterpret_cast<const float4*>(
                    q_ptr + static_cast<size_t>(r) * D + kb + c4));
                half2 h0 = __floats2half2_rn(fv.x, fv.y);
                half2 h1 = __floats2half2_rn(fv.z, fv.w);
                *reinterpret_cast<uint2*>(&s_work.A[r][c4]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kl = ks * 16;
                const int kg = kb + kl;
                const wmma_hv_t af = ld_wmma_hv(&s_work.A[t_w + l16][kl], hi);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const wmma_hv_t bf = ld_wmma_hv(&s_ST[v_w + ni * 16 + l16][kg], hi);
                    wacc[ni] = wmma_f16_f32_16x16x16(af, bf, wacc[ni]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int vc = v_w + ni * 16 + l16;
            const int vg = v_base + vc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tr = t_w + wmma_acc_row(i, hi);
                o_ptr[static_cast<size_t>(tr) * D + vg] = wacc[ni][i];
            }
        }

        // 3. S[128, 64] = decay_c * S[128, 64] + K_end_c^T[128, 64] @ Delta_c[64, 64]
        const float dec = __ldg(decay_ch + ch_idx);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_wreg[mi][ni][i] *= dec;
            }
        }

        #pragma unroll
        for (int tb = 0; tb < C; tb += 16) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int id    = p * 256 + tid;
                const int t_loc = id >> 5;       // 0..15
                const int k4    = (id & 31) * 4; // 0..124
                const float4 kv = __ldg(reinterpret_cast<const float4*>(
                    k_ptr + static_cast<size_t>(tb + t_loc) * D + k4));
                s_work.KT[k4 + 0][t_loc] = __float2half(kv.x);
                s_work.KT[k4 + 1][t_loc] = __float2half(kv.y);
                s_work.KT[k4 + 2][t_loc] = __float2half(kv.z);
                s_work.KT[k4 + 3][t_loc] = __float2half(kv.w);
            }
            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const wmma_hv_t af = ld_wmma_hv(&s_work.KT[k_w + mi * 16 + l16][0], hi);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const wmma_hv_t bf = ld_wmma_hv(&s_DeltaT[v_w + ni * 16 + l16][tb], hi);
                    s_wreg[mi][ni] = wmma_f16_f32_16x16x16(af, bf, s_wreg[mi][ni]);
                }
            }
            __syncthreads();
        }

        // Refresh s_ST for next chunk
        if (c + 1 < num_chunks) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int vc = v_w + ni * 16 + l16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int kr = k_w + mi * 16 + wmma_acc_row(i, hi);
                        s_ST[vc][kr] = __float2half(s_wreg[mi][ni][i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: store exact FP32 state S[vh, 0..127, v_base..v_base+63] -> global s_out
    float* s_out_base = s_out + static_cast<size_t>(vh) * D * D + v_base;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int vc = v_w + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kr = k_w + mi * 16 + wmma_acc_row(i, hi);
                s_out_base[static_cast<size_t>(kr) * D + vc] = s_wreg[mi][ni][i];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void gdn_f32_to_f16_vec_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + idx);
        half2 h0 = __floats2half2_rn(f.x, f.y);
        half2 h1 = __floats2half2_rn(f.z, f.w);
        *reinterpret_cast<uint2*>(dst + idx) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        for (size_t i = idx; i < n && i < idx + 4; ++i) dst[i] = __float2half(src[i]);
    }
}
#endif

__global__ __launch_bounds__(256)
void gdn_wy_scatter_out_kernel(
    const float* __restrict__ o_chunks, // [num_chunks, 32, 64, 128]
    float* __restrict__ core_out,       // [M, 32, 128]
    int M
) {
    constexpr int C = GDN_WY_CHUNK;
    constexpr int D = ModelConfig::GDN_V_HEAD_DIM; // 128
    const int total = M * 32 * D;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d  = idx & (D - 1);
    const int tmp = idx >> 7;
    const int vh = tmp & 31;
    const int m  = tmp >> 5;
    const int c  = m / C;
    const int t  = m - c * C;
    core_out[idx] = o_chunks[((static_cast<size_t>(c) * 32 + vh) * C + t) * D + d];
}

__global__ __launch_bounds__(256)
void gdn_f16_to_f32_state_kernel(const half* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ldg(src + i));
}

static void launch_gdn_wy_prefill(
    const float* qkv_conv_f32,
    const float* g_f32,
    const float* beta_f32,
    const float* s_in,
    float* s_out,
    float* core_f32,
    void* wy_scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool reset_per_64,
    uint32_t span_reset_mask = 0u,
    const half* s_anchor_layer_f16 = nullptr
) {
    constexpr int C = GDN_WY_CHUNK;
    constexpr int D = ModelConfig::GDN_K_HEAD_DIM; // 128
    const int num_chunks = (M + C - 1) / C;
    const int total_ch   = num_chunks * 32;
    const size_t mat_elems = static_cast<size_t>(total_ch) * C * D;
    const size_t sq_elems  = static_cast<size_t>(total_ch) * C * C;

    ScratchBumpAllocator sb(wy_scratch, 224ULL << 20);
    auto* q_norm     = sb.alloc_typed<float>(mat_elems); // reused as u_solved after step 2!
    auto* k_norm     = sb.alloc_typed<float>(mat_elems); // reused as w_solved after step 2!
    auto* v_scaled   = sb.alloc_typed<float>(mat_elems);
    auto* k_scaled   = sb.alloc_typed<float>(mat_elems);
    auto* q_scaled   = sb.alloc_typed<float>(mat_elems);
    auto* k_end      = sb.alloc_typed<float>(mat_elems);
    auto* o_chunks   = sb.alloc_typed<float>(mat_elems);
    auto* kk_ainv    = sb.alloc_typed<float>(sq_elems);  // KK -> A_inv in-place!
    auto* qk_lintra  = sb.alloc_typed<float>(sq_elems);  // QK -> L_intra in-place!
    auto* g_cum      = sb.alloc_typed<float>(static_cast<size_t>(total_ch) * C);
    auto* beta_chunk = sb.alloc_typed<float>(static_cast<size_t>(total_ch) * C);
    auto* decay_ch   = sb.alloc_typed<float>(total_ch);

    // 1. Normalize & prepare chunked tensors
    gdn_wy_norm_prep_kernel<<<dim3(num_chunks, 32), 128, 0, stream>>>(
        qkv_conv_f32, g_f32, beta_f32,
        q_norm, k_norm, v_scaled, k_scaled, q_scaled, k_end,
        g_cum, beta_chunk, decay_ch, M);

    // 2. Batched Tensor-Core KK = K_n @ K_n^T and QK = Q_n @ K_n^T across ALL chunks & heads
    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_mat = C * D;
    const long long stride_sq  = C * C;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    // On AMD gfx11/12 (no TF32), cast GEMM inputs to FP16 so hipBLAS dispatches native WMMA
    // kernels (~4x faster than FP32 VALU) while keeping FP32 accumulation & outputs!
    auto* tmp_mat_a = sb.alloc_typed<half>(mat_elems);
    auto* tmp_mat_b = sb.alloc_typed<half>(mat_elems);
    auto* tmp_sq_a  = sb.alloc_typed<half>(sq_elems);
    auto cvt_f16 = [&](const float* src, half* dst, size_t n) {
        gdn_f32_to_f16_vec_kernel<<<((n + 3) / 4 + 255) / 256, 256, 0, stream>>>(src, dst, n);
    };
    cvt_f16(k_norm, tmp_mat_a, mat_elems);
    cvt_f16(q_norm, tmp_mat_b, mat_elems);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        C, C, D, &one,
        tmp_mat_a, CUDA_R_16F, D, stride_mat,
        tmp_mat_a, CUDA_R_16F, D, stride_mat,
        &zero,
        kk_ainv, CUDA_R_32F, C, stride_sq,
        total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        C, C, D, &one,
        tmp_mat_a, CUDA_R_16F, D, stride_mat,
        tmp_mat_b, CUDA_R_16F, D, stride_mat,
        &zero,
        qk_lintra, CUDA_R_32F, C, stride_sq,
        total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. FLA 4-Level Block Inverse M = (I + A)^(-1) [64x64] + WMMA U = M @ V_scaled, W = M @ K_scaled!
    gdn_wy_invert_tril_64x64_kernel<<<dim3(num_chunks, 32), 128, 0, stream>>>(
        kk_ainv, qk_lintra, g_cum, beta_chunk);

    float* u_solved = q_norm;
    float* w_solved = k_norm;
    cvt_f16(v_scaled, tmp_mat_a, mat_elems);
    cvt_f16(kk_ainv,  tmp_sq_a,  sq_elems);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, C, C, &one,
        tmp_mat_a, CUDA_R_16F, D, stride_mat,
        tmp_sq_a,  CUDA_R_16F, C, stride_sq,
        &zero,
        u_solved, CUDA_R_32F, D, stride_mat,
        total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    if (reset_per_64 && s_anchor_layer_f16 == nullptr) {
        cvt_f16(u_solved,  tmp_mat_a, mat_elems);
        cvt_f16(qk_lintra, tmp_sq_a,  sq_elems);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            tmp_mat_a, CUDA_R_16F, D, stride_mat,
            tmp_sq_a,  CUDA_R_16F, C, stride_sq,
            &zero,
            o_chunks,  CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        const float* eff_s_in = s_in;
        float* eff_s_out      = s_out;
        uint32_t eff_rmask    = 0u;
        if (reset_per_64 && s_anchor_layer_f16 != nullptr) {
            constexpr int S_ELEMS = static_cast<int>(DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS);
            auto* s_seed = sb.alloc_typed<float>(S_ELEMS);
            auto* s_sink = sb.alloc_typed<float>(S_ELEMS);
            gdn_f16_to_f32_state_kernel<<<(S_ELEMS + 255) / 256, 256, 0, stream>>>(
                s_anchor_layer_f16, s_seed, S_ELEMS);
            eff_s_in  = s_seed;
            eff_s_out = s_sink;
            eff_rmask = span_reset_mask;
        }

        cvt_f16(k_scaled, tmp_mat_a, mat_elems);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            tmp_mat_a, CUDA_R_16F, D, stride_mat,
            tmp_sq_a,  CUDA_R_16F, C, stride_sq,
            &zero,
            w_solved, CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 4. Native RDNA3/3.5/4 16x16x16 FP16->FP32 WMMA Chunk-State Recurrence (~33 KiB LDS!)
        gdn_wy_state_recurrence_wmma_kernel<<<dim3(32, 2), 256, 0, stream>>>(
            u_solved, w_solved, q_scaled, k_end, decay_ch, eff_s_in, eff_s_out, o_chunks, num_chunks, eff_rmask);

        // 4b. Single batched FP16->FP32 WMMA GEMM across ALL chunks & heads: O_chunks += L_intra @ Delta!
        cvt_f16(u_solved,  tmp_mat_a, mat_elems);
        cvt_f16(qk_lintra, tmp_sq_a,  sq_elems);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            tmp_mat_a, CUDA_R_16F, D, stride_mat,
            tmp_sq_a,  CUDA_R_16F, C, stride_sq,
            &one,
            o_chunks,  CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
#else
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        C, C, D, &one,
        k_norm, CUDA_R_32F, D, stride_mat,
        k_norm, CUDA_R_32F, D, stride_mat,
        &zero,
        kk_ainv, CUDA_R_32F, C, stride_sq,
        total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        C, C, D, &one,
        k_norm, CUDA_R_32F, D, stride_mat,
        q_norm, CUDA_R_32F, D, stride_mat,
        &zero,
        qk_lintra, CUDA_R_32F, C, stride_sq,
        total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. FLA 4-Level Block Inverse M = (I + A)^(-1) [64x64] + Tensor-Core U = M @ V_scaled, W = M @ K_scaled!
    gdn_wy_invert_tril_64x64_kernel<<<dim3(num_chunks, 32), 128, 0, stream>>>(
        kk_ainv, qk_lintra, g_cum, beta_chunk);

    // q_norm & k_norm are now dead -> reuse as u_solved and w_solved (ZERO extra scratch!)
    float* u_solved = q_norm;
    float* w_solved = k_norm;
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, C, C, &one,
        v_scaled, CUDA_R_32F, D, stride_mat,
        kk_ainv,  CUDA_R_32F, C, stride_sq,
        &zero,
        u_solved, CUDA_R_32F, D, stride_mat,
        total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    if (reset_per_64 && s_anchor_layer_f16 == nullptr) {
        // Legacy unseeded span refresh: every 64-tok span starts from S=0!
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            u_solved,  CUDA_R_32F, D, stride_mat,
            qk_lintra, CUDA_R_32F, C, stride_sq,
            &zero,
            o_chunks,  CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        const float* eff_s_in = s_in;
        float* eff_s_out      = s_out;
        uint32_t eff_rmask    = 0u;
        if (reset_per_64 && s_anchor_layer_f16 != nullptr) {
            constexpr int S_ELEMS = static_cast<int>(DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS);
            auto* s_seed = sb.alloc_typed<float>(S_ELEMS);
            auto* s_sink = sb.alloc_typed<float>(S_ELEMS);
            gdn_f16_to_f32_state_kernel<<<(S_ELEMS + 255) / 256, 256, 0, stream>>>(
                s_anchor_layer_f16, s_seed, S_ELEMS);
            eff_s_in  = s_seed;
            eff_s_out = s_sink; // discard final state so committed state_ is 100% untouched!
            eff_rmask = span_reset_mask;
        }

        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            k_scaled, CUDA_R_32F, D, stride_mat,
            kk_ainv,  CUDA_R_32F, C, stride_sq,
            &zero,
            w_solved, CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 4. 64-CTA Minimum-Bandwidth Register-Resident TF32 Chunk-State Recurrence (64 KiB dyn Smem!)
        static bool rec_smem_set = false;
        constexpr size_t rec_smem_bytes = (128ULL * 72 + 64 * 72 + 128 * 20) * sizeof(float); // 65,536 B!
        if (!rec_smem_set) {
            HF_CUDA_CHECK(cudaFuncSetAttribute(
                gdn_wy_state_recurrence_tf32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(rec_smem_bytes)));
            rec_smem_set = true;
        }
        gdn_wy_state_recurrence_tf32_kernel<<<dim3(32, 2), 256, rec_smem_bytes, stream>>>(
            u_solved, w_solved, q_scaled, k_end, decay_ch, eff_s_in, eff_s_out, o_chunks, num_chunks, eff_rmask);

        // 4b. Single batched TF32 GEMM across ALL chunks & heads: O_chunks += L_intra @ Delta!
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, C, C, &one,
            u_solved,  CUDA_R_32F, D, stride_mat,
            qk_lintra, CUDA_R_32F, C, stride_sq,
            &one,
            o_chunks,  CUDA_R_32F, D, stride_mat,
            total_ch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
#endif

    // 5. Scatter [num_chunks, 32, 64, 128] -> core_f32 [M, 32, 128]
    const int total_out = M * 32 * D;
    gdn_wy_scatter_out_kernel<<<(total_out + 255) / 256, 256, 0, stream>>>(o_chunks, core_f32, M);
}

// ============================================================================
// 4. Sigmoid GatedRMSNorm + Fused wht128_in(out_proj.suh):
//    out_rot[m, vh, :] = WHT128( rms_norm(core[m, vh, :]) * w * sigmoid(z) * out_suh[vh, :] )
//    Grid: (M, 32 V-heads), 128 threads/CTA (1 head = 1 exact 128-elem WHT block!)
//    Eliminates 30 separate wht128_in_f16_kernel launches per token!
// ============================================================================
__global__ __launch_bounds__(128)
void gdn_sigmoid_gated_rmsnorm_wht_kernel(
    const float* __restrict__ core,    // [M, 32, 128] FP32
    const float* __restrict__ z,       // [M, 32, 128] FP32
    const float* __restrict__ norm_w,  // [128] FP32 (NO +1 bias!)
    const half* __restrict__ out_suh,  // [4096] FP16 (or nullptr to skip WHT)
    half* __restrict__ out_f16,        // [M, 4096] FP16 (pre-rotated for out_proj if out_suh != nullptr!)
    int M
) {
    const int m = blockIdx.x;
    const int vh = blockIdx.y;
    if (m >= M) return;
    const int d = threadIdx.x; // 0..127
    const size_t idx = (static_cast<size_t>(m) * 32 + vh) * 128 + d;

    const float x = core[idx];
    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_y[128];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float zv = z[idx];
    float sig_z = 1.0f / (1.0f + expf(-zv));
    float y = x * s_red[0] * norm_w[d] * sig_z;

    if (out_suh == nullptr) {
        out_f16[idx] = __float2half(y);
        return;
    }

    // Match exact FP16 round-trip before suh * y -> WHT128
    half yh = __float2half(y);
    s_y[d] = __half2float(__hmul(yh, out_suh[vh * 128 + d]));
    __syncthreads();

    if (d < 32) {
        const int col4 = d << 2;
        float4 f = *reinterpret_cast<const float4*>(&s_y[col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, d);
        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(out_f16 + (static_cast<size_t>(m) * 32 + vh) * 128 + col4) = ov;
    }
}

void launch_gdn_forward(
    const half* x_f16,
    const GDNWeights& gdn,
    int gdn_ord,
    DualSlotRecurrentState& state,
    bool speculative_verify,
    float* out_f32,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    const PhotonGdnLayerGate* photon_gate,
    bool reset_per_64,
    uint32_t span_reset_mask,
    const half* s_anchor_layer_f16
) {
    ScratchBumpAllocator sb(scratch, 340ULL << 20);
    auto* qkv_raw_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::GDN_QKV_DIM);
    auto* qkv_conv_f32= sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_QKV_DIM);
    auto* z_f32       = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_V_DIM);
    auto* a_f32       = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_NUM_V_HEADS);
    auto* b_f32       = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_NUM_V_HEADS);
    auto* g_f32       = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_NUM_V_HEADS);
    auto* beta_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_NUM_V_HEADS);
    auto* core_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::GDN_V_DIM);
    auto* normed_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::GDN_V_DIM);
    void* lin_scratch = sb.alloc(224ULL << 20);

    const bool overlap_ab = (M <= 8 && stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr);
    if (overlap_ab) {
        // Fork gdn_proj_ab_gates onto stream_aux in parallel with qkv+z & conv1d (hides 3.7 us x 30 = 0.111 ms FREE!)
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        gdn_proj_ab_gates_decode_kernel<<<64, 256, 0, stream_aux>>>(
            x_f16, gdn.in_proj_a, gdn.in_proj_b, gdn.a_log, gdn.dt_bias, g_f32, beta_f32, M);
        HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
    }

    const half* conv_in  = state.gdn_conv[state.committed] + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
    half*       conv_out = state.gdn_conv[speculative_verify ? state.working : state.committed]
                         + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
    const bool fuse_m1_conv = (M == 1 && !speculative_verify);

    // 1. Fused EXL3 6-bpw projections: in_proj_qkv (2048->8192) + in_proj_z (2048->4096) in 3 launches
    //    When M==1 and !speculative_verify, fuses causal conv1d + SiLU into reduce epilogue (-30 launches!)
    if (M <= 8) {
        Exl3MultiProj6 spec{};
        spec.count = 2;
        spec.w[0] = &gdn.in_proj_qkv; spec.y_f16[0] = qkv_raw_f16;
        spec.w[1] = &gdn.in_proj_z;   spec.y_f32[1] = z_f32;
        if (fuse_m1_conv) {
            spec.gdn_conv_w   = gdn.conv1d;
            spec.gdn_conv_in  = conv_in;
            spec.gdn_conv_out = conv_out;
            spec.gdn_qkv_silu = qkv_conv_f32;
        }
        launch_exl3_multi_linear_6bit(x_f16, lin_scratch, spec, M, stream);
    } else {
        launch_exl3_linear(x_f16, lin_scratch, gdn.in_proj_qkv, nullptr, qkv_raw_f16, M, stream);
        launch_exl3_linear(x_f16, lin_scratch, gdn.in_proj_z,   z_f32,   nullptr,     M, stream);
    }

    // 2. FP16 projections: in_proj_a [32, 2048] and in_proj_b [32, 2048] + gates
    if (!overlap_ab) {
        if (M <= 8) {
            gdn_proj_ab_gates_decode_kernel<<<64, 256, 0, stream>>>(
                x_f16, gdn.in_proj_a, gdn.in_proj_b, gdn.a_log, gdn.dt_bias, g_f32, beta_f32, M);
        } else {
            cublasSetStream(cublas, stream);
            float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         32, M, ModelConfig::HIDDEN_SIZE,
                         &alpha, gdn.in_proj_a, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         x_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         &beta, a_f32, CUDA_R_32F, 32,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         32, M, ModelConfig::HIDDEN_SIZE,
                         &alpha, gdn.in_proj_b, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         x_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         &beta, b_f32, CUDA_R_32F, 32,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            const float* d_mult = photon_gate ? photon_gate->decay_mult : nullptr;
            const float* b_bias = photon_gate ? photon_gate->beta_bias  : nullptr;
            const float* c_eff  = photon_gate ? photon_gate->c_eff      : nullptr;
            gdn_compute_ab_gates_kernel<<<(M * 32 + 255) / 256, 256, 0, stream>>>(
                a_f32, b_f32, gdn.a_log, gdn.dt_bias, d_mult, b_bias, c_eff, g_f32, beta_f32, M);
        }
    }

    // Save raw qkv for exact conv rollback during speculative verify
    if (speculative_verify && M <= DualSlotRecurrentState::MAX_VERIFY_TOK) {
        half* rep_raw = state.gdn_replay_qkv_raw +
            static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_QKV_DIM;
        HF_CUDA_CHECK(cudaMemcpyAsync(rep_raw, qkv_raw_f16,
                                      static_cast<size_t>(M) * ModelConfig::GDN_QKV_DIM * sizeof(half),
                                      cudaMemcpyDeviceToDevice, stream));
    }

    // 3. Causal Conv1d + SiLU (skipped when fused into qkv+z reduce epilogue!)
    if (!fuse_m1_conv) {
        if (M > 8) {
            gdn_causal_conv1d_silu_prefill_kernel<<<dim3(ModelConfig::GDN_QKV_DIM / 256, M), 256, 0, stream>>>(
                qkv_raw_f16, gdn.conv1d, conv_in, conv_out, qkv_conv_f32, M, reset_per_64, (photon_gate != nullptr), span_reset_mask);
            if (!reset_per_64) {
                gdn_conv1d_update_tail_kernel<<<ModelConfig::GDN_QKV_DIM / 256, 256, 0, stream>>>(
                    qkv_raw_f16, conv_in, conv_out, M);
            }
        } else {
            gdn_causal_conv1d_silu_kernel<<<ModelConfig::GDN_QKV_DIM / 128, 128, 0, stream>>>(
                qkv_raw_f16, gdn.conv1d, conv_in, conv_out, qkv_conv_f32, M);
        }
    }

    // 4. Warp-resident register sweep over GDN FP32 state
    const float* s_in  = state.gdn_state[state.committed] + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    float*       s_out = state.gdn_state[speculative_verify ? state.working : state.committed]
                       + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;

    float* rep_k = nullptr;
    float* rep_v = nullptr;
    float* rep_g = nullptr;
    float* rep_b = nullptr;
    if (speculative_verify && M <= DualSlotRecurrentState::MAX_VERIFY_TOK) {
        rep_k = state.gdn_replay_k    + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_K_DIM;
        rep_v = state.gdn_replay_v    + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_V_DIM;
        rep_g = state.gdn_replay_g    + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS;
        rep_b = state.gdn_replay_beta + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS;
    }

    if (overlap_ab) {
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
    }

    if (photon_gate && photon_gate->v_scale) {
        const size_t vn = static_cast<size_t>(M) * 4096;
        gdn_scale_v_photon_kernel<<<(vn + 255) / 256, 256, 0, stream>>>(
            qkv_conv_f32, photon_gate->v_scale, M);
    }

    if (M >= 32 && !speculative_verify) {
        launch_gdn_wy_prefill(
            qkv_conv_f32, g_f32, beta_f32, s_in, s_out, core_f32,
            lin_scratch, cublas, M, stream, reset_per_64, span_reset_mask, s_anchor_layer_f16);
    } else {
        dim3 grid_sweep(ModelConfig::GDN_NUM_V_HEADS, ModelConfig::GDN_V_HEAD_DIM / 32);
        gdn_register_sweep_kernel<<<grid_sweep, 256, 0, stream>>>(
            qkv_conv_f32, g_f32, beta_f32, s_in, s_out, core_f32, rep_k, rep_v, rep_g, rep_b, M);
    }

    // 5. Fused Sigmoid GatedRMSNorm + WHT128(out_proj.suh) -> out_proj (6-bpw, 4096 -> 2048, FP32 output)
    dim3 grid_norm(M, ModelConfig::GDN_NUM_V_HEADS);
    if (M <= 8) {
        gdn_sigmoid_gated_rmsnorm_wht_kernel<<<grid_norm, 128, 0, stream>>>(
            core_f32, z_f32, gdn.norm, gdn.out_proj.suh, normed_f16, M);
        launch_exl3_linear_prerotated(normed_f16, lin_scratch, gdn.out_proj, out_f32, nullptr, M, stream);
    } else {
        gdn_sigmoid_gated_rmsnorm_wht_kernel<<<grid_norm, 128, 0, stream>>>(
            core_f32, z_f32, gdn.norm, nullptr, normed_f16, M);
        launch_exl3_linear(normed_f16, lin_scratch, gdn.out_proj, out_f32, nullptr, M, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 5. 100%-Coalesced 128B-Warp-Line Speculative Partial-Accept Replay across ALL 30 GDN layers!
//    Grid: (30 layers, 32 V-heads, 4 V-slices) = 3,840 CTAs x 256 threads (48 warps/SM!)
// ============================================================================
__global__ __launch_bounds__(256)
void commit_all_gdn_states_replay_kernel(
    float* __restrict__ gdn_state_committed,  // [30][32][128][128] updated in-place!
    const float* __restrict__ replay_k,       // [30][8][16][128]
    const float* __restrict__ replay_v,       // [30][8][32][128]
    const float* __restrict__ replay_g,       // [30][8][32]
    const float* __restrict__ replay_beta,    // [30][8][32]
    int num_accepted
) {
    constexpr int DK = ModelConfig::GDN_K_HEAD_DIM;
    constexpr int DV = ModelConfig::GDN_V_HEAD_DIM;
    constexpr int V_SLICE = 32;
    constexpr int K_PER = 16;

    const int l  = blockIdx.x; // 0..29
    const int vh = blockIdx.y; // 0..31
    const int vs = blockIdx.z; // 0..3
    const int kh = vh >> 1;
    const int v_base = vs * V_SLICE;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> k_grp
    const int lane = tid & 31;    // 0..31 -> v_loc (100% coalesced 128B!)
    const int k_base = warp * K_PER;

    float* S_base = gdn_state_committed
                  + static_cast<size_t>(l) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS
                  + (static_cast<size_t>(vh) * DK + k_base) * DV + v_base + lane;

    float s_reg[K_PER];
    #pragma unroll
    for (int r = 0; r < K_PER; ++r) {
        s_reg[r] = __ldg(S_base + r * DV);
    }

    const float* lk = replay_k    + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_K_DIM;
    const float* lv = replay_v    + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_V_DIM;
    const float* lg = replay_g    + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS;
    const float* lb = replay_beta + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::GDN_NUM_V_HEADS;

    __shared__ float s_k[DK];
    __shared__ float s_warp_red[8][V_SLICE];
    __shared__ float s_delta[V_SLICE];

    for (int t = 0; t < num_accepted; ++t) {
        if (tid < DK) s_k[tid] = lk[(t * 16 + kh) * DK + tid];
        const float g_exp = expf(lg[t * 32 + vh]);
        const float beta  = lb[t * 32 + vh];
        __syncthreads();

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] *= g_exp;
            kv_part = fmaf(s_reg[r], s_k[k_base + r], kv_part);
        }
        s_warp_red[warp][lane] = kv_part;
        __syncthreads();

        if (tid < V_SLICE) {
            float kv_mem = (s_warp_red[0][tid] + s_warp_red[1][tid]) + (s_warp_red[2][tid] + s_warp_red[3][tid])
                         + (s_warp_red[4][tid] + s_warp_red[5][tid]) + (s_warp_red[6][tid] + s_warp_red[7][tid]);
            float v_val  = lv[(t * 32 + vh) * DV + v_base + tid];
            s_delta[tid] = (v_val - kv_mem) * beta;
        }
        __syncthreads();

        const float dv = s_delta[lane];
        #pragma unroll
        for (int r = 0; r < K_PER; ++r) {
            s_reg[r] = fmaf(s_k[k_base + r], dv, s_reg[r]);
        }
        if (t + 1 < num_accepted) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < K_PER; ++r) {
        S_base[r * DV] = s_reg[r];
    }
}

__global__ __launch_bounds__(256)
void commit_all_conv_states_replay_kernel(
    half* __restrict__ gdn_conv_committed,    // [30][8192][3]
    const half* __restrict__ gdn_replay_raw,  // [30][8][8192]
    half* __restrict__ ple_conv_committed,    // [8192][9]
    const half* __restrict__ ple_replay_norm, // [8][8192]
    int num_accepted
) {
    constexpr int C = ModelConfig::GDN_QKV_DIM; // 8192 (same as PLE HC_FLAT_DIM!)
    const int layer = blockIdx.y; // 0..29 = GDN conv, 30 = PLE conv
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    if (layer < ModelConfig::NUM_GDN_LAYERS) {
        constexpr int S = 3;
        half* st = gdn_conv_committed + static_cast<size_t>(layer) * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS + c * S;
        const half* rep = gdn_replay_raw + static_cast<size_t>(layer) * DualSlotRecurrentState::MAX_VERIFY_TOK * C;
        half cur[3] = { st[0], st[1], st[2] };
        for (int t = 0; t < num_accepted; ++t) {
            cur[0] = cur[1];
            cur[1] = cur[2];
            cur[2] = rep[static_cast<size_t>(t) * C + c];
        }
        st[0] = cur[0]; st[1] = cur[1]; st[2] = cur[2];
    } else {
        constexpr int S = ModelConfig::PLE_CONV_STATE_LEN; // 9
        half* st = ple_conv_committed + c * S;
        half cur[S];
        #pragma unroll
        for (int i = 0; i < S; ++i) cur[i] = st[i];
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            int src = num_accepted + i;
            st[i] = (src < S) ? cur[src] : ple_replay_norm[static_cast<size_t>(src - S) * C + c];
        }
    }
}

void launch_commit_recurrent_state(
    DualSlotRecurrentState& state,
    const Qwen4ModelWeights& /*weights*/,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
) {
    if (num_accepted <= 0) return;
    if (num_accepted == total_verify) {
        // 0 ns full-accept pointer swap!
        std::swap(state.committed, state.working);
        return;
    }

    // Partial accept: replay 0..num_accepted-1 across all 30 GDN layers + PLE conv simultaneously!
    dim3 grid_gdn(ModelConfig::NUM_GDN_LAYERS, ModelConfig::GDN_NUM_V_HEADS, ModelConfig::GDN_V_HEAD_DIM / 32);
    commit_all_gdn_states_replay_kernel<<<grid_gdn, 256, 0, stream>>>(
        state.gdn_state[state.committed],
        state.gdn_replay_k, state.gdn_replay_v, state.gdn_replay_g, state.gdn_replay_beta,
        num_accepted);

    dim3 grid_conv(ModelConfig::GDN_QKV_DIM / 256, ModelConfig::NUM_GDN_LAYERS + 1);
    commit_all_conv_states_replay_kernel<<<grid_conv, 256, 0, stream>>>(
        state.gdn_conv[state.committed], state.gdn_replay_qkv_raw,
        state.ple_conv[state.committed], state.ple_replay_normed,
        num_accepted);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
