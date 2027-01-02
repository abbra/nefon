#include "engine.hpp"
#include "spec_tree_pruner.hpp"
#include "eval_logits.hpp"
#include "photon_dsa_selector.hpp"
#include "lsa_rope_utils.hpp"
#include "photon_prefix_layout.hpp"
#include "prefix_ring_cache.cuh"
#include "session_policy.hpp"
#if defined(NEFON_USE_HIP)
#include "hip_uma_guard.hpp"
#endif
#if defined(_WIN32)
#include "win_compat.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace hf {

extern int g_hf_diag_moe_override;
extern int g_hf_diag_qsa_ksel;
extern cublasHandle_t g_exl3_prefill_cublas;
void launch_qsa_write_kv_from_x(
    const half* x_f16,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    int base_pos,
    int M,
    void* scratch,
    const Tier2ColdKvPool* tier2,
    cudaStream_t stream
);

// Cached environment toggle (default on; =0 restores the exact baseline).
// Opt-in (default 0): reuse step-0 QSA indexer block selection across MTP draft steps
// at long context (gains +4.7% at 19.2K; opt-in avoids churn at short context).
bool mtp_idx_reuse_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_MTP_IDX_REUSE");
        return s ? (std::atoi(s) != 0) : false;
    }();
    return enabled;
}
namespace {

__global__ __launch_bounds__(256)
void photon_mean_pool_c_kernel(
    const float* __restrict__ h_full,      // [win, 4, 2048]
    float* __restrict__ h_coarse_out,      // [win/C, 4, 2048]
    int M_c,
    int C
) {
    constexpr int F = ModelConfig::HC_FLAT_DIM; // 8192
    const int m = blockIdx.x;
    if (m >= M_c) return;
    const float inv_c = 1.0f / static_cast<float>(C);
    float* dst = h_coarse_out + static_cast<size_t>(m) * F;
    for (int i = threadIdx.x; i < F; i += 256) {
        float acc = 0.0f;
        for (int k = 0; k < C; ++k) {
            acc += h_full[static_cast<size_t>(m * C + k) * F + i];
        }
        dst[i] = acc * inv_c;
    }
}

__global__ __launch_bounds__(256)
void photon_reslift_streams_kernel(
    const float* __restrict__ h2_full,     // [win, 4, 2048]
    const float* __restrict__ h2_coarse,   // [M_c, 4, 2048]
    const float* __restrict__ hl_coarse,   // [M_c, 4, 2048]
    float* __restrict__ h_tok_out,         // [win, 4, 2048]
    int win,
    int C,
    float alpha
) {
    constexpr int F = ModelConfig::HC_FLAT_DIM; // 8192
    const int t = blockIdx.x;
    if (t >= win) return;
    const int m = t / C;
    const float* src2 = h2_full   + static_cast<size_t>(t) * F;
    const float* c2   = h2_coarse + static_cast<size_t>(m) * F;
    const float* cl   = hl_coarse + static_cast<size_t>(m) * F;
    float* dst        = h_tok_out + static_cast<size_t>(t) * F;
    for (int i = threadIdx.x; i < F; i += 256) {
        dst[i] = src2[i] + alpha * (cl[i] - c2[i]);
    }
}

// Ultra-fast 2-stage parallel GPU argmax over VOCAB_SIZE = 248,320 FP32 logits (~4 us vs 34 us!)
__global__ __launch_bounds__(256)
void argmax_vocab_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int V
) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        blk_vals[blockIdx.x] = gv;
        blk_ids[blockIdx.x]  = gi;
    }
}

__global__ __launch_bounds__(128)
void argmax_vocab_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int64_t* __restrict__ out_id,
    int num_blks
) {
    const int tid = threadIdx.x;
    float bv = (tid < num_blks) ? blk_vals[tid] : -1e30f;
    int   bi = (tid < num_blks) ? blk_ids[tid]  : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int   s_i[4];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *out_id = static_cast<int64_t>(gi);
    }
}

static void launch_fast_argmax_vocab(
    const float* logits, void* scratch, int64_t* out_id, int V, cudaStream_t stream
) {
    constexpr int NB = 128;
    float*   bvals = static_cast<float*>(scratch);
    int32_t* bids  = reinterpret_cast<int32_t*>(bvals + NB);
    argmax_vocab_stage1_kernel<<<NB, 256, 0, stream>>>(logits, bvals, bids, V);
    argmax_vocab_stage2_kernel<<<1, 128, 0, stream>>>(bvals, bids, out_id, NB);
}

// Offline PHOTON v3 trace helpers (mean collapse H^(2) -> h_bar, Stream-RMS-Preserving C=8 pool, pack 1152, f32->f16)
__global__ __launch_bounds__(256)
void trace_collapse_and_meanpool_c8_kernel(
    const float* __restrict__ streams_in, // [N, 4, 2048]
    half* __restrict__ h_bar_out,         // [N, 2048]
    float* __restrict__ coarse_out,       // [N/8, 4, 2048]
    int N
) {
    constexpr int D = 2048;
    const int m   = blockIdx.x; // 0..N/8-1
    const int tid = threadIdx.x;
    const int d0  = tid * 8;
    for (int r = 0; r < 8; ++r) {
        int t = m * 8 + r;
        const float* base = streams_in + static_cast<size_t>(t) * 4 * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float avg = 0.25f * (base[0*D + i] + base[1*D + i] + base[2*D + i] + base[3*D + i]);
            h_bar_out[static_cast<size_t>(t) * D + d0 + i] = __float2half(avg);
        }
    }
    __shared__ float s_tsq[8], s_msq[8];
    for (int s = 0; s < 4; ++s) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        float tsq = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const float* src = streams_in + (static_cast<size_t>(m * 8 + r) * 4 + s) * D + d0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = src[i];
                acc[i] += 0.125f * v;
                tsq += 0.125f * v * v;
            }
        }
        float msq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) msq += acc[i] * acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsq += __shfl_down_sync(0xFFFFFFFFu, tsq, off);
            msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
        }
        if ((tid & 31) == 0) { s_tsq[tid >> 5] = tsq; s_msq[tid >> 5] = msq; }
        __syncthreads();
        if (tid == 0) {
            float tt = 0.0f, mt = 0.0f;
            for (int w = 0; w < 8; ++w) { tt += s_tsq[w]; mt += s_msq[w]; }
            float g = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
            s_tsq[0] = fminf(fmaxf(g, 1.0f), 2.2f);
        }
        __syncthreads();
        const float gain = s_tsq[0];
        float* dst = coarse_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = acc[i] * gain;
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void trace_pack_qsa_1152_kernel(
    const half* __restrict__ k_in,   // [M, 512]
    const half* __restrict__ v_in,   // [M, 512]
    const half* __restrict__ idx_in, // [M, 128]
    half* __restrict__ dst_1152,     // [M, 1152]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    for (int d = tid; d < 512; d += 256) {
        dst_1152[static_cast<size_t>(m) * 1152 + d]       = k_in[static_cast<size_t>(m) * 512 + d];
        dst_1152[static_cast<size_t>(m) * 1152 + 512 + d] = v_in[static_cast<size_t>(m) * 512 + d];
    }
    if (tid < 128) {
        dst_1152[static_cast<size_t>(m) * 1152 + 1024 + tid] = idx_in[static_cast<size_t>(m) * 128 + tid];
    }
}

__global__ __launch_bounds__(256)
void trace_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ __launch_bounds__(256)
void trace_f16_to_f32_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Collapse [q_tiles * 48, 4, 2048] FP16 Post-L2 tail streams -> L2-normalized [q_tiles, 512] FP16 query signatures
// compatible with photon_pool_tile48_signatures_kernel output `d_tile_sigs`.
__global__ __launch_bounds__(256)
void photon_collapse_q_tail_to_sigs_kernel(
    const half* __restrict__ tail_l2_f16,  // [q_tiles * 48, 4, 2048] FP16
    const float* __restrict__ collapse_w,  // [4]
    half* __restrict__ q_sigs_out,         // [q_tiles, 512] FP16
    int q_tiles
) {
    const int qt = blockIdx.x;
    if (qt >= q_tiles) return;
    const int tid = threadIdx.x; // 0..255 -> 2 output dims per thread
    const float cw0 = collapse_w[0], cw1 = collapse_w[1], cw2 = collapse_w[2], cw3 = collapse_w[3];
    const int d0 = tid * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    const int tok_base = qt * 48;
    for (int dt = 0; dt < 48; ++dt) {
        const size_t base = static_cast<size_t>(tok_base + dt) * ModelConfig::HC_FLAT_DIM;
        float vals[8] = {0,0,0,0,0,0,0,0};
        const float cws[4] = {cw0, cw1, cw2, cw3};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(tail_l2_f16 + base + static_cast<size_t>(s) * 2048 + d0));
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
            const float w = cws[s];
            vals[0] += w * f0.x; vals[1] += w * f0.y;
            vals[2] += w * f1.x; vals[3] += w * f1.y;
            vals[4] += w * f2.x; vals[5] += w * f2.y;
            vals[6] += w * f3.x; vals[7] += w * f3.y;
        }
        acc0 += vals[0] + vals[1] + vals[2] + vals[3];
        acc1 += vals[4] + vals[5] + vals[6] + vals[7];
    }
    acc0 *= (1.0f / (48.0f * 4.0f));
    acc1 *= (1.0f / (48.0f * 4.0f));
    float sq = acc0 * acc0 + acc1 * acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    const float inv = s_red[0];
    half* dst = q_sigs_out + static_cast<size_t>(qt) * 512;
    dst[tid * 2 + 0] = __float2half(acc0 * inv);
    dst[tid * 2 + 1] = __float2half(acc1 * inv);
}

// Reduce [q_tiles, n_tiles] col-major similarity matrix (n_tiles rows x q_tiles cols) -> max per tile [n_tiles]
__global__ __launch_bounds__(256)
void photon_reduce_max_cols_kernel(
    const float* __restrict__ sim_mat, // [q_tiles][n_tiles]
    float* __restrict__ out_max,       // [n_tiles]
    int n_tiles,
    int q_tiles
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    float mx = -1.0f;
    for (int q = 0; q < q_tiles; ++q) {
        float v = sim_mat[static_cast<size_t>(q) * n_tiles + t];
        if (v > mx) mx = v;
    }
    out_max[t] = fmaxf(0.0f, mx);
}

// Pool each 48-token refreshable tile of Post-L2 h_bar^(2) [win_tiles * 48, 2048] FP16 into an
// L2-normalized 512-dim structural signature [win_tiles, 512] FP16 + intra-tile variance score!
// Used by Stage 3b k-NN Structural Novelty / Anomaly Detection (0.04 ms!).
__global__ __launch_bounds__(256)
void photon_pool_tile48_signatures_kernel(
    const half* __restrict__ h_bar_win, // [num_win_tiles * 48, 2048] FP16
    half* __restrict__ tile_sigs_out,   // [max_tiles, 512] FP16 (written starting at tile_base)
    int tile_base,
    int num_win_tiles
) {
    const int lt = blockIdx.x;
    if (lt >= num_win_tiles) return;
    const int tid = threadIdx.x; // 0..255 -> 2 output dims per thread = 512 dims!

    float acc0 = 0.0f, acc1 = 0.0f;
    const int d0 = tid * 8; // 8 input dims -> pooled into 2 x 4-dim groups!
    const half* base = h_bar_win + static_cast<size_t>(lt) * 48 * 2048;

    for (int t = 0; t < 48; ++t) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base + static_cast<size_t>(t) * 2048 + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        acc0 += (f0.x + f0.y + f1.x + f1.y);
        acc1 += (f2.x + f2.y + f3.x + f3.y);
    }
    acc0 *= (1.0f / (48.0f * 4.0f));
    acc1 *= (1.0f / (48.0f * 4.0f));

    float sq = acc0 * acc0 + acc1 * acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    const float inv = s_red[0];

    half* dst = tile_sigs_out + static_cast<size_t>(tile_base + lt) * 512;
    dst[tid * 2 + 0] = __float2half(acc0 * inv);
    dst[tid * 2 + 1] = __float2half(acc1 * inv);
}

// Compute k-NN Structural Novelty / Anomaly score for each tile t in [t_off .. t_off + t_cnt):
//   novelty[t] = 1.0f - mean(top_8 { sim[t, u] : |u - t| >= 2 })
// Repetitive boilerplate tiles have 8+ near-identical twins (sim ~ 0.998 -> novelty ~ 0.002);
// unique / anomalous modules, diff hunks, and headers stand out 20-50x higher!
template <typename SimT = float>
__global__ __launch_bounds__(256)
void photon_knn8_novelty_score_kernel(
    const SimT* __restrict__ sim_mat,  // [t_cnt, n_tiles] row-major
    float* __restrict__ novelty_out,   // [n_tiles]
    int t_off,
    int t_cnt,
    int n_tiles
) {
    const int r = blockIdx.x;
    if (r >= t_cnt) return;
    const int t = t_off + r;
    const int tid = threadIdx.x;
    const SimT* row = sim_mat + static_cast<size_t>(r) * n_tiles;

    // Each thread tracks its local top-8 similarities among non-adjacent tiles |u - t| >= 2
    float loc[8] = {-2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f};
    for (int u = tid; u < n_tiles; u += 256) {
        if (u >= t - 1 && u <= t + 1) continue;
        float v;
        if constexpr (std::is_same_v<SimT, half>) v = __half2float(row[u]);
        else v = row[u];
        if (v > loc[7]) {
            loc[7] = v;
            #pragma unroll
            for (int k = 6; k >= 0; --k) {
                if (loc[k + 1] > loc[k]) { float tmp = loc[k]; loc[k] = loc[k + 1]; loc[k + 1] = tmp; }
            }
        }
    }

    // Merge top-8 across 256 threads via 8 parallel max-extractions in Smem
    __shared__ float s_cand[256];
    __shared__ int   s_best_tid;
    __shared__ float s_best_val;
    int ptr = 0;
    float top_sum = 0.0f;
    const int k_use = min(8, max(0, n_tiles - 3));
    if (k_use == 0) {
        if (tid == 0) novelty_out[t] = 0.0f;
        return;
    }

    for (int k = 0; k < k_use; ++k) {
        s_cand[tid] = (ptr < 8) ? loc[ptr] : -2.0f;
        __syncthreads();
        if (tid < 32) {
            float bv = -2.0f;
            int   bi = tid;
            for (int i = tid; i < 256; i += 32) {
                if (s_cand[i] > bv) { bv = s_cand[i]; bi = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (tid == 0) { s_best_val = bv; s_best_tid = bi; }
        }
        __syncthreads();
        if (tid == s_best_tid) ++ptr;
        if (tid == 0) top_sum += s_best_val;
        __syncthreads();
    }
    if (tid == 0) {
        novelty_out[t] = fmaxf(0.0f, 1.0f - (top_sum / float(k_use)));
    }
}

// Dequantize INT8 QSA indexer keys + per-block FP16 scales -> FP16 for Tier-2 cold KV copy.
// Used by extract_qsa_indexer_nope when tier2_kv_.has_vram_idx_i8 == true.
__global__ __launch_bounds__(256)
void qsa_i8_to_f16_kernel(
    const int8_t* __restrict__ src_i8,  // [n_blks, 128]
    const half*   __restrict__ src_sc,  // [n_blks]
    half*         __restrict__ dst_f16, // [n_blks, 128]
    int n_blks
) {
    const size_t total = static_cast<size_t>(n_blks) * ModelConfig::QSA_IDX_HEAD_DIM;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const float sc = __half2float(__ldg(src_sc + (i >> 7)));
        dst_f16[i] = __float2half(static_cast<float>(src_i8[i]) * sc);
    }
}

// KVGov Boundary Salting helper: mixes `tenant_salt` into parent hash on the first block
// crossing `pinned_prefix` (keeping [0 .. pinned_prefix) PUBLIC/shared and isolating everything after).
static inline Hash128 kvgov_chain_block(
    Hash128 parent_h,
    const int64_t* block_tokens,
    int blk_start,
    int blk_end,
    int pinned_prefix,
    Hash128 tenant_salt
) {
    Hash128 eff_parent = parent_h;
    if (!tenant_salt.is_zero() && blk_start <= pinned_prefix && pinned_prefix < blk_end) {
        eff_parent.hi ^= tenant_salt.hi;
        eff_parent.lo ^= tenant_salt.lo;
    }
    return blake3_128_chain(eff_parent, block_tokens, blk_end - blk_start);
}

// Per-prefix PHOTON-DSA FP16 GDN checkpoints are owned by HyperFoldEngine::gdn_ckpt_buckets_
// (isolated by root Hash128 and offloaded to L3 NVMe when --prefix-spill-dir is enabled).

// PHOTON v4: Generic domain-agnostic Recency-Weighted Bigram+Unigram IDF^3 tile retrieval
// with causal body expansion [p - exp_back .. p + exp_fwd].
static std::vector<int> photon_v4_select_bm25_tiles(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    const int64_t* query_tokens,
    int query_len,
    const std::vector<uint8_t>& already_exact_tile,
    int budget,
    int exp_back = 2,
    int exp_fwd  = 12
) {
    std::vector<int> out;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0 || query_len <= 0 || budget <= 0) return out;

    // Focus on the most recent up to 1024 query tokens (current turn/question) with linear recency weight.
    const int q_win = std::min(query_len, 1024);
    const int64_t* q_ptr = query_tokens + (query_len - q_win);

    std::unordered_map<int64_t, float> q_uni_w;
    std::unordered_map<uint64_t, float> q_bi_w;
    q_uni_w.reserve(static_cast<size_t>(q_win) * 2);
    q_bi_w.reserve(static_cast<size_t>(q_win) * 2);
    auto pack_bi = [](int64_t a, int64_t b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    };
    const float inv_q = 1.0f / static_cast<float>(std::max(1, q_win - 1));
    for (int i = 0; i < q_win; ++i) {
        const float rw = 0.25f + 0.75f * (static_cast<float>(i) * inv_q);
        auto it = q_uni_w.find(q_ptr[i]);
        if (it == q_uni_w.end() || rw > it->second) q_uni_w[q_ptr[i]] = rw;
        if (i + 1 < q_win) {
            const uint64_t bk = pack_bi(q_ptr[i], q_ptr[i + 1]);
            auto ib = q_bi_w.find(bk);
            if (ib == q_bi_w.end() || rw > ib->second) q_bi_w[bk] = rw;
        }
    }
    if (q_uni_w.empty()) return out;

    const int QU = static_cast<int>(q_uni_w.size());
    const int QB = static_cast<int>(q_bi_w.size());
    std::unordered_map<int64_t, int> u_idx; u_idx.reserve(q_uni_w.size() * 2);
    std::unordered_map<uint64_t, int> b_idx; b_idx.reserve(q_bi_w.size() * 2);
    std::vector<float> u_rw(static_cast<size_t>(QU)), b_rw(static_cast<size_t>(QB));
    {
        int i = 0;
        for (const auto& kv : q_uni_w) { u_idx[kv.first] = i; u_rw[i] = kv.second; ++i; }
        i = 0;
        for (const auto& kv : q_bi_w)  { b_idx[kv.first] = i; b_rw[i] = kv.second; ++i; }
    }

    std::vector<int> df_u(static_cast<size_t>(QU), 0), seen_u(static_cast<size_t>(QU), -1);
    std::vector<int> df_b(static_cast<size_t>(QB), 0), seen_b(static_cast<size_t>(QB), -1);
    std::vector<std::vector<int>> tu(static_cast<size_t>(n_tiles)), tb(static_cast<size_t>(n_tiles));
    for (int t = 0; t < n_tiles; ++t) {
        const int64_t* tp = full_tokens + comp_start + t * 48;
        auto& mu = tu[t];
        auto& mb = tb[t];
        for (int j = 0; j < 48; ++j) {
            auto iu = u_idx.find(tp[j]);
            if (iu != u_idx.end()) {
                const int qi = iu->second;
                if (seen_u[qi] != t) { seen_u[qi] = t; df_u[qi]++; mu.push_back(qi); }
            }
            if (j + 1 < 48) {
                auto ib = b_idx.find(pack_bi(tp[j], tp[j + 1]));
                if (ib != b_idx.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != t) { seen_b[qi] = t; df_b[qi]++; mb.push_back(qi); }
                }
            }
        }
    }

    std::vector<float> idf_u(static_cast<size_t>(QU)), idf_b(static_cast<size_t>(QB));
    const float nt1 = static_cast<float>(n_tiles) + 1.0f;
    for (int i = 0; i < QU; ++i) {
        const float v = std::log(nt1 / (static_cast<float>(df_u[i]) + 1.0f));
        idf_u[i] = v * v * v * u_rw[i];
    }
    for (int i = 0; i < QB; ++i) {
        const float v = std::log(nt1 / (static_cast<float>(df_b[i]) + 1.0f));
        idf_b[i] = 3.0f * v * v * v * b_rw[i];
    }

    std::vector<float> raw_sc(static_cast<size_t>(n_tiles), 0.0f);
    for (int t = 0; t < n_tiles; ++t) {
        float sc = 0.0f;
        for (int qi : tu[t]) sc += idf_u[qi];
        for (int qi : tb[t]) sc += idf_b[qi];
        raw_sc[t] = sc;
    }
    std::vector<std::pair<float, int>> smooth;
    smooth.reserve(static_cast<size_t>(n_tiles));
    for (int t = 0; t < n_tiles; ++t) {
        float sc = raw_sc[t];
        if (t > 0) sc += 0.35f * raw_sc[t - 1];
        if (t + 1 < n_tiles) sc += 0.35f * raw_sc[t + 1];
        if (sc > 1e-4f) smooth.push_back({sc, t});
    }
    std::sort(smooth.begin(), smooth.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

    std::vector<uint8_t> picked(static_cast<size_t>(n_tiles), 0u);
    for (int t = 0; t < n_tiles; ++t) {
        if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) picked[t] = 1u;
    }
    // Optionally reserve tail-adjacent recent tiles (last R tiles before tail)
    static const int v4_recent = []() {
        const char* s = std::getenv("HF_PHOTON_V4_RECENT");
        return s ? std::atoi(s) : 0;
    }();
    for (int t = std::max(0, n_tiles - v4_recent); t < n_tiles && static_cast<int>(out.size()) < budget; ++t) {
        if (!picked[t]) { picked[t] = 1u; out.push_back(t); }
    }
    std::vector<int> centers;
    for (const auto& pr : smooth) {
        if (static_cast<int>(out.size()) >= budget) break;
        const int p = pr.second;
        bool near_prev = false;
        for (int c : centers) {
            if (p >= c - exp_back && p <= c + exp_fwd) { near_prev = true; break; }
        }
        if (near_prev) continue;
        centers.push_back(p);
        for (int d = -exp_back; d <= exp_fwd && static_cast<int>(out.size()) < budget; ++d) {
            const int nt = p + d;
            if (nt >= 0 && nt < n_tiles && !picked[nt]) {
                picked[nt] = 1u;
                out.push_back(nt);
            }
        }
    }
    std::sort(out.begin// PHOTON-DSA selectors moved to include/photon_dsa_selector.hpp.

(), out.end());
    return out;
}

// Convert sorted unique 48-token tile indices inside [eff_start .. eff_start + N_pre)
// into merged contiguous 64-token span islands (with 16-token causal halo on each island head,
// zero written-KV overlap, zero overshoot past eff_start + N_pre, and <= max_spans_per_batch chunks/island!).
static void build_seeded_islands_from_tiles(
    const std::vector<int>& sorted_unique_tids,
    int eff_start,
    int N_pre,
    int max_spans_per_batch,
    std::vector<int32_t>& out_starts,
    std::vector<uint32_t>& out_is_head,
    std::vector<uint8_t>* io_exact_blk_mask
) {
    out_starts.clear();
    out_is_head.clear();
    if (sorted_unique_tids.empty()) return;

    const int comp_end       = eff_start + N_pre;
    const int max_batch_toks = std::max(1, max_spans_per_batch) * 64;
    // In PHOTON-DSA, allow unbroken contiguous segments up to max_batch_toks (e.g. 42 tiles = 2016 + 16 = 2032 <= 2048!)
    // so a complete structural turn/section runs in a SINGLE continuous GDN pass with ZERO mid-turn GDN resets!
    static const bool dsa_unbroken = (std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0);
    const int max_tiles_run  = dsa_unbroken
        ? std::max(1, (max_batch_toks - 16) / 48)
        : ((max_spans_per_batch >= 14) ? 9 : std::max(1, (max_batch_toks - 16) / 48));
    const int max_sub_toks   = ((max_tiles_run * 48 + 16 + 63) / 64) * 64;

    struct SpanIsland {
        int w_lo;
        int w_hi;
        int p0;
        int p_end;
    };
    auto make_span = [&](int w_lo, int w_hi) -> SpanIsland {
        const int need = (w_hi - w_lo) + 16;
        int slen = ((need + 63) / 64) * 64;
        if (slen > comp_end) slen = (comp_end / 64) * 64;
        int p0 = w_lo - 16;
        if (p0 + slen > comp_end) p0 = (comp_end - slen) & ~3;
        if (p0 < 0) p0 = 0;
        return {w_lo, w_hi, p0, p0 + slen};
    };

    std::vector<SpanIsland> islands;
    size_t idx = 0;
    while (idx < sorted_unique_tids.size()) {
        const int t_lo = sorted_unique_tids[idx];
        int t_hi = t_lo;
        int cnt  = 1;
        ++idx;
        while (idx < sorted_unique_tids.size() &&
               sorted_unique_tids[idx] == t_hi + 1 &&
               cnt < max_tiles_run) {
            t_hi = sorted_unique_tids[idx];
            ++cnt;
            ++idx;
        }
        SpanIsland cur = make_span(eff_start + t_lo * 48, eff_start + (t_hi + 1) * 48);

        // Merge with previous island if written ranges overlap (cur.p0 + 16 < prev.p_end),
        // or opportunistically merge when halos touch (cur.p0 <= prev.p_end) within max_sub_toks!
        while (!islands.empty()) {
            const SpanIsland& prev = islands.back();
            const bool must_merge = (cur.p0 + 16 < prev.p_end);
            const bool opt_merge  = (cur.p0 <= prev.p_end);
            if (!must_merge && !opt_merge) break;
            SpanIsland merged = make_span(prev.w_lo, cur.w_hi);
            const int limit = must_merge ? max_batch_toks : max_sub_toks;
            if ((merged.p_end - merged.p0) <= limit) {
                islands.pop_back();
                cur = merged;
            } else if (must_merge && (merged.p_end - merged.p0) >= 704 && merged.p0 >= 48) {
                // Disjoint exact split of >max_batch_toks tail island: [p0-48, p0+592) (10x64) + [p0+576, p_end) ((N-9)x64)
                islands.pop_back();
                SpanIsland head_piece{merged.w_lo, merged.p0 + 592, merged.p0 - 48, merged.p0 + 592};
                SpanIsland tail_piece{merged.p0 + 592, merged.w_hi, merged.p0 + 576, merged.p_end};
                islands.push_back(head_piece);
                cur = tail_piece;
                break;
            } else {
                break;
            }
        }
        islands.push_back(cur);
    }

    for (const auto& isl : islands) {
        const int n_ch = (isl.p_end - isl.p0) / 64;
        for (int c = 0; c < n_ch; ++c) {
            out_starts.push_back(static_cast<int32_t>(isl.p0 + c * 64));
            out_is_head.push_back(c == 0 ? 1u : 0u);
        }
        if (io_exact_blk_mask != nullptr && !io_exact_blk_mask->empty()) {
            const int b_lo = std::max(0, (isl.p0 + 16) / 4);
            const int b_hi = std::min(static_cast<int>(io_exact_blk_mask->size()), isl.p_end / 4);
            for (int b = b_lo; b < b_hi; ++b) {
                (*io_exact_blk_mask)[b] = 1u;
            }
        }
    }
}

} // namespace

HyperFoldEngine::HyperFoldEngine()
    : cache_scout_([this](const Hash128& h, const std::atomic<bool>& stop) {
          prefetch_one_block_(h, stop);
      }) {}

HyperFoldEngine::~HyperFoldEngine() {
    release();
}

void HyperFoldEngine::init(const std::string& model_dir, const EngineRuntimeConfig& cfg) {
    release();
    cache_scout_.reset();
    cfg_ = cfg;
    HF_CUDA_CHECK(cudaSetDevice(cfg_.device_id));
    if (const char* cs = std::getenv("HF_PREFILL_CHUNK")) {
        int c = std::atoi(cs);
        if (c >= 256 && c <= 4096 && (c % 64) == 0) cfg_.max_prefill_chunk = c;
    }

#if defined(NEFON_USE_HIP)
    {
        cudaDeviceProp prop{};
        HF_CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg_.device_id));
        const auto guard = hf::hip_uma::compute_dispatch_guard(
            prop.gcnArchName, prop.multiProcessorCount, prop.integrated != 0);
        if (cfg_.max_prefill_chunk > guard.max_prefill_chunk) {
            std::fprintf(stderr,
                         "[Engine] HIP dispatch guard (%s, %d CUs): clamping max_prefill_chunk %d -> %d\n",
                         prop.gcnArchName, prop.multiProcessorCount,
                         cfg_.max_prefill_chunk, guard.max_prefill_chunk);
            cfg_.max_prefill_chunk = guard.max_prefill_chunk;
            char cbuf[16];
            std::snprintf(cbuf, sizeof(cbuf), "%d", cfg_.max_prefill_chunk);
            setenv("HF_PREFILL_CHUNK", cbuf, 1);
        } else if (prop.integrated == 0 && prop.multiProcessorCount >= 36 &&
                   guard.max_prefill_chunk >= 2048 && cfg_.max_prefill_chunk < 2048 &&
                   std::getenv("HF_PREFILL_CHUNK") == nullptr) {
            cfg_.max_prefill_chunk = 2048;
        }
        if (guard.prefer_fused_exl3_prefill && std::getenv("HF_EXL3_CUBLAS_EXPLICIT") == nullptr) {
            const char* cm = std::getenv("HF_EXL3_CUBLAS");
            if (cm != nullptr && std::atoi(cm) != 0) {
                std::fprintf(stderr,
                             "[Engine] HIP dispatch guard (%s, %d CUs): keeping HF_EXL3_CUBLAS=0 (native fused EXL3 WMMA; "
                             "was %s; override with --exl3-cublas)\n",
                             prop.gcnArchName, prop.multiProcessorCount, cm);
                setenv("HF_EXL3_CUBLAS", "0", 1);
            }
        }
        lazy_max_triggers_    = guard.lazy_photon_max_triggers;
        lazy_max_tiles_burst_ = guard.lazy_photon_max_tiles_per_burst;
        if (guard.default_photon_dsa_turn_budget > 0 && std::getenv("HF_PHOTON_DSA_TURN_BUDGET") == nullptr) {
            std::string tb = std::to_string(guard.default_photon_dsa_turn_budget);
            setenv("HF_PHOTON_DSA_TURN_BUDGET", tb.c_str(), 1);
        }
        if (!cfg_.load_dflash2 && !cfg_.dfly2_draft_k_explicit && cfg_.dfly2_draft_k != guard.default_dfly2_draft_k) {
            std::fprintf(stderr,
                         "[Engine] HIP dispatch guard (%s, %d CUs): defaulting dfly2_draft_k %d -> %d (override with --draft-k)\n",
                         prop.gcnArchName, prop.multiProcessorCount,
                         cfg_.dfly2_draft_k, guard.default_dfly2_draft_k);
            cfg_.dfly2_draft_k = guard.default_dfly2_draft_k;
        }
    }
#endif
    if (cfg_.photon_lazy_bursts >= 0) lazy_max_triggers_    = cfg_.photon_lazy_bursts;
    if (cfg_.photon_lazy_tiles  >= 1) lazy_max_tiles_burst_ = cfg_.photon_lazy_tiles;

    // EVICT-lite planner configuration (opt-in; defaults keep upstream behaviour).
    mtp_evict_enabled_ = false;
    evict_planner_.alpha = EvictPlanner::DEFAULT_ALPHA;
    evict_planner_.probe_interval = EvictPlanner::DEFAULT_PROBE_INTERVAL;
    if (const char* ev = std::getenv("NEFON_MTP_EVICT")) mtp_evict_enabled_ = (std::atoi(ev) != 0);
    if (const char* ea = std::getenv("NEFON_MTP_EVICT_ALPHA")) {
        const float v = std::strtof(ea, nullptr);
        if (std::isfinite(v) && v > 0.0f && v < 1.0f) evict_planner_.alpha = v;
    }
    if (const char* ep = std::getenv("NEFON_MTP_EVICT_PROBE")) {
        const int v = std::atoi(ep);
        if (v > 0) evict_planner_.probe_interval = v;
    }

    kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF;
    (void)kvarn::parse_kvarn_mode(cfg_.kv_cache_mode, kv_mode);
    if (kv_mode == kvarn::KVarNMode::OFF) {
        if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
            (void)kvarn::parse_kvarn_mode(env_kv, kv_mode);
        }
    }
    if (kv_mode != kvarn::KVarNMode::OFF) {
        if (cfg_.alloc_tier2_cold_kv || cfg_.load_dfly2 || cfg_.photon_mode_b) {
            std::fprintf(stderr,
                         "[Engine] KVarN KV mode (%s): disabling INT8-only Tier2/DFly2/ModeB (PrefixRing, PHOTON Mode-A & DFlash-2 supported)\n",
                         kvarn::kvarn_mode_name(kv_mode));
        }
        if (cfg_.alloc_tier2_cold_kv) {
            cfg_.alloc_tier2_cold_kv = false;
            cfg_.vram_kv_cap_override = 0;
        }
        cfg_.load_dfly2          = false;
        cfg_.photon_mode_b       = false;
        lazy_max_triggers_       = 0;
    }

    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_compute_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux_,     cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_done_, cudaEventDisableTiming));
    ple_dma_in_flight_ = false;
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_compute_);
    g_exl3_prefill_cublas = cublas_;

    // Resolve Tier-2 sizing and optional --min-vram auto-arena sizing
    const size_t tier2_kv_bytes = cfg_.alloc_tier2_cold_kv
        ? Tier2ColdKvPool::estimate_host_bytes_for_tokens(cfg_.tier2_max_tokens)
        : 0ULL;
    int resolved_t2_cache_blks = (cfg_.t2_cache_blks >= 0) ? cfg_.t2_cache_blks : 8192;
    if (cfg_.t2_cache_blks < 0) {
        if (const char* cb_env = std::getenv("NEFON_T2_CACHE_BLKS")) {
            resolved_t2_cache_blks = std::max(0, std::atoi(cb_env));
        }
    }
    const char* opt_env_init = std::getenv("NEFON_TIER2_VRAM_OPT");
    const bool enable_vram_opt_init = (opt_env_init == nullptr || std::atoi(opt_env_init) != 0);
    const char* vi_env_init = std::getenv("NEFON_T2_VRAM_IDX");
    const bool vram_idx_init = (vi_env_init == nullptr || std::atoi(vi_env_init) != 0);
    bool t2_idx_i8_init = cfg_.t2_idx_int8;
    if (const char* i8_env = std::getenv("NEFON_T2_IDX_INT8")) {
        t2_idx_i8_init = (std::atoi(i8_env) != 0);
    }

    size_t target_arena_bytes = cfg_.vram_arena_mib << 20;
    const size_t desired_scratch_bytes = (cfg_.max_prefill_chunk > 1024)
        ? (cfg_.min_vram ? (720ULL << 20) : (768ULL << 20))
        : (cfg_.min_vram ? (432ULL << 20) : (480ULL << 20));
    if (cfg_.min_vram && !cfg_.vram_arena_explicit) {
        // Compute tight minimal VRAM arena: fixed weights/dfly2/photon/state/scratch + Tier-2 hot tier + exact vram_kv_cap!
        const bool moe_cache_requested = cfg_.moe_cache_fit || (cfg_.moe_cache_mib > 0);
        const int mv_ve = (!moe_cache_requested && cfg_.vram_experts > 0 && cfg_.vram_experts < ModelConfig::NUM_EXPERTS)
            ? cfg_.vram_experts : ModelConfig::NUM_EXPERTS;
        const size_t fixed_weights_bytes = moe_cache_requested
            ? ((2280ULL << 20) + ((cfg_.moe_cache_mib > 0 ? cfg_.moe_cache_mib : 4096ULL) << 20))
            : ((mv_ve < ModelConfig::NUM_EXPERTS)
                ? ((1500ULL + static_cast<size_t>(mv_ve) * 64ULL) << 20)
                : (17636ULL << 20)); // Qwen4-35B-A3B EXL3 4bpw (~17,634.95 MiB full, or scaled by --moe-cache / --vram-experts)
        const size_t dfly2_bytes   = (cfg_.load_dfly2 && !cfg_.dfly2_path.empty()) ? (117ULL << 20) : 0ULL;
        const size_t photon_bytes  = (cfg_.load_photon && !cfg_.photon_path.empty()) ? (144ULL << 20) : 0ULL;
        const size_t state_bytes   = 125ULL << 20;
        const size_t mtp_bytes     = cfg_.load_mtp ? (450ULL << 20) : 0ULL;
        const size_t scratch_b     = desired_scratch_bytes;
        const int est_cold_toks    = cfg_.alloc_tier2_cold_kv
            ? (cfg_.tier2_max_tokens > 0 ? cfg_.tier2_max_tokens : 1863680)
            : 0;
        const size_t t2_hot_bytes  = (cfg_.alloc_tier2_cold_kv && enable_vram_opt_init)
            ? Tier2ColdKvPool::estimate_vram_hot_tier_bytes(est_cold_toks, resolved_t2_cache_blks, vram_idx_init, t2_idx_i8_init)
            : 0ULL;
        const int req_vram_toks    = (cfg_.vram_kv_cap_override > 0) ? cfg_.vram_kv_cap_override : 4096;
        const size_t req_pages     = (static_cast<size_t>(req_vram_toks) + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
        const size_t kv_cap_bytes  = req_pages * 2949120ULL + (8ULL << 20); // 2.8125 MiB/page + metadata
        const size_t pad_bytes     = 16ULL << 20; // alignment + kv_guard safety margin (guarantees CLOCK-1 never skips!)
        target_arena_bytes = align_up(fixed_weights_bytes + dfly2_bytes + photon_bytes + state_bytes +
                                      mtp_bytes + scratch_b + t2_hot_bytes + kv_cap_bytes + pad_bytes, 1ULL << 20);
        std::fprintf(stderr,
                     "[MinVRAM] Auto-sized StaticGpuArena to %.1f MiB (%.2f GiB) [Tier2Hot=%.1f MiB, VramKV=%zu tok (%.1f MiB)]\n",
                     double(target_arena_bytes) / (1024.0 * 1024.0),
                     double(target_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                     double(t2_hot_bytes) / (1024.0 * 1024.0),
                     req_pages * QsaPagedKvCache::PAGE_SIZE,
                     double(kv_cap_bytes) / (1024.0 * 1024.0));
    }

    // 1. Static Contiguous GPU Arena (zero runtime cudaMalloc after init!)
    arena_.init(cfg_.device_id, target_arena_bytes);
    arena_.enable_l2_persistence((45ULL << 20) / 10); // 4.5 MiB (auto-clamped to device max ~4.12 MiB)

    // 2. Host 2 MB HugePages DMA Subsystem (10.07 GiB Engram + 0.95 GiB Embed + optional Prefix Ring/Tier2)
    host_dma_.init(cfg_.device_id, cfg_.max_prefill_chunk, cfg_.strict_hugepages,
                   cfg_.alloc_prefix_ring, cfg_.alloc_tier2_cold_kv, cfg_.prefix_ring_gib,
                   cfg_.mmap_ngram, cfg_.prefix_ring_file, tier2_kv_bytes);
    // Issue #32: Resolve opt-in Attention-Matching spill compaction config (NEFON_PREFIX_SPILL_COMPACT=0 forces OFF).
    SpillCompactConfig spill_compact_cfg{};
    {
        bool sc_en = cfg_.prefix_spill_compact;
        if (const char* env_sc = std::getenv("NEFON_PREFIX_SPILL_COMPACT")) {
            sc_en = (std::atoi(env_sc) != 0);
        }
        spill_compact_cfg.enabled           = sc_en && (kv_mode == kvarn::KVarNMode::OFF);
        spill_compact_cfg.ratio             = (cfg_.prefix_spill_compact_ratio == 8) ? 8 : 4;
        spill_compact_cfg.min_hot_hits      = static_cast<uint32_t>(std::max(0, cfg_.prefix_spill_compact_min_hits));
        spill_compact_cfg.needle_cos_thresh = std::clamp(cfg_.prefix_spill_compact_cos, 0.0f, 1.0f);
        if (sc_en && kv_mode != kvarn::KVarNMode::OFF) {
            std::fprintf(stderr,
                         "[Engine] --prefix-spill-compact is only active with INT8 KV layout (current kv=%s already 2.38x compact); disabling\n",
                         kvarn::kvarn_mode_name(kv_mode));
        } else if (spill_compact_cfg.active()) {
            std::fprintf(stderr,
                         "[Engine] Issue #32 Attention-Matching Spill Compaction ON (ratio=%d:1, min_hot_hits=%u, needle_cos_guard=%.2f)\n",
                         spill_compact_cfg.ratio, spill_compact_cfg.min_hot_hits, spill_compact_cfg.needle_cos_thresh);
        }
    }
    if (cfg_.alloc_prefix_ring && host_dma_.prefix_ring_ptr() != nullptr) {
        prefix_ring_.init(host_dma_.prefix_ring_ptr(), host_dma_.prefix_ring_bytes(), cfg_.prefix_kv_pct, kv_mode);
        prefix_ring_.set_spill_compact_config(spill_compact_cfg);
        if (!cfg_.prefix_spill_dir.empty()) {
            const uint32_t kv_layout_tag =
                ((kv_mode == kvarn::KVarNMode::K4V2) ? 1u
                    : ((kv_mode == kvarn::KVarNMode::K4V4) ? 2u : 0u)) |
                ((kv_mode != kvarn::KVarNMode::OFF) ? 32u : 0u);
            prefix_ring_.init_disk_spill(cfg_.prefix_spill_dir, cfg_.prefix_spill_gib << 30, kv_layout_tag);
        }
    }
    HF_CUDA_CHECK(cudaHostGetDevicePointer(
        reinterpret_cast<void**>(const_cast<__nv_bfloat16**>(&d_embed_mapped_)),
        host_dma_.embed_table_ptr(), 0));

    // 2b. Task 8: Plan In-Graph MoE Cache budget BEFORE loading routed trellis weights.
    //     Strictly opt-in: gated on --moe-cache-fit or --moe-cache-mib > 0 so omitting
    //     both flags (or setting NEFON_MOE_CACHE_FIT=0) keeps the legacy full-VRAM path
    //     100% untouched even under --min-vram or tight VRAM arenas.
    constexpr size_t kTrellisBytesPerExpert = MoEWeights::EXPERT_TRELLIS_U16_STRIDE * sizeof(uint16_t);
    const MappedExpertLayout moe_layout = MappedExpertLayout::make(
        ModelConfig::NUM_LAYERS, ModelConfig::NUM_EXPERTS,
        kTrellisBytesPerExpert, kTrellisBytesPerExpert, kTrellisBytesPerExpert);
    const size_t moe_slot_bytes = moe_layout.gate_stride + moe_layout.up_stride + moe_layout.down_stride;
    const size_t all_routed_bytes =
        static_cast<size_t>(ModelConfig::NUM_LAYERS) * ModelConfig::NUM_EXPERTS * moe_slot_bytes;
    const size_t kv_min_pages =
        (static_cast<size_t>(std::max(1, cfg_.kv_min_tokens)) + QsaPagedKvCache::PAGE_SIZE - 1) /
        QsaPagedKvCache::PAGE_SIZE;
    const size_t kv_min_bytes = kv_min_pages * 2949120ULL + (10ULL << 20);
    const size_t explicit_moe_bytes = (cfg_.moe_cache_mib > 0) ? (cfg_.moe_cache_mib << 20) : 0ULL;
    if (cfg_.moe_cache_fit || cfg_.moe_cache_mib > 0) {
        const size_t non_routed_est =
            (2560ULL << 20) + (130ULL << 20) + desired_scratch_bytes +
            (cfg_.load_mtp ? (450ULL << 20) : 0ULL) +
            ((cfg_.load_dfly2 && !cfg_.dfly2_path.empty()) ? (140ULL << 20) : 0ULL) +
            ((cfg_.load_dflash2 && !cfg_.dflash2_path.empty()) ? (160ULL << 20) : 0ULL) +
            ((cfg_.load_photon && !cfg_.photon_path.empty()) ? (160ULL << 20) : 0ULL);
        const size_t rem_est = (arena_.remaining() > non_routed_est) ? (arena_.remaining() - non_routed_est) : 0ULL;
        moe_vram_plan_ = compute_moe_cache_budget(
            rem_est, all_routed_bytes, moe_slot_bytes, kv_min_bytes,
            explicit_moe_bytes, /*force_enable=*/true);
        use_moe_cache_ = moe_vram_plan_.use_moe_cache;
    } else {
        moe_vram_plan_ = {};
        use_moe_cache_ = false;
    }
    if (use_moe_cache_) {
        if (!moe_host_store_.init(cfg_.device_id, moe_layout)) {
            throw std::runtime_error("HyperFoldEngine: MappedHostExpertStore::init failed");
        }
        std::fprintf(stderr,
                     "[Engine] MoE Cache Fit active: offloading %.2f GiB routed trellis to host slab (zero_copy=%s)\n",
                     double(all_routed_bytes) / (1024.0 * 1024.0 * 1024.0),
                     moe_host_store_.zero_copy_mapped() ? "ON" : "OFF");
    }

    // 3. Load frozen EXL3 weights directly into Arena Partition 1 (zero repacking)
    // Auto-compute safe --vram-experts when running inside a 16 GB VRAM budget (< 18.2 GiB arena)
    // and neither --moe-cache-fit/--moe-cache-mib nor explicit --vram-experts was requested!
    int eff_vram_experts = use_moe_cache_ ? 0 : cfg_.vram_experts;
    if (!use_moe_cache_ && !cfg_.vram_experts_explicit && eff_vram_experts == 0 && target_arena_bytes < (18200ULL << 20)) {
        const size_t base_and_overhead = (3800ULL << 20); // ~1.45 GiB non-routed + ~2.35 GiB scratch/KV headroom
        const size_t avail_routed = (target_arena_bytes > base_and_overhead) ? (target_arena_bytes - base_and_overhead) : (1024ULL << 20);
        // 40 layers x 1.588 MiB/expert ~= 63.52 MiB per VRAM expert slot across all 40 layers
        eff_vram_experts = std::clamp(static_cast<int>(avail_routed / (64ULL << 20)), 16, ModelConfig::NUM_EXPERTS - 1);
        std::fprintf(stderr,
                     "[Engine] Low-VRAM arena (%.0f MiB): auto-enabling cold-expert CPU offload (--vram-experts %d/256)\n",
                     double(target_arena_bytes) / (1024.0 * 1024.0), eff_vram_experts);
    }
    weights_.load(model_dir, arena_, host_dma_, cfg_.load_mtp, stream_compute_,
                  cfg_.mtp_model_path, eff_vram_experts, cfg_.hot_experts_path,
                  use_moe_cache_ ? &moe_host_store_ : nullptr);
    if (weights_.has_cpu_offload()) {
        global_cpu_exl3_pool().init(0);
        use_m1_cuda_graph_ = false; // Hybrid GPU+CPU offload synchronizes host worker pool per MoE layer
        std::fprintf(stderr,
                     "[Engine] CPU EXL3 cold-expert pool active (%d threads, eager hybrid MoE dispatch)\n",
                     global_cpu_exl3_pool().num_threads());
    }

    // 3a. Optional PEFT LoRA adapter (QSA + Shared-Expert FP16)
    if (!cfg_.lora_dir.empty()) {
        weights_.load_peft_lora(cfg_.lora_dir, cfg_.lora_scale, arena_, stream_compute_);
    }

    // 3b. Load Milestone 3 DFly2 Cross-QSA Drafter (~130.5 MiB <= 148 MiB, 0 B separate KV!)
    if (cfg_.load_dfly2 && !cfg_.dfly2_path.empty()) {
        dfly2_.load(cfg_.dfly2_path, arena_, stream_compute_);
    }

    // 3b2. Load DFlash-2 Block-8 Speculative Drafter (~145 MiB Q4, zero-VRAM mmap codebooks)
    if (cfg_.load_dflash2 && !cfg_.dflash2_path.empty()) {
        dflash2_.init(cfg_.dflash2_path, arena_, cfg_.max_prefill_chunk, stream_compute_);
        if (!cfg_.dfly2_draft_k_explicit) {
            cfg_.dfly2_draft_k = Qwen4DFlash2::MAX_DRAFT;
        }
    }

    // 3c. Load Milestone 4 Post-L2 PHOTON Adapter (~112.5 MiB <= 248 MiB!) + 30 MiB GDN Front-Anchor Seed
    if (cfg_.load_photon && !cfg_.photon_path.empty()) {
        photon_.load(cfg_.photon_path, arena_, stream_compute_, compute_model_fingerprint(model_dir));
    }
    if (photon_.loaded) {
        const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                    DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        d_photon_gdn_anchor_f16_ = arena_.alloc_typed<half>(anchor_elems, "photon_gdn_anchor_f16");
    } else {
        d_photon_gdn_anchor_f16_ = nullptr;
    }
    has_photon_gdn_anchor_ = false;

    // 4. Allocate Dual-Slot Recurrent States (Arena Partition 4: ~124 MiB) + optional MTP KV (~7.8-18 MiB)
    state_.alloc(arena_);
    if (weights_.mtp.loaded) {
        init_mtp_kv_cache(mtp_kv_, arena_, 16384, mtp_kvarn_env_mode());
    }

    // 4b. Continuous Batching Extra Slots (123.1 MiB each for slots 1..max_batch_slots_-1)
    {
        int req_batch = cfg_.max_batch_slots;
        if (req_batch == 0) {
            if (const char* env_mb = std::getenv("NEFON_MAX_BATCH"); env_mb && env_mb[0]) {
                req_batch = std::atoi(env_mb);
            }
        }
        const bool batch_supported = !cfg_.photon_mode_b && !cfg_.alloc_tier2_cold_kv &&
                                     host_dma_.has_disjoint_heads();
        if (!batch_supported) {
            max_batch_slots_ = 1;
        } else {
            if (req_batch == 0) {
                cudaDeviceProp prop{};
                HF_CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg_.device_id));
                req_batch = (prop.integrated == 0 && cfg_.vram_arena_mib >= 20480) ? 4 : 1;
            }
            max_batch_slots_ = std::clamp(req_batch, 1, MAX_BATCH_SLOTS);
            const size_t scratch_needed = desired_scratch_bytes;
            const size_t per_slot_bytes = (kv_mode != kvarn::KVarNMode::OFF) ? (136ULL << 20) : (128ULL << 20); // ~123.1 MiB + optional 7.5 MiB KVarN sink/tail
            const size_t min_kv_bytes   = (512ULL << 20) + (use_moe_cache_ ? moe_vram_plan_.moe_cache_bytes : 0ULL);
            while (max_batch_slots_ > 1) {
                const size_t rem = arena_.capacity() - arena_.used();
                if (rem > scratch_needed + min_kv_bytes + static_cast<size_t>(max_batch_slots_ - 1) * per_slot_bytes) {
                    break;
                }
                --max_batch_slots_;
            }
            for (int s = 1; s < max_batch_slots_; ++s) {
                auto& es = extra_slots_[s - 1];
                es.gdn_state   = arena_.alloc_typed<float>(ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS, "batch_gdn_state");
                es.gdn_conv    = arena_.alloc_typed<half>(ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS, "batch_gdn_conv");
                es.ple_conv    = arena_.alloc_typed<half>(DualSlotRecurrentState::PLE_CONV_HALFS, "batch_ple_conv");
                es.qsa_idx_raw = arena_.alloc_typed<half>(ModelConfig::NUM_QSA_LAYERS * 4 * QsaPagedKvCache::IDX_DIM, "batch_qsa_idx_raw");
                es.seq_len     = 0;
                es.ple_last_ids[0] = ModelConfig::PLE_EOS_TOKEN_ID;
                es.ple_last_ids[1] = ModelConfig::PLE_EOS_TOKEN_ID;
            }
        }
    }

    // 5. Allocate Static Compute Scratch & Graph Pool (Arena Partition 5: 480 MiB for MC<=1024, 768 MiB for MC=2048;
    //    --min-vram: 432 MiB / 720 MiB so upstream's MC-scaled MoE prefill scratch budget still fits)
    const int MC = cfg_.max_prefill_chunk;
    scratch_bytes_ = cfg_.min_vram ? desired_scratch_bytes : ((MC > 1024) ? (768ULL << 20) : (480ULL << 20));
    scratch_base_ = arena_.alloc(scratch_bytes_, "compute_scratch_pool", 256);
    ScratchBumpAllocator sb(scratch_base_, scratch_bytes_);

    d_embed_stage_   = sb.alloc_typed<__nv_bfloat16>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_ngram_rows_    = sb.alloc_typed<int16_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS);
    d_ngram_inv_     = sb.alloc_typed<int32_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS);
    d_ngram_heads_   = sb.alloc_typed<int32_t>(static_cast<size_t>(MC) * ModelConfig::PLE_NUM_HEADS);
    d_streams_       = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_FLAT_DIM);
    const HcStreamMode hc_mode = hc_fp8_streams_mode();
    use_hc_fp8_streams_ = (hc_mode != HcStreamMode::OFF);
    if (use_hc_fp8_streams_) {
        const size_t elem_bytes = (hc_mode == HcStreamMode::FP16) ? sizeof(half) : sizeof(uint8_t);
        d_streams_fp8_.data   = sb.alloc_typed<uint8_t>(static_cast<size_t>(MC) * ModelConfig::HC_FLAT_DIM * elem_bytes);
        d_streams_fp8_.scales = (hc_mode == HcStreamMode::FP16)
            ? nullptr
            : sb.alloc_typed<half>(static_cast<size_t>(MC) * ModelConfig::HC_MULT * HcFp8Streams::NUM_GROUPS);
        d_streams_fp8_.mode   = hc_mode;
    } else {
        d_streams_fp8_ = {};
    }
    d_mixed_         = sb.alloc_typed<half>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_sublayer_y_    = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HIDDEN_SIZE);
    d_post_a_        = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_MULT);
    d_post_b_        = sb.alloc_typed<float>(static_cast<size_t>(MC) * ModelConfig::HC_MULT);
    constexpr size_t MV = DualSlotRecurrentState::MAX_VERIFY_TOK;
    d_logits_        = sb.alloc_typed<float>(MV * ModelConfig::VOCAB_SIZE);
    d_argmax_out_    = sb.alloc_typed<int64_t>(1);
    d_prev_streams_  = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_verify_streams_= sb.alloc_typed<float>(MV * ModelConfig::HC_FLAT_DIM);
    d_last_mixed_    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    d_mtp_streams_a_ = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_mtp_streams_b_ = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    d_mtp_logits_    = sb.alloc_typed<float>(ModelConfig::VOCAB_SIZE);
    d_spec_draft_    = sb.alloc_typed<int64_t>(MV);
    d_spec_emitted_  = sb.alloc_typed<int64_t>(MV);
    d_spec_acc_      = sb.alloc_typed<int32_t>(1);
    d_dfly_probs_sub_= sb.alloc_typed<float>(6ULL * 65536ULL);
    d_dfly_pkt_      = sb.alloc_typed<DFly2RuntimePacket>(1);
    d_mtp_pkt_       = sb.alloc_typed<MtpGraphPacket>(1);
    d_m1_packet_     = sb.alloc_typed<M1InputPacket>(1);
    d_m1_seq16_      = sb.alloc_typed<int32_t>(ModelConfig::PLE_NUM_HEADS);
    d_ver_pkt_       = sb.alloc_typed<VerifyInputPacket>(1);
    d_ver_inv_       = sb.alloc_typed<int32_t>(MV * ModelConfig::PLE_NUM_HEADS);
    d_ver_heads_     = sb.alloc_typed<int32_t>(MV * ModelConfig::PLE_NUM_HEADS);
    d_batch_pkt_       = sb.alloc_typed<BatchDecodePacket>(1);
    d_slot_page_tables_= sb.alloc_typed<int32_t>(static_cast<size_t>(MAX_BATCH_SLOTS) * 2048ULL); // 64 KiB static arena
    void* d_cublas_ws = sb.alloc(32ULL << 20);
    cublasSetWorkspace(cublas_, d_cublas_ws, 32ULL << 20);
    work_scratch_bytes_ = sb.capacity() - sb.used() - 4096;
    d_work_scratch_  = sb.alloc(work_scratch_bytes_);

    // Allocate 16-slot pinned host packet ring + DFly2, MTP & Verify runtime packets
    HF_CUDA_CHECK(cudaHostAlloc(&h_dfly_pkt_, sizeof(DFly2RuntimePacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_pkt_, sizeof(MtpGraphPacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ver_pkt_, sizeof(VerifyInputPacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_batch_pkt_, sizeof(BatchDecodePacket), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_batch_dma_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_m1_packet_, M1_PKT_RING * sizeof(M1InputPacket), cudaHostAllocDefault));
    for (int i = 0; i < M1_PKT_RING; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_m1_dma_[i], cudaEventDisableTiming));
    }
    m1_pkt_cursor_ = 0;
    int32_t h_seq16[ModelConfig::PLE_NUM_HEADS];
    for (int i = 0; i < ModelConfig::PLE_NUM_HEADS; ++i) h_seq16[i] = i;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_m1_seq16_, h_seq16, sizeof(h_seq16), cudaMemcpyHostToDevice, stream_compute_));
    int32_t h_ver_inv[DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::PLE_NUM_HEADS];
    int32_t h_ver_heads[DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::PLE_NUM_HEADS];
    for (int i = 0; i < DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::PLE_NUM_HEADS; ++i) {
        h_ver_inv[i] = i;
        h_ver_heads[i] = i % ModelConfig::PLE_NUM_HEADS;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ver_inv_,   h_ver_inv,   sizeof(h_ver_inv),   cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ver_heads_, h_ver_heads, sizeof(h_ver_heads), cudaMemcpyHostToDevice, stream_compute_));

    // Pin hot decode activation buffer in sm_86 L2 Persistence Window
    arena_.pin_l2_buffer(stream_compute_, d_mixed_, 8ULL * ModelConfig::HIDDEN_SIZE * sizeof(half));

    // 6. Optional Tier-2 Cold KV + Tier-1 VRAM Hot Tier (VRAM Indexer + CLOCK-1 Block Cache)
    if (cfg_.alloc_tier2_cold_kv && host_dma_.tier2_kv_ptr() != nullptr) {
        tier2_kv_.init_from_mapped_region(host_dma_.tier2_kv_ptr(), host_dma_.tier2_kv_bytes(), 0);
        if (enable_vram_opt_init) {
            size_t min_kv_res = (768ULL << 20);
            if (cfg_.min_vram || cfg_.vram_kv_cap_override > 0) {
                const int req_vram_toks = (cfg_.vram_kv_cap_override > 0) ? cfg_.vram_kv_cap_override : 4096;
                const size_t req_pages = (static_cast<size_t>(req_vram_toks) + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
                min_kv_res = req_pages * 2949120ULL + (10ULL << 20);
            }
            tier2_kv_.init_vram_hot_tier(arena_, resolved_t2_cache_blks, vram_idx_init, t2_idx_i8_init, min_kv_res);
        }
    }

    // 6b. Task 8: Allocate In-Graph MoE Cache VRAM Bank from remaining arena BEFORE KV claims the rest.
    if (use_moe_cache_) {
        moe_vram_plan_ = compute_moe_cache_budget(
            arena_.remaining(), all_routed_bytes, moe_slot_bytes, kv_min_bytes,
            explicit_moe_bytes, /*force_enable=*/true);
        int num_slots = moe_vram_plan_.moe_cache_slots;
        if (num_slots < 64) {
            // Tight arena: ensure at least 64 slots (~96 MiB) so M=8 * top_k=8 fits without same-step clobber.
            const size_t min_kv_floor = 64ULL << 20;
            const size_t avail = (arena_.remaining() > min_kv_floor) ? (arena_.remaining() - min_kv_floor) : 0ULL;
            num_slots = std::min(static_cast<int>(avail / moe_slot_bytes),
                                 ModelConfig::NUM_LAYERS * ModelConfig::NUM_EXPERTS);
        }
        if (num_slots < 64) {
            throw std::runtime_error(
                "HyperFoldEngine: insufficient VRAM arena for In-Graph MoE Cache (only " +
                std::to_string(num_slots) + " slots, need >= 64)");
        }
        const size_t bank_bytes = static_cast<size_t>(num_slots) * moe_slot_bytes;
        d_moe_cache_bank_ = arena_.alloc(bank_bytes, "in_graph_moe_cache_bank", 256);
        MoeCacheConfig mcfg{};
        mcfg.num_layers = ModelConfig::NUM_LAYERS;
        mcfg.num_experts = ModelConfig::NUM_EXPERTS;
        mcfg.num_slots = num_slots;
        mcfg.fill_ctas = std::max(1, cfg_.moe_fill_ctas);
        mcfg.crf_halflife = 256.0f;
        mcfg.enable_split_join = true;
        moe_cache_.init(mcfg, moe_host_store_, d_moe_cache_bank_, bank_bytes, cfg_.device_id);
        std::fprintf(stderr,
                     "[Engine] In-Graph MoE Cache ENABLED: slots=%d (%.1f MiB VRAM, zero_copy=%s, fill_ctas=%d, kv_rem=%.1f MiB)\n",
                     num_slots,
                     double(bank_bytes) / (1024.0 * 1024.0),
                     moe_host_store_.zero_copy_mapped() ? "ON" : "OFF",
                     mcfg.fill_ctas,
                     double(arena_.remaining()) / (1024.0 * 1024.0));
    }

    // 7. Claim 100% of remaining GPU VRAM for Dedicated QSA Paged KV Cache Pool (Arena Partition 6)
    kv_.init_from_remaining_arena(arena_, kv_mode, max_batch_slots_, spill_compact_cfg.active());
    if (cfg_.vram_kv_cap_override > 0 && cfg_.vram_kv_cap_override < kv_.max_tokens) {
        const int capped_pages = std::max(1, cfg_.vram_kv_cap_override / QsaPagedKvCache::PAGE_SIZE);
        kv_.num_pages  = capped_pages;
        kv_.max_tokens = capped_pages * QsaPagedKvCache::PAGE_SIZE;
    }
    cow_enabled_   = false;
    cow_max_pages_ = 0;
    if (max_batch_slots_ > 1) {
        const int pages_per_slot = kv_.num_pages / max_batch_slots_;
        if (pages_per_slot < 4) {
            max_batch_slots_ = 1;
            slot_kv_cap_ = kv_.max_tokens;
        } else if (cow_paged_kv_env_enabled() && !cfg_.photon_mode_b && !tier2_kv_.enabled && kv_.num_pages >= 8) {
            cow_enabled_   = true;
            cow_max_pages_ = std::min(kv_.num_pages, 2048);
            slot_kv_cap_   = cow_max_pages_ * QsaPagedKvCache::PAGE_SIZE;
            cow_pool_.init(kv_.num_pages, max_batch_slots_);
            std::fprintf(stderr,
                         "[Engine] Continuous Batching CoW Paged KV enabled: max_batch_slots=%d, "
                         "pool=%d pages (%d tok shared, up to %d tok/slot)\n",
                         max_batch_slots_, kv_.num_pages, kv_.max_tokens, slot_kv_cap_);
        } else {
            slot_kv_cap_ = pages_per_slot * QsaPagedKvCache::PAGE_SIZE;
            std::fprintf(stderr,
                         "[Engine] Continuous Batching enabled (static slices): max_batch_slots=%d, slot_kv_cap=%d tok/slot (total KV=%d tok)\n",
                         max_batch_slots_, slot_kv_cap_, kv_.max_tokens);
        }
    } else {
        slot_kv_cap_ = kv_.max_tokens;
    }
    if (tier2_kv_.enabled) {
        tier2_kv_.vram_token_cap = kv_.max_tokens;
    }
    arena_.freeze(); // ZERO runtime cudaMalloc guaranteed from here on!

    reset_state();
    initialized_ = true;

    // Pre-capture hot decode graphs (M=1 and active verify M) at startup so Request #1
    // does not pay cold graph-capture latency (~1.5-1.8s on HIP) during its first decode!
    if (use_m1_cuda_graph_ && host_dma_.has_disjoint_heads()) {
        for (int s = 0; s < 2; ++s) {
            for (int sp = 0; sp < 2; ++sp) {
                capture_m1_graph(s, sp);
            }
        }
        if (dfly2_.loaded) {
            const int ver_m = std::max(2, std::min(cfg_.dfly2_draft_k + 1, 6));
            const int dk = ver_m - 1;
            for (int s = 0; s < 2; ++s) {
                for (int sp = 0; sp < 2; ++sp) {
                    capture_verify_graph(s, ver_m, sp);
                    if (ver_m != 3) capture_verify_graph(s, 3, sp);
                }
            }
            if (graph_dfly2_exec_[dk] == nullptr) {
                cudaGraph_t g = nullptr;
                HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
                launch_dfly2_draft_k_gpu(
                    dfly2_, d_last_mixed_, d_embed_mapped_, kv_, d_dfly_pkt_,
                    dk, d_spec_draft_, d_dfly_probs_sub_, d_work_scratch_, stream_compute_,
                    tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &g));
                HF_CUDA_CHECK(cudaGraphInstantiate(&graph_dfly2_exec_[dk], g, nullptr, nullptr, 0));
                HF_CUDA_CHECK(cudaGraphDestroy(g));
            }
        }
        if (dflash2_.loaded()) {
            static const int tree_max_m_init = []() {
                const char* en = std::getenv("HF_DFLASH2_TREE");
                if (en && std::atoi(en) == 0) return 8;
                const char* s = std::getenv("HF_DFLASH2_TREE_MAX_M");
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
                int v = s ? std::atoi(s) : 10;
                return std::max(8, std::min(v, DualSlotRecurrentState::MAX_VERIFY_TOK));
#else
                return 8;
#endif
            }();
            const int ver_m = std::max(2, std::min(cfg_.dfly2_draft_k + 1, 8));
            const int precap_m = std::max(ver_m, tree_max_m_init);
            for (int s = 0; s < 2; ++s) {
                for (int sp = 0; sp < 2; ++sp) {
                    for (int m = 2; m <= precap_m; ++m) {
                        capture_verify_graph(s, m, sp);
                    }
                }
            }
        }
        // Issue #29: pre-capture bucketed verify widths + graph-captured K-step MTP draft chains
        // at startup so Request #1 hits 100% steady-state graph replay with zero cold capture spikes.
        if (weights_.mtp.loaded) {
            constexpr int kMtpVerifyBuckets[] = {2, 3, 4, 5, 6, 7, 8};
            for (int s = 0; s < 2; ++s) {
                for (int sp = 0; sp < 2; ++sp) {
                    for (int m : kMtpVerifyBuckets) {
                        capture_verify_graph(s, m, sp);
                    }
                }
            }
            if (mtp_graph_enabled() && d_embed_mapped_ != nullptr && !weights_.mtp_nanospec.valid()) {
                for (int k = 1; k <= 3; ++k) {
                    for (int sp = 0; sp < 2; ++sp) {
                        capture_mtp_graph(k, sp);
                    }
                }
            }
        } else if (cfg_.ngram_draft) {
            for (int s = 0; s < 2; ++s) {
                for (int sp = 0; sp < 2; ++sp) {
                    for (int m = 2; m <= 4; ++m) {
                        capture_verify_graph(s, m, sp);
                    }
                }
            }
        }
    }
    init_evict_planner();
}

void HyperFoldEngine::init_evict_planner() {
    evict_planner_.reset_cost_curve();
    if (!mtp_evict_enabled_) return;
    profile_evict_costs();
}

void HyperFoldEngine::profile_evict_costs() {
    // Best-effort startup micro-profiler: a failed measurement must never block
    // startup, it only leaves the linear default curve in place.
    bool ok = false;
    int prof_max_k = 0;
    float measured[EvictPlanner::MAX_K + 1] = {};

    const bool graphs_ready =
        initialized_ && weights_.mtp.loaded && kv_.seq_len == 0 && mtp_kv_.seq_len == 0 &&
        h_ver_pkt_ != nullptr && d_ver_pkt_ != nullptr && host_dma_.has_disjoint_heads();
    if (graphs_ready) {
        prof_max_k = std::min(EvictPlanner::MAX_K, DualSlotRecurrentState::MAX_VERIFY_TOK - 1);
        for (int k = 1; k <= prof_max_k; ++k) {
            if (graph_ver_exec_[state_.committed][k + 1][0] == nullptr) {
                prof_max_k = 0; // graph capture off/incomplete -> default curve
                break;
            }
        }
    }

    if (prof_max_k > 0) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
        try {
            HF_CUDA_CHECK(cudaEventCreate(&ev0));
            HF_CUDA_CHECK(cudaEventCreate(&ev1));
            HF_CUDA_CHECK(cudaEventCreate(&ev2));

            // Seed the static verify packet exactly like forward_verify_speculative()
            // does on a clean session: past_len 0, no branch. The verify graph reads
            // the COMMITTED state and writes only the WORKING state + replay buffers,
            // so reset_state() fully undoes a replay.
            const int64_t hist[3] = {state_.ple_last_ids[0], state_.ple_last_ids[1], 0};
            for (int i = 0; i <= prof_max_k; ++i) {
                host_dma_.pack_m1_token_host(
                    hist,
                    h_ver_pkt_->embed + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                    h_ver_pkt_->ngram_rows +
                        static_cast<size_t>(i) * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS);
            }
            h_ver_pkt_->past_len = 0;
            h_ver_pkt_->branch_b_idx = 0;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ver_pkt_, h_ver_pkt_, sizeof(VerifyInputPacket),
                                         cudaMemcpyHostToDevice, stream_compute_));

            // Zero the FP32 stream buffers so the timing never runs on
            // uninitialised (possibly denormal/NaN) arena contents.
            HF_CUDA_CHECK(cudaMemsetAsync(d_prev_streams_, 0,
                                         sizeof(float) * ModelConfig::HC_FLAT_DIM, stream_compute_));
            HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_streams_a_, 0,
                                         sizeof(float) * ModelConfig::HC_FLAT_DIM, stream_compute_));
            HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_streams_b_, 0,
                                         sizeof(float) * ModelConfig::HC_FLAT_DIM, stream_compute_));

            // Warm both paths once so first-launch module/entry overhead is not
            // attributed to k=1, then drop the dirty state again.
            launch_mtp_single_step(d_prev_streams_, 0, 0, weights_, host_dma_, mtp_kv_, d_mtp_streams_a_,
                                   d_mtp_logits_, d_work_scratch_, cublas_, stream_compute_);
            HF_CUDA_CHECK(cudaGraphLaunch(graph_ver_exec_[state_.committed][prof_max_k + 1][0], stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            reset_state();
            const SamplingParams greedy{};
            bool all_finite = true;
            for (int k = 1; k <= prof_max_k; ++k) {
                const int slot = state_.committed;
                if (graph_ver_exec_[slot][k + 1][0] == nullptr) {
                    all_finite = false;
                    break;
                }
                HF_CUDA_CHECK(cudaEventRecord(ev0, stream_compute_));
                const float* cur = d_prev_streams_;
                float* next = d_mtp_streams_a_;
                float* alt = d_mtp_streams_b_;
                int64_t tok = 0;
                for (int j = 0; j < k; ++j) {
                    launch_mtp_single_step(cur, tok, j, weights_, host_dma_, mtp_kv_, next, d_mtp_logits_,
                                           d_work_scratch_, cublas_, stream_compute_);
                    launch_sample_single_248k(d_mtp_logits_, greedy, 0, d_work_scratch_, d_argmax_out_,
                                              stream_compute_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out_, sizeof(int64_t),
                                                 cudaMemcpyDeviceToHost, stream_compute_));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                    cur = next;
                    std::swap(next, alt);
                }
                HF_CUDA_CHECK(cudaEventRecord(ev1, stream_compute_));
                HF_CUDA_CHECK(cudaGraphLaunch(graph_ver_exec_[slot][k + 1][0], stream_compute_));
                HF_CUDA_CHECK(cudaEventRecord(ev2, stream_compute_));
                HF_CUDA_CHECK(cudaEventSynchronize(ev2));
                float draft_ms = 0.0f, verify_ms = 0.0f;
                HF_CUDA_CHECK(cudaEventElapsedTime(&draft_ms, ev0, ev1));
                HF_CUDA_CHECK(cudaEventElapsedTime(&verify_ms, ev1, ev2));
                measured[k] = draft_ms + verify_ms;
                if (!(std::isfinite(measured[k]) && measured[k] > 0.0f)) all_finite = false;
                // The draft advanced the MTP KV cursor and both paths dirtied
                // working state: start the next k from a pristine session.
                reset_state();
            }
            ok = all_finite;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[EVICT] startup profiling failed (%s); using default cost curve\n", e.what());
            ok = false;
        }
        if (ev0) (void)cudaEventDestroy(ev0);
        if (ev1) (void)cudaEventDestroy(ev1);
        if (ev2) (void)cudaEventDestroy(ev2);
        reset_state(); // leave a pristine session even when profiling failed
    }

    if (ok) {
        for (int k = 1; k <= prof_max_k; ++k) {
            if (k > 1) measured[k] = std::max(measured[k], measured[k - 1]); // noise clamp
            evict_planner_.set_cost(k, measured[k]);
        }
        // Extrapolate k > prof_max_k from the last measured slope so a longer
        // draft never looks cheaper than a shorter one.
        float slope = EvictPlanner::default_cost(1);
        if (prof_max_k >= 2) slope = std::max(slope, measured[prof_max_k] - measured[prof_max_k - 1]);
        for (int k = prof_max_k + 1; k <= EvictPlanner::MAX_K; ++k) {
            evict_planner_.set_cost(k, measured[prof_max_k] + slope * static_cast<float>(k - prof_max_k));
        }
    }

    std::fprintf(stderr, "[EVICT] profiled C(k):");
    for (int k = 1; k <= EvictPlanner::MAX_K; ++k) {
        std::fprintf(stderr, " k=%d:%.3f", k, evict_planner_.cost(k));
    }
    std::fprintf(stderr, " ms%s\n", ok ? "" : " (defaults)");
}

void HyperFoldEngine::destroy_m1_graphs() {
    for (int s = 0; s < 2; ++s) {
        for (int sp = 0; sp < 2; ++sp) {
            if (graph_m1_exec_[s][sp]) {
                cudaGraphExecDestroy(graph_m1_exec_[s][sp]);
                graph_m1_exec_[s][sp] = nullptr;
            }
        }
    }
    for (int k = 0; k < 6; ++k) {
        if (graph_dfly2_exec_[k]) {
            cudaGraphExecDestroy(graph_dfly2_exec_[k]);
            graph_dfly2_exec_[k] = nullptr;
        }
    }
    for (int k = 0; k < 8; ++k) {
        if (graph_df2_head_exec_[k]) {
            cudaGraphExecDestroy(graph_df2_head_exec_[k]);
            graph_df2_head_exec_[k] = nullptr;
        }
    }
    for (int k = 0; k <= MtpGraphPacket::MAX_DRAFT_STEPS; ++k) {
        for (int sp = 0; sp < 2; ++sp) {
            if (graph_mtp_exec_[k][sp]) {
                cudaGraphExecDestroy(graph_mtp_exec_[k][sp]);
                graph_mtp_exec_[k][sp] = nullptr;
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        for (int m = 0; m <= DualSlotRecurrentState::MAX_VERIFY_TOK; ++m) {
            for (int sp = 0; sp < 2; ++sp) {
                if (graph_ver_exec_[s][m][sp]) {
                    cudaGraphExecDestroy(graph_ver_exec_[s][m][sp]);
                    graph_ver_exec_[s][m][sp] = nullptr;
                }
            }
        }
    }
    for (int b = 0; b <= MAX_BATCH_SLOTS; ++b) {
        for (int sp = 0; sp < 2; ++sp) {
            if (graph_batch_exec_[b][sp]) {
                cudaGraphExecDestroy(graph_batch_exec_[b][sp]);
                graph_batch_exec_[b][sp] = nullptr;
            }
        }
    }
}

void HyperFoldEngine::capture_batch_graph(int B, int is_sparse) {
    if (B < 1 || B > MAX_BATCH_SLOTS || graph_batch_exec_[B][is_sparse] != nullptr) return;

    if (use_moe_cache_) moe_cache_.sync_all(stream_compute_);
    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));

    launch_expand_streams_bf16_to_f32(d_batch_pkt_->embed, d_streams_, B, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    QsaBatchDesc qsa_bd{};
    qsa_bd.d_past_len        = d_batch_pkt_->past_len;
    qsa_bd.d_kv_base         = d_batch_pkt_->kv_base;
    qsa_bd.d_idx_raw_ptrs    = d_batch_pkt_->idx_raw_ptrs;
    qsa_bd.slot_kv_cap       = slot_kv_cap_;
    qsa_bd.d_slot_ids        = d_batch_pkt_->slot_ids;
    qsa_bd.d_page_table_ptrs = cow_enabled_ ? d_batch_pkt_->page_table_ptrs : nullptr;
    qsa_bd.max_pages         = cow_max_pages_;

    const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, B, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_batch_pkt_->ngram_rows, d_ver_heads_, d_ver_inv_, B * ModelConfig::PLE_NUM_HEADS,
                state_, /*speculative_verify=*/false,
                d_work_scratch_, cublas_, B, stream_compute_,
                /*reset_per_64=*/false, 0xFFFFFFFFu, nullptr,
                d_batch_pkt_->ple_conv_ptrs);
            if (use_fp8) {
                launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, B, stream_compute_);
            }
        }

        const auto& lw = weights_.layers[l];
        const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);
        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, B, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, B, stream_compute_);
        }

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, B, stream_compute_,
                nullptr, /*force_sparse_graph=*/(is_sparse != 0),
                nullptr, /*speculative_verify=*/false, nullptr, nullptr, nullptr,
                &qsa_bd, 0, nullptr);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/false,
                d_sublayer_y_, d_work_scratch_, cublas_, B, stream_compute_,
                stream_aux_, ev_fork_, ev_join_,
                /*photon_gate=*/nullptr, /*reset_per_64=*/false, 0xFFFFFFFFu,
                /*s_anchor_layer_f16=*/nullptr, nullptr,
                d_batch_pkt_->gdn_state_ptrs, d_batch_pkt_->gdn_conv_ptrs);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, B, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, B, stream_compute_);
        }
        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, B, /*use_aux=*/true);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    if (use_fp8) {
        launch_gated_residual_mix_fp8(
            d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, B, stream_compute_);
    } else {
        launch_gated_residual_mix(
            d_streams_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, B, stream_compute_);
    }
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, B, stream_compute_);

    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    HF_CUDA_CHECK(cudaGraphInstantiate(&graph_batch_exec_[B][is_sparse], graph, nullptr, nullptr, 0));
    HF_CUDA_CHECK(cudaGraphDestroy(graph));
}

void HyperFoldEngine::capture_verify_graph(int slot, int M, int is_sparse) {
    if (graph_ver_exec_[slot][M][is_sparse] != nullptr) return;
    const int saved_committed = state_.committed;
    const int saved_working   = state_.working;
    state_.committed = slot;
    state_.working   = 1 - slot;

    if (use_moe_cache_) moe_cache_.sync_all(stream_compute_);
    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));

    launch_expand_streams_bf16_to_f32(d_ver_pkt_->embed, d_streams_, M, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ver_pkt_->ngram_rows, d_ver_heads_, d_ver_inv_, M * ModelConfig::PLE_NUM_HEADS,
                state_, /*speculative_verify=*/true,
                d_work_scratch_, cublas_, M, stream_compute_,
                /*reset_per_64=*/false, 0xFFFFFFFFu, &d_ver_pkt_->branch_b_idx);
            if (use_fp8) {
                launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, M, stream_compute_);
            }
        }

        const auto& lw = weights_.layers[l];
        const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);
        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        }

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                &d_ver_pkt_->past_len, /*force_sparse_graph=*/(is_sparse != 0),
                nullptr, /*speculative_verify=*/true, nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr,
                &d_ver_pkt_->branch_b_idx);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/true,
                d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_,
                stream_aux_, ev_fork_, ev_join_,
                /*photon_gate=*/nullptr, /*reset_per_64=*/false, 0xFFFFFFFFu,
                /*s_anchor_layer_f16=*/nullptr, &d_ver_pkt_->branch_b_idx);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        }
        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M, /*use_aux=*/true);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
        if (dflash2_.loaded()) {
            const int tap_slot = dflash2_.tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                if (layer_fp8) {
                    launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, M, stream_compute_);
                }
                dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, M, stream_compute_);
            }
        }
    }

    if (use_fp8) {
        launch_gated_residual_mix_fp8(
            d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
        launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_verify_streams_, M, stream_compute_);
    } else {
        launch_gated_residual_mix(
            d_streams_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_verify_streams_, d_streams_,
                                      static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream_compute_));
    }
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, M, stream_compute_);

    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    cudaError_t irc = cudaGraphInstantiate(&graph_ver_exec_[slot][M][is_sparse], graph, nullptr, nullptr, 0);
    HF_CUDA_CHECK(cudaGraphDestroy(graph));
    if (irc == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        graph_ver_exec_[slot][M][is_sparse] = nullptr;
    } else {
        HF_CUDA_CHECK(irc);
    }

    state_.committed = saved_committed;
    state_.working   = saved_working;
}

void HyperFoldEngine::capture_m1_graph(int slot, int is_sparse) {
    if (graph_m1_exec_[slot][is_sparse] != nullptr) return;
    const int saved_committed = state_.committed;
    state_.committed = slot;

    if (use_moe_cache_) moe_cache_.sync_all(stream_compute_);
    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));

    // Full 40-layer M=1 decode graph reading d_m1_packet_ (embed, ngram_rows, past_len)!
    launch_expand_streams_bf16_to_f32(d_m1_packet_->embed, d_streams_, 1, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, 1, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_m1_packet_->ngram_rows, d_m1_seq16_, d_m1_seq16_, ModelConfig::PLE_NUM_HEADS,
                state_, /*speculative_verify=*/false,
                d_work_scratch_, cublas_, 1, stream_compute_);
            if (use_fp8) {
                launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, 1, stream_compute_);
            }
        }

        const auto& lw = weights_.layers[l];
        const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);
        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);
        }

        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, 1, stream_compute_,
                &d_m1_packet_->past_len, /*force_sparse_graph=*/(is_sparse != 0),
                nullptr, false, nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/false,
                d_sublayer_y_, d_work_scratch_, cublas_, 1, stream_compute_,
                stream_aux_, ev_fork_, ev_join_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, 1, stream_compute_);
        }

        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, 1, /*use_aux=*/true);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
        if (dflash2_.loaded()) {
            const int tap_slot = dflash2_.tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                if (layer_fp8) {
                    launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, 1, stream_compute_);
                }
                dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, 1, stream_compute_);
            }
        }
    }

    if (use_fp8) {
        launch_gated_residual_mix_fp8(
            d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, 1, stream_compute_);
    } else {
        launch_gated_residual_mix(
            d_streams_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, 1, stream_compute_);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_, d_mixed_,
                                  ModelConfig::HIDDEN_SIZE * sizeof(half),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
    launch_fast_argmax_vocab(d_logits_, d_work_scratch_, d_argmax_out_, ModelConfig::VOCAB_SIZE, stream_compute_);

    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    HF_CUDA_CHECK(cudaGraphInstantiate(&graph_m1_exec_[slot][is_sparse], graph, nullptr, nullptr, 0));
    HF_CUDA_CHECK(cudaGraphDestroy(graph));

    state_.committed = saved_committed;
}

void HyperFoldEngine::run_moe_layer(
    int layer_id, const half* x, const MoEWeights& moe, float* out_f32,
    void* scratch, int M, bool use_aux
) {
    if (use_moe_cache_) {
        launch_moe_forward_cached(
            layer_id, moe_cache_, x, moe, out_f32, scratch, M, stream_compute_,
            use_aux ? stream_aux_ : nullptr,
            use_aux ? ev_fork_ : nullptr,
            use_aux ? ev_join_ : nullptr,
            cublas_);
    } else {
        launch_moe_forward(
            x, moe, out_f32, scratch, M, stream_compute_,
            use_aux ? stream_aux_ : nullptr,
            use_aux ? ev_fork_ : nullptr,
            use_aux ? ev_join_ : nullptr,
            -1, cublas_);
    }
}

void HyperFoldEngine::capture_mtp_graph(int draft_k, int is_sparse) {
    if (draft_k < 1 || draft_k > MtpGraphPacket::MAX_DRAFT_STEPS ||
        !weights_.mtp.loaded || d_embed_mapped_ == nullptr || d_mtp_pkt_ == nullptr ||
        graph_mtp_exec_[draft_k][is_sparse] != nullptr) {
        return;
    }

    cudaGraph_t graph = nullptr;
    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
    const bool use_nanospec = weights_.mtp_nanospec.valid();
    for (int k = 0; k < draft_k; ++k) {
        const float* cur_in = (k == 0) ? d_prev_streams_
                                       : ((k & 1) ? d_mtp_streams_a_ : d_mtp_streams_b_);
        float* nxt_out = (k & 1) ? d_mtp_streams_b_ : d_mtp_streams_a_;
        launch_mtp_single_step_graphable(
            cur_in,
            &d_mtp_pkt_->draft_toks[k],
            d_embed_mapped_,
            &d_mtp_pkt_->step_pos[k],
            /*force_sparse_graph=*/(is_sparse != 0),
            weights_,
            mtp_kv_,
            nxt_out,
            use_nanospec ? nullptr : d_mtp_logits_,
            &d_mtp_pkt_->draft_toks[k + 1],
            d_work_scratch_,
            cublas_,
            stream_compute_);
    }
    HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &graph));
    cudaError_t irc = cudaGraphInstantiate(&graph_mtp_exec_[draft_k][is_sparse], graph, nullptr, nullptr, 0);
    HF_CUDA_CHECK(cudaGraphDestroy(graph));
    if (irc == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        graph_mtp_exec_[draft_k][is_sparse] = nullptr;
    } else {
        HF_CUDA_CHECK(irc);
    }
}

void HyperFoldEngine::release() {
    stop_prefetch_async();
    destroy_m1_graphs();
    if (use_moe_cache_) {
        if (stream_compute_) moe_cache_.sync_all(stream_compute_);
        moe_cache_.release();
        moe_host_store_.release();
        d_moe_cache_bank_ = nullptr;
        use_moe_cache_ = false;
    }
    for (int i = 0; i < M1_PKT_RING; ++i) {
        if (ev_m1_dma_[i]) { cudaEventDestroy(ev_m1_dma_[i]); ev_m1_dma_[i] = nullptr; }
    }
    if (h_dfly_pkt_) { cudaFreeHost(h_dfly_pkt_); h_dfly_pkt_ = nullptr; }
    if (h_mtp_pkt_) { cudaFreeHost(h_mtp_pkt_); h_mtp_pkt_ = nullptr; }
    if (h_ver_pkt_) { cudaFreeHost(h_ver_pkt_); h_ver_pkt_ = nullptr; }
    if (h_batch_pkt_) { cudaFreeHost(h_batch_pkt_); h_batch_pkt_ = nullptr; }
    if (ev_batch_dma_) { cudaEventDestroy(ev_batch_dma_); ev_batch_dma_ = nullptr; }
    if (h_m1_packet_) { cudaFreeHost(h_m1_packet_); h_m1_packet_ = nullptr; }
    for (int s = 0; s < MAX_BATCH_SLOTS - 1; ++s) extra_slots_[s] = {};
    max_batch_slots_ = 1;
    slot_kv_cap_ = 0;
    cow_enabled_ = false;
    cow_max_pages_ = 0;
    d_slot_page_tables_ = nullptr;
    cow_pool_.init(0, 1);
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (ev_ple_done_) { cudaEventDestroy(ev_ple_done_); ev_ple_done_ = nullptr; }
    ple_dma_in_flight_ = false;
    if (stream_aux_) { cudaStreamDestroy(stream_aux_); stream_aux_ = nullptr; }
    weights_.mtp_nanospec.destroy();
    if (stream_compute_) { cudaStreamDestroy(stream_compute_); stream_compute_ = nullptr; }
    tier2_kv_.destroy();
    prefix_ring_.spill_all_live_to_disk();
    prefix_ring_.flush_disk_spill();
    gdn_ckpt_buckets_.clear();
    gdn_ckpt_io_buf_.clear();
    host_dma_.release();
    arena_.release();
    d_photon_gdn_anchor_f16_ = nullptr;
    has_photon_gdn_anchor_   = false;
    initialized_ = false;
}

void HyperFoldEngine::set_prefetch_install_gate(std::function<void(const std::function<void()>&)> gate) {
    std::lock_guard<std::mutex> lk(prefetch_gate_mtx_);
    prefetch_install_gate_ = std::move(gate);
}

void HyperFoldEngine::stop_prefetch_async() {
    // Stop and join the background worker first so it cannot invoke
    // install_prefetched_kv_chunk() after prefetch_install_gate_ is cleared.
    cache_scout_.stop();
    {
        std::lock_guard<std::mutex> lk(prefetch_gate_mtx_);
        prefetch_install_gate_ = nullptr;
    }
}

void HyperFoldEngine::run_prefetch_gate_(const std::function<void()>& fn) {
    std::function<void(const std::function<void()>&)> gate;
    {
        std::lock_guard<std::mutex> lk(prefetch_gate_mtx_);
        gate = prefetch_install_gate_;
    }
    if (gate) gate(fn);
    else fn();
}

void HyperFoldEngine::prefetch_one_block_(const Hash128& hash, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return;
    PrefixRingCache& ring = prefix_ring_;
    if (!ring.enabled() || !ring.disk_spill().enabled()) return;

    // Check whether the block is already resident in the RAM ring (under the install gate, no disk I/O).
    bool resident = false;
    run_prefetch_gate_([&]() {
        if (stop.load(std::memory_order_acquire)) return;
        resident = ring.has_resident_kv(hash);
    });
    if (resident || stop.load(std::memory_order_acquire)) return;

    PrefixDiskSpill::KvDiskMeta meta{};
    if (!ring.disk_spill().has_kv(hash, &meta)) return;
    if (stop.load(std::memory_order_acquire)) return;

    // Disk read happens WITHOUT any inference lock.
    std::vector<uint8_t> payload(ring.kv_chunk_bytes());
    if (!ring.disk_spill().read_kv(hash, payload.data(), payload.size(), &meta)) return;
    if (stop.load(std::memory_order_acquire)) return;

    // Install into the host RAM ring under the brief install gate (no disk I/O inside).
    run_prefetch_gate_([&]() {
        if (stop.load(std::memory_order_acquire)) return;
        ring.install_prefetched_kv_chunk(hash, payload.data(), meta);
    });
}

size_t HyperFoldEngine::prefetch_prefix_async(
    const std::vector<int64_t>& prompt_tokens,
    int pinned_prefix,
    Hash128 tenant_salt
) {
    if (!cache_scout_env_enabled()) return 0;
    if (!prefix_ring_.enabled() || !prefix_ring_.disk_spill().enabled()) return 0;
    const int total_len = static_cast<int>(prompt_tokens.size());
    if (total_len <= PrefixRingCache::BLOCK_TOKENS) return 0;
    const int num_blocks = (total_len - 1) / PrefixRingCache::BLOCK_TOKENS;
    std::vector<Hash128> hashes;
    hashes.reserve(static_cast<size_t>(num_blocks));
    Hash128 h{};
    for (int i = 0; i < num_blocks; ++i) {
        const int off = i * PrefixRingCache::BLOCK_TOKENS;
        const int cur_prefix = off + PrefixRingCache::BLOCK_TOKENS;
        Hash128 eff_parent = h;
        // Match PrefixRingCache::lookup_longest_prefix KVGov boundary salting identically.
        if (!tenant_salt.is_zero() && off <= pinned_prefix && pinned_prefix < cur_prefix) {
            eff_parent.hi ^= tenant_salt.hi;
            eff_parent.lo ^= tenant_salt.lo;
        }
        h = blake3_128_chain(eff_parent, prompt_tokens.data() + static_cast<size_t>(off),
                             PrefixRingCache::BLOCK_TOKENS);
        hashes.push_back(h);
    }
    const size_t accepted = cache_scout_.enqueue_blocks(hashes);
    if (accepted == 0 && cache_scout_.in_flight_count() == 0) return 0;
    return static_cast<size_t>(num_blocks) * static_cast<size_t>(PrefixRingCache::BLOCK_TOKENS);
}

void HyperFoldEngine::disarm_lazy_photon() {
    lazy_active_        = false;
    lazy_comp_start_    = 0;
    lazy_comp_end_      = 0;
    lazy_decode_steps_  = 0;
    lazy_triggers_used_ = 0;
    if (kv_.d_lazy_max_blk != nullptr && stream_compute_ != nullptr) {
        HF_CUDA_CHECK(cudaMemsetAsync(kv_.d_lazy_max_blk, 0, sizeof(int32_t), stream_compute_));
    }
}

// Re-arm LazyPHOTON over the compressed range a restored leaf was written with, so a
// cache-hit turn keeps the decode-time exact KV materialization the cold turn had.
// The entry was written before the cold prefill refined any span, so nothing inside
// [comp_start, comp_end) is exact after the restore.
// Re-arm LazyPHOTON over a compressed range [comp_start, comp_end) in front of the current
// prefix, with `tiles` already exact. The mask starts with the range un-exact and the
// island builder marks the tiles; `replay_spans` then runs the span refresh itself.
void HyperFoldEngine::arm_lazy_photon(
    const int64_t* tokens, int total_M, int comp_start, int comp_end,
    const std::vector<int>& tiles, bool replay_spans
) {
    if (kv_.d_exact_blk_mask == nullptr || kv_.d_unexact_blk_hits == nullptr || kv_.d_lazy_max_blk == nullptr) return;
    if (comp_end <= comp_start || (comp_start % 4) != 0 || (comp_end % 4) != 0) return;
    const int blk_lo = comp_start / 4;
    const int blk_hi = comp_end / 4;
    const int total_blks = (total_M + 3) / 4;
    if (blk_hi > total_blks || blk_hi > kv_.max_blocks) return;

    lazy_prompt_tokens_.assign(tokens, tokens + total_M);
    lazy_comp_start_    = comp_start;
    lazy_comp_end_      = comp_end;
    lazy_decode_steps_  = 0;
    lazy_triggers_used_ = 0;
    lazy_active_        = true;

    const int mask_len = std::min(kv_.max_blocks, total_blks);
    lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
    for (int b = blk_lo; b < blk_hi; ++b) lazy_exact_blk_mask_[b] = 0u;

    const int n_tiles = (comp_end - comp_start) / 48;
    lazy_exact_tiles_.clear();
    for (int t : tiles) {
        if (t >= 0 && t < n_tiles) lazy_exact_tiles_.push_back(t);
    }
    std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
    lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());

    std::vector<int32_t>  replay_starts;
    std::vector<uint32_t> replay_is_head;
    if (!lazy_exact_tiles_.empty()) {
        const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
        build_seeded_islands_from_tiles(
            lazy_exact_tiles_, comp_start, comp_end - comp_start, max_spans_batch,
            replay_starts, replay_is_head, &lazy_exact_blk_mask_);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
        static_cast<size_t>(mask_len) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(
        kv_.d_unexact_blk_hits + blk_lo, 0, static_cast<size_t>(blk_hi - blk_lo) * sizeof(uint32_t), stream_compute_));
    const int32_t max_b = blk_hi;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));

    if (replay_spans && !replay_starts.empty()) {
        refresh_compressed_spans_exact(
            lazy_prompt_tokens_.data(), replay_starts.data(), replay_is_head.data(),
            static_cast<int>(replay_starts.size()), 16);
    }
}

// A ring leaf was packed either with per-chunk exact_mask write-back (PHOTON-DSA v2+ / warm
// write-back, kv_has_exact_mask == true -> zero span replay!) or before Stage 3b ran (legacy).
void HyperFoldEngine::arm_lazy_photon_from_leaf(
    const int64_t* tokens, int total_M, const PrefixRingCache::LeafInfo& leaf,
    const std::vector<uint8_t>* restored_exact_mask
) {
    if (leaf.kv_has_exact_mask && restored_exact_mask != nullptr && !restored_exact_mask->empty() &&
        kv_.d_exact_blk_mask != nullptr && kv_.d_unexact_blk_hits != nullptr && kv_.d_lazy_max_blk != nullptr &&
        leaf.comp_end > leaf.comp_start && (leaf.comp_start % 4) == 0 && (leaf.comp_end % 4) == 0) {
        const int blk_lo = leaf.comp_start / 4;
        const int blk_hi = leaf.comp_end / 4;
        const int total_blks = (total_M + 3) / 4;
        if (blk_hi <= total_blks && blk_hi <= kv_.max_blocks) {
            lazy_prompt_tokens_.assign(tokens, tokens + total_M);
            lazy_comp_start_    = leaf.comp_start;
            lazy_comp_end_      = leaf.comp_end;
            lazy_decode_steps_  = 0;
            lazy_triggers_used_ = 0;
            lazy_active_        = true;

            const int mask_len = std::min(kv_.max_blocks, total_blks);
            lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
            const size_t copy_n = std::min(lazy_exact_blk_mask_.size(), restored_exact_mask->size());
            std::memcpy(lazy_exact_blk_mask_.data(), restored_exact_mask->data(), copy_n);

            // Reconstruct exact 48-token tile list directly from the per-chunk exact_mask
            // (no MAX_LEAF_TILES = 256 cap; works cleanly at 200K-400K!).
            lazy_exact_tiles_.clear();
            const int n_tiles = (leaf.comp_end - leaf.comp_start) / 48;
            for (int t = 0; t < n_tiles; ++t) {
                const int b0 = blk_lo + t * 12;
                if (b0 + 12 > mask_len) break;
                bool all_exact = true;
                for (int j = 0; j < 12; ++j) {
                    if (lazy_exact_blk_mask_[static_cast<size_t>(b0 + j)] == 0u) {
                        all_exact = false;
                        break;
                    }
                }
                if (all_exact) lazy_exact_tiles_.push_back(t);
            }

            HF_CUDA_CHECK(cudaMemcpyAsync(
                kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
                static_cast<size_t>(mask_len) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemsetAsync(
                kv_.d_unexact_blk_hits + blk_lo, 0,
                static_cast<size_t>(blk_hi - blk_lo) * sizeof(uint32_t), stream_compute_));
            const int32_t max_b = blk_hi;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
            return;
        }
    }
    const int n = std::min(leaf.n_tiles, PrefixRingCache::MAX_LEAF_TILES);
    const std::vector<int> tiles(leaf.tiles, leaf.tiles + n);
    arm_lazy_photon(tokens, total_M, leaf.comp_start, leaf.comp_end, tiles, /*replay_spans=*/true);
}

void HyperFoldEngine::writeback_dirty_photon_chunks(
    const int64_t* full_tokens, const int32_t* span_starts_64, int num_spans
) {
    if (!prefix_ring_.enabled() || !full_tokens || !span_starts_64 || num_spans <= 0) return;
    if (lazy_exact_blk_mask_.empty()) return;

    // Collect unique 2,048-token chunk indices touched by [start .. start + 64)
    std::vector<int> dirty_chunks;
    dirty_chunks.reserve(static_cast<size_t>(num_spans));
    for (int i = 0; i < num_spans; ++i) {
        const int s0 = span_starts_64[i];
        const int s1 = s0 + 63;
        if (s0 < 0) continue;
        const int c0 = s0 / PrefixRingCache::BLOCK_TOKENS;
        const int c1 = s1 / PrefixRingCache::BLOCK_TOKENS;
        dirty_chunks.push_back(c0);
        if (c1 != c0) dirty_chunks.push_back(c1);
    }
    if (dirty_chunks.empty()) return;
    std::sort(dirty_chunks.begin(), dirty_chunks.end());
    dirty_chunks.erase(std::unique(dirty_chunks.begin(), dirty_chunks.end()), dirty_chunks.end());

    const int max_chunk = dirty_chunks.back();
    const int max_tok_needed = (max_chunk + 1) * PrefixRingCache::BLOCK_TOKENS;
    if (max_tok_needed > kv_.seq_len ||
        static_cast<size_t>(max_tok_needed / 4) > lazy_exact_blk_mask_.size()) {
        return;
    }

    // Walk KVGov-salted BLAKE3 chain up to max_chunk and write back only dirty chunks (~0.9 ms/chunk)
    Hash128 h{};
    size_t di = 0;
    for (int c = 0; c <= max_chunk && di < dirty_chunks.size(); ++c) {
        const int blk_start = c * PrefixRingCache::BLOCK_TOKENS;
        const int blk_end   = (c + 1) * PrefixRingCache::BLOCK_TOKENS;
        h = kvgov_chain_block(h, full_tokens + blk_start, blk_start, blk_end,
                              lazy_pinned_prefix_, lazy_tenant_salt_);
        if (c == dirty_chunks[di]) {
            const int prefix_len = blk_end;
            const uint8_t* mask_slice = lazy_exact_blk_mask_.data() +
                                        static_cast<size_t>(c) * PrefixRingCache::BLOCK_IDX_BLKS;
            prefix_ring_.update_kv_chunk_exact(h, prefix_len, kv_, mask_slice, d_work_scratch_, stream_compute_,
                                               tier2_kv_.enabled ? &tier2_kv_ : nullptr);
            ++di;
        }
    }
}

Hash128 HyperFoldEngine::compute_gdn_ckpt_root(const int64_t* full_tokens, int n_tokens, Hash128 tenant_salt) {
    if (!full_tokens || n_tokens <= 0) return Hash128{};
    const int n = std::min(n_tokens, PrefixRingCache::BLOCK_TOKENS);
    return blake3_128_chain(tenant_salt, full_tokens, n);
}

HyperFoldEngine::GdnCkptBucket* HyperFoldEngine::find_gdn_ckpt_bucket(Hash128 root) {
    if (root.is_zero()) return nullptr;
    for (auto& b : gdn_ckpt_buckets_) {
        if (b.root == root) {
            b.epoch = ++gdn_ckpt_epoch_;
            return &b;
        }
    }
    return nullptr;
}

HyperFoldEngine::GdnCkptBucket& HyperFoldEngine::reset_gdn_ckpt_bucket(Hash128 root) {
    for (auto& b : gdn_ckpt_buckets_) {
        if (b.root == root) {
            b.items.clear();
            b.epoch = ++gdn_ckpt_epoch_;
            if (prefix_ring_.disk_spill().enabled()) {
                prefix_ring_.disk_spill().prune_gdn_ckpts_for_prefix(root);
            }
            return b;
        }
    }
    // Bound bucket count: up to 8 when spilled to NVMe (0 heap RAM), max 2 when in-RAM only.
    const size_t max_buckets = prefix_ring_.disk_spill().enabled() ? 8u : 2u;
    if (gdn_ckpt_buckets_.size() >= max_buckets) {
        size_t victim = 0;
        for (size_t i = 1; i < gdn_ckpt_buckets_.size(); ++i) {
            if (gdn_ckpt_buckets_[i].epoch < gdn_ckpt_buckets_[victim].epoch) victim = i;
        }
        if (prefix_ring_.disk_spill().enabled()) {
            prefix_ring_.disk_spill().prune_gdn_ckpts_for_prefix(gdn_ckpt_buckets_[victim].root);
        }
        gdn_ckpt_buckets_[victim].root = root;
        gdn_ckpt_buckets_[victim].epoch = ++gdn_ckpt_epoch_;
        gdn_ckpt_buckets_[victim].items.clear();
        return gdn_ckpt_buckets_[victim];
    }
    GdnCkptBucket nb;
    nb.root = root;
    nb.epoch = ++gdn_ckpt_epoch_;
    gdn_ckpt_buckets_.push_back(std::move(nb));
    return gdn_ckpt_buckets_.back();
}

// Resolve the GDN anchor a span refresh seeds every 64-token chunk from: the recurrent
// state right after the exact front, at token comp_start. Must run before the leaf is
// restored, on the fresh state this request started with.
void HyperFoldEngine::resolve_photon_anchor(const int64_t* tokens, int comp_start,
                                            int pinned_prefix, Hash128 tenant_salt) {
    has_photon_gdn_anchor_ = false;
    if (d_photon_gdn_anchor_f16_ == nullptr || comp_start <= 0) return;
    const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    auto convert = [&](const float* src) {
        trace_f32_to_f16_kernel<<<static_cast<unsigned int>((anchor_elems + 255) / 256), 256, 0, stream_compute_>>>(
            src, d_photon_gdn_anchor_f16_, anchor_elems);
    };
    bool resolved = false;
    // Stage 0 stored that state as the full imprint of boundary comp_start whenever the
    // front anchor is block-aligned: reuse it while the imprint is live.
    Hash128 anchor_hash{};
    if ((comp_start % PrefixRingCache::BLOCK_TOKENS) == 0) {
        for (int b = PrefixRingCache::BLOCK_TOKENS; b <= comp_start; b += PrefixRingCache::BLOCK_TOKENS) {
            const int blk_start = b - PrefixRingCache::BLOCK_TOKENS;
            anchor_hash = kvgov_chain_block(anchor_hash, tokens + blk_start, blk_start, b, pinned_prefix, tenant_salt);
        }
    }
    if ((comp_start % PrefixRingCache::BLOCK_TOKENS) == 0 &&
        prefix_ring_.copy_gdn_state(anchor_hash, state_.gdn_state[state_.working], stream_compute_)) {
        convert(state_.gdn_state[state_.working]);
        resolved = true;
    } else if (comp_start <= kMaxFrontRebuild) {
        // Otherwise run the exact front again. Its KV is what the cold prefill wrote for
        // those positions, and the restore that follows overwrites the recurrent state.
        // A larger front is not worth re-running: the refresh then seeds from zero.
        forward_tokens(tokens, comp_start, /*compute_logits=*/false, nullptr);
        convert(state_.gdn_state[state_.committed]);
        resolved = true;
    }
    if (resolved) {
        // restore_prefix() blasts the leaf's state in on the DMA stream and only orders
        // the compute stream behind it; it relies on reset_state() having left that
        // stream quiet. Whatever this function enqueued reads and writes the same
        // buffers and work scratch, so it has to be finished first.
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        has_photon_gdn_anchor_ = true;
    }
}

void HyperFoldEngine::reset_state(bool skip_state_reset) {
    disarm_lazy_photon();
    has_photon_gdn_anchor_ = false;
    recent_tokens_.clear();
    session_prompt_.clear();
    session_tenant_salt_ = Hash128{};
    ckpt_sys_.len = ckpt_last_.len = 0;
    invalidate_live_cursor();
    if (kv_.d_blk_sel_hits != nullptr && kv_.seq_len >= PrefixRingCache::BLOCK_TOKENS) {
        prefix_ring_.update_vram_chain_sel_hits(kv_.d_blk_sel_hits, kv_.seq_len, stream_compute_);
    }
    prefix_ring_.invalidate_vram_tracking(kv_.seq_len);
    if (kv_.d_blk_sel_hits != nullptr && kv_.seq_len > 0) {
        const size_t n_blks = std::min<size_t>(kv_.max_blocks, static_cast<size_t>((kv_.seq_len + 3) >> 2) + 1);
        HF_CUDA_CHECK(cudaMemsetAsync(kv_.d_blk_sel_hits, 0, n_blks * sizeof(uint32_t), stream_compute_));
    }
    if (kv_.tok_attn_bias != nullptr && kv_.has_compacted_bias) {
        HF_CUDA_CHECK(cudaMemsetAsync(kv_.tok_attn_bias, 0,
                                      10ULL * static_cast<size_t>(kv_.max_tokens) * QsaPagedKvCache::KV_HEADS * sizeof(half),
                                      stream_compute_));
    }
    if (!skip_state_reset) {
        state_.reset(stream_compute_);
    } else {
        state_.committed = 0;
        state_.working = 1;
    }
    kv_.reset();
    if (cow_enabled_) cow_pool_.release_slot(0);
    mtp_kv_.reset();
    mtp_kv_.reset_ring(stream_compute_);
    dflash2_.reset();
    tier2_kv_.reset_cache(stream_compute_);
    if (!skip_state_reset || tier2_kv_.enabled) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    }
    ple_dma_in_flight_ = false;
}

void HyperFoldEngine::invalidate_live_cursor() {
    live_cursor_valid_ = false;
    live_chain_hash_ = Hash128{};
    live_chain_base_ = 0;
    live_tail_toks_.clear();
    live_pending_boundaries_.clear();
}

void HyperFoldEngine::seed_live_cursor(const Hash128& chain_hash, int chain_base,
                                       const int64_t* tail_toks, int tail_count) {
    live_chain_hash_ = chain_hash;
    live_chain_base_ = chain_base;
    live_cursor_valid_ = true;
    live_tail_toks_.clear();
    live_pending_boundaries_.clear();
    if (tail_toks != nullptr && tail_count > 0) {
        live_tail_toks_.assign(tail_toks, tail_toks + tail_count);
    }
}

void HyperFoldEngine::advance_live_cursor(const int64_t* toks, int n) {
    if (!live_cursor_valid_ || toks == nullptr || n <= 0) return;
    live_tail_toks_.insert(live_tail_toks_.end(), toks, toks + n);
    while (static_cast<int>(live_tail_toks_.size()) >= PrefixRingCache::BLOCK_TOKENS) {
        const Hash128 next = blake3_128_chain(live_chain_hash_, live_tail_toks_.data(),
                                              PrefixRingCache::BLOCK_TOKENS);
        PendingBoundary pb;
        pb.prefix_len = live_chain_base_ + PrefixRingCache::BLOCK_TOKENS;
        pb.parent_hash = live_chain_hash_;
        pb.hash = next;
        live_pending_boundaries_.push_back(pb);
        live_chain_hash_ = next;
        live_chain_base_ = pb.prefix_len;
        live_tail_toks_.erase(live_tail_toks_.begin(),
                              live_tail_toks_.begin() + PrefixRingCache::BLOCK_TOKENS);
    }
}

void HyperFoldEngine::capture_live_tail_if_eligible() {
    if (!initialized_) return;
    if (guest_ || last_turn_had_visuals_ || cfg_.photon_mode_b || tier2_kv_.enabled || lazy_active_ ||
        !session_tenant_salt_.is_zero()) return;
    if (kv_.kvarn_mode == kvarn::KVarNMode::OFF || !prefix_ring_.enabled() || prefix_ring_.tail_slots() <= 0) return;
    if (!live_cursor_valid_ || live_chain_base_ < PrefixRingCache::BLOCK_TOKENS) return;
    const int L = kv_.seq_len;
    if (live_chain_base_ > L) return;
    if (live_chain_base_ + static_cast<int>(live_tail_toks_.size()) != L) return;
    if (L - live_chain_base_ >= PrefixRingCache::BLOCK_TOKENS) return;
    if (L > kv_.max_tokens) return;

    // Flush 2,048-token boundaries crossed during decode (idempotent if prefill already saved them).
    for (const PendingBoundary& pb : live_pending_boundaries_) {
        if (pb.prefix_len > kv_.seq_len || pb.prefix_len < PrefixRingCache::BLOCK_TOKENS) continue;
        if (pb.prefix_len == kv_.seq_len) {
            prefix_ring_.capture_boundary(pb.parent_hash, pb.hash, pb.prefix_len, state_, kv_,
                                          d_work_scratch_, stream_compute_, 0, 0, false, false);
        } else {
            prefix_ring_.capture_kv_only_boundary(pb.parent_hash, pb.hash, pb.prefix_len, kv_,
                                                  d_work_scratch_, stream_compute_, false);
        }
    }
    live_pending_boundaries_.clear();

    if (L > live_chain_base_ && !live_tail_toks_.empty()) {
        prefix_ring_.capture_tail(live_chain_hash_, live_chain_base_, L, live_tail_toks_.data(),
                                  state_, kv_, d_work_scratch_, stream_compute_);
    }
}

void HyperFoldEngine::set_visual_embedding_override(int64_t image_pad_id,
                                                    int64_t video_pad_id,
                                                    std::vector<float> rows) {
    host_dma_.set_visual_embedding_override(image_pad_id, video_pad_id, std::move(rows));
}

void HyperFoldEngine::clear_visual_embedding_override() {
    host_dma_.clear_visual_embedding_override();
}

void HyperFoldEngine::set_mrope_positions(const std::vector<int32_t>& pos3) {
    if (pos3.empty() || pos3.size() % 3 != 0)
        throw std::runtime_error("set_mrope_positions: expected [M][3] positions");
    const size_t n = pos3.size();
    if (n > mrope_cap_) {
        if (d_mrope_table_) HF_CUDA_CHECK(cudaFree(d_mrope_table_));
        d_mrope_table_ = nullptr;
        mrope_cap_ = 0;
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, n * sizeof(int32_t)));
        d_mrope_table_ = static_cast<int32_t*>(p);
        mrope_cap_ = n;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_mrope_table_, pos3.data(), n * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_compute_));
    int32_t max_pos = 0;
    for (int32_t v : pos3) {
        if (v > max_pos) max_pos = v;
    }
    const int32_t count = static_cast<int32_t>(n / 3);
    // The answer continues where the reference processor would: max(position) + 1.
    const int32_t delta = max_pos + 1 - count;
    qsa_set_rope_override(d_mrope_table_, count, delta);
}

void HyperFoldEngine::clear_mrope_positions() {
    if (d_mrope_table_ == nullptr) return;
    qsa_set_rope_override(nullptr, 0, 0);
}

void HyperFoldEngine::append_recent_tokens(const int64_t* toks, int n, bool advance_cursor) {
    if (toks == nullptr || n <= 0) return;
    if (advance_cursor) advance_live_cursor(toks, n);
    constexpr size_t MAX_KEEP = 131072;
    if (static_cast<size_t>(n) >= MAX_KEEP) {
        recent_tokens_.assign(toks + (n - static_cast<int>(MAX_KEEP)), toks + n);
        return;
    }
    recent_tokens_.insert(recent_tokens_.end(), toks, toks + n);
    if (recent_tokens_.size() > MAX_KEEP + 16384) {
        recent_tokens_.erase(recent_tokens_.begin(),
                             recent_tokens_.begin() + static_cast<ptrdiff_t>(recent_tokens_.size() - MAX_KEEP));
    }
}

int HyperFoldEngine::lookup_ngram_draft(int64_t pending_token, int max_k, int64_t* out_draft) const {
    const int L = static_cast<int>(recent_tokens_.size());
    if (L < 5 || max_k < 2 || out_draft == nullptr) return 0;
    const int64_t p1 = recent_tokens_[L - 1];
    const int64_t p2 = recent_tokens_[L - 2];
    const int64_t p3 = recent_tokens_[L - 3];
    const int scan_lo = std::max(3, L - 131072);
    // High-precision 4-gram suffix match [p3, p2, p1, pending_token] (avoids noisy 3-gram false positives)
    for (int i = L - 3; i >= scan_lo; --i) {
        if (recent_tokens_[i] == pending_token &&
            recent_tokens_[i - 1] == p1 &&
            recent_tokens_[i - 2] == p2 &&
            recent_tokens_[i - 3] == p3) {
            const int avail = std::min(max_k, L - (i + 1));
            if (avail >= 2) {
                for (int j = 0; j < avail; ++j) out_draft[j] = recent_tokens_[i + 1 + j];
                return avail;
            }
        }
    }
    return 0;
}

const float* HyperFoldEngine::forward_tokens(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    const ForwardDebugHooks* hooks,
    const QsaPhotonCoarseHooks* qsa_probe_hooks
) {
    if (!initialized_ || M <= 0) return nullptr;
    if (weights_.mtp_nanospec.valid()) {
        weights_.mtp_nanospec.ingest_tokens(tokens, M, stream_compute_);
    }
    prefix_ring_.invalidate_vram_tracking((kv_.seq_len / PrefixRingCache::BLOCK_TOKENS) * PrefixRingCache::BLOCK_TOKENS);
    if (kv_.seq_len + M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(kv_.seq_len + M) + " > " +
                                 std::to_string(total_context_capacity()) + ")");
    }
    last_fwd_computed_argmax_ = false;
    if (M == 1) last_step_had_overhead_ = false;

    // ULTRA-FAST M=1 STATIC CUDA GRAPH PATH (1 x 5KB H2D DMA + 1 x cudaGraphLaunch = ZERO launch gaps!)
    // Note: with the Tier-2 VRAM hot tier (VRAM idx_pool + CLOCK cache) Static CUDA Graphs stay ON past
    // vram_cap up to the total context; without it fall back to eager M=1 so score_stride adapts cleanly.
    static const bool diag_no_graph = (std::getenv("HF_DIAG_PRINT_TOPK") != nullptr);
    const int graph_ctx_limit = (tier2_kv_.enabled && tier2_kv_.has_vram_idx) ? max_context_tokens() : kv_.max_tokens;
    if (!diag_no_graph && M == 1 && compute_logits && hooks == nullptr && use_m1_cuda_graph_ &&
        host_dma_.has_disjoint_heads() && kv_.seq_len + 1 <= graph_ctx_limit) {
        const int pkt_idx = m1_pkt_cursor_;
        m1_pkt_cursor_ = (m1_pkt_cursor_ + 1) & (M1_PKT_RING - 1);
        HF_CUDA_CHECK(cudaEventSynchronize(ev_m1_dma_[pkt_idx]));
        M1InputPacket* h_pkt = &h_m1_packet_[pkt_idx];

        int64_t hist3[3] = { state_.ple_last_ids[0], state_.ple_last_ids[1], tokens[0] };
        host_dma_.pack_m1_token_host(hist3, h_pkt->embed, h_pkt->ngram_rows);
        h_pkt->past_len = kv_.seq_len;

        const int slot = state_.committed;
        const int is_sparse = (kv_.seq_len >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
        const bool was_cached = (graph_m1_exec_[slot][is_sparse] != nullptr);
        if (!was_cached) {
            capture_m1_graph(slot, is_sparse);
            last_step_had_overhead_ = true;
            graph_misses_.fetch_add(1, std::memory_order_relaxed);
        } else {
            graph_hits_.fetch_add(1, std::memory_order_relaxed);
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_m1_packet_, h_pkt, sizeof(M1InputPacket), cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaEventRecord(ev_m1_dma_[pkt_idx], stream_compute_));
        // Keep MTP QSA KV synchronized when M=1 graphed fallback runs
        if (weights_.mtp.loaded && kv_.seq_len > 0 && mtp_kv_.seq_len == kv_.seq_len - 1 &&
            (mtp_kv_.ring_enabled() || mtp_kv_.seq_len < mtp_kv_.max_tokens)) {
            launch_mtp_prefill_chunk(
                d_prev_streams_, tokens, 1, mtp_kv_.seq_len,
                weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
            mtp_kv_.seq_len += 1;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(graph_m1_exec_[slot][is_sparse], stream_compute_));

        kv_.seq_len += 1;
        if (dflash2_.loaded()) {
            dflash2_.ingest_taps(kv_.seq_len - 1, 1, stream_compute_);
        }
        state_.ple_last_ids[0] = hist3[1];
        state_.ple_last_ids[1] = hist3[2];
        append_recent_tokens(tokens, 1);
        last_fwd_computed_argmax_ = true;
        if (lazy_active_) maybe_lazy_refresh_decode();
        return d_logits_;
    }
    if (M == 1 && compute_logits && hooks == nullptr) {
        graph_misses_.fetch_add(1, std::memory_order_relaxed);
    }

    // Process in chunks up to cfg_.max_prefill_chunk (512)
    int offset = 0;
    const float* last_logits_ptr = nullptr;

    while (offset < M) {
        check_cancel();
        const int chunk = std::min(M - offset, cfg_.max_prefill_chunk);
        const bool is_last_chunk = (offset + chunk == M);
        const bool need_df2_taps = dflash2_.loaded() && (offset + chunk > M - Qwen4DFlash2::SWA);
        const int past_len = kv_.seq_len;

        // Build 2-token PLE history prefix + current chunk tokens
        std::vector<int64_t> hist(static_cast<size_t>(2 + chunk));
        hist[0] = state_.ple_last_ids[0];
        hist[1] = state_.ple_last_ids[1];
        for (int i = 0; i < chunk; ++i) hist[2 + i] = tokens[offset + i];

        // Wait until previous chunk's L1.ple has finished consuming d_embed_stage_ & d_ngram_rows_
        // before overwriting pinned host/device staging buffers (prevents async DMA race!).
        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        // 1. Kick off async PCIe Gen4 DMA on high-priority side-stream (Embed + 1,056 B/tok EXL3 Engram)
        const int num_unique = host_dma_.prefetch_tokens_async(
            hist.data(), /*ctx_len=*/2, chunk,
            d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, /*fetch_embed=*/true);

        // Wait for embed_tokens only (tiny 4 KB/tok, first on stream_dma); Layer 0 executes on GPU
        // concurrently while async io_uring NVMe reads populate PLE rows before PLE_LAYER_IDX!
        host_dma_.wait_embed_on_stream(stream_compute_);

        if (hooks && hooks->on_snap) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            // Convert bf16 embed to float for debug hook if needed
            hooks->on_snap("embed_tokens", d_embed_stage_, static_cast<size_t>(chunk) * ModelConfig::HIDDEN_SIZE, true);
        }

        // 2. Expand BF16 embeddings -> 4 FP32 residual streams [chunk, 4, 2048]
        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, chunk, stream_compute_);
        if (hooks && hooks->on_snap) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            hooks->on_snap("hc_expand", d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
        }

        // Track deferred residual update (y_prev, post_prev) folded into next GatedResidual mix!
        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        static const int diag_prof_limit = []() {
            const char* s = std::getenv("HF_DIAG_PROFILE_PREFILL");
            if (!s) return 0;
            int v = std::atoi(s);
            return (v > 1) ? v : 1;
        }();
        static int diag_prof_cnt = 0;
        const bool do_prof = (diag_prof_limit > 0) && chunk >= 1024 && (
            (diag_prof_cnt < diag_prof_limit) || (diag_prof_cnt == 1 && past_len >= 48000));
        float t_ple_ms = 0, t_hc_ms = 0, t_gdn_ms = 0, t_qsa_ms = 0, t_moe_ms = 0;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (do_prof) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
        auto prof_begin = [&]() { if (do_prof) cudaEventRecord(ev0, stream_compute_); };
        auto prof_end   = [&](float& acc) {
            if (do_prof) {
                cudaEventRecord(ev1, stream_compute_);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                acc += ms;
            }
        };

        // 3. Run all 40 backbone layers!
        const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr) && !(hooks && hooks->on_snap);
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            // PLE executes BEFORE 0-indexed Layer 1 (flush any deferred L0 residual update first!)
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                prof_begin();
                host_dma_.wait_ple_on_stream(stream_compute_);
                launch_ple_engram_forward(
                    d_streams_, weights_.ple,
                    d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, /*speculative_verify=*/false,
                    d_work_scratch_, cublas_, chunk, stream_compute_);
                prof_end(t_ple_ms);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;

                if (hooks && hooks->on_snap) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                    hooks->on_snap("layers.1.ple", d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
                }
                if (use_fp8) {
                    launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, chunk, stream_compute_);
                }
            }

            const auto& lw = weights_.layers[l];
            const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);

            // --- Sublayer A: Attn / GDN ---
            prof_begin();
            if (layer_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            prof_end(t_hc_ms);

            if (lw.is_qsa) {
                QsaPhotonCoarseHooks chunk_probe{};
                const QsaPhotonCoarseHooks* qh_ptr = nullptr;
                if (qsa_probe_hooks && qsa_probe_hooks->probe_blk_excess != nullptr &&
                    (offset + chunk) > qsa_probe_hooks->probe_m_start) {
                    chunk_probe.probe_blk_excess    = qsa_probe_hooks->probe_blk_excess;
                    chunk_probe.probe_blk_start     = qsa_probe_hooks->probe_blk_start;
                    chunk_probe.probe_prefix_blocks = qsa_probe_hooks->probe_prefix_blocks;
                    chunk_probe.probe_m_start       = std::max(0, qsa_probe_hooks->probe_m_start - offset);
                    qh_ptr = &chunk_probe;
                }
                if (qsa_probe_hooks && qsa_probe_hooks->dump_idx_q_nope_out != nullptr) {
                    const int qsa_ord = ModelConfig::qsa_layer_ordinal(l);
                    chunk_probe.dump_idx_q_nope_out = qsa_probe_hooks->dump_idx_q_nope_out
                        + static_cast<size_t>(qsa_ord) * qsa_probe_hooks->dump_idx_q_layer_stride
                        + static_cast<size_t>(offset) * ModelConfig::QSA_IDX_Q_HEADS * ModelConfig::QSA_IDX_HEAD_DIM;
                    qh_ptr = &chunk_probe;
                }
                prof_begin();
                launch_qsa_forward(
                    d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                    kv_, past_len, d_sublayer_y_, d_work_scratch_, chunk, stream_compute_,
                    nullptr, false, cublas_, false, qh_ptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                prof_end(t_qsa_ms);
            } else {
                prof_begin();
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, chunk, stream_compute_);
                prof_end(t_gdn_ms);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            // --- Sublayer B: 256-Expert MoE + Shared Expert ---
            prof_begin();
            if (layer_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            prof_end(t_hc_ms);

            prof_begin();
            run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, chunk);
            prof_end(t_moe_ms);
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);
            if (need_df2_taps) {
                const int tap_slot = dflash2_.tap_slot_for_layer(l);
                if (tap_slot >= 0) {
                    if (layer_fp8) {
                        launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, chunk, stream_compute_);
                    }
                    dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, chunk, stream_compute_);
                }
            }

            if (hooks && hooks->on_snap && (l == 0 || l == 1 || l == 2 || l == 3 || l == 39)) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                char nm[32];
                std::snprintf(nm, sizeof(nm), "layers.%d", l);
                hooks->on_snap(nm, d_streams_, static_cast<size_t>(chunk) * ModelConfig::HC_FLAT_DIM, false);
            }
        }
        if (do_prof) {
            ++diag_prof_cnt;
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            float tot = t_ple_ms + t_hc_ms + t_gdn_ms + t_qsa_ms + t_moe_ms;
            std::fprintf(stderr, "[PROF chunk=%d past=%d moe_mode=%d] PLE=%.1fms HC=%.1fms GDN=%.1fms QSA=%.1fms MoE=%.1fms TOTAL=%.1fms\n",
                         chunk, past_len, g_hf_diag_moe_override, t_ple_ms, t_hc_ms, t_gdn_ms, t_qsa_ms, t_moe_ms, tot);
        }

        // Flush final residual apply before final combine-less hyper_connection_mixer
        if (is_last_chunk && compute_logits) {
            if (use_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
                    d_mixed_, nullptr, d_work_scratch_, cublas_, chunk, stream_compute_);
                launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, weights_.final_mixer, pend_y, pend_post,
                    d_mixed_, nullptr, d_work_scratch_, cublas_, chunk, stream_compute_);
            }

            if (hooks && hooks->on_snap) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                hooks->on_snap("hyper_connection_mixer", d_mixed_, static_cast<size_t>(chunk) * ModelConfig::HIDDEN_SIZE, true);
            }
        } else if (pend_y != nullptr) {
            if (use_fp8) {
                if (weights_.mtp.loaded) {
                    launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, chunk, stream_compute_);
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                }
            } else {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
            }
        }

        // Prefill MTP QSA KV cache BEFORE overwriting d_prev_streams_ with R[past_len + chunk - 1]
        if (weights_.mtp.loaded) {
            // Feed (R[past_len-1], tokens[offset]) if continuing from a prior chunk/step
            const bool mtp_ring = mtp_kv_.ring_enabled();
            if (past_len > 0 && mtp_kv_.seq_len == past_len - 1 &&
                (mtp_ring || mtp_kv_.seq_len < mtp_kv_.max_tokens)) {
                launch_mtp_prefill_chunk(
                    d_prev_streams_, tokens + offset, 1, mtp_kv_.seq_len,
                    weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
                mtp_kv_.seq_len += 1;
            }
            // Feed (d_streams_[0..chunk-2], tokens[offset+1..offset+chunk-1]) for this chunk
            if (chunk > 1 && mtp_kv_.seq_len == past_len &&
                (mtp_ring || mtp_kv_.seq_len < mtp_kv_.max_tokens)) {
                const int feed_n = mtp_ring ? (chunk - 1)
                                            : std::min(chunk - 1, mtp_kv_.max_tokens - mtp_kv_.seq_len);
                launch_mtp_prefill_chunk(
                    d_streams_, tokens + offset + 1, feed_n, mtp_kv_.seq_len,
                    weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
                mtp_kv_.seq_len += feed_n;
            }
        }

        if (is_last_chunk && compute_logits) {
            // Project ONLY the last token through 6-bpw lm_head (2048 -> 248,320)
            // Save pre-collapse 4-stream stack & post-mixer hidden for drafters (MTP / DFly2)!
            const float* last_streams = d_streams_ + static_cast<size_t>(chunk - 1) * ModelConfig::HC_FLAT_DIM;
            const half*  last_hidden  = d_mixed_   + static_cast<size_t>(chunk - 1) * ModelConfig::HIDDEN_SIZE;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_, last_streams,
                                          ModelConfig::HC_FLAT_DIM * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_, last_hidden,
                                          ModelConfig::HIDDEN_SIZE * sizeof(half),
                                          cudaMemcpyDeviceToDevice, stream_compute_));
            launch_exl3_linear(last_hidden, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
            last_logits_ptr = d_logits_;
        } else if (weights_.mtp.loaded) {
            const float* last_streams = d_streams_ + static_cast<size_t>(chunk - 1) * ModelConfig::HC_FLAT_DIM;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_, last_streams,
                                          ModelConfig::HC_FLAT_DIM * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream_compute_));
        }

        // Advance committed state & PLE 2-token history
        kv_.seq_len += chunk;
        if (need_df2_taps) {
            const int skip = std::max(0, (M - Qwen4DFlash2::SWA) - offset);
            dflash2_.ingest_taps(past_len + skip, chunk - skip, stream_compute_, cublas_, d_work_scratch_, skip);
        } else if (dflash2_.loaded()) {
            dflash2_.set_ctx_len(past_len + chunk);
        }
        state_.ple_last_ids[0] = hist[chunk];
        state_.ple_last_ids[1] = hist[chunk + 1];
        append_recent_tokens(tokens + offset, chunk);
        offset += chunk;
    }

    return last_logits_ptr;
}

int HyperFoldEngine::slot_seq_len(int slot) const {
    if (slot == 0) return kv_.seq_len;
    if (slot > 0 && slot < max_batch_slots_) return extra_slots_[slot - 1].seq_len;
    return 0;
}

void HyperFoldEngine::sync_slot_page_table_to_gpu(int slot) {
    if (!cow_enabled_ || d_slot_page_tables_ == nullptr || slot < 0 || slot >= max_batch_slots_) return;
    const auto& sp = cow_pool_.slot_pages(slot);
    if (sp.empty()) return;
    const int n = std::min(static_cast<int>(sp.size()), cow_max_pages_);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_slot_page_tables_ + static_cast<size_t>(slot) * static_cast<size_t>(cow_max_pages_),
        sp.data(), static_cast<size_t>(n) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_compute_));
}

void HyperFoldEngine::sync_slot0_if_solo() {
    if (!cow_enabled_) return;
    if (cow_pool_.is_solo_slot0() && cow_pool_.is_slot_contiguous_from_zero(0)) {
        const int need_pages = (kv_.seq_len + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
        if (static_cast<int>(cow_pool_.slot_pages(0).size()) != need_pages) {
            if (cow_pool_.sync_contiguous_slot0(kv_.seq_len)) {
                sync_slot_page_table_to_gpu(0);
            }
        }
    }
}

void HyperFoldEngine::apply_cow_copies(const std::vector<CowPageCopyOp>& copies) {
    for (const auto& op : copies) {
        if (op.copy_tokens > 0 && op.src_page >= 0 && op.dst_page >= 0 && op.src_page != op.dst_page) {
            launch_qsa_copy_kv_page_partial(kv_, op.dst_page, op.src_page, op.copy_tokens, stream_compute_);
        }
    }
}

void HyperFoldEngine::release_slot_pages(int slot) {
    if (!initialized_ || !cow_enabled_ || slot < 0 || slot >= max_batch_slots_) return;
    if (slot == 0 && cow_pool_.is_solo_slot0() && cow_pool_.is_slot_contiguous_from_zero(0)) {
        // Keep solo slot-0 KV intact for in-place session resume when no other slot is active,
        // unless another slot later needs pages (reset_slot(0) / release_slot(0) reclaims them).
        return;
    }
    cow_pool_.release_slot(slot);
}

int HyperFoldEngine::fork_slot_cow(int parent_slot, int child_slot) {
    if (!initialized_ || !cow_enabled_) return 0;
    if (parent_slot < 0 || parent_slot >= max_batch_slots_ ||
        child_slot < 0 || child_slot >= max_batch_slots_ ||
        parent_slot == child_slot) {
        return 0;
    }
    sync_slot0_if_solo();
    if (parent_slot == 0 && (lazy_active_ || sess_comp_end_ > sess_comp_start_)) {
        return 0; // Do not CoW-share PHOTON-compressed KV pages
    }
    const int shared_tokens = slot_seq_len(parent_slot);
    if (shared_tokens <= 0 || shared_tokens > slot_kv_cap_) return 0;

    CowPageCopyOp tail_copy{};
    if (!cow_pool_.fork_slot(parent_slot, child_slot, shared_tokens, tail_copy)) {
        return 0;
    }

    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    session_prompt_.clear();
    session_tenant_salt_ = Hash128{};
    ckpt_sys_.len = ckpt_last_.len = 0;
    stash_ = {};
    guest_ = false;
    consecutive_guests_ = 0;

    if (tail_copy.copy_tokens > 0) {
        launch_qsa_copy_kv_page_partial(kv_, tail_copy.dst_page, tail_copy.src_page,
                                        tail_copy.copy_tokens, stream_compute_);
    }
    if (kv_.kvarn_mode != kvarn::KVarNMode::OFF) {
        launch_qsa_copy_kvarn_slot_buffers(kv_, child_slot, parent_slot, stream_compute_);
    }

    // D2D copy recurrent state (GDN state + GDN conv + PLE conv + QSA idx_raw) parent -> child (<0.2 ms)
    const float* src_gdn   = (parent_slot == 0) ? state_.gdn_state[state_.committed] : extra_slots_[parent_slot - 1].gdn_state;
    const half*  src_gconv = (parent_slot == 0) ? state_.gdn_conv[state_.committed]  : extra_slots_[parent_slot - 1].gdn_conv;
    const half*  src_pconv = (parent_slot == 0) ? state_.ple_conv[state_.committed]  : extra_slots_[parent_slot - 1].ple_conv;
    const half*  src_iraw  = (parent_slot == 0) ? kv_.idx_raw                        : extra_slots_[parent_slot - 1].qsa_idx_raw;
    const int64_t* src_l2  = (parent_slot == 0) ? state_.ple_last_ids                : extra_slots_[parent_slot - 1].ple_last_ids;

    float* dst_gdn   = nullptr;
    half*  dst_gconv = nullptr;
    half*  dst_pconv = nullptr;
    half*  dst_iraw  = nullptr;
    int64_t* dst_l2  = nullptr;
    if (child_slot == 0) {
        disarm_lazy_photon();
        state_.committed = 0;
        state_.working   = 1;
        dst_gdn   = state_.gdn_state[0];
        dst_gconv = state_.gdn_conv[0];
        dst_pconv = state_.ple_conv[0];
        dst_iraw  = kv_.idx_raw;
        dst_l2    = state_.ple_last_ids;
        kv_.seq_len = shared_tokens;
        if (dflash2_.loaded()) dflash2_.invalidate_prefix(shared_tokens);
    } else {
        auto& es = extra_slots_[child_slot - 1];
        dst_gdn   = es.gdn_state;
        dst_gconv = es.gdn_conv;
        dst_pconv = es.ple_conv;
        dst_iraw  = es.qsa_idx_raw;
        dst_l2    = es.ple_last_ids;
        es.seq_len = shared_tokens;
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(dst_gdn, src_gdn,
        ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float),
        cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_gconv, src_gconv,
        ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half),
        cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_pconv, src_pconv,
        DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half),
        cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_iraw, src_iraw,
        ModelConfig::NUM_QSA_LAYERS * 4 * QsaPagedKvCache::IDX_DIM * sizeof(half),
        cudaMemcpyDeviceToDevice, stream_compute_));
    dst_l2[0] = src_l2[0];
    dst_l2[1] = src_l2[1];

    sync_slot_page_table_to_gpu(parent_slot);
    sync_slot_page_table_to_gpu(child_slot);
    return shared_tokens;
}

int HyperFoldEngine::fork_slot_cow_from_ring_prefix(
    int parent_slot,
    int child_slot,
    const int64_t* tokens,
    int shared_len,
    int pinned_prefix,
    Hash128 tenant_salt,
    Hash128& out_cur_hash
) {
    out_cur_hash = Hash128{};
    if (!initialized_ || !cow_enabled_ || !prefix_ring_.enabled() || tokens == nullptr) return 0;
    if (parent_slot < 0 || parent_slot >= max_batch_slots_ ||
        child_slot < 0 || child_slot >= max_batch_slots_ ||
        parent_slot == child_slot) {
        return 0;
    }
    if (shared_len < PrefixRingCache::BLOCK_TOKENS) return 0;
    sync_slot0_if_solo();
    if (parent_slot == 0 && (lazy_active_ || sess_comp_end_ > sess_comp_start_)) {
        return 0; // Do not CoW-share PHOTON-compressed KV pages
    }
    if (slot_seq_len(parent_slot) < shared_len) return 0;

    Hash128 hit_hash{};
    // shared_len < M is enforced by caller, so tokens[0..shared_len] is valid and lookup returns
    // the longest 2048-aligned prefix <= shared_len with a live recurrent state imprint!
    const int ring_len = prefix_ring_.lookup_longest_prefix(
        tokens, shared_len + 1, hit_hash, /*out_tail=*/nullptr, pinned_prefix, tenant_salt);
    if (ring_len < PrefixRingCache::BLOCK_TOKENS || ring_len > shared_len || ring_len > slot_kv_cap_) {
        return 0;
    }
    PrefixRingCache::LeafInfo leaf{};
    if (!prefix_ring_.leaf_info(hit_hash, leaf) || leaf.comp_end > leaf.comp_start) {
        return 0;
    }

    // Zero-copy refcount share of parent's physical pages [0 .. ring_len/256 - 1]
    CowPageCopyOp tail_copy{};
    if (!cow_pool_.fork_slot(parent_slot, child_slot, ring_len, tail_copy)) {
        return 0;
    }

    DualSlotRecurrentState slot_state{};
    QsaPagedKvCache slot_kv = kv_;
    if (child_slot == 0) {
        disarm_lazy_photon();
        state_.committed = 0;
        state_.working   = 1;
        slot_state = state_;
    } else {
        auto& es = extra_slots_[child_slot - 1];
        slot_state.committed    = 0;
        slot_state.working      = 0;
        slot_state.gdn_state[0] = es.gdn_state;
        slot_state.gdn_conv[0]  = es.gdn_conv;
        slot_state.ple_conv[0]  = es.ple_conv;
        slot_state.ple_last_ids[0] = es.ple_last_ids[0];
        slot_state.ple_last_ids[1] = es.ple_last_ids[1];
        slot_kv.idx_raw = es.qsa_idx_raw;
    }

    // Restore ONLY recurrent state (GDN + conv + PLE + idx_raw) from PrefixRing — ZERO KV DMA!
    const int restored = prefix_ring_.restore_prefix(
        hit_hash, slot_state, slot_kv, d_work_scratch_,
        host_dma_.dma_stream(), stream_compute_, &leaf, nullptr,
        /*skip_state_copy=*/false, /*tier2=*/nullptr,
        /*tok_base_offset=*/0, /*kv_slot_id=*/child_slot, /*skip_kv_copy=*/true);
    if (restored != ring_len) {
        cow_pool_.release_slot(child_slot);
        return 0;
    }

    if (kv_.kvarn_mode != kvarn::KVarNMode::OFF) {
        // Child shares tiles >= 1 via CoW page table; copy parent's 128-tok rotated sink (tile 0) D2D.
        launch_qsa_copy_kvarn_slot_buffers(kv_, child_slot, parent_slot, stream_compute_);
    }

    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    session_prompt_.clear();
    session_tenant_salt_ = Hash128{};
    ckpt_sys_.len = ckpt_last_.len = 0;
    stash_ = {};
    guest_ = false;
    consecutive_guests_ = 0;

    out_cur_hash = hit_hash;
    if (child_slot == 0) {
        kv_.seq_len = restored;
        state_.ple_last_ids[0] = slot_state.ple_last_ids[0];
        state_.ple_last_ids[1] = slot_state.ple_last_ids[1];
        if (dflash2_.loaded()) dflash2_.invalidate_prefix(restored);
    } else {
        auto& es = extra_slots_[child_slot - 1];
        es.seq_len = restored;
        es.ple_last_ids[0] = slot_state.ple_last_ids[0];
        es.ple_last_ids[1] = slot_state.ple_last_ids[1];
    }
    sync_slot_page_table_to_gpu(parent_slot);
    sync_slot_page_table_to_gpu(child_slot);
    return restored;
}

void HyperFoldEngine::reset_slot(int slot) {
    if (!initialized_) return;
    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    if (slot == 0) {
        reset_state();
        return;
    }
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("reset_slot: invalid slot " + std::to_string(slot));
    }
    if (cow_enabled_) cow_pool_.release_slot(slot);
    auto& es = extra_slots_[slot - 1];
    HF_CUDA_CHECK(cudaMemsetAsync(es.gdn_state, 0,
        ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float), stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(es.gdn_conv, 0,
        ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half), stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(es.ple_conv, 0,
        DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(es.qsa_idx_raw, 0,
        ModelConfig::NUM_QSA_LAYERS * 4 * QsaPagedKvCache::IDX_DIM * sizeof(half), stream_compute_));
    es.seq_len = 0;
    es.ple_last_ids[0] = ModelConfig::PLE_EOS_TOKEN_ID;
    es.ple_last_ids[1] = ModelConfig::PLE_EOS_TOKEN_ID;
}

const float* HyperFoldEngine::prefill_slot(int slot, const int64_t* tokens, int M, bool compute_logits) {
    if (!initialized_ || M <= 0) return nullptr;
    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    sync_slot0_if_solo();
    if (slot == 0 && (!cow_enabled_ || (cow_pool_.is_solo_slot0() && cow_pool_.is_slot_contiguous_from_zero(0)))) {
        const float* out = forward_tokens(tokens, M, compute_logits);
        sync_slot0_if_solo();
        return out;
    }
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("prefill_slot: invalid slot " + std::to_string(slot));
    }
    const int cur_seq_len = slot_seq_len(slot);
    if (cur_seq_len + M > slot_kv_cap_) {
        throw std::runtime_error("prefill_slot: slot KV capacity exceeded (" +
                                 std::to_string(cur_seq_len + M) + " > " + std::to_string(slot_kv_cap_) + ")");
    }
    last_fwd_computed_argmax_ = false;
    session_prompt_.clear();
    session_tenant_salt_ = Hash128{};
    ckpt_sys_.len = ckpt_last_.len = 0;
    stash_ = {};
    guest_ = false;
    consecutive_guests_ = 0;

    const int32_t* d_prefill_pt = nullptr;
    int kv_base_offset = slot * slot_kv_cap_;
    if (cow_enabled_) {
        std::vector<CowPageCopyOp> cow_copies;
        if (!cow_pool_.ensure_writable_range(slot, cur_seq_len, cur_seq_len + M, cow_copies)) {
            throw std::runtime_error("prefill_slot: CoW KV page pool exhausted (" +
                                     std::to_string(cow_pool_.used_pages()) + "/" +
                                     std::to_string(cow_pool_.total_pages()) + " pages in use)");
        }
        apply_cow_copies(cow_copies);
        sync_slot_page_table_to_gpu(slot);
        d_prefill_pt   = d_slot_page_tables_ + static_cast<size_t>(slot) * static_cast<size_t>(cow_max_pages_);
        kv_base_offset = 0;
    }

    DualSlotRecurrentState slot_state{};
    half*    slot_idx_raw  = nullptr;
    int64_t* slot_last2    = nullptr;
    int*     slot_seq_ptr  = nullptr;
    if (slot == 0) {
        slot_state   = state_;
        slot_idx_raw = kv_.idx_raw;
        slot_last2   = state_.ple_last_ids;
        slot_seq_ptr = &kv_.seq_len;
    } else {
        auto& es = extra_slots_[slot - 1];
        slot_state.committed    = 0;
        slot_state.working      = 0;
        slot_state.gdn_state[0] = es.gdn_state;
        slot_state.gdn_conv[0]  = es.gdn_conv;
        slot_state.ple_conv[0]  = es.ple_conv;
        slot_idx_raw = es.qsa_idx_raw;
        slot_last2   = es.ple_last_ids;
        slot_seq_ptr = &es.seq_len;
    }

    int offset = 0;
    const float* last_logits_ptr = nullptr;
    while (offset < M) {
        check_cancel();
        const int chunk = std::min(M - offset, cfg_.max_prefill_chunk);
        const bool is_last_chunk = (offset + chunk == M);
        const int past_len = *slot_seq_ptr;

        std::vector<int64_t> hist(static_cast<size_t>(2 + chunk));
        hist[0] = slot_last2[0];
        hist[1] = slot_last2[1];
        for (int i = 0; i < chunk; ++i) hist[2 + i] = tokens[offset + i];

        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        const int num_unique = host_dma_.prefetch_tokens_async(
            hist.data(), /*ctx_len=*/2, chunk,
            d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, /*fetch_embed=*/true);
        host_dma_.wait_embed_on_stream(stream_compute_);

        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, chunk, stream_compute_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr);
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                host_dma_.wait_ple_on_stream(stream_compute_);
                launch_ple_engram_forward(
                    d_streams_, weights_.ple,
                    d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    slot_state, /*speculative_verify=*/false,
                    d_work_scratch_, cublas_, chunk, stream_compute_);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;
                if (use_fp8) {
                    launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, chunk, stream_compute_);
                }
            }

            const auto& lw = weights_.layers[l];
            const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);
            if (layer_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            }

            if (lw.is_qsa) {
                launch_qsa_forward(
                    d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                    kv_, past_len, d_sublayer_y_, d_work_scratch_, chunk, stream_compute_,
                    nullptr, false, cublas_, false, nullptr, nullptr, nullptr,
                    nullptr, kv_base_offset, slot_idx_raw, -1, slot, 0, d_prefill_pt);
            } else {
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    slot_state, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            if (layer_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, chunk);
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);
        }

        if (is_last_chunk && compute_logits) {
            if (use_fp8) {
                launch_gated_residual_mix_fp8(
                    d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
                    d_mixed_, nullptr, d_work_scratch_, cublas_, chunk, stream_compute_);
            } else {
                launch_gated_residual_mix(
                    d_streams_, weights_.final_mixer, pend_y, pend_post,
                    d_mixed_, nullptr, d_work_scratch_, cublas_, chunk, stream_compute_);
            }
            const half* last_hidden = d_mixed_ + static_cast<size_t>(chunk - 1) * ModelConfig::HIDDEN_SIZE;
            launch_exl3_linear(last_hidden, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
            last_logits_ptr = d_logits_;
        } else if (pend_y != nullptr && !use_fp8) {
            launch_gated_residual_apply(d_streams_, pend_y, pend_post, chunk, stream_compute_);
        }

        *slot_seq_ptr += chunk;
        slot_last2[0] = hist[chunk];
        slot_last2[1] = hist[chunk + 1];
        offset += chunk;
    }
    return last_logits_ptr;
}

int HyperFoldEngine::begin_slot_prefill_with_prefix_cache(
    int slot,
    const int64_t* tokens,
    int M,
    int pinned_prefix,
    Hash128 tenant_salt,
    Hash128& out_cur_hash
) {
    out_cur_hash = Hash128{};
    if (!initialized_ || M <= 0) return 0;
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("begin_slot_prefill_with_prefix_cache: invalid slot " + std::to_string(slot));
    }
    if (M > slot_kv_cap_) {
        throw std::runtime_error("begin_slot_prefill_with_prefix_cache: prompt exceeds slot_kv_cap (" +
                                 std::to_string(M) + " > " + std::to_string(slot_kv_cap_) + ")");
    }
    sync_slot0_if_solo();
    reset_slot(slot);

    DualSlotRecurrentState slot_state{};
    QsaPagedKvCache slot_kv = kv_;
    if (slot == 0) {
        slot_state = state_;
    } else {
        auto& es = extra_slots_[slot - 1];
        slot_state.committed    = 0;
        slot_state.working      = 0;
        slot_state.gdn_state[0] = es.gdn_state;
        slot_state.gdn_conv[0]  = es.gdn_conv;
        slot_state.ple_conv[0]  = es.ple_conv;
        slot_state.ple_last_ids[0] = es.ple_last_ids[0];
        slot_state.ple_last_ids[1] = es.ple_last_ids[1];
        slot_kv.idx_raw = es.qsa_idx_raw;
    }

    int restored = 0;
    if (prefix_ring_.enabled() && M > PrefixRingCache::BLOCK_TOKENS) {
        Hash128 hit_hash{};
        int ring_len = prefix_ring_.lookup_longest_prefix(
            tokens, M, hit_hash, /*out_tail=*/nullptr, pinned_prefix, tenant_salt);
        if (ring_len > 0 && ring_len < M && ring_len <= slot_kv_cap_) {
            PrefixRingCache::LeafInfo leaf{};
            const bool leaf_ok = prefix_ring_.leaf_info(hit_hash, leaf) && (leaf.comp_end <= leaf.comp_start);
            if (leaf_ok) {
                int kv_base_offset = slot * slot_kv_cap_;
                bool can_restore = true;
                if (cow_enabled_) {
                    int base_page = -1;
                    const int need_pages = (ring_len + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
                    if (cow_pool_.try_alloc_contiguous_pages(slot, need_pages, base_page)) {
                        kv_base_offset = base_page * QsaPagedKvCache::PAGE_SIZE;
                    } else {
                        can_restore = false;
                    }
                }
                if (can_restore) {
                    restored = prefix_ring_.restore_prefix(
                        hit_hash, slot_state, slot_kv, d_work_scratch_,
                        host_dma_.dma_stream(), stream_compute_, &leaf, nullptr,
                        /*skip_state_copy=*/false, /*tier2=*/nullptr, kv_base_offset, slot);
                    if (restored > 0) {
                        out_cur_hash = hit_hash;
                        if (slot == 0) {
                            kv_.seq_len = restored;
                            state_.ple_last_ids[0] = slot_state.ple_last_ids[0];
                            state_.ple_last_ids[1] = slot_state.ple_last_ids[1];
                            if (dflash2_.loaded()) dflash2_.invalidate_prefix(restored);
                        } else {
                            auto& es = extra_slots_[slot - 1];
                            es.seq_len = restored;
                            es.ple_last_ids[0] = slot_state.ple_last_ids[0];
                            es.ple_last_ids[1] = slot_state.ple_last_ids[1];
                        }
                        if (cow_enabled_) sync_slot_page_table_to_gpu(slot);
                    } else if (cow_enabled_) {
                        cow_pool_.release_slot(slot);
                    }
                }
            }
        }
    }
    return restored;
}

void HyperFoldEngine::advance_slot_prefill_chunk(
    int slot,
    const int64_t* tokens,
    int pos,
    int chunk,
    int M,
    bool compute_logits,
    int pinned_prefix,
    Hash128 tenant_salt,
    Hash128& io_cur_hash
) {
    if (!initialized_ || chunk <= 0) return;
    const int end_pos = pos + chunk;
    const bool want_logits = compute_logits && (end_pos == M);
    prefill_slot(slot, tokens + pos, chunk, want_logits);
    if (!want_logits) {
        // Always sync non-final chunks so batch schedulers never pile multiple seconds
        // of async prefill chunks onto stream_compute_ while decoding_count == 0.
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    }
    if (prefix_ring_.enabled() && (end_pos % PrefixRingCache::BLOCK_TOKENS) == 0 && end_pos < M) {
        int kv_base_offset = slot * slot_kv_cap_;
        bool can_capture = true;
        if (cow_enabled_) {
            const int need_pages = end_pos / QsaPagedKvCache::PAGE_SIZE;
            const int base_page = cow_pool_.contiguous_base_page(slot, need_pages);
            if (base_page >= 0) {
                kv_base_offset = base_page * QsaPagedKvCache::PAGE_SIZE;
            } else {
                can_capture = false; // Non-contiguous CoW pages; skip contiguous PrefixRing boundary capture
            }
        }
        if (can_capture) {
            DualSlotRecurrentState slot_state{};
            QsaPagedKvCache slot_kv = kv_;
            if (slot == 0) {
                slot_state = state_;
            } else {
                const auto& es = extra_slots_[slot - 1];
                slot_state.committed    = 0;
                slot_state.working      = 0;
                slot_state.gdn_state[0] = es.gdn_state;
                slot_state.gdn_conv[0]  = es.gdn_conv;
                slot_state.ple_conv[0]  = es.ple_conv;
                slot_state.ple_last_ids[0] = es.ple_last_ids[0];
                slot_state.ple_last_ids[1] = es.ple_last_ids[1];
                slot_kv.idx_raw = es.qsa_idx_raw;
            }
            Hash128 parent_h = io_cur_hash;
            Hash128 eff_parent = parent_h;
            const int blk_start = end_pos - PrefixRingCache::BLOCK_TOKENS;
            if (!tenant_salt.is_zero() && blk_start <= pinned_prefix && pinned_prefix < end_pos) {
                eff_parent.hi ^= tenant_salt.hi;
                eff_parent.lo ^= tenant_salt.lo;
            }
            io_cur_hash = blake3_128_chain(eff_parent, tokens + blk_start, PrefixRingCache::BLOCK_TOKENS);
            const bool should_pin = (end_pos <= pinned_prefix);
            const bool supersede_parent = !should_pin && (end_pos > pinned_prefix);
            prefix_ring_.capture_boundary(
                parent_h, io_cur_hash, end_pos, slot_state, slot_kv, d_work_scratch_, stream_compute_,
                0, 0, should_pin, supersede_parent, nullptr, nullptr, kv_base_offset, slot);
        }
    }
}

int HyperFoldEngine::prefill_slot_with_prefix_cache(
    int slot,
    const int64_t* tokens,
    int M,
    bool compute_logits,
    int pinned_prefix,
    Hash128 tenant_salt
) {
    Hash128 cur_hash{};
    int restored = begin_slot_prefill_with_prefix_cache(slot, tokens, M, pinned_prefix, tenant_salt, cur_hash);

    struct SlotCaptureGuard {
        PrefixRingCache& ring;
        bool active;
        SlotCaptureGuard(PrefixRingCache& r, bool on) : ring(r), active(on) {
            if (active) ring.begin_capture_session();
        }
        ~SlotCaptureGuard() {
            if (active) ring.end_capture_session();
        }
    } capture_guard(prefix_ring_, prefix_ring_.enabled());

    int pos = restored;
    while (pos < M) {
        const int next_boundary = ((pos / PrefixRingCache::BLOCK_TOKENS) + 1) * PrefixRingCache::BLOCK_TOKENS;
        const int end_pos = std::min(M, (prefix_ring_.enabled() && next_boundary < M) ? next_boundary : M);
        advance_slot_prefill_chunk(slot, tokens, pos, end_pos - pos, M, compute_logits,
                                   pinned_prefix, tenant_salt, cur_hash);
        pos = end_pos;
    }
    return restored;
}

const float* HyperFoldEngine::forward_batch_decode_logits(const int32_t* slot_ids, const int64_t* tokens, int B) {
    if (!initialized_ || B < 1 || B > max_batch_slots_) {
        throw std::runtime_error("forward_batch_decode_logits: invalid B=" + std::to_string(B));
    }
    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    last_fwd_computed_argmax_ = false;
    sync_slot0_if_solo();
    HF_CUDA_CHECK(cudaEventSynchronize(ev_batch_dma_));

    int max_past = 0;
    bool has_extra_slot = false;
    int64_t batch_hists[MAX_BATCH_SLOTS][3] = {};
    std::vector<CowPageCopyOp> cow_copies;
    for (int m = 0; m < B; ++m) {
        const int s = slot_ids[m];
        if (s < 0 || s >= max_batch_slots_) {
            throw std::runtime_error("forward_batch_decode_logits: invalid slot " + std::to_string(s));
        }
        if (s > 0) has_extra_slot = true;
        const int plen = slot_seq_len(s);
        if (plen + 1 > slot_kv_cap_) {
            throw std::runtime_error("forward_batch_decode_logits: slot " + std::to_string(s) +
                                     " KV capacity exceeded (" + std::to_string(plen + 1) + " > " +
                                     std::to_string(slot_kv_cap_) + ")");
        }
        if (cow_enabled_) {
            const int prev_n_pages = static_cast<int>(cow_pool_.slot_pages(s).size());
            const int target_lp = plen / QsaPagedKvCache::PAGE_SIZE;
            const bool need_sync = (target_lp >= prev_n_pages) ||
                (cow_pool_.page_ref_count(cow_pool_.slot_pages(s)[static_cast<size_t>(target_lp)]) > 1);
            if (need_sync) {
                if (!cow_pool_.ensure_writable_range(s, plen, plen + 1, cow_copies)) {
                    throw std::runtime_error("forward_batch_decode_logits: CoW KV page pool exhausted (" +
                                             std::to_string(cow_pool_.used_pages()) + "/" +
                                             std::to_string(cow_pool_.total_pages()) + " pages in use)");
                }
                apply_cow_copies(cow_copies);
                sync_slot_page_table_to_gpu(s);
            }
        }
        if (plen > max_past) max_past = plen;

        const int64_t* last2 = (s == 0) ? state_.ple_last_ids : extra_slots_[s - 1].ple_last_ids;
        batch_hists[m][0] = last2[0];
        batch_hists[m][1] = last2[1];
        batch_hists[m][2] = tokens[m];

        h_batch_pkt_->past_len[m]        = plen;
        h_batch_pkt_->kv_base[m]         = cow_enabled_ ? 0 : (s * slot_kv_cap_);
        h_batch_pkt_->slot_ids[m]        = s;
        h_batch_pkt_->gdn_state_ptrs[m]  = (s == 0) ? state_.gdn_state[state_.committed] : extra_slots_[s - 1].gdn_state;
        h_batch_pkt_->gdn_conv_ptrs[m]   = (s == 0) ? state_.gdn_conv[state_.committed]  : extra_slots_[s - 1].gdn_conv;
        h_batch_pkt_->ple_conv_ptrs[m]   = (s == 0) ? state_.ple_conv[state_.committed]  : extra_slots_[s - 1].ple_conv;
        h_batch_pkt_->idx_raw_ptrs[m]    = (s == 0) ? kv_.idx_raw                        : extra_slots_[s - 1].qsa_idx_raw;
        h_batch_pkt_->page_table_ptrs[m] = cow_enabled_
            ? (d_slot_page_tables_ + static_cast<size_t>(s) * static_cast<size_t>(cow_max_pages_))
            : nullptr;
    }
    host_dma_.pack_multi_tokens_host(batch_hists, B, h_batch_pkt_->embed, h_batch_pkt_->ngram_rows);
    if (has_extra_slot) {
        session_prompt_.clear();
        ckpt_sys_.len = ckpt_last_.len = 0;
        stash_ = {};
        guest_ = false;
        consecutive_guests_ = 0;
    }

    const int is_sparse = (max_past >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
    const bool was_cached = (graph_batch_exec_[B][is_sparse] != nullptr);
    if (!was_cached) {
        capture_batch_graph(B, is_sparse);
        graph_misses_.fetch_add(1, std::memory_order_relaxed);
    } else {
        graph_hits_.fetch_add(1, std::memory_order_relaxed);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_batch_pkt_, h_batch_pkt_, sizeof(BatchDecodePacket), cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaEventRecord(ev_batch_dma_, stream_compute_));
    HF_CUDA_CHECK(cudaGraphLaunch(graph_batch_exec_[B][is_sparse], stream_compute_));

    for (int m = 0; m < B; ++m) {
        const int s = slot_ids[m];
        if (s == 0) {
            kv_.seq_len += 1;
            state_.ple_last_ids[0] = state_.ple_last_ids[1];
            state_.ple_last_ids[1] = tokens[m];
        } else {
            auto& es = extra_slots_[s - 1];
            es.seq_len += 1;
            es.ple_last_ids[0] = es.ple_last_ids[1];
            es.ple_last_ids[1] = tokens[m];
        }
    }
    return d_logits_;
}

void HyperFoldEngine::forward_batch_decode(
    const int32_t* slot_ids,
    const int64_t* tokens,
    const SamplingParams* params,
    const uint64_t* step_counters,
    int B,
    int64_t* out_tokens
) {
    const float* logits = forward_batch_decode_logits(slot_ids, tokens, B);
    for (int m = 0; m < B; ++m) {
        launch_sample_single_248k(
            logits + static_cast<size_t>(m) * ModelConfig::VOCAB_SIZE,
            params[m], step_counters[m], d_work_scratch_,
            d_spec_emitted_ + m, stream_compute_);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        out_tokens, d_spec_emitted_, static_cast<size_t>(B) * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
}

void HyperFoldEngine::forward_chunk_all_hidden(const int64_t* tokens, int M) {
    if (!initialized_ || M <= 0 || M > cfg_.max_prefill_chunk) {
        throw std::runtime_error("forward_chunk_all_hidden: invalid M");
    }
    const int past_len = kv_.seq_len;
    std::vector<int64_t> hist(static_cast<size_t>(2 + M));
    hist[0] = state_.ple_last_ids[0];
    hist[1] = state_.ple_last_ids[1];
    for (int i = 0; i < M; ++i) hist[2 + i] = tokens[i];

    if (ple_dma_in_flight_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
        ple_dma_in_flight_ = false;
    }
    const int num_unique = host_dma_.prefetch_tokens_async(
        hist.data(), 2, M, d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
    host_dma_.wait_embed_on_stream(stream_compute_);

    launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M, stream_compute_);
    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            host_dma_.wait_ple_on_stream(stream_compute_);
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                state_, false, d_work_scratch_, cublas_, M, stream_compute_);
            HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
            ple_dma_in_flight_ = true;
        }
        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, past_len, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                nullptr, false, cublas_, false);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, false, d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    launch_gated_residual_mix(
        d_streams_, weights_.final_mixer, pend_y, pend_post,
        d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
    kv_.seq_len += M;
    state_.ple_last_ids[0] = hist[M];
    state_.ple_last_ids[1] = hist[M + 1];
    append_recent_tokens(tokens, M);
}

void HyperFoldEngine::save_checkpoint(RecurrentCheckpoint& c, int len) {
    using R = PrefixRingCache;
    c.buf.resize(R::STATE_TOTAL_BYTES);
    uint8_t* p = c.buf.data();
    const int s = state_.committed;
    HF_CUDA_CHECK(cudaMemcpyAsync(p, state_.gdn_state[s], R::STATE_GDN_BYTES, cudaMemcpyDeviceToHost, stream_compute_));
    p += R::STATE_GDN_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(p, state_.gdn_conv[s], R::STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute_));
    p += R::STATE_GDN_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(p, state_.ple_conv[s], R::STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute_));
    p += R::STATE_PLE_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(p, kv_.idx_raw, R::STATE_IDX_RAW_BYTES, cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    c.ple_last_ids[0] = state_.ple_last_ids[0];
    c.ple_last_ids[1] = state_.ple_last_ids[1];
    c.len = len;
}

void HyperFoldEngine::restore_checkpoint(const RecurrentCheckpoint& c) {
    using R = PrefixRingCache;
    invalidate_live_cursor();
    const uint8_t* p = c.buf.data();
    const int s = state_.committed;
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[s], p, R::STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream_compute_));
    p += R::STATE_GDN_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[s], p, R::STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream_compute_));
    p += R::STATE_GDN_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[s], p, R::STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream_compute_));
    p += R::STATE_PLE_CONV_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw, p, R::STATE_IDX_RAW_BYTES, cudaMemcpyHostToDevice, stream_compute_));
    state_.ple_last_ids[0] = c.ple_last_ids[0];
    state_.ple_last_ids[1] = c.ple_last_ids[1];
}

// Rolls the live KV back to the deepest checkpoint inside the prefix shared with the previous prompt.
// Returns the resumed token count (0 = no usable checkpoint; caller must reset_state()).
// Length resume_session() would resume to for this prompt, without touching anything.
int HyperFoldEngine::session_resume_len(const int64_t* tokens, int M, Hash128 tenant_salt) const {
    if (session_tenant_salt_ != tenant_salt) return 0;
    const int n = std::min<int>(M - 1, static_cast<int>(session_prompt_.size()));
    if (n <= 0) return 0;
    const int lcp = static_cast<int>(std::mismatch(session_prompt_.begin(), session_prompt_.begin() + n, tokens).first -
                                     session_prompt_.begin());
    if (ckpt_last_.len > 0 && ckpt_last_.len <= lcp) return ckpt_last_.len;
    if (ckpt_sys_.len > 0 && ckpt_sys_.len <= lcp) return ckpt_sys_.len;
    return 0;
}

int HyperFoldEngine::resume_session(const int64_t* tokens, int M, Hash128 tenant_salt) {
    if (session_tenant_salt_ != tenant_salt) return 0;
    invalidate_live_cursor();
    // Keep >= 1 token un-resumed so the final forward computes logits.
    const int n = std::min<int>(M - 1, static_cast<int>(session_prompt_.size()));
    const int lcp = static_cast<int>(std::mismatch(session_prompt_.begin(), session_prompt_.begin() + n, tokens).first -
                                     session_prompt_.begin());
    if (ckpt_sys_.len > lcp) ckpt_sys_.len = 0; // its prefix changed
    const RecurrentCheckpoint* c = (ckpt_last_.len > 0 && ckpt_last_.len <= lcp) ? &ckpt_last_
                                 : (ckpt_sys_.len > 0)                           ? &ckpt_sys_ : nullptr;
    if (c == nullptr) return 0;

    const int prev_seq_len = kv_.seq_len;
    disarm_lazy_photon();
    has_photon_gdn_anchor_ = false;
    restore_checkpoint(*c);
    kv_.seq_len = c->len;
    prefix_ring_.invalidate_vram_tracking(kv_.seq_len);
    mtp_kv_.seq_len = std::min(mtp_kv_.seq_len, c->len);
    if (dflash2_.loaded()) dflash2_.set_ctx_len(std::min(dflash2_.ctx_len(), c->len));
    recent_tokens_.clear();
    if (tenant_salt.is_zero() && kv_.kvarn_mode != kvarn::KVarNMode::OFF &&
        prefix_ring_.enabled() && prefix_ring_.tail_slots() > 0) {
        Hash128 h{};
        int base = 0;
        for (; base + PrefixRingCache::BLOCK_TOKENS <= c->len; base += PrefixRingCache::BLOCK_TOKENS) {
            h = blake3_128_chain(h, tokens + base, PrefixRingCache::BLOCK_TOKENS);
        }
        seed_live_cursor(h, base, tokens + base, c->len - base);
    }
    append_recent_tokens(tokens, c->len, /*advance_cursor=*/false);

    // On rollback into or out of Tier-2, invalidate CLOCK-1 VRAM hot cache (so overwritten
    // positions >= c->len cannot serve stale cached blocks) and mirror the last 4,096 Tier-2
    // tokens [max(vram_cap, c->len - 4096) .. c->len) into d_ring_k/v/ks/vs.
    if (tier2_kv_.enabled) {
        if (prev_seq_len > tier2_kv_.vram_token_cap && c->len < prev_seq_len) {
            tier2_kv_.reset_cache(stream_compute_);
        }
        if (c->len > tier2_kv_.vram_token_cap && tier2_kv_.d_ring_k != nullptr) {
            tier2_kv_.sync_local_ring_from_cold(c->len, stream_compute_);
        }
    }

    // The live KV still holds every span the previous turn exacted; only the LazyPHOTON
    // bookkeeping went with the disarm. Without it a resumed turn after a PHOTON prompt
    // reads the coarse middle and never exacts what the new question asks for.
    if (sess_comp_end_ > sess_comp_start_ && photon_.loaded && c->len >= sess_comp_end_) {
        arm_lazy_photon(tokens, M, sess_comp_start_, sess_comp_end_, sess_tiles_, /*replay_spans=*/false);
        lazy_pinned_prefix_ = sess_pinned_prefix_;
        lazy_tenant_salt_   = sess_tenant_salt_;
        if (!sess_anchor_f16_.empty() && d_photon_gdn_anchor_f16_ != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_photon_gdn_anchor_f16_, sess_anchor_f16_.data(), sess_anchor_f16_.size(),
                cudaMemcpyHostToDevice, stream_compute_));
            has_photon_gdn_anchor_ = true;
        }
    }
    return c->len;
}

// A cache-hit turn's version of the PHOTON prefill's Stage 3a/3b: run the last `n` tokens
// of the prompt once with the indexer probe, take the compressed tiles the question
// looks for (top-64 inside the compressed range, so exact blocks cannot crowd them out),
// make them exact, and roll the state back so the caller can run the tokens again.
// Hit counting alone does not reach them at long range: a block has to make the overall
// top-512 to be counted, and at 134K tokens the exact blocks take most of those slots.
void HyperFoldEngine::probe_refresh_for_question(const int64_t* tokens, int pos, int n) {
    if (!lazy_active_ || n <= 0 || kv_.d_exact_blk_mask == nullptr) return;
    const int blk_lo = lazy_comp_start_ / 4;
    const int blk_hi = lazy_comp_end_ / 4;
    const size_t probe_bytes = static_cast<size_t>(blk_hi) * sizeof(float);
    const size_t aux_off = (work_scratch_bytes_ >= (368ULL << 20)) ? (352ULL << 20) : (work_scratch_bytes_ - (12ULL << 20));
    if (blk_hi <= blk_lo || !photon_.loaded || work_scratch_bytes_ <= (304ULL << 20) ||
        probe_bytes > work_scratch_bytes_ - aux_off) {
        return;
    }

    // Snapshot recurrent state + QSA idx_raw at `pos` into the working / saved slots.
    const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
    const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
    const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
    const size_t idx_rw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    const int c_slot = state_.committed;
    const int w_slot = state_.working;
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot],  state_.gdn_conv[c_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot],  state_.ple_conv[c_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved,        kv_.idx_raw,              idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    const int64_t saved_ple_ids[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
    const int saved_kv_len = kv_.seq_len;

    uint8_t* ws = static_cast<uint8_t*>(d_work_scratch_);
    float* d_blk_excess = reinterpret_cast<float*>(ws + aux_off); // disjoint from the forward scratch
    HF_CUDA_CHECK(cudaMemsetAsync(d_blk_excess, 0, probe_bytes, stream_compute_));
    QsaPhotonCoarseHooks probe_hooks{};
    probe_hooks.probe_blk_excess    = d_blk_excess;
    probe_hooks.probe_blk_start     = blk_lo;
    probe_hooks.probe_prefix_blocks = blk_hi;
    probe_hooks.probe_m_start       = std::max(0, n - 128);
    forward_tokens(tokens + pos, n, /*compute_logits=*/false, nullptr, &probe_hooks);

    std::vector<float> h_excess(blk_hi, 0.0f);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_excess.data(), d_blk_excess, probe_bytes, cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // Query-guided tiles, with tiles already exact left out and one peak per neighbourhood.
    const int n_tiles = (lazy_comp_end_ - lazy_comp_start_) / 48;
    struct ScoredTile { float score; int tid; };
    std::vector<ScoredTile> q_tiles;
    for (int t = 0; t < n_tiles; ++t) {
        const int b0 = blk_lo + t * 12;
        if (b0 >= static_cast<int>(lazy_exact_blk_mask_.size()) || lazy_exact_blk_mask_[b0] != 0) continue;
        float sc = 0.0f, mx = 0.0f;
        for (int j = 0; j < 12 && b0 + j < blk_hi; ++j) {
            const float v = h_excess[static_cast<size_t>(b0) + j];
            sc += v;
            if (v > mx) mx = v;
        }
        const float combined = sc + 2.0f * mx;
        if (combined > 1e-6f) q_tiles.push_back({combined, t});
    }
    if (q_tiles.empty()) {
        // Nothing to do: put the state back and leave the tokens for the caller.
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  state_.gdn_conv[w_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  state_.ple_conv[w_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,              kv_.idx_raw_saved,        idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
        state_.ple_last_ids[0] = saved_ple_ids[0];
        state_.ple_last_ids[1] = saved_ple_ids[1];
        kv_.seq_len = saved_kv_len;
        prefix_ring_.invalidate_vram_tracking(saved_kv_len);
        return;
    }
    std::sort(q_tiles.begin(), q_tiles.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.score > b.score; });

    constexpr int kBudget = 12; // 12 tiles = 576 tokens through the span refresh
    std::vector<uint8_t> picked(static_cast<size_t>(n_tiles), 0u);
    std::vector<int> centers;
    std::vector<int> sel;
    for (const ScoredTile& st : q_tiles) {
        const int tid = st.tid;
        bool near = false;
        for (int c : centers) if (std::abs(tid - c) <= 3) { near = true; break; }
        if (near) continue;
        centers.push_back(tid);
        if (!picked[static_cast<size_t>(tid)]) { picked[static_cast<size_t>(tid)] = 1u; sel.push_back(tid); }
        if (centers.size() <= 3) {
            // The lines just above a hit usually carry its header.
            for (int dt : {-2, -1, +1}) {
                const int nt = tid + dt;
                if (nt >= 0 && nt < n_tiles && !picked[static_cast<size_t>(nt)]) { picked[static_cast<size_t>(nt)] = 1u; sel.push_back(nt); }
            }
        }
        if (static_cast<int>(sel.size()) >= kBudget) break;
    }
    if (sel.empty()) return;

    std::sort(sel.begin(), sel.end());
    lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), sel.begin(), sel.end());
    std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
    lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());

    std::vector<int32_t>  starts;
    std::vector<uint32_t> is_head;
    const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
    build_seeded_islands_from_tiles(sel, lazy_comp_start_, lazy_comp_end_ - lazy_comp_start_, max_spans_batch,
                                    starts, is_head, &lazy_exact_blk_mask_);
    refresh_compressed_spans_exact(lazy_prompt_tokens_.data(), starts.data(), is_head.data(),
                                   static_cast<int>(starts.size()), 16);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
        lazy_exact_blk_mask_.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
    if (!guest_) sess_tiles_ = lazy_exact_tiles_;

    // The probe pass and the refresh moved the recurrent state and the tail position:
    // put both back, then the caller runs the tokens again for the answer.
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  state_.gdn_conv[w_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  state_.ple_conv[w_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,              kv_.idx_raw_saved,        idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    state_.ple_last_ids[0] = saved_ple_ids[0];
    state_.ple_last_ids[1] = saved_ple_ids[1];
    kv_.seq_len = saved_kv_len;
    prefix_ring_.invalidate_vram_tracking(saved_kv_len);
}

// What a later in-place resume of this prompt needs to keep LazyPHOTON alive over the
// compressed middle: its token range, the tiles exacted so far and the front anchor
// the span refreshes seed from.
void HyperFoldEngine::remember_session_refinement(bool resumed) {
    if (lazy_active_) {
        sess_comp_start_    = lazy_comp_start_;
        sess_comp_end_      = lazy_comp_end_;
        sess_pinned_prefix_ = lazy_pinned_prefix_;
        sess_tenant_salt_   = lazy_tenant_salt_;
        sess_tiles_         = lazy_exact_tiles_;
        if (has_photon_gdn_anchor_ && d_photon_gdn_anchor_f16_ != nullptr) {
            // Ordered before the checkpoint save that follows: that one synchronizes the stream.
            sess_anchor_f16_.resize(kAnchorBytes);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                sess_anchor_f16_.data(), d_photon_gdn_anchor_f16_, kAnchorBytes,
                cudaMemcpyDeviceToHost, stream_compute_));
        } else {
            sess_anchor_f16_.clear();
        }
    } else if (!resumed) {
        sess_comp_start_ = sess_comp_end_ = 0;
        sess_pinned_prefix_ = 0;
        sess_tenant_salt_ = Hash128{};
        sess_tiles_.clear();
        sess_anchor_f16_.clear();
    }
}

bool HyperFoldEngine::begin_guest(const int64_t* tokens, int M, int footprint, Hash128 tenant_salt) {
    constexpr int B = PrefixRingCache::BLOCK_TOKENS;
    if (!initialized_ || guest_ || cfg_.photon_mode_b || tier2_kv_.enabled || !cfg_.session_resume || session_prompt_.empty() ||
        ckpt_last_.len <= 0 || ckpt_sys_.len <= 0) return false;

    const int sess_len = static_cast<int>(session_prompt_.size());
    const int n = std::min<int>(M, sess_len);
    const int lcp = static_cast<int>(std::mismatch(session_prompt_.begin(), session_prompt_.begin() + n, tokens).first -
                                     session_prompt_.begin());
    if (session_tenant_salt_ == tenant_salt && lcp >= ckpt_sys_.len) {
        consecutive_guests_ = 0;
        return false; // same agent/tenant: this request continues the session
    }

    if (!should_run_as_guest(sess_len, M, footprint, cfg_.photon_threshold, consecutive_guests_)) {
        consecutive_guests_ = 0;
        return false; // incoming request takes over the session slot
    }

    const int protect = std::min(footprint, sess_len);
    const int chunks = (protect + B - 1) / B;
    if (chunks * B > kv_.max_tokens) return false;

    auto* stage = static_cast<uint8_t*>(d_work_scratch_);
    stash_.kv.resize(static_cast<size_t>(chunks) * PrefixRingCache::KV_CHUNK_BYTES);
    for (int c = 0; c < chunks; ++c) {
        kv_chunk_pack(kv_, c * B, stage, stream_compute_);
        HF_CUDA_CHECK(cudaMemcpyAsync(stash_.kv.data() + static_cast<size_t>(c) * PrefixRingCache::KV_CHUNK_BYTES,
                                      stage, PrefixRingCache::KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    stash_.kv_chunks = chunks;
    stash_.sys = std::exchange(ckpt_sys_, RecurrentCheckpoint{});
    stash_.last = std::exchange(ckpt_last_, RecurrentCheckpoint{});
    stash_.prompt = std::exchange(session_prompt_, std::vector<int64_t>{});
    stash_.tenant_salt = std::exchange(session_tenant_salt_, Hash128{});
    stash_.sess_comp_start = std::exchange(sess_comp_start_, 0);
    stash_.sess_comp_end   = std::exchange(sess_comp_end_, 0);
    stash_.sess_pinned_prefix = std::exchange(sess_pinned_prefix_, 0);
    stash_.sess_tenant_salt   = std::exchange(sess_tenant_salt_, Hash128{});
    stash_.sess_tiles      = std::exchange(sess_tiles_, std::vector<int>{});
    stash_.sess_anchor     = std::exchange(sess_anchor_f16_, std::vector<uint8_t>{});
    guest_ = true;
    ++consecutive_guests_;
    std::fprintf(stderr, "[Session] guest request (%d tokens, shares %d with the session, guest #%d): %d-token session kept\n",
                 M, lcp, consecutive_guests_, static_cast<int>(stash_.prompt.size()));
    return true;
}

void HyperFoldEngine::end_guest() {
    if (!guest_) return;
    guest_ = false;
    constexpr int B = PrefixRingCache::BLOCK_TOKENS;
    try {
        auto* stage = static_cast<uint8_t*>(d_work_scratch_);
        for (int c = 0; c < stash_.kv_chunks; ++c) {
            HF_CUDA_CHECK(cudaMemcpyAsync(stage, stash_.kv.data() + static_cast<size_t>(c) * PrefixRingCache::KV_CHUNK_BYTES,
                                          PrefixRingCache::KV_CHUNK_BYTES, cudaMemcpyHostToDevice, stream_compute_));
            kv_chunk_unpack(kv_, c * B, stage, stream_compute_);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        ckpt_sys_ = std::move(stash_.sys);
        ckpt_last_ = std::move(stash_.last);
        session_prompt_ = std::move(stash_.prompt);
        session_tenant_salt_ = std::exchange(stash_.tenant_salt, Hash128{});
        sess_comp_start_ = std::exchange(stash_.sess_comp_start, 0);
        sess_comp_end_   = std::exchange(stash_.sess_comp_end, 0);
        sess_pinned_prefix_ = std::exchange(stash_.sess_pinned_prefix, 0);
        sess_tenant_salt_   = std::exchange(stash_.sess_tenant_salt, Hash128{});
        sess_tiles_      = std::move(stash_.sess_tiles);
        sess_anchor_f16_ = std::move(stash_.sess_anchor);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Session] failed to restore session after guest request, dropping it: %s\n", e.what());
        reset_state();
        invalidate_live_cursor();
        prefix_ring_.invalidate_vram_tracking(0);
    }
    stash_ = SessionStash{};
    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    // The guest rewrote everything not covered by the session: re-arm from the checkpoints on the next resume.
    disarm_lazy_photon();
    has_photon_gdn_anchor_ = false;
    mtp_kv_.reset();
    mtp_kv_.reset_ring(stream_compute_);
    recent_tokens_.clear();
}

int HyperFoldEngine::prefill_with_prefix_cache(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    bool save_imprints,
    bool use_prefix_cache,
    int pinned_prefix,
    Hash128 tenant_salt
) {
    if (!initialized_ || M <= 0) return 0;
    if (weights_.mtp_nanospec.valid()) {
        weights_.mtp_nanospec.ingest_tokens(tokens, M, stream_compute_);
    }
    const bool has_visuals = host_dma_.has_visual_embedding_override();

    // Mode B compaction breaks the token<->KV position mapping, so nothing is resumable there.
    // A guest request must leave the stashed session untouched, so it neither resumes nor checkpoints.
    // With Tier-2 spillover the prefix a resume rolls back to may sit outside VRAM, and a guest
    // packs KV pages out of VRAM: neither path has been exercised there, so both stay off.
    // When `use_prefix_cache` is false (multimodal visual requests), skip both ring cache AND
    // session resume/checkpointing so visual embeddings never collide with cached text KV and
    // always consume `visual_override_cursor_` strictly from token 0.
    const bool resumable = use_prefix_cache && !cfg_.photon_mode_b && !guest_ && !tier2_kv_.enabled && cfg_.session_resume;

    // Two things can stand in for a re-prefill: a recurrent checkpoint of the live
    // session (no DMA) and a ring leaf (host -> GPU). Take the one that reaches deeper.
    // Restoring 2,048 more tokens costs about a millisecond of DMA, prefilling them
    // again a good deal more, and both paths keep what PHOTON made exact.
    const int resume_len = resumable ? session_resume_len(tokens, M, tenant_salt) : 0;
    if (!(resumable && resume_len > 0)) {
        capture_live_tail_if_eligible();
    }
    Hash128 hit_hash{};
    PrefixRingCache::TailMatch tail_match{};
    int ring_len = 0;
    if (use_prefix_cache && prefix_ring_.enabled() && M > PrefixRingCache::BLOCK_TOKENS && resume_len < M - 1) {
        ring_len = prefix_ring_.lookup_longest_prefix(
            tokens, M, hit_hash,
            (has_visuals || !tenant_salt.is_zero()) ? nullptr : &tail_match,
            pinned_prefix, tenant_salt);
    }
    const bool use_ring = use_prefix_cache && (ring_len > resume_len);
    const bool use_tail = use_ring && tail_match.slot >= 0 && tail_match.full_len == ring_len;

    int restored = 0;
    Hash128 cur_hash{};
    PrefixRingCache::LeafInfo leaf{};
    std::vector<uint8_t> restored_exact_mask;
    active_gdn_ckpt_root_ = compute_gdn_ckpt_root(tokens, M, tenant_salt);
    struct CaptureGuard {
        PrefixRingCache& ring;
        bool active;
        CaptureGuard(PrefixRingCache& r, bool on) : ring(r), active(on) {
            if (active) ring.begin_capture_session();
        }
        ~CaptureGuard() {
            if (active) ring.end_capture_session();
        }
    } capture_guard(prefix_ring_, save_imprints && prefix_ring_.enabled());
    if (use_prefix_cache && use_ring) {
        const bool need_photon_anchor =
            !use_tail && ring_len > 0 && photon_.loaded && !cfg_.photon_mode_b &&
            prefix_ring_.leaf_info(hit_hash, leaf) && leaf.comp_end > leaf.comp_start;
        reset_state(/*skip_state_reset=*/!need_photon_anchor);
        if (ring_len > 0) {
            if (use_tail) {
                restored = prefix_ring_.restore_prefix(
                    tail_match.base_hash, state_, kv_, d_work_scratch_, host_dma_.dma_stream(), stream_compute_,
                    &leaf, &restored_exact_mask, /*skip_state_copy=*/true,
                    tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                if (restored > 0 && prefix_ring_.restore_tail(
                        tail_match, state_, kv_, d_work_scratch_, stream_compute_)) {
                    restored = tail_match.full_len;
                    cur_hash = tail_match.base_hash;
                    if (!restored_exact_mask.empty()) {
                        const size_t need = static_cast<size_t>((restored + 3) / 4);
                        if (restored_exact_mask.size() < need) restored_exact_mask.resize(need, 1u);
                    }
                    if (tenant_salt.is_zero()) {
                        seed_live_cursor(tail_match.base_hash, tail_match.aligned_len,
                                         tokens + tail_match.aligned_len, restored - tail_match.aligned_len);
                    }
                    append_recent_tokens(tokens, restored, /*advance_cursor=*/false);
                } else {
                    reset_state();
                    restored = 0;
                    hit_hash = Hash128{};
                }
            } else {
                // The leaf's compressed middle needs the front anchor for its span refreshes,
                // and resolving it has to precede the restore (see resolve_photon_anchor).
                if (need_photon_anchor) {
                    resolve_photon_anchor(tokens, leaf.comp_start, pinned_prefix, tenant_salt);
                }
                restored = prefix_ring_.restore_prefix(
                    hit_hash, state_, kv_, d_work_scratch_, host_dma_.dma_stream(), stream_compute_,
                    &leaf, &restored_exact_mask, /*skip_state_copy=*/false,
                    tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                if (restored > 0) {
                    cur_hash = hit_hash;
                    if (tenant_salt.is_zero()) {
                        seed_live_cursor(hit_hash, restored, tokens + restored, 0);
                    }
                    append_recent_tokens(tokens, restored, /*advance_cursor=*/false);
                } else {
                    reset_state();
                }
            }
            if (restored > 0) {
                // Keep restored system/tools prefix boundaries pinned against multi-user eviction
                const int pin_limit = std::min(restored, pinned_prefix);
                if (pin_limit >= PrefixRingCache::BLOCK_TOKENS) {
                    Hash128 ph{};
                    for (int b = PrefixRingCache::BLOCK_TOKENS; b <= pin_limit; b += PrefixRingCache::BLOCK_TOKENS) {
                        ph = blake3_128_chain(ph, tokens + (b - PrefixRingCache::BLOCK_TOKENS),
                                              PrefixRingCache::BLOCK_TOKENS);
                        prefix_ring_.pin_boundary(ph);
                    }
                }
                if (dflash2_.loaded()) dflash2_.invalidate_prefix(restored);
            }
        }
    } else if (resume_len > 0) {
        restored = resume_session(tokens, M, tenant_salt);
        if (restored <= 0) reset_state();
    } else {
        reset_state();
    }
    // Issue #33 PrefixRing / post-guest MTP Catch-Up: align MTP KV logical position to
    // `restored` in sliding-ring mode (unpopulated prefix slots stay -1 and are skipped by
    // qsa_ring_slot_valid) so the new turn's suffix populates MTP KV at exact RoPE positions
    // [restored .. M-1] with 0 ms extra prefill overhead!
    if (restored > 0 && weights_.mtp.loaded && mtp_catchup_enabled() &&
        mtp_kv_.ring_enabled() && mtp_kv_.seq_len == 0) {
        mtp_kv_.seq_len = restored;
        mtp_kv_.ring_wrapped_flag = 1;
        HF_CUDA_CHECK(cudaMemsetAsync(mtp_kv_.idx_raw, 0, 4 * 128 * sizeof(half), stream_compute_));
    }
    if (restored == 0 && tenant_salt.is_zero()) {
        seed_live_cursor(Hash128{}, 0, nullptr, 0);
    }
    // Only the in-place route is a resume. A ring restore also reuses tokens, but it is a
    // fresh request: it has to rebuild what the leaf's KV lacks and may capture new leaves.
    const bool resumed = restored > 0 && !use_ring;
    // KV is about to diverge from the previous prompt; both are re-armed once this prefill completes.
    session_prompt_.clear();
    session_tenant_salt_ = Hash128{};
    ckpt_last_.len = 0;

    // The ring hash chain starts at block 0, so it cannot continue from an arbitrary in-place resume point.
    const bool ring_capture = save_imprints && prefix_ring_.enabled() && !resumed;

    // 256-token prompt sub-tail snapshot: captures a second tail snapshot a few tiles before
    // the prompt end, so a near-end branch (<think> stripped / next turn label) still hits
    // Ring instead of re-prefilling the final 320..2047 tokens. Default ON; env 0 disables.
    static const bool prompt_subtail_on = []() {
        if (const char* s = std::getenv("NEFON_PREFIX_PROMPT_SUBTAIL")) return std::atoi(s) != 0;
        return true;
    }();

    // A leaf written by a PHOTON prefill restores a prefix whose middle is still
    // compressed. With per-chunk exact_mask write-back (kv_has_exact_mask == true),
    // arm_lazy_photon_from_leaf restores the exact mask with ZERO span replay!
    const bool leaf_has_compressed_middle =
        !resumed && (restored > 0) && photon_.loaded && !cfg_.photon_mode_b && leaf.comp_end > leaf.comp_start;
    if (leaf_has_compressed_middle) {
        arm_lazy_photon_from_leaf(tokens, M, leaf, &restored_exact_mask);
        lazy_pinned_prefix_ = pinned_prefix;
        lazy_tenant_salt_   = tenant_salt;
    }

    // Window at the end of the prompt that is measured for the question before the answer
    // starts (same size as the PHOTON prefill's probe).
    constexpr int kProbeWindow = 256;

    // Exact 1x prefill of [from, to) in 2,048-token chunks, capturing ring boundaries along the way.
    auto exact_range = [&](int from, int to, bool logits, bool pin_boundaries = false) {
        int pos = from;
        while (pos < to) {
            const int next_boundary = ((pos / PrefixRingCache::BLOCK_TOKENS) + 1) * PrefixRingCache::BLOCK_TOKENS;
            const int end_pos = std::min(to, (ring_capture && next_boundary < M) ? next_boundary : to);
            const bool computes_logits = logits && end_pos == M;
            if (computes_logits && lazy_active_ && (end_pos - pos) > 4) {
                // PHOTON-DSA / v4: Multi-turn incremental exact-segment upgrade BEFORE running the new turn's tokens!
                static const bool dsa_turn_on = (std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0);
                static const bool v4_turn_on  = (std::getenv("HF_PHOTON_V4") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4")) != 0);
                static const int dsa_turn_budget = []() {
                    const char* s = std::getenv("HF_PHOTON_DSA_TURN_BUDGET");
                    return s ? std::atoi(s) : 108;
                }();
                static const bool dsa_turn_dbg = (std::getenv("HF_PHOTON_DSA_DEBUG") != nullptr);
                static const int v4_turn_budget = []() {
                    const char* s = std::getenv("HF_PHOTON_V4_TURN_BUDGET");
                    return s ? std::atoi(s) : 96;
                }();
                static const int v4_turn_fwd = []() {
                    const char* s = std::getenv("HF_PHOTON_V4_FWD");
                    return s ? std::atoi(s) : 12;
                }();
                static const int v4_turn_back = []() {
                    const char* s = std::getenv("HF_PHOTON_V4_BACK");
                    return s ? std::atoi(s) : 2;
                }();
                static const bool v4_turn_dbg = (std::getenv("HF_PHOTON_V4_DEBUG") != nullptr);
                if ((dsa_turn_on || v4_turn_on) && (dsa_turn_on ? dsa_turn_budget : v4_turn_budget) > 0 &&
                    lazy_comp_end_ > lazy_comp_start_ &&
                    !lazy_prompt_tokens_.empty() && kv_.d_exact_blk_mask != nullptr) {
                    const int comp_len = lazy_comp_end_ - lazy_comp_start_;
                    const int n_tiles = comp_len / 48;
                    if (n_tiles > 0 && static_cast<int>(lazy_prompt_tokens_.size()) >= lazy_comp_end_) {
                        std::vector<uint8_t> already(static_cast<size_t>(n_tiles), 0u);
                        for (int t : lazy_exact_tiles_) {
                            if (t >= 0 && t < n_tiles) already[t] = 1u;
                        }
                        std::vector<int> new_tiles = dsa_turn_on
                            ? photon_dsa_select_segments(
                                lazy_prompt_tokens_.data(), lazy_comp_start_, comp_len,
                                tokens + pos, end_pos - pos,
                                already, dsa_turn_budget, /*is_warm_turn=*/true, dsa_turn_dbg)
                            : photon_v4_select_bm25_tiles(
                                lazy_prompt_tokens_.data(), lazy_comp_start_, comp_len,
                                tokens + pos, end_pos - pos,
                                already, v4_turn_budget, v4_turn_back, v4_turn_fwd);
                        if (!next_pinned_exact_ranges_.empty()) {
                            std::vector<uint8_t> in_new(static_cast<size_t>(n_tiles), 0u);
                            for (int t : new_tiles) if (t >= 0 && t < n_tiles) in_new[t] = 1u;
                            for (const auto& iv : next_pinned_exact_ranges_) {
                                const int t0 = std::max(0, (iv.first - lazy_comp_start_) / 48);
                                const int t1 = std::min(n_tiles, (iv.second - lazy_comp_start_ + 47) / 48);
                                for (int t = t0; t < t1; ++t) {
                                    if (!already[t] && !in_new[t]) {
                                        in_new[t] = 1u;
                                        new_tiles.push_back(t);
                                    }
                                }
                            }
                            std::sort(new_tiles.begin(), new_tiles.end());
                            next_pinned_exact_ranges_.clear();
                        }
                        if (!new_tiles.empty()) {
                            const size_t gdn_st_b = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
                            const size_t gdn_cv_b = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
                            const size_t ple_cv_b = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
                            const size_t idx_rw_b = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
                            const int cs = state_.committed, ws_slot = state_.working;
                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[ws_slot], state_.gdn_state[cs], gdn_st_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[ws_slot],  state_.gdn_conv[cs],  gdn_cv_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[ws_slot],  state_.ple_conv[cs],  ple_cv_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved,         kv_.idx_raw,          idx_rw_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            const int64_t s_ple[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
                            const int s_kvl = kv_.seq_len;

                            std::vector<int32_t> st; std::vector<uint32_t> ih;
                            const int max_sb = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
                            build_seeded_islands_from_tiles(new_tiles, lazy_comp_start_, comp_len, max_sb, st, ih, &lazy_exact_blk_mask_);
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
                                lazy_exact_blk_mask_.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
                            refresh_compressed_spans_exact(lazy_prompt_tokens_.data(), st.data(), ih.data(), static_cast<int>(st.size()), 16);
                            writeback_dirty_photon_chunks(lazy_prompt_tokens_.data(), st.data(), static_cast<int>(st.size()));

                            lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), new_tiles.begin(), new_tiles.end());
                            std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
                            lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());
                            if (!guest_) sess_tiles_ = lazy_exact_tiles_;

                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[cs], state_.gdn_state[ws_slot], gdn_st_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[cs],  state_.gdn_conv[ws_slot],  gdn_cv_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[cs],  state_.ple_conv[ws_slot],  ple_cv_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,          kv_.idx_raw_saved,         idx_rw_b, cudaMemcpyDeviceToDevice, stream_compute_));
                            state_.ple_last_ids[0] = s_ple[0];
                            state_.ple_last_ids[1] = s_ple[1];
                            kv_.seq_len = s_kvl;
                            prefix_ring_.invalidate_vram_tracking(s_kvl);
                            if (v4_turn_dbg || dsa_turn_dbg) {
                                int n_isl = 0; for (uint32_t h : ih) if (h) ++n_isl;
                                std::fprintf(stderr, "[PHOTON-%s] turn-resume: new_tiles=%zu total_exact=%zu/%d chunks64=%zu islands=%d qlen=%d\n",
                                             dsa_turn_on ? "DSA" : "V4",
                                             new_tiles.size(), lazy_exact_tiles_.size(), n_tiles, st.size(), n_isl, end_pos - pos);
                            }
                        }
                    }
                }
                if (dsa_turn_on) {
                    // O(n) single-pass forward (ZERO 2x rollback overhead!) since DSA already upgraded
                    // coherent missing segments BEFORE prefilling the new turn!
                    forward_tokens(tokens + pos, end_pos - pos, true, nullptr);
                } else {
                    const int probe_n = std::min(kProbeWindow, end_pos - pos);
                    const int head_n = (end_pos - pos) - probe_n;
                    if (head_n > 0) {
                        forward_tokens(tokens + pos, head_n, /*compute_logits=*/false, nullptr);
                        // What the head of the suffix attended most is worth a first burst.
                        lazy_decode_steps_ = 3; // the next check fires (step 4)
                        maybe_lazy_refresh_decode();
                        if (lazy_triggers_used_ == 0) {
                            lazy_decode_steps_ = 0; // nothing qualified yet: keep the decode-step-2 check
                        }
                    }
                    // The last tokens carry the question. Measure what they look for inside
                    // the compressed middle, make that exact, then run them again for the answer.
                    probe_refresh_for_question(tokens, end_pos - probe_n, probe_n);
                    forward_tokens(tokens + end_pos - probe_n, probe_n, true, nullptr);
                }
                // Reset prefill/probe hit counters so decode-time LazyPHOTON only responds to
                // fresh decode attention shifts rather than stale prefill queries.
                if (lazy_active_ && kv_.d_unexact_blk_hits != nullptr) {
                    const int blk_lo = lazy_comp_start_ / 4;
                    const int blk_hi = std::min(kv_.max_blocks, lazy_comp_end_ / 4);
                    if (blk_hi > blk_lo) {
                        HF_CUDA_CHECK(cudaMemsetAsync(
                            kv_.d_unexact_blk_hits + blk_lo, 0,
                            static_cast<size_t>(blk_hi - blk_lo) * sizeof(uint32_t), stream_compute_));
                    }
                    lazy_decode_steps_ = 0;
                }
            } else {
                bool split_tail = false;
                if (computes_logits && end_pos == M && ring_capture && prompt_subtail_on &&
                    !guest_ && !has_visuals && !cfg_.photon_mode_b && !tier2_kv_.enabled &&
                    !lazy_active_ && tenant_salt.is_zero() && kv_.kvarn_mode != kvarn::KVarNMode::OFF &&
                    prefix_ring_.enabled() && prefix_ring_.tail_slots() > 0 && save_imprints) {
                    const int aligned = (M / PrefixRingCache::BLOCK_TOKENS) * PrefixRingCache::BLOCK_TOKENS;
                    const int rem = M - aligned;
                    if (aligned >= PrefixRingCache::BLOCK_TOKENS && rem > 320 && rem < PrefixRingCache::BLOCK_TOKENS) {
                        const int sub_end = aligned + ((rem - 1) / 256) * 256;
                        if (restored < sub_end && pos >= aligned && pos < sub_end && sub_end < M) {
                            // Run up to sub_end, snapshot [aligned, sub_end) + state, then finish with logits at M.
                            forward_tokens(tokens + pos, sub_end - pos, /*compute_logits=*/false, nullptr);
                            prefix_ring_.capture_tail(cur_hash, aligned, sub_end, tokens + aligned,
                                                      state_, kv_, d_work_scratch_, stream_compute_);
                            forward_tokens(tokens + sub_end, M - sub_end, /*compute_logits=*/true, nullptr);
                            split_tail = true;
                        }
                    }
                }
                if (!split_tail) {
                    forward_tokens(tokens + pos, end_pos - pos, computes_logits, nullptr);
                }
            }
            if (ring_capture && end_pos == next_boundary && end_pos < M) {
                Hash128 parent_h = cur_hash;
                Hash128 eff_parent = parent_h;
                const int blk_start = end_pos - PrefixRingCache::BLOCK_TOKENS;
                if (!tenant_salt.is_zero() && blk_start <= pinned_prefix && pinned_prefix < end_pos) {
                    eff_parent.hi ^= tenant_salt.hi;
                    eff_parent.lo ^= tenant_salt.lo;
                }
                cur_hash = blake3_128_chain(eff_parent, tokens + blk_start,
                                            PrefixRingCache::BLOCK_TOKENS);
                // A leaf written on top of a restored PHOTON leaf inherits its compressed
                // middle, so it must carry the same range. Supersede parent's unpinned intermediate
                // state slot so 200K+ growing conversations occupy ~2-7 state slots instead of 100.
                const bool should_pin = pin_boundaries || (end_pos <= pinned_prefix);
                const bool supersede_parent = !should_pin && (end_pos > pinned_prefix);
                prefix_ring_.capture_boundary(
                    parent_h, cur_hash, end_pos, state_, kv_, d_work_scratch_, stream_compute_,
                    leaf.comp_start, leaf.comp_end, should_pin, supersede_parent,
                    /*chunk_exact_blk_mask_512=*/nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                if (leaf_has_compressed_middle) {
                    if (!lazy_exact_tiles_.empty()) {
                        prefix_ring_.attach_tiles(cur_hash, lazy_exact_tiles_);
                    }
                    if (leaf.kv_has_exact_mask || !lazy_exact_blk_mask_.empty()) {
                        prefix_ring_.mark_leaf_exact_mask_live(cur_hash);
                    }
                }
            }
            pos = end_pos;
        }
    };

    int pos = restored;
    // System/tools prefix: ALWAYS exact 1x when PHOTON is loaded (even without --session-resume
    // or on guest requests!), so PHOTON never blurs tool schemas. Boundaries inside pinned_prefix
    // are pinned in PrefixRing, and checkpointed when resumable.
    if (pinned_prefix > pos && pinned_prefix < M &&
        (resumable || (use_prefix_cache && photon_.loaded && !cfg_.photon_mode_b))) {
        exact_range(pos, pinned_prefix, false, /*pin_boundaries=*/true);
        if (resumable) save_checkpoint(ckpt_sys_, pinned_prefix);
        pos = pinned_prefix;
    }

    if (use_prefix_cache && photon_.loaded && (M - pos) >= cfg_.photon_threshold) {
        // PHOTON tiling assumes a 4-token-aligned start; resume/pin points are arbitrary.
        const int aligned = (pos + 7) & ~7;
        if (aligned > pos) {
            exact_range(pos, aligned, false);
            pos = aligned;
        }
        prefill_photon_post_l2_range(tokens, M, pos, compute_logits, pinned_prefix, tenant_salt);
    } else {
        exact_range(pos, M, compute_logits);
    }

    if (resumable) {
        remember_session_refinement(resumed);
        session_prompt_.assign(tokens, tokens + M);
        session_tenant_salt_ = tenant_salt;
        // Save end-of-prompt recurrent checkpoint for both exact and PHOTON sessions.
        // For PHOTON sessions, resume_session() re-arms LazyPHOTON over the live KV (preserving
        // every previously exacted span with 0 DMA and 0 span replay) and exact_range() runs
        // PHOTON-DSA / probe_refresh_for_question() on the new turn's suffix before decoding.
        save_checkpoint(ckpt_last_, M);
    }
    last_turn_had_visuals_ = has_visuals;
    return restored;
}

const float* HyperFoldEngine::prefill_photon_post_l2(
    const int64_t* tokens,
    int M,
    bool compute_logits
) {
    return prefill_photon_post_l2_range(tokens, M, 0, compute_logits);
}

void HyperFoldEngine::refresh_compressed_spans_exact(
    const int64_t* full_tokens,
    const int32_t* span_starts_64,
    const uint32_t* span_is_island_head,
    int num_spans,
    int halo_tokens,
    int max_spans_override
) {
    if (num_spans <= 0 || full_tokens == nullptr || span_starts_64 == nullptr) return;
    constexpr int SPAN_LEN = 64;
    const Tier2ColdKvPool* t2 = tier2_kv_.enabled ? &tier2_kv_ : nullptr;
    uint8_t* ws = static_cast<uint8_t*>(d_work_scratch_);
    int32_t* d_span_starts = reinterpret_cast<int32_t*>(ws + (work_scratch_bytes_ - 4096ULL)); // tail of scratch: disjoint even at M=2048!
    int max_spans_per_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / SPAN_LEN));
    if (max_spans_override > 0) max_spans_per_batch = std::min(max_spans_per_batch, max_spans_override);

    int s_off = 0;
    while (s_off < num_spans) {
        int batch_n = std::min(max_spans_per_batch, num_spans - s_off);
        // Never split a contiguous multi-chunk island across a batch boundary when avoidable!
        if (span_is_island_head != nullptr && (s_off + batch_n) < num_spans &&
            span_is_island_head[s_off + batch_n] == 0u) {
            int cut = batch_n;
            while (cut > 1 && span_is_island_head[s_off + cut] == 0u) {
                --cut;
            }
            if (span_is_island_head[s_off + cut] != 0u) {
                batch_n = cut;
            }
        }
        static const bool v4_ckpt_on =
            (std::getenv("HF_PHOTON_V4_CKPT") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_CKPT")) != 0) ||
            (std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0);
        GdnCkptBucket* ckpt_bucket = (v4_ckpt_on && d_photon_gdn_anchor_f16_ != nullptr)
            ? find_gdn_ckpt_bucket(active_gdn_ckpt_root_)
            : nullptr;
        if (ckpt_bucket != nullptr && !ckpt_bucket->items.empty()) {
            const auto& items = ckpt_bucket->items;
            auto find_ckpt = [&](int p) -> int {
                int best = 0;
                for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                    if (items[i].pos <= p) best = i;
                    else break;
                }
                return best;
            };
            const int c0 = find_ckpt(span_starts_64[s_off]);
            if (span_is_island_head != nullptr) {
                for (int i = 1; i < batch_n; ++i) {
                    if (span_is_island_head[s_off + i] != 0u && find_ckpt(span_starts_64[s_off + i]) != c0) {
                        batch_n = i;
                        break;
                    }
                }
            }
            const auto& item = items[c0];
            const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                        DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            const size_t anchor_bytes = anchor_elems * sizeof(half);
            if (item.on_disk) {
                if (gdn_ckpt_io_buf_.size() != anchor_elems) gdn_ckpt_io_buf_.resize(anchor_elems);
                if (prefix_ring_.disk_spill().read_gdn_ckpt(ckpt_bucket->root, item.pos,
                                                            gdn_ckpt_io_buf_.data(), anchor_bytes)) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_photon_gdn_anchor_f16_, gdn_ckpt_io_buf_.data(),
                        anchor_bytes, cudaMemcpyHostToDevice, stream_compute_));
                    has_photon_gdn_anchor_ = true;
                }
            } else if (!item.f16.empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_photon_gdn_anchor_f16_, item.f16.data(),
                    item.f16.size() * sizeof(half),
                    cudaMemcpyHostToDevice, stream_compute_));
                has_photon_gdn_anchor_ = true;
            }
        }
        uint32_t batch_rmask = 0xFFFFFFFFu;
        if (span_is_island_head != nullptr) {
            batch_rmask = 1u; // chunk 0 of each batch always starts from stationary anchor seed!
            for (int i = 1; i < batch_n; ++i) {
                if (span_is_island_head[s_off + i] != 0u) {
                    batch_rmask |= (1u << i);
                }
            }
        }

        const int M_batch = batch_n * SPAN_LEN;
        const int32_t* batch_starts = span_starts_64 + s_off;

        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        const int num_unique = host_dma_.prefetch_spans_async(
            full_tokens, batch_starts, batch_n, SPAN_LEN,
            d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_);
        host_dma_.wait_embed_on_stream(stream_compute_);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_span_starts, batch_starts, static_cast<size_t>(batch_n) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_compute_));

        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M_batch, stream_compute_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        int max_end = 0;
        for (int i = 0; i < batch_n; ++i) max_end = std::max(max_end, batch_starts[i] + SPAN_LEN);

        QsaPhotonCoarseHooks span_hooks{};
        span_hooks.span_starts_64   = d_span_starts;
        span_hooks.num_spans_64     = batch_n;
        span_hooks.max_span_end_pos = max_end;
        span_hooks.span_halo_tokens = halo_tokens;
        span_hooks.span_reset_mask  = batch_rmask;

        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, M_batch, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                host_dma_.wait_ple_on_stream(stream_compute_);
                launch_ple_engram_forward(
                    d_streams_, weights_.ple,
                    d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, /*speculative_verify=*/false,
                    d_work_scratch_, cublas_, M_batch, stream_compute_,
                    /*reset_per_64=*/true, batch_rmask);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;
            }

            const auto& lw = weights_.layers[l];
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M_batch, stream_compute_);

            if (lw.is_qsa) {
                launch_qsa_forward(
                    d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                    kv_, /*past_len=*/0, d_sublayer_y_, d_work_scratch_, M_batch, stream_compute_,
                    nullptr, false, cublas_, false, &span_hooks, t2);
            } else {
                const int gdn_ord = ModelConfig::gdn_layer_ordinal(l);
                const half* s_anchor_l = (has_photon_gdn_anchor_ && d_photon_gdn_anchor_f16_ != nullptr)
                    ? (d_photon_gdn_anchor_f16_ + static_cast<size_t>(gdn_ord) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS)
                    : nullptr;
                launch_gdn_forward(
                    d_mixed_, lw.gdn, gdn_ord,
                    state_, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, M_batch, stream_compute_,
                    nullptr, nullptr, nullptr, nullptr,
                    /*reset_per_64=*/true, batch_rmask, s_anchor_l);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            if (l + 1 < ModelConfig::NUM_LAYERS) {
                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, M_batch, stream_compute_);
                run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M_batch);
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);
            }
        }
        s_off += batch_n;
    }
    // Note: Stage 3b surgically invalidates each refreshed span's blocks inside launch_qsa_forward
    // right after writing exact 1x KV to Tier-2 DRAM — keeping ~99% of CLOCK-1 warm for Token #1 of decode!
}

void HyperFoldEngine::maybe_lazy_refresh_decode() {
    if (!lazy_active_ || kv_.d_unexact_blk_hits == nullptr || kv_.d_exact_blk_mask == nullptr) return;
    ++lazy_decode_steps_;

    // Check after early CoT onset (step 4), then every 20 decode steps (bounded bursts!).
    // Require concentrated peak-block attention (not scattered speculative-verify noise) so
    // turns already covered by Stage 3b / probe_refresh_for_question incur 0 ms decode stalls.
    const int MAX_LAZY_TRIGGERS   = lazy_max_triggers_;
    const int MAX_TILES_PER_BURST = lazy_max_tiles_burst_;
    constexpr uint32_t TILE_HIT_THRESHOLD = 48u;
    constexpr uint32_t PEAK_BLK_THRESHOLD = 12u;
    static const bool v4_keep_mask = (std::getenv("HF_PHOTON_V4_MASK") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_MASK")) != 0);
    if (MAX_LAZY_TRIGGERS <= 0 || lazy_triggers_used_ >= MAX_LAZY_TRIGGERS) {
        if (!v4_keep_mask) disarm_lazy_photon();
        return;
    }
    if (lazy_decode_steps_ != 4 && (lazy_decode_steps_ < 4 || ((lazy_decode_steps_ - 4) % 20) != 0)) return;

    const int blk_lo = lazy_comp_start_ / 4;
    const int blk_hi = std::min(kv_.max_blocks, lazy_comp_end_ / 4);
    const int n_blks = blk_hi - blk_lo;
    const int n_tiles = n_blks / 12; // 12 blocks = 48 tokens per refreshable tile!
    if (n_tiles <= 0) {
        disarm_lazy_photon();
        return;
    }

    std::vector<uint32_t> h_hits(static_cast<size_t>(n_blks), 0u);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        h_hits.data(), kv_.d_unexact_blk_hits + blk_lo,
        static_cast<size_t>(n_blks) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    struct CandTile { uint32_t score; int tid; };
    std::vector<CandTile> cands;
    int remaining_unexact = 0;
    for (int t = 0; t < n_tiles; ++t) {
        const int b0 = blk_lo + t * 12;
        if (lazy_exact_blk_mask_[b0] != 0) continue;
        ++remaining_unexact;
        uint32_t sc = 0;
        uint32_t mx = 0;
        for (int j = 0; j < 12; ++j) {
            const uint32_t v = h_hits[t * 12 + j];
            sc += v;
            if (v > mx) mx = v;
        }
        if (sc >= TILE_HIT_THRESHOLD && mx >= PEAK_BLK_THRESHOLD) cands.push_back({sc + 2u * mx, t});
    }
    if (remaining_unexact == 0) {
        disarm_lazy_photon();
        return;
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const CandTile& a, const CandTile& b) { return a.score > b.score; });
    const int pick_n = std::min(MAX_TILES_PER_BURST, static_cast<int>(cands.size()));
    std::vector<int> sel_tids;
    sel_tids.reserve(pick_n);
    for (int i = 0; i < pick_n; ++i) {
        sel_tids.push_back(cands[i].tid);
    }
    std::sort(sel_tids.begin(), sel_tids.end());
    sel_tids.erase(std::unique(sel_tids.begin(), sel_tids.end()), sel_tids.end());

    const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
    std::vector<int32_t>  starts;
    std::vector<uint32_t> is_head;
    build_seeded_islands_from_tiles(
        sel_tids, lazy_comp_start_, lazy_comp_end_ - lazy_comp_start_,
        max_spans_batch, starts, is_head, &lazy_exact_blk_mask_);
        lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), sel_tids.begin(), sel_tids.end());
        std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
        lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()),
                                lazy_exact_tiles_.end());
        if (!guest_) sess_tiles_ = lazy_exact_tiles_; // what a resumed turn still has exact

    // Materialize 100% Exact 1x KV for newly-attended spans (leaves state_, idx_raw, d_last_mixed_, d_logits_ untouched!)
    last_step_had_overhead_ = true;
    refresh_compressed_spans_exact(
        lazy_prompt_tokens_.data(), starts.data(), is_head.data(),
        static_cast<int>(starts.size()), /*halo_tokens=*/16);
    writeback_dirty_photon_chunks(
        lazy_prompt_tokens_.data(), starts.data(), static_cast<int>(starts.size()));

    // Sync updated exactness mask & clear hit counters for next window, then synchronize
    // stream_compute_ so refresh latency stays contained in this step instead of spilling into step N+1.
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv_.d_exact_blk_mask + blk_lo, lazy_exact_blk_mask_.data() + blk_lo,
        static_cast<size_t>(n_blks) * sizeof(uint8_t),
        cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemsetAsync(
        kv_.d_unexact_blk_hits + blk_lo, 0,
        static_cast<size_t>(n_blks) * sizeof(uint32_t), stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    ++lazy_triggers_used_;
    if (lazy_triggers_used_ >= MAX_LAZY_TRIGGERS || remaining_unexact <= pick_n) {
        if (!v4_keep_mask || remaining_unexact <= pick_n) disarm_lazy_photon();
    }
}

const float* HyperFoldEngine::prefill_photon_post_l2_range(
    const int64_t* full_tokens,
    int total_M,
    int start_offset,
    bool compute_logits,
    int pinned_prefix,
    Hash128 tenant_salt
) {
    if (!initialized_ || full_tokens == nullptr || total_M <= start_offset) return nullptr;
    if (start_offset < 0 || kv_.seq_len != start_offset) {
        throw std::runtime_error("prefill_photon_post_l2_range: start_offset mismatch with kv_.seq_len (" +
                                 std::to_string(start_offset) + " vs " + std::to_string(kv_.seq_len) + ")");
    }
    if (total_M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(total_M) + " > " +
                                 std::to_string(total_context_capacity()) + ")");
    }
    struct PhotonHintCleaner {
        std::vector<uint8_t>& ratios;
        ~PhotonHintCleaner() { ratios.clear(); }
    } photon_hint_cleaner{next_photon_structural_ratios_};
    disarm_lazy_photon();
    if (!photon_.loaded || (total_M - start_offset) < cfg_.photon_threshold) {
        return forward_tokens(full_tokens + start_offset, total_M - start_offset, compute_logits, nullptr);
    }

    // ------------------------------------------------------------------
    // STAGE 0 (PHOTON v3): Protected Exact Front Anchor (Attention Sinks + System/Tools Schema!)
    //   Runs [0 .. sink_target) at 100% Exact 1x across all 40 layers (skipped for free if PrefixRing
    //   already restored >= sink_target tokens!). Captures 2,048-token PrefixRing boundaries when cold!
    // ------------------------------------------------------------------
    int eff_start = start_offset;
    if (!cfg_.photon_mode_b) {
        const int sink_target = photon_front_anchor_target(cfg_.photon_front_exact, total_M);
        if (eff_start < sink_target) {
            Hash128 h_front{};
            if (prefix_ring_.enabled()) {
                for (int b = 0; b + PrefixRingCache::BLOCK_TOKENS <= eff_start; b += PrefixRingCache::BLOCK_TOKENS) {
                    h_front = kvgov_chain_block(
                        h_front, full_tokens + b, b, b + PrefixRingCache::BLOCK_TOKENS,
                        pinned_prefix, tenant_salt);
                }
            }
            while (eff_start < sink_target) {
                int next_b = ((eff_start / PrefixRingCache::BLOCK_TOKENS) + 1) * PrefixRingCache::BLOCK_TOKENS;
                int step_end = (prefix_ring_.enabled() && next_b <= sink_target) ? next_b : sink_target;
                forward_tokens(full_tokens + eff_start, step_end - eff_start, /*compute_logits=*/false, nullptr);
                eff_start = step_end;
                if (prefix_ring_.enabled() && eff_start == next_b && eff_start < total_M) {
                    Hash128 parent_h = h_front;
                    const int blk_start = eff_start - PrefixRingCache::BLOCK_TOKENS;
                    h_front = kvgov_chain_block(
                        parent_h, full_tokens + blk_start, blk_start, eff_start,
                        pinned_prefix, tenant_salt);
                    const bool pin_front = (tenant_salt.is_zero() || eff_start <= pinned_prefix);
                    prefix_ring_.capture_boundary(
                        parent_h, h_front, eff_start, state_, kv_, d_work_scratch_, stream_compute_,
                        /*comp_start=*/0, /*comp_end=*/0, /*pin=*/pin_front, /*supersede_parent_state=*/false,
                        /*chunk_exact_blk_mask_512=*/nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                }
            }
        }
    }

    const int M = total_M - eff_start;
    const int64_t* suffix_tokens = full_tokens + eff_start;
    if (M < 2048) {
        return forward_tokens(suffix_tokens, M, compute_logits, nullptr);
    }

    // Invariant 4 (PHOTON v3): L0 -> L1.ple -> L1 -> L2 run at EXACT 1x resolution.
    // Partition N_pre as a multiple of 48 (6 x C=8 chunks = 12 QSA blocks -> gap-free 48-tok refresh tiles!)
    // leaving trailing N_tail >= max(2304, photon_tail_exact) when PrefixRing is enabled so a 2,048-boundary falls inside exact tail.
    const PhotonSplit split = photon_split_prefix(
        M, eff_start, cfg_.photon_mode_b, prefix_ring_.enabled(), cfg_.photon_tail_exact);
    const int align_unit = split.align_unit;
    const int min_tail_env = [&]() {
        const char* s = std::getenv("HF_PHOTON_DSA_MIN_TAIL");
        if (s) return std::atoi(s);
        const char* d = std::getenv("HF_DIAG_MIN_TAIL");
        if (d) return std::atoi(d);
        if (cfg_.photon_tail_exact > 0) return 0; // explicit --photon-tail-exact wins over default 12288
        const char* dsa = std::getenv("HF_PHOTON_DSA");
        return (dsa && std::atoi(dsa) != 0) ? 12288 : 0;
    }();
    const int min_tail   = (min_tail_env > split.min_tail) ? min_tail_env : split.min_tail;
    if (M <= min_tail) {
        return forward_tokens(suffix_tokens, M, compute_logits, nullptr);
    }
    const int N_pre  = (min_tail_env > split.min_tail)
        ? (((M - min_tail) / align_unit) * align_unit)
        : split.n_pre;
    const int N_tail = M - N_pre;
    if (N_pre <= 0) {
        return forward_tokens(suffix_tokens, M, compute_logits, nullptr);
    }

    // Snapshot stationary 30-layer GDN state right after Exact Front Anchor [0 .. eff_start) (30 MiB FP16, < 0.1 ms!)
    // so Stage 3b & LazyPHOTON span islands inherit full system/prompt stationary recurrent memory instead of S=0!
    if (!cfg_.photon_mode_b && d_photon_gdn_anchor_f16_ != nullptr && eff_start > 0) {
        const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                    DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<static_cast<unsigned int>((anchor_elems + 255) / 256), 256, 0, stream_compute_>>>(
            state_.gdn_state[state_.committed], d_photon_gdn_anchor_f16_, anchor_elems);
        has_photon_gdn_anchor_ = true;
    } else {
        has_photon_gdn_anchor_ = false;
    }

    // === ISSUE #5 SURGICAL DIAGNOSTIC PROBE (scratch build only) ===
    const bool diag_exact_gdn  = (std::getenv("HF_DIAG_EXACT_GDN") != nullptr);
    const bool diag_exact_kv   = (std::getenv("HF_DIAG_EXACT_KV") != nullptr);
    const bool diag_f_idx      = (std::getenv("HF_DIAG_EXACT_IDX") != nullptr);
    const bool diag_f_k        = (std::getenv("HF_DIAG_EXACT_K") != nullptr);
    const bool diag_f_v        = (std::getenv("HF_DIAG_EXACT_V") != nullptr);
    const bool diag_print_err  = (std::getenv("HF_DIAG_PRINT_ERR") != nullptr);
    const bool diag_no_stage3b = (std::getenv("HF_DIAG_NO_STAGE3B") != nullptr);
    const bool diag_anchor_gdn = (std::getenv("HF_DIAG_ANCHOR_GDN") != nullptr);
    const char* diag_scale_idx_s = std::getenv("HF_DIAG_SCALE_COMP_IDX");
    const float diag_scale_idx = diag_scale_idx_s ? std::atof(diag_scale_idx_s) : -1.0f;
    const char* diag_fast_exact_s = std::getenv("HF_DIAG_FAST_EXACT_PREFIX");
    if (diag_fast_exact_s != nullptr) {
        const int fmode = std::atoi(diag_fast_exact_s);
        const char* ksel_s = std::getenv("HF_DIAG_QSA_KSEL");
        g_hf_diag_moe_override = fmode;
        g_hf_diag_qsa_ksel = ksel_s ? std::atoi(ksel_s) : 0;
        forward_tokens(suffix_tokens, N_pre, /*compute_logits=*/false, nullptr);
        g_hf_diag_moe_override = 0;
        g_hf_diag_qsa_ksel = 0;
        return forward_tokens(suffix_tokens + N_pre, N_tail, compute_logits, nullptr);
    }

    const char* diag_scale_v_s = std::getenv("HF_DIAG_SCALE_COMP_V");
    const float diag_scale_v   = diag_scale_v_s ? std::atof(diag_scale_v_s) : -1.0f;
    const char* diag_qsa_mask_s = std::getenv("HF_DIAG_EXACT_QSA_MASK");
    const int   diag_qsa_mask   = diag_qsa_mask_s ? std::atoi(diag_qsa_mask_s) : 0x3FF;
    const bool diag_need_exact = diag_exact_gdn || diag_exact_kv || diag_f_idx || diag_f_k || diag_f_v || diag_print_err;

    std::vector<float>   diag_exact_gdn_st;
    std::vector<half>    diag_exact_gdn_cv;
    std::vector<int8_t>  diag_exact_k, diag_exact_v;
    std::vector<half>    diag_exact_ks, diag_exact_vs, diag_exact_idx;

    if (diag_need_exact && !cfg_.photon_mode_b && (eff_start + N_pre) <= kv_.max_tokens) {
        const size_t gdn_st_f = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        const size_t gdn_cv_h = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
        const size_t ple_cv_h = DualSlotRecurrentState::PLE_CONV_HALFS;
        const size_t idx_rw_h = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM;
        const int cs = state_.committed;

        // 1. Save state at eff_start
        std::vector<float> save_gdn_st(gdn_st_f);
        std::vector<half>  save_gdn_cv(gdn_cv_h), save_ple_cv(ple_cv_h), save_idx_rw(idx_rw_h);
        const int64_t save_ple0 = state_.ple_last_ids[0], save_ple1 = state_.ple_last_ids[1];
        HF_CUDA_CHECK(cudaMemcpyAsync(save_gdn_st.data(), state_.gdn_state[cs], gdn_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(save_gdn_cv.data(), state_.gdn_conv[cs],  gdn_cv_h * sizeof(half),  cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(save_ple_cv.data(), state_.ple_conv[cs],  ple_cv_h * sizeof(half),  cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(save_idx_rw.data(), kv_.idx_raw,          idx_rw_h * sizeof(half),  cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

        // 2. Run EXACT 1x over [eff_start .. eff_start+N_pre)
        forward_tokens(full_tokens + eff_start, N_pre, /*compute_logits=*/false, nullptr);

        // 3. Capture exact GDN state and/or exact QSA KV over [eff_start .. eff_start+N_pre)
        diag_exact_gdn_st.resize(gdn_st_f);
        diag_exact_gdn_cv.resize(gdn_cv_h);
        HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_gdn_st.data(), state_.gdn_state[cs], gdn_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_gdn_cv.data(), state_.gdn_conv[cs],  gdn_cv_h * sizeof(half),  cudaMemcpyDeviceToHost, stream_compute_));
        if (diag_exact_kv || diag_f_idx || diag_f_k || diag_f_v || diag_print_err) {
            const size_t n_tok = static_cast<size_t>(N_pre);
            const size_t n_blk = n_tok / 4;
            const size_t b0    = static_cast<size_t>(eff_start) / 4;
            const int vram_blocks = kv_.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
            diag_exact_k.resize(ModelConfig::NUM_QSA_LAYERS * n_tok * 512);
            diag_exact_v.resize(ModelConfig::NUM_QSA_LAYERS * n_tok * 512);
            diag_exact_ks.resize(ModelConfig::NUM_QSA_LAYERS * n_tok * 16);
            diag_exact_vs.resize(ModelConfig::NUM_QSA_LAYERS * n_tok * 16);
            diag_exact_idx.resize(ModelConfig::NUM_QSA_LAYERS * n_blk * 128);
            for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                const size_t kv_src  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 512;
                const size_t sc_src  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 16;
                const size_t idx_src = (static_cast<size_t>(q) * vram_blocks + b0) * 128;
                HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_k.data()   + q * n_tok * 512, kv_.k_int8  + kv_src,  n_tok * 512 * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_v.data()   + q * n_tok * 512, kv_.v_int8  + kv_src,  n_tok * 512 * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_ks.data()  + q * n_tok * 16,  kv_.k_scale + sc_src,  n_tok * 16  * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_vs.data()  + q * n_tok * 16,  kv_.v_scale + sc_src,  n_tok * 16  * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                if (kv_.idx_pool != nullptr) { // NEFON_QSA_IDX_INT8=1 has no FP16 idx_pool to compare
                    HF_CUDA_CHECK(cudaMemcpyAsync(diag_exact_idx.data() + q * n_blk * 128, kv_.idx_pool+ idx_src, n_blk * 128 * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                }
            }
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

        // 4. Restore state back to eff_start so PHOTON runs cleanly!
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[cs], save_gdn_st.data(), gdn_st_f * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[cs],  save_gdn_cv.data(), gdn_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[cs],  save_ple_cv.data(), ple_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,          save_idx_rw.data(), idx_rw_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
        state_.ple_last_ids[0] = save_ple0;
        state_.ple_last_ids[1] = save_ple1;
        kv_.seq_len = eff_start;
        prefix_ring_.invalidate_vram_tracking(eff_start);
        if (dflash2_.loaded()) dflash2_.set_ctx_len(eff_start);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    }
    const bool diag_reslift = (std::getenv("HF_DIAG_RESLIFT") != nullptr) && !cfg_.photon_mode_b;
    const float diag_reslift_alpha = []() {
        const char* s = std::getenv("HF_DIAG_RESLIFT_ALPHA");
        return s ? static_cast<float>(std::atof(s)) : 1.0f;
    }();
    const int diag_rl_c = []() {
        const char* s = std::getenv("HF_DIAG_RESLIFT_C");
        int v = s ? std::atoi(s) : 8;
        return (v == 2 || v == 4 || v == 8) ? v : 8;
    }();
    const int diag_rl_start_l = []() {
        const char* s = std::getenv("HF_DIAG_RESLIFT_START_L");
        int v = s ? std::atoi(s) : 3;
        return (v >= 3 && v <= 39) ? v : 3;
    }();
    const float diag_rl_gdn_c = [&]() {
        const char* s = std::getenv("HF_DIAG_RESLIFT_GDN_C");
        return s ? static_cast<float>(std::atof(s)) : static_cast<float>(diag_rl_c);
    }();
    static const bool v4_ckpt_save =
        (std::getenv("HF_PHOTON_V4_CKPT") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_CKPT")) != 0) ||
        (std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0);
    static const int v4_ckpt_stride = []() {
        const char* s = std::getenv("HF_PHOTON_GDN_CKPT_STRIDE");
        return s ? std::max(2016, std::atoi(s)) : 4032; // 4K stride: 4x fresher GDN checkpoints for Stage 3b islands
    }();
    active_gdn_ckpt_root_ = compute_gdn_ckpt_root(full_tokens, total_M);
    GdnCkptBucket* cur_ckpt_bucket = v4_ckpt_save ? &reset_gdn_ckpt_bucket(active_gdn_ckpt_root_) : nullptr;
    int last_ckpt_saved_pos = -v4_ckpt_stride;
    const bool use_entropy_gate =
        !cfg_.photon_mode_b && !diag_reslift &&
        cfg_.photon_entropy_gate && photon_entropy_gate_env_enabled() &&
        (work_scratch_bytes_ >= (128ULL << 20));
    const int MAX_WIN_BASE = diag_reslift ? 1008 : (v4_ckpt_save ? 2016 : ((align_unit == 48) ? 8160 : std::min(8192, cfg_.max_prefill_chunk * 8))); // 8,160 = 170 x 48 = 1020 x 8!
    const int MAX_WIN = use_entropy_gate ? std::min(MAX_WIN_BASE, 2016) : MAX_WIN_BASE;
    float* d_rl_h2_full   = nullptr;
    float* d_rl_h2_coarse = nullptr;
    float* d_rl_htok      = nullptr;
    half*  d_rl_xtok      = nullptr;
    float* d_rl_post      = nullptr;
    float* d_rl_gdn_c     = nullptr;
    PhotonGdnLayerGate rl_gdn_gate{};
    if (diag_reslift) {
        HF_CUDA_CHECK(cudaMalloc(&d_rl_h2_full,   static_cast<size_t>(MAX_WIN) * ModelConfig::HC_FLAT_DIM * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_rl_h2_coarse, static_cast<size_t>(MAX_WIN / diag_rl_c) * ModelConfig::HC_FLAT_DIM * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_rl_htok,      static_cast<size_t>(MAX_WIN) * ModelConfig::HC_FLAT_DIM * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_rl_xtok,      static_cast<size_t>(MAX_WIN) * ModelConfig::HIDDEN_SIZE * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&d_rl_post,      static_cast<size_t>(MAX_WIN) * 4 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_rl_gdn_c,     32 * sizeof(float)));
        float h_c[32];
        for (int i = 0; i < 32; ++i) h_c[i] = diag_rl_gdn_c;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_rl_gdn_c, h_c, 32 * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
        rl_gdn_gate.decay_mult = d_rl_gdn_c;
        rl_gdn_gate.beta_bias  = nullptr;
        rl_gdn_gate.c_eff      = d_rl_gdn_c;
        rl_gdn_gate.v_scale    = nullptr;
    }
    struct RlGuard {
        float*& a; float*& b; float*& c; half*& d; float*& e; float*& f;
        ~RlGuard() {
            if (a) cudaFree(a); if (b) cudaFree(b); if (c) cudaFree(c);
            if (d) cudaFree(d); if (e) cudaFree(e); if (f) cudaFree(f);
        }
    } rl_guard{d_rl_h2_full, d_rl_h2_coarse, d_rl_htok, d_rl_xtok, d_rl_post, d_rl_gdn_c};
    const Tier2ColdKvPool* t2 = tier2_kv_.enabled ? &tier2_kv_ : nullptr;

    // Partition static d_work_scratch_ cleanly (ZERO runtime cudaMalloc!):
    //   Legacy uniform C=8:
    //     [0 .. 32 MiB)    : d_photon_hbar   [MAX_WIN, 2048] FP16
    //     [32 .. 64 MiB)   : d_photon_coarse [MAX_WIN/8, 4, 2048] FP32
    //   Issue #24 Entropy-Gated Mixed 1:1/4:1/8:1 (MAX_WIN <= 2016):
    //     [0 .. 8 MiB)     : d_photon_hbar   [<=2016, 2048] FP16 (7.875 MiB)
    //     [8 .. 16 MiB)    : d_photon_coarse [<=252, 4, 2048] FP32 (7.875 MiB)
    //     [16 .. 18 MiB)   : d_mixed_meta    (< 64 KiB, survives Stage 1 & Stage 2 untouched)
    //     [32 .. 64 MiB)   : d_photon_h2_f16 [<=2016, 4, 2048] FP16 (31.5 MiB -> reclaimed by scratch_l339)
    //   Common:
    //     [64 .. 342 MiB)  : scratch_l02     (278 MiB for L0..L2 & chunker)
    //     [32 .. 342 MiB)  : scratch_l339    (310+ MiB for L3..L39)
    //     [342 .. 352 MiB) : d_tile_sigs     [<= 10,240 tiles, 512] FP16 (covers up to 491K compressed tokens!)
    uint8_t* ws = static_cast<uint8_t*>(d_work_scratch_);
    half*  d_photon_hbar   = reinterpret_cast<half*>(ws);
    float* d_photon_coarse = reinterpret_cast<float*>(ws + (use_entropy_gate ? (8ULL << 20) : (32ULL << 20)));
    half*  d_photon_h2_f16 = use_entropy_gate ? reinterpret_cast<half*>(ws + (32ULL << 20)) : nullptr;
    void*  scratch_l02     = ws + (64ULL << 20);
    void*  scratch_l339    = ws + (32ULL << 20);

    // Static device metadata slots for Issue #24 mixed schedule in [16 .. 18 MiB) (ZERO cudaMalloc!)
    const int mixed_max_steps = std::min(cfg_.max_prefill_chunk, 1024);
    float*   d_surprisal_out   = nullptr;
    int32_t* d_step_tok_start  = nullptr;
    float*   d_step_rope_pos   = nullptr;
    int32_t* d_step_causal_end = nullptr;
    int32_t* d_tok_to_step     = nullptr;
    uint8_t* d_step_span       = nullptr;
    if (use_entropy_gate) {
        ScratchBumpAllocator mb(ws + (16ULL << 20), 2ULL << 20);
        d_surprisal_out   = mb.alloc_typed<float>(static_cast<size_t>(MAX_WIN / 8));
        d_step_tok_start  = mb.alloc_typed<int32_t>(static_cast<size_t>(mixed_max_steps));
        d_step_rope_pos   = mb.alloc_typed<float>(static_cast<size_t>(mixed_max_steps));
        d_step_causal_end = mb.alloc_typed<int32_t>(static_cast<size_t>(mixed_max_steps));
        d_tok_to_step     = mb.alloc_typed<int32_t>(static_cast<size_t>(MAX_WIN));
        d_step_span       = mb.alloc_typed<uint8_t>(static_cast<size_t>(mixed_max_steps));
    }
    // Persistent host staging vectors (outlive async H2D uploads across Stage 2 on both CUDA & HIP)
    std::vector<float>   h_mixed_surprisal;
    std::vector<int32_t> h_mixed_tok_start;
    std::vector<float>   h_mixed_rope_pos;
    std::vector<int32_t> h_mixed_causal_end;
    std::vector<int32_t> h_mixed_tok_to_step;
    std::vector<uint8_t> h_mixed_step_span;
    std::vector<uint8_t> mixed_exact_blks(static_cast<size_t>(N_pre / 4), 0u);
    static const bool dbg_photon_entropy = (std::getenv("HF_DEBUG_PHOTON") != nullptr);
    static constexpr int MAX_SIG_TILES = 10240;
    const size_t aux_off = (work_scratch_bytes_ >= (368ULL << 20)) ? (352ULL << 20) : (work_scratch_bytes_ - (12ULL << 20));
    const size_t sig_off = (work_scratch_bytes_ >= (368ULL << 20)) ? (342ULL << 20) : (work_scratch_bytes_ - (24ULL << 20));
    const bool collect_tile_sigs = (align_unit == 48) && (work_scratch_bytes_ >= (324ULL << 20)) &&
                                   ((N_pre / 48) <= MAX_SIG_TILES);
    half* d_tile_sigs = collect_tile_sigs ? reinterpret_cast<half*>(ws + sig_off) : nullptr;

    int pos = 0;
    while (pos < N_pre) {
        check_cancel();
        const int win = std::min(MAX_WIN, N_pre - pos); // guaranteed multiple of 8!
        const int M_c = win / 8;
        const int kv_win_start = kv_.seq_len;
        if (v4_ckpt_save && cur_ckpt_bucket != nullptr && d_photon_gdn_anchor_f16_ != nullptr && !cfg_.photon_mode_b &&
            (pos == 0 || (kv_win_start - last_ckpt_saved_pos) >= v4_ckpt_stride)) {
            const size_t anchor_elems = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) *
                                        DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            const size_t anchor_bytes = anchor_elems * sizeof(half);
            trace_f32_to_f16_kernel<<<static_cast<unsigned int>((anchor_elems + 255) / 256), 256, 0, stream_compute_>>>(
                state_.gdn_state[state_.committed], d_photon_gdn_anchor_f16_, anchor_elems);
            GdnCkptItem ck;
            ck.pos = kv_win_start;
            if (prefix_ring_.disk_spill().enabled()) {
                if (gdn_ckpt_io_buf_.size() != anchor_elems) gdn_ckpt_io_buf_.resize(anchor_elems);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    gdn_ckpt_io_buf_.data(), d_photon_gdn_anchor_f16_,
                    anchor_bytes, cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                if (prefix_ring_.disk_spill().write_gdn_ckpt(
                        cur_ckpt_bucket->root, kv_win_start, gdn_ckpt_io_buf_.data(), anchor_bytes)) {
                    ck.on_disk = true;
                } else {
                    ck.f16 = gdn_ckpt_io_buf_;
                }
            } else {
                ck.f16.resize(anchor_elems);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ck.f16.data(), d_photon_gdn_anchor_f16_,
                    anchor_bytes, cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            }
            cur_ckpt_bucket->items.push_back(std::move(ck));
            last_ckpt_saved_pos = kv_win_start;
        }

        // ------------------------------------------------------------------
        // STAGE 1: Exact 1x Front Layers L0 -> L1.ple -> L1 -> L2 on `win` tokens
        // ------------------------------------------------------------------
        int sub_off = 0;
        while (sub_off < win) {
            const int sub = std::min(cfg_.max_prefill_chunk, win - sub_off);
            const int sub_mc = sub / 8;

            std::vector<int64_t> hist(static_cast<size_t>(2 + sub));
            hist[0] = state_.ple_last_ids[0];
            hist[1] = state_.ple_last_ids[1];
            for (int i = 0; i < sub; ++i) hist[2 + i] = suffix_tokens[pos + sub_off + i];

            if (ple_dma_in_flight_) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
                ple_dma_in_flight_ = false;
            }
            const int num_unique = host_dma_.prefetch_tokens_async(
                hist.data(), /*ctx_len=*/2, sub,
                d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
            host_dma_.wait_embed_on_stream(stream_compute_);
            launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, sub, stream_compute_);

            const float* pend_y = nullptr;
            const float* pend_post = nullptr;
            float* cur_post = d_post_a_;
            float* alt_post = d_post_b_;

            const int stage1_end = diag_reslift ? diag_rl_start_l : 3;
            for (int l = 0; l < stage1_end; ++l) {
                if (l == ModelConfig::PLE_LAYER_IDX) {
                    if (pend_y != nullptr) {
                        launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                        pend_y = nullptr;
                        pend_post = nullptr;
                    }
                    host_dma_.wait_ple_on_stream(stream_compute_);
                    launch_ple_engram_forward(
                        d_streams_, weights_.ple,
                        d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                        state_, /*speculative_verify=*/false,
                        scratch_l02, cublas_, sub, stream_compute_);
                    HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                    ple_dma_in_flight_ = true;
                }
                const auto& lw = weights_.layers[l];
                launch_gated_residual_mix(
                    d_streams_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, scratch_l02, cublas_, sub, stream_compute_);
                if (lw.is_qsa) {
                    const int qsa_ord = ModelConfig::qsa_layer_ordinal(l);
                    launch_qsa_forward(
                        d_mixed_, lw.qsa, qsa_ord, kv_, kv_win_start + sub_off,
                        d_sublayer_y_, scratch_l02, sub, stream_compute_,
                        nullptr, false, cublas_, false, nullptr, t2);
                } else {
                    launch_gdn_forward(
                        d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                        state_, false, d_sublayer_y_, scratch_l02, cublas_, sub, stream_compute_);
                }
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);

                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, scratch_l02, cublas_, sub, stream_compute_);
                run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, scratch_l02, sub);
                pend_y = d_sublayer_y_;
                pend_post = cur_post;
                std::swap(cur_post, alt_post);

                if (l == 2 && stage1_end > 3) {
                    // Capture Post-L2 h_bar_2 for tile signatures before continuing Stage 1 past L2
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                    launch_photon_chunk_post_l2(
                        d_streams_, photon_,
                        d_photon_hbar + static_cast<size_t>(sub_off) * ModelConfig::HIDDEN_SIZE,
                        d_photon_coarse + static_cast<size_t>(sub_off / 8) * ModelConfig::HC_FLAT_DIM,
                        scratch_l02, cublas_, sub, stream_compute_);
                }
            }
            // Flush last Stage-1 MLP residual so d_streams_ holds exact H^(stage1_end-1) [sub, 4, 2048]!
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
            }

            if (diag_reslift) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_rl_h2_full + static_cast<size_t>(sub_off) * ModelConfig::HC_FLAT_DIM,
                    d_streams_,
                    static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_compute_));
            }
            if (use_entropy_gate && d_photon_h2_f16 != nullptr) {
                const size_t n_h2_elems = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
                trace_f32_to_f16_kernel<<<static_cast<unsigned int>((n_h2_elems + 255) / 256), 256, 0, stream_compute_>>>(
                    d_streams_,
                    d_photon_h2_f16 + static_cast<size_t>(sub_off) * ModelConfig::HC_FLAT_DIM,
                    n_h2_elems);
            }

            if (stage1_end == 3) {
                // Compress Post-L2 H^(2) -> exact h_bar^(2) [sub, 2048] + C=8 H_coarse [sub/8, 4, 2048]
                launch_photon_chunk_post_l2(
                    d_streams_, photon_,
                    d_photon_hbar + static_cast<size_t>(sub_off) * ModelConfig::HIDDEN_SIZE,
                    d_photon_coarse + static_cast<size_t>(sub_off / 8) * ModelConfig::HC_FLAT_DIM,
                    scratch_l02, cublas_, sub, stream_compute_);
            }

            state_.ple_last_ids[0] = hist[sub];
            state_.ple_last_ids[1] = hist[sub + 1];
            sub_off += sub;
            (void)sub_mc;
        }

        // Capture 512-dim L2-normalized structural signatures per 48-token tile before next window overwrites d_photon_hbar!
        if (collect_tile_sigs && (win % 48) == 0) {
            photon_pool_tile48_signatures_kernel<<<win / 48, 256, 0, stream_compute_>>>(
                d_photon_hbar, d_tile_sigs, pos / 48, win / 48);
        }

        // ------------------------------------------------------------------
        // STAGE 2: Coarse 1/C-Rate (or Issue #24 Mixed 1:1/4:1/8:1) Sweep through L_{start} .. L39!
        // ------------------------------------------------------------------
        bool run_mixed_step = false;
        int M_c2 = diag_reslift ? (win / diag_rl_c) : M_c;
        const int stage2_start = diag_reslift ? diag_rl_start_l : 3;
        if (use_entropy_gate && d_photon_h2_f16 != nullptr) {
            const int n_groups = win / 8;
            launch_photon_post_l2_surprisal(d_photon_hbar, d_surprisal_out, win, stream_compute_);
            h_mixed_surprisal.resize(static_cast<size_t>(n_groups));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_mixed_surprisal.data(), d_surprisal_out,
                static_cast<size_t>(n_groups) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

            std::vector<uint8_t> win_cpu_ratios;
            if (!next_photon_structural_ratios_.empty()) {
                win_cpu_ratios.assign(static_cast<size_t>(n_groups),
                                      static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X));
                for (int g = 0; g < n_groups; ++g) {
                    const int g_abs = (kv_win_start + g * 8) / 8;
                    if (g_abs >= 0 && static_cast<size_t>(g_abs) < next_photon_structural_ratios_.size()) {
                        win_cpu_ratios[static_cast<size_t>(g)] = next_photon_structural_ratios_[static_cast<size_t>(g_abs)];
                    }
                }
            } else {
                win_cpu_ratios = photon_classify_structural_token_ids(suffix_tokens + pos, win);
            }

            PhotonMixedSchedule sched = photon_build_mixed_schedule(
                kv_win_start, win, win_cpu_ratios, h_mixed_surprisal,
                cfg_.photon_entropy_tau_mid, cfg_.photon_entropy_tau_high,
                cfg_.photon_entropy_max_exact_frac, mixed_max_steps);

            for (size_t b = 0; b < sched.exact_blk_flags.size(); ++b) {
                const size_t dst_b = static_cast<size_t>(pos / 4) + b;
                if (dst_b < mixed_exact_blks.size()) {
                    mixed_exact_blks[dst_b] = sched.exact_blk_flags[b];
                }
            }

            if (dbg_photon_entropy) {
                std::vector<float> ss = h_mixed_surprisal;
                std::sort(ss.begin(), ss.end());
                const float s_min = ss.empty() ? 0.0f : ss.front();
                const float s_p50 = ss.empty() ? 0.0f : ss[ss.size() / 2];
                const float s_p90 = ss.empty() ? 0.0f : ss[(ss.size() * 9) / 10];
                const float s_max = ss.empty() ? 0.0f : ss.back();
                std::fprintf(stderr,
                    "[PHOTON-ENTROPY] win_pos=%d win=%d steps=%d (1:1=%d 4:1=%d 8:1=%d, eff=%.2fx | surp min/p50/p90/max=%.3f/%.3f/%.3f/%.3f)\n",
                    kv_win_start, win, sched.num_steps,
                    sched.n_exact_groups, sched.n_medium_groups, sched.n_coarse_groups,
                    static_cast<double>(win) / std::max(1, sched.num_steps),
                    s_min, s_p50, s_p90, s_max);
            }

            if (sched.num_steps > 0 && (sched.n_exact_groups > 0 || sched.n_medium_groups > 0)) {
                run_mixed_step = true;
                M_c2 = sched.num_steps;
                h_mixed_tok_start.resize(static_cast<size_t>(M_c2));
                h_mixed_rope_pos.resize(static_cast<size_t>(M_c2));
                h_mixed_causal_end.resize(static_cast<size_t>(M_c2));
                h_mixed_step_span.resize(static_cast<size_t>(M_c2));
                for (int s = 0; s < M_c2; ++s) {
                    h_mixed_tok_start[static_cast<size_t>(s)]  = sched.steps[static_cast<size_t>(s)].tok_start;
                    h_mixed_rope_pos[static_cast<size_t>(s)]   = sched.steps[static_cast<size_t>(s)].rope_pos;
                    h_mixed_causal_end[static_cast<size_t>(s)] = sched.steps[static_cast<size_t>(s)].causal_end;
                    h_mixed_step_span[static_cast<size_t>(s)]  = sched.steps[static_cast<size_t>(s)].span;
                }
                h_mixed_tok_to_step = std::move(sched.tok_to_step);

                HF_CUDA_CHECK(cudaMemcpyAsync(d_step_tok_start, h_mixed_tok_start.data(),
                                              static_cast<size_t>(M_c2) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(d_step_rope_pos, h_mixed_rope_pos.data(),
                                              static_cast<size_t>(M_c2) * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(d_step_causal_end, h_mixed_causal_end.data(),
                                              static_cast<size_t>(M_c2) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_to_step, h_mixed_tok_to_step.data(),
                                              static_cast<size_t>(win) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(d_step_span, h_mixed_step_span.data(),
                                              static_cast<size_t>(M_c2) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));

                launch_photon_mixed_pool_post_l2(
                    d_photon_h2_f16, photon_.gate_pos_bias,
                    d_step_tok_start, d_step_span,
                    d_streams_, M_c2, stream_compute_);
            }
        }

        if (!run_mixed_step) {
            if (diag_reslift && (diag_rl_c != 8 || diag_rl_start_l != 3)) {
                photon_mean_pool_c_kernel<<<M_c2, 256, 0, stream_compute_>>>(
                    d_rl_h2_full, d_rl_h2_coarse, M_c2, diag_rl_c);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_streams_, d_rl_h2_coarse,
                    static_cast<size_t>(M_c2) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_compute_));
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_streams_, d_photon_coarse,
                    static_cast<size_t>(M_c2) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_compute_));
                if (diag_reslift) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_rl_h2_coarse, d_photon_coarse,
                        static_cast<size_t>(M_c2) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_compute_));
                }
            }
        }

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        for (int l = stage2_start; l < ModelConfig::NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            if (diag_reslift && lw.is_qsa) {
                if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, M_c2, stream_compute_);
                    pend_y = nullptr;
                    pend_post = nullptr;
                }
                const int qsa_ord = ModelConfig::qsa_layer_ordinal(l);
                photon_reslift_streams_kernel<<<win, 256, 0, stream_compute_>>>(
                    d_rl_h2_full, d_rl_h2_coarse, d_streams_, d_rl_htok, win, diag_rl_c, diag_reslift_alpha);
                launch_gated_residual_mix(
                    d_rl_htok, lw.attn_hc, nullptr, nullptr,
                    d_rl_xtok, d_rl_post, scratch_l339, cublas_, win, stream_compute_);
                launch_qsa_write_kv_from_x(
                    d_rl_xtok, lw.qsa, qsa_ord, kv_, kv_win_start, win,
                    scratch_l339, t2, stream_compute_);
            }
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, scratch_l339, cublas_, M_c2, stream_compute_);

            if (lw.is_qsa) {
                const int qsa_ord = ModelConfig::qsa_layer_ordinal(l);
                QsaPhotonCoarseHooks ph_qsa{};
                if (diag_reslift) {
                    ph_qsa.skip_layer            = nullptr;
                    ph_qsa.trace_attend_exact_kv = true;
                    ph_qsa.coarse_base_pos       = kv_win_start;
                    ph_qsa.coarse_c              = diag_rl_c;
                } else {
                    ph_qsa.skip_layer      = cfg_.photon_mode_b ? nullptr : &photon_.qsa_skip[qsa_ord];
                    ph_qsa.h_bar_2         = d_photon_hbar;
                    ph_qsa.coarse_base_pos = kv_win_start;
                    ph_qsa.mode_b_recgen   = cfg_.photon_mode_b;
                    if (run_mixed_step) {
                        ph_qsa.d_step_rope_pos   = d_step_rope_pos;
                        ph_qsa.d_step_causal_end = d_step_causal_end;
                        ph_qsa.d_tok_to_step     = d_tok_to_step;
                        ph_qsa.d_step_span       = d_step_span;
                        ph_qsa.mixed_win_tokens  = win;
                    }
                }
                launch_qsa_forward(
                    d_mixed_, lw.qsa, qsa_ord, kv_, kv_win_start,
                    d_sublayer_y_, scratch_l339, M_c2, stream_compute_,
                    nullptr, false, cublas_, false, &ph_qsa, t2);
            } else {
                const int gdn_ord = ModelConfig::gdn_layer_ordinal(l);
                PhotonGdnLayerGate mixed_gdn_gate = photon_.gdn_gates[gdn_ord];
                if (run_mixed_step) {
                    mixed_gdn_gate.step_spans = d_step_span;
                }
                const PhotonGdnLayerGate* gdn_gate_ptr =
                    (diag_reslift && (diag_rl_c != 8 || diag_rl_start_l != 3))
                        ? &rl_gdn_gate
                        : (run_mixed_step ? &mixed_gdn_gate : &photon_.gdn_gates[gdn_ord]);
                launch_gdn_forward(
                    d_mixed_, lw.gdn, gdn_ord, state_, false,
                    d_sublayer_y_, scratch_l339, cublas_, M_c2, stream_compute_,
                    nullptr, nullptr, nullptr, gdn_gate_ptr);
            }
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, scratch_l339, cublas_, M_c2, stream_compute_);
            run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, scratch_l339, M_c2);
            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);
        }
        if (pend_y != nullptr) {
            launch_gated_residual_apply(d_streams_, pend_y, pend_post, M_c2, stream_compute_);
        }

        kv_.seq_len += (cfg_.photon_mode_b ? M_c : win);
        pos += win;
    }

    // === ISSUE #5 POST-STAGE-2 SURGICAL DIAGNOSTIC INJECTION & TELEMETRY ===
    if ((diag_need_exact || diag_anchor_gdn || diag_scale_idx >= 0.0f || diag_scale_v >= 0.0f) && !cfg_.photon_mode_b && (eff_start + N_pre) <= kv_.max_tokens) {
        const size_t gdn_st_f = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        const size_t gdn_cv_h = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
        const int cs = state_.committed;

        if (diag_print_err && !diag_exact_gdn_st.empty()) {
            std::vector<float> ph_gdn_st(gdn_st_f);
            HF_CUDA_CHECK(cudaMemcpyAsync(ph_gdn_st.data(), state_.gdn_state[cs], gdn_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            std::fprintf(stderr, "[DIAG-GDN] eff_start=%d N_pre=%d exact_vs_photon:\n", eff_start, N_pre);
            for (int g = 0; g < ModelConfig::NUM_GDN_LAYERS; ++g) {
                const float* e = diag_exact_gdn_st.data() + static_cast<size_t>(g) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
                const float* p = ph_gdn_st.data()         + static_cast<size_t>(g) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
                double ne = 0, np = 0, dot = 0, nd = 0, mxp = 0, mxe = 0;
                for (size_t i = 0; i < DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS; ++i) {
                    double ev = e[i], pv = p[i], dv = pv - ev;
                    ne += ev * ev; np += pv * pv; dot += ev * pv; nd += dv * dv;
                    if (std::abs(ev) > mxe) mxe = std::abs(ev);
                    if (std::abs(pv) > mxp) mxp = std::abs(pv);
                }
                double cosv = dot / std::max(1e-12, std::sqrt(ne * np));
                double rel  = std::sqrt(nd) / std::max(1e-12, std::sqrt(ne));
                std::fprintf(stderr, "  gdn[%2d]: |E|=%.2f |P|=%.2f ratio=%.3f cos=%.4f rel_err=%.3f maxE=%.2f maxP=%.2f\n",
                             g, std::sqrt(ne), std::sqrt(np), std::sqrt(np)/std::max(1e-12,std::sqrt(ne)),
                             cosv, rel, mxe, mxp);
            }
            // Also compare QSA KV & idx_pool norms/cosines
            const size_t n_tok = static_cast<size_t>(N_pre);
            const size_t n_blk = n_tok / 4;
            const size_t b0    = static_cast<size_t>(eff_start) / 4;
            const int vram_blocks = kv_.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
            std::vector<half> ph_idx(n_blk * 128);
            std::vector<int8_t> ph_k(n_tok * 512), ph_v(n_tok * 512);
            std::vector<half> ph_ks(n_tok * 16), ph_vs(n_tok * 16);
            std::fprintf(stderr, "[DIAG-QSA] eff_start=%d N_pre=%d exact_vs_photon:\n", eff_start, N_pre);
            for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                const size_t kv_src  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 512;
                const size_t sc_src  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 16;
                const size_t idx_src = (static_cast<size_t>(q) * vram_blocks + b0) * 128;
                HF_CUDA_CHECK(cudaMemcpyAsync(ph_k.data(),   kv_.k_int8  + kv_src,  n_tok * 512 * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(ph_v.data(),   kv_.v_int8  + kv_src,  n_tok * 512 * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(ph_ks.data(),  kv_.k_scale + sc_src,  n_tok * 16  * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(ph_vs.data(),  kv_.v_scale + sc_src,  n_tok * 16  * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                if (kv_.idx_pool != nullptr) { // NEFON_QSA_IDX_INT8=1 has no FP16 idx_pool to compare
                    HF_CUDA_CHECK(cudaMemcpyAsync(ph_idx.data(), kv_.idx_pool+ idx_src, n_blk * 128 * sizeof(half),   cudaMemcpyDeviceToHost, stream_compute_));
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                double ie=0, ip=0, idot=0;
                const half* ei = diag_exact_idx.data() + q * n_blk * 128;
                for (size_t i = 0; i < n_blk * 128; ++i) {
                    double ev = __half2float(ei[i]), pv = __half2float(ph_idx[i]);
                    ie += ev*ev; ip += pv*pv; idot += ev*pv;
                }
                double ke=0, kp=0, kdot=0, ve=0, vp=0, vdot=0;
                const int8_t* ek = diag_exact_k.data() + q * n_tok * 512;
                const int8_t* evp= diag_exact_v.data() + q * n_tok * 512;
                const half* eks  = diag_exact_ks.data() + q * n_tok * 16;
                const half* evs  = diag_exact_vs.data() + q * n_tok * 16;
                for (size_t t = 0; t < n_tok; t += 16) { // sample every 16th token for speed
                    for (int d = 0; d < 512; ++d) {
                        int g = d >> 5;
                        double e_kv = ek[t*512+d]  * __half2float(eks[t*16+g]);
                        double p_kv = ph_k[t*512+d]* __half2float(ph_ks[t*16+g]);
                        double e_vv = evp[t*512+d] * __half2float(evs[t*16+g]);
                        double p_vv = ph_v[t*512+d]* __half2float(ph_vs[t*16+g]);
                        ke += e_kv*e_kv; kp += p_kv*p_kv; kdot += e_kv*p_kv;
                        ve += e_vv*e_vv; vp += p_vv*p_vv; vdot += e_vv*p_vv;
                    }
                }
                std::fprintf(stderr, "  qsa[%d]: idx_ratio=%.3f idx_cos=%.4f | K_ratio=%.3f K_cos=%.4f | V_ratio=%.3f V_cos=%.4f\n",
                             q, std::sqrt(ip)/std::max(1e-12,std::sqrt(ie)), idot/std::max(1e-12,std::sqrt(ie*ip)),
                             std::sqrt(kp)/std::max(1e-12,std::sqrt(ke)), kdot/std::max(1e-12,std::sqrt(ke*kp)),
                             std::sqrt(vp)/std::max(1e-12,std::sqrt(ve)), vdot/std::max(1e-12,std::sqrt(ve*vp)));
            }
        }
        if (diag_exact_gdn && !diag_exact_gdn_st.empty()) {
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[cs], diag_exact_gdn_st.data(), gdn_st_f * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[cs],  diag_exact_gdn_cv.data(), gdn_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
            std::fprintf(stderr, "[DIAG] Injected EXACT GDN state at pos=%d\n", eff_start + N_pre);
        }
        if ((diag_exact_kv || diag_f_k || diag_f_v || diag_f_idx) && !diag_exact_k.empty()) {
            const size_t n_tok = static_cast<size_t>(N_pre);
            const size_t n_blk = n_tok / 4;
            const size_t b0    = static_cast<size_t>(eff_start) / 4;
            const int vram_blocks = kv_.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
            const bool do_k   = diag_exact_kv || diag_f_k;
            const bool do_v   = diag_exact_kv || diag_f_v;
            const bool do_idx = diag_exact_kv || diag_f_idx;
            for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                if (((diag_qsa_mask >> q) & 1) == 0) continue;
                const size_t kv_dst  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 512;
                const size_t sc_dst  = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 16;
                const size_t idx_dst = (static_cast<size_t>(q) * vram_blocks + b0) * 128;
                if (do_k) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.k_int8  + kv_dst,  diag_exact_k.data()   + q * n_tok * 512, n_tok * 512 * sizeof(int8_t), cudaMemcpyHostToDevice, stream_compute_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.k_scale + sc_dst,  diag_exact_ks.data()  + q * n_tok * 16,  n_tok * 16  * sizeof(half),   cudaMemcpyHostToDevice, stream_compute_));
                }
                if (do_v) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.v_int8  + kv_dst,  diag_exact_v.data()   + q * n_tok * 512, n_tok * 512 * sizeof(int8_t), cudaMemcpyHostToDevice, stream_compute_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.v_scale + sc_dst,  diag_exact_vs.data()  + q * n_tok * 16,  n_tok * 16  * sizeof(half),   cudaMemcpyHostToDevice, stream_compute_));
                }
                if (do_idx && kv_.idx_pool != nullptr) { // NEFON_QSA_IDX_INT8=1: no FP16 idx_pool to inject
                    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_pool+ idx_dst, diag_exact_idx.data() + q * n_blk * 128, n_blk * 128 * sizeof(half),   cudaMemcpyHostToDevice, stream_compute_));
                }
            }
            std::fprintf(stderr, "[DIAG] Injected EXACT QSA (K=%d V=%d IDX=%d mask=0x%x) over [%d..%d)\n",
                         do_k?1:0, do_v?1:0, do_idx?1:0, diag_qsa_mask, eff_start, eff_start + N_pre);
        }
        if (diag_scale_idx >= 0.0f && kv_.idx_pool != nullptr) { // NEFON_QSA_IDX_INT8=1: no FP16 idx_pool to scale
            const size_t n_blk = static_cast<size_t>(N_pre) / 4;
            const size_t b0    = static_cast<size_t>(eff_start) / 4;
            const int vram_blocks = kv_.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
            std::vector<half> tmp(n_blk * 128);
            for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                const size_t idx_off = (static_cast<size_t>(q) * vram_blocks + b0) * 128;
                HF_CUDA_CHECK(cudaMemcpyAsync(tmp.data(), kv_.idx_pool + idx_off, tmp.size() * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2half(__half2float(tmp[i]) * diag_scale_idx);
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_pool + idx_off, tmp.data(), tmp.size() * sizeof(half), cudaMemcpyHostToDevice, stream_compute_));
            }
            std::fprintf(stderr, "[DIAG] Scaled compressed idx_pool by %.3f over [%d..%d)\n", diag_scale_idx, eff_start, eff_start + N_pre);
        }
        if (diag_scale_v >= 0.0f) {
            const size_t n_tok = static_cast<size_t>(N_pre);
            std::vector<half> tmp(n_tok * 16);
            for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                const size_t sc_off = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 16;
                HF_CUDA_CHECK(cudaMemcpyAsync(tmp.data(), kv_.v_scale + sc_off, tmp.size() * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2half(__half2float(tmp[i]) * diag_scale_v);
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.v_scale + sc_off, tmp.data(), tmp.size() * sizeof(half), cudaMemcpyHostToDevice, stream_compute_));
            }
            std::fprintf(stderr, "[DIAG] Scaled compressed v_scale by %.3f over [%d..%d)\n", diag_scale_v, eff_start, eff_start + N_pre);
        }
        if (diag_anchor_gdn) {
            // Zero GDN L3..L39 state (or keep only L0..L2 exact) to test if corrupted L3..39 state is worse than zero!
            const size_t l3_off = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            const size_t l3_cnt = (ModelConfig::NUM_GDN_LAYERS - 3ULL) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            HF_CUDA_CHECK(cudaMemsetAsync(state_.gdn_state[cs] + l3_off, 0, l3_cnt * sizeof(float), stream_compute_));
            std::fprintf(stderr, "[DIAG] Zeroed GDN L3..39 state at pos=%d\n", eff_start + N_pre);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    }

    // ------------------------------------------------------------------
    // STAGE 3a/3b (PHOTON v3): Exact 1x Tail + 16-Token Halo-Warmed Sparse Exact KV Refinement
    //   + LazyPHOTON On-Demand Decode-Time Exact Materialization Arming!
    // ------------------------------------------------------------------
    const int kv_blk_start = eff_start / 4;
    const int kv_blk_end   = (eff_start + N_pre) / 4;
    const size_t probe_bytes = static_cast<size_t>(kv_blk_end) * sizeof(float);
    const bool probe_fits = (work_scratch_bytes_ > (304ULL << 20)) &&
                            (probe_bytes <= work_scratch_bytes_ - aux_off);
    if (cfg_.photon_mode_b || N_tail < 256 || N_pre < 64 || !probe_fits) {
        return forward_tokens(suffix_tokens + N_pre, N_tail, compute_logits, nullptr);
    }

    const int N_probe    = 256;
    const int N_tail_pre = N_tail - N_probe;
    Hash128 leaf_hash{};       // the boundary this prefill can be restored from
    bool leaf_captured = false;

    static const bool dsa_enabled = (std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0);
    static const int dsa_budget_env = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_BUDGET");
        return s ? std::atoi(s) : -1; // < 0 => context-adaptive scaling
    }();
    static const bool dsa_dbg = (std::getenv("HF_PHOTON_DSA_DEBUG") != nullptr);
    static const bool v4_enabled = (std::getenv("HF_PHOTON_V4") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4")) != 0);
    static const int v4_budget_env = []() {
        const char* s = std::getenv("HF_PHOTON_V4_BUDGET");
        return s ? std::atoi(s) : 128;
    }();
    static const int v4_exp_fwd = []() {
        const char* s = std::getenv("HF_PHOTON_V4_FWD");
        return s ? std::atoi(s) : 12;
    }();
    static const int v4_exp_back = []() {
        const char* s = std::getenv("HF_PHOTON_V4_BACK");
        return s ? std::atoi(s) : 2;
    }();
    static const bool v4_dbg = (std::getenv("HF_PHOTON_V4_DEBUG") != nullptr);

    const size_t gdn_st_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
    const size_t gdn_cv_bytes = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
    const size_t ple_cv_bytes = DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
    const size_t idx_rw_bytes = ModelConfig::NUM_QSA_LAYERS * 4ULL * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    const int c_slot = state_.committed;
    const int w_slot = state_.working;

    std::vector<int> v4_pre_tiles;
    const int halo_toks_early = (eff_start >= 16 && (N_pre % 48) == 0) ? 16 : 0;
    static const bool dsa_split_l2_env = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_SPLIT_L2");
        return s ? (std::atoi(s) != 0) : true;
    }();
    const int n_q_tiles_probe = std::min(4, N_tail / 48);
    const int probe_toks = std::max(std::min(N_tail, 16), n_q_tiles_probe * 48);
    const size_t tail_l2_off = (work_scratch_bytes_ >= (368ULL << 20)) ? (364ULL << 20) : work_scratch_bytes_;
    const size_t probe_l2_bytes = static_cast<size_t>(probe_toks) * ModelConfig::HC_FLAT_DIM * sizeof(half);
    const size_t tail_l2_bytes = static_cast<size_t>(N_tail) * ModelConfig::HC_FLAT_DIM * sizeof(half);
    const bool use_probe_l2 = dsa_enabled && dsa_split_l2_env && (halo_toks_early == 16) && !diag_no_stage3b &&
                              collect_tile_sigs && !diag_reslift &&
                              (kv_.d_exact_blk_mask != nullptr && kv_.d_lazy_max_blk != nullptr && kv_blk_end <= kv_.max_blocks) &&
                              (work_scratch_bytes_ >= tail_l2_off + probe_l2_bytes + 65536ULL);
    const bool use_split_l2 = use_probe_l2 && (work_scratch_bytes_ >= tail_l2_off + tail_l2_bytes + 65536ULL);
    const int cached_l2_toks = use_split_l2 ? N_tail : probe_toks;
    half* d_tail_l2 = use_probe_l2 ? reinterpret_cast<half*>(ws + tail_l2_off) : nullptr;

    std::vector<float> h_lastb_gdn_st, h_pre_l02_gdn_st;
    std::vector<half> h_lastb_gdn_cv, h_lastb_ple_cv, h_pre_l02_gdn_cv, h_pre_l02_ple_cv;
    int64_t lastb_ple_ids[2] = {0, 0};
    int64_t pre_l02_ple_ids[2] = {state_.ple_last_ids[0], state_.ple_last_ids[1]};
    int split_last_b = 0;

    if (use_probe_l2) {
        if (!use_split_l2) {
            const size_t l02_st_f = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            const size_t l02_cv_h = 3ULL * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
            h_pre_l02_gdn_st.resize(l02_st_f);
            h_pre_l02_gdn_cv.resize(l02_cv_h);
            h_pre_l02_ple_cv.resize(DualSlotRecurrentState::PLE_CONV_HALFS);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_pre_l02_gdn_st.data(), state_.gdn_state[c_slot], l02_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_pre_l02_gdn_cv.data(), state_.gdn_conv[c_slot], l02_cv_h * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_pre_l02_ple_cv.data(), state_.ple_conv[c_slot], DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        }
        const int tail_start = eff_start + N_pre;
        const int tail_end   = total_M;
        split_last_b = (use_split_l2 && prefix_ring_.enabled())
            ? photon_tail_leaf_boundary(tail_start, tail_end, total_M, PrefixRingCache::BLOCK_TOKENS)
            : 0;
        const int max_sub = std::min(cfg_.max_prefill_chunk, 1024);

        // Step A: Run L0 -> L1.ple -> L1 -> L2 ONCE on N_tail, caching Post-L2 [N_tail, 8192] FP16 in d_tail_l2!
        int t_off = 0;
        while (t_off < N_tail) {
            check_cancel();
            int sub = std::min(max_sub, N_tail - t_off);
            if (split_last_b > tail_start + t_off && tail_start + t_off + sub > split_last_b) {
                sub = split_last_b - (tail_start + t_off);
            }
            std::vector<int64_t> hist(static_cast<size_t>(2 + sub));
            hist[0] = state_.ple_last_ids[0];
            hist[1] = state_.ple_last_ids[1];
            for (int i = 0; i < sub; ++i) hist[2 + i] = full_tokens[tail_start + t_off + i];

            if (ple_dma_in_flight_) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
                ple_dma_in_flight_ = false;
            }
            const int num_unique = host_dma_.prefetch_tokens_async(
                hist.data(), /*ctx_len=*/2, sub,
                d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
            host_dma_.wait_embed_on_stream(stream_compute_);
            launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, sub, stream_compute_);

            const float* pend_y = nullptr;
            const float* pend_post = nullptr;
            float* cur_post = d_post_a_;
            float* alt_post = d_post_b_;
            for (int l = 0; l < 3; ++l) {
                if (l == ModelConfig::PLE_LAYER_IDX) {
                    if (pend_y != nullptr) {
                        launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                        pend_y = nullptr; pend_post = nullptr;
                    }
                    host_dma_.wait_ple_on_stream(stream_compute_);
                    launch_ple_engram_forward(
                        d_streams_, weights_.ple,
                        d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                        state_, /*speculative_verify=*/false,
                        d_work_scratch_, cublas_, sub, stream_compute_);
                    HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                    ple_dma_in_flight_ = true;
                }
                const auto& lw = weights_.layers[l];
                launch_gated_residual_mix(
                    d_streams_, lw.attn_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, /*speculative_verify=*/false,
                    d_sublayer_y_, d_work_scratch_, cublas_, sub, stream_compute_);
                pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

                launch_gated_residual_mix(
                    d_streams_, lw.mlp_hc, pend_y, pend_post,
                    d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
                run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, sub);
                pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);
                if (dflash2_.loaded() && (tail_start + t_off + sub > total_M - Qwen4DFlash2::SWA)) {
                    const int tap_slot = dflash2_.tap_slot_for_layer(l);
                    if (tap_slot >= 0) {
                        dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, sub, stream_compute_);
                    }
                }
            }
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
            }
            if (use_split_l2) {
                const size_t n_elems = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
                trace_f32_to_f16_kernel<<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, stream_compute_>>>(
                    d_streams_, d_tail_l2 + static_cast<size_t>(t_off) * ModelConfig::HC_FLAT_DIM, n_elems);
            } else {
                const int cache_lo = N_tail - probe_toks;
                const int ov_lo = std::max(t_off, cache_lo);
                const int ov_hi = t_off + sub;
                if (ov_hi > ov_lo) {
                    const int skip = ov_lo - t_off;
                    const int cnt  = ov_hi - ov_lo;
                    const int dst  = ov_lo - cache_lo;
                    const size_t n_elems = static_cast<size_t>(cnt) * ModelConfig::HC_FLAT_DIM;
                    trace_f32_to_f16_kernel<<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, stream_compute_>>>(
                        d_streams_ + static_cast<size_t>(skip) * ModelConfig::HC_FLAT_DIM,
                        d_tail_l2 + static_cast<size_t>(dst) * ModelConfig::HC_FLAT_DIM,
                        n_elems);
                }
            }

            state_.ple_last_ids[0] = hist[sub];
            state_.ple_last_ids[1] = hist[sub + 1];

            if (split_last_b > tail_start && split_last_b < tail_end &&
                tail_start + t_off + sub == split_last_b) {
                const size_t l02_st_f = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
                const size_t l02_cv_h = 3ULL * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
                h_lastb_gdn_st.resize(l02_st_f);
                h_lastb_gdn_cv.resize(l02_cv_h);
                h_lastb_ple_cv.resize(DualSlotRecurrentState::PLE_CONV_HALFS);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_lastb_gdn_st.data(), state_.gdn_state[c_slot], l02_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_lastb_gdn_cv.data(), state_.gdn_conv[c_slot], l02_cv_h * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_lastb_ple_cv.data(), state_.ple_conv[c_slot], DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                lastb_ple_ids[0] = state_.ple_last_ids[0];
                lastb_ple_ids[1] = state_.ple_last_ids[1];
            }
            t_off += sub;
        }
    }

    // Early-arm d_exact_blk_mask (and in PHOTON-DSA / v4, run structural/Tri-Signal refresh BEFORE N_tail L3..L39!)
    if (kv_.d_exact_blk_mask != nullptr && kv_.d_lazy_max_blk != nullptr && kv_blk_end <= kv_.max_blocks) {
        const int total_blks = (total_M + 3) / 4;
        const int mask_len   = std::min(kv_.max_blocks, total_blks);
        lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
        for (int b = kv_blk_start; b < std::min(kv_blk_end, mask_len); ++b) lazy_exact_blk_mask_[b] = 0u;
        // Only mark whole 48-token tiles whose 12 blocks all ran at exact 1:1 (avoids partial-tile comp_logit_bias cliffs!)
        const int n_mixed_tiles = N_pre / 48;
        std::vector<uint8_t> mixed_tile_exact(static_cast<size_t>(n_mixed_tiles), 0u);
        for (int t = 0; t < n_mixed_tiles; ++t) {
            bool all_exact = true;
            for (int j = 0; j < 12; ++j) {
                const size_t lb = static_cast<size_t>(t * 12 + j);
                if (lb >= mixed_exact_blks.size() || mixed_exact_blks[lb] == 0u) {
                    all_exact = false;
                    break;
                }
            }
            if (all_exact) {
                mixed_tile_exact[static_cast<size_t>(t)] = 1u;
                for (int j = 0; j < 12; ++j) {
                    const int b = kv_blk_start + t * 12 + j;
                    if (b < mask_len) lazy_exact_blk_mask_[static_cast<size_t>(b)] = 1u;
                }
            }
        }

        if ((dsa_enabled || v4_enabled) && halo_toks_early == 16 && !diag_no_stage3b) {
            const int n_tiles = N_pre / 48;
            const int dsa_adaptive_budget = photon_dsa_adaptive_budget(n_tiles);
            const int raw_budget = dsa_enabled
                ? ((dsa_budget_env >= 0) ? dsa_budget_env : dsa_adaptive_budget)
                : v4_budget_env;
            const int eff_budget = std::min(raw_budget, std::max(32, n_tiles / 2));
            std::vector<uint8_t> none_exact = mixed_tile_exact;

            if (use_probe_l2) {
                // Step B: Tri-Signal GPU Probe (Post-L2 Cosine + L3 QSA Indexer + k-NN Novelty) in <0.35 ms!
                std::vector<float> h_idx, h_sem, h_nov;
                const int n_q_tiles = std::min(4, cached_l2_toks / 48);
                if (n_q_tiles >= 1 && photon_.collapse_w != nullptr) {
                    const int q_tail_toks = n_q_tiles * 48;
                    const half* q_tail_ptr = d_tail_l2 + static_cast<size_t>(cached_l2_toks - q_tail_toks) * ModelConfig::HC_FLAT_DIM;
                    half* d_q_sigs = reinterpret_cast<half*>(ws);
                    float* d_sim_q = reinterpret_cast<float*>(ws + (64ULL << 10));
                    float* d_sem_max = d_sim_q + static_cast<size_t>(n_q_tiles) * n_tiles;
                    photon_collapse_q_tail_to_sigs_kernel<<<n_q_tiles, 256, 0, stream_compute_>>>(
                        q_tail_ptr, photon_.collapse_w, d_q_sigs, n_q_tiles);
                    cublasSetStream(cublas_, stream_compute_);
                    const float one = 1.0f, zero = 0.0f;
                    cublasGemmEx(
                        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_tiles, n_q_tiles, 512,
                        &one,
                        d_tile_sigs, CUDA_R_16F, 512,
                        d_q_sigs, CUDA_R_16F, 512,
                        &zero,
                        d_sim_q, CUDA_R_32F, n_tiles,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    photon_reduce_max_cols_kernel<<<(n_tiles + 255) / 256, 256, 0, stream_compute_>>>(
                        d_sim_q, d_sem_max, n_tiles, n_q_tiles);
                    h_sem.resize(static_cast<size_t>(n_tiles));
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_sem.data(), d_sem_max, static_cast<size_t>(n_tiles) * sizeof(float),
                                                  cudaMemcpyDeviceToHost, stream_compute_));
                }

                // QSA Layer-3 (qsa_ord=0) Indexer Probe over last P=16 query tokens
                const int P_probe = std::min(cached_l2_toks, 16);
                if (P_probe >= 1) {
                    const half* p_l2 = d_tail_l2 + static_cast<size_t>(cached_l2_toks - P_probe) * ModelConfig::HC_FLAT_DIM;
                    const size_t p_elems = static_cast<size_t>(P_probe) * ModelConfig::HC_FLAT_DIM;
                    trace_f16_to_f32_kernel<<<static_cast<unsigned int>((p_elems + 255) / 256), 256, 0, stream_compute_>>>(
                        p_l2, d_streams_, p_elems);
                    launch_gated_residual_mix(
                        d_streams_, weights_.layers[3].attn_hc, nullptr, nullptr,
                        d_mixed_, d_post_a_, d_work_scratch_, cublas_, P_probe, stream_compute_);
                    float* d_idx_scores = reinterpret_cast<float*>(ws + aux_off);
                    launch_qsa_probe_idx_tile_scores(
                        d_mixed_, weights_.layers[3].qsa, 0, kv_, t2,
                        P_probe, total_M - P_probe, kv_blk_start, n_tiles,
                        d_idx_scores, d_work_scratch_, cublas_, stream_compute_);
                    h_idx.resize(static_cast<size_t>(n_tiles));
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_idx_scores, static_cast<size_t>(n_tiles) * sizeof(float),
                                                  cudaMemcpyDeviceToHost, stream_compute_));
                }

                // k-NN structural novelty on d_tile_sigs (using [0..340 MiB) scratch so d_tail_l2 at 364 MiB is safe!)
                if (n_tiles >= 16 && n_tiles <= 4096) {
                    float* d_nov_out = reinterpret_cast<float*>(ws + aux_off + (4ULL << 20));
                    float* d_sim_mat = reinterpret_cast<float*>(ws);
                    const int max_t_chunk = std::max(1, std::min(n_tiles, static_cast<int>((128ULL << 20) /
                        (static_cast<size_t>(n_tiles) * sizeof(float)))));
                    cublasSetStream(cublas_, stream_compute_);
                    const float one = 1.0f, zero = 0.0f;
                    for (int t0 = 0; t0 < n_tiles; t0 += max_t_chunk) {
                        const int tc = std::min(max_t_chunk, n_tiles - t0);
                        cublasGemmEx(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_tiles, tc, 512,
                            &one,
                            d_tile_sigs, CUDA_R_16F, 512,
                            d_tile_sigs + static_cast<size_t>(t0) * 512, CUDA_R_16F, 512,
                            &zero,
                            d_sim_mat, CUDA_R_32F, n_tiles,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        photon_knn8_novelty_score_kernel<float><<<tc, 256, 0, stream_compute_>>>(
                            d_sim_mat, d_nov_out, t0, tc, n_tiles);
                    }
                    h_nov.resize(static_cast<size_t>(n_tiles));
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_nov.data(), d_nov_out, static_cast<size_t>(n_tiles) * sizeof(float),
                                                  cudaMemcpyDeviceToHost, stream_compute_));
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

                v4_pre_tiles = photon_dsa_select_tiles_v3(
                    full_tokens, eff_start, N_pre,
                    full_tokens + eff_start + N_pre, N_tail,
                    h_idx, h_sem, h_nov,
                    none_exact, eff_budget, /*is_warm_turn=*/false, dsa_dbg);
            } else {
                v4_pre_tiles = dsa_enabled
                    ? photon_dsa_select_segments(
                        full_tokens, eff_start, N_pre,
                        full_tokens + eff_start + N_pre, N_tail,
                        none_exact, eff_budget, /*is_warm_turn=*/false, dsa_dbg)
                    : photon_v4_select_bm25_tiles(
                        full_tokens, eff_start, N_pre,
                        full_tokens + eff_start + N_pre, N_tail,
                        none_exact, eff_budget, v4_exp_back, v4_exp_fwd);
            }
            if (!next_pinned_exact_ranges_.empty() && n_tiles > 0) {
                std::vector<uint8_t> has_t(static_cast<size_t>(n_tiles), 0u);
                for (int t : v4_pre_tiles) if (t >= 0 && t < n_tiles) has_t[t] = 1u;
                for (const auto& iv : next_pinned_exact_ranges_) {
                    const int t0 = std::max(0, (iv.first - eff_start) / 48);
                    const int t1 = std::min(n_tiles, (iv.second - eff_start + 47) / 48);
                    for (int t = t0; t < t1; ++t) {
                        if (!has_t[t]) {
                            has_t[t] = 1u;
                            v4_pre_tiles.push_back(t);
                        }
                    }
                }
                std::sort(v4_pre_tiles.begin(), v4_pre_tiles.end());
                next_pinned_exact_ranges_.clear();
            }

            if (!v4_pre_tiles.empty()) {
                std::vector<int32_t>  v4_starts;
                std::vector<uint32_t> v4_is_head;
                const int max_spans_batch = use_probe_l2
                    ? std::min(16, std::max(1, cfg_.max_prefill_chunk / 64))
                    : std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
                build_seeded_islands_from_tiles(
                    v4_pre_tiles, eff_start, N_pre, max_spans_batch,
                    v4_starts, v4_is_head, &lazy_exact_blk_mask_);

                // Upload updated exactness mask BEFORE running island refresh (so quarantine is clean during refresh too!)
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(), mask_len, cudaMemcpyHostToDevice, stream_compute_));
                const int32_t max_b_early = kv_blk_end;
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_lazy_max_blk, &max_b_early, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));

                // Snapshot recurrent state + idx_raw before span refresh!
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot],  state_.gdn_conv[c_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot],  state_.ple_conv[c_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved,        kv_.idx_raw,              idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                const int64_t saved_ple_ids0[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
                const int saved_kv_len0 = kv_.seq_len;

                refresh_compressed_spans_exact(
                    full_tokens, v4_starts.data(), v4_is_head.data(),
                    static_cast<int>(v4_starts.size()), halo_toks_early,
                    use_probe_l2 ? 16 : 0);

                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  state_.gdn_conv[w_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  state_.ple_conv[w_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,              kv_.idx_raw_saved,        idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
                state_.ple_last_ids[0] = saved_ple_ids0[0];
                state_.ple_last_ids[1] = saved_ple_ids0[1];
                kv_.seq_len = saved_kv_len0;
                prefix_ring_.invalidate_vram_tracking(saved_kv_len0);

                if (v4_dbg) {
                    int n_isl = 0; for (uint32_t h : v4_is_head) if (h) ++n_isl;
                    std::fprintf(stderr, "[PHOTON-V4] pre-tail BM25: tiles=%zu/%d chunks64=%zu islands=%d N_tail=%d\n",
                                 v4_pre_tiles.size(), n_tiles, v4_starts.size(), n_isl, N_tail);
                }
                if (diag_print_err && !diag_exact_k.empty()) {
                    const size_t n_tok = static_cast<size_t>(N_pre);
                    std::vector<int8_t> pk(n_tok * 512), pv(n_tok * 512);
                    std::vector<half> pks(n_tok * 16), pvs(n_tok * 16);
                    std::fprintf(stderr, "[DIAG-SPAN-COS] Cosine on ONLY refreshed island tokens (%zu tiles):\n", v4_pre_tiles.size());
                    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
                        const size_t kv_src = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 512;
                        const size_t sc_src = (static_cast<size_t>(q) * kv_.max_tokens + eff_start) * 16;
                        HF_CUDA_CHECK(cudaMemcpyAsync(pk.data(),  kv_.k_int8  + kv_src, pk.size(), cudaMemcpyDeviceToHost, stream_compute_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(pks.data(), kv_.k_scale + sc_src, pks.size()*2, cudaMemcpyDeviceToHost, stream_compute_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(pv.data(),  kv_.v_int8  + kv_src, pv.size(), cudaMemcpyDeviceToHost, stream_compute_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(pvs.data(), kv_.v_scale + sc_src, pvs.size()*2, cudaMemcpyDeviceToHost, stream_compute_));
                        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                        double kd=0, ka=0, kb=0, vd=0, va=0, vb=0;
                        const int8_t* ek = diag_exact_k.data() + q * n_tok * 512;
                        const half* eks  = diag_exact_ks.data() + q * n_tok * 16;
                        const int8_t* ev = diag_exact_v.data() + q * n_tok * 512;
                        const half* evs  = diag_exact_vs.data() + q * n_tok * 16;
                        for (int tid : v4_pre_tiles) {
                            for (int dt = 0; dt < 48; ++dt) {
                                const size_t t = static_cast<size_t>(tid) * 48 + dt;
                                for (int g = 0; g < 16; ++g) {
                                    const float s1 = __half2float(eks[t*16+g]), s2 = __half2float(pks[t*16+g]);
                                    const float r1 = __half2float(evs[t*16+g]), r2 = __half2float(pvs[t*16+g]);
                                    for (int j = 0; j < 32; ++j) {
                                        const size_t idx = t*512 + g*32 + j;
                                        double a = ek[idx]*s1, b = pk[idx]*s2; kd += a*b; ka += a*a; kb += b*b;
                                        double c = ev[idx]*r1, d = pv[idx]*r2; vd += c*d; va += c*c; vb += d*d;
                                    }
                                }
                            }
                        }
                        std::fprintf(stderr, "  qsa[%d]: K_cos=%.4f | V_cos=%.4f\n",
                                     q, kd / (std::sqrt(ka*kb) + 1e-12), vd / (std::sqrt(va*vb) + 1e-12));
                    }
                }
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(), mask_len, cudaMemcpyHostToDevice, stream_compute_));
                const int32_t max_b_early = kv_blk_end;
                HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_lazy_max_blk, &max_b_early, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
            }
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(), mask_len, cudaMemcpyHostToDevice, stream_compute_));
            const int32_t max_b_early = kv_blk_end;
            HF_CUDA_CHECK(cudaMemcpyAsync(kv_.d_lazy_max_blk, &max_b_early, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
        }
    }

    // PHOTON-DSA fast single-pass exact tail (Split-L2 resumes L3..L39 from d_tail_l2 with 0% L0..L2 recompute!)
    if (dsa_enabled && halo_toks_early == 16 && !diag_no_stage3b) {
        if (use_probe_l2 && !use_split_l2 && !h_pre_l02_gdn_st.empty()) {
            const size_t l02_st_f = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
            const size_t l02_cv_h = 3ULL * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], h_pre_l02_gdn_st.data(), l02_st_f * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  h_pre_l02_gdn_cv.data(), l02_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  h_pre_l02_ple_cv.data(), DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            state_.ple_last_ids[0] = pre_l02_ple_ids[0];
            state_.ple_last_ids[1] = pre_l02_ple_ids[1];
        }
        const int tail_start = eff_start + N_pre;
        const int tail_end   = total_M;
        const int last_b     = photon_tail_leaf_boundary(tail_start, tail_end, total_M, PrefixRingCache::BLOCK_TOKENS);
        const float* out_logits = nullptr;

        auto run_tail_l339_range = [&](int abs_lo, int abs_hi, bool need_logits) -> const float* {
            const float* res = nullptr;
            const int max_sub = std::min(cfg_.max_prefill_chunk, 1024);
            int cur = abs_lo;
            while (cur < abs_hi) {
                check_cancel();
                const int sub = std::min(max_sub, abs_hi - cur);
                const int t_off = cur - tail_start;
                const int past_len = kv_.seq_len;
                const bool is_last = (cur + sub == abs_hi) && need_logits;
                const bool need_df2_taps = dflash2_.loaded() && (cur + sub > total_M - Qwen4DFlash2::SWA);

                const size_t n_elems = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
                trace_f16_to_f32_kernel<<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, stream_compute_>>>(
                    d_tail_l2 + static_cast<size_t>(t_off) * ModelConfig::HC_FLAT_DIM, d_streams_, n_elems);


                const float* pend_y = nullptr;
                const float* pend_post = nullptr;
                float* cur_post = d_post_a_;
                float* alt_post = d_post_b_;
                for (int l = 3; l < ModelConfig::NUM_LAYERS; ++l) {
                    const auto& lw = weights_.layers[l];
                    launch_gated_residual_mix(
                        d_streams_, lw.attn_hc, pend_y, pend_post,
                        d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
                    if (lw.is_qsa) {
                        launch_qsa_forward(
                            d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                            kv_, past_len, d_sublayer_y_, d_work_scratch_, sub, stream_compute_,
                            nullptr, false, cublas_, false, nullptr, t2);
                    } else {
                        launch_gdn_forward(
                            d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                            state_, /*speculative_verify=*/false,
                            d_sublayer_y_, d_work_scratch_, cublas_, sub, stream_compute_);
                    }
                    pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

                    launch_gated_residual_mix(
                        d_streams_, lw.mlp_hc, pend_y, pend_post,
                        d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
                    run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, sub);
                    pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);
                    if (need_df2_taps) {
                        const int tap_slot = dflash2_.tap_slot_for_layer(l);
                        if (tap_slot >= 0) {
                            dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, sub, stream_compute_);
                        }
                    }

                }
                if (is_last) {
                    launch_gated_residual_mix(
                        d_streams_, weights_.final_mixer, pend_y, pend_post,
                        d_mixed_, nullptr, d_work_scratch_, cublas_, sub, stream_compute_);
                    const float* last_streams = d_streams_ + static_cast<size_t>(sub - 1) * ModelConfig::HC_FLAT_DIM;
                    const half*  last_hidden  = d_mixed_   + static_cast<size_t>(sub - 1) * ModelConfig::HIDDEN_SIZE;
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_, last_streams,
                                                  ModelConfig::HC_FLAT_DIM * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, stream_compute_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_, last_hidden,
                                                  ModelConfig::HIDDEN_SIZE * sizeof(half),
                                                  cudaMemcpyDeviceToDevice, stream_compute_));
                    launch_exl3_linear(last_hidden, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
                    res = d_logits_;
                } else if (pend_y != nullptr) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                }
                kv_.seq_len += sub;
                if (need_df2_taps) {
                    const int skip = std::max(0, (total_M - Qwen4DFlash2::SWA) - cur);
                    dflash2_.ingest_taps(past_len + skip, sub - skip, stream_compute_, cublas_, d_work_scratch_, skip);
                } else if (dflash2_.loaded()) {
                    dflash2_.set_ctx_len(past_len + sub);
                }
                cur += sub;
            }
            return res;
        };

        if (prefix_ring_.enabled() && last_b > 0 && last_b <= total_context_capacity()) {
            if (last_b > tail_start) {
                const bool need_l = compute_logits && (last_b == tail_end);
                out_logits = use_split_l2
                    ? run_tail_l339_range(tail_start, last_b, need_l)
                    : forward_tokens(full_tokens + tail_start, last_b - tail_start, need_l, nullptr);
            }
            // If Split-L2 ran L0..L2 past last_b, swap in exact L0..L2 state at last_b for PrefixRing capture!
            std::vector<float> save_end_gdn_st;
            std::vector<half>  save_end_gdn_cv, save_end_ple_cv;
            int64_t save_end_ple_ids[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
            const bool swap_l02 = use_split_l2 && !h_lastb_gdn_st.empty() && last_b > tail_start && last_b < tail_end;
            if (swap_l02) {
                const size_t l02_st_f = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
                const size_t l02_cv_h = 3ULL * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
                save_end_gdn_st.resize(l02_st_f);
                save_end_gdn_cv.resize(l02_cv_h);
                save_end_ple_cv.resize(DualSlotRecurrentState::PLE_CONV_HALFS);
                HF_CUDA_CHECK(cudaMemcpyAsync(save_end_gdn_st.data(), state_.gdn_state[c_slot], l02_st_f * sizeof(float), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(save_end_gdn_cv.data(), state_.gdn_conv[c_slot], l02_cv_h * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(save_end_ple_cv.data(), state_.ple_conv[c_slot], DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], h_lastb_gdn_st.data(), l02_st_f * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  h_lastb_gdn_cv.data(), l02_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  h_lastb_ple_cv.data(), DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyHostToDevice, stream_compute_));
                state_.ple_last_ids[0] = lastb_ple_ids[0];
                state_.ple_last_ids[1] = lastb_ple_ids[1];
            }

            Hash128 ch{};
            for (int b = PrefixRingCache::BLOCK_TOKENS; b <= last_b; b += PrefixRingCache::BLOCK_TOKENS) {
                Hash128 ph = ch;
                const int blk_start = b - PrefixRingCache::BLOCK_TOKENS;
                ch = kvgov_chain_block(ph, full_tokens + blk_start, blk_start, b, pinned_prefix, tenant_salt);
                const size_t blk_off = static_cast<size_t>(blk_start / 4);
                const uint8_t* mask_slice = (blk_off + PrefixRingCache::BLOCK_IDX_BLKS <= lazy_exact_blk_mask_.size())
                    ? (lazy_exact_blk_mask_.data() + blk_off)
                    : nullptr;
                const bool is_front_pin = (b <= eff_start) && (tenant_salt.is_zero() || b <= pinned_prefix);
                if (b < last_b) {
                    prefix_ring_.capture_kv_only_boundary(
                        ph, ch, b, kv_, d_work_scratch_, stream_compute_, is_front_pin, mask_slice,
                        tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                } else {
                    prefix_ring_.capture_boundary(
                        ph, ch, b, state_, kv_, d_work_scratch_, stream_compute_,
                        eff_start, eff_start + N_pre, is_front_pin, /*supersede_parent_state=*/false, mask_slice,
                        tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                    prefix_ring_.mark_leaf_exact_mask_live(ch);
                    leaf_hash = ch;
                    leaf_captured = true;
                }
            }
            if (swap_l02) {
                const size_t l02_st_f = 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
                const size_t l02_cv_h = 3ULL * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], save_end_gdn_st.data(), l02_st_f * sizeof(float), cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  save_end_gdn_cv.data(), l02_cv_h * sizeof(half),  cudaMemcpyHostToDevice, stream_compute_));
                HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  save_end_ple_cv.data(), DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half), cudaMemcpyHostToDevice, stream_compute_));
                state_.ple_last_ids[0] = save_end_ple_ids[0];
                state_.ple_last_ids[1] = save_end_ple_ids[1];
            }
            if (tail_end > last_b) {
                out_logits = use_split_l2
                    ? run_tail_l339_range(last_b, tail_end, compute_logits)
                    : forward_tokens(full_tokens + last_b, tail_end - last_b, compute_logits, nullptr);
            }
        } else {
            out_logits = use_split_l2
                ? run_tail_l339_range(tail_start, tail_end, compute_logits)
                : forward_tokens(suffix_tokens + N_pre, N_tail, compute_logits, nullptr);
        }
        lazy_exact_tiles_ = v4_pre_tiles;
        if (leaf_captured && !lazy_exact_tiles_.empty()) {
            prefix_ring_.attach_tiles(leaf_hash, lazy_exact_tiles_);
        }
        if (total_M > start_offset) {
            append_recent_tokens(full_tokens + start_offset, total_M - start_offset);
        }
        if (kv_blk_end <= kv_.max_blocks && static_cast<int>(lazy_exact_tiles_.size()) < (N_pre / 48) &&
            kv_.d_exact_blk_mask != nullptr && kv_.d_unexact_blk_hits != nullptr && kv_.d_lazy_max_blk != nullptr) {
            lazy_prompt_tokens_.assign(full_tokens, full_tokens + total_M);
            lazy_comp_start_    = eff_start;
            lazy_comp_end_      = eff_start + N_pre;
            lazy_pinned_prefix_ = pinned_prefix;
            lazy_tenant_salt_   = tenant_salt;
            lazy_decode_steps_  = 0;
            lazy_triggers_used_ = 0;
            lazy_active_        = true;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
                lazy_exact_blk_mask_.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemsetAsync(
                kv_.d_unexact_blk_hits + kv_blk_start, 0,
                static_cast<size_t>(kv_blk_end - kv_blk_start) * sizeof(uint32_t), stream_compute_));
            const int32_t max_b = kv_blk_end;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
        }
        return out_logits;
    }

    if (N_tail_pre > 0) {
        const int tail_start = eff_start + N_pre;
        const int tail_end   = tail_start + N_tail_pre;
        const int last_b     = photon_tail_leaf_boundary(tail_start, tail_end, total_M, PrefixRingCache::BLOCK_TOKENS);
        if (prefix_ring_.enabled() && last_b > 0 && last_b <= total_context_capacity()) {
            if (last_b > tail_start) {
                forward_tokens(full_tokens + tail_start, last_b - tail_start, /*compute_logits=*/false, nullptr);
            }
            Hash128 ch{};
            for (int b = PrefixRingCache::BLOCK_TOKENS; b <= last_b; b += PrefixRingCache::BLOCK_TOKENS) {
                Hash128 ph = ch;
                const int blk_start = b - PrefixRingCache::BLOCK_TOKENS;
                ch = kvgov_chain_block(ph, full_tokens + blk_start, blk_start, b, pinned_prefix, tenant_salt);
                if (b < last_b) {
                    prefix_ring_.capture_kv_only_boundary(ph, ch, b, kv_, d_work_scratch_, stream_compute_,
                                                          /*pin=*/false, nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                } else {
                    // The leaf is the restore point of this PHOTON prefill: record the
                    // compressed range in front of it so a restore can re-arm LazyPHOTON.
                    prefix_ring_.capture_boundary(ph, ch, b, state_, kv_, d_work_scratch_, stream_compute_,
                                                  eff_start, eff_start + N_pre,
                                                  /*pin=*/false, /*supersede_parent_state=*/false, nullptr,
                                                  tier2_kv_.enabled ? &tier2_kv_ : nullptr);
                    leaf_hash = ch;
                    leaf_captured = true;
                }
            }
            if (tail_end > last_b) {
                forward_tokens(full_tokens + last_b, tail_end - last_b, /*compute_logits=*/false, nullptr);
            }
        } else {
            forward_tokens(suffix_tokens + N_pre, N_tail_pre, /*compute_logits=*/false, nullptr);
        }
    }

    // Snapshot recurrent state + QSA idx_raw at pos = total_M - N_probe into working/saved slots (ZERO extra VRAM!)
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[w_slot], state_.gdn_state[c_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[w_slot],  state_.gdn_conv[c_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[w_slot],  state_.ple_conv[c_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw_saved,        kv_.idx_raw,              idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    const int64_t saved_ple_ids[2] = { state_.ple_last_ids[0], state_.ple_last_ids[1] };
    const int saved_kv_len = kv_.seq_len; // == eff_start + N_pre + N_tail_pre == total_M - N_probe!

    // Stage 3a: Probe final 256 tokens (measuring QSA indexer spikes for last 128 query positions!)
    float* d_blk_excess = reinterpret_cast<float*>(ws + aux_off); // disjoint from forward scratch!
    HF_CUDA_CHECK(cudaMemsetAsync(d_blk_excess, 0, probe_bytes, stream_compute_));

    QsaPhotonCoarseHooks probe_hooks{};
    probe_hooks.probe_blk_excess    = d_blk_excess;
    probe_hooks.probe_blk_start     = kv_blk_start;
    probe_hooks.probe_prefix_blocks = kv_blk_end;
    probe_hooks.probe_m_start       = N_probe - 128;
    forward_tokens(full_tokens + saved_kv_len, N_probe, /*compute_logits=*/false, nullptr, &probe_hooks);

    std::vector<float> h_excess(static_cast<size_t>(kv_blk_end), 0.0f);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_excess.data(), d_blk_excess, probe_bytes,
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    std::vector<int32_t>  refresh_starts;
    std::vector<uint32_t> refresh_is_head;
    std::vector<int>      sel_tids; // 48-token tiles Stage 3b made exact (leaf memory)
    int picked_tiles_cnt = 0;
    const int halo_toks = (eff_start >= 16 && (N_pre % 48) == 0) ? 16 : 0;
    const int k_spans_budget = std::min(36, std::max(28, N_pre / 640));

    if (halo_toks == 16) {
        // Dual-Criterion Stage 3b Tile Selection:
        //   (A) Top-Down Query-Guided QSA Indexer Relevance (explicit passkeys, named entities/configs!)
        //   (B) Bottom-Up Post-L2 k-NN Structural Novelty / Anomaly Salience (unnamed PR bugs, diff hunks, unique headers!)
        const int n_tiles = N_pre / 48;
        struct ScoredTile { float score; int tid; };
        std::vector<ScoredTile> q_tiles;
        q_tiles.reserve(n_tiles);
        for (int t = 0; t < n_tiles; ++t) {
            float sc = 0.0f, mx = 0.0f;
            const int b0 = kv_blk_start + t * 12;
            for (int j = 0; j < 12; ++j) {
                const float v = h_excess[b0 + j];
                sc += v;
                if (v > mx) mx = v;
            }
            const float combined = sc + 2.0f * mx;
            if (combined > 1e-6f) q_tiles.push_back({combined, t});
        }
        std::sort(q_tiles.begin(), q_tiles.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.score > b.score; });

        std::vector<ScoredTile> nov_tiles;
        if (collect_tile_sigs && n_tiles >= 8) {
            // Tiled cuBLAS FP16 Tensor-Core k-NN cosine similarity [T_ROW, n_tiles] (0.04 ms!)
            constexpr int T_ROW = 256;
            float* d_sim_mat = reinterpret_cast<float*>(ws + aux_off); // up to 256 * 10240 * 4B = 10 MiB
            float* d_nov_out = d_sim_mat + static_cast<size_t>(T_ROW) * n_tiles;
            cublasSetStream(cublas_, stream_compute_);
            const float one = 1.0f, zero = 0.0f;
            for (int t_off = 0; t_off < n_tiles; t_off += T_ROW) {
                const int t_cnt = std::min(T_ROW, n_tiles - t_off);
                // Row-major [t_cnt, n_tiles] == col-major [n_tiles, t_cnt] = sigs_all^T [n_tiles, 512] @ sigs_sub [512, t_cnt]!
#if defined(__HIP_PLATFORM_AMD__)
                half* d_sim_f16 = reinterpret_cast<half*>(d_sim_mat);
                cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_tiles, t_cnt, 512,
                    &one,
                    d_tile_sigs, CUDA_R_16F, 512,
                    d_tile_sigs + static_cast<size_t>(t_off) * 512, CUDA_R_16F, 512,
                    &zero,
                    d_sim_f16, CUDA_R_16F, n_tiles,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                photon_knn8_novelty_score_kernel<half><<<t_cnt, 256, 0, stream_compute_>>>(
                    d_sim_f16, d_nov_out, t_off, t_cnt, n_tiles);
#else
                cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_tiles, t_cnt, 512,
                    &one,
                    d_tile_sigs, CUDA_R_16F, 512,
                    d_tile_sigs + static_cast<size_t>(t_off) * 512, CUDA_R_16F, 512,
                    &zero,
                    d_sim_mat, CUDA_R_32F, n_tiles,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                photon_knn8_novelty_score_kernel<float><<<t_cnt, 256, 0, stream_compute_>>>(
                    d_sim_mat, d_nov_out, t_off, t_cnt, n_tiles);
#endif
            }
            std::vector<float> h_nov(static_cast<size_t>(n_tiles), 0.0f);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_nov.data(), d_nov_out, static_cast<size_t>(n_tiles) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            nov_tiles.reserve(n_tiles);
            for (int t = 0; t < n_tiles; ++t) {
                if (h_nov[t] > 1e-5f) nov_tiles.push_back({h_nov[t], t});
            }
            std::sort(nov_tiles.begin(), nov_tiles.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.score > b.score; });
        }

        // Prepare LazyPHOTON exactness mask (1 = exact front/tail/refreshed/1:1-mixed tiles, 0 = still compressed!)
        // In PHOTON v4, lazy_exact_blk_mask_ already holds the pre-tail BM25 exact islands — do NOT wipe it!
        if (kv_blk_end <= kv_.max_blocks && v4_pre_tiles.empty()) {
            const int total_blks = (total_M + 3) / 4;
            const int mask_len   = std::min(kv_.max_blocks, total_blks);
            lazy_exact_blk_mask_.assign(static_cast<size_t>(mask_len), 1u);
            for (int b = kv_blk_start; b < std::min(kv_blk_end, mask_len); ++b) lazy_exact_blk_mask_[b] = 0u;
            for (int t = 0; t < n_tiles; ++t) {
                bool all_exact = true;
                for (int j = 0; j < 12; ++j) {
                    const size_t lb = static_cast<size_t>(t * 12 + j);
                    if (lb >= mixed_exact_blks.size() || mixed_exact_blks[lb] == 0u) {
                        all_exact = false;
                        break;
                    }
                }
                if (all_exact) {
                    for (int j = 0; j < 12; ++j) {
                        const int b = kv_blk_start + t * 12 + j;
                        if (b < mask_len) lazy_exact_blk_mask_[static_cast<size_t>(b)] = 1u;
                    }
                }
            }
        }

        std::vector<uint8_t> picked_tile(static_cast<size_t>(n_tiles), 0u);
        for (int t = 0; t < n_tiles; ++t) {
            bool all_exact = true;
            for (int j = 0; j < 12; ++j) {
                const size_t lb = static_cast<size_t>(t * 12 + j);
                if (lb >= mixed_exact_blks.size() || mixed_exact_blks[lb] == 0u) {
                    all_exact = false;
                    break;
                }
            }
            if (all_exact) picked_tile[static_cast<size_t>(t)] = 1u;
        }
        for (int t : v4_pre_tiles) {
            if (t >= 0 && t < n_tiles) picked_tile[t] = 1u;
        }
        sel_tids.reserve(k_spans_budget);
        auto add_tile = [&](int tid) {
            if (picked_tile[tid]) return false;
            picked_tile[tid] = 1u;
            sel_tids.push_back(tid);
            return true;
        };

        // Allocate 50% of refresh budget to Top-Down Query-Guided peaks and 50% to Bottom-Up k-NN Novelty peaks,
        // using 1D Non-Maximum Suppression (NMS, radius=3 tiles) + asymmetric causal header expansion
        // [tid - 3 .. tid + 1] (5 tiles = 240 toks + 16 halo = 256 = 4x64 chunks with ZERO remainder!)
        // so enclosing file/function/manifest headers above defective lines are 100% exact!
        const int q_quota   = nov_tiles.empty() ? k_spans_budget : (k_spans_budget / 2);
        const int nov_quota = k_spans_budget - q_quota;

        std::vector<int> q_nms_centers;
        int q_added = 0;
        for (size_t qi = 0; qi < q_tiles.size() && q_added < q_quota; ++qi) {
            const int tid = q_tiles[qi].tid;
            bool near_prev = false;
            for (int c : q_nms_centers) {
                if (std::abs(tid - c) <= 3) { near_prev = true; break; }
            }
            if (near_prev) continue;
            q_nms_centers.push_back(tid);
            if (add_tile(tid)) ++q_added;
            if (q_nms_centers.size() <= 4) {
                // Expand [tid - 2, tid - 1, tid + 1] around top-4 distinct query peaks
                for (int dt : {-1, -2, +1}) {
                    const int nt = tid + dt;
                    if (nt >= 0 && nt < n_tiles && q_added < q_quota) {
                        if (add_tile(nt)) ++q_added;
                    }
                }
            }
        }

        std::vector<int> nov_nms_centers;
        int nov_added = 0;
        for (size_t ni = 0; ni < nov_tiles.size() && nov_added < nov_quota; ++ni) {
            const int tid = nov_tiles[ni].tid;
            bool near_prev = false;
            for (int c : nov_nms_centers) {
                if (std::abs(tid - c) <= 3) { near_prev = true; break; }
            }
            if (near_prev) continue;
            nov_nms_centers.push_back(tid);
            if (add_tile(tid)) ++nov_added;
            if (nov_nms_centers.size() <= 5) {
                // Asymmetric causal header window [tid - 3, tid - 2, tid - 1, tid + 1] (5 tiles = 4x64 exact island!)
                for (int dt : {-1, -2, -3, +1}) {
                    const int nt = tid + dt;
                    if (nt >= 0 && nt < n_tiles && nov_added < nov_quota) {
                        if (add_tile(nt)) ++nov_added;
                    }
                }
            }
        }
        // Fill any remaining budget from q_tiles then nov_tiles
        for (const auto& qt : q_tiles) {
            if (static_cast<int>(sel_tids.size()) >= k_spans_budget) break;
            add_tile(qt.tid);
        }
        for (const auto& nt : nov_tiles) {
            if (static_cast<int>(sel_tids.size()) >= k_spans_budget) break;
            add_tile(nt.tid);
        }

        std::sort(sel_tids.begin(), sel_tids.end());
        picked_tiles_cnt = static_cast<int>(sel_tids.size());
        const int max_spans_batch = std::min(32, std::max(1, cfg_.max_prefill_chunk / 64));
        build_seeded_islands_from_tiles(
            sel_tids, eff_start, N_pre, max_spans_batch,
            refresh_starts, refresh_is_head, diag_no_stage3b ? nullptr : &lazy_exact_blk_mask_);

        // The leaf was packed before this refresh ran: remember what it made exact so a
        // restore can replay it.
        if (!v4_pre_tiles.empty()) {
            lazy_exact_tiles_ = v4_pre_tiles;
            lazy_exact_tiles_.insert(lazy_exact_tiles_.end(), sel_tids.begin(), sel_tids.end());
            std::sort(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end());
            lazy_exact_tiles_.erase(std::unique(lazy_exact_tiles_.begin(), lazy_exact_tiles_.end()), lazy_exact_tiles_.end());
        } else {
            lazy_exact_tiles_ = sel_tids;
        }
        picked_tiles_cnt = static_cast<int>(lazy_exact_tiles_.size());
        if (leaf_captured) prefix_ring_.attach_tiles(leaf_hash, lazy_exact_tiles_);

        if (std::getenv("HF_DEBUG_PHOTON") != nullptr) {
            int num_islands = 0;
            for (uint32_t h : refresh_is_head) if (h) ++num_islands;
            std::fprintf(stderr, "[PHOTON-DBG] eff_start=%d N_pre=%d n_tiles=%d q_tiles=%zu nov_tiles=%zu picked_tiles=%d chunks64=%zu islands=%d anchor=%d\n",
                         eff_start, N_pre, n_tiles, q_tiles.size(), nov_tiles.size(),
                         picked_tiles_cnt, refresh_starts.size(), num_islands, has_photon_gdn_anchor_ ? 1 : 0);
            std::fprintf(stderr, "  Top-10 nov tiles:");
            for (size_t i = 0; i < std::min<size_t>(10, nov_tiles.size()); ++i) {
                std::fprintf(stderr, " [t=%d pos=%d sc=%.5f]", nov_tiles[i].tid, eff_start + nov_tiles[i].tid * 48, nov_tiles[i].score);
            }
            std::fprintf(stderr, "\n  Top-10 q   tiles:");
            for (size_t i = 0; i < std::min<size_t>(10, q_tiles.size()); ++i) {
                std::fprintf(stderr, " [t=%d pos=%d sc=%.3f]", q_tiles[i].tid, eff_start + q_tiles[i].tid * 48, q_tiles[i].score);
            }
            std::fprintf(stderr, "\n");
        }
    } else {
        // Legacy fallback when eff_start < 16
        const int n_new_blks = N_pre / 4;
        std::vector<float> smooth(static_cast<size_t>(n_new_blks), 0.0f);
        for (int lb = 0; lb < n_new_blks; ++lb) {
            float v = h_excess[kv_blk_start + lb];
            if (lb > 0) v += 0.5f * h_excess[kv_blk_start + lb - 1];
            if (lb + 1 < n_new_blks) v += 0.5f * h_excess[kv_blk_start + lb + 1];
            smooth[lb] = v;
        }
        constexpr int SPAN_LEN = 64;
        auto local_blk_to_abs_p0 = [&](int lb) -> int32_t {
            int rel_p = ((lb * 4 - (SPAN_LEN / 2 - 2)) / 4) * 4;
            rel_p = std::max(0, std::min(N_pre - SPAN_LEN, rel_p));
            return static_cast<int32_t>(eff_start + rel_p);
        };
        for (int k = 0; k < k_spans_budget; ++k) {
            int best_lb = -1;
            float best_v = 1e-6f;
            for (int lb = 0; lb < n_new_blks; ++lb) {
                if (smooth[lb] > best_v) { best_v = smooth[lb]; best_lb = lb; }
            }
            if (best_lb < 0) break;
            const int32_t p0 = local_blk_to_abs_p0(best_lb);
            refresh_starts.push_back(p0);
            const int rel_p0 = p0 - eff_start;
            const int lb_lo = std::max(0, (rel_p0 - SPAN_LEN) / 4);
            const int lb_hi = std::min(n_new_blks, (rel_p0 + 2 * SPAN_LEN) / 4 + 1);
            for (int lb = lb_lo; lb < lb_hi; ++lb) {
                const int32_t pb = local_blk_to_abs_p0(lb);
                if (!(pb + SPAN_LEN <= p0 || pb >= p0 + SPAN_LEN)) smooth[lb] = 0.0f;
            }
        }
        std::sort(refresh_starts.begin(), refresh_starts.end());
        picked_tiles_cnt = static_cast<int>(refresh_starts.size());
    }

    // Stage 3b: Batched Halo-Warmed Seeded Contiguous Exact 1x Span Refresh!
    if (!refresh_starts.empty() && !diag_no_stage3b) {
        if (kv_.d_exact_blk_mask != nullptr && !lazy_exact_blk_mask_.empty()) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
                lazy_exact_blk_mask_.size() * sizeof(uint8_t),
                cudaMemcpyHostToDevice, stream_compute_));
        }
        refresh_compressed_spans_exact(
            full_tokens,
            refresh_starts.data(),
            refresh_is_head.empty() ? nullptr : refresh_is_head.data(),
            static_cast<int>(refresh_starts.size()),
            halo_toks);
    }

    // Restore exact recurrent state & QSA idx_raw at pos = saved_kv_len (= total_M - 256), then run final 256 exact tokens!
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_state[c_slot], state_.gdn_state[w_slot], gdn_st_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.gdn_conv[c_slot],  state_.gdn_conv[w_slot],  gdn_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(state_.ple_conv[c_slot],  state_.ple_conv[w_slot],  ple_cv_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv_.idx_raw,              kv_.idx_raw_saved,        idx_rw_bytes, cudaMemcpyDeviceToDevice, stream_compute_));
    state_.ple_last_ids[0] = saved_ple_ids[0];
    state_.ple_last_ids[1] = saved_ple_ids[1];
    kv_.seq_len = saved_kv_len;
    prefix_ring_.invalidate_vram_tracking(saved_kv_len);
    if (saved_kv_len > start_offset) {
        append_recent_tokens(full_tokens + start_offset, saved_kv_len - start_offset);
    }

    const float* out_logits = forward_tokens(full_tokens + saved_kv_len, N_probe, compute_logits, nullptr);

    // Arm LazyPHOTON On-Demand Decode-Time Exact KV Materialization AFTER prefill completes!
    if (halo_toks == 16 && kv_blk_end <= kv_.max_blocks &&
        picked_tiles_cnt < (N_pre / 48) &&
        kv_.d_exact_blk_mask != nullptr && kv_.d_unexact_blk_hits != nullptr && kv_.d_lazy_max_blk != nullptr) {
        lazy_prompt_tokens_.assign(full_tokens, full_tokens + total_M);
        lazy_comp_start_    = eff_start;
        lazy_comp_end_      = eff_start + N_pre;
        lazy_pinned_prefix_ = pinned_prefix;
        lazy_tenant_salt_   = tenant_salt;
        lazy_decode_steps_  = 0;
        lazy_triggers_used_ = 0;
        lazy_active_        = true;

        HF_CUDA_CHECK(cudaMemcpyAsync(
            kv_.d_exact_blk_mask, lazy_exact_blk_mask_.data(),
            lazy_exact_blk_mask_.size() * sizeof(uint8_t),
            cudaMemcpyHostToDevice, stream_compute_));
        HF_CUDA_CHECK(cudaMemsetAsync(
            kv_.d_unexact_blk_hits + kv_blk_start, 0,
            static_cast<size_t>(kv_blk_end - kv_blk_start) * sizeof(uint32_t), stream_compute_));
        const int32_t max_b = kv_blk_end;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            kv_.d_lazy_max_blk, &max_b, sizeof(int32_t), cudaMemcpyHostToDevice, stream_compute_));
    }

    return out_logits;
}

void HyperFoldEngine::compact_kv_mode_b(int num_exact_tokens) {
    if (!initialized_ || num_exact_tokens <= 0) return;
    invalidate_live_cursor();
    prefix_ring_.invalidate_vram_tracking(0);
    disarm_lazy_photon();
    launch_photon_mode_b_compact(kv_, num_exact_tokens, stream_compute_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
}

void HyperFoldEngine::run_photon_trace_pair(
    const int64_t* tokens,
    int N_pre,
    uint16_t* h_out_hbar2_f16,
    uint16_t* h_out_exact_qsa_f16,
    uint16_t* h_out_coarse_qsa_f16,
    uint16_t* h_out_exact_gdn_s_f16,
    uint16_t* h_out_coarse_gdn_s_f16
) {
    if (!initialized_ || N_pre <= 0 || (N_pre & 7) != 0 || N_pre > 8192) {
        throw std::runtime_error("run_photon_trace_pair requires 0 < N_pre <= 8192 multiple of 8");
    }
    const int M_c = N_pre / 8;

    // Temporary GPU staging buffers (offline tool only!)
    half*  d_hbar2   = nullptr;
    float* d_coarse2 = nullptr;
    half*  d_qk_tmp  = nullptr; // [1024, 512]
    half*  d_qv_tmp  = nullptr; // [1024, 512]
    half*  d_qi_tmp  = nullptr; // [1024, 128]
    half*  d_qpack   = nullptr; // [1024, 1152]
    half*  d_gdn_f16 = nullptr; // [27, 32, 128, 128]
    float* d_dmult8  = nullptr; // [32] = 8.0f
    float* d_ceff44  = nullptr; // [32] = 4.4f (closed-form multi-step DeltaNet baseline!)
    HF_CUDA_CHECK(cudaMalloc(&d_hbar2,   static_cast<size_t>(N_pre) * 2048 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_coarse2, static_cast<size_t>(M_c) * ModelConfig::HC_FLAT_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_qk_tmp,  1024ULL * 512 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qv_tmp,  1024ULL * 512 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qi_tmp,  1024ULL * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_qpack,   1024ULL * 1152 * sizeof(half)));
    const size_t gdn_27_elems = 27ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    HF_CUDA_CHECK(cudaMalloc(&d_gdn_f16, gdn_27_elems * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_dmult8,  32 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_ceff44,  32 * sizeof(float)));
    std::vector<float> h_eight(32, 8.0f), h_ceff(32, 4.4f);
    HF_CUDA_CHECK(cudaMemcpy(d_dmult8, h_eight.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ceff44, h_ceff.data(),  32 * sizeof(float), cudaMemcpyHostToDevice));

    // ---- PASS 1: Exact 1x across all 40 layers, capturing H^(2) + exact 10x QSA raw KV + exact 27x GDN states ----
    reset_state();
    int off = 0;
    while (off < N_pre) {
        const int sub = std::min(cfg_.max_prefill_chunk, N_pre - off);
        const int past_len = kv_.seq_len;
        std::vector<int64_t> hist(static_cast<size_t>(2 + sub));
        hist[0] = state_.ple_last_ids[0];
        hist[1] = state_.ple_last_ids[1];
        for (int i = 0; i < sub; ++i) hist[2 + i] = tokens[off + i];

        if (ple_dma_in_flight_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
            ple_dma_in_flight_ = false;
        }
        const int num_unique = host_dma_.prefetch_tokens_async(
            hist.data(), 2, sub, d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, true);
        host_dma_.wait_embed_on_stream(stream_compute_);
        launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, sub, stream_compute_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;

        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (l == ModelConfig::PLE_LAYER_IDX) {
                if (pend_y) {
                    launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                    pend_y = nullptr; pend_post = nullptr;
                }
                host_dma_.wait_ple_on_stream(stream_compute_);
                launch_ple_engram_forward(
                    d_streams_, weights_.ple, d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                    state_, false, d_work_scratch_, cublas_, sub, stream_compute_);
                HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
                ple_dma_in_flight_ = true;
            }
            const auto& lw = weights_.layers[l];
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
            if (lw.is_qsa) {
                const int qo = ModelConfig::qsa_layer_ordinal(l);
                QsaPhotonCoarseHooks dh{};
                dh.dump_k_raw_out     = d_qk_tmp;
                dh.dump_v_out         = d_qv_tmp;
                dh.dump_idx_k_raw_out = d_qi_tmp;
                launch_qsa_forward(
                    d_mixed_, lw.qsa, qo, kv_, past_len, d_sublayer_y_, d_work_scratch_,
                    sub, stream_compute_, nullptr, false, cublas_, false, &dh, nullptr);
                trace_pack_qsa_1152_kernel<<<sub, 256, 0, stream_compute_>>>(d_qk_tmp, d_qv_tmp, d_qi_tmp, d_qpack, sub);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_out_exact_qsa_f16 + (static_cast<size_t>(qo) * N_pre + off) * 1152,
                    d_qpack, static_cast<size_t>(sub) * 1152 * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, stream_compute_));
            } else {
                launch_gdn_forward(
                    d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                    state_, false, d_sublayer_y_, d_work_scratch_, cublas_, sub, stream_compute_);
            }
            pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, sub, stream_compute_);
            run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, sub);
            pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

            if (l == 2) {
                // Capture exact Post-L2 H^(2) collapsed + mean-pooled C=8!
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
                pend_y = nullptr; pend_post = nullptr;
                trace_collapse_and_meanpool_c8_kernel<<<sub / 8, 256, 0, stream_compute_>>>(
                    d_streams_,
                    d_hbar2 + static_cast<size_t>(off) * 2048,
                    d_coarse2 + static_cast<size_t>(off / 8) * ModelConfig::HC_FLAT_DIM,
                    sub);
            }
        }
        if (pend_y) launch_gated_residual_apply(d_streams_, pend_y, pend_post, sub, stream_compute_);
        kv_.seq_len += sub;
        state_.ple_last_ids[0] = hist[sub];
        state_.ple_last_ids[1] = hist[sub + 1];
        off += sub;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_out_hbar2_f16, d_hbar2, static_cast<size_t>(N_pre) * 2048 * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    if (h_out_exact_gdn_s_f16) {
        const float* s3 = state_.gdn_state[state_.committed] + 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<(gdn_27_elems + 255) / 256, 256, 0, stream_compute_>>>(s3, d_gdn_f16, gdn_27_elems);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out_exact_gdn_s_f16, d_gdn_f16, gdn_27_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream_compute_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // ---- PASS 2: Coarse C=8 Sweep through L3..L39 on d_coarse2 [M_c, 4, 2048] (exact runtime Mode-A RoPE 8m+3.5!) ----
    // Keep Pass-1's exact KV cache intact so Pass 2 attends with chunk-center RoPE (8m+3.5) over exact [0..N_pre-1]!
    state_.reset(stream_compute_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    ple_dma_in_flight_ = false;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_streams_, d_coarse2,
                                  static_cast<size_t>(M_c) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;
    PhotonGdnLayerGate default_gate{};
    default_gate.decay_mult = d_dmult8;
    default_gate.c_eff      = d_ceff44;

    for (int l = 3; l < ModelConfig::NUM_LAYERS; ++l) {
        const auto& lw = weights_.layers[l];
        launch_gated_residual_mix(
            d_streams_, lw.attn_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M_c, stream_compute_);
        if (lw.is_qsa) {
            const int qo = ModelConfig::qsa_layer_ordinal(l);
            QsaPhotonCoarseHooks dh{};
            dh.dump_k_raw_out        = d_qk_tmp;
            dh.dump_v_out            = d_qv_tmp;
            dh.dump_idx_k_raw_out    = d_qi_tmp;
            dh.trace_attend_exact_kv = true;
            launch_qsa_forward(
                d_mixed_, lw.qsa, qo, kv_, 0, d_sublayer_y_, d_work_scratch_,
                M_c, stream_compute_, nullptr, false, cublas_, false, &dh, nullptr);
            trace_pack_qsa_1152_kernel<<<M_c, 256, 0, stream_compute_>>>(d_qk_tmp, d_qv_tmp, d_qi_tmp, d_qpack, M_c);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_out_coarse_qsa_f16 + static_cast<size_t>(qo) * M_c * 1152,
                d_qpack, static_cast<size_t>(M_c) * 1152 * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, stream_compute_));
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, false, d_sublayer_y_, d_work_scratch_, cublas_, M_c, stream_compute_,
                nullptr, nullptr, nullptr, &default_gate);
        }
        pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);

        launch_gated_residual_mix(
            d_streams_, lw.mlp_hc, pend_y, pend_post,
            d_mixed_, cur_post, d_work_scratch_, cublas_, M_c, stream_compute_);
        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M_c);
        pend_y = d_sublayer_y_; pend_post = cur_post; std::swap(cur_post, alt_post);
    }
    if (h_out_coarse_gdn_s_f16) {
        const float* s3 = state_.gdn_state[state_.committed] + 3ULL * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
        trace_f32_to_f16_kernel<<<(gdn_27_elems + 255) / 256, 256, 0, stream_compute_>>>(s3, d_gdn_f16, gdn_27_elems);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out_coarse_gdn_s_f16, d_gdn_f16, gdn_27_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream_compute_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    HF_CUDA_CHECK(cudaFree(d_hbar2));
    HF_CUDA_CHECK(cudaFree(d_coarse2));
    HF_CUDA_CHECK(cudaFree(d_qk_tmp));
    HF_CUDA_CHECK(cudaFree(d_qv_tmp));
    HF_CUDA_CHECK(cudaFree(d_qi_tmp));
    HF_CUDA_CHECK(cudaFree(d_qpack));
    HF_CUDA_CHECK(cudaFree(d_gdn_f16));
    HF_CUDA_CHECK(cudaFree(d_dmult8));
    HF_CUDA_CHECK(cudaFree(d_ceff44));
}

const float* HyperFoldEngine::forward_verify_speculative(const int64_t* tokens, int M, int branch_b_idx) {
    if (!initialized_ || M <= 0 || M > DualSlotRecurrentState::MAX_VERIFY_TOK) {
        throw std::runtime_error("forward_verify_speculative requires 1 <= M <= MAX_VERIFY_TOK");
    }
    if (kv_.seq_len + M > total_context_capacity()) {
        throw std::runtime_error("QSA KV cache capacity exceeded during speculative verify");
    }
    last_fwd_computed_argmax_ = false;
    const int past_len = kv_.seq_len;

    int64_t hist[2 + DualSlotRecurrentState::MAX_VERIFY_TOK];
    hist[0] = state_.ple_last_ids[0];
    hist[1] = state_.ple_last_ids[1];
    for (int i = 0; i < M; ++i) hist[2 + i] = tokens[i];

    // ULTRA-FAST STATIC CUDA/HIP GRAPH PATH FOR M=1..16 SPECULATIVE VERIFY (eliminates ~1,000 eager launches!)
    static const bool diag_prof_dec = (std::getenv("HF_DIAG_PROFILE_DECODE") != nullptr);
    static int diag_prof_ver_cnt = 0;
    const bool do_prof_ver = diag_prof_dec && (diag_prof_ver_cnt == 2 || (diag_prof_ver_cnt == 3 && past_len >= 4096));
    if (diag_prof_dec && !do_prof_ver && diag_prof_ver_cnt < 2) ++diag_prof_ver_cnt;
    const int ver_graph_limit = (tier2_kv_.enabled && tier2_kv_.has_vram_idx) ? max_context_tokens() : kv_.max_tokens;
    const int branch_b = branch_b_idx & 0xFF;
    const int fork_d   = (branch_b_idx >> 8) & 0xFF;
    auto tok_at_b = [&](int ld) -> int64_t {
        if (ld == -2) return state_.ple_last_ids[0];
        if (ld == -1) return state_.ple_last_ids[1];
        if (ld <= fork_d) return tokens[ld];
        return tokens[branch_b + (ld - fork_d - 1)];
    };
    // Keep persistent CUDA/HIP verify graphs for M <= 8 (hot DFlash2/MTP/n-gram steady-state),
    // tree verify (branch_b > 0), and any pre-captured graph.
    // Occasional long GaaD-lite linear drafts (M = 9..16 without a pre-captured graph) run
    // via the eager path below so we never lazily instantiate extra 40-layer graphs and OOM.
    const int ver_slot = state_.committed;
    const int ver_is_sparse = ((past_len + M - 1) >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
    const bool allow_ver_graph = (M <= 8 || branch_b > 0 || graph_ver_exec_[ver_slot][M][ver_is_sparse] != nullptr);
    if (!do_prof_ver && use_m1_cuda_graph_ && allow_ver_graph && host_dma_.has_disjoint_heads() &&
        kv_.seq_len + M <= ver_graph_limit) {
        int64_t ver_hists[DualSlotRecurrentState::MAX_VERIFY_TOK][3] = {};
        for (int i = 0; i < M; ++i) {
            if (branch_b > 0 && i >= branch_b) {
                const int ld = fork_d + 1 + (i - branch_b);
                ver_hists[i][0] = tok_at_b(ld - 2);
                ver_hists[i][1] = tok_at_b(ld - 1);
                ver_hists[i][2] = tok_at_b(ld);
            } else {
                ver_hists[i][0] = hist[i + 0];
                ver_hists[i][1] = hist[i + 1];
                ver_hists[i][2] = hist[i + 2];
            }
        }
        host_dma_.pack_multi_tokens_host(ver_hists, M, h_ver_pkt_->embed, h_ver_pkt_->ngram_rows);
        h_ver_pkt_->past_len = past_len;
        h_ver_pkt_->branch_b_idx = branch_b_idx;

        const int slot = state_.committed;
        const int is_sparse = ((past_len + M - 1) >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
        const bool was_cached = (graph_ver_exec_[slot][M][is_sparse] != nullptr);
        bool graph_ok = true;
        if (!was_cached) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < (128ULL << 20)) {
                graph_ok = false;
            } else {
                capture_verify_graph(slot, M, is_sparse);
            }
        }
        if (graph_ok && graph_ver_exec_[slot][M][is_sparse] != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_ver_pkt_, h_ver_pkt_, sizeof(VerifyInputPacket), cudaMemcpyHostToDevice, stream_compute_));
            cudaError_t lrc = cudaGraphLaunch(graph_ver_exec_[slot][M][is_sparse], stream_compute_);
            if (lrc == cudaSuccess) {
                if (was_cached) {
                    graph_hits_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    last_step_had_overhead_ = true;
                    graph_misses_.fetch_add(1, std::memory_order_relaxed);
                }
                return d_logits_;
            }
            if (lrc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                cudaGraphExecDestroy(graph_ver_exec_[slot][M][is_sparse]);
                graph_ver_exec_[slot][M][is_sparse] = nullptr;
            } else {
                HF_CUDA_CHECK(lrc);
            }
        }
    }
    graph_misses_.fetch_add(1, std::memory_order_relaxed);

    if (ple_dma_in_flight_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_ple_done_));
        ple_dma_in_flight_ = false;
    }
    const int num_unique = host_dma_.prefetch_tokens_async(
        hist, /*ctx_len=*/2, M,
        d_embed_stage_, d_ngram_rows_, d_ngram_inv_, d_ngram_heads_, /*fetch_embed=*/true);
    host_dma_.wait_embed_on_stream(stream_compute_);

    launch_expand_streams_bf16_to_f32(d_embed_stage_, d_streams_, M, stream_compute_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    float t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_moe = 0, t_lm = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (do_prof_ver) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }
    auto pb = [&]() { if (do_prof_ver) cudaEventRecord(ev0, stream_compute_); };
    auto pe = [&](float& acc) {
        if (do_prof_ver) {
            cudaEventRecord(ev1, stream_compute_);
            cudaEventSynchronize(ev1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
            acc += ms;
        }
    };

    const bool use_fp8 = use_hc_fp8_streams_ && (d_streams_fp8_.data != nullptr);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (l == ModelConfig::PLE_LAYER_IDX) {
            pb();
            if (pend_y != nullptr) {
                launch_gated_residual_apply(d_streams_, pend_y, pend_post, M, stream_compute_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            host_dma_.wait_ple_on_stream(stream_compute_);
            launch_ple_engram_forward(
                d_streams_, weights_.ple,
                d_ngram_rows_, d_ngram_heads_, d_ngram_inv_, num_unique,
                state_, /*speculative_verify=*/true,
                d_work_scratch_, cublas_, M, stream_compute_);
            HF_CUDA_CHECK(cudaEventRecord(ev_ple_done_, stream_compute_));
            ple_dma_in_flight_ = true;
            if (use_fp8) {
                launch_pack_streams_f32_to_fp8(d_streams_, d_streams_fp8_, M, stream_compute_);
            }
            pe(t_ple);
        }

        const auto& lw = weights_.layers[l];
        const bool layer_fp8 = use_fp8 && (l >= ModelConfig::PLE_LAYER_IDX);
        pb();
        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.attn_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        }
        pe(t_hc);

        pb();
        if (lw.is_qsa) {
            launch_qsa_forward(
                d_mixed_, lw.qsa, ModelConfig::qsa_layer_ordinal(l),
                kv_, past_len, d_sublayer_y_, d_work_scratch_, M, stream_compute_,
                nullptr, false, cublas_, /*speculative_verify=*/true,
                nullptr, tier2_kv_.enabled ? &tier2_kv_ : nullptr);
            pe(t_qsa);
        } else {
            launch_gdn_forward(
                d_mixed_, lw.gdn, ModelConfig::gdn_layer_ordinal(l),
                state_, /*speculative_verify=*/true,
                d_sublayer_y_, d_work_scratch_, cublas_, M, stream_compute_,
                stream_aux_, ev_fork_, ev_join_);
            pe(t_gdn);
        }
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        pb();
        if (layer_fp8) {
            launch_gated_residual_mix_fp8(
                d_streams_fp8_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        } else {
            launch_gated_residual_mix(
                d_streams_, lw.mlp_hc, pend_y, pend_post,
                d_mixed_, cur_post, d_work_scratch_, cublas_, M, stream_compute_);
        }
        pe(t_hc);

        pb();
        run_moe_layer(lw.layer_idx, d_mixed_, lw.moe, d_sublayer_y_, d_work_scratch_, M, /*use_aux=*/true);
        pe(t_moe);
        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
        if (dflash2_.loaded()) {
            const int tap_slot = dflash2_.tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                if (layer_fp8) {
                    launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_streams_, M, stream_compute_);
                }
                dflash2_.capture_tap(tap_slot, d_streams_, pend_y, pend_post, M, stream_compute_);
            }
        }
    }

    pb();
    if (use_fp8) {
        launch_gated_residual_mix_fp8(
            d_streams_fp8_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
        launch_unpack_streams_fp8_to_f32(d_streams_fp8_, d_verify_streams_, M, stream_compute_);
    } else {
        launch_gated_residual_mix(
            d_streams_, weights_.final_mixer, pend_y, pend_post,
            d_mixed_, nullptr, d_work_scratch_, cublas_, M, stream_compute_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_verify_streams_, d_streams_,
                                      static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream_compute_));
    }
    pe(t_hc);

    // Project ALL M verify positions through 6-bpw lm_head -> d_logits_ [M, 248320]!
    pb();
    launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, M, stream_compute_);
    pe(t_lm);
    if (do_prof_ver) {
        std::fprintf(stderr, "[PROF-VER M=%d past=%d] PLE=%.2fms HC=%.2fms GDN=%.2fms QSA=%.2fms MoE=%.2fms LM=%.2fms TOTAL=%.2fms\n",
                     M, past_len, t_ple, t_hc, t_gdn, t_qsa, t_moe, t_lm, t_ple + t_hc + t_gdn + t_qsa + t_moe + t_lm);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        ++diag_prof_ver_cnt;
    }
    return d_logits_;
}

void HyperFoldEngine::commit_speculative(const int64_t* verify_tokens, int num_accepted, int total_verify) {
    if (num_accepted <= 0 || num_accepted > total_verify) {
        throw std::runtime_error("commit_speculative: invalid num_accepted");
    }
    const int past_before = kv_.seq_len;
    launch_commit_recurrent_state(state_, weights_, num_accepted, total_verify, stream_compute_);
    launch_commit_qsa_indexer_state(kv_, weights_, past_before, num_accepted, total_verify, stream_compute_);

    // Update committed pre-collapse stream stack & collapsed hidden for accepted position `num_accepted - 1`
    const int last_acc = num_accepted - 1;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_streams_,
                                  d_verify_streams_ + static_cast<size_t>(last_acc) * ModelConfig::HC_FLAT_DIM,
                                  ModelConfig::HC_FLAT_DIM * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_last_mixed_,
                                  d_mixed_ + static_cast<size_t>(last_acc) * ModelConfig::HIDDEN_SIZE,
                                  ModelConfig::HIDDEN_SIZE * sizeof(half),
                                  cudaMemcpyDeviceToDevice, stream_compute_));

    kv_.seq_len += num_accepted;
    if (weights_.mtp_nanospec.valid()) {
        weights_.mtp_nanospec.ingest_tokens(verify_tokens, num_accepted, stream_compute_);
    }
    if (dflash2_.loaded()) {
        dflash2_.ingest_taps(past_before, num_accepted, stream_compute_);
    }
    append_recent_tokens(verify_tokens, num_accepted);
    if (num_accepted == 1) {
        state_.ple_last_ids[0] = state_.ple_last_ids[1];
        state_.ple_last_ids[1] = verify_tokens[0];
    } else {
        state_.ple_last_ids[0] = verify_tokens[num_accepted - 2];
        state_.ple_last_ids[1] = verify_tokens[num_accepted - 1];
    }
}

namespace {

// GaaD-lite / ToolChoiceForce safety invariant:
// While ToolChoiceForce waits for `</think>`, speculation may run to accelerate
// long  thinking...</think> reasoning. Every emitted token is scanned in order
// against the stop boundary *before* commit_speculative(), so the accepted
// prefix is truncated right after the closing token. KV / GDN / QSA indexer
// state therefore never advances past the stop token; the following
// force_tool.inject() sees the closing token as its uncommitted `pending`
// token and injects the forced <tool_call> prefix in the exact schema position.
static inline void gaad_lite_truncate_emitted(SpeculativeAcceptResult& res, int64_t stop_token) {
    if (stop_token < 0) return;
    for (int i = 0; i < res.num_emitted; ++i) {
        if (res.emitted_tokens[i] == stop_token) {
            res.num_emitted = i + 1;
            res.num_accepted_drafts = i;
            return;
        }
    }
}

} // namespace

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_mtp(
    int64_t pending_token,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter,
    int64_t stop_token
) {
    if (!weights_.mtp.loaded) {
        throw std::runtime_error("decode_step_speculative_mtp requires cfg.load_mtp = true");
    }
    const int avail_toks = total_context_capacity() - kv_.seq_len;
    draft_k = std::max(1, std::min(draft_k, DualSlotRecurrentState::MAX_VERIFY_TOK - 1));
    if (mtp_evict_enabled_) {
        // EVICT owns the depth when explicitly enabled: it may look past the
        // caller's adaptive hint, but never past a hard resource limit. Pure
        // host arithmetic (no sync): the draft/verify stream work is unchanged.
        const int eff_max_k = std::max(1, std::min({EvictPlanner::MAX_K,
                                                   DualSlotRecurrentState::MAX_VERIFY_TOK - 1,
                                                   avail_toks - 1}));
        draft_k = evict_planner_.select_k(eff_max_k);
    }

    // 1. Draft K tokens autoregressively with built-in MTP head (greedy draft for M2 validation!)
    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;

    const int mtp_base_pos = mtp_kv_.seq_len;
    const float* cur_streams = d_prev_streams_;
    float* next_streams = d_mtp_streams_a_;
    float* alt_streams  = d_mtp_streams_b_;
    int64_t cur_tok = pending_token;

    SamplingParams draft_greedy{};
    draft_greedy.temperature = 0.0f;

    const bool use_nanospec = weights_.mtp_nanospec.valid();
    if (use_nanospec) {
        weights_.mtp_nanospec.ingest_tokens(&pending_token, 1, stream_compute_);
    }

    // Snapshot the 4-slot indexer raw tail so rejected draft steps cannot corrupt
    // still-needed accepted block-start raw keys on rollback (replayed after verify).
    const bool mtp_snapshot_tail = mtp_kv_.ring_enabled() && (draft_k > 1);
    if (mtp_snapshot_tail) {
        HF_CUDA_CHECK(cudaMemcpyAsync(mtp_kv_.idx_raw_saved, mtp_kv_.idx_raw,
                                      4 * 128 * sizeof(half), cudaMemcpyDeviceToDevice, stream_compute_));
    }
    const bool mtp_idx_reuse = mtp_idx_reuse_enabled() && (mtp_base_pos >= 8192);
    const bool mtp_span_linear = (mtp_base_pos + draft_k <= mtp_kv_.max_tokens) && (mtp_kv_.ring_wrapped_flag == 0);
    const int mtp_sp_first = (mtp_base_pos >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
    const int mtp_sp_last  = ((mtp_base_pos + draft_k - 1) >= ModelConfig::QSA_SPARSE_THRESHOLD) ? 1 : 0;
    const bool mtp_nanospec_static = !use_nanospec ||
        (weights_.mtp_nanospec.active_count == weights_.mtp_nanospec.cap);
    const bool can_mtp_graph = mtp_graph_enabled() && use_m1_cuda_graph_ && !mtp_idx_reuse &&
        mtp_span_linear && (mtp_sp_first == mtp_sp_last) && mtp_nanospec_static &&
        d_embed_mapped_ != nullptr && h_mtp_pkt_ != nullptr && d_mtp_pkt_ != nullptr &&
        draft_k <= MtpGraphPacket::MAX_DRAFT_STEPS;

    bool ran_mtp_graph = false;
    if (can_mtp_graph) {
        const int sp = mtp_sp_first;
        const bool was_cached = (graph_mtp_exec_[draft_k][sp] != nullptr);
        if (!was_cached) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b >= (64ULL << 20)) {
                capture_mtp_graph(draft_k, sp);
            }
        }
        if (graph_mtp_exec_[draft_k][sp] != nullptr) {
            h_mtp_pkt_->draft_toks[0] = pending_token;
            for (int k = 0; k < draft_k; ++k) {
                h_mtp_pkt_->step_pos[k] = mtp_base_pos + k;
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_pkt_, h_mtp_pkt_, sizeof(MtpGraphPacket), cudaMemcpyHostToDevice, stream_compute_));
            cudaError_t lrc = cudaGraphLaunch(graph_mtp_exec_[draft_k][sp], stream_compute_);
            if (lrc == cudaSuccess) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    verify_tokens + 1, &d_mtp_pkt_->draft_toks[1],
                    static_cast<size_t>(draft_k) * sizeof(int64_t),
                    cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                if (was_cached) {
                    graph_hits_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    last_step_had_overhead_ = true;
                    graph_misses_.fetch_add(1, std::memory_order_relaxed);
                }
                ran_mtp_graph = true;
            } else if (lrc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                cudaGraphExecDestroy(graph_mtp_exec_[draft_k][sp]);
                graph_mtp_exec_[draft_k][sp] = nullptr;
            } else {
                HF_CUDA_CHECK(lrc);
            }
        }
    }

    if (!ran_mtp_graph) {
        graph_misses_.fetch_add(1, std::memory_order_relaxed);
        for (int k = 0; k < draft_k; ++k) {
            const int idx_reuse_mode = mtp_idx_reuse ? (k == 0 ? 1 : 2) : 0;
            int64_t d_tok = 0;
            if (use_nanospec) {
                auto* d_tok_i32 = reinterpret_cast<int32_t*>(d_argmax_out_);
                launch_mtp_single_step(
                    cur_streams, cur_tok, mtp_base_pos + k,
                    weights_, host_dma_, mtp_kv_,
                    next_streams, /*d_out_logits=*/nullptr, d_work_scratch_, cublas_, stream_compute_,
                    d_tok_i32, idx_reuse_mode);
                int32_t tok32 = 0;
                HF_CUDA_CHECK(cudaMemcpyAsync(&tok32, d_tok_i32, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                d_tok = static_cast<int64_t>(tok32);
            } else {
                launch_mtp_single_step(
                    cur_streams, cur_tok, mtp_base_pos + k,
                    weights_, host_dma_, mtp_kv_,
                    next_streams, d_mtp_logits_, d_work_scratch_, cublas_, stream_compute_,
                    nullptr, idx_reuse_mode);
                launch_sample_single_248k(d_mtp_logits_, draft_greedy, step_counter * 16 + k,
                                          d_work_scratch_, d_argmax_out_, stream_compute_);
                HF_CUDA_CHECK(cudaMemcpyAsync(&d_tok, d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            }
            verify_tokens[k + 1] = d_tok;
            cur_tok = d_tok;
            cur_streams = next_streams;
            std::swap(next_streams, alt_streams);
        }
    }

    // 2. Parallel target verification on M = draft_k + 1 tokens!
    const int M = draft_k + 1;
    forward_verify_speculative(verify_tokens, M);

    // 3. Exact full-248K speculative verification on GPU
    HF_CUDA_CHECK(cudaMemcpyAsync(d_spec_draft_, verify_tokens + 1,
                                  static_cast<size_t>(draft_k) * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, stream_compute_));
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_,
        /*draft_probs_full=*/nullptr, /*draft_probs_sub=*/nullptr, /*sub_to_full=*/nullptr, 0,
        draft_k, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(M) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    res.num_emitted = res.num_accepted_drafts + 1;
    gaad_lite_truncate_emitted(res, stop_token);
    if (mtp_evict_enabled_) evict_planner_.observe(draft_k, res.num_accepted_drafts);

    // 4. Commit (num_accepted_drafts + 1) tokens via 0 ns swap or ~18 us parallel replay!
    commit_speculative(verify_tokens, res.num_emitted, M);
    if (use_nanospec) {
        weights_.mtp_nanospec.ingest_tokens(res.emitted_tokens, res.num_emitted, stream_compute_);
    }
    // Restore pre-draft raw-tail entries for the unfinished block's leading slots when the
    // accepted prefix stays in the same 4-token block (rejected drafts may have cycled over them).
    const int new_mtp_len = mtp_base_pos + res.num_emitted;
    if (mtp_snapshot_tail && (mtp_base_pos & 3) > 0 &&
        ((new_mtp_len & ~3) == (mtp_base_pos & ~3))) {
        const int keep_slots = mtp_base_pos & 3;
        for (int s = 0; s < keep_slots; ++s) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                mtp_kv_.idx_raw + static_cast<size_t>(s) * 128,
                mtp_kv_.idx_raw_saved + static_cast<size_t>(s) * 128,
                128 * sizeof(half), cudaMemcpyDeviceToDevice, stream_compute_));
        }
    }
    // Refresh MTP KV slots [mtp_base_pos + 1 .. mtp_base_pos + num_emitted - 1] with exact
    const bool mtp_ring = mtp_kv_.ring_enabled();
    if (res.num_emitted >= 2 && (mtp_ring || mtp_base_pos + 1 < mtp_kv_.max_tokens)) {
        const int refresh_n = mtp_ring ? (res.num_emitted - 1)
                                       : std::min(res.num_emitted - 1, mtp_kv_.max_tokens - (mtp_base_pos + 1));
        launch_mtp_prefill_chunk(
            d_verify_streams_, verify_tokens + 1, refresh_n, mtp_base_pos + 1,
            weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
    }
    mtp_kv_.seq_len = mtp_ring ? (mtp_base_pos + res.num_emitted)
                               : std::min(mtp_kv_.max_tokens, mtp_base_pos + res.num_emitted);
    return res;
}

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_dfly2(
    int64_t pending_token,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter,
    double* out_draft_ms,
    double* out_verify_ms,
    int64_t stop_token
) {
    if (!dfly2_.loaded) {
        throw std::runtime_error("decode_step_speculative_dfly2 requires cfg.load_dfly2 = true");
    }
    const int avail_toks = total_context_capacity() - kv_.seq_len;
    if (avail_toks <= 1) {
        throw std::runtime_error("QSA KV cache capacity reached during speculative decode");
    }
    draft_k = std::max(1, std::min({draft_k, 5, avail_toks - 1}));
    const int M = draft_k + 1;
    last_step_had_overhead_ = false;

    // 1. Static CUDA Graph 5-step Cross-QSA DFly2 Draft purely on GPU (<= 0.95 ms, ZERO host sync across steps!)
    if (graph_dfly2_exec_[draft_k] == nullptr) {
        last_step_had_overhead_ = true;
        cudaGraph_t g = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
        launch_dfly2_draft_k_gpu(
            dfly2_, d_last_mixed_, d_embed_mapped_, kv_, d_dfly_pkt_,
            draft_k, d_spec_draft_, d_dfly_probs_sub_, d_work_scratch_, stream_compute_,
            tier2_kv_.enabled ? &tier2_kv_ : nullptr);
        HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &g));
        HF_CUDA_CHECK(cudaGraphInstantiate(&graph_dfly2_exec_[draft_k], g, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(g));
    }

    h_dfly_pkt_->pending_token   = pending_token;
    h_dfly_pkt_->seed            = params.seed;
    h_dfly_pkt_->step_counter    = step_counter;
    h_dfly_pkt_->target_past_len = kv_.seq_len;
    h_dfly_pkt_->temperature     = params.temperature;
    h_dfly_pkt_->top_p           = params.top_p;
    h_dfly_pkt_->top_k           = params.top_k;

    static const bool diag_prof_dfly = (std::getenv("HF_DIAG_PROFILE_DECODE") != nullptr);
    static int diag_prof_dfly_cnt = 0;
    const bool log_dfly = diag_prof_dfly && (diag_prof_dfly_cnt < 5);
    cudaEvent_t td0 = nullptr, td1 = nullptr, tv1 = nullptr;
    if (out_draft_ms || out_verify_ms || log_dfly) {
        HF_CUDA_CHECK(cudaEventCreate(&td0));
        HF_CUDA_CHECK(cudaEventCreate(&td1));
        HF_CUDA_CHECK(cudaEventCreate(&tv1));
        HF_CUDA_CHECK(cudaEventRecord(td0, stream_compute_));
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_dfly_pkt_, h_dfly_pkt_, sizeof(DFly2RuntimePacket),
                                  cudaMemcpyHostToDevice, stream_compute_));
    HF_CUDA_CHECK(cudaGraphLaunch(graph_dfly2_exec_[draft_k], stream_compute_));

    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;
    HF_CUDA_CHECK(cudaMemcpyAsync(verify_tokens + 1, d_spec_draft_,
                                  static_cast<size_t>(draft_k) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    if (td1) HF_CUDA_CHECK(cudaEventRecord(td1, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // 2. Parallel Target Verify on M = draft_k + 1 tokens (full 40-layer EXL3 backbone!)
    forward_verify_speculative(verify_tokens, M);

    // 3. Exact mathematically lossless Leviathan verification + full-248,320 residual/bonus sampling!
    const float* draft_probs_sub = (params.temperature > 1e-5f) ? d_dfly_probs_sub_ : nullptr;
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_,
        /*draft_probs_full=*/nullptr, draft_probs_sub, dfly2_.sub_to_full, static_cast<int>(dfly2_.hdr.sub_vocab),
        draft_k, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(M) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    res.num_emitted = res.num_accepted_drafts + 1;
    gaad_lite_truncate_emitted(res, stop_token);

    // 4. Dual-slot commit (0 ns pointer swap on full accept, ~370 us exact parallel replay on partial!)
    commit_speculative(verify_tokens, res.num_emitted, M);

    // 5. LazyPHOTON On-Demand Decode-Time Exact KV Materialization (zero cost unless attention shifts onto un-refreshed spans!)
    if (lazy_active_) {
        maybe_lazy_refresh_decode();
    }

    if (tv1) {
        HF_CUDA_CHECK(cudaEventRecord(tv1, stream_compute_));
        HF_CUDA_CHECK(cudaEventSynchronize(tv1));
        float dms = 0.0f, vms = 0.0f;
        HF_CUDA_CHECK(cudaEventElapsedTime(&dms, td0, td1));
        HF_CUDA_CHECK(cudaEventElapsedTime(&vms, td1, tv1));
        if (out_draft_ms)  *out_draft_ms  = dms;
        if (out_verify_ms) *out_verify_ms = vms;
        if (log_dfly) {
            std::fprintf(stderr, "[PROF-DFLY2 k=%d past=%d] draft=%.2fms verify+commit=%.2fms acc=%d\n",
                         draft_k, kv_.seq_len, dms, vms, res.num_accepted_drafts);
            ++diag_prof_dfly_cnt;
        }
        HF_CUDA_CHECK(cudaEventDestroy(td0));
        HF_CUDA_CHECK(cudaEventDestroy(td1));
        HF_CUDA_CHECK(cudaEventDestroy(tv1));
    }
    return res;
}

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_dflash2(
    int64_t pending_token,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter,
    double* out_draft_ms,
    double* out_verify_ms,
    int64_t stop_token
) {
    if (!dflash2_.loaded()) {
        throw std::runtime_error("decode_step_speculative_dflash2: DFlash-2 drafter not loaded");
    }
    const int avail_toks = total_context_capacity() - kv_.seq_len;
    if (avail_toks <= 1) {
        throw std::runtime_error("QSA KV cache capacity reached during DFlash-2 speculative decode");
    }
    draft_k = std::max(1, std::min({draft_k, Qwen4DFlash2::MAX_DRAFT, avail_toks - 1}));

    static const bool diag_prof_df2 = (std::getenv("HF_DIAG_PROFILE_DECODE") != nullptr);
    static int diag_prof_df2_cnt = 0;
    const bool log_df2 = diag_prof_df2 && (diag_prof_df2_cnt < 5);
    cudaEvent_t td0 = nullptr, td1 = nullptr, tv1 = nullptr;
    if (out_draft_ms || out_verify_ms || log_df2) {
        HF_CUDA_CHECK(cudaEventCreate(&td0));
        HF_CUDA_CHECK(cudaEventCreate(&td1));
        HF_CUDA_CHECK(cudaEventCreate(&tv1));
        HF_CUDA_CHECK(cudaEventRecord(td0, stream_compute_));
    }

    // 0. Zero-cost 4-gram prompt-echo fast path (greedy T=0): when recent context (up to 128K)
    //    contains an exact 4-gram suffix match, verify the echoed continuation directly and skip
    //    both the 5-layer DFlash-2 forward pass and the 248K lm_head GEMM!
    static const bool ngram_echo_en = (std::getenv("NEFON_NO_NGRAM_ECHO") == nullptr);
    int64_t draft_tokens[Qwen4DFlash2::BLOCK_SIZE] = {};
    int nd = 0;
    bool used_ngram_echo = false;
    if (ngram_echo_en && params.temperature <= 1e-5f) {
        const int n_echo = lookup_ngram_draft(pending_token, draft_k, draft_tokens);
        if (n_echo >= 2) {
            nd = n_echo;
            used_ngram_echo = true;
        }
    }

    if (!used_ngram_echo) {
        // 1. Parallel 5-layer Block-8 draft -> 7 hidden states [7, 2048] FP16 in d_mixed_
        dflash2_.forward_block8_hidden(pending_token, kv_.seq_len, d_embed_mapped_, d_mixed_, stream_compute_);
        // 2. Sub-vocab NanoSpec INT8 LM-head (when enabled via NEFON_DF2_NANOSPEC=1) OR
        //    graph-captured shared target lm_head + topk16 [draft_k, 248320 -> draft_k, 16]
        bool ran_topk_in_graph = false;
        if (weights_.mtp_nanospec.valid()) {
            weights_.mtp_nanospec.ingest_tokens(&pending_token, 1, stream_compute_);
            launch_mtp_nanospec_topk16(
                d_mixed_, weights_.lm_head, weights_.mtp_nanospec,
                dflash2_.cand_ids_buf(), dflash2_.cand_vals_buf(),
                d_logits_, reinterpret_cast<float*>(d_work_scratch_),
                draft_k, stream_compute_);
            ran_topk_in_graph = true;
        } else if (use_m1_cuda_graph_) {
            if (graph_df2_head_exec_[draft_k] == nullptr) {
                cudaGraph_t g = nullptr;
                HF_CUDA_CHECK(cudaStreamBeginCapture(stream_compute_, cudaStreamCaptureModeRelaxed));
                launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr,
                                   draft_k, stream_compute_);
                dflash2_.launch_topk16(d_logits_, ModelConfig::VOCAB_SIZE, draft_k, stream_compute_);
                HF_CUDA_CHECK(cudaStreamEndCapture(stream_compute_, &g));
                HF_CUDA_CHECK(cudaGraphInstantiate(&graph_df2_head_exec_[draft_k], g, nullptr, nullptr, 0));
                HF_CUDA_CHECK(cudaGraphDestroy(g));
            }
            HF_CUDA_CHECK(cudaGraphLaunch(graph_df2_head_exec_[draft_k], stream_compute_));
            ran_topk_in_graph = true;
        } else {
            launch_exl3_linear(d_mixed_, d_work_scratch_, weights_.lm_head, d_logits_, nullptr,
                               draft_k, stream_compute_);
        }
        // 3. Exact bilinear CandidateSelector lattice walk (top-16/slot, rank-256)
        nd = dflash2_.select_candidates(
            pending_token, d_logits_, ModelConfig::VOCAB_SIZE, draft_k,
            params.temperature, params.seed ^ step_counter, draft_tokens, stream_compute_,
            params.top_p, params.top_k, ran_topk_in_graph);
    }
    if (td1) HF_CUDA_CHECK(cudaEventRecord(td1, stream_compute_));

    // 4. Parallel target verify: generalized multi-token 2-branch tree
    //    [anchor, Branch A (d0..d_{nd_a-1}), Branch B (b0..b_{nd_b-1} forking from optimal depth fork_d)]
    //    On AMD RDNA3/4 WMMA (16x16x16), M <= 14..16 fits in ONE WMMA tile with 0 extra draft cost!
    static const bool tree_en = []() {
        const char* s = std::getenv("HF_DFLASH2_TREE");
        return s ? (std::atoi(s) != 0) : true;
    }();
    static const int tree_max_m = []() {
        if (const char* s = std::getenv("HF_DFLASH2_TREE_MAX_M")) {
            return std::max(8, std::min(DualSlotRecurrentState::MAX_VERIFY_TOK, std::atoi(s)));
        }
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        return 10;
#else
        return 8;
#endif
    }();
    static const float tree_max_p1 = []() {
        const char* s = std::getenv("HF_DFLASH2_TREE_MAX_P1");
        return s ? float(std::atof(s)) : ((tree_max_m > 8) ? 0.85f : 0.55f);
    }();
    static const float tree_min_p2 = []() {
        const char* s = std::getenv("HF_DFLASH2_TREE_MIN_P2");
        return s ? float(std::atof(s)) : ((tree_max_m > 8) ? 0.06f : 0.15f);
    }();
    static const float tree_step_ms = []() {
        const char* s = std::getenv("HF_DFLASH2_TREE_STEP_MS");
        return s ? float(std::atof(s)) : 0.50f;
    }();

    int nd_a = nd;
    int nd_b = 0;
    int fork_d = 0;
    int branch_b_idx = 0;
    int64_t branch_b_toks[Qwen4DFlash2::MAX_DRAFT] = {};
    float   branch_b_confs[Qwen4DFlash2::MAX_DRAFT] = {};

    // KVarN Branch-B tree verify is opt-in (NEFON_KVARN_TREE=1): on 256-expert top-8 MoE,
    // expanding verify from M<=8 to M=9..10 adds ~15-25% more unique experts/layer for only
    // ~8% more emitted tokens, so single-branch M<=8 with eff_min_yield=1.32 is faster by default.
    static const bool kvarn_tree_en = []() {
        const char* s = std::getenv("NEFON_KVARN_TREE");
        return s ? (std::atoi(s) != 0) : false;
    }();
    const bool kvarn_tree_ok = (kv_.kvarn_mode == kvarn::KVarNMode::OFF) ||
        (kvarn_tree_en && kv_.seq_len >= 128 && ((kv_.seq_len & 127) + tree_max_m < 128));
    const bool tree_infra_ok = !used_ngram_echo && tree_en && !diag_prof_df2 && use_m1_cuda_graph_ && host_dma_.has_disjoint_heads()
        && kvarn_tree_ok
        && (kv_.seq_len + tree_max_m <= kv_.max_tokens)
        && draft_k >= 2;
    if (tree_infra_ok) {
        // Pick the information-theoretically optimal fork depth f in [0 .. nd_a-1] maximizing reach(f) * p2(f)
        const int max_fork_search = (tree_max_m > 8) ? std::min(nd_a, 4) : 1;
        float reach = 1.0f;
        float best_gain = 0.0f;
        float best_reach = 1.0f;
        int best_f = -1;
        int64_t best_alt = -1;
        for (int f = 0; f < max_fork_search; ++f) {
            const int64_t alt = dflash2_.last_slot_alt_tok(f);
            const float fp1 = dflash2_.last_slot_p1(f);
            const float fp2 = dflash2_.last_slot_p2(f);
            const float gain = reach * fp2;
            if (alt >= 0 && alt != draft_tokens[f] && fp1 < tree_max_p1 && gain >= tree_min_p2 && gain > best_gain) {
                best_gain = gain;
                best_reach = reach;
                best_f = f;
                best_alt = alt;
            }
            reach *= std::max(0.0f, std::min(1.0f, dflash2_.last_slot_confs()[f]));
        }
        if (best_f >= 0) {
            if (tree_max_m <= 8) {
                // Legacy M<=8 path (CUDA / small-M): 1-token alt0 at fork_d=0
                nd_a = std::min(nd, draft_k - 1);
                fork_d = 0;
                branch_b_idx = nd_a + 1;
                branch_b_toks[0] = best_alt;
                branch_b_confs[0] = dflash2_.last_slot_p2(0);
                nd_b = 1;
            } else {
                // Full multi-token Branch B inside ONE 16x16x16 WMMA tile (zero sacrifice of Branch A!)
                fork_d = best_f;
                branch_b_idx = nd_a + 1;
                const int max_b = std::min(5, tree_max_m - branch_b_idx);
                int rolled = 0;
                if (max_b >= 1) {
                    rolled = dflash2_.rollout_branch_b(
                        fork_d, best_alt, max_b,
                        params.temperature, params.seed ^ step_counter,
                        branch_b_toks, branch_b_confs,
                        params.top_p, params.top_k);
                }
                // Bandwidth-bounded expert-coalesced tree pruning (Issue #34):
                // bounds (nd_a, nd_b) by cumulative confidence prod(p_draft) >= tau_ctx and
                // MoE unique-expert fan-out cost (`NEFON_TREE_TAU_CTX=0` disables pruning).
                if (rolled > 0) {
                    const float tau_ctx = spec_tree_tau_ctx_env();
                    if (tau_ctx > 0.0f || spec_tree_max_unique_experts_env() > 0) {
                        SpecTreePruneConfig pcfg{};
                        pcfg.tau_ctx = tau_ctx;
                        pcfg.max_tree_m = tree_max_m;
                        pcfg.max_unique_experts = spec_tree_max_unique_experts_env();
                        pcfg.bw.base_verify_ms = 13.0f;
                        pcfg.bw.ms_per_unique_expert = tree_step_ms * 0.12f;
                        const auto dec = prune_spec_tree_bandwidth_bounded(
                            dflash2_.last_slot_confs(), nd_a, fork_d,
                            branch_b_confs, rolled, pcfg);
                        nd_a = dec.nd_a;
                        nd_b = dec.nd_b;
                        branch_b_idx = (nd_b > 0) ? (nd_a + 1) : 0;
                    } else {
                        const float* confs_a = dflash2_.last_slot_confs();
                        float cp = 1.0f, exp_a = 1.0f;
                        for (int i = 0; i < nd_a; ++i) {
                            cp *= std::max(0.0f, std::min(1.0f, confs_a[i]));
                            exp_a += cp;
                        }
                        const float base_ms = 13.0f + tree_step_ms * float(1 + nd_a);
                        float best_rate = exp_a / base_ms;
                        int best_nb = 0;
                        float b_cum = best_reach;
                        float exp_tot = exp_a;
                        for (int j = 0; j < rolled; ++j) {
                            b_cum *= std::max(0.0f, std::min(1.0f, branch_b_confs[j]));
                            exp_tot += b_cum;
                            const float rate = exp_tot / (base_ms + tree_step_ms * float(j + 1));
                            if (rate > best_rate) {
                                best_rate = rate;
                                best_nb = j + 1;
                            }
                        }
                        nd_b = best_nb;
                    }
                }
                if (nd_b <= 0) branch_b_idx = 0;
            }
        }
    }
    // Single-branch cumulative-confidence bandwidth pruning for Branch A when no Branch B was added
    if (nd_b == 0 && nd_a > 1) {
        const float tau_ctx = spec_tree_tau_ctx_env();
        const int max_ue = spec_tree_max_unique_experts_env();
        if (tau_ctx > 0.0f || max_ue > 0) {
            SpecTreePruneConfig pcfg{};
            pcfg.tau_ctx = tau_ctx;
            pcfg.max_tree_m = std::max(2, 1 + nd_a);
            pcfg.max_unique_experts = max_ue;
            const auto dec = prune_spec_tree_bandwidth_bounded(
                dflash2_.last_slot_confs(), nd_a, 0, nullptr, 0, pcfg);
            nd_a = std::max(1, dec.nd_a);
        }
    }

    // Confidence-gated fast-skip to M=1: if expected accepted yield is too low to beat M=1,
    // skip multi-token verify and execute a 100%-lossless M=1 target step directly!
    static const float min_verify_yield_env = []() {
        if (const char* s = std::getenv("HF_DFLASH2_MIN_YIELD")) {
            return float(std::atof(s));
        }
        return -1.0f;
    }();
    const float min_verify_yield = (min_verify_yield_env >= 0.0f)
        ? min_verify_yield_env
#if defined(__HIP_PLATFORM_AMD__)
        : ((nd_b > 0 && tree_max_m > 8) ? 1.75f : 1.32f);
#else
        : 0.0f;
#endif
    if (!used_ngram_echo && min_verify_yield > 0.0f) {
        const float* confs = dflash2_.last_slot_confs();
        float cum_p = 1.0f;
        float exp_tok = 1.0f;
        float reach_fork = 1.0f;
        for (int i = 0; i < nd_a; ++i) {
            if (i == fork_d) reach_fork = cum_p;
            cum_p *= std::max(0.0f, std::min(1.0f, confs[i]));
            exp_tok += cum_p;
        }
        if (nd_b > 0) {
            float b_cum = reach_fork;
            for (int j = 0; j < nd_b; ++j) {
                b_cum *= std::max(0.0f, std::min(1.0f, branch_b_confs[j]));
                exp_tok += b_cum;
            }
        }
        if (exp_tok < min_verify_yield) {
            forward_tokens(&pending_token, 1, /*compute_logits=*/true);
            int64_t tok = sample_token_gpu(params, step_counter);
            SpeculativeAcceptResult res{};
            res.num_accepted_drafts = 0;
            res.num_emitted = 1;
            res.skipped_to_m1 = true;
            res.emitted_tokens[0] = tok;
            gaad_lite_truncate_emitted(res, stop_token);
            if (tv1) {
                HF_CUDA_CHECK(cudaEventRecord(tv1, stream_compute_));
                HF_CUDA_CHECK(cudaEventSynchronize(tv1));
                float dms = 0.0f, vms = 0.0f;
                HF_CUDA_CHECK(cudaEventElapsedTime(&dms, td0, td1));
                HF_CUDA_CHECK(cudaEventElapsedTime(&vms, td1, tv1));
                if (out_draft_ms)  *out_draft_ms  = dms;
                if (out_verify_ms) *out_verify_ms = vms;
                if (log_df2) {
                    std::fprintf(stderr, "[PROF-DFLASH2 k=%d past=%d] draft=%.2fms skip->m1=%.2fms exp=%.2f\n",
                                 nd, kv_.seq_len, dms, vms, exp_tok);
                    ++diag_prof_df2_cnt;
                }
                HF_CUDA_CHECK(cudaEventDestroy(td0));
                HF_CUDA_CHECK(cudaEventDestroy(td1));
                HF_CUDA_CHECK(cudaEventDestroy(tv1));
            }
            return res;
        }
    }

    const int M = (nd_b > 0) ? (1 + nd_a + nd_b) : (1 + nd_a);
    const int branch_b_spec = (nd_b > 0) ? (branch_b_idx | (fork_d << 8)) : 0;
    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;
    for (int i = 0; i < nd_a; ++i) verify_tokens[i + 1] = draft_tokens[i];
    for (int j = 0; j < nd_b; ++j) verify_tokens[branch_b_idx + j] = branch_b_toks[j];

    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_spec_draft_, draft_tokens, static_cast<size_t>(nd_a) * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream_compute_));

    forward_verify_speculative(verify_tokens, M, branch_b_spec);

    const bool use_q = (params.temperature > 1e-5f);
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_,
        /*draft_probs_full=*/nullptr,
        use_q ? dflash2_.draft_cand_probs() : nullptr,
        use_q ? dflash2_.draft_cand_ids() : nullptr,
        use_q ? Qwen4DFlash2::SEL_TOP_K : 0,
        nd_a, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_,
        /*per_slot_sub_ids=*/use_q);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(nd_a + 1) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    res.num_emitted = res.num_accepted_drafts + 1;

    // If Branch A missed right at `fork_d` and target's exact sample matches Branch B's first token `branch_b_toks[0]`,
    // accept Branch B (100% lossless!), verify all remaining Branch B continuations `branch_b_toks[1..nd_b-1]`,
    // and compact winning Branch B slots `[branch_b_idx ..] -> [fork_d + 1 ..]` before commit_speculative!
    if (nd_b > 0 && res.num_accepted_drafts == fork_d && res.emitted_tokens[fork_d] == branch_b_toks[0]) {
        int b_acc = 0;
        int64_t b_emitted[Qwen4DFlash2::MAX_DRAFT + 1] = {};
        if (nd_b == 1) {
            launch_sample_single_248k(
                d_logits_ + static_cast<size_t>(branch_b_idx) * ModelConfig::VOCAB_SIZE,
                params, step_counter * 16 + static_cast<uint64_t>(branch_b_idx),
                d_work_scratch_, d_argmax_out_, stream_compute_);
            HF_CUDA_CHECK(cudaMemcpyAsync(&b_emitted[0], d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        } else {
            const int b_drafts = nd_b - 1;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_spec_draft_, branch_b_toks + 1, static_cast<size_t>(b_drafts) * sizeof(int64_t),
                cudaMemcpyHostToDevice, stream_compute_));
            if (use_q) dflash2_.upload_branch_b_probs(fork_d, nd_b, stream_compute_);
            launch_speculative_verify_248k(
                d_logits_ + static_cast<size_t>(branch_b_idx) * ModelConfig::VOCAB_SIZE,
                d_spec_draft_,
                /*draft_probs_full=*/nullptr,
                use_q ? dflash2_.branch_b_cand_probs() : nullptr,
                use_q ? dflash2_.branch_b_cand_ids(fork_d) : nullptr,
                use_q ? Qwen4DFlash2::SEL_TOP_K : 0,
                b_drafts, params, step_counter * 16 + static_cast<uint64_t>(branch_b_idx),
                d_work_scratch_, d_spec_acc_, d_spec_emitted_, stream_compute_,
                /*per_slot_sub_ids=*/use_q);
            HF_CUDA_CHECK(cudaMemcpyAsync(&b_acc, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(b_emitted, d_spec_emitted_, static_cast<size_t>(b_drafts + 1) * sizeof(int64_t),
                                          cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        }

        const int b_commit_cnt = 1 + b_acc; // slots [branch_b_idx .. branch_b_idx + b_acc]
        res.num_accepted_drafts = fork_d + b_commit_cnt;
        res.num_emitted = res.num_accepted_drafts + 1;
        for (int k = 0; k < b_commit_cnt; ++k) {
            res.emitted_tokens[fork_d + 1 + k] = b_emitted[k];
        }

        // Compact winning Branch B slots `[branch_b_idx .. +b_commit_cnt-1]` -> `[fork_d + 1 .. +b_commit_cnt-1]`.
        // Copy one slot per ascending iteration so dst (`fork_d + 1 + k`) < src (`branch_b_idx + k`)
        // never overlaps within a single cudaMemcpyAsync call (bulk D2D copy with overlap is UB).
        launch_compact_recurrent_branch_b(state_, branch_b_idx, stream_compute_, fork_d, b_commit_cnt);
        launch_compact_qsa_branch_b(kv_, weights_, kv_.seq_len, branch_b_idx, stream_compute_,
                                    tier2_kv_.enabled ? &tier2_kv_ : nullptr, fork_d, b_commit_cnt);
        for (int k = 0; k < b_commit_cnt; ++k) {
            const int dst_slot = fork_d + 1 + k;
            const int src_slot = branch_b_idx + k;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_verify_streams_ + static_cast<size_t>(dst_slot) * ModelConfig::HC_FLAT_DIM,
                d_verify_streams_ + static_cast<size_t>(src_slot) * ModelConfig::HC_FLAT_DIM,
                static_cast<size_t>(ModelConfig::HC_FLAT_DIM) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_compute_));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_mixed_ + static_cast<size_t>(dst_slot) * ModelConfig::HIDDEN_SIZE,
                d_mixed_ + static_cast<size_t>(src_slot) * ModelConfig::HIDDEN_SIZE,
                static_cast<size_t>(ModelConfig::HIDDEN_SIZE) * sizeof(half),
                cudaMemcpyDeviceToDevice, stream_compute_));
            dflash2_.copy_tap_slot(src_slot, dst_slot, stream_compute_);
            verify_tokens[dst_slot] = branch_b_toks[k];
        }
    }

    gaad_lite_truncate_emitted(res, stop_token);
    commit_speculative(verify_tokens, res.num_emitted, M);
    if (weights_.mtp_nanospec.valid()) {
        weights_.mtp_nanospec.ingest_tokens(res.emitted_tokens, res.num_emitted, stream_compute_);
    }

    if (lazy_active_) {
        maybe_lazy_refresh_decode();
    }

    if (tv1) {
        HF_CUDA_CHECK(cudaEventRecord(tv1, stream_compute_));
        HF_CUDA_CHECK(cudaEventSynchronize(tv1));
        float dms = 0.0f, vms = 0.0f;
        HF_CUDA_CHECK(cudaEventElapsedTime(&dms, td0, td1));
        HF_CUDA_CHECK(cudaEventElapsedTime(&vms, td1, tv1));
        if (out_draft_ms)  *out_draft_ms  = dms;
        if (out_verify_ms) *out_verify_ms = vms;
        if (log_df2) {
            std::fprintf(stderr, "[PROF-DFLASH2 k=%d past=%d] draft=%.2fms verify+commit=%.2fms acc=%d\n",
                         nd, kv_.seq_len, dms, vms, res.num_accepted_drafts);
            ++diag_prof_df2_cnt;
        }
        HF_CUDA_CHECK(cudaEventDestroy(td0));
        HF_CUDA_CHECK(cudaEventDestroy(td1));
        HF_CUDA_CHECK(cudaEventDestroy(tv1));
    }
    return res;
}

SpeculativeAcceptResult HyperFoldEngine::decode_step_speculative_external(
    int64_t pending_token,
    const int64_t* draft_tokens,
    int draft_k,
    const SamplingParams& params,
    uint64_t step_counter,
    int64_t stop_token
) {
    const int avail_toks = total_context_capacity() - kv_.seq_len;
    if (avail_toks <= 1) {
        throw std::runtime_error("QSA KV cache capacity reached during external speculative decode");
    }
    draft_k = std::max(1, std::min({draft_k, DualSlotRecurrentState::MAX_VERIFY_TOK - 1, avail_toks - 1}));
    const int M = draft_k + 1;

    int64_t verify_tokens[DualSlotRecurrentState::MAX_VERIFY_TOK] = {};
    verify_tokens[0] = pending_token;
    for (int i = 0; i < draft_k; ++i) verify_tokens[i + 1] = draft_tokens[i];

    const bool mtp_ring = mtp_kv_.ring_enabled();
    const int mtp_base_pos = weights_.mtp.loaded ? mtp_kv_.seq_len : 0;
    if (weights_.mtp.loaded && kv_.seq_len > 0 && mtp_kv_.seq_len == kv_.seq_len - 1 &&
        (mtp_ring || mtp_kv_.seq_len < mtp_kv_.max_tokens)) {
        launch_mtp_prefill_chunk(
            d_prev_streams_, &pending_token, 1, mtp_kv_.seq_len,
            weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
        mtp_kv_.seq_len += 1;
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_spec_draft_, draft_tokens, static_cast<size_t>(draft_k) * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream_compute_));

    forward_verify_speculative(verify_tokens, M);

    // Exact lossless Leviathan verification with one-hot point-mass draft distribution q(x)=1{x=draft}
    launch_speculative_verify_248k(
        d_logits_, d_spec_draft_,
        /*draft_probs_full=*/nullptr, /*draft_probs_sub=*/nullptr, nullptr, 0,
        draft_k, params, step_counter, d_work_scratch_,
        d_spec_acc_, d_spec_emitted_, stream_compute_);

    SpeculativeAcceptResult res{};
    HF_CUDA_CHECK(cudaMemcpyAsync(&res.num_accepted_drafts, d_spec_acc_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaMemcpyAsync(res.emitted_tokens, d_spec_emitted_, static_cast<size_t>(M) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    res.num_emitted = res.num_accepted_drafts + 1;

    gaad_lite_truncate_emitted(res, stop_token);
    commit_speculative(verify_tokens, res.num_emitted, M);
    if (weights_.mtp_nanospec.valid()) {
        weights_.mtp_nanospec.ingest_tokens(res.emitted_tokens, res.num_emitted, stream_compute_);
    }

    if (weights_.mtp.loaded && res.num_emitted >= 2 && (mtp_ring || mtp_base_pos + 1 < mtp_kv_.max_tokens)) {
        const int refresh_n = mtp_ring ? (res.num_emitted - 1)
                                       : std::min(res.num_emitted - 1, mtp_kv_.max_tokens - (mtp_base_pos + 1));
        launch_mtp_prefill_chunk(
            d_verify_streams_, verify_tokens + 1, refresh_n, mtp_base_pos + 1,
            weights_, host_dma_, mtp_kv_, d_work_scratch_, cublas_, stream_compute_);
        mtp_kv_.seq_len = mtp_ring ? (mtp_base_pos + res.num_emitted)
                                   : std::min(mtp_kv_.max_tokens, mtp_base_pos + res.num_emitted);
    }

    if (lazy_active_) {
        maybe_lazy_refresh_decode();
    }
    return res;
}

int64_t HyperFoldEngine::sample_token_gpu(const SamplingParams& params, uint64_t step_counter) {
    if (params.temperature <= 1e-5f) return sample_argmax_gpu();
    launch_sample_single_248k(d_logits_, params, step_counter, d_work_scratch_, d_argmax_out_, stream_compute_);
    int64_t id = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&id, d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    return id;
}

int64_t HyperFoldEngine::sample_argmax_gpu() {
    if (!last_fwd_computed_argmax_) {
        launch_fast_argmax_vocab(d_logits_, d_work_scratch_, d_argmax_out_, ModelConfig::VOCAB_SIZE, stream_compute_);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    int64_t id = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&id, d_argmax_out_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
    return id;
}

void HyperFoldEngine::copy_last_logits_to_host(std::vector<float>& out_logits) const {
    out_logits.resize(ModelConfig::VOCAB_SIZE);
    HF_CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), d_logits_,
                                  ModelConfig::VOCAB_SIZE * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream_compute_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
}

void HyperFoldEngine::eval_sequence_logprobs(
    const int64_t* tokens,
    int M,
    std::vector<float>& out_token_logprobs,
    std::vector<float>* out_last_logits,
    int start_pos
) {
    out_token_logprobs.clear();
    if (!initialized_ || !tokens || M <= 0) {
        if (out_last_logits) out_last_logits->clear();
        return;
    }
    if (start_pos < 0 || start_pos > M) {
        throw std::invalid_argument("eval_sequence_logprobs: invalid start_pos");
    }
    if (start_pos == M) {
        if (out_last_logits) copy_last_logits_to_host(*out_last_logits);
        return;
    }

    constexpr int V = ModelConfig::VOCAB_SIZE;
    constexpr int MV = DualSlotRecurrentState::MAX_VERIFY_TOK;
    const int total_scored = (start_pos == 0) ? std::max(0, M - 1) : (M - start_pos);
    out_token_logprobs.assign(static_cast<size_t>(total_scored), 0.0f);
    std::vector<float> host_strip(static_cast<size_t>(MV) * V);
    int out_idx = 0;

    // If caller already prefilled `[0..start_pos)` with compute_logits=true, score the boundary
    // transition `P(tokens[start_pos] | tokens[0..start_pos-1])` from current `d_logits_`.
    if (start_pos > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(host_strip.data(), d_logits_,
                                      static_cast<size_t>(V) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_compute_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        double lse = 0.0;
        int32_t top1_id = 0;
        float top1_logit = 0.0f;
        compute_logsumexp_f64(host_strip.data(), V, lse, top1_id, top1_logit);
        const int64_t tgt = tokens[start_pos];
        out_token_logprobs[out_idx++] =
            (tgt >= 0 && tgt < V && std::isfinite(host_strip[tgt]))
                ? static_cast<float>(static_cast<double>(host_strip[tgt]) - lse)
                : -1e30f;
    }

    int offset = start_pos;
    while (offset < M) {
        const int chunk = std::min(M - offset, cfg_.max_prefill_chunk);
        const bool is_last_chunk = (offset + chunk == M);
        // Single-chunk forward_tokens runs the exact production path and leaves all `chunk`
        // post-final_mixer hidden vectors in `d_mixed_[0..chunk-1]` (FP16).
        forward_tokens(tokens + offset, chunk, /*compute_logits=*/true);

        const int n_eval = is_last_chunk ? ((out_last_logits != nullptr) ? chunk : std::max(0, chunk - 1))
                                         : chunk;
        for (int i = 0; i < n_eval; i += MV) {
            const int strip = std::min(n_eval - i, MV);
            const half* h_in = d_mixed_ + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE;
            launch_exl3_linear(h_in, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, strip, stream_compute_);
            HF_CUDA_CHECK(cudaMemcpyAsync(host_strip.data(), d_logits_,
                                          static_cast<size_t>(strip) * V * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_compute_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
            for (int k = 0; k < strip; ++k) {
                const int gpos = offset + i + k;
                const float* row = host_strip.data() + static_cast<size_t>(k) * V;
                if (gpos + 1 < M) {
                    double lse = 0.0;
                    int32_t top1_id = 0;
                    float top1_logit = 0.0f;
                    compute_logsumexp_f64(row, V, lse, top1_id, top1_logit);
                    const int64_t tgt = tokens[gpos + 1];
                    out_token_logprobs[out_idx++] =
                        (tgt >= 0 && tgt < V && std::isfinite(row[tgt]))
                            ? static_cast<float>(static_cast<double>(row[tgt]) - lse)
                            : -1e30f;
                }
                if (gpos == M - 1 && out_last_logits != nullptr) {
                    out_last_logits->assign(row, row + V);
                }
            }
            // Keep `d_logits_[0..V)` holding the final token's logits so callers may sample immediately.
            if (is_last_chunk && i + strip == n_eval && strip > 1 && offset + i + strip == M) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_logits_, d_logits_ + static_cast<size_t>(strip - 1) * V,
                    static_cast<size_t>(V) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_compute_));
            }
        }
        // If `out_last_logits == nullptr` and we skipped position M-1 above, recompute single last row
        // only when chunk > 1 had overwritten `d_logits_[0]` with earlier positions.
        if (is_last_chunk && out_last_logits == nullptr && n_eval > 0) {
            const half* last_h = d_mixed_ + static_cast<size_t>(chunk - 1) * ModelConfig::HIDDEN_SIZE;
            launch_exl3_linear(last_h, d_work_scratch_, weights_.lm_head, d_logits_, nullptr, 1, stream_compute_);
        }
        last_fwd_computed_argmax_ = false;
        offset += chunk;
    }
}

void HyperFoldEngine::extract_qsa_indexer_nope(
    const int64_t* tokens,
    int M,
    bool extract_keys,
    bool extract_queries,
    bool use_photon,
    std::vector<uint16_t>& out_k_blks_f16,
    std::vector<uint16_t>& out_q_f16
) {
    if (!initialized_ || M <= 0) {
        throw std::runtime_error("extract_qsa_indexer_nope: engine not initialized or M <= 0");
    }
    out_k_blks_f16.clear();
    out_q_f16.clear();
    reset_state();

    constexpr int L  = ModelConfig::NUM_QSA_LAYERS;
    constexpr int QH = ModelConfig::QSA_IDX_Q_HEADS;
    constexpr int D  = ModelConfig::QSA_IDX_HEAD_DIM;
    constexpr size_t q_tok_elems = static_cast<size_t>(QH) * D;

    if (extract_queries) {
        // Use a small chunked staging buffer carved from the tail of pre-allocated `d_work_scratch_`
        // (zero runtime cudaMalloc after arena_.freeze(), disjoint from forward_tokens working scratch!).
        const int q_chunk = std::max(1, std::min({M, 256, cfg_.max_prefill_chunk}));
        const size_t q_chunk_layer_stride = static_cast<size_t>(q_chunk) * q_tok_elems;
        const size_t q_chunk_bytes = align_up(static_cast<size_t>(L) * q_chunk_layer_stride * sizeof(half), 256);
        if (d_work_scratch_ == nullptr || work_scratch_bytes_ <= q_chunk_bytes + (160ULL << 20)) {
            throw std::runtime_error("extract_qsa_indexer_nope: insufficient work_scratch_bytes_ for query staging");
        }
        const size_t tail_off = (work_scratch_bytes_ - q_chunk_bytes) & ~size_t(255);
        half* d_q_nope = reinterpret_cast<half*>(static_cast<uint8_t*>(d_work_scratch_) + tail_off);

        const size_t q_layer_stride = static_cast<size_t>(M) * q_tok_elems;
        out_q_f16.resize(static_cast<size_t>(L) * q_layer_stride);

        for (int off = 0; off < M; off += q_chunk) {
            const int cur_m = std::min(q_chunk, M - off);
            const size_t cur_layer_stride = static_cast<size_t>(cur_m) * q_tok_elems;
            QsaPhotonCoarseHooks qh{};
            qh.dump_idx_q_nope_out     = d_q_nope;
            qh.dump_idx_q_layer_stride = cur_layer_stride;
            forward_tokens(tokens + off, cur_m, /*compute_logits=*/false, /*hooks=*/nullptr, &qh);

            for (int l = 0; l < L; ++l) {
                uint16_t* dst = out_q_f16.data()
                    + static_cast<size_t>(l) * q_layer_stride
                    + static_cast<size_t>(off) * q_tok_elems;
                const half* src = d_q_nope + static_cast<size_t>(l) * cur_layer_stride;
                HF_CUDA_CHECK(cudaMemcpyAsync(dst, src, cur_layer_stride * sizeof(half),
                                              cudaMemcpyDeviceToHost, stream_compute_));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        }
    } else if (use_photon && has_photon() && M >= cfg_.photon_threshold) {
        prefill_photon_post_l2(tokens, M, /*compute_logits=*/false);
    } else {
        forward_tokens(tokens, M, /*compute_logits=*/false);
    }

    if (extract_keys) {
        const int n_blks = M / ModelConfig::QSA_IDX_COMPRESS;
        if (n_blks > 0) {
            const int vram_blocks = kv_.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
            const int n_vram = std::min(n_blks, vram_blocks);
            const int n_t2   = std::max(0, n_blks - vram_blocks);
            out_k_blks_f16.resize(static_cast<size_t>(L) * n_blks * D);
            for (int l = 0; l < L; ++l) {
                uint16_t* dst = out_k_blks_f16.data() + static_cast<size_t>(l) * n_blks * D;
                // VRAM keys: always FP16 in idx_pool.
                if (n_vram > 0) {
                    const half* src_vram = kv_.idx_pool + static_cast<size_t>(l) * vram_blocks * D;
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst, src_vram,
                                                  static_cast<size_t>(n_vram) * D * sizeof(half),
                                                  cudaMemcpyDeviceToHost, stream_compute_));
                }
                if (n_t2 > 0 && tier2_kv_.enabled) {
                    const int t2_blocks = tier2_kv_.cold_max_tokens / ModelConfig::QSA_IDX_COMPRESS;
                    // When INT8 Tier-2 indexer is active, keys live in (d_idx_i8, d_idx_sc) —
                    // dequantize with per-block scale into pre-allocated d_work_scratch_ before D2H copy.
                    if (tier2_kv_.has_vram_idx_i8 && tier2_kv_.d_idx_i8 != nullptr && tier2_kv_.d_idx_sc != nullptr) {
                        const int8_t* src_t2_i8 = tier2_kv_.d_idx_i8 + static_cast<size_t>(l) * t2_blocks * D;
                        const half*   src_t2_sc = tier2_kv_.d_idx_sc + static_cast<size_t>(l) * t2_blocks;
                        half* deq_buf = static_cast<half*>(d_work_scratch_);
                        const size_t max_buf_bytes = std::min<size_t>(work_scratch_bytes_, 32ULL << 20);
                        const int max_deq_blks = std::max(1, std::min(n_t2, static_cast<int>(max_buf_bytes / (D * sizeof(half)))));
                        for (int bo = 0; bo < n_t2; bo += max_deq_blks) {
                            const int bc = std::min(max_deq_blks, n_t2 - bo);
                            const size_t ne = static_cast<size_t>(bc) * D;
                            qsa_i8_to_f16_kernel<<<static_cast<unsigned>((ne + 255) / 256), 256, 0, stream_compute_>>>(
                                src_t2_i8 + static_cast<size_t>(bo) * D, src_t2_sc + bo, deq_buf, bc);
                            HF_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(n_vram + bo) * D, deq_buf,
                                                          ne * sizeof(half),
                                                          cudaMemcpyDeviceToHost, stream_compute_));
                            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
                        }
                    } else if (tier2_kv_.d_idx_pool != nullptr) {
                        const half* src_t2 = tier2_kv_.d_idx_pool + static_cast<size_t>(l) * t2_blocks * D;
                        HF_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(n_vram) * D, src_t2,
                                                      static_cast<size_t>(n_t2) * D * sizeof(half),
                                                      cudaMemcpyDeviceToHost, stream_compute_));
                    }
                }
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
        }
    }

    if (extract_keys && !out_k_blks_f16.empty()) {
        const int n_blks = M / ModelConfig::QSA_IDX_COMPRESS;
        unrotate_qsa_idx_pool_f16(out_k_blks_f16.data(), L, n_blks, /*start_blk_id=*/0);
    }
}

} // namespace hf
