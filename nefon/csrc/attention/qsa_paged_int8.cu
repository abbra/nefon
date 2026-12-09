#include "kernel_contract.cuh"
#include "photon_adapter.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace hf {

void QsaPagedKvCache::init_from_remaining_arena(StaticGpuArena& arena) {
    size_t rem_bytes = 0;
    void* base = arena.alloc_remaining(&rem_bytes, "qsa_paged_kv_pool", 256);

    // Per-page footprint across ALL 10 QSA layers (256 tokens/page):
    //   K_int8:   10 * 256 * 2 * 256 * 1 B = 1,310,720 B
    //   V_int8:   10 * 256 * 2 * 256 * 1 B = 1,310,720 B
    //   K_scale:  10 * 256 * 2 * 8   * 2 B =    81,920 B
    //   V_scale:  10 * 256 * 2 * 8   * 2 B =    81,920 B
    //   idx_pool: 10 *  64 * 128     * 2 B =   163,840 B (FP16 pooled block keys!)
    //   Total per page across 10 layers    = 2,949,120 B = 2.8125 MiB (11.25 KiB/token!)
    static constexpr int MAX_LAZY_BLOCKS = 655360; // covers up to 2.62M tokens across VRAM + Tier-2!
    const size_t raw_tail_bytes = align_up(10ULL * 4 * IDX_DIM * sizeof(half), 256) * 2
                                + align_up(10ULL * 8 * IDX_DIM * sizeof(half), 256);
    const size_t lazy_meta_bytes = align_up(MAX_LAZY_BLOCKS * sizeof(uint8_t), 256)
                                 + align_up(MAX_LAZY_BLOCKS * sizeof(uint32_t), 256)
                                 + 256;
    const size_t fixed_meta = raw_tail_bytes + lazy_meta_bytes + 4096;
    const size_t usable = (rem_bytes > fixed_meta) ? (rem_bytes - fixed_meta) : 0;
    const size_t bytes_per_page_10L =
        10ULL * (2ULL * PAGE_SIZE * KV_HEADS * HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_SIZE * KV_HEADS * GROUPS_HEAD * sizeof(half) +
                 1ULL * BLOCKS_PAGE * IDX_DIM * sizeof(half));

    num_pages  = static_cast<int>(usable / bytes_per_page_10L);
    max_tokens = num_pages * PAGE_SIZE;
    max_blocks = MAX_LAZY_BLOCKS;
    seq_len    = 0;

    uint8_t* p = static_cast<uint8_t*>(base);
    auto slice = [&](size_t bytes) -> void* {
        void* out = p;
        p += align_up(bytes, 256);
        return out;
    };

    const size_t kv_elem  = 10ULL * num_pages * PAGE_SIZE * KV_HEADS * HEAD_DIM;
    const size_t sc_elem  = 10ULL * num_pages * PAGE_SIZE * KV_HEADS * GROUPS_HEAD;
    const size_t idx_elem = 10ULL * num_pages * BLOCKS_PAGE * IDX_DIM;

    k_int8   = static_cast<int8_t*>(slice(kv_elem * sizeof(int8_t)));
    v_int8   = static_cast<int8_t*>(slice(kv_elem * sizeof(int8_t)));
    k_scale  = static_cast<half*>(slice(sc_elem * sizeof(half)));
    v_scale  = static_cast<half*>(slice(sc_elem * sizeof(half)));
    idx_pool       = static_cast<half*>(slice(idx_elem * sizeof(half)));
    idx_raw        = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
    idx_raw_saved  = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
    idx_raw_replay = static_cast<half*>(slice(10ULL * 8 * IDX_DIM * sizeof(half)));
    d_exact_blk_mask   = static_cast<uint8_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint8_t)));
    d_unexact_blk_hits = static_cast<uint32_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint32_t)));
    d_lazy_max_blk     = static_cast<int32_t*>(slice(sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemset(d_lazy_max_blk, 0, sizeof(int32_t)));

    std::fprintf(stderr,
                 "[QSA KV] Allocated %.2f MiB -> %d pages (%d tokens Mode-A exact, up to %dM Mode-B RecGen)\n",
                 double(rem_bytes) / (1024.0 * 1024.0), num_pages, max_tokens,
                 (max_tokens * 8) / 1000000);
}

// ============================================================================
// 1. Deinterleave Q+Gate, apply q_norm (+1.0), and partial NEOX RoPE (first 64 of 256 dims)
//    Grid: (M, 16 Q-heads), 256 threads/CTA
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_q_norm_rope_kernel(
    const float* __restrict__ qg_in,    // [M, 16, 512] FP32 (interleaved [Q(256) | Gate(256)])
    const float* __restrict__ q_norm_p1,// [256] FP32
    float* __restrict__ q_out,          // [M, 16, 256] FP32
    half* __restrict__ gate_out,        // [M, 16, 256] FP16
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M,
    float pos_scale = 1.0f, float pos_bias = 0.0f,
    const int32_t* __restrict__ d_span_starts = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    constexpr int D = ModelConfig::QSA_HEAD_DIM;  // 256
    constexpr int R = ModelConfig::QSA_ROPE_DIM;  // 64
    constexpr int HALF_R = R / 2;                 // 32

    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    if (m >= M) return;
    const int d = threadIdx.x; // 0..255

    const float* src = qg_in + (static_cast<size_t>(m) * 16 + h) * (2 * D);
    const float qv = src[d];
    const float gv = src[D + d];
    gate_out[(static_cast<size_t>(m) * 16 + h) * D + d] = __float2half(gv);

    float sq = qv * qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_q[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float qn = qv * s_red[0] * q_norm_p1[d];
    if (d < R) s_q[d] = qn;
    __syncthreads();

    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float pos = d_span_starts
            ? float(d_span_starts[m >> 6] + (m & 63))
            : (float(past_len) + pos_scale * float(m) + pos_bias);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        const float ang = pos * inv_freq;
        float cs, sn;
        sincosf(ang, &sn, &cs);
        if (d < HALF_R) {
            qn = s_q[pair] * cs - s_q[pair + HALF_R] * sn;
        } else {
            qn = s_q[pair + HALF_R] * cs + s_q[pair] * sn;
        }
    }
    q_out[(static_cast<size_t>(m) * 16 + h) * D + d] = qn;
}

// ============================================================================
// 2. Apply k_norm (+1.0) + partial NEOX RoPE + Per-32-Group Symmetric INT8 Quantize K & V into Paged Arena
//    Grid: (M, 2 KV-heads), 256 threads/CTA (8 warps = 8 quant groups of 32!)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_kv_norm_rope_quant_store_kernel(
    const float* __restrict__ k_in,      // [M, 2, 256]
    const float* __restrict__ v_in,      // [M, 2, 256]
    const float* __restrict__ k_norm_p1, // [256]
    int8_t* __restrict__ k_cache,        // [vram_cap, 2, 256] for this layer
    int8_t* __restrict__ v_cache,        // [vram_cap, 2, 256]
    half* __restrict__ k_scales,         // [vram_cap, 2, 8]
    half* __restrict__ v_scales,         // [vram_cap, 2, 8]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M,
    int vram_cap,
    int8_t* __restrict__ t2_k,
    int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks,
    half* __restrict__ t2_vs,
    const int32_t* __restrict__ d_span_starts = nullptr,
    int span_halo_tokens = 0,
    uint32_t span_reset_mask = 0xFFFFFFFFu
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    constexpr int D = ModelConfig::QSA_HEAD_DIM;  // 256
    constexpr int R = ModelConfig::QSA_ROPE_DIM;  // 64
    constexpr int HALF_R = R / 2;                 // 32

    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..1
    if (m >= M) return;
    // Causal Halo Warm-up: skip writing KV ONLY on the leading halo of island-start chunks (bit == 1)!
    if (d_span_starts != nullptr && ((span_reset_mask >> (m >> 6)) & 1u) != 0u && (m & 63) < span_halo_tokens) return;
    const int d = threadIdx.x; // 0..255
    const int grp = d >> 5;    // 0..7 (each warp = 1 group of 32!)
    const int lane = d & 31;

    const size_t in_off = (static_cast<size_t>(m) * 2 + h) * D + d;
    const float kv = k_in[in_off];
    const float vv = v_in[in_off];

    // RMSNorm K
    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();

    const int pos_tok = d_span_starts ? (d_span_starts[m >> 6] + (m & 63)) : (past_len + m);
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float pos = float(pos_tok);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(pos * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    // Per-32-group symmetric INT8 quantize (warp max-abs reduction!)
    float k_amax = fabsf(kn);
    float v_amax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
    }
    const float ks = fmaxf(k_amax / 127.0f, 1e-8f);
    const float vs = fmaxf(v_amax / 127.0f, 1e-8f);

    const int8_t kq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
    const int8_t vq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));
    if (pos_tok < vram_cap) {
        const size_t dst_off = (static_cast<size_t>(pos_tok) * 2 + h) * D + d;
        k_cache[dst_off] = kq;
        v_cache[dst_off] = vq;
        if (lane == 0) {
            const size_t sc_off = (static_cast<size_t>(pos_tok) * 2 + h) * 8 + grp;
            k_scales[sc_off] = __float2half(ks);
            v_scales[sc_off] = __float2half(vs);
        }
    } else if (t2_k != nullptr) {
        const int cpos = pos_tok - vram_cap;
        const size_t dst_off = (static_cast<size_t>(cpos) * 2 + h) * D + d;
        t2_k[dst_off] = kq;
        t2_v[dst_off] = vq;
        if (lane == 0) {
            const size_t sc_off = (static_cast<size_t>(cpos) * 2 + h) * 8 + grp;
            t2_ks[sc_off] = __float2half(ks);
            t2_vs[sc_off] = __float2half(vs);
        }
    }
}

// ============================================================================
// 3. QSA Indexer: q_layernorm + RoPE (4 heads x 128), pool complete 4-token raw K blocks
//    -> k_layernorm + RoPE at block START position -> store FP16 pooled key!
// ============================================================================
__global__ __launch_bounds__(128)
void qsa_indexer_q_norm_rope_kernel(
    const float* __restrict__ qk_in,     // [M, 640] (4*128 Q | 128 raw_K)
    const float* __restrict__ q_norm_p1, // [128]
    float* __restrict__ idx_q_out,       // [M, 4, 128]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M,
    float pos_scale = 1.0f, float pos_bias = 0.0f,
    const int32_t* __restrict__ d_span_starts = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr int R = ModelConfig::QSA_ROPE_DIM;     // 64
    constexpr int HALF_R = R / 2;                    // 32

    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..3
    if (m >= M) return;
    const int d = threadIdx.x; // 0..127

    const float v = qk_in[static_cast<size_t>(m) * ModelConfig::QSA_IDX_OUT_DIM + h * D + d];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_q[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float qn = v * s_red[0] * q_norm_p1[d];
    if (d < R) s_q[d] = qn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float pos = d_span_starts
            ? float(d_span_starts[m >> 6] + (m & 63))
            : (float(past_len) + pos_scale * float(m) + pos_bias);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(pos * inv_freq, &sn, &cs);
        qn = (d < HALF_R) ? (s_q[pair] * cs - s_q[pair + HALF_R] * sn)
                          : (s_q[pair + HALF_R] * cs + s_q[pair] * sn);
    }
    idx_q_out[(static_cast<size_t>(m) * 4 + h) * D + d] = qn;
}

// Update incomplete 4-token raw key buffer and emit every newly completed pooled block key!
__global__ __launch_bounds__(128)
void qsa_indexer_update_pool_kernel(
    const float* __restrict__ qk_in,     // [M, 640] (raw K starts at col 512)
    const float* __restrict__ k_norm_p1, // [128]
    half* __restrict__ idx_raw_tail,     // [4, 128]
    half* __restrict__ idx_pool,         // [vram_blocks, 128]
    half* __restrict__ idx_raw_saved,    // [4, 128] or nullptr (backup before verify)
    half* __restrict__ idx_raw_replay,   // [8, 128] or nullptr (raw keys for rollback)
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M,
    int vram_blocks,
    half* __restrict__ t2_idx_pool
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr int R = ModelConfig::QSA_ROPE_DIM;     // 64
    constexpr int HALF_R = R / 2;                    // 32

    const int d = threadIdx.x; // 0..127
    __shared__ float s_red[4];
    __shared__ float s_k[R];

    if (idx_raw_saved != nullptr) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) idx_raw_saved[s * D + d] = idx_raw_tail[s * D + d];
    }

    for (int m = 0; m < M; ++m) {
        const int pos = past_len + m;
        const int slot = pos & 3;
        const half rkh = __float2half(qk_in[static_cast<size_t>(m) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]);
        if (idx_raw_replay != nullptr && m < 8) {
            idx_raw_replay[m * D + d] = rkh;
        }
        idx_raw_tail[slot * D + d] = rkh;
        __syncthreads();

        if (slot == 3) {
            // Complete 4-token block at block_id = pos >> 2 (start position = pos - 3)
            float avg = 0.25f * (__half2float(idx_raw_tail[0 * D + d])
                               + __half2float(idx_raw_tail[1 * D + d])
                               + __half2float(idx_raw_tail[2 * D + d])
                               + __half2float(idx_raw_tail[3 * D + d]));
            float sq = avg * avg;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) {
                s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
            }
            __syncthreads();

            float kn = avg * s_red[0] * k_norm_p1[d];
            if (d < R) s_k[d] = kn;
            __syncthreads();
            if (d < R) {
                const int pair = (d < HALF_R) ? d : (d - HALF_R);
                const float start_pos = float(pos - 3);
                const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
                float cs, sn;
                sincosf(start_pos * inv_freq, &sn, &cs);
                kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                                  : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
            }
            const int blk_id = pos >> 2;
            if (blk_id < vram_blocks) {
                idx_pool[static_cast<size_t>(blk_id) * D + d] = __float2half(kn);
            } else if (t2_idx_pool != nullptr) {
                t2_idx_pool[static_cast<size_t>(blk_id - vram_blocks) * D + d] = __float2half(kn);
            }
            __syncthreads();
        }
    }
}

// Parallel 4-token block pooling for Prefill (M >= 16, d_past_len == nullptr -> 69x faster than 1-CTA loop!)
__global__ __launch_bounds__(128)
void qsa_indexer_update_pool_parallel_f32_kernel(
    const float* __restrict__ qk_in,
    const float* __restrict__ k_norm_p1,
    const half* __restrict__ idx_raw_tail,
    half* __restrict__ idx_pool,
    int past_len, int first_blk,
    int vram_blocks,
    half* __restrict__ t2_idx_pool,
    const int32_t* __restrict__ d_span_starts = nullptr,
    int span_halo_blocks = 0,
    uint32_t span_reset_mask = 0xFFFFFFFFu
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM;
    constexpr int R = ModelConfig::QSA_ROPE_DIM;
    constexpr int HALF_R = R / 2;

    if (d_span_starts != nullptr && ((span_reset_mask >> (blockIdx.x >> 4)) & 1u) != 0u &&
        static_cast<int>(blockIdx.x & 15) < span_halo_blocks) return;
    const int blk_id = d_span_starts
        ? ((d_span_starts[blockIdx.x >> 4] >> 2) + (blockIdx.x & 15))
        : (first_blk + blockIdx.x);
    const int d = threadIdx.x;
    const int base_pos = blk_id * 4;

    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        half rkh;
        if (d_span_starts) {
            const int m_idx = blockIdx.x * 4 + j;
            rkh = __float2half(qk_in[static_cast<size_t>(m_idx) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]);
        } else {
            const int pos = base_pos + j;
            rkh = (pos < past_len)
                ? idx_raw_tail[j * D + d]
                : __float2half(qk_in[static_cast<size_t>(pos - past_len) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]);
        }
        sum += __half2float(rkh);
    }
    const float avg = 0.25f * sum;

    float sq = avg * avg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_k[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = avg * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(base_pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }
    if (blk_id < vram_blocks) {
        idx_pool[static_cast<size_t>(blk_id) * D + d] = __float2half(kn);
    } else if (t2_idx_pool != nullptr) {
        t2_idx_pool[static_cast<size_t>(blk_id - vram_blocks) * D + d] = __float2half(kn);
    }
}

__global__ __launch_bounds__(128)
void qsa_indexer_update_tail_only_kernel(
    const float* __restrict__ qk_in,
    half* __restrict__ idx_raw_tail,
    int past_len, int M
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM;
    const int d = threadIdx.x;
    const int total = past_len + M;
    const int tail_start = total & ~3;
    const int rem = total & 3;
    for (int j = 0; j < rem; ++j) {
        const int pos = tail_start + j;
        if (pos >= past_len) {
            idx_raw_tail[j * D + d] = __float2half(
                qk_in[static_cast<size_t>(pos - past_len) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]);
        }
    }
}

// ============================================================================
// 3b. Fused M=1 QSA Prep Kernel: Q norm+RoPE (CTAs 0..15) + KV norm+RoPE+INT8 (CTAs 16..17)
//     + Indexer Pool Update (CTA 18) in ONE single 19-CTA launch (replaces 3 launches!)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_fused_qkv_idx_prep_m1_kernel(
    const float* __restrict__ qg_in,       // [16, 512]
    const float* __restrict__ k_in,        // [2, 256]
    const float* __restrict__ v_in,        // [2, 256]
    const float* __restrict__ idx_qk_in,   // [640]
    const float* __restrict__ q_norm_p1,   // [256]
    const float* __restrict__ k_norm_p1,   // [256]
    const float* __restrict__ idx_k_norm,  // [128]
    float* __restrict__ q_out,             // [16, 256]
    half* __restrict__ gate_out,           // [16, 256]
    int8_t* __restrict__ k_cache,          // [max_tok, 2, 256]
    int8_t* __restrict__ v_cache,          // [max_tok, 2, 256]
    half* __restrict__ k_scales,           // [max_tok, 2, 8]
    half* __restrict__ v_scales,           // [max_tok, 2, 8]
    half* __restrict__ idx_raw_tail,       // [4, 128]
    half* __restrict__ idx_pool,           // [vram_blocks, 128]
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int vram_cap, int vram_blocks,
    int8_t* __restrict__ t2_k, int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks, half* __restrict__ t2_vs,
    half* __restrict__ t2_idx_pool
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM;     // 256
    constexpr int R = ModelConfig::QSA_ROPE_DIM;     // 64
    constexpr int HALF_R = R / 2;                    // 32
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bid = blockIdx.x; // 0..15 = Q, 16..17 = KV, 18 = Indexer pool
    const int d = threadIdx.x;  // 0..255

    __shared__ float s_red[8];
    __shared__ float s_buf[R];

    if (bid < 16) {
        const int h = bid;
        const float* src = qg_in + static_cast<size_t>(h) * (2 * D);
        const float qv = src[d];
        const float gv = src[D + d];
        gate_out[static_cast<size_t>(h) * D + d] = __float2half(gv);

        float sq = qv * qv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                      + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
        }
        __syncthreads();

        float qn = qv * s_red[0] * q_norm_p1[d];
        if (d < R) s_buf[d] = qn;
        __syncthreads();
        if (d < R) {
            const int pair = (d < HALF_R) ? d : (d - HALF_R);
            const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
            float cs, sn;
            sincosf(float(past_len) * inv_freq, &sn, &cs);
            qn = (d < HALF_R) ? (s_buf[pair] * cs - s_buf[pair + HALF_R] * sn)
                              : (s_buf[pair + HALF_R] * cs + s_buf[pair] * sn);
        }
        q_out[static_cast<size_t>(h) * D + d] = qn;
        return;
    }

    if (bid < 18) {
        const int h = bid - 16;
        const int grp = d >> 5;
        const int lane = d & 31;
        const size_t in_off = static_cast<size_t>(h) * D + d;
        const float kv = k_in[in_off];
        const float vv = v_in[in_off];

        float sq = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_red[grp] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                      + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
        }
        __syncthreads();

        float kn = kv * s_red[0] * k_norm_p1[d];
        if (d < R) s_buf[d] = kn;
        __syncthreads();
        if (d < R) {
            const int pair = (d < HALF_R) ? d : (d - HALF_R);
            const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
            float cs, sn;
            sincosf(float(past_len) * inv_freq, &sn, &cs);
            kn = (d < HALF_R) ? (s_buf[pair] * cs - s_buf[pair + HALF_R] * sn)
                              : (s_buf[pair + HALF_R] * cs + s_buf[pair] * sn);
        }

        float k_amax = fabsf(kn);
        float v_amax = fabsf(vv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
        }
        const float ks = fmaxf(k_amax / 127.0f, 1e-8f);
        const float vs = fmaxf(v_amax / 127.0f, 1e-8f);

        const int8_t kq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
        const int8_t vq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));
        if (past_len < vram_cap) {
            const size_t dst_off = (static_cast<size_t>(past_len) * 2 + h) * D + d;
            k_cache[dst_off] = kq;
            v_cache[dst_off] = vq;
            if (lane == 0) {
                const size_t sc_off = (static_cast<size_t>(past_len) * 2 + h) * 8 + grp;
                k_scales[sc_off] = __float2half(ks);
                v_scales[sc_off] = __float2half(vs);
            }
        } else if (t2_k != nullptr) {
            const int cpos = past_len - vram_cap;
            const size_t dst_off = (static_cast<size_t>(cpos) * 2 + h) * D + d;
            t2_k[dst_off] = kq;
            t2_v[dst_off] = vq;
            if (lane == 0) {
                const size_t sc_off = (static_cast<size_t>(cpos) * 2 + h) * 8 + grp;
                t2_ks[sc_off] = __float2half(ks);
                t2_vs[sc_off] = __float2half(vs);
            }
        }
        return;
    }

    // bid == 18: Indexer 4-token pool update (all 256 threads reach __syncthreads safely!)
    constexpr int ID = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    const int slot = past_len & 3;
    if (d < ID) {
        idx_raw_tail[slot * ID + d] = __float2half(idx_qk_in[512 + d]);
    }
    __syncthreads();
    if (slot == 3) {
        float avg = 0.0f;
        if (d < ID) {
            avg = 0.25f * (__half2float(idx_raw_tail[0 * ID + d])
                         + __half2float(idx_raw_tail[1 * ID + d])
                         + __half2float(idx_raw_tail[2 * ID + d])
                         + __half2float(idx_raw_tail[3 * ID + d]));
            float sq = avg * avg;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
        }
        __syncthreads();
        if (d == 0) {
            s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(ID) + ModelConfig::RMS_NORM_EPS);
        }
        __syncthreads();

        float kn = 0.0f;
        if (d < ID) {
            kn = avg * s_red[0] * idx_k_norm[d];
            if (d < R) s_buf[d] = kn;
        }
        __syncthreads();
        if (d < R) {
            const int pair = (d < HALF_R) ? d : (d - HALF_R);
            const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
            float cs, sn;
            sincosf(float(past_len - 3) * inv_freq, &sn, &cs);
            kn = (d < HALF_R) ? (s_buf[pair] * cs - s_buf[pair + HALF_R] * sn)
                              : (s_buf[pair + HALF_R] * cs + s_buf[pair] * sn);
        }
        if (d < ID) {
            const int blk_id = past_len >> 2;
            if (blk_id < vram_blocks) {
                idx_pool[static_cast<size_t>(blk_id) * ID + d] = __float2half(kn);
            } else if (t2_idx_pool != nullptr) {
                t2_idx_pool[static_cast<size_t>(blk_id - vram_blocks) * ID + d] = __float2half(kn);
            }
        }
    }
}

// ============================================================================
// 4. Exact FP32 QSA Indexer Scoring & Top-512 Block Selection (used when total_len > 2051)
//    Score(m, blk) = sum_{h=0..3} relu(dot(idx_q[m, h], idx_pool[blk])) / sqrt(128)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_kernel(
    const float* __restrict__ idx_q,    // [M, 4, 128]
    const half* __restrict__ idx_pool,  // [vram_blocks, 128]
    float* __restrict__ scores,         // [M, score_stride]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M, int score_stride,
    int vram_blocks, const half* __restrict__ t2_idx_pool
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int m = blockIdx.y;
    if (m >= M) return;

    const int abs_pos = past_len + m;
    const int nb_q = (abs_pos + 1) >> 2;
    const int total_blks = (past_len + M) >> 2;
    const int step = gridDim.x * blockDim.x;

    const float* q0 = idx_q + (static_cast<size_t>(m) * 4 + 0) * 128;
    const float* q1 = idx_q + (static_cast<size_t>(m) * 4 + 1) * 128;
    const float* q2 = idx_q + (static_cast<size_t>(m) * 4 + 2) * 128;
    const float* q3 = idx_q + (static_cast<size_t>(m) * 4 + 3) * 128;

    for (int blk = blockIdx.x * blockDim.x + threadIdx.x; blk < total_blks; blk += step) {
        if (blk >= nb_q) {
            scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
            continue;
        }
        const half* pk = (blk < vram_blocks || t2_idx_pool == nullptr)
            ? (idx_pool + static_cast<size_t>(blk) * 128)
            : (t2_idx_pool + static_cast<size_t>(blk - vram_blocks) * 128);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            float kv = __half2float(pk[d]);
            s0 += q0[d] * kv;
            s1 += q1[d] * kv;
            s2 += q2[d] * kv;
            s3 += q3[d] * kv;
        }
        float total = (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * (1.0f / sqrtf(128.0f));
        scores[static_cast<size_t>(m) * score_stride + blk] = total;
    }
}

// Ultra-fast 100%-coalesced 1-Warp-Per-Block Indexer Scorer (MF = 1..8 queries share ONE idx_pool read!)
// Eliminates 32x uncoalesced 2-byte scalar traffic -> ~30-40x faster at seq_len >= 2048!
template <int MF>
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_warp_kernel(
    const float* __restrict__ idx_q,    // [MF, 4, 128]
    const half* __restrict__ idx_pool,  // [vram_blocks, 128]
    float* __restrict__ scores,         // [MF, score_stride]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int score_stride,
    int vram_blocks, const half* __restrict__ t2_idx_pool
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int total_blks = (past_len + MF) >> 2;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    __shared__ float s_q[MF][4][128];
    constexpr int TOT_Q = MF * 4 * 128;
    float* sq_flat = &s_q[0][0][0];
    for (int i = tid; i < TOT_Q; i += 256) {
        sq_flat[i] = __ldg(idx_q + i);
    }
    __syncthreads();

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int step = gridDim.x * 8;
    for (int blk = blockIdx.x * 8 + warp; blk < total_blks; blk += step) {
        const half* pk = (blk < vram_blocks || t2_idx_pool == nullptr)
            ? (idx_pool + static_cast<size_t>(blk) * 128)
            : (t2_idx_pool + static_cast<size_t>(blk - vram_blocks) * 128);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pk + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));

        #pragma unroll
        for (int m = 0; m < MF; ++m) {
            const int nb_q = (past_len + m + 1) >> 2;
            if (blk >= nb_q) {
                if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
                continue;
            }
            const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
            const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
            const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
            const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
            float s0 = q0.x * f0.x + q0.y * f0.y + q0.z * f1.x + q0.w * f1.y;
            float s1 = q1.x * f0.x + q1.y * f0.y + q1.z * f1.x + q1.w * f1.y;
            float s2 = q2.x * f0.x + q2.y * f0.y + q2.z * f1.x + q2.w * f1.y;
            float s3 = q3.x * f0.x + q3.y * f0.y + q3.z * f1.x + q3.w * f1.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_down_sync(0xFFFFFFFFu, s0, off);
                s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
                s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
                s3 += __shfl_down_sync(0xFFFFFFFFu, s3, off);
            }
            if (lane == 0) {
                scores[static_cast<size_t>(m) * score_stride + blk] =
                    (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * INV_SQRT128;
            }
        }
    }
}

// Dedicated Compressed-Subspace Stage 3a Prober: evaluates Top-64 excess STRICTLY inside
// [probe_blk_start .. probe_blk_end), immune to crowding-out by Exact Sink or Exact Tail blocks!
__global__ __launch_bounds__(256)
void qsa_probe_compressed_subspace_kernel(
    const float* __restrict__ scores, // [m_cnt, score_stride]
    float* __restrict__ probe_excess, // [probe_blk_end]
    int score_stride,
    int m_start,
    int m_cnt,
    int blk_start,
    int blk_end
) {
    const int m = m_start + blockIdx.x;
    if (m >= m_cnt) return;
    const int n_comp = blk_end - blk_start;
    if (n_comp <= 0) return;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<size_t>(m) * score_stride;

    float lmin = 1e30f, lmax = -1e30f;
    for (int b = blk_start + tid; b < blk_end; b += 256) {
        float v = __ldg(row + b);
        if (v > -1e20f) {
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    __shared__ float s_min[8], s_max[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    }
    if ((tid & 31) == 0) { s_min[tid >> 5] = lmin; s_max[tid >> 5] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = s_min[0], mx = s_max[0];
        for (int i = 1; i < 8; ++i) { mn = fminf(mn, s_min[i]); mx = fmaxf(mx, s_max[i]); }
        s_min[0] = mn; s_max[0] = mx;
    }
    __syncthreads();
    if (s_max[0] <= -1e20f) return;

    const int K_PROBE = min(64, n_comp);
    __shared__ uint32_t s_cnt;
    float lo = s_min[0], hi = s_max[0];
    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (lo + hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        uint32_t c = 0;
        for (int b = blk_start + tid; b < blk_end; b += 256) {
            if (__ldg(row + b) > mid) ++c;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
        if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (static_cast<int>(s_cnt) > K_PROBE) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float thresh = hi;
    const float inv_sp = 1.0f / fmaxf(s_max[0] - thresh, 1e-4f);
    for (int b = blk_start + tid; b < blk_end; b += 256) {
        const float v = __ldg(row + b);
        if (v > thresh) {
            atomicAdd(&probe_excess[b], (v - thresh) * inv_sp);
        }
    }
}

// Parallel top-512 block selection per query m (Smem-cached for nb_q <= 8192 = <= 32K ctx!)
__global__ __launch_bounds__(256)
void qsa_select_top512_blocks_kernel(
    const float* __restrict__ scores,   // [M, score_stride]
    int32_t* __restrict__ sel_blocks,   // [M, 512]
    int32_t* __restrict__ sel_counts,   // [M]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M, int score_stride,
    int query_stride = 1,
    float* __restrict__ probe_blk_excess = nullptr,
    int probe_prefix_blocks = 0,
    int probe_m_start = 0,
    const int32_t* __restrict__ d_span_starts = nullptr,
    int m_global_off = 0,
    const uint8_t* __restrict__ d_exact_blk_mask = nullptr,
    uint32_t* __restrict__ d_unexact_blk_hits = nullptr,
    const int32_t* __restrict__ d_lazy_max_blk = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int abs_pos = d_span_starts
        ? (d_span_starts[(m_global_off + m) >> 6] + ((m_global_off + m) & 63))
        : (past_len + (m + 1) * query_stride - 1);
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    const int KSEL = min(ModelConfig::QSA_IDX_TOPK_BLOCKS, nb_q);
    if (tid == 0) sel_counts[m] = KSEL;

    if (nb_q <= ModelConfig::QSA_IDX_TOPK_BLOCKS) {
        for (int b = tid; b < nb_q; b += 256) sel_blocks[static_cast<size_t>(m) * 512 + b] = b;
        return;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Order-preserving IEEE-754 float -> uint32 radix key (valid for all finite +/- floats).
    auto f32_to_ord = [](float f) -> uint32_t {
        uint32_t u = __float_as_uint(f);
        uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return u ^ mask;
    };
    auto ord_to_f32 = [](uint32_t k) -> float {
        uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
        return __uint_as_float(k ^ mask);
    };

    const float* g_row = scores + static_cast<size_t>(m) * score_stride;

    // 3-pass 11+11+10-bit radix Top-512 in 8 KiB LDS (works at ANY context length 2k..512k
    // with 4 global reads instead of 30 DRAM passes when nb_q > 8192, and 4x CTA occupancy!).
    __shared__ uint32_t s_hist[2048];
    __shared__ float    s_max_red[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_done;

    // Pass 1: top 11 bits [31:21] (2048 bins) + max score
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    float lmax = -1e30f;
    for (int b = tid; b < nb_q; b += 256) {
        const float v = __ldg(g_row + b);
        if (v > lmax) lmax = v;
        const uint32_t key = f32_to_ord(v);
        atomicAdd(&s_hist[key >> 21], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    if ((tid & 31) == 0) s_max_red[tid >> 5] = lmax;
    __syncthreads();

    if (tid == 0) {
        float mx = s_max_red[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_max_red[i]);
        s_max_red[0] = mx;

        uint32_t acc = 0u;
        uint32_t bkt = 0u;
        for (int i = 2047; i >= 0; --i) {
            const uint32_t c = s_hist[i];
            if (acc + c >= static_cast<uint32_t>(KSEL)) {
                bkt = static_cast<uint32_t>(i);
                break;
            }
            acc += c;
        }
        s_prefix = bkt << 21;
        s_rem    = static_cast<uint32_t>(KSEL) - acc;
        s_done   = (s_hist[bkt] == s_rem && acc + s_hist[bkt] == static_cast<uint32_t>(KSEL)) ? 1u : 0u;
    }
    __syncthreads();

    // Pass 2: middle 11 bits [20:10] (2048 bins)
    if (s_done == 0u) {
        const uint32_t p1 = s_prefix;
        #pragma unroll
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();

        for (int b = tid; b < nb_q; b += 256) {
            const uint32_t key = f32_to_ord(__ldg(g_row + b));
            if ((key & 0xFFE00000u) == p1) {
                atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t bkt = 0u;
            const uint32_t rem = s_rem;
            for (int i = 2047; i >= 0; --i) {
                const uint32_t c = s_hist[i];
                if (acc + c >= rem) {
                    bkt = static_cast<uint32_t>(i);
                    break;
                }
                acc += c;
            }
            s_prefix = p1 | (bkt << 10);
            s_rem    = rem - acc;
            s_done   = (s_hist[bkt] == s_rem) ? 1u : 0u;
        }
        __syncthreads();
    }

    // Pass 3: bottom 10 bits [9:0] (1024 bins) -> 100% bit-exact 32-bit float threshold!
    if (s_done == 0u) {
        const uint32_t p2 = s_prefix;
        #pragma unroll
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();

        for (int b = tid; b < nb_q; b += 256) {
            const uint32_t key = f32_to_ord(__ldg(g_row + b));
            if ((key & 0xFFFFFC00u) == p2) {
                atomicAdd(&s_hist[key & 1023u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t bkt = 0u;
            const uint32_t rem = s_rem;
            for (int i = 1023; i >= 0; --i) {
                const uint32_t c = s_hist[i];
                if (acc + c >= rem) {
                    bkt = static_cast<uint32_t>(i);
                    break;
                }
                acc += c;
            }
            s_prefix = p2 | bkt;
            s_done   = (s_hist[bkt] == (rem - acc)) ? 1u : 0u;
        }
        __syncthreads();
    }

    const uint32_t thresh_key = s_prefix;
    const bool exact_ge = (s_done != 0u);
    const float thresh = ord_to_f32(thresh_key);
    const float max_val = s_max_red[0];
    const float* row = g_row;
#else
    const float* g_row = scores + static_cast<size_t>(m) * score_stride;
    // Cache scores in Smem when nb_q <= 8192 (<= 32K ctx) so all binary-search + compaction passes hit Smem!
    __shared__ float s_sc[8192];
    const bool use_smem = (nb_q <= 8192);
    float lmin = 1e30f, lmax = -1e30f;
    if (use_smem) {
        for (int b = tid; b < nb_q; b += 256) {
            float v = __ldg(g_row + b);
            s_sc[b] = v;
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    } else {
        for (int b = tid; b < nb_q; b += 256) {
            float v = __ldg(g_row + b);
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    const float* row = use_smem ? s_sc : g_row;

    __shared__ float s_min[8], s_max[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    }
    if ((tid & 31) == 0) { s_min[tid >> 5] = lmin; s_max[tid >> 5] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = s_min[0], mx = s_max[0];
        for (int i = 1; i < 8; ++i) { mn = fminf(mn, s_min[i]); mx = fmaxf(mx, s_max[i]); }
        s_min[0] = mn; s_max[0] = mx;
    }
    __syncthreads();

    __shared__ uint32_t s_cnt;
    float lo = s_min[0], hi = s_max[0];
    for (int iter = 0; iter < 28; ++iter) {
        float mid = 0.5f * (lo + hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        uint32_t c = 0;
        for (int b = tid; b < nb_q; b += 256) {
            if (row[b] > mid) ++c;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
        if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        const int cnt = static_cast<int>(s_cnt);
        __syncthreads();
        if (cnt == KSEL) { hi = mid; break; }
        if (cnt > KSEL) lo = mid;
        else hi = mid;
    }
    const float thresh = hi;
    const float max_val = s_max[0];
#endif

    // Deterministic ascending-order compaction (ZERO atomicAdd reordering -> 100% deterministic + monotonic KV reads!)
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_base;
    if (tid == 0) s_base = 0;
    __syncthreads();

    int32_t* dst = sel_blocks + static_cast<size_t>(m) * 512;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // Pass 1: strictly > thresh (or >= thresh_key when exact_ge on HIP) in ascending block order
    const bool do_probe = (probe_blk_excess != nullptr && m >= probe_m_start);
    const int lazy_max_b = (d_lazy_max_blk != nullptr) ? *d_lazy_max_blk : 0;
    const float inv_span = 1.0f / fmaxf(max_val - thresh, 1e-4f);
    for (int blk_base = 0; blk_base < nb_q; blk_base += 256) {
        const int b = blk_base + tid;
#if defined(__HIP_PLATFORM_AMD__)
        const bool keep = (b < nb_q) && (exact_ge
            ? (f32_to_ord(__ldg(row + b)) >= thresh_key)
            : (f32_to_ord(__ldg(row + b)) > thresh_key));
#else
        const bool keep = (b < nb_q) && (row[b] > thresh);
#endif
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        const uint32_t w_off = __popc(mask & lane_mask);
        if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();
        uint32_t cta_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) cta_off += s_warp_cnt[w];
        }
        const uint32_t pos = s_base + cta_off + w_off;
        if (keep && pos < static_cast<uint32_t>(KSEL)) {
            dst[pos] = b;
            if (do_probe && b < probe_prefix_blocks) {
                atomicAdd(&probe_blk_excess[b], (row[b] - thresh) * inv_span);
            }
            if (b < lazy_max_b && d_exact_blk_mask[b] == 0) {
                atomicAdd(&d_unexact_blk_hits[b], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_base += s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3]
                    + s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7];
        }
        __syncthreads();
        if (s_base >= static_cast<uint32_t>(KSEL)) break;
    }

    // Pass 2: fill ties == thresh up to KSEL in ascending order
    if (s_base < static_cast<uint32_t>(KSEL)) {
        for (int blk_base = 0; blk_base < nb_q; blk_base += 256) {
            const int b = blk_base + tid;
#if defined(__HIP_PLATFORM_AMD__)
            const bool keep = (b < nb_q) && (f32_to_ord(__ldg(row + b)) == thresh_key);
#else
            const bool keep = (b < nb_q) && (row[b] <= thresh && row[b] >= lo - 1e-6f);
#endif
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            const uint32_t w_off = __popc(mask & lane_mask);
            if (lane == 0) s_warp_cnt[warp] = __popc(mask);
            __syncthreads();
            uint32_t cta_off = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) cta_off += s_warp_cnt[w];
            }
            const uint32_t pos = s_base + cta_off + w_off;
            if (keep && pos < static_cast<uint32_t>(KSEL)) dst[pos] = b;
            __syncthreads();
            if (tid == 0) {
                s_base += s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3]
                        + s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7];
            }
            __syncthreads();
            if (s_base >= static_cast<uint32_t>(KSEL)) break;
        }
    }
}

// ============================================================================
// 5. Ultra-Fast 8-Warp Parallel Warp-Shuffled `uint2` INT8 GQA FlashDecoding + Fused WHT128(o_suh)!
//    - 256 threads/CTA = 8 warps processing 8 tokens in parallel with ZERO __syncthreads() in token loop!
//    - Each lane owns 8 contiguous head dims (uint2 = 8 int8s in ONE 64-bit load, 1 scale/lane!).
//    - Single warp-merge at the end + sigmoid(gate) + fused WHT128(o_proj.suh) (eliminates 10 launches!)
//    - 14x faster than previous 2-barrier/token kernel (49 us -> ~3.5 us at ctx=64, ~18 us at ctx=2048!)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_gqa_int8_attend_gate_kernel(
    const float* __restrict__ q_buf,     // [M, 16, 256]
    const half* __restrict__ gate_buf,   // [M, 16, 256]
    const int8_t* __restrict__ k_cache,  // [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,  // [max_tok, 2, 256]
    const half* __restrict__ k_scales,   // [max_tok, 2, 8]
    const half* __restrict__ v_scales,   // [max_tok, 2, 8]
    const int32_t* __restrict__ sel_blks,// [M, 512] or nullptr (dense mode)
    const int32_t* __restrict__ sel_cnts,// [M] or nullptr
    const half* __restrict__ o_suh,      // [4096] FP16 (if non-null, fuse WHT128(o_suh) into output!)
    half* __restrict__ attn_out_f16,     // [M, 4096] FP16
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M, bool sparse,
    int vram_cap,
    const int8_t* __restrict__ t2_k, const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int m = blockIdx.x;
    const int qh = blockIdx.y; // 0..15
    if (m >= M) return;
    const int kvh = qh >> 3;   // 16 Q heads / 2 KV heads -> 8 Q heads per KV head!

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7 (8 parallel warps split KV sequence!)
    const int lane = tid & 31;   // 0..31 (each lane owns 8 dims: d0 = lane*8 .. lane*8+7)
    const int d0 = lane * 8;
    const int grp = lane >> 2;   // 4 lanes x 8 = 32 = 1 exact INT8 quant group!

    // Load 8 query elements into registers once (pre-scaled by 1/sqrt(256) = 0.0625f)
    const float sm_scale = 0.0625f;
    const float* q_ptr = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const float4 qa = *reinterpret_cast<const float4*>(q_ptr);
    const float4 qb = *reinterpret_cast<const float4*>(q_ptr + 4);
    const float q0 = qa.x * sm_scale, q1 = qa.y * sm_scale, q2 = qa.z * sm_scale, q3 = qa.w * sm_scale;
    const float q4 = qb.x * sm_scale, q5 = qb.y * sm_scale, q6 = qb.z * sm_scale, q7 = qb.w * sm_scale;

    float max_l = -1e30f;
    float sum_e = 0.0f;
    float av0 = 0.0f, av1 = 0.0f, av2 = 0.0f, av3 = 0.0f;
    float av4 = 0.0f, av5 = 0.0f, av6 = 0.0f, av7 = 0.0f;

    auto attend_token_warp = [&](int tok) {
        const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
        const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
        const size_t kv_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0;
        const size_t sc_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp;

        const uint2 kw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
        const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + kv_off));
        const float ks = __half2float(__ldg((in_t2 ? t2_ks : k_scales) + sc_off));
        const float vs = __half2float(__ldg((in_t2 ? t2_vs : v_scales) + sc_off));

        const char4 k0 = *reinterpret_cast<const char4*>(&kw.x);
        const char4 k1 = *reinterpret_cast<const char4*>(&kw.y);
        float dot = (q0 * float(k0.x) + q1 * float(k0.y) + q2 * float(k0.z) + q3 * float(k0.w)
                   + q4 * float(k1.x) + q5 * float(k1.y) + q6 * float(k1.z) + q7 * float(k1.w)) * ks;

        // 5-step warp butterfly reduction -> every lane gets exact full 256-dim logit (ZERO syncthreads!)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        const char4 v0 = *reinterpret_cast<const char4*>(&vw.x);
        const char4 v1 = *reinterpret_cast<const char4*>(&vw.y);
        const float logit = dot;
        if (logit > max_l) {
            const float corr = expf(max_l - logit);
            sum_e = sum_e * corr + 1.0f;
            av0 = fmaf(av0, corr, float(v0.x) * vs);
            av1 = fmaf(av1, corr, float(v0.y) * vs);
            av2 = fmaf(av2, corr, float(v0.z) * vs);
            av3 = fmaf(av3, corr, float(v0.w) * vs);
            av4 = fmaf(av4, corr, float(v1.x) * vs);
            av5 = fmaf(av5, corr, float(v1.y) * vs);
            av6 = fmaf(av6, corr, float(v1.z) * vs);
            av7 = fmaf(av7, corr, float(v1.w) * vs);
            max_l = logit;
        } else {
            const float p = expf(logit - max_l);
            const float pv = p * vs;
            sum_e += p;
            av0 = fmaf(float(v0.x), pv, av0);
            av1 = fmaf(float(v0.y), pv, av1);
            av2 = fmaf(float(v0.z), pv, av2);
            av3 = fmaf(float(v0.w), pv, av3);
            av4 = fmaf(float(v1.x), pv, av4);
            av5 = fmaf(float(v1.y), pv, av5);
            av6 = fmaf(float(v1.z), pv, av6);
            av7 = fmaf(float(v1.w), pv, av7);
        }
    };

    const int abs_pos = past_len + m;
    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        for (int tok = warp; tok <= abs_pos; tok += 8) {
            attend_token_warp(tok);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = warp; i < n_sel; i += 8) {
            const int bstart = blks[i] * 4;
            #pragma unroll
            for (int off = 0; off < 4; ++off) {
                const int tok = bstart + off;
                if (tok <= abs_pos) attend_token_warp(tok);
            }
        }
        const int tail_start = ((abs_pos + 1) >> 2) * 4;
        for (int tok = tail_start + warp; tok <= abs_pos; tok += 8) {
            attend_token_warp(tok);
        }
    }

    // Single merge across 8 warps in Smem (8.2 KiB total!)
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][D];

    if (lane == 0) {
        s_max[warp] = max_l;
        s_sum[warp] = sum_e;
    }
    *reinterpret_cast<float4*>(&s_acc[warp][d0])     = make_float4(av0, av1, av2, av3);
    *reinterpret_cast<float4*>(&s_acc[warp][d0 + 4]) = make_float4(av4, av5, av6, av7);
    __syncthreads();

    // All 256 threads merge 1 output dim `tid = 0..255`!
    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_sum[w] > 0.0f) {
            float sc = expf(s_max[w] - g_max);
            g_sum += s_sum[w] * sc;
            g_acc += s_acc[w][tid] * sc;
        }
    }

    const float o_val = g_acc / fmaxf(g_sum, 1e-12f);
    const float g_val = __half2float(gate_buf[(static_cast<size_t>(m) * 16 + qh) * D + tid]);
    const float gated = o_val * (1.0f / (1.0f + expf(-g_val)));

    if (o_suh == nullptr) {
        attn_out_f16[(static_cast<size_t>(m) * 16 + qh) * D + tid] = __float2half(gated);
        return;
    }

    // Fused WHT128(o_proj.suh) on the 2 contiguous 128-elem blocks of this Q-head!
    __shared__ float s_gated[D];
    const half gh = __float2half(gated);
    s_gated[tid] = __half2float(__hmul(gh, o_suh[qh * D + tid]));
    __syncthreads();

    if (warp < 2) {
        const int col4 = warp * 128 + (lane << 2);
        float4 f = *reinterpret_cast<const float4*>(&s_gated[col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(attn_out_f16 + (static_cast<size_t>(m) * 16 + qh) * D + col4) = ov;
    }
}

// ============================================================================
// 5a-SplitKV. GQA-8 Shared-KV Split-KV FlashDecoding for Long/Sparse Decode (M=1..8, seq_len >= 2048!)
//   - Grid: (S_SPLITS, 2 KV-heads, M) = 64..128 CTAs saturating all 82 SMs!
//   - 8 warps/CTA = 8 Q-heads sharing 1 KV head -> 8x LESS INT8 KV DRAM/L2 traffic!
//   - Cooperative Smem load of 4-token block (2.3 KiB Smem -> max occupancy), __expf hardware SFU!
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_gqa8_splitkv_attend_kernel(
    const float* __restrict__ q_buf,      // [M, 16, 256]
    const int8_t* __restrict__ k_cache,   // [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,   // [max_tok, 2, 256]
    const half* __restrict__ k_scales,    // [max_tok, 2, 8]
    const half* __restrict__ v_scales,    // [max_tok, 2, 8]
    const int32_t* __restrict__ sel_blks, // [M, 512]
    const int32_t* __restrict__ sel_cnts, // [M]
    float* __restrict__ p_max,            // [M, 16, S_SPLITS]
    float* __restrict__ p_sum,            // [M, 16, S_SPLITS]
    float* __restrict__ p_acc,            // [M, 16, S_SPLITS, 256]
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int S_SPLITS, bool sparse,
    int vram_cap,
    const int8_t* __restrict__ t2_k, const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int split = blockIdx.x;
    const int kvh   = blockIdx.y; // 0..1
    const int m     = blockIdx.z; // 0..M-1
    if (m >= M) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> 8 Q-heads sharing kvh!
    const int lane = tid & 31;    // 0..31 -> 8 dims/lane
    const int qh   = kvh * 8 + warp;
    const int d0   = lane * 8;
    const int grp  = lane >> 2;

    constexpr float sm_scale = 0.0625f;
    const float* q_ptr = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const float4 qa = __ldg(reinterpret_cast<const float4*>(q_ptr));
    const float4 qb = __ldg(reinterpret_cast<const float4*>(q_ptr + 4));
    const float q0 = qa.x * sm_scale, q1 = qa.y * sm_scale, q2 = qa.z * sm_scale, q3 = qa.w * sm_scale;
    const float q4 = qb.x * sm_scale, q5 = qb.y * sm_scale, q6 = qb.z * sm_scale, q7 = qb.w * sm_scale;

    float max_l = -1e30f;
    float sum_e = 0.0f;
    float av0 = 0.0f, av1 = 0.0f, av2 = 0.0f, av3 = 0.0f;
    float av4 = 0.0f, av5 = 0.0f, av6 = 0.0f, av7 = 0.0f;

    __shared__ uint2 s_K[4][32];
    __shared__ uint2 s_V[4][32];
    __shared__ float s_ks[4][8];
    __shared__ float s_vs[4][8];
    __shared__ int   s_valid[4];

    auto process_tile4 = [&](int t0, int t1, int t2, int t3) {
        const int toks[4] = {t0, t1, t2, t3};
        if (tid < 128) {
            const int lt = tid >> 5;
            const int ll = tid & 31;
            const int tok = toks[lt];
            if (tok >= 0) {
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                const int eff = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_K[lt][ll] = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_ks[lt][ll] = __half2float(__ldg((in_t2 ? t2_ks : k_scales) + sc_off));
                }
                if (ll == 0) s_valid[lt] = 1;
            } else if (ll == 0) {
                s_valid[lt] = 0;
            }
        } else {
            const int lt = (tid - 128) >> 5;
            const int ll = tid & 31;
            const int tok = toks[lt];
            if (tok >= 0) {
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_V[lt][ll] = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_vs[lt][ll] = __half2float(__ldg((in_t2 ? t2_vs : v_scales) + sc_off));
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (!s_valid[t]) continue;
            const uint2 kw = s_K[t][lane];
            const uint2 vw = s_V[t][lane];
            const float ks = s_ks[t][grp];
            const float vs = s_vs[t][grp];
            const char4 k0 = *reinterpret_cast<const char4*>(&kw.x);
            const char4 k1 = *reinterpret_cast<const char4*>(&kw.y);
            float dot = (q0 * float(k0.x) + q1 * float(k0.y) + q2 * float(k0.z) + q3 * float(k0.w)
                       + q4 * float(k1.x) + q5 * float(k1.y) + q6 * float(k1.z) + q7 * float(k1.w)) * ks;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const char4 v0 = *reinterpret_cast<const char4*>(&vw.x);
            const char4 v1 = *reinterpret_cast<const char4*>(&vw.y);
            if (dot > max_l) {
                const float corr = __expf(max_l - dot);
                sum_e = sum_e * corr + 1.0f;
                av0 = fmaf(av0, corr, float(v0.x) * vs); av1 = fmaf(av1, corr, float(v0.y) * vs);
                av2 = fmaf(av2, corr, float(v0.z) * vs); av3 = fmaf(av3, corr, float(v0.w) * vs);
                av4 = fmaf(av4, corr, float(v1.x) * vs); av5 = fmaf(av5, corr, float(v1.y) * vs);
                av6 = fmaf(av6, corr, float(v1.z) * vs); av7 = fmaf(av7, corr, float(v1.w) * vs);
                max_l = dot;
            } else {
                const float p = __expf(dot - max_l);
                const float pv = p * vs;
                sum_e += p;
                av0 = fmaf(float(v0.x), pv, av0); av1 = fmaf(float(v0.y), pv, av1);
                av2 = fmaf(float(v0.z), pv, av2); av3 = fmaf(float(v0.w), pv, av3);
                av4 = fmaf(float(v1.x), pv, av4); av5 = fmaf(float(v1.y), pv, av5);
                av6 = fmaf(float(v1.z), pv, av6); av7 = fmaf(float(v1.w), pv, av7);
            }
        }
        __syncthreads();
    };

    const int abs_pos = past_len + m;
    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        const int n_tiles = (abs_pos + 4) >> 2;
        for (int ti = split; ti < n_tiles; ti += S_SPLITS) {
            const int b = ti * 4;
            process_tile4(b <= abs_pos ? b : -1, b + 1 <= abs_pos ? b + 1 : -1,
                          b + 2 <= abs_pos ? b + 2 : -1, b + 3 <= abs_pos ? b + 3 : -1);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = split; i < n_sel; i += S_SPLITS) {
            const int b = blks[i] * 4;
            process_tile4(b <= abs_pos ? b : -1, b + 1 <= abs_pos ? b + 1 : -1,
                          b + 2 <= abs_pos ? b + 2 : -1, b + 3 <= abs_pos ? b + 3 : -1);
        }
        if (split == 0) {
            const int ts = ((abs_pos + 1) >> 2) * 4;
            if (ts <= abs_pos) {
                process_tile4(ts <= abs_pos ? ts : -1, ts + 1 <= abs_pos ? ts + 1 : -1,
                              ts + 2 <= abs_pos ? ts + 2 : -1, ts + 3 <= abs_pos ? ts + 3 : -1);
            }
        }
    }

    const size_t slot = (static_cast<size_t>(m) * 16 + qh) * S_SPLITS + split;
    if (lane == 0) {
        p_max[slot] = max_l;
        p_sum[slot] = sum_e;
    }
    *reinterpret_cast<float4*>(p_acc + slot * D + d0)     = make_float4(av0, av1, av2, av3);
    *reinterpret_cast<float4*>(p_acc + slot * D + d0 + 4) = make_float4(av4, av5, av6, av7);
}

__global__ __launch_bounds__(256)
void qsa_gqa8_splitkv_merge_gate_wht_kernel(
    const float* __restrict__ p_max,     // [M, 16, S_SPLITS]
    const float* __restrict__ p_sum,     // [M, 16, S_SPLITS]
    const float* __restrict__ p_acc,     // [M, 16, S_SPLITS, 256]
    const half* __restrict__ gate_buf,   // [M, 16, 256]
    const half* __restrict__ o_suh,      // [4096]
    half* __restrict__ attn_out_f16,     // [M, 4096]
    int M, int S_SPLITS
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int m  = blockIdx.x;
    const int qh = blockIdx.y; // 0..15
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = (static_cast<size_t>(m) * 16 + qh) * S_SPLITS;
    __shared__ float s_m[32];
    __shared__ float s_s[32];
    if (tid < S_SPLITS) {
        s_m[tid] = p_max[base + tid];
        s_s[tid] = p_sum[base + tid];
    }
    __syncthreads();

    float g_max = -1e30f;
    for (int s = 0; s < S_SPLITS; ++s) {
        if (s_s[s] > 0.0f) g_max = fmaxf(g_max, s_m[s]);
    }
    float g_sum = 0.0f, g_acc = 0.0f;
    for (int s = 0; s < S_SPLITS; ++s) {
        if (s_s[s] > 0.0f) {
            const float sc = __expf(s_m[s] - g_max);
            g_sum += s_s[s] * sc;
            g_acc += p_acc[(base + s) * D + tid] * sc;
        }
    }

    const float o_val = g_acc / fmaxf(g_sum, 1e-12f);
    const float g_val = __half2float(gate_buf[(static_cast<size_t>(m) * 16 + qh) * D + tid]);
    const float gated = o_val * (1.0f / (1.0f + __expf(-g_val)));

    if (o_suh == nullptr) {
        attn_out_f16[(static_cast<size_t>(m) * 16 + qh) * D + tid] = __float2half(gated);
        return;
    }

    __shared__ float s_gated[D];
    const half gh = __float2half(gated);
    s_gated[tid] = __half2float(__hmul(gh, o_suh[qh * D + tid]));
    __syncthreads();

    if (warp < 2) {
        const int col4 = warp * 128 + (lane << 2);
        float4 f = *reinterpret_cast<const float4*>(&s_gated[col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(attn_out_f16 + (static_cast<size_t>(m) * 16 + qh) * D + col4) = ov;
    }
}

// Fast bit-exact INT8x8 -> FP16x8 unpack via LOP3 + PRMT(1024) + HSUB2(1152) + HMUL2(scale)
// Eliminates 8x I2F + 8x FMUL + 4x F2F per token!
__device__ __forceinline__ uint4 dequant_i8x8_to_f16x8(uint2 iw, half scale_h) {
    const uint32_t u0 = iw.x ^ 0x80808080u;
    const uint32_t u1 = iw.y ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(u0, 0x64006400u, 0x5150u);
    const uint32_t p1 = __byte_perm(u0, 0x64006400u, 0x5352u);
    const uint32_t p2 = __byte_perm(u1, 0x64006400u, 0x5150u);
    const uint32_t p3 = __byte_perm(u1, 0x64006400u, 0x5352u);
    const uint32_t c1152_u = 0x64806480u;
    const half2 h1152 = *reinterpret_cast<const half2*>(&c1152_u);
    const half2 sc2   = __half2half2(scale_h);
    half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), h1152), sc2);
    half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), h1152), sc2);
    half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p2), h1152), sc2);
    half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p3), h1152), sc2);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

// ============================================================================
// 5b. Ultra-Fast Zero-Smem-Q Tensor-Core FlashAttention-2 Prefill Suite (M > 8):
//     - Dense (!use_sparse):  qsa_gqa8_dense_fa2_8q_kernel (8 queries x 8 Q-heads = 64 heads/CTA!
//       Q 100% in 32 regs, 8x less KV DRAM/L2 & dequant, 16.4 KiB Smem, ODD stride -> 0 bank conflicts!)
//     - Sparse (use_sparse):  qsa_gqa8_sparse_fa2_1q_kernel (8 warps/CTA, Q 100% in 8 regs,
//       TILE_T=32, paired uint32 V-store, ODD 34-half stride, 22.3 KiB Smem -> 32 warps/SM!)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_gqa8_dense_fa2_8q_kernel(
    const float* __restrict__ q_buf,     // [M, 16, 256]
    const half* __restrict__ gate_buf,   // [M, 16, 256]
    const int8_t* __restrict__ k_cache,  // [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,  // [max_tok, 2, 256]
    const half* __restrict__ k_scales,   // [max_tok, 2, 8]
    const half* __restrict__ v_scales,   // [max_tok, 2, 8]
    half* __restrict__ attn_out_f16,     // [M, 4096] FP16
    int past_len, int M, int query_stride,
    int vram_cap,
    const int8_t* __restrict__ t2_k, const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    constexpr int TILE_T = 16;
    constexpr int K_STRIDE = 264; // 528 B (16B aligned + bank-conflict-free)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    constexpr int T_STRIDE = 24;  // 48 B  (16B aligned for native WMMA ld_wmma_hv)
#else
    constexpr int T_STRIDE = 18;  // 36 B  (9 u32s = ODD -> ZERO MMA bank conflicts!)
#endif

    const int m_base = blockIdx.x * 8;
    const int kvh    = blockIdx.y; // 0..1
    const int tid    = threadIdx.x; // 0..255
    const int warp   = tid >> 5;    // 0..7 -> query mq = warp!
    const int lane   = tid & 31;    // 0..31
    const int g      = lane >> 2;   // 0..7 -> Q-head 0..7 in GQA group
    const int tg     = lane & 3;    // 0..3
    const int d0     = lane * 8;
    const int grp    = lane >> 2;   // 0..7

    const int m = m_base + warp;
    const bool valid_m = (m < M);
    const int abs_pos_m = valid_m ? (past_len + (m + 1) * query_stride - 1) : -1;
    const int max_m_cta = min(M - 1, m_base + 7);
    const int total_toks = past_len + (max_m_cta + 1) * query_stride;

    // Load Q[8][256] for this warp's query m 100% into 32 uint32_t registers (ZERO Smem for Q!)
    constexpr float sm_scale = 0.0625f;
    uint32_t q_reg[16][2];
    if (valid_m) {
        const float* qp = q_buf + (static_cast<size_t>(m) * 16 + (kvh * 8 + g)) * D;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int k0 = ks * 16 + tg * 2;
            const int k1 = k0 + 8;
            const float2 f0 = *reinterpret_cast<const float2*>(qp + k0);
            const float2 f1 = *reinterpret_cast<const float2*>(qp + k1);
            half2 h0 = __floats2half2_rn(f0.x * sm_scale, f0.y * sm_scale);
            half2 h1 = __floats2half2_rn(f1.x * sm_scale, f1.y * sm_scale);
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }

    union KvSmem {
        half K[TILE_T][K_STRIDE]; // 8,448 B
        half VT[D][T_STRIDE];     // 9,216 B
    };
    __shared__ KvSmem s_kv;
    __shared__ float s_S[8][TILE_T][8];   // 4,096 B
    __shared__ half  s_P_T[8][8][T_STRIDE]; // 2,304 B
    __shared__ float s_max[8][8];         // 256 B
    __shared__ float s_sum[8][8];         // 256 B
    __shared__ float s_corr[8][8];        // 256 B -> Total = 16.4 KiB!

    if (lane < 8) {
        s_max[warp][lane] = -1e30f;
        s_sum[warp][lane] = 0.0f;
    }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t o_wacc[16];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_wacc[di] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    }
#else
    float o_acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
#endif

    const int q0_idx = tg * 2;
    const int q1_idx = q0_idx + 1;
    const int sub_q  = lane >> 4; // 0..1 (for 16-lane softmax)
    const int ti_l   = lane & 15; // 0..15

    for (int base = 0; base < total_toks; base += TILE_T) {
        const int n_valid = min(TILE_T, total_toks - base);

        // 1. All 8 warps cooperatively dequantize 16 tokens of K (ONLY 2 tokens/warp!) -> s_kv.K[16][264]
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ti = warp * 2 + pass;
            if (ti < n_valid) {
                const int tok = base + ti;
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0;
                const size_t sc_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp;
                const uint2 kw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
                const half  ks = __ldg((in_t2 ? t2_ks : k_scales) + sc_off);
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = dequant_i8x8_to_f16x8(kw, ks);
            } else {
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Each warp computes S[16, 8] = K[16, 256] @ Q_m[8, 256]^T + warp-local causal softmax!
        if (valid_m && base <= abs_pos_m) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            wmma_fv8_t s_wacc = wmma_fv8_t{0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const wmma_hv_t kf = ld_wmma_hv(&s_kv.K[l16][ks * 16], hi);
                const wmma_hv_t qf = mma_b8_to_wmma_hv(q_reg[ks][0], q_reg[ks][1], lane);
                s_wacc = wmma_f16_f32_16x16x16(kf, qf, s_wacc);
            }
            if (l16 < 8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_S[warp][wmma_acc_row(i, hi)][l16] = s_wacc[i];
                }
            }
#else
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int k0 = ks * 16 + tg * 2;
                const int k1 = k0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv.K[g][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv.K[g + 8][k0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_kv.K[g][k1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_kv.K[g + 8][k1]);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_reg[ks][0], q_reg[ks][1]);
            }
            s_S[warp][g][q0_idx]     = s0; s_S[warp][g][q1_idx]     = s1;
            s_S[warp][g + 8][q0_idx] = s2; s_S[warp][g + 8][q1_idx] = s3;
#endif
            __syncwarp();

            const bool tok_ok = (ti_l < n_valid) && (base + ti_l <= abs_pos_m);
            #pragma unroll
            for (int qp = 0; qp < 4; ++qp) {
                const int q = qp * 2 + sub_q;
                const float val = tok_ok ? s_S[warp][ti_l][q] : -1e30f;
                float tmax = val;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off, 16));
                const float old_m = s_max[warp][q];
                const float new_m = fmaxf(old_m, tmax);
                const float p = tok_ok ? __expf(val - new_m) : 0.0f;
                s_P_T[warp][q][ti_l] = __float2half(p);
                float psum = p;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) psum += __shfl_down_sync(0xFFFFFFFFu, psum, off, 16);
                if (ti_l == 0) {
                    const float corr = (old_m > -1e20f) ? __expf(old_m - new_m) : 0.0f;
                    s_corr[warp][q] = corr;
                    s_sum[warp][q]  = s_sum[warp][q] * corr + psum;
                    s_max[warp][q]  = new_m;
                }
            }
        }
        __syncthreads();

        // 3. All 8 warps load 2 tokens of V via fast PRMT dequant + half2 transpose into s_kv.VT[256][18]!
        {
            const int ti0 = warp * 2;
            const int ti1 = ti0 + 1;
            uint4 vh0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vh1 = make_uint4(0u, 0u, 0u, 0u);
            if (ti0 < n_valid) {
                const int tok = base + ti0;
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                vh0 = dequant_i8x8_to_f16x8(vw, vs);
            }
            if (ti1 < n_valid) {
                const int tok = base + ti1;
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                vh1 = dequant_i8x8_to_f16x8(vw, vs);
            }
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 0][ti0]) = __byte_perm(vh0.x, vh1.x, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 1][ti0]) = __byte_perm(vh0.x, vh1.x, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 2][ti0]) = __byte_perm(vh0.y, vh1.y, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 3][ti0]) = __byte_perm(vh0.y, vh1.y, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 4][ti0]) = __byte_perm(vh0.z, vh1.z, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 5][ti0]) = __byte_perm(vh0.z, vh1.z, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 6][ti0]) = __byte_perm(vh0.w, vh1.w, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 7][ti0]) = __byte_perm(vh0.w, vh1.w, 0x7632u);
        }
        __syncthreads();

        // 4. Each warp computes O_m^T[256, 8] += V^T[256, 16] @ P_m[16, 8] (16 MMAs/warp, ZERO bank conflicts!)
        if (valid_m && base <= abs_pos_m) {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            const float c_q = (l16 < 8) ? s_corr[warp][l16] : 0.0f;
            const wmma_hv_t pf = (l16 < 8) ? ld_wmma_hv(&s_P_T[warp][l16][0], hi) : wmma_hv_t{};
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_wacc[di][i] *= c_q;
                const wmma_hv_t vf = ld_wmma_hv(&s_kv.VT[di * 16 + l16][0], hi);
                o_wacc[di] = wmma_f16_f32_16x16x16(vf, pf, o_wacc[di]);
            }
#else
            const float c0 = s_corr[warp][q0_idx];
            const float c1 = s_corr[warp][q1_idx];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_P_T[warp][g][tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_P_T[warp][g][tg * 2 + 8]);
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                o_acc[di][0] *= c0; o_acc[di][1] *= c1;
                o_acc[di][2] *= c0; o_acc[di][3] *= c1;
                const int dr0 = di * 16 + g;
                const int dr1 = dr0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv.VT[dr0][tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv.VT[dr1][tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_kv.VT[dr0][tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_kv.VT[dr1][tg * 2 + 8]);
                mma_m16n8k16_f32_f16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3],
                                     a0, a1, a2, a3, b0, b1);
            }
#endif
        }
        __syncthreads();
    }

    // Epilogue: normalize, apply sigmoid(gate), write attn_out_f16
    if (valid_m) {
        auto sg = [](float v, float inv, half gh) -> half {
            float gf = __half2float(gh);
            return __float2half((v * inv) * (1.0f / (1.0f + __expf(-gf))));
        };
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        if (l16 < 8) {
            const float inv = 1.0f / fmaxf(s_sum[warp][l16], 1e-12f);
            const size_t base = (static_cast<size_t>(m) * 16 + (kvh * 8 + l16)) * D;
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int dr = di * 16 + wmma_acc_row(i, hi);
                    attn_out_f16[base + dr] = sg(o_wacc[di][i], inv, __ldg(gate_buf + base + dr));
                }
            }
        }
#else
        const float inv0 = 1.0f / fmaxf(s_sum[warp][q0_idx], 1e-12f);
        const float inv1 = 1.0f / fmaxf(s_sum[warp][q1_idx], 1e-12f);
        const size_t base0 = (static_cast<size_t>(m) * 16 + (kvh * 8 + q0_idx)) * D;
        const size_t base1 = (static_cast<size_t>(m) * 16 + (kvh * 8 + q1_idx)) * D;
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int dr0 = di * 16 + g;
            const int dr1 = dr0 + 8;
            attn_out_f16[base0 + dr0] = sg(o_acc[di][0], inv0, __ldg(gate_buf + base0 + dr0));
            attn_out_f16[base1 + dr0] = sg(o_acc[di][1], inv1, __ldg(gate_buf + base1 + dr0));
            attn_out_f16[base0 + dr1] = sg(o_acc[di][2], inv0, __ldg(gate_buf + base0 + dr1));
            attn_out_f16[base1 + dr1] = sg(o_acc[di][3], inv1, __ldg(gate_buf + base1 + dr1));
        }
#endif
    }
}

__global__ __launch_bounds__(256)
void qsa_gqa8_int8_attend_prefill_kernel(
    const float* __restrict__ q_buf,     // [M, 16, 256]
    const half* __restrict__ gate_buf,   // [M, 16, 256]
    const int8_t* __restrict__ k_cache,  // [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,  // [max_tok, 2, 256]
    const half* __restrict__ k_scales,   // [max_tok, 2, 8]
    const half* __restrict__ v_scales,   // [max_tok, 2, 8]
    const int32_t* __restrict__ sel_blks,// [M, 512] or nullptr
    const int32_t* __restrict__ sel_cnts,// [M] or nullptr
    half* __restrict__ attn_out_f16,     // [M, 4096] FP16
    int past_len, int M, bool sparse,
    int query_stride,
    int vram_cap,
    const int8_t* __restrict__ t2_k, const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs,
    const int32_t* __restrict__ d_span_starts = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    constexpr int TILE_T = 32;
    constexpr int K_STRIDE = 264; // 528 B (16B-aligned + bank-conflict-free)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    constexpr int T_STRIDE = 40;  // 80 B  (16B-aligned for native WMMA ld_wmma_hv)
#else
    constexpr int T_STRIDE = 34;  // 68 B  (17 u32s = ODD -> ZERO MMA bank conflicts!)
#endif

    const int m   = blockIdx.x;
    const int kvh = blockIdx.y; // 0..1
    if (m >= M) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps -> 32 warps/SM!)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int tg   = lane & 3;    // 0..3
    const int d0   = lane * 8;
    const int grp  = lane >> 2;   // 0..7

    const int w_t = warp >> 2; // 0..1 (toks 0..15 or 16..31)
    const int w_k = warp & 3;  // 0..3 (dims 0..63, 64..127, 128..191, 192..255!)

    // Keep this warp's 64-dim slice of Q 100% in ONLY 8 uint32_t registers (ZERO Smem for Q!)
    constexpr float sm_scale = 0.0625f;
    uint32_t q_reg[4][2];
    {
        const float* qp = q_buf + (static_cast<size_t>(m) * 16 + (kvh * 8 + g)) * D + w_k * 64;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + tg * 2;
            const int k1 = k0 + 8;
            const float2 f0 = *reinterpret_cast<const float2*>(qp + k0);
            const float2 f1 = *reinterpret_cast<const float2*>(qp + k1);
            half2 h0 = __floats2half2_rn(f0.x * sm_scale, f0.y * sm_scale);
            half2 h1 = __floats2half2_rn(f1.x * sm_scale, f1.y * sm_scale);
            q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }

    union KvSmem {
        half     K[TILE_T][K_STRIDE]; // 16,896 B
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        half     VT[D][T_STRIDE];     // 20,480 B (16B-aligned rows for direct ld_wmma_hv)
#else
        uint32_t VT_u32[D][16];       // 16,384 B (XOR-swizzled: 0 MMA bank conflicts, 21.3 KiB total -> 4 CTAs/SM!)
#endif
        float    O[8][D];             // 8,192 B (epilogue!)
    };
    __shared__ KvSmem s_kv;
    __shared__ float s_S_part[4][TILE_T][8]; // 4,096 B
    __shared__ half  s_P_T[8][T_STRIDE];     // 544 B
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_corr[8];
    __shared__ int   s_toks[TILE_T];         // Total = 21.3 KiB -> 4 CTAs/SM = 32 warps/SM!

    auto vt_col_swz = [](int row, int c_u32) -> int {
        return c_u32 ^ ((row & 6) << 1) ^ ((row >> 3) & 15);
    };

    if (tid < 8) { s_max[tid] = -1e30f; s_sum[tid] = 0.0f; }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t o_wacc[2];
    o_wacc[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    o_wacc[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    // Each of 8 warps accumulates ONLY 2 x d16 = 32 output dims (8 FP32 regs!)
    float o_acc[2][4] = {{0.0f}};
#endif

    const int abs_pos = d_span_starts
        ? (d_span_starts[m >> 6] + (m & 63))
        : (past_len + (m + 1) * query_stride - 1);
    const bool use_sp = sparse && (abs_pos >= ModelConfig::QSA_SPARSE_THRESHOLD);

    const int q0_idx = tg * 2;
    const int q1_idx = q0_idx + 1;

    auto process_tile = [&](int n_valid) {
        // 1. All 8 warps cooperatively dequantize 32 tokens of K (ONLY 4 tokens/warp!) -> s_kv.K[32][264]
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int ti = warp * 4 + pass;
            if (ti < n_valid) {
                const int tok = s_toks[ti];
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0;
                const size_t sc_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp;
                const uint2 kw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
                const half  ks = __ldg((in_t2 ? t2_ks : k_scales) + sc_off);
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = dequant_i8x8_to_f16x8(kw, ks);
            } else {
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Tensor-Core S[32, 8] = K[32, 256] @ Q[8, 256]^T (ONLY 4 MMAs/warp!)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        wmma_fv8_t s_wacc = wmma_fv8_t{0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_hv_t kf = ld_wmma_hv(&s_kv.K[w_t * 16 + l16][w_k * 64 + ks * 16], hi);
            const wmma_hv_t qf = mma_b8_to_wmma_hv(q_reg[ks][0], q_reg[ks][1], lane);
            s_wacc = wmma_f16_f32_16x16x16(kf, qf, s_wacc);
        }
        if (l16 < 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_S_part[w_k][w_t * 16 + wmma_acc_row(i, hi)][l16] = s_wacc[i];
            }
        }
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int kt0 = w_t * 16 + g;
        const int kt1 = kt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = w_k * 64 + ks * 16 + tg * 2;
            const int k1 = k0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv.K[kt0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv.K[kt1][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_kv.K[kt0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_kv.K[kt1][k1]);
            mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_reg[ks][0], q_reg[ks][1]);
        }
        s_S_part[w_k][kt0][q0_idx] = s0; s_S_part[w_k][kt0][q1_idx] = s1;
        s_S_part[w_k][kt1][q0_idx] = s2; s_S_part[w_k][kt1][q1_idx] = s3;
#endif
        __syncthreads();

        // 3. 1-Pass 8-Warp Online Softmax (warp=q 0..7, lane=ti 0..31 -> 10 ns!)
        {
            const float val = (lane < n_valid)
                ? ((s_S_part[0][lane][warp] + s_S_part[1][lane][warp]) +
                   (s_S_part[2][lane][warp] + s_S_part[3][lane][warp]))
                : -1e30f;
            float tmax = val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float old_m = s_max[warp];
            const float new_m = fmaxf(old_m, tmax);
            const float p = (lane < n_valid) ? __expf(val - new_m) : 0.0f;
            s_P_T[warp][lane] = __float2half(p);
            float psum = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_down_sync(0xFFFFFFFFu, psum, off);
            if (lane == 0) {
                const float corr = (old_m > -1e20f) ? __expf(old_m - new_m) : 0.0f;
                s_corr[warp] = corr;
                s_sum[warp]  = s_sum[warp] * corr + psum;
                s_max[warp]  = new_m;
            }
        }

        // 4. All 8 warps load 4 tokens of V via fast PRMT dequant + XOR-swizzled VT_u32[256][16]!
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ti0   = warp * 4 + pass * 2;
            const int ti1   = ti0 + 1;
            const int c_u32 = ti0 >> 1;
            uint4 vh0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vh1 = make_uint4(0u, 0u, 0u, 0u);
            if (ti0 < n_valid) {
                const int tok = s_toks[ti0];
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                vh0 = dequant_i8x8_to_f16x8(vw, vs);
            }
            if (ti1 < n_valid) {
                const int tok = s_toks[ti1];
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                vh1 = dequant_i8x8_to_f16x8(vw, vs);
            }
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 0][ti0]) = __byte_perm(vh0.x, vh1.x, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 1][ti0]) = __byte_perm(vh0.x, vh1.x, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 2][ti0]) = __byte_perm(vh0.y, vh1.y, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 3][ti0]) = __byte_perm(vh0.y, vh1.y, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 4][ti0]) = __byte_perm(vh0.z, vh1.z, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 5][ti0]) = __byte_perm(vh0.z, vh1.z, 0x7632u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 6][ti0]) = __byte_perm(vh0.w, vh1.w, 0x5410u);
            *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 7][ti0]) = __byte_perm(vh0.w, vh1.w, 0x7632u);
#else
            s_kv.VT_u32[d0 + 0][vt_col_swz(d0 + 0, c_u32)] = __byte_perm(vh0.x, vh1.x, 0x5410u);
            s_kv.VT_u32[d0 + 1][vt_col_swz(d0 + 1, c_u32)] = __byte_perm(vh0.x, vh1.x, 0x7632u);
            s_kv.VT_u32[d0 + 2][vt_col_swz(d0 + 2, c_u32)] = __byte_perm(vh0.y, vh1.y, 0x5410u);
            s_kv.VT_u32[d0 + 3][vt_col_swz(d0 + 3, c_u32)] = __byte_perm(vh0.y, vh1.y, 0x7632u);
            s_kv.VT_u32[d0 + 4][vt_col_swz(d0 + 4, c_u32)] = __byte_perm(vh0.z, vh1.z, 0x5410u);
            s_kv.VT_u32[d0 + 5][vt_col_swz(d0 + 5, c_u32)] = __byte_perm(vh0.z, vh1.z, 0x7632u);
            s_kv.VT_u32[d0 + 6][vt_col_swz(d0 + 6, c_u32)] = __byte_perm(vh0.w, vh1.w, 0x5410u);
            s_kv.VT_u32[d0 + 7][vt_col_swz(d0 + 7, c_u32)] = __byte_perm(vh0.w, vh1.w, 0x7632u);
#endif
        }
        __syncthreads();

        // 5. Rescale o_acc[2][4] and Tensor-Core O^T[256, 8] += V^T[256, 32] @ P[32, 8] (ZERO bank conflicts!)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        const float c_q = (l16 < 8) ? s_corr[l16] : 0.0f;
        #pragma unroll
        for (int di = 0; di < 2; ++di) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_wacc[di][i] *= c_q;
        }
        #pragma unroll
        for (int th = 0; th < 2; ++th) {
            if (th == 1 && n_valid <= 16) break;
            const wmma_hv_t pf = (l16 < 8) ? ld_wmma_hv(&s_P_T[l16][th * 16], hi) : wmma_hv_t{};
            #pragma unroll
            for (int di = 0; di < 2; ++di) {
                const wmma_hv_t vf = ld_wmma_hv(&s_kv.VT[warp * 32 + di * 16 + l16][th * 16], hi);
                o_wacc[di] = wmma_f16_f32_16x16x16(vf, pf, o_wacc[di]);
            }
        }
#else
        const float c0 = s_corr[q0_idx];
        const float c1 = s_corr[q1_idx];
        #pragma unroll
        for (int di = 0; di < 2; ++di) {
            o_acc[di][0] *= c0; o_acc[di][1] *= c1;
            o_acc[di][2] *= c0; o_acc[di][3] *= c1;
        }
        #pragma unroll
        for (int th = 0; th < 2; ++th) {
            if (th == 1 && n_valid <= 16) break;
            const int tb0  = th * 16 + tg * 2;
            const int tb1  = tb0 + 8;
            const int cu0  = th * 8 + tg;
            const int cu1  = cu0 + 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_P_T[g][tb0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_P_T[g][tb1]);
            #pragma unroll
            for (int di = 0; di < 2; ++di) {
                const int dr0 = warp * 32 + di * 16 + g;
                const int dr1 = dr0 + 8;
                const uint32_t a0 = s_kv.VT_u32[dr0][vt_col_swz(dr0, cu0)];
                const uint32_t a1 = s_kv.VT_u32[dr1][vt_col_swz(dr1, cu0)];
                const uint32_t a2 = s_kv.VT_u32[dr0][vt_col_swz(dr0, cu1)];
                const uint32_t a3 = s_kv.VT_u32[dr1][vt_col_swz(dr1, cu1)];
                mma_m16n8k16_f32_f16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
#endif
        __syncthreads();
    };

    if (!use_sp) {
        const int total_toks = abs_pos + 1;
        for (int base = 0; base < total_toks; base += TILE_T) {
            const int n_valid = min(TILE_T, total_toks - base);
            if (tid < n_valid) s_toks[tid] = base + tid;
            __syncthreads();
            process_tile(n_valid);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int b_base = 0; b_base < n_sel; b_base += 8) {
            const int b_cnt = min(8, n_sel - b_base);
            const int n_tok = b_cnt * 4;
            if (tid < n_tok) {
                const int blk_id = blks[b_base + (tid >> 2)];
                s_toks[tid] = blk_id * 4 + (tid & 3);
            }
            __syncthreads();
            process_tile(n_tok);
        }
        const int tail_start = ((abs_pos + 1) >> 2) * 4;
        const int tail_cnt = abs_pos + 1 - tail_start;
        if (tail_cnt > 0) {
            if (tid < tail_cnt) s_toks[tid] = tail_start + tid;
            __syncthreads();
            process_tile(tail_cnt);
        }
    }

    // Epilogue: scatter FP32 o_acc into s_kv.O[8][256], apply inv_sum * sigmoid(gate), write coalesced uint4!
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    if (l16 < 8) {
        #pragma unroll
        for (int di = 0; di < 2; ++di) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_kv.O[l16][warp * 32 + di * 16 + wmma_acc_row(i, hi)] = o_wacc[di][i];
            }
        }
    }
#else
    #pragma unroll
    for (int di = 0; di < 2; ++di) {
        const int dr0 = warp * 32 + di * 16 + g;
        const int dr1 = dr0 + 8;
        s_kv.O[q0_idx][dr0] = o_acc[di][0];
        s_kv.O[q1_idx][dr0] = o_acc[di][1];
        s_kv.O[q0_idx][dr1] = o_acc[di][2];
        s_kv.O[q1_idx][dr1] = o_acc[di][3];
    }
#endif
    __syncthreads();

    const int qh = kvh * 8 + warp;
    const float inv_s = 1.0f / fmaxf(s_sum[warp], 1e-12f);
    const size_t out_off = (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const float4 oa = *reinterpret_cast<const float4*>(&s_kv.O[warp][d0]);
    const float4 ob = *reinterpret_cast<const float4*>(&s_kv.O[warp][d0 + 4]);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_buf + out_off));
    const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
    const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
    const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
    const float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
    auto sg = [&](float a, float gv_f) { return (a * inv_s) * (1.0f / (1.0f + __expf(-gv_f))); };
    uint4 ov;
    half2 o0 = __floats2half2_rn(sg(oa.x, g0.x), sg(oa.y, g0.y));
    half2 o1 = __floats2half2_rn(sg(oa.z, g1.x), sg(oa.w, g1.y));
    half2 o2 = __floats2half2_rn(sg(ob.x, g2.x), sg(ob.y, g2.y));
    half2 o3 = __floats2half2_rn(sg(ob.z, g3.x), sg(ob.w, g3.y));
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(attn_out_f16 + out_off) = ov;
}

// Fast Tensor-Core Indexer Scoring Helpers for M > 8 Prefill
__global__ __launch_bounds__(256)
void qsa_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(src[i]);
}

__global__ __launch_bounds__(256)
void qsa_indexer_relu_sum_mask_kernel(
    const float* __restrict__ raw_dots, // [m_cnt, 4, total_blks]
    float* __restrict__ scores,         // [M, score_stride] (starting at row m_off)
    int past_len, int m_off, int m_cnt, int total_blks, int score_stride,
    int query_stride = 1,
    const int32_t* __restrict__ d_span_starts = nullptr,
    int m_global_off = 0,
    const uint8_t* __restrict__ d_exact_blk_mask = nullptr,
    uint32_t* __restrict__ d_unexact_blk_hits = nullptr,
    const int32_t* __restrict__ d_lazy_max_blk = nullptr
) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int lm  = blockIdx.y;
    if (blk >= total_blks || lm >= m_cnt) return;
    const int m = m_off + lm;
    const int abs_pos = d_span_starts
        ? (d_span_starts[(m_global_off + m) >> 6] + ((m_global_off + m) & 63))
        : (past_len + (m + 1) * query_stride - 1);
    const int nb_q = (abs_pos + 1) >> 2;
    if (blk >= nb_q) {
        scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
        return;
    }
    const size_t base = static_cast<size_t>(lm) * 4 * total_blks + blk;
    float s0 = raw_dots[base + 0 * total_blks];
    float s1 = raw_dots[base + 1 * total_blks];
    float s2 = raw_dots[base + 2 * total_blks];
    float s3 = raw_dots[base + 3 * total_blks];
    scores[static_cast<size_t>(m) * score_stride + blk] =
        (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * (1.0f / sqrtf(128.0f));
}

// Offline 4-GPU PHOTON Distillation Trace Helper: copy raw K[M,512], V[M,512], idx_k[M,128] -> FP16
__global__ __launch_bounds__(256)
void qsa_dump_raw_kv_idx_f16_kernel(
    const float* __restrict__ k_f32,      // [M, 512]
    const float* __restrict__ v_f32,      // [M, 512]
    const float* __restrict__ idx_qk_f32, // [M, 640] (raw K starts at 512)
    half* __restrict__ out_k,             // [M, 512]
    half* __restrict__ out_v,             // [M, 512]
    half* __restrict__ out_idx_k,         // [M, 128]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    for (int d = tid; d < 512; d += 256) {
        out_k[static_cast<size_t>(m) * 512 + d] = __float2half(k_f32[static_cast<size_t>(m) * 512 + d]);
        out_v[static_cast<size_t>(m) * 512 + d] = __float2half(v_f32[static_cast<size_t>(m) * 512 + d]);
    }
    if (tid < 128) {
        out_idx_k[static_cast<size_t>(m) * 128 + tid] =
            __float2half(idx_qk_f32[static_cast<size_t>(m) * ModelConfig::QSA_IDX_OUT_DIM + 512 + tid]);
    }
}

// Replay exact QSA idx_raw_tail across all 10 layers on partial speculative accept!
__global__ __launch_bounds__(128)
void qsa_commit_idx_raw_replay_kernel(
    half* __restrict__ idx_raw_all,         // [10, 4, 128]
    const half* __restrict__ idx_saved_all, // [10, 4, 128]
    const half* __restrict__ idx_replay_all,// [10, 8, 128]
    int past_len_before,
    int num_accepted
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    const int l = blockIdx.x; // 0..9
    const int d = threadIdx.x; // 0..127
    half* dst = idx_raw_all + static_cast<size_t>(l) * 4 * D;
    const half* sav = idx_saved_all + static_cast<size_t>(l) * 4 * D;
    const half* rep = idx_replay_all + static_cast<size_t>(l) * 8 * D;

    #pragma unroll
    for (int s = 0; s < 4; ++s) dst[s * D + d] = sav[s * D + d];
    for (int m = 0; m < num_accepted; ++m) {
        const int slot = (past_len_before + m) & 3;
        dst[slot * D + d] = rep[m * D + d];
    }
}

void launch_commit_qsa_indexer_state(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& /*weights*/,
    int past_len_before,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
) {
    if (num_accepted >= total_verify) return; // idx_raw already reflects all accepted tokens!
    qsa_commit_idx_raw_replay_kernel<<<ModelConfig::NUM_QSA_LAYERS, 128, 0, stream>>>(
        kv.idx_raw, kv.idx_raw_saved, kv.idx_raw_replay, past_len_before, num_accepted);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_forward(
    const half* x_f16,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    int past_len,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    const int32_t* d_past_len,
    bool force_sparse_graph,
    cublasHandle_t cublas,
    bool speculative_verify,
    const QsaPhotonCoarseHooks* photon,
    const Tier2ColdKvPool* tier2
) {
    const bool photon_mode_a = (photon != nullptr && photon->skip_layer != nullptr && !photon->mode_b_recgen);
    const bool trace_exact   = (photon != nullptr && photon->trace_attend_exact_kv);
    const bool coarse_8x     = photon_mode_a || trace_exact;
    const int32_t* d_span_starts = (photon != nullptr && photon->span_starts_64 != nullptr) ? photon->span_starts_64 : nullptr;
    const int query_stride   = coarse_8x ? 8 : 1;
    const float pos_scale    = coarse_8x ? 8.0f : 1.0f;
    const float pos_bias     = coarse_8x ? 3.5f : 0.0f;
    const int total_cap      = kv.max_tokens + ((tier2 && tier2->enabled) ? tier2->cold_max_tokens : 0);
    const int max_end_pos    = d_span_starts ? photon->max_span_end_pos : (past_len + M * query_stride);

    if (d_past_len == nullptr && max_end_pos > total_cap) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(max_end_pos) + " > " + std::to_string(total_cap) + ")");
    }

    ScratchBumpAllocator sb(scratch, 340ULL << 20);
    auto* qg_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_Q_OUT_DIM);
    auto* k_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* v_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* q_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    auto* gate_f16   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    auto* idx_qk_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_IDX_OUT_DIM);
    auto* idx_q_f32  = sb.alloc_typed<float>(static_cast<size_t>(M) * 4 * ModelConfig::QSA_IDX_HEAD_DIM);
    auto* attn_f16   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    void* lin_scratch = sb.alloc(64ULL << 20);

    // 1. Fused EXL3 6-bpw projections: Q(+gate), K, V, and Indexer QK in 3 launches (not 12!)
    if (M <= 8) {
        Exl3MultiProj6 spec{};
        spec.count = 4;
        spec.w[0] = &qsa.q_proj;        spec.y_f32[0] = qg_f32;
        spec.w[1] = &qsa.k_proj;        spec.y_f32[1] = k_f32;
        spec.w[2] = &qsa.v_proj;        spec.y_f32[2] = v_f32;
        spec.w[3] = &qsa.index_qk_proj; spec.y_f32[3] = idx_qk_f32;
        launch_exl3_multi_linear_6bit(x_f16, lin_scratch, spec, M, stream);
    } else {
        launch_exl3_linear(x_f16, lin_scratch, qsa.q_proj,        qg_f32,     nullptr, M, stream);
        launch_exl3_linear(x_f16, lin_scratch, qsa.k_proj,        k_f32,      nullptr, M, stream);
        launch_exl3_linear(x_f16, lin_scratch, qsa.v_proj,        v_f32,      nullptr, M, stream);
        launch_exl3_linear(x_f16, lin_scratch, qsa.index_qk_proj, idx_qk_f32, nullptr, M, stream);
    }

    // Optional offline 4-GPU PHOTON trace capture of raw pre-RoPE K, V, and Indexer K
    if (photon && photon->dump_k_raw_out && photon->dump_v_out && photon->dump_idx_k_raw_out) {
        qsa_dump_raw_kv_idx_f16_kernel<<<M, 256, 0, stream>>>(
            k_f32, v_f32, idx_qk_f32,
            photon->dump_k_raw_out, photon->dump_v_out, photon->dump_idx_k_raw_out, M);
    }

    // Layer slice pointers inside QSA KV arena (+ optional Tier-2 HugePage spillover)
    const size_t l_kv_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const int    vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;

    int8_t* k_cache_l = kv.k_int8   + qsa_ord * l_kv_stride;
    int8_t* v_cache_l = kv.v_int8   + qsa_ord * l_kv_stride;
    half*   k_sc_l    = kv.k_scale  + qsa_ord * l_sc_stride;
    half*   v_sc_l    = kv.v_scale  + qsa_ord * l_sc_stride;
    half*   idx_pool_l= kv.idx_pool + qsa_ord * l_idx_stride;
    half*   idx_raw_l = kv.idx_raw  + static_cast<size_t>(qsa_ord) * 4 * 128;
    half*   idx_sav_l = speculative_verify ? (kv.idx_raw_saved  + static_cast<size_t>(qsa_ord) * 4 * 128) : nullptr;
    half*   idx_rep_l = speculative_verify ? (kv.idx_raw_replay + static_cast<size_t>(qsa_ord) * 8 * 128) : nullptr;

    int8_t* t2_k_l   = nullptr;
    int8_t* t2_v_l   = nullptr;
    half*   t2_ks_l  = nullptr;
    half*   t2_vs_l  = nullptr;
    half*   t2_idx_l = nullptr;
    if (tier2 && tier2->enabled) {
        const size_t t2_kv_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 256;
        const size_t t2_sc_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 8;
        const size_t t2_idx_stride = static_cast<size_t>(tier2->cold_max_tokens / 4) * 128;
        t2_k_l   = tier2->d_k_int8   + qsa_ord * t2_kv_stride;
        t2_v_l   = tier2->d_v_int8   + qsa_ord * t2_kv_stride;
        t2_ks_l  = tier2->d_k_scale  + qsa_ord * t2_sc_stride;
        t2_vs_l  = tier2->d_v_scale  + qsa_ord * t2_sc_stride;
        t2_idx_l = tier2->d_idx_pool + qsa_ord * t2_idx_stride;
    }

    // 2. Q norm+RoPE & KV norm+RoPE+INT8 quantize & Indexer pool update
    if (photon_mode_a) {
        // Post-L2 PHOTON Mode A: chunk-center Q RoPE (8m + 3.5) + exact-position Skip-KV for all 8*M tokens!
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias);
        launch_photon_skip_kv_write_mode_a(
            k_f32, v_f32, idx_qk_f32, photon->h_bar_2,
            *photon->skip_layer, qsa, qsa_ord, kv, tier2,
            photon->coarse_base_pos, M, lin_scratch, cublas, stream);
    } else if (trace_exact) {
        // Offline Pass-2 trace alignment: chunk-center Q RoPE (8m + 3.5) attending to Pass-1's intact exact KV!
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias);
    } else if (M == 1 && !speculative_verify) {
        qsa_fused_qkv_idx_prep_m1_kernel<<<19, 256, 0, stream>>>(
            qg_f32, k_f32, v_f32, idx_qk_f32,
            qsa.q_norm_p1, qsa.k_norm_p1, qsa.idx_k_norm_p1,
            q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
            idx_raw_l, idx_pool_l, past_len, d_past_len,
            kv.max_tokens, vram_blocks, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, t2_idx_l);
    } else {
        const int span_halo_toks = (photon != nullptr && d_span_starts != nullptr) ? photon->span_halo_tokens : 0;
        const uint32_t span_rmask = (photon != nullptr && d_span_starts != nullptr) ? photon->span_reset_mask : 0xFFFFFFFFu;
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, d_past_len, M, 1.0f, 0.0f, d_span_starts);
        qsa_kv_norm_rope_quant_store_kernel<<<dim3(M, 2), 256, 0, stream>>>(
            k_f32, v_f32, qsa.k_norm_p1, k_cache_l, v_cache_l, k_sc_l, v_sc_l, past_len, d_past_len, M,
            kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, d_span_starts, span_halo_toks, span_rmask);
        if (d_span_starts != nullptr) {
            const int num_blks = M >> 2;
            if (num_blks > 0) {
                qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
                    0, 0, vram_blocks, t2_idx_l, d_span_starts, span_halo_toks >> 2, span_rmask);
            }
        } else if (M >= 16 && d_past_len == nullptr && !speculative_verify) {
            const int first_blk = past_len >> 2;
            const int num_blks  = ((past_len + M) >> 2) - first_blk;
            if (num_blks > 0) {
                qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
                    past_len, first_blk, vram_blocks, t2_idx_l);
            }
            if (((past_len + M) & 3) != 0) {
                qsa_indexer_update_tail_only_kernel<<<1, 128, 0, stream>>>(
                    idx_qk_f32, idx_raw_l, past_len, M);
            }
        } else {
            qsa_indexer_update_pool_kernel<<<1, 128, 0, stream>>>(
                idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l, idx_sav_l, idx_rep_l, past_len, d_past_len, M,
                vram_blocks, t2_idx_l);
        }
    }

    const int max_abs_pos = max_end_pos - 1;
    const bool use_sparse = (d_past_len != nullptr)
        ? force_sparse_graph
        : (max_abs_pos >= ModelConfig::QSA_SPARSE_THRESHOLD);
    int32_t* sel_blks = nullptr;
    int32_t* sel_cnts = nullptr;

    if (use_sparse) {
        const int score_stride = (d_past_len != nullptr) ? vram_blocks : (max_end_pos >> 2);
        qsa_indexer_q_norm_rope_kernel<<<dim3(M, 4), 128, 0, stream>>>(
            idx_qk_f32, qsa.idx_q_norm_p1, idx_q_f32, past_len, d_past_len, M, pos_scale, pos_bias, d_span_starts);

        sel_blks = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * 512);
        sel_cnts = sb.alloc_typed<int32_t>(M);

        if ((M > 8 || coarse_8x) && cublas != nullptr && d_past_len == nullptr && score_stride > 0) {
            // Bounded-memory tiled Tensor-Core scoring + Top-512 selection (works across VRAM + Tier-2 up to 2M+ ctx!)
            const int total_q = M * 4 * 128;
            auto* idx_q_f16 = sb.alloc_typed<half>(total_q);
            qsa_f32_to_f16_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(idx_q_f32, idx_q_f16, total_q);

            // Budget: raw_dots (4*m_tile*stride) + scores (1*m_tile*stride) <= 64 MiB!
            const size_t bytes_per_row = static_cast<size_t>(5) * score_stride * sizeof(float);
            const int max_m_tile = std::max(1, std::min(M, static_cast<int>((64ULL << 20) / std::max<size_t>(1, bytes_per_row))));
            auto* raw_dots = sb.alloc_typed<float>(static_cast<size_t>(max_m_tile) * 4 * score_stride);
            auto* scores   = sb.alloc_typed<float>(static_cast<size_t>(max_m_tile) * score_stride);

            cublasSetStream(cublas, stream);
            const float one = 1.0f, zero = 0.0f;
            const int n_vram_b = std::min(score_stride, vram_blocks);
            const int n_t2_b   = std::max(0, score_stride - vram_blocks);
            for (int m_off = 0; m_off < M; m_off += max_m_tile) {
                const int m_cnt = std::min(max_m_tile, M - m_off);
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_vram_b, m_cnt * 4, 128,
                    &one,
                    idx_pool_l, CUDA_R_16F, 128,
                    idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                    &zero,
                    raw_dots, CUDA_R_32F, score_stride,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (n_t2_b > 0 && t2_idx_l != nullptr) {
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_t2_b, m_cnt * 4, 128,
                        &one,
                        t2_idx_l, CUDA_R_16F, 128,
                        idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                        &zero,
                        raw_dots + n_vram_b, CUDA_R_32F, score_stride,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                dim3 g_red((score_stride + 255) / 256, m_cnt);
                qsa_indexer_relu_sum_mask_kernel<<<g_red, 256, 0, stream>>>(
                    raw_dots, scores, past_len + m_off * query_stride, /*m_off=*/0, m_cnt, score_stride, score_stride, query_stride,
                    d_span_starts, m_off);
                if (photon && photon->probe_blk_excess != nullptr && (m_off + m_cnt) > photon->probe_m_start) {
                    const int pm0 = std::max(0, photon->probe_m_start - m_off);
                    if (m_cnt > pm0 && photon->probe_prefix_blocks > photon->probe_blk_start) {
                        qsa_probe_compressed_subspace_kernel<<<m_cnt - pm0, 256, 0, stream>>>(
                            scores, photon->probe_blk_excess, score_stride, pm0, m_cnt,
                            photon->probe_blk_start, std::min(score_stride, photon->probe_prefix_blocks));
                    }
                }
                qsa_select_top512_blocks_kernel<<<m_cnt, 256, 0, stream>>>(
                    scores, sel_blks + static_cast<size_t>(m_off) * 512, sel_cnts + m_off,
                    past_len + m_off * query_stride, nullptr, m_cnt, score_stride, query_stride,
                    nullptr, 0, 0, d_span_starts, m_off);
            }
        } else {
            auto* scores = sb.alloc_typed<float>(static_cast<size_t>(M) * score_stride);
            if (M <= 8) {
                auto launch_warp_score = [&]<int MF>() {
                    qsa_indexer_score_blocks_warp_kernel<MF><<<64, 256, 0, stream>>>(
                        idx_q_f32, idx_pool_l, scores, past_len, d_past_len, score_stride, vram_blocks, t2_idx_l);
                };
                switch (M) {
                    case 1: launch_warp_score.template operator()<1>(); break;
                    case 2: launch_warp_score.template operator()<2>(); break;
                    case 3: launch_warp_score.template operator()<3>(); break;
                    case 4: launch_warp_score.template operator()<4>(); break;
                    case 5: launch_warp_score.template operator()<5>(); break;
                    case 6: launch_warp_score.template operator()<6>(); break;
                    case 7: launch_warp_score.template operator()<7>(); break;
                    default: launch_warp_score.template operator()<8>(); break;
                }
            } else {
                const int score_ctas = (d_past_len != nullptr) ? 256 : std::max(1, (score_stride + 255) / 256);
                dim3 grid_sc(score_ctas, M);
                qsa_indexer_score_blocks_kernel<<<grid_sc, 256, 0, stream>>>(
                    idx_q_f32, idx_pool_l, scores, past_len, d_past_len, M, score_stride, vram_blocks, t2_idx_l);
            }
            qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
                scores, sel_blks, sel_cnts, past_len, d_past_len, M, score_stride, 1,
                nullptr, 0, 0, nullptr, 0,
                kv.d_exact_blk_mask, kv.d_unexact_blk_hits, kv.d_lazy_max_blk);
        }
    }

    // 4. FlashDecoding GQA INT8 attention + sigmoid gate -> o_proj
    if (M <= 8 && !coarse_8x) {
        if (use_sparse) {
            // 64..128 CTA GQA-8 Shared-KV Split-KV FlashDecoding (8x less KV DRAM + 4x higher SM occupancy!)
            const int S_SPLITS = (M == 1) ? 32 : ((M <= 3) ? 16 : 8);
            const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
            auto* p_max = sb.alloc_typed<float>(n_slots);
            auto* p_sum = sb.alloc_typed<float>(n_slots);
            auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
            qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                q_f32, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks, sel_cnts, p_max, p_sum, p_acc,
                past_len, d_past_len, M, S_SPLITS, true,
                kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l);
            qsa_gqa8_splitkv_merge_gate_wht_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
        } else {
            qsa_gqa_int8_attend_gate_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks, sel_cnts, qsa.o_proj.suh, attn_f16, past_len, d_past_len, M, false,
                kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l);
        }
        launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
    } else {
        if (!use_sparse && d_span_starts == nullptr) {
            // 8-Query-Per-CTA Dense Tensor-Core FlashAttention-2 (8x less KV DRAM/L2 & dequant!)
            qsa_gqa8_dense_fa2_8q_kernel<<<dim3((M + 7) / 8, 2), 256, 0, stream>>>(
                q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                attn_f16, past_len, M, query_stride, kv.max_tokens,
                t2_k_l, t2_v_l, t2_ks_l, t2_vs_l);
        } else {
            // 8-Warp Sparse Tensor-Core FlashAttention-2 (Zero-Smem Q, 32 warps/SM, XOR-swizzled VT!)
            static bool sp_carveout_set = false;
            if (!sp_carveout_set) {
                cudaFuncSetAttribute(qsa_gqa8_int8_attend_prefill_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                sp_carveout_set = true;
            }
            qsa_gqa8_int8_attend_prefill_kernel<<<dim3(M, 2), 256, 0, stream>>>(
                q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse,
                query_stride, kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, d_span_starts);
        }
        launch_exl3_linear(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_select_top512_blocks(
    const float* scores,
    int32_t* sel_blocks,
    int32_t* sel_counts,
    int past_len,
    int M,
    int score_stride,
    cudaStream_t stream
) {
    qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
        scores, sel_blocks, sel_counts, past_len, nullptr, M, score_stride);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
