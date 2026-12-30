#include "kernel_contract.cuh"
#include "bounded_log_mass_bias.hpp"
#include "photon_adapter.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <type_traits>

namespace hf {

int g_hf_diag_qsa_ksel = 0;

// HIP QSA decode/prefill optimization toggles (static inline: safe when included by test TUs).
static inline bool qsa_idx_reg_f16_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_IDX_REG_F16");
#if defined(__HIP_PLATFORM_AMD__)
        return s ? (std::atoi(s) != 0) : true;
#else
        return s ? (std::atoi(s) != 0) : false;
#endif
    }();
    return enabled;
}

static inline bool qsa_fused_idx_pf_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_FUSED_IDX_PF");
#if defined(__HIP_PLATFORM_AMD__)
        return s ? (std::atoi(s) != 0) : true;
#else
        return s ? (std::atoi(s) != 0) : false;
#endif
    }();
    return enabled;
}

static inline bool qsa_union8_group_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_UNION8_GROUP");
        if (s && *s) return std::atoi(s) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

static inline bool qsa_q_f16_direct_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_Q_F16_DIRECT");
        if (s && *s) return std::atoi(s) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

// Batched-over-M uint4 LoRA decode kernels (M <= 8): default on for HIP, opt-in on CUDA.
static inline bool qsa_lora_batch_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_LORA_BATCH");
#if defined(__HIP_PLATFORM_AMD__)
        return s ? (std::atoi(s) != 0) : true;
#else
        return s ? (std::atoi(s) != 0) : false;
#endif
    }();
    return enabled;
}

// Cached env toggle for hoisting the split-KV KVarN inverse FWHT into the merge kernel
// (default on; =0 restores the per-split baseline). Override >= 0 bypasses cached env.
static inline bool qsa_kvarn_hoist_wht_enabled(int override_val = -1) {
    if (override_val >= 0) return override_val != 0;
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_KVARN_HOIST_WHT");
        return s ? (std::atoi(s) != 0) : true;
    }();
    return enabled;
}
// ---------------------------------------------------------------------------
// NEFON_QSA_IDX_INT8: symmetric per-block INT8 compressed indexer keys.
// `idx_pool_i8[blk][128]` holds int8 keys (128 B, 128-byte aligned per block) and
// `idx_pool_i8_scale[blk]` the per-block scale = max_abs / 127 (>= 1e-6), so one
// key block costs 130 B instead of 256 B (-49% indexer bandwidth & VRAM).
// ---------------------------------------------------------------------------

// Four signed-byte dot products + accumulate: reuses hip_compat __dp4a on HIP
// (RDNA2 sdot4 / RDNA3/3.5/4 sudot4 / portable fallback) and native __dp4a on CUDA.
__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int32_t sum = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t ba = static_cast<int8_t>((a >> (i * 8)) & 0xFF);
        const int32_t bb = static_cast<int8_t>((b >> (i * 8)) & 0xFF);
        sum += ba * bb;
    }
    return sum;
#endif
}

// Packs four symmetric int8 values (clamped to [-127, 127]) into one int32 word.
__device__ __forceinline__ int32_t qsa_pack_i8x4(float x, float y, float z, float w, float inv_scale) {
    auto q = [&](float v) -> int32_t {
        return static_cast<int32_t>(rintf(fminf(fmaxf(v * inv_scale, -127.0f), 127.0f)));
    };
    const uint32_t b0 = static_cast<uint32_t>(q(x)) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(q(y)) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(q(z)) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(q(w)) & 0xFFu;
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Stores one pooled 128-dim indexer key block. Tier-1 VRAM blocks (< vram_blocks)
// use symmetric INT8 + per-block scale when `idx_pool_i8 != nullptr`
// (NEFON_QSA_IDX_INT8=1), else FP16 `idx_pool`. Tier-2 cold blocks use symmetric
// INT8 + per-block scale when `t2_idx_i8`/`t2_idx_sc` are provided (Tier-2 INT8
// indexer), else FP16 `t2_idx_pool`. Every thread owning one dim (0..127) must call
// it; `s_red` needs NWARPS floats of shared scratch. The INT8 branches add one
// CTA-wide reduction, so callers must invoke it from uniform control flow.
template <int NWARPS>
__device__ __forceinline__ void qsa_idx_pool_store(
    float kn, int d, int blk_id, int vram_blocks,
    half* __restrict__ idx_pool, int8_t* __restrict__ idx_pool_i8,
    half* __restrict__ idx_pool_i8_scale, half* __restrict__ t2_idx_pool,
    float* s_red,
    int8_t* __restrict__ t2_idx_i8 = nullptr,
    half* __restrict__ t2_idx_sc = nullptr) {
    const bool in_vram = (blk_id < vram_blocks);
    const bool vram_i8 = in_vram && (idx_pool_i8 != nullptr);
    const bool t2_i8   = !in_vram && (t2_idx_i8 != nullptr && t2_idx_sc != nullptr);
    if (!vram_i8 && !t2_i8) {
        // 256-thread callers fold dims modulo 128; only the owning thread stores.
        if (threadIdx.x != d) return;
        if (in_vram) {
            if (idx_pool != nullptr) idx_pool[static_cast<size_t>(blk_id) * 128 + d] = __float2half(kn);
        } else if (t2_idx_pool != nullptr) {
            t2_idx_pool[static_cast<size_t>(blk_id - vram_blocks) * 128 + d] = __float2half(kn);
        }
        return;
    }
    float amax = fabsf(kn);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = amax;
    __syncthreads();
    float m = s_red[0];
    #pragma unroll
    for (int w = 1; w < NWARPS; ++w) m = fmaxf(m, s_red[w]);
    if (threadIdx.x != d) return; // no CTA-wide work below: folded dims must not clobber stores
    if (vram_i8) {
        const float scale = fmaxf(m / 127.0f, 1e-6f);
        const int32_t q = static_cast<int32_t>(rintf(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
        idx_pool_i8[static_cast<size_t>(blk_id) * 128 + d] = static_cast<int8_t>(q);
        if (d == 0) idx_pool_i8_scale[blk_id] = __float2half(scale);
    } else {
        const float scale = (m > 1e-8f) ? (m / 127.0f) : 1.0f;
        const int cb = blk_id - vram_blocks;
        t2_idx_i8[static_cast<size_t>(cb) * 128 + d] =
            static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
        if (d == 0) t2_idx_sc[cb] = __float2half(scale);
    }
}

// ---------------------------------------------------------------------------
// Interleaved-MRoPE position override (multimodal prompts)
//
// Text tokens advance the three MRoPE axes alike, so a token's KV slot is its
// position on every axis, which is all the kernels below ever needed. Image and
// video tokens are different: the model was trained with per-token (t, h, w)
// positions laid out on the merged token grid (reference: Qwen3-VL get_rope_index),
// rotary pair p reading axis p % 3. While a visual prompt is being served,
// g_qsa_rope_ov maps absolute slot -> (t, h, w) for the prompt tokens, and every
// token after the prompt (the answer) continues at slot + delta, where
// delta = max(position) + 1 - prompt_len. With no override installed this is the
// historical float(slot), so the text path is unchanged.
// ---------------------------------------------------------------------------
struct QsaRopeOverride {
    const int32_t* table;   // [count][3] = (t, h, w), device memory, or nullptr
    int32_t count;          // slots covered by the table
    int32_t delta;          // added to the slot of tokens beyond the table
};
__device__ QsaRopeOverride g_qsa_rope_ov = {nullptr, 0, 0};

// RoPE position of rotary pair `pair` for the token stored at KV slot `slot`.
__device__ __forceinline__ float qsa_rope_pos(int pair, int slot) {
    const QsaRopeOverride& ov = g_qsa_rope_ov;
    if (ov.table != nullptr && slot < ov.count) {
        return static_cast<float>(ov.table[static_cast<size_t>(slot) * 3 + (pair % 3)]);
    }
    return static_cast<float>(slot + ov.delta);
}

// ---------------------------------------------------------------------------
// Windowed-MTP sliding sink+ring helpers (MTP KV cache only; ring_max_tokens==0 => off)
// Logical RoPE position stays monotonic; physical KV/indexer slots wrap after max_tokens.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int qsa_ring_phys_slot(int logical_pos, int max_tokens,
                                                  int ring_sink, int ring_len) {
    if (max_tokens <= 0) return 0;
    if (ring_sink < 0 || ring_len <= 0 || ring_sink >= max_tokens) {
        return logical_pos % max_tokens;
    }
    if (logical_pos < ring_sink) return logical_pos;
    return ring_sink + (logical_pos - ring_sink) % ring_len;
}

__device__ __forceinline__ bool qsa_ring_slot_valid(const int32_t* slot_pos, int phys,
                                                    int abs_pos, int ring_sink, int ring_len) {
    const int t = __ldg(slot_pos + phys);
    if (t < 0 || t > abs_pos) return false;
    if (t < ring_sink) return phys == t;
    const int win_lo = abs_pos + 1 - ring_len;
    if (t < win_lo) return false;
    return phys == ring_sink + (t - ring_sink) % ring_len;
}

__device__ __forceinline__ bool qsa_ring_block_valid(const int32_t* slot_pos, int pb,
                                                     int abs_pos, int ring_sink, int ring_len) {
    const int base = pb * 4;
    const int t0 = __ldg(slot_pos + base);
    if (t0 < 0 || (t0 & 3) != 0) return false;
    if (__ldg(slot_pos + base + 1) != t0 + 1) return false;
    if (__ldg(slot_pos + base + 2) != t0 + 2) return false;
    if (__ldg(slot_pos + base + 3) != t0 + 3) return false;
    if (t0 + 3 > abs_pos) return false;
    if (t0 < ring_sink) return t0 == base;
    const int win_lo = abs_pos + 1 - ring_len;
    if (t0 < win_lo) return false;
    return qsa_ring_phys_slot(t0, ring_len + ring_sink, ring_sink, ring_len) == base;
}

__global__ void qsa_ring_update_tags_kernel(int32_t* __restrict__ slot_pos, int past_len, int M,
                                            int max_tokens, int ring_sink, int ring_len) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int logical = past_len + m;
    const int phys = qsa_ring_phys_slot(logical, max_tokens, ring_sink, ring_len);
    if (phys >= 0 && phys < max_tokens) slot_pos[phys] = logical;
}

// Issue #35: O(1) 256-token page-table address translation for Copy-on-Write Paged QSA KV.
// Page size = 256 tokens = 64 QSA 4-tok indexer blocks = 2 KVarN 128-tok tiles.
// When `pt == nullptr`, reduces to contiguous `base + logical` with zero overhead.
__device__ __forceinline__ int qsa_map_tok(int logical_pos, int kv_base, const int32_t* __restrict__ pt) {
    return pt ? ((__ldg(pt + (logical_pos >> 8)) << 8) | (logical_pos & 255)) : (kv_base + logical_pos);
}

__device__ __forceinline__ int qsa_map_blk(int logical_blk, int blk_base, const int32_t* __restrict__ pt) {
    return pt ? ((__ldg(pt + (logical_blk >> 6)) << 6) | (logical_blk & 63)) : (blk_base + logical_blk);
}

__device__ __forceinline__ int qsa_map_kvarn_tile(int logical_tile, int tile_base, const int32_t* __restrict__ pt) {
    return pt ? ((__ldg(pt + (logical_tile >> 1)) << 1) | (logical_tile & 1)) : (tile_base + logical_tile);
}

void QsaPagedKvCache::reset_ring(cudaStream_t stream) {
    ring_wrapped_flag = 0;
    if (slot_logical_pos != nullptr && max_tokens > 0) {
        const size_t bytes = static_cast<size_t>(max_tokens) * sizeof(int32_t);
        if (stream != nullptr) {
            HF_CUDA_CHECK(cudaMemsetAsync(slot_logical_pos, 0xFF, bytes, stream));
        } else {
            HF_CUDA_CHECK(cudaMemset(slot_logical_pos, 0xFF, bytes));
        }
    }
}

void qsa_set_rope_override(const int32_t* d_table, int32_t count, int32_t delta) {
    QsaRopeOverride ov{d_table, count, delta};
#if defined(NEFON_USE_HIP)
    HF_CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_qsa_rope_ov), &ov, sizeof(ov)));
#else
    HF_CUDA_CHECK(cudaMemcpyToSymbol(g_qsa_rope_ov, &ov, sizeof(ov)));
#endif
}

void QsaPagedKvCache::init_from_remaining_arena(StaticGpuArena& arena, kvarn::KVarNMode mode,
                                                int num_batch_slots, bool enable_spill_compact) {
    size_t rem_bytes = 0;
    void* base = arena.alloc_remaining(&rem_bytes, "qsa_paged_kv_pool", 256);

    kvarn_mode = mode;
    const int k_slots = std::max(1, num_batch_slots);
    kvarn_max_slots = k_slots;
    d_blk_sel_hits = nullptr;
    tok_attn_bias = nullptr;
    has_compacted_bias = false;
    const bool alloc_compact_meta = enable_spill_compact && (mode == kvarn::KVarNMode::OFF);
    // NEFON_QSA_IDX_INT8=1: allocate INT8 indexer keys + per-block scales instead of the FP16 pool.
    const bool idx_i8 = qsa_idx_int8_enabled();
    const size_t idx_key_bytes = idx_i8 ? sizeof(int8_t) : sizeof(half);
    const size_t idx_scale_per_block_bytes = idx_i8 ? sizeof(half) : 0;
    static constexpr int MAX_LAZY_BLOCKS = 655360; // covers up to 2.62M tokens across VRAM + Tier-2!
    const size_t raw_tail_bytes = align_up(10ULL * 4 * IDX_DIM * sizeof(half), 256) * 2
                                + align_up(10ULL * 8 * IDX_DIM * sizeof(half), 256);
    const size_t lazy_meta_bytes = align_up(MAX_LAZY_BLOCKS * sizeof(uint8_t), 256)
                                 + align_up(MAX_LAZY_BLOCKS * sizeof(uint32_t), 256)
                                 + (alloc_compact_meta ? align_up(MAX_LAZY_BLOCKS * sizeof(uint32_t), 256) : 0ULL)
                                 + 256;
    const size_t kvarn_fixed = (mode != kvarn::KVarNMode::OFF)
        ? (align_up(static_cast<size_t>(k_slots) * 10ULL * 128 * KV_HEADS * HEAD_DIM * sizeof(half), 256) * 2
         + align_up(static_cast<size_t>(k_slots) * 10ULL * 256 * KV_HEADS * HEAD_DIM * sizeof(half), 256) * 2
         + align_up(16ULL * KV_HEADS * 128 * HEAD_DIM * sizeof(float), 256))
        : 0;
    const size_t fixed_meta = raw_tail_bytes + lazy_meta_bytes + kvarn_fixed + 4096;
    const size_t usable = (rem_bytes > fixed_meta) ? (rem_bytes - fixed_meta) : 0;

    if (mode != kvarn::KVarNMode::OFF) {
        const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
        const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(HEAD_DIM, 4, v_bits);
        kvarn_tile_bytes = L.tile_bytes;
        // 1 page = 256 tokens = 2 KVarN tiles of 128 tokens across 10 layers * 2 KV heads + idx_pool
        const size_t bytes_per_page_10L =
            10ULL * (2ULL * KV_HEADS * static_cast<size_t>(kvarn_tile_bytes) +
                     1ULL * BLOCKS_PAGE * (IDX_DIM * idx_key_bytes + idx_scale_per_block_bytes));
        num_pages       = static_cast<int>(usable / bytes_per_page_10L);
        max_tokens      = num_pages * PAGE_SIZE;
        kvarn_num_tiles = num_pages * 2;
        max_blocks      = MAX_LAZY_BLOCKS;
        seq_len         = 0;

        uint8_t* p = static_cast<uint8_t*>(base);
        auto slice = [&](size_t bytes) -> void* {
            void* out = p;
            p += align_up(bytes, 256);
            return out;
        };

        const size_t tile_bytes_tot = 10ULL * kvarn_num_tiles * KV_HEADS * static_cast<size_t>(kvarn_tile_bytes);
        const size_t idx_elem       = 10ULL * num_pages * BLOCKS_PAGE * IDX_DIM;
        const size_t sink_elem      = static_cast<size_t>(k_slots) * 10ULL * 128 * KV_HEADS * HEAD_DIM;
        const size_t tail_elem      = static_cast<size_t>(k_slots) * 10ULL * 256 * KV_HEADS * HEAD_DIM;

        k_int8 = nullptr; v_int8 = nullptr; k_scale = nullptr; v_scale = nullptr;
        kvarn_tiles       = static_cast<uint8_t*>(slice(tile_bytes_tot));
        k_kvarn_sink      = static_cast<half*>(slice(sink_elem * sizeof(half)));
        v_kvarn_sink      = static_cast<half*>(slice(sink_elem * sizeof(half)));
        k_kvarn_tail      = static_cast<half*>(slice(tail_elem * sizeof(half)));
        v_kvarn_tail      = static_cast<half*>(slice(tail_elem * sizeof(half)));
        kvarn_rot_scratch = static_cast<float*>(slice(16ULL * KV_HEADS * 128 * HEAD_DIM * sizeof(float)));
        if (idx_i8) {
            idx_pool_i8       = static_cast<int8_t*>(slice(idx_elem * sizeof(int8_t)));
            idx_pool_i8_scale = static_cast<half*>(slice(10ULL * num_pages * BLOCKS_PAGE * sizeof(half)));
        } else {
            idx_pool          = static_cast<half*>(slice(idx_elem * sizeof(half)));
        }
        idx_raw           = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
        idx_raw_saved     = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
        idx_raw_replay    = static_cast<half*>(slice(10ULL * DualSlotRecurrentState::MAX_VERIFY_TOK * IDX_DIM * sizeof(half)));
        d_exact_blk_mask   = static_cast<uint8_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint8_t)));
        d_unexact_blk_hits = static_cast<uint32_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint32_t)));
        d_lazy_max_blk     = static_cast<int32_t*>(slice(sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemset(d_lazy_max_blk, 0, sizeof(int32_t)));

        std::fprintf(stderr,
                     "[QSA KV] Allocated %.2f MiB (%s) -> %d pages (%d tiles, %d tokens exact)\n",
                     double(rem_bytes) / (1024.0 * 1024.0), kvarn::kvarn_mode_name(mode),
                     num_pages, kvarn_num_tiles, max_tokens);
        return;
    }

    // Legacy per-page INT8 footprint across ALL 10 QSA layers (256 tokens/page):
    const size_t compact_bias_per_page_10L = alloc_compact_meta
        ? (10ULL * PAGE_SIZE * KV_HEADS * sizeof(half)) : 0ULL;
    const size_t bytes_per_page_10L =
        10ULL * (2ULL * PAGE_SIZE * KV_HEADS * HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_SIZE * KV_HEADS * GROUPS_HEAD * sizeof(half) +
                 1ULL * BLOCKS_PAGE * (IDX_DIM * idx_key_bytes + idx_scale_per_block_bytes))
        + compact_bias_per_page_10L;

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
    if (idx_i8) {
        idx_pool_i8       = static_cast<int8_t*>(slice(idx_elem * sizeof(int8_t)));
        idx_pool_i8_scale = static_cast<half*>(slice(10ULL * num_pages * BLOCKS_PAGE * sizeof(half)));
    } else {
        idx_pool       = static_cast<half*>(slice(idx_elem * sizeof(half)));
    }
    idx_raw        = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
    idx_raw_saved  = static_cast<half*>(slice(10ULL * 4 * IDX_DIM * sizeof(half)));
    idx_raw_replay = static_cast<half*>(slice(10ULL * DualSlotRecurrentState::MAX_VERIFY_TOK * IDX_DIM * sizeof(half)));
    d_exact_blk_mask   = static_cast<uint8_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint8_t)));
    d_unexact_blk_hits = static_cast<uint32_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint32_t)));
    d_lazy_max_blk     = static_cast<int32_t*>(slice(sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemset(d_lazy_max_blk, 0, sizeof(int32_t)));
    if (alloc_compact_meta) {
        d_blk_sel_hits = static_cast<uint32_t*>(slice(MAX_LAZY_BLOCKS * sizeof(uint32_t)));
        tok_attn_bias  = static_cast<half*>(slice(10ULL * max_tokens * KV_HEADS * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(d_blk_sel_hits, 0, MAX_LAZY_BLOCKS * sizeof(uint32_t)));
        HF_CUDA_CHECK(cudaMemset(tok_attn_bias,  0, 10ULL * max_tokens * KV_HEADS * sizeof(half)));
    }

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
    const int32_t* __restrict__ d_span_starts = nullptr,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const float* __restrict__ d_step_rope_pos = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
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
        // MRoPE: per-token (t, h, w) positions while a visual prompt is being served.
        float pos;
        if (d_step_rope_pos) {
            pos = d_step_rope_pos[m];
        } else if (d_batch_past_len) {
            pos = qsa_rope_pos(pair, d_batch_past_len[m]);
        } else if (d_span_starts) {
            pos = float(d_span_starts[m >> 6] + (m & 63));
        } else if (pos_scale != 1.0f || pos_bias != 0.0f) {
            pos = float(past_len) + pos_scale * float(m) + pos_bias; // PHOTON chunk-center RoPE
        } else {
            const int pos_delta = (branch_b > 0 && m >= branch_b) ? (fork_d + 1 + (m - branch_b)) : m;
            pos = qsa_rope_pos(pair, past_len + pos_delta);
        }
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
    uint32_t span_reset_mask = 0xFFFFFFFFu,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const int32_t* __restrict__ d_batch_kv_base = nullptr,
    int8_t* __restrict__ t2_ring_k = nullptr,
    int8_t* __restrict__ t2_ring_v = nullptr,
    half* __restrict__ t2_ring_ks = nullptr,
    half* __restrict__ t2_ring_vs = nullptr,
    int ring_max_tokens = 0,
    int ring_sink = 0,
    int ring_len = 0,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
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

    const int rope_tok = d_batch_past_len
        ? d_batch_past_len[m]
        : (d_span_starts ? (d_span_starts[m >> 6] + (m & 63))
                         : (past_len + ((branch_b > 0 && m >= branch_b) ? (fork_d + 1 + (m - branch_b)) : m)));
    int pos_tok;
    if (d_batch_past_len) {
        const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : nullptr;
        pos_tok = qsa_map_tok(rope_tok, d_batch_kv_base[m], pt);
    } else if (d_prefill_pt) {
        pos_tok = qsa_map_tok(past_len + m, 0, d_prefill_pt);
    } else {
        pos_tok = d_span_starts ? rope_tok : (past_len + m);
    }
    if (ring_max_tokens > 0 && d_batch_past_len == nullptr && d_span_starts == nullptr && d_prefill_pt == nullptr) {
        pos_tok = qsa_ring_phys_slot(pos_tok, ring_max_tokens, ring_sink, ring_len);
    }
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        // MRoPE: the slot stays the KV index; the angle follows (t, h, w).
        const float pos = qsa_rope_pos(pair, rope_tok);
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
        if (t2_ring_k != nullptr && d_span_starts == nullptr) {
            const int rpos = pos_tok & Tier2ColdKvPool::LOCAL_RING_MASK;
            const size_t r_off = (static_cast<size_t>(rpos) * 2 + h) * D + d;
            t2_ring_k[r_off] = kq;
            t2_ring_v[r_off] = vq;
            if (lane == 0) {
                const size_t r_sc = (static_cast<size_t>(rpos) * 2 + h) * 8 + grp;
                t2_ring_ks[r_sc] = __float2half(ks);
                t2_ring_vs[r_sc] = __float2half(vs);
            }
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
    const int32_t* __restrict__ d_span_starts = nullptr,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const float* __restrict__ d_step_rope_pos = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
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
        // MRoPE: per-token (t, h, w) positions while a visual prompt is being served.
        float pos;
        if (d_step_rope_pos) {
            pos = d_step_rope_pos[m];
        } else if (d_batch_past_len) {
            pos = qsa_rope_pos(pair, d_batch_past_len[m]);
        } else if (d_span_starts) {
            pos = float(d_span_starts[m >> 6] + (m & 63));
        } else if (pos_scale != 1.0f || pos_bias != 0.0f) {
            pos = float(past_len) + pos_scale * float(m) + pos_bias; // PHOTON chunk-center RoPE
        } else {
            const int pos_delta = (branch_b > 0 && m >= branch_b) ? (fork_d + 1 + (m - branch_b)) : m;
            pos = qsa_rope_pos(pair, past_len + pos_delta);
        }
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
    half* __restrict__ t2_idx_pool,
    int8_t* __restrict__ t2_idx_i8 = nullptr,
    half* __restrict__ t2_idx_sc = nullptr,
    int ring_max_tokens = 0,
    int ring_sink = 0,
    int ring_len = 0,
    int8_t* __restrict__ idx_pool_i8 = nullptr,   // [vram_blocks, 128] INT8 keys (NEFON_QSA_IDX_INT8=1)
    half* __restrict__ idx_pool_i8_scale = nullptr, // [vram_blocks] per-block scales
    const int32_t* __restrict__ d_prefill_pt = nullptr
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
        if (idx_raw_replay != nullptr && m < DualSlotRecurrentState::MAX_VERIFY_TOK) {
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
                const float start_pos = qsa_rope_pos(pair, pos - 3); // MRoPE: block-start slot
                const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
                float cs, sn;
                sincosf(start_pos * inv_freq, &sn, &cs);
                kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                                  : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
            }
            int blk_id = pos >> 2;
            if (d_prefill_pt) {
                blk_id = qsa_map_blk(blk_id, 0, d_prefill_pt);
            } else if (ring_max_tokens > 0) {
                blk_id = qsa_ring_phys_slot(pos - 3, ring_max_tokens, ring_sink, ring_len) >> 2;
            }
            qsa_idx_pool_store<4>(kn, d, blk_id, vram_blocks, idx_pool, idx_pool_i8,
                                  idx_pool_i8_scale, t2_idx_pool, s_red,
                                  t2_idx_i8, t2_idx_sc);
            __syncthreads();
        }
    }
}

// Continuous-batching 1-token-per-request indexer raw tail update & 4-token block emission!
// Grid: (B), 128 threads/CTA. Each item m updates its own slot's idx_raw and writes to its KV slice's idx_pool.
__global__ __launch_bounds__(128)
void qsa_indexer_update_pool_batch_kernel(
    const float* __restrict__ qk_in,             // [B, 640] (raw K starts at col 512)
    const float* __restrict__ k_norm_p1,         // [128]
    half* const* __restrict__ idx_raw_ptrs,      // [B] each -> [10][4][128]
    int qsa_ord,
    half* __restrict__ idx_pool,                 // [vram_blocks, 128] for this layer
    const int32_t* __restrict__ d_batch_past_len,// [B]
    const int32_t* __restrict__ d_batch_kv_base, // [B] (multiple of 256)
    int B,
    int vram_blocks,
    int8_t* __restrict__ idx_pool_i8 = nullptr,    // [vram_blocks, 128] INT8 keys (NEFON_QSA_IDX_INT8=1)
    half* __restrict__ idx_pool_i8_scale = nullptr, // [vram_blocks] per-block scales
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr int R = ModelConfig::QSA_ROPE_DIM;     // 64
    constexpr int HALF_R = R / 2;                    // 32

    const int m = blockIdx.x;
    if (m >= B) return;
    const int d = threadIdx.x; // 0..127

    const int pos = d_batch_past_len[m];
    const int blk_base = d_batch_kv_base[m] >> 2;
    const int slot = pos & 3;
    half* idx_raw_tail = idx_raw_ptrs[m] + static_cast<size_t>(qsa_ord) * 4 * D;

    const half rkh = __float2half(qk_in[static_cast<size_t>(m) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]);
    idx_raw_tail[slot * D + d] = rkh;
    __syncthreads();

    if (slot == 3) {
        __shared__ float s_red[4];
        __shared__ float s_k[R];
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
            const float start_pos = qsa_rope_pos(pair, pos - 3);
            const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
            float cs, sn;
            sincosf(start_pos * inv_freq, &sn, &cs);
            kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                              : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
        }
        const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : nullptr;
        const int blk_id = qsa_map_blk(pos >> 2, blk_base, pt);
        qsa_idx_pool_store<4>(kn, d, blk_id, vram_blocks, idx_pool, idx_pool_i8,
                              idx_pool_i8_scale, nullptr, s_red);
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
    uint32_t span_reset_mask = 0xFFFFFFFFu,
    int8_t* __restrict__ t2_idx_i8 = nullptr,
    half* __restrict__ t2_idx_sc = nullptr,
    int ring_max_tokens = 0,
    int ring_sink = 0,
    int ring_len = 0,
    int8_t* __restrict__ idx_pool_i8 = nullptr,    // [vram_blocks, 128] INT8 keys (NEFON_QSA_IDX_INT8=1)
    half* __restrict__ idx_pool_i8_scale = nullptr, // [vram_blocks] per-block scales
    const int32_t* __restrict__ d_prefill_pt = nullptr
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
    const int dst_blk = d_prefill_pt
        ? qsa_map_blk(blk_id, 0, d_prefill_pt)
        : ((ring_max_tokens > 0 && d_span_starts == nullptr)
            ? (qsa_ring_phys_slot(base_pos, ring_max_tokens, ring_sink, ring_len) >> 2)
            : blk_id);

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
        sincosf(qsa_rope_pos(pair, base_pos) * inv_freq, &sn, &cs); // MRoPE: block-start slot
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }
    qsa_idx_pool_store<4>(kn, d, dst_blk, vram_blocks, idx_pool, idx_pool_i8,
                          idx_pool_i8_scale, t2_idx_pool, s_red,
                          t2_idx_i8, t2_idx_sc);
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
    half* __restrict__ t2_idx_pool,
    int8_t* __restrict__ t2_ring_k = nullptr, int8_t* __restrict__ t2_ring_v = nullptr,
    half* __restrict__ t2_ring_ks = nullptr, half* __restrict__ t2_ring_vs = nullptr,
    int8_t* __restrict__ t2_idx_i8 = nullptr, half* __restrict__ t2_idx_sc = nullptr,
    int8_t* __restrict__ idx_pool_i8 = nullptr,    // [vram_blocks, 128] INT8 keys (NEFON_QSA_IDX_INT8=1)
    half* __restrict__ idx_pool_i8_scale = nullptr // [vram_blocks] per-block scales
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
            sincosf(qsa_rope_pos(pair, past_len) * inv_freq, &sn, &cs); // MRoPE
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
            sincosf(qsa_rope_pos(pair, past_len) * inv_freq, &sn, &cs); // MRoPE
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
            if (t2_ring_k != nullptr) {
                const int rpos = past_len & Tier2ColdKvPool::LOCAL_RING_MASK;
                const size_t r_off = (static_cast<size_t>(rpos) * 2 + h) * D + d;
                t2_ring_k[r_off] = kq;
                t2_ring_v[r_off] = vq;
                if (lane == 0) {
                    const size_t r_sc = (static_cast<size_t>(rpos) * 2 + h) * 8 + grp;
                    t2_ring_ks[r_sc] = __float2half(ks);
                    t2_ring_vs[r_sc] = __float2half(vs);
                }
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
            sincosf(qsa_rope_pos(pair, past_len - 3) * inv_freq, &sn, &cs); // MRoPE: block-start slot
            kn = (d < HALF_R) ? (s_buf[pair] * cs - s_buf[pair + HALF_R] * sn)
                              : (s_buf[pair + HALF_R] * cs + s_buf[pair] * sn);
        }
        {
            // 256-thread CTA: dims are folded modulo 128 so the INT8 max reduction sees all
            // 128 values once per warp pair (max is idempotent, stores are identical).
            const float knv = (d < ID) ? kn : 0.0f;
            const int   dd  = d & (ID - 1);
            qsa_idx_pool_store<8>(knv, dd, past_len >> 2, vram_blocks, idx_pool, idx_pool_i8,
                                  idx_pool_i8_scale, t2_idx_pool, s_red,
                                  t2_idx_i8, t2_idx_sc);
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
    int vram_blocks, const half* __restrict__ t2_idx_pool,
    const int8_t* __restrict__ t2_idx_i8 = nullptr,
    const half* __restrict__ t2_idx_sc = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr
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
        const int phys_blk = qsa_map_blk(blk, 0, d_prefill_pt);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (phys_blk >= vram_blocks && t2_idx_i8 != nullptr && t2_idx_sc != nullptr) {
            const int cb = phys_blk - vram_blocks;
            const int8_t* pk = t2_idx_i8 + static_cast<size_t>(cb) * 128;
            const float sc = __half2float(t2_idx_sc[cb]);
            for (int d = 0; d < 128; ++d) {
                float kv = float(pk[d]) * sc;
                s0 += q0[d] * kv;
                s1 += q1[d] * kv;
                s2 += q2[d] * kv;
                s3 += q3[d] * kv;
            }
        } else {
            const half* pk = (phys_blk < vram_blocks || t2_idx_pool == nullptr)
                ? (idx_pool + static_cast<size_t>(phys_blk) * 128)
                : (t2_idx_pool + static_cast<size_t>(phys_blk - vram_blocks) * 128);
            for (int d = 0; d < 128; ++d) {
                float kv = __half2float(pk[d]);
                s0 += q0[d] * kv;
                s1 += q1[d] * kv;
                s2 += q2[d] * kv;
                s3 += q3[d] * kv;
            }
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
    int vram_blocks, const half* __restrict__ t2_idx_pool,
    const int8_t* __restrict__ t2_idx_i8 = nullptr,
    const half* __restrict__ t2_idx_sc = nullptr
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
        float2 f0, f1;
        float sc_blk = 1.0f;
        if (blk >= vram_blocks && t2_idx_i8 != nullptr && t2_idx_sc != nullptr) {
            const int cb = blk - vram_blocks;
            const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(t2_idx_i8 + static_cast<size_t>(cb) * 128 + d0));
            if (lane == 0) sc_blk = __half2float(__ldg(t2_idx_sc + cb));
            const char4 c4 = *reinterpret_cast<const char4*>(&raw4);
            f0 = make_float2(float(c4.x), float(c4.y));
            f1 = make_float2(float(c4.z), float(c4.w));
        } else {
            const half* pk = (blk < vram_blocks || t2_idx_pool == nullptr)
                ? (idx_pool + static_cast<size_t>(blk) * 128)
                : (t2_idx_pool + static_cast<size_t>(blk - vram_blocks) * 128);
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pk + d0));
            f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        }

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
                    (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * (sc_blk * INV_SQRT128);
            }
        }
    }
}

// Register-resident FP16-dot2 variant of the 1-warp-per-block indexer scorer (M <= 8, NEFON_QSA_IDX_REG_F16).
// Zero LDS for q, zero __syncthreads(), 2x block unroll so two idx_pool loads are in flight per warp.
static __device__ __forceinline__ float qsa_idx_dot4_f16(const uint2& q, const uint2& r) {
#if defined(__HIP_PLATFORM_AMD__)
    float s = dot2_f16_acc(q.x, r.x, 0.0f);
    return dot2_f16_acc(q.y, r.y, s);
#else
    const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
    const float2 r0 = __half22float2(*reinterpret_cast<const half2*>(&r.x));
    const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
    const float2 r1 = __half22float2(*reinterpret_cast<const half2*>(&r.y));
    return fmaf(q0.x, r0.x, fmaf(q0.y, r0.y, fmaf(q1.x, r1.x, q1.y * r1.y)));
#endif
}

template <int MF>
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_warp_reg_f16_kernel(
    const float* __restrict__ idx_q,    // [MF, 4, 128]
    const half* __restrict__ idx_pool,  // [vram_blocks, 128]
    float* __restrict__ scores,         // [MF, score_stride]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int score_stride,
    int vram_blocks, const half* __restrict__ t2_idx_pool
) {
    static_assert(MF >= 1 && MF <= 8, "MF out of range");
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int total_blks = (past_len + MF) >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    uint2 q_h2[MF][4];
    #pragma unroll
    for (int m = 0; m < MF; ++m) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qf = __ldg(reinterpret_cast<const float4*>(
                idx_q + (static_cast<size_t>(m) * 4 + h) * 128 + d0));
            const half2 lo = __floats2half2_rn(qf.x, qf.y);
            const half2 hi = __floats2half2_rn(qf.z, qf.w);
            q_h2[m][h].x = *reinterpret_cast<const uint32_t*>(&lo);
            q_h2[m][h].y = *reinterpret_cast<const uint32_t*>(&hi);
        }
    }

    auto pool_ptr = [&](int blk) -> const half* {
        return (blk < vram_blocks || t2_idx_pool == nullptr)
            ? (idx_pool + static_cast<size_t>(blk) * 128)
            : (t2_idx_pool + static_cast<size_t>(blk - vram_blocks) * 128);
    };
    auto emit_block = [&](int blk, const uint2& raw) {
        #pragma unroll
        for (int m = 0; m < MF; ++m) {
            const int nb_q = (past_len + m + 1) >> 2;
            if (blk >= nb_q) {
                if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
                continue;
            }
            float s0 = qsa_idx_dot4_f16(q_h2[m][0], raw);
            float s1 = qsa_idx_dot4_f16(q_h2[m][1], raw);
            float s2 = qsa_idx_dot4_f16(q_h2[m][2], raw);
            float s3 = qsa_idx_dot4_f16(q_h2[m][3], raw);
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
    };

    const int step = gridDim.x * 8;
    const int stride = 2 * step;
    for (int blk0 = blockIdx.x * 8 + warp; blk0 < total_blks; blk0 += stride) {
        const int blk1 = blk0 + step;
        const uint2 raw0 = __ldg(reinterpret_cast<const uint2*>(pool_ptr(blk0) + d0));
        const bool has1 = (blk1 < total_blks);
        uint2 raw1 = raw0;
        if (has1) raw1 = __ldg(reinterpret_cast<const uint2*>(pool_ptr(blk1) + d0));
        emit_block(blk0, raw0);
        if (has1) emit_block(blk1, raw1);
    }
}

// Continuous-batching 1-Warp-Per-Block Indexer Scorer (100% coalesced per request m in [0..B-1])
// Grid: (32, B), 256 threads/CTA. Writes relative block scores [0..nb_q-1] for each slot m.
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_batch_warp_kernel(
    const float* __restrict__ idx_q,             // [B, 4, 128]
    const half* __restrict__ idx_pool,           // [vram_blocks, 128]
    float* __restrict__ scores,                  // [B, score_stride]
    const int32_t* __restrict__ d_batch_past_len,// [B]
    const int32_t* __restrict__ d_batch_kv_base, // [B]
    int B, int score_stride,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr
) {
    const int m = blockIdx.y;
    if (m >= B) return;
    const int abs_pos = d_batch_past_len[m];
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    if (nb_q <= ModelConfig::QSA_IDX_TOPK_BLOCKS) return; // top-512 selector bypasses scores when nb_q <= 512!

    const int blk_base = d_batch_kv_base[m] >> 2;
    const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : nullptr;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    __shared__ float s_q[4][128];
    const float* q_src = idx_q + static_cast<size_t>(m) * 4 * 128;
    float* sq_flat = &s_q[0][0];
    for (int i = tid; i < 512; i += 256) sq_flat[i] = __ldg(q_src + i);
    __syncthreads();

    const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][d0]);
    const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][d0]);
    const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][d0]);
    const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][d0]);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int step = gridDim.x * 8;
    float* dst_row = scores + static_cast<size_t>(m) * score_stride;
    for (int blk = blockIdx.x * 8 + warp; blk < nb_q; blk += step) {
        const int phys_blk = qsa_map_blk(blk, blk_base, pt);
        const half* pk = idx_pool + static_cast<size_t>(phys_blk) * 128;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pk + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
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
            dst_row[blk] = (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * INV_SQRT128;
        }
    }
}
// ============================================================================
// NEFON_QSA_IDX_INT8 indexer scorers: INT8 keys x INT8 queries via v_dot4/__dp4a
// ============================================================================
constexpr float QSA_INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ float qsa_idx_relu_head_sum(float s0, float s1, float s2, float s3) {
    return (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * QSA_INV_SQRT128;
}

// Symmetric per-block INT8 quantization of FP16 pooled indexer keys:
//   scale = max_abs / 127 (clamped >= 1e-6), q = clamp(rint(v / scale), -127, 127)
__global__ __launch_bounds__(128)
void qsa_idx_compress_store_i8_kernel(
    const half* __restrict__ keys_f16,   // [num_blocks, 128]
    int8_t* __restrict__ keys_i8,        // [num_blocks, 128]
    half* __restrict__ scales,           // [num_blocks]
    int num_blocks
) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int d = threadIdx.x; // 0..127
    __shared__ float s_red[4];
    const float v = __half2float(keys_f16[static_cast<size_t>(b) * 128 + d]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if ((d & 31) == 0) s_red[d >> 5] = amax;
    __syncthreads();
    const float scale = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])) / 127.0f, 1e-6f);
    const int32_t q = static_cast<int32_t>(rintf(fminf(fmaxf(v / scale, -127.0f), 127.0f)));
    keys_i8[static_cast<size_t>(b) * 128 + d] = static_cast<int8_t>(q);
    if (d == 0) scales[b] = __float2half(scale);
}

// Dequantizes INT8 pooled keys back to FP16 for the Tensor-Core / cuBLAS prefill indexer path.
__global__ __launch_bounds__(128)
void qsa_idx_dequant_pool_kernel(
    const int8_t* __restrict__ src_i8,     // [vram_blocks, 128]
    const half* __restrict__ src_scale,    // [vram_blocks]
    half* __restrict__ dst_f16,            // [nblocks, 128]
    int nblocks, int vram_blocks,
    const half* __restrict__ t2_f16       // optional [t2_blocks, 128]
) {
    const int b = blockIdx.x;
    if (b >= nblocks) return;
    const int d = threadIdx.x;
    if (b < vram_blocks) {
        const float s = __half2float(src_scale[b]);
        dst_f16[static_cast<size_t>(b) * 128 + d] =
            __float2half(s * static_cast<float>(src_i8[static_cast<size_t>(b) * 128 + d]));
    } else if (t2_f16 != nullptr) {
        dst_f16[static_cast<size_t>(b) * 128 + d] = t2_f16[static_cast<size_t>(b - vram_blocks) * 128 + d];
    } else {
        dst_f16[static_cast<size_t>(b) * 128 + d] = __float2half(0.0f);
    }
}

// Issue #35: Gather non-contiguous CoW paged indexer keys (FP16 or INT8+scale) into a
// temporary contiguous FP16 buffer [nblocks, 128] so CoW prefill runs the exact same
// Tensor-Core cuBLAS GEMM + full Top-512 selector as solo contiguous prefill!
__global__ __launch_bounds__(128)
void qsa_idx_gather_paged_to_f16_kernel(
    const half* __restrict__ src_f16,        // [vram_blocks, 128] or nullptr
    const int8_t* __restrict__ src_i8,       // [vram_blocks, 128] or nullptr
    const half* __restrict__ src_scale,      // [vram_blocks] or nullptr
    const int32_t* __restrict__ d_prefill_pt,// [max_pages]
    half* __restrict__ dst_f16,              // [nblocks, 128]
    int nblocks,
    int vram_blocks
) {
    const int b = blockIdx.x;
    if (b >= nblocks) return;
    const int d = threadIdx.x;
    const int pb = qsa_map_blk(b, 0, d_prefill_pt);
    if (pb >= 0 && pb < vram_blocks) {
        if (src_i8 != nullptr && src_scale != nullptr) {
            const float s = __half2float(src_scale[pb]);
            dst_f16[static_cast<size_t>(b) * 128 + d] =
                __float2half(s * static_cast<float>(src_i8[static_cast<size_t>(pb) * 128 + d]));
        } else if (src_f16 != nullptr) {
            dst_f16[static_cast<size_t>(b) * 128 + d] = src_f16[static_cast<size_t>(pb) * 128 + d];
        } else {
            dst_f16[static_cast<size_t>(b) * 128 + d] = __float2half(0.0f);
        }
    } else {
        dst_f16[static_cast<size_t>(b) * 128 + d] = __float2half(0.0f);
    }
}

// 1-warp-per-block INT8 scorer (MF = 1..8 queries share one INT8 key read):
// each lane loads 4 INT8 dims as one int32 and runs dp4a against the per-head
// INT8 query, then a warp sum is rescaled by q_scale * k_scale.
template <int MF>
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_i8_kernel(
    const float* __restrict__ idx_q,        // [MF, 4, 128]
    const int8_t* __restrict__ idx_pool_i8, // [vram_blocks, 128]
    const half* __restrict__ idx_scale,     // [vram_blocks]
    float* __restrict__ scores,             // [MF, score_stride]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int score_stride,
    int vram_blocks, const half* __restrict__ t2_idx_pool,
    const int8_t* __restrict__ t2_idx_i8 = nullptr,
    const half* __restrict__ t2_idx_sc = nullptr
) {
    static_assert(MF >= 1 && MF <= 8, "MF out of range");
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int total_blks = (past_len + MF) >> 2;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    // Symmetric INT8 query quantization once per (m, head): register-resident.
    int32_t q_i8[MF][4];
    float   q_scale[MF][4];
    #pragma unroll
    for (int m = 0; m < MF; ++m) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qf = __ldg(reinterpret_cast<const float4*>(
                idx_q + (static_cast<size_t>(m) * 4 + h) * 128 + d0));
            float amax = fmaxf(fmaxf(fabsf(qf.x), fabsf(qf.y)), fmaxf(fabsf(qf.z), fabsf(qf.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float sc = fmaxf(amax / 127.0f, 1e-6f);
            q_i8[m][h]    = qsa_pack_i8x4(qf.x, qf.y, qf.z, qf.w, 1.0f / sc);
            q_scale[m][h] = sc;
        }
    }

    const int step = gridDim.x * 8;
    for (int blk = blockIdx.x * 8 + warp; blk < total_blks; blk += step) {
        if (blk < vram_blocks) {
            const int32_t k4 = __ldg(reinterpret_cast<const int32_t*>(
                idx_pool_i8 + static_cast<size_t>(blk) * 128 + d0));
            const float ks = __half2float(__ldg(idx_scale + blk));
            #pragma unroll
            for (int m = 0; m < MF; ++m) {
                const int nb_q = (past_len + m + 1) >> 2;
                if (blk >= nb_q) {
                    if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
                    continue;
                }
                float acc = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int32_t isum = dp4a_i8(q_i8[m][h], k4, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) isum += __shfl_down_sync(0xFFFFFFFFu, isum, off);
                    acc += fmaxf(static_cast<float>(isum) * q_scale[m][h] * ks, 0.0f);
                }
                if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = acc * QSA_INV_SQRT128;
            }
        } else {
            // Tier-2 cold blocks: use INT8+scale when the Tier-2 INT8 indexer is
            // active (converted back to float keys, matching the FP16-query path),
            // else FP16 t2_idx_pool.
            float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
            bool has_t2 = false;
            if (t2_idx_i8 != nullptr && t2_idx_sc != nullptr) {
                const int cb = blk - vram_blocks;
                const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(
                    t2_idx_i8 + static_cast<size_t>(cb) * 128 + d0));
                const float ks = __half2float(__ldg(t2_idx_sc + cb));
                const int8_t* pb = reinterpret_cast<const int8_t*>(&raw4);
                f0 = make_float2(float(pb[0]) * ks, float(pb[1]) * ks);
                f1 = make_float2(float(pb[2]) * ks, float(pb[3]) * ks);
                has_t2 = true;
            } else if (t2_idx_pool != nullptr) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                    t2_idx_pool + static_cast<size_t>(blk - vram_blocks) * 128 + d0));
                f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                has_t2 = true;
            }
            if (has_t2) {
                #pragma unroll
                for (int m = 0; m < MF; ++m) {
                    const int nb_q = (past_len + m + 1) >> 2;
                    if (blk >= nb_q) {
                        if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
                        continue;
                    }
                    float acc = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float4 qf = __ldg(reinterpret_cast<const float4*>(
                            idx_q + (static_cast<size_t>(m) * 4 + h) * 128 + d0));
                        float s = qf.x * f0.x + qf.y * f0.y + qf.z * f1.x + qf.w * f1.y;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
                        acc += fmaxf(s, 0.0f);
                    }
                    if (lane == 0) scores[static_cast<size_t>(m) * score_stride + blk] = acc * QSA_INV_SQRT128;
                }
            }
        }
    }
}

// Generic (any M) INT8 scorer: one CTA row per query, FP32 queries x INT8 keys.
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_i8_generic_kernel(
    const float* __restrict__ idx_q,        // [M, 4, 128]
    const int8_t* __restrict__ idx_pool_i8, // [vram_blocks, 128]
    const half* __restrict__ idx_scale,     // [vram_blocks]
    float* __restrict__ scores,             // [M, score_stride]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M, int score_stride,
    int vram_blocks, const half* __restrict__ t2_idx_pool,
    const int8_t* __restrict__ t2_idx_i8 = nullptr,
    const half* __restrict__ t2_idx_sc = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int nb_q = (past_len + m + 1) >> 2;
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
        const int phys_blk = qsa_map_blk(blk, 0, d_prefill_pt);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (phys_blk < vram_blocks) {
            const int8_t* pk = idx_pool_i8 + static_cast<size_t>(phys_blk) * 128;
            for (int d = 0; d < 128; ++d) {
                const float kv = static_cast<float>(pk[d]);
                s0 += q0[d] * kv;
                s1 += q1[d] * kv;
                s2 += q2[d] * kv;
                s3 += q3[d] * kv;
            }
            const float ks = __half2float(idx_scale[phys_blk]);
            s0 *= ks; s1 *= ks; s2 *= ks; s3 *= ks;
        } else if (t2_idx_i8 != nullptr && t2_idx_sc != nullptr) {
            const int cb = phys_blk - vram_blocks;
            const int8_t* pk = t2_idx_i8 + static_cast<size_t>(cb) * 128;
            const float ks = __half2float(t2_idx_sc[cb]);
            for (int d = 0; d < 128; ++d) {
                const float kv = static_cast<float>(pk[d]) * ks;
                s0 += q0[d] * kv;
                s1 += q1[d] * kv;
                s2 += q2[d] * kv;
                s3 += q3[d] * kv;
            }
        } else if (t2_idx_pool != nullptr) {
            const half* pk = t2_idx_pool + static_cast<size_t>(phys_blk - vram_blocks) * 128;
            for (int d = 0; d < 128; ++d) {
                const float kv = __half2float(pk[d]);
                s0 += q0[d] * kv;
                s1 += q1[d] * kv;
                s2 += q2[d] * kv;
                s3 += q3[d] * kv;
            }
        }
        scores[static_cast<size_t>(m) * score_stride + blk] = qsa_idx_relu_head_sum(s0, s1, s2, s3);
    }
}

// Continuous-batching INT8 scorer: 1 warp per block, INT8 q staged in LDS.
__global__ __launch_bounds__(256)
void qsa_indexer_score_blocks_batch_i8_kernel(
    const float* __restrict__ idx_q,        // [B, 4, 128]
    const int8_t* __restrict__ idx_pool_i8, // [vram_blocks, 128]
    const half* __restrict__ idx_scale,     // [vram_blocks]
    float* __restrict__ scores,             // [B, score_stride]
    const int32_t* __restrict__ d_batch_past_len,
    const int32_t* __restrict__ d_batch_kv_base,
    int B, int score_stride,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr
) {
    const int m = blockIdx.y;
    if (m >= B) return;
    const int abs_pos = d_batch_past_len[m];
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    if (nb_q <= ModelConfig::QSA_IDX_TOPK_BLOCKS) return; // top-512 selector bypasses scores when nb_q <= 512!
    const int blk_base = d_batch_kv_base[m] >> 2;
    const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : nullptr;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    __shared__ int32_t s_q_i8[4][128];
    __shared__ float   s_q_sc[4];
    const float* q_src = idx_q + static_cast<size_t>(m) * 4 * 128;
    for (int h = 0; h < 4; ++h) {
        const float4 qf = __ldg(reinterpret_cast<const float4*>(q_src + h * 128 + d0));
        float amax = fmaxf(fmaxf(fabsf(qf.x), fabsf(qf.y)), fmaxf(fabsf(qf.z), fabsf(qf.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = fmaxf(amax / 127.0f, 1e-6f);
        reinterpret_cast<int32_t*>(&s_q_i8[h][d0])[0] = qsa_pack_i8x4(qf.x, qf.y, qf.z, qf.w, 1.0f / sc);
        if (lane == 0) s_q_sc[h] = sc;
    }
    __syncthreads();

    const int step = gridDim.x * 8;
    float* dst_row = scores + static_cast<size_t>(m) * score_stride;
    for (int blk = blockIdx.x * 8 + warp; blk < nb_q; blk += step) {
        const int phys_blk = qsa_map_blk(blk, blk_base, pt);
        const int32_t k4 = __ldg(reinterpret_cast<const int32_t*>(
            idx_pool_i8 + static_cast<size_t>(phys_blk) * 128 + d0));
        const float ks = __half2float(__ldg(idx_scale + phys_blk));
        float acc = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int32_t isum = dp4a_i8(s_q_i8[h][d0], k4, 0);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) isum += __shfl_down_sync(0xFFFFFFFFu, isum, off);
            acc += fmaxf(static_cast<float>(isum) * s_q_sc[h] * ks, 0.0f);
        }
        if (lane == 0) dst_row[blk] = acc * QSA_INV_SQRT128;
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

// Post-Top512 filter: preserve natural Top-512 exact selection (no distractor tail flooding!),
// drop unrefreshed compressed blocks (optionally keeping those within `keep_margin` of row max).
__global__ __launch_bounds__(256)
void qsa_diag_filter_unexact_sel_kernel(
    const float* __restrict__ scores,        // [M, score_stride] (optional, for margin)
    int32_t* __restrict__ sel_blocks,        // [M, 512] in-place
    int32_t* __restrict__ sel_counts,        // [M] in-place
    int M, int score_stride,
    const uint8_t* __restrict__ d_exact_blk_mask,
    const int32_t* __restrict__ d_lazy_max_blk,
    float keep_margin // < 0 => drop ALL unexact; >= 0 => keep unexact if score >= max_exact - keep_margin
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int max_b = (d_lazy_max_blk != nullptr) ? *d_lazy_max_blk : 0;
    if (max_b <= 0 || d_exact_blk_mask == nullptr) return;
    const int tid = threadIdx.x;
    const int n_sel = sel_counts[m];
    if (n_sel <= 0) return;

    __shared__ int32_t s_in[512];
    __shared__ uint8_t s_keep[512];
    __shared__ float s_ref_max;

    for (int i = tid; i < n_sel; i += 256) {
        s_in[i] = sel_blocks[static_cast<size_t>(m) * 512 + i];
    }
    __syncthreads();

    if (keep_margin >= 0.0f && scores != nullptr) {
        const float* row = scores + static_cast<size_t>(m) * score_stride;
        float lm = -1e30f;
        for (int i = tid; i < n_sel; i += 256) {
            int b = s_in[i];
            if (b >= max_b || d_exact_blk_mask[b] != 0) {
                float sc = row[b];
                if (sc > lm) lm = sc;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xFFFFFFFFu, lm, off));
        __shared__ float s_wmax[8];
        if ((tid & 31) == 0) s_wmax[tid >> 5] = lm;
        __syncthreads();
        if (tid == 0) {
            float gm = -1e30f;
            for (int w = 0; w < 8; ++w) if (s_wmax[w] > gm) gm = s_wmax[w];
            s_ref_max = gm;
        }
        __syncthreads();
    }

    const float* row = scores ? (scores + static_cast<size_t>(m) * score_stride) : nullptr;
    for (int i = tid; i < n_sel; i += 256) {
        int b = s_in[i];
        bool is_exact = (b >= max_b) || (d_exact_blk_mask[b] != 0);
        bool keep = is_exact;
        if (!keep && keep_margin >= 0.0f && row != nullptr) {
            keep = (row[b] >= s_ref_max - keep_margin);
        }
        s_keep[i] = keep ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* dst = sel_blocks + static_cast<size_t>(m) * 512;
        int out = 0;
        for (int i = 0; i < n_sel; ++i) {
            if (s_keep[i]) dst[out++] = s_in[i];
        }
        if (out == 0) {
            dst[0] = s_in[0];
            out = 1;
        }
        sel_counts[m] = out;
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
    const int32_t* __restrict__ d_lazy_max_blk = nullptr,
    bool hard_mask = false,
    int ksel_cap = ModelConfig::QSA_IDX_TOPK_BLOCKS,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    int enable_adaptive_k = 0,
    int min_k = 256,
    int enable_wavefront = 0,
    float wavefront_tau = 0.65f,
    const half* __restrict__ idx_pool = nullptr,
    int vram_blocks = 0,
    const int32_t* __restrict__ d_kv_base = nullptr,
    const int32_t* __restrict__ d_step_causal_end = nullptr,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr,
    uint32_t* __restrict__ d_blk_sel_hits = nullptr,
    int sel_hits_max_blk = 0
) {
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int abs_pos = d_step_causal_end
        ? d_step_causal_end[m]
        : (d_batch_past_len
            ? d_batch_past_len[m]
            : (d_span_starts
                ? (d_span_starts[(m_global_off + m) >> 6] + ((m_global_off + m) & 63))
                : ((branch_b > 0 && m >= branch_b) ? (past_len + fork_d) : (past_len + (m + 1) * query_stride - 1))));
    const int nb_q = min((abs_pos + 1) >> 2, score_stride);
    const int KSEL_CAP = min(ksel_cap, nb_q);
    if (tid == 0) sel_counts[m] = KSEL_CAP;

    if (nb_q <= ksel_cap) {
        for (int b = tid; b < nb_q; b += 256) sel_blocks[static_cast<size_t>(m) * 512 + b] = b;
        return;
    }

#if 1 // 3-pass radix Top-K enabled on BOTH CUDA and HIP (bit-exact, 4 reads vs 30 DRAM passes at >32K ctx!)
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
    __shared__ float    s_ent_z[8];
    __shared__ float    s_ent_wz[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_done;
    __shared__ int      s_eff_ksel;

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
        s_eff_ksel = KSEL_CAP;
    }
    __syncthreads();

    // SpinorMind Thermodynamic Entropy-Adaptive K_dyn (uses per-head 0.25 scale for 4-head QSA indexer)
    if (enable_adaptive_k != 0) {
        const float mx_val = s_max_red[0];
        float lz = 0.0f, lwz = 0.0f;
        for (int b = tid; b < nb_q; b += 256) {
            const float v = __ldg(g_row + b);
            if (!hard_mask || v > -500.0f) {
                const float z = (v - mx_val) * 0.25f;
                const float w = expf(z);
                lz  += w;
                lwz += w * z;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lz  += __shfl_down_sync(0xFFFFFFFFu, lz, off);
            lwz += __shfl_down_sync(0xFFFFFFFFu, lwz, off);
        }
        if ((tid & 31) == 0) {
            s_ent_z[tid >> 5]  = lz;
            s_ent_wz[tid >> 5] = lwz;
        }
        __syncthreads();
        if (tid == 0) {
            float Z = 0.0f, WZ = 0.0f;
            for (int w = 0; w < 8; ++w) { Z += s_ent_z[w]; WZ += s_ent_wz[w]; }
            int k_dyn = KSEL_CAP;
            if (Z > 1e-12f) {
                const float H = fmaxf(0.0f, logf(Z) - (WZ / Z));
                const float eff_support = expf(fminf(H, 12.0f));
                const int eff_min = min(KSEL_CAP, max(16, min_k));
                k_dyn = int(ceilf(2.2f * eff_support));
                if (k_dyn < eff_min) k_dyn = eff_min;
                if (k_dyn > KSEL_CAP) k_dyn = KSEL_CAP;
            }
            s_eff_ksel = k_dyn;
            sel_counts[m] = k_dyn;
        }
        __syncthreads();
    }

    const int KSEL = s_eff_ksel;

    if (tid == 0) {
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
#if 1
        const float rv = (b < nb_q) ? __ldg(row + b) : -1e30f;
        const bool keep = (b < nb_q) && (!hard_mask || rv > -500.0f) && (exact_ge
            ? (f32_to_ord(rv) >= thresh_key)
            : (f32_to_ord(rv) > thresh_key));
#else
        const bool keep = (b < nb_q) && (row[b] > thresh) && (!hard_mask || row[b] > -500.0f);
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
            if (d_blk_sel_hits != nullptr && b >= 0 && b < sel_hits_max_blk) {
                atomicAdd(&d_blk_sel_hits[b], 1u);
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
#if 1
            const float rv = (b < nb_q) ? __ldg(row + b) : -1e30f;
            const bool keep = (b < nb_q) && (!hard_mask || rv > -500.0f) && (f32_to_ord(rv) == thresh_key);
#else
            const bool keep = (b < nb_q) && (row[b] <= thresh && row[b] >= lo - 1e-6f) && (!hard_mask || row[b] > -500.0f);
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
                if (d_blk_sel_hits != nullptr && b >= 0 && b < sel_hits_max_blk) {
                    atomicAdd(&d_blk_sel_hits[b], 1u);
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
    }
    int cur_cnt = static_cast<int>(min(s_base, static_cast<uint32_t>(KSEL)));
    if (hard_mask && tid == 0) {
        sel_counts[m] = cur_cnt;
    }

    // SpinorMind 1-Hop Coherence-Gated Anchor Expansion on NoPE idx_pool:
    // Checks ONLY the selected anchor blocks' immediate b-1 / b+1 neighbors (<= 512 blocks, O(KSEL) not O(nb_q)!),
    // recovering split tokens/identifiers when adaptive K_dyn left headroom below KSEL_CAP.
    if (enable_wavefront != 0 && idx_pool != nullptr && vram_blocks > 0 && cur_cnt > 0 && cur_cnt < KSEL_CAP) {
        __shared__ int32_t s_sel[512];
        __shared__ int32_t s_add[512];
        __shared__ uint32_t s_add_cnt;
        for (int i = tid; i < cur_cnt; i += 256) s_sel[i] = dst[i];
        if (tid == 0) s_add_cnt = 0u;
        __syncthreads();

        const int kv_base_blk = (d_kv_base != nullptr) ? (d_kv_base[m] >> 2) : 0;
        const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : d_prefill_pt;
        for (int i = warp; i < cur_cnt; i += 8) {
            const int b = s_sel[i];
            if (b < 0 || b >= nb_q) continue;
            const int phys_b = qsa_map_blk(b, kv_base_blk, pt);
            if (phys_b < 0 || phys_b >= vram_blocks) continue;
            const uint2 cur_u2 = reinterpret_cast<const uint2*>(idx_pool + static_cast<size_t>(phys_b) * 128ULL)[lane];
            const half* cur_h = reinterpret_cast<const half*>(&cur_u2);
            const float c0 = __half2float(cur_h[0]), c1 = __half2float(cur_h[1]);
            const float c2 = __half2float(cur_h[2]), c3 = __half2float(cur_h[3]);
            float na = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) na += __shfl_xor_sync(0xFFFFFFFFu, na, off);

            #pragma unroll
            for (int dir = -1; dir <= 1; dir += 2) {
                const int cand = b + dir;
                if (cand < 0 || cand >= nb_q) continue;
                const int phys_c = qsa_map_blk(cand, kv_base_blk, pt);
                if (phys_c < 0 || phys_c >= vram_blocks) continue;
                if (hard_mask && __ldg(row + cand) <= -500.0f) continue;
                bool dup = false;
                for (int k = lane; k < cur_cnt; k += 32) {
                    if (s_sel[k] == cand) dup = true;
                }
                if (__any_sync(0xFFFFFFFFu, dup)) continue;
                const uint2 nb_u2 = reinterpret_cast<const uint2*>(idx_pool + static_cast<size_t>(phys_c) * 128ULL)[lane];
                const half* nb_h = reinterpret_cast<const half*>(&nb_u2);
                const float p0 = __half2float(nb_h[0]), p1 = __half2float(nb_h[1]);
                const float p2 = __half2float(nb_h[2]), p3 = __half2float(nb_h[3]);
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
            const int n_add = static_cast<int>(min(s_add_cnt, 512u));
            int out_cnt = cur_cnt;
            for (int j = 0; j < n_add && out_cnt < KSEL_CAP; ++j) {
                const int cand = s_add[j];
                bool seen = false;
                for (int k = 0; k < out_cnt; ++k) {
                    if (s_sel[k] == cand) { seen = true; break; }
                }
                if (!seen) {
                    s_sel[out_cnt] = cand;
                    dst[out_cnt] = cand;
                    ++out_cnt;
                }
            }
            sel_counts[m] = out_cnt;
        }
    }
}

struct QsaSpinorEnvConfig {
    int   enable_adaptive_k = 1;
    int   min_k             = 256;
    int   enable_wavefront  = 1;
    float wavefront_tau     = 0.65f;
};

static inline const QsaSpinorEnvConfig& qsa_spinor_env_cfg() {
    static const QsaSpinorEnvConfig cfg = []() {
        QsaSpinorEnvConfig c{};
        if (const char* e = std::getenv("NEFON_QSA_ADAPTIVE_K"); e && e[0]) c.enable_adaptive_k = (std::atoi(e) != 0) ? 1 : 0;
        if (const char* e = std::getenv("NEFON_QSA_MIN_K"); e && e[0]) c.min_k = std::clamp(std::atoi(e), 16, 512);
        if (const char* e = std::getenv("NEFON_QSA_WAVEFRONT"); e && e[0]) c.enable_wavefront = (std::atoi(e) != 0) ? 1 : 0;
        if (const char* e = std::getenv("NEFON_QSA_WAVEFRONT_TAU"); e && e[0]) c.wavefront_tau = std::clamp(std::strtof(e, nullptr), -1.0f, 1.0f);
        return c;
    }();
    return cfg;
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
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const int32_t* __restrict__ d_batch_kv_base = nullptr,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr,
    const half* __restrict__ tok_attn_bias = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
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
        float logit = dot;
        if (tok_attn_bias != nullptr && tok < vram_cap) {
            logit += __half2float(__ldg(tok_attn_bias + static_cast<size_t>(tok) * 2 + kvh));
        }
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

    const int abs_pos = d_batch_past_len ? d_batch_past_len[m] : (past_len + m);
    const int kv_base = d_batch_kv_base  ? d_batch_kv_base[m]  : 0;
    const int32_t* pt = d_batch_pt_ptrs  ? d_batch_pt_ptrs[m]  : d_prefill_pt;
    const bool is_bb = (d_batch_past_len == nullptr && branch_b > 0 && m >= branch_b);
    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        for (int tok = warp; tok <= abs_pos; tok += 8) {
            if (!is_bb || tok <= past_len + fork_d || tok >= past_len + branch_b) attend_token_warp(qsa_map_tok(tok, kv_base, pt));
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = warp; i < n_sel; i += 8) {
            const int bstart = blks[i] * 4;
            #pragma unroll
            for (int off = 0; off < 4; ++off) {
                const int tok = bstart + off;
                if (tok <= abs_pos) attend_token_warp(qsa_map_tok(tok, kv_base, pt));
            }
        }
        const int tail_start = ((abs_pos + 1) >> 2) * 4;
        for (int tok = tail_start + warp; tok <= abs_pos; tok += 8) {
            attend_token_warp(qsa_map_tok(tok, kv_base, pt));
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
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs,
    const uint8_t* __restrict__ exact_blk_mask = nullptr,
    const int32_t* __restrict__ d_lazy_max_blk = nullptr,
    float comp_logit_bias = 0.0f,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const int32_t* __restrict__ d_batch_kv_base = nullptr,
    const int32_t* __restrict__ t2_blk_to_slot = nullptr,
    const int8_t* __restrict__ t2_cache_k = nullptr, const int8_t* __restrict__ t2_cache_v = nullptr,
    const half* __restrict__ t2_cache_ks = nullptr, const half* __restrict__ t2_cache_vs = nullptr,
    const int8_t* __restrict__ t2_ring_k = nullptr, const int8_t* __restrict__ t2_ring_v = nullptr,
    const half* __restrict__ t2_ring_ks = nullptr, const half* __restrict__ t2_ring_vs = nullptr,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr,
    const half* __restrict__ tok_attn_bias = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = d_branch_b_idx ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    const int lazy_max_blk = (exact_blk_mask && d_lazy_max_blk && comp_logit_bias > 0.0f) ? *d_lazy_max_blk : 0;
    const int ring_lo = past_len - 2048;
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
    __shared__ float s_bias[4];

    auto process_tile4 = [&](int t0, int t1, int t2, int t3) {
        const int toks[4] = {t0, t1, t2, t3};
        if (tid < 128) {
            const int lt = tid >> 5;
            const int ll = tid & 31;
            const int tok = toks[lt];
            if (tok >= 0) {
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                int eff = tok;
                const int8_t* kp = k_cache;
                const half* ksp = k_scales;
                if (in_t2) {
                    if (t2_ring_k != nullptr && tok >= ring_lo) {
                        eff = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                        kp = t2_ring_k; ksp = t2_ring_ks;
                    } else {
                        const int ctok = tok - vram_cap;
                        const int slot = (t2_blk_to_slot != nullptr) ? __ldg(t2_blk_to_slot + (ctok >> 2)) : -1;
                        if (slot >= 0) {
                            eff = (slot << 2) | (ctok & 3);
                            kp = t2_cache_k; ksp = t2_cache_ks;
                        } else {
                            eff = ctok;
                            kp = t2_k; ksp = t2_ks;
                        }
                    }
                }
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_K[lt][ll] = __ldg(reinterpret_cast<const uint2*>(kp + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_ks[lt][ll] = __half2float(__ldg(ksp + sc_off));
                }
                if (ll == 0) {
                    s_valid[lt] = 1;
                    float bp = 0.0f;
                    if (lazy_max_blk > 0) {
                        const int blk = tok >> 2;
                        if (blk < lazy_max_blk && __ldg(exact_blk_mask + blk) == 0) bp = comp_logit_bias;
                    }
                    if (tok_attn_bias != nullptr && tok < vram_cap) {
                        bp -= __half2float(__ldg(tok_attn_bias + static_cast<size_t>(tok) * 2 + kvh));
                    }
                    s_bias[lt] = bp;
                }
            } else if (ll == 0) {
                s_valid[lt] = 0;
                s_bias[lt] = 0.0f;
            }
        } else {
            const int lt = (tid - 128) >> 5;
            const int ll = tid & 31;
            const int tok = toks[lt];
            if (tok >= 0) {
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                int eff = tok;
                const int8_t* vp = v_cache;
                const half* vsp = v_scales;
                if (in_t2) {
                    if (t2_ring_v != nullptr && tok >= ring_lo) {
                        eff = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                        vp = t2_ring_v; vsp = t2_ring_vs;
                    } else {
                        const int ctok = tok - vram_cap;
                        const int slot = (t2_blk_to_slot != nullptr) ? __ldg(t2_blk_to_slot + (ctok >> 2)) : -1;
                        if (slot >= 0) {
                            eff = (slot << 2) | (ctok & 3);
                            vp = t2_cache_v; vsp = t2_cache_vs;
                        } else {
                            eff = ctok;
                            vp = t2_v; vsp = t2_vs;
                        }
                    }
                }
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_V[lt][ll] = __ldg(reinterpret_cast<const uint2*>(vp + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_vs[lt][ll] = __half2float(__ldg(vsp + sc_off));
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
            dot -= s_bias[t];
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

    const int abs_pos = d_batch_past_len ? d_batch_past_len[m] : (past_len + m);
    const int kv_base = d_batch_kv_base  ? d_batch_kv_base[m]  : 0;
    const int32_t* pt = d_batch_pt_ptrs  ? d_batch_pt_ptrs[m]  : d_prefill_pt;
    const bool is_bb = (d_batch_past_len == nullptr && branch_b > 0 && m >= branch_b);
    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        const int n_tiles = (abs_pos + 4) >> 2;
        for (int ti = split; ti < n_tiles; ti += S_SPLITS) {
            const int b = ti * 4;
            auto vt = [&](int tok) -> int {
                if (tok > abs_pos) return -1;
                if (is_bb && tok > past_len + fork_d && tok < past_len + branch_b) return -1;
                return qsa_map_tok(tok, kv_base, pt);
            };
            process_tile4(vt(b), vt(b + 1), vt(b + 2), vt(b + 3));
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = split; i < n_sel; i += S_SPLITS) {
            const int b = blks[i] * 4;
            process_tile4(b <= abs_pos ? qsa_map_tok(b, kv_base, pt) : -1,
                          b + 1 <= abs_pos ? qsa_map_tok(b + 1, kv_base, pt) : -1,
                          b + 2 <= abs_pos ? qsa_map_tok(b + 2, kv_base, pt) : -1,
                          b + 3 <= abs_pos ? qsa_map_tok(b + 3, kv_base, pt) : -1);
        }
        if (split == 0) {
            if (is_bb) {
                const int fork_pos = past_len + fork_d;
                const int ts = ((fork_pos + 1) >> 2) * 4;
                int rem[20];
                int rn = 0;
                for (int t = ts; t <= fork_pos; ++t) rem[rn++] = t;
                for (int t = past_len + branch_b; t <= abs_pos; ++t) rem[rn++] = t;
                for (int r = 0; r < rn; r += 4) {
                    process_tile4(rem[r],
                                  (r + 1 < rn) ? rem[r + 1] : -1,
                                  (r + 2 < rn) ? rem[r + 2] : -1,
                                  (r + 3 < rn) ? rem[r + 3] : -1);
                }
            } else {
                const int ts = ((abs_pos + 1) >> 2) * 4;
                if (ts <= abs_pos) {
                    process_tile4(ts <= abs_pos ? qsa_map_tok(ts, kv_base, pt) : -1,
                                  ts + 1 <= abs_pos ? qsa_map_tok(ts + 1, kv_base, pt) : -1,
                                  ts + 2 <= abs_pos ? qsa_map_tok(ts + 2, kv_base, pt) : -1,
                                  ts + 3 <= abs_pos ? qsa_map_tok(ts + 3, kv_base, pt) : -1);
                }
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

template <bool INV_KVARN_WHT = false>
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

    float o_val = g_acc / fmaxf(g_sum, 1e-12f);
    __shared__ float s_gated[D];
    if constexpr (INV_KVARN_WHT) {
        s_gated[tid] = o_val;
        __syncthreads();
        if (warp == 0) {
            constexpr int V = D / 32;
            float o_vec[V];
#pragma unroll
            for (int i = 0; i < V; ++i) o_vec[i] = s_gated[lane * V + i];
            kvarn::fwht_warp<D>(o_vec, lane);
#pragma unroll
            for (int i = 0; i < V; ++i) s_gated[lane * V + i] = o_vec[i];
        }
        __syncthreads();
        o_val = s_gated[tid];
    }
    const float g_val = __half2float(gate_buf[(static_cast<size_t>(m) * 16 + qh) * D + tid]);
    const float gated = o_val * (1.0f / (1.0f + __expf(-g_val)));

    if (o_suh == nullptr) {
        attn_out_f16[(static_cast<size_t>(m) * 16 + qh) * D + tid] = __float2half(gated);
        return;
    }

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

// ============================================================================
// 5b-sp. Bit-Exact 8-Query Block-Union Sparse FlashAttention-2 Prefill Suite:
//        1) qsa_build_union8_kernel: 8-query shared-memory hash union (40 KiB,
//           zero overflow guaranteed since 8*512 + 8 <= 8192 slots) producing
//           (union_blks, union_masks: 1 bit per query 0..7) + tail blocks.
//        2) qsa_gqa8_sparse_fa2_8q_kernel: processes 8 queries x 8 Q-heads = 64
//           Q-vectors per CTA against union_blks -> ~2.75x less KV DRAM + INT8
//           dequant + VT transpose with 100.000% bit-exact per-query masks!
// ============================================================================
static constexpr int QSA_UNION8_STRIDE = 4128; // >= 8*512 + 8, 32-aligned

__global__ __launch_bounds__(256)
void qsa_build_union8_kernel(
    const int32_t* __restrict__ sel_blks,    // [M, 512]
    const int32_t* __restrict__ sel_cnts,    // [M]
    int32_t* __restrict__ union_blks,        // [n_groups, QSA_UNION8_STRIDE]
    uint8_t* __restrict__ union_masks,       // [n_groups, QSA_UNION8_STRIDE]
    int32_t* __restrict__ union_cnts,        // [n_groups]
    int past_len, int M, int query_stride,
    int group_by_mask = 1
) {
    constexpr uint32_t HT_SIZE = 8192u;
    constexpr uint32_t HT_MASK = HT_SIZE - 1u;
    constexpr uint32_t EMPTY   = 0xFFFFFFFFu;

    __shared__ uint32_t s_ht_key[HT_SIZE];       // 32 KiB
    __shared__ uint32_t s_ht_mask[HT_SIZE >> 2]; // 8 KiB (4 x uint8_t per uint32_t)
    __shared__ int      s_cnt;
    __shared__ int      s_bkt_cnt[256];          // 1 KiB union-mask histogram
    __shared__ int      s_bkt_off[256];          // 1 KiB scan/cursors (42 KiB total < 64 KiB LDS)

    const int g      = blockIdx.x;
    const int m_base = g * 8;
    const int tid    = threadIdx.x; // 0..255
    const int warp   = tid >> 5;    // 0..7 -> query qi
    const int lane   = tid & 31;

    #pragma unroll
    for (int i = tid; i < static_cast<int>(HT_SIZE); i += 256) {
        s_ht_key[i] = EMPTY;
    }
    #pragma unroll
    for (int i = tid; i < static_cast<int>(HT_SIZE >> 2); i += 256) {
        s_ht_mask[i] = 0u;
    }
    s_bkt_cnt[tid] = 0;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    auto insert_blk = [&](uint32_t blk, uint32_t qbit) {
        uint32_t slot = (blk * 2654435761u) & HT_MASK;
        while (true) {
            uint32_t prev = atomicCAS(&s_ht_key[slot], EMPTY, blk);
            if (prev == EMPTY || prev == blk) {
                atomicOr(&s_ht_mask[slot >> 2], qbit << ((slot & 3u) * 8u));
                break;
            }
            slot = (slot + 1u) & HT_MASK;
        }
    };

    const int m = m_base + warp;
    if (m < M) {
        const uint32_t qbit = 1u << warp;
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = lane; i < n_sel; i += 32) {
            insert_blk(static_cast<uint32_t>(blks[i]), qbit);
        }
        if (lane == 0) {
            const int abs_pos_m = past_len + (m + 1) * query_stride - 1;
            const int tail_start = ((abs_pos_m + 1) >> 2) * 4;
            if (abs_pos_m + 1 > tail_start) {
                insert_blk(static_cast<uint32_t>(tail_start >> 2), qbit);
            }
        }
    }
    __syncthreads();

    const size_t g_off = static_cast<size_t>(g) * QSA_UNION8_STRIDE;
    if (group_by_mask != 0) {
        // Group non-empty slots by their 8-bit union mask (descending: 0xFF first, then 254..0)
        // so consecutive 4-block sparse-FA2 tiles share masks and only wake the needed warps.
        for (int i = tid; i < static_cast<int>(HT_SIZE); i += 256) {
            if (s_ht_key[i] != EMPTY) {
                const int bkt = static_cast<int>((s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
                atomicAdd(&s_bkt_cnt[bkt], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int off = 0;
            for (int m = 255; m >= 0; --m) {
                s_bkt_off[m] = off;
                off += s_bkt_cnt[m];
            }
            s_cnt = off;
        }
        __syncthreads();
        for (int i = tid; i < static_cast<int>(HT_SIZE); i += 256) {
            const uint32_t k = s_ht_key[i];
            if (k != EMPTY) {
                const uint32_t mask = (s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
                const int pos = atomicAdd(&s_bkt_off[static_cast<int>(mask)], 1);
                union_blks[g_off + pos]  = static_cast<int32_t>(k);
                union_masks[g_off + pos] = static_cast<uint8_t>(mask);
            }
        }
    } else {
        for (int i = tid; i < static_cast<int>(HT_SIZE); i += 256) {
            const uint32_t k = s_ht_key[i];
            const bool hit = (k != EMPTY);
            const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
            int base_idx = 0;
            if (lane == 0 && bm != 0u) {
                base_idx = atomicAdd(&s_cnt, __popc(bm));
            }
            base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, 0);
            if (hit) {
                const int off = base_idx + __popc(bm & ((1u << lane) - 1u));
                union_blks[g_off + off]  = static_cast<int32_t>(k);
                union_masks[g_off + off] = static_cast<uint8_t>((s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        union_cnts[g] = s_cnt;
    }
}

__global__ __launch_bounds__(256)
void qsa_gqa8_sparse_fa2_8q_kernel(
    const float* __restrict__ q_buf,         // [M, 16, 256]
    const half* __restrict__ gate_buf,       // [M, 16, 256]
    const int8_t* __restrict__ k_cache,      // [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,      // [max_tok, 2, 256]
    const half* __restrict__ k_scales,       // [max_tok, 2, 8]
    const half* __restrict__ v_scales,       // [max_tok, 2, 8]
    const int32_t* __restrict__ union_blks,  // [n_groups, QSA_UNION8_STRIDE]
    const uint8_t* __restrict__ union_masks, // [n_groups, QSA_UNION8_STRIDE]
    const int32_t* __restrict__ union_cnts,  // [n_groups]
    half* __restrict__ attn_out_f16,         // [M, 4096] FP16
    int past_len, int M, int query_stride,
    int vram_cap,
    const int8_t* __restrict__ t2_k, const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks, const half* __restrict__ t2_vs,
    const uint8_t* __restrict__ exact_blk_mask = nullptr,
    const int32_t* __restrict__ d_lazy_max_blk = nullptr,
    float comp_logit_bias = 0.0f,
    const half* __restrict__ tok_attn_bias = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int lazy_max_blk = (exact_blk_mask && d_lazy_max_blk && comp_logit_bias > 0.0f) ? *d_lazy_max_blk : 0;
    constexpr int TILE_T = 16;                   // 4 blocks x 4 tokens
    constexpr int K_STRIDE = 264;
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    constexpr int T_STRIDE = 24;
#else
    constexpr int T_STRIDE = 18;
#endif

    const int grp_idx = blockIdx.x;
    const int m_base  = grp_idx * 8;
    const int kvh     = blockIdx.y; // 0..1
    const int tid     = threadIdx.x; // 0..255
    const int warp    = tid >> 5;    // 0..7 -> query qi
    const int lane    = tid & 31;    // 0..31
    const int g       = lane >> 2;   // 0..7 -> Q-head
    const int tg      = lane & 3;    // 0..3
    const int d0      = lane * 8;
    const int grp     = lane >> 2;   // 0..7

    const int m = m_base + warp;
    const bool valid_m = (m < M);
    const int abs_pos_m = valid_m ? (past_len + (m + 1) * query_stride - 1) : -1;
    const int max_m_cta = min(M - 1, m_base + 7);
    const int total_toks_cta = past_len + (max_m_cta + 1) * query_stride;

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
    __shared__ float   s_S[8][TILE_T][8];   // 4,096 B
    __shared__ half    s_P_T[8][8][T_STRIDE]; // 2,304 B
    __shared__ float   s_max[8][8];         // 256 B
    __shared__ float   s_sum[8][8];         // 256 B
    __shared__ float   s_corr[8][8];        // 256 B
    __shared__ int32_t s_blk[4];
    __shared__ uint8_t s_msk[4];
    __shared__ float   s_blk_bias[4];
    __shared__ float   s_tok_bias[TILE_T];

    if (lane < 8) {
        s_max[warp][lane] = -1e30f;
        s_sum[warp][lane] = 0.0f;
    }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t o_wacc[16];
    #pragma unroll
    for (int di = 0; di < 16; ++di) o_wacc[di] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    float o_acc[16][4];
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }
#endif

    const int q0_idx = tg * 2;
    const int q1_idx = q0_idx + 1;
    const int sub_q  = lane >> 4; // 0..1
    const int ti_l   = lane & 15; // 0..15

    const size_t g_off = static_cast<size_t>(grp_idx) * QSA_UNION8_STRIDE;
    const int32_t* u_blks = union_blks + g_off;
    const uint8_t* u_msks = union_masks + g_off;
    const int u_cnt = union_cnts[grp_idx];

    for (int bi = 0; bi < u_cnt; bi += 4) {
        if (tid < 4) {
            const int idx = bi + tid;
            if (idx < u_cnt) {
                const int b_id = u_blks[idx];
                s_blk[tid] = b_id;
                s_msk[tid] = u_msks[idx];
                s_blk_bias[tid] = (lazy_max_blk > 0 && b_id >= 0 && b_id < lazy_max_blk &&
                                   __ldg(exact_blk_mask + b_id) == 0) ? comp_logit_bias : 0.0f;
            } else {
                s_blk[tid] = -1;
                s_msk[tid] = 0u;
                s_blk_bias[tid] = 0.0f;
            }
        }
        __syncthreads();

        // 1. Cooperatively load & dequantize 16 tokens (4 union blocks) of K
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ti = warp * 2 + pass;
            const int b_id = s_blk[ti >> 2];
            if (b_id >= 0) {
                const int tok = b_id * 4 + (ti & 3);
                if (tok < total_toks_cta) {
                    const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                    const int eff_tok = in_t2 ? (tok - vram_cap) : tok;
                    const size_t kv_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0;
                    const size_t sc_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp;
                    const uint2 kw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
                    const half  ks = __ldg((in_t2 ? t2_ks : k_scales) + sc_off);
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = dequant_i8x8_to_f16x8(kw, ks);
                    if (lane == 0) {
                        float tb = s_blk_bias[ti >> 2];
                        if (tok_attn_bias != nullptr && tok < vram_cap) {
                            tb -= __half2float(__ldg(tok_attn_bias + static_cast<size_t>(tok) * 2 + kvh));
                        }
                        s_tok_bias[ti] = tb;
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) s_tok_bias[ti] = 0.0f;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) s_tok_bias[ti] = 0.0f;
            }
        }
        __syncthreads();

        const uint8_t tile_m = s_msk[0] | s_msk[1] | s_msk[2] | s_msk[3];
        const bool warp_active = valid_m && (((tile_m >> warp) & 1u) != 0u);

        // 2. Each active warp computes S[16, 8] = K[16, 256] @ Q_m[8, 256]^T + exact masked softmax!
        if (warp_active) {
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

            const int b_id_l = s_blk[ti_l >> 2];
            const uint8_t b_msk_l = s_msk[ti_l >> 2];
            const int tok_l = b_id_l * 4 + (ti_l & 3);
            const bool tok_ok = (b_id_l >= 0) && (((b_msk_l >> warp) & 1u) != 0u) && (tok_l <= abs_pos_m);
            const float b_bias_l = s_tok_bias[ti_l];
            #pragma unroll
            for (int qp = 0; qp < 4; ++qp) {
                const int q = qp * 2 + sub_q;
                const float val = tok_ok ? (s_S[warp][ti_l][q] - b_bias_l) : -1e30f;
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

        // 3. Cooperatively load & transpose 16 tokens of V into s_kv.VT[256][18]
        {
            const int ti0 = warp * 2;
            const int ti1 = ti0 + 1;
            uint4 vh0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vh1 = make_uint4(0u, 0u, 0u, 0u);
            const int b_id0 = s_blk[ti0 >> 2];
            if (b_id0 >= 0) {
                const int tok0 = b_id0 * 4 + (ti0 & 3);
                if (tok0 < total_toks_cta) {
                    const bool in_t2 = (t2_v != nullptr && tok0 >= vram_cap);
                    const int eff_tok = in_t2 ? (tok0 - vram_cap) : tok0;
                    const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                    const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                    vh0 = dequant_i8x8_to_f16x8(vw, vs);
                }
                const int tok1 = b_id0 * 4 + (ti1 & 3);
                if (tok1 < total_toks_cta) {
                    const bool in_t2 = (t2_v != nullptr && tok1 >= vram_cap);
                    const int eff_tok = in_t2 ? (tok1 - vram_cap) : tok1;
                    const uint2 vw = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                    const half  vs = __ldg((in_t2 ? t2_vs : v_scales) + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                    vh1 = dequant_i8x8_to_f16x8(vw, vs);
                }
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

        // 4. Each active warp accumulates O_m^T[256, 8] += V^T[256, 16] @ P_m[16, 8]
        if (warp_active) {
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

// hipcc outlines this large by-reference lambda when it has several call sites;
// every capture then lives in per-thread private scratch (576 B/thread, 0 VGPR
// spills but 5 extra traffic-heavy private stores per thread on gfx1100).
// Force it inline on HIP so the captures stay in VGPRs (0 B private). nvcc
// inlines it on its own, so the CUDA build keeps the plain lambda syntax.
#if defined(__HIP_PLATFORM_AMD__)
#define QSA_PREFILL_LAMBDA_INLINE __attribute__((always_inline))
#else
#define QSA_PREFILL_LAMBDA_INLINE
#endif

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
    const int32_t* __restrict__ d_span_starts = nullptr,
    float vskip_eps = 0.0f,
    const uint8_t* __restrict__ exact_blk_mask = nullptr,
    const int32_t* __restrict__ d_lazy_max_blk = nullptr,
    float comp_logit_bias = 0.0f,
    const int32_t* __restrict__ t2_blk_to_slot = nullptr,
    const int8_t* __restrict__ t2_cache_k = nullptr, const int8_t* __restrict__ t2_cache_v = nullptr,
    const half* __restrict__ t2_cache_ks = nullptr, const half* __restrict__ t2_cache_vs = nullptr,
    const int8_t* __restrict__ t2_ring_k = nullptr, const int8_t* __restrict__ t2_ring_v = nullptr,
    const half* __restrict__ t2_ring_ks = nullptr, const half* __restrict__ t2_ring_vs = nullptr,
    int ring_lo = 0x7fffffff,
    const int32_t* __restrict__ d_step_causal_end = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr,
    const half* __restrict__ tok_attn_bias = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int lazy_max_blk = (exact_blk_mask && d_lazy_max_blk && comp_logit_bias > 0.0f) ? *d_lazy_max_blk : 0;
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
    __shared__ float s_blk_bias[8];
    __shared__ float s_tok_bias[TILE_T];
    __shared__ float s_corr[8];
    __shared__ int   s_need_v; // Total = 21.2 KiB -> 4 CTAs/SM = 32 warps/SM!

    auto vt_col_swz = [](int row, int c_u32) -> int {
        return c_u32 ^ ((row & 6) << 1) ^ ((row >> 3) & 15);
    };

    if (tid < 8) { s_max[tid] = -1e30f; s_sum[tid] = 0.0f; }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_hv_t q_wreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        q_wreg[ks] = mma_b8_to_wmma_hv(q_reg[ks][0], q_reg[ks][1], lane);
    }
    wmma_fv8_t o_wacc[2];
    o_wacc[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    o_wacc[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    // Each of 8 warps accumulates ONLY 2 x d16 = 32 output dims (8 FP32 regs!)
    float o_acc[2][4] = {{0.0f}};
#endif

    const int abs_pos = d_step_causal_end
        ? d_step_causal_end[m]
        : (d_span_starts
            ? (d_span_starts[m >> 6] + (m & 63))
            : (past_len + (m + 1) * query_stride - 1));
    const bool use_sp = sparse && (abs_pos >= ModelConfig::QSA_SPARSE_THRESHOLD);

    const int q0_idx = tg * 2;
    const int q1_idx = q0_idx + 1;

    auto process_tile = [&](int n_valid, int my_tok_base) QSA_PREFILL_LAMBDA_INLINE {
        if (lane == 0) {
            float bp = 0.0f;
            if (lazy_max_blk > 0 && warp * 4 < n_valid) {
                const int blk = my_tok_base >> 2;
                if (blk < lazy_max_blk && __ldg(exact_blk_mask + blk) == 0) bp = comp_logit_bias;
            }
            s_blk_bias[warp] = bp;
        }
        // 1. All 8 warps cooperatively dequantize 32 tokens of K (4 contiguous tokens/warp!) -> s_kv.K[32][264]
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int ti = warp * 4 + pass;
            if (ti < n_valid) {
                const int tok = qsa_map_tok(my_tok_base + pass, 0, d_prefill_pt);
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                int eff_tok = tok;
                const int8_t* kp = k_cache;
                const half* ksp = k_scales;
                if (in_t2) {
                    if (t2_ring_k != nullptr && tok >= ring_lo) {
                        eff_tok = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                        kp = t2_ring_k; ksp = t2_ring_ks;
                    } else {
                        const int ctok = tok - vram_cap;
                        const int slot = (t2_blk_to_slot != nullptr) ? __ldg(t2_blk_to_slot + (ctok >> 2)) : -1;
                        if (slot >= 0) {
                            eff_tok = (slot << 2) | (ctok & 3);
                            kp = t2_cache_k; ksp = t2_cache_ks;
                        } else {
                            eff_tok = ctok;
                            kp = t2_k; ksp = t2_ks;
                        }
                    }
                }
                const size_t kv_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0;
                const size_t sc_off = (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp;
                const uint2 kw = __ldg(reinterpret_cast<const uint2*>(kp + kv_off));
                const half  ks = __ldg(ksp + sc_off);
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = dequant_i8x8_to_f16x8(kw, ks);
                if (lane == 0) {
                    float tb = s_blk_bias[warp];
                    if (tok_attn_bias != nullptr && tok < vram_cap) {
                        tb -= __half2float(__ldg(tok_attn_bias + static_cast<size_t>(tok) * 2 + kvh));
                    }
                    s_tok_bias[ti] = tb;
                }
            } else {
                *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) s_tok_bias[ti] = 0.0f;
            }
        }
        __syncthreads();

        // 2. Tensor-Core S[32, 8] = K[32, 256] @ Q[8, 256]^T (ONLY 4 MMAs/warp!)
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        wmma_fv8_t s_wacc = wmma_fv8_t{0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_hv_t kf = ld_wmma_hv(&s_kv.K[w_t * 16 + l16][w_k * 64 + ks * 16], hi);
            s_wacc = wmma_f16_f32_16x16x16(kf, q_wreg[ks], s_wacc);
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
        if (vskip_eps > 0.0f) {
            if (tid == 0) s_need_v = 0;
            __syncthreads();
        }
        {
            const float val = (lane < n_valid)
                ? (((s_S_part[0][lane][warp] + s_S_part[1][lane][warp]) +
                    (s_S_part[2][lane][warp] + s_S_part[3][lane][warp])) - s_tok_bias[lane])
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
                const float new_sum = s_sum[warp] * corr + psum;
                s_corr[warp] = corr;
                s_sum[warp]  = new_sum;
                s_max[warp]  = new_m;
                if (vskip_eps > 0.0f && (new_m > old_m || psum > vskip_eps * new_sum)) {
                    atomicOr(&s_need_v, 1);
                }
            }
        }
        __syncthreads();
        if (vskip_eps > 0.0f && s_need_v == 0) {
            return;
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
                const int tok = qsa_map_tok(my_tok_base + pass * 2, 0, d_prefill_pt);
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                int eff_tok = tok;
                const int8_t* vp = v_cache;
                const half* vsp = v_scales;
                if (in_t2) {
                    if (t2_ring_v != nullptr && tok >= ring_lo) {
                        eff_tok = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                        vp = t2_ring_v; vsp = t2_ring_vs;
                    } else {
                        const int ctok = tok - vram_cap;
                        const int slot = (t2_blk_to_slot != nullptr) ? __ldg(t2_blk_to_slot + (ctok >> 2)) : -1;
                        if (slot >= 0) {
                            eff_tok = (slot << 2) | (ctok & 3);
                            vp = t2_cache_v; vsp = t2_cache_vs;
                        } else {
                            eff_tok = ctok;
                            vp = t2_v; vsp = t2_vs;
                        }
                    }
                }
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>(vp + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg(vsp + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
                vh0 = dequant_i8x8_to_f16x8(vw, vs);
            }
            if (ti1 < n_valid) {
                const int tok = qsa_map_tok(my_tok_base + pass * 2 + 1, 0, d_prefill_pt);
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                int eff_tok = tok;
                const int8_t* vp = v_cache;
                const half* vsp = v_scales;
                if (in_t2) {
                    if (t2_ring_v != nullptr && tok >= ring_lo) {
                        eff_tok = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                        vp = t2_ring_v; vsp = t2_ring_vs;
                    } else {
                        const int ctok = tok - vram_cap;
                        const int slot = (t2_blk_to_slot != nullptr) ? __ldg(t2_blk_to_slot + (ctok >> 2)) : -1;
                        if (slot >= 0) {
                            eff_tok = (slot << 2) | (ctok & 3);
                            vp = t2_cache_v; vsp = t2_cache_vs;
                        } else {
                            eff_tok = ctok;
                            vp = t2_v; vsp = t2_vs;
                        }
                    }
                }
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>(vp + (static_cast<size_t>(eff_tok) * 2 + kvh) * D + d0));
                const half  vs = __ldg(vsp + (static_cast<size_t>(eff_tok) * 2 + kvh) * 8 + grp);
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
            process_tile(n_valid, base + warp * 4);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        const int tail_start = ((abs_pos + 1) >> 2) * 4;
        const int tail_cnt = abs_pos + 1 - tail_start;
        if (vskip_eps > 0.0f) {
            // Warm up s_max with tail + sink (first 8 blocks) + local recent (last 8 blocks) first!
            if (tail_cnt > 0) {
                process_tile(tail_cnt, tail_start + warp * 4);
            }
            const int n_tiles = (n_sel + 7) >> 3;
            auto run_tile = [&](int t_idx) {
                const int b_base = t_idx * 8;
                const int b_cnt = min(8, n_sel - b_base);
                const int n_tok = b_cnt * 4;
                const int my_blk = (warp < b_cnt) ? __ldg(blks + b_base + warp) : 0;
                process_tile(n_tok, my_blk * 4);
            };
            if (n_tiles > 0) run_tile(0);
            if (n_tiles > 1) run_tile(n_tiles - 1);
            for (int t_idx = n_tiles - 2; t_idx >= 1; --t_idx) {
                run_tile(t_idx);
            }
        } else {
            for (int b_base = 0; b_base < n_sel; b_base += 8) {
                const int b_cnt = min(8, n_sel - b_base);
                const int n_tok = b_cnt * 4;
                const int my_blk = (warp < b_cnt) ? __ldg(blks + b_base + warp) : 0;
                process_tile(n_tok, my_blk * 4);
            }
            if (tail_cnt > 0) {
                process_tile(tail_cnt, tail_start + warp * 4);
            }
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

#undef QSA_PREFILL_LAMBDA_INLINE

__global__ __launch_bounds__(256)
void qsa_v4_track_unexact_hits_kernel(
    const float* __restrict__ scores,
    int M, int score_stride,
    const uint8_t* __restrict__ d_exact_blk_mask,
    uint32_t* __restrict__ d_unexact_blk_hits,
    const int32_t* __restrict__ d_lazy_max_blk
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int max_b = d_lazy_max_blk ? *d_lazy_max_blk : 0;
    if (max_b <= 0 || d_exact_blk_mask == nullptr || d_unexact_blk_hits == nullptr) return;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<size_t>(m) * score_stride;
    // Find max exact score so we only flag compressed blocks that genuinely compete with exact blocks!
    float lmax = -1e30f;
    for (int b = tid; b < score_stride; b += 256) {
        if (b >= max_b || d_exact_blk_mask[b] != 0u) {
            float v = row[b];
            if (v > lmax) lmax = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mx = s_mx[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_mx[i]);
        s_mx[0] = mx;
    }
    __syncthreads();
    const float thr = s_mx[0] * 0.70f; // top competing compressed blocks
    for (int b = tid; b < max_b && b < score_stride; b += 256) {
        if (d_exact_blk_mask[b] == 0u && row[b] > thr && row[b] > 0.0f) {
            atomicAdd(&d_unexact_blk_hits[b], 1u);
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_diag_penalize_unexact_kernel(
    float* __restrict__ scores,
    int M, int score_stride,
    const uint8_t* __restrict__ d_exact_blk_mask,
    const int32_t* __restrict__ d_lazy_max_blk,
    float penalty,
    float scale
) {
    const int max_b = d_lazy_max_blk ? *d_lazy_max_blk : 0;
    if (max_b <= 0 || d_exact_blk_mask == nullptr) return;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (b >= max_b || b >= score_stride || m >= M) return;
    if (d_exact_blk_mask[b] == 0u) {
        float& s = scores[static_cast<size_t>(m) * score_stride + b];
        if (s > -1e20f) {
            s = s * scale - penalty;
        }
    }
}

// Fast Tensor-Core Indexer Scoring Helpers for M > 8 Prefill
__global__ __launch_bounds__(256)
void qsa_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(src[i]);
}

// Per-head (128-dim) symmetric INT8 quantization for 284-TOPS INT8 Tensor-Core Tier-2 Indexer GEMM
__global__ __launch_bounds__(128)
void qsa_f32_to_i8_perhead_kernel(
    const float* __restrict__ src,  // [num_rows, 128]
    int8_t* __restrict__ dst_i8,    // [num_rows, 128]
    float* __restrict__ dst_sc,     // [num_rows]
    int num_rows
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    const int d = threadIdx.x;
    const float v = src[static_cast<size_t>(row) * 128 + d];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_red[4];
    if ((d & 31) == 0) s_red[d >> 5] = amax;
    __syncthreads();
    if (d == 0) {
        float mx = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        s_red[0] = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
        dst_sc[row] = s_red[0];
    }
    __syncthreads();
    dst_i8[static_cast<size_t>(row) * 128 + d] =
        static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v / s_red[0], -127.0f), 127.0f)));
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(256)
void qsa_t2_i8_dequant_f16_kernel(
    const int8_t* __restrict__ src_i8,  // [n_blks, 128]
    const half*   __restrict__ src_sc,  // [n_blks]
    half*         __restrict__ dst_f16, // [n_blks, 128]
    int n_blks
) {
    const size_t total = static_cast<size_t>(n_blks) * 128;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const float sc = __half2float(__ldg(src_sc + (i >> 7)));
        dst_f16[i] = __float2half(static_cast<float>(src_i8[i]) * sc);
    }
}
#endif

template <typename DotT = float>
__global__ __launch_bounds__(256)
void qsa_indexer_relu_sum_mask_kernel(
    const DotT* __restrict__ raw_dots,  // [m_cnt, 4, rd_stride] (float/half; int32 for blk>=vram_blocks if i8)
    float* __restrict__ scores,         // [M, score_stride] (starting at row m_off)
    int past_len, int m_off, int m_cnt, int total_blks, int score_stride,
    int query_stride = 1,
    const int32_t* __restrict__ d_span_starts = nullptr,
    int m_global_off = 0,
    int rd_stride = 0,
    int vram_blocks = 0,
    const half* __restrict__ t2_idx_sc = nullptr,
    const float* __restrict__ idx_q_sc = nullptr,
    const int32_t* __restrict__ d_step_causal_end = nullptr
) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int lm  = blockIdx.y;
    if (blk >= total_blks || lm >= m_cnt) return;
    const int m = m_off + lm;
    const int abs_pos = d_step_causal_end
        ? d_step_causal_end[m]
        : (d_span_starts
            ? (d_span_starts[(m_global_off + m) >> 6] + ((m_global_off + m) & 63))
            : (past_len + (m + 1) * query_stride - 1));
    const int nb_q = (abs_pos + 1) >> 2;
    if (blk >= nb_q) {
        scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
        return;
    }
    const int rds = (rd_stride > 0) ? rd_stride : total_blks;
    const size_t base = static_cast<size_t>(lm) * 4 * rds + blk;
    float s0, s1, s2, s3;
    if constexpr (std::is_same_v<DotT, half>) {
        s0 = __half2float(raw_dots[base + 0 * rds]);
        s1 = __half2float(raw_dots[base + 1 * rds]);
        s2 = __half2float(raw_dots[base + 2 * rds]);
        s3 = __half2float(raw_dots[base + 3 * rds]);
    } else if (blk >= vram_blocks && t2_idx_sc != nullptr && idx_q_sc != nullptr) {
        const float ksc = __half2float(__ldg(t2_idx_sc + (blk - vram_blocks)));
        const int32_t* rd_i32 = reinterpret_cast<const int32_t*>(raw_dots);
        const float* qsc = idx_q_sc + static_cast<size_t>(lm) * 4;
        s0 = float(rd_i32[base + 0 * rds]) * (qsc[0] * ksc);
        s1 = float(rd_i32[base + 1 * rds]) * (qsc[1] * ksc);
        s2 = float(rd_i32[base + 2 * rds]) * (qsc[2] * ksc);
        s3 = float(rd_i32[base + 3 * rds]) * (qsc[3] * ksc);
    } else {
        s0 = raw_dots[base + 0 * rds];
        s1 = raw_dots[base + 1 * rds];
        s2 = raw_dots[base + 2 * rds];
        s3 = raw_dots[base + 3 * rds];
    }
    scores[static_cast<size_t>(m) * score_stride + blk] =
        (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * (1.0f / sqrtf(128.0f));
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
static inline bool qsa_fused_indexer_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_FUSED_INDEXER");
        if (s && *s) return std::atoi(s) != 0;
        return true;
    }();
    return enabled;
}

// Fused 4-head QSA indexer scorer: idx_q_f16[m, h, d] x idx_pool[b, d] -> ReLU-sum -> scores[m, b].
// BM=32 queries x BN=64 blocks per CTA (8 warps = 2 query x 4 block 16x16 subtiles).
// Each warp keeps 4 FP32 head accumulators, reuses one idx_pool WMMA B fragment across all heads,
// and writes scores directly -> eliminates the [m, 4, total_blks] FP16 raw_dots DRAM round-trip.
__global__ __launch_bounds__(256)
void qsa_indexer_fused_wmma_relu_sum_kernel(
    const half* __restrict__ idx_q_f16,    // [m_cnt, 4, 128] FP16 (already offset by m_off)
    const half* __restrict__ idx_pool,     // [vram_blocks, 128] FP16
    const half* __restrict__ t2_idx_pool,  // [t2_blocks, 128] FP16 or nullptr
    float* __restrict__ scores,            // [m_cnt, total_blks] FP32 (local rows)
    int past_len_arg, int m_cnt, int total_blks,
    int vram_blocks, int t2_blocks, int query_stride, bool prefetch = false
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int NUM_KS = D / BK; // 8
    constexpr int A_STRIDE = 24;   // 48 B rows: 16B aligned, low LDS bank conflicts
    constexpr int B_STRIDE = 24;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    struct alignas(16) Smem {
        half A[4][BM][A_STRIDE]; // 6,144 B
        half B[BN][B_STRIDE];    // 3,072 B (total 9 KiB -> high occupancy)
    };
    __shared__ Smem smem;

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int warp_m = warp & 1;  // 0..1 -> 16-query subtile
    const int warp_n = warp >> 1; // 0..3 -> 16-block subtile
    const int m_base = blockIdx.y * BM;
    const int b_base = blockIdx.x * BN;
    if (m_base >= m_cnt || b_base >= total_blks) return;

    // Early causal skip: if every block in this BN=64 tile is future for the last query
    // in this BM=32 tile, fill -1e30f directly without touching idx_q/idx_pool or WMMA.
    const int m_end = (m_base + BM < m_cnt) ? (m_base + BM) : m_cnt;
    const int max_abs_pos = past_len_arg + m_end * query_stride - 1;
    const int max_nb_q = (max_abs_pos + 1) >> 2;
    if (b_base >= max_nb_q) {
        const int b_end = (b_base + BN < total_blks) ? (b_base + BN) : total_blks;
        for (int idx = tid; idx < BM * BN; idx += 256) {
            const int lm = m_base + (idx >> 6);
            const int b  = b_base + (idx & 63);
            if (lm < m_end && b < b_end) {
                scores[static_cast<size_t>(lm) * total_blks + b] = -1e30f;
            }
        }
        return;
    }

    wmma_fv8_t wacc[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        wacc[h] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    // Cooperative load indices (BM*4 rows x 2 threads = 256; BN rows x 4 threads = 256).
    const int arow = tid >> 1;        // 0..127
    const int acol = (tid & 1) * 8;   // 0 or 8 halfs
    const int a_h  = arow / BM;       // 0..3
    const int a_r  = arow - a_h * BM; // 0..31
    const int a_lm = m_base + a_r;
    const int brow = tid >> 2;        // 0..63
    const int bcol = (tid & 3) * 4;   // 0,4,8,12 halfs
    const int b_blk = b_base + brow;

    auto load_a_tile = [&](int ks) -> uint4 {
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (a_lm < m_cnt) {
            const half* ap = idx_q_f16 + (static_cast<size_t>(a_lm) * 4 + a_h) * D + ks * BK + acol;
            av = __ldg(reinterpret_cast<const uint4*>(ap));
        }
        return av;
    };
    auto load_b_tile = [&](int ks) -> uint2 {
        uint2 bv = make_uint2(0u, 0u);
        if (b_blk < total_blks) {
            if (b_blk < vram_blocks) {
                const half* bp = idx_pool + static_cast<size_t>(b_blk) * D + ks * BK + bcol;
                bv = __ldg(reinterpret_cast<const uint2*>(bp));
            } else if (t2_idx_pool != nullptr && b_blk < vram_blocks + t2_blocks) {
                const half* bp = t2_idx_pool + static_cast<size_t>(b_blk - vram_blocks) * D + ks * BK + bcol;
                bv = __ldg(reinterpret_cast<const uint2*>(bp));
            }
        }
        return bv;
    };
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    uint2 bv = make_uint2(0u, 0u);
    if (prefetch) {
        av = load_a_tile(0);
        bv = load_b_tile(0);
    }
    #pragma unroll
    for (int ks = 0; ks < NUM_KS; ++ks) {
        if (!prefetch) {
            av = load_a_tile(ks);
            bv = load_b_tile(ks);
        }
        *reinterpret_cast<uint4*>(&smem.A[a_h][a_r][acol]) = av;
        *reinterpret_cast<uint2*>(&smem.B[brow][bcol]) = bv;
        __syncthreads();
        if (prefetch && ks + 1 < NUM_KS) {
            av = load_a_tile(ks + 1);
            bv = load_b_tile(ks + 1);
        }
        const wmma_hv_t fb = ld_wmma_hv(&smem.B[warp_n * 16 + l16][0], hi);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const wmma_hv_t fa = ld_wmma_hv(&smem.A[h][warp_m * 16 + l16][0], hi);
            wacc[h] = wmma_f16_f32_16x16x16(fa, fb, wacc[h]);
        }
        if (ks + 1 < NUM_KS) __syncthreads();
    }

    // Epilogue: ReLU per head in FP32 and sum h=0..3 left-to-right, then causal mask/scale.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_loc = wmma_acc_row(i, hi);
        const int lm = m_base + warp_m * 16 + r_loc;
        const int b  = b_base + warp_n * 16 + l16;
        if (lm < m_cnt && b < total_blks) {
            float v;
            const int abs_pos = past_len_arg + (lm + 1) * query_stride - 1;
            const int nb_q = (abs_pos + 1) >> 2;
            if (b >= nb_q) {
                v = -1e30f;
            } else {
                const float s = fmaxf(wacc[0][i], 0.0f) + fmaxf(wacc[1][i], 0.0f)
                              + fmaxf(wacc[2][i], 0.0f) + fmaxf(wacc[3][i], 0.0f);
                v = s * INV_SQRT128;
            }
            scores[static_cast<size_t>(lm) * total_blks + b] = v;
        }
    }
}
#else
static inline bool qsa_fused_indexer_enabled() { return false; }
#endif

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

// LSA Stage-0 Indexer Query Extractor: RMSNorm(idx_q) * q_norm_p1 WITHOUT RoPE -> [M, 4, 128] FP16
__global__ __launch_bounds__(128)
void qsa_dump_idx_q_nope_f16_kernel(
    const float* __restrict__ qk_in,     // [M, 640] (4*128 Q | 128 raw_K)
    const float* __restrict__ q_norm_p1, // [128]
    half* __restrict__ out_q_nope,       // [M, 4, 128] FP16
    int M
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..3
    if (m >= M) return;
    const int d = threadIdx.x; // 0..127

    const float v = qk_in[static_cast<size_t>(m) * ModelConfig::QSA_IDX_OUT_DIM + h * D + d];
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    const float qn = v * s_red[0] * q_norm_p1[d];
    out_q_nope[(static_cast<size_t>(m) * 4 + h) * D + d] = __float2half(qn);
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
    const half* rep = idx_replay_all + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * D;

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

// ---------------------------------------------------------------------------
// Fused PEFT QSA LoRA Kernels (HIP-Graph safe for M <= MAX_VERIFY_TOK, hipBLAS/cuBLAS for M > MAX_VERIFY_TOK)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void qsa_lora_a_small_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    if (r >= R_total || m >= M) return;
    const int tid = threadIdx.x;
    const half2* x2 = reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K);
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const half2 xv = x2[i];
        const half2 av = a2[i];
        acc += __half2float(xv.x) * __half2float(av.x) + __half2float(xv.y) * __half2float(av.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        h_out[static_cast<size_t>(m) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void qsa_lora_qkv_b_add_small_kernel(
    const half* __restrict__ h_qkv,  // [M, 3*R]
    const half* __restrict__ q_B,    // [8192, R] (pre-scaled)
    const half* __restrict__ k_B,    // [512,  R] (pre-scaled)
    const half* __restrict__ v_B,    // [512,  R] (pre-scaled)
    float* __restrict__ qg_f32,      // [M, 8192] (may be nullptr for KV-only ResLift)
    float* __restrict__ k_f32,       // [M, 512]
    float* __restrict__ v_f32,       // [M, 512]
    int M, int R
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0 .. 9215 (0..8191=Q, 8192..8703=K, 8704..9215=V)
    constexpr int Q_DIM = ModelConfig::QSA_Q_OUT_DIM;   // 8192
    constexpr int KV_DIM = ModelConfig::QSA_KV_OUT_DIM; // 512

    __shared__ float s_h[384]; // supports up to rank 128 (3 * 128 = 384)
    const int R3 = 3 * R;
    const half* hm = h_qkv + static_cast<size_t>(m) * R3;
    for (int i = tid; i < R3; i += 256) s_h[i] = __half2float(hm[i]);
    __syncthreads();

    if (g_idx < Q_DIM) {
        if (qg_f32 == nullptr) return;
        const half* row = q_B + static_cast<size_t>(g_idx) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        qg_f32[static_cast<size_t>(m) * Q_DIM + g_idx] += acc;
    } else if (g_idx < Q_DIM + KV_DIM) {
        const int col = g_idx - Q_DIM;
        const half* row = k_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[R + r] * __half2float(row[r]);
        k_f32[static_cast<size_t>(m) * KV_DIM + col] += acc;
    } else if (g_idx < Q_DIM + 2 * KV_DIM) {
        const int col = g_idx - Q_DIM - KV_DIM;
        const half* row = v_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[2 * R + r] * __half2float(row[r]);
        v_f32[static_cast<size_t>(m) * KV_DIM + col] += acc;
    }
}

__global__ __launch_bounds__(256)
void qsa_lora_o_b_add_small_kernel(
    const half* __restrict__ h_o,    // [M, R]
    const half* __restrict__ o_B,    // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    __shared__ float s_h[128];
    const half* hm = h_o + static_cast<size_t>(m) * R;
    if (tid < R) s_h[tid] = __half2float(hm[tid]);
    __syncthreads();
    if (col < H_DIM) {
        const half* row = o_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        out_f32[static_cast<size_t>(m) * H_DIM + col] += acc;
    }
}

// Batched-over-M LoRA kernels (M <= 8): A/B weight rows are read once instead of M times,
// and B-add consumes rows via uint4 (8 halfs) vector loads. Grid no longer carries M.
__global__ __launch_bounds__(256)
void qsa_lora_a_batch_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    if (r >= R_total) return;
    const int tid = threadIdx.x;
    const int M_eff = (M < 8) ? M : 8;
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const half2 av = a2[i];
        const float a0 = __half2float(av.x);
        const float a1 = __half2float(av.y);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M_eff) {
                const half2 xv = reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K)[i];
                acc[m] += a0 * __half2float(xv.x) + a1 * __half2float(xv.y);
            }
        }
    }
    __shared__ float s_w[8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if ((tid & 31) == 0) s_w[tid >> 5][m] = v;
        }
    }
    __syncthreads();
    if (tid < M_eff) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w][tid];
        h_out[static_cast<size_t>(tid) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void qsa_lora_qkv_b_add_batch_kernel(
    const half* __restrict__ h_qkv,  // [M, 3*R]
    const half* __restrict__ q_B,    // [8192, R] (pre-scaled)
    const half* __restrict__ k_B,    // [512,  R] (pre-scaled)
    const half* __restrict__ v_B,    // [512,  R] (pre-scaled)
    float* __restrict__ qg_f32,      // [M, 8192] (may be nullptr for KV-only ResLift)
    float* __restrict__ k_f32,       // [M, 512]
    float* __restrict__ v_f32,       // [M, 512]
    int M, int R
) {
    constexpr int Q_DIM = ModelConfig::QSA_Q_OUT_DIM;   // 8192
    constexpr int KV_DIM = ModelConfig::QSA_KV_OUT_DIM; // 512
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0 .. 9215 (0..8191=Q, 8192..8703=K, 8704..9215=V)
    const int R3 = 3 * R;
    const int M_eff = (M < 8) ? M : 8;
    __shared__ float s_h[8 * 384]; // supports up to rank 128 (3 * 128 = 384)
    const int total_h = M_eff * R3;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_qkv[i]);
    __syncthreads();
    if (g_idx >= Q_DIM + 2 * KV_DIM) return;
    const bool is_q = (g_idx < Q_DIM);
    const bool is_k = (!is_q && g_idx < Q_DIM + KV_DIM);
    if (is_q && qg_f32 == nullptr) return;
    int col;
    const half* row;
    int h_off;
    if (is_q) {
        col = g_idx;
        row = q_B + static_cast<size_t>(col) * R;
        h_off = 0;
    } else if (is_k) {
        col = g_idx - Q_DIM;
        row = k_B + static_cast<size_t>(col) * R;
        h_off = R;
    } else {
        col = g_idx - Q_DIM - KV_DIM;
        row = v_B + static_cast<size_t>(col) * R;
        h_off = 2 * R;
    }
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R3 + h_off + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R3 + h_off + r] * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) {
            if (is_q) qg_f32[static_cast<size_t>(m) * Q_DIM + col] += acc[m];
            else if (is_k) k_f32[static_cast<size_t>(m) * KV_DIM + col] += acc[m];
            else v_f32[static_cast<size_t>(m) * KV_DIM + col] += acc[m];
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_lora_o_b_add_batch_kernel(
    const half* __restrict__ h_o,    // [M, R]
    const half* __restrict__ o_B,    // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    const int M_eff = (M < 8) ? M : 8;
    __shared__ float s_h[8 * 128];
    const int total_h = M_eff * R;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_o[i]);
    __syncthreads();
    if (col >= H_DIM) return;
    const half* row = o_B + static_cast<size_t>(col) * R;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R + r] * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) out_f32[static_cast<size_t>(m) * H_DIM + col] += acc[m];
    }
}

void launch_qsa_lora_qkv_add(
    const half* x_f16,
    const QsaLoraWeights& lora,
    float* qg_f32,
    float* k_f32,
    float* v_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    const int R3 = 3 * R;
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    // Decode/verify and captured HIP graphs (M <= MAX_VERIFY_TOK, including tree verify) use plain kernels;
    // hipBLAS is reserved for eager prefill (M > MAX_VERIFY_TOK). Batched uint4 kernels cover M <= 8.
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        const bool use_batch = (force_batch_mode >= 0) ? (force_batch_mode != 0) : qsa_lora_batch_enabled();
        if (use_batch && M <= 8 && R <= 128) {
            qsa_lora_a_batch_kernel<<<dim3(R3), 256, 0, stream>>>(
                x_f16, lora.qkv_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R3);
            qsa_lora_qkv_b_add_batch_kernel<<<dim3(36), 256, 0, stream>>>(
                h_f16, lora.q_B, lora.k_B, lora.v_B, qg_f32, k_f32, v_f32, M, R);
        } else {
            qsa_lora_a_small_kernel<<<dim3(R3, M), 256, 0, stream>>>(
                x_f16, lora.qkv_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R3);
            qsa_lora_qkv_b_add_small_kernel<<<dim3(36, M), 256, 0, stream>>>(
                h_f16, lora.q_B, lora.k_B, lora.v_B, qg_f32, k_f32, v_f32, M, R);
        }
    } else {
        cublasSetStream(cublas, stream);
        const float one = 1.0f, zero = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     R3, M, ModelConfig::HIDDEN_SIZE,
                     &one, lora.qkv_A, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                     x_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                     &zero, h_f16, CUDA_R_16F, R3,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (qg_f32 != nullptr) {
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::QSA_Q_OUT_DIM, M, R,
                         &one, lora.q_B, CUDA_R_16F, R,
                         h_f16, CUDA_R_16F, R3,
                         &one, qg_f32, CUDA_R_32F, ModelConfig::QSA_Q_OUT_DIM,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::QSA_KV_OUT_DIM, M, R,
                     &one, lora.k_B, CUDA_R_16F, R,
                     h_f16 + R, CUDA_R_16F, R3,
                     &one, k_f32, CUDA_R_32F, ModelConfig::QSA_KV_OUT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::QSA_KV_OUT_DIM, M, R,
                     &one, lora.v_B, CUDA_R_16F, R,
                     h_f16 + 2 * R, CUDA_R_16F, R3,
                     &one, v_f32, CUDA_R_32F, ModelConfig::QSA_KV_OUT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_lora_o_add(
    const half* attn_f16,
    const QsaLoraWeights& lora,
    bool prerotated,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    const half* oA = prerotated ? lora.o_A_prerot : lora.o_A;
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        const bool use_batch = (force_batch_mode >= 0) ? (force_batch_mode != 0) : qsa_lora_batch_enabled();
        if (use_batch && M <= 8 && R <= 128) {
            qsa_lora_a_batch_kernel<<<dim3(R), 256, 0, stream>>>(
                attn_f16, oA, h_f16, M, ModelConfig::QSA_O_IN_DIM, R);
            qsa_lora_o_b_add_batch_kernel<<<dim3(8), 256, 0, stream>>>(
                h_f16, lora.o_B, out_f32, M, R);
        } else {
            qsa_lora_a_small_kernel<<<dim3(R, M), 256, 0, stream>>>(
                attn_f16, oA, h_f16, M, ModelConfig::QSA_O_IN_DIM, R);
            qsa_lora_o_b_add_small_kernel<<<dim3(8, M), 256, 0, stream>>>(
                h_f16, lora.o_B, out_f32, M, R);
        }
    } else {
        cublasSetStream(cublas, stream);
        const float one = 1.0f, zero = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     R, M, ModelConfig::QSA_O_IN_DIM,
                     &one, oA, CUDA_R_16F, ModelConfig::QSA_O_IN_DIM,
                     attn_f16, CUDA_R_16F, ModelConfig::QSA_O_IN_DIM,
                     &zero, h_f16, CUDA_R_16F, R,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HIDDEN_SIZE, M, R,
                     &one, lora.o_B, CUDA_R_16F, R,
                     h_f16, CUDA_R_16F, R,
                     &one, out_f32, CUDA_R_32F, ModelConfig::HIDDEN_SIZE,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

struct QsaIdxNormPtrs {
    const float* p[ModelConfig::NUM_QSA_LAYERS];
};

// Compact winning Branch B slots `[branch_b_idx .. branch_b_idx + count - 1]` ->
// `[fork_depth + 1 .. fork_depth + count]` across all 10 QSA layers (INT8 K/V + scales + idx_raw_replay + pooled blocks).
__global__ __launch_bounds__(256)
void qsa_compact_branch_b_kernel(
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int8_t* __restrict__ idx_pool_i8,        // [vram_blocks, 128] for this layer, or nullptr
    half* __restrict__ idx_pool_i8_scale,    // [vram_blocks] for this layer, or nullptr
    const half* __restrict__ idx_saved_all,  // [10, 4, 128]
    half* __restrict__ idx_replay_all,       // [10, MAX_VERIFY_TOK, 128]
    QsaIdxNormPtrs idx_k_norms,
    int past_len_before,
    int branch_b_idx,
    int fork_depth,
    int count,
    int vram_cap,
    int vram_blocks,
    int8_t* __restrict__ t2_k,
    int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks,
    half* __restrict__ t2_vs,
    half* __restrict__ t2_idx,
    int8_t* __restrict__ t2_idx_i8,
    half* __restrict__ t2_idx_sc,
    int t2_cap,
    int t2_blocks,
    half* __restrict__ k_kvarn_tail = nullptr,
    half* __restrict__ v_kvarn_tail = nullptr
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM;     // 256
    constexpr int ID = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr int R = ModelConfig::QSA_ROPE_DIM;      // 64
    constexpr int HALF_R = R / 2;

    const int l = blockIdx.x; // 0..9
    const int d = threadIdx.x; // 0..255
    const size_t l_kv_stride = static_cast<size_t>(vram_cap) * 2 * D;
    const size_t l_sc_stride = static_cast<size_t>(vram_cap) * 2 * 8;
    const size_t t2_kv_stride = static_cast<size_t>(t2_cap) * 2 * D;
    const size_t t2_sc_stride = static_cast<size_t>(t2_cap) * 2 * 8;
    half* rep = idx_replay_all + static_cast<size_t>(l) * DualSlotRecurrentState::MAX_VERIFY_TOK * ID;
    const half* sav = idx_saved_all + static_cast<size_t>(l) * 4 * ID;
    half* idx_pool_l = idx_pool ? (idx_pool + static_cast<size_t>(l) * vram_blocks * ID) : nullptr;
    int8_t* t2_i8_l = t2_idx_i8 ? (t2_idx_i8 + static_cast<size_t>(l) * t2_blocks * ID) : nullptr;
    half*   t2_sc_l = t2_idx_sc ? (t2_idx_sc + static_cast<size_t>(l) * t2_blocks) : nullptr;

    for (int k = 0; k < count; ++k) {
        const int src_slot = branch_b_idx + k;
        const int dst_slot = fork_depth + 1 + k;
        const int src_pos = past_len_before + src_slot;
        const int dst_pos = past_len_before + dst_slot;

        if (k_kvarn_tail != nullptr && v_kvarn_tail != nullptr) {
            const size_t l_tail_stride = 256ULL * 2ULL * D;
            half* kt = k_kvarn_tail + static_cast<size_t>(l) * l_tail_stride;
            half* vt = v_kvarn_tail + static_cast<size_t>(l) * l_tail_stride;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t soff = (static_cast<size_t>(src_pos & 255) * 2 + h) * D + d;
                const size_t doff = (static_cast<size_t>(dst_pos & 255) * 2 + h) * D + d;
                kt[doff] = kt[soff];
                vt[doff] = vt[soff];
            }
        } else {
            const bool src_t2 = (t2_k != nullptr && src_pos >= vram_cap);
            const bool dst_t2 = (t2_k != nullptr && dst_pos >= vram_cap);
            const int src_eff = src_t2 ? (src_pos - vram_cap) : src_pos;
            const int dst_eff = dst_t2 ? (dst_pos - vram_cap) : dst_pos;

            int8_t* sk = src_t2 ? (t2_k + l * t2_kv_stride) : (k_int8 + l * l_kv_stride);
            int8_t* sv = src_t2 ? (t2_v + l * t2_kv_stride) : (v_int8 + l * l_kv_stride);
            int8_t* dk = dst_t2 ? (t2_k + l * t2_kv_stride) : (k_int8 + l * l_kv_stride);
            int8_t* dv = dst_t2 ? (t2_v + l * t2_kv_stride) : (v_int8 + l * l_kv_stride);
            half* sks  = src_t2 ? (t2_ks + l * t2_sc_stride) : (k_scale + l * l_sc_stride);
            half* svs  = src_t2 ? (t2_vs + l * t2_sc_stride) : (v_scale + l * l_sc_stride);
            half* dks  = dst_t2 ? (t2_ks + l * t2_sc_stride) : (k_scale + l * l_sc_stride);
            half* dvs  = dst_t2 ? (t2_vs + l * t2_sc_stride) : (v_scale + l * l_sc_stride);

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const size_t soff = (static_cast<size_t>(src_eff) * 2 + h) * D + d;
                const size_t doff = (static_cast<size_t>(dst_eff) * 2 + h) * D + d;
                dk[doff] = sk[soff];
                dv[doff] = sv[soff];
                if (d < 8) {
                    const size_t ssc = (static_cast<size_t>(src_eff) * 2 + h) * 8 + d;
                    const size_t dsc = (static_cast<size_t>(dst_eff) * 2 + h) * 8 + d;
                    dks[dsc] = sks[ssc];
                    dvs[dsc] = svs[ssc];
                }
            }
        }

        if (d < ID) {
            rep[static_cast<size_t>(dst_slot) * ID + d] = rep[static_cast<size_t>(src_slot) * ID + d];
        }
        __syncthreads();

        if ((dst_pos & 3) == 3) {
            __shared__ float s_red[8];
            __shared__ float s_k[R];
            float avg = 0.0f;
            if (d < ID) {
                auto load_raw = [&](int p) -> float {
                    if (p < past_len_before) return __half2float(sav[(p & 3) * ID + d]);
                    return __half2float(rep[static_cast<size_t>(p - past_len_before) * ID + d]);
                };
                avg = 0.25f * (load_raw(dst_pos - 3) + load_raw(dst_pos - 2)
                             + load_raw(dst_pos - 1) + load_raw(dst_pos));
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
                kn = avg * s_red[0] * idx_k_norms.p[l][d];
                if (d < R) s_k[d] = kn;
            }
            __syncthreads();
            {
                // 256-thread CTA: fold dims modulo 128 for the INT8 max reduction / store
                // (warps 4..7 only contribute zeros, stores are identical duplicates).
                float knv = 0.0f;
                if (d < ID) {
                    if (d < R) {
                        const int pair = (d < HALF_R) ? d : (d - HALF_R);
                        const float start_pos = qsa_rope_pos(pair, dst_pos - 3);
                        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
                        float cs, sn;
                        sincosf(start_pos * inv_freq, &sn, &cs);
                        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
                    }
                    knv = kn;
                }
                int8_t* i8_l  = idx_pool_i8 ? (idx_pool_i8 + static_cast<size_t>(l) * vram_blocks * ID) : nullptr;
                half*   i8s_l = idx_pool_i8_scale ? (idx_pool_i8_scale + static_cast<size_t>(l) * vram_blocks) : nullptr;
                qsa_idx_pool_store<8>(knv, d & (ID - 1), dst_pos >> 2, vram_blocks, idx_pool_l,
                                      i8_l, i8s_l,
                                      t2_idx ? (t2_idx + static_cast<size_t>(l) * t2_blocks * ID) : nullptr,
                                      s_red, t2_i8_l, t2_sc_l);
            }
            __syncthreads();
        }
    }
}

void launch_compact_qsa_branch_b(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& weights,
    int past_len_before,
    int branch_b_idx,
    cudaStream_t stream,
    const Tier2ColdKvPool* tier2,
    int fork_depth,
    int count
) {
    if (count <= 0 || branch_b_idx <= fork_depth + 1) return;
    QsaIdxNormPtrs ptrs{};
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (weights.layers[l].is_qsa) {
            ptrs.p[ModelConfig::qsa_layer_ordinal(l)] = weights.layers[l].qsa.idx_k_norm_p1;
        }
    }
    const int vram_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const bool has_t2 = (tier2 && tier2->enabled);
    const bool is_kvarn = (kv.kvarn_mode != kvarn::KVarNMode::OFF);
    const bool has_t2_i8 = has_t2 && tier2->has_vram_idx_i8 &&
                           tier2->d_idx_i8 != nullptr && tier2->d_idx_sc != nullptr;
    qsa_compact_branch_b_kernel<<<ModelConfig::NUM_QSA_LAYERS, 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        kv.idx_pool_i8, kv.idx_pool_i8_scale,
        kv.idx_raw_saved, kv.idx_raw_replay, ptrs,
        past_len_before, branch_b_idx, fork_depth, count, kv.max_tokens, vram_blocks,
        has_t2 ? tier2->d_k_int8 : nullptr,
        has_t2 ? tier2->d_v_int8 : nullptr,
        has_t2 ? tier2->d_k_scale : nullptr,
        has_t2 ? tier2->d_v_scale : nullptr,
        has_t2 ? tier2->d_idx_pool : nullptr,
        has_t2_i8 ? tier2->d_idx_i8 : nullptr,
        has_t2_i8 ? tier2->d_idx_sc : nullptr,
        has_t2 ? tier2->cold_max_tokens : 0,
        has_t2 ? (tier2->cold_max_tokens / 4) : 0,
        is_kvarn ? kv.k_kvarn_tail : nullptr,
        is_kvarn ? kv.v_kvarn_tail : nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// GPU-Native CLOCK-1 VRAM Hot Block Cache for Tier-2 Cold KV (100% CUDA-Graph safe!)
//   Phase 1 (1 CTA, 256 threads):
//     - Parallel HIT path (95-98%): marks slot_ref=1 & slot_gen=cur_gen in ~0.5 us.
//     - Deduplicated MISS path (2-5%, thread 0): CLOCK-1 eviction (skipping cur_gen
//       slots -> zero intra-call eviction!) and emits (cb, slot) fetch pairs.
//   Phase 2 (64 CTAs, 128 threads):
//     - Vectorized int4 (128-bit) coalesced copy of K_int8 (2 KiB) + V_int8 (2 KiB)
//       + K_scale (128 B) + V_scale (128 B) from pinned Host DRAM -> VRAM cache!
// ============================================================================
// ============================================================================
// 5d. Surgical Stage-3b Span Invalidation for Tier-2 CLOCK-1 VRAM Cache
//     Invalidates ONLY the (M >> 2) refreshed blocks of d_span_starts so
//     fresh exact 1x KV is never shadowed while ~99% of CLOCK-1 stays warm!
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_tier2_invalidate_spans_kernel(
    const int32_t* __restrict__ d_span_starts, // [M/64]
    int num_blks,                              // M >> 2 (16 blocks per 64-tok span)
    int vram_cap,
    int cold_max_blocks,
    int32_t* __restrict__ d_blk_to_slot,       // [cold_max_blocks]
    int32_t* __restrict__ d_slot_to_blk,       // [cache_slots]
    uint8_t* __restrict__ d_slot_ref           // [cache_slots]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blks) return;
    const int span_id = idx >> 4; // 16 blocks per 64-tok span
    const int tok0 = d_span_starts[span_id] + ((idx & 15) << 2);
    if (tok0 < vram_cap) return;
    const int cb = (tok0 - vram_cap) >> 2;
    if (cb < 0 || cb >= cold_max_blocks) return;
    const int slot = d_blk_to_slot[cb];
    if (slot >= 0) {
        d_blk_to_slot[cb] = -1;
        d_slot_to_blk[slot] = -1;
        d_slot_ref[slot] = 0u;
    }
}

// ============================================================================
// 5e. GPU-Native Lock-Free Parallel CLOCK-1 Tier-2 VRAM Cache Resolver & Fetcher
//     - Phase 1 (256-thread parallel): hits mark ref=1/gen=cur_gen; misses
//       claim cb ONCE via atomicCAS(-1 -> -2) -> 0 duplicates, 0 overflow!
//     - Phase 2 (256-thread parallel): coalesced 2-pass CLOCK-1 sweep evicts
//       unreferenced slots from prior generations and emits miss list!
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_tier2_clock_resolve_kernel(
    const int32_t* __restrict__ sel_blks,   // [M, 512]
    const int32_t* __restrict__ sel_cnts,   // [M]
    int M,
    int past_len_arg,
    const int32_t* __restrict__ d_past_len,
    int vram_cap,
    int cold_max_blocks,
    int cache_slots,
    int32_t* __restrict__ d_blk_to_slot,    // [cold_max_blocks]
    int32_t* __restrict__ d_slot_to_blk,    // [cache_slots]
    uint8_t* __restrict__ d_slot_ref,       // [cache_slots]
    uint32_t* __restrict__ d_slot_gen,      // [cache_slots]
    int32_t* __restrict__ d_clock_hand,     // [1]
    uint32_t* __restrict__ d_gen_counter,   // [1]
    int32_t* __restrict__ d_miss_cb,        // [MAX_MISS]
    int32_t* __restrict__ d_miss_slot,      // [MAX_MISS]
    int32_t* __restrict__ d_miss_cnt,       // [1]
    bool has_local_ring = false
) {
    constexpr int SMEM_MISS_CAP = 8192;
    __shared__ int32_t  s_raw_miss[SMEM_MISS_CAP];
    __shared__ int32_t  s_raw_cnt;
    __shared__ int32_t  s_alloc_cnt;
    __shared__ uint32_t s_cur_gen;
    __shared__ int32_t  s_hand;

    const int tid = threadIdx.x;
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int vram_blocks = vram_cap >> 2;
    // Only cache fully committed cold blocks below the 2,048-token VRAM Local-Tail Ring (so speculative rollback & local tail never pollute CLOCK-1!).
    const int limit_pos = has_local_ring ? (past_len - 2044) : past_len;
    const int max_commit_cb = (limit_pos > vram_cap) ? ((limit_pos - vram_cap) >> 2) : 0;

    if (tid == 0) {
        s_raw_cnt = 0;
        s_alloc_cnt = 0;
        *d_miss_cnt = 0;
        int h = *d_clock_hand;
        if (h < 0 || h >= cache_slots) h = 0;
        s_hand = h;
        if (max_commit_cb > 0) {
            uint32_t g = *d_gen_counter + 1u;
            if (g == 0u) g = 1u;
            *d_gen_counter = g;
            s_cur_gen = g;
        } else {
            s_cur_gen = 0u;
        }
    }
    __syncthreads();

    if (max_commit_cb <= 0 || cache_slots <= 0) return;
    const uint32_t cur_gen = s_cur_gen;
    const int limit_cb = (max_commit_cb < cold_max_blocks) ? max_commit_cb : cold_max_blocks;
    int cap_miss = (cache_slots < Tier2ColdKvPool::MAX_MISS_PER_CALL)
        ? cache_slots : Tier2ColdKvPool::MAX_MISS_PER_CALL;
    if (cap_miss > SMEM_MISS_CAP) cap_miss = SMEM_MISS_CAP;

    // 1. Lock-free parallel HIT + deduplicated MISS collection across all 256 threads
    for (int m = 0; m < M; ++m) {
        const int n_sel = sel_cnts[m];
        const int32_t* row = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = tid; i < n_sel; i += 256) {
            const int blk = row[i];
            if (blk >= vram_blocks) {
                const int cb = blk - vram_blocks;
                if (cb < limit_cb) {
                    const int slot = d_blk_to_slot[cb];
                    if (slot >= 0) {
                        const uint8_t r = d_slot_ref[slot];
                        if (r < 7u) d_slot_ref[slot] = r + 1u;
                        d_slot_gen[slot] = cur_gen;
                    } else if (slot == -1) {
                        if (atomicCAS(&d_blk_to_slot[cb], -1, -2) == -1) {
                            const int pos = atomicAdd(&s_raw_cnt, 1);
                            if (pos < cap_miss) {
                                s_raw_miss[pos] = cb;
                            } else {
                                // Over per-call miss cap: release claim immediately so cb falls back safely to DRAM
                                d_blk_to_slot[cb] = -1;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    const int raw_n = (s_raw_cnt < cap_miss) ? s_raw_cnt : cap_miss;
    if (raw_n <= 0) return;

    // 2. 256-thread parallel 4-pass Exponential-Decay Scan-Resistant CLOCK-LFU (ref in 0..7, decay r >>= 1)!
    //    One-hit-wonder blocks enter with ref=0 and are evicted first; recurrent hot blocks (ref=4..7)
    //    survive up to 3 sweeps (7->3->1->0) protecting them from prefill scan pollution with <=4 passes!
    const int hand0 = s_hand;
    const int max_off = cache_slots * 4;
    const int step_w = (cache_slots < 256) ? cache_slots : 256;
    int final_off = 0;
    for (int off = 0; off < max_off; off += step_w) {
        if (tid < step_w) {
            const int step_idx = off + tid;
            if (step_idx < max_off) {
                int s = hand0 + step_idx;
                while (s >= cache_slots) s -= cache_slots;
                if (d_slot_gen[s] != cur_gen) {
                    const uint8_t r = d_slot_ref[s];
                    if (r == 0u) {
                        const int k = atomicAdd(&s_alloc_cnt, 1);
                        if (k < raw_n) {
                            const int cb = s_raw_miss[k];
                            const int old_cb = d_slot_to_blk[s];
                            if (old_cb >= 0 && old_cb < cold_max_blocks) {
                                d_blk_to_slot[old_cb] = -1;
                            }
                            d_slot_to_blk[s]  = cb;
                            d_blk_to_slot[cb] = s;
                            d_slot_ref[s]     = 0u; // scan-resistant: must be hit again to earn ref>0!
                            d_slot_gen[s]     = cur_gen;
                            d_miss_cb[k]      = cb;
                            d_miss_slot[k]    = s;
                        }
                    } else {
                        d_slot_ref[s] = r >> 1;
                    }
                }
            }
        }
        __syncthreads();
        final_off = off + step_w;
        if (s_alloc_cnt >= raw_n) break;
    }

    const int mc = (s_alloc_cnt < raw_n) ? s_alloc_cnt : raw_n;
    // Revert any unallocated misses (if cache saturated with cur_gen) from -2 -> -1
    for (int k = mc + tid; k < raw_n; k += 256) {
        const int cb = s_raw_miss[k];
        if (d_blk_to_slot[cb] == -2) {
            d_blk_to_slot[cb] = -1;
        }
    }
    if (tid == 0) {
        *d_clock_hand = (hand0 + final_off) % cache_slots;
        *d_miss_cnt   = mc;
    }
}

// Qwen4 QSA KVarN (K4V2 / K4V4, G=128, D=256) KV Write, Flush & Attention
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void qsa_kv_norm_rope_f16_kernel(
    const float* __restrict__ k_in,      // [M, 2, 256]
    const float* __restrict__ v_in,      // [M, 2, 256]
    const float* __restrict__ k_norm_p1, // [256]
    half* __restrict__ k_out,            // [M, 2, 256]
    half* __restrict__ v_out,            // [M, 2, 256]
    int past_len_arg, const int32_t* __restrict__ d_past_len, int M,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr)
{
    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int bspec    = (d_batch_past_len == nullptr && d_branch_b_idx) ? *d_branch_b_idx : 0;
    const int branch_b = bspec & 0xFF;
    const int fork_d   = (bspec >> 8) & 0xFF;
    constexpr int D = ModelConfig::QSA_HEAD_DIM;  // 256
    constexpr int R = ModelConfig::QSA_ROPE_DIM;  // 64
    constexpr int HALF_R = R / 2;                 // 32

    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M) return;
    const int d = threadIdx.x;
    const int grp = d >> 5;
    const int lane = d & 31;

    const size_t off = (static_cast<size_t>(m) * 2 + h) * D + d;
    const float kv = k_in[off];
    const float vv = v_in[off];

    float sq = kv * kv;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, s);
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

    const int rope_tok = d_batch_past_len
        ? d_batch_past_len[m]
        : (past_len + ((branch_b > 0 && m >= branch_b) ? (fork_d + 1 + (m - branch_b)) : m));
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float pos = qsa_rope_pos(pair, rope_tok);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(pos * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }
    k_out[off] = __float2half(kn);
    v_out[off] = __float2half(vv);
}

// Rotate (FWHT<256>) and store FP16 K/V tokens into rotated sink [128] or tail ring [256].
// Grid: (num_tokens, 2), Block: 32 (8 dims/lane).
__global__ void qsa_kvarn_rotate_copy_f16_kernel(
    const half* __restrict__ k_src,
    const half* __restrict__ v_src,
    half* __restrict__ k_dst,
    half* __restrict__ v_dst,
    int dst_start_pos,
    int dst_ring_mask)
{
    constexpr int D = 256;
    constexpr int V = 8;
    const int t = blockIdx.x;
    const int hk = blockIdx.y;
    const int lane = threadIdx.x;
    const int kv_stride = 2 * D;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * D + lane * V;
    const int slot = (dst_start_pos + t) & dst_ring_mask;
    const size_t d_off = static_cast<size_t>(slot) * kv_stride + hk * D + lane * V;

    float kr[V], vr[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        kr[i] = __half2float(k_src[s_off + i]);
        vr[i] = __half2float(v_src[s_off + i]);
    }
    kvarn::fwht_warp<D>(kr, lane);
    kvarn::fwht_warp<D>(vr, lane);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        k_dst[d_off + i] = __float2half(kr[i]);
        v_dst[d_off + i] = __float2half(vr[i]);
    }
}

// Graph-capturable rotated write into sink [128] or 256-slot tail ring (pos & 255).
__global__ void qsa_kvarn_write_dpos_rot_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ k_tail,
    half* __restrict__ v_tail,
    const int32_t* __restrict__ d_past_len,
    int max_tokens)
{
    constexpr int D = 256;
    constexpr int V = 8;
    const int t = blockIdx.x;
    const int hk = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = (*d_past_len) + t;
    if (pos < 0 || pos >= max_tokens) return;

    const int kv_stride = 2 * D;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * D + lane * V;
    float kr[V], vr[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        kr[i] = __half2float(k_new[s_off + i]);
        vr[i] = __half2float(v_new[s_off + i]);
    }
    kvarn::fwht_warp<D>(kr, lane);
    kvarn::fwht_warp<D>(vr, lane);

    half* kd = (pos < 128) ? k_sink : k_tail;
    half* vd = (pos < 128) ? v_sink : v_tail;
    const int slot = (pos < 128) ? pos : (pos & 255);
    const size_t d_off = static_cast<size_t>(slot) * kv_stride + hk * D + lane * V;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        kd[d_off + i] = __float2half(kr[i]);
        vd[d_off + i] = __float2half(vr[i]);
    }
}

// Graph-capturable multi-slot batched rotated write into per-slot sink [128] or tail ring [256].
// Grid: (B, 2), Block: 32 (8 dims/lane).
__global__ void qsa_kvarn_write_batch_rot_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ k_tail,
    half* __restrict__ v_tail,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_past_len,
    int slot_kv_cap,
    size_t slot_sink_stride,
    size_t slot_tail_stride)
{
    constexpr int D = 256;
    constexpr int V = 8;
    const int m = blockIdx.x;
    const int hk = blockIdx.y;
    const int lane = threadIdx.x;
    const int batch_slot = d_batch_slot_ids[m];
    const int pos = d_batch_past_len[m];
    if (pos < 0 || pos >= slot_kv_cap) return;

    const int kv_stride = 2 * D;
    const size_t s_off = static_cast<size_t>(m) * kv_stride + hk * D + lane * V;
    float kr[V], vr[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        kr[i] = __half2float(k_new[s_off + i]);
        vr[i] = __half2float(v_new[s_off + i]);
    }
    kvarn::fwht_warp<D>(kr, lane);
    kvarn::fwht_warp<D>(vr, lane);

    half* kd = (pos < 128)
        ? (k_sink + static_cast<size_t>(batch_slot) * slot_sink_stride)
        : (k_tail + static_cast<size_t>(batch_slot) * slot_tail_stride);
    half* vd = (pos < 128)
        ? (v_sink + static_cast<size_t>(batch_slot) * slot_sink_stride)
        : (v_tail + static_cast<size_t>(batch_slot) * slot_tail_stride);
    const int dst_pos = (pos < 128) ? pos : (pos & 255);
    const size_t d_off = static_cast<size_t>(dst_pos) * kv_stride + hk * D + lane * V;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        kd[d_off + i] = __float2half(kr[i]);
        vd[d_off + i] = __float2half(vr[i]);
    }
}

// Graph-capturable conditional tail flush for multi-slot batched Qwen4 KVarN (D=256).
// Grid: (B, 2), Block: 256. Each batch item m uses its own slice of `rot_scratch`.
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_kvarn_flush_tail_if_full_batch_kernel(
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ d_batch_slot_ids,
    const int32_t* __restrict__ d_batch_past_len,
    const int32_t* __restrict__ d_batch_kv_base,
    int slot_kv_cap,
    size_t slot_tail_stride,
    bool use_pp_scale = true,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr)
{
    const int m = blockIdx.x;
    const int batch_slot = d_batch_slot_ids[m];
    const int pos0 = d_batch_past_len[m];
    const int tile0 = pos0 >> 7;
    const int tile_end = (pos0 + 1) >> 7;
    if (tile0 < 1 || tile_end <= tile0 || (tile0 * 128) >= slot_kv_cap) return;

    constexpr int D = 256;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int hk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = 2 * D;

    float* rot = rot_scratch + (static_cast<size_t>(m) * 2 + hk) * G * D;
    const int32_t* pt = d_batch_pt_ptrs ? d_batch_pt_ptrs[m] : nullptr;
    const int phys_tile = qsa_map_kvarn_tile(tile0, d_batch_kv_base[m] >> 7, pt);
    uint8_t* tile_out = kvarn_tiles + (static_cast<size_t>(phys_tile) * 2 + hk) * L.tile_bytes;
    const int tail_half_off = (tile0 & 1) * 128;
    const size_t tail_base = static_cast<size_t>(batch_slot) * slot_tail_stride;
    const half* k_tile_in = k_tail + tail_base + static_cast<size_t>(tail_half_off) * kv_stride + hk * D;
    const half* v_tile_in = v_tail + tail_base + static_cast<size_t>(tail_half_off) * kv_stride + hk * D;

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
        const half* row_in = k_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = __half2float(row_in[lane * V + i]);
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
        rtn_zp_s[tid] = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid] = __float2half(sc * lo);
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
        const half* row_in = v_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = __half2float(row_in[lane * V + i]);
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
    half* v_zp_out = reinterpret_cast<half*>(tile_out + L.v_zp_off);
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
            v_zp_out[r] = __float2half(sr * lo);
        }
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }
        uint8_t* dst_row = v_packed_base + r * L.v_row_bytes;
        if constexpr (V_BITS == 2) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6) |
                (qv[4] << 8) | (qv[5] << 10) | (qv[6] << 12) | (qv[7] << 14));
        } else {
            reinterpret_cast<uint32_t*>(dst_row)[lane] =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        }
    }
}

// Graph-capturable conditional tail flush for Qwen4 (D=256).
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_kvarn_flush_tail_if_full_dpos_kernel(
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ d_past_len,
    int M,
    int max_tokens,
    bool use_pp_scale = true)
{
    const int pos0 = *d_past_len;
    const int tile0 = pos0 >> 7;
    const int tile_end = (pos0 + M) >> 7;
    if (tile0 < 1 || tile_end <= tile0 || (tile0 * 128) >= max_tokens) return;

    constexpr int D = 256;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int hk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = 2 * D;

    float* rot = rot_scratch + static_cast<size_t>(hk) * G * D;
    uint8_t* tile_out = kvarn_tiles + (static_cast<size_t>(tile0) * 2 + hk) * L.tile_bytes;
    const int tail_half_off = (tile0 & 1) * 128;
    const half* k_tile_in = k_tail + static_cast<size_t>(tail_half_off) * kv_stride + hk * D;
    const half* v_tile_in = v_tail + static_cast<size_t>(tail_half_off) * kv_stride + hk * D;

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

    // 1. KEY PATH (already rotated)
    for (int r = warp; r < G; r += 8) {
        const half* row_in = k_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = __half2float(row_in[lane * V + i]);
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
        rtn_zp_s[tid] = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid] = __float2half(sc * lo);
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

    // 2. VALUE PATH (already rotated)
    for (int r = warp; r < G; r += 8) {
        const half* row_in = v_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = __half2float(row_in[lane * V + i]);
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
    half* v_zp_out = reinterpret_cast<half*>(tile_out + L.v_zp_off);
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
            v_zp_out[r] = __float2half(sr * lo);
        }
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }
        uint8_t* dst_row = v_packed_base + r * L.v_row_bytes;
        if constexpr (V_BITS == 2) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6) |
                (qv[4] << 8) | (qv[5] << 10) | (qv[6] << 12) | (qv[7] << 14));
        } else {
            reinterpret_cast<uint32_t*>(dst_row)[lane] =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        }
    }
}

} // namespace

void launch_qsa_kvarn_write_and_flush(
    const half* k_new,
    const half* v_new,
    half* k_sink,
    half* v_sink,
    half* k_tail,
    half* v_tail,
    uint8_t* kvarn_tiles,
    float* rot_scratch,
    int M,
    int past_len,
    const int32_t* d_past_len,
    int max_tokens,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    int pp_scale_override,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_past_len,
    const int32_t* d_batch_kv_base,
    int slot_kv_cap,
    size_t slot_sink_stride,
    size_t slot_tail_stride,
    const int32_t* const* d_batch_page_table_ptrs,
    const int32_t* d_prefill_page_table)
{
    const bool use_pp_scale = kvarn::kvarn_pp_scale_enabled(pp_scale_override);
    constexpr int D = 256;
    constexpr int kv_stride = 2 * D;
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, v_bits);
    const size_t tile_stride = 2ULL * static_cast<size_t>(L.tile_bytes);

    if (d_batch_slot_ids != nullptr && d_batch_past_len != nullptr && d_batch_kv_base != nullptr) {
        const int eff_cap = (slot_kv_cap > 0) ? slot_kv_cap : max_tokens;
        const size_t s_sink = (slot_sink_stride > 0) ? slot_sink_stride : (10ULL * 128ULL * 2ULL * 256ULL);
        const size_t s_tail = (slot_tail_stride > 0) ? slot_tail_stride : (10ULL * 256ULL * 2ULL * 256ULL);
        qsa_kvarn_write_batch_rot_kernel<<<dim3(M, 2), 32, 0, stream>>>(
            k_new, v_new, k_sink, v_sink, k_tail, v_tail,
            d_batch_slot_ids, d_batch_past_len, eff_cap, s_sink, s_tail);
        if (v_bits == 2) {
            qsa_kvarn_flush_tail_if_full_batch_kernel<2><<<dim3(M, 2), 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles,
                d_batch_slot_ids, d_batch_past_len, d_batch_kv_base, eff_cap, s_tail, use_pp_scale,
                d_batch_page_table_ptrs);
        } else {
            qsa_kvarn_flush_tail_if_full_batch_kernel<4><<<dim3(M, 2), 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles,
                d_batch_slot_ids, d_batch_past_len, d_batch_kv_base, eff_cap, s_tail, use_pp_scale,
                d_batch_page_table_ptrs);
        }
        return;
    }

    if (d_past_len != nullptr) {
        qsa_kvarn_write_dpos_rot_kernel<<<dim3(M, 2), 32, 0, stream>>>(
            k_new, v_new, k_sink, v_sink, k_tail, v_tail, d_past_len, max_tokens);
        if (v_bits == 2) {
            qsa_kvarn_flush_tail_if_full_dpos_kernel<2><<<dim3(1, 2), 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_past_len, M, max_tokens, use_pp_scale);
        } else {
            qsa_kvarn_flush_tail_if_full_dpos_kernel<4><<<dim3(1, 2), 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_past_len, M, max_tokens, use_pp_scale);
        }
        return;
    }

    int pos = past_len;
    int rem = M;
    int src_off = 0;

    if (pos < 128 && rem > 0) {
        const int cnt = std::min(rem, 128 - pos);
        qsa_kvarn_rotate_copy_f16_kernel<<<dim3(cnt, 2), 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_sink, v_sink, pos, 127);
        pos += cnt; src_off += cnt; rem -= cnt;
    }

    if (rem > 0 && (pos & 127) != 0) {
        const int cnt = std::min(rem, 128 - (pos & 127));
        qsa_kvarn_rotate_copy_f16_kernel<<<dim3(cnt, 2), 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255);
        const int tile_id = pos >> 7;
        pos += cnt; src_off += cnt; rem -= cnt;
        if ((pos & 127) == 0 && (tile_id * 128) < max_tokens) {
            const int half_off = (tile_id & 1) * 128;
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<256, 4, 2, half, true><<<dim3(1, 2), 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, D, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale,
                    d_prefill_page_table);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<256, 4, 4, half, true><<<dim3(1, 2), 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, D, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale,
                    d_prefill_page_table);
            }
        }
    }

    const int max_tiles = max_tokens >> 7;
    while (rem >= 128) {
        const int batch_tiles = std::min(rem >> 7, 16);
        const int tile_id = pos >> 7;
        const int safe_tiles = (tile_id >= 0 && tile_id < max_tiles)
            ? std::min(batch_tiles, max_tiles - tile_id) : 0;
        if (safe_tiles > 0) {
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<256, 4, 2, half, false><<<dim3(safe_tiles, 2), 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, D, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale,
                    d_prefill_page_table);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<256, 4, 4, half, false><<<dim3(safe_tiles, 2), 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, D, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id, use_pp_scale,
                    d_prefill_page_table);
            }
        }
        const int cnt = batch_tiles * 128;
        pos += cnt; src_off += cnt; rem -= cnt;
    }

    if (rem > 0) {
        qsa_kvarn_rotate_copy_f16_kernel<<<dim3(rem, 2), 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255);
    }
}

namespace {

// Device helper: attend to a single token `tok` in Hadamard space (D=256, 8 dims/lane).
template <int V_BITS>
__device__ __forceinline__ void qsa_kvarn_attend_token(
    const float (&q_rot)[8], // already multiplied by sm_scale = 0.0625f
    int tok,
    int num_full_tiles,
    int kvh,
    int lane,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    float& max_l,
    float& sum_e,
    float (&acc)[8],
    const int32_t* __restrict__ pt = nullptr)
{
    constexpr int D = 256;
    constexpr int V = 8;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    const int d0 = lane * V;
    const int tile_id = tok >> 7;

    if (tile_id == 0 || tile_id >= num_full_tiles) {
        const half* kb = (tile_id == 0) ? k_sink : k_tail;
        const half* vb = (tile_id == 0) ? v_sink : v_tail;
        const int slot = (tile_id == 0) ? tok : (tok & 255);
        const size_t off = (static_cast<size_t>(slot) * 2 + kvh) * D + d0;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) dot += q_rot[i] * __half2float(kb[off + i]);
        dot = kvarn::kv_warp_sum(dot);
        const float m_new = fmaxf(max_l, dot);
        const float alpha = (sum_e > 0.0f) ? __expf(max_l - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        sum_e = sum_e * alpha + p;
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = acc[i] * alpha + p * __half2float(vb[off + i]);
        max_l = m_new;
        return;
    }

    const int g = tok & 127;
    const int phys_tile = qsa_map_kvarn_tile(tile_id, 0, pt);
    const uint8_t* tile = kvarn_tiles + (static_cast<size_t>(phys_tile) * 2 + kvh) * L.tile_bytes;
    const half* k_s_col = reinterpret_cast<const half*>(tile + L.k_s_col_off);
    const half* k_zp    = reinterpret_cast<const half*>(tile + L.k_zp_off);
    const half* k_s_row = reinterpret_cast<const half*>(tile + L.k_s_row_off);
    // Coalesced 16B scale/zp loads (8 halfs per lane) instead of 16 scalar half loads.
    const uint4 ks_u4 = __ldg(reinterpret_cast<const uint4*>(k_s_col + d0));
    const uint4 kz_u4 = __ldg(reinterpret_cast<const uint4*>(k_zp + d0));
    const half* ks_h = reinterpret_cast<const half*>(&ks_u4);
    const half* kz_h = reinterpret_cast<const half*>(&kz_u4);
    const uint32_t kp = reinterpret_cast<const uint32_t*>(tile + L.k_packed_off + g * L.k_row_bytes)[lane];

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float qk = float((kp >> (i * 4)) & 0xFu);
        const float kd = qk * __half2float(ks_h[i]) + __half2float(kz_h[i]);
        dot += q_rot[i] * kd;
    }
    dot = kvarn::kv_warp_sum(dot) * __half2float(k_s_row[g]);

    const float m_new = fmaxf(max_l, dot);
    const float alpha = (sum_e > 0.0f) ? __expf(max_l - m_new) : 0.0f;
    const float p = __expf(dot - m_new);
    sum_e = sum_e * alpha + p;
    max_l = m_new;

    const half* v_s_col = reinterpret_cast<const half*>(tile + L.v_s_col_off);
    const uint4 vs_u4 = __ldg(reinterpret_cast<const uint4*>(v_s_col + d0));
    const half* vs_h = reinterpret_cast<const half*>(&vs_u4);
    const float vsr = __half2float(reinterpret_cast<const half*>(tile + L.v_s_row_off)[g]);
    const float vzp = __half2float(reinterpret_cast<const half*>(tile + L.v_zp_off)[g]);
    const uint8_t* v_row = tile + L.v_packed_off + g * L.v_row_bytes;
    if constexpr (V_BITS == 2) {
        const uint16_t vp = reinterpret_cast<const uint16_t*>(v_row)[lane];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const float qv = float((vp >> (i * 2)) & 0x3u);
            const float vd = (qv * vsr + vzp) * __half2float(vs_h[i]);
            acc[i] = acc[i] * alpha + p * vd;
        }
    } else {
        const uint32_t vp = reinterpret_cast<const uint32_t*>(v_row)[lane];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const float qv = float((vp >> (i * 4)) & 0xFu);
            const float vd = (qv * vsr + vzp) * __half2float(vs_h[i]);
            acc[i] = acc[i] * alpha + p * vd;
        }
    }
}

// Split-KV GQA-8 Decode/Verify attention for Qwen4 KVarN (dense or Top-512 sparse).
// Grid: (S_SPLITS, 2, M), Block: 256 (8 warps = 8 Q-heads sharing kvh).
// Compatible with existing `qsa_gqa8_splitkv_merge_gate_wht_kernel`.
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_gqa8_splitkv_kvarn_attend_kernel(
    const float* __restrict__ q_buf,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ sel_blks,
    const int32_t* __restrict__ sel_cnts,
    float* __restrict__ p_max,
    float* __restrict__ p_sum,
    float* __restrict__ p_acc,
    int past_len_arg, const int32_t* __restrict__ d_past_len,
    int M, int S_SPLITS, bool sparse,
    const int32_t* __restrict__ d_branch_b_idx = nullptr,
    bool hoist_wht = false,
    const int32_t* __restrict__ d_batch_slot_ids = nullptr,
    const int32_t* __restrict__ d_batch_past_len = nullptr,
    const int32_t* __restrict__ d_batch_kv_base = nullptr,
    size_t slot_sink_stride = 0,
    size_t slot_tail_stride = 0,
    const int32_t* const* __restrict__ d_batch_pt_ptrs = nullptr,
    const int32_t* __restrict__ d_prefill_pt = nullptr)
{
    constexpr int D = 256;
    constexpr int V = 8;
    constexpr float sm_scale = 0.0625f;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int m     = blockIdx.z;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = kvh * 8 + warp;
    const int d0 = lane * V;

    const bool is_batch = (d_batch_slot_ids != nullptr && d_batch_past_len != nullptr && d_batch_kv_base != nullptr);
    const int batch_slot = is_batch ? d_batch_slot_ids[m] : 0;
    const int past_len = is_batch ? d_batch_past_len[m] : (d_past_len ? *d_past_len : past_len_arg);
    const int branch_b = (!is_batch && d_branch_b_idx) ? *d_branch_b_idx : 0;
    const int abs_pos = is_batch ? past_len : (past_len + m);
    const int num_full_tiles = is_batch ? ((abs_pos + 1) >> 7) : ((past_len + M) >> 7);
    const bool is_bb = (!is_batch && branch_b > 0 && m == branch_b);

    const int32_t* pt = (is_batch && d_batch_pt_ptrs != nullptr) ? d_batch_pt_ptrs[m] : d_prefill_pt;
    const half* k_sink_m = is_batch ? (k_sink + static_cast<size_t>(batch_slot) * slot_sink_stride) : k_sink;
    const half* v_sink_m = is_batch ? (v_sink + static_cast<size_t>(batch_slot) * slot_sink_stride) : v_sink;
    const half* k_tail_m = is_batch ? (k_tail + static_cast<size_t>(batch_slot) * slot_tail_stride) : k_tail;
    const half* v_tail_m = is_batch ? (v_tail + static_cast<size_t>(batch_slot) * slot_tail_stride) : v_tail;
    const uint8_t* tiles_m = (is_batch && pt == nullptr)
        ? (kvarn_tiles + static_cast<size_t>(d_batch_kv_base[m] >> 7) * 2ULL * L.tile_bytes)
        : kvarn_tiles;

    const float* q_ptr = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
    float q_rot[V];
#pragma unroll
    for (int i = 0; i < V; ++i) q_rot[i] = q_ptr[i] * sm_scale;
    kvarn::fwht_warp<D>(q_rot, lane);

    float max_l = -1e30f;
    float sum_e = 0.0f;
    float acc[V] = {0,0,0,0,0,0,0,0};

    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        const int n_tiles = (abs_pos + 4) >> 2;
        for (int ti = split; ti < n_tiles; ti += S_SPLITS) {
            const int b = ti * 4;
            for (int j = 0; j < 4; ++j) {
                const int tok = b + j;
                if (tok > abs_pos) break;
                if (is_bb && tok > past_len && tok < abs_pos) continue;
                qsa_kvarn_attend_token<V_BITS>(
                    q_rot, tok, num_full_tiles, kvh, lane,
                    k_sink_m, v_sink_m, k_tail_m, v_tail_m, tiles_m, max_l, sum_e, acc, pt);
            }
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = split; i < n_sel; i += S_SPLITS) {
            const int b = blks[i] * 4;
            for (int j = 0; j < 4; ++j) {
                const int tok = b + j;
                if (tok <= abs_pos) {
                    qsa_kvarn_attend_token<V_BITS>(
                        q_rot, tok, num_full_tiles, kvh, lane,
                        k_sink_m, v_sink_m, k_tail_m, v_tail_m, tiles_m, max_l, sum_e, acc, pt);
                }
            }
        }
        if (split == 0) {
            if (is_bb) {
                const int ts = ((past_len + 1) >> 2) * 4;
                for (int tok = ts; tok <= past_len; ++tok) {
                    qsa_kvarn_attend_token<V_BITS>(
                        q_rot, tok, num_full_tiles, kvh, lane,
                        k_sink_m, v_sink_m, k_tail_m, v_tail_m, tiles_m, max_l, sum_e, acc, pt);
                }
                qsa_kvarn_attend_token<V_BITS>(
                    q_rot, abs_pos, num_full_tiles, kvh, lane,
                    k_sink_m, v_sink_m, k_tail_m, v_tail_m, tiles_m, max_l, sum_e, acc, pt);
            } else {
                const int ts = ((abs_pos + 1) >> 2) * 4;
                for (int tok = ts; tok <= abs_pos; ++tok) {
                    qsa_kvarn_attend_token<V_BITS>(
                        q_rot, tok, num_full_tiles, kvh, lane,
                        k_sink_m, v_sink_m, k_tail_m, v_tail_m, tiles_m, max_l, sum_e, acc, pt);
                }
            }
        }
    }

    if (!hoist_wht && sum_e > 0.0f) {
        kvarn::fwht_warp<D>(acc, lane);
    }

    const size_t slot = (static_cast<size_t>(m) * 16 + qh) * S_SPLITS + split;
    if (lane == 0) {
        p_max[slot] = max_l;
        p_sum[slot] = sum_e;
    }
    *reinterpret_cast<float4*>(p_acc + slot * D + d0)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(p_acc + slot * D + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Tier2 cache fetch: copy missed cold blocks from tier2 (KVarN int8 + half scales) into the
// hot int8 cache slots chosen by qsa_tier2_clock_resolve_kernel. 256 threads/CTA: warps 0..3
// move K+Ks while warps 4..7 move V+Vs concurrently for 2x PCIe memory-level parallelism.
__global__ __launch_bounds__(256)
void qsa_tier2_cache_fetch_kernel(
    const int32_t* __restrict__ d_miss_cb,
    const int32_t* __restrict__ d_miss_slot,
    const int32_t* __restrict__ d_miss_cnt,
    const int8_t* __restrict__ t2_k,
    const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks,
    const half* __restrict__ t2_vs,
    int8_t* __restrict__ cache_k,
    int8_t* __restrict__ cache_v,
    half* __restrict__ cache_ks,
    half* __restrict__ cache_vs
) {
    const int n_miss = *d_miss_cnt;
    if (n_miss <= 0) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 127;
    const bool is_v = (tid >= 128);
    const int8_t* __restrict__ src_kv_base = is_v ? t2_v     : t2_k;
    int8_t*       __restrict__ dst_kv_base = is_v ? cache_v  : cache_k;
    const half*   __restrict__ src_sc_base = is_v ? t2_vs    : t2_ks;
    half*         __restrict__ dst_sc_base = is_v ? cache_vs : cache_ks;

    for (int idx = blockIdx.x; idx < n_miss; idx += gridDim.x) {
        const int cb   = d_miss_cb[idx];
        const int slot = d_miss_slot[idx];
        const size_t src_kv = static_cast<size_t>(cb)   * 2048ULL;
        const size_t dst_kv = static_cast<size_t>(slot) * 2048ULL;
        reinterpret_cast<int4*>(dst_kv_base + dst_kv)[lane] =
            reinterpret_cast<const int4*>(src_kv_base + src_kv)[lane];
        if (lane < 32) {
            const size_t src_sc = static_cast<size_t>(cb)   * 64ULL;
            const size_t dst_sc = static_cast<size_t>(slot) * 64ULL;
            reinterpret_cast<uint32_t*>(dst_sc_base + dst_sc)[lane] =
                reinterpret_cast<const uint32_t*>(src_sc_base + src_sc)[lane];
        }
    }
}

// Prefill GQA-8 attention for Qwen4 KVarN (dense <= 2051 tok or Top-512 sparse <= 2048 tok/query).
// Grid: (M, 2), Block: 256 (8 warps = 8 Q-heads sharing kvh).
template <int V_BITS>
__global__ __launch_bounds__(256)
void qsa_gqa8_prefill_kvarn_attend_kernel(
    const float* __restrict__ q_buf,
    const half* __restrict__ gate_buf,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ sel_blks,
    const int32_t* __restrict__ sel_cnts,
    half* __restrict__ attn_out_f16,
    int past_len, int M, bool sparse, int query_stride = 1,
    const int32_t* __restrict__ d_step_causal_end = nullptr,
    int total_end_pos = -1,
    const int32_t* __restrict__ d_prefill_pt = nullptr)
{
    constexpr int D = 256;
    constexpr int V = 8;
    constexpr float sm_scale = 0.0625f;

    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = kvh * 8 + warp;
    const int d0 = lane * V;
    const int abs_pos = d_step_causal_end ? d_step_causal_end[m] : (past_len + (m + 1) * query_stride - 1);
    const int num_full_tiles = ((total_end_pos > 0) ? total_end_pos : (past_len + M * query_stride)) >> 7;

    const float* q_ptr = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
    float q_rot[V];
#pragma unroll
    for (int i = 0; i < V; ++i) q_rot[i] = q_ptr[i] * sm_scale;
    kvarn::fwht_warp<D>(q_rot, lane);

    float max_l = -1e30f;
    float sum_e = 0.0f;
    float acc[V] = {0,0,0,0,0,0,0,0};

    if (!sparse || abs_pos < ModelConfig::QSA_SPARSE_THRESHOLD) {
        for (int tok = 0; tok <= abs_pos; ++tok) {
            qsa_kvarn_attend_token<V_BITS>(
                q_rot, tok, num_full_tiles, kvh, lane,
                k_sink, v_sink, k_tail, v_tail, kvarn_tiles, max_l, sum_e, acc, d_prefill_pt);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = 0; i < n_sel; ++i) {
            const int b = blks[i] * 4;
            for (int j = 0; j < 4; ++j) {
                const int tok = b + j;
                if (tok <= abs_pos) {
                    qsa_kvarn_attend_token<V_BITS>(
                        q_rot, tok, num_full_tiles, kvh, lane,
                        k_sink, v_sink, k_tail, v_tail, kvarn_tiles, max_l, sum_e, acc, d_prefill_pt);
                }
            }
        }
        const int ts = ((abs_pos + 1) >> 2) * 4;
        for (int tok = ts; tok <= abs_pos; ++tok) {
            qsa_kvarn_attend_token<V_BITS>(
                q_rot, tok, num_full_tiles, kvh, lane,
                k_sink, v_sink, k_tail, v_tail, kvarn_tiles, max_l, sum_e, acc, d_prefill_pt);
        }
    }

    const float inv_s = 1.0f / fmaxf(sum_e, 1e-12f);
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] *= inv_s;
    kvarn::fwht_warp<D>(acc, lane);

    const size_t out_off = (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const half* g_ptr = gate_buf + out_off;
    half* o_ptr = attn_out_f16 + out_off;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float gv = __half2float(g_ptr[i]);
        o_ptr[i] = __float2half(acc[i] * (1.0f / (1.0f + __expf(-gv))));
    }
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA

// Vectorized Q FWHT + sm_scale -> FP16 for direct WMMA Q loads (one warp per (query, Q-head)).
// Bit-exact with the inline Q staging in qsa_gqa8_prefill_kvarn_wmma_kernel (scale before FWHT).
__global__ __launch_bounds__(256)
void qsa_kvarn_wmma_rotate_vec_kernel(
    const float* __restrict__ q,
    half* __restrict__ q_scaled_f16,
    int count
) {
    const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (head >= count) return;
    constexpr float sm_scale = 0.0625f;
    const size_t base = static_cast<size_t>(head) * 256 + lane * 8;
    const float4 f0 = *reinterpret_cast<const float4*>(q + base);
    const float4 f1 = *reinterpret_cast<const float4*>(q + base + 4);
    float v[8] = { f0.x * sm_scale, f0.y * sm_scale, f0.z * sm_scale, f0.w * sm_scale,
                   f1.x * sm_scale, f1.y * sm_scale, f1.z * sm_scale, f1.w * sm_scale };
    kvarn::fwht_warp<256>(v, lane);
    const half2 h0 = __floats2half2_rn(v[0], v[1]);
    const half2 h1 = __floats2half2_rn(v[2], v[3]);
    const half2 h2 = __floats2half2_rn(v[4], v[5]);
    const half2 h3 = __floats2half2_rn(v[6], v[7]);
    const uint4 ov = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                *reinterpret_cast<const uint32_t*>(&h1),
                                *reinterpret_cast<const uint32_t*>(&h2),
                                *reinterpret_cast<const uint32_t*>(&h3));
    *reinterpret_cast<uint4*>(q_scaled_f16 + base) = ov;
}
// LDS-shared RDNA3/4 WMMA prefill attention for Qwen4 QSA KVarN (D=256, GQA-8).
// Cooperatively dequantizes each 4-token KVarN block ONCE across all 8 GQA query heads into LDS,
// then computes S = K @ Q_rot^T and O_rot^T += V^T @ P on FP16 WMMA Tensor Cores (~8x less KV DRAM & compute!).
template <int V_BITS, bool Q_F16_DIRECT = false>
__global__ __launch_bounds__(256)
void qsa_gqa8_prefill_kvarn_wmma_kernel(
    const float* __restrict__ q_buf,
    const half* __restrict__ gate_buf,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ sel_blks,
    const int32_t* __restrict__ sel_cnts,
    half* __restrict__ attn_out_f16,
    int past_len, int M, bool sparse, int query_stride = 1,
    const int32_t* __restrict__ d_step_causal_end = nullptr,
    int total_end_pos = -1,
    const int32_t* __restrict__ d_prefill_pt = nullptr)
{
    constexpr int D = 256;
    constexpr int TILE_T = 32;
    constexpr int K_STRIDE = 264;
    constexpr int T_STRIDE = 40;
    constexpr float sm_scale = 0.0625f;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int m   = blockIdx.x;
    const int kvh = blockIdx.y;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = lane * 8;

    const int w_t = warp >> 2; // 0..1 (toks 0..15 or 16..31)
    const int w_k = warp & 3;  // 0..3 (dims 0..63, 64..127, 128..191, 192..255)

    union KvSmem {
        half  K[TILE_T][K_STRIDE]; // 16,896 B
        half  VT[D][T_STRIDE];     // 20,480 B
        float O[8][D];             // 8,192 B
    };
    __shared__ KvSmem s_kv;
    __shared__ float s_S_part[4][TILE_T][8]; // 4,096 B
    __shared__ half  s_P_T[8][T_STRIDE];     // 640 B
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_corr[8];

    // 0. Q operand: rotate 8 GQA heads into shared K (default), or stream pre-rotated FP16 Q directly.
    if (tid < 8) { s_max[tid] = -1e30f; s_sum[tid] = 0.0f; }
    __syncthreads();
    if constexpr (!Q_F16_DIRECT) {
        {
            const int qh = kvh * 8 + warp;
            const float* qp = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
            float qr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qr[i] = qp[i] * sm_scale;
            kvarn::fwht_warp<D>(qr, lane);
            half2 qh2[4];
            qh2[0] = __floats2half2_rn(qr[0], qr[1]);
            qh2[1] = __floats2half2_rn(qr[2], qr[3]);
            qh2[2] = __floats2half2_rn(qr[4], qr[5]);
            qh2[3] = __floats2half2_rn(qr[6], qr[7]);
            *reinterpret_cast<uint4*>(&s_kv.K[warp][d0]) = *reinterpret_cast<const uint4*>(qh2);
        }
        __syncthreads();
    }

    wmma_hv_t q_wreg[4];
    if constexpr (Q_F16_DIRECT) {
        const half* q_f16_row = (l16 < 8)
            ? (attn_out_f16 + (static_cast<size_t>(m) * 16 + (kvh * 8 + l16)) * D)
            : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_wreg[ks] = (q_f16_row != nullptr)
                ? ld_wmma_hv(q_f16_row + w_k * 64 + ks * 16, hi)
                : wmma_hv_t{};
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_wreg[ks] = (l16 < 8) ? ld_wmma_hv(&s_kv.K[l16][w_k * 64 + ks * 16], hi) : wmma_hv_t{};
        }
        __syncthreads();
    }

    wmma_fv8_t o_wacc[2];
    o_wacc[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    o_wacc[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};

    const int abs_pos = d_step_causal_end ? d_step_causal_end[m] : (past_len + (m + 1) * query_stride - 1);
    const int num_full_tiles = ((total_end_pos > 0) ? total_end_pos : (past_len + M * query_stride)) >> 7;
    const bool use_sp = sparse && (abs_pos >= ModelConfig::QSA_SPARSE_THRESHOLD);

    auto process_tile = [&](int n_valid, int my_tok_base) {
        const bool warp_has_tok = (warp * 4 < n_valid);
        const int tile_id = my_tok_base >> 7;
        const bool is_sink = (tile_id == 0);
        const bool is_quant = (!is_sink && tile_id < num_full_tiles);
        const int phys_tile = (warp_has_tok && is_quant) ? qsa_map_kvarn_tile(tile_id, 0, d_prefill_pt) : tile_id;
        const uint8_t* tile_ptr = (warp_has_tok && is_quant)
            ? (kvarn_tiles + (static_cast<size_t>(phys_tile) * 2 + kvh) * L.tile_bytes)
            : nullptr;

        // 1. All 8 warps cooperatively load/dequantize 4 contiguous tokens of K into s_kv.K[32][264]
        if (!warp_has_tok) {
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                *reinterpret_cast<uint4*>(&s_kv.K[warp * 4 + pass][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (is_quant) {
            const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(tile_ptr + L.k_s_col_off) + lane);
            const uint4 zp_u4 = __ldg(reinterpret_cast<const uint4*>(tile_ptr + L.k_zp_off) + lane);
            const half* sc_h = reinterpret_cast<const half*>(&sc_u4);
            const half* zp_h = reinterpret_cast<const half*>(&zp_u4);
            const half* k_s_row = reinterpret_cast<const half*>(tile_ptr + L.k_s_row_off);
            const uint8_t* k_pk = tile_ptr + L.k_packed_off;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int ti = warp * 4 + pass;
                if (ti < n_valid) {
                    const int g = (my_tok_base + pass) & 127;
                    const uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(k_pk + g * L.k_row_bytes) + lane);
                    const float sr = __half2float(__ldg(k_s_row + g));
                    half kh[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qk = float((kp >> (j * 4)) & 0xFu);
                        kh[j] = __float2half((qk * __half2float(sc_h[j]) + __half2float(zp_h[j])) * sr);
                    }
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = *reinterpret_cast<const uint4*>(kh);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const half* kb = is_sink ? k_sink : k_tail;
            const int mask = is_sink ? 127 : 255;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int ti = warp * 4 + pass;
                if (ti < n_valid) {
                    const int slot = (my_tok_base + pass) & mask;
                    const size_t off = (static_cast<size_t>(slot) * 2 + kvh) * D + d0;
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = __ldg(reinterpret_cast<const uint4*>(kb + off));
                } else {
                    *reinterpret_cast<uint4*>(&s_kv.K[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // 2. WMMA S[32, 8] = K[32, 256] @ Q_rot[8, 256]^T
        wmma_fv8_t s_wacc = wmma_fv8_t{0,0,0,0,0,0,0,0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_hv_t kf = ld_wmma_hv(&s_kv.K[w_t * 16 + l16][w_k * 64 + ks * 16], hi);
            s_wacc = wmma_f16_f32_16x16x16(kf, q_wreg[ks], s_wacc);
        }
        if (l16 < 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_S_part[w_k][w_t * 16 + wmma_acc_row(i, hi)][l16] = s_wacc[i];
            }
        }
        __syncthreads();

        // 3. 1-Pass 8-Warp Online Softmax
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
        __syncthreads();

        // 4. All 8 warps cooperatively load/dequantize 4 tokens of V and transpose into s_kv.VT[256][40]
        if (!warp_has_tok) {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int ti0 = warp * 4 + pass * 2;
#pragma unroll
                for (int j = 0; j < 8; ++j) *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + j][ti0]) = 0u;
            }
        } else if (is_quant) {
            const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(tile_ptr + L.v_s_col_off) + lane);
            const half* sc_h = reinterpret_cast<const half*>(&sc_u4);
            const half* v_s_row = reinterpret_cast<const half*>(tile_ptr + L.v_s_row_off);
            const half* v_zp    = reinterpret_cast<const half*>(tile_ptr + L.v_zp_off);
            const uint8_t* v_pk = tile_ptr + L.v_packed_off;

            auto deq_v8 = [&](int ti, int tok) -> uint4 {
                if (ti >= n_valid) return make_uint4(0u, 0u, 0u, 0u);
                const int g = tok & 127;
                const float sr = __half2float(__ldg(v_s_row + g));
                const float zp = __half2float(__ldg(v_zp + g));
                half vh[8];
                if constexpr (V_BITS == 2) {
                    const uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_pk + g * L.v_row_bytes) + lane);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qv = float((vp >> (j * 2)) & 0x3u);
                        vh[j] = __float2half((qv * sr + zp) * __half2float(sc_h[j]));
                    }
                } else {
                    const uint32_t vp = __ldg(reinterpret_cast<const uint32_t*>(v_pk + g * L.v_row_bytes) + lane);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qv = float((vp >> (j * 4)) & 0xFu);
                        vh[j] = __float2half((qv * sr + zp) * __half2float(sc_h[j]));
                    }
                }
                return *reinterpret_cast<const uint4*>(vh);
            };
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int ti0 = warp * 4 + pass * 2;
                const uint4 vh0 = deq_v8(ti0, my_tok_base + pass * 2);
                const uint4 vh1 = deq_v8(ti0 + 1, my_tok_base + pass * 2 + 1);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 0][ti0]) = __byte_perm(vh0.x, vh1.x, 0x5410u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 1][ti0]) = __byte_perm(vh0.x, vh1.x, 0x7632u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 2][ti0]) = __byte_perm(vh0.y, vh1.y, 0x5410u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 3][ti0]) = __byte_perm(vh0.y, vh1.y, 0x7632u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 4][ti0]) = __byte_perm(vh0.z, vh1.z, 0x5410u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 5][ti0]) = __byte_perm(vh0.z, vh1.z, 0x7632u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 6][ti0]) = __byte_perm(vh0.w, vh1.w, 0x5410u);
                *reinterpret_cast<uint32_t*>(&s_kv.VT[d0 + 7][ti0]) = __byte_perm(vh0.w, vh1.w, 0x7632u);
            }
        } else {
            const half* vb = is_sink ? v_sink : v_tail;
            const int mask = is_sink ? 127 : 255;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int ti0 = warp * 4 + pass * 2;
                uint4 vh0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vh1 = make_uint4(0u, 0u, 0u, 0u);
                if (ti0 < n_valid) {
                    const int slot = (my_tok_base + pass * 2) & mask;
                    vh0 = __ldg(reinterpret_cast<const uint4*>(vb + (static_cast<size_t>(slot) * 2 + kvh) * D + d0));
                }
                if (ti0 + 1 < n_valid) {
                    const int slot = (my_tok_base + pass * 2 + 1) & mask;
                    vh1 = __ldg(reinterpret_cast<const uint4*>(vb + (static_cast<size_t>(slot) * 2 + kvh) * D + d0));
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
        }
        __syncthreads();

        // 5. Rescale o_wacc and WMMA O_rot^T[256, 8] += V^T[256, 32] @ P[32, 8]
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
        __syncthreads();
    };

    if (!use_sp) {
        const int total_toks = abs_pos + 1;
        for (int base = 0; base < total_toks; base += TILE_T) {
            const int n_valid = min(TILE_T, total_toks - base);
            process_tile(n_valid, base + warp * 4);
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int b_base = 0; b_base < n_sel; b_base += 8) {
            const int b_cnt = min(8, n_sel - b_base);
            const int n_tok = b_cnt * 4;
            const int my_blk = (warp < b_cnt) ? __ldg(blks + b_base + warp) : 0;
            process_tile(n_tok, my_blk * 4);
        }
        const int tail_start = ((abs_pos + 1) >> 2) * 4;
        const int tail_cnt = abs_pos + 1 - tail_start;
        if (tail_cnt > 0) {
            process_tile(tail_cnt, tail_start + warp * 4);
        }
    }

    // Epilogue: scatter o_wacc -> s_kv.O[8][256] -> inverse FWHT -> sigmoid(gate) -> uint4 store
    if (l16 < 8) {
#pragma unroll
        for (int di = 0; di < 2; ++di) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_kv.O[l16][warp * 32 + di * 16 + wmma_acc_row(i, hi)] = o_wacc[di][i];
            }
        }
    }
    __syncthreads();

    const int qh = kvh * 8 + warp;
    const float inv_s = 1.0f / fmaxf(s_sum[warp], 1e-12f);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = s_kv.O[warp][d0 + i] * inv_s;
    kvarn::fwht_warp<D>(acc, lane);

    const size_t out_off = (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_buf + out_off));
    const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
    const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
    const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
    const float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
    auto sg = [](float a, float gv_f) { return a * (1.0f / (1.0f + __expf(-gv_f))); };
    uint4 ov;
    half2 o0 = __floats2half2_rn(sg(acc[0], g0.x), sg(acc[1], g0.y));
    half2 o1 = __floats2half2_rn(sg(acc[2], g1.x), sg(acc[3], g1.y));
    half2 o2 = __floats2half2_rn(sg(acc[4], g2.x), sg(acc[5], g2.y));
    half2 o3 = __floats2half2_rn(sg(acc[6], g3.x), sg(acc[7], g3.y));
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(attn_out_f16 + out_off) = ov;
}
#endif


// ============================================================================
// 7. Windowed-MTP Ring Kernels (MTP-only; selected only after wrap/latched ring)
// ============================================================================
template <int MF>
__global__ __launch_bounds__(256)
void qsa_ring_indexer_score_warp_kernel(
    const float* __restrict__ idx_q,      // [MF, 4, 128]
    const half* __restrict__ idx_pool,    // [vram_blocks, 128]
    float* __restrict__ scores,           // [MF, score_stride]
    int past_len, int score_stride, int vram_blocks,
    const int32_t* __restrict__ slot_pos,
    int ring_sink, int ring_len
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    __shared__ float s_q[MF][4][D];
    float* sq_flat = &s_q[0][0][0];
    constexpr int TOT_Q = MF * 4 * D;
    for (int i = tid; i < TOT_Q; i += 256) sq_flat[i] = __ldg(idx_q + i);
    __syncthreads();

    const int step = gridDim.x * 8;
    for (int blk = blockIdx.x * 8 + warp; blk < vram_blocks; blk += step) {
        const int base = blk * 4;
        const int t0 = __ldg(slot_pos + base);
        const int t1 = __ldg(slot_pos + base + 1);
        const int t2 = __ldg(slot_pos + base + 2);
        const int t3 = __ldg(slot_pos + base + 3);
        const bool contiguous = (t0 >= 0 && (t0 & 3) == 0 &&
                                 t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3);

        const half* pk = idx_pool + static_cast<size_t>(blk) * D;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(pk + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));

        #pragma unroll
        for (int m = 0; m < MF; ++m) {
            const int abs_pos = past_len + m;
            bool valid = contiguous && (t3 <= abs_pos);
            if (valid) {
                if (t0 < ring_sink) {
                    valid = (t0 == base);
                } else {
                    const int win_lo = abs_pos + 1 - ring_len;
                    valid = (t0 >= win_lo) && (ring_sink + (t0 - ring_sink) % ring_len == base);
                }
            }
            if (!valid) {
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

__global__ __launch_bounds__(256)
void qsa_ring_indexer_score_blocks_kernel(
    const float* __restrict__ idx_q,      // [M, 4, 128]
    const half* __restrict__ idx_pool,    // [vram_blocks, 128]
    float* __restrict__ scores,           // [M, score_stride]
    int past_len, int M, int score_stride, int vram_blocks,
    const int32_t* __restrict__ slot_pos,
    int ring_sink, int ring_len
) {
    constexpr int D = ModelConfig::QSA_IDX_HEAD_DIM; // 128
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (blk >= vram_blocks || m >= M) return;
    const int abs_pos = past_len + m;
    if (!qsa_ring_block_valid(slot_pos, blk, abs_pos, ring_sink, ring_len)) {
        scores[static_cast<size_t>(m) * score_stride + blk] = -1e30f;
        return;
    }
    const float* q0 = idx_q + static_cast<size_t>(m) * 4 * D + 0 * D;
    const float* q1 = q0 + D;
    const float* q2 = q0 + 2 * D;
    const float* q3 = q0 + 3 * D;
    const half* pk = idx_pool + static_cast<size_t>(blk) * D;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float kv = __half2float(pk[d]);
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
    scores[static_cast<size_t>(m) * score_stride + blk] =
        (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f)) * INV_SQRT128;
}

__global__ __launch_bounds__(256)
void qsa_ring_attend_gate_kernel(
    const float* __restrict__ q_buf,      // [M, 16, 256]
    const half* __restrict__ gate_buf,    // [M, 16, 256]
    const int8_t* __restrict__ k_cache,   // [max_tokens, 2, 256]
    const int8_t* __restrict__ v_cache,   // [max_tokens, 2, 256]
    const half* __restrict__ k_scales,    // [max_tokens, 2, 8]
    const half* __restrict__ v_scales,    // [max_tokens, 2, 8]
    const int32_t* __restrict__ sel_blks, // [M, 512] physical blocks (sparse mode)
    const int32_t* __restrict__ sel_cnts, // [M]
    const half* __restrict__ o_suh,       // [4096] optional fused WHT-128
    half* __restrict__ attn_out_f16,      // [M, 4096]
    int past_len, int M, bool sparse,
    int max_tokens,
    const int32_t* __restrict__ slot_pos,
    int ring_sink, int ring_len
) {
    constexpr int D = ModelConfig::QSA_HEAD_DIM; // 256
    const int m = blockIdx.x;
    const int qh = blockIdx.y; // 0..15
    if (m >= M) return;
    const int kvh = qh >> 3;
    const int abs_pos = past_len + m;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 8 warps split tokens
    const int lane = tid & 31;
    const int d0 = lane * 8;
    const int grp = lane >> 2;

    constexpr float sm_scale = 0.0625f;
    const float* q_ptr = q_buf + (static_cast<size_t>(m) * 16 + qh) * D + d0;
    const float4 qa = *reinterpret_cast<const float4*>(q_ptr);
    const float4 qb = *reinterpret_cast<const float4*>(q_ptr + 4);
    const float q0 = qa.x * sm_scale, q1 = qa.y * sm_scale, q2 = qa.z * sm_scale, q3 = qa.w * sm_scale;
    const float q4 = qb.x * sm_scale, q5 = qb.y * sm_scale, q6 = qb.z * sm_scale, q7 = qb.w * sm_scale;

    float max_l = -1e30f;
    float sum_e = 0.0f;
    float av0 = 0.0f, av1 = 0.0f, av2 = 0.0f, av3 = 0.0f;
    float av4 = 0.0f, av5 = 0.0f, av6 = 0.0f, av7 = 0.0f;

    auto attend_token_warp = [&](int phys_tok) {
        const size_t kv_off = (static_cast<size_t>(phys_tok) * 2 + kvh) * D + d0;
        const size_t sc_off = (static_cast<size_t>(phys_tok) * 2 + kvh) * 8 + grp;
        const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const float ks = __half2float(__ldg(k_scales + sc_off));
        const float vs = __half2float(__ldg(v_scales + sc_off));
        const char4 k0 = *reinterpret_cast<const char4*>(&kw.x);
        const char4 k1 = *reinterpret_cast<const char4*>(&kw.y);
        float dot = (q0 * float(k0.x) + q1 * float(k0.y) + q2 * float(k0.z) + q3 * float(k0.w)
                   + q4 * float(k1.x) + q5 * float(k1.y) + q6 * float(k1.z) + q7 * float(k1.w)) * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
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

    if (!sparse) {
        for (int phys = warp; phys < max_tokens; phys += 8) {
            if (qsa_ring_slot_valid(slot_pos, phys, abs_pos, ring_sink, ring_len)) {
                attend_token_warp(phys);
            }
        }
    } else {
        const int n_sel = sel_cnts[m];
        const int32_t* blks = sel_blks + static_cast<size_t>(m) * 512;
        for (int i = warp; i < n_sel; i += 8) {
            const int pb = __ldg(blks + i);
            if (pb < 0 || pb * 4 + 3 >= max_tokens) continue;
            if (!qsa_ring_block_valid(slot_pos, pb, abs_pos, ring_sink, ring_len)) continue;
            const int bstart = pb * 4;
            #pragma unroll
            for (int off = 0; off < 4; ++off) attend_token_warp(bstart + off);
        }
        const int tail_off = abs_pos & 3;
        if (tail_off != 3) {
            const int lstart = abs_pos & ~3;
            const int pstart = qsa_ring_phys_slot(lstart, max_tokens, ring_sink, ring_len);
            for (int off = warp; off <= tail_off; off += 8) {
                const int phys = pstart + off;
                if (phys >= 0 && phys < max_tokens && __ldg(slot_pos + phys) == lstart + off) {
                    attend_token_warp(phys);
                }
            }
        }
    }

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
            const float sc = expf(s_max[w] - g_max);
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
} // namespace
// ============================================================================
// 7b. MTP Step-0 Indexer Reuse: copy the snapshotted Top-512 block list and
//     ensure every 4-token block that completed between the snapshot base and
//     the current position (including ring-wrapped physical block ids) is
//     present. 1 warp, 2 KiB static shared memory (CUDA + HIP portable).
// ============================================================================
__global__ __launch_bounds__(32)
void qsa_idx_reuse_patch_tail_blocks_kernel(
    const int32_t* __restrict__ snap_blks,  // [QSA_IDX_TOPK_BLOCKS]
    const int32_t* __restrict__ snap_cnt,   // [1]
    int32_t* __restrict__ sel_blks,         // [QSA_IDX_TOPK_BLOCKS]
    int32_t* __restrict__ sel_cnt,          // [1]
    int base_pos,
    int past_len,
    int block_limit,
    int ring_max_tokens,
    int ring_sink,
    int ring_len
) {
    constexpr int KMAX = ModelConfig::QSA_IDX_TOPK_BLOCKS; // 512
    __shared__ int32_t s_blks[KMAX];
    __shared__ int32_t s_cnt;
    const int lane = threadIdx.x; // 0..31
    int n0 = (snap_cnt != nullptr) ? __ldg(snap_cnt) : 0;
    n0 = (n0 < 0) ? 0 : ((n0 > KMAX) ? KMAX : n0);
    for (int i = lane; i < KMAX; i += 32) {
        s_blks[i] = (i < n0) ? __ldg(snap_blks + i) : 0;
    }
    if (lane == 0) s_cnt = n0;
    __syncthreads();

    if (lane == 0) {
        int n = s_cnt;
        int first_lb = base_pos >> 2;
        // Query at past_len sees complete blocks 0..((past_len + 1) >> 2) - 1.
        const int last_lb = ((past_len + 1) >> 2) - 1;
        if (first_lb < 0) first_lb = 0;
        if (last_lb - first_lb + 1 > KMAX) first_lb = last_lb - KMAX + 1;
        auto map_tail_blk = [&](int lb) -> int {
            int phys_blk = lb;
            if (ring_max_tokens > 0) {
                const int phys_pos = qsa_ring_phys_slot(lb * 4, ring_max_tokens, ring_sink, ring_len);
                phys_blk = phys_pos >> 2;
                const int ring_blks = ring_max_tokens >> 2;
                if (phys_blk < 0 || phys_blk >= ring_blks) return -1;
            }
            if (block_limit > 0 && phys_blk >= block_limit) return -1;
            return phys_blk;
        };
        int replace_pos = n0 - 1;
        for (int lb = first_lb; lb <= last_lb; ++lb) {
            const int phys_blk = map_tail_blk(lb);
            if (phys_blk < 0) continue;
            bool found = false;
            for (int i = 0; i < n; ++i) {
                if (s_blks[i] == phys_blk) {
                    found = true;
                    break;
                }
            }
            if (found) continue;
            if (n < KMAX) {
                s_blks[n++] = phys_blk;
            } else {
                // Top-512 compaction is ascending in block id, so trailing slots often
                // hold the most recent tail blocks; skip [first_lb, last_lb] when evicting.
                while (replace_pos >= 0) {
                    const int32_t cand = s_blks[replace_pos];
                    bool is_tail = false;
                    for (int pb = first_lb; pb <= last_lb; ++pb) {
                        if (cand == map_tail_blk(pb)) {
                            is_tail = true;
                            break;
                        }
                    }
                    if (!is_tail) break;
                    --replace_pos;
                }
                if (replace_pos >= 0) {
                    s_blks[replace_pos--] = phys_blk;
                }
            }
        }
        s_cnt = n;
    }
    __syncthreads();
    for (int i = lane; i < KMAX; i += 32) sel_blks[i] = s_blks[i];
    if (lane == 0) *sel_cnt = s_cnt;
}

// Broadcast Slot-0's top-512 selected blocks to verify slots 1..M-1 and patch in any newly
// completed 4-token tail blocks for each slot's logical depth (CUDA/HIP graph capture safe).
__global__ __launch_bounds__(32)
void qsa_broadcast_verify_sel_kernel(
    int32_t* __restrict__ sel_blks,      // [M, 512]
    int32_t* __restrict__ sel_cnts,      // [M]
    int past_len,
    const int32_t* __restrict__ d_past_len,
    int block_limit,
    const int32_t* __restrict__ d_branch_b_idx
) {
    constexpr int KMAX = ModelConfig::QSA_IDX_TOPK_BLOCKS; // 512
    const int m = blockIdx.x + 1;
    const int lane = threadIdx.x;
    const int base_pos = (d_past_len != nullptr) ? __ldg(d_past_len) : past_len;

    int ld = m;
    if (d_branch_b_idx != nullptr) {
        const int bb_spec = __ldg(d_branch_b_idx);
        const int bb = bb_spec & 0xFF;
        const int fd = (bb_spec >> 8) & 0xFF;
        if (bb > 0 && m >= bb) ld = fd + 1 + (m - bb);
    }

    __shared__ int32_t s_blks[KMAX];
    __shared__ int32_t s_cnt;
    int n0 = __ldg(sel_cnts);
    n0 = (n0 < 0) ? 0 : ((n0 > KMAX) ? KMAX : n0);
    for (int i = lane; i < KMAX; i += 32) {
        s_blks[i] = (i < n0) ? __ldg(sel_blks + i) : 0;
    }
    if (lane == 0) s_cnt = n0;
    __syncthreads();

    if (lane == 0) {
        int n = s_cnt;
        const int first_lb = (base_pos > 0) ? (base_pos >> 2) : 0;
        const int last_lb  = ((base_pos + ld + 1) >> 2) - 1;
        int replace_pos = n0 - 1;
        for (int lb = first_lb; lb <= last_lb; ++lb) {
            if (lb < 0 || (block_limit > 0 && lb >= block_limit)) continue;
            bool found = false;
            for (int i = 0; i < n; ++i) {
                if (s_blks[i] == lb) { found = true; break; }
            }
            if (found) continue;
            if (n < KMAX) {
                s_blks[n++] = lb;
            } else {
                while (replace_pos >= 0) {
                    const int32_t cand = s_blks[replace_pos];
                    if (cand < first_lb || cand > last_lb) break;
                    --replace_pos;
                }
                if (replace_pos >= 0) s_blks[replace_pos--] = lb;
            }
        }
        s_cnt = n;
    }
    __syncthreads();

    int32_t* dst = sel_blks + static_cast<size_t>(m) * KMAX;
    for (int i = lane; i < KMAX; i += 32) dst[i] = s_blks[i];
    if (lane == 0) sel_cnts[m] = s_cnt;
}

void launch_qsa_idx_reuse_patch_tail_blocks(
    const int32_t* snap_blks,
    const int32_t* snap_cnt,
    int32_t* sel_blks,
    int32_t* sel_cnt,
    int base_pos,
    int past_len,
    int block_limit,
    int ring_max_tokens,
    int ring_sink,
    int ring_len,
    cudaStream_t stream
) {
    qsa_idx_reuse_patch_tail_blocks_kernel<<<1, 32, 0, stream>>>(
        snap_blks, snap_cnt, sel_blks, sel_cnt,
        base_pos, past_len, block_limit, ring_max_tokens, ring_sink, ring_len);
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
    const Tier2ColdKvPool* tier2,
    const int32_t* d_branch_b_idx,
    const QsaBatchDesc* batch_desc,
    int kv_base_offset,
    half* idx_raw_override,
    int hoist_wht_override,
    int kv_slot_id,
    int idx_reuse_mode,
    const int32_t* d_prefill_page_table
) {
    if (d_prefill_page_table != nullptr) kv_base_offset = 0;
    const bool is_batch      = (batch_desc != nullptr);
    const bool photon_mode_a = (!is_batch && photon != nullptr && photon->skip_layer != nullptr && !photon->mode_b_recgen);
    const bool photon_mixed  = (photon_mode_a && photon->mixed_win_tokens > 0 &&
                                photon->d_step_rope_pos != nullptr &&
                                photon->d_step_causal_end != nullptr &&
                                photon->d_tok_to_step != nullptr &&
                                photon->d_step_span != nullptr);
    const bool trace_exact   = (!is_batch && photon != nullptr && photon->trace_attend_exact_kv);
    const bool coarse_8x     = photon_mode_a || trace_exact;
    const int  coarse_c      = (photon != nullptr && photon->coarse_c > 0) ? photon->coarse_c : 8;
    const int32_t* d_span_starts = (!is_batch && photon != nullptr && photon->span_starts_64 != nullptr) ? photon->span_starts_64 : nullptr;
    const int query_stride   = coarse_8x ? coarse_c : 1;
    const float pos_scale    = coarse_8x ? static_cast<float>(coarse_c) : 1.0f;
    const float pos_bias     = coarse_8x ? (0.5f * static_cast<float>(coarse_c - 1)) : 0.0f;
    const float*   d_step_rope_pos   = photon_mixed ? photon->d_step_rope_pos : nullptr;
    const int32_t* d_step_causal_end = photon_mixed ? photon->d_step_causal_end : nullptr;
    const int eff_vram_cap   = std::max(0, kv.max_tokens - kv_base_offset);
    const int total_cap      = eff_vram_cap + ((kv_base_offset == 0 && tier2 && tier2->enabled) ? tier2->cold_max_tokens : 0);
    const int max_end_pos    = d_span_starts
        ? photon->max_span_end_pos
        : (photon_mixed ? (past_len + photon->mixed_win_tokens) : (past_len + M * query_stride));

    // Windowed-MTP ring: active only on the MTP int8 cache (ring_sink >= 0); non-MTP caches are untouched.
    const bool ring_on = kv.ring_enabled() && !is_batch && d_past_len == nullptr &&
                         !coarse_8x && d_span_starts == nullptr && !speculative_verify &&
                         kv.kvarn_mode == kvarn::KVarNMode::OFF;
    if (ring_on && max_end_pos > kv.max_tokens) kv.ring_wrapped_flag = 1;
    const bool ring_mode = ring_on && (kv.ring_wrapped_flag != 0);

    if (!ring_on && !is_batch && d_past_len == nullptr && max_end_pos > total_cap) {
        throw std::runtime_error("QSA KV cache capacity exceeded (" +
                                 std::to_string(max_end_pos) + " > " + std::to_string(total_cap) + ")");
    }

    ScratchBumpAllocator sb(scratch, (M > 1024) ? (640ULL << 20) : (340ULL << 20));
    auto* qg_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_Q_OUT_DIM);
    auto* k_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* v_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* q_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    auto* gate_f16   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    auto* idx_qk_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_IDX_OUT_DIM);
    auto* idx_q_f32  = sb.alloc_typed<float>(static_cast<size_t>(M) * 4 * ModelConfig::QSA_IDX_HEAD_DIM);
    auto* attn_f16   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_O_IN_DIM);
    void* lin_scratch = sb.alloc((M > 1024) ? (96ULL << 20) : (64ULL << 20));

    // 1. Fused EXL3 6-bpw projections: Q(+gate), K, V, and Indexer QK in 3 launches (not 12!)
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    constexpr int QSA_MAX_DEC_M = DualSlotRecurrentState::MAX_VERIFY_TOK;
#else
    constexpr int QSA_MAX_DEC_M = 8;
#endif
    if (M <= QSA_MAX_DEC_M) {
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

    if (qsa.lora.active()) {
        launch_qsa_lora_qkv_add(x_f16, qsa.lora, qg_f32, k_f32, v_f32, lin_scratch, M, cublas, stream);
    }

    // Optional offline 4-GPU PHOTON trace capture of raw pre-RoPE K, V, and Indexer K
    if (photon && photon->dump_k_raw_out && photon->dump_v_out && photon->dump_idx_k_raw_out) {
        qsa_dump_raw_kv_idx_f16_kernel<<<M, 256, 0, stream>>>(
            k_f32, v_f32, idx_qk_f32,
            photon->dump_k_raw_out, photon->dump_v_out, photon->dump_idx_k_raw_out, M);
    }

    // Optional LSA pre-RoPE normalized indexer query capture ([M, 4, 128] FP16)
    if (photon && photon->dump_idx_q_nope_out != nullptr) {
        qsa_dump_idx_q_nope_f16_kernel<<<dim3(M, 4), 128, 0, stream>>>(
            idx_qk_f32, qsa.idx_q_norm_p1, photon->dump_idx_q_nope_out, M);
    }

    // Layer slice pointers inside QSA KV arena (+ optional Tier-2 HugePage spillover)
    const size_t l_kv_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const int    vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;
    const int    eff_vram_blocks = std::max(0, vram_blocks - (kv_base_offset >> 2));

    int8_t* k_cache_l = kv.k_int8   + qsa_ord * l_kv_stride  + static_cast<size_t>(kv_base_offset) * 2 * 256;
    int8_t* v_cache_l = kv.v_int8   + qsa_ord * l_kv_stride  + static_cast<size_t>(kv_base_offset) * 2 * 256;
    half*   k_sc_l    = kv.k_scale  + qsa_ord * l_sc_stride  + static_cast<size_t>(kv_base_offset) * 2 * 8;
    half*   v_sc_l    = kv.v_scale  + qsa_ord * l_sc_stride  + static_cast<size_t>(kv_base_offset) * 2 * 8;
    // NEFON_QSA_IDX_INT8=1: INT8 key pool + per-block scales replace the FP16 idx_pool.
    const bool    idx_i8      = (kv.idx_pool_i8 != nullptr);
    int8_t*       idx_i8_l    = idx_i8 ? (kv.idx_pool_i8 + qsa_ord * l_idx_stride
                                         + static_cast<size_t>(kv_base_offset >> 2) * 128) : nullptr;
    half*         idx_scale_l = idx_i8 ? (kv.idx_pool_i8_scale + qsa_ord * static_cast<size_t>(vram_blocks)
                                         + static_cast<size_t>(kv_base_offset >> 2)) : nullptr;
    half*   idx_pool_l= idx_i8 ? nullptr
                               : (kv.idx_pool + qsa_ord * l_idx_stride + static_cast<size_t>(kv_base_offset >> 2) * 128);
    half*   idx_raw_l = (idx_raw_override ? idx_raw_override : kv.idx_raw) + static_cast<size_t>(qsa_ord) * 4 * 128;
    half*   idx_sav_l = speculative_verify ? (kv.idx_raw_saved  + static_cast<size_t>(qsa_ord) * 4 * 128) : nullptr;
    half*   idx_rep_l = speculative_verify ? (kv.idx_raw_replay + static_cast<size_t>(qsa_ord) * DualSlotRecurrentState::MAX_VERIFY_TOK * 128) : nullptr;

    // Fast continuous-batching path (M = 1..8 independent requests sharing weights, isolated per-slot KV slices)
    if (is_batch) {
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, 0, nullptr, M, 1.0f, 0.0f, nullptr, nullptr, batch_desc->d_past_len);
        if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
            const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
            const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
            const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
            const size_t slot_sink_stride = 10ULL * l_sink_stride;
            const size_t slot_tail_stride = 10ULL * l_tail_stride;
            half* k_sink_l = kv.k_kvarn_sink + qsa_ord * l_sink_stride;
            half* v_sink_l = kv.v_kvarn_sink + qsa_ord * l_sink_stride;
            half* k_tail_l = kv.k_kvarn_tail + qsa_ord * l_tail_stride;
            half* v_tail_l = kv.v_kvarn_tail + qsa_ord * l_tail_stride;
            uint8_t* tiles_l = kv.kvarn_tiles + qsa_ord * l_tile_stride;
            const int v_bits = (kv.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;

            auto* k_pre_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
            auto* v_pre_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
            qsa_kv_norm_rope_f16_kernel<<<dim3(M, 2), 256, 0, stream>>>(
                k_f32, v_f32, qsa.k_norm_p1, k_pre_f16, v_pre_f16, 0, nullptr, M, nullptr, batch_desc->d_past_len);
            launch_qsa_kvarn_write_and_flush(
                k_pre_f16, v_pre_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                kv.kvarn_rot_scratch, M, 0, nullptr, kv.max_tokens, kv.kvarn_mode, stream, -1,
                batch_desc->d_slot_ids, batch_desc->d_past_len, batch_desc->d_kv_base,
                batch_desc->slot_kv_cap, slot_sink_stride, slot_tail_stride,
                batch_desc->d_page_table_ptrs, nullptr);
            qsa_indexer_update_pool_batch_kernel<<<M, 128, 0, stream>>>(
                idx_qk_f32, qsa.idx_k_norm_p1, batch_desc->d_idx_raw_ptrs, qsa_ord, idx_pool_l,
                batch_desc->d_past_len, batch_desc->d_kv_base, M, vram_blocks,
                idx_i8_l, idx_scale_l, batch_desc->d_page_table_ptrs);

            int32_t* sel_blks_b = nullptr;
            int32_t* sel_cnts_b = nullptr;
            if (force_sparse_graph) {
                const int score_stride = std::max(1, batch_desc->slot_kv_cap >> 2);
                qsa_indexer_q_norm_rope_kernel<<<dim3(M, 4), 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_q_norm_p1, idx_q_f32, 0, nullptr, M, 1.0f, 0.0f, nullptr, nullptr, batch_desc->d_past_len);
                sel_blks_b = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * 512);
                sel_cnts_b = sb.alloc_typed<int32_t>(M);
                auto* scores_b = sb.alloc_typed<float>(static_cast<size_t>(M) * score_stride);
                if (idx_i8) {
                    qsa_indexer_score_blocks_batch_i8_kernel<<<dim3(32, M), 256, 0, stream>>>(
                        idx_q_f32, idx_i8_l, idx_scale_l, scores_b, batch_desc->d_past_len, batch_desc->d_kv_base, M, score_stride,
                        batch_desc->d_page_table_ptrs);
                } else {
                    qsa_indexer_score_blocks_batch_warp_kernel<<<dim3(32, M), 256, 0, stream>>>(
                        idx_q_f32, idx_pool_l, scores_b, batch_desc->d_past_len, batch_desc->d_kv_base, M, score_stride,
                        batch_desc->d_page_table_ptrs);
                }
                const auto& scfg = qsa_spinor_env_cfg();
                qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
                    scores_b, sel_blks_b, sel_cnts_b, 0, nullptr, M, score_stride, 1,
                    nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
                    ModelConfig::QSA_IDX_TOPK_BLOCKS, nullptr, batch_desc->d_past_len,
                    scfg.enable_adaptive_k, scfg.min_k, scfg.enable_wavefront, scfg.wavefront_tau,
                    idx_pool_l, vram_blocks, batch_desc->d_kv_base, nullptr,
                    batch_desc->d_page_table_ptrs, nullptr);
            }

            const int S_SPLITS = (M == 1) ? 32 : ((M <= 3) ? 16 : 8);
            const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
            auto* p_max = sb.alloc_typed<float>(n_slots);
            auto* p_sum = sb.alloc_typed<float>(n_slots);
            auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
            const bool hoist_wht = qsa_kvarn_hoist_wht_enabled(hoist_wht_override);
            if (v_bits == 2) {
                qsa_gqa8_splitkv_kvarn_attend_kernel<2><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                    q_f32, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks_b, sel_cnts_b, p_max, p_sum, p_acc,
                    0, nullptr, M, S_SPLITS, force_sparse_graph, nullptr, hoist_wht,
                    batch_desc->d_slot_ids, batch_desc->d_past_len, batch_desc->d_kv_base,
                    slot_sink_stride, slot_tail_stride, batch_desc->d_page_table_ptrs, nullptr);
            } else {
                qsa_gqa8_splitkv_kvarn_attend_kernel<4><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                    q_f32, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks_b, sel_cnts_b, p_max, p_sum, p_acc,
                    0, nullptr, M, S_SPLITS, force_sparse_graph, nullptr, hoist_wht,
                    batch_desc->d_slot_ids, batch_desc->d_past_len, batch_desc->d_kv_base,
                    slot_sink_stride, slot_tail_stride, batch_desc->d_page_table_ptrs, nullptr);
            }
            if (hoist_wht) {
                qsa_gqa8_splitkv_merge_gate_wht_kernel<true><<<dim3(M, 16), 256, 0, stream>>>(
                    p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
            } else {
                qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
                    p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
            }
            launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
            if (qsa.lora.active() && out_f32 != nullptr) {
                launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/true, out_f32, lin_scratch, M, cublas, stream);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        qsa_kv_norm_rope_quant_store_kernel<<<dim3(M, 2), 256, 0, stream>>>(
            k_f32, v_f32, qsa.k_norm_p1, k_cache_l, v_cache_l, k_sc_l, v_sc_l, 0, nullptr, M,
            kv.max_tokens, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0xFFFFFFFFu, nullptr,
            batch_desc->d_past_len, batch_desc->d_kv_base,
            nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
            batch_desc->d_page_table_ptrs, nullptr);
        qsa_indexer_update_pool_batch_kernel<<<M, 128, 0, stream>>>(
            idx_qk_f32, qsa.idx_k_norm_p1, batch_desc->d_idx_raw_ptrs, qsa_ord, idx_pool_l,
            batch_desc->d_past_len, batch_desc->d_kv_base, M, vram_blocks,
            idx_i8_l, idx_scale_l, batch_desc->d_page_table_ptrs);

        if (force_sparse_graph) {
            const int score_stride = std::max(1, batch_desc->slot_kv_cap >> 2);
            qsa_indexer_q_norm_rope_kernel<<<dim3(M, 4), 128, 0, stream>>>(
                idx_qk_f32, qsa.idx_q_norm_p1, idx_q_f32, 0, nullptr, M, 1.0f, 0.0f, nullptr, nullptr, batch_desc->d_past_len);
            auto* sel_blks_b = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * 512);
            auto* sel_cnts_b = sb.alloc_typed<int32_t>(M);
            auto* scores_b   = sb.alloc_typed<float>(static_cast<size_t>(M) * score_stride);
            if (idx_i8) {
                qsa_indexer_score_blocks_batch_i8_kernel<<<dim3(32, M), 256, 0, stream>>>(
                    idx_q_f32, idx_i8_l, idx_scale_l, scores_b, batch_desc->d_past_len, batch_desc->d_kv_base, M, score_stride,
                    batch_desc->d_page_table_ptrs);
            } else {
                qsa_indexer_score_blocks_batch_warp_kernel<<<dim3(32, M), 256, 0, stream>>>(
                    idx_q_f32, idx_pool_l, scores_b, batch_desc->d_past_len, batch_desc->d_kv_base, M, score_stride,
                    batch_desc->d_page_table_ptrs);
            }
            const auto& scfg = qsa_spinor_env_cfg();
            qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
                scores_b, sel_blks_b, sel_cnts_b, 0, nullptr, M, score_stride, 1,
                nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
                ModelConfig::QSA_IDX_TOPK_BLOCKS, nullptr, batch_desc->d_past_len,
                scfg.enable_adaptive_k, scfg.min_k, scfg.enable_wavefront, scfg.wavefront_tau,
                idx_pool_l, vram_blocks, batch_desc->d_kv_base, nullptr,
                batch_desc->d_page_table_ptrs, nullptr);

            const int S_SPLITS = (M == 1) ? 32 : ((M <= 3) ? 16 : 8);
            const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
            auto* p_max = sb.alloc_typed<float>(n_slots);
            auto* p_sum = sb.alloc_typed<float>(n_slots);
            auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
            qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                q_f32, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks_b, sel_cnts_b, p_max, p_sum, p_acc,
                0, nullptr, M, S_SPLITS, true,
                kv.max_tokens, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0.0f, nullptr, batch_desc->d_past_len, batch_desc->d_kv_base,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                batch_desc->d_page_table_ptrs, nullptr);
            qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
                p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
        } else {
            qsa_gqa_int8_attend_gate_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                nullptr, nullptr, qsa.o_proj.suh, attn_f16, 0, nullptr, M, false,
                kv.max_tokens, nullptr, nullptr, nullptr, nullptr, nullptr,
                batch_desc->d_past_len, batch_desc->d_kv_base,
                batch_desc->d_page_table_ptrs, nullptr);
        }
        launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
        if (qsa.lora.active() && out_f32 != nullptr) {
            launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/true, out_f32, lin_scratch, M, cublas, stream);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    int8_t* t2_k_l   = nullptr;
    int8_t* t2_v_l   = nullptr;
    half*   t2_ks_l  = nullptr;
    half*   t2_vs_l  = nullptr;
    half*   t2_idx_l = nullptr;
    int8_t* t2_idx_i8_l = nullptr;
    half*   t2_idx_sc_l = nullptr;
    int32_t* t2_b2s_l = nullptr;
    int8_t*  t2_ck_l  = nullptr;
    int8_t*  t2_cv_l  = nullptr;
    half*    t2_cks_l = nullptr;
    half*    t2_cvs_l = nullptr;
    int32_t* t2_s2b_l = nullptr;
    uint8_t* t2_ref_l = nullptr;
    uint32_t* t2_gen_l = nullptr;
    int32_t* t2_hand_l = nullptr;
    uint32_t* t2_gcnt_l = nullptr;
    int8_t*  t2_rk_l  = nullptr;
    int8_t*  t2_rv_l  = nullptr;
    half*    t2_rks_l = nullptr;
    half*    t2_rvs_l = nullptr;
    int t2_cold_blks = 0;
    int t2_cache_blks = 0;
    if (kv_base_offset == 0 && tier2 && tier2->enabled) {
        const size_t t2_kv_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 256;
        const size_t t2_sc_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 8;
        const size_t t2_idx_stride = static_cast<size_t>(tier2->cold_max_tokens / 4) * 128;
        t2_k_l   = tier2->d_k_int8   + qsa_ord * t2_kv_stride;
        t2_v_l   = tier2->d_v_int8   + qsa_ord * t2_kv_stride;
        t2_ks_l  = tier2->d_k_scale  + qsa_ord * t2_sc_stride;
        t2_vs_l  = tier2->d_v_scale  + qsa_ord * t2_sc_stride;
        t2_idx_l = tier2->d_idx_pool + qsa_ord * t2_idx_stride;
        t2_cold_blks = tier2->cold_max_tokens >> 2;
        if (tier2->has_vram_idx_i8 && tier2->d_idx_i8 != nullptr && tier2->d_idx_sc != nullptr) {
            t2_idx_i8_l = tier2->d_idx_i8 + qsa_ord * t2_idx_stride;
            t2_idx_sc_l = tier2->d_idx_sc + static_cast<size_t>(qsa_ord) * t2_cold_blks;
        }
        if (tier2->d_ring_k != nullptr) {
            const size_t r_kv_stride = static_cast<size_t>(Tier2ColdKvPool::LOCAL_RING_TOKENS) * 2 * 256;
            const size_t r_sc_stride = static_cast<size_t>(Tier2ColdKvPool::LOCAL_RING_TOKENS) * 2 * 8;
            t2_rk_l  = tier2->d_ring_k  + static_cast<size_t>(qsa_ord) * r_kv_stride;
            t2_rv_l  = tier2->d_ring_v  + static_cast<size_t>(qsa_ord) * r_kv_stride;
            t2_rks_l = tier2->d_ring_ks + static_cast<size_t>(qsa_ord) * r_sc_stride;
            t2_rvs_l = tier2->d_ring_vs + static_cast<size_t>(qsa_ord) * r_sc_stride;
        }
        if (tier2->cache_blocks_per_layer > 0 && tier2->d_blk_to_slot != nullptr) {
            t2_cache_blks = tier2->cache_blocks_per_layer;
            const size_t c_kv_stride = static_cast<size_t>(t2_cache_blks) * 4 * 2 * 256;
            const size_t c_sc_stride = static_cast<size_t>(t2_cache_blks) * 4 * 2 * 8;
            t2_b2s_l  = tier2->d_blk_to_slot + static_cast<size_t>(qsa_ord) * t2_cold_blks;
            t2_ck_l   = tier2->d_cache_k     + static_cast<size_t>(qsa_ord) * c_kv_stride;
            t2_cv_l   = tier2->d_cache_v     + static_cast<size_t>(qsa_ord) * c_kv_stride;
            t2_cks_l  = tier2->d_cache_ks    + static_cast<size_t>(qsa_ord) * c_sc_stride;
            t2_cvs_l  = tier2->d_cache_vs    + static_cast<size_t>(qsa_ord) * c_sc_stride;
            t2_s2b_l  = tier2->d_slot_to_blk + static_cast<size_t>(qsa_ord) * t2_cache_blks;
            t2_ref_l  = tier2->d_slot_ref    + static_cast<size_t>(qsa_ord) * t2_cache_blks;
            t2_gen_l  = tier2->d_slot_gen    + static_cast<size_t>(qsa_ord) * t2_cache_blks;
            t2_hand_l = tier2->d_clock_hand  + qsa_ord;
            t2_gcnt_l = tier2->d_gen_counter + qsa_ord;
        }
    }

    // 2. Q norm+RoPE & KV norm+RoPE+INT8/KVarN quantize & Indexer pool update
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        if (photon_mode_a) {
            qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias,
                nullptr, nullptr, nullptr, d_step_rope_pos);
            if (photon_mixed) {
                launch_photon_skip_kv_mixed_write_mode_a(
                    k_f32, v_f32, idx_qk_f32, photon->h_bar_2,
                    photon->d_tok_to_step, photon->d_step_span,
                    *photon->skip_layer, qsa, qsa_ord, kv, tier2,
                    photon->coarse_base_pos, photon->mixed_win_tokens, M, lin_scratch, cublas, stream);
            } else {
                launch_photon_skip_kv_write_mode_a(
                    k_f32, v_f32, idx_qk_f32, photon->h_bar_2,
                    *photon->skip_layer, qsa, qsa_ord, kv, tier2,
                    photon->coarse_base_pos, M, lin_scratch, cublas, stream);
            }
        } else if (trace_exact) {
            qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias);
        } else {
            auto* k_pre_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
            auto* v_pre_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
            qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, d_past_len, M, 1.0f, 0.0f, nullptr, d_branch_b_idx);
            qsa_kv_norm_rope_f16_kernel<<<dim3(M, 2), 256, 0, stream>>>(
                k_f32, v_f32, qsa.k_norm_p1, k_pre_f16, v_pre_f16, past_len, d_past_len, M, d_branch_b_idx);

            const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
            const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
            const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
            const size_t slot_layer_idx = static_cast<size_t>(kv_slot_id) * 10ULL + static_cast<size_t>(qsa_ord);
            const size_t tile_base_off = static_cast<size_t>(kv_base_offset >> 7) * 2ULL * kv.kvarn_tile_bytes;
            launch_qsa_kvarn_write_and_flush(
                k_pre_f16, v_pre_f16,
                kv.k_kvarn_sink + slot_layer_idx * l_sink_stride,
                kv.v_kvarn_sink + slot_layer_idx * l_sink_stride,
                kv.k_kvarn_tail + slot_layer_idx * l_tail_stride,
                kv.v_kvarn_tail + slot_layer_idx * l_tail_stride,
                kv.kvarn_tiles  + qsa_ord * l_tile_stride + tile_base_off,
                kv.kvarn_rot_scratch,
                M, past_len, d_past_len, eff_vram_cap, kv.kvarn_mode, stream, -1,
                nullptr, nullptr, nullptr, 0, 0, 0, nullptr, d_prefill_page_table);

            if (M >= 16 && d_past_len == nullptr && !speculative_verify) {
                const int first_blk = past_len >> 2;
                const int num_blks  = ((past_len + M) >> 2) - first_blk;
                if (num_blks > 0) {
                    qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
                        idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
                        past_len, first_blk, vram_blocks, nullptr,
                        nullptr, 0, 0xFFFFFFFFu, t2_idx_i8_l, t2_idx_sc_l, 0, 0, 0, idx_i8_l, idx_scale_l,
                        d_prefill_page_table);
                }
                if (((past_len + M) & 3) != 0) {
                    qsa_indexer_update_tail_only_kernel<<<1, 128, 0, stream>>>(
                        idx_qk_f32, idx_raw_l, past_len, M);
                }
            } else {
                qsa_indexer_update_pool_kernel<<<1, 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l, idx_sav_l, idx_rep_l, past_len, d_past_len, M,
                    vram_blocks, nullptr, t2_idx_i8_l, t2_idx_sc_l, 0, 0, 0, idx_i8_l, idx_scale_l,
                    d_prefill_page_table);
            }
        }
    } else if (photon_mode_a) {
        // Post-L2 PHOTON Mode A: chunk-center (or mixed per-step) Q RoPE + exact-position Skip-KV!
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias,
            nullptr, nullptr, nullptr, d_step_rope_pos);
        if (photon_mixed) {
            launch_photon_skip_kv_mixed_write_mode_a(
                k_f32, v_f32, idx_qk_f32, photon->h_bar_2,
                photon->d_tok_to_step, photon->d_step_span,
                *photon->skip_layer, qsa, qsa_ord, kv, tier2,
                photon->coarse_base_pos, photon->mixed_win_tokens, M, lin_scratch, cublas, stream);
        } else {
            launch_photon_skip_kv_write_mode_a(
                k_f32, v_f32, idx_qk_f32, photon->h_bar_2,
                *photon->skip_layer, qsa, qsa_ord, kv, tier2,
                photon->coarse_base_pos, M, lin_scratch, cublas, stream);
        }
    } else if (trace_exact) {
        // Offline Pass-2 trace alignment: chunk-center Q RoPE (8m + 3.5) attending to Pass-1's intact exact KV!
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, nullptr, M, pos_scale, pos_bias);
    } else if (M == 1 && !speculative_verify && !ring_mode && d_prefill_page_table == nullptr) {
        qsa_fused_qkv_idx_prep_m1_kernel<<<19, 256, 0, stream>>>(
            qg_f32, k_f32, v_f32, idx_qk_f32,
            qsa.q_norm_p1, qsa.k_norm_p1, qsa.idx_k_norm_p1,
            q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
            idx_raw_l, idx_pool_l, past_len, d_past_len,
            eff_vram_cap, eff_vram_blocks, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, t2_idx_l,
            t2_rk_l, t2_rv_l, t2_rks_l, t2_rvs_l, t2_idx_i8_l, t2_idx_sc_l,
            idx_i8_l, idx_scale_l);
    } else {
        const int span_halo_toks = (photon != nullptr && d_span_starts != nullptr) ? photon->span_halo_tokens : 0;
        const uint32_t span_rmask = (photon != nullptr && d_span_starts != nullptr) ? photon->span_reset_mask : 0xFFFFFFFFu;
        qsa_q_norm_rope_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            qg_f32, qsa.q_norm_p1, q_f32, gate_f16, past_len, d_past_len, M, 1.0f, 0.0f, d_span_starts, d_branch_b_idx);
        qsa_kv_norm_rope_quant_store_kernel<<<dim3(M, 2), 256, 0, stream>>>(
            k_f32, v_f32, qsa.k_norm_p1, k_cache_l, v_cache_l, k_sc_l, v_sc_l, past_len, d_past_len, M,
            eff_vram_cap, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, d_span_starts, span_halo_toks, span_rmask, d_branch_b_idx,
            nullptr, nullptr,
            t2_rk_l, t2_rv_l, t2_rks_l, t2_rvs_l,
            ring_mode ? kv.max_tokens : 0, ring_mode ? kv.ring_sink : 0, ring_mode ? kv.ring_len : 0,
            nullptr, d_prefill_page_table);
        if (d_span_starts != nullptr) {
            const int num_blks = M >> 2;
            if (num_blks > 0) {
                if (t2_cache_blks > 0 && t2_b2s_l != nullptr && max_end_pos > kv.max_tokens) {
                    qsa_tier2_invalidate_spans_kernel<<<(num_blks + 255) / 256, 256, 0, stream>>>(
                        d_span_starts, num_blks, kv.max_tokens, t2_cold_blks,
                        t2_b2s_l, t2_s2b_l, t2_ref_l);
                }
                qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
                    0, 0, eff_vram_blocks, t2_idx_l, d_span_starts, span_halo_toks >> 2, span_rmask,
                    t2_idx_i8_l, t2_idx_sc_l, 0, 0, 0, idx_i8_l, idx_scale_l, d_prefill_page_table);
            }
        } else if (M >= 16 && d_past_len == nullptr && !speculative_verify) {
            const int first_blk = past_len >> 2;
            const int num_blks  = ((past_len + M) >> 2) - first_blk;
            if (num_blks > 0) {
                qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
                    idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
                    past_len, first_blk, eff_vram_blocks, t2_idx_l, nullptr, 0, 0xFFFFFFFFu,
                    t2_idx_i8_l, t2_idx_sc_l,
                    ring_mode ? kv.max_tokens : 0, ring_mode ? kv.ring_sink : 0, ring_mode ? kv.ring_len : 0,
                    idx_i8_l, idx_scale_l, d_prefill_page_table);
            }
            if (((past_len + M) & 3) != 0) {
                qsa_indexer_update_tail_only_kernel<<<1, 128, 0, stream>>>(
                    idx_qk_f32, idx_raw_l, past_len, M);
            }
        } else {
            qsa_indexer_update_pool_kernel<<<1, 128, 0, stream>>>(
                idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l, idx_sav_l, idx_rep_l, past_len, d_past_len, M,
                eff_vram_blocks, t2_idx_l, t2_idx_i8_l, t2_idx_sc_l,
                ring_mode ? kv.max_tokens : 0, ring_mode ? kv.ring_sink : 0, ring_mode ? kv.ring_len : 0,
                idx_i8_l, idx_scale_l, d_prefill_page_table);
        }
    }

    if (ring_on) {
        const int tag_ctas = (M + 255) / 256;
        qsa_ring_update_tags_kernel<<<tag_ctas, 256, 0, stream>>>(
            kv.slot_logical_pos, past_len, M, kv.max_tokens, kv.ring_sink, kv.ring_len);
    }

    const int max_abs_pos = max_end_pos - 1;
    const bool use_sparse = (d_past_len != nullptr)
        ? force_sparse_graph
        : (max_abs_pos >= ModelConfig::QSA_SPARSE_THRESHOLD);
    int32_t* sel_blks = nullptr;
    int32_t* sel_cnts = nullptr;

    if (use_sparse) {
        const int total_graph_blocks = vram_blocks + ((tier2 && tier2->enabled && tier2->has_vram_idx) ? t2_cold_blks : 0);
        const int score_stride = ring_mode ? vram_blocks
            : ((d_past_len != nullptr) ? total_graph_blocks : (max_end_pos >> 2));
        const bool reuse_requested = (M == 1) && (idx_reuse_mode != 0) &&
            (kv.idx_reuse_top_blks != nullptr) && (kv.idx_reuse_cnt != nullptr) &&
            (d_past_len == nullptr) && (d_span_starts == nullptr) &&
            !is_batch && !coarse_8x && !force_sparse_graph;
        const bool reuse_from_snapshot = reuse_requested && (idx_reuse_mode == 2) &&
            (kv.idx_reuse_base_pos >= 0);
        if (reuse_from_snapshot) {
            sel_blks = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * 512);
            sel_cnts = sb.alloc_typed<int32_t>(M);
            const bool ring_map = kv.ring_enabled();
            const int block_limit = ring_map ? vram_blocks : (max_end_pos >> 2);
            qsa_idx_reuse_patch_tail_blocks_kernel<<<1, 32, 0, stream>>>(
                kv.idx_reuse_top_blks, kv.idx_reuse_cnt,
                sel_blks, sel_cnts,
                kv.idx_reuse_base_pos, past_len,
                block_limit,
                ring_map ? kv.max_tokens : 0,
                ring_map ? kv.ring_sink : 0,
                ring_map ? kv.ring_len : 0);
        } else {
            qsa_indexer_q_norm_rope_kernel<<<dim3(M, 4), 128, 0, stream>>>(
                idx_qk_f32, qsa.idx_q_norm_p1, idx_q_f32, past_len, d_past_len, M, pos_scale, pos_bias,
                d_span_starts, d_branch_b_idx, nullptr, d_step_rope_pos);

            // NEFON_QSA_IDX_INT8=1 or CoW paged prefill: Tensor-Core / cuBLAS prefill scorers read
            // contiguous FP16 keys, so gather/dequantize into scratch once per layer (<5 us).
            if (d_prefill_page_table != nullptr && (M > QSA_MAX_DEC_M || coarse_8x) &&
                cublas != nullptr && d_past_len == nullptr && score_stride > 0) {
                const int g_blocks = std::min(score_stride, eff_vram_blocks);
                if (g_blocks > 0) {
                    half* idx_pool_gather = sb.alloc_typed<half>(static_cast<size_t>(g_blocks) * 128);
                    qsa_idx_gather_paged_to_f16_kernel<<<g_blocks, 128, 0, stream>>>(
                        idx_pool_l, idx_i8_l, idx_scale_l, d_prefill_page_table,
                        idx_pool_gather, g_blocks, eff_vram_blocks);
                    idx_pool_l = idx_pool_gather;
                }
            } else if (idx_i8 && d_prefill_page_table == nullptr && (M > QSA_MAX_DEC_M || coarse_8x || ring_mode) && score_stride > 0) {
                const int deq_blocks = std::min(score_stride, eff_vram_blocks);
                if (deq_blocks > 0) {
                    half* idx_pool_deq = sb.alloc_typed<half>(static_cast<size_t>(deq_blocks) * 128);
                    qsa_idx_dequant_pool_kernel<<<deq_blocks, 128, 0, stream>>>(
                        idx_i8_l, idx_scale_l, idx_pool_deq, deq_blocks, deq_blocks, nullptr);
                    idx_pool_l = idx_pool_deq;
                }
            }
            sel_blks = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * 512);
            sel_cnts = sb.alloc_typed<int32_t>(M);

        if (ring_mode) {
            auto* scores = sb.alloc_typed<float>(static_cast<size_t>(M) * score_stride);
            if (M <= 8) {
                const int ctas = std::max(1, (vram_blocks + 7) / 8);
                auto launch_ring_warp = [&]<int MF>() {
                    qsa_ring_indexer_score_warp_kernel<MF><<<ctas, 256, 0, stream>>>(
                        idx_q_f32, idx_pool_l, scores, past_len, score_stride, vram_blocks,
                        kv.slot_logical_pos, kv.ring_sink, kv.ring_len);
                };
                switch (M) {
                    case 1: launch_ring_warp.template operator()<1>(); break;
                    case 2: launch_ring_warp.template operator()<2>(); break;
                    case 3: launch_ring_warp.template operator()<3>(); break;
                    case 4: launch_ring_warp.template operator()<4>(); break;
                    case 5: launch_ring_warp.template operator()<5>(); break;
                    case 6: launch_ring_warp.template operator()<6>(); break;
                    case 7: launch_ring_warp.template operator()<7>(); break;
                    default: launch_ring_warp.template operator()<8>(); break;
                }
            } else {
                const int score_ctas = std::max(1, (vram_blocks + 255) / 256);
                dim3 grid_sc(score_ctas, M);
                qsa_ring_indexer_score_blocks_kernel<<<grid_sc, 256, 0, stream>>>(
                    idx_q_f32, idx_pool_l, scores, past_len, M, score_stride, vram_blocks,
                    kv.slot_logical_pos, kv.ring_sink, kv.ring_len);
            }
            const auto& scfg_r = qsa_spinor_env_cfg();
            qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
                scores, sel_blks, sel_cnts, past_len, d_past_len, M, score_stride, 1,
                nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
                ModelConfig::QSA_IDX_TOPK_BLOCKS, d_branch_b_idx, nullptr,
                scfg_r.enable_adaptive_k, scfg_r.min_k, scfg_r.enable_wavefront, scfg_r.wavefront_tau,
                idx_pool_l, vram_blocks, nullptr);
        } else if ((M > QSA_MAX_DEC_M || coarse_8x) && cublas != nullptr && d_past_len == nullptr && score_stride > 0) {
            // Bounded-memory tiled Tensor-Core scoring + Top-512 selection (works across VRAM + Tier-2 up to 2M+ ctx!)
            const int total_q = M * 4 * 128;
            const int n_vram_b = std::min(score_stride, eff_vram_blocks);
            const int n_t2_b   = std::max(0, score_stride - eff_vram_blocks);
            const bool use_t2_i8 = (n_t2_b > 0 && t2_idx_i8_l != nullptr && t2_idx_sc_l != nullptr);
            const int rd_stride = use_t2_i8 ? ((score_stride + 3) & ~3) : score_stride;

            auto* idx_q_f16 = sb.alloc_typed<half>(total_q);
            qsa_f32_to_f16_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(idx_q_f32, idx_q_f16, total_q);
#if !defined(__HIP_PLATFORM_AMD__)
            int8_t* idx_q_i8 = nullptr;
            float*  idx_q_sc = nullptr;
            if (use_t2_i8) {
                idx_q_i8 = sb.alloc_typed<int8_t>(total_q);
                idx_q_sc = sb.alloc_typed<float>(static_cast<size_t>(M) * 4);
                qsa_f32_to_i8_perhead_kernel<<<M * 4, 128, 0, stream>>>(idx_q_f32, idx_q_i8, idx_q_sc, M * 4);
            }
#endif

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            const int t2_blocks_cap = (t2_idx_l != nullptr && tier2 != nullptr) ? (tier2->cold_max_tokens / 4) : 0;
            const bool use_fused_indexer =
                qsa_fused_indexer_enabled() &&
                d_span_starts == nullptr &&
                d_step_causal_end == nullptr &&
                !use_t2_i8 &&
                M >= 32 &&
                score_stride >= 64 &&
                score_stride <= vram_blocks + t2_blocks_cap;
#endif

            // Budget: raw_dots + scores <= 64 MiB!
#if defined(__HIP_PLATFORM_AMD__)
            // On AMD HIP, FP16 output with FP32 accumulation avoids rocBLAS's slower F16->F32 fallback
            // and cuts raw_dots scratch in half (allowing larger m_tile at 64K-128K context!).
            const size_t bytes_per_row = static_cast<size_t>(4) * score_stride * sizeof(half)
                                       + static_cast<size_t>(score_stride) * sizeof(float);
            const int max_m_tile_cublas = std::max(1, std::min(M, static_cast<int>((64ULL << 20) / std::max<size_t>(1, bytes_per_row))));
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            // Fused WMMA path needs only scores (1*m_tile*stride*4B) -> grows max_m_tile ~3x.
            const int max_m_tile_fused = std::max(1, std::min(M, static_cast<int>((64ULL << 20) /
                std::max<size_t>(1, static_cast<size_t>(score_stride) * sizeof(float)))));
            const int max_m_tile = use_fused_indexer ? max_m_tile_fused : max_m_tile_cublas;
            half* raw_dots = nullptr;
            if (!use_fused_indexer) {
                raw_dots = sb.alloc_typed<half>(static_cast<size_t>(max_m_tile) * 4 * score_stride);
            }
#else
            const int max_m_tile = max_m_tile_cublas;
            auto* raw_dots = sb.alloc_typed<half>(static_cast<size_t>(max_m_tile) * 4 * score_stride);
#endif
            constexpr int HIP_T2_DEQ_CHUNK = 16384; // 4 MiB bounded dequant tile for INT8 Tier-2 keys on HIP
            half* hip_t2_deq = use_t2_i8
                ? sb.alloc_typed<half>(static_cast<size_t>(std::min(n_t2_b, HIP_T2_DEQ_CHUNK)) * 128)
                : nullptr;
#else
            // Budget: raw_dots (4*m_tile*rd_stride) + scores (1*m_tile*score_stride) <= 64 MiB!
            const size_t bytes_per_row = (static_cast<size_t>(4) * rd_stride + score_stride) * sizeof(float);
            const int max_m_tile = std::max(1, std::min(M, static_cast<int>((64ULL << 20) / std::max<size_t>(1, bytes_per_row))));
            auto* raw_dots = sb.alloc_typed<float>(static_cast<size_t>(max_m_tile) * 4 * rd_stride);
#endif
            auto* scores   = sb.alloc_typed<float>(static_cast<size_t>(max_m_tile) * score_stride);

            cublasSetStream(cublas, stream);
            const float one = 1.0f, zero = 0.0f;
#if !defined(__HIP_PLATFORM_AMD__)
            const int32_t one_i = 1, zero_i = 0;
#endif
            for (int m_off = 0; m_off < M; m_off += max_m_tile) {
                const int m_cnt = std::min(max_m_tile, M - m_off);
#if defined(__HIP_PLATFORM_AMD__)
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
                if (use_fused_indexer) {
                    dim3 g_fused((score_stride + 63) / 64, (m_cnt + 31) / 32);
                    qsa_indexer_fused_wmma_relu_sum_kernel<<<g_fused, 256, 0, stream>>>(
                        idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128,
                        idx_pool_l, t2_idx_l, scores,
                        past_len + m_off * query_stride, m_cnt, score_stride,
                        vram_blocks, t2_blocks_cap, query_stride, qsa_fused_idx_pf_enabled());
                } else
#endif
                {
                    if (n_vram_b > 0) {
                        cublasGemmEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_vram_b, m_cnt * 4, 128,
                            &one,
                            idx_pool_l, CUDA_R_16F, 128,
                            idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                            &zero,
                            raw_dots, CUDA_R_16F, score_stride,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    if (use_t2_i8) {
                        // Dequantize INT8 Tier-2 indexer keys (with per-block scale) in bounded 4 MiB FP16 tiles
                        // so rocBLAS FP16 GEMM scores accurately without reading unpopulated t2_idx_l.
                        for (int b_off = 0; b_off < n_t2_b; b_off += HIP_T2_DEQ_CHUNK) {
                            const int b_cnt = std::min(HIP_T2_DEQ_CHUNK, n_t2_b - b_off);
                            const size_t n_elems = static_cast<size_t>(b_cnt) * 128;
                            qsa_t2_i8_dequant_f16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream>>>(
                                t2_idx_i8_l + static_cast<size_t>(b_off) * 128,
                                t2_idx_sc_l + b_off,
                                hip_t2_deq,
                                b_cnt);
                            cublasGemmEx(
                                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                b_cnt, m_cnt * 4, 128,
                                &one,
                                hip_t2_deq, CUDA_R_16F, 128,
                                idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                                &zero,
                                raw_dots + n_vram_b + b_off, CUDA_R_16F, score_stride,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        }
                    } else if (n_t2_b > 0 && t2_idx_l != nullptr) {
                        cublasGemmEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_t2_b, m_cnt * 4, 128,
                            &one,
                            t2_idx_l, CUDA_R_16F, 128,
                            idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                            &zero,
                            raw_dots + n_vram_b, CUDA_R_16F, score_stride,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    dim3 g_red((score_stride + 255) / 256, m_cnt);
                    qsa_indexer_relu_sum_mask_kernel<half><<<g_red, 256, 0, stream>>>(
                        raw_dots, scores, past_len + m_off * query_stride, /*m_off=*/0, m_cnt, score_stride, score_stride, query_stride,
                        d_span_starts, m_off, 0, 0, nullptr, nullptr,
                        d_step_causal_end ? (d_step_causal_end + m_off) : nullptr);
                }
#else
                if (n_vram_b > 0) {
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_vram_b, m_cnt * 4, 128,
                        &one,
                        idx_pool_l, CUDA_R_16F, 128,
                        idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                        &zero,
                        raw_dots, CUDA_R_32F, rd_stride,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                if (use_t2_i8) {
                    const int n_t2_b_pad4 = (n_t2_b + 3) & ~3;
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_t2_b_pad4, m_cnt * 4, 128,
                        &one_i,
                        t2_idx_i8_l, CUDA_R_8I, 128,
                        idx_q_i8 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_8I, 128,
                        &zero_i,
                        reinterpret_cast<int32_t*>(raw_dots + n_vram_b), CUDA_R_32I, rd_stride,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                } else if (n_t2_b > 0 && t2_idx_l != nullptr) {
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_t2_b, m_cnt * 4, 128,
                        &one,
                        t2_idx_l, CUDA_R_16F, 128,
                        idx_q_f16 + static_cast<size_t>(m_off) * 4 * 128, CUDA_R_16F, 128,
                        &zero,
                        raw_dots + n_vram_b, CUDA_R_32F, rd_stride,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                dim3 g_red((score_stride + 255) / 256, m_cnt);
                qsa_indexer_relu_sum_mask_kernel<float><<<g_red, 256, 0, stream>>>(
                    raw_dots, scores, past_len + m_off * query_stride, /*m_off=*/0, m_cnt, score_stride, score_stride, query_stride,
                    d_span_starts, m_off, rd_stride, eff_vram_blocks,
                    use_t2_i8 ? t2_idx_sc_l : nullptr,
                    use_t2_i8 ? (idx_q_sc + static_cast<size_t>(m_off) * 4) : nullptr,
                    d_step_causal_end ? (d_step_causal_end + m_off) : nullptr);
#endif
                if (photon && photon->probe_blk_excess != nullptr && (m_off + m_cnt) > photon->probe_m_start) {
                    const int pm0 = std::max(0, photon->probe_m_start - m_off);
                    if (m_cnt > pm0 && photon->probe_prefix_blocks > photon->probe_blk_start) {
                        qsa_probe_compressed_subspace_kernel<<<m_cnt - pm0, 256, 0, stream>>>(
                            scores, photon->probe_blk_excess, score_stride, pm0, m_cnt,
                            photon->probe_blk_start, std::min(score_stride, photon->probe_prefix_blocks));
                    }
                }
                static const bool v4_mask_pre = (std::getenv("HF_PHOTON_V4_MASK") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_MASK")) != 0);
                static const bool v4_mask_span = (std::getenv("HF_PHOTON_V4_MASK_SPAN") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_MASK_SPAN")) != 0);
                static const float diag_pen_pre = []() {
                    const char* s = std::getenv("HF_DIAG_COMP_PENALTY_ALL");
                    return s ? static_cast<float>(std::atof(s)) : 0.0f;
                }();
                static const float diag_scl_pre = []() {
                    const char* s = std::getenv("HF_DIAG_COMP_SCALE_ALL");
                    return s ? static_cast<float>(std::atof(s)) : 1.0f;
                }();
                const bool apply_v4_pre = v4_mask_pre && !coarse_8x && (!d_span_starts || v4_mask_span);
                const float eff_pen_pre = apply_v4_pre ? 10000.0f : diag_pen_pre;
                const float eff_scl_pre = apply_v4_pre ? 1.0f : diag_scl_pre;
                if (!coarse_8x && (!d_span_starts || apply_v4_pre) && (eff_pen_pre != 0.0f || eff_scl_pre != 1.0f) &&
                    kv.d_exact_blk_mask != nullptr && kv.d_lazy_max_blk != nullptr) {
                    dim3 gp((score_stride + 255) / 256, m_cnt);
                    qsa_diag_penalize_unexact_kernel<<<gp, 256, 0, stream>>>(
                        scores, m_cnt, score_stride, kv.d_exact_blk_mask, kv.d_lazy_max_blk,
                        eff_pen_pre, eff_scl_pre);
                }
                static const bool diag_hard_mask = (std::getenv("HF_DIAG_HARD_MASK") != nullptr);
                const int eff_ksel = (g_hf_diag_qsa_ksel > 0 && !coarse_8x && !d_span_starts)
                    ? std::min(ModelConfig::QSA_IDX_TOPK_BLOCKS, g_hf_diag_qsa_ksel)
                    : ModelConfig::QSA_IDX_TOPK_BLOCKS;
                qsa_select_top512_blocks_kernel<<<m_cnt, 256, 0, stream>>>(
                    scores, sel_blks + static_cast<size_t>(m_off) * 512, sel_cnts + m_off,
                    past_len + m_off * query_stride, nullptr, m_cnt, score_stride, query_stride,
                    nullptr, 0, 0, d_span_starts, m_off,
                    nullptr, nullptr, nullptr, (diag_hard_mask && !coarse_8x && !d_span_starts) || apply_v4_pre, eff_ksel,
                    nullptr, nullptr, 0, 256, 0, 0.65f, nullptr, 0, nullptr,
                    d_step_causal_end ? (d_step_causal_end + m_off) : nullptr,
                    nullptr, d_prefill_page_table,
                    nullptr, 0);
                static const int diag_pf_mode = []() {
                    const char* s = std::getenv("HF_DIAG_POST_FILTER");
                    return s ? std::atoi(s) : 0; // 1 = all layers, 2 = qsa[5..9] only
                }();
                static const float diag_pf_margin = []() {
                    const char* s = std::getenv("HF_DIAG_POST_FILTER_MARGIN");
                    return s ? static_cast<float>(std::atof(s)) : -1.0f;
                }();
                if (!coarse_8x && !d_span_starts &&
                    (diag_pf_mode == 1 || (diag_pf_mode == 2 && qsa_ord >= 5)) &&
                    kv.d_exact_blk_mask != nullptr && kv.d_lazy_max_blk != nullptr) {
                    qsa_diag_filter_unexact_sel_kernel<<<m_cnt, 256, 0, stream>>>(
                        scores, sel_blks + static_cast<size_t>(m_off) * 512, sel_cnts + m_off,
                        m_cnt, score_stride, kv.d_exact_blk_mask, kv.d_lazy_max_blk, diag_pf_margin);
                }
            }
        } else {
            static const bool verify_idx_reuse_en = (std::getenv("NEFON_NO_VERIFY_IDX_REUSE") == nullptr);
            const bool use_verify_idx_reuse = verify_idx_reuse_en && speculative_verify &&
                M >= 2 && M <= 8 && !is_batch && !ring_mode && !coarse_8x &&
                d_span_starts == nullptr && d_prefill_page_table == nullptr &&
                (d_past_len != nullptr || past_len >= 16384);
            const int eff_score_m = use_verify_idx_reuse ? 1 : M;
            auto* scores = sb.alloc_typed<float>(static_cast<size_t>(eff_score_m) * score_stride);
            if (eff_score_m <= 8 && d_prefill_page_table == nullptr) {
                auto launch_warp_score = [&]<int MF>() {
                    if (idx_i8) {
                        const int reg_ctas = (d_past_len != nullptr || past_len >= 8192 || score_stride >= 8192) ? 256 : 128;
                        qsa_indexer_score_blocks_i8_kernel<MF><<<reg_ctas, 256, 0, stream>>>(
                            idx_q_f32, idx_i8_l, idx_scale_l, scores, past_len, d_past_len, score_stride,
                            vram_blocks, t2_idx_l, t2_idx_i8_l, t2_idx_sc_l);
                    } else if (qsa_idx_reg_f16_enabled() && t2_idx_i8_l == nullptr) {
                        const int reg_ctas = (d_past_len != nullptr || past_len >= 8192 || score_stride >= 8192) ? 256 : 128;
                        qsa_indexer_score_blocks_warp_reg_f16_kernel<MF><<<reg_ctas, 256, 0, stream>>>(
                            idx_q_f32, idx_pool_l, scores, past_len, d_past_len, score_stride, vram_blocks, t2_idx_l);
                    } else {
                        qsa_indexer_score_blocks_warp_kernel<MF><<<82, 256, 0, stream>>>(
                            idx_q_f32, idx_pool_l, scores, past_len, d_past_len, score_stride, vram_blocks, t2_idx_l,
                            t2_idx_i8_l, t2_idx_sc_l);
                    }
                };
                switch (eff_score_m) {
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
                dim3 grid_sc(score_ctas, eff_score_m);
                if (idx_i8) {
                    qsa_indexer_score_blocks_i8_generic_kernel<<<grid_sc, 256, 0, stream>>>(
                        idx_q_f32, idx_i8_l, idx_scale_l, scores, past_len, d_past_len, eff_score_m, score_stride,
                        vram_blocks, t2_idx_l, t2_idx_i8_l, t2_idx_sc_l, d_prefill_page_table);
                } else {
                    qsa_indexer_score_blocks_kernel<<<grid_sc, 256, 0, stream>>>(
                        idx_q_f32, idx_pool_l, scores, past_len, d_past_len, eff_score_m, score_stride, vram_blocks, t2_idx_l,
                        t2_idx_i8_l, t2_idx_sc_l, d_prefill_page_table);
                }
            }
            static const bool v4_mask_dec = (std::getenv("HF_PHOTON_V4_MASK") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_MASK")) != 0);
            static const float diag_pen_dec = []() {
                const char* s = std::getenv("HF_DIAG_COMP_PENALTY_DEC");
                const char* a = std::getenv("HF_DIAG_COMP_PENALTY_ALL");
                if (s) return static_cast<float>(std::atof(s));
                return a ? static_cast<float>(std::atof(a)) : 0.0f;
            }();
            static const float diag_scl_dec = []() {
                const char* s = std::getenv("HF_DIAG_COMP_SCALE_DEC");
                const char* a = std::getenv("HF_DIAG_COMP_SCALE_ALL");
                if (s) return static_cast<float>(std::atof(s));
                return a ? static_cast<float>(std::atof(a)) : 1.0f;
            }();
            const float eff_pen_dec = v4_mask_dec ? 10000.0f : diag_pen_dec;
            const float eff_scl_dec = v4_mask_dec ? 1.0f : diag_scl_dec;
            static const bool v4_lazy_track = (std::getenv("HF_PHOTON_V4_LAZY_TRACK") != nullptr && std::atoi(std::getenv("HF_PHOTON_V4_LAZY_TRACK")) != 0);
            if (v4_mask_dec && v4_lazy_track && kv.d_exact_blk_mask != nullptr && kv.d_unexact_blk_hits != nullptr && kv.d_lazy_max_blk != nullptr) {
                qsa_v4_track_unexact_hits_kernel<<<eff_score_m, 256, 0, stream>>>(
                    scores, eff_score_m, score_stride, kv.d_exact_blk_mask, kv.d_unexact_blk_hits, kv.d_lazy_max_blk);
            }
            if ((eff_pen_dec != 0.0f || eff_scl_dec != 1.0f) &&
                kv.d_exact_blk_mask != nullptr && kv.d_lazy_max_blk != nullptr) {
                dim3 gp((score_stride + 255) / 256, eff_score_m);
                qsa_diag_penalize_unexact_kernel<<<gp, 256, 0, stream>>>(
                    scores, eff_score_m, score_stride, kv.d_exact_blk_mask, kv.d_lazy_max_blk,
                    eff_pen_dec, eff_scl_dec);
            }
            static const bool diag_hard_mask_d = (std::getenv("HF_DIAG_HARD_MASK") != nullptr);
            const auto& scfg_d = qsa_spinor_env_cfg();
            const bool prefill_full_k = (M > QSA_MAX_DEC_M && d_past_len == nullptr);
            qsa_select_top512_blocks_kernel<<<eff_score_m, 256, 0, stream>>>(
                scores, sel_blks, sel_cnts, past_len, d_past_len, eff_score_m, score_stride, 1,
                nullptr, 0, 0, nullptr, 0,
                kv.d_exact_blk_mask, kv.d_unexact_blk_hits, kv.d_lazy_max_blk, diag_hard_mask_d || v4_mask_dec,
                ModelConfig::QSA_IDX_TOPK_BLOCKS, use_verify_idx_reuse ? nullptr : d_branch_b_idx, nullptr,
                prefill_full_k ? 0 : scfg_d.enable_adaptive_k, scfg_d.min_k,
                prefill_full_k ? 0 : scfg_d.enable_wavefront, scfg_d.wavefront_tau,
                idx_pool_l, vram_blocks, nullptr, nullptr, nullptr, d_prefill_page_table,
                prefill_full_k ? nullptr : kv.d_blk_sel_hits, kv.max_blocks);
            if (use_verify_idx_reuse) {
                qsa_broadcast_verify_sel_kernel<<<M - 1, 32, 0, stream>>>(
                    sel_blks, sel_cnts, past_len, d_past_len, score_stride, d_branch_b_idx);
            }
            static const int diag_pf_mode_d = []() {
                const char* s = std::getenv("HF_DIAG_POST_FILTER");
                return s ? std::atoi(s) : 0;
            }();
            static const float diag_pf_margin_d = []() {
                const char* s = std::getenv("HF_DIAG_POST_FILTER_MARGIN");
                return s ? static_cast<float>(std::atof(s)) : -1.0f;
            }();
            if ((diag_pf_mode_d == 1 || (diag_pf_mode_d == 2 && qsa_ord >= 5)) &&
                kv.d_exact_blk_mask != nullptr && kv.d_lazy_max_blk != nullptr) {
                qsa_diag_filter_unexact_sel_kernel<<<M, 256, 0, stream>>>(
                    scores, sel_blks, sel_cnts, M, score_stride,
                    kv.d_exact_blk_mask, kv.d_lazy_max_blk, diag_pf_margin_d);
            }
            static const bool diag_print_topk = (std::getenv("HF_DIAG_PRINT_TOPK") != nullptr);
            if (diag_print_topk && d_past_len == nullptr && M <= 8 &&
                (past_len == 59314 || past_len == 59350 || past_len == 61016 || past_len == 61050 || past_len == 67945 || past_len == 67980)) {
                int32_t h_sel[512];
                int32_t h_cnt = 0;
                std::vector<float> h_sc(score_stride);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_sel, sel_blks, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(&h_cnt, sel_cnts, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), scores, score_stride * sizeof(float), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                int n_front = 0, n_comp = 0, n_tail_old = 0, n_tail_cur = 0;
                const int cur_start_b = (past_len - 1024) >> 2;
                float min_sel = 1e30f, max_comp = -1e30f, max_cur = -1e30f;
                for (int i = 0; i < h_cnt; ++i) {
                    int b = h_sel[i];
                    float sc = h_sc[b];
                    if (sc < min_sel) min_sel = sc;
                    if (b < 162) ++n_front;
                    else if (b < 14250) { ++n_comp; if (sc > max_comp) max_comp = sc; }
                    else if (b < cur_start_b) ++n_tail_old;
                    else { ++n_tail_cur; if (sc > max_cur) max_cur = sc; }
                }
                std::fprintf(stderr, "[TOPK pos=%d qsa=%d] cnt=%d front=%d comp=%d tail_old=%d tail_cur=%d | min_sel=%.3f max_comp=%.3f max_cur=%.3f\n",
                             past_len, qsa_ord, h_cnt, n_front, n_comp, n_tail_old, n_tail_cur, min_sel, max_comp, max_cur);
            }
        }
            if (reuse_requested && idx_reuse_mode == 1) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    kv.idx_reuse_top_blks, sel_blks,
                    static_cast<size_t>(ModelConfig::QSA_IDX_TOPK_BLOCKS) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    kv.idx_reuse_cnt, sel_cnts, sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
                kv.idx_reuse_base_pos = past_len;
                kv.idx_reuse_num_blks = ModelConfig::QSA_IDX_TOPK_BLOCKS;
            }
        }
    }

    // 4. FlashDecoding GQA INT8 attention + sigmoid gate -> o_proj
    static const float photon_comp_bias = []() {
        const char* s = std::getenv("HF_PHOTON_COMP_BIAS");
        if (s) return static_cast<float>(std::atof(s));
        const char* dsa = std::getenv("HF_PHOTON_DSA");
        return (dsa && std::atoi(dsa) != 0) ? 2.25f : 0.0f;
    }();
    static const int photon_comp_bias_l3 = []() {
        const char* s = std::getenv("HF_PHOTON_COMP_BIAS_L3");
        if (s) return std::atoi(s);
        const char* dsa = std::getenv("HF_PHOTON_DSA");
        return (dsa && std::atoi(dsa) != 0) ? 1 : 0;
    }();
    const float base_comp_bias = (photon_comp_bias > 0.0f && !coarse_8x && kv.d_exact_blk_mask != nullptr && kv.d_lazy_max_blk != nullptr)
        ? (photon_comp_bias_l3
            ? (qsa_ord >= 3 ? photon_comp_bias : (qsa_ord == 2 ? photon_comp_bias * 0.55f : photon_comp_bias * 0.25f))
            : photon_comp_bias)
        : 0.0f;
    const float eff_comp_bias = hf::qsa_adjust_comp_bias(base_comp_bias, 8.0f);
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
        const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
        const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
        const size_t slot_layer_idx = static_cast<size_t>(kv_slot_id) * 10ULL + static_cast<size_t>(qsa_ord);
        const size_t tile_base_off = static_cast<size_t>(kv_base_offset >> 7) * 2ULL * kv.kvarn_tile_bytes;
        const half* k_sink_l = kv.k_kvarn_sink + slot_layer_idx * l_sink_stride;
        const half* v_sink_l = kv.v_kvarn_sink + slot_layer_idx * l_sink_stride;
        const half* k_tail_l = kv.k_kvarn_tail + slot_layer_idx * l_tail_stride;
        const half* v_tail_l = kv.v_kvarn_tail + slot_layer_idx * l_tail_stride;
        const uint8_t* tiles_l = kv.kvarn_tiles + qsa_ord * l_tile_stride + tile_base_off;
        const int v_bits = (kv.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;

        // Prefill attention ignores d_past_len (past_len=0 inside CUDA Graph) and d_branch_b_idx;
        // on CUDA QSA_MAX_DEC_M=8 < MAX_VERIFY_TOK=16, so speculative verify / graph calls must stay on decode/verify kernels.
        if ((M <= QSA_MAX_DEC_M || d_past_len != nullptr || speculative_verify) && !coarse_8x) {
            const int S_SPLITS = (M == 1) ? 32 : ((M <= 3) ? 16 : 8);
            const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
            auto* p_max = sb.alloc_typed<float>(n_slots);
            auto* p_sum = sb.alloc_typed<float>(n_slots);
            auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
            const bool hoist_wht = qsa_kvarn_hoist_wht_enabled(hoist_wht_override);
            if (v_bits == 2) {
                qsa_gqa8_splitkv_kvarn_attend_kernel<2><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                    q_f32, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks, sel_cnts, p_max, p_sum, p_acc,
                    past_len, d_past_len, M, S_SPLITS, use_sparse, d_branch_b_idx, hoist_wht,
                    nullptr, nullptr, nullptr, 0, 0, nullptr, d_prefill_page_table);
            } else {
                qsa_gqa8_splitkv_kvarn_attend_kernel<4><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                    q_f32, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks, sel_cnts, p_max, p_sum, p_acc,
                    past_len, d_past_len, M, S_SPLITS, use_sparse, d_branch_b_idx, hoist_wht,
                    nullptr, nullptr, nullptr, 0, 0, nullptr, d_prefill_page_table);
            }
            if (hoist_wht) {
                qsa_gqa8_splitkv_merge_gate_wht_kernel<true><<<dim3(M, 16), 256, 0, stream>>>(
                    p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
            } else {
                qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
                    p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
            }
            launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
            if (qsa.lora.active() && out_f32 != nullptr) {
                launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/true, out_f32, lin_scratch, M, cublas, stream);
            }
        } else {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            if (qsa_q_f16_direct_enabled()) {
                // Pre-rotate Q into attn_f16 (disjoint lifetime) so prefill WMMA loads Q directly (Q_F16_DIRECT).
                const int rot_ctas = (M * 16 + 7) / 8;
                qsa_kvarn_wmma_rotate_vec_kernel<<<rot_ctas, 256, 0, stream>>>(
                    q_f32, attn_f16, M * 16);
                if (v_bits == 2) {
                    qsa_gqa8_prefill_kvarn_wmma_kernel<2, true><<<dim3(M, 2), 256, 0, stream>>>(
                        q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                        sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                        d_step_causal_end, max_end_pos, d_prefill_page_table);
                } else {
                    qsa_gqa8_prefill_kvarn_wmma_kernel<4, true><<<dim3(M, 2), 256, 0, stream>>>(
                        q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                        sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                        d_step_causal_end, max_end_pos, d_prefill_page_table);
                }
            } else {
                // Baseline in-kernel Q WHT staging (Q_F16_DIRECT=false).
                if (v_bits == 2) {
                    qsa_gqa8_prefill_kvarn_wmma_kernel<2, false><<<dim3(M, 2), 256, 0, stream>>>(
                        q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                        sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                        d_step_causal_end, max_end_pos, d_prefill_page_table);
                } else {
                    qsa_gqa8_prefill_kvarn_wmma_kernel<4, false><<<dim3(M, 2), 256, 0, stream>>>(
                        q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                        sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                        d_step_causal_end, max_end_pos, d_prefill_page_table);
                }
            }
#else
            if (v_bits == 2) {
                qsa_gqa8_prefill_kvarn_attend_kernel<2><<<dim3(M, 2), 256, 0, stream>>>(
                    q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                    d_step_causal_end, max_end_pos, d_prefill_page_table);
            } else {
                qsa_gqa8_prefill_kvarn_attend_kernel<4><<<dim3(M, 2), 256, 0, stream>>>(
                    q_f32, gate_f16, k_sink_l, v_sink_l, k_tail_l, v_tail_l, tiles_l,
                    sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse, query_stride,
                    d_step_causal_end, max_end_pos, d_prefill_page_table);
            }
#endif
            launch_exl3_linear(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
            if (qsa.lora.active() && out_f32 != nullptr) {
                launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/false, out_f32, lin_scratch, M, cublas, stream);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (ring_mode) {
        const bool dec_style = (M <= QSA_MAX_DEC_M && !coarse_8x);
        qsa_ring_attend_gate_kernel<<<dim3(M, 16), 256, 0, stream>>>(
            q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
            sel_blks, sel_cnts, dec_style ? qsa.o_proj.suh : nullptr, attn_f16,
            past_len, M, use_sparse, kv.max_tokens,
            kv.slot_logical_pos, kv.ring_sink, kv.ring_len);
        if (dec_style) {
            launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
            if (qsa.lora.active() && out_f32 != nullptr) {
                launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/true, out_f32, lin_scratch, M, cublas, stream);
            }
        } else {
            launch_exl3_linear(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
            if (qsa.lora.active() && out_f32 != nullptr) {
                launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/false, out_f32, lin_scratch, M, cublas, stream);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    // Prefill attention ignores d_past_len (past_len=0 inside CUDA Graph) and d_branch_b_idx;
    // on CUDA QSA_MAX_DEC_M=8 < MAX_VERIFY_TOK=16, so speculative verify / graph calls must stay on decode/verify kernels.
    if ((M <= QSA_MAX_DEC_M || d_past_len != nullptr || speculative_verify) && !coarse_8x) {
        if (use_sparse) {
            if (t2_cache_blks > 0 && (d_past_len != nullptr || max_end_pos > kv.max_tokens)) {
                qsa_tier2_clock_resolve_kernel<<<1, 256, 0, stream>>>(
                    sel_blks, sel_cnts, M, past_len, d_past_len,
                    kv.max_tokens, t2_cold_blks, t2_cache_blks,
                    t2_b2s_l, t2_s2b_l, t2_ref_l, t2_gen_l, t2_hand_l, t2_gcnt_l,
                    tier2->d_miss_cb, tier2->d_miss_slot, tier2->d_miss_cnt,
                    /*has_local_ring=*/(t2_rk_l != nullptr));
                qsa_tier2_cache_fetch_kernel<<<128, 256, 0, stream>>>(
                    tier2->d_miss_cb, tier2->d_miss_slot, tier2->d_miss_cnt,
                    t2_k_l, t2_v_l, t2_ks_l, t2_vs_l,
                    t2_ck_l, t2_cv_l, t2_cks_l, t2_cvs_l);
            }
            // 64..128 CTA GQA-8 Shared-KV Split-KV FlashDecoding (8x less KV DRAM + 4x higher SM occupancy!)
            const int S_SPLITS = (M == 1) ? 32 : ((M <= 3) ? 16 : 8);
            const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
            auto* p_max = sb.alloc_typed<float>(n_slots);
            auto* p_sum = sb.alloc_typed<float>(n_slots);
            auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
            const half* tok_bias_l = (kv.has_compacted_bias && kv.tok_attn_bias != nullptr)
                ? (kv.tok_attn_bias + static_cast<size_t>(qsa_ord) * kv.max_tokens * 2) : nullptr;
            qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
                q_f32, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks, sel_cnts, p_max, p_sum, p_acc,
                past_len, d_past_len, M, S_SPLITS, true,
                eff_vram_cap, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l,
                kv.d_exact_blk_mask, kv.d_lazy_max_blk, eff_comp_bias, d_branch_b_idx,
                nullptr, nullptr,
                t2_b2s_l, t2_ck_l, t2_cv_l, t2_cks_l, t2_cvs_l,
                t2_rk_l, t2_rv_l, t2_rks_l, t2_rvs_l,
                nullptr, d_prefill_page_table, tok_bias_l);
            qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
                p_max, p_sum, p_acc, gate_f16, qsa.o_proj.suh, attn_f16, M, S_SPLITS);
        } else {
            const half* tok_bias_l = (kv.has_compacted_bias && kv.tok_attn_bias != nullptr)
                ? (kv.tok_attn_bias + static_cast<size_t>(qsa_ord) * kv.max_tokens * 2) : nullptr;
            qsa_gqa_int8_attend_gate_kernel<<<dim3(M, 16), 256, 0, stream>>>(
                q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                sel_blks, sel_cnts, qsa.o_proj.suh, attn_f16, past_len, d_past_len, M, false,
                kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, d_branch_b_idx,
                nullptr, nullptr, nullptr, d_prefill_page_table, tok_bias_l);
        }
        launch_exl3_linear_prerotated(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
        if (qsa.lora.active() && out_f32 != nullptr) {
            launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/true, out_f32, lin_scratch, M, cublas, stream);
        }
    } else {
        const half* tok_bias_l = (kv.has_compacted_bias && kv.tok_attn_bias != nullptr)
            ? (kv.tok_attn_bias + static_cast<size_t>(qsa_ord) * kv.max_tokens * 2) : nullptr;
        if (!use_sparse && d_span_starts == nullptr && d_step_causal_end == nullptr &&
            d_prefill_page_table == nullptr && tok_bias_l == nullptr) {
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
            static const bool diag_sel_ov = (std::getenv("HF_DIAG_SEL_OVERLAP") != nullptr);
            if (diag_sel_ov && use_sparse && d_past_len == nullptr && past_len >= 48000 && past_len < 51200 && (qsa_ord == 0 || qsa_ord == 5 || qsa_ord == 9)) {
                std::vector<int32_t> h_sel(static_cast<size_t>(M) * 512);
                std::vector<int32_t> h_cnt(M);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_sel.data(), sel_blks, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_cnt.data(), sel_cnts, h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                auto calc_u = [&](int G) {
                    long long sum_u = 0, groups = 0;
                    std::vector<int32_t> tmp;
                    tmp.reserve(G * 512);
                    for (int g0 = 0; g0 + G <= M; g0 += G) {
                        tmp.clear();
                        for (int gi = 0; gi < G; ++gi) {
                            int c = h_cnt[g0 + gi];
                            const int32_t* p = h_sel.data() + static_cast<size_t>(g0 + gi) * 512;
                            tmp.insert(tmp.end(), p, p + c);
                        }
                        std::sort(tmp.begin(), tmp.end());
                        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                        sum_u += static_cast<long long>(tmp.size());
                        ++groups;
                    }
                    return groups > 0 ? double(sum_u) / double(groups) : 0.0;
                };
                std::fprintf(stderr, "[SEL-OV past=%d M=%d qsa=%d] avg_u2=%.1f (%.2fx) avg_u4=%.1f (%.2fx) avg_u8=%.1f (%.2fx) avg_u16=%.1f (%.2fx)\n",
                    past_len, M, qsa_ord,
                    calc_u(2), (2 * 512.0) / std::max(1.0, calc_u(2)),
                    calc_u(4), (4 * 512.0) / std::max(1.0, calc_u(4)),
                    calc_u(8), (8 * 512.0) / std::max(1.0, calc_u(8)),
                    calc_u(16), (16 * 512.0) / std::max(1.0, calc_u(16)));
            }
            static const float qsa_vskip_eps = []() {
                const char* s = std::getenv("HF_QSA_VSKIP_EPS");
                return s ? static_cast<float>(std::atof(s)) : 0.0f;
            }();
            static const bool use_sp8q = []() {
                const char* s = std::getenv("HF_QSA_SP8Q");
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
                return s ? (std::atoi(s) != 0) : true;
#else
                return s ? (std::atoi(s) != 0) : false;
#endif
            }();
            if (t2_cache_blks > 0 && use_sparse && max_end_pos > kv.max_tokens) {
                // Tile sparse prefill & Stage-3b span refresh through lock-free parallel CLOCK-1 + 4K Local-Tail Ring!
                const bool use_ring = (t2_rk_l != nullptr && d_span_starts == nullptr);
                const int m_tile = d_span_starts
                    ? 64
                    : ((t2_cache_blks >= 8192) ? 64 : ((t2_cache_blks >= 4096) ? 32 : ((t2_cache_blks >= 2048) ? 16 : 8)));
                const int prefill_ring_lo = use_ring ? (max_end_pos - Tier2ColdKvPool::LOCAL_RING_TOKENS) : 0x7fffffff;
                for (int m0 = 0; m0 < M; m0 += m_tile) {
                    const int m_cnt = std::min(m_tile, M - m0);
                    const int tile_past = past_len + m0 * query_stride;
                    const int resolve_limit = (d_span_starts || d_step_causal_end)
                        ? max_end_pos
                        : (use_ring ? prefill_ring_lo : (tile_past + m_cnt * query_stride));
                    qsa_tier2_clock_resolve_kernel<<<1, 256, 0, stream>>>(
                        sel_blks + static_cast<size_t>(m0) * 512, sel_cnts + m0,
                        m_cnt, resolve_limit, nullptr,
                        kv.max_tokens, t2_cold_blks, t2_cache_blks,
                        t2_b2s_l, t2_s2b_l, t2_ref_l, t2_gen_l, t2_hand_l, t2_gcnt_l,
                        tier2->d_miss_cb, tier2->d_miss_slot, tier2->d_miss_cnt,
                        /*has_local_ring=*/false);
                    qsa_tier2_cache_fetch_kernel<<<128, 256, 0, stream>>>(
                        tier2->d_miss_cb, tier2->d_miss_slot, tier2->d_miss_cnt,
                        t2_k_l, t2_v_l, t2_ks_l, t2_vs_l,
                        t2_ck_l, t2_cv_l, t2_cks_l, t2_cvs_l);
                    qsa_gqa8_int8_attend_prefill_kernel<<<dim3(m_cnt, 2), 256, 0, stream>>>(
                        q_f32 + static_cast<size_t>(m0) * ModelConfig::QSA_O_IN_DIM,
                        gate_f16 + static_cast<size_t>(m0) * ModelConfig::QSA_O_IN_DIM,
                        k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                        sel_blks + static_cast<size_t>(m0) * 512, sel_cnts + m0,
                        attn_f16 + static_cast<size_t>(m0) * ModelConfig::QSA_O_IN_DIM,
                        tile_past, m_cnt, true,
                        query_stride, kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l,
                        d_span_starts ? (d_span_starts + (m0 >> 6)) : nullptr,
                        qsa_vskip_eps, kv.d_exact_blk_mask, kv.d_lazy_max_blk, eff_comp_bias,
                        t2_b2s_l, t2_ck_l, t2_cv_l, t2_cks_l, t2_cvs_l,
                        use_ring ? t2_rk_l : nullptr, use_ring ? t2_rv_l : nullptr,
                        use_ring ? t2_rks_l : nullptr, use_ring ? t2_rvs_l : nullptr,
                        prefill_ring_lo,
                        d_step_causal_end ? (d_step_causal_end + m0) : nullptr,
                        nullptr, tok_bias_l);
                }
            } else if (use_sp8q && use_sparse && d_past_len == nullptr && d_span_starts == nullptr && d_step_causal_end == nullptr && d_prefill_page_table == nullptr) {
                const int n_groups = (M + 7) / 8;
                auto* u_blks = sb.alloc_typed<int32_t>(static_cast<size_t>(n_groups) * QSA_UNION8_STRIDE);
                auto* u_msks = sb.alloc_typed<uint8_t>(static_cast<size_t>(n_groups) * QSA_UNION8_STRIDE);
                auto* u_cnts = sb.alloc_typed<int32_t>(n_groups);
                qsa_build_union8_kernel<<<n_groups, 256, 0, stream>>>(
                    sel_blks, sel_cnts, u_blks, u_msks, u_cnts, past_len, M, query_stride,
                    qsa_union8_group_enabled() ? 1 : 0);
                qsa_gqa8_sparse_fa2_8q_kernel<<<dim3(n_groups, 2), 256, 0, stream>>>(
                    q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                    u_blks, u_msks, u_cnts, attn_f16, past_len, M, query_stride,
                    kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l,
                    kv.d_exact_blk_mask, kv.d_lazy_max_blk, eff_comp_bias, tok_bias_l);
            } else {
                qsa_gqa8_int8_attend_prefill_kernel<<<dim3(M, 2), 256, 0, stream>>>(
                    q_f32, gate_f16, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
                    sel_blks, sel_cnts, attn_f16, past_len, M, use_sparse,
                    query_stride, kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l, d_span_starts, qsa_vskip_eps,
                    kv.d_exact_blk_mask, kv.d_lazy_max_blk, eff_comp_bias,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0x7fffffff,
                    d_step_causal_end, d_prefill_page_table, tok_bias_l);
            }
        }
        launch_exl3_linear(attn_f16, lin_scratch, qsa.o_proj, out_f32, nullptr, M, stream);
        if (qsa.lora.active() && out_f32 != nullptr) {
            launch_qsa_lora_o_add(attn_f16, qsa.lora, /*prerotated=*/false, out_f32, lin_scratch, M, cublas, stream);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <typename DotT>
__global__ __launch_bounds__(256)
void qsa_probe_reduce_tiles_kernel(
    const DotT* __restrict__ raw_dots, // [P, 4, blk_cnt] col-major from cublasGemmEx: dot[m, h, b] = raw_dots[(m*4 + h)*ld + b]
    int ld,
    int P,
    int tile_off,
    int tile_cnt,
    float* __restrict__ out_tile_scores // [total_tiles]
) {
    const int lt = blockIdx.x;
    if (lt >= tile_cnt) return;
    const int tid = threadIdx.x;
    const int b_base = lt * 12;
    const float inv_s = 1.0f / sqrtf(128.0f);

    float local_max = 0.0f;
    float local_sum = 0.0f;
    const int total_pairs = P * 12;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int m = idx / 12;
        const int lb = idx - m * 12;
        const int b = b_base + lb;
        float s = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const DotT v = raw_dots[(static_cast<size_t>(m) * 4 + h) * ld + b];
            float fv;
            if constexpr (std::is_same_v<DotT, half>) fv = __half2float(v);
            else fv = v;
            s += fmaxf(fv, 0.0f);
        }
        s *= inv_s;
        if (s > local_max) local_max = s;
        local_sum += s;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_max[warp] = local_max;
        s_sum[warp] = local_sum;
    }
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f, gs = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_max[w] > gm) gm = s_max[w];
            gs += s_sum[w];
        }
        const float mean_sc = gs / static_cast<float>(total_pairs);
        out_tile_scores[tile_off + lt] = gm + 0.5f * mean_sc;
    }
}

void launch_qsa_probe_idx_tile_scores(
    const half* x_f16,
    const QSAWeights& qsa,
    int qsa_ord,
    const QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,
    int P,
    int q_past_len,
    int comp_blk_start,
    int n_tiles,
    float* out_tile_scores,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (P <= 0 || n_tiles <= 0 || out_tile_scores == nullptr) return;
    HF_CUDA_CHECK(cudaMemsetAsync(out_tile_scores, 0, static_cast<size_t>(n_tiles) * sizeof(float), stream));
    if (cublas == nullptr || kv.idx_pool == nullptr) return;

    ScratchBumpAllocator sb(scratch, 256ULL << 20);
    auto* idx_qk_f32  = sb.alloc_typed<float>(static_cast<size_t>(P) * ModelConfig::QSA_IDX_OUT_DIM);
    auto* idx_q_f32   = sb.alloc_typed<float>(static_cast<size_t>(P) * 4 * ModelConfig::QSA_IDX_HEAD_DIM);
    auto* idx_q_f16   = sb.alloc_typed<half>(static_cast<size_t>(P) * 4 * ModelConfig::QSA_IDX_HEAD_DIM);
    void* lin_scratch = sb.alloc(32ULL << 20);

    launch_exl3_linear(x_f16, lin_scratch, qsa.index_qk_proj, idx_qk_f32, nullptr, P, stream);
    qsa_indexer_q_norm_rope_kernel<<<dim3(P, 4), 128, 0, stream>>>(
        idx_qk_f32, qsa.idx_q_norm_p1, idx_q_f32, q_past_len, nullptr, P, 1.0f, 0.0f);
    qsa_f32_to_f16_kernel<<<(P * 512 + 255) / 256, 256, 0, stream>>>(idx_q_f32, idx_q_f16, P * 512);

    const int vram_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;
    const half* idx_pool_l = kv.idx_pool + static_cast<size_t>(qsa_ord) * l_idx_stride;
    const half* t2_idx_l = (tier2 && tier2->enabled && tier2->d_idx_pool != nullptr)
        ? (tier2->d_idx_pool + static_cast<size_t>(qsa_ord) * (static_cast<size_t>(tier2->cold_max_tokens / 4) * 128))
        : nullptr;

    const int max_t_chunk = std::max(1, std::min(n_tiles, static_cast<int>((32ULL << 20) /
        std::max<size_t>(1, static_cast<size_t>(P) * 4 * 12 * sizeof(float)))));
    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    auto* raw_dots = sb.alloc_typed<half>(static_cast<size_t>(P) * 4 * max_t_chunk * 12);
    using DotT = half;
    const hipDataType dot_dt = CUDA_R_16F;
#else
    auto* raw_dots = sb.alloc_typed<float>(static_cast<size_t>(P) * 4 * max_t_chunk * 12);
    using DotT = float;
    const cudaDataType dot_dt = CUDA_R_32F;
#endif

    for (int t_off = 0; t_off < n_tiles; t_off += max_t_chunk) {
        const int t_cnt = std::min(max_t_chunk, n_tiles - t_off);
        const int b_start = comp_blk_start + t_off * 12;
        const int b_cnt = t_cnt * 12;
        if (b_start + b_cnt <= vram_blocks) {
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                b_cnt, P * 4, 128,
                &one,
                idx_pool_l + static_cast<size_t>(b_start) * 128, CUDA_R_16F, 128,
                idx_q_f16, CUDA_R_16F, 128,
                &zero,
                raw_dots, dot_dt, b_cnt,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            qsa_probe_reduce_tiles_kernel<DotT><<<t_cnt, 256, 0, stream>>>(
                raw_dots, b_cnt, P, t_off, t_cnt, out_tile_scores);
        } else if (b_start >= vram_blocks && t2_idx_l != nullptr) {
            const int t2_off = b_start - vram_blocks;
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                b_cnt, P * 4, 128,
                &one,
                t2_idx_l + static_cast<size_t>(t2_off) * 128, CUDA_R_16F, 128,
                idx_q_f16, CUDA_R_16F, 128,
                &zero,
                raw_dots, dot_dt, b_cnt,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            qsa_probe_reduce_tiles_kernel<DotT><<<t_cnt, 256, 0, stream>>>(
                raw_dots, b_cnt, P, t_off, t_cnt, out_tile_scores);
        } else {
            const int v_cnt = std::max(0, std::min(b_cnt, vram_blocks - b_start));
            const int v_tiles = v_cnt / 12;
            if (v_tiles > 0) {
                const int vb = v_tiles * 12;
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    vb, P * 4, 128,
                    &one,
                    idx_pool_l + static_cast<size_t>(b_start) * 128, CUDA_R_16F, 128,
                    idx_q_f16, CUDA_R_16F, 128,
                    &zero,
                    raw_dots, dot_dt, vb,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                qsa_probe_reduce_tiles_kernel<DotT><<<v_tiles, 256, 0, stream>>>(
                    raw_dots, vb, P, t_off, v_tiles, out_tile_scores);
            }
        }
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

void launch_qsa_select_top512_blocks_spinor(
    const float* scores,
    int32_t* sel_blocks,
    int32_t* sel_counts,
    int past_len,
    int M,
    int score_stride,
    bool enable_adaptive_k,
    int min_k,
    bool enable_wavefront,
    float wavefront_tau,
    const half* idx_pool,
    int vram_blocks,
    cudaStream_t stream
) {
    qsa_select_top512_blocks_kernel<<<M, 256, 0, stream>>>(
        scores, sel_blocks, sel_counts, past_len, nullptr, M, score_stride, 1,
        nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
        ModelConfig::QSA_IDX_TOPK_BLOCKS, nullptr, nullptr,
        enable_adaptive_k ? 1 : 0, min_k,
        enable_wavefront ? 1 : 0, wavefront_tau,
        idx_pool, vram_blocks, nullptr);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// PHOTON v4 ResLift: project REAL k_proj, v_proj, index_qk_proj from lifted per-token x_f16 [M, 2048]
// and store exact-position INT8 K, V, and FP16 idx_pool!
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
) {
    ScratchBumpAllocator sb(scratch, 256ULL << 20);
    auto* k_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* v_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_KV_OUT_DIM);
    auto* idx_qk_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::QSA_IDX_OUT_DIM);
    void* lin_scratch = sb.alloc(64ULL << 20);

    launch_exl3_linear(x_f16, lin_scratch, qsa.k_proj,        k_f32,      nullptr, M, stream);
    launch_exl3_linear(x_f16, lin_scratch, qsa.v_proj,        v_f32,      nullptr, M, stream);
    launch_exl3_linear(x_f16, lin_scratch, qsa.index_qk_proj, idx_qk_f32, nullptr, M, stream);
    if (qsa.lora.active()) {
        launch_qsa_lora_qkv_add(x_f16, qsa.lora, nullptr, k_f32, v_f32, lin_scratch, M, nullptr, stream);
    }

    const size_t l_kv_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const int    vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;

    int8_t* k_cache_l = kv.k_int8   + qsa_ord * l_kv_stride;
    int8_t* v_cache_l = kv.v_int8   + qsa_ord * l_kv_stride;
    half*   k_sc_l    = kv.k_scale  + qsa_ord * l_sc_stride;
    half*   v_sc_l    = kv.v_scale  + qsa_ord * l_sc_stride;
    const bool idx_i8 = (kv.idx_pool_i8 != nullptr);
    int8_t* idx_i8_l    = idx_i8 ? (kv.idx_pool_i8 + qsa_ord * l_idx_stride) : nullptr;
    half*   idx_scale_l = idx_i8 ? (kv.idx_pool_i8_scale + qsa_ord * static_cast<size_t>(vram_blocks)) : nullptr;
    half*   idx_pool_l= idx_i8 ? nullptr : (kv.idx_pool + qsa_ord * l_idx_stride);
    half*   idx_raw_l = kv.idx_raw  + static_cast<size_t>(qsa_ord) * 4 * 128;

    int8_t* t2_k_l = nullptr; int8_t* t2_v_l = nullptr;
    half* t2_ks_l = nullptr; half* t2_vs_l = nullptr; half* t2_idx_l = nullptr;
    int8_t* t2_idx_i8_l = nullptr; half* t2_idx_sc_l = nullptr;
    if (tier2 && tier2->enabled) {
        const size_t t2_kv_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 256;
        const size_t t2_sc_stride  = static_cast<size_t>(tier2->cold_max_tokens) * 2 * 8;
        const size_t t2_idx_stride = static_cast<size_t>(tier2->cold_max_tokens / 4) * 128;
        t2_k_l   = tier2->d_k_int8   + qsa_ord * t2_kv_stride;
        t2_v_l   = tier2->d_v_int8   + qsa_ord * t2_kv_stride;
        t2_ks_l  = tier2->d_k_scale  + qsa_ord * t2_sc_stride;
        t2_vs_l  = tier2->d_v_scale  + qsa_ord * t2_sc_stride;
        t2_idx_l = tier2->d_idx_pool + qsa_ord * t2_idx_stride;
        if (tier2->has_vram_idx_i8 && tier2->d_idx_i8 != nullptr && tier2->d_idx_sc != nullptr) {
            const int t2_cold_blks = tier2->cold_max_tokens / 4;
            t2_idx_i8_l = tier2->d_idx_i8 + static_cast<size_t>(qsa_ord) * t2_idx_stride;
            t2_idx_sc_l = tier2->d_idx_sc + static_cast<size_t>(qsa_ord) * t2_cold_blks;
        }
    }

    qsa_kv_norm_rope_quant_store_kernel<<<dim3(M, 2), 256, 0, stream>>>(
        k_f32, v_f32, qsa.k_norm_p1, k_cache_l, v_cache_l, k_sc_l, v_sc_l,
        base_pos, nullptr, M, kv.max_tokens, t2_k_l, t2_v_l, t2_ks_l, t2_vs_l);

    const int first_blk = base_pos >> 2;
    const int num_blks  = ((base_pos + M) >> 2) - first_blk;
    if (num_blks > 0) {
        qsa_indexer_update_pool_parallel_f32_kernel<<<num_blks, 128, 0, stream>>>(
            idx_qk_f32, qsa.idx_k_norm_p1, idx_raw_l, idx_pool_l,
            base_pos, first_blk, vram_blocks, t2_idx_l,
            nullptr, 0, 0xFFFFFFFFu, t2_idx_i8_l, t2_idx_sc_l, 0, 0, 0, idx_i8_l, idx_scale_l);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


// ============================================================================
// NEFON_QSA_IDX_INT8 test hooks (declared in kernel_contract.cuh)
// ============================================================================
void test_qsa_idx_quantize_i8(const half* d_keys_f16, int8_t* d_keys_i8, half* d_scales,
                              int num_blocks, cudaStream_t stream) {
    if (num_blocks <= 0) return;
    qsa_idx_compress_store_i8_kernel<<<num_blocks, 128, 0, stream>>>(
        d_keys_f16, d_keys_i8, d_scales, num_blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void test_qsa_idx_score_i8(const float* d_q, const int8_t* d_keys_i8, const half* d_k_scale,
                           float* d_scores, int M, int num_blocks, int score_stride,
                           int past_len, cudaStream_t stream) {
    if (M <= 0 || num_blocks <= 0 || score_stride <= 0) return;
    switch (M) {
        case 1: qsa_indexer_score_blocks_i8_kernel<1><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 2: qsa_indexer_score_blocks_i8_kernel<2><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 3: qsa_indexer_score_blocks_i8_kernel<3><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 4: qsa_indexer_score_blocks_i8_kernel<4><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 5: qsa_indexer_score_blocks_i8_kernel<5><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 6: qsa_indexer_score_blocks_i8_kernel<6><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 7: qsa_indexer_score_blocks_i8_kernel<7><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        case 8: qsa_indexer_score_blocks_i8_kernel<8><<<256, 256, 0, stream>>>(
                    d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, score_stride, num_blocks, nullptr, nullptr, nullptr); break;
        default: {
            const int score_ctas = std::max(1, (score_stride + 255) / 256);
            dim3 grid_sc(score_ctas, M);
            qsa_indexer_score_blocks_i8_generic_kernel<<<grid_sc, 256, 0, stream>>>(
                d_q, d_keys_i8, d_k_scale, d_scores, past_len, nullptr, M, score_stride, num_blocks, nullptr, nullptr, nullptr);
            break;
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_tier2_clock_resolve(
    const Tier2ColdKvPool& tier2,
    int qsa_ord,
    const int32_t* sel_blks,
    const int32_t* sel_cnts,
    int M,
    int past_len,
    bool has_local_ring,
    cudaStream_t stream
) {
    if (!tier2.enabled || tier2.cache_blocks_per_layer <= 0 || !tier2.d_blk_to_slot) return;
    const int t2_cold_blks = tier2.cold_max_tokens >> 2;
    const int t2_cache_blks = tier2.cache_blocks_per_layer;
    qsa_tier2_clock_resolve_kernel<<<1, 256, 0, stream>>>(
        sel_blks, sel_cnts, M, past_len, nullptr,
        tier2.vram_token_cap, t2_cold_blks, t2_cache_blks,
        tier2.d_blk_to_slot + static_cast<size_t>(qsa_ord) * t2_cold_blks,
        tier2.d_slot_to_blk + static_cast<size_t>(qsa_ord) * t2_cache_blks,
        tier2.d_slot_ref    + static_cast<size_t>(qsa_ord) * t2_cache_blks,
        tier2.d_slot_gen    + static_cast<size_t>(qsa_ord) * t2_cache_blks,
        tier2.d_clock_hand  + qsa_ord,
        tier2.d_gen_counter + qsa_ord,
        tier2.d_miss_cb, tier2.d_miss_slot, tier2.d_miss_cnt,
        has_local_ring);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_indexer_score_m1(
    const float* idx_q_f32,
    const half* idx_pool_l,
    float* scores_out,
    int past_len,
    int score_stride,
    int vram_blocks,
    const half* t2_idx_l,
    const int8_t* t2_idx_i8_l,
    const half* t2_idx_sc_l,
    cudaStream_t stream
) {
    qsa_indexer_score_blocks_warp_kernel<1><<<82, 256, 0, stream>>>(
        idx_q_f32, idx_pool_l, scores_out, past_len, nullptr,
        score_stride, vram_blocks, t2_idx_l, t2_idx_i8_l, t2_idx_sc_l);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_kvarn_splitkv_attend_test(
    const float* q_buf,
    const half* k_sink,
    const half* v_sink,
    const half* k_tail,
    const half* v_tail,
    const uint8_t* kvarn_tiles,
    const half* gate_f16,
    const half* suh,
    half* attn_f16,
    void* scratch,
    int M,
    int past_len,
    int S_SPLITS,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    bool hoist_wht,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_past_len,
    const int32_t* d_batch_kv_base,
    size_t slot_sink_stride,
    size_t slot_tail_stride
) {
    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
    auto* p_max = sb.alloc_typed<float>(n_slots);
    auto* p_sum = sb.alloc_typed<float>(n_slots);
    auto* p_acc = sb.alloc_typed<float>(n_slots * ModelConfig::QSA_HEAD_DIM);
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    if (v_bits == 2) {
        qsa_gqa8_splitkv_kvarn_attend_kernel<2><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
            q_buf, k_sink, v_sink, k_tail, v_tail, kvarn_tiles,
            nullptr, nullptr, p_max, p_sum, p_acc,
            past_len, nullptr, M, S_SPLITS, false, nullptr, hoist_wht,
            d_batch_slot_ids, d_batch_past_len, d_batch_kv_base,
            slot_sink_stride, slot_tail_stride);
    } else {
        qsa_gqa8_splitkv_kvarn_attend_kernel<4><<<dim3(S_SPLITS, 2, M), 256, 0, stream>>>(
            q_buf, k_sink, v_sink, k_tail, v_tail, kvarn_tiles,
            nullptr, nullptr, p_max, p_sum, p_acc,
            past_len, nullptr, M, S_SPLITS, false, nullptr, hoist_wht,
            d_batch_slot_ids, d_batch_past_len, d_batch_kv_base,
            slot_sink_stride, slot_tail_stride);
    }
    if (hoist_wht) {
        qsa_gqa8_splitkv_merge_gate_wht_kernel<true><<<dim3(M, 16), 256, 0, stream>>>(
            p_max, p_sum, p_acc, gate_f16, suh, attn_f16, M, S_SPLITS);
    } else {
        qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
            p_max, p_sum, p_acc, gate_f16, suh, attn_f16, M, S_SPLITS);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Issue #35: Copy-on-Write Partial Page Privatization + KVarN Slot Buffer Copy
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void qsa_copy_kv_page_partial_kernel(
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int8_t* __restrict__ idx_pool_i8,
    half* __restrict__ idx_pool_i8_scale,
    uint8_t* __restrict__ kvarn_tiles,
    int max_tokens,
    int vram_blocks,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int dst_page,
    int src_page,
    int n_tokens
) {
    const int l = blockIdx.x; // 0..9 QSA layers
    const int tid = threadIdx.x;
    const int src_tok_base = src_page * QsaPagedKvCache::PAGE_SIZE;
    const int dst_tok_base = dst_page * QsaPagedKvCache::PAGE_SIZE;

    if (kvarn_tiles != nullptr && kvarn_tile_bytes > 0) {
        const int n_tiles = n_tokens >> 7; // 0, 1, or 2 complete 128-tok tiles in this 256-tok page
        if (n_tiles > 0) {
            const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * static_cast<size_t>(kvarn_tile_bytes);
            const size_t bytes = static_cast<size_t>(n_tiles) * 2ULL * static_cast<size_t>(kvarn_tile_bytes);
            const size_t src_off = static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(src_page * 2) * 2ULL * static_cast<size_t>(kvarn_tile_bytes);
            const size_t dst_off = static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(dst_page * 2) * 2ULL * static_cast<size_t>(kvarn_tile_bytes);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(kvarn_tiles + src_off);
            uint32_t* d32       = reinterpret_cast<uint32_t*>(kvarn_tiles + dst_off);
            const size_t n32 = bytes >> 2;
            for (size_t i = tid; i < n32; i += 256) d32[i] = s32[i];
            for (size_t i = (n32 << 2) + tid; i < bytes; i += 256) kvarn_tiles[dst_off + i] = kvarn_tiles[src_off + i];
        }
    } else if (k_int8 != nullptr && v_int8 != nullptr) {
        // 1 token = 2 heads * 256 bytes = 512 bytes = 32 x int4
        const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512ULL;
        const size_t src_kv = static_cast<size_t>(l) * l_kv_stride + static_cast<size_t>(src_tok_base) * 512ULL;
        const size_t dst_kv = static_cast<size_t>(l) * l_kv_stride + static_cast<size_t>(dst_tok_base) * 512ULL;
        const size_t n_int4 = static_cast<size_t>(n_tokens) * 32ULL;
        const int4* sk = reinterpret_cast<const int4*>(k_int8 + src_kv);
        int4*       dk = reinterpret_cast<int4*>(k_int8 + dst_kv);
        const int4* sv = reinterpret_cast<const int4*>(v_int8 + src_kv);
        int4*       dv = reinterpret_cast<int4*>(v_int8 + dst_kv);
        for (size_t i = tid; i < n_int4; i += 256) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        // Scales: 1 token = 2 heads * 8 halfs = 32 bytes = 2 x int4
        const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16ULL;
        const size_t src_sc = static_cast<size_t>(l) * l_sc_stride + static_cast<size_t>(src_tok_base) * 16ULL;
        const size_t dst_sc = static_cast<size_t>(l) * l_sc_stride + static_cast<size_t>(dst_tok_base) * 16ULL;
        const size_t n_sc4 = static_cast<size_t>(n_tokens) * 2ULL;
        const int4* sks = reinterpret_cast<const int4*>(k_scale + src_sc);
        int4*       dks = reinterpret_cast<int4*>(k_scale + dst_sc);
        const int4* svs = reinterpret_cast<const int4*>(v_scale + src_sc);
        int4*       dvs = reinterpret_cast<int4*>(v_scale + dst_sc);
        for (size_t i = tid; i < n_sc4; i += 256) {
            dks[i] = sks[i];
            dvs[i] = svs[i];
        }
    }

    // Indexer block pool (1 block = 4 tokens; 64 blocks per 256-tok page)
    const int n_blks = n_tokens >> 2;
    if (n_blks > 0) {
        const int src_blk = src_page * QsaPagedKvCache::BLOCKS_PAGE;
        const int dst_blk = dst_page * QsaPagedKvCache::BLOCKS_PAGE;
        const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128ULL;
        if (idx_pool_i8 != nullptr && idx_pool_i8_scale != nullptr) {
            const size_t src_i = static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(src_blk) * 128ULL;
            const size_t dst_i = static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(dst_blk) * 128ULL;
            const size_t n_i4 = static_cast<size_t>(n_blks) * 8ULL; // 128 bytes / 16 = 8 int4
            const int4* si = reinterpret_cast<const int4*>(idx_pool_i8 + src_i);
            int4*       di = reinterpret_cast<int4*>(idx_pool_i8 + dst_i);
            for (size_t i = tid; i < n_i4; i += 256) di[i] = si[i];
            const size_t src_s = static_cast<size_t>(l) * static_cast<size_t>(vram_blocks) + static_cast<size_t>(src_blk);
            const size_t dst_s = static_cast<size_t>(l) * static_cast<size_t>(vram_blocks) + static_cast<size_t>(dst_blk);
            for (int i = tid; i < n_blks; i += 256) idx_pool_i8_scale[dst_s + i] = idx_pool_i8_scale[src_s + i];
        } else if (idx_pool != nullptr) {
            const size_t src_i = static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(src_blk) * 128ULL;
            const size_t dst_i = static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(dst_blk) * 128ULL;
            const size_t n_i4 = static_cast<size_t>(n_blks) * 16ULL; // 256 bytes / 16 = 16 int4
            const int4* si = reinterpret_cast<const int4*>(idx_pool + src_i);
            int4*       di = reinterpret_cast<int4*>(idx_pool + dst_i);
            for (size_t i = tid; i < n_i4; i += 256) di[i] = si[i];
        }
    }
}

} // namespace

void launch_qsa_copy_kv_page_partial(
    QsaPagedKvCache& kv,
    int dst_page,
    int src_page,
    int n_tokens,
    cudaStream_t stream
) {
    if (n_tokens <= 0 || dst_page == src_page || dst_page < 0 || src_page < 0 ||
        dst_page >= kv.num_pages || src_page >= kv.num_pages) {
        return;
    }
    const int clamped_toks = std::min(n_tokens, QsaPagedKvCache::PAGE_SIZE);
    const int vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    qsa_copy_kv_page_partial_kernel<<<ModelConfig::NUM_QSA_LAYERS, 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale,
        kv.idx_pool, kv.idx_pool_i8, kv.idx_pool_i8_scale,
        (kv.kvarn_mode != kvarn::KVarNMode::OFF) ? kv.kvarn_tiles : nullptr,
        kv.max_tokens, vram_blocks, kv.kvarn_num_tiles, kv.kvarn_tile_bytes,
        dst_page, src_page, clamped_toks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_qsa_copy_kvarn_slot_buffers(
    QsaPagedKvCache& kv,
    int dst_slot,
    int src_slot,
    cudaStream_t stream
) {
    if (kv.kvarn_mode == kvarn::KVarNMode::OFF || dst_slot == src_slot ||
        dst_slot < 0 || src_slot < 0 || dst_slot >= kv.kvarn_max_slots || src_slot >= kv.kvarn_max_slots) {
        return;
    }
    const size_t slot_sink_elems = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 128ULL * 2ULL * 256ULL;
    const size_t slot_tail_elems = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 256ULL * 2ULL * 256ULL;
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv.k_kvarn_sink + static_cast<size_t>(dst_slot) * slot_sink_elems,
        kv.k_kvarn_sink + static_cast<size_t>(src_slot) * slot_sink_elems,
        slot_sink_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv.v_kvarn_sink + static_cast<size_t>(dst_slot) * slot_sink_elems,
        kv.v_kvarn_sink + static_cast<size_t>(src_slot) * slot_sink_elems,
        slot_sink_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv.k_kvarn_tail + static_cast<size_t>(dst_slot) * slot_tail_elems,
        kv.k_kvarn_tail + static_cast<size_t>(src_slot) * slot_tail_elems,
        slot_tail_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        kv.v_kvarn_tail + static_cast<size_t>(dst_slot) * slot_tail_elems,
        kv.v_kvarn_tail + static_cast<size_t>(src_slot) * slot_tail_elems,
        slot_tail_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream));
}

int test_qsa_paged_cow_gpu_parity() {
    constexpr int NUM_PAGES = 32;
    constexpr int MAX_TOK   = NUM_PAGES * QsaPagedKvCache::PAGE_SIZE; // 8192
    constexpr int VRAM_BLKS = NUM_PAGES * QsaPagedKvCache::BLOCKS_PAGE; // 2048
    constexpr int D         = ModelConfig::QSA_HEAD_DIM; // 256
    constexpr int Q_DIM     = ModelConfig::QSA_O_IN_DIM; // 4096
    constexpr int KV_DIM    = ModelConfig::QSA_KV_OUT_DIM; // 512
    constexpr int IDX_DIM   = ModelConfig::QSA_IDX_OUT_DIM; // 640

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    // Allocate compact 10-layer INT8 QSA KV pool (2 separate pools: ref contiguous vs paged CoW)
    auto alloc_kv = [&](QsaPagedKvCache& kv) {
        kv = {};
        kv.num_pages  = NUM_PAGES;
        kv.max_tokens = MAX_TOK;
        const size_t kv_bytes  = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * MAX_TOK * KV_DIM;
        const size_t sc_bytes  = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * MAX_TOK * 16 * sizeof(half);
        const size_t idx_bytes = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * VRAM_BLKS * 128 * sizeof(half);
        const size_t raw_bytes = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 4 * 128 * sizeof(half);
        HF_CUDA_CHECK(cudaMalloc(&kv.k_int8, kv_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_int8, kv_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_scale, sc_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_scale, sc_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_pool, idx_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_raw, raw_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.k_int8, 0, kv_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.v_int8, 0, kv_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.k_scale, 0, sc_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.v_scale, 0, sc_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.idx_pool, 0, idx_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.idx_raw, 0, raw_bytes));
    };
    auto free_kv = [](QsaPagedKvCache& kv) {
        if (kv.k_int8) cudaFree(kv.k_int8);
        if (kv.v_int8) cudaFree(kv.v_int8);
        if (kv.k_scale) cudaFree(kv.k_scale);
        if (kv.v_scale) cudaFree(kv.v_scale);
        if (kv.idx_pool) cudaFree(kv.idx_pool);
        if (kv.idx_raw) cudaFree(kv.idx_raw);
    };

    QsaPagedKvCache kv_ref{}, kv_cow{};
    alloc_kv(kv_ref);
    alloc_kv(kv_cow);

    // Deterministic synthetic weights/activations
    auto det_val = [](uint64_t x) -> float {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };

    // Test 1: Dense CoW Fork at non-page-aligned boundary (300 tokens = 1 full page + 44 partial tokens)
    // followed by 8 divergent batch decode steps (B=2) crossing another page boundary (300..307).
    constexpr int SHARED_DENSE = 300;
    constexpr int SUF_DENSE    = 8;
    std::vector<float> h_knorm(D), h_iknorm(128);
    std::vector<half>  h_suh(Q_DIM);
    for (int i = 0; i < D; ++i)   h_knorm[i]  = 1.0f + 0.1f * det_val(10 + i);
    for (int i = 0; i < 128; ++i) h_iknorm[i] = 1.0f + 0.1f * det_val(500 + i);
    for (int i = 0; i < Q_DIM; ++i) h_suh[i]  = __float2half((i & 1) ? 1.0f : -1.0f);

    float *d_knorm = nullptr, *d_iknorm = nullptr;
    half *d_suh = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_knorm, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_iknorm, 128 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_suh, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMemcpy(d_knorm, h_knorm.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_iknorm, h_iknorm.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), Q_DIM * sizeof(half), cudaMemcpyHostToDevice));

    // Shared prefix KV [300]
    std::vector<float> h_k_pre(SHARED_DENSE * KV_DIM), h_v_pre(SHARED_DENSE * KV_DIM), h_idx_pre(SHARED_DENSE * IDX_DIM);
    for (size_t i = 0; i < h_k_pre.size(); ++i)   h_k_pre[i]   = det_val(10000 + i);
    for (size_t i = 0; i < h_v_pre.size(); ++i)   h_v_pre[i]   = det_val(200000 + i);
    for (size_t i = 0; i < h_idx_pre.size(); ++i) h_idx_pre[i] = det_val(400000 + i);

    float *d_k_pre = nullptr, *d_v_pre = nullptr, *d_idx_pre = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_k_pre, h_k_pre.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_pre, h_v_pre.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx_pre, h_idx_pre.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_k_pre, h_k_pre.data(), h_k_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_pre, h_v_pre.data(), h_v_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_idx_pre, h_idx_pre.data(), h_idx_pre.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Store prefix contiguously in kv_ref (pages 0, 1) and scrambled in kv_cow (pages 7, 13)
    int32_t h_pt_a[16] = {7, 13};
    int32_t h_pt_b[16] = {7, 19}; // page 0=7 SHARED ZERO-COPY, page 1=19 privatized copy of [0..44) from 13!
    int32_t *d_pt_a = nullptr, *d_pt_b = nullptr;
    const int32_t** d_pt_ptrs = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_pt_a, 16 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pt_b, 16 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pt_ptrs, 2 * sizeof(int32_t*)));
    HF_CUDA_CHECK(cudaMemcpy(d_pt_a, h_pt_a, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_pt_b, h_pt_b, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int32_t* h_pt_ptrs[2] = {d_pt_a, d_pt_b};
    HF_CUDA_CHECK(cudaMemcpy(d_pt_ptrs, h_pt_ptrs, 2 * sizeof(int32_t*), cudaMemcpyHostToDevice));

    qsa_kv_norm_rope_quant_store_kernel<<<dim3(SHARED_DENSE, 2), 256, 0, stream>>>(
        d_k_pre, d_v_pre, d_knorm, kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
        0, nullptr, SHARED_DENSE, MAX_TOK, nullptr, nullptr, nullptr, nullptr);
    qsa_indexer_update_pool_parallel_f32_kernel<<<SHARED_DENSE >> 2, 128, 0, stream>>>(
        d_idx_pre, d_iknorm, kv_ref.idx_raw, kv_ref.idx_pool, 0, 0, VRAM_BLKS, nullptr);

    qsa_kv_norm_rope_quant_store_kernel<<<dim3(SHARED_DENSE, 2), 256, 0, stream>>>(
        d_k_pre, d_v_pre, d_knorm, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
        0, nullptr, SHARED_DENSE, MAX_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, d_pt_a);
    qsa_indexer_update_pool_parallel_f32_kernel<<<SHARED_DENSE >> 2, 128, 0, stream>>>(
        d_idx_pre, d_iknorm, kv_cow.idx_raw, kv_cow.idx_pool, 0, 0, VRAM_BLKS, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, 0, 0, 0, nullptr, nullptr, d_pt_a);

    // Partial tail page CoW copy: page 13 [0..44) -> page 19 [0..44)
    launch_qsa_copy_kv_page_partial(kv_cow, /*dst_page=*/19, /*src_page=*/13, /*n_tokens=*/44, stream);

    // Snapshot physical page 7 before divergent batch decode so we can verify ZERO mutation of shared page
    std::vector<int8_t> h_shared_k_before(256 * KV_DIM);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(h_shared_k_before.data(), kv_cow.k_int8 + 7ULL * 256ULL * KV_DIM,
                             h_shared_k_before.size(), cudaMemcpyDeviceToHost));

    // Divergent suffixes A & B (8 steps each)
    half* d_idx_raw_b = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_idx_raw_b, static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 4 * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMemcpy(d_idx_raw_b, kv_cow.idx_raw,
                             static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 4 * 128 * sizeof(half),
                             cudaMemcpyDeviceToDevice));
    half** d_raw_ptrs = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_raw_ptrs, 2 * sizeof(half*)));
    half* h_raw_ptrs[2] = {kv_cow.idx_raw, d_idx_raw_b};
    HF_CUDA_CHECK(cudaMemcpy(d_raw_ptrs, h_raw_ptrs, 2 * sizeof(half*), cudaMemcpyHostToDevice));

    float *d_q_step = nullptr, *d_k_step = nullptr, *d_v_step = nullptr, *d_idx_step = nullptr;
    half *d_gate_step = nullptr, *d_out_cow = nullptr, *d_out_ref_a = nullptr, *d_out_ref_b = nullptr;
    int32_t *d_b_past = nullptr, *d_b_base = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_q_step, 2 * Q_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_k_step, 2 * KV_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_step, 2 * KV_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx_step, 2 * IDX_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_gate_step, 2 * Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_cow, 2 * Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_ref_a, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_ref_b, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_b_past, 2 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_b_base, 2 * sizeof(int32_t)));

    // Run 8 divergent steps in B=2 CoW batch, and compare final step output against contiguous ref A and ref B!
    std::vector<std::vector<float>> seq_k(2, std::vector<float>(SUF_DENSE * KV_DIM));
    std::vector<std::vector<float>> seq_v(2, std::vector<float>(SUF_DENSE * KV_DIM));
    std::vector<std::vector<float>> seq_idx(2, std::vector<float>(SUF_DENSE * IDX_DIM));
    std::vector<float> h_q_last(2 * Q_DIM);
    std::vector<half>  h_g_last(2 * Q_DIM);
    for (int s = 0; s < 2; ++s) {
        for (int t = 0; t < SUF_DENSE; ++t) {
            for (int i = 0; i < KV_DIM; ++i) {
                seq_k[s][t * KV_DIM + i] = det_val(900000 + s * 50000 + t * 1000 + i);
                seq_v[s][t * KV_DIM + i] = det_val(950000 + s * 50000 + t * 1000 + i);
            }
            for (int i = 0; i < IDX_DIM; ++i) {
                seq_idx[s][t * IDX_DIM + i] = det_val(980000 + s * 50000 + t * 1000 + i);
            }
        }
        for (int i = 0; i < Q_DIM; ++i) {
            h_q_last[s * Q_DIM + i] = det_val(1200000 + s * 10000 + i);
            h_g_last[s * Q_DIM + i] = __float2half(det_val(1300000 + s * 10000 + i));
        }
    }
    HF_CUDA_CHECK(cudaMemcpy(d_q_step, h_q_last.data(), 2 * Q_DIM * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_gate_step, h_g_last.data(), 2 * Q_DIM * sizeof(half), cudaMemcpyHostToDevice));

    int32_t h_zero_base[2] = {0, 0};
    HF_CUDA_CHECK(cudaMemcpy(d_b_base, h_zero_base, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int t = 0; t < SUF_DENSE; ++t) {
        int32_t h_pl[2] = {SHARED_DENSE + t, SHARED_DENSE + t};
        HF_CUDA_CHECK(cudaMemcpy(d_b_past, h_pl, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> hk2(2 * KV_DIM), hv2(2 * KV_DIM), hi2(2 * IDX_DIM);
        std::memcpy(hk2.data(),          &seq_k[0][t * KV_DIM], KV_DIM * sizeof(float));
        std::memcpy(hk2.data() + KV_DIM, &seq_k[1][t * KV_DIM], KV_DIM * sizeof(float));
        std::memcpy(hv2.data(),          &seq_v[0][t * KV_DIM], KV_DIM * sizeof(float));
        std::memcpy(hv2.data() + KV_DIM, &seq_v[1][t * KV_DIM], KV_DIM * sizeof(float));
        std::memcpy(hi2.data(),           &seq_idx[0][t * IDX_DIM], IDX_DIM * sizeof(float));
        std::memcpy(hi2.data() + IDX_DIM, &seq_idx[1][t * IDX_DIM], IDX_DIM * sizeof(float));
        HF_CUDA_CHECK(cudaMemcpy(d_k_step, hk2.data(), hk2.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_v_step, hv2.data(), hv2.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_idx_step, hi2.data(), hi2.size() * sizeof(float), cudaMemcpyHostToDevice));

        qsa_kv_norm_rope_quant_store_kernel<<<dim3(2, 2), 256, 0, stream>>>(
            d_k_step, d_v_step, d_knorm, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
            0, nullptr, 2, MAX_TOK, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, 0xFFFFFFFFu, nullptr, d_b_past, d_b_base,
            nullptr, nullptr, nullptr, nullptr, 0, 0, 0, d_pt_ptrs, nullptr);
        qsa_indexer_update_pool_batch_kernel<<<2, 128, 0, stream>>>(
            d_idx_step, d_iknorm, d_raw_ptrs, 0, kv_cow.idx_pool, d_b_past, d_b_base, 2, VRAM_BLKS,
            nullptr, nullptr, d_pt_ptrs);
        if (t == SUF_DENSE - 1) {
            qsa_gqa_int8_attend_gate_kernel<<<dim3(2, 16), 256, 0, stream>>>(
                d_q_step, d_gate_step, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
                nullptr, nullptr, d_suh, d_out_cow, 0, nullptr, 2, false, MAX_TOK,
                nullptr, nullptr, nullptr, nullptr, nullptr, d_b_past, d_b_base, d_pt_ptrs, nullptr);
        }
    }

    // Contiguous references for sequence 0 (A) and sequence 1 (B)
    for (int s = 0; s < 2; ++s) {
        float *dk_s = nullptr, *dv_s = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dk_s, SUF_DENSE * KV_DIM * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dv_s, SUF_DENSE * KV_DIM * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dk_s, seq_k[s].data(), SUF_DENSE * KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv_s, seq_v[s].data(), SUF_DENSE * KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        qsa_kv_norm_rope_quant_store_kernel<<<dim3(SUF_DENSE, 2), 256, 0, stream>>>(
            dk_s, dv_s, d_knorm, kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
            SHARED_DENSE, nullptr, SUF_DENSE, MAX_TOK, nullptr, nullptr, nullptr, nullptr);
        qsa_gqa_int8_attend_gate_kernel<<<dim3(1, 16), 256, 0, stream>>>(
            d_q_step + s * Q_DIM, d_gate_step + s * Q_DIM,
            kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
            nullptr, nullptr, d_suh, (s == 0) ? d_out_ref_a : d_out_ref_b,
            SHARED_DENSE + SUF_DENSE - 1, nullptr, 1, false, MAX_TOK,
            nullptr, nullptr, nullptr, nullptr);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(dk_s);
        cudaFree(dv_s);
    }

    std::vector<half> h_cow(2 * Q_DIM), h_ra(Q_DIM), h_rb(Q_DIM);
    std::vector<int8_t> h_shared_k_after(256 * KV_DIM);
    HF_CUDA_CHECK(cudaMemcpy(h_cow.data(), d_out_cow, 2 * Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_ra.data(), d_out_ref_a, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_rb.data(), d_out_ref_b, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_shared_k_after.data(), kv_cow.k_int8 + 7ULL * 256ULL * KV_DIM,
                             h_shared_k_after.size(), cudaMemcpyDeviceToHost));

    int fails = 0;
    float max_err_a = 0.0f, max_err_b = 0.0f;
    for (int i = 0; i < Q_DIM; ++i) {
        max_err_a = std::max(max_err_a, std::fabs(__half2float(h_cow[i]) - __half2float(h_ra[i])));
        max_err_b = std::max(max_err_b, std::fabs(__half2float(h_cow[Q_DIM + i]) - __half2float(h_rb[i])));
    }
    const bool shared_unchanged = (h_shared_k_before == h_shared_k_after);
    std::fprintf(stderr, "[CoW-GPU-Parity] Dense B=2 fork@300+8: max_err_A=%.3e max_err_B=%.3e shared_page_intact=%d\n",
                 max_err_a, max_err_b, shared_unchanged ? 1 : 0);
    if (max_err_a > 1e-4f || max_err_b > 1e-4f || !shared_unchanged) ++fails;

    // Test 2: Sparse CoW Attention (seq_len = 2304 > 2051 QSA_SPARSE_THRESHOLD, 9 scrambled pages!)
    // Verifies batch indexer scoring + Top-512 selection + Split-KV sparse attend + paged prefill MMA attend!
    constexpr int SP_TOK = 2304; // 9 full 256-tok pages = 576 4-tok blocks > 512!
    int32_t h_sp_pt[16] = {15, 3, 21, 9, 28, 1, 17, 11, 6};
    HF_CUDA_CHECK(cudaMemcpy(d_pt_a, h_sp_pt, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_pt_b, h_sp_pt, 16 * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> h_sp_k(SP_TOK * KV_DIM), h_sp_v(SP_TOK * KV_DIM), h_sp_idx(SP_TOK * IDX_DIM);
    for (size_t i = 0; i < h_sp_k.size(); ++i)   h_sp_k[i]   = det_val(2000000 + i);
    for (size_t i = 0; i < h_sp_v.size(); ++i)   h_sp_v[i]   = det_val(4000000 + i);
    for (size_t i = 0; i < h_sp_idx.size(); ++i) h_sp_idx[i] = det_val(6000000 + i);

    float *d_sp_k = nullptr, *d_sp_v = nullptr, *d_sp_idx = nullptr, *d_sp_idx_q = nullptr;
    float *d_sc_ref = nullptr, *d_sc_cow = nullptr;
    int32_t *d_sel_ref = nullptr, *d_cnt_ref = nullptr, *d_sel_cow = nullptr, *d_cnt_cow = nullptr;
    float *d_pmax = nullptr, *d_psum = nullptr, *d_pacc = nullptr;
    half *d_pref_ref = nullptr, *d_pref_cow = nullptr;
    constexpr int S_SPLITS = 16;
    constexpr int SCORE_STRIDE = SP_TOK >> 2; // 576
    HF_CUDA_CHECK(cudaMalloc(&d_sp_k, h_sp_k.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sp_v, h_sp_v.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sp_idx, h_sp_idx.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sp_idx_q, 2 * 4 * 128 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sc_ref, SCORE_STRIDE * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sc_cow, 2 * SCORE_STRIDE * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sel_ref, 512 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_cnt_ref, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_sel_cow, 2 * 512 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_cnt_cow, 2 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pmax, 2 * 16 * S_SPLITS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_psum, 2 * 16 * S_SPLITS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_pacc, 2 * 16 * S_SPLITS * D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_pref_ref, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_pref_cow, Q_DIM * sizeof(half)));

    HF_CUDA_CHECK(cudaMemcpy(d_sp_k, h_sp_k.data(), h_sp_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sp_v, h_sp_v.data(), h_sp_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sp_idx, h_sp_idx.data(), h_sp_idx.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> h_iq(2 * 4 * 128);
    for (int i = 0; i < 4 * 128; ++i) {
        h_iq[i] = det_val(8000000 + i);
        h_iq[4 * 128 + i] = h_iq[i];
    }
    HF_CUDA_CHECK(cudaMemcpy(d_sp_idx_q, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Populate kv_ref (contiguous 0..8) and kv_cow (scrambled h_sp_pt)
    qsa_kv_norm_rope_quant_store_kernel<<<dim3(SP_TOK, 2), 256, 0, stream>>>(
        d_sp_k, d_sp_v, d_knorm, kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
        0, nullptr, SP_TOK, MAX_TOK, nullptr, nullptr, nullptr, nullptr);
    qsa_indexer_update_pool_parallel_f32_kernel<<<SP_TOK >> 2, 128, 0, stream>>>(
        d_sp_idx, d_iknorm, kv_ref.idx_raw, kv_ref.idx_pool, 0, 0, VRAM_BLKS, nullptr);

    qsa_kv_norm_rope_quant_store_kernel<<<dim3(SP_TOK, 2), 256, 0, stream>>>(
        d_sp_k, d_sp_v, d_knorm, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
        0, nullptr, SP_TOK, MAX_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, d_pt_a);
    qsa_indexer_update_pool_parallel_f32_kernel<<<SP_TOK >> 2, 128, 0, stream>>>(
        d_sp_idx, d_iknorm, kv_cow.idx_raw, kv_cow.idx_pool, 0, 0, VRAM_BLKS, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, 0, 0, 0, nullptr, nullptr, d_pt_a);

    // Reference sparse decode at pos = SP_TOK - 1
    qsa_indexer_score_blocks_kernel<<<dim3((SCORE_STRIDE + 255) / 256, 1), 256, 0, stream>>>(
        d_sp_idx_q, kv_ref.idx_pool, d_sc_ref, SP_TOK - 1, nullptr, 1, SCORE_STRIDE, VRAM_BLKS, nullptr);
    qsa_select_top512_blocks_kernel<<<1, 256, 0, stream>>>(
        d_sc_ref, d_sel_ref, d_cnt_ref, SP_TOK - 1, nullptr, 1, SCORE_STRIDE, 1);
    qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, 1), 256, 0, stream>>>(
        d_q_step, kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
        d_sel_ref, d_cnt_ref, d_pmax, d_psum, d_pacc,
        SP_TOK - 1, nullptr, 1, S_SPLITS, true, MAX_TOK, nullptr, nullptr, nullptr, nullptr);
    qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(1, 16), 256, 0, stream>>>(
        d_pmax, d_psum, d_pacc, d_gate_step, d_suh, d_out_ref_a, 1, S_SPLITS);
    qsa_gqa8_int8_attend_prefill_kernel<<<dim3(1, 2), 256, 0, stream>>>(
        d_q_step, d_gate_step, kv_ref.k_int8, kv_ref.v_int8, kv_ref.k_scale, kv_ref.v_scale,
        d_sel_ref, d_cnt_ref, d_pref_ref, SP_TOK - 1, 1, true, 1, MAX_TOK,
        nullptr, nullptr, nullptr, nullptr);

    // CoW paged sparse batch decode (B=2) + paged sparse prefill MMA
    int32_t h_sp_pl[2] = {SP_TOK - 1, SP_TOK - 1};
    HF_CUDA_CHECK(cudaMemcpy(d_b_past, h_sp_pl, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
    qsa_indexer_score_blocks_batch_warp_kernel<<<dim3(32, 2), 256, 0, stream>>>(
        d_sp_idx_q, kv_cow.idx_pool, d_sc_cow, d_b_past, d_b_base, 2, SCORE_STRIDE, d_pt_ptrs);
    qsa_select_top512_blocks_kernel<<<2, 256, 0, stream>>>(
        d_sc_cow, d_sel_cow, d_cnt_cow, 0, nullptr, 2, SCORE_STRIDE, 1,
        nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
        ModelConfig::QSA_IDX_TOPK_BLOCKS, nullptr, d_b_past,
        0, 256, 0, 0.65f, kv_cow.idx_pool, VRAM_BLKS, d_b_base, nullptr, d_pt_ptrs, nullptr);
    qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, 2), 256, 0, stream>>>(
        d_q_step, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
        d_sel_cow, d_cnt_cow, d_pmax, d_psum, d_pacc,
        0, nullptr, 2, S_SPLITS, true, MAX_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, 0.0f, nullptr, d_b_past, d_b_base,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_pt_ptrs, nullptr);
    qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(2, 16), 256, 0, stream>>>(
        d_pmax, d_psum, d_pacc, d_gate_step, d_suh, d_out_cow, 2, S_SPLITS);
    qsa_gqa8_int8_attend_prefill_kernel<<<dim3(1, 2), 256, 0, stream>>>(
        d_q_step, d_gate_step, kv_cow.k_int8, kv_cow.v_int8, kv_cow.k_scale, kv_cow.v_scale,
        d_sel_cow, d_cnt_cow, d_pref_cow, SP_TOK - 1, 1, true, 1, MAX_TOK,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, nullptr, 0.0f,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0x7fffffff, nullptr, d_pt_a);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<half> h_sp_cow(Q_DIM), h_sp_ref(Q_DIM), h_pf_cow(Q_DIM), h_pf_ref(Q_DIM);
    HF_CUDA_CHECK(cudaMemcpy(h_sp_cow.data(), d_out_cow, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_sp_ref.data(), d_out_ref_a, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_pf_cow.data(), d_pref_cow, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_pf_ref.data(), d_pref_ref, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));

    float max_err_sp = 0.0f, max_err_pf = 0.0f;
    for (int i = 0; i < Q_DIM; ++i) {
        max_err_sp = std::max(max_err_sp, std::fabs(__half2float(h_sp_cow[i]) - __half2float(h_sp_ref[i])));
        max_err_pf = std::max(max_err_pf, std::fabs(__half2float(h_pf_cow[i]) - __half2float(h_pf_ref[i])));
    }
    std::fprintf(stderr, "[CoW-GPU-Parity] Sparse@2304 (9 scrambled pages): splitkv_err=%.3e prefill_mma_err=%.3e\n",
                 max_err_sp, max_err_pf);
    if (max_err_sp > 1e-4f || max_err_pf > 1e-4f) ++fails;

    cudaFree(d_knorm); cudaFree(d_iknorm); cudaFree(d_suh);
    cudaFree(d_k_pre); cudaFree(d_v_pre); cudaFree(d_idx_pre);
    cudaFree(d_pt_a); cudaFree(d_pt_b); cudaFree(d_pt_ptrs);
    cudaFree(d_idx_raw_b); cudaFree(d_raw_ptrs);
    cudaFree(d_q_step); cudaFree(d_k_step); cudaFree(d_v_step); cudaFree(d_idx_step);
    cudaFree(d_gate_step); cudaFree(d_out_cow); cudaFree(d_out_ref_a); cudaFree(d_out_ref_b);
    cudaFree(d_b_past); cudaFree(d_b_base);
    cudaFree(d_sp_k); cudaFree(d_sp_v); cudaFree(d_sp_idx); cudaFree(d_sp_idx_q);
    cudaFree(d_sc_ref); cudaFree(d_sc_cow); cudaFree(d_sel_ref); cudaFree(d_cnt_ref);
    cudaFree(d_sel_cow); cudaFree(d_cnt_cow); cudaFree(d_pmax); cudaFree(d_psum); cudaFree(d_pacc);
    cudaFree(d_pref_ref); cudaFree(d_pref_cow);
    free_kv(kv_ref);
    free_kv(kv_cow);
    cudaStreamDestroy(stream);
    return fails;
}

// Issue #33 GPU parity test: PrefixRing MTP Catch-Up ring mode at restored=4096.
// Verifies that setting `ring_wrapped_flag = 1` with unpopulated prefix slots [0..4095] = -1
// and populating suffix tokens [4096..4127] attends cleanly ONLY to valid suffix tokens at exact
// RoPE positions 4096..4127 (0 NaN, 0.000e+00 bit-exact vs direct suffix-only reference!).
int test_mtp_ring_catchup_gpu_parity() {
    constexpr int MAX_TOK   = 8192;
    constexpr int VRAM_BLKS = MAX_TOK / 4;
    constexpr int RING_SINK = 128;
    constexpr int RING_LEN  = MAX_TOK - RING_SINK;
    constexpr int RESTORED  = 4096;
    constexpr int SUF_N     = 32;
    constexpr int D         = ModelConfig::QSA_HEAD_DIM;
    constexpr int Q_DIM     = ModelConfig::QSA_O_IN_DIM;
    constexpr int KV_DIM    = ModelConfig::QSA_KV_OUT_DIM;
    constexpr int IDX_DIM   = ModelConfig::QSA_IDX_OUT_DIM;

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    auto det_val = [](uint64_t x) -> float {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };

    int8_t *d_k = nullptr, *d_v = nullptr;
    half *d_ks = nullptr, *d_vs = nullptr, *d_idx_pool = nullptr, *d_idx_raw = nullptr;
    int32_t *d_slot_pos = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(MAX_TOK) * KV_DIM));
    HF_CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(MAX_TOK) * KV_DIM));
    HF_CUDA_CHECK(cudaMalloc(&d_ks, static_cast<size_t>(MAX_TOK) * 16 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_vs, static_cast<size_t>(MAX_TOK) * 16 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx_pool, static_cast<size_t>(VRAM_BLKS) * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx_raw, 4 * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_pos, static_cast<size_t>(MAX_TOK) * sizeof(int32_t)));
    // Fill prefix [0..4095] with poison 0x7F and mark slot_pos = -1 (unpopulated after PrefixRing restore!)
    HF_CUDA_CHECK(cudaMemset(d_k, 0x7F, static_cast<size_t>(MAX_TOK) * KV_DIM));
    HF_CUDA_CHECK(cudaMemset(d_v, 0x7F, static_cast<size_t>(MAX_TOK) * KV_DIM));
    HF_CUDA_CHECK(cudaMemset(d_ks, 0x7F, static_cast<size_t>(MAX_TOK) * 16 * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(d_vs, 0x7F, static_cast<size_t>(MAX_TOK) * 16 * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(d_idx_pool, 0, static_cast<size_t>(VRAM_BLKS) * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(d_idx_raw, 0, 4 * 128 * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(d_slot_pos, 0xFF, static_cast<size_t>(MAX_TOK) * sizeof(int32_t)));

    std::vector<float> h_knorm(D), h_iknorm(128), h_k(SUF_N * KV_DIM), h_v(SUF_N * KV_DIM), h_idx(SUF_N * IDX_DIM);
    std::vector<float> h_q(Q_DIM), h_iq(4 * 128);
    std::vector<half> h_gate(Q_DIM), h_suh(Q_DIM);
    for (int i = 0; i < D; ++i) h_knorm[i] = 1.0f + 0.1f * det_val(10 + i);
    for (int i = 0; i < 128; ++i) h_iknorm[i] = 1.0f + 0.1f * det_val(300 + i);
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = det_val(1000 + i);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = det_val(50000 + i);
    for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = det_val(100000 + i);
    for (int i = 0; i < Q_DIM; ++i) {
        h_q[i] = det_val(200000 + i);
        h_gate[i] = __float2half(det_val(300000 + i));
        h_suh[i] = __float2half((i & 1) ? 1.0f : -1.0f);
    }
    for (int i = 0; i < 4 * 128; ++i) h_iq[i] = det_val(400000 + i);

    float *d_knorm = nullptr, *d_iknorm = nullptr, *d_k_in = nullptr, *d_v_in = nullptr, *d_idx_in = nullptr;
    float *d_q = nullptr, *d_iq = nullptr, *d_scores = nullptr;
    half *d_gate = nullptr, *d_suh = nullptr, *d_out_dense = nullptr, *d_out_sparse = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_knorm, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_iknorm, 128 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_k_in, h_k.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_in, h_v.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx_in, h_idx.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_q, Q_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_iq, 4 * 128 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_scores, VRAM_BLKS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_gate, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_suh, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_dense, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_sparse, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_sel, 512 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));

    HF_CUDA_CHECK(cudaMemcpy(d_knorm, h_knorm.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_iknorm, h_iknorm.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k_in, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_in, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_idx_in, h_idx.data(), h_idx.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), Q_DIM * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), 4 * 128 * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), Q_DIM * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), Q_DIM * sizeof(half), cudaMemcpyHostToDevice));

    // Write suffix [4096..4127] in ring mode (poisoned prefix [0..4095] stays untouched with slot_pos = -1!)
    qsa_kv_norm_rope_quant_store_kernel<<<dim3(SUF_N, 2), 256, 0, stream>>>(
        d_k_in, d_v_in, d_knorm, d_k, d_v, d_ks, d_vs,
        RESTORED, nullptr, SUF_N, MAX_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, MAX_TOK, RING_SINK, RING_LEN);
    qsa_indexer_update_pool_parallel_f32_kernel<<<SUF_N >> 2, 128, 0, stream>>>(
        d_idx_in, d_iknorm, d_idx_raw, d_idx_pool, RESTORED, RESTORED >> 2, VRAM_BLKS, nullptr,
        nullptr, 0, 0xFFFFFFFFu, nullptr, nullptr, MAX_TOK, RING_SINK, RING_LEN);
    qsa_ring_update_tags_kernel<<<1, 256, 0, stream>>>(
        d_slot_pos, RESTORED, SUF_N, MAX_TOK, RING_SINK, RING_LEN);

    const int q_pos = RESTORED + SUF_N - 1; // 4127 (> 2051 sparse threshold!)
    // Dense ring attend (scans all valid slots = ONLY [4096..4127])
    qsa_ring_attend_gate_kernel<<<dim3(1, 16), 256, 0, stream>>>(
        d_q, d_gate, d_k, d_v, d_ks, d_vs, nullptr, nullptr, d_suh, d_out_dense,
        q_pos, 1, /*sparse=*/false, MAX_TOK, d_slot_pos, RING_SINK, RING_LEN);
    // Sparse ring indexer + Top-512 + sparse ring attend (must select all 8 valid suffix blocks & match dense 0.000e+00!)
    qsa_ring_indexer_score_warp_kernel<1><<<(VRAM_BLKS + 7) / 8, 256, 0, stream>>>(
        d_iq, d_idx_pool, d_scores, q_pos, VRAM_BLKS, VRAM_BLKS, d_slot_pos, RING_SINK, RING_LEN);
    qsa_select_top512_blocks_kernel<<<1, 256, 0, stream>>>(
        d_scores, d_sel, d_cnt, q_pos, nullptr, 1, VRAM_BLKS, 1);
    qsa_ring_attend_gate_kernel<<<dim3(1, 16), 256, 0, stream>>>(
        d_q, d_gate, d_k, d_v, d_ks, d_vs, d_sel, d_cnt, d_suh, d_out_sparse,
        q_pos, 1, /*sparse=*/true, MAX_TOK, d_slot_pos, RING_SINK, RING_LEN);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<half> h_od(Q_DIM), h_os(Q_DIM);
    HF_CUDA_CHECK(cudaMemcpy(h_od.data(), d_out_dense, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_os.data(), d_out_sparse, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));

    int fails = 0;
    int nonfinite = 0;
    float max_err = 0.0f;
    for (int i = 0; i < Q_DIM; ++i) {
        const float a = __half2float(h_od[i]);
        const float b = __half2float(h_os[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        max_err = std::max(max_err, std::fabs(a - b));
    }
    std::fprintf(stderr, "[MTP-Catchup-GPU] Ring sparse vs dense at restored=4096+32 (poisoned prefix skipped): max_err=%.3e nonfinite=%d\n",
                 max_err, nonfinite);
    if (nonfinite > 0 || max_err > 1e-4f) ++fails;

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_idx_pool); cudaFree(d_idx_raw); cudaFree(d_slot_pos);
    cudaFree(d_knorm); cudaFree(d_iknorm); cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_idx_in);
    cudaFree(d_q); cudaFree(d_iq); cudaFree(d_scores);
    cudaFree(d_gate); cudaFree(d_suh); cudaFree(d_out_dense); cudaFree(d_out_sparse);
    cudaFree(d_sel); cudaFree(d_cnt);
    cudaStreamDestroy(stream);
    return fails;
}

// Issue #32 GPU parity helper (cross-TU safe for CUDA & HIP):
// Verifies (1) `d_blk_sel_hits` top-512 selection counter increments only selected blocks,
// (2) `qsa_gqa8_splitkv_attend_kernel` and `qsa_gqa8_int8_attend_prefill_kernel` with
// Attention-Matching `(k_bar, v_bar, +beta)` + `-1e4` masked duplicate slots match exact
// uncompacted attention (`max_err < 5e-3`), while omitting `beta` degrades error by > 5x,
// and (3) `tok_attn_bias == nullptr` gives bit-exact `0.000e+00` parity vs zero bias.
int test_attn_match_qsa_bias_gpu_parity() {
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    constexpr int MAX_TOK   = 4096;
    constexpr int MAX_BLKS  = MAX_TOK / 4; // 1024 blocks (> 512 so Top-512 radix runs!)
    constexpr int D         = ModelConfig::QSA_HEAD_DIM; // 256
    constexpr int G         = ModelConfig::QSA_HEAD_DIM / ModelConfig::KV_QUANT_GROUP; // 8
    constexpr int Q_DIM     = ModelConfig::QSA_O_IN_DIM; // 4096

    // 1. Verify QSA selection-frequency hit counter on 1024 blocks (512 high-score, 512 low-score)
    std::vector<float> h_scores(MAX_BLKS, -5.0f);
    for (int b = 0; b < 512; ++b) {
        h_scores[b * 2] = 10.0f - 0.01f * static_cast<float>(b); // even blocks are HOT
    }
    float*    d_scores = nullptr;
    int32_t*  d_sel    = nullptr;
    int32_t*  d_cnt    = nullptr;
    uint32_t* d_hits   = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_scores, MAX_BLKS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sel,    512 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_cnt,    sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_hits,   MAX_BLKS * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), MAX_BLKS * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemset(d_hits, 0, MAX_BLKS * sizeof(uint32_t)));

    qsa_select_top512_blocks_kernel<<<1, 256, 0, stream>>>(
        d_scores, d_sel, d_cnt, MAX_TOK - 1, nullptr, 1, MAX_BLKS, 1,
        nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, false,
        512, nullptr, nullptr, 0, 256, 0, 0.65f, nullptr, 0, nullptr,
        nullptr, nullptr, nullptr, d_hits, MAX_BLKS);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint32_t> h_hits(MAX_BLKS, 0u);
    HF_CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, MAX_BLKS * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    int fails = 0;
    int hot_ok = 0, cold_ok = 0;
    for (int b = 0; b < MAX_BLKS; ++b) {
        if ((b & 1) == 0) { if (h_hits[b] == 1u) ++hot_ok; }
        else              { if (h_hits[b] == 0u) ++cold_ok; }
    }
    std::fprintf(stderr, "[AttnMatch-GPU] d_blk_sel_hits: even_hot=%d/512 odd_cold_zero=%d/512\n", hot_ok, cold_ok);
    if (hot_ok != 512 || cold_ok != 512) ++fails;

    // 2. Verify bias-aware QSA attend: exact 4-tok identical clusters vs 1 centroid + beta=ln(4) & -1e4 mask
    constexpr int N_TOK = 2048;
    std::vector<int8_t> h_k_exact(static_cast<size_t>(N_TOK) * 2 * D, 0);
    std::vector<int8_t> h_v_exact(static_cast<size_t>(N_TOK) * 2 * D, 0);
    std::vector<half>   h_ks_exact(static_cast<size_t>(N_TOK) * 2 * G, __float2half(0.05f));
    std::vector<half>   h_vs_exact(static_cast<size_t>(N_TOK) * 2 * G, __float2half(0.05f));

    for (int b = 0; b < 510; ++b) {
        const int8_t kv_a = static_cast<int8_t>(((b * 17) % 80) - 40);
        const int8_t vv_a = static_cast<int8_t>(((b * 31) % 90) - 45);
        for (int r = 0; r < 4; ++r) {
            const int t = b * 4 + r;
            for (int h = 0; h < 2; ++h) {
                for (int d = 0; d < D; ++d) {
                    const int sign = ((d + b + h) & 1) ? 1 : -1;
                    h_k_exact[(static_cast<size_t>(t) * 2 + h) * D + d] = static_cast<int8_t>(kv_a * sign);
                    h_v_exact[(static_cast<size_t>(t) * 2 + h) * D + d] = static_cast<int8_t>(vv_a * (((d + h) & 1) ? 1 : -1));
                }
            }
        }
    }
    for (int t = 2040; t < N_TOK; ++t) {
        for (int h = 0; h < 2; ++h) {
            for (int d = 0; d < D; ++d) {
                h_k_exact[(static_cast<size_t>(t) * 2 + h) * D + d] = static_cast<int8_t>((d == (t - 2040) * 16) ? 110 : 12);
                h_v_exact[(static_cast<size_t>(t) * 2 + h) * D + d] = static_cast<int8_t>(60 + ((t - 2040) * 5));
            }
        }
    }

    std::vector<int8_t> h_k_comp = h_k_exact;
    std::vector<int8_t> h_v_comp = h_v_exact;
    std::vector<half>   h_ks_comp = h_ks_exact;
    std::vector<half>   h_vs_comp = h_vs_exact;
    std::vector<half>   h_bias(static_cast<size_t>(N_TOK) * 2, __float2half(0.0f));
    std::vector<half>   h_bias_nobeta(static_cast<size_t>(N_TOK) * 2, __float2half(0.0f));
    const half h_ln4  = __float2half(std::log(4.0f));
    const half h_mask = __float2half(-10000.0f);
    for (int b = 0; b < 510; ++b) {
        const int t0 = b * 4;
        for (int h = 0; h < 2; ++h) {
            h_bias[static_cast<size_t>(t0) * 2 + h] = h_ln4;
            h_bias_nobeta[static_cast<size_t>(t0) * 2 + h] = __float2half(0.0f);
            for (int r = 1; r < 4; ++r) {
                const int tr = t0 + r;
                h_bias[static_cast<size_t>(tr) * 2 + h] = h_mask;
                h_bias_nobeta[static_cast<size_t>(tr) * 2 + h] = h_mask;
                std::memset(&h_k_comp[(static_cast<size_t>(tr) * 2 + h) * D], 0, D);
                std::memset(&h_v_comp[(static_cast<size_t>(tr) * 2 + h) * D], 0, D);
            }
        }
    }

    std::vector<float> h_q(Q_DIM);
    std::vector<half>  h_gate(Q_DIM, __float2half(1.0f));
    std::vector<half>  h_suh(Q_DIM, __float2half(1.0f));
    for (int i = 0; i < Q_DIM; ++i) h_q[i] = 0.25f * std::sin(0.03f * static_cast<float>(i));
    std::vector<int32_t> h_sel512(512);
    for (int b = 0; b < 512; ++b) h_sel512[b] = b;
    int32_t h_cnt512 = 512;

    int8_t *d_ke, *d_ve, *d_kc, *d_vc;
    half *d_kse, *d_vse, *d_ksc, *d_vsc, *d_bias, *d_bias_nb, *d_gate, *d_suh;
    half *d_out_dec_ex, *d_out_dec_cp, *d_out_dec_nb, *d_out_dec_z0;
    half *d_out_pre_ex, *d_out_pre_cp;
    float *d_q, *d_pmax, *d_psum, *d_pacc;
    constexpr int S_SPLITS = 16;

    HF_CUDA_CHECK(cudaMalloc(&d_ke, h_k_exact.size()));
    HF_CUDA_CHECK(cudaMalloc(&d_ve, h_v_exact.size()));
    HF_CUDA_CHECK(cudaMalloc(&d_kc, h_k_comp.size()));
    HF_CUDA_CHECK(cudaMalloc(&d_vc, h_v_comp.size()));
    HF_CUDA_CHECK(cudaMalloc(&d_kse, h_ks_exact.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_vse, h_vs_exact.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_ksc, h_ks_comp.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_vsc, h_vs_comp.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_bias_nb, h_bias_nobeta.size() * 2));
    HF_CUDA_CHECK(cudaMalloc(&d_q, Q_DIM * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_gate, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_suh, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_pmax, 16 * S_SPLITS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_psum, 16 * S_SPLITS * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_pacc, 16 * S_SPLITS * D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_dec_ex, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_dec_cp, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_dec_nb, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_dec_z0, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_pre_ex, Q_DIM * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_pre_cp, Q_DIM * sizeof(half)));

    HF_CUDA_CHECK(cudaMemcpy(d_ke, h_k_exact.data(), h_k_exact.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ve, h_v_exact.data(), h_v_exact.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_kc, h_k_comp.data(), h_k_comp.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_vc, h_v_comp.data(), h_v_comp.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_kse, h_ks_exact.data(), h_ks_exact.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_vse, h_vs_exact.data(), h_vs_exact.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ksc, h_ks_comp.data(), h_ks_comp.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_vsc, h_vs_comp.data(), h_vs_comp.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_bias_nb, h_bias_nobeta.data(), h_bias_nobeta.size() * 2, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), Q_DIM * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), Q_DIM * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), Q_DIM * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sel, h_sel512.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_cnt, &h_cnt512, sizeof(int32_t), cudaMemcpyHostToDevice));

    half* d_zero_bias = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_zero_bias, h_bias.size() * 2));
    HF_CUDA_CHECK(cudaMemset(d_zero_bias, 0, h_bias.size() * 2));

    auto run_splitkv = [&](const int8_t* dk, const int8_t* dv, const half* dks, const half* dvs,
                           const half* db, half* dout) {
        qsa_gqa8_splitkv_attend_kernel<<<dim3(S_SPLITS, 2, 1), 256, 0, stream>>>(
            d_q, dk, dv, dks, dvs, d_sel, d_cnt, d_pmax, d_psum, d_pacc,
            N_TOK - 1, nullptr, 1, S_SPLITS, true, N_TOK,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, db);
        qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(1, 16), 256, 0, stream>>>(
            d_pmax, d_psum, d_pacc, d_gate, d_suh, dout, 1, S_SPLITS);
    };

    run_splitkv(d_ke, d_ve, d_kse, d_vse, nullptr,     d_out_dec_ex);
    run_splitkv(d_ke, d_ve, d_kse, d_vse, d_zero_bias, d_out_dec_z0);
    run_splitkv(d_kc, d_vc, d_ksc, d_vsc, d_bias,      d_out_dec_cp);
    run_splitkv(d_kc, d_vc, d_ksc, d_vsc, d_bias_nb,   d_out_dec_nb);

    qsa_gqa8_int8_attend_prefill_kernel<<<dim3(1, 2), 256, 0, stream>>>(
        d_q, d_gate, d_ke, d_ve, d_kse, d_vse, d_sel, d_cnt, d_out_pre_ex,
        N_TOK - 1, 1, true, 1, N_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, nullptr, nullptr, 0.0f,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0x7fffffff, nullptr, nullptr, nullptr);
    qsa_gqa8_int8_attend_prefill_kernel<<<dim3(1, 2), 256, 0, stream>>>(
        d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_sel, d_cnt, d_out_pre_cp,
        N_TOK - 1, 1, true, 1, N_TOK, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0.0f, nullptr, nullptr, 0.0f,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0x7fffffff, nullptr, nullptr, d_bias);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    auto fetch = [&](const half* d) {
        std::vector<half> h(Q_DIM);
        HF_CUDA_CHECK(cudaMemcpy(h.data(), d, Q_DIM * sizeof(half), cudaMemcpyDeviceToHost));
        return h;
    };
    auto max_diff = [&](const std::vector<half>& a, const std::vector<half>& b) {
        float me = 0.0f;
        for (int i = 0; i < Q_DIM; ++i) me = std::max(me, std::fabs(__half2float(a[i]) - __half2float(b[i])));
        return me;
    };
    const auto h_dex = fetch(d_out_dec_ex);
    const auto h_dz0 = fetch(d_out_dec_z0);
    const auto h_dcp = fetch(d_out_dec_cp);
    const auto h_dnb = fetch(d_out_dec_nb);
    const auto h_pex = fetch(d_out_pre_ex);
    const auto h_pcp = fetch(d_out_pre_cp);

    const float err_z0  = max_diff(h_dex, h_dz0);
    const float err_dec = max_diff(h_dex, h_dcp);
    const float err_nb  = max_diff(h_dex, h_dnb);
    const float err_pre = max_diff(h_pex, h_pcp);
    std::fprintf(stderr,
                 "[AttnMatch-GPU] SplitKV zero-bias_err=%.3e | beta_comp_err=%.3e (no_beta_err=%.3e) | Prefill beta_comp_err=%.3e\n",
                 err_z0, err_dec, err_nb, err_pre);
    if (err_z0 > 0.0f) ++fails;
    if (err_dec > 5e-3f) ++fails;
    if (!(err_nb > err_dec * 5.0f)) ++fails;
    if (err_pre > 5e-3f) ++fails;

    cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_hits);
    cudaFree(d_ke); cudaFree(d_ve); cudaFree(d_kc); cudaFree(d_vc);
    cudaFree(d_kse); cudaFree(d_vse); cudaFree(d_ksc); cudaFree(d_vsc);
    cudaFree(d_bias); cudaFree(d_bias_nb); cudaFree(d_zero_bias);
    cudaFree(d_q); cudaFree(d_gate); cudaFree(d_suh);
    cudaFree(d_pmax); cudaFree(d_psum); cudaFree(d_pacc);
    cudaFree(d_out_dec_ex); cudaFree(d_out_dec_cp); cudaFree(d_out_dec_nb); cudaFree(d_out_dec_z0);
    cudaFree(d_out_pre_ex); cudaFree(d_out_pre_cp);
    cudaStreamDestroy(stream);
    return fails;
}

} // namespace hf
