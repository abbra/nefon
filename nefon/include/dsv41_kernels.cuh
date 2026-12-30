#pragma once
#include "kernel_contract.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_weights.cuh"

namespace hf {
namespace dsv41 {

enum class Dsv41QuantMode : int {
    NONE     = 0,
    FP8_E4M3 = 1, // block=32, E8M0 power-of-2 scale
    FP4_E4M3 = 2, // block=16, E4M3 scale (compressed KV)
    FP4_E8M0 = 3, // block=32, E8M0 scale (indexer Q/K)
};

// Bit-exact packed FP4 storage strides (7.1-7.5x smaller than FP32, zero rounding loss):
//   ckv (D=512, FP4_E4M3, block=16): 256 B nibbles + 32 B FP8_E4M3 scales = 288 B/slot
//   ik  (D=128, FP4_E8M0, block=32):  64 B nibbles +  4 B E8M0 scales     =  68 B/slot
static constexpr int kDsv41CkvCodeBytes  = 256;
static constexpr int kDsv41CkvScaleBytes = 32;
static constexpr int kDsv41IkCodeBytes   = 64;
static constexpr int kDsv41IkScaleBytes  = 4;

// Fixed-capacity zero-heap GPU LRU cache for cold experts streamed over PCIe DMA.
struct Dsv41GpuExpertLru {
    static constexpr int kMaxLayers = 48;
    static constexpr int kMaxExperts = 384;

    uint8_t* pool = nullptr;
    size_t slot_bytes = 0;
    int capacity = 0;
    int base_capacity = 0;
    int total_capacity = 0;
    bool ephemeral_enabled = false;
    std::vector<uint8_t*> slot_ptrs; // [total_capacity]: [0..base) in pool, [base..total) aliased decode-only scratch
    int count = 0;
    int head = -1; // MRU
    int tail = -1; // LRU

    std::vector<int> prev;
    std::vector<int> next;
    std::vector<uint32_t> slot_key; // (layer << 16) | exp, or 0xFFFFFFFFu if empty
    std::vector<cudaEvent_t> ready_events;
    std::vector<cudaEvent_t> done_events;
    std::vector<int16_t> key_to_slot; // [kMaxLayers * kMaxExperts], -1 = miss

    // S3-FIFO + exact 16-bit aging TinyLFU admission (opt-out NEFON_DSV41_S3FIFO=0).
    // Stops speculative one-hit-wonder draft misses from flushing the dynamic VRAM cache.
    static constexpr int kGhostCap = 512;
    static constexpr uint32_t kAgePeriod = 16384u;
    bool use_s3fifo = true;
    int s_cap = 0, m_cap = 0;
    int s_head = 0, s_tail = 0, s_cnt = 0;
    int m_head = 0, m_tail = 0, m_cnt = 0;
    int ghost_head = 0, ghost_cnt = 0;
    uint32_t freq_bumps = 0;
    std::vector<int> q_s;
    std::vector<int> q_m;
    std::vector<uint8_t> slot_freq;   // 2-bit saturating [0..3]
    std::vector<int32_t> ghost_ring;  // circular ring of evicted flat indices
    std::vector<uint8_t> ghost_set;   // [kMaxLayers * kMaxExperts] O(1) ghost membership
    std::vector<uint16_t> freq_table; // [kMaxLayers * kMaxExperts] exact aging TinyLFU counters

    void init(int dev, size_t total_bytes, size_t per_slot_bytes);
    void init_meta_only(int cap, bool enable_s3fifo);
    // Append aliased decode-only VRAM region (caller retains ownership; must disable before prefill T > 8).
    int add_ephemeral_region(int dev, void* ptr, size_t bytes);
    // Toggle ephemeral slots; returns true if capacity changed and resident pointers were cleared (keeps freq_table/ghost).
    bool set_ephemeral_enabled(bool enable);
    void release(int dev);
    void clear();

    inline uint8_t* slot_ptr(int s) const {
        return slot_ptrs.empty() ? (pool + static_cast<size_t>(s) * slot_bytes) : slot_ptrs[s];
    }

    inline void bump_freq(int layer_id, int expert_id) {
        if (freq_table.empty() || layer_id < 0 || layer_id >= kMaxLayers || expert_id < 0 || expert_id >= kMaxExperts) return;
        const int idx = layer_id * kMaxExperts + expert_id;
        if (freq_table[idx] < 65535u) ++freq_table[idx];
        if (++freq_bumps >= kAgePeriod) {
            freq_bumps = 0;
            for (uint16_t& f : freq_table) f >>= 1;
        }
    }

    // Returns resident GPU slot index and records hit, or -1 on miss.
    inline int touch_slot(int layer_id, int expert_id) {
        if (capacity <= 0 || layer_id < 0 || layer_id >= kMaxLayers || expert_id < 0 || expert_id >= kMaxExperts) {
            return -1;
        }
        const int idx = layer_id * kMaxExperts + expert_id;
        const int s = key_to_slot[idx];
        if (s < 0) return -1;
        if (use_s3fifo) {
            if (slot_freq[s] < 3u) ++slot_freq[s];
            bump_freq(layer_id, expert_id);
        } else {
            move_to_front(s);
        }
        return s;
    }

    inline const uint8_t* touch(int layer_id, int expert_id) {
        const int s = touch_slot(layer_id, expert_id);
        return (s >= 0) ? slot_ptr(s) : nullptr;
    }

    inline void age_freqs() {
        for (uint16_t& f : freq_table) f >>= 1;
        freq_bumps = 0;
    }

    inline void boost_freq(int layer_id, int expert_id, uint16_t delta) {
        if (freq_table.empty() || layer_id < 0 || layer_id >= kMaxLayers || expert_id < 0 || expert_id >= kMaxExperts) return;
        const int idx = layer_id * kMaxExperts + expert_id;
        const uint32_t nv = static_cast<uint32_t>(freq_table[idx]) + delta;
        freq_table[idx] = static_cast<uint16_t>(nv > 65535u ? 65535u : nv);
    }

    // Allocates an unused or LRU-evicted slot for (layer_id, expert_id) and marks it MRU.
    int acquire_slot(int layer_id, int expert_id);
    // Same as acquire_slot, preferring to avoid evicting slots owned by skip_layer, and reporting evicted (layer, exp).
    int acquire_slot_evict_skip(int layer_id, int expert_id, int skip_layer, int* out_ev_layer, int* out_ev_exp);
    inline int peek_slot(int layer_id, int expert_id) const {
        if (capacity <= 0 || layer_id < 0 || layer_id >= kMaxLayers || expert_id < 0 || expert_id >= kMaxExperts) return -1;
        return key_to_slot[layer_id * kMaxExperts + expert_id];
    }

    // Invalidates a cached entry cleanly and demotes its slot to LRU tail.
    inline void invalidate(int layer_id, int expert_id) {
        if (capacity <= 0 || layer_id < 0 || layer_id >= kMaxLayers || expert_id < 0 || expert_id >= kMaxExperts) return;
        const int idx = layer_id * kMaxExperts + expert_id;
        const int s = key_to_slot[idx];
        if (s < 0) return;
        key_to_slot[idx] = -1;
        slot_key[s] = 0xFFFFFFFFu;
        if (use_s3fifo) {
            slot_freq[s] = 0;
            return; // lazy tombstone reclaimed in O(1) on next queue pop
        }
        if (s != tail) {
            int p = prev[s], n = next[s];
            if (p >= 0) next[p] = n;
            if (n >= 0) prev[n] = p;
            if (s == head) head = n;
            prev[s] = tail;
            next[s] = -1;
            if (tail >= 0) next[tail] = s;
            tail = s;
            if (head < 0) head = s;
        }
    }

private:
    void move_to_front(int s);
    int acquire_s3fifo_skip(int layer_id, int expert_id, int skip_layer, int* out_ev_layer, int* out_ev_exp);
};

// Persistent per-device scratch & cuBLAS handles (zero runtime allocation inside layer loop).

// Zero-sync GPU-resident MoE routing plan & miss packet (for T <= 32 ragged decode/verify).
struct Dsv41DevMoePlan {
    static constexpr int kMaxRoutes = 192;      // T <= 32, top_k <= 6
    static constexpr int kLegacyRoutes = 48;    // legacy bucket path (T <= 8 only)
    static constexpr int kNumBuckets = 4;       // M = 1, 2, 4, 8
    Exl3FlatMoeOp  flat_op;                     // flat-CSR variable-M fused descriptor (0 dummy padding)
    Exl3DevGroupOp op_13[kNumBuckets];
    Exl3DevGroupOp op_2[kNumBuckets];
    int32_t n_exp[kNumBuckets];
    int32_t m1_row[kLegacyRoutes];
    float   m1_wt[kLegacyRoutes];
    int32_t mk_rows[3][kLegacyRoutes * 8];
    float   mk_wts[3][kLegacyRoutes * 8];
};

struct Dsv41DevMoeMiss {
    static constexpr int kMaxRoutes = 192;
    int32_t  miss_cnt;
    uint32_t n_vram_hit;
    uint32_t n_lru_hit;
    uint32_t dirty_mask;      // bit t set if cold expert unique to t >= exact_prefix was ghost-skipped
    uint32_t ghost_skipped;   // count of unique cold experts ghost-skipped this layer
    int32_t  pad;
    int32_t  miss_exp[kMaxRoutes];
    int32_t  miss_off[kMaxRoutes + 1];
    int32_t  miss_rows[kMaxRoutes];
    float    miss_wts[kMaxRoutes];
    int32_t  lru_hit_exp[kMaxRoutes]; // GPU dynamic-cache hit IDs for host touch & GoodPred telemetry
};

struct Dsv41PtrPatch {
    int32_t idx;
    const uint8_t* ptr;
};

struct Dsv41PtrPatchBatch {
    static constexpr int kMax = 128;
    int32_t count;
    int32_t pad;
    Dsv41PtrPatch items[kMax];
};

struct Dsv41DeviceWorkspace {
    int device_id = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;     // high-priority demand cold-miss DMA stream
    cudaStream_t prefetch_stream = nullptr; // low-priority speculative prefetch DMA stream

    void* exl3_scratch = nullptr;     // 128 MiB for launch_exl3_linear
    size_t exl3_scratch_bytes = 128ULL << 20;

    // Cold-expert staging ring (used when LRU pool is not initialized)
    static constexpr int kMaxStageSlots = 16;
    uint8_t* cold_stage_slots[kMaxStageSlots] = {};
    cudaEvent_t cold_stage_events[kMaxStageSlots] = {};
    cudaEvent_t cold_done_events[kMaxStageSlots] = {};
    size_t cold_stage_slot_bytes = 0;

    Dsv41GpuExpertLru lru;

    // Pre-allocated MoE workspace (zero runtime cudaMalloc)
    int moe_cap_t = 0;
    int moe_slice_t = 0;
    float* moe_gate = nullptr;
    float* moe_up = nullptr;
    half*  moe_inter_h = nullptr;
    half*  moe_x_exp = nullptr;
    float* moe_y_exp = nullptr;
    int32_t* d_moe_rows = nullptr;
    float*   d_moe_wts = nullptr;
    int32_t* h_moe_idx = nullptr;
    float*   h_moe_wts = nullptr;
    int32_t* h_moe_rows_flat = nullptr;
    float*   h_moe_wts_flat = nullptr;

    // Pre-allocated CPU scratch for bucket sorting (zero heap churn)
    int cpu_counts[Dsv41GpuExpertLru::kMaxExperts] = {};
    int cpu_offs[Dsv41GpuExpertLru::kMaxExperts + 1] = {};
    int cpu_cur[Dsv41GpuExpertLru::kMaxExperts] = {};
    int cpu_vram_list[Dsv41GpuExpertLru::kMaxExperts] = {};
    int cpu_lru_hit_list[Dsv41GpuExpertLru::kMaxExperts] = {};
    const uint8_t* cpu_lru_hit_ptrs[Dsv41GpuExpertLru::kMaxExperts] = {};
    int cpu_cold_list[Dsv41GpuExpertLru::kMaxExperts] = {};
    int cpu_cold_slots[Dsv41GpuExpertLru::kMaxExperts] = {};
    uint64_t stat_vram_hits = 0;
    uint64_t stat_lru_hits = 0;
    uint64_t stat_cold_misses = 0;
    uint64_t stat_pg_issued = 0;
    uint64_t stat_pg_hits = 0;
    int      pg_issued_layer = -1;
    int      pg_issued_cnt = 0;
    int      pg_issued_exp[16] = {};
    uint64_t stat_ghost_skipped = 0;
    uint32_t step_dirty_mask = 0;
    int32_t  last_exact_prefix = 999;

    // GPU-resident expert pointer table & async pre-gate prefetch state (zero runtime cudaMalloc)
    const uint8_t**  d_expert_ptrs = nullptr;     // [kMaxLayers * kMaxExperts] (static VRAM or LRU slot, else null)
    uint8_t*         d_expert_is_static = nullptr;// [kMaxLayers * kMaxExperts] (1 = static, 0 = lru/cold)
    uint32_t*        d_expert_hits = nullptr;     // [kMaxLayers * kMaxExperts]
    const uint8_t**  d_mtp_expert_ptrs = nullptr; // [4 * kMaxExperts]
    Dsv41DevMoePlan* d_moe_plan = nullptr;
    Dsv41DevMoeMiss* d_moe_miss = nullptr;
    Dsv41DevMoeMiss* h_moe_miss = nullptr;        // pinned
    int32_t*         d_pg_idx = nullptr;          // [64]
    float*           d_pg_w = nullptr;            // [64]
    int32_t*         h_pg_idx = nullptr;          // pinned [64]
    float*           h_pg_w = nullptr;            // pinned [64]
    int32_t*         d_exact_prefix = nullptr;    // [1] constant addr for CUDA-Graph-safe ghost-cold gating
    int32_t*         h_exact_prefix = nullptr;    // pinned [1]
    struct TailSkipCfg {
        float   frac = 0.0f;      // 0 = disabled (exact); >0 skips cold-only tail experts w < frac*sum_w
        int32_t min_keep = 4;     // always keep at least top-min_keep experts per token
    };
    TailSkipCfg*     d_tail_skip = nullptr;       // [1] constant addr for CUDA-Graph-safe cold-tail skip
    TailSkipCfg*     h_tail_skip = nullptr;       // pinned [1]
    uint32_t*        d_pf_hist = nullptr;         // [kMaxLayers * kMaxExperts] recency-weighted prefill oracle (rank 0)
    uint32_t*        h_pf_hist = nullptr;         // pinned [kMaxLayers * kMaxExperts]
    cudaEvent_t      ev_resolve = nullptr;
    cudaEvent_t      ev_moe_done = nullptr;
    cudaEvent_t      ev_pf_ready = nullptr;
    cudaEvent_t      ev_pg_ready = nullptr;
    bool             pf_pending = false;
    bool             moe_done_recorded = false;
    bool             dev_moe_ready = false;
    Dsv41PtrPatchBatch ptr_patches{};

    void init_dev_moe();
    void queue_ptr_patch(int layer_id, int expert_id, const uint8_t* ptr, cudaStream_t stream);
    void flush_ptr_patches(cudaStream_t stream);

    void init(int dev, size_t expert_slot_bytes = 18ULL << 20, int max_moe_tokens = 4096);
    void init_engine(int dev, int max_moe_tokens, int slice_moe_tokens);
    void init_lru(size_t lru_bytes, size_t per_slot_bytes);
    void release();
};

// 1. Token embedding lookup -> h[T, hc=4, H] F32 + pre_init[T, 4] = {1,0,0,0}
void launch_dsv41_embed_expand(
    const __nv_bfloat16* d_embed_table, // [vocab, H]
    const int32_t* d_tokens,            // [T]
    float* d_h_f32,                     // [T, hc, H]
    float* d_pre_f32,                   // [T, hc]
    int T, int H, int hc,
    cudaStream_t stream
);

// 2. Hyper-Connections: mixes + Sinkhorn-Knopp -> pre[T, hc], post[T, hc], comb[T, hc*hc]
void launch_dsv41_hc_mix_split(
    const float* d_h_f32,   // [T, hc, H]
    const float* d_fn_f32,  // [(2+hc)*hc, hc*H] = [24, 20480]
    const float* d_scale,   // [3]
    const float* d_base,    // [(2+hc)*hc] = [24]
    float rms_eps, float hc_eps, int sinkhorn_iters,
    int T, int H, int hc,
    float* d_pre, float* d_post, float* d_comb,
    cudaStream_t stream,
    float* d_mix_scratch = nullptr
);

// Reduce h[T, hc, H] with pre[T, hc] + RMSNorm -> x_f32 [T, H] and/or x_f16 [T, H]
void launch_dsv41_hc_pre_rmsnorm(
    const float* d_h_f32,    // [T, hc, H]
    const float* d_pre,      // [T, hc]
    const float* d_norm_w,   // [H] (nullable -> no weight multiply)
    float eps,
    int T, int H, int hc,
    float* d_x_f32,          // nullable
    half* d_x_f16,           // nullable
    cudaStream_t stream
);

// Analytical HC-comb lookahead pre-RMSNorm: applies w_eff[j] = sum_s pre[s] * comb[j * hc + s]
// before attention completes so pre-gate routing runs in the exact Sinkhorn-mixed FFN basis.
void launch_dsv41_hc_pre_comb_rmsnorm(
    const float* d_h_f32,    // [T, hc, H]
    const float* d_pre,      // [T, hc] (a_pre)
    const float* d_comb,     // [T, hc*hc] (a_comb, indexed comb[j * hc + s])
    const float* d_norm_w,   // [H] (ffn_norm)
    float eps,
    int T, int H, int hc,
    half* d_x_f16,           // [T, H]
    cudaStream_t stream
);

// h_out[t, s, d] = post[t, s] * y[t, d] + sum_j comb[t, j*hc + s] * res[t, j, d]
void launch_dsv41_hc_post(
    const float* d_y_f32,    // [T, H]
    const float* d_res_f32,  // [T, hc, H]
    const float* d_post,     // [T, hc]
    const float* d_comb,     // [T, hc*hc]
    int T, int H, int hc,
    float* d_h_out_f32,      // [T, hc, H] (safe if aliases d_res_f32 ONLY? No: keep distinct buffer or res!=out)
    cudaStream_t stream
);

// 3. Engram: dequant F8_E4M3 + F8_E8M0 -> BF16->F16 [T, 24*256], GEMM wkv, gated residual on h[T, hc, H]
void launch_dsv41_engram_apply(
    cublasHandle_t cublas,
    const Dsv41EngramLayerWeights& ew,
    const uint8_t* d_codes,    // [T * 24 * 256]
    const uint8_t* d_scales,   // [T * 24 * 8]
    half* d_e_f16_scratch,     // [T * 6144]
    float* d_kv_f32_scratch,   // [T * 25600]
    float* d_h_f32,            // [T, hc, H] (in/out)
    float eps, int T, int H, int hc,
    cudaStream_t stream
);

// 4. Vector Finish: optional RMSNorm -> optional RoPE (last rd dims) -> optional FP8/FP4 rounding
//    Can apply to x_f32 in-place, and optionally write F16 copy and/or compressed KV storage.
void launch_dsv41_finish(
    float* d_x_f32,             // [n_vecs, len]
    const float* d_norm_w,      // [len] (nullable)
    float eps,
    int n_vecs, int len,
    int rd,                     // 0 or qk_rope_head_dim (64)
    const float* d_cos_sin,     // [max_pos, rd/2, 2] (float2: cos, sin), indexed by (pos0 + (v / vpp) * pos_step)
    int pos0, int vpp, int pos_step, bool inverse_rope,
    Dsv41QuantMode qmode,
    half* d_out_f16,            // nullable [n_vecs, len]
    cudaStream_t stream
);

// Precompute YaRN/standard RoPE table [max_seq, rd/2] as float2 (cos, sin).
void launch_dsv41_init_rope_table(
    float2* d_cos_sin, int max_seq, int rd,
    int original_seq_len, float base_theta,
    float factor, float beta_fast, float beta_slow,
    cudaStream_t stream
);

// 5. Compressor (L2, L8, L14, L20): produces latent [T_comp, D=512] F32 from x_f16 [T, H]
void launch_dsv41_compress(
    cublasHandle_t cublas,
    const Dsv41CompressorWeights& cw,
    const half* d_x_f16,      // [T_comp * ratio, H]
    float* d_latent_f32,      // [T_comp, D]
    half* d_scratch_f16,      // [T_comp * ratio * D * 2]
    float* d_scratch_f32,     // [T_comp * ratio * D * 2]
    float eps,
    int T_comp, int H, int D,
    cudaStream_t stream
);

// 6. Native DSA Indexer: scores q_idx [T, nh=32, hd=128] vs ik [clen, hd=128], candidate blocks, topk [T, topk]
void launch_dsv41_indexer_topk(
    cublasHandle_t cublas,
    const Dsv41IndexerWeights& iw,
    void* exl3_scratch,
    const half* d_x_f16,         // [T, H]
    const float* d_qr_f32,       // [T, 1280]
    const float* d_ik_all_f32,   // [total_clen, 128]
    const float2* d_rope_comp,   // [max_pos, 32]
    int pos0, int ratio, int T, int total_clen,
    int base_clen,               // prefix clen before this chunk (lens[t] = (pos0 + t + 1) / ratio)
    int index_topk,              // 512
    bool compute_cand,           // true on cand_src (L20)
    bool use_cand,               // true on layers > cand_src (24..36)
    int cand_topk_blocks,        // 2048
    int cand_block_size,         // 8
    uint8_t* d_cand_mask,        // [T, clen_stride] persistent across layers > cand_src
    int cand_stride,
    int32_t* d_topk_idx,         // [T, index_topk] output (-1 invalid; values >= 0 offset into ckv)
    float* d_work_f32,           // scratch: q_idx [T,32,128], w [T,32], scores [chunk_t * total_clen]
    size_t work_f32_elems,
    cudaStream_t stream
);

// 7. MLA Sparse Attention (sliding window <= 128 + compressed topk <= 512, MQA KV_heads=1, D=512, H=64)
void launch_dsv41_sparse_attn(
    const float* d_q_f32,        // [T, H=64, D=512]
    const float* d_kv_win_f32,   // [N_win, D=512]
    const float* d_ckv_f32,      // [N_ckv, D=512]
    const float* d_attn_sink,    // [H=64]
    const int32_t* d_topk_idx,   // [T, topk_cnt] indices into d_ckv_f32 (-1 invalid); nullptr if ratio==0
    int topk_cnt,
    int T, int H, int D,
    int pos0,                    // first query index inside window/global seq
    int win_base,                // global position of d_kv_win_f32[0]
    int sliding_window,          // 128
    float scale,                 // 1/sqrt(512)
    float* d_out_f32,            // [T, H=64, D=512]
    cudaStream_t stream
);

// Helper: F32 <-> F16/BF16 conversion
void launch_dsv41_f32_to_f16(const float* src, half* dst, size_t n, cudaStream_t stream);
void launch_dsv41_f16_to_f32(const half* src, float* dst, size_t n, cudaStream_t stream);
void launch_dsv41_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream);
void launch_dsv41_bf16_to_f32(const __nv_bfloat16* src, float* dst, size_t n, cudaStream_t stream);

void launch_dsv41_sparse_attn_ex(
    const float* d_q_f32,
    const float* d_kv_win_f32,
    const float* d_ckv_f32,
    const float* d_attn_sink,
    const int32_t* d_topk_idx,
    int topk_cnt,
    int T, int H, int D,
    int pos0, int win_base, int sliding_window,
    float scale, float* d_out_f32,
    bool ring_mode, int bidir_end,
    cudaStream_t stream
);

void launch_dsv41_sparse_attn_fast(
    const float* d_q_f32,
    const float* d_kv_win_f32,
    const float* d_ckv_f32,
    const float* d_attn_sink,
    const int32_t* d_topk_idx,
    int topk_cnt,
    int T, int H, int D,
    int pos0, int win_base, int sliding_window,
    float scale, float* d_out_f32,
    bool ring_mode, int bidir_end,
    float* d_split_scratch,
    const int32_t* d_orig_pos,
    int orig_pos_offset,
    cudaStream_t stream,
    const float* d_kv_batch = nullptr,
    int batch_pos0 = 0,
    const uint8_t* d_ckv_codes = nullptr,
    const uint8_t* d_ckv_scales = nullptr,
    const int32_t* d_page_table = nullptr
);

void launch_dsv41_finish_pos(
    float* d_x_f32,
    const float* d_norm_w,
    float eps,
    int n_vecs, int len, int rd,
    const float* d_cos_sin,
    const int32_t* d_pos_ids,
    int pos0, int vpp, int pos_step, bool inverse_rope,
    Dsv41QuantMode qmode,
    half* d_out_f16,
    cudaStream_t stream,
    uint8_t* d_out_fp4_codes = nullptr,
    uint8_t* d_out_fp4_scales = nullptr,
    const int32_t* d_page_table = nullptr,
    int page_row0 = 0
);

void launch_dsv41_indexer_topk_pos(
    cublasHandle_t cublas,
    const Dsv41IndexerWeights& iw,
    void* exl3_scratch,
    const half* d_x_f16,
    const float* d_qr_f32,
    const float* d_ik_all_f32,
    const float2* d_rope_comp,
    const int32_t* d_pos_ids,
    int pos_id_offset,
    int rope_pos0, int causal_pos0, int ratio, int T, int total_clen,
    int base_clen, int index_topk,
    bool compute_cand, bool use_cand,
    int cand_topk_blocks, int cand_block_size,
    uint8_t* d_cand_mask, int cand_stride,
    int32_t* d_topk_idx,
    float* d_work_f32, size_t work_f32_elems,
    float* d_probe_scores_out, // optional [T * total_clen] F32 copy for Stage 3 Tri-Signal
    cudaStream_t stream,
    const uint8_t* d_ik_codes = nullptr,
    const uint8_t* d_ik_scales = nullptr,
    const half* d_ik_bmin = nullptr,
    const half* d_ik_bmax = nullptr,
    const half* d_ik_b256_min = nullptr,
    const half* d_ik_b256_max = nullptr,
    float* d_out_topk_pairs = nullptr, // optional [T, 2 * index_topk] packed (score, global_idx) for TP4 merge
    float* d_out_cand_pairs = nullptr, // optional [T, 2 * cand_topk_blocks] packed (bmax, global_blk) for TP4 merge
    int k_global_offset = 0,
    int32_t* d_tmp_cand_idx = nullptr, // optional [T * cand_topk_blocks] scratch when d_out_cand_pairs != nullptr
    const int32_t* d_page_table = nullptr,
    int tree_base_clen = -1,           // optional >=0: tree-verify compressed KV base index
    const uint32_t* d_tree_comp_mask = nullptr // optional [T]: bitmask of visible tree comp slots >= tree_base_clen
);

// Merge 4 TP-sharded local top-K (score, global_idx) streams [4, T, 2*K] into exact global top-K.
// Writes either d_out_idx [T, K] (when non-null) or d_out_cand_mask [T, cand_stride] (when non-null).
void launch_dsv41_merge_tp4_topk(
    const float* d_gathered_pairs, int T, int K,
    int32_t* d_out_idx, uint8_t* d_out_cand_mask, int cand_stride, int nb_total,
    cudaStream_t stream
);

// Update Quest block-64 (and optional superblock-256) exact FP16 interval bounds for FP4_E8M0 indexer keys.
void launch_dsv41_update_quest_minmax(
    const uint8_t* d_ik_codes, const uint8_t* d_ik_scales,
    int old_clen, int new_total_clen,
    half* d_bmin, half* d_bmax,
    half* d_b256_min, half* d_b256_max,
    cudaStream_t stream,
    const int32_t* d_page_table = nullptr
);

// Direct packed FP4_E8M0 indexer scorer (dp4a exact 2*q . 2*k) for parity testing & reuse.
void launch_dsv41_indexer_score_fp4_raw(
    const uint8_t* d_q_codes,   // [tb, nh=32, 64]
    const uint8_t* d_q_scales,  // [tb, nh=32, 4]
    const float* d_w,           // [tb, nh=32]
    const uint8_t* d_ik_codes,  // [clen, 64]
    const uint8_t* d_ik_scales, // [clen, 4]
    const uint8_t* d_cand_mask, // nullable 1-bit-per-block [tb, cand_stride]
    int cand_stride, int cand_block_size,
    int t_base, int tb, int clen, int pos0, int ratio,
    int nh, int hd, float w_scale,
    float* d_scores_out,
    cudaStream_t stream,
    const int32_t* d_page_table = nullptr,
    int page_k0 = 0
);

// Multi-CTA exact radix-histogram Top-K selector (and optional 1-bit-per-block candidate mask).
// scratch_u32 must have at least tb * 512 uint32 elements (2 KiB/row); bmax_f32 needs tb * nb if compute_cand.
void launch_dsv41_cand_and_topk_radix(
    const float* d_scores,       // [tb, clen] (read-only; masked entries <= -1e29f)
    int t_base, int tb, int clen, int pos0, int ratio,
    int index_topk,
    bool compute_cand, int cand_topk_blocks, int cand_block_size,
    uint8_t* d_cand_mask, int cand_stride,
    int32_t* d_topk_idx,         // [tb, index_topk]
    float* d_bmax_f32,           // nullable unless compute_cand && nb > cand_topk_blocks
    uint32_t* d_radix_scratch,   // [tb * 512]
    cudaStream_t stream
);

// Helper kernels for Dsv41Engine (taps, ring writes, odd/even ratio=2 compressor boundary, DSpark Markov+Conf)
void launch_dsv41_hc_mean(
    const float* d_h_f32,   // [T, hc, H]
    float* d_out_f32,       // [T, out_stride]
    int out_stride, int T, int H, int hc,
    cudaStream_t stream
);

void launch_dsv41_write_ring(
    const float* d_kv_f32,  // [T, D]
    float* d_ring_f32,      // [win_cap, D]
    int pos0, int T, int D, int win_cap,
    cudaStream_t stream,
    const int32_t* d_pos_ids = nullptr
);

void launch_dsv41_gather_ring(
    const float* d_ring_f32, // [win_cap, D]
    float* d_out_f32,        // [n_rows, D]
    int start_pos, int n_rows, int D, int win_cap,
    cudaStream_t stream
);

void launch_dsv41_compress_step_ratio2(
    cublasHandle_t cublas,
    const Dsv41CompressorWeights& cw,
    const half* d_x_f16,          // [T, H]
    float* d_half_kvc,            // [D] saved first-half kvc (rw)
    float* d_half_sc,             // [D] saved first-half sc  (rw)
    bool& has_half,               // updated cleanly on host
    int pos0, int T, int H, int D, float eps,
    float* d_latent_out_f32,      // [new_pairs, D]
    float* d_scratch_f32,         // [(T + 2) * 2 * D]
    int& out_new_pairs,
    cudaStream_t stream
);

// Tree-mode ratio-2 compression: pools explicit (parent, odd_row) pairs from a speculative tree without mutating half state.
void launch_dsv41_compress_tree_ratio2(
    cublasHandle_t cublas,
    const Dsv41CompressorWeights& cw,
    const half* d_x_f16,          // [T, H]
    const float* d_half_kvc,      // [D] saved first-half kvc (ro)
    const float* d_half_sc,       // [D] saved first-half sc  (ro)
    bool has_half,
    const int* h_odd_rows,        // [n_pairs] node index of odd token
    const int* h_parent_rows,     // [n_pairs] parent node index (-1 => pair with d_half_kvc)
    int n_pairs,
    int T, int H, int D, float eps,
    float* d_latent_out_f32,      // [n_pairs, D]
    float* d_scratch_f32,         // [(T + 2) * 2 * D]
    cudaStream_t stream
);

void launch_dsv41_dspark_markov_conf(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_markov_w1, // [vocab, rank=256] BF16
    const half* d_markov_w2,          // [vocab, rank=256] F16
    const half* d_conf_proj,          // [1, hidden + rank] F16
    const float* d_xh_row_f32,        // [hidden] F32 (single row)
    const float* d_logits_f32,        // [vocab] F32 base logits (modified/read scratch)
    float* d_logits_scratch,          // [vocab] F32
    half* d_m1_f16,                   // [rank] F16
    float* d_conf_out,                // [1] F32
    int32_t* d_tok_out,               // [1] int32
    int32_t prev_tok,
    int vocab_size, int hidden_size, int rank,
    cudaStream_t stream
);

// 8. MoE Router (sqrt(softplus(x @ gate_w.T)) + bias top-k, normalized * routed_scale)
void launch_dsv41_moe_route(
    cublasHandle_t cublas,
    const half* d_x_f16,         // [T, H]
    const half* d_gate_w_f16,    // [E, H]
    const float* d_gate_bias,    // [E]
    float routed_scale,
    int T, int H, int E, int top_k,
    int32_t* d_topk_idx,         // [T, top_k]
    float* d_topk_w,             // [T, top_k]
    half* d_scores_f16_scratch,  // [T, E]
    cudaStream_t stream,
    const float* d_gate_bias_vl = nullptr,   // [E] optional vision router bias
    const uint8_t* d_is_vision_tok = nullptr // [T] optional 1=vision, 0=text
);

// Full MoE forward (Shared + Routed across VRAM resident & Pinned-Host cold experts via pipelined DMA ring!)
struct Dsv41PrefillColdHook {
    // Called after ws.cpu_cold_list[0..n_cold) and ws.cpu_counts/offs/rows/wts are ready,
    // BEFORE GPU issues cold-expert DMA. Setting skip_cold[ci] = 1 omits expert ci from GPU DMA & LRU.
    void (*on_cold_ready)(void* ctx, int n_cold, uint8_t* skip_cold) = nullptr;
    void* ctx = nullptr;
};

void launch_dsv41_moe_forward(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16,         // [T, H]
    const int32_t* d_topk_idx,   // [T, top_k] (device!)
    const float* d_topk_w,       // [T, top_k] (device!)
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,            // [T, H]
    cudaStream_t stream,
    Dsv41PrefillColdHook cold_hook = {}
);

// Zero-sync GPU-resident MoE forward for T <= 8 (falls back to launch_dsv41_moe_forward when ineligible).
// When is_mtp==true && all experts resident, executes with ZERO host synchronization.
void launch_dsv41_moe_forward_dev(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    bool is_mtp, int mtp_idx,
    const half* d_x_f16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream
);

// Consume h_pg_idx (after waiting on copy_stream) and asynchronously DMA up to max_prefetch cold experts for lw into LRU.
bool dsv41_moe_dev_eligible(const Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw, bool is_mtp, int T, int top_k);
void launch_dsv41_moe_dev_shared(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16, int T, int inter, float swiglu_limit, float* d_out_f32, cudaStream_t stream);
void launch_dsv41_moe_dev_resolve(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw, bool is_mtp, int mtp_idx,
    const half* d_x_f16, const int32_t* d_topk_idx, const float* d_topk_w,
    int T, int H, int inter, int top_k, cudaStream_t stream);
void launch_dsv41_moe_dev_shared_and_resolve(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw, bool is_mtp, int mtp_idx,
    const half* d_x_f16, const int32_t* d_topk_idx, const float* d_topk_w,
    int T, int H, int inter, int top_k, float swiglu_limit, float* d_out_f32, cudaStream_t stream);
void launch_dsv41_moe_dev_buckets(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw, bool is_mtp,
    const half* d_x_f16, int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32, cudaStream_t stream);
void launch_dsv41_moe_dev_drain_cold(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16, int H, int inter, float swiglu_limit,
    float* d_out_f32, cudaStream_t stream,
    const uint8_t* cpu_skip_mask = nullptr,
    bool copy_stream_synced = false);

void launch_dsv41_accum_pf_hist(
    const int32_t* d_topk_idx, int T, int top_k, int E,
    uint32_t* d_layer_hist, cudaStream_t stream
);

void launch_dsv41_moe_pregate_issue(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    int n_routes, int max_prefetch,
    cudaStream_t compute_stream,
    float min_weight = 0.0f
);


// ============================================================================
// Ragged Batched Speculative Decode Kernels (M_tot <= 32, B <= 16, Paged FP4 KV)
// ============================================================================
static constexpr int kDsv41RaggedMaxRows   = 32;
static constexpr int kDsv41RaggedMaxSlots  = 16;
static constexpr int kDsv41RaggedMaxLayers = 40;

struct Dsv41RaggedMeta {
    int32_t M;
    int32_t B;
    int32_t row_slot[kDsv41RaggedMaxRows];
    int32_t row_pos[kDsv41RaggedMaxRows];
    int32_t row_local_t[kDsv41RaggedMaxRows];
    uint32_t row_vis_mask[kDsv41RaggedMaxRows]; // 0 = standard linear causal; non-zero = bitmask of visible in-slot tree rows
    int32_t slot_pos0[kDsv41RaggedMaxSlots];
    int32_t slot_len[kDsv41RaggedMaxSlots];
    int32_t slot_off[kDsv41RaggedMaxSlots];
    int32_t slot_topk_cnt[4][kDsv41RaggedMaxSlots];
    float*  slot_ring_kv[kDsv41RaggedMaxLayers][kDsv41RaggedMaxSlots];
    float*  slot_bak_ring[kDsv41RaggedMaxLayers][kDsv41RaggedMaxSlots];
    float*  slot_dspark_ring[3][kDsv41RaggedMaxSlots];
    const int32_t* slot_page_table[4][kDsv41RaggedMaxSlots];
    const uint8_t* slot_ckv_codes[4][kDsv41RaggedMaxSlots];
    const uint8_t* slot_ckv_scales[4][kDsv41RaggedMaxSlots];
};

void launch_dsv41_ragged_write_ring(
    const float* d_kv_f32,
    const Dsv41RaggedMeta* d_meta,
    int li, int M, int D, int sliding_window,
    cudaStream_t stream
);

void launch_dsv41_ragged_write_dspark_ring(
    const float* d_kv_f32,
    const Dsv41RaggedMeta* d_meta,
    const int32_t* d_keep_n,
    int mb, int M, int D, int sliding_window,
    cudaStream_t stream
);

void launch_dsv41_ragged_ring_backup(
    const Dsv41RaggedMeta* d_meta,
    int M, int nl,
    cudaStream_t stream
);

void launch_dsv41_ragged_ring_restore(
    const Dsv41RaggedMeta* d_meta,
    const int32_t* d_keep_n,
    int M, int nl,
    cudaStream_t stream
);

// Tree-verify commit helpers: write only the winning branch's saved KV rows into ring_kv across all layers,
// and gather winning rows from saved f16/f32 buffers into contiguous [keep_n, cols].
void launch_dsv41_tree_commit_ring(
    const float* d_tree_kv_save,  // [nl, max_nodes, D]
    const Dsv41RaggedMeta* d_meta,// reads slot_ring_kv[li][0]
    const int32_t* d_win_rows,    // [keep_n]
    int keep_n, int pos0, int nl, int max_nodes, int D, int sliding_window,
    cudaStream_t stream
);

void launch_dsv41_tree_gather_f16(
    const half* d_src, half* d_dst,
    const int32_t* d_win_rows, int keep_n, int cols,
    cudaStream_t stream
);

void launch_dsv41_tree_gather_f32(
    const float* d_src, float* d_dst,
    const int32_t* d_win_rows, int keep_n, int cols,
    cudaStream_t stream
);

void launch_dsv41_ragged_sparse_attn_splitk(
    const float* d_q_f32,         // [M, H, D]
    const float* d_kv_batch,      // [M, D]
    const float* d_attn_sink,     // [H]
    const int32_t* d_topk_idx,    // [M, topk_stride] (per-slot dense [len_b, tk_b] at slot_off[b]*topk_stride)
    int topk_stride,
    const Dsv41RaggedMeta* d_meta,
    int li, int kv_src,
    int M, int H, int D,
    int sliding_window,
    float scale,
    float* d_out_f32,             // [M, H, D]
    float* d_split_scratch,
    cudaStream_t stream
);

} // namespace dsv41
} // namespace hf
