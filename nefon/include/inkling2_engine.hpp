#pragma once

#include "arena_allocator.cuh"
#include "fixed_frame_kv.cuh"
#include "inkling2_config.hpp"
#include "inkling2_weights.cuh"
#include "kvarn_kv.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hf {
namespace inkling2 {

struct SconvCommitEntry;
struct Ink2BranchBCompactEntry;

struct Inkling2EngineOptions {
    int device_id = 0;
    int max_seq_len = 32768;
    int max_chunk_tokens = 2048;
    size_t vram_budget_bytes = 24ULL << 30; // 24 GiB default (weights ~18.2 GiB + KV + scratch)
    bool int8_global_kv = true;             // Per-group-32 INT8 KV cache for the 18 global layers
    kvarn::KVarNMode kvarn_mode = kvarn::KVarNMode::OFF; // Optional KVarN (K4V2/K4V4, G=128) global KV cache
    bool fixed_frame_kv = false;            // Optional O(1) Fixed-Frame BF16 global KV compaction
    hf::fixed_frame::FixedFrameConfig fixed_frame_cfg = hf::fixed_frame::FixedFrameConfig::inkling2_default();
    int max_batch_slots = 0;                // 0 = auto (4 on discrete GPU w/ INT8 global KV & >=8K ctx, else 1); 1..8 explicit
    size_t reserve_drafter_bytes = 0;       // Arena headroom reserved for DFlash-2/D-Spark before sizing global KV
};

// Complete 48-logical-layer looped inference engine for thinkingmachines/Inkling-2-Mini.
class Inkling2Engine {
public:
    Inkling2Engine() = default;
    ~Inkling2Engine();

    Inkling2Engine(const Inkling2Engine&) = delete;
    Inkling2Engine& operator=(const Inkling2Engine&) = delete;

    void init(const std::string& model_dir, const Inkling2EngineOptions& opts = {});
    void release();

    // Reset KV cache, conv states, and sequence position to 0.
    void reset_cache();

    // Process `num_tokens` tokens (prefill or decode).
    // Returns logits of the LAST token in `h_logits_out` (size = unpadded_vocab_size) if non-null.
    void forward(const int32_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);

    // Training-free PHOTON C=4 compressed middle prefill (L0..L5 exact 1x -> RMS-pool 4:1 -> L6..L47 coarse).
    void forward_photon_middle(const int32_t* h_tokens, int num_tokens);

    // Convenience: greedy argmax of last token logits.
    int32_t forward_greedy(const int32_t* h_tokens, int num_tokens);

    // Speculative verification (1 <= K <= MAX_VERIFY_K):
    //   Snapshots conv states, runs K tokens in parallel, returns all K logits [K, vocab_size].
    //   Optional branch_b_spec = branch_b_idx | (fork_depth << 8) runs Branch B starting at slot
    //   branch_b_idx forking from Branch A slot fork_depth inside the same verify pass.
    //   Caller MUST follow with commit_verify(num_accepted) where 1 <= num_accepted <= K.
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    static constexpr int MAX_VERIFY_K = 10;
#else
    static constexpr int MAX_VERIFY_K = 8;
#endif
    void forward_verify(const int32_t* h_tokens, int K, float* h_logits_out, int branch_b_spec = 0);
    void forward_verify_argmax(const int32_t* h_tokens, int K, int32_t* h_argmax_out, int branch_b_spec = 0);
    void compact_verify_branch_b(int branch_b_idx, int fork_depth);
    void commit_verify(int num_accepted);

    int seq_len() const { return cur_pos_; }
    int max_seq_len() const { return opts_.max_seq_len; }
    static constexpr int MAX_BATCH_SLOTS = 8;
    int max_batch_slots() const { return max_batch_slots_; }
    int slot_kv_cap() const { return slot_kv_cap_; }
    int slot_seq_len(int slot) const { return (slot == 0) ? cur_pos_ : ((slot > 0 && slot < max_batch_slots_) ? slot_pos_[slot] : 0); }
    void reset_slot(int slot);
    void prefill_slot(int slot, const int32_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);
    void forward_batch_decode(
        const int32_t* slot_ids,
        const int32_t* h_tokens,
        int B,
        float* h_logits_out,
        int32_t* h_argmax_out = nullptr);
    // Multi-slot batched speculative verification (num_groups <= MAX_BATCH_SLOTS,
    // sum(group_lens) = total_M <= MAX_VERIFY_K). Caller MUST follow with commit_batch_verify().
    void forward_batch_verify(
        const int32_t* group_slots,
        const int32_t* group_lens,
        int num_groups,
        const int32_t* h_tokens,
        int total_M,
        float* h_logits_out,
        int32_t* h_argmax_out = nullptr);
    void commit_batch_verify(
        const int32_t* group_slots,
        const int32_t* group_offs,
        const int32_t* group_accepted,
        int num_groups);
    bool int8_global_kv() const { return opts_.int8_global_kv; }
    kvarn::KVarNMode kvarn_mode() const { return opts_.kvarn_mode; }
    bool is_fixed_frame() const { return use_fixed_frame_; }
    const hf::fixed_frame::FixedFrameConfig& fixed_frame_config() const { return ff_cfg_; }
    int64_t slot_logical_seq_len(int slot) const {
        return (slot >= 0 && slot < max_batch_slots_) ? slot_cursors_[slot].logical_pos : 0;
    }
    int64_t slot_swa_seq_len(int slot) const {
        return (slot >= 0 && slot < max_batch_slots_) ? slot_cursors_[slot].swa_pos : 0;
    }
    bool slot_is_compacted(int slot) const {
        return (slot >= 0 && slot < max_batch_slots_) && slot_cursors_[slot].is_compacted();
    }
    uint64_t slot_compaction_count(int slot) const {
        return (slot >= 0 && slot < max_batch_slots_) ? slot_compaction_count_[slot] : 0;
    }
    uint64_t total_compactions() const { return ff_total_compactions_; }
    uint64_t total_evicted_tokens() const { return ff_total_evicted_tokens_; }
    void compact_fixed_frame_slot(int slot, int min_needed_tokens = 1);
    void rehydrate_fixed_frame_band(
        int slot,
        const int32_t* h_tokens,
        int count,
        int offset_in_band = 0,
        bool mask_tail = true);
    int vocab_size() const { return weights_.cfg.unpadded_vocab_size; }
    const Inkling2Config& config() const { return weights_.cfg; }

    static constexpr int NUM_PREFIX_SNAPS = 2;
    void save_prefix_snapshot(int slot);
    bool restore_prefix_snapshot(int slot);

    // Compact Host-RAM per-slot snapshot for instant LRU prefix switching & multi-slot reuse.
    // Captures only active SWA window tokens (min(kv_len, sliding_window_size + 1)), active global KV,
    // optional slot-0 PHOTON kv_logit_bias, and the 4 ShortConv states for `slot`.
    struct SlotHostSnapshot {
        std::vector<int32_t> raw_tokens;
        int kv_len = 0;
        int64_t logical_len = 0;
        int64_t swa_len = 0;
        bool has_photon_bias = false;
        bool is_fixed_frame = false;
        std::vector<uint8_t> data;
    };
    bool capture_slot_snapshot(
        int slot,
        const std::vector<int32_t>& raw_tokens,
        bool has_photon_bias,
        SlotHostSnapshot& out);
    bool restore_slot_snapshot(int slot, const SlotHostSnapshot& snap);

    // Disk-backed session persistence (--session-resume): saves/restores active KV cache,
    // ShortConv states, kv_logit_bias, prefix snapshots, and token histories atomically.
    struct SessionBlob {
        std::vector<uint8_t> bytes;
        std::vector<int32_t> cached_tokens;
        int cur_pos = 0;
    };
    bool capture_session_blob(
        const std::vector<int32_t>& cached_tokens,
        const std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS],
        SessionBlob& out);
    static bool write_session_blob_file(const std::string& path, const SessionBlob& blob);
    bool save_session(
        const std::string& path,
        const std::vector<int32_t>& cached_tokens,
        const std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS]);
    bool load_session(
        const std::string& path,
        std::vector<int32_t>& cached_tokens,
        std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS]);

    // Accessors for co-trained drafters (e.g. DSpark) sharing target embed/unembed/stream/cublas.
    cudaStream_t stream() const { return stream_; }
    cublasHandle_t cublas() const { return cublas_; }
    StaticGpuArena& arena() { return arena_; }
    const __nv_bfloat16* embed_weight() const { return weights_.embed_weight; }
    const __nv_bfloat16* embed_norm() const { return weights_.embed_norm; }
    const __nv_bfloat16* unembed_weight() const { return weights_.unembed; }
    const Int8Matrix& unembed_i8() const { return weights_.unembed_i8; }
    const Q4Matrix& unembed_q4() const { return weights_.unembed_q4; }
    const Exl3Linear& unembed_exl3() const { return weights_.unembed_exl3; }
    void project_unembed_f32(const __nv_bfloat16* x_bf16, float* logits_f32, int M);
    float* const* tap_buffers() const { return d_taps_; }

    // Register a callback invoked after each chunk with (d_taps[4], start_pos, num_tokens).
    using TapCallback = std::function<void(float* const taps[4], int start_pos, int num_tokens)>;
    using SlotTapCallback = std::function<void(int slot, float* const taps[4], int start_pos, int num_tokens)>;
    void set_tap_callback(TapCallback cb) { tap_cb_ = std::move(cb); }
    void set_slot_tap_callback(SlotTapCallback cb) { slot_tap_cb_ = std::move(cb); }
    void enable_tap_capture(bool en) { capture_taps_ = en; }

private:
    struct LogicalLayerState {
        int physical_idx = 0;
        bool is_global = false;
        bool use_int8_kv = false;
        bool use_kvarn_kv = false;
        int cache_slots = 0;
        int kvarn_num_tiles = 0;
        int kvarn_tile_bytes = 0;
        __nv_bfloat16* k_cache = nullptr;      // [cache_slots, H_kv, D] (BF16)
        __nv_bfloat16* v_cache = nullptr;      // [cache_slots, H_kv, D] (BF16)
        int8_t* k_cache_i8     = nullptr;      // [cache_slots, H_kv, D] (INT8 global)
        int8_t* v_cache_i8     = nullptr;      // [cache_slots, H_kv, D] (INT8 global)
        __nv_bfloat16* k_scale = nullptr;      // [cache_slots, H_kv, 4] (INT8 global)
        __nv_bfloat16* v_scale = nullptr;      // [cache_slots, H_kv, 4] (INT8 global)
        __nv_bfloat16* k_blk_min = nullptr;    // [cache_slots/64, H_kv, 128] Quest min box
        __nv_bfloat16* k_blk_max = nullptr;    // [cache_slots/64, H_kv, 128] Quest max box
        uint8_t* kvarn_tiles   = nullptr;      // [kvarn_num_tiles, H_kv, kvarn_tile_bytes]
        __nv_bfloat16* k_kvarn_sink = nullptr; // [128, H_kv, D] BF16 rotated sink tile 0
        __nv_bfloat16* v_kvarn_sink = nullptr; // [128, H_kv, D] BF16 rotated sink tile 0
        __nv_bfloat16* k_kvarn_tail = nullptr; // [256, H_kv, D] BF16 rotated active tail ring
        __nv_bfloat16* v_kvarn_tail = nullptr; // [256, H_kv, D] BF16 rotated active tail ring
        float* k_conv_state    = nullptr;      // [H_kv * D, 3]
        float* v_conv_state    = nullptr;      // [H_kv * D, 3]
        float* attn_conv_state = nullptr;      // [H, 3]
        float* mlp_conv_state  = nullptr;      // [H, 3]
        // Speculative verify snapshot & history buffers (MAX_VERIFY_K)
        float* k_conv_pre      = nullptr;      // [H_kv * D, 3]
        float* v_conv_pre      = nullptr;      // [H_kv * D, 3]
        float* attn_conv_pre   = nullptr;      // [H, 3]
        float* mlp_conv_pre    = nullptr;      // [H, 3]
        float* k_conv_hist     = nullptr;      // [MAX_VERIFY_K, H_kv * D]
        float* v_conv_hist     = nullptr;      // [MAX_VERIFY_K, H_kv * D]
        float* attn_conv_hist  = nullptr;      // [MAX_VERIFY_K, H]
        float* mlp_conv_hist   = nullptr;      // [MAX_VERIFY_K, H]
    };

    void forward_chunk(
        const int32_t* h_tokens,
        int num_tokens,
        bool compute_last_logits,
        bool verify_all_logits = false,
        bool rehydrate_mode = false,
        int rehydrate_global_start = 0,
        int rehydrate_swa_start = 0);
    void run_layer(
        int logical_idx,
        int num_tokens,
        int start_pos,
        const int32_t* d_pos,
        float* d_hidden,                  // [T, H] FP32 (in/out)
        __nv_bfloat16* d_block_states,    // [MAX_BLOCKS, T, H] BF16
        int& num_blocks,
        const __nv_bfloat16* d_messages,  // nullable [4, T, H] BF16 (q, k, v, mlp)
        bool record_conv_hist = false,
        bool batch_decode = false,
        int batch_verify_groups = 0,
        int swa_start_pos = -1,
        const int32_t* d_swa_pos = nullptr,
        const int32_t* d_batch_swa_pos = nullptr);

    void run_decode_step_body();
    void run_verify_step_body(int K);
    void run_batch_decode_step_body(int B);
    void run_batch_verify_step_body(int num_groups, int total_M);

    void apply_message_gate_norm(
        const MessageGateWeights& gw,
        const float* d_h,
        const __nv_bfloat16* d_m,
        const __nv_bfloat16* norm_w,
        __nv_bfloat16* d_out_bf16,
        int num_tokens,
        bool reuse_h_norm = false);

    void gemm_bf16(
        const __nv_bfloat16* A, // [M, K] row-major
        const __nv_bfloat16* B, // [N, K] row-major (transposed)
        __nv_bfloat16* C,       // [M, N] row-major
        int M, int N, int K);

    void gemm_bf16_or_quant(
        const __nv_bfloat16* A,
        const __nv_bfloat16* B_bf16,
        const Int8Matrix& B_i8,
        const Q4Matrix& B_q4,
        __nv_bfloat16* C,
        int M, int N, int K,
        const Exl3Linear* B_exl3 = nullptr);

    void gemm_bf16_nt(
        const __nv_bfloat16* A, // [M, K] row-major
        const __nv_bfloat16* B, // [K, N] row-major (not transposed)
        __nv_bfloat16* C,       // [M, N] row-major
        int M, int N, int K);

    void gemm_bf16_to_f32(
        const __nv_bfloat16* A, // [M, K] row-major
        const __nv_bfloat16* B, // [N, K] row-major (transposed)
        float* C,               // [M, N] row-major
        int M, int N, int K);

    void gemm_f32(
        const float* A,         // [M, K] row-major
        const float* B,         // [N, K] row-major (transposed)
        float* C,               // [M, N] row-major
        int M, int N, int K);

    static constexpr int MAX_BLOCKS = 6;

    Inkling2EngineOptions opts_{};
    StaticGpuArena arena_;
    Inkling2Weights weights_;
    std::vector<LogicalLayerState> logical_states_;
    std::vector<Inkling2Config::LogicalStep> schedule_;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    cudaGraph_t verify_graphs_[MAX_VERIFY_K + 1] = {};
    cudaGraphExec_t verify_graph_execs_[MAX_VERIFY_K + 1] = {};
    cudaGraph_t batch_graphs_[MAX_BATCH_SLOTS + 1] = {};
    cudaGraphExec_t batch_graph_execs_[MAX_BATCH_SLOTS + 1] = {};
    cudaGraph_t batch_verify_graphs_[MAX_BATCH_SLOTS + 1][MAX_VERIFY_K + 1] = {};
    cudaGraphExec_t batch_verify_graph_execs_[MAX_BATCH_SLOTS + 1][MAX_VERIFY_K + 1] = {};
    int max_batch_slots_ = 1;
    int slot_kv_cap_ = 0;
    int slot_pos_[MAX_BATCH_SLOTS] = {};
    int batch_verify_saved_pos_[MAX_BATCH_SLOTS] = {};
    int64_t batch_verify_saved_swa_pos_[MAX_BATCH_SLOTS] = {};
    int64_t batch_verify_saved_logical_pos_[MAX_BATCH_SLOTS] = {};
    int active_prefill_slot_ = 0;
    int32_t* d_batch_slot_ids_ = nullptr; // [max(MAX_BATCH_SLOTS, MAX_VERIFY_K)]
    int32_t* d_batch_pos_      = nullptr; // [max(MAX_BATCH_SLOTS, MAX_VERIFY_K)]
    int32_t* d_batch_swa_pos_  = nullptr; // [max(MAX_BATCH_SLOTS, MAX_VERIFY_K)]
    int32_t* d_group_slots_    = nullptr; // [MAX_BATCH_SLOTS]
    int32_t* d_group_offs_     = nullptr; // [MAX_BATCH_SLOTS]
    int32_t* d_group_lens_     = nullptr; // [MAX_BATCH_SLOTS]
    int32_t* d_group_acc_      = nullptr; // [MAX_BATCH_SLOTS]
    int cur_pos_ = 0;
    int verify_saved_pos_ = 0;
    int64_t verify_saved_swa_pos_ = 0;
    int64_t verify_saved_logical_pos_ = 0;
    int verify_k_ = 0;
    int verify_branch_b_spec_ = 0;

    // Fixed-Frame global KV state (BF16 contiguous across all 18 global layers)
    bool use_fixed_frame_ = false;
    hf::fixed_frame::FixedFrameConfig ff_cfg_{};
    int n_global_layers_ = 0;
    size_t ff_layer_stride_tokens_ = 0;
    __nv_bfloat16* d_ff_global_k_ = nullptr; // [n_global_layers, max_batch_slots * frame_cap, H_kv, D]
    __nv_bfloat16* d_ff_global_v_ = nullptr; // [n_global_layers, max_batch_slots * frame_cap, H_kv, D]
    float* d_ff_gist_mass_        = nullptr; // [max_batch_slots, n_global_layers * H_kv, gist_cap]
    hf::fixed_frame::FixedFrameCursors slot_cursors_[MAX_BATCH_SLOTS];
    uint64_t slot_compaction_count_[MAX_BATCH_SLOTS] = {};
    uint64_t ff_total_compactions_ = 0;
    uint64_t ff_total_evicted_tokens_ = 0;

    struct PrefixSnapshot {
        uint8_t* buf = nullptr;
        size_t bytes = 0;
        int pos = -1;
        int64_t logical_pos = 0;
        int64_t swa_pos = 0;
        int photon_compressed_end = 0;
        uint64_t compaction_count = 0;
    };
    PrefixSnapshot prefix_snaps_[NUM_PREFIX_SNAPS];

    // Pre-allocated scratch buffers (for up to max_chunk_tokens)
    int32_t* d_token_ids_       = nullptr; // [T]
    int32_t* d_cur_pos_         = nullptr; // [1] device scalar for HIP graph decode (global phys_pos)
    int32_t* d_swa_pos_         = nullptr; // [1] device scalar for HIP graph decode (monotonic swa_pos)
    int32_t* d_branch_b_spec_   = nullptr; // [1] device scalar: branch_b | (fork_d << 8) for tree verify
    float* d_hidden_                  = nullptr; // [T, H] FP32
    __nv_bfloat16* d_block_states_    = nullptr; // [MAX_BLOCKS, T, H] BF16
    float* d_pre_loop_hidden_         = nullptr; // [T, H] FP32
    __nv_bfloat16* d_pre_loop_blocks_ = nullptr; // [MAX_BLOCKS, T, H] BF16
    float* d_prev_pass_hidden_        = nullptr; // [T, H] FP32
    __nv_bfloat16* d_prev_pass_blocks_= nullptr; // [MAX_BLOCKS, T, H] BF16
    __nv_bfloat16* d_messages_        = nullptr; // [4, T, H] BF16
    float* d_attn_in_           = nullptr; // [3, T, H]
    float* d_mlp_in_            = nullptr; // [T, H]
    float* d_residual_          = nullptr; // [T, H]
    float* d_block_res_         = nullptr; // [T, H]

    __nv_bfloat16* d_norm_q_    = nullptr; // [T, H]
    __nv_bfloat16* d_norm_k_    = nullptr; // [T, H]
    __nv_bfloat16* d_norm_v_    = nullptr; // [T, H]
    __nv_bfloat16* d_q_         = nullptr; // [T, H_q * D]
    __nv_bfloat16* d_k_         = nullptr; // [T, H_kv * D]
    __nv_bfloat16* d_v_         = nullptr; // [T, H_kv * D]
    __nv_bfloat16* d_k_conv_    = nullptr; // [T, H_kv * D]
    __nv_bfloat16* d_v_conv_    = nullptr; // [T, H_kv * D]
    __nv_bfloat16* d_dyn_w_     = nullptr; // [T, H_kv * 4]
    __nv_bfloat16* d_rel_st_    = nullptr; // [T, H_q * d_rel]
    __nv_bfloat16* d_rel_log_   = nullptr; // [T, H_q * rel_extent]
    __nv_bfloat16* d_sinks_     = nullptr; // [T, H_q]
    __nv_bfloat16* d_attn_out_  = nullptr; // [T, H_q * D]
    float* d_attn_split_        = nullptr; // [max(MAX_VERIFY_K, 16), H_q, attn_max_splits_, 130] Split-KV scratch
    int attn_max_splits_        = 8;
    int32_t* d_sparse_blocks_   = nullptr; // [H_kv, 128] Quest sparse selected block indices
    bool sparse_global_kv_      = true;    // Quest Min-Max sparse block attention for global INT8 layers
    float* d_kvarn_rot_scratch_ = nullptr; // [kvarn_max_batch_tiles_ * H_kv, 128, 128] FP32
    int kvarn_max_batch_tiles_  = 0;
    float* d_kv_logit_bias_     = nullptr; // [max_seq_len] per-KV-slot bias (0.0 exact, log(4) C=4)
    __nv_bfloat16* d_gate_out_  = nullptr; // [T, H_q * D]
    __nv_bfloat16* d_proj_bf16_ = nullptr; // [T, H]
    __nv_bfloat16* d_sconv_bf16_= nullptr; // [T, H]

    // MessageGate scratch
    __nv_bfloat16* d_mg_concat_ = nullptr; // [T, 2 * H]
    float* d_mg_z_              = nullptr; // [T, gate_rank]
    float* d_mg_sq_             = nullptr; // [T]
    int32_t* d_sync_cnt_        = nullptr; // [64] self-resetting block arrival counters for fused M=1 kernels
    float* d_mg_forget_         = nullptr; // [T, H]
    float* d_mg_gain_           = nullptr; // [T, H]

    // MoE scratch
    float* d_router_x_          = nullptr; // [T, H]
    float* d_router_logits_     = nullptr; // [T, E]
    int32_t* d_topk_idx_        = nullptr; // [T, top_k]
    float* d_topk_w_            = nullptr; // [T, top_k]
    __nv_bfloat16* d_moe_inter_ = nullptr; // [T, top_k, inter]
    MoePrefillScratch moe_scratch_{};

    // Final logits (up to MAX_VERIFY_K tokens for speculative verify)
    float* d_logits_            = nullptr; // [MAX_VERIFY_K * unpadded_vocab_size]
    int32_t* d_argmax_out_      = nullptr; // [MAX_VERIFY_K] GPU greedy argmax results
    SconvCommitEntry* d_sconv_commit_entries_ = nullptr; // [num_logical_layers * 4] batched commit table
    int sconv_commit_count_     = 0;
    Ink2BranchBCompactEntry* d_compact_entries_ = nullptr; // [num_logical_layers] batched Branch-B compaction table

    // Optional native EXL3 scratch buffers (allocated only when weights_.has_exl3_linears() is true)
    void*  d_exl3_scratch_      = nullptr; // 64 MiB workspace for launch_exl3_linear
    half*  d_exl3_x_f16_        = nullptr; // [T * max(H, H_q * D)]
    half*  d_exl3_y_f16_        = nullptr; // [T * max(H, H_q * D)]

    // 4-layer tap buffers [T, H] FP32 for DSpark (captured before logical 5, 23, 41 and after final_norm)
    float* d_taps_[4]           = {nullptr, nullptr, nullptr, nullptr};
    bool capture_taps_          = false;
    TapCallback tap_cb_;
    SlotTapCallback slot_tap_cb_;
};

} // namespace inkling2
} // namespace hf
