#pragma once

#include "arena_allocator.cuh"
#include "fixed_frame_kv.cuh"
#include "gguf_loader.hpp"
#include "kvarn_kv.cuh"
#include "model_weights.cuh"
#include "muse_glimmer_config.hpp"
#include "muse_glimmer_disk_spill.hpp"
#include "whole_symbol_bloom.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hf {
namespace muse_glimmer {

struct MuseGlimmerInitOptions {
    int device_id          = 0;
    int max_seq_len        = 32768;
    int prefill_chunk      = 1024;
    bool enable_photon     = false;
    bool enable_photon_dsa = false;
    int photon_compress    = 0; // 0 = auto (4 for <16K, 8 for >=16K)
    int photon_min_tokens  = 4096;
    int photon_head_tokens = 512;
    int photon_tail_tokens = 512;
    bool kv_int8           = false;
    bool fixed_frame_global = false;
    hf::fixed_frame::FixedFrameConfig fixed_frame_cfg = hf::fixed_frame::FixedFrameConfig::muse_glimmer_default();
    hf::kvarn::KVarNMode kvarn_mode = hf::kvarn::KVarNMode::OFF;
    int max_batch_slots    = 1;
    size_t reserve_vram_mib = 256;
    size_t prefix_ring_bytes = 0;
    std::string prefix_spill_dir;
    size_t prefix_spill_bytes = 0;
    std::string lora_dir;
    float lora_scale       = 1.0f;
};

// Precomputed vision-tower embeddings to splice into `d_x_` during prefill at
// logical prompt token positions `[token_offset, token_offset + num_tokens)`.
// `embeds` is row-major `[total_rows, hidden_size]` FP32, already post-normed
// (matching `MuseGlimmerTextNormedEmbedding`), so rows are copied directly
// after the text embedding RMSNorm with zero extra VRAM allocation.
struct VisualEmbedSpan {
    int token_offset = 0;
    int num_tokens   = 0;
    std::shared_ptr<const std::vector<float>> embeds;
    int row_offset   = 0;
};

// Standalone GPU-resident inference engine for Muse-Glimmer-1.5-30B-GGUF
// (general.architecture = "muse-glimmer": 52 layers, 3:1 SWA-2048 + RoPE / Global NoPE,
// gated attention, per-head Q/K RMSNorm, pre+post RMSNorm, SwiGLU, logit_scale + softcapping).
class MuseGlimmerEngine {
public:
    MuseGlimmerEngine() = default;
    ~MuseGlimmerEngine();

    MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
    MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

    void init(const std::string& model_path, const MuseGlimmerInitOptions& opt = {});
    void release();
    void reset();

    void set_cancel_check(std::function<bool()> fn) { cancel_check_ = std::move(fn); }
    void set_prefill_progress_cb(std::function<void(int64_t)> fn) { prefill_progress_cb_ = std::move(fn); }
    int slot_photon_compressed_end(int slot) const {
        return (slot >= 0 && slot < static_cast<int>(slot_photon_compressed_end_.size()))
                   ? slot_photon_compressed_end_[static_cast<size_t>(slot)]
                   : 0;
    }

    // Rewind or reuse prefix of `history_ids_` up to `new_pos`.
    // Returns true if prefix up to `new_pos` was safely preserved without reset.
    bool try_reuse_prefix(int new_pos);
    bool can_reuse_prefix(int new_pos) const;
    void save_prefill_checkpoint();

    // O(1) lossless rewind within the 16-token speculative slack window.
    void rewind_to(int new_pos) { rewind_slot_to(0, new_pos); }
    void rewind_slot_to(int slot, int new_pos);

    // Prefill `num_tokens` starting at `cur_pos_`.
    // If `h_logits_out != nullptr`, writes the final token's vocab_size FP32 logits to host.
    // Returns greedy argmax token ID of the final token.
    int32_t prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);

    // Prefill with 5-layer tap callback per chunk (for DFlash-2 context KV population).
    int32_t prefill_with_taps(
        const int64_t* h_tokens,
        int num_tokens,
        float* d_taps_buf,
        const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_chunk,
        float* h_logits_out = nullptr);

    // Fast M=chunk BF16 WMMA prefill dumping BOTH 5-layer hidden taps `[5, chunk, H]` and exact
    // per-token Top-64 target logits `[chunk, 64]` (used by offline EAGLE-3 distillation dumper).
    void prefill_with_taps_and_topk64(
        const int64_t* h_tokens,
        int num_tokens,
        float* d_taps_buf,
        const std::function<void(int past_len, int chunk_len, const float* d_taps,
                                 const int32_t* h_topk_ids, const float* h_topk_vals)>& on_chunk);

    // Single-token decode at `cur_pos_`.
    int32_t decode_step(int64_t token_id, float* h_logits_out = nullptr);

    // Speculative verification of `B` tokens (`B <= 32`):
    // Runs one M=B forward pass, writes `B * vocab_size` FP32 logits to `h_logits_all` (if non-null)
    // and/or `B` greedy argmaxes to `h_argmax_all`, and writes 5-layer hidden taps `[5, B, H]` to `d_taps_out`.
    void verify_block(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        float* h_logits_all,
        float* d_taps_out,
        int slot = 0);

    // Graphed verify_block returning exact Top-64 (id, logit) candidates per row (~8 KB D2H).
    void verify_block_topk64(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out = nullptr,
        int slot = 0);

    // Dynamic speculative tree verification support (B=16..32, any solo slot).
    void set_tree_mode(bool enabled);
    void set_dynamic_tree(const uint32_t* masks, const int32_t* depths, int n_nodes);
    bool tree_mode() const { return tree_mode_; }
    bool supports_verify_b32() const {
        return !is_exl3_ && !layers_.empty() &&
               (layers_[0].wq.is_q4k_t16 || layers_[0].wq.is_q3_u16) &&
               (layers_[0].wgate.is_q4k_t16 || layers_[0].wgate.is_q3_u16) &&
               (layers_[0].wk.is_q4k_t16 || layers_[0].wk.is_q3_u16) &&
               (layers_[0].wv.is_q4k_t16 || layers_[0].wv.is_q3_u16) &&
               (layers_[0].wo.is_q4k_t16 || layers_[0].wo.is_q3_u16) &&
               (layers_[0].ffn_gate.is_q4k_t16 || layers_[0].ffn_gate.is_q3_u16 || layers_[0].ffn_gate.is_q2_u16) &&
               (layers_[0].ffn_up.is_q4k_t16 || layers_[0].ffn_up.is_q3_u16 || layers_[0].ffn_up.is_q2_u16) &&
               (layers_[0].ffn_down.is_q4k_t16 || layers_[0].ffn_down.is_q3_u16 || layers_[0].ffn_down.is_q2_u16) &&
               w_output_.is_q4k_t16;
    }
    void commit_tree_slots(
        int base_pos, const int* slots, int k_acc,
        const int64_t* accepted_tokens, float* d_taps, int taps_stride,
        int slot = 0);

    // Multi-slot continuous-batching API (`max_batch_slots_ > 1`).
    int max_batch_slots() const { return max_batch_slots_; }
    int dense_chunk() const { return dense_chunk_; }
    int slot_pos(int slot) const { return (slot >= 0 && slot < max_batch_slots_) ? slot_pos_[size_t(slot)] : 0; }
    int num_global_pages() const { return num_global_pages_; }
    int free_global_pages() const { return static_cast<int>(free_global_pages_.size()); }
    int total_kv_capacity_tokens() const;
    int used_kv_tokens() const;
    int estimate_prefill_kv_tokens(int num_tokens) const;
    bool can_allocate_tokens(int total_tokens) const;
    void reset_slot(int slot);
    int32_t prefill_slot(int slot, const int64_t* h_tokens, int num_tokens, float* h_logits_out = nullptr,
                         const int64_t* query_tail = nullptr, int query_tail_len = 0);
    void set_slot_pinned_exact_ranges(int slot, std::vector<std::pair<int, int>> ranges) {
        if (slot >= 0 && slot < static_cast<int>(slot_pinned_exact_ranges_.size())) {
            slot_pinned_exact_ranges_[static_cast<size_t>(slot)] = std::move(ranges);
        }
    }
    void add_slot_pinned_exact_ranges(int slot, const std::vector<std::pair<int, int>>& ranges) {
        if (slot >= 0 && slot < static_cast<int>(slot_pinned_exact_ranges_.size()) && !ranges.empty()) {
            auto& dst = slot_pinned_exact_ranges_[static_cast<size_t>(slot)];
            dst.insert(dst.end(), ranges.begin(), ranges.end());
        }
    }
    hf::WholeSymbolBloom& slot_bloom_spill(int slot) {
        return slot_bloom_spill_[static_cast<size_t>(slot)];
    }
    const hf::WholeSymbolBloom& slot_bloom_spill(int slot) const {
        return slot_bloom_spill_[static_cast<size_t>(slot)];
    }
    bool slot_has_compressed_spans(int slot) const {
        return slot >= 0 && slot < static_cast<int>(slot_bloom_spill_.size()) &&
               slot_bloom_spill_[static_cast<size_t>(slot)].has_evictions();
    }
    void set_slot_visual_spans(int slot, std::vector<VisualEmbedSpan> spans) {
        if (slot >= 0 && slot < static_cast<int>(slot_visual_spans_.size())) {
            slot_visual_spans_[static_cast<size_t>(slot)] = std::move(spans);
        }
    }
    void clear_slot_visual_spans(int slot) {
        if (slot >= 0 && slot < static_cast<int>(slot_visual_spans_.size())) {
            slot_visual_spans_[static_cast<size_t>(slot)].clear();
        }
    }
    bool slot_has_visual_spans(int slot) const {
        return slot >= 0 && slot < static_cast<int>(slot_visual_spans_.size()) &&
               !slot_visual_spans_[static_cast<size_t>(slot)].empty();
    }
    int32_t prefill_slot_chunk(
        int slot, const int64_t* h_tokens, int chunk_len, bool is_last,
        float* h_logits_out = nullptr,
        float* d_taps_out = nullptr,
        const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_subchunk = nullptr);
    void save_slot_prefill_checkpoint(int slot);
    int slot_swa_ckpt_raw_pos(int slot) const;
    bool can_reuse_prefix_slot(int slot, int new_pos) const;
    bool can_fork_prefix_from_slot(int src_slot, int shared_tokens) const;
    bool fork_prefix_from_slot(int dst_slot, int src_slot, int shared_tokens);
    uint64_t cow_shared_pages_count() const;
    void batched_decode_step(
        const int* h_slots,
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_out,
        float* h_logits_out = nullptr,
        float* d_taps_out = nullptr);
    // Graphed batched decode returning exact Top-64 (id, logit) candidates per slot (~4 KiB D2H at B=8).
    void batched_decode_step_topk64(
        const int* h_slots,
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_out,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out = nullptr);
    // Graphed multi-token speculative verification across multiple slots (1 <= M <= 16).
    // Does not advance slot_pos_ or slot_history_; caller commits accepted tokens via commit_slot_tokens().
    void batched_verify_step(
        const int* h_slots,
        const int* h_pos,
        const int64_t* h_tokens,
        int M,
        int32_t* h_argmax_out,
        int32_t* h_topk_ids = nullptr,
        float* h_topk_vals = nullptr,
        float* d_taps_out = nullptr);
    void commit_slot_tokens(int slot, const int64_t* tokens, int count);

    const void* embed_ptr() const { return w_embd_.ptr; }
    const float* out_norm_ptr() const { return w_out_norm_; }
    const float* hidden_buffer() const { return d_x_; }
    uint32_t embed_type() const { return w_embd_.type; }
    bool embed_is_q4k_t16() const { return w_embd_.is_q4k_t16; }
    bool embed_is_q4k_t16_kmaj() const { return w_embd_.is_q4k_t16_kmaj; }
    bool embed_is_q4k_uniform() const { return w_embd_.is_q4k_uniform; }
    const void* output_ptr() const { return w_output_.ptr; }
    uint32_t output_type() const { return w_output_.type; }
    bool output_is_q4k_t16() const { return w_output_.is_q4k_t16; }
    bool output_is_q4k_t16_kmaj() const { return w_output_.is_q4k_t16_kmaj; }
    bool output_is_q4k_uniform() const { return w_output_.is_q4k_uniform; }
    bool output_is_iq_t32() const { return w_output_.is_iq_t32; }
    cudaStream_t stream() const { return stream_; }
    cublasHandle_t cublas() const { return cublas_; }

    bool is_initialized() const { return initialized_; }
    bool is_exl3() const { return is_exl3_; }
    bool fixed_frame_enabled() const { return fixed_frame_global_; }
    const hf::fixed_frame::FixedFrameConfig& fixed_frame_config() const { return fixed_frame_cfg_; }
    int64_t slot_logical_pos(int slot = 0) const {
        return (slot >= 0 && slot < static_cast<int>(slot_logical_pos_.size()))
                   ? slot_logical_pos_[static_cast<size_t>(slot)]
                   : static_cast<int64_t>(slot_pos(slot));
    }
    void compact_fixed_frame_slot(int slot, int min_free_needed = 1);
    void rehydrate_fixed_frame_recalled(int slot, const int64_t* h_tokens, int count,
                                        int recalled_offset = 0, bool mask_unused_tail = true);
    void rebind_compacted_prefix_history(int slot, const int64_t* new_prefix, size_t new_len);
    bool use_kvarn_global() const { return use_kvarn_global_; }
    int logits_stride() const { return (w_output_.rows > cfg_.vocab_size) ? w_output_.rows : cfg_.vocab_size; }
    void output_exl3_logits_to(const float* d_x_norm, float* d_logits_out, int B, cudaStream_t stream = nullptr);
    void output_exl3_logits_f16_to(const float* d_x_norm, __half* d_logits_out, int B, cudaStream_t stream = nullptr);
    const MuseGlimmerConfig& config() const { return cfg_; }
    const GgufLoader& gguf() const { return gguf_; }
    int device_id() const { return device_id_; }
    int cur_pos() const { return cur_pos_; }
    int max_seq_len() const { return max_seq_len_; }
    bool photon_enabled() const { return enable_photon_; }
    bool kv_cache_int8() const { return kv_int8_; }
    hf::kvarn::KVarNMode kvarn_mode() const { return kvarn_mode_; }
    int last_prefill_compressed_from() const { return last_prefill_compressed_from_; }
    int swa_ckpt_raw_pos() const { return swa_ckpt_raw_pos_; }
    int swa_slack() const {
        const int sw = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048;
        return std::max(32, swa_cap_ - sw);
    }
    int swa_ckpt_slack() const {
        return std::min(swa_slack(), kSwaRingSlack);
    }
    int swa_ckpt_keep_tokens() const {
        const int sw = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048;
        return std::min(swa_cap_, sw + swa_ckpt_slack());
    }
    int lora_rank() const { return lora_rank_; }
    int photon_min_tokens() const { return photon_min_tokens_; }
    bool will_photon_compress(const int64_t* h_tokens, int num_tokens) const;
    bool try_reuse_prefix_slot(int slot, int new_pos);
    bool save_session(const std::string& path) const;
    bool load_session(const std::string& path);

    // Host-RAM LRU prefix snapshot cache + L3 NVMe disk spill (protects long conversations across side prompts and restarts).
    size_t host_prefix_budget_bytes() const { return host_prefix_budget_bytes_; }
    size_t host_prefix_cache_bytes() const { return host_prefix_used_bytes_.load(std::memory_order_relaxed); }
    size_t host_prefix_cache_count() const { return host_prefix_count_.load(std::memory_order_relaxed); }
    size_t disk_spill_budget_bytes() const { return disk_spill_budget_bytes_; }
    size_t disk_spill_used_bytes() const { return disk_spill_used_bytes_.load(std::memory_order_relaxed); }
    size_t disk_spill_count() const { return disk_spill_count_.load(std::memory_order_relaxed); }
    int disk_spill_min_tokens() const { return disk_spill_min_tokens_; }
    void clear_host_prefix_cache();
    int flush_active_slots_to_disk_spill(
        const std::function<bool(int slot, std::vector<uint8_t>& df2_kv, int& df2_pos,
                                 std::vector<uint8_t>& df2_ckpt_kv, int& df2_ckpt_pos)>& export_df2 = nullptr);
    bool stash_slot_prefix(
        int slot,
        const std::vector<uint8_t>* df2_kv = nullptr, int df2_pos = 0,
        const std::vector<uint8_t>* df2_ckpt_kv = nullptr, int df2_ckpt_pos = 0,
        uint64_t protect_snap_id = 0);
    bool stash_active_prefix(
        const std::vector<uint8_t>* df2_kv = nullptr, int df2_pos = 0,
        const std::vector<uint8_t>* df2_ckpt_kv = nullptr, int df2_ckpt_pos = 0,
        uint64_t protect_snap_id = 0) {
        return stash_slot_prefix(0, df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos, protect_snap_id);
    }
    bool find_best_host_prefix(
        const std::vector<int64_t>& prompt_ids, size_t min_lcp,
        uint64_t& out_snap_id, size_t& out_raw_lcp) const;
    bool restore_host_prefix_to_slot(
        int slot, uint64_t snap_id,
        std::vector<uint8_t>* out_df2_kv = nullptr, int* out_df2_pos = nullptr,
        std::vector<uint8_t>* out_df2_ckpt_kv = nullptr, int* out_df2_ckpt_pos = nullptr);
    bool restore_host_prefix(
        uint64_t snap_id,
        std::vector<uint8_t>* out_df2_kv = nullptr, int* out_df2_pos = nullptr,
        std::vector<uint8_t>* out_df2_ckpt_kv = nullptr, int* out_df2_ckpt_pos = nullptr) {
        return restore_host_prefix_to_slot(0, snap_id, out_df2_kv, out_df2_pos, out_df2_ckpt_kv, out_df2_ckpt_pos);
    }

    const std::vector<int64_t>& history_ids() const { return history_ids_; }
    const std::vector<int64_t>& slot_history(int slot) const { return slot_history_[size_t(slot)]; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr     = nullptr;
        uint32_t type = 0;
        int rows      = 0;
        int cols      = 0;
        Exl3Linear exl3{};
        bool is_exl3  = false;
        bool is_q4k_t16 = false;
        bool is_q4k_t16_kmaj = false;
        bool is_q4k_uniform = false;
        bool is_q3_u16  = false;
        bool is_q2_u16  = false;
        bool is_wht128  = false;
        bool is_iq_t32  = false;
    };

    struct LoraProj {
        float* A    = nullptr; // [rank, in_dim]
        float* B    = nullptr; // [out_dim, rank]
        int rank    = 0;
        float scale = 0.0f;
    };

    struct LayerWeights {
        bool is_swa   = true;
        int cache_ord = 0;

        float* attn_norm      = nullptr;
        float* post_attn_norm = nullptr;
        float* ffn_norm       = nullptr;
        float* post_ffw_norm  = nullptr;
        float* q_norm         = nullptr;
        float* k_norm         = nullptr;

        QuantWeight wq, wk, wv, wgate, wo;
        QuantWeight ffn_gate, ffn_up, ffn_down;
        LoraProj lora_q, lora_k, lora_v, lora_o, lora_gate, lora_up, lora_down;
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32_required(const std::string& name, size_t expected_elems);
    void linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M);
    void linear_bf16_in(const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M);
    void output_logits_f32(const float* d_x_norm, int B);
    void ensure_slot_pages(int slot_id, int needed_tokens);
    void run_layer_range(int l_begin, int l_end, int M, int past_len);
    void forward_layer_impl(int l, int M, int past_len, int slot_id, bool is_batched,
                            const int32_t* d_past_len, bool allow_splitk, bool ensure_pages,
                            bool do_prof = false,
                            cudaEvent_t ev0 = nullptr, cudaEvent_t ev1 = nullptr,
                            cudaEvent_t ev2 = nullptr, cudaEvent_t ev3 = nullptr,
                            cudaEvent_t ev4 = nullptr, cudaEvent_t ev5 = nullptr,
                            double* prof_qkv = nullptr, double* prof_attn = nullptr,
                            double* prof_wo = nullptr, double* prof_ffn_gu = nullptr,
                            double* prof_ffn_dn = nullptr,
                            bool* pre_i8_ready = nullptr, bool* pre_bf16_ready = nullptr,
                            int swa_past_len = -1, const int32_t* d_swa_past_len = nullptr);
    int32_t forward_chunk(const int64_t* h_tokens, int M, bool compute_logits, float* h_logits_out,
                          float* d_taps_out = nullptr, const int* tap_layers = nullptr, int num_taps = 0,
                          int slot_id = 0, const int* batch_slots = nullptr,
                          const int32_t* d_past_len = nullptr);
    void forward_photon_chunk(const int64_t* h_tokens, int M_out, int C, int slot_id = 0);

    GgufLoader gguf_;
    MuseGlimmerConfig cfg_;
    StaticGpuArena arena_;
    cudaStream_t stream_  = nullptr;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t fork_ev_  = nullptr;
    cudaEvent_t join_ev_  = nullptr;
    cublasHandle_t cublas_ = nullptr;
    int device_id_        = 0;
    bool initialized_     = false;
    bool is_exl3_         = false;
    bool rope_neox_       = true;
    bool kv_int8_         = false;
    bool use_kvarn_global_ = false;
    bool fixed_frame_global_ = false;
    hf::fixed_frame::FixedFrameConfig fixed_frame_cfg_ = hf::fixed_frame::FixedFrameConfig::muse_glimmer_default();
    float* d_ff_gist_mass_ = nullptr; // [max_batch_slots, n_glob, num_kv_heads, gist_cap]
    std::vector<int64_t> slot_logical_pos_;
    std::vector<int64_t> slot_swa_pos_;
    int last_prefill_compressed_from_ = -1;
    hf::kvarn::KVarNMode kvarn_mode_ = hf::kvarn::KVarNMode::OFF;
    hf::kvarn::KVarNTileLayout kvarn_layout_{};

    QuantWeight w_embd_;
    QuantWeight w_output_;
    float* w_out_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    int max_seq_len_ = 32768;
    int max_chunk_   = 256;
    int dense_chunk_ = 256;
    static constexpr int kSwaRingSlack = 512;
    int swa_cap_     = 2048 + kSwaRingSlack;
    int max_batch_slots_ = 1;
    int num_global_pages_ = 0;
    int max_pages_per_slot_ = 0;
    std::vector<int> slot_pos_;
    std::vector<std::vector<int64_t>> slot_history_;
    std::vector<int32_t> free_global_pages_;
    std::vector<std::vector<int32_t>> slot_page_tables_;
    int32_t* d_global_page_table_ = nullptr;
    int32_t* d_batch_slots_ = nullptr;
    int32_t* d_batch_pos_   = nullptr;
    int32_t* d_swa_batch_pos_ = nullptr;

    // KV caches: SWA layers use a ring of `swa_cap_`, global layers use `max_seq_len_`.
    __half* d_swa_k_cache_       = nullptr;
    __half* d_swa_v_cache_       = nullptr;
    __half* d_global_k_cache_    = nullptr;
    __half* d_global_v_cache_    = nullptr;
    int8_t* d_swa_k_cache_i8_    = nullptr;
    int8_t* d_swa_v_cache_i8_    = nullptr;
    int8_t* d_global_k_cache_i8_ = nullptr;
    int8_t* d_global_v_cache_i8_ = nullptr;
    float* d_swa_k_scale_        = nullptr;
    float* d_swa_v_scale_        = nullptr;
    float* d_global_k_scale_     = nullptr;
    float* d_global_v_scale_     = nullptr;

    uint8_t* d_global_kvarn_tiles_ = nullptr;
    __half* d_global_kvarn_tail_k_ = nullptr;
    __half* d_global_kvarn_tail_v_ = nullptr;
    __half* d_kvarn_kv_f16_        = nullptr;
    float* d_kvarn_rot_scratch_    = nullptr;
    int dosa_topk_                 = 0;
    bool dosa_wavefront_           = true;
    float dosa_wavefront_tau_      = 0.65f;
    bool dosa_adaptive_k_          = true;
    int dosa_min_k_                = 48;
    bool dosa_far_field_           = true;
    __half* d_global_kvarn_page_keys_ = nullptr;
    __half* d_global_kvarn_page_vals_ = nullptr;
    int32_t* d_dosa_page_table_       = nullptr;
    float* d_dosa_scores_             = nullptr;
    uint8_t* d_dosa_coh_              = nullptr;
    float* d_dosa_q_fold_             = nullptr;
    int32_t* d_dosa_eff_past_len_     = nullptr;
    float* d_dosa_ff_k_               = nullptr;
    float* d_dosa_ff_v_               = nullptr;
    float* d_dosa_ff_bias_            = nullptr;

    // Fixed-Frame FP16 global sparse page-key centroids & active page table
    int ff_topk_                      = 0;
    __half* d_ff_page_keys_           = nullptr; // [num_global_layers, num_global_pages_, HKV, 128]
    int32_t* d_ff_active_pt_          = nullptr; // [max_pages_per_slot_]
    int32_t* d_ff_eff_past_           = nullptr; // [1]
    uint8_t* d_ffn_active_mask_       = nullptr; // [FF / 128] dynamic 128-ch skip mask for ffn_down
    float ffn_skip_ratio_             = 0.0f;    // opt-in NEFON_FFN_SKIP_RATIO (e.g. 0.15)
    void refresh_ff_page_keys(int slot, int start_page, int end_page);

    // Scratch buffers
    void verify_block_impl(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        float* h_logits_all,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out,
        int slot = 0);

    int32_t* d_tok_ids_     = nullptr;
    int32_t* d_argmax_      = nullptr;
    int32_t* d_topk_ids_    = nullptr;
    float* d_topk_vals_     = nullptr;
    int32_t* d_cur_pos_     = nullptr;
    int32_t* d_swa_cur_pos_ = nullptr;
    uint32_t* d_tree_mask_  = nullptr;
    int32_t* d_tree_depth_  = nullptr;
    int32_t* d_tree_slots_  = nullptr;
    float* d_attn_partial_  = nullptr;
    float* d_x_             = nullptr;
    float* d_x_norm_      = nullptr;
    float* d_res_         = nullptr;
    float* d_q_           = nullptr;
    float* d_gate_        = nullptr;
    float* d_attn_out_    = nullptr;
    float* d_k_           = nullptr;
    float* d_v_           = nullptr;
    float* d_ffn_gate_    = nullptr;
    float* d_ffn_up_      = nullptr;
    float* d_logits_      = nullptr;

    size_t w_bf16_elems_        = 0;
    __nv_bfloat16* d_x_bf16_    = nullptr;
    __nv_bfloat16* d_y_bf16_    = nullptr;
    __nv_bfloat16* d_w_bf16_    = nullptr;
    __half* d_exl3_x_f16_       = nullptr;
    void*   d_exl3_scratch_     = nullptr;
    int8_t* d_x_i8_             = nullptr;
    int8_t* d_y_i8_             = nullptr;
    float* d_x_scale_           = nullptr;
    float* d_x_sum_             = nullptr;
    float* d_y_scale_           = nullptr;
    float* d_y_sum_             = nullptr;
    int lora_rank_              = 0;
    float* d_lora_tmp_          = nullptr;

    int cur_pos_ = 0;
    bool suppress_history_ = false;
    std::vector<int64_t> history_ids_;
    struct SwaCheckpoint {
        int pos = 0;
        int raw_pos = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr int kMaxSwaCheckpoints = 8;
    std::vector<SwaCheckpoint> swa_ckpts_;
    std::vector<SwaCheckpoint> slot_swa_ckpt_;
    int swa_ckpt_pos_ = 0;
    int swa_ckpt_raw_pos_ = 0;
    std::vector<uint8_t> swa_ckpt_buf_;
    void swa_slot_copy(int slot, bool to_host, std::vector<uint8_t>& buf);
    void swa_slot_copy_window(int slot, int pos, bool to_host, std::vector<uint8_t>& buf);
    void swa_slot_copy_d2d(int dst_slot, int src_slot);
    void swa_slot0_copy(bool to_host, std::vector<uint8_t>& buf) { swa_slot_copy(0, to_host, buf); }
    std::vector<int> global_page_refcnt_;
    void release_global_page(int32_t pid);
    int cur_batch_slots_[32] = {};
    int cur_batch_pos_[32] = {};
    const int32_t* cur_slot_pt_ptrs_[32] = {};

    struct HostPrefixSnapshot {
        uint64_t id = 0;
        uint64_t last_use_seq = 0;
        int cur_pos = 0;
        int last_prefill_compressed_from = -1;
        int swa_ckpt_pos = 0;
        int swa_ckpt_raw_pos = 0;
        int n_pages = 0;
        int df2_pos = 0;
        int df2_ckpt_pos = 0;
        bool on_disk_only = false;
        bool disk_pending = false;
        std::string disk_path;
        uint64_t disk_bytes = 0;
        std::vector<int64_t> history_ids;
        hf::WholeSymbolBloom bloom_spill;
        // Immutable payload shared zero-copy with the async NVMe spill writer thread.
        std::shared_ptr<DiskSpillPayload> payload;

        size_t approx_bytes() const {
            size_t b = history_ids.size() * sizeof(int64_t);
            if (!on_disk_only && payload) {
                b += payload->swa_kv.size() + payload->swa_ckpt_kv.size() +
                     payload->global_kv.size() + payload->global_tail.size() +
                     payload->page_keys.size() + payload->page_vals.size() +
                     payload->df2_kv.size() +
                     payload->df2_ckpt_kv.size();
            }
            return b;
        }
        void drop_ram_payload() {
            payload.reset();
            on_disk_only = true;
        }
    };
    size_t host_prefix_budget_bytes_ = 0;
    std::atomic<size_t> host_prefix_used_bytes_{0};
    std::atomic<size_t> host_prefix_count_{0};
    std::string disk_spill_dir_;
    size_t disk_spill_budget_bytes_ = 0;
    int disk_spill_min_tokens_ = 4096;
    bool disk_spill_swa_i8_ = true;
    bool disk_spill_async_ = true;
    std::atomic<size_t> disk_spill_used_bytes_{0};
    std::atomic<size_t> disk_spill_count_{0};
    DiskSpillConfig disk_spill_cfg_{};
    struct DiskSpillWriteJob {
        uint64_t snap_id = 0;
        std::string dir;
        DiskSpillConfig cfg{};
        std::shared_ptr<const DiskSpillPayload> payload;
        bool compress_swa_i8 = true;
    };
    struct DiskSpillWriteResult {
        uint64_t snap_id = 0;
        std::string path;
        uint64_t bytes = 0;
        bool ok = false;
    };
    std::mutex disk_spill_mu_;
    std::condition_variable disk_spill_cv_;
    std::deque<DiskSpillWriteJob> disk_spill_queue_;
    std::vector<DiskSpillWriteResult> disk_spill_done_;
    size_t disk_spill_inflight_ = 0;
    bool disk_spill_stop_ = false;
    std::thread disk_spill_thread_;
    uint64_t host_prefix_next_id_ = 1;
    uint64_t host_prefix_use_seq_ = 0;
    std::vector<HostPrefixSnapshot> host_prefix_cache_;
    void init_disk_spill(const std::string& model_path, const MuseGlimmerInitOptions& opt);
    void stop_disk_spill_worker();
    void disk_spill_worker_loop();
    void drain_disk_spill_completions();
    void flush_disk_spill_writer();
    bool persist_snapshot_to_disk(HostPrefixSnapshot& snap, uint64_t protect_snap_id, bool sync_write = false);
    void unlink_snapshot_disk_file(HostPrefixSnapshot& snap);
    void enforce_disk_spill_budget(size_t incoming_bytes, uint64_t protect_snap_id);
    void update_host_prefix_metrics();
    uint8_t* h_dma_bounce_ = nullptr;
    size_t dma_bounce_bytes_ = 0;
    struct PinnedVerifyStage {
        int32_t tok_ids[32];
        int32_t cur_pos;
        int32_t swa_cur_pos;
        uint32_t tree_mask[32];
        int32_t tree_depth[32];
        int32_t tree_slots[32];
        int32_t argmax[32];
        int32_t topk_ids[32 * 64];
        float   topk_vals[32 * 64];
    };
    PinnedVerifyStage* h_pinned_verify_ = nullptr;
    void dma_transfer_paged(
        uint8_t* pool_base, uint8_t* host_buf,
        const int32_t* d_page_ids, int n_layers, int n_pages,
        size_t layer_stride_bytes, size_t elem_bytes, bool to_host);
    void dma_transfer_strided(
        uint8_t* pool_base, uint8_t* host_buf,
        int n_slices, size_t slice_stride_bytes, size_t slice_offset_bytes,
        size_t elem_bytes, bool to_host);

    std::function<bool()> cancel_check_;
    std::function<void(int64_t)> prefill_progress_cb_;

    bool use_m1_graph_ = true;
    cudaGraphExec_t m1_graph_argmax_ = nullptr;
    cudaGraphExec_t m1_graph_logits_ = nullptr;
    // Bucketed verify graphs: [0] for B <= 8, [1] for 9 <= B <= 16, [2] for 17 <= B <= 32.
    cudaGraphExec_t verify_graph_[3]      = {};
    cudaGraphExec_t verify_topk_graph_[3] = {};
    float* verify_graph_taps_[3]          = {};
    int verify_graph_b_[3]                = {};
    int verify_graph_slot_[3]             = {-1, -1, -1};
    float* verify_topk_taps_[3]           = {};
    int verify_topk_b_[3]                 = {};
    int verify_topk_slot_[3]              = {-1, -1, -1};
    cudaGraphExec_t verify_tree_graph_[3]      = {};
    cudaGraphExec_t verify_topk_tree_graph_[3] = {};
    float* verify_tree_graph_taps_[3]          = {};
    int verify_tree_graph_b_[3]                = {};
    int verify_tree_graph_slot_[3]             = {-1, -1, -1};
    float* verify_topk_tree_taps_[3]           = {};
    int verify_topk_tree_b_[3]                 = {};
    int verify_topk_tree_slot_[3]              = {-1, -1, -1};
    bool tree_mode_                         = false;
    bool verify_tree_active_                = false;
    bool tree_tables_uploaded_              = false;
    void batched_decode_step_impl(
        const int* h_slots,
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_out,
        float* h_logits_out,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out);

    cudaGraphExec_t batched_graphs_[17] = {};
    cudaGraphExec_t batched_graphs_topk_[17] = {};
    float* batched_graph_taps_[17] = {};
    float* batched_graph_topk_taps_[17] = {};

    bool enable_photon_     = false;
    bool enable_photon_dsa_ = false;
    int photon_compress_    = 0;
    int photon_min_tokens_  = 4096;
    int photon_head_tokens_ = 512;
    int photon_tail_tokens_ = 512;
    std::vector<int> slot_photon_l02_pos_;
    std::vector<int> slot_photon_compressed_end_;
    int visual_raw_base_override_ = -1;
    std::vector<std::vector<std::pair<int, int>>> slot_pinned_exact_ranges_;
    std::vector<hf::WholeSymbolBloom> slot_bloom_spill_;
    std::vector<std::vector<VisualEmbedSpan>> slot_visual_spans_;
    float* d_global_kv_logit_bias_ = nullptr; // [global_bias_cap_] bounded log-mass bias for compressed/merged global KV
    size_t global_bias_cap_ = 0;
    std::vector<uint8_t> slot_has_photon_bias_;
};

} // namespace muse_glimmer
} // namespace hf
