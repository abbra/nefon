#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"
#include "muse_glimmer_engine.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace muse_glimmer {

// 5-layer 2.8B DFlash-2 block-diffusion speculative drafter for Muse-Glimmer-1.5-30B
// (loads dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf).
// Supports multi-slot per-stream KV rings (up to 8 slots by default) and single-pass
// batched drafting across concurrent active slots.
class MuseGlimmerDFlash2 {
public:
    MuseGlimmerDFlash2() = default;
    ~MuseGlimmerDFlash2();

    MuseGlimmerDFlash2(const MuseGlimmerDFlash2&) = delete;
    MuseGlimmerDFlash2& operator=(const MuseGlimmerDFlash2&) = delete;

    void init(const std::string& gguf_path, MuseGlimmerEngine& target_engine);
    void release();
    void reset();
    void reset_slot(int slot);
    void save_checkpoint(int pos) { save_checkpoint_slot(0, pos); }
    void save_checkpoint_slot(int slot, int pos);
    bool restore_checkpoint(int pos) { return restore_checkpoint_slot(0, pos); }
    bool restore_checkpoint_slot(int slot, int pos);
    bool copy_slot_kv(int dst_slot, int src_slot, int pos);
    bool export_kv_snapshot(
        std::vector<uint8_t>& out_kv, int& out_pos,
        std::vector<uint8_t>& out_ckpt_kv, int& out_ckpt_pos) const {
        return export_kv_snapshot_slot(0, out_kv, out_pos, out_ckpt_kv, out_ckpt_pos);
    }
    bool export_kv_snapshot_slot(
        int slot,
        std::vector<uint8_t>& out_kv, int& out_pos,
        std::vector<uint8_t>& out_ckpt_kv, int& out_ckpt_pos) const;
    bool import_kv_snapshot(
        const std::vector<uint8_t>& kv, int pos,
        const std::vector<uint8_t>* ckpt_kv = nullptr, int ckpt_pos = 0) {
        return import_kv_snapshot_slot(0, kv, pos, ckpt_kv, ckpt_pos);
    }
    bool import_kv_snapshot_slot(
        int slot,
        const std::vector<uint8_t>& kv, int pos,
        const std::vector<uint8_t>* ckpt_kv = nullptr, int ckpt_pos = 0);

    // Update DFlash2's context KV cache for `slot` with `M_acc` newly accepted tokens whose
    // 5-layer target taps `[5, taps_stride, H]` reside in `d_taps` starting at `tap_row_offset`.
    void accept_context(int past_len, int M_acc, const float* d_taps, int taps_stride = -1) {
        accept_context_slot(0, past_len, M_acc, d_taps, taps_stride, 0);
    }
    void accept_context_slot(int slot, int past_len, int M_acc, const float* d_taps, int taps_stride = -1, int tap_row_offset = 0);

    // Update multiple slots' context KV rings in a single batched `w_fc_ + wk/wv` pass.
    // `h_slots[i]`, `h_pos[i]`, `h_tap_rows[i]` specify the slot, KV position, and source row
    // in `d_taps` `[5, taps_stride, H]` for each of `total_acc` accepted tokens.
    void accept_context_batched(
        const int* h_slots,
        const int* h_pos,
        const int* h_tap_rows,
        int total_acc,
        const float* d_taps,
        int taps_stride);

    // Draft `block_size_ - 1` (15) tokens after `anchor_tok` at `past_len` on `slot`.
    // Writes `[anchor_tok, d1, ..., d15]` into `out_block` (`block_size_` elements).
    // If `mtp1_override >= 0`, `out_block[1]` is overridden with `mtp1_override`.
    // If `out_top2_04 != nullptr`, writes 10 elements: (top1, top2) for draft rows 0..4.
    void draft_block(int64_t anchor_tok, int past_len, int64_t* out_block, int64_t mtp1_override = -1, int64_t* out_top2_04 = nullptr) {
        draft_block_slot(0, anchor_tok, past_len, out_block, mtp1_override, out_top2_04);
    }
    void draft_block_slot(int slot, int64_t anchor_tok, int past_len, int64_t* out_block, int64_t mtp1_override = -1, int64_t* out_top2_04 = nullptr);

    // Draft and export the conditioned 15 x 16 x 16 bigram selector lattice for `slot`
    // (requires `has_selector()`). Writes `out_ids[15 * 16]` (top-16 candidate IDs per row)
    // and `out_scores[15 * 16 * 16]` (conditioned scores for every prev->cand transition).
    // Also populates `out_block` (`block_size_` elements) with the greedy selector chain.
    bool draft_lattice_slot(
        int slot, int64_t anchor_tok, int past_len,
        int32_t* out_ids, float* out_scores,
        int64_t* out_block = nullptr);

    // Draft two concrete-prefix conditioned branches (`[anchor, c0, mask*6]` and `[anchor, c1, mask*6]`)
    // for the same slot in a single M=16 graph-captured pass, outputting 6 conditioned continuation tokens
    // per branch into `out_b0_6[0..5]` and `out_b1_6[0..5]`.
    bool draft_dual_root_slot(
        int slot, int64_t anchor_tok, int64_t c0, int64_t c1, int past_len,
        int64_t* out_b0_6, int64_t* out_b1_6);

    // Draft `K_per_slot - 1` tokens for each of `B_slots` distinct slots in a single
    // batched pass (`B_slots * K_per_slot <= block_size_`, `K_per_slot >= 2`).
    // `out_blocks` has `B_slots * K_per_slot` elements: slot i receives
    // `[h_anchors[i], d_{i,1}, ..., d_{i,K_per_slot-1}]` at `out_blocks + i * K_per_slot`.
    void draft_batched(
        const int* h_slots,
        const int64_t* h_anchors,
        const int* h_past_lens,
        int B_slots,
        int K_per_slot,
        int64_t* out_blocks);

    // Dynamically refresh the tail 4,096 session-hot rows of the FR-Spec draft lm_head
    // (when active) with high-frequency out-of-static tokens from the current prompt/session.
    // Zero extra VRAM, zero CUDA/HIP graph invalidation, and 100% lossless on target verify.
    void update_session_hot_tokens(const int64_t* ids, size_t n);

    bool is_initialized() const { return initialized_; }
    bool has_selector() const { return has_selector_; }
    int block_size() const { return block_size_; }
    int max_slots() const { return max_slots_; }
    int swa_window() const { return swa_window_; }
    float* taps_buffer() const { return d_taps_buf_; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr     = nullptr;
        uint32_t type = 0;
        int rows      = 0;
        int cols      = 0;
        bool is_q4k_t16 = false;
        bool is_q4k_t16_kmaj = false;
        bool is_q4k_uniform = false;
        bool is_q3_u16 = false;
        bool is_q2_u16 = false;
        bool is_iq_t32 = false;
        bool is_i8_t16 = false;
        float* i8_row_scale = nullptr;
    };

    struct LayerWeights {
        float* attn_norm      = nullptr;
        float* ffn_norm       = nullptr;
        float* q_norm         = nullptr;
        float* k_norm         = nullptr;
        float* attn_conv_base = nullptr; // [4, H]
        float* ffn_conv_base  = nullptr; // [4, H]
        QuantWeight attn_conv_proj;
        QuantWeight ffn_conv_proj;
        QuantWeight wq, wk, wv, wo;
        QuantWeight ffn_gate, ffn_up, ffn_down;
        __half* k_cache = nullptr;       // [max_slots_, RING_CAP, HKV, D]
        __half* v_cache = nullptr;       // [max_slots_, RING_CAP, HKV, D]
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32(const std::string& name, size_t expected_elems);
    void linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K);
    void linear_bf16_in(const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M, int N, int K, __nv_bfloat16* y_bf16_scratch = nullptr);
    void run_draft_layers(int B_slots, int K_per_slot, int total_B, int past_len_hint, bool use_graph, bool compute_top2, bool lattice_only = false, bool dual_root = false);

    GgufLoader gguf_;
    StaticGpuArena arena_;
    MuseGlimmerEngine* target_ = nullptr;
    bool initialized_ = false;

    int max_slots_   = 1;
    size_t slot_kv_stride_ = 0;
    int num_layers_  = 5;
    int block_size_  = 16;
    int hidden_size_ = 6656;
    int ff_size_     = 19968;
    int n_q_heads_   = 32;
    int n_kv_heads_  = 8;
    int head_dim_    = 128;
    int conv_group_  = 16;
    int swa_window_  = 2048;
    int ring_cap_    = 2080;
    int attn_split_k_ = 12;
    float rope_theta_ = 500000.0f;
    float rms_eps_    = 1e-5f;
    int64_t mask_id_  = 201818;
    struct Df2Checkpoint {
        int pos = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr int kMaxDf2Checkpoints = 8;
    std::vector<int> slot_ctx_pos_;
    std::vector<std::vector<Df2Checkpoint>> slot_ckpts_;

    QuantWeight w_fc_;
    float* w_enc_norm_ = nullptr;
    float* w_out_norm_ = nullptr;
    bool has_selector_ = false;
    int selector_dim_  = 256;
    QuantWeight w_sel_hidden_;       // [256, H]
    QuantWeight w_sel_predecessor_;  // [V, 256] (BF16 or Q4_K)
    QuantWeight w_sel_successor_;    // [V, 256] (BF16 or Q4_K)
    QuantWeight w_frspec_lm_;        // Optional FR-Spec / Q3_U16 / Q2_U16 draft lm_head [frspec_vocab_, H]
    int32_t*    d_frspec_d2t_ = nullptr; // [frspec_vocab_] draft_id -> target_id (null when full vocab)
    int         frspec_vocab_ = 0;
    int         frspec_static_n_ = 0;
    int         frspec_dyn_cap_ = 0;
    int         frspec_fmt_ = 4;
    bool        frspec_q4k_unif_ = false;
    std::vector<uint8_t> frspec_static_mask_;
    std::vector<int32_t> frspec_orig_tail_;
    std::vector<int32_t> frspec_dyn_ids_;
    std::vector<LayerWeights> layers_;

    float* d_taps_buf_   = nullptr; // [5, max_tap_m, H]
    float* d_taps_cat_   = nullptr; // [max_tap_m, 5*H]
    float* d_ctx_x_      = nullptr; // [max_tap_m, H]
    float* d_mask_embd_  = nullptr; // [H]
    int32_t* d_step_args_      = nullptr; // [96]: tok[16], pos[16], slots[16], grp_slots[16], grp_plen[16], tap_rows[16]
    int32_t* d_tok_            = nullptr; // d_step_args_ + 0  [16]
    int32_t* d_batch_pos_      = nullptr; // d_step_args_ + 16 [16]
    int32_t* d_batch_slots_    = nullptr; // d_step_args_ + 32 [16]
    int32_t* d_group_slots_    = nullptr; // d_step_args_ + 48 [16]
    int32_t* d_group_past_len_ = nullptr; // d_step_args_ + 64 [16]
    int32_t* d_tap_rows_       = nullptr; // d_step_args_ + 80 [16]
    cudaGraphExec_t draft_graph_ = nullptr;
    cudaGraphExec_t lattice_graph_ = nullptr;
    cudaGraphExec_t dual_root_graph_ = nullptr;
    std::unordered_map<int, cudaGraphExec_t> batched_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> accept_graphs_;
    int32_t* h_pinned_sel_ids_ = nullptr;
    float* h_pinned_sel_lattice_ = nullptr;
    int32_t* h_pinned_step_args_ = nullptr;
    int32_t* h_pinned_draft_out_ = nullptr;
    float* d_x_          = nullptr; // [16, H]
    float* d_x_norm_     = nullptr; // [16, H]
    float* d_dyn_        = nullptr; // [16, 1664]
    float* d_conv_       = nullptr; // [16, H]
    float* d_q_          = nullptr; // [16, 4096]
    float* d_k_          = nullptr; // [max_tap_m, 1024]
    float* d_v_          = nullptr; // [max_tap_m, 1024]
    float* d_attn_out_   = nullptr; // [16, 4096]
    float* d_attn_partial_ = nullptr; // [16, 32, split_k, 130]
    float* d_res_        = nullptr; // [16, H]
    float* d_ffn_gate_   = nullptr; // [16, 19968]
    float* d_ffn_up_     = nullptr; // [16, 19968]
    float* d_logits_     = nullptr; // [15, vocab_size]
    int32_t* d_argmax_   = nullptr; // [16]
    int32_t* d_top2_     = nullptr; // [10] (row{0..4}_top1, row{0..4}_top2)
    float*   d_sel_feat_    = nullptr; // [16, 256] selector_hidden(z)
    int32_t* d_sel_ids_     = nullptr; // [15, 16] top-16 candidate token IDs per row
    float*   d_sel_scores_  = nullptr; // [15, 16] top-16 raw logits per row
    float*   d_sel_lattice_ = nullptr; // [15, 16, 16] conditioned bigram scores
    int8_t* d_x_i8_      = nullptr; // [16, max(5*H, QD, FF)]
    int8_t* d_y_i8_      = nullptr; // [16, FF]
    float* d_x_scale_    = nullptr; // [16, max(5*H, QD, FF)/32]
    float* d_x_sum_      = nullptr; // [16, max(5*H, QD, FF)/32]
    float* d_y_scale_    = nullptr; // [16, FF/32]
    float* d_y_sum_      = nullptr; // [16, FF/32]

    size_t w_bf16_elems_     = 0;
    __nv_bfloat16* d_x_bf16_ = nullptr;
    __nv_bfloat16* d_y_bf16_ = nullptr;
    __nv_bfloat16* d_w_bf16_ = nullptr;
};

// Host test launchers for multi-slot DFlash-2 batched attention and causal conv parity tests.
void launch_df2_batched_block_attn_test(
    const float* d_q,
    const __half* d_ctx_k,
    const __half* d_ctx_v,
    float* d_partial,
    float* d_out,
    const int32_t* d_group_slots,
    const int32_t* d_group_past_len,
    size_t slot_kv_stride,
    int B_slots, int K_per_slot,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    bool force_ref,
    cudaStream_t stream);

void launch_df2_batched_conv_test(
    const float* d_z,
    const float* d_dyn,
    const float* d_base,
    float* d_out,
    int total_B, int group_len, int H, int group_size,
    bool post_add,
    cudaStream_t stream);

// Host test launcher for fused DFlash-2 conv_post_add + RMSNorm -> (f32, i8) parity.
void launch_df2_conv_post_rmsnorm_test(
    const float* d_z,
    const float* d_dyn,
    const float* d_base,
    float* d_x,
    const float* d_norm_w,
    float* d_out_f32,
    int8_t* d_out_i8,
    float* d_out_scale,
    float* d_out_sum,
    int total_B, int group_len, int H, int group_size,
    float eps, bool per128, int skip_row0,
    cudaStream_t stream);

// Host test launcher for DFlash-2 selector top-16 shortlist + bigram choose + lattice parity.
void launch_df2_selector_test(
    const float* d_logits,
    const float* d_sel_feat,
    const void* d_sel_pred, uint32_t pred_type,
    const void* d_sel_succ, uint32_t succ_type,
    const int32_t* d_anchor,
    int32_t* d_ids_out,
    float* d_scores_out,
    int32_t* d_chosen_out,
    int32_t* d_top2_out,
    float* d_lattice_out,
    int n_rows, int vocab_size, int row_stride,
    cudaStream_t stream);

} // namespace muse_glimmer
} // namespace hf
