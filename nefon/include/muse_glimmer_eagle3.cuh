#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"
#include "muse_draft_tree.hpp"
#include "muse_glimmer_engine.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace hf {
namespace muse_glimmer {

// Multi-layer autoregressive EAGLE-3 speculative drafter with Top-32K FR-Spec head for
// Muse-Glimmer-1.5-30B (loads arch="muse-glimmer-eagle3" GGUF v3).
// Zero Python at runtime; all GPU buffers live in StaticGpuArena (zero runtime cudaMalloc).
class MuseGlimmerEagle3 {
public:
    MuseGlimmerEagle3() = default;
    ~MuseGlimmerEagle3();

    MuseGlimmerEagle3(const MuseGlimmerEagle3&) = delete;
    MuseGlimmerEagle3& operator=(const MuseGlimmerEagle3&) = delete;

    void init(const std::string& gguf_path, MuseGlimmerEngine& target_engine);
    void release();
    void reset();
    void reset_slot(int slot);

    void save_checkpoint_slot(int slot, int pos);
    bool restore_checkpoint_slot(int slot, int pos);
    bool copy_slot_kv(int dst_slot, int src_slot, int pos);

    // Hold the final prefill token's 3-layer target taps `[3, H]` until `first_tok` is sampled,
    // then commit it via `commit_pending_tap_slot(slot, pos, first_tok)`.
    void stash_pending_tap_slot(int slot, const float* d_taps, int taps_stride, int tap_row);
    void commit_pending_tap_slot(int slot, int pos, int64_t next_token);

    // Update EAGLE-3's causal KV cache for `slot` with `M_acc` newly accepted tokens at
    // positions `past_len .. past_len + M_acc - 1`, using target taps `[5, taps_stride, H]`
    // starting at `tap_row_offset` and their corresponding next tokens `h_next_tokens[0..M_acc-1]`.
    // When `compute_last_logits` is true, also caches depth-1 top-8 (token_id, prob) for the
    // final position `past_len + M_acc - 1` so `draft_tree_slot()` needs zero redundant work.
    void accept_context_slot(
        int slot,
        int past_len,
        int M_acc,
        const float* d_taps,
        int taps_stride,
        int tap_row_offset,
        const int64_t* h_next_tokens,
        bool compute_last_logits = true);

    // Build an autoregressive dynamic speculative tree (`out_tree`, up to `max_nodes` <= 32,
    // root at index 0 = `anchor_tok`) for `slot` at context length `past_len` (where KV slots
    // `0 .. past_len - 1` have already been populated via `accept_context_slot`).
    // Returns true if a valid tree with >= 2 nodes was built.
    bool draft_tree_slot(
        int slot,
        int64_t anchor_tok,
        int past_len,
        MuseDraftTree& out_tree,
        int max_nodes = 16,
        double temperature = 0.0,
        uint64_t* rng_state = nullptr,
        const MuseDraftEcho* echo = nullptr);

    bool is_initialized() const { return initialized_; }
    int num_layers() const { return num_layers_; }
    int max_slots() const { return max_slots_; }
    int swa_window() const { return swa_window_; }
    int hidden_size() const { return hidden_size_; }
    int draft_vocab_size() const { return draft_vocab_; }
    float* taps_buffer() const { return d_taps_buf_; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;
        int cols = 0;
        bool is_q4k_t16 = false;
        bool is_q4k_t16_kmaj = false;
        bool is_q4k_uniform = false;
        bool is_q3_u16 = false;
        bool is_q2_u16 = false;
    };

    struct E3Checkpoint {
        int pos = 0;
        int kv_valid_start = 0;
        std::vector<uint8_t> kv_buf;
        std::vector<float> last_g;
        int32_t d1_ids[8] = {};
        float d1_probs[8] = {};
        bool has_d1 = false;
    };
    static constexpr int kMaxCheckpoints = 8;
    static constexpr int kMaxTreeNodes = 32;
    static constexpr int kAttnSplitK = 8;
    static constexpr int kTopK = 8;

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32(const std::string& name, size_t expected_elems);
    void linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K);
    void linear_q8_or_f32(const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K, bool already_q8 = false, bool is_x128 = false);
    void run_layer_and_logits(
        int slot, int M, int past_len,
        const int32_t* h_pos,
        bool write_ctx_kv,
        int tree_kv_base,
        const uint32_t* h_tree_masks,
        bool compute_logits_all,
        bool compute_logits_last);

    GgufLoader gguf_;
    StaticGpuArena arena_;
    MuseGlimmerEngine* target_ = nullptr;
    bool initialized_ = false;

    int num_layers_ = 1;
    int max_slots_ = 1;
    int target_hidden_ = 6656;
    int hidden_size_ = 3072;
    int ff_size_ = 8192;
    int n_q_heads_ = 24;
    int n_kv_heads_ = 6;
    int head_dim_ = 128;
    int swa_window_ = 2048;
    int ring_cap_ = 2304;
    int draft_vocab_ = 32768;
    float rope_theta_ = 500000.0f;
    float rms_eps_ = 1e-5f;
    size_t slot_kv_stride_ = 0;
    size_t layer_kv_stride_ = 0;

    std::vector<int> slot_ctx_pos_;
    std::vector<int> slot_kv_valid_start_;
    std::vector<std::vector<E3Checkpoint>> slot_ckpts_;
    std::vector<int32_t> h_d2t_;

    struct SlotDepth1 {
        bool valid = false;
        int pos = -1;
        int32_t ids[kTopK] = {};
        float probs[kTopK] = {};
    };
    std::vector<SlotDepth1> slot_d1_;

    struct LayerWeights {
        float* w_attn_norm = nullptr;
        QuantWeight wq, wk, wv, wo;
        float* w_q_norm = nullptr;
        float* w_k_norm = nullptr;
        float* w_ffn_norm = nullptr;
        QuantWeight w_ffn_gate, w_ffn_up, w_ffn_down;
    };

    // Weights
    QuantWeight w_fc_taps_;      // [H_d, 3*H]
    float* w_fc_taps_norm_ = nullptr;
    QuantWeight w_emb_proj_;     // [H_d, H]
    float* w_enorm_ = nullptr;
    float* w_gnorm_ = nullptr;
    QuantWeight w_fuse_;         // [H_d, 2*H_d]
    std::vector<LayerWeights> layers_;
    float* w_out_norm_ = nullptr;
    QuantWeight w_out_proj_;     // [H, H_d] when using frozen pretrained target output.weight[d2t]
    QuantWeight w_lm_head_;      // [V_d, H] (frozen target subset) or [V_d, H_d] (standalone)
    bool use_target_lm_head_ = false;
    int32_t* d_d2t_ = nullptr;   // [V_d]

    // KV caches (per-layer: [num_layers_, max_slots_, ring_cap_, HKV, D] and [num_layers_, kMaxTreeNodes, HKV, D])
    __half* k_cache_ = nullptr;
    __half* v_cache_ = nullptr;
    __half* d_tree_k_ = nullptr;
    __half* d_tree_v_ = nullptr;
    float*  d_tree_g_ = nullptr; // [kMaxTreeNodes, H_d]
    float*  d_slot_last_g_ = nullptr; // [max_slots_, H_d]
    float*  d_slot_pending_tap_ = nullptr; // [max_slots_, 3 * H]

    // Scratch buffers (all pre-allocated in arena_)
    float* d_taps_buf_ = nullptr;  // [5, max_tap_m, H]
    float* d_taps_cat_ = nullptr;  // [max_tap_m, 3*H]
    float* d_emb_raw_ = nullptr;   // [max_tap_m, H]
    float* d_e_proj_ = nullptr;    // [max_tap_m, H_d]
    float* d_g_in_ = nullptr;      // [max_tap_m, H_d]
    float* d_cat2_ = nullptr;      // [max_tap_m, 2*H_d]
    float* d_x_ = nullptr;         // [max_tap_m, H_d]
    float* d_x_norm_ = nullptr;    // [max_tap_m, H_d]
    float* d_q_ = nullptr;         // [max_tap_m, HQ*D]
    float* d_k_ = nullptr;         // [max_tap_m, HKV*D]
    float* d_v_ = nullptr;         // [max_tap_m, HKV*D]
    float* d_attn_out_ = nullptr;  // [max_tap_m, HQ*D]
    float* d_attn_partial_ = nullptr; // [kMaxTreeNodes * HQ * kAttnSplitK * 130]
    float* d_res_ = nullptr;       // [max_tap_m, H_d]
    float* d_ffn_gate_ = nullptr;  // [max_tap_m, FF_d]
    float* d_ffn_up_ = nullptr;    // [max_tap_m, FF_d]
    float* d_h_proj_ = nullptr;    // [kMaxTreeNodes, H] (projected hidden into target lm_head)
    float* d_logits_ = nullptr;    // [kMaxTreeNodes, V_d]

    int32_t* d_toks_ = nullptr;    // [max_tap_m]
    int32_t* d_pos_ = nullptr;     // [max_tap_m]
    int32_t* d_slots_ = nullptr;   // [max_tap_m]
    uint32_t* d_tree_masks_ = nullptr; // [kMaxTreeNodes]
    int32_t* d_topk_ids_ = nullptr;    // [kMaxTreeNodes * kTopK]
    float*   d_topk_probs_ = nullptr;  // [kMaxTreeNodes * kTopK]

    int8_t* d_x_i8_ = nullptr;
    int8_t* d_y_i8_ = nullptr;
    float*  d_x_scale_ = nullptr;
    float*  d_x_sum_ = nullptr;
    float*  d_y_scale_ = nullptr;
    float*  d_y_sum_ = nullptr;

    size_t w_bf16_elems_ = 0;
    __nv_bfloat16* d_x_bf16_ = nullptr;
    __nv_bfloat16* d_y_bf16_ = nullptr;
    __nv_bfloat16* d_w_bf16_ = nullptr;
};

// Host parity test launcher for EAGLE-3 tree attention + top-8 softmax kernels.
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
    int kv_valid_start = 0,
    float* d_partial = nullptr,
    int split_k = 1);

void launch_eagle3_topk8_softmax_test(
    const float* d_logits,
    const int32_t* d_d2t,
    int32_t* d_out_ids,
    float* d_out_probs,
    int M, int V_d,
    cudaStream_t stream);

} // namespace muse_glimmer
} // namespace hf
