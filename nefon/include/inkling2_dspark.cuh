#pragma once

#include "inkling2_engine.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace hf {
namespace inkling2 {

// Co-trained 3-layer Block-8 DSpark neural drafter for Inkling-2-Mini.
// Loads from either dspark-Inkling-2-Mini-Q8_0.gguf OR embedded safetensors/EXL3 tensors
// inside the Inkling-2-Mini model directory, ingests target hidden-state taps [5, 23, 41, 48],
// and drafts 7 tokens in parallel.
class DSparkDrafter {
public:
    struct StochasticOut {
        int32_t cand_ids[7][256];
        float   cand_probs[7][256];
    };

    DSparkDrafter() = default;
    ~DSparkDrafter();

    DSparkDrafter(const DSparkDrafter&) = delete;
    DSparkDrafter& operator=(const DSparkDrafter&) = delete;

    // Returns true if `model_dir` is a safetensors directory containing embedded D-Spark weights.
    static bool has_embedded_safetensors(const std::string& model_dir);

    void init(const std::string& weights_path, Inkling2Engine& engine, int max_seq_len);
    void reset();
    void reset_slot(int slot);

    // Ingest target taps [4, M, 2304] FP32 at absolute positions [p0 .. p0 + M - 1].
    void ingest_taps(float* const taps[4], int p0, int M);
    void ingest_taps_slot(int slot, float* const taps[4], int p0, int M, int tap_row_offset = 0);

    // Draft 7 continuation tokens starting after `anchor_tok` at position `anchor_pos`.
    // Writes 7 token IDs to `out_draft[0..6]`, optional Top-256 softmax confidence to `out_conf[0..6]`,
    // and when `temperature > 0` and `stoch_out != nullptr`, samples stochastically from Top-256
    // softmax(logits / temperature) and returns exact `(cand_ids, cand_probs)` for lossless Leviathan verification.
    int draft_block8(int32_t anchor_tok, int anchor_pos, int32_t out_draft[7],
                     float out_conf[7] = nullptr, float temperature = 0.0f,
                     uint32_t rng_seed = 0, StochasticOut* stoch_out = nullptr);
    int draft_block8_slot(int slot, int32_t anchor_tok, int anchor_pos, int32_t out_draft[7],
                          float out_conf[7] = nullptr, float temperature = 0.0f,
                          uint32_t rng_seed = 0, StochasticOut* stoch_out = nullptr);

    bool is_ready() const { return ready_; }
    int max_slots() const { return max_slots_; }
    int32_t last_alt_tok(int s) const { return (s >= 0 && s < B - 1) ? h_alt_out_[s] : -1; }
    float   last_alt_conf(int s) const { return (s >= 0 && s < B - 1) ? h_alt_conf_[s] : 0.0f; }

private:
    struct LayerWeights {
        bool is_swa = true;
        int cache_slots = 1024;
        float* dflare_norm     = nullptr; // [H]
        float* attn_norm       = nullptr; // [H]
        float* ffn_norm        = nullptr; // [H]
        float* q_norm          = nullptr; // [D]
        float* k_norm          = nullptr; // [D]
        float* k_ctx_norm      = nullptr; // [D]
        Int8Matrix wq{};                   // [H_q*D, H] per-row INT8
        Int8Matrix wk{};                   // [H_kv*D, H] per-row INT8
        Int8Matrix wv{};                   // [H_kv*D, H] per-row INT8
        Int8Matrix wo{};                   // [H, H_q*D] per-row INT8
        __nv_bfloat16* wk_ctx  = nullptr;  // [H_kv*D, H] BF16 (prefill ctx GEMM)
        __nv_bfloat16* wv_ctx  = nullptr;  // [H_kv*D, H] BF16 (prefill ctx GEMM)
        Int8Matrix w_gate{};               // [inter, H] per-row INT8
        Int8Matrix w_up{};                 // [inter, H] per-row INT8
        Int8Matrix w_down{};               // [H, inter] per-row INT8
        __nv_bfloat16* k_cache = nullptr; // [cache_slots, H_kv, D]
        __nv_bfloat16* v_cache = nullptr; // [cache_slots, H_kv, D]
    };

    void gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K);
    void gemm_bf16_to_f32(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N, int K);

    static constexpr int B = 8;
    static constexpr int NUM_LAYERS = 3;
    static constexpr int H = 2304;
    static constexpr int H_Q = 24;
    static constexpr int H_KV = 8;
    static constexpr int D = 128;
    static constexpr int INTER = 9216;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int K_CAND = 256;
    static constexpr int FRNN_CAP = 256;
    static constexpr int MAX_SLOTS = Inkling2Engine::MAX_BATCH_SLOTS;

    bool ready_ = false;
    Inkling2Engine* engine_ = nullptr;
    int max_slots_ = 1;
    float rope_theta_ = 1000000.0f;
    int swa_window_ = 1024;
    int full_window_ = 4096;
    int ctx_min_pos_[MAX_SLOTS] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int vocab_unpadded_ = 200058;
    int max_chunk_ = 256;

    Q4Matrix d_u_q4_{};   // Optional GPU-quantized Q4_0 shadow of target unembed_exl3 (~259 MiB)
    Int8Matrix d_u_i8_{}; // Optional GPU-quantized INT8 shadow of target unembed_exl3 (~440 MiB)

    float* d_fuse_w_           = nullptr; // [4, 4]
    float* d_mask_embd_        = nullptr; // [H]
    float* d_output_norm_      = nullptr; // [H]
    float* d_dspark_norm_      = nullptr; // [H]
    __nv_bfloat16* d_markov_w1_= nullptr; // [vocab_padded, 256]
    __nv_bfloat16* d_joint_w_  = nullptr; // [768, 5120]
    float* d_joint_b_          = nullptr; // [768]
    __nv_bfloat16* d_hout_w_   = nullptr; // [2304, 256]
    float* d_hout_b_           = nullptr; // [2304]

    LayerWeights layers_[NUM_LAYERS];

    // Context ring for Markov f_rnn [FRNN_CAP, H] FP32
    float* d_f_rnn_            = nullptr;

    // Scratch buffers
    __nv_bfloat16* d_ctx_bf16_ = nullptr; // [max_chunk, H]
    __nv_bfloat16* d_kc_tmp_   = nullptr; // [max_chunk, H_KV * D]
    __nv_bfloat16* d_vc_tmp_   = nullptr; // [max_chunk, H_KV * D]

    int32_t* d_anchor_id_      = nullptr; // [1]
    float* d_cur_              = nullptr; // [B, H] FP32
    __nv_bfloat16* d_h_        = nullptr; // [B, H] BF16
    __nv_bfloat16* d_q_        = nullptr; // [B, H_Q * D]
    __nv_bfloat16* d_k_        = nullptr; // [B, H_KV * D]
    __nv_bfloat16* d_v_        = nullptr; // [B, H_KV * D]
    __nv_bfloat16* d_attn_out_ = nullptr; // [B, H_Q * D]
    __nv_bfloat16* d_proj_     = nullptr; // [B, H]
    __nv_bfloat16* d_gate_     = nullptr; // [B, INTER]
    __nv_bfloat16* d_up_       = nullptr; // [B, INTER]

    float* d_base_logits_      = nullptr; // [7, vocab_unpadded]
    int32_t* d_cand_ids_       = nullptr; // [7, K_CAND]
    float* d_cand_base_        = nullptr; // [7, K_CAND]

    // Markov RNN scratch
    float* d_rnn_state_        = nullptr; // [256]
    __nv_bfloat16* d_rnn_joint_= nullptr; // [5120]
    float* d_rnn_proj_         = nullptr; // [768]
    __nv_bfloat16* d_rnn_lat_  = nullptr; // [256]
    float* d_corr_             = nullptr; // [H]
    float* d_cand_scores_      = nullptr; // [K_CAND]
    float* d_cand_probs_       = nullptr; // [7, K_CAND] exact Top-256 q_probs for stochastic Leviathan verify
    int32_t* d_draft_out_      = nullptr; // [7]
    float* d_draft_conf_       = nullptr; // [7]
    int32_t* d_alt_out_        = nullptr; // [7] runner-up candidate ID per slot
    float* d_alt_conf_         = nullptr; // [7] runner-up probability per slot
    int32_t h_alt_out_[7]      = {-1, -1, -1, -1, -1, -1, -1};
    float   h_alt_conf_[7]     = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t* d_draft_meta_     = nullptr; // [6]: {anchor_tok, anchor_pos, ctx_min_pos, fidx, inv_temp_bits, rng_seed}

    cudaGraph_t graph_draft_[MAX_SLOTS]          = {};
    cudaGraphExec_t graph_draft_exec_[MAX_SLOTS] = {};
};

} // namespace inkling2
} // namespace hf
