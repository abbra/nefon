#pragma once

#include "inkling2_engine.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace hf {
namespace inkling2 {

// 5-layer Block-8 DFlash-2 neural drafter for Inkling-2-Mini.
// Loads dflash2.safetensors (strata-dflash2-q1 format) into the engine's StaticGpuArena,
// ingests target taps [5, 23, 41, 48], and drafts 7 tokens + per-token confidences in parallel.
class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    void init(const std::string& safetensors_path, Inkling2Engine& engine);
    void reset();

    // Ingest target taps [4, M, 2304] FP32 at absolute positions [p0 .. p0 + M - 1].
    void ingest_taps(float* const taps[4], int p0, int M);

    // Draft 7 continuation tokens + per-token softmax confidences starting after `anchor_tok` at `anchor_pos`.
    // Returns 7 on success, 0 if not ready.
    int draft_block8(int32_t anchor_tok, int anchor_pos, int32_t out_draft[7], float out_conf[7]);

    int32_t last_alt_tok(int idx) const { return (idx >= 0 && idx < 7) ? last_alt_tok_[idx] : -1; }
    float   last_alt_conf(int idx) const { return (idx >= 0 && idx < 7) ? last_alt_conf_[idx] : 0.0f; }

    bool is_ready() const { return ready_; }

private:
    struct Sf4Weight {
        uint8_t* q = nullptr; // [N, K/2] packed E2M1
        uint8_t* s = nullptr; // [N, K/16] E4M3FN
        float    o = 1.0f;    // scalar outer scale
    };

    struct LayerWeights {
        float* attn_norm         = nullptr; // [H]
        float* post_norm         = nullptr; // [H]
        float* attn_conv_base    = nullptr; // [4, H]
        __nv_bfloat16* attn_conv_proj = nullptr; // [576, H]
        float* mlp_conv_base     = nullptr; // [4, H]
        __nv_bfloat16* mlp_conv_proj  = nullptr; // [576, H]
        int8_t* wq_i8            = nullptr; // [H_Q*D, H]
        float*  sq               = nullptr; // [H_Q*D]
        int8_t* wo_i8            = nullptr; // [H, H_Q*D]
        float*  so               = nullptr; // [H]
        __nv_bfloat16* wk        = nullptr; // [H_KV*D, H]
        __nv_bfloat16* wv        = nullptr; // [H_KV*D, H]
        float* q_norm            = nullptr; // [D]
        float* k_norm            = nullptr; // [D]
        Sf4Weight w_gate;                   // [INTER, H]
        Sf4Weight w_up;                     // [INTER, H]
        Sf4Weight w_down;                   // [H, INTER]
        __nv_bfloat16* k_cache   = nullptr; // [RING_CAP, H_KV, D]
        __nv_bfloat16* v_cache   = nullptr; // [RING_CAP, H_KV, D]
    };

    void gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K);
    void gemm_bf16_to_f32(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N, int K);
    void run_draft_block8_body();

    static constexpr int B = 8;
    static constexpr int NUM_LAYERS = 5;
    static constexpr int H = 2304;
    static constexpr int H_Q = 32;
    static constexpr int H_KV = 8;
    static constexpr int D = 128;
    static constexpr int INTER = 6912;
    static constexpr int DYN_DIM = 576;
    static constexpr int RANK = 256;
    static constexpr int TOPK = 16;
    static constexpr int WINDOW = 2048;
    static constexpr int RING_CAP = 2112;
    static constexpr int MASK_ID = 200056;

    bool ready_ = false;
    Inkling2Engine* engine_ = nullptr;
    float rope_theta_ = 10000.0f;
    float logit_cap_ = 30.0f;
    int vocab_unpadded_ = 200058;
    int max_chunk_ = 256;

    __nv_bfloat16* d_fc_          = nullptr; // [H, 4*H]
    float* d_hidden_norm_         = nullptr; // [H]
    float* d_norm_                = nullptr; // [H]
    __nv_bfloat16* d_sel_h_       = nullptr; // [RANK, H]
    __nv_bfloat16* d_pred_        = nullptr; // [V, RANK]
    __nv_bfloat16* d_succ_        = nullptr; // [V, RANK]
    float* d_mask_row_            = nullptr; // [H] pre-normed embed[MASK_ID]

    LayerWeights layers_[NUM_LAYERS];

    // Ingest scratch
    __nv_bfloat16* d_ix_bf16_     = nullptr; // [max_chunk, 4*H]
    float* d_ic_f32_              = nullptr; // [max_chunk, H]
    __nv_bfloat16* d_icn_bf16_    = nullptr; // [max_chunk, H]
    __nv_bfloat16* d_kc_tmp_      = nullptr; // [max_chunk, H_KV*D]
    __nv_bfloat16* d_vc_tmp_      = nullptr; // [max_chunk, H_KV*D]

    // Block-8 draft scratch
    float* d_x_                   = nullptr; // [B, H]
    float* d_xn_f32_              = nullptr; // [B, H]
    __nv_bfloat16* d_xn_bf16_     = nullptr; // [B, H]
    float* d_dyn_                 = nullptr; // [B, DYN_DIM]
    __nv_bfloat16* d_c_bf16_      = nullptr; // [B, H]
    __nv_bfloat16* d_q_           = nullptr; // [B, H_Q*D]
    __nv_bfloat16* d_kb_          = nullptr; // [B, H_KV*D]
    __nv_bfloat16* d_vb_          = nullptr; // [B, H_KV*D]
    __nv_bfloat16* d_attn_bf16_   = nullptr; // [B, H_Q*D]
    float* d_z_f32_               = nullptr; // [B, H]
    __nv_bfloat16* d_act_bf16_    = nullptr; // [B, INTER]
    float* d_gsel_                = nullptr; // [B, RANK]

    float* d_base_logits_         = nullptr; // [7, V]
    int32_t* d_cand_ids_          = nullptr; // [7, TOPK]
    float* d_cand_raw_            = nullptr; // [7, TOPK]
    float* d_tail_m_              = nullptr; // [7]
    float* d_tail_l_              = nullptr; // [7]
    int32_t* d_draft_out_         = nullptr; // [7]
    float* d_conf_out_            = nullptr; // [7]
    int32_t* d_alt_out_           = nullptr; // [7] runner-up token for 2-branch tree verify
    float* d_alt_conf_out_        = nullptr; // [7] runner-up softmax probability
    int32_t last_alt_tok_[7]      = {-1, -1, -1, -1, -1, -1, -1};
    float   last_alt_conf_[7]     = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int32_t* d_anchor_tok_        = nullptr; // [1] device scalar for HIP graph
    int32_t* d_anchor_pos_        = nullptr; // [1] device scalar for HIP graph
    cudaGraph_t draft_graph_      = nullptr;
    cudaGraphExec_t draft_graph_exec_ = nullptr;
};

} // namespace inkling2
} // namespace hf
