#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "muse_glimmer_engine.hpp"

namespace hf {
namespace muse_glimmer {

// Optional lightweight MTP-1 (Multi-Token Prediction, 1-step) drafting head for
// Muse-Glimmer-1.5-30B. Consumes (anchor_tok, target_hidden[H]) and predicts
// token `t+1` before DFlash-2 drafts `t+2..t+15`.
//
// GGUF tensor layout (arch = "muse-glimmer-mtp1"):
//   mtp.enorm.weight    : [H] F32
//   mtp.hnorm.weight    : [H] F32
//   mtp.fc.weight       : [H, 2*H] (any GGML quant / F16 / BF16 / F32)
//   mtp.ffn_norm.weight : [H] F32
//   mtp.ffn_gate.weight : [FF_mtp, H]
//   mtp.ffn_up.weight   : [FF_mtp, H]
//   mtp.ffn_down.weight : [H, FF_mtp]
//   mtp.out_norm.weight : [H] F32
// Shares `embed` and `lm_head` with `target_engine` (0 duplicate vocab VRAM).
class MuseGlimmerMtp1 {
public:
    MuseGlimmerMtp1() = default;
    ~MuseGlimmerMtp1();

    MuseGlimmerMtp1(const MuseGlimmerMtp1&) = delete;
    MuseGlimmerMtp1& operator=(const MuseGlimmerMtp1&) = delete;

    void init(const std::string& gguf_path, MuseGlimmerEngine& target_engine);
    void release();

    // Predict next token after `anchor_tok` given device pointer `d_target_hidden` ([H] FP32).
    int64_t predict_next(int64_t anchor_tok, const float* d_target_hidden);

    bool is_initialized() const { return initialized_; }
    int intermediate_size() const { return ff_dim_; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;
        int cols = 0;
    };

    MuseGlimmerEngine* target_ = nullptr;
    StaticGpuArena arena_;
    bool initialized_ = false;

    int hidden_size_ = 6656;
    int ff_dim_ = 6656;
    float rms_eps_ = 1e-6f;

    float* w_enorm_ = nullptr;
    float* w_hnorm_ = nullptr;
    QuantWeight w_fc_;
    float* w_ffn_norm_ = nullptr;
    QuantWeight w_ffn_gate_;
    QuantWeight w_ffn_up_;
    QuantWeight w_ffn_down_;
    float* w_out_norm_ = nullptr;

    int32_t* d_tok_ = nullptr;
    float* d_emb_ = nullptr;
    float* d_concat_ = nullptr;     // [2 * H]
    float* d_x_ = nullptr;          // [H]
    float* d_x_norm_ = nullptr;     // [H]
    float* d_ffn_gate_ = nullptr;   // [FF_mtp]
    float* d_ffn_up_ = nullptr;     // [FF_mtp]
    float* d_res_ = nullptr;        // [H]
    float* d_logits_ = nullptr;     // [V]
    int32_t* d_argmax_ = nullptr;   // [1]
    __nv_bfloat16* d_x_bf16_ = nullptr;
    __nv_bfloat16* d_w_bf16_ = nullptr;
    __nv_bfloat16* d_y_bf16_ = nullptr;
    int8_t* d_x_i8_ = nullptr;
    float* d_x_scale_ = nullptr;
    float* d_x_sum_ = nullptr;
    size_t w_bf16_elems_ = 0;
};

// Host launcher for CTest parity verification without model weights.
void launch_mg_mtp1_rmsnorm_concat(
    const float* d_emb, const float* d_hidden,
    const float* w_enorm, const float* w_hnorm,
    float* d_concat, int H, float eps, cudaStream_t stream);

} // namespace muse_glimmer
} // namespace hf
