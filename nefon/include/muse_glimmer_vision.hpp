#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "video_ingest.hpp"

namespace hf {
namespace muse_glimmer {

// CPU host-RAM vision encoder for Muse-Glimmer-1.5-30B (mmproj-Muse-Glimmer-1.5-30B-*.gguf).
//
// Zero VRAM overhead: keeps the GGUF mmproj file mmap'd and dequantizes each layer's
// quantized weight matrices (Q4_1 / Q8_0 / BF16 / F16 / F32) on the fly across an OpenMP
// thread team into a single reusable ~55 MiB transposed scratch buffer.
//
// Exact architecture (verified against HuggingFace MuseGlimmerVisionModel & llama.cpp):
//   - patch_embed: Conv3d (C=3, tp=2, P=14x14 -> 1536, no bias) via v.patch_embd.weight{,.1}
//   - pos_embed  : [32x32, 1536] bilinear (align_corners=False, padding=zeros, swapped w/h)
//   - ln_pre     : LayerNorm(1536, eps=1e-5)
//   - window perm: 32x32 patch windows per frame (window_size = 448 px)
//   - 50 blocks  : pre-LN attention (16 heads, head_dim=96, 1-indexed 2D axial RoPE with
//                  width in first half and height in second half; every 4th + last layer
//                  global full-frame, all others window_attention) + pre-LN GELU(erf) MLP
//                  (1536 -> 8960 -> 1536)
//   - inv_perm + ln_post: LayerNorm(1536, eps=1e-5)
//   - pixel_shuffle: 2x2 spatial gather, channel-outer layout [c*4 + s] -> 6144
//   - projector  : mm.0 (6144->4096) -> GELU(erf) -> mm.1 (4096->4096) -> GELU(erf)
//                  -> mm.2 (4096->6656) -> weightless RMSNorm (perception_emb_norm, eps=1e-5)
// Output: [N_out, 6656] FP32 row-major, one row per <|patch|> / <|video|> token.
class MuseGlimmerVisionTower {
public:
    struct Config {
        int depth = 50;
        int hidden_size = 1536;
        int num_heads = 16;
        int intermediate_size = 8960;
        int projector_hidden_size = 4096;
        int out_hidden_size = 6656;
        int patch_size = 14;
        int spatial_merge_size = 2;
        int temporal_patch_size = 2;
        int in_channels = 3;
        int pos_grid = 32;            // 32x32 learned position grid (window = 32 patches = 448 px)
        int sparse_factor = 4;        // every 4th + last layer is global full-frame attention
        int video_pool_factor = 2;    // video_compression_ratio=4 -> 2x2 avg pool before pixel_shuffle
        bool swap_pos_wh = false;     // true for muse-glimmer 1.0, false for muse-glimmer-1.5
        float rope_theta = 10000.0f;
        float ln_eps = 1e-5f;
        float text_rms_eps = 1e-5f;
        float image_mean[3] = {0.5f, 0.5f, 0.5f};
        float image_std[3]  = {0.5f, 0.5f, 0.5f};
    };

    MuseGlimmerVisionTower() = default;
    ~MuseGlimmerVisionTower();

    MuseGlimmerVisionTower(const MuseGlimmerVisionTower&) = delete;
    MuseGlimmerVisionTower& operator=(const MuseGlimmerVisionTower&) = delete;

    // Load mmproj-Muse-Glimmer-*.gguf (keeps file mmap'd; ~24 MiB host RAM for F32 norms/biases).
    void load_from_gguf(const std::string& gguf_path);

    // Optional streaming GPU acceleration (CUDA + ROCm/HIP) using a pre-allocated StaticGpuArena
    // (~260-395 MiB VRAM, zero runtime cudaMalloc). Returns true if GPU ViT is active; returns
    // false (staying on CPU) when NEFON_VISION_CPU=1 or insufficient free VRAM.
    bool init_gpu(int device_id = 0);
    void release_gpu();
    bool gpu_enabled() const { return gpu_ctx_ != nullptr; }

    bool loaded() const { return loaded_; }
    const Config& config() const { return cfg_; }
    const std::string& gguf_path() const { return gguf_path_; }

    VisualPreprocessConfig preprocess_config() const {
        VisualPreprocessConfig pcfg;
        pcfg.patch_size = cfg_.patch_size;
        pcfg.temporal_patch_size = cfg_.temporal_patch_size;
        pcfg.merge_size = cfg_.spatial_merge_size;
        for (int c = 0; c < 3; ++c) {
            pcfg.mean[c] = cfg_.image_mean[c];
            pcfg.std[c]  = cfg_.image_std[c];
        }
        return pcfg;
    }

    // Number of merged output tokens for a preprocessed clip.
    int output_token_count(const PreprocessedClip& pp, bool is_video = false) const;

    // Embed preprocessed frames ([T, tp, H, W, 3]) into [N_out, out_hidden_size] FP32 rows.
    // Thread-safe (serialized internally via mutex so concurrent HTTP workers do not oversubscribe OpenMP).
    std::vector<float> embed(const PreprocessedClip& pp, bool is_video = false) const;

    // Helpers exposed for unit testing.
    static void interp_pos_embed_muse(
        const float* pos_table, int pos_grid, int hidden,
        int gh, int gw, std::vector<float>& out, bool swap_wh = false);
    static void build_window_perm(
        int T, int gh, int gw, int win_p,
        std::vector<int>& sp_perm,
        std::vector<std::pair<int, int>>& win_bounds);

private:
    struct RawMatrix {
        const void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;   // out features (N)
        int cols = 0;   // in features (K)
    };

    struct BlockMeta {
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> q_b, k_b, v_b, out_b;
        std::vector<float> fc1_b, fc2_b;
        RawMatrix q_w, k_w, v_w, out_w;
        RawMatrix fc1_w, fc2_w;
    };

    Config cfg_;
    bool loaded_ = false;
    std::string gguf_path_;
    GgufLoader gguf_;

    // Small F32 host tensors (~24 MiB total)
    std::vector<float> patch_embed_w0_; // [H, C, P, P]
    std::vector<float> patch_embed_w1_; // [H, C, P, P] (optional; if empty, reuse w0)
    std::vector<float> pos_embed_;      // [pos_grid * pos_grid, H]
    std::vector<float> pre_ln_w_, pre_ln_b_;
    std::vector<float> post_ln_w_, post_ln_b_;
    std::vector<BlockMeta> blocks_;

    RawMatrix mm0_w_; // [4096, 6144]
    RawMatrix mm1_w_; // [4096, 4096]
    RawMatrix mm2_w_; // [6656, 4096]

    struct GpuContext;
    GpuContext* gpu_ctx_ = nullptr;
    bool embed_gpu(const PreprocessedClip& pp, bool is_video, std::vector<float>& out) const;
};

} // namespace muse_glimmer
} // namespace hf
