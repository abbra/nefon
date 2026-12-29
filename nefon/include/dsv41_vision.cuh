#pragma once
// Native BF16 DeepSeek-V4.1 Vision Tower (32-layer ViT + 3x3 unfold Aligner) with zero permanent VRAM footprint.
// Matches sglang/reference deepseek_v41_vit.py & deepseek_v41_image_processing.py exactly:
//   - Dynamic 14px patch resize (min_pixels=295936, max_image_tokens=1024, downsample_ratio=3), bicubic + pad(127,127,127)
//   - RMSNorm(eps=1e-6), wqkv [3072,1024]+bias, 2D NeoX RoPE(theta=10000), bidirectional full attention, SwiGLU MLP
//   - 3x3 channel-major unfold (zero-padded bottom/right), aligner.w1 [5120,9216]+bias -> erf GELU -> aligner.w2 [5120,5120]+bias
//   - Wrapped as: [image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
// Weights stay mmap'd in host memory and stream layer-by-layer (~25 MiB/block) during encode_image() so zero
// permanent VRAM is stolen from TP=4 MoE experts (~130 MiB peak temporary workspace on the GPU with most free VRAM).

#include "dsv41_config.hpp"
#include "video_ingest.hpp"

#include <cuda_bf16.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hf {
namespace dsv41 {

struct Dsv41VisionConfig {
    int num_hidden_layers = 32;
    int hidden_size = 1024;
    int num_attention_heads = 16;
    int intermediate_size = 2816;
    int patch_size = 14;
    float rope_theta = 10000.0f;
    int downsample_ratio = 3;
    int max_image_tokens = 1024;
    int min_pixels = 295936;
    float max_wh_ratio = 0.0f; // <=0 means disabled (null)
    int llm_hidden_size = 5120;

    static Dsv41VisionConfig load_from_model_dir(const std::string& model_dir);
};

struct Dsv41ImagePlan {
    int orig_w = 0, orig_h = 0;
    int resize_w = 0, resize_h = 0;
    int best_w = 0, best_h = 0;
    int left = 0, top = 0;
    int n_vit_h = 0, n_vit_w = 0;
    int n_llm_h = 0, n_llm_w = 0;
    int num_tokens() const { return n_llm_h * (n_llm_w + 1) + 2; }
};

struct Dsv41EncodedImage {
    Dsv41ImagePlan plan;
    std::vector<__nv_bfloat16> embeds; // [num_tokens() * llm_hidden_size] BF16
};

class Dsv41VisionEncoder {
public:
    Dsv41VisionEncoder();
    ~Dsv41VisionEncoder();

    Dsv41VisionEncoder(const Dsv41VisionEncoder&) = delete;
    Dsv41VisionEncoder& operator=(const Dsv41VisionEncoder&) = delete;

    // Check if model_dir contains vision tensors (without mapping/loading).
    static bool has_vision_weights(const std::string& model_dir);

    // Pure geometry planner matching deepseek_v41_image_processing.py _plan_image_resize().
    static Dsv41ImagePlan plan_resize(int orig_w, int orig_h, const Dsv41VisionConfig& cfg);

    // Probe a local image file and compute the exact smart-OCR resize plan (matching encode_image).
    static Dsv41ImagePlan plan_image_file(
        const std::string& input_path,
        const Dsv41VisionConfig& cfg,
        int timeout_ms = 30000,
        std::string* out_scale_flags = nullptr
    );

    // Lazy mmap-only open of the shard(s) containing vision/aligner/image_* tensors (0 VRAM allocated).
    void load(const std::string& model_dir);
    void set_overlay(const std::string& safetensors_path);
    void clear_overlay();
    std::string overlay_path() const;
    void release();
    bool loaded() const { return loaded_; }
    const Dsv41VisionConfig& config() const { return cfg_; }

    // Decode via ffmpeg (posix_spawn, reusing video_ingest policy) and encode into [num_tokens, 5120] BF16.
    // `candidate_gpus`: GPUs to inspect for maximum free VRAM (empty = all visible CUDA devices).
    Dsv41EncodedImage encode_image(
        const std::string& source,
        const VisualSourcePolicy& policy,
        const std::vector<int>& candidate_gpus = {},
        int timeout_ms = 60000
    ) const;

    // Encode an already-resized & (127,127,127)-padded RGB24 buffer [best_h * best_w * 3].
    Dsv41EncodedImage encode_rgb24_planned(
        const uint8_t* rgb24,
        const Dsv41ImagePlan& plan,
        const std::vector<int>& candidate_gpus = {}
    ) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Dsv41VisionConfig cfg_;
    bool loaded_ = false;
};

} // namespace dsv41
} // namespace hf
