#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <json.hpp>
#include "gguf_loader.hpp"

namespace hf {

enum class ModelArch : uint8_t {
    Qwen4_35B_A3B = 0,
    Inkling2_Loop = 1,
    Qwen4Exp      = 2,
    DeepSeekV41   = 3,
    MuseGlimmer   = 4,
};

// If `model_path` is a directory containing a GGUF checkpoint (ignoring dspark/mmproj auxiliary GGUFs),
// return the path to the primary GGUF file (preferring shard 00001-of-0000N); otherwise return `model_path` unchanged.
inline std::string resolve_inkling2_model_path(const std::string& model_path) {
    if (model_path.size() >= 5 && model_path.compare(model_path.size() - 5, 5, ".gguf") == 0) {
        return model_path;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(model_path, ec)) return model_path;
    if (std::filesystem::exists(model_path + "/config.json", ec)) {
        std::ifstream f(model_path + "/config.json");
        if (f.is_open()) {
            try {
                nlohmann::json j;
                f >> j;
                const std::string mt = j.value("model_type", "");
                if (!mt.empty()) {
                    // Explicit model_type in config.json (whether Inkling2 or Qwen4/other):
                    // never fall through to scanning auxiliary .gguf files in the directory.
                    return model_path;
                }
                if (j.contains("architectures") && j["architectures"].is_array() && !j["architectures"].empty()) {
                    return model_path;
                }
            } catch (...) {}
        }
    }
    std::string best_gguf;
    uintmax_t best_size = 0;
    for (const auto& entry : std::filesystem::directory_iterator(model_path, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.size() < 5 || fname.compare(fname.size() - 5, 5, ".gguf") != 0) continue;
        if (fname.rfind("dspark", 0) == 0 || fname.rfind("DSpark", 0) == 0 ||
            fname.rfind("dflash", 0) == 0 || fname.rfind("DFlash", 0) == 0 ||
            fname.rfind("mmproj", 0) == 0) continue;
        if (fname.find("-00001-of-") != std::string::npos) {
            return entry.path().string();
        }
        const uintmax_t sz = entry.file_size(ec);
        if (sz > best_size) {
            best_size = sz;
            best_gguf = entry.path().string();
        }
    }
    return best_gguf.empty() ? model_path : best_gguf;
}

// Detect model architecture from <model_dir>/config.json or a .gguf file path (or directory with a .gguf).
inline ModelArch detect_model_arch(const std::string& model_path) {
    const std::string resolved = resolve_inkling2_model_path(model_path);
    if (resolved.size() >= 5 && resolved.compare(resolved.size() - 5, 5, ".gguf") == 0) {
        const std::string arch = GgufLoader::peek_architecture(resolved);
        if (arch == "qwen4exp") {
            return ModelArch::Qwen4Exp;
        }
        if (arch == "muse-glimmer") {
            return ModelArch::MuseGlimmer;
        }
        return ModelArch::Inkling2_Loop;
    }
    std::ifstream f(resolved + "/config.json");
    if (!f.is_open()) return ModelArch::Qwen4_35B_A3B;
    try {
        nlohmann::json j;
        f >> j;
        const std::string mt = j.value("model_type", "");
        if (mt == "inkling2_loop" || mt == "inkling2_loop_text") {
            return ModelArch::Inkling2_Loop;
        }
        if (mt == "deepseek_v41" || mt == "deepseek_v41_text") {
            return ModelArch::DeepSeekV41;
        }
        if (mt == "muse_glimmer" || mt == "muse_glimmer_text") {
            return ModelArch::MuseGlimmer;
        }
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (!a.is_string()) continue;
                const std::string as = a.get<std::string>();
                if (as.find("Inkling2Loop") != std::string::npos) {
                    return ModelArch::Inkling2_Loop;
                }
                if (as.find("DeepseekV41") != std::string::npos) {
                    return ModelArch::DeepSeekV41;
                }
                if (as.find("MuseGlimmer") != std::string::npos) {
                    return ModelArch::MuseGlimmer;
                }
            }
        }
    } catch (...) {
    }
    return ModelArch::Qwen4_35B_A3B;
}

// Architectural parameters for thinkingmachines/Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Physical depth = 24 layers; middle core [6..18) executes 3 passes -> 48 logical layers.
struct Inkling2Config {
    int hidden_size                = 2304;
    int num_physical_layers        = 24;
    int vocab_size                 = 201024;
    int unpadded_vocab_size        = 200058;
    int eos_token_id               = 200006;
    int max_position_embeddings    = 1048576;

    // Attention (24 Q heads, 8 KV heads -> GQA 3:1, head_dim = 128)
    int num_attention_heads        = 24;
    int num_key_value_heads        = 8;
    int head_dim                   = 128;
    int sliding_window_size        = 1024;
    int d_rel                      = 16;
    int rel_extent                 = 1024;
    int sconv_kernel_size          = 4;
    int log_scaling_n_floor        = 8192;
    float log_scaling_alpha        = 0.1f;
    float rms_norm_eps             = 1e-6f;
    bool use_value_norm_no_gamma   = true;
    float qk_l2_clip_threshold     = 22.627416997969522f; // 16 * sqrt(2)
    float rel_l2_clip_threshold    = 8.0f;
    float final_logit_softcapping  = 30.0f;

    // Block Attention Residuals
    int n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values  = true;

    // Sparse MoE (128 routed experts, top-8, no shared experts)
    int n_routed_experts           = 128;
    int num_experts_per_tok        = 8;
    int n_shared_experts           = 0;
    int intermediate_size          = 1152;
    float mlp_gate_softcap         = 4.0f;
    float mlp_up_softcap           = 25.0f;
    float route_scale              = 8.0f;
    bool use_gate_bias             = true;

    // 3x Looped Core: layers [core_start, core_end) run num_passes times
    int core_start                 = 6;
    int core_end                   = 18;
    int num_passes                 = 3;
    int gate_rank                  = 64;

    // Quantization boundary: layers [0, mxfp8_start_layer) use NVFP4 experts;
    // layers [mxfp8_start_layer, num_physical_layers) use MXFP8 experts.
    int mxfp8_start_layer          = 20;

    // Local (sliding-window) physical layer mask; global layers are 5, 11, 17, 23.
    std::array<bool, 64> is_local_layer = []() {
        std::array<bool, 64> a{};
        for (int i = 0; i < 24; ++i) a[i] = ((i % 6) != 5);
        return a;
    }();

    int num_logical_layers() const {
        return core_start + (core_end - core_start) * num_passes + (num_physical_layers - core_end);
    }

    int q_per_kv() const { return num_attention_heads / num_key_value_heads; }
    int q_dim() const    { return num_attention_heads * head_dim; } // 3072
    int kv_dim() const   { return num_key_value_heads * head_dim; } // 1024
    int rel_dim() const  { return num_attention_heads * d_rel; }    // 384

    // Map logical layer index [0..47] -> (physical layer [0..23], pass_idx [0..2]).
    struct LogicalStep {
        int phys_layer = 0;
        int pass_idx   = 0; // 0 for prelude/epilogue and first core pass; 1, 2 for core loops
        bool in_core   = false;
        bool is_local  = true;
    };

    std::vector<LogicalStep> build_schedule() const {
        std::vector<LogicalStep> sched;
        sched.reserve(static_cast<size_t>(num_logical_layers()));
        for (int l = 0; l < core_start; ++l) {
            sched.push_back({l, 0, false, is_local_layer[l]});
        }
        for (int p = 0; p < num_passes; ++p) {
            for (int l = core_start; l < core_end; ++l) {
                sched.push_back({l, p, true, is_local_layer[l]});
            }
        }
        for (int l = core_end; l < num_physical_layers; ++l) {
            sched.push_back({l, 0, false, is_local_layer[l]});
        }
        return sched;
    }

    static Inkling2Config from_json_file(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) {
            throw std::runtime_error("Inkling2Config: failed to open " + path);
        }
        nlohmann::json root;
        f >> root;
        Inkling2Config c{};
        c.eos_token_id = root.value("eos_token_id", c.eos_token_id);
        const auto& tc = root.contains("text_config") ? root["text_config"] : root;
        c.hidden_size                 = tc.value("hidden_size", c.hidden_size);
        c.num_physical_layers         = tc.value("num_hidden_layers", c.num_physical_layers);
        c.vocab_size                  = tc.value("vocab_size", c.vocab_size);
        c.unpadded_vocab_size         = tc.value("unpadded_vocab_size", c.unpadded_vocab_size);
        c.max_position_embeddings     = tc.value("model_max_length", c.max_position_embeddings);
        c.num_attention_heads         = tc.value("num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads         = tc.value("num_key_value_heads", c.num_key_value_heads);
        c.head_dim                    = tc.value("head_dim", c.head_dim);
        c.sliding_window_size         = tc.value("sliding_window_size", c.sliding_window_size);
        c.d_rel                       = tc.value("d_rel", c.d_rel);
        c.rel_extent                  = tc.value("rel_extent", c.rel_extent);
        c.sconv_kernel_size           = tc.value("sconv_kernel_size", c.sconv_kernel_size);
        c.log_scaling_n_floor         = tc.value("log_scaling_n_floor", c.log_scaling_n_floor);
        c.log_scaling_alpha           = tc.value("log_scaling_alpha", c.log_scaling_alpha);
        c.rms_norm_eps                = tc.value("rms_norm_eps", c.rms_norm_eps);
        c.use_value_norm_no_gamma     = tc.value("use_value_norm_no_gamma", c.use_value_norm_no_gamma);
        c.qk_l2_clip_threshold        = tc.value("qk_l2_clip_threshold", c.qk_l2_clip_threshold);
        c.rel_l2_clip_threshold       = tc.value("rel_l2_clip_threshold", c.rel_l2_clip_threshold);
        c.final_logit_softcapping     = tc.value("final_logit_softcapping", c.final_logit_softcapping);
        c.n_layers_per_attn_res_block = tc.value("n_layers_per_attn_res_block", c.n_layers_per_attn_res_block);
        c.attn_res_normalize_values   = tc.value("attn_res_normalize_values", c.attn_res_normalize_values);
        c.n_routed_experts            = tc.value("n_routed_experts", c.n_routed_experts);
        c.num_experts_per_tok         = tc.value("num_experts_per_tok", c.num_experts_per_tok);
        c.n_shared_experts            = tc.value("n_shared_experts", c.n_shared_experts);
        c.intermediate_size           = tc.value("intermediate_size", c.intermediate_size);
        c.mlp_gate_softcap            = tc.value("mlp_gate_softcap", c.mlp_gate_softcap);
        c.mlp_up_softcap              = tc.value("mlp_up_softcap", c.mlp_up_softcap);
        c.route_scale                 = tc.value("route_scale", c.route_scale);
        c.use_gate_bias               = tc.value("use_gate_bias", c.use_gate_bias);
        if (tc.contains("local_layer_ids") && tc["local_layer_ids"].is_array()) {
            c.is_local_layer.fill(false);
            for (const auto& id : tc["local_layer_ids"]) {
                int idx = id.get<int>();
                if (idx >= 0 && idx < 64) c.is_local_layer[idx] = true;
            }
        }
        if (tc.contains("loop_config") && tc["loop_config"].is_object()) {
            const auto& lc = tc["loop_config"];
            c.core_start = lc.value("core_start", c.core_start);
            c.core_end   = lc.value("core_end", c.core_end);
            c.num_passes = lc.value("num_passes", c.num_passes);
            c.gate_rank  = lc.value("gate_rank", c.gate_rank);
        }
        return c;
    }
};

} // namespace hf
