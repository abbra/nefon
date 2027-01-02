#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "http_server.hpp"
#include "hyperfold_config.hpp"
#include "json.hpp"
#if defined(_WIN32)
#include "win_compat.hpp"
#endif

namespace hf {

struct ServeCliOptions {
    std::string model_dir;
    EngineRuntimeConfig ecfg;
    ServerConfig scfg;
    bool show_help = false;
    bool show_version = false;
    bool run_doctor = false;
    bool list_models = false;
    bool dry_run = false;
    bool init_config = false;
    bool interactive = false;
    bool install_service = false;
    bool inspect_model = false;
    std::string save_preset_path;
    std::string config_path;
    std::string preset;                 // "", "balanced", "long-context", "low-vram", "auto"
    bool kv_cache_explicit = false;
    std::vector<std::string> unknown_flags;

    // User-selectable optimization & PHOTON path overrides (CLI flags take precedence over env vars)
    std::string prefill_profile;        // "", "default", "lossless", "photon-dsa", "photon-dsa-fast"
    int prefill_chunk = 0;              // 0 = unset; else 512..2048
    int exl3_cublas_mode = -1;          // -1 = unset; 0=native trellis, 1=fp16 cublas, 2=fp16+wht, 3=bit-exact fp32 lossless
    int moe_fused_gather = -1;          // -1 = unset; 0/1
    int moe_tile_m = 0;                 // 0 = unset; 16/32/64
    int photon_dsa = -1;                // -1 = unset; 0/1
    int photon_dsa_min_tail = -1;       // -1 = unset; >= 0
    int photon_dsa_budget = -1;         // -1 = unset; >= 0
    int photon_dsa_turn_budget = -1;    // -1 = unset; >= 0
    int photon_dsa_max_coh = -1;        // -1 = unset; >= 1
    float photon_comp_bias = -1.0f;     // <0 = unset; >= 0.0
    int photon_v4_mask = -1;            // -1 = unset; 0/1
    int photon_dsa_debug = -1;          // -1 = unset; 0/1
    bool vram_arena_explicit = false;
    bool photon_threshold_explicit = false;

    // Qwen4Exp (Qwen3.8-Flash-Next) tuning & speculative drafter flags
    float moe_tail_skip = 0.0f;         // 0.0 = 100% lossless; e.g. 0.06 skips cold VRAM misses with weight < 0.06
    std::string hc_quant = "q8";        // "q8" (default, lossless), "q4" (-300 MiB opt-in), "bf16"
    std::string draft_model_path;       // Optional compact GGUF draft model for speculative decoding
    std::string eagle3_model_path;      // Optional Muse-Glimmer EAGLE-3 GGUF drafter (--eagle3-model)
    std::string mtp1_model_path;        // Optional Muse-Glimmer MTP-1 GGUF head (--mtp1-model)
    bool enable_dflash2 = true;         // Auto-enable DFlash-2 when available (--no-dflash2 to disable)
    bool log_prefix_diff = false;       // --log-prefix-diff -> NEFON_PREFIX_DIFF_LOG=1
    std::string log_format = "text";    // --log-format text|json -> NEFON_LOG_FORMAT
    std::string mmproj_path;            // Optional GGUF multimodal vision projector (mmproj-*.gguf)
    int photon_compress = 0;            // 0 = default (4); 2, 4, or 8 for Qwen4Exp Post-L2 PHOTON

    // Offline exact FP32 logit / perplexity evaluation mode (--eval-logits)
    std::string eval_logits_path;       // Input prompts JSONL path (non-empty enables offline eval mode)
    std::string eval_logits_out;        // Output NFLG v1 binary file path (--out)
    int eval_logits_topk = 0;           // 0 = full dense FP32 vocab (default), >0 = exact top-K FP32 + FP64 LSE
    bool eval_ppl = false;              // Also compute exact teacher-forced per-token logprobs (PPL)
};

inline void apply_serve_cli_env(const ServeCliOptions& opt) {
    auto set_i = [](const char* k, int v) {
        std::string s = std::to_string(v);
        setenv(k, s.c_str(), 1);
    };
    auto set_f = [](const char* k, float v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4g", static_cast<double>(v));
        setenv(k, buf, 1);
    };

    // 1. Apply high-level profile presets first (explicit individual flags override these below)
    if (opt.prefill_profile == "default") {
        setenv("HF_PREFILL_CHUNK", "1024", 1);
        setenv("HF_EXL3_CUBLAS", "0", 1);
        setenv("HF_MOE_FUSED_GATHER", "0", 1);
        setenv("HF_PHOTON_DSA", "0", 1);
        unsetenv("NEFON_INK2_PHOTON");
    } else if (opt.prefill_profile == "lossless") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        unsetenv("NEFON_INK2_PHOTON");
    } else if (opt.prefill_profile == "photon") {
        setenv("NEFON_INK2_PHOTON", "1", 1);
    } else if (opt.prefill_profile == "photon-dsa") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        setenv("HF_PHOTON_DSA", "1", 1);
        setenv("NEFON_INK2_PHOTON", "1", 1);
    } else if (opt.prefill_profile == "photon-dsa-fast") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        setenv("HF_PHOTON_DSA", "1", 1);
        setenv("HF_PHOTON_DSA_MIN_TAIL", "12288", 1);
        setenv("HF_PHOTON_DSA_BUDGET", "72", 1);
        setenv("HF_PHOTON_DSA_TURN_BUDGET", "72", 1);
        setenv("HF_PHOTON_DSA_MAX_COH", "2", 1);
        setenv("HF_PHOTON_COMP_BIAS", "2.0", 1);
        setenv("NEFON_INK2_PHOTON", "1", 1);
    }
    if (opt.photon_threshold_explicit) {
        set_i("NEFON_INK2_PHOTON_THRESHOLD", opt.ecfg.photon_threshold);
    }

    // 2. Apply explicit individual CLI overrides
    if (opt.log_prefix_diff)            setenv("NEFON_PREFIX_DIFF_LOG", "1", 1);
    if (opt.log_format == "json")       setenv("NEFON_LOG_FORMAT", "json", 1);
    if (opt.prefill_chunk > 0)          set_i("HF_PREFILL_CHUNK", opt.prefill_chunk);
    if (opt.exl3_cublas_mode >= 0) {
        set_i("HF_EXL3_CUBLAS", opt.exl3_cublas_mode);
        setenv("HF_EXL3_CUBLAS_EXPLICIT", "1", 1);
    }
    if (opt.moe_fused_gather >= 0)      set_i("HF_MOE_FUSED_GATHER", opt.moe_fused_gather);
    if (opt.moe_tile_m > 0)             set_i("HF_MOE_TILE_M", opt.moe_tile_m);
    if (opt.photon_dsa >= 0)            set_i("HF_PHOTON_DSA", opt.photon_dsa);
    if (opt.photon_dsa_min_tail >= 0)   set_i("HF_PHOTON_DSA_MIN_TAIL", opt.photon_dsa_min_tail);
    if (opt.photon_dsa_budget >= 0)     set_i("HF_PHOTON_DSA_BUDGET", opt.photon_dsa_budget);
    if (opt.photon_dsa_turn_budget >= 0) set_i("HF_PHOTON_DSA_TURN_BUDGET", opt.photon_dsa_turn_budget);
    if (opt.photon_dsa_max_coh >= 0)    set_i("HF_PHOTON_DSA_MAX_COH", opt.photon_dsa_max_coh);
    if (opt.photon_comp_bias >= 0.0f)   set_f("HF_PHOTON_COMP_BIAS", opt.photon_comp_bias);
    if (opt.photon_v4_mask >= 0)        set_i("HF_PHOTON_V4_MASK", opt.photon_v4_mask);
    if (opt.photon_dsa_debug > 0)       setenv("HF_PHOTON_DSA_DEBUG", "1", 1);
    else if (opt.photon_dsa_debug == 0) unsetenv("HF_PHOTON_DSA_DEBUG");
    if (!opt.ecfg.kv_cache_mode.empty() && opt.ecfg.kv_cache_mode != "int8") {
        setenv("NEFON_KV_CACHE", opt.ecfg.kv_cache_mode.c_str(), 1);
        if (opt.ecfg.kv_cache_mode == "fixed-frame" || opt.ecfg.kv_cache_mode == "fixed_frame") {
            setenv("NEFON_FIXED_FRAME_KV", "1", 1);
        }
    }
}

inline void apply_serve_config_json(const nlohmann::json& j, ServeCliOptions& opt) {
    if (!j.is_object()) throw std::invalid_argument("--config JSON root must be an object");
    if (j.contains("model") && j["model"].is_string()) opt.model_dir = j["model"].get<std::string>();
    if (j.contains("model_id") && j["model_id"].is_string()) opt.scfg.model_id = j["model_id"].get<std::string>();
    else if (j.contains("alias") && j["alias"].is_string()) opt.scfg.model_id = j["alias"].get<std::string>();
    if (j.contains("host") && j["host"].is_string()) opt.scfg.host = j["host"].get<std::string>();
    if (j.contains("port") && j["port"].is_number_integer()) opt.scfg.port = j["port"].get<int>();
    if (j.contains("device") && j["device"].is_number_integer()) {
        opt.ecfg.device_id = j["device"].get<int>();
        opt.scfg.device_id = opt.ecfg.device_id;
    }
    if (j.contains("preset") && j["preset"].is_string()) opt.preset = j["preset"].get<std::string>();
    if (j.contains("prefill_profile") && j["prefill_profile"].is_string()) {
        opt.prefill_profile = j["prefill_profile"].get<std::string>();
    }
    const std::string kv_key = j.contains("kv_cache") ? "kv_cache" : (j.contains("kv") ? "kv" : "");
    if (!kv_key.empty() && j[kv_key].is_string()) {
        opt.ecfg.kv_cache_mode = j[kv_key].get<std::string>();
        opt.kv_cache_explicit = true;
    }
    if (j.contains("max_context") && j["max_context"].is_number_integer()) {
        opt.scfg.max_context_override = j["max_context"].get<int>();
    }
    if (j.contains("max_batch") && j["max_batch"].is_number_integer()) {
        opt.ecfg.max_batch_slots = std::clamp(j["max_batch"].get<int>(), 1, 32);
    }
    if (j.contains("vram_arena_mib") && j["vram_arena_mib"].is_number_integer()) {
        opt.ecfg.vram_arena_mib = static_cast<size_t>(std::max(0, j["vram_arena_mib"].get<int>()));
        opt.ecfg.vram_arena_explicit = true;
        opt.vram_arena_explicit = true;
    }
    if (j.contains("moe_ram_gib") && j["moe_ram_gib"].is_number_integer()) {
        opt.ecfg.moe_ram_gib = static_cast<size_t>(std::max(0, j["moe_ram_gib"].get<int>()));
    }
    if (j.contains("prefix_ring_gib") && j["prefix_ring_gib"].is_number_integer()) {
        opt.ecfg.prefix_ring_gib = static_cast<size_t>(std::max(0, j["prefix_ring_gib"].get<int>()));
    }
    if (j.contains("prefix_ring_file") && j["prefix_ring_file"].is_string()) {
        opt.ecfg.prefix_ring_file = j["prefix_ring_file"].get<std::string>();
        opt.ecfg.alloc_prefix_ring = true;
    }
    if (j.contains("prefix_spill_dir") && j["prefix_spill_dir"].is_string()) {
        opt.ecfg.prefix_spill_dir = j["prefix_spill_dir"].get<std::string>();
    }
    if (j.contains("prefix_spill_gib") && j["prefix_spill_gib"].is_number_integer()) {
        opt.ecfg.prefix_spill_gib = static_cast<size_t>(std::max(1, j["prefix_spill_gib"].get<int>()));
    }
    if (j.contains("tier2_kv") && j["tier2_kv"].is_boolean()) {
        opt.ecfg.alloc_tier2_cold_kv = j["tier2_kv"].get<bool>();
    }
    if (j.contains("vram_kv_cap") && j["vram_kv_cap"].is_number_integer()) {
        opt.ecfg.vram_kv_cap_override = std::max(0, j["vram_kv_cap"].get<int>());
    }
    if (j.contains("persist_cache") && j["persist_cache"].is_boolean()) {
        opt.ecfg.session_resume = j["persist_cache"].get<bool>();
    }
    if (j.contains("lora") && j["lora"].is_string()) opt.ecfg.lora_dir = j["lora"].get<std::string>();
    if (j.contains("lora_scale") && j["lora_scale"].is_number()) opt.ecfg.lora_scale = j["lora_scale"].get<float>();
    if (j.contains("web_tools") && j["web_tools"].is_boolean()) {
        const bool wt = j["web_tools"].get<bool>();
        opt.scfg.web_fetch_enabled = wt;
        opt.scfg.web_search_enabled = wt;
    }
    if (j.contains("think_budget") && j["think_budget"].is_number_integer()) {
        opt.scfg.think_budget = j["think_budget"].get<int>();
    }
    if (j.contains("mmproj") && j["mmproj"].is_string()) {
        opt.mmproj_path = j["mmproj"].get<std::string>();
    }
    if (j.contains("vision") && j["vision"].is_boolean()) {
        opt.scfg.vision_enabled = j["vision"].get<bool>();
    }
    if (j.contains("vision_max_pixels") && j["vision_max_pixels"].is_number_integer()) {
        opt.scfg.vision_max_pixels = std::clamp<int64_t>(j["vision_max_pixels"].get<int64_t>(), 1024, 16777216);
    }
    if (j.contains("vision_min_pixels") && j["vision_min_pixels"].is_number_integer()) {
        opt.scfg.vision_min_pixels = std::clamp<int64_t>(j["vision_min_pixels"].get<int64_t>(), 1024, 16777216);
    }
    if (j.contains("vision_max_attachments") && j["vision_max_attachments"].is_number_integer()) {
        opt.scfg.vision_max_attachments = std::max(1, j["vision_max_attachments"].get<int>());
    }
}

inline void apply_serve_preset(ServeCliOptions& opt, double detected_vram_gib = 0.0) {
    std::string p = opt.preset;
    if (p.empty()) return;
    if (p == "auto") {
        if (detected_vram_gib > 0.0 && detected_vram_gib <= 17.5) p = "low-vram";
        else p = "balanced";
    }
    if (p == "low-vram") {
        if (opt.prefill_profile.empty()) opt.prefill_profile = "photon-dsa";
        if (!opt.kv_cache_explicit) opt.ecfg.kv_cache_mode = "kvarn-k4v4";
        if (opt.scfg.max_context_override <= 0) opt.scfg.max_context_override = 131072;
    } else if (p == "balanced") {
        if (opt.prefill_profile.empty()) opt.prefill_profile = "photon-dsa";
        if (!opt.kv_cache_explicit) opt.ecfg.kv_cache_mode = "int8";
    } else if (p == "long-context") {
        if (opt.prefill_profile.empty()) opt.prefill_profile = "photon-dsa";
        if (!opt.kv_cache_explicit) opt.ecfg.kv_cache_mode = "kvarn-k4v4";
        if (opt.scfg.max_context_override <= 0) opt.scfg.max_context_override = 524288;
    } else {
        throw std::invalid_argument("--preset must be one of: balanced, long-context, low-vram, auto");
    }
}

inline ServeCliOptions parse_serve_cli(int argc, const char* const* argv) {
    ServeCliOptions opt;
    // Pre-pass for --config so explicit CLI flags always override config file entries.
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config") {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --config");
            opt.config_path = argv[++i];
            std::ifstream cf(opt.config_path);
            if (!cf) throw std::invalid_argument("cannot open --config file: " + opt.config_path);
            nlohmann::json j = nlohmann::json::parse(cf);
            apply_serve_config_json(j, opt);
        }
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--version") {
            opt.show_version = true;
            return opt;
        }
        else if (a == "--doctor") {
            opt.run_doctor = true;
        }
        else if (a == "--list-models") opt.list_models = true;
        else if (a == "--dry-run") opt.dry_run = true;
        else if (a == "--init-config") opt.init_config = true;
        else if (a == "--interactive") opt.interactive = true;
        else if (a == "--install-service") opt.install_service = true;
        else if (a == "--inspect-model") opt.inspect_model = true;
        else if (a == "--eval-logits") opt.eval_logits_path = next();
        else if (a == "--out") opt.eval_logits_out = next();
        else if (a == "--eval-logits-topk") {
            int k = std::stoi(next());
            if (k < 0) throw std::invalid_argument("--eval-logits-topk must be >= 0 (0 = full dense vocab)");
            opt.eval_logits_topk = k;
        }
        else if (a == "--eval-ppl") opt.eval_ppl = true;
        else if (a == "--save-preset") opt.save_preset_path = next();
        else if (a == "--config") { (void)next(); }
        else if (a == "--preset") {
            std::string p = next();
            if (p != "balanced" && p != "long-context" && p != "low-vram" && p != "auto")
                throw std::invalid_argument("--preset must be one of: balanced, long-context, low-vram, auto");
            opt.preset = p;
        }
        else if (a == "--model" || a == "-m") opt.model_dir = next();
        else if (a == "--host") opt.scfg.host = next();
        else if (a == "--port") opt.scfg.port = std::stoi(next());
        else if (a == "--model-id") opt.scfg.model_id = next();
        else if (a == "--device") { int d = std::stoi(next()); opt.ecfg.device_id = d; opt.scfg.device_id = d; }
        else if (a == "--no-prefix-ring") opt.ecfg.alloc_prefix_ring = false;
        else if (a == "--prefix-ring-gib") opt.ecfg.prefix_ring_gib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--prefix-ring-file") { opt.ecfg.prefix_ring_file = next(); opt.ecfg.alloc_prefix_ring = true; }
        else if (a == "--mmap-ngram") opt.ecfg.mmap_ngram = true;
        else if (a == "--prefix-kv-pct") {
            int pct = std::stoi(next());
            if (pct < 50 || pct > 92) throw std::invalid_argument("--prefix-kv-pct must be in [50, 92]");
            opt.ecfg.prefix_kv_pct = pct;
        }
        else if (a == "--prefix-spill-dir") opt.ecfg.prefix_spill_dir = next();
        else if (a == "--prefix-spill-gib") {
            size_t gib = static_cast<size_t>(std::stoull(next()));
            if (gib < 1) throw std::invalid_argument("--prefix-spill-gib must be >= 1");
            opt.ecfg.prefix_spill_gib = gib;
        }
        // --ssd-kv-dir / --ssd-kv-gib are the 3-tier research names of the L3 spillover (same mechanism).
        else if (a == "--ssd-kv-dir") opt.ecfg.prefix_spill_dir = next();
        else if (a == "--ssd-kv-gib") {
            size_t gib = static_cast<size_t>(std::stoull(next()));
            if (gib < 1) throw std::invalid_argument("--ssd-kv-gib must be >= 1");
            opt.ecfg.prefix_spill_gib = gib;
        }
        else if (a == "--tier2-kv") opt.ecfg.alloc_tier2_cold_kv = true;
        else if (a == "--tier2-max-tokens") opt.ecfg.tier2_max_tokens = std::stoi(next());
        else if (a == "--t2-cache-blks") opt.ecfg.t2_cache_blks = std::stoi(next());
        else if (a == "--t2-idx-fp16") { opt.ecfg.t2_idx_int8 = false; opt.ecfg.t2_idx_explicit = true; }
        else if (a == "--t2-idx-int8") { opt.ecfg.t2_idx_int8 = true; opt.ecfg.t2_idx_explicit = true; }
        else if (a == "--min-vram") opt.ecfg.min_vram = true;
        else if (a == "--mtp") opt.ecfg.load_mtp = true;
        else if (a == "--mtp-model") { opt.ecfg.load_mtp = true; opt.ecfg.mtp_model_path = next(); }
        else if (a == "--dfly2") { opt.ecfg.load_dfly2 = true; opt.ecfg.dfly2_path = next(); }
        else if (a == "--dflash2") { opt.ecfg.load_dflash2 = true; opt.ecfg.dflash2_path = next(); }
        else if (a == "--no-dflash2") { opt.enable_dflash2 = false; }
        else if (a == "--draft-k") { opt.ecfg.dfly2_draft_k = std::stoi(next()); opt.ecfg.dfly2_draft_k_explicit = true; }
        else if (a == "--no-ngram-draft") { opt.ecfg.ngram_draft = false; opt.scfg.ngram_draft = false; }
        else if (a == "--photon") { opt.ecfg.load_photon = true; opt.ecfg.photon_path = next(); }
        else if (a == "--lora") opt.ecfg.lora_dir = next();
        else if (a == "--lora-scale") {
            float sc = std::stof(next());
            if (!(sc >= 0.0f && sc <= 8.0f)) throw std::invalid_argument("--lora-scale must be in [0.0, 8.0]");
            opt.ecfg.lora_scale = sc;
        }
        else if (a == "--photon-threshold") {
            int thr = std::stoi(next());
            if (thr < 1) throw std::invalid_argument("--photon-threshold must be >= 1");
            opt.ecfg.photon_threshold = thr;
            opt.photon_threshold_explicit = true;
        }
        else if (a == "--photon-front-exact") opt.ecfg.photon_front_exact = std::stoi(next());
        else if (a == "--photon-tail-exact") {
            int te = std::stoi(next());
            if (te < 0 || (te > 0 && te < 256)) {
                throw std::invalid_argument("--photon-tail-exact must be 0 or >= 256");
            }
            opt.ecfg.photon_tail_exact = te;
        }
        else if (a == "--photon-entropy-gate") opt.ecfg.photon_entropy_gate = true;
        else if (a == "--no-photon-entropy-gate") opt.ecfg.photon_entropy_gate = false;
        else if (a == "--photon-entropy-tau-mid") {
            float v = std::stof(next());
            if (!(v >= 0.0f && v <= 4.0f)) throw std::invalid_argument("--photon-entropy-tau-mid must be in [0.0, 4.0]");
            opt.ecfg.photon_entropy_tau_mid = v;
        }
        else if (a == "--photon-entropy-tau-high") {
            float v = std::stof(next());
            if (!(v >= 0.0f && v <= 4.0f)) throw std::invalid_argument("--photon-entropy-tau-high must be in [0.0, 4.0]");
            opt.ecfg.photon_entropy_tau_high = v;
        }
        else if (a == "--photon-lazy-bursts") {
            int lb = std::stoi(next());
            if (lb < 0) throw std::invalid_argument("--photon-lazy-bursts must be >= 0");
            opt.ecfg.photon_lazy_bursts = lb;
        }
        else if (a == "--photon-lazy-tiles") {
            int lt = std::stoi(next());
            if (lt < 1) throw std::invalid_argument("--photon-lazy-tiles must be >= 1");
            opt.ecfg.photon_lazy_tiles = lt;
        }
        else if (a == "--photon-mode-b") opt.ecfg.photon_mode_b = true;
        else if (a == "--photon-c") {
            int pc = std::stoi(next());
            if (pc != 2 && pc != 4 && pc != 8) {
                throw std::invalid_argument("--photon-c must be 2, 4, or 8");
            }
            opt.photon_compress = pc;
        }
        else if (a == "--prefill-profile") {
            std::string p = next();
            if (p != "default" && p != "lossless" && p != "photon" && p != "photon-dsa" && p != "photon-dsa-fast") {
                throw std::invalid_argument("--prefill-profile must be one of: default, lossless, photon, photon-dsa, photon-dsa-fast");
            }
            opt.prefill_profile = p;
        }
        else if (a == "--prefill-chunk") {
            int ch = std::stoi(next());
            if (ch < 64 || ch > 16384) throw std::invalid_argument("--prefill-chunk must be in [64, 16384]");
            opt.prefill_chunk = ch;
            opt.ecfg.max_prefill_chunk = std::min(ch, 4096);
        }
        else if (a == "--exl3-cublas") {
            int m = std::stoi(next());
            if (m < 0 || m > 3) throw std::invalid_argument("--exl3-cublas must be 0..3");
            opt.exl3_cublas_mode = m;
        }
        else if (a == "--moe-fused-gather") opt.moe_fused_gather = 1;
        else if (a == "--no-moe-fused-gather") opt.moe_fused_gather = 0;
        else if (a == "--moe-tile-m") {
            int tm = std::stoi(next());
            if (tm != 16 && tm != 32 && tm != 64) throw std::invalid_argument("--moe-tile-m must be 16, 32, or 64");
            opt.moe_tile_m = tm;
        }
        else if (a == "--photon-dsa") opt.photon_dsa = 1;
        else if (a == "--no-photon-dsa") opt.photon_dsa = 0;
        else if (a == "--photon-dsa-min-tail") {
            int mt = std::stoi(next());
            if (mt < 0) throw std::invalid_argument("--photon-dsa-min-tail must be >= 0");
            opt.photon_dsa_min_tail = mt;
        }
        else if (a == "--photon-dsa-budget") {
            int b = std::stoi(next());
            if (b < 0) throw std::invalid_argument("--photon-dsa-budget must be >= 0");
            opt.photon_dsa_budget = b;
        }
        else if (a == "--photon-dsa-turn-budget") {
            int tb = std::stoi(next());
            if (tb < 0) throw std::invalid_argument("--photon-dsa-turn-budget must be >= 0");
            opt.photon_dsa_turn_budget = tb;
        }
        else if (a == "--photon-dsa-max-coh") {
            int mc = std::stoi(next());
            if (mc < 1) throw std::invalid_argument("--photon-dsa-max-coh must be >= 1");
            opt.photon_dsa_max_coh = mc;
        }
        else if (a == "--photon-comp-bias") {
            float cb = std::stof(next());
            if (cb < 0.0f) throw std::invalid_argument("--photon-comp-bias must be >= 0");
            opt.photon_comp_bias = cb;
        }
        else if (a == "--photon-v4-mask") opt.photon_v4_mask = 1;
        else if (a == "--no-photon-v4-mask") opt.photon_v4_mask = 0;
        else if (a == "--photon-dsa-debug") opt.photon_dsa_debug = 1;
        else if (a == "--vram-kv-cap") opt.ecfg.vram_kv_cap_override = std::stoi(next());
        else if (a == "--vram-arena-mib") {
            size_t mib = static_cast<size_t>(std::stoull(next()));
            if (mib == 0) throw std::invalid_argument("--vram-arena-mib must be > 0");
            opt.ecfg.vram_arena_mib = mib;
            opt.ecfg.vram_arena_explicit = true;
            opt.vram_arena_explicit = true;  // keep ServeCliOptions flag in sync for main_serve.cpp arena sizing
        }
        else if (a == "--moe-ram-gib") opt.ecfg.moe_ram_gib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--moe-cache-fit") opt.ecfg.moe_cache_fit = true;
        else if (a == "--moe-cache-mib") opt.ecfg.moe_cache_mib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--kv-min-tokens") opt.ecfg.kv_min_tokens = std::stoi(next());
        else if (a == "--moe-fill-ctas") opt.ecfg.moe_fill_ctas = std::stoi(next());
        else if (a == "--vram-experts") {
            int ve = std::stoi(next());
            if (ve < 0 || ve > ModelConfig::NUM_EXPERTS) {
                throw std::invalid_argument("--vram-experts must be in [0, 256]");
            }
            opt.ecfg.vram_experts = ve;
            opt.ecfg.vram_experts_explicit = true;
        }
        else if (a == "--hot-experts") opt.ecfg.hot_experts_path = next();
        else if (a == "--prefix-spill-compact") opt.ecfg.prefix_spill_compact = true;
        else if (a == "--no-prefix-spill-compact") opt.ecfg.prefix_spill_compact = false;
        else if (a == "--prefix-spill-compact-ratio") {
            int r = std::stoi(next());
            if (r != 4 && r != 8) {
                throw std::invalid_argument("--prefix-spill-compact-ratio must be 4 or 8");
            }
            opt.ecfg.prefix_spill_compact = true;
            opt.ecfg.prefix_spill_compact_ratio = r;
        }
        else if (a == "--prefix-spill-compact-min-hits") {
            int mh = std::stoi(next());
            if (mh < 0) throw std::invalid_argument("--prefix-spill-compact-min-hits must be >= 0");
            opt.ecfg.prefix_spill_compact_min_hits = mh;
        }
        else if (a == "--prefix-spill-compact-cos") {
            float c = std::stof(next());
            if (!(c >= 0.0f && c <= 1.0f)) throw std::invalid_argument("--prefix-spill-compact-cos must be in [0.0, 1.0]");
            opt.ecfg.prefix_spill_compact_cos = c;
        }
        else if (a == "--moe-tail-skip") {
            float ts = std::stof(next());
            if (!(ts >= 0.0f) || ts > 0.5f) throw std::invalid_argument("--moe-tail-skip must be in [0.0, 0.5]");
            opt.moe_tail_skip = ts;
        }
        else if (a == "--hc-quant") {
            std::string q = next();
            if (q != "q8" && q != "q4" && q != "bf16") {
                throw std::invalid_argument("--hc-quant must be one of: q8, q4, bf16");
            }
            opt.hc_quant = q;
        }
        else if (a == "--draft-model") opt.draft_model_path = next();
        else if (a == "--draft-corpus") opt.scfg.draft_corpus_path = next();
        else if (a == "--eagle3-model") opt.eagle3_model_path = next();
        else if (a == "--mtp1-model") opt.mtp1_model_path = next();
        else if (a == "--mmproj") opt.mmproj_path = next();
        else if (a == "--max-context") opt.scfg.max_context_override = std::stoi(next());
        else if (a == "--default-max-tokens") {
            int dmt = std::stoi(next());
            if (dmt < 1) throw std::invalid_argument("--default-max-tokens must be >= 1");
            opt.scfg.default_max_tokens = dmt;
            if (opt.scfg.cap_max_tokens < dmt) opt.scfg.cap_max_tokens = dmt;
        }
        else if (a == "--cap-max-tokens") {
            int cap = std::stoi(next());
            if (cap < 1) throw std::invalid_argument("--cap-max-tokens must be >= 1");
            opt.scfg.cap_max_tokens = cap;
        }
        else if (a == "--think-budget") opt.scfg.think_budget = std::stoi(next());
        else if (a == "--think-budget-from-effort") opt.scfg.think_budget_from_effort = true;
        else if (a == "--think-budget-ratio") {
            float r = std::stof(next());
            if (!(r >= 0.0f && r <= 0.95f)) throw std::invalid_argument("--think-budget-ratio must be in [0, 0.95]");
            opt.scfg.think_budget_ratio = r;
        }
        else if (a == "--idle-exit-s") {
            int s = std::stoi(next());
            if (s < 0) throw std::invalid_argument("--idle-exit-s must be >= 0");
            opt.scfg.idle_exit_s = s;
        }
        else if (a == "--max-queue") {
            int q = std::stoi(next());
            if (q < 0) throw std::invalid_argument("--max-queue must be >= 0");
            opt.scfg.max_queue = q;
        }
        else if (a == "--log-prefix-diff") opt.log_prefix_diff = true;
        else if (a == "--log-format") {
            std::string f = next();
            if (f != "text" && f != "json") throw std::invalid_argument("--log-format must be text or json");
            opt.log_format = f;
        }
        else if (a == "--no-vision") opt.scfg.vision_enabled = false;
        else if (a == "--vision-max-attachments") {
            int n = std::stoi(next());
            if (n < 1) throw std::invalid_argument("--vision-max-attachments must be >= 1");
            opt.scfg.vision_max_attachments = n;
        }
        else if (a == "--vision-max-pixels") {
            long long n = std::stoll(next());
            if (n < 1024 || n > 16777216) throw std::invalid_argument("--vision-max-pixels must be in [1024, 16777216]");
            opt.scfg.vision_max_pixels = n;
        }
        else if (a == "--vision-min-pixels") {
            long long n = std::stoll(next());
            if (n < 1024 || n > 16777216) throw std::invalid_argument("--vision-min-pixels must be in [1024, 16777216]");
            opt.scfg.vision_min_pixels = n;
        }
        else if (a == "--vision-video-side") {
            int n = std::stoi(next());
            if (n < 128 || n > 4096) throw std::invalid_argument("--vision-video-side must be in [128, 4096]");
            opt.scfg.vision_video_side = n;
        }
        else if (a == "--vision-video-fps") {
            double f = std::stod(next());
            if (!(f >= 0.0) || f > 60.0) throw std::invalid_argument("--vision-video-fps must be in [0, 60]");
            opt.scfg.vision_video_fps = f;
        }
        else if (a == "--vision-allow-http") opt.scfg.vision_allow_http = true;
        else if (a == "--vision-allow-local-files") opt.scfg.vision_allow_local_files = true;
        else if (a == "--web-tools") { opt.scfg.web_fetch_enabled = true; opt.scfg.web_search_enabled = true; }
        else if (a == "--no-web-tools") { opt.scfg.web_fetch_enabled = false; opt.scfg.web_search_enabled = false; }
        else if (a == "--web-search") opt.scfg.web_search_enabled = true;
        else if (a == "--no-web-search") opt.scfg.web_search_enabled = false;
        else if (a == "--ext-tools") opt.scfg.ext_tools_path = next();
        else if (a == "--session-resume" || a == "--persist-cache") opt.ecfg.session_resume = true;
        else if (a == "--memory-dir") opt.scfg.memory_dir = next();
        else if (a == "--memory-acl") opt.scfg.memory_acl = next();
        else if (a == "--memory-acl-strict-chat") opt.scfg.memory_acl_strict_chat = true;
        else if (a == "--max-batch") {
            int mb = std::stoi(next());
            if (mb < 1 || mb > 32) throw std::invalid_argument("--max-batch must be in [1, 32]");
            opt.ecfg.max_batch_slots = mb;
        }
        else if (a == "--kv-cache" || a == "--kv-mode") {
            std::string v = next();
            if (v != "int8" && v != "kvarn-k4v2" && v != "kvarn_k4v2_g128" && v != "k4v2" &&
                v != "kvarn-k4v4" && v != "kvarn_k4v4_g128" && v != "k4v4" &&
                v != "fixed-frame" && v != "fixed_frame") {
                throw std::invalid_argument("--kv-cache must be int8, kvarn-k4v2, kvarn-k4v4, or fixed-frame");
            }
            opt.ecfg.kv_cache_mode = v;
            opt.kv_cache_explicit = true;
        }
        else if (a == "--help" || a == "-h") {
            opt.show_help = true;
            return opt;
        }
        else {
            opt.unknown_flags.push_back(a);
        }
    }
    // Opt-in --min-vram preset: activates minimal-VRAM 500K context mode (Tier-2 DRAM + INT8 idx + tight arena)
    // without changing any defaults when --min-vram is NOT passed.
    if (opt.ecfg.min_vram) {
        opt.ecfg.alloc_tier2_cold_kv = true;
        if (!opt.ecfg.t2_idx_explicit) opt.ecfg.t2_idx_int8 = true;
        if (opt.ecfg.tier2_max_tokens <= 0) opt.ecfg.tier2_max_tokens = 512000;
        if (opt.ecfg.vram_kv_cap_override <= 0) opt.ecfg.vram_kv_cap_override = 2048;
        if (opt.ecfg.t2_cache_blks < 0) opt.ecfg.t2_cache_blks = 12288;
    }
    if (!opt.preset.empty() && opt.preset != "auto") {
        apply_serve_preset(opt);
    }
    opt.scfg.photon_threshold = opt.ecfg.photon_threshold;
    if (opt.scfg.vision_min_pixels > opt.scfg.vision_max_pixels)
        throw std::invalid_argument("--vision-min-pixels must not exceed --vision-max-pixels");
    if (!opt.ecfg.prefix_ring_file.empty() && !opt.ecfg.prefix_spill_dir.empty())
        throw std::invalid_argument("--prefix-ring-file and --prefix-spill-dir are mutually exclusive");

    // Env override: NEFON_MOE_CACHE_FIT=0 forces off; NEFON_MOE_CACHE_FIT=1 forces on
    if (const char* env_fit = std::getenv("NEFON_MOE_CACHE_FIT")) {
        const bool enable = (std::strcmp(env_fit, "0") != 0 &&
                             std::strcmp(env_fit, "false") != 0 &&
                             std::strcmp(env_fit, "OFF") != 0);
        opt.ecfg.moe_cache_fit = enable;
        if (!enable) {
            opt.ecfg.moe_cache_mib = 0;
        }
    }

    if (!opt.eval_logits_path.empty() && opt.eval_logits_out.empty())
        throw std::invalid_argument("--eval-logits requires --out <logits.bin>");
    if (opt.eval_logits_path.empty() && !opt.eval_logits_out.empty())
        throw std::invalid_argument("--out requires --eval-logits <prompts.jsonl>");
    return opt;
}

inline void print_serve_usage() {
    std::printf("Usage: nefon-serve [--config <file.json>] [--preset <balanced|long-context|low-vram|auto>] [--save-preset <file.json>] [--doctor] [--list-models] [--dry-run] [--inspect-model] [--init-config [--interactive]] [--install-service] --model <dir> [--host 127.0.0.1] [--port 8902] "
                "[--model-id <name>] [--device 0] [--vram-arena-mib 24256] "
                "[--no-prefix-ring] [--prefix-ring-gib 24] [--prefix-ring-file <path>] [--prefix-kv-pct 67] "
                "[--prefix-spill-dir <path>] [--prefix-spill-gib 64] [--prefix-spill-compact] [--prefix-spill-compact-ratio <4|8>] [--mmap-ngram] "
                "[--tier2-kv] [--tier2-max-tokens <tok>] [--t2-cache-blks <N>] [--t2-idx-int8|--t2-idx-fp16] [--min-vram] "
                "[--ssd-kv-dir <path> (= --prefix-spill-dir)] [--ssd-kv-gib <N>] [--mtp] [--mtp-model <path>] [--no-ngram-draft] "
                "[--dfly2 <path.hfd>] [--dflash2 <dir>] [--no-dflash2] [--draft-k 5] [--photon <path.hfp>] [--lora <dir>] [--lora-scale 1.0] "
                "[--photon-threshold 8192] [--photon-front-exact 512] [--photon-lazy-bursts <N>] [--photon-lazy-tiles <N>] [--photon-mode-b] "
                "[--prefill-profile <default|lossless|photon|photon-dsa|photon-dsa-fast>] "
                "[--prefill-chunk <N>] [--exl3-cublas <0..3>] [--moe-fused-gather|--no-moe-fused-gather] [--moe-tile-m <16|32|64>] "
                "[--photon-dsa|--no-photon-dsa] [--photon-dsa-min-tail <tok>] [--photon-dsa-budget <tiles>] "
                "[--photon-dsa-turn-budget <tiles>] [--photon-dsa-max-coh <N>] [--photon-comp-bias <float>] "
                "[--photon-v4-mask|--no-photon-v4-mask] [--photon-dsa-debug] "
                "[--vram-kv-cap <tok>] [--max-context <tok>] [--default-max-tokens 4096] "
                "[--kv-cache <int8|kvarn-k4v2|kvarn-k4v4|fixed-frame>] [--max-batch <1..32>] [--moe-ram-gib <GiB>] "
                "[--moe-cache-fit] [--moe-cache-mib <MiB>] [--kv-min-tokens <N>] [--moe-fill-ctas <N>] "
                "[--vram-experts <0..256>] [--hot-experts <path>] "
                "[--hc-quant <q8|q4|bf16>] [--moe-tail-skip <float>] [--draft-model <path.gguf>] [--draft-corpus <dir>] [--mtp1-model <path.gguf>] "
                "[--think-budget <tok>] [--think-budget-from-effort] [--think-budget-ratio <0..0.95>] [--idle-exit-s <sec>] [--max-queue <N>] [--log-prefix-diff] [--log-format <text|json>] [--session-resume|--persist-cache]\n"
                "       Offline exact FP32 logit / PPL evaluation: [--eval-logits <prompts.jsonl> --out <logits.bin> [--eval-logits-topk <0=full|1024>] [--eval-ppl]]\n"
                "       Web UI tools (off by default): [--web-tools | --no-web-tools] [--web-search | --no-web-search] [--ext-tools <script>]\n"
                "       Multimodal (image/video requests; inline base64 data URIs only by default):\n"
                "       [--no-vision] [--vision-max-attachments 16] [--vision-max-pixels 589824] [--vision-min-pixels 65536]\n"
                "       [--vision-video-side 448] [--vision-video-fps 2] [--vision-allow-http] [--vision-allow-local-files]\n\n"
                "       Images are resized with the checkpoint's smart_resize (sides are multiples of\n"
                "       32, pixel count within [--vision-min-pixels, --vision-max-pixels]); larger budgets read\n"
                "       smaller text but the CPU vision tower's cost grows with the pixel count.\n"
                "       Small images are scaled up to --vision-min-pixels (the checkpoint's floor, 256x256):\n"
                "       raise it (e.g. 230400 = 480x480, so a 448x448 scan gets 265 tokens instead of 196) when\n"
                "       small sharp text must be read; the tower's cost grows with the pixel count.\n"
                "       Videos are sampled at --vision-video-fps (0 = spread 16 frames over the clip),\n"
                "       at most 16 frames per clip; the vision tower cost grows with the frame count.\n");
}

} // namespace hf
