#pragma once

#include "serve_cli.hpp"
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace hf {

struct PreflightReport {
    struct GpuInfo {
        int id = 0;
        std::string name;
        double free_gib = 0.0;
        double total_gib = 0.0;
    };
    bool gpu_ok = false;
    int device_id = 0;
    int gpu_count = 0;
    std::string gpu_name;
    double vram_free_gib = 0.0;
    double vram_total_gib = 0.0;
    double total_vram_free_gib = 0.0;
    double total_vram_total_gib = 0.0;
    std::vector<GpuInfo> gpus;
    double ram_total_gib = 0.0;
    double ram_avail_gib = 0.0;
    uint64_t memlock_soft_bytes = 0;
    uint64_t memlock_hard_bytes = 0;
    bool memlock_unlimited = false;
    bool ffmpeg_found = false;
    std::string ffmpeg_path;
    std::vector<std::string> warnings;
};

inline std::string find_executable_in_path(const char* name, const char* path_override = nullptr) {
    if (!name || !name[0]) return {};
#if defined(_WIN32)
    return {};
#else
    const char* path_env = path_override ? path_override : std::getenv("PATH");
    if (!path_env) return {};
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) dir = ".";
        std::string candidate = dir;
        if (candidate.back() != '/') candidate.push_back('/');
        candidate += name;
        if (::access(candidate.c_str(), X_OK) == 0) {
            return candidate;
        }
    }
    return {};
#endif
}

inline void parse_meminfo_text(const std::string& text, double& total_gib, double& avail_gib) {
    total_gib = 0.0;
    avail_gib = 0.0;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream ls(line.substr(9));
            double kb = 0.0;
            if (ls >> kb) total_gib = kb / (1024.0 * 1024.0);
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream ls(line.substr(13));
            double kb = 0.0;
            if (ls >> kb) avail_gib = kb / (1024.0 * 1024.0);
        }
    }
}

inline PreflightReport run_preflight_checks(int device_id = 0, bool query_gpu = true) {
    PreflightReport r;
    r.device_id = device_id;

    if (query_gpu) {
        int n_devs = 0;
        if (cudaGetDeviceCount(&n_devs) == cudaSuccess && n_devs > 0) {
            r.gpu_count = n_devs;
            for (int d = 0; d < n_devs; ++d) {
                if (cudaSetDevice(d) != cudaSuccess) continue;
                PreflightReport::GpuInfo gi;
                gi.id = d;
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
                    gi.name = prop.name;
                }
                size_t free_b = 0, tot_b = 0;
                if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && tot_b > 0) {
                    gi.free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
                    gi.total_gib = static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0);
                    r.total_vram_free_gib += gi.free_gib;
                    r.total_vram_total_gib += gi.total_gib;
                    if (d == device_id) {
                        r.gpu_ok = true;
                        r.gpu_name = gi.name;
                        r.vram_free_gib = gi.free_gib;
                        r.vram_total_gib = gi.total_gib;
                    }
                    if ((gi.free_gib / gi.total_gib) < 0.80) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "GPU %d has %.2f / %.2f GiB VRAM free (<80%%); other processes may limit KV/arena capacity.",
                                      d, gi.free_gib, gi.total_gib);
                        r.warnings.emplace_back(buf);
                    }
                }
                r.gpus.push_back(std::move(gi));
            }
            (void)cudaSetDevice(device_id);
        } else if (cudaSetDevice(device_id) == cudaSuccess) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
                r.gpu_name = prop.name;
            }
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && tot_b > 0) {
                r.gpu_ok = true;
                r.gpu_count = 1;
                r.vram_free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
                r.vram_total_gib = static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0);
                r.total_vram_free_gib = r.vram_free_gib;
                r.total_vram_total_gib = r.vram_total_gib;
            }
        }
        if (!r.gpu_ok) {
            r.warnings.emplace_back("Unable to query GPU device " + std::to_string(device_id) + " via CUDA/HIP runtime.");
        }
    }

    {
        std::ifstream mf("/proc/meminfo");
        if (mf) {
            std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
            parse_meminfo_text(content, r.ram_total_gib, r.ram_avail_gib);
            if (r.ram_avail_gib > 0.0 && r.ram_avail_gib < 8.0) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "Low available host RAM (%.2f GiB); large models or CPU MoE offload may swap or fail.",
                              r.ram_avail_gib);
                r.warnings.emplace_back(buf);
            }
        }
    }

#if !defined(_WIN32)
    {
        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            if (rl.rlim_cur == RLIM_INFINITY) {
                r.memlock_unlimited = true;
            } else {
                r.memlock_soft_bytes = static_cast<uint64_t>(rl.rlim_cur);
                r.memlock_hard_bytes = (rl.rlim_max == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_max);
                if (r.memlock_soft_bytes < (1ULL << 30)) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "RLIMIT_MEMLOCK is %.1f MiB (<1 GiB); pinned hugepage DMA may be restricted (ulimit -l unlimited).",
                                  static_cast<double>(r.memlock_soft_bytes) / (1024.0 * 1024.0));
                    r.warnings.emplace_back(buf);
                }
            }
        }
    }
#endif

    r.ffmpeg_path = find_executable_in_path("ffmpeg");
    r.ffmpeg_found = !r.ffmpeg_path.empty();
    if (!r.ffmpeg_found) {
        r.warnings.emplace_back("ffmpeg not found on PATH; audio/video multimodal preprocessing will be unavailable.");
    }

    return r;
}

inline void print_preflight_report(const PreflightReport& r, std::FILE* out = stdout) {
    std::fprintf(out, "=== nefon-serve --doctor preflight ===\n");
    if (r.gpu_ok) {
        std::fprintf(out, "GPU[%d]:        %s (%.2f GiB free / %.2f GiB total)\n",
                     r.device_id, r.gpu_name.empty() ? "unknown" : r.gpu_name.c_str(),
                     r.vram_free_gib, r.vram_total_gib);
        if (r.gpu_count > 1) {
            std::fprintf(out, "GPUs Total:    %d devices (%.2f GiB free / %.2f GiB total%s)\n",
                         r.gpu_count, r.total_vram_free_gib, r.total_vram_total_gib,
                         r.gpu_count >= 4 ? ", TP4-ready" : "");
            for (const auto& gi : r.gpus) {
                if (gi.id == r.device_id) continue;
                std::fprintf(out, "  GPU[%d]:      %s (%.2f GiB free / %.2f GiB total)\n",
                             gi.id, gi.name.empty() ? "unknown" : gi.name.c_str(),
                             gi.free_gib, gi.total_gib);
            }
        }
    } else {
        std::fprintf(out, "GPU[%d]:        NOT AVAILABLE\n", r.device_id);
    }
    if (r.ram_total_gib > 0.0) {
        std::fprintf(out, "Host RAM:      %.2f GiB available / %.2f GiB total\n",
                     r.ram_avail_gib, r.ram_total_gib);
    } else {
        std::fprintf(out, "Host RAM:      unavailable\n");
    }
    if (r.memlock_unlimited) {
        std::fprintf(out, "MEMLOCK limit: unlimited\n");
    } else {
        std::fprintf(out, "MEMLOCK limit: %.1f MiB\n",
                     static_cast<double>(r.memlock_soft_bytes) / (1024.0 * 1024.0));
    }
    std::fprintf(out, "ffmpeg:        %s\n", r.ffmpeg_found ? r.ffmpeg_path.c_str() : "not found on PATH");
    if (r.warnings.empty()) {
        std::fprintf(out, "Status:        OK (no warnings)\n");
    } else {
        std::fprintf(out, "Warnings (%zu):\n", r.warnings.size());
        for (const auto& w : r.warnings) {
            std::fprintf(out, "  - %s\n", w.c_str());
        }
    }
}

inline void print_startup_warnings(const PreflightReport& r, std::FILE* out = stderr) {
    for (const auto& w : r.warnings) {
        std::fprintf(out, "[nefon-serve] warning: %s\n", w.c_str());
    }
}

struct DiscoveredModel {
    std::string path;
    std::string format;
    double weight_gib = 0.0;
};

inline double compute_weight_gib(const std::filesystem::path& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t bytes = 0;
    if (fs::is_regular_file(p, ec)) {
        bytes = static_cast<uint64_t>(fs::file_size(p, ec));
    } else if (fs::is_directory(p, ec)) {
        for (const auto& ent : fs::directory_iterator(p, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const auto ext = ent.path().extension().string();
            if (ext == ".safetensors" || ext == ".gguf" || ext == ".hfe" || ext == ".bin") {
                bytes += static_cast<uint64_t>(ent.file_size(ec));
            }
        }
    }
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

inline std::vector<DiscoveredModel> discover_local_models(const std::vector<std::string>& extra_roots = {}) {
    namespace fs = std::filesystem;
    std::vector<fs::path> roots;
    for (const auto& r : extra_roots) roots.emplace_back(r);
    if (extra_roots.empty()) {
        roots.emplace_back("models");
        if (const char* home = std::getenv("HOME"); home && home[0]) {
            fs::path hp(home);
            roots.push_back(hp / "models");
            roots.push_back(hp / ".cache" / "nefon");
            roots.push_back(hp / ".cache" / "huggingface" / "hub");
        }
    }

    std::vector<DiscoveredModel> found;
    std::error_code ec;
    for (const auto& root : roots) {
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        for (const auto& ent : fs::directory_iterator(root, ec)) {
            if (ent.is_regular_file(ec) && ent.path().extension() == ".gguf") {
                found.push_back({ent.path().string(), "gguf", compute_weight_gib(ent.path())});
            } else if (ent.is_directory(ec)) {
                const bool has_cfg = fs::exists(ent.path() / "config.json", ec);
                const double w_gib = compute_weight_gib(ent.path());
                if (has_cfg || w_gib > 0.01) {
                    found.push_back({ent.path().string(), has_cfg ? "dir+config" : "dir", w_gib});
                }
            }
        }
    }
    return found;
}

inline void print_discovered_models(const std::vector<DiscoveredModel>& models,
                                    double vram_total_gib,
                                    std::FILE* out = stdout) {
    std::fprintf(out, "=== Local Models (%zu found) ===\n", models.size());
    if (models.empty()) {
        std::fprintf(out, "No models found in ./models, ~/models, ~/.cache/nefon, or ~/.cache/huggingface/hub.\n");
        return;
    }
    for (const auto& m : models) {
        const char* fit = (vram_total_gib <= 0.0) ? "unknown"
                        : (m.weight_gib <= vram_total_gib * 0.85 ? "fits-vram"
                        : (m.weight_gib <= vram_total_gib * 1.05 ? "tight" : "offload-needed"));
        std::fprintf(out, "  %-10s %6.2f GiB  [%s]  %s\n",
                     m.format.c_str(), m.weight_gib, fit, m.path.c_str());
    }
}

struct ModelInspection {
    std::string path;
    std::string format;
    double weight_gib = 0.0;
    double companion_gib = 0.0;
    int max_position_embeddings = 0;
    std::string model_type;
    std::vector<std::string> companions;
};

inline ModelInspection inspect_model_dir(const std::string& model_path) {
    namespace fs = std::filesystem;
    ModelInspection info;
    info.path = model_path;
    std::error_code ec;
    fs::path mp(model_path);
    if (fs::is_regular_file(mp, ec)) {
        info.format = mp.extension().string();
        info.weight_gib = compute_weight_gib(mp);
        mp = mp.parent_path();
    } else if (fs::is_directory(mp, ec)) {
        info.format = fs::exists(mp / "config.json", ec) ? "dir+config" : "dir";
        info.weight_gib = compute_weight_gib(mp);
        std::ifstream cf(mp / "config.json");
        if (cf) {
            std::string txt((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            auto find_int = [&](const std::string& key) -> int {
                auto pos = txt.find("\"" + key + "\"");
                if (pos == std::string::npos) return 0;
                pos = txt.find(':', pos);
                if (pos == std::string::npos) return 0;
                while (pos + 1 < txt.size() && (txt[pos + 1] == ' ' || txt[pos + 1] == '\t')) ++pos;
                try { return std::stoi(txt.substr(pos + 1)); } catch (...) { return 0; }
            };
            auto find_str = [&](const std::string& key) -> std::string {
                auto pos = txt.find("\"" + key + "\"");
                if (pos == std::string::npos) return {};
                pos = txt.find(':', pos);
                if (pos == std::string::npos) return {};
                auto q1 = txt.find('"', pos + 1);
                if (q1 == std::string::npos) return {};
                auto q2 = txt.find('"', q1 + 1);
                if (q2 == std::string::npos) return {};
                return txt.substr(q1 + 1, q2 - q1 - 1);
            };
            info.max_position_embeddings = find_int("max_position_embeddings");
            info.model_type = find_str("model_type");
        }
    }
    if (!mp.empty() && fs::is_directory(mp, ec)) {
        for (const auto& ent : fs::directory_iterator(mp, ec)) {
            const std::string fn = ent.path().filename().string();
            if (fn.rfind("dflash", 0) == 0 || fn.rfind("mtp", 0) == 0 || fn.rfind("mmproj", 0) == 0) {
                info.companions.push_back(ent.path().string());
                info.companion_gib += compute_weight_gib(ent.path());
            }
        }
    }
    return info;
}

struct VramDryRunPlan {
    double weight_gib = 0.0;
    double companion_gib = 0.0;
    double kv_est_gib = 0.0;
    double scratch_gib = 1.25;
    double total_est_gib = 0.0;
    double vram_free_gib = 0.0;
    double vram_total_gib = 0.0;
    bool fits_free_vram = false;
};

inline VramDryRunPlan estimate_model_vram_plan(const std::string& model_path,
                                               const std::string& kv_mode,
                                               int max_context,
                                               double vram_free_gib,
                                               double vram_total_gib) {
    VramDryRunPlan plan;
    const auto insp = inspect_model_dir(model_path);
    plan.weight_gib = insp.weight_gib;
    plan.companion_gib = insp.companion_gib;
    const int ctx = (max_context > 0) ? max_context : 131072;
    const bool is_4bit_kv = (kv_mode.find("k4") != std::string::npos);
    // Conservative KV estimate: ~16 KiB/tok at int8, ~8 KiB/tok at k4v4/k4v2
    const double gib_per_128k = is_4bit_kv ? 1.0 : 2.0;
    plan.kv_est_gib = gib_per_128k * (static_cast<double>(ctx) / 131072.0);
    plan.total_est_gib = plan.weight_gib + plan.companion_gib + plan.kv_est_gib + plan.scratch_gib;
    plan.vram_free_gib = vram_free_gib;
    plan.vram_total_gib = vram_total_gib;
    plan.fits_free_vram = (vram_free_gib <= 0.0) ? true : (plan.total_est_gib <= vram_free_gib);
    return plan;
}

struct MemorySplitPlan {
    double weight_gib = 0.0;
    double companion_gib = 0.0;
    double vram_free_gib = 0.0;
    double ram_avail_gib = 0.0;
    double disk_free_gib = 0.0;

    size_t vram_arena_mib = 0;
    std::string kv_cache_mode = "int8";
    int max_context = 131072;
    bool enable_tier2_kv = false;
    int vram_kv_cap = 0;

    size_t moe_ram_gib = 0;
    size_t prefix_ring_gib = 0;
    std::string prefix_spill_dir;
    size_t prefix_spill_gib = 0;

    bool fits_with_offload = true;
    std::vector<std::string> notes;
};

inline double get_free_disk_gib(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p = path.empty() ? fs::current_path(ec) : fs::path(path);
    while (!p.empty() && !fs::exists(p, ec)) {
        p = p.parent_path();
    }
    if (p.empty()) p = fs::current_path(ec);
    const auto si = fs::space(p, ec);
    if (ec) return 0.0;
    return static_cast<double>(si.available) / (1024.0 * 1024.0 * 1024.0);
}

inline MemorySplitPlan plan_auto_memory_split(double weight_gib,
                                              double companion_gib,
                                              double vram_free_gib,
                                              double ram_avail_gib,
                                              double disk_free_gib,
                                              int requested_ctx,
                                              const std::string& requested_kv,
                                              const std::string& default_spill_dir) {
    MemorySplitPlan sp;
    sp.weight_gib = weight_gib;
    sp.companion_gib = companion_gib;
    sp.vram_free_gib = vram_free_gib;
    sp.ram_avail_gib = ram_avail_gib;
    sp.disk_free_gib = disk_free_gib;
    sp.max_context = (requested_ctx > 0) ? requested_ctx : 131072;
    sp.kv_cache_mode = requested_kv.empty() ? "int8" : requested_kv;

    // Tier 0: GPU VRAM budget (leave ~1.0 GiB for driver/display/runtime)
    if (vram_free_gib > 2.0) {
        const double usable_vram_gib = std::max(1.0, vram_free_gib - 1.0);
        sp.vram_arena_mib = static_cast<size_t>(usable_vram_gib * 1024.0);
        const double model_vram_gib = weight_gib + companion_gib + 1.25;
        const double kv_int8_gib = 2.0 * (static_cast<double>(sp.max_context) / 131072.0);
        const double kv_k4_gib = 1.0 * (static_cast<double>(sp.max_context) / 131072.0);

        if (requested_kv.empty() && (model_vram_gib + kv_int8_gib) > usable_vram_gib) {
            sp.kv_cache_mode = "kvarn-k4v4";
            sp.notes.push_back("Stepped KV cache down to kvarn-k4v4 to fit free VRAM.");
        }
        const double active_kv_gib = (sp.kv_cache_mode.find("k4") != std::string::npos) ? kv_k4_gib : kv_int8_gib;
        if ((model_vram_gib + active_kv_gib) > usable_vram_gib) {
            if (ram_avail_gib >= 16.0) {
                sp.enable_tier2_kv = true;
                sp.vram_kv_cap = 2048;
                sp.notes.push_back("Enabled Tier-2 host-RAM cold KV offload (vram_kv_cap=2048).");
            } else if (sp.max_context > 65536) {
                sp.max_context = 65536;
                sp.notes.push_back("Reduced max_context to 65536 to fit tight VRAM + RAM.");
            }
        }
    }

    // Tier 1: Host RAM budget (leave >= 6.0 GiB OS headroom)
    const double usable_ram_gib = std::max(0.0, ram_avail_gib - 6.0);
    if (usable_ram_gib >= 4.0) {
        sp.moe_ram_gib = static_cast<size_t>(std::max(4.0, std::floor(usable_ram_gib * 0.55)));
        sp.prefix_ring_gib = static_cast<size_t>(std::clamp(std::floor(usable_ram_gib * 0.25), 2.0, 24.0));
    } else if (ram_avail_gib >= 8.0) {
        sp.moe_ram_gib = 4;
        sp.prefix_ring_gib = 2;
        sp.notes.push_back("Host RAM is tight; capped MoE RAM=4 GiB and prefix ring=2 GiB.");
    } else {
        sp.fits_with_offload = (weight_gib <= vram_free_gib);
        sp.notes.push_back("Warning: low host RAM (<8 GiB) limits CPU offload.");
    }

    // Tier 2: NVMe / Disk spill when disk has >= 24 GiB free
    if (!default_spill_dir.empty() && disk_free_gib >= 24.0) {
        sp.prefix_spill_dir = default_spill_dir;
        sp.prefix_spill_gib = static_cast<size_t>(std::clamp(std::floor(disk_free_gib * 0.25), 8.0, 64.0));
    } else if (disk_free_gib > 0.0 && disk_free_gib < 24.0) {
        sp.notes.push_back("Skipped disk prefix spill (<24 GiB free disk space).");
    }

    return sp;
}

inline void apply_memory_split_plan(const MemorySplitPlan& sp, ServeCliOptions& opt) {
    if (!opt.vram_arena_explicit && sp.vram_arena_mib > 0) {
        opt.ecfg.vram_arena_mib = sp.vram_arena_mib;
        opt.ecfg.vram_arena_explicit = true;
        opt.vram_arena_explicit = true;
    }
    if (!opt.kv_cache_explicit && !sp.kv_cache_mode.empty()) {
        opt.ecfg.kv_cache_mode = sp.kv_cache_mode;
    }
    if (opt.scfg.max_context_override <= 0 && sp.max_context > 0) {
        opt.scfg.max_context_override = sp.max_context;
    }
    if (sp.enable_tier2_kv) {
        opt.ecfg.alloc_tier2_cold_kv = true;
        if (opt.ecfg.vram_kv_cap_override <= 0 && sp.vram_kv_cap > 0) {
            opt.ecfg.vram_kv_cap_override = sp.vram_kv_cap;
        }
    }
    if (sp.moe_ram_gib > 0 && (opt.ecfg.moe_ram_gib == 0 || opt.ecfg.moe_ram_gib == 36)) {
        opt.ecfg.moe_ram_gib = sp.moe_ram_gib;
    }
    if (sp.prefix_ring_gib > 0 && (opt.ecfg.prefix_ring_gib == 0 || opt.ecfg.prefix_ring_gib == 24)) {
        opt.ecfg.prefix_ring_gib = sp.prefix_ring_gib;
    }
    if (opt.ecfg.prefix_spill_dir.empty() && opt.ecfg.prefix_ring_file.empty() && !sp.prefix_spill_dir.empty()) {
        opt.ecfg.prefix_spill_dir = sp.prefix_spill_dir;
        opt.ecfg.prefix_spill_gib = sp.prefix_spill_gib;
    }
}

inline void print_memory_split_plan(const MemorySplitPlan& sp, std::FILE* out = stdout) {
    std::fprintf(out, "=== Automated 3-Tier Memory Split Plan ===\n");
    std::fprintf(out, "Tier 0 (VRAM): arena=%zu MiB, kv=%s, max_ctx=%d%s (free=%.2f GiB)\n",
                 sp.vram_arena_mib, sp.kv_cache_mode.c_str(), sp.max_context,
                 sp.enable_tier2_kv ? " + tier2_kv" : "", sp.vram_free_gib);
    std::fprintf(out, "Tier 1 (RAM):  moe_ram=%zu GiB, prefix_ring=%zu GiB (avail=%.2f GiB)\n",
                 sp.moe_ram_gib, sp.prefix_ring_gib, sp.ram_avail_gib);
    if (!sp.prefix_spill_dir.empty()) {
        std::fprintf(out, "Tier 2 (Disk): spill_dir=%s (%zu GiB, free=%.2f GiB)\n",
                     sp.prefix_spill_dir.c_str(), sp.prefix_spill_gib, sp.disk_free_gib);
    } else {
        std::fprintf(out, "Tier 2 (Disk): disabled (free=%.2f GiB)\n", sp.disk_free_gib);
    }
    for (const auto& n : sp.notes) {
        std::fprintf(out, "  note: %s\n", n.c_str());
    }
}

inline std::string format_memory_split_preset_json(const ServeCliOptions& opt, const MemorySplitPlan& sp) {
    nlohmann::json j = {
        {"model", opt.model_dir.empty() ? "/path/to/model" : opt.model_dir},
        {"alias", opt.scfg.model_id},
        {"host", opt.scfg.host},
        {"port", opt.scfg.port},
        {"preset", opt.preset.empty() ? "auto" : opt.preset},
        {"prefill_profile", opt.prefill_profile.empty() ? "photon-dsa" : opt.prefill_profile},
        {"kv_cache", opt.ecfg.kv_cache_mode.empty() ? sp.kv_cache_mode : opt.ecfg.kv_cache_mode},
        {"max_context", opt.scfg.max_context_override > 0 ? opt.scfg.max_context_override : sp.max_context},
        {"vram_arena_mib", opt.ecfg.vram_arena_mib > 0 ? opt.ecfg.vram_arena_mib : sp.vram_arena_mib},
        {"moe_ram_gib", opt.ecfg.moe_ram_gib},
        {"prefix_ring_gib", opt.ecfg.prefix_ring_gib},
        {"tier2_kv", opt.ecfg.alloc_tier2_cold_kv},
        {"vram_kv_cap", opt.ecfg.vram_kv_cap_override},
        {"persist_cache", opt.ecfg.session_resume}
    };
    if (!opt.ecfg.prefix_spill_dir.empty()) {
        j["prefix_spill_dir"] = opt.ecfg.prefix_spill_dir;
        j["prefix_spill_gib"] = opt.ecfg.prefix_spill_gib;
    }
    return j.dump(2) + "\n";
}

inline std::string format_init_config_json(const std::string& model_path,
                                           const std::string& alias,
                                           int port,
                                           const std::string& preset,
                                           const std::string& api_key = "") {
    std::ostringstream os;
    os << "{\n"
       << "  \"model\": \"" << (model_path.empty() ? "/path/to/model" : model_path) << "\",\n"
       << "  \"alias\": \"" << (alias.empty() ? "my-model" : alias) << "\",\n"
       << "  \"port\": " << (port > 0 ? port : 8902) << ",\n"
       << "  \"preset\": \"" << (preset.empty() ? "auto" : preset) << "\",\n"
       << "  \"think_budget\": 4096";
    if (!api_key.empty()) {
        os << ",\n  \"api_key\": \"" << api_key << "\"";
    }
    os << "\n}\n";
    return os.str();
}

inline std::string format_systemd_user_service(const std::string& exec_bin,
                                               const std::string& config_path) {
    std::ostringstream os;
    os << "[Unit]\n"
       << "Description=Nefon Local LLM Inference Server\n"
       << "After=network-online.target\n\n"
       << "[Service]\n"
       << "Type=simple\n"
       << "ExecStart=" << exec_bin << " --config " << config_path << "\n"
       << "Restart=on-failure\n"
       << "RestartSec=3\n"
       << "LimitMEMLOCK=infinity\n"
       << "Environment=OMP_NUM_THREADS=4\n\n"
       << "[Install]\n"
       << "WantedBy=default.target\n";
    return os.str();
}

inline bool install_systemd_user_service(const std::string& exec_bin,
                                         const std::string& config_path,
                                         std::string& out_service_path,
                                         std::string& out_err) {
    namespace fs = std::filesystem;
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) {
        out_err = "HOME environment variable is not set";
        return false;
    }
    std::error_code ec;
    fs::path unit_dir = fs::path(home) / ".config" / "systemd" / "user";
    fs::create_directories(unit_dir, ec);
    if (ec) {
        out_err = "Failed to create " + unit_dir.string() + ": " + ec.message();
        return false;
    }
    fs::path unit_file = unit_dir / "nefon-serve.service";
    out_service_path = unit_file.string();
    std::ofstream ofs(unit_file);
    if (!ofs) {
        out_err = "Failed to open " + out_service_path + " for writing";
        return false;
    }
    ofs << format_systemd_user_service(exec_bin, config_path);
    return static_cast<bool>(ofs);
}

} // namespace hf
