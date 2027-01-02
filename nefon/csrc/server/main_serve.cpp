#include "engine.hpp"
#include "eval_logits.hpp"
#include "photon_prefix_layout.hpp"
#include "tool_schema_index.hpp"
#include "tokenizer.hpp"
#include "chat_encoder.hpp"
#include "http_server.hpp"
#include "serve_cli.hpp"
#include "inkling2_config.hpp"
#include "preflight_doctor.hpp"
#include <cctype>
#include <iostream>
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include "inkling2_http_server.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_engine.hpp"
#include "qwen4exp_http_server.hpp"
#include "muse_glimmer_chat.hpp"
#include "muse_glimmer_dflash2.cuh"
#include "muse_glimmer_eagle3.cuh"
#include "muse_glimmer_engine.hpp"
#include "muse_glimmer_http_server.hpp"
#include "muse_glimmer_mtp1.cuh"
#include "muse_glimmer_vision.hpp"
#if defined(NEFON_HAS_DSV41)
#include "dsv41_engine.hpp"
#include "dsv41_http_server.hpp"
#endif

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace hf;

static std::atomic<OpenAiHttpServer*> g_server{nullptr};
static std::atomic<inkling2::Inkling2HttpServer*> g_inkling2_server{nullptr};
static std::atomic<qwen4exp::Qwen4ExpHttpServer*> g_qwen4exp_server{nullptr};
static std::atomic<muse_glimmer::MuseGlimmerHttpServer*> g_muse_glimmer_server{nullptr};
#if defined(NEFON_HAS_DSV41)
static std::atomic<dsv41::Dsv41HttpServer*> g_dsv41_server{nullptr};
#endif
static volatile sig_atomic_t g_signal_count = 0;
static volatile sig_atomic_t g_stop_requested = 0;
static volatile sig_atomic_t g_last_sig = SIGINT;
static std::atomic<int> g_shutdown_timeout_s{2};
static void on_signal(int sig) {
    g_signal_count = g_signal_count + 1;
    g_last_sig = sig;
    g_stop_requested = 1;
    if (g_signal_count >= 2) {
        _exit(128 + sig);
    }
}

struct SignalWatcher {
    std::atomic<bool> done{false};
    std::thread th;
    SignalWatcher() {
        th = std::thread([this]() {
            bool stopped = false;
            std::chrono::steady_clock::time_point stop_at{};
            while (!done.load(std::memory_order_relaxed)) {
                if (!stopped && g_stop_requested) {
                    stopped = true;
                    stop_at = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "\n[nefon-serve] Shutting down (signal %d)...\n",
                                 static_cast<int>(g_last_sig));
                    if (auto* s = g_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_inkling2_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_qwen4exp_server.load(std::memory_order_acquire)) s->stop();
                    if (auto* s = g_muse_glimmer_server.load(std::memory_order_acquire)) s->stop();
#if defined(NEFON_HAS_DSV41)
                    if (auto* s = g_dsv41_server.load(std::memory_order_acquire)) s->stop();
#endif
                } else if (stopped &&
                           std::chrono::steady_clock::now() - stop_at >= std::chrono::seconds(g_shutdown_timeout_s.load(std::memory_order_relaxed))) {
                    std::fprintf(stderr, "[nefon-serve] Shutdown timeout reached; forcing exit.\n");
                    _exit(128 + static_cast<int>(g_last_sig));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        });
    }
    ~SignalWatcher() {
        done.store(true, std::memory_order_relaxed);
        if (th.joinable()) th.join();
    }
};

static void print_startup_banner(const ServeCliOptions& opt,
                                 const char* arch_name,
                                 int max_ctx,
                                 const char* drafter,
                                 bool photon) {
    std::fprintf(stderr,
        "\n[nefon-serve] Ready:\n"
        "  Web UI:     http://%s:%d/ui\n"
        "  Model:      %s (arch=%s)\n"
        "  KV/Ctx:     kv=%s max_ctx=%d\n"
        "  Drafter:    %s  PHOTON=%s\n\n",
        opt.scfg.host.c_str(), opt.scfg.port, opt.scfg.model_id.c_str(), arch_name,
        opt.ecfg.kv_cache_mode.empty() ? "int8" : opt.ecfg.kv_cache_mode.c_str(),
        max_ctx, drafter, photon ? "on" : "off");
}

int main(int argc, char** argv) {
    ServeCliOptions opt;
    try {
        opt = parse_serve_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (opt.show_version) {
        std::printf("nefon-serve %s\n", NEFON_VERSION);
        return 0;
    }
    if (opt.show_help) {
        print_serve_usage();
        return 0;
    }
    if (opt.run_doctor) {
        const PreflightReport r = run_preflight_checks(opt.ecfg.device_id, true);
        print_preflight_report(r, stdout);
        return r.gpu_ok ? 0 : 1;
    }
    if (opt.list_models) {
        const PreflightReport r = run_preflight_checks(opt.ecfg.device_id, true);
        const auto models = discover_local_models();
        print_discovered_models(models, r.vram_total_gib, stdout);
        return 0;
    }
    if (opt.init_config) {
        std::string model_p = opt.model_dir;
        std::string alias = opt.scfg.model_id;
        int port = opt.scfg.port;
        std::string preset = opt.preset.empty() ? "auto" : opt.preset;
        std::string api_key;
        if (opt.interactive) {
            const auto models = discover_local_models();
            if (!models.empty()) {
                std::fprintf(stderr, "Discovered local models:\n");
                for (size_t i = 0; i < models.size(); ++i) {
                    std::fprintf(stderr, "  [%zu] %s (%.2f GiB)\n", i + 1, models[i].path.c_str(), models[i].weight_gib);
                }
            }
            auto ask = [](const char* prompt, const std::string& def) -> std::string {
                std::fprintf(stderr, "%s [%s]: ", prompt, def.c_str());
                std::string line;
                if (!std::getline(std::cin, line) || line.empty()) return def;
                return line;
            };
            std::string m_in = ask("Model path or index", model_p.empty() && !models.empty() ? "1" : model_p);
            if (!m_in.empty() && std::isdigit(static_cast<unsigned char>(m_in[0]))) {
                size_t idx = std::stoul(m_in);
                if (idx >= 1 && idx <= models.size()) model_p = models[idx - 1].path;
                else model_p = m_in;
            } else if (!m_in.empty()) {
                model_p = m_in;
            }
            alias = ask("Model alias", alias);
            port = std::stoi(ask("HTTP port", std::to_string(port)));
            preset = ask("Preset (auto/balanced/long-context/low-vram)", preset);
            api_key = ask("Optional API key (blank for none)", api_key);
        }
        const std::string cfg_txt = format_init_config_json(model_p, alias, port, preset, api_key);
        std::fwrite(cfg_txt.data(), 1, cfg_txt.size(), stdout);
        return 0;
    }
    if (opt.install_service) {
        std::error_code ec;
        std::string bin_path = std::filesystem::weakly_canonical(argv[0], ec).string();
        if (bin_path.empty()) bin_path = argv[0];
        std::string cfg_path = opt.config_path;
        if (cfg_path.empty()) {
            const char* home = std::getenv("HOME");
            cfg_path = (home && home[0]) ? (std::string(home) + "/.config/nefon/nefon.json") : "nefon.json";
        }
        std::string unit_path, err;
        if (!install_systemd_user_service(bin_path, cfg_path, unit_path, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 1;
        }
        std::printf("Installed %s\nNext steps:\n"
                    "  systemctl --user daemon-reload\n"
                    "  systemctl --user enable --now nefon-serve\n",
                    unit_path.c_str());
        return 0;
    }

    SignalWatcher sig_watcher;
    for (const auto& flag : opt.unknown_flags) {
        std::fprintf(stderr, "warning: unknown flag ignored: %s\n", flag.c_str());
    }

    if (opt.model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    const PreflightReport startup_pf = run_preflight_checks(opt.ecfg.device_id, true);
    print_startup_warnings(startup_pf, stderr);

    MemorySplitPlan auto_split;
    const bool need_split = (opt.preset == "auto" || !opt.save_preset_path.empty() || opt.dry_run);
    if (need_split) {
        const auto insp = inspect_model_dir(opt.model_dir);
        const char* home = std::getenv("HOME");
        const std::string spill_dir = (home && home[0]) ? (std::string(home) + "/.cache/nefon/spill") : "";
        const double disk_free = get_free_disk_gib(spill_dir);
        auto_split = plan_auto_memory_split(
            insp.weight_gib, insp.companion_gib,
            startup_pf.vram_free_gib, startup_pf.ram_avail_gib, disk_free,
            opt.scfg.max_context_override,
            opt.kv_cache_explicit ? opt.ecfg.kv_cache_mode : std::string{},
            spill_dir);
    }

    if (!opt.preset.empty()) {
        double detected_vram_gib = startup_pf.vram_total_gib;
        const std::string requested_preset = opt.preset;
        apply_serve_preset(opt, detected_vram_gib);
        if (requested_preset == "auto") {
            apply_memory_split_plan(auto_split, opt);
        }
        const std::string resolved_preset =
            (requested_preset == "auto")
                ? ((detected_vram_gib > 0.0 && detected_vram_gib <= 17.5) ? "low-vram" : "balanced")
                : requested_preset;
        if (!resolved_preset.empty()) {
            std::fprintf(stderr, "[nefon-serve] Applied preset '%s'", resolved_preset.c_str());
            if (requested_preset == "auto" && detected_vram_gib > 0.0) {
                std::fprintf(stderr, " (auto-detected %.1f GiB VRAM, %.1f GiB RAM)",
                             detected_vram_gib, startup_pf.ram_avail_gib);
            }
            std::fprintf(stderr, "\n");
        }
    }

#if defined(__HIP_PLATFORM_AMD__)
    // UMA memory safety guard: on integrated APUs (e.g. Radeon 890M), VRAM arena and host
    // prefix ring share the same system RAM pool. Cap their combined footprint to ~78% of live
    // MemAvailable (-1.5 GiB OS/embed margin) so heavy configs cannot trigger the Linux OOM killer.
    if (std::getenv("NEFON_NO_UMA_CAP") == nullptr && startup_pf.ram_avail_gib > 4.0) {
        cudaDeviceProp uma_p{};
        if (cudaGetDeviceProperties(&uma_p, opt.ecfg.device_id) == cudaSuccess && uma_p.integrated != 0) {
            const double safe_total_gib = std::max(4.0, startup_pf.ram_avail_gib * 0.78 - 1.5);
            double arena_gib = (opt.ecfg.vram_arena_mib > 0)
                ? (double(opt.ecfg.vram_arena_mib) / 1024.0)
                : (startup_pf.vram_total_gib * 0.75);
            const size_t orig_ring = opt.ecfg.prefix_ring_gib;
            const size_t orig_arena = opt.ecfg.vram_arena_mib;
            if (opt.ecfg.alloc_prefix_ring && arena_gib + double(opt.ecfg.prefix_ring_gib) > safe_total_gib) {
                const double avail_ring = std::max(0.0, safe_total_gib - arena_gib);
                const size_t capped_ring = static_cast<size_t>(std::floor(avail_ring));
                if (capped_ring < opt.ecfg.prefix_ring_gib) {
                    opt.ecfg.prefix_ring_gib = std::max<size_t>(capped_ring, (avail_ring >= 1.0) ? 1 : 0);
                    if (opt.ecfg.prefix_ring_gib == 0) opt.ecfg.alloc_prefix_ring = false;
                }
            }
            if (arena_gib > safe_total_gib && safe_total_gib >= 8.0) {
                const size_t capped_mib = (static_cast<size_t>(safe_total_gib * 1024.0) / 256ULL) * 256ULL;
                if (capped_mib >= 8192 && (opt.ecfg.vram_arena_mib == 0 || capped_mib < opt.ecfg.vram_arena_mib)) {
                    opt.ecfg.vram_arena_mib = capped_mib;
                    opt.vram_arena_explicit = true;
                }
            }
            if (opt.ecfg.prefix_ring_gib != orig_ring || opt.ecfg.vram_arena_mib != orig_arena) {
                std::fprintf(stderr,
                             "[nefon-serve] UMA memory guard (%s, MemAvail=%.1f GiB): capped arena=%zu MiB, prefix_ring=%zu GiB (override with NEFON_NO_UMA_CAP=1)\n",
                             uma_p.gcnArchName, startup_pf.ram_avail_gib,
                             opt.ecfg.vram_arena_mib, opt.ecfg.prefix_ring_gib);
            }
        }
    }
#endif

    apply_serve_cli_env(opt);
    if (opt.ecfg.session_resume) {
        g_shutdown_timeout_s.store(30, std::memory_order_relaxed);
    }

    if (!opt.save_preset_path.empty()) {
        apply_memory_split_plan(auto_split, opt);
        print_memory_split_plan(auto_split, stdout);
        const std::string json_txt = format_memory_split_preset_json(opt, auto_split);
        std::filesystem::path sp_path(opt.save_preset_path);
        if (sp_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(sp_path.parent_path(), ec);
        }
        std::ofstream ofs(opt.save_preset_path);
        if (!ofs) {
            std::fprintf(stderr, "Error: cannot write preset file '%s'\n", opt.save_preset_path.c_str());
            return 1;
        }
        ofs.write(json_txt.data(), static_cast<std::streamsize>(json_txt.size()));
        ofs.close();
        std::printf("Saved editable preset to %s\nLoad with:\n  nefon-serve --config %s\n",
                    opt.save_preset_path.c_str(), opt.save_preset_path.c_str());
        return 0;
    }

    if (opt.inspect_model) {
        const auto insp = inspect_model_dir(opt.model_dir);
        std::printf("=== nefon-serve --inspect-model ===\n");
        std::printf("Path:        %s (%s)\n", insp.path.c_str(), insp.format.empty() ? "unknown" : insp.format.c_str());
        if (!insp.model_type.empty()) std::printf("Model type:  %s\n", insp.model_type.c_str());
        if (insp.max_position_embeddings > 0) std::printf("Max pos emb: %d\n", insp.max_position_embeddings);
        std::printf("Weights:     %.2f GiB\n", insp.weight_gib);
        std::printf("Companions:  %zu file(s) (%.2f GiB)\n", insp.companions.size(), insp.companion_gib);
        for (const auto& c : insp.companions) {
            std::printf("  - %s\n", c.c_str());
        }
        return 0;
    }

    if (opt.dry_run) {
        const auto plan = estimate_model_vram_plan(
            opt.model_dir, opt.ecfg.kv_cache_mode, opt.scfg.max_context_override,
            startup_pf.vram_free_gib, startup_pf.vram_total_gib);
        std::printf("=== nefon-serve --dry-run VRAM plan ===\n");
        std::printf("Model:         %s (%.2f GiB weights on disk)\n",
                    opt.model_dir.c_str(), plan.weight_gib);
        if (plan.companion_gib > 0.0) {
            std::printf("Companions:    %.2f GiB (drafter/mmproj)\n", plan.companion_gib);
        }
        std::printf("KV cache mode: %s (est. %.2f GiB @ %d ctx)\n",
                    opt.ecfg.kv_cache_mode.empty() ? "int8" : opt.ecfg.kv_cache_mode.c_str(),
                    plan.kv_est_gib,
                    opt.scfg.max_context_override > 0 ? opt.scfg.max_context_override : 131072);
        std::printf("Scratch/arena: ~%.2f GiB\n", plan.scratch_gib);
        std::printf("Total est.:    %.2f GiB (GPU free: %.2f / %.2f GiB) -> %s\n",
                    plan.total_est_gib, plan.vram_free_gib, plan.vram_total_gib,
                    plan.fits_free_vram ? "FITS" : "EXCEEDS FREE VRAM");
        print_memory_split_plan(auto_split, stdout);
        return (plan.fits_free_vram || auto_split.fits_with_offload) ? 0 : 1;
    }

    try {
        const ModelArch arch = detect_model_arch(opt.model_dir);
        if (!opt.eval_logits_path.empty() && arch != ModelArch::Qwen4_35B_A3B) {
            std::fprintf(stderr,
                "Error: --eval-logits is currently supported on Qwen4/HyperFold EXL3 checkpoints "
                "(detected another model architecture at '%s').\n", opt.model_dir.c_str());
            return 1;
        }
        if (arch != ModelArch::MuseGlimmer &&
            arch != ModelArch::Inkling2_Loop &&
            (opt.ecfg.kv_cache_mode == "fixed-frame" ||
             opt.ecfg.kv_cache_mode == "fixed_frame" ||
             hf::fixed_frame::fixed_frame_env_enabled())) {
            std::fprintf(stderr,
                "[nefon-serve] Warning: --kv-cache fixed-frame is currently supported on muse-glimmer and inkling2; "
                "falling back to int8.\n");
            opt.ecfg.kv_cache_mode = "int8";
            unsetenv("NEFON_FIXED_FRAME_KV");
            if (const char* env_kv = std::getenv("NEFON_KV_CACHE");
                env_kv && (std::string(env_kv) == "fixed-frame" || std::string(env_kv) == "fixed_frame")) {
                setenv("NEFON_KV_CACHE", "int8", 1);
            }
        }
        if (arch == ModelArch::DeepSeekV41) {
#if defined(NEFON_HAS_DSV41)
            dsv41::Dsv41Engine engine;
            dsv41::Dsv41EngineOptions dopt;
            if (opt.scfg.max_context_override > 0) {
                dopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                dopt.prefill_chunk = opt.prefill_chunk;
            }
            if (opt.ecfg.max_batch_slots > 0) {
                dopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, dsv41::Dsv41Engine::kMaxBatchSlots);
            }
            dopt.enable_dspark = (std::getenv("NEFON_NO_DSPARK") == nullptr);
            dopt.enable_photon = (opt.prefill_profile != "default" &&
                                  opt.prefill_profile != "exact" &&
                                  opt.prefill_profile != "lossless");
            if (opt.photon_compress > 0) dopt.photon_compress = opt.photon_compress;
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 512) {
                dopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_tail_exact > 0) {
                dopt.photon_tail_tokens = opt.ecfg.photon_tail_exact;
            } else if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                dopt.photon_tail_tokens = opt.ecfg.photon_front_exact;
            }
            dopt.prefix_cache_bytes = opt.ecfg.alloc_prefix_ring ? (opt.ecfg.prefix_ring_gib << 30) : 0;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    dopt.session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0]) dopt.session_file = std::string(xdg) + "/nefon/dsv41_session.bin";
                    else if (home && home[0]) dopt.session_file = std::string(home) + "/.cache/nefon/dsv41_session.bin";
                    else dopt.session_file = "/tmp/nefon_dsv41_session.bin";
                }
            }
            engine.init(opt.model_dir, dopt);

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "deepseek-v4.1-flash-1214";
            }
            if (opt.scfg.model_dir.empty()) opt.scfg.model_dir = opt.model_dir;
            dsv41::Dsv41HttpServer server(engine, engine.tokenizer(), opt.scfg);
            g_dsv41_server.store(&server, std::memory_order_release);
            print_startup_banner(opt, "deepseek-v4.1", dopt.max_seq_len,
                                 dopt.enable_dspark ? "dspark" : "none", dopt.enable_photon);
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_dsv41_server.store(nullptr, std::memory_order_release);
            return 0;
#else
            std::fprintf(stderr, "Error: DeepSeek-V4.1 backend requires a CUDA build (reconfigure with -DNEFON_USE_HIP=OFF).\n");
            return 1;
#endif
        }

        if (arch == ModelArch::MuseGlimmer) {
            muse_glimmer::MuseGlimmerEngine engine;
            muse_glimmer::MuseGlimmerInitOptions mopt;
            mopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                mopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                mopt.prefill_chunk = std::min(opt.prefill_chunk, 2048);
            }
            const bool is_default_profile = (opt.prefill_profile.empty() || opt.prefill_profile == "default");
            mopt.enable_photon = (is_default_profile ||
                                  opt.prefill_profile == "photon" ||
                                  opt.prefill_profile == "photon-dsa" ||
                                  opt.prefill_profile == "photon-dsa-fast" ||
                                  opt.ecfg.load_photon);
            mopt.enable_photon_dsa = (is_default_profile ||
                                      opt.prefill_profile == "photon-dsa" ||
                                      opt.prefill_profile == "photon-dsa-fast");
            if (opt.photon_compress > 0) {
                mopt.photon_compress = opt.photon_compress;
            }
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 1024) {
                mopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                mopt.photon_head_tokens = opt.ecfg.photon_front_exact;
            }
            if (opt.ecfg.photon_tail_exact > 0) {
                mopt.photon_tail_tokens = opt.ecfg.photon_tail_exact;
            }
            const bool want_fixed_frame = (opt.ecfg.kv_cache_mode == "fixed-frame" ||
                                           opt.ecfg.kv_cache_mode == "fixed_frame" ||
                                           hf::fixed_frame::fixed_frame_env_enabled());
            mopt.fixed_frame_global = want_fixed_frame;
            if (want_fixed_frame) {
                mopt.kvarn_mode = hf::kvarn::KVarNMode::OFF;
                mopt.kv_int8 = false;
            } else {
                hf::kvarn::KVarNMode kv_mode = hf::kvarn::KVarNMode::OFF;
                (void)hf::kvarn::parse_kvarn_mode(opt.ecfg.kv_cache_mode, kv_mode);
                if (kv_mode == hf::kvarn::KVarNMode::OFF) {
                    if (const char* env_kv = std::getenv("NEFON_KVARN_MODE")) {
                        (void)hf::kvarn::parse_kvarn_mode(env_kv, kv_mode);
                    }
                }
                mopt.kvarn_mode = kv_mode;
                mopt.kv_int8 = (kv_mode != hf::kvarn::KVarNMode::OFF ||
                                opt.ecfg.kv_cache_mode == "int8" ||
                                std::getenv("NEFON_MUSE_KV_INT8") != nullptr);
            }
            if (opt.ecfg.max_batch_slots > 0) {
                mopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 32);
            }
            const char* env_df2 = std::getenv("NEFON_MUSE_DFLASH2");
            const bool want_dflash2 = opt.enable_dflash2 && !(env_df2 && env_df2[0] == '0');
            std::string df2_path;
            if (want_dflash2) {
                df2_path = opt.draft_model_path;
                if (df2_path.empty()) {
                    std::error_code ec;
                    std::filesystem::path mpath(opt.model_dir);
                    std::filesystem::path mdir = std::filesystem::is_directory(mpath, ec) ? mpath : mpath.parent_path();
                    if (std::filesystem::is_directory(mdir, ec)) {
                        auto find_dflash_in = [&](const std::filesystem::path& dir) -> std::string {
                            for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
                                if (!e.is_regular_file(ec)) continue;
                                const std::string fn = e.path().filename().string();
                                if ((fn.rfind("dflash", 0) == 0 || fn.rfind("DFlash", 0) == 0) &&
                                    fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                                    return e.path().string();
                                }
                            }
                            return {};
                        };
                        df2_path = find_dflash_in(mdir);
                        if (df2_path.empty() && mdir.has_parent_path()) {
                            for (const auto& sib : std::filesystem::directory_iterator(mdir.parent_path(), ec)) {
                                if (!sib.is_directory(ec)) continue;
                                const std::string dn = sib.path().filename().string();
                                if (dn.find("Muse-Glimmer") != std::string::npos || dn.find("muse-glimmer") != std::string::npos) {
                                    df2_path = find_dflash_in(sib.path());
                                    if (!df2_path.empty()) break;
                                }
                            }
                        }
                    }
                }
                if (!df2_path.empty() && !std::filesystem::exists(df2_path)) {
                    df2_path.clear();
                }
            }
            if (!opt.eagle3_model_path.empty() && opt.draft_model_path.empty()) {
                df2_path.clear(); // --eagle3-model replaces auto-discovered DFlash-2 (~2.3 GiB less VRAM)
            }
            if (!df2_path.empty()) {
                int df2_slots_est = (std::getenv("NEFON_NO_MULTI_SLOT_DF2") != nullptr)
                                        ? 1
                                        : std::clamp(mopt.max_batch_slots, 1, 8);
                if (const char* ds = std::getenv("NEFON_DF2_MAX_SLOTS"); ds && ds[0] != '\0') {
                    df2_slots_est = std::clamp(std::atoi(ds), 1, std::max(1, mopt.max_batch_slots));
                }
                const size_t df2_reserve_mib = std::max<size_t>(3072ULL, 2880ULL + size_t(df2_slots_est) * 52ULL);
                mopt.reserve_vram_mib = std::max<size_t>(mopt.reserve_vram_mib, df2_reserve_mib);
            }
            if (!opt.eagle3_model_path.empty()) {
                mopt.reserve_vram_mib = std::max<size_t>(mopt.reserve_vram_mib, 640ULL);
            }
            if (!opt.mtp1_model_path.empty()) {
                mopt.reserve_vram_mib += 512;
            }
            mopt.prefix_ring_bytes  = opt.ecfg.alloc_prefix_ring ? (opt.ecfg.prefix_ring_gib << 30) : 0;
            mopt.prefix_spill_dir   = opt.ecfg.prefix_spill_dir;
            mopt.prefix_spill_bytes = opt.ecfg.prefix_spill_gib << 30;
            mopt.lora_dir           = opt.ecfg.lora_dir;
            mopt.lora_scale         = opt.ecfg.lora_scale;
            engine.init(opt.model_dir, mopt);

            std::string session_file;
            if (opt.ecfg.session_resume) {
                session_file = !opt.ecfg.prefix_ring_file.empty()
                    ? opt.ecfg.prefix_ring_file
                    : (std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") + "/.cache/nefon/muse_glimmer_session.bin");
                (void)engine.load_session(session_file);
            }

            muse_glimmer::MuseGlimmerTokenizer tok;
            if (engine.is_exl3()) {
                tok.load_from_hf_dir(resolve_inkling2_model_path(opt.model_dir));
            } else {
                tok.load_from_gguf(engine.gguf());
            }

            muse_glimmer::MuseGlimmerDFlash2 dflash;
            muse_glimmer::MuseGlimmerDFlash2* dflash_ptr = nullptr;
            if (!df2_path.empty()) {
                dflash.init(df2_path, engine);
                dflash_ptr = &dflash;
            }
            muse_glimmer::MuseGlimmerEagle3 eagle3;
            muse_glimmer::MuseGlimmerEagle3* eagle3_ptr = nullptr;
            if (!opt.eagle3_model_path.empty()) {
                eagle3.init(opt.eagle3_model_path, engine);
                eagle3_ptr = &eagle3;
            }
            muse_glimmer::MuseGlimmerMtp1 mtp1;
            muse_glimmer::MuseGlimmerMtp1* mtp1_ptr = nullptr;
            if (!opt.mtp1_model_path.empty() && dflash_ptr != nullptr) {
                mtp1.init(opt.mtp1_model_path, engine);
                mtp1_ptr = &mtp1;
            }

            muse_glimmer::MuseGlimmerVisionTower vision;
            muse_glimmer::MuseGlimmerVisionTower* vision_ptr = nullptr;
            if (opt.scfg.vision_enabled) {
                std::string mmproj_path = opt.mmproj_path;
                if (mmproj_path.empty()) {
                    std::error_code ec;
                    std::filesystem::path mpath(opt.model_dir);
                    std::filesystem::path mdir = std::filesystem::is_directory(mpath, ec) ? mpath : mpath.parent_path();
                    if (std::filesystem::is_directory(mdir, ec)) {
                        auto find_mmproj_in = [&](const std::filesystem::path& dir) -> std::string {
                            for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
                                if (!e.is_regular_file(ec)) continue;
                                const std::string fn = e.path().filename().string();
                                if ((fn.rfind("mmproj", 0) == 0 || fn.rfind("MMProj", 0) == 0) &&
                                    fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                                    return e.path().string();
                                }
                            }
                            return {};
                        };
                        mmproj_path = find_mmproj_in(mdir);
                        if (mmproj_path.empty() && mdir.has_parent_path()) {
                            for (const auto& sib : std::filesystem::directory_iterator(mdir.parent_path(), ec)) {
                                if (!sib.is_directory(ec)) continue;
                                const std::string dn = sib.path().filename().string();
                                if (dn.find("Muse-Glimmer") != std::string::npos || dn.find("muse-glimmer") != std::string::npos) {
                                    mmproj_path = find_mmproj_in(sib.path());
                                    if (!mmproj_path.empty()) break;
                                }
                            }
                        }
                    }
                }
                if (!mmproj_path.empty()) {
                    if (std::filesystem::exists(mmproj_path)) {
                        vision.load_from_gguf(mmproj_path);
                        (void)vision.init_gpu(opt.ecfg.device_id);
                        vision_ptr = &vision;
                    } else if (!opt.mmproj_path.empty()) {
                        throw std::runtime_error("MuseGlimmer: --mmproj file not found: " + mmproj_path);
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "muse-glimmer-1.5-30b";
            }
            muse_glimmer::MuseGlimmerHttpServer server(engine, tok, opt.scfg, dflash_ptr, mtp1_ptr, vision_ptr, eagle3_ptr);
            g_muse_glimmer_server.store(&server, std::memory_order_release);
            print_startup_banner(opt, "muse-glimmer", engine.max_seq_len(),
                                 eagle3_ptr ? "eagle3" : (mtp1_ptr ? "dflash2+mtp1" : (dflash_ptr ? "dflash2" : "none")),
                                 engine.photon_enabled());
            if (vision_ptr != nullptr) {
                std::fprintf(stderr, "[nefon-serve] Vision: enabled (%s GGUF mmproj: %s)\n",
                             vision_ptr->gpu_enabled() ? "GPU" : "CPU",
                             vision_ptr->gguf_path().c_str());
            } else if (!opt.scfg.vision_enabled) {
                std::fprintf(stderr, "[nefon-serve] Vision: disabled (--no-vision)\n");
            } else {
                std::fprintf(stderr, "[nefon-serve] Vision: unavailable (no mmproj-*.gguf found; pass --mmproj <path>)\n");
            }
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_muse_glimmer_server.store(nullptr, std::memory_order_release);
            if (engine.disk_spill_budget_bytes() > 0) {
                (void)engine.flush_active_slots_to_disk_spill(
                    [&](int slot, std::vector<uint8_t>& df2_kv, int& df2_pos,
                        std::vector<uint8_t>& df2_ckpt_kv, int& df2_ckpt_pos) -> bool {
                        if (!dflash_ptr || !dflash_ptr->is_initialized() || slot < 0 || slot >= dflash_ptr->max_slots()) {
                            return false;
                        }
                        return dflash_ptr->export_kv_snapshot_slot(slot, df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos);
                    });
            }
            if (!session_file.empty()) {
                (void)engine.save_session(session_file);
            }
            return 0;
        }

        if (arch == ModelArch::Qwen4Exp) {
            qwen4exp::Qwen4ExpDraftModel draft_model;
            qwen4exp::Qwen4ExpDraftModel* draft_ptr = nullptr;
            if (!opt.draft_model_path.empty()) {
                const int d_max_seq = (opt.scfg.max_context_override > 0) ? opt.scfg.max_context_override : 32768;
                draft_model.init(opt.draft_model_path, d_max_seq, opt.ecfg.device_id);
                draft_ptr = &draft_model;
            }

            qwen4exp::Qwen4ExpEngine engine;
            qwen4exp::Qwen4ExpInitOptions qopt;
            qopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                qopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                qopt.prefill_chunk = std::min(opt.prefill_chunk, 4096);
            }
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                qopt.vram_arena_mib = opt.ecfg.vram_arena_mib;
            }
            qopt.moe_ram_gib = opt.ecfg.moe_ram_gib;
            qopt.moe_tail_skip = opt.moe_tail_skip;
            qopt.enable_ingraph_moe_cache = opt.ecfg.moe_cache_fit || (opt.ecfg.moe_cache_mib > 0);
            qopt.moe_fill_ctas = opt.ecfg.moe_fill_ctas;
            qopt.hc_quant = opt.hc_quant;
            qopt.kv_cache_mode = opt.ecfg.kv_cache_mode;
            if (opt.ecfg.max_batch_slots > 0) {
                qopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
            }
            qopt.enable_spec_verify = opt.scfg.ngram_draft || (draft_ptr != nullptr);
            qopt.enable_photon = (opt.prefill_profile == "photon" ||
                                  opt.prefill_profile == "photon-dsa" ||
                                  opt.prefill_profile == "photon-dsa-fast" ||
                                  opt.ecfg.load_photon ||
                                  opt.photon_compress > 0);
            if (opt.photon_compress > 0) {
                qopt.photon_compress = opt.photon_compress;
            }
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 512) {
                qopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                qopt.photon_head_tokens = opt.ecfg.photon_front_exact;
            }
            if (opt.ecfg.photon_tail_exact > 0) {
                qopt.photon_tail_tokens = opt.ecfg.photon_tail_exact;
            }
            engine.init(opt.model_dir, qopt);

            std::string qwen38_session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    qwen38_session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        qwen38_session_file = std::string(xdg) + "/nefon/qwen38_session.bin";
                    } else if (home && home[0] != '\0') {
                        qwen38_session_file = std::string(home) + "/.cache/nefon/qwen38_session.bin";
                    } else {
                        qwen38_session_file = "/tmp/nefon_qwen38_session.bin";
                    }
                }
            }

            Qwen4Tokenizer tok;
            tok.load_from_gguf(engine.gguf());

            std::string mmproj_path = opt.mmproj_path;
            if (mmproj_path.empty() && opt.scfg.vision_enabled) {
                std::error_code mec;
                std::filesystem::path mpath(opt.model_dir);
                std::filesystem::path mdir = std::filesystem::is_directory(mpath, mec) ? mpath : mpath.parent_path();
                auto find_mmproj = [&](const std::filesystem::path& dir, bool prefer_swift) -> std::string {
                    std::string fallback;
                    if (!std::filesystem::is_directory(dir, mec)) return {};
                    for (const auto& e : std::filesystem::directory_iterator(dir, mec)) {
                        if (!e.is_regular_file(mec)) continue;
                        const std::string fn = e.path().filename().string();
                        if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 &&
                            fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                            const bool is_swift = (fn.find("Swift") != std::string::npos || fn.find("swift") != std::string::npos);
                            if (is_swift == prefer_swift) return e.path().string();
                            if (fallback.empty()) fallback = e.path().string();
                        }
                    }
                    return fallback;
                };
                const bool prefer_swift = (opt.model_dir.find("swift") != std::string::npos ||
                                           opt.model_dir.find("Swift") != std::string::npos);
                mmproj_path = find_mmproj(mdir, prefer_swift);
                if (mmproj_path.empty() && mdir.has_parent_path()) {
                    mmproj_path = find_mmproj(mdir.parent_path(), prefer_swift);
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "qwen3.8-flash-next";
            }
            const int dk = opt.ecfg.dfly2_draft_k_explicit ? opt.ecfg.dfly2_draft_k : 5;
            qwen4exp::Qwen4ExpHttpServer server(engine, tok, opt.scfg, draft_ptr, dk,
                                                std::move(qwen38_session_file), std::move(mmproj_path));
            g_qwen4exp_server.store(&server, std::memory_order_release);
            print_startup_banner(opt, "qwen4exp", engine.max_seq_len(),
                                 draft_ptr ? "dfly2" : "none",
                                 opt.prefill_profile != "default" && opt.prefill_profile != "lossless");
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_qwen4exp_server.store(nullptr, std::memory_order_release);
            return 0;
        }

        if (arch == ModelArch::Inkling2_Loop) {
            const std::string resolved_model = resolve_inkling2_model_path(opt.model_dir);
            std::string tok_dir = resolved_model;
            const bool is_gguf = (tok_dir.size() >= 5 && tok_dir.compare(tok_dir.size() - 5, 5, ".gguf") == 0);
            if (is_gguf) {
                auto slash = tok_dir.find_last_of('/');
                tok_dir = (slash == std::string::npos) ? "." : tok_dir.substr(0, slash);
            }
            inkling2::Inkling2Tokenizer tok;
            tok.load(tok_dir);

            const auto resolve_ink2_df2 = [&]() -> std::string {
                std::error_code df_ec;
                if (!opt.ecfg.dflash2_path.empty()) {
                    std::string p = opt.ecfg.dflash2_path;
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                if (const char* env_df2 = std::getenv("NEFON_INK2_DFLASH2"); env_df2 && env_df2[0] != '\0') {
                    std::string p(env_df2);
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                return tok_dir + "/dflash2.safetensors";
            };
            const std::string df2_path = resolve_ink2_df2();

            inkling2::Inkling2Engine engine;
            inkling2::Inkling2EngineOptions iopt;
            iopt.device_id = opt.ecfg.device_id;
            {
                const char* env_ff = std::getenv("NEFON_FIXED_FRAME_KV");
                const bool ff_explicit_off = (env_ff != nullptr && env_ff[0] != '\0' && std::atoi(env_ff) == 0);
                iopt.fixed_frame_kv = !ff_explicit_off &&
                    (opt.ecfg.kv_cache_mode == "fixed-frame" ||
                     opt.ecfg.kv_cache_mode == "fixed_frame" ||
                     hf::fixed_frame::fixed_frame_env_enabled());
                if (iopt.fixed_frame_kv) {
                    iopt.int8_global_kv = false;
                    iopt.kvarn_mode = kvarn::KVarNMode::OFF;
                    opt.ecfg.kv_cache_mode = "fixed-frame";
                } else {
                    kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF;
                    (void)kvarn::parse_kvarn_mode(opt.ecfg.kv_cache_mode, kv_mode);
                    if (kv_mode == kvarn::KVarNMode::OFF) {
                        if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
                            (void)kvarn::parse_kvarn_mode(env_kv, kv_mode);
                        }
                    }
                    iopt.kvarn_mode = kv_mode;
                }
            }
            if (opt.scfg.max_context_override > 0) {
                iopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                iopt.max_chunk_tokens = std::min(opt.prefill_chunk, 4096);
            }
            iopt.max_batch_slots = opt.ecfg.max_batch_slots;
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                iopt.vram_budget_bytes = opt.ecfg.vram_arena_mib << 20;
            } else if (iopt.fixed_frame_kv) {
                // Fixed-Frame KV uses an O(1) frame budget independent of max_seq_len (up to 1M+).
                // Reserve ~1.25 GiB for HIP/CUDA runtime & workspace so auto-tiering picks the
                // largest 4K/8K/16K/32K tier that comfortably fits alongside D-Spark/DFlash-2.
                size_t free_v = 0, tot_v = 0;
                (void)cudaSetDevice(iopt.device_id);
                (void)cudaMemGetInfo(&free_v, &tot_v);
                const size_t runtime_guard = 1280ULL << 20;
                if (free_v > runtime_guard + (4ULL << 30)) {
                    const size_t cap = free_v - runtime_guard;
                    iopt.vram_budget_bytes = cap & ~((256ULL << 20) - 1);
                } else {
                    iopt.vram_budget_bytes = 22ULL << 30;
                }
            } else {
                // Auto-size static arena tightly so unified RAM is returned to the laptop OS.
                std::error_code ec;
                size_t weights_est = 18ULL << 30;
                if (is_gguf) {
                    const uintmax_t fsz = std::filesystem::file_size(resolved_model, ec);
                    if (!ec && fsz > 0) {
                        weights_est = std::max<size_t>(size_t(fsz * 82 / 100), 1ULL << 30);
                    }
                } else {
                    uintmax_t st_bytes = 0;
                    for (const auto& entry : std::filesystem::directory_iterator(resolved_model, ec)) {
                        if (!entry.is_regular_file(ec)) continue;
                        const std::string fn = entry.path().filename().string();
                        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0 &&
                            fn != "dflash2.safetensors") {
                            st_bytes += entry.file_size(ec);
                        }
                    }
                    if (st_bytes > 0) {
                        // EXL3 checkpoints expand ~12% (8-bpw attn -> BF16 + Q4 decode shadows, ring embed -> BF16)
                        weights_est = std::max<size_t>(size_t(st_bytes * 112 / 100), 1ULL << 30);
                    }
                }
                const bool bf16_kv = (std::getenv("NEFON_INK2_BF16_KV") != nullptr &&
                                      std::getenv("NEFON_INK2_BF16_KV")[0] == '1');
                if (bf16_kv) iopt.kvarn_mode = kvarn::KVarNMode::OFF;
                const size_t bytes_per_tok = bf16_kv ? (18ULL * 1024)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V2) ? (18ULL * 224)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V4) ? (18ULL * 288)
                    : (18ULL * 544);
                const size_t kv_est = size_t(iopt.max_seq_len) * bytes_per_tok;
                int est_batch = iopt.max_batch_slots;
                if (est_batch == 0) {
                    if (const char* env_mb = std::getenv("NEFON_MAX_BATCH"); env_mb && env_mb[0]) {
                        est_batch = std::atoi(env_mb);
                    } else {
                        cudaDeviceProp p_est{};
                        (void)cudaGetDeviceProperties(&p_est, iopt.device_id);
                        est_batch = (p_est.integrated == 0 && !bf16_kv && iopt.kvarn_mode == kvarn::KVarNMode::OFF && iopt.max_seq_len >= 8192) ? 4 : 1;
                    }
                }
                const size_t batch_extra_est = (est_batch > 1) ? (size_t(est_batch - 1) * (48ULL << 20)) : 0;
                const size_t scratch_est = (2100ULL << 20) + batch_extra_est; // chunk scratch + SWA-512 rings + conv states + 2 snaps + batch slots
                const bool has_embedded_dspark =
                    (!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model));
                size_t drafter_est = 0;
                if (std::getenv("NEFON_NO_DFLASH2") == nullptr &&
                    std::filesystem::exists(df2_path, ec)) {
                    drafter_est = 640ULL << 20;
                } else if (std::getenv("NEFON_NO_DSPARK") == nullptr &&
                           (std::filesystem::exists(tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf", ec) ||
                            has_embedded_dspark)) {
                    drafter_est = 1280ULL << 20;
                }
                const size_t headroom = 384ULL << 20;
                const size_t total = weights_est + kv_est + scratch_est + drafter_est + headroom;
                iopt.vram_budget_bytes = (total + ((256ULL << 20) - 1)) & ~((256ULL << 20) - 1);
            }
            {
                std::error_code ec;
                const bool has_embedded_dspark =
                    (!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model));
                if (std::getenv("NEFON_NO_DFLASH2") == nullptr &&
                    std::getenv("NEFON_DSPARK") == nullptr &&
                    std::filesystem::exists(df2_path, ec)) {
                    iopt.reserve_drafter_bytes = 640ULL << 20;
                } else if (std::getenv("NEFON_NO_DSPARK") == nullptr &&
                           (std::filesystem::exists(tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf", ec) ||
                            has_embedded_dspark)) {
                    iopt.reserve_drafter_bytes = 1280ULL << 20;
                }
            }
            engine.init(resolved_model, iopt);

            inkling2::DSparkDrafter dspark;
            inkling2::DFlash2Drafter dflash2;
            inkling2::DSparkDrafter* dspark_ptr = nullptr;
            inkling2::DFlash2Drafter* dflash2_ptr = nullptr;
            cudaDeviceProp prop{};
            (void)cudaGetDeviceProperties(&prop, iopt.device_id);
            const bool is_igpu = (prop.integrated != 0);
            {
                const bool want_df2 = (std::getenv("NEFON_NO_DFLASH2") == nullptr) &&
                                      (std::getenv("NEFON_DSPARK") == nullptr);
                if (want_df2 && std::filesystem::exists(df2_path)) {
                    dflash2.init(df2_path, engine);
                    engine.enable_tap_capture(true);
                    engine.set_tap_callback([&dflash2](float* const taps[4], int p0, int M) {
                        dflash2.ingest_taps(taps, p0, M);
                    });
                    dflash2_ptr = &dflash2;
                } else {
                    const bool force_on  = (std::getenv("NEFON_DSPARK") != nullptr);
                    const bool force_off = (std::getenv("NEFON_NO_DSPARK") != nullptr);
                    const bool want_dspark = force_on || (!force_off && !is_igpu);
                    const std::string dspark_gguf = tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf";
                    const std::string dspark_path =
                        std::filesystem::exists(dspark_gguf)
                            ? dspark_gguf
                            : ((!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model))
                                   ? resolved_model
                                   : std::string());
                    if (want_dspark && !dspark_path.empty()) {
                        dspark.init(dspark_path, engine, iopt.max_seq_len);
                        engine.enable_tap_capture(true);
                        engine.set_tap_callback([&dspark](float* const taps[4], int p0, int M) {
                            dspark.ingest_taps(taps, p0, M);
                        });
                        engine.set_slot_tap_callback([&dspark](int slot, float* const taps[4], int p0, int M) {
                            dspark.ingest_taps_slot(slot, taps, p0, M);
                        });
                        dspark_ptr = &dspark;
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "inkling-2-mini";
            }
            std::string session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        session_file = std::string(xdg) + "/nefon/inkling2_session.bin";
                    } else if (home && home[0] != '\0') {
                        session_file = std::string(home) + "/.cache/nefon/inkling2_session.bin";
                    } else {
                        session_file = "/tmp/nefon_inkling2_session.bin";
                    }
                }
            }
            const bool ink2_photon = (opt.prefill_profile == "photon" ||
                                      opt.prefill_profile == "photon-dsa" ||
                                      opt.prefill_profile == "photon-dsa-fast");
            size_t ink2_host_cache_bytes = opt.ecfg.alloc_prefix_ring ? (opt.ecfg.prefix_ring_gib << 30) : 0;
            if (const char* env_hc = std::getenv("NEFON_INK2_HOST_CACHE_GIB"); env_hc && env_hc[0]) {
                const long long gib = std::atoll(env_hc);
                ink2_host_cache_bytes = (gib > 0) ? (static_cast<size_t>(gib) << 30) : 0;
            }
            inkling2::Inkling2HttpServer server(engine, tok, opt.scfg, dspark_ptr, dflash2_ptr, is_igpu,
                                                std::move(session_file), ink2_photon, ink2_host_cache_bytes);
            g_inkling2_server.store(&server, std::memory_order_release);
            print_startup_banner(opt, "inkling2", static_cast<int>(engine.max_seq_len()),
                                 dflash2_ptr ? "dflash2" : (dspark_ptr ? "dspark" : "none"),
                                 ink2_photon);
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_inkling2_server.store(nullptr, std::memory_order_release);
            return 0;
        }

        Qwen4Tokenizer tok;
        tok.load(opt.model_dir);

        HyperFoldEngine engine;
        engine.init(opt.model_dir, opt.ecfg);

        if (!opt.eval_logits_path.empty()) {
            std::ifstream in(opt.eval_logits_path);
            if (!in) {
                std::fprintf(stderr, "Error: cannot open --eval-logits file '%s'\n", opt.eval_logits_path.c_str());
                return 1;
            }
            Qwen4ChatEncoder chat(tok);
            EvalLogitsFile out_file;
            out_file.vocab_size = static_cast<uint32_t>(ModelConfig::VOCAB_SIZE);
            out_file.topk = static_cast<uint32_t>(opt.eval_logits_topk);
            out_file.metadata = {
                {"nefon_version", NEFON_VERSION},
                {"model_dir", opt.model_dir},
                {"arch", "qwen4"},
                {"kv_cache", engine.kv_cache_mode_name()},
                {"prefill_profile", opt.prefill_profile.empty() ? "default" : opt.prefill_profile},
                {"photon", engine.has_photon()},
                {"photon_mode_b", opt.ecfg.photon_mode_b},
                {"photon_tail_exact", opt.ecfg.photon_tail_exact},
                {"photon_entropy_gate", opt.ecfg.photon_entropy_gate && hf::photon_entropy_gate_env_enabled()},
                {"tier2_kv", engine.has_tier2_kv()},
                {"lora", engine.has_lora()},
                {"topk", opt.eval_logits_topk},
                {"eval_ppl", opt.eval_ppl},
                {"vocab_size", ModelConfig::VOCAB_SIZE}
            };

            std::string line;
            size_t line_no = 0;
            size_t rec_idx = 0;
            double total_ms = 0.0;
            std::vector<float> logits_buf;
            while (std::getline(in, line)) {
                ++line_no;
                size_t first_non_ws = line.find_first_not_of(" \t\r\n");
                if (first_non_ws == std::string::npos) continue;
                nlohmann::json item;
                try {
                    item = nlohmann::json::parse(line);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "Error: invalid JSON on line %zu of '%s': %s\n",
                                 line_no, opt.eval_logits_path.c_str(), e.what());
                    return 1;
                }

                const std::string id = item.value("id", "prompt_" + std::to_string(rec_idx));
                std::vector<int64_t> prompt_ids;
                int pinned_prefix = item.value("pinned_prefix", 0);
                if (item.contains("tokens") && item["tokens"].is_array()) {
                    prompt_ids.reserve(item["tokens"].size());
                    for (const auto& t : item["tokens"]) prompt_ids.push_back(t.get<int64_t>());
                } else if (item.contains("messages") && item["messages"].is_array()) {
                    ChatEncodeOptions copts;
                    copts.add_generation_prompt = item.value("add_generation_prompt", true);
                    if (item.contains("enable_thinking") && item["enable_thinking"].is_boolean()) {
                        copts.enable_thinking = item["enable_thinking"].get<bool>();
                    }
                    if (item.contains("reasoning_effort") && item["reasoning_effort"].is_string()) {
                        copts.reasoning_effort = item["reasoning_effort"].get<std::string>();
                    }
                    nlohmann::json tools = (item.contains("tools") && item["tools"].is_array())
                        ? item["tools"] : nlohmann::json::array();
                    prompt_ids = chat.render_tokens(item["messages"], tools, copts);
                    if (!item.contains("pinned_prefix")) {
                        pinned_prefix = static_cast<int>(chat.system_prefix_len(prompt_ids.data(), prompt_ids.size()));
                    }
                } else if (item.contains("prompt") && item["prompt"].is_string()) {
                    const bool allow_special = item.value("allow_special", true);
                    prompt_ids = tok.tokenize_segment(item["prompt"].get<std::string>(), allow_special);
                } else {
                    std::fprintf(stderr, "Error: line %zu ('%s') missing prompt/messages/tokens\n",
                                 line_no, id.c_str());
                    return 1;
                }
                if (prompt_ids.empty()) {
                    std::fprintf(stderr, "Error: line %zu ('%s') tokenized to 0 tokens\n",
                                 line_no, id.c_str());
                    return 1;
                }

                const bool do_ppl = opt.eval_ppl || item.value("eval_ppl", false);
                const bool use_cache = item.value("use_prefix_cache", false);
                const int ppl_start = std::clamp(item.value("ppl_start", 0), 0, static_cast<int>(prompt_ids.size()));

                auto t0 = std::chrono::steady_clock::now();
                std::vector<int32_t> ppl_target_ids;
                std::vector<float> ppl_lps;

                auto attach_photon_hints = [&](int n_toks) {
                    if (!engine.has_photon()) return;
                    if (hf::atomic_tool_schema_enabled() && n_toks >= 4096) {
                        engine.set_next_pinned_exact_ranges(
                            hf::build_atomic_tool_pin_ranges_from_tokens(
                                prompt_ids.data(), n_toks,
                                [&](int64_t tid) { return tok.decode_one(tid, false); },
                                std::max(512, engine.config().photon_front_exact)));
                    }
                    if (engine.config().photon_entropy_gate && hf::photon_entropy_gate_env_enabled() &&
                        n_toks >= engine.config().photon_threshold) {
                        engine.set_next_photon_structural_ratios(
                            hf::photon_classify_structural_from_tokens(
                                prompt_ids.data(), n_toks,
                                [&](int64_t tid) { return tok.decode_one(tid, false); }));
                    }
                };

                if (do_ppl) {
                    engine.reset_state();
                    if (ppl_start > 0) {
                        attach_photon_hints(ppl_start);
                        if (!use_cache && engine.has_photon() &&
                            ppl_start >= engine.config().photon_threshold) {
                            engine.prefill_photon_post_l2(
                                prompt_ids.data(), ppl_start, /*compute_logits=*/true);
                        } else {
                            engine.prefill_with_prefix_cache(
                                prompt_ids.data(), ppl_start,
                                /*compute_logits=*/true, /*save_imprints=*/use_cache,
                                /*use_prefix_cache=*/use_cache, pinned_prefix);
                        }
                    }
                    engine.eval_sequence_logprobs(
                        prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        ppl_lps, &logits_buf, ppl_start);
                    const int first_tgt = (ppl_start == 0) ? 1 : ppl_start;
                    ppl_target_ids.reserve(ppl_lps.size());
                    for (size_t k = 0; k < ppl_lps.size(); ++k) {
                        ppl_target_ids.push_back(static_cast<int32_t>(prompt_ids[first_tgt + k]));
                    }
                } else {
                    if (!use_cache) {
                        engine.reset_state();
                    }
                    attach_photon_hints(static_cast<int>(prompt_ids.size()));
                    if (!use_cache && engine.has_photon() &&
                        static_cast<int>(prompt_ids.size()) >= engine.config().photon_threshold) {
                        engine.prefill_photon_post_l2(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            /*compute_logits=*/true);
                    } else {
                        engine.prefill_with_prefix_cache(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            /*compute_logits=*/true, /*save_imprints=*/use_cache,
                            /*use_prefix_cache=*/use_cache, pinned_prefix);
                    }
                    engine.copy_last_logits_to_host(logits_buf);
                }

                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                total_ms += ms;
                EvalLogitsRecord rec = build_eval_logits_record(
                    id, static_cast<uint32_t>(prompt_ids.size()),
                    logits_buf.data(), static_cast<uint32_t>(ModelConfig::VOCAB_SIZE),
                    static_cast<uint32_t>(opt.eval_logits_topk), ms,
                    do_ppl ? &ppl_target_ids : nullptr,
                    do_ppl ? &ppl_lps : nullptr);
                std::fprintf(stderr,
                    "[eval-logits %zu] id=%s tok=%u top1=%d (%.3f) lse=%.3f ppl_tok=%zu time=%.1fms\n",
                    rec_idx, rec.id.c_str(), rec.prompt_tokens, rec.top1_token_id,
                    rec.top1_logit, rec.logsumexp, rec.ppl_logprobs.size(), ms);
                out_file.records.push_back(std::move(rec));
                ++rec_idx;
            }

            write_eval_logits_file(opt.eval_logits_out, out_file);
            size_t ppl_tok = 0;
            const double ppl = compute_eval_perplexity(out_file, &ppl_tok);
            std::fprintf(stderr,
                "[eval-logits] Wrote %zu record(s) (vocab=%u topk=%u) to %s in %.1f ms",
                out_file.records.size(), out_file.vocab_size, out_file.topk,
                opt.eval_logits_out.c_str(), total_ms);
            if (ppl_tok > 0) {
                std::fprintf(stderr, " | PPL=%.4f (%zu scored tokens)", ppl, ppl_tok);
            }
            std::fprintf(stderr, "\n");
            return 0;
        }

        opt.scfg.model_dir = opt.model_dir;  // enables the vision tower for multimodal requests
        OpenAiHttpServer server(engine, tok, opt.scfg);
        g_server.store(&server, std::memory_order_release);
        const char* qwen4_drafter = engine.has_dflash2() ? "dflash2"
                                  : (engine.has_mtp() ? "gaad/mtp" : "none");
        print_startup_banner(opt, "qwen4", engine.total_context_capacity(), qwen4_drafter, engine.has_photon());
#if !defined(_WIN32)
        std::signal(SIGPIPE, SIG_IGN);
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
        g_server.store(nullptr, std::memory_order_release);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
