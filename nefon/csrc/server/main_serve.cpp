#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace hf;

static OpenAiHttpServer* g_server = nullptr;
static void on_signal(int) {
    if (g_server) g_server->stop();
}

int main(int argc, char** argv) {
    std::string model_dir;
    EngineRuntimeConfig ecfg;
    ServerConfig scfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--version") {
            std::printf("nefon-serve %s\n", NEFON_VERSION);
            return 0;
        }
        else if (a == "--model" || a == "-m") model_dir = next();
        else if (a == "--host") scfg.host = next();
        else if (a == "--port") scfg.port = std::stoi(next());
        else if (a == "--model-id") scfg.model_id = next();
        else if (a == "--device") ecfg.device_id = std::stoi(next());
        else if (a == "--no-prefix-ring") ecfg.alloc_prefix_ring = false;
        else if (a == "--prefix-ring-gib") ecfg.prefix_ring_gib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--tier2-kv") ecfg.alloc_tier2_cold_kv = true;
        else if (a == "--mtp") ecfg.load_mtp = true;
        else if (a == "--dfly2") { ecfg.load_dfly2 = true; ecfg.dfly2_path = next(); }
        else if (a == "--draft-k") { ecfg.dfly2_draft_k = std::stoi(next()); ecfg.dfly2_draft_k_explicit = true; }
        else if (a == "--photon") { ecfg.load_photon = true; ecfg.photon_path = next(); }
        else if (a == "--photon-front-exact") ecfg.photon_front_exact = std::stoi(next());
        else if (a == "--photon-mode-b") ecfg.photon_mode_b = true;
        else if (a == "--vram-kv-cap") ecfg.vram_kv_cap_override = std::stoi(next());
        else if (a == "--vram-arena-mib") ecfg.vram_arena_mib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--max-context") scfg.max_context_override = std::stoi(next());
        else if (a == "--think-budget") scfg.think_budget = std::stoi(next());
        else if (a == "--no-session-resume") ecfg.no_session_resume = true;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: hyperfold-serve --model <dir> [--host 127.0.0.1] [--port 8902] "
                        "[--model-id <name>] [--device 0] [--vram-arena-mib 24256] "
                        "[--no-prefix-ring] [--prefix-ring-gib 24] [--tier2-kv] [--mtp] "
                        "[--dfly2 <path.hfd>] [--draft-k 5] [--photon <path.hfp>] "
                        "[--photon-front-exact 512] [--photon-mode-b] "
                        "[--vram-kv-cap <tok>] [--max-context <tok>] [--think-budget <tok>] [--no-session-resume]\n");
            return 0;
        }
        else std::fprintf(stderr, "warning: unknown flag ignored: %s\n", a.c_str());
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    try {
        Qwen4Tokenizer tok;
        tok.load(model_dir);

        HyperFoldEngine engine;
        engine.init(model_dir, ecfg);

        OpenAiHttpServer server(engine, tok, scfg);
        g_server = &server;
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
