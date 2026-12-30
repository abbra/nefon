// On-Device PHOTON Self-Calibration CLI (`nefon-calibrate-photon`, Issue #25)
//
// Calibrates a checkpoint-specific Post-L2 PHOTON `.hfp` adapter directly against
// a loaded EXL3 checkpoint on a single 24 GB GPU (CUDA or ROCm/HIP) with ZERO
// BF16 base weights required:
//
//   Stage 1 (EXL3 Teacher Capture):
//     Runs `HyperFoldEngine::run_photon_trace_pair` across 512–1,024-token chunks
//     from a calibration JSONL (or built-in multi-domain corpus: code, prose, JSON
//     tool-calls, reasoning), capturing exact Post-L2 `h_bar_2`, exact vs coarse
//     10x QSA raw KV, and exact vs coarse 27x post-L2 GDN recurrent states.
//     Frees the EXL3 VRAM arena before Stage 2 so optimization runs in <400 MiB VRAM.
//
//   Stage 2 (In-VRAM GPU Ridge + AdamW Optimizer):
//     - Solves closed-form head-wise `v_scale` across 27 post-L2 GDN layers x 32 heads
//     - For each of the 10 QSA Skip-KV layers:
//         a) Closed-form per-phase causal interpolation `coarse_alpha[8, 3]` (HFP5)
//         b) Exact runtime feature extraction (`photon_skip_v3_conv_diff_rmsnorm_kernel`)
//         c) cuBLAS/hipBLAS closed-form ridge-regression initializer + FP64 Cholesky solve
//         d) Mini-batch GPU AdamW loop (150–300 steps, cosine LR) refining W1 & W2 jointly
//
//   Stage 3 (`.hfp` Serialization + Checkpoint Fingerprint):
//     Writes the calibrated `.hfp` binary with trailing 32-byte `PhotonFooter` (`"HFFP"`)
//     embedding the deterministic 64-bit model fingerprint.

#include "engine.hpp"
#include "photon_adapter.cuh"
#include "tokenizer.hpp"
#include "json.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace hf;

void print_usage() {
    std::fprintf(stderr,
        "Usage: nefon-calibrate-photon --model <exl3_dir> --out <calibrated.hfp> [options]\n"
        "\nOptions:\n"
        "  --data <calib.jsonl>     Optional JSONL with 'text', 'prompt', or 'messages' entries.\n"
        "                           When omitted, uses a built-in multi-domain corpus (code/prose/tools/reasoning).\n"
        "  --init-photon <base.hfp> Optional existing .hfp adapter for warm-start calibration.\n"
        "  --skip-hidden <N>        Skip-KV hidden dim for cold-start HFP5 (1024 or 1536, default: 1024).\n"
        "  --max-samples <N>        Number of calibration chunks to capture (default: 48, range: 4..1000).\n"
        "  --chunk-tokens <N>       Tokens per chunk, multiple of 8 (default: 512, range: 256..2048).\n"
        "  --steps <N>              GPU AdamW refinement steps per QSA layer (default: 200, range: 0..600).\n"
        "  --batch-size <N>         AdamW mini-batch size in tokens (default: 1024).\n"
        "  --lr <F>                 Peak AdamW learning rate (default: 1.5e-3).\n"
        "  --ridge <F>              Relative ridge regularization for closed-form init (default: 1e-2).\n"
        "  --weight-decay <F>       AdamW weight decay (default: 1e-4).\n"
        "  --mmap-ngram             Mmap ngram_embedding.safetensors instead of RAM preload.\n"
        "  --vram-arena-mib <N>     Static VRAM arena cap during Stage 1 capture (default: 22400).\n"
        "  --device <id>            GPU device index (default: 0).\n"
        "  --seed <N>               Deterministic PRNG seed (default: 42).\n"
        "  -h, --help               Show this help.\n");
}

// Built-in diverse multi-domain seed texts (C++20, Python, JSON tool calls, architecture prose, math)
// so `nefon-calibrate-photon --model <dir> --out <out.hfp>` works cleanly out of the box.
std::vector<std::string> builtin_calibration_corpus() {
    return {
        "```cpp\n"
        "#include <atomic>\n#include <cstdint>\n#include <vector>\n#include <memory>\n"
        "template <typename T, size_t Cap>\n"
        "class PagedRingBuffer {\n"
        "    static_assert((Cap & (Cap - 1)) == 0, \"Cap must be power of 2\");\n"
        "    alignas(64) std::atomic<size_t> head_{0};\n"
        "    alignas(64) std::atomic<size_t> tail_{0};\n"
        "    T slots_[Cap];\n"
        "public:\n"
        "    bool try_push(const T& v) noexcept {\n"
        "        const size_t h = head_.load(std::memory_order_relaxed);\n"
        "        const size_t next = (h + 1) & (Cap - 1);\n"
        "        if (next == tail_.load(std::memory_order_acquire)) return false;\n"
        "        slots_[h] = v;\n"
        "        head_.store(next, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "    bool try_pop(T& out) noexcept {\n"
        "        const size_t t = tail_.load(std::memory_order_relaxed);\n"
        "        if (t == head_.load(std::memory_order_acquire)) return false;\n"
        "        out = slots_[t];\n"
        "        tail_.store((t + 1) & (Cap - 1), std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "};\n```\n"
        "In lock-free single-producer single-consumer queues, separating head and tail across 64-byte cache lines "
        "prevents false sharing across NUMA nodes while acquire-release fences guarantee strict publication order.",

        "```python\n"
        "from dataclasses import dataclass\nfrom typing import Dict, List, Optional, Tuple\nimport heapq\n\n"
        "@dataclass(frozen=True)\nclass Edge:\n    dst: int\n    weight: float\n    latency_ms: float\n\n"
        "def shortest_path_budget(graph: Dict[int, List[Edge]], src: int, dst: int, max_lat: float) -> Optional[Tuple[float, List[int]]]:\n"
        "    pq: List[Tuple[float, float, int, List[int]]] = [(0.0, 0.0, src, [src])]\n"
        "    best_lat: Dict[int, float] = {}\n"
        "    while pq:\n"
        "        cost, lat, u, path = heapq.heappop(pq)\n"
        "        if u == dst:\n"
        "            return cost, path\n"
        "        if u in best_lat and lat >= best_lat[u]:\n"
        "            continue\n"
        "        best_lat[u] = lat\n"
        "        for e in graph.get(u, []):\n"
        "            nlat = lat + e.latency_ms\n"
        "            if nlat <= max_lat:\n"
        "                heapq.heappush(pq, (cost + e.weight, nlat, e.dst, path + [e.dst]))\n"
        "    return None\n```\n"
        "Resource-constrained shortest path maintains a Pareto frontier over (cost, latency) so dominated states "
        "are pruned in O((V + E) log V) time when edge weights are strictly positive.",

        "{\"role\": \"system\", \"content\": \"You are an automated infrastructure agent with tools: "
        "read_file(path, start_line, end_line), run_sql(cluster, query, timeout_ms), search_logs(service, level, since_iso), "
        "restart_deployment(namespace, deployment, rolling).\"}\n"
        "{\"role\": \"user\", \"content\": \"Checkout latency p99 spiked to 1,840 ms in us-east-1 after deploy v2.18.4. "
        "Inspect error logs for payment-gateway and check slow queries on orders-db.\"}\n"
        "{\"role\": \"assistant\", \"tool_calls\": ["
        "{\"id\": \"call_01\", \"type\": \"function\", \"function\": {\"name\": \"search_logs\", \"arguments\": "
        "{\"service\": \"payment-gateway\", \"level\": \"ERROR\", \"since_iso\": \"2026-12-29T18:00:00Z\"}}}, "
        "{\"id\": \"call_02\", \"type\": \"function\", \"function\": {\"name\": \"run_sql\", \"arguments\": "
        "{\"cluster\": \"orders-db\", \"query\": \"SELECT pid, now()-query_start AS dur, left(query,120) FROM pg_stat_activity WHERE state='active' ORDER BY dur DESC LIMIT 10;\", \"timeout_ms\": 5000}}}]}\n"
        "{\"role\": \"tool\", \"tool_call_id\": \"call_01\", \"content\": \"[{\"ts\":\"18:12:04Z\",\"err\":\"connection pool exhausted max=64 wait=1790ms\"}]\"}\n"
        "{\"role\": \"assistant\", \"content\": \"Root cause identified: payment-gateway exhausted its 64-connection pool due to an unindexed sequential scan introduced in v2.18.4.\"}",

        "Hybrid recurrent-attention transformers interleave linear-time Gated DeltaNet (GDN) layers with periodic "
        "Query-Sparse Attention (QSA) layers. While GDN maintains a fixed-size 32 x 128 x 128 matrix state per layer "
        "that compresses long-range sequential context in O(1) memory, QSA preserves exact verbatim recall over arbitrary "
        "spans by selecting the top-512 4-token blocks via a 128-dim pre-RoPE indexer before running grouped-query softmax "
        "attention. Post-L2 PHOTON exploits this structure by executing layers 0..2 at exact 1:1 token resolution and "
        "compressing layers 3..39 by 8x while reconstructing per-token QSA K/V and indexer keys through a Skip-KV MLP.",

        "Theorem (Tail-Biting Trellis Quantization): Given an orthogonal Walsh-Hadamard transform H_128 applied on both "
        "sides of an incoherence-scaled weight matrix W, each 16x16 sub-block exhibits near-i.i.d. Gaussian marginals. "
        "At R = 4 bits per weight, dynamic programming over a 16-bit shift-register codebook approaches the Shannon "
        "rate-distortion bound D(R) >= 2^(-2R) while requiring only 128 bytes per tile for register-shuffle GPU decode. "
        "Let x_k = sum_{j=0}^{n-1} a_{kj} z_j. By Parseval's identity, ||H x||_2 = ||x||_2, so quantization MSE in the "
        "rotated domain equals weight MSE in the original domain exactly.",

        "### Incident Postmortem #417 — NVMe Prefix Cache Eviction Storm\n"
        "- **Severity:** SEV-2 | **Duration:** 14 minutes | **Affected Tenants:** 12 multi-turn agent workloads\n"
        "- **Timeline:**\n"
        "  1. `14:02 UTC`: Burst of 8 concurrent 64K-token repository reviews triggered 4x shared-prefix prefill.\n"
        "  2. `14:05 UTC`: Without Copy-on-Write page sharing, each batch slot allocated 256 private pages (4x KV blowup).\n"
        "  3. `14:11 UTC`: Enabling refcounted 256-token CoW pages dropped peak KV usage by 75% and raised throughput 2.02x.\n"
        "- **Action Items:** Pin system/tool prefix blocks in `PrefixRingCache`, enforce per-tenant salt isolation, "
        "and calibrate checkpoint-specific `.hfp` adapters via `nefon-calibrate-photon` after every fine-tune merge."
    };
}

std::vector<std::string> load_calibration_texts(const std::string& jsonl_path) {
    if (jsonl_path.empty()) return builtin_calibration_corpus();
    std::ifstream fin(jsonl_path);
    if (!fin) throw std::runtime_error("Cannot open calibration JSONL: " + jsonl_path);
    std::vector<std::string> texts;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        try {
            auto j = nlohmann::json::parse(line);
            if (j.is_object()) {
                if (j.contains("text") && j["text"].is_string()) {
                    texts.push_back(j["text"].get<std::string>());
                } else if (j.contains("prompt") && j["prompt"].is_string()) {
                    texts.push_back(j["prompt"].get<std::string>());
                } else if (j.contains("content") && j["content"].is_string()) {
                    texts.push_back(j["content"].get<std::string>());
                } else if (j.contains("messages") && j["messages"].is_array()) {
                    std::string flat;
                    for (const auto& m : j["messages"]) {
                        if (m.is_object() && m.contains("role") && m.contains("content") && m["content"].is_string()) {
                            flat += "<|" + m["role"].get<std::string>() + "|>\n" + m["content"].get<std::string>() + "\n";
                        }
                    }
                    if (!flat.empty()) texts.push_back(std::move(flat));
                }
            }
        } catch (...) {
            // Allow plain text lines fallback
            if (line.size() > 32) texts.push_back(line);
        }
    }
    if (texts.empty()) {
        throw std::runtime_error("No valid calibration texts found in " + jsonl_path);
    }
    return texts;
}

inline float f16_bits_to_f32(uint16_t u) {
    half h;
    std::memcpy(static_cast<void*>(&h), &u, sizeof(uint16_t));
    return __half2float(h);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_path;
    std::string data_jsonl;
    std::string init_photon;
    uint32_t skip_hidden = 1024;
    int max_samples = 48;
    int chunk_tokens = 512;
    int adam_steps = 200;
    int batch_size = 1024;
    float lr = 1.5e-3f;
    float ridge_lambda = 1.0e-2f;
    float weight_decay = 1.0e-4f;
    bool mmap_ngram = false;
    size_t vram_arena_mib = 22400;
    int device_id = 0;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--data") data_jsonl = need("--data");
        else if (a == "--init-photon") init_photon = need("--init-photon");
        else if (a == "--skip-hidden") skip_hidden = static_cast<uint32_t>(std::stoul(need("--skip-hidden")));
        else if (a == "--max-samples") max_samples = std::atoi(need("--max-samples").c_str());
        else if (a == "--chunk-tokens") chunk_tokens = std::atoi(need("--chunk-tokens").c_str());
        else if (a == "--steps") adam_steps = std::atoi(need("--steps").c_str());
        else if (a == "--batch-size") batch_size = std::atoi(need("--batch-size").c_str());
        else if (a == "--lr") lr = std::strtof(need("--lr").c_str(), nullptr);
        else if (a == "--ridge") ridge_lambda = std::strtof(need("--ridge").c_str(), nullptr);
        else if (a == "--weight-decay") weight_decay = std::strtof(need("--weight-decay").c_str(), nullptr);
        else if (a == "--mmap-ngram") mmap_ngram = true;
        else if (a == "--vram-arena-mib") vram_arena_mib = static_cast<size_t>(std::stoull(need("--vram-arena-mib")));
        else if (a == "--device") device_id = std::atoi(need("--device").c_str());
        else if (a == "--seed") seed = static_cast<uint32_t>(std::stoul(need("--seed")));
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 1; }
    }

    if (model_dir.empty() || out_path.empty()) {
        print_usage();
        return 1;
    }
    chunk_tokens = std::clamp((chunk_tokens / 8) * 8, 256, 2048);
    max_samples  = std::clamp(max_samples, 2, 1000);
    adam_steps   = std::clamp(adam_steps, 0, 1000);

    try {
        const auto t_start = std::chrono::steady_clock::now();
        HF_CUDA_CHECK(cudaSetDevice(device_id));

        const uint64_t model_fp = compute_model_fingerprint(model_dir);
        std::printf("[Calib-PHOTON] Model: %s (fingerprint=0x%016llx)\n",
                    model_dir.c_str(), static_cast<unsigned long long>(model_fp));

        // Load or create base host adapter
        PhotonHostAdapter adapter;
        if (!init_photon.empty()) {
            read_photon_adapter_hfp(init_photon, adapter, nullptr);
            skip_hidden = adapter.hdr.skip_hidden_dim;
            std::printf("[Calib-PHOTON] Warm-start from %s (%s, skip_hidden=%u)\n",
                        init_photon.c_str(), adapter.is_hfp5 ? "HFP5" : "HFP4", skip_hidden);
        } else {
            adapter = make_default_photon_adapter_hfp5(skip_hidden);
            std::printf("[Calib-PHOTON] Cold-start HFP5 adapter (skip_hidden=%u)\n", skip_hidden);
        }

        // Tokenize calibration corpus into contiguous fixed-length chunks of `chunk_tokens`
        Qwen4Tokenizer tok;
        tok.load(model_dir);
        const auto raw_texts = load_calibration_texts(data_jsonl);
        std::vector<int64_t> token_stream;
        token_stream.reserve(static_cast<size_t>(max_samples) * chunk_tokens);
        for (const auto& s : raw_texts) {
            auto ids = tok.tokenize_segment(s, false);
            token_stream.insert(token_stream.end(), ids.begin(), ids.end());
            token_stream.push_back(tok.eos_token_id());
        }
        if (token_stream.empty()) {
            throw std::runtime_error("Calibration corpus tokenized to 0 tokens");
        }
        // Build `max_samples` windows with varied striding across the corpus
        const size_t need_tokens = static_cast<size_t>(max_samples) * static_cast<size_t>(chunk_tokens);
        std::vector<std::vector<int64_t>> chunks;
        chunks.reserve(static_cast<size_t>(max_samples));
        if (token_stream.size() >= need_tokens) {
            const size_t stride = token_stream.size() / static_cast<size_t>(max_samples);
            for (int i = 0; i < max_samples; ++i) {
                const size_t st = std::min(static_cast<size_t>(i) * stride,
                                           token_stream.size() - static_cast<size_t>(chunk_tokens));
                chunks.emplace_back(token_stream.begin() + st,
                                    token_stream.begin() + st + chunk_tokens);
            }
        } else {
            // Tile corpus with distinct cyclic offsets so built-in mode fills all requested chunks cleanly
            const size_t L = token_stream.size();
            for (int i = 0; i < max_samples; ++i) {
                std::vector<int64_t> ch(static_cast<size_t>(chunk_tokens));
                const size_t base = (static_cast<size_t>(i) * 197ULL) % L;
                for (int j = 0; j < chunk_tokens; ++j) {
                    ch[static_cast<size_t>(j)] = token_stream[(base + static_cast<size_t>(j)) % L];
                }
                chunks.push_back(std::move(ch));
            }
        }

        const int num_chunks = static_cast<int>(chunks.size());
        const int total_tokens = num_chunks * chunk_tokens;
        const int total_mc = total_tokens / 8;
        std::printf("[Calib-PHOTON] Stage 1: Capturing %d chunks x %d tok = %d total tokens from EXL3 checkpoint (zero BF16 weights)\n",
                    num_chunks, chunk_tokens, total_tokens);
        std::fflush(stdout);

        // Allocate host buffers for Stage 1 capture (~1.4 GiB @ 32K tokens)
        constexpr int H  = ModelConfig::HIDDEN_SIZE;
        constexpr int SO = 1152;
        constexpr int NQ = ModelConfig::NUM_QSA_LAYERS;
        constexpr size_t GDN_HEAD_ELEMS = 128ULL * 128ULL;
        constexpr int GDN_POST_L2 = 27;
        constexpr int GDN_HEADS = ModelConfig::GDN_NUM_V_HEADS; // 32

        std::vector<uint16_t> all_hbar2(static_cast<size_t>(total_tokens) * H);
        std::vector<std::vector<uint16_t>> all_exact_qsa(NQ);
        std::vector<std::vector<uint16_t>> all_coarse_qsa(NQ);
        for (int q = 0; q < NQ; ++q) {
            all_exact_qsa[q].resize(static_cast<size_t>(total_tokens) * SO);
            all_coarse_qsa[q].resize(static_cast<size_t>(total_mc) * SO);
        }

        // Accumulators for 27x32 GDN recurrent state least-squares v_scale calibration
        std::vector<double> gdn_dot(GDN_POST_L2 * GDN_HEADS, 0.0);
        std::vector<double> gdn_co2(GDN_POST_L2 * GDN_HEADS, 0.0);
        std::vector<double> gdn_ex2(GDN_POST_L2 * GDN_HEADS, 0.0);

        // Scope HyperFoldEngine so its ~18 GiB VRAM arena is released cleanly before Stage 2!
        {
            EngineRuntimeConfig ecfg{};
            ecfg.device_id = device_id;
            ecfg.vram_arena_mib = vram_arena_mib;
            ecfg.mmap_ngram = mmap_ngram;
            ecfg.ngram_draft = false;
            ecfg.load_dfly2 = false;
            ecfg.load_mtp = false;
            ecfg.load_photon = false;
            ecfg.session_resume = false;
            ecfg.prefix_ring_gib = 0;
            ecfg.max_prefill_chunk = std::min(1024, chunk_tokens);

            HyperFoldEngine engine;
            engine.init(model_dir, ecfg);

            std::vector<uint16_t> tmp_hbar2(static_cast<size_t>(chunk_tokens) * H);
            std::vector<uint16_t> tmp_ex_qsa(static_cast<size_t>(NQ) * chunk_tokens * SO);
            std::vector<uint16_t> tmp_co_qsa(static_cast<size_t>(NQ) * (chunk_tokens / 8) * SO);
            std::vector<uint16_t> tmp_ex_gdn(static_cast<size_t>(GDN_POST_L2) * GDN_HEADS * GDN_HEAD_ELEMS);
            std::vector<uint16_t> tmp_co_gdn(static_cast<size_t>(GDN_POST_L2) * GDN_HEADS * GDN_HEAD_ELEMS);

            const auto t_cap0 = std::chrono::steady_clock::now();
            for (int c = 0; c < num_chunks; ++c) {
                engine.run_photon_trace_pair(
                    chunks[static_cast<size_t>(c)].data(),
                    chunk_tokens,
                    tmp_hbar2.data(),
                    tmp_ex_qsa.data(),
                    tmp_co_qsa.data(),
                    tmp_ex_gdn.data(),
                    tmp_co_gdn.data());

                // Copy h_bar_2 and per-QSA-layer slices into contiguous layer-major buffers
                std::memcpy(all_hbar2.data() + static_cast<size_t>(c) * chunk_tokens * H,
                            tmp_hbar2.data(), tmp_hbar2.size() * sizeof(uint16_t));
                const int mc_c = chunk_tokens / 8;
                for (int q = 0; q < NQ; ++q) {
                    std::memcpy(all_exact_qsa[q].data() + static_cast<size_t>(c) * chunk_tokens * SO,
                                tmp_ex_qsa.data() + static_cast<size_t>(q) * chunk_tokens * SO,
                                static_cast<size_t>(chunk_tokens) * SO * sizeof(uint16_t));
                    std::memcpy(all_coarse_qsa[q].data() + static_cast<size_t>(c) * mc_c * SO,
                                tmp_co_qsa.data() + static_cast<size_t>(q) * mc_c * SO,
                                static_cast<size_t>(mc_c) * SO * sizeof(uint16_t));
                }
                // Accumulate GDN head-wise state statistics
                for (int l = 0; l < GDN_POST_L2; ++l) {
                    for (int h = 0; h < GDN_HEADS; ++h) {
                        const size_t base = (static_cast<size_t>(l) * GDN_HEADS + h) * GDN_HEAD_ELEMS;
                        double d = 0.0, c2 = 0.0, e2 = 0.0;
                        const uint16_t* pe = tmp_ex_gdn.data() + base;
                        const uint16_t* pc = tmp_co_gdn.data() + base;
                        for (size_t k = 0; k < GDN_HEAD_ELEMS; ++k) {
                            const double ev = f16_bits_to_f32(pe[k]);
                            const double cv = f16_bits_to_f32(pc[k]);
                            d  += ev * cv;
                            c2 += cv * cv;
                            e2 += ev * ev;
                        }
                        gdn_dot[l * GDN_HEADS + h] += d;
                        gdn_co2[l * GDN_HEADS + h] += c2;
                        gdn_ex2[l * GDN_HEADS + h] += e2;
                    }
                }
                if ((c + 1) == 1 || (c + 1) % 8 == 0 || (c + 1) == num_chunks) {
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cap0).count();
                    std::printf("  [Capture] %d/%d chunks (%d tok) elapsed=%.1fs (%.0f tok/s)\n",
                                c + 1, num_chunks, (c + 1) * chunk_tokens, dt,
                                ((c + 1) * chunk_tokens) / std::max(dt, 1e-3));
                    std::fflush(stdout);
                }
            }
        } // HyperFoldEngine destroyed -> ~18 GiB VRAM freed!

        // Stage 2A: Calibrate 27x32 Post-L2 GDN recurrent state value scales
        std::printf("[Calib-PHOTON] Stage 2A: Calibrating 27x32 post-L2 GDN recurrent state gates...\n");
        double gdn_mse_before = 0.0, gdn_mse_after = 0.0;
        const double gdn_denom = static_cast<double>(num_chunks) * GDN_POST_L2 * GDN_HEADS * GDN_HEAD_ELEMS;
        for (int l = 0; l < GDN_POST_L2; ++l) {
            auto& gate = adapter.gdn_gates[l + 3];
            for (int h = 0; h < GDN_HEADS; ++h) {
                const double dot = gdn_dot[l * GDN_HEADS + h];
                const double c2  = gdn_co2[l * GDN_HEADS + h];
                const double e2  = gdn_ex2[l * GDN_HEADS + h];
                gdn_mse_before += (e2 - 2.0 * dot + c2);
                const double corr = (e2 > 1e-12 && c2 > 1e-12) ? (dot / std::sqrt(e2 * c2)) : 0.0;
                float opt_v = (c2 > 1e-12) ? static_cast<float>(dot / c2) : 1.0f;
                // Damped shrinkage toward 1.0 when head correlation is modest, clamped safely
                const float trust = static_cast<float>(std::clamp(corr, 0.0, 1.0));
                opt_v = 1.0f + trust * (opt_v - 1.0f);
                opt_v = std::clamp(opt_v, 0.65f, 1.45f);
                gate.v_scale[static_cast<size_t>(h)] = opt_v;
                gdn_mse_after += (e2 - 2.0 * opt_v * dot + opt_v * opt_v * c2);
            }
        }
        std::printf("  [GDN] State MSE: %.6f -> %.6f (%.1f%% reduction)\n",
                    gdn_mse_before / gdn_denom, gdn_mse_after / gdn_denom,
                    100.0 * (1.0 - gdn_mse_after / std::max(gdn_mse_before, 1e-12)));

        // Stage 2B: Calibrate 10x QSA Skip-KV MLPs in VRAM via cuBLAS/hipBLAS Ridge Init + AdamW
        std::printf("[Calib-PHOTON] Stage 2B: Optimizing 10x QSA Skip-KV MLPs on GPU (steps=%d, B=%d, lr=%.2e, ridge=%.2e)...\n",
                    adam_steps, batch_size, lr, ridge_lambda);
        std::fflush(stdout);

        cudaStream_t stream = nullptr;
        HF_CUDA_CHECK(cudaStreamCreate(&stream));

        double sum_raw = 0.0, sum_interp = 0.0, sum_ridge = 0.0, sum_final = 0.0;
        const auto t_opt0 = std::chrono::steady_clock::now();
        for (int q = 0; q < NQ; ++q) {
            const auto m = calibrate_photon_qsa_skip_layer_gpu(
                total_tokens,
                all_hbar2.data(),
                all_exact_qsa[q].data(),
                all_coarse_qsa[q].data(),
                adapter.qsa_skip[q],
                static_cast<int>(skip_hidden),
                adapter.is_hfp5,
                adam_steps,
                batch_size,
                lr,
                ridge_lambda,
                weight_decay,
                seed + static_cast<uint32_t>(q * 131 + 7),
                stream);
            sum_raw    += m.raw_mse;
            sum_interp += m.interp_mse;
            sum_ridge  += m.ridge_mse;
            sum_final  += m.final_mse;
            std::printf("  [QSA %d/9] raw_mse=%.5f -> interp=%.5f -> ridge=%.5f -> final=%.5f (R2=%.1f%%)\n",
                        q, m.raw_mse, m.interp_mse, m.ridge_mse, m.final_mse, m.r2 * 100.0f);
            std::fflush(stdout);
        }
        HF_CUDA_CHECK(cudaStreamDestroy(stream));

        const double opt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_opt0).count();
        const float mean_final_mse = static_cast<float>(sum_final / NQ);
        const float mean_raw_mse   = static_cast<float>(sum_raw / NQ);
        std::printf("  [QSA Summary] mean MSE %.5f -> %.5f (%.1f%% residual reduction) in %.2fs\n",
                    mean_raw_mse, mean_final_mse,
                    100.0 * (1.0 - mean_final_mse / std::max(mean_raw_mse, 1e-12f)), opt_s);

        // Stage 3: Serialize calibrated `.hfp` with PhotonFooter checkpoint fingerprint
        PhotonFooter footer{};
        std::memcpy(footer.magic, "HFFP", 4);
        footer.version = 1;
        footer.model_fingerprint = model_fp;
        footer.calib_tokens = static_cast<uint32_t>(total_tokens);
        footer.calib_steps = static_cast<uint32_t>(adam_steps);
        footer.final_mse = mean_final_mse;
        footer.reserved = 0;

        save_photon_adapter_hfp(out_path, adapter, &footer);
        const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        const auto bytes = std::filesystem::file_size(out_path);
        std::printf("[Calib-PHOTON] DONE: wrote %s (%.2f MiB, fp=0x%016llx) in %.1fs\n",
                    out_path.c_str(), double(bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(model_fp), total_s);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Calib-PHOTON] ERROR: %s\n", e.what());
        return 1;
    }
}
