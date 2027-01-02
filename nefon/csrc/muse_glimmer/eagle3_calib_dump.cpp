#include "ggml_quants.cuh"
#include "muse_glimmer_chat.hpp"
#include "muse_glimmer_dflash2.cuh"
#include "muse_glimmer_engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <json.hpp>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace hf::muse_glimmer;

namespace {

// Quantize one FP32 hidden vector [H] to symmetric per-token INT8 + FP32 scale (EAG3).
float quantize_row_i8(const float* src, int8_t* dst, int H) {
    float mx = 0.0f;
    for (int i = 0; i < H; ++i) {
        const float a = std::fabs(src[i]);
        if (a > mx) mx = a;
    }
    const float sc = std::max(mx / 127.0f, 1e-8f);
    const float inv = 1.0f / sc;
    for (int i = 0; i < H; ++i) {
        int q = static_cast<int>(std::lrintf(src[i] * inv));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        dst[i] = static_cast<int8_t>(q);
    }
    return sc;
}

inline uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(uint16_t));
    return u;
}

// Quantize one FP32 hidden vector [H] (H % 64 == 0) to per-64 symmetric INT4 (EAG4):
//   scales_f16[H/64] + packed nibbles q4[H/2] (each nibble in [1..15] representing [-7..+7] + 8).
void quantize_row_q4(const float* src, uint16_t* scales_f16, uint8_t* dst_q4, int H) {
    const int nb = H >> 6;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + size_t(b) * 64ULL;
        float mx = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float a = std::fabs(x[i]);
            if (a > mx) mx = a;
        }
        const float sc = std::max(mx / 7.0f, 1e-7f);
        scales_f16[b] = f32_to_f16_bits(sc);
        const float inv = 1.0f / sc;
        uint8_t* out = dst_q4 + size_t(b) * 32ULL;
        for (int i = 0; i < 32; ++i) {
            int q0 = static_cast<int>(std::lrintf(x[2 * i + 0] * inv));
            int q1 = static_cast<int>(std::lrintf(x[2 * i + 1] * inv));
            if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
            if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
            out[i] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

// Binary file formats:
//   EAG3 (legacy INT8): magic=0x33474145, H, 3, topk=16
//     Per seq: uint32 L, int32 ids[L], float sc[L*3], int8 i8[L*3*H], int32 tk_ids[L*16], uint16 tk_f16[L*16]
//   EAG4 (compact per-64 INT4, 1.92x smaller): magic=0x34474145, H, 3, topk=16
//     Per seq: uint32 L, int32 ids[L], uint16 sc_f16[L*3*(H/64)], uint8 q4[L*3*(H/2)], int32 tk_ids[L*16], uint16 tk_f16[L*16]

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string corpus_path;
    std::string out_path = "eagle3_calib.bin";
    std::string embed_out;
    std::string d2t_path;
    std::string lm_sub_out;
    int64_t max_tokens = 163840;
    int seq_len = 512;
    bool use_q4 = true; // EAG4 by default (1.92x smaller disk & I/O); pass --int8 for legacy EAG3

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--embed-out" && i + 1 < argc) embed_out = argv[++i];
        else if (a == "--d2t-in" && i + 1 < argc) d2t_path = argv[++i];
        else if (a == "--lm-sub-out" && i + 1 < argc) lm_sub_out = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoll(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) seq_len = std::max(32, std::min(1024, std::stoi(argv[++i]) & ~31));
        else if (a == "--int8") use_q4 = false;
        else if (a == "--q4") use_q4 = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr,
            "Usage: %s --model <gguf> [--corpus <jsonl_or_txt>] [--out <bin>] [--max-tokens 163840] [--seq-len 512] [--q4|--int8]\n"
            "       [--embed-out <f16_bin>] [--d2t-in <i32_bin> --lm-sub-out <f16_bin>]\n",
            argv[0]);
        return 2;
    }

    MuseGlimmerInitOptions opt;
    opt.max_seq_len = std::max(4096, seq_len + 256);
    opt.prefill_chunk = std::max(512, seq_len);
    opt.enable_photon = false;
    opt.max_batch_slots = 1;

    MuseGlimmerEngine engine;
    engine.init(model_path, opt);

    MuseGlimmerTokenizer tok;
    tok.load_from_gguf(engine.gguf());

    const int H = engine.config().hidden_size;
    const int V = engine.config().vocab_size;

    if (!embed_out.empty() && engine.gguf().has_tensor("token_embd.weight")) {
        const auto& ti = engine.gguf().get_tensor("token_embd.weight");
        const size_t rb = hf::ggml_q::row_bytes(ti.type, H);
        const uint8_t* base = static_cast<const uint8_t*>(engine.gguf().raw_ptr("token_embd.weight"));
        const float eps = engine.config().rms_norm_eps;
        std::ofstream ef(embed_out, std::ios::binary);
        const uint32_t ehdr[2] = {uint32_t(V), uint32_t(H)};
        ef.write(reinterpret_cast<const char*>(ehdr), sizeof(ehdr));
        std::vector<float> row_f32(static_cast<size_t>(H));
        std::vector<uint16_t> row_f16(static_cast<size_t>(H));
        for (int r = 0; r < V; ++r) {
            hf::ggml_q::dequant_row_cpu(ti.type, base + size_t(r) * rb, row_f32.data(), H);
            double sq = 0.0;
            for (int c = 0; c < H; ++c) sq += double(row_f32[size_t(c)]) * double(row_f32[size_t(c)]);
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / double(H) + double(eps)));
            for (int c = 0; c < H; ++c) row_f16[size_t(c)] = f32_to_f16_bits(row_f32[size_t(c)] * inv);
            ef.write(reinterpret_cast<const char*>(row_f16.data()), row_f16.size() * sizeof(uint16_t));
        }
        std::fprintf(stderr, "[nefon-eagle3-calib] dumped normed token_embd (%d x %d F16) to %s\n",
                     V, H, embed_out.c_str());
    }

    if (!d2t_path.empty() && !lm_sub_out.empty() && engine.gguf().has_tensor("output.weight")) {
        std::ifstream df(d2t_path, std::ios::binary);
        df.seekg(0, std::ios::end);
        const size_t nbytes = size_t(df.tellg());
        df.seekg(0, std::ios::beg);
        const int V_sub = int(nbytes / sizeof(int32_t));
        std::vector<int32_t> d2t(static_cast<size_t>(V_sub));
        df.read(reinterpret_cast<char*>(d2t.data()), nbytes);

        const auto& ti = engine.gguf().get_tensor("output.weight");
        const size_t rb = hf::ggml_q::row_bytes(ti.type, H);
        const uint8_t* base = static_cast<const uint8_t*>(engine.gguf().raw_ptr("output.weight"));
        std::ofstream lmf(lm_sub_out, std::ios::binary);
        const uint32_t lhdr[2] = {uint32_t(V_sub), uint32_t(H)};
        lmf.write(reinterpret_cast<const char*>(lhdr), sizeof(lhdr));
        std::vector<float> row_f32(static_cast<size_t>(H));
        std::vector<uint16_t> row_f16(static_cast<size_t>(H));
        for (int i = 0; i < V_sub; ++i) {
            const int r = std::clamp(d2t[size_t(i)], 0, V - 1);
            hf::ggml_q::dequant_row_cpu(ti.type, base + size_t(r) * rb, row_f32.data(), H);
            for (int c = 0; c < H; ++c) row_f16[size_t(c)] = f32_to_f16_bits(row_f32[size_t(c)]);
            lmf.write(reinterpret_cast<const char*>(row_f16.data()), row_f16.size() * sizeof(uint16_t));
        }
        std::fprintf(stderr, "[nefon-eagle3-calib] dumped subset lm_head (%d x %d F16) to %s\n",
                     V_sub, H, lm_sub_out.c_str());
    }

    if (corpus_path.empty()) return 0;

    // Allocate device tap buffer [5, seq_len, H] for fast full-sequence BF16 WMMA prefill!
    constexpr int kTopK = 16;
    constexpr int kTapIdx[3] = {0, 2, 4}; // layers 2, 26, 50
    float* d_taps = nullptr;
    if (cudaMalloc(&d_taps, size_t(5) * size_t(seq_len) * size_t(H) * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed for d_taps\n");
        return 1;
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Failed to open %s for writing\n", out_path.c_str());
        (void)cudaFree(d_taps);
        return 1;
    }
    const uint32_t magic = use_q4 ? 0x34474145u : 0x33474145u;
    const uint32_t hdr[4] = {magic, uint32_t(H), 3u, uint32_t(kTopK)};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

    std::vector<float> h_taps_blk(size_t(5) * size_t(seq_len) * size_t(H));
    std::vector<int32_t> seq_ids32;
    std::vector<float>   seq_scales_f32;
    std::vector<int8_t>  seq_i8;
    std::vector<uint16_t> seq_scales_f16;
    std::vector<uint8_t>  seq_q4;
    std::vector<int32_t> seq_topk_ids;
    std::vector<uint16_t> seq_topk_vals;

    const int n_threads = std::max(1, std::min(8, int(std::thread::hardware_concurrency())));
    const int nb64 = H >> 6;

    int64_t total_toks = 0;
    int64_t total_seqs = 0;
    const auto t0 = std::chrono::steady_clock::now();

    auto flush_seq = [&](const std::vector<int64_t>& ids) {
        const int L = int(ids.size());
        if (L < 32 || L > seq_len) return;
        engine.reset();
        seq_ids32.resize(size_t(L));
        for (int p = 0; p < L; ++p) seq_ids32[size_t(p)] = static_cast<int32_t>(ids[size_t(p)]);
        if (use_q4) {
            seq_scales_f16.resize(size_t(L) * 3ULL * size_t(nb64));
            seq_q4.resize(size_t(L) * 3ULL * size_t(H >> 1));
        } else {
            seq_scales_f32.resize(size_t(L) * 3ULL);
            seq_i8.resize(size_t(L) * 3ULL * size_t(H));
        }
        seq_topk_ids.resize(size_t(L) * size_t(kTopK));
        seq_topk_vals.resize(size_t(L) * size_t(kTopK));

        engine.prefill_with_taps_and_topk64(
            ids.data(), L, d_taps,
            [&](int past_len, int chunk_len, const float* dt, const int32_t* h_tk_ids, const float* h_tk_vals) {
                if (cudaMemcpy(h_taps_blk.data(), dt,
                               size_t(5) * size_t(chunk_len) * size_t(H) * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    throw std::runtime_error("cudaMemcpy d_taps failed");
                }
                auto worker = [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        const int p = past_len + b;
                        for (int c = 0; c < 3; ++c) {
                            const float* src = h_taps_blk.data() + (size_t(kTapIdx[c]) * size_t(chunk_len) + size_t(b)) * size_t(H);
                            if (use_q4) {
                                uint16_t* sc_dst = seq_scales_f16.data() + (size_t(p) * 3ULL + size_t(c)) * size_t(nb64);
                                uint8_t* q4_dst  = seq_q4.data() + (size_t(p) * 3ULL + size_t(c)) * size_t(H >> 1);
                                quantize_row_q4(src, sc_dst, q4_dst, H);
                            } else {
                                int8_t* dst = seq_i8.data() + (size_t(p) * 3ULL + size_t(c)) * size_t(H);
                                seq_scales_f32[size_t(p) * 3ULL + size_t(c)] = quantize_row_i8(src, dst, H);
                            }
                        }
                        for (int k = 0; k < kTopK; ++k) {
                            seq_topk_ids[size_t(p) * size_t(kTopK) + size_t(k)] = h_tk_ids[size_t(b) * 64ULL + size_t(k)];
                            seq_topk_vals[size_t(p) * size_t(kTopK) + size_t(k)] = f32_to_f16_bits(h_tk_vals[size_t(b) * 64ULL + size_t(k)]);
                        }
                    }
                };
                if (n_threads <= 1 || chunk_len < 64) {
                    worker(0, chunk_len);
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(size_t(n_threads));
                    const int span = (chunk_len + n_threads - 1) / n_threads;
                    for (int ti = 0; ti < n_threads; ++ti) {
                        const int b0 = ti * span;
                        const int b1 = std::min(chunk_len, b0 + span);
                        if (b0 < b1) ths.emplace_back(worker, b0, b1);
                    }
                    for (auto& th : ths) th.join();
                }
            });

        const uint32_t uL = static_cast<uint32_t>(L);
        out.write(reinterpret_cast<const char*>(&uL), sizeof(uL));
        out.write(reinterpret_cast<const char*>(seq_ids32.data()), seq_ids32.size() * sizeof(int32_t));
        if (use_q4) {
            out.write(reinterpret_cast<const char*>(seq_scales_f16.data()), seq_scales_f16.size() * sizeof(uint16_t));
            out.write(reinterpret_cast<const char*>(seq_q4.data()), seq_q4.size() * sizeof(uint8_t));
        } else {
            out.write(reinterpret_cast<const char*>(seq_scales_f32.data()), seq_scales_f32.size() * sizeof(float));
            out.write(reinterpret_cast<const char*>(seq_i8.data()), seq_i8.size() * sizeof(int8_t));
        }
        out.write(reinterpret_cast<const char*>(seq_topk_ids.data()), seq_topk_ids.size() * sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(seq_topk_vals.data()), seq_topk_vals.size() * sizeof(uint16_t));

        total_toks += L;
        ++total_seqs;
        if ((total_seqs % 100) == 0) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[nefon-eagle3-calib] %lld seqs, %lld / %lld tok (%.0f tok/s, %.1fs)\n",
                         (long long)total_seqs, (long long)total_toks, (long long)max_tokens,
                         double(total_toks) / std::max(0.01, sec), sec);
        }
    };

    std::ifstream in(corpus_path);
    if (!in) {
        std::fprintf(stderr, "Failed to open corpus %s\n", corpus_path.c_str());
        (void)cudaFree(d_taps);
        return 1;
    }
    std::string line;
    std::vector<int64_t> buf;
    while (total_toks < max_tokens && std::getline(in, line)) {
        if (line.empty()) continue;
        std::string txt = line;
        bool pre_tokenized = false;
        std::vector<int64_t> toks;
        if (line.front() == '{') {
            try {
                auto j = nlohmann::json::parse(line);
                if (j.contains("token_ids") && j["token_ids"].is_array()) {
                    pre_tokenized = true;
                    toks.reserve(j["token_ids"].size());
                    for (const auto& v : j["token_ids"]) toks.push_back(v.get<int64_t>());
                } else if (j.contains("text") && j["text"].is_string()) {
                    txt = j["text"].get<std::string>();
                } else if (j.contains("content") && j["content"].is_string()) {
                    txt = j["content"].get<std::string>();
                }
            } catch (...) {}
        }
        if (!pre_tokenized) {
            toks = tok.encode(txt, true);
        }
        // Pack all documents into full `seq_len` (512-tok) chunks for maximum WMMA throughput
        // (zero wasted short tails!).
        buf.insert(buf.end(), toks.begin(), toks.end());
        while (int(buf.size()) >= seq_len && total_toks < max_tokens) {
            std::vector<int64_t> chunk(buf.begin(), buf.begin() + seq_len);
            buf.erase(buf.begin(), buf.begin() + seq_len);
            flush_seq(chunk);
        }
    }
    if (int(buf.size()) >= 32 && total_toks < max_tokens) {
        flush_seq(buf);
    }

    (void)cudaFree(d_taps);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[nefon-eagle3-calib] DONE (%s): %lld seqs, %lld tokens in %.1fs (%.0f tok/s) -> %s\n",
                 use_q4 ? "EAG4" : "EAG3", (long long)total_seqs, (long long)total_toks,
                 sec, double(total_toks) / std::max(0.01, sec), out_path.c_str());
    return 0;
}
