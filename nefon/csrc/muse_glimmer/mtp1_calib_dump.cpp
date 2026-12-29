#include "ggml_quants.cuh"
#include "muse_glimmer_chat.hpp"
#include "muse_glimmer_engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <json.hpp>
#include <string>
#include <vector>

using namespace hf::muse_glimmer;

namespace {

std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const __half h = __float2half(src[i]);
        std::memcpy(&dst[i], &h, sizeof(uint16_t));
    }
    return dst;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string corpus_path;
    std::string out_path = "/tmp/mg_mtp1_calib.bin";
    std::string lm_head_out;
    int max_tokens = 32768;
    int seq_len = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--lm-head-out" && i + 1 < argc) lm_head_out = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) seq_len = std::min(512, std::stoi(argv[++i]));
    }
    if (model_path.empty() || corpus_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <gguf_or_dir> --corpus <jsonl_or_txt> [--out <bin>] [--max-tokens 32768]\n", argv[0]);
        return 2;
    }

    MuseGlimmerInitOptions opt;
    opt.max_seq_len = 8192;
    opt.prefill_chunk = seq_len;
    opt.enable_photon = false;

    MuseGlimmerEngine engine;
    engine.init(model_path, opt);

    MuseGlimmerTokenizer tok;
    tok.load_from_gguf(engine.gguf());

    const int H = engine.config().hidden_size;
    std::vector<float> h_out_norm(size_t(H), 1.0f);
    if (engine.out_norm_ptr()) {
        cudaMemcpy(h_out_norm.data(), engine.out_norm_ptr(), size_t(H) * sizeof(float), cudaMemcpyDeviceToHost);
    }

    int32_t* d_toks = nullptr;
    float* d_emb = nullptr;
    cudaMalloc(&d_toks, size_t(seq_len) * sizeof(int32_t));
    cudaMalloc(&d_emb, size_t(seq_len) * size_t(H) * sizeof(float));

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Failed to open %s\n", out_path.c_str());
        return 1;
    }
    if (!lm_head_out.empty() && engine.gguf().has_tensor("output.weight")) {
        const auto& ti = engine.gguf().get_tensor("output.weight");
        const int V = engine.config().vocab_size;
        const size_t rb = hf::ggml_q::row_bytes(ti.type, H);
        const uint8_t* base = static_cast<const uint8_t*>(engine.gguf().raw_ptr("output.weight"));
        std::ofstream lmf(lm_head_out, std::ios::binary);
        const uint32_t lhdr[2] = {uint32_t(V), uint32_t(H)};
        lmf.write(reinterpret_cast<const char*>(lhdr), sizeof(lhdr));
        std::vector<float> row_f32(static_cast<size_t>(H));
        std::vector<uint16_t> row_f16(static_cast<size_t>(H));
        for (int r = 0; r < V; ++r) {
            hf::ggml_q::dequant_row_cpu(ti.type, base + size_t(r) * rb, row_f32.data(), H);
            for (int c = 0; c < H; ++c) {
                const __half h = __float2half(row_f32[size_t(c)]);
                std::memcpy(&row_f16[size_t(c)], &h, sizeof(uint16_t));
            }
            lmf.write(reinterpret_cast<const char*>(row_f16.data()), row_f16.size() * sizeof(uint16_t));
        }
        std::printf("[nefon-mtp1-calib] dumped lm_head (%d x %d F16) to %s\n", V, H, lm_head_out.c_str());
    }

    const uint32_t magic = 0x3250544Du; // "MTP2" (includes int32 token IDs per seq)
    const uint32_t hdr[2] = {magic, uint32_t(H)};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(h_out_norm.data()), size_t(H) * sizeof(float));

    std::ifstream in(corpus_path);
    std::string line;
    std::vector<int64_t> buf;
    int total_toks = 0;
    int seqs = 0;

    auto flush_seq = [&](const std::vector<int64_t>& ids) {
        const int L = static_cast<int>(ids.size());
        if (L < 8) return;
        engine.reset();
        engine.prefill(ids.data(), L, nullptr);

        std::vector<int32_t> ids32(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) ids32[size_t(i)] = static_cast<int32_t>(ids[size_t(i)]);
        cudaMemcpyAsync(d_toks, ids32.data(), size_t(L) * sizeof(int32_t), cudaMemcpyHostToDevice, engine.stream());
        hf::ggml_q::launch_ggml_embed_lookup(engine.embed_type(), engine.embed_ptr(), d_toks, d_emb, L, H, engine.stream());

        std::vector<float> h_hid(size_t(L) * size_t(H));
        std::vector<float> h_emb(size_t(L) * size_t(H));
        cudaMemcpyAsync(h_hid.data(), engine.hidden_buffer(), size_t(L) * size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, engine.stream());
        cudaMemcpyAsync(h_emb.data(), d_emb, size_t(L) * size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, engine.stream());
        cudaStreamSynchronize(engine.stream());

        auto hid16 = f32_to_f16_vec(h_hid);
        auto emb16 = f32_to_f16_vec(h_emb);
        const uint32_t uL = static_cast<uint32_t>(L);
        out.write(reinterpret_cast<const char*>(&uL), sizeof(uL));
        out.write(reinterpret_cast<const char*>(ids32.data()), ids32.size() * sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(emb16.data()), emb16.size() * sizeof(uint16_t));
        out.write(reinterpret_cast<const char*>(hid16.data()), hid16.size() * sizeof(uint16_t));
        total_toks += L;
        ++seqs;
    };

    while (total_toks < max_tokens && std::getline(in, line)) {
        if (line.empty()) continue;
        std::string txt = line;
        if (line.front() == '{') {
            try {
                auto j = nlohmann::json::parse(line);
                if (j.contains("text") && j["text"].is_string()) txt = j["text"].get<std::string>();
                else if (j.contains("message") && j["message"].is_object()) txt = j["message"].dump();
                else if (j.contains("content") && j["content"].is_string()) txt = j["content"].get<std::string>();
            } catch (...) {}
        }
        auto toks = tok.encode(txt, false);
        buf.insert(buf.end(), toks.begin(), toks.end());
        while (static_cast<int>(buf.size()) >= seq_len && total_toks < max_tokens) {
            std::vector<int64_t> chunk(buf.begin(), buf.begin() + seq_len);
            buf.erase(buf.begin(), buf.begin() + seq_len);
            flush_seq(chunk);
        }
    }
    if (static_cast<int>(buf.size()) >= 8 && total_toks < max_tokens) {
        flush_seq(buf);
    }

    cudaFree(d_toks);
    cudaFree(d_emb);
    std::printf("[nefon-mtp1-calib] dumped %d seqs, %d tokens to %s\n", seqs, total_toks, out_path.c_str());
    return 0;
}
