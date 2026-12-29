#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"
#include "dsv41_vision.cuh"

#include <json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hf::dsv41;
using json = nlohmann::json;
namespace fs = std::filesystem;

static int probe_image_num_tokens(
    const std::string& src,
    const Dsv41VisionConfig& vcfg,
    std::unordered_map<std::string, int>& cache
) {
    auto it = cache.find(src);
    if (it != cache.end()) return it->second;

    const Dsv41ImagePlan pl = Dsv41VisionEncoder::plan_image_file(src, vcfg, 30000, nullptr);
    const int ntok = pl.num_tokens();
    cache[src] = ntok;
    return ntok;
}

struct ExpandedSeq {
    std::vector<int32_t> token_ids;
    std::vector<json> image_spans;
};

static ExpandedSeq expand_image_placeholders(
    const Dsv41EncodedPrompt& ep,
    int32_t img_tid,
    const Dsv41VisionConfig& vcfg,
    std::unordered_map<std::string, int>& dim_cache
) {
    ExpandedSeq out;
    if (ep.image_sources.empty()) {
        out.token_ids = ep.token_ids;
        return out;
    }
    size_t img_idx = 0;
    out.token_ids.reserve(ep.token_ids.size() + ep.image_sources.size() * 512);
    for (int32_t tid : ep.token_ids) {
        if (tid != img_tid) {
            out.token_ids.push_back(tid);
            continue;
        }
        if (img_idx >= ep.image_sources.size()) {
            throw std::runtime_error("Image placeholder count mismatch");
        }
        const std::string& src = ep.image_sources[img_idx++];
        const int ntok = probe_image_num_tokens(src, vcfg, dim_cache);
        const int start = static_cast<int>(out.token_ids.size());
        for (int k = 0; k < ntok; ++k) out.token_ids.push_back(img_tid);
        out.image_spans.push_back({{"start", start}, {"len", ntok}, {"source", src}});
    }
    return out;
}

static int run_tokenize(const std::string& model_dir, const std::string& in_path, const std::string& out_path) {
    Dsv41Config cfg = Dsv41Config::load_from_model_dir(model_dir);
    Dsv41VisionConfig vcfg = Dsv41VisionConfig::load_from_model_dir(model_dir);
    Dsv41Tokenizer tok;
    tok.load(model_dir, cfg);
    std::ifstream ifs(in_path);
    if (!ifs) {
        std::fprintf(stderr, "Cannot open input: %s\n", in_path.c_str());
        return 1;
    }
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "Cannot open output: %s\n", out_path.c_str());
        return 1;
    }

    const int32_t kThinkEndId = tok.think_end_id();
    const int32_t kEosId = tok.eos_token_id();
    const int32_t kImgTid = tok.image_token_id();
    std::unordered_map<std::string, int> img_ntok_cache;

    std::string line;
    int n_ok = 0, n_err = 0, n_mm = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        try {
            json row = json::parse(line);
            const std::string id = row.at("id").get<std::string>();
            const std::string effort_s = row.value("reasoning_effort", "low");
            bool disable_thinking = false;
            int effort_num = Dsv41Tokenizer::parse_reasoning_effort(effort_s, &disable_thinking);
            const std::string tmode = disable_thinking ? "chat" : "thinking";

            json prompt_obj = json::object();
            prompt_obj["messages"] = row.at("messages");
            if (row.contains("tools") && row["tools"].is_array() && !row["tools"].empty()) {
                prompt_obj["tools"] = row["tools"];
            }
            prompt_obj["thinking_mode"] = tmode;
            if (!disable_thinking) prompt_obj["reasoning_effort"] = effort_num;

            auto ep_prompt = tok.encode_chat_json(prompt_obj.dump(), tmode, /*add_generation_prompt=*/true);

            json full_obj = prompt_obj;
            json asst = json::object();
            asst["role"] = "assistant";
            const auto& a_in = row.at("assistant");
            asst["content"] = a_in.value("content", "");
            if (!disable_thinking && a_in.contains("reasoning_content") && a_in["reasoning_content"].is_string()) {
                asst["reasoning_content"] = a_in["reasoning_content"].get<std::string>();
            }
            if (a_in.contains("tool_calls") && a_in["tool_calls"].is_array() && !a_in["tool_calls"].empty()) {
                asst["tool_calls"] = a_in["tool_calls"];
            }
            if (a_in.value("wo_eos", false)) {
                asst["wo_eos"] = true;
            }
            full_obj["messages"].push_back(asst);

            auto ep_full = tok.encode_chat_json(full_obj.dump(), tmode, /*add_generation_prompt=*/false);

            auto exp_prompt = expand_image_placeholders(ep_prompt, kImgTid, vcfg, img_ntok_cache);
            auto exp_full = expand_image_placeholders(ep_full, kImgTid, vcfg, img_ntok_cache);

            const size_t plen = exp_prompt.token_ids.size();
            const size_t flen = exp_full.token_ids.size();
            if (flen <= plen) {
                std::fprintf(stderr, "[WARN] %s: flen=%zu <= plen=%zu, skipping\n", id.c_str(), flen, plen);
                ++n_err;
                continue;
            }
            bool prefix_ok = true;
            for (size_t i = 0; i < plen; ++i) {
                if (exp_prompt.token_ids[i] != exp_full.token_ids[i]) {
                    prefix_ok = false;
                    break;
                }
            }
            if (!prefix_ok) {
                std::fprintf(stderr, "[WARN] %s: prompt prefix mismatch (plen=%zu, flen=%zu), skipping\n", id.c_str(), plen, flen);
                ++n_err;
                continue;
            }

            std::vector<int> loss_mask(flen, 0);
            std::vector<int> think_mask(flen, 0);
            int think_end_idx = -1;
            for (size_t i = plen; i < flen; ++i) {
                loss_mask[i] = 1;
                if (!disable_thinking && think_end_idx < 0) {
                    think_mask[i] = 1;
                    if (exp_full.token_ids[i] == kThinkEndId) {
                        think_end_idx = static_cast<int>(i);
                    }
                }
            }

            json out;
            out["id"] = id;
            if (row.contains("pair_id")) out["pair_id"] = row["pair_id"];
            if (row.contains("split")) out["split"] = row["split"];
            if (row.contains("kind")) out["kind"] = row["kind"];
            if (row.contains("domain")) out["domain"] = row["domain"];
            if (row.contains("weight")) out["weight"] = row["weight"];
            if (row.contains("fork_offset")) out["fork_offset"] = row["fork_offset"];
            out["prompt_len"] = plen;
            out["full_len"] = flen;
            out["think_end_idx"] = think_end_idx;
            out["has_eos"] = (exp_full.token_ids.back() == kEosId);
            out["token_ids"] = exp_full.token_ids;
            out["loss_mask"] = loss_mask;
            out["think_mask"] = think_mask;
            if (!exp_full.image_spans.empty()) {
                out["image_spans"] = exp_full.image_spans;
                ++n_mm;
            }
            ofs << out.dump() << "\n";
            ++n_ok;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ERR] tokenize line failed: %s\n", e.what());
            ++n_err;
        }
    }
    std::printf("[TOKENIZE] Done: ok=%d (multimodal=%d) err=%d -> %s\n", n_ok, n_mm, n_err, out_path.c_str());
    return 0;
}

static int run_dump_h20(const std::string& model_dir, const std::string& in_tok_jsonl, const std::string& out_dir, int max_seq) {
    fs::create_directories(out_dir);

    struct ImgSpan {
        int start = 0;
        int len = 0;
        std::string source;
    };
    struct Item {
        std::string id;
        std::vector<int32_t> tokens;
        std::vector<uint8_t> loss_mask;
        std::vector<uint8_t> think_mask;
        std::vector<ImgSpan> image_spans;
    };
    std::vector<Item> items;
    bool need_vision = false;
    {
        std::ifstream ifs(in_tok_jsonl);
        if (!ifs) {
            std::fprintf(stderr, "Cannot open tokenized jsonl: %s\n", in_tok_jsonl.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            json row = json::parse(line);
            Item it;
            it.id = row.at("id").get<std::string>();
            it.tokens = row.at("token_ids").get<std::vector<int32_t>>();
            auto lm = row.at("loss_mask").get<std::vector<int>>();
            auto tm = row.at("think_mask").get<std::vector<int>>();
            if (static_cast<int>(it.tokens.size()) > max_seq) {
                it.tokens.resize(max_seq);
                lm.resize(max_seq);
                tm.resize(max_seq);
            }
            it.loss_mask.resize(lm.size());
            it.think_mask.resize(tm.size());
            for (size_t i = 0; i < lm.size(); ++i) {
                it.loss_mask[i] = static_cast<uint8_t>(lm[i] != 0 ? 1 : 0);
                it.think_mask[i] = static_cast<uint8_t>(tm[i] != 0 ? 1 : 0);
            }
            if (row.contains("image_spans") && row["image_spans"].is_array()) {
                for (const auto& sp : row["image_spans"]) {
                    ImgSpan is;
                    is.start = sp.at("start").get<int>();
                    is.len = sp.at("len").get<int>();
                    is.source = sp.at("source").get<std::string>();
                    if (is.start + is.len <= static_cast<int>(it.tokens.size())) {
                        it.image_spans.push_back(std::move(is));
                    }
                }
            }
            const std::string out_file = out_dir + "/" + it.id + ".bin";
            if (fs::exists(out_file) && fs::file_size(out_file) > 64) {
                continue; // resume support
            }
            if (!it.image_spans.empty()) need_vision = true;
            items.push_back(std::move(it));
        }
    }
    std::printf("[DUMP_H20] Pending sequences to dump: %zu (max_seq=%d, need_vision=%s)\n",
                items.size(), max_seq, need_vision ? "yes" : "no");
    if (items.empty()) return 0;

    Dsv41Engine engine;
    Dsv41EngineOptions opt;
    opt.max_seq_len = std::max(8192, max_seq + 64);
    opt.prefill_chunk = std::min(max_seq, 2048);
    opt.photon_tail_tokens = 256;
    opt.attn_tile_t = 512;
    opt.moe_slice_t = 1024;
    opt.enable_dspark = false;
    opt.verbose = true;
    engine.init(model_dir, opt);

    std::unique_ptr<Dsv41VisionEncoder> vision;
    std::unordered_map<std::string, std::shared_ptr<Dsv41EncodedImage>> vis_cache;
    hf::VisualSourcePolicy vpol;
    vpol.allow_data_uri = true;
    vpol.allow_http = false;
    vpol.allow_local_file = true;
    if (need_vision) {
        vision = std::make_unique<Dsv41VisionEncoder>();
        vision->load(model_dir);
        if (const char* vov = std::getenv("NEFON_DSV41_VISION_OVERLAY"); vov && vov[0] != '\0') {
            vision->set_overlay(vov);
            std::printf("[DUMP_H20] Loaded Dsv41VisionEncoder + vision_overlay=%s\n", vov);
        } else {
            std::printf("[DUMP_H20] Loaded Dsv41VisionEncoder (mmap-only, 0 permanent VRAM)\n");
        }
    }

    const int H = engine.weights().config().hidden_size;
    std::vector<uint16_t> h20_bf16;
    std::vector<float> pre19;
    std::vector<float> ref_lp;
    std::vector<int32_t> top1_ids;
    std::vector<float> top1_vals;

    auto t_all0 = std::chrono::steady_clock::now();
    size_t total_toks = 0;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& it = items[idx];
        const uint32_t T = static_cast<uint32_t>(it.tokens.size());
        auto t0 = std::chrono::steady_clock::now();

        if (!it.image_spans.empty()) {
            std::vector<int> ov_pos;
            std::vector<__nv_bfloat16> ov_rows;
            for (const auto& sp : it.image_spans) {
                auto cit = vis_cache.find(sp.source);
                std::shared_ptr<Dsv41EncodedImage> enc;
                if (cit != vis_cache.end()) {
                    enc = cit->second;
                } else {
                    enc = std::make_shared<Dsv41EncodedImage>(
                        vision->encode_image(sp.source, vpol, engine.weights().gpus()));
                    vis_cache[sp.source] = enc;
                }
                if (enc->plan.num_tokens() != sp.len) {
                    throw std::runtime_error("Image token count mismatch for " + sp.source);
                }
                for (int k = 0; k < sp.len; ++k) ov_pos.push_back(sp.start + k);
                ov_rows.insert(ov_rows.end(), enc->embeds.begin(), enc->embeds.end());
            }
            if (ov_rows.size() != ov_pos.size() * static_cast<size_t>(H)) {
                throw std::runtime_error("ov_rows size mismatch for " + it.id);
            }
            engine.set_embed_overrides(std::move(ov_pos), std::move(ov_rows));
        }

        try {
            engine.extract_l20_boundary_tp4(it.tokens, h20_bf16, pre19, ref_lp, top1_ids, top1_vals);
        } catch (...) {
            engine.clear_embed_overrides();
            throw;
        }
        if (!it.image_spans.empty()) engine.clear_embed_overrides();

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total_toks += T;

        const std::string tmp_file = out_dir + "/" + it.id + ".bin.tmp";
        const std::string out_file = out_dir + "/" + it.id + ".bin";
        std::ofstream ofs(tmp_file, std::ios::binary);
        const uint32_t magic = 0x48323031u; // "H201"
        const uint32_t hc = 4u;
        const uint32_t Hu = static_cast<uint32_t>(H);
        ofs.write(reinterpret_cast<const char*>(&magic), 4);
        ofs.write(reinterpret_cast<const char*>(&T), 4);
        ofs.write(reinterpret_cast<const char*>(&hc), 4);
        ofs.write(reinterpret_cast<const char*>(&Hu), 4);
        ofs.write(reinterpret_cast<const char*>(it.tokens.data()), static_cast<std::streamsize>(T) * 4);
        ofs.write(reinterpret_cast<const char*>(it.loss_mask.data()), static_cast<std::streamsize>(T));
        ofs.write(reinterpret_cast<const char*>(it.think_mask.data()), static_cast<std::streamsize>(T));
        ofs.write(reinterpret_cast<const char*>(h20_bf16.data()), static_cast<std::streamsize>(h20_bf16.size()) * 2);
        ofs.write(reinterpret_cast<const char*>(pre19.data()), static_cast<std::streamsize>(pre19.size()) * 4);
        ofs.write(reinterpret_cast<const char*>(ref_lp.data()), static_cast<std::streamsize>(ref_lp.size()) * 4);
        ofs.write(reinterpret_cast<const char*>(top1_ids.data()), static_cast<std::streamsize>(top1_ids.size()) * 4);
        ofs.write(reinterpret_cast<const char*>(top1_vals.data()), static_cast<std::streamsize>(top1_vals.size()) * 4);
        ofs.close();
        fs::rename(tmp_file, out_file);

        if ((idx + 1) % 10 == 0 || idx + 1 == items.size() || idx == 0) {
            double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
            std::printf("[DUMP_H20] %zu/%zu id=%s T=%u mm=%zu (%.1f ms, avg %.0f tok/s)\n",
                        idx + 1, items.size(), it.id.c_str(), T, it.image_spans.size(), ms,
                        total_toks / std::max(tot_s, 1e-6));
            std::fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s --tokenize <model_dir> <in_chat.jsonl> <out_tok.jsonl>\n"
            "  %s --dump-h20 <model_dir> <in_tok.jsonl> <out_dir> [max_seq=8192]\n",
            argv[0], argv[0]);
        return 1;
    }
    const std::string mode = argv[1];
    if (mode == "--tokenize") {
        return run_tokenize(argv[2], argv[3], argv[4]);
    } else if (mode == "--dump-h20") {
        int max_seq = (argc >= 6) ? std::atoi(argv[5]) : 8192;
        return run_dump_h20(argv[2], argv[3], argv[4], max_seq);
    }
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
