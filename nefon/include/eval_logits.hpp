#pragma once

// Exact FP64-accumulated OpenAI logprobs/top_logprobs helpers and binary FP32
// logit/perplexity evaluation serialization (`NFLG` v1) for Nefon quality gates
// (`D_KL(P_base || P_pr)`, Perplexity, OpenAI /v1/chat/completions & /v1/completions).
//
// Header-only C++20, zero GPU/CUDA/HIP dependencies (portable across Linux/Windows/macOS).

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {

struct TokenLogprobEntry {
    int64_t token_id = 0;
    float logprob = 0.0f;
    std::vector<std::pair<int64_t, float>> top; // (token_id, logprob), descending by logprob
};

struct LogprobRequest {
    bool enabled = false;
    int top_logprobs = 0; // clamped to [0, 20]
};

// Parse OpenAI `logprobs` / `top_logprobs` request fields for both:
//   - `/v1/chat/completions` (`is_completions_api == false`): `logprobs: bool` (or int shorthand) + `top_logprobs: 0..20`
//   - `/v1/completions`      (`is_completions_api == true`):  `logprobs: int` (0..20) or `bool` + optional `top_logprobs`
inline LogprobRequest parse_openai_logprobs_request(const nlohmann::json& body,
                                                    bool is_completions_api = false) {
    LogprobRequest req;
    bool explicit_false = false;
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        const auto& lp = body["logprobs"];
        if (lp.is_boolean()) {
            req.enabled = lp.get<bool>();
            explicit_false = !req.enabled;
        } else if (lp.is_number_integer()) {
            const int n = lp.get<int>();
            if (n < 0) {
                throw std::invalid_argument("logprobs must be >= 0");
            }
            req.enabled = true;
            req.top_logprobs = std::clamp(n, 0, 20);
        } else {
            throw std::invalid_argument("logprobs must be a boolean or integer");
        }
    }
    if (body.contains("top_logprobs") && !body["top_logprobs"].is_null()) {
        const auto& tlp = body["top_logprobs"];
        if (!tlp.is_number_integer()) {
            throw std::invalid_argument("top_logprobs must be an integer");
        }
        const int n = tlp.get<int>();
        if (n < 0 || n > 20) {
            throw std::invalid_argument("top_logprobs must be in [0, 20]");
        }
        req.top_logprobs = n;
        if (n > 0 && !explicit_false && is_completions_api) {
            req.enabled = true;
        }
    }
    if (!req.enabled) {
        req.top_logprobs = 0;
    }
    return req;
}

// Compute exact FP64 max logit, argmax token id, and full-vocab log-sum-exp.
inline void compute_logsumexp_f64(const float* logits,
                                  int vocab_size,
                                  double& out_lse,
                                  int32_t& out_top1_id,
                                  float& out_top1_logit) {
    if (!logits || vocab_size <= 0) {
        throw std::invalid_argument("compute_logsumexp_f64: empty logits");
    }
    double max_val = -std::numeric_limits<double>::infinity();
    int32_t best_id = 0;
    for (int i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isfinite(v) && v > max_val) {
            max_val = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    if (!std::isfinite(max_val)) {
        out_lse = 0.0;
        out_top1_id = 0;
        out_top1_logit = 0.0f;
        return;
    }
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isfinite(v)) {
            sum_exp += std::exp(v - max_val);
        }
    }
    out_lse = max_val + std::log(sum_exp);
    out_top1_id = best_id;
    out_top1_logit = logits[best_id];
}

// Extract descending top-K `(token_id, logit)` pairs in O(V + K log K) with
// deterministic tie-breaking (higher logit first, then smaller token_id).
inline void extract_topk_logits(const float* logits,
                                int vocab_size,
                                int top_k,
                                std::vector<int32_t>& out_ids,
                                std::vector<float>& out_vals) {
    out_ids.clear();
    out_vals.clear();
    if (!logits || vocab_size <= 0 || top_k <= 0) return;
    const int k = std::min(top_k, vocab_size);

    using Pair = std::pair<float, int32_t>;
    // Min-heap comparator: worst element (smallest logit, or largest id on tie) on top.
    auto worse_on_top = [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    std::vector<Pair> heap;
    heap.reserve(static_cast<size_t>(k));
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        const float eff = std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
        const Pair item{eff, static_cast<int32_t>(i)};
        if (static_cast<int>(heap.size()) < k) {
            heap.push_back(item);
            if (static_cast<int>(heap.size()) == k) {
                std::make_heap(heap.begin(), heap.end(), worse_on_top);
            }
        } else if (worse_on_top(item, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worse_on_top);
            heap.back() = item;
            std::push_heap(heap.begin(), heap.end(), worse_on_top);
        }
    }
    std::sort(heap.begin(), heap.end(), [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    out_ids.reserve(heap.size());
    out_vals.reserve(heap.size());
    for (const auto& p : heap) {
        out_ids.push_back(p.second);
        out_vals.push_back(p.first);
    }
}

// Compute exact chosen-token logprob and optional top-K candidate logprobs from raw FP32 logits.
inline TokenLogprobEntry compute_token_logprob_from_logits(const float* logits,
                                                           int vocab_size,
                                                           int64_t chosen_id,
                                                           int top_logprobs = 0) {
    TokenLogprobEntry entry;
    entry.token_id = chosen_id;
    double lse = 0.0;
    int32_t top1_id = 0;
    float top1_logit = 0.0f;
    compute_logsumexp_f64(logits, vocab_size, lse, top1_id, top1_logit);

    if (chosen_id >= 0 && chosen_id < vocab_size) {
        const double v = static_cast<double>(logits[chosen_id]);
        entry.logprob = std::isfinite(v) ? static_cast<float>(v - lse) : -1e30f;
    } else {
        entry.logprob = -1e30f;
    }

    if (top_logprobs > 0) {
        std::vector<int32_t> ids;
        std::vector<float> vals;
        extract_topk_logits(logits, vocab_size, top_logprobs, ids, vals);
        entry.top.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const float lp = std::isfinite(vals[i]) ? static_cast<float>(static_cast<double>(vals[i]) - lse) : -1e30f;
            entry.top.emplace_back(static_cast<int64_t>(ids[i]), lp);
        }
    }
    return entry;
}

inline nlohmann::json token_bytes_json(const std::string& token_text) {
    nlohmann::json arr = nlohmann::json::array();
    for (unsigned char c : token_text) {
        arr.push_back(static_cast<int>(c));
    }
    return arr;
}

template <class DecodeOneFn>
inline nlohmann::json format_chat_logprob_entry_json(const TokenLogprobEntry& entry,
                                                     DecodeOneFn&& decode_one) {
    const std::string tok_str = decode_one(entry.token_id);
    nlohmann::json top_arr = nlohmann::json::array();
    for (const auto& tp : entry.top) {
        const std::string cand = decode_one(tp.first);
        top_arr.push_back({
            {"token", cand},
            {"logprob", tp.second},
            {"bytes", token_bytes_json(cand)}
        });
    }
    return {
        {"token", tok_str},
        {"logprob", entry.logprob},
        {"bytes", token_bytes_json(tok_str)},
        {"top_logprobs", std::move(top_arr)}
    };
}

template <class DecodeOneFn>
inline nlohmann::json format_chat_logprobs_json(const std::vector<TokenLogprobEntry>& entries,
                                                DecodeOneFn&& decode_one) {
    nlohmann::json content = nlohmann::json::array();
    for (const auto& e : entries) {
        content.push_back(format_chat_logprob_entry_json(e, decode_one));
    }
    return {{"content", std::move(content)}};
}

// OpenAI legacy `/v1/completions` logprobs schema:
//   {"tokens": [...], "token_logprobs": [null|-0.12, ...], "top_logprobs": [null|{tok: lp}, ...], "text_offset": [...]}
// A token with `has_logprob == false` (e.g., position 0 when `echo: true`) emits `null`.
template <class DecodeOneFn>
inline nlohmann::json format_completions_logprobs_json(const std::vector<TokenLogprobEntry>& entries,
                                                       const std::vector<bool>& has_logprob,
                                                       DecodeOneFn&& decode_one,
                                                       bool include_top_map = true) {
    nlohmann::json tokens = nlohmann::json::array();
    nlohmann::json token_lps = nlohmann::json::array();
    nlohmann::json top_lps = nlohmann::json::array();
    nlohmann::json offsets = nlohmann::json::array();
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const std::string s = decode_one(entries[i].token_id);
        tokens.push_back(s);
        offsets.push_back(offset);
        offset += s.size();
        const bool valid = (i < has_logprob.size()) ? has_logprob[i] : true;
        if (!valid) {
            token_lps.push_back(nullptr);
            top_lps.push_back(nullptr);
        } else {
            token_lps.push_back(entries[i].logprob);
            if (include_top_map) {
                nlohmann::json mp = nlohmann::json::object();
                for (const auto& tp : entries[i].top) {
                    mp[decode_one(tp.first)] = tp.second;
                }
                if (mp.empty()) {
                    mp[s] = entries[i].logprob;
                }
                top_lps.push_back(std::move(mp));
            } else {
                top_lps.push_back(nullptr);
            }
        }
    }
    return {
        {"tokens", std::move(tokens)},
        {"token_logprobs", std::move(token_lps)},
        {"top_logprobs", std::move(top_lps)},
        {"text_offset", std::move(offsets)}
    };
}

// ============================================================================
// Binary FP32 / Top-K Logits Dump Format (`NFLG` v1) for `--eval-logits`
// ============================================================================

inline constexpr uint32_t kEvalLogitsMagic   = 0x474C464Eu; // "NFLG" little-endian
inline constexpr uint32_t kEvalLogitsVersion = 1u;

struct EvalLogitsRecord {
    std::string id;
    uint32_t prompt_tokens = 0;
    uint32_t eval_mode = 0;       // 0 = next-token logits only, 1 = next-token + teacher-forced PPL
    int32_t top1_token_id = 0;
    float top1_logit = 0.0f;
    double logsumexp = 0.0;       // Exact FP64 full-vocab logsumexp
    double prefill_ms = 0.0;

    // Dense payload when file header `topk == 0`: `dense_logits.size() == vocab_size`.
    std::vector<float> dense_logits;
    // Sparse payload when file header `topk > 0`: `top_ids.size() == top_logits.size() <= topk`.
    std::vector<int32_t> top_ids;
    std::vector<float> top_logits;

    // Optional exact teacher-forced per-token logprobs (`eval_mode == 1`).
    std::vector<int32_t> ppl_target_ids;
    std::vector<float> ppl_logprobs;
};

struct EvalLogitsFile {
    uint32_t vocab_size = 0;
    uint32_t topk = 0;            // 0 = full dense FP32 vocab, >0 = top-K sparse FP32
    uint32_t flags = 0;
    nlohmann::json metadata = nlohmann::json::object();
    std::vector<EvalLogitsRecord> records;
};

inline EvalLogitsRecord build_eval_logits_record(const std::string& id,
                                                 uint32_t prompt_tokens,
                                                 const float* logits,
                                                 uint32_t vocab_size,
                                                 uint32_t topk,
                                                 double prefill_ms,
                                                 const std::vector<int32_t>* ppl_target_ids = nullptr,
                                                 const std::vector<float>* ppl_logprobs = nullptr) {
    EvalLogitsRecord rec;
    rec.id = id;
    rec.prompt_tokens = prompt_tokens;
    rec.prefill_ms = prefill_ms;
    compute_logsumexp_f64(logits, static_cast<int>(vocab_size), rec.logsumexp, rec.top1_token_id, rec.top1_logit);

    if (topk == 0) {
        rec.dense_logits.assign(logits, logits + vocab_size);
    } else {
        extract_topk_logits(logits, static_cast<int>(vocab_size), static_cast<int>(topk), rec.top_ids, rec.top_logits);
    }

    if (ppl_target_ids && ppl_logprobs && !ppl_target_ids->empty()) {
        if (ppl_target_ids->size() != ppl_logprobs->size()) {
            throw std::invalid_argument("build_eval_logits_record: ppl_target_ids / ppl_logprobs size mismatch");
        }
        rec.eval_mode = 1;
        rec.ppl_target_ids = *ppl_target_ids;
        rec.ppl_logprobs = *ppl_logprobs;
    }
    return rec;
}

namespace detail {

template <class T>
inline void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
}

template <class T>
inline void read_pod(std::istream& is, T& v) {
    is.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
    if (!is) throw std::runtime_error("eval_logits: unexpected EOF while reading binary file");
}

} // namespace detail

inline void write_eval_logits_file(const std::string& path, const EvalLogitsFile& file) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Cannot open eval-logits output file for writing: " + path);
    }
    const uint32_t num_records = static_cast<uint32_t>(file.records.size());
    detail::write_pod(ofs, kEvalLogitsMagic);
    detail::write_pod(ofs, kEvalLogitsVersion);
    detail::write_pod(ofs, file.vocab_size);
    detail::write_pod(ofs, file.topk);
    detail::write_pod(ofs, num_records);
    detail::write_pod(ofs, file.flags);

    const std::string meta_str = file.metadata.dump();
    const uint32_t meta_len = static_cast<uint32_t>(meta_str.size());
    detail::write_pod(ofs, meta_len);
    if (meta_len > 0) ofs.write(meta_str.data(), static_cast<std::streamsize>(meta_len));

    for (const auto& rec : file.records) {
        const uint32_t id_len = static_cast<uint32_t>(rec.id.size());
        detail::write_pod(ofs, id_len);
        if (id_len > 0) ofs.write(rec.id.data(), static_cast<std::streamsize>(id_len));
        detail::write_pod(ofs, rec.prompt_tokens);
        detail::write_pod(ofs, rec.eval_mode);
        detail::write_pod(ofs, rec.top1_token_id);
        detail::write_pod(ofs, rec.top1_logit);
        detail::write_pod(ofs, rec.logsumexp);
        detail::write_pod(ofs, rec.prefill_ms);

        if (file.topk == 0) {
            const uint32_t n = static_cast<uint32_t>(rec.dense_logits.size());
            if (n != file.vocab_size) {
                throw std::runtime_error("eval_logits: dense record length mismatch for id=" + rec.id);
            }
            detail::write_pod(ofs, n);
            if (n > 0) {
                ofs.write(reinterpret_cast<const char*>(rec.dense_logits.data()),
                          static_cast<std::streamsize>(n * sizeof(float)));
            }
        } else {
            const uint32_t n = static_cast<uint32_t>(rec.top_ids.size());
            if (n != rec.top_logits.size()) {
                throw std::runtime_error("eval_logits: sparse record id/val size mismatch for id=" + rec.id);
            }
            detail::write_pod(ofs, n);
            if (n > 0) {
                ofs.write(reinterpret_cast<const char*>(rec.top_ids.data()),
                          static_cast<std::streamsize>(n * sizeof(int32_t)));
                ofs.write(reinterpret_cast<const char*>(rec.top_logits.data()),
                          static_cast<std::streamsize>(n * sizeof(float)));
            }
        }

        const uint32_t ppl_n = static_cast<uint32_t>(rec.ppl_target_ids.size());
        if (ppl_n != rec.ppl_logprobs.size()) {
            throw std::runtime_error("eval_logits: ppl array mismatch for id=" + rec.id);
        }
        detail::write_pod(ofs, ppl_n);
        if (ppl_n > 0) {
            ofs.write(reinterpret_cast<const char*>(rec.ppl_target_ids.data()),
                      static_cast<std::streamsize>(ppl_n * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char*>(rec.ppl_logprobs.data()),
                      static_cast<std::streamsize>(ppl_n * sizeof(float)));
        }
    }
    if (!ofs) {
        throw std::runtime_error("Failed writing eval-logits binary file: " + path);
    }
}

inline EvalLogitsFile read_eval_logits_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open eval-logits file for reading: " + path);
    }
    uint32_t magic = 0, version = 0, num_records = 0;
    EvalLogitsFile out;
    detail::read_pod(ifs, magic);
    detail::read_pod(ifs, version);
    detail::read_pod(ifs, out.vocab_size);
    detail::read_pod(ifs, out.topk);
    detail::read_pod(ifs, num_records);
    detail::read_pod(ifs, out.flags);
    if (magic != kEvalLogitsMagic) {
        throw std::runtime_error("Invalid eval-logits magic in file: " + path);
    }
    if (version != kEvalLogitsVersion) {
        throw std::runtime_error("Unsupported eval-logits format version: " + std::to_string(version));
    }

    uint32_t meta_len = 0;
    detail::read_pod(ifs, meta_len);
    if (meta_len > (64u << 20)) {
        throw std::runtime_error("eval-logits metadata exceeds 64 MiB safety limit");
    }
    if (meta_len > 0) {
        std::string meta_str(meta_len, '\0');
        ifs.read(meta_str.data(), static_cast<std::streamsize>(meta_len));
        if (!ifs) throw std::runtime_error("eval-logits EOF in metadata");
        out.metadata = nlohmann::json::parse(meta_str);
    }

    out.records.resize(num_records);
    for (uint32_t r = 0; r < num_records; ++r) {
        auto& rec = out.records[r];
        uint32_t id_len = 0;
        detail::read_pod(ifs, id_len);
        if (id_len > (1u << 20)) throw std::runtime_error("eval-logits id too long");
        rec.id.resize(id_len);
        if (id_len > 0) {
            ifs.read(rec.id.data(), static_cast<std::streamsize>(id_len));
            if (!ifs) throw std::runtime_error("eval-logits EOF in record id");
        }
        detail::read_pod(ifs, rec.prompt_tokens);
        detail::read_pod(ifs, rec.eval_mode);
        detail::read_pod(ifs, rec.top1_token_id);
        detail::read_pod(ifs, rec.top1_logit);
        detail::read_pod(ifs, rec.logsumexp);
        detail::read_pod(ifs, rec.prefill_ms);

        uint32_t payload_n = 0;
        detail::read_pod(ifs, payload_n);
        if (out.topk == 0) {
            if (payload_n != out.vocab_size) {
                throw std::runtime_error("eval-logits dense payload count != vocab_size");
            }
            rec.dense_logits.resize(payload_n);
            if (payload_n > 0) {
                ifs.read(reinterpret_cast<char*>(rec.dense_logits.data()),
                         static_cast<std::streamsize>(payload_n * sizeof(float)));
                if (!ifs) throw std::runtime_error("eval-logits EOF in dense logits");
            }
        } else {
            if (payload_n > out.vocab_size) {
                throw std::runtime_error("eval-logits sparse payload count > vocab_size");
            }
            rec.top_ids.resize(payload_n);
            rec.top_logits.resize(payload_n);
            if (payload_n > 0) {
                ifs.read(reinterpret_cast<char*>(rec.top_ids.data()),
                         static_cast<std::streamsize>(payload_n * sizeof(int32_t)));
                ifs.read(reinterpret_cast<char*>(rec.top_logits.data()),
                         static_cast<std::streamsize>(payload_n * sizeof(float)));
                if (!ifs) throw std::runtime_error("eval-logits EOF in sparse logits");
            }
        }

        uint32_t ppl_n = 0;
        detail::read_pod(ifs, ppl_n);
        if (ppl_n > (1u << 26)) throw std::runtime_error("eval-logits ppl_n exceeds limit");
        rec.ppl_target_ids.resize(ppl_n);
        rec.ppl_logprobs.resize(ppl_n);
        if (ppl_n > 0) {
            ifs.read(reinterpret_cast<char*>(rec.ppl_target_ids.data()),
                     static_cast<std::streamsize>(ppl_n * sizeof(int32_t)));
            ifs.read(reinterpret_cast<char*>(rec.ppl_logprobs.data()),
                     static_cast<std::streamsize>(ppl_n * sizeof(float)));
            if (!ifs) throw std::runtime_error("eval-logits EOF in ppl logprobs");
        }
    }
    return out;
}

// Compute D_KL(P_base || P_cand) in FP64 between two EvalLogitsRecords (supports full
// dense vocab, sparse top-K dumps, and mixed dense-vs-sparse using exact full-vocab
// logsumexp lumped tail mass so coarse-grained self-KL is identically 0.0).
inline double compute_record_kl_f64(const EvalLogitsRecord& base,
                                    const EvalLogitsRecord& cand,
                                    uint32_t vocab_size) {
    if (!base.dense_logits.empty() && !cand.dense_logits.empty()) {
        const size_t n = std::min(base.dense_logits.size(), cand.dense_logits.size());
        double kl = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double log_p = static_cast<double>(base.dense_logits[i]) - base.logsumexp;
            const double log_q = static_cast<double>(cand.dense_logits[i]) - cand.logsumexp;
            const double p = std::exp(log_p);
            if (p > 0.0) {
                kl += p * (log_p - log_q);
            }
        }
        return std::max(0.0, kl);
    }

    // Mixed: dense base vs sparse top-K candidate.
    // Evaluate exact sum on cand's top-K support S plus lumped tail bin (P_tail, Q_tail).
    if (!base.dense_logits.empty() && cand.dense_logits.empty()) {
        double kl = 0.0;
        double base_in_s = 0.0;
        double cand_in_s = 0.0;
        for (size_t i = 0; i < cand.top_ids.size(); ++i) {
            const int32_t tok = cand.top_ids[i];
            if (tok < 0 || static_cast<size_t>(tok) >= base.dense_logits.size()) continue;
            const double log_p = static_cast<double>(base.dense_logits[static_cast<size_t>(tok)]) - base.logsumexp;
            const double log_q = static_cast<double>(cand.top_logits[i]) - cand.logsumexp;
            const double p = std::exp(log_p);
            const double q = std::exp(log_q);
            base_in_s += p;
            cand_in_s += q;
            if (p > 0.0) {
                kl += p * (log_p - log_q);
            }
        }
        const double p_tail = std::max(0.0, 1.0 - base_in_s);
        const double q_tail = std::max(1e-30, 1.0 - cand_in_s);
        if (p_tail > 1e-15) {
            kl += p_tail * std::log(p_tail / q_tail);
        }
        return std::max(0.0, kl);
    }

    // Sparse base vs dense candidate.
    if (base.dense_logits.empty() && !cand.dense_logits.empty()) {
        double kl = 0.0;
        double base_in_s = 0.0;
        double cand_in_s = 0.0;
        for (size_t i = 0; i < base.top_ids.size(); ++i) {
            const int32_t tok = base.top_ids[i];
            if (tok < 0 || static_cast<size_t>(tok) >= cand.dense_logits.size()) continue;
            const double log_p = static_cast<double>(base.top_logits[i]) - base.logsumexp;
            const double log_q = static_cast<double>(cand.dense_logits[static_cast<size_t>(tok)]) - cand.logsumexp;
            const double p = std::exp(log_p);
            const double q = std::exp(log_q);
            base_in_s += p;
            cand_in_s += q;
            if (p > 0.0) {
                kl += p * (log_p - log_q);
            }
        }
        const double p_tail = std::max(0.0, 1.0 - base_in_s);
        const double q_tail = std::max(1e-30, 1.0 - cand_in_s);
        if (p_tail > 1e-15) {
            kl += p_tail * std::log(p_tail / q_tail);
        }
        return std::max(0.0, kl);
    }

    // Sparse top-K base vs sparse top-K candidate.
    std::unordered_map<int32_t, double> cand_lp;
    cand_lp.reserve(cand.top_ids.size() * 2 + 1);
    double cand_covered_mass = 0.0;
    double cand_min_lp = -50.0;
    for (size_t i = 0; i < cand.top_ids.size(); ++i) {
        const double lq = static_cast<double>(cand.top_logits[i]) - cand.logsumexp;
        cand_lp[cand.top_ids[i]] = lq;
        cand_covered_mass += std::exp(lq);
        cand_min_lp = std::min(cand_min_lp, lq);
    }

    double kl = 0.0;
    double base_in_both = 0.0;
    double cand_in_both = 0.0;
    size_t missing_cnt = 0;
    for (size_t i = 0; i < base.top_ids.size(); ++i) {
        if (cand_lp.find(base.top_ids[i]) == cand_lp.end()) ++missing_cnt;
    }
    const double cand_tail_mass = std::max(1e-30, 1.0 - cand_covered_mass);
    const double cand_rem_slots = std::max(
        1.0, static_cast<double>(vocab_size) - static_cast<double>(cand.top_ids.size()));
    const double miss_lq = std::min(cand_min_lp, std::log(cand_tail_mass / std::max(1.0, static_cast<double>(missing_cnt))));
    (void)cand_rem_slots;

    double base_covered_mass = 0.0;
    double cand_used_miss_mass = 0.0;
    for (size_t i = 0; i < base.top_ids.size(); ++i) {
        const int32_t tok = base.top_ids[i];
        const double log_p = static_cast<double>(base.top_logits[i]) - base.logsumexp;
        const double p = std::exp(log_p);
        base_covered_mass += p;
        auto it = cand_lp.find(tok);
        if (it != cand_lp.end()) {
            base_in_both += p;
            cand_in_both += std::exp(it->second);
            if (p > 0.0) kl += p * (log_p - it->second);
        } else {
            cand_used_miss_mass += std::exp(miss_lq);
            if (p > 0.0) kl += p * (log_p - miss_lq);
        }
    }
    (void)base_in_both;
    (void)cand_in_both;
    const double base_tail_mass = std::max(0.0, 1.0 - base_covered_mass);
    const double rem_cand_tail = std::max(1e-30, cand_tail_mass - cand_used_miss_mass);
    if (base_tail_mass > 1e-15) {
        kl += base_tail_mass * std::log(base_tail_mass / rem_cand_tail);
    }
    return std::max(0.0, kl);
}

struct KlComparisonSummary {
    size_t count = 0;
    size_t top1_matches = 0;
    double mean_kl = 0.0;
    double p99_kl = 0.0;
    double max_kl = 0.0;
    double top1_agreement_pct = 0.0;
    std::vector<double> per_record_kl;
};

inline KlComparisonSummary compare_eval_logits_files(const EvalLogitsFile& base,
                                                     const EvalLogitsFile& cand) {
    if (base.vocab_size != cand.vocab_size) {
        throw std::invalid_argument("compare_eval_logits_files: vocab_size mismatch");
    }
    std::unordered_map<std::string, size_t> cand_idx;
    cand_idx.reserve(cand.records.size() * 2 + 1);
    for (size_t i = 0; i < cand.records.size(); ++i) {
        cand_idx[cand.records[i].id] = i;
    }

    KlComparisonSummary s;
    for (const auto& b : base.records) {
        auto it = cand_idx.find(b.id);
        if (it == cand_idx.end()) continue;
        const auto& c = cand.records[it->second];
        const double kl = compute_record_kl_f64(b, c, base.vocab_size);
        s.per_record_kl.push_back(kl);
        s.mean_kl += kl;
        s.max_kl = std::max(s.max_kl, kl);
        if (b.top1_token_id == c.top1_token_id) ++s.top1_matches;
        ++s.count;
    }
    if (s.count > 0) {
        s.mean_kl /= static_cast<double>(s.count);
        s.top1_agreement_pct = 100.0 * static_cast<double>(s.top1_matches) / static_cast<double>(s.count);
        std::vector<double> sorted = s.per_record_kl;
        std::sort(sorted.begin(), sorted.end());
        const double pos = 0.99 * static_cast<double>(sorted.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        s.p99_kl = sorted[lo] + (pos - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
    }
    return s;
}

inline double compute_eval_perplexity(const EvalLogitsFile& file, size_t* out_total_tokens = nullptr) {
    double nll_sum = 0.0;
    size_t n_tok = 0;
    for (const auto& rec : file.records) {
        for (float lp : rec.ppl_logprobs) {
            if (std::isfinite(lp)) {
                nll_sum -= static_cast<double>(lp);
                ++n_tok;
            }
        }
    }
    if (out_total_tokens) *out_total_tokens = n_tok;
    if (n_tok == 0) return std::numeric_limits<double>::quiet_NaN();
    return std::exp(nll_sum / static_cast<double>(n_tok));
}

} // namespace hf
