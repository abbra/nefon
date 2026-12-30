#include "inkling2_http_server.hpp"
#include "photon_lexical_scorer.hpp"
#include "tool_schema_index.hpp"
#include "http_common.hpp"
#include "server_helpers.hpp"
#include "web_tools.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace hf {
namespace inkling2 {

namespace {

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

// Stage-3 Question-Probed Sparse Exact Span Refresh for PHOTON C=4:
// Scores overlapping 64-token spans (stride 32) in `middle` [mid_begin .. mid_end) against
// the final user query tokens using squared-IDF + rare-identifier unigram/bigram overlap,
// returning up to `max_tokens` exact tokens (prioritizing top-scoring spans before doc sort).
std::vector<int32_t> select_photon_refresh_tokens(
    const std::vector<int32_t>& prompt_ids,
    size_t mid_begin,
    size_t mid_end,
    size_t max_spans,
    size_t max_tokens = 640)
{
    if (max_spans == 0 || mid_end <= mid_begin + 64 || mid_end >= prompt_ids.size()) return {};
    max_tokens = std::max(max_tokens, max_spans * 96);

    constexpr int32_t kSpecialStart = 200000;
    // Focus query extraction on the final ~128 non-special tokens (the user's actual question)
    // so preceding filler/code chunks inside `tail` do not drown out rare query identifiers.
    size_t q_end = prompt_ids.size();
    while (q_end > mid_end && prompt_ids[q_end - 1] >= kSpecialStart) --q_end;
    const size_t q_window = std::min<size_t>(q_end - mid_end, size_t(128));
    const size_t q_begin = q_end - q_window;

    std::unordered_set<int32_t> q_unigrams;
    std::unordered_set<uint64_t> q_bigrams;
    int32_t prev_tok = -1;
    for (size_t i = q_begin; i < q_end; ++i) {
        const int32_t tok = prompt_ids[i];
        if (tok < 0 || tok >= kSpecialStart) {
            prev_tok = -1;
            continue;
        }
        q_unigrams.insert(tok);
        if (prev_tok >= 0) {
            q_bigrams.insert((uint64_t(uint32_t(prev_tok)) << 32) | uint32_t(tok));
        }
        prev_tok = tok;
    }
    if (q_unigrams.empty()) return {};

    constexpr size_t kSpanSize = 64;
    constexpr size_t kSpanStride = 32; // 50% overlap so identifiers never split across span edges
    const size_t mid_len = mid_end - mid_begin;
    const size_t num_spans = (mid_len <= kSpanSize) ? 1 : (1 + (mid_len - kSpanSize + kSpanStride - 1) / kSpanStride);

    if (hf::photon_bm25_mmr_enabled()) {
        std::vector<hf::LexicalSpan> spans;
        spans.reserve(num_spans);
        for (size_t s = 0; s < num_spans; ++s) {
            const size_t sb = mid_begin + s * kSpanStride;
            const size_t se = std::min(mid_end, sb + kSpanSize);
            spans.push_back({static_cast<int>(sb), static_cast<int>(se), 0.0f});
        }
        hf::LexicalScoreConfig lcfg;
        lcfg.special_tok_min = kSpecialStart;
        lcfg.intent_tail_len = static_cast<int>(q_window);
        lcfg.rare_entity_df_cap = 3; // 50% overlap -> unique needle appears in <= 2 spans
        lcfg.max_starved_lifts = static_cast<int>(std::max<size_t>(2, max_spans / 2));
        lcfg.min_score = 2.0f;
        lcfg.deduplicate_overlap = true;
        const auto picked = hf::select_spans_bm25_mmr(
            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
            spans, prompt_ids.data() + q_begin, static_cast<int>(q_window),
            static_cast<int>(max_spans), lcfg);
        if (picked.empty()) return {};

        std::vector<std::pair<size_t, size_t>> intervals;
        intervals.reserve(picked.size());
        size_t budgeted = 0;
        for (int idx : picked) {
            const size_t sb = static_cast<size_t>(spans[idx].begin);
            const size_t se = static_cast<size_t>(spans[idx].end);
            const size_t eb = (sb >= mid_begin + 16) ? (sb - 16) : mid_begin;
            const size_t ee = std::min(mid_end, se + 16);
            bool overlaps = false;
            for (const auto& iv : intervals) {
                if (eb < iv.second && ee > iv.first) { overlaps = true; break; }
            }
            if (overlaps) continue;
            const size_t span_len = ee - eb;
            if (budgeted + span_len > max_tokens && !intervals.empty()) continue;
            intervals.emplace_back(eb, ee);
            budgeted += span_len;
        }
        if (intervals.empty()) return {};
        std::sort(intervals.begin(), intervals.end());

        std::vector<int32_t> out;
        out.reserve(max_tokens);
        size_t cur_b = intervals[0].first;
        size_t cur_e = intervals[0].second;
        auto flush_iv = [&](size_t b, size_t e) {
            for (size_t i = b; i < e && out.size() < max_tokens; ++i) {
                out.push_back(prompt_ids[i]);
            }
        };
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i].first <= cur_e) {
                cur_e = std::max(cur_e, intervals[i].second);
            } else {
                flush_iv(cur_b, cur_e);
                cur_b = intervals[i].first;
                cur_e = intervals[i].second;
            }
        }
        flush_iv(cur_b, cur_e);
        return out;
    }

    std::unordered_map<int32_t, uint32_t> df;
    df.reserve(q_unigrams.size() * 2);
    std::unordered_map<uint64_t, uint32_t> bdf;
    bdf.reserve(q_bigrams.size() * 2);

    std::vector<std::vector<int32_t>> span_uni(num_spans);
    std::vector<std::vector<uint64_t>> span_bi(num_spans);
    std::unordered_set<int32_t> seen_u;
    std::unordered_set<uint64_t> seen_b;

    for (size_t s = 0; s < num_spans; ++s) {
        const size_t sb = mid_begin + s * kSpanStride;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        seen_u.clear();
        seen_b.clear();
        int32_t prev = -1;
        for (size_t i = sb; i < se; ++i) {
            const int32_t tok = prompt_ids[i];
            if (tok < 0 || tok >= kSpecialStart) {
                prev = -1;
                continue;
            }
            if (q_unigrams.count(tok) && seen_u.insert(tok).second) {
                span_uni[s].push_back(tok);
                df[tok] += 1;
            }
            if (prev >= 0) {
                const uint64_t bg = (uint64_t(uint32_t(prev)) << 32) | uint32_t(tok);
                if (q_bigrams.count(bg) && seen_b.insert(bg).second) {
                    span_bi[s].push_back(bg);
                    bdf[bg] += 1;
                }
            }
            prev = tok;
        }
    }

    // Because spans overlap 2x, a unique occurrence in middle appears in <= 2 spans (rare_cap = 3).
    auto weight_uni = [&](int32_t tok) -> float {
        auto it = df.find(tok);
        if (it == df.end() || it->second == 0 || it->second >= num_spans) return 0.0f;
        const float idf = std::log((float(num_spans) + 1.0f) / (float(it->second) + 1.0f));
        const float rare_boost = (it->second <= 2) ? 4.0f : ((it->second <= 4) ? 2.0f : 1.0f);
        return idf * idf * rare_boost;
    };
    auto weight_bi = [&](uint64_t bg) -> float {
        auto it = bdf.find(bg);
        if (it == bdf.end() || it->second == 0 || it->second >= num_spans) return 0.0f;
        const float idf = std::log((float(num_spans) + 1.0f) / (float(it->second) + 1.0f));
        const float rare_boost = (it->second <= 2) ? 6.0f : ((it->second <= 4) ? 2.5f : 1.0f);
        return 2.0f * idf * idf * rare_boost;
    };

    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(num_spans);
    for (size_t s = 0; s < num_spans; ++s) {
        if (span_uni[s].empty()) continue;
        float sc = 0.0f;
        for (int32_t tok : span_uni[s]) sc += weight_uni(tok);
        for (uint64_t bg : span_bi[s]) sc += weight_bi(bg);
        if (sc > 2.0f) scored.emplace_back(sc, s);
    }
    if (scored.empty()) return {};

    // Sort top candidates and greedily deduplicate overlapping windows so `max_spans` covers distinct regions.
    const size_t cand_k = std::min(scored.size(), max_spans * 4);
    std::partial_sort(scored.begin(), scored.begin() + cand_k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<std::pair<size_t, size_t>> intervals;
    intervals.reserve(max_spans);
    size_t budgeted = 0;
    for (size_t i = 0; i < cand_k && intervals.size() < max_spans; ++i) {
        const size_t s = scored[i].second;
        const size_t sb = mid_begin + s * kSpanStride;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        const size_t eb = (sb >= mid_begin + 16) ? (sb - 16) : mid_begin;
        const size_t ee = std::min(mid_end, se + 16);
        bool overlaps = false;
        for (const auto& iv : intervals) {
            if (eb < iv.second && ee > iv.first) { overlaps = true; break; }
        }
        if (overlaps) continue;
        const size_t span_len = ee - eb;
        if (budgeted + span_len > max_tokens && !intervals.empty()) continue;
        intervals.emplace_back(eb, ee);
        budgeted += span_len;
    }
    if (intervals.empty()) return {};
    std::sort(intervals.begin(), intervals.end());

    std::vector<int32_t> out;
    out.reserve(max_tokens);
    size_t cur_b = intervals[0].first;
    size_t cur_e = intervals[0].second;
    auto flush_iv = [&](size_t b, size_t e) {
        for (size_t i = b; i < e && out.size() < max_tokens; ++i) {
            out.push_back(prompt_ids[i]);
        }
    };
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            flush_iv(cur_b, cur_e);
            cur_b = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    flush_iv(cur_b, cur_e);
    return out;
}

// Prompt-lookup N-gram drafter: searches `history` backwards for the longest match (n=4,3,2)
// ending with the current suffix, and proposes up to `max_draft` continuation tokens.
int draft_ngram_tokens(
    const std::vector<int32_t>& history,
    int max_draft,
    int32_t* out_draft)
{
    const int n_hist = int(history.size());
    if (n_hist < 3 || max_draft <= 0) return 0;
    for (int ng = 4; ng >= 3; --ng) {
        if (n_hist < ng + 1) continue;
        // Search from most recent occurrence backwards (capped to last 4096 tokens for speed)
        const int start_i = std::max(0, n_hist - 4096);
        for (int i = n_hist - ng - 1; i >= start_i; --i) {
            bool match = true;
            for (int j = 0; j < ng; ++j) {
                if (history[size_t(i + j)] != history[size_t(n_hist - ng + j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                int avail = std::min(max_draft, n_hist - (i + ng));
                for (int k = 0; k < avail; ++k) {
                    out_draft[k] = history[size_t(i + ng + k)];
                }
                return avail;
            }
        }
    }
    return 0;
}

// Choose adaptive draft length n_draft in {0, 2..max_d} maximizing E[tokens] / verify_cost(1 + n_draft).
// For MoE verify (Inkling-2 EXL3), verify has a fixed multi-expert step cost above M=1:
//   RX 7900 XTX: M=1 ~10.96ms, K=4 ~19.16+1.94ms (1.92x), K=8 ~21.46+1.94ms (2.13x) -> cost(n) = 1.75 + 0.055*n.
int choose_adaptive_draft_len(const float conf[7], int max_d, bool is_igpu, bool dspark_moe_cost = false) {
    if (max_d < 2) return 0;
    const int limit = std::min(7, max_d);
    const float base  = dspark_moe_cost ? (is_igpu ? 2.00f : 1.72f) : 1.0f;
    const float slope = dspark_moe_cost ? (is_igpu ? 0.14f : 0.055f) : (is_igpu ? 0.28f : 0.08f);
    float best_rate = dspark_moe_cost ? 1.05f : 1.0f; // require >=5% expected gain over M=1 for D-Spark
    int best_n = 0;
    float cum_p = 1.0f;
    float exp_tok = 1.0f;
    for (int d = 0; d < limit; ++d) {
        cum_p *= std::max(0.0f, std::min(1.0f, conf[d]));
        exp_tok += cum_p;
        if (d + 1 >= 2) {
            const float cost = base + slope * float(d + 1);
            const float rate = exp_tok / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_n = d + 1;
            }
        }
    }
    return best_n;
}

// Extract the longest valid complete UTF-8 prefix from `buf`, leaving any trailing
// incomplete multi-byte sequence in `buf` for the next token.
std::string pop_complete_utf8(std::string& buf) {
    if (buf.empty()) return {};
    size_t n = buf.size();
    // Inspect up to the last 3 bytes to see if a multi-byte sequence is cut short
    size_t cut = n;
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(buf[n - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t expected = 1;
        if ((c & 0xE0) == 0xC0) expected = 2;
        else if ((c & 0xF0) == 0xE0) expected = 3;
        else if ((c & 0xF8) == 0xF0) expected = 4;
        if (back < expected) cut = n - back;
        break;
    }
    if (cut == 0) return {};
    std::string out = buf.substr(0, cut);
    buf.erase(0, cut);
    return out;
}

// Token-by-token streaming parser for Inkling-2-Mini control tags:
//   <|content_thinking|> ... <|end_message|>
//   <|content_text|>     ... <|end_message|>
//   <|content_invoke_tool_json|> ... <|end_message|>
class Inkling2StreamParser {
public:
    enum class Mode { None, Thinking, Text, ToolCall };

    struct Callbacks {
        std::function<bool(const std::string&)> on_thinking;
        std::function<bool(const std::string&)> on_text;
        std::function<bool(const std::string& id, const std::string& name, const std::string& args_json)> on_tool_call;
    };

    Inkling2StreamParser(
        const Inkling2Tokenizer& tok,
        int32_t tok_think,
        int32_t tok_text,
        int32_t tok_tool,
        int32_t tok_end_msg,
        int32_t tok_model,
        bool start_in_text,
        Callbacks cb,
        bool start_in_tool = false,
        std::string initial_tool_prefix = {},
        std::string id_prefix = "call_inkling2_")
        : tok_(tok),
          tok_think_(tok_think),
          tok_text_(tok_text),
          tok_tool_(tok_tool),
          tok_end_msg_(tok_end_msg),
          tok_model_(tok_model),
          mode_(start_in_tool ? Mode::ToolCall : (start_in_text ? Mode::Text : Mode::None)),
          seen_control_tag_(start_in_text || start_in_tool),
          cb_(std::move(cb)),
          tool_buf_(std::move(initial_tool_prefix)),
          id_prefix_(std::move(id_prefix)) {}

    bool feed(int32_t tok_id) {
        if (tok_id == tok_think_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::Thinking;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_text_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::Text;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_tool_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::ToolCall;
            seen_control_tag_ = true;
            tool_buf_.clear();
            return true;
        }
        if (tok_id == tok_end_msg_) {
            if (!flush_utf8()) return false;
            if (mode_ == Mode::ToolCall) {
                if (!emit_tool_call()) return false;
            }
            mode_ = Mode::None;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_model_) {
            seen_control_tag_ = true;
            return true;
        }

        // After a control tag (e.g. <|message_model|> or <|end_message|>), tokens emitted
        // before the next <|content_*|> tag are message headers (such as the tool name
        // before <|content_invoke_tool_json|>) and must not leak into assistant text.
        if (mode_ == Mode::None && seen_control_tag_) {
            return true;
        }

        std::string piece = tok_.decode_one(tok_id, true);
        if (piece.empty()) return true;

        if (mode_ == Mode::ToolCall) {
            tool_buf_ += piece;
            return true;
        }
        utf8_buf_ += piece;
        std::string ready = pop_complete_utf8(utf8_buf_);
        if (ready.empty()) return true;
        if (mode_ == Mode::Thinking) {
            return cb_.on_thinking ? cb_.on_thinking(ready) : true;
        }
        return cb_.on_text ? cb_.on_text(ready) : true;
    }

    bool finish() {
        if (!flush_utf8()) return false;
        if (mode_ == Mode::ToolCall && !tool_buf_.empty()) {
            if (!emit_tool_call()) return false;
        }
        return true;
    }

    bool emitted_tool_call() const { return tool_count_ > 0; }

private:
    bool flush_utf8() {
        if (utf8_buf_.empty()) return true;
        std::string rem = std::move(utf8_buf_);
        utf8_buf_.clear();
        if (mode_ == Mode::Thinking) {
            return cb_.on_thinking ? cb_.on_thinking(rem) : true;
        }
        return cb_.on_text ? cb_.on_text(rem) : true;
    }

    bool emit_tool_call() {
        std::string body = std::move(tool_buf_);
        tool_buf_.clear();
        try {
            auto j = nlohmann::json::parse(body);
            std::string name = j.value("name", "");
            std::string args_str = "{}";
            const nlohmann::json* arg_val = nullptr;
            if (j.contains("args")) arg_val = &j["args"];
            else if (j.contains("arguments")) arg_val = &j["arguments"];
            if (arg_val) {
                if (arg_val->is_string()) {
                    try {
                        auto parsed_args = nlohmann::json::parse(arg_val->get<std::string>());
                        args_str = parsed_args.dump();
                    } catch (...) {
                        args_str = arg_val->get<std::string>();
                    }
                } else if (!arg_val->is_null()) {
                    args_str = arg_val->dump();
                }
            }
            std::string id = id_prefix_ + std::to_string(++tool_count_);
            if (cb_.on_tool_call) return cb_.on_tool_call(id, name, args_str);
        } catch (...) {
        }
        return true;
    }

    const Inkling2Tokenizer& tok_;
    int32_t tok_think_ = -1;
    int32_t tok_text_ = -1;
    int32_t tok_tool_ = -1;
    int32_t tok_end_msg_ = -1;
    int32_t tok_model_ = -1;
    Mode mode_ = Mode::None;
    bool seen_control_tag_ = false;
    Callbacks cb_;
    std::string utf8_buf_;
    std::string tool_buf_;
    std::string id_prefix_;
    int tool_count_ = 0;
};

void convert_anthropic_request(
    const nlohmann::json& body,
    nlohmann::json& oai_msgs,
    nlohmann::json& oai_tools,
    bool& disable_thinking,
    int& req_think_budget,
    std::string& effort)
{
    oai_msgs = nlohmann::json::array();
    if (body.contains("system")) {
        std::string sys_text;
        if (body["system"].is_string()) {
            sys_text = body["system"].get<std::string>();
        } else if (body["system"].is_array()) {
            for (const auto& blk : body["system"]) {
                if (blk.is_object() && blk.value("type", "") == "text") {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += blk.value("text", "");
                }
            }
        }
        if (!sys_text.empty()) {
            oai_msgs.push_back({{"role", "system"}, {"content", sys_text}});
        }
    }

    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& m : body["messages"]) {
            const std::string role = m.value("role", "user");
            if (!m.contains("content") || m["content"].is_string()) {
                oai_msgs.push_back({{"role", role}, {"content", m.value("content", "")}});
                continue;
            }
            if (!m["content"].is_array()) continue;

            std::string text_acc;
            std::string think_acc;
            nlohmann::json tool_calls = nlohmann::json::array();
            std::vector<nlohmann::json> tool_results;

            for (const auto& blk : m["content"]) {
                if (!blk.is_object()) continue;
                const std::string btype = blk.value("type", "");
                if (btype == "text") {
                    text_acc += blk.value("text", "");
                } else if (btype == "thinking") {
                    think_acc += blk.value("thinking", "");
                } else if (btype == "tool_use") {
                    const std::string tid = blk.value("id", "call_inkling2");
                    const std::string tname = blk.value("name", "");
                    const std::string targs = blk.contains("input") ? blk["input"].dump() : "{}";
                    tool_calls.push_back({
                        {"id", tid},
                        {"type", "function"},
                        {"function", {{"name", tname}, {"arguments", targs}}}
                    });
                } else if (btype == "tool_result") {
                    std::string out_str;
                    if (blk.contains("content")) {
                        if (blk["content"].is_string()) {
                            out_str = blk["content"].get<std::string>();
                        } else if (blk["content"].is_array()) {
                            for (const auto& sub : blk["content"]) {
                                if (sub.is_object() && sub.value("type", "") == "text") {
                                    if (!out_str.empty()) out_str += "\n";
                                    out_str += sub.value("text", "");
                                }
                            }
                        } else {
                            out_str = blk["content"].dump();
                        }
                    }
                    tool_results.push_back({
                        {"role", "tool"},
                        {"tool_call_id", blk.value("tool_use_id", "")},
                        {"content", out_str}
                    });
                }
            }

            for (auto& tr : tool_results) oai_msgs.push_back(std::move(tr));
            if (!text_acc.empty() || !think_acc.empty() || !tool_calls.empty()) {
                nlohmann::json om = {{"role", role}, {"content", text_acc}};
                if (!think_acc.empty()) om["reasoning_content"] = think_acc;
                if (!tool_calls.empty()) om["tool_calls"] = std::move(tool_calls);
                oai_msgs.push_back(std::move(om));
            }
        }
    }

    oai_tools = nlohmann::json();
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
        oai_tools = nlohmann::json::array();
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            nlohmann::json fn = {
                {"name", t.value("name", "")},
                {"description", t.value("description", "")},
                {"parameters", t.contains("input_schema") ? t["input_schema"] : nlohmann::json::object()}
            };
            oai_tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
        }
    }

    disable_thinking = false;
    req_think_budget = -1;
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string ttype = http_common::json_string_or(body["thinking"], "type", "enabled");
        if (ttype == "disabled") {
            disable_thinking = true;
        } else if (body["thinking"].contains("budget_tokens") && body["thinking"]["budget_tokens"].is_number_integer()) {
            req_think_budget = body["thinking"]["budget_tokens"].get<int>();
        }
    }
    effort = http_common::json_string_or(body, "reasoning_effort", disable_thinking ? "none" : "high");
}

struct Inkling2ToolChoice {
    enum class Kind { Auto, None, Required, Named };
    Kind kind = Kind::Auto;
    std::string name;
};

Inkling2ToolChoice parse_inkling2_tool_choice(const nlohmann::json& body, bool is_anthropic) {
    Inkling2ToolChoice tc;
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) return tc;
    const auto& v = body["tool_choice"];
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "none") tc.kind = Inkling2ToolChoice::Kind::None;
        else if (s == "required" || s == "any") tc.kind = Inkling2ToolChoice::Kind::Required;
        return tc;
    }
    if (v.is_object()) {
        const std::string t = v.value("type", "");
        if (t == "none") {
            tc.kind = Inkling2ToolChoice::Kind::None;
        } else if (t == "any" || t == "required") {
            tc.kind = Inkling2ToolChoice::Kind::Required;
        } else if (is_anthropic && t == "tool") {
            tc.kind = Inkling2ToolChoice::Kind::Named;
            tc.name = v.value("name", "");
        } else if (!is_anthropic && t == "function" && v.contains("function") && v["function"].is_object()) {
            tc.kind = Inkling2ToolChoice::Kind::Named;
            tc.name = v["function"].value("name", "");
        }
    }
    return tc;
}

std::vector<std::string> parse_stop_sequences(const nlohmann::json& body, const char* key) {
    std::vector<std::string> out;
    if (!body.contains(key) || body[key].is_null()) return out;
    const auto& v = body[key];
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (!s.empty()) out.push_back(std::move(s));
    } else if (v.is_array()) {
        for (const auto& item : v) {
            if (item.is_string()) {
                std::string s = item.get<std::string>();
                if (!s.empty()) out.push_back(std::move(s));
            }
        }
    }
    return out;
}

void strip_stop_sequence(std::string& text, const std::string& stop) {
    if (stop.empty()) return;
    size_t pos = text.rfind(stop);
    if (pos != std::string::npos && pos + stop.size() == text.size()) {
        text.erase(pos);
    }
}

} // namespace

struct Inkling2HttpServer::HostPrefixCache {
    struct Entry {
        uint64_t id = 0;
        uint64_t last_use = 0;
        bool is_prompt_boundary = false;
        std::shared_ptr<Inkling2Engine::SlotHostSnapshot> snap;
    };

    mutable std::mutex mtx;
    size_t budget_bytes = 0;
    size_t used_bytes = 0;
    uint64_t clock = 0;
    uint64_t next_id = 1;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    std::vector<Entry> entries;

    explicit HostPrefixCache(size_t budget) : budget_bytes(budget) {}

    std::shared_ptr<const Inkling2Engine::SlotHostSnapshot> find_best_prefix(
        const std::vector<int32_t>& prompt_ids,
        int max_kv_len,
        bool allow_photon,
        uint64_t* out_id = nullptr)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (budget_bytes == 0 || prompt_ids.size() <= 64) {
            ++misses;
            return nullptr;
        }
        Entry* best = nullptr;
        size_t best_len = 63; // require >= 64 matching raw tokens
        for (auto& e : entries) {
            if (!e.snap) continue;
            const auto& rt = e.snap->raw_tokens;
            if (rt.size() <= best_len || rt.size() >= prompt_ids.size()) continue;
            if (e.snap->kv_len <= 0 || e.snap->kv_len > max_kv_len) continue;
            if (!allow_photon && e.snap->has_photon_bias) continue;
            if (std::equal(rt.begin(), rt.end(), prompt_ids.begin())) {
                best = &e;
                best_len = rt.size();
            }
        }
        if (!best) {
            ++misses;
            return nullptr;
        }
        best->last_use = ++clock;
        ++hits;
        if (out_id) *out_id = best->id;
        return best->snap;
    }

    void insert(
        std::shared_ptr<Inkling2Engine::SlotHostSnapshot> snap,
        bool is_prompt_boundary,
        uint64_t protect_id = 0)
    {
        if (!snap || snap->data.empty() || snap->raw_tokens.size() < 64) return;
        std::lock_guard<std::mutex> lk(mtx);
        const size_t nbytes = snap->data.size();
        if (budget_bytes == 0 || nbytes > budget_bytes) return;

        // Deduplicate exact matches and supersede older same-kind >=75% prefixes of the same conversation.
        for (size_t i = entries.size(); i-- > 0;) {
            auto& e = entries[i];
            if (!e.snap) {
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            const auto& rt = e.snap->raw_tokens;
            if (e.snap->has_photon_bias == snap->has_photon_bias && rt == snap->raw_tokens) {
                const bool merged_boundary = e.is_prompt_boundary || is_prompt_boundary;
                used_bytes -= e.snap->data.size();
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
                is_prompt_boundary = merged_boundary;
                continue;
            }
            if (e.id != protect_id &&
                e.is_prompt_boundary == is_prompt_boundary &&
                e.snap->has_photon_bias == snap->has_photon_bias &&
                rt.size() < snap->raw_tokens.size() &&
                rt.size() * 4 >= snap->raw_tokens.size() * 3 &&
                std::equal(rt.begin(), rt.end(), snap->raw_tokens.begin())) {
                used_bytes -= e.snap->data.size();
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }

        // Evict LRU entries (with +8 recency bonus for >=16K long threads) until new snapshot fits.
        while (used_bytes + nbytes > budget_bytes) {
            size_t victim = entries.size();
            uint64_t worst_score = UINT64_MAX;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].id == protect_id) continue;
                const uint64_t bonus = (entries[i].snap->raw_tokens.size() >= 16384) ? 8ULL : 0ULL;
                const uint64_t score = entries[i].last_use + bonus;
                if (score < worst_score) {
                    worst_score = score;
                    victim = i;
                }
            }
            if (victim >= entries.size()) return;
            used_bytes -= entries[victim].snap->data.size();
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
            ++evictions;
        }

        Entry ent;
        ent.id = next_id++;
        ent.last_use = ++clock;
        ent.is_prompt_boundary = is_prompt_boundary;
        ent.snap = std::move(snap);
        used_bytes += nbytes;
        entries.push_back(std::move(ent));
    }

    nlohmann::json stats_json() const {
        std::lock_guard<std::mutex> lk(mtx);
        return {
            {"enabled", budget_bytes > 0},
            {"entries", entries.size()},
            {"used_mib", std::round(used_bytes / 104857.6) / 10.0},
            {"budget_mib", std::round(budget_bytes / 104857.6) / 10.0},
            {"hits", hits},
            {"misses", misses},
            {"evictions", evictions}
        };
    }
};

Inkling2HttpServer::Inkling2HttpServer(
    Inkling2Engine& engine,
    const Inkling2Tokenizer& tokenizer,
    const ServerConfig& cfg,
    DSparkDrafter* dspark,
    DFlash2Drafter* dflash2,
    bool is_igpu,
    std::string session_file,
    bool use_photon,
    size_t host_cache_bytes)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), dspark_(dspark), dflash2_(dflash2),
      is_igpu_(is_igpu), use_photon_(use_photon), session_file_(std::move(session_file)),
      ff_ctrl_(engine.max_batch_slots(), hf::fixed_frame::FixedFrameChatFraming::inkling2()),
      slot_bloom_(static_cast<size_t>(std::max(1, engine.max_batch_slots())))
{
    auto one_id = [&](std::string_view tag) -> int32_t {
        auto v = tok_.encode(tag, true);
        return v.size() == 1 ? v[0] : -1;
    };
    tok_think_   = one_id("<|content_thinking|>");
    tok_text_    = one_id("<|content_text|>");
    tok_tool_    = one_id("<|content_invoke_tool_json|>");
    tok_end_msg_ = one_id("<|end_message|>");
    tok_model_   = one_id("<|message_model|>");
    tok_user_    = one_id("<|message_user|>");
    forced_close_think_ = tok_.encode("<|end_message|><|message_model|><|content_text|>", true);
    if (const char* env_hc = std::getenv("NEFON_INK2_HOST_CACHE_GIB"); env_hc && env_hc[0]) {
        const long long gib = std::atoll(env_hc);
        host_cache_bytes = (gib > 0) ? (static_cast<size_t>(gib) << 30) : 0;
    }
    if (host_cache_bytes > 0 && std::getenv("NEFON_NO_PREFIX_CACHE") == nullptr) {
        host_cache_ = std::make_unique<HostPrefixCache>(host_cache_bytes);
        std::printf("[Inkling2PrefixCache] Host-RAM LRU prefix cache enabled (budget=%.1f GiB, lazy)\n",
                    double(host_cache_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    if (!session_file_.empty()) {
        if (engine_.load_session(session_file_, cached_tokens_, snap_tokens_)) {
            cached_kv_len_ = engine_.seq_len();
            cached_has_photon_ = !engine_.is_fixed_frame() && (cached_tokens_.size() != size_t(cached_kv_len_));
            for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
                snap_kv_len_[s] = snap_tokens_[s].empty()
                    ? 0
                    : (engine_.is_fixed_frame() ? engine_.seq_len() : static_cast<int>(snap_tokens_[s].size()));
                snap_has_photon_[s] = false;
            }
        }
    }
}

int Inkling2HttpServer::find_sys_end(const std::vector<int32_t>& prompt_ids) const {
    if (tok_user_ >= 0) {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == tok_user_) return static_cast<int>(i);
        }
    }
    return 0;
}

void Inkling2HttpServer::pin_fixed_frame_subband1(int slot, const std::string& prompt_text) {
    if (!engine_.is_fixed_frame() || prompt_text.empty()) return;
    std::string tool_body;
    const std::string td_open = "<|message_system|>tool_declare<|content_xml|>";
    const std::string msg_end = "<|end_message|>";
    const size_t td_pos = prompt_text.find(td_open);
    if (td_pos != std::string::npos) {
        const size_t j_start = td_pos + td_open.size();
        const size_t j_end = prompt_text.find(msg_end, j_start);
        if (j_end != std::string::npos && j_end > j_start) {
            const std::string raw_tools = prompt_text.substr(j_start, j_end - j_start);
            if (raw_tools.size() <= 1600) {
                tool_body = "[Declared tools]\n" + raw_tools;
            } else {
                try {
                    const auto specs = nlohmann::json::parse(raw_tools);
                    if (specs.is_array() && !specs.empty()) {
                        tool_body = "[Available tools (use exact names & schemas): ";
                        for (size_t i = 0; i < specs.size(); ++i) {
                            if (i > 0) tool_body += ", ";
                            tool_body += specs[i].value("name", "");
                            if (specs[i].contains("parameters") && specs[i]["parameters"].is_object() &&
                                specs[i]["parameters"].contains("properties") &&
                                specs[i]["parameters"]["properties"].is_object()) {
                                tool_body += "(";
                                bool first_p = true;
                                for (auto it = specs[i]["parameters"]["properties"].begin();
                                     it != specs[i]["parameters"]["properties"].end(); ++it) {
                                    if (!first_p) tool_body += ",";
                                    first_p = false;
                                    tool_body += it.key();
                                }
                                tool_body += ")";
                            }
                        }
                        tool_body += "]";
                    }
                } catch (...) {
                    tool_body = "[Declared tools]\n" + raw_tools.substr(0, 1200);
                }
            }
        }
    }

    std::string user_goal;
    const std::string u_open = "<|message_user|><|content_text|>";
    const size_t u_pos = prompt_text.find(u_open);
    if (u_pos != std::string::npos) {
        const size_t g_start = u_pos + u_open.size();
        const size_t g_end = prompt_text.find(msg_end, g_start);
        if (g_end != std::string::npos && g_end > g_start) {
            user_goal = prompt_text.substr(g_start, std::min<size_t>(g_end - g_start, 240));
        }
    }

    auto encode_fn = [this](const std::string& s) {
        auto v32 = tok_.encode(s, true);
        return std::vector<int64_t>(v32.begin(), v32.end());
    };
    auto rehydrate_fn = [this](int sl, const int64_t* toks, int count, int off, bool mask_tail) {
        std::vector<int32_t> t32(toks, toks + count);
        engine_.rehydrate_fixed_frame_band(sl, t32.data(), count, off, mask_tail);
    };
    (void)ff_ctrl_.pin_subband1(slot, engine_.fixed_frame_config(), tool_body, user_goal, encode_fn, rehydrate_fn);
}

void Inkling2HttpServer::handle_fixed_frame_post_prefill(
    int slot,
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    size_t hit_lcp,
    bool is_cold_or_restored)
{
    if (!engine_.is_fixed_frame() || slot < 0 || slot >= engine_.max_batch_slots()) return;
    const auto& ff_cfg = engine_.fixed_frame_config();
    if (ff_cfg.recalled_cap <= 0) return;
    const bool compacted = engine_.slot_is_compacted(slot) ||
                           (prompt_ids.size() > static_cast<size_t>(ff_cfg.frame_cap()));
    if (!compacted) return;

    const int sys_end = find_sys_end(prompt_ids);
    std::vector<int64_t> pids64(prompt_ids.begin(), prompt_ids.end());
    auto decode_one_fn = [this](int64_t id) {
        return tok_.decode_one(static_cast<int32_t>(id), false);
    };
    auto encode_fn = [this](const std::string& s) {
        auto v32 = tok_.encode(s, true);
        return std::vector<int64_t>(v32.begin(), v32.end());
    };
    auto rehydrate_fn = [this](int sl, const int64_t* toks, int count, int off, bool mask_tail) {
        std::vector<int32_t> t32(toks, toks + count);
        engine_.rehydrate_fixed_frame_band(sl, t32.data(), count, off, mask_tail);
    };

    ff_ctrl_.update_known_files(slot, pids64, sys_end, static_cast<int>(pids64.size()), decode_one_fn);
    const int evict_end = std::max(0, static_cast<int>(prompt_ids.size()) - ff_cfg.window_cap);
    if (evict_end > 0) {
        slot_bloom_[static_cast<size_t>(slot)].add_compressed_range(0, evict_end);
        hf::fixed_frame::FixedFrameSlotController::index_bloom_spill(
            slot_bloom_[static_cast<size_t>(slot)], pids64, decode_one_fn);
    }

    if (is_cold_or_restored || ff_ctrl_.meta(slot).pinned_tool_len == 0) {
        pin_fixed_frame_subband1(slot, prompt_text);
        ff_ctrl_.rehydrate_cold(
            slot, ff_cfg, pids64, sys_end, decode_one_fn, encode_fn, rehydrate_fn);
    } else if (hit_lcp < prompt_ids.size() && slot_bloom_[static_cast<size_t>(slot)].has_evictions()) {
        std::string delta_text;
        const size_t scan_begin = std::max(hit_lcp, prompt_ids.size() > 1024 ? prompt_ids.size() - 1024 : 0);
        delta_text.reserve((prompt_ids.size() - scan_begin) * 4);
        for (size_t i = scan_begin; i < prompt_ids.size(); ++i) {
            delta_text += tok_.decode_one(prompt_ids[i], false);
        }
        const auto dec = slot_bloom_[static_cast<size_t>(slot)].evaluate_text(delta_text, 64);
        if (dec.should_escalate && !dec.matched_symbols.empty()) {
            if (ff_ctrl_.rehydrate_warm_bloom(
                    slot, ff_cfg, slot_bloom_[static_cast<size_t>(slot)],
                    pids64, sys_end, hit_lcp, dec.matched_symbols, bloom_fp_,
                    decode_one_fn, encode_fn, rehydrate_fn)) {
                bloom_hits_.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            (void)ff_ctrl_.refresh_known_files_subband2(
                slot, ff_cfg, engine_.slot_seq_len(slot), sys_end, hit_lcp, encode_fn, rehydrate_fn);
        }
    }
}

void Inkling2HttpServer::stop() {
    stop_requested_.store(true, std::memory_order_relaxed);
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

struct Ink2BatchJob {
    std::vector<int32_t> prompt_ids;
    std::string prompt_text;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    int max_tokens = 256;
    uint64_t rng = 1;
    bool adopted_slot0 = false;
    int32_t adopted_pending_tok = 0;
    std::vector<int32_t> adopted_kv_history;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<int32_t> token_q;
    double prefill_ms = 0.0;
    size_t prefix_hit = 0;
    bool done = false;
    std::string error_msg;
    int batch_steps = 0;
    int spec_steps = 0;
    int spec_accepted_total = 0;

    std::atomic<bool> cancel{false};

    bool pop_next(int32_t& out_tok) {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return !token_q.empty() || done; });
        if (!token_q.empty()) {
            out_tok = token_q.front();
            token_q.pop_front();
            return true;
        }
        if (!error_msg.empty()) throw std::runtime_error(error_msg);
        return false;
    }
};

struct Inkling2HttpServer::BatchScheduler {
    Inkling2HttpServer& owner;
    std::mutex mtx;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::deque<std::shared_ptr<Ink2BatchJob>> pending;
    std::shared_ptr<Ink2BatchJob> adopted_slot0;
    bool sched_busy = false;
    bool stop_flag = false;
    std::thread worker;

    struct ActiveSlot {
        int slot = 0;
        std::shared_ptr<Ink2BatchJob> job;
        bool prefilling = false;
        size_t prefill_offset = 0;
        size_t prefix_hit = 0;
        std::chrono::steady_clock::time_point t_prefill_start;
        int32_t pending_tok = 0;
        int emitted = 0;
        uint64_t rng = 1;
        std::vector<int32_t> kv_history;
        bool has_photon_bias = false;
        bool was_batched = false;
        bool dspark_synced = false;
        int dspark_cooldown = 0;
        int dspark_low_streak = 0;
        float dspark_ema_acc = 3.2f;
    };

    explicit BatchScheduler(Inkling2HttpServer& o) : owner(o) {}
    ~BatchScheduler() { stop_and_join(); }

    void start() {
        stop_flag = false;
        worker = std::thread([this]() { loop(); });
    }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag = true;
        }
        cv.notify_all();
        idle_cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool has_work() {
        std::lock_guard<std::mutex> lk(mtx);
        return sched_busy || !pending.empty() || adopted_slot0 != nullptr;
    }

    bool has_pending() {
        std::lock_guard<std::mutex> lk(mtx);
        return !pending.empty();
    }

    void submit(std::shared_ptr<Ink2BatchJob> job) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            pending.push_back(std::move(job));
        }
        cv.notify_one();
    }

    // Atomically mark scheduler busy with an already-prefilled slot 0 before caller releases gen_mtx_
    void submit_adopted_slot0(std::shared_ptr<Ink2BatchJob> job) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            sched_busy = true;
            adopted_slot0 = std::move(job);
        }
        cv.notify_one();
    }

    void wait_until_idle() {
        std::unique_lock<std::mutex> lk(mtx);
        idle_cv.wait(lk, [&]() { return stop_flag || (!sched_busy && adopted_slot0 == nullptr); });
    }

    void wake() { cv.notify_all(); }

    void finish_job(const std::shared_ptr<Ink2BatchJob>& job, const std::string& err = {}) {
        std::lock_guard<std::mutex> jlk(job->mtx);
        if (!err.empty()) job->error_msg = err;
        job->done = true;
        job->cv.notify_all();
    }

    void loop() {
        (void)cudaSetDevice(owner.cfg_.device_id);
        const int max_slots = owner.engine_.max_batch_slots();
        const int slot_cap  = owner.engine_.slot_kv_cap();
        const int logical_cap = owner.engine_.is_fixed_frame() ? owner.engine_.max_seq_len() : slot_cap;
        const int V         = owner.engine_.vocab_size();
        std::vector<float> single_logits(static_cast<size_t>(V));
        std::vector<float> batch_logits(static_cast<size_t>(max_slots) * V);
        std::vector<float> verify_logits;
        const bool has_dflash2 = (owner.dflash2_ != nullptr && owner.dflash2_->is_ready());
        const bool has_dspark  = (owner.dspark_ != nullptr && owner.dspark_->is_ready());
        const bool allow_batch_spec = (has_dflash2 || has_dspark || owner.cfg_.ngram_draft) &&
                                      (std::getenv("NEFON_NO_INK2_BATCH_SPEC") == nullptr);
        const bool allow_multi_dspark = allow_batch_spec && has_dspark &&
                                        (owner.dspark_->max_slots() > 1) &&
                                        (std::getenv("NEFON_NO_INK2_MULTI_DSPARK") == nullptr);
        if (allow_batch_spec) {
            verify_logits.resize(static_cast<size_t>(Inkling2Engine::MAX_VERIFY_K) * V);
        }
        std::vector<DSparkDrafter::StochasticOut> multi_dspark_stoch(static_cast<size_t>(max_slots));
        DSparkDrafter::StochasticOut& dspark_stoch = multi_dspark_stoch[0];
        std::vector<ActiveSlot> active;
        std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);

        auto pick_free_slot = [&]() -> int {
            for (int s = 0; s < max_slots; ++s) {
                if (!slot_used[static_cast<size_t>(s)]) return s;
            }
            return -1;
        };

        std::vector<std::shared_ptr<Ink2BatchJob>> deferred_notify;
        auto evict_idx = [&](size_t idx, const std::string& err = {}) {
            auto& a = active[idx];
            const bool hist_synced = owner.engine_.is_fixed_frame()
                ? (static_cast<int64_t>(a.kv_history.size()) == owner.engine_.slot_logical_seq_len(a.slot))
                : (static_cast<int>(a.kv_history.size()) == owner.engine_.slot_seq_len(a.slot));
            if (err.empty() && !a.prefilling && owner.host_cache_ && !a.has_photon_bias &&
                a.kv_history.size() >= 512 && hist_synced) {
                auto snap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
                if (owner.engine_.capture_slot_snapshot(a.slot, a.kv_history, false, *snap)) {
                    owner.host_cache_->insert(std::move(snap), /*is_prompt_boundary=*/false);
                }
            }
            const bool is_last_active = (active.size() == 1 && !has_pending());
            if (is_last_active) {
                std::lock_guard<std::mutex> jlk(a.job->mtx);
                if (!err.empty()) a.job->error_msg = err;
                a.job->done = true;
                deferred_notify.push_back(a.job);
            } else {
                finish_job(a.job, err);
            }
            slot_used[static_cast<size_t>(a.slot)] = false;
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(idx));
        };

        int prefill_chunk_cap = 256;
        bool prefill_chunk_cap_explicit = false;
        if (const char* pc = std::getenv("NEFON_INK2_BATCH_PREFILL_CHUNK"); pc && pc[0] != '\0') {
            prefill_chunk_cap = std::max(64, std::atoi(pc));
            prefill_chunk_cap_explicit = true;
        }
        int spec_burst_cap = 8;
        if (const char* sb = std::getenv("NEFON_INK2_BATCH_SPEC_BURST"); sb && sb[0] != '\0') {
            spec_burst_cap = std::clamp(std::atoi(sb), 1, 32);
        }
        int decode_burst_cap = 12;
        if (const char* db = std::getenv("NEFON_INK2_BATCH_DECODE_BURST"); db && db[0] != '\0') {
            decode_burst_cap = std::clamp(std::atoi(db), 1, 64);
        }
        const bool allow_prefill_srpt = (std::getenv("NEFON_NO_PREFILL_SRPT") == nullptr);
        const bool allow_chunked_prefill = (std::getenv("NEFON_NO_CHUNKED_PREFILL") == nullptr);

        for (;;) {
            if (active.empty()) {
                std::vector<std::shared_ptr<Ink2BatchJob>> to_wake;
                to_wake.swap(deferred_notify);
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    sched_busy = false;
                    idle_cv.notify_all();
                }
                for (auto& j : to_wake) {
                    j->cv.notify_all();
                }
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() {
                    return stop_flag || adopted_slot0 != nullptr ||
                           (!pending.empty() && owner.exclusive_waiters_.load(std::memory_order_acquire) == 0);
                });
                if (stop_flag && pending.empty() && adopted_slot0 == nullptr) break;
                if (pending.empty() && adopted_slot0 == nullptr) continue;
                sched_busy = true;
            }

            std::unique_lock<std::mutex> glk(owner.gen_mtx_);
            owner.busy_.store(true, std::memory_order_relaxed);
            struct BusyClr {
                std::atomic<bool>& b;
                ~BusyClr() { b.store(false, std::memory_order_relaxed); }
            } bclr{owner.busy_};
            {
                bool has_adopted = false;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    has_adopted = (adopted_slot0 != nullptr);
                }
                if (!has_adopted && owner.host_cache_ &&
                    owner.cached_tokens_.size() >= 512 &&
                    owner.cached_kv_len_ > 0 &&
                    owner.cached_kv_len_ == owner.engine_.seq_len()) {
                    auto snap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
                    if (owner.engine_.capture_slot_snapshot(0, owner.cached_tokens_, owner.cached_has_photon_, *snap)) {
                        owner.host_cache_->insert(std::move(snap), /*is_prompt_boundary=*/false);
                    }
                }
            }
            owner.cached_tokens_.clear();
            owner.cached_kv_len_ = 0;
            owner.cached_has_photon_ = false;
            for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
                owner.snap_tokens_[s].clear();
                owner.snap_kv_len_[s] = 0;
                owner.snap_has_photon_[s] = false;
            }

            while (true) {
                // 0. Adopt handed-off live slot 0 if present
                {
                    std::shared_ptr<Ink2BatchJob> ad;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        ad = std::move(adopted_slot0);
                    }
                    if (ad) {
                        slot_used[0] = true;
                        ActiveSlot as;
                        as.slot = 0;
                        as.pending_tok = ad->adopted_pending_tok;
                        as.emitted = 0;
                        as.rng = ad->rng;
                        as.kv_history = std::move(ad->adopted_kv_history);
                        as.has_photon_bias = false;
                        as.dspark_synced = (has_dspark && owner.dspark_->max_slots() > 0);
                        as.job = std::move(ad);
                        active.push_back(std::move(as));
                    }
                }

                // 1. Evict cancelled active jobs
                for (size_t i = active.size(); i-- > 0;) {
                    if (active[i].job->cancel.load(std::memory_order_acquire) ||
                        owner.stop_requested_.load(std::memory_order_relaxed)) {
                        evict_idx(i);
                    }
                }

                // 2. Admit pending jobs into free slots (non-blocking: Host-RAM prefix restore only)
                if (!deferred_notify.empty() && has_pending()) {
                    for (auto& j : deferred_notify) j->cv.notify_all();
                    deferred_notify.clear();
                }
                while (static_cast<int>(active.size()) < max_slots) {
                    if (owner.exclusive_waiters_.load(std::memory_order_acquire) > 0) break;
                    std::shared_ptr<Ink2BatchJob> next_job;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (pending.empty()) break;
                        next_job = std::move(pending.front());
                        pending.pop_front();
                    }
                    if (next_job->cancel.load(std::memory_order_acquire) ||
                        owner.stop_requested_.load(std::memory_order_relaxed)) {
                        finish_job(next_job);
                        continue;
                    }
                    const int s = pick_free_slot();
                    if (s < 0) {
                        std::lock_guard<std::mutex> lk(mtx);
                        pending.push_front(std::move(next_job));
                        break;
                    }
                    slot_used[static_cast<size_t>(s)] = true;
                    try {
                        auto tp0 = std::chrono::steady_clock::now();
                        size_t hit = 0;
                        std::shared_ptr<const Inkling2Engine::SlotHostSnapshot> best_snap;
                        if (owner.host_cache_ && std::getenv("NEFON_NO_PREFIX_CACHE") == nullptr) {
                            best_snap = owner.host_cache_->find_best_prefix(
                                next_job->prompt_ids, slot_cap, /*allow_photon=*/false);
                        }
                        if (best_snap && best_snap->raw_tokens.size() < next_job->prompt_ids.size() &&
                            owner.engine_.restore_slot_snapshot(s, *best_snap)) {
                            hit = best_snap->raw_tokens.size();
                            owner.ff_ctrl_.reset_slot(s);
                            owner.slot_bloom_[static_cast<size_t>(s)].clear();
                        } else {
                            owner.engine_.reset_slot(s);
                            owner.ff_ctrl_.reset_slot(s);
                            owner.slot_bloom_[static_cast<size_t>(s)].clear();
                        }
                        if (has_dspark && s < owner.dspark_->max_slots()) {
                            owner.dspark_->reset_slot(s);
                        }
                        if (s == 0 && owner.dflash2_) {
                            owner.dflash2_->reset();
                        }
                        ActiveSlot as;
                        as.slot = s;
                        as.prefilling = true;
                        as.prefill_offset = hit;
                        as.prefix_hit = hit;
                        as.t_prefill_start = tp0;
                        as.rng = next_job->rng;
                        as.has_photon_bias = false;
                        as.was_batched = (s != 0);
                        as.dspark_synced = false;
                        as.job = std::move(next_job);
                        active.push_back(std::move(as));
                    } catch (const std::exception& e) {
                        slot_used[static_cast<size_t>(s)] = false;
                        finish_job(next_job, e.what());
                    }
                }

                if (active.empty()) break;

                // 2b. Advance ONE bounded prefill chunk on the SRPT prefilling slot
                int decoding_count = 0;
                int prefill_idx = -1;
                size_t prefill_best_rem = SIZE_MAX;
                for (size_t i = 0; i < active.size(); ++i) {
                    const auto& a = active[i];
                    if (a.prefilling) {
                        const size_t rem = a.job->prompt_ids.size() - a.prefill_offset;
                        if (prefill_idx < 0 || (allow_prefill_srpt && rem < prefill_best_rem)) {
                            prefill_idx = static_cast<int>(i);
                            prefill_best_rem = rem;
                        }
                    } else {
                        ++decoding_count;
                    }
                }
                if (prefill_idx >= 0) {
                    const size_t pi = static_cast<size_t>(prefill_idx);
                    auto& a = active[pi];
                    const size_t rem = a.job->prompt_ids.size() - a.prefill_offset;
                    const size_t eff_cap = allow_chunked_prefill
                        ? static_cast<size_t>((decoding_count > 0 || prefill_chunk_cap_explicit) ? prefill_chunk_cap : 2048)
                        : rem;
                    const size_t take = std::min(rem, eff_cap);
                    const bool is_last = (a.prefill_offset + take >= a.job->prompt_ids.size());
                    try {
                        if (is_last && owner.engine_.is_fixed_frame() && take > 1) {
                            const size_t tail_q = (take > 64) ? std::min<size_t>(256, std::max<size_t>(64, take / 2)) : 1;
                            const size_t head_take = take - tail_q;
                            if (head_take > 0) {
                                owner.engine_.prefill_slot(
                                    a.slot,
                                    a.job->prompt_ids.data() + a.prefill_offset,
                                    static_cast<int>(head_take),
                                    nullptr);
                            }
                            owner.handle_fixed_frame_post_prefill(
                                a.slot, a.job->prompt_ids, a.job->prompt_text,
                                a.prefix_hit, /*is_cold_or_restored=*/true);
                            owner.engine_.prefill_slot(
                                a.slot,
                                a.job->prompt_ids.data() + a.prefill_offset + head_take,
                                static_cast<int>(tail_q),
                                single_logits.data());
                        } else {
                            owner.engine_.prefill_slot(
                                a.slot,
                                a.job->prompt_ids.data() + a.prefill_offset,
                                static_cast<int>(take),
                                is_last ? single_logits.data() : nullptr);
                        }
                        a.prefill_offset += take;
                        if (is_last) {
                            if (owner.host_cache_ && a.job->prompt_ids.size() >= 512) {
                                auto snap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
                                if (owner.engine_.capture_slot_snapshot(a.slot, a.job->prompt_ids, false, *snap)) {
                                    owner.host_cache_->insert(std::move(snap), /*is_prompt_boundary=*/true);
                                }
                            }
                            uint64_t jrng = a.rng;
                            const int32_t first_id = owner.sample_logits(
                                single_logits.data(), V, a.job->temperature, a.job->top_p, a.job->top_k, jrng);
                            const double pms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - a.t_prefill_start).count();
                            const bool stop_now = owner.tok_.is_stop_token(first_id) || (1 >= a.job->max_tokens);
                            {
                                std::lock_guard<std::mutex> jlk(a.job->mtx);
                                a.job->prefill_ms = pms;
                                a.job->prefix_hit = a.prefix_hit;
                                a.job->token_q.push_back(first_id);
                                if (stop_now) a.job->done = true;
                                a.job->cv.notify_all();
                            }
                            if (stop_now) {
                                slot_used[static_cast<size_t>(a.slot)] = false;
                                active.erase(active.begin() + static_cast<std::ptrdiff_t>(pi));
                            } else {
                                a.prefilling = false;
                                a.pending_tok = first_id;
                                a.emitted = 1;
                                a.rng = jrng;
                                a.kv_history = a.job->prompt_ids;
                                a.dspark_synced = (has_dspark && a.slot < owner.dspark_->max_slots());
                            }
                        }
                    } catch (const std::exception& e) {
                        evict_idx(pi, e.what());
                    }
                }

                if (active.empty()) break;

                // 3. Adaptive batched decode burst over ready (!prefilling) slots
                bool any_prefill_rem = false;
                size_t min_prefill_rem = SIZE_MAX;
                for (const auto& a : active) {
                    if (!a.prefilling) continue;
                    any_prefill_rem = true;
                    const size_t rem = a.job->prompt_ids.size() - a.prefill_offset;
                    if (rem < min_prefill_rem) min_prefill_rem = rem;
                }
                const bool long_prefill_pending = any_prefill_rem && (min_prefill_rem > 2048);

                std::vector<size_t> init_dec_idx;
                init_dec_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (!active[i].prefilling) init_dec_idx.push_back(i);
                }
                if (init_dec_idx.empty()) continue;

                // Solo slot-0 speculative decode (D-Spark / DFlash-2 / N-gram): keep slot 0 at full
                // speculative speed (~85-160 t/s) whenever slot 0 is the lone decoding slot
                // (including seamlessly resuming D-Spark after companion slots finish!).
                const bool solo_s0_can_spec =
                    allow_batch_spec && init_dec_idx.size() == 1 && active[init_dec_idx[0]].slot == 0 &&
                    (has_dspark ? active[init_dec_idx[0]].dspark_synced : !active[init_dec_idx[0]].was_batched);
                if (solo_s0_can_spec) {
                    const size_t ai = init_dec_idx[0];
                    const int burst = long_prefill_pending ? spec_burst_cap : 1;
                    for (int step_i = 0; step_i < burst; ++step_i) {
                        if (step_i > 0 && (has_pending() || owner.exclusive_waiters_.load(std::memory_order_acquire) > 0)) {
                            break;
                        }
                        auto& a = active[ai];
                        if (a.job->cancel.load(std::memory_order_acquire) ||
                            owner.stop_requested_.load(std::memory_order_relaxed)) {
                            evict_idx(ai);
                            break;
                        }
                        const int cur_pos = owner.engine_.is_fixed_frame()
                            ? static_cast<int>(owner.engine_.slot_logical_seq_len(0))
                            : owner.engine_.seq_len();
                        const int cur_swa = static_cast<int>(owner.engine_.slot_swa_seq_len(0));
                        const int rem_toks = std::min(a.job->max_tokens - a.emitted, logical_cap - cur_pos - 1);
                        if (rem_toks <= 0) {
                            evict_idx(ai);
                            break;
                        }

                        // Build candidate draft tokens (n-gram fastpath -> DFlash-2 / D-Spark)
                        const bool is_greedy = (a.job->temperature <= 1e-5f);
                        int32_t draft[Inkling2Engine::MAX_VERIFY_K];
                        int n_draft = 0;
                        bool dspark_used = false;
                        bool dspark_used_stoch = false;
                        // history with pending_tok appended for n-gram lookup
                        std::vector<int32_t> ng_hist;
                        const int max_d = std::min(7, rem_toks);
                        if (max_d >= 2 && cur_pos + 1 + max_d < logical_cap) {
                            int ng = 0;
                            if (owner.cfg_.ngram_draft) {
                                a.kv_history.push_back(a.pending_tok);
                                ng = draft_ngram_tokens(a.kv_history, max_d, draft + 1);
                                a.kv_history.pop_back();
                            }
                            if (has_dflash2) {
                                if (ng >= 4) {
                                    n_draft = ng;
                                } else {
                                    int32_t d7[7];
                                    float c7[7];
                                    int nd = owner.dflash2_->draft_block8(a.pending_tok, cur_swa, d7, c7);
                                    int adapt = choose_adaptive_draft_len(c7, std::min(nd, max_d), owner.is_igpu_);
                                    if (adapt >= 2) {
                                        n_draft = adapt;
                                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                                    } else if (ng >= 2) {
                                        n_draft = ng;
                                    }
                                }
                            } else if (has_dspark) {
                                if (ng >= 4) {
                                    n_draft = ng;
                                    a.dspark_cooldown = 0;
                                    a.dspark_low_streak = 0;
                                } else if (a.job->temperature > 0.35f &&
                                           std::getenv("NEFON_DSPARK_STOCH_ALL") == nullptr) {
                                    if (ng >= 3) n_draft = ng;
                                } else if (a.dspark_cooldown > 0) {
                                    --a.dspark_cooldown;
                                    if (ng >= 3) n_draft = ng;
                                } else {
                                    int32_t d7[7];
                                    float c7[7];
                                    const bool use_stoch_q = !is_greedy;
                                    const uint32_t dseed = use_stoch_q ? static_cast<uint32_t>(xorshift64(a.rng)) : 0u;
                                    int nd = owner.dspark_->draft_block8(
                                        a.pending_tok, cur_swa, d7, c7,
                                        use_stoch_q ? a.job->temperature : 0.0f,
                                        dseed,
                                        use_stoch_q ? &dspark_stoch : nullptr);
                                    int adapt = use_stoch_q
                                        ? std::min(std::min(nd, max_d), (a.job->temperature > 0.5f ? 5 : 7))
                                        : choose_adaptive_draft_len(c7, std::min(nd, max_d), owner.is_igpu_, true);
                                    if (adapt >= 2) {
                                        n_draft = adapt;
                                        dspark_used = true;
                                        dspark_used_stoch = use_stoch_q;
                                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                                    } else {
                                        ++a.dspark_low_streak;
                                        a.dspark_cooldown = std::min(4, a.dspark_low_streak);
                                        if (ng >= 3) n_draft = ng;
                                    }
                                }
                            } else if (ng >= 2) {
                                n_draft = ng;
                            }
                        }

                        try {
                            bool finished = false;
                            if (n_draft >= 2) {
                                draft[0] = a.pending_tok;
                                const int K = 1 + n_draft;
                                int accepted_drafts = 0;
                                int32_t bonus_tok = 0;
                                if (is_greedy) {
                                    int32_t argmax_ids[Inkling2Engine::MAX_VERIFY_K];
                                    owner.engine_.forward_verify_argmax(draft, K, argmax_ids, 0);
                                    for (int i = 0; i < K; ++i) {
                                        if (i < n_draft) {
                                            if (argmax_ids[i] == draft[i + 1]) {
                                                ++accepted_drafts;
                                            } else {
                                                bonus_tok = argmax_ids[i];
                                                break;
                                            }
                                        } else {
                                            bonus_tok = argmax_ids[i];
                                        }
                                    }
                                } else {
                                    owner.engine_.forward_verify(draft, K, verify_logits.data(), 0);
                                    for (int i = 0; i < K; ++i) {
                                        const float* row = verify_logits.data() + static_cast<size_t>(i) * V;
                                        if (i < n_draft) {
                                            int32_t resampled = 0;
                                            const int32_t* qi = dspark_used_stoch ? dspark_stoch.cand_ids[i] : nullptr;
                                            const float*   qp = dspark_used_stoch ? dspark_stoch.cand_probs[i] : nullptr;
                                            const int      qc = dspark_used_stoch ? 256 : 0;
                                            if (owner.verify_draft_token_stochastic(
                                                    row, V, draft[i + 1], a.job->temperature, a.job->top_p,
                                                    a.job->top_k, a.rng, resampled, qi, qp, qc)) {
                                                ++accepted_drafts;
                                            } else {
                                                bonus_tok = resampled;
                                                break;
                                            }
                                        } else {
                                            bonus_tok = owner.sample_logits(
                                                row, V, a.job->temperature, a.job->top_p, a.job->top_k, a.rng);
                                        }
                                    }
                                }
                                owner.engine_.commit_verify(1 + accepted_drafts);
                                if (dspark_used) {
                                    const float acc_f = static_cast<float>(1 + accepted_drafts);
                                    a.dspark_ema_acc = 0.75f * a.dspark_ema_acc + 0.25f * acc_f;
                                    if (1 + accepted_drafts >= 3) {
                                        a.dspark_low_streak = 0;
                                        a.dspark_cooldown = 0;
                                        if (a.dspark_ema_acc < 2.8f) a.dspark_ema_acc = 2.8f;
                                    } else {
                                        ++a.dspark_low_streak;
                                        if (a.dspark_ema_acc < 2.25f) a.dspark_cooldown = 12;
                                        else if (a.dspark_low_streak >= 2) a.dspark_cooldown = std::min(4, a.dspark_low_streak);
                                    }
                                }
                                // Commit draft[0..accepted_drafts] into kv_history and push newly generated
                                // tokens (draft[1..accepted_drafts] + bonus_tok) to job->token_q.
                                a.kv_history.push_back(draft[0]);
                                {
                                    std::lock_guard<std::mutex> jlk(a.job->mtx);
                                    ++a.job->spec_steps;
                                    a.job->spec_accepted_total += 1 + accepted_drafts;
                                    for (int k = 0; k < accepted_drafts && !finished; ++k) {
                                        const int32_t t = draft[1 + k];
                                        a.kv_history.push_back(t);
                                        a.job->token_q.push_back(t);
                                        ++a.emitted;
                                        if (owner.tok_.is_stop_token(t) || a.emitted >= a.job->max_tokens) {
                                            finished = true;
                                        }
                                    }
                                    if (!finished) {
                                        a.job->token_q.push_back(bonus_tok);
                                        ++a.emitted;
                                        a.pending_tok = bonus_tok;
                                        if (owner.tok_.is_stop_token(bonus_tok) ||
                                            a.emitted >= a.job->max_tokens ||
                                            (owner.engine_.is_fixed_frame()
                                                ? static_cast<int>(owner.engine_.slot_logical_seq_len(0))
                                                : owner.engine_.seq_len()) + 1 >= logical_cap) {
                                            finished = true;
                                        }
                                    }
                                    a.job->cv.notify_all();
                                }
                            } else {
                                // M=1 fallback step on slot 0 (keeps D-Spark / DFlash-2 taps synced!)
                                int32_t cur_t = a.pending_tok;
                                owner.engine_.forward(&cur_t, 1, single_logits.data());
                                a.kv_history.push_back(cur_t);
                                const int32_t tid = owner.sample_logits(
                                    single_logits.data(), V, a.job->temperature, a.job->top_p, a.job->top_k, a.rng);
                                a.pending_tok = tid;
                                ++a.emitted;
                                finished = owner.tok_.is_stop_token(tid) ||
                                           a.emitted >= a.job->max_tokens ||
                                           (owner.engine_.is_fixed_frame()
                                               ? static_cast<int>(owner.engine_.slot_logical_seq_len(0))
                                               : owner.engine_.seq_len()) + 1 >= logical_cap;
                                {
                                    std::lock_guard<std::mutex> jlk(a.job->mtx);
                                    a.job->token_q.push_back(tid);
                                    a.job->cv.notify_all();
                                }
                            }
                            if (finished) {
                                evict_idx(ai);
                                break;
                            }
                        } catch (const std::exception& e) {
                            evict_idx(ai, e.what());
                            break;
                        }
                    }
                    continue;
                }

                const int burst = long_prefill_pending
                    ? ((allow_multi_dspark && static_cast<int>(init_dec_idx.size()) >= 2) ? spec_burst_cap : decode_burst_cap)
                    : 1;

                for (int step_i = 0; step_i < burst; ++step_i) {
                    if (step_i > 0 && (has_pending() || owner.exclusive_waiters_.load(std::memory_order_acquire) > 0)) {
                        break;
                    }
                    std::vector<size_t> dec_idx;
                    dec_idx.reserve(active.size());
                    for (size_t i = 0; i < active.size(); ++i) {
                        if (!active[i].prefilling) dec_idx.push_back(i);
                    }
                    const int B = static_cast<int>(dec_idx.size());
                    if (B == 0) break;
                    // If companion slots finished mid-burst and slot 0 is now solo with D-Spark synced,
                    // break out immediately so the next outer iteration enters full Block-8 solo D-Spark!
                    if (step_i > 0 && B == 1 && active[dec_idx[0]].slot == 0 &&
                        has_dspark && active[dec_idx[0]].dspark_synced) {
                        break;
                    }

                    // Gear 2 Multi-Slot D-Spark speculative verify (B >= 2, sum(K_s) <= MAX_VERIFY_K):
                    // Partitions MAX_VERIFY_K across all active decoding slots (e.g. B=2 -> 5+5=10,
                    // B=3 -> 4+3+3=10, B=4 -> 3+3+2+2=10 on HIP; 4+4 / 3+3+2 / 2+2+2+2 on CUDA).
                    constexpr int kVerifyBudget = Inkling2Engine::MAX_VERIFY_K;
                    bool ran_multi_spec = false;
                    if (allow_multi_dspark && B >= 2 && B <= kVerifyBudget / 2) {
                        const bool use_kvarn = (owner.engine_.kvarn_mode() != kvarn::KVarNMode::OFF);
                        bool any_kvarn_bdy = false;
                        int32_t g_slots[Inkling2Engine::MAX_BATCH_SLOTS];
                        int32_t g_offs[Inkling2Engine::MAX_BATCH_SLOTS];
                        int32_t g_lens[Inkling2Engine::MAX_BATCH_SLOTS];
                        int32_t pre_pos[Inkling2Engine::MAX_BATCH_SLOTS];
                        int32_t v_tokens[Inkling2Engine::MAX_VERIFY_K];
                        bool slot_dspark_used[Inkling2Engine::MAX_BATCH_SLOTS] = {};
                        bool slot_stoch_used[Inkling2Engine::MAX_BATCH_SLOTS] = {};
                        bool all_greedy = true;

                        const int k_base = kVerifyBudget / B;
                        const int k_rem  = kVerifyBudget % B;
                        int total_M = 0;

                        for (int m = 0; m < B; ++m) {
                            auto& a = active[dec_idx[static_cast<size_t>(m)]];
                            const int s = a.slot;
                            const int pos = owner.engine_.is_fixed_frame()
                                ? static_cast<int>(owner.engine_.slot_swa_seq_len(s))
                                : owner.engine_.slot_seq_len(s);
                            pre_pos[m] = pos;
                            g_slots[m] = s;
                            if (a.job->temperature > 1e-5f) all_greedy = false;
                            if (use_kvarn && (pos & 127) == 127) {
                                any_kvarn_bdy = true;
                                break;
                            }
                        }

                        if (!any_kvarn_bdy) {
                            for (int m = 0; m < B; ++m) {
                                auto& a = active[dec_idx[static_cast<size_t>(m)]];
                                const int s = a.slot;
                                const int pos = pre_pos[m];
                                const int log_pos = owner.engine_.is_fixed_frame()
                                    ? static_cast<int>(owner.engine_.slot_logical_seq_len(s))
                                    : pos;
                                const bool is_greedy = (a.job->temperature <= 1e-5f);
                                int want_k = k_base + (m < k_rem ? 1 : 0);
                                if (use_kvarn) {
                                    want_k = std::min(want_k, 127 - (pos & 127));
                                }
                                const int rem_toks = std::min(a.job->max_tokens - a.emitted, logical_cap - log_pos - 1);
                                want_k = std::max(1, std::min(want_k, rem_toks));
                                const int max_d = want_k - 1;

                                g_offs[m] = total_M;
                                v_tokens[total_M] = a.pending_tok;
                                int n_draft = 0;

                                if (max_d >= 1) {
                                    int32_t ng_buf[8];
                                    int ng = 0;
                                    if (owner.cfg_.ngram_draft) {
                                        a.kv_history.push_back(a.pending_tok);
                                        ng = draft_ngram_tokens(a.kv_history, max_d, ng_buf);
                                        a.kv_history.pop_back();
                                    }
                                    if (ng >= std::min(max_d, 3)) {
                                        n_draft = std::min(ng, max_d);
                                        for (int k = 0; k < n_draft; ++k) v_tokens[total_M + 1 + k] = ng_buf[k];
                                        a.dspark_cooldown = 0;
                                        a.dspark_low_streak = 0;
                                    } else if (a.dspark_synced &&
                                               !(a.job->temperature > 0.35f && std::getenv("NEFON_DSPARK_STOCH_ALL") == nullptr) &&
                                               a.dspark_cooldown == 0) {
                                        int32_t d7[7];
                                        float c7[7];
                                        const bool use_stoch_q = !is_greedy;
                                        const uint32_t dseed = use_stoch_q ? static_cast<uint32_t>(xorshift64(a.rng)) : 0u;
                                        int nd = owner.dspark_->draft_block8_slot(
                                            s, a.pending_tok, pos, d7, c7,
                                            use_stoch_q ? a.job->temperature : 0.0f,
                                            dseed,
                                            use_stoch_q ? &multi_dspark_stoch[static_cast<size_t>(m)] : nullptr);
                                        const int lim = std::min(nd, max_d);
                                        if (lim >= 1 && (use_stoch_q || c7[0] >= 0.30f)) {
                                            int take_d = 1;
                                            for (int k = 1; k < lim; ++k) {
                                                if (!use_stoch_q && c7[k] < 0.25f) break;
                                                ++take_d;
                                            }
                                            n_draft = take_d;
                                            slot_dspark_used[m] = true;
                                            slot_stoch_used[m] = use_stoch_q;
                                            for (int k = 0; k < n_draft; ++k) v_tokens[total_M + 1 + k] = d7[k];
                                        } else {
                                            ++a.dspark_low_streak;
                                            a.dspark_cooldown = std::min(4, a.dspark_low_streak);
                                            if (ng >= 1) {
                                                n_draft = std::min(ng, max_d);
                                                for (int k = 0; k < n_draft; ++k) v_tokens[total_M + 1 + k] = ng_buf[k];
                                            }
                                        }
                                    } else {
                                        if (a.dspark_cooldown > 0) --a.dspark_cooldown;
                                        if (ng >= 1) {
                                            n_draft = std::min(ng, max_d);
                                            for (int k = 0; k < n_draft; ++k) v_tokens[total_M + 1 + k] = ng_buf[k];
                                        }
                                    }
                                }
                                g_lens[m] = 1 + n_draft;
                                total_M += g_lens[m];
                            }

                            if (total_M > B) {
                                ran_multi_spec = true;
                                try {
                                    int32_t argmax_ids[Inkling2Engine::MAX_VERIFY_K];
                                    owner.engine_.forward_batch_verify(
                                        g_slots, g_lens, B, v_tokens, total_M,
                                        all_greedy ? nullptr : verify_logits.data(),
                                        all_greedy ? argmax_ids : nullptr);

                                    int32_t g_acc[Inkling2Engine::MAX_BATCH_SLOTS];
                                    int32_t bonus_tok[Inkling2Engine::MAX_BATCH_SLOTS];
                                    for (int m = 0; m < B; ++m) {
                                        auto& a = active[dec_idx[static_cast<size_t>(m)]];
                                        const int off = g_offs[m];
                                        const int len = g_lens[m];
                                        const int n_d = len - 1;
                                        int acc_d = 0;
                                        int32_t btok = 0;
                                        if (all_greedy) {
                                            for (int i = 0; i < len; ++i) {
                                                if (i < n_d) {
                                                    if (argmax_ids[off + i] == v_tokens[off + 1 + i]) {
                                                        ++acc_d;
                                                    } else {
                                                        btok = argmax_ids[off + i];
                                                        break;
                                                    }
                                                } else {
                                                    btok = argmax_ids[off + i];
                                                }
                                            }
                                        } else {
                                            const bool slot_greedy = (a.job->temperature <= 1e-5f);
                                            for (int i = 0; i < len; ++i) {
                                                const float* row = verify_logits.data() + static_cast<size_t>(off + i) * V;
                                                if (i < n_d) {
                                                    if (slot_greedy) {
                                                        int32_t best = owner.sample_logits(row, V, 0.0f, 1.0f, 1, a.rng);
                                                        if (best == v_tokens[off + 1 + i]) {
                                                            ++acc_d;
                                                        } else {
                                                            btok = best;
                                                            break;
                                                        }
                                                    } else {
                                                        int32_t resampled = 0;
                                                        const auto& st_out = multi_dspark_stoch[static_cast<size_t>(m)];
                                                        const int32_t* qi = slot_stoch_used[m] ? st_out.cand_ids[i] : nullptr;
                                                        const float*   qp = slot_stoch_used[m] ? st_out.cand_probs[i] : nullptr;
                                                        const int      qc = slot_stoch_used[m] ? 256 : 0;
                                                        if (owner.verify_draft_token_stochastic(
                                                                row, V, v_tokens[off + 1 + i], a.job->temperature,
                                                                a.job->top_p, a.job->top_k, a.rng, resampled, qi, qp, qc)) {
                                                            ++acc_d;
                                                        } else {
                                                            btok = resampled;
                                                            break;
                                                        }
                                                    }
                                                } else {
                                                    btok = owner.sample_logits(
                                                        row, V, a.job->temperature, a.job->top_p, a.job->top_k, a.rng);
                                                }
                                            }
                                        }
                                        g_acc[m] = 1 + acc_d;
                                        bonus_tok[m] = btok;
                                        if (slot_dspark_used[m]) {
                                            const float acc_f = static_cast<float>(g_acc[m]);
                                            a.dspark_ema_acc = 0.75f * a.dspark_ema_acc + 0.25f * acc_f;
                                            if (g_acc[m] >= 2) {
                                                a.dspark_low_streak = 0;
                                                a.dspark_cooldown = 0;
                                            } else {
                                                ++a.dspark_low_streak;
                                                if (a.dspark_low_streak >= 3) {
                                                    a.dspark_cooldown = std::min(4, a.dspark_low_streak);
                                                }
                                            }
                                        }
                                    }

                                    owner.engine_.commit_batch_verify(g_slots, g_offs, g_acc, B);
                                    for (int m = 0; m < B; ++m) {
                                        auto& a = active[dec_idx[static_cast<size_t>(m)]];
                                        if (a.dspark_synced) {
                                            owner.dspark_->ingest_taps_slot(
                                                g_slots[m], owner.engine_.tap_buffers(),
                                                pre_pos[m], g_acc[m], g_offs[m]);
                                        }
                                    }

                                    std::vector<size_t> to_evict;
                                    for (int m = 0; m < B; ++m) {
                                        const size_t ai = dec_idx[static_cast<size_t>(m)];
                                        auto& a = active[ai];
                                        const int off = g_offs[m];
                                        const int acc_d = g_acc[m] - 1;
                                        bool finished = false;
                                        a.kv_history.push_back(v_tokens[off]);
                                        {
                                            std::lock_guard<std::mutex> jlk(a.job->mtx);
                                            ++a.job->batch_steps;
                                            if (g_lens[m] > 1) {
                                                ++a.job->spec_steps;
                                                a.job->spec_accepted_total += g_acc[m];
                                            }
                                            for (int k = 0; k < acc_d && !finished; ++k) {
                                                const int32_t t = v_tokens[off + 1 + k];
                                                a.kv_history.push_back(t);
                                                a.job->token_q.push_back(t);
                                                ++a.emitted;
                                                if (owner.tok_.is_stop_token(t) || a.emitted >= a.job->max_tokens) {
                                                    finished = true;
                                                }
                                            }
                                            if (!finished) {
                                                const int32_t bt = bonus_tok[m];
                                                a.job->token_q.push_back(bt);
                                                ++a.emitted;
                                                a.pending_tok = bt;
                                                if (owner.tok_.is_stop_token(bt) ||
                                                    a.emitted >= a.job->max_tokens ||
                                                    (owner.engine_.is_fixed_frame()
                                                        ? static_cast<int>(owner.engine_.slot_logical_seq_len(a.slot))
                                                        : owner.engine_.slot_seq_len(a.slot)) + 1 >= logical_cap) {
                                                    finished = true;
                                                }
                                            }
                                            a.job->cv.notify_all();
                                        }
                                        if (finished) to_evict.push_back(ai);
                                    }
                                    for (size_t k = to_evict.size(); k-- > 0;) {
                                        evict_idx(to_evict[k]);
                                    }
                                } catch (const std::exception& e) {
                                    for (size_t k = dec_idx.size(); k-- > 0;) {
                                        evict_idx(dec_idx[k], e.what());
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    if (ran_multi_spec) continue;

                    int32_t sids[Inkling2Engine::MAX_BATCH_SLOTS];
                    int32_t cur_toks[Inkling2Engine::MAX_BATCH_SLOTS];
                    int32_t nxt_toks[Inkling2Engine::MAX_BATCH_SLOTS];
                    int32_t pre_pos_m1[Inkling2Engine::MAX_BATCH_SLOTS];
                    bool all_greedy = true;
                    for (int m = 0; m < B; ++m) {
                        auto& a = active[dec_idx[static_cast<size_t>(m)]];
                        a.was_batched = true;
                        sids[m]       = a.slot;
                        cur_toks[m]   = a.pending_tok;
                        pre_pos_m1[m] = owner.engine_.is_fixed_frame()
                            ? static_cast<int>(owner.engine_.slot_swa_seq_len(a.slot))
                            : owner.engine_.slot_seq_len(a.slot);
                        if (a.job->temperature > 1e-5f) all_greedy = false;
                    }
                    try {
                        if (all_greedy) {
                            owner.engine_.forward_batch_decode(sids, cur_toks, B, nullptr, nxt_toks);
                        } else {
                            owner.engine_.forward_batch_decode(sids, cur_toks, B, batch_logits.data(), nullptr);
                            for (int m = 0; m < B; ++m) {
                                auto& a = active[dec_idx[static_cast<size_t>(m)]];
                                const auto& j = *a.job;
                                nxt_toks[m] = owner.sample_logits(
                                    batch_logits.data() + static_cast<size_t>(m) * V,
                                    V, j.temperature, j.top_p, j.top_k, a.rng);
                            }
                        }
                        if (has_dspark) {
                            for (int m = 0; m < B; ++m) {
                                auto& a = active[dec_idx[static_cast<size_t>(m)]];
                                if (a.dspark_synced) {
                                    owner.dspark_->ingest_taps_slot(
                                        sids[m], owner.engine_.tap_buffers(), pre_pos_m1[m], 1, m);
                                }
                            }
                        }
                        std::vector<size_t> to_evict;
                        for (int m = 0; m < B; ++m) {
                            const size_t ai = dec_idx[static_cast<size_t>(m)];
                            auto& a = active[ai];
                            a.kv_history.push_back(cur_toks[m]);
                            const int32_t tid = nxt_toks[m];
                            a.pending_tok = tid;
                            ++a.emitted;
                            const bool finished = owner.tok_.is_stop_token(tid) ||
                                                  a.emitted >= a.job->max_tokens ||
                                                  (owner.engine_.is_fixed_frame()
                                                      ? static_cast<int>(owner.engine_.slot_logical_seq_len(a.slot))
                                                      : owner.engine_.slot_seq_len(a.slot)) + 1 >= logical_cap;
                            {
                                std::lock_guard<std::mutex> jlk(a.job->mtx);
                                ++a.job->batch_steps;
                                a.job->token_q.push_back(tid);
                                a.job->cv.notify_all();
                            }
                            if (finished) to_evict.push_back(ai);
                        }
                        for (size_t k = to_evict.size(); k-- > 0;) {
                            evict_idx(to_evict[k]);
                        }
                    } catch (const std::exception& e) {
                        for (size_t k = dec_idx.size(); k-- > 0;) {
                            evict_idx(dec_idx[k], e.what());
                        }
                        break;
                    }
                }
            }
        }
    }
};

struct Inkling2HttpServer::DiskWriter {
    struct Task {
        std::string bin_path;
        std::string tok_path; // optional sidecar token index file
        std::shared_ptr<const Inkling2Engine::SessionBlob> blob;
    };
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<Task> queue;
    bool in_flight = false;
    bool stop = false;
    std::thread worker;

    static void write_tok_file(const std::string& p, const std::vector<int32_t>& toks) {
        if (p.empty()) return;
        std::ofstream f(p + ".tmp", std::ios::binary | std::ios::trunc);
        if (!f) return;
        uint32_t cnt = uint32_t(toks.size());
        f.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
        if (cnt > 0) f.write(reinterpret_cast<const char*>(toks.data()), std::streamsize(cnt * sizeof(int32_t)));
        f.close();
        std::error_code ec;
        std::filesystem::rename(p + ".tmp", p, ec);
    }

    DiskWriter() {
        worker = std::thread([this]() { loop(); });
    }
    ~DiskWriter() { stop_and_join(); }

    void enqueue(std::string bin_path, std::string tok_path, std::shared_ptr<const Inkling2Engine::SessionBlob> blob) {
        if (!blob || bin_path.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (stop) return;
            // Coalesce superseded queued writes to the same destination path.
            for (auto it = queue.begin(); it != queue.end(); ) {
                if (it->bin_path == bin_path) it = queue.erase(it);
                else ++it;
            }
            queue.push_back(Task{std::move(bin_path), std::move(tok_path), std::move(blob)});
        }
        cv.notify_one();
    }

    void flush() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return queue.empty() && !in_flight; });
    }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (stop) return;
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void loop() {
        while (true) {
            Task t;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return stop || !queue.empty(); });
                if (queue.empty()) {
                    if (stop) break;
                    continue;
                }
                t = std::move(queue.front());
                queue.pop_front();
                in_flight = true;
            }
            if (Inkling2Engine::write_session_blob_file(t.bin_path, *t.blob) && !t.tok_path.empty()) {
                write_tok_file(t.tok_path, t.blob->cached_tokens);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                in_flight = false;
            }
            cv.notify_all();
        }
    }
};

Inkling2HttpServer::~Inkling2HttpServer() {
    if (scheduler_) scheduler_->stop_and_join();
    if (disk_writer_) disk_writer_->stop_and_join();
}

size_t Inkling2HttpServer::prefill_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    float* logits_out)
{
    const bool allow_cache = (std::getenv("NEFON_NO_PREFIX_CACHE") == nullptr);
    const bool batch_waiting = (scheduler_ != nullptr && scheduler_->has_pending() &&
                                prompt_ids.size() <= static_cast<size_t>(engine_.slot_kv_cap()));
    const bool use_photon  = (use_photon_ || (std::getenv("NEFON_INK2_PHOTON") != nullptr)) && !batch_waiting;
    size_t photon_thresh = 4096;
    if (const char* th_env = std::getenv("NEFON_INK2_PHOTON_THRESHOLD")) {
        int v = std::atoi(th_env);
        if (v >= 1024) photon_thresh = size_t(v);
    }
    size_t photon_refresh_spans = 6;
    if (const char* rs_env = std::getenv("NEFON_INK2_PHOTON_REFRESH_SPANS")) {
        int v = std::atoi(rs_env);
        photon_refresh_spans = (v <= 0) ? 0 : size_t(std::min(v, 16));
    }
    constexpr size_t kExactTail = 512;
    const size_t N = prompt_ids.size();

    auto run_suffix = [&](size_t start_idx, bool is_cold_or_restored) {
        const size_t rem = N - start_idx;
        const bool warm_photon_ok = !engine_.is_fixed_frame() ||
            hf::fixed_frame::FixedFrameSlotController::should_allow_warm_photon(start_idx, rem);
        if (use_photon && warm_photon_ok && rem >= photon_thresh && rem > kExactTail + 256) {
            const size_t raw_mid = rem - kExactTail;
            const size_t mid_len = raw_mid & ~size_t(3);
            const size_t tail_start = start_idx + mid_len;
            engine_.forward_photon_middle(prompt_ids.data() + start_idx, int(mid_len));
            cached_has_photon_ = true;
            if (photon_refresh_spans > 0) {
                std::vector<int32_t> merged_refresh;
                if (hf::atomic_tool_schema_enabled() && !prompt_text.empty()) {
                    const auto tool_ranges = hf::build_atomic_tool_pin_ranges(
                        prompt_text, int(N), int(start_idx), /*max_schemas=*/4, /*max_pin_tokens=*/1024);
                    for (const auto& iv : tool_ranges) {
                        const size_t a = std::max(start_idx, static_cast<size_t>(iv.first));
                        const size_t b = std::min(tail_start, static_cast<size_t>(iv.second));
                        for (size_t i = a; i < b && merged_refresh.size() < 1024; ++i) {
                            merged_refresh.push_back(prompt_ids[i]);
                        }
                    }
                }
                auto refresh_toks = select_photon_refresh_tokens(
                    prompt_ids, start_idx, tail_start, photon_refresh_spans);
                merged_refresh.insert(merged_refresh.end(), refresh_toks.begin(), refresh_toks.end());
                if (!merged_refresh.empty()) {
                    engine_.forward(merged_refresh.data(), int(merged_refresh.size()), nullptr);
                }
            }
            if (engine_.is_fixed_frame() && (N - tail_start) > 1) {
                handle_fixed_frame_post_prefill(0, prompt_ids, prompt_text, start_idx, is_cold_or_restored);
                engine_.forward(prompt_ids.data() + tail_start, int(N - tail_start), logits_out);
            } else {
                engine_.forward(prompt_ids.data() + tail_start, int(N - tail_start), logits_out);
            }
        } else if (engine_.is_fixed_frame() && rem > 1) {
            // Rehydrate [recalled] BEFORE the final question tail (up to 512 tokens, matching
            // Muse-Glimmer & D-Spark's tap window) so every token of the user's question attends
            // to the recalled passage across all 48 looped layers and ShortConv states.
            const size_t tail_q = (rem > 64) ? std::min<size_t>(512, std::max<size_t>(64, rem / 4)) : 1;
            const size_t head_rem = rem - tail_q;
            if (head_rem > 0) {
                engine_.forward(prompt_ids.data() + start_idx, int(head_rem), nullptr);
            }
            handle_fixed_frame_post_prefill(0, prompt_ids, prompt_text, start_idx, is_cold_or_restored);
            engine_.forward(prompt_ids.data() + start_idx + head_rem, int(tail_q), logits_out);
        } else {
            engine_.forward(prompt_ids.data() + start_idx, int(rem), logits_out);
        }
    };

    auto capture_prompt_boundary = [&]() {
        if (allow_cache && N > 64) {
            engine_.save_prefix_snapshot(1);
            snap_tokens_[1] = prompt_ids;
            snap_kv_len_[1] = engine_.seq_len();
            snap_has_photon_[1] = cached_has_photon_;
        }
        if (allow_cache && host_cache_ && N >= 512) {
            auto snap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
            if (engine_.capture_slot_snapshot(0, prompt_ids, cached_has_photon_, *snap)) {
                host_cache_->insert(std::move(snap), /*is_prompt_boundary=*/true);
            }
        }
    };

    if (allow_cache && N > 1) {
        // 1. Exact multi-turn continuation: prompt_ids strictly extends cached_tokens_
        if (!cached_tokens_.empty() &&
            cached_kv_len_ > 0 &&
            cached_kv_len_ == engine_.seq_len() &&
            N > cached_tokens_.size() &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), prompt_ids.begin()))
        {
            const size_t hit = cached_tokens_.size();
            run_suffix(hit, /*is_cold_or_restored=*/false);
            capture_prompt_boundary();
            return hit;
        }

        // 2. Snapshot hit (slot 1 = last prefill, slot 0 = system/tools prefix).
        // Valid iff global KV [0..snap_kv_len-1] is intact (restore_prefix_snapshot verifies
        // compaction_count parity for Fixed-Frame so compacted post-prefill snapshots survive
        // thinking-stripped turns and INK2SESS v3 restarts cleanly!).
        int best_slot = -1;
        size_t best_len = 0;
        for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
            const auto& st = snap_tokens_[s];
            if (!st.empty() && st.size() > best_len && N > st.size() &&
                snap_kv_len_[s] > 0 && cached_kv_len_ >= snap_kv_len_[s] &&
                cached_kv_len_ == engine_.seq_len() &&
                cached_tokens_.size() >= st.size() &&
                std::equal(st.begin(), st.end(), cached_tokens_.begin()) &&
                std::equal(st.begin(), st.end(), prompt_ids.begin()))
            {
                best_slot = s;
                best_len = st.size();
            }
        }
        if (best_slot >= 0 && engine_.restore_prefix_snapshot(best_slot)) {
            cached_has_photon_ = snap_has_photon_[best_slot];
            run_suffix(best_len, /*is_cold_or_restored=*/false);
            // Advance slot 1 across multi-turn conversations (even when clients strip thinking
            // between turns), while avoiding clobbering a long session with a short sidecar request.
            const bool is_short_sidecar = (best_slot == 0 && snap_tokens_[1].size() >= 1024 && N * 2 < snap_tokens_[1].size());
            if (!is_short_sidecar) {
                capture_prompt_boundary();
            }
            return best_len;
        }

        // 2a. Host-RAM LRU prefix snapshot cache (instant ~10ms PCIe restore across side-probes & multi-agent threads)
        if (host_cache_) {
            uint64_t best_host_id = 0;
            const int host_max_kv = engine_.is_fixed_frame() ? engine_.slot_kv_cap() : engine_.max_seq_len();
            auto best_host = host_cache_->find_best_prefix(
                prompt_ids, host_max_kv, /*allow_photon=*/true, &best_host_id);

            // Stash outgoing live slot 0 before overwriting VRAM (protecting `best_host_id` from eviction).
            if (cached_tokens_.size() >= 512 && cached_kv_len_ > 0 && cached_kv_len_ == engine_.seq_len()) {
                auto out_snap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
                if (engine_.capture_slot_snapshot(0, cached_tokens_, cached_has_photon_, *out_snap)) {
                    host_cache_->insert(std::move(out_snap), /*is_prompt_boundary=*/false, best_host_id);
                }
            }

            if (best_host && engine_.restore_slot_snapshot(0, *best_host)) {
                if (dspark_) dspark_->reset();
                if (dflash2_) dflash2_->reset();
                ff_ctrl_.reset_slot(0);
                slot_bloom_[0].clear();
                cached_tokens_ = best_host->raw_tokens;
                cached_kv_len_ = best_host->kv_len;
                cached_has_photon_ = best_host->has_photon_bias;
                for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
                    snap_tokens_[s].clear();
                    snap_kv_len_[s] = 0;
                    snap_has_photon_[s] = false;
                }
                const size_t hit = cached_tokens_.size();
                run_suffix(hit, /*is_cold_or_restored=*/true);
                capture_prompt_boundary();
                return hit;
            }
        }

        // 2b. Multi-slot NVMe disk session LRU (4 slots) when switching between workspaces
        // (only needed when Host-RAM LRU prefix cache is disabled; startup/idle/shutdown persistence remains active).
        if (!host_cache_ && !session_file_.empty()) {
            if (disk_writer_) disk_writer_->flush();
            constexpr int kDiskSlots = 4;
            auto slot_bin = [&](int i) { return session_file_ + ".slot" + std::to_string(i); };
            auto slot_tok = [&](int i) { return session_file_ + ".slot" + std::to_string(i) + ".tok"; };
            auto read_tok_file = [&](const std::string& p, std::vector<int32_t>& out) -> bool {
                std::ifstream f(p, std::ios::binary);
                if (!f) return false;
                uint32_t cnt = 0;
                if (!f.read(reinterpret_cast<char*>(&cnt), sizeof(cnt)) || cnt == 0 || cnt > 1048576u) return false;
                out.resize(cnt);
                return bool(f.read(reinterpret_cast<char*>(out.data()), size_t(cnt) * sizeof(int32_t)));
            };

            // Spill the outgoing live session (>= 1024 tok) before resetting VRAM (async NVMe write!)
            if (cached_tokens_.size() >= 1024 && cached_kv_len_ > 0 && cached_kv_len_ == engine_.seq_len()) {
                int target_slot = -1;
                std::filesystem::file_time_type oldest_ts = std::filesystem::file_time_type::max();
                for (int i = 0; i < kDiskSlots; ++i) {
                    std::vector<int32_t> stoks;
                    if (read_tok_file(slot_tok(i), stoks) &&
                        stoks.size() <= cached_tokens_.size() &&
                        std::equal(stoks.begin(), stoks.end(), cached_tokens_.begin())) {
                        target_slot = i;
                        break;
                    }
                    std::error_code ec;
                    if (!std::filesystem::exists(slot_bin(i), ec)) {
                        target_slot = i;
                        break;
                    }
                    auto mt = std::filesystem::last_write_time(slot_bin(i), ec);
                    if (!ec && mt < oldest_ts) {
                        oldest_ts = mt;
                        target_slot = i;
                    }
                }
                if (target_slot < 0) target_slot = 0;
                auto blob = std::make_shared<Inkling2Engine::SessionBlob>();
                if (engine_.capture_session_blob(cached_tokens_, snap_tokens_, *blob)) {
                    if (!disk_writer_) disk_writer_ = std::make_unique<DiskWriter>();
                    disk_writer_->enqueue(slot_bin(target_slot), slot_tok(target_slot), std::move(blob));
                }
            }

            // Look up the best matching disk slot whose saved tokens strictly prefix prompt_ids
            int hit_slot = -1;
            size_t hit_len = 511; // require >= 512 matching prefix tokens
            for (int i = 0; i < kDiskSlots; ++i) {
                std::vector<int32_t> stoks;
                if (read_tok_file(slot_tok(i), stoks) &&
                    stoks.size() > hit_len && N > stoks.size() &&
                    std::equal(stoks.begin(), stoks.end(), prompt_ids.begin())) {
                    hit_slot = i;
                    hit_len = stoks.size();
                }
            }
            if (hit_slot >= 0) {
                std::vector<int32_t> loaded_toks;
                std::vector<int32_t> loaded_snaps[Inkling2Engine::NUM_PREFIX_SNAPS];
                if (engine_.load_session(slot_bin(hit_slot), loaded_toks, loaded_snaps) &&
                    engine_.seq_len() > 0 &&
                    N > loaded_toks.size() &&
                    std::equal(loaded_toks.begin(), loaded_toks.end(), prompt_ids.begin()))
                {
                    if (dspark_) dspark_->reset();
                    if (dflash2_) dflash2_->reset();
                    ff_ctrl_.reset_slot(0);
                    slot_bloom_[0].clear();
                    cached_tokens_ = std::move(loaded_toks);
                    cached_kv_len_ = engine_.seq_len();
                    cached_has_photon_ = !engine_.is_fixed_frame() && (cached_tokens_.size() != size_t(cached_kv_len_));
                    for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
                        snap_tokens_[s] = std::move(loaded_snaps[s]);
                        snap_kv_len_[s] = static_cast<int>(snap_tokens_[s].size());
                        snap_has_photon_[s] = false;
                    }
                    const size_t hit = cached_tokens_.size();
                    std::printf("[Inkling2Session] Restored disk slot %d (%zu cached tokens)\n", hit_slot, hit);
                    run_suffix(hit, /*is_cold_or_restored=*/true);
                    capture_prompt_boundary();
                    return hit;
                }
            }
        }
    }

    // 3. Cache miss: full reset + optional system/tools boundary snapshot (slot 0)
    engine_.reset_cache();
    if (dspark_) dspark_->reset();
    if (dflash2_) dflash2_->reset();
    ff_ctrl_.reset_slot(0);
    slot_bloom_[0].clear();
    cached_tokens_.clear();
    cached_kv_len_ = 0;
    cached_has_photon_ = false;
    for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
        snap_tokens_[s].clear();
        snap_kv_len_[s] = 0;
        snap_has_photon_[s] = false;
    }

    size_t sys_toks = 0;
    if (allow_cache) {
        const size_t user_pos = prompt_text.find("<|message_user|>");
        if (user_pos != std::string::npos && user_pos > 32) {
            auto sys_ids = tok_.encode(prompt_text.substr(0, user_pos), true);
            if (sys_ids.size() >= 32 && sys_ids.size() < N &&
                std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin()))
            {
                sys_toks = sys_ids.size();
            }
        }
    }

    if (use_photon && N >= photon_thresh && N > sys_toks + kExactTail + 256) {
        const size_t prefix_len = (sys_toks > 0) ? sys_toks : 64;
        engine_.forward(prompt_ids.data(), int(prefix_len), nullptr);
        if (sys_toks > 0 && !engine_.slot_is_compacted(0)) {
            engine_.save_prefix_snapshot(0);
            snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
            snap_kv_len_[0] = engine_.seq_len();
            snap_has_photon_[0] = false;
            if (host_cache_ && sys_toks >= 512) {
                auto ssnap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
                if (engine_.capture_slot_snapshot(0, snap_tokens_[0], false, *ssnap)) {
                    host_cache_->insert(std::move(ssnap), /*is_prompt_boundary=*/true);
                }
            }
        }
        run_suffix(prefix_len, /*is_cold_or_restored=*/true);
        capture_prompt_boundary();
        return 0;
    }

    if (sys_toks > 0) {
        engine_.forward(prompt_ids.data(), int(sys_toks), nullptr);
        if (!engine_.slot_is_compacted(0)) {
            engine_.save_prefix_snapshot(0);
            snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
            snap_kv_len_[0] = engine_.seq_len();
            snap_has_photon_[0] = false;
        }
        if (host_cache_ && sys_toks >= 512) {
            auto ssnap = std::make_shared<Inkling2Engine::SlotHostSnapshot>();
            if (engine_.capture_slot_snapshot(0, snap_tokens_[0], false, *ssnap)) {
                host_cache_->insert(std::move(ssnap), /*is_prompt_boundary=*/true);
            }
        }
        run_suffix(sys_toks, /*is_cold_or_restored=*/true);
    } else {
        run_suffix(0, /*is_cold_or_restored=*/true);
    }
    capture_prompt_boundary();
    return 0;
}

void Inkling2HttpServer::update_cached_tokens(const std::vector<int32_t>& history) {
    cached_tokens_ = history;
    cached_kv_len_ = std::max(0, engine_.seq_len());
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    if (cached_kv_len_ > 0) session_dirty_.store(true, std::memory_order_relaxed);
}

int32_t Inkling2HttpServer::sample_logits(
    const float* logits,
    int V,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state) const
{
    if (temperature <= 1e-5f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    const int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);

    const float inv_t = 1.0f / temperature;
    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(K);
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int cut = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float r = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
    float total_cut = 0.0f;
    for (int i = 0; i < cut; ++i) total_cut += probs[i];
    r *= total_cut;

    float cum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        cum += probs[i];
        if (r <= cum) return idx[i];
    }
    return idx[cut - 1];
}

bool Inkling2HttpServer::verify_draft_token_stochastic(
    const float* logits,
    int V,
    int32_t draft_tok,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state,
    int32_t& resample_tok,
    const int32_t* q_ids,
    const float* q_probs,
    int q_count) const
{
    const int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);

    const float inv_t = 1.0f / temperature;
    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(K);
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int cut = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
    }
    float total_cut = 0.0f;
    int draft_pos = -1;
    for (int i = 0; i < cut; ++i) {
        total_cut += probs[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    const float inv_cut = (total_cut > 0.0f) ? (1.0f / total_cut) : 0.0f;
    const float p_draft = (draft_pos >= 0) ? (probs[draft_pos] * inv_cut) : 0.0f;

    if (q_ids != nullptr && q_probs != nullptr && q_count > 0) {
        // Exact lossless Leviathan speculative rejection sampling with drafter PDF q:
        // accept with probability min(1, p(d) / q(d)); on reject sample from norm(max(0, p - q)).
        float q_draft = 0.0f;
        for (int j = 0; j < q_count; ++j) {
            if (q_ids[j] == draft_tok) {
                q_draft = q_probs[j];
                break;
            }
        }
        const float acc_prob = (q_draft > 1e-12f) ? std::min(1.0f, p_draft / q_draft) : 0.0f;
        const float u = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
        if (u < acc_prob) {
            return true;
        }
        std::vector<float> res(cut, 0.0f);
        float res_sum = 0.0f;
        for (int i = 0; i < cut; ++i) {
            const float p_i = probs[i] * inv_cut;
            float q_i = 0.0f;
            const int32_t tok_i = idx[i];
            for (int j = 0; j < q_count; ++j) {
                if (q_ids[j] == tok_i) { q_i = q_probs[j]; break; }
            }
            const float diff = p_i - q_i;
            if (diff > 0.0f) {
                res[i] = diff;
                res_sum += diff;
            }
        }
        if (res_sum <= 1e-12f) {
            // Numerical fallback: sample directly from p
            float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * total_cut;
            float cum = 0.0f;
            for (int i = 0; i < cut; ++i) {
                cum += probs[i];
                if (r <= cum) { resample_tok = idx[i]; return false; }
            }
            resample_tok = idx[cut - 1];
            return false;
        }
        float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * res_sum;
        float cum = 0.0f;
        for (int i = 0; i < cut; ++i) {
            if (res[i] <= 0.0f) continue;
            cum += res[i];
            if (r <= cum) {
                resample_tok = idx[i];
                return false;
            }
        }
        for (int i = cut - 1; i >= 0; --i) {
            if (res[i] > 0.0f) { resample_tok = idx[i]; return false; }
        }
        resample_tok = idx[0];
        return false;
    }

    // Exact rejection sampling for deterministic drafter q(draft_tok) = 1:
    // accept with probability p_target(draft_tok); else resample from residual (p_target with draft_tok zeroed).
    const float u = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
    if (u < p_draft) {
        return true;
    }

    float rem_sum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        if (i != draft_pos) rem_sum += probs[i];
    }
    if (rem_sum <= 1e-12f) {
        resample_tok = idx[0];
        return (resample_tok == draft_tok);
    }
    float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * rem_sum;
    float cum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        if (i == draft_pos) continue;
        cum += probs[i];
        if (r <= cum) {
            resample_tok = idx[i];
            return false;
        }
    }
    resample_tok = idx[(cut - 1 == draft_pos && cut > 1) ? (cut - 2) : (cut - 1)];
    return false;
}

int Inkling2HttpServer::resolve_think_budget(
    int req_budget,
    const std::string& effort,
    int max_tokens,
    bool disable_thinking) const
{
    if (disable_thinking || effort == "none") return -1;
    int b = (req_budget >= 0) ? req_budget : cfg_.think_budget;
    if (b < 0 && cfg_.think_budget_from_effort) {
        if (effort == "minimal") b = 256;
        else if (effort == "low") b = 512;
        else if (effort == "medium") b = 1024;
        else if (effort == "high") b = 2048;
        else if (effort == "xhigh" || effort == "max") b = 4096;
    }
    if (b == 0) return std::max(64, max_tokens / 2);
    return b;
}

Inkling2GenResult Inkling2HttpServer::run_generation_loop(
    uint64_t rid,
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    const Inkling2GenParams& params,
    uint64_t& rng,
    const std::function<bool(int32_t)>& on_token,
    bool is_anthropic,
    bool is_stream)
{
    const int eff_slot_cap = engine_.is_fixed_frame() ? engine_.max_seq_len() : engine_.slot_kv_cap();
    const bool can_batch = (scheduler_ != nullptr) &&
                           (engine_.max_batch_slots() > 1) &&
                           (params.think_budget < 0) &&
                           params.forced_after_think.empty() &&
                           (static_cast<int>(prompt_ids.size()) + params.max_tokens + 16 <= eff_slot_cap);

    std::unique_lock<std::mutex> lk(gen_mtx_, std::defer_lock);
    bool use_batch_direct = false;
    if (can_batch) {
        if (!scheduler_->has_work() && lk.try_lock()) {
            use_batch_direct = false; // lone request on slot 0 -> full D-Spark + mid-flight handoff
        } else {
            use_batch_direct = true;  // concurrent request -> submit directly to BatchScheduler!
        }
    } else {
        if (scheduler_) {
            exclusive_waiters_.fetch_add(1, std::memory_order_acq_rel);
            scheduler_->wait_until_idle();
            lk.lock();
            exclusive_waiters_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
            lk.lock();
        }
    }

    if (use_batch_direct) {
        Inkling2GenResult res;
        const auto t0 = std::chrono::steady_clock::now();
        const int max_tokens = std::max(1, std::min(params.max_tokens, eff_slot_cap - int(prompt_ids.size()) - 1));
        res.gen_ids.reserve(size_t(max_tokens));

        auto job = std::make_shared<Ink2BatchJob>();
        job->prompt_ids  = prompt_ids;
        job->prompt_text = prompt_text;
        job->temperature = params.temperature;
        job->top_p       = params.top_p;
        job->top_k       = params.top_k;
        job->max_tokens  = max_tokens;
        job->rng         = xorshift64(rng);
        scheduler_->submit(job);

        bool in_thinking = false;
        std::string text_tail;
        size_t max_stop_len = 0;
        for (const auto& s : params.stop_sequences) max_stop_len = std::max(max_stop_len, s.size());

        auto t_prefill = t0;
        bool got_first = false;
        int32_t tok_id = 0;
        while (job->pop_next(tok_id)) {
            if (!got_first) {
                t_prefill = std::chrono::steady_clock::now();
                got_first = true;
            }
            if (tok_.is_stop_token(tok_id)) {
                res.finish_reason = "stop";
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
            res.gen_ids.push_back(tok_id);
            telemetry_.add_output_tokens(1);
            if (tok_id == tok_think_) in_thinking = true;
            else if (tok_id == tok_end_msg_ || tok_id == tok_text_ || tok_id == tok_tool_) in_thinking = false;

            bool hit_stop_seq = false;
            if (!params.stop_sequences.empty() && !in_thinking &&
                tok_id != tok_think_ && tok_id != tok_text_ && tok_id != tok_tool_ && tok_id != tok_end_msg_ && tok_id != tok_model_) {
                std::string piece = tok_.decode_one(tok_id, true);
                if (!piece.empty()) {
                    text_tail += piece;
                    if (text_tail.size() > max_stop_len + 64) {
                        text_tail.erase(0, text_tail.size() - (max_stop_len + 64));
                    }
                    for (const auto& stop : params.stop_sequences) {
                        if (text_tail.size() >= stop.size() &&
                            text_tail.compare(text_tail.size() - stop.size(), stop.size(), stop) == 0) {
                            res.finish_reason = "stop";
                            res.matched_stop_sequence = stop;
                            hit_stop_seq = true;
                            break;
                        }
                    }
                }
            }
            if (stop_requested_.load(std::memory_order_relaxed) || (on_token && !on_token(tok_id))) {
                res.aborted = true;
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
            if (hit_stop_seq || int(res.gen_ids.size()) >= max_tokens) {
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
            if (hf::has_token_repeat_loop(res.gen_ids)) {
                res.finish_reason = "stop";
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> jlk(job->mtx);
            res.batch_steps = job->batch_steps;
            res.spec_steps = job->spec_steps;
            res.spec_accepted_total = job->spec_accepted_total;
            res.prefix_hit = job->prefix_hit;
            res.prefill_ms = job->prefill_ms > 0.0
                ? job->prefill_ms
                : std::chrono::duration<double, std::milli>(t_prefill - t0).count();
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        total_prompt_tokens_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
        total_prefix_hit_tokens_.fetch_add(res.prefix_hit, std::memory_order_relaxed);
        total_gen_tokens_.fetch_add(res.gen_ids.size(), std::memory_order_relaxed);
        total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0), std::memory_order_relaxed);
        if (res.gen_ids.size() > 1) {
            total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0), std::memory_order_relaxed);
            total_decode_tokens_.fetch_add(res.gen_ids.size() - 1, std::memory_order_relaxed);
        }
        {
            LiveTelemetry::RequestRecord rec;
            rec.id = rid;
            rec.api = is_anthropic ? "anthropic" : "openai";
            rec.in_tokens = prompt_ids.size();
            rec.prefix_hit = res.prefix_hit;
            rec.out_tokens = res.gen_ids.size();
            rec.prefill_ms = res.prefill_ms;
            rec.decode_ms = res.decode_ms;
            rec.finish_reason = res.aborted ? "aborted" : res.finish_reason;
            rec.stream = is_stream;
            telemetry_.record_history(std::move(rec));
        }
        const double dec_tps = (res.decode_ms > 0.0 && res.gen_ids.size() > 1)
            ? (1000.0 * double(res.gen_ids.size() - 1) / res.decode_ms) : 0.0;
        std::printf("[Inkling2 Req #%llu] in=%zu(hit=%zu) out=%zu%s | prefill=%.1fms | dec=%.2f tok/s | spec=0 bat=%d\n",
                    static_cast<unsigned long long>(rid), prompt_ids.size(), res.prefix_hit, res.gen_ids.size(),
                    res.aborted ? "(aborted)" : "", res.prefill_ms, dec_tps, res.batch_steps);
        std::fflush(stdout);
        return res;
    }

    bool handed_off_to_batch = false;
    busy_.store(true, std::memory_order_relaxed);
    LiveTelemetry::ActiveGuard tguard(telemetry_);
    struct BusyReset {
        std::atomic<bool>& b;
        const bool& handed_off;
        ~BusyReset() {
            if (!handed_off) b.store(false, std::memory_order_relaxed);
        }
    } busy_reset{busy_, handed_off_to_batch};
    telemetry_.begin_prefill(rid, is_anthropic, prompt_ids.size());
    Inkling2GenResult res;
    const auto t0 = std::chrono::steady_clock::now();
    const int V = engine_.vocab_size();
    std::vector<float> logits(V);
    res.prefix_hit = prefill_with_prefix_cache(prompt_ids, prompt_text, logits.data());
    const auto t_prefill = std::chrono::steady_clock::now();
    telemetry_.mark_prefill_done(res.prefix_hit, 0);

    const int cur_logical = engine_.is_fixed_frame()
        ? static_cast<int>(engine_.slot_logical_seq_len(0))
        : engine_.seq_len();
    const int remaining_ctx = std::max(0, engine_.max_seq_len() - cur_logical - 1);
    const int max_tokens = std::min(std::max(1, params.max_tokens), remaining_ctx);
    res.gen_ids.reserve(size_t(max_tokens));
    std::vector<int32_t> history = prompt_ids;
    history.reserve(prompt_ids.size() + size_t(max_tokens));

    const bool has_dflash2 = (dflash2_ != nullptr && dflash2_->is_ready());
    const bool has_dspark  = (dspark_ != nullptr && dspark_->is_ready());
    const bool use_spec = (has_dflash2 || has_dspark || cfg_.ngram_draft);
    const bool is_greedy = (params.temperature <= 1e-5f);
    std::vector<float> verify_logits;
    if (use_spec) verify_logits.resize(size_t(Inkling2Engine::MAX_VERIFY_K) * V);
    DSparkDrafter::StochasticOut dspark_stoch{};
    int dspark_cooldown = 0;
    int dspark_low_streak = 0;
    float dspark_ema_acc = 3.2f;

    bool in_thinking = false;
    bool think_closed_by_budget = false;
    bool forced_tool_injected = params.start_in_tool;
    int thinking_tokens = 0;
    std::string text_tail;
    size_t max_stop_len = 0;
    for (const auto& s : params.stop_sequences) max_stop_len = std::max(max_stop_len, s.size());

    auto emit_one = [&](int32_t t, bool& hit_stop_seq) -> bool {
        res.gen_ids.push_back(t);
        history.push_back(t);
        telemetry_.add_output_tokens(1);
        bool was_thinking = in_thinking;
        if (t == tok_think_) {
            in_thinking = true;
        } else if (t == tok_end_msg_ || t == tok_text_ || t == tok_tool_) {
            in_thinking = false;
        } else if (in_thinking) {
            ++thinking_tokens;
        }
        (void)was_thinking;
        if (!params.stop_sequences.empty() && !in_thinking &&
            t != tok_think_ && t != tok_text_ && t != tok_tool_ && t != tok_end_msg_ && t != tok_model_)
        {
            std::string piece = tok_.decode_one(t, true);
            if (!piece.empty()) {
                text_tail += piece;
                if (text_tail.size() > max_stop_len + 64) {
                    text_tail.erase(0, text_tail.size() - (max_stop_len + 64));
                }
                for (const auto& stop : params.stop_sequences) {
                    if (text_tail.size() >= stop.size() &&
                        text_tail.compare(text_tail.size() - stop.size(), stop.size(), stop) == 0)
                    {
                        res.finish_reason = "stop";
                        res.matched_stop_sequence = stop;
                        hit_stop_seq = true;
                        break;
                    }
                }
            }
        }
        if (stop_requested_.load(std::memory_order_relaxed)) {
            res.aborted = true;
            return false;
        }
        if (on_token && !on_token(t)) {
            res.aborted = true;
            return false;
        }
        return true;
    };

    auto inject_sequence = [&](const std::vector<int32_t>& seq, int32_t& next_tok) -> bool {
        if (seq.empty()) return true;
        engine_.forward(seq.data(), int(seq.size()), logits.data());
        bool dummy_stop = false;
        for (int32_t ft : seq) {
            if (!emit_one(ft, dummy_stop)) return false;
        }
        next_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
        return true;
    };

    auto force_close_thinking_if_needed = [&](int32_t& next_tok) -> bool {
        if (params.think_budget <= 0 || !in_thinking || think_closed_by_budget ||
            thinking_tokens < params.think_budget || forced_close_think_.empty()) {
            return true;
        }
        think_closed_by_budget = true;
        in_thinking = false;
        if (!params.forced_after_think.empty() && !forced_tool_injected) {
            forced_tool_injected = true;
            std::vector<int32_t> seq;
            if (tok_end_msg_ >= 0) seq.push_back(tok_end_msg_);
            seq.insert(seq.end(), params.forced_after_think.begin(), params.forced_after_think.end());
            return inject_sequence(seq, next_tok);
        }
        return inject_sequence(forced_close_think_, next_tok);
    };

    int32_t pending_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
    while (int(res.gen_ids.size()) < max_tokens) {
        if (tok_.is_stop_token(pending_tok)) {
            res.finish_reason = "stop";
            break;
        }
        const bool closing_think_naturally = (in_thinking && pending_tok == tok_end_msg_ &&
                                              !params.forced_after_think.empty() && !forced_tool_injected);
        bool hit_stop_seq = false;
        if (!emit_one(pending_tok, hit_stop_seq)) break;
        if (hit_stop_seq) break;
        if (int(res.gen_ids.size()) >= max_tokens) break;

        // Dynamic mid-flight handoff: if another concurrent request arrived while we hold slot 0,
        // seamlessly hand off live slot 0 to BatchScheduler so all active requests batch together!
        const int cur_handoff_pos = engine_.is_fixed_frame()
            ? static_cast<int>(engine_.slot_logical_seq_len(0))
            : engine_.seq_len();
        if (can_batch && !cached_has_photon_ && scheduler_->has_pending() &&
            exclusive_waiters_.load(std::memory_order_acquire) == 0 &&
            cur_handoff_pos + (max_tokens - int(res.gen_ids.size())) + 8 <= eff_slot_cap) {
            auto job = std::make_shared<Ink2BatchJob>();
            job->adopted_slot0       = true;
            job->adopted_pending_tok = pending_tok;
            if (!history.empty()) {
                job->adopted_kv_history.assign(history.begin(), history.end() - 1);
            }
            job->temperature         = params.temperature;
            job->top_p               = params.top_p;
            job->top_k               = params.top_k;
            job->max_tokens          = max_tokens - int(res.gen_ids.size());
            job->rng                 = xorshift64(rng);

            scheduler_->submit_adopted_slot0(job);
            handed_off_to_batch = true;
            lk.unlock();

            int32_t btok = 0;
            while (job->pop_next(btok)) {
                if (tok_.is_stop_token(btok)) {
                    res.finish_reason = "stop";
                    job->cancel.store(true, std::memory_order_release);
                    scheduler_->wake();
                    break;
                }
                bool bstop = false;
                if (!emit_one(btok, bstop) || bstop || int(res.gen_ids.size()) >= max_tokens) {
                    job->cancel.store(true, std::memory_order_release);
                    scheduler_->wake();
                    break;
                }
                if (hf::has_token_repeat_loop(res.gen_ids)) {
                    res.finish_reason = "stop";
                    job->cancel.store(true, std::memory_order_release);
                    scheduler_->wake();
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> jlk(job->mtx);
                res.batch_steps = job->batch_steps;
                res.spec_steps += job->spec_steps;
                res.spec_accepted_total += job->spec_accepted_total;
            }
            break;
        }

        if (closing_think_naturally) {
            forced_tool_injected = true;
            engine_.forward(&pending_tok, 1, logits.data());
            if (!inject_sequence(params.forced_after_think, pending_tok)) break;
            continue;
        }

        if (params.think_budget > 0 && in_thinking && !think_closed_by_budget &&
            thinking_tokens >= params.think_budget && !forced_close_think_.empty())
        {
            engine_.forward(&pending_tok, 1, logits.data());
            if (!force_close_thinking_if_needed(pending_tok)) break;
            continue;
        }
        if (hf::has_token_repeat_loop(res.gen_ids)) {
            if (in_thinking && !think_closed_by_budget && !forced_close_think_.empty()) {
                think_closed_by_budget = true;
                in_thinking = false;
                engine_.forward(&pending_tok, 1, logits.data());
                if (!params.forced_after_think.empty() && !forced_tool_injected) {
                    forced_tool_injected = true;
                    std::vector<int32_t> seq;
                    if (tok_end_msg_ >= 0) seq.push_back(tok_end_msg_);
                    seq.insert(seq.end(), params.forced_after_think.begin(), params.forced_after_think.end());
                    if (!inject_sequence(seq, pending_tok)) break;
                } else {
                    if (!inject_sequence(forced_close_think_, pending_tok)) break;
                }
                continue;
            }
            res.finish_reason = "stop";
            break;
        }

        int32_t draft[Inkling2Engine::MAX_VERIFY_K];
        int n_draft = 0;
        int branch_b_idx = 0;
        int branch_b_fork = 0;
        int32_t branch_b_tok = -1;
        bool dspark_used = false;
        bool dspark_used_stoch = false;
        const bool dec_prof = (std::getenv("NEFON_INK2_DEC_PROF") != nullptr && res.spec_steps < 5);
        const auto td0 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (use_spec) {
            int max_d = std::min(7, max_tokens - int(res.gen_ids.size()));
            if (params.think_budget > 0 && in_thinking && !think_closed_by_budget) {
                max_d = std::min(max_d, std::max(0, params.think_budget - thinking_tokens));
            }
            if (has_dflash2 && max_d >= 2) {
                // Fast zero-cost prompt/history n-gram check first: when >= 4 exact tokens match
                // (e.g. code edits, JSON keys, needle recall), skip the neural draft pass entirely.
                int ng = cfg_.ngram_draft ? draft_ngram_tokens(history, max_d, draft + 1) : 0;
                if (ng >= 4) {
                    n_draft = ng;
                } else {
                    int32_t d7[7];
                    float c7[7];
                    int nd = dflash2_->draft_block8(pending_tok, static_cast<int>(engine_.slot_swa_seq_len(0)), d7, c7);
                    int adapt = choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_);
                    if (adapt >= 2) {
                        n_draft = adapt;
                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                        // Optimal-fork 1-token Branch B inside ONE 16x16x16 BF16 WMMA tile (K <= 9):
                        static const bool df2_tree_en = []() {
                            const char* s = std::getenv("NEFON_INK2_TREE");
                            if (s) return std::atoi(s) != 0;
                            return (Inkling2Engine::MAX_VERIFY_K >= 9);
                        }();
                        if (df2_tree_en && (1 + n_draft) < Inkling2Engine::MAX_VERIFY_K &&
                            !engine_.slot_is_compacted(0) &&
                            engine_.kvarn_mode() == kvarn::KVarNMode::OFF &&
                            engine_.seq_len() + 2 + n_draft <= engine_.max_seq_len()) {
                            float reach = 1.0f;
                            float exp_a = 1.0f;
                            for (int f = 0; f < n_draft; ++f) {
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                                exp_a += reach;
                            }
                            reach = 1.0f;
                            float best_gain = 0.0f;
                            int best_f = -1;
                            int32_t best_alt = -1;
                            const int f_lim = std::min(n_draft, 4);
                            for (int f = 0; f < f_lim; ++f) {
                                const int32_t alt = dflash2_->last_alt_tok(f);
                                const float p2 = dflash2_->last_alt_conf(f);
                                const float gain = reach * p2;
                                if (alt >= 0 && alt != d7[f] && gain > best_gain) {
                                    best_gain = gain;
                                    best_f = f;
                                    best_alt = alt;
                                }
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                            }
                            const float cost_a = (is_igpu_ ? 2.00f : 1.72f) + (is_igpu_ ? 0.14f : 0.055f) * float(n_draft);
                            const float extra_b = (1 + n_draft == 8) ? 0.22f : 0.11f;
                            if (best_f >= 0 && (exp_a + best_gain) / (cost_a + extra_b) > exp_a / cost_a) {
                                branch_b_idx = 1 + n_draft;
                                branch_b_fork = best_f;
                                branch_b_tok = best_alt;
                                draft[branch_b_idx] = best_alt;
                            }
                        }
                    } else if (ng >= 2) {
                        n_draft = ng;
                    }
                }
            } else if (has_dspark && max_d >= 2) {
                // Fast zero-cost n-gram check first (exact matches bypass neural drafter completely).
                int ng = cfg_.ngram_draft ? draft_ngram_tokens(history, max_d, draft + 1) : 0;
                if (ng >= 4) {
                    n_draft = ng;
                    dspark_cooldown = 0;
                    dspark_low_streak = 0;
                } else if (params.temperature > 0.35f && std::getenv("NEFON_DSPARK_STOCH_ALL") == nullptr) {
                    // High-temperature creative spans have < 2.0 expected acceptance on 3-layer D-Spark;
                    // use zero-cost n-gram drafting so M=1 throughput never regresses.
                    if (ng >= 3) n_draft = ng;
                } else if (dspark_cooldown > 0) {
                    --dspark_cooldown;
                    if (ng >= 3) n_draft = ng;
                } else {
                    int32_t d7[7];
                    float c7[7];
                    const bool use_stoch_q = (!is_greedy);
                    const uint32_t dseed = use_stoch_q ? static_cast<uint32_t>(xorshift64(rng)) : 0u;
                    int nd = dspark_->draft_block8(
                        pending_tok, static_cast<int>(engine_.slot_swa_seq_len(0)), d7, c7,
                        use_stoch_q ? params.temperature : 0.0f,
                        dseed,
                        use_stoch_q ? &dspark_stoch : nullptr);
                    int adapt = use_stoch_q
                        ? std::min(std::min(nd, max_d), (params.temperature > 0.5f ? 5 : 7))
                        : choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_, true);
                    if (adapt >= 2) {
                        n_draft = adapt;
                        dspark_used = true;
                        dspark_used_stoch = use_stoch_q;
                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                        // Optimal-fork 1-token Branch B inside ONE 16x16x16 BF16 WMMA tile (K <= 9):
                        static const bool ink2_tree_en = []() {
                            const char* s = std::getenv("NEFON_INK2_TREE");
                            if (s) return std::atoi(s) != 0;
                            return (Inkling2Engine::MAX_VERIFY_K >= 9);
                        }();
                        if (ink2_tree_en && (1 + n_draft) < Inkling2Engine::MAX_VERIFY_K &&
                            !engine_.slot_is_compacted(0) &&
                            engine_.kvarn_mode() == kvarn::KVarNMode::OFF &&
                            engine_.seq_len() + 2 + n_draft <= engine_.max_seq_len()) {
                            float reach = 1.0f;
                            float exp_a = 1.0f;
                            for (int f = 0; f < n_draft; ++f) {
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                                exp_a += reach;
                            }
                            reach = 1.0f;
                            float best_gain = 0.0f;
                            int best_f = -1;
                            int32_t best_alt = -1;
                            const int f_lim = std::min(n_draft, 4);
                            for (int f = 0; f < f_lim; ++f) {
                                const int32_t alt = dspark_->last_alt_tok(f);
                                const float p2 = dspark_->last_alt_conf(f);
                                const float gain = reach * p2;
                                if (alt >= 0 && alt != d7[f] && gain > best_gain) {
                                    best_gain = gain;
                                    best_f = f;
                                    best_alt = alt;
                                }
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                            }
                            // Only attach Branch B when marginal expected tok/s strictly beats Branch A alone
                            const float cost_a = (is_igpu_ ? 2.00f : 1.72f) + (is_igpu_ ? 0.14f : 0.055f) * float(n_draft);
                            const float extra_b = (1 + n_draft == 8) ? 0.22f : 0.11f;
                            if (best_f >= 0 && (exp_a + best_gain) / (cost_a + extra_b) > exp_a / cost_a) {
                                branch_b_idx = 1 + n_draft;
                                branch_b_fork = best_f;
                                branch_b_tok = best_alt;
                                draft[branch_b_idx] = best_alt;
                            }
                        }
                    } else {
                        ++dspark_low_streak;
                        dspark_cooldown = std::min(4, dspark_low_streak);
                        if (ng >= 3) n_draft = ng;
                    }
                }
            } else if (cfg_.ngram_draft && max_d >= 2) {
                n_draft = draft_ngram_tokens(history, max_d, draft + 1);
            }
        }
        const auto td1 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (n_draft >= 2) {
            draft[0] = pending_tok;
            const int branch_a_k = 1 + n_draft;
            const int K = (branch_b_idx > 0) ? (branch_b_idx + 1) : branch_a_k;
            const int branch_b_spec = (branch_b_idx > 0) ? (branch_b_idx | (branch_b_fork << 8)) : 0;
            int accepted_drafts = 0;
            int32_t bonus_tok = 0;
            std::chrono::steady_clock::time_point td2{};
            if (is_greedy) {
                int32_t argmax_ids[Inkling2Engine::MAX_VERIFY_K];
                engine_.forward_verify_argmax(draft, K, argmax_ids, branch_b_spec);
                td2 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (int i = 0; i < branch_a_k; ++i) {
                    if (i < n_draft) {
                        if (argmax_ids[i] == draft[i + 1]) {
                            accepted_drafts++;
                        } else {
                            bonus_tok = argmax_ids[i];
                            break;
                        }
                    } else {
                        bonus_tok = argmax_ids[i];
                    }
                }
                if (branch_b_idx > 0 && accepted_drafts == branch_b_fork && bonus_tok == branch_b_tok) {
                    engine_.compact_verify_branch_b(branch_b_idx, branch_b_fork);
                    draft[1 + branch_b_fork] = branch_b_tok;
                    accepted_drafts = branch_b_fork + 1;
                    bonus_tok = argmax_ids[branch_b_idx];
                }
            } else {
                engine_.forward_verify(draft, K, verify_logits.data(), branch_b_spec);
                td2 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (int i = 0; i < branch_a_k; ++i) {
                    const float* row = verify_logits.data() + (size_t)i * V;
                    if (i < n_draft) {
                        int32_t resampled = 0;
                        const int32_t* qi = dspark_used_stoch ? dspark_stoch.cand_ids[i] : nullptr;
                        const float*   qp = dspark_used_stoch ? dspark_stoch.cand_probs[i] : nullptr;
                        const int      qc = dspark_used_stoch ? 256 : 0;
                        if (verify_draft_token_stochastic(row, V, draft[i + 1], params.temperature, params.top_p, params.top_k, rng, resampled, qi, qp, qc)) {
                            accepted_drafts++;
                        } else {
                            bonus_tok = resampled;
                            break;
                        }
                    } else {
                        bonus_tok = sample_logits(row, V, params.temperature, params.top_p, params.top_k, rng);
                    }
                }
                if (branch_b_idx > 0 && accepted_drafts == branch_b_fork && bonus_tok == branch_b_tok) {
                    engine_.compact_verify_branch_b(branch_b_idx, branch_b_fork);
                    draft[1 + branch_b_fork] = branch_b_tok;
                    accepted_drafts = branch_b_fork + 1;
                    const float* brow = verify_logits.data() + (size_t)branch_b_idx * V;
                    bonus_tok = sample_logits(brow, V, params.temperature, params.top_p, params.top_k, rng);
                }
            }
            engine_.commit_verify(1 + accepted_drafts);
            const auto td3 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (dec_prof) {
                double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
                double c_ms = std::chrono::duration<double, std::milli>(td3 - td2).count();
                std::printf("[INK2 DEC_PROF step=%d pos=%d K=%d acc=%d] draft=%.1fms verify=%.1fms commit=%.1fms total=%.1fms\n",
                            res.spec_steps, engine_.seq_len(), K, 1 + accepted_drafts, d_ms, v_ms, c_ms, d_ms + v_ms + c_ms);
                std::fflush(stdout);
            }
            res.spec_steps++;
            res.spec_accepted_total += 1 + accepted_drafts;
            if (dspark_used) {
                const float acc_f = float(1 + accepted_drafts);
                dspark_ema_acc = 0.75f * dspark_ema_acc + 0.25f * acc_f;
                if (1 + accepted_drafts >= 3) {
                    dspark_low_streak = 0;
                    dspark_cooldown = 0;
                    if (dspark_ema_acc < 2.8f) dspark_ema_acc = 2.8f;
                } else {
                    ++dspark_low_streak;
                    if (dspark_ema_acc < 2.25f) {
                        dspark_cooldown = 12; // high-entropy span: probe sparingly to preserve M=1 speed
                    } else if (dspark_low_streak >= 2) {
                        dspark_cooldown = std::min(4, dspark_low_streak);
                    }
                }
            }

            bool stop_now = false;
            bool need_forced_tool = false;
            for (int a = 0; a < accepted_drafts && int(res.gen_ids.size()) < max_tokens; ++a) {
                int32_t t = draft[1 + a];
                if (tok_.is_stop_token(t)) {
                    res.finish_reason = "stop";
                    stop_now = true;
                    break;
                }
                const bool closing_think = (in_thinking && t == tok_end_msg_ &&
                                            !params.forced_after_think.empty() && !forced_tool_injected);
                bool hit_ss = false;
                if (!emit_one(t, hit_ss) || hit_ss) {
                    stop_now = true;
                    break;
                }
                if (closing_think) {
                    need_forced_tool = true;
                    break;
                }
            }
            if (stop_now) break;
            if (need_forced_tool) {
                forced_tool_injected = true;
                if (!inject_sequence(params.forced_after_think, pending_tok)) break;
                continue;
            }
            pending_tok = bonus_tok;
            if (!force_close_thinking_if_needed(pending_tok)) break;
        } else {
            if (is_greedy) {
                pending_tok = engine_.forward_greedy(&pending_tok, 1);
            } else {
                engine_.forward(&pending_tok, 1, logits.data());
                pending_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
            }
            if (!force_close_thinking_if_needed(pending_tok)) break;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    if (!handed_off_to_batch) {
        update_cached_tokens(history);
        if (lk.owns_lock()) lk.unlock();
        if (scheduler_) scheduler_->wake();
    }
    total_prompt_tokens_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
    total_prefix_hit_tokens_.fetch_add(res.prefix_hit, std::memory_order_relaxed);
    total_gen_tokens_.fetch_add(res.gen_ids.size(), std::memory_order_relaxed);
    total_spec_steps_.fetch_add(uint64_t(res.spec_steps), std::memory_order_relaxed);
    total_spec_accepted_.fetch_add(uint64_t(res.spec_accepted_total), std::memory_order_relaxed);
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
    res.decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0), std::memory_order_relaxed);
    if (res.gen_ids.size() > 1) {
        total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0), std::memory_order_relaxed);
        total_decode_tokens_.fetch_add(res.gen_ids.size() - 1, std::memory_order_relaxed);
    }
    {
        LiveTelemetry::RequestRecord rec;
        rec.id = rid;
        rec.api = is_anthropic ? "anthropic" : "openai";
        rec.in_tokens = prompt_ids.size();
        rec.prefix_hit = res.prefix_hit;
        rec.out_tokens = res.gen_ids.size();
        rec.prefill_ms = res.prefill_ms;
        rec.decode_ms = res.decode_ms;
        rec.spec_steps = res.spec_steps;
        rec.spec_accepted = res.spec_accepted_total;
        rec.finish_reason = res.aborted ? "aborted" : res.finish_reason;
        rec.stream = is_stream;
        telemetry_.record_history(std::move(rec));
    }
    const double dec_tps = (res.decode_ms > 0.0 && !res.gen_ids.empty()) ? (1000.0 * double(res.gen_ids.size()) / res.decode_ms) : 0.0;
    const double avg_acc = (res.spec_steps > 0) ? (double(res.spec_accepted_total) / double(res.spec_steps)) : 1.0;

    std::printf("[Inkling2 Req #%llu] in=%zu(hit=%zu) out=%zu%s | prefill=%.1fms | dec=%.2f tok/s | spec=%d bat=%d acc=%.2f\n",
                static_cast<unsigned long long>(rid), prompt_ids.size(), res.prefix_hit, res.gen_ids.size(),
                res.aborted ? "(aborted)" : "", res.prefill_ms, dec_tps, res.spec_steps, res.batch_steps, avg_acc);
    std::fflush(stdout);
    return res;
}

void Inkling2HttpServer::run() {
    httplib::Server svr;
    svr_ptr_ = &svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_timeout(30);

    if (engine_.max_batch_slots() > 1) {
        scheduler_ = std::make_unique<BatchScheduler>(*this);
        scheduler_->start();
    }
    struct Ink2SchedStopGuard {
        std::unique_ptr<BatchScheduler>& s;
        ~Ink2SchedStopGuard() { if (s) { s->stop_and_join(); s.reset(); } }
    } sched_stop_guard{scheduler_};

    auto kv_mode_name = [this]() -> const char* {
        if (engine_.is_fixed_frame()) return "fixed-frame";
        if (engine_.kvarn_mode() == kvarn::KVarNMode::K4V4) return "kvarn-k4v4";
        if (engine_.kvarn_mode() == kvarn::KVarNMode::K4V2) return "kvarn-k4v2";
        return engine_.int8_global_kv() ? "int8" : "bf16";
    };

    auto serve_web_ui = [](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr.Get("/", serve_web_ui);
    svr.Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(svr, cfg_.web_fetch_enabled, cfg_.web_search_enabled, cfg_.ext_tools_path);

    svr.Get("/api/stats", [this, kv_mode_name](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const char* drafter = (dflash2_ && dflash2_->is_ready()) ? "dflash2"
                            : ((dspark_ && dspark_->is_ready()) ? "dspark"
                            : (cfg_.ngram_draft ? "ngram" : "none"));
        const bool photon_on = (std::getenv("NEFON_INK2_PHOTON") != nullptr);
        const uint64_t reqs = req_count_.load(std::memory_order_relaxed);
        nlohmann::json j = {
            {"engine", "inkling2"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", kv_mode_name()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"drafter", drafter},
            {"photon_enabled", photon_on},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load(std::memory_order_relaxed)},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"vram", {
                {"used_mib", std::round((tot_b - free_b) / 104857.6) / 10.0},
                {"total_mib", std::round(tot_b / 104857.6) / 10.0},
                {"arena_mib", std::round(engine_.arena().used() / 104857.6) / 10.0},
                {"weights_mib", 0.0}
            }},
            {"context", {
                {"seq_len", engine_.is_fixed_frame() ? engine_.slot_logical_seq_len(0) : static_cast<int64_t>(engine_.seq_len())},
                {"max_context", engine_.max_seq_len()}
            }},
            {"fixed_frame", engine_.is_fixed_frame()
                ? nlohmann::json{
                    {"enabled", true},
                    {"frame_cap", engine_.fixed_frame_config().frame_cap()},
                    {"phys_pos", engine_.seq_len()},
                    {"logical_pos", engine_.slot_logical_seq_len(0)},
                    {"compactions", engine_.total_compactions()},
                    {"evicted_tokens", engine_.total_evicted_tokens()},
                    {"bloom_hits", bloom_hits_.load(std::memory_order_relaxed)},
                    {"bloom_false_positives", bloom_fp_.load(std::memory_order_relaxed)}
                }
                : nlohmann::json{{"enabled", false}}},
            {"prefix_ring", host_cache_ ? host_cache_->stats_json() : nlohmann::json{{"enabled", false}}},
            {"host_prefix_cache", host_cache_ ? host_cache_->stats_json() : nlohmann::json{{"enabled", false}}},
            {"totals", {
                {"requests", reqs},
                {"completed", reqs},
                {"errors", total_errors_.load(std::memory_order_relaxed)},
                {"cancelled", 0},
                {"prompt_tokens", total_prompt_tokens_.load(std::memory_order_relaxed)},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load(std::memory_order_relaxed)},
                {"output_tokens", total_gen_tokens_.load(std::memory_order_relaxed)},
                {"reasoning_tokens", 0},
                {"prefill_s", total_prefill_us_.load(std::memory_order_relaxed) / 1e6},
                {"decode_s", total_decode_us_.load(std::memory_order_relaxed) / 1e6},
                {"decode_tokens", total_decode_tokens_.load(std::memory_order_relaxed)},
                {"spec_steps", total_spec_steps_.load(std::memory_order_relaxed)},
                {"spec_accepted", total_spec_accepted_.load(std::memory_order_relaxed)}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()},
            {"history_buckets", telemetry_.history_buckets_json()},
            {"medians", telemetry_.medians_json()},
            {"context_buckets", telemetry_.context_buckets_json()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/health", [this, kv_mode_name](const httplib::Request&, httplib::Response& res) {
        const char* drafter = (dflash2_ && dflash2_->is_ready()) ? "dflash2"
                            : ((dspark_ && dspark_->is_ready()) ? "dspark"
                            : (cfg_.ngram_draft ? "ngram" : "none"));
        const bool photon_on = (std::getenv("NEFON_INK2_PHOTON") != nullptr);
        nlohmann::json body = {
            {"status", "ok"},
            {"arch", "inkling2_loop"},
            {"model", cfg_.model_id},
            {"max_seq_len", engine_.max_seq_len()},
            {"global_kv", kv_mode_name()},
            {"drafter", drafter},
            {"photon_enabled", photon_on},
            {"arena_used_bytes", engine_.arena().used()},
            {"arena_capacity_bytes", engine_.arena().capacity()},
            {"requests_total", req_count_.load(std::memory_order_relaxed)},
            {"features", nlohmann::json::array({
                "openai_chat", "anthropic_messages", "count_tokens",
                "sse_streaming", "tool_choice", "stop_sequences",
                "think_budget", "prefix_cache", "stochastic_spec"
            })}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        const uint64_t reqs   = req_count_.load(std::memory_order_relaxed);
        const uint64_t pt     = total_prompt_tokens_.load(std::memory_order_relaxed);
        const uint64_t hit    = total_prefix_hit_tokens_.load(std::memory_order_relaxed);
        const uint64_t gt     = total_gen_tokens_.load(std::memory_order_relaxed);
        const uint64_t ss     = total_spec_steps_.load(std::memory_order_relaxed);
        const uint64_t sa     = total_spec_accepted_.load(std::memory_order_relaxed);
        char buf[1024];
        int n = std::snprintf(
            buf, sizeof(buf),
            "# TYPE nefon_requests_total counter\n"
            "nefon_requests_total %llu\n"
            "# TYPE nefon_prompt_tokens_total counter\n"
            "nefon_prompt_tokens_total %llu\n"
            "# TYPE nefon_prefix_hit_tokens_total counter\n"
            "nefon_prefix_hit_tokens_total %llu\n"
            "# TYPE nefon_generated_tokens_total counter\n"
            "nefon_generated_tokens_total %llu\n"
            "# TYPE nefon_spec_steps_total counter\n"
            "nefon_spec_steps_total %llu\n"
            "# TYPE nefon_spec_accepted_total counter\n"
            "nefon_spec_accepted_total %llu\n"
            "# TYPE nefon_arena_used_bytes gauge\n"
            "nefon_arena_used_bytes %zu\n"
            "# TYPE nefon_arena_capacity_bytes gauge\n"
            "nefon_arena_capacity_bytes %zu\n",
            static_cast<unsigned long long>(reqs),
            static_cast<unsigned long long>(pt),
            static_cast<unsigned long long>(hit),
            static_cast<unsigned long long>(gt),
            static_cast<unsigned long long>(ss),
            static_cast<unsigned long long>(sa),
            engine_.arena().used(),
            engine_.arena().capacity());
        res.set_content(std::string(buf, size_t(std::max(0, n))), "text/plain; version=0.0.4");
    });

    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json body = {
            {"object", "list"},
            {"data", {{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"owned_by", "nefon-inkling2"}
            }}}
        };
        res.set_content(body.dump(), "application/json");
    });
    http_common::register_model_detail_endpoint(svr, cfg_.model_id, static_cast<int>(engine_.max_seq_len()), "nefon-inkling2");
    http_common::register_tokenize_endpoints(svr, tok_);
    static std::atomic<uint64_t> ink2_qdepth{0};
    static http_common::LogRingBuffer ink2_log_ring{128};
    http_common::register_queue_and_logs_endpoints(
        svr, ink2_qdepth, ink2_log_ring, [this]() { return telemetry_.active_json().value("busy", false); });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", e.what()}}).dump(), "application/json");
            return;
        }

        const auto messages = body.contains("messages") ? body["messages"] : nlohmann::json::array();
        nlohmann::json tools = body.contains("tools") ? body["tools"] : nlohmann::json();
        const Inkling2ToolChoice tc = parse_inkling2_tool_choice(body, /*is_anthropic=*/false);
        if (tc.kind == Inkling2ToolChoice::Kind::None) {
            tools = nlohmann::json();
        }
        const bool disable_thinking =
            body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
            !body["enable_thinking"].get<bool>();
        std::string effort = http_common::json_string_or(body, "reasoning_effort", disable_thinking ? "none" : "high");

        Inkling2GenParams params;
        params.temperature = http_common::json_float_or(body, "temperature", 0.0f);
        params.top_p = http_common::json_float_or(body, "top_p", 0.95f);
        params.top_k = http_common::json_int_or(body, "top_k", 40);
        const int req_max = (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer())
            ? body["max_completion_tokens"].get<int>()
            : http_common::json_int_or(body, "max_tokens", cfg_.default_max_tokens);
        params.max_tokens = std::min(req_max, cfg_.cap_max_tokens);
        params.stop_sequences = parse_stop_sequences(body, "stop");
        const int req_think_budget = (body.contains("think_budget") && body["think_budget"].is_number_integer())
            ? body["think_budget"].get<int>()
            : http_common::json_int_or(body, "thinking_budget", -1);
        params.think_budget = resolve_think_budget(req_think_budget, effort, params.max_tokens, disable_thinking);
        const bool stream = http_common::json_bool_or(body, "stream", false);

        const bool force_tool = (tc.kind == Inkling2ToolChoice::Kind::Required ||
                                 (tc.kind == Inkling2ToolChoice::Kind::Named && !tc.name.empty())) &&
                                tools.is_array() && !tools.empty();
        std::string forced_tool_str;
        std::string forced_tool_json_prefix;
        if (force_tool) {
            forced_tool_str = "<|message_model|><|content_invoke_tool_json|>";
            if (tc.kind == Inkling2ToolChoice::Kind::Named) {
                forced_tool_json_prefix = "{\"name\":" + nlohmann::json(tc.name).dump() + ",\"args\":";
                forced_tool_str += forced_tool_json_prefix;
            }
        }

        std::string prompt = format_inkling2_chat_prompt(messages, tools, effort);
        if (disable_thinking) {
            if (force_tool) {
                prompt += forced_tool_str;
                params.start_in_tool = true;
                params.initial_tool_prefix = forced_tool_json_prefix;
            } else {
                prompt += "<|message_model|><|content_text|>";
                params.start_in_text = true;
            }
        } else if (force_tool) {
            params.forced_after_think = tok_.encode(forced_tool_str, true);
        }
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);
        if (int(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"error", {
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                " tokens) exceeds maximum context length (" +
                                std::to_string(engine_.max_seq_len()) + " tokens)."},
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"}
                }}
            }).dump(), "application/json");
            return;
        }

        const uint64_t rid = ++req_count_;
        const std::string req_id = "chatcmpl-inkling2-" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = static_cast<uint64_t>(body["seed"].get<int64_t>()) ^ 0x9E3779B97F4A7C15ULL;
        }

        if (!stream) {
            auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng, nullptr, false, false);
            std::string raw = tok_.decode(gen.gen_ids, false);
            if (params.start_in_tool) {
                raw = "<|content_invoke_tool_json|>" + params.initial_tool_prefix + raw;
            }
            auto parsed = parse_inkling2_response(raw);
            strip_stop_sequence(parsed.content, gen.matched_stop_sequence);
            std::string finish_reason = gen.finish_reason;
            if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

            nlohmann::json msg = {{"role", "assistant"}, {"content", parsed.content}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) msg["tool_calls"] = parsed.tool_calls;

            const double prefill_tps = (gen.prefill_ms > 0.0) ? (1000.0 * double(prompt_ids.size()) / gen.prefill_ms) : 0.0;
            const double dec_tps = (gen.decode_ms > 0.0 && !gen.gen_ids.empty()) ? (1000.0 * double(gen.gen_ids.size()) / gen.decode_ms) : 0.0;
            const double avg_acc = (gen.spec_steps > 0) ? (double(gen.spec_accepted_total) / double(gen.spec_steps)) : 1.0;

            nlohmann::json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"model", cfg_.model_id},
                {"choices", {{
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason}
                }}},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gen.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gen.gen_ids.size()}
                }},
                {"timings", {
                    {"prompt_ms", gen.prefill_ms},
                    {"prompt_per_second", prefill_tps},
                    {"prefix_hit_tokens", gen.prefix_hit},
                    {"predicted_ms", gen.decode_ms},
                    {"predicted_per_second", dec_tps},
                    {"spec_steps", gen.spec_steps},
                    {"batch_steps", gen.batch_steps},
                    {"m1_steps", 0},
                    {"avg_accepted", avg_acc}
                }}
            };
            http_common::set_nefon_telemetry_headers(
                res, gen.prefix_hit, gen.prefix_hit > 0 ? "hit" : "miss",
                gen.spec_accepted_total, gen.spec_steps);
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode with structured reasoning_content, content, and tool_calls deltas
        res.set_chunked_content_provider("text/event-stream",
            [this, rid, prompt_ids, prompt, params, req_id, rng](size_t, httplib::DataSink& sink) mutable {
                auto send_delta = [&](const nlohmann::json& delta) -> bool {
                    nlohmann::json chunk = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"model", cfg_.model_id},
                        {"choices", {{
                            {"index", 0},
                            {"delta", delta},
                            {"finish_reason", nullptr}
                        }}}
                    };
                    std::string line = "data: " + chunk.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                int tc_out_idx = 0;
                Inkling2StreamParser::Callbacks cb;
                cb.on_thinking = [&](const std::string& s) {
                    return send_delta({{"reasoning_content", s}});
                };
                cb.on_text = [&](const std::string& s) {
                    return send_delta({{"content", s}});
                };
                cb.on_tool_call = [&](const std::string& id, const std::string& name, const std::string& args) {
                    return send_delta({{"tool_calls", {{
                        {"index", tc_out_idx++},
                        {"id", id},
                        {"type", "function"},
                        {"function", {{"name", name}, {"arguments", args}}}
                    }}}});
                };

                Inkling2StreamParser parser(
                    tok_, tok_think_, tok_text_, tok_tool_, tok_end_msg_, tok_model_,
                    params.start_in_text, std::move(cb), params.start_in_tool, params.initial_tool_prefix,
                    "call_ink_" + std::to_string(rid) + "_");

                auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng,
                    [&](int32_t tok_id) { return parser.feed(tok_id); }, false, true);

                if (gen.aborted) return false;
                if (!parser.finish()) return false;

                std::string finish_reason = parser.emitted_tool_call() ? "tool_calls" : gen.finish_reason;
                const double dec_tps = (gen.decode_ms > 0.0 && gen.gen_ids.size() > 1)
                    ? (1000.0 * double(gen.gen_ids.size() - 1) / gen.decode_ms) : 0.0;
                nlohmann::json done_chunk = {
                    {"id", req_id},
                    {"object", "chat.completion.chunk"},
                    {"model", cfg_.model_id},
                    {"choices", {{
                        {"index", 0},
                        {"delta", nlohmann::json::object()},
                        {"finish_reason", finish_reason}
                    }}},
                    {"usage", {
                        {"prompt_tokens", prompt_ids.size()},
                        {"completion_tokens", gen.gen_ids.size()},
                        {"total_tokens", prompt_ids.size() + gen.gen_ids.size()},
                        {"prompt_tokens_details", {{"cached_tokens", gen.prefix_hit}}}
                    }},
                    {"timings", {
                        {"prompt_ms", gen.prefill_ms},
                        {"predicted_ms", gen.decode_ms},
                        {"predicted_per_second", dec_tps},
                        {"spec_steps", gen.spec_steps},
                        {"batch_steps", gen.batch_steps}
                    }}
                };
                std::string end_str = "data: " + done_chunk.dump() + "\n\ndata: [DONE]\n\n";
                sink.write(end_str.data(), end_str.size());
                sink.done();
                return true;
            });
    });

    // Anthropic Messages API (/v1/messages/count_tokens & /v1/messages)
    svr.Post("/v1/messages/count_tokens", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            const nlohmann::json body = nlohmann::json::parse(req.body);
            nlohmann::json oai_msgs, oai_tools;
            bool disable_thinking = false;
            int req_think_budget = -1;
            std::string effort;
            convert_anthropic_request(body, oai_msgs, oai_tools, disable_thinking, req_think_budget, effort);
            std::string prompt = format_inkling2_chat_prompt(oai_msgs, oai_tools, effort);
            if (disable_thinking) {
                prompt += "<|message_model|><|content_text|>";
            }
            const auto prompt_ids = tok_.encode(prompt, true);
            res.set_content(nlohmann::json({{"input_tokens", prompt_ids.size()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }).dump(), "application/json");
        }
    });

    svr.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        nlohmann::json oai_msgs, oai_tools;
        bool disable_thinking = false;
        int req_think_budget = -1;
        std::string effort;
        convert_anthropic_request(body, oai_msgs, oai_tools, disable_thinking, req_think_budget, effort);
        const Inkling2ToolChoice tc = parse_inkling2_tool_choice(body, /*is_anthropic=*/true);
        if (tc.kind == Inkling2ToolChoice::Kind::None) {
            oai_tools = nlohmann::json();
        }

        Inkling2GenParams params;
        params.temperature = http_common::json_float_or(body, "temperature", 0.0f);
        params.top_p = http_common::json_float_or(body, "top_p", 0.95f);
        params.top_k = http_common::json_int_or(body, "top_k", 40);
        params.max_tokens = std::min(http_common::json_int_or(body, "max_tokens", cfg_.default_max_tokens), cfg_.cap_max_tokens);
        params.stop_sequences = parse_stop_sequences(body, "stop_sequences");
        params.think_budget = resolve_think_budget(req_think_budget, effort, params.max_tokens, disable_thinking);
        const bool stream = http_common::json_bool_or(body, "stream", false);

        const bool force_tool = (tc.kind == Inkling2ToolChoice::Kind::Required ||
                                 (tc.kind == Inkling2ToolChoice::Kind::Named && !tc.name.empty())) &&
                                oai_tools.is_array() && !oai_tools.empty();
        std::string forced_tool_str;
        std::string forced_tool_json_prefix;
        if (force_tool) {
            forced_tool_str = "<|message_model|><|content_invoke_tool_json|>";
            if (tc.kind == Inkling2ToolChoice::Kind::Named) {
                forced_tool_json_prefix = "{\"name\":" + nlohmann::json(tc.name).dump() + ",\"args\":";
                forced_tool_str += forced_tool_json_prefix;
            }
        }

        std::string prompt = format_inkling2_chat_prompt(oai_msgs, oai_tools, effort);
        if (disable_thinking) {
            if (force_tool) {
                prompt += forced_tool_str;
                params.start_in_tool = true;
                params.initial_tool_prefix = forced_tool_json_prefix;
            } else {
                prompt += "<|message_model|><|content_text|>";
                params.start_in_text = true;
            }
        } else if (force_tool) {
            params.forced_after_think = tok_.encode(forced_tool_str, true);
        }
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);
        if (int(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"type", "error"},
                {"error", {
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"},
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                " tokens) exceeds maximum context length (" +
                                std::to_string(engine_.max_seq_len()) + " tokens)."}
                }}
            }).dump(), "application/json");
            return;
        }

        const uint64_t rid = ++req_count_;
        const std::string msg_id = "msg_inkling2_" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = static_cast<uint64_t>(body["seed"].get<int64_t>()) ^ 0x9E3779B97F4A7C15ULL;
        }

        if (!stream) {
            auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng, nullptr, true, false);
            std::string raw = tok_.decode(gen.gen_ids, false);
            if (params.start_in_tool) {
                raw = "<|content_invoke_tool_json|>" + params.initial_tool_prefix + raw;
            }
            auto parsed = parse_inkling2_response(raw);
            strip_stop_sequence(parsed.content, gen.matched_stop_sequence);

            nlohmann::json content = nlohmann::json::array();
            if (!parsed.reasoning_content.empty()) {
                content.push_back({{"type", "thinking"}, {"thinking", parsed.reasoning_content}});
            }
            if (!parsed.content.empty()) {
                content.push_back({{"type", "text"}, {"text", parsed.content}});
            }
            for (const auto& tc_item : parsed.tool_calls) {
                nlohmann::json inp = nlohmann::json::object();
                try {
                    inp = nlohmann::json::parse(tc_item["function"].value("arguments", "{}"));
                } catch (...) {}
                content.push_back({
                    {"type", "tool_use"},
                    {"id", tc_item.value("id", "call_inkling2")},
                    {"name", tc_item["function"].value("name", "")},
                    {"input", std::move(inp)}
                });
            }
            std::string stop_reason = !parsed.tool_calls.empty()
                ? "tool_use"
                : (!gen.matched_stop_sequence.empty()
                    ? "stop_sequence"
                    : (gen.finish_reason == "length" ? "max_tokens" : "end_turn"));

            nlohmann::json resp = {
                {"id", msg_id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", cfg_.model_id},
                {"content", std::move(content)},
                {"stop_reason", stop_reason},
                {"stop_sequence", gen.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gen.matched_stop_sequence)},
                {"usage", {
                    {"input_tokens", prompt_ids.size()},
                    {"output_tokens", gen.gen_ids.size()},
                    {"cache_read_input_tokens", gen.prefix_hit}
                }}
            };
            http_common::set_nefon_telemetry_headers(
                res, gen.prefix_hit, gen.prefix_hit > 0 ? "hit" : "miss",
                gen.spec_accepted_total, gen.spec_steps);
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Anthropic Messages SSE streaming
        res.set_chunked_content_provider("text/event-stream",
            [this, rid, prompt_ids, prompt, params, msg_id, rng](size_t, httplib::DataSink& sink) mutable {
                auto send_evt = [&](const char* evt, const nlohmann::json& data) -> bool {
                    std::string s = std::string("event: ") + evt + "\ndata: " + data.dump() + "\n\n";
                    return sink.write(s.data(), s.size());
                };

                if (!send_evt("message_start", {
                    {"type", "message_start"},
                    {"message", {
                        {"id", msg_id},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", cfg_.model_id},
                        {"content", nlohmann::json::array()},
                        {"stop_reason", nullptr},
                        {"stop_sequence", nullptr},
                        {"usage", {{"input_tokens", prompt_ids.size()}, {"output_tokens", 0}}}
                    }}
                })) return false;

                int block_idx = -1;
                std::string active_block_type;

                auto close_block = [&]() -> bool {
                    if (active_block_type.empty()) return true;
                    active_block_type.clear();
                    return send_evt("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}});
                };

                auto ensure_block = [&](const std::string& btype) -> bool {
                    if (active_block_type == btype) return true;
                    if (!close_block()) return false;
                    ++block_idx;
                    active_block_type = btype;
                    nlohmann::json cb = (btype == "thinking")
                        ? nlohmann::json({{"type", "thinking"}, {"thinking", ""}})
                        : nlohmann::json({{"type", "text"}, {"text", ""}});
                    return send_evt("content_block_start", {
                        {"type", "content_block_start"},
                        {"index", block_idx},
                        {"content_block", std::move(cb)}
                    });
                };

                Inkling2StreamParser::Callbacks cb;
                cb.on_thinking = [&](const std::string& s) {
                    if (!ensure_block("thinking")) return false;
                    return send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "thinking_delta"}, {"thinking", s}}}
                    });
                };
                cb.on_text = [&](const std::string& s) {
                    if (!ensure_block("text")) return false;
                    return send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "text_delta"}, {"text", s}}}
                    });
                };
                cb.on_tool_call = [&](const std::string& id, const std::string& name, const std::string& args) {
                    if (!close_block()) return false;
                    ++block_idx;
                    if (!send_evt("content_block_start", {
                        {"type", "content_block_start"},
                        {"index", block_idx},
                        {"content_block", {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", nlohmann::json::object()}}}
                    })) return false;
                    if (!send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}
                    })) return false;
                    return send_evt("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}});
                };

                Inkling2StreamParser parser(
                    tok_, tok_think_, tok_text_, tok_tool_, tok_end_msg_, tok_model_,
                    params.start_in_text, std::move(cb), params.start_in_tool, params.initial_tool_prefix,
                    "toolu_ink_" + std::to_string(rid) + "_");

                auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng,
                    [&](int32_t tok_id) { return parser.feed(tok_id); }, true, true);

                if (gen.aborted) return false;
                if (!parser.finish()) return false;
                if (!close_block()) return false;

                std::string stop_reason = parser.emitted_tool_call()
                    ? "tool_use"
                    : (!gen.matched_stop_sequence.empty()
                        ? "stop_sequence"
                        : (gen.finish_reason == "length" ? "max_tokens" : "end_turn"));
                if (!send_evt("message_delta", {
                    {"type", "message_delta"},
                    {"delta", {
                        {"stop_reason", stop_reason},
                        {"stop_sequence", gen.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gen.matched_stop_sequence)}
                    }},
                    {"usage", {{"output_tokens", gen.gen_ids.size()}}}
                })) return false;
                send_evt("message_stop", {{"type", "message_stop"}});
                sink.done();
                return true;
            });
    });

    int idle_spill_s = 30;
    if (const char* is_env = std::getenv("NEFON_INK2_IDLE_SPILL_S"); is_env && is_env[0]) {
        idle_spill_s = std::max(0, std::atoi(is_env));
    } else if (const char* is_env2 = std::getenv("NEFON_IDLE_SPILL_S"); is_env2 && is_env2[0]) {
        idle_spill_s = std::max(0, std::atoi(is_env2));
    }
    std::atomic<bool> idle_watcher_stop{false};
    std::thread idle_watcher;
    if (!session_file_.empty() && idle_spill_s > 0) {
        if (!disk_writer_) disk_writer_ = std::make_unique<DiskWriter>();
        idle_watcher = std::thread([this, idle_spill_s, &idle_watcher_stop]() {
            (void)cudaSetDevice(cfg_.device_id);
            while (!idle_watcher_stop.load(std::memory_order_relaxed) &&
                   !stop_requested_.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 20 && !idle_watcher_stop.load(std::memory_order_relaxed) &&
                                !stop_requested_.load(std::memory_order_relaxed); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (idle_watcher_stop.load(std::memory_order_relaxed) ||
                    stop_requested_.load(std::memory_order_relaxed)) break;
                if (!session_dirty_.load(std::memory_order_relaxed) || busy_.load(std::memory_order_relaxed)) continue;
                const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
                const int64_t last_s = last_activity_s_.load(std::memory_order_relaxed);
                if (last_s <= 0 || (now_s - last_s) < idle_spill_s) continue;
                std::unique_lock<std::mutex> lk(gen_mtx_, std::try_to_lock);
                if (!lk.owns_lock()) continue;
                if (!session_dirty_.load(std::memory_order_relaxed) || engine_.seq_len() <= 0) continue;
                auto blob = std::make_shared<Inkling2Engine::SessionBlob>();
                if (engine_.capture_session_blob(cached_tokens_, snap_tokens_, *blob)) {
                    session_dirty_.store(false, std::memory_order_relaxed);
                    disk_writer_->enqueue(session_file_, {}, std::move(blob));
                }
            }
        });
    }

    std::printf("[Server] Nefon Inkling-2-Mini (48-pass Looped MoE) listening on http://%s:%d/v1 (OpenAI + Anthropic Messages API, Web UI: http://%s:%d/, model=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
    idle_watcher_stop.store(true, std::memory_order_relaxed);
    if (idle_watcher.joinable()) idle_watcher.join();
    if (!session_file_.empty() && engine_.seq_len() > 0 && session_dirty_.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        auto blob = std::make_shared<Inkling2Engine::SessionBlob>();
        if (engine_.capture_session_blob(cached_tokens_, snap_tokens_, *blob)) {
            if (!disk_writer_) disk_writer_ = std::make_unique<DiskWriter>();
            disk_writer_->enqueue(session_file_, {}, std::move(blob));
            session_dirty_.store(false, std::memory_order_relaxed);
        }
    }
    if (disk_writer_) disk_writer_->flush();
}

} // namespace inkling2
} // namespace hf
