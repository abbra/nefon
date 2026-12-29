#pragma once

#include <atomic>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <json.hpp>

namespace hf {
namespace http_common {

// Type-safe JSON field readers (avoid nlohmann::json::type_error -> HTTP 500 on wrong types).
inline bool json_bool_or(const nlohmann::json& obj, const char* key, bool def) {
    if (!obj.is_object()) return def;
    auto it = obj.find(key);
    return (it != obj.end() && it->is_boolean()) ? it->get<bool>() : def;
}

inline int json_int_or(const nlohmann::json& obj, const char* key, int def) {
    if (!obj.is_object()) return def;
    auto it = obj.find(key);
    return (it != obj.end() && it->is_number_integer()) ? it->get<int>() : def;
}

inline float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    if (!obj.is_object()) return def;
    auto it = obj.find(key);
    return (it != obj.end() && it->is_number()) ? it->get<float>() : def;
}

inline std::string json_string_or(const nlohmann::json& obj, const char* key, const std::string& def) {
    if (!obj.is_object()) return def;
    auto it = obj.find(key);
    return (it != obj.end() && it->is_string()) ? it->get<std::string>() : def;
}

// Return the longest prefix length of `s` that ends on a complete UTF-8 codepoint boundary.
inline size_t valid_utf8_prefix_len(std::string_view s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
    }
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return i - 1;
    if (n - (i - 1) < expected) return i - 1;
    return n;
}

inline std::string format_sse_data(const nlohmann::json& j) {
    return "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

inline std::string format_anthropic_sse(const char* event, const nlohmann::json& j) {
    return std::string("event: ") + event + "\ndata: " +
           j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

// Convert Anthropic Messages API request (`system` + `messages` with content blocks)
// to OpenAI-compatible chat message array.
inline nlohmann::json anthropic_to_oai_messages(const nlohmann::json& body) {
    nlohmann::json oai_msgs = nlohmann::json::array();
    if (body.contains("system") && (body["system"].is_string() || body["system"].is_array())) {
        oai_msgs.push_back({{"role", "system"}, {"content", body["system"]}});
    }
    if (!body.contains("messages") || !body["messages"].is_array()) {
        return oai_msgs;
    }
    for (const auto& m : body["messages"]) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "user");
        if (!m.contains("content") || !m["content"].is_array()) {
            oai_msgs.push_back(m);
            continue;
        }
        const auto& blocks = m["content"];
        if (role == "assistant") {
            std::string reasoning;
            nlohmann::json text_blocks = nlohmann::json::array();
            nlohmann::json tool_calls = nlohmann::json::array();
            for (const auto& blk : blocks) {
                if (!blk.is_object()) continue;
                const std::string btype = blk.value("type", "");
                if (btype == "thinking") {
                    const std::string th = blk.value("thinking", "");
                    if (!th.empty()) {
                        if (!reasoning.empty()) reasoning += "\n";
                        reasoning += th;
                    }
                } else if (btype == "tool_use") {
                    const std::string args = blk.contains("input") ? blk["input"].dump() : "{}";
                    tool_calls.push_back({
                        {"id", blk.value("id", "")},
                        {"type", "function"},
                        {"function", {{"name", blk.value("name", "")}, {"arguments", args}}}
                    });
                } else {
                    text_blocks.push_back(blk);
                }
            }
            nlohmann::json out_msg = {{"role", "assistant"}, {"content", text_blocks}};
            if (!reasoning.empty()) out_msg["reasoning_content"] = reasoning;
            if (!tool_calls.empty()) out_msg["tool_calls"] = tool_calls;
            oai_msgs.push_back(std::move(out_msg));
        } else {
            nlohmann::json pending_blocks = nlohmann::json::array();
            auto flush_pending = [&]() {
                if (!pending_blocks.empty()) {
                    oai_msgs.push_back({{"role", role}, {"content", pending_blocks}});
                    pending_blocks = nlohmann::json::array();
                }
            };
            for (const auto& blk : blocks) {
                if (!blk.is_object()) continue;
                if (blk.value("type", "") == "tool_result") {
                    flush_pending();
                    oai_msgs.push_back({
                        {"role", "tool"},
                        {"tool_call_id", blk.value("tool_use_id", "")},
                        {"content", blk.value("content", nlohmann::json(""))}
                    });
                } else {
                    pending_blocks.push_back(blk);
                }
            }
            flush_pending();
        }
    }
    return oai_msgs;
}

template <typename ResponseT>
inline void set_nefon_telemetry_headers(
    ResponseT& res,
    size_t prefix_hit,
    const std::string& miss_reason,
    uint64_t spec_accepted,
    uint64_t spec_steps)
{
    res.set_header("X-Nefon-Prefix-Hit", std::to_string(prefix_hit));
    res.set_header("X-Nefon-Prefix-Miss-Reason",
                   miss_reason.empty() ? (prefix_hit > 0 ? "hit" : "miss") : miss_reason);
    char acc_buf[32];
    const double avg_acc = (spec_steps > 0)
        ? (static_cast<double>(spec_accepted) / static_cast<double>(spec_steps))
        : 0.0;
    std::snprintf(acc_buf, sizeof(acc_buf), "%.2f", avg_acc);
    res.set_header("X-Nefon-Spec-Acc", acc_buf);
    res.set_header("Access-Control-Expose-Headers",
                   "X-Nefon-Prefix-Hit, X-Nefon-Prefix-Miss-Reason, X-Nefon-Spec-Acc, X-Nefon-Prefix-First-Diff");
}

inline bool is_json_log_format() {
    const char* env = std::getenv("NEFON_LOG_FORMAT");
    return env && std::string_view(env) == "json";
}

inline void log_json_event(const char* event_name, const nlohmann::json& fields, std::FILE* out = stderr) {
    nlohmann::json j = fields.is_object() ? fields : nlohmann::json::object();
    j["event"] = event_name;
    const std::string line = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    std::fwrite(line.data(), 1, line.size(), out);
}

class LogRingBuffer {
public:
    explicit LogRingBuffer(size_t cap = 128) : cap_(cap) {}

    void push(const char* event_name, const nlohmann::json& fields) {
        nlohmann::json j = fields.is_object() ? fields : nlohmann::json::object();
        j["event"] = event_name;
        std::lock_guard<std::mutex> lk(mtx_);
        if (entries_.size() >= cap_) entries_.pop_front();
        entries_.push_back(std::move(j));
    }

    nlohmann::json snapshot() const {
        std::lock_guard<std::mutex> lk(mtx_);
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& e : entries_) arr.push_back(e);
        return arr;
    }

private:
    size_t cap_;
    mutable std::mutex mtx_;
    std::deque<nlohmann::json> entries_;
};

template <typename TokT>
inline auto encode_tokens_compat(const TokT& tok, const std::string& text, bool add_special) {
    if constexpr (requires { tok.encode(text, add_special); }) {
        return tok.encode(text, add_special);
    } else {
        return tok.tokenize_segment(text, add_special);
    }
}

template <typename ServerT, typename TokT>
inline void register_tokenize_endpoints(ServerT& svr, const TokT& tok) {
    svr.Post("/v1/tokenize", [&tok](const auto& req, auto& res) {
        try {
            const auto body = nlohmann::json::parse(req.body);
            if (!body.is_object()) {
                res.status = 400;
                res.set_content(nlohmann::json({{"error", {{"message", "JSON object required"}}}}).dump(), "application/json");
                return;
            }
            const std::string text = json_string_or(body, "text", json_string_or(body, "prompt", ""));
            const bool add_special = json_bool_or(body, "add_special_tokens", false);
            const auto ids = encode_tokens_compat(tok, text, add_special);
            res.set_content(nlohmann::json({{"tokens", ids}, {"count", ids.size()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
        }
    });
    svr.Post("/v1/detokenize", [&tok](const auto& req, auto& res) {
        try {
            const auto body = nlohmann::json::parse(req.body);
            if (!body.is_object()) {
                res.status = 400;
                res.set_content(nlohmann::json({{"error", {{"message", "JSON object required"}}}}).dump(), "application/json");
                return;
            }
            using TokVec = decltype(encode_tokens_compat(tok, std::string{}, false));
            using TokElem = typename TokVec::value_type;
            TokVec ids;
            if (body.contains("tokens") && body["tokens"].is_array()) {
                for (const nlohmann::json& t : body["tokens"]) {
                    if (t.is_number_integer()) ids.push_back(static_cast<TokElem>(t.get<int64_t>()));
                }
            }
            const bool skip_special = json_bool_or(body, "skip_special_tokens", false);
            const std::string text = tok.decode(ids, skip_special);
            res.set_content(nlohmann::json({{"text", text}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
        }
    });
}

template <typename ServerT>
inline void register_model_detail_endpoint(ServerT& svr,
                                         const std::string& model_id,
                                         int max_ctx,
                                         const char* owned_by) {
    svr.Get(R"(/v1/models/(.+))", [model_id, max_ctx, owned_by](const auto& req, auto& res) {
        const std::string req_id = req.matches[1];
        if (req_id != model_id) {
            res.status = 404;
            res.set_content(nlohmann::json({{"error", {{"message", "Model not found: " + req_id}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            return;
        }
        nlohmann::json j = {
            {"id", model_id},
            {"object", "model"},
            {"created", 1735689600},
            {"owned_by", owned_by},
            {"max_model_len", max_ctx}
        };
        res.set_content(j.dump(), "application/json");
    });
}

template <typename ServerT, typename BusyFn>
inline void register_queue_and_logs_endpoints(ServerT& svr,
                                              std::atomic<uint64_t>& queue_depth,
                                              const LogRingBuffer& log_ring,
                                              BusyFn is_busy) {
    svr.Get("/api/queue", [&queue_depth, is_busy](const auto&, auto& res) {
        nlohmann::json j = {
            {"busy", is_busy()},
            {"queue_depth", queue_depth.load(std::memory_order_relaxed)}
        };
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/api/logs", [&log_ring](const auto&, auto& res) {
        nlohmann::json j = {{"events", log_ring.snapshot()}};
        res.set_content(j.dump(), "application/json");
    });
}

} // namespace http_common
} // namespace hf
