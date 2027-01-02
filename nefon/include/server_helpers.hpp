#pragma once

#include <algorithm>
#include <string>

#include "chat_encoder.hpp"
#include "json.hpp"

namespace hf {

inline std::string trim_ascii_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

// Parse <tool_call> blocks only when tools are provided; otherwise preserve raw text verbatim (trimmed)
// so prose mentioning <tool_call> is never hijacked into fake tool calls.
inline void parse_tool_calls_if_enabled(
    const std::string& content_raw,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    const nlohmann::json& tools,
    const std::string& id_prefix
) {
    if (!tools.is_array() || tools.empty()) {
        out_tool_calls = nlohmann::json::array();
        out_clean_content = trim_ascii_ws(content_raw);
        return;
    }
    Qwen4ChatEncoder::parse_tool_calls(content_raw, out_clean_content, out_tool_calls, tools, id_prefix);
}

enum class ToolChoiceMode { Auto, None, Required, Named };

struct ToolChoiceSpec {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string function_name;

    bool forces_tool() const {
        return mode == ToolChoiceMode::Required || mode == ToolChoiceMode::Named;
    }

    std::string forced_prefix() const {
        if (mode == ToolChoiceMode::Named && !function_name.empty()) {
            return "<tool_call>\n<function=" + function_name + ">\n";
        }
        if (mode == ToolChoiceMode::Required) {
            return "<tool_call>\n<function=";
        }
        return "";
    }

    std::vector<EncodeSegment> forced_segments() const {
        if (mode == ToolChoiceMode::Named && !function_name.empty()) {
            return {{"<tool_call>\n", true}, {"<function=" + function_name + ">\n", false}};
        }
        if (mode == ToolChoiceMode::Required) {
            return {{"<tool_call>\n", true}, {"<function=", false}};
        }
        return {};
    }
};

inline std::string tool_name_from_def(const nlohmann::json& tool) {
    if (!tool.is_object()) return "";
    if (tool.contains("function") && tool["function"].is_object()) {
        return tool["function"].value("name", "");
    }
    return tool.value("name", "");
}

inline bool tools_contain_name(const nlohmann::json& tools, const std::string& name) {
    if (!tools.is_array() || name.empty()) return false;
    for (const auto& t : tools) {
        if (tool_name_from_def(t) == name) return true;
    }
    return false;
}

// Parse OpenAI (`"auto"|"none"|"required"|{"type":"function","function":{"name":...}}`)
// or Anthropic (`{"type":"auto"|"none"|"any"}|{"type":"tool","name":...}`) tool_choice.
inline ToolChoiceSpec parse_tool_choice(
    const nlohmann::json& body,
    const nlohmann::json& tools,
    bool is_anthropic = false
) {
    ToolChoiceSpec spec;
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) {
        return spec;
    }
    const auto& tc = body["tool_choice"];
    if (tc.is_string()) {
        const std::string s = tc.get<std::string>();
        if (s == "auto") {
            spec.mode = ToolChoiceMode::Auto;
        } else if (s == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (s == "required" || s == "any") {
            spec.mode = ToolChoiceMode::Required;
        } else {
            throw std::runtime_error("Unsupported tool_choice: " + s);
        }
    } else if (tc.is_object()) {
        const std::string t = tc.value("type", "");
        if (t == "auto" || t.empty()) {
            spec.mode = ToolChoiceMode::Auto;
        } else if (t == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (t == "required" || t == "any") {
            spec.mode = ToolChoiceMode::Required;
        } else if (t == "function" || t == "tool") {
            std::string fn_name;
            if (tc.contains("function") && tc["function"].is_object()) {
                fn_name = tc["function"].value("name", "");
            } else if (tc.contains("name") && tc["name"].is_string()) {
                fn_name = tc["name"].get<std::string>();
            }
            if (fn_name.empty()) {
                throw std::runtime_error("tool_choice requires a non-empty function/tool name");
            }
            spec.mode = ToolChoiceMode::Named;
            spec.function_name = std::move(fn_name);
        } else {
            throw std::runtime_error(
                std::string("Unsupported ") + (is_anthropic ? "Anthropic" : "OpenAI") + " tool_choice type: " + t);
        }
    } else {
        throw std::runtime_error("tool_choice must be a string or object");
    }

    if (spec.mode == ToolChoiceMode::Required) {
        if (!tools.is_array() || tools.empty()) {
            throw std::runtime_error("tool_choice requires at least one tool definition");
        }
        if (tools.size() == 1) {
            std::string sole = tool_name_from_def(tools[0]);
            if (!sole.empty()) {
                spec.mode = ToolChoiceMode::Named;
                spec.function_name = std::move(sole);
            }
        }
    } else if (spec.mode == ToolChoiceMode::Named) {
        if (!tools_contain_name(tools, spec.function_name)) {
            throw std::runtime_error("tool_choice references unknown tool: " + spec.function_name);
        }
    }
    return spec;
}

inline void apply_tool_choice_to_tools(const ToolChoiceSpec& spec, nlohmann::json& tools) {
    if (spec.mode == ToolChoiceMode::None) {
        tools = nlohmann::json::array();
    }
}

inline bool parse_allow_parallel_tool_calls(const nlohmann::json& body, bool is_anthropic) {
    if (!is_anthropic) {
        if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean()) {
            return body["parallel_tool_calls"].get<bool>();
        }
        return true;
    }
    if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
        const auto& tc = body["tool_choice"];
        if (tc.contains("disable_parallel_tool_use") && tc["disable_parallel_tool_use"].is_boolean()) {
            return !tc["disable_parallel_tool_use"].get<bool>();
        }
    }
    return true;
}

inline void enforce_tool_call_cap(nlohmann::json& tool_calls, bool allow_parallel) {
    if (!allow_parallel && tool_calls.is_array() && tool_calls.size() > 1) {
        tool_calls.erase(tool_calls.begin() + 1, tool_calls.end());
    }
}

// Compute effective thinking token budget so short max_tokens requests (e.g. 128..384)
// still force </think> cleanly with enough headroom for an answer or tool call.
inline int compute_think_budget_limit(bool start_in_think, int cfg_budget, int max_tokens) {
    if (!start_in_think || cfg_budget < 0 || max_tokens <= 32) return 0;
    const int answer_reserve = (max_tokens <= 256)
        ? std::max(64, (max_tokens * 2) / 3)
        : std::min(256, std::max(64, max_tokens / 2));
    const int cap = max_tokens - answer_reserve;
    const int raw_limit = (cfg_budget > 0) ? cfg_budget : (max_tokens / 2);
    return std::max(0, std::min(raw_limit, cap));
}

// Preserve original JSON key order inside Anthropic assistant tool_use.input objects
// (nlohmann::json sorts object keys on parse, which would break multi-turn KV prefix identity).
inline void preserve_anthropic_tool_input_order(const std::string& raw_body, nlohmann::json& o_msgs) {
    bool has_tool_calls = false;
    if (o_msgs.is_array()) {
        for (const auto& m : o_msgs) {
            if (m.is_object() && m.value("role", "") == "assistant" &&
                m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
                has_tool_calls = true;
                break;
            }
        }
    }
    if (!has_tool_calls || raw_body.empty()) return;
    try {
        auto obody = nlohmann::ordered_json::parse(raw_body);
        if (!obody.contains("messages") || !obody["messages"].is_array()) return;
        std::vector<std::string> ordered_inputs;
        for (const auto& m : obody["messages"]) {
            if (!m.is_object() || m.value("role", "") != "assistant") continue;
            if (!m.contains("content") || !m["content"].is_array()) continue;
            for (const auto& blk : m["content"]) {
                if (!blk.is_object() || blk.value("type", "") != "tool_use") continue;
                std::string args_str = "{}";
                if (blk.contains("input")) {
                    args_str = blk["input"].is_string()
                        ? blk["input"].get<std::string>()
                        : blk["input"].dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                }
                ordered_inputs.push_back(std::move(args_str));
            }
        }
        size_t idx = 0;
        for (auto& m : o_msgs) {
            if (!m.is_object() || m.value("role", "") != "assistant") continue;
            if (!m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
            for (auto& tc : m["tool_calls"]) {
                if (idx >= ordered_inputs.size()) return;
                if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                    tc["function"]["arguments"] = ordered_inputs[idx];
                }
                ++idx;
            }
        }
    } catch (...) {}
}

inline nlohmann::json make_models_response(
    const std::string& model_id,
    int engine_context_cap,
    int max_context_override,
    int64_t created_ts)
{
    int ctx_len = engine_context_cap;
    if (max_context_override > 0) {
        ctx_len = (ctx_len > 0) ? std::min(ctx_len, max_context_override) : max_context_override;
    }
    return {
        {"object", "list"},
        {"data", {{
            {"id", model_id},
            {"object", "model"},
            {"created", created_ts},
            {"owned_by", "hyperfold-3090"},
            {"context_length", ctx_len},
            {"max_model_len", ctx_len}
        }}}
    };
}

inline uint64_t parse_request_seed(const nlohmann::json& body, uint64_t fallback_seed) {
    if (body.contains("seed") && body["seed"].is_number_integer()) {
        return static_cast<uint64_t>(body["seed"].get<int64_t>());
    }
    return fallback_seed;
}

inline int resolve_anthropic_think_budget(const nlohmann::json& body, int default_think_budget) {
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        if (th.contains("budget_tokens") && th["budget_tokens"].is_number_integer()) {
            const int bt = th["budget_tokens"].get<int>();
            if (bt > 0) return bt;
        }
    }
    return default_think_budget;
}

inline ChatEncodeOptions parse_anthropic_think_opts(const nlohmann::json& body) {
    ChatEncodeOptions copts;
    copts.add_generation_prompt = true;
    copts.preserve_thinking = false;

    std::string effort;
    if (body.contains("output_config") && body["output_config"].is_object() &&
        body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
        effort = body["output_config"]["effort"].get<std::string>();
    } else if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        effort = body["reasoning_effort"].get<std::string>();
    }
    if (!effort.empty()) {
        for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        copts.reasoning_effort = effort;
    }

    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string ttype = body["thinking"].value("type", "disabled");
        copts.enable_thinking = (ttype != "disabled");
    } else if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        copts.enable_thinking = body["enable_thinking"].get<bool>();
    } else if (!copts.reasoning_effort.empty()) {
        copts.enable_thinking = (copts.reasoning_effort != "off" && copts.reasoning_effort != "none");
    } else {
        // Strict Anthropic Messages API: emit thinking blocks only when explicitly requested
        copts.enable_thinking = false;
    }
    return copts;
}

inline void convert_anthropic_to_openai(
    const nlohmann::json& body,
    nlohmann::json& out_messages,
    nlohmann::json& out_tools
) {
    out_messages = nlohmann::json::array();
    out_tools    = nlohmann::json::array();

    // 1. Top-level `system` (string OR array of {type:"text", text:...})
    if (body.contains("system")) {
        const auto& sys = body["system"];
        std::string sys_text;
        if (sys.is_string()) {
            sys_text = sys.get<std::string>();
        } else if (sys.is_array()) {
            for (const auto& blk : sys) {
                if (blk.is_object() && blk.value("type", "") == "text" && blk.contains("text") && blk["text"].is_string()) {
                    if (!sys_text.empty()) sys_text += "\n\n";
                    sys_text += blk["text"].get<std::string>();
                }
            }
        }
        if (!sys_text.empty()) {
            out_messages.push_back({{"role", "system"}, {"content", sys_text}});
        }
    }

    // 2. `messages` array
    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& m : body["messages"]) {
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "user");
            if (!m.contains("content")) {
                out_messages.push_back({{"role", role}, {"content", ""}});
                continue;
            }
            const auto& content = m["content"];
            if (content.is_string()) {
                out_messages.push_back({{"role", role}, {"content", content.get<std::string>()}});
                continue;
            }
            if (!content.is_array()) {
                out_messages.push_back({{"role", role}, {"content", content.dump()}});
                continue;
            }

            if (role == "assistant") {
                std::string text_acc, think_acc;
                nlohmann::json tcalls = nlohmann::json::array();
                for (const auto& blk : content) {
                    if (!blk.is_object()) continue;
                    const std::string btype = blk.value("type", "");
                    if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        text_acc += blk["text"].get<std::string>();
                    } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                        think_acc += blk["thinking"].get<std::string>();
                    } else if (btype == "tool_use") {
                        const std::string tid   = blk.value("id", "");
                        const std::string tname = blk.value("name", "");
                        std::string args_str = "{}";
                        if (blk.contains("input")) {
                            args_str = blk["input"].is_string() ? blk["input"].get<std::string>() : blk["input"].dump();
                        }
                        tcalls.push_back({
                            {"id", tid},
                            {"type", "function"},
                            {"function", {{"name", tname}, {"arguments", args_str}}}
                        });
                    }
                }
                nlohmann::json omsg = {{"role", "assistant"}, {"content", text_acc}};
                if (!think_acc.empty()) omsg["reasoning_content"] = think_acc;
                if (!tcalls.empty())    omsg["tool_calls"] = tcalls;
                out_messages.push_back(std::move(omsg));
            } else {
                // User message: may contain tool_result blocks, visual blocks, and/or text blocks
                std::string user_text;
                nlohmann::json user_parts = nlohmann::json::array();
                bool has_visual_block = false;
                bool emitted_tool = false;
                for (const auto& blk : content) {
                    if (!blk.is_object()) continue;
                    const std::string btype = blk.value("type", "");
                    if (btype == "tool_result") {
                        std::string tr_text;
                        if (blk.contains("content")) {
                            const auto& trc = blk["content"];
                            if (trc.is_string()) {
                                tr_text = trc.get<std::string>();
                            } else if (trc.is_array()) {
                                for (const auto& sb : trc) {
                                    if (sb.is_object() && sb.value("type", "") == "text" && sb.contains("text") && sb["text"].is_string()) {
                                        if (!tr_text.empty()) tr_text += "\n";
                                        tr_text += sb["text"].get<std::string>();
                                    }
                                }
                            } else if (!trc.is_null()) {
                                tr_text = trc.dump();
                            }
                        }
                        const bool is_err = blk.contains("is_error") && blk["is_error"].is_boolean() && blk["is_error"].get<bool>();
                        if (is_err) {
                            tr_text = tr_text.empty() ? "[tool error]" : ("[tool error] " + tr_text);
                        }
                        out_messages.push_back({
                            {"role", "tool"},
                            {"tool_call_id", blk.value("tool_use_id", "")},
                            {"content", tr_text}
                        });
                        emitted_tool = true;
                    } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        const std::string t = blk["text"].get<std::string>();
                        if (!user_text.empty()) user_text += "\n";
                        user_text += t;
                        user_parts.push_back({{"type", "text"}, {"text", t}});
                    } else if (btype == "image" || btype == "image_url" ||
                               btype == "video" || btype == "video_url") {
                        has_visual_block = true;
                        user_parts.push_back(blk);
                    }
                }
                if (has_visual_block) {
                    out_messages.push_back({{"role", "user"}, {"content", std::move(user_parts)}});
                } else if (!user_text.empty() || !emitted_tool) {
                    out_messages.push_back({{"role", "user"}, {"content", user_text}});
                }
            }
        }
    }

    // 3. `tools` array ({name, description, input_schema} -> OpenAI function tool)
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            const std::string tname = t.value("name", "");
            if (tname.empty()) continue;
            nlohmann::json params = (t.contains("input_schema") && t["input_schema"].is_object())
                ? t["input_schema"]
                : nlohmann::json{{"type", "object"}, {"properties", nlohmann::json::object()}};
            out_tools.push_back({
                {"type", "function"},
                {"function", {
                    {"name", tname},
                    {"description", t.value("description", "")},
                    {"parameters", std::move(params)}
                }}
            });
        }
    }
}

// OpenAI Chat Completions usage object including standard prompt_tokens_details.cached_tokens
// so Hermes Agent and OpenAI SDK clients report accurate prefix cache hit rates.
inline nlohmann::json make_openai_usage(size_t prompt_tokens, int completion_tokens, int cached_tokens) {
    const size_t clamped_cached = (cached_tokens > 0)
        ? std::min(static_cast<size_t>(cached_tokens), prompt_tokens)
        : 0;
    return {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + static_cast<size_t>(std::max(0, completion_tokens))},
        {"prompt_tokens_details", {
            {"cached_tokens", clamped_cached}
        }}
    };
}

// Incremental SSE splitter separating normal assistant text from <tool_call>...</tool_call> blocks
// so OpenAI-compatible coding agents receive streaming delta.content AND delta.tool_calls.
// When `enabled` is false (e.g. tools=[] or tool_choice="none"), passes all text straight through.
class ToolCallStreamParser {
public:
    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix)
        : ToolCallStreamParser(tools, std::move(id_prefix), tools.is_array() && !tools.empty(), 0) {}

    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix, bool enabled, int max_tools = 0)
        : tools_(tools), id_prefix_(std::move(id_prefix)), enabled_(enabled), max_tools_(max_tools) {}

    template <typename EmitContentFn, typename EmitToolFn>
    void feed(const std::string& delta, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (!enabled_) {
            if (!delta.empty()) on_content(delta);
            return;
        }
        if (reached_tool_cap()) return;
        static const std::string OPEN = "<tool_call>";
        static const std::string CLOSE = "</tool_call>";
        buf_ += delta;
        while (!buf_.empty()) {
            if (reached_tool_cap()) {
                buf_.clear();
                in_call_ = false;
                break;
            }
            if (!in_call_) {
                size_t pos = buf_.find(OPEN);
                if (pos != std::string::npos) {
                    if (pos > 0) on_content(buf_.substr(0, pos));
                    buf_.erase(0, pos + OPEN.size());
                    in_call_ = true;
                    continue;
                }
                // Hold back only a trailing suffix that could be a partial "<tool_call>"
                size_t safe = buf_.size();
                for (size_t k = std::min(OPEN.size() - 1, buf_.size()); k >= 1; --k) {
                    if (buf_.compare(buf_.size() - k, k, OPEN, 0, k) == 0) {
                        safe = buf_.size() - k;
                        break;
                    }
                }
                if (safe > 0) {
                    on_content(buf_.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            } else {
                size_t pos = find_closing_tool_call(buf_);
                if (pos == std::string::npos) break;
                std::string block = OPEN + buf_.substr(0, pos) + CLOSE;
                buf_.erase(0, pos + CLOSE.size());
                in_call_ = false;
                std::string dummy_clean;
                nlohmann::json parsed;
                Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
                if (parsed.is_array()) {
                    for (auto& tc : parsed) {
                        if (reached_tool_cap()) break;
                        tc["index"] = tool_idx_;
                        tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                        ++tool_idx_;
                        on_tool(tc);
                    }
                }
            }
        }
    }

    template <typename EmitContentFn, typename EmitToolFn>
    void finish(EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (!enabled_ || buf_.empty() || reached_tool_cap()) {
            buf_.clear();
            in_call_ = false;
            return;
        }
        if (!in_call_) {
            on_content(buf_);
        } else {
            // Only recover a missing trailing </tool_call> if the inner </function> or
            // JSON object is already complete; truncated calls on max_tokens must NOT be
            // emitted as corrupted partial tool calls.
            std::string block = "<tool_call>" + buf_;
            std::string dummy_clean;
            nlohmann::json parsed;
            Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
            if (parsed.is_array() && !parsed.empty()) {
                for (auto& tc : parsed) {
                    if (reached_tool_cap()) break;
                    tc["index"] = tool_idx_;
                    tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                    ++tool_idx_;
                    on_tool(tc);
                }
            } else {
                on_content(block);
            }
        }
        buf_.clear();
        in_call_ = false;
    }

    bool emitted_any_tool() const { return tool_idx_ > 0; }
    bool reached_tool_cap() const { return max_tools_ > 0 && tool_idx_ >= max_tools_; }
    bool in_call() const { return in_call_; }
    bool is_buffering() const { return in_call_; }
    bool enabled() const { return enabled_; }

private:
    static bool preceded_by_token_ws(const std::string& s, size_t pos, const char* suffix) {
        const size_t slen = std::char_traits<char>::length(suffix);
        size_t e = pos;
        while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
        return e >= slen && s.compare(e - slen, slen, suffix) == 0;
    }

    static size_t find_closing_tool_call(const std::string& s) {
        static const std::string OPEN = "<tool_call>";
        static const std::string CLOSE = "</tool_call>";
        size_t search = 0;
        int depth = 0;
        while (search < s.size()) {
            size_t o = s.find(OPEN, search);
            size_t c = s.find(CLOSE, search);
            if (c == std::string::npos) return std::string::npos;
            if (o != std::string::npos && o < c) {
                ++depth;
                search = o + OPEN.size();
                continue;
            }
            if (depth > 0) {
                --depth;
                search = c + CLOSE.size();
                continue;
            }
            if (preceded_by_token_ws(s, c, "</function>") || preceded_by_token_ws(s, c, "}")) {
                return c;
            }
            search = c + CLOSE.size();
        }
        return std::string::npos;
    }

    nlohmann::json tools_;
    std::string id_prefix_;
    bool enabled_ = true;
    int max_tools_ = 0;
    std::string buf_;
    bool in_call_ = false;
    int tool_idx_ = 0;
};

// Bounded rolling window for streaming stop-sequence detection with exact prefix hold-back
// so multi-token stop sequences (e.g. "STOP" + "_HERE") never leak partial prefixes to SSE clients.
struct StreamingStopWindow {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;

    explicit StreamingStopWindow(const std::vector<std::string>& stop_list) : stops(stop_list) {
        for (const auto& s : stops) max_len = std::max(max_len, s.size());
    }

    bool active() const { return max_len > 0; }

    // Feeds `delta`. Returns true if a stop sequence matched, setting `out_safe_prefix` to all
    // buffered text strictly before the earliest stop match. Otherwise emits all text guaranteed
    // not to begin a stop sequence and holds back only the longest matching suffix prefix.
    bool feed(const std::string& delta, std::string& out_safe_prefix) {
        if (!active()) {
            out_safe_prefix = delta;
            return false;
        }
        pending += delta;
        size_t best = std::string::npos;
        for (const auto& s : stops) {
            if (s.empty()) continue;
            size_t p = pending.find(s);
            if (p != std::string::npos && (best == std::string::npos || p < best)) best = p;
        }
        if (best != std::string::npos) {
            out_safe_prefix = pending.substr(0, best);
            pending.clear();
            return true;
        }
        size_t hold = 0;
        for (const auto& s : stops) {
            if (s.size() <= 1) continue;
            const size_t max_k = std::min(pending.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (pending.compare(pending.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t emit_len = pending.size() - hold;
        out_safe_prefix = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return false;
    }

    // Flush any remaining held-back partial prefix when the stream finishes without hitting a stop.
    std::string flush() {
        std::string rem = std::move(pending);
        pending.clear();
        return rem;
    }
};

// Periodic SSE keep-alive tracker during long buffered <tool_call> generation
// so HTTP clients/proxies never hit stream idle timeouts while writing large files.
struct SseKeepAlive {
    int64_t interval_ms = 2000;
    int64_t last_emit_ms = 0;

    explicit SseKeepAlive(int64_t now_ms, int64_t interval_ms_in = 2000)
        : interval_ms(interval_ms_in), last_emit_ms(now_ms) {}

    void mark_emitted(int64_t now_ms) { last_emit_ms = now_ms; }

    bool due(int64_t now_ms, bool buffering) const {
        return buffering && interval_ms > 0 && (now_ms - last_emit_ms) >= interval_ms;
    }

    static const char* openai_ping_frame() { return ": ping\n\n"; }
    static const char* anthropic_ping_frame() { return "event: ping\ndata: {\"type\":\"ping\"}\n\n"; }
};

// Self-tuning DFly2 speculative decode controller:
//  - Dynamic K ladder (5 <-> 3 <-> 2 <-> M=1 CUDA Graph)
//  - Spike-immune: steps flagged with one-time overhead (CUDA graph capture or LazyPHOTON
//    span refresh) never poison steady-state k_ms / m1_ms_per_tok latency estimates.
//  - Deterministic mode: when a request supplies an explicit `seed` with T > 0, control-flow
//    transitions depend purely on deterministic acceptance EMA rather than noisy wall-clock
//    timings, guaranteeing bit-exact reproducibility for identical seeded requests.
struct AdaptiveSpecController {
    bool  enabled = false;
    bool  use_spec = false;
    bool  deterministic = false;
    int   max_k = 5;
    int   cur_k = 5;
    float ema_acc = 1.5f;
    float ema_step_ms = 9.0f;
    float ema_emitted = 2.0f;
    float m1_ms_per_tok = 5.82f;
    float k_ms[8] = {5.82f, 8.00f, 9.00f, 9.60f, 10.50f, 11.40f, 12.20f, 13.00f};
    bool  m1_seeded = false;
    bool  spec_seeded[8] = {};
    int   steps_in_mode = 0;
    int   m1_cooldown = 0;
    int   m1_backoff = 10;
    int   spec_drift_strikes = 0;
    int   m1_drift_strikes = 0;
    int   total_spec_steps = 0;
    int   total_m1_steps = 0;
    int   total_accepted = 0;

    static constexpr int NUM_CTX_BUCKETS = 4;

    // Context-length buckets for M=1 latency calibration:
    //   0 = dense (<2K), 1 = short sparse (2K..32K), 2 = medium sparse (32K..128K), 3 = long sparse (>=128K).
    // Prevents a 5K calibration from poisoning 128K..256K long-context speculative decisions.
    static int context_bucket(size_t prompt_len) {
        if (prompt_len < 2048) return 0;
        if (prompt_len < 32768) return 1;
        if (prompt_len < 128000) return 2;
        return 3;
    }

    static float expected_spec_to_m1_ratio(int k) {
#if defined(__HIP_PLATFORM_AMD__)
        // Fused HIP-graphed verify + MTP shortlist on RDNA3 exhibits a lower spec/M1 ratio than CUDA.
        if (k <= 1) return 1.18f;
        if (k == 2) return 1.26f;
        if (k == 3) return 1.34f;
        if (k == 4) return 1.50f;
        if (k == 5) return 1.65f;
        if (k == 6) return 1.80f;
        return 1.95f;
#else
        if (k <= 1) return 1.45f;
        if (k == 2) return 1.60f;
        if (k == 3) return 1.75f;
        if (k == 4) return 1.85f;
        if (k == 5) return 1.95f;
        if (k == 6) return 2.00f;
        return 2.05f;
#endif
    }

    void init(bool has_dfly2, int cfg_k, float temperature, int prompt_len = 0,
              bool deterministic_mode = false, float prior_m1_ms = 0.0f) {
        enabled       = has_dfly2;
        max_k         = std::max(1, std::min(cfg_k, 7));
        use_spec      = has_dfly2;
        deterministic = deterministic_mode && (temperature > 1e-5f);
        const bool sparse = (prompt_len >= 2048);
        if (prior_m1_ms > 0.5f && prior_m1_ms < 250.0f) {
            m1_ms_per_tok = prior_m1_ms;
            m1_seeded = true;
            for (int k = 1; k <= 7; ++k) k_ms[k] = m1_ms_per_tok * expected_spec_to_m1_ratio(k);
        } else {
            m1_ms_per_tok = sparse ? 6.36f : 5.82f;
            k_ms[1] = sparse ? 9.50f  : 8.20f;
            k_ms[2] = sparse ? 10.55f : 9.00f;
            k_ms[3] = sparse ? 11.65f : 9.60f;
            k_ms[4] = sparse ? 13.00f : 10.50f;
            k_ms[5] = sparse ? 14.35f : 11.40f;
            k_ms[6] = sparse ? 15.20f : 12.20f;
            k_ms[7] = sparse ? 16.00f : 13.00f;
            m1_seeded = false;
        }
        for (int i = 0; i < 8; ++i) spec_seeded[i] = false;
        cur_k       = (max_k >= 6) ? max_k : ((temperature >= 0.45f) ? std::min(max_k, 2) : std::min(max_k, 3));
        ema_acc     = (cur_k >= 3) ? 1.4f : 0.9f;
        ema_step_ms = k_ms[cur_k];
        ema_emitted = 1.0f + ema_acc;
        steps_in_mode = 0;
        m1_cooldown = 0;
        m1_backoff = 10;
        spec_drift_strikes = 0;
        m1_drift_strikes = 0;
        total_spec_steps = 0;
        total_m1_steps = 0;
        total_accepted = 0;
    }

    void observe_spec(int accepted, int emitted, double step_ms, bool step_had_overhead = false) {
        ++total_spec_steps;
        total_accepted += accepted;
        const float sms = static_cast<float>(step_ms);
        if (!step_had_overhead) {
            // Reject one-time spikes, but adapt to sustained thermal/clock throttling (>= 2 consecutive steps)
            const float seed_cap = m1_seeded ? std::min(500.0f, m1_ms_per_tok * 4.5f) : 500.0f;
            if (!spec_seeded[cur_k]) {
                if (sms > 0.5f && sms < seed_cap) {
                    spec_seeded[cur_k] = true;
                    k_ms[cur_k] = sms;
                    ema_step_ms = sms;
                    spec_drift_strikes = 0;
                    if (!m1_seeded) {
                        m1_ms_per_tok = sms / expected_spec_to_m1_ratio(cur_k);
                        for (int k = 1; k <= 7; ++k) {
                            if (!spec_seeded[k]) k_ms[k] = m1_ms_per_tok * expected_spec_to_m1_ratio(k);
                        }
                    }
                }
            } else if (sms > 0.5f && sms < 500.0f) {
                if (sms < ema_step_ms * 2.2f) {
                    ema_step_ms = 0.78f * ema_step_ms + 0.22f * sms;
                    k_ms[cur_k] = ema_step_ms;
                    spec_drift_strikes = 0;
                } else if (++spec_drift_strikes >= 2) {
                    // Sustained thermal/clock shift: re-anchor EMA rather than freezing
                    ema_step_ms = sms;
                    k_ms[cur_k] = sms;
                    spec_drift_strikes = 0;
                }
                // Keep m1_ms_per_tok tracking severe thermal throttling while in spec mode without
                // letting minor per-arch spec/M=1 ratio differences overwrite a calibrated M=1 baseline.
                const float implied_m1 = ema_step_ms / expected_spec_to_m1_ratio(cur_k);
                const float drift_thresh = m1_seeded ? 1.45f : 1.15f;
                if (implied_m1 > m1_ms_per_tok * drift_thresh) {
                    m1_ms_per_tok = 0.85f * m1_ms_per_tok + 0.15f * implied_m1;
                }
            }
        }
        ema_acc     = 0.78f * ema_acc     + 0.22f * static_cast<float>(accepted);
        ema_emitted = 0.78f * ema_emitted + 0.22f * static_cast<float>(emitted);
        ++steps_in_mode;
        if (steps_in_mode < 6) return;

        // DFlash-2 (max_k >= 6): select_candidates already truncates per step by confidence and
        // verify cost is nearly flat across M=3..8, so keep cur_k = max_k and fall back straight to M=1
        // whenever steady-state spec throughput underperforms M=1.
        if (max_k >= 6) {
            if (deterministic) {
                if (ema_acc < 0.72f) {
                    use_spec = false;
                    m1_cooldown = m1_backoff;
                    m1_backoff = std::min(18, m1_backoff + 4);
                    steps_in_mode = 0;
                } else if (ema_acc >= 0.90f) {
                    m1_backoff = 10;
                }
            } else {
                const float true_ms_per_tok = ema_step_ms / std::max(1.0f, ema_emitted);
                // Never lock out DFlash-2 when steady-state acceptance is >= 1.15 (>= 2.15 tok/step),
                // preventing transient thermal/echo-seeded M=1 baselines from causing spurious M=1 cooldowns.
                if (ema_acc < 1.15f && true_ms_per_tok > m1_ms_per_tok * 1.05f) {
                    use_spec = false;
                    m1_cooldown = m1_backoff;
                    m1_backoff = std::min(18, m1_backoff + 4);
                    steps_in_mode = 0;
                } else if (ema_acc >= 1.15f || true_ms_per_tok < m1_ms_per_tok * 0.96f) {
                    m1_backoff = 10;
                }
            }
            return;
        }

        if (cur_k >= 4 && ema_acc < 1.45f) {
            cur_k = std::min(max_k, 3);
            ema_step_ms = k_ms[cur_k];
            steps_in_mode = 0;
        } else if (cur_k == 3) {
            if (max_k >= 4 && ema_acc > 1.65f) {
                cur_k = max_k;
                ema_step_ms = k_ms[cur_k];
                steps_in_mode = 0;
                m1_backoff = 10;
            } else if (ema_acc < 0.90f) {
                cur_k = 2;
                ema_step_ms = k_ms[cur_k];
                steps_in_mode = 0;
            }
        } else if (cur_k <= 2) {
            if (max_k >= 3 && ema_acc > 1.15f) {
                cur_k = 3;
                ema_step_ms = k_ms[cur_k];
                steps_in_mode = 0;
                m1_backoff = 10;
            } else if (deterministic) {
                // Purely deterministic acceptance cutoff (no wall-clock noise -> bit-exact seeded runs)
                if (ema_acc < 0.72f) {
                    use_spec = false;
                    m1_cooldown = m1_backoff;
                    m1_backoff = std::min(18, m1_backoff + 4);
                    steps_in_mode = 0;
                } else if (ema_acc >= 0.85f) {
                    m1_backoff = 10;
                }
            } else {
                const float true_ms_per_tok = ema_step_ms / std::max(1.0f, ema_emitted);
                // Never lock out DFlash-2 when steady-state acceptance is >= 1.15 (>= 2.15 tok/step),
                // preventing transient thermal/echo-seeded M=1 baselines from causing spurious M=1 cooldowns.
                if (ema_acc < 1.15f && true_ms_per_tok > m1_ms_per_tok * 1.05f) {
                    use_spec = false;
                    m1_cooldown = m1_backoff;
                    m1_backoff = std::min(18, m1_backoff + 4);
                    steps_in_mode = 0;
                } else if (ema_acc >= 1.15f || true_ms_per_tok < m1_ms_per_tok * 0.96f) {
                    m1_backoff = 10;
                }
            }
        }
    }

    void observe_m1(double step_ms, bool step_had_overhead = false) {
        ++total_m1_steps;
        const float sms = static_cast<float>(step_ms);
        if (!step_had_overhead) {
            if (!m1_seeded) {
                if (sms > 0.5f && sms < 500.0f) {
                    m1_seeded = true;
                    m1_ms_per_tok = sms;
                    m1_drift_strikes = 0;
                }
            } else if (sms > 0.5f && sms < 500.0f) {
                if (sms < m1_ms_per_tok * 2.2f) {
                    m1_ms_per_tok = 0.80f * m1_ms_per_tok + 0.20f * sms;
                    m1_drift_strikes = 0;
                } else if (++m1_drift_strikes >= 2) {
                    // Sustained thermal throttling (> 2.2x cold baseline): re-anchor M=1 baseline
                    m1_ms_per_tok = sms;
                    m1_drift_strikes = 0;
                }
            }
        }
        if (enabled && m1_cooldown > 0 && --m1_cooldown == 0) {
            use_spec = true;
            cur_k = (max_k >= 6) ? max_k : std::min(max_k, 2);
            ema_acc = (max_k >= 6) ? 1.10f : 0.85f;
            ema_step_ms = k_ms[cur_k];
            ema_emitted = 1.0f + ema_acc;
            steps_in_mode = 0;
        }
    }

    // Re-enable speculative decoding immediately on phase transitions (e.g. closing </think>
    // into code/tool-call JSON) where draft acceptance typically jumps sharply.
    void notify_phase_transition() {
        if (!enabled) return;
        m1_backoff = 10;
        if (!use_spec) {
            use_spec = true;
            m1_cooldown = 0;
            cur_k = (max_k >= 6) ? max_k : std::min(max_k, 3);
            ema_acc = 1.0f;
            ema_step_ms = k_ms[cur_k];
            ema_emitted = 2.0f;
            steps_in_mode = 0;
        }
    }
};

// Task 9: In-Graph MoE Cache /health & /metrics snapshot helper.
struct MoeCacheHealthInfo {
    bool     enabled = false;
    bool     zero_copy = false;
    int      slots = 0;
    double   vram_mib = 0.0;
    uint64_t total_hits = 0;
    uint64_t total_misses = 0;
    uint64_t total_fill_bytes = 0;
    uint64_t total_tokens = 0;

    double hit_rate() const {
        const uint64_t tot = total_hits + total_misses;
        return (tot > 0) ? (static_cast<double>(total_hits) / static_cast<double>(tot)) : 0.0;
    }
    double h2d_mib_per_tok() const {
        return (total_tokens > 0)
            ? ((static_cast<double>(total_fill_bytes) / (1024.0 * 1024.0)) / static_cast<double>(total_tokens))
            : 0.0;
    }
};

inline void append_moe_cache_health_json(nlohmann::json& j, const MoeCacheHealthInfo& info) {
    j["moe_cache_enabled"]         = info.enabled;
    j["moe_cache_zero_copy"]       = info.zero_copy;
    j["moe_cache_slots"]           = info.slots;
    j["moe_cache_vram_mib"]        = std::round(info.vram_mib * 10.0) / 10.0;
    j["moe_cache_hit_rate"]        = std::round(info.hit_rate() * 10000.0) / 10000.0;
    j["moe_cache_h2d_mib_per_tok"] = std::round(info.h2d_mib_per_tok() * 1000.0) / 1000.0;
}

inline std::string classify_prefix_miss_reason(
    size_t hist_size,
    size_t raw_lcp,
    size_t prefix_hit,
    bool swa_clamped,
    bool photon_cleared,
    bool reuse_failed,
    bool session_switched = false,
    bool host_restored = false)
{
    if (prefix_hit > 0) {
        if (host_restored) {
            return swa_clamped ? "hit_host_swa_clamped" : "hit_host_restore";
        }
        return swa_clamped ? "hit_swa_clamped" : "hit";
    }
    if (hist_size == 0) return "cold_empty";
    if (session_switched) return "session_switched";
    if (photon_cleared) return "photon_min_tokens";
    if (reuse_failed) return "swa_window_miss";
    return "mismatch_at_" + std::to_string(raw_lcp);
}

struct MediaOmitAlignment {
    bool matched = false;
    size_t hist_end = 0;    // position in `hist` to rewind the GPU slot to
    size_t prompt_end = 0;  // corresponding position in `prompt` (effective prefix_hit)
    int64_t delta = 0;      // prompt_end - hist_end (< 0, net tokens removed by media omission)
};

// Detects client-side historical image/video pruning (e.g. OMP's `[1 image omitted: provider]`)
// in fixed-frame mode: an older visual block well before the SWA window was replaced by a short
// text stub while the entire recent verbatim tail (`verify_tail` >= 4,096 tokens, >= 2x SWA)
// remains bit-for-bit identical (shifted left by `delta < 0`).
inline MediaOmitAlignment find_media_omission_suffix_alignment(
    const std::vector<int64_t>& hist,
    const std::vector<int64_t>& prompt,
    size_t raw_lcp,
    int vocab_size,
    size_t ck_raw = 0,
    size_t min_prefix_tokens = 1024,
    size_t verify_tail = 4096,
    size_t max_shift = 16384)
{
    MediaOmitAlignment res;
    constexpr size_t kProbeLen = 64;
    if (vocab_size <= 0 || raw_lcp < min_prefix_tokens ||
        hist.size() <= raw_lcp + verify_tail || prompt.size() <= min_prefix_tokens + verify_tail) {
        return res;
    }
    // Verify the deleted span starting at raw_lcp actually contains synthetic visual token IDs
    // (tid < 0 || tid >= vocab_size), so ordinary text edits never trigger suffix alignment.
    const size_t scan_end = std::min(hist.size(), raw_lcp + 512);
    size_t vis_cnt = 0;
    for (size_t i = raw_lcp; i < scan_end; ++i) {
        if (hist[i] < 0 || hist[i] >= static_cast<int64_t>(vocab_size)) {
            if (++vis_cnt >= 16) break;
        }
    }
    if (vis_cnt < 16) return res;

    auto try_anchor = [&](size_t anchor_h) -> bool {
        if (anchor_h < raw_lcp + verify_tail || anchor_h > hist.size() || anchor_h < kProbeLen) {
            return false;
        }
        const size_t lo_p = (anchor_h > max_shift)
            ? std::max(raw_lcp + verify_tail, anchor_h - max_shift)
            : (raw_lcp + verify_tail);
        if (anchor_h <= 16 || prompt.size() <= 1) return false;
        const size_t hi_p = std::min(prompt.size() - 1, anchor_h - 16);
        if (hi_p < lo_p || hi_p < kProbeLen) return false;

        const int64_t* probe = hist.data() + (anchor_h - kProbeLen);
        const int64_t p_first = probe[0];
        const int64_t p_last = probe[kProbeLen - 1];
        for (size_t p = hi_p; p >= lo_p; --p) {
            if (prompt[p - 1] == p_last && prompt[p - kProbeLen] == p_first) {
                bool probe_ok = true;
                for (size_t k = 1; k + 1 < kProbeLen; ++k) {
                    if (prompt[p - kProbeLen + k] != probe[k]) {
                        probe_ok = false;
                        break;
                    }
                }
                if (!probe_ok) {
                    if (p == lo_p) break;
                    continue;
                }
                // Verify the full `verify_tail` tokens immediately preceding `anchor_h`.
                bool tail_ok = true;
                for (size_t k = kProbeLen; k < verify_tail; ++k) {
                    if (prompt[p - 1 - k] != hist[anchor_h - 1 - k]) {
                        tail_ok = false;
                        break;
                    }
                }
                if (!tail_ok) {
                    if (p == lo_p) break;
                    continue;
                }
                const int64_t delta = static_cast<int64_t>(p) - static_cast<int64_t>(anchor_h);
                size_t h_end = anchor_h;
                size_t p_end = p;
                while (h_end < hist.size() && p_end + 1 < prompt.size() &&
                       hist[h_end] == prompt[p_end]) {
                    ++h_end;
                    ++p_end;
                }
                res.matched = true;
                res.hist_end = h_end;
                res.prompt_end = p_end;
                res.delta = delta;
                return true;
            }
            if (p == lo_p) break;
        }
        return false;
    };

    if (ck_raw >= raw_lcp + verify_tail && ck_raw <= hist.size() && try_anchor(ck_raw)) {
        return res;
    }
    (void)try_anchor(hist.size());
    return res;
}

// Detect degenerate periodic token loops at the tail of `ids` (periods 1..16):
// - Period 1: >= 12 identical tokens in a row (avoids false positives on normal indentation)
// - Period 2: >= 10 alternating tokens (5 full cycles, e.g. `.\n\n` x 5)
// - Period 3..16: >= 4 full identical cycles and >= 20 total tokens
// Generalized degenerate periodic token-loop detector (periods 1..16).
// Thresholds are set high enough that valid code literals (e.g. 6-tuples like
// `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)` where BPE splits `"0.0, "` into 5 tokens,
// 16-element zero/hex arrays, markdown tables, ASCII dividers, or repeated
// boilerplate lines) never false-trigger mid-tool-call or mid-thought, while
// genuine degenerate loops still terminate promptly.
// Runtime opt-out: NEFON_NO_REPEAT_LOOP_BREAK=1.
template <typename IntT>
inline bool has_token_repeat_loop_impl(const IntT* ids, size_t n) {
    static const bool disabled = []() {
        const char* s = std::getenv("NEFON_NO_REPEAT_LOOP_BREAK");
        return (s != nullptr) && (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0);
    }();
    if (disabled || n < 64) return false;
    for (size_t p = 1; p <= 16; ++p) {
        if (p == 2 && ids[n - 1] == ids[n - 2]) continue;
        const size_t need = (p <= 2) ? 64 : std::max<size_t>(96, p * 8);
        if (n < need) continue;
        bool ok = true;
        for (size_t k = p; k < need; ++k) {
            if (ids[n - 1 - k] != ids[n - 1 - (k % p)]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

inline bool has_token_repeat_loop(const std::vector<int64_t>& ids) {
    return has_token_repeat_loop_impl(ids.data(), ids.size());
}

inline bool has_token_repeat_loop(const std::vector<int32_t>& ids) {
    return has_token_repeat_loop_impl(ids.data(), ids.size());
}

inline bool has_token_repeat_loop(std::initializer_list<int64_t> ids) {
    return has_token_repeat_loop_impl(ids.begin(), ids.size());
}

// Pure-logic selection/dedup/eviction policy for Host-RAM LRU prefix snapshot caches.
// Protects active large threads (>= 16K tokens) from being evicted by short side/utility prompts.
struct HostPrefixMeta {
    uint64_t id = 0;
    uint64_t last_use_seq = 0;
    int cur_pos = 0;
    size_t bytes = 0;
};

inline size_t compute_token_lcp(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Returns index of an existing entry superseded by `new_hist` (direct continuation sharing
// >= 75% of the existing entry's tokens and >= min_lcp), or size_t(-1) if none.
inline size_t find_superseded_host_prefix(
    const std::vector<const std::vector<int64_t>*>& existing_hists,
    const std::vector<int64_t>& new_hist,
    size_t min_lcp = 512)
{
    size_t best_idx = static_cast<size_t>(-1);
    size_t best_lcp = 0;
    for (size_t i = 0; i < existing_hists.size(); ++i) {
        const auto* h = existing_hists[i];
        if (!h || h->empty()) continue;
        const size_t lcp = compute_token_lcp(*h, new_hist);
        if (lcp >= min_lcp && lcp * 4 >= h->size() * 3 && lcp > best_lcp) {
            best_lcp = lcp;
            best_idx = i;
        }
    }
    return best_idx;
}

// Weighted LRU victim selection: large contexts (>= 16K tokens) receive a +8-turn recency bonus
// over small side prompts so utility/title/tool calls never evict a long main conversation.
inline size_t select_host_prefix_eviction_victim(const std::vector<HostPrefixMeta>& entries) {
    if (entries.empty()) return static_cast<size_t>(-1);
    size_t victim = 0;
    auto eff_rank = [](const HostPrefixMeta& m) -> uint64_t {
        return m.last_use_seq + (m.cur_pos >= 16384 ? 8ULL : 0ULL);
    };
    uint64_t best_rank = eff_rank(entries[0]);
    for (size_t i = 1; i < entries.size(); ++i) {
        const uint64_t r = eff_rank(entries[i]);
        if (r < best_rank || (r == best_rank && entries[i].cur_pos < entries[victim].cur_pos)) {
            best_rank = r;
            victim = i;
        }
    }
    return victim;
}

} // namespace hf
