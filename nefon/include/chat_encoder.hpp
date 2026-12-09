#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"
#include "tokenizer.hpp"

namespace hf {

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
};

struct ChatEncodeOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking = std::nullopt;
    std::string reasoning_effort; // "", "off", "low", "high", "xhigh"
    bool preserve_thinking = true;
};

// Pure C++20 port of encoding_qwen4.py (Qwen4ChatEncoder + ThinkSplit + tool_call parser).
class Qwen4ChatEncoder {
public:
    explicit Qwen4ChatEncoder(const Qwen4Tokenizer& tok) : tok_(tok) {}

    static std::string normalize_thinking_controls(
        std::optional<bool> enable_thinking,
        const std::string& reasoning_effort);

    std::vector<EncodeSegment> encode_segments(
        const nlohmann::json& messages,
        const nlohmann::json& tools,
        const ChatEncodeOptions& opts) const;

    std::vector<int64_t> render_tokens(
        const nlohmann::json& messages,
        const nlohmann::json& tools,
        const ChatEncodeOptions& opts) const;

    // Length in tokens of the leading run of `<|im_start|>system ... <|im_end|>\n` blocks
    // (reasoning-effort + tools + client system prompt): the prefix every turn of a session shares.
    size_t system_prefix_len(const int64_t* ids, size_t n) const;

    // Parse completed assistant text into OpenAI tool_calls JSON array (if <tool_call> tags present)
    // and clean content string. Supports optional tool JSON-schema type inference (matching qwen4_detector.py)
    // and globally unique call ID prefixes.
    static void parse_tool_calls(
        const std::string& content_raw,
        std::string& out_clean_content,
        nlohmann::json& out_tool_calls,
        const nlohmann::json& tools = nlohmann::json::array(),
        const std::string& id_prefix = "call_");

private:
    const Qwen4Tokenizer& tok_;
};

// Incremental <think>...</think> stream splitter (zero leaked partial closing tags).
class ThinkSplit {
public:
    explicit ThinkSplit(bool start_in_think = true);

    // Feed raw decoded delta, returns (reasoning_delta, content_delta) safe to emit immediately.
    std::pair<std::string, std::string> feed(const std::string& delta);

    // Flush held tail at end of generation.
    std::pair<std::string, std::string> finish();

private:
    size_t safe_len(const std::string& s) const;

    std::string full_;
    size_t sent_ = 0;
    bool in_think_ = true;
    size_t close_at_ = std::string::npos;
};

} // namespace hf
