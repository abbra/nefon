#pragma once
// Pure C++20 ByteLevel BPE tokenizer, Engram n-gram hasher, and exact DeepSeek-V4.1 encoding.py chat formatter.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dsv41_config.hpp"

struct pcre2_real_code_8;

namespace hf {
namespace dsv41 {

struct Dsv41ToolCall {
    std::string id;
    std::string name;
    std::string namespace_name;
    std::string arguments_json;
};

struct Dsv41ContentBlock {
    std::string type; // "text" | "image" | "image_url" | "tool_result"
    std::string text;
    std::string image_source;
    std::string tool_use_id;
    std::vector<Dsv41ContentBlock> nested; // for tool_result with structured content
};

struct Dsv41ChatMessage {
    std::string role;    // system | user | assistant | tool | latest_reminder
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::string name;
    std::string task;                 // optional: action|query|authority|domain|title|read_url
    std::string tools_json;           // optional OpenAI tools JSON array attached to this message
    std::string response_format_json; // optional JSON schema / response_format object
    bool wo_eos = false;
    bool has_content_blocks = false;
    std::vector<Dsv41ToolCall> tool_calls;
    std::vector<Dsv41ContentBlock> content_blocks;
};

struct Dsv41ChatOptions {
    std::string thinking_mode = "thinking"; // "chat" | "thinking"
    int reasoning_effort = 75;              // 1..100 (<=0 -> default 75)
    bool drop_thinking = true;              // auto-disabled when any message has tools
    bool add_default_bos_token = true;
    bool add_generation_prompt = true;
    std::string tools_json;                 // optional top-level OpenAI tools JSON array
    std::string response_format_json;
};

struct Dsv41EncodedPrompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> special_spans; // byte ranges [start, end)
    std::vector<int32_t> token_ids;
    std::vector<std::string> image_sources;
    int system_prefix_tokens = 0; // exact token count immediately before the first real <|User|> token
};

class Dsv41Tokenizer {
public:
    Dsv41Tokenizer() = default;
    ~Dsv41Tokenizer();
    Dsv41Tokenizer(const Dsv41Tokenizer&) = delete;
    Dsv41Tokenizer& operator=(const Dsv41Tokenizer&) = delete;

    void load(const std::string& model_dir, const Dsv41Config& cfg);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::vector<int32_t> encode_ordinary_text(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token(int32_t id) const;

    // Exact DeepSeek-V4.1 encoding.py formatter with control-token boundary safety.
    Dsv41EncodedPrompt encode_chat(
        const std::vector<Dsv41ChatMessage>& messages,
        const Dsv41ChatOptions& opts = {}
    ) const;

    // Convenience parser matching encoding.py load_cases JSON (object with messages/tools/thinking_mode/reasoning_effort or array).
    Dsv41EncodedPrompt encode_chat_json(
        const std::string& json_str,
        const std::string& default_thinking_mode = "chat",
        bool add_generation_prompt = true
    ) const;

    // Parse reasoning_effort string ("none"/"minimal"/"low"/"medium"/"high"/"xhigh"/"max" or "1".."100").
    // Returns 1..100 (or 0 if "none" when out_disable_thinking is set to true).
    static int parse_reasoning_effort(const std::string& s, bool* out_disable_thinking = nullptr);

    // Serialize JSON string with Python json.dumps default separators (", ", ": "), ensure_ascii=False, preserving key order.
    static std::string to_py_json(const std::string& raw_json);

    // Backward-compatible wrapper around encode_chat().
    std::string format_chat(
        const std::vector<Dsv41ChatMessage>& messages,
        bool add_generation_prompt = true,
        bool enable_thinking = true,
        const std::string& tools_json_lines = "",
        int reasoning_effort_pct = 75
    ) const;

    void compute_engram_rows(
        const int32_t* all_tokens,
        int total_len,
        int eval_start,
        int eval_count,
        int64_t* out_rows
    ) const;

    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
    int compressed_vocab_size() const { return compressed_vocab_size_; }
    const std::vector<int32_t>& compressed_token_map() const { return compressed_map_; }
    const Dsv41EngramLayout& engram_layout() const { return engram_lay_; }
    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }
    int32_t image_token_id() const { return image_id_; }
    int32_t dsml_token_id() const { return dsml_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    bool is_special_token(int32_t id) const {
        return (id >= 0 && static_cast<size_t>(id) < is_special_.size()) ? (is_special_[static_cast<size_t>(id)] != 0) : false;
    }
    int32_t added_token_id(const std::string& text) const;

private:
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_raw_token_;
    std::vector<uint8_t> is_special_;
    std::vector<uint8_t> is_added_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> added_to_id_;
    std::unordered_map<uint64_t, int32_t> merge_ranks_;
    struct SpecialEntry {
        std::string text;
        int32_t id;
    };
    std::vector<SpecialEntry> specials_;
    std::vector<pcre2_real_code_8*> split_regexes_;

    Dsv41EngramLayout engram_lay_;
    std::vector<int32_t> compressed_map_;
    int compressed_vocab_size_ = 0;
    int32_t engram_pad_mapped_ = 0;
    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
    int32_t pad_id_ = 2;
    int32_t image_id_ = 129264;
    int32_t dsml_id_ = 128825;
    int32_t think_start_id_ = 128821;
    int32_t think_end_id_ = 128822;

    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const;
    void build_compressed_token_map(int32_t engram_pad_token_id);
};

} // namespace dsv41
} // namespace hf
