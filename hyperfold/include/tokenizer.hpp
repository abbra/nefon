#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct pcre2_real_code_8;
typedef struct pcre2_real_code_8 pcre2_code_8;

namespace hf {

// 100% Pure C++20 Qwen4 BPE Tokenizer (zero Python at runtime).
// Loads tiktoken.model (248,044 base BPE ranks) + tokenizer_config.json (276 special tokens)
// and pre-tokenizes with PCRE2 UTF-8/UCP matching tokenization_qwen4.py bit-for-bit.
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;
    ~Qwen4Tokenizer();

    Qwen4Tokenizer(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer& operator=(const Qwen4Tokenizer&) = delete;

    void load(const std::string& model_dir);

    // Matches Qwen4Tokenizer.tokenize_segment(text, allow_special)
    std::vector<int64_t> tokenize_segment(std::string_view text, bool allow_special = false) const;

    // Decode token IDs to UTF-8 string
    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_one(int64_t id, bool skip_special_tokens = false) const;

    int64_t eos_token_id() const { return eos_id_; }       // <|im_end|> = 248046
    int64_t eot_token_id() const { return eot_id_; }       // <|endoftext|> = 248044
    int64_t im_start_id()  const { return im_start_id_; }  // 248045
    int64_t im_end_id()    const { return im_end_id_; }    // 248046
    int64_t think_open_id()  const { return think_o_id_; } // 248068
    int64_t think_close_id() const { return think_c_id_; } // 248069
    int vocab_size() const { return vocab_size_; }

    bool is_stop_token(int64_t id) const {
        return id == im_end_id_ || id == eot_id_;
    }

private:
    void bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int64_t>& out) const;

    std::unordered_map<std::string, int32_t> encoder_;
    std::vector<std::string> decoder_;
    std::vector<bool> is_special_;

    // Special tokens sorted longest-first for greedy literal scan when allow_special == true
    std::vector<std::pair<std::string, int32_t>> specials_;
    pcre2_code_8* regex_ = nullptr;

    int vocab_size_ = 248320;
    int64_t eot_id_ = 248044;
    int64_t im_start_id_ = 248045;
    int64_t im_end_id_ = 248046;
    int64_t eos_id_ = 248046;
    int64_t think_o_id_ = 248068;
    int64_t think_c_id_ = 248069;
};

// Streaming UTF-8 decoder: buffers incomplete trailing UTF-8 byte sequences across token boundaries.
class Utf8StreamDecoder {
public:
    std::string push(std::string_view bytes);
    std::string flush();
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

} // namespace hf
