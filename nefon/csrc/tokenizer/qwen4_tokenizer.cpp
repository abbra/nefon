#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace hf {

namespace {

// Exact Qwen4 BPE pre-tokenization regex from tokenization_qwen4.py
static constexpr const char* QWEN4_PAT_STR =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static std::string base64_decode(std::string_view in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

} // namespace

Qwen4Tokenizer::~Qwen4Tokenizer() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
}

void Qwen4Tokenizer::load(const std::string& model_dir) {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
    encoder_.clear();
    decoder_.clear();
    is_special_.clear();
    specials_.clear();

    // 1. Compile PCRE2 UTF-8 / UCP regex + JIT
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(QWEN4_PAT_STR),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroff, nullptr);
    if (!regex_) {
        throw std::runtime_error("Qwen4Tokenizer: PCRE2 compile failed at offset " + std::to_string(erroff));
    }
    pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE);

    // 2. Load tiktoken.model (248,044 base BPE ranks)
    std::string tk_path = model_dir + "/tiktoken.model";
    std::ifstream tkf(tk_path);
    if (!tkf) {
        throw std::runtime_error("Qwen4Tokenizer: cannot open " + tk_path);
    }

    decoder_.resize(vocab_size_);
    is_special_.assign(vocab_size_, false);
    encoder_.reserve(vocab_size_ * 2);

    std::string line;
    int max_id = 0;
    int base_count = 0;
    while (std::getline(tkf, line)) {
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw = base64_decode(std::string_view(line.data(), sp));
        int32_t rank = std::stoi(line.substr(sp + 1));
        if (rank >= static_cast<int32_t>(decoder_.size())) {
            decoder_.resize(rank + 1);
            is_special_.resize(rank + 1, false);
        }
        encoder_[raw] = rank;
        decoder_[rank] = std::move(raw);
        if (rank > max_id) max_id = rank;
        ++base_count;
    }

    // 3. Load special tokens from tokenizer_config.json
    std::string cfg_path = model_dir + "/tokenizer_config.json";
    std::ifstream cf(cfg_path);
    if (!cf) {
        throw std::runtime_error("Qwen4Tokenizer: cannot open " + cfg_path);
    }
    auto j = nlohmann::json::parse(cf);
    if (j.contains("added_tokens_decoder")) {
        for (auto it = j["added_tokens_decoder"].begin(); it != j["added_tokens_decoder"].end(); ++it) {
            int32_t id = std::stoi(it.key());
            std::string content = it.value().at("content").get<std::string>();
            if (id >= static_cast<int32_t>(decoder_.size())) {
                decoder_.resize(id + 1);
                is_special_.resize(id + 1, false);
            }
            decoder_[id] = content;
            is_special_[id] = true;
            specials_.emplace_back(content, id);
            if (content == "<|endoftext|>") eot_id_ = id;
            else if (content == "<|im_start|>") im_start_id_ = id;
            else if (content == "<|im_end|>") { im_end_id_ = id; eos_id_ = id; }
            else if (content == "<think>") think_o_id_ = id;
            else if (content == "</think>") think_c_id_ = id;
            if (id > max_id) max_id = id;
        }
    }
    vocab_size_ = std::max(vocab_size_, max_id + 1);

    // Sort specials longest-first so greedy scan matches longest token cleanly
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "[Tokenizer] Loaded %d base BPE tokens + %zu special tokens (pure C++20 PCRE2)\n",
                 base_count, specials_.size());
}

void Qwen4Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const {
    if (piece.empty()) return;

    // Fast path: whole piece already in vocab!
    auto full_it = encoder_.find(std::string(piece));
    if (full_it != encoder_.end()) {
        out.push_back(full_it->second);
        return;
    }

    // Standard tiktoken byte-pair merge over boundary indices [0, 1, ..., N]
    constexpr int32_t INF_RANK = std::numeric_limits<int32_t>::max();
    const size_t n = piece.size();
    std::string key;

    // Fast O(N log N) doubly-linked list + min-heap for long unbroken pieces (base64, minified JS/URLs)
    // Produces 100% bit-exact identical merges (tie-broken by leftmost start position) to the O(N^2) loop!
    if (n > 128) {
        struct Node {
            size_t start;
            size_t end;
            int32_t prev;
            int32_t next;
            int32_t rank;
            bool alive;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {i, i + 1, static_cast<int32_t>(i) - 1,
                        (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1, INF_RANK, true};
        }
        auto pair_rank_idx = [&](int32_t idx) -> int32_t {
            if (idx < 0 || !nodes[idx].alive) return INF_RANK;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) return INF_RANK;
            key.assign(piece.data() + nodes[idx].start, nodes[nx].end - nodes[idx].start);
            auto it = encoder_.find(key);
            return (it != encoder_.end()) ? it->second : INF_RANK;
        };
        struct HeapItem {
            int32_t rank;
            int32_t idx;
            bool operator>(const HeapItem& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (idx > o.idx);
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t i = 0; i + 1 < n; ++i) {
            int32_t r = pair_rank_idx(static_cast<int32_t>(i));
            nodes[i].rank = r;
            if (r != INF_RANK) pq.push({r, static_cast<int32_t>(i)});
        }
        while (!pq.empty()) {
            auto [r, idx] = pq.top();
            pq.pop();
            if (!nodes[idx].alive || nodes[idx].rank != r) continue;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) continue;

            // Merge `idx` and `nx`
            nodes[idx].end = nodes[nx].end;
            nodes[nx].alive = false;
            int32_t nnx = nodes[nx].next;
            nodes[idx].next = nnx;
            if (nnx >= 0) nodes[nnx].prev = idx;

            // Recompute pair ranks for `prev` and `idx`
            int32_t pv = nodes[idx].prev;
            if (pv >= 0 && nodes[pv].alive) {
                int32_t pr = pair_rank_idx(pv);
                nodes[pv].rank = pr;
                if (pr != INF_RANK) pq.push({pr, pv});
            }
            int32_t nr = pair_rank_idx(idx);
            nodes[idx].rank = nr;
            if (nr != INF_RANK) pq.push({nr, idx});
        }
        for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
            key.assign(piece.data() + nodes[cur].start, nodes[cur].end - nodes[cur].start);
            auto it = encoder_.find(key);
            if (it != encoder_.end()) out.push_back(it->second);
        }
        return;
    }

    struct Part { size_t start; int32_t rank; };
    std::vector<Part> parts(n + 1);
    for (size_t i = 0; i <= n; ++i) parts[i] = {i, INF_RANK};

    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return INF_RANK;
        key.assign(piece.data() + parts[idx].start, parts[idx + 2].start - parts[idx].start);
        auto it = encoder_.find(key);
        return (it != encoder_.end()) ? it->second : INF_RANK;
    };

    for (size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts.size() > 2) {
        int32_t best_rank = INF_RANK;
        size_t best_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_idx = i;
            }
        }
        if (best_rank == INF_RANK) break;

        // Merge parts[best_idx] and parts[best_idx + 1] by erasing boundary best_idx + 1
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        if (best_idx > 0) parts[best_idx - 1].rank = pair_rank(best_idx - 1);
        parts[best_idx].rank = pair_rank(best_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        key.assign(piece.data() + parts[i].start, parts[i + 1].start - parts[i].start);
        auto it = encoder_.find(key);
        if (it != encoder_.end()) {
            out.push_back(it->second);
        }
    }
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<int64_t>& out) const {
    if (text.empty()) return;
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(regex_, nullptr);
    PCRE2_SIZE offset = 0;
    const PCRE2_SIZE len = text.size();
    const PCRE2_SPTR subj = reinterpret_cast<PCRE2_SPTR>(text.data());

    while (offset < len) {
        int rc = pcre2_match(regex_, subj, len, offset, 0, md, nullptr);
        if (rc < 0) {
            // Fallback single byte if invalid UTF-8 byte appears
            bpe_encode_piece(text.substr(offset, 1), out);
            ++offset;
            continue;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        PCRE2_SIZE m0 = ov[0], m1 = ov[1];
        if (m0 > offset) {
            bpe_encode_piece(text.substr(offset, m0 - offset), out);
        }
        if (m1 > m0) {
            bpe_encode_piece(text.substr(m0, m1 - m0), out);
            offset = m1;
        } else {
            ++offset;
        }
    }
    pcre2_match_data_free(md);
}

std::vector<int64_t> Qwen4Tokenizer::tokenize_segment(std::string_view text, bool allow_special) const {
    std::vector<int64_t> out;
    if (text.empty()) return out;

    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }

    // Scan for earliest occurrence of any special token
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;

        for (const auto& [sp_str, sp_id] : specials_) {
            size_t found = text.find(sp_str, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && sp_str.size() > best_len)) {
                    best_pos = found;
                    best_len = sp_str.size();
                    best_id = sp_id;
                }
            }
        }

        if (best_pos == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int64_t id : ids) {
        if (id >= 0 && id < static_cast<int64_t>(decoder_.size())) {
            if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) continue;
            out += decoder_[static_cast<size_t>(id)];
        }
    }
    return out;
}

std::string Qwen4Tokenizer::decode_one(int64_t id, bool skip_special_tokens) const {
    if (id < 0 || id >= static_cast<int64_t>(decoder_.size())) return {};
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return {};
    return decoder_[static_cast<size_t>(id)];
}

// ============================================================================
// Streaming UTF-8 incomplete-sequence buffer
// ============================================================================
std::string Utf8StreamDecoder::push(std::string_view bytes) {
    pending_.append(bytes.data(), bytes.size());
    size_t valid_end = 0;
    size_t i = 0;
    while (i < pending_.size()) {
        const unsigned char c = static_cast<unsigned char>(pending_[i]);
        size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else {
            // A stray continuation byte is not the start of anything. Emitting it put
            // invalid UTF-8 into the response text, and the JSON serializer refused
            // the whole reply (HTTP 500).
            pending_.erase(i, 1);
            continue;
        }

        if (i + need > pending_.size()) break; // incomplete trailing codepoint -> hold in pending_
        i += need;
        valid_end = i;
    }
    std::string emit = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return emit;
}

std::string Utf8StreamDecoder::flush() {
    // push() only ever holds back an incomplete trailing codepoint. A generation that
    // stopped in the middle of one leaves bytes that are not text: drop them.
    pending_.clear();
    return std::string();
}

} // namespace hf
