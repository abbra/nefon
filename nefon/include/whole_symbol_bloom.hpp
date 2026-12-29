#pragma once

// ============================================================================
// Fixed-Size O(1) Whole-Symbol Bloom Spill Guard for PHOTON-DSA & Fixed-Frame KV
//
// Tracks whole identifiers, keys, numbers, and rare bindings that were
// compressed by PHOTON-DSA or evicted into `[gist]` by Fixed-Frame Global KV.
//
// Memory footprint: strictly O(1) per slot (default 256 B = 2,048 bits + 16 B
// stats, plus coalesced compressed-range intervals).
//
// On Turn 2+, querying the new user turn's symbols takes microseconds:
//   - No Bloom hit -> WITHIN_CAPACITY (keep 99%+ KV prefix hit, 0 extra work).
//   - Bloom hit or saturation fuse (>50% fill) -> CAPACITY_EXCEEDED:
//     verify against exact compressed ranges in host RAM (filtering Bloom false
//     positives at zero GPU cost) and escalate only the matched verbatim spans
//     for rehydration (`[recalled]`) or PHOTON exact-pinning.
//
// Zero external dependencies (C++20 STL only).
// Runtime opt-out: NEFON_NO_BLOOM_SPILL=1.
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {

inline bool bloom_spill_guard_enabled() {
    const char* s = std::getenv("NEFON_NO_BLOOM_SPILL");
    return (s == nullptr) || (std::strcmp(s, "1") != 0 && std::strcmp(s, "true") != 0);
}

enum class SpillStatus {
    WithinCapacity = 0,
    CapacityExceeded = 1,
};

inline const char* spill_status_name(SpillStatus st) noexcept {
    return (st == SpillStatus::CapacityExceeded) ? "CAPACITY_EXCEEDED" : "WITHIN_CAPACITY";
}

struct SpillDecision {
    SpillStatus status = SpillStatus::WithinCapacity;
    bool should_escalate = false;
    bool evicted_symbol_hit = false;
    bool bloom_saturated = false;
    float bloom_fill_ratio = 0.0f;
    uint32_t evicted_symbol_count = 0;
    std::vector<std::string> matched_symbols;
};

namespace bloom_detail {

inline uint64_t fnv1a_64(std::string_view s, uint64_t seed) noexcept {
    uint64_t h = seed;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

inline bool is_common_stopword(std::string_view lower) noexcept {
    static constexpr std::array<std::string_view, 48> kStops = {
        "about", "after", "again", "before", "being", "between", "break", "catch",
        "class", "const", "continue", "could", "default", "delete", "double", "empty",
        "export", "false", "float", "function", "import", "include", "inline", "namespace",
        "other", "override", "private", "public", "return", "should", "signed", "sizeof",
        "static", "string", "struct", "switch", "template", "their", "there", "these",
        "those", "through", "typedef", "typename", "unsigned", "vector", "where", "which"
    };
    return std::binary_search(kStops.begin(), kStops.end(), lower);
}

} // namespace bloom_detail

inline std::string normalize_whole_symbol(std::string_view raw) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        out.push_back(static_cast<char>(c));
    }
    return out;
}

// Extract whole salient symbols (identifiers, snake_case/camelCase/kebab-case names,
// file paths/names like `src/foo/bar.cpp` or `app.py` plus their basenames, hex/UUIDs,
// numeric literals >= 4 chars, and non-stopword domain words >= 5 chars) from UTF-8/ASCII
// text. Never emits overlapping n-grams.
inline std::vector<std::string> extract_whole_symbols(std::string_view text, size_t max_symbols = 512) {
    std::vector<std::string> out;
    if (text.empty() || max_symbols == 0) return out;
    std::unordered_set<std::string> seen;
    seen.reserve(std::min<size_t>(max_symbols, 256));

    auto is_alnum = [](unsigned char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    auto is_sym_char = [&](unsigned char c) noexcept {
        return is_alnum(c) || c == '_' || c == '-';
    };
    auto is_path_sep = [](unsigned char c) noexcept {
        return c == '/' || c == '.';
    };

    const size_t n = text.size();
    size_t i = 0;
    while (i < n && out.size() < max_symbols) {
        while (i < n && !is_alnum(static_cast<unsigned char>(text[i]))) ++i;
        if (i >= n) break;
        const size_t start = i;
        bool has_digit = false;
        bool has_sep = false;
        bool has_path = false;
        bool has_slash = false;
        bool has_upper_after_lower = false;
        bool prev_lower = false;
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (is_sym_char(c)) {
                if (c >= '0' && c <= '9') has_digit = true;
                if (c == '_' || c == '-') has_sep = true;
                if (prev_lower && c >= 'A' && c <= 'Z') has_upper_after_lower = true;
                prev_lower = (c >= 'a' && c <= 'z');
                ++i;
            } else if (is_path_sep(c) && i + 1 < n && is_sym_char(static_cast<unsigned char>(text[i + 1]))) {
                has_path = true;
                if (c == '/') has_slash = true;
                prev_lower = false;
                ++i;
            } else {
                break;
            }
        }
        size_t end = i;
        while (end > start && !is_alnum(static_cast<unsigned char>(text[end - 1]))) --end;
        const size_t len = end - start;
        if (len < 4 || len > 128) continue;

        const bool structured = has_sep || has_digit || has_upper_after_lower || has_path;
        if (!structured && len < 5) continue;

        std::string norm = normalize_whole_symbol(text.substr(start, len));
        if (!structured && bloom_detail::is_common_stopword(norm)) continue;

        if (seen.insert(norm).second) {
            out.push_back(norm);
        }
        // For slash-separated file paths (e.g. `src/world/bamboo.py`), also emit the basename
        // (`bamboo.py`) so queries referencing either the full path or basename match cleanly.
        if (has_slash && out.size() < max_symbols) {
            const size_t sl = norm.rfind('/');
            if (sl != std::string::npos && sl + 1 < norm.size()) {
                std::string base = norm.substr(sl + 1);
                if (base.size() >= 4 && seen.insert(base).second) {
                    out.push_back(std::move(base));
                }
            }
        }
    }
    return out;
}

// Extract distinct file paths/filenames (preserving original case, ordered most-recent-last)
// suitable for compact active-workspace file ledgers in Fixed-Frame `[recalled]`.
inline std::vector<std::string> extract_recent_file_paths(std::string_view text, size_t max_paths = 16) {
    std::vector<std::string> ordered;
    if (text.empty() || max_paths == 0) return ordered;
    auto is_alnum = [](unsigned char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    auto is_body = [&](unsigned char c) noexcept {
        return is_alnum(c) || c == '_' || c == '-' || c == '/' || c == '.';
    };
    auto is_alpha = [](unsigned char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };

    const size_t n = text.size();
    std::vector<std::string> all_hits;
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(text[i]);
        if (!(is_alnum(c0) || c0 == '.' || c0 == '/')) { ++i; continue; }
        const size_t start = i;
        while (i < n && is_body(static_cast<unsigned char>(text[i]))) ++i;
        size_t end = i;
        while (end > start && !is_alnum(static_cast<unsigned char>(text[end - 1]))) --end;
        if (end <= start + 3 || end - start > 120) continue;
        std::string_view tok = text.substr(start, end - start);
        // Reject URLs (`http://`, `https://`, `//host/...`) and pure version numbers (`1.2.3`).
        if ((start >= 1 && text[start - 1] == ':') ||
            (start >= 3 && text.substr(start - 3, 3) == "://") ||
            tok.find("//") != std::string_view::npos) continue;
        if (tok.find("..") != std::string_view::npos && tok.find('/') == std::string_view::npos) continue;
        const size_t dot = tok.rfind('.');
        const size_t sl = tok.rfind('/');
        if (dot == std::string_view::npos || dot == 0 || dot + 1 >= tok.size()) continue;
        if (sl != std::string_view::npos && dot < sl) continue; // dot only in dir name, no file extension
        const size_t ext_len = tok.size() - (dot + 1);
        if (ext_len < 1 || ext_len > 8) continue;
        bool ext_has_alpha = false;
        bool ext_all_alnum = true;
        for (size_t k = dot + 1; k < tok.size(); ++k) {
            const unsigned char ec = static_cast<unsigned char>(tok[k]);
            if (is_alpha(ec)) ext_has_alpha = true;
            if (!is_alnum(ec)) ext_all_alnum = false;
        }
        if (!ext_has_alpha || !ext_all_alnum) continue;
        // Require at least one alpha before the dot (excludes `0.5f`, `1.0e5`)
        bool stem_has_alpha = false;
        for (size_t k = (sl == std::string_view::npos ? 0 : sl + 1); k < dot; ++k) {
            if (is_alpha(static_cast<unsigned char>(tok[k]))) { stem_has_alpha = true; break; }
        }
        if (!stem_has_alpha) continue;
        all_hits.emplace_back(tok);
    }

    // Deduplicate from most-recent backward so the latest paths always survive.
    std::unordered_set<std::string> seen;
    for (size_t ri = all_hits.size(); ri > 0 && ordered.size() < max_paths; --ri) {
        const std::string& p = all_hits[ri - 1];
        std::string key = normalize_whole_symbol(p);
        if (seen.insert(key).second) {
            ordered.push_back(p);
        }
    }
    std::reverse(ordered.begin(), ordered.end());
    return ordered;
}

// Fixed-size O(1) whole-symbol Bloom filter + saturation fuse + coalesced compressed spans.
class WholeSymbolBloom {
public:
    static constexpr size_t kDefaultBytes = 256; // 2,048 bits
    static constexpr int kDefaultHashes = 4;
    static constexpr float kDefaultSaturation = 0.50f;

    explicit WholeSymbolBloom(
        size_t bloom_bytes = kDefaultBytes,
        int num_hashes = kDefaultHashes,
        float saturation_threshold = kDefaultSaturation)
        : bloom_bytes_(std::max<size_t>(64, bloom_bytes)),
          num_bits_(std::max<size_t>(64, bloom_bytes) * 8ULL),
          num_hashes_(std::clamp(num_hashes, 2, 8)),
          saturation_threshold_(std::clamp(saturation_threshold, 0.10f, 0.90f)),
          bits_(std::max<size_t>(64, bloom_bytes), 0u) {}

    void clear() {
        std::fill(bits_.begin(), bits_.end(), 0u);
        evicted_symbol_count_ = 0;
        compressed_token_count_ = 0;
        bloom_saturated_ = false;
        compressed_ranges_.clear();
    }

    size_t bloom_bytes() const noexcept { return bloom_bytes_; }
    size_t num_bits() const noexcept { return num_bits_; }
    uint32_t evicted_symbol_count() const noexcept { return evicted_symbol_count_; }
    int compressed_token_count() const noexcept { return compressed_token_count_; }
    bool bloom_saturated() const noexcept { return bloom_saturated_; }
    bool has_evictions() const noexcept {
        return evicted_symbol_count_ > 0 || !compressed_ranges_.empty() || bloom_saturated_;
    }

    const std::vector<std::pair<int, int>>& compressed_ranges() const noexcept {
        return compressed_ranges_;
    }

    void add_compressed_range(int begin, int end) {
        if (end <= begin) return;
        compressed_token_count_ += (end - begin);
        if (!compressed_ranges_.empty() && compressed_ranges_.back().second == begin) {
            compressed_ranges_.back().second = end;
        } else {
            compressed_ranges_.emplace_back(begin, end);
        }
    }

    size_t popcount() const noexcept {
        size_t c = 0;
        for (uint8_t b : bits_) {
            c += static_cast<size_t>(__builtin_popcount(static_cast<unsigned int>(b)));
        }
        return c;
    }

    float fill_ratio() const noexcept {
        return (num_bits_ > 0) ? (static_cast<float>(popcount()) / static_cast<float>(num_bits_)) : 0.0f;
    }

    // Insert one whole normalized symbol. Returns true if at least one new bit was set.
    bool insert_symbol(std::string_view raw_symbol) {
        const std::string sym = normalize_whole_symbol(raw_symbol);
        if (sym.empty()) return false;
        uint64_t h1 = 0, h2 = 0;
        compute_hashes_(sym, h1, h2);
        bool set_new = false;
        for (int k = 0; k < num_hashes_; ++k) {
            const size_t bit = static_cast<size_t>((h1 + static_cast<uint64_t>(k) * h2) % num_bits_);
            const uint8_t mask = static_cast<uint8_t>(1u << (bit & 7u));
            uint8_t& byte = bits_[bit >> 3];
            if ((byte & mask) == 0u) {
                byte |= mask;
                set_new = true;
            }
        }
        if (set_new) {
            ++evicted_symbol_count_;
            if (fill_ratio() > saturation_threshold_) {
                bloom_saturated_ = true;
            }
        }
        return set_new;
    }

    // Insert all whole symbols extracted from `evicted_text`, optionally skipping
    // symbols that are already present in `kept_exact_symbols`.
    size_t insert_text(
        std::string_view evicted_text,
        const std::unordered_set<std::string>* kept_exact_symbols = nullptr,
        size_t max_symbols = 512)
    {
        const auto syms = extract_whole_symbols(evicted_text, max_symbols);
        size_t inserted = 0;
        for (const auto& s : syms) {
            if (kept_exact_symbols != nullptr && kept_exact_symbols->count(s) != 0) continue;
            if (insert_symbol(s)) ++inserted;
        }
        return inserted;
    }

    bool contains_symbol(std::string_view raw_symbol) const {
        const std::string sym = normalize_whole_symbol(raw_symbol);
        if (sym.empty()) return false;
        uint64_t h1 = 0, h2 = 0;
        compute_hashes_(sym, h1, h2);
        for (int k = 0; k < num_hashes_; ++k) {
            const size_t bit = static_cast<size_t>((h1 + static_cast<uint64_t>(k) * h2) % num_bits_);
            const uint8_t mask = static_cast<uint8_t>(1u << (bit & 7u));
            if ((bits_[bit >> 3] & mask) == 0u) return false;
        }
        return true;
    }

    // Evaluate whether `query_symbols` touch any evicted symbol (or saturated Bloom fuse).
    SpillDecision evaluate(const std::vector<std::string>& query_symbols) const {
        SpillDecision dec;
        dec.bloom_saturated = bloom_saturated_;
        dec.bloom_fill_ratio = fill_ratio();
        dec.evicted_symbol_count = evicted_symbol_count_;
        if (!has_evictions()) {
            return dec;
        }
        for (const auto& sym : query_symbols) {
            if (contains_symbol(sym)) {
                dec.evicted_symbol_hit = true;
                dec.matched_symbols.push_back(sym);
            }
        }
        if (dec.evicted_symbol_hit || dec.bloom_saturated) {
            dec.status = SpillStatus::CapacityExceeded;
            dec.should_escalate = true;
        }
        return dec;
    }

    SpillDecision evaluate_text(std::string_view query_text, size_t max_query_symbols = 64) const {
        if (!has_evictions()) return SpillDecision{};
        return evaluate(extract_whole_symbols(query_text, max_query_symbols));
    }

private:
    void compute_hashes_(std::string_view norm, uint64_t& h1, uint64_t& h2) const noexcept {
        h1 = bloom_detail::fnv1a_64(norm, 14695981039346656037ULL);
        h2 = bloom_detail::fnv1a_64(norm, 0x9e3779b97f4a7c15ULL);
        // Ensure h2 is odd and non-zero for full-cycle double hashing modulo power-of-2 / arbitrary m.
        h2 = (h2 | 1ULL) % num_bits_;
        if (h2 == 0) h2 = 1;
    }

    size_t bloom_bytes_ = kDefaultBytes;
    size_t num_bits_ = kDefaultBytes * 8ULL;
    int num_hashes_ = kDefaultHashes;
    float saturation_threshold_ = kDefaultSaturation;
    std::vector<uint8_t> bits_;
    uint32_t evicted_symbol_count_ = 0;
    int compressed_token_count_ = 0;
    bool bloom_saturated_ = false;
    std::vector<std::pair<int, int>> compressed_ranges_;
};

// Verify Bloom-matched symbols against exact raw token ranges `compressed_ranges`
// inside `tokens[0..num_tokens)`. Filters out Bloom false positives at zero GPU cost
// and returns coalesced exact `[tok_begin, tok_end)` spans (with `halo_tokens` context
// on each side) bounded by `max_total_tokens`.
template <typename DecodeFn>
inline std::vector<std::pair<int, int>> verify_and_locate_compressed_symbol_spans(
    const int64_t* tokens,
    int num_tokens,
    DecodeFn&& decode_one,
    const std::vector<std::pair<int, int>>& compressed_ranges,
    const std::vector<std::string>& matched_symbols,
    int halo_tokens = 96,
    int max_total_tokens = 2048)
{
    std::vector<std::pair<int, int>> raw_hits;
    if (!tokens || num_tokens <= 0 || compressed_ranges.empty() || matched_symbols.empty() || max_total_tokens <= 0) {
        return raw_hits;
    }

    std::vector<std::string> needles;
    needles.reserve(matched_symbols.size());
    for (const auto& s : matched_symbols) {
        std::string n = normalize_whole_symbol(s);
        if (!n.empty()) needles.push_back(std::move(n));
    }
    if (needles.empty()) return raw_hits;

    constexpr int kScanStep = 256;
    // Scan newest compressed ranges/chunks first so recent conversation hits (e.g. filenames
    // or edits from a few turns ago) always take priority over older system-prompt mentions
    // when `max_total_tokens` is tight.
    int acc_tokens = 0;
    for (size_t ri = compressed_ranges.size(); ri > 0 && acc_tokens < max_total_tokens; --ri) {
        const auto& r = compressed_ranges[ri - 1];
        const int r0 = std::clamp(r.first, 0, num_tokens);
        const int r1 = std::clamp(r.second, r0, num_tokens);
        for (int end = r1; end > r0 && acc_tokens < max_total_tokens; end -= kScanStep) {
            const int off = std::max(r0, end - kScanStep);
            // Overlap slightly across scan boundaries so identifiers straddling a 256-tok edge aren't split.
            const int ext_end = std::min(r1, end + 8);
            std::string chunk_text;
            chunk_text.reserve(static_cast<size_t>(ext_end - off) * 5);
            for (int ti = off; ti < ext_end; ++ti) {
                chunk_text += decode_one(tokens[ti]);
            }
            if (chunk_text.empty()) continue;
            // Lowercase chunk_text for fast substring check against normalized needles.
            for (char& ch : chunk_text) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            bool matched = false;
            for (const auto& nd : needles) {
                if (chunk_text.find(nd) != std::string::npos) {
                    matched = true;
                    break;
                }
            }
            if (matched) {
                const int hb = std::max(r0, off - halo_tokens);
                const int he = std::min(r1, end + halo_tokens);
                raw_hits.emplace_back(hb, he);
                acc_tokens += (he - hb);
            }
        }
    }

    if (raw_hits.empty()) return raw_hits;

    // Select spans in recency order (raw_hits is already newest-first!) up to `max_total_tokens`,
    // then sort & coalesce the selected intervals in ascending token order.
    std::vector<std::pair<int, int>> selected;
    int budget = max_total_tokens;
    for (const auto& iv : raw_hits) {
        if (budget <= 0) break;
        int len = iv.second - iv.first;
        if (len <= 0) continue;
        if (len > budget) {
            selected.emplace_back(iv.second - budget, iv.second);
            budget = 0;
        } else {
            selected.push_back(iv);
            budget -= len;
        }
    }
    std::sort(selected.begin(), selected.end());

    std::vector<std::pair<int, int>> merged;
    for (const auto& iv : selected) {
        if (merged.empty() || iv.first > merged.back().second) {
            merged.push_back(iv);
        } else if (iv.second > merged.back().second) {
            merged.back().second = iv.second;
        }
    }
    return merged;
}

} // namespace hf
