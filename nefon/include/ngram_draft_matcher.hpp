#pragma once

#include <cstdint>
#include <vector>

namespace hf {

// Lightweight O(1) 4-gram / 3-gram suffix matcher over prompt + generated tokens.
// Used by MuseGlimmer speculative decoding to fast-path long exact continuations
// (skipping the 9ms DFlash-2 draft pass) and splice verified continuations.
class NgramDraftMatcher {
public:
    explicit NgramDraftMatcher(size_t table_pow2 = 14)
        : mask_((size_t(1) << table_pow2) - 1),
          ht4_(size_t(1) << table_pow2, -1),
          ht3_(size_t(1) << table_pow2, -1) {}

    void reset() {
        tokens_.clear();
        std::fill(ht4_.begin(), ht4_.end(), -1);
        std::fill(ht3_.begin(), ht3_.end(), -1);
        cooldown_ = 0;
    }

    void reserve(size_t n) { tokens_.reserve(n); }

    void seed_prompt(const int64_t* ids, size_t n) {
        reset();
        reserve(n + 256);
        for (size_t i = 0; i < n; ++i) push_token(ids[i]);
    }

    void push_token(int64_t tok) {
        const int64_t pos = static_cast<int64_t>(tokens_.size());
        tokens_.push_back(tok);
        if (pos >= 3) {
            ht4_[hash4(tokens_[size_t(pos - 3)], tokens_[size_t(pos - 2)],
                       tokens_[size_t(pos - 1)], tok) & mask_] = pos;
        }
        if (pos >= 2) {
            ht3_[hash3(tokens_[size_t(pos - 2)], tokens_[size_t(pos - 1)], tok) & mask_] = pos;
        }
    }

    // Attempt to fill `out_block[1 .. B-1]` from a 4-gram match ending at `anchor_tok`.
    // Note: `anchor_tok` is NOT yet pushed into `tokens_` (it is the token at `tokens_.size()`).
    // Returns true if a 4-gram match with at least `min_avail` continuation tokens was found.
    bool try_match_fastpath(int64_t anchor_tok, int B, int64_t* out_block, int min_avail = 8) {
        if (cooldown_ > 0) {
            --cooldown_;
            return false;
        }
        const size_t n = tokens_.size();
        if (n < 3 || B < 2) return false;
        const int64_t t0 = tokens_[n - 3];
        const int64_t t1 = tokens_[n - 2];
        const int64_t t2 = tokens_[n - 1];
        const int64_t t3 = anchor_tok;
        const int64_t pos = ht4_[hash4(t0, t1, t2, t3) & mask_];
        if (pos < 3) return false;
        const size_t p = static_cast<size_t>(pos);
        if (p + size_t(min_avail) > n) return false;
        if (tokens_[p - 3] != t0 || tokens_[p - 2] != t1 ||
            tokens_[p - 1] != t2 || tokens_[p] != t3) {
            return false;
        }
        out_block[0] = anchor_tok;
        for (int j = 1; j < B; ++j) {
            const size_t src = p + size_t(j);
            out_block[j] = (src < n) ? tokens_[src] : anchor_tok;
        }
        return true;
    }

    // Flexible K-token lookup for multi-slot batched speculative verification.
    // Always writes `out_block[0] = anchor_tok` and returns `k` in `[1, max_k]`.
    int try_match_k(int64_t anchor_tok, int max_k, int64_t* out_block, int min_avail = 2) {
        out_block[0] = anchor_tok;
        if (cooldown_ > 0) {
            --cooldown_;
            return 1;
        }
        const size_t n = tokens_.size();
        if (n < 2 || max_k < 2) return 1;
        auto fill_from = [&](size_t p) -> int {
            const int avail = static_cast<int>(std::min<size_t>(size_t(max_k - 1), n - 1 - p));
            if (avail < min_avail) return 1;
            for (int j = 1; j <= avail; ++j) {
                out_block[j] = tokens_[p + size_t(j)];
            }
            return 1 + avail;
        };
        if (n >= 3) {
            const int64_t t0 = tokens_[n - 3];
            const int64_t t1 = tokens_[n - 2];
            const int64_t t2 = tokens_[n - 1];
            const int64_t pos4 = ht4_[hash4(t0, t1, t2, anchor_tok) & mask_];
            if (pos4 >= 3) {
                const size_t p = static_cast<size_t>(pos4);
                if (p + 1 < n && tokens_[p - 3] == t0 && tokens_[p - 2] == t1 &&
                    tokens_[p - 1] == t2 && tokens_[p] == anchor_tok) {
                    const int k = fill_from(p);
                    if (k > 1) return k;
                }
            }
        }
        const int64_t t0 = tokens_[n - 2];
        const int64_t t1 = tokens_[n - 1];
        const int64_t pos3 = ht3_[hash3(t0, t1, anchor_tok) & mask_];
        if (pos3 >= 2) {
            const size_t p = static_cast<size_t>(pos3);
            if (p + 1 < n && tokens_[p - 2] == t0 && tokens_[p - 1] == t1 && tokens_[p] == anchor_tok) {
                return fill_from(p);
            }
        }
        return 1;
    }

    // If DFlash-2 already drafted `out_block[1..B-1]`, check if a 3-gram match
    // agrees with `out_block[1]` and has at least `min_avail` tokens; if so,
    // splice the tail `out_block[2..B-1]` from history. Returns true if spliced.
    bool try_splice_tail(int64_t anchor_tok, int B, int64_t* out_block, int min_avail = 4) const {
        const size_t n = tokens_.size();
        if (n < 2 || B < 3) return false;
        const int64_t t0 = tokens_[n - 2];
        const int64_t t1 = tokens_[n - 1];
        const int64_t t2 = anchor_tok;
        const int64_t pos = ht3_[hash3(t0, t1, t2) & mask_];
        if (pos < 2) return false;
        const size_t p = static_cast<size_t>(pos);
        if (p + size_t(min_avail) > n) return false;
        if (tokens_[p - 2] != t0 || tokens_[p - 1] != t1 || tokens_[p] != t2) return false;
        if (tokens_[p + 1] != out_block[1]) return false;
        for (int j = 2; j < B; ++j) {
            const size_t src = p + size_t(j);
            if (src < n) out_block[j] = tokens_[src];
        }
        return true;
    }

    void note_fastpath_result(int k_acc) {
        if (k_acc <= 1) cooldown_ = 3;
        else cooldown_ = 0;
    }

    size_t size() const { return tokens_.size(); }

private:
    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }
    static uint64_t hash3(int64_t a, int64_t b, int64_t c) {
        return mix64(uint64_t(a) * 0x9e3779b97f4a7c15ULL ^
                     uint64_t(b) * 0xbf58476d1ce4e5b9ULL ^
                     uint64_t(c));
    }
    static uint64_t hash4(int64_t a, int64_t b, int64_t c, int64_t d) {
        return mix64(hash3(a, b, c) ^ (uint64_t(d) * 0x94d049bb133111ebULL));
    }

    size_t mask_;
    std::vector<int64_t> tokens_;
    std::vector<int64_t> ht4_;
    std::vector<int64_t> ht3_;
    int cooldown_ = 0;
};

} // namespace hf
