#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace muse_glimmer {

struct MuseDraftEchoVote {
    int32_t token  = -1;
    float share    = 0.0f;
    int32_t token2 = -1;
    float share2   = 0.0f;
    float length   = 0.0f;
    float count    = 0.0f;
};

// Shared, immutable workspace/repo-wide suffix index for zero-KL speculative drafting.
// Indexes tokenized source files separated by sentinel `-1` (preventing cross-file bleed)
// into a bounded 4-gram table (`places4_`). Safe to share concurrently across all sessions.
class CorpusDraftIndex {
public:
    static constexpr int kReach = 32;
    static constexpr int kMaxHitsPerQuad = 32;

    static uint64_t quad_key(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = static_cast<uint32_t>(a);
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(b);
        h = (h * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint32_t>(c);
        h = (h * 0x94D049BB133111EBULL) ^ static_cast<uint32_t>(d);
        h ^= h >> 30;
        return h;
    }

    void clear() {
        tokens_.clear();
        places4_.clear();
        num_files_ = 0;
    }

    void add_tokens(const int64_t* ids, size_t n) {
        if (ids == nullptr || n < 4) return;
        const size_t base = tokens_.size();
        tokens_.reserve(base + n + 1);
        for (size_t i = 0; i < n; ++i) {
            tokens_.push_back(static_cast<int32_t>(ids[i]));
        }
        tokens_.push_back(-1); // file boundary sentinel
        for (size_t i = base + 3; i < base + n; ++i) {
            auto& vec = places4_[quad_key(tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], tokens_[i])];
            if (static_cast<int>(vec.size()) < kMaxHitsPerQuad) {
                vec.push_back(static_cast<int32_t>(i));
            }
        }
        ++num_files_;
    }

    bool empty() const { return tokens_.empty(); }
    size_t num_tokens() const { return tokens_.size(); }
    size_t num_files() const { return num_files_; }

    MuseDraftEchoVote ask(const int32_t* tail, int tail_len) const {
        MuseDraftEchoVote out;
        if (tail == nullptr || tail_len < 4 || tokens_.empty()) return out;
        const auto it = places4_.find(quad_key(
            tail[tail_len - 4], tail[tail_len - 3], tail[tail_len - 2], tail[tail_len - 1]));
        if (it == places4_.end()) return out;

        const int cn = static_cast<int>(tokens_.size());
        std::array<std::pair<int32_t, float>, 16> votes{};
        int n_votes = 0;
        float weight_sum = 0.0f;
        int n_used = 0;

        for (int at : it->second) {
            if (at + 1 >= cn || at < 3) continue;
            const int32_t next_tok = tokens_[size_t(at + 1)];
            if (next_tok < 0) continue; // file boundary
            bool ok = true;
            for (int k = 0; k < 4; ++k) {
                if (tokens_[size_t(at - k)] != tail[tail_len - 1 - k]) { ok = false; break; }
            }
            if (!ok) continue;
            int len = 4;
            const int max_len = std::min({kReach, tail_len, at + 1});
            while (len < max_len) {
                const int32_t ct = tokens_[size_t(at - len)];
                if (ct < 0 || ct != tail[tail_len - 1 - len]) break;
                ++len;
            }
            const float w = static_cast<float>(len * len);
            int slot = -1;
            for (int v = 0; v < n_votes; ++v) {
                if (votes[size_t(v)].first == next_tok) { slot = v; break; }
            }
            if (slot >= 0) {
                votes[size_t(slot)].second += w;
            } else if (n_votes < 16) {
                votes[size_t(n_votes++)] = {next_tok, w};
            }
            weight_sum += w;
            if (static_cast<float>(len) > out.length) out.length = static_cast<float>(len);
            ++n_used;
            out.count = static_cast<float>(n_used);
        }

        if (weight_sum > 0.0f) {
            float best_w = 0.0f, second_w = 0.0f;
            for (int v = 0; v < n_votes; ++v) {
                const float w = votes[size_t(v)].second;
                if (w > best_w) {
                    second_w = best_w;
                    out.token2 = out.token;
                    best_w = w;
                    out.token = votes[size_t(v)].first;
                } else if (w > second_w) {
                    second_w = w;
                    out.token2 = votes[size_t(v)].first;
                }
            }
            out.share = best_w / weight_sum;
            out.share2 = (out.token2 >= 0) ? (second_w / weight_sum) : 0.0f;
        }
        return out;
    }

    // Fast-path linear chain draft when the tail suffix `(ctx..., anchor_tok)` has a strong
    // verbatim match (>= min_match) in the workspace corpus with >= min_avail following tokens.
    bool try_match_fastpath(
        const int32_t* ctx, int ctx_len, int64_t anchor_tok,
        int B, int64_t* out_block, int min_avail = 8, int min_match = 6) const
    {
        if (tokens_.empty() || out_block == nullptr || B < 2 || ctx == nullptr) return false;
        const int total = ctx_len + 1;
        if (total < std::max(4, min_match)) return false;
        const int32_t a32 = static_cast<int32_t>(anchor_tok);
        auto tail_at = [&](int back) -> int32_t {
            return (back == 0) ? a32 : ctx[ctx_len - back];
        };
        const auto it = places4_.find(quad_key(tail_at(3), tail_at(2), tail_at(1), tail_at(0)));
        if (it == places4_.end()) return false;

        const int cn = static_cast<int>(tokens_.size());
        int best_at = -1;
        int best_len = 0;
        int best_avail = 0;
        float best_w = 0.0f;
        float tot_w = 0.0f;
        int32_t best_next = -1;

        for (int at : it->second) {
            if (at + 1 >= cn || at < min_match - 1) continue;
            if (tokens_[size_t(at + 1)] < 0) continue;
            int len = 0;
            const int max_len = std::min({kReach, total, at + 1});
            while (len < max_len) {
                const int32_t ct = tokens_[size_t(at - len)];
                if (ct < 0 || ct != tail_at(len)) break;
                ++len;
            }
            if (len < min_match) continue;
            int avail = 0;
            while (avail < B - 1 && at + 1 + avail < cn && tokens_[size_t(at + 1 + avail)] >= 0) {
                ++avail;
            }
            if (avail < min_avail) continue;
            const float w = static_cast<float>(len * len);
            tot_w += w;
            if (len > best_len || (len == best_len && avail > best_avail)) {
                best_len = len;
                best_at = at;
                best_avail = avail;
                best_next = tokens_[size_t(at + 1)];
                best_w = w;
            } else if (tokens_[size_t(at + 1)] == best_next) {
                best_w += w;
            }
        }
        if (best_at < 0) return false;
        // Require either a long verbatim lock (>= 8 tok) or >= 90% agreement across corpus hits
        const float share = (tot_w > 0.0f) ? (best_w / tot_w) : 0.0f;
        if (best_len < 8 && share < 0.90f) return false;

        out_block[0] = anchor_tok;
        for (int j = 0; j < B - 1; ++j) {
            out_block[j + 1] = (j < best_avail)
                ? static_cast<int64_t>(tokens_[size_t(best_at + 1 + j)])
                : anchor_tok;
        }
        return true;
    }

private:
    std::vector<int32_t> tokens_;
    std::unordered_map<uint64_t, std::vector<int32_t>> places4_;
    size_t num_files_ = 0;
};

// Suffix-match echo predictor over prompt + generated tokens (plus optional shared workspace corpus).
// Indexes every bigram (tok[i-1], tok[i]) -> positions i and votes for tok[i+1]
// weighted by match_len^2, recovering exact code/edit/JSON repetitions even if
// the neural drafter misses them.
class MuseDraftEcho {
public:
    static constexpr int kReach = 24;
    static constexpr int kMaxHitsPerBigram = 64;

    using Vote = MuseDraftEchoVote;

    void set_corpus(std::shared_ptr<const CorpusDraftIndex> corpus) {
        corpus_ = std::move(corpus);
    }
    const std::shared_ptr<const CorpusDraftIndex>& corpus() const { return corpus_; }

    bool try_corpus_fastpath(int64_t anchor_tok, int B, int64_t* out_block, int min_avail = 8, int min_match = 6) const {
        if (!corpus_ || corpus_->empty()) return false;
        return corpus_->try_match_fastpath(text_.data(), static_cast<int>(text_.size()), anchor_tok, B, out_block, min_avail, min_match);
    }

    // Full-history (up to 405K–2M+) verbatim fast-path over `text_` using `places4_`.
    // Complements the 128K-window NgramDraftMatcher so long-context repetitions beyond
    // 128K skip the DFlash-2 forward pass cleanly with zero KL impact.
    bool try_history_fastpath(int64_t anchor_tok, int B, int64_t* out_block, int min_avail = 8, int min_match = 6) const {
        if (fastpath_cooldown_ > 0 || out_block == nullptr || B < 2) return false;
        const int tn = static_cast<int>(text_.size());
        const int total = tn + 1;
        if (total < std::max(4, min_match)) return false;
        const int32_t a32 = static_cast<int32_t>(anchor_tok);
        auto tail_at = [&](int back) -> int32_t {
            return (back == 0) ? a32 : text_[size_t(tn - back)];
        };
        const auto it = places4_.find(quad_key(tail_at(3), tail_at(2), tail_at(1), tail_at(0)));
        if (it == places4_.end()) return false;

        const auto& hits = it->second;
        int best_at = -1;
        int best_len = 0;
        int best_avail = 0;
        float best_w = 0.0f;
        float tot_w = 0.0f;
        int32_t best_next = -1;
        int scanned = 0;

        for (int i = static_cast<int>(hits.size()) - 1; i >= 0 && scanned < kMaxHitsPerBigram; --i) {
            const int at = hits[size_t(i)];
            if (at + min_avail >= tn || at < min_match - 1) continue;
            int len = 0;
            const int max_len = std::min({kReach, total, at + 1});
            while (len < max_len && text_[size_t(at - len)] == tail_at(len)) {
                ++len;
            }
            if (len < min_match) continue;
            const int avail = std::min(B - 1, tn - (at + 1));
            if (avail < min_avail) continue;
            ++scanned;
            const float w = static_cast<float>(len * len);
            tot_w += w;
            if (len > best_len || (len == best_len && avail > best_avail)) {
                best_len = len;
                best_at = at;
                best_avail = avail;
                best_next = text_[size_t(at + 1)];
                best_w = w;
            } else if (text_[size_t(at + 1)] == best_next) {
                best_w += w;
            }
        }
        if (best_at < 0) return false;
        const float share = (tot_w > 0.0f) ? (best_w / tot_w) : 0.0f;
        if (best_len < 8 && share < 0.90f) return false;

        out_block[0] = anchor_tok;
        for (int j = 0; j < B - 1; ++j) {
            out_block[j + 1] = (j < best_avail)
                ? static_cast<int64_t>(text_[size_t(best_at + 1 + j)])
                : anchor_tok;
        }
        return true;
    }

    void reset_fastpath() {
        fastpath_cooldown_ = 0;
        fastpath_streak_ = false;
    }
    bool has_fastpath_streak() const { return fastpath_streak_; }
    void note_fastpath_result(int k_acc) {
        if (k_acc < 4) {
            fastpath_cooldown_ = 4;
            fastpath_streak_ = false;
        } else {
            fastpath_cooldown_ = 0;
            fastpath_streak_ = (k_acc >= 6);
        }
    }
    void note_non_fastpath() {
        if (fastpath_cooldown_ > 0) --fastpath_cooldown_;
        fastpath_streak_ = false;
    }

    void clear() {
        places_.clear();
        places4_.clear();
        text_.clear();
        reset_fastpath();
    }

    // Incrementally sync with full token history `past` (rebuilds only if prefix diverged).
    void follow(const int64_t* past, size_t n) {
        size_t same = 0;
        while (same < text_.size() && same < n && text_[same] == static_cast<int32_t>(past[same])) {
            ++same;
        }
        if (same < text_.size()) {
            places_.clear();
            places4_.clear();
            same = 0;
        }
        text_.resize(n);
        for (size_t i = same; i < n; ++i) {
            text_[i] = static_cast<int32_t>(past[i]);
        }
        const size_t start2 = std::max<size_t>(same, 1);
        for (size_t i = start2; i < n; ++i) {
            places_[pair_key(text_[i - 1], text_[i])].push_back(static_cast<int32_t>(i));
        }
        const size_t start4 = std::max<size_t>(same, 3);
        for (size_t i = start4; i < n; ++i) {
            places4_[quad_key(text_[i - 3], text_[i - 2], text_[i - 1], text_[i])].push_back(static_cast<int32_t>(i));
        }
    }

    void push_token(int64_t tok) {
        const int32_t t = static_cast<int32_t>(tok);
        text_.push_back(t);
        const size_t idx = text_.size() - 1;
        if (idx >= 1) {
            places_[pair_key(text_[idx - 1], t)].push_back(static_cast<int32_t>(idx));
        }
        if (idx >= 3) {
            places4_[quad_key(text_[idx - 3], text_[idx - 2], text_[idx - 1], t)].push_back(static_cast<int32_t>(idx));
        }
    }

    int32_t tail_at(int back) const {
        const int tn = static_cast<int>(text_.size());
        if (back < 0 || back >= tn) return -1;
        return text_[size_t(tn - 1 - back)];
    }

    // Query suffix match given extra branch tokens appended after `text_`.
    // Queries 4-gram index first so long-context (16K-200K) matches ending on common
    // bigrams (e.g. `::`, `->`, `\n`) are never evicted by the 64-hit bigram cap.
    Vote ask(const std::vector<int32_t>& branch) const {
        Vote best;
        const int total = static_cast<int>(text_.size() + branch.size());
        if (total < 2) return best;
        auto word = [&](int idx) -> int32_t {
            const int tn = static_cast<int>(text_.size());
            return (idx < tn) ? text_[size_t(idx)] : branch[size_t(idx - tn)];
        };

        auto scan_hits = [&](const std::vector<int32_t>& hits, int min_len, Vote& out) {
            const int tn = static_cast<int>(text_.size());
            std::array<std::pair<int32_t, float>, 16> votes{};
            int n_votes = 0;
            float weight_sum = 0.0f;
            int n_used = 0;

            for (int i = static_cast<int>(hits.size()) - 1; i >= 0 && n_used < kMaxHitsPerBigram; --i) {
                const int at = hits[size_t(i)];
                if (at + 1 >= tn || at < min_len - 1) continue;
                bool ok = true;
                for (int k = 0; k < min_len; ++k) {
                    if (text_[size_t(at - k)] != word(total - 1 - k)) { ok = false; break; }
                }
                if (!ok) continue;
                int len = min_len;
                while (len < kReach && at >= len && text_[size_t(at - len)] == word(total - 1 - len)) {
                    ++len;
                }
                const int32_t next_tok = text_[size_t(at + 1)];
                const float w = static_cast<float>(len * len);
                int slot = -1;
                for (int v = 0; v < n_votes; ++v) {
                    if (votes[size_t(v)].first == next_tok) {
                        slot = v;
                        break;
                    }
                }
                if (slot >= 0) {
                    votes[size_t(slot)].second += w;
                } else if (n_votes < 16) {
                    votes[size_t(n_votes++)] = {next_tok, w};
                }
                weight_sum += w;
                if (static_cast<float>(len) > out.length) out.length = static_cast<float>(len);
                ++n_used;
                out.count = static_cast<float>(n_used);
            }

            if (weight_sum > 0.0f) {
                float best_w = 0.0f, second_w = 0.0f;
                for (int v = 0; v < n_votes; ++v) {
                    const float w = votes[size_t(v)].second;
                    if (w > best_w) {
                        second_w = best_w;
                        out.token2 = out.token;
                        best_w = w;
                        out.token = votes[size_t(v)].first;
                    } else if (w > second_w) {
                        second_w = w;
                        out.token2 = votes[size_t(v)].first;
                    }
                }
                out.share = best_w / weight_sum;
                out.share2 = (out.token2 >= 0) ? (second_w / weight_sum) : 0.0f;
            }
        };

        if (total >= 4) {
            const auto it4 = places4_.find(quad_key(word(total - 4), word(total - 3), word(total - 2), word(total - 1)));
            if (it4 != places4_.end()) {
                scan_hits(it4->second, 4, best);
            }
        }
        if (corpus_ && !corpus_->empty() && total >= 4 && best.length < 8.0f) {
            const int tail_n = std::min(total, CorpusDraftIndex::kReach);
            std::array<int32_t, CorpusDraftIndex::kReach> tail_buf{};
            for (int k = 0; k < tail_n; ++k) {
                tail_buf[size_t(k)] = word(total - tail_n + k);
            }
            const Vote cv = corpus_->ask(tail_buf.data(), tail_n);
            if (cv.token >= 0 && (best.token < 0 || cv.length > best.length + 1.0f)) {
                return cv;
            }
        }
        if (best.token >= 0) return best;
        const auto it = places_.find(pair_key(word(total - 2), word(total - 1)));
        if (it == places_.end()) return best;
        scan_hits(it->second, 2, best);
        return best;
    }

private:
    static uint64_t pair_key(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }
    static uint64_t quad_key(int32_t a, int32_t b, int32_t c, int32_t d) {
        return CorpusDraftIndex::quad_key(a, b, c, d);
    }

    std::unordered_map<uint64_t, std::vector<int32_t>> places_;
    std::unordered_map<uint64_t, std::vector<int32_t>> places4_;
    std::vector<int32_t> text_;
    std::shared_ptr<const CorpusDraftIndex> corpus_;
    int fastpath_cooldown_ = 0;
    bool fastpath_streak_ = false;
};

// Bounded online session cache of exact target model bigram transitions `(prev2, prev1) -> top-4`.
// Populated for free after every verify step (0.0 ms GPU overhead, 100% lossless on verify).
class TargetLogitCache {
public:
    static constexpr size_t kMaxEntries = 4096;

    void clear() { table_.clear(); }

    void observe(int32_t prev2, int32_t prev1, int32_t target_tok, float weight = 1.0f) {
        if (prev2 < 0 || prev1 < 0 || target_tok < 0) return;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(prev2)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(prev1));
        auto it = table_.find(key);
        if (it == table_.end()) {
            if (table_.size() >= kMaxEntries) return;
            Entry e{};
            e.tok[0] = target_tok;
            e.wt[0]  = weight;
            e.n      = 1;
            table_.emplace(key, e);
            return;
        }
        Entry& e = it->second;
        for (int i = 0; i < e.n; ++i) e.wt[i] *= 0.92f;
        for (int i = 0; i < e.n; ++i) {
            if (e.tok[i] == target_tok) {
                e.wt[i] += weight;
                return;
            }
        }
        if (e.n < 4) {
            e.tok[e.n] = target_tok;
            e.wt[e.n]  = weight;
            ++e.n;
        } else {
            int min_i = 0;
            for (int i = 1; i < 4; ++i) if (e.wt[i] < e.wt[min_i]) min_i = i;
            if (weight >= e.wt[min_i]) {
                e.tok[min_i] = target_tok;
                e.wt[min_i]  = weight;
            }
        }
    }

    void observe_step(const int64_t* accepted_toks, int k_acc, int64_t bonus_tok,
                      int32_t hist_m2, int32_t hist_m1) {
        int32_t p2 = hist_m2, p1 = hist_m1;
        for (int i = 0; i < k_acc; ++i) {
            const int32_t t = static_cast<int32_t>(accepted_toks[i]);
            if (i > 0) observe(p2, p1, t, 1.0f);
            p2 = p1;
            p1 = t;
        }
        if (bonus_tok >= 0) {
            observe(p2, p1, static_cast<int32_t>(bonus_tok), 1.0f);
        }
    }

    MuseDraftEchoVote ask(int32_t prev2, int32_t prev1) const {
        MuseDraftEchoVote out;
        if (prev2 < 0 || prev1 < 0 || table_.empty()) return out;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(prev2)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(prev1));
        const auto it = table_.find(key);
        if (it == table_.end()) return out;
        const Entry& e = it->second;
        float tot = 0.0f, w1 = 0.0f, w2 = 0.0f;
        for (int i = 0; i < e.n; ++i) {
            tot += e.wt[i];
            if (e.wt[i] > w1) {
                w2 = w1; out.token2 = out.token;
                w1 = e.wt[i]; out.token = e.tok[i];
            } else if (e.wt[i] > w2) {
                w2 = e.wt[i]; out.token2 = e.tok[i];
            }
        }
        if (tot > 0.0f) {
            out.share  = w1 / tot;
            out.share2 = (out.token2 >= 0) ? (w2 / tot) : 0.0f;
            out.count  = tot;
            out.length = 2.0f;
        }
        return out;
    }

private:
    struct Entry {
        int32_t tok[4] = {-1, -1, -1, -1};
        float wt[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
        int n          = 0;
    };
    std::unordered_map<uint64_t, Entry> table_;
};

struct MuseDraftTreeNode {
    int32_t token  = 0;
    int32_t parent = -1;
    int32_t depth  = 0;
    int32_t drawn  = -1; // child node index drawn via speculative sampling (T > 0), or -1
    float reach    = 1.0f;
    std::vector<std::pair<int32_t, double>> odds; // draft proposal distribution for `drawn`
};

struct MuseDraftTree {
    std::vector<MuseDraftTreeNode> nodes;

    int find_child(int from, int32_t tok) const {
        for (int i = from + 1; i < static_cast<int>(nodes.size()); ++i) {
            if (nodes[size_t(i)].parent == from && nodes[size_t(i)].token == tok) {
                return i;
            }
        }
        return -1;
    }

    // Build GPU attention ancestor bitmasks (uint32_t, max 32 nodes) and relative depths.
    void fill_gpu_tables(uint32_t* masks, int32_t* depths) const {
        const int n = static_cast<int>(nodes.size());
        for (int i = 0; i < n; ++i) {
            uint32_t m = 1u << static_cast<uint32_t>(i);
            int p = nodes[size_t(i)].parent;
            if (p >= 0) m |= masks[p];
            masks[i] = m;
            depths[i] = nodes[size_t(i)].depth;
        }
    }
};

// Dynamic speculative tree builder & mathematically lossless T>=0 tree verifier.
// Combines the 15x16x16 conditioned DFlash-2 bigram lattice with MuseDraftEcho suffix votes
// and running target entropy to grow an optimal tree up to `max_nodes` (16 or 32).
class MuseDraftPlanner {
public:
    static constexpr int kWide = 16;
    static constexpr int kRows = 15;

    MuseDraftEcho echo;

    void reset() {
        doubt_ = 0.35f;
        t0_doubt_ = 0.35f;
        echo.clear();
    }

    TargetLogitCache target_cache;

    void reset_step_state() {
        doubt_ = 0.35f;
        t0_doubt_ = 0.35f;
        echo.reset_fastpath();
    }

    // Track rolling acceptance at T=0 (and T>0) so uncertain reasoning turns
    // automatically widen tree branching while high-acceptance code turns stay deep.
    void note_step_acceptance(int k_acc) {
        const float obs = std::clamp((6.0f - static_cast<float>(k_acc)) / 4.0f, 0.0f, 1.25f);
        t0_doubt_ += (obs - t0_doubt_) * 0.20f;
    }

    static double next_u01(uint64_t& rng_state) {
        uint64_t x = rng_state ? rng_state : 0x9E3779B97F4A7C15ULL;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng_state = x;
        return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
    }

    // Build a topologically ordered speculative draft tree (root at index 0 = `anchor_tok`).
    // `ids`: [15 * 16] top-16 candidate token IDs per depth row 0..14.
    // `scores`: [15 * 16 * 16] raw conditioned bigram logits from selector_links.
    // `logit_scale`: model's logit_scale (e.g. 0.196116f for Muse-Glimmer) so softmax is calibrated.
    // `max_nodes`: 16 (or up to 32).
    // `expand_floor`: marginal expected acceptance threshold required to expand past 16 nodes.
    MuseDraftTree build(
        int64_t anchor_tok,
        const int32_t* ids,
        const float* scores,
        float logit_scale,
        double temperature,
        int max_nodes,
        uint64_t& rng_state,
        float expand_floor = 0.08f,
        float expand_floor_8 = 0.0f)
    {
        MuseDraftTree tree;
        if (max_nodes < 2) max_nodes = 2;
        if (max_nodes > 32) max_nodes = 32;
        tree.nodes.reserve(static_cast<size_t>(max_nodes));

        struct Child {
            int32_t token = 0;
            int cand_idx  = -1; // 0..15 if from lattice, -1 if echo-injected
            double prob   = 0.0;
            double draw   = 0.0;
            bool used     = false;
        };
        struct Branch {
            std::vector<Child> children;
            std::vector<int32_t> words; // tokens along path after root
            int drawn    = -1;
            bool draws   = false;
            float reach  = 1.0f;
            int next_c   = -1; // -1 means draw first child (when draws && drawn < 0)
            float worth  = 0.0f;
        };

        std::vector<Branch> branches;
        branches.reserve(static_cast<size_t>(max_nodes));

        // Raw selector lattice scores (`output @ z + selector`) are unscaled logits.
        // Without `logit_scale` calibration (~0.196 for Muse-Glimmer), raw scores are ~5x sharper
        // than target logits: at T > 0 this inflates rejection sampling; at T = 0 it collapses the
        // greedy tree into a dead-end 1x15 chain even on uncertain reasoning turns.
        // Calibrating both T > 0 and T = 0 (with rolling acceptance doubt modulation at T = 0)
        // builds bushy trees on uncertain reasoning turns and deep chains on confident code turns
        // with strictly zero KL / bit-exact target output.
        const double scale_mult = [&]() -> double {
            if (const char* es = std::getenv("NEFON_DF2_TREE_SCALE"); es && es[0] != '\0') {
                const double v = std::atof(es);
                if (v > 0.0) return v;
            }
            if (logit_scale > 0.0f) {
                if (temperature > 0.0) {
                    if (const char* es = std::getenv("NEFON_DF2_TREE_SCALE_TS"); es && es[0] != '\0') {
                        const double v = std::atof(es);
                        if (v > 0.0) return v;
                    }
                    if (std::getenv("NEFON_DF2_NO_TS_CAL") == nullptr) {
                        return std::clamp(2.0 * static_cast<double>(logit_scale), 0.25, 1.0);
                    }
                } else {
                    if (const char* es = std::getenv("NEFON_DF2_TREE_SCALE_T0"); es && es[0] != '\0') {
                        const double v = std::atof(es);
                        if (v > 0.0) return v;
                    }
                    if (const char* tc = std::getenv("NEFON_DF2_T0_CAL"); tc && tc[0] != '\0' && std::atoi(tc) != 0) {
                        const double base_cal = std::clamp(3.5 * static_cast<double>(logit_scale), 0.45, 1.0);
                        return std::clamp(base_cal / (1.0 + 0.35 * static_cast<double>(t0_doubt_)), 0.42, 1.0);
                    }
                }
            }
            return 1.0;
        }();
        const double inv_temp = ((temperature > 0.0) ? (1.0 / std::max(temperature, 0.25)) : 1.0) * scale_mult;
        const bool echo_graft = (std::getenv("NEFON_DF2_NO_ECHO_GRAFT") == nullptr);

        auto refresh_offer = [&](Branch& b) {
            b.next_c = -1;
            b.worth = 0.0f;
            if (b.children.empty()) return;
            if (b.draws && b.drawn < 0) {
                // Expected acceptance when drawing one child from `draw` under calibrated draft probs
                double exp_acc = 0.0;
                for (const auto& c : b.children) {
                    if (c.draw > 0.0) {
                        // Estimated acceptance rate dampened slightly by running target doubt
                        const double conf = std::min(1.0, c.prob / std::max(c.draw, 1e-9));
                        exp_acc += c.draw * conf * (1.0 / (1.0 + 0.15 * static_cast<double>(doubt_)));
                    }
                }
                b.worth = b.reach * static_cast<float>(exp_acc);
                return;
            }
            const double rem_mass = (b.drawn < 0)
                ? 1.0
                : std::max(0.05, 1.0 - b.children[size_t(b.drawn)].prob);
            for (int k = 0; k < static_cast<int>(b.children.size()); ++k) {
                const Child& c = b.children[size_t(k)];
                if (c.used) continue;
                const float w = b.reach * static_cast<float>(rem_mass * c.prob);
                if (w > b.worth) {
                    b.worth = w;
                    b.next_c = k;
                }
            }
        };

        auto weigh_branch = [&](Branch& b, int depth, int before_idx) {
            const float* block = scores + depth * kWide * kWide;
            std::array<double, kWide> logits{};
            for (int k = 0; k < kWide; ++k) {
                if (before_idx >= 0 && before_idx < kWide) {
                    logits[size_t(k)] = static_cast<double>(block[before_idx * kWide + k]);
                } else {
                    double avg = 0.0;
                    for (int p = 0; p < kWide; ++p) avg += static_cast<double>(block[p * kWide + k]);
                    logits[size_t(k)] = avg / static_cast<double>(kWide);
                }
            }

            double max_l = logits[0];
            for (int k = 1; k < kWide; ++k) max_l = std::max(max_l, logits[size_t(k)]);
            std::array<double, kWide> probs{};
            double psum = 0.0;
            for (int k = 0; k < kWide; ++k) {
                probs[size_t(k)] = std::exp((logits[size_t(k)] - max_l) * inv_temp);
                psum += probs[size_t(k)];
            }
            if (psum > 0.0) {
                for (int k = 0; k < kWide; ++k) probs[size_t(k)] /= psum;
            }

            // Fuse context suffix echo vote (with deep verbatim chain grafting & top-2 branching)
            const MuseDraftEcho::Vote vote = echo.ask(b.words);
            int echo_pos = -1, echo_pos2 = -1;
            if (vote.token >= 0) {
                for (int k = 0; k < kWide; ++k) {
                    if (ids[depth * kWide + k] == vote.token) echo_pos = k;
                    if (vote.token2 >= 0 && ids[depth * kWide + k] == vote.token2) echo_pos2 = k;
                }
            }
            const double alpha_cap = (echo_graft && vote.length >= 6.0f && vote.share >= 0.85f) ? 0.95 : 0.80;
            const double echo_alpha = (vote.token >= 0 && vote.length >= 2.0f && vote.share >= 0.35f)
                ? std::min(alpha_cap, 0.14 * static_cast<double>(vote.length) * static_cast<double>(vote.share))
                : 0.0;
            const double echo_alpha2 = (echo_graft && vote.token2 >= 0 && vote.length >= 4.0f && vote.share2 >= 0.25f)
                ? std::min(0.35, 0.12 * static_cast<double>(vote.length) * static_cast<double>(vote.share2))
                : 0.0;
            const double total_echo = std::min(0.95, echo_alpha + echo_alpha2);
            const double a1 = (total_echo > 0.0) ? (echo_alpha * (total_echo / (echo_alpha + echo_alpha2))) : 0.0;
            const double a2 = (total_echo > 0.0) ? (echo_alpha2 * (total_echo / (echo_alpha + echo_alpha2))) : 0.0;

            // Online session target-logit bigram prior (opt-in NEFON_DF2_TARGET_CACHE=1; 0.0 ms GPU cost,
            // 100% lossless on target verify). Kept opt-in because empirically on diverse prompts a 2-token
            // bigram prior competes with DFlash-2's 5-layer conditioned tree budget.
            double tc_a1 = 0.0;
            int32_t tc_tok = -1;
            int tc_pos = -1;
            if (total_echo < 0.35 && std::getenv("NEFON_DF2_NO_TARGET_CACHE") == nullptr) {
                const char* tc_env = std::getenv("NEFON_DF2_TARGET_CACHE");
                if (tc_env != nullptr && tc_env[0] != '\0' && tc_env[0] != '0') {
                    const int wn = static_cast<int>(b.words.size());
                    const int32_t p1 = (wn >= 1) ? b.words[size_t(wn - 1)] : echo.tail_at(0);
                    const int32_t p2 = (wn >= 2) ? b.words[size_t(wn - 2)] : echo.tail_at(wn == 1 ? 0 : 1);
                    const MuseDraftEchoVote tv = target_cache.ask(p2, p1);
                    if (tv.token >= 0 && tv.count >= 1.8f && tv.share >= 0.55f) {
                        tc_tok = tv.token;
                        tc_a1 = std::min(0.32, 0.08 * static_cast<double>(tv.count) * static_cast<double>(tv.share)) * (1.0 - total_echo);
                        for (int k = 0; k < kWide; ++k) {
                            if (ids[depth * kWide + k] == tc_tok) { tc_pos = k; break; }
                        }
                    }
                }
            }
            const double total_prior = std::min(0.95, total_echo + tc_a1);

            b.children.clear();
            b.children.reserve(kWide + 3);
            for (int k = 0; k < kWide; ++k) {
                Child c;
                c.token = ids[depth * kWide + k];
                c.cand_idx = k;
                c.prob = probs[size_t(k)] * (1.0 - total_prior);
                if (k == echo_pos) c.prob += a1;
                if (k == echo_pos2) c.prob += a2;
                if (k == tc_pos) c.prob += tc_a1;
                b.children.push_back(c);
            }
            if (a1 > 0.0 && echo_pos < 0) {
                Child ec;
                ec.token = vote.token;
                ec.cand_idx = -1;
                ec.prob = a1;
                b.children.push_back(ec);
            }
            if (a2 > 0.0 && echo_pos2 < 0) {
                Child ec2;
                ec2.token = vote.token2;
                ec2.cand_idx = -1;
                ec2.prob = a2;
                b.children.push_back(ec2);
            }
            if (tc_a1 > 0.0 && tc_pos < 0 && tc_tok != vote.token && tc_tok != vote.token2) {
                Child tc_c;
                tc_c.token = tc_tok;
                tc_c.cand_idx = -1;
                tc_c.prob = tc_a1;
                b.children.push_back(tc_c);
            }

            // Proposal distribution `draw` for T > 0 speculative rejection sampling:
            // prune tiny tail (< max_p / 50) so we don't waste a tree slot on near-zero tokens.
            double max_p = 0.0;
            for (const auto& c : b.children) max_p = std::max(max_p, c.prob);
            const double min_draw = max_p / 50.0;
            double dsum = 0.0;
            int n_draw = 0;
            for (auto& c : b.children) {
                if (c.prob >= min_draw) {
                    c.draw = c.prob;
                    dsum += c.draw;
                    ++n_draw;
                } else {
                    c.draw = 0.0;
                }
            }
            if (dsum > 0.0) {
                for (auto& c : b.children) c.draw /= dsum;
            }
            b.draws = (temperature > 0.0 && n_draw > 1);
        };

        auto plant = [&](int32_t tok, int32_t parent, int before_idx, float reach) {
            MuseDraftTreeNode node;
            node.token = tok;
            node.parent = parent;
            node.depth = (parent >= 0) ? (tree.nodes[size_t(parent)].depth + 1) : 0;
            node.reach = reach;

            Branch b;
            b.reach = reach;
            if (parent >= 0) {
                b.words = branches[size_t(parent)].words;
            }
            b.words.push_back(tok);
            if (node.depth < kRows) {
                weigh_branch(b, node.depth, before_idx);
                refresh_offer(b);
            }
            tree.nodes.push_back(std::move(node));
            branches.push_back(std::move(b));
        };

        plant(static_cast<int32_t>(anchor_tok), -1, 0, 1.0f);

        for (int count = 1; count < max_nodes; ++count) {
            int best_at = -1;
            float best_worth = 0.0f;
            for (int i = 0; i < static_cast<int>(branches.size()); ++i) {
                if (branches[size_t(i)].worth > best_worth) {
                    best_worth = branches[size_t(i)].worth;
                    best_at = i;
                }
            }
            if (best_at < 0 || best_worth <= 0.0f) break;
            if (count == 8 && expand_floor_8 > 0.0f && best_worth <= expand_floor_8) break;
            if (count == 16 && best_worth <= expand_floor) break;

            Branch& b = branches[size_t(best_at)];
            int pick = b.next_c;
            float child_reach = best_worth;
            if (pick < 0) {
                // Draw one child from proposal distribution `draw`
                double u = next_u01(rng_state);
                pick = 0;
                for (int k = 0; k < static_cast<int>(b.children.size()); ++k) {
                    if (b.children[size_t(k)].draw <= 0.0) continue;
                    pick = k;
                    u -= b.children[size_t(k)].draw;
                    if (u <= 0.0) break;
                }
                b.drawn = pick;
                child_reach = b.reach * static_cast<float>(b.children[size_t(pick)].prob);
                tree.nodes[size_t(best_at)].drawn = count;
                tree.nodes[size_t(best_at)].odds.clear();
                for (const auto& c : b.children) {
                    if (c.draw > 0.0) {
                        tree.nodes[size_t(best_at)].odds.emplace_back(c.token, c.draw);
                    }
                }
            }
            b.children[size_t(pick)].used = true;
            const int32_t tok = b.children[size_t(pick)].token;
            const int cand_idx = b.children[size_t(pick)].cand_idx;
            refresh_offer(b);
            plant(tok, best_at, cand_idx, child_reach);
        }

        // Pad to 16 (or 32 if >16) so verify graph captures stay on fixed M=16 / M=32 buckets
        // only when caller requests exact bucket size; otherwise keep exact node count.
        return tree;
    }

    // Detect a true coin-flip fork at depth 0 (position 1) from Pass-1 DFlash-2 lattice scores.
    // Opt-in via NEFON_DF2_DUAL_ROOT=1 (running a second conditioned DFlash-2 pass adds ~4.5 ms,
    // so only trigger on high-uncertainty coin-flips: top-1 < 0.42 && top-2 >= 0.25 by default).
    bool check_dual_root_fork(
        const int32_t* ids, const float* scores, float logit_scale, double temperature,
        int32_t& out_c0, int32_t& out_c1, int32_t& out_c2,
        float& out_p0, float& out_p1, bool force_enable = false) const
    {
        if (ids == nullptr || scores == nullptr) return false;
        if (!force_enable) {
            const char* dr_env = std::getenv("NEFON_DF2_DUAL_ROOT");
            if (dr_env == nullptr || dr_env[0] == '\0' || dr_env[0] == '0') return false;
        }
        double p0_thresh = 0.42;
        if (const char* et = std::getenv("NEFON_DF2_DUAL_ROOT_P0"); et && et[0]) {
            p0_thresh = std::clamp(std::atof(et), 0.20, 0.95);
        }
        const double cal = (logit_scale > 0.0f) ? std::clamp(2.0 * static_cast<double>(logit_scale), 0.25, 1.0) : 1.0;
        const double inv_t = ((temperature > 0.0) ? (1.0 / std::max(temperature, 0.25)) : 1.0) * cal;
        std::array<double, kWide> logits{};
        double max_l = -1e30;
        for (int k = 0; k < kWide; ++k) {
            logits[size_t(k)] = static_cast<double>(scores[k]);
            max_l = std::max(max_l, logits[size_t(k)]);
        }
        std::array<double, kWide> probs{};
        double psum = 0.0;
        for (int k = 0; k < kWide; ++k) {
            probs[size_t(k)] = std::exp((logits[size_t(k)] - max_l) * inv_t);
            psum += probs[size_t(k)];
        }
        if (psum <= 0.0) return false;
        for (int k = 0; k < kWide; ++k) probs[size_t(k)] /= psum;

        int i0 = 0, i1 = -1, i2 = -1;
        for (int k = 1; k < kWide; ++k) {
            if (probs[size_t(k)] > probs[size_t(i0)]) { i2 = i1; i1 = i0; i0 = k; }
            else if (i1 < 0 || probs[size_t(k)] > probs[size_t(i1)]) { i2 = i1; i1 = k; }
            else if (i2 < 0 || probs[size_t(k)] > probs[size_t(i2)]) { i2 = k; }
        }
        if (i1 < 0 || ids[i0] == ids[i1]) return false;
        out_c0 = ids[i0];
        out_c1 = ids[i1];
        out_c2 = (i2 >= 0 && ids[i2] != out_c0 && ids[i2] != out_c1) ? ids[i2] : out_c0;
        out_p0 = static_cast<float>(probs[size_t(i0)]);
        out_p1 = static_cast<float>(probs[size_t(i1)]);
        return (out_p0 < p0_thresh && out_p1 >= 0.25f);
    }

    // Build an exact 16-node dual-root conditioned tree:
    //   node 0     : anchor_tok
    //   nodes 1..7 : c0 -> b0_cont[0..5] (6 tokens conditioned on [anchor, c0])
    //   nodes 8..14: c1 -> b1_cont[0..5] (6 tokens conditioned on [anchor, c1])
    //   node 15    : c2 (3rd root candidate)
    // 100% lossless on target verify at both T=0 and T>0 (choose_stochastic falls back to exact target dist).
    MuseDraftTree build_dual_root_tree(
        int64_t anchor_tok, int32_t c0, int32_t c1, int32_t c2,
        const int64_t* b0_cont, const int64_t* b1_cont) const
    {
        MuseDraftTree tree;
        tree.nodes.reserve(16);
        auto add_node = [&](int32_t tok, int32_t parent, int32_t depth, float reach) {
            MuseDraftTreeNode n;
            n.token = tok;
            n.parent = parent;
            n.depth = depth;
            n.reach = reach;
            tree.nodes.push_back(std::move(n));
        };
        add_node(static_cast<int32_t>(anchor_tok), -1, 0, 1.0f);
        add_node(c0, 0, 1, 0.6f);
        for (int j = 0; j < 6; ++j) {
            add_node(static_cast<int32_t>(b0_cont[j]), 1 + j, 2 + j, 0.5f);
        }
        add_node(c1, 0, 1, 0.3f);
        for (int j = 0; j < 6; ++j) {
            add_node(static_cast<int32_t>(b1_cont[j]), 8 + j, 2 + j, 0.25f);
        }
        add_node(c2, 0, 1, 0.1f);
        return tree;
    }

    // Mathematically exact speculative rejection sampling at tree node `at` for T > 0.
    // `target_choices`: normalized target distribution [(tok_id, prob), ...] (e.g. from top-64).
    // Returns the sampled next token (exact target distribution) and updates running entropy `doubt_`.
    int32_t choose_stochastic(
        const MuseDraftTree& tree,
        int at,
        const std::vector<std::pair<int32_t, double>>& target_choices,
        uint64_t& rng_state)
    {
        if (target_choices.empty()) return 0;
        float entropy = 0.0f;
        for (const auto& c : target_choices) {
            if (c.second > 0.0) {
                entropy -= static_cast<float>(c.second * std::log(c.second));
            }
        }
        doubt_ += (entropy - doubt_) * 0.125f;

        const MuseDraftTreeNode& node = tree.nodes[size_t(at)];
        if (node.drawn >= 0 && node.drawn < static_cast<int32_t>(tree.nodes.size())) {
            const int32_t drawn_id = tree.nodes[size_t(node.drawn)].token;
            double p = 0.0, q = 0.0;
            for (const auto& c : target_choices) {
                if (c.first == drawn_id) { p = c.second; break; }
            }
            for (const auto& o : node.odds) {
                if (o.first == drawn_id) { q = o.second; break; }
            }
            if (q > 0.0 && (p >= q || next_u01(rng_state) < (p / q))) {
                return drawn_id;
            }
            // Rejected: sample from residual distribution norm(max(0, p - q))
            double rem_sum = 0.0;
            std::vector<std::pair<int32_t, double>> rem;
            rem.reserve(target_choices.size());
            for (const auto& c : target_choices) {
                double qv = 0.0;
                for (const auto& o : node.odds) {
                    if (o.first == c.first) { qv = o.second; break; }
                }
                const double rv = std::max(0.0, c.second - qv);
                if (rv > 0.0) {
                    rem.emplace_back(c.first, rv);
                    rem_sum += rv;
                }
            }
            if (rem_sum > 0.0) {
                double r = next_u01(rng_state) * rem_sum;
                int32_t last = rem.front().first;
                for (const auto& c : rem) {
                    last = c.first;
                    r -= c.second;
                    if (r <= 0.0) return last;
                }
                return last;
            }
        }

        // Fallback: sample directly from `target_choices`
        double sum = 0.0;
        for (const auto& c : target_choices) sum += std::max(0.0, c.second);
        if (sum <= 0.0) return target_choices.front().first;
        double r = next_u01(rng_state) * sum;
        int32_t last = target_choices.front().first;
        for (const auto& c : target_choices) {
            if (c.second <= 0.0) continue;
            last = c.first;
            r -= c.second;
            if (r <= 0.0) return last;
        }
        return last;
    }

    float doubt() const { return doubt_; }
    float t0_doubt() const { return t0_doubt_; }

private:
    float doubt_ = 0.35f;
    float t0_doubt_ = 0.35f;
};

} // namespace muse_glimmer
} // namespace hf
