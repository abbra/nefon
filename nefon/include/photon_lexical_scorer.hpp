#pragma once
// Shared clean-room Okapi BM25 + identifier sub-token splitting + starved-entity lifting
// + incremental Maximal Marginal Relevance (MMR) span/document selector for Nefon PHOTON-DSA,
// atomic tool-schema ranking, and orbital passage recall.
//
// Zero external dependencies (C++20 STL only). Runtime opt-out: NEFON_NO_PHOTON_BM25_MMR=1.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {

inline bool photon_bm25_mmr_enabled() {
    const char* s = std::getenv("NEFON_NO_PHOTON_BM25_MMR");
    return (s == nullptr) || (std::strcmp(s, "1") != 0 && std::strcmp(s, "true") != 0);
}

struct LexicalSpan {
    int begin = 0;         // inclusive token index
    int end = 0;           // exclusive token index
    float prior_boost = 0.0f; // optional prior score (e.g., GPU indexer/recency prior)
};

struct LexicalScoreConfig {
    float bm25_k1 = 1.2f;
    float bm25_b = 0.65f;
    float bigram_weight = 2.0f;
    float intent_boost = 3.0f;
    int intent_tail_len = 128;
    int special_tok_min = INT_MAX; // skip tokens >= special_tok_min
    float mmr_lambda = 0.85f;
    float mmr_adjacent_lambda = 0.95f;
    float mmr_min_gain = 0.0f;     // stop when best MMR score < mmr_min_gain * top_rel
    int rare_entity_df_cap = 3;    // rare query terms with 1 <= df <= cap get starved-entity lifting
    int max_starved_lifts = 4;     // cap guaranteed rare-entity lifts
    float min_score = 1e-4f;
    bool deduplicate_overlap = false; // for overlapping windows (e.g., stride < size)
};

inline uint64_t fnv1a_hash_str(std::string_view s, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t pack_bigram_u64(uint64_t a, uint64_t b) {
    // Mix two 64-bit hashes/IDs without collisions on 32-bit token IDs.
    uint64_t h = a * 0x9e3779b97f4a7c15ULL;
    h ^= b + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    return h;
}

// Extract normalized lowercase identifier & sub-token hashes from UTF-8/ASCII text.
// Splits camelCase (`fetchUserRecord` -> `fetch`, `user`, `record`, plus full `fetchuserrecord`),
// snake_case / kebab-case / dot / slash / colon identifiers, and preserves alphanumeric codes.
inline void extract_identifier_hashes(std::string_view text, std::vector<uint64_t>& out,
                                      bool emit_bigrams = false,
                                      std::vector<uint64_t>* out_bigrams = nullptr) {
    auto is_alnum = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    auto is_upper = [](unsigned char c) { return c >= 'A' && c <= 'Z'; };
    auto is_lower = [](unsigned char c) { return c >= 'a' && c <= 'z'; };
    auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto to_lower = [](unsigned char c) -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    };
    auto is_ident_join = [&](unsigned char c) {
        return is_alnum(c) || c == '_' || c == '-';
    };

    static constexpr uint64_t kFullSeed = 14695981039346656037ULL;
    static constexpr uint64_t kSubSeed  = 0x6a09e667f3bcc909ULL;

    std::string full_buf;
    std::string sub_buf;
    full_buf.reserve(64);
    sub_buf.reserve(32);

    uint64_t prev_word_h = 0;
    bool has_prev = false;

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && !is_alnum(static_cast<unsigned char>(text[i]))) {
            // Reset bigram continuity across sentence/structural separators
            const char ch = text[i];
            if (ch == '\n' || ch == '.' || ch == ';' || ch == ',' || ch == '{' || ch == '}' ||
                ch == '(' || ch == ')' || ch == '<' || ch == '>') {
                has_prev = false;
            }
            ++i;
        }
        if (i >= n) break;

        const size_t tok_start = i;
        while (i < n && is_ident_join(static_cast<unsigned char>(text[i]))) ++i;
        size_t tok_end = i;
        while (tok_end > tok_start && !is_alnum(static_cast<unsigned char>(text[tok_end - 1]))) {
            --tok_end;
        }
        if (tok_end <= tok_start) continue;

        full_buf.clear();
        for (size_t p = tok_start; p < tok_end; ++p) {
            const unsigned char c = static_cast<unsigned char>(text[p]);
            if (is_alnum(c)) full_buf.push_back(to_lower(c));
            else full_buf.push_back('_');
        }

        // Emit sub-tokens by splitting on `_`, `-`, camelCase transitions, and alpha<->digit runs
        int sub_count = 0;
        size_t p = tok_start;
        while (p < tok_end) {
            while (p < tok_end && !is_alnum(static_cast<unsigned char>(text[p]))) ++p;
            if (p >= tok_end) break;
            size_t q = p + 1;
            while (q < tok_end) {
                const unsigned char prev = static_cast<unsigned char>(text[q - 1]);
                const unsigned char cur  = static_cast<unsigned char>(text[q]);
                if (!is_alnum(cur)) break;
                // camelCase boundary: lower -> Upper, or ACRONYM -> Upper+lower (e.g., HTTPServer -> HTTP + Server)
                if (is_lower(prev) && is_upper(cur)) break;
                if (is_upper(prev) && is_upper(cur) && (q + 1 < tok_end) &&
                    is_lower(static_cast<unsigned char>(text[q + 1]))) break;
                // alpha <-> digit boundary only if current alpha run >= 2 chars (keep `v2`, `k4v4` intact when tiny,
                // split `record1234` -> `record`, `1234`)
                if ((is_digit(prev) != is_digit(cur)) && (q - p) >= 3) break;
                ++q;
            }
            if (q - p >= 2) {
                sub_buf.clear();
                for (size_t k = p; k < q; ++k) sub_buf.push_back(to_lower(static_cast<unsigned char>(text[k])));
                const uint64_t sh = fnv1a_hash_str(sub_buf, kSubSeed);
                out.push_back(sh);
                ++sub_count;
                if (emit_bigrams && out_bigrams) {
                    if (has_prev) out_bigrams->push_back(pack_bigram_u64(prev_word_h, sh));
                    prev_word_h = sh;
                    has_prev = true;
                }
            }
            p = q;
        }

        // Emit full normalized identifier hash whenever it's a compound symbol or >= 2 chars
        if (full_buf.size() >= 2 && (sub_count != 1 || full_buf.find('_') != std::string::npos)) {
            const uint64_t fh = fnv1a_hash_str(full_buf, kFullSeed);
            out.push_back(fh);
            if (sub_count == 0 && emit_bigrams && out_bigrams) {
                if (has_prev) out_bigrams->push_back(pack_bigram_u64(prev_word_h, fh));
                prev_word_h = fh;
                has_prev = true;
            }
        }
    }
}

namespace detail {

struct SparseHashVec {
    // Sorted (hash, l2_normalized_weight) pairs for fast O(|a|+|b|) cosine similarity in MMR.
    std::vector<std::pair<uint64_t, float>> entries;
};

inline float sparse_cosine(const SparseHashVec& a, const SparseHashVec& b) {
    float dot = 0.0f;
    size_t i = 0, j = 0;
    const size_t na = a.entries.size(), nb = b.entries.size();
    while (i < na && j < nb) {
        const uint64_t ka = a.entries[i].first;
        const uint64_t kb = b.entries[j].first;
        if (ka == kb) {
            dot += a.entries[i].second * b.entries[j].second;
            ++i;
            ++j;
        } else if (ka < kb) {
            ++i;
        } else {
            ++j;
        }
    }
    return dot;
}

inline SparseHashVec build_sparse_hash_vec(const std::vector<std::pair<uint64_t, float>>& raw) {
    SparseHashVec out;
    if (raw.empty()) return out;
    out.entries = raw;
    std::sort(out.entries.begin(), out.entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    // Collapse duplicate keys by summing weights
    size_t w = 0;
    for (size_t i = 0; i < out.entries.size(); ++i) {
        if (w > 0 && out.entries[w - 1].first == out.entries[i].first) {
            out.entries[w - 1].second += out.entries[i].second;
        } else {
            out.entries[w++] = out.entries[i];
        }
    }
    out.entries.resize(w);
    double norm2 = 0.0;
    for (const auto& kv : out.entries) norm2 += double(kv.second) * double(kv.second);
    if (norm2 > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (auto& kv : out.entries) kv.second *= inv;
    }
    return out;
}

// Shared core: given per-document BM25 scores, per-document covered rare-entity bitlists,
// candidate feature vectors, and span geometry, perform Starved-Entity Lifting + Incremental MMR.
inline std::vector<int> run_starved_entity_mmr(
    int num_docs,
    const std::vector<float>& bm25_scores,
    const std::vector<std::vector<int>>& doc_rare_entities,
    const std::vector<float>& rare_entity_weights,
    const std::vector<std::pair<int, int>>& doc_intervals,
    const std::function<SparseHashVec(int)>& make_vec_fn,
    int max_select,
    const LexicalScoreConfig& cfg)
{
    std::vector<int> selected;
    if (num_docs <= 0 || max_select <= 0) return selected;

    // 1. Collect candidate pool: top-M by BM25 plus best doc for every rare query entity.
    std::vector<int> order;
    order.reserve(static_cast<size_t>(num_docs));
    for (int d = 0; d < num_docs; ++d) {
        if (bm25_scores[d] >= cfg.min_score) order.push_back(d);
    }
    if (order.empty()) return selected;

    const size_t pool_k = std::min(order.size(), static_cast<size_t>(std::max(max_select * 8, 32)));
    std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(pool_k), order.end(),
                      [&](int a, int b) {
                          if (bm25_scores[a] != bm25_scores[b]) return bm25_scores[a] > bm25_scores[b];
                          return a > b; // slight recency tie-break
                      });

    std::vector<int> pool(order.begin(), order.begin() + static_cast<ptrdiff_t>(pool_k));
    std::unordered_set<int> in_pool(pool.begin(), pool.end());

    // Ensure every matched rare query entity has its highest-scoring doc in the candidate pool!
    const int num_rare = static_cast<int>(rare_entity_weights.size());
    std::vector<int> best_doc_for_rare(static_cast<size_t>(num_rare), -1);
    for (int d = 0; d < num_docs; ++d) {
        if (bm25_scores[d] < cfg.min_score) continue;
        for (int e : doc_rare_entities[d]) {
            if (e >= 0 && e < num_rare) {
                const int cur = best_doc_for_rare[e];
                if (cur < 0 || bm25_scores[d] > bm25_scores[cur]) {
                    best_doc_for_rare[e] = d;
                }
            }
        }
    }
    for (int e = 0; e < num_rare; ++e) {
        const int d = best_doc_for_rare[e];
        if (d >= 0 && in_pool.insert(d).second) {
            pool.push_back(d);
        }
    }

    const int M = static_cast<int>(pool.size());
    if (M == 0) return selected;

    float max_rel = 0.0f;
    for (int d : pool) max_rel = std::max(max_rel, bm25_scores[d]);
    if (max_rel <= 1e-9f) return selected;

    std::vector<float> norm_rel(static_cast<size_t>(M), 0.0f);
    std::vector<SparseHashVec> vecs(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        norm_rel[i] = bm25_scores[pool[i]] / max_rel;
        vecs[i] = make_vec_fn(pool[i]);
    }

    std::vector<uint8_t> used(static_cast<size_t>(M), 0u);
    std::vector<float> max_sim(static_cast<size_t>(M), 0.0f);
    std::vector<uint8_t> rare_covered(static_cast<size_t>(num_rare), 0u);

    auto overlaps_selected = [&](int doc_idx) -> bool {
        if (!cfg.deduplicate_overlap || doc_intervals.empty()) return false;
        const auto [a0, a1] = doc_intervals[doc_idx];
        for (int s : selected) {
            const auto [b0, b1] = doc_intervals[s];
            const int ov = std::min(a1, b1) - std::max(a0, b0);
            if (ov > 0 && ov * 2 >= std::min(a1 - a0, b1 - b0)) return true;
        }
        return false;
    };

    auto is_adjacent_to_selected = [&](int doc_idx) -> bool {
        for (int s : selected) {
            if (std::abs(doc_idx - s) == 1) return true;
        }
        return false;
    };

    int starved_lifts_done = 0;
    const int k_target = std::min(max_select, M);
    selected.reserve(static_cast<size_t>(k_target));

    for (int step = 0; step < k_target; ++step) {
        int pick_i = -1;

        // After the #1 top pick, check if any matched rare query entity is still completely uncovered.
        // Starved-entity lifting prevents a high-frequency entity from crowding out a rare entity in
        // multi-entity / comparative queries.
        if (step >= 1 && starved_lifts_done < cfg.max_starved_lifts && num_rare > 0) {
            float best_lift_sc = 0.0f;
            int best_lift_i = -1;
            for (int i = 0; i < M; ++i) {
                if (used[i]) continue;
                const int d = pool[i];
                if (overlaps_selected(d)) continue;
                if (max_sim[i] >= 0.92f) continue; // skip near-identical duplicates
                float uncov_w = 0.0f;
                for (int e : doc_rare_entities[d]) {
                    if (e >= 0 && e < num_rare && !rare_covered[e]) {
                        uncov_w += rare_entity_weights[e];
                    }
                }
                if (uncov_w <= 0.0f) continue;
                const float sc = uncov_w * (0.5f + 0.5f * norm_rel[i]);
                if (sc > best_lift_sc) {
                    best_lift_sc = sc;
                    best_lift_i = i;
                }
            }
            if (best_lift_i >= 0) {
                pick_i = best_lift_i;
                ++starved_lifts_done;
            }
        }

        // Standard Incremental MMR selection
        if (pick_i < 0) {
            float best_mmr = -1e9f;
            for (int i = 0; i < M; ++i) {
                if (used[i]) continue;
                const int d = pool[i];
                if (overlaps_selected(d)) continue;
                const float lam = is_adjacent_to_selected(d) ? cfg.mmr_adjacent_lambda : cfg.mmr_lambda;
                const float mmr = (step == 0)
                    ? norm_rel[i]
                    : (lam * norm_rel[i] - (1.0f - lam) * max_sim[i]);
                if (mmr > best_mmr) {
                    best_mmr = mmr;
                    pick_i = i;
                }
            }
            if (pick_i < 0) break;
            if (step > 0 && cfg.mmr_min_gain > 0.0f && best_mmr < cfg.mmr_min_gain) break;
        }

        used[pick_i] = 1u;
        const int picked_doc = pool[pick_i];
        selected.push_back(picked_doc);
        for (int e : doc_rare_entities[picked_doc]) {
            if (e >= 0 && e < num_rare) rare_covered[e] = 1u;
        }
        // Incremental max-similarity update: O(M * |vec|)
        for (int i = 0; i < M; ++i) {
            if (used[i]) continue;
            const float sim = sparse_cosine(vecs[i], vecs[pick_i]);
            if (sim > max_sim[i]) max_sim[i] = sim;
        }
    }

    return selected;
}

} // namespace detail

// Token-ID-level Okapi BM25 + Bigrams + Optional Identifier Sub-Tokens + Starved-Entity Lifting + MMR.
// Returns selected span indices (into `spans`) in selection-priority order.
template <typename IntT>
inline std::vector<int> select_spans_bm25_mmr(
    const IntT* corpus_tokens,
    int corpus_len,
    const std::vector<LexicalSpan>& spans,
    const IntT* query_tokens,
    int query_len,
    int max_select,
    const LexicalScoreConfig& cfg = {},
    const std::function<std::string_view(IntT)>& piece_fn = {})
{
    const int S = static_cast<int>(spans.size());
    if (S <= 0 || corpus_len <= 0 || query_len <= 0 || max_select <= 0) return {};

    const int tail_start = std::max(0, query_len - cfg.intent_tail_len);

    // 1. Collect query features (unigrams, bigrams, and optional identifier sub-token hashes)
    std::unordered_map<uint64_t, int> u_map;
    std::unordered_map<uint64_t, int> b_map;
    u_map.reserve(static_cast<size_t>(query_len) * 2);
    b_map.reserve(static_cast<size_t>(query_len) * 2);
    std::vector<uint8_t> u_intent;
    std::vector<uint8_t> b_intent;

    auto add_u = [&](uint64_t key, uint8_t in_tail) {
        auto it = u_map.find(key);
        if (it == u_map.end()) {
            const int id = static_cast<int>(u_map.size());
            u_map.emplace(key, id);
            u_intent.push_back(in_tail);
        } else if (in_tail) {
            u_intent[it->second] = 1u;
        }
    };
    auto add_b = [&](uint64_t key, uint8_t in_tail) {
        auto it = b_map.find(key);
        if (it == b_map.end()) {
            const int id = static_cast<int>(b_map.size());
            b_map.emplace(key, id);
            b_intent.push_back(in_tail);
        } else if (in_tail) {
            b_intent[it->second] = 1u;
        }
    };

    int64_t prev_tok = -1;
    std::string q_text_buf;
    if (piece_fn) q_text_buf.reserve(static_cast<size_t>(query_len) * 6);
    size_t q_tail_byte = 0;

    for (int i = 0; i < query_len; ++i) {
        if (piece_fn && i == tail_start) q_tail_byte = q_text_buf.size();
        const int64_t tok = static_cast<int64_t>(query_tokens[i]);
        if (tok < 0 || tok >= cfg.special_tok_min) {
            prev_tok = -1;
            continue;
        }
        const uint8_t in_tail = (i >= tail_start) ? 1u : 0u;
        const uint64_t uk = static_cast<uint64_t>(static_cast<uint32_t>(tok)) | (1ULL << 62);
        add_u(uk, in_tail);
        if (prev_tok >= 0) {
            const uint64_t pk = static_cast<uint64_t>(static_cast<uint32_t>(prev_tok)) | (1ULL << 62);
            add_b(pack_bigram_u64(pk, uk), in_tail);
        }
        prev_tok = tok;
        if (piece_fn) {
            const std::string_view p = piece_fn(query_tokens[i]);
            q_text_buf.append(p.data(), p.size());
        }
    }

    if (piece_fn && !q_text_buf.empty()) {
        std::vector<uint64_t> sub_u, sub_b;
        extract_identifier_hashes(std::string_view(q_text_buf).substr(0, q_tail_byte), sub_u, true, &sub_b);
        for (uint64_t h : sub_u) add_u(h, 0u);
        for (uint64_t h : sub_b) add_b(h, 0u);
        sub_u.clear();
        sub_b.clear();
        extract_identifier_hashes(std::string_view(q_text_buf).substr(q_tail_byte), sub_u, true, &sub_b);
        for (uint64_t h : sub_u) add_u(h, 1u);
        for (uint64_t h : sub_b) add_b(h, 1u);
    }

    const int QU = static_cast<int>(u_map.size());
    const int QB = static_cast<int>(b_map.size());
    if (QU == 0) return {};

    // 2. Build per-span postings (term_id, tf) and DF in one linear scan
    std::vector<int> df_u(static_cast<size_t>(QU), 0);
    std::vector<int> df_b(static_cast<size_t>(QB), 0);
    std::vector<std::vector<std::pair<int, int>>> span_u(static_cast<size_t>(S));
    std::vector<std::vector<std::pair<int, int>>> span_b(static_cast<size_t>(S));
    std::vector<float> doc_len(static_cast<size_t>(S), 1.0f);
    std::vector<std::pair<int, int>> intervals(static_cast<size_t>(S));

    std::vector<int> seen_u(static_cast<size_t>(QU), -1);
    std::vector<int> pos_u(static_cast<size_t>(QU), -1);
    std::vector<int> seen_b(static_cast<size_t>(QB), -1);
    std::vector<int> pos_b(static_cast<size_t>(QB), -1);
    std::string span_text;
    std::vector<uint64_t> span_sub_u, span_sub_b;

    double sum_dl = 0.0;
    for (int s = 0; s < S; ++s) {
        const int a = std::max(0, std::min(corpus_len, spans[s].begin));
        const int b = std::max(a, std::min(corpus_len, spans[s].end));
        intervals[s] = {a, b};
        const int dl = std::max(1, b - a);
        doc_len[s] = static_cast<float>(dl);
        sum_dl += dl;

        auto& su = span_u[s];
        auto& sb = span_b[s];
        int64_t prev = -1;
        if (piece_fn) span_text.clear();

        for (int p = a; p < b; ++p) {
            const int64_t tok = static_cast<int64_t>(corpus_tokens[p]);
            if (tok < 0 || tok >= cfg.special_tok_min) {
                prev = -1;
                continue;
            }
            const uint64_t uk = static_cast<uint64_t>(static_cast<uint32_t>(tok)) | (1ULL << 62);
            auto iu = u_map.find(uk);
            if (iu != u_map.end()) {
                const int qi = iu->second;
                if (seen_u[qi] != s) {
                    seen_u[qi] = s;
                    df_u[qi]++;
                    pos_u[qi] = static_cast<int>(su.size());
                    su.emplace_back(qi, 1);
                } else {
                    su[pos_u[qi]].second++;
                }
            }
            if (prev >= 0) {
                const uint64_t pk = static_cast<uint64_t>(static_cast<uint32_t>(prev)) | (1ULL << 62);
                auto ib = b_map.find(pack_bigram_u64(pk, uk));
                if (ib != b_map.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != s) {
                        seen_b[qi] = s;
                        df_b[qi]++;
                        pos_b[qi] = static_cast<int>(sb.size());
                        sb.emplace_back(qi, 1);
                    } else {
                        sb[pos_b[qi]].second++;
                    }
                }
            }
            prev = tok;
            if (piece_fn) {
                const std::string_view pc = piece_fn(corpus_tokens[p]);
                span_text.append(pc.data(), pc.size());
            }
        }
        if (piece_fn && !span_text.empty()) {
            span_sub_u.clear();
            span_sub_b.clear();
            extract_identifier_hashes(span_text, span_sub_u, true, &span_sub_b);
            for (uint64_t h : span_sub_u) {
                auto iu = u_map.find(h);
                if (iu != u_map.end()) {
                    const int qi = iu->second;
                    if (seen_u[qi] != s) {
                        seen_u[qi] = s;
                        df_u[qi]++;
                        pos_u[qi] = static_cast<int>(su.size());
                        su.emplace_back(qi, 1);
                    } else {
                        su[pos_u[qi]].second++;
                    }
                }
            }
            for (uint64_t h : span_sub_b) {
                auto ib = b_map.find(h);
                if (ib != b_map.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != s) {
                        seen_b[qi] = s;
                        df_b[qi]++;
                        pos_b[qi] = static_cast<int>(sb.size());
                        sb.emplace_back(qi, 1);
                    } else {
                        sb[pos_b[qi]].second++;
                    }
                }
            }
        }
    }

    const float avgdl = static_cast<float>(std::max(1.0, sum_dl / static_cast<double>(S)));
    const float Sf = static_cast<float>(S);
    const int max_df_keep = std::max(1, static_cast<int>(0.92f * Sf));

    // 3. Robertson-Sparck Jones IDF + rare entity registration
    std::vector<float> idf_u(static_cast<size_t>(QU), 0.0f);
    std::vector<float> idf_b(static_cast<size_t>(QB), 0.0f);
    std::vector<int> u_to_rare(static_cast<size_t>(QU), -1);
    std::vector<float> rare_weights;

    const int eff_rare_cap = std::max(1, cfg.rare_entity_df_cap);
    for (int i = 0; i < QU; ++i) {
        if (df_u[i] > 0 && df_u[i] <= max_df_keep) {
            const float idf = std::log(1.0f + (Sf - static_cast<float>(df_u[i]) + 0.5f) /
                                              (static_cast<float>(df_u[i]) + 0.5f));
            const float ib = u_intent[i] ? cfg.intent_boost : 1.0f;
            const float rb = (df_u[i] <= 2) ? 3.5f : ((df_u[i] <= 4) ? 1.8f : 1.0f);
            idf_u[i] = idf * idf * ib * rb;
            if (df_u[i] <= eff_rare_cap && (u_intent[i] || S >= 8)) {
                u_to_rare[i] = static_cast<int>(rare_weights.size());
                rare_weights.push_back(idf_u[i]);
            }
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_b[i] > 0 && df_b[i] <= max_df_keep) {
            const float idf = std::log(1.0f + (Sf - static_cast<float>(df_b[i]) + 0.5f) /
                                              (static_cast<float>(df_b[i]) + 0.5f));
            const float ib = b_intent[i] ? cfg.intent_boost : 1.0f;
            const float rb = (df_b[i] <= 2) ? 4.0f : ((df_b[i] <= 4) ? 2.0f : 1.0f);
            idf_b[i] = cfg.bigram_weight * idf * idf * ib * rb;
        }
    }

    // 4. Score every span with Okapi BM25 + collect covered rare entities
    std::vector<float> scores(static_cast<size_t>(S), 0.0f);
    std::vector<std::vector<int>> doc_rare(static_cast<size_t>(S));
    const float k1 = cfg.bm25_k1;
    const float b_param = cfg.bm25_b;

    for (int s = 0; s < S; ++s) {
        const float len_norm = k1 * (1.0f - b_param + b_param * (doc_len[s] / avgdl));
        float sc = spans[s].prior_boost;
        for (const auto& [qi, tf] : span_u[s]) {
            const float w = idf_u[qi];
            if (w > 0.0f) {
                const float tff = static_cast<float>(tf);
                sc += w * (tff * (k1 + 1.0f)) / (tff + len_norm);
            }
            if (u_to_rare[qi] >= 0) doc_rare[s].push_back(u_to_rare[qi]);
        }
        for (const auto& [qi, tf] : span_b[s]) {
            const float w = idf_b[qi];
            if (w > 0.0f) {
                const float tff = static_cast<float>(tf);
                sc += w * (tff * (k1 + 1.0f)) / (tff + len_norm);
            }
        }
        scores[s] = sc;
    }

    // 5. Build content-aware sparse feature vectors lazily (only for the top-M candidate pool)
    auto make_vec = [&](int s) -> detail::SparseHashVec {
        std::vector<std::pair<uint64_t, float>> raw;
        const int a = intervals[s].first;
        const int b = intervals[s].second;
        raw.reserve(static_cast<size_t>(std::min(256, b - a)) + span_u[s].size());
        // Include full local token content so duplicate/boilerplate spans have cosine ~1.0 in MMR
        const int stride = std::max(1, (b - a) / 128);
        for (int p = a; p < b; p += stride) {
            const int64_t tok = static_cast<int64_t>(corpus_tokens[p]);
            if (tok < 0 || tok >= cfg.special_tok_min) continue;
            raw.emplace_back(static_cast<uint64_t>(static_cast<uint32_t>(tok)) | (1ULL << 62), 1.0f);
        }
        // Up-weight matched query features so two chunks matching the same single fact show redundancy
        for (const auto& [qi, tf] : span_u[s]) {
            if (idf_u[qi] > 0.0f) {
                raw.emplace_back(static_cast<uint64_t>(qi) | (1ULL << 63),
                                 std::sqrt(idf_u[qi]) * std::log1p(static_cast<float>(tf)));
            }
        }
        return detail::build_sparse_hash_vec(raw);
    };

    return detail::run_starved_entity_mmr(
        S, scores, doc_rare, rare_weights, intervals, make_vec, max_select, cfg);
}

// Text-level Okapi BM25 + Identifier Sub-Token Splitting + Starved-Entity Lifting + MMR.
// Useful for ranking atomic tool schemas, passages, or structured records directly from UTF-8 text.
inline std::vector<int> select_texts_bm25_mmr(
    const std::vector<std::string_view>& docs,
    std::string_view query,
    int max_select,
    const LexicalScoreConfig& cfg = {},
    const std::vector<float>* prior_boosts = nullptr)
{
    const int D = static_cast<int>(docs.size());
    if (D <= 0 || query.empty() || max_select <= 0) return {};

    // 1. Extract query identifier & sub-token hashes + bigrams
    std::vector<uint64_t> q_u_raw, q_b_raw;
    extract_identifier_hashes(query, q_u_raw, true, &q_b_raw);
    if (q_u_raw.empty()) return {};

    std::unordered_map<uint64_t, int> u_map, b_map;
    u_map.reserve(q_u_raw.size() * 2);
    b_map.reserve(q_b_raw.size() * 2);
    for (uint64_t h : q_u_raw) {
        if (u_map.find(h) == u_map.end()) u_map.emplace(h, static_cast<int>(u_map.size()));
    }
    for (uint64_t h : q_b_raw) {
        if (b_map.find(h) == b_map.end()) b_map.emplace(h, static_cast<int>(b_map.size()));
    }
    const int QU = static_cast<int>(u_map.size());
    const int QB = static_cast<int>(b_map.size());

    // 2. Scan documents
    std::vector<int> df_u(static_cast<size_t>(QU), 0), df_b(static_cast<size_t>(QB), 0);
    std::vector<std::vector<std::pair<int, int>>> doc_u(static_cast<size_t>(D)), doc_b(static_cast<size_t>(D));
    std::vector<float> doc_len(static_cast<size_t>(D), 1.0f);
    std::vector<int> seen_u(static_cast<size_t>(QU), -1), pos_u(static_cast<size_t>(QU), -1);
    std::vector<int> seen_b(static_cast<size_t>(QB), -1), pos_b(static_cast<size_t>(QB), -1);
    std::vector<uint64_t> du_raw, db_raw;

    double sum_dl = 0.0;
    for (int d = 0; d < D; ++d) {
        du_raw.clear();
        db_raw.clear();
        extract_identifier_hashes(docs[d], du_raw, true, &db_raw);
        doc_len[d] = static_cast<float>(std::max<size_t>(1, du_raw.size()));
        sum_dl += doc_len[d];

        for (uint64_t h : du_raw) {
            auto it = u_map.find(h);
            if (it != u_map.end()) {
                const int qi = it->second;
                if (seen_u[qi] != d) {
                    seen_u[qi] = d;
                    df_u[qi]++;
                    pos_u[qi] = static_cast<int>(doc_u[d].size());
                    doc_u[d].emplace_back(qi, 1);
                } else {
                    doc_u[d][pos_u[qi]].second++;
                }
            }
        }
        for (uint64_t h : db_raw) {
            auto it = b_map.find(h);
            if (it != b_map.end()) {
                const int qi = it->second;
                if (seen_b[qi] != d) {
                    seen_b[qi] = d;
                    df_b[qi]++;
                    pos_b[qi] = static_cast<int>(doc_b[d].size());
                    doc_b[d].emplace_back(qi, 1);
                } else {
                    doc_b[d][pos_b[qi]].second++;
                }
            }
        }
    }

    const float avgdl = static_cast<float>(std::max(1.0, sum_dl / static_cast<double>(D)));
    const float Df = static_cast<float>(D);
    const int max_df_keep = std::max(1, static_cast<int>(0.92f * Df));
    const int eff_rare_cap = std::max(1, cfg.rare_entity_df_cap);

    std::vector<float> idf_u(static_cast<size_t>(QU), 0.0f), idf_b(static_cast<size_t>(QB), 0.0f);
    std::vector<int> u_to_rare(static_cast<size_t>(QU), -1);
    std::vector<float> rare_weights;

    for (int i = 0; i < QU; ++i) {
        if (df_u[i] > 0 && df_u[i] <= max_df_keep) {
            const float idf = std::log(1.0f + (Df - static_cast<float>(df_u[i]) + 0.5f) /
                                              (static_cast<float>(df_u[i]) + 0.5f));
            const float rb = (df_u[i] <= 2) ? 3.0f : ((df_u[i] <= 4) ? 1.6f : 1.0f);
            idf_u[i] = idf * idf * rb;
            if (df_u[i] <= eff_rare_cap && D >= 4) {
                u_to_rare[i] = static_cast<int>(rare_weights.size());
                rare_weights.push_back(idf_u[i]);
            }
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_b[i] > 0 && df_b[i] <= max_df_keep) {
            const float idf = std::log(1.0f + (Df - static_cast<float>(df_b[i]) + 0.5f) /
                                              (static_cast<float>(df_b[i]) + 0.5f));
            idf_b[i] = cfg.bigram_weight * idf * idf;
        }
    }

    std::vector<float> scores(static_cast<size_t>(D), 0.0f);
    std::vector<std::vector<int>> doc_rare(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) {
        const float len_norm = cfg.bm25_k1 * (1.0f - cfg.bm25_b + cfg.bm25_b * (doc_len[d] / avgdl));
        float sc = (prior_boosts && d < static_cast<int>(prior_boosts->size())) ? (*prior_boosts)[d] : 0.0f;
        for (const auto& [qi, tf] : doc_u[d]) {
            if (idf_u[qi] > 0.0f) {
                const float tff = static_cast<float>(tf);
                sc += idf_u[qi] * (tff * (cfg.bm25_k1 + 1.0f)) / (tff + len_norm);
            }
            if (u_to_rare[qi] >= 0) doc_rare[d].push_back(u_to_rare[qi]);
        }
        for (const auto& [qi, tf] : doc_b[d]) {
            if (idf_b[qi] > 0.0f) {
                const float tff = static_cast<float>(tf);
                sc += idf_b[qi] * (tff * (cfg.bm25_k1 + 1.0f)) / (tff + len_norm);
            }
        }
        scores[d] = sc;
    }

    auto make_vec = [&](int d) -> detail::SparseHashVec {
        std::vector<uint64_t> hs;
        extract_identifier_hashes(docs[d], hs, false, nullptr);
        std::vector<std::pair<uint64_t, float>> raw;
        raw.reserve(hs.size());
        for (uint64_t h : hs) raw.emplace_back(h, 1.0f);
        return detail::build_sparse_hash_vec(raw);
    };

    return detail::run_starved_entity_mmr(
        D, scores, doc_rare, rare_weights, {}, make_vec, max_select, cfg);
}

} // namespace hf
