#pragma once
// Shared PHOTON-DSA v3 structural segment + Tri-Signal surgical needle tile selector.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "photon_lexical_scorer.hpp"

namespace hf {

inline int photon_dsa_adaptive_budget(int n_tiles) {
    return std::clamp(
        static_cast<int>(48.0 + 1.8 * std::sqrt(static_cast<double>(std::max(0, n_tiles)))),
        72, 120);
}

// PHOTON-DSA: Domain-agnostic Structural Segment Partitioner + Segment-Level Inverted Index
// + Relevance-Gated Submodular Greedy Weighted Set Cover (Persistent Multi-Turn Coverage!).
struct PhotonDsaSegment {
    int t_lo; // inclusive 48-token tile index
    int t_hi; // exclusive 48-token tile index
};

inline std::vector<PhotonDsaSegment> photon_dsa_build_segments(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    int max_seg_tiles = 40,
    int64_t* out_delim = nullptr,
    int64_t* out_role  = nullptr
) {
    std::vector<PhotonDsaSegment> segs;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0) return segs;

    // 1. O(N) scan for high-ID special/control delimiter tokens (e.g. <|im_start|>, <|start_header_id|>, etc.)
    // Require >= 2 distinct following tokens (roles) so closing markers like <|im_end|>\n are NOT chosen!
    std::unordered_map<int64_t, int> spec_cnt;
    std::unordered_map<int64_t, std::unordered_map<int64_t, int>> spec_next;
    spec_cnt.reserve(64);
    for (int i = 0; i + 1 < N_pre; ++i) {
        const int64_t tok = full_tokens[comp_start + i];
        if (tok >= 151640) {
            spec_cnt[tok]++;
            spec_next[tok][full_tokens[comp_start + i + 1]]++;
        }
    }
    int64_t best_delim = -1;
    int best_delim_cnt = 0;
    for (const auto& kv : spec_cnt) {
        if (kv.second >= 6 && kv.second <= N_pre / 32 && spec_next[kv.first].size() >= 2 &&
            kv.second > best_delim_cnt) {
            best_delim = kv.first;
            best_delim_cnt = kv.second;
        }
    }

    std::vector<int> raw_cuts; // token offsets relative to comp_start
    int64_t init_role = -1;
    if (best_delim >= 0) {
        std::unordered_map<int64_t, int> role_cnt;
        std::unordered_map<int64_t, int> role_first;
        std::vector<std::pair<int, int64_t>> marks;
        marks.reserve(static_cast<size_t>(best_delim_cnt));
        for (int i = 0; i + 1 < N_pre; ++i) {
            if (full_tokens[comp_start + i] == best_delim) {
                // Skip sub-messages whose body starts immediately with a special wrapper tag
                // (e.g. <|im_start|>user\n<tool_response> -> belongs INSIDE the enclosing user turn!)
                const bool is_special_submsg =
                    ((i + 2 < N_pre && full_tokens[comp_start + i + 2] >= 151640) ||
                     (i + 3 < N_pre && full_tokens[comp_start + i + 3] >= 151640));
                if (is_special_submsg) continue;
                const int64_t r = full_tokens[comp_start + i + 1];
                marks.push_back({i, r});
                role_cnt[r]++;
                if (role_first.find(r) == role_first.end()) role_first[r] = i;
            }
        }
        // Pick cycle-initiator role: minimum frequency >= 4 (e.g. 'user' in user/tool/assistant loops!),
        // tie-broken by earliest occurrence (e.g. 'user' in equal-freq user/assistant chats!).
        int best_rc = INT_MAX;
        int best_first = INT_MAX;
        for (const auto& kv : role_cnt) {
            if (kv.second >= 4) {
                const int rf = role_first[kv.first];
                if (kv.second < best_rc || (kv.second == best_rc && rf < best_first)) {
                    best_rc = kv.second;
                    best_first = rf;
                    init_role = kv.first;
                }
            }
        }
        if (init_role >= 0) {
            for (const auto& mk : marks) {
                if (mk.second == init_role) raw_cuts.push_back(mk.first);
            }
        } else {
            for (const auto& mk : marks) raw_cuts.push_back(mk.first);
        }
    }

    if (out_delim) *out_delim = best_delim;
    if (out_role)  *out_role  = init_role;

    // Convert token cuts to tile ranges [t_lo, t_hi)
    std::vector<int> tile_cuts;
    tile_cuts.push_back(0);
    if (raw_cuts.size() >= 3) {
        for (int c : raw_cuts) {
            const int tc = std::max(0, std::min(n_tiles, c / 48));
            if (tc > tile_cuts.back()) tile_cuts.push_back(tc);
        }
    } else {
        // Fallback for unstructured single-document prompts: ~24-tile (1,152-tok) structural blocks
        const int step = std::min(24, max_seg_tiles);
        for (int tc = step; tc < n_tiles; tc += step) tile_cuts.push_back(tc);
    }
    if (tile_cuts.back() < n_tiles) tile_cuts.push_back(n_tiles);

    // Split overly long segments (> max_seg_tiles) and merge tiny fragments (< 4 tiles)
    for (size_t i = 0; i + 1 < tile_cuts.size(); ++i) {
        int a = tile_cuts[i];
        int b = tile_cuts[i + 1];
        if (b <= a) continue;
        if (b - a < 4 && !segs.empty() && (b - segs.back().t_lo) <= max_seg_tiles) {
            segs.back().t_hi = b;
            continue;
        }
        while (b - a > max_seg_tiles) {
            int mid = a + max_seg_tiles;
            // Snap split to an inner delimiter if one exists in [a + max_seg_tiles/2 .. a + max_seg_tiles]
            if (best_delim >= 0) {
                for (int p = (a + max_seg_tiles) * 48; p >= (a + max_seg_tiles / 2) * 48; --p) {
                    if (p < N_pre && full_tokens[comp_start + p] == best_delim) {
                        const int st = p / 48;
                        if (st > a + 4 && st < b) { mid = st; break; }
                    }
                }
            }
            segs.push_back({a, mid});
            a = mid;
        }
        if (b > a) {
            if (b - a < 4 && !segs.empty() && (b - segs.back().t_lo) <= max_seg_tiles) {
                segs.back().t_hi = b;
            } else {
                segs.push_back({a, b});
            }
        }
    }
    return segs;
}

inline std::vector<int> photon_dsa_select_segments(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    const int64_t* query_tokens,
    int query_len,
    const std::vector<uint8_t>& already_exact_tile,
    int budget_tiles,
    bool is_warm_turn,
    bool dbg = false
) {
    std::vector<int> out;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0 || query_len <= 0 || budget_tiles <= 0) return out;

    static const int max_seg_tiles = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MAX_SEG");
        return s ? std::max(8, std::atoi(s)) : 42;
    }();
    static const float gamma_decay = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_GAMMA");
        return s ? static_cast<float>(std::atof(s)) : 0.30f;
    }();
    static const float stop_rem_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_STOP_WARM");
        return s ? static_cast<float>(std::atof(s)) : 0.22f;
    }();
    static const float min_gain_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MINGAIN_WARM");
        return s ? static_cast<float>(std::atof(s)) : 0.012f;
    }();
    static const int max_coh_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MAX_COH");
        return s ? std::atoi(s) : 3;
    }();

    int64_t d_tok = -1, r_tok = -1;
    std::vector<PhotonDsaSegment> segs = photon_dsa_build_segments(
        full_tokens, comp_start, N_pre, max_seg_tiles, &d_tok, &r_tok);
    const int S = static_cast<int>(segs.size());
    if (S <= 0) return out;

    // 1. Isolate CURRENT turn's query tokens: snap start to the LAST initiating turn boundary
    // inside query_tokens so the PREVIOUS turn's assistant response never pollutes the query!
    int q_start = std::max(0, query_len - 1536);
    if (d_tok >= 0 && r_tok >= 0) {
        const int min_turn_toks = is_warm_turn ? 8 : 64;
        for (int i = query_len - 4; i >= q_start; --i) {
            if (query_tokens[i] == d_tok && query_tokens[i + 1] == r_tok) {
                const bool is_spec_sub =
                    (query_tokens[i + 2] >= 151640) || (query_tokens[i + 3] >= 151640);
                if (!is_spec_sub && (query_len - i) >= min_turn_toks) {
                    q_start = i;
                    break;
                }
            }
        }
    } else if (is_warm_turn) {
        // Fallback when compressed prefix had no chat delimiters (e.g. single-block long doc):
        // strip the preceding assistant reply by snapping to the last special turn-start before
        // the trailing generation prompt (<|im_start|>assistant\n).
        for (int i = query_len - 8; i >= q_start; --i) {
            if (query_tokens[i] >= 151640 && query_tokens[i + 1] < 151640) {
                q_start = i;
                break;
            }
        }
    }
    const int q_win = query_len - q_start;
    const int64_t* q_ptr = query_tokens + q_start;
    // Universal Tail-of-Query Recency Salience: in chat, RAG, and agentic tool-use prompts,
    // the closing ~128 tokens of the active turn carry the immediate command / closing schema /
    // transformation directive (and for short QA queries, cover the entire question!).
    // Boosting the tail prevents bulky middle tool payloads from drowning out the active intent.
    const int tail_sal_start = std::max(0, q_win - 128);
    static const float intent_boost = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_INTENT_BOOST");
        return s ? static_cast<float>(std::atof(s)) : 6.0f;
    }();
    auto pack_bi = [](int64_t a, int64_t b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    };

    std::unordered_map<int64_t, int> u_idx; u_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::unordered_map<uint64_t, int> b_idx; b_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::vector<uint8_t> u_in_intent; u_in_intent.reserve(static_cast<size_t>(q_win));
    std::vector<uint8_t> b_in_intent; b_in_intent.reserve(static_cast<size_t>(q_win));
    for (int i = 0; i < q_win; ++i) {
        const uint8_t in_sal = (i >= tail_sal_start) ? 1u : 0u;
        auto iu = u_idx.find(q_ptr[i]);
        if (iu == u_idx.end()) {
            const int id = static_cast<int>(u_idx.size());
            u_idx[q_ptr[i]] = id;
            u_in_intent.push_back(in_sal);
        } else if (in_sal) {
            u_in_intent[iu->second] = 1u;
        }
        if (i + 1 < q_win) {
            const uint64_t bk = pack_bi(q_ptr[i], q_ptr[i + 1]);
            const uint8_t bi_sal = (i >= tail_sal_start) ? 1u : 0u;
            auto ib = b_idx.find(bk);
            if (ib == b_idx.end()) {
                const int id = static_cast<int>(b_idx.size());
                b_idx[bk] = id;
                b_in_intent.push_back(bi_sal);
            } else if (bi_sal) {
                b_in_intent[ib->second] = 1u;
            }
        }
    }
    const int QU = static_cast<int>(u_idx.size());
    const int QB = static_cast<int>(b_idx.size());
    if (QU == 0) return out;

    // 2. Build segment-level postings & document frequencies in O(N)
    std::vector<int> df_u(static_cast<size_t>(QU), 0), seen_u(static_cast<size_t>(QU), -1);
    std::vector<int> df_b(static_cast<size_t>(QB), 0), seen_b(static_cast<size_t>(QB), -1);
    std::vector<std::vector<int>> seg_u(static_cast<size_t>(S)), seg_b(static_cast<size_t>(S));
    for (int s = 0; s < S; ++s) {
        const int p0 = comp_start + segs[s].t_lo * 48;
        const int p1 = comp_start + segs[s].t_hi * 48;
        auto& su = seg_u[s];
        auto& sb = seg_b[s];
        for (int p = p0; p < p1; ++p) {
            auto iu = u_idx.find(full_tokens[p]);
            if (iu != u_idx.end()) {
                const int qi = iu->second;
                if (seen_u[qi] != s) { seen_u[qi] = s; df_u[qi]++; su.push_back(qi); }
            }
            if (p + 1 < p1) {
                auto ib = b_idx.find(pack_bi(full_tokens[p], full_tokens[p + 1]));
                if (ib != b_idx.end()) {
                    const int qi = ib->second;
                    if (seen_b[qi] != s) { seen_b[qi] = s; df_b[qi]++; sb.push_back(qi); }
                }
            }
        }
    }

    // 3. Segment-level IDF^2 weights (boilerplate appearing in >= 95% of segments gets exact 0!)
    std::vector<float> w_u(static_cast<size_t>(QU), 0.0f);
    std::vector<float> w_b(static_cast<size_t>(QB), 0.0f);
    const float s1 = static_cast<float>(S) + 1.0f;
    const int max_df_keep = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
    double total_q_w = 0.0;
    for (int i = 0; i < QU; ++i) {
        if (df_u[i] > 0 && df_u[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_u[i]) + 0.5f));
            const float hdr_m = u_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (u_in_intent[i] && df_u[i] <= 2) ? 4.0f : 1.0f;
            w_u[i] = v * v * hdr_m * needle;
            total_q_w += w_u[i];
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_b[i] > 0 && df_b[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_b[i]) + 0.5f));
            const float hdr_m = b_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (b_in_intent[i] && df_b[i] <= 2) ? 4.0f : 1.0f;
            w_b[i] = 2.5f * v * v * hdr_m * needle;
            total_q_w += w_b[i];
        }
    }
    if (total_q_w <= 1e-6) {
        // Fallback for uniform/repeated-domain prompts where every query term appears across >90% of segments:
        // retain smooth log-IDF weights without dropping high-DF domain terms so DSA still scores segments.
        for (int i = 0; i < QU; ++i) {
            if (df_u[i] > 0) {
                const float v = std::log(1.0f + s1 / (static_cast<float>(df_u[i]) + 0.5f));
                const float hdr_m = u_in_intent[i] ? intent_boost : 1.0f;
                w_u[i] = v * v * hdr_m;
                total_q_w += w_u[i];
            }
        }
        for (int i = 0; i < QB; ++i) {
            if (df_b[i] > 0) {
                const float v = std::log(1.0f + s1 / (static_cast<float>(df_b[i]) + 0.5f));
                const float hdr_m = b_in_intent[i] ? intent_boost : 1.0f;
                w_b[i] = 2.5f * v * v * hdr_m;
                total_q_w += w_b[i];
            }
        }
        if (total_q_w <= 1e-6) return out;
    }

    // 4. Phrase-Coherence score per segment (normalized bigram overlap -> identifies same-task/same-schema segments!)
    std::vector<float> coh(static_cast<size_t>(S), 0.0f);
    float max_coh = 0.0f;
    for (int s = 0; s < S; ++s) {
        float c = 0.0f;
        for (int qi : seg_b[s]) c += w_b[qi];
        coh[s] = c;
        if (c > max_coh) max_coh = c;
    }
    std::vector<float> ncoh(static_cast<size_t>(S), 0.0f);
    for (int s = 0; s < S; ++s) {
        ncoh[s] = (max_coh > 1e-6f) ? (coh[s] / max_coh) : 0.0f;
    }

    // 5. Persistent Coverage Accounting: pre-discount features already covered by COHERENT exact segments!
    std::vector<float> rem_u = w_u;
    std::vector<float> rem_b = w_b;
    std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0u);
    int n_already_coherent = 0;
    for (int s = 0; s < S; ++s) {
        int ex_cnt = 0;
        const int slen = segs[s].t_hi - segs[s].t_lo;
        for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
            if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) ++ex_cnt;
        }
        if (ex_cnt * 5 >= slen * 4) { // >= 80% exact
            seg_done[s] = 1u;
            if (ncoh[s] >= 0.45f) {
                ++n_already_coherent;
                for (int qi : seg_u[s]) rem_u[qi] *= gamma_decay;
                for (int qi : seg_b[s]) rem_b[qi] *= gamma_decay;
            }
        }
    }

    auto sum_rem = [&]() {
        double r = 0.0;
        for (float x : rem_u) r += x;
        for (float x : rem_b) r += x;
        return r;
    };
    const double init_rem_frac = sum_rem() / total_q_w;
    if (is_warm_turn && (init_rem_frac < stop_rem_warm || n_already_coherent >= max_coh_warm)) {
        if (dbg) {
            std::fprintf(stderr, "[PHOTON-DSA] warm SKIP (already covered): S=%d q_win=%d coh_exact=%d init_rem=%.3f\n",
                         S, q_win, n_already_coherent, init_rem_frac);
        }
        return out;
    }

    // 6. Submodular Greedy Weighted Set Cover over Structural Segments
    std::vector<uint8_t> picked_tile(static_cast<size_t>(n_tiles), 0u);
    for (int t = 0; t < n_tiles; ++t) {
        if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) picked_tile[t] = 1u;
    }
    const float min_gain = is_warm_turn ? min_gain_warm : 0.008f;
    std::vector<int> chosen_segs;
    int cur_coh_cnt = n_already_coherent;
    while (static_cast<int>(out.size()) < budget_tiles) {
        if (is_warm_turn && cur_coh_cnt >= max_coh_warm) break;
        int best_s = -1;
        double best_sc = -1.0;
        double best_raw_gain = 0.0;
        for (int s = 0; s < S; ++s) {
            if (seg_done[s]) continue;
            // Never burn refresh compute on incoherent off-task segments once coherent ones exist!
            if (max_coh > 1e-6f && ncoh[s] < 0.35f) continue;
            int new_cnt = 0;
            for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
                if (!picked_tile[t]) ++new_cnt;
            }
            if (new_cnt <= 0) { seg_done[s] = 1u; continue; }
            // Avoid partially slicing a segment at the end unless it is the very first pick
            if (!chosen_segs.empty() && static_cast<int>(out.size()) + new_cnt > budget_tiles + 8) continue;

            double mg = 0.0;
            for (int qi : seg_u[s]) mg += rem_u[qi];
            for (int qi : seg_b[s]) mg += rem_b[qi];
            const double nc = ncoh[s];
            const double mult = 0.15 + 2.85 * nc * nc;
            const double rec  = 1.0 + 0.15 * (static_cast<double>(s) / static_cast<double>(std::max(1, S - 1)));
            const double sc   = (mg * mult * rec) / std::max(8.0, static_cast<double>(new_cnt));
            if (sc > best_sc) {
                best_sc = sc;
                best_s = s;
                best_raw_gain = mg;
            }
        }
        if (best_s < 0) break;
        if (!chosen_segs.empty() && (best_raw_gain / total_q_w) < min_gain) break;
        if (is_warm_turn && chosen_segs.empty() && (best_raw_gain / total_q_w) < min_gain) break;

        seg_done[best_s] = 1u;
        chosen_segs.push_back(best_s);
        if (ncoh[best_s] >= 0.45f) ++cur_coh_cnt;
        for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi && static_cast<int>(out.size()) < budget_tiles + 8; ++t) {
            if (!picked_tile[t]) {
                picked_tile[t] = 1u;
                out.push_back(t);
            }
        }
        for (int qi : seg_u[best_s]) rem_u[qi] *= gamma_decay;
        for (int qi : seg_b[best_s]) rem_b[qi] *= gamma_decay;
        if (is_warm_turn && (sum_rem() / total_q_w) < stop_rem_warm) break;
    }

    if (dbg) {
        const double fin_rem = sum_rem() / total_q_w;
        std::fprintf(stderr, "[PHOTON-DSA] %s S=%d q_win=%d delim=%lld role=%lld coh_exact=%d picked_segs=%zu tiles=%zu/%d rem=%.3f->%.3f segs=[",
                     is_warm_turn ? "warm" : "cold", S, q_win,
                     static_cast<long long>(d_tok), static_cast<long long>(r_tok),
                     n_already_coherent, chosen_segs.size(), out.size(), n_tiles, init_rem_frac, fin_rem);
        for (size_t i = 0; i < chosen_segs.size(); ++i) {
            const int s = chosen_segs[i];
            std::fprintf(stderr, "%s%d(t=%d..%d,c=%.2f)", i ? "," : "", s, segs[s].t_lo, segs[s].t_hi, ncoh[s]);
        }
        std::fprintf(stderr, "]\n");
    }

    std::sort(out.begin(), out.end());
    return out;
}

// PHOTON-DSA v3: Hybrid Structural Segment + Surgical Needle Tri-Signal Selector
// Preserves continuous GDN passes over unbroken structural segments while allowing up to a small
// capped number of surgical rare-needle 3-tile islands (caught by L3 QSA Indexer + rare lexical IDF)
// so buried facts inside skipped segments are never dropped at 32K/128K+.
inline std::vector<int> photon_dsa_select_tiles_v3(
    const int64_t* full_tokens,
    int comp_start,
    int N_pre,
    const int64_t* query_tokens,
    int query_len,
    const std::vector<float>& idx_scores,  // [n_tiles] L3 QSA indexer probe scores (empty if unavailable)
    const std::vector<float>& sem_scores,  // [n_tiles] Post-L2 Cosine probe scores (empty if unavailable)
    const std::vector<float>& nov_scores,  // [n_tiles] k-NN Novelty scores (empty if unavailable)
    const std::vector<uint8_t>& already_exact_tile,
    int budget_tiles,
    bool is_warm_turn,
    bool dbg = false,
    int max_seg_tiles = 20
) {
    std::vector<int> out;
    const int n_tiles = N_pre / 48;
    if (n_tiles <= 0 || query_len <= 0 || budget_tiles <= 0) return out;

    static const float gamma_decay = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_GAMMA");
        return s ? static_cast<float>(std::atof(s)) : 0.30f;
    }();
    static const float stop_rem_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_STOP_WARM");
        return s ? static_cast<float>(std::atof(s)) : 0.22f;
    }();
    static const float min_gain_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MINGAIN_WARM");
        return s ? static_cast<float>(std::atof(s)) : 0.012f;
    }();
    static const int max_coh_warm = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_MAX_COH");
        return s ? std::atoi(s) : 3;
    }();
    static const float intent_boost = []() {
        const char* s = std::getenv("HF_PHOTON_DSA_INTENT_BOOST");
        return s ? static_cast<float>(std::atof(s)) : 6.0f;
    }();

    int64_t d_tok = -1, r_tok = -1;
    std::vector<PhotonDsaSegment> segs = photon_dsa_build_segments(
        full_tokens, comp_start, N_pre, max_seg_tiles, &d_tok, &r_tok);
    const int S = static_cast<int>(segs.size());
    if (S <= 0) return out;

    // 1. Isolate active turn query (skip prior assistant turn on warm/multi-turn prompts)
    int q_start = std::max(0, query_len - 1536);
    if (d_tok >= 0 && r_tok >= 0) {
        const int min_turn_toks = is_warm_turn ? 8 : 64;
        for (int i = query_len - 4; i >= q_start; --i) {
            if (query_tokens[i] == d_tok && query_tokens[i + 1] == r_tok) {
                const bool is_spec_sub =
                    (query_tokens[i + 2] >= 151640) || (query_tokens[i + 3] >= 151640);
                if (!is_spec_sub && (query_len - i) >= min_turn_toks) {
                    q_start = i;
                    break;
                }
            }
        }
    } else if (is_warm_turn) {
        for (int i = query_len - 8; i >= q_start; --i) {
            if (query_tokens[i] >= 151640 && query_tokens[i + 1] < 151640) {
                q_start = i;
                break;
            }
        }
    }
    const int q_win = query_len - q_start;
    const int64_t* q_ptr = query_tokens + q_start;
    const int tail_sal_start = std::max(0, q_win - 128);
    auto pack_bi = [](int64_t a, int64_t b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    };

    std::unordered_map<int64_t, int> u_idx; u_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::unordered_map<uint64_t, int> b_idx; b_idx.reserve(static_cast<size_t>(q_win) * 2);
    std::vector<uint8_t> u_in_intent; u_in_intent.reserve(static_cast<size_t>(q_win));
    std::vector<uint8_t> b_in_intent; b_in_intent.reserve(static_cast<size_t>(q_win));
    for (int i = 0; i < q_win; ++i) {
        const uint8_t in_sal = (i >= tail_sal_start) ? 1u : 0u;
        auto iu = u_idx.find(q_ptr[i]);
        if (iu == u_idx.end()) {
            const int id = static_cast<int>(u_idx.size());
            u_idx[q_ptr[i]] = id;
            u_in_intent.push_back(in_sal);
        } else if (in_sal) {
            u_in_intent[iu->second] = 1u;
        }
        if (i + 1 < q_win) {
            const uint64_t bk = pack_bi(q_ptr[i], q_ptr[i + 1]);
            auto ib = b_idx.find(bk);
            if (ib == b_idx.end()) {
                const int id = static_cast<int>(b_idx.size());
                b_idx[bk] = id;
                b_in_intent.push_back(in_sal);
            } else if (in_sal) {
                b_in_intent[ib->second] = 1u;
            }
        }
    }
    const int QU = static_cast<int>(u_idx.size());
    const int QB = static_cast<int>(b_idx.size());

    // 2. Build both segment-level AND tile-level inverted indices in one linear pass over N_pre!
    const bool use_bm25_mmr = photon_bm25_mmr_enabled();
    std::vector<int> seg_of_tile(static_cast<size_t>(n_tiles), 0);
    double sum_seg_len = 0.0;
    for (int s = 0; s < S; ++s) {
        sum_seg_len += std::max(1, segs[s].t_hi - segs[s].t_lo);
        for (int t = segs[s].t_lo; t < segs[s].t_hi && t < n_tiles; ++t) {
            seg_of_tile[t] = s;
        }
    }
    const float avg_seg_len = static_cast<float>(std::max(1.0, sum_seg_len / static_cast<double>(S)));
    std::vector<int> df_su(static_cast<size_t>(QU), 0), seen_su(static_cast<size_t>(QU), -1);
    std::vector<int> df_sb(static_cast<size_t>(QB), 0), seen_sb(static_cast<size_t>(QB), -1);
    std::vector<int> pos_su(static_cast<size_t>(QU), -1), pos_sb(static_cast<size_t>(QB), -1);
    std::vector<int> df_tu(static_cast<size_t>(QU), 0), seen_tu(static_cast<size_t>(QU), -1);
    std::vector<int> df_tb(static_cast<size_t>(QB), 0), seen_tb(static_cast<size_t>(QB), -1);
    std::vector<std::vector<int>> seg_u(static_cast<size_t>(S)), seg_b(static_cast<size_t>(S));
    std::vector<std::vector<int>> seg_u_tf(static_cast<size_t>(S)), seg_b_tf(static_cast<size_t>(S));
    std::vector<std::vector<int>> tu(static_cast<size_t>(n_tiles)), tb(static_cast<size_t>(n_tiles));
    for (int t = 0; t < n_tiles; ++t) {
        const int s = seg_of_tile[t];
        const int p0 = comp_start + t * 48;
        const int p1 = p0 + 48;
        for (int p = p0; p < p1; ++p) {
            auto iu = u_idx.find(full_tokens[p]);
            if (iu != u_idx.end()) {
                const int qi = iu->second;
                if (seen_tu[qi] != t) { seen_tu[qi] = t; df_tu[qi]++; tu[t].push_back(qi); }
                if (seen_su[qi] != s) {
                    seen_su[qi] = s;
                    df_su[qi]++;
                    pos_su[qi] = static_cast<int>(seg_u[s].size());
                    seg_u[s].push_back(qi);
                    seg_u_tf[s].push_back(1);
                } else {
                    seg_u_tf[s][pos_su[qi]]++;
                }
            }
            if (p + 1 < p1) {
                auto ib = b_idx.find(pack_bi(full_tokens[p], full_tokens[p + 1]));
                if (ib != b_idx.end()) {
                    const int qi = ib->second;
                    if (seen_tb[qi] != t) { seen_tb[qi] = t; df_tb[qi]++; tb[t].push_back(qi); }
                    if (seen_sb[qi] != s) {
                        seen_sb[qi] = s;
                        df_sb[qi]++;
                        pos_sb[qi] = static_cast<int>(seg_b[s].size());
                        seg_b[s].push_back(qi);
                        seg_b_tf[s].push_back(1);
                    } else {
                        seg_b_tf[s][pos_sb[qi]]++;
                    }
                }
            }
        }
    }

    // 3. Segment IDF^2 weights + Rare-Tile needle weights
    std::vector<float> w_u(static_cast<size_t>(QU), 0.0f), w_b(static_cast<size_t>(QB), 0.0f);
    std::vector<float> w_rare_u(static_cast<size_t>(QU), 0.0f), w_rare_b(static_cast<size_t>(QB), 0.0f);
    const float s1 = static_cast<float>(S) + 1.0f;
    const float nt1 = static_cast<float>(n_tiles) + 1.0f;
    const int max_df_keep = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
    double total_q_w = 0.0;
    for (int i = 0; i < QU; ++i) {
        if (df_su[i] > 0 && df_su[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_su[i]) + 0.5f));
            const float hdr_m = u_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (u_in_intent[i] && df_su[i] <= 2) ? 4.0f : 1.0f;
            w_u[i] = v * v * hdr_m * needle;
            total_q_w += w_u[i];
        }
        if (df_tu[i] > 0 && df_tu[i] <= 6) {
            const float tv = std::log(nt1 / (static_cast<float>(df_tu[i]) + 0.5f));
            w_rare_u[i] = tv * tv * (u_in_intent[i] ? 3.0f : 1.0f);
        }
    }
    for (int i = 0; i < QB; ++i) {
        if (df_sb[i] > 0 && df_sb[i] <= max_df_keep) {
            const float v = std::log(s1 / (static_cast<float>(df_sb[i]) + 0.5f));
            const float hdr_m = b_in_intent[i] ? intent_boost : 1.0f;
            const float needle = (b_in_intent[i] && df_sb[i] <= 2) ? 4.0f : 1.0f;
            w_b[i] = 2.5f * v * v * hdr_m * needle;
            total_q_w += w_b[i];
        }
        if (df_tb[i] > 0 && df_tb[i] <= 6) {
            const float tv = std::log(nt1 / (static_cast<float>(df_tb[i]) + 0.5f));
            w_rare_b[i] = 2.5f * tv * tv * (b_in_intent[i] ? 3.0f : 1.0f);
        }
    }
    if (total_q_w <= 1e-6) {
        for (int i = 0; i < QU; ++i) {
            if (df_su[i] > 0) {
                const float v = std::log(1.0f + s1 / (static_cast<float>(df_su[i]) + 0.5f));
                w_u[i] = v * v * (u_in_intent[i] ? intent_boost : 1.0f);
                total_q_w += w_u[i];
            }
        }
        for (int i = 0; i < QB; ++i) {
            if (df_sb[i] > 0) {
                const float v = std::log(1.0f + s1 / (static_cast<float>(df_sb[i]) + 0.5f));
                w_b[i] = 2.5f * v * v * (b_in_intent[i] ? intent_boost : 1.0f);
                total_q_w += w_b[i];
            }
        }
    }

    // 4. Z-normalize GPU Tri-Signal [idx, sem, nov] cleanly (no raw blowup)
    auto znorm_pos = [&](const std::vector<float>& src) -> std::vector<float> {
        std::vector<float> res(static_cast<size_t>(n_tiles), 0.0f);
        if (static_cast<int>(src.size()) != n_tiles) return res;
        double sum = 0.0, sq = 0.0;
        for (float v : src) { sum += v; sq += double(v) * v; }
        double mean = sum / static_cast<double>(n_tiles);
        double var = std::max(1e-12, (sq / static_cast<double>(n_tiles)) - mean * mean);
        double sd = std::sqrt(var);
        for (int t = 0; t < n_tiles; ++t) {
            float z = static_cast<float>((src[t] - mean) / sd);
            if (z > 0.0f) res[t] = std::min(4.0f, z);
        }
        return res;
    };
    std::vector<float> z_idx = znorm_pos(idx_scores);
    std::vector<float> z_sem = znorm_pos(sem_scores);
    std::vector<float> z_nov = znorm_pos(nov_scores);

    // 5. Persistent coverage accounting + warm early exit
    std::vector<float> coh(static_cast<size_t>(S), 0.0f);
    float max_coh = 0.0f;
    for (int s = 0; s < S; ++s) {
        float c = 0.0f;
        for (int qi : seg_b[s]) c += w_b[qi];
        coh[s] = c;
        if (c > max_coh) max_coh = c;
    }
    std::vector<float> ncoh(static_cast<size_t>(S), 0.0f);
    for (int s = 0; s < S; ++s) ncoh[s] = (max_coh > 1e-6f) ? (coh[s] / max_coh) : 0.0f;

    std::vector<float> rem_u = w_u, rem_b = w_b;
    std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0u);
    std::vector<uint8_t> picked(static_cast<size_t>(n_tiles), 0u);
    for (int t = 0; t < n_tiles; ++t) {
        if (t < static_cast<int>(already_exact_tile.size()) && already_exact_tile[t]) picked[t] = 1u;
    }
    int n_already_coherent = 0;
    for (int s = 0; s < S; ++s) {
        int ex_cnt = 0;
        const int slen = segs[s].t_hi - segs[s].t_lo;
        for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) if (picked[t]) ++ex_cnt;
        if (ex_cnt * 5 >= slen * 4) {
            seg_done[s] = 1u;
            if (ncoh[s] >= 0.45f) {
                ++n_already_coherent;
                for (int qi : seg_u[s]) rem_u[qi] *= gamma_decay;
                for (int qi : seg_b[s]) rem_b[qi] *= gamma_decay;
            }
        }
    }
    auto sum_rem = [&]() {
        double r = 0.0;
        for (float x : rem_u) r += x;
        for (float x : rem_b) r += x;
        return r;
    };
    const double init_rem_frac = (total_q_w > 1e-6) ? (sum_rem() / total_q_w) : 1.0;
    if (is_warm_turn && (init_rem_frac < stop_rem_warm || n_already_coherent >= max_coh_warm)) {
        if (dbg) {
            std::fprintf(stderr, "[PHOTON-DSA v3] warm SKIP (covered): S=%d coh=%d rem=%.3f\n",
                         S, n_already_coherent, init_rem_frac);
        }
        return out;
    }

    // 6. Phase A (Cold turns / Needle defense): up to max 6 sharp rare-needle / top-indexer 3-tile spikes!
    // Capped at <= min(24, budget_tiles/4) tiles so GDN continuity over structural segments is preserved.
    // With BM25+MMR enabled, starved-entity lifting ensures each distinct rare query entity gets covered
    // before spending extra needle slots on already-covered entities.
    int needle_tiles = 0, needle_peaks = 0;
    if (!is_warm_turn && n_tiles >= 64) {
        std::vector<float> rem_ru = w_rare_u, rem_rb = w_rare_b;
        std::vector<uint8_t> rare_u_cov(static_cast<size_t>(QU), 0u);
        const int max_needle_tiles = std::min(24, budget_tiles / 4);
        const int max_needles = 6;
        std::vector<int> needle_centers;
        while (needle_peaks < max_needles && needle_tiles + 3 <= max_needle_tiles) {
            int best_t = -1;
            float best_spike = 0.0f;
            for (int t = 0; t < n_tiles; ++t) {
                if (picked[t]) continue;
                bool near_c = false;
                for (int c : needle_centers) {
                    if (std::abs(t - c) <= 4) { near_c = true; break; }
                }
                if (near_c) continue;
                float rlex = 0.0f;
                int uncov_rare_intent = 0;
                for (int qi : tu[t]) {
                    rlex += rem_ru[qi];
                    if (use_bm25_mmr && u_in_intent[qi] && df_tu[qi] > 0 && df_tu[qi] <= 3 && !rare_u_cov[qi]) {
                        ++uncov_rare_intent;
                    }
                }
                for (int qi : tb[t]) rlex += rem_rb[qi];
                const float gpu_pk = 1.15f * z_idx[t] + 0.35f * z_sem[t];
                const float r_norm = (rlex > 40.0f) ? std::min(6.0f, rlex * 0.05f) : 0.0f;
                const float lift = (use_bm25_mmr && uncov_rare_intent > 0)
                    ? (1.75f * static_cast<float>(std::min(3, uncov_rare_intent)))
                    : 0.0f;
                if (r_norm <= 0.0f && z_idx[t] < 2.80f && lift <= 0.0f) continue;
                const float sc = r_norm + gpu_pk + lift;
                if (sc > best_spike) {
                    best_spike = sc;
                    best_t = t;
                }
            }
            if (best_t < 0 || best_spike < 3.2f) break;
            needle_centers.push_back(best_t);
            ++needle_peaks;
            auto add_nt = [&](int tid) {
                if (tid < 0 || tid >= n_tiles || picked[tid] || static_cast<int>(out.size()) >= budget_tiles) return;
                picked[tid] = 1u;
                out.push_back(tid);
                ++needle_tiles;
                for (int qi : tu[tid]) {
                    rem_u[qi] *= 0.25f;
                    rem_ru[qi] *= 0.05f;
                    rare_u_cov[qi] = 1u;
                }
                for (int qi : tb[tid]) { rem_b[qi] *= 0.25f; rem_rb[qi] *= 0.05f; }
            };
            add_nt(best_t);
            add_nt(best_t - 1);
            add_nt(best_t + 1);
        }
    }

    // 7. Phase B: Submodular Tri-Signal Structural Segment Selector (contiguous unbroken GDN segments!)
    std::vector<float> seg_gpu(static_cast<size_t>(S), 0.0f);
    for (int s = 0; s < S; ++s) {
        float mx_idx = 0.0f, sum_idx = 0.0f;
        float mx_sem = 0.0f, sum_sem = 0.0f;
        float mx_nov = 0.0f;
        const int len = std::max(1, segs[s].t_hi - segs[s].t_lo);
        for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
            if (z_idx[t] > mx_idx) mx_idx = z_idx[t];
            if (z_sem[t] > mx_sem) mx_sem = z_sem[t];
            if (z_nov[t] > mx_nov) mx_nov = z_nov[t];
            sum_idx += z_idx[t];
            sum_sem += z_sem[t];
        }
        const float avg_idx = sum_idx / static_cast<float>(len);
        const float avg_sem = sum_sem / static_cast<float>(len);
        const float rec = 1.0f + 0.12f * (static_cast<float>(s) / static_cast<float>(std::max(1, S - 1)));
        seg_gpu[s] = rec * (
            0.55f * (0.65f * mx_idx + 0.35f * avg_idx) +
            0.25f * (0.65f * mx_sem + 0.35f * avg_sem) +
            0.20f * mx_nov);
    }

    auto compute_seg_lex = [&](int s) -> double {
        const float slen = static_cast<float>(std::max(1, segs[s].t_hi - segs[s].t_lo));
        double g = 0.0;
        if (use_bm25_mmr) {
            constexpr float k1 = 1.2f;
            constexpr float b_p = 0.65f;
            const float lnorm = k1 * (1.0f - b_p + b_p * (slen / avg_seg_len));
            for (size_t k = 0; k < seg_u[s].size(); ++k) {
                const float tf = static_cast<float>(seg_u_tf[s][k]);
                g += rem_u[seg_u[s][k]] * (tf * (k1 + 1.0f)) / (tf + lnorm);
            }
            for (size_t k = 0; k < seg_b[s].size(); ++k) {
                const float tf = static_cast<float>(seg_b_tf[s][k]);
                g += rem_b[seg_b[s][k]] * (tf * (k1 + 1.0f)) / (tf + lnorm);
            }
        } else {
            for (int qi : seg_u[s]) g += rem_u[qi];
            for (int qi : seg_b[s]) g += rem_b[qi];
            g /= (1.0 + 0.08 * static_cast<double>(slen));
        }
        return g;
    };

    float max_seg_lex = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float g = static_cast<float>(compute_seg_lex(s));
        if (g > max_seg_lex) max_seg_lex = g;
    }
    const float lex_scale = (max_seg_lex > 1e-6f) ? (4.0f / max_seg_lex) : 0.0f;

    int chosen_segs = 0;
    while (static_cast<int>(out.size()) < budget_tiles) {
        const int rem_budget = budget_tiles - static_cast<int>(out.size());
        int best_s = -1;
        double best_sc = 0.0;
        for (int s = 0; s < S; ++s) {
            if (seg_done[s]) continue;
            const int slen = segs[s].t_hi - segs[s].t_lo;
            if (slen <= 0) continue;
            if (slen > rem_budget && chosen_segs > 0 && rem_budget < 8) continue;
            const double lex_norm = compute_seg_lex(s) * lex_scale;
            const double g_coh = (0.35 + 0.65 * ncoh[s]);
            const bool adj = (s > 0 && seg_done[s - 1]) || (s + 1 < S && seg_done[s + 1]);
            const double cont_bonus = adj ? 0.25 : 0.0;
            const double tot = lex_norm * g_coh + 0.55 * static_cast<double>(seg_gpu[s]) + cont_bonus;
            if (tot > best_sc) {
                best_sc = tot;
                best_s = s;
            }
        }
        if (best_s < 0) break;
        if (is_warm_turn && chosen_segs > 0) {
            double raw_g = 0.0;
            for (int qi : seg_u[best_s]) raw_g += rem_u[qi];
            for (int qi : seg_b[best_s]) raw_g += rem_b[qi];
            const double gain_frac = (total_q_w > 1e-6) ? (raw_g / total_q_w) : 0.0;
            if (gain_frac < min_gain_warm && seg_gpu[best_s] < 1.0f) break;
        }

        seg_done[best_s] = 1u;
        ++chosen_segs;

        const int t0 = segs[best_s].t_lo;
        const int t1 = segs[best_s].t_hi;
        const int slen = t1 - t0;
        if (slen <= rem_budget) {
            for (int t = t0; t < t1; ++t) {
                if (!picked[t]) { picked[t] = 1u; out.push_back(t); }
            }
        } else {
            int best_sub = t0;
            double best_sub_sc = -1.0;
            for (int st = t0; st + rem_budget <= t1; ++st) {
                double sc = 0.0;
                for (int t = st; t < st + rem_budget; ++t) {
                    if (picked[t]) continue;
                    for (int qi : tu[t]) sc += rem_u[qi];
                    for (int qi : tb[t]) sc += rem_b[qi];
                    sc += (0.55f * z_idx[t] + 0.25f * z_sem[t]) * 0.25f;
                }
                if (sc > best_sub_sc) { best_sub_sc = sc; best_sub = st; }
            }
            for (int t = best_sub; t < best_sub + rem_budget; ++t) {
                if (!picked[t]) { picked[t] = 1u; out.push_back(t); }
            }
        }

        for (int qi : seg_u[best_s]) rem_u[qi] *= gamma_decay;
        for (int qi : seg_b[best_s]) rem_b[qi] *= gamma_decay;
        if (is_warm_turn && total_q_w > 1e-6 && (sum_rem() / total_q_w) < stop_rem_warm) break;
    }

    // Bridge tiny 1-tile unpicked gaps between selected runs -> fewer GDN resets
    std::sort(out.begin(), out.end());
    for (int t = 1; t + 1 < n_tiles && static_cast<int>(out.size()) < budget_tiles; ++t) {
        if (picked[t - 1] && !picked[t] && picked[t + 1]) {
            picked[t] = 1u;
            out.push_back(t);
        }
    }

    if (dbg) {
        std::fprintf(stderr,
            "[PHOTON-DSA v3] S=%d needles=%d(%d tiles) segs=%d total_tiles=%zu/%d (budget=%d) idx=%s sem=%s nov=%s\n",
            S, needle_peaks, needle_tiles, chosen_segs, out.size(), n_tiles, budget_tiles,
            idx_scores.empty() ? "off" : "on",
            sem_scores.empty() ? "off" : "on",
            nov_scores.empty() ? "off" : "on");
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace hf
