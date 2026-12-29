#pragma once

// ============================================================================
// Clean-Room Orbital Passage Store & Per-Turn Rehydration Selector (CPU, 0 VRAM)
//
// Works alongside Fixed-Frame Global KV Compaction (Phase 4):
//   - Archives evicted long-context turns/passages in host RAM (zero VRAM).
//   - Indexes atomic `<tools>` / JSON / MCP tool schemas via Phase 2
//     (`tool_schema_index.hpp`) so tool definitions are never torn in half.
//   - On each turn, selects top-K verbatim passages + matched atomic tool
//     schemas using Phase 1's Okapi BM25 + identifier splitting + starved-entity
//     lifting + MMR diversity (`photon_lexical_scorer.hpp`) to fill the
//     `[recalled]` band of the fixed KV frame.
// ============================================================================

#include "photon_lexical_scorer.hpp"
#include "tool_schema_index.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {

struct OrbitalPassage {
    int passage_id = 0;
    int64_t logical_start_tok = 0;
    int64_t logical_end_tok   = 0;
    std::string text;
    std::vector<int64_t> tokens;
    bool is_tool_schema = false;
    std::string tool_name;
};

struct OrbitalRehydrationPlan {
    std::vector<int> selected_passage_ids;
    std::vector<std::string> matched_tool_names;
    std::string tool_directory;
    std::vector<int64_t> tokens;   // Concatenated verbatim tokens to prefill into [recalled]
    int total_tokens = 0;
};

class OrbitalMemoryStore {
public:
    void clear() {
        passages_.clear();
        tool_index_.clear();
        tool_source_texts_.clear();
        next_passage_id_ = 0;
        total_ingested_tokens_ = 0;
    }

    // Ingest a turn/document segment with its exact token IDs and optional UTF-8 text.
    // Automatically extracts atomic `<tools>` schemas and splits remaining text into
    // bounded passages (`target_passage_tokens`, default 192 tokens).
    void ingest_segment(
        std::string_view text,
        const std::vector<int64_t>& tokens,
        int64_t logical_base_tok = -1,
        int target_passage_tokens = 192)
    {
        if (tokens.empty()) return;
        const int64_t base_tok = (logical_base_tok >= 0) ? logical_base_tok : total_ingested_tokens_;
        total_ingested_tokens_ = std::max(total_ingested_tokens_, base_tok + static_cast<int64_t>(tokens.size()));

        // 1. Extract atomic tool schemas (if any) from the raw text.
        if (!text.empty() && atomic_tool_schema_enabled()) {
            auto parsed = extract_tool_schemas_from_text(text);
            const size_t tlen = std::max<size_t>(1, text.size());
            for (auto& sc : parsed) {
                size_t tok_lo = (sc.byte_begin * tokens.size()) / tlen;
                size_t tok_hi = ((sc.byte_end * tokens.size()) + tlen - 1) / tlen;
                tok_lo = std::min(tok_lo, tokens.size());
                tok_hi = std::clamp(tok_hi, tok_lo, tokens.size());
                sc.tok_begin = static_cast<int>(tok_lo);
                sc.tok_end   = static_cast<int>(tok_hi);

                std::string raw_slice;
                if (sc.byte_begin < sc.byte_end && sc.byte_end <= text.size()) {
                    raw_slice.assign(text.substr(sc.byte_begin, sc.byte_end - sc.byte_begin));
                } else {
                    raw_slice = sc.name + " " + sc.description;
                }
                tool_index_.push_back(sc);
                tool_source_texts_.push_back(raw_slice);

                if (tok_hi > tok_lo) {
                    OrbitalPassage p;
                    p.passage_id = next_passage_id_++;
                    p.logical_start_tok = base_tok + static_cast<int64_t>(tok_lo);
                    p.logical_end_tok   = base_tok + static_cast<int64_t>(tok_hi);
                    p.text = std::move(raw_slice);
                    p.tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(tok_lo),
                                    tokens.begin() + static_cast<std::ptrdiff_t>(tok_hi));
                    p.is_tool_schema = true;
                    p.tool_name = sc.name;
                    passages_.push_back(std::move(p));
                }
            }
        }

        // 2. Partition into bounded passages.
        const int step = std::max(32, target_passage_tokens);
        const int n_tok = static_cast<int>(tokens.size());
        const size_t text_len = text.size();
        for (int off = 0; off < n_tok; off += step) {
            const int end = std::min(n_tok, off + step);
            OrbitalPassage p;
            p.passage_id = next_passage_id_++;
            p.logical_start_tok = base_tok + off;
            p.logical_end_tok   = base_tok + end;
            p.tokens.assign(tokens.begin() + off, tokens.begin() + end);
            if (text_len > 0) {
                const size_t b0 = (static_cast<size_t>(off) * text_len) / static_cast<size_t>(n_tok);
                const size_t b1 = (static_cast<size_t>(end) * text_len) / static_cast<size_t>(n_tok);
                p.text.assign(text.substr(b0, b1 > b0 ? (b1 - b0) : 0));
            }
            passages_.push_back(std::move(p));
        }
    }

    // Ingest a pre-segmented passage directly (when caller already has exact text+tokens).
    void add_passage(std::string text, std::vector<int64_t> tokens, int64_t logical_start_tok = -1) {
        if (tokens.empty()) return;
        const int64_t base_tok = (logical_start_tok >= 0) ? logical_start_tok : total_ingested_tokens_;
        total_ingested_tokens_ = std::max(total_ingested_tokens_, base_tok + static_cast<int64_t>(tokens.size()));
        OrbitalPassage p;
        p.passage_id = next_passage_id_++;
        p.logical_start_tok = base_tok;
        p.logical_end_tok   = base_tok + static_cast<int64_t>(tokens.size());
        p.text = std::move(text);
        p.tokens = std::move(tokens);
        passages_.push_back(std::move(p));
    }

    // Select top-K verbatim passages + matched atomic `<tools>` schemas for the `[recalled]` band.
    // Passages with `logical_end_tok > exclude_after_tok` (already inside the live exact window)
    // are skipped to avoid wasting `[recalled]` capacity on recent tokens.
    OrbitalRehydrationPlan rehydrate_for_query(
        std::string_view query_text,
        int token_budget,
        int64_t exclude_after_tok = INT64_MAX,
        const std::vector<int64_t>& query_tokens = {}) const
    {
        OrbitalRehydrationPlan plan;
        if (token_budget <= 0 || passages_.empty()) return plan;

        int remaining = token_budget;
        std::vector<uint8_t> chosen(passages_.size(), 0u);

        // Phase A: Atomic `<tools>` schemas matching the turn query (up to 40% of recalled budget).
        if (!tool_index_.empty() && !query_text.empty() && atomic_tool_schema_enabled()) {
            plan.tool_directory = format_tool_directory(tool_index_, 512);
            const int tool_tok_budget = std::max(128, (token_budget * 2) / 5);

            std::vector<std::string_view> tool_docs;
            tool_docs.reserve(tool_source_texts_.size());
            for (const auto& s : tool_source_texts_) tool_docs.push_back(s);

            LexicalScoreConfig tcfg;
            tcfg.mmr_lambda = 0.85f;
            const auto matched_tools = select_texts_bm25_mmr(tool_docs, query_text, 6, tcfg);

            int tool_used = 0;
            for (int ti : matched_tools) {
                if (ti < 0 || static_cast<size_t>(ti) >= tool_index_.size()) continue;
                const std::string& tname = tool_index_[static_cast<size_t>(ti)].name;
                for (size_t pi = 0; pi < passages_.size(); ++pi) {
                    const auto& p = passages_[pi];
                    if (chosen[pi] || !p.is_tool_schema || p.tool_name != tname) continue;
                    const int n = static_cast<int>(p.tokens.size());
                    if (n <= remaining && tool_used + n <= tool_tok_budget) {
                        chosen[pi] = 1u;
                        plan.selected_passage_ids.push_back(p.passage_id);
                        plan.matched_tool_names.push_back(tname);
                        remaining -= n;
                        tool_used += n;
                    }
                    break;
                }
            }
        }

        // Phase B: BM25 + identifier splitting + starved-entity + MMR over non-window passages.
        if (remaining > 0) {
            std::vector<size_t> cand_idx;
            std::vector<std::string_view> cand_texts;
            cand_idx.reserve(passages_.size());
            cand_texts.reserve(passages_.size());

            for (size_t pi = 0; pi < passages_.size(); ++pi) {
                const auto& p = passages_[pi];
                if (chosen[pi] || p.is_tool_schema) continue;
                if (p.logical_end_tok > exclude_after_tok) continue;
                cand_idx.push_back(pi);
                cand_texts.push_back(p.text);
            }

            if (!cand_idx.empty()) {
                const int max_picks = std::max(1, remaining / 32);
                std::vector<int> picked;
                if (!query_text.empty()) {
                    bool any_text = false;
                    for (auto sv : cand_texts) { if (!sv.empty()) { any_text = true; break; } }
                    if (any_text) {
                        LexicalScoreConfig lcfg;
                        lcfg.mmr_lambda = 0.85f;
                        picked = select_texts_bm25_mmr(cand_texts, query_text, max_picks, lcfg);
                    }
                }
                if (picked.empty() && !query_tokens.empty()) {
                    // Build flat token corpus + spans for token-ID BM25+MMR fallback.
                    std::vector<int64_t> flat;
                    std::vector<LexicalSpan> spans;
                    spans.reserve(cand_idx.size());
                    for (size_t pi : cand_idx) {
                        LexicalSpan sp;
                        sp.begin = static_cast<int>(flat.size());
                        flat.insert(flat.end(), passages_[pi].tokens.begin(), passages_[pi].tokens.end());
                        sp.end = static_cast<int>(flat.size());
                        spans.push_back(sp);
                    }
                    LexicalScoreConfig lcfg;
                    lcfg.mmr_lambda = 0.85f;
                    picked = select_spans_bm25_mmr(
                        flat.data(), static_cast<int>(flat.size()), spans,
                        query_tokens.data(), static_cast<int>(query_tokens.size()),
                        max_picks, lcfg);
                }

                for (int ci : picked) {
                    if (ci < 0 || static_cast<size_t>(ci) >= cand_idx.size()) continue;
                    const size_t pi = cand_idx[static_cast<size_t>(ci)];
                    const int n = static_cast<int>(passages_[pi].tokens.size());
                    if (n > remaining) continue;
                    chosen[pi] = 1u;
                    plan.selected_passage_ids.push_back(passages_[pi].passage_id);
                    remaining -= n;
                    if (remaining <= 0) break;
                }
            }
        }

        // Emit selected passages in chronological order for clean causal coherence.
        std::vector<size_t> final_idx;
        for (size_t pi = 0; pi < passages_.size(); ++pi) {
            if (chosen[pi]) final_idx.push_back(pi);
        }
        std::sort(final_idx.begin(), final_idx.end(), [&](size_t a, size_t b) {
            return passages_[a].logical_start_tok < passages_[b].logical_start_tok;
        });

        plan.selected_passage_ids.clear();
        for (size_t pi : final_idx) {
            const auto& p = passages_[pi];
            plan.selected_passage_ids.push_back(p.passage_id);
            plan.tokens.insert(plan.tokens.end(), p.tokens.begin(), p.tokens.end());
        }
        plan.total_tokens = static_cast<int>(plan.tokens.size());
        return plan;
    }

    size_t num_passages() const { return passages_.size(); }
    size_t num_tools() const { return tool_index_.size(); }
    int64_t total_ingested_tokens() const { return total_ingested_tokens_; }

private:
    std::vector<OrbitalPassage> passages_;
    std::vector<ToolSchemaEntry> tool_index_;
    std::vector<std::string> tool_source_texts_;
    int next_passage_id_ = 0;
    int64_t total_ingested_tokens_ = 0;
};

} // namespace hf
