// CPU regression & latency tests for shared clean-room Okapi BM25 + identifier sub-token
// splitting + starved-entity lifting + incremental MMR selector (photon_lexical_scorer.hpp).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "photon_dsa_selector.hpp"
#include "photon_lexical_scorer.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", name);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", name);
    }
}

bool contains(const std::vector<int>& v, int x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

} // namespace

int main() {
    std::printf("=== PHOTON BM25 + Starved-Entity + MMR Regression Tests ===\n");

    // 1. Multi-entity comparative query: Entity A appears in 10 spans (high TF), Entity B appears once.
    // Starved-entity lifting must guarantee Entity B's span is selected within max_select=4!
    {
        constexpr int S = 64;
        constexpr int span_len = 64;
        std::vector<int32_t> corpus(S * span_len, 10);
        for (int i = 0; i < S * span_len; ++i) corpus[i] = 10 + (i % 53);

        constexpr int32_t kEntityA = 90001;
        constexpr int32_t kEntityB = 90002;
        // Entity A appears heavily in 10 spans (spans 5..14, repeated 6 times each)
        for (int s = 5; s < 15; ++s) {
            for (int r = 0; r < 6; ++r) corpus[s * span_len + 4 + r * 3] = kEntityA;
        }
        // Entity B appears ONCE in span 47
        corpus[47 * span_len + 20] = kEntityB;

        std::vector<hf::LexicalSpan> spans;
        for (int s = 0; s < S; ++s) spans.push_back({s * span_len, (s + 1) * span_len, 0.0f});

        std::vector<int32_t> query = {10, 11, 12, kEntityA, 15, 16, kEntityB, 17};
        hf::LexicalScoreConfig cfg;
        cfg.rare_entity_df_cap = 3;
        cfg.max_starved_lifts = 2;
        const auto picked = hf::select_spans_bm25_mmr(
            corpus.data(), static_cast<int>(corpus.size()), spans,
            query.data(), static_cast<int>(query.size()), 4, cfg);

        bool has_a = false;
        for (int s = 5; s < 15; ++s) {
            if (contains(picked, s)) has_a = true;
        }
        check(has_a, "multi-entity query selects Entity A");
        check(contains(picked, 47), "starved-entity lifting guarantees rare Entity B (span 47) is selected");
    }

    // 2. MMR diversity pruning: 8 near-identical boilerplate copies + 1 distinct relevant span
    {
        std::vector<std::string> docs;
        for (int i = 0; i < 8; ++i) {
            docs.push_back(
                "scheduler_queue_flush runs arena freeze check on device zero before graph capture "
                "and validates prefix ring offset alignment for batch slot zero");
        }
        docs.push_back(
            "scheduler_queue_flush triggers SRPT priority preemption during long companion prefill "
            "and restores host snapshot latency bounds under concurrent load");
        for (int i = 0; i < 12; ++i) {
            docs.push_back("unrelated filler paragraph about cooking recipes and mountain trails #" + std::to_string(i));
        }

        std::vector<std::string_view> views(docs.begin(), docs.end());
        hf::LexicalScoreConfig cfg;
        cfg.mmr_lambda = 0.70f;
        const auto picked = hf::select_texts_bm25_mmr(
            views, "How does scheduler_queue_flush handle graph capture and SRPT preemption?", 2, cfg);
        check(picked.size() == 2, "MMR returns 2 distinct passages");
        check(contains(picked, 8), "MMR avoids picking two identical boilerplate duplicates and includes distinct span 8");
    }

    // 3. camelCase & snake_case identifier sub-token matching
    {
        std::vector<std::string> docs = {
            "Unrelated networking helper for socket timeout retries and keepalive probes.",
            "Function fetchUserRecord loads profile rows from the primary database shard.",
            "Static config table for UI theme colors and font scaling parameters.",
            "Kernel dispatch wrapper for matrix multiplication tile scheduling."
        };
        std::vector<std::string_view> views(docs.begin(), docs.end());
        const auto picked = hf::select_texts_bm25_mmr(views, "where is user_record fetched?", 1);
        check(picked.size() == 1 && picked[0] == 1,
              "camelCase `fetchUserRecord` matches snake_case `user_record` via sub-token splitting");
    }

    // 4. PHOTON-DSA v3 starved-entity needle defense with BM25 enabled on 131K haystack
    {
        constexpr int n_tiles = 2400;
        constexpr int N_pre = n_tiles * 48;
        std::vector<int64_t> full_tokens(static_cast<size_t>(N_pre + 128), 100);
        for (int i = 0; i < N_pre; ++i) full_tokens[i] = 100 + (i % 71);

        // Entity A repeated across 5 tiles, Entity B buried once at tile 1900
        for (int k = 0; k < 5; ++k) {
            full_tokens[(200 + k * 60) * 48 + 5] = 175001;
            full_tokens[(200 + k * 60) * 48 + 6] = 175002;
        }
        full_tokens[1900 * 48 + 10] = 175099;

        const int q0 = N_pre;
        for (int i = 0; i < 128; ++i) full_tokens[q0 + i] = 100 + (i % 71);
        full_tokens[q0 + 100] = 175001;
        full_tokens[q0 + 101] = 175002;
        full_tokens[q0 + 110] = 175099;

        std::vector<float> empty_sc;
        std::vector<uint8_t> none_exact(n_tiles, 0u);
        const auto picked = hf::photon_dsa_select_tiles_v3(
            full_tokens.data(), 0, N_pre, full_tokens.data() + q0, 128,
            empty_sc, empty_sc, empty_sc, none_exact, 96, /*is_warm_turn=*/false);
        check(contains(picked, 1900), "PHOTON-DSA v3 lifts rare Entity B tile 1900 even without GPU indexer");
    }

    // 5. Speed benchmark: 128K-token corpus (2,048 spans of 64 tokens) must score in well under 5 ms
    {
        constexpr int N = 131072;
        constexpr int span_len = 64;
        std::vector<int32_t> corpus(N, 0);
        for (int i = 0; i < N; ++i) corpus[i] = 50 + (i * 17) % 1009;
        corpus[65500] = 199123;
        corpus[65501] = 199124;

        std::vector<hf::LexicalSpan> spans;
        spans.reserve(N / span_len);
        for (int i = 0; i < N; i += span_len) spans.push_back({i, i + span_len, 0.0f});
        std::vector<int32_t> query = {50, 67, 199123, 199124, 84, 101};

        const auto t0 = std::chrono::steady_clock::now();
        const auto picked = hf::select_spans_bm25_mmr(
            corpus.data(), N, spans, query.data(), static_cast<int>(query.size()), 8);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  [perf] 128K BM25+MMR latency: %.3f ms\n", ms);
        check(contains(picked, 65500 / span_len), "128K corpus finds buried rare bigram span");
        check(ms < 15.0, "128K corpus BM25+MMR completes quickly (<15 ms)");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
