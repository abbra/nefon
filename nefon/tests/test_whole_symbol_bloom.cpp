#include "whole_symbol_bloom.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
static inline int setenv(const char* name, const char* value, int /*overwrite*/) {
    return _putenv_s(name, value ? value : "");
}
static inline int unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#endif

using namespace hf;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_extract_whole_symbols() {
    const std::string text =
        "public static class return const verify_access_token fetchUserRecord "
        "API_SIGNING_KEY 9a7e4c1b-8f20-4d63 7900 foo bar baz";
    const auto syms = extract_whole_symbols(text);
    std::unordered_set<std::string> set(syms.begin(), syms.end());
    CHECK(set.count("verify_access_token") == 1);
    CHECK(set.count("fetchuserrecord") == 1);
    CHECK(set.count("api_signing_key") == 1);
    CHECK(set.count("9a7e4c1b-8f20-4d63") == 1);
    CHECK(set.count("7900") == 1);
    // Short tokens and common keywords must be filtered out
    CHECK(set.count("foo") == 0);
    CHECK(set.count("public") == 0);
    CHECK(set.count("return") == 0);
    CHECK(set.count("class") == 0);
}

void test_bloom_recall_and_low_fpr() {
    WholeSymbolBloom bloom(256, 4, 0.50f);
    CHECK(!bloom.has_evictions());
    CHECK(bloom.bloom_bytes() == 256);

    for (int i = 0; i < 100; ++i) {
        bloom.insert_symbol("evicted_func_" + std::to_string(i));
    }
    CHECK(bloom.has_evictions());
    CHECK(!bloom.bloom_saturated());
    CHECK(bloom.evicted_symbol_count() == 100);

    // 100% recall on all inserted symbols (0 false negatives)
    for (int i = 0; i < 100; ++i) {
        CHECK(bloom.contains_symbol("EVICTED_FUNC_" + std::to_string(i)));
    }

    // Low decoy FPR (< 5% at 100 symbols in 2048 bits, k=4)
    int fp = 0;
    for (int i = 0; i < 200; ++i) {
        if (bloom.contains_symbol("decoy_symbol_xyz_" + std::to_string(i))) ++fp;
    }
    CHECK(fp <= 10);

    // Evaluate query hitting an evicted symbol -> CAPACITY_EXCEEDED
    const auto hit_dec = bloom.evaluate_text("Please explain evicted_func_42 in detail.");
    CHECK(hit_dec.status == SpillStatus::CapacityExceeded);
    CHECK(hit_dec.should_escalate);
    CHECK(hit_dec.evicted_symbol_hit);
    CHECK(!hit_dec.matched_symbols.empty());
    CHECK(hit_dec.matched_symbols[0] == "evicted_func_42");
}

void test_kept_exact_exclusion_and_saturation_fuse() {
    WholeSymbolBloom bloom(64, 4, 0.50f); // 512 bits -> saturates quickly for testing
    std::unordered_set<std::string> kept = {"shared_header_sym"};
    bloom.insert_text("shared_header_sym buried_secret_9911", &kept);
    CHECK(!bloom.contains_symbol("shared_header_sym"));
    CHECK(bloom.contains_symbol("buried_secret_9911"));

    // Drive past 50% fill -> saturation fuse trips fail-closed
    for (int i = 0; i < 200; ++i) {
        bloom.insert_symbol("overflow_ident_" + std::to_string(i));
    }
    CHECK(bloom.bloom_saturated());
    const auto dec = bloom.evaluate({"completely_unseen_query_sym"});
    CHECK(dec.bloom_saturated);
    CHECK(dec.status == SpillStatus::CapacityExceeded);
    CHECK(dec.should_escalate);
}

void test_compressed_range_coalescing_and_verification() {
    WholeSymbolBloom bloom;
    bloom.add_compressed_range(512, 768);
    bloom.add_compressed_range(768, 1024); // contiguous -> coalesces to [512, 1024)
    bloom.add_compressed_range(2048, 2560);
    CHECK(bloom.compressed_ranges().size() == 2);
    CHECK(bloom.compressed_ranges()[0].first == 512);
    CHECK(bloom.compressed_ranges()[0].second == 1024);
    CHECK(bloom.compressed_token_count() == 1024);

    // Build synthetic token stream where token ID == index and one compressed token decodes to target symbol
    const int N = 3000;
    std::vector<int64_t> toks(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) toks[static_cast<size_t>(i)] = i;
    auto decode_one = [](int64_t id) -> std::string {
        if (id == 800) return " verify_signature_v2 ";
        if (id == 2200) return " quota_limit_4096 ";
        return " filler";
    };

    // True hit -> returns exact bounded span inside [512, 1024)
    auto spans = verify_and_locate_compressed_symbol_spans(
        toks.data(), N, decode_one, bloom.compressed_ranges(), {"verify_signature_v2"}, 32, 512);
    CHECK(spans.size() == 1);
    CHECK(spans[0].first >= 512 && spans[0].first <= 800);
    CHECK(spans[0].second >= 800 && spans[0].second <= 1024);

    // Bloom false positive (symbol absent from compressed ranges) -> returns empty (0 GPU cost!)
    auto fp_spans = verify_and_locate_compressed_symbol_spans(
        toks.data(), N, decode_one, bloom.compressed_ranges(), {"nonexistent_bloom_fp_sym"}, 32, 512);
    CHECK(fp_spans.empty());
}

void test_file_paths_and_recency_priority() {
    const std::string text =
        "Edited src/world/bamboo_scene.py, app.py, main.rs, and https://example.com/foo.html "
        "with version 1.2.3 and scalar 0.5f.";
    const auto syms = extract_whole_symbols(text);
    std::unordered_set<std::string> set(syms.begin(), syms.end());
    CHECK(set.count("src/world/bamboo_scene.py") == 1);
    CHECK(set.count("bamboo_scene.py") == 1);
    CHECK(set.count("app.py") == 1);
    CHECK(set.count("main.rs") == 1);

    const auto paths = extract_recent_file_paths(text, 8);
    CHECK(paths.size() == 3);
    CHECK(paths[0] == "src/world/bamboo_scene.py");
    CHECK(paths[1] == "app.py");
    CHECK(paths[2] == "main.rs");

    // Verify newest-first priority when the same filename appears early and late under a tight budget
    WholeSymbolBloom bloom;
    bloom.add_compressed_range(0, 512);
    bloom.add_compressed_range(2000, 2512);
    const int N = 3000;
    std::vector<int64_t> toks(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) toks[static_cast<size_t>(i)] = i;
    auto decode_one = [](int64_t id) -> std::string {
        if (id == 100) return " bamboo_scene.py ";
        if (id == 2250) return " bamboo_scene.py ";
        return " filler";
    };
    auto spans = verify_and_locate_compressed_symbol_spans(
        toks.data(), N, decode_one, bloom.compressed_ranges(), {"bamboo_scene.py"}, 32, 256);
    CHECK(spans.size() == 1);
    CHECK(spans[0].first >= 2000 && spans[0].second <= 2512);
}

void test_runtime_toggle() {
    unsetenv("NEFON_NO_BLOOM_SPILL");
    CHECK(bloom_spill_guard_enabled());
    setenv("NEFON_NO_BLOOM_SPILL", "1", 1);
    CHECK(!bloom_spill_guard_enabled());
    unsetenv("NEFON_NO_BLOOM_SPILL");
    CHECK(bloom_spill_guard_enabled());
}

} // namespace

int main() {
    test_extract_whole_symbols();
    test_bloom_recall_and_low_fpr();
    test_kept_exact_exclusion_and_saturation_fuse();
    test_compressed_range_coalescing_and_verification();
    test_file_paths_and_recency_priority();
    test_runtime_toggle();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_whole_symbol_bloom: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_whole_symbol_bloom: ALL PASSED\n");
    return 0;
}
