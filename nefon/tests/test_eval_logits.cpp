// CPU unit tests for `eval_logits.hpp`:
//   1. Exact FP64 logsumexp & overflow-safe OpenAI logprobs / top_logprobs extraction
//   2. OpenAI /v1/chat/completions & /v1/completions JSON schema formatting (incl. bytes & echo null)
//   3. Binary NFLG v1 dense (topk=0) & sparse (topk=K) write/read round-trip + PPL logprobs
//   4. Exact analytical KL divergence (self-KL == 0, Bernoulli log(2), sparse vs dense parity) & PPL

#include "eval_logits.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [ok]   %s\n", msg);
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

void test_request_parsing() {
    using namespace hf;
    {
        auto r = parse_openai_logprobs_request(nlohmann::json::object(), false);
        check(!r.enabled && r.top_logprobs == 0, "default chat request disables logprobs");
    }
    {
        auto r = parse_openai_logprobs_request(nlohmann::json{{"logprobs", true}, {"top_logprobs", 5}}, false);
        check(r.enabled && r.top_logprobs == 5, "chat logprobs=true + top_logprobs=5");
    }
    {
        auto r = parse_openai_logprobs_request(nlohmann::json{{"logprobs", 7}}, true);
        check(r.enabled && r.top_logprobs == 7, "completions integer logprobs=7");
    }
    {
        auto r = parse_openai_logprobs_request(nlohmann::json{{"logprobs", 99}}, true);
        check(r.enabled && r.top_logprobs == 20, "completions integer logprobs clamped to 20");
    }
    {
        bool threw = false;
        try {
            (void)parse_openai_logprobs_request(nlohmann::json{{"logprobs", true}, {"top_logprobs", 21}}, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "top_logprobs > 20 throws invalid_argument");
    }
    {
        bool threw = false;
        try {
            (void)parse_openai_logprobs_request(nlohmann::json{{"logprobs", "yes"}}, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "non-bool/int logprobs throws invalid_argument");
    }
}

void test_logprobs_math_and_formatting() {
    using namespace hf;
    // Large-offset logits to verify overflow resistance in FP64 logsumexp.
    // Relative logits: [0, 0, log(2), -10] -> Z = 1 + 1 + 2 + e^-10 ≈ 4.0000454
    const float base_shift = 500.0f;
    std::vector<float> logits = {
        base_shift + 0.0f,
        base_shift + 0.0f,
        base_shift + static_cast<float>(std::log(2.0)),
        base_shift - 10.0f
    };

    auto entry = compute_token_logprob_from_logits(logits.data(), static_cast<int>(logits.size()), 2, 3);
    const double expected_z = 1.0 + 1.0 + 2.0 + std::exp(-10.0);
    const double expected_lp2 = std::log(2.0) - std::log(expected_z);
    check(std::fabs(entry.logprob - expected_lp2) < 1e-5,
          "overflow-safe FP64 chosen logprob matches analytical value");
    check(entry.top.size() == 3, "top_logprobs returns exact K=3 entries");
    // Tie between token 0 and token 1 must break deterministically in favor of smaller token_id (0 before 1).
    check(entry.top[0].first == 2 && entry.top[1].first == 0 && entry.top[2].first == 1,
          "top_logprobs descending order with deterministic tie-breaking");

    auto dec = [](int64_t id) -> std::string {
        static const char* kToks[] = {"alpha", "beta", "OK", "zz"};
        return (id >= 0 && id < 4) ? kToks[id] : "?";
    };

    auto chat_j = format_chat_logprobs_json({entry}, dec);
    check(chat_j.contains("content") && chat_j["content"].size() == 1, "chat logprobs has content[1]");
    check(chat_j["content"][0]["token"] == "OK", "chat logprobs token text");
    check(chat_j["content"][0]["bytes"] == nlohmann::json({79, 75}), "chat logprobs UTF-8 bytes array");
    check(chat_j["content"][0]["top_logprobs"].size() == 3, "chat logprobs top_logprobs length");

    // Legacy completions format with echo position 0 == null
    TokenLogprobEntry e0;
    e0.token_id = 0;
    auto comp_j = format_completions_logprobs_json({e0, entry}, {false, true}, dec, true);
    check(comp_j["tokens"].size() == 2 && comp_j["token_logprobs"][0].is_null() && comp_j["top_logprobs"][0].is_null(),
          "completions echo position 0 emits null logprob/top_logprobs");
    check(comp_j["text_offset"][0] == 0 && comp_j["text_offset"][1] == 5,
          "completions text_offset tracks cumulative byte offsets");
    check(comp_j["top_logprobs"][1].contains("OK"), "completions top_logprobs map contains top token");
}

void test_nflg_roundtrip_and_kl_ppl() {
    using namespace hf;
    const uint32_t V = 64;
    // Construct two distributions:
    //   P: logits = [0, 0, -20, -20, ...] -> ~50/50 on tokens 0, 1
    //   Q: logits = [log(3), 0, -20, -20, ...] -> ~75/25 on tokens 0, 1
    // Analytical D_KL(P || Q) = 0.5*log(0.5/0.75) + 0.5*log(0.5/0.25) = 0.5*log(4/3) ≈ 0.1438410362
    std::vector<float> lp(V, -20.0f);
    lp[0] = 0.0f;
    lp[1] = 0.0f;
    std::vector<float> lq(V, -20.0f);
    lq[0] = static_cast<float>(std::log(3.0));
    lq[1] = 0.0f;

    std::vector<int32_t> ppl_ids = {1, 2, 3, 4};
    // Constant logprob = -log(2) -> exact Perplexity == 2.0
    const float neg_ln2 = static_cast<float>(-std::log(2.0));
    std::vector<float> ppl_lps = {neg_ln2, neg_ln2, neg_ln2, neg_ln2};

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string p_dense_base = (tmp_dir / "nefon_test_dense_base.bin").string();
    const std::string p_dense_cand = (tmp_dir / "nefon_test_dense_cand.bin").string();
    const std::string p_sparse_base = (tmp_dir / "nefon_test_sparse_base.bin").string();
    const std::string p_sparse_cand = (tmp_dir / "nefon_test_sparse_cand.bin").string();

    // Dense round-trip
    EvalLogitsFile f_base;
    f_base.vocab_size = V;
    f_base.topk = 0;
    f_base.metadata = {{"mode", "base"}, {"kv_cache", "int8"}};
    f_base.records.push_back(build_eval_logits_record("p0", 12, lp.data(), V, 0, 1.5, &ppl_ids, &ppl_lps));
    write_eval_logits_file(p_dense_base, f_base);

    EvalLogitsFile f_cand;
    f_cand.vocab_size = V;
    f_cand.topk = 0;
    f_cand.metadata = {{"mode", "cand"}};
    f_cand.records.push_back(build_eval_logits_record("p0", 12, lq.data(), V, 0, 1.2, &ppl_ids, &ppl_lps));
    write_eval_logits_file(p_dense_cand, f_cand);

    const auto r_base = read_eval_logits_file(p_dense_base);
    const auto r_cand = read_eval_logits_file(p_dense_cand);
    check(r_base.vocab_size == V && r_base.topk == 0 && r_base.records.size() == 1,
          "NFLG v1 dense header & record count round-trip");
    check(r_base.metadata["mode"] == "base" && r_base.records[0].id == "p0",
          "NFLG v1 metadata & record id round-trip");

    const auto kl_self = compare_eval_logits_files(r_base, r_base);
    check(kl_self.count == 1 && kl_self.mean_kl == 0.0 && kl_self.top1_agreement_pct == 100.0,
          "dense self-KL == 0.0 and top-1 == 100%");

    const auto kl_pq = compare_eval_logits_files(r_base, r_cand);
    const double analytical_kl = 0.5 * std::log(4.0 / 3.0);
    check(std::fabs(kl_pq.mean_kl - analytical_kl) < 1e-6,
          "dense D_KL(P || Q) matches analytical 0.5*ln(4/3) to <1e-6");

    size_t ppl_toks = 0;
    const double ppl = compute_eval_perplexity(r_base, &ppl_toks);
    check(ppl_toks == 4 && std::fabs(ppl - 2.0) < 1e-6,
          "compute_eval_perplexity recovers exact PPL=2.0");

    // Sparse top-8 round-trip & parity with dense KL
    EvalLogitsFile s_base, s_cand;
    s_base.vocab_size = V;
    s_base.topk = 8;
    s_base.records.push_back(build_eval_logits_record("p0", 12, lp.data(), V, 8, 1.5));
    s_cand.vocab_size = V;
    s_cand.topk = 8;
    s_cand.records.push_back(build_eval_logits_record("p0", 12, lq.data(), V, 8, 1.2));
    write_eval_logits_file(p_sparse_base, s_base);
    write_eval_logits_file(p_sparse_cand, s_cand);

    const auto rs_base = read_eval_logits_file(p_sparse_base);
    const auto rs_cand = read_eval_logits_file(p_sparse_cand);
    check(rs_base.topk == 8 && rs_base.records[0].top_ids.size() == 8,
          "NFLG v1 sparse top-8 round-trip");
    const auto kl_sparse = compare_eval_logits_files(rs_base, rs_cand);
    check(std::fabs(kl_sparse.mean_kl - analytical_kl) < 1e-6,
          "sparse top-K D_KL(P || Q) matches exact full-vocab KL to <1e-6");

    // Mixed dense vs sparse self-KL must be identically 0.0 (coarse-grained exact tail mass)
    const auto kl_mixed_self = compare_eval_logits_files(r_base, rs_base);
    check(kl_mixed_self.mean_kl < 1e-12 && kl_mixed_self.top1_agreement_pct == 100.0,
          "mixed dense-vs-sparse self-KL == 0.0");

    std::error_code ec;
    std::filesystem::remove(p_dense_base, ec);
    std::filesystem::remove(p_dense_cand, ec);
    std::filesystem::remove(p_sparse_base, ec);
    std::filesystem::remove(p_sparse_cand, ec);
}

} // namespace

int main() {
    std::printf("=== test_eval_logits ===\n");
    test_request_parsing();
    test_logprobs_math_and_formatting();
    test_nflg_roundtrip_and_kl_ppl();
    std::printf("== test_eval_logits: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
