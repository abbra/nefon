// Cancellation-path regression tests for the Qwen4Exp engine + HTTP server
// (fix: "qwen4exp: fix uncaught Qwen4ExpCancelled crash on mid-decode client disconnect").
//
// Covers:
//  1. Mid-prefill cancellation: prefill() throws Qwen4ExpCancelled, engine state is
//     reset (cur_pos == 0, history cleared) and the engine stays usable afterwards.
//  2. Post-cancel recovery: re-running prefill + greedy decode after a cancelled run
//     reproduces the baseline logits and token sequence bit-for-bit.
//  3. REGRESSION (the SIGABRT bug): with a cancel check armed, forward_verify_logits()
//     (save_spec_hist == true) must NOT throw mid-layer — speculative checkpoints stay
//     consistent, logits match the un-armed run, and commit_verify_accept() leaves
//     cur_pos == base_pos + n_accepted + 1. Before the fix, mid-layer check_cancelled()
//     fired inside the verify pass and the exception propagated to std::terminate.
//  4. decode_step() (M == 1) never polls cancellation — the HTTP server's emit_one()
//     between-token check is the sole decode-side abort point.
//  5. CancelGuard teardown: after set_cancel_check(nullptr), a stale external flag is
//     ignored by subsequent forward passes.
//
// usage: test_qwen4exp_cancel [model_dir]

#include "qwen4exp_engine.hpp"

#include <cstdio>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::qwen4exp;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

constexpr int kPromptLen = 1024;
constexpr int kDecodeN   = 8;

std::vector<int64_t> make_prompt() {
    std::vector<int64_t> ids;
    ids.reserve(kPromptLen);
    for (int i = 0; i < kPromptLen; ++i) ids.push_back(100 + (i % 900));
    return ids;
}

Qwen4ExpInitOptions test_opts() {
    Qwen4ExpInitOptions o;
    o.max_seq_len        = 4096;
    o.prefill_chunk      = 256;      // many chunks -> cancellation fires mid-prefill
    o.enable_spec_verify = true;     // per-step recurrent checkpoints for verify
    o.prefix_cache_slots = 0;        // keep this test independent of the prefix ring
    return o;
}

int32_t argmax(const std::vector<float>& logits) {
    int32_t best = 0;
    float bv = logits[0];
    for (size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > bv) { bv = logits[i]; best = static_cast<int32_t>(i); }
    return best;
}

// Runs forward_verify_logits + commit_verify_accept and returns n_accepted.
int run_verify_commit(Qwen4ExpEngine& eng, int64_t pending, const int64_t* drafts, int k,
                      int base_pos, std::vector<float>& logits_out, std::vector<int32_t>& amax_out) {
    const int V = eng.config().vocab_size;
    logits_out.assign(size_t(Qwen4ExpEngine::MAX_SPEC_M) * size_t(V), 0.0f);
    amax_out.assign(Qwen4ExpEngine::MAX_SPEC_M, -1);
    eng.forward_verify_logits(pending, drafts, k, logits_out.data(), amax_out.data());
    int n_accepted = 0;
    for (int i = 0; i < k; ++i) {
        // Greedy parity check: draft i is accepted iff argmax of step i equals draft_ids[i].
        const int32_t* row = amax_out.data() + size_t(i) * size_t(V);
        int32_t am = row[0];
        float bv = row[0];
        for (int v = 1; v < V; ++v) if (row[v] > bv) { bv = row[v]; am = v; }
        if (am == drafts[i]) ++n_accepted; else break;
    }
    eng.commit_verify_accept(n_accepted, k, base_pos);
    return n_accepted;
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = "/home/aisever/models/qwen4-35b-a3b-ablit-exl3";
    if (argc > 1) model_dir = argv[1];

    Qwen4ExpEngine engine;
    try {
        engine.init(model_dir, test_opts());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SKIP: cannot init engine (%s)\n", e.what());
        return 2;
    }
    const int V = engine.config().vocab_size;
    if (!engine.has_spec_verify()) {
        std::fprintf(stderr, "SKIP: spec-verify checkpoints not allocated (enable_spec_verify)\n");
        return 2;
    }

    const std::vector<int64_t> prompt = make_prompt();

    // ------------------------------------------------------------------
    // Baseline: uncancelled prefill + greedy decode.
    // ------------------------------------------------------------------
    std::vector<int64_t> baseline_seq;
    std::vector<float> baseline_logits(size_t(V), 0.0f);
    engine.reset();
    engine.prefill(prompt.data(), int(prompt.size()), baseline_logits.data());
    int64_t tok = argmax(baseline_logits);
    baseline_seq.push_back(tok);
    for (int i = 0; i < kDecodeN; ++i) {
        tok = engine.decode_step(tok);
        baseline_seq.push_back(tok);
    }

    // ------------------------------------------------------------------
    // 1. Mid-prefill cancellation resets engine state.
    // ------------------------------------------------------------------
    std::printf("test: mid-prefill cancellation\n");
    {
        int polls = 0;
        engine.set_cancel_check([&]() -> bool { return ++polls > 2; }); // fire mid-prefill
        bool threw = false;
        try {
            engine.prefill(prompt.data(), int(prompt.size()), nullptr);
        } catch (const Qwen4ExpCancelled&) {
            threw = true;
        }
        check(threw, "prefill throws Qwen4ExpCancelled mid-prefill");
        check(polls > 2, "cancel_check was actually polled mid-prefill");
        check(engine.cur_pos() == 0, "cur_pos == 0 after cancellation (reset ran)");
        check(engine.history_ids().empty(), "token history cleared after cancellation");
        engine.set_cancel_check(nullptr);
    }

    // ------------------------------------------------------------------
    // 2. Post-cancel recovery: identical logits + greedy sequence.
    // ------------------------------------------------------------------
    std::printf("test: post-cancel recovery is bit-identical\n");
    {
        std::vector<float> logits(size_t(V), 0.0f);
        engine.reset();
        engine.prefill(prompt.data(), int(prompt.size()), logits.data());
        check(logits == baseline_logits, "prefill logits bit-identical after a cancelled run");

        std::vector<int64_t> seq;
        int64_t t = argmax(logits);
        seq.push_back(t);
        for (int i = 0; i < kDecodeN; ++i) seq.push_back(engine.decode_step(t = t));
        check(seq == baseline_seq, "greedy decode sequence identical after a cancelled run");
    }

    // ------------------------------------------------------------------
    // 3. REGRESSION: armed cancel must not fire inside speculative verify.
    //    Before the fix, check_cancelled() fired mid-layer while
    //    save_spec_hist == true, corrupting checkpoints and propagating
    //    Qwen4ExpCancelled out of the HTTP handler -> std::terminate/SIGABRT.
    // ------------------------------------------------------------------
    std::printf("test: speculative verify ignores armed cancel (SIGABRT regression)\n");
    {
        // Baseline verify (cancel disarmed).
        engine.reset();
        engine.prefill(prompt.data(), int(prompt.size()), nullptr);
        int64_t pending = baseline_seq[0];
        int64_t drafts[Qwen4ExpEngine::MAX_SPEC_K] = {0};
        int k = engine.lookup_ngram_draft(pending, Qwen4ExpEngine::MAX_SPEC_K, drafts);
        if (k < 1) { drafts[0] = prompt[1]; k = 1; }
        const int base_pos = engine.cur_pos();

        std::vector<float> logits_base;
        std::vector<int32_t> amax_base;
        int accepted = run_verify_commit(engine, pending, drafts, k, base_pos, logits_base, amax_base);
        const int pos_after = engine.cur_pos();
        check(pos_after == base_pos + accepted + 1, "commit_verify_accept advances cur_pos by n_accepted+1");

        // Same verify with cancellation armed: must NOT throw, must match baseline.
        engine.reset();
        engine.prefill(prompt.data(), int(prompt.size()), nullptr);
        const int base_pos2 = engine.cur_pos();
        engine.set_cancel_check([]() -> bool { return true; }); // client already disconnected
        bool threw = false;
        std::vector<float> logits_arm;
        std::vector<int32_t> amax_arm;
        int accepted2 = 0;
        try {
            accepted2 = run_verify_commit(engine, pending, drafts, k, base_pos2, logits_arm, amax_arm);
        } catch (const Qwen4ExpCancelled&) {
            threw = true;
        }
        engine.set_cancel_check(nullptr);
        check(!threw, "forward_verify_logits does not throw with cancel armed (save_spec_hist)");
        if (!threw) {
            check(logits_arm == logits_base, "verify logits identical with cancel armed vs disarmed");
            check(amax_arm == amax_base, "verify argmax identical with cancel armed vs disarmed");
            check(accepted2 == accepted, "same draft acceptance with cancel armed");
            check(engine.cur_pos() == pos_after, "engine position consistent after armed-cancel verify");
        }
    }

    // ------------------------------------------------------------------
    // 4. decode_step (M == 1) never polls cancellation.
    // ------------------------------------------------------------------
    std::printf("test: decode_step ignores armed cancel (server emit_one contract)\n");
    {
        engine.reset();
        engine.prefill(prompt.data(), 64, nullptr);
        engine.set_cancel_check([]() -> bool { return true; });
        bool threw = false;
        try {
            (void)engine.decode_step(prompt[0]);
        } catch (const Qwen4ExpCancelled&) {
            threw = true;
        }
        check(!threw, "decode_step completes with cancel armed (abort handled by emit_one)");
        engine.set_cancel_check(nullptr);
    }

    // ------------------------------------------------------------------
    // 5. CancelGuard teardown: stale external flag ignored after disarm.
    // ------------------------------------------------------------------
    std::printf("test: cancel_check teardown (CancelGuard destructor)\n");
    {
        bool stale_flag = true;                       // client already gone
        engine.set_cancel_check([&]() -> bool { return stale_flag; });
        engine.set_cancel_check(nullptr);             // guard destructor clears the hook
        bool threw = false;
        try {
            engine.reset();
            engine.prefill(prompt.data(), 256, nullptr);
        } catch (const Qwen4ExpCancelled&) {
            threw = true;
        }
        check(!threw, "prefill completes after set_cancel_check(nullptr) despite stale flag");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
