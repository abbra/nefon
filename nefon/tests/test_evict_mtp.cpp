// CPU-only unit tests for the EVICT-lite MTP cost-utility planner
// (include/evict_planner.hpp). No GPU, no model weights, no CUDA headers.
//
// Covered contracts:
//   - exact argmax of E_tok(k) / C(k) under flat, default and steep cost curves
//   - high-acceptance regime climbs to k = 5, low-acceptance regime drops to k = 1
//   - the periodic exploration probe re-discovers a recovered acceptance regime
//   - NaN / zero / negative / infinite costs and survivals never poison a decision
//   - monotonic survival enforcement during evaluation
//   - only draft positions actually tested are updated
//   - opt-in default is disabled and reset_session() restores the priors

#include "evict_planner.hpp"

#include <cmath>
#include <cstdio>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_near(float got, float want, const char* what) {
    if (!(std::fabs(got - want) <= 1e-4f)) {
        std::printf("FAIL: %s (got %.6f, want %.6f)\n", what, got, want);
        ++g_fails;
    }
}

// Drives `steps` verified rounds with a fixed per-position acceptance pattern.
void drive(hf::EvictPlanner& p, int k, int accepted, int steps) {
    for (int i = 0; i < steps; ++i) p.observe(k, accepted);
}

} // namespace

int main() {
    using hf::EvictPlanner;

    // --- opt-in default is disabled -----------------------------------------
    {
        hf::EvictConfig cfg;
        check(!cfg.enabled, "EvictConfig defaults to disabled (upstream behaviour)");
        check_near(cfg.alpha, 0.06f, "default alpha");
        check(cfg.probe_interval == 32, "default probe interval");
    }

    // --- exact argmax under three cost curves --------------------------------
    {
        EvictPlanner p; // prior survival: 0.82 0.65 0.50 0.36 0.24
        check_near(p.expected_tokens(1), 1.82f, "E_tok(1)");
        check_near(p.expected_tokens(3), 2.97f, "E_tok(3)");
        check(p.select_k(5) == 4, "default cost curve picks k=4");

        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, 1.0f);
        check(p.select_k(5) == 5, "flat cost curve picks k=5 (E_tok strictly grows)");

        const float steep[EvictPlanner::MAX_K + 1] = {0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f};
        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, steep[k]);
        check(p.select_k(5) == 1, "steep cost curve picks k=1");

        // max_k is a hard cap on the search.
        p.set_cost(1, 1.0f);
        p.set_cost(2, 1.2f);
        p.set_cost(3, 1.5f);
        p.set_cost(4, 1.6f);
        p.set_cost(5, 1.7f);
        check(p.select_k(2) == 2, "max_k caps the candidate set");
        check(p.select_k(1) == 1, "max_k=1 forces k=1");
        check(p.select_k(0) == 1, "max_k=0 is clamped to 1");
        check(p.select_k(99) == 5, "max_k above MAX_K is clamped");
    }

    // --- high / low acceptance regimes ---------------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 5, 120); // every drafted position accepted
        check(p.select_k(5) == 5, "high-acceptance regime picks k=5");

        EvictPlanner q;
        drive(q, 5, 0, 120); // every drafted position rejected
        check(q.select_k(5) == 1, "low-acceptance regime drops to k=1");
    }

    // --- periodic probe recovers a low -> high regime ------------------------
    {
        EvictPlanner p;
        p.probe_interval = 4;
        p.probe_countdown_ = 4;
        for (int i = 0; i < 80; ++i) { // realistic closed loop, acceptance is zero
            const int k = p.select_k(5);
            p.observe(k, 0);
        }
        check(p.select_k(5) == 1, "pegged at k=1 before the regime change");
        int seen_above_one = 0;
        for (int i = 0; i < 400; ++i) {
            const int k = p.select_k(5);
            if (k > 1) ++seen_above_one;
            p.observe(k, k); // acceptance is high again
        }
        check(seen_above_one > 0, "probe explores above k=1 after acceptance recovers");
        check(p.select_k(5) == 5, "probe lets the planner recover to k=5");
    }

    // --- NaN / zero / negative / infinite cost safety ------------------------
    {
        EvictPlanner p;
        p.cost_ms[2] = 0.0f;
        p.cost_ms[3] = std::nanf("");
        p.cost_ms[4] = -3.0f;
        p.cost_ms[5] = INFINITY;
        const int k = p.select_k(5);
        check(k >= 1 && k <= 5, "invalid costs still yield a valid k");
        check(k == 4, "invalid costs fall back to the linear default curve");
        check(std::isfinite(p.utility(k)), "utility stays finite with invalid costs");

        EvictPlanner s;
        s.surv_ema[0] = std::nanf("");
        s.surv_ema[2] = INFINITY;
        s.surv_ema[4] = -1.0f;
        const int ks = s.select_k(5);
        check(ks >= 1 && ks <= 5, "invalid survivals still yield a valid k");
        check(std::isfinite(s.expected_tokens(5)), "E_tok stays finite with invalid survivals");
    }

    // --- monotonic survival enforcement in evaluation -----------------------
    {
        EvictPlanner p;
        p.surv_ema[0] = 0.90f;
        p.surv_ema[1] = 0.10f;
        p.surv_ema[2] = 0.95f; // noisy rise must not add tokens
        p.surv_ema[3] = 0.20f;
        p.surv_ema[4] = 0.99f;
        check_near(p.expected_tokens(5), 1.0f + 0.90f + 4 * 0.10f, "monotonic E_tok");
    }

    // --- only tested positions are updated ----------------------------------
    {
        EvictPlanner p;
        const float before[EvictPlanner::MAX_K] = {p.surv_ema[0], p.surv_ema[1], p.surv_ema[2],
                                                  p.surv_ema[3], p.surv_ema[4]};
        p.observe(2, 1);
        check(p.surv_ema[0] != before[0], "position 0 updated");
        check(p.surv_ema[1] != before[1], "position 1 updated");
        check(p.surv_ema[2] == before[2], "untested position 2 untouched");
        check(p.surv_ema[3] == before[3], "untested position 3 untouched");
        check(p.surv_ema[4] == before[4], "untested position 4 untouched");
        check(p.steps == 1, "observe counts one step");

        // Out-of-range observations are clamped, not propagated.
        p.observe(99, -5);
        for (int j = 0; j < EvictPlanner::MAX_K; ++j) {
            check(p.surv_ema[j] >= EvictPlanner::MIN_SURV && p.surv_ema[j] <= EvictPlanner::MAX_SURV,
                  "survival clamped to [0.01, 0.99]");
        }
    }

    // --- reset_session restores the priors ----------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 0, 50);
        p.reset_session();
        check(p.steps == 0, "reset clears step count");
        check_near(p.surv_ema[0], 0.82f, "reset restores prior surv[0]");
        check_near(p.surv_ema[4], 0.24f, "reset restores prior surv[4]");
        check(p.probe_k_ == 0, "reset clears a pending probe");
    }

    // --- alpha override and invalid alpha fallback --------------------------
    {
        EvictPlanner p;
        p.alpha = 0.5f;
        p.observe(1, 1);
        check_near(p.surv_ema[0], 0.5f * 1.0f + 0.5f * 0.82f, "alpha=0.5 EMA step");

        EvictPlanner q;
        q.alpha = std::nanf("");
        q.observe(1, 1);
        check(std::isfinite(q.surv_ema[0]), "invalid alpha falls back to the default");
        check_near(q.surv_ema[0], 0.06f * 1.0f + 0.94f * 0.82f, "invalid alpha uses 0.06");
    }

    if (g_fails == 0) {
        std::printf("ok\n");
        return 0;
    }
    std::printf("FAILED (%d)\n", g_fails);
    return 1;
}
