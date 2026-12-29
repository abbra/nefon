#pragma once

// EVICT-lite: startup cost-model / survival-EMA planner for adaptive MTP
// verification depth (arXiv:2605.00342).
//
// For a draft length k the engine pays one draft of k tokens plus one verify of
// k + 1 tokens, and earns 1 + sum_{j<k} P(accepted >= j + 1) emitted tokens.
// The planner keeps a measured cost table C(k) and a per-position survival EMA,
// and picks k* = argmax_k E_tok(k) / C(k).
//
// Header-only and GPU-free: engine.cu and the pure CPU unit test
// (tests/test_evict_mtp.cpp) share exactly this implementation. No CUDA types
// are referenced here, and every decision is host-side (zero per-step syncs).

#include <algorithm>
#include <cmath>

namespace hf {

// Opt-in configuration. Defaults are the upstream behaviour: disabled.
struct EvictConfig {
    bool  enabled        = false;
    float alpha          = 0.06f;
    int   probe_interval = 32;
};

struct EvictPlanner {
    static constexpr int   MAX_K                  = 5;
    static constexpr float DEFAULT_ALPHA          = 0.06f;
    static constexpr int   DEFAULT_PROBE_INTERVAL = 32;
    static constexpr float MIN_SURV               = 0.01f;
    static constexpr float MAX_SURV               = 0.99f;
    // Exploration only probes one position deeper while the current frontier
    // still looks promising; below this the draft is simply too weak to spend on.
    static constexpr float PROBE_SURV_FLOOR       = 0.35f;

    // C(k) = C_draft(k) + C_verify(k + 1) in milliseconds. Index 0 is unused.
    // Defaults are the linear fallback C(k) = 1.0 + 0.12 * k used whenever the
    // startup micro-profiler cannot run (graph capture off, no MTP, failure).
    float cost_ms[MAX_K + 1] = {0.0f, 1.12f, 1.24f, 1.36f, 1.48f, 1.60f};

    // surv_ema[j] = P(accepted >= j + 1), i.e. the probability that draft
    // position j survives verification. Initialised from the EVICT-lite prior.
    float surv_ema[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};

    float alpha          = DEFAULT_ALPHA;
    int   probe_interval = DEFAULT_PROBE_INTERVAL;
    int   steps          = 0;

    // Exploration bookkeeping. `select_k` is const, so consuming a pending
    // probe and remembering the last decision happen through mutable fields.
    mutable int probe_k_        = 0;
    mutable int last_selected_k_ = 1;
    mutable int last_max_k_      = MAX_K;
    int         probe_countdown_ = DEFAULT_PROBE_INTERVAL;

    static constexpr float default_cost(int k) {
        return 1.0f + 0.12f * static_cast<float>(k);
    }

    static constexpr float default_survival(int j) {
        constexpr float kInit[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};
        return (j >= 0 && j < MAX_K) ? kInit[j] : MIN_SURV;
    }

    // Sanitised cost: out-of-range, zero, negative, NaN and Inf entries fall
    // back to the linear default so a bad measurement can never poison argmax.
    float cost(int k) const {
        if (k < 0 || k > MAX_K) return default_cost(std::max(1, std::min(k, MAX_K)));
        const float c = cost_ms[k];
        return (std::isfinite(c) && c > 0.0f) ? c : default_cost(k);
    }

    // Sanitised and range-clamped survival for position j (no monotonic fix).
    float survival(int j) const {
        if (j < 0 || j >= MAX_K) return MIN_SURV;
        const float s = surv_ema[j];
        if (!std::isfinite(s)) return default_survival(j);
        return std::min(MAX_SURV, std::max(MIN_SURV, s));
    }

    // Expected emitted tokens for draft length k:
    //   E_tok(k) = 1 + sum_{j=0}^{k-1} surv[j]
    // Survival is made monotonically non-increasing during evaluation
    // (surv[j] <= surv[j-1]) so a noisy EMA can never invent an extra token.
    float expected_tokens(int k) const {
        k = std::max(0, std::min(k, MAX_K));
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float s = std::min(prev, survival(j));
            prev = s;
            e += s;
        }
        return e;
    }

    // Cost-normalised utility E_tok(k) / C(k); exposed for tests and telemetry.
    float utility(int k) const {
        k = std::max(1, std::min(k, MAX_K));
        return expected_tokens(k) / cost(k);
    }

    // k* = argmax_{1..max_k} E_tok(k) / C(k). Ties prefer the smaller (cheaper)
    // k. A pending exploration probe may lift the choice by exactly one.
    int select_k(int max_k) const {
        max_k = std::max(1, std::min(max_k, MAX_K));
        int best = 1;
        float best_u = -1.0f;
        for (int k = 1; k <= max_k; ++k) {
            const float u = utility(k);
            if (u > best_u + 1e-9f) {
                best_u = u;
                best = k;
            }
        }
        if (probe_k_ > best && probe_k_ <= max_k) best = probe_k_;
        probe_k_ = 0;
        last_selected_k_ = best;
        last_max_k_ = max_k;
        return best;
    }

    // Feed one verified step: drafted_k positions were tested, accepted_cnt
    // of them accepted (accepted_cnt <= drafted_k). Only tested positions are
    // updated. Every `probe_interval` steps, if k < max_k and the frontier still
    // survives reasonably often, arm a one-step probe at k + 1 so a later rise
    // in acceptance can be re-discovered instead of locking in a small k.
    void observe(int drafted_k, int accepted_cnt) {
        drafted_k = std::max(0, std::min(drafted_k, MAX_K));
        accepted_cnt = std::max(0, std::min(accepted_cnt, drafted_k));
        const float a = (std::isfinite(alpha) && alpha > 0.0f && alpha < 1.0f) ? alpha : DEFAULT_ALPHA;
        for (int j = 0; j < drafted_k; ++j) {
            const float obs = (j < accepted_cnt) ? 1.0f : 0.0f;
            float next = a * obs + (1.0f - a) * survival(j);
            if (!std::isfinite(next)) next = default_survival(j);
            surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
        }
        ++steps;
        const int interval = std::max(1, probe_interval);
        if (probe_countdown_ > interval) probe_countdown_ = interval;
        if (--probe_countdown_ <= 0) {
            probe_countdown_ = interval;
            const int k = std::max(1, std::min(last_selected_k_, MAX_K));
            if (k < last_max_k_ && survival(k - 1) > PROBE_SURV_FLOOR) probe_k_ = k + 1;
        }
    }

    void set_cost(int k, float ms) {
        if (k < 1 || k > MAX_K) return;
        cost_ms[k] = (std::isfinite(ms) && ms > 0.0f) ? ms : default_cost(k);
    }

    void reset_cost_curve() {
        for (int k = 1; k <= MAX_K; ++k) cost_ms[k] = default_cost(k);
    }

    // Clean reset for a fresh prompt/request. The engine keeps warmed EMAs
    // across requests by default (acceptance behaviour is model, not prompt,
    // specific); call this when a caller wants a cold planner.
    void reset_session() {
        for (int j = 0; j < MAX_K; ++j) surv_ema[j] = default_survival(j);
        steps = 0;
        probe_k_ = 0;
        last_selected_k_ = 1;
        last_max_k_ = MAX_K;
        probe_countdown_ = std::max(1, probe_interval);
    }
};

} // namespace hf
