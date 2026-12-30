#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace hf {

// ============================================================================
// Issue #34: Bandwidth-Bounded Expert-Coalesced Speculative Tree Pruner
//
// On 256-expert top-8 MoE (Qwen4-35B-A3B EXL3 4bpw), widening a verification
// batch from M=1 to M=16 fans out across up to min(256, 8*M) unique routed
// experts per layer, inflating EXL3 weight reads across all 40 layers.
//
// This header provides:
//   1. An analytical + empirically-calibrated unique-expert fan-out curve
//      E_uniq(M) = E * (1 - (1 - k/E)^M) * overlap_scale.
//   2. Cumulative-confidence pruning (prod(p_draft) >= tau_ctx) and
//      bandwidth-bounded marginal throughput selection maximizing:
//          expected_emitted_tokens(nd_a, nd_b) / T_verify(1 + nd_a + nd_b)
//      so low-probability branches never trigger wasted MoE expert weight reads.
//   3. Zero-overhead opt-out: `NEFON_TREE_TAU_CTX=0` disables all pruning.
// ============================================================================

struct MoeBandwidthModel {
    int   num_experts          = 256;
    int   top_k                = 8;
    float overlap_scale        = 0.85f; // empirical token-to-token router correlation (<1.0 = more sharing)
    float base_verify_ms       = 5.2f;  // fixed backbone + shared expert + QSA/GDN latency per verify call
    float ms_per_unique_expert = 0.085f;// incremental EXL3 4bpw routed-expert bandwidth cost across 40 layers

    float est_unique_experts(int M) const noexcept {
        if (M <= 0) return 0.0f;
        const float e = static_cast<float>(std::max(1, num_experts));
        const float k = static_cast<float>(std::clamp(top_k, 1, num_experts));
        if (M == 1) return k;
        const float iid = e * (1.0f - std::pow(1.0f - k / e, static_cast<float>(M)));
        const float scaled = k + (iid - k) * std::clamp(overlap_scale, 0.35f, 1.15f);
        return std::clamp(scaled, k, std::min(e, k * static_cast<float>(M)));
    }

    float est_verify_ms(int M) const noexcept {
        return base_verify_ms + ms_per_unique_expert * est_unique_experts(M);
    }
};

struct SpecTreePruneConfig {
    float tau_ctx             = 0.08f; // cumulative branch confidence threshold (`0` disables pruning)
    int   max_tree_m          = 10;    // hard cap on total verify tokens M = 1 + nd_a + nd_b
    int   max_unique_experts  = 0;     // optional hard unique-expert budget per layer (0 = unconstrained)
    MoeBandwidthModel bw{};
};

struct SpecTreePruneDecision {
    int   nd_a                = 0;
    int   nd_b                = 0;
    int   total_m             = 1;
    float expected_tokens     = 1.0f;
    float est_unique_experts  = 8.0f;
    float est_verify_ms       = 5.88f;
    float tok_per_ms          = 0.17f;
    bool  pruned              = false;
};

// Runtime toggle: NEFON_TREE_TAU_CTX (default 0.08; 0 disables bandwidth-bounded tree pruning).
inline float spec_tree_tau_ctx_env() {
    const char* s = std::getenv("NEFON_TREE_TAU_CTX");
    if (!s || !*s) return 0.08f;
    const float v = std::strtof(s, nullptr);
    return (v <= 0.0f) ? 0.0f : std::clamp(v, 0.0f, 0.95f);
}

// Optional hard unique-expert fan-out cap per verify step (NEFON_TREE_MAX_UNIQUE_EXPERTS, 0=auto).
inline int spec_tree_max_unique_experts_env() {
    const char* s = std::getenv("NEFON_TREE_MAX_UNIQUE_EXPERTS");
    if (!s || !*s) return 0;
    return std::max(0, std::atoi(s));
}

// Select optimal (nd_a, nd_b) for a 2-branch speculative verification tree where Branch B
// forks from Branch A at depth `fork_d` (0 <= fork_d < raw_nd_a).
//   - `confs_a[0..raw_nd_a-1]`: per-slot Branch A draft probabilities
//   - `confs_b[0..raw_nd_b-1]`: per-slot Branch B draft probabilities (starting with p2(fork_d))
// When `cfg.tau_ctx <= 0.0f` and `cfg.max_unique_experts <= 0`, returns unpruned (raw_nd_a, raw_nd_b).
inline SpecTreePruneDecision prune_spec_tree_bandwidth_bounded(
    const float* confs_a,
    int raw_nd_a,
    int fork_d,
    const float* confs_b,
    int raw_nd_b,
    const SpecTreePruneConfig& cfg
) noexcept {
    SpecTreePruneDecision out{};
    raw_nd_a = std::max(0, raw_nd_a);
    raw_nd_b = (confs_b != nullptr && raw_nd_b > 0) ? raw_nd_b : 0;

    auto clamp_p = [](float p) { return std::clamp(p, 0.0f, 1.0f); };

    // Precompute Branch A cumulative reach & expected tokens for prefix length k in [0..raw_nd_a]
    float cum_a[33] = {};
    float exp_a[33] = {};
    const int cap_a = std::min(raw_nd_a, 32);
    cum_a[0] = 1.0f;
    exp_a[0] = 1.0f; // anchor token is always emitted
    for (int i = 0; i < cap_a; ++i) {
        const float p = (confs_a != nullptr) ? clamp_p(confs_a[i]) : 1.0f;
        cum_a[i + 1] = cum_a[i] * p;
        exp_a[i + 1] = exp_a[i] + cum_a[i + 1];
    }

    // Opt-out mode: keep raw widths (clamped only by max_tree_m)
    if (cfg.tau_ctx <= 0.0f && cfg.max_unique_experts <= 0) {
        int ka = std::min(cap_a, std::max(0, cfg.max_tree_m - 1));
        int kb = std::min(raw_nd_b, std::max(0, cfg.max_tree_m - 1 - ka));
        if (fork_d >= ka) kb = 0;
        float et = exp_a[ka];
        if (kb > 0) {
            float bc = cum_a[std::clamp(fork_d, 0, ka)];
            for (int j = 0; j < kb; ++j) {
                bc *= clamp_p(confs_b[j]);
                et += bc;
            }
        }
        out.nd_a = ka;
        out.nd_b = kb;
        out.total_m = 1 + ka + kb;
        out.expected_tokens = et;
        out.est_unique_experts = cfg.bw.est_unique_experts(out.total_m);
        out.est_verify_ms = cfg.bw.est_verify_ms(out.total_m);
        out.tok_per_ms = et / std::max(out.est_verify_ms, 1e-4f);
        out.pruned = (ka < raw_nd_a || kb < raw_nd_b);
        return out;
    }

    // Determine max feasible M satisfying both max_tree_m and max_unique_experts
    int m_limit = std::max(1, cfg.max_tree_m);
    if (cfg.max_unique_experts > 0) {
        while (m_limit > 2 && cfg.bw.est_unique_experts(m_limit) > static_cast<float>(cfg.max_unique_experts)) {
            --m_limit;
        }
    }

    // Confidence ceiling on Branch A: prune tail slots whose cumulative reach < tau_ctx
    // (always allow k=1 if slot 0 has non-trivial confidence >= 0.5 * tau_ctx).
    int max_ka = 0;
    for (int k = 1; k <= cap_a && (1 + k) <= m_limit; ++k) {
        const float thresh = (k == 1) ? (0.5f * cfg.tau_ctx) : cfg.tau_ctx;
        if (cum_a[k] >= thresh) max_ka = k;
        else break;
    }
    if (max_ka == 0 && cap_a > 0 && m_limit >= 2) max_ka = 1;

    // Evaluate all valid (ka, kb) pairs maximizing bandwidth-weighted throughput (tok/ms)
    int best_ka = max_ka;
    int best_kb = 0;
    float best_exp = exp_a[best_ka];
    float best_ms  = cfg.bw.est_verify_ms(1 + best_ka);
    float best_rate = best_exp / std::max(best_ms, 1e-4f);

    for (int ka = 1; ka <= max_ka; ++ka) {
        const int m_a = 1 + ka;
        const float ms_a = cfg.bw.est_verify_ms(m_a);
        const float rate_a = exp_a[ka] / std::max(ms_a, 1e-4f);
        if (rate_a > best_rate) {
            best_rate = rate_a;
            best_ka = ka;
            best_kb = 0;
            best_exp = exp_a[ka];
            best_ms = ms_a;
        }
        // Consider Branch B continuations only if fork_d is inside [0..ka-1]
        if (raw_nd_b > 0 && fork_d >= 0 && fork_d < ka) {
            float b_cum = cum_a[fork_d];
            float et = exp_a[ka];
            const int max_kb = std::min(raw_nd_b, m_limit - m_a);
            for (int kb = 1; kb <= max_kb; ++kb) {
                b_cum *= clamp_p(confs_b[kb - 1]);
                if (b_cum < cfg.tau_ctx) break;
                et += b_cum;
                const int m_tot = m_a + kb;
                const float ms_tot = cfg.bw.est_verify_ms(m_tot);
                const float rate_tot = et / std::max(ms_tot, 1e-4f);
                if (rate_tot > best_rate) {
                    best_rate = rate_tot;
                    best_ka = ka;
                    best_kb = kb;
                    best_exp = et;
                    best_ms = ms_tot;
                }
            }
        }
    }

    out.nd_a = best_ka;
    out.nd_b = best_kb;
    out.total_m = 1 + best_ka + best_kb;
    out.expected_tokens = best_exp;
    out.est_unique_experts = cfg.bw.est_unique_experts(out.total_m);
    out.est_verify_ms = best_ms;
    out.tok_per_ms = best_rate;
    out.pruned = (best_ka < raw_nd_a || best_kb < raw_nd_b);
    return out;
}

} // namespace hf
