// CPU unit test for Issue #34: Bandwidth-Bounded Expert-Coalesced Speculative Tree Pruner.

#include "spec_tree_pruner.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

} // namespace

int main() {
    std::printf("=== Issue #34 Speculative Tree Bandwidth Pruner Unit Tests ===\n");

    // 1. MoE unique-expert fan-out curve monotonicity & exact bounds
    MoeBandwidthModel bw{};
    const float u1  = bw.est_unique_experts(1);
    const float u4  = bw.est_unique_experts(4);
    const float u8  = bw.est_unique_experts(8);
    const float u16 = bw.est_unique_experts(16);
    check(std::fabs(u1 - 8.0f) < 1e-4f, "E_uniq(1) == 8.0");
    check(u1 < u4 && u4 < u8 && u8 < u16 && u16 <= 128.0f,
          "E_uniq(M) strictly monotonic & bounded across M=1..16");
    check(bw.est_verify_ms(1) < bw.est_verify_ms(8) && bw.est_verify_ms(8) < bw.est_verify_ms(16),
          "est_verify_ms(M) strictly increases with unique-expert fan-out");

    // 2. Low-confidence Branch A & Branch B tails get pruned below tau_ctx
    {
        const float confs_a[7] = {0.92f, 0.85f, 0.30f, 0.15f, 0.10f, 0.10f, 0.10f};
        const float confs_b[4] = {0.20f, 0.10f, 0.10f, 0.10f};
        SpecTreePruneConfig cfg{};
        cfg.tau_ctx = 0.10f;
        cfg.max_tree_m = 10;
        const auto d = prune_spec_tree_bandwidth_bounded(confs_a, 7, 2, confs_b, 4, cfg);
        std::printf("  low-conf tail: raw=(7,4) -> pruned=(%d,%d) M=%d exp=%.2f uniq=%.1f\n",
                    d.nd_a, d.nd_b, d.total_m, d.expected_tokens, d.est_unique_experts);
        check(d.pruned && d.nd_a <= 3 && d.nd_b <= 1 && d.total_m <= 5,
              "Low-confidence Branch A & B tails are pruned to avoid wasted MoE expert reads");
    }

    // 3. High-confidence codegen chain + strong fork Branch B are retained
    {
        const float confs_a[6] = {0.98f, 0.96f, 0.55f, 0.95f, 0.92f, 0.90f};
        const float confs_b[3] = {0.42f, 0.90f, 0.88f};
        SpecTreePruneConfig cfg{};
        cfg.tau_ctx = 0.08f;
        cfg.max_tree_m = 10;
        const auto d = prune_spec_tree_bandwidth_bounded(confs_a, 6, 2, confs_b, 3, cfg);
        std::printf("  high-conf tree: raw=(6,3) -> chosen=(%d,%d) M=%d exp=%.2f uniq=%.1f\n",
                    d.nd_a, d.nd_b, d.total_m, d.expected_tokens, d.est_unique_experts);
        check(d.nd_a >= 5 && d.nd_b >= 2 && d.expected_tokens > 5.0f,
              "High-confidence Branch A + high-reach Branch B retained for maximum tok/ms");
    }

    // 4. Hard unique-expert budget (`max_unique_experts`) bounds total_m
    {
        const float confs_a[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        SpecTreePruneConfig cfg{};
        cfg.tau_ctx = 0.05f;
        cfg.max_tree_m = 12;
        cfg.max_unique_experts = 32;
        const auto d = prune_spec_tree_bandwidth_bounded(confs_a, 7, 0, nullptr, 0, cfg);
        check(d.est_unique_experts <= 32.0f && d.total_m < 8,
              "max_unique_experts=32 strictly caps verify width M");
    }

    // 5. tau_ctx=0 opt-out keeps raw unpruned widths (clamped only by max_tree_m)
    {
        const float confs_a[5] = {0.20f, 0.10f, 0.05f, 0.02f, 0.01f};
        const float confs_b[2] = {0.05f, 0.01f};
        SpecTreePruneConfig cfg{};
        cfg.tau_ctx = 0.0f;
        cfg.max_tree_m = 10;
        const auto d = prune_spec_tree_bandwidth_bounded(confs_a, 5, 1, confs_b, 2, cfg);
        check(!d.pruned && d.nd_a == 5 && d.nd_b == 2 && d.total_m == 8,
              "tau_ctx=0 opt-out preserves raw unpruned tree widths");
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
