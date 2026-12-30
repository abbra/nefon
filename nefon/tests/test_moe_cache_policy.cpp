// Unit tests for the 8-class Decayed-CRF LRU MoE cache policy (Task 2 of the
// In-Graph MoE Cache plan). CPU-only golden reference: 0 VRAM, no CUDA device
// needed. These pin the exact semantics that the GPU assign/book kernels (Task 4)
// must reproduce bit-for-bit.
//
// What these tests pin:
//   1. moe_crf_to_class() class boundaries (floor(log2(crf)) clamped to [0,7]).
//   2. Same-layer pin protection: accessed (hit) experts are never evicted while
//      misses get fresh distinct slots.
//   3. Batch dedup + CSR: a repeated expert across tokens is counted once and its
//      token/weight rows are recorded in CSR form.
//   4. Scan resistance: a flood of one-hit-wonder misses does not evict hot experts.
//   5. invalidate_range / restore_range: borrowed slots are unmapped during borrow
//      and capacity is fully restored afterwards.
//
// Exit code: 0 = all checks passed, 1 = at least one failed.

#include "in_graph_moe_cache.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace hf;

static int g_fails = 0;
static void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("  [FAIL] %s\n", msg);
        ++g_fails;
    } else {
        std::printf("  [ok] %s\n", msg);
    }
}

// ---------------------------------------------------------------------------
// 1. CRF -> class boundaries
// ---------------------------------------------------------------------------
static void test_crf_class_boundaries() {
    std::printf("test_crf_class_boundaries\n");
    check(moe_crf_to_class(1.0f) == 0, "crf 1.0 -> class 0");
    check(moe_crf_to_class(1.99f) == 0, "crf 1.99 -> class 0");
    check(moe_crf_to_class(2.0f) == 1, "crf 2.0 -> class 1");
    check(moe_crf_to_class(4.0f) == 2, "crf 4.0 -> class 2");
    check(moe_crf_to_class(128.0f) == 7, "crf 128.0 -> class 7");
    check(moe_crf_to_class(1000.0f) == 7, "crf 1000.0 -> class 7 (clamped)");
    // Decay math sanity: a fresh access (dt=0) grows the CRF; a stale one decays.
    check(moe_crf_update(1.0f, 0, 256.0f) > 1.0f, "crf_update grows on fresh access");
    check(std::fabs(moe_crf_update(64.0f, 100000, 256.0f) - 1.0f) < 1e-3f,
          "crf_update decays to ~1 after long dt");
}

// ---------------------------------------------------------------------------
// 2. Same-layer pin protection
// ---------------------------------------------------------------------------
static void test_same_layer_pin_protection() {
    std::printf("test_same_layer_pin_protection\n");
    MoeCachePolicyCpu cache;
    MoeCacheConfig cfg;
    cfg.num_layers = 2;
    cfg.num_experts = 16;
    cfg.num_slots = 6;
    cache.init(cfg);

    // Warm 6 slots: cache experts 0..5 in layer 0.
    {
        int32_t ids[6] = {0, 1, 2, 3, 4, 5};
        float w[6] = {1, 1, 1, 1, 1, 1};
        MoeCacheDispatchList hits, misses;
        std::vector<MoeCacheFill> fills;
        cache.assign_and_book(0, ids, w, 6, 1, hits, misses, fills);
    }

    // Request 6 experts in layer 0 where misses appear BEFORE hits in routing order:
    // 6..9 are misses; 4,5 are hits (actually the coldest in class 0 from warm-up!).
    // Two-phase pre-pinning MUST protect hits 4 and 5 from being evicted by 6..9,
    // AND placed misses 6..9 must protect each other from same-step clobbering.
    int32_t ids[6] = {6, 7, 8, 9, 4, 5};
    float w[6] = {1, 1, 1, 1, 1, 1};
    MoeCacheDispatchList hits, misses;
    std::vector<MoeCacheFill> fills;
    cache.assign_and_book(0, ids, w, 6, 1, hits, misses, fills);

    check(hits.num_unique == 2, "2 hits reported");
    check(misses.num_unique == 4, "4 misses reported");
    check(hits.num_pairs == 2, "hits.num_pairs == 2 (independent CSR)");
    check(misses.num_pairs == 4, "misses.num_pairs == 4 (independent CSR)");
    check(hits.row_off[0] == 0 && hits.row_off[1] == 1, "hits CSR starts at 0");
    check(misses.row_off[0] == 0 && misses.row_off[3] == 3, "misses CSR starts at 0");
    check(hits.exp_of_row[0] == 0 && hits.exp_of_row[1] == 1, "hits exp_of_row == u in [0..U-1]");
    check(misses.exp_of_row[0] == 0 && misses.exp_of_row[3] == 3, "misses exp_of_row == u in [0..U-1]");
    check(static_cast<int>(fills.size()) == 4, "4 fills emitted (one per miss)");

    // The 2 trailing hits must still be mapped (not evicted by leading misses!).
    check(cache.map_get(0, 4) >= 0, "trailing hit expert 4 still mapped");
    check(cache.map_get(0, 5) >= 0, "trailing hit expert 5 still mapped");
    // The 4 misses must each occupy a distinct slot.
    std::vector<int> slots;
    for (int e : {6, 7, 8, 9}) {
        int s = cache.map_get(0, e);
        check(s >= 0, "miss expert mapped to a slot");
        slots.push_back(s);
    }
    bool distinct = true;
    for (size_t i = 0; i < slots.size(); ++i)
        for (size_t j = i + 1; j < slots.size(); ++j)
            if (slots[i] == slots[j]) distinct = false;
    check(distinct, "4 misses occupy distinct slots");
    check(cache.check_invariants(), "invariants hold after pin-protected step");
}

// ---------------------------------------------------------------------------
// 3. Batch dedup + CSR
// ---------------------------------------------------------------------------
static void test_batch_dedup_csr() {
    std::printf("test_batch_dedup_csr\n");
    MoeCachePolicyCpu cache;
    MoeCacheConfig cfg;
    cfg.num_layers = 1;
    cfg.num_experts = 16;
    cfg.num_slots = 8;
    cache.init(cfg);

    // M=4 tokens, K=2 experts each. Expert 5 appears on tokens 0,1,3.
    // topk_ids[token*K + k], topk_w likewise.
    int32_t ids[8] = {5, 1,   // token 0
                      5, 2,   // token 1
                      3, 4,   // token 2
                      5, 6};  // token 3
    float w[8] = {0.5f, 0.1f,
                  0.25f, 0.2f,
                  0.3f, 0.4f,
                  0.75f, 0.1f};
    MoeCacheDispatchList hits, misses;
    std::vector<MoeCacheFill> fills;
    cache.assign_and_book(0, ids, w, 4, 2, hits, misses, fills);

    // Expert 5 must be counted once across hits+misses.
    int count5 = 0;
    for (int i = 0; i < hits.num_unique; ++i)
        if (hits.expert_id[i] == 5) ++count5;
    for (int i = 0; i < misses.num_unique; ++i)
        if (misses.expert_id[i] == 5) ++count5;
    check(count5 == 1, "expert 5 counted exactly once (dedup)");

    // Exactly one fill for expert 5.
    int fills5 = 0;
    for (const auto& f : fills)
        if (f.expert_id == 5) ++fills5;
    check(fills5 == 1, "exactly one fill for expert 5");

    // Find expert 5's dispatch entry (in hits or misses) and check its CSR rows.
    const MoeCacheDispatchList* list5 = nullptr;
    int idx5 = -1;
    for (int i = 0; i < hits.num_unique; ++i)
        if (hits.expert_id[i] == 5) { list5 = &hits; idx5 = i; break; }
    if (!list5)
        for (int i = 0; i < misses.num_unique; ++i)
            if (misses.expert_id[i] == 5) { list5 = &misses; idx5 = i; break; }
    check(list5 != nullptr, "expert 5 present in a dispatch list");
    if (list5) {
        check(list5->row_cnt[idx5] == 3, "expert 5 row_cnt == 3");
        int off = list5->row_off[idx5];
        check(list5->tok_row[off + 0] == 0, "expert 5 token row 0 == 0");
        check(list5->tok_row[off + 1] == 1, "expert 5 token row 1 == 1");
        check(list5->tok_row[off + 2] == 3, "expert 5 token row 2 == 3");
        check(std::fabs(list5->row_wt[off + 0] - 0.5f) < 1e-6f, "expert 5 weight 0 == 0.5");
        check(std::fabs(list5->row_wt[off + 1] - 0.25f) < 1e-6f, "expert 5 weight 1 == 0.25");
        check(std::fabs(list5->row_wt[off + 2] - 0.75f) < 1e-6f, "expert 5 weight 2 == 0.75");
    }
    check(cache.check_invariants(), "invariants hold after dedup step");
}

// ---------------------------------------------------------------------------
// 4. Scan resistance
// ---------------------------------------------------------------------------
static void test_scan_resistance() {
    std::printf("test_scan_resistance\n");
    MoeCachePolicyCpu cache;
    MoeCacheConfig cfg;
    cfg.num_layers = 4;
    cfg.num_experts = 128;
    cfg.num_slots = 64;
    cache.init(cfg);

    // Seed 24 hot experts (touched 5x each -> high CRF -> high class).
    for (int round = 0; round < 5; ++round) {
        int32_t ids[24];
        float w[24];
        for (int i = 0; i < 24; ++i) { ids[i] = i; w[i] = 1.0f; }
        MoeCacheDispatchList hits, misses;
        std::vector<MoeCacheFill> fills;
        cache.assign_and_book(0, ids, w, 24, 1, hits, misses, fills);
    }

    // Flood 400 one-hit-wonder misses in 10 realistic decode steps (40 per step).
    for (int step = 0; step < 10; ++step) {
        int32_t ids[40];
        float w[40];
        for (int i = 0; i < 40; ++i) {
            ids[i] = 24 + ((step * 40 + i) % 100);
            w[i] = 0.01f;
        }
        MoeCacheDispatchList hits, misses;
        std::vector<MoeCacheFill> fills;
        cache.assign_and_book(0, ids, w, 40, 1, hits, misses, fills);
    }

    // At least 22 of the 24 hot experts must survive.
    int survivors = 0;
    for (int e = 0; e < 24; ++e)
        if (cache.map_get(0, e) >= 0) ++survivors;
    check(survivors >= 22, ">= 22/24 hot experts survive the scan flood");
    check(cache.check_invariants(), "invariants hold after scan-resistance step");
}

// ---------------------------------------------------------------------------
// 5. invalidate_range / restore_range
// ---------------------------------------------------------------------------
static void test_invalidate_and_restore_range() {
    std::printf("test_invalidate_and_restore_range\n");
    MoeCachePolicyCpu cache;
    MoeCacheConfig cfg;
    cfg.num_layers = 2;
    cfg.num_experts = 32;
    cfg.num_slots = 64;
    cache.init(cfg);

    cache.invalidate_range(48, 64);  // borrow slots [48, 64)

    // During borrow, no (layer, expert) may map into [48, 64).
    bool borrowed_unused = true;
    for (int l = 0; l < cfg.num_layers; ++l)
        for (int e = 0; e < cfg.num_experts; ++e) {
            int s = cache.map_get(l, e);
            if (s >= 48 && s < 64) borrowed_unused = false;
        }
    check(borrowed_unused, "no expert maps into borrowed range [48,64) during borrow");

    // Run 50 steps; borrowed slots must never be allocated.
    for (int step = 0; step < 50; ++step) {
        int32_t ids[4] = {step % 32, (step + 1) % 32, (step + 2) % 32, (step + 3) % 32};
        float w[4] = {1, 1, 1, 1};
        MoeCacheDispatchList hits, misses;
        std::vector<MoeCacheFill> fills;
        cache.assign_and_book(0, ids, w, 4, 1, hits, misses, fills);
        for (const auto& f : fills) {
            if (f.dst_slot >= 48 && f.dst_slot < 64) borrowed_unused = false;
        }
    }
    check(borrowed_unused, "borrowed range never allocated across 50 steps");

    cache.restore_range(48, 64);  // give them back
    check(cache.check_invariants(), "invariants hold after restore");
    // Capacity is fully usable again: a fresh expert can take any slot in [0,64).
    int32_t ids[1] = {7};
    float w[1] = {1.0f};
    MoeCacheDispatchList hits, misses;
    std::vector<MoeCacheFill> fills;
    cache.assign_and_book(0, ids, w, 1, 1, hits, misses, fills);
    check(cache.map_get(0, 7) >= 0 && cache.map_get(0, 7) < 64,
          "full capacity [0,64) usable after restore");
    check(cache.check_invariants(), "invariants hold after post-restore step");
}

int main() {
    test_crf_class_boundaries();
    test_same_layer_pin_protection();
    test_batch_dedup_csr();
    test_scan_resistance();
    test_invalidate_and_restore_range();

    if (g_fails == 0) {
        std::printf("moe_cache_policy: ALL CHECKS PASSED\n");
        return 0;
    }
    std::printf("moe_cache_policy: %d check(s) FAILED\n", g_fails);
    return 1;
}
