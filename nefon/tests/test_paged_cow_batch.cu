// Issue #35 Unit & GPU Parity Test:
//   1. Pure-CPU CowPagePool allocator invariants (zero-copy refcounted 256-tok page sharing,
//      partial tail page privatization, write-after-fork CoW copy ops, contiguous PrefixRing
//      allocation, OOM strong exception safety, leak-free release & free-list canonicalization).
//   2. GPU Parity (via link-level hook `hf::test_qsa_paged_cow_gpu_parity()` in qsa_paged_int8.cu):
//      Verifies dense CoW fork + partial tail copy + divergent B=2 batch decode (bit-exact vs
//      contiguous reference, zero mutation of shared physical page) AND sparse CoW attention at
//      seq_len=2304 across 9 scrambled physical pages (batch indexer + Top-512 + Split-KV + prefill MMA).

#include "cow_page_pool.hpp"
#include "kernel_contract.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fails;                                                             \
        }                                                                          \
    } while (0)

static void test_cpu_cow_page_pool() {
    hf::CowPagePool pool;
    pool.init(/*total_pages=*/16, /*max_slots=*/4);

    CHECK(pool.total_pages() == 16, "total_pages == 16");
    CHECK(pool.free_pages() == 16, "initial free_pages == 16");
    CHECK(pool.used_pages() == 0, "initial used_pages == 0");
    CHECK(pool.shared_pages() == 0, "initial shared_pages == 0");
    CHECK(pool.is_solo_slot0(), "initial is_solo_slot0");

    // 1. Uncontested slot 0 receives strictly contiguous pages [0, 1, 2]
    std::vector<hf::CowPageCopyOp> copies;
    CHECK(pool.ensure_writable_range(0, 0, 600, copies), "slot 0 alloc 600 toks (3 pages)");
    CHECK(copies.empty(), "fresh alloc needs 0 CoW copies");
    CHECK(pool.is_slot_contiguous_from_zero(0), "slot 0 contiguous from 0");
    CHECK(pool.slot_pages(0).size() == 3, "slot 0 has 3 pages");
    CHECK(pool.used_pages() == 3 && pool.free_pages() == 13, "3 pages used, 13 free");

    // 2. Fork slot 1 from slot 0 at exact 256-aligned boundary (512 tokens = 2 full pages)
    hf::CowPageCopyOp tail{};
    CHECK(pool.fork_slot(0, 1, 512, tail), "fork slot 0 -> 1 at 512");
    CHECK(tail.copy_tokens == 0, "aligned fork needs 0 tail copy");
    CHECK(pool.used_pages() == 3, "aligned fork allocates 0 new pages");
    CHECK(pool.shared_pages() == 2, "2 pages shared between slot 0 and slot 1");
    CHECK(pool.logical_pages_sum() == 5, "3 + 2 = 5 logical pages backed by 3 physical pages");
    CHECK(pool.page_ref_count(0) == 2 && pool.page_ref_count(1) == 2, "refcount == 2 on pages 0,1");
    CHECK(pool.page_ref_count(2) == 1, "refcount == 1 on slot 0 private page 2");
    CHECK(!pool.is_solo_slot0(), "no longer solo slot 0");

    // 3. Fork slot 2 from slot 0 at non-aligned boundary (600 tokens = 2 full + 88 tail)
    CHECK(pool.fork_slot(0, 2, 600, tail), "fork slot 0 -> 2 at 600");
    CHECK(tail.copy_tokens == 88, "partial tail copy == 88 tokens");
    CHECK(tail.src_page == 2 && tail.dst_page == 3, "partial tail copies page 2 -> page 3");
    CHECK(pool.used_pages() == 4, "1 private page allocated for partial tail");
    CHECK(pool.page_ref_count(0) == 3 && pool.page_ref_count(1) == 3, "refcount == 3 on shared pages 0,1");
    CHECK(pool.page_ref_count(2) == 1 && pool.page_ref_count(3) == 1, "private tail pages have refcount == 1");

    // 4. Write-after-fork privatization: if slot 1 appends at tok 300 (inside shared page 1),
    //    ensure_writable_range MUST privatize page 1 with copy_tokens == 300 % 256 == 44!
    CHECK(pool.ensure_writable_range(1, 300, 310, copies), "write into shared page 1 triggers CoW");
    CHECK(copies.size() == 1, "exactly 1 CoW copy op emitted");
    if (copies.size() == 1) {
        CHECK(copies[0].src_page == 1 && copies[0].copy_tokens == 44, "CoW copies leading 44 tokens of page 1");
        CHECK(copies[0].dst_page != 1, "CoW allocates distinct physical page");
    }
    CHECK(pool.page_ref_count(1) == 2, "old shared page 1 refcount decremented 3 -> 2");
    CHECK(pool.page_ref_count(pool.slot_pages(1)[1]) == 1, "slot 1's new page 1 is writable (rc == 1)");

    // 5. Fork slot 3 from slot 0 at 512 (4-way sharing of page 0)
    CHECK(pool.fork_slot(0, 3, 512, tail), "fork slot 0 -> 3 at 512");
    CHECK(pool.page_ref_count(0) == 4, "4-way zero-copy sharing of page 0");

    // 6. OOM strong exception safety: requesting 20 pages (> free_pages) fails cleanly without mutating state
    const int used_before_oom = pool.used_pages();
    const size_t s3_sz_before = pool.slot_pages(3).size();
    CHECK(!pool.ensure_writable_range(3, 512, 512 + 20 * 256, copies), "OOM returns false");
    CHECK(pool.used_pages() == used_before_oom, "OOM leaves used_pages unchanged");
    CHECK(pool.slot_pages(3).size() == s3_sz_before, "OOM leaves slot_pages unchanged");

    // 7. Contiguous allocation on fragmented pool
    pool.release_slot(1);
    int base_p = -1;
    CHECK(pool.try_alloc_contiguous_pages(1, 4, base_p), "try_alloc_contiguous_pages(4) succeeds");
    CHECK(base_p >= 0 && pool.contiguous_base_page(1, 4) == base_p, "contiguous_base_page matches");

    // 8. Releasing all slots leaves 0 leaks and restores canonical ascending free list [0, 1, 2, ...]
    pool.release_slot(0);
    pool.release_slot(1);
    pool.release_slot(2);
    pool.release_slot(3);
    CHECK(pool.used_pages() == 0 && pool.free_pages() == 16 && pool.shared_pages() == 0,
          "zero page leaks after releasing all slots");
    CHECK(pool.sync_contiguous_slot0(768), "sync_contiguous_slot0 after drain");
    CHECK(pool.is_slot_contiguous_from_zero(0) && pool.slot_pages(0).size() == 3,
          "canonical [0, 1, 2] restored after full drain");

    std::fprintf(stderr, "[CoW-CPU] CowPagePool invariant checks complete (fails=%d)\n", g_fails);
}

int main() {
    test_cpu_cow_page_pool();
    const int gpu_fails = hf::test_qsa_paged_cow_gpu_parity();
    g_fails += gpu_fails;
    if (g_fails == 0) {
        std::fprintf(stderr, "PASS: test_paged_cow_batch (CPU CowPagePool + GPU dense/sparse CoW parity)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_paged_cow_batch (%d failures)\n", g_fails);
    return 1;
}
