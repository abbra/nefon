#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "dsv41_kernels.cuh"

namespace hf {
namespace dsv41 {

// Lightweight multimodal span descriptor for Radix block-hash collision safety.
struct PagedImgSpan {
    int start = 0;
    int len = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
};

struct PagedCowCopy {
    int src_page = -1;
    int dst_page = -1;
    int n_entries = 0; // number of valid compressed positions [1..255] to copy
};

// ============================================================================
// GPU-side unified FP4 KV + Quest page pool (1 per TP rank).
// Every physical page holds kPageSize = 256 compressed positions for one KV source layer:
//   ckv_codes:   256 * 256 B = 64 KiB
//   ckv_scales:  256 *  32 B =  8 KiB
//   ik_codes:    256 *  64 B = 16 KiB
//   ik_scales:   256 *   4 B =  1 KiB
//   ik_bmin:       4 * 256 B =  1 KiB  (4 Quest 64-pos blocks / page)
//   ik_bmax:       4 * 256 B =  1 KiB
//   ik_b256_min:   1 * 256 B = 256 B   (1 Quest 256-pos super-block / page)
//   ik_b256_max:   1 * 256 B = 256 B
// Total = 93,696 bytes (91.5 KiB) per page -> 4,096 pages = 366.0 MiB / GPU!
// ============================================================================
struct Dsv41PagedKvPool {
    static constexpr int kPageSize = 256;
    static constexpr int kPageShift = 8;
    static constexpr int kPageMask = 255;
    static constexpr int kQuestBlocksPerPage = 4; // 256 / 64
    static constexpr int kIndexHeadDim = 128;

    static constexpr size_t kBytesPerPage =
        static_cast<size_t>(kPageSize) * (kDsv41CkvCodeBytes + kDsv41CkvScaleBytes +
                                          kDsv41IkCodeBytes + kDsv41IkScaleBytes) +
        static_cast<size_t>(kQuestBlocksPerPage) * 2 * kIndexHeadDim * sizeof(half) +
        2 * kIndexHeadDim * sizeof(half);

    int device_id = 0;
    int num_pages = 0;

    uint8_t* ckv_codes = nullptr;   // [num_pages * 256, 256]
    uint8_t* ckv_scales = nullptr;  // [num_pages * 256, 32]
    uint8_t* ik_codes = nullptr;    // [num_pages * 256, 64]
    uint8_t* ik_scales = nullptr;   // [num_pages * 256, 4]
    half*    ik_bmin = nullptr;     // [num_pages * 4, 128]
    half*    ik_bmax = nullptr;     // [num_pages * 4, 128]
    half*    ik_b256_min = nullptr; // [num_pages, 128]
    half*    ik_b256_max = nullptr; // [num_pages, 128]

    void init(int dev, int pages);
    void release();

    size_t total_vram_bytes() const { return static_cast<size_t>(num_pages) * kBytesPerPage; }

    // Copy [0, n_entries) compressed KV + Quest minmax from src_page to dst_page on this GPU.
    void copy_page_partial_d2d(int dst_page, int src_page, int n_entries, cudaStream_t s) const;

    // Host <-> Device page transfer for prefix_cache_ save/restore.
    void copy_page_to_host(
        int page, int n_entries,
        uint8_t* h_ckv_c, uint8_t* h_ckv_s,
        uint8_t* h_ik_c, uint8_t* h_ik_s,
        cudaStream_t s
    ) const;

    void copy_page_from_host(
        int page, int n_entries,
        const uint8_t* h_ckv_c, const uint8_t* h_ckv_s,
        const uint8_t* h_ik_c, const uint8_t* h_ik_s,
        cudaStream_t s
    ) const;
};

// ============================================================================
// Host-side lockstep page allocator + refcounts + Radix Block-Hash Tree +
// up to 16 VRAM-pinned preset roots (shared identically across all 4 TP ranks).
// ============================================================================
class Dsv41RadixPageManager {
public:
    static constexpr int kPageSize = Dsv41PagedKvPool::kPageSize;
    static constexpr int kNumKvSrc = 4;

    struct RadixKey {
        int src_idx = 0;
        int32_t parent_page = -1;
        uint64_t hash_lo = 0;
        uint64_t hash_hi = 0;
        bool operator==(const RadixKey& o) const {
            return src_idx == o.src_idx && parent_page == o.parent_page &&
                   hash_lo == o.hash_lo && hash_hi == o.hash_hi;
        }
    };

    struct RadixKeyHash {
        size_t operator()(const RadixKey& k) const noexcept {
            uint64_t h = k.hash_lo ^ (k.hash_hi * 0x9E3779B97F4A7C15ULL);
            h ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.parent_page)) << 32) ^
                 static_cast<uint64_t>(k.src_idx * 0xBF58476D1CE4E5B9ULL);
            h ^= h >> 33;
            h *= 0xFF51AFD7ED558CCDULL;
            h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };

    void init(int num_pages, int max_pinned_roots = 16);
    void reset();

    // Compute 128-bit content hash for a full block [tok_start, tok_end) including any overlapping image spans.
    static void compute_block_hash(
        int src_idx, int32_t parent_page,
        const int32_t* tokens, int tok_start, int tok_end,
        const std::vector<PagedImgSpan>& img_spans,
        uint64_t& out_lo, uint64_t& out_hi,
        uint64_t mode_salt = 0
    );

    // Allocate a fresh unreferenced physical page (from free list or LRU Radix leaf eviction). Returns -1 if exhausted.
    int32_t alloc_page();
    void retain_page(int32_t page);
    void release_page(int32_t page);
    void release_pages(std::vector<int32_t>& pages);

    // Ensure slot_pages[0 .. ceil(new_clen/256)) are allocated and the write range [old_clen, new_clen) is private (COW).
    // Returns false only if pool is completely full (all pages live-referenced or pinned).
    bool ensure_writable(
        std::vector<int32_t>& slot_pages,
        int old_clen, int new_clen,
        std::vector<PagedCowCopy>& cow_copies_out
    );

    // Speculative rollback: release any trailing pages starting at or after new_clen.
    void truncate_pages(std::vector<int32_t>& slot_pages, int new_clen);

    // Zero-copy COW fork: release dst_pages and retain all src_pages.
    void fork_pages(const std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages);

    // Publish full 256-comp-position blocks into Radix tree, deduplicating against existing VRAM pages.
    // Returns true if slot_pages was mutated (dedup replaced a page ID -> caller should re-sync d_page_table).
    bool publish_full_pages(
        int src_idx,
        std::vector<int32_t>& slot_pages,
        int clen,
        const int32_t* tokens, int n_tokens, int ratio,
        const std::vector<PagedImgSpan>& img_spans,
        bool pin_root = false,
        uint64_t mode_salt = 0
    );

    // Lookup a single Radix block; if found, updates LRU clock and returns physical page ID (>= 0), else -1.
    int32_t lookup_radix_page(int src_idx, int32_t parent_page, uint64_t hash_lo, uint64_t hash_hi);

    // Match longest full-page prefix simultaneously across all 4 KV sources in the VRAM Radix tree.
    // Populates out_pages[0..3] (with refcount incremented!) and returns matched token count.
    int match_radix_prefix(
        const int32_t* tokens, int n_tokens,
        const std::vector<PagedImgSpan>& img_spans,
        const int ratios[kNumKvSrc],
        std::vector<int32_t> out_pages[kNumKvSrc],
        uint64_t mode_salt = 0
    );

    int capacity() const { return num_pages_; }
    int free_count() const { return static_cast<int>(free_pages_.size()); }
    int live_ref_count() const;
    int radix_cached_count() const { return static_cast<int>(radix_map_.size()); }
    int pinned_page_count() const;
    int pinned_root_count() const { return static_cast<int>(pinned_root_chains_.size()); }
    int max_pinned_roots() const { return max_pinned_roots_; }

private:
    struct PageMeta {
        int refcount = 0;
        int child_count = 0;
        int pin_count = 0; // number of pinned preset roots pinning this page
        uint64_t lru_clock = 0;
        bool in_radix = false;
        RadixKey key;
    };

    int32_t evict_one_radix_leaf();
    void touch_chain(int32_t page);

    int num_pages_ = 0;
    int max_pinned_roots_ = 16;
    uint64_t clock_ = 0;
    std::vector<PageMeta> meta_;
    std::vector<int32_t> free_pages_;
    std::unordered_map<RadixKey, int32_t, RadixKeyHash> radix_map_;
    // Track pinned preset root chains (each chain is a root leaf key -> list of pages pinned)
    struct PinnedRoot {
        uint64_t hash_lo = 0;
        uint64_t hash_hi = 0;
        int src_idx = 0;
        std::vector<int32_t> pages;
    };
    std::vector<PinnedRoot> pinned_root_chains_;
};

} // namespace dsv41
} // namespace hf
