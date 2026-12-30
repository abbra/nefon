#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace hf {

// Runtime opt-out switch for Issue #35 Copy-on-Write refcounted 256-token Paged QSA KV.
// Default ON for multi-slot continuous batching; set NEFON_COW_PAGED_KV=0 to revert to
// static contiguous `slot * slot_kv_cap` KV slices.
inline bool cow_paged_kv_env_enabled() {
    const char* s = std::getenv("NEFON_COW_PAGED_KV");
    if (!s || !*s) return true;
    return std::atoi(s) != 0;
}

struct CowPageCopyOp {
    int32_t src_page    = -1;
    int32_t dst_page    = -1;
    int32_t copy_tokens = 0; // number of leading tokens [0..copy_tokens) to copy D2D (0..256)
};

// ============================================================================
// Refcounted 256-Token Physical Page Allocator for QSA KV Copy-on-Write Batching
//   - Page size = 256 tokens (= 64 QSA 4-tok indexer blocks = 2 KVarN 128-tok tiles)
//   - Pure CPU bookkeeping (zero CUDA dependency -> standalone CPU + GPU unit-testable)
//   - Free-list starts with page 0 on top so an uncontested slot 0 receives strictly
//     contiguous pages [0, 1, 2, ...] (100% compatible with PrefixRing & solo forward).
// ============================================================================
class CowPagePool {
public:
    static constexpr int PAGE_SIZE = 256;
    static constexpr int MAX_SLOTS = 8;

    void init(int total_pages, int max_slots) {
        total_pages_ = std::max(0, total_pages);
        max_slots_   = std::clamp(max_slots, 1, MAX_SLOTS);
        reset_all();
    }

    void reset_all() {
        ref_count_.assign(static_cast<size_t>(total_pages_), 0);
        free_list_.clear();
        free_list_.reserve(static_cast<size_t>(total_pages_));
        // Push descending so pop_back() yields 0, 1, 2, ... for contiguous uncontested slot 0.
        for (int32_t p = total_pages_ - 1; p >= 0; --p) {
            free_list_.push_back(p);
        }
        for (int s = 0; s < MAX_SLOTS; ++s) {
            slot_pages_[s].clear();
        }
    }

    int total_pages() const { return total_pages_; }
    int max_slots()   const { return max_slots_; }
    int free_pages()  const { return static_cast<int>(free_list_.size()); }
    int used_pages()  const { return total_pages_ - free_pages(); }

    int shared_pages() const {
        int n = 0;
        for (int32_t rc : ref_count_) {
            if (rc > 1) ++n;
        }
        return n;
    }

    int logical_pages_sum() const {
        int sum = 0;
        for (int s = 0; s < max_slots_; ++s) {
            sum += static_cast<int>(slot_pages_[s].size());
        }
        return sum;
    }

    const std::vector<int32_t>& slot_pages(int slot) const {
        return slot_pages_[slot];
    }

    int32_t page_ref_count(int32_t phys_page) const {
        if (phys_page < 0 || phys_page >= total_pages_) return 0;
        return ref_count_[static_cast<size_t>(phys_page)];
    }

    bool is_slot_contiguous_from_zero(int slot) const {
        if (slot < 0 || slot >= max_slots_) return false;
        const auto& sp = slot_pages_[slot];
        for (size_t i = 0; i < sp.size(); ++i) {
            if (sp[i] != static_cast<int32_t>(i)) return false;
        }
        return true;
    }

    // True if slot 0 has no shared pages with any other slot and no other slot holds pages.
    bool is_solo_slot0() const {
        for (int s = 1; s < max_slots_; ++s) {
            if (!slot_pages_[s].empty()) return false;
        }
        return true;
    }

    // If the first `n_pages` of `slot` form a strictly contiguous physical run
    // [base, base+1, ..., base+n_pages-1], returns `base`; otherwise returns -1.
    int contiguous_base_page(int slot, int n_pages) const {
        if (slot < 0 || slot >= max_slots_ || n_pages <= 0) return -1;
        const auto& sp = slot_pages_[slot];
        if (static_cast<int>(sp.size()) < n_pages) return -1;
        const int base = sp[0];
        if (base < 0) return -1;
        for (int i = 1; i < n_pages; ++i) {
            if (sp[static_cast<size_t>(i)] != base + i) return -1;
        }
        return base;
    }

    // Try to allocate a contiguous physical run of `n_pages` free pages for `slot`
    // (after releasing any existing pages held by `slot`). Used for contiguous PrefixRing restore.
    bool try_alloc_contiguous_pages(int slot, int n_pages, int& out_base_page) {
        out_base_page = -1;
        if (slot < 0 || slot >= max_slots_ || n_pages <= 0) return false;
        release_slot(slot);
        if (n_pages > free_pages()) return false;
        int run = 0;
        int start = -1;
        for (int p = 0; p < total_pages_; ++p) {
            if (ref_count_[static_cast<size_t>(p)] == 0) {
                if (run == 0) start = p;
                if (++run == n_pages) break;
            } else {
                run = 0;
                start = -1;
            }
        }
        if (run < n_pages || start < 0) return false;
        // Remove [start, start + n_pages) from free_list_ and claim them for `slot`.
        auto& sp = slot_pages_[slot];
        sp.resize(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i) {
            const int32_t phys = start + i;
            ref_count_[static_cast<size_t>(phys)] = 1;
            sp[static_cast<size_t>(i)] = phys;
        }
        free_list_.erase(
            std::remove_if(free_list_.begin(), free_list_.end(),
                           [start, n_pages](int32_t p) { return p >= start && p < start + n_pages; }),
            free_list_.end());
        out_base_page = start;
        return true;
    }

    void release_slot(int slot) {
        if (slot < 0 || slot >= max_slots_) return;
        auto& sp = slot_pages_[slot];
        for (int32_t phys : sp) {
            if (phys >= 0 && phys < total_pages_) {
                int32_t& rc = ref_count_[static_cast<size_t>(phys)];
                if (rc > 0 && --rc == 0) {
                    free_list_.push_back(phys);
                }
            }
        }
        sp.clear();
        // When all slots are idle, restore canonical ascending free_list_ order so the next
        // solo slot-0 request receives contiguous pages [0, 1, 2, ...].
        if (used_pages() == 0) {
            free_list_.clear();
            for (int32_t p = total_pages_ - 1; p >= 0; --p) {
                free_list_.push_back(p);
            }
        }
    }

    // Synchronize slot 0's page table to contiguous [0 .. ceil(n_tokens/256)-1] after solo
    // contiguous prefill/restore (only valid when no other slot holds overlapping pages).
    bool sync_contiguous_slot0(int n_tokens) {
        if (total_pages_ <= 0) return false;
        const int need_pages = (n_tokens + PAGE_SIZE - 1) / PAGE_SIZE;
        if (need_pages > total_pages_) return false;
        if (!is_solo_slot0()) return false;
        reset_all();
        slot_pages_[0].resize(static_cast<size_t>(need_pages));
        for (int p = 0; p < need_pages; ++p) {
            int32_t phys = alloc_page_locked();
            slot_pages_[0][static_cast<size_t>(p)] = phys; // guaranteed == p
        }
        return true;
    }

    // Ensure logical token range [tok_start, tok_end) is backed by writable (ref_count == 1)
    // physical pages for `slot`. Emits CoW partial-page copy ops whenever a shared page
    // (ref_count > 1) must be privatized before writing at offset (tok_start & 255).
    bool ensure_writable_range(int slot, int tok_start, int tok_end, std::vector<CowPageCopyOp>& out_copies) {
        out_copies.clear();
        if (slot < 0 || slot >= max_slots_ || tok_end < tok_start || tok_start < 0) return false;
        if (tok_end == tok_start) return true;

        const int lp_start = tok_start / PAGE_SIZE;
        const int lp_end   = (tok_end + PAGE_SIZE - 1) / PAGE_SIZE;
        auto& sp = slot_pages_[slot];

        // Count pages needed up front so failure leaves state unmodified (strong exception safety).
        int pages_needed = 0;
        if (lp_end > static_cast<int>(sp.size())) {
            pages_needed += lp_end - static_cast<int>(sp.size());
        }
        const int check_hi = std::min(lp_end, static_cast<int>(sp.size()));
        for (int lp = lp_start; lp < check_hi; ++lp) {
            const int32_t phys = sp[static_cast<size_t>(lp)];
            if (phys < 0 || ref_count_[static_cast<size_t>(phys)] > 1) {
                ++pages_needed;
            }
        }
        if (pages_needed > free_pages()) return false;

        // Extend missing pages up to lp_end
        while (static_cast<int>(sp.size()) < lp_end) {
            sp.push_back(alloc_page_locked());
        }

        // Privatize any shared pages overlapped by [tok_start, tok_end)
        for (int lp = lp_start; lp < lp_end; ++lp) {
            const int32_t old_phys = sp[static_cast<size_t>(lp)];
            if (ref_count_[static_cast<size_t>(old_phys)] > 1) {
                const int32_t new_phys = alloc_page_locked();
                --ref_count_[static_cast<size_t>(old_phys)];
                sp[static_cast<size_t>(lp)] = new_phys;
                // Only the leading partial page (lp == lp_start && tok_start % 256 != 0)
                // needs its existing [0 .. tok_start % 256) prefix copied before appending!
                const int lead_toks = (lp == lp_start) ? (tok_start & (PAGE_SIZE - 1)) : 0;
                if (lead_toks > 0) {
                    out_copies.push_back(CowPageCopyOp{old_phys, new_phys, lead_toks});
                }
            }
        }
        return true;
    }

    // Fork `child` from `parent` sharing the first `shared_tokens` tokens:
    //   - Full 256-token pages [0 .. shared_tokens/256 - 1] are shared ZERO-COPY (++ref_count)
    //   - Any partial tail page (shared_tokens % 256 != 0) allocates 1 private page for `child`
    //     and returns the exact `out_tail_copy` op to D2D-copy [0 .. tail_rem) tokens!
    bool fork_slot(int parent, int child, int shared_tokens, CowPageCopyOp& out_tail_copy) {
        out_tail_copy = CowPageCopyOp{};
        if (parent < 0 || parent >= max_slots_ || child < 0 || child >= max_slots_ || parent == child) {
            return false;
        }
        if (shared_tokens < 0) return false;
        const int full_pages = shared_tokens / PAGE_SIZE;
        const int tail_rem   = shared_tokens & (PAGE_SIZE - 1);
        const int req_parent_pages = full_pages + (tail_rem > 0 ? 1 : 0);
        if (req_parent_pages > static_cast<int>(slot_pages_[parent].size())) return false;

        release_slot(child);
        if (tail_rem > 0 && free_pages() < 1) return false;

        auto& cp = slot_pages_[child];
        const auto& pp = slot_pages_[parent];
        cp.reserve(static_cast<size_t>(req_parent_pages));
        for (int lp = 0; lp < full_pages; ++lp) {
            const int32_t phys = pp[static_cast<size_t>(lp)];
            ++ref_count_[static_cast<size_t>(phys)];
            cp.push_back(phys);
        }
        if (tail_rem > 0) {
            const int32_t src_p = pp[static_cast<size_t>(full_pages)];
            const int32_t dst_p = alloc_page_locked();
            cp.push_back(dst_p);
            out_tail_copy = CowPageCopyOp{src_p, dst_p, tail_rem};
        }
        return true;
    }

private:
    int32_t alloc_page_locked() {
        const int32_t p = free_list_.back();
        free_list_.pop_back();
        ref_count_[static_cast<size_t>(p)] = 1;
        return p;
    }

    int total_pages_ = 0;
    int max_slots_   = 1;
    std::vector<int32_t> ref_count_;
    std::vector<int32_t> free_list_;
    std::vector<int32_t> slot_pages_[MAX_SLOTS];
};

} // namespace hf
