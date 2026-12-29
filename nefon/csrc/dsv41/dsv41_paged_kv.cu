#include "dsv41_paged_kv.hpp"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hf {
namespace dsv41 {

// ============================================================================
// Dsv41PagedKvPool
// ============================================================================

void Dsv41PagedKvPool::init(int dev, int pages) {
    release();
    if (pages <= 0) return;
    device_id = dev;
    num_pages = pages;
    HF_CUDA_CHECK(cudaSetDevice(dev));
    const size_t total_pos = static_cast<size_t>(pages) * kPageSize;
    const size_t total_q64 = static_cast<size_t>(pages) * kQuestBlocksPerPage;
    HF_CUDA_CHECK(cudaMalloc(&ckv_codes,   total_pos * kDsv41CkvCodeBytes));
    HF_CUDA_CHECK(cudaMalloc(&ckv_scales,  total_pos * kDsv41CkvScaleBytes));
    HF_CUDA_CHECK(cudaMalloc(&ik_codes,    total_pos * kDsv41IkCodeBytes));
    HF_CUDA_CHECK(cudaMalloc(&ik_scales,   total_pos * kDsv41IkScaleBytes));
    HF_CUDA_CHECK(cudaMalloc(&ik_bmin,     total_q64 * kIndexHeadDim * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&ik_bmax,     total_q64 * kIndexHeadDim * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&ik_b256_min, static_cast<size_t>(pages) * kIndexHeadDim * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&ik_b256_max, static_cast<size_t>(pages) * kIndexHeadDim * sizeof(half)));
}

void Dsv41PagedKvPool::release() {
    if (num_pages <= 0 && !ckv_codes) return;
    cudaSetDevice(device_id);
    if (ckv_codes)   { cudaFree(ckv_codes);   ckv_codes = nullptr; }
    if (ckv_scales)  { cudaFree(ckv_scales);  ckv_scales = nullptr; }
    if (ik_codes)    { cudaFree(ik_codes);    ik_codes = nullptr; }
    if (ik_scales)   { cudaFree(ik_scales);   ik_scales = nullptr; }
    if (ik_bmin)     { cudaFree(ik_bmin);     ik_bmin = nullptr; }
    if (ik_bmax)     { cudaFree(ik_bmax);     ik_bmax = nullptr; }
    if (ik_b256_min) { cudaFree(ik_b256_min); ik_b256_min = nullptr; }
    if (ik_b256_max) { cudaFree(ik_b256_max); ik_b256_max = nullptr; }
    num_pages = 0;
}

void Dsv41PagedKvPool::copy_page_partial_d2d(int dst_page, int src_page, int n_entries, cudaStream_t s) const {
    if (n_entries <= 0 || dst_page == src_page) return;
    const int n = std::min(n_entries, kPageSize);
    const size_t d0 = static_cast<size_t>(dst_page) * kPageSize;
    const size_t s0 = static_cast<size_t>(src_page) * kPageSize;
    HF_CUDA_CHECK(cudaMemcpyAsync(ckv_codes  + d0 * kDsv41CkvCodeBytes,  ckv_codes  + s0 * kDsv41CkvCodeBytes,  static_cast<size_t>(n) * kDsv41CkvCodeBytes,  cudaMemcpyDeviceToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ckv_scales + d0 * kDsv41CkvScaleBytes, ckv_scales + s0 * kDsv41CkvScaleBytes, static_cast<size_t>(n) * kDsv41CkvScaleBytes, cudaMemcpyDeviceToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ik_codes   + d0 * kDsv41IkCodeBytes,   ik_codes   + s0 * kDsv41IkCodeBytes,   static_cast<size_t>(n) * kDsv41IkCodeBytes,   cudaMemcpyDeviceToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ik_scales  + d0 * kDsv41IkScaleBytes,  ik_scales  + s0 * kDsv41IkScaleBytes,  static_cast<size_t>(n) * kDsv41IkScaleBytes,  cudaMemcpyDeviceToDevice, s));
    const int nb64 = (n + 63) / 64;
    if (ik_bmin && ik_bmax && nb64 > 0) {
        const size_t bd = static_cast<size_t>(dst_page) * kQuestBlocksPerPage * kIndexHeadDim;
        const size_t bs = static_cast<size_t>(src_page) * kQuestBlocksPerPage * kIndexHeadDim;
        const size_t bytes64 = static_cast<size_t>(nb64) * kIndexHeadDim * sizeof(half);
        HF_CUDA_CHECK(cudaMemcpyAsync(ik_bmin + bd, ik_bmin + bs, bytes64, cudaMemcpyDeviceToDevice, s));
        HF_CUDA_CHECK(cudaMemcpyAsync(ik_bmax + bd, ik_bmax + bs, bytes64, cudaMemcpyDeviceToDevice, s));
    }
    if (ik_b256_min && ik_b256_max) {
        const size_t sd = static_cast<size_t>(dst_page) * kIndexHeadDim;
        const size_t ss = static_cast<size_t>(src_page) * kIndexHeadDim;
        const size_t bytes256 = static_cast<size_t>(kIndexHeadDim) * sizeof(half);
        HF_CUDA_CHECK(cudaMemcpyAsync(ik_b256_min + sd, ik_b256_min + ss, bytes256, cudaMemcpyDeviceToDevice, s));
        HF_CUDA_CHECK(cudaMemcpyAsync(ik_b256_max + sd, ik_b256_max + ss, bytes256, cudaMemcpyDeviceToDevice, s));
    }
}

void Dsv41PagedKvPool::copy_page_to_host(
    int page, int n_entries,
    uint8_t* h_ckv_c, uint8_t* h_ckv_s,
    uint8_t* h_ik_c, uint8_t* h_ik_s,
    cudaStream_t s
) const {
    if (n_entries <= 0) return;
    const int n = std::min(n_entries, kPageSize);
    const size_t p0 = static_cast<size_t>(page) * kPageSize;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ckv_c, ckv_codes  + p0 * kDsv41CkvCodeBytes,  static_cast<size_t>(n) * kDsv41CkvCodeBytes,  cudaMemcpyDeviceToHost, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ckv_s, ckv_scales + p0 * kDsv41CkvScaleBytes, static_cast<size_t>(n) * kDsv41CkvScaleBytes, cudaMemcpyDeviceToHost, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ik_c,  ik_codes   + p0 * kDsv41IkCodeBytes,   static_cast<size_t>(n) * kDsv41IkCodeBytes,   cudaMemcpyDeviceToHost, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ik_s,  ik_scales  + p0 * kDsv41IkScaleBytes,  static_cast<size_t>(n) * kDsv41IkScaleBytes,  cudaMemcpyDeviceToHost, s));
}

void Dsv41PagedKvPool::copy_page_from_host(
    int page, int n_entries,
    const uint8_t* h_ckv_c, const uint8_t* h_ckv_s,
    const uint8_t* h_ik_c, const uint8_t* h_ik_s,
    cudaStream_t s
) const {
    if (n_entries <= 0) return;
    const int n = std::min(n_entries, kPageSize);
    const size_t p0 = static_cast<size_t>(page) * kPageSize;
    HF_CUDA_CHECK(cudaMemcpyAsync(ckv_codes  + p0 * kDsv41CkvCodeBytes,  h_ckv_c, static_cast<size_t>(n) * kDsv41CkvCodeBytes,  cudaMemcpyHostToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ckv_scales + p0 * kDsv41CkvScaleBytes, h_ckv_s, static_cast<size_t>(n) * kDsv41CkvScaleBytes, cudaMemcpyHostToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ik_codes   + p0 * kDsv41IkCodeBytes,   h_ik_c,  static_cast<size_t>(n) * kDsv41IkCodeBytes,   cudaMemcpyHostToDevice, s));
    HF_CUDA_CHECK(cudaMemcpyAsync(ik_scales  + p0 * kDsv41IkScaleBytes,  h_ik_s,  static_cast<size_t>(n) * kDsv41IkScaleBytes,  cudaMemcpyHostToDevice, s));
}

// ============================================================================
// Dsv41RadixPageManager
// ============================================================================

namespace {
inline void mix64(uint64_t x, uint64_t& h_lo, uint64_t& h_hi) {
    h_lo ^= x;
    h_lo *= 0x100000001B3ULL;
    h_hi ^= (x ^ (x >> 33)) * 0xFF51AFD7ED558CCDULL;
    h_hi *= 0x9E3779B97F4A7C15ULL;
}
} // namespace

void Dsv41RadixPageManager::init(int num_pages, int max_pinned_roots) {
    num_pages_ = std::max(0, num_pages);
    max_pinned_roots_ = std::max(0, max_pinned_roots);
    reset();
}

void Dsv41RadixPageManager::reset() {
    clock_ = 0;
    meta_.assign(static_cast<size_t>(num_pages_), PageMeta{});
    free_pages_.clear();
    free_pages_.reserve(static_cast<size_t>(num_pages_));
    for (int32_t p = num_pages_ - 1; p >= 0; --p) {
        free_pages_.push_back(p);
    }
    radix_map_.clear();
    pinned_root_chains_.clear();
}

void Dsv41RadixPageManager::compute_block_hash(
    int src_idx, int32_t parent_page,
    const int32_t* tokens, int tok_start, int tok_end,
    const std::vector<PagedImgSpan>& img_spans,
    uint64_t& out_lo, uint64_t& out_hi,
    uint64_t mode_salt
) {
    uint64_t h_lo = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(src_idx) * 0x9E3779B97F4A7C15ULL;
    uint64_t h_hi = 0x84222325CBF29CE4ULL ^ static_cast<uint64_t>(static_cast<uint32_t>(parent_page + 2)) * 0xBF58476D1CE4E5B9ULL;
    if (mode_salt != 0) mix64(mode_salt, h_lo, h_hi);
    mix64(static_cast<uint64_t>(tok_start) | (static_cast<uint64_t>(tok_end) << 32), h_lo, h_hi);

    int i = tok_start;
    while (i + 1 < tok_end) {
        const uint64_t pair = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1])) << 32);
        mix64(pair, h_lo, h_hi);
        i += 2;
    }
    if (i < tok_end) {
        mix64(static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) ^ 0xA5A5A5A500000000ULL, h_lo, h_hi);
    }
    // Mix any multimodal override spans overlapping [tok_start, tok_end)
    for (const auto& sp : img_spans) {
        const int sp_end = sp.start + sp.len;
        if (sp_end <= tok_start) continue;
        if (sp.start >= tok_end) break;
        mix64(0x494D475350414E01ULL, h_lo, h_hi);
        mix64(static_cast<uint64_t>(sp.start) | (static_cast<uint64_t>(sp.len) << 32), h_lo, h_hi);
        mix64(sp.hash_lo, h_lo, h_hi);
        mix64(sp.hash_hi, h_lo, h_hi);
    }
    out_lo = h_lo;
    out_hi = h_hi;
}

void Dsv41RadixPageManager::touch_chain(int32_t page) {
    const uint64_t t = ++clock_;
    int32_t cur = page;
    int guard = 0;
    while (cur >= 0 && cur < num_pages_ && guard++ < num_pages_) {
        meta_[cur].lru_clock = t;
        if (!meta_[cur].in_radix) break;
        cur = meta_[cur].key.parent_page;
    }
}

int32_t Dsv41RadixPageManager::evict_one_radix_leaf() {
    int32_t best = -1;
    uint64_t best_clk = UINT64_MAX;
    for (int32_t p = 0; p < num_pages_; ++p) {
        const auto& m = meta_[p];
        if (m.in_radix && m.refcount == 0 && m.child_count == 0 && m.pin_count == 0) {
            if (m.lru_clock < best_clk) {
                best_clk = m.lru_clock;
                best = p;
            }
        }
    }
    if (best < 0) return -1;
    auto& m = meta_[best];
    radix_map_.erase(m.key);
    if (m.key.parent_page >= 0 && m.key.parent_page < num_pages_) {
        meta_[m.key.parent_page].child_count = std::max(0, meta_[m.key.parent_page].child_count - 1);
    }
    m = PageMeta{};
    return best;
}

int32_t Dsv41RadixPageManager::alloc_page() {
    int32_t p = -1;
    if (!free_pages_.empty()) {
        p = free_pages_.back();
        free_pages_.pop_back();
    } else {
        p = evict_one_radix_leaf();
    }
    if (p < 0) return -1;
    meta_[p] = PageMeta{};
    meta_[p].refcount = 1;
    meta_[p].lru_clock = ++clock_;
    return p;
}

void Dsv41RadixPageManager::retain_page(int32_t page) {
    if (page < 0 || page >= num_pages_) return;
    ++meta_[page].refcount;
    meta_[page].lru_clock = ++clock_;
}

void Dsv41RadixPageManager::release_page(int32_t page) {
    if (page < 0 || page >= num_pages_) return;
    auto& m = meta_[page];
    if (m.refcount > 0) --m.refcount;
    if (m.refcount == 0 && !m.in_radix && m.pin_count == 0) {
        m = PageMeta{};
        free_pages_.push_back(page);
    }
}

void Dsv41RadixPageManager::release_pages(std::vector<int32_t>& pages) {
    for (int32_t p : pages) release_page(p);
    pages.clear();
}

bool Dsv41RadixPageManager::ensure_writable(
    std::vector<int32_t>& slot_pages,
    int old_clen, int new_clen,
    std::vector<PagedCowCopy>& cow_copies_out
) {
    if (new_clen <= old_clen) return true;
    const int need_pages = (new_clen + kPageSize - 1) / kPageSize;
    // 1. Copy-on-Write split if appending into an existing shared/published partial tail page
    if (old_clen > 0 && (old_clen & (kPageSize - 1)) != 0) {
        const int tail_idx = old_clen >> Dsv41PagedKvPool::kPageShift;
        if (tail_idx < static_cast<int>(slot_pages.size())) {
            const int32_t p_old = slot_pages[tail_idx];
            const auto& m = meta_[p_old];
            if (m.refcount > 1 || m.in_radix || m.pin_count > 0) {
                const int32_t p_new = alloc_page();
                if (p_new < 0) return false;
                release_page(p_old);
                slot_pages[tail_idx] = p_new;
                cow_copies_out.push_back({p_old, p_new, old_clen & (kPageSize - 1)});
            }
        }
    }
    // 2. Allocate new physical pages for the growth range
    while (static_cast<int>(slot_pages.size()) < need_pages) {
        const int32_t p = alloc_page();
        if (p < 0) return false;
        slot_pages.push_back(p);
    }
    return true;
}

void Dsv41RadixPageManager::truncate_pages(std::vector<int32_t>& slot_pages, int new_clen) {
    const int keep_pages = (new_clen <= 0) ? 0 : ((new_clen + kPageSize - 1) / kPageSize);
    while (static_cast<int>(slot_pages.size()) > keep_pages) {
        release_page(slot_pages.back());
        slot_pages.pop_back();
    }
}

void Dsv41RadixPageManager::fork_pages(const std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages) {
    if (&src_pages == &dst_pages) return;
    release_pages(dst_pages);
    dst_pages = src_pages;
    for (int32_t p : dst_pages) retain_page(p);
}

bool Dsv41RadixPageManager::publish_full_pages(
    int src_idx,
    std::vector<int32_t>& slot_pages,
    int clen,
    const int32_t* tokens, int n_tokens, int ratio,
    const std::vector<PagedImgSpan>& img_spans,
    bool pin_root,
    uint64_t mode_salt
) {
    if (ratio <= 0 || clen < kPageSize) return false;
    const int full_pages = std::min(clen / kPageSize, static_cast<int>(slot_pages.size()));
    const int block_toks = kPageSize * ratio;
    bool mutated = false;
    int32_t parent = -1;
    std::vector<int32_t> chain;
    chain.reserve(static_cast<size_t>(full_pages));
    uint64_t last_lo = 0, last_hi = 0;

    for (int b = 0; b < full_pages; ++b) {
        const int tok_start = b * block_toks;
        const int tok_end = tok_start + block_toks;
        if (tok_end > n_tokens) break;
        uint64_t h_lo = 0, h_hi = 0;
        compute_block_hash(src_idx, parent, tokens, tok_start, tok_end, img_spans, h_lo, h_hi, mode_salt);
        RadixKey key{src_idx, parent, h_lo, h_hi};
        auto it = radix_map_.find(key);
        int32_t p = slot_pages[b];
        if (it != radix_map_.end()) {
            const int32_t existing = it->second;
            if (existing != p) {
                retain_page(existing);
                release_page(p);
                slot_pages[b] = existing;
                p = existing;
                mutated = true;
            }
            meta_[p].lru_clock = ++clock_;
        } else if (!meta_[p].in_radix) {
            meta_[p].in_radix = true;
            meta_[p].key = key;
            meta_[p].lru_clock = ++clock_;
            radix_map_[key] = p;
            if (parent >= 0 && parent < num_pages_) ++meta_[parent].child_count;
        } else if (!(meta_[p].key == key)) {
            // Page was published under a different key; stop chain publication here.
            break;
        }
        parent = p;
        last_lo = h_lo;
        last_hi = h_hi;
        chain.push_back(p);
    }

    if (pin_root && !chain.empty() && max_pinned_roots_ > 0) {
        // Check if this exact (src_idx, leaf hash) is already pinned
        bool already = false;
        for (const auto& pr : pinned_root_chains_) {
            if (pr.src_idx == src_idx && pr.hash_lo == last_lo && pr.hash_hi == last_hi &&
                pr.pages.size() == chain.size()) {
                already = true;
                break;
            }
        }
        // Limit pinned roots per-total-preset (max_pinned_roots_ * kNumKvSrc chains)
        const size_t max_chains = static_cast<size_t>(max_pinned_roots_) * kNumKvSrc;
        if (!already && pinned_root_chains_.size() < max_chains) {
            for (int32_t p : chain) ++meta_[p].pin_count;
            pinned_root_chains_.push_back(PinnedRoot{last_lo, last_hi, src_idx, std::move(chain)});
        }
    }
    return mutated;
}

int32_t Dsv41RadixPageManager::lookup_radix_page(int src_idx, int32_t parent_page, uint64_t hash_lo, uint64_t hash_hi) {
    RadixKey key{src_idx, parent_page, hash_lo, hash_hi};
    auto it = radix_map_.find(key);
    if (it == radix_map_.end()) return -1;
    const int32_t p = it->second;
    meta_[p].lru_clock = ++clock_;
    return p;
}

int Dsv41RadixPageManager::match_radix_prefix(
    const int32_t* tokens, int n_tokens,
    const std::vector<PagedImgSpan>& img_spans,
    const int ratios[kNumKvSrc],
    std::vector<int32_t> out_pages[kNumKvSrc],
    uint64_t mode_salt
) {
    for (int s = 0; s < kNumKvSrc; ++s) out_pages[s].clear();
    int max_ratio = 1;
    for (int s = 0; s < kNumKvSrc; ++s) max_ratio = std::max(max_ratio, ratios[s]);
    const int step_toks = kPageSize * max_ratio;
    int32_t parent[kNumKvSrc] = {-1, -1, -1, -1};
    int matched_toks = 0;

    for (int t0 = 0; t0 + step_toks <= n_tokens; t0 += step_toks) {
        int32_t found[kNumKvSrc][4] = {};
        int found_cnt[kNumKvSrc] = {};
        bool all_ok = true;
        for (int s = 0; s < kNumKvSrc && all_ok; ++s) {
            const int r = std::max(1, ratios[s]);
            const int sub_pages = max_ratio / r; // 1 or 2
            const int blk_toks = kPageSize * r;
            int32_t cur_p = parent[s];
            for (int sp = 0; sp < sub_pages; ++sp) {
                uint64_t lo = 0, hi = 0;
                compute_block_hash(s, cur_p, tokens, t0 + sp * blk_toks, t0 + (sp + 1) * blk_toks, img_spans, lo, hi, mode_salt);
                const int32_t hit = lookup_radix_page(s, cur_p, lo, hi);
                if (hit < 0) { all_ok = false; break; }
                found[s][found_cnt[s]++] = hit;
                cur_p = hit;
            }
        }
        if (!all_ok) break;
        for (int s = 0; s < kNumKvSrc; ++s) {
            for (int k = 0; k < found_cnt[s]; ++k) {
                const int32_t p = found[s][k];
                retain_page(p);
                out_pages[s].push_back(p);
                parent[s] = p;
            }
        }
        matched_toks += step_toks;
    }
    return matched_toks;
}

int Dsv41RadixPageManager::live_ref_count() const {
    int c = 0;
    for (const auto& m : meta_) if (m.refcount > 0) ++c;
    return c;
}

int Dsv41RadixPageManager::pinned_page_count() const {
    int c = 0;
    for (const auto& m : meta_) if (m.pin_count > 0) ++c;
    return c;
}

} // namespace dsv41
} // namespace hf
