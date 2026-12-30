#include "qwen4exp_moe.cuh"
#include "ggml_quants.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#endif

namespace hf {
namespace qwen4exp {

namespace {

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

static inline void advise_expert_willneed(
    const uint8_t* g, size_t gb, const uint8_t* u, size_t ub, const uint8_t* d, size_t db)
{
    auto adv = [](const uint8_t* p, size_t n) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const uintptr_t al = a & ~uintptr_t(4095);
        (void)madvise(reinterpret_cast<void*>(al), n + size_t(a - al), MADV_WILLNEED);
    };
    adv(g, gb);
    adv(u, ub);
    adv(d, db);
}

static size_t detect_available_ram_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 16ULL << 30;
}

struct MoeM1DescDev {
    void* gate[16];
    void* up[16];
    void* down[16];
    float w[16];
};

struct MoeM1RouteResDev {
    int32_t hit_k;
    int32_t miss_k;
    int32_t hit_slots[16];
    int32_t hit_ids[16];
    int32_t miss_ids[16];
    float   miss_w[16];
};

struct SlotUpdateDev {
    int32_t old_e;
    int32_t new_e;
    int32_t slot;
};

// 1-thread GPU slot resolver for M=1: reads d_expert_to_slot[layer], partitions top-K into
// VRAM hits (populates d_desc[0] directly in VRAM!) and misses (writes 208-byte d_res for D2H).
// Supports opt-in VRAM-aware tail-skipping (`tail_skip_thresh > 0`) right on the GPU!
__global__ void moe_m1_resolve_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ expert_to_slot,
    uint8_t* vram_base,
    size_t packed_bytes, size_t off_gate, size_t off_up, size_t off_down,
    int K, int E, float tail_skip_thresh,
    MoeM1DescDev* __restrict__ hit_desc,
    MoeM1RouteResDev* __restrict__ res)
{
    int hit_k = 0, miss_k = 0;
    int32_t h_slots[16], h_ids[16], m_ids[16];
    float   h_w[16], m_w[16];
    float hit_w_sum = 0.0f, miss_w_sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        const int e = topk_ids[k];
        const float w = topk_w[k];
        const int s = (e >= 0 && e < E) ? expert_to_slot[e] : -1;
        if (s >= 0) {
            h_slots[hit_k] = s;
            h_ids[hit_k]   = e;
            h_w[hit_k]     = w;
            hit_w_sum += w;
            ++hit_k;
        } else if (e >= 0 && e < E) {
            m_ids[miss_k] = e;
            m_w[miss_k]   = w;
            miss_w_sum += w;
            ++miss_k;
        }
    }

    // Opt-in VRAM-aware tail skipping (only when tail_skip_thresh > 0 and >= 4 hits exist!)
    float renorm = 1.0f;
    if (tail_skip_thresh > 0.0f && miss_k > 0 && hit_k >= 4) {
        int kept_m = 0;
        float kept_w_sum = hit_w_sum;
        for (int i = 0; i < miss_k; ++i) {
            if (m_w[i] >= tail_skip_thresh) {
                m_ids[kept_m] = m_ids[i];
                m_w[kept_m]   = m_w[i];
                kept_w_sum += m_w[i];
                ++kept_m;
            }
        }
        if (kept_m < miss_k && kept_w_sum > 1e-6f) {
            renorm = (hit_w_sum + miss_w_sum) / kept_w_sum;
            miss_k = kept_m;
        }
    }

    res->hit_k = hit_k;
    res->miss_k = miss_k;
    for (int i = 0; i < hit_k; ++i) {
        uint8_t* base = vram_base + size_t(h_slots[i]) * packed_bytes;
        hit_desc->gate[i] = base + off_gate;
        hit_desc->up[i]   = base + off_up;
        hit_desc->down[i] = base + off_down;
        hit_desc->w[i]    = h_w[i] * renorm;
        res->hit_slots[i] = h_slots[i];
        res->hit_ids[i]   = h_ids[i];
    }
    for (int i = 0; i < miss_k; ++i) {
        res->miss_ids[i] = m_ids[i];
        res->miss_w[i]   = m_w[i] * renorm;
    }
}

__global__ void moe_add_f32_m1_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int H)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < H) dst[d] += src[d];
}

__global__ void moe_update_slot_map_kernel(
    int32_t* __restrict__ expert_to_slot,
    const SlotUpdateDev* __restrict__ updates,
    int count, int E)
{
    // Serialized in thread 0 so eviction-then-reinsertion ordering matches host exactly!
    if (threadIdx.x != 0) return;
    for (int i = 0; i < count; ++i) {
        const int oe = updates[i].old_e;
        const int ne = updates[i].new_e;
        if (oe >= 0 && oe < E) expert_to_slot[oe] = -1;
        if (ne >= 0 && ne < E) expert_to_slot[ne] = updates[i].slot;
    }
}

static inline void advise_dontneed_inward(const uint8_t* p, size_t n) {
#if !defined(_WIN32)
    // Round start UP and end DOWN to 4 KiB page boundaries so neighboring tensors
    // sharing boundary pages are never evicted from page cache.
    const uintptr_t s = (reinterpret_cast<uintptr_t>(p) + 4095ULL) & ~uintptr_t(4095);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + n) & ~uintptr_t(4095);
    if (e > s) {
        (void)madvise(reinterpret_cast<void*>(s), size_t(e - s), MADV_DONTNEED);
    }
#else
    (void)p; (void)n;
#endif
}

// 1-thread GPU descriptor builder for M=1 InGraphMoeCache dispatch:
// maps hit_list / miss_list VRAM slot indices into MoeM1DescDev pointers using the
// exact 256B-aligned VRAM bank strides (gate_stride, up_stride, down_stride).
// 100% CUDA-Graph capturable, zero CPU sync.
__global__ void moe_ingraph_build_m1_descs_kernel(
    const hf::MoeCacheDispatchList* __restrict__ hit_list,
    const hf::MoeCacheDispatchList* __restrict__ miss_list,
    const uint8_t* __restrict__ bank_gate,
    const uint8_t* __restrict__ bank_up,
    const uint8_t* __restrict__ bank_down,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    MoeM1DescDev* __restrict__ hit_desc,
    MoeM1DescDev* __restrict__ miss_desc,
    MoeM1RouteResDev* __restrict__ res)
{
    if (threadIdx.x != 0) return;
    const int hk = min(hit_list->num_unique, 16);
    const int mk = min(miss_list->num_unique, 16);
    res->hit_k = hk;
    res->miss_k = mk;
    for (int i = 0; i < hk; ++i) {
        const size_t s = size_t(hit_list->slot_id[i]);
        hit_desc->gate[i] = const_cast<uint8_t*>(bank_gate + s * gate_stride);
        hit_desc->up[i]   = const_cast<uint8_t*>(bank_up   + s * up_stride);
        hit_desc->down[i] = const_cast<uint8_t*>(bank_down + s * down_stride);
        float w = 0.0f;
        const int off = hit_list->row_off[i];
        const int cnt = hit_list->row_cnt[i];
        for (int r = 0; r < cnt; ++r) w += hit_list->row_wt[off + r];
        hit_desc->w[i] = w;
    }
    for (int i = 0; i < mk; ++i) {
        const size_t s = size_t(miss_list->slot_id[i]);
        miss_desc->gate[i] = const_cast<uint8_t*>(bank_gate + s * gate_stride);
        miss_desc->up[i]   = const_cast<uint8_t*>(bank_up   + s * up_stride);
        miss_desc->down[i] = const_cast<uint8_t*>(bank_down + s * down_stride);
        float w = 0.0f;
        const int off = miss_list->row_off[i];
        const int cnt = miss_list->row_cnt[i];
        for (int r = 0; r < cnt; ++r) w += miss_list->row_wt[off + r];
        miss_desc->w[i] = w;
    }
}

} // namespace

Qwen4ExpMoePool::~Qwen4ExpMoePool() {
    release();
}

void Qwen4ExpMoePool::start_cpu_pool() {
    if (!cpu_workers_.empty()) return;
    cpu_stop_.store(false, std::memory_order_relaxed);
    cpu_gen_.store(0, std::memory_order_relaxed);
    const int nw = std::max(1, std::min(CPU_MOE_WORKERS, int(std::thread::hardware_concurrency())));
    cpu_workers_.reserve(size_t(nw - 1));
    for (int w = 1; w < nw; ++w) {
        cpu_workers_.emplace_back([this, w, nw]() {
            uint64_t seen = 0;
            while (!cpu_stop_.load(std::memory_order_relaxed)) {
                uint64_t g = cpu_gen_.load(std::memory_order_acquire);
                if (g == seen) {
                    // Brief spin (~150 us) during active decode for <2 us wakeup, then sleep with 0% idle CPU
                    int spins = 0;
                    while ((g = cpu_gen_.load(std::memory_order_acquire)) == seen &&
                           !cpu_stop_.load(std::memory_order_relaxed) && spins < 2000) {
                        ++spins;
                    }
                    if (g == seen) {
                        std::unique_lock<std::mutex> lk(cpu_mtx_);
                        cpu_cv_.wait(lk, [&]() {
                            return cpu_gen_.load(std::memory_order_acquire) != seen ||
                                   cpu_stop_.load(std::memory_order_relaxed);
                        });
                        g = cpu_gen_.load(std::memory_order_acquire);
                    }
                }
                if (cpu_stop_.load(std::memory_order_relaxed)) break;
                seen = g;
                const auto& jb = cpu_job_;
                if (jb.phase == 1) {
                    const int tot = jb.num_experts * jb.FF;
                    const int r0 = (w * tot) / nw;
                    const int r1 = ((w + 1) * tot) / nw;
                    for (int idx = r0; idx < r1; ) {
                        const int e = idx / jb.FF;
                        const int j0 = idx - e * jb.FF;
                        const int j1 = std::min(jb.FF, j0 + (r1 - idx));
                        ggml_q::moe_gate_up_silu_rows_cpu(
                            jb.gate_type, jb.gate_ptrs[e], jb.up_type, jb.up_ptrs[e],
                            h_x_m1_, h_inter_cpu_.data() + size_t(e) * size_t(jb.FF),
                            j0, j1, jb.H);
                        idx += (j1 - j0);
                    }
                } else if (jb.phase == 2) {
                    const int d0 = (w * jb.H) / nw;
                    const int d1 = ((w + 1) * jb.H) / nw;
                    ggml_q::moe_down_accum_rows_cpu(
                        jb.down_type, jb.down_ptrs, jb.weights, h_inter_cpu_.data(),
                        jb.num_experts, h_y_cpu_m1_, d0, d1, jb.FF);
                }
                cpu_done_.fetch_add(1, std::memory_order_release);
            }
        });
    }
}

void Qwen4ExpMoePool::stop_cpu_pool() {
    if (cpu_workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(cpu_mtx_);
        cpu_stop_.store(true, std::memory_order_release);
    }
    cpu_cv_.notify_all();
    for (auto& t : cpu_workers_) {
        if (t.joinable()) t.join();
    }
    cpu_workers_.clear();
}

void Qwen4ExpMoePool::run_cpu_m1_misses(
    const LayerDesc& ld, const int* miss_ids, const float* miss_w, int count)
{
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int nw = int(cpu_workers_.size()) + 1;

    cpu_job_.gate_type = ld.gate_type;
    cpu_job_.up_type   = ld.up_type;
    cpu_job_.down_type = ld.down_type;
    cpu_job_.num_experts = count;
    cpu_job_.H = H;
    cpu_job_.FF = FF;
    for (int i = 0; i < count; ++i) {
        const int e = miss_ids[i];
        cpu_job_.gate_ptrs[i] = ld.mmap_gate + size_t(e) * ld.gate_bytes;
        cpu_job_.up_ptrs[i]   = ld.mmap_up   + size_t(e) * ld.up_bytes;
        cpu_job_.down_ptrs[i] = ld.mmap_down + size_t(e) * ld.down_bytes;
        cpu_job_.weights[i]   = miss_w[i];
    }

    auto dispatch = [&](int phase) {
        cpu_job_.phase = phase;
        cpu_done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(cpu_mtx_);
            cpu_gen_.fetch_add(1, std::memory_order_release);
        }
        cpu_cv_.notify_all();
        // Worker 0 executes inline on calling thread
        if (phase == 1) {
            const int tot = count * FF;
            const int r1 = tot / nw;
            for (int idx = 0; idx < r1; ) {
                const int e = idx / FF;
                const int j0 = idx - e * FF;
                const int j1 = std::min(FF, j0 + (r1 - idx));
                ggml_q::moe_gate_up_silu_rows_cpu(
                    ld.gate_type, cpu_job_.gate_ptrs[e], ld.up_type, cpu_job_.up_ptrs[e],
                    h_x_m1_, h_inter_cpu_.data() + size_t(e) * size_t(FF),
                    j0, j1, H);
                idx += (j1 - j0);
            }
        } else {
            const int d1 = H / nw;
            ggml_q::moe_down_accum_rows_cpu(
                ld.down_type, cpu_job_.down_ptrs, cpu_job_.weights, h_inter_cpu_.data(),
                count, h_y_cpu_m1_, 0, d1, FF);
        }
        while (cpu_done_.load(std::memory_order_acquire) < nw - 1) {}
    };

    dispatch(1);
    dispatch(2);
}

void Qwen4ExpMoePool::release() {
    stop_cpu_pool();
    stop_prefetch_.store(true, std::memory_order_relaxed);
    if (prefetch_thread_.joinable()) prefetch_thread_.join();
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    ram_budget_bytes_ = 0;
    desc_batch_idx_ = 0;
    layers_.clear();
    if (h_x_m1_)      { (void)cudaFreeHost(h_x_m1_); h_x_m1_ = nullptr; }
    if (h_y_cpu_m1_)  { (void)cudaFreeHost(h_y_cpu_m1_); h_y_cpu_m1_ = nullptr; }
    if (d_y_cpu_m1_)  { (void)cudaFree(d_y_cpu_m1_); d_y_cpu_m1_ = nullptr; }
    h_inter_cpu_.clear();
    cpu_miss_enabled_ = false;

    if (ev_route_done_)     { (void)cudaEventDestroy(ev_route_done_); ev_route_done_ = nullptr; }
    if (ev_dma_done_)       { (void)cudaEventDestroy(ev_dma_done_); ev_dma_done_ = nullptr; }
    if (ev_compute_busy_)   { (void)cudaEventDestroy(ev_compute_busy_); ev_compute_busy_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_bounce_done_[i]) { (void)cudaEventDestroy(ev_bounce_done_[i]); ev_bounce_done_[i] = nullptr; }
        if (ev_stage_free_[i])  { (void)cudaEventDestroy(ev_stage_free_[i]);  ev_stage_free_[i]  = nullptr; }
    }
    d_stage_vram_ = nullptr;
    for (int i = 0; i < DESC_RING; ++i) {
        if (ev_desc_h2d_[i]) { (void)cudaEventDestroy(ev_desc_h2d_[i]); ev_desc_h2d_[i] = nullptr; }
        if (h_desc_slab_[i]) { (void)cudaFreeHost(h_desc_slab_[i]); h_desc_slab_[i] = nullptr; }
        if (d_desc_slab_[i]) { (void)cudaFree(d_desc_slab_[i]); d_desc_slab_[i] = nullptr; }
    }
    desc_slab_bytes_ = 0;
    if (stream_dma_)        { (void)cudaStreamSynchronize(stream_dma_); }
    ingrph_cache_.release();
    ingrph_store_.release();
    ingrph_cache_enabled_ = false;
    ingrph_num_slots_     = 0;
    ingrph_bank_bytes_    = 0;
    d_pending_topk_ids_   = nullptr;
    d_pending_topk_w_     = nullptr;
    if (h_prom_ids_)        { (void)cudaFreeHost(h_prom_ids_); h_prom_ids_ = nullptr; }
    if (d_prom_ids_)        { (void)cudaFree(d_prom_ids_);     d_prom_ids_ = nullptr; }
    if (h_prom_w_)          { (void)cudaFreeHost(h_prom_w_);   h_prom_w_   = nullptr; }
    if (d_prom_w_)          { (void)cudaFree(d_prom_w_);       d_prom_w_   = nullptr; }
    m_gt_1_hits_      = 0;
    m_gt_1_misses_    = 0;
    m_gt_1_dma_bytes_ = 0;

    if (stream_dma_)        { (void)cudaStreamDestroy(stream_dma_); stream_dma_ = nullptr; }
    if (h_bounce_)          { (void)cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
    if (h_topk_ids_)        { (void)cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
    if (h_topk_w_)          { (void)cudaFreeHost(h_topk_w_); h_topk_w_ = nullptr; }
    if (h_m1_desc_)         { (void)cudaFreeHost(h_m1_desc_); h_m1_desc_ = nullptr; }
    if (h_all_tok_idx_)     { (void)cudaFreeHost(h_all_tok_idx_); h_all_tok_idx_ = nullptr; }
    if (h_all_tok_w_)       { (void)cudaFreeHost(h_all_tok_w_); h_all_tok_w_ = nullptr; }
    if (d_m1_desc_)         { (void)cudaFree(d_m1_desc_); d_m1_desc_ = nullptr; }
    if (d_inter_m1_)        { (void)cudaFree(d_inter_m1_); d_inter_m1_ = nullptr; }
    if (d_all_tok_idx_)     { (void)cudaFree(d_all_tok_idx_); d_all_tok_idx_ = nullptr; }
    if (d_all_tok_w_)       { (void)cudaFree(d_all_tok_w_); d_all_tok_w_ = nullptr; }
    if (d_expert_to_slot_)  { (void)cudaFree(d_expert_to_slot_); d_expert_to_slot_ = nullptr; }
    if (h_slot_upd_)        { (void)cudaFreeHost(h_slot_upd_); h_slot_upd_ = nullptr; }
    if (d_slot_upd_)        { (void)cudaFree(d_slot_upd_); d_slot_upd_ = nullptr; }
    if (h_slot_sync_)       { (void)cudaFreeHost(h_slot_sync_); h_slot_sync_ = nullptr; }
    if (h_route_res_)       { (void)cudaFreeHost(h_route_res_); h_route_res_ = nullptr; }
    if (d_route_res_)       { (void)cudaFree(d_route_res_); d_route_res_ = nullptr; }
    {
        std::lock_guard<std::mutex> lk(reg_mtx_);
        for (const auto& [ptr, len] : registered_mmap_) {
            (void)len;
            if (ptr) (void)cudaHostUnregister(ptr);
        }
        registered_mmap_.clear();
    }
    stats_ = {};
}

MoeCacheStats Qwen4ExpMoePool::stats() const {
    if (!ingrph_cache_enabled_) return stats_;
    MoeCacheStats s = stats_;
    const hf::MoeCacheStats ds = ingrph_cache_.read_stats_sync(nullptr);
    s.vram_hits   = ds.total_hits + m_gt_1_hits_;
    s.ram_misses  = ds.total_misses + m_gt_1_misses_;
    s.nvme_misses = 0;
    s.dma_bytes   = ds.total_bytes_h2d + m_gt_1_dma_bytes_;
    return s;
}

void Qwen4ExpMoePool::reset_counters() {
    stats_.vram_hits = 0;
    stats_.ram_misses = 0;
    stats_.nvme_misses = 0;
    stats_.dma_bytes = 0;
    m_gt_1_hits_ = 0;
    m_gt_1_misses_ = 0;
    m_gt_1_dma_bytes_ = 0;
}

void Qwen4ExpMoePool::init(
    const GgufLoader& gguf,
    const Qwen4ExpConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    size_t ram_budget_bytes,
    bool enable_ingraph_cache,
    int fill_ctas)
{
    release();
    cfg_ = cfg;
    const int L = cfg.num_layers;
    const int E = cfg.num_experts;
    const int H = cfg.hidden_size;
    const int FF = cfg.moe_intermediate;

    layers_.resize(size_t(L));
    size_t total_moe_bytes = 0;
    max_packed_bytes_ = 0;

    for (int l = 0; l < L; ++l) {
        auto& ld = layers_[l];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const auto& tg = gguf.get_tensor(pfx + "ffn_gate_exps.weight");
        const auto& tu = gguf.get_tensor(pfx + "ffn_up_exps.weight");
        const auto& td = gguf.get_tensor(pfx + "ffn_down_exps.weight");

        ld.gate_type  = tg.type;
        ld.up_type    = tu.type;
        ld.down_type  = td.type;
        ld.gate_bytes = ggml_q::row_bytes(tg.type, H) * size_t(FF);
        ld.up_bytes   = ggml_q::row_bytes(tu.type, H) * size_t(FF);
        ld.down_bytes = ggml_q::row_bytes(td.type, FF) * size_t(H);
        ld.off_gate   = 0;
        ld.off_up     = align256(ld.gate_bytes);
        ld.off_down   = ld.off_up + align256(ld.up_bytes);
        ld.packed_bytes = ld.off_down + align256(ld.down_bytes);

        ld.mmap_gate = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_gate_exps.weight"));
        ld.mmap_up   = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_up_exps.weight"));
        ld.mmap_down = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_down_exps.weight"));

        total_moe_bytes += ld.packed_bytes * size_t(E);
        max_packed_bytes_ = std::max(max_packed_bytes_, ld.packed_bytes);
    }

    // 1. Determine host RAM budget and discrete-ROCm GTT-pinned layer split BEFORE partitioning Tier-0 VRAM,
    //    so Tier-0 VRAM can bias slots toward unpinned layers (eliminating slower unpinned ~11 GB/s DMAs!).
    if (ram_budget_bytes == 0) {
        const size_t avail = detect_available_ram_bytes();
        const size_t reserve = 8ULL << 30;
        ram_budget_bytes = (avail > reserve) ? (avail - reserve) : (4ULL << 30);
    }
    if (std::getenv("NEFON_QWEN4EXP_NO_RAM_CACHE") != nullptr) {
        ram_budget_bytes = 0;
    }
    ram_budget_bytes_ = std::min(ram_budget_bytes, total_moe_bytes);
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    stop_prefetch_.store(false, std::memory_order_relaxed);

    int first_unpinned_layer = 0;
    std::vector<std::pair<uintptr_t, uintptr_t>> pin_iv;
#if defined(__HIP_PLATFORM_AMD__)
    const bool enable_prefetch = (ram_budget_bytes_ > 0 && std::getenv("NEFON_QWEN4EXP_NO_PREFETCH") == nullptr);
    int dev = 0;
    hipDeviceProp_t prop{};
    const bool is_discrete = (hipGetDevice(&dev) == hipSuccess &&
                              hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                              prop.integrated == 0);
    const char* pin_env = std::getenv("NEFON_QWEN4EXP_PIN_MMAP");
    const bool force_sync_pin = (pin_env != nullptr && std::strcmp(pin_env, "sync") == 0);
    const bool want_pin_mmap = enable_prefetch && is_discrete &&
        (std::getenv("NEFON_QWEN4EXP_NO_PIN_MMAP") == nullptr) &&
        (pin_env == nullptr || (std::strcmp(pin_env, "0") != 0 && std::strcmp(pin_env, "off") != 0));
    size_t gtt_cap = size_t(22ULL << 30);
    if (want_pin_mmap) {
        char gtt_path[128];
        std::snprintf(gtt_path, sizeof(gtt_path),
                      "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_gtt_total",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        std::ifstream gf(gtt_path);
        size_t gtt_bytes = 0;
        if ((gf >> gtt_bytes) && gtt_bytes > (2ULL << 30)) {
            gtt_cap = size_t(double(gtt_bytes) * 0.80);
        }
    }
    const size_t pin_budget = want_pin_mmap ? std::min(ram_budget_bytes_, gtt_cap) : 0;
    // Build layer-aligned contiguous shard intervals strictly <= pin_budget so NO expert
    // (nor any coalesced expert run) can EVER straddle a hipHostRegister region boundary!
    if (pin_budget > 0) {
        size_t acc_bytes = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> raw_pin;
        for (int l = 0; l < L; ++l) {
            const auto& ld = layers_[l];
            const size_t lbytes = (ld.gate_bytes + ld.up_bytes + ld.down_bytes) * size_t(E);
            if (acc_bytes + lbytes > pin_budget) break;
            auto add_p = [&](const uint8_t* p, size_t len) {
                uintptr_t s = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(4095);
                uintptr_t e = (reinterpret_cast<uintptr_t>(p) + len + 4095ULL) & ~uintptr_t(4095);
                raw_pin.emplace_back(s, e);
            };
            add_p(ld.mmap_gate, ld.gate_bytes * size_t(E));
            add_p(ld.mmap_up,   ld.up_bytes   * size_t(E));
            add_p(ld.mmap_down, ld.down_bytes * size_t(E));
            acc_bytes += lbytes;
            first_unpinned_layer = l + 1;
        }
        std::sort(raw_pin.begin(), raw_pin.end());
        for (const auto& iv : raw_pin) {
            if (!pin_iv.empty() && iv.first <= pin_iv.back().second) {
                pin_iv.back().second = std::max(pin_iv.back().second, iv.second);
            } else {
                pin_iv.push_back(iv);
            }
        }
    }
#endif

    // 2. Carve shared 2 x WAVE_SLOTS ping-pong VRAM staging ring (~100 MiB) for zero-stall prefill streaming,
    //    then partition remaining Tier-0 VRAM (biased toward unpinned layers when discrete-ROCm pinning is active!).
    const int min_slots = std::max(cfg.top_k + 2, 12);
    size_t min_vram_needed = 0;
    for (int l = 0; l < L; ++l) min_vram_needed += size_t(min_slots) * layers_[l].packed_bytes;
    const size_t stage_bytes = align256(size_t(BOUNCE_SLOTS) * max_packed_bytes_);
    uint8_t* vp = static_cast<uint8_t*>(vram_base);
    size_t tier0_budget = vram_bytes;
    if (vram_bytes > min_vram_needed + stage_bytes + (64ULL << 20)) {
        d_stage_vram_ = vp;
        vp += stage_bytes;
        tier0_budget -= stage_bytes;
    } else {
        d_stage_vram_ = nullptr;
    }
    if (tier0_budget < min_vram_needed) {
        throw std::runtime_error("Qwen4ExpMoePool: insufficient VRAM for minimum MoE cache (" +
                                 std::to_string(tier0_budget >> 20) + " MiB < " +
                                 std::to_string(min_vram_needed >> 20) + " MiB)");
    }

    std::vector<int> layer_slots(size_t(L), min_slots);
    const double frac = std::min(1.0, double(tier0_budget) / double(total_moe_bytes));
    const bool bias_unpinned = (first_unpinned_layer > 0 && first_unpinned_layer < L &&
                                std::getenv("NEFON_QWEN4EXP_UNIFORM_VRAM") == nullptr);
    if (bias_unpinned) {
        // Reserve a healthy hot-decode floor on pinned layers (0..P-1, 21-28 GB/s H2D),
        // then give remaining Tier-0 VRAM first to unpinned layers (P..L-1) up to 100% (E slots),
        // and any leftover back evenly to pinned layers!
        int pinned_floor = std::min(E, std::max(min_slots, int(double(E) * frac * 0.80)));
        if (const char* pf_env = std::getenv("NEFON_QWEN4EXP_PINNED_SLOTS")) {
            int v = std::atoi(pf_env);
            if (v >= min_slots && v <= E) pinned_floor = v;
        }
        size_t used = 0;
        for (int l = 0; l < L; ++l) {
            layer_slots[l] = (l < first_unpinned_layer) ? pinned_floor : min_slots;
            used += size_t(layer_slots[l]) * layers_[l].packed_bytes;
        }
        // If even pinned_floor exceeded budget (tiny VRAM), fall back to uniform
        if (used > tier0_budget) {
            used = 0;
            for (int l = 0; l < L; ++l) {
                layer_slots[l] = std::max(min_slots, std::min(E, int(double(E) * frac)));
                used += size_t(layer_slots[l]) * layers_[l].packed_bytes;
            }
            for (int l = L - 1; l >= 0 && used > tier0_budget; --l) {
                while (layer_slots[l] > min_slots && used > tier0_budget) {
                    --layer_slots[l];
                    used -= layers_[l].packed_bytes;
                }
            }
        } else {
            // Pass A: fill unpinned layers P..L-1 round-robin up to E (100% resident!)
            bool progress = true;
            while (progress) {
                progress = false;
                for (int l = first_unpinned_layer; l < L; ++l) {
                    if (layer_slots[l] < E && used + layers_[l].packed_bytes <= tier0_budget) {
                        ++layer_slots[l];
                        used += layers_[l].packed_bytes;
                        progress = true;
                    }
                }
            }
            // Pass B: distribute any remaining VRAM evenly to pinned layers 0..P-1
            progress = true;
            while (progress) {
                progress = false;
                for (int l = 0; l < first_unpinned_layer; ++l) {
                    if (layer_slots[l] < E && used + layers_[l].packed_bytes <= tier0_budget) {
                        ++layer_slots[l];
                        used += layers_[l].packed_bytes;
                        progress = true;
                    }
                }
            }
        }
    } else {
        size_t used = 0;
        for (int l = 0; l < L; ++l) {
            int s = std::max(min_slots, std::min(E, int(double(E) * frac)));
            while (s > min_slots && used + size_t(s) * layers_[l].packed_bytes > tier0_budget) --s;
            layer_slots[l] = s;
            used += size_t(s) * layers_[l].packed_bytes;
        }
    }

    size_t vram_used = 0;
    int total_vram_slots = 0;
    for (int l = 0; l < L; ++l) {
        auto& ld = layers_[l];
        const int slots = layer_slots[l];
        ld.vram_base = vp + vram_used;
        ld.num_vram_slots = slots;
        ld.expert_to_slot.assign(size_t(E), -1);
        ld.slot_to_expert.assign(size_t(slots), -1);
        ld.slot_last_use.assign(size_t(slots), 0);
        ld.slot_freq.assign(size_t(slots), 0);
        ld.evict_count = 0;
        vram_used += size_t(slots) * ld.packed_bytes;
        total_vram_slots += slots;
    }

    // Allocate GPU-side slot lookup table [L, E] initialized to -1 (0xFF bytes = -1 int32!)
    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(L) * size_t(E) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemset(d_expert_to_slot_, 0xFF, size_t(L) * size_t(E) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_upd_,  size_t(WAVE_SLOTS) * sizeof(SlotUpdate), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_upd_,     size_t(WAVE_SLOTS) * sizeof(SlotUpdate)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_sync_, size_t(L) * size_t(E) * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_route_res_, sizeof(MoeM1RouteRes), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_route_res_,    sizeof(MoeM1RouteRes)));

    // 2. Allocate async DMA stream, events, and ping-pong pinned bounce ring
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_compute_busy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_free_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_free_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, size_t(BOUNCE_SLOTS) * max_packed_bytes_, cudaHostAllocDefault));

    const int max_m_route = 8192;
    const size_t max_pairs = size_t(max_m_route) * size_t(cfg.top_k);
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_,    max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,      max_pairs * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_m1_desc_,     2 * sizeof(MoeM1Desc),       cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_idx_, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_w_,   max_pairs * sizeof(float),   cudaHostAllocDefault));

    HF_CUDA_CHECK(cudaMalloc(&d_m1_desc_,     2 * sizeof(MoeM1Desc)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_m1_,    size_t(cfg.top_k) * size_t(FF) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_idx_, max_pairs * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_w_,   max_pairs * sizeof(float)));

    // Descriptor slab fits up to 4096 tiles/experts + max_pairs (tok + weight) (~780 KiB each x 16 = 12 MiB!)
    desc_slab_bytes_ = align_up(size_t(4096) * (3 * sizeof(void*) + 2 * sizeof(int32_t)) +
                                max_pairs * (sizeof(int32_t) + sizeof(float)) + 256, 256);
    for (int i = 0; i < DESC_RING; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_desc_h2d_[i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaHostAlloc(&h_desc_slab_[i], desc_slab_bytes_, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaMalloc(&d_desc_slab_[i], desc_slab_bytes_));
    }

    // 3. Zero-Duplication Tier-1 Host RAM via OS Page Cache + Read-Only hipHostRegister / Async MADV_WILLNEED
    for (int l = 0; l < L; ++l) {
        layers_[l].expert_in_ram.assign(size_t(E), 0);
        layers_[l].ram_miss_hits.assign(size_t(E), 0);
        layers_[l].is_pinned = false;
    }

    int cpu_dev = 0;
    cudaDeviceProp cpu_prop{};
    const bool is_discrete_gpu = (cudaGetDevice(&cpu_dev) == cudaSuccess &&
                                  cudaGetDeviceProperties(&cpu_prop, cpu_dev) == cudaSuccess &&
                                  cpu_prop.integrated == 0);

    // Opt-in CUDA-Graph-capturable In-Graph Zero-Copy MoE Cache:
    //   - Enabled via CLI (--moe-cache-fit / --moe-cache-mib) or NEFON_QWEN4EXP_INGRAPH_CACHE=1
    //   - Explicitly disabled by NEFON_QWEN4EXP_INGRAPH_CACHE=0 / off
    //   - Shares the existing Tier-0 arena slice (`vp`, `tier0_budget`) with ZERO extra VRAM!
    bool want_ingraph = enable_ingraph_cache;
    if (const char* ig_env = std::getenv("NEFON_QWEN4EXP_INGRAPH_CACHE")) {
        want_ingraph = (ig_env[0] != '\0' &&
                        std::strcmp(ig_env, "0") != 0 &&
                        std::strcmp(ig_env, "off") != 0 &&
                        std::strcmp(ig_env, "false") != 0);
    }
    if (want_ingraph) {
        std::vector<size_t> g_bytes(static_cast<size_t>(L));
        std::vector<size_t> u_bytes(static_cast<size_t>(L));
        std::vector<size_t> d_bytes(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            g_bytes[size_t(l)] = layers_[l].gate_bytes;
            u_bytes[size_t(l)] = layers_[l].up_bytes;
            d_bytes[size_t(l)] = layers_[l].down_bytes;
        }
        const hf::MappedExpertLayout layout =
            hf::MappedExpertLayout::make_heterogeneous(E, g_bytes, u_bytes, d_bytes);
        const size_t slot_bytes = layout.gate_stride + layout.up_stride + layout.down_stride;
        const int global_slots = (slot_bytes > 0)
            ? std::min(int(tier0_budget / slot_bytes), L * E)
            : 0;
        const int min_global_slots = std::max(cfg.top_k + 2, 12);

        if (global_slots >= min_global_slots) {
            hf::MappedHostStoreOptions mopts;
            mopts.allow_zero_copy = true;
            mopts.max_total_bytes = 0;
            const auto t_seed0 = std::chrono::steady_clock::now();
            const bool zc_ok = ingrph_store_.init(cpu_dev, layout, mopts);
            if (zc_ok && ingrph_store_.zero_copy_mapped()) {
                // Parallel-seed all L layers from GGUF mmap into the compact HugePage-backed
                // MappedHostExpertStore, then MADV_DONTNEED each source mmap slice immediately
                // so Linux drops duplicate page-cache pages (peak RAM stays ~1x model size!).
                for (int l = 0; l < L; ++l) {
                    const auto& ld = layers_[l];
                    struct SeedCtx {
                        const LayerDesc* ld;
                        hf::MappedHostExpertStore* store;
                        int layer;
                    } sctx{&ld, &ingrph_store_, l};
                    auto copy_exp = [](int e, void* vp_ctx) {
                        const auto& c = *static_cast<const SeedCtx*>(vp_ctx);
                        uint8_t* hg = c.store->host_expert_ptr(c.layer, e, hf::MoeTensorKind::Gate);
                        uint8_t* hu = c.store->host_expert_ptr(c.layer, e, hf::MoeTensorKind::Up);
                        uint8_t* hd = c.store->host_expert_ptr(c.layer, e, hf::MoeTensorKind::Down);
                        if (hg) std::memcpy(hg, c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes, c.ld->gate_bytes);
                        if (hu) std::memcpy(hu, c.ld->mmap_up   + size_t(e) * c.ld->up_bytes,   c.ld->up_bytes);
                        if (hd) std::memcpy(hd, c.ld->mmap_down + size_t(e) * c.ld->down_bytes, c.ld->down_bytes);
                    };
                    parallel_for_host(E, std::min(E, 16), copy_exp, &sctx);
                    advise_dontneed_inward(ld.mmap_gate, ld.gate_bytes * size_t(E));
                    advise_dontneed_inward(ld.mmap_up,   ld.up_bytes   * size_t(E));
                    advise_dontneed_inward(ld.mmap_down, ld.down_bytes * size_t(E));
                }

                const size_t bank_bytes = size_t(global_slots) * slot_bytes;
                hf::MoeCacheConfig ccfg;
                ccfg.num_layers        = L;
                ccfg.num_experts       = E;
                ccfg.num_slots         = global_slots;
                ccfg.fill_ctas         = (fill_ctas > 0) ? fill_ctas : 4;
                ccfg.crf_halflife      = 256.0f;
                ccfg.enable_split_join = true;
                ingrph_cache_.init(ccfg, ingrph_store_, vp, bank_bytes, cpu_dev);

                HF_CUDA_CHECK(cudaHostAlloc(&h_prom_ids_, 64 * sizeof(int32_t), cudaHostAllocDefault));
                HF_CUDA_CHECK(cudaMalloc(&d_prom_ids_,    64 * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaHostAlloc(&h_prom_w_,   64 * sizeof(float),   cudaHostAllocDefault));
                HF_CUDA_CHECK(cudaMalloc(&d_prom_w_,      64 * sizeof(float)));

                ingrph_cache_enabled_ = true;
                ingrph_num_slots_     = global_slots;
                ingrph_bank_bytes_    = bank_bytes;

                stats_.vram_bytes    = bank_bytes;
                stats_.ram_bytes     = ingrph_store_.total_bytes();
                stats_.nvme_bytes    = total_moe_bytes;
                stats_.total_experts = L * E;
                stats_.vram_slots    = global_slots;
                stats_.ram_experts   = L * E;

                const double seed_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_seed0).count();
                std::printf(
                    "[Qwen4ExpMoE] Ready (In-Graph Zero-Copy MoE Cache): total=%.2f GiB | "
                    "Tier0 VRAM=%.2f GiB (%d/%d global slots, %.1f%%, fill_ctas=%d) | "
                    "Tier1 HugePage zero-copy=%.2f GiB (seeded in %.2fs)\n",
                    double(total_moe_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(bank_bytes) / (1024.0 * 1024.0 * 1024.0),
                    global_slots, L * E, 100.0 * double(global_slots) / double(L * E),
                    ccfg.fill_ctas,
                    double(ingrph_store_.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    seed_s);
                std::fflush(stdout);
                return;
            } else {
                std::fprintf(stderr,
                    "[Qwen4ExpMoE] Warning: MappedHostExpertStore zero-copy unavailable "
                    "(slab=%.2f GiB); falling back to legacy 3-tier bounce path.\n",
                    double(layout.total_slab_bytes()) / (1024.0 * 1024.0 * 1024.0));
                ingrph_store_.release();
            }
        } else {
            std::fprintf(stderr,
                "[Qwen4ExpMoE] Warning: insufficient Tier-0 VRAM for InGraphMoeCache "
                "(%d slots < %d); falling back to legacy 3-tier bounce path.\n",
                global_slots, min_global_slots);
        }
    }

    const char* cm_env = std::getenv("NEFON_QWEN4EXP_CPU_MISS");
    cpu_miss_enabled_ = is_discrete_gpu && (cm_env != nullptr && std::strcmp(cm_env, "1") == 0);
    if (cpu_miss_enabled_) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_x_m1_,     size_t(H) * sizeof(float), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaHostAlloc(&h_y_cpu_m1_, size_t(H) * sizeof(float), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaMalloc(&d_y_cpu_m1_,    size_t(H) * sizeof(float)));
        h_inter_cpu_.resize(16 * size_t(FF));
        start_cpu_pool();
    }

    stats_.vram_bytes    = vram_used;
    stats_.ram_bytes     = 0;
    stats_.nvme_bytes    = total_moe_bytes;
    stats_.total_experts = L * E;
    stats_.vram_slots    = total_vram_slots;
    stats_.ram_experts   = 0;

    if (ram_budget_bytes_ > 0 && std::getenv("NEFON_QWEN4EXP_NO_PREFETCH") == nullptr) {
        const size_t budget = ram_budget_bytes_;
        size_t pinned_total = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> async_pin_iv;
#if defined(__HIP_PLATFORM_AMD__)
        auto check_warm_ratio = [](const std::vector<std::pair<uintptr_t, uintptr_t>>& ivs) -> double {
#if defined(_WIN32)
            // No mincore() on Windows: report cold so pinning is deferred to the
            // background warm+pin path instead of blocking startup.
            (void)ivs;
            return 0.0;
#else
            // Fast O(10ms) page-residency check via mincore() so we pin synchronously ONLY when already warm
            // in Linux page cache (2s), and defer to background warm+pin when cold on disk (0s startup delay!).
            constexpr size_t CHUNK = 64ULL << 20;
            std::vector<unsigned char> vec(CHUNK / 4096);
            size_t total_pages = 0, res_pages = 0;
            for (const auto& [s, e] : ivs) {
                for (uintptr_t p = s; p < e; p += CHUNK) {
                    const size_t n = std::min(CHUNK, size_t(e - p));
                    const size_t np = (n + 4095) / 4096;
                    if (mincore(reinterpret_cast<void*>(p), n, vec.data()) == 0) {
                        for (size_t i = 0; i < np; i += 16) {
                            ++total_pages;
                            if (vec[i] & 1) ++res_pages;
                        }
                    }
                }
            }
            return (total_pages > 0) ? (double(res_pages) / double(total_pages)) : 0.0;
#endif
        };
        auto mark_pinned_layers = [&]() -> int {
            int pinned_layers = 0;
            for (int l = 0; l < L; ++l) {
                const auto& ld = layers_[l];
                auto is_reg = [&](const uint8_t* p, size_t len) {
                    const uintptr_t s = reinterpret_cast<uintptr_t>(p);
                    const uintptr_t e = s + len;
                    for (const auto& [rp, rl] : registered_mmap_) {
                        const uintptr_t rs = reinterpret_cast<uintptr_t>(rp);
                        if (s >= rs && e <= rs + rl) return true;
                    }
                    return false;
                };
                if (is_reg(ld.mmap_gate, ld.gate_bytes * size_t(E)) &&
                    is_reg(ld.mmap_up,   ld.up_bytes   * size_t(E)) &&
                    is_reg(ld.mmap_down, ld.down_bytes * size_t(E))) {
                    layers_[l].expert_in_ram.assign(size_t(E), 1);
                    layers_[l].is_pinned = true;
                    stats_.ram_experts += E;
                    stats_.ram_bytes += ld.packed_bytes * size_t(E);
                    ++pinned_layers;
                }
            }
            return pinned_layers;
        };
        if (!pin_iv.empty()) {
            const double warm_ratio = force_sync_pin ? 1.0 : check_warm_ratio(pin_iv);
            if (force_sync_pin || warm_ratio >= 0.90) {
                for (const auto& [s, e] : pin_iv) {
                    const size_t len = size_t(e - s);
                    void* ptr = reinterpret_cast<void*>(s);
                    if (hipHostRegister(ptr, len, hipHostRegisterReadOnly) == hipSuccess) {
                        std::lock_guard<std::mutex> lk(reg_mtx_);
                        registered_mmap_.emplace_back(ptr, len);
                        pinned_total += len;
                    } else {
                        (void)hipGetLastError();
                        first_unpinned_layer = 0;
                    }
                }
                ram_prefetched_bytes_.store(pinned_total, std::memory_order_relaxed);
                if (pinned_total > 0) {
                    const int pinned_layers = mark_pinned_layers();
                    std::printf("[Qwen4ExpMoE] Pinned %.2f GiB of read-only mmap MoE tensors (%d/%d layers, 0 B RAM dup, 21-28 GB/s H2D)\n",
                                double(pinned_total) / (1024.0 * 1024.0 * 1024.0),
                                pinned_layers, L);
                }
            } else {
                async_pin_iv = std::move(pin_iv);
                first_unpinned_layer = 0;
                std::printf("[Qwen4ExpMoE] Cold disk cache (%.0f%% warm): deferring read-only mmap pin to idle background thread\n",
                            100.0 * warm_ratio);
            }
        }
#endif
        if (!async_pin_iv.empty() || (first_unpinned_layer < L && pinned_total < budget)) {
            // Idle-only background MADV_WILLNEED (+ warm hipHostRegister for deferred cold intervals) up to ram_budget_bytes_.
            // Automatically pauses whenever inference_active_ is true so NVMe IOPS stay 100% dedicated to foreground requests!
            prefetch_thread_ = std::thread([this, budget, L, E, first_unpinned_layer, pinned_total,
                                            async_pin_iv = std::move(async_pin_iv)]() {
                for (int w = 0; w < 20 && !stop_prefetch_.load(std::memory_order_relaxed); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                size_t prefetched = pinned_total;
                auto advise_chunked = [&](const uint8_t* ptr, size_t len) -> bool {
                    const size_t step = 16ULL << 20;
                    for (size_t off = 0; off < len; off += step) {
                        while (inference_active_.load(std::memory_order_relaxed) &&
                               !stop_prefetch_.load(std::memory_order_relaxed)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                        }
                        if (stop_prefetch_.load(std::memory_order_relaxed) || prefetched >= budget) return false;
                        const size_t n = std::min({step, len - off, budget - prefetched});
                        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr + off);
                        const uintptr_t aligned = addr & ~uintptr_t(4095);
                        const size_t alen = n + size_t(addr - aligned);
                        (void)madvise(reinterpret_cast<void*>(aligned), alen, MADV_WILLNEED);
                        prefetched += n;
                        ram_prefetched_bytes_.store(prefetched, std::memory_order_relaxed);
                        std::this_thread::sleep_for(std::chrono::milliseconds(16));
                    }
                    return true;
                };
#if defined(__HIP_PLATFORM_AMD__)
                // 1. Warm deferred cold intervals via chunked MADV_WILLNEED, then pin once completely idle
                for (const auto& [s, e] : async_pin_iv) {
                    const size_t len = size_t(e - s);
                    if (!advise_chunked(reinterpret_cast<const uint8_t*>(s), len)) break;
                    // Wait for sustained idle (~300 ms) so stream_dma_ is completely drained before hipHostRegister
                    int idle_ticks = 0;
                    while (idle_ticks < 15 && !stop_prefetch_.load(std::memory_order_relaxed)) {
                        if (inference_active_.load(std::memory_order_relaxed)) {
                            idle_ticks = 0;
                        } else {
                            ++idle_ticks;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    if (stop_prefetch_.load(std::memory_order_relaxed)) break;
                    std::unique_lock<std::shared_mutex> ulock(reg_rw_mtx_);
                    if (stop_prefetch_.load(std::memory_order_relaxed)) break;
                    if (stream_dma_ && hipStreamQuery(stream_dma_) != hipSuccess) {
                        continue;
                    }
                    void* ptr = reinterpret_cast<void*>(s);
                    if (hipHostRegister(ptr, len, hipHostRegisterReadOnly) == hipSuccess) {
                        std::lock_guard<std::mutex> lk(reg_mtx_);
                        registered_mmap_.emplace_back(ptr, len);
                    } else {
                        (void)hipGetLastError();
                    }
                }
#endif
                // 2. Continue warming remaining unpinned layers up to ram_budget_bytes_
                for (int l = first_unpinned_layer; l < L && !stop_prefetch_.load(std::memory_order_relaxed) && prefetched < budget; ++l) {
                    const auto& ld = layers_[l];
                    if (!advise_chunked(ld.mmap_gate, ld.gate_bytes * size_t(E))) break;
                    if (!advise_chunked(ld.mmap_up,   ld.up_bytes   * size_t(E))) break;
                    if (!advise_chunked(ld.mmap_down, ld.down_bytes * size_t(E))) break;
                }
            });
        }
    }

    std::printf("[Qwen4ExpMoE] Ready (3-tier zero-copy): total=%.2f GiB | Tier0 VRAM=%.2f GiB (%d/%d slots, %.1f%%, L0=%d L%d=%d) | Tier1 RAM budget=%.2f GiB | Tier2 NVMe mmap\n",
                double(total_moe_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(vram_used) / (1024.0 * 1024.0 * 1024.0),
                total_vram_slots, L * E, 100.0 * double(total_vram_slots) / double(L * E),
                layers_[0].num_vram_slots, L - 1, layers_[L - 1].num_vram_slots,
                double(ram_budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
}

void Qwen4ExpMoePool::promote_wave_async(
    LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
    const bool* active_mask, int bounce_base, int* out_slots,
    uint64_t* in_flight_since_clock, cudaStream_t compute_stream,
    SlotUpdate* out_updates)
{
    if (count <= 0) return;

    // 1. Choose `count` distinct frequency-protected LRU victim slots on main thread
    //    (protects hot decode experts from transient cnt==1 prefill misses!)
    bool need_sync = false;
    int cold_ids[WAVE_SLOTS];
    int n_cold = 0;
    for (int j = 0; j < count; ++j) {
        const int e = miss_ids[j];
        const bool transient = (miss_cnts != nullptr && miss_cnts[j] <= 1);
        const uint32_t prot_thr = transient ? 4u : 12u;

        int victim = -1;
        int best_tier = 2;
        uint64_t best_age = UINT64_MAX;
        for (int s = 0; s < ld.num_vram_slots; ++s) {
            const int cur_e = ld.slot_to_expert[s];
            if (cur_e >= 0 && active_mask && active_mask[cur_e]) continue;
            const int tier = (cur_e < 0) ? -1 : ((ld.slot_freq[s] >= prot_thr) ? 1 : 0);
            const uint64_t age = ld.slot_last_use[s];
            if (tier < best_tier || (tier == best_tier && age < best_age)) {
                best_tier = tier;
                best_age = age;
                victim = s;
            }
        }
        if (victim < 0) victim = 0;

        if (in_flight_since_clock && compute_stream && ld.slot_last_use[victim] >= *in_flight_since_clock) {
            need_sync = true;
        }

        const int old_e = ld.slot_to_expert[victim];
        if (old_e >= 0) ld.expert_to_slot[old_e] = -1;
        if (out_updates) {
            out_updates[j].old_e = old_e;
            out_updates[j].new_e = e;
            out_updates[j].slot  = victim;
        }

        ld.slot_to_expert[victim] = e;
        ld.expert_to_slot[e] = victim;
        ld.slot_last_use[victim] = ++step_clock_;
        ld.slot_freq[victim] = transient ? 1u : (miss_cnts ? std::min<uint32_t>(uint32_t(miss_cnts[j]), 16u) : 4u);
        out_slots[j] = victim;

        if (++ld.evict_count % 256 == 0) {
            for (int s = 0; s < ld.num_vram_slots; ++s) ld.slot_freq[s] >>= 1;
        }
        if (ld.expert_in_ram[e]) {
            ++stats_.ram_misses;
        } else {
            ld.expert_in_ram[e] = 1;
            cold_ids[n_cold++] = e;
            ++stats_.nvme_misses;
            ++stats_.ram_experts;
        }
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

#if defined(__HIP_PLATFORM_AMD__)
    // Parallel-fault any cold NVMe experts at queue depth 12 (read-only 4KB stride, ZERO bounce write!)
    if (n_cold > 1) {
        struct FaultCtx { const LayerDesc* ld; const int* ids; } fctx{&ld, cold_ids};
        auto fault_one = [](int idx, void* vp) {
            const auto& c = *static_cast<const FaultCtx*>(vp);
            const int e = c.ids[idx];
            volatile uint8_t sink = 0;
            const uint8_t* pg = c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes;
            const uint8_t* pu = c.ld->mmap_up   + size_t(e) * c.ld->up_bytes;
            const uint8_t* pd = c.ld->mmap_down + size_t(e) * c.ld->down_bytes;
            for (size_t o = 0; o < c.ld->gate_bytes; o += 4096) sink ^= pg[o];
            for (size_t o = 0; o < c.ld->up_bytes;   o += 4096) sink ^= pu[o];
            for (size_t o = 0; o < c.ld->down_bytes; o += 4096) sink ^= pd[o];
            (void)sink;
        };
        parallel_for_host(n_cold, std::min(n_cold, 12), fault_one, &fctx);
    }
#endif

    // 2. Non-blocking GPU-side wait if any victim slot was read in-flight by compute_stream
    if (need_sync && in_flight_since_clock && compute_stream) {
        HF_CUDA_CHECK(cudaEventRecord(ev_compute_busy_, compute_stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_compute_busy_, 0));
        *in_flight_since_clock = step_clock_ + 1;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Zero-bounce direct H2D DMA straight from mmap (eliminates 9.17 GB/s CPU bounce memcpy!)
    for (int j = 0; j < count; ++j) {
        const int e = miss_ids[j];
        uint8_t* dst = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_gate, ld.mmap_gate + size_t(e) * ld.gate_bytes,
                                      ld.gate_bytes, cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_up,   ld.mmap_up   + size_t(e) * ld.up_bytes,
                                      ld.up_bytes,   cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_down, ld.mmap_down + size_t(e) * ld.down_bytes,
                                      ld.down_bytes, cudaMemcpyHostToDevice, stream_dma_));
        stats_.dma_bytes += ld.packed_bytes;
    }
#else
    struct CopyCtx {
        const LayerDesc* ld;
        const int* ids;
        uint8_t* h_bounce;
        size_t max_packed;
        int bounce_base;
    } cctx{&ld, miss_ids, h_bounce_, max_packed_bytes_, bounce_base};
    auto copy_one = [](int j, void* vp) {
        const auto& c = *static_cast<const CopyCtx*>(vp);
        const int e = c.ids[j];
        uint8_t* bounce = c.h_bounce + size_t((c.bounce_base + j) % BOUNCE_SLOTS) * c.max_packed;
        std::memcpy(bounce + c.ld->off_gate, c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes, c.ld->gate_bytes);
        std::memcpy(bounce + c.ld->off_up,   c.ld->mmap_up   + size_t(e) * c.ld->up_bytes,   c.ld->up_bytes);
        std::memcpy(bounce + c.ld->off_down, c.ld->mmap_down + size_t(e) * c.ld->down_bytes, c.ld->down_bytes);
    };
    parallel_for_host(count, (count >= 2) ? std::min(count, 12) : 1, copy_one, &cctx);
    for (int j = 0; j < count; ++j) {
        uint8_t* bounce = h_bounce_ + size_t((bounce_base + j) % BOUNCE_SLOTS) * max_packed_bytes_;
        uint8_t* dst_vram = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram, bounce, ld.packed_bytes, cudaMemcpyHostToDevice, stream_dma_));
        stats_.dma_bytes += ld.packed_bytes;
    }
#endif
}

bool Qwen4ExpMoePool::stage_wave_async(
    LayerDesc& ld, const int* miss_ids, int count,
    int bounce_base, uint8_t* stage_vram_base, ExpPtrs* out_ptrs)
{
    if (count <= 0) return false;
    int cold_ids[WAVE_SLOTS];
    int n_cold = 0;
    for (int j = 0; j < count; ++j) {
        const int e = miss_ids[j];
        if (ld.expert_in_ram[e]) {
            ++stats_.ram_misses;
        } else {
            ld.expert_in_ram[e] = 1;
            cold_ids[n_cold++] = e;
            ++stats_.nvme_misses;
            ++stats_.ram_experts;
        }
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

#if defined(__HIP_PLATFORM_AMD__)
    if (n_cold > 1) {
        struct FaultCtx { const LayerDesc* ld; const int* ids; } fctx{&ld, cold_ids};
        auto fault_one = [](int idx, void* vp) {
            const auto& c = *static_cast<const FaultCtx*>(vp);
            const int e = c.ids[idx];
            volatile uint8_t sink = 0;
            const uint8_t* pg = c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes;
            const uint8_t* pu = c.ld->mmap_up   + size_t(e) * c.ld->up_bytes;
            const uint8_t* pd = c.ld->mmap_down + size_t(e) * c.ld->down_bytes;
            for (size_t o = 0; o < c.ld->gate_bytes; o += 4096) sink ^= pg[o];
            for (size_t o = 0; o < c.ld->up_bytes;   o += 4096) sink ^= pu[o];
            for (size_t o = 0; o < c.ld->down_bytes; o += 4096) sink ^= pd[o];
            (void)sink;
        };
        parallel_for_host(n_cold, std::min(n_cold, 12), fault_one, &fctx);
    }
    // Planar wave staging layout [all gates | all ups | all downs] in stage_vram_base:
    // Allows coalescing contiguous expert IDs in mmap_gate/up/down into large multi-MB PCIe H2D DMAs
    // with ZERO CPU bounce memcpy and ZERO extra host RAM!
    uint8_t* sg = stage_vram_base;
    uint8_t* su = sg + align256(size_t(count) * ld.gate_bytes);
    uint8_t* sd = su + align256(size_t(count) * ld.up_bytes);
    for (int j = 0; j < count; ++j) {
        out_ptrs[j].g = sg + size_t(j) * ld.gate_bytes;
        out_ptrs[j].u = su + size_t(j) * ld.up_bytes;
        out_ptrs[j].d = sd + size_t(j) * ld.down_bytes;
    }
    int j = 0;
    while (j < count) {
        int run = 1;
        while (j + run < count && miss_ids[j + run] == miss_ids[j] + run) ++run;
        const int e0 = miss_ids[j];
        HF_CUDA_CHECK(cudaMemcpyAsync(sg + size_t(j) * ld.gate_bytes, ld.mmap_gate + size_t(e0) * ld.gate_bytes,
                                      size_t(run) * ld.gate_bytes, cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(su + size_t(j) * ld.up_bytes,   ld.mmap_up   + size_t(e0) * ld.up_bytes,
                                      size_t(run) * ld.up_bytes,   cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(sd + size_t(j) * ld.down_bytes, ld.mmap_down + size_t(e0) * ld.down_bytes,
                                      size_t(run) * ld.down_bytes, cudaMemcpyHostToDevice, stream_dma_));
        stats_.dma_bytes += size_t(run) * ld.packed_bytes;
        j += run;
    }
    return false;
#else
    struct CopyCtx {
        const LayerDesc* ld;
        const int* ids;
        uint8_t* h_bounce;
        size_t max_packed;
        int bounce_base;
    } cctx{&ld, miss_ids, h_bounce_, max_packed_bytes_, bounce_base};
    auto copy_one = [](int j, void* vp) {
        const auto& c = *static_cast<const CopyCtx*>(vp);
        const int e = c.ids[j];
        uint8_t* hb = c.h_bounce + size_t(c.bounce_base + j) * c.max_packed;
        std::memcpy(hb + c.ld->off_gate, c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes, c.ld->gate_bytes);
        std::memcpy(hb + c.ld->off_up,   c.ld->mmap_up   + size_t(e) * c.ld->up_bytes,   c.ld->up_bytes);
        std::memcpy(hb + c.ld->off_down, c.ld->mmap_down + size_t(e) * c.ld->down_bytes, c.ld->down_bytes);
    };
    parallel_for_host(count, (count >= 2) ? std::min(count, 16) : 1, copy_one, &cctx);
    const uint8_t* src = h_bounce_ + size_t(bounce_base) * max_packed_bytes_;
    HF_CUDA_CHECK(cudaMemcpyAsync(stage_vram_base, src, size_t(count) * max_packed_bytes_,
                                  cudaMemcpyHostToDevice, stream_dma_));
    stats_.dma_bytes += size_t(count) * ld.packed_bytes;
    for (int j = 0; j < count; ++j) {
        uint8_t* b = stage_vram_base + size_t(j) * max_packed_bytes_;
        out_ptrs[j] = {b + ld.off_gate, b + ld.off_up, b + ld.off_down};
    }
    return true;
#endif
}

void Qwen4ExpMoePool::resolve_m1_slots_gpu(
    int layer_idx,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    cudaStream_t compute_stream)
{
    const auto& ld = layers_[layer_idx];
    const int E = cfg_.num_experts;
    const int K = cfg_.top_k;
    if (ingrph_cache_enabled_) {
        // 100% GPU-side in-graph dispatch: assign -> build M=1 descriptors -> fork split-join
        // __ldcs fill (stream_fill_) & O(U) CRF-LRU book (stream_book_) immediately so PCIe
        // streaming overlaps with Shared Expert + VRAM-hit compute on compute_stream!
        const hf::MappedExpertLayout& lay = ingrph_store_.layout();
        ingrph_cache_.launch_assign(layer_idx, d_topk_ids, d_topk_weights, /*M=*/1, K, compute_stream);
        moe_ingraph_build_m1_descs_kernel<<<1, 1, 0, compute_stream>>>(
            ingrph_cache_.d_hit_list(),
            ingrph_cache_.d_miss_list(),
            ingrph_cache_.bank_ptr(hf::MoeTensorKind::Gate),
            ingrph_cache_.bank_ptr(hf::MoeTensorKind::Up),
            ingrph_cache_.bank_ptr(hf::MoeTensorKind::Down),
            lay.stride(hf::MoeTensorKind::Gate),
            lay.stride(hf::MoeTensorKind::Up),
            lay.stride(hf::MoeTensorKind::Down),
            reinterpret_cast<MoeM1DescDev*>(&d_m1_desc_[0]),
            reinterpret_cast<MoeM1DescDev*>(&d_m1_desc_[1]),
            reinterpret_cast<MoeM1RouteResDev*>(d_route_res_));
        HF_CUDA_CHECK(cudaPeekAtLastError());
        ingrph_cache_.launch_fill_async(compute_stream, layer_idx);
        ingrph_cache_.launch_book_async(compute_stream);
        return;
    }
    moe_m1_resolve_slots_kernel<<<1, 1, 0, compute_stream>>>(
        d_topk_ids, d_topk_weights,
        d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
        ld.vram_base, ld.packed_bytes, ld.off_gate, ld.off_up, ld.off_down,
        K, E, tail_skip_thresh_,
        reinterpret_cast<MoeM1DescDev*>(&d_m1_desc_[0]),
        reinterpret_cast<MoeM1RouteResDev*>(d_route_res_));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void Qwen4ExpMoePool::begin_route_m1_async(int layer_idx, const float* d_x_f32, cudaStream_t compute_stream) {
    if (ingrph_cache_enabled_) return;  // zero D2H / zero host routing in InGraphMoeCache mode
    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_route_done_, 0));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_route_res_, d_route_res_, sizeof(MoeM1RouteRes),
                                  cudaMemcpyDeviceToHost, stream_dma_));
    if (cpu_miss_enabled_ && h_x_m1_ && d_x_f32 && !layers_[layer_idx].is_pinned) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_x_m1_, d_x_f32, size_t(cfg_.hidden_size) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_dma_));
    }
}

void Qwen4ExpMoePool::launch_m1_hits_gpu(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    const auto& ld = layers_[layer_idx];
    const int K = cfg_.top_k;
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int32_t* d_hit_k = &d_route_res_->hit_k;
    ggml_q::launch_ggml_moe_gate_up_silu_m1(
        ld.gate_type, ld.up_type,
        d_m1_desc_[0].gate, d_m1_desc_[0].up,
        d_x_f32, d_inter_m1_, K, H, FF, compute_stream, d_hit_k);
    ggml_q::launch_ggml_moe_down_accum_m1(
        ld.down_type,
        d_m1_desc_[0].down, d_m1_desc_[0].w,
        d_inter_m1_, d_y_out_f32, K, H, FF, /*add_to_y=*/true, compute_stream, d_hit_k);

    if (ingrph_cache_enabled_) {
        // Split-join: execute missed experts' gate+up as soon as gate+up fill finishes
        // while `down` continues streaming on stream_fill_, then join down + book!
        const int32_t* d_miss_k = &d_route_res_->miss_k;
        ingrph_cache_.wait_gu_ready(compute_stream);
        ggml_q::launch_ggml_moe_gate_up_silu_m1(
            ld.gate_type, ld.up_type,
            d_m1_desc_[1].gate, d_m1_desc_[1].up,
            d_x_f32, d_inter_m1_, K, H, FF, compute_stream, d_miss_k);
        ingrph_cache_.wait_down_ready(compute_stream);
        ggml_q::launch_ggml_moe_down_accum_m1(
            ld.down_type,
            d_m1_desc_[1].down, d_m1_desc_[1].w,
            d_inter_m1_, d_y_out_f32, K, H, FF, /*add_to_y=*/true, compute_stream, d_miss_k);
        ingrph_cache_.wait_book_ready(compute_stream);
    }
}

void Qwen4ExpMoePool::finish_m1_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    if (ingrph_cache_enabled_) return;  // all hits, fills, misses, and book already joined on GPU!
    auto& ld = layers_[layer_idx];
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int E = cfg_.num_experts;

    std::shared_lock<std::shared_mutex> reg_rlock(reg_rw_mtx_);
    struct ActiveScope {
        std::atomic<bool>& flag;
        explicit ActiveScope(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~ActiveScope() { flag.store(false, std::memory_order_relaxed); }
    } active_guard(inference_active_);

    // Wait ONLY for the 208-byte d_route_res_ D2H (GPU is concurrently running SharedExp + ALL VRAM hits!)
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma_));

    const int hit_k = h_route_res_->hit_k;
    const int miss_k = h_route_res_->miss_k;

    bool active_mask[1024] = {};
    for (int i = 0; i < hit_k; ++i) {
        const int s = h_route_res_->hit_slots[i];
        const int e = h_route_res_->hit_ids[i];
        if (e >= 0 && e < E) active_mask[e] = true;
        if (s >= 0 && s < ld.num_vram_slots) {
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
        }
        ++stats_.vram_hits;
    }

    // Fast path (~70% of layers!): ZERO misses -> GPU already executed ALL hits with ZERO CPU stall!
    if (miss_k <= 0) return;

    // Hybrid CPU execution for cold unpinned M=1 misses:
    // Avoids slow ~4-6 GB/s unpinned bounce PCIe DMA (1.9 MiB/expert) and Tier-0 VRAM eviction!
    // Once an expert misses >= 4 times, it graduates to GPU Tier-0 promotion so hot experts stay in VRAM.
    int cpu_ids[16], cpu_k = 0;
    float cpu_w[16];
    int gpu_ids[16], gpu_k = 0;
    float gpu_w[16];
    const bool allow_cpu = cpu_miss_enabled_ && !ld.is_pinned && h_x_m1_ && h_y_cpu_m1_ && d_y_cpu_m1_ && (miss_k <= 4);

    for (int i = 0; i < miss_k; ++i) {
        const int e = h_route_res_->miss_ids[i];
        const float w = h_route_res_->miss_w[i];
        if (e >= 0 && e < E) active_mask[e] = true;
        if (allow_cpu && e >= 0 && e < E && ld.ram_miss_hits[e] < 3) {
            cpu_ids[cpu_k] = e;
            cpu_w[cpu_k]   = w;
            ++cpu_k;
            ++ld.ram_miss_hits[e];
            if (ld.expert_in_ram[e]) ++stats_.ram_misses;
            else {
                ++stats_.nvme_misses;
                ld.expert_in_ram[e] = 1;
            }
        } else {
            gpu_ids[gpu_k] = e;
            gpu_w[gpu_k]   = w;
            ++gpu_k;
            if (e >= 0 && e < E) {
                ld.ram_miss_hits[e] = 0;
                if (!ld.expert_in_ram[e]) {
                    advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                           ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                           ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
                }
            }
        }
    }

    if (cpu_k > 0) {
        run_cpu_m1_misses(ld, cpu_ids, cpu_w, cpu_k);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu_m1_, h_y_cpu_m1_, size_t(H) * sizeof(float),
                                      cudaMemcpyHostToDevice, compute_stream));
        moe_add_f32_m1_kernel<<<(H + 255) / 256, 256, 0, compute_stream>>>(d_y_out_f32, d_y_cpu_m1_, H);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    if (gpu_k <= 0) return;

    int miss_slots[16];
    promote_wave_async(ld, gpu_ids, nullptr, gpu_k, active_mask, 0,
                       miss_slots, nullptr, nullptr, h_slot_upd_);
    HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, stream_dma_));
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

    // Sync GPU slot table for these gpu_k promoted slots!
    HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_, size_t(gpu_k) * sizeof(SlotUpdate),
                                  cudaMemcpyHostToDevice, compute_stream));
    moe_update_slot_map_kernel<<<1, 32, 0, compute_stream>>>(
        d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
        reinterpret_cast<const SlotUpdateDev*>(d_slot_upd_), gpu_k, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    MoeM1Desc& hm = h_m1_desc_[1];
    for (int i = 0; i < gpu_k; ++i) {
        uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
        hm.gate[i] = base + ld.off_gate;
        hm.up[i]   = base + ld.off_up;
        hm.down[i] = base + ld.off_down;
        hm.w[i]    = gpu_w[i];
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(MoeM1Desc),
                                  cudaMemcpyHostToDevice, compute_stream));
    ggml_q::launch_ggml_moe_gate_up_silu_m1(
        ld.gate_type, ld.up_type,
        d_m1_desc_[1].gate, d_m1_desc_[1].up,
        d_x_f32, d_inter_m1_, gpu_k, H, FF, compute_stream);
    ggml_q::launch_ggml_moe_down_accum_m1(
        ld.down_type,
        d_m1_desc_[1].down, d_m1_desc_[1].w,
        d_inter_m1_, d_y_out_f32, gpu_k, H, FF, /*add_to_y=*/true, compute_stream);
}

void Qwen4ExpMoePool::begin_route_async(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    cudaStream_t compute_stream)
{
    d_pending_topk_ids_ = d_topk_ids;
    d_pending_topk_w_   = d_topk_weights;
    if (ingrph_cache_enabled_ && M == 1) {
        // M=1 in-graph path keeps routing 100% on GPU (zero D2H, CUDA-Graph capturable!).
        return;
    }
    const int K = cfg_.top_k;
    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_route_done_, 0));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_, d_topk_ids, size_t(M) * size_t(K) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_,   d_topk_weights, size_t(M) * size_t(K) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream_dma_));
}

void Qwen4ExpMoePool::finish_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream,
    bool is_spec_verify)
{
    auto& ld = layers_[layer_idx];
    const int K = cfg_.top_k;
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int E = cfg_.num_experts;

    if (ingrph_cache_enabled_ && M == 1) {
        // 100% GPU-side CUDA-Graph-capturable M=1 path (zero CPU sync, zero D2H).
        if (!add_to_y) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_y_out_f32, 0, size_t(H) * sizeof(float), compute_stream));
        }
        resolve_m1_slots_gpu(layer_idx, d_pending_topk_ids_, d_pending_topk_w_, compute_stream);
        launch_m1_hits_gpu(layer_idx, d_x_f32, d_y_out_f32, compute_stream);
        return;
    }

    std::shared_lock<std::shared_mutex> reg_rlock(reg_rw_mtx_);
    struct ActiveScope {
        std::atomic<bool>& flag;
        explicit ActiveScope(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~ActiveScope() { flag.store(false, std::memory_order_relaxed); }
    } active_guard(inference_active_);

    // Wait ONLY for router D2H on stream_dma_ (compute_stream is concurrently executing Shared Expert!)
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma_));

    // ========================================================================
    // Fast Path: M == 1 Decode (overlapped Shared Expert + Hit Compute + Async DMA)
    // ========================================================================
    if (M == 1) {
        bool active_mask[1024] = {};
        int hit_slots[16], hit_k = 0;
        float hit_w[16];
        int miss_ids[16], miss_k = 0;
        float miss_w[16];

        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[k];
            if (e >= 0 && e < E) active_mask[e] = true;
            const int s = (e >= 0 && e < E) ? ld.expert_to_slot[e] : -1;
            if (s >= 0) {
                ld.slot_last_use[s] = ++step_clock_;
                ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
                hit_slots[hit_k] = s;
                hit_w[hit_k] = h_topk_w_[k];
                ++hit_k;
                ++stats_.vram_hits;
            } else if (e >= 0 && e < E) {
                miss_ids[miss_k] = e;
                miss_w[miss_k] = h_topk_w_[k];
                ++miss_k;
            }
        }

        // 1. Launch VRAM-hit experts FIRST on compute_stream (queued right behind Shared Expert!)
        bool y_initialized = add_to_y;
        if (hit_k > 0) {
            MoeM1Desc& hd = h_m1_desc_[0];
            for (int i = 0; i < hit_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(hit_slots[i]) * ld.packed_bytes;
                hd.gate[i] = base + ld.off_gate;
                hd.up[i]   = base + ld.off_up;
                hd.down[i] = base + ld.off_down;
                hd.w[i]    = hit_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[0], &hd, sizeof(MoeM1Desc),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                d_m1_desc_[0].gate, d_m1_desc_[0].up,
                d_x_f32, d_inter_m1_, hit_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                d_m1_desc_[0].down, d_m1_desc_[0].w,
                d_inter_m1_, d_y_out_f32, hit_k, H, FF, y_initialized, compute_stream);
            y_initialized = true;
        }

        // 2. Simultaneously stage & DMA all missed experts on stream_dma_!
        if (miss_k > 0) {
            // Submit parallel NVMe readahead across all cold misses first (raises NVMe queue depth!)
            for (int i = 0; i < miss_k; ++i) {
                const int e = miss_ids[i];
                if (!ld.expert_in_ram[e]) {
                    advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                           ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                           ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
                }
            }
            int miss_slots[16];
            promote_wave_async(ld, miss_ids, nullptr, miss_k, active_mask, 0, miss_slots);
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, stream_dma_));
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

            MoeM1Desc& hm = h_m1_desc_[1];
            for (int i = 0; i < miss_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
                hm.gate[i] = base + ld.off_gate;
                hm.up[i]   = base + ld.off_up;
                hm.down[i] = base + ld.off_down;
                hm.w[i]    = miss_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(MoeM1Desc),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                d_m1_desc_[1].gate, d_m1_desc_[1].up,
                d_x_f32, d_inter_m1_, miss_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                d_m1_desc_[1].down, d_m1_desc_[1].w,
                d_inter_m1_, d_y_out_f32, miss_k, H, FF, y_initialized, compute_stream);
        }
        return;
    }

    // ========================================================================
    // Prefill Path (M > 1): single pinned H2D upload of all token-expert pairs,
    // direct-quant small-M fast path (cnt <= 8), ping-pong async DMA waves!
    // ========================================================================
    if (!add_to_y) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_y_out_f32, 0, size_t(M) * size_t(H) * sizeof(float), compute_stream));
    }

    int counts[1024] = {};
    int offsets[1024] = {};
    int cursors[1024] = {};
    bool tok0_mask[1024] = {};

    // Opt-in VRAM-aware tail skipping on M>1 (prefill + speculative verify when tail_skip_thresh_ > 0)
    (void)is_spec_verify;
    if (tail_skip_thresh_ > 0.0f && !ingrph_cache_enabled_) {
        for (int m = 0; m < M; ++m) {
            int hits_m = 0;
            float hit_sum = 0.0f, total_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int e = h_topk_ids_[m * K + k];
                const float w = h_topk_w_[m * K + k];
                if (e >= 0 && e < E) {
                    total_sum += w;
                    if (ld.expert_to_slot[e] >= 0) { ++hits_m; hit_sum += w; }
                }
            }
            if (hits_m >= 4) {
                float kept_sum = hit_sum;
                bool skipped_any = false;
                for (int k = 0; k < K; ++k) {
                    const int e = h_topk_ids_[m * K + k];
                    const float w = h_topk_w_[m * K + k];
                    if (e >= 0 && e < E && ld.expert_to_slot[e] < 0) {
                        if (w < tail_skip_thresh_) {
                            h_topk_ids_[m * K + k] = -1;
                            skipped_any = true;
                        } else {
                            kept_sum += w;
                        }
                    }
                }
                if (skipped_any && kept_sum > 1e-6f) {
                    const float renorm = total_sum / kept_sum;
                    for (int k = 0; k < K; ++k) {
                        if (h_topk_ids_[m * K + k] >= 0) h_topk_w_[m * K + k] *= renorm;
                    }
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[m * K + k];
            if (e >= 0 && e < E) {
                ++counts[e];
                if (m == 0) tok0_mask[e] = true;
            }
        }
    }
    int total_pairs = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = total_pairs;
        cursors[e] = total_pairs;
        total_pairs += counts[e];
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[m * K + k];
            if (e >= 0 && e < E) {
                const int pos = cursors[e]++;
                h_all_tok_idx_[pos] = m;
                h_all_tok_w_[pos]   = h_topk_w_[m * K + k];
            }
        }
    }

    // Upload all-token index/weight tables ONLY if an individual mega-expert exceeds WMMA batch cap (>2048 pairs)
    bool has_mega_expert = false;
    for (int e = 0; e < E; ++e) {
        if (counts[e] > 2048) { has_mega_expert = true; break; }
    }
    if (total_pairs > 0 && has_mega_expert) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_all_tok_idx_, h_all_tok_idx_, size_t(total_pairs) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, compute_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_all_tok_w_,   h_all_tok_w_,   size_t(total_pairs) * sizeof(float),
                                      cudaMemcpyHostToDevice, compute_stream));
    }

    std::vector<int> hits, misses;
    if (!ingrph_cache_enabled_) {
        hits.reserve(256);
        misses.reserve(256);
        for (int e = 0; e < E; ++e) {
            if (counts[e] == 0) continue;
            if (ld.expert_to_slot[e] >= 0) hits.push_back(e);
            else                           misses.push_back(e);
        }
    }

    // Hybrid M>1 MoE Execution:
    //   - On gfx1100 RDNA3 (when gate_type==up_type and H,FF%64==0):
    //       * Small experts (cnt < 8): Expert-Grouped TILE_T=8 direct-quant FP32
    //       * Medium/Large/Mega experts (cnt >= 8): Fused Dequant-in-LDS Grouped BF16 WMMA (2 launches TOTAL!)
    //   - Fallback (CUDA / mixed gate!=up):
    //       * cnt < 16: TILE_T=8 direct-quant FP32
    //       * 16 <= cnt <= 2048: Wave-Batched cublasGemmEx BF16 WMMA
    //       * cnt > 2048: single-expert BF16 WMMA
    const bool use_fused_wmma = ggml_q::has_fused_moe_wmma() &&
                                (ld.gate_type == ld.up_type) &&
                                ((H & 63) == 0) && ((FF & 63) == 0) && (M >= 8);
    __nv_bfloat16* d_x_bf16_layer = d_scratch_bf16;
    __nv_bfloat16* d_inter_bf16_layer = d_scratch_bf16 + size_t(M) * size_t(H);
    const size_t x_bf_elems = size_t(M) * size_t(H);
    const size_t scratch_cap = (x_bf_elems + (16ULL << 20) <= (32ULL << 20)) ? (32ULL << 20) : (54ULL << 20);
    const int max_fused_pairs = std::max(1024, std::min(32000, int((scratch_cap - x_bf_elems) / size_t(FF))));
    if (use_fused_wmma) {
        ggml_q::launch_f32_to_bf16(d_x_f32, d_x_bf16_layer, size_t(M) * size_t(H), compute_stream);
    }

    auto run_expert_batch = [&](const int* exp_ids, const ExpPtrs* exp_ptrs, int n_exps) {
        if (n_exps <= 0) return;

        std::vector<std::pair<int, ExpPtrs>> small_exps;
        std::vector<std::pair<int, ExpPtrs>> wmma_exps;
        std::vector<std::pair<int, ExpPtrs>> mega_exps;
        small_exps.reserve(size_t(n_exps));
        wmma_exps.reserve(size_t(n_exps));
        const int small_cut = use_fused_wmma ? 8 : 16;
        for (int bi = 0; bi < n_exps; ++bi) {
            const int e = exp_ids[bi];
            const int cnt = counts[e];
            if (cnt <= 0) continue;
            if (cnt < small_cut)                    small_exps.emplace_back(e, exp_ptrs[bi]);
            else if (use_fused_wmma || cnt <= 2048) wmma_exps.emplace_back(e, exp_ptrs[bi]);
            else                                    mega_exps.emplace_back(e, exp_ptrs[bi]);
        }

        // 1. Small experts (cnt < 8 or 16): TILE_T=8 direct-quant, chunked to <= 12,000 pairs (< 31 MiB scratch!)
        size_t si = 0;
        while (si < small_exps.size()) {
            int num_tiles = 0, num_pairs = 0;
            size_t sj = si;
            while (sj < small_exps.size()) {
                const int cnt = counts[small_exps[sj].first];
                const int nt = (cnt + 7) / 8;
                if (num_pairs > 0 && (num_pairs + cnt > 12000 || num_tiles + nt > 4096)) break;
                num_tiles += nt;
                num_pairs += cnt;
                ++sj;
            }
            const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
            if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
            }
            const size_t off_g   = 0;
            const size_t off_u   = align_up(off_g   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_d   = align_up(off_u   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_po  = align_up(off_d   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_cnt = align_up(off_po  + size_t(num_tiles) * sizeof(int32_t), 16);
            const size_t off_tok = align_up(off_cnt + size_t(num_tiles) * sizeof(int32_t), 16);
            const size_t off_w   = align_up(off_tok + size_t(num_pairs) * sizeof(int32_t), 16);
            const size_t tot_b   = align_up(off_w   + size_t(num_pairs) * sizeof(float),   16);

            uint8_t* hb = h_desc_slab_[dh];
            void**   h_g   = reinterpret_cast<void**>(hb + off_g);
            void**   h_u   = reinterpret_cast<void**>(hb + off_u);
            void**   h_d   = reinterpret_cast<void**>(hb + off_d);
            int32_t* h_po  = reinterpret_cast<int32_t*>(hb + off_po);
            int32_t* h_cnt = reinterpret_cast<int32_t*>(hb + off_cnt);
            int32_t* h_tok = reinterpret_cast<int32_t*>(hb + off_tok);
            float*   h_w   = reinterpret_cast<float*>(hb + off_w);

            int ti = 0, pi = 0;
            for (size_t k = si; k < sj; ++k) {
                const int e = small_exps[k].first;
                const int cnt = counts[e];
                const int off = offsets[e];
                const ExpPtrs& ep = small_exps[k].second;
                void* g_ptr = ep.g;
                void* u_ptr = ep.u;
                void* d_ptr = ep.d;
                for (int t0 = 0; t0 < cnt; t0 += 8) {
                    const int tc = std::min(8, cnt - t0);
                    h_g[ti]   = g_ptr;
                    h_u[ti]   = u_ptr;
                    h_d[ti]   = d_ptr;
                    h_po[ti]  = pi;
                    h_cnt[ti] = tc;
                    ++ti;
                    for (int j = 0; j < tc; ++j) {
                        h_tok[pi] = h_all_tok_idx_[off + t0 + j];
                        h_w[pi]   = h_all_tok_w_[off + t0 + j];
                        ++pi;
                    }
                }
            }
            uint8_t* db = d_desc_slab_[dh];
            HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));
            ++desc_batch_idx_;

            // Note: keep d_x_bf16_layer intact when use_fused_wmma is active!
            float* inter_batch = reinterpret_cast<float*>(use_fused_wmma ? d_inter_bf16_layer : d_scratch_bf16);
            ggml_q::launch_ggml_moe_grouped_gate_up_silu(
                ld.gate_type, ld.up_type,
                reinterpret_cast<void* const*>(db + off_g),
                reinterpret_cast<void* const*>(db + off_u),
                reinterpret_cast<const int32_t*>(db + off_po),
                reinterpret_cast<const int32_t*>(db + off_cnt),
                reinterpret_cast<const int32_t*>(db + off_tok),
                d_x_f32, inter_batch, num_tiles, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_grouped_down_accum(
                ld.down_type,
                reinterpret_cast<void* const*>(db + off_d),
                reinterpret_cast<const int32_t*>(db + off_po),
                reinterpret_cast<const int32_t*>(db + off_cnt),
                reinterpret_cast<const int32_t*>(db + off_tok),
                reinterpret_cast<const float*>(db + off_w),
                inter_batch, d_y_out_f32, num_tiles, H, FF, compute_stream);
            si = sj;
        }

        // 2a. Fused Dequant-in-LDS Grouped BF16 WMMA MoE (gfx1100: ALL experts in 2 launches TOTAL!)
        if (use_fused_wmma && !wmma_exps.empty()) {
            size_t wi = 0;
            while (wi < wmma_exps.size()) {
                int B = 0, total_p = 0;
                size_t wj = wi;
                while (wj < wmma_exps.size() && B < 512) {
                    const int cnt = counts[wmma_exps[wj].first];
                    if (B > 0 && total_p + cnt > max_fused_pairs) break;
                    ++B;
                    total_p += cnt;
                    ++wj;
                }
                const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
                if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                    HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
                }
                const size_t off_g   = 0;
                const size_t off_u   = align_up(off_g   + size_t(B) * sizeof(void*),   16);
                const size_t off_d   = align_up(off_u   + size_t(B) * sizeof(void*),   16);
                const size_t off_po  = align_up(off_d   + size_t(B) * sizeof(void*),   16);
                const size_t off_cnt = align_up(off_po  + size_t(B) * sizeof(int32_t), 16);
                const size_t off_tok = align_up(off_cnt + size_t(B) * sizeof(int32_t), 16);
                const size_t off_w   = align_up(off_tok + size_t(total_p) * sizeof(int32_t), 16);
                const size_t tot_b   = align_up(off_w   + size_t(total_p) * sizeof(float),   16);

                uint8_t* hb = h_desc_slab_[dh];
                void**   h_g   = reinterpret_cast<void**>(hb + off_g);
                void**   h_u   = reinterpret_cast<void**>(hb + off_u);
                void**   h_d   = reinterpret_cast<void**>(hb + off_d);
                int32_t* h_po  = reinterpret_cast<int32_t*>(hb + off_po);
                int32_t* h_cnt = reinterpret_cast<int32_t*>(hb + off_cnt);
                int32_t* h_tok = reinterpret_cast<int32_t*>(hb + off_tok);
                float*   h_w   = reinterpret_cast<float*>(hb + off_w);

                int pi = 0;
                for (int b = 0; b < B; ++b) {
                    const int e = wmma_exps[wi + size_t(b)].first;
                    const int cnt = counts[e];
                    const int off = offsets[e];
                    const ExpPtrs& ep = wmma_exps[wi + size_t(b)].second;
                    h_g[b]   = ep.g;
                    h_u[b]   = ep.u;
                    h_d[b]   = ep.d;
                    h_po[b]  = pi;
                    h_cnt[b] = cnt;
                    std::memcpy(h_tok + pi, h_all_tok_idx_ + off, size_t(cnt) * sizeof(int32_t));
                    std::memcpy(h_w   + pi, h_all_tok_w_   + off, size_t(cnt) * sizeof(float));
                    pi += cnt;
                }
                uint8_t* db = d_desc_slab_[dh];
                HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
                HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));
                ++desc_batch_idx_;

                ggml_q::launch_ggml_moe_fused_wmma(
                    ld.gate_type, ld.up_type, ld.down_type,
                    reinterpret_cast<void* const*>(db + off_g),
                    reinterpret_cast<void* const*>(db + off_u),
                    reinterpret_cast<void* const*>(db + off_d),
                    reinterpret_cast<const int32_t*>(db + off_po),
                    reinterpret_cast<const int32_t*>(db + off_cnt),
                    B,
                    reinterpret_cast<const int32_t*>(db + off_tok),
                    reinterpret_cast<const float*>(db + off_w),
                    d_x_bf16_layer, d_inter_bf16_layer, d_y_out_f32, H, FF, compute_stream);
                wi = wj;
            }
            return;
        }

        // 2b. Fallback Wave-Batched cublasGemmEx BF16 WMMA (CUDA / non-gfx11)
        size_t wi = 0;
        while (wi < wmma_exps.size()) {
            int B = 0, total_p = 0;
            size_t wj = wi;
            while (wj < wmma_exps.size() && B < 12) {
                const int cnt = counts[wmma_exps[wj].first];
                if (B > 0 && total_p + cnt > 2048) break;
                ++B;
                total_p += cnt;
                ++wj;
            }
            const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
            if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
            }
            const size_t off_g   = 0;
            const size_t off_u   = align_up(off_g   + size_t(B) * sizeof(void*),   16);
            const size_t off_d   = align_up(off_u   + size_t(B) * sizeof(void*),   16);
            const size_t off_tok = align_up(off_d   + size_t(B) * sizeof(void*),   16);
            const size_t off_w   = align_up(off_tok + size_t(total_p) * sizeof(int32_t), 16);
            const size_t tot_b   = align_up(off_w   + size_t(total_p) * sizeof(float),   16);

            uint8_t* hb = h_desc_slab_[dh];
            void**   h_g   = reinterpret_cast<void**>(hb + off_g);
            void**   h_u   = reinterpret_cast<void**>(hb + off_u);
            void**   h_d   = reinterpret_cast<void**>(hb + off_d);
            int32_t* h_tok = reinterpret_cast<int32_t*>(hb + off_tok);
            float*   h_w   = reinterpret_cast<float*>(hb + off_w);

            int h_po[16], h_cnt[16];
            int pi = 0;
            for (int b = 0; b < B; ++b) {
                const int e = wmma_exps[wi + size_t(b)].first;
                const int cnt = counts[e];
                const int off = offsets[e];
                const ExpPtrs& ep = wmma_exps[wi + size_t(b)].second;
                h_g[b]   = ep.g;
                h_u[b]   = ep.u;
                h_d[b]   = ep.d;
                h_po[b]  = pi;
                h_cnt[b] = cnt;
                std::memcpy(h_tok + pi, h_all_tok_idx_ + off, size_t(cnt) * sizeof(int32_t));
                std::memcpy(h_w   + pi, h_all_tok_w_   + off, size_t(cnt) * sizeof(float));
                pi += cnt;
            }
            uint8_t* db = d_desc_slab_[dh];
            HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));
            ++desc_batch_idx_;

            ggml_q::launch_ggml_moe_batched_wmma(
                ld.gate_type, ld.up_type, ld.down_type,
                reinterpret_cast<void* const*>(db + off_g),
                reinterpret_cast<void* const*>(db + off_u),
                reinterpret_cast<void* const*>(db + off_d),
                h_po, h_cnt, B, total_p,
                reinterpret_cast<const int32_t*>(db + off_tok),
                reinterpret_cast<const float*>(db + off_w),
                d_x_f32, d_y_out_f32, H, FF, d_scratch_bf16, cublas, compute_stream);
            wi = wj;
        }

        // 3. Mega experts (cnt > 2048): single-expert BF16 WMMA fallback
        for (const auto& [e, ep] : mega_exps) {
            const int cnt = counts[e];
            const int off = offsets[e];
            ggml_q::launch_ggml_moe_expert_multi_m(
                ld.gate_type, ep.g,
                ld.up_type,   ep.u,
                ld.down_type, ep.d,
                d_x_f32, d_y_out_f32, d_all_tok_idx_ + off, d_all_tok_w_ + off, cnt, H, FF,
                d_scratch_bf16, d_scratch_f32, cublas, compute_stream);
        }
    };

    if (ingrph_cache_enabled_) {
        const hf::MappedExpertLayout& lay = ingrph_store_.layout();
        const size_t bank_gs = lay.stride(hf::MoeTensorKind::Gate);
        const size_t bank_us = lay.stride(hf::MoeTensorKind::Up);
        const size_t bank_ds = lay.stride(hf::MoeTensorKind::Down);
        uint8_t* bank_g = ingrph_cache_.bank_ptr(hf::MoeTensorKind::Gate);
        uint8_t* bank_u = ingrph_cache_.bank_ptr(hf::MoeTensorKind::Up);
        uint8_t* bank_d = ingrph_cache_.bank_ptr(hf::MoeTensorKind::Down);

        // Snapshot this layer's authoritative GPU slot map (E * 4 bytes, e.g. 2 KiB).
        int32_t* h_lay_map = h_slot_sync_ + size_t(layer_idx) * size_t(E);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_lay_map,
            ingrph_cache_.d_map() + size_t(layer_idx) * size_t(E),
            size_t(E) * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

        std::vector<int> ig_hits, ig_misses;
        ig_hits.reserve(256);
        ig_misses.reserve(256);
        for (int e = 0; e < E; ++e) {
            if (counts[e] == 0) continue;
            if (h_lay_map[e] >= 0) ig_hits.push_back(e);
            else                   ig_misses.push_back(e);
        }

        // 1. Run resident VRAM-bank hits directly (zero H2D!).
        if (!ig_hits.empty()) {
            std::vector<ExpPtrs> hit_ptrs(ig_hits.size());
            for (size_t i = 0; i < ig_hits.size(); ++i) {
                const int e = ig_hits[i];
                const size_t s = size_t(h_lay_map[e]);
                hit_ptrs[i] = {bank_g + s * bank_gs, bank_u + s * bank_us, bank_d + s * bank_ds};
                m_gt_1_hits_ += uint64_t(counts[e]);
            }
            run_expert_batch(ig_hits.data(), hit_ptrs.data(), int(ig_hits.size()));
        }

        if (ig_misses.empty()) return;

        // 2. Partition misses: promote top-hot misses via InGraphMoeCache (keeps post-prefill
        //    decode warm & d_map/CRF-LRU 100% coherent), stream bulk misses via zero-bounce
        //    pinned DMA straight from MappedHostExpertStore into d_stage_vram_.
        const int chunk_cap = std::min(32, std::max(1, ingrph_num_slots_ / 2));
        std::vector<int> promote_misses, stage_misses;
        if (d_stage_vram_ != nullptr) {
            std::sort(ig_misses.begin(), ig_misses.end(), [&](int a, int b) {
                return counts[a] > counts[b];
            });
            const int max_prom = is_spec_verify
                ? chunk_cap
                : std::min(chunk_cap, std::max(8, std::min(32, ingrph_num_slots_ / 4)));
            const size_t n_prom = std::min(ig_misses.size(), size_t(max_prom));
            promote_misses.assign(ig_misses.begin(), ig_misses.begin() + ptrdiff_t(n_prom));
            stage_misses.assign(ig_misses.begin() + ptrdiff_t(n_prom), ig_misses.end());
        } else {
            promote_misses = std::move(ig_misses);
        }

        // 2a. Stream bulk misses through ping-pong d_stage_vram_ directly from pinned host slab
        //     (ZERO CPU bounce memcpy, ZERO VRAM bank eviction!).
        int staged_waves = 0;
        for (size_t i = 0; i < stage_misses.size(); i += size_t(WAVE_SLOTS), ++staged_waves) {
            const size_t wave = std::min(size_t(WAVE_SLOTS), stage_misses.size() - i);
            const int half = staged_waves & 1;
            uint8_t* stage_base = d_stage_vram_ + size_t(half * WAVE_SLOTS) * max_packed_bytes_;
            if (staged_waves >= 2) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[half], 0));
            }
            ExpPtrs wave_ptrs[WAVE_SLOTS];
            for (size_t j = 0; j < wave; ++j) {
                const int e = stage_misses[i + j];
                uint8_t* dst = stage_base + j * max_packed_bytes_;
                const uint8_t* hg = ingrph_store_.host_expert_ptr(layer_idx, e, hf::MoeTensorKind::Gate);
                const uint8_t* hu = ingrph_store_.host_expert_ptr(layer_idx, e, hf::MoeTensorKind::Up);
                const uint8_t* hd = ingrph_store_.host_expert_ptr(layer_idx, e, hf::MoeTensorKind::Down);
                HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_gate, hg, ld.gate_bytes,
                                              cudaMemcpyHostToDevice, stream_dma_));
                HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_up,   hu, ld.up_bytes,
                                              cudaMemcpyHostToDevice, stream_dma_));
                HF_CUDA_CHECK(cudaMemcpyAsync(dst + ld.off_down, hd, ld.down_bytes,
                                              cudaMemcpyHostToDevice, stream_dma_));
                wave_ptrs[j] = {dst + ld.off_gate, dst + ld.off_up, dst + ld.off_down};
                m_gt_1_misses_ += uint64_t(counts[e]);
                m_gt_1_dma_bytes_ += ld.gate_bytes + ld.up_bytes + ld.down_bytes;
            }
            HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], stream_dma_));
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
            run_expert_batch(stage_misses.data() + i, wave_ptrs, int(wave));
            HF_CUDA_CHECK(cudaEventRecord(ev_stage_free_[half], compute_stream));
        }
        if (staged_waves > 0) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[0], 0));
            if (staged_waves >= 2) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[1], 0));
            }
        }

        // 2b. Promote hot misses through InGraphMoeCache itself (chunked <= chunk_cap <= slots/2)
        //     so d_map, owner tables, and 8-class CRF-LRU stay 100% authoritative and race-free.
        for (size_t i = 0; i < promote_misses.size(); i += size_t(chunk_cap)) {
            const int chunk = int(std::min(size_t(chunk_cap), promote_misses.size() - i));
            for (int j = 0; j < chunk; ++j) {
                h_prom_ids_[j] = promote_misses[i + size_t(j)];
                h_prom_w_[j]   = 1.0f;
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prom_ids_, h_prom_ids_, size_t(chunk) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prom_w_, h_prom_w_, size_t(chunk) * sizeof(float),
                                          cudaMemcpyHostToDevice, compute_stream));
            ingrph_cache_.launch_assign(layer_idx, d_prom_ids_, d_prom_w_, /*M=*/chunk, /*K=*/1, compute_stream);
            ingrph_cache_.launch_fill_async(compute_stream, layer_idx);
            ingrph_cache_.launch_book_async(compute_stream);
            ingrph_cache_.wait_down_ready(compute_stream);
            ingrph_cache_.wait_book_ready(compute_stream);

            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_lay_map,
                ingrph_cache_.d_map() + size_t(layer_idx) * size_t(E),
                size_t(E) * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

            ExpPtrs prom_ptrs[WAVE_SLOTS];
            for (int j = 0; j < chunk; ++j) {
                const int e = promote_misses[i + size_t(j)];
                const size_t s = size_t(h_lay_map[e]);
                prom_ptrs[j] = {bank_g + s * bank_gs, bank_u + s * bank_us, bank_d + s * bank_ds};
            }
            run_expert_batch(promote_misses.data() + i, prom_ptrs, chunk);
        }
        return;
    }

    uint64_t in_flight_since = step_clock_ + 1;

    // 0. Issue layer-wide NVMe readahead for ALL cold misses immediately (saturates NVMe queue depth while hits run!)
    for (int e : misses) {
        if (!ld.expert_in_ram[e]) {
            advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                   ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                   ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
        }
    }

    // 1. Run ALL VRAM-hit experts together, overlapping Miss Wave 0 PCIe DMA in parallel!
    bool hits_mask[1024] = {};
    if (!hits.empty()) {
        std::vector<ExpPtrs> hit_ptrs(hits.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            const int e = hits[i];
            hits_mask[e] = true;
            const int s = ld.expert_to_slot[e];
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + uint32_t(counts[e]), 64u);
            stats_.vram_hits += uint64_t(counts[e]);
            uint8_t* b = ld.vram_base + size_t(s) * ld.packed_bytes;
            hit_ptrs[i] = {b + ld.off_gate, b + ld.off_up, b + ld.off_down};
        }
        run_expert_batch(hits.data(), hit_ptrs.data(), int(hits.size()));
    }

    // 2. Stream cold misses in ping-pong waves of WAVE_SLOTS (32)!
    //    - If Tier-0 still has empty slots (cold startup), fill them via promote_wave_async.
    //    - On new-topic prefill (M >= 64) when Tier-0 is full, selectively promote only top hot
    //      misses (cnt >= max(8, M/32), capped at 16/layer) so subsequent decode stays >95% hit,
    //      while streaming all remaining misses through d_stage_vram_ with ZERO eviction stalls!
    int empty_slots = 0;
    for (int s = 0; s < ld.num_vram_slots; ++s) {
        if (ld.slot_to_expert[s] < 0) ++empty_slots;
    }

    std::vector<int> promote_misses, stage_misses;
    if (d_stage_vram_ != nullptr && !is_spec_verify) {
        const int hot_cut = std::max(4, M / 64);
        const int max_evict_prom = (empty_slots == 0) ? std::min(32, std::max(8, ld.num_vram_slots / 6)) : 0;
        const int total_prom_cap = empty_slots + max_evict_prom;
        promote_misses.reserve(size_t(std::min<int>(int(misses.size()), total_prom_cap)));
        stage_misses.reserve(misses.size());
        for (int e : misses) {
            if (int(promote_misses.size()) < empty_slots ||
                (counts[e] >= hot_cut && int(promote_misses.size()) < total_prom_cap)) {
                promote_misses.push_back(e);
            } else {
                stage_misses.push_back(e);
            }
        }
    } else {
        promote_misses = misses;
    }

    bool promoted_any = false;
    bool bounce_busy[2] = {false, false};
    int wave_idx = 0;

    // 2a. Stream cold/bulk misses through shared 2 x 32 ping-pong VRAM staging ring (ZERO Tier-0 stall!)
    int staged_waves = 0;
    for (size_t i = 0; i < stage_misses.size(); i += size_t(WAVE_SLOTS), ++wave_idx, ++staged_waves) {
        const size_t wave = std::min(size_t(WAVE_SLOTS), stage_misses.size() - i);
        const int half = staged_waves & 1;
        if (bounce_busy[half]) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
            bounce_busy[half] = false;
        }
        uint8_t* stage_base = d_stage_vram_ + size_t(half * WAVE_SLOTS) * max_packed_bytes_;
        if (staged_waves >= 2) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[half], 0));
        }
        ExpPtrs wave_ptrs[WAVE_SLOTS];
        const bool used_b = stage_wave_async(ld, stage_misses.data() + i, int(wave), half * WAVE_SLOTS, stage_base, wave_ptrs);
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], stream_dma_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
        bounce_busy[half] = used_b;

        run_expert_batch(stage_misses.data() + i, wave_ptrs, int(wave));
        HF_CUDA_CHECK(cudaEventRecord(ev_stage_free_[half], compute_stream));
    }

    // Ensure next layer's Wave 0/1 DMAs wait on GPU-side for this layer's staging waves to finish!
    if (staged_waves > 0) {
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[0], 0));
        if (staged_waves >= 2) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_stage_free_[1], 0));
        }
    }

    // 2b. Promote cold-startup or top-hot misses into Tier-0 LRU
    for (size_t i = 0; i < promote_misses.size(); i += size_t(WAVE_SLOTS), ++wave_idx) {
        const size_t wave = std::min(size_t(WAVE_SLOTS), promote_misses.size() - i);
        const int half = wave_idx & 1;
        if (bounce_busy[half]) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
            bounce_busy[half] = false;
        }
        bool wave_mask[1024] = {};
        if (wave_idx == 0 && int(hits.size()) + int(wave) <= ld.num_vram_slots) {
            std::memcpy(wave_mask, hits_mask, sizeof(wave_mask));
        }
        int wave_cnts[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            wave_mask[promote_misses[i + j]] = true;
            wave_cnts[j] = counts[promote_misses[i + j]];
        }
        int slots[WAVE_SLOTS];
        promote_wave_async(ld, promote_misses.data() + i, wave_cnts, int(wave),
                           wave_mask, half * WAVE_SLOTS, slots,
                           &in_flight_since, compute_stream);
        promoted_any = true;
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], stream_dma_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
        bounce_busy[half] = true;
        ExpPtrs prom_ptrs[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            uint8_t* b = ld.vram_base + size_t(slots[j]) * ld.packed_bytes;
            prom_ptrs[j] = {b + ld.off_gate, b + ld.off_up, b + ld.off_down};
        }
        run_expert_batch(promote_misses.data() + i, prom_ptrs, int(wave));
    }

    // Sync GPU-side d_expert_to_slot_ for this layer once after all promotions (disjoint pinned slice, ZERO sync!)
    if (promoted_any) {
        int32_t* h_lay = h_slot_sync_ + size_t(layer_idx) * size_t(E);
        std::memcpy(h_lay, ld.expert_to_slot.data(), size_t(E) * sizeof(int32_t));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
                                      h_lay, size_t(E) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, compute_stream));
    }
}

void Qwen4ExpMoePool::forward_layer(
    int layer_idx,
    const float* d_x_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream)
{
    begin_route_async(d_topk_ids, d_topk_weights, M, compute_stream);
    finish_layer(layer_idx, d_x_f32, d_y_out_f32, M, add_to_y,
                 d_scratch_bf16, d_scratch_f32, cublas, compute_stream);
}

} // namespace qwen4exp
} // namespace hf
