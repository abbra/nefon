#pragma once

#include "gguf_loader.hpp"
#include "in_graph_moe_cache.cuh"
#include "mapped_host_store.cuh"
#include "qwen4exp_config.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace hf {
namespace qwen4exp {

struct MoeCacheStats {
    uint64_t vram_hits   = 0;
    uint64_t ram_misses  = 0;
    uint64_t nvme_misses = 0;
    uint64_t dma_bytes   = 0;
    size_t vram_bytes    = 0;
    size_t ram_bytes     = 0;
    size_t nvme_bytes    = 0;
    int total_experts    = 0;
    int vram_slots       = 0;
    int ram_experts      = 0;
};

// Three-Tier MoE Expert Pool for Qwen3.8-Flash-Next (48 layers x 512 experts):
//   Tier 0 (VRAM):     Dynamic per-layer LRU hot-expert cache in GPU GDDR6 (960 GB/s hits).
//   Tier 1 (Host RAM): Packed contiguous [gate|up|down] expert blocks in host RAM (zero disk I/O).
//   Tier 2 (NVMe mmap):Direct fallback into mmap'd GGUF shards when model exceeds host RAM budget.
// Uses a pinned bounce ring + dedicated async DMA stream overlapped with GPU compute!
class Qwen4ExpMoePool {
public:
    Qwen4ExpMoePool() = default;
    ~Qwen4ExpMoePool();

    Qwen4ExpMoePool(const Qwen4ExpMoePool&) = delete;
    Qwen4ExpMoePool& operator=(const Qwen4ExpMoePool&) = delete;

    // Initialize 3-tier pool from already-opened GgufLoader.
    // vram_base / vram_bytes: GPU memory slice dedicated to the Tier-0 dynamic expert cache.
    // ram_budget_bytes: host RAM budget for Tier-1 packed experts (0 = auto-detect safe limit).
    // enable_ingraph_cache: opt-in GPU-managed zero-copy InGraphMoeCache (also toggled via
    //   NEFON_QWEN4EXP_INGRAPH_CACHE=1|0; defaults to false = legacy 3-tier bounce path).
    void init(const GgufLoader& gguf,
              const Qwen4ExpConfig& cfg,
              void* vram_base,
              size_t vram_bytes,
              size_t ram_budget_bytes,
              bool enable_ingraph_cache = false,
              int fill_ctas = 4);

    void release();

    bool ingraph_enabled() const { return ingrph_cache_enabled_; }
    bool ingraph_zero_copy() const { return ingrph_cache_enabled_ && ingrph_store_.zero_copy_mapped(); }
    hf::InGraphMoeCache& ingrph_cache_ref() { return ingrph_cache_; }
    const hf::InGraphMoeCache& ingrph_cache_ref() const { return ingrph_cache_; }

    // Zero-sync M=1 GPU-side slot resolution API (100% HIP-Graph capturable!):
    //   1. resolve_m1_slots_gpu()    — GPU partitions top-K into VRAM hits vs misses into d_m1_desc_[0] & d_route_res_
    //   2. begin_route_m1_async()    — 208-byte D2H of d_route_res_ -> h_route_res_ on stream_dma_
    //   3. launch_m1_hits_gpu()      — GPU runs ALL VRAM-hit experts immediately (0 CPU wait!)
    //   4. finish_m1_layer()         — CPU updates LRU & handles miss_k > 0 (0-overhead return when miss_k == 0!)
    void resolve_m1_slots_gpu(
        int layer_idx,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        cudaStream_t compute_stream);

    void begin_route_m1_async(int layer_idx, const float* d_x_f32, cudaStream_t compute_stream);

    void launch_m1_hits_gpu(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        cudaStream_t compute_stream);

    void finish_m1_layer(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        cudaStream_t compute_stream);

    // Split API for M > 1 (prefill & M=2..7 speculative verification):
    void begin_route_async(
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        cudaStream_t compute_stream);

    void finish_layer(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        int M,
        bool add_to_y,
        __nv_bfloat16* d_scratch_bf16,
        float* d_scratch_f32,
        cublasHandle_t cublas,
        cudaStream_t compute_stream,
        bool is_spec_verify = false);

    // Opt-in VRAM-aware sparse tail skipping (default 0.0f = 100% lossless):
    // When > 0, cold VRAM-miss experts with normalized weight < thresh are skipped (keeping >= 4 hits)
    // and the remaining active experts' weights are renormalized.
    void set_tail_skip_thresh(float thresh) { tail_skip_thresh_ = thresh; }
    float tail_skip_thresh() const { return tail_skip_thresh_; }

    // Convenience wrapper calling begin_route_async() + finish_layer().
    void forward_layer(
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
        cudaStream_t compute_stream);

    MoeCacheStats stats() const;
    void reset_counters();

private:
    struct LayerDesc {
        uint32_t gate_type = 0, up_type = 0, down_type = 0;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t off_gate = 0, off_up = 0, off_down = 0;
        size_t packed_bytes = 0; // align256(gate) + align256(up) + align256(down)

        // Tier 2 (NVMe mmap raw pointers into GgufLoader shards)
        const uint8_t* mmap_gate = nullptr;
        const uint8_t* mmap_up   = nullptr;
        const uint8_t* mmap_down = nullptr;

        // Tier 1 (Zero-duplication OS page-cache + optional read-only hipHostRegister tracking)
        std::vector<uint8_t> expert_in_ram;    // [num_experts] -> 1 once touched or prefetched into host RAM
        std::vector<uint16_t> ram_miss_hits;   // [num_experts] -> M=1 unpinned CPU miss counter (promotes to VRAM when hot)
        bool is_pinned = false;                // true once gate/up/down are hipHostRegister'd in GTT

        // Tier 0 (VRAM frequency-protected LRU cache for this layer)
        uint8_t* vram_base = nullptr;
        int num_vram_slots = 0;
        std::vector<int32_t> expert_to_slot; // [num_experts] -> slot or -1
        std::vector<int32_t> slot_to_expert; // [num_vram_slots] -> expert_id or -1
        std::vector<uint64_t> slot_last_use; // [num_vram_slots]
        std::vector<uint32_t> slot_freq;     // [num_vram_slots] LFU-protected hit count
        uint64_t evict_count = 0;
    };

    struct SlotUpdate {
        int32_t old_e;
        int32_t new_e;
        int32_t slot;
    };

    struct MoeM1RouteRes {
        int32_t hit_k;
        int32_t miss_k;
        int32_t hit_slots[16];
        int32_t hit_ids[16];
        int32_t miss_ids[16];
        float   miss_w[16];
    };

    // Promote a batch of `count` missed experts in parallel (OpenMP host copy into disjoint bounce slots
    // + async PCIe H2D DMA on stream_dma_) with frequency-protected LRU eviction.
    void promote_wave_async(
        LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
        const bool* active_mask, int bounce_base, int* out_slots,
        uint64_t* in_flight_since_clock = nullptr,
        cudaStream_t compute_stream = nullptr,
        SlotUpdate* out_updates = nullptr);

    struct ExpPtrs {
        uint8_t* g = nullptr;
        uint8_t* u = nullptr;
        uint8_t* d = nullptr;
    };

    // Stage `count` missed experts into the shared ping-pong VRAM staging ring (ZERO Tier-0 eviction stalls!)
    // Populates `out_ptrs[0..count-1]` and returns true if h_bounce_ was used.
    bool stage_wave_async(
        LayerDesc& ld, const int* miss_ids, int count,
        int bounce_base, uint8_t* stage_vram_base, ExpPtrs* out_ptrs);

    std::vector<std::pair<void*, size_t>> registered_mmap_;
    std::mutex reg_mtx_;
    std::shared_mutex reg_rw_mtx_;

    Qwen4ExpConfig cfg_;
    std::vector<LayerDesc> layers_;
    MoeCacheStats stats_;
    uint64_t step_clock_ = 0;
    uint64_t desc_batch_idx_ = 0;
    float tail_skip_thresh_ = 0.0f;

    // GPU-side slot lookup table [L, E]
    int32_t* d_expert_to_slot_ = nullptr; // [L * E] device
    SlotUpdate* h_slot_upd_    = nullptr; // [WAVE_SLOTS] pinned
    SlotUpdate* d_slot_upd_    = nullptr; // [WAVE_SLOTS] device
    int32_t* h_slot_sync_      = nullptr; // [L * E] pinned for M>1 table sync
    MoeM1RouteRes* h_route_res_ = nullptr; // [1] pinned
    MoeM1RouteRes* d_route_res_ = nullptr; // [1] device

    // Zero-duplication Tier-1 Host RAM background prefetcher (MADV_WILLNEED on mmap MoE tensors)
    size_t ram_budget_bytes_ = 0;
    std::atomic<bool> stop_prefetch_{false};
    std::atomic<bool> inference_active_{false};
    std::atomic<size_t> ram_prefetched_bytes_{0};
    std::thread prefetch_thread_;

    // Async DMA infrastructure + ping-pong pinned host bounce ring (2 x 32 slots = 64)
    static constexpr int WAVE_SLOTS   = 32;
    static constexpr int BOUNCE_SLOTS = 64;
    static constexpr int DESC_RING    = 16;
    size_t max_packed_bytes_ = 0;
    uint8_t* h_bounce_ = nullptr;     // BOUNCE_SLOTS * max_packed_bytes_ pinned host memory
    uint8_t* d_stage_vram_ = nullptr; // BOUNCE_SLOTS * max_packed_bytes_ shared VRAM ping-pong ring (from arena)
    cudaStream_t stream_dma_     = nullptr;
    cudaEvent_t ev_route_done_     = nullptr;
    cudaEvent_t ev_dma_done_       = nullptr;
    cudaEvent_t ev_compute_busy_   = nullptr;
    cudaEvent_t ev_bounce_done_[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage_free_[2]  = {nullptr, nullptr};
    cudaEvent_t ev_desc_h2d_[DESC_RING] = {};

    // Small pinned host + device transfer buffers for routing, M=1 pointers, and batched M>1 descriptors
    struct MoeM1Desc {
        void* gate[16];
        void* up[16];
        void* down[16];
        float w[16];
    };
    int32_t*   h_topk_ids_    = nullptr;
    float*     h_topk_w_      = nullptr;
    MoeM1Desc* h_m1_desc_     = nullptr; // [2] hit + miss halves (1 H2D copy per half!)
    MoeM1Desc* d_m1_desc_     = nullptr; // [2]
    float*     d_inter_m1_    = nullptr; // [K, FF]
    int32_t* h_all_tok_idx_ = nullptr; // [max_m_route * K] pinned
    float*   h_all_tok_w_   = nullptr; // [max_m_route * K] pinned
    int32_t* d_all_tok_idx_ = nullptr; // [max_m_route * K] device
    float*   d_all_tok_w_   = nullptr; // [max_m_route * K] device

    // 16-slot single-copy contiguous descriptor slabs for M>1 grouped MoE (1 H2D copy/batch, zero stalls!)
    size_t   desc_slab_bytes_ = 0;
    uint8_t* h_desc_slab_[DESC_RING] = {};
    uint8_t* d_desc_slab_[DESC_RING] = {};

    // Hybrid CPU M=1 unpinned-miss execution (12-thread persistent spin/condvar pool, 10 KiB H2D vs 1.9 MiB PCIe!)
    static constexpr int CPU_MOE_WORKERS = 12;
    bool   cpu_miss_enabled_ = false;
    float* h_x_m1_           = nullptr; // [H] pinned host copy of M=1 input
    float* h_y_cpu_m1_       = nullptr; // [H] pinned host output from CPU misses
    float* d_y_cpu_m1_       = nullptr; // [H] device buffer added into d_y_out_f32
    std::vector<float> h_inter_cpu_;    // [16 * FF] intermediate activations for CPU misses

    struct CpuMoeJob {
        int phase = 0; // 1 = gate+up+silu, 2 = down+accum
        uint32_t gate_type = 0, up_type = 0, down_type = 0;
        const void* gate_ptrs[16] = {};
        const void* up_ptrs[16]   = {};
        const void* down_ptrs[16] = {};
        float weights[16]         = {};
        int num_experts = 0;
        int H = 0, FF = 0;
    };
    CpuMoeJob cpu_job_;
    std::vector<std::thread> cpu_workers_;
    std::mutex cpu_mtx_;
    std::condition_variable cpu_cv_;
    std::atomic<uint64_t> cpu_gen_{0};
    std::atomic<int>      cpu_done_{0};
    std::atomic<bool>     cpu_stop_{false};
    void start_cpu_pool();
    void stop_cpu_pool();
    void run_cpu_m1_misses(const LayerDesc& ld, const int* miss_ids, const float* miss_w, int count);

    // Opt-in CUDA-Graph-capturable In-Graph Zero-Copy MoE Cache (shares Tier-0 arena slice).
    bool                      ingrph_cache_enabled_ = false;
    hf::MappedHostExpertStore ingrph_store_;
    hf::InGraphMoeCache       ingrph_cache_;
    int                       ingrph_num_slots_     = 0;
    size_t                    ingrph_bank_bytes_    = 0;
    const int32_t*            d_pending_topk_ids_   = nullptr;
    const float*              d_pending_topk_w_     = nullptr;
    int32_t*                  h_prom_ids_           = nullptr;
    int32_t*                  d_prom_ids_           = nullptr;
    float*                    h_prom_w_             = nullptr;
    float*                    d_prom_w_             = nullptr;
    uint64_t                  m_gt_1_hits_          = 0;
    uint64_t                  m_gt_1_misses_        = 0;
    uint64_t                  m_gt_1_dma_bytes_     = 0;
};

} // namespace qwen4exp
} // namespace hf
