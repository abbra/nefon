#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "prefix_hash.hpp"
#include "prefix_disk_spill.hpp"
#include "prefix_spill_compact.hpp"
#include "photon_adapter.cuh" // Tier2ColdKvPool (Tier-2 aware capture/restore)

namespace hf {

// Pure C++20 BLAKE3-128 rolling prefix hash over 2,048-token blocks
Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count);

// 24 GiB 2MB-HugePage Host DRAM Prefix Imprint Ring Cache
// Stores deduplicated 2,048-token QSA KV chunks (22.5 MiB each) + 61.56 MiB recurrent
// state imprints (30x GDN FP32 + 30x GDN conv + 1x PLE conv + 10x QSA idx_raw).
// Restores a 64K-token prefix in <= 35 ms via overlapped contiguous PCIe Gen4 DMA + GPU scatter!
class PrefixRingCache {
public:
    static constexpr int BLOCK_TOKENS = 2048; // 8 QSA pages of 256 tokens
    static constexpr int BLOCK_PAGES  = BLOCK_TOKENS / QsaPagedKvCache::PAGE_SIZE; // 8
    static constexpr int BLOCK_IDX_BLKS = BLOCK_TOKENS / ModelConfig::QSA_IDX_COMPRESS; // 512

    // Per-2048-token QSA KV packed blob across all 10 layers:
    //   K_int8:   10 * 2048 * 2 * 256 * 1 = 10,485,760 B
    //   V_int8:   10 * 2048 * 2 * 256 * 1 = 10,485,760 B
    //   K_scale:  10 * 2048 * 2 * 8   * 2 =    655,360 B
    //   V_scale:  10 * 2048 * 2 * 8   * 2 =    655,360 B
    //   idx_pool: 10 *  512 * 128     * 2 =  1,310,720 B
    //   Total                             = 23,592,960 B = 22.50 MiB exactly!
    static constexpr size_t KV_CHUNK_K_BYTES   = 10ULL * BLOCK_TOKENS * 2 * 256;
    static constexpr size_t KV_CHUNK_SC_BYTES  = 10ULL * BLOCK_TOKENS * 2 * 8 * sizeof(half);
    static constexpr size_t KV_CHUNK_IDX_BYTES = 10ULL * BLOCK_IDX_BLKS * 128 * sizeof(half);
    static constexpr size_t KV_CHUNK_BYTES     = 2 * KV_CHUNK_K_BYTES + 2 * KV_CHUNK_SC_BYTES + KV_CHUNK_IDX_BYTES; // 23,592,960 B

    // Recurrent imprint blob at a 2048-token boundary:
    static constexpr size_t STATE_GDN_BYTES     = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(float);
    static constexpr size_t STATE_GDN_CONV_BYTES= ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS * sizeof(half);
    static constexpr size_t STATE_PLE_CONV_BYTES= DualSlotRecurrentState::PLE_CONV_HALFS * sizeof(half);
    static constexpr size_t STATE_IDX_RAW_BYTES = ModelConfig::NUM_QSA_LAYERS * 4 * ModelConfig::QSA_IDX_HEAD_DIM * sizeof(half);
    static constexpr size_t STATE_TOTAL_BYTES   = STATE_GDN_BYTES + STATE_GDN_CONV_BYTES + STATE_PLE_CONV_BYTES + STATE_IDX_RAW_BYTES;

    // STATETIER Value-Axis INT8 resting GDN imprint (arXiv:2612.07603):
    // 960 heads x [DK=128, DV=128], quantized along K with one FP32 scale per V column.
    static constexpr int STATE_GDN_I8_HEADS = ModelConfig::NUM_GDN_LAYERS * ModelConfig::GDN_NUM_V_HEADS; // 960
    static constexpr size_t STATE_GDN_I8_DATA_BYTES =
        static_cast<size_t>(STATE_GDN_I8_HEADS) * ModelConfig::GDN_K_HEAD_DIM * ModelConfig::GDN_V_HEAD_DIM;
    static constexpr size_t STATE_GDN_I8_SCALE_BYTES =
        static_cast<size_t>(STATE_GDN_I8_HEADS) * ModelConfig::GDN_V_HEAD_DIM * sizeof(float);
    static constexpr size_t STATE_GDN_I8_BYTES = STATE_GDN_I8_DATA_BYTES + STATE_GDN_I8_SCALE_BYTES;

    PrefixRingCache() = default;
    ~PrefixRingCache();

    // Initialize ring pools inside the pre-allocated HugePage region (`host_dma.prefix_ring_ptr()`).
    // `kv_pct` defaults to 67 (2/3 KV / 1/3 state); raise to 85 for 200K+ multi-user workloads.
    // `kv_mode` selects the compact KVarN slot layout; OFF keeps the historical 22.5 MiB INT8 chunk.
    // `gdn_state_int8_override`: -1 = NEFON_STATETIER_INT8 env, 0 = FP32 baseline, 1 = Value-Axis INT8.
    void init(void* hugepage_base, size_t total_bytes, int kv_pct = 67,
              kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF,
              int gdn_state_int8_override = -1);
    bool init_disk_spill(const std::string& spill_dir, size_t max_bytes, uint32_t kv_layout_tag = 0);
    void set_spill_compact_config(const SpillCompactConfig& cfg) { spill_compact_cfg_ = cfg; }
    const SpillCompactConfig& spill_compact_config() const noexcept { return spill_compact_cfg_; }
    // Snapshot QSA selection-frequency hits [512] for a cached KV chunk so hot anchor/needle
    // blocks stay 1:1 exact if the chunk is later evicted & compacted on L2->L3 spill.
    void update_chunk_sel_hits(const Hash128& chunk_hash, const uint32_t* blk_sel_hits_512);
    void update_vram_chain_sel_hits(const uint32_t* d_blk_sel_hits, int seq_len, cudaStream_t stream);
    uint64_t spill_compact_chunks() const noexcept { return spill_compact_chunks_.load(std::memory_order_relaxed); }
    uint64_t spill_compact_raw_bytes() const noexcept { return spill_compact_raw_bytes_.load(std::memory_order_relaxed); }
    uint64_t spill_compact_disk_bytes() const noexcept { return spill_compact_disk_bytes_.load(std::memory_order_relaxed); }
    int last_restore_compacted_chunks() const noexcept { return last_restore_compacted_chunks_.load(std::memory_order_relaxed); }
    void spill_all_live_to_disk();
    void flush_disk_spill();
    void clear(bool clear_disk = false);

    // Discard cached VRAM-prefix knowledge beyond `keep_tokens` (whole 2,048-token chunks).
    // `keep_tokens > 0` keeps the physical KV prefix valid for zero-copy restore after a
    // logical seq_len reset/truncation; `0` drops all tracking.
    void invalidate_vram_tracking(int keep_tokens = 0);

    // Test hook: force the restore DMA path (0 = batched single-stream, 1 = dual-stream async).
    // Pass -1 to fall back to the NEFON_PREFIX_ASYNC_DMA environment default.
    void set_async_dma_mode_for_test(int mode) { async_dma_override_ = mode; }

    // Switch telemetry (restore_prefix) and active slot stride.
    double last_restore_ms() const { return static_cast<double>(last_restore_us_.load(std::memory_order_relaxed)) / 1000.0; }
    int last_restore_copied_chunks() const { return last_restore_copied_chunks_.load(std::memory_order_relaxed); }
    int last_restore_skipped_chunks() const { return last_restore_skipped_chunks_.load(std::memory_order_relaxed); }
    uint64_t total_restores() const { return total_restores_.load(std::memory_order_relaxed); }
    double total_restore_ms() const { return static_cast<double>(total_restore_us_.load(std::memory_order_relaxed)) / 1000.0; }
    size_t kv_chunk_bytes() const { return kv_chunk_bytes_; }
    bool gdn_state_int8() const { return gdn_state_int8_; }
    size_t state_gdn_bytes() const { return state_gdn_bytes_; }
    size_t state_slot_bytes() const { return state_slot_bytes_; }

    // Sub-block active-session tail snapshot telemetry (KVarN only).
    int tail_slots() const { return num_tail_slots_; }
    size_t tail_slot_bytes() const { return tail_slot_bytes_; }
    uint64_t tail_captures() const { return tail_captures_.load(std::memory_order_relaxed); }
    uint64_t tail_hits() const { return tail_hits_.load(std::memory_order_relaxed); }
    double last_tail_restore_ms() const { return static_cast<double>(last_tail_restore_us_.load(std::memory_order_relaxed)) / 1000.0; }
    bool enabled() const { return enabled_; }
    int num_kv_slots() const { return num_kv_slots_; }
    int num_state_slots() const { return num_state_slots_; }
    size_t num_entries() const { return entries_.size(); }
    int live_kv_slots() const;
    int live_state_slots() const;
    int pinned_kv_slots() const;
    int pinned_state_slots() const;

    PrefixDiskSpill& disk_spill() { return spill_; }
    const PrefixDiskSpill& disk_spill() const { return spill_; }

    // CacheScout helpers: host-RAM ring warm-up from L3 disk spill (pure CPU + disk I/O,
    // never touches GPU memory/streams). `has_resident_kv` / `install_prefetched_kv_chunk`
    // require serialization with ring users; the async engine path runs them under its gate.
    bool has_resident_kv(const Hash128& hash) const;
    bool install_prefetched_kv_chunk(const Hash128& hash, const uint8_t* payload,
                                     const PrefixDiskSpill::KvDiskMeta& meta,
                                     const std::vector<uint16_t>* tok_bias_f16 = nullptr);
    size_t prefetch_blocks_from_disk(const int64_t* tokens, int total_len,
                                     const std::atomic<bool>* stop = nullptr);
    uint64_t prefetch_warmed_chunks() const {
        return prefetch_warmed_chunks_.load(std::memory_order_relaxed);
    }

    // Pin a boundary (both its KV chunk and state slot, if live) so routine eviction
    // does not drop system/tools prefixes or PHOTON front anchors (capped at <=20% KV / <=25% state).
    void pin_boundary(const Hash128& boundary_hash);

    // Guard an in-progress multi-chunk capture (e.g. a 200K-300K cold prefill) so the
    // request never self-evicts its own earlier chunks before finishing; older protected
    // users are evicted (and spilled to L3 NVMe) instead.
    void begin_capture_session() const { capture_guard_epoch_ = ++access_epoch_; }
    void end_capture_session() const { capture_guard_epoch_ = 0; }

    // Most exact tiles a leaf can remember (legacy fallback when kv_has_exact_mask == false).
    static constexpr int MAX_LEAF_TILES = 256;

    // What a restored leaf knows about the prefix it was written for.
    struct LeafInfo {
        // Token range that a Post-L2 PHOTON prefill left compressed in front of this
        // leaf [comp_start, comp_end). Both 0 when an exact prefill wrote the leaf.
        int comp_start = 0;
        int comp_end   = 0;
        // 48-token tiles of that range the cold prefill made exact in front of the leaf
        // (tile t starts at comp_start + 48 * t), ascending and unique.
        int n_tiles = 0;
        int tiles[MAX_LEAF_TILES];
        // True when the per-chunk 64-byte exact_mask + write-back KV chunks already hold
        // all exact refined spans for [comp_start, comp_end) (no replay_spans needed!).
        bool kv_has_exact_mask = false;
    };

    // KVarN sub-block active-session tail snapshot (partial chunk after `aligned_len`).
    static constexpr int MAX_TAIL_SLOTS = 12;
    struct TailMatch {
        int slot = -1;
        int aligned_len = 0;
        int full_len = 0;
        Hash128 base_hash{};
        Hash128 tail_hash{};
    };
    // Remember the exact tiles in front of a leaf (ascending, clamped to MAX_LEAF_TILES).
    // No-op for an unknown leaf.
    void attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles);

    // Mark a leaf as having its exact spans written back directly into the chain's KV chunks.
    void mark_leaf_exact_mask_live(const Hash128& leaf_hash);

    // Write back a single dirty 2,048-token KV chunk (after PHOTON-DSA / LazyPHOTON span refresh)
    // and union its 512-bit (64-byte) block exactness mask into the cached chunk (L2 + L3).
    bool update_kv_chunk_exact(
        const Hash128& chunk_hash,
        int prefix_len,
        const QsaPagedKvCache& kv,
        const uint8_t* chunk_exact_blk_mask_512,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        const Tier2ColdKvPool* tier2 = nullptr
    );

    // Hash of the first `n_blocks` 2,048-token blocks of `tokens`: the key of that boundary.
    static Hash128 chain_hash(const int64_t* tokens, int n_blocks);

    int lookup_longest_prefix(const int64_t* tokens, int total_len, Hash128& out_hash,
                              TailMatch* out_tail = nullptr,
                              int pinned_prefix = 0, Hash128 tenant_salt = {}) const;

    // Restore matched prefix (`out_hash`) from Host HugePages (or L3 NVMe spillover) -> GPU VRAM
    // (+ Tier-2 Cold KV DRAM when `tier2` is given and the prefix is longer than the VRAM pool).
    // Returns restored prefix length in tokens (0 if entry was invalidated).
    // `out_info` receives the leaf's compressed range when the restore succeeds.
    // `out_exact_blk_mask` (if non-null) receives the stitched 1-byte-per-4-tok-block mask [0..restored/4).
    int restore_prefix(
        const Hash128& target_hash,
        DualSlotRecurrentState& state,
        QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_dma,
        cudaStream_t stream_compute,
        LeafInfo* out_info = nullptr,
        std::vector<uint8_t>* out_exact_blk_mask = nullptr,
        bool skip_state_copy = false,
        Tier2ColdKvPool* tier2 = nullptr,
        int tok_base_offset = 0,
        int kv_slot_id = 0,
        bool skip_kv_copy = false
    ) const;

    // KV chunks (L2 DRAM or L3) served by the last restore_prefix() call.
    uint64_t dram_chunk_hits() const { return dram_chunk_hits_; }

    // Read a leaf's compressed range and tile list without restoring. False for an
    // unknown leaf; `out` is untouched then.
    bool leaf_info(const Hash128& leaf_hash, LeafInfo& out) const;

    // Copy the 30-layer FP32 GDN state (60 MiB) of the imprint at `leaf_hash` to
    // `dst_gpu`. Checks L2 first, then promotes from L3 disk spill if present.
    bool copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const;

    // Capture a newly completed 2,048-token boundary `[prefix_len - 2048 .. prefix_len - 1]`
    // into the HugePage ring (packs the 22.5 MiB KV chunk + 61.56 MiB recurrent state via async D2H;
    // a chunk that lives in Tier-2 Cold KV is packed host-side from DRAM when `tier2` is given).
    void capture_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const DualSlotRecurrentState& state,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        int comp_start = 0,
        int comp_end = 0,
        bool pin = false,
        bool supersede_parent_state = false,
        const uint8_t* chunk_exact_blk_mask_512 = nullptr,
        const Tier2ColdKvPool* tier2 = nullptr,
        int tok_base_offset = 0,
        int kv_slot_id = 0
    );

    // Capture ONLY the 22.5 MiB QSA KV chunk at `[prefix_len - 2048 .. prefix_len - 1]`
    // (no state_slot consumed; used for intermediate PHOTON chunks before a full boundary leaf).
    // A chunk beyond the VRAM pool is packed from Tier-2 Cold KV when `tier2` is given.
    void capture_kv_only_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        bool pin = false,
        const uint8_t* chunk_exact_blk_mask_512 = nullptr,
        const Tier2ColdKvPool* tier2 = nullptr
    );


    // Pack/restore a sub-block active-session tail snapshot (KVarN only):
    // state at `full_len`, partial tiles in [aligned_len, full_len), idx blocks, and the 256-slot tail ring.
    void capture_tail(
        const Hash128& base_hash,
        int aligned_len,
        int full_len,
        const int64_t* tail_tokens,
        const DualSlotRecurrentState& state,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute
    ) const;
    bool restore_tail(
        const TailMatch& match,
        DualSlotRecurrentState& state,
        QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute
    ) const;
private:
    struct ImprintEntry {
        Hash128 hash{};
        Hash128 parent_hash{};
        int prefix_len = 0;
        int state_slot = -1;
        uint64_t state_gen = 0;
        int kv_slot = -1;
        uint64_t kv_gen = 0;
        int comp_start = 0; // compressed range in front of this leaf (0 / 0 = exact prefill)
        int comp_end   = 0;
        int n_tiles    = 0; // exact tiles of that range (see LeafInfo)
        int tiles[MAX_LEAF_TILES] = {};
        bool kv_has_exact_mask = false;
        int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};
    };

    struct TailSlotMeta {
        Hash128 base_hash{};
        Hash128 tail_hash{};
        int aligned_len = 0;
        int full_len = 0;
        int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};
        uint64_t epoch = 0;
        uint32_t hits = 0;
    };

    int alloc_kv_slot_locked(const Hash128* skip_hashes = nullptr, size_t skip_count = 0) const;
    int alloc_state_slot_locked(const Hash128& preferred_parent, bool supersede_parent) const;
    void spill_kv_slot_if_protected(int slot) const;
    void spill_state_slot_if_protected(int slot) const;
    bool kv_slot_live(const ImprintEntry& e) const;
    bool state_slot_live(const ImprintEntry& e) const;
    static void pack_exact_mask_512(const uint8_t* bytes_512, uint64_t out_mask[8]);
    static void unpack_exact_mask_512(const uint64_t in_mask[8], uint8_t* out_bytes_512);
    void note_vram_capture_(const Hash128& parent_hash, const Hash128& boundary_hash,
                            int prefix_len) const;

    bool enabled_ = false;
    uint8_t* kv_pool_base_ = nullptr;
    uint8_t* state_pool_base_ = nullptr;
    int num_kv_slots_ = 0;
    int num_state_slots_ = 0;

    mutable uint64_t gen_counter_ = 1;
    mutable uint64_t access_epoch_ = 1;
    mutable uint64_t capture_guard_epoch_ = 0;

    mutable std::vector<uint64_t> kv_slot_gen_;
    mutable std::vector<Hash128>  kv_slot_owner_;
    mutable std::vector<uint64_t> kv_slot_epoch_;
    mutable std::vector<uint32_t> kv_slot_hits_;
    mutable std::vector<uint8_t>  kv_slot_pinned_;
    mutable std::vector<uint8_t>  kv_slot_has_exact_mask_;
    mutable std::vector<uint64_t> kv_slot_exact_mask_; // [num_kv_slots_ * 8]
    // Issue #32: Optional per-slot QSA selection-hit histogram & rehydrated per-token attention bias
    // (empty vectors when --prefix-spill-compact is OFF -> 0 bytes overhead!).
    SpillCompactConfig spill_compact_cfg_{};
    mutable std::vector<std::vector<uint32_t>> kv_slot_sel_hits_;  // [num_kv_slots_] (size 0 or 512)
    mutable std::vector<std::vector<uint16_t>> kv_slot_tok_bias_;  // [num_kv_slots_] (size 0 or 10*2048*2 FP16)
    mutable std::atomic<uint64_t> spill_compact_chunks_{0};
    mutable std::atomic<uint64_t> spill_compact_raw_bytes_{0};
    mutable std::atomic<uint64_t> spill_compact_disk_bytes_{0};
    mutable std::atomic<int> last_restore_compacted_chunks_{0};

    mutable std::vector<uint64_t> state_slot_gen_;
    mutable std::vector<Hash128>  state_slot_owner_;
    mutable std::vector<uint64_t> state_slot_epoch_;
    mutable std::vector<uint32_t> state_slot_hits_;
    mutable std::vector<uint8_t>  state_slot_pinned_;

    mutable std::unordered_map<Hash128, ImprintEntry, Hash128Hasher> entries_;
    mutable PrefixDiskSpill spill_;
    mutable uint64_t dram_chunk_hits_ = 0;
    mutable std::atomic<uint64_t> prefetch_warmed_chunks_{0};

    kvarn::KVarNMode kv_mode_ = kvarn::KVarNMode::OFF;
    size_t kv_chunk_bytes_ = KV_CHUNK_BYTES;
    size_t kv_non_sink_bytes_ = KV_CHUNK_BYTES;
    size_t kv_main_copy_bytes_ = KV_CHUNK_BYTES;
    size_t kv_main_sink_off_ = 0;
    size_t kv_main_sink_bytes_ = 0;
    bool gdn_state_int8_ = false;
    size_t state_gdn_bytes_ = STATE_GDN_BYTES;
    size_t state_slot_bytes_ = STATE_TOTAL_BYTES;
    uint8_t* tail_pool_base_ = nullptr;
    int num_tail_slots_ = 0;
    size_t tail_slot_bytes_ = 0;
    size_t tail_packed_off_ = 0;
    mutable uint64_t tail_epoch_ = 1;
    mutable std::vector<TailSlotMeta> tail_slots_;

    mutable std::vector<Hash128> vram_chunk_hashes_;
    mutable int vram_preserved_tokens_ = 0;

    mutable cudaEvent_t ev_dma_done_[2] = {nullptr, nullptr};
    mutable cudaEvent_t ev_gpu_done_[2] = {nullptr, nullptr};
    mutable cudaEvent_t ev_all_dma_ = nullptr;

    mutable std::atomic<uint64_t> last_restore_us_{0};
    mutable std::atomic<uint64_t> total_restore_us_{0};
    mutable std::atomic<uint64_t> total_restores_{0};
    mutable std::atomic<int> last_restore_copied_chunks_{0};
    mutable std::atomic<int> last_restore_skipped_chunks_{0};
    mutable std::atomic<uint64_t> last_tail_restore_us_{0};
    mutable std::atomic<uint64_t> tail_captures_{0};
    mutable std::atomic<uint64_t> tail_hits_{0};
    int async_dma_override_ = -1;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
// Value-Axis INT8 resting GDN state kernels (Grid 960 heads, Block 128 V-columns, stride-1 V).
__global__ __launch_bounds__(128)
void gdn_state_fp32_to_i8_kernel(const float* __restrict__ src,
                                 int8_t* __restrict__ dst_i8,
                                 float* __restrict__ dst_scale);
__global__ __launch_bounds__(128)
void gdn_state_i8_to_fp32_kernel(const int8_t* __restrict__ src_i8,
                                 const float* __restrict__ src_scale,
                                 float* __restrict__ dst);
#endif

// Pack / unpack the 2,048-token QSA KV chunk starting at `tok_start` (multiple of BLOCK_TOKENS) to / from a
// contiguous GPU staging buffer of PrefixRingCache::KV_CHUNK_BYTES (all 10 layers, K/V int8 + scales + idx pool).
void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream,
                   int tok_base_offset = 0, int kv_slot_id = 0);
void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream,
                     int tok_base_offset = 0, int kv_slot_id = 0);

} // namespace hf
