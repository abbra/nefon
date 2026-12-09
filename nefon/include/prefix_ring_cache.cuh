#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"

namespace hf {

struct Hash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool operator==(const Hash128& o) const noexcept { return hi == o.hi && lo == o.lo; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ (h.lo * 0x9E3779B97F4A7C15ULL));
    }
};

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

    PrefixRingCache() = default;
    ~PrefixRingCache() = default;

    // Initialize ring pools inside the pre-allocated HugePage region (`host_dma.prefix_ring_ptr()`)
    void init(void* hugepage_base, size_t total_bytes);
    void clear();

    bool enabled() const { return enabled_; }
    int num_kv_slots() const { return num_kv_slots_; }
    int num_state_slots() const { return num_state_slots_; }
    size_t num_entries() const { return entries_.size(); }

    // Find the longest cached prefix strictly shorter than `total_len` (aligned to 2,048 tokens)
    // whose recurrent state AND entire chain of ancestor KV chunks are still intact in the ring.
    // Returns matched prefix length (0 if miss) and populates `out_hash`.
    // Most exact tiles a leaf can remember (Stage 3b picks at most 36, lazy bursts add more).
    static constexpr int MAX_LEAF_TILES = 64;

    // What a restored leaf knows about the prefix it was written for.
    struct LeafInfo {
        // Token range that a Post-L2 PHOTON prefill left compressed in front of this
        // leaf [comp_start, comp_end). Both 0 when an exact prefill wrote the leaf.
        int comp_start = 0;
        int comp_end   = 0;
        // 48-token tiles of that range the cold prefill made exact in front of the leaf
        // (tile t starts at comp_start + 48 * t), ascending and unique. A restore replays
        // them: the entry's KV chunks were packed before the cold span refresh ran.
        int n_tiles = 0;
        int tiles[MAX_LEAF_TILES];
    };

    // Remember the exact tiles in front of a leaf (ascending, clamped to MAX_LEAF_TILES).
    // No-op for an unknown leaf.
    void attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles);

    // Hash of the first `n_blocks` 2,048-token blocks of `tokens`: the key of that boundary.
    static Hash128 chain_hash(const int64_t* tokens, int n_blocks);

    int lookup_longest_prefix(const int64_t* tokens, int total_len, Hash128& out_hash) const;

    // Restore matched prefix (`out_hash`) from Host HugePages -> GPU VRAM (double-buffered DMA + GPU scatter).
    // Returns restored prefix length in tokens (0 if entry was invalidated).
    // `out_info` receives the leaf's compressed range when the restore succeeds.
    int restore_prefix(
        const Hash128& target_hash,
        DualSlotRecurrentState& state,
        QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_dma,
        cudaStream_t stream_compute,
        LeafInfo* out_info = nullptr
    ) const;

    // Read a leaf's compressed range and tile list without restoring. False for an
    // unknown leaf; `out` is untouched then.
    bool leaf_info(const Hash128& leaf_hash, LeafInfo& out) const;

    // Copy the 30-layer FP32 GDN state (60 MiB) of the imprint at `leaf_hash` to
    // `dst_gpu`. Returns false when the entry is gone or its imprint was evicted.
    bool copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const;

    // Capture a newly completed 2,048-token boundary `[prefix_len - 2048 .. prefix_len - 1]`
    // into the HugePage ring (packs the 22.5 MiB KV chunk + 61.56 MiB recurrent state via async D2H).
    // `comp_start`/`comp_end` record the compressed range in front of the leaf (see LeafInfo);
    // a capture that continues a restored PHOTON leaf passes the same range on.
    void capture_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const DualSlotRecurrentState& state,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute,
        int comp_start = 0,
        int comp_end = 0
    );

    // Capture ONLY the 22.5 MiB QSA KV chunk at `[prefix_len - 2048 .. prefix_len - 1]`
    // (no state_slot consumed; used for intermediate PHOTON chunks before a full boundary leaf).
    void capture_kv_only_boundary(
        const Hash128& parent_hash,
        const Hash128& boundary_hash,
        int prefix_len,
        const QsaPagedKvCache& kv,
        void* gpu_scratch,
        cudaStream_t stream_compute
    );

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
        int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};
    };

    bool enabled_ = false;
    uint8_t* kv_pool_base_ = nullptr;
    uint8_t* state_pool_base_ = nullptr;
    int num_kv_slots_ = 0;
    int num_state_slots_ = 0;

    int next_kv_slot_ = 0;
    int next_state_slot_ = 0;
    uint64_t gen_counter_ = 1;

    std::vector<uint64_t> kv_slot_gen_;
    std::vector<uint64_t> state_slot_gen_;
    std::unordered_map<Hash128, ImprintEntry, Hash128Hasher> entries_;
};

// Pack / unpack the 2,048-token QSA KV chunk starting at `tok_start` (multiple of BLOCK_TOKENS) to / from a
// contiguous GPU staging buffer of PrefixRingCache::KV_CHUNK_BYTES (all 10 layers, K/V int8 + scales + idx pool).
void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream);
void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream);

} // namespace hf
