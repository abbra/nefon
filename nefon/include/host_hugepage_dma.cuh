#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hyperfold_config.hpp"

namespace hf {

struct HugePageRegion {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool is_hugetlb = false;
    bool cuda_registered = false;
};

// Manages 2 MB HugePage pinned host DRAM for:
//  1. 10.07 GiB EXL3-4bpw ngram_embedding table (160,003,584 rows x 66 B)
//  2. 0.95 GiB lossless BF16 embed_tokens table (248,320 x 2,048)
//  3. High-priority async PCIe Gen4 DMA side-stream overlapped under Layer 0
//  4. Optional 24 GiB Prefix Imprint Ring Cache & 20 GiB Tier-2 Cold QSA KV Pool
class HostHugePageDma {
public:
    HostHugePageDma() = default;
    ~HostHugePageDma();

    HostHugePageDma(const HostHugePageDma&) = delete;
    HostHugePageDma& operator=(const HostHugePageDma&) = delete;

    static HugePageRegion alloc_hugepage(size_t bytes, bool read_only, bool strict_hugepages,
                                         bool register_cuda = true);
    static void free_hugepage(HugePageRegion& r);

    void init(int device_id, int max_batch_tokens, bool strict_hugepages,
              bool alloc_prefix_ring, bool alloc_tier2_cold_kv, size_t prefix_ring_gib = 24);
    void release();

    // Populate metadata copied from ngram_embedding.safetensors
    void set_ngram_metadata(const int64_t head_offsets[ModelConfig::PLE_NUM_HEADS],
                            const int64_t head_vocab_sizes[ModelConfig::PLE_NUM_HEADS],
                            const int64_t layer_multipliers[ModelConfig::PLE_NGRAM_SIZE]);

    // Exact C++20 port of ExLlamaV3 ngram_hash_cpu + HugePage gather + async H2D on stream_dma.
    // Input `history_ids` has length `ctx_len + seq_len` (ctx_len = 2 preceding tokens, eos-padded).
    // Transfers:
    //   - `seq_len` BF16 embed_tokens rows -> `d_embed_dst` (if non-null)
    //   - `num_unique` packed EXL3-4bpw ngram rows (66 B each) -> `d_ngram_rows_dst`
    //   - `seq_len * 16` inverse indices -> `d_ngram_inv_dst`
    //   - `num_unique` head IDs -> `d_ngram_heads_dst`
    // Records `event_dma_ready_` on `stream_dma_` and returns `num_unique`.
    int prefetch_tokens_async(
        const int64_t* history_ids,
        int ctx_len,
        int seq_len,
        __nv_bfloat16* d_embed_dst,
        int16_t* d_ngram_rows_dst,
        int32_t* d_ngram_inv_dst,
        int32_t* d_ngram_heads_dst,
        bool fetch_embed = true
    );

    // Batched multi-span prefetch for PHOTON Stage 3b: hashes each span [p0 .. p0+span_len-1]
    // using its exact preceding 2 tokens from `full_tokens`, deduplicates across all spans, and
    // DMAs all `num_spans * span_len` embeddings + unique n-gram rows in ONE burst!
    int prefetch_spans_async(
        const int64_t* full_tokens,
        const int* span_starts,
        int num_spans,
        int span_len,
        __nv_bfloat16* d_embed_dst,
        int16_t* d_ngram_rows_dst,
        int32_t* d_ngram_inv_dst,
        int32_t* d_ngram_heads_dst
    );

    // Wait on `stream_compute` for the async DMA launched by `prefetch_tokens_async`.
    void wait_dma_on_stream(cudaStream_t stream_compute) const;

    // Zero-overhead M=1 host pack into a single contiguous pinned packet (4096 B embed + 1056 B ngram).
    // Returns true if disjoint-head 16-row fast path was used (always true for Qwen4).
    bool pack_m1_token_host(
        const int64_t hist3[3],
        __nv_bfloat16* dst_embed,
        int16_t* dst_ngram_rows
    ) const;

    bool has_disjoint_heads() const { return disjoint_heads_; }

    // Raw table accessors for zero-repack loader
    int16_t* ngram_table_ptr() { return static_cast<int16_t*>(ngram_region_.ptr); }
    const int16_t* ngram_table_ptr() const { return static_cast<const int16_t*>(ngram_region_.ptr); }
    size_t ngram_table_bytes() const { return ngram_region_.bytes; }

    __nv_bfloat16* embed_table_ptr() { return static_cast<__nv_bfloat16*>(embed_region_.ptr); }
    const __nv_bfloat16* embed_table_ptr() const { return static_cast<const __nv_bfloat16*>(embed_region_.ptr); }
    size_t embed_table_bytes() const { return embed_region_.bytes; }

    void* prefix_ring_ptr() { return prefix_ring_region_.ptr; }
    size_t prefix_ring_bytes() const { return prefix_ring_region_.bytes; }

    void* tier2_kv_ptr() { return tier2_kv_region_.ptr; }
    size_t tier2_kv_bytes() const { return tier2_kv_region_.bytes; }

    cudaStream_t dma_stream() const { return stream_dma_; }
    cudaEvent_t dma_event() const { return event_dma_ready_; }

    // Exposed for unit testing against ExLlamaV3 golden hash parity
    int compute_ngram_hashes_cpu(
        const int64_t* history_ids,
        int ctx_len,
        int seq_len,
        int64_t* out_uids,
        int32_t* out_inv,
        int32_t* out_heads
    ) const;

private:
    int device_id_ = 0;
    int max_tokens_ = 512;

    HugePageRegion ngram_region_;
    HugePageRegion embed_region_;
    HugePageRegion prefix_ring_region_;
    HugePageRegion tier2_kv_region_;

    // Pinned host staging buffers for low-latency DMA bursts
    __nv_bfloat16* h_embed_stage_ = nullptr;
    int16_t* h_ngram_stage_ = nullptr;
    int32_t* h_ngram_inv_stage_ = nullptr;
    int32_t* h_ngram_heads_stage_ = nullptr;
    std::vector<int64_t> h_uids_scratch_;

    int64_t head_offsets_[ModelConfig::PLE_NUM_HEADS] = {};
    int64_t head_vocab_sizes_[ModelConfig::PLE_NUM_HEADS] = {};
    int64_t layer_multipliers_[ModelConfig::PLE_NGRAM_SIZE] = {};
    bool disjoint_heads_ = false;

    cudaStream_t stream_dma_ = nullptr;
    cudaEvent_t event_dma_ready_ = nullptr;
};

} // namespace hf
