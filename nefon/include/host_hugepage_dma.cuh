#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "hyperfold_config.hpp"
#include "ple_async_io.hpp"

namespace hf {

struct HugePageRegion {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool is_hugetlb = false;
    bool is_mmap_file = false;
    bool cuda_registered = false;
    int fd = -1;
#if defined(_WIN32)
    void* win_file = nullptr;    // HANDLE of the backing file (mmap-file regions)
    void* win_mapping = nullptr; // HANDLE of the file mapping
#endif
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
    static HugePageRegion alloc_mmap_file(const std::string& path, size_t bytes);
    static void free_hugepage(HugePageRegion& r);

    void init(int device_id, int max_batch_tokens, bool strict_hugepages,
              bool alloc_prefix_ring, bool alloc_tier2_cold_kv, size_t prefix_ring_gib = 24,
              bool mmap_ngram = false, const std::string& prefix_ring_file = "",
              size_t tier2_kv_bytes = (20ULL << 30));
    void release();

    struct NgramMmapShardDesc {
        std::string path;
        size_t file_offset = 0;
        size_t nbytes = 0;
    };
    void mount_mmap_ngram_shards(const std::vector<NgramMmapShardDesc>& shards);
    bool uses_mmap_ngram() const { return mmap_ngram_; }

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

    // Wait on `stream_compute` for BF16 token embeddings only (allows GPU Layer 0 to overlap
    // with concurrent NVMe `io_uring` PLE reads before Layer 1 PLE injection).
    void wait_embed_on_stream(cudaStream_t stream_compute);

    // Join any in-flight async NVMe `io_uring` PLE read batch, launch H2D DMA of PLE rows/inv/heads
    // on `stream_dma_`, and wait on `stream_compute` right before `launch_ple_engram_forward`.
    void wait_ple_on_stream(cudaStream_t stream_compute);

    // Wait on `stream_compute` for BOTH embeddings and PLE DMA (backward-compatible full barrier).
    void wait_dma_on_stream(cudaStream_t stream_compute);

    // Zero-overhead M=1 host pack into a single contiguous pinned packet (4096 B embed + 1056 B ngram).
    // Under `--mmap-ngram`, submits all 16 NVMe row reads concurrently via `io_uring`.
    // Returns true if disjoint-head 16-row fast path was used (always true for Qwen4).
    bool pack_m1_token_host(
        const int64_t hist3[3],
        __nv_bfloat16* dst_embed,
        int16_t* dst_ngram_rows
    );

    // Batched multi-token host pack for graphed verify (M=2..8) and batch decode (B=2..8):
    // hashes all `count` tokens and reads all unique NVMe rows in ONE concurrent `io_uring` burst.
    bool pack_multi_tokens_host(
        const int64_t (*hist3_list)[3],
        int count,
        __nv_bfloat16* dst_embed,
        int16_t* dst_ngram_rows
    );

    bool uses_ple_io_uring() const { return mmap_ngram_ && ple_io_uring_enabled() && ple_io_.uses_io_uring(); }
    const char* ple_io_backend() const { return mmap_ngram_ ? (ple_io_uring_enabled() ? ple_io_.backend_name() : "mmap-sync") : "ram-hugepage"; }
    double last_ple_wait_ms() const { return ple_io_.last_wait_ms(); }
    double total_ple_wait_ms() const { return ple_io_.total_wait_ms(); }
    uint64_t total_ple_io_reads() const { return ple_io_.total_reads(); }

    bool has_disjoint_heads() const { return disjoint_heads_; }

    // --- Visual embedding override -----------------------------------------
    // Inject precomputed visual embeddings (FP32 rows, [N, HIDDEN_SIZE]) for the
    // <|image_pad|>/<|video_pad|> tokens of a multimodal request. During the next
    // embedding gather, pad tokens (matched by TOKEN ID, not position) replace the
    // embed_tokens table lookup with the next ViT row, consumed in order via a
    // cursor that persists across prefill chunks. Call
    // clear_visual_embedding_override() once the request is done.
    void set_visual_embedding_override(int64_t image_pad_id,
                                       int64_t video_pad_id,
                                       std::vector<float> rows);
    void clear_visual_embedding_override();
    bool has_visual_embedding_override() const { return !visual_override_rows_.empty(); }

    // Raw table accessors for zero-repack loader
    int16_t* ngram_table_ptr() { return static_cast<int16_t*>(ngram_region_.ptr); }
    const int16_t* ngram_table_ptr() const { return static_cast<const int16_t*>(ngram_region_.ptr); }
    size_t ngram_table_bytes() const { return ngram_region_.bytes; }
    const int16_t* ngram_row_ptr(int64_t row_id) const;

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

    bool mmap_ngram_ = false;
    struct NgramMmapFile {
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
        void* win_mapping = nullptr;
#endif
    };
    struct NgramShardView {
        const uint8_t* ptr = nullptr;
        size_t row_start = 0;
        size_t row_end = 0;
        int fd = -1;
        size_t file_offset = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
#endif
    };
    std::vector<NgramMmapFile> ngram_mmap_files_;
    std::vector<NgramShardView> ngram_shards_;

    PleReadOp resolve_ngram_read_op(int64_t row_id, void* dst) const;

    struct PendingPleDma {
        bool active = false;
        int num_unique = 0;
        int seq_len = 0;
        int16_t* d_ngram_rows_dst = nullptr;
        int32_t* d_ngram_inv_dst = nullptr;
        int32_t* d_ngram_heads_dst = nullptr;
    };
    PendingPleDma pending_ple_dma_{};
    PleAsyncIoEngine ple_io_;
    std::vector<PleReadOp> ple_ops_scratch_;

    // Pinned host staging buffers for low-latency DMA bursts
    __nv_bfloat16* h_embed_stage_ = nullptr;

    // Visual embedding override. Pads are matched by TOKEN ID (not absolute
    // position) so chunked prefill can't desync them; rows are consumed in order
    // via visual_override_cursor_ (persists across chunks). Empty rows = no
    // override.
    int64_t visual_override_image_pad_id_ = -1;
    int64_t visual_override_video_pad_id_ = -1;
    size_t  visual_override_cursor_ = 0;
    std::vector<float> visual_override_rows_;
    int16_t* h_ngram_stage_ = nullptr;
    int32_t* h_ngram_inv_stage_ = nullptr;
    int32_t* h_ngram_heads_stage_ = nullptr;
    std::vector<int64_t> h_uids_scratch_;

    int64_t head_offsets_[ModelConfig::PLE_NUM_HEADS] = {};
    int64_t head_vocab_sizes_[ModelConfig::PLE_NUM_HEADS] = {};
    int64_t layer_multipliers_[ModelConfig::PLE_NGRAM_SIZE] = {};
    bool disjoint_heads_ = false;

    cudaStream_t stream_dma_ = nullptr;
    cudaEvent_t event_embed_ready_ = nullptr;
    cudaEvent_t event_dma_ready_ = nullptr;
};

} // namespace hf
