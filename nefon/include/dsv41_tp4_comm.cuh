#pragma once
// Zero-copy host-mapped GPU-driven TP=4 AllReduce / Broadcast / Argmax (works with canAccessPeer == 0
// on GeForce RTX 3090 and is 100% CUDA-Graph capturable via per-CTA monotonic device sequence counters).

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>

namespace hf {
namespace dsv41 {

struct alignas(64) Tp4FlagSlot {
    uint32_t seq;
    uint32_t pad[15];
};

class Dsv41Tp4Comm {
public:
    static constexpr int kRanks = 4;
    static constexpr int kSlots = 16;          // power of 2; >= 4 guarantees zero overwrite race
    static constexpr int kMaxCtas = 20;        // 20 * 256 = 5120 (H)
    static constexpr int kMaxTokensFast = 32;  // zero-sync mapped fast path for ragged batched decode/verify
    static constexpr int kHidden = 5120;
    static constexpr int kMaxArgmaxTokens = 32;

    Dsv41Tp4Comm() = default;
    ~Dsv41Tp4Comm() { release(); }

    Dsv41Tp4Comm(const Dsv41Tp4Comm&) = delete;
    Dsv41Tp4Comm& operator=(const Dsv41Tp4Comm&) = delete;

    void init(const int gpu_ids[kRanks], int max_chunk_tokens = 4096);
    void release();
    bool initialized() const { return init_; }
    void set_ar_bf16(bool v) { ar_bf16_ = v; }
    bool ar_bf16() const { return ar_bf16_; }
    void set_ar_int16(bool v) { ar_int16_ = v; }
    bool ar_int16() const { return ar_int16_; }
    void set_ar_large_bf16(bool v) { ar_large_bf16_ = v; }
    bool ar_large_bf16() const { return ar_large_bf16_; }

    // Fast path (T <= 16, H == 5120): sums in_f32[T, H] across 4 ranks -> out_f32[T, H] (may alias in_f32).
    // Must be called for all 4 ranks without intervening host synchronizations between ranks.
    void allreduce_f32(int rank, const float* d_in, float* d_out, int T, cudaStream_t stream);

    // Fused AllReduce + HyperConnection post-residual update:
    //   y[t, d] = sum_r d_in_r[t, d]
    //   h[t, s, d] = post[t, s] * y[t, d] + sum_k comb[t, k, s] * h[t, k, d]
    void allreduce_hc_post_f32(
        int rank, const float* d_in, float* d_h,
        const float* d_post, const float* d_comb,
        int T, int hc, cudaStream_t stream
    );

    // Fast broadcast of arbitrary float buffer (n_floats <= kMaxTokensFast * 4 * kHidden) from src_rank to all ranks.
    void broadcast_f32(int rank, int src_rank, const float* d_src, float* d_dst, int n_floats, cudaStream_t stream);

    // Zero-sync GPU-driven AllGather of n_floats_per_rank floats from every rank -> d_dst[4, n_floats_per_rank].
    void allgather_fast_f32(int rank, const float* d_src, float* d_dst, int n_floats_per_rank, cudaStream_t stream);

    // Large-T chunked AllReduce (T > 16, e.g. prefill chunks up to max_chunk_tokens):
    // uses the same zero-sync mapped ring across 4 GPUs (or tiled chunks of 256 tokens).
    void allreduce_large_f32(int rank, const float* d_in, float* d_out, int T, cudaStream_t stream);

    // High-bandwidth DMA-backed canonical FP32 AllReduce/Broadcast for large prefill chunks (T > 16).
    // MUST be called concurrently by all 4 rank threads (e.g. inside run_tp4_parallel).
    // When h2d_stream != nullptr (distinct from stream) and BF16 is enabled for T >= 1024, pipelines
    // D2H of tile k+1 on `stream` concurrently with AVX2 sum + H2D of tile k on `h2d_stream` (full-duplex PCIe).
    void allreduce_large_host_f32(int rank, const float* d_in, float* d_out, int T, cudaStream_t stream,
                                  void* d_bf16_scratch = nullptr, cudaStream_t h2d_stream = nullptr);
    void broadcast_large_host_f32(int rank, int src_rank, const float* d_src, float* d_dst, int n_floats, cudaStream_t stream);
    void allgather_large_host_bytes(int rank, const void* d_src, void* d_dst,
                                    const size_t rank_offs[kRanks], const size_t rank_bytes[kRanks],
                                    cudaStream_t stream);

    // Sharded vocab greedy argmax across 4 GPUs (each rank passes local logits [T, local_vocab]).
    // Writes winning (float val, int32_t global_id) into out_gid_host[T] via mapped buffer (syncs once on caller if needed).
    void argmax_sharded_f32(
        int rank, const float* d_logits, int T, int local_vocab, int vocab_offset,
        int32_t* d_out_gid, float* d_out_val, cudaStream_t stream
    );

    // Fused 64-CTA parallel DSpark Markov-dot + logit-add + TP4 sharded argmax for T=1 (mr==128).
    // Eliminates cuBLAS N=1 GEMV + k_tp4_add_f32 + 1-CTA argmax bottleneck (reuses `d_pair_scratch` >= 512 B).
    void argmax_markov_sharded_f32(
        int rank, const void* d_markov_w2_f16, const void* d_m1_f16, const float* d_base_logits,
        int local_vocab, int vocab_offset, int markov_rank,
        void* d_pair_scratch, int32_t* d_out_gid, float* d_out_val, cudaStream_t stream
    );

private:
    bool init_ = false;
    bool hugetlb_ = false;
    bool ar_bf16_ = false;
    bool ar_int16_ = false;
    bool ar_large_bf16_ = false;
    int gpus_[kRanks] = {};
    size_t host_bytes_ = 0;
    void* h_base_ = nullptr;
    void* d_base_[kRanks] = {};
    uint32_t* d_cta_seq_[kRanks] = {}; // [kMaxCtas] in each GPU VRAM (CUDA-Graph safe)
    int large_tile_t_ = 256;

    size_t off_flags_ = 0;
    size_t off_data_ = 0;
    size_t off_large_flags_ = 0;
    size_t off_large_data_ = 0;
    size_t off_argmax_ = 0;
    std::atomic<int> bar_cnt_{0};
    std::atomic<uint64_t> bar_gen_{0};
    void host_barrier();
};

} // namespace dsv41
} // namespace hf
