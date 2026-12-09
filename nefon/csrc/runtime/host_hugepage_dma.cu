#include "host_hugepage_dma.cuh"
#include "arena_allocator.cuh"
#if defined(NEFON_USE_HIP)
#include "hip_uma_guard.hpp"
#endif

#include <sys/mman.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hf {

static constexpr size_t HUGEPAGE_2M = 2ULL << 20;

HugePageRegion HostHugePageDma::alloc_hugepage(size_t bytes, bool read_only,
                                               bool strict_hugepages, bool register_cuda) {
    HugePageRegion r{};
    size_t aligned = (bytes + HUGEPAGE_2M - 1) & ~(HUGEPAGE_2M - 1);
#if defined(NEFON_USE_HIP)
    // On Linux AMD KFD (especially gfx1103 / gfx1150 UMA APUs), THP / hugepages on
    // hipHostRegister userptr buffers can trigger amdgpu MES queue-eviction resets.
    (void)strict_hugepages;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, HUGEPAGE_2M, aligned) != 0) {
        throw std::runtime_error("posix_memalign failed for " + std::to_string(aligned >> 20) + " MiB");
    }
    hf::hip_uma::advise_no_thp_linux(ptr, aligned);
    std::memset(ptr, 0, aligned);
    r.ptr = ptr;
    r.bytes = aligned;
    r.is_hugetlb = false;
#else
    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
    if (ptr != MAP_FAILED) {
        r.ptr = ptr;
        r.bytes = aligned;
        r.is_hugetlb = true;
    } else {
        if (strict_hugepages) {
            throw std::runtime_error(
                "mmap(MAP_HUGETLB) failed for " + std::to_string(aligned >> 20) +
                " MiB (check vm.nr_hugepages in /proc/meminfo)");
        }
        if (posix_memalign(&ptr, HUGEPAGE_2M, aligned) != 0) {
            throw std::runtime_error("posix_memalign failed for " + std::to_string(aligned >> 20) + " MiB");
        }
        madvise(ptr, aligned, MADV_HUGEPAGE);
        std::memset(ptr, 0, aligned);
        r.ptr = ptr;
        r.bytes = aligned;
        r.is_hugetlb = false;
    }
#endif

    if (register_cuda) {
        unsigned int flags = cudaHostRegisterMapped;
        if (read_only) flags |= cudaHostRegisterReadOnly;
        HF_CUDA_CHECK(cudaHostRegister(r.ptr, r.bytes, flags));
        r.cuda_registered = true;
    }
    return r;
}

void HostHugePageDma::free_hugepage(HugePageRegion& r) {
    if (r.ptr != nullptr) {
        if (r.cuda_registered) {
            cudaHostUnregister(r.ptr);
        }
        if (r.is_hugetlb) {
            munmap(r.ptr, r.bytes);
        } else {
            free(r.ptr);
        }
    }
    r = HugePageRegion{};
}

HostHugePageDma::~HostHugePageDma() {
    release();
}

void HostHugePageDma::init(int device_id, int max_batch_tokens, bool strict_hugepages,
                           bool alloc_prefix_ring, bool alloc_tier2_cold_kv, size_t prefix_ring_gib) {
    release();
    device_id_ = device_id;
    max_tokens_ = max_batch_tokens;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    int low_prio = 0, high_prio = 0;
    HF_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    HF_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_dma_, cudaStreamNonBlocking, high_prio));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&event_dma_ready_, cudaEventDisableTiming));

    // 1. 10.07 GiB EXL3-4bpw ngram_embedding table (160,003,584 x 66 B = 10,560,236,544 B)
    const size_t ngram_bytes = static_cast<size_t>(ModelConfig::PLE_TOTAL_ROWS) * ModelConfig::PLE_ROW_BYTES;
    ngram_region_ = alloc_hugepage(ngram_bytes, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);

    // 2. 0.95 GiB lossless BF16 embed_tokens (248,320 x 2,048 x 2 B)
    const size_t embed_bytes = static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16);
    embed_region_ = alloc_hugepage(embed_bytes, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);

    // 3. Optional Prefix Imprint Ring Cache (default 24 GiB, configurable via --prefix-ring-gib)
    if (alloc_prefix_ring && prefix_ring_gib > 0) {
        prefix_ring_region_ = alloc_hugepage(prefix_ring_gib << 30, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);
    }

    // 4. Optional 20 GiB Tier-2 Overflow Cold QSA KV Pool
    if (alloc_tier2_cold_kv) {
        tier2_kv_region_ = alloc_hugepage(20ULL << 30, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);
    }

    // Pinned host staging buffers for low-latency DMA bursts
    const size_t max_rows = static_cast<size_t>(max_tokens_) * ModelConfig::PLE_NUM_HEADS;
    HF_CUDA_CHECK(cudaHostAlloc(&h_embed_stage_,
                                static_cast<size_t>(max_tokens_) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ngram_stage_,
                                max_rows * ModelConfig::PLE_ROW_BYTES,
                                cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ngram_inv_stage_,
                                max_rows * sizeof(int32_t),
                                cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ngram_heads_stage_,
                                max_rows * sizeof(int32_t),
                                cudaHostAllocDefault));
    h_uids_scratch_.resize(max_rows);

    std::fprintf(stderr,
                 "[HostDMA] Pinned 2MB HugePages ready: ngram=%.2f GiB (%s), embed=%.2f GiB (%s), "
                 "prefix_ring=%.1f GiB, tier2_kv=%.1f GiB\n",
                 double(ngram_region_.bytes) / double(1ULL << 30), ngram_region_.is_hugetlb ? "hugetlb" : "thp",
                 double(embed_region_.bytes) / double(1ULL << 30), embed_region_.is_hugetlb ? "hugetlb" : "thp",
                 double(prefix_ring_region_.bytes) / double(1ULL << 30),
                 double(tier2_kv_region_.bytes) / double(1ULL << 30));
}

void HostHugePageDma::release() {
    if (h_embed_stage_) { cudaFreeHost(h_embed_stage_); h_embed_stage_ = nullptr; }
    if (h_ngram_stage_) { cudaFreeHost(h_ngram_stage_); h_ngram_stage_ = nullptr; }
    if (h_ngram_inv_stage_) { cudaFreeHost(h_ngram_inv_stage_); h_ngram_inv_stage_ = nullptr; }
    if (h_ngram_heads_stage_) { cudaFreeHost(h_ngram_heads_stage_); h_ngram_heads_stage_ = nullptr; }
    h_uids_scratch_.clear();

    free_hugepage(tier2_kv_region_);
    free_hugepage(prefix_ring_region_);
    free_hugepage(embed_region_);
    free_hugepage(ngram_region_);

    if (event_dma_ready_) { cudaEventDestroy(event_dma_ready_); event_dma_ready_ = nullptr; }
    if (stream_dma_) { cudaStreamDestroy(stream_dma_); stream_dma_ = nullptr; }
}

void HostHugePageDma::set_ngram_metadata(const int64_t head_offsets[ModelConfig::PLE_NUM_HEADS],
                                         const int64_t head_vocab_sizes[ModelConfig::PLE_NUM_HEADS],
                                         const int64_t layer_multipliers[ModelConfig::PLE_NGRAM_SIZE]) {
    std::memcpy(head_offsets_, head_offsets, sizeof(head_offsets_));
    std::memcpy(head_vocab_sizes_, head_vocab_sizes, sizeof(head_vocab_sizes_));
    std::memcpy(layer_multipliers_, layer_multipliers, sizeof(layer_multipliers_));

    disjoint_heads_ = true;
    for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
        if (head_vocab_sizes_[h] <= 0) disjoint_heads_ = false;
        if (h > 0 && head_offsets_[h - 1] + head_vocab_sizes_[h - 1] > head_offsets_[h]) {
            disjoint_heads_ = false;
        }
    }
}

int HostHugePageDma::compute_ngram_hashes_cpu(
    const int64_t* history_ids,
    int ctx_len,
    int seq_len,
    int64_t* out_uids,
    int32_t* out_inv,
    int32_t* out_heads
) const {
    constexpr int NGRAM = ModelConfig::PLE_NGRAM_SIZE;       // 3
    constexpr int HPN   = ModelConfig::PLE_HEADS_PER_NGRAM;  // 8
    constexpr int H     = ModelConfig::PLE_NUM_HEADS;        // 16
    constexpr int64_t EOS = ModelConfig::PLE_EOS_TOKEN_ID;   // 248044

    if (seq_len <= 0) return 0;
    const int T = ctx_len + seq_len;

    // Decode M=1 fast path: zero allocation, zero sort (disjoint ascending ranges)
    if (seq_len == 1 && disjoint_heads_) {
        const int p = ctx_len;
        int prev_eos = -1;
        const int scan_lo = std::max(0, p - (NGRAM - 1));
        for (int q = p - 1; q >= scan_lo; --q) {
            if (history_ids[q] == EOS) {
                prev_eos = q;
                break;
            }
        }
        const int seg_start = prev_eos + 1;
        uint64_t mixed = static_cast<uint64_t>(history_ids[p]) * static_cast<uint64_t>(layer_multipliers_[0]);
        for (int s = 1; s < NGRAM; ++s) {
            const int64_t src = (p - s >= seg_start && p - s >= 0) ? history_ids[p - s] : EOS;
            mixed ^= static_cast<uint64_t>(src) * static_cast<uint64_t>(layer_multipliers_[s]);
            const int lo = (s - 1) * HPN;
            for (int h = lo; h < lo + HPN; ++h) {
                int64_t m = static_cast<int64_t>(mixed) % head_vocab_sizes_[h];
                if (m < 0) m += head_vocab_sizes_[h];
                out_uids[h] = m + head_offsets_[h];
                out_inv[h] = h;
                out_heads[h] = h;
            }
        }
        return H;
    }

    // General multi-token verify / prefill path: exact match to ExLlamaV3 ngram_hash_cpu
    struct HK { int64_t hash; int32_t idx; };
    const int n = seq_len * H;
    std::vector<HK> hk(static_cast<size_t>(n));

    int prev_eos = -1;
    for (int p = 0; p < T; ++p) {
        if (p > 0 && history_ids[p - 1] == EOS) prev_eos = p - 1;
        if (p >= ctx_len) {
            const int seg_start = prev_eos + 1;
            uint64_t mixed = static_cast<uint64_t>(history_ids[p]) * static_cast<uint64_t>(layer_multipliers_[0]);
            for (int s = 1; s < NGRAM; ++s) {
                const int64_t src = (p - s >= seg_start && p - s >= 0) ? history_ids[p - s] : EOS;
                mixed ^= static_cast<uint64_t>(src) * static_cast<uint64_t>(layer_multipliers_[s]);
                const int lo = (s - 1) * HPN;
                for (int h = lo; h < lo + HPN; ++h) {
                    int64_t m = static_cast<int64_t>(mixed) % head_vocab_sizes_[h];
                    if (m < 0) m += head_vocab_sizes_[h];
                    const int32_t idx = (p - ctx_len) * H + h;
                    hk[static_cast<size_t>(idx)] = { m + head_offsets_[h], idx };
                }
            }
        }
    }

    std::sort(hk.begin(), hk.end(), [](const HK& a, const HK& b) { return a.hash < b.hash; });

    int u = -1;
    int64_t last = -1;
    for (int i = 0; i < n; ++i) {
        if (u < 0 || hk[static_cast<size_t>(i)].hash != last) {
            last = hk[static_cast<size_t>(i)].hash;
            out_uids[++u] = last;
            const int64_t* ub = std::upper_bound(head_offsets_, head_offsets_ + H, last);
            out_heads[u] = static_cast<int32_t>((ub - head_offsets_) - 1);
        }
        out_inv[hk[static_cast<size_t>(i)].idx] = u;
    }
    return u + 1;
}

int HostHugePageDma::prefetch_tokens_async(
    const int64_t* history_ids,
    int ctx_len,
    int seq_len,
    __nv_bfloat16* d_embed_dst,
    int16_t* d_ngram_rows_dst,
    int32_t* d_ngram_inv_dst,
    int32_t* d_ngram_heads_dst,
    bool fetch_embed
) {
    if (seq_len > max_tokens_) {
        throw std::runtime_error("HostHugePageDma: seq_len exceeds max_batch_tokens");
    }

    // 1. Gather BF16 token embeddings from 2 MB HugePages -> pinned stage -> async DMA
    if (fetch_embed && d_embed_dst != nullptr) {
        const __nv_bfloat16* emb_base = embed_table_ptr();
        for (int i = 0; i < seq_len; ++i) {
            int64_t tid = history_ids[ctx_len + i];
            if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = ModelConfig::PLE_EOS_TOKEN_ID;
            std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                        emb_base + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                        ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_embed_dst, h_embed_stage_,
            static_cast<size_t>(seq_len) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, stream_dma_));
    }

    // 2. Compute exact eos-segmented n-gram hashes & gather 66 B EXL3-4bpw rows from HugePages
    const int num_unique = compute_ngram_hashes_cpu(
        history_ids, ctx_len, seq_len,
        h_uids_scratch_.data(), h_ngram_inv_stage_, h_ngram_heads_stage_);

    const int16_t* tbl = ngram_table_ptr();
    for (int u = 0; u < num_unique; ++u) {
        int64_t row_id = h_uids_scratch_[static_cast<size_t>(u)];
        if (row_id < 0 || row_id >= ModelConfig::PLE_TOTAL_ROWS) row_id = 0;
        std::memcpy(h_ngram_stage_ + static_cast<size_t>(u) * ModelConfig::PLE_ROW_WORDS,
                    tbl + static_cast<size_t>(row_id) * ModelConfig::PLE_ROW_WORDS,
                    ModelConfig::PLE_ROW_BYTES);
    }

    // 3. Burst async PCIe Gen4 DMA on high-priority stream_dma_
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_rows_dst, h_ngram_stage_,
        static_cast<size_t>(num_unique) * ModelConfig::PLE_ROW_BYTES,
        cudaMemcpyHostToDevice, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_inv_dst, h_ngram_inv_stage_,
        static_cast<size_t>(seq_len) * ModelConfig::PLE_NUM_HEADS * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_heads_dst, h_ngram_heads_stage_,
        static_cast<size_t>(num_unique) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_dma_));

    HF_CUDA_CHECK(cudaEventRecord(event_dma_ready_, stream_dma_));
    return num_unique;
}

int HostHugePageDma::prefetch_spans_async(
    const int64_t* full_tokens,
    const int* span_starts,
    int num_spans,
    int span_len,
    __nv_bfloat16* d_embed_dst,
    int16_t* d_ngram_rows_dst,
    int32_t* d_ngram_inv_dst,
    int32_t* d_ngram_heads_dst
) {
    constexpr int NGRAM = ModelConfig::PLE_NGRAM_SIZE;
    constexpr int HPN   = ModelConfig::PLE_HEADS_PER_NGRAM;
    constexpr int H     = ModelConfig::PLE_NUM_HEADS;
    constexpr int64_t EOS = ModelConfig::PLE_EOS_TOKEN_ID;

    const int seq_len = num_spans * span_len;
    if (seq_len <= 0) return 0;
    if (seq_len > max_tokens_) {
        throw std::runtime_error("HostHugePageDma: batched span seq_len exceeds max_batch_tokens");
    }

    // 1. Gather BF16 embeddings across all spans in contiguous order
    const __nv_bfloat16* emb_base = embed_table_ptr();
    for (int sp = 0; sp < num_spans; ++sp) {
        const int p0 = span_starts[sp];
        if (p0 < 0) throw std::runtime_error("HostHugePageDma: negative span start");
        for (int i = 0; i < span_len; ++i) {
            int64_t tid = full_tokens[p0 + i];
            if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = EOS;
            std::memcpy(h_embed_stage_ + static_cast<size_t>(sp * span_len + i) * ModelConfig::HIDDEN_SIZE,
                        emb_base + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                        ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_embed_dst, h_embed_stage_,
        static_cast<size_t>(seq_len) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice, stream_dma_));

    // 2. Hash every span using its exact preceding 2 tokens from `full_tokens`, then deduplicate globally
    struct HK { int64_t hash; int32_t idx; };
    const int n = seq_len * H;
    std::vector<HK> hk(static_cast<size_t>(n));
    for (int sp = 0; sp < num_spans; ++sp) {
        const int p0 = span_starts[sp];
        int prev_eos = -1;
        // Initialize prev_eos from the 2 preceding tokens [p0-2, p0-1] (or EOS if p0 < 2)
        const int64_t h0 = (p0 >= 2) ? full_tokens[p0 - 2] : EOS;
        const int64_t h1 = (p0 >= 1) ? full_tokens[p0 - 1] : EOS;
        if (h0 == EOS) prev_eos = 0;
        if (h1 == EOS) prev_eos = 1;
        for (int i = 0; i < span_len; ++i) {
            const int p = 2 + i;
            if (i > 0 && full_tokens[p0 + i - 1] == EOS) prev_eos = p - 1;
            const int seg_start = prev_eos + 1;
            const int64_t cur_tok = full_tokens[p0 + i];
            uint64_t mixed = static_cast<uint64_t>(cur_tok) * static_cast<uint64_t>(layer_multipliers_[0]);
            for (int s = 1; s < NGRAM; ++s) {
                int64_t src = EOS;
                if (p - s >= seg_start) {
                    const int rel = i - s;
                    src = (rel >= 0) ? full_tokens[p0 + rel] : ((rel == -1) ? h1 : h0);
                }
                mixed ^= static_cast<uint64_t>(src) * static_cast<uint64_t>(layer_multipliers_[s]);
                const int lo = (s - 1) * HPN;
                for (int h = lo; h < lo + HPN; ++h) {
                    int64_t m = static_cast<int64_t>(mixed) % head_vocab_sizes_[h];
                    if (m < 0) m += head_vocab_sizes_[h];
                    const int32_t idx = (sp * span_len + i) * H + h;
                    hk[static_cast<size_t>(idx)] = { m + head_offsets_[h], idx };
                }
            }
        }
    }

    std::sort(hk.begin(), hk.end(), [](const HK& a, const HK& b) { return a.hash < b.hash; });
    int u = -1;
    int64_t last = -1;
    for (int i = 0; i < n; ++i) {
        if (u < 0 || hk[static_cast<size_t>(i)].hash != last) {
            last = hk[static_cast<size_t>(i)].hash;
            h_uids_scratch_[static_cast<size_t>(++u)] = last;
            const int64_t* ub = std::upper_bound(head_offsets_, head_offsets_ + H, last);
            h_ngram_heads_stage_[u] = static_cast<int32_t>((ub - head_offsets_) - 1);
        }
        h_ngram_inv_stage_[hk[static_cast<size_t>(i)].idx] = u;
    }
    const int num_unique = u + 1;

    const int16_t* tbl = ngram_table_ptr();
    for (int i = 0; i < num_unique; ++i) {
        int64_t row_id = h_uids_scratch_[static_cast<size_t>(i)];
        if (row_id < 0 || row_id >= ModelConfig::PLE_TOTAL_ROWS) row_id = 0;
        std::memcpy(h_ngram_stage_ + static_cast<size_t>(i) * ModelConfig::PLE_ROW_WORDS,
                    tbl + static_cast<size_t>(row_id) * ModelConfig::PLE_ROW_WORDS,
                    ModelConfig::PLE_ROW_BYTES);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_rows_dst, h_ngram_stage_,
        static_cast<size_t>(num_unique) * ModelConfig::PLE_ROW_BYTES,
        cudaMemcpyHostToDevice, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_inv_dst, h_ngram_inv_stage_,
        static_cast<size_t>(seq_len) * H * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_ngram_heads_dst, h_ngram_heads_stage_,
        static_cast<size_t>(num_unique) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_dma_));

    HF_CUDA_CHECK(cudaEventRecord(event_dma_ready_, stream_dma_));
    return num_unique;
}

void HostHugePageDma::wait_dma_on_stream(cudaStream_t stream_compute) const {
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, event_dma_ready_, 0));
}

bool HostHugePageDma::pack_m1_token_host(
    const int64_t hist3[3],
    __nv_bfloat16* dst_embed,
    int16_t* dst_ngram_rows
) const {
    if (!disjoint_heads_) return false;
    int64_t tid = hist3[2];
    if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = ModelConfig::PLE_EOS_TOKEN_ID;
    std::memcpy(dst_embed,
                embed_table_ptr() + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));

    int64_t uids[ModelConfig::PLE_NUM_HEADS];
    int32_t inv[ModelConfig::PLE_NUM_HEADS];
    int32_t heads[ModelConfig::PLE_NUM_HEADS];
    compute_ngram_hashes_cpu(hist3, /*ctx_len=*/2, /*seq_len=*/1, uids, inv, heads);

    const int16_t* tbl = ngram_table_ptr();
    for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
        int64_t row_id = uids[h];
        if (row_id < 0 || row_id >= ModelConfig::PLE_TOTAL_ROWS) row_id = 0;
        std::memcpy(dst_ngram_rows + static_cast<size_t>(h) * ModelConfig::PLE_ROW_WORDS,
                    tbl + static_cast<size_t>(row_id) * ModelConfig::PLE_ROW_WORDS,
                    ModelConfig::PLE_ROW_BYTES);
    }
    return true;
}

} // namespace hf
