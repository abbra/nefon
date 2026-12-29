#include "host_hugepage_dma.cuh"
#include "arena_allocator.cuh"
#if defined(NEFON_USE_HIP)
#include "hip_uma_guard.hpp"
#endif

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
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
#if defined(_WIN32)
    // Windows has no MAP_HUGETLB: commit the region with VirtualAlloc and let
    // the HIP runtime pin it for DMA. Large-page backing is a Linux-only
    // optimisation here, so strict_hugepages is ignored.
    (void)strict_hugepages;
    void* ptr = hf::win::anon_map(aligned);
    if (!ptr) {
        throw std::runtime_error("VirtualAlloc failed for " + std::to_string(aligned >> 20) + " MiB");
    }
    std::memset(ptr, 0, aligned);
    r.ptr = ptr;
    r.bytes = aligned;
    r.is_hugetlb = false;
#elif defined(NEFON_USE_HIP)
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
        // Large slabs (>= 256 MiB, e.g. 40–90 GiB zero-copy MoE expert slabs):
        // Avoid MADV_HUGEPAGE + full memset. Under Linux's default
        // transparent_hugepage/defrag=[madvise], touching 40+ GiB with MADV_HUGEPAGE
        // triggers synchronous direct memory compaction stalls (minutes at 100% CPU)
        // when page cache is warm. glibc posix_memalign >= 256 MiB uses fresh zeroed
        // MAP_ANONYMOUS mappings, and cudaHostRegister pins pages directly.
        if (aligned < (256ULL << 20)) {
            madvise(ptr, aligned, MADV_HUGEPAGE);
            std::memset(ptr, 0, aligned);
        }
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

HugePageRegion HostHugePageDma::alloc_mmap_file(const std::string& path, size_t bytes) {
    HugePageRegion r{};
    const size_t aligned = (bytes + HUGEPAGE_2M - 1) & ~(HUGEPAGE_2M - 1);
#if defined(_WIN32)
    hf::win::FileMap fm;
    std::string err;
    if (!hf::win::map_file_rw(path, aligned, fm, err)) {
        throw std::runtime_error("HostHugePageDma: " + err);
    }
    r.ptr         = fm.addr;
    r.bytes       = aligned;
    r.is_mmap_file = true;
    r.win_file    = fm.file;
    r.win_mapping = fm.mapping;
    return r;
#else
    int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0) {
        throw std::runtime_error("HostHugePageDma: failed to open prefix ring file: " + path);
    }
    if (ftruncate(fd, static_cast<off_t>(aligned)) != 0) {
        close(fd);
        throw std::runtime_error("HostHugePageDma: ftruncate failed for prefix ring file (" +
                                 std::to_string(aligned >> 30) + " GiB): " + path);
    }
    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("HostHugePageDma: mmap failed for prefix ring file: " + path);
    }
    r.ptr          = ptr;
    r.bytes        = aligned;
    r.is_mmap_file = true;
    r.fd           = fd;
    return r;
#endif
}

void HostHugePageDma::free_hugepage(HugePageRegion& r) {
    if (r.ptr != nullptr) {
        if (r.cuda_registered) {
            cudaHostUnregister(r.ptr);
        }
#if defined(_WIN32)
        if (r.is_mmap_file) {
            hf::win::FileMap fm;
            fm.addr    = r.ptr;
            fm.size    = r.bytes;
            fm.file    = static_cast<HANDLE>(r.win_file);
            fm.mapping = static_cast<HANDLE>(r.win_mapping);
            hf::win::unmap_file(fm);
        } else {
            hf::win::anon_unmap(r.ptr);
        }
#else
        if (r.is_mmap_file) {
            munmap(r.ptr, r.bytes);
            if (r.fd >= 0) close(r.fd);
        } else if (r.is_hugetlb) {
            munmap(r.ptr, r.bytes);
        } else {
            free(r.ptr);
        }
#endif
    }
    r = HugePageRegion{};
}

HostHugePageDma::~HostHugePageDma() {
    release();
}

void HostHugePageDma::init(int device_id, int max_batch_tokens, bool strict_hugepages,
                           bool alloc_prefix_ring, bool alloc_tier2_cold_kv, size_t prefix_ring_gib,
                           bool mmap_ngram, const std::string& prefix_ring_file, size_t tier2_kv_bytes) {
    release();
    device_id_ = device_id;
    max_tokens_ = max_batch_tokens;
    mmap_ngram_ = mmap_ngram;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    int low_prio = 0, high_prio = 0;
    HF_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    HF_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_dma_, cudaStreamNonBlocking, high_prio));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&event_embed_ready_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&event_dma_ready_, cudaEventDisableTiming));
    pending_ple_dma_ = {};
    if (mmap_ngram_ && ple_io_uring_enabled()) {
        ple_io_.init();
    }

    // 1. 9.84 GiB EXL3-4bpw ngram_embedding table (skipped when --mmap-ngram streams directly from SSD!)
    if (!mmap_ngram_) {
        const size_t ngram_bytes = static_cast<size_t>(ModelConfig::PLE_TOTAL_ROWS) * ModelConfig::PLE_ROW_BYTES;
        ngram_region_ = alloc_hugepage(ngram_bytes, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);
    }

    // 2. 0.95 GiB lossless BF16 embed_tokens (248,320 x 2,048 x 2 B)
    const size_t embed_bytes = static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16);
    embed_region_ = alloc_hugepage(embed_bytes, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);

    // 3. Optional Prefix Imprint Ring Cache (default 24 GiB, or sparse SSD-backed mmap file!)
    if (alloc_prefix_ring && prefix_ring_gib > 0) {
        if (!prefix_ring_file.empty()) {
            prefix_ring_region_ = alloc_mmap_file(prefix_ring_file, prefix_ring_gib << 30);
        } else {
            prefix_ring_region_ = alloc_hugepage(prefix_ring_gib << 30, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);
        }
    }

    // 4. Optional Tier-2 Overflow Cold QSA KV Pool (default 20 GiB, or exact size for --tier2-max-tokens)
    if (alloc_tier2_cold_kv && tier2_kv_bytes > 0) {
        tier2_kv_region_ = alloc_hugepage(tier2_kv_bytes, /*read_only=*/false, strict_hugepages, /*register_cuda=*/true);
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
                 "prefix_ring=%.1f GiB (%s), tier2_kv=%.1f GiB\n",
                 double(ngram_region_.bytes) / double(1ULL << 30),
                 mmap_ngram_ ? "ssd-mmap" : (ngram_region_.is_hugetlb ? "hugetlb" : "thp"),
                 double(embed_region_.bytes) / double(1ULL << 30), embed_region_.is_hugetlb ? "hugetlb" : "thp",
                 double(prefix_ring_region_.bytes) / double(1ULL << 30),
                 prefix_ring_region_.is_mmap_file ? "ssd-mmap" : (prefix_ring_region_.bytes ? "ram" : "off"),
                 double(tier2_kv_region_.bytes) / double(1ULL << 30));
}

void HostHugePageDma::mount_mmap_ngram_shards(const std::vector<NgramMmapShardDesc>& shards) {
    (void)ple_io_.wait_async();
    pending_ple_dma_ = {};
    for (auto& f : ngram_mmap_files_) {
#if defined(_WIN32)
        hf::win::FileMap fm;
        fm.addr    = f.addr;
        fm.size    = f.size;
        fm.file    = static_cast<HANDLE>(f.win_file);
        fm.mapping = static_cast<HANDLE>(f.win_mapping);
        hf::win::unmap_file(fm);
#else
        if (f.addr && f.addr != MAP_FAILED) munmap(f.addr, f.size);
        if (f.fd >= 0) close(f.fd);
#endif
    }
    ngram_mmap_files_.clear();
    ngram_shards_.clear();

    std::unordered_map<std::string, size_t> path_to_idx;
    size_t row_cursor = 0;
    size_t total_bytes = 0;
    ngram_shards_.reserve(shards.size());

    for (const auto& s : shards) {
        if (s.nbytes % ModelConfig::PLE_ROW_BYTES != 0) {
            throw std::runtime_error("HostHugePageDma: ngram shard size not divisible by PLE_ROW_BYTES");
        }
        auto it = path_to_idx.find(s.path);
        size_t fidx = 0;
        if (it == path_to_idx.end()) {
#if defined(_WIN32)
            hf::win::FileMap fm;
            std::string err;
            if (!hf::win::map_file_read(s.path, fm, err)) {
                throw std::runtime_error("HostHugePageDma: " + err);
            }
            NgramMmapFile entry;
            entry.addr        = fm.addr;
            entry.size        = fm.size;
            entry.win_file    = fm.file;
            entry.win_mapping = fm.mapping;
            fidx = ngram_mmap_files_.size();
            ngram_mmap_files_.push_back(entry);
            path_to_idx.emplace(s.path, fidx);
#else
            int fd = open(s.path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("HostHugePageDma: open failed for " + s.path);
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size <= 0) {
                close(fd);
                throw std::runtime_error("HostHugePageDma: fstat failed for " + s.path);
            }
            const size_t fsize = static_cast<size_t>(st.st_size);
            void* addr = mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
            if (addr == MAP_FAILED) {
                close(fd);
                throw std::runtime_error("HostHugePageDma: mmap failed for " + s.path);
            }
            madvise(addr, fsize, MADV_RANDOM);
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            fidx = ngram_mmap_files_.size();
            ngram_mmap_files_.push_back({fd, addr, fsize});
            path_to_idx.emplace(s.path, fidx);
#endif
        } else {
            fidx = it->second;
        }
        const auto& mf = ngram_mmap_files_[fidx];
        if (s.file_offset + s.nbytes > mf.size) {
            throw std::runtime_error("HostHugePageDma: ngram shard offset out of file bounds");
        }
        const size_t n_rows = s.nbytes / ModelConfig::PLE_ROW_BYTES;
        NgramShardView view{};
        view.ptr         = static_cast<const uint8_t*>(mf.addr) + s.file_offset;
        view.row_start   = row_cursor;
        view.row_end     = row_cursor + n_rows;
        view.fd          = mf.fd;
        view.file_offset = s.file_offset;
#if defined(_WIN32)
        view.win_file    = mf.win_file;
#endif
        ngram_shards_.push_back(view);
        row_cursor  += n_rows;
        total_bytes += s.nbytes;
    }
    if (ple_io_uring_enabled() && !ple_io_.initialized()) {
        ple_io_.init();
    }
    std::fprintf(stderr,
                 "[Loader] Mounted %zu EXL3-4bpw ngram shards (%.2f GiB) via SSD mmap + %s (0 GiB pinned RAM)\n",
                 ngram_shards_.size(), double(total_bytes) / double(1ULL << 30), ple_io_backend());
}

PleReadOp HostHugePageDma::resolve_ngram_read_op(int64_t row_id, void* dst) const {
    if (row_id < 0 || row_id >= ModelConfig::PLE_TOTAL_ROWS) row_id = 0;
    const size_t r = static_cast<size_t>(row_id);
    size_t lo = 0, hi = ngram_shards_.size();
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (ngram_shards_[mid].row_end <= r) lo = mid + 1;
        else hi = mid;
    }
    const auto& sh = ngram_shards_[(lo < ngram_shards_.size()) ? lo : 0];
    PleReadOp op{};
    op.fd = sh.fd;
#if defined(_WIN32)
    op.win_file = sh.win_file;
#endif
    op.offset = static_cast<uint64_t>(sh.file_offset + (r - sh.row_start) * ModelConfig::PLE_ROW_BYTES);
    op.dst = dst;
    op.len = ModelConfig::PLE_ROW_BYTES;
    return op;
}

const int16_t* HostHugePageDma::ngram_row_ptr(int64_t row_id) const {
    if (row_id < 0 || row_id >= ModelConfig::PLE_TOTAL_ROWS) row_id = 0;
    if (!ngram_shards_.empty()) {
        const size_t r = static_cast<size_t>(row_id);
        size_t lo = 0, hi = ngram_shards_.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (ngram_shards_[mid].row_end <= r) lo = mid + 1;
            else hi = mid;
        }
        if (lo >= ngram_shards_.size()) {
            return reinterpret_cast<const int16_t*>(ngram_shards_[0].ptr);
        }
        const auto& sh = ngram_shards_[lo];
        return reinterpret_cast<const int16_t*>(sh.ptr + (r - sh.row_start) * ModelConfig::PLE_ROW_BYTES);
    }
    return ngram_table_ptr() + static_cast<size_t>(row_id) * ModelConfig::PLE_ROW_WORDS;
}

void HostHugePageDma::release() {
    ple_io_.shutdown();
    pending_ple_dma_ = {};
    ple_ops_scratch_.clear();
    if (h_embed_stage_) { cudaFreeHost(h_embed_stage_); h_embed_stage_ = nullptr; }
    if (h_ngram_stage_) { cudaFreeHost(h_ngram_stage_); h_ngram_stage_ = nullptr; }
    if (h_ngram_inv_stage_) { cudaFreeHost(h_ngram_inv_stage_); h_ngram_inv_stage_ = nullptr; }
    if (h_ngram_heads_stage_) { cudaFreeHost(h_ngram_heads_stage_); h_ngram_heads_stage_ = nullptr; }
    h_uids_scratch_.clear();

    for (auto& f : ngram_mmap_files_) {
#if defined(_WIN32)
        hf::win::FileMap fm;
        fm.addr    = f.addr;
        fm.size    = f.size;
        fm.file    = static_cast<HANDLE>(f.win_file);
        fm.mapping = static_cast<HANDLE>(f.win_mapping);
        hf::win::unmap_file(fm);
#else
        if (f.addr && f.addr != MAP_FAILED) munmap(f.addr, f.size);
        if (f.fd >= 0) close(f.fd);
#endif
    }
    ngram_mmap_files_.clear();
    ngram_shards_.clear();
    mmap_ngram_ = false;

    free_hugepage(tier2_kv_region_);
    free_hugepage(prefix_ring_region_);
    free_hugepage(embed_region_);
    free_hugepage(ngram_region_);

    if (event_embed_ready_) { cudaEventDestroy(event_embed_ready_); event_embed_ready_ = nullptr; }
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

namespace {

// FP32 -> BF16 row conversion for visual embedding overrides.
void f32_row_to_bf16(const float* src, __nv_bfloat16* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = __float2bfloat16(src[i]);
}

} // namespace

void HostHugePageDma::set_visual_embedding_override(int64_t image_pad_id,
                                                    int64_t video_pad_id,
                                                    std::vector<float> rows) {
    visual_override_image_pad_id_ = image_pad_id;
    visual_override_video_pad_id_ = video_pad_id;
    visual_override_cursor_ = 0;
    visual_override_rows_ = std::move(rows);
}

void HostHugePageDma::clear_visual_embedding_override() {
    visual_override_image_pad_id_ = -1;
    visual_override_video_pad_id_ = -1;
    visual_override_cursor_ = 0;
    visual_override_rows_.clear();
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
    // Ensure any previous unfinished async NVMe batch (e.g., cancelled mid-Layer-0) is drained
    // before mutating pinned staging buffers.
    if (pending_ple_dma_.active) {
        (void)ple_io_.wait_async();
        pending_ple_dma_.active = false;
    }

    // 1. Gather BF16 token embeddings from 2 MB HugePages -> pinned stage -> async DMA
    if (fetch_embed && d_embed_dst != nullptr) {
        const __nv_bfloat16* emb_base = embed_table_ptr();
        const bool has_visual = !visual_override_rows_.empty();
        for (int i = 0; i < seq_len; ++i) {
            int64_t tid = history_ids[ctx_len + i];
            // Visual override: when this token is an image/video pad, replace the
            // embed_tokens lookup with the next precomputed ViT row (FP32 -> BF16).
            // Pads are matched by TOKEN ID (not position) so chunked prefill can't
            // desync them; rows are consumed in order via the persistent cursor.
            if (has_visual &&
                (tid == visual_override_image_pad_id_ || tid == visual_override_video_pad_id_) &&
                visual_override_cursor_ * ModelConfig::HIDDEN_SIZE < visual_override_rows_.size()) {
                f32_row_to_bf16(visual_override_rows_.data() +
                                    visual_override_cursor_ * ModelConfig::HIDDEN_SIZE,
                                h_embed_stage_ + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                                ModelConfig::HIDDEN_SIZE);
                ++visual_override_cursor_;
                continue;
            }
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
    HF_CUDA_CHECK(cudaEventRecord(event_embed_ready_, stream_dma_));

    // 2. Pre-Layer-0 Lookahead: compute & deduplicate all 8 bigram + 8 trigram row indices
    const int num_unique = compute_ngram_hashes_cpu(
        history_ids, ctx_len, seq_len,
        h_uids_scratch_.data(), h_ngram_inv_stage_, h_ngram_heads_stage_);

    // 3a. Async io_uring NVMe path (--mmap-ngram + NEFON_PLE_IO_URING=1): submit all unique
    //     reads to the persistent background worker and return immediately so GPU Layer 0
    //     executes concurrently with NVMe I/O; H2D DMA chains inside `wait_ple_on_stream`.
    if (!ngram_shards_.empty() && ple_io_uring_enabled()) {
        ple_ops_scratch_.resize(static_cast<size_t>(num_unique));
        for (int u = 0; u < num_unique; ++u) {
            ple_ops_scratch_[static_cast<size_t>(u)] = resolve_ngram_read_op(
                h_uids_scratch_[static_cast<size_t>(u)],
                h_ngram_stage_ + static_cast<size_t>(u) * ModelConfig::PLE_ROW_WORDS);
        }
        ple_io_.submit_async(ple_ops_scratch_);
        pending_ple_dma_.active = true;
        pending_ple_dma_.num_unique = num_unique;
        pending_ple_dma_.seq_len = seq_len;
        pending_ple_dma_.d_ngram_rows_dst = d_ngram_rows_dst;
        pending_ple_dma_.d_ngram_inv_dst = d_ngram_inv_dst;
        pending_ple_dma_.d_ngram_heads_dst = d_ngram_heads_dst;
        return num_unique;
    }

    // 3b. RAM HugePage path (or NEFON_PLE_IO_URING=0 legacy mmap baseline)
    for (int u = 0; u < num_unique; ++u) {
        int64_t row_id = h_uids_scratch_[static_cast<size_t>(u)];
        std::memcpy(h_ngram_stage_ + static_cast<size_t>(u) * ModelConfig::PLE_ROW_WORDS,
                    ngram_row_ptr(row_id),
                    ModelConfig::PLE_ROW_BYTES);
    }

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
    if (pending_ple_dma_.active) {
        (void)ple_io_.wait_async();
        pending_ple_dma_.active = false;
    }

    // 1. Gather BF16 embeddings across all spans in contiguous order
    const __nv_bfloat16* emb_base = embed_table_ptr();
    const bool has_visual = !visual_override_rows_.empty();
    for (int sp = 0; sp < num_spans; ++sp) {
        const int p0 = span_starts[sp];
        if (p0 < 0) throw std::runtime_error("HostHugePageDma: negative span start");
        for (int i = 0; i < span_len; ++i) {
            int64_t tid = full_tokens[p0 + i];
            // Visual override: match pads by TOKEN ID (not position) so chunked
            // prefill can't desync them; consume rows in order via the cursor.
            if (has_visual &&
                (tid == visual_override_image_pad_id_ || tid == visual_override_video_pad_id_) &&
                visual_override_cursor_ * ModelConfig::HIDDEN_SIZE < visual_override_rows_.size()) {
                f32_row_to_bf16(visual_override_rows_.data() +
                                    visual_override_cursor_ * ModelConfig::HIDDEN_SIZE,
                                h_embed_stage_ + static_cast<size_t>(sp * span_len + i) * ModelConfig::HIDDEN_SIZE,
                                ModelConfig::HIDDEN_SIZE);
                ++visual_override_cursor_;
                continue;
            }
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
    HF_CUDA_CHECK(cudaEventRecord(event_embed_ready_, stream_dma_));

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

    if (!ngram_shards_.empty() && ple_io_uring_enabled()) {
        ple_ops_scratch_.resize(static_cast<size_t>(num_unique));
        for (int i = 0; i < num_unique; ++i) {
            ple_ops_scratch_[static_cast<size_t>(i)] = resolve_ngram_read_op(
                h_uids_scratch_[static_cast<size_t>(i)],
                h_ngram_stage_ + static_cast<size_t>(i) * ModelConfig::PLE_ROW_WORDS);
        }
        ple_io_.submit_async(ple_ops_scratch_);
        pending_ple_dma_.active = true;
        pending_ple_dma_.num_unique = num_unique;
        pending_ple_dma_.seq_len = seq_len;
        pending_ple_dma_.d_ngram_rows_dst = d_ngram_rows_dst;
        pending_ple_dma_.d_ngram_inv_dst = d_ngram_inv_dst;
        pending_ple_dma_.d_ngram_heads_dst = d_ngram_heads_dst;
        return num_unique;
    }

    for (int i = 0; i < num_unique; ++i) {
        int64_t row_id = h_uids_scratch_[static_cast<size_t>(i)];
        std::memcpy(h_ngram_stage_ + static_cast<size_t>(i) * ModelConfig::PLE_ROW_WORDS,
                    ngram_row_ptr(row_id),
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

void HostHugePageDma::wait_embed_on_stream(cudaStream_t stream_compute) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, event_embed_ready_, 0));
}

void HostHugePageDma::wait_ple_on_stream(cudaStream_t stream_compute) {
    if (pending_ple_dma_.active) {
        (void)ple_io_.wait_async();
        const PendingPleDma p = pending_ple_dma_;
        pending_ple_dma_.active = false;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            p.d_ngram_rows_dst, h_ngram_stage_,
            static_cast<size_t>(p.num_unique) * ModelConfig::PLE_ROW_BYTES,
            cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            p.d_ngram_inv_dst, h_ngram_inv_stage_,
            static_cast<size_t>(p.seq_len) * ModelConfig::PLE_NUM_HEADS * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            p.d_ngram_heads_dst, h_ngram_heads_stage_,
            static_cast<size_t>(p.num_unique) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_dma_));
        HF_CUDA_CHECK(cudaEventRecord(event_dma_ready_, stream_dma_));
    }
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, event_dma_ready_, 0));
}

void HostHugePageDma::wait_dma_on_stream(cudaStream_t stream_compute) {
    wait_embed_on_stream(stream_compute);
    wait_ple_on_stream(stream_compute);
}

bool HostHugePageDma::pack_m1_token_host(
    const int64_t hist3[3],
    __nv_bfloat16* dst_embed,
    int16_t* dst_ngram_rows
) {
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

    if (!ngram_shards_.empty() && ple_io_uring_enabled()) {
        PleReadOp ops[ModelConfig::PLE_NUM_HEADS];
        for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
            ops[h] = resolve_ngram_read_op(
                uids[h], dst_ngram_rows + static_cast<size_t>(h) * ModelConfig::PLE_ROW_WORDS);
        }
        ple_io_.read_batch_sync(ops, ModelConfig::PLE_NUM_HEADS);
        return true;
    }

    for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
        int64_t row_id = uids[h];
        std::memcpy(dst_ngram_rows + static_cast<size_t>(h) * ModelConfig::PLE_ROW_WORDS,
                    ngram_row_ptr(row_id),
                    ModelConfig::PLE_ROW_BYTES);
    }
    return true;
}

bool HostHugePageDma::pack_multi_tokens_host(
    const int64_t (*hist3_list)[3],
    int count,
    __nv_bfloat16* dst_embed,
    int16_t* dst_ngram_rows
) {
    if (!disjoint_heads_ || count <= 0) return false;
    const __nv_bfloat16* emb_base = embed_table_ptr();
    const bool use_async_batch = !ngram_shards_.empty() && ple_io_uring_enabled();
    if (use_async_batch) {
        ple_ops_scratch_.clear();
        ple_ops_scratch_.reserve(static_cast<size_t>(count) * ModelConfig::PLE_NUM_HEADS);
    }
    for (int m = 0; m < count; ++m) {
        int64_t tid = hist3_list[m][2];
        if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = ModelConfig::PLE_EOS_TOKEN_ID;
        std::memcpy(dst_embed + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE,
                    emb_base + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                    ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));

        int64_t uids[ModelConfig::PLE_NUM_HEADS];
        int32_t inv[ModelConfig::PLE_NUM_HEADS];
        int32_t heads[ModelConfig::PLE_NUM_HEADS];
        compute_ngram_hashes_cpu(hist3_list[m], /*ctx_len=*/2, /*seq_len=*/1, uids, inv, heads);

        int16_t* row_dst_base = dst_ngram_rows +
            static_cast<size_t>(m) * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS;
        if (use_async_batch) {
            for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
                ple_ops_scratch_.push_back(resolve_ngram_read_op(
                    uids[h], row_dst_base + static_cast<size_t>(h) * ModelConfig::PLE_ROW_WORDS));
            }
        } else {
            for (int h = 0; h < ModelConfig::PLE_NUM_HEADS; ++h) {
                std::memcpy(row_dst_base + static_cast<size_t>(h) * ModelConfig::PLE_ROW_WORDS,
                            ngram_row_ptr(uids[h]),
                            ModelConfig::PLE_ROW_BYTES);
            }
        }
    }
    if (use_async_batch && !ple_ops_scratch_.empty()) {
        ple_io_.read_batch_sync(ple_ops_scratch_.data(), ple_ops_scratch_.size());
    }
    return true;
}

} // namespace hf
