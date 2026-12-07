#include "photon_adapter.cuh"

#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hf {

void Tier2ColdKvPool::init_from_mapped_region(void* mapped_host_ptr, size_t bytes, int vram_cap_tokens) {
    destroy();
    if (!mapped_host_ptr || bytes < (64ULL << 20)) return;

    vram_token_cap = vram_cap_tokens;
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE;
    constexpr size_t BLK_PAGE = QsaPagedKvCache::BLOCKS_PAGE;
    constexpr size_t BYTES_PER_PAGE_10L =
        10ULL * (2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::GROUPS_HEAD * sizeof(half) +
                 1ULL * BLK_PAGE * QsaPagedKvCache::IDX_DIM * sizeof(half));

    const size_t num_pages = (bytes - (4ULL << 20)) / BYTES_PER_PAGE_10L;
    if (num_pages == 0) return;
    cold_max_tokens = static_cast<int>(num_pages * PAGE_TOK);

    const size_t kv_bytes  = align_up(10ULL * cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes  = align_up(10ULL * cold_max_tokens * 2 * 8   * sizeof(half),   4096);

    host_base = mapped_host_ptr;
    host_bytes = bytes;
    owns_mapping = false;
    used_hugetlb = true;

    void* d_base_v = nullptr;
    HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_base_v, host_base, 0));
    uint8_t* p = static_cast<uint8_t*>(d_base_v);
    d_k_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_v_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_k_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_v_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_idx_pool = reinterpret_cast<half*>(p);

    enabled = true;
    std::fprintf(stderr,
                 "[Tier2 Cold KV] Attached %.2f GiB 2MB HugePages -> +%d cold Mode-A tokens (total capacity %d tokens!)\n",
                 double(host_bytes) / (1024.0 * 1024.0 * 1024.0),
                 cold_max_tokens, vram_token_cap + cold_max_tokens);
}

void Tier2ColdKvPool::init(int vram_cap_tokens, size_t max_host_bytes, bool strict_hugepages) {
    destroy();
    if (max_host_bytes < (64ULL << 20)) return;

    vram_token_cap = vram_cap_tokens;

    // Per-256-token page across all 10 QSA layers = 2,949,120 B (2.8125 MiB = 11.25 KiB/tok)
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE; // 256
    constexpr size_t BLK_PAGE = QsaPagedKvCache::BLOCKS_PAGE; // 64
    constexpr size_t BYTES_PER_PAGE_10L =
        10ULL * (2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::GROUPS_HEAD * sizeof(half) +
                 1ULL * BLK_PAGE * QsaPagedKvCache::IDX_DIM * sizeof(half));

    const size_t usable = max_host_bytes - (4ULL << 20);
    const size_t num_pages = usable / BYTES_PER_PAGE_10L;
    if (num_pages == 0) return;

    cold_max_tokens = static_cast<int>(num_pages * PAGE_TOK);

    const size_t kv_bytes  = align_up(10ULL * cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes  = align_up(10ULL * cold_max_tokens * 2 * 8   * sizeof(half),   4096);
    const size_t idx_bytes = align_up(10ULL * (cold_max_tokens / 4) * 128 * sizeof(half), 4096);
    const size_t total_raw = kv_bytes * 2 + sc_bytes * 2 + idx_bytes;
    host_bytes = align_up(total_raw, 2ULL << 20); // 2 MiB HugePage alignment

    void* ptr = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
    if (ptr != MAP_FAILED) {
        used_hugetlb = true;
    } else {
        if (strict_hugepages) {
            throw std::runtime_error("Tier2ColdKvPool failed 2MB HugePage mmap (" +
                                     std::to_string(host_bytes >> 20) + " MiB)");
        }
        ptr = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("Tier2ColdKvPool failed fallback mmap");
        }
#ifdef MADV_HUGEPAGE
        madvise(ptr, host_bytes, MADV_HUGEPAGE);
#endif
        used_hugetlb = false;
    }

    host_base = ptr;
    owns_mapping = true;
    HF_CUDA_CHECK(cudaHostRegister(host_base, host_bytes, cudaHostRegisterMapped));

    void* d_base_v = nullptr;
    HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_base_v, host_base, 0));
    uint8_t* p = static_cast<uint8_t*>(d_base_v);

    d_k_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_v_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_k_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_v_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_idx_pool = reinterpret_cast<half*>(p);

    enabled = true;
    std::fprintf(stderr,
                 "[Tier2 Cold KV] Mapped %.2f GiB %s -> +%d cold Mode-A tokens (total capacity %d tokens!)\n",
                 double(host_bytes) / (1024.0 * 1024.0 * 1024.0),
                 used_hugetlb ? "2MB HugePages" : "THP mmap",
                 cold_max_tokens, vram_token_cap + cold_max_tokens);
}

void Tier2ColdKvPool::destroy() {
    if (host_base && owns_mapping) {
        cudaHostUnregister(host_base);
        munmap(host_base, host_bytes);
    }
    host_base = nullptr;
    owns_mapping = false;
    d_k_int8 = nullptr;
    d_v_int8 = nullptr;
    d_k_scale = nullptr;
    d_v_scale = nullptr;
    d_idx_pool = nullptr;
    host_bytes = 0;
    vram_token_cap = 0;
    cold_max_tokens = 0;
    used_hugetlb = false;
    enabled = false;
}

} // namespace hf
