#include "prefix_ring_cache.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace hf {

namespace {


struct KVarNRingLayout {
    size_t main_tiles_bytes;
    size_t main_idx_off;
    size_t main_idx_bytes;
    size_t non_sink_bytes;
    size_t main_sink_off;
    size_t main_sink_bytes;
    size_t total_bytes;
};

static inline size_t kvarn_align256(size_t v) { return (v + 255ULL) & ~255ULL; }

// Compact KVarN ring slot: MAIN tiles + idx followed by the sink tiles at the end
// so chunks c > 0 only DMA `non_sink_bytes` (9.45 MiB for K4V2, 11.95 MiB for K4V4).
static KVarNRingLayout make_kvarn_ring_layout(int tile_bytes) {
    KVarNRingLayout l{};
    const size_t tb = static_cast<size_t>(tile_bytes);
    l.main_tiles_bytes = 10ULL * 16ULL * 2ULL * tb;
    l.main_idx_off     = kvarn_align256(l.main_tiles_bytes);
    l.main_idx_bytes   = 10ULL * 512ULL * 128ULL * sizeof(half);
    l.non_sink_bytes   = kvarn_align256(l.main_idx_off + l.main_idx_bytes);
    l.main_sink_off    = kvarn_align256(l.non_sink_bytes);
    l.main_sink_bytes  = 10ULL * 2ULL * 128ULL * 2ULL * 256ULL * sizeof(half);
    l.total_bytes      = kvarn_align256(l.main_sink_off + l.main_sink_bytes);
    return l;
}

static inline bool prefix_async_dma_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_PREFIX_ASYNC_DMA");
        return s != nullptr && s[0] != '\0' && std::atoi(s) != 0;
    }();
    return enabled;
}

static inline bool statetier_int8_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_STATETIER_INT8");
        return s != nullptr && s[0] != '\0' && std::atoi(s) != 0;
    }();
    return enabled;
}

struct KVarNTailLayout {
    size_t state_off;            // 0 (relative to slot)
    size_t packed_off;           // offset of packed tail region in host slot (after state)
    size_t main_tiles_off;       // 0 (relative to packed region)
    size_t main_tiles_layer_bytes;
    size_t main_tiles_bytes;
    size_t main_idx_off;
    size_t main_idx_layer_bytes;
    size_t main_idx_bytes;
    size_t main_tail_off;
    size_t main_tail_k_bytes;    // one direction (10 layers)
    size_t packed_end;
    int n_tiles;
    int n_idx_blks;
};

static inline size_t kvarn_align2m(size_t v) {
    constexpr size_t A = 2ULL << 20;
    return (v + (A - 1)) & ~(A - 1);
}

static KVarNTailLayout make_kvarn_tail_layout(int tile_bytes, int n_tiles, int n_idx_blks, size_t state_bytes) {
    KVarNTailLayout l{};
    l.n_tiles = n_tiles;
    l.n_idx_blks = n_idx_blks;
    l.state_off = 0;
    l.packed_off = kvarn_align256(state_bytes);
    l.main_tiles_off = 0;
    l.main_tiles_layer_bytes = static_cast<size_t>(n_tiles) * 2ULL * static_cast<size_t>(tile_bytes);
    l.main_tiles_bytes = 10ULL * l.main_tiles_layer_bytes;
    l.main_idx_off = kvarn_align256(l.main_tiles_bytes);
    l.main_idx_layer_bytes = static_cast<size_t>(n_idx_blks) * 128ULL * sizeof(half);
    l.main_idx_bytes = 10ULL * l.main_idx_layer_bytes;
    l.main_tail_off = kvarn_align256(l.main_idx_off + l.main_idx_bytes);
    l.main_tail_k_bytes = 10ULL * 256ULL * 2ULL * 256ULL * sizeof(half);
    l.packed_end = kvarn_align256(l.main_tail_off + 2ULL * l.main_tail_k_bytes);
    return l;
}
// ============================================================================
// Pure C++20 BLAKE3-128 (exact RFC/spec G-function & 7 rounds, zero external deps!)
// ============================================================================
constexpr uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constexpr uint8_t B3_MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void b3_round(uint32_t s[16], const uint32_t m[16]) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
}

inline void b3_compress(uint32_t cv[8], const uint32_t block[16], uint64_t counter, uint32_t block_len, uint32_t flags) {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block, 64);
    for (int r = 0; r < 7; ++r) {
        b3_round(s, m);
        if (r < 6) {
            uint32_t pm[16];
            for (int i = 0; i < 16; ++i) pm[i] = m[B3_MSG_PERM[i]];
            std::memcpy(m, pm, 64);
        }
    }
    for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

// ============================================================================
// GPU Pack / Unpack Kernels for 2,048-token QSA KV Chunks (22.5 MiB contiguous)
// Overlaps 100% with PCIe Gen4 DMA (~0.8 ms GPU vs ~0.92 ms PCIe per chunk!)
// ============================================================================
__global__ __launch_bounds__(256)
void prefix_pack_kv_chunk_kernel(
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int max_tokens,
    int max_blocks,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS; // 2048
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. K & V int8: per layer T * 512 = 1,048,576 bytes = 65,536 uint4
    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const uint4* src_k = reinterpret_cast<const uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * T * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    for (int i = tid; i < KV_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    // 2. K & V scales: per layer T * 16 halfs = 65,536 bytes = 4,096 uint4
    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const uint4* src_ks = reinterpret_cast<const uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    const uint4* src_vs = reinterpret_cast<const uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    for (int i = tid; i < SC_U4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    // 3. Indexer pool: per layer 512 * 128 halfs = 131,072 bytes = 8,192 uint4
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kv_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int max_tokens,
    int max_blocks,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS;
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * T * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    uint4* dst_k = reinterpret_cast<uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    for (int i = tid; i < KV_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    uint4* dst_ks = reinterpret_cast<uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    uint4* dst_vs = reinterpret_cast<uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    for (int i = tid; i < SC_U4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    if (idx_pool != nullptr) {
        constexpr int IDX_U4 = (B * 128 * 2) / 16;
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const int blk_start = tok_start >> 2;
        const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
        const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + idx_base + static_cast<size_t>(l) * B * 128 * 2);
        uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
        for (int i = tid; i < IDX_U4; i += stride) {
            dst_idx[i] = src_idx[i];
        }
    }
}

// ============================================================================
// Tier-2 Cold KV (Host DRAM) <-> packed 22.5 MiB chunk.  K/V/scales are a plain
// host memcpy (zero PCIe); only the 1.25 MiB idx_pool slice crosses the bus when
// the indexer pool lives in VRAM (has_vram_idx).
// ============================================================================
void pack_tier2_chunk_to_host(
    const Tier2ColdKvPool& t2,
    int ctok_start,
    uint8_t* h_dst,
    cudaStream_t stream
) {
    constexpr size_t T = PrefixRingCache::BLOCK_TOKENS; // 2048
    constexpr size_t B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const size_t t2_kv_stride = static_cast<size_t>(t2.cold_max_tokens) * 512;
    const size_t t2_sc_stride = static_cast<size_t>(t2.cold_max_tokens) * 16;
    const size_t t2_idx_stride = static_cast<size_t>(t2.cold_max_tokens >> 2) * 128;

    const size_t sc_base  = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;

    const size_t kv_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 8 * sizeof(half), 4096);
    const uint8_t* hp = static_cast<const uint8_t*>(t2.host_base);
    const int8_t* h_k_int8   = reinterpret_cast<const int8_t*>(hp); hp += kv_bytes;
    const int8_t* h_v_int8   = reinterpret_cast<const int8_t*>(hp); hp += kv_bytes;
    const half*   h_k_scale  = reinterpret_cast<const half*>(hp);   hp += sc_bytes;
    const half*   h_v_scale  = reinterpret_cast<const half*>(hp);   hp += sc_bytes;
    const half*   h_idx_pool = reinterpret_cast<const half*>(hp);

    // Make GPU writes to Tier-2 mapped memory / d_idx_pool visible before the CPU copies.
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int l = 0; l < 10; ++l) {
        std::memcpy(h_dst + static_cast<size_t>(l) * T * 512,
                    h_k_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    T * 512);
        std::memcpy(h_dst + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512,
                    h_v_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    T * 512);
        std::memcpy(h_dst + sc_base + static_cast<size_t>(l) * T * 16 * 2,
                    h_k_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    T * 16 * 2);
        std::memcpy(h_dst + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2,
                    h_v_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    T * 16 * 2);
    }

    const int cblk_start = ctok_start >> 2;
    if (t2.has_vram_idx && t2.has_vram_idx_i8 && t2.d_idx_i8 != nullptr && t2.d_idx_sc != nullptr) {
        const size_t t2_sc_blk_stride = static_cast<size_t>(t2.cold_max_tokens >> 2);
        std::vector<int8_t> tmp_i8(10ULL * B * 128);
        std::vector<half>   tmp_sc(10ULL * B);
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                tmp_i8.data() + static_cast<size_t>(l) * B * 128,
                t2.d_idx_i8 + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                B * 128, cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                tmp_sc.data() + static_cast<size_t>(l) * B,
                t2.d_idx_sc + l * t2_sc_blk_stride + static_cast<size_t>(cblk_start),
                B * sizeof(half), cudaMemcpyDeviceToHost, stream));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        half* dst_idx = reinterpret_cast<half*>(h_dst + idx_base);
        for (int l = 0; l < 10; ++l) {
            for (size_t b = 0; b < B; ++b) {
                const float sc = __half2float(tmp_sc[static_cast<size_t>(l) * B + b]);
                const int8_t* src_row = tmp_i8.data() + (static_cast<size_t>(l) * B + b) * 128;
                half* dst_row = dst_idx + (static_cast<size_t>(l) * B + b) * 128;
                for (int d = 0; d < 128; ++d) dst_row[d] = __float2half(float(src_row[d]) * sc);
            }
        }
    } else if (t2.has_vram_idx) {
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                t2.d_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                B * 128 * 2, cudaMemcpyDeviceToHost, stream));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        for (int l = 0; l < 10; ++l) {
            std::memcpy(h_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                        h_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                        B * 128 * 2);
        }
    }
}

void unpack_host_chunk_to_tier2(
    const uint8_t* h_src,
    Tier2ColdKvPool& t2,
    int ctok_start,
    cudaStream_t stream_dma
) {
    constexpr size_t T = PrefixRingCache::BLOCK_TOKENS;
    constexpr size_t B = PrefixRingCache::BLOCK_IDX_BLKS;
    const size_t t2_kv_stride = static_cast<size_t>(t2.cold_max_tokens) * 512;
    const size_t t2_sc_stride = static_cast<size_t>(t2.cold_max_tokens) * 16;
    const size_t t2_idx_stride = static_cast<size_t>(t2.cold_max_tokens >> 2) * 128;

    const size_t sc_base  = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;

    const size_t kv_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 8 * sizeof(half), 4096);
    uint8_t* hp = static_cast<uint8_t*>(t2.host_base);
    int8_t* h_k_int8   = reinterpret_cast<int8_t*>(hp); hp += kv_bytes;
    int8_t* h_v_int8   = reinterpret_cast<int8_t*>(hp); hp += kv_bytes;
    half*   h_k_scale  = reinterpret_cast<half*>(hp);   hp += sc_bytes;
    half*   h_v_scale  = reinterpret_cast<half*>(hp);   hp += sc_bytes;
    half*   h_idx_pool = reinterpret_cast<half*>(hp);

    for (int l = 0; l < 10; ++l) {
        std::memcpy(h_k_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    h_src + static_cast<size_t>(l) * T * 512,
                    T * 512);
        std::memcpy(h_v_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    h_src + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512,
                    T * 512);
        std::memcpy(h_k_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    h_src + sc_base + static_cast<size_t>(l) * T * 16 * 2,
                    T * 16 * 2);
        std::memcpy(h_v_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    h_src + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2,
                    T * 16 * 2);
    }

    const int cblk_start = ctok_start >> 2;
    if (t2.has_vram_idx && t2.has_vram_idx_i8 && t2.d_idx_i8 != nullptr && t2.d_idx_sc != nullptr) {
        const size_t t2_sc_blk_stride = static_cast<size_t>(t2.cold_max_tokens >> 2);
        std::vector<int8_t> tmp_i8(10ULL * B * 128);
        std::vector<half>   tmp_sc(10ULL * B);
        const half* src_idx = reinterpret_cast<const half*>(h_src + idx_base);
        for (int l = 0; l < 10; ++l) {
            for (size_t b = 0; b < B; ++b) {
                const half* src_row = src_idx + (static_cast<size_t>(l) * B + b) * 128;
                float mx = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    float a = std::fabs(__half2float(src_row[d]));
                    if (a > mx) mx = a;
                }
                const float sc = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
                const float inv_sc = 1.0f / sc;
                tmp_sc[static_cast<size_t>(l) * B + b] = __float2half(sc);
                int8_t* dst_row = tmp_i8.data() + (static_cast<size_t>(l) * B + b) * 128;
                for (int d = 0; d < 128; ++d) {
                    float q = std::nearbyint(__half2float(src_row[d]) * inv_sc);
                    if (q > 127.0f) q = 127.0f;
                    if (q < -127.0f) q = -127.0f;
                    dst_row[d] = static_cast<int8_t>(q);
                }
            }
        }
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_i8 + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                tmp_i8.data() + static_cast<size_t>(l) * B * 128,
                B * 128, cudaMemcpyHostToDevice, stream_dma));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_sc + l * t2_sc_blk_stride + static_cast<size_t>(cblk_start),
                tmp_sc.data() + static_cast<size_t>(l) * B,
                B * sizeof(half), cudaMemcpyHostToDevice, stream_dma));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma));
    } else if (t2.has_vram_idx) {
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                h_src + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                B * 128 * 2, cudaMemcpyHostToDevice, stream_dma));
        }
    } else {
        for (int l = 0; l < 10; ++l) {
            std::memcpy(h_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                        h_src + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                        B * 128 * 2);
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_pack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start,
    size_t idx_base,
    size_t sink_base,
    int tok_base_offset = 0
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. KVarN tiles: 16 tiles * 2 KV heads * kvarn_tile_bytes per layer (<= 10.7 MiB total)
    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = (tok_base_offset + tok_start) >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * layer_chunk_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    // 2. Indexer pool at compact offset: 512 * 128 halfs = 131,072 B per layer (1.25 MiB total)
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = (tok_base_offset + tok_start) >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    // 3. Rotated FP16 sink tile 0 (only when tok_start == 0) at the slot tail (2.5 MiB total)
    if (tok_start == 0) {
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half); // 131,072 B
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        const uint4* src_vs = reinterpret_cast<const uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + sink_base + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + sink_base + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ kvarn_tiles,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ idx_pool,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start,
    size_t idx_base,
    size_t sink_base,
    int tok_base_offset = 0
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = (tok_base_offset + tok_start) >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * layer_chunk_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = (tok_base_offset + tok_start) >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    if (tok_start == 0) {
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half);
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + sink_base + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + sink_base + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_ks = reinterpret_cast<uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_vs = reinterpret_cast<uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}
__global__ __launch_bounds__(256)
void prefix_pack_kvarn_tail_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    const half* __restrict__ idx_pool,
    const half* __restrict__ k_tail,
    const half* __restrict__ v_tail,
    uint8_t* __restrict__ packed_dst,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tile_start,
    int idx_blk_start,
    size_t main_tiles_off,
    size_t main_tiles_layer_bytes,
    size_t main_idx_off,
    size_t main_idx_layer_bytes,
    size_t main_tail_off,
    size_t main_tail_k_bytes
) {
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (main_tiles_layer_bytes > 0) {
        const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(
            kvarn_tiles + static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            packed_dst + main_tiles_off + static_cast<size_t>(l) * main_tiles_layer_bytes);
        const size_t u4 = main_tiles_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    if (main_idx_layer_bytes > 0) {
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const uint4* src = reinterpret_cast<const uint4*>(
            idx_pool + static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(idx_blk_start) * 128);
        uint4* dst = reinterpret_cast<uint4*>(
            packed_dst + main_idx_off + static_cast<size_t>(l) * main_idx_layer_bytes);
        const size_t u4 = main_idx_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    constexpr size_t TAIL_HALF_BYTES = 256ULL * 2ULL * 256ULL * sizeof(half); // one direction, one layer
    constexpr size_t TAIL_U4 = TAIL_HALF_BYTES / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(k_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    const uint4* src_v = reinterpret_cast<const uint4*>(v_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst + main_tail_off + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + main_tail_off + main_tail_k_bytes + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    for (size_t i = tid; i < TAIL_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kvarn_tail_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ kvarn_tiles,
    half* __restrict__ idx_pool,
    half* __restrict__ k_tail,
    half* __restrict__ v_tail,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tile_start,
    int idx_blk_start,
    size_t main_tiles_off,
    size_t main_tiles_layer_bytes,
    size_t main_idx_off,
    size_t main_idx_layer_bytes,
    size_t main_tail_off,
    size_t main_tail_k_bytes
) {
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (main_tiles_layer_bytes > 0) {
        const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
        const uint4* src = reinterpret_cast<const uint4*>(
            packed_src + main_tiles_off + static_cast<size_t>(l) * main_tiles_layer_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            kvarn_tiles + static_cast<size_t>(l) * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
        const size_t u4 = main_tiles_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    if (main_idx_layer_bytes > 0) {
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const uint4* src = reinterpret_cast<const uint4*>(
            packed_src + main_idx_off + static_cast<size_t>(l) * main_idx_layer_bytes);
        uint4* dst = reinterpret_cast<uint4*>(
            idx_pool + static_cast<size_t>(l) * l_idx_stride + static_cast<size_t>(idx_blk_start) * 128);
        const size_t u4 = main_idx_layer_bytes / 16;
        for (size_t i = tid; i < u4; i += stride) dst[i] = src[i];
    }
    constexpr size_t TAIL_HALF_BYTES = 256ULL * 2ULL * 256ULL * sizeof(half);
    constexpr size_t TAIL_U4 = TAIL_HALF_BYTES / 16;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src + main_tail_off + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + main_tail_off + main_tail_k_bytes + static_cast<size_t>(l) * TAIL_HALF_BYTES);
    uint4* dst_k = reinterpret_cast<uint4*>(k_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    uint4* dst_v = reinterpret_cast<uint4*>(v_tail + static_cast<size_t>(l) * (256ULL * 2ULL * 256ULL));
    for (size_t i = tid; i < TAIL_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

} // namespace

static __device__ __forceinline__ int8_t gdn_round_clamp_i8(float x) {
    float r = rintf(x);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(r));
}

__global__ __launch_bounds__(128)
void gdn_state_fp32_to_i8_kernel(const float* __restrict__ src,
                                 int8_t* __restrict__ dst_i8,
                                 float* __restrict__ dst_scale) {
    constexpr int DK = ModelConfig::GDN_K_HEAD_DIM;
    constexpr int DV = ModelConfig::GDN_V_HEAD_DIM;
    const int h = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(threadIdx.x);
    if (h >= PrefixRingCache::STATE_GDN_I8_HEADS || v >= DV) return;
    const size_t head_off = static_cast<size_t>(h) * DK * DV;
    const float* head = src + head_off;
    float amax = 0.0f;
    for (int k = 0; k < DK; ++k) {
        const float a = fabsf(head[static_cast<size_t>(k) * DV + v]);
        amax = fmaxf(amax, a);
    }
    const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    int8_t* head_q = dst_i8 + head_off;
    for (int k = 0; k < DK; ++k) {
        const size_t off = static_cast<size_t>(k) * DV + v;
        head_q[off] = gdn_round_clamp_i8(head[off] / scale);
    }
    dst_scale[static_cast<size_t>(h) * DV + v] = scale;
}

__global__ __launch_bounds__(128)
void gdn_state_i8_to_fp32_kernel(const int8_t* __restrict__ src_i8,
                                 const float* __restrict__ src_scale,
                                 float* __restrict__ dst) {
    constexpr int DK = ModelConfig::GDN_K_HEAD_DIM;
    constexpr int DV = ModelConfig::GDN_V_HEAD_DIM;
    const int h = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(threadIdx.x);
    if (h >= PrefixRingCache::STATE_GDN_I8_HEADS || v >= DV) return;
    const size_t head_off = static_cast<size_t>(h) * DK * DV;
    const float scale = src_scale[static_cast<size_t>(h) * DV + v];
    const int8_t* q = src_i8 + head_off;
    float* out = dst + head_off;
    for (int k = 0; k < DK; ++k) {
        const size_t off = static_cast<size_t>(k) * DV + v;
        out[off] = static_cast<float>(q[off]) * scale;
    }
}

void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream,
                   int tok_base_offset, int kv_slot_id) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        const KVarNRingLayout lay = make_kvarn_ring_layout(kv.kvarn_tile_bytes);
        constexpr size_t SLOT_SINK_STRIDE = 10ULL * 128ULL * 2ULL * 256ULL;
        const half* ks = kv.k_kvarn_sink + static_cast<size_t>(kv_slot_id) * SLOT_SINK_STRIDE;
        const half* vs = kv.v_kvarn_sink + static_cast<size_t>(kv_slot_id) * SLOT_SINK_STRIDE;
        prefix_pack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            kv.kvarn_tiles, ks, vs, kv.idx_pool, d_dst,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start,
            lay.main_idx_off, lay.main_sink_off, tok_base_offset);
        return;
    }
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool, d_dst,
        kv.max_tokens, max_blocks, tok_base_offset + tok_start);
}

void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream,
                     int tok_base_offset, int kv_slot_id) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        const KVarNRingLayout lay = make_kvarn_ring_layout(kv.kvarn_tile_bytes);
        constexpr size_t SLOT_SINK_STRIDE = 10ULL * 128ULL * 2ULL * 256ULL;
        half* ks = kv.k_kvarn_sink + static_cast<size_t>(kv_slot_id) * SLOT_SINK_STRIDE;
        half* vs = kv.v_kvarn_sink + static_cast<size_t>(kv_slot_id) * SLOT_SINK_STRIDE;
        prefix_unpack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            d_src, kv.kvarn_tiles, ks, vs, kv.idx_pool,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start,
            lay.main_idx_off, lay.main_sink_off, tok_base_offset);
        return;
    }
    prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        d_src, kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        kv.max_tokens, max_blocks, tok_base_offset + tok_start);
}

Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count) {
    uint32_t cv[8];
    std::memcpy(cv, B3_IV, sizeof(cv));

    // Block 0: inject 16-byte parent hash + count + first 10 int32-low/high words
    uint32_t blk[16] = {};
    blk[0] = static_cast<uint32_t>(parent.hi);
    blk[1] = static_cast<uint32_t>(parent.hi >> 32);
    blk[2] = static_cast<uint32_t>(parent.lo);
    blk[3] = static_cast<uint32_t>(parent.lo >> 32);
    blk[4] = static_cast<uint32_t>(count);
    b3_compress(cv, blk, 0, 64, 1u); // CHUNK_START

    uint64_t ctr = 1;
    int idx = 0;
    while (idx < count) {
        std::memset(blk, 0, sizeof(blk));
        int take = std::min(8, count - idx); // 8 x int64 = 64 bytes
        std::memcpy(blk, tokens + idx, static_cast<size_t>(take) * sizeof(int64_t));
        uint32_t flags = (idx + take >= count) ? (2u | 8u) : 0u; // CHUNK_END | ROOT on last block
        b3_compress(cv, blk, ctr++, static_cast<uint32_t>(take * 8), flags);
        idx += take;
    }

    Hash128 out;
    out.hi = (static_cast<uint64_t>(cv[1]) << 32) | cv[0];
    out.lo = (static_cast<uint64_t>(cv[3]) << 32) | cv[2];
    return out;
}

Hash128 PrefixRingCache::chain_hash(const int64_t* tokens, int n_blocks) {
    Hash128 h{};
    for (int b = 0; b < n_blocks; ++b) {
        h = blake3_128_chain(h, tokens + static_cast<size_t>(b) * BLOCK_TOKENS, BLOCK_TOKENS);
    }
    return h;
}

bool PrefixRingCache::has_resident_kv(const Hash128& hash) const {
    if (!enabled_ || hash.is_zero()) return false;
    auto it = entries_.find(hash);
    return it != entries_.end() && kv_slot_live(it->second);
}

bool PrefixRingCache::install_prefetched_kv_chunk(const Hash128& hash, const uint8_t* payload,
                                                  const PrefixDiskSpill::KvDiskMeta& meta,
                                                  const std::vector<uint16_t>* tok_bias_f16) {
    if (!enabled_ || hash.is_zero() || payload == nullptr || kv_chunk_bytes_ == 0) return false;
    auto it = entries_.find(hash);
    if (it != entries_.end() && kv_slot_live(it->second)) return false;

    const int ks = alloc_kv_slot_locked();
    if (ks < 0) return false;
    kv_slot_gen_[ks] = 0; // invalidate victim before overwriting its host buffer
    uint8_t* dst = kv_pool_base_ + static_cast<size_t>(ks) * kv_chunk_bytes_;
    std::memcpy(dst, payload, kv_chunk_bytes_);

    const uint64_t kg = ++gen_counter_;
    kv_slot_gen_[ks] = kg;
    kv_slot_owner_[ks] = hash;
    kv_slot_epoch_[ks] = ++access_epoch_;
    kv_slot_hits_[ks] = 1;
    kv_slot_pinned_[ks] = 0;
    kv_slot_has_exact_mask_[ks] = meta.has_exact_mask ? 1 : 0;
    std::memcpy(&kv_slot_exact_mask_[static_cast<size_t>(ks) * 8], meta.exact_mask, 8 * sizeof(uint64_t));
    kv_slot_sel_hits_[ks].clear();
    if (tok_bias_f16 != nullptr && !tok_bias_f16->empty()) {
        kv_slot_tok_bias_[ks] = *tok_bias_f16;
    } else {
        kv_slot_tok_bias_[ks].clear();
    }

    if (it == entries_.end()) {
        auto [ins_it, inserted] = entries_.try_emplace(hash);
        (void)inserted;
        ImprintEntry& e = ins_it->second;
        e.hash = hash;
        e.parent_hash = meta.parent_hash;
        e.prefix_len = meta.prefix_tokens;
        e.state_slot = -1;
        e.state_gen = 0;
        e.kv_slot = ks;
        e.kv_gen = kg;
        e.kv_has_exact_mask = meta.has_exact_mask;
    } else {
        ImprintEntry& e = it->second;
        if (e.parent_hash.is_zero() && !meta.parent_hash.is_zero()) e.parent_hash = meta.parent_hash;
        if (e.prefix_len == 0) e.prefix_len = meta.prefix_tokens;
        e.kv_slot = ks;
        e.kv_gen = kg;
        if (meta.has_exact_mask) e.kv_has_exact_mask = true;
    }
    prefetch_warmed_chunks_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

size_t PrefixRingCache::prefetch_blocks_from_disk(const int64_t* tokens, int total_len,
                                                  const std::atomic<bool>* stop) {
    if (!enabled_ || !spill_.enabled() || tokens == nullptr || total_len <= BLOCK_TOKENS) return 0;
    const int num_blocks = (total_len - 1) / BLOCK_TOKENS;
    size_t warmed = 0;
    Hash128 h{};
    for (int i = 0; i < num_blocks; ++i) {
        if (stop && stop->load(std::memory_order_relaxed)) break;
        h = blake3_128_chain(h, tokens + static_cast<size_t>(i) * BLOCK_TOKENS, BLOCK_TOKENS);
        if (has_resident_kv(h)) continue;
        PrefixDiskSpill::KvDiskMeta km{};
        if (!spill_.has_kv(h, &km)) continue;
        if (stop && stop->load(std::memory_order_relaxed)) break;
        std::vector<uint8_t> payload(kv_chunk_bytes_);
        std::vector<uint16_t> tok_bias;
        if (spill_compact_cfg_.active() && kv_mode_ == kvarn::KVarNMode::OFF) {
            std::vector<uint8_t> raw_or_comp;
            if (!spill_.read_kv_var(h, raw_or_comp, &km)) continue;
            if (is_compacted_kv_payload(raw_or_comp.data(), raw_or_comp.size())) {
                if (!decompress_int8_kv_chunk(raw_or_comp.data(), raw_or_comp.size(),
                                              payload.data(), payload.size(), &tok_bias)) {
                    continue;
                }
            } else if (raw_or_comp.size() == kv_chunk_bytes_) {
                payload = std::move(raw_or_comp);
            } else {
                continue;
            }
        } else {
            if (!spill_.read_kv(h, payload.data(), payload.size(), &km)) continue;
        }
        if (stop && stop->load(std::memory_order_relaxed)) break;
        if (install_prefetched_kv_chunk(h, payload.data(), km, tok_bias.empty() ? nullptr : &tok_bias)) ++warmed;
    }
    return warmed;
}

void PrefixRingCache::pack_exact_mask_512(const uint8_t* bytes_512, uint64_t out_mask[8]) {
    if (!bytes_512) {
        for (int w = 0; w < 8; ++w) out_mask[w] = ~0ULL;
        return;
    }
    for (int w = 0; w < 8; ++w) {
        uint64_t word = 0;
        const uint8_t* p = bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            if (p[b] != 0) word |= (1ULL << b);
        }
        out_mask[w] = word;
    }
}

void PrefixRingCache::unpack_exact_mask_512(const uint64_t in_mask[8], uint8_t* out_bytes_512) {
    for (int w = 0; w < 8; ++w) {
        uint64_t word = in_mask[w];
        uint8_t* p = out_bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            p[b] = static_cast<uint8_t>((word >> b) & 1ULL);
        }
    }
}

bool PrefixRingCache::kv_slot_live(const ImprintEntry& e) const {
    return e.kv_slot >= 0 && e.kv_slot < num_kv_slots_ && kv_slot_gen_[e.kv_slot] == e.kv_gen;
}

bool PrefixRingCache::state_slot_live(const ImprintEntry& e) const {
    return e.state_slot >= 0 && e.state_slot < num_state_slots_ && state_slot_gen_[e.state_slot] == e.state_gen;
}

PrefixRingCache::~PrefixRingCache() {
    for (int i = 0; i < 2; ++i) {
        if (ev_dma_done_[i]) { cudaEventDestroy(ev_dma_done_[i]); ev_dma_done_[i] = nullptr; }
        if (ev_gpu_done_[i]) { cudaEventDestroy(ev_gpu_done_[i]); ev_gpu_done_[i] = nullptr; }
    }
    if (ev_all_dma_) { cudaEventDestroy(ev_all_dma_); ev_all_dma_ = nullptr; }
}

void PrefixRingCache::invalidate_vram_tracking(int keep_tokens) {
    if (keep_tokens <= 0) {
        vram_chunk_hashes_.clear();
        vram_preserved_tokens_ = 0;
        return;
    }
    const int keep_chunks = keep_tokens / BLOCK_TOKENS;
    if (keep_chunks <= 0 || vram_chunk_hashes_.empty()) {
        vram_chunk_hashes_.clear();
        vram_preserved_tokens_ = 0;
        return;
    }
    if (static_cast<int>(vram_chunk_hashes_.size()) > keep_chunks) {
        vram_chunk_hashes_.resize(static_cast<size_t>(keep_chunks));
    }
    vram_preserved_tokens_ = keep_chunks * BLOCK_TOKENS;
}

void PrefixRingCache::note_vram_capture_(const Hash128& parent_hash, const Hash128& boundary_hash,
                                         int prefix_len) const {
    if (prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const int num_chunks = prefix_len / BLOCK_TOKENS;
    const int last = num_chunks - 1;
    if (static_cast<int>(vram_chunk_hashes_.size()) < num_chunks) {
        vram_chunk_hashes_.resize(static_cast<size_t>(num_chunks), Hash128{});
    } else if (static_cast<int>(vram_chunk_hashes_.size()) > num_chunks) {
        vram_chunk_hashes_.resize(static_cast<size_t>(num_chunks));
    }
    if (last > 0) {
        if (vram_chunk_hashes_[static_cast<size_t>(last - 1)] != parent_hash) {
            // Divergence earlier than last-1: unknown chain prefix, invalidate conservatively.
            for (int i = 0; i < last - 1; ++i) {
                vram_chunk_hashes_[static_cast<size_t>(i)] = Hash128{};
            }
        }
        vram_chunk_hashes_[static_cast<size_t>(last - 1)] = parent_hash;
    }
    vram_chunk_hashes_[static_cast<size_t>(last)] = boundary_hash;
    vram_preserved_tokens_ = 0;
}

void PrefixRingCache::init(void* hugepage_base, size_t total_bytes, int kv_pct, kvarn::KVarNMode kv_mode, int gdn_state_int8_override) {
    // NEFON_QSA_IDX_INT8=1 changes the compressed indexer key layout to INT8, which the
    // FP16 packed prefix blob cannot represent. Disable prefix reuse cleanly (with a
    // warning) instead of restoring stale/garbage indexer keys.
    // shortcut: dual-format prefix blobs, upgrade when INT8 indexer + prefix caching must coexist.
    if (qsa_idx_int8_enabled()) {
        std::fprintf(stderr,
                     "[PrefixRing] NEFON_QSA_IDX_INT8=1: prefix KV caching disabled (prefix blob stores FP16 idx_pool).\n");
        clear(/*clear_disk=*/false);
        enabled_ = false;
        return;
    }
    clear(/*clear_disk=*/false);
    kv_mode_ = kv_mode;
    gdn_state_int8_ = (gdn_state_int8_override >= 0) ? (gdn_state_int8_override != 0) : statetier_int8_enabled();
    state_gdn_bytes_ = gdn_state_int8_ ? STATE_GDN_I8_BYTES : STATE_GDN_BYTES;
    state_slot_bytes_ = state_gdn_bytes_ + STATE_GDN_CONV_BYTES + STATE_PLE_CONV_BYTES + STATE_IDX_RAW_BYTES;
    kv_chunk_bytes_ = KV_CHUNK_BYTES;
    kv_non_sink_bytes_ = KV_CHUNK_BYTES;
    kv_main_copy_bytes_ = KV_CHUNK_BYTES;
    kv_main_sink_off_ = 0;
    kv_main_sink_bytes_ = 0;
    tail_pool_base_ = nullptr;
    num_tail_slots_ = 0;
    tail_slot_bytes_ = 0;
    tail_packed_off_ = 0;
    tail_slots_.clear();
    int kvarn_tile_bytes = 0;
    if (kv_mode == kvarn::KVarNMode::K4V2 || kv_mode == kvarn::KVarNMode::K4V4) {
        const int v_bits = (kv_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
        const kvarn::KVarNTileLayout tile_layout =
            kvarn::KVarNTileLayout::make(QsaPagedKvCache::HEAD_DIM, 4, v_bits);
        kvarn_tile_bytes = tile_layout.tile_bytes;
        const KVarNRingLayout layout = make_kvarn_ring_layout(tile_layout.tile_bytes);
        kv_chunk_bytes_ = layout.total_bytes;
        kv_non_sink_bytes_ = layout.non_sink_bytes;
        kv_main_copy_bytes_ = layout.main_idx_off + layout.main_idx_bytes;
        kv_main_sink_off_ = layout.main_sink_off;
        kv_main_sink_bytes_ = layout.main_sink_bytes;
    }
    size_t tail_pool_bytes = 0;
    if (hugepage_base != nullptr && kvarn_tile_bytes > 0) {
        const char* env_tail = std::getenv("NEFON_PREFIX_TAIL_CACHE");
        const bool tail_enabled = !(env_tail != nullptr && std::strcmp(env_tail, "0") == 0);
        if (tail_enabled) {
            const KVarNTailLayout max_lay = make_kvarn_tail_layout(kvarn_tile_bytes, 15, 512, state_slot_bytes_);
            tail_packed_off_ = kvarn_align256(state_slot_bytes_);
            tail_slot_bytes_ = kvarn_align256(tail_packed_off_ + max_lay.packed_end);
            if (total_bytes >= (2ULL << 30)) {
                for (int n = MAX_TAIL_SLOTS; n >= 2; --n) {
                    const size_t pool = kvarn_align2m(static_cast<size_t>(n) * tail_slot_bytes_);
                    if (total_bytes > pool + kv_chunk_bytes_ + state_slot_bytes_) {
                        num_tail_slots_ = n;
                        tail_pool_bytes = pool;
                        break;
                    }
                }
            }
        }
    }
    if (!hugepage_base || total_bytes < kv_chunk_bytes_ + state_slot_bytes_ + tail_pool_bytes) {
        enabled_ = false;
        return;
    }

    // Default kv_pct == 67 preserves the exact 2/3 KV : 1/3 state split.
    // Higher kv_pct (e.g. 85) dedicates more pinned DRAM to KV chunks for 200K+ multi-user workloads.
    const size_t usable_bytes = total_bytes - tail_pool_bytes;
    const size_t kv_budget = (kv_pct == 67)
        ? ((usable_bytes * 2) / 3)
        : ((usable_bytes * static_cast<size_t>(std::clamp(kv_pct, 50, 92))) / 100);
    const size_t state_budget = usable_bytes - kv_budget;

    num_kv_slots_    = static_cast<int>(kv_budget / kv_chunk_bytes_);
    num_state_slots_ = static_cast<int>(state_budget / state_slot_bytes_);
    kv_pool_base_    = static_cast<uint8_t*>(hugepage_base);
    state_pool_base_ = kv_pool_base_ + static_cast<size_t>(num_kv_slots_) * kv_chunk_bytes_;
    if (num_tail_slots_ > 0) {
        tail_pool_base_ = kv_pool_base_ + usable_bytes;
        tail_slots_.assign(static_cast<size_t>(num_tail_slots_), TailSlotMeta{});
        tail_epoch_ = 1;
    } else {
        tail_slot_bytes_ = 0;
        tail_packed_off_ = 0;
    }

    kv_slot_gen_.assign(num_kv_slots_, 0);
    kv_slot_owner_.assign(num_kv_slots_, Hash128{});
    kv_slot_epoch_.assign(num_kv_slots_, 0);
    kv_slot_hits_.assign(num_kv_slots_, 0);
    kv_slot_pinned_.assign(num_kv_slots_, 0);
    kv_slot_has_exact_mask_.assign(num_kv_slots_, 0);
    kv_slot_exact_mask_.assign(static_cast<size_t>(num_kv_slots_) * 8, ~0ULL);
    kv_slot_sel_hits_.assign(num_kv_slots_, {});
    kv_slot_tok_bias_.assign(num_kv_slots_, {});

    state_slot_gen_.assign(num_state_slots_, 0);
    state_slot_owner_.assign(num_state_slots_, Hash128{});
    state_slot_epoch_.assign(num_state_slots_, 0);
    state_slot_hits_.assign(num_state_slots_, 0);
    state_slot_pinned_.assign(num_state_slots_, 0);

    gen_counter_ = 1;
    access_epoch_ = 1;
    enabled_ = (num_kv_slots_ > 0 && num_state_slots_ > 0);

    std::fprintf(stderr,
                 "[PrefixRing] Initialized %.2f GiB HugePage ring (kv_pct=%d%%): %d KV chunks x %.2f MiB (%.2fM tok) + %d recurrent imprints + %d tail slots x %.2f MiB\n",
                 double(total_bytes) / double(1ULL << 30), kv_pct,
                 num_kv_slots_, double(kv_chunk_bytes_) / double(1ULL << 20),
                 double(num_kv_slots_ * BLOCK_TOKENS) / 1e6, num_state_slots_,
                 num_tail_slots_, double(tail_slot_bytes_) / double(1ULL << 20));
}

bool PrefixRingCache::init_disk_spill(const std::string& spill_dir, size_t max_bytes, uint32_t kv_layout_tag) {
    if (!enabled_ || spill_dir.empty()) return false;
    // Compact KVarN slots carry tag bit 32u (out of mask); remap K4V2/K4V4 (old tags
    // 1/2 = legacy 22.5 MiB layout) to fresh in-mask tags 3/4. STATETIER INT8 resting
    // states XOR 0x53544938 so FP32 and INT8 spill files never load into each other.
    uint32_t effective_tag = kv_layout_tag;
    if ((effective_tag & 32u) != 0) {
        const uint32_t mode = effective_tag & 0x3u;
        const uint32_t fresh = (mode == 1u) ? 3u : ((mode == 2u) ? 4u : 5u);
        effective_tag = fresh;
    } else {
        effective_tag &= 0x7u;
    }
    if (gdn_state_int8_) effective_tag ^= 0x53544938u;
    const bool allow_var_kv = spill_compact_cfg_.active() && (kv_mode_ == kvarn::KVarNMode::OFF);
    return spill_.init(spill_dir, max_bytes, kv_chunk_bytes_, state_slot_bytes_, effective_tag, 0, false, allow_var_kv);
}

void PrefixRingCache::update_chunk_sel_hits(const Hash128& chunk_hash, const uint32_t* blk_sel_hits_512) {
    if (!enabled_ || !blk_sel_hits_512) return;
    auto it = entries_.find(chunk_hash);
    if (it == entries_.end() || !kv_slot_live(it->second)) return;
    const int slot = it->second.kv_slot;
    auto& dst = kv_slot_sel_hits_[static_cast<size_t>(slot)];
    if (dst.size() != static_cast<size_t>(BLOCK_IDX_BLKS)) {
        dst.assign(static_cast<size_t>(BLOCK_IDX_BLKS), 0u);
    }
    for (int b = 0; b < BLOCK_IDX_BLKS; ++b) {
        dst[static_cast<size_t>(b)] += blk_sel_hits_512[b];
    }
}

void PrefixRingCache::update_vram_chain_sel_hits(const uint32_t* d_blk_sel_hits, int seq_len, cudaStream_t stream) {
    if (!enabled_ || !spill_compact_cfg_.active() || !d_blk_sel_hits || seq_len < BLOCK_TOKENS) return;
    const int n_chunks = std::min(static_cast<int>(vram_chunk_hashes_.size()), seq_len / BLOCK_TOKENS);
    if (n_chunks <= 0) return;
    const int total_blks = n_chunks * BLOCK_IDX_BLKS;
    std::vector<uint32_t> h_hits(static_cast<size_t>(total_blks), 0u);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_hits.data(), d_blk_sel_hits,
                                  static_cast<size_t>(total_blks) * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int c = 0; c < n_chunks; ++c) {
        update_chunk_sel_hits(vram_chunk_hashes_[static_cast<size_t>(c)],
                              h_hits.data() + static_cast<size_t>(c) * BLOCK_IDX_BLKS);
    }
}

void PrefixRingCache::spill_all_live_to_disk() {
    if (!enabled_ || !spill_.enabled()) return;
    int queued = 0;
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) continue;
        if (kv_slot_hits_[i] == 0 && !kv_slot_pinned_[i]) continue;
        const Hash128 owner = kv_slot_owner_[i];
        if (spill_.has_kv(owner)) continue;
        spill_kv_slot_if_protected(i);
        if (++queued >= 4) {
            spill_.flush();
            queued = 0;
        }
    }
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) continue;
        const Hash128 owner = state_slot_owner_[i];
        auto it = entries_.find(owner);
        if (it == entries_.end()) continue;
        const ImprintEntry& se = it->second;
        if (state_slot_hits_[i] == 0 && !state_slot_pinned_[i] && se.prefix_len < 4 * BLOCK_TOKENS) continue;
        // Also persist live ancestor KV chunks of this state leaf (even if hits == 0),
        // so a single-turn cold session survives graceful restart with an intact chain.
        Hash128 cur = owner;
        const int max_hops = std::max(1, se.prefix_len / BLOCK_TOKENS);
        for (int hop = 0; hop < max_hops && !cur.is_zero(); ++hop) {
            auto cit = entries_.find(cur);
            if (cit == entries_.end()) break;
            const ImprintEntry& ce = cit->second;
            if (kv_slot_live(ce) && !spill_.has_kv(cur)) {
                PrefixDiskSpill::KvDiskMeta km{};
                km.parent_hash = ce.parent_hash;
                km.prefix_tokens = ce.prefix_len;
                km.has_exact_mask = (kv_slot_has_exact_mask_[ce.kv_slot] != 0);
                std::memcpy(km.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(ce.kv_slot) * 8], sizeof(km.exact_mask));
                const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(ce.kv_slot) * kv_chunk_bytes_;
                const bool try_compact = spill_compact_cfg_.active() &&
                                         kv_mode_ == kvarn::KVarNMode::OFF &&
                                         (!spill_compact_cfg_.protect_sink_chunk || ce.prefix_len > BLOCK_TOKENS);
                std::vector<uint8_t> comp_buf;
                SpillCompactStats cst{};
                const uint32_t* hits_ptr = (kv_slot_sel_hits_[ce.kv_slot].size() == static_cast<size_t>(BLOCK_IDX_BLKS))
                    ? kv_slot_sel_hits_[ce.kv_slot].data() : nullptr;
                if (try_compact && compact_int8_kv_chunk(payload, kv_chunk_bytes_, hits_ptr, spill_compact_cfg_, comp_buf, &cst)) {
                    spill_.enqueue_kv(cur, km, comp_buf.data(), comp_buf.size());
                    spill_compact_chunks_.fetch_add(1, std::memory_order_relaxed);
                    spill_compact_raw_bytes_.fetch_add(cst.raw_bytes, std::memory_order_relaxed);
                    spill_compact_disk_bytes_.fetch_add(cst.compact_bytes, std::memory_order_relaxed);
                } else {
                    spill_.enqueue_kv(cur, km, payload, kv_chunk_bytes_);
                }
                if (++queued >= 4) {
                    spill_.flush();
                    queued = 0;
                }
            }
            cur = ce.parent_hash;
        }
        if (!spill_.has_state(owner)) {
            spill_state_slot_if_protected(i);
            if (++queued >= 4) {
                spill_.flush();
                queued = 0;
            }
        }
    }
    spill_.flush();
}

void PrefixRingCache::flush_disk_spill() {
    spill_.flush();
}

void PrefixRingCache::clear(bool clear_disk) {
    entries_.clear();
    std::fill(kv_slot_gen_.begin(), kv_slot_gen_.end(), 0);
    std::fill(kv_slot_owner_.begin(), kv_slot_owner_.end(), Hash128{});
    std::fill(kv_slot_epoch_.begin(), kv_slot_epoch_.end(), 0);
    std::fill(kv_slot_hits_.begin(), kv_slot_hits_.end(), 0);
    std::fill(kv_slot_pinned_.begin(), kv_slot_pinned_.end(), 0);
    std::fill(kv_slot_has_exact_mask_.begin(), kv_slot_has_exact_mask_.end(), 0);
    std::fill(kv_slot_exact_mask_.begin(), kv_slot_exact_mask_.end(), ~0ULL);
    for (auto& v : kv_slot_sel_hits_) v.clear();
    for (auto& v : kv_slot_tok_bias_) v.clear();
    spill_compact_chunks_.store(0, std::memory_order_relaxed);
    spill_compact_raw_bytes_.store(0, std::memory_order_relaxed);
    spill_compact_disk_bytes_.store(0, std::memory_order_relaxed);
    last_restore_compacted_chunks_.store(0, std::memory_order_relaxed);

    std::fill(state_slot_gen_.begin(), state_slot_gen_.end(), 0);
    std::fill(state_slot_owner_.begin(), state_slot_owner_.end(), Hash128{});
    std::fill(state_slot_epoch_.begin(), state_slot_epoch_.end(), 0);
    std::fill(state_slot_hits_.begin(), state_slot_hits_.end(), 0);
    std::fill(state_slot_pinned_.begin(), state_slot_pinned_.end(), 0);

    vram_chunk_hashes_.clear();
    vram_preserved_tokens_ = 0;

    last_restore_us_.store(0, std::memory_order_relaxed);
    total_restore_us_.store(0, std::memory_order_relaxed);
    total_restores_.store(0, std::memory_order_relaxed);
    last_restore_copied_chunks_.store(0, std::memory_order_relaxed);
    last_restore_skipped_chunks_.store(0, std::memory_order_relaxed);
    last_tail_restore_us_.store(0, std::memory_order_relaxed);
    tail_captures_.store(0, std::memory_order_relaxed);
    tail_hits_.store(0, std::memory_order_relaxed);
    tail_slots_.assign(tail_slots_.size(), TailSlotMeta{});
    tail_epoch_ = 1;

    gen_counter_ = 1;
    access_epoch_ = 1;
    if (clear_disk) spill_.clear();
}

int PrefixRingCache::live_kv_slots() const {
    int n = 0;
    for (uint64_t g : kv_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::live_state_slots() const {
    int n = 0;
    for (uint64_t g : state_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::pinned_kv_slots() const {
    int n = 0;
    for (int i = 0; i < num_kv_slots_; ++i) if (kv_slot_gen_[i] != 0 && kv_slot_pinned_[i]) ++n;
    return n;
}

int PrefixRingCache::pinned_state_slots() const {
    int n = 0;
    for (int i = 0; i < num_state_slots_; ++i) if (state_slot_gen_[i] != 0 && state_slot_pinned_[i]) ++n;
    return n;
}

void PrefixRingCache::pin_boundary(const Hash128& boundary_hash) {
    if (!enabled_) return;
    auto it = entries_.find(boundary_hash);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    const int max_pin_kv = std::max(1, num_kv_slots_ / 5);       // <= 20% of KV pool
    const int max_pin_st = std::max(1, num_state_slots_ / 4);    // <= 25% of state pool
    if (kv_slot_live(e) && !kv_slot_pinned_[e.kv_slot] && pinned_kv_slots() < max_pin_kv) {
        kv_slot_pinned_[e.kv_slot] = 1;
    }
    if (state_slot_live(e) && !state_slot_pinned_[e.state_slot] && pinned_state_slots() < max_pin_st) {
        state_slot_pinned_[e.state_slot] = 1;
    }
}

void PrefixRingCache::spill_kv_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_kv_slots_ || kv_slot_gen_[slot] == 0) return;
    // Spill protected (re-used) or pinned chunks to L3 NVMe; drop one-shot probation scans
    if (kv_slot_hits_[slot] == 0 && !kv_slot_pinned_[slot]) return;
    const Hash128 owner = kv_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    PrefixDiskSpill::KvDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.has_exact_mask = (kv_slot_has_exact_mask_[slot] != 0);
    std::memcpy(meta.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(slot) * 8], sizeof(meta.exact_mask));
    const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(slot) * kv_chunk_bytes_;
    const bool try_compact = spill_compact_cfg_.active() &&
                             kv_mode_ == kvarn::KVarNMode::OFF &&
                             (!spill_compact_cfg_.protect_sink_chunk || e.prefix_len > BLOCK_TOKENS);
    std::vector<uint8_t> comp_buf;
    SpillCompactStats cst{};
    const uint32_t* hits_ptr = (kv_slot_sel_hits_[slot].size() == static_cast<size_t>(BLOCK_IDX_BLKS))
        ? kv_slot_sel_hits_[slot].data() : nullptr;
    if (try_compact && compact_int8_kv_chunk(payload, kv_chunk_bytes_, hits_ptr, spill_compact_cfg_, comp_buf, &cst)) {
        spill_.enqueue_kv(owner, meta, comp_buf.data(), comp_buf.size());
        spill_compact_chunks_.fetch_add(1, std::memory_order_relaxed);
        spill_compact_raw_bytes_.fetch_add(cst.raw_bytes, std::memory_order_relaxed);
        spill_compact_disk_bytes_.fetch_add(cst.compact_bytes, std::memory_order_relaxed);
    } else {
        spill_.enqueue_kv(owner, meta, payload, kv_chunk_bytes_);
    }
}

void PrefixRingCache::spill_state_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_state_slots_ || state_slot_gen_[slot] == 0) return;
    // Always spill protected/pinned states, and also spill deep multi-turn leaves (>= 8K) so cold users survive eviction
    const Hash128 owner = state_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    if (state_slot_hits_[slot] == 0 && !state_slot_pinned_[slot] && e.prefix_len < 4 * BLOCK_TOKENS) return;
    PrefixDiskSpill::StateDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.comp_start = e.comp_start;
    meta.comp_end = e.comp_end;
    meta.n_tiles = std::min(e.n_tiles, PrefixDiskSpill::MAX_HDR_TILES);
    std::memcpy(meta.tiles, e.tiles, static_cast<size_t>(meta.n_tiles) * sizeof(int));
    meta.ple_last_ids[0] = e.ple_last_ids[0];
    meta.ple_last_ids[1] = e.ple_last_ids[1];
    meta.kv_has_exact_mask = e.kv_has_exact_mask;
    const uint8_t* payload = state_pool_base_ + static_cast<size_t>(slot) * state_slot_bytes_;
    spill_.enqueue_state(owner, meta, payload, state_slot_bytes_);
}

int PrefixRingCache::alloc_kv_slot_locked(const Hash128* skip_hashes, size_t skip_count) const {
    // 1. First free slot
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) return i;
    }

    auto is_skipped = [&](int i) -> bool {
        if (!skip_hashes || skip_count == 0) return false;
        const Hash128& o = kv_slot_owner_[i];
        for (size_t k = 0; k < skip_count; ++k) {
            if (skip_hashes[k] == o) return true;
        }
        return false;
    };

    // 2. Scan-resistant 2Q LRU: never self-evict chunks captured during the current request
    //    (epoch >= capture_guard_epoch_). If >20% of pool is un-reused probation from PRIOR
    //    requests (hits == 0), evict oldest prior probation first; otherwise evict oldest
    //    unpinned slot (spilling protected entries to L3 NVMe).
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_kv_slots_; ++i) {
        if (is_skipped(i)) continue;
        const uint64_t ep = kv_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!kv_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (kv_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_kv_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }
    if (victim < 0) return -1;

    spill_kv_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::alloc_state_slot_locked(const Hash128& preferred_parent, bool supersede_parent) const {
    // Leaf supersede: when growing a single branch, reuse the parent's unpinned intermediate
    // state slot (keeping its KV chunk alive as a KV-only link) unless parent is a 32K anchor.
    if (supersede_parent && !preferred_parent.is_zero()) {
        auto pit = entries_.find(preferred_parent);
        if (pit != entries_.end()) {
            const ImprintEntry& pe = pit->second;
            constexpr int SPARSE_ANCHOR_TOKENS = 16 * BLOCK_TOKENS; // 32,768
            if (state_slot_live(pe) &&
                !state_slot_pinned_[pe.state_slot] &&
                pe.prefix_len > 0 &&
                (pe.prefix_len % SPARSE_ANCHOR_TOKENS) != 0) {
                return pe.state_slot;
            }
        }
    }

    // 1. First free slot
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) return i;
    }

    // 2. 2Q LRU over unpinned state slots (skip slots from the active capture session)
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = 0;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_state_slots_; ++i) {
        const uint64_t ep = state_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!state_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (state_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_state_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }

    spill_state_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::lookup_longest_prefix(
    const int64_t* tokens,
    int total_len,
    Hash128& out_hash,
    TailMatch* out_tail,
    int pinned_prefix,
    Hash128 tenant_salt
) const {
    if (out_tail) *out_tail = TailMatch{};
    if (!enabled_ || total_len <= BLOCK_TOKENS) return 0;

    Hash128 h{};
    int best_len = 0;
    Hash128 best_hash{};
    std::vector<int> touched_kv_slots;
    std::vector<Hash128> kv_boundary_hashes;
    int best_touched_count = 0;
    int best_state_slot = -1;

    // Leave at least 1 token un-restored so forward_tokens computes exact final logits!
    const int max_prefix = ((total_len - 1) / BLOCK_TOKENS) * BLOCK_TOKENS;
    touched_kv_slots.reserve(static_cast<size_t>(max_prefix / BLOCK_TOKENS));
    kv_boundary_hashes.reserve(static_cast<size_t>(max_prefix / BLOCK_TOKENS));

    for (int off = 0; off < max_prefix; off += BLOCK_TOKENS) {
        Hash128 eff_parent = h;
        const int cur_prefix = off + BLOCK_TOKENS;
        // KVGov Boundary Salting: mix tenant_salt at the first block crossing pinned_prefix
        if (!tenant_salt.is_zero() && off <= pinned_prefix && pinned_prefix < cur_prefix) {
            eff_parent.hi ^= tenant_salt.hi;
            eff_parent.lo ^= tenant_salt.lo;
        }
        h = blake3_128_chain(eff_parent, tokens + off, BLOCK_TOKENS);

        bool kv_ok = false;
        bool st_ok = false;
        int cur_kv_slot = -1;
        int cur_st_slot = -1;

        auto it = entries_.find(h);
        if (it != entries_.end()) {
            const auto& e = it->second;
            if (kv_slot_live(e)) {
                kv_ok = true;
                cur_kv_slot = e.kv_slot;
            }
            if (state_slot_live(e)) {
                st_ok = true;
                cur_st_slot = e.state_slot;
            }
        }

        if (!kv_ok && spill_.enabled() && spill_.has_kv(h)) {
            kv_ok = true;
        }
        if (!kv_ok) break; // chain broken in both L2 and L3

        touched_kv_slots.push_back(cur_kv_slot);
        kv_boundary_hashes.push_back(h);

        if (!st_ok && spill_.enabled() && spill_.has_state(h)) {
            st_ok = true;
        }
        if (st_ok) {
            best_len = cur_prefix;
            best_hash = h;
            best_touched_count = static_cast<int>(touched_kv_slots.size());
            best_state_slot = cur_st_slot;
        }
    }

    // Sub-block tail snapshot: only if all full KV chunks up to `aligned_len` are live and
    // the partial tail hash matches.
    if (out_tail != nullptr && num_tail_slots_ > 0 &&
        static_cast<int>(tail_slots_.size()) >= num_tail_slots_) {
        int best_tail_full = best_len;
        for (int s = 0; s < num_tail_slots_; ++s) {
            const TailSlotMeta& m = tail_slots_[static_cast<size_t>(s)];
            if (m.full_len <= 0 || m.aligned_len < BLOCK_TOKENS || (m.aligned_len % BLOCK_TOKENS) != 0) continue;
            if (m.full_len >= total_len || m.full_len <= best_tail_full) continue;
            if (m.aligned_len >= m.full_len || (m.full_len - m.aligned_len) >= BLOCK_TOKENS) continue;
            const int bidx = m.aligned_len / BLOCK_TOKENS - 1;
            if (bidx < 0 || bidx >= static_cast<int>(kv_boundary_hashes.size())) continue;
            if (kv_boundary_hashes[static_cast<size_t>(bidx)] != m.base_hash) continue;
            const int tail_n = m.full_len - m.aligned_len;
            const Hash128 th = blake3_128_chain(m.base_hash, tokens + m.aligned_len, tail_n);
            if (th != m.tail_hash) continue;
            best_tail_full = m.full_len;
            out_tail->slot = s;
            out_tail->aligned_len = m.aligned_len;
            out_tail->full_len = m.full_len;
            out_tail->base_hash = m.base_hash;
            out_tail->tail_hash = m.tail_hash;
        }
        if (out_tail->slot >= 0) {
            best_len = out_tail->full_len;
            best_hash = out_tail->base_hash;
            best_touched_count = out_tail->aligned_len / BLOCK_TOKENS;
            best_state_slot = -1;
        }
    }

    if (best_len > 0) {
        out_hash = best_hash;
        for (int i = 0; i < best_touched_count; ++i) {
            const int ks = touched_kv_slots[static_cast<size_t>(i)];
            if (ks >= 0) {
                kv_slot_epoch_[ks] = ++access_epoch_;
                if (kv_slot_hits_[ks] < UINT32_MAX) ++kv_slot_hits_[ks];
            }
        }
        if (best_state_slot >= 0) {
            state_slot_epoch_[best_state_slot] = ++access_epoch_;
            if (state_slot_hits_[best_state_slot] < UINT32_MAX) ++state_slot_hits_[best_state_slot];
        }
    }
    return best_len;
}

int PrefixRingCache::restore_prefix(
    const Hash128& target_hash,
    DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_dma,
    cudaStream_t stream_compute,
    LeafInfo* out_info,
    std::vector<uint8_t>* out_exact_blk_mask,
    bool skip_state_copy,
    Tier2ColdKvPool* tier2,
    int tok_base_offset,
    int kv_slot_id,
    bool skip_kv_copy
) const {
    if (!enabled_) return 0;
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Resolve leaf state (L2 live, or promote from L3 disk spill)
    int leaf_state_slot = -1;
    ImprintEntry leaf_meta{};
    {
        bool resolved = false;
        auto it = entries_.find(target_hash);
        if (it != entries_.end() && (skip_state_copy || state_slot_live(it->second))) {
            leaf_meta = it->second;
            leaf_state_slot = leaf_meta.state_slot;
            if (!skip_state_copy) {
                state_slot_epoch_[leaf_state_slot] = ++access_epoch_;
                if (state_slot_hits_[leaf_state_slot] < UINT32_MAX) ++state_slot_hits_[leaf_state_slot];
            }
            resolved = true;
        }
        if (!resolved && skip_state_copy && spill_.enabled()) {
            PrefixDiskSpill::KvDiskMeta km{};
            if (spill_.has_kv(target_hash, &km)) {
                leaf_meta = ImprintEntry{};
                leaf_meta.hash = target_hash;
                leaf_meta.parent_hash = km.parent_hash;
                leaf_meta.prefix_len = km.prefix_tokens;
                leaf_meta.kv_slot = -1;
                leaf_meta.state_slot = -1;
                leaf_meta.kv_has_exact_mask = km.has_exact_mask;
                leaf_state_slot = -1;
                resolved = true;
            }
        }
        if (!resolved && spill_.enabled() && spill_.has_state(target_hash)) {
            PrefixDiskSpill::StateDiskMeta sm{};
            const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
            if (st_slot < 0) return 0;
            state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
            uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * state_slot_bytes_;
            if (!spill_.read_state(target_hash, h_st, state_slot_bytes_, &sm)) return 0;
            const uint64_t st_gen = ++gen_counter_;
            state_slot_gen_[st_slot] = st_gen;
            state_slot_owner_[st_slot] = target_hash;
            state_slot_epoch_[st_slot] = ++access_epoch_;
            state_slot_hits_[st_slot] = 1;
            state_slot_pinned_[st_slot] = 0;

            ImprintEntry& e = entries_[target_hash];
            e.hash = target_hash;
            e.parent_hash = sm.parent_hash;
            e.prefix_len = sm.prefix_tokens;
            e.state_slot = st_slot;
            e.state_gen = st_gen;
            e.comp_start = sm.comp_start;
            e.comp_end = sm.comp_end;
            e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
            std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
            e.ple_last_ids[0] = sm.ple_last_ids[0];
            e.ple_last_ids[1] = sm.ple_last_ids[1];
            e.kv_has_exact_mask = sm.kv_has_exact_mask;
            leaf_meta = e;
            leaf_state_slot = st_slot;
            resolved = true;
        }
        if (!resolved) return 0;
    }

    const bool is_extra_slot = (tok_base_offset != 0 || kv_slot_id != 0);
    const int avail_vram = std::max(0, kv.max_tokens - tok_base_offset);
    const int tier2_cap = (!is_extra_slot && tier2 && tier2->enabled && kv_mode_ == kvarn::KVarNMode::OFF) ? tier2->cold_max_tokens : 0;
    const int total_cap = avail_vram + tier2_cap;
    if (leaf_meta.prefix_len <= 0 || (leaf_meta.prefix_len % BLOCK_TOKENS) != 0 || leaf_meta.prefix_len > total_cap) {
        return 0;
    }

    // 2. Walk ancestor chain from leaf back to block 0 (checking both L2 and L3 metadata first)
    const int num_chunks = leaf_meta.prefix_len / BLOCK_TOKENS;
    const int vram_chunks = std::min(num_chunks, avail_vram / BLOCK_TOKENS);
    const bool use_tier2 = !skip_kv_copy && !is_extra_slot && (tier2 != nullptr) && tier2->enabled &&
                           kv_mode_ == kvarn::KVarNMode::OFF && leaf_meta.prefix_len > kv.max_tokens;
    std::vector<Hash128> chain_hashes(static_cast<size_t>(num_chunks));
    std::vector<int> kv_slots(static_cast<size_t>(num_chunks), -1);
    std::vector<uint64_t> chunk_exact_masks(static_cast<size_t>(num_chunks) * 8, ~0ULL);
    if (!skip_kv_copy) {
        Hash128 cur = target_hash;
        for (int c = num_chunks - 1; c >= 0; --c) {
            chain_hashes[static_cast<size_t>(c)] = cur;
            auto cit = entries_.find(cur);
            if (cit != entries_.end() && kv_slot_live(cit->second)) {
                const int ks = cit->second.kv_slot;
                kv_slots[static_cast<size_t>(c)] = ks;
                kv_slot_epoch_[ks] = ++access_epoch_;
                if (kv_slot_hits_[ks] < UINT32_MAX) ++kv_slot_hits_[ks];
                std::memcpy(&chunk_exact_masks[static_cast<size_t>(c) * 8],
                            &kv_slot_exact_mask_[static_cast<size_t>(ks) * 8], 8 * sizeof(uint64_t));
                cur = cit->second.parent_hash;
            } else if (spill_.enabled()) {
                PrefixDiskSpill::KvDiskMeta km{};
                if (!spill_.has_kv(cur, &km)) return 0;
                std::memcpy(&chunk_exact_masks[static_cast<size_t>(c) * 8], km.exact_mask, 8 * sizeof(uint64_t));
                cur = km.parent_hash;
            } else {
                return 0;
            }
        }
    }

    // 2b. Zero-copy VRAM shared-prefix skip (slot 0 or CoW shared-page fork): chunks already live
    //     in VRAM with the same chain hash need neither DMA nor unpack.
    int skip_c = skip_kv_copy ? vram_chunks : 0;
    if (!skip_kv_copy && !is_extra_slot) {
        int valid_tokens = kv.seq_len;
        if (valid_tokens <= 0) valid_tokens = vram_preserved_tokens_;
        const int valid_chunks = valid_tokens / BLOCK_TOKENS;
        const int tracked = static_cast<int>(vram_chunk_hashes_.size());
        while (skip_c < vram_chunks && skip_c < valid_chunks && skip_c < tracked &&
               vram_chunk_hashes_[static_cast<size_t>(skip_c)] == chain_hashes[static_cast<size_t>(skip_c)]) {
            ++skip_c;
        }
    }

    // 3. Promote any L3-only chunks that will actually be unpacked into L2 slots
    //    (protecting the active chain from self-eviction).
    for (int c = skip_c; !skip_kv_copy && c < num_chunks; ++c) {
        if (kv_slots[static_cast<size_t>(c)] >= 0) continue;
        const Hash128 ch = chain_hashes[static_cast<size_t>(c)];
        const int ks = alloc_kv_slot_locked(chain_hashes.data(), chain_hashes.size());
        if (ks < 0) return 0;
        kv_slot_gen_[ks] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(ks) * kv_chunk_bytes_;
        PrefixDiskSpill::KvDiskMeta km{};
        kv_slot_sel_hits_[ks].clear();
        kv_slot_tok_bias_[ks].clear();
        if (spill_compact_cfg_.active() && kv_mode_ == kvarn::KVarNMode::OFF) {
            std::vector<uint8_t> raw_or_comp;
            if (!spill_.read_kv_var(ch, raw_or_comp, &km)) return 0;
            if (is_compacted_kv_payload(raw_or_comp.data(), raw_or_comp.size())) {
                if (!decompress_int8_kv_chunk(raw_or_comp.data(), raw_or_comp.size(),
                                              h_kv, kv_chunk_bytes_, &kv_slot_tok_bias_[ks])) {
                    return 0;
                }
            } else if (raw_or_comp.size() == kv_chunk_bytes_) {
                std::memcpy(h_kv, raw_or_comp.data(), kv_chunk_bytes_);
            } else {
                return 0;
            }
        } else {
            if (!spill_.read_kv(ch, h_kv, kv_chunk_bytes_, &km)) return 0;
        }
        const uint64_t kg = ++gen_counter_;
        kv_slot_gen_[ks] = kg;
        kv_slot_owner_[ks] = ch;
        kv_slot_epoch_[ks] = ++access_epoch_;
        kv_slot_hits_[ks] = 1;
        kv_slot_pinned_[ks] = 0;
        kv_slot_has_exact_mask_[ks] = km.has_exact_mask ? 1 : 0;
        std::memcpy(&kv_slot_exact_mask_[static_cast<size_t>(ks) * 8], km.exact_mask, 8 * sizeof(uint64_t));
        std::memcpy(&chunk_exact_masks[static_cast<size_t>(c) * 8], km.exact_mask, 8 * sizeof(uint64_t));

        ImprintEntry& ce = entries_[ch];
        ce.hash = ch;
        ce.parent_hash = km.parent_hash;
        ce.prefix_len = km.prefix_tokens;
        ce.kv_slot = ks;
        ce.kv_gen = kg;
        kv_slots[static_cast<size_t>(c)] = ks;
    }

    // 4. Blast 61.56 MiB recurrent state directly into GPU committed slot.
    //    Single-stream path (default) keeps the small state DMAs on stream_compute (no cross-stream events).
    const bool use_async_dma = (async_dma_override_ >= 0) ? (async_dma_override_ != 0)
                                                         : prefix_async_dma_enabled();
    cudaStream_t state_stream = use_async_dma ? stream_dma : stream_compute;
    if (!skip_state_copy) {
        const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(leaf_state_slot) * state_slot_bytes_;
        const size_t off_gdn_conv     = state_gdn_bytes_;
        const size_t off_ple_conv     = off_gdn_conv + STATE_GDN_CONV_BYTES;
        const size_t off_idx_raw      = off_ple_conv + STATE_PLE_CONV_BYTES;
        if (gdn_state_int8_) {
            ScratchBumpAllocator sb_state(gpu_scratch, 64ULL << 20);
            uint8_t* stage = static_cast<uint8_t*>(sb_state.alloc(state_gdn_bytes_, 256));
            HF_CUDA_CHECK(cudaMemcpyAsync(stage, st_src, state_gdn_bytes_, cudaMemcpyHostToDevice, stream_compute));
            gdn_state_i8_to_fp32_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128, 0, stream_compute>>>(
                reinterpret_cast<const int8_t*>(stage),
                reinterpret_cast<const float*>(stage + PrefixRingCache::STATE_GDN_I8_DATA_BYTES),
                state.gdn_state[state.committed]);
            // Release the gpu_scratch base before the KV DMA path can use it on stream_dma.
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed], st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, state_stream));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed],  st_src + off_gdn_conv, STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, state_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed],  st_src + off_ple_conv, STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, state_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw,                       st_src + off_idx_raw,  STATE_IDX_RAW_BYTES,  cudaMemcpyHostToDevice, state_stream));
    }

    if (out_exact_blk_mask) {
        out_exact_blk_mask->assign(static_cast<size_t>(num_chunks) * BLOCK_IDX_BLKS, 1u);
        for (int c = 0; c < num_chunks; ++c) {
            unpack_exact_mask_512(
                &chunk_exact_masks[static_cast<size_t>(c) * 8],
                out_exact_blk_mask->data() + static_cast<size_t>(c) * BLOCK_IDX_BLKS);
        }
    }
    dram_chunk_hits_ += static_cast<uint64_t>(num_chunks);

    // 5. Batch DMA + GPU unpack for only the VRAM chunks not already valid in VRAM.
    const int vram_copy_chunks = vram_chunks - skip_c;
    const int copy_chunks = num_chunks - skip_c;
    if (use_async_dma && !ev_dma_done_[0]) {
        for (int i = 0; i < 2; ++i) {
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done_[i], cudaEventDisableTiming));
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gpu_done_[i], cudaEventDisableTiming));
        }
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_all_dma_, cudaEventDisableTiming));
    }
    auto chunk_dma_bytes = [&](int c) -> size_t {
        // Sinks live at the tail of each compact slot and are only packed/read for chunk 0.
        return (c == 0) ? kv_chunk_bytes_ : kv_non_sink_bytes_;
    };
    if (vram_copy_chunks > 0 && use_async_dma) {
        ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
        uint8_t* stage[2] = {
            static_cast<uint8_t*>(sb.alloc(kv_chunk_bytes_, 256)),
            static_cast<uint8_t*>(sb.alloc(kv_chunk_bytes_, 256))
        };
        for (int idx = 0; idx < vram_copy_chunks; ++idx) {
            const int c = skip_c + idx;
            const int buf = idx & 1;
            if (idx >= 2) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma, ev_gpu_done_[buf], 0));
            }
            const int ks = kv_slots[static_cast<size_t>(c)];
            const uint8_t* h_chunk = kv_pool_base_ + static_cast<size_t>(ks) * kv_chunk_bytes_;
            HF_CUDA_CHECK(cudaMemcpyAsync(stage[buf], h_chunk, chunk_dma_bytes(c), cudaMemcpyHostToDevice, stream_dma));
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_[buf], stream_dma));

            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_dma_done_[buf], 0));
            kv_chunk_unpack(kv, c * BLOCK_TOKENS, stage[buf], stream_compute, tok_base_offset, kv_slot_id);
            HF_CUDA_CHECK(cudaEventRecord(ev_gpu_done_[buf], stream_compute));
        }
        HF_CUDA_CHECK(cudaEventRecord(ev_all_dma_, stream_dma));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_all_dma_, 0));
    } else if (use_async_dma) {
        HF_CUDA_CHECK(cudaEventRecord(ev_all_dma_, stream_dma));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_all_dma_, 0));
    } else if (vram_copy_chunks > 0) {
        (void)stream_dma;
        const int max_batch = std::min(4, std::max(1, static_cast<int>((64ULL << 20) / kv_chunk_bytes_)));
        const int batch = std::min(max_batch, vram_copy_chunks);
        ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
        uint8_t* stage_base = static_cast<uint8_t*>(sb.alloc(static_cast<size_t>(batch) * kv_chunk_bytes_, 256));
        for (int c0 = skip_c; c0 < vram_chunks; c0 += batch) {
            const int n = std::min(batch, vram_chunks - c0);
            for (int i = 0; i < n; ++i) {
                const int c = c0 + i;
                const int ks = kv_slots[static_cast<size_t>(c)];
                const uint8_t* h_chunk = kv_pool_base_ + static_cast<size_t>(ks) * kv_chunk_bytes_;
                uint8_t* stage = stage_base + static_cast<size_t>(i) * kv_chunk_bytes_;
                HF_CUDA_CHECK(cudaMemcpyAsync(stage, h_chunk, chunk_dma_bytes(c), cudaMemcpyHostToDevice, stream_compute));
            }
            for (int i = 0; i < n; ++i) {
                const int c = c0 + i;
                uint8_t* stage = stage_base + static_cast<size_t>(i) * kv_chunk_bytes_;
                kv_chunk_unpack(kv, c * BLOCK_TOKENS, stage, stream_compute, tok_base_offset, kv_slot_id);
            }
        }
    }

    // 5a-bias. Upload per-token Attention-Matching log-mass bias (+beta / -1e4 mask) for
    // promoted compacted chunks into `kv.tok_attn_bias` (0 overhead when OFF or all exact!).
    int restored_compacted_cnt = 0;
    if (!skip_kv_copy && kv.tok_attn_bias != nullptr && kv_mode_ == kvarn::KVarNMode::OFF) {
        constexpr size_t kLayerChunkBiasElems = static_cast<size_t>(BLOCK_TOKENS) * QsaPagedKvCache::KV_HEADS;
        for (int c = 0; c < vram_chunks; ++c) {
            const int ks = kv_slots[static_cast<size_t>(c)];
            const bool has_b = (ks >= 0 && kv_slot_tok_bias_[static_cast<size_t>(ks)].size() == 10ULL * kLayerChunkBiasElems);
            if (has_b) ++restored_compacted_cnt;
            if (c < skip_c) continue;
            const int tok_start = tok_base_offset + c * BLOCK_TOKENS;
            for (int l = 0; l < ModelConfig::NUM_QSA_LAYERS; ++l) {
                half* d_dst = kv.tok_attn_bias + (static_cast<size_t>(l) * kv.max_tokens + tok_start) * QsaPagedKvCache::KV_HEADS;
                if (has_b) {
                    const uint16_t* h_src = kv_slot_tok_bias_[static_cast<size_t>(ks)].data() + static_cast<size_t>(l) * kLayerChunkBiasElems;
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, kLayerChunkBiasElems * sizeof(half), cudaMemcpyHostToDevice, stream_compute));
                } else {
                    HF_CUDA_CHECK(cudaMemsetAsync(d_dst, 0, kLayerChunkBiasElems * sizeof(half), stream_compute));
                }
            }
        }
        kv.has_compacted_bias = (restored_compacted_cnt > 0);
    }
    last_restore_compacted_chunks_.store(restored_compacted_cnt, std::memory_order_relaxed);

    // 5b. Host-DRAM unpack for chunks beyond VRAM cap into Tier-2 Cold KV (+ Local-Tail Ring mirror).
    int tier2_chunks = 0;
    if (use_tier2 && vram_chunks < num_chunks) {
        // Tier-2 pages are addressed cold-token-relative; drop stale CLOCK cache lines first.
        tier2->reset_cache(stream_compute);
        ScratchBumpAllocator sb_ring(gpu_scratch, 64ULL << 20);
        uint8_t* ring_stage = (tier2->d_ring_k != nullptr)
            ? static_cast<uint8_t*>(sb_ring.alloc(KV_CHUNK_BYTES, 256))
            : nullptr;
        const size_t ring_bytes = 2 * KV_CHUNK_K_BYTES + 2 * KV_CHUNK_SC_BYTES;
        for (int c = vram_chunks; c < num_chunks; ++c) {
            const int ks = kv_slots[static_cast<size_t>(c)];
            const uint8_t* h_chunk = kv_pool_base_ + static_cast<size_t>(ks) * kv_chunk_bytes_;
            const int tok_start = c * BLOCK_TOKENS;
            const int ctok_start = tok_start - kv.max_tokens;
            unpack_host_chunk_to_tier2(h_chunk, *tier2, ctok_start, stream_compute);
            ++tier2_chunks;

            // Mirror the last chunks into the 4,096-token VRAM Local-Tail Ring so DFly2 and
            // the QSA local tail read VRAM from the first decoded token.
            if (ring_stage != nullptr &&
                tok_start >= leaf_meta.prefix_len - Tier2ColdKvPool::LOCAL_RING_TOKENS) {
                HF_CUDA_CHECK(cudaMemcpyAsync(ring_stage, h_chunk, ring_bytes, cudaMemcpyHostToDevice, stream_compute));
                prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
                    ring_stage, tier2->d_ring_k, tier2->d_ring_v, tier2->d_ring_ks, tier2->d_ring_vs, nullptr,
                    Tier2ColdKvPool::LOCAL_RING_TOKENS, 0, tok_start & Tier2ColdKvPool::LOCAL_RING_MASK);
            }
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    kv.seq_len = leaf_meta.prefix_len;
    if (!skip_state_copy) {
        state.ple_last_ids[0] = leaf_meta.ple_last_ids[0];
        state.ple_last_ids[1] = leaf_meta.ple_last_ids[1];
    }
    if (out_info) {
        out_info->comp_start = leaf_meta.comp_start;
        out_info->comp_end   = leaf_meta.comp_end;
        out_info->n_tiles    = std::min(leaf_meta.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < out_info->n_tiles; ++i) out_info->tiles[i] = leaf_meta.tiles[i];
        out_info->kv_has_exact_mask = leaf_meta.kv_has_exact_mask;
    }

    // All VRAM chunks [0 .. vram_chunks) are now bit-exact in VRAM for this chain (slot 0 tracking only).
    if (!skip_kv_copy && !is_extra_slot) {
        vram_chunk_hashes_.assign(chain_hashes.begin(), chain_hashes.begin() + vram_chunks);
        vram_preserved_tokens_ = 0;
    }

    const auto t_end = std::chrono::steady_clock::now();
    const uint64_t restore_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count());
    last_restore_us_.store(restore_us, std::memory_order_relaxed);
    last_restore_copied_chunks_.store(copy_chunks, std::memory_order_relaxed);
    last_restore_skipped_chunks_.store(skip_c, std::memory_order_relaxed);
    total_restore_us_.fetch_add(restore_us, std::memory_order_relaxed);
    total_restores_.fetch_add(1, std::memory_order_relaxed);
    if (tier2_chunks > 0) {
        const double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::fprintf(stderr, "[PrefixRing] Restored %d tok (%d chunks: %d VRAM + %d Tier-2) in %.1f ms (%.2f GB/s)\n",
                     leaf_meta.prefix_len, num_chunks, num_chunks - tier2_chunks, tier2_chunks,
                     ms, (double(num_chunks) * KV_CHUNK_BYTES + state_slot_bytes_) / (ms * 1e6));
    }
    return leaf_meta.prefix_len;
}

void PrefixRingCache::attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    ImprintEntry& e = it->second;
    e.n_tiles = std::min(static_cast<int>(sorted_tiles.size()), MAX_LEAF_TILES);
    for (int i = 0; i < e.n_tiles; ++i) e.tiles[i] = sorted_tiles[static_cast<size_t>(i)];
}

void PrefixRingCache::mark_leaf_exact_mask_live(const Hash128& leaf_hash) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    it->second.kv_has_exact_mask = true;
}

bool PrefixRingCache::update_kv_chunk_exact(
    const Hash128& chunk_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    const uint8_t* chunk_exact_blk_mask_512,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    const Tier2ColdKvPool* tier2
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return false;
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = tok_start + BLOCK_TOKENS <= kv.max_tokens;
    const bool use_tier2 = !fits_vram && kv_mode_ == kvarn::KVarNMode::OFF &&
                           tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return false;
    auto it = entries_.find(chunk_hash);
    if (it == entries_.end() || !kv_slot_live(it->second)) return false;

    const int kv_slot = it->second.kv_slot;
    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_chunk_bytes_;
    if (fits_vram) {
        ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_chunk_bytes_, 256));
        kv_chunk_pack(kv, tok_start, stage, stream_compute);
        if (kv_mode_ == kvarn::KVarNMode::OFF) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, kv_main_copy_bytes_, cudaMemcpyDeviceToHost, stream_compute));
            if (prefix_len == BLOCK_TOKENS && kv_main_sink_bytes_ > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(h_kv + kv_main_sink_off_, stage + kv_main_sink_off_,
                                              kv_main_sink_bytes_, cudaMemcpyDeviceToHost, stream_compute));
            }
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    } else {
        pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
    }

    uint64_t new_mask[8];
    pack_exact_mask_512(chunk_exact_blk_mask_512, new_mask);
    uint64_t* dst_mask = &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8];
    if (kv_slot_has_exact_mask_[kv_slot]) {
        for (int w = 0; w < 8; ++w) dst_mask[w] |= new_mask[w];
    } else {
        std::memcpy(dst_mask, new_mask, sizeof(new_mask));
        kv_slot_has_exact_mask_[kv_slot] = 1;
    }
    kv_slot_epoch_[kv_slot] = ++access_epoch_;

    // Keep L3 copy in sync if this chunk was already spilled to disk
    if (spill_.enabled() && spill_.has_kv(chunk_hash)) {
        PrefixDiskSpill::KvDiskMeta meta{};
        meta.parent_hash = it->second.parent_hash;
        meta.prefix_tokens = it->second.prefix_len;
        meta.has_exact_mask = true;
        std::memcpy(meta.exact_mask, dst_mask, sizeof(meta.exact_mask));
        spill_.enqueue_kv(chunk_hash, meta, h_kv, kv_chunk_bytes_);
    }
    return true;
}

bool PrefixRingCache::leaf_info(const Hash128& leaf_hash, LeafInfo& out) const {
    if (!enabled_) return false;
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end()) {
        const ImprintEntry& e = it->second;
        LeafInfo info;
        info.comp_start = e.comp_start;
        info.comp_end   = e.comp_end;
        info.n_tiles    = std::min(e.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = e.tiles[i];
        info.kv_has_exact_mask = e.kv_has_exact_mask;
        out = info;
        return true;
    }
    if (spill_.enabled()) {
        PrefixDiskSpill::StateDiskMeta sm{};
        if (spill_.has_state(leaf_hash, &sm)) {
            LeafInfo info;
            info.comp_start = sm.comp_start;
            info.comp_end   = sm.comp_end;
            info.n_tiles    = std::min(sm.n_tiles, MAX_LEAF_TILES);
            for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = sm.tiles[i];
            info.kv_has_exact_mask = sm.kv_has_exact_mask;
            out = info;
            return true;
        }
    }
    return false;
}

bool PrefixRingCache::copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const {
    if (!enabled_ || dst_gpu == nullptr) return false;
    auto send_imprint = [&](const uint8_t* imprint) {
        if (!gdn_state_int8_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, imprint, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        const size_t gdn_floats = STATE_GDN_BYTES / sizeof(float);
        std::vector<float> tmp(gdn_floats);
        const int8_t* q = reinterpret_cast<const int8_t*>(imprint);
        const float* sc = reinterpret_cast<const float*>(imprint + STATE_GDN_I8_DATA_BYTES);
        constexpr int DK = ModelConfig::GDN_K_HEAD_DIM;
        constexpr int DV = ModelConfig::GDN_V_HEAD_DIM;
        for (int h = 0; h < STATE_GDN_I8_HEADS; ++h) {
            const size_t base = static_cast<size_t>(h) * DK * DV;
            const float* s = sc + static_cast<size_t>(h) * DV;
            const int8_t* qh = q + base;
            float* out = tmp.data() + base;
            for (int k = 0; k < DK; ++k) {
                const size_t row = static_cast<size_t>(k) * DV;
                for (int v = 0; v < DV; ++v) out[row + v] = static_cast<float>(qh[row + v]) * s[v];
            }
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, tmp.data(), STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end() && state_slot_live(it->second)) {
        const ImprintEntry& e = it->second;
        state_slot_epoch_[e.state_slot] = ++access_epoch_;
        const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(e.state_slot) * state_slot_bytes_;
        send_imprint(st_src);
        return true;
    }
    if (spill_.enabled() && spill_.has_state(leaf_hash)) {
        PrefixDiskSpill::StateDiskMeta sm{};
        const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
        if (st_slot < 0) return false;
        state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * state_slot_bytes_;
        if (!spill_.read_state(leaf_hash, h_st, state_slot_bytes_, &sm)) return false;
        const uint64_t st_gen = ++gen_counter_;
        state_slot_gen_[st_slot] = st_gen;
        state_slot_owner_[st_slot] = leaf_hash;
        state_slot_epoch_[st_slot] = ++access_epoch_;
        state_slot_hits_[st_slot] = 1;
        state_slot_pinned_[st_slot] = 0;

        ImprintEntry& e = entries_[leaf_hash];
        e.hash = leaf_hash;
        e.parent_hash = sm.parent_hash;
        e.prefix_len = sm.prefix_tokens;
        e.state_slot = st_slot;
        e.state_gen = st_gen;
        e.comp_start = sm.comp_start;
        e.comp_end = sm.comp_end;
        e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
        std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
        e.ple_last_ids[0] = sm.ple_last_ids[0];
        e.ple_last_ids[1] = sm.ple_last_ids[1];
        e.kv_has_exact_mask = sm.kv_has_exact_mask;

        send_imprint(h_st);
        return true;
    }
    return false;
}

void PrefixRingCache::capture_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const DualSlotRecurrentState& state,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    int comp_start,
    int comp_end,
    bool pin,
    bool supersede_parent_state,
    const uint8_t* chunk_exact_blk_mask_512,
    const Tier2ColdKvPool* tier2,
    int tok_base_offset,
    int kv_slot_id
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const bool is_extra_slot = (tok_base_offset != 0 || kv_slot_id != 0);
    // The newest chunk sits either in the VRAM pool or (beyond its cap) in Tier-2 Cold KV.
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = (tok_base_offset + tok_start + BLOCK_TOKENS <= kv.max_tokens);
    const bool use_tier2 = !is_extra_slot && !fits_vram && kv_mode_ == kvarn::KVarNMode::OFF &&
                           tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return;

    // Prune evicted stale entries periodically so long multi-day sessions never grow entries_ unbounded
    if (entries_.size() > 4096) {
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            const auto& e = it->second;
            if (!kv_slot_live(e) && !state_slot_live(e)) it = entries_.erase(it);
            else ++it;
        }
    }

    // Skip if already present and both slots are still live (still honor pin request)
    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e) && state_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            if (!is_extra_slot && fits_vram) note_vram_capture_(parent_hash, boundary_hash, prefix_len);
            return;
        }
    }

    const int kv_slot = (existing != entries_.end() && kv_slot_live(existing->second))
        ? existing->second.kv_slot
        : alloc_kv_slot_locked();
    const bool reuse_live_kv = (existing != entries_.end() && kv_slot_live(existing->second));
    const uint64_t kv_gen = reuse_live_kv ? existing->second.kv_gen : ++gen_counter_;
    if (!reuse_live_kv) {
        kv_slot_gen_[kv_slot] = kv_gen;
        kv_slot_owner_[kv_slot] = boundary_hash;
        kv_slot_epoch_[kv_slot] = ++access_epoch_;
        kv_slot_hits_[kv_slot] = 0;
        kv_slot_pinned_[kv_slot] = 0;
    }

    const int st_slot = alloc_state_slot_locked(parent_hash, supersede_parent_state);
    const uint64_t st_gen = ++gen_counter_;
    state_slot_gen_[st_slot] = st_gen;
    state_slot_owner_[st_slot] = boundary_hash;
    state_slot_epoch_[st_slot] = ++access_epoch_;
    state_slot_hits_[st_slot] = 0;
    state_slot_pinned_[st_slot] = 0;

    if (!reuse_live_kv) {
        // Pack the newest 2,048-token QSA KV chunk (GPU staging -> D2H, or host-side from Tier-2)
        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_chunk_bytes_;
        if (fits_vram) {
            ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
            uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_chunk_bytes_, 256));
            kv_chunk_pack(kv, tok_start, stage, stream_compute, tok_base_offset, kv_slot_id);
            const size_t copy_bytes = (tok_start == 0) ? kv_chunk_bytes_ : kv_non_sink_bytes_;
            HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, copy_bytes, cudaMemcpyDeviceToHost, stream_compute));
        } else {
            pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
        }

        pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
        kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;
        kv_slot_tok_bias_[kv_slot].clear();
        kv_slot_sel_hits_[kv_slot].clear();
        if (spill_compact_cfg_.active() && fits_vram && kv.d_blk_sel_hits != nullptr) {
            kv_slot_sel_hits_[kv_slot].assign(static_cast<size_t>(BLOCK_IDX_BLKS), 0u);
            HF_CUDA_CHECK(cudaMemcpyAsync(kv_slot_sel_hits_[kv_slot].data(),
                                          kv.d_blk_sel_hits + ((tok_base_offset + tok_start) >> 2),
                                          static_cast<size_t>(BLOCK_IDX_BLKS) * sizeof(uint32_t),
                                          cudaMemcpyDeviceToHost, stream_compute));
        }
    }

    // Copy 61.56 MiB recurrent state -> HugePage state slot
    uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * state_slot_bytes_;
    const size_t off_gdn_conv = state_gdn_bytes_;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    if (gdn_state_int8_) {
        ScratchBumpAllocator sb_state(gpu_scratch, 64ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb_state.alloc(state_gdn_bytes_, 256));
        gdn_state_fp32_to_i8_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128, 0, stream_compute>>>(
            state.gdn_state[state.committed],
            reinterpret_cast<int8_t*>(stage),
            reinterpret_cast<float*>(stage + PrefixRingCache::STATE_GDN_I8_DATA_BYTES));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_st, stage, state_gdn_bytes_, cudaMemcpyDeviceToHost, stream_compute));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_st,                state.gdn_state[state.committed], STATE_GDN_BYTES,      cudaMemcpyDeviceToHost, stream_compute));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_gdn_conv, state.gdn_conv[state.committed],  STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_ple_conv, state.ple_conv[state.committed],  STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_idx_raw,  kv.idx_raw,                       STATE_IDX_RAW_BYTES,  cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    e.state_slot = st_slot;
    e.state_gen = st_gen;
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    e.ple_last_ids[0] = state.ple_last_ids[0];
    e.ple_last_ids[1] = state.ple_last_ids[1];
    e.comp_start = comp_start;
    e.comp_end   = comp_end;
    entries_[boundary_hash] = e;

    if (!is_extra_slot && fits_vram) note_vram_capture_(parent_hash, boundary_hash, prefix_len);
    if (pin) pin_boundary(boundary_hash);
}

void PrefixRingCache::capture_kv_only_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    bool pin,
    const uint8_t* chunk_exact_blk_mask_512,
    const Tier2ColdKvPool* tier2
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = tok_start + BLOCK_TOKENS <= kv.max_tokens;
    const bool use_tier2 = !fits_vram && kv_mode_ == kvarn::KVarNMode::OFF &&
                           tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return;

    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            if (fits_vram) note_vram_capture_(parent_hash, boundary_hash, prefix_len);
            return; // KV chunk already live (preserve any existing state_slot too!)
        }
    }

    const int kv_slot = alloc_kv_slot_locked();
    const uint64_t kv_gen = ++gen_counter_;
    kv_slot_gen_[kv_slot] = kv_gen;
    kv_slot_owner_[kv_slot] = boundary_hash;
    kv_slot_epoch_[kv_slot] = ++access_epoch_;
    kv_slot_hits_[kv_slot] = 0;
    kv_slot_pinned_[kv_slot] = 0;

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * kv_chunk_bytes_;
    if (fits_vram) {
        ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb.alloc(kv_chunk_bytes_, 256));
        kv_chunk_pack(kv, tok_start, stage, stream_compute);
        const size_t copy_bytes = (tok_start == 0) ? kv_chunk_bytes_ : kv_non_sink_bytes_;
        HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, copy_bytes, cudaMemcpyDeviceToHost, stream_compute));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    } else {
        pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
    }

    pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
    kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;
    kv_slot_tok_bias_[kv_slot].clear();
    kv_slot_sel_hits_[kv_slot].clear();
    if (spill_compact_cfg_.active() && fits_vram && kv.d_blk_sel_hits != nullptr) {
        kv_slot_sel_hits_[kv_slot].assign(static_cast<size_t>(BLOCK_IDX_BLKS), 0u);
        HF_CUDA_CHECK(cudaMemcpyAsync(kv_slot_sel_hits_[kv_slot].data(),
                                      kv.d_blk_sel_hits + (tok_start >> 2),
                                      static_cast<size_t>(BLOCK_IDX_BLKS) * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, stream_compute));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    }

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    // An existing entry keeps its imprint: this call only replaces an evicted KV chunk,
    // and a leaf that was a restore point must stay one.
    if (existing != entries_.end()) {
        e.state_slot    = existing->second.state_slot;
        e.state_gen     = existing->second.state_gen;
        e.comp_start    = existing->second.comp_start;
        e.comp_end      = existing->second.comp_end;
        e.n_tiles       = existing->second.n_tiles;
        e.kv_has_exact_mask = existing->second.kv_has_exact_mask;
        std::memcpy(e.tiles, existing->second.tiles, sizeof(e.tiles));
        e.ple_last_ids[0] = existing->second.ple_last_ids[0];
        e.ple_last_ids[1] = existing->second.ple_last_ids[1];
    } else {
        e.state_slot = -1;
        e.state_gen  = 0;
    }
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    entries_[boundary_hash] = e;

    if (fits_vram) note_vram_capture_(parent_hash, boundary_hash, prefix_len);
    if (pin) pin_boundary(boundary_hash);
}

void PrefixRingCache::capture_tail(
    const Hash128& base_hash,
    int aligned_len,
    int full_len,
    const int64_t* tail_tokens,
    const DualSlotRecurrentState& state,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute
) const {
    if (!enabled_ || num_tail_slots_ <= 0 || kv_mode_ == kvarn::KVarNMode::OFF) return;
    if (kv.kvarn_mode == kvarn::KVarNMode::OFF || kv.kvarn_tile_bytes <= 0) return;
    if (aligned_len < BLOCK_TOKENS || (aligned_len % BLOCK_TOKENS) != 0) return;
    if (full_len <= aligned_len || full_len >= aligned_len + BLOCK_TOKENS) return;
    if (tail_tokens == nullptr || full_len > kv.max_tokens) return;
    const int tail_n = full_len - aligned_len;
    const int n_tiles = (full_len >> 7) - (aligned_len >> 7);
    const int n_idx = (full_len >> 2) - (aligned_len >> 2);
    if (n_tiles < 0 || n_tiles > 15 || n_idx < 0 || n_idx > 512) return;
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const int tile_start = aligned_len >> 7;
    const int idx_blk_start = aligned_len >> 2;
    if (tile_start + n_tiles > kv.kvarn_num_tiles) return;
    if (idx_blk_start + n_idx > max_blocks) return;

    const KVarNTailLayout lay = make_kvarn_tail_layout(kv.kvarn_tile_bytes, n_tiles, n_idx, state_slot_bytes_);
    if (tail_packed_off_ + lay.packed_end > tail_slot_bytes_) return;

    const Hash128 tail_hash = blake3_128_chain(base_hash, tail_tokens, tail_n);
    for (int i = 0; i < num_tail_slots_; ++i) {
        TailSlotMeta& m = tail_slots_[static_cast<size_t>(i)];
        if (m.full_len == full_len && m.aligned_len == aligned_len &&
            m.base_hash == base_hash && m.tail_hash == tail_hash) {
            m.epoch = ++tail_epoch_;
            return;
        }
    }

    int slot = -1;
    for (int i = 0; i < num_tail_slots_; ++i) {
        if (tail_slots_[static_cast<size_t>(i)].full_len == 0) { slot = i; break; }
    }
    if (slot < 0) {
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < num_tail_slots_; ++i) {
            const uint64_t ep = tail_slots_[static_cast<size_t>(i)].epoch;
            if (ep < oldest) { oldest = ep; slot = i; }
        }
    }
    if (slot < 0) return;

    tail_slots_[static_cast<size_t>(slot)].full_len = 0; // invalidate victim before DMA overwrite
    uint8_t* h_slot = tail_pool_base_ + static_cast<size_t>(slot) * tail_slot_bytes_;

    ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(std::max<size_t>(lay.packed_end, 256), 256));
    uint8_t* st_stage = gdn_state_int8_ ? static_cast<uint8_t*>(sb.alloc(state_gdn_bytes_, 256)) : nullptr;
    prefix_pack_kvarn_tail_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
        kv.kvarn_tiles, kv.idx_pool, kv.k_kvarn_tail, kv.v_kvarn_tail, stage,
        kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tile_start, idx_blk_start,
        lay.main_tiles_off, lay.main_tiles_layer_bytes,
        lay.main_idx_off, lay.main_idx_layer_bytes,
        lay.main_tail_off, lay.main_tail_k_bytes);

    const size_t off_gdn_conv = state_gdn_bytes_;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    if (gdn_state_int8_) {
        gdn_state_fp32_to_i8_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128, 0, stream_compute>>>(
            state.gdn_state[state.committed],
            reinterpret_cast<int8_t*>(st_stage),
            reinterpret_cast<float*>(st_stage + PrefixRingCache::STATE_GDN_I8_DATA_BYTES));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_slot, st_stage, state_gdn_bytes_, cudaMemcpyDeviceToHost, stream_compute));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_slot, state.gdn_state[state.committed], STATE_GDN_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_slot + off_gdn_conv, state.gdn_conv[state.committed], STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_slot + off_ple_conv, state.ple_conv[state.committed], STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_slot + off_idx_raw, kv.idx_raw, STATE_IDX_RAW_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_slot + tail_packed_off_, stage, lay.packed_end, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    TailSlotMeta& meta = tail_slots_[static_cast<size_t>(slot)];
    meta = TailSlotMeta{};
    meta.base_hash = base_hash;
    meta.tail_hash = tail_hash;
    meta.aligned_len = aligned_len;
    meta.full_len = full_len;
    meta.ple_last_ids[0] = state.ple_last_ids[0];
    meta.ple_last_ids[1] = state.ple_last_ids[1];
    meta.epoch = ++tail_epoch_;
    meta.hits = 0;
    tail_captures_.fetch_add(1, std::memory_order_relaxed);
}

bool PrefixRingCache::restore_tail(
    const TailMatch& match,
    DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute
) const {
    const auto t_start = std::chrono::steady_clock::now();
    if (!enabled_ || num_tail_slots_ <= 0 || kv_mode_ == kvarn::KVarNMode::OFF) return false;
    if (match.slot < 0 || match.slot >= num_tail_slots_ ||
        static_cast<int>(tail_slots_.size()) < num_tail_slots_) return false;
    TailSlotMeta& meta = tail_slots_[static_cast<size_t>(match.slot)];
    if (meta.full_len <= 0 || meta.aligned_len != match.aligned_len || meta.full_len != match.full_len ||
        !(meta.base_hash == match.base_hash) || !(meta.tail_hash == match.tail_hash)) return false;
    if (kv.kvarn_mode == kvarn::KVarNMode::OFF || kv.kvarn_tile_bytes <= 0) return false;
    if (meta.aligned_len < BLOCK_TOKENS || (meta.aligned_len % BLOCK_TOKENS) != 0) return false;
    if (meta.full_len <= meta.aligned_len || meta.full_len >= meta.aligned_len + BLOCK_TOKENS) return false;
    if (meta.full_len > kv.max_tokens) return false;
    const auto base_it = entries_.find(meta.base_hash);
    const bool base_kv_live = base_it != entries_.end() && kv_slot_live(base_it->second);
    if (!base_kv_live && !(spill_.enabled() && spill_.has_kv(meta.base_hash))) return false;
    const int n_tiles = (meta.full_len >> 7) - (meta.aligned_len >> 7);
    const int n_idx = (meta.full_len >> 2) - (meta.aligned_len >> 2);
    if (n_tiles < 0 || n_tiles > 15 || n_idx < 0 || n_idx > 512) return false;
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const int tile_start = meta.aligned_len >> 7;
    const int idx_blk_start = meta.aligned_len >> 2;
    if (tile_start + n_tiles > kv.kvarn_num_tiles) return false;
    if (idx_blk_start + n_idx > max_blocks) return false;
    const KVarNTailLayout lay = make_kvarn_tail_layout(kv.kvarn_tile_bytes, n_tiles, n_idx, state_slot_bytes_);
    if (tail_packed_off_ + lay.packed_end > tail_slot_bytes_) return false;

    const uint8_t* h_slot = tail_pool_base_ + static_cast<size_t>(match.slot) * tail_slot_bytes_;
    const size_t off_gdn_conv = state_gdn_bytes_;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(std::max<size_t>(lay.packed_end, 256), 256));
    uint8_t* st_stage = gdn_state_int8_ ? static_cast<uint8_t*>(sb.alloc(state_gdn_bytes_, 256)) : nullptr;
    if (gdn_state_int8_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(st_stage, h_slot, state_gdn_bytes_, cudaMemcpyHostToDevice, stream_compute));
        gdn_state_i8_to_fp32_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128, 0, stream_compute>>>(
            reinterpret_cast<const int8_t*>(st_stage),
            reinterpret_cast<const float*>(st_stage + PrefixRingCache::STATE_GDN_I8_DATA_BYTES),
            state.gdn_state[state.committed]);
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed], h_slot, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream_compute));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed], h_slot + off_gdn_conv, STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed], h_slot + off_ple_conv, STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw, h_slot + off_idx_raw, STATE_IDX_RAW_BYTES, cudaMemcpyHostToDevice, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(stage, h_slot + tail_packed_off_, lay.packed_end, cudaMemcpyHostToDevice, stream_compute));
    prefix_unpack_kvarn_tail_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
        stage, kv.kvarn_tiles, kv.idx_pool, kv.k_kvarn_tail, kv.v_kvarn_tail,
        kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tile_start, idx_blk_start,
        lay.main_tiles_off, lay.main_tiles_layer_bytes,
        lay.main_idx_off, lay.main_idx_layer_bytes,
        lay.main_tail_off, lay.main_tail_k_bytes);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    kv.seq_len = meta.full_len;
    state.ple_last_ids[0] = meta.ple_last_ids[0];
    state.ple_last_ids[1] = meta.ple_last_ids[1];

    // Only full 2,048-token chunks [0 .. aligned_len) are tracked; the partial chunk is not a skip unit.
    const int keep_chunks = meta.aligned_len / BLOCK_TOKENS;
    if (static_cast<int>(vram_chunk_hashes_.size()) > keep_chunks) {
        vram_chunk_hashes_.resize(static_cast<size_t>(keep_chunks));
    }
    vram_preserved_tokens_ = 0;

    meta.epoch = ++tail_epoch_;
    if (meta.hits < UINT32_MAX) ++meta.hits;
    tail_hits_.fetch_add(1, std::memory_order_relaxed);
    const auto t_end = std::chrono::steady_clock::now();
    const uint64_t tail_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count());
    last_tail_restore_us_.store(tail_us, std::memory_order_relaxed);
    return true;
}
} // namespace hf
