#include "prefix_ring_cache.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hf {

namespace {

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

} // namespace

void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream) {
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool, d_dst,
        kv.max_tokens, kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE, tok_start);
}

void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream) {
    prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        d_src, kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        kv.max_tokens, kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE, tok_start);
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

void PrefixRingCache::init(void* hugepage_base, size_t total_bytes) {
    clear();
    if (!hugepage_base || total_bytes < KV_CHUNK_BYTES + STATE_TOTAL_BYTES) {
        enabled_ = false;
        return;
    }

    // Partition 2/3 to deduplicated 22.5 MiB QSA KV chunks (~16 GiB -> 728 chunks = 1.49M tok),
    // and 1/3 to 61.56 MiB recurrent state imprints (~8 GiB -> 133 full boundaries)!
    const size_t kv_budget    = (total_bytes * 2) / 3;
    const size_t state_budget = total_bytes - kv_budget;

    num_kv_slots_    = static_cast<int>(kv_budget / KV_CHUNK_BYTES);
    num_state_slots_ = static_cast<int>(state_budget / STATE_TOTAL_BYTES);
    kv_pool_base_    = static_cast<uint8_t*>(hugepage_base);
    state_pool_base_ = kv_pool_base_ + static_cast<size_t>(num_kv_slots_) * KV_CHUNK_BYTES;

    kv_slot_gen_.assign(num_kv_slots_, 0);
    state_slot_gen_.assign(num_state_slots_, 0);
    next_kv_slot_ = 0;
    next_state_slot_ = 0;
    gen_counter_ = 1;
    enabled_ = (num_kv_slots_ > 0 && num_state_slots_ > 0);

    std::fprintf(stderr,
                 "[PrefixRing] Initialized %.2f GiB HugePage ring: %d KV chunks (%.2fM tok) + %d recurrent imprints\n",
                 double(total_bytes) / double(1ULL << 30),
                 num_kv_slots_, double(num_kv_slots_ * BLOCK_TOKENS) / 1e6, num_state_slots_);
}

void PrefixRingCache::clear() {
    entries_.clear();
    std::fill(kv_slot_gen_.begin(), kv_slot_gen_.end(), 0);
    std::fill(state_slot_gen_.begin(), state_slot_gen_.end(), 0);
    next_kv_slot_ = 0;
    next_state_slot_ = 0;
    gen_counter_ = 1;
}

int PrefixRingCache::lookup_longest_prefix(const int64_t* tokens, int total_len, Hash128& out_hash) const {
    if (!enabled_ || total_len <= BLOCK_TOKENS) return 0;

    Hash128 h{};
    int best_len = 0;
    Hash128 best_hash{};

    // Leave at least 1 token un-restored so forward_tokens computes exact final logits!
    const int max_prefix = ((total_len - 1) / BLOCK_TOKENS) * BLOCK_TOKENS;
    for (int off = 0; off < max_prefix; off += BLOCK_TOKENS) {
        h = blake3_128_chain(h, tokens + off, BLOCK_TOKENS);
        auto it = entries_.find(h);
        if (it == entries_.end()) break; // chain broken; longer prefixes cannot exist cleanly

        const auto& e = it->second;
        if (e.kv_slot < 0 || kv_slot_gen_[e.kv_slot] != e.kv_gen) break; // KV chunk evicted

        // Valid if this boundary ALSO still owns its recurrent state snapshot!
        if (e.state_slot >= 0 && state_slot_gen_[e.state_slot] == e.state_gen) {
            best_len = e.prefix_len;
            best_hash = h;
        }
    }

    if (best_len > 0) out_hash = best_hash;
    return best_len;
}

int PrefixRingCache::restore_prefix(
    const Hash128& target_hash,
    DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_dma,
    cudaStream_t stream_compute,
    LeafInfo* out_info
) const {
    if (!enabled_) return 0;
    auto it = entries_.find(target_hash);
    if (it == entries_.end()) return 0;
    const ImprintEntry& leaf = it->second;
    if (leaf.state_slot < 0 || state_slot_gen_[leaf.state_slot] != leaf.state_gen) return 0;
    if (leaf.prefix_len > kv.max_tokens) return 0;

    // Collect full KV chunk chain from leaf back to block 0
    const int num_chunks = leaf.prefix_len / BLOCK_TOKENS;
    std::vector<int> kv_slots(num_chunks, -1);
    Hash128 cur = target_hash;
    for (int c = num_chunks - 1; c >= 0; --c) {
        auto cit = entries_.find(cur);
        if (cit == entries_.end()) return 0;
        const auto& ce = cit->second;
        if (ce.kv_slot < 0 || kv_slot_gen_[ce.kv_slot] != ce.kv_gen) return 0;
        kv_slots[c] = ce.kv_slot;
        cur = ce.parent_hash;
    }

    // 1. Blast 61.56 MiB recurrent state directly into GPU committed slot on stream_dma!
    const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(leaf.state_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv = STATE_GDN_BYTES;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed], st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed],  st_src + off_gdn_conv, STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed],  st_src + off_ple_conv, STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw,                       st_src + off_idx_raw,  STATE_IDX_RAW_BYTES,  cudaMemcpyHostToDevice, stream_dma));

    // 2. Double-buffered 22.5 MiB contiguous DMA + GPU unpack for all KV chunks (100% PCIe wire speed!)
    ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
    uint8_t* stage[2] = {
        static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256)),
        static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256))
    };

    cudaEvent_t ev_dma_done[2], ev_gpu_done[2];
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done[i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gpu_done[i], cudaEventDisableTiming));
    }

    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    for (int c = 0; c < num_chunks; ++c) {
        const int buf = c & 1;
        if (c >= 2) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma, ev_gpu_done[buf], 0));
        }
        const uint8_t* h_chunk = kv_pool_base_ + static_cast<size_t>(kv_slots[c]) * KV_CHUNK_BYTES;
        HF_CUDA_CHECK(cudaMemcpyAsync(stage[buf], h_chunk, KV_CHUNK_BYTES, cudaMemcpyHostToDevice, stream_dma));
        HF_CUDA_CHECK(cudaEventRecord(ev_dma_done[buf], stream_dma));

        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_dma_done[buf], 0));
        prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
            stage[buf], kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
            kv.max_tokens, max_blocks, c * BLOCK_TOKENS);
        HF_CUDA_CHECK(cudaEventRecord(ev_gpu_done[buf], stream_compute));
    }

    // Ensure stream_compute waits for final recurrent DMA as well
    cudaEvent_t ev_all_dma;
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_all_dma, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventRecord(ev_all_dma, stream_dma));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_all_dma, 0));

    HF_CUDA_CHECK(cudaEventDestroy(ev_all_dma));
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaEventDestroy(ev_dma_done[i]));
        HF_CUDA_CHECK(cudaEventDestroy(ev_gpu_done[i]));
    }

    kv.seq_len = leaf.prefix_len;
    state.ple_last_ids[0] = leaf.ple_last_ids[0];
    state.ple_last_ids[1] = leaf.ple_last_ids[1];
    if (out_info) {
        out_info->comp_start = leaf.comp_start;
        out_info->comp_end   = leaf.comp_end;
        out_info->n_tiles    = std::min(leaf.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < out_info->n_tiles; ++i) out_info->tiles[i] = leaf.tiles[i];
    }
    return leaf.prefix_len;
}

void PrefixRingCache::attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    ImprintEntry& e = it->second;
    e.n_tiles = std::min(static_cast<int>(sorted_tiles.size()), MAX_LEAF_TILES);
    for (int i = 0; i < e.n_tiles; ++i) e.tiles[i] = sorted_tiles[static_cast<size_t>(i)];
}

bool PrefixRingCache::leaf_info(const Hash128& leaf_hash, LeafInfo& out) const {
    if (!enabled_) return false;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return false;
    const ImprintEntry& e = it->second;
    LeafInfo info;
    info.comp_start = e.comp_start;
    info.comp_end   = e.comp_end;
    info.n_tiles    = std::min(e.n_tiles, MAX_LEAF_TILES);
    for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = e.tiles[i];
    out = info;
    return true;
}

bool PrefixRingCache::copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const {
    if (!enabled_ || dst_gpu == nullptr) return false;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return false;
    const ImprintEntry& e = it->second;
    if (e.state_slot < 0 || e.state_slot >= num_state_slots_ || state_slot_gen_[e.state_slot] != e.state_gen) return false;
    const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(e.state_slot) * STATE_TOTAL_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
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
    int comp_end
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    if (prefix_len > kv.max_tokens) return; // Tier-2 cold KV chunks stay outside VRAM ring

    // Prune evicted stale entries periodically so long multi-day sessions never grow entries_ unbounded
    if (entries_.size() > 4096) {
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            const auto& e = it->second;
            const bool kv_ok = (e.kv_slot >= 0 && kv_slot_gen_[e.kv_slot] == e.kv_gen);
            if (!kv_ok) it = entries_.erase(it);
            else ++it;
        }
    }

    // Skip if already present and both slots are still live
    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (e.kv_slot >= 0 && kv_slot_gen_[e.kv_slot] == e.kv_gen &&
            e.state_slot >= 0 && state_slot_gen_[e.state_slot] == e.state_gen) {
            return;
        }
    }

    const int kv_slot = next_kv_slot_;
    next_kv_slot_ = (next_kv_slot_ + 1) % num_kv_slots_;
    const uint64_t kv_gen = ++gen_counter_;
    kv_slot_gen_[kv_slot] = kv_gen;

    const int st_slot = next_state_slot_;
    next_state_slot_ = (next_state_slot_ + 1) % num_state_slots_;
    const uint64_t st_gen = ++gen_counter_;
    state_slot_gen_[st_slot] = st_gen;

    // Pack the newest 2,048-token QSA KV chunk into contiguous 22.5 MiB GPU staging -> D2H
    ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256));
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        stage, kv.max_tokens, max_blocks, prefix_len - BLOCK_TOKENS);

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * KV_CHUNK_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));

    // Copy 61.56 MiB recurrent state -> HugePage state slot
    uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv = STATE_GDN_BYTES;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(h_st,                state.gdn_state[state.committed], STATE_GDN_BYTES,      cudaMemcpyDeviceToHost, stream_compute));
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
}

void PrefixRingCache::capture_kv_only_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    if (prefix_len > kv.max_tokens) return;

    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (e.kv_slot >= 0 && kv_slot_gen_[e.kv_slot] == e.kv_gen) {
            return; // KV chunk already live (preserve any existing state_slot too!)
        }
    }

    const int kv_slot = next_kv_slot_;
    next_kv_slot_ = (next_kv_slot_ + 1) % num_kv_slots_;
    const uint64_t kv_gen = ++gen_counter_;
    kv_slot_gen_[kv_slot] = kv_gen;

    ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
    uint8_t* stage = static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256));
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        stage, kv.max_tokens, max_blocks, prefix_len - BLOCK_TOKENS);

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * KV_CHUNK_BYTES;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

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
}

} // namespace hf
