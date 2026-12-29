// Unit tests for PrefixRingCache: the host-side 2,048-token prefix ring behind
// prefill_with_prefix_cache().
//
// What these tests pin:
//   1. init(): the 2/3 KV / 1/3 state split, including the sizes quoted for PR #1.
//   2. capture -> lookup -> restore is bit-exact and writes nothing past the prefix.
//   3. KV-only chain links (capture_kv_only_boundary, written by PHOTON tail capture):
//      they carry KV for a longer leaf, cost no recurrent-state slot, and are never a
//      restore point on their own.
//   4. Eviction: a dead state slot drops that restore point only. A dead HEAD chunk
//      drops the whole chain while its other chunks are still live.
//   5. Guards: misaligned or oversized captures must be no-ops.
//   6. What a leaf remembers for a restore (builds with LeafInfo): the compressed range
//      a PHOTON prefill left in front of it, the boundary hash helper, and the GDN
//      state copy a cache-hit turn uses to seed span refreshes.
//
// Needs a CUDA device. Does NOT load model weights (< 1 GiB VRAM, <= 512 MiB pinned).
//
// Exit code: 0 = all checks passed, 1 = at least one failed.
// Checks marked KNOWN-ISSUE report a defect without failing the run.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#include "prefix_ring_cache.cuh"
using namespace hf;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_known = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

// A check for behaviour that is wrong today. It must never fail the suite (that would
// make the suite red by design), but it must stay visible until fixed. Only builds that
// have the feature it describes call it.
[[maybe_unused]] void known_issue(bool fixed, const char* what) {
    if (fixed) {
        ++g_pass;
        std::printf("  [ok]   %s (previously a known issue, now fixed)\n", what);
    } else {
        ++g_known;
        std::printf("  [KNOWN-ISSUE] %s\n", what);
    }
}

constexpr int BLOCK = PrefixRingCache::BLOCK_TOKENS;               // 2,048
constexpr int PAGE = QsaPagedKvCache::PAGE_SIZE;                   // 256
constexpr int HEADS = QsaPagedKvCache::KV_HEADS;                   // 2
constexpr int HDIM = QsaPagedKvCache::HEAD_DIM;                    // 256
constexpr int GRP = QsaPagedKvCache::GROUPS_HEAD;                  // 8
constexpr int BLK_PG = QsaPagedKvCache::BLOCKS_PAGE;               // 64
constexpr int NL = ModelConfig::NUM_QSA_LAYERS;                    // 10
constexpr int IDXD = QsaPagedKvCache::IDX_DIM;                     // 128
constexpr size_t GDN_N = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
constexpr size_t GDN_C = ModelConfig::NUM_GDN_LAYERS * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
constexpr size_t PLE_C = DualSlotRecurrentState::PLE_CONV_HALFS;
constexpr size_t IDR_N = ModelConfig::NUM_QSA_LAYERS * 4 * ModelConfig::QSA_IDX_HEAD_DIM;

constexpr uint8_t POISON = 0xEE;

// Position-indexed test patterns. KV content depends only on the element index, so the
// same bytes are expected no matter which boundary captured them. State content is
// tagged by the boundary it was captured at, so a restore from the wrong leaf is caught.
inline int8_t pat_k(size_t i) { return static_cast<int8_t>(static_cast<int>((i * 7 + 3) % 181) - 90); }
inline int8_t pat_v(size_t i) { return static_cast<int8_t>(static_cast<int>((i * 13 + 11) % 181) - 90); }
inline uint16_t pat_ks(size_t i) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 5) % 64)) * 0.03125f - 1.0f));
    return r.x;
}
inline uint16_t pat_vs(size_t i) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 7 + 1) % 64)) * 0.03125f - 1.0f));
    return r.x;
}
inline uint16_t pat_idx(size_t i) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 3) % 128)) * 0.0625f - 4.0f));
    return r.x;
}
inline float pat_gdn(size_t i, int tag) {
    return static_cast<float>(static_cast<int>((i * 17 + static_cast<size_t>(tag)) % 1000)) * 0.0625f - 31.0f;
}
inline uint16_t pat_hc(size_t i, int tag) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 11 + static_cast<size_t>(tag) * 3) % 256)) * 0.015625f - 2.0f));
    return r.x;
}
inline uint16_t pat_hp(size_t i, int tag) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 7 + static_cast<size_t>(tag) * 5) % 128)) * 0.03125f - 2.0f));
    return r.x;
}
inline uint16_t pat_hi(size_t i, int tag) {
    __half_raw r{}; r.x = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int>((i * 5 + static_cast<size_t>(tag) * 7) % 64)) * 0.0625f - 2.0f));
    return r.x;
}

std::vector<int64_t> make_tokens(int n, uint64_t seed) {
    std::vector<int64_t> t(static_cast<size_t>(n));
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
    for (int i = 0; i < n; ++i) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        t[static_cast<size_t>(i)] = static_cast<int64_t>(z % 200000);
    }
    return t;
}

// KV cache + recurrent state allocated by the engine's own allocators, from a small arena.
struct GpuState {
    StaticGpuArena arena;
    DualSlotRecurrentState st{};
    QsaPagedKvCache kv{};
    void* scratch = nullptr;        // 64 MiB, as the engine's d_work_scratch_
    cudaStream_t compute = nullptr; // engine's stream_compute_
    cudaStream_t dma = nullptr;     // engine's host_dma_.dma_stream()

    size_t kv_elems = 0, sc_elems = 0, idx_elems = 0;
    bool kv_manual = false;
    size_t kvarn_tiles_bytes = 0, kvarn_sink_bytes = 0, kvarn_idx_bytes = 0, kvarn_tail_bytes = 0;

    void init(int device, size_t arena_mib) {
        arena.init(device, arena_mib << 20);
        st.alloc(arena);
        kv.init_from_remaining_arena(arena);
        HF_CUDA_CHECK(cudaMalloc(&scratch, 64ULL << 20));
        HF_CUDA_CHECK(cudaStreamCreate(&compute));
        HF_CUDA_CHECK(cudaStreamCreate(&dma));
        kv_elems = static_cast<size_t>(NL) * kv.num_pages * PAGE * HEADS * HDIM;
        sc_elems = static_cast<size_t>(NL) * kv.num_pages * PAGE * HEADS * GRP;
        idx_elems = static_cast<size_t>(NL) * kv.num_pages * BLK_PG * IDXD;
    }

    void init_kvarn(int device, int num_pages, kvarn::KVarNMode mode) {
        arena.init(device, 160ULL << 20);
        st.alloc(arena);
        kv = QsaPagedKvCache{};
        kv.kvarn_mode = mode;
        kv.num_pages = num_pages;
        kv.max_tokens = num_pages * PAGE;
        kv.max_blocks = num_pages * BLK_PG;
        kv.seq_len = 0;
        const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
        const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(HDIM, 4, v_bits);
        kv.kvarn_tile_bytes = L.tile_bytes;
        kv.kvarn_num_tiles = num_pages * 2;
        kvarn_tiles_bytes = static_cast<size_t>(NL) * kv.kvarn_num_tiles * HEADS * kv.kvarn_tile_bytes;
        kvarn_sink_bytes = static_cast<size_t>(NL) * 128ULL * HEADS * HDIM * sizeof(half);
        kvarn_tail_bytes = static_cast<size_t>(NL) * 256ULL * HEADS * HDIM * sizeof(half);
        kvarn_idx_bytes = static_cast<size_t>(NL) * num_pages * BLK_PG * IDXD * sizeof(half);
        HF_CUDA_CHECK(cudaMalloc(&kv.kvarn_tiles, kvarn_tiles_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_kvarn_sink, kvarn_sink_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_kvarn_sink, kvarn_sink_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_kvarn_tail, kvarn_tail_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_kvarn_tail, kvarn_tail_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_pool, kvarn_idx_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_raw, static_cast<size_t>(IDR_N) * sizeof(half)));
        kv_manual = true;
        kv_elems = static_cast<size_t>(NL) * kv.num_pages * PAGE * HEADS * HDIM;
        sc_elems = static_cast<size_t>(NL) * kv.num_pages * PAGE * HEADS * GRP;
        idx_elems = static_cast<size_t>(NL) * kv.num_pages * BLK_PG * IDXD;
        HF_CUDA_CHECK(cudaMalloc(&scratch, 64ULL << 20));
        HF_CUDA_CHECK(cudaStreamCreate(&compute));
        HF_CUDA_CHECK(cudaStreamCreate(&dma));
    }
    void destroy() {
        if (compute) cudaStreamDestroy(compute);
        if (dma) cudaStreamDestroy(dma);
        if (scratch) cudaFree(scratch);
        if (kv_manual) {
            (void)cudaFree(kv.kvarn_tiles);
            (void)cudaFree(kv.k_kvarn_sink);
            (void)cudaFree(kv.v_kvarn_sink);
            (void)cudaFree(kv.k_kvarn_tail);
            (void)cudaFree(kv.v_kvarn_tail);
            (void)cudaFree(kv.idx_pool);
            (void)cudaFree(kv.idx_raw);
        }
        arena.release();
    }
    void sync() {
        HF_CUDA_CHECK(cudaStreamSynchronize(compute));
        HF_CUDA_CHECK(cudaStreamSynchronize(dma));
    }
};

struct Expected {
    std::vector<int8_t> k, v;
    std::vector<uint16_t> ks, vs, idx;
    void build(const GpuState& g) {
        k.resize(g.kv_elems); v.resize(g.kv_elems);
        ks.resize(g.sc_elems); vs.resize(g.sc_elems);
        idx.resize(g.idx_elems);
        for (size_t i = 0; i < g.kv_elems; ++i) { k[i] = pat_k(i); v[i] = pat_v(i); }
        for (size_t i = 0; i < g.sc_elems; ++i) { ks[i] = pat_ks(i); vs[i] = pat_vs(i); }
        for (size_t i = 0; i < g.idx_elems; ++i) idx[i] = pat_idx(i);
    }
};

template <typename T>
void upload(const void* dst, const std::vector<T>& src, cudaStream_t s) {
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(dst), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, s));
}

// Fill every KV pool with the position pattern (all pages, so any boundary can capture).
void upload_kv_pattern(const GpuState& g, const Expected& e) {
    upload(g.kv.k_int8, e.k, g.compute);
    upload(g.kv.v_int8, e.v, g.compute);
    upload(g.kv.k_scale, e.ks, g.compute);
    upload(g.kv.v_scale, e.vs, g.compute);
    upload(g.kv.idx_pool, e.idx, g.compute);
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
}

// Fill the COMMITTED recurrent slot with the pattern tagged `tag` (what a real forward
// leaves behind at that boundary). The working slot is left alone.
void upload_state(GpuState& g, int tag, int64_t ple0, int64_t ple1) {
    std::vector<float> gdn(GDN_N);
    std::vector<uint16_t> hc(GDN_C), hp(PLE_C), hi(IDR_N);
    for (size_t i = 0; i < GDN_N; ++i) gdn[i] = pat_gdn(i, tag);
    for (size_t i = 0; i < GDN_C; ++i) hc[i] = pat_hc(i, tag);
    for (size_t i = 0; i < PLE_C; ++i) hp[i] = pat_hp(i, tag);
    for (size_t i = 0; i < IDR_N; ++i) hi[i] = pat_hi(i, tag);
    upload(g.st.gdn_state[g.st.committed], gdn, g.compute);
    upload(g.st.gdn_conv[g.st.committed], hc, g.compute);
    upload(g.st.ple_conv[g.st.committed], hp, g.compute);
    upload(g.kv.idx_raw, hi, g.compute);
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
    g.st.ple_last_ids[0] = ple0;
    g.st.ple_last_ids[1] = ple1;
}

// Simulate a fresh request: reset_state() zeroes state and KV, so anything a restore
// must not touch reads back as POISON here.
void wipe(GpuState& g) {
    for (int s = 0; s < 2; ++s) {
        HF_CUDA_CHECK(cudaMemset(g.st.gdn_state[s], POISON, GDN_N * sizeof(float)));
        HF_CUDA_CHECK(cudaMemset(g.st.gdn_conv[s], POISON, GDN_C * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(g.st.ple_conv[s], POISON, PLE_C * sizeof(half)));
    }
    HF_CUDA_CHECK(cudaMemset(g.kv.k_int8, POISON, g.kv_elems));
    HF_CUDA_CHECK(cudaMemset(g.kv.v_int8, POISON, g.kv_elems));
    HF_CUDA_CHECK(cudaMemset(g.kv.k_scale, POISON, g.sc_elems * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(g.kv.v_scale, POISON, g.sc_elems * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(g.kv.idx_pool, POISON, g.idx_elems * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(g.kv.idx_raw, POISON, IDR_N * sizeof(half)));
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
    g.st.committed = 0;
    g.st.working = 1;
    g.st.ple_last_ids[0] = 0;
    g.st.ple_last_ids[1] = 0;
    g.kv.seq_len = 0;
}

std::vector<uint8_t> download(const void* src, size_t bytes) {
    std::vector<uint8_t> host(bytes);
    HF_CUDA_CHECK(cudaMemcpy(host.data(), src, bytes, cudaMemcpyDeviceToHost));
    return host;
}

// Compare `elems` values of width sizeof(T) against want(i). Returns the number of
// mismatches and reports the first one.
template <typename T, typename Want>
size_t compare(const std::vector<uint8_t>& raw, size_t elems, Want want, const char* what) {
    const T* got = reinterpret_cast<const T*>(raw.data());
    size_t bad = 0;
    for (size_t i = 0; i < elems; ++i) {
        T w = want(i);
        if (std::memcmp(&got[i], &w, sizeof(T)) != 0) {
            if (bad == 0) {
                std::printf("    first mismatch in %s at element %zu\n", what, i);
            }
            ++bad;
        }
    }
    return bad;
}

struct Counts { size_t kv, state; };
Counts ring_counts(size_t total_bytes) {
    const size_t kv_budget = (total_bytes * 2) / 3;
    const size_t nkv = kv_budget / PrefixRingCache::KV_CHUNK_BYTES;
    return {nkv, (total_bytes - nkv * PrefixRingCache::KV_CHUNK_BYTES) / PrefixRingCache::STATE_TOTAL_BYTES};
}

// Everything below `prefix_tokens` must equal the position pattern, everything from
// `prefix_tokens` on must still be POISON (a restore may not write past its prefix).
size_t verify_kv(const GpuState& g, const Expected& e, int prefix_tokens) {
    const size_t toks_total = static_cast<size_t>(g.kv.num_pages) * PAGE;
    const size_t pt = static_cast<size_t>(prefix_tokens);
    size_t bad = 0;
    {
        auto tok_of = [&](size_t i) { return (i / (HEADS * HDIM)) % toks_total; };
        const int8_t p = static_cast<int8_t>(POISON);
        auto rk = download(g.kv.k_int8, g.kv_elems);
        auto rv = download(g.kv.v_int8, g.kv_elems);
        bad += compare<int8_t>(rk, g.kv_elems, [&](size_t i) { return tok_of(i) < pt ? e.k[i] : p; }, "k_int8");
        bad += compare<int8_t>(rv, g.kv_elems, [&](size_t i) { return tok_of(i) < pt ? e.v[i] : p; }, "v_int8");
    }
    {
        auto tok_of = [&](size_t i) { return (i / (HEADS * GRP)) % toks_total; };
        const uint16_t p = static_cast<uint16_t>(POISON) * 0x101u;
        auto rks = download(g.kv.k_scale, g.sc_elems * sizeof(half));
        auto rvs = download(g.kv.v_scale, g.sc_elems * sizeof(half));
        bad += compare<uint16_t>(rks, g.sc_elems, [&](size_t i) { return tok_of(i) < pt ? e.ks[i] : p; }, "k_scale");
        bad += compare<uint16_t>(rvs, g.sc_elems, [&](size_t i) { return tok_of(i) < pt ? e.vs[i] : p; }, "v_scale");
    }
    {
        auto tok_of = [&](size_t i) { return ((i / IDXD) % (toks_total / 4)) * 4; };
        const uint16_t p = static_cast<uint16_t>(POISON) * 0x101u;
        auto ri = download(g.kv.idx_pool, g.idx_elems * sizeof(half));
        bad += compare<uint16_t>(ri, g.idx_elems, [&](size_t i) { return tok_of(i) < pt ? e.idx[i] : p; }, "idx_pool");
    }
    return bad;
}

// The committed slot must equal the pattern of the leaf it was restored from; the
// working slot and every scratch buffer must be untouched (POISON).
size_t verify_state(const GpuState& g, int tag, int64_t ple0, int64_t ple1) {
    size_t bad = 0;
    const uint16_t p = static_cast<uint16_t>(POISON) * 0x101u;
    float pf;
    {
        const uint32_t pf_bits = 0xEEEEEEEEu;
        std::memcpy(&pf, &pf_bits, sizeof(pf));
    }
    {
        auto r = download(g.st.gdn_state[g.st.committed], GDN_N * sizeof(float));
        bad += compare<float>(r, GDN_N, [&](size_t i) { return pat_gdn(i, tag); }, "gdn_state[committed]");
        auto rw = download(g.st.gdn_state[g.st.working], GDN_N * sizeof(float));
        bad += compare<float>(rw, GDN_N, [&](size_t) { return pf; }, "gdn_state[working]");
    }
    {
        auto rc = download(g.st.gdn_conv[g.st.committed], GDN_C * sizeof(half));
        auto rw = download(g.st.gdn_conv[g.st.working], GDN_C * sizeof(half));
        bad += compare<uint16_t>(rc, GDN_C, [&](size_t i) { return pat_hc(i, tag); }, "gdn_conv[committed]");
        bad += compare<uint16_t>(rw, GDN_C, [&](size_t) { return p; }, "gdn_conv[working]");
    }
    {
        auto rc = download(g.st.ple_conv[g.st.committed], PLE_C * sizeof(half));
        auto rw = download(g.st.ple_conv[g.st.working], PLE_C * sizeof(half));
        bad += compare<uint16_t>(rc, PLE_C, [&](size_t i) { return pat_hp(i, tag); }, "ple_conv[committed]");
        bad += compare<uint16_t>(rw, PLE_C, [&](size_t) { return p; }, "ple_conv[working]");
    }
    {
        auto ri = download(g.kv.idx_raw, IDR_N * sizeof(half));
        bad += compare<uint16_t>(ri, IDR_N, [&](size_t i) { return pat_hi(i, tag); }, "idx_raw");
    }
    if (g.st.ple_last_ids[0] != ple0 || g.st.ple_last_ids[1] != ple1) {
        std::printf("    ple_last_ids = {%lld, %lld}, want {%lld, %lld}\n",
                    static_cast<long long>(g.st.ple_last_ids[0]), static_cast<long long>(g.st.ple_last_ids[1]),
                    static_cast<long long>(ple0), static_cast<long long>(ple1));
        ++bad;
    }
    return bad;
}

bool same_hash(const Hash128& a, const Hash128& b) { return a.hi == b.hi && a.lo == b.lo; }

struct PinnedRing {
    void* p = nullptr;
    explicit PinnedRing(size_t bytes) { HF_CUDA_CHECK(cudaMallocHost(&p, bytes)); }
    ~PinnedRing() { if (p) cudaFreeHost(p); }
};

// The chain exactly as engine.cu builds it for a capture at block `blocks`.
Hash128 hash_after(const std::vector<int64_t>& toks, int blocks) {
    Hash128 h{};
    for (int b = 0; b < blocks; ++b) h = blake3_128_chain(h, toks.data() + static_cast<size_t>(b) * BLOCK, BLOCK);
    return h;
}

void capture_full(PrefixRingCache& ring, const std::vector<int64_t>& toks, int blocks, GpuState& g) {
    g.kv.seq_len = blocks * BLOCK;
    ring.capture_boundary(hash_after(toks, blocks - 1), hash_after(toks, blocks), blocks * BLOCK,
                          g.st, g.kv, g.scratch, g.compute);
}

int lookup(const PrefixRingCache& ring, const std::vector<int64_t>& toks, int total_len) {
    Hash128 h{};
    return ring.lookup_longest_prefix(toks.data(), total_len, h);
}

int restore(PrefixRingCache& ring, const std::vector<int64_t>& toks, int total_len, GpuState& g) {
    Hash128 h{};
    const int len = ring.lookup_longest_prefix(toks.data(), total_len, h);
    if (len <= 0) return 0;
    const int got = ring.restore_prefix(h, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    return got;
}

// ---------------------------------------------------------------------------
// 1. init(): partitioning
// ---------------------------------------------------------------------------
void test_init_partition() {
    std::printf("-- init(): 2/3 KV chunks / 1/3 recurrent imprints\n");
    PrefixRingCache ring;
    struct { size_t gib; int kv; int state; const char* src; } golden[] = {
        {24, 728, 133, "engine comment"},
        {16, 485, 88, "PR #1 description"},
    };
    for (const auto& t : golden) {
        void* p = mmap(nullptr, t.gib << 30, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            std::printf("  [skip] could not map %zu GiB of address space\n", t.gib);
            ++g_known;
            continue;
        }
        ring.init(p, t.gib << 30);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%zu GiB -> %d KV chunks + %d state imprints (%s)", t.gib, t.kv, t.state, t.src);
        check(ring.enabled() && ring.num_kv_slots() == t.kv && ring.num_state_slots() == t.state, buf);
        munmap(p, t.gib << 30);
    }
    // The rule itself, on sizes with no quoted number.
    for (size_t mib : {200ULL, 1024ULL, 4096ULL}) {
        void* p = mmap(nullptr, mib << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) continue;
        ring.init(p, mib << 20);
        const Counts c = ring_counts(mib << 20);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%zu MiB -> %zu KV + %zu state (matches 2/3 : 1/3 rule)", mib, c.kv, c.state);
        check(ring.enabled() && static_cast<size_t>(ring.num_kv_slots()) == c.kv &&
                  static_cast<size_t>(ring.num_state_slots()) == c.state, buf);
        munmap(p, mib << 20);
    }
    // Degenerate sizes must disable the ring instead of dividing by zero.
    {
        std::vector<uint8_t> small(64u << 20);
        ring.init(small.data(), small.size());
        check(!ring.enabled(), "64 MiB is too small for one chunk + one imprint -> disabled");
        ring.init(nullptr, 24ULL << 30);
        check(!ring.enabled(), "null base -> disabled");
    }
}

// ---------------------------------------------------------------------------
// 2. Full-chain round trip: bit-exact restore, nothing written past the prefix
// ---------------------------------------------------------------------------
void test_round_trip(int device) {
    std::printf("-- full boundaries: capture -> lookup -> restore is bit-exact\n");
    GpuState g;
    g.init(device, 256);
    {
        Expected e;
        e.build(g);
        upload_kv_pattern(g, e);
        const size_t ring_bytes = 768ULL << 20;
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);
        const Counts c = ring_counts(ring_bytes);
        check(ring.enabled() && c.state >= 3 && c.kv >= 3, "ring: 768 MiB holds >= 3 full boundaries");

        const auto toks = make_tokens(3 * BLOCK + 600, 7);
        upload_state(g, 2048, 111, 222);
        capture_full(ring, toks, 1, g);
        upload_state(g, 4096, 333, 444);
        capture_full(ring, toks, 2, g);
        upload_state(g, 6144, 555, 666);
        capture_full(ring, toks, 3, g);
        g.sync();
        check(ring.num_entries() == 3, "3 captures -> 3 entries");

        // Longest restore point wins.
        wipe(g);
        check(lookup(ring, toks, 3 * BLOCK + 100) == 3 * BLOCK, "lookup: longest boundary (6,144) found");
        check(restore(ring, toks, 3 * BLOCK + 100, g) == 3 * BLOCK, "restore: returns 6,144");
        check(verify_kv(g, e, 3 * BLOCK) == 0, "KV [0 .. 6,144) bit-exact, nothing past 6,144 written");
        check(verify_state(g, 6144, 555, 666) == 0, "recurrent state == the 6,144 leaf, working slot untouched");
        check(g.kv.seq_len == 3 * BLOCK, "kv.seq_len == 6,144");

        // A prompt that diverges after block 1 must fall back to the 2,048 leaf.
        auto diverged = toks;
        for (int i = BLOCK; i < BLOCK + 3000; ++i) diverged[static_cast<size_t>(i)] = (diverged[static_cast<size_t>(i)] + 1) % 200000;
        wipe(g);
        check(lookup(ring, diverged, 5000) == BLOCK, "lookup: divergence after block 1 -> 2,048");
        check(restore(ring, diverged, 5000, g) == BLOCK, "restore: returns 2,048");
        check(verify_kv(g, e, BLOCK) == 0, "KV [0 .. 2,048) bit-exact, blocks 2..3 untouched");
        check(verify_state(g, 2048, 111, 222) == 0, "recurrent state == the 2,048 leaf");

        // At least one token must stay uncached so the final logits are computed.
        check(lookup(ring, toks, BLOCK - 1) == 0 && lookup(ring, toks, BLOCK) == 0, "lookup: a 2,048-token prompt restores nothing");
        check(lookup(ring, toks, BLOCK + 1) == BLOCK, "lookup: a 2,049-token prompt restores 2,048");

        // clear() must drop everything. Afterwards the ring is reusable, but a leaf is
        // only restorable together with every ancestor chunk (chain walk from token 0).
        ring.clear();
        check(lookup(ring, toks, 3 * BLOCK + 100) == 0, "clear(): nothing restorable");
        upload_kv_pattern(g, e);
        upload_state(g, 2 * BLOCK, 777, 888);
        capture_full(ring, toks, 2, g);
        wipe(g);
        check(lookup(ring, toks, 3 * BLOCK + 100) == 0, "chain rule: a leaf whose parent chunk is gone restores nothing");
        upload_kv_pattern(g, e);
        upload_state(g, BLOCK, 999, 1000);
        capture_full(ring, toks, 1, g);
        wipe(g);
        check(restore(ring, toks, 3 * BLOCK + 100, g) == 2 * BLOCK, "clear(): ring usable again");
        check(verify_state(g, 2 * BLOCK, 777, 888) == 0, "clear(): restored leaf is the new one");
        check(verify_kv(g, e, 2 * BLOCK) == 0, "clear(): KV [0 .. 4,096) bit-exact after re-capture");
    }
    g.destroy();
}

// ---------------------------------------------------------------------------
// 3 + 5. KV-only chain links (PR #1 PHOTON tail capture) and guards
// ---------------------------------------------------------------------------
void test_kv_only_chain(int device) {
#ifdef NEFON_HAS_KV_ONLY_CAPTURE
    std::printf("-- KV-only chain links (capture_kv_only_boundary)\n");
    GpuState g;
    g.init(device, 256);
    {
        Expected e;
        e.build(g);
        upload_kv_pattern(g, e);
        const size_t ring_bytes = 512ULL << 20;
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);
        const Counts c = ring_counts(ring_bytes);
        check(ring.enabled() && c.state == 2, "ring: 512 MiB -> exactly 2 state imprints (15 KV chunks)");

        const auto toks = make_tokens(4 * BLOCK + 600, 11);
        upload_state(g, 2048, 11, 12);
        capture_full(ring, toks, 1, g);
        ring.capture_kv_only_boundary(hash_after(toks, 1), hash_after(toks, 2), 2 * BLOCK, g.kv, g.scratch, g.compute);
        ring.capture_kv_only_boundary(hash_after(toks, 2), hash_after(toks, 3), 3 * BLOCK, g.kv, g.scratch, g.compute);
        upload_state(g, 4 * BLOCK, 13, 14);
        capture_full(ring, toks, 4, g);
        g.sync();
        check(ring.num_entries() == 4, "2 full + 2 KV-only captures -> 4 entries");

        // The 8,192 leaf restores THROUGH the KV-only links.
        wipe(g);
        check(lookup(ring, toks, 9000) == 4 * BLOCK, "lookup: 8,192 leaf found through KV-only links");
        check(restore(ring, toks, 9000, g) == 4 * BLOCK, "restore: returns 8,192");
        check(verify_kv(g, e, 4 * BLOCK) == 0, "KV [0 .. 8,192) bit-exact (KV-only chunks included)");
        check(verify_state(g, 4 * BLOCK, 13, 14) == 0, "recurrent state == the 8,192 leaf");

        // KV-only captures cost no state slot: with only 2 imprints in the ring, the
        // 2,048 leaf must still be alive after 2 more full/KV-only captures.
        auto diverged_b1 = toks;
        for (int i = BLOCK; i < BLOCK + 3000; ++i) diverged_b1[static_cast<size_t>(i)] = (diverged_b1[static_cast<size_t>(i)] + 1) % 200000;
        wipe(g);
        check(lookup(ring, diverged_b1, 5000) == BLOCK, "KV-only links consumed no state slot: 2,048 leaf still restorable");

        // A KV-only boundary is never a restore point on its own.
        auto diverged_b2 = toks;
        for (int i = 2 * BLOCK; i < 2 * BLOCK + 3000; ++i) diverged_b2[static_cast<size_t>(i)] = (diverged_b2[static_cast<size_t>(i)] + 1) % 200000;
        check(lookup(ring, diverged_b2, 9000) == BLOCK, "divergence after block 2 -> falls back to 2,048, not the KV-only 4,096");

        // Guards: misaligned, too short, past the VRAM KV cap -> no-ops.
        const size_t n0 = ring.num_entries();
        ring.capture_kv_only_boundary(Hash128{}, hash_after(toks, 1), 1024, g.kv, g.scratch, g.compute);
        ring.capture_kv_only_boundary(hash_after(toks, 1), hash_after(toks, 1), 3000, g.kv, g.scratch, g.compute);
        ring.capture_kv_only_boundary(hash_after(toks, 1), hash_after(toks, 2), g.kv.max_tokens + BLOCK, g.kv, g.scratch, g.compute);
        ring.capture_boundary(Hash128{}, hash_after(toks, 1), 1024, g.st, g.kv, g.scratch, g.compute);
        g.sync();
        check(ring.num_entries() == n0, "guards: 1,024 / 3,000 / past-cap captures are no-ops");
    }
    g.destroy();
#else
    (void)device;
    std::printf("-- KV-only chain links: [SKIP] this build has no capture_kv_only_boundary\n");
#endif
}

// ---------------------------------------------------------------------------
// 4. Eviction. Uses full captures only, so it runs on every build.
// ---------------------------------------------------------------------------
void test_eviction(int device) {
    std::printf("-- eviction (512 MiB ring: 15 KV chunks, 2 state imprints)\n");
    GpuState g;
    g.init(device, 640);
    {
        const size_t ring_bytes = 512ULL << 20;
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);
        const Counts c = ring_counts(ring_bytes);
        check(ring.enabled() && c.kv == 15 && c.state == 2, "ring sized as expected");
        check(g.kv.max_tokens >= 17 * BLOCK, "KV cache large enough for 17 chunks");

        const auto toks = make_tokens(20 * BLOCK, 13);
        capture_full(ring, toks, 1, g);
        capture_full(ring, toks, 2, g);
        capture_full(ring, toks, 3, g); // takes imprint slot 0 again: the 2,048 leaf loses its state
        g.sync();

        check(lookup(ring, toks, BLOCK + 10) == 0, "state eviction: 2,048 leaf is gone");
        check(lookup(ring, toks, 2 * BLOCK + 10) == 2 * BLOCK, "state eviction: 4,096 leaf survives");
        check(lookup(ring, toks, 19 * BLOCK) == 3 * BLOCK, "longest live leaf (6,144) found");
#ifdef NEFON_HAS_LEAF_INFO
        {
            float* scratch = g.st.gdn_state[g.st.working]; // any 60 MiB GPU buffer
            check(!ring.copy_gdn_state(hash_after(toks, 1), scratch, g.compute),
                  "state eviction: the evicted imprint is not copyable");
            check(ring.copy_gdn_state(hash_after(toks, 2), scratch, g.compute),
                  "state eviction: a live imprint still is");
        }
#endif

        // Twelve more leaves fill the ring exactly (3 + 12 = 15 chunks). With two
        // imprints only the two newest leaves keep a state.
        for (int b = 4; b <= 15; ++b) capture_full(ring, toks, b, g);
        g.sync();
        check(lookup(ring, toks, 19 * BLOCK) == 15 * BLOCK,
              "ring full: all 15 chunks live, the newest leaf (30,720) is the restore point");

        // One more capture wraps the ring onto chunk 0, the chain HEAD.
        capture_full(ring, toks, 16, g);
        g.sync();
        check(lookup(ring, toks, 19 * BLOCK) == 0,
              "head eviction: chunk 0 gone -> nothing restorable although 14 chunks are still live");
        check(lookup(ring, toks, 15 * BLOCK + 10) == 0,
              "head eviction: even the newest leaf is unreachable without the chain head");
    }
    g.destroy();
}

// ---------------------------------------------------------------------------
// 6. What a leaf remembers for a restore (builds with LeafInfo)
// ---------------------------------------------------------------------------
void test_leaf_info(int device) {
#ifdef NEFON_HAS_LEAF_INFO
    std::printf("-- leaf info: compressed range, boundary hash, GDN state copy\n");
    GpuState g;
    g.init(device, 256);
    {
        Expected e;
        e.build(g);
        upload_kv_pattern(g, e);
        const size_t ring_bytes = 768ULL << 20;
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);
        const auto toks = make_tokens(5 * BLOCK + 100, 21);

        bool chain_ok = true;
        for (int k = 1; k <= 4; ++k) chain_ok = chain_ok && same_hash(PrefixRingCache::chain_hash(toks.data(), k), hash_after(toks, k));
        check(chain_ok, "chain_hash equals the per-block chain the engine builds");

        // A lookup walks the chain from token 0, so the leaf needs its ancestors.
        upload_state(g, BLOCK, 11, 12);
        capture_full(ring, toks, 1, g);
        upload_state(g, 2 * BLOCK, 13, 14);
        capture_full(ring, toks, 2, g);
        upload_state(g, 3 * BLOCK, 15, 16);
        capture_full(ring, toks, 3, g);
        upload_state(g, 8192, 21, 22);
        ring.capture_boundary(hash_after(toks, 3), hash_after(toks, 4), 4 * BLOCK, g.st, g.kv, g.scratch, g.compute,
                              /*comp_start=*/1536, /*comp_end=*/4 * BLOCK);
        g.sync();

        wipe(g);
        Hash128 hit{};
        check(ring.lookup_longest_prefix(toks.data(), 5 * BLOCK, hit) == 4 * BLOCK, "leaf found");
        // The tiles the cold span refresh made exact are attached after the leaf is packed.
        const std::vector<int> tids{3, 4, 5, 20};
        ring.attach_tiles(hit, tids);
        Hash128 unknown{};
        unknown.hi = 0x7ULL;
        ring.attach_tiles(unknown, tids); // unknown leaf: no-op

        // The engine reads the same info before it restores (it decides on the anchor first).
        PrefixRingCache::LeafInfo peek;
        bool peek_ok = ring.leaf_info(hit, peek) && peek.comp_start == 1536 && peek.n_tiles == 4;
        for (int i = 0; peek_ok && i < peek.n_tiles; ++i) peek_ok = (peek.tiles[i] == tids[static_cast<size_t>(i)]);
        check(peek_ok, "leaf_info reports range and tiles without restoring");
        check(!ring.leaf_info(unknown, peek), "leaf_info: unknown leaf returns false");

        PrefixRingCache::LeafInfo info;
        const int got = ring.restore_prefix(hit, g.st, g.kv, g.scratch, g.dma, g.compute, &info);
        check(got == 4 * BLOCK, "leaf restored");
        check(info.comp_start == 1536 && info.comp_end == 4 * BLOCK, "leaf carries the compressed range it was captured with");
        bool tiles_ok = (info.n_tiles == 4);
        for (int i = 0; tiles_ok && i < info.n_tiles; ++i) tiles_ok = (info.tiles[i] == tids[static_cast<size_t>(i)]);
        check(tiles_ok, "leaf carries the exact tiles attached to it, ascending");
        const int n_too_many = PrefixRingCache::MAX_LEAF_TILES + 36;
        std::vector<int> too_many(static_cast<size_t>(n_too_many));
        for (int i = 0; i < n_too_many; ++i) too_many[static_cast<size_t>(i)] = i;
        ring.attach_tiles(hit, too_many);
        ring.restore_prefix(hit, g.st, g.kv, g.scratch, g.dma, g.compute, &info);
        bool clamp_ok = (info.n_tiles == PrefixRingCache::MAX_LEAF_TILES);
        for (int i = 0; clamp_ok && i < info.n_tiles; ++i) clamp_ok = (info.tiles[i] == i);
        check(clamp_ok, "a tile list longer than MAX_LEAF_TILES is clamped, lowest tiles kept");
        check(verify_state(g, 8192, 21, 22) == 0, "leaf state restored bit-exact alongside the range");

        // A leaf captured without a range (exact prefill) reports none.
        upload_kv_pattern(g, e);
        upload_state(g, 2 * BLOCK, 33, 34);
        capture_full(ring, toks, 2, g);
        wipe(g);
        ring.restore_prefix(hash_after(toks, 2), g.st, g.kv, g.scratch, g.dma, g.compute, &info);
        check(info.comp_start == 0 && info.comp_end == 0 && info.n_tiles == 0,
              "a leaf written by an exact prefill has no compressed range and no tiles");

        // GDN state of a live imprint: found and byte-exact. Unknown leaf: not found.
        upload_kv_pattern(g, e);
        upload_state(g, 8192, 21, 22);
        capture_full(ring, toks, 4, g);
        g.sync();
        const Hash128 leaf_h = hash_after(toks, 4);
        check(ring.copy_gdn_state(leaf_h, g.st.gdn_state[g.st.working], g.compute), "copy_gdn_state: live imprint found");
        {
            auto r = download(g.st.gdn_state[g.st.working], GDN_N * sizeof(float));
            const size_t bad = compare<float>(r, GDN_N, [&](size_t i) { return pat_gdn(i, 8192); }, "copied gdn_state");
            check(bad == 0, "copy_gdn_state: bytes equal the imprint's GDN state");
        }
        Hash128 bogus{};
        bogus.hi = 0x1234567890ABCDEFULL;
        check(!ring.copy_gdn_state(bogus, g.st.gdn_state[g.st.working], g.compute), "copy_gdn_state: unknown leaf returns false");
    }
    g.destroy();
#else
    (void)device;
    std::printf("-- leaf info: [SKIP] this build has no LeafInfo\n");
#endif
}

// A full leaf whose KV chunk was evicted, re-captured by the PHOTON tail loop through
// capture_kv_only_boundary, should stay a restore point (its imprint is still live).
void test_known_issue_recapture_drops_state(int device) {
#ifdef NEFON_HAS_KV_ONLY_CAPTURE
    std::printf("-- re-capture of an evicted KV chunk under a live imprint\n");
    GpuState g;
    g.init(device, 640);
    {
        const size_t ring_bytes = 512ULL << 20;
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);
        const auto toks = make_tokens(20 * BLOCK, 17);
        capture_full(ring, toks, 1, g); // KV chunk 0 + imprint 0
        for (int b = 2; b <= 16; ++b) { // 15 more chunks: chunk 0 is evicted by b = 16
            ring.capture_kv_only_boundary(hash_after(toks, b - 1), hash_after(toks, b), b * BLOCK, g.kv, g.scratch, g.compute);
        }
        g.sync();
        check(lookup(ring, toks, BLOCK + 10) == 0, "setup: KV chunk of the 2,048 leaf evicted");
        ring.capture_kv_only_boundary(Hash128{}, hash_after(toks, 1), BLOCK, g.kv, g.scratch, g.compute); // tail loop re-capture
        g.sync();
        known_issue(lookup(ring, toks, BLOCK + 10) == BLOCK,
                    "capture_kv_only_boundary drops the live state_slot of an existing full leaf when it "
                    "re-captures an evicted KV chunk (prefix_ring_cache.cu: entry overwritten with state_slot = -1)");
    }
    g.destroy();
#else
    (void)device;
#endif
}

// ---------------------------------------------------------------------------
// 7. Multi-user saturation fixes: kv_pct=85, Pinning, 2Q LRU, Leaf Supersede,
//    per-chunk exact_mask write-back, and L3 disk spillover + restart persistence.
// ---------------------------------------------------------------------------
void test_multiuser_and_l3_spill(int device) {
    std::printf("-- multi-user 2Q/pinning/supersede, exact_mask write-back, and L3 NVMe spill\n");

    // 7a. kv_pct = 85 rebalancing check on 16 GiB virtual mapping
    {
        void* p = mmap(nullptr, 16ULL << 30, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p != MAP_FAILED) {
            PrefixRingCache ring85;
            ring85.init(p, 16ULL << 30, /*kv_pct=*/85);
            check(ring85.enabled() && ring85.num_kv_slots() >= 610 && ring85.num_state_slots() >= 38,
                  "kv_pct=85 on 16 GiB yields >=610 KV chunks (1.25M+ tok) + >=38 state slots");
            munmap(p, 16ULL << 30);
        }
    }

    GpuState g;
    g.init(device, 640);
    {
        Expected e;
        e.build(g);
        upload_kv_pattern(g, e);

        // 7b. Pinning + Leaf Supersede + per-chunk exact_mask write-back
        const size_t ring_bytes = 512ULL << 20; // 15 KV chunks, 2 state slots at default 67%
        PinnedRing mem(ring_bytes);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes);

        const auto userA = make_tokens(10 * BLOCK + 100, 101);
        const auto cron  = make_tokens(20 * BLOCK + 100, 202);

        // Capture userA block 1 (pinned system/tools prefix!) + blocks 2..4 with leaf supersede
        upload_state(g, BLOCK, 10, 20);
        ring.capture_boundary(Hash128{}, hash_after(userA, 1), BLOCK, g.st, g.kv, g.scratch, g.compute,
                              0, 0, /*pin=*/true, /*supersede_parent_state=*/false);

        std::vector<uint8_t> partial_mask(PrefixRingCache::BLOCK_IDX_BLKS, 0u);
        for (int i = 0; i < 64; ++i) partial_mask[static_cast<size_t>(i)] = 1u; // first 256 tok exact

        for (int b = 2; b <= 4; ++b) {
            upload_state(g, b * BLOCK, 100 + b, 200 + b);
            ring.capture_boundary(hash_after(userA, b - 1), hash_after(userA, b), b * BLOCK,
                                  g.st, g.kv, g.scratch, g.compute,
                                  /*comp_start=*/BLOCK, /*comp_end=*/3 * BLOCK,
                                  /*pin=*/false, /*supersede_parent_state=*/true,
                                  (b == 2) ? partial_mask.data() : nullptr);
        }
        ring.mark_leaf_exact_mask_live(hash_after(userA, 4));
        g.sync();

        // Because of leaf supersede, userA blocks 2..4 reused a single state slot while block 1 stayed pinned!
        check(ring.pinned_kv_slots() == 1 && ring.pinned_state_slots() == 1,
              "pinning: block 1 KV + state pinned");
        check(lookup(ring, userA, 5 * BLOCK) == 4 * BLOCK,
              "leaf supersede: 4-block growing session lives in 2 state slots (anchor + tail)");

        // Dirty write-back on block 2 expands its exact_mask from 64 blocks to 128 blocks
        std::vector<uint8_t> expanded_mask(PrefixRingCache::BLOCK_IDX_BLKS, 0u);
        for (int i = 64; i < 128; ++i) expanded_mask[static_cast<size_t>(i)] = 1u;
        check(ring.update_kv_chunk_exact(hash_after(userA, 2), 2 * BLOCK, g.kv, expanded_mask.data(), g.scratch, g.compute),
              "dirty KV write-back: update_kv_chunk_exact succeeds");

        // Touch userA so it graduates to protected (hits >= 1)
        Hash128 hA{};
        check(ring.lookup_longest_prefix(userA.data(), 5 * BLOCK, hA) == 4 * BLOCK,
              "userA promoted to protected via lookup");

        // Now flood ring with 18 one-shot cron KV chunks (larger than the 15-slot ring!).
        // Pinned block 1 MUST survive!
        for (int b = 1; b <= 18; ++b) {
            ring.capture_kv_only_boundary(b == 1 ? Hash128{} : hash_after(cron, b - 1),
                                          hash_after(cron, b), b * BLOCK, g.kv, g.scratch, g.compute);
        }
        g.sync();
        check(lookup(ring, userA, BLOCK + 10) == BLOCK,
              "pinning under saturation: pinned system block 1 survives 18-chunk cron flood");

        // 7c. L3 Cold Disk Spillover + bit-exact restore + restart persistence
        const std::string spill_dir = (std::filesystem::temp_directory_path() / ("test_nefon_l3_spill_" + std::to_string(getpid()))).string();
        {
            PrefixRingCache ring_l3;
            ring_l3.init(mem.p, ring_bytes);
            check(ring_l3.init_disk_spill(spill_dir, 1ULL << 30), "L3 disk spill initialized");

            // Capture userA (4 blocks) and promote to protected via lookup
            upload_kv_pattern(g, e);
            for (int b = 1; b <= 4; ++b) {
                upload_state(g, b * BLOCK, 300 + b, 400 + b);
                ring_l3.capture_boundary(b == 1 ? Hash128{} : hash_after(userA, b - 1),
                                         hash_after(userA, b), b * BLOCK, g.st, g.kv, g.scratch, g.compute,
                                         /*comp_start=*/BLOCK, /*comp_end=*/3 * BLOCK,
                                         /*pin=*/false, /*supersede_parent_state=*/true,
                                         (b == 2) ? partial_mask.data() : nullptr);
            }
            ring_l3.update_kv_chunk_exact(hash_after(userA, 2), 2 * BLOCK, g.kv, expanded_mask.data(), g.scratch, g.compute);
            ring_l3.mark_leaf_exact_mask_live(hash_after(userA, 4));
            g.sync();

            Hash128 h_before{};
            check(ring_l3.lookup_longest_prefix(userA.data(), 5 * BLOCK, h_before) == 4 * BLOCK,
                  "L3 setup: userA protected (4 blocks)");

            // Flood L2 with another protected userB (16 blocks -> completely evicts userA from 15-slot L2!)
            const auto userB = make_tokens(18 * BLOCK + 100, 303);
            for (int b = 1; b <= 16; ++b) {
                upload_state(g, b * BLOCK, 500 + b, 600 + b);
                ring_l3.capture_boundary(b == 1 ? Hash128{} : hash_after(userB, b - 1),
                                         hash_after(userB, b), b * BLOCK, g.st, g.kv, g.scratch, g.compute,
                                         0, 0, false, /*supersede_parent_state=*/true);
                Hash128 tmp{};
                ring_l3.lookup_longest_prefix(userB.data(), b * BLOCK + 10, tmp);
            }
            g.sync();
            ring_l3.flush_disk_spill();

            check(ring_l3.disk_spill().l3_spills() > 0, "L3 spill: evicted protected chunks/state written to disk");

            // Restore userA transparently through L3 -> L2 promotion and verify bit-exact KV + state + exact_mask!
            wipe(g);
            Hash128 h_after{};
            check(ring_l3.lookup_longest_prefix(userA.data(), 5 * BLOCK, h_after) == 4 * BLOCK,
                  "L3 lookup: evicted userA still found via L3 index");
            PrefixRingCache::LeafInfo info{};
            std::vector<uint8_t> out_mask;
            const int got = ring_l3.restore_prefix(h_after, g.st, g.kv, g.scratch, g.dma, g.compute, &info, &out_mask);
            check(got == 4 * BLOCK, "L3 restore: returns 8,192 tokens");
            check(ring_l3.disk_spill().l3_kv_hits() > 0, "L3 telemetry: l3_kv_hits incremented");
            check(verify_kv(g, e, 4 * BLOCK) == 0, "L3 restore: KV [0 .. 8,192) bit-exact after disk round-trip");
            check(verify_state(g, 4 * BLOCK, 304, 404) == 0, "L3 restore: recurrent state bit-exact after disk round-trip");
            check(info.kv_has_exact_mask && info.comp_start == BLOCK && info.comp_end == 3 * BLOCK,
                  "L3 restore: LeafInfo preserves kv_has_exact_mask and comp range");
            bool mask_ok = (out_mask.size() == 4 * PrefixRingCache::BLOCK_IDX_BLKS);
            for (int i = 0; mask_ok && i < 128; ++i) {
                mask_ok = (out_mask[PrefixRingCache::BLOCK_IDX_BLKS + static_cast<size_t>(i)] == 1u);
            }
            for (int i = 128; mask_ok && i < PrefixRingCache::BLOCK_IDX_BLKS; ++i) {
                mask_ok = (out_mask[PrefixRingCache::BLOCK_IDX_BLKS + static_cast<size_t>(i)] == 0u);
            }
            check(mask_ok, "L3 restore: stitched 64-byte per-chunk exact_mask matches unioned write-back bits");

            // 7d. Restart persistence: graceful shutdown spills remaining live L2 leaves to disk
            //     and releases the exclusive spill_dir lock before the restarted process remounts it.
            ring_l3.spill_all_live_to_disk();
        }
        {
            PrefixRingCache ring_restarted;
            ring_restarted.init(mem.p, ring_bytes);
            check(ring_restarted.init_disk_spill(spill_dir, 1ULL << 30), "L3 restart: remounted spill dir");
            wipe(g);
            Hash128 h_re{};
            PrefixRingCache::LeafInfo info{};
            std::vector<uint8_t> out_mask;
            check(ring_restarted.lookup_longest_prefix(userA.data(), 5 * BLOCK, h_re) == 4 * BLOCK,
                  "L3 restart: cold ring recovers evicted userA from disk headers");
            const int got2 = ring_restarted.restore_prefix(h_re, g.st, g.kv, g.scratch, g.dma, g.compute, &info, &out_mask);
            check(got2 == 4 * BLOCK && verify_kv(g, e, 4 * BLOCK) == 0 && verify_state(g, 4 * BLOCK, 304, 404) == 0,
                  "L3 restart: bit-exact KV + state restored across simulated server restart");
            ring_restarted.clear(/*clear_disk=*/true);
        }
        std::error_code ec;
        std::filesystem::remove_all(spill_dir, ec);
    }
    g.destroy();
}

// ---------------------------------------------------------------------------
// 8. Compact KVarN slot layout + pack/unpack bit-exactness
// ---------------------------------------------------------------------------
size_t align256_bytes(size_t v) { return (v + 255ULL) & ~size_t(255); }

struct KvarnRingExpect {
    int tile_bytes = 0;
    size_t main_idx_off = 0;
    size_t main_idx_bytes = 0;
    size_t non_sink = 0;
    size_t sink_off = 0;
    size_t sink_bytes = 0;
    size_t total = 0;
};

KvarnRingExpect kvarn_ring_expect(kvarn::KVarNMode mode) {
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(HDIM, 4, v_bits);
    KvarnRingExpect x;
    x.tile_bytes = L.tile_bytes;
    const size_t main_tiles = static_cast<size_t>(NL) * (BLOCK / 128) * HEADS * x.tile_bytes;
    x.main_idx_off = align256_bytes(main_tiles);
    x.main_idx_bytes = static_cast<size_t>(NL) * PrefixRingCache::BLOCK_IDX_BLKS * IDXD * sizeof(half);
    x.non_sink = align256_bytes(x.main_idx_off + x.main_idx_bytes);
    x.sink_off = align256_bytes(x.non_sink);
    x.sink_bytes = static_cast<size_t>(NL) * 2ULL * 128ULL * HEADS * HDIM * sizeof(half);
    x.total = align256_bytes(x.sink_off + x.sink_bytes);
    return x;
}

size_t expected_tail_slot_bytes(kvarn::KVarNMode mode) {
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(HDIM, 4, v_bits);
    const size_t packed_off = align256_bytes(PrefixRingCache::STATE_TOTAL_BYTES);
    const size_t main_tiles = static_cast<size_t>(NL) * 15ULL * 2ULL * static_cast<size_t>(L.tile_bytes);
    const size_t main_idx_off = align256_bytes(main_tiles);
    const size_t main_idx = static_cast<size_t>(NL) * 512ULL * 128ULL * sizeof(half);
    const size_t main_tail_off = align256_bytes(main_idx_off + main_idx);
    const size_t main_tail_k = static_cast<size_t>(NL) * 256ULL * 2ULL * 256ULL * sizeof(half);
    const size_t packed_end = align256_bytes(main_tail_off + 2ULL * main_tail_k);
    return align256_bytes(packed_off + packed_end);
}

struct SparseRing {
    void* p = nullptr;
    size_t bytes = 0;
    explicit SparseRing(size_t b) : bytes(b) {
        void* q = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (q != MAP_FAILED) p = q;
    }
    ~SparseRing() {
        if (p) munmap(p, bytes);
    }
};

struct KvarnExpected {
    std::vector<uint8_t> tiles, sink_k, sink_v, idx, tail_k, tail_v;
    void build(const GpuState& g) {
        tiles.resize(g.kvarn_tiles_bytes);
        sink_k.resize(g.kvarn_sink_bytes);
        sink_v.resize(g.kvarn_sink_bytes);
        idx.resize(g.kvarn_idx_bytes);
        tail_k.resize(g.kvarn_tail_bytes);
        tail_v.resize(g.kvarn_tail_bytes);
        for (size_t i = 0; i < tiles.size(); ++i) tiles[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
        for (size_t i = 0; i < sink_k.size(); ++i) {
            sink_k[i] = static_cast<uint8_t>((i * 73 + 5) & 0xFF);
            sink_v[i] = static_cast<uint8_t>((i * 97 + 11) & 0xFF);
        }
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint8_t>((i * 53 + 3) & 0xFF);
        for (size_t i = 0; i < tail_k.size(); ++i) {
            tail_k[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
            tail_v[i] = static_cast<uint8_t>((i * 61 + 13) & 0xFF);
        }
    }
};

void upload_kvarn_pattern(const GpuState& g, const KvarnExpected& e) {
    upload(g.kv.kvarn_tiles, e.tiles, g.compute);
    upload(g.kv.k_kvarn_sink, e.sink_k, g.compute);
    upload(g.kv.v_kvarn_sink, e.sink_v, g.compute);
    upload(g.kv.idx_pool, e.idx, g.compute);
    upload(g.kv.k_kvarn_tail, e.tail_k, g.compute);
    upload(g.kv.v_kvarn_tail, e.tail_v, g.compute);
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
}

void wipe_kvarn(GpuState& g) {
    for (int s = 0; s < 2; ++s) {
        HF_CUDA_CHECK(cudaMemset(g.st.gdn_state[s], POISON, GDN_N * sizeof(float)));
        HF_CUDA_CHECK(cudaMemset(g.st.gdn_conv[s], POISON, GDN_C * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(g.st.ple_conv[s], POISON, PLE_C * sizeof(half)));
    }
    HF_CUDA_CHECK(cudaMemset(g.kv.idx_raw, POISON, IDR_N * sizeof(half)));
    HF_CUDA_CHECK(cudaMemset(g.kv.kvarn_tiles, POISON, g.kvarn_tiles_bytes));
    HF_CUDA_CHECK(cudaMemset(g.kv.k_kvarn_sink, POISON, g.kvarn_sink_bytes));
    HF_CUDA_CHECK(cudaMemset(g.kv.v_kvarn_sink, POISON, g.kvarn_sink_bytes));
    HF_CUDA_CHECK(cudaMemset(g.kv.k_kvarn_tail, POISON, g.kvarn_tail_bytes));
    HF_CUDA_CHECK(cudaMemset(g.kv.v_kvarn_tail, POISON, g.kvarn_tail_bytes));
    HF_CUDA_CHECK(cudaMemset(g.kv.idx_pool, POISON, g.kvarn_idx_bytes));
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
    g.st.committed = 0;
    g.st.working = 1;
    g.st.ple_last_ids[0] = 0;
    g.st.ple_last_ids[1] = 0;
    g.kv.seq_len = 0;
}

size_t verify_kvarn_tiles(const GpuState& g, const KvarnExpected& e, int used_begin, int used_end) {
    const auto got = download(g.kv.kvarn_tiles, g.kvarn_tiles_bytes);
    const size_t layer_stride = static_cast<size_t>(g.kv.kvarn_num_tiles) * HEADS * g.kv.kvarn_tile_bytes;
    const size_t tile_block = static_cast<size_t>(HEADS) * g.kv.kvarn_tile_bytes;
    size_t bad = 0;
    for (int l = 0; l < NL; ++l) {
        for (int t = 0; t < g.kv.kvarn_num_tiles; ++t) {
            const bool used = (t >= used_begin && t < used_end);
            const size_t off = static_cast<size_t>(l) * layer_stride + static_cast<size_t>(t) * tile_block;
            for (size_t j = 0; j < tile_block; ++j) {
                const uint8_t want = used ? e.tiles[off + j] : POISON;
                if (got[off + j] != want) {
                    if (bad == 0) std::printf("    first tile mismatch at layer %d tile %d byte %zu\n", l, t, j);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

size_t verify_kvarn_idx(const GpuState& g, const KvarnExpected& e, int block_begin, int block_end) {
    const auto got = download(g.kv.idx_pool, g.kvarn_idx_bytes);
    const int blocks_per_layer = g.kv.num_pages * BLK_PG;
    const size_t block_bytes = static_cast<size_t>(IDXD) * sizeof(half);
    const size_t layer_stride = static_cast<size_t>(blocks_per_layer) * block_bytes;
    size_t bad = 0;
    for (int l = 0; l < NL; ++l) {
        for (int b = 0; b < blocks_per_layer; ++b) {
            const bool used = (b >= block_begin && b < block_end);
            const size_t off = static_cast<size_t>(l) * layer_stride + static_cast<size_t>(b) * block_bytes;
            for (size_t j = 0; j < block_bytes; ++j) {
                const uint8_t want = used ? e.idx[off + j] : POISON;
                if (got[off + j] != want) {
                    if (bad == 0) std::printf("    first idx_pool mismatch at layer %d block %d byte %zu\n", l, b, j);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

size_t verify_array_full(const void* dev, const std::vector<uint8_t>& exp, bool expect, const char* what) {
    const auto got = download(dev, exp.size());
    if (expect) {
        return compare<uint8_t>(got, exp.size(), [&](size_t i) { return exp[i]; }, what);
    }
    const uint8_t p = POISON;
    return compare<uint8_t>(got, exp.size(), [&](size_t) { return p; }, what);
}

size_t verify_kvarn_sink(const GpuState& g, const KvarnExpected& e, bool expect) {
    return verify_array_full(g.kv.k_kvarn_sink, e.sink_k, expect, "k_kvarn_sink") +
           verify_array_full(g.kv.v_kvarn_sink, e.sink_v, expect, "v_kvarn_sink");
}

size_t verify_kvarn_tail_ring(const GpuState& g, const KvarnExpected& e, bool expect) {
    return verify_array_full(g.kv.k_kvarn_tail, e.tail_k, expect, "k_kvarn_tail") +
           verify_array_full(g.kv.v_kvarn_tail, e.tail_v, expect, "v_kvarn_tail");
}

void test_kvarn_layout_and_pack(int device) {
    std::printf("-- compact KVarN ring layout + pack/unpack bit-exactness\n");
    {
        const size_t ring_bytes = 4ULL << 30;
        SparseRing mem(ring_bytes);
        if (!mem.p) {
            std::printf("  [skip] could not map 4 GiB of address space\n");
            ++g_known;
        } else {
            PrefixRingCache off_ring;
            off_ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::OFF);
            const int off_slots = off_ring.num_kv_slots();
            check(off_ring.enabled() && off_slots > 0, "OFF baseline ring initialized for chunk capacity comparison");
            for (kvarn::KVarNMode mode : {kvarn::KVarNMode::K4V2, kvarn::KVarNMode::K4V4}) {
                PrefixRingCache ring;
                ring.init(mem.p, ring_bytes, 67, mode);
                const KvarnRingExpect le = kvarn_ring_expect(mode);
                const bool v2 = (mode == kvarn::KVarNMode::K4V2);
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%s kv_chunk_bytes matches exact compact slot (%zu B)",
                              kvarn::kvarn_mode_name(mode), le.total);
                check(ring.enabled() && ring.kv_chunk_bytes() == le.total, buf);
                if (v2) {
                    check(le.tile_bytes == 26880 && le.non_sink == 9912320ULL && le.total == 12533760ULL,
                          "K4V2 compact layout constants (26,880 B tile, 9,912,320 B non-sink, 12,533,760 B slot)");
                } else {
                    check(le.tile_bytes == 35072 && le.non_sink == 12533760ULL && le.total == 15155200ULL,
                          "K4V4 compact layout constants (35,072 B tile, 12,533,760 B non-sink, 15,155,200 B slot)");
                }
                std::snprintf(buf, sizeof(buf), "%s ring holds more KV chunks than OFF on the same 4 GiB budget (%d > %d)",
                              kvarn::kvarn_mode_name(mode), ring.num_kv_slots(), off_slots);
                check(ring.num_kv_slots() > off_slots, buf);
                const size_t tail_expected = expected_tail_slot_bytes(mode);
                if (v2) {
                    check(tail_expected == 79164416ULL, "K4V2 tail slot layout excludes unused MTP space (79,164,416 B)");
                } else {
                    check(tail_expected == 81622016ULL, "K4V4 tail slot layout excludes unused MTP space (81,622,016 B)");
                }
                std::snprintf(buf, sizeof(buf), "%s reserves 12 main-only tail slots", kvarn::kvarn_mode_name(mode));
                check(ring.tail_slots() == PrefixRingCache::MAX_TAIL_SLOTS && ring.tail_slot_bytes() == tail_expected, buf);
            }
        }
    }

    for (kvarn::KVarNMode mode : {kvarn::KVarNMode::K4V2, kvarn::KVarNMode::K4V4}) {
        GpuState g;
        g.init_kvarn(device, 16, mode);
        KvarnExpected e;
        e.build(g);
        upload_kvarn_pattern(g, e);
        const KvarnRingExpect le = kvarn_ring_expect(mode);
        uint8_t* stage0 = static_cast<uint8_t*>(g.scratch);
        uint8_t* stage1 = stage0 + (32ULL << 20);
        const bool v2 = (mode == kvarn::KVarNMode::K4V2);

        // Chunk 0: packed slot includes the main tiles, idx pool, and the rotated K/V sink tail.
        HF_CUDA_CHECK(cudaMemset(stage0, 0xAA, le.total));
        kv_chunk_pack(g.kv, 0, stage0, g.compute);
        g.sync();
        const auto packed0 = download(stage0, le.total);
        size_t sink_bad = 0;
        for (size_t i = 0; i < e.sink_k.size(); ++i) {
            if (packed0[le.sink_off + i] != e.sink_k[i]) ++sink_bad;
            if (packed0[le.sink_off + e.sink_k.size() + i] != e.sink_v[i]) ++sink_bad;
        }
        check(sink_bad == 0, v2 ? "K4V2 chunk 0 pack includes sink K/V at slot tail"
                                : "K4V4 chunk 0 pack includes sink K/V at slot tail");

        wipe_kvarn(g);
        kv_chunk_unpack(g.kv, 0, stage0, g.compute);
        g.sync();
        check(verify_kvarn_tiles(g, e, 0, 16) == 0,
              v2 ? "K4V2 chunk 0 pack/unpack round-trips tiles bit-exact"
                 : "K4V4 chunk 0 pack/unpack round-trips tiles bit-exact");
        check(verify_kvarn_idx(g, e, 0, 512) == 0,
              v2 ? "K4V2 chunk 0 pack/unpack round-trips idx_pool bit-exact"
                 : "K4V4 chunk 0 pack/unpack round-trips idx_pool bit-exact");
        check(verify_kvarn_sink(g, e, true) == 0,
              v2 ? "K4V2 chunk 0 pack/unpack round-trips sink bit-exact"
                 : "K4V4 chunk 0 pack/unpack round-trips sink bit-exact");
        check(verify_kvarn_tail_ring(g, e, false) == 0,
              v2 ? "K4V2 chunk 0 pack/unpack leaves 256-slot tail ring untouched"
                 : "K4V4 chunk 0 pack/unpack leaves 256-slot tail ring untouched");

        // Chunk 1: only `non_sink` bytes are copied; bytes past that offset are poison.
        upload_kvarn_pattern(g, e);
        HF_CUDA_CHECK(cudaMemset(stage1, 0x55, le.total));
        kv_chunk_pack(g.kv, 2048, stage1, g.compute);
        g.sync();
        HF_CUDA_CHECK(cudaMemset(stage0, 0xCC, le.total));
        HF_CUDA_CHECK(cudaMemcpyAsync(stage0, stage1, le.non_sink, cudaMemcpyDeviceToDevice, g.compute));
        wipe_kvarn(g);
        kv_chunk_unpack(g.kv, 2048, stage0, g.compute);
        g.sync();
        check(verify_kvarn_tiles(g, e, 16, 32) == 0,
              v2 ? "K4V2 chunk 1 non_sink round-trip restores tiles 16..31 bit-exact"
                 : "K4V4 chunk 1 non_sink round-trip restores tiles 16..31 bit-exact");
        check(verify_kvarn_idx(g, e, 512, 1024) == 0,
              v2 ? "K4V2 chunk 1 non_sink round-trip restores idx blocks 512..1023 bit-exact"
                 : "K4V4 chunk 1 non_sink round-trip restores idx blocks 512..1023 bit-exact");
        check(verify_kvarn_sink(g, e, false) == 0,
              v2 ? "K4V2 chunk 1 non_sink round-trip does not touch sink"
                 : "K4V4 chunk 1 non_sink round-trip does not touch sink");
        check(verify_kvarn_tail_ring(g, e, false) == 0,
              v2 ? "K4V2 chunk 1 non_sink round-trip leaves tail ring untouched"
                 : "K4V4 chunk 1 non_sink round-trip leaves tail ring untouched");
        g.destroy();
    }
}

// ---------------------------------------------------------------------------
// 9. KVarN disk spill: layout-tag remap (32u|mode -> 3/4) and cold reload
// ---------------------------------------------------------------------------
bool check_spill_header_layout(const std::string& spill_dir, const char* subdir,
                               size_t flags_off, uint32_t expected_layout, bool& saw_file) {
    saw_file = false;
    bool ok = true;
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::path(spill_dir) / subdir;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() >= 4 && p.compare(p.size() - 4, 4, ".tmp") == 0) continue;
        std::FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) { ok = false; continue; }
        uint8_t hdr[64] = {};
        const size_t n = std::fread(hdr, 1, flags_off + 4, f);
        std::fclose(f);
        if (n < flags_off + 4) { ok = false; continue; }
        const uint32_t flags = static_cast<uint32_t>(hdr[flags_off]) |
                               (static_cast<uint32_t>(hdr[flags_off + 1]) << 8) |
                               (static_cast<uint32_t>(hdr[flags_off + 2]) << 16) |
                               (static_cast<uint32_t>(hdr[flags_off + 3]) << 24);
        if (((flags >> 1) & 0x7u) != expected_layout) ok = false;
        saw_file = true;
    }
    return ok && saw_file;
}

void test_kvarn_disk_spill_roundtrip(int device) {
    std::printf("-- compact KVarN disk spill tag remap + reload round-trip\n");
    for (kvarn::KVarNMode mode : {kvarn::KVarNMode::K4V2, kvarn::KVarNMode::K4V4}) {
        const bool v2 = (mode == kvarn::KVarNMode::K4V2);
        GpuState g;
        g.init_kvarn(device, 16, mode);
        KvarnExpected e;
        e.build(g);
        upload_kvarn_pattern(g, e);
        const size_t ring_bytes = 512ULL << 20;
        PinnedRing mem(ring_bytes);
        const std::string spill_dir =
            (std::filesystem::temp_directory_path() /
             ("test_nefon_kvarn_spill_" + std::to_string(getpid()) + "_" +
              std::to_string(static_cast<int>(mode)))).string();
        std::error_code ec;
        std::filesystem::remove_all(spill_dir, ec);
        const uint32_t engine_tag = (v2 ? 1u : 2u) | 32u;
        const uint32_t expected_layout = v2 ? 3u : 4u;
        const auto toks = make_tokens(3 * BLOCK, v2 ? 41 : 42);
        {
            PrefixRingCache ring;
            ring.init(mem.p, ring_bytes, 67, mode);
            check(ring.enabled() && ring.kv_chunk_bytes() == kvarn_ring_expect(mode).total,
                  v2 ? "K4V2 spill ring initialized with compact chunk layout"
                     : "K4V4 spill ring initialized with compact chunk layout");
            check(ring.init_disk_spill(spill_dir, 256ULL << 20, engine_tag),
                  v2 ? "K4V2 init_disk_spill accepts engine tag 32u|1u"
                     : "K4V4 init_disk_spill accepts engine tag 32u|2u");
            upload_state(g, BLOCK, 101, 102);
            g.kv.seq_len = BLOCK;
            ring.capture_boundary(Hash128{}, hash_after(toks, 1), BLOCK, g.st, g.kv, g.scratch, g.compute);
            upload_state(g, 2 * BLOCK, 201, 202);
            g.kv.seq_len = 2 * BLOCK;
            ring.capture_boundary(hash_after(toks, 1), hash_after(toks, 2), 2 * BLOCK,
                                  g.st, g.kv, g.scratch, g.compute);
            g.sync();
            Hash128 hhit{};
            check(ring.lookup_longest_prefix(toks.data(), 3 * BLOCK, hhit) == 2 * BLOCK,
                  v2 ? "K4V2 spill setup: 4,096-token chain captured" : "K4V4 spill setup: 4,096-token chain captured");
            ring.spill_all_live_to_disk();
            ring.flush_disk_spill();
            check(ring.disk_spill().num_kv_entries() >= 2 && ring.disk_spill().num_state_entries() >= 1 &&
                  ring.disk_spill().l3_spills() > 0,
                  v2 ? "K4V2 spill: both compact KV chunks + leaf state written to temp dir"
                     : "K4V4 spill: both compact KV chunks + leaf state written to temp dir");
        }
        bool saw_kv = false, saw_st = false;
        const bool kv_tag_ok = check_spill_header_layout(spill_dir, "kv", 44, expected_layout, saw_kv);
        const bool st_tag_ok = check_spill_header_layout(spill_dir, "st", 56, expected_layout, saw_st);
        check(saw_kv && kv_tag_ok,
              v2 ? "K4V2 spill KV header layout tag remapped 32u|1u -> 3u"
                 : "K4V4 spill KV header layout tag remapped 32u|2u -> 4u");
        check(saw_st && st_tag_ok,
              v2 ? "K4V2 spill state header layout tag remapped 32u|1u -> 3u"
                 : "K4V4 spill state header layout tag remapped 32u|2u -> 4u");

        wipe_kvarn(g);
        {
            PrefixRingCache ring2;
            ring2.init(mem.p, ring_bytes, 67, mode);
            check(ring2.init_disk_spill(spill_dir, 256ULL << 20, engine_tag),
                  v2 ? "K4V2 cold ring remounts temp spill dir" : "K4V4 cold ring remounts temp spill dir");
            Hash128 hd{};
            check(ring2.lookup_longest_prefix(toks.data(), 3 * BLOCK, hd) == 2 * BLOCK &&
                  same_hash(hd, hash_after(toks, 2)),
                  v2 ? "K4V2 cold ring resolves spilled chain from headers"
                     : "K4V4 cold ring resolves spilled chain from headers");
            PrefixRingCache::LeafInfo info{};
            const int got = ring2.restore_prefix(hd, g.st, g.kv, g.scratch, g.dma, g.compute, &info);
            g.sync();
            check(got == 2 * BLOCK, v2 ? "K4V2 disk restore returns 4,096 tokens" : "K4V4 disk restore returns 4,096 tokens");
            check(ring2.disk_spill().l3_kv_hits() > 0,
                  v2 ? "K4V2 round-trip read compact KV chunks from disk" : "K4V4 round-trip read compact KV chunks from disk");
            check(verify_kvarn_tiles(g, e, 0, 32) == 0,
                  v2 ? "K4V2 disk reload restores all KVarN tiles bit-exact"
                     : "K4V4 disk reload restores all KVarN tiles bit-exact");
            check(verify_kvarn_idx(g, e, 0, 1024) == 0,
                  v2 ? "K4V2 disk reload restores full idx_pool bit-exact"
                     : "K4V4 disk reload restores full idx_pool bit-exact");
            check(verify_kvarn_sink(g, e, true) == 0,
                  v2 ? "K4V2 disk reload restores sink bit-exact" : "K4V4 disk reload restores sink bit-exact");
            check(verify_kvarn_tail_ring(g, e, false) == 0,
                  v2 ? "K4V2 disk reload leaves tail ring untouched" : "K4V4 disk reload leaves tail ring untouched");
            check(verify_state(g, 2 * BLOCK, 201, 202) == 0,
                  v2 ? "K4V2 disk reload restores recurrent state bit-exact"
                     : "K4V4 disk reload restores recurrent state bit-exact");
            ring2.clear(true);
        }
        std::filesystem::remove_all(spill_dir, ec);
        g.destroy();
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-copy VRAM shared-prefix skip telemetry
// ---------------------------------------------------------------------------
void test_zero_copy_vram_skip(int device) {
    std::printf("-- zero-copy VRAM shared-prefix skip\n");
    GpuState g;
    g.init(device, 256);
    Expected e;
    e.build(g);
    upload_kv_pattern(g, e);
    const size_t ring_bytes = 512ULL << 20;
    PinnedRing mem(ring_bytes);
    PrefixRingCache ring;
    ring.init(mem.p, ring_bytes);
    const auto toks = make_tokens(3 * BLOCK + 100, 301);
    auto branch = toks;
    for (int i = 2 * BLOCK; i < static_cast<int>(branch.size()); ++i) {
        branch[static_cast<size_t>(i)] = (branch[static_cast<size_t>(i)] + 1) % 200000;
    }
    upload_state(g, BLOCK, 11, 12);
    capture_full(ring, toks, 1, g);
    upload_state(g, 2 * BLOCK, 21, 22);
    capture_full(ring, toks, 2, g);
    upload_state(g, 3 * BLOCK, 31, 32);
    capture_full(ring, toks, 3, g);
    upload_state(g, 3 * BLOCK, 41, 42);
    capture_full(ring, branch, 3, g);
    g.sync();
    const Hash128 hC = hash_after(toks, 3);
    const Hash128 hD = hash_after(branch, 3);

    wipe(g);
    const int got_c0 = ring.restore_prefix(hC, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got_c0 == 3 * BLOCK && ring.last_restore_skipped_chunks() == 0 &&
          ring.last_restore_copied_chunks() == 3,
          "first restore of 3-chunk leaf copies all 3 chunks");

    const int got_c1 = ring.restore_prefix(hC, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got_c1 == 3 * BLOCK && ring.last_restore_skipped_chunks() == 3 &&
          ring.last_restore_copied_chunks() == 0,
          "repeated restore of same prefix skips all 3 VRAM chunks (0 copied)");

    const int got_d = ring.restore_prefix(hD, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got_d == 3 * BLOCK && ring.last_restore_skipped_chunks() == 2 &&
          ring.last_restore_copied_chunks() == 1,
          "partial shared prefix skips 2 shared chunks and copies only the divergent chunk");

    ring.invalidate_vram_tracking(0);
    const int got_d2 = ring.restore_prefix(hD, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got_d2 == 3 * BLOCK && ring.last_restore_skipped_chunks() == 0 &&
          ring.last_restore_copied_chunks() == 3,
          "invalidate_vram_tracking(0) forces a full 3-chunk copy");
    check(verify_kv(g, e, 3 * BLOCK) == 0 && verify_state(g, 3 * BLOCK, 41, 42) == 0,
          "zero-copy/invalidate restore leaves bit-exact KV + state for the leaf");
    g.destroy();
}

// ---------------------------------------------------------------------------
// 11. Sub-block KVarN tail snapshots: bit-exact restore, LRU eviction, rejection
// ---------------------------------------------------------------------------
void test_tail_snapshots(int device) {
    std::printf("-- sub-block KVarN tail snapshots\n");
    const size_t ring_bytes = 2ULL << 30;
    SparseRing mem(ring_bytes);
    if (!mem.p) {
        std::printf("  [skip] could not map 2 GiB of address space\n");
        ++g_known;
        return;
    }
    GpuState g;
    g.init_kvarn(device, 16, kvarn::KVarNMode::K4V2);
    KvarnExpected e;
    e.build(g);
    const int full_len = BLOCK + 300;

    // 11a. Capture -> lookup -> restore bit-exactness across partial tiles, idx_pool,
    //      256-slot tail ring, and recurrent state.
    {
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::K4V2);
        check(ring.enabled() && ring.tail_slots() == PrefixRingCache::MAX_TAIL_SLOTS &&
              ring.tail_slot_bytes() == expected_tail_slot_bytes(kvarn::KVarNMode::K4V2),
              "2 GiB K4V2 ring allocates 12 main-only tail slots");
        auto toks = make_tokens(full_len + 16, 501);
        const Hash128 h1 = hash_after(toks, 1);
        upload_kvarn_pattern(g, e);
        upload_state(g, BLOCK, 11, 22);
        g.kv.seq_len = BLOCK;
        ring.capture_boundary(Hash128{}, h1, BLOCK, g.st, g.kv, g.scratch, g.compute);
        upload_state(g, full_len, 555, 666);
        g.kv.seq_len = full_len;
        ring.capture_tail(h1, BLOCK, full_len, toks.data() + BLOCK, g.st, g.kv, g.scratch, g.compute);
        g.sync();
        check(ring.tail_captures() == 1, "tail capture telemetry increments");
        wipe_kvarn(g);
        Hash128 hit{};
        PrefixRingCache::TailMatch tm{};
        const int found = ring.lookup_longest_prefix(toks.data(), full_len + 16, hit, &tm);
        check(found == full_len, "lookup returns aligned + 300 token tail length");
        check(tm.slot >= 0 && tm.aligned_len == BLOCK && tm.full_len == full_len &&
              same_hash(tm.base_hash, h1) && same_hash(hit, h1),
              "lookup returns TailMatch for the partial snapshot");
        const int base_got = ring.restore_prefix(tm.base_hash, g.st, g.kv, g.scratch, g.dma, g.compute,
                                                 nullptr, nullptr, /*skip_state_copy=*/true);
        g.sync();
        check(base_got == BLOCK, "base 2,048-token chunk restored before tail");
        const uint64_t tail_hits_before = ring.tail_hits();
        const bool tail_ok = ring.restore_tail(tm, g.st, g.kv, g.scratch, g.compute);
        g.sync();
        check(tail_ok && ring.tail_hits() == tail_hits_before + 1,
              "restore_tail succeeds and increments tail_hits");
        check(g.kv.seq_len == full_len, "restore_tail sets kv.seq_len to aligned + 300");
        check(verify_kvarn_tiles(g, e, 0, 18) == 0,
              "partial tiles [16..17] plus base tiles [0..15] restored bit-exact; later tiles untouched");
        check(verify_kvarn_idx(g, e, 0, 587) == 0,
              "idx_pool blocks [0..586] restored bit-exact; later blocks untouched");
        check(verify_kvarn_sink(g, e, true) == 0, "base sink K/V restored bit-exact");
        check(verify_kvarn_tail_ring(g, e, true) == 0, "256-slot k_kvarn_tail/v_kvarn_tail ring restored bit-exact");
        check(verify_state(g, full_len, 555, 666) == 0,
              "recurrent state + idx_raw + ple_last_ids restored bit-exact at full_len");
    }

    // 11b. LRU eviction: > MAX_TAIL_SLOTS distinct tails evicts the oldest cleanly.
    {
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::K4V2);
        auto base_toks = make_tokens(full_len + 16, 601);
        const Hash128 h1 = hash_after(base_toks, 1);
        upload_kvarn_pattern(g, e);
        upload_state(g, BLOCK, 30, 40);
        g.kv.seq_len = BLOCK;
        ring.capture_boundary(Hash128{}, h1, BLOCK, g.st, g.kv, g.scratch, g.compute);
        const int n_tail = PrefixRingCache::MAX_TAIL_SLOTS + 1;
        std::vector<std::vector<int64_t>> tails;
        tails.reserve(static_cast<size_t>(n_tail));
        for (int i = 0; i < n_tail; ++i) {
            std::vector<int64_t> t = base_toks;
            for (int j = 0; j < 300; ++j) {
                t[static_cast<size_t>(BLOCK + j)] =
                    (t[static_cast<size_t>(BLOCK + j)] + 17 * (i + 1) + j + 1) % 200000;
            }
            tails.push_back(std::move(t));
            g.kv.seq_len = full_len;
            g.st.ple_last_ids[0] = 1000 + i;
            g.st.ple_last_ids[1] = 2000 + i;
            ring.capture_tail(h1, BLOCK, full_len, tails.back().data() + BLOCK,
                              g.st, g.kv, g.scratch, g.compute);
        }
        g.sync();
        check(ring.tail_slots() == PrefixRingCache::MAX_TAIL_SLOTS &&
              ring.tail_captures() == static_cast<uint64_t>(n_tail),
              "capturing 13 distinct tails fills 12 tail slots (oldest evicted)");
        Hash128 hit0{};
        PrefixRingCache::TailMatch tm0{};
        const int found0 = ring.lookup_longest_prefix(tails[0].data(), full_len + 16, hit0, &tm0);
        check(found0 == BLOCK && tm0.slot == -1,
              "evicted oldest tail no longer matches (falls back to 2,048-token base)");
        bool retained = true;
        PrefixRingCache::TailMatch tml{};
        for (int i = 1; i < n_tail && retained; ++i) {
            Hash128 hi{};
            PrefixRingCache::TailMatch tmi{};
            const int fi = ring.lookup_longest_prefix(tails[static_cast<size_t>(i)].data(),
                                                      full_len + 16, hi, &tmi);
            retained = (fi == full_len && tmi.slot >= 0);
            if (i == n_tail - 1) tml = tmi;
        }
        check(retained, "all 12 newer tails remain restorable after LRU eviction");
        const bool tail12_ok = ring.restore_tail(tml, g.st, g.kv, g.scratch, g.compute);
        g.sync();
        check(tail12_ok && g.st.ple_last_ids[0] == 1000 + (n_tail - 1) &&
              g.st.ple_last_ids[1] == 2000 + (n_tail - 1),
              "latest tail overwrote oldest slot cleanly (metadata + state consistent)");
    }

    // 11c. Safe rejection when the base KV chunk is missing from the ring.
    {
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::K4V2);
        auto toks = make_tokens(full_len + 16, 701);
        Hash128 missing_base{};
        missing_base.hi = 0x1234000000000000ULL;
        missing_base.lo = 0x5678000000000000ULL;
        upload_kvarn_pattern(g, e);
        upload_state(g, full_len, 77, 88);
        g.kv.seq_len = full_len;
        ring.capture_tail(missing_base, BLOCK, full_len, toks.data() + BLOCK,
                          g.st, g.kv, g.scratch, g.compute);
        g.sync();
        Hash128 hit{};
        PrefixRingCache::TailMatch tm{};
        const int found = ring.lookup_longest_prefix(toks.data(), full_len + 16, hit, &tm);
        check(found == 0 && tm.slot == -1,
              "missing base KV chunk yields no tail hit in lookup");
        PrefixRingCache::TailMatch forged{};
        forged.slot = 0;
        forged.aligned_len = BLOCK;
        forged.full_len = full_len;
        forged.base_hash = missing_base;
        forged.tail_hash = blake3_128_chain(missing_base, toks.data() + BLOCK, full_len - BLOCK);
        const uint64_t hits_before = ring.tail_hits();
        check(!ring.restore_tail(forged, g.st, g.kv, g.scratch, g.compute) &&
              ring.tail_hits() == hits_before,
              "restore_tail rejects a tail whose base KV chunk is missing");
    }

    // 11d. Safe rejection after the base KV chunk is evicted from the ring.
    {
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::K4V2);
        auto toks = make_tokens(full_len + 16, 801);
        const Hash128 h1 = hash_after(toks, 1);
        upload_kvarn_pattern(g, e);
        upload_state(g, BLOCK, 31, 41);
        g.kv.seq_len = BLOCK;
        ring.capture_boundary(Hash128{}, h1, BLOCK, g.st, g.kv, g.scratch, g.compute);
        upload_state(g, full_len, 777, 888);
        g.kv.seq_len = full_len;
        ring.capture_tail(h1, BLOCK, full_len, toks.data() + BLOCK, g.st, g.kv, g.scratch, g.compute);
        g.sync();
        PrefixRingCache::TailMatch saved{};
        saved.slot = 0;
        saved.aligned_len = BLOCK;
        saved.full_len = full_len;
        saved.base_hash = h1;
        saved.tail_hash = blake3_128_chain(h1, toks.data() + BLOCK, full_len - BLOCK);
        const int kv_slots = ring.num_kv_slots();
        for (int i = 0; i < kv_slots; ++i) {
            Hash128 flood{};
            flood.hi = 0xABCDEF0000000000ULL + static_cast<uint64_t>(i);
            flood.lo = 0x1111ULL + static_cast<uint64_t>(i) * 7ULL;
            ring.capture_kv_only_boundary(Hash128{}, flood, 2 * BLOCK, g.kv, g.scratch, g.compute);
        }
        g.sync();
        Hash128 hit{};
        PrefixRingCache::TailMatch tm{};
        const int found = ring.lookup_longest_prefix(toks.data(), full_len + 16, hit, &tm);
        check(ring.live_kv_slots() == kv_slots && found == 0 && tm.slot == -1,
              "evicted base KV chunk yields no tail hit in lookup");
        const uint64_t hits_before = ring.tail_hits();
        check(!ring.restore_tail(saved, g.st, g.kv, g.scratch, g.compute) &&
              ring.tail_hits() == hits_before,
              "restore_tail rejects a tail whose base KV chunk was evicted");
    }

    g.destroy();
}

// ---------------------------------------------------------------------------
// 12. DMA path parity: batched single-stream vs double-buffered async restore
// ---------------------------------------------------------------------------
struct RestoreSnapshot {
    std::vector<uint8_t> k, v, ks, vs, idx, idx_raw, gdn, hc, hp;
    int64_t ple0 = 0, ple1 = 0;
    bool operator==(const RestoreSnapshot& o) const {
        return k == o.k && v == o.v && ks == o.ks && vs == o.vs && idx == o.idx &&
               idx_raw == o.idx_raw && gdn == o.gdn && hc == o.hc && hp == o.hp &&
               ple0 == o.ple0 && ple1 == o.ple1;
    }
};

RestoreSnapshot take_restore_snapshot(GpuState& g) {
    RestoreSnapshot s;
    s.k = download(g.kv.k_int8, g.kv_elems);
    s.v = download(g.kv.v_int8, g.kv_elems);
    s.ks = download(g.kv.k_scale, g.sc_elems * sizeof(half));
    s.vs = download(g.kv.v_scale, g.sc_elems * sizeof(half));
    s.idx = download(g.kv.idx_pool, g.idx_elems * sizeof(half));
    s.idx_raw = download(g.kv.idx_raw, IDR_N * sizeof(half));
    s.gdn = download(g.st.gdn_state[g.st.committed], GDN_N * sizeof(float));
    s.hc = download(g.st.gdn_conv[g.st.committed], GDN_C * sizeof(half));
    s.hp = download(g.st.ple_conv[g.st.committed], PLE_C * sizeof(half));
    s.ple0 = g.st.ple_last_ids[0];
    s.ple1 = g.st.ple_last_ids[1];
    return s;
}

void test_dma_path_parity(int device) {
    std::printf("-- single-stream batched vs double-buffered async restore parity\n");
    GpuState g;
    g.init(device, 224);
    if (g.kv.max_tokens < 3 * BLOCK) {
        std::printf("  [skip] GPU arena holds only %d tokens, need %d for 3-chunk DMA test\n",
                    g.kv.max_tokens, 3 * BLOCK);
        ++g_known;
        g.destroy();
        return;
    }
    Expected e;
    e.build(g);
    upload_kv_pattern(g, e);
    const size_t ring_bytes = 512ULL << 20;
    PinnedRing mem(ring_bytes);
    PrefixRingCache ring;
    ring.init(mem.p, ring_bytes);
    const auto toks = make_tokens(3 * BLOCK + 50, 901);
    upload_state(g, BLOCK, 111, 112);
    capture_full(ring, toks, 1, g);
    upload_state(g, 2 * BLOCK, 221, 222);
    capture_full(ring, toks, 2, g);
    upload_state(g, 3 * BLOCK, 555, 666);
    capture_full(ring, toks, 3, g);
    g.sync();
    const Hash128 target = hash_after(toks, 3);

    ring.set_async_dma_mode_for_test(0);
    wipe(g);
    const int got0 = ring.restore_prefix(target, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got0 == 3 * BLOCK && ring.last_restore_copied_chunks() == 3 &&
          ring.last_restore_skipped_chunks() == 0,
          "NEFON_PREFIX_ASYNC_DMA=0 path copies all 3 chunks in batched single-stream mode");
    check(verify_kv(g, e, 3 * BLOCK) == 0 && verify_state(g, 3 * BLOCK, 555, 666) == 0,
          "batched single-stream restore is bit-exact");
    const RestoreSnapshot snap0 = take_restore_snapshot(g);

    ring.set_async_dma_mode_for_test(1);
    wipe(g);
    const int got1 = ring.restore_prefix(target, g.st, g.kv, g.scratch, g.dma, g.compute);
    g.sync();
    check(got1 == 3 * BLOCK && ring.last_restore_copied_chunks() == 3 &&
          ring.last_restore_skipped_chunks() == 0,
          "NEFON_PREFIX_ASYNC_DMA=1 path copies all 3 chunks in double-buffered async mode");
    check(verify_kv(g, e, 3 * BLOCK) == 0 && verify_state(g, 3 * BLOCK, 555, 666) == 0,
          "double-buffered async restore is bit-exact");
    const RestoreSnapshot snap1 = take_restore_snapshot(g);
    check(snap0 == snap1,
          "single-stream batched and double-buffered async restore outputs match bit-for-bit");
    ring.set_async_dma_mode_for_test(-1);
    g.destroy();
}

} // namespace

int main(int argc, char** argv) {
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    }
    std::printf("== prefix ring cache (device %d) ==\n", device);

    test_init_partition();
    test_round_trip(device);
    test_kv_only_chain(device);
    test_eviction(device);
    test_leaf_info(device);
    test_known_issue_recapture_drops_state(device);
    test_multiuser_and_l3_spill(device);
    test_kvarn_layout_and_pack(device);
    test_kvarn_disk_spill_roundtrip(device);
    test_zero_copy_vram_skip(device);
    test_tail_snapshots(device);
    test_dma_path_parity(device);

    std::printf("== prefix ring cache: %d passed, %d failed, %d known issue(s) ==\n", g_pass, g_fail, g_known);
    return g_fail == 0 ? 0 : 1;
}
