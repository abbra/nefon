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

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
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
    void destroy() {
        if (compute) cudaStreamDestroy(compute);
        if (dma) cudaStreamDestroy(dma);
        if (scratch) cudaFree(scratch);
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
        std::vector<int> too_many(100);
        for (int i = 0; i < 100; ++i) too_many[static_cast<size_t>(i)] = i;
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

    std::printf("== prefix ring cache: %d passed, %d failed, %d known issue(s) ==\n", g_pass, g_fail, g_known);
    return g_fail == 0 ? 0 : 1;
}
