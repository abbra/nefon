// test_moe_cache_prefill_borrow.cu — Task 7 of the In-Graph MoE Cache plan.
//
// Selective prefill streaming with borrowed VRAM (M > 32).
//
//   * Warm a decode cache until all N_slots are resident, recording which
//     (layer, expert) keys live in the head [0, N-borrow) vs the tail.
//   * begin_prefill_borrow(borrow) reserves the tail as streaming banks:
//       (a) head keys [0, N-borrow) stay resident in d_map,
//       (b) tail keys [N-borrow, N) are invalidated (d_map == -1).
//   * stream_prefill_layer over 28 unique experts: head hits execute in-place
//     (0 H2D), cold experts stream bit-exact through the 2 ping-pong banks.
//   * end_prefill_borrow() returns the tail to the free/class-0 LRU; 30 decode
//     steps then use the full capacity with zero slot corruption / leaks.
//
// Sized for < 24 MiB total VRAM so it runs alongside a live :8082 server.

#include "in_graph_moe_cache.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("  FAIL: %s\n", (msg));                           \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Synthetic-MoE dimensions (plan: L=4, E=32, N_slots=24, borrow=8 = 2 banks x 4).
constexpr int L      = 4;
constexpr int E      = 32;
constexpr int TOPK   = 4;
constexpr int SLOTS  = 24;
constexpr int BORROW = 8;   // 2 ping-pong banks x 4 slots

// Simple deterministic byte-blob expert weights: gate/up/down each BLOB bytes.
constexpr size_t BLOB = 1024;

size_t gate_stride() { return hf::align_up(BLOB, 256); }

// Fill one expert's per-kind host tensor with a deterministic byte pattern that
// depends on (layer, expert, kind) so bit-exact streaming is verifiable.
void fill_kind(uint8_t* p, size_t bytes, int layer, int expert, hf::MoeTensorKind k) {
    const uint32_t seed = static_cast<uint32_t>(layer) * 131u +
                          static_cast<uint32_t>(expert) * 17u +
                          static_cast<uint32_t>(static_cast<int>(k)) * 7u + 1u;
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < bytes; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;  // xorshift32
        p[i] = static_cast<uint8_t>(x & 0xFF);
    }
}

void populate_store(hf::MappedHostExpertStore& store) {
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) {
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Gate), BLOB, l, e, hf::MoeTensorKind::Gate);
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Up),   BLOB, l, e, hf::MoeTensorKind::Up);
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Down), BLOB, l, e, hf::MoeTensorKind::Down);
        }
}

// ---------------------------------------------------------------------------
// Fixture: store + cache + VRAM bank + routing inputs.
// ---------------------------------------------------------------------------
struct Fixture {
    hf::MappedHostExpertStore store;
    hf::InGraphMoeCache cache;
    uint8_t* d_bank = nullptr;
    size_t   bank_bytes = 0;
    int32_t* d_topk_ids = nullptr;  // [M*TOPK]
    float*   d_topk_w   = nullptr;  // [M*TOPK]
    cudaStream_t compute = nullptr;

    void setup() {
        hf::MappedExpertLayout lay =
            hf::MappedExpertLayout::make(L, E, BLOB, BLOB, BLOB);
        if (!store.init(0, lay)) { std::printf("  FAIL: store.init\n"); ++g_failures; }
        populate_store(store);

        bank_bytes = static_cast<size_t>(SLOTS) *
                     (gate_stride() + gate_stride() + gate_stride());
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bank), bank_bytes));

        hf::MoeCacheConfig cfg;
        cfg.num_layers = L;
        cfg.num_experts = E;
        cfg.num_slots = SLOTS;
        cfg.fill_ctas = 4;
        cfg.crf_halflife = 256.0f;
        cfg.enable_split_join = true;
        cache.init(cfg, store, d_bank, bank_bytes, 0);

        CUDA_OK(cudaStreamCreate(&compute));
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_topk_ids), sizeof(int32_t) * 64 * TOPK));
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_topk_w), sizeof(float) * 64 * TOPK));
    }

    void teardown() {
        if (compute) cudaStreamDestroy(compute);
        if (d_topk_ids) cudaFree(d_topk_ids);
        if (d_topk_w) cudaFree(d_topk_w);
        if (d_bank) cudaFree(d_bank);
        cache.release();
        store.release();
    }

    // Set routing for one step: M tokens, each routed to TOPK experts starting
    // at `base` (wrapping within [0, E)).
    void set_routing(int M, int base) {
        std::vector<int32_t> ids(static_cast<size_t>(M) * TOPK);
        std::vector<float>   wt(static_cast<size_t>(M) * TOPK);
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < TOPK; ++k) {
                const int e = (base + t * TOPK + k) % E;
                ids[static_cast<size_t>(t) * TOPK + k] = e;
                wt[static_cast<size_t>(t) * TOPK + k] = 1.0f / TOPK;
            }
        CUDA_OK(cudaMemcpy(d_topk_ids, ids.data(), sizeof(int32_t) * ids.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_topk_w, wt.data(), sizeof(float) * wt.size(), cudaMemcpyHostToDevice));
    }

    // Snapshot d_map for one layer into h_map (size E). Returns device d_map ptr.
    void snapshot_layer_map(int layer, std::vector<int32_t>& h_map) {
        h_map.assign(E, -2);
        const int32_t* dmap = cache.d_map();
        CUDA_OK(cudaMemcpy(h_map.data(),
                           dmap + static_cast<size_t>(layer) * E,
                           sizeof(int32_t) * E, cudaMemcpyDeviceToHost));
    }
};

// ---------------------------------------------------------------------------
// Test 1: begin/end prefill borrow preserves head, invalidates tail, streams
// cold experts bit-exact, and restores full capacity.
// ---------------------------------------------------------------------------
void test_prefill_borrow_roundtrip() {
    std::printf("[test_prefill_borrow_roundtrip]\n");
    Fixture f;
    f.setup();

    // --- Warm decode cache: fill all 24 slots with deterministic routing. ---
    // Route 24 unique experts (0..23) across 6 steps (TOPK=4) so slots 0..23 hold experts 0..23.
    for (int step = 0; step < SLOTS / TOPK; ++step) {
        f.set_routing(1, step * TOPK);
        f.cache.launch_assign(0, f.d_topk_ids, f.d_topk_w, 1, TOPK, f.compute);
        f.cache.launch_fill_async(f.compute);
        f.cache.launch_book_async(f.compute);
        f.cache.wait_gu_ready(f.compute);
        f.cache.wait_book_ready(f.compute);
    }
    CUDA_OK(cudaStreamSynchronize(f.compute));

    // Record which (layer,expert) keys are resident and in which slot range.
    std::vector<int32_t> h_map(E, -2);
    f.snapshot_layer_map(0, h_map);
    const int32_t* d_owner_layer = f.cache.d_owner_layer();
    const int32_t* d_owner_expert = f.cache.d_owner_expert();
    std::vector<int32_t> h_ol(SLOTS), h_oe(SLOTS);
    CUDA_OK(cudaMemcpy(h_ol.data(), d_owner_layer, sizeof(int32_t) * SLOTS, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_oe.data(), d_owner_expert, sizeof(int32_t) * SLOTS, cudaMemcpyDeviceToHost));

    // Head keys = experts resident in slots [0, SLOTS-BORROW); tail = [SLOTS-BORROW, SLOTS).
    std::vector<int> head_keys, tail_keys;
    for (int s = 0; s < SLOTS; ++s) {
        if (h_ol[s] < 0 || h_oe[s] < 0) continue;
        const int le = h_ol[s] * E + h_oe[s];
        if (s < SLOTS - BORROW) head_keys.push_back(le);
        else tail_keys.push_back(le);
    }
    CHECK(!head_keys.empty(), "warm decode should populate head slots");
    CHECK(!tail_keys.empty(), "warm decode should populate tail slots");

    // --- begin_prefill_borrow: head stays resident, tail invalidated. ---
    f.cache.begin_prefill_borrow(BORROW, f.compute);
    CUDA_OK(cudaStreamSynchronize(f.compute));
    f.snapshot_layer_map(0, h_map);

    for (int le : head_keys) {
        const int e = le % E;
        CHECK(h_map[e] >= 0, "head key must remain resident after begin_prefill_borrow");
    }
    for (int le : tail_keys) {
        const int e = le % E;
        CHECK(h_map[e] == -1, "tail key must be invalidated after begin_prefill_borrow");
    }

    // --- stream_prefill_layer over 28 unique experts: hits in-place, cold streamed. ---
    // Use experts 0..27 (28 unique). 0..15 are resident head hits; 16..27 cold.
    std::vector<int32_t> h_unique(28);
    for (int i = 0; i < 28; ++i) h_unique[i] = i;

    // Callback records the pointers it receives per wave and snapshots cold bytes
    // during the wave (simulating consumer MMA execution before next wave overwrites).
    struct WaveRecord {
        std::vector<int32_t> expert_ids;
        std::vector<const uint8_t*> gate, up, down;
        std::vector<std::vector<uint8_t>> gate_snapshots;
    };
    std::vector<WaveRecord> waves;
    hf::PrefillWaveCallback cb;
    cb.run_wave = [&](const int32_t* expert_ids,
                      const uint8_t* const* gate_ptrs,
                      const uint8_t* const* up_ptrs,
                      const uint8_t* const* down_ptrs,
                      int count, cudaEvent_t ev_down, cudaStream_t stream) {
        if (ev_down) CUDA_OK(cudaStreamWaitEvent(stream, ev_down, 0));
        WaveRecord w;
        for (int i = 0; i < count; ++i) {
            w.expert_ids.push_back(expert_ids[i]);
            w.gate.push_back(gate_ptrs[i]);
            w.up.push_back(up_ptrs[i]);
            w.down.push_back(down_ptrs[i]);
            std::vector<uint8_t> snap(BLOB);
            CUDA_OK(cudaMemcpyAsync(snap.data(), gate_ptrs[i], BLOB, cudaMemcpyDeviceToHost, stream));
            w.gate_snapshots.push_back(std::move(snap));
        }
        CUDA_OK(cudaStreamSynchronize(stream));
        waves.push_back(std::move(w));
    };

    f.cache.stream_prefill_layer(0, h_unique.data(), static_cast<int>(h_unique.size()), cb, f.compute);
    CUDA_OK(cudaStreamSynchronize(f.compute));

    CHECK(!waves.empty(), "stream_prefill_layer should invoke the callback at least once");

    // Verify: head hits point in-place into [0, SLOTS-BORROW); cold experts point
    // into the borrowed banks [SLOTS-BORROW, SLOTS) and are bit-exact vs host store.
    const size_t gs = gate_stride();
    uint8_t* d_gate = f.cache.bank_ptr(hf::MoeTensorKind::Gate);
    uint8_t* d_up   = f.cache.bank_ptr(hf::MoeTensorKind::Up);
    uint8_t* d_down = f.cache.bank_ptr(hf::MoeTensorKind::Down);
    CHECK(d_gate && d_up && d_down, "bank pointers must be non-null");

    int hits_seen = 0, cold_seen = 0;
    for (const auto& w : waves) {
        for (size_t i = 0; i < w.expert_ids.size(); ++i) {
            const int e = w.expert_ids[i];
            const bool is_head = (e < SLOTS - BORROW);  // experts 0..15 are head hits
            if (is_head) {
                ++hits_seen;
                // In-place: pointer must lie inside the head region of each bank.
                const ptrdiff_t g_off = w.gate[i] - d_gate;
                const ptrdiff_t u_off = w.up[i]   - d_up;
                const ptrdiff_t d_off = w.down[i] - d_down;
                CHECK(g_off >= 0 && g_off < static_cast<ptrdiff_t>((SLOTS - BORROW) * gs),
                      "head hit gate pointer must be in the head bank region (in-place)");
                CHECK(u_off >= 0 && u_off < static_cast<ptrdiff_t>((SLOTS - BORROW) * gs),
                      "head hit up pointer must be in the head bank region (in-place)");
                CHECK(d_off >= 0 && d_off < static_cast<ptrdiff_t>((SLOTS - BORROW) * gs),
                      "head hit down pointer must be in the head bank region (in-place)");
            } else {
                ++cold_seen;
                // Cold: pointer must lie inside the borrowed bank region [SLOTS-BORROW, SLOTS).
                const ptrdiff_t g_off = w.gate[i] - d_gate;
                const ptrdiff_t u_off = w.up[i]   - d_up;
                const ptrdiff_t d_off = w.down[i] - d_down;
                CHECK(g_off >= static_cast<ptrdiff_t>((SLOTS - BORROW) * gs) &&
                      g_off < static_cast<ptrdiff_t>(SLOTS * gs),
                      "cold expert gate pointer must be in the borrowed bank region");
                CHECK(u_off >= static_cast<ptrdiff_t>((SLOTS - BORROW) * gs) &&
                      u_off < static_cast<ptrdiff_t>(SLOTS * gs),
                      "cold expert up pointer must be in the borrowed bank region");
                CHECK(d_off >= static_cast<ptrdiff_t>((SLOTS - BORROW) * gs) &&
                      d_off < static_cast<ptrdiff_t>(SLOTS * gs),
                      "cold expert down pointer must be in the borrowed bank region");
                // Bit-exact: bank bytes must match the host store for this expert.
                std::vector<uint8_t> host(BLOB);
                const uint8_t* hp = f.store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate);
                host.assign(hp, hp + BLOB);
                CHECK(w.gate_snapshots[i] == host, "cold expert gate bytes must be bit-exact vs host store");
            }
        }
    }
    CHECK(hits_seen > 0, "stream_prefill_layer should report head hits");
    CHECK(cold_seen > 0, "stream_prefill_layer should report cold experts");

    // --- end_prefill_borrow: restore tail, run 30 decode steps, full capacity. ---
    f.cache.end_prefill_borrow(f.compute);
    CUDA_OK(cudaStreamSynchronize(f.compute));

    // 30 decode steps across layers; assert no corruption and stats advance.
    hf::MoeCacheStats before = f.cache.read_stats_sync(f.compute);
    for (int step = 0; step < 30; ++step) {
        const int layer = step % L;
        f.set_routing(1, step * 3);
        f.cache.launch_assign(layer, f.d_topk_ids, f.d_topk_w, 1, TOPK, f.compute);
        f.cache.launch_fill_async(f.compute);
        f.cache.launch_book_async(f.compute);
        f.cache.wait_gu_ready(f.compute);
        f.cache.wait_book_ready(f.compute);
    }
    CUDA_OK(cudaStreamSynchronize(f.compute));
    hf::MoeCacheStats after = f.cache.read_stats_sync(f.compute);

    CHECK(after.total_lookups > before.total_lookups, "decode stats should advance after end_prefill_borrow");
    CHECK(after.total_hits + after.total_misses == after.total_lookups,
          "hits + misses must equal lookups (no lost accounting)");

    // Slot-integrity: every in-use slot has a valid owner and a matching d_map entry.
    std::vector<int32_t> h_in_use(SLOTS), h_ol2(SLOTS), h_oe2(SLOTS);
    CUDA_OK(cudaMemcpy(h_in_use.data(), f.cache.d_in_use(), sizeof(int32_t) * SLOTS, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_ol2.data(), f.cache.d_owner_layer(), sizeof(int32_t) * SLOTS, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_oe2.data(), f.cache.d_owner_expert(), sizeof(int32_t) * SLOTS, cudaMemcpyDeviceToHost));
    f.snapshot_layer_map(0, h_map);
    for (int s = 0; s < SLOTS; ++s) {
        if (!h_in_use[s]) continue;
        const int l = h_ol2[s], e = h_oe2[s];
        CHECK(l >= 0 && l < L && e >= 0 && e < E, "in-use slot must have a valid owner");
        CHECK(h_map[e] == s || l != 0, "layer-0 in-use slot must map back correctly");
    }

    f.teardown();
    if (g_failures == 0) std::printf("  ALL CHECKS PASSED\n");
}

// ---------------------------------------------------------------------------
// Test 2: Regression — cold-start prefill when head_slots > E (d_map == -1).
// Every unloaded expert MUST stream bit-exact through borrowed slots, NEVER
// alias uninitialized head VRAM.
// ---------------------------------------------------------------------------
void test_cold_prefill_head_slots_gt_E() {
    std::printf("[test_cold_prefill_head_slots_gt_E]\n");
    constexpr int CL = 2, CE = 16, CSLOTS = 48, CBORROW = 16;  // head_slots=32 > CE=16
    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout lay = hf::MappedExpertLayout::make(CL, CE, BLOB, BLOB, BLOB);
    CHECK(store.init(0, lay), "cold prefill store.init");
    for (int l = 0; l < CL; ++l)
        for (int e = 0; e < CE; ++e) {
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Gate), BLOB, l, e, hf::MoeTensorKind::Gate);
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Up),   BLOB, l, e, hf::MoeTensorKind::Up);
            fill_kind(store.host_expert_ptr(l, e, hf::MoeTensorKind::Down), BLOB, l, e, hf::MoeTensorKind::Down);
        }
    const size_t gs = gate_stride();
    const size_t bank_bytes = static_cast<size_t>(CSLOTS) * 3ULL * gs;
    uint8_t* d_bank = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bank), bank_bytes));
    CUDA_OK(cudaMemset(d_bank, 0xCC, bank_bytes));  // poison uninitialized head bank

    hf::MoeCacheConfig cfg{};
    cfg.num_layers = CL; cfg.num_experts = CE; cfg.num_slots = CSLOTS;
    cfg.fill_ctas = 4; cfg.crf_halflife = 256.0f; cfg.enable_split_join = true;
    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, 0);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    cache.begin_prefill_borrow(CBORROW, stream);

    std::vector<int32_t> uniq(CE);
    for (int e = 0; e < CE; ++e) uniq[e] = e;
    uint8_t* d_gate = cache.bank_ptr(hf::MoeTensorKind::Gate);
    int seen = 0;
    hf::PrefillWaveCallback cb;
    cb.run_wave = [&](const int32_t* eids, const uint8_t* const* gptrs,
                      const uint8_t* const*, const uint8_t* const*,
                      int count, cudaEvent_t ev_dn, cudaStream_t s) {
        if (ev_dn) CUDA_OK(cudaStreamWaitEvent(s, ev_dn, 0));
        for (int i = 0; i < count; ++i) {
            ++seen;
            const ptrdiff_t off = gptrs[i] - d_gate;
            CHECK(off >= static_cast<ptrdiff_t>((CSLOTS - CBORROW) * gs) &&
                  off < static_cast<ptrdiff_t>(CSLOTS * gs),
                  "cold expert must use borrowed tail bank, not uninitialized head");
            std::vector<uint8_t> got(BLOB);
            CUDA_OK(cudaMemcpyAsync(got.data(), gptrs[i], BLOB, cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
            const uint8_t* hp = store.host_expert_ptr(0, eids[i], hf::MoeTensorKind::Gate);
            CHECK(std::memcmp(got.data(), hp, BLOB) == 0,
                  "cold expert bytes must be bit-exact vs host store");
        }
    };
    cache.stream_prefill_layer(0, uniq.data(), CE, cb, stream);
    cache.end_prefill_borrow(stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(seen == CE, "all CE cold experts must be streamed");

    cudaStreamDestroy(stream);
    cache.release();
    store.release();
    cudaFree(d_bank);
    if (g_failures == 0) std::printf("  ALL CHECKS PASSED\n");
}

// Regression test for PR #66 review:
//   - borrow == 1 must stay within slot [N-1] (single bank, never out-of-bounds into d_bank_up_).
//   - end_prefill_borrow() when borrow_slots_ == 0 must be a safe no-op (idempotent).
void test_borrow_one_and_idempotent_end() {
    std::printf("== InGraphMoeCache: borrow==1 & idempotent end_prefill_borrow ==\n");
    constexpr int CL = 1, CE = 6, CSLOTS = 4, CBORROW = 1;
    hf::MappedExpertLayout lay = hf::MappedExpertLayout::make(CL, CE, BLOB, BLOB, BLOB);
    hf::MappedHostExpertStore store;
    if (!store.init(0, lay)) { std::printf("SKIP: store.init failed\n"); return; }
    for (int e = 0; e < CE; ++e) {
        fill_kind(store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate), BLOB, 0, e, hf::MoeTensorKind::Gate);
        fill_kind(store.host_expert_ptr(0, e, hf::MoeTensorKind::Up),   BLOB, 0, e, hf::MoeTensorKind::Up);
        fill_kind(store.host_expert_ptr(0, e, hf::MoeTensorKind::Down), BLOB, 0, e, hf::MoeTensorKind::Down);
    }
    const size_t bank_bytes = static_cast<size_t>(CSLOTS) * (lay.gate_stride + lay.up_stride + lay.down_stride);
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));
    hf::MoeCacheConfig cfg;
    cfg.num_layers = CL; cfg.num_experts = CE; cfg.num_slots = CSLOTS;
    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, 0);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    // Idempotency guard: calling end_prefill_borrow() when inactive must be a no-op.
    cache.end_prefill_borrow(stream);
    CHECK(!cache.prefill_borrow_active(), "end_prefill_borrow when inactive keeps borrow inactive");

    cache.begin_prefill_borrow(CBORROW, stream);
    CHECK(cache.prefill_borrow_active(), "borrow==1 active");
    std::vector<int32_t> uniq = {0, 1, 2, 3, 4, 5};
    const size_t gs = lay.gate_stride;
    uint8_t* d_gate = cache.bank_ptr(hf::MoeTensorKind::Gate);
    int seen = 0, waves = 0;
    hf::PrefillWaveCallback cb;
    cb.run_wave = [&](const int32_t* eids, const uint8_t* const* gptrs,
                      const uint8_t* const*, const uint8_t* const*,
                      int count, cudaEvent_t ev, cudaStream_t s) {
        if (ev) CUDA_OK(cudaStreamWaitEvent(s, ev, 0));
        ++waves;
        CHECK(count == 1, "borrow==1 dispatches 1 expert per wave");
        for (int i = 0; i < count; ++i) {
            ++seen;
            const ptrdiff_t off = gptrs[i] - d_gate;
            CHECK(off == static_cast<ptrdiff_t>((CSLOTS - 1) * gs),
                  "borrow==1 must always stay in slot N-1 (never OOB into slot N)");
            std::vector<uint8_t> got(BLOB);
            CUDA_OK(cudaMemcpyAsync(got.data(), gptrs[i], BLOB, cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
            const uint8_t* hp = store.host_expert_ptr(0, eids[i], hf::MoeTensorKind::Gate);
            CHECK(std::memcmp(got.data(), hp, BLOB) == 0,
                  "borrow==1 wave bytes must be bit-exact vs host store");
        }
    };
    cache.stream_prefill_layer(0, uniq.data(), CE, cb, stream);
    cache.end_prefill_borrow(stream);
    // Second call must also be an idempotent no-op.
    cache.end_prefill_borrow(stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(seen == CE && waves == CE, "borrow==1 must stream all CE experts across CE single-slot waves");
    CHECK(!cache.prefill_borrow_active(), "borrow inactive after double end_prefill_borrow");

    cudaStreamDestroy(stream);
    cache.release();
    store.release();
    cudaFree(d_bank);
    if (g_failures == 0) std::printf("  ALL CHECKS PASSED\n");
}

}  // namespace

int main() {
    test_prefill_borrow_roundtrip();
    test_cold_prefill_head_slots_gt_E();
    test_borrow_one_and_idempotent_end();
    return g_failures == 0 ? 0 : 1;
}