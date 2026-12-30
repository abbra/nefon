// test_moe_cache_fill_ldcs.cu — Task 3 of the In-Graph MoE Cache plan.
//
// GPU test for the streaming __ldcs fill kernels that copy routed-expert tensors
// from the zero-copy mapped host slab (MappedHostExpertStore) into device VRAM
// banks. Sized to run alongside a live :8082 server in < 16 MiB of VRAM: the
// source slab is host RAM, only small device banks + pointer tables live on the GPU.
//
// Coverage (per the plan):
//   * test_aligned_64k_multi_fill — 6 non-contiguous fills across 3 layers into
//     slots {7,2,11,0,5,3}; gate/up/down copy bit-exact, untouched slots keep 0xA5.
//   * test_unaligned_and_empty_fill — copy_bytes=4103 (not a multiple of 16/64)
//     copies exactly 4103 bytes and leaves the sentinel at offset 4103 intact;
//     a zero-fill run completes with no modification.
//   * test_split_join_events_fire — ev_gu_done / ev_down_done synchronize cleanly
//     on the fill stream and the launcher captures cleanly into a CUDA graph.

#include "in_graph_moe_cache.cuh"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                          \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("  FAIL: %s\n", (msg));                   \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Deterministic per-(layer, expert, kind) byte pattern so a correct copy is
// distinguishable from any other tensor or from the sentinel.
inline uint8_t pattern_byte(int layer, int expert, int kind, size_t i) {
    return static_cast<uint8_t>((layer * 131 + expert * 977 + kind * 31337 +
                                 static_cast<size_t>(i) * 13) & 0xFF);
}

// Fill every (layer, expert, kind) host tensor in `store` with the pattern, for
// the first `copy_bytes` bytes of each.
void fill_host_pattern(hf::MappedHostExpertStore& store, size_t copy_bytes) {
    const int L = store.layout().num_layers;
    const int E = store.layout().num_experts;
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            for (int k = 0; k < 3; ++k) {
                auto kind = static_cast<hf::MoeTensorKind>(k);
                uint8_t* p = store.host_expert_ptr(l, e, kind);
                if (!p) continue;
                for (size_t i = 0; i < copy_bytes; ++i)
                    p[i] = pattern_byte(l, e, k, i);
            }
        }
    }
}

// Build a device pointer table [num_layers] of device-visible layer bases for one
// kind, and return the device buffer (caller frees).
const uint8_t* const* make_layer_base_table(const hf::MappedHostExpertStore& store,
                                            hf::MoeTensorKind kind) {
    const int L = store.layout().num_layers;
    std::vector<const uint8_t*> host_table(static_cast<size_t>(L), nullptr);
    for (int l = 0; l < L; ++l)
        host_table[l] = store.device_layer_base(l, kind);
    void* d_table = nullptr;
    CUDA_OK(cudaMalloc(&d_table, sizeof(const uint8_t*) * static_cast<size_t>(L)));
    CUDA_OK(cudaMemcpy(d_table, host_table.data(),
                       sizeof(const uint8_t*) * static_cast<size_t>(L),
                       cudaMemcpyHostToDevice));
    return reinterpret_cast<const uint8_t* const*>(d_table);
}

// Upload a host vector of fills + its count to fresh device buffers.
void upload_fills(const std::vector<hf::MoeCacheFill>& fills,
                  const hf::MoeCacheFill** d_fills_out, int32_t** d_n_out) {
    hf::MoeCacheFill* d_fills = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_fills),
                       sizeof(hf::MoeCacheFill) * fills.size()));
    CUDA_OK(cudaMemcpy(d_fills, fills.data(), sizeof(hf::MoeCacheFill) * fills.size(),
                       cudaMemcpyHostToDevice));
    int32_t* d_n = nullptr;
    const int32_t n = static_cast<int32_t>(fills.size());
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_n), sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_n, &n, sizeof(int32_t), cudaMemcpyHostToDevice));
    *d_fills_out = d_fills;
    *d_n_out = d_n;
}

// ---------------------------------------------------------------------------
// Test 1: aligned 64 KiB multi-fill across 3 layers into non-contiguous slots.
// ---------------------------------------------------------------------------
void test_aligned_64k_multi_fill() {
    std::printf("[test_aligned_64k_multi_fill]\n");
    const int L = 4, E = 16;
    const size_t copy_bytes = 65536;
    const int num_slots = 12;  // max dst_slot is 11

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds");
    CHECK(store.zero_copy_mapped(), "zero-copy mapping is active");
    fill_host_pattern(store, copy_bytes);

    // 6 non-contiguous fills across 3 layers into slots {7,2,11,0,5,3}.
    std::vector<hf::MoeCacheFill> fills = {
        {7, 0, 2, 0}, {2, 1, 7, 0}, {11, 2, 13, 0},
        {0, 0, 4, 0}, {5, 1, 10, 0}, {3, 2, 1, 0},
    };
    const hf::MoeCacheFill* d_fills = nullptr;
    int32_t* d_n = nullptr;
    upload_fills(fills, &d_fills, &d_n);

    const size_t bank_stride = copy_bytes;
    const int fill_ctas = 4;
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    const hf::MoeTensorKind kinds[3] = {hf::MoeTensorKind::Gate, hf::MoeTensorKind::Up,
                                        hf::MoeTensorKind::Down};
    const char* kind_names[3] = {"gate", "up", "down"};
    for (int k = 0; k < 3; ++k) {
        uint8_t* d_bank = nullptr;
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bank),
                           bank_stride * static_cast<size_t>(num_slots)));
        // Pre-fill the whole bank with the sentinel.
        std::vector<uint8_t> sentinel(bank_stride * static_cast<size_t>(num_slots), 0xA5);
        CUDA_OK(cudaMemcpy(d_bank, sentinel.data(), sentinel.size(),
                           cudaMemcpyHostToDevice));

        const uint8_t* const* d_table = make_layer_base_table(store, kinds[k]);
        hf::launch_moe_cache_fill_tensor(
            d_table, d_bank,
            reinterpret_cast<const hf::MoeCacheFill*>(d_fills), d_n,
            layout.stride(kinds[k]), bank_stride, copy_bytes, fill_ctas, stream);
        CUDA_OK(cudaStreamSynchronize(stream));

        // Read back and verify filled slots match the host source bit-exactly.
        std::vector<uint8_t> got(bank_stride * static_cast<size_t>(num_slots));
        CUDA_OK(cudaMemcpy(got.data(), d_bank, got.size(), cudaMemcpyDeviceToHost));

        bool filled_ok = true, sentinel_ok = true;
        for (const auto& f : fills) {
            const uint8_t* src = store.host_expert_ptr(f.layer_id, f.expert_id, kinds[k]);
            const uint8_t* dst = got.data() + f.dst_slot * bank_stride;
            if (std::memcmp(src, dst, copy_bytes) != 0) filled_ok = false;
        }
        // Untouched slots must still be entirely 0xA5.
        for (int s = 0; s < num_slots; ++s) {
            bool any_fill = false;
            for (const auto& f : fills)
                if (f.dst_slot == s) { any_fill = true; break; }
            if (any_fill) continue;
            const uint8_t* slot = got.data() + s * bank_stride;
            for (size_t i = 0; i < bank_stride; ++i)
                if (slot[i] != 0xA5) { sentinel_ok = false; break; }
            if (!sentinel_ok) break;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "%s bank copies bit-exact", kind_names[k]);
        CHECK(filled_ok, msg);
        std::snprintf(msg, sizeof(msg), "%s untouched slots keep 0xA5", kind_names[k]);
        CHECK(sentinel_ok, msg);

        CUDA_OK(cudaFree(d_bank));
        CUDA_OK(cudaFree(const_cast<uint8_t**>(reinterpret_cast<const uint8_t* const*>(d_table))));
    }

    CUDA_OK(cudaFree(const_cast<hf::MoeCacheFill*>(d_fills)));
    CUDA_OK(cudaFree(d_n));
    CUDA_OK(cudaStreamDestroy(stream));
    store.release();
}

// ---------------------------------------------------------------------------
// Test 2: unaligned copy_bytes (4103) + empty-fill no-op.
// ---------------------------------------------------------------------------
void test_unaligned_and_empty_fill() {
    std::printf("[test_unaligned_and_empty_fill]\n");
    const int L = 2, E = 4;
    const size_t copy_bytes = 4103;  // not a multiple of 16 or 64
    const int num_slots = 4;
    const size_t bank_stride = 4104;  // one sentinel byte past the copied region

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (unaligned)");
    fill_host_pattern(store, copy_bytes);

    std::vector<hf::MoeCacheFill> fills = {
        {0, 0, 1, 0}, {1, 1, 2, 0}, {2, 0, 3, 0}, {3, 1, 0, 0},
    };
    const hf::MoeCacheFill* d_fills = nullptr;
    int32_t* d_n = nullptr;
    upload_fills(fills, &d_fills, &d_n);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    // --- Part A: unaligned copy is exact and leaves the sentinel intact. ---
    {
        uint8_t* d_bank = nullptr;
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bank),
                           bank_stride * static_cast<size_t>(num_slots)));
        std::vector<uint8_t> sentinel(bank_stride * static_cast<size_t>(num_slots), 0xA5);
        CUDA_OK(cudaMemcpy(d_bank, sentinel.data(), sentinel.size(),
                           cudaMemcpyHostToDevice));

        const uint8_t* const* d_table =
            make_layer_base_table(store, hf::MoeTensorKind::Gate);
        hf::launch_moe_cache_fill_tensor(
            d_table, d_bank,
            reinterpret_cast<const hf::MoeCacheFill*>(d_fills), d_n,
            layout.stride(hf::MoeTensorKind::Gate), bank_stride, copy_bytes, 4, stream);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> got(bank_stride * static_cast<size_t>(num_slots));
        CUDA_OK(cudaMemcpy(got.data(), d_bank, got.size(), cudaMemcpyDeviceToHost));

        bool exact = true, tail_intact = true;
        for (const auto& f : fills) {
            const uint8_t* src =
                store.host_expert_ptr(f.layer_id, f.expert_id, hf::MoeTensorKind::Gate);
            const uint8_t* dst = got.data() + f.dst_slot * bank_stride;
            if (std::memcmp(src, dst, copy_bytes) != 0) exact = false;
            // Sentinel byte just past the copied region must survive.
            if (dst[copy_bytes] != 0xA5) tail_intact = false;
        }
        CHECK(exact, "unaligned 4103-byte copy is bit-exact");
        CHECK(tail_intact, "sentinel byte at offset 4103 not overwritten");

        CUDA_OK(cudaFree(d_bank));
        CUDA_OK(cudaFree(const_cast<uint8_t**>(reinterpret_cast<const uint8_t* const*>(d_table))));
    }

    // --- Part B: empty fill (d_n_fills == 0) completes, bank untouched. ---
    {
        int32_t* d_zero = nullptr;
        const int32_t zero = 0;
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_zero), sizeof(int32_t)));
        CUDA_OK(cudaMemcpy(d_zero, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));

        uint8_t* d_bank = nullptr;
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bank),
                           bank_stride * static_cast<size_t>(num_slots)));
        std::vector<uint8_t> sentinel(bank_stride * static_cast<size_t>(num_slots), 0xA5);
        CUDA_OK(cudaMemcpy(d_bank, sentinel.data(), sentinel.size(),
                           cudaMemcpyHostToDevice));

        const uint8_t* const* d_table =
            make_layer_base_table(store, hf::MoeTensorKind::Gate);
        hf::launch_moe_cache_fill_tensor(
            d_table, d_bank,
            reinterpret_cast<const hf::MoeCacheFill*>(d_fills), d_zero,
            layout.stride(hf::MoeTensorKind::Gate), bank_stride, copy_bytes, 4, stream);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> got(bank_stride * static_cast<size_t>(num_slots));
        CUDA_OK(cudaMemcpy(got.data(), d_bank, got.size(), cudaMemcpyDeviceToHost));
        bool untouched = true;
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != 0xA5) { untouched = false; break; }
        CHECK(untouched, "empty fill leaves bank fully at sentinel 0xA5");

        CUDA_OK(cudaFree(d_bank));
        CUDA_OK(cudaFree(d_zero));
        CUDA_OK(cudaFree(const_cast<uint8_t**>(reinterpret_cast<const uint8_t* const*>(d_table))));
    }

    CUDA_OK(cudaFree(const_cast<hf::MoeCacheFill*>(d_fills)));
    CUDA_OK(cudaFree(d_n));
    CUDA_OK(cudaStreamDestroy(stream));
    store.release();
}

// ---------------------------------------------------------------------------
// Test 3: split-join events fire and the launcher captures into a CUDA graph.
// ---------------------------------------------------------------------------
void test_split_join_events_fire() {
    std::printf("[test_split_join_events_fire]\n");
    const int L = 2, E = 4;
    const size_t copy_bytes = 8192;
    const int num_slots = 4;
    const size_t bank_stride = copy_bytes;

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (split-join)");
    fill_host_pattern(store, copy_bytes);

    std::vector<hf::MoeCacheFill> fills = {
        {0, 0, 1, 0}, {1, 1, 2, 0}, {2, 0, 3, 0}, {3, 1, 0, 0},
    };
    const hf::MoeCacheFill* d_fills = nullptr;
    int32_t* d_n = nullptr;
    upload_fills(fills, &d_fills, &d_n);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    cudaEvent_t ev_gu = nullptr, ev_down = nullptr;
    CUDA_OK(cudaEventCreateWithFlags(&ev_gu, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&ev_down, cudaEventDisableTiming));

    uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_gate),
                       bank_stride * static_cast<size_t>(num_slots)));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_up),
                       bank_stride * static_cast<size_t>(num_slots)));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_down),
                       bank_stride * static_cast<size_t>(num_slots)));

    // --- Part A: events synchronize cleanly on the fill stream. ---
    hf::launch_moe_cache_fill_split_join(store, d_gate, d_up, d_down,
                                         reinterpret_cast<const hf::MoeCacheFill*>(d_fills),
                                         d_n, 4, stream, ev_gu, ev_down);
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(cudaEventQuery(ev_gu) == cudaSuccess, "ev_gu_done completed on stream_fill");
    CHECK(cudaEventQuery(ev_down) == cudaSuccess, "ev_down_done completed on stream_fill");

    // Verify all three banks copied bit-exact.
    struct { uint8_t* bank; hf::MoeTensorKind kind; const char* name; } banks[3] = {
        {d_gate, hf::MoeTensorKind::Gate, "gate"},
        {d_up,   hf::MoeTensorKind::Up,   "up"},
        {d_down, hf::MoeTensorKind::Down, "down"},
    };
    for (auto& b : banks) {
        std::vector<uint8_t> got(bank_stride * static_cast<size_t>(num_slots));
        CUDA_OK(cudaMemcpy(got.data(), b.bank, got.size(), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (const auto& f : fills) {
            const uint8_t* src = store.host_expert_ptr(f.layer_id, f.expert_id, b.kind);
            if (std::memcmp(src, got.data() + f.dst_slot * bank_stride, copy_bytes) != 0)
                ok = false;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "split-join %s bank bit-exact", b.name);
        CHECK(ok, msg);
    }

    // --- Part B: the launcher captures cleanly into a CUDA graph. ---
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    hf::launch_moe_cache_fill_split_join(store, d_gate, d_up, d_down,
                                         reinterpret_cast<const hf::MoeCacheFill*>(d_fills),
                                         d_n, 4, stream, ev_gu, ev_down);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CHECK(graph != nullptr, "split-join captured into a CUDA graph");
    if (graph) {
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK(exec != nullptr, "graph instantiated");
        if (exec) {
            CUDA_OK(cudaGraphLaunch(exec, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(true, "captured graph launched and completed");
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    CUDA_OK(cudaFree(d_gate));
    CUDA_OK(cudaFree(d_up));
    CUDA_OK(cudaFree(d_down));
    CUDA_OK(cudaEventDestroy(ev_gu));
    CUDA_OK(cudaEventDestroy(ev_down));
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(const_cast<hf::MoeCacheFill*>(d_fills)));
    CUDA_OK(cudaFree(d_n));
    store.release();
}

}  // namespace

int main() {
    test_aligned_64k_multi_fill();
    test_unaligned_and_empty_fill();
    test_split_join_events_fire();
    if (g_failures == 0) {
        std::printf("ALL MOE CACHE FILL LDCS TESTS PASSED\n");
        return 0;
    }
    std::printf("%d CHECK(S) FAILED\n", g_failures);
    return 1;
}