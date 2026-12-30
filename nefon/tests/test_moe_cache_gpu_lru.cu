// test_moe_cache_gpu_lru.cu — Task 4 of the In-Graph MoE Cache plan.
//
// GPU test for the device-resident assign/book kernels of InGraphMoeCache. The
// GPU policy must reproduce the CPU golden model (MoeCachePolicyCpu) bit-for-bit:
// same dedup order, same victim selection, same full CSR dispatch lists, same stats.
// Sized to run alongside a live :8082 server in < 8 MiB of VRAM.

#include "in_graph_moe_cache.cuh"

#include <cmath>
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

struct Rng {
    uint32_t s = 0x9E3779B9u;
    uint32_t next() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
    }
    int zipf(int E) {
        double r = static_cast<double>(next() >> 8) / 16777216.0;
        r = r * r;
        int e = static_cast<int>(r * static_cast<double>(E));
        if (e >= E) e = E - 1;
        return e;
    }
};

void upload_routing(const std::vector<int32_t>& ids, const std::vector<float>& w,
                    const int32_t** d_ids, const float** d_w) {
    int32_t* di = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&di), sizeof(int32_t) * ids.size()));
    CUDA_OK(cudaMemcpy(di, ids.data(), sizeof(int32_t) * ids.size(), cudaMemcpyHostToDevice));
    float* dw = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&dw), sizeof(float) * w.size()));
    CUDA_OK(cudaMemcpy(dw, w.data(), sizeof(float) * w.size(), cudaMemcpyHostToDevice));
    *d_ids = di;
    *d_w = dw;
}

bool compare_dispatch_list(const hf::MoeCacheDispatchList& cpu_l,
                           const hf::MoeCacheDispatchList& gpu_l,
                           const char* tag, int step_1b,
                           char* fail_buf, size_t fail_cap) {
    if (cpu_l.num_unique != gpu_l.num_unique) {
        std::snprintf(fail_buf, fail_cap, "step %d %s: num_unique cpu=%d gpu=%d",
                      step_1b, tag, cpu_l.num_unique, gpu_l.num_unique);
        return false;
    }
    if (cpu_l.num_pairs != gpu_l.num_pairs) {
        std::snprintf(fail_buf, fail_cap, "step %d %s: num_pairs cpu=%d gpu=%d",
                      step_1b, tag, cpu_l.num_pairs, gpu_l.num_pairs);
        return false;
    }
    for (int u = 0; u < cpu_l.num_unique; ++u) {
        if (cpu_l.slot_id[u] != gpu_l.slot_id[u] ||
            cpu_l.expert_id[u] != gpu_l.expert_id[u] ||
            cpu_l.row_off[u] != gpu_l.row_off[u] ||
            cpu_l.row_cnt[u] != gpu_l.row_cnt[u]) {
            std::snprintf(fail_buf, fail_cap,
                          "step %d %s: expert row[%d] mismatch cpu=(s=%d,e=%d,off=%d,cnt=%d) "
                          "gpu=(s=%d,e=%d,off=%d,cnt=%d)",
                          step_1b, tag, u,
                          cpu_l.slot_id[u], cpu_l.expert_id[u], cpu_l.row_off[u], cpu_l.row_cnt[u],
                          gpu_l.slot_id[u], gpu_l.expert_id[u], gpu_l.row_off[u], gpu_l.row_cnt[u]);
            return false;
        }
    }
    for (int r = 0; r < cpu_l.num_pairs; ++r) {
        if (cpu_l.tok_row[r] != gpu_l.tok_row[r] ||
            cpu_l.exp_of_row[r] != gpu_l.exp_of_row[r] ||
            std::fabs(cpu_l.row_wt[r] - gpu_l.row_wt[r]) > 1e-7f) {
            std::snprintf(fail_buf, fail_cap,
                          "step %d %s: pair[%d] mismatch cpu=(tok=%d,u=%d,wt=%g) "
                          "gpu=(tok=%d,u=%d,wt=%g)",
                          step_1b, tag, r,
                          cpu_l.tok_row[r], cpu_l.exp_of_row[r], cpu_l.row_wt[r],
                          gpu_l.tok_row[r], gpu_l.exp_of_row[r], gpu_l.row_wt[r]);
            return false;
        }
        // Invariant for Exl3FlatMoeOp: exp_of_row[r] MUST be local index u in [0..num_unique-1].
        if (gpu_l.exp_of_row[r] < 0 || gpu_l.exp_of_row[r] >= gpu_l.num_unique) {
            std::snprintf(fail_buf, fail_cap,
                          "step %d %s: exp_of_row[%d]=%d out of [0, %d)",
                          step_1b, tag, r, gpu_l.exp_of_row[r], gpu_l.num_unique);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Test 1: 500-step randomized Zipf parity between CPU golden model and GPU cache.
// ---------------------------------------------------------------------------
void test_gpu_batch_dedup_parity() {
    std::printf("[test_gpu_batch_dedup_parity]\n");
    const int L = 4, E = 32, N_slots = 16, K = 4;
    const int num_steps = 500;
    const size_t gate_bytes = 512, up_bytes = 512, down_bytes = 768;  // asymmetric strides!

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, gate_bytes, up_bytes, down_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (gpu lru parity)");

    hf::MoeCacheConfig cfg;
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = N_slots;
    cfg.fill_ctas = 4;
    cfg.crf_halflife = 256.0f;
    cfg.enable_split_join = true;

    const size_t bank_bytes = static_cast<size_t>(N_slots) *
                              (layout.gate_stride + layout.up_stride + layout.down_stride);
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));

    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, /*device_id=*/0);
    CHECK(cache.bank_ptr(hf::MoeTensorKind::Up) ==
              cache.bank_ptr(hf::MoeTensorKind::Gate) + N_slots * layout.gate_stride,
          "bank_ptr(Up) 256B-aligned per layout.gate_stride");
    CHECK(cache.bank_ptr(hf::MoeTensorKind::Down) ==
              cache.bank_ptr(hf::MoeTensorKind::Up) + N_slots * layout.up_stride,
          "bank_ptr(Down) 256B-aligned per layout.up_stride");

    hf::MoeCachePolicyCpu cpu;
    cpu.init(cfg);

    cudaStream_t compute = nullptr;
    CUDA_OK(cudaStreamCreate(&compute));

    Rng rng;
    const int m_choices[4] = {1, 2, 4, 8};
    bool parity_ok = true;
    char first_fail[256] = {0};

    for (int step = 0; step < num_steps; ++step) {
        const int M = m_choices[step % 4];
        const int layer = step % L;

        std::vector<int32_t> ids(static_cast<size_t>(M) * K);
        std::vector<float> w(static_cast<size_t>(M) * K);
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < K; ++k) {
                ids[static_cast<size_t>(t) * K + k] = rng.zipf(E);
                w[static_cast<size_t>(t) * K + k] =
                    static_cast<float>((rng.next() >> 8) & 0xFFFF) / 65536.0f;
            }

        hf::MoeCacheDispatchList cpu_hits, cpu_misses;
        std::vector<hf::MoeCacheFill> cpu_fills;
        cpu.assign_and_book(layer, ids.data(), w.data(), M, K, cpu_hits, cpu_misses, cpu_fills);

        const int32_t* d_ids = nullptr;
        const float* d_w = nullptr;
        upload_routing(ids, w, &d_ids, &d_w);
        cache.launch_assign(layer, d_ids, d_w, M, K, compute);
        cache.launch_book_async(compute);
        cache.wait_book_ready(compute);
        CUDA_OK(cudaStreamSynchronize(compute));

        const bool checkpoint = ((step + 1) % 25 == 0) || (step + 1 == num_steps);
        if (checkpoint) {
            std::vector<int32_t> gpu_map(static_cast<size_t>(L) * E);
            CUDA_OK(cudaMemcpy(gpu_map.data(), cache.d_map(),
                               sizeof(int32_t) * static_cast<size_t>(L) * E,
                               cudaMemcpyDeviceToHost));
            for (int l = 0; l < L && parity_ok; ++l)
                for (int e = 0; e < E; ++e) {
                    int32_t want = cpu.map_get(l, e);
                    int32_t got = gpu_map[static_cast<size_t>(l) * E + e];
                    if (want != got) {
                        parity_ok = false;
                        std::snprintf(first_fail, sizeof(first_fail),
                                      "step %d: d_map mismatch layer=%d expert=%d cpu=%d gpu=%d",
                                      step + 1, l, e, want, got);
                        break;
                    }
                }

            hf::MoeCacheDispatchList gpu_hits, gpu_misses;
            CUDA_OK(cudaMemcpy(&gpu_hits, cache.d_hit_list(), sizeof(gpu_hits), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&gpu_misses, cache.d_miss_list(), sizeof(gpu_misses), cudaMemcpyDeviceToHost));
            if (parity_ok && !compare_dispatch_list(cpu_hits, gpu_hits, "hits",
                                                    step + 1, first_fail, sizeof(first_fail))) {
                parity_ok = false;
            }
            if (parity_ok && !compare_dispatch_list(cpu_misses, gpu_misses, "misses",
                                                    step + 1, first_fail, sizeof(first_fail))) {
                parity_ok = false;
            }

            int32_t n_fills = 0;
            CUDA_OK(cudaMemcpy(&n_fills, cache.d_n_fills(), sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (parity_ok && static_cast<int>(cpu_fills.size()) != n_fills) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: n_fills cpu=%zu gpu=%d", step + 1,
                              cpu_fills.size(), n_fills);
            }
            if (parity_ok && n_fills > 0) {
                std::vector<hf::MoeCacheFill> gpu_fills(static_cast<size_t>(n_fills));
                CUDA_OK(cudaMemcpy(gpu_fills.data(), cache.d_fills(),
                                   sizeof(hf::MoeCacheFill) * static_cast<size_t>(n_fills),
                                   cudaMemcpyDeviceToHost));
                for (int i = 0; i < n_fills; ++i) {
                    if (std::memcmp(&cpu_fills[static_cast<size_t>(i)],
                                    &gpu_fills[static_cast<size_t>(i)],
                                    sizeof(hf::MoeCacheFill)) != 0) {
                        parity_ok = false;
                        std::snprintf(first_fail, sizeof(first_fail),
                                      "step %d: fill[%d] mismatch", step + 1, i);
                        break;
                    }
                }
            }

            hf::MoeCacheStats gpu_stats = cache.read_stats_sync(compute);
            const hf::MoeCacheStats& cpu_stats = cpu.stats();
            if (parity_ok && (gpu_stats.total_lookups != cpu_stats.total_lookups ||
                              gpu_stats.total_hits != cpu_stats.total_hits ||
                              gpu_stats.total_misses != cpu_stats.total_misses ||
                              gpu_stats.total_evictions != cpu_stats.total_evictions ||
                              gpu_stats.total_bytes_h2d == 0)) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: stats mismatch hits(%llu/%llu) misses(%llu/%llu) "
                              "evict(%llu/%llu) h2d=%llu",
                              step + 1,
                              (unsigned long long)cpu_stats.total_hits,
                              (unsigned long long)gpu_stats.total_hits,
                              (unsigned long long)cpu_stats.total_misses,
                              (unsigned long long)gpu_stats.total_misses,
                              (unsigned long long)cpu_stats.total_evictions,
                              (unsigned long long)gpu_stats.total_evictions,
                              (unsigned long long)gpu_stats.total_bytes_h2d);
            }
            if (!parity_ok) {
                CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
                CUDA_OK(cudaFree(const_cast<float*>(d_w)));
                break;
            }
        }

        CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
        CUDA_OK(cudaFree(const_cast<float*>(d_w)));
    }

    CHECK(parity_ok, first_fail[0] ? first_fail : "500-step CPU/GPU parity");
    if (!parity_ok) std::printf("    %s\n", first_fail);

    CUDA_OK(cudaFree(d_bank));
    CUDA_OK(cudaStreamDestroy(compute));
    cache.release();
    store.release();
}

// ---------------------------------------------------------------------------
// Test 2: warm N_slots=8, then M=1, K=8 with 4 misses BEFORE 4 hits!
// Asserts two-phase pre-pinning + miss pinning keep all 8 experts in 8 distinct
// slots simultaneously without same-layer eviction clobbering.
// ---------------------------------------------------------------------------
void test_gpu_same_layer_no_clobber() {
    std::printf("[test_gpu_same_layer_no_clobber]\n");
    const int L = 2, E = 16, N_slots = 8;
    const size_t copy_bytes = 256;

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (no-clobber)");

    hf::MoeCacheConfig cfg;
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = N_slots;
    cfg.fill_ctas = 4;

    const size_t bank_bytes = 3 * static_cast<size_t>(N_slots) * copy_bytes;
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));

    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, /*device_id=*/0);

    cudaStream_t compute = nullptr;
    CUDA_OK(cudaStreamCreate(&compute));

    // Step 1 (Warm): fill all 8 slots with layer 0 experts {0..7}.
    // After book: LRU order in class 0 is MRU {7,6,5,4,3,2,1,0} LRU (so 0..3 are coldest!).
    {
        std::vector<int32_t> warm_ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> warm_w(8, 0.125f);
        const int32_t* d_ids = nullptr;
        const float* d_w = nullptr;
        upload_routing(warm_ids, warm_w, &d_ids, &d_w);
        cache.launch_assign(0, d_ids, d_w, /*M=*/1, /*K=*/8, compute);
        cache.launch_book_async(compute);
        cache.wait_book_ready(compute);
        CUDA_OK(cudaStreamSynchronize(compute));
        CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
        CUDA_OK(cudaFree(const_cast<float*>(d_w)));
    }

    // Step 2 (Adversarial 4 misses + 4 coldest hits): misses {8,9,10,11} come FIRST,
    // hits {0,1,2,3} (the coldest slots!) come AFTER. Without two-phase pre-pinning,
    // misses {8..11} would evict {0..3} before {0..3} were seen!
    std::vector<int32_t> ids = {8, 9, 10, 11, 0, 1, 2, 3};
    std::vector<float> w(8, 0.125f);
    const int32_t* d_ids = nullptr;
    const float* d_w = nullptr;
    upload_routing(ids, w, &d_ids, &d_w);

    cache.launch_assign(0, d_ids, d_w, /*M=*/1, /*K=*/8, compute);
    cache.launch_book_async(compute);
    cache.wait_book_ready(compute);
    CUDA_OK(cudaStreamSynchronize(compute));

    std::vector<int32_t> gpu_map(static_cast<size_t>(L) * E);
    CUDA_OK(cudaMemcpy(gpu_map.data(), cache.d_map(),
                       sizeof(int32_t) * static_cast<size_t>(L) * E,
                       cudaMemcpyDeviceToHost));
    bool distinct = true;
    bool seen[8] = {false};
    for (int e : ids) {
        int32_t s = gpu_map[static_cast<size_t>(0) * E + e];
        if (s < 0 || s >= N_slots || seen[s]) { distinct = false; break; }
        seen[s] = true;
    }
    CHECK(distinct, "4 misses + 4 trailing hits occupy all 8 distinct slots without clobber");

    hf::MoeCacheDispatchList gpu_hits, gpu_misses;
    CUDA_OK(cudaMemcpy(&gpu_hits, cache.d_hit_list(), sizeof(gpu_hits), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&gpu_misses, cache.d_miss_list(), sizeof(gpu_misses), cudaMemcpyDeviceToHost));
    CHECK(gpu_hits.num_unique == 4 && gpu_hits.num_pairs == 4, "4 hits in hit_list");
    CHECK(gpu_misses.num_unique == 4 && gpu_misses.num_pairs == 4, "4 misses in miss_list");

    // Step 3 (CUDA Graph multi-stream capture + replay):
    // Capture assign (compute) + forked fill (stream_fill) + forked book (stream_book)
    // + joins (wait_gu_ready, wait_down_ready, wait_book_ready) into ONE CUDA graph
    // and replay it twice with zero CPU sync inside replay.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal));
    cache.launch_assign(1, d_ids, d_w, /*M=*/1, /*K=*/8, compute);
    cache.launch_fill_async(compute);
    cache.launch_book_async(compute);
    cache.wait_gu_ready(compute);
    cache.wait_down_ready(compute);
    cache.wait_book_ready(compute);
    CUDA_OK(cudaStreamEndCapture(compute, &graph));
    CHECK(graph != nullptr, "assign+fill+book multi-stream graph captured");
    if (graph) {
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK(exec != nullptr, "assign+fill+book graph instantiated");
        if (exec) {
            CUDA_OK(cudaGraphLaunch(exec, compute));
            CUDA_OK(cudaGraphLaunch(exec, compute));
            CUDA_OK(cudaStreamSynchronize(compute));
            hf::MoeCacheStats st = cache.read_stats_sync(compute);
            // Step 1 (8 misses) + Step 2 (4 hits + 4 misses) + Replay 1 (8 misses on layer 1)
            // + Replay 2 (8 hits on layer 1!) => total_hits = 12, total_misses = 20.
            CHECK(st.total_hits == 12 && st.total_misses == 20,
                  "graph replay mutates state: replay 1 = 8 misses, replay 2 = 8 hits");
        }
        if (exec) CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
    CUDA_OK(cudaFree(const_cast<float*>(d_w)));
    CUDA_OK(cudaFree(d_bank));
    CUDA_OK(cudaStreamDestroy(compute));
    cache.release();
    store.release();
}

}  // namespace

int main() {
    test_gpu_batch_dedup_parity();
    test_gpu_same_layer_no_clobber();
    if (g_failures == 0) {
        std::printf("ALL MOE CACHE GPU LRU TESTS PASSED\n");
        return 0;
    }
    std::printf("%d CHECK(S) FAILED\n", g_failures);
    return 1;
}
