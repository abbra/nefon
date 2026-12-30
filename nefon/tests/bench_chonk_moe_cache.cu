// bench_chonk_moe_cache.cu — Task 9 of the In-Graph MoE Cache plan.
//
// Standalone PCIe roofline & single-CUDA-Graph Zipf-85% micro-benchmark.
// NOT registered as a default CTest so CI stays fast.
//
// Default quick mode (--vram-mib 32) is safe alongside a live :8082 server.
// Full PCIe stress mode (--vram-mib 1024 --expert-kib 1536) measures real RTX 3090
// PCIe Gen4 sustained roofline for 1.5 MiB EXL3 (or 3.19 MiB MXFP4) experts.

#include "in_graph_moe_cache.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct BenchOpts {
    int    device_id   = 0;
    size_t vram_mib    = 32;
    size_t expert_kib  = 1536;  // 1.5 MiB EXL3 default (512 KiB x 3 tensors)
    int    layers      = 48;
    int    experts     = 128;
    int    topk        = 8;
    int    steps       = 40;
    int    warmup      = 20;
    double zipf_s      = 1.15;  // yields ~85% hit rate at moderate cache fill
};

BenchOpts parse_args(int argc, char** argv) {
    BenchOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--device")          o.device_id  = std::atoi(next());
        else if (a == "--vram-mib")   o.vram_mib   = static_cast<size_t>(std::stoull(next()));
        else if (a == "--expert-kib") o.expert_kib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--layers")     o.layers     = std::atoi(next());
        else if (a == "--experts")    o.experts    = std::atoi(next());
        else if (a == "--topk")       o.topk       = std::atoi(next());
        else if (a == "--steps")      o.steps      = std::atoi(next());
        else if (a == "--warmup")     o.warmup     = std::atoi(next());
        else if (a == "--zipf-s")     o.zipf_s     = std::atof(next());
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: bench_chonk_moe_cache [--vram-mib 32] [--expert-kib 1536] "
                        "[--layers 48] [--experts 128] [--topk 8] [--steps 40] [--device 0]\n");
            std::exit(0);
        }
    }
    return o;
}

#define CUDA_OK(call)                                                            \
    do {                                                                         \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",               \
                         __FILE__, __LINE__, #call, cudaGetErrorString(_e));     \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// 1. Measure __ldcs fill kernel bandwidth (2, 4, 6, 8 CTAs) vs cudaMemcpyAsync H2D,
//    plus n_fills == 0 early-exit latency.
void bench_pcie_roofline(const BenchOpts& o) {
    // Size each tensor as expert_kib/3 KiB (256B-aligned), clamped so 16 slots fit inside vram_mib.
    size_t per_tensor_bytes = hf::align_up((o.expert_kib * 1024ULL) / 3ULL, 256);
    const int kBatchFills = 8;
    const size_t max_bank = (o.vram_mib << 20) / 2;  // leave headroom for graph bench
    if (per_tensor_bytes * 3ULL * kBatchFills > max_bank) {
        per_tensor_bytes = hf::align_up(max_bank / (3ULL * kBatchFills), 256);
    }
    const size_t expert_bytes = per_tensor_bytes * 3ULL;

    const hf::MappedExpertLayout lay = hf::MappedExpertLayout::make(
        /*L=*/1, /*E=*/kBatchFills, per_tensor_bytes, per_tensor_bytes, per_tensor_bytes);
    hf::MappedHostExpertStore store;
    if (!store.init(o.device_id, lay)) {
        std::fprintf(stderr, "MappedHostExpertStore::init failed in roofline bench\n");
        std::exit(1);
    }
    // Touch pages so Linux faults all 2 MB HugePages before timing.
    for (int e = 0; e < kBatchFills; ++e) {
        std::memset(store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate), 0x11 + e, per_tensor_bytes);
        std::memset(store.host_expert_ptr(0, e, hf::MoeTensorKind::Up),   0x22 + e, per_tensor_bytes);
        std::memset(store.host_expert_ptr(0, e, hf::MoeTensorKind::Down), 0x33 + e, per_tensor_bytes);
    }

    const size_t bank_each = static_cast<size_t>(kBatchFills) * lay.gate_stride;
    uint8_t *d_g = nullptr, *d_u = nullptr, *d_d = nullptr;
    CUDA_OK(cudaMalloc(&d_g, bank_each));
    CUDA_OK(cudaMalloc(&d_u, bank_each));
    CUDA_OK(cudaMalloc(&d_d, bank_each));

    hf::MoeCacheFill* d_fills = nullptr;
    int32_t* d_n_fills = nullptr;
    CUDA_OK(cudaMalloc(&d_fills, kBatchFills * sizeof(hf::MoeCacheFill)));
    CUDA_OK(cudaMalloc(&d_n_fills, sizeof(int32_t)));

    std::vector<hf::MoeCacheFill> h_fills(kBatchFills);
    for (int i = 0; i < kBatchFills; ++i) {
        h_fills[i] = {i, 0, i, 0};
    }
    CUDA_OK(cudaMemcpy(d_fills, h_fills.data(), kBatchFills * sizeof(hf::MoeCacheFill), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_n_fills, &kBatchFills, sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    cudaEvent_t t0 = nullptr, t1 = nullptr, ev_gu = nullptr, ev_dn = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_OK(cudaEventCreate(&t0));
    CUDA_OK(cudaEventCreate(&t1));
    CUDA_OK(cudaEventCreateWithFlags(&ev_gu, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&ev_dn, cudaEventDisableTiming));

    const int iters = (expert_bytes >= (1ULL << 20)) ? 60 : 120;
    const double total_bytes = static_cast<double>(iters) * kBatchFills * expert_bytes;

    std::printf("\n[1] PCIe H2D Roofline (expert=%.1f KiB x %d fills/iter, zero_copy=%s)\n",
                double(expert_bytes) / 1024.0, kBatchFills,
                store.zero_copy_mapped() ? "ON" : "OFF");

    // 1a. Baseline cudaMemcpyAsync H2D from pinned/mapped host slab.
    for (int w = 0; w < 5; ++w) {
        for (int e = 0; e < kBatchFills; ++e) {
            CUDA_OK(cudaMemcpyAsync(d_g + e * lay.gate_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_u + e * lay.up_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Up),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_d + e * lay.down_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Down),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaEventRecord(t0, stream));
    for (int it = 0; it < iters; ++it) {
        for (int e = 0; e < kBatchFills; ++e) {
            CUDA_OK(cudaMemcpyAsync(d_g + e * lay.gate_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_u + e * lay.up_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Up),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_d + e * lay.down_stride, store.host_expert_ptr(0, e, hf::MoeTensorKind::Down),
                                    per_tensor_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    CUDA_OK(cudaEventRecord(t1, stream));
    CUDA_OK(cudaEventSynchronize(t1));
    float ms_memcpy = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_memcpy, t0, t1));
    const double gbps_memcpy = total_bytes / (ms_memcpy * 1e6);
    std::printf("  cudaMemcpyAsync (DMA engine) : %6.2f GB/s  (%.3f ms / %d fills)\n",
                gbps_memcpy, ms_memcpy / iters, kBatchFills);

    // 1b. Zero-copy __ldcs streaming kernel across 2, 4, 6, 8 CTAs.
    for (int ctas : {2, 4, 6, 8}) {
        for (int w = 0; w < 5; ++w) {
            hf::launch_moe_cache_fill_split_join(
                store, d_g, d_u, d_d, d_fills, d_n_fills, ctas,
                stream, ev_gu, ev_dn);
        }
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaEventRecord(t0, stream));
        for (int it = 0; it < iters; ++it) {
            hf::launch_moe_cache_fill_split_join(
                store, d_g, d_u, d_d, d_fills, d_n_fills, ctas,
                stream, ev_gu, ev_dn);
        }
        CUDA_OK(cudaEventRecord(t1, stream));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms_ldcs = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_ldcs, t0, t1));
        const double gbps_ldcs = total_bytes / (ms_ldcs * 1e6);
        std::printf("  __ldcs fill (%d CTAs)         : %6.2f GB/s  (%.3f ms / %d fills, %.2fx vs memcpy)\n",
                    ctas, gbps_ldcs, ms_ldcs / iters, kBatchFills, gbps_ldcs / std::max(gbps_memcpy, 1e-9));
    }

    // 1c. n_fills == 0 early-exit latency.
    const int32_t zero = 0;
    CUDA_OK(cudaMemcpy(d_n_fills, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    const int z_iters = 500;
    for (int w = 0; w < 20; ++w) {
        hf::launch_moe_cache_fill_split_join(
            store, d_g, d_u, d_d, d_fills, d_n_fills, 4,
            stream, ev_gu, ev_dn);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaEventRecord(t0, stream));
    for (int it = 0; it < z_iters; ++it) {
        hf::launch_moe_cache_fill_split_join(
            store, d_g, d_u, d_d, d_fills, d_n_fills, 4,
            stream, ev_gu, ev_dn);
    }
    CUDA_OK(cudaEventRecord(t1, stream));
    CUDA_OK(cudaEventSynchronize(t1));
    float ms_zero = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_zero, t0, t1));
    std::printf("  n_fills == 0 early-exit      : %6.2f us/layer (4 CTAs)\n",
                (ms_zero * 1000.0) / z_iters);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaEventDestroy(ev_gu);
    cudaEventDestroy(ev_dn);
    cudaStreamDestroy(stream);
    cudaFree(d_g);
    cudaFree(d_u);
    cudaFree(d_d);
    cudaFree(d_fills);
    cudaFree(d_n_fills);
    store.release();
}

// 2. 48-layer simulated Zipf-85% single-CUDA-Graph decode latency benchmark.
void bench_single_graph_zipf(const BenchOpts& o) {
    const int L = o.layers;
    const int E = o.experts;
    const int K = o.topk;
    const size_t bank_budget = std::max<size_t>(16ULL << 20, (o.vram_mib << 20) * 3 / 4);

    // Choose tensor size & slot count so we always get enough slots for realistic Zipf hit rate
    // (at least ~35% of L*E total experts in quick mode, or exact expert_kib in large-VRAM mode).
    size_t per_tensor_bytes = hf::align_up((o.expert_kib * 1024ULL) / 3ULL, 256);
    int num_slots = static_cast<int>(bank_budget / (per_tensor_bytes * 3ULL));
    const int min_interesting_slots = std::min(L * E / 2, std::max(L * K * 2, 512));
    if (num_slots < min_interesting_slots) {
        // Quick --vram-mib 32 mode: scale per-expert blob down so all 48 layers fit cleanly.
        per_tensor_bytes = hf::align_up(bank_budget / (3ULL * static_cast<size_t>(min_interesting_slots)), 256);
        per_tensor_bytes = std::max<size_t>(per_tensor_bytes, 4096);
        num_slots = static_cast<int>(bank_budget / (per_tensor_bytes * 3ULL));
    }
    num_slots = std::min(num_slots, L * E);
    const size_t expert_bytes = per_tensor_bytes * 3ULL;

    const hf::MappedExpertLayout lay = hf::MappedExpertLayout::make(
        L, E, per_tensor_bytes, per_tensor_bytes, per_tensor_bytes);
    hf::MappedHostExpertStore store;
    if (!store.init(o.device_id, lay)) {
        std::fprintf(stderr, "MappedHostExpertStore::init failed in graph bench\n");
        std::exit(1);
    }
    // Fault host pages so Linux populates 2 MB HugePages before timing.
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            std::memset(store.host_expert_ptr(l, e, hf::MoeTensorKind::Gate), 0x1A, per_tensor_bytes);
            std::memset(store.host_expert_ptr(l, e, hf::MoeTensorKind::Up),   0x2B, per_tensor_bytes);
            std::memset(store.host_expert_ptr(l, e, hf::MoeTensorKind::Down), 0x3C, per_tensor_bytes);
        }
    }

    const size_t actual_bank_bytes =
        static_cast<size_t>(num_slots) * (lay.gate_stride + lay.up_stride + lay.down_stride);
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, actual_bank_bytes));

    hf::MoeCacheConfig cfg{};
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = num_slots;
    cfg.fill_ctas = 4;
    cfg.crf_halflife = 256.0f;
    cfg.enable_split_join = true;

    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, actual_bank_bytes, o.device_id);

    int32_t* d_all_ids = nullptr;
    float*   d_all_w   = nullptr;
    CUDA_OK(cudaMalloc(&d_all_ids, static_cast<size_t>(L) * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_all_w,   static_cast<size_t>(L) * K * sizeof(float)));

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Capture ALL L layers (assign -> fill_async + book_async -> wait_gu -> wait_down -> wait_book)
    // into ONE single static cudaGraphExec_t (0 CPU sync!).
    cache.sync_all(stream);
    cudaGraph_t graph = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    for (int l = 0; l < L; ++l) {
        cache.launch_assign(l, d_all_ids + l * K, d_all_w + l * K, 1, K, stream);
        cache.launch_fill_async(stream);
        cache.launch_book_async(stream);
        cache.wait_gu_ready(stream);
        cache.wait_down_ready(stream);
        cache.wait_book_ready(stream);
    }
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_OK(cudaGraphDestroy(graph));

    // Precompute Zipf routing distributions per layer.
    std::vector<double> cdf(E);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) {
        sum += 1.0 / std::pow(static_cast<double>(e + 1), o.zipf_s);
        cdf[e] = sum;
    }
    for (int e = 0; e < E; ++e) cdf[e] /= sum;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto gen_step = [&](std::vector<int32_t>& ids, std::vector<float>& ws) {
        ids.resize(L * K);
        ws.resize(L * K);
        for (int l = 0; l < L; ++l) {
            int picked = 0;
            while (picked < K) {
                const double u = uni(rng);
                int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < picked; ++j) {
                    if (ids[l * K + j] == e) { dup = true; break; }
                }
                if (!dup) {
                    ids[l * K + picked] = e;
                    ws[l * K + picked]  = 1.0f / static_cast<float>(K);
                    ++picked;
                }
            }
        }
    };

    std::vector<int32_t> h_ids;
    std::vector<float>   h_w;
    for (int s = 0; s < o.warmup; ++s) {
        gen_step(h_ids, h_w);
        CUDA_OK(cudaMemcpyAsync(d_all_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_all_w,   h_w.data(),   h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaGraphLaunch(exec, stream));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    const hf::MoeCacheStats st0 = cache.read_stats_sync(stream);

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CUDA_OK(cudaEventCreate(&t0));
    CUDA_OK(cudaEventCreate(&t1));
    CUDA_OK(cudaEventRecord(t0, stream));
    for (int s = 0; s < o.steps; ++s) {
        gen_step(h_ids, h_w);
        CUDA_OK(cudaMemcpyAsync(d_all_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_all_w,   h_w.data(),   h_w.size()   * sizeof(float),   cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaGraphLaunch(exec, stream));
    }
    CUDA_OK(cudaEventRecord(t1, stream));
    CUDA_OK(cudaEventSynchronize(t1));
    float ms_total = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_total, t0, t1));

    const hf::MoeCacheStats st1 = cache.read_stats_sync(stream);
    const uint64_t dhits   = st1.total_hits - st0.total_hits;
    const uint64_t dmisses = st1.total_misses - st0.total_misses;
    const uint64_t dbytes  = st1.total_bytes_h2d - st0.total_bytes_h2d;
    const double hit_rate  = (dhits + dmisses > 0) ? (double(dhits) / double(dhits + dmisses)) : 0.0;
    const double ms_per_tok = double(ms_total) / double(o.steps);
    const double h2d_mib_tok = (double(dbytes) / (1024.0 * 1024.0)) / double(o.steps);
    const double proj_tps = (ms_per_tok > 0.0) ? (1000.0 / ms_per_tok) : 0.0;

    std::printf("\n[2] %d-Layer Single-CUDA-Graph Decode (E=%d, K=%d, slots=%d/%.1f MiB, expert=%.1f KiB)\n",
                L, E, K, num_slots, double(actual_bank_bytes) / (1024.0 * 1024.0),
                double(expert_bytes) / 1024.0);
    std::printf("  Measured hit rate    : %5.2f%%  (hits=%llu, misses=%llu)\n",
                hit_rate * 100.0,
                static_cast<unsigned long long>(dhits),
                static_cast<unsigned long long>(dmisses));
    std::printf("  H2D fill traffic     : %6.2f MiB/tok\n", h2d_mib_tok);
    std::printf("  Graph replay latency : %6.3f ms/tok  (projected cache+fill ceiling: %.1f tok/s)\n",
                ms_per_tok, proj_tps);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaGraphExecDestroy(exec);
    cache.sync_all(stream);
    cudaStreamDestroy(stream);
    cache.release();
    store.release();
    cudaFree(d_bank);
    cudaFree(d_all_ids);
    cudaFree(d_all_w);
}

}  // namespace

int main(int argc, char** argv) {
    const BenchOpts o = parse_args(argc, argv);
    CUDA_OK(cudaSetDevice(o.device_id));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, o.device_id));
    std::printf("== bench_chonk_moe_cache ==\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs) | vram-mib=%zu | expert-kib=%zu\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                o.vram_mib, o.expert_kib);

    bench_pcie_roofline(o);
    bench_single_graph_zipf(o);
    std::printf("\nDONE\n");
    return 0;
}
