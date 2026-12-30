#include "dsv41_cpu_exl3.hpp"
#include "dsv41_kernels.cuh"
#include "dsv41_weights.cuh"
#include "kernel_contract.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hf;
using namespace hf::dsv41;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* msg) {
    if (ok) { std::printf("  [ok]   %s\n", msg); ++g_pass; }
    else    { std::printf("  [FAIL] %s\n", msg); ++g_fail; }
    std::fflush(stdout);
}

static void calc_metrics(const float* a, const float* b, size_t n, double& cos_sim, double& rel_rms) {
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i], vb = b[i], d = va - vb;
        dot += va * vb; na += va * va; nb += vb * vb; se += d * d;
    }
    cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    rel_rms = std::sqrt(se / (nb + 1e-30));
}

static std::vector<uint8_t> make_random_expert_blob(
    const Dsv41ExpertBlobLayout& lay, uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> blob(lay.total_bytes, 0);
    auto fill_tr = [&](size_t off, size_t nb) {
        for (size_t i = 0; i < nb; ++i) blob[off + i] = static_cast<uint8_t>(rng());
    };
    auto fill_sign = [&](size_t off, size_t count) {
        half* p = reinterpret_cast<half*>(blob.data() + off);
        for (size_t i = 0; i < count; ++i) {
            const float s = (rng() & 1u) ? 1.0f : -1.0f;
            const float mag = 0.5f + 0.5f * static_cast<float>((rng() >> 1) & 0xFFu) / 255.0f;
            p[i] = __float2half(s * mag);
        }
    };
    fill_tr(lay.off_w1_tr, lay.w1_tr_bytes);
    fill_tr(lay.off_w3_tr, lay.w3_tr_bytes);
    fill_tr(lay.off_w2_tr, lay.w2_tr_bytes);
    fill_sign(lay.off_w1_suh, lay.in_features);
    fill_sign(lay.off_w1_svh, lay.inter_features);
    fill_sign(lay.off_w3_suh, lay.in_features);
    fill_sign(lay.off_w3_svh, lay.inter_features);
    fill_sign(lay.off_w2_suh, lay.inter_features);
    fill_sign(lay.off_w2_svh, lay.in_features);
    return blob;
}

static void run_gpu_expert_ref(
    const Dsv41ExpertBlobLayout& lay, const uint8_t* h_blob,
    const half* h_x_f16, const int32_t* rows, const float* wts, int M,
    int T, int H, float swiglu_limit, float* h_y_accum
) {
    const int inter = lay.inter_features;
    uint8_t* d_blob = nullptr; half *d_x = nullptr, *d_ih = nullptr;
    float *d_g = nullptr, *d_u = nullptr, *d_y = nullptr; void* d_scr = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_blob, lay.total_bytes));
    HF_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * H * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_ih, static_cast<size_t>(M) * inter * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_g, static_cast<size_t>(M) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_u, static_cast<size_t>(M) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * H * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_scr, 32ULL << 20));

    HF_CUDA_CHECK(cudaMemcpy(d_blob, h_blob, lay.total_bytes, cudaMemcpyHostToDevice));
    std::vector<half> x_gather(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        std::memcpy(x_gather.data() + static_cast<size_t>(m) * H,
                    h_x_f16 + static_cast<size_t>(rows[m]) * H, static_cast<size_t>(H) * sizeof(half));
    }
    HF_CUDA_CHECK(cudaMemcpy(d_x, x_gather.data(), x_gather.size() * sizeof(half), cudaMemcpyHostToDevice));

    Exl3Linear w1, w3, w2;
    lay.build_views(d_blob, w1, w3, w2);
    launch_exl3_linear(d_x, d_scr, w1, d_g, nullptr, M, nullptr);
    launch_exl3_linear(d_x, d_scr, w3, d_u, nullptr, M, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hg(static_cast<size_t>(M) * inter), hu(static_cast<size_t>(M) * inter);
    HF_CUDA_CHECK(cudaMemcpy(hg.data(), d_g, hg.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(hu.data(), d_u, hu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<half> hih(static_cast<size_t>(M) * inter);
    for (size_t i = 0; i < hih.size(); ++i) {
        const float gv = std::min(hg[i], swiglu_limit);
        const float uv = std::max(-swiglu_limit, std::min(swiglu_limit, hu[i]));
        hih[i] = __float2half((gv / (1.0f + std::exp(-gv))) * uv);
    }
    HF_CUDA_CHECK(cudaMemcpy(d_ih, hih.data(), hih.size() * sizeof(half), cudaMemcpyHostToDevice));
    launch_exl3_linear(d_ih, d_scr, w2, d_y, nullptr, M, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hy(static_cast<size_t>(M) * H);
    HF_CUDA_CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        float* dst = h_y_accum + static_cast<size_t>(rows[m]) * H;
        const float* src = hy.data() + static_cast<size_t>(m) * H;
        for (int i = 0; i < H; ++i) dst[i] += wts[m] * src[i];
    }
    (void)T;
    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_ih); cudaFree(d_g); cudaFree(d_u); cudaFree(d_y); cudaFree(d_scr);
}

int main() {
    std::printf("== test_dsv41_cpu_tp4_cold ==\n");
    HF_CUDA_CHECK(cudaSetDevice(0));

    constexpr int H = 5120;
    constexpr int T = 8;
    constexpr float kLim = 10.0f;

    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<half> h_x_f16(static_cast<size_t>(T) * H);
    for (auto& v : h_x_f16) v = __float2half(nd(rng));

    Dsv41CpuExl3Pool pool;
    pool.init(0, /*avoid_tp4_rank_cores=*/true);
    check(pool.active() && pool.num_threads() >= 1, "Dsv41CpuExl3Pool initialized with physical cores");

    // 1. Single-shard parity across bit-widths (3.0 bpw & 2.5 bpw), TP4 shard widths (768 & 384), and M=1..6
    struct Case { int bits; int inter; int M; uint64_t seed; };
    const Case cases[] = {
        { 3,  768, 1, 101 },
        { 3,  768, 2, 102 },
        { 3,  768, 4, 103 },
        { 3,  768, 6, 104 },
        { 25, 768, 1, 201 },
        { 25, 768, 2, 202 },
        { 25, 768, 4, 203 },
        { 3,  384, 1, 301 },
        { 3,  384, 2, 302 },
        { 25, 384, 1, 401 },
        { 25, 384, 2, 402 },
    };
    for (const auto& tc : cases) {
        const auto lay = Dsv41ExpertBlobLayout::make(H, tc.inter, tc.bits, tc.bits, tc.bits);
        auto blob = make_random_expert_blob(lay, tc.seed);
        Dsv41DenseLayerWeights lw;
        lw.layer_id = 0;
        lw.num_experts = 1;
        lw.expert_layout = lay;
        lw.expert_host_ptrs = { blob.data() };

        Tp4ColdShardTask task{};
        task.lw = &lw;
        task.expert_id = 0;
        task.M = tc.M;
        for (int m = 0; m < tc.M; ++m) {
            task.rows[m] = (m * 3 + 1) % T;
            task.wts[m] = 0.25f + 0.15f * m;
        }
        std::vector<float> y_cpu(static_cast<size_t>(T) * H, 123.0f);
        std::vector<float> y_gpu(static_cast<size_t>(T) * H, 0.0f);

        pool.run_tp4_cold_shards(&task, 1, h_x_f16.data(), T, H, kLim, y_cpu.data(), /*accumulate=*/false);
        run_gpu_expert_ref(lay, blob.data(), h_x_f16.data(), task.rows, task.wts, tc.M, T, H, kLim, y_gpu.data());

        double cos_s = 0.0, rrms = 0.0;
        calc_metrics(y_cpu.data(), y_gpu.data(), y_cpu.size(), cos_s, rrms);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "CPU vs GPU shard parity (bits=%d, inter=%d, M=%d): cos=%.6f rel_rms=%.6f",
                      tc.bits, tc.inter, tc.M, cos_s, rrms);
        check(cos_s > 0.9999 && rrms < 0.0025, msg);
    }

    // 2. Heterogeneous async multi-shard batch (mixing 3.0bpw/768 + 2.5bpw/384 + 3.0bpw/384 + 2.5bpw/768)
    {
        auto lay0 = Dsv41ExpertBlobLayout::make(H, 768, 3,  3,  3);
        auto lay1 = Dsv41ExpertBlobLayout::make(H, 384, 25, 25, 25);
        auto lay2 = Dsv41ExpertBlobLayout::make(H, 768, 25, 25, 25);
        auto lay3 = Dsv41ExpertBlobLayout::make(H, 384, 3,  3,  3);
        auto b0 = make_random_expert_blob(lay0, 501);
        auto b1 = make_random_expert_blob(lay1, 502);
        auto b2 = make_random_expert_blob(lay2, 503);
        auto b3 = make_random_expert_blob(lay3, 504);

        Dsv41DenseLayerWeights lw[4];
        const Dsv41ExpertBlobLayout lays[4] = { lay0, lay1, lay2, lay3 };
        const uint8_t* ptrs[4] = { b0.data(), b1.data(), b2.data(), b3.data() };
        for (int i = 0; i < 4; ++i) {
            lw[i].layer_id = i; lw[i].num_experts = 1;
            lw[i].expert_layout = lays[i]; lw[i].expert_host_ptrs = { ptrs[i] };
        }
        Tp4ColdShardTask tasks[4] = {};
        tasks[0] = { &lw[0], 0, 1, {0}, {0.4f} };
        tasks[1] = { &lw[1], 0, 2, {0, 3}, {0.6f, 0.3f} };
        tasks[2] = { &lw[2], 0, 3, {1, 3, 5}, {0.5f, 0.2f, 0.8f} };
        tasks[3] = { &lw[3], 0, 1, {5}, {0.7f} };

        std::vector<float> y_cpu(static_cast<size_t>(T) * H, 0.0f);
        std::vector<float> y_gpu(static_cast<size_t>(T) * H, 0.0f);
        pool.dispatch_tp4_cold_shards(tasks, 4, h_x_f16.data(), T, H, kLim, y_cpu.data(), false);
        for (int i = 0; i < 4; ++i) {
            run_gpu_expert_ref(lays[i], ptrs[i], h_x_f16.data(), tasks[i].rows, tasks[i].wts, tasks[i].M, T, H, kLim, y_gpu.data());
        }
        pool.wait_tp4_cold_shards();

        double cos_s = 0.0, rrms = 0.0;
        calc_metrics(y_cpu.data(), y_gpu.data(), y_cpu.size(), cos_s, rrms);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Heterogeneous async 4-shard TP4 batch: cos=%.6f rel_rms=%.6f", cos_s, rrms);
        check(cos_s > 0.9999 && rrms < 0.0025, msg);
    }

    // 3. Hybrid launch_dsv41_moe_dev_drain_cold(cpu_skip_mask) + CPU pool split parity & LRU non-pollution
    {
        constexpr int inter = 768;
        const auto lay = Dsv41ExpertBlobLayout::make(H, inter, 3, 3, 3);
        std::vector<std::vector<uint8_t>> blobs(4);
        Dsv41DenseLayerWeights lw;
        lw.layer_id = 3;
        lw.num_experts = 4;
        lw.expert_layout = lay;
        lw.expert_host_ptrs.resize(4);
        for (int e = 0; e < 4; ++e) {
            blobs[e] = make_random_expert_blob(lay, 700 + e);
            lw.expert_host_ptrs[e] = blobs[e].data();
        }

        Dsv41DeviceWorkspace ws;
        ws.init_engine(0, 32, 32);
        ws.init_lru(lay.total_bytes * 16, lay.total_bytes);
        ws.init_dev_moe();

        half* d_x = nullptr;
        float* d_out_split = nullptr;
        float* d_out_full = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * H * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_split, static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_full, static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_x, h_x_f16.data(), static_cast<size_t>(T) * H * sizeof(half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemset(d_out_split, 0, static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemset(d_out_full, 0, static_cast<size_t>(T) * H * sizeof(float)));

        // Populate synthetic 4-miss packet: exp 0 (M=1, CPU), exp 1 (M=2, GPU), exp 2 (M=1, CPU), exp 3 (M=1, GPU)
        auto fill_miss = [&]() {
            std::memset(ws.h_moe_miss, 0, sizeof(Dsv41DevMoeMiss));
            ws.h_moe_miss->miss_cnt = 4;
            ws.h_moe_miss->miss_exp[0] = 0; ws.h_moe_miss->miss_off[0] = 0;
            ws.h_moe_miss->miss_exp[1] = 1; ws.h_moe_miss->miss_off[1] = 1;
            ws.h_moe_miss->miss_exp[2] = 2; ws.h_moe_miss->miss_off[2] = 3;
            ws.h_moe_miss->miss_exp[3] = 3; ws.h_moe_miss->miss_off[3] = 4;
            ws.h_moe_miss->miss_off[4] = 5;
            ws.h_moe_miss->miss_rows[0] = 0; ws.h_moe_miss->miss_wts[0] = 0.5f;
            ws.h_moe_miss->miss_rows[1] = 0; ws.h_moe_miss->miss_wts[1] = 0.4f;
            ws.h_moe_miss->miss_rows[2] = 2; ws.h_moe_miss->miss_wts[2] = 0.6f;
            ws.h_moe_miss->miss_rows[3] = 2; ws.h_moe_miss->miss_wts[3] = 0.3f;
            ws.h_moe_miss->miss_rows[4] = 5; ws.h_moe_miss->miss_wts[4] = 0.8f;
        };

        // Run A: 100% GPU drain_cold
        fill_miss();
        launch_dsv41_moe_dev_drain_cold(ws, lw, d_x, H, inter, kLim, d_out_full, ws.compute_stream, nullptr, true);
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.compute_stream));

        // Reset LRU and Run B: Hybrid split (exp 0 & 2 on CPU, exp 1 & 3 on GPU)
        ws.lru.clear();
        fill_miss();
        uint8_t skip[4] = { 1, 0, 1, 0 };
        Tp4ColdShardTask ctasks[2] = {};
        ctasks[0] = { &lw, 0, 1, {0}, {0.5f} };
        ctasks[1] = { &lw, 2, 1, {2}, {0.3f} };
        std::vector<float> y_cpu_part(static_cast<size_t>(T) * H, 0.0f);
        pool.dispatch_tp4_cold_shards(ctasks, 2, h_x_f16.data(), T, H, kLim, y_cpu_part.data(), false);
        launch_dsv41_moe_dev_drain_cold(ws, lw, d_x, H, inter, kLim, d_out_split, ws.compute_stream, skip, true);
        pool.wait_tp4_cold_shards();
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.compute_stream));

        check(ws.lru.peek_slot(3, 0) < 0 && ws.lru.peek_slot(3, 2) < 0,
              "CPU-skipped cold experts do NOT pollute GPU LRU cache");
        check(ws.lru.peek_slot(3, 1) >= 0 && ws.lru.peek_slot(3, 3) >= 0,
              "GPU-assigned cold experts ARE admitted to GPU LRU cache");

        std::vector<float> y_full(static_cast<size_t>(T) * H), y_hybrid(static_cast<size_t>(T) * H);
        HF_CUDA_CHECK(cudaMemcpy(y_full.data(), d_out_full, y_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(y_hybrid.data(), d_out_split, y_hybrid.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < y_hybrid.size(); ++i) y_hybrid[i] += y_cpu_part[i];

        double cos_s = 0.0, rrms = 0.0;
        calc_metrics(y_hybrid.data(), y_full.data(), y_full.size(), cos_s, rrms);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Hybrid drain_cold + CPU split vs 100%% GPU: cos=%.6f rel_rms=%.6f", cos_s, rrms);
        check(cos_s > 0.9999 && rrms < 0.0025, msg);

        cudaFree(d_x); cudaFree(d_out_split); cudaFree(d_out_full);
        ws.release();
    }

    // 4. NEF-06 Prefill Hybrid CPU+GPU parity via launch_dsv41_moe_forward + Dsv41PrefillColdHook (T=128, M<=6)
    {
        const int T = 128, H = 5120, inter = 768, E = 16, top_k = 2;
        const auto lay = Dsv41ExpertBlobLayout::make(H, inter, 3, 3, 3);
        const auto sh_lay = Dsv41ExpertBlobLayout::make(H, inter, 3, 3, 3);
        std::vector<std::vector<uint8_t>> blobs(E);
        std::vector<uint8_t> sh_blob = make_random_expert_blob(sh_lay, 888);
        uint8_t* d_sh_blob = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_sh_blob, sh_lay.total_bytes));
        HF_CUDA_CHECK(cudaMemcpy(d_sh_blob, sh_blob.data(), sh_lay.total_bytes, cudaMemcpyHostToDevice));

        Dsv41DenseLayerWeights lw;
        lw.layer_id = 7;
        lw.num_experts = E;
        lw.expert_layout = lay;
        sh_lay.build_views(d_sh_blob, lw.shared_w1, lw.shared_w3, lw.shared_w2);
        lw.expert_vram_ptrs.assign(E, nullptr);
        lw.expert_host_ptrs.resize(E);
        for (int e = 0; e < E; ++e) {
            blobs[e] = make_random_expert_blob(lay, 900 + e);
            lw.expert_host_ptrs[e] = blobs[e].data();
        }

        std::mt19937 rng4(2026);
        std::normal_distribution<float> nd4(0.0f, 0.35f);
        std::vector<half> hx(static_cast<size_t>(T) * H);
        for (auto& v : hx) v = __float2half_rn(nd4(rng4));
        // Route tokens so experts 0..7 get small M (2..4 tokens each -> CPU), experts 8..15 get larger M (GPU)
        std::vector<int32_t> h_idx(T * top_k);
        std::vector<float> h_wts(T * top_k);
        for (int t = 0; t < T; ++t) {
            if (t < 24) {
                h_idx[t * 2 + 0] = t % 8;        // 3 tokens each on exp 0..7
                h_idx[t * 2 + 1] = 8 + (t % 8);
            } else {
                h_idx[t * 2 + 0] = 8 + (t % 8);
                h_idx[t * 2 + 1] = 8 + ((t + 3) % 8);
            }
            h_wts[t * 2 + 0] = 0.55f;
            h_wts[t * 2 + 1] = 0.45f;
        }

        Dsv41DeviceWorkspace ws;
        ws.init_engine(0, T, 64);
        ws.init_lru(lay.total_bytes * 16, lay.total_bytes);

        half* d_x = nullptr;
        int32_t* d_idx = nullptr;
        float* d_wts = nullptr;
        float* d_out_gpu = nullptr;
        float* d_out_hyb = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_x, hx.size() * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_gpu, static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_hyb, static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Run A: 100% GPU prefill MoE
        launch_dsv41_moe_forward(ws, lw, d_x, d_idx, d_wts, T, H, inter, top_k, kLim, d_out_gpu, ws.compute_stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.compute_stream));

        // Run B: Hybrid prefill MoE via Dsv41PrefillColdHook (offload M <= 4 experts 0..7 to CPU)
        ws.lru.clear();
        std::vector<float> y_cpu_pf(static_cast<size_t>(T) * H, 0.0f);
        struct HookCtx {
            Dsv41DeviceWorkspace* ws;
            const Dsv41DenseLayerWeights* lw;
            Dsv41CpuExl3Pool* pool;
            const half* hx;
            float* hy;
            int T, H;
            float lim;
            int n_offloaded = 0;
        } hctx{&ws, &lw, &pool, hx.data(), y_cpu_pf.data(), T, H, kLim, 0};

        Dsv41PrefillColdHook hook;
        hook.ctx = &hctx;
        hook.on_cold_ready = [](void* p, int n_cold, uint8_t* skip_cold) {
            auto* c = static_cast<HookCtx*>(p);
            std::vector<Tp4ColdShardTask> tasks;
            for (int ci = 0; ci < n_cold; ++ci) {
                const int e = c->ws->cpu_cold_list[ci];
                const int mc = c->ws->cpu_counts[e];
                if (mc <= 4) {
                    skip_cold[ci] = 1;
                    Tp4ColdShardTask tk;
                    tk.lw = c->lw;
                    tk.expert_id = e;
                    tk.M = mc;
                    const int off0 = c->ws->cpu_offs[e];
                    for (int i = 0; i < mc; ++i) {
                        tk.rows[i] = c->ws->h_moe_rows_flat[off0 + i];
                        tk.wts[i]  = c->ws->h_moe_wts_flat[off0 + i];
                    }
                    tasks.push_back(tk);
                }
            }
            c->n_offloaded = static_cast<int>(tasks.size());
            if (!tasks.empty()) {
                c->pool->dispatch_tp4_cold_shards(tasks.data(), static_cast<int>(tasks.size()),
                                                  c->hx, c->T, c->H, c->lim, c->hy, false);
            }
        };

        launch_dsv41_moe_forward(ws, lw, d_x, d_idx, d_wts, T, H, inter, top_k, kLim, d_out_hyb, ws.compute_stream, hook);
        pool.wait_tp4_cold_shards();
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.compute_stream));

        check(hctx.n_offloaded == 8, "NEF-06 hook offloaded all 8 small-M (M=3) cold experts to CPU");
        bool cpu_clean = true, gpu_loaded = true;
        for (int e = 0; e < 8; ++e) if (ws.lru.peek_slot(7, e) >= 0) cpu_clean = false;
        for (int e = 8; e < 16; ++e) if (ws.lru.peek_slot(7, e) < 0) gpu_loaded = false;
        check(cpu_clean, "NEF-06 CPU-offloaded prefill experts do NOT pollute GPU LRU");
        check(gpu_loaded, "NEF-06 GPU-assigned prefill experts ARE cached in GPU LRU");

        std::vector<float> yg(static_cast<size_t>(T) * H), yh(static_cast<size_t>(T) * H);
        HF_CUDA_CHECK(cudaMemcpy(yg.data(), d_out_gpu, yg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(yh.data(), d_out_hyb, yh.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < yh.size(); ++i) yh[i] += y_cpu_pf[i];

        double cos_p = 0.0, rrms_p = 0.0;
        calc_metrics(yh.data(), yg.data(), yg.size(), cos_p, rrms_p);
        char msg4[160];
        std::snprintf(msg4, sizeof(msg4), "NEF-06 Hybrid prefill MoE (T=%d, 8 CPU + 8 GPU) vs 100%% GPU: cos=%.6f rel_rms=%.6f",
                      T, cos_p, rrms_p);
        check(cos_p > 0.9999 && rrms_p < 0.0025, msg4);

        cudaFree(d_sh_blob); cudaFree(d_x); cudaFree(d_idx); cudaFree(d_wts);
        cudaFree(d_out_gpu); cudaFree(d_out_hyb);
        ws.release();
    }

    pool.shutdown();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
