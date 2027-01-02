#include "ggml_quants.cuh"
#include "qwen4exp_kernels.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf;
using namespace hf::ggml_q;

__global__ void bench_raw_u4_read_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (; idx < n_u4; idx += stride) {
        const uint4 v = src[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) sink[blockIdx.x] = acc;
}

static uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return uint16_t(u >> 16);
}

static void fill_valid_quant_bytes(uint32_t type, std::vector<uint8_t>& buf, int N, int K, std::mt19937& rng) {
    const size_t rb = row_bytes(type, K);
    buf.resize(size_t(N) * rb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);
    for (auto& b : buf) b = uint8_t(byte_dist(rng));

    // Patch scale fields to finite, well-scaled fp16/bf16/f32 values so no NaN/Inf occurs
    const int bs = ggml_type_block_size(type);
    const int bb = ggml_type_block_bytes(type);
    const int nb = (K / bs);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = buf.data() + size_t(r) * rb;
        if (type == uint32_t(GgmlType::F32)) {
            float* fp = reinterpret_cast<float*>(row);
            for (int i = 0; i < K; ++i) fp[i] = f_dist(rng);
        } else if (type == uint32_t(GgmlType::F16)) {
            for (int i = 0; i < K; ++i) {
                uint16_t h = f32_to_fp16_bits(f_dist(rng));
                std::memcpy(row + i * 2, &h, 2);
            }
        } else if (type == uint32_t(GgmlType::BF16)) {
            for (int i = 0; i < K; ++i) {
                uint16_t h = f32_to_bf16_bits(f_dist(rng));
                std::memcpy(row + i * 2, &h, 2);
            }
        } else {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + size_t(b) * size_t(bb);
                const uint16_t d  = f32_to_fp16_bits(0.01f * (1.0f + f_dist(rng)));
                const uint16_t dm = f32_to_fp16_bits(0.005f * (1.0f + f_dist(rng)));
                if (type == uint32_t(GgmlType::Q6_K)) {
                    std::memcpy(blk + 208, &d, 2);
                } else if (type == uint32_t(GgmlType::Q2_K)) {
                    std::memcpy(blk + 80, &d, 2);
                    std::memcpy(blk + 82, &dm, 2);
                } else if (type == uint32_t(GgmlType::Q3_K)) {
                    std::memcpy(blk + 108, &d, 2);
                } else if (type == uint32_t(GgmlType::Q4_K) || type == uint32_t(GgmlType::Q5_K)) {
                    std::memcpy(blk + 0, &d, 2);
                    std::memcpy(blk + 2, &dm, 2);
                } else if (type == uint32_t(GgmlType::IQ1_M)) {
                    uint16_t sc[4];
                    std::memcpy(sc, blk + 48, 8);
                    sc[0] = uint16_t((sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                    sc[1] = uint16_t((sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8));
                    sc[2] = uint16_t((sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4));
                    sc[3] = uint16_t((sc[3] & 0x0FFFu) | (d & 0xF000u));
                    std::memcpy(blk + 48, sc, 8);
                } else {
                    std::memcpy(blk + 0, &d, 2);
                }
            }
        }
    }
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    const uint32_t types[] = {
        uint32_t(GgmlType::F32),
        uint32_t(GgmlType::F16),
        uint32_t(GgmlType::BF16),
        uint32_t(GgmlType::Q4_0),
        uint32_t(GgmlType::Q5_0),
        uint32_t(GgmlType::Q8_0),
        uint32_t(GgmlType::Q2_0),
        uint32_t(GgmlType::Q2_K),
        uint32_t(GgmlType::Q3_K),
        uint32_t(GgmlType::Q4_K),
        uint32_t(GgmlType::Q5_K),
        uint32_t(GgmlType::Q6_K),
        uint32_t(GgmlType::IQ4_NL),
        uint32_t(GgmlType::IQ4_XS),
        uint32_t(GgmlType::IQ3_XXS),
        uint32_t(GgmlType::IQ3_S),
        uint32_t(GgmlType::IQ2_XXS),
        uint32_t(GgmlType::IQ2_XS),
        uint32_t(GgmlType::IQ2_S),
        uint32_t(GgmlType::IQ1_S),
        uint32_t(GgmlType::IQ1_M),
    };

    const int N = 64, K = 512, M = 6;
    std::vector<float> h_x(M * K);
    for (auto& v : h_x) v = x_dist(rng);

    float *d_x = nullptr, *d_y = nullptr;
    __nv_bfloat16 *d_x_bf = nullptr, *d_w_bf = nullptr, *d_y_bf = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_x, M * K * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_y, M * N * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_x_bf, M * K * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_w_bf, N * K * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_y_bf, M * N * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    for (uint32_t t : types) {
        std::vector<uint8_t> h_w;
        fill_valid_quant_bytes(t, h_w, N, K, rng);

        void* d_w = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        HF_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        // 1. M=1 GEMV GPU vs CPU
        std::vector<float> ref_y(N), gpu_y(N);
        gemv_cpu(t, h_w.data(), h_x.data(), ref_y.data(), N, K);
        launch_ggml_gemv_f32(t, d_w, d_x, d_y, N, K, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        HF_CUDA_CHECK(cudaMemcpy(gpu_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff_m1 = 0.0f, max_ref_m1 = 1.0f;
        for (int i = 0; i < N; ++i) {
            max_diff_m1 = std::max(max_diff_m1, std::fabs(ref_y[i] - gpu_y[i]));
            max_ref_m1  = std::max(max_ref_m1,  std::fabs(ref_y[i]));
        }
        const float rel_m1 = max_diff_m1 / max_ref_m1;

        // 2. M=6 linear (dequant BF16 + cublasGemmEx) vs CPU
        launch_ggml_linear(t, d_w, d_x, d_y, M, N, K, d_x_bf, d_w_bf, size_t(N) * K, d_y_bf, cublas, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gpu_ym(M * N);
        HF_CUDA_CHECK(cudaMemcpy(gpu_ym.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff_m6 = 0.0f, max_ref_m6 = 1.0f;
        for (int m = 0; m < M; ++m) {
            gemv_cpu(t, h_w.data(), h_x.data() + m * K, ref_y.data(), N, K);
            for (int i = 0; i < N; ++i) {
                max_diff_m6 = std::max(max_diff_m6, std::fabs(ref_y[i] - gpu_ym[m * N + i]));
                max_ref_m6  = std::max(max_ref_m6,  std::fabs(ref_y[i]));
            }
        }
        const float rel_m6 = max_diff_m6 / max_ref_m6;

        std::printf("  %-8s (type %2u): M=1 rel_diff=%.2e, M=6(BF16) rel_diff=%.2e\n",
                    ggml_type_name(t), t, rel_m1, rel_m6);
        if (rel_m1 > 1e-5f || rel_m6 > 2e-2f || std::isnan(max_diff_m1) || std::isnan(max_diff_m6)) {
            std::fprintf(stderr, "FAIL on %s!\n", ggml_type_name(t));
            return 1;
        }
        (void)cudaFree(d_w);
    }

    // 3. MoE M=1 fused gate+up+SiLU + down accumulate (IQ2_XS gate/up + Q2_0 down, H=2560, FF=640, top_k=10)
    {
        const int H = 2560, FF = 640, E = 10;
        const uint32_t g_type = uint32_t(GgmlType::IQ2_XS);
        const uint32_t u_type = uint32_t(GgmlType::IQ2_XS);
        const uint32_t d_type = uint32_t(GgmlType::Q2_0);
        std::vector<float> x_moe(H), y_ref(H, 0.0f), y_gpu(H, 0.0f), w_e(E);
        for (auto& v : x_moe) v = x_dist(rng);
        for (int e = 0; e < E; ++e) w_e[e] = 0.05f + 0.01f * e;

        std::vector<std::vector<uint8_t>> hg(E), hu(E), hd(E);
        std::vector<void*> dg_ptrs(E), du_ptrs(E), dd_ptrs(E);
        for (int e = 0; e < E; ++e) {
            fill_valid_quant_bytes(g_type, hg[e], FF, H, rng);
            fill_valid_quant_bytes(u_type, hu[e], FF, H, rng);
            fill_valid_quant_bytes(d_type, hd[e], H, FF, rng);
            moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                 x_moe.data(), y_ref.data(), w_e[e], H, FF);
            HF_CUDA_CHECK(cudaMalloc(&dg_ptrs[e], hg[e].size()));
            HF_CUDA_CHECK(cudaMalloc(&du_ptrs[e], hu[e].size()));
            HF_CUDA_CHECK(cudaMalloc(&dd_ptrs[e], hd[e].size()));
            HF_CUDA_CHECK(cudaMemcpy(dg_ptrs[e], hg[e].data(), hg[e].size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(du_ptrs[e], hu[e].data(), hu[e].size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dd_ptrs[e], hd[e].data(), hd[e].size(), cudaMemcpyHostToDevice));
        }
        void **d_g_arr = nullptr, **d_u_arr = nullptr, **d_d_arr = nullptr;
        float *d_x_m = nullptr, *d_inter = nullptr, *d_y_m = nullptr, *d_we = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_g_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_u_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_d_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_x_m, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_inter, E * FF * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_y_m, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_we, E * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_g_arr, dg_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_u_arr, du_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_d_arr, dd_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_x_m, x_moe.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_we, w_e.data(), E * sizeof(float), cudaMemcpyHostToDevice));

        launch_ggml_moe_gate_up_silu_m1(g_type, u_type, d_g_arr, d_u_arr, d_x_m, d_inter, E, H, FF, nullptr);
        launch_ggml_moe_down_accum_m1(d_type, d_d_arr, d_we, d_inter, d_y_m, E, H, FF, false, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        HF_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y_m, H * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (int i = 0; i < H; ++i) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_gpu[i]));
        std::printf("  MoE M=1 (10x IQ2_XS+Q2_0, H=2560, FF=640): max_diff=%.2e\n", max_diff);
        if (max_diff > 1e-4f || std::isnan(max_diff)) {
            std::fprintf(stderr, "FAIL on MoE M=1!\n");
            return 1;
        }

        // 4. Batched M=4 direct-quant MoE parity check (same weights, 4 tokens x 3 experts = 12 pairs)
        {
            const int MB = 4, KB = 3, NP = MB * KB;
            std::vector<float> xb(MB * H), yb_ref(MB * H, 0.0f), yb_gpu(MB * H, 0.0f);
            for (auto& v : xb) v = x_dist(rng);
            std::vector<void*> h_pg(NP), h_pu(NP), h_td(NP);
            std::vector<int32_t> h_pt(NP), h_tp(NP), h_toff(MB + 1);
            std::vector<float> h_tw(NP);
            int idx = 0;
            for (int m = 0; m < MB; ++m) {
                h_toff[m] = idx;
                for (int k = 0; k < KB; ++k) {
                    const int e = (m * 3 + k) % E;
                    h_pg[idx] = dg_ptrs[e];
                    h_pu[idx] = du_ptrs[e];
                    h_pt[idx] = m;
                    h_td[idx] = dd_ptrs[e];
                    h_tp[idx] = idx;
                    h_tw[idx] = w_e[e];
                    moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                         xb.data() + size_t(m) * H, yb_ref.data() + size_t(m) * H, w_e[e], H, FF);
                    ++idx;
                }
            }
            h_toff[MB] = idx;

            void **d_pg = nullptr, **d_pu = nullptr, **d_td = nullptr;
            int32_t *d_pt = nullptr, *d_tp = nullptr, *d_toff = nullptr;
            float *d_xb = nullptr, *d_yb = nullptr, *d_ib = nullptr, *d_tw = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&d_pg, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_pu, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_td, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_pt, NP * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_tp, NP * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_toff, (MB + 1) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_xb, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_yb, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_ib, NP * FF * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_tw, NP * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(d_yb, 0, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(d_pg, h_pg.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_pu, h_pu.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_td, h_td.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), NP * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_tp, h_tp.data(), NP * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_toff, h_toff.data(), (MB + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_xb, xb.data(), MB * H * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), NP * sizeof(float), cudaMemcpyHostToDevice));

            launch_ggml_moe_batched_gate_up_silu(g_type, u_type, d_pg, d_pu, d_pt, d_xb, d_ib, NP, H, FF, nullptr);
            launch_ggml_moe_batched_down_accum(d_type, d_td, d_tp, d_tw, d_toff, d_ib, d_yb, MB, H, FF, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            HF_CUDA_CHECK(cudaMemcpy(yb_gpu.data(), d_yb, MB * H * sizeof(float), cudaMemcpyDeviceToHost));

            float bdiff = 0.0f;
            for (int i = 0; i < MB * H; ++i) bdiff = std::max(bdiff, std::fabs(yb_ref[i] - yb_gpu[i]));
            std::printf("  MoE Batched M=4 (12 pairs IQ2_XS+Q2_0): max_diff=%.2e\n", bdiff);
            if (bdiff > 1e-4f || std::isnan(bdiff)) {
                std::fprintf(stderr, "FAIL on MoE Batched M=4!\n");
                return 1;
            }

            // 5. Expert-Grouped TILE_T=8 M=6 parity check (multiple tokens sharing experts, cnt=1..6!)
            {
                const int MG = 6;
                std::vector<float> xg(MG * H), yg_ref(MG * H, 0.0f), yg_gpu(MG * H, 0.0f);
                for (auto& v : xg) v = x_dist(rng);
                std::vector<std::vector<int>> exp_toks(E);
                for (int m = 0; m < MG; ++m) {
                    exp_toks[0].push_back(m);           // cnt=6 (multi-token tile)
                    exp_toks[1 + (m % 2)].push_back(m); // cnt=3 (multi-token tile)
                    exp_toks[3 + m].push_back(m);       // cnt=1 (fast single-token tile)
                }
                std::vector<void*> h_tg, h_tu, h_td2;
                std::vector<int32_t> h_tpo, h_tcnt, h_ptok;
                std::vector<float> h_pw;
                int ntiles = 0, npairs = 0;
                for (int e = 0; e < E; ++e) {
                    if (exp_toks[e].empty()) continue;
                    h_tg.push_back(dg_ptrs[e]);
                    h_tu.push_back(du_ptrs[e]);
                    h_td2.push_back(dd_ptrs[e]);
                    h_tpo.push_back(npairs);
                    h_tcnt.push_back(int(exp_toks[e].size()));
                    ++ntiles;
                    for (int m : exp_toks[e]) {
                        h_ptok.push_back(m);
                        h_pw.push_back(w_e[e]);
                        moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                             xg.data() + size_t(m) * H, yg_ref.data() + size_t(m) * H, w_e[e], H, FF);
                        ++npairs;
                    }
                }
                void **dtg = nullptr, **dtu = nullptr, **dtd = nullptr;
                int32_t *dtpo = nullptr, *dtcnt = nullptr, *dptok = nullptr;
                float *dxg = nullptr, *dyg = nullptr, *dig = nullptr, *dpw = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dtg, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtu, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtd, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtpo, ntiles * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dtcnt, ntiles * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dptok, npairs * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dpw, npairs * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxg, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyg, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dig, npairs * FF * sizeof(float)));
                HF_CUDA_CHECK(cudaMemset(dyg, 0, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(dtg, h_tg.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtu, h_tu.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtd, h_td2.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtpo, h_tpo.data(), ntiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtcnt, h_tcnt.data(), ntiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dptok, h_ptok.data(), npairs * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dpw, h_pw.data(), npairs * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxg, xg.data(), MG * H * sizeof(float), cudaMemcpyHostToDevice));

                launch_ggml_moe_grouped_gate_up_silu(g_type, u_type, dtg, dtu, dtpo, dtcnt, dptok, dxg, dig, ntiles, H, FF, nullptr);
                launch_ggml_moe_grouped_down_accum(d_type, dtd, dtpo, dtcnt, dptok, dpw, dig, dyg, ntiles, H, FF, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaMemcpy(yg_gpu.data(), dyg, MG * H * sizeof(float), cudaMemcpyDeviceToHost));

                float gdiff = 0.0f;
                for (int i = 0; i < MG * H; ++i) gdiff = std::max(gdiff, std::fabs(yg_ref[i] - yg_gpu[i]));
                std::printf("  MoE Grouped TILE_T=8 M=6 (%d tiles, %d pairs): max_diff=%.2e\n", ntiles, npairs, gdiff);
                if (gdiff > 1e-4f || std::isnan(gdiff)) {
                    std::fprintf(stderr, "FAIL on MoE Grouped TILE_T=8!\n");
                    return 1;
                }

                // 6. Wave-Batched BF16 WMMA MoE parity check (B=3 experts, 24..32 pairs)
                {
                    const int MW = 20, BW = 3;
                    std::vector<float> xw(MW * H), yw_ref(MW * H, 0.0f), yw_gpu(MW * H, 0.0f);
                    for (auto& v : xw) v = x_dist(rng);
                    std::vector<void*> h_wg(BW), h_wu(BW), h_wd(BW);
                    std::vector<int> h_wpo(BW), h_wcnt(BW);
                    std::vector<int32_t> h_wtok;
                    std::vector<float> h_ww;
                    for (int b = 0; b < BW; ++b) {
                        h_wg[b] = dg_ptrs[b];
                        h_wu[b] = du_ptrs[b];
                        h_wd[b] = dd_ptrs[b];
                        h_wpo[b] = int(h_wtok.size());
                        h_wcnt[b] = MW;
                        for (int m = 0; m < MW; ++m) {
                            h_wtok.push_back(m);
                            h_ww.push_back(w_e[b]);
                            moe_expert_accum_cpu(g_type, hg[b].data(), u_type, hu[b].data(), d_type, hd[b].data(),
                                                 xw.data() + size_t(m) * H, yw_ref.data() + size_t(m) * H, w_e[b], H, FF);
                        }
                    }
                    const int tot_p = int(h_wtok.size());
                    void **dwg = nullptr, **dwu = nullptr, **dwd = nullptr;
                    int32_t* dwtok = nullptr;
                    float *dxw = nullptr, *dyw = nullptr, *dww = nullptr;
                    __nv_bfloat16* dscr = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dwg, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwu, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwd, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwtok, tot_p * sizeof(int32_t)));
                    HF_CUDA_CHECK(cudaMalloc(&dww, tot_p * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dxw, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dyw, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dscr, (16ULL << 20) * sizeof(__nv_bfloat16)));
                    HF_CUDA_CHECK(cudaMemset(dyw, 0, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMemcpy(dwg, h_wg.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwu, h_wu.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwd, h_wd.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwtok, h_wtok.data(), tot_p * sizeof(int32_t), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dww, h_ww.data(), tot_p * sizeof(float), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dxw, xw.data(), MW * H * sizeof(float), cudaMemcpyHostToDevice));

                    launch_ggml_moe_batched_wmma(
                        g_type, u_type, d_type, dwg, dwu, dwd, h_wpo.data(), h_wcnt.data(),
                        BW, tot_p, dwtok, dww, dxw, dyw, H, FF, dscr, cublas, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    HF_CUDA_CHECK(cudaMemcpy(yw_gpu.data(), dyw, MW * H * sizeof(float), cudaMemcpyDeviceToHost));

                    float wdiff = 0.0f, wref = 1.0f;
                    for (int i = 0; i < MW * H; ++i) {
                        wdiff = std::max(wdiff, std::fabs(yw_ref[i] - yw_gpu[i]));
                        wref  = std::max(wref,  std::fabs(yw_ref[i]));
                    }
                    const float wrel = wdiff / wref;
                    std::printf("  MoE Batched WMMA B=3 M=20 (%d pairs): rel_diff=%.2e\n", tot_p, wrel);
                    if (wrel > 2e-2f || std::isnan(wdiff)) {
                        std::fprintf(stderr, "FAIL on MoE Batched WMMA!\n");
                        return 1;
                    }

                    // 7. Fused Dequant-in-LDS Grouped BF16 WMMA MoE (gfx1100, exercises multi-tile cnt=72 > 64!)
                    if (has_fused_moe_wmma()) {
                        const int MF = 72;
                        std::vector<float> xf(MF * H), yf_ref(MF * H, 0.0f), yf_gpu(MF * H, 0.0f);
                        for (auto& v : xf) v = x_dist(rng);
                        std::vector<int32_t> h_fpo(BW), h_fcnt(BW), h_ftok;
                        std::vector<float> h_fw;
                        for (int b = 0; b < BW; ++b) {
                            const int cnt = (b == 0) ? 72 : (b == 1 ? 19 : 8);
                            h_fpo[b] = int32_t(h_ftok.size());
                            h_fcnt[b] = cnt;
                            for (int m = 0; m < cnt; ++m) {
                                h_ftok.push_back(m);
                                h_fw.push_back(w_e[b]);
                                moe_expert_accum_cpu(g_type, hg[b].data(), u_type, hu[b].data(), d_type, hd[b].data(),
                                                     xf.data() + size_t(m) * H, yf_ref.data() + size_t(m) * H, w_e[b], H, FF);
                            }
                        }
                        const int ftot = int(h_ftok.size());
                        int32_t *dfpo = nullptr, *dfcnt = nullptr, *dftok = nullptr;
                        float *dxf = nullptr, *dyf = nullptr, *dfw = nullptr;
                        __nv_bfloat16 *dxbf = nullptr, *dibf = nullptr;
                        HF_CUDA_CHECK(cudaMalloc(&dfpo, BW * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dfcnt, BW * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dftok, ftot * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dfw, ftot * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dxf, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dyf, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dxbf, MF * H * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMalloc(&dibf, ftot * FF * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMemset(dyf, 0, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMemcpy(dfpo, h_fpo.data(), BW * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dfcnt, h_fcnt.data(), BW * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dftok, h_ftok.data(), ftot * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dfw, h_fw.data(), ftot * sizeof(float), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dxf, xf.data(), MF * H * sizeof(float), cudaMemcpyHostToDevice));

                        launch_f32_to_bf16(dxf, dxbf, size_t(MF) * size_t(H), nullptr);
                        launch_ggml_moe_fused_wmma(
                            g_type, u_type, d_type, dwg, dwu, dwd, dfpo, dfcnt, BW,
                            dftok, dfw, dxbf, dibf, dyf, H, FF, nullptr);
                        HF_CUDA_CHECK(cudaDeviceSynchronize());
                        HF_CUDA_CHECK(cudaMemcpy(yf_gpu.data(), dyf, MF * H * sizeof(float), cudaMemcpyDeviceToHost));

                        float fdiff = 0.0f, fref = 1.0f;
                        for (int i = 0; i < MF * H; ++i) {
                            fdiff = std::max(fdiff, std::fabs(yf_ref[i] - yf_gpu[i]));
                            fref  = std::max(fref,  std::fabs(yf_ref[i]));
                        }
                        const float frel = fdiff / fref;
                        std::printf("  MoE Fused-LDS WMMA B=3 cnt=[72,19,8] (%d pairs): rel_diff=%.2e\n", ftot, frel);
                        if (frel > 2e-2f || std::isnan(fdiff)) {
                            std::fprintf(stderr, "FAIL on MoE Fused-LDS WMMA!\n");
                            return 1;
                        }
                        (void)cudaFree(dfpo); (void)cudaFree(dfcnt); (void)cudaFree(dftok);
                        (void)cudaFree(dfw); (void)cudaFree(dxf); (void)cudaFree(dyf);
                        (void)cudaFree(dxbf); (void)cudaFree(dibf);
                    }
                    (void)cudaFree(dwg); (void)cudaFree(dwu); (void)cudaFree(dwd);
                    (void)cudaFree(dwtok); (void)cudaFree(dww); (void)cudaFree(dxw);
                    (void)cudaFree(dyw); (void)cudaFree(dscr);
                }
                (void)cudaFree(dtg); (void)cudaFree(dtu); (void)cudaFree(dtd);
                (void)cudaFree(dtpo); (void)cudaFree(dtcnt); (void)cudaFree(dptok);
                (void)cudaFree(dpw); (void)cudaFree(dxg); (void)cudaFree(dyg); (void)cudaFree(dig);
            }
            (void)cudaFree(d_pg); (void)cudaFree(d_pu); (void)cudaFree(d_td);
            (void)cudaFree(d_pt); (void)cudaFree(d_tp); (void)cudaFree(d_toff);
            (void)cudaFree(d_xb); (void)cudaFree(d_yb); (void)cudaFree(d_ib); (void)cudaFree(d_tw);
        }

        for (int e = 0; e < E; ++e) { (void)cudaFree(dg_ptrs[e]); (void)cudaFree(du_ptrs[e]); (void)cudaFree(dd_ptrs[e]); }
        (void)cudaFree(d_g_arr); (void)cudaFree(d_u_arr); (void)cudaFree(d_d_arr);
        (void)cudaFree(d_x_m); (void)cudaFree(d_inter); (void)cudaFree(d_y_m); (void)cudaFree(d_we);
    }

    // 6. Chunkwise Parallel BF16 WMMA GDN Recurrence parity test (M=100 non-multiple of 32, K_HEADS=2, V_HEADS=4, D=128)
    {
        constexpr int MG = 100, KH = 2, VH = 4, D = 128;
        const int k_dim = KH * D, v_dim = VH * D, qkv_dim = 2 * k_dim + v_dim;
        std::vector<float> h_qkv(size_t(MG) * qkv_dim);
        std::vector<float> h_g(size_t(MG) * VH);
        std::vector<float> h_beta(size_t(MG) * VH);
        std::vector<float> h_state0(size_t(VH) * D * D);
        std::uniform_real_distribution<float> g_dist(-0.4f, -0.01f);
        std::uniform_real_distribution<float> b_dist(0.05f, 0.85f);
        for (auto& v : h_qkv)    v = x_dist(rng);
        for (auto& v : h_g)      v = g_dist(rng);
        for (auto& v : h_beta)   v = b_dist(rng);
        for (auto& v : h_state0) v = 0.25f * x_dist(rng);

        // Exact FP32 sequential CPU reference
        std::vector<float> ref_state = h_state0;
        std::vector<float> ref_out(size_t(MG) * v_dim, 0.0f);
        constexpr float Q_SCALE = 0.08838834764831845f;
        for (int t = 0; t < MG; ++t) {
            const float* row = h_qkv.data() + size_t(t) * qkv_dim;
            for (int vh = 0; vh < VH; ++vh) {
                const int kh = vh % KH;
                const float* q = row + kh * D;
                const float* k = row + k_dim + kh * D;
                const float* v = row + 2 * k_dim + vh * D;
                float qsq = 0.0f, ksq = 0.0f;
                for (int d = 0; d < D; ++d) { qsq += q[d] * q[d]; ksq += k[d] * k[d]; }
                const float iq = Q_SCALE / std::sqrt(qsq + 1e-6f);
                const float ik = 1.0f    / std::sqrt(ksq + 1e-6f);
                float qn[D], kn[D];
                for (int d = 0; d < D; ++d) { qn[d] = q[d] * iq; kn[d] = k[d] * ik; }
                const float ge = std::exp(h_g[t * VH + vh]);
                const float be = h_beta[t * VH + vh];
                float* S = ref_state.data() + size_t(vh) * D * D;
                float kv_mem[D] = {};
                for (int r = 0; r < D; ++r) {
                    for (int c = 0; c < D; ++c) {
                        S[r * D + c] *= ge;
                        kv_mem[c] += S[r * D + c] * kn[r];
                    }
                }
                float delta[D];
                for (int c = 0; c < D; ++c) delta[c] = (v[c] - kv_mem[c]) * be;
                float* o = ref_out.data() + (size_t(t) * VH + vh) * D;
                for (int c = 0; c < D; ++c) o[c] = 0.0f;
                for (int r = 0; r < D; ++r) {
                    for (int c = 0; c < D; ++c) {
                        S[r * D + c] += kn[r] * delta[c];
                        o[c] += S[r * D + c] * qn[r];
                    }
                }
            }
        }

        float *d_qkv = nullptr, *d_g = nullptr, *d_b = nullptr, *d_st = nullptr, *d_out = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_g,   h_g.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_b,   h_beta.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_st,  h_state0.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out, ref_out.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_g,   h_g.data(),   h_g.size() * sizeof(float),   cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_b,   h_beta.data(),h_beta.size() * sizeof(float),cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_st,  h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice));

        hf::qwen4exp::launch_gdn_recurrence(d_qkv, d_g, d_b, d_st, d_out, MG, KH, VH, D, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_out(ref_out.size()), gpu_state(ref_state.size());
        HF_CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(gpu_state.data(), d_st, ref_state.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float odiff = 0.0f, oref = 1e-6f, sdiff = 0.0f, sref = 1e-6f;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            odiff = std::max(odiff, std::fabs(ref_out[i] - gpu_out[i]));
            oref  = std::max(oref,  std::fabs(ref_out[i]));
        }
        for (size_t i = 0; i < ref_state.size(); ++i) {
            sdiff = std::max(sdiff, std::fabs(ref_state[i] - gpu_state[i]));
            sref  = std::max(sref,  std::fabs(ref_state[i]));
        }
        const float orel = odiff / oref, srel = sdiff / sref;
        std::printf("  GDN Pre-Norm Recurrence (M=%d): out_rel=%.2e state_rel=%.2e\n", MG, orel, srel);
        if (orel > 1e-4f || srel > 1e-4f || std::isnan(odiff) || std::isnan(sdiff)) {
            std::fprintf(stderr, "FAIL on GDN Pre-Norm Recurrence!\n");
            return 1;
        }
        (void)cudaFree(d_qkv); (void)cudaFree(d_g); (void)cudaFree(d_b); (void)cudaFree(d_st); (void)cudaFree(d_out);
    }

    // 7. Super-block-coalesced 8-lane LDS GEMV & Fused Greedy LM-Head Argmax parity test (N=300, K=2560, Q5_K & IQ4_XS)
    {
        constexpr int NA = 300, KA = 2560;
        std::vector<float> hx(KA), hy_ref(NA), hy_gpu(NA);
        for (auto& v : hx) v = x_dist(rng);
        for (uint32_t t : {uint32_t(GgmlType::Q5_K), uint32_t(GgmlType::IQ4_XS), uint32_t(GgmlType::Q6_K)}) {
            const size_t rb = row_bytes(t, KA);
            std::vector<uint8_t> hw(size_t(NA) * rb);
            fill_valid_quant_bytes(t, hw, NA, KA, rng);
            gemv_cpu(t, hw.data(), hx.data(), hy_ref.data(), NA, KA);
            int32_t ref_arg = 0;
            for (int r = 1; r < NA; ++r) if (hy_ref[r] > hy_ref[ref_arg]) ref_arg = r;

            void* dw = nullptr;
            float *dx = nullptr, *dy = nullptr;
            int32_t* darg = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx, KA * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy, NA * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&darg, sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), KA * sizeof(float), cudaMemcpyHostToDevice));

            launch_ggml_gemv_f32(t, dw, dx, dy, NA, KA, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(hy_gpu.data(), dy, NA * sizeof(float), cudaMemcpyDeviceToHost));
            float mdiff = 0.0f, mref = 1.0f;
            for (int r = 0; r < NA; ++r) {
                mdiff = std::max(mdiff, std::fabs(hy_ref[r] - hy_gpu[r]));
                mref  = std::max(mref,  std::fabs(hy_ref[r]));
            }

            launch_ggml_gemv_argmax_f32(t, dw, dx, dy, darg, NA, KA, nullptr);
            int32_t gpu_arg = -1;
            HF_CUDA_CHECK(cudaMemcpy(&gpu_arg, darg, sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::printf("  SB8-LDS GEMV+Argmax (%-6s, N=%d K=%d): rel_diff=%.2e argmax=%d (ref=%d)\n",
                        ggml_type_name(t), NA, KA, mdiff / mref, gpu_arg, ref_arg);
            if (mdiff / mref > 1e-4f || gpu_arg != ref_arg) {
                std::fprintf(stderr, "FAIL on SB8-LDS GEMV+Argmax!\n");
                return 1;
            }
            (void)cudaFree(dw); (void)cudaFree(dx); (void)cudaFree(dy); (void)cudaFree(darg);
        }
    }

    // Parity test for Q4K_T32 (repack_t32, linear_q8_in, quad_q8_in, gate_up_silu_q8_in) vs Q4_K q8_in
    if (has_fused_moe_wmma()) {
        const int M = 16, K = 512, N0 = 128, N1 = 128, N2 = 64, N3 = 64;
        auto make_q4k_host = [&](int N) {
            const size_t rb = size_t(K / 256) * 144ULL;
            const size_t bytes = size_t(N) * rb;
            std::vector<uint8_t> buf(bytes);
            std::mt19937 rng(12345 + N);
            for (size_t i = 0; i < bytes; ++i) buf[i] = uint8_t(rng() & 0xFFu);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t* blk = buf.data() + size_t(r) * rb + size_t(sb) * 144;
                    // Valid small fp16 d=0.25 (0x3400), dmin=0.125 (0x3000)
                    blk[0] = 0x00; blk[1] = 0x34;
                    blk[2] = 0x00; blk[3] = 0x30;
                }
            }
            return buf;
        };
        auto h_w0 = make_q4k_host(N0), h_w1 = make_q4k_host(N1), h_w2 = make_q4k_host(N2), h_w3 = make_q4k_host(N3);
        const int ng = K >> 5, ng_out = N0 >> 5;
        std::vector<int8_t> h_xi8(size_t(M) * K);
        std::vector<float> h_xs(size_t(M) * ng), h_xsum(size_t(M) * ng);
        std::mt19937 rng_x(777);
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g) {
                float xs = 0.02f + 0.005f * float((m + g) % 5);
                int s = 0;
                for (int k = 0; k < 32; ++k) {
                    int8_t q = int8_t(int(rng_x() % 121) - 60);
                    h_xi8[size_t(m) * K + g * 32 + k] = q;
                    s += int(q);
                }
                h_xs[size_t(m) * ng + g] = xs;
                h_xsum[size_t(m) * ng + g] = float(s) * xs;
            }
        }
        int8_t *d_xi8 = nullptr, *d_oi8_ref = nullptr, *d_oi8_t32 = nullptr;
        float *d_xs = nullptr, *d_xsum = nullptr;
        float *d_os_ref = nullptr, *d_osum_ref = nullptr, *d_os_t32 = nullptr, *d_osum_t32 = nullptr;
        void *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dw3 = nullptr;
        void *dt0 = nullptr, *dt1 = nullptr, *dt2 = nullptr, *dt3 = nullptr;
        float *dy0_r = nullptr, *dy1_r = nullptr, *dy2_r = nullptr, *dy3_r = nullptr;
        float *dy0_t = nullptr, *dy1_t = nullptr, *dy2_t = nullptr, *dy3_t = nullptr;

        HF_CUDA_CHECK(cudaMalloc(&d_xi8, h_xi8.size()));
        HF_CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xsum, h_xsum.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xsum, h_xsum.data(), h_xsum.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto alloc_w = [&](const std::vector<uint8_t>& hw, void*& dw, void*& dt, int N) {
            HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt, hw.size()));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            if (!launch_ggml_q4k_repack_t32(dw, dt, N, K, nullptr)) {
                std::fprintf(stderr, "FAIL repack_t32\n"); std::exit(1);
            }
        };
        alloc_w(h_w0, dw0, dt0, N0); alloc_w(h_w1, dw1, dt1, N1);
        alloc_w(h_w2, dw2, dt2, N2); alloc_w(h_w3, dw3, dt3, N3);

        HF_CUDA_CHECK(cudaMalloc(&dy0_r, size_t(M) * N0 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy1_r, size_t(M) * N1 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy2_r, size_t(M) * N2 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy3_r, size_t(M) * N3 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy0_t, size_t(M) * N0 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy1_t, size_t(M) * N1 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy2_t, size_t(M) * N2 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy3_t, size_t(M) * N3 * sizeof(float)));

        bool ok_r = launch_ggml_q4k_quad_q8_in(dw0, dw1, dw2, dw3, d_xi8, d_xs, d_xsum,
                                               dy0_r, dy1_r, dy2_r, dy3_r, M, N0, N1, N2, N3, K, nullptr);
        bool ok_t = launch_ggml_q4k_t32_quad_q8_in(dt0, dt1, dt2, dt3, d_xi8, d_xs, d_xsum,
                                                   dy0_t, dy1_t, dy2_t, dy3_t, M, N0, N1, N2, N3, K, nullptr);
        bool ok_l = launch_ggml_q4k_t32_linear_q8_in(dt0, d_xi8, d_xs, d_xsum, dy0_t, M, N0, K, nullptr);
        if (!ok_r || !ok_t || !ok_l) {
            std::fprintf(stderr, "FAIL launching Q4K_T32 quad/linear\n");
            return 1;
        }
        auto check_vec = [&](const char* lbl, float* dr, float* dt, int N) {
            std::vector<float> hr(size_t(M) * N), ht(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(hr.data(), dr, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ht.data(), dt, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float md = 0.0f, mref = 1.0f;
            for (size_t i = 0; i < hr.size(); ++i) {
                md = std::max(md, std::fabs(hr[i] - ht[i]));
                mref = std::max(mref, std::fabs(hr[i]));
            }
            std::printf("  Q4K_T32 %s (M=%d N=%d K=%d): max_diff=%.2e rel=%.2e\n", lbl, M, N, K, md, md / mref);
            if (md / mref > 1e-5f) { std::fprintf(stderr, "FAIL Q4K_T32 %s parity!\n", lbl); std::exit(1); }
        };
        check_vec("quad[0]/linear", dy0_r, dy0_t, N0);
        check_vec("quad[1]", dy1_r, dy1_t, N1);
        check_vec("quad[2]", dy2_r, dy2_t, N2);
        check_vec("quad[3]", dy3_r, dy3_t, N3);

        {
            const int Mb = 32;
            std::vector<float> hx(size_t(Mb) * K), hy_r(size_t(Mb) * N0), hy_t(size_t(Mb) * N0);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int(rng_x() % 21) - 10) * 0.1f;
            float *dxb = nullptr, *dyr = nullptr, *dyt = nullptr;
            __nv_bfloat16 *dx_bf = nullptr, *dw_bf_s = nullptr, *dy_bf_s = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dxb, hx.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyr, hy_r.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyt, hy_t.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx_bf, size_t(Mb) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dw_bf_s, size_t(N0) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_bf_s, size_t(Mb) * N0 * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dxb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_f32_to_bf16(dxb, dx_bf, size_t(Mb) * K, nullptr);
            launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q4_K), dw0, dx_bf, dyr, Mb, N0, K, dw_bf_s, size_t(N0) * K, dy_bf_s, cublas, nullptr);
            launch_ggml_q4k_t32_linear_bf16_in(dt0, dx_bf, dyt, Mb, N0, K, dw_bf_s, size_t(N0) * K, dy_bf_s, cublas, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dyr, hy_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyt, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float mdb = 0.0f, mref = 1.0f;
            for (size_t i = 0; i < hy_r.size(); ++i) {
                mdb = std::max(mdb, std::fabs(hy_r[i] - hy_t[i]));
                mref = std::max(mref, std::fabs(hy_r[i]));
            }
            std::printf("  Q4K_T32 linear_bf16_in (M=%d N=%d K=%d): max_diff=%.2e rel=%.2e\n", Mb, N0, K, mdb, mdb / mref);
            if (mdb / mref > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_T32 linear_bf16_in!\n"); return 1; }
            (void)cudaFree(dxb); (void)cudaFree(dyr); (void)cudaFree(dyt);
            (void)cudaFree(dx_bf); (void)cudaFree(dw_bf_s); (void)cudaFree(dy_bf_s);
        }

        HF_CUDA_CHECK(cudaMalloc(&d_oi8_ref, size_t(M) * N0));
        HF_CUDA_CHECK(cudaMalloc(&d_oi8_t32, size_t(M) * N0));
        HF_CUDA_CHECK(cudaMalloc(&d_os_ref, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_osum_ref, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_os_t32, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_osum_t32, size_t(M) * ng_out * sizeof(float)));
        bool ok_gu_r = launch_ggml_q4k_gate_up_silu_q8_in(dw0, dw1, d_xi8, d_xs, d_xsum,
                                                         d_oi8_ref, d_os_ref, d_osum_ref, M, N0, K, nullptr);
        bool ok_gu_t = launch_ggml_q4k_t32_gate_up_silu_q8_in(dt0, dt1, d_xi8, d_xs, d_xsum,
                                                             d_oi8_t32, d_os_t32, d_osum_t32, M, N0, K, nullptr);
        if (!ok_gu_r || !ok_gu_t) {
            std::fprintf(stderr, "FAIL launching Q4K_T32 gate_up_silu\n");
            return 1;
        }
        std::vector<int8_t> ho_r(size_t(M) * N0), ho_t(size_t(M) * N0);
        HF_CUDA_CHECK(cudaMemcpy(ho_r.data(), d_oi8_ref, ho_r.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(ho_t.data(), d_oi8_t32, ho_t.size(), cudaMemcpyDeviceToHost));
        int max_idiff = 0;
        for (size_t i = 0; i < ho_r.size(); ++i) max_idiff = std::max(max_idiff, std::abs(int(ho_r[i]) - int(ho_t[i])));
        std::printf("  Q4K_T32 gate_up_silu_q8_in (M=%d N=%d K=%d): max_i8_diff=%d\n", M, N0, K, max_idiff);
        if (max_idiff > 1) { std::fprintf(stderr, "FAIL Q4K_T32 gate_up_silu parity!\n"); return 1; }

        // Parity check for Q4K_T16 quad + gate_up_silu
        {
            void *dt16_0 = nullptr, *dt16_1 = nullptr, *dt16_2 = nullptr, *dt16_3 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dt16_0, h_w0.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_1, h_w1.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_2, h_w2.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_3, h_w3.size()));
            launch_ggml_q4k_repack_t16(dw0, dt16_0, N0, K, nullptr);
            launch_ggml_q4k_repack_t16(dw1, dt16_1, N1, K, nullptr);
            launch_ggml_q4k_repack_t16(dw2, dt16_2, N2, K, nullptr);
            launch_ggml_q4k_repack_t16(dw3, dt16_3, N3, K, nullptr);
            launch_ggml_q4k_t16_quad_q8_in(dt16_0, dt16_1, dt16_2, dt16_3, d_xi8, d_xs, d_xsum,
                                           dy0_t, dy1_t, dy2_t, dy3_t, M, N0, N1, N2, N3, K, nullptr);
            check_vec("T16_quad[0]", dy0_r, dy0_t, N0);
            check_vec("T16_quad[1]", dy1_r, dy1_t, N1);
            check_vec("T16_quad[2]", dy2_r, dy2_t, N2);
            check_vec("T16_quad[3]", dy3_r, dy3_t, N3);
            launch_ggml_q4k_t16_gate_up_silu_q8_in(dt16_0, dt16_1, d_xi8, d_xs, d_xsum,
                                                   d_oi8_t32, d_os_t32, d_osum_t32, M, N0, K, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(ho_r.data(), d_oi8_ref, ho_r.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ho_t.data(), d_oi8_t32, ho_t.size(), cudaMemcpyDeviceToHost));
            int md16 = 0;
            for (size_t i = 0; i < ho_r.size(); ++i) md16 = std::max(md16, std::abs(int(ho_r[i]) - int(ho_t[i])));
            std::printf("  Q4K_T16 gate_up_silu_q8_in: max_i8_diff=%d\n", md16);
            if (md16 > 1) { std::fprintf(stderr, "FAIL Q4K_T16 gate_up_silu!\n"); return 1; }
            // Also test M=1 and multi-tile linear_bf16_in (n0 > 0)
            launch_ggml_q4k_t16_linear_q8_in(dt16_0, d_xi8, d_xs, d_xsum, dy0_t, 1, N0, K, nullptr);
            {
                std::vector<float> hr1(N0), ht1(N0);
                HF_CUDA_CHECK(cudaMemcpy(hr1.data(), dy0_r, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(ht1.data(), dy0_t, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                float md1 = 0.0f, mr1 = 1.0f;
                for (int i = 0; i < N0; ++i) {
                    md1 = std::max(md1, std::fabs(hr1[i] - ht1[i]));
                    mr1 = std::max(mr1, std::fabs(hr1[i]));
                }
                std::printf("  Q4K_T16 M=1 (N=%d K=%d): max_diff=%.2e rel=%.2e\n", N0, K, md1, md1 / mr1);
                if (md1 / mr1 > 1e-5f) { std::fprintf(stderr, "FAIL Q4K_T16 M=1!\n"); return 1; }
            }
            // Test launch_ggml_q4k_check_uniform + Q4K_U16 compact brick (2,176B) & X128 per-128 parity
            {
                // Make a uniform Q4_K copy of h_w0 (same scale/min across all 8 sub-blocks per superblock)
                std::vector<uint8_t> h_u0 = h_w0;
                const size_t n_sb_tot = h_u0.size() / 144ULL;
                for (size_t sbi = 0; sbi < n_sb_tot; ++sbi) {
                    uint8_t* sc = h_u0.data() + sbi * 144ULL + 4ULL;
                    const uint8_t s0 = sc[0] & 63u;
                    const uint8_t m0 = sc[4] & 63u;
                    const uint8_t lo = s0 & 0x0Fu, hi_s = (s0 >> 4) & 3u;
                    const uint8_t ml = m0 & 0x0Fu, hi_m = (m0 >> 4) & 3u;
                    for (int g = 0; g < 4; ++g) {
                        sc[g]     = uint8_t((s0 & 63u) | (hi_s << 6));
                        sc[g + 4] = uint8_t((m0 & 63u) | (hi_m << 6));
                        sc[g + 8] = uint8_t(lo | (ml << 4));
                    }
                }
                void *dw_u0 = nullptr, *du16_0 = nullptr;
                int32_t* d_uflag = nullptr;
                const size_t u16_bytes = size_t(N0 >> 4) * size_t(K >> 8) * 2176ULL;
                HF_CUDA_CHECK(cudaMalloc(&dw_u0, h_u0.size()));
                HF_CUDA_CHECK(cudaMalloc(&du16_0, u16_bytes));
                HF_CUDA_CHECK(cudaMalloc(&d_uflag, sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMemcpy(dw_u0, h_u0.data(), h_u0.size(), cudaMemcpyHostToDevice));
                int32_t h_uflag = 0;
                launch_ggml_q4k_check_uniform(dw_u0, N0, K, d_uflag, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(&h_uflag, d_uflag, sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (h_uflag != 1) { std::fprintf(stderr, "FAIL q4k_check_uniform on uniform tensor (got %d)\n", h_uflag); return 1; }
                // Non-uniform check: mutate sub-block 1 scale on block 0
                h_u0[5] ^= 1u;
                HF_CUDA_CHECK(cudaMemcpy(dw_u0, h_u0.data(), 144ULL, cudaMemcpyHostToDevice));
                launch_ggml_q4k_check_uniform(dw_u0, N0, K, d_uflag, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(&h_uflag, d_uflag, sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (h_uflag != 0) { std::fprintf(stderr, "FAIL q4k_check_uniform on non-uniform tensor (got %d)\n", h_uflag); return 1; }
                h_u0[5] ^= 1u;
                HF_CUDA_CHECK(cudaMemcpy(dw_u0, h_u0.data(), 144ULL, cudaMemcpyHostToDevice));

                // Reference Q4_K linear on uniform tensor + U16 kmaj repack parity (M=1, M=16, x128=false & true)
                launch_ggml_q4k_repack_t16(dw_u0, du16_0, N0, K, nullptr, true, true);
                launch_ggml_q4k_linear_q8_in(dw_u0, d_xi8, d_xs, d_xsum, dy0_r, M, N0, K, nullptr);
                launch_ggml_q4k_t16_linear_q8_in(du16_0, d_xi8, d_xs, d_xsum, dy0_t, M, N0, K, nullptr, true, true, false);
                check_vec("U16_M16_p32", dy0_r, dy0_t, N0);
                // M=1 U16 parity
                launch_ggml_q4k_t16_linear_q8_in(du16_0, d_xi8, d_xs, d_xsum, dy0_t, 1, N0, K, nullptr, true, true, false);
                {
                    std::vector<float> hr1(N0), ht1(N0);
                    HF_CUDA_CHECK(cudaMemcpy(hr1.data(), dy0_r, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(ht1.data(), dy0_t, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                    float md1 = 0.0f, mr1 = 1.0f;
                    for (int i = 0; i < N0; ++i) {
                        md1 = std::max(md1, std::fabs(hr1[i] - ht1[i]));
                        mr1 = std::max(mr1, std::fabs(hr1[i]));
                    }
                    std::printf("  Q4K_U16 M=1 (N=%d K=%d): max_diff=%.2e rel=%.2e\n", N0, K, md1, md1 / mr1);
                    if (md1 / mr1 > 1e-5f) { std::fprintf(stderr, "FAIL Q4K_U16 M=1!\n"); return 1; }
                }
                // X128 parity: make per-128 uniform x_scale across each group of 4 sub-blocks
                {
                    std::vector<float> h_xs128(size_t(M) * size_t(K >> 5));
                    HF_CUDA_CHECK(cudaMemcpy(h_xs128.data(), d_xs, h_xs128.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    std::vector<int8_t> h_xi8_c(size_t(M) * size_t(K));
                    HF_CUDA_CHECK(cudaMemcpy(h_xi8_c.data(), d_xi8, h_xi8_c.size(), cudaMemcpyDeviceToHost));
                    std::vector<float> h_xsum128(size_t(M) * size_t(K >> 5));
                    for (int m = 0; m < M; ++m) {
                        for (int g128 = 0; g128 < (K >> 7); ++g128) {
                            const float sc = h_xs128[size_t(m) * (K >> 5) + g128 * 4];
                            for (int j = 0; j < 4; ++j) {
                                const int g = g128 * 4 + j;
                                h_xs128[size_t(m) * (K >> 5) + g] = sc;
                                int s32 = 0;
                                for (int c = 0; c < 32; ++c) s32 += int(h_xi8_c[size_t(m) * K + g * 32 + c]);
                                h_xsum128[size_t(m) * (K >> 5) + g] = float(s32) * sc;
                            }
                        }
                    }
                    float *d_xs128 = nullptr, *d_xsum128 = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&d_xs128, h_xs128.size() * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&d_xsum128, h_xsum128.size() * sizeof(float)));
                    HF_CUDA_CHECK(cudaMemcpy(d_xs128, h_xs128.data(), h_xs128.size() * sizeof(float), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(d_xsum128, h_xsum128.data(), h_xsum128.size() * sizeof(float), cudaMemcpyHostToDevice));
                    launch_ggml_q4k_linear_q8_in(dw_u0, d_xi8, d_xs128, d_xsum128, dy0_r, M, N0, K, nullptr);
                    launch_ggml_q4k_t16_linear_q8_in(du16_0, d_xi8, d_xs128, d_xsum128, dy0_t, M, N0, K, nullptr, true, true, true);
                    check_vec("U16_M16_x128", dy0_r, dy0_t, N0);
                    launch_ggml_q4k_t16_quad_q8_in(du16_0, du16_0, du16_0, du16_0, d_xi8, d_xs128, d_xsum128,
                                                   dy0_t, dy1_t, dy2_t, dy3_t, M, N0, N0, N0, N0, K, nullptr, true, true, true);
                    check_vec("U16_quad_x128", dy0_r, dy0_t, N0);
                    launch_ggml_q4k_gate_up_silu_q8_in(dw_u0, dw_u0, d_xi8, d_xs128, d_xsum128,
                                                       d_oi8_ref, d_os_ref, d_osum_ref, M, N0, K, nullptr);
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(du16_0, du16_0, d_xi8, d_xs128, d_xsum128,
                                                           d_oi8_t32, d_os_t32, d_osum_t32, M, N0, K, nullptr, true, true, true);
                    HF_CUDA_CHECK(cudaMemcpy(ho_r.data(), d_oi8_ref, ho_r.size(), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(ho_t.data(), d_oi8_t32, ho_t.size(), cudaMemcpyDeviceToHost));
                    int mdu = 0;
                    for (size_t i = 0; i < ho_r.size(); ++i) mdu = std::max(mdu, std::abs(int(ho_r[i]) - int(ho_t[i])));
                    std::printf("  Q4K_U16 gate_up_silu x128: max_i8_diff=%d\n", mdu);
                    if (mdu > 1) { std::fprintf(stderr, "FAIL Q4K_U16 gate_up_silu x128!\n"); return 1; }
                    // Embed lookup U16 parity
                    int32_t h_tids[4] = {0, 15, 16, N0 - 1};
                    int32_t* d_tids = nullptr;
                    float *d_er = nullptr, *d_eu = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&d_tids, 4 * sizeof(int32_t)));
                    HF_CUDA_CHECK(cudaMalloc(&d_er, 4 * size_t(K) * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&d_eu, 4 * size_t(K) * sizeof(float)));
                    HF_CUDA_CHECK(cudaMemcpy(d_tids, h_tids, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
                    launch_ggml_embed_lookup(uint32_t(GgmlType::Q4_K), dw_u0, d_tids, d_er, 4, K, nullptr);
                    launch_ggml_q4k_t16_embed_lookup(du16_0, d_tids, d_eu, 4, N0, K, nullptr, true, true);
                    std::vector<float> her(4 * size_t(K)), heu(4 * size_t(K));
                    HF_CUDA_CHECK(cudaMemcpy(her.data(), d_er, her.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(heu.data(), d_eu, heu.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float mde = 0.0f;
                    for (size_t i = 0; i < her.size(); ++i) mde = std::max(mde, std::fabs(her[i] - heu[i]));
                    std::printf("  Q4K_U16 embed_lookup: max_diff=%.2e\n", mde);
                    if (mde > 1e-4f) { std::fprintf(stderr, "FAIL Q4K_U16 embed_lookup!\n"); return 1; }
                    // linear_bf16_in U16 parity (M=32 WMMA prefill path)
                    {
                        const int Mb = 32;
                        std::vector<float> hx_u(size_t(Mb) * K), hy_ur(size_t(Mb) * N0), hy_ut(size_t(Mb) * N0);
                        for (size_t i = 0; i < hx_u.size(); ++i) hx_u[i] = float(int(rng_x() % 21) - 10) * 0.1f;
                        float *dxb_u = nullptr, *dyr_u = nullptr, *dyt_u = nullptr;
                        __nv_bfloat16 *dxbf_u = nullptr, *dwbf_u = nullptr, *dybf_u = nullptr;
                        HF_CUDA_CHECK(cudaMalloc(&dxb_u, hx_u.size() * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dyr_u, hy_ur.size() * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dyt_u, hy_ut.size() * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dxbf_u, size_t(Mb) * K * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMalloc(&dwbf_u, size_t(64) * K * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMalloc(&dybf_u, size_t(Mb) * N0 * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMemcpy(dxb_u, hx_u.data(), hx_u.size() * sizeof(float), cudaMemcpyHostToDevice));
                        launch_f32_to_bf16(dxb_u, dxbf_u, size_t(Mb) * K, nullptr);
                        launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q4_K), dw_u0, dxbf_u, dyr_u, Mb, N0, K, dwbf_u, size_t(64) * K, dybf_u, cublas, nullptr);
                        launch_ggml_q4k_t16_linear_bf16_in(du16_0, dxbf_u, dyt_u, Mb, N0, K, dwbf_u, size_t(64) * K, dybf_u, cublas, nullptr, true, true);
                        HF_CUDA_CHECK(cudaMemcpy(hy_ur.data(), dyr_u, hy_ur.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        HF_CUDA_CHECK(cudaMemcpy(hy_ut.data(), dyt_u, hy_ut.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        float mdb_u = 0.0f, mref_u = 1.0f;
                        for (size_t i = 0; i < hy_ur.size(); ++i) {
                            mdb_u = std::max(mdb_u, std::fabs(hy_ur[i] - hy_ut[i]));
                            mref_u = std::max(mref_u, std::fabs(hy_ur[i]));
                        }
                        std::printf("  Q4K_U16 linear_bf16_in (M=%d N=%d K=%d): rel=%.2e\n", Mb, N0, K, mdb_u / mref_u);
                        if (mdb_u / mref_u > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_U16 linear_bf16_in!\n"); return 1; }
                        (void)cudaFree(dxb_u); (void)cudaFree(dyr_u); (void)cudaFree(dyt_u);
                        (void)cudaFree(dxbf_u); (void)cudaFree(dwbf_u); (void)cudaFree(dybf_u);
                    }
                    (void)cudaFree(d_tids); (void)cudaFree(d_er); (void)cudaFree(d_eu);
                    (void)cudaFree(d_xs128); (void)cudaFree(d_xsum128);
                }
                (void)cudaFree(dw_u0); (void)cudaFree(du16_0); (void)cudaFree(d_uflag);
            }
            {
                const int Mb = 32;
                std::vector<float> hx(size_t(Mb) * K), hy_r(size_t(Mb) * N0), hy_t(size_t(Mb) * N0);
                for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int(rng_x() % 21) - 10) * 0.1f;
                float *dxb = nullptr, *dyr = nullptr, *dyt = nullptr;
                __nv_bfloat16 *dx_bf = nullptr, *dw_bf_s = nullptr, *dy_bf_s = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dxb, hx.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyr, hy_r.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyt, hy_t.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dx_bf, size_t(Mb) * K * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dw_bf_s, size_t(64) * K * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dy_bf_s, size_t(Mb) * N0 * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMemcpy(dxb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
                launch_f32_to_bf16(dxb, dx_bf, size_t(Mb) * K, nullptr);
                launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q4_K), dw0, dx_bf, dyr, Mb, N0, K, dw_bf_s, size_t(64) * K, dy_bf_s, cublas, nullptr);
                launch_ggml_q4k_t16_linear_bf16_in(dt16_0, dx_bf, dyt, Mb, N0, K, dw_bf_s, size_t(64) * K, dy_bf_s, cublas, nullptr, false);
                HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dyr, hy_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyt, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float mdb = 0.0f, mref = 1.0f;
                for (size_t i = 0; i < hy_r.size(); ++i) {
                    mdb = std::max(mdb, std::fabs(hy_r[i] - hy_t[i]));
                    mref = std::max(mref, std::fabs(hy_r[i]));
                }
                std::printf("  Q4K_T16 linear_bf16_in multi-tile (M=%d N=%d K=%d): rel=%.2e\n", Mb, N0, K, mdb / mref);
                if (mdb / mref > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_T16 linear_bf16_in!\n"); return 1; }
                // Also verify KMAJ=true multi-tile parity!
                void* dt16_km = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dt16_km, h_w0.size()));
                launch_ggml_q4k_repack_t16(dw0, dt16_km, N0, K, nullptr, true);
                HF_CUDA_CHECK(cudaMemset(dyt, 0, hy_t.size() * sizeof(float)));
                launch_ggml_q4k_t16_linear_bf16_in(dt16_km, dx_bf, dyt, Mb, N0, K, dw_bf_s, size_t(64) * K, dy_bf_s, cublas, nullptr, true);
                HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyt, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float mdb_k = 0.0f;
                for (size_t i = 0; i < hy_r.size(); ++i) mdb_k = std::max(mdb_k, std::fabs(hy_r[i] - hy_t[i]));
                std::printf("  Q4K_T16_KMAJ linear_bf16_in multi-tile (M=%d N=%d K=%d): rel=%.2e\n", Mb, N0, K, mdb_k / mref);
                if (mdb_k / mref > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_T16_KMAJ linear_bf16_in!\n"); return 1; }
                (void)cudaFree(dt16_km);
                if (std::getenv("NEFON_BENCH_PREFILL") != nullptr) {
                    for (int Mp : {512, 2048}) {
                        for (int shape = 0; shape < 2; ++shape) {
                            const int Np = (shape == 0) ? 19968 : 6656;
                            const int Kp = (shape == 0) ? 6656  : 19968;
                            const size_t wbytes = size_t(Np / 16) * size_t(Kp / 256) * 2304ULL;
                            void* dwp = nullptr;
                            __nv_bfloat16 *dxp = nullptr, *dwsp = nullptr, *dysp = nullptr;
                            float* dyp = nullptr;
                            HF_CUDA_CHECK(cudaMalloc(&dwp, wbytes));
                            HF_CUDA_CHECK(cudaMemset(dwp, 0x35, wbytes));
                            HF_CUDA_CHECK(cudaMalloc(&dxp, size_t(Mp) * Kp * sizeof(__nv_bfloat16)));
                            HF_CUDA_CHECK(cudaMemset(dxp, 0x3c, size_t(Mp) * Kp * sizeof(__nv_bfloat16)));
                            HF_CUDA_CHECK(cudaMalloc(&dwsp, (32ULL << 20) * sizeof(__nv_bfloat16)));
                            HF_CUDA_CHECK(cudaMalloc(&dysp, size_t(Mp) * Np * sizeof(__nv_bfloat16)));
                            HF_CUDA_CHECK(cudaMalloc(&dyp, size_t(Mp) * Np * sizeof(float)));
                            cudaEvent_t pe0, pe1;
                            HF_CUDA_CHECK(cudaEventCreate(&pe0)); HF_CUDA_CHECK(cudaEventCreate(&pe1));
                            const size_t elems = 32ULL << 20;
                            const int nit = (Mp == 2048) ? 16 : 52;
                            for (int it = 0; it < 2; ++it)
                                launch_ggml_q4k_t16_linear_bf16_in(dwp, dxp, dyp, Mp, Np, Kp, dwsp, elems, dysp, cublas, nullptr, true);
                            HF_CUDA_CHECK(cudaDeviceSynchronize());
                            HF_CUDA_CHECK(cudaEventRecord(pe0));
                            for (int it = 0; it < nit; ++it)
                                launch_ggml_q4k_t16_linear_bf16_in(dwp, dxp, dyp, Mp, Np, Kp, dwsp, elems, dysp, cublas, nullptr, true);
                            HF_CUDA_CHECK(cudaEventRecord(pe1)); HF_CUDA_CHECK(cudaEventSynchronize(pe1));
                            float pms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&pms, pe0, pe1));
                            const double tflops = double(nit) * 2.0 * double(Mp) * double(Np) * double(Kp) / (pms * 1e9);
                            std::printf("  PREFILL Q4K_T16_KMAJ (%dx M=%d N=%d K=%d): %.2f ms (%.1f TFLOPS)\n",
                                        nit, Mp, Np, Kp, pms, tflops);
                            HF_CUDA_CHECK(cudaEventDestroy(pe0)); HF_CUDA_CHECK(cudaEventDestroy(pe1));
                            (void)cudaFree(dwp); (void)cudaFree(dxp); (void)cudaFree(dwsp); (void)cudaFree(dysp); (void)cudaFree(dyp);
                        }
                    }
                }
                (void)cudaFree(dxb); (void)cudaFree(dyr); (void)cudaFree(dyt);
                (void)cudaFree(dx_bf); (void)cudaFree(dw_bf_s); (void)cudaFree(dy_bf_s);
            }
            (void)cudaFree(dt16_0); (void)cudaFree(dt16_1); (void)cudaFree(dt16_2); (void)cudaFree(dt16_3);
        }

        (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xsum);
        (void)cudaFree(dw0); (void)cudaFree(dw1); (void)cudaFree(dw2); (void)cudaFree(dw3);
        (void)cudaFree(dt0); (void)cudaFree(dt1); (void)cudaFree(dt2); (void)cudaFree(dt3);
        (void)cudaFree(dy0_r); (void)cudaFree(dy1_r); (void)cudaFree(dy2_r); (void)cudaFree(dy3_r);
        (void)cudaFree(dy0_t); (void)cudaFree(dy1_t); (void)cudaFree(dy2_t); (void)cudaFree(dy3_t);
        (void)cudaFree(d_oi8_ref); (void)cudaFree(d_oi8_t32);
        (void)cudaFree(d_os_ref); (void)cudaFree(d_osum_ref);
        (void)cudaFree(d_os_t32); (void)cudaFree(d_osum_t32);

        // Microbenchmark Q4_K vs Q4K_T16 (BN=64, 256T) at Muse-Glimmer FFN shape (M=16, N=19968, K=6656)
        {
            const int Mb = 16, Nb = 19968, Kb = 6656;
            const size_t w_bytes = size_t(Nb) * size_t(Kb >> 8) * 144ULL;
            void *dw_q4k = nullptr, *dw_t16 = nullptr;
            int8_t* dxb_i8 = nullptr;
            float *dxb_s = nullptr, *dxb_sum = nullptr, *dyb = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw_q4k, w_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dw_t16, w_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dxb_i8, size_t(Mb) * Kb));
            HF_CUDA_CHECK(cudaMalloc(&dxb_s, size_t(Mb) * (Kb >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxb_sum, size_t(Mb) * (Kb >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyb, size_t(Mb) * Nb * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(dw_q4k, 0x11, w_bytes));
            HF_CUDA_CHECK(cudaMemset(dxb_i8, 1, size_t(Mb) * Kb));
            launch_ggml_q4k_repack_t16(dw_q4k, dw_t16, Nb, Kb, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            auto bench_fn = [&](const char* name, auto fn) {
                for (int i = 0; i < 5; ++i) fn();
                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int i = 0; i < 52; ++i) fn();
                HF_CUDA_CHECK(cudaEventRecord(e1));
                HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                const double gb = (52.0 * double(w_bytes)) / 1e9;
                std::printf("  BENCH %-12s (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n",
                            name, Nb, Kb, ms, gb / (ms * 1e-3));
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
            };
            bench_fn("Q4_K_q8in", [&]() {
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
            });
            bench_fn("Q4K_T16_BN64", [&]() {
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
            });
            // Verify parity at N=19968, K=6656!
            {
                std::vector<float> hy_q(size_t(Mb) * Nb), hy_t(size_t(Mb) * Nb);
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyb, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyb, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float md = 0.0f;
                for (size_t i = 0; i < hy_q.size(); ++i) md = std::max(md, std::fabs(hy_q[i] - hy_t[i]));
                std::printf("  PARITY Q4K_T16 (M=%d N=%d K=%d): max_diff=%.2e\n", Mb, Nb, Kb, md);
            }
            bench_fn("Q4_K_wo", [&]() {
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, 6656, 4096, nullptr);
            });
            bench_fn("Q4K_T16_wo", [&]() {
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, 6656, 4096, nullptr);
            });
            if (std::getenv("NEFON_BENCH_COLD") != nullptr) {
                const int n_cold = 8; // 8 * 74.76 MB = 598 MB >> 96 MB Infinity Cache
                std::vector<void*> cold_q(n_cold), cold_t(n_cold);
                for (int i = 0; i < n_cold; ++i) {
                    HF_CUDA_CHECK(cudaMalloc(&cold_q[i], w_bytes));
                    HF_CUDA_CHECK(cudaMalloc(&cold_t[i], w_bytes));
                    HF_CUDA_CHECK(cudaMemset(cold_q[i], 0x11 + i, w_bytes));
                    launch_ggml_q4k_repack_t16(cold_q[i], cold_t[i], Nb, Kb, nullptr);
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                auto bench_cold = [&](const char* cname, auto fn) {
                    for (int i = 0; i < n_cold; ++i) fn(i);
                    cudaEvent_t e0, e1;
                    HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int r = 0; r < 52; ++r) fn(r % n_cold);
                    HF_CUDA_CHECK(cudaEventRecord(e1));
                    HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    const double gb = (52.0 * double(w_bytes)) / 1e9;
                    std::printf("  COLD  %-12s (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n",
                                cname, Nb, Kb, ms, gb / (ms * 1e-3));
                    HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                };
                bench_cold("Q4_K_q8in", [&](int idx) {
                    launch_ggml_q4k_linear_q8_in(cold_q[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                });
                bench_cold("Q4K_T16_BN32", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, false);
                });
                // Repack cold_t with kmaj=true (1024-row bands) and verify parity + cold bandwidth
                for (int i = 0; i < n_cold; ++i) {
                    launch_ggml_q4k_repack_t16(cold_q[i], cold_t[i], Nb, Kb, nullptr, true);
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                {
                    std::vector<float> hy_q(size_t(Mb) * Nb), hy_k(size_t(Mb) * Nb);
                    launch_ggml_q4k_linear_q8_in(cold_q[0], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyb, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[0], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(hy_k.data(), dyb, hy_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float md = 0.0f;
                    for (size_t i = 0; i < hy_q.size(); ++i) md = std::max(md, std::fabs(hy_q[i] - hy_k[i]));
                    std::printf("  PARITY T16_KMAJ (M=%d N=%d K=%d): max_diff=%.2e\n", Mb, Nb, Kb, md);
                    if (md > 1e-3f) { std::fprintf(stderr, "FAIL T16_KMAJ!\n"); return 1; }
                }
                {
                    std::vector<float> hy_q1(Nb), hy_k1(Nb);
                    launch_ggml_q4k_linear_q8_in(cold_q[0], dxb_i8, dxb_s, dxb_sum, dyb, 1, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q1.data(), dyb, hy_q1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[0], dxb_i8, dxb_s, dxb_sum, dyb, 1, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(hy_k1.data(), dyb, hy_k1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float md1 = 0.0f;
                    for (size_t i = 0; i < hy_q1.size(); ++i) md1 = std::max(md1, std::fabs(hy_q1[i] - hy_k1[i]));
                    std::printf("  PARITY T16_KMAJ (M=1 N=%d K=%d): max_diff=%.2e\n", Nb, Kb, md1);
                    if (md1 > 1e-3f) { std::fprintf(stderr, "FAIL T16_KMAJ M=1!\n"); return 1; }
                }
                bench_cold("T16_KMAJ_1024", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true);
                });
                bench_cold("T16_M8_KMAJ", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, 8, Nb, Kb, nullptr, true);
                });
                int8_t* d_gus_i8 = nullptr;
                float *d_gus_s = nullptr, *d_gus_sum = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&d_gus_i8, size_t(Mb) * Nb));
                HF_CUDA_CHECK(cudaMalloc(&d_gus_s, size_t(Mb) * (Nb >> 5) * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&d_gus_sum, size_t(Mb) * (Nb >> 5) * sizeof(float)));
                {
                    std::vector<int8_t> h_ref(size_t(8) * Nb), h_got(size_t(8) * Nb);
                    launch_ggml_q4k_gate_up_silu_q8_in(cold_q[0], cold_q[1], dxb_i8, dxb_s, dxb_sum,
                                                       d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_gus_i8, h_ref.size(), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[0], cold_t[1], dxb_i8, dxb_s, dxb_sum,
                                                           d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(h_got.data(), d_gus_i8, h_got.size(), cudaMemcpyDeviceToHost));
                    int md_g = 0;
                    for (size_t i = 0; i < h_ref.size(); ++i) md_g = std::max(md_g, std::abs(int(h_ref[i]) - int(h_got[i])));
                    std::printf("  PARITY T16_GUS_M8 (M=8 N=%d K=%d): max_i8_diff=%d\n", Nb, Kb, md_g);
                    if (md_g > 1) { std::fprintf(stderr, "FAIL T16_GUS_M8!\n"); return 1; }
                }
                {
                    std::vector<int8_t> h_ref16(size_t(16) * Nb), h_got16(size_t(16) * Nb);
                    launch_ggml_q4k_gate_up_silu_q8_in(cold_q[0], cold_q[1], dxb_i8, dxb_s, dxb_sum,
                                                       d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(h_ref16.data(), d_gus_i8, h_ref16.size(), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[0], cold_t[1], dxb_i8, dxb_s, dxb_sum,
                                                           d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(h_got16.data(), d_gus_i8, h_got16.size(), cudaMemcpyDeviceToHost));
                    int md_g16 = 0;
                    for (size_t i = 0; i < h_ref16.size(); ++i) md_g16 = std::max(md_g16, std::abs(int(h_ref16[i]) - int(h_got16[i])));
                    std::printf("  PARITY T16_GUS_M16 (M=16 N=%d K=%d): max_i8_diff=%d\n", Nb, Kb, md_g16);
                    if (md_g16 > 1) { std::fprintf(stderr, "FAIL T16_GUS_M16!\n"); return 1; }
                    bench_cold("T16_GUS_M16", [&](int idx) {
                        const int j = (idx * 2) % n_cold;
                        launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[j], cold_t[(j + 1) % n_cold],
                                                               dxb_i8, dxb_s, dxb_sum,
                                                               d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr, true);
                    });
                }
                bench_cold("T16_GUS_M8", [&](int idx) {
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        cold_t[idx], cold_t[(idx + 1) % n_cold], dxb_i8, dxb_s, dxb_sum,
                        d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr, true);
                });
                bench_cold("Q4K_T16_GUS", [&](int idx) {
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        cold_t[idx], cold_t[(idx + 1) % n_cold], dxb_i8, dxb_s, dxb_sum,
                        d_gus_i8, d_gus_s, d_gus_sum, Mb, Nb, Kb, nullptr, true);
                });
                bench_cold("RAW_U4_READ", [&](int idx) {
                    bench_raw_u4_read_kernel<<<624, 256>>>(
                        reinterpret_cast<const uint4*>(cold_t[idx]),
                        reinterpret_cast<uint32_t*>(dyb),
                        w_bytes / sizeof(uint4));
                });
                bench_cold("Q4_K_ffndn", [&](int idx) {
                    launch_ggml_q4k_linear_q8_in(cold_q[idx], d_gus_i8, d_gus_s, d_gus_sum, dyb, Mb, 6656, 19968, nullptr);
                });
                bench_cold("T16_ffndn", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], d_gus_i8, d_gus_s, d_gus_sum, dyb, Mb, 6656, 19968, nullptr);
                });
                // Benchmark compact Q4K_U16 (2,176 B/tile) + X128 per-128 activation fastpath!
                for (int i = 0; i < n_cold; ++i) {
                    launch_ggml_q4k_repack_t16(cold_q[i], cold_t[i], Nb, Kb, nullptr, true, true);
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                bench_cold("U16_KMAJ_p32", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true, true, false);
                });
                bench_cold("U16_KMAJ_x128", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true, true, true);
                });
                bench_cold("U16_GUS_x128", [&](int idx) {
                    const int j = (idx * 2) % n_cold;
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[j], cold_t[(j + 1) % n_cold],
                                                           dxb_i8, dxb_s, dxb_sum,
                                                           d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr, true, true, true);
                });
                bench_cold("U16_ffndn_p32", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], d_gus_i8, d_gus_s, d_gus_sum, dyb, Mb, 6656, 19968, nullptr, true, true, false);
                });
                (void)cudaFree(d_gus_i8); (void)cudaFree(d_gus_s); (void)cudaFree(d_gus_sum);
                for (int i = 0; i < n_cold; ++i) {
                    (void)cudaFree(cold_q[i]);
                    (void)cudaFree(cold_t[i]);
                }
            }
            (void)cudaFree(dw_q4k); (void)cudaFree(dw_t16);
            (void)cudaFree(dxb_i8); (void)cudaFree(dxb_s); (void)cudaFree(dxb_sum); (void)cudaFree(dyb);
        }
    }

    // Parity test for IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ4_XS INT8 WMMA (q8_in)
    if (has_fused_moe_wmma()) {
        const uint32_t iq_types[] = {
            uint32_t(GgmlType::IQ3_S),
            uint32_t(GgmlType::IQ3_XXS),
            uint32_t(GgmlType::IQ2_XXS),
            uint32_t(GgmlType::IQ2_XS),
            uint32_t(GgmlType::IQ2_S),
            uint32_t(GgmlType::IQ4_XS),
            uint32_t(GgmlType::Q3_K),
            uint32_t(GgmlType::IQ1_S),
            uint32_t(GgmlType::IQ1_M),
            uint32_t(GgmlType::Q8_0),
            uint32_t(GgmlType::Q2_K),
            uint32_t(GgmlType::Q2_0),
        };
        const int Mq = 16, Nq = 128, Kq = 512;
        const int ngq = Kq / 32;
        std::vector<int8_t> h_xi8(size_t(Mq) * size_t(Kq));
        std::vector<float> h_xs(size_t(Mq) * size_t(ngq));
        std::vector<float> h_xf(size_t(Mq) * size_t(Kq));
        std::uniform_int_distribution<int> i8_dist(-120, 120);
        for (int m = 0; m < Mq; ++m) {
            for (int g = 0; g < ngq; ++g) {
                const float sc = 0.01f * (1.0f + 0.5f * x_dist(rng));
                h_xs[size_t(m) * size_t(ngq) + size_t(g)] = sc;
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = int8_t(i8_dist(rng));
                    h_xi8[size_t(m) * size_t(Kq) + size_t(g) * 32 + size_t(j)] = q;
                    h_xf[size_t(m) * size_t(Kq) + size_t(g) * 32 + size_t(j)] = float(q) * sc;
                }
            }
        }
        int8_t* d_xi8 = nullptr;
        float *d_xs = nullptr, *d_xf = nullptr, *d_yq = nullptr, *d_yr = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_xi8, h_xi8.size()));
        HF_CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_yq, size_t(Mq) * size_t(Nq) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_yr, size_t(Mq) * size_t(Nq) * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (uint32_t t : iq_types) {
            if (!supports_iq_linear_q8_in(t)) {
                std::fprintf(stderr, "FAIL: supports_iq_linear_q8_in(%u) returned false\n", t);
                return 1;
            }
            std::vector<uint8_t> h_w;
            fill_valid_quant_bytes(t, h_w, Nq, Kq, rng);
            void* d_w = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
            HF_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

            if (!launch_ggml_iq_linear_q8_in(t, d_w, d_xi8, d_xs, d_yq, Mq, Nq, Kq, nullptr)) {
                std::fprintf(stderr, "FAIL: launch_ggml_iq_linear_q8_in(%u) returned false\n", t);
                return 1;
            }
            launch_ggml_linear(t, d_w, d_xf, d_yr, Mq, Nq, Kq, d_x_bf, d_w_bf, size_t(Nq) * size_t(Kq), d_y_bf, cublas, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> hyq(size_t(Mq) * size_t(Nq)), hyr(size_t(Mq) * size_t(Nq));
            HF_CUDA_CHECK(cudaMemcpy(hyq.data(), d_yq, hyq.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hyr.data(), d_yr, hyr.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_diff = 0.0f;
            for (size_t i = 0; i < hyq.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(hyq[i] - hyr[i]));
            }
            if (max_diff > 0.05f || !std::isfinite(max_diff)) {
                std::fprintf(stderr, "FAIL: iq_q8in type=%s max_diff=%.6f\n", ggml_type_name(t), max_diff);
                return 1;
            }
            std::printf("  [PASS] iq_q8in %-8s max_diff=%.6f\n", ggml_type_name(t), max_diff);
            (void)cudaFree(d_w);
        }
        if (std::getenv("NEFON_BENCH_COLD") != nullptr) {
            const int Mb = 16, Nb = 19968, Kb = 6656, n_cold = 8;
            const int ngb = Kb / 32;
            int8_t* dxb_i8 = nullptr; float *dxb_s = nullptr, *dyb = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dxb_i8, size_t(Mb) * Kb));
            HF_CUDA_CHECK(cudaMalloc(&dxb_s, size_t(Mb) * ngb * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyb, size_t(Mb) * Nb * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(dxb_i8, 1, size_t(Mb) * Kb));
            HF_CUDA_CHECK(cudaMemset(dxb_s, 0, size_t(Mb) * ngb * sizeof(float)));
            const uint32_t bench_types[] = {
                uint32_t(GgmlType::IQ3_XXS),
                uint32_t(GgmlType::IQ3_S),
                uint32_t(GgmlType::IQ2_S),
                uint32_t(GgmlType::Q3_K),
            };
            for (uint32_t bt : bench_types) {
                const size_t wb = size_t(Nb) * row_bytes(bt, Kb);
                std::vector<void*> cw(n_cold);
                for (int i = 0; i < n_cold; ++i) {
                    HF_CUDA_CHECK(cudaMalloc(&cw[i], wb));
                    HF_CUDA_CHECK(cudaMemset(cw[i], 0x11 + i, wb));
                }
                for (int i = 0; i < n_cold; ++i) {
                    launch_ggml_iq_linear_q8_in(bt, cw[i], dxb_i8, dxb_s, dyb, Mb, Nb, Kb, nullptr);
                }
                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int it = 0; it < 52; ++it) {
                    launch_ggml_iq_linear_q8_in(bt, cw[it % n_cold], dxb_i8, dxb_s, dyb, Mb, Nb, Kb, nullptr);
                }
                HF_CUDA_CHECK(cudaEventRecord(e1));
                HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                const double gb = 52.0 * double(wb) / 1e9;
                std::printf("  COLD  %-8s     (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n",
                            ggml_type_name(bt), Nb, Kb, ms, gb / (ms * 1e-3));
                // Compare direct T32 (no LDS staging) on same weights
                {
                    std::vector<uint8_t> h_raw(wb), h_t32(wb);
                    HF_CUDA_CHECK(cudaMemcpy(h_raw.data(), cw[0], wb, cudaMemcpyDeviceToHost));
                    repack_iq_to_t32_cpu(bt, h_raw.data(), h_t32.data(), Nb, Kb);
                    std::vector<void*> ct(n_cold, nullptr);
                    for (int i = 0; i < n_cold; ++i) {
                        HF_CUDA_CHECK(cudaMalloc(&ct[i], wb));
                        HF_CUDA_CHECK(cudaMemcpy(ct[i], h_t32.data(), wb, cudaMemcpyHostToDevice));
                    }
                    float* dy_ref = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(Mb) * Nb * sizeof(float)));
                    launch_ggml_iq_linear_q8_in(bt, cw[0], dxb_i8, dxb_s, dy_ref, Mb, Nb, Kb, nullptr);
                    launch_ggml_iq_t32_linear_q8_in(bt, ct[0], dxb_i8, dxb_s, dyb, Mb, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> yr(size_t(Mb) * Nb), yt(size_t(Mb) * Nb);
                    HF_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref, yr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(yt.data(), dyb, yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    double max_diff = 0.0;
                    for (size_t i = 0; i < yr.size(); ++i) max_diff = std::max(max_diff, double(std::fabs(yr[i] - yt[i])));
                    for (int i = 0; i < n_cold; ++i) {
                        launch_ggml_iq_t32_linear_q8_in(bt, ct[i], dxb_i8, dxb_s, dyb, Mb, Nb, Kb, nullptr);
                    }
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int it = 0; it < 52; ++it) {
                        launch_ggml_iq_t32_linear_q8_in(bt, ct[it % n_cold], dxb_i8, dxb_s, dyb, Mb, Nb, Kb, nullptr);
                    }
                    HF_CUDA_CHECK(cudaEventRecord(e1));
                    HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float tms = 0.0f;
                    HF_CUDA_CHECK(cudaEventElapsedTime(&tms, e0, e1));
                    std::printf("  COLD  %-8s T32 (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s) diff=%.2e\n",
                                ggml_type_name(bt), Nb, Kb, tms, gb / (tms * 1e-3), max_diff);
                    (void)cudaFree(dy_ref);
                    for (int i = 0; i < n_cold; ++i) (void)cudaFree(ct[i]);
                }
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                for (int i = 0; i < n_cold; ++i) (void)cudaFree(cw[i]);
            }
            // ffn_dn shape (52x M=16 N=6656 K=19968) + lm_head shape (1x M=16 N=202048 K=6656)
            {
                const int Nd = 6656, Kd = 19968, ngd = Kd / 32;
                int8_t* dxd_i8 = nullptr; float *dxd_s = nullptr, *dyd = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dxd_i8, size_t(Mb) * Kd));
                HF_CUDA_CHECK(cudaMalloc(&dxd_s, size_t(Mb) * ngd * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyd, size_t(Mb) * Nd * sizeof(float)));
                HF_CUDA_CHECK(cudaMemset(dxd_i8, 1, size_t(Mb) * Kd));
                HF_CUDA_CHECK(cudaMemset(dxd_s, 0, size_t(Mb) * ngd * sizeof(float)));
                for (uint32_t bt : {uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::Q3_K)}) {
                    const size_t wb = size_t(Nd) * row_bytes(bt, Kd);
                    std::vector<void*> cw(n_cold), ct(n_cold);
                    std::vector<uint8_t> h_raw(wb), h_t32(wb);
                    for (int i = 0; i < n_cold; ++i) {
                        HF_CUDA_CHECK(cudaMalloc(&cw[i], wb));
                        HF_CUDA_CHECK(cudaMemset(cw[i], 0x11 + i, wb));
                    }
                    HF_CUDA_CHECK(cudaMemcpy(h_raw.data(), cw[0], wb, cudaMemcpyDeviceToHost));
                    repack_iq_to_t32_cpu(bt, h_raw.data(), h_t32.data(), Nd, Kd);
                    for (int i = 0; i < n_cold; ++i) {
                        HF_CUDA_CHECK(cudaMalloc(&ct[i], wb));
                        HF_CUDA_CHECK(cudaMemcpy(ct[i], h_t32.data(), wb, cudaMemcpyHostToDevice));
                    }
                    cudaEvent_t e0, e1;
                    HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                    for (int i = 0; i < n_cold; ++i) launch_ggml_iq_linear_q8_in(bt, cw[i], dxd_i8, dxd_s, dyd, Mb, Nd, Kd, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int it = 0; it < 52; ++it) launch_ggml_iq_linear_q8_in(bt, cw[it % n_cold], dxd_i8, dxd_s, dyd, Mb, Nd, Kd, nullptr);
                    HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    const double gb = 52.0 * double(wb) / 1e9;
                    std::printf("  COLD  %-8s     (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n", ggml_type_name(bt), Nd, Kd, ms, gb / (ms * 1e-3));
                    for (int i = 0; i < n_cold; ++i) launch_ggml_iq_t32_linear_q8_in(bt, ct[i], dxd_i8, dxd_s, dyd, Mb, Nd, Kd, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int it = 0; it < 52; ++it) launch_ggml_iq_t32_linear_q8_in(bt, ct[it % n_cold], dxd_i8, dxd_s, dyd, Mb, Nd, Kd, nullptr);
                    HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float tms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&tms, e0, e1));
                    std::printf("  COLD  %-8s T32 (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n", ggml_type_name(bt), Nd, Kd, tms, gb / (tms * 1e-3));
                    HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                    for (int i = 0; i < n_cold; ++i) { (void)cudaFree(cw[i]); (void)cudaFree(ct[i]); }
                }
                (void)cudaFree(dxd_i8); (void)cudaFree(dxd_s); (void)cudaFree(dyd);

                // lm_head shape: IQ4_XS N=202048 K=6656
                const int Nl = 202048, Kl = 6656;
                const uint32_t lt = uint32_t(GgmlType::IQ4_XS);
                const size_t wbl = size_t(Nl) * row_bytes(lt, Kl);
                void* cwl = nullptr; void* ctl = nullptr; float* dyl = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&cwl, wbl)); HF_CUDA_CHECK(cudaMemset(cwl, 0x11, wbl));
                HF_CUDA_CHECK(cudaMalloc(&ctl, wbl));
                HF_CUDA_CHECK(cudaMalloc(&dyl, size_t(Mb) * Nl * sizeof(float)));
                std::vector<uint8_t> hl_raw(wbl), hl_t32(wbl);
                HF_CUDA_CHECK(cudaMemcpy(hl_raw.data(), cwl, wbl, cudaMemcpyDeviceToHost));
                repack_iq_to_t32_cpu(lt, hl_raw.data(), hl_t32.data(), Nl, Kl);
                HF_CUDA_CHECK(cudaMemcpy(ctl, hl_t32.data(), wbl, cudaMemcpyHostToDevice));
                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                launch_ggml_iq_linear_q8_in(lt, cwl, dxb_i8, dxb_s, dyl, Mb, Nl, Kl, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int it = 0; it < 10; ++it) launch_ggml_iq_linear_q8_in(lt, cwl, dxb_i8, dxb_s, dyl, Mb, Nl, Kl, nullptr);
                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float lms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&lms, e0, e1));
                const double gbl = 10.0 * double(wbl) / 1e9;
                std::printf("  COLD  IQ4_XS       (10x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n", Nl, Kl, lms, gbl / (lms * 1e-3));
                launch_ggml_iq_t32_linear_q8_in(lt, ctl, dxb_i8, dxb_s, dyl, Mb, Nl, Kl, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int it = 0; it < 10; ++it) launch_ggml_iq_t32_linear_q8_in(lt, ctl, dxb_i8, dxb_s, dyl, Mb, Nl, Kl, nullptr);
                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ltms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ltms, e0, e1));
                std::printf("  COLD  IQ4_XS   T32 (10x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n", Nl, Kl, ltms, gbl / (ltms * 1e-3));
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                (void)cudaFree(cwl); (void)cudaFree(ctl); (void)cudaFree(dyl);
            }
            // Prefill M=2048 parity + benchmark: INT8 WMMA vs rocBLAS BF16
            {
                const int Mp = 2048, Np = 19968, Kp = 6656, ngp = Kp / 32;
                int8_t* dxp_i8 = nullptr; float *dxp_s = nullptr, *dxp_f = nullptr, *dyp_q = nullptr, *dyp_r = nullptr;
                __nv_bfloat16 *dxp_bf = nullptr, *dwp_bf = nullptr, *dyp_bf = nullptr;
                const size_t wp_bf_elems = size_t(2048) * Kp;
                HF_CUDA_CHECK(cudaMalloc(&dxp_i8, size_t(Mp) * Kp));
                HF_CUDA_CHECK(cudaMalloc(&dxp_s, size_t(Mp) * ngp * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxp_f, size_t(Mp) * Kp * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxp_bf, size_t(Mp) * Kp * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dwp_bf, wp_bf_elems * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dyp_bf, size_t(Mp) * Np * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dyp_q, size_t(Mp) * Np * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyp_r, size_t(Mp) * Np * sizeof(float)));
                std::vector<int8_t> hxp_i8(size_t(Mp) * Kp, int8_t(3));
                std::vector<float> hxp_s(size_t(Mp) * ngp, 0.01f);
                std::vector<__nv_bfloat16> hxp_bf(size_t(Mp) * Kp);
                for (size_t i = 0; i < size_t(Mp) * Kp; ++i) {
                    const int8_t v = int8_t((i % 11) - 5);
                    hxp_i8[i] = v;
                    hxp_bf[i] = __float2bfloat16(float(v) * 0.01f);
                }
                HF_CUDA_CHECK(cudaMemcpy(dxp_i8, hxp_i8.data(), size_t(Mp) * Kp, cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxp_s, hxp_s.data(), size_t(Mp) * ngp * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxp_bf, hxp_bf.data(), size_t(Mp) * Kp * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                std::vector<uint8_t> hw;
                fill_valid_quant_bytes(uint32_t(GgmlType::IQ3_XXS), hw, Np, Kp, rng);
                void* dwp = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dwp, hw.size()));
                HF_CUDA_CHECK(cudaMemcpy(dwp, hw.data(), hw.size(), cudaMemcpyHostToDevice));
                launch_ggml_iq_linear_q8_in(uint32_t(GgmlType::IQ3_XXS), dwp, dxp_i8, dxp_s, dyp_q, Mp, Np, Kp, nullptr);
                launch_ggml_linear_bf16_in(uint32_t(GgmlType::IQ3_XXS), dwp, dxp_bf, dyp_r, Mp, Np, Kp, dwp_bf, wp_bf_elems, dyp_bf, cublas, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                {
                    std::vector<uint8_t> hwp_t32(hw.size());
                    repack_iq_to_t32_cpu(uint32_t(GgmlType::IQ3_XXS), hw.data(), hwp_t32.data(), Np, Kp);
                    void* dwp_t32 = nullptr;
                    float* dyp_t32 = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dwp_t32, hw.size()));
                    HF_CUDA_CHECK(cudaMalloc(&dyp_t32, size_t(Mp) * Np * sizeof(float)));
                    HF_CUDA_CHECK(cudaMemcpy(dwp_t32, hwp_t32.data(), hw.size(), cudaMemcpyHostToDevice));
                    launch_ggml_iq_t32_linear_q8_in(uint32_t(GgmlType::IQ3_XXS), dwp_t32, dxp_i8, dxp_s, dyp_t32, Mp, Np, Kp, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> hy_q(size_t(Mp) * Np), hy_t(size_t(Mp) * Np);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyp_q, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyp_t32, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    double md = 0.0;
                    for (size_t i = 0; i < hy_q.size(); ++i) md = std::max(md, double(std::fabs(hy_q[i] - hy_t[i])));
                    std::printf("  [CHECK] iq_t32 prefill M=2048 IQ3_XXS max_diff=%.6f\n", md);
                    // Check T32 parity across all IQ q8in types at M=16 and M=64
                    const uint32_t all_iq[] = {
                        uint32_t(GgmlType::IQ3_S), uint32_t(GgmlType::IQ3_XXS),
                        uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_XS),
                        uint32_t(GgmlType::IQ2_S), uint32_t(GgmlType::IQ4_XS),
                        uint32_t(GgmlType::Q3_K), uint32_t(GgmlType::IQ1_S),
                        uint32_t(GgmlType::IQ1_M), uint32_t(GgmlType::Q8_0),
                        uint32_t(GgmlType::Q2_K), uint32_t(GgmlType::Q2_0),
                    };
                    for (uint32_t ct : all_iq) {
                        for (int Mc : {1, 8, 16, 64}) {
                            const int Nc = 512, Kc = 1024;
                            std::vector<uint8_t> hcr, hct;
                            fill_valid_quant_bytes(ct, hcr, Nc, Kc, rng);
                            hct.resize(hcr.size());
                            repack_iq_to_t32_cpu(ct, hcr.data(), hct.data(), Nc, Kc);
                            void *dcr = nullptr, *dct = nullptr; float *dyr = nullptr, *dyt = nullptr;
                            HF_CUDA_CHECK(cudaMalloc(&dcr, hcr.size())); HF_CUDA_CHECK(cudaMalloc(&dct, hct.size()));
                            HF_CUDA_CHECK(cudaMalloc(&dyr, size_t(Mc) * Nc * sizeof(float)));
                            HF_CUDA_CHECK(cudaMalloc(&dyt, size_t(Mc) * Nc * sizeof(float)));
                            HF_CUDA_CHECK(cudaMemcpy(dcr, hcr.data(), hcr.size(), cudaMemcpyHostToDevice));
                            HF_CUDA_CHECK(cudaMemcpy(dct, hct.data(), hct.size(), cudaMemcpyHostToDevice));
                            launch_ggml_iq_linear_q8_in(ct, dcr, dxp_i8, dxp_s, dyr, Mc, Nc, Kc, nullptr);
                            launch_ggml_iq_t32_linear_q8_in(ct, dct, dxp_i8, dxp_s, dyt, Mc, Nc, Kc, nullptr);
                            HF_CUDA_CHECK(cudaDeviceSynchronize());
                            std::vector<float> v1(size_t(Mc) * Nc), v2(size_t(Mc) * Nc);
                            HF_CUDA_CHECK(cudaMemcpy(v1.data(), dyr, v1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                            HF_CUDA_CHECK(cudaMemcpy(v2.data(), dyt, v2.size() * sizeof(float), cudaMemcpyDeviceToHost));
                            double cmd = 0.0;
                            for (size_t i = 0; i < v1.size(); ++i) cmd = std::max(cmd, double(std::fabs(v1[i] - v2[i])));
                            if (cmd > 1e-4) {
                                std::printf("  [FAIL] iq_t32 M=%d %-8s max_diff=%.6f\n", Mc, ggml_type_name(ct), cmd);
                            }
                            (void)cudaFree(dcr); (void)cudaFree(dct); (void)cudaFree(dyr); (void)cudaFree(dyt);
                        }
                    }
                    std::printf("  [CHECK] iq_t32 all 12 types x {M=1,16,64} done\n");
                    (void)cudaFree(dwp_t32); (void)cudaFree(dyp_t32);
                }
                {
                    std::vector<float> hy_q(size_t(Mp) * Np), hy_r(size_t(Mp) * Np);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyp_q, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dyp_r, hy_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    double max_abs = 0.0, max_ref = 0.0;
                    for (size_t i = 0; i < hy_q.size(); ++i) {
                        max_abs = std::max(max_abs, double(std::fabs(hy_q[i] - hy_r[i])));
                        max_ref = std::max(max_ref, double(std::fabs(hy_r[i])));
                    }
                    const double rel = max_abs / std::max(max_ref, 1e-6);
                    std::printf("  [PASS] iq_q8in prefill M=2048 IQ3_XXS max_diff=%.6f rel=%.6f\n", max_abs, rel);
                    if (rel > 0.02) {
                        std::fprintf(stderr, "FAIL iq_q8in prefill M=2048 rel=%.6f > 0.02\n", rel);
                        return 1;
                    }
                }
                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int it = 0; it < 10; ++it) {
                    launch_ggml_iq_linear_q8_in(uint32_t(GgmlType::IQ3_XXS), dwp, dxp_i8, dxp_s, dyp_q, Mp, Np, Kp, nullptr);
                }
                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms_i8 = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms_i8, e0, e1));
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int it = 0; it < 10; ++it) {
                    launch_ggml_linear_bf16_in(uint32_t(GgmlType::IQ3_XXS), dwp, dxp_bf, dyp_r, Mp, Np, Kp, dwp_bf, wp_bf_elems, dyp_bf, cublas, nullptr);
                }
                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms_bf = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms_bf, e0, e1));
                const double tflops = 10.0 * 2.0 * double(Mp) * double(Np) * double(Kp) / 1e12;
                std::printf("  PREFILL IQ3_XXS M=2048: int8_wmma=%.2f ms (%.1f TFLOPS) vs rocblas_bf16=%.2f ms (%.1f TFLOPS)\n",
                            ms_i8 / 10.0, tflops / (ms_i8 * 1e-3), ms_bf / 10.0, tflops / (ms_bf * 1e-3));
                {
                    int8_t* dy_fused_i8 = nullptr;
                    float* dy_fused_s = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dy_fused_i8, size_t(Mp) * Np));
                    HF_CUDA_CHECK(cudaMalloc(&dy_fused_s, size_t(Mp) * (Np / 32) * sizeof(float)));
                    const bool ok = launch_ggml_iq_gate_up_silu_q8_in(
                        uint32_t(GgmlType::IQ3_XXS), dwp,
                        uint32_t(GgmlType::IQ3_XXS), dwp,
                        dxp_i8, dxp_s, dy_fused_i8, dy_fused_s, Mp, Np, Kp, nullptr);
                    if (!ok) {
                        std::fprintf(stderr, "FAIL launch_ggml_iq_gate_up_silu_q8_in returned false\n");
                        return 1;
                    }
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<int8_t> hf_i8(size_t(Mp) * Np);
                    std::vector<float> hf_s(size_t(Mp) * (Np / 32));
                    std::vector<float> hy_q(size_t(Mp) * Np);
                    HF_CUDA_CHECK(cudaMemcpy(hf_i8.data(), dy_fused_i8, hf_i8.size(), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hf_s.data(), dy_fused_s, hf_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyp_q, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    double max_abs = 0.0, max_ref = 0.0;
                    for (int m = 0; m < Mp; ++m) {
                        for (int n = 0; n < Np; ++n) {
                            const size_t idx = size_t(m) * Np + n;
                            const float got = float(hf_i8[idx]) * hf_s[size_t(m) * (Np / 32) + (n >> 5)];
                            const float g = hy_q[idx];
                            const float ref = (g / (1.0f + std::exp(-g))) * g;
                            max_abs = std::max(max_abs, double(std::fabs(got - ref)));
                            max_ref = std::max(max_ref, double(std::fabs(ref)));
                        }
                    }
                    const double rel = max_abs / std::max(max_ref, 1e-6);
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int it = 0; it < 10; ++it) {
                        launch_ggml_iq_gate_up_silu_q8_in(
                            uint32_t(GgmlType::IQ3_XXS), dwp,
                            uint32_t(GgmlType::IQ3_XXS), dwp,
                            dxp_i8, dxp_s, dy_fused_i8, dy_fused_s, Mp, Np, Kp, nullptr);
                    }
                    HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms_gu = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms_gu, e0, e1));
                    std::printf("  [PASS] iq_q8in fused gate_up_silu M=2048 IQ3_XXS rel=%.6f time=%.2f ms (%.1f TFLOPS)\n",
                                rel, ms_gu / 10.0, (2.0 * tflops) / (ms_gu * 1e-3));
                    if (rel > 0.02) {
                        std::fprintf(stderr, "FAIL iq_q8in fused gate_up_silu rel=%.6f > 0.02\n", rel);
                        return 1;
                    }
                    (void)cudaFree(dy_fused_i8); (void)cudaFree(dy_fused_s);
                }
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                (void)cudaFree(dwp); (void)cudaFree(dxp_i8); (void)cudaFree(dxp_s); (void)cudaFree(dxp_f);
                (void)cudaFree(dxp_bf); (void)cudaFree(dwp_bf); (void)cudaFree(dyp_bf);
                (void)cudaFree(dyp_q); (void)cudaFree(dyp_r);
            }

            // Parity + speedup benchmark for IQ_T32 BF16+rocBLAS (M=64, 136, 512) and BM64 split-K (M=30)
            {
                const int Np = 4096, Kp = 6656; // exact Muse-Glimmer-30B wq/wgate/wo dimensions
                const uint32_t iq_types[] = {
                    uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S),
                    uint32_t(GgmlType::IQ2_S),   uint32_t(GgmlType::IQ2_XS),
                    uint32_t(GgmlType::Q3_K),    uint32_t(GgmlType::Q2_K),
                    uint32_t(GgmlType::IQ4_XS),  uint32_t(GgmlType::Q8_0)
                };
                const int M_max = 512;
                std::vector<float> hxf(size_t(M_max) * Kp);
                std::vector<int8_t> hxi8(size_t(M_max) * Kp);
                std::vector<float> hxs(size_t(M_max) * (Kp / 32));
                for (int m = 0; m < M_max; ++m) {
                    for (int g = 0; g < Kp / 32; ++g) {
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            float v = x_dist(rng);
                            hxf[size_t(m) * Kp + g * 32 + j] = v;
                            amax = std::max(amax, std::fabs(v));
                        }
                        float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                        hxs[size_t(m) * (Kp / 32) + g] = sc;
                        for (int j = 0; j < 32; ++j) {
                            hxi8[size_t(m) * Kp + g * 32 + j] = static_cast<int8_t>(std::lrintf(hxf[size_t(m) * Kp + g * 32 + j] / sc));
                        }
                    }
                }
                float *dxf = nullptr, *dxs = nullptr, *dy_ref = nullptr, *dy_t32 = nullptr;
                int8_t *dxi8 = nullptr;
                __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr;
                const size_t wbf_elems = size_t(Np) * size_t(Kp);
                HF_CUDA_CHECK(cudaMalloc(&dxf, hxf.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxi8, hxi8.size()));
                HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxbf, size_t(M_max) * Kp * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dwbf, wbf_elems * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dybf, size_t(M_max) * Np * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M_max) * Np * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dy_t32, size_t(M_max) * Np * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(dxf, hxf.data(), hxf.size() * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxi8, hxi8.data(), hxi8.size(), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));
                launch_f32_to_bf16(dxf, dxbf, size_t(M_max) * Kp, nullptr);

                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0));
                HF_CUDA_CHECK(cudaEventCreate(&e1));

                for (uint32_t t : iq_types) {
                    const size_t rb = row_bytes(t, Kp);
                    std::vector<uint8_t> hw(size_t(Np) * rb), hw_t32(size_t(Np) * rb);
                    fill_valid_quant_bytes(t, hw, Np, Kp, rng);
                    repack_iq_to_t32_cpu(t, hw.data(), hw_t32.data(), Np, Kp);
                    void *dw = nullptr, *dwt32 = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
                    HF_CUDA_CHECK(cudaMalloc(&dwt32, hw_t32.size()));
                    HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwt32, hw_t32.data(), hw_t32.size(), cudaMemcpyHostToDevice));

                    // 1) Small-M split-K BM64 parity (M=30)
                    {
                        const int Ms = 30;
                        launch_ggml_linear_bf16_in(t, dw, dxbf, dy_ref, Ms, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                        bool ok = launch_ggml_iq_t32_linear_q8_in(t, dwt32, dxi8, dxs, dy_t32, Ms, Np, Kp, nullptr);
                        if (!ok) { std::fprintf(stderr, "FAIL iq_t32_q8in M=30 type=%u\n", t); return 1; }
                        std::vector<float> hr(size_t(Ms) * Np), ht(size_t(Ms) * Np);
                        HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        HF_CUDA_CHECK(cudaMemcpy(ht.data(), dy_t32, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        double ma = 0.0, mr = 1e-6;
                        for (size_t i = 0; i < hr.size(); ++i) {
                            ma = std::max(ma, double(std::fabs(hr[i] - ht[i])));
                            mr = std::max(mr, double(std::fabs(hr[i])));
                        }
                        if (ma / mr > 0.03) {
                            std::fprintf(stderr, "FAIL iq_t32_q8in split-K M=30 type=%s rel=%.4f\n", ggml_type_name(t), ma / mr);
                            return 1;
                        }
                    }
                    // 2) IQ_T32 BF16+rocBLAS parity (M=136)
                    {
                        const int Mb = 136;
                        launch_ggml_linear_bf16_in(t, dw, dxbf, dy_ref, Mb, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                        bool ok = launch_ggml_iq_t32_linear_bf16_in(t, dwt32, dxbf, dy_t32, Mb, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                        if (!ok) { std::fprintf(stderr, "FAIL iq_t32_bf16 M=136 type=%u\n", t); return 1; }
                        std::vector<float> hr(size_t(Mb) * Np), ht(size_t(Mb) * Np);
                        HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        HF_CUDA_CHECK(cudaMemcpy(ht.data(), dy_t32, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        double ma = 0.0, mr = 1e-6;
                        for (size_t i = 0; i < hr.size(); ++i) {
                            ma = std::max(ma, double(std::fabs(hr[i] - ht[i])));
                            mr = std::max(mr, double(std::fabs(hr[i])));
                        }
                        if (ma / mr > 0.01) {
                            std::fprintf(stderr, "FAIL iq_t32_bf16 M=136 type=%s rel=%.4f\n", ggml_type_name(t), ma / mr);
                            return 1;
                        }
                        if (t == uint32_t(GgmlType::IQ3_XXS)) {
                            for (int Mt : {30, 64, 136, 512}) {
                                HF_CUDA_CHECK(cudaDeviceSynchronize());
                                HF_CUDA_CHECK(cudaEventRecord(e0));
                                for (int it = 0; it < 10; ++it) {
                                    launch_ggml_iq_t32_linear_q8_in(t, dwt32, dxi8, dxs, dy_t32, Mt, Np, Kp, nullptr);
                                }
                                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                                float ms_q8 = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms_q8, e0, e1));

                                HF_CUDA_CHECK(cudaEventRecord(e0));
                                for (int it = 0; it < 10; ++it) {
                                    launch_ggml_iq_t32_linear_bf16_in(t, dwt32, dxbf, dy_t32, Mt, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                                }
                                HF_CUDA_CHECK(cudaEventRecord(e1)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
                                float ms_bf = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms_bf, e0, e1));
                                const double tf = 10.0 * 2.0 * double(Mt) * double(Np) * double(Kp) / 1e12;
                                std::printf("  IQ3_XXS_T32 M=%3d (4096x6656): q8_wmma=%.3f ms (%.1f TF) vs t32_bf16+rocblas=%.3f ms (%.1f TF)\n",
                                            Mt, ms_q8 / 10.0, tf / (ms_q8 * 1e-3), ms_bf / 10.0, tf / (ms_bf * 1e-3));
                            }
                        } else {
                            std::printf("  [PASS] IQ_T32 BF16+rocBLAS & split-K M=30/136 (%-7s): rel=%.2e\n", ggml_type_name(t), ma / mr);
                        }
                    }
                    (void)cudaFree(dw); (void)cudaFree(dwt32);
                }
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                (void)cudaFree(dxf); (void)cudaFree(dxi8); (void)cudaFree(dxs);
                (void)cudaFree(dxbf); (void)cudaFree(dwbf); (void)cudaFree(dybf);
                (void)cudaFree(dy_ref); (void)cudaFree(dy_t32);
            }
            (void)cudaFree(dxb_i8); (void)cudaFree(dxb_s); (void)cudaFree(dyb);
        }
        (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xf);
        (void)cudaFree(d_yq); (void)cudaFree(d_yr);
    }

    // Always-on fast GPU parity test for ALL 12 IQ_T32 types:
    // - BM64 split-K (M=59, odd non-multiple-of-32/64)
    // - Fused gate+up+SiLU BM64 (M=59)
    // - IQ_T32 BF16+rocBLAS multi-tile N (wbf_elems = 128*Kp < Np*Kp so n0 > 0 is exercised) at M=136
    if (has_fused_moe_wmma()) {
        const int Np = 256, Kp = 1024, M_max = 136;
        const uint32_t iq_types[] = {
            uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S),
            uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_XS),
            uint32_t(GgmlType::IQ2_S),   uint32_t(GgmlType::IQ4_XS),
            uint32_t(GgmlType::Q3_K),    uint32_t(GgmlType::IQ1_S),
            uint32_t(GgmlType::IQ1_M),   uint32_t(GgmlType::Q8_0),
            uint32_t(GgmlType::Q2_K),    uint32_t(GgmlType::Q2_0)
        };
        std::vector<float> hxf(size_t(M_max) * Kp);
        std::vector<int8_t> hxi8(size_t(M_max) * Kp);
        std::vector<float> hxs(size_t(M_max) * (Kp / 32));
        for (int m = 0; m < M_max; ++m) {
            for (int g = 0; g < Kp / 32; ++g) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float v = x_dist(rng);
                    hxf[size_t(m) * Kp + g * 32 + j] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                hxs[size_t(m) * (Kp / 32) + g] = sc;
                for (int j = 0; j < 32; ++j) {
                    hxi8[size_t(m) * Kp + g * 32 + j] = static_cast<int8_t>(std::lrintf(hxf[size_t(m) * Kp + g * 32 + j] / sc));
                }
            }
        }
        float *dxf = nullptr, *dxs = nullptr, *dy_ref = nullptr, *dy_ref2 = nullptr, *dy_t32 = nullptr, *dys = nullptr;
        int8_t *dxi8 = nullptr, *dyi8 = nullptr;
        __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr;
        // Intentionally size scratch for half of Np (128 rows) to force multi-tile n0 > 0!
        const size_t wbf_elems = size_t(128) * size_t(Kp);
        HF_CUDA_CHECK(cudaMalloc(&dxf, hxf.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxi8, hxi8.size()));
        HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dyi8, size_t(M_max) * Np));
        HF_CUDA_CHECK(cudaMalloc(&dys, size_t(M_max) * (Np / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxbf, size_t(M_max) * Kp * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dwbf, wbf_elems * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dybf, size_t(M_max) * Np * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M_max) * Np * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_ref2, size_t(M_max) * Np * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_t32, size_t(M_max) * Np * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dxf, hxf.data(), hxf.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dxi8, hxi8.data(), hxi8.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_f32_to_bf16(dxf, dxbf, size_t(M_max) * Kp, nullptr);

        for (uint32_t t : iq_types) {
            const size_t rb = row_bytes(t, Kp);
            std::vector<uint8_t> hw(size_t(Np) * rb), hw_t32(size_t(Np) * rb);
            std::vector<uint8_t> hw2(size_t(Np) * rb), hw2_t32(size_t(Np) * rb);
            fill_valid_quant_bytes(t, hw, Np, Kp, rng);
            fill_valid_quant_bytes(t, hw2, Np, Kp, rng);
            repack_iq_to_t32_cpu(t, hw.data(), hw_t32.data(), Np, Kp);
            repack_iq_to_t32_cpu(t, hw2.data(), hw2_t32.data(), Np, Kp);
            void *dw = nullptr, *dwt32 = nullptr, *dw2 = nullptr, *dw2t32 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwt32, hw_t32.size()));
            HF_CUDA_CHECK(cudaMalloc(&dw2, hw2.size()));
            HF_CUDA_CHECK(cudaMalloc(&dw2t32, hw2_t32.size()));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwt32, hw_t32.data(), hw_t32.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dw2t32, hw2_t32.data(), hw2_t32.size(), cudaMemcpyHostToDevice));

            // 1) Split-K BM64 parity at M=59 (odd M < 64)
            launch_ggml_linear_bf16_in(t, dw, dxbf, dy_ref, 59, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
            if (!launch_ggml_iq_t32_linear_q8_in(t, dwt32, dxi8, dxs, dy_t32, 59, Np, Kp, nullptr)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_q8in M=59 type=%u\n", t);
                return 1;
            }
            std::vector<float> hr(59ULL * Np), ht(59ULL * Np);
            HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ht.data(), dy_t32, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double ma = 0.0, mr = 1e-6;
            for (size_t i = 0; i < hr.size(); ++i) {
                ma = std::max(ma, double(std::fabs(hr[i] - ht[i])));
                mr = std::max(mr, double(std::fabs(hr[i])));
            }
            if (ma / mr > 0.03 || std::isnan(ma)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_q8in M=59 %s rel=%.4f\n", ggml_type_name(t), ma / mr);
                return 1;
            }

            // 2) Fused gate+up+SiLU BM64 parity at M=59
            launch_ggml_linear_bf16_in(t, dw2, dxbf, dy_ref2, 59, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
            if (!launch_ggml_iq_t32_gate_up_silu_q8_in(t, dwt32, t, dw2t32, dxi8, dxs, dyi8, dys, 59, Np, Kp, nullptr)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_gate_up_silu M=59 type=%u\n", t);
                return 1;
            }
            std::vector<float> hr2(59ULL * Np), hys(59ULL * (Np / 32));
            std::vector<int8_t> hyi8(59ULL * Np);
            HF_CUDA_CHECK(cudaMemcpy(hr2.data(), dy_ref2, hr2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hyi8.data(), dyi8, hyi8.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hys.data(), dys, hys.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ma = 0.0; mr = 1e-6;
            for (int m = 0; m < 59; ++m) {
                for (int n = 0; n < Np; ++n) {
                    const size_t idx = size_t(m) * Np + n;
                    const float g = hr[idx], u = hr2[idx];
                    const float ref_s = (g / (1.0f + std::exp(-g))) * u;
                    const float got_s = float(hyi8[idx]) * hys[size_t(m) * (Np / 32) + (n / 32)];
                    ma = std::max(ma, double(std::fabs(ref_s - got_s)));
                    mr = std::max(mr, double(std::fabs(ref_s)));
                }
            }
            if (ma / mr > 0.05 || std::isnan(ma)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_gate_up_silu M=59 %s rel=%.4f\n", ggml_type_name(t), ma / mr);
                return 1;
            }

            // 3) IQ_T32 BF16+rocBLAS multi-tile N parity at M=136
            launch_ggml_linear_bf16_in(t, dw, dxbf, dy_ref, 136, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
            if (!launch_ggml_iq_t32_linear_bf16_in(t, dwt32, dxbf, dy_t32, 136, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_bf16 M=136 type=%u\n", t);
                return 1;
            }
            hr.resize(136ULL * Np); ht.resize(136ULL * Np);
            HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ht.data(), dy_t32, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ma = 0.0; mr = 1e-6;
            double dot = 0.0, nr2 = 0.0, nt2 = 0.0;
            for (size_t i = 0; i < hr.size(); ++i) {
                const double r = hr[i], v = ht[i];
                ma = std::max(ma, std::fabs(r - v));
                mr = std::max(mr, std::fabs(r));
                dot += r * v; nr2 += r * r; nt2 += v * v;
            }
            const double cos_sim = dot / (std::sqrt(nr2 * nt2) + 1e-12);
            // Fused IQ_T32 WMMA writes FP32 directly while rocBLAS ref rounds output via BF16 (~1 BF16 ULP = 3.9e-3).
            if (ma / mr > 5e-3 || cos_sim < 0.99999 || std::isnan(ma)) {
                std::fprintf(stderr, "FAIL always-on iq_t32_bf16 M=136 %s rel=%.4f cos=%.6f\n",
                             ggml_type_name(t), ma / mr, cos_sim);
                return 1;
            }
            (void)cudaFree(dw); (void)cudaFree(dwt32); (void)cudaFree(dw2); (void)cudaFree(dw2t32);
        }
        std::printf("  [PASS] IQ_T32 BF16+rocBLAS (multi-tile M=136), BM64 split-K & fused gate+up+SiLU (M=59) across all 12 types\n");

        // 4) Fused IQ_T32 gate+up+SiLU BF16 WMMA parity at M=136 (covers BM=128 specialized pairs
        //    in both forward & swapped order, dual-LUT pairs, compact 2-bit IQ2 LUTs, Q2_K reg4-LUT,
        //    and the runtime-switch fallback).
        {
            struct PairCase { uint32_t tg; uint32_t tu; };
            const PairCase pairs[] = {
                { uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ2_S)   },
                { uint32_t(GgmlType::IQ2_S),   uint32_t(GgmlType::IQ3_XXS) }, // swap_gu=true
                { uint32_t(GgmlType::IQ3_S),   uint32_t(GgmlType::IQ3_XXS) },
                { uint32_t(GgmlType::IQ2_S),   uint32_t(GgmlType::Q2_K)    },
                { uint32_t(GgmlType::IQ3_S),   uint32_t(GgmlType::IQ2_S)   }, // dual 2 KiB LUTs
                { uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_XXS) },
                { uint32_t(GgmlType::IQ1_M),   uint32_t(GgmlType::Q3_K)    },
                { uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_S)   },
                { uint32_t(GgmlType::IQ3_S),   uint32_t(GgmlType::IQ3_S)   },
                { uint32_t(GgmlType::IQ2_S),   uint32_t(GgmlType::IQ2_S)   },
                { uint32_t(GgmlType::IQ2_XS),  uint32_t(GgmlType::Q2_0)    }, // runtime-switch fallback
            };
            __nv_bfloat16 *dg_tile = nullptr, *du_tile = nullptr, *dy_gus = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dg_tile, 136ULL * Np * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&du_tile, 136ULL * Np * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_gus,  136ULL * Np * sizeof(__nv_bfloat16)));
            std::vector<float> hrg(136ULL * Np), hru(136ULL * Np);
            std::vector<__nv_bfloat16> hgus(136ULL * Np);
            for (const auto& pc : pairs) {
                const size_t rbg = row_bytes(pc.tg, Kp), rbu = row_bytes(pc.tu, Kp);
                std::vector<uint8_t> hwg(size_t(Np) * rbg), hwu(size_t(Np) * rbu);
                fill_valid_quant_bytes(pc.tg, hwg, Np, Kp, rng);
                fill_valid_quant_bytes(pc.tu, hwu, Np, Kp, rng);
                std::vector<uint8_t> hwgt(size_t(Np) * rbg), hwut(size_t(Np) * rbu);
                repack_iq_to_t32_cpu(pc.tg, hwg.data(), hwgt.data(), Np, Kp);
                repack_iq_to_t32_cpu(pc.tu, hwu.data(), hwut.data(), Np, Kp);
                uint8_t *dwg = nullptr, *dwu = nullptr, *dwgt = nullptr, *dwut = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dwg,  hwg.size()));
                HF_CUDA_CHECK(cudaMalloc(&dwu,  hwu.size()));
                HF_CUDA_CHECK(cudaMalloc(&dwgt, hwgt.size()));
                HF_CUDA_CHECK(cudaMalloc(&dwut, hwut.size()));
                HF_CUDA_CHECK(cudaMemcpy(dwg,  hwg.data(),  hwg.size(),  cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dwu,  hwu.data(),  hwu.size(),  cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dwgt, hwgt.data(), hwgt.size(), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dwut, hwut.data(), hwut.size(), cudaMemcpyHostToDevice));
                launch_ggml_linear_bf16_in(pc.tg, dwg, dxbf, dy_ref,  136, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                launch_ggml_linear_bf16_in(pc.tu, dwu, dxbf, dy_ref2, 136, Np, Kp, dwbf, wbf_elems, dybf, cublas, nullptr);
                if (!launch_ggml_iq_t32_gate_up_silu_bf16_in(
                        pc.tg, dwgt, pc.tu, dwut, dxbf, dy_gus, 136, Np, Kp,
                        dwbf, wbf_elems, dg_tile, du_tile, cublas, nullptr)) {
                    std::fprintf(stderr, "FAIL iq_t32_gate_up_silu_bf16 M=136 (%s,%s)\n",
                                 ggml_type_name(pc.tg), ggml_type_name(pc.tu));
                    return 1;
                }
                HF_CUDA_CHECK(cudaMemcpy(hrg.data(),  dy_ref,  hrg.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hru.data(),  dy_ref2, hru.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgus.data(), dy_gus,  hgus.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                double ma = 0.0, mr = 1e-6, dot = 0.0, nr2 = 0.0, nt2 = 0.0;
                for (size_t i = 0; i < hrg.size(); ++i) {
                    const double g = hrg[i], u = hru[i];
                    const double ref_v = (g / (1.0 + std::exp(-g))) * u;
                    const double got_v = double(__bfloat162float(hgus[i]));
                    ma = std::max(ma, std::fabs(ref_v - got_v));
                    mr = std::max(mr, std::fabs(ref_v));
                    dot += ref_v * got_v; nr2 += ref_v * ref_v; nt2 += got_v * got_v;
                }
                const double cos_sim = dot / (std::sqrt(nr2 * nt2) + 1e-12);
                if (ma / mr > 1.5e-2 || cos_sim < 0.9999 || std::isnan(ma)) {
                    std::fprintf(stderr, "FAIL iq_t32_gate_up_silu_bf16 M=136 (%s,%s) rel=%.4f cos=%.6f\n",
                                 ggml_type_name(pc.tg), ggml_type_name(pc.tu), ma / mr, cos_sim);
                    return 1;
                }
                // 4b) Fused IQ_T32 gate+up+SiLU Q8_in parity at M in {7, 8, 13, 16} (covers MAX_M=8 & MAX_M=16,
                //     compact 2-bit IQ2 LUTs, specialized pairs, and runtime-typed fallback).
                for (int mt : {7, 8, 13, 16}) {
                    if (!launch_ggml_iq_t32_gate_up_silu_q8_in(
                            pc.tg, dwgt, pc.tu, dwut, dxi8, dxs, dyi8, dys, mt, Np, Kp, nullptr)) {
                        std::fprintf(stderr, "FAIL iq_t32_gate_up_silu_q8in M=%d (%s,%s)\n",
                                     mt, ggml_type_name(pc.tg), ggml_type_name(pc.tu));
                        return 1;
                    }
                    std::vector<int8_t> hyi8_m(size_t(mt) * Np);
                    std::vector<float> hys_m(size_t(mt) * (Np / 32));
                    HF_CUDA_CHECK(cudaMemcpy(hyi8_m.data(), dyi8, hyi8_m.size(), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hys_m.data(), dys, hys_m.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    double qma = 0.0, qmr = 1e-6;
                    for (int m = 0; m < mt; ++m) {
                        for (int n = 0; n < Np; ++n) {
                            const size_t idx = size_t(m) * Np + n;
                            const float g = hrg[idx], u = hru[idx];
                            const float ref_s = (g / (1.0f + std::exp(-g))) * u;
                            const float got_s = float(hyi8_m[idx]) * hys_m[size_t(m) * (Np / 32) + (n / 32)];
                            qma = std::max(qma, double(std::fabs(ref_s - got_s)));
                            qmr = std::max(qmr, double(std::fabs(ref_s)));
                        }
                    }
                    if (qma / qmr > 0.05 || std::isnan(qma)) {
                        std::fprintf(stderr, "FAIL iq_t32_gate_up_silu_q8in M=%d (%s,%s) rel=%.4f\n",
                                     mt, ggml_type_name(pc.tg), ggml_type_name(pc.tu), qma / qmr);
                        return 1;
                    }
                }
                (void)cudaFree(dwg); (void)cudaFree(dwu); (void)cudaFree(dwgt); (void)cudaFree(dwut);
            }
            (void)cudaFree(dg_tile); (void)cudaFree(du_tile); (void)cudaFree(dy_gus);
            std::printf("  [PASS] IQ_T32 fused gate+up+SiLU BF16 (M=136) & Q8_in (M=7/8/13/16, 11 spec/swapped/RT pairs)\n");
        }
        (void)cudaFree(dxf); (void)cudaFree(dxi8); (void)cudaFree(dxs);
        (void)cudaFree(dyi8); (void)cudaFree(dys);
        (void)cudaFree(dxbf); (void)cudaFree(dwbf); (void)cudaFree(dybf);
        (void)cudaFree(dy_ref); (void)cudaFree(dy_ref2); (void)cudaFree(dy_t32);
    }

    // Cross-platform Q4_K Q8-in parity suite (CUDA sm_80+ INT8 TC + dp4a fallback, and HIP GFX11 WMMA).
    // Runs unconditionally (not gated on has_fused_moe_wmma()) across M=1..16, ragged N, split-K shapes,
    // and NaN-poisoned outputs.
    {
        auto run_q4k_q8in_suite = [&](const char* mode_label) -> bool {
            auto make_q4k = [](int N, int K, uint32_t seed) {
                const size_t rb = size_t(K / 256) * 144ULL;
                std::vector<uint8_t> buf(size_t(N) * rb);
                std::mt19937 rng_w(seed);
                for (size_t i = 0; i < buf.size(); ++i) buf[i] = uint8_t(rng_w() & 0xFFu);
                for (int r = 0; r < N; ++r) {
                    for (int sb = 0; sb < K / 256; ++sb) {
                        uint8_t* blk = buf.data() + size_t(r) * rb + size_t(sb) * 144ULL;
                        blk[0] = 0x00; blk[1] = 0x34; // d = 0.25
                        blk[2] = 0x00; blk[3] = 0x30; // dmin = 0.125
                    }
                }
                return buf;
            };
            auto make_q8_input = [](int M, int K, uint32_t seed,
                                    std::vector<int8_t>& xi8, std::vector<float>& xs,
                                    std::vector<float>& xsum, std::vector<float>& xf) {
                const int ng = K >> 5;
                xi8.resize(size_t(M) * size_t(K));
                xs.resize(size_t(M) * size_t(ng));
                xsum.resize(size_t(M) * size_t(ng));
                xf.resize(size_t(M) * size_t(K));
                std::mt19937 rng_x(seed);
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < ng; ++g) {
                        const float sc = 0.012f + 0.004f * float((m * 3 + g) % 5);
                        int sum_q = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int8_t q = int8_t(int(rng_x() % 121) - 60);
                            const size_t idx = size_t(m) * size_t(K) + size_t(g) * 32ULL + size_t(j);
                            xi8[idx] = q;
                            xf[idx] = float(q) * sc;
                            sum_q += int(q);
                        }
                        xs[size_t(m) * size_t(ng) + size_t(g)] = sc;
                        xsum[size_t(m) * size_t(ng) + size_t(g)] = float(sum_q) * sc;
                    }
                }
            };
            auto poison_f32 = [](float* dev_ptr, size_t n_elems) {
                std::vector<uint32_t> qnan(n_elems, 0x7FC00000u);
                HF_CUDA_CHECK(cudaMemcpy(dev_ptr, qnan.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));
            };

            struct Case { int M; int N; int K; bool test_pair; bool test_silu; };
            const Case cases[] = {
                {1,  128,  512,  true,  true},
                {3,  128,  512,  true,  true},
                {8,  128,  512,  true,  true},
                {13, 128,  512,  true,  true},
                {16, 128,  512,  true,  true},
                {13, 1000, 512,  true,  false}, // ragged N tail (not multiple of 32/64)
                {13, 256,  4096, true,  true},  // split-K sk=8
                {13, 2048, 4096, true,  false}, // split-K sk=4
                {13, 5120, 4096, false, false}, // split-K sk=2 (n_ctas=80)
                {13, 6656, 4096, false, false}, // Glimmer down/o shape (n_ctas=104)
            };

            double worst_rel = 0.0;
            int ran_silu = 0;
            for (const auto& c : cases) {
                auto hw0 = make_q4k(c.N, c.K, 41000u + uint32_t(c.N) + uint32_t(c.M));
                auto hw1 = c.test_pair ? make_q4k(c.N, c.K, 51000u + uint32_t(c.N) + uint32_t(c.M)) : std::vector<uint8_t>{};
                std::vector<int8_t> hxi8;
                std::vector<float> hxs, hxsum, hxf;
                make_q8_input(c.M, c.K, 61000u + uint32_t(c.N) + uint32_t(c.M), hxi8, hxs, hxsum, hxf);

                // Compute CPU reference for row 0 and last row (plus all rows when small)
                const bool full_cpu_ref = (size_t(c.M) * size_t(c.N) * size_t(c.K) <= 4ULL * 1024ULL * 1024ULL);
                std::vector<int> check_rows;
                if (full_cpu_ref) {
                    for (int m = 0; m < c.M; ++m) check_rows.push_back(m);
                } else {
                    check_rows.push_back(0);
                    if (c.M > 1) check_rows.push_back(c.M - 1);
                }
                std::vector<std::vector<float>> ref0(check_rows.size()), ref1(check_rows.size());
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int m = check_rows[ri];
                    ref0[ri].resize(size_t(c.N));
                    gemv_cpu(uint32_t(GgmlType::Q4_K), hw0.data(), hxf.data() + size_t(m) * size_t(c.K), ref0[ri].data(), c.N, c.K);
                    if (c.test_pair) {
                        ref1[ri].resize(size_t(c.N));
                        gemv_cpu(uint32_t(GgmlType::Q4_K), hw1.data(), hxf.data() + size_t(m) * size_t(c.K), ref1[ri].data(), c.N, c.K);
                    }
                }

                void *dw0 = nullptr, *dw1 = nullptr;
                int8_t *dxi8 = nullptr, *doi8 = nullptr;
                float *dxs = nullptr, *dxsum = nullptr, *dy0 = nullptr, *dy1 = nullptr, *dos = nullptr, *dosum = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dw0, hw0.size()));
                HF_CUDA_CHECK(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice));
                if (c.test_pair) {
                    HF_CUDA_CHECK(cudaMalloc(&dw1, hw1.size()));
                    HF_CUDA_CHECK(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
                }
                HF_CUDA_CHECK(cudaMalloc(&dxi8, hxi8.size()));
                HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxsum, hxsum.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dy0, size_t(c.M) * size_t(c.N) * sizeof(float)));
                if (c.test_pair) HF_CUDA_CHECK(cudaMalloc(&dy1, size_t(c.M) * size_t(c.N) * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(dxi8, hxi8.data(), hxi8.size(), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxsum, hxsum.data(), hxsum.size() * sizeof(float), cudaMemcpyHostToDevice));

                poison_f32(dy0, size_t(c.M) * size_t(c.N));
                const bool ok_lin = launch_ggml_q4k_linear_q8_in(dw0, dxi8, dxs, dxsum, dy0, c.M, c.N, c.K, nullptr);
                if (!ok_lin) {
                    // Backend without Q4_K q8_in (e.g., non-WMMA AMD GPU): clean skip
                    (void)cudaFree(dw0); (void)cudaFree(dw1); (void)cudaFree(dxi8);
                    (void)cudaFree(dxs); (void)cudaFree(dxsum); (void)cudaFree(dy0); (void)cudaFree(dy1);
                    std::printf("  [SKIP] Q4_K q8_in (%s): launcher unsupported on this backend\n", mode_label);
                    return true;
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> hy0(size_t(c.M) * size_t(c.N)), hy1;
                HF_CUDA_CHECK(cudaMemcpy(hy0.data(), dy0, hy0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < hy0.size(); ++i) {
                    if (!std::isfinite(hy0[i])) {
                        std::fprintf(stderr, "FAIL q4k_q8in (%s) non-finite linear out M=%d N=%d K=%d idx=%zu\n",
                                     mode_label, c.M, c.N, c.K, i);
                        return false;
                    }
                }
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int m = check_rows[ri];
                    double err2 = 0.0, ref2 = 1e-12;
                    for (int n = 0; n < c.N; ++n) {
                        const double d = double(hy0[size_t(m) * size_t(c.N) + size_t(n)]) - double(ref0[ri][size_t(n)]);
                        err2 += d * d;
                        ref2 += double(ref0[ri][size_t(n)]) * double(ref0[ri][size_t(n)]);
                    }
                    const double rel = std::sqrt(err2 / ref2);
                    worst_rel = std::max(worst_rel, rel);
                    if (rel > 5e-4) {
                        std::fprintf(stderr, "FAIL q4k_q8in (%s) linear M=%d N=%d K=%d m=%d rms_rel=%.3e\n",
                                     mode_label, c.M, c.N, c.K, m, rel);
                        return false;
                    }
                }

                if (c.test_pair) {
                    poison_f32(dy0, size_t(c.M) * size_t(c.N));
                    poison_f32(dy1, size_t(c.M) * size_t(c.N));
                    if (!launch_ggml_q4k_pair_q8_in(dw0, dw1, dxi8, dxs, dxsum, dy0, dy1, c.M, c.N, c.K, nullptr)) {
                        std::fprintf(stderr, "FAIL q4k_q8in (%s) pair returned false M=%d N=%d K=%d\n",
                                     mode_label, c.M, c.N, c.K);
                        return false;
                    }
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    hy1.resize(size_t(c.M) * size_t(c.N));
                    HF_CUDA_CHECK(cudaMemcpy(hy0.data(), dy0, hy0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(hy1.data(), dy1, hy1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < hy0.size(); ++i) {
                        if (!std::isfinite(hy0[i]) || !std::isfinite(hy1[i])) {
                            std::fprintf(stderr, "FAIL q4k_q8in (%s) non-finite pair out M=%d N=%d K=%d idx=%zu\n",
                                         mode_label, c.M, c.N, c.K, i);
                            return false;
                        }
                    }
                    for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                        const int m = check_rows[ri];
                        double e0 = 0.0, r0 = 1e-12, e1 = 0.0, r1 = 1e-12;
                        for (int n = 0; n < c.N; ++n) {
                            const double d0 = double(hy0[size_t(m) * size_t(c.N) + size_t(n)]) - double(ref0[ri][size_t(n)]);
                            const double d1 = double(hy1[size_t(m) * size_t(c.N) + size_t(n)]) - double(ref1[ri][size_t(n)]);
                            e0 += d0 * d0; r0 += double(ref0[ri][size_t(n)]) * double(ref0[ri][size_t(n)]);
                            e1 += d1 * d1; r1 += double(ref1[ri][size_t(n)]) * double(ref1[ri][size_t(n)]);
                        }
                        const double rel = std::max(std::sqrt(e0 / r0), std::sqrt(e1 / r1));
                        worst_rel = std::max(worst_rel, rel);
                        if (rel > 5e-4) {
                            std::fprintf(stderr, "FAIL q4k_q8in (%s) pair M=%d N=%d K=%d m=%d rms_rel=%.3e\n",
                                         mode_label, c.M, c.N, c.K, m, rel);
                            return false;
                        }
                    }
                }

                if (c.test_silu && (c.N & 31) == 0) {
                    const size_t ng_out = size_t(c.N >> 5);
                    HF_CUDA_CHECK(cudaMalloc(&doi8, size_t(c.M) * size_t(c.N)));
                    HF_CUDA_CHECK(cudaMalloc(&dos, size_t(c.M) * ng_out * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dosum, size_t(c.M) * ng_out * sizeof(float)));
                    poison_f32(dos, size_t(c.M) * ng_out);
                    poison_f32(dosum, size_t(c.M) * ng_out);
                    if (launch_ggml_q4k_gate_up_silu_q8_in(dw0, dw1, dxi8, dxs, dxsum, doi8, dos, dosum, c.M, c.N, c.K, nullptr)) {
                        ++ran_silu;
                        HF_CUDA_CHECK(cudaDeviceSynchronize());
                        std::vector<int8_t> hoi8(size_t(c.M) * size_t(c.N));
                        std::vector<float> hos(size_t(c.M) * ng_out), hosum(size_t(c.M) * ng_out);
                        HF_CUDA_CHECK(cudaMemcpy(hoi8.data(), doi8, hoi8.size(), cudaMemcpyDeviceToHost));
                        HF_CUDA_CHECK(cudaMemcpy(hos.data(), dos, hos.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        HF_CUDA_CHECK(cudaMemcpy(hosum.data(), dosum, hosum.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                            const int m = check_rows[ri];
                            for (int n = 0; n < c.N; ++n) {
                                const float g = ref0[ri][size_t(n)];
                                const float u = ref1[ri][size_t(n)];
                                const float exp_s = (g / (1.0f + std::exp(-g))) * u;
                                const float sc = hos[size_t(m) * ng_out + size_t(n >> 5)];
                                const float got_s = float(hoi8[size_t(m) * size_t(c.N) + size_t(n)]) * sc;
                                if (!std::isfinite(got_s) || std::fabs(got_s - exp_s) > 1.5f * sc + 0.02f * std::fabs(exp_s) + 1e-3f) {
                                    std::fprintf(stderr, "FAIL q4k_q8in (%s) silu M=%d N=%d K=%d (%d,%d) got=%.4f exp=%.4f sc=%.4f\n",
                                                 mode_label, c.M, c.N, c.K, m, n, got_s, exp_s, sc);
                                    return false;
                                }
                            }
                            for (size_t g = 0; g < ng_out; ++g) {
                                int qsum = 0;
                                for (int j = 0; j < 32; ++j) qsum += int(hoi8[size_t(m) * size_t(c.N) + g * 32ULL + size_t(j)]);
                                const float exp_sum = float(qsum) * hos[size_t(m) * ng_out + g];
                                const float got_sum = hosum[size_t(m) * ng_out + g];
                                if (std::fabs(got_sum - exp_sum) > 1e-3f * (1.0f + std::fabs(exp_sum))) {
                                    std::fprintf(stderr, "FAIL q4k_q8in (%s) silu xsum M=%d N=%d m=%d g=%zu got=%.4f exp=%.4f\n",
                                                 mode_label, c.M, c.N, m, g, got_sum, exp_sum);
                                    return false;
                                }
                            }
                        }
                    }
                    (void)cudaFree(doi8); (void)cudaFree(dos); (void)cudaFree(dosum);
                }
                (void)cudaFree(dw0); (void)cudaFree(dw1); (void)cudaFree(dxi8);
                (void)cudaFree(dxs); (void)cudaFree(dxsum); (void)cudaFree(dy0); (void)cudaFree(dy1);
            }
            std::printf("  [PASS] Q4_K q8_in cross-platform parity (%s): worst_rms_rel=%.2e, silu_cases=%d\n",
                        mode_label, worst_rel, ran_silu);
            return true;
        };

#if !defined(__HIP_PLATFORM_AMD__)
        const char* prev_dp4a = std::getenv("NEFON_CUDA_DP4A_ONLY");
        std::string saved_dp4a = prev_dp4a ? prev_dp4a : "";
        unsetenv("NEFON_CUDA_DP4A_ONLY");
        if (!run_q4k_q8in_suite("cuda-default")) return 1;
        setenv("NEFON_CUDA_DP4A_ONLY", "1", 1);
        if (!run_q4k_q8in_suite("cuda-dp4a")) return 1;
        if (prev_dp4a) setenv("NEFON_CUDA_DP4A_ONLY", saved_dp4a.c_str(), 1);
        else unsetenv("NEFON_CUDA_DP4A_ONLY");
#else
        if (!run_q4k_q8in_suite("hip-default")) return 1;
#endif

        // Cross-platform BF16 M<=16 linear_bf16_in parity (exercises CUDA sm_80+ m16n8k16 TC + split-K & HIP WMMA)
        {
            struct BfCase { int M; int N; int K; };
            const BfCase bf_cases[] = {
                {1,  128,  512},
                {3,  128,  512},
                {13, 128,  2048}, // split-K sk=4 on CUDA (n_ctas=8, n_kb=16)
                {16, 1664, 4096}, // DFlash-2 conv_proj shape: split-K sk=2 on CUDA (n_ctas=104, n_kb=32)
            };
            double worst_bf = 0.0;
            for (const auto& c : bf_cases) {
                std::mt19937 rng_bf(71000u + uint32_t(c.M * 97 + c.N));
                std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
                std::vector<__nv_bfloat16> hw(size_t(c.N) * size_t(c.K));
                std::vector<__nv_bfloat16> hx(size_t(c.M) * size_t(c.K));
                std::vector<float> hxf(size_t(c.M) * size_t(c.K));
                for (auto& v : hw) v = __float2bfloat16(dist(rng_bf));
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = __float2bfloat16(dist(rng_bf));
                    hxf[i] = __bfloat162float(hx[i]);
                }
                std::vector<int> check_rows = {0};
                if (c.M > 1) check_rows.push_back(c.M - 1);
                std::vector<std::vector<float>> ref(check_rows.size());
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    ref[ri].resize(size_t(c.N));
                    gemv_cpu(uint32_t(GgmlType::BF16), hw.data(), hxf.data() + size_t(check_rows[ri]) * size_t(c.K),
                             ref[ri].data(), c.N, c.K);
                }
                __nv_bfloat16 *dw = nullptr, *dx = nullptr;
                float* dy = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dy, size_t(c.M) * size_t(c.N) * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                std::vector<uint32_t> qnan(size_t(c.M) * size_t(c.N), 0x7FC00000u);
                HF_CUDA_CHECK(cudaMemcpy(dy, qnan.data(), qnan.size() * sizeof(float), cudaMemcpyHostToDevice));

                launch_ggml_linear_bf16_in(uint32_t(GgmlType::BF16), dw, dx, dy, c.M, c.N, c.K,
                                           d_w_bf, size_t(N) * size_t(K), d_y_bf, cublas, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> hy(size_t(c.M) * size_t(c.N));
                HF_CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < hy.size(); ++i) {
                    if (!std::isfinite(hy[i])) {
                        std::fprintf(stderr, "FAIL bf16_m16 non-finite M=%d N=%d K=%d idx=%zu\n", c.M, c.N, c.K, i);
                        return 1;
                    }
                }
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int m = check_rows[ri];
                    double e2 = 0.0, r2 = 1e-12;
                    for (int n = 0; n < c.N; ++n) {
                        const double d = double(hy[size_t(m) * size_t(c.N) + size_t(n)]) - double(ref[ri][size_t(n)]);
                        e2 += d * d;
                        r2 += double(ref[ri][size_t(n)]) * double(ref[ri][size_t(n)]);
                    }
                    const double rel = std::sqrt(e2 / r2);
                    worst_bf = std::max(worst_bf, rel);
                    if (rel > 5e-4) {
                        std::fprintf(stderr, "FAIL bf16_m16 M=%d N=%d K=%d m=%d rms_rel=%.3e\n", c.M, c.N, c.K, m, rel);
                        return 1;
                    }
                }
                (void)cudaFree(dw); (void)cudaFree(dx); (void)cudaFree(dy);
            }
            std::printf("  [PASS] BF16 M<=16 linear_bf16_in parity (incl. conv_proj 1664x4096): worst_rms_rel=%.2e\n", worst_bf);
        }
    }

    cublasDestroy(cublas);
    (void)cudaFree(d_x); (void)cudaFree(d_y); (void)cudaFree(d_x_bf); (void)cudaFree(d_w_bf); (void)cudaFree(d_y_bf);
    std::printf("[test_ggml_quants] ALL 19 GGML TYPES + MoE M=1 PASSED!\n");
    return 0;
}
