#include "dsv41_sidecar.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
static void check(bool c, const char* msg) {
    if (c) std::printf("[PASS] %s\n", msg);
    else { std::printf("[FAIL] %s\n", msg); ++g_fail; }
}

int main() {
    using namespace hf::dsv41;
    const int M = 4, H = 512, hc = 4, r = 8, k = 2;

    // 1. Test LoRA (both linear and SiLU) with per-row alpha gating [0.0, 1.0, 0.5, 0.0]
    std::vector<half> h_x(M * H), h_A(r * H), h_B(H * r);
    for (int i = 0; i < M * H; ++i) h_x[i] = __float2half(0.01f * ((i % 29) - 14));
    for (int i = 0; i < r * H; ++i) h_A[i] = __float2half(0.02f * ((i % 19) - 9));
    for (int i = 0; i < H * r; ++i) h_B[i] = __float2half(0.03f * ((i % 23) - 11));
    std::vector<float> h_y_init(M * H, 1.25f);
    std::vector<float> h_alphas = {0.0f, 1.0f, 0.5f, 0.0f};

    half *d_x = nullptr, *d_A = nullptr, *d_B = nullptr;
    float *d_mid = nullptr, *d_y = nullptr, *d_a = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(half));
    cudaMalloc(&d_A, h_A.size() * sizeof(half));
    cudaMalloc(&d_B, h_B.size() * sizeof(half));
    cudaMalloc(&d_mid, M * r * sizeof(float));
    cudaMalloc(&d_y, h_y_init.size() * sizeof(float));
    cudaMalloc(&d_a, h_alphas.size() * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_alphas.data(), h_alphas.size() * sizeof(float), cudaMemcpyHostToDevice);

    const float scale = 0.25f;
    launch_dsv41_sidecar_lora_add(d_x, d_A, d_B, d_mid, d_y, M, H, r, scale, 0.0f, d_a, true, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_y(M * H);
    cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok_zero = true;
    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<double> mid(r, 0.0);
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int i = 0; i < H; ++i) s += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_A[j * H + i]);
            s = s / (1.0 + std::exp(-s));
            mid[j] = s * scale * h_alphas[m];
        }
        for (int i = 0; i < H; ++i) {
            double ref = h_y_init[m * H + i];
            if (h_alphas[m] > 0.0f) {
                for (int j = 0; j < r; ++j) ref += mid[j] * (double)__half2float(h_B[i * r + j]);
            } else {
                if (got_y[m * H + i] != h_y_init[m * H + i]) ok_zero = false;
            }
            max_err = std::max(max_err, std::fabs(got_y[m * H + i] - ref));
        }
    }
    check(ok_zero, "SiLU LoRA leaves alpha=0 rows bit-exact untouched");
    check(max_err < 1e-4, "SiLU LoRA matches FP64 CPU reference (<1e-4)");

    // 2. Test Unbound Orthogonal Projection with orthonormal U [2, H]
    std::vector<float> h_U(k * H, 0.0f);
    for (int i = 0; i < H; ++i) {
        h_U[0 * H + i] = (i < H / 2) ? (1.0f / std::sqrt((float)(H / 2))) : 0.0f;
        h_U[1 * H + i] = (i >= H / 2) ? (1.0f / std::sqrt((float)(H / 2))) : 0.0f;
    }
    std::vector<float> h_h(M * hc * H);
    for (size_t i = 0; i < h_h.size(); ++i) h_h[i] = 0.1f * ((int)(i % 17) - 5);

    float *d_U = nullptr, *d_h = nullptr;
    cudaMalloc(&d_U, h_U.size() * sizeof(float));
    cudaMalloc(&d_h, h_h.size() * sizeof(float));
    cudaMemcpy(d_U, h_U.data(), h_U.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_dsv41_unbound_project(d_h, d_U, M, H, hc, k, 1.0f, 0.0f, d_a, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_h(h_h.size());
    cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok_off = true;
    double max_ortho = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            const size_t base = (size_t)(m * hc + c) * H;
            if (h_alphas[m] == 0.0f) {
                for (int i = 0; i < H; ++i) if (got_h[base + i] != h_h[base + i]) ok_off = false;
            } else if (h_alphas[m] == 1.0f) {
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < H; ++i) dot += got_h[base + i] * h_U[j * H + i];
                    max_ortho = std::max(max_ortho, std::fabs(dot));
                }
            }
        }
    }
    check(ok_off, "Unbound projection leaves alpha=0 rows bit-exact untouched");
    check(max_ortho < 1e-5, "Unbound projection orthogonalizes alpha=1 rows cleanly (|U.h| < 1e-5)");

    // Test 5: 3-Head Domain-Gated SiLU LoRA-MoE parity vs FP64 reference
    {
        const int K = 3, r_h = 8, Rtot = K * r_h;
        const float tau = 0.85f, sc_m = 0.75f;
        std::vector<half> h_W(K * H), h_mA(Rtot * H), h_mB(H * Rtot);
        std::vector<float> h_mb = {0.15f, -0.10f, 0.05f};
        for (size_t i = 0; i < h_W.size(); ++i)  h_W[i]  = __float2half_rn(0.03f * std::sin(0.009f * i + 1.0f));
        for (size_t i = 0; i < h_mA.size(); ++i) h_mA[i] = __float2half_rn(0.05f * std::cos(0.011f * i - 0.5f));
        for (size_t i = 0; i < h_mB.size(); ++i) h_mB[i] = __float2half_rn(0.04f * std::sin(0.013f * i + 0.3f));

        half *d_W = nullptr, *d_mA = nullptr, *d_mB = nullptr;
        float *d_mb = nullptr, *d_gate = nullptr, *d_ym = nullptr;
        cudaMalloc(&d_W, h_W.size() * sizeof(half));
        cudaMalloc(&d_mb, h_mb.size() * sizeof(float));
        cudaMalloc(&d_mA, h_mA.size() * sizeof(half));
        cudaMalloc(&d_mB, h_mB.size() * sizeof(half));
        cudaMalloc(&d_gate, M * K * sizeof(float));
        cudaMalloc(&d_ym, M * H * sizeof(float));
        cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mb, h_mb.data(), h_mb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mA, h_mA.data(), h_mA.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mB, h_mB.data(), h_mB.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemset(d_ym, 0, M * H * sizeof(float));

        launch_dsv41_sidecar_moe_lora_add(d_x, d_W, d_mb, d_mA, d_mB, d_gate, d_mid, d_ym,
                                          M, H, K, r_h, tau, sc_m, 1.0f, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got_m(M * H);
        cudaMemcpy(got_m.data(), d_ym, M * H * sizeof(float), cudaMemcpyDeviceToHost);

        double max_err_m = 0.0;
        for (int m = 0; m < M; ++m) {
            double logits[3], mx = -1e30;
            for (int kk = 0; kk < K; ++kk) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_W[kk * H + i]);
                logits[kk] = (dot + h_mb[kk]) / tau;
                mx = std::max(mx, logits[kk]);
            }
            double ex[3], sm = 0.0;
            for (int kk = 0; kk < K; ++kk) { ex[kk] = std::exp(logits[kk] - mx); sm += ex[kk]; }
            double g[3];
            for (int kk = 0; kk < K; ++kk) g[kk] = ex[kk] / sm;

            std::vector<double> mid_ref(Rtot, 0.0);
            for (int j = 0; j < Rtot; ++j) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_mA[j * H + i]);
                double act = dot / (1.0 + std::exp(-dot));
                mid_ref[j] = act * g[j / r_h] * sc_m;
            }
            for (int i = 0; i < H; ++i) {
                double ref = 0.0;
                for (int j = 0; j < Rtot; ++j) ref += mid_ref[j] * (double)__half2float(h_mB[i * Rtot + j]);
                max_err_m = std::max(max_err_m, std::fabs(got_m[m * H + i] - ref));
            }
        }
        std::printf("[test_dsv41_sidecar] 3-Head LoRA-MoE max_err=%.3e\n", max_err_m);
        check(max_err_m < 1e-4, "3-Head Domain-Gated LoRA-MoE matches FP64 reference (<1e-4)");
        cudaFree(d_W); cudaFree(d_mb); cudaFree(d_mA); cudaFree(d_mB); cudaFree(d_gate); cudaFree(d_ym);
    }

    // Test 6: 4-Head Domain-Gated SiLU LoRA-MoE (K=4, r=24 => Rtot=96 <= kMaxRank=128) parity vs FP64 reference
    {
        const int K = 4, r_h = 24, Rtot = K * r_h;
        const float tau = 0.25f, sc_m = 1.0f;
        std::vector<half> h_W(K * H), h_mA(Rtot * H), h_mB(H * Rtot);
        std::vector<float> h_mb = {0.10f, -0.20f, 0.05f, 0.30f};
        for (size_t i = 0; i < h_W.size(); ++i)  h_W[i]  = __float2half_rn(0.025f * std::sin(0.007f * i + 0.5f));
        for (size_t i = 0; i < h_mA.size(); ++i) h_mA[i] = __float2half_rn(0.04f * std::cos(0.009f * i - 0.3f));
        for (size_t i = 0; i < h_mB.size(); ++i) h_mB[i] = __float2half_rn(0.03f * std::sin(0.011f * i + 0.2f));

        half *d_W = nullptr, *d_mA = nullptr, *d_mB = nullptr;
        float *d_mb = nullptr, *d_gate = nullptr, *d_mid4 = nullptr, *d_ym = nullptr;
        cudaMalloc(&d_W, h_W.size() * sizeof(half));
        cudaMalloc(&d_mb, h_mb.size() * sizeof(float));
        cudaMalloc(&d_mA, h_mA.size() * sizeof(half));
        cudaMalloc(&d_mB, h_mB.size() * sizeof(half));
        cudaMalloc(&d_gate, M * K * sizeof(float));
        cudaMalloc(&d_mid4, M * Rtot * sizeof(float));
        cudaMalloc(&d_ym, M * H * sizeof(float));
        cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mb, h_mb.data(), h_mb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mA, h_mA.data(), h_mA.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mB, h_mB.data(), h_mB.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemset(d_ym, 0, M * H * sizeof(float));

        launch_dsv41_sidecar_moe_lora_add(d_x, d_W, d_mb, d_mA, d_mB, d_gate, d_mid4, d_ym,
                                          M, H, K, r_h, tau, sc_m, 1.0f, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got_m(M * H);
        cudaMemcpy(got_m.data(), d_ym, M * H * sizeof(float), cudaMemcpyDeviceToHost);

        double max_err_m = 0.0;
        for (int m = 0; m < M; ++m) {
            double logits[4], mx = -1e30;
            for (int kk = 0; kk < K; ++kk) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_W[kk * H + i]);
                logits[kk] = (dot + h_mb[kk]) / tau;
                mx = std::max(mx, logits[kk]);
            }
            double ex[4], sm = 0.0;
            for (int kk = 0; kk < K; ++kk) { ex[kk] = std::exp(logits[kk] - mx); sm += ex[kk]; }
            double g[4];
            for (int kk = 0; kk < K; ++kk) g[kk] = ex[kk] / sm;

            std::vector<double> mid_ref(Rtot, 0.0);
            for (int j = 0; j < Rtot; ++j) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_mA[j * H + i]);
                double act = dot / (1.0 + std::exp(-dot));
                mid_ref[j] = act * g[j / r_h] * sc_m;
            }
            for (int i = 0; i < H; ++i) {
                double ref = 0.0;
                for (int j = 0; j < Rtot; ++j) ref += mid_ref[j] * (double)__half2float(h_mB[i * Rtot + j]);
                max_err_m = std::max(max_err_m, std::fabs(got_m[m * H + i] - ref));
            }
        }
        std::printf("[test_dsv41_sidecar] 4-Head LoRA-MoE (K=4, r=24) max_err=%.3e\n", max_err_m);
        check(max_err_m < 1e-4, "4-Head Domain-Gated LoRA-MoE (K=4, r=24) matches FP64 reference (<1e-4)");

        // Test 7: 4-Head LoRA-MoE Vision-Isolated Head-3 Per-Row Masking (even rows drop Head 3, odd rows keep K=4)
        const uint32_t vl_bits = 0x55555555u; // rows 0, 2, ... masked to K_eff=3
        cudaMemset(d_ym, 0, M * H * sizeof(float));
        launch_dsv41_sidecar_moe_lora_add(d_x, d_W, d_mb, d_mA, d_mB, d_gate, d_mid4, d_ym,
                                          M, H, K, r_h, tau, sc_m, 1.0f, nullptr, 0, false, vl_bits);
        cudaDeviceSynchronize();
        cudaMemcpy(got_m.data(), d_ym, M * H * sizeof(float), cudaMemcpyDeviceToHost);

        double max_err_vl = 0.0;
        for (int m = 0; m < M; ++m) {
            const int Ke = (((vl_bits >> m) & 1u) != 0u) ? 3 : 4;
            double logits[4] = {}, mx = -1e30;
            for (int kk = 0; kk < Ke; ++kk) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_W[kk * H + i]);
                logits[kk] = (dot + h_mb[kk]) / tau;
                mx = std::max(mx, logits[kk]);
            }
            double ex[4] = {}, sm = 0.0;
            for (int kk = 0; kk < Ke; ++kk) { ex[kk] = std::exp(logits[kk] - mx); sm += ex[kk]; }
            double g[4] = {};
            for (int kk = 0; kk < Ke; ++kk) g[kk] = ex[kk] / sm;

            std::vector<double> mid_ref(Rtot, 0.0);
            for (int j = 0; j < Rtot; ++j) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_mA[j * H + i]);
                double act = dot / (1.0 + std::exp(-dot));
                mid_ref[j] = act * g[j / r_h] * sc_m;
            }
            for (int i = 0; i < H; ++i) {
                double ref = 0.0;
                for (int j = 0; j < Rtot; ++j) ref += mid_ref[j] * (double)__half2float(h_mB[i * Rtot + j]);
                max_err_vl = std::max(max_err_vl, std::fabs(got_m[m * H + i] - ref));
            }
        }
        std::printf("[test_dsv41_sidecar] 4-Head LoRA-MoE Vision-Isolated Head-3 Mask max_err=%.3e\n", max_err_vl);
        check(max_err_vl < 1e-4, "4-Head LoRA-MoE per-row Vision Head-3 isolation matches FP64 reference (<1e-4)");

        // Test 8: Coalesced B_T [Rtot, H] + TP4 4-Rank Head Sharding parity (unmasked + Vision-masked)
        std::vector<half> h_mB_T(Rtot * H);
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < Rtot; ++j) {
                h_mB_T[static_cast<size_t>(j) * H + i] = h_mB[static_cast<size_t>(i) * Rtot + j];
            }
        }
        half* d_mB_T = nullptr;
        cudaMalloc(&d_mB_T, h_mB_T.size() * sizeof(half));
        cudaMemcpy(d_mB_T, h_mB_T.data(), h_mB_T.size() * sizeof(half), cudaMemcpyHostToDevice);

        // Sum 4 rank slices (each rank runs head_begin=r, head_end=r+1 with scale=sc_m, simulating TP4 AllReduce!)
        cudaMemset(d_ym, 0, M * H * sizeof(float));
        for (int rr = 0; rr < 4; ++rr) {
            launch_dsv41_sidecar_moe_lora_add(d_x, d_W, d_mb, d_mA, d_mB_T, d_gate, d_mid4, d_ym,
                                              M, H, K, r_h, tau, sc_m, 1.0f, nullptr, 0, false, vl_bits,
                                              /*b_transposed=*/true, rr, rr + 1);
        }
        cudaDeviceSynchronize();
        std::vector<float> got_sh(M * H);
        cudaMemcpy(got_sh.data(), d_ym, M * H * sizeof(float), cudaMemcpyDeviceToHost);

        double max_err_sh = 0.0;
        for (int i = 0; i < M * H; ++i) max_err_sh = std::max(max_err_sh, static_cast<double>(std::fabs(got_sh[i] - got_m[i])));
        std::printf("[test_dsv41_sidecar] Coalesced B_T + 4-Rank Head-Sharded Vision-Masked max_diff=%.3e\n", max_err_sh);
        check(max_err_sh < 1e-5, "Coalesced B_T + 4-Rank Head-Sharded LoRA-MoE matches full reference (<1e-5)");

        cudaFree(d_mB_T);
        cudaFree(d_W); cudaFree(d_mb); cudaFree(d_mA); cudaFree(d_mB); cudaFree(d_gate); cudaFree(d_mid4); cudaFree(d_ym);
    }

    cudaFree(d_x); cudaFree(d_A); cudaFree(d_B); cudaFree(d_mid); cudaFree(d_y); cudaFree(d_a);
    cudaFree(d_U); cudaFree(d_h);
    return g_fail ? 1 : 0;
}
