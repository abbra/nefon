#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>

#include "arena_allocator.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

namespace hf {
void launch_qsa_select_top512_blocks(
    const float* scores, int32_t* sel_blocks, int32_t* sel_counts,
    int past_len, int M, int score_stride, cudaStream_t stream);
}

using namespace hf;

// 1. Test EXL3 mul1 decode (unsigned __dp4a + __byte_perm + __hfma2)
__global__ void test_mul1_kernel(const uint32_t* in_w, float* out_f, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) {
        half2 h = decode_mul1_2(in_w[2 * i], in_w[2 * i + 1]);
        float2 f = __half22float2(h);
        out_f[2 * i]     = f.x;
        out_f[2 * i + 1] = f.y;
    }
}

// 2. Test WHT-128 warp butterfly
__global__ void test_wht128_kernel(const float* in, float* out) {
    int lane = threadIdx.x & 31;
    float v0 = in[lane * 4 + 0];
    float v1 = in[lane * 4 + 1];
    float v2 = in[lane * 4 + 2];
    float v3 = in[lane * 4 + 3];
    wht128_warp_f32(v0, v1, v2, v3, lane);
    out[lane * 4 + 0] = v0;
    out[lane * 4 + 1] = v1;
    out[lane * 4 + 2] = v2;
    out[lane * 4 + 3] = v3;
}

// 3. Test mma_m16n8k16_f32_f16 (A[16,16] row-major, B[8,16] row-major -> C[16,8] row-major)
__global__ void test_mma_f16_f32_kernel(const half* A, const half* B, float* C) {
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    auto pack2 = [](half x, half y) -> uint32_t {
        half2 h = __halves2half2(x, y);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    uint32_t a0 = pack2(A[g * 16 + t * 2],       A[g * 16 + t * 2 + 1]);
    uint32_t a1 = pack2(A[(g + 8) * 16 + t * 2], A[(g + 8) * 16 + t * 2 + 1]);
    uint32_t a2 = pack2(A[g * 16 + t * 2 + 8],   A[g * 16 + t * 2 + 9]);
    uint32_t a3 = pack2(A[(g + 8) * 16 + t * 2 + 8], A[(g + 8) * 16 + t * 2 + 9]);
    uint32_t b0 = pack2(B[g * 16 + t * 2],       B[g * 16 + t * 2 + 1]);
    uint32_t b1 = pack2(B[g * 16 + t * 2 + 8],   B[g * 16 + t * 2 + 9]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    C[g * 8 + t * 2]           = d0;
    C[g * 8 + t * 2 + 1]       = d1;
    C[(g + 8) * 8 + t * 2]     = d2;
    C[(g + 8) * 8 + t * 2 + 1] = d3;
}

// 4. Test mma_m16n8k8_f32_tf32 (A[16,8] row-major, B[8,8] row-major -> C[16,8] row-major)
__global__ void test_mma_tf32_kernel(const float* A, const float* B, float* C) {
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    uint32_t a0 = f32_to_tf32_rna(A[g * 8 + t]);
    uint32_t a1 = f32_to_tf32_rna(A[(g + 8) * 8 + t]);
    uint32_t a2 = f32_to_tf32_rna(A[g * 8 + t + 4]);
    uint32_t a3 = f32_to_tf32_rna(A[(g + 8) * 8 + t + 4]);
    uint32_t b0 = f32_to_tf32_rna(B[g * 8 + t]);
    uint32_t b1 = f32_to_tf32_rna(B[g * 8 + t + 4]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k8_f32_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    C[g * 8 + t * 2]           = d0;
    C[g * 8 + t * 2 + 1]       = d1;
    C[(g + 8) * 8 + t * 2]     = d2;
    C[(g + 8) * 8 + t * 2 + 1] = d3;
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
// 5. Test native RDNA3/3.5/4 16x16x16 FP16->FP32 WMMA + mma_a_to_wmma_hv / mma_b8_to_wmma_hv
__global__ void test_hip_wmma_16x16x16_kernel(const half* A, const half* B, float* C) {
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const wmma_hv_t fa = ld_wmma_hv(A + l16 * 16, hi);
    const wmma_hv_t fb = ld_wmma_hv(B + l16 * 16, hi);
    wmma_fv8_t acc = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc = wmma_f16_f32_16x16x16(fa, fb, acc);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = wmma_acc_row(i, hi);
        C[r * 16 + l16] = acc[i];
    }
}

__global__ void test_hip_wmma_repack_kernel(const half* A, const half* B8, float* C) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    auto pack2 = [](half x, half y) -> uint32_t {
        half2 h = __halves2half2(x, y);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    uint32_t a0 = pack2(A[g * 16 + t * 2],       A[g * 16 + t * 2 + 1]);
    uint32_t a1 = pack2(A[(g + 8) * 16 + t * 2], A[(g + 8) * 16 + t * 2 + 1]);
    uint32_t a2 = pack2(A[g * 16 + t * 2 + 8],   A[g * 16 + t * 2 + 9]);
    uint32_t a3 = pack2(A[(g + 8) * 16 + t * 2 + 8], A[(g + 8) * 16 + t * 2 + 9]);
    uint32_t b0 = pack2(B8[g * 16 + t * 2],      B8[g * 16 + t * 2 + 1]);
    uint32_t b1 = pack2(B8[g * 16 + t * 2 + 8],  B8[g * 16 + t * 2 + 9]);

    const wmma_hv_t fa = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
    const wmma_hv_t fb = mma_b8_to_wmma_hv(b0, b1, lane);
    wmma_fv8_t acc = wmma_fv8_t{0,0,0,0,0,0,0,0};
    acc = wmma_f16_f32_16x16x16(fa, fb, acc);
    if (l16 < 8) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            C[wmma_acc_row(i, hi) * 8 + l16] = acc[i];
        }
    }
}
#endif

static float cpu_mul1_ref(uint32_t w) {
    uint32_t x = (w & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t sum = EXL3_MUL1_ACC
        + ((x >> 0) & 0xFFu)
        + ((x >> 8) & 0xFFu)
        + ((x >> 16) & 0xFFu)
        + ((x >> 24) & 0xFFu);
    uint16_t h16 = static_cast<uint16_t>(sum);
    // Exact fp16 decode of sum, 0x1eee, 0xc931
    auto h2f = [](uint16_t bits) -> float {
        half h = *reinterpret_cast<const half*>(&bits);
        return __half2float(h);
    };
    return h2f(h16) * h2f(0x1eeeu) + h2f(0xc931u);
}

int main() {
    HF_CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    HF_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running HIP primitive parity tests on %s (%s, %d CUs)\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount);

    // --- 1. EXL3 mul1 ---
    {
        constexpr int N = 1024;
        std::vector<uint32_t> h_in(N);
        for (int i = 0; i < N; ++i) h_in[i] = static_cast<uint32_t>((i * 2654435761u) & 0xFFFFu);
        uint32_t* d_in = nullptr;
        float* d_out = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(uint32_t)));
        HF_CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(uint32_t), cudaMemcpyHostToDevice));
        test_mul1_kernel<<<(N / 2 + 63) / 64, 64>>>(d_in, d_out, N);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_out(N);
        HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int i = 0; i < N; ++i) {
            float ref = cpu_mul1_ref(h_in[i]);
            max_err = std::max(max_err, std::fabs(h_out[i] - ref));
        }
        cudaFree(d_in); cudaFree(d_out);
        std::printf("[PASS=%d] EXL3 mul1 decode (unsigned dp4a + byte_perm): max_err = %.6g\n",
                    max_err < 1e-2f, max_err);
        if (max_err >= 1e-2f) return 1;
    }

    // --- 2. WHT-128 ---
    {
        std::vector<float> h_in(128), h_out(128), h_ref(128);
        for (int i = 0; i < 128; ++i) h_in[i] = std::sin(0.13f * i) - 0.5f * std::cos(0.07f * i);
        h_ref = h_in;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    float a = h_ref[i + j], b = h_ref[i + j + len];
                    h_ref[i + j] = a + b;
                    h_ref[i + j + len] = a - b;
                }
            }
        }
        for (float& v : h_ref) v *= WHT128_RSCALE;

        float *d_in = nullptr, *d_out = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_in, 128 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out, 128 * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        test_wht128_kernel<<<1, 32>>>(d_in, d_out);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int i = 0; i < 128; ++i) max_err = std::max(max_err, std::fabs(h_out[i] - h_ref[i]));
        cudaFree(d_in); cudaFree(d_out);
        std::printf("[PASS=%d] WHT-128 warp butterfly: max_err = %.6g\n", max_err < 1e-5f, max_err);
        if (max_err >= 1e-5f) return 2;
    }

    // --- 3. mma_m16n8k16_f32_f16 ---
    {
        std::vector<half> hA(16 * 16), hB(8 * 16);
        for (int i = 0; i < 16 * 16; ++i) hA[i] = __float2half(0.05f * ((i % 13) - 6));
        for (int i = 0; i < 8 * 16; ++i)  hB[i] = __float2half(0.07f * ((i % 11) - 5));
        half *dA = nullptr, *dB = nullptr;
        float *dC = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dC, 16 * 8 * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
        test_mma_f16_f32_kernel<<<1, 32>>>(dA, dB, dC);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hC(16 * 8);
        HF_CUDA_CHECK(cudaMemcpy(hC.data(), dC, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                double ref = 0.0;
                for (int k = 0; k < 16; ++k) ref += double(__half2float(hA[m * 16 + k])) * double(__half2float(hB[n * 16 + k]));
                max_err = std::max(max_err, static_cast<float>(std::fabs(hC[m * 8 + n] - ref)));
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        std::printf("[PASS=%d] mma_m16n8k16_f32_f16 Wave32 layout: max_err = %.6g\n", max_err < 1e-5f, max_err);
        if (max_err >= 1e-5f) return 3;
    }

    // --- 4. mma_m16n8k8_f32_tf32 ---
    {
        std::vector<float> hA(16 * 8), hB(8 * 8);
        for (int i = 0; i < 16 * 8; ++i) hA[i] = 0.11f * ((i % 17) - 8);
        for (int i = 0; i < 8 * 8; ++i)  hB[i] = 0.09f * ((i % 13) - 6);
        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dC, 16 * 8 * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));
        test_mma_tf32_kernel<<<1, 32>>>(dA, dB, dC);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hC(16 * 8);
        HF_CUDA_CHECK(cudaMemcpy(hC.data(), dC, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                double ref = 0.0;
                for (int k = 0; k < 8; ++k) ref += double(hA[m * 8 + k]) * double(hB[n * 8 + k]);
                max_err = std::max(max_err, static_cast<float>(std::fabs(hC[m * 8 + n] - ref)));
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        std::printf("[PASS=%d] mma_m16n8k8_f32_tf32 Wave32 layout: max_err = %.6g\n", max_err < 1e-5f, max_err);
        if (max_err >= 1e-5f) return 4;
    }

    // --- 5. Native RDNA3/3.5/4 16x16x16 WMMA ---
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    {
        std::vector<half> hA(16 * 16), hB(16 * 16);
        for (int i = 0; i < 16 * 16; ++i) {
            hA[i] = __float2half(0.05f * ((i % 13) - 6));
            hB[i] = __float2half(0.07f * ((i % 11) - 5));
        }
        half *dA = nullptr, *dB = nullptr;
        float *dC = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dC, 16 * 16 * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
        test_hip_wmma_16x16x16_kernel<<<1, 32>>>(dA, dB, dC);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hC(16 * 16);
        HF_CUDA_CHECK(cudaMemcpy(hC.data(), dC, 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                double ref = 0.0;
                for (int k = 0; k < 16; ++k) ref += double(__half2float(hA[m * 16 + k])) * double(__half2float(hB[n * 16 + k]));
                max_err = std::max(max_err, static_cast<float>(std::fabs(hC[m * 16 + n] - ref)));
            }
        }
        (void)cudaFree(dA); (void)cudaFree(dB); (void)cudaFree(dC);
        std::printf("[PASS=%d] native gfx11/12 WMMA 16x16x16 f16->f32: max_err = %.6g\n", max_err < 1e-5f, max_err);
        if (max_err >= 1e-5f) return 5;

        // Also test mma_a_to_wmma_hv + mma_b8_to_wmma_hv register repacking -> WMMA
        HF_CUDA_CHECK(cudaMalloc(&dA, 16 * 16 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dB, 8 * 16 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&dC, 16 * 8 * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dA, hA.data(), 16 * 16 * sizeof(half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dB, hB.data(), 8 * 16 * sizeof(half), cudaMemcpyHostToDevice));
        test_hip_wmma_repack_kernel<<<1, 32>>>(dA, dB, dC);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hC8(16 * 8);
        HF_CUDA_CHECK(cudaMemcpy(hC8.data(), dC, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err_r = 0.0f;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                double ref = 0.0;
                for (int k = 0; k < 16; ++k) ref += double(__half2float(hA[m * 16 + k])) * double(__half2float(hB[n * 16 + k]));
                max_err_r = std::max(max_err_r, static_cast<float>(std::fabs(hC8[m * 8 + n] - ref)));
            }
        }
        (void)cudaFree(dA); (void)cudaFree(dB); (void)cudaFree(dC);
        std::printf("[PASS=%d] mma_a/b8_to_wmma_hv repack -> WMMA: max_err = %.6g\n", max_err_r < 1e-5f, max_err_r);
        if (max_err_r >= 1e-5f) return 6;
    }
#endif

    // --- 6. StaticGpuArena smoke test (64 MiB) ---
    {
        StaticGpuArena arena;
        arena.init(0, 64ULL << 20);
        void* p = arena.alloc(1ULL << 20, "smoke_test");
        if (!p) return 5;
        arena.release();
        std::printf("[PASS=1] StaticGpuArena 64 MiB alloc/release\n");
    }

    // --- 7. QSA Top-512 radix selection parity (nb_q = 16384 = 64k ctx, ties + negatives) ---
    {
        constexpr int M = 4;
        constexpr int NB = 16384;
        constexpr int K = 512;
        std::vector<float> h_scores(static_cast<size_t>(M) * NB, 0.0f);
        uint32_t rng = 0x13579BDFu;
        auto next_f = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (static_cast<float>(rng >> 8) / 16777216.0f) * 20.0f - 10.0f;
        };
        // Row 0: random positive & negative scores
        for (int b = 0; b < NB; ++b) h_scores[0 * NB + b] = next_f();
        // Row 1: heavy -1e30f masking + sparse scores
        for (int b = 0; b < NB; ++b) {
            h_scores[1 * NB + b] = (b % 17 == 0) ? (next_f() + 5.0f) : -1e30f;
        }
        // Row 2: intentional ties across the 512th boundary (300 > 7.5f, 600 == 7.5f, rest < 7.5f)
        for (int b = 0; b < NB; ++b) h_scores[2 * NB + b] = -5.0f + (b % 100) * 0.01f;
        for (int i = 0; i < 300; ++i) h_scores[2 * NB + (i * 53) % NB] = 10.0f + i * 0.01f;
        for (int i = 0; i < 600; ++i) {
            int idx = (i * 23 + 7) % NB;
            if (h_scores[2 * NB + idx] < 7.5f) h_scores[2 * NB + idx] = 7.5f;
        }
        // Row 3: all identical scores
        for (int b = 0; b < NB; ++b) h_scores[3 * NB + b] = 3.14159f;

        float* d_scores = nullptr;
        int32_t* d_sel = nullptr;
        int32_t* d_cnt = nullptr;
        (void)cudaMalloc(&d_scores, h_scores.size() * sizeof(float));
        (void)cudaMalloc(&d_sel, static_cast<size_t>(M) * K * sizeof(int32_t));
        (void)cudaMalloc(&d_cnt, M * sizeof(int32_t));
        (void)cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice);

        // past_len = NB * 4 - 1 so abs_pos = NB * 4 - 1 + m -> (abs_pos + 1) >> 2 >= NB, clamped to score_stride = NB
        launch_qsa_select_top512_blocks(d_scores, d_sel, d_cnt, NB * 4 - 1, M, NB, nullptr);
        (void)cudaDeviceSynchronize();

        std::vector<int32_t> h_sel(static_cast<size_t>(M) * K, -1);
        std::vector<int32_t> h_cnt(M, 0);
        (void)cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h_cnt.data(), d_cnt, h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaFree(d_scores);
        (void)cudaFree(d_sel);
        (void)cudaFree(d_cnt);

        int failures = 0;
        for (int m = 0; m < M; ++m) {
            if (h_cnt[m] != K) {
                std::printf("[FAIL] top512 row %d count=%d != %d\n", m, h_cnt[m], K);
                ++failures;
                continue;
            }
            // Build CPU reference: sort by (score desc, block asc), take top K, then sort selected blocks asc
            std::vector<int32_t> ref_idx(NB);
            for (int b = 0; b < NB; ++b) ref_idx[b] = b;
            const float* row = h_scores.data() + static_cast<size_t>(m) * NB;
            std::partial_sort(ref_idx.begin(), ref_idx.begin() + K, ref_idx.end(),
                [&](int32_t a, int32_t b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b;
                });
            ref_idx.resize(K);
            std::sort(ref_idx.begin(), ref_idx.end());

            // Check exact set match (including deterministic lowest-index tie-breaking)
            std::vector<int32_t> got_idx(h_sel.begin() + m * K, h_sel.begin() + (m + 1) * K);
            if (m < 2) {
                // Distinct threshold: Pass 1 single-pass compaction must be strictly ascending
                for (int i = 1; i < K; ++i) {
                    if (got_idx[i] <= got_idx[i - 1]) {
                        std::printf("[FAIL] top512 row %d not strictly ascending at %d: %d <= %d\n",
                                    m, i, got_idx[i], got_idx[i - 1]);
                        ++failures;
                        break;
                    }
                }
            }
            std::sort(got_idx.begin(), got_idx.end());
            for (int i = 0; i < K; ++i) {
                if (got_idx[i] != ref_idx[i]) {
                    std::printf("[FAIL] top512 row %d pos %d: got blk=%d (%.6f), exp blk=%d (%.6f)\n",
                                m, i, got_idx[i],
                                (got_idx[i] >= 0 && got_idx[i] < NB) ? row[got_idx[i]] : -999.f,
                                ref_idx[i], row[ref_idx[i]]);
                    ++failures;
                    break;
                }
            }
        }
        std::printf("[PASS=%d] qsa_select_top512_blocks (nb_q=%d, 4 rows incl. ties & masks)\n",
                    failures == 0, NB);
        if (failures != 0) return 7;
    }

    std::printf("ALL HIP PRIMITIVE PARITY TESTS PASSED!\n");
    return 0;
}
