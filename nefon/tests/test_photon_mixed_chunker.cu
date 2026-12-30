// GPU parity test for Issue #24 dynamic 1:1 / 4:1 / 8:1 PHOTON kernels:
//   1. launch_photon_post_l2_surprisal vs exact CPU FP64 hidden-delta reference
//   2. launch_photon_mixed_pool_post_l2 across span={1, 4, 8} (with and without gate_pos_bias)
//      vs exact CPU FP64 RMS-preserving reference (and bit-exact identity for span=1).
// Cross-backend CUDA + HIP compatible (pure IEEE-754 half helpers on host).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "photon_adapter.cuh"
#include "photon_prefix_layout.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

// Pure host IEEE-754 binary16 <-> float conversion (ROCm/HIP & CUDA host safe)
uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f) - 1.0f;
}

void test_surprisal_parity() {
    constexpr int N_TOK = 256;
    constexpr int D = 2048;
    constexpr int N_GRP = N_TOK / 8;

    std::vector<uint16_t> h_hbar_u16(static_cast<size_t>(N_TOK) * D);
    std::vector<float> h_hbar_f32(static_cast<size_t>(N_TOK) * D);
    uint32_t rng = 0x24A1B2C3u;

    // Craft 3 distinct regimes:
    //   groups 0..9:  smooth slow drift (low surprisal)
    //   groups 10..19: constant repeated vector (zero surprisal after transition)
    //   groups 20..31: sharp alternating jumps (high surprisal)
    std::vector<float> base(D), alt(D);
    for (int d = 0; d < D; ++d) {
        base[d] = 0.7f * rand_sym(rng);
        alt[d]  = -0.9f * rand_sym(rng);
    }
    for (int t = 0; t < N_TOK; ++t) {
        const int g = t / 8;
        for (int d = 0; d < D; ++d) {
            float v = 0.0f;
            if (g < 10) {
                v = base[d] + 0.03f * static_cast<float>(t) * ((d & 1) ? 0.25f : -0.25f);
            } else if (g < 20) {
                v = base[d];
            } else {
                v = ((t & 1) ? alt[d] : base[d]) + 0.5f * rand_sym(rng);
            }
            const uint16_t hb = f32_to_f16_bits(v);
            h_hbar_u16[static_cast<size_t>(t) * D + d] = hb;
            h_hbar_f32[static_cast<size_t>(t) * D + d] = f16_bits_to_f32(hb);
        }
    }

    // Independent CPU FP64 reference
    std::vector<double> ref(N_GRP, 0.0);
    for (int g = 0; g < N_GRP; ++g) {
        double sum_r = 0.0;
        for (int r = 0; r < 8; ++r) {
            const int t = g * 8 + r;
            const int tp = (t > 0) ? (t - 1) : 0;
            double dsq = 0.0, nsq = 0.0;
            for (int d = 0; d < D; ++d) {
                const double cur = h_hbar_f32[static_cast<size_t>(t) * D + d];
                const double prv = h_hbar_f32[static_cast<size_t>(tp) * D + d];
                const double df  = cur - prv;
                dsq += df * df;
                nsq += cur * cur;
            }
            sum_r += std::sqrt(dsq) / (std::sqrt(nsq) + 1e-6);
        }
        ref[g] = sum_r / 8.0;
    }

    half* d_hbar = nullptr;
    float* d_out = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_hbar, h_hbar_u16.size() * sizeof(uint16_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_out, N_GRP * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_hbar, h_hbar_u16.data(), h_hbar_u16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    hf::launch_photon_post_l2_surprisal(d_hbar, d_out, N_TOK, nullptr);
    std::vector<float> gpu_out(N_GRP, 0.0f);
    HF_CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, N_GRP * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int g = 0; g < N_GRP; ++g) {
        max_err = std::max(max_err, std::abs(static_cast<double>(gpu_out[g]) - ref[g]));
    }
    std::printf("  surprisal GPU vs CPU FP64: max_abs_err=%.3e | smooth=%.4f const=%.4f jump=%.4f\n",
                max_err, gpu_out[3], gpu_out[15], gpu_out[25]);
    check(max_err < 1e-4, "launch_photon_post_l2_surprisal matches CPU FP64 (< 1e-4)");
    check(gpu_out[15] < 1e-5f && gpu_out[3] < 0.25f && gpu_out[25] > 0.85f,
          "surprisal cleanly separates constant (<1e-5), smooth (<0.25), and jump (>0.85) groups");

    HF_CUDA_CHECK(cudaFree(d_hbar));
    HF_CUDA_CHECK(cudaFree(d_out));
}

void test_mixed_pool_parity(bool with_pbias) {
    constexpr int WIN = 64; // 8 groups
    constexpr int S = 4;
    constexpr int D = 2048;

    std::vector<uint8_t> cpu_r = {1u, 4u, 8u, 1u, 8u, 4u, 8u, 4u};
    std::vector<float>   gpu_s(8, 0.0f);
    const hf::PhotonMixedSchedule sc = hf::photon_build_mixed_schedule(
        512, WIN, cpu_r, gpu_s, 0.62f, 0.85f, 0.50f, 64);

    std::vector<uint16_t> h_in_u16(static_cast<size_t>(WIN) * S * D);
    std::vector<float>    h_in_f32(static_cast<size_t>(WIN) * S * D);
    uint32_t rng = with_pbias ? 0x771199AAu : 0x553311CCu;
    for (size_t i = 0; i < h_in_u16.size(); ++i) {
        const float v = 1.5f * rand_sym(rng);
        const uint16_t hb = f32_to_f16_bits(v);
        h_in_u16[i] = hb;
        h_in_f32[i] = f16_bits_to_f32(hb);
    }

    std::vector<float> h_pbias(S * 8, 0.0f);
    if (with_pbias) {
        for (int s = 0; s < S; ++s) {
            for (int r = 0; r < 8; ++r) {
                h_pbias[s * 8 + r] = 0.25f * static_cast<float>(r - 3) + 0.1f * static_cast<float>(s);
            }
        }
    }

    std::vector<int32_t> h_tok_start(sc.num_steps);
    std::vector<uint8_t> h_span(sc.num_steps);
    for (int m = 0; m < sc.num_steps; ++m) {
        h_tok_start[m] = sc.steps[m].tok_start;
        h_span[m]      = sc.steps[m].span;
    }

    // CPU FP64 reference
    std::vector<double> ref(static_cast<size_t>(sc.num_steps) * S * D, 0.0);
    for (int m = 0; m < sc.num_steps; ++m) {
        const int t0 = h_tok_start[m];
        const int span = static_cast<int>(h_span[m]);
        for (int s = 0; s < S; ++s) {
            if (span == 1) {
                for (int d = 0; d < D; ++d) {
                    ref[(static_cast<size_t>(m) * S + s) * D + d] =
                        h_in_f32[(static_cast<size_t>(t0) * S + s) * D + d];
                }
            } else {
                double g[8] = {}, mx = -1e30, sm = 0.0;
                for (int r = 0; r < span; ++r) {
                    if (with_pbias) {
                        g[r] = (span == 4)
                            ? 0.5 * (h_pbias[s * 8 + 2 * r] + h_pbias[s * 8 + 2 * r + 1])
                            : h_pbias[s * 8 + r];
                    } else {
                        g[r] = 0.0;
                    }
                    mx = std::max(mx, g[r]);
                }
                for (int r = 0; r < span; ++r) { g[r] = std::exp(g[r] - mx); sm += g[r]; }
                for (int r = 0; r < span; ++r) g[r] /= std::max(sm, 1e-12);

                std::vector<double> acc(D, 0.0);
                double tsq = 0.0;
                for (int r = 0; r < span; ++r) {
                    const double a = g[r];
                    for (int d = 0; d < D; ++d) {
                        const double v = h_in_f32[(static_cast<size_t>(t0 + r) * S + s) * D + d];
                        tsq += a * v * v;
                        acc[d] += a * v;
                    }
                }
                double msq = 0.0;
                for (int d = 0; d < D; ++d) msq += acc[d] * acc[d];
                double gain = std::sqrt(std::max(tsq, 1e-12) / std::max(msq, 1e-12));
                gain = std::min(std::max(gain, 1.0), 2.2);
                for (int d = 0; d < D; ++d) {
                    ref[(static_cast<size_t>(m) * S + s) * D + d] = acc[d] * gain;
                }
            }
        }
    }

    half*    d_in = nullptr;
    float*   d_pb = nullptr;
    int32_t* d_ts = nullptr;
    uint8_t* d_sp = nullptr;
    float*   d_out = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_in, h_in_u16.size() * sizeof(uint16_t)));
    if (with_pbias) {
        HF_CUDA_CHECK(cudaMalloc(&d_pb, h_pbias.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_pb, h_pbias.data(), h_pbias.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    HF_CUDA_CHECK(cudaMalloc(&d_ts, h_tok_start.size() * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_sp, h_span.size() * sizeof(uint8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_in, h_in_u16.data(), h_in_u16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ts, h_tok_start.data(), h_tok_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sp, h_span.data(), h_span.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

    hf::launch_photon_mixed_pool_post_l2(d_in, d_pb, d_ts, d_sp, d_out, sc.num_steps, nullptr);
    std::vector<float> gpu_out(ref.size(), 0.0f);
    HF_CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double err_1x = 0.0, err_4x = 0.0, err_8x = 0.0;
    for (int m = 0; m < sc.num_steps; ++m) {
        const int span = static_cast<int>(h_span[m]);
        for (int i = 0; i < S * D; ++i) {
            const size_t idx = static_cast<size_t>(m) * S * D + i;
            const double e = std::abs(static_cast<double>(gpu_out[idx]) - ref[idx]);
            if (span == 1) err_1x = std::max(err_1x, e);
            else if (span == 4) err_4x = std::max(err_4x, e);
            else err_8x = std::max(err_8x, e);
        }
    }
    std::printf("  mixed_pool (pbias=%d): err_1x=%.3e err_4x=%.3e err_8x=%.3e\n",
                with_pbias ? 1 : 0, err_1x, err_4x, err_8x);
    check(err_1x == 0.0, with_pbias ? "mixed_pool(pbias=1) span=1 is bit-exact identity"
                                    : "mixed_pool(pbias=0) span=1 is bit-exact identity");
    check(err_4x < 1e-4 && err_8x < 1e-4,
          with_pbias ? "mixed_pool(pbias=1) span=4 & span=8 match CPU FP64 (< 1e-4)"
                     : "mixed_pool(pbias=0) span=4 & span=8 match CPU FP64 (< 1e-4)");

    HF_CUDA_CHECK(cudaFree(d_in));
    if (d_pb) HF_CUDA_CHECK(cudaFree(d_pb));
    HF_CUDA_CHECK(cudaFree(d_ts));
    HF_CUDA_CHECK(cudaFree(d_sp));
    HF_CUDA_CHECK(cudaFree(d_out));
}

} // namespace

int main() {
    std::printf("== test_photon_mixed_chunker (Issue #24 GPU parity) ==\n");
    test_surprisal_parity();
    test_mixed_pool_parity(false);
    test_mixed_pool_parity(true);
    std::printf("== test_photon_mixed_chunker: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
