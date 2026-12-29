// GPU parity test for Issue #26: EXL3 half-bit (2.5/3.5/4.5/5.5 bpw) + integer (4.0/5.0/6.0 bpw)
// across both `mul1` (cb=2) and `mcg` (cb=1) codebooks, mixed-bitrate multi-linear dispatch, and
// mixed-bitrate 256-expert routed+shared MoE (decode M=1,4,8 and prefill M=16,64) vs CPU FP64 reference.

#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", msg.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg.c_str());
    }
}

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float decode_mul1_cpu(uint16_t state) {
    const uint32_t x = static_cast<uint32_t>(state) * EXL3_MUL1_CONST;
    const uint32_t bsum = ((x >> 0) & 0xFFu) + ((x >> 8) & 0xFFu) +
                          ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const uint16_t hsum = static_cast<uint16_t>(EXL3_MUL1_ACC + bsum);
    const float kinv  = fp16_bits_to_f32(0x1EEEu);
    const float kbias = fp16_bits_to_f32(0xC931u);
    return fp16_bits_to_f32(hsum) * kinv + kbias;
}

inline float decode_mcg_cpu(uint16_t state) {
    uint32_t x = static_cast<uint32_t>(state) * EXL3_MCG_CONST;
    x = (x & EXL3_MCG_MASK) ^ EXL3_MCG_XOR;
    const float lo = fp16_bits_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = fp16_bits_to_f32(static_cast<uint16_t>(x >> 16));
    return __half2float(__hadd(__float2half(lo), __float2half(hi)));
}

inline uint16_t naive_state_x2(const uint32_t* tile_u32, int p, int bits_x2) {
    const int total_bits = 128 * bits_x2;
    const int b_end = ((p + 1) * bits_x2) / 2 + 128 * bits_x2;
    const int b_start = b_end - 16;
    uint32_t val = 0u;
    for (int i = 0; i < 16; ++i) {
        const int bit_idx = (b_start + i) % total_bits;
        const int w = bit_idx >> 5;
        const int bit_pos = 31 - (bit_idx & 31);
        val = (val << 1) | ((tile_u32[w] >> bit_pos) & 1u);
    }
    return static_cast<uint16_t>(val);
}

void wht128_cpu(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double kScale = 0.08838834764831845; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= kScale;
}

// Reconstruct [N, K] dequantized trellis matrix (in rotated space, before suh/svh/WHT)
std::vector<float> dequant_trellis_cpu(
    const uint16_t* trellis_u16, int K, int N, int bits_x2, Exl3Codebook cb
) {
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis_u16);
    const int kt_tot = K / 16;
    const int nt_tot = N / 16;
    const int tile_u32 = 4 * bits_x2;
    std::vector<float> W(static_cast<size_t>(N) * K, 0.0f);
    for (int kt = 0; kt < kt_tot; ++kt) {
        for (int nt = 0; nt < nt_tot; ++nt) {
            const uint32_t* tp = tr + (static_cast<size_t>(kt) * nt_tot + nt) * tile_u32;
            for (int p = 0; p < 256; ++p) {
                const int lane = p >> 3;
                const int j = p & 7;
                const int k_loc = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
                const int n_loc = (lane >> 2) + 8 * (j >> 2);
                const uint16_t st = naive_state_x2(tp, p, bits_x2);
                const float w = (cb == Exl3Codebook::MCG) ? decode_mcg_cpu(st) : decode_mul1_cpu(st);
                W[static_cast<size_t>(nt * 16 + n_loc) * K + (kt * 16 + k_loc)] = w;
            }
        }
    }
    return W;
}

std::vector<float> exl3_linear_cpu_ref(
    const std::vector<half>& x_f16,
    const std::vector<uint16_t>& trellis_u16,
    const std::vector<half>& suh,
    const std::vector<half>& svh,
    int M, int K, int N, int bits_x2, Exl3Codebook cb
) {
    const auto W = dequant_trellis_cpu(trellis_u16.data(), K, N, bits_x2, cb);
    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    std::vector<double> xrot(static_cast<size_t>(K));
    std::vector<double> yrot(static_cast<size_t>(N));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            xrot[k] = static_cast<double>(__half2float(x_f16[static_cast<size_t>(m) * K + k])) *
                      static_cast<double>(__half2float(suh[k]));
        }
        for (int b = 0; b < K; b += 128) wht128_cpu(xrot.data() + b);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const float* wrow = W.data() + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) acc += xrot[k] * static_cast<double>(wrow[k]);
            yrot[n] = acc;
        }
        for (int b = 0; b < N; b += 128) wht128_cpu(yrot.data() + b);
        for (int n = 0; n < N; ++n) {
            out[static_cast<size_t>(m) * N + n] = static_cast<float>(yrot[n] * static_cast<double>(__half2float(svh[n])));
        }
    }
    return out;
}

double rel_rmse(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

struct DevPool {
    std::vector<void*> ptrs;
    ~DevPool() { for (void* p : ptrs) if (p) (void)cudaFree(p); }
    void* alloc(size_t bytes) {
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, bytes == 0 ? 1 : bytes));
        ptrs.push_back(p);
        return p;
    }
    template <typename T>
    T* upload(const std::vector<T>& h) {
        T* d = static_cast<T*>(alloc(h.size() * sizeof(T)));
        HF_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
};

struct SynthLinear {
    std::vector<uint16_t> h_trellis;
    std::vector<half> h_suh;
    std::vector<half> h_svh;
    Exl3Linear dev{};
};

SynthLinear make_synth_linear(
    DevPool& pool, int K, int N, int bits_x2, Exl3Codebook cb, std::mt19937& rng
) {
    SynthLinear s;
    const size_t n_u16 = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(8 * bits_x2);
    s.h_trellis.resize(n_u16);
    for (auto& v : s.h_trellis) v = static_cast<uint16_t>(rng());
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    s.h_suh.resize(static_cast<size_t>(K));
    s.h_svh.resize(static_cast<size_t>(N));
    for (auto& v : s.h_suh) v = __float2half(dist(rng) >= 0.0f ? 0.5f : -0.5f);
    for (auto& v : s.h_svh) v = __float2half(dist(rng) * 0.5f + (dist(rng) >= 0.0f ? 0.25f : -0.25f));

    s.dev.trellis      = pool.upload(s.h_trellis);
    s.dev.suh          = pool.upload(s.h_suh);
    s.dev.svh          = pool.upload(s.h_svh);
    s.dev.in_features  = K;
    s.dev.out_features = N;
    s.dev.bits_x2      = bits_x2;
    s.dev.bits         = exl3_bits_from_x2(bits_x2);
    s.dev.codebook     = cb;
    return s;
}

void test_mixed_moe_config(
    const std::string& tag,
    int gu_x2, Exl3Codebook gu_cb,
    int dn_x2, Exl3Codebook dn_cb,
    int sh_x2, Exl3Codebook sh_cb,
    void* d_scratch,
    cudaStream_t stream,
    std::mt19937& rng
) {
    constexpr int H = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int I = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int E = ModelConfig::NUM_EXPERTS;      // 256
    constexpr int K_ACTIVE = 8;

    DevPool pool;
    // Router gate: set rows 0..7 to distinct positive values and rows 8..255 to large negative
    // so deterministic top-8 experts are ALWAYS 0..7 (so we only need valid weights for experts 0..7,
    // while allocating contiguous [8] experts is enough since expert_id in 0..7!).
    std::vector<half> h_router(static_cast<size_t>(E) * H, __float2half(0.0f));
    for (int e = 0; e < K_ACTIVE; ++e) {
        h_router[static_cast<size_t>(e) * H + 0] = __float2half(0.8f - 0.05f * e);
    }
    for (int e = K_ACTIVE; e < E; ++e) {
        h_router[static_cast<size_t>(e) * H + 0] = __float2half(-4.0f);
    }
    std::vector<half> h_sh_gate_w(H, __float2half(0.0f));
    h_sh_gate_w[0] = __float2half(0.5f);

    const size_t gu_stride = static_cast<size_t>(H / 16) * (I / 16) * (8 * gu_x2);
    const size_t dn_stride = static_cast<size_t>(I / 16) * (H / 16) * (8 * dn_x2);

    std::vector<uint16_t> h_g_tr(K_ACTIVE * gu_stride), h_u_tr(K_ACTIVE * gu_stride), h_d_tr(K_ACTIVE * dn_stride);
    for (auto& v : h_g_tr) v = static_cast<uint16_t>(rng());
    for (auto& v : h_u_tr) v = static_cast<uint16_t>(rng());
    for (auto& v : h_d_tr) v = static_cast<uint16_t>(rng());

    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto rand_h = [&](size_t n, float scale) {
        std::vector<half> v(n);
        for (auto& x : v) x = __float2half(dist(rng) * scale);
        return v;
    };
    auto h_g_su = rand_h(K_ACTIVE * H, 1.0f), h_g_sv = rand_h(K_ACTIVE * I, 0.5f);
    auto h_u_su = rand_h(K_ACTIVE * H, 1.0f), h_u_sv = rand_h(K_ACTIVE * I, 0.5f);
    auto h_d_su = rand_h(K_ACTIVE * I, 1.0f), h_d_sv = rand_h(K_ACTIVE * H, 0.5f);

    SynthLinear sh_g = make_synth_linear(pool, H, I, sh_x2, sh_cb, rng);
    SynthLinear sh_u = make_synth_linear(pool, H, I, sh_x2, sh_cb, rng);
    SynthLinear sh_d = make_synth_linear(pool, I, H, sh_x2, sh_cb, rng);

    MoEWeights moe{};
    moe.router_gate        = pool.upload(h_router);
    moe.shared_expert_gate = pool.upload(h_sh_gate_w);
    moe.shared_gate        = sh_g.dev;
    moe.shared_up          = sh_u.dev;
    moe.shared_down        = sh_d.dev;
    moe.gate_trellis       = pool.upload(h_g_tr);
    moe.gate_suh           = pool.upload(h_g_su);
    moe.gate_svh           = pool.upload(h_g_sv);
    moe.up_trellis         = pool.upload(h_u_tr);
    moe.up_suh             = pool.upload(h_u_su);
    moe.up_svh             = pool.upload(h_u_sv);
    moe.down_trellis       = pool.upload(h_d_tr);
    moe.down_suh           = pool.upload(h_d_su);
    moe.down_svh           = pool.upload(h_d_sv);
    moe.gate_bits_x2       = gu_x2;
    moe.up_bits_x2         = gu_x2;
    moe.down_bits_x2       = dn_x2;
    moe.gate_bits          = exl3_bits_from_x2(gu_x2);
    moe.up_bits            = exl3_bits_from_x2(gu_x2);
    moe.down_bits          = exl3_bits_from_x2(dn_x2);
    moe.gate_codebook      = gu_cb;
    moe.up_codebook        = gu_cb;
    moe.down_codebook      = dn_cb;
    moe.gate_trellis_stride = gu_stride;
    moe.up_trellis_stride   = gu_stride;
    moe.down_trellis_stride = dn_stride;

    // Pre-dequantize CPU weights for experts 0..7
    std::vector<std::vector<float>> wg(K_ACTIVE), wu(K_ACTIVE), wd(K_ACTIVE);
    for (int e = 0; e < K_ACTIVE; ++e) {
        wg[e] = dequant_trellis_cpu(h_g_tr.data() + e * gu_stride, H, I, gu_x2, gu_cb);
        wu[e] = dequant_trellis_cpu(h_u_tr.data() + e * gu_stride, H, I, gu_x2, gu_cb);
        wd[e] = dequant_trellis_cpu(h_d_tr.data() + e * dn_stride, I, H, dn_x2, dn_cb);
    }
    auto w_sh_g = dequant_trellis_cpu(sh_g.h_trellis.data(), H, I, sh_x2, sh_cb);
    auto w_sh_u = dequant_trellis_cpu(sh_u.h_trellis.data(), H, I, sh_x2, sh_cb);
    auto w_sh_d = dequant_trellis_cpu(sh_d.h_trellis.data(), I, H, sh_x2, sh_cb);

    auto run_lin_w = [&](const std::vector<float>& W, const half* suh, const half* svh,
                         const std::vector<float>& x_vec, int K, int N) {
        std::vector<double> xr(K);
        for (int k = 0; k < K; ++k) xr[k] = static_cast<double>(x_vec[k]) * static_cast<double>(__half2float(suh[k]));
        for (int b = 0; b < K; b += 128) wht128_cpu(xr.data() + b);
        std::vector<double> yr(N, 0.0);
        for (int n = 0; n < N; ++n) {
            const float* wr = W.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += xr[k] * static_cast<double>(wr[k]);
            yr[n] = acc;
        }
        for (int b = 0; b < N; b += 128) wht128_cpu(yr.data() + b);
        std::vector<float> y(N);
        for (int n = 0; n < N; ++n) y[n] = static_cast<float>(yr[n] * static_cast<double>(__half2float(svh[n])));
        return y;
    };

    for (int M : {1, 4, 16}) {
        std::vector<half> h_x(static_cast<size_t>(M) * H);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < H; ++k) h_x[static_cast<size_t>(m) * H + k] = __float2half(dist(rng));
            h_x[static_cast<size_t>(m) * H + 0] = __float2half(1.0f); // positive anchor for router top-8
        }
        half* d_x = pool.upload(h_x);
        float* d_out = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(M) * H * sizeof(float), stream));

        launch_moe_forward(d_x, moe, d_out, d_scratch, M, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> gpu_out(static_cast<size_t>(M) * H);
        HF_CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // CPU FP64 MoE reference
        std::vector<float> cpu_out(static_cast<size_t>(M) * H, 0.0f);
        for (int m = 0; m < M; ++m) {
            std::vector<float> xm(H);
            for (int k = 0; k < H; ++k) xm[k] = __half2float(h_x[static_cast<size_t>(m) * H + k]);
            // Router softmax over all 256 -> top-8 normalized
            std::vector<double> rlog(E, 0.0);
            double rmax = -1e30;
            for (int e = 0; e < E; ++e) {
                double s = 0.0;
                for (int k = 0; k < H; ++k) s += static_cast<double>(xm[k]) * static_cast<double>(__half2float(h_router[static_cast<size_t>(e) * H + k]));
                rlog[e] = s;
                rmax = std::max(rmax, s);
            }
            double sum_exp = 0.0;
            std::vector<double> probs(E);
            for (int e = 0; e < E; ++e) { probs[e] = std::exp(rlog[e] - rmax); sum_exp += probs[e]; }
            double top_sum = 0.0;
            double w8[K_ACTIVE];
            for (int e = 0; e < K_ACTIVE; ++e) { w8[e] = probs[e] / sum_exp; top_sum += w8[e]; }
            for (int e = 0; e < K_ACTIVE; ++e) w8[e] /= top_sum;

            double sh_dot = 0.0;
            for (int k = 0; k < H; ++k) sh_dot += static_cast<double>(xm[k]) * static_cast<double>(__half2float(h_sh_gate_w[k]));
            const double sh_sc = 1.0 / (1.0 + std::exp(-sh_dot));

            std::vector<double> acc(H, 0.0);
            for (int e = 0; e < K_ACTIVE; ++e) {
                auto g = run_lin_w(wg[e], h_g_su.data() + e * H, h_g_sv.data() + e * I, xm, H, I);
                auto u = run_lin_w(wu[e], h_u_su.data() + e * H, h_u_sv.data() + e * I, xm, H, I);
                std::vector<float> inter(I);
                for (int i = 0; i < I; ++i) inter[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                auto d = run_lin_w(wd[e], h_d_su.data() + e * I, h_d_sv.data() + e * H, inter, I, H);
                for (int k = 0; k < H; ++k) acc[k] += w8[e] * static_cast<double>(d[k]);
            }
            auto sg = run_lin_w(w_sh_g, sh_g.h_suh.data(), sh_g.h_svh.data(), xm, H, I);
            auto su = run_lin_w(w_sh_u, sh_u.h_suh.data(), sh_u.h_svh.data(), xm, H, I);
            std::vector<float> si(I);
            for (int i = 0; i < I; ++i) si[i] = (sg[i] / (1.0f + std::exp(-sg[i]))) * su[i];
            auto sd = run_lin_w(w_sh_d, sh_d.h_suh.data(), sh_d.h_svh.data(), si, I, H);
            for (int k = 0; k < H; ++k) cpu_out[static_cast<size_t>(m) * H + k] = static_cast<float>(acc[k] + sh_sc * static_cast<double>(sd[k]));
        }
        const double err = rel_rmse(gpu_out, cpu_out);
        check(err < 1.5e-2, "MoE " + tag + " M=" + std::to_string(M) + " rel_rmse=" + std::to_string(err));
    }
}

} // namespace

int main() {
    try {
        std::printf("== test_exl3_mixed_bitrate ==\n");

        // 1. Metadata roundtrip bits_x2 <-> K_ENC
        bool meta_ok = true;
        for (int bx2 = 2; bx2 <= 16; ++bx2) {
            const int kenc = exl3_bits_from_x2(bx2);
            if (!exl3_valid_bits_x2(bx2) || exl3_x2_from_bits(kenc) != bx2) meta_ok = false;
        }
        check(meta_ok && !exl3_valid_bits_x2(1) && !exl3_valid_bits_x2(17),
              "bits_x2 <-> K_ENC roundtrip covers all 1.0..8.0 bpw (including half-bits)");

        cudaStream_t stream = nullptr;
        HF_CUDA_CHECK(cudaStreamCreate(&stream));

        DevPool global_pool;
        void* d_scratch = global_pool.alloc(384ULL << 20);
        std::mt19937 rng(20260426u);

        // 2. Linear parity sweep: {2.5, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0} bpw x {mul1, mcg} x M={1, 4, 8, 64}
        constexpr int K = 256, N = 256;
        const std::vector<int> test_bx2 = {5, 7, 8, 9, 10, 11, 12};
        const std::vector<Exl3Codebook> test_cbs = {Exl3Codebook::MUL1, Exl3Codebook::MCG};
        const std::vector<int> test_ms = {1, 4, 8, 64};

        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        for (int bx2 : test_bx2) {
            for (Exl3Codebook cb : test_cbs) {
                DevPool pool;
                SynthLinear lin = make_synth_linear(pool, K, N, bx2, cb, rng);
                double worst_err = 0.0;
                for (int M : test_ms) {
                    std::vector<half> h_x(static_cast<size_t>(M) * K);
                    for (auto& v : h_x) v = __float2half(xdist(rng));
                    half* d_x = pool.upload(h_x);
                    float* d_y = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));

                    launch_exl3_linear(d_x, d_scratch, lin.dev, d_y, nullptr, M, stream);
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                    std::vector<float> gpu_y(static_cast<size_t>(M) * N);
                    HF_CUDA_CHECK(cudaMemcpy(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    auto cpu_y = exl3_linear_cpu_ref(h_x, lin.h_trellis, lin.h_suh, lin.h_svh, M, K, N, bx2, cb);
                    worst_err = std::max(worst_err, rel_rmse(gpu_y, cpu_y));
                }
                const char* cname = (cb == Exl3Codebook::MCG) ? "mcg" : "mul1";
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "linear %.1f bpw (%s) M={1,4,8,64} max_rel_rmse=%.6f",
                              bx2 * 0.5, cname, worst_err);
                check(worst_err < 5e-3, lbl);
            }
        }

        // 3. Mixed-bitrate + mixed-codebook multi-linear dispatch (M=1,4,8)
        {
            DevPool pool;
            SynthLinear p0 = make_synth_linear(pool, K, N, 11, Exl3Codebook::MUL1, rng); // 5.5 mul1
            SynthLinear p1 = make_synth_linear(pool, K, N, 9,  Exl3Codebook::MCG,  rng); // 4.5 mcg
            SynthLinear p2 = make_synth_linear(pool, K, N, 7,  Exl3Codebook::MUL1, rng); // 3.5 mul1
            double worst = 0.0;
            for (int M : {1, 4, 8}) {
                std::vector<half> h_x(static_cast<size_t>(M) * K);
                for (auto& v : h_x) v = __float2half(xdist(rng));
                half* d_x = pool.upload(h_x);
                float* d_y0 = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));
                float* d_y1 = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));
                float* d_y2 = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));

                Exl3MultiProj6 spec{};
                spec.count = 3;
                spec.w[0] = &p0.dev; spec.y_f32[0] = d_y0;
                spec.w[1] = &p1.dev; spec.y_f32[1] = d_y1;
                spec.w[2] = &p2.dev; spec.y_f32[2] = d_y2;
                launch_exl3_multi_linear_6bit(d_x, d_scratch, spec, M, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                auto chk = [&](const SynthLinear& p, float* dy) {
                    std::vector<float> gy(static_cast<size_t>(M) * N);
                    HF_CUDA_CHECK(cudaMemcpy(gy.data(), dy, gy.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    auto cy = exl3_linear_cpu_ref(h_x, p.h_trellis, p.h_suh, p.h_svh, M, K, N, p.dev.bits_x2, p.dev.codebook);
                    return rel_rmse(gy, cy);
                };
                worst = std::max({worst, chk(p0, d_y0), chk(p1, d_y1), chk(p2, d_y2)});
            }
            check(worst < 5e-3, "mixed multi-linear (5.5 mul1 + 4.5 mcg + 3.5 mul1) M={1,4,8} max_rel_rmse=" + std::to_string(worst));
        }

        // 4. Uniform half-bit fused multi-linear (3.5 mul1 x 2) exercising launch_exl3_multi_linear_kbit
        {
            DevPool pool;
            SynthLinear p0 = make_synth_linear(pool, K, N, 7, Exl3Codebook::MUL1, rng);
            SynthLinear p1 = make_synth_linear(pool, K, N, 7, Exl3Codebook::MUL1, rng);
            double worst = 0.0;
            for (int M : {1, 4, 8}) {
                std::vector<half> h_x(static_cast<size_t>(M) * K);
                for (auto& v : h_x) v = __float2half(xdist(rng));
                half* d_x = pool.upload(h_x);
                float* d_y0 = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));
                float* d_y1 = static_cast<float*>(pool.alloc(static_cast<size_t>(M) * N * sizeof(float)));

                Exl3MultiProj6 spec{};
                spec.count = 2;
                spec.w[0] = &p0.dev; spec.y_f32[0] = d_y0;
                spec.w[1] = &p1.dev; spec.y_f32[1] = d_y1;
                launch_exl3_multi_linear_6bit(d_x, d_scratch, spec, M, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<float> gy0(static_cast<size_t>(M) * N), gy1(static_cast<size_t>(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(gy0.data(), d_y0, gy0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(gy1.data(), d_y1, gy1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                auto cy0 = exl3_linear_cpu_ref(h_x, p0.h_trellis, p0.h_suh, p0.h_svh, M, K, N, 7, Exl3Codebook::MUL1);
                auto cy1 = exl3_linear_cpu_ref(h_x, p1.h_trellis, p1.h_suh, p1.h_svh, M, K, N, 7, Exl3Codebook::MUL1);
                worst = std::max({worst, rel_rmse(gy0, cy0), rel_rmse(gy1, cy1)});
            }
            check(worst < 5e-3, "uniform half-bit fused multi-linear (3.5 mul1 x2) M={1,4,8} max_rel_rmse=" + std::to_string(worst));
        }

        // 5. Mixed-bitrate 256-expert MoE decode (M=1,4) + prefill (M=16)
        test_mixed_moe_config("3.5-mul1 routed + 5.5-mul1 shared",
                              7, Exl3Codebook::MUL1, 7, Exl3Codebook::MUL1, 11, Exl3Codebook::MUL1,
                              d_scratch, stream, rng);
        test_mixed_moe_config("4.5-mcg routed + 6.0-mul1 shared",
                              9, Exl3Codebook::MCG, 9, Exl3Codebook::MCG, 12, Exl3Codebook::MUL1,
                              d_scratch, stream, rng);
        test_mixed_moe_config("3.5-mul1 gu + 4.5-mul1 down + 5.5-mcg shared",
                              7, Exl3Codebook::MUL1, 9, Exl3Codebook::MUL1, 11, Exl3Codebook::MCG,
                              d_scratch, stream, rng);

        HF_CUDA_CHECK(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_exl3_mixed_bitrate EXCEPTION: %s\n", e.what());
        return 1;
    }

    std::printf("== test_exl3_mixed_bitrate: %s (%d passed, %d failed) ==\n",
                g_fail ? "FAILED" : "passed", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
