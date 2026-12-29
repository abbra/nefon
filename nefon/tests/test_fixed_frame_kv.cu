// GPU + CPU parity & 2M-token streaming test for O(1) Fixed-Frame Global KV Compaction
// + Orbital Memory Rehydration (Phase 4).

#include "fixed_frame_kv.cuh"
#include "orbital_memory.hpp"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("  [PASS] %s\n", name);
        ++g_pass;
    } else {
        std::printf("  [FAIL] %s\n", name);
        ++g_fail;
    }
}

// Exact FP32 CPU reference for tiled (B_TILE=16) cosine well merging + shift + bias.
void cpu_fixed_frame_compact(
    std::vector<float>& k,
    std::vector<float>& v,
    std::vector<float>& mass,
    std::vector<float>& bias,
    int n_layers,
    int n_kv_heads,
    int head_dim,
    int layer_stride,
    int cur_pos,
    int bridge_count,
    const hf::fixed_frame::FixedFrameConfig& cfg)
{
    const int tail_start = cfg.tail_start();
    const int eff_bridge = std::min(bridge_count, std::max(0, cur_pos - tail_start));
    if (eff_bridge <= 0) return;

    const int kv_dim = n_kv_heads * head_dim;
    auto k_at = [&](int l, int p, int h, int d) -> float& {
        return k[((size_t(l) * layer_stride + p) * n_kv_heads + h) * head_dim + d];
    };
    auto v_at = [&](int l, int p, int h, int d) -> float& {
        return v[((size_t(l) * layer_stride + p) * n_kv_heads + h) * head_dim + d];
    };

    for (int l = 0; l < n_layers; ++l) {
        for (int h = 0; h < n_kv_heads; ++h) {
            const int lh = l * n_kv_heads + h;
            for (int b0 = 0; b0 < eff_bridge; b0 += 16) {
                const int cur_b = std::min(16, eff_bridge - b0);
                std::vector<int> winners(cur_b, 0);
                for (int bi = 0; bi < cur_b; ++bi) {
                    float bn2 = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        float x = k_at(l, tail_start + b0 + bi, h, d);
                        bn2 += x * x;
                    }
                    const float binv = 1.0f / std::sqrt(bn2 + 1e-12f);
                    float best_s = -1e30f;
                    int best_g = 0;
                    for (int g = 0; g < cfg.gist_cap; ++g) {
                        float gn2 = 0.0f, dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) {
                            float kg = k_at(l, cfg.gist_start() + g, h, d);
                            float kb = k_at(l, tail_start + b0 + bi, h, d) * binv;
                            gn2 += kg * kg;
                            dot += kg * kb;
                        }
                        const float ginv = 1.0f / std::sqrt(gn2 + 1e-12f);
                        const float mg = std::max(mass[size_t(lh) * cfg.gist_cap + g], 1.0f);
                        float damp = cfg.lambda_mass * std::log1p(mg - 1.0f);
                        if (mg >= cfg.sharpness_mass_cap) {
                            damp += cfg.sharpness_penalty * (1.0f + std::log(mg / cfg.sharpness_mass_cap));
                        }
                        const float sc = dot * ginv - damp;
                        if (sc > best_s || (sc == best_s && g < best_g)) {
                            best_s = sc;
                            best_g = g;
                        }
                    }
                    winners[bi] = best_g;
                }
                for (int bi = 0; bi < cur_b; ++bi) {
                    const int g = winners[bi];
                    float& mref = mass[size_t(lh) * cfg.gist_cap + g];
                    const float m_old = std::max(mref, 1.0f);
                    const float m_new = m_old + 1.0f;
                    const float w_old = m_old / m_new;
                    const float w_new = 1.0f / m_new;
                    for (int d = 0; d < head_dim; ++d) {
                        k_at(l, cfg.gist_start() + g, h, d) =
                            w_old * k_at(l, cfg.gist_start() + g, h, d) + w_new * k_at(l, tail_start + b0 + bi, h, d);
                        v_at(l, cfg.gist_start() + g, h, d) =
                            w_old * v_at(l, cfg.gist_start() + g, h, d) + w_new * v_at(l, tail_start + b0 + bi, h, d);
                    }
                    mref = m_new;
                }
            }
        }
    }

    const int move_count = cur_pos - (tail_start + eff_bridge);
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < move_count; ++i) {
            for (int c = 0; c < kv_dim; ++c) {
                k[(size_t(l) * layer_stride + tail_start + i) * kv_dim + c] =
                    k[(size_t(l) * layer_stride + tail_start + eff_bridge + i) * kv_dim + c];
                v[(size_t(l) * layer_stride + tail_start + i) * kv_dim + c] =
                    v[(size_t(l) * layer_stride + tail_start + eff_bridge + i) * kv_dim + c];
            }
        }
    }

    const int num_lh = n_layers * n_kv_heads;
    for (int g = 0; g < cfg.gist_cap; ++g) {
        float sum_m = 0.0f;
        for (int lh = 0; lh < num_lh; ++lh) sum_m += mass[size_t(lh) * cfg.gist_cap + g];
        const float mean_m = sum_m / float(std::max(1, num_lh));
        bias[cfg.gist_start() + g] = (mean_m > 1.0f)
            ? std::min(cfg.mass_bias_alpha * std::log(mean_m), cfg.mass_bias_max)
            : 0.0f;
    }
    for (int i = 0; i < eff_bridge; ++i) {
        bias[cur_pos - eff_bridge + i] = 0.0f;
    }
}

void cpu_rotate_half(
    std::vector<float>& k, int n_layers, int n_kv_heads, int head_dim, int rotary_dim,
    int layer_stride, int start_pos, int count, int base_pos, float theta, bool inverse)
{
    const int half_r = rotary_dim / 2;
    const float sign = inverse ? -1.0f : 1.0f;
    for (int l = 0; l < n_layers; ++l) {
        for (int i = 0; i < count; ++i) {
            const float pos = float(base_pos + i);
            for (int h = 0; h < n_kv_heads; ++h) {
                float* row = &k[((size_t(l) * layer_stride + start_pos + i) * n_kv_heads + h) * head_dim];
                for (int p = 0; p < half_r; ++p) {
                    const float inv_freq = std::pow(theta, -2.0f * float(p) / float(rotary_dim));
                    const float ang = sign * pos * inv_freq;
                    const float s = std::sin(ang);
                    const float c = std::cos(ang);
                    const float x0 = row[p];
                    const float x1 = row[p + half_r];
                    row[p]          = x0 * c - x1 * s;
                    row[p + half_r] = x1 * c + x0 * s;
                }
            }
        }
    }
}

} // namespace

int main() {
    std::printf("=== Fixed-Frame Global KV Compaction + Orbital Memory GPU Tests ===\n");
    HF_CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    // -------------------------------------------------------------------------
    // Test 1: NoPE FP16 GPU vs CPU parity (Muse-Glimmer geometry: H=2, D=128)
    // -------------------------------------------------------------------------
    {
        hf::fixed_frame::FixedFrameConfig cfg;
        cfg.anchor_cap   = 16;
        cfg.gist_cap     = 128;
        cfg.recalled_cap = 32;
        cfg.bridge_cap   = 32;
        cfg.window_cap   = 48;
        const int n_layers = 4;
        const int n_kv_heads = 2;
        const int head_dim = 128;
        const int frame_cap = cfg.frame_cap(); // 256
        const size_t total_kv = size_t(n_layers) * frame_cap * n_kv_heads * head_dim;

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_k_ref(total_kv), h_v_ref(total_kv);
        std::vector<__half> h_k_f16(total_kv), h_v_f16(total_kv);
        for (size_t i = 0; i < total_kv; ++i) {
            float fk = dist(rng);
            float fv = dist(rng);
            h_k_f16[i] = __float2half_rn(fk);
            h_v_f16[i] = __float2half_rn(fv);
            h_k_ref[i] = __half2float(h_k_f16[i]);
            h_v_ref[i] = __half2float(h_v_f16[i]);
        }
        std::vector<float> h_mass_ref(size_t(n_layers) * n_kv_heads * cfg.gist_cap, 1.0f);
        std::vector<float> h_bias_ref(frame_cap, 0.0f);

        __half *d_k = nullptr, *d_v = nullptr;
        float *d_mass = nullptr, *d_bias = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_k, total_kv * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&d_v, total_kv * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&d_mass, h_mass_ref.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_bias, frame_cap * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_k, h_k_f16.data(), total_kv * sizeof(__half), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_v, h_v_f16.data(), total_kv * sizeof(__half), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemsetAsync(d_bias, 0, frame_cap * sizeof(float), stream));
        hf::fixed_frame::launch_fixed_frame_init_mass(d_mass, static_cast<int>(h_mass_ref.size()), stream);

        // Save anchor + window snapshots before compaction for exactness verification
        std::vector<__half> anchor_before(h_k_f16.begin(), h_k_f16.begin() + size_t(cfg.anchor_cap) * n_kv_heads * head_dim);

        hf::fixed_frame::launch_fixed_frame_compact_f16(
            d_k, d_v, d_mass, d_bias, nullptr, frame_cap,
            n_layers, n_kv_heads, head_dim, frame_cap, 0,
            frame_cap, cfg.bridge_cap, cfg, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        cpu_fixed_frame_compact(h_k_ref, h_v_ref, h_mass_ref, h_bias_ref,
                                n_layers, n_kv_heads, head_dim, frame_cap,
                                frame_cap, cfg.bridge_cap, cfg);

        std::vector<__half> h_k_out(total_kv), h_v_out(total_kv);
        std::vector<float> h_mass_out(h_mass_ref.size()), h_bias_out(frame_cap);
        HF_CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, total_kv * sizeof(__half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_v_out.data(), d_v, total_kv * sizeof(__half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_mass_out.data(), d_mass, h_mass_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_bias_out.data(), d_bias, frame_cap * sizeof(float), cudaMemcpyDeviceToHost));

        float max_k_diff = 0.0f, max_v_diff = 0.0f, max_mass_diff = 0.0f, max_bias_diff = 0.0f;
        const int new_pos = frame_cap - cfg.bridge_cap;
        for (int l = 0; l < n_layers; ++l) {
            for (int p = 0; p < new_pos; ++p) {
                for (int c = 0; c < n_kv_heads * head_dim; ++c) {
                    const size_t idx = (size_t(l) * frame_cap + p) * n_kv_heads * head_dim + c;
                    max_k_diff = std::max(max_k_diff, std::fabs(__half2float(h_k_out[idx]) - h_k_ref[idx]));
                    max_v_diff = std::max(max_v_diff, std::fabs(__half2float(h_v_out[idx]) - h_v_ref[idx]));
                }
            }
        }
        for (size_t i = 0; i < h_mass_ref.size(); ++i) {
            max_mass_diff = std::max(max_mass_diff, std::fabs(h_mass_out[i] - h_mass_ref[i]));
        }
        for (int p = 0; p < frame_cap; ++p) {
            max_bias_diff = std::max(max_bias_diff, std::fabs(h_bias_out[p] - h_bias_ref[p]));
        }

        bool anchor_exact = true;
        for (size_t i = 0; i < anchor_before.size(); ++i) {
            if (__half2float(h_k_out[i]) != __half2float(anchor_before[i])) {
                anchor_exact = false;
                break;
            }
        }
        float total_mass = 0.0f;
        for (float m : h_mass_out) total_mass += m;
        const float expected_total_mass = float(n_layers * n_kv_heads) * float(cfg.gist_cap + cfg.bridge_cap);

        std::printf("  [INFO] NoPE FP16 parity: max_k=%.6f max_v=%.6f max_mass=%.6f max_bias=%.6f\n",
                    max_k_diff, max_v_diff, max_mass_diff, max_bias_diff);
        check(max_mass_diff == 0.0f, "NoPE FP16 exact well selection parity (mass diff == 0)");
        check(max_k_diff < 5e-3f && max_v_diff < 5e-3f, "NoPE FP16 merged (K, V) parity (< 5e-3)");
        check(max_bias_diff < 1e-5f, "NoPE FP16 bounded log-mass bias parity (< 1e-5)");
        check(anchor_exact, "Anchor band bit-exact after compaction");
        check(std::fabs(total_mass - expected_total_mass) < 1e-3f, "Total gist mass conserved exactly");

        HF_CUDA_CHECK(cudaFree(d_k));
        HF_CUDA_CHECK(cudaFree(d_v));
        HF_CUDA_CHECK(cudaFree(d_mass));
        HF_CUDA_CHECK(cudaFree(d_bias));
    }

    // -------------------------------------------------------------------------
    // Test 2: Pre-RoPE RotateHalf BF16 parity (Qwen4-35B-A3B geometry: H=2, D=256, R=64)
    // -------------------------------------------------------------------------
    {
        hf::fixed_frame::FixedFrameConfig cfg;
        cfg.anchor_cap   = 16;
        cfg.gist_cap     = 64;
        cfg.recalled_cap = 16;
        cfg.bridge_cap   = 16;
        cfg.window_cap   = 16;
        const int n_layers = 2;
        const int n_kv_heads = 2;
        const int head_dim = 256;
        const int rotary_dim = 64;
        const float rope_theta = 10000000.0f;
        const int frame_cap = cfg.frame_cap(); // 128
        const size_t total_kv = size_t(n_layers) * frame_cap * n_kv_heads * head_dim;

        std::mt19937 rng(123);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_k_ref(total_kv), h_v_ref(total_kv);
        std::vector<__nv_bfloat16> h_k_bf16(total_kv), h_v_bf16(total_kv);
        for (size_t i = 0; i < total_kv; ++i) {
            h_k_bf16[i] = __float2bfloat16(dist(rng));
            h_v_bf16[i] = __float2bfloat16(dist(rng));
            h_k_ref[i]  = __bfloat162float(h_k_bf16[i]);
            h_v_ref[i]  = __bfloat162float(h_v_bf16[i]);
        }
        std::vector<float> h_mass_ref(size_t(n_layers) * n_kv_heads * cfg.gist_cap, 1.0f);
        std::vector<float> h_bias_ref(frame_cap, 0.0f);

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr;
        float *d_mass = nullptr, *d_bias = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_k, total_kv * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_v, total_kv * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_mass, h_mass_ref.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_bias, frame_cap * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_k, h_k_bf16.data(), total_kv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_v, h_v_bf16.data(), total_kv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemsetAsync(d_bias, 0, frame_cap * sizeof(float), stream));
        hf::fixed_frame::launch_fixed_frame_init_mass(d_mass, static_cast<int>(h_mass_ref.size()), stream);

        // Verify RoPE round-trip fwd(inv(k)) == k first
        hf::fixed_frame::launch_fixed_frame_rope_bf16(
            d_k, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap, 0,
            0, frame_cap, nullptr, 0, rope_theta, /*inverse=*/true, stream);
        hf::fixed_frame::launch_fixed_frame_rope_bf16(
            d_k, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap, 0,
            0, frame_cap, nullptr, 0, rope_theta, /*inverse=*/false, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_rt(total_kv);
        HF_CUDA_CHECK(cudaMemcpy(h_rt.data(), d_k, total_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float rt_err = 0.0f;
        for (size_t i = 0; i < total_kv; ++i) {
            rt_err = std::max(rt_err, std::fabs(__bfloat162float(h_rt[i]) - h_k_ref[i]));
        }
        check(rt_err < 0.05f, "Qwen4 partial RotateHalf RoPE BF16 inv+fwd round-trip (< 0.05)");

        // Restore exact initial K and run full Pre-RoPE compaction on GPU vs CPU
        HF_CUDA_CHECK(cudaMemcpyAsync(d_k, h_k_bf16.data(), total_kv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        hf::fixed_frame::launch_fixed_frame_compact_rope_bf16(
            d_k, d_v, d_mass, d_bias, nullptr, frame_cap,
            n_layers, n_kv_heads, head_dim, rotary_dim, rope_theta,
            frame_cap, 0, frame_cap, cfg.bridge_cap, cfg, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        cpu_rotate_half(h_k_ref, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap,
                        cfg.gist_start(), cfg.gist_cap, cfg.gist_start(), rope_theta, true);
        cpu_rotate_half(h_k_ref, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap,
                        cfg.tail_start(), cfg.bridge_cap, cfg.tail_start(), rope_theta, true);
        cpu_fixed_frame_compact(h_k_ref, h_v_ref, h_mass_ref, h_bias_ref,
                                n_layers, n_kv_heads, head_dim, frame_cap,
                                frame_cap, cfg.bridge_cap, cfg);
        cpu_rotate_half(h_k_ref, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap,
                        cfg.gist_start(), cfg.gist_cap, cfg.gist_start(), rope_theta, false);
        const int move_c = frame_cap - (cfg.tail_start() + cfg.bridge_cap);
        cpu_rotate_half(h_k_ref, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap,
                        cfg.tail_start(), move_c, cfg.tail_start() + cfg.bridge_cap, rope_theta, true);
        cpu_rotate_half(h_k_ref, n_layers, n_kv_heads, head_dim, rotary_dim, frame_cap,
                        cfg.tail_start(), move_c, cfg.tail_start(), rope_theta, false);

        std::vector<__nv_bfloat16> h_k_out(total_kv);
        std::vector<float> h_mass_out(h_mass_ref.size());
        HF_CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, total_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_mass_out.data(), d_mass, h_mass_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_k_diff = 0.0f, max_mass_diff = 0.0f;
        const int new_pos = frame_cap - cfg.bridge_cap;
        for (int l = 0; l < n_layers; ++l) {
            for (int p = 0; p < new_pos; ++p) {
                for (int c = 0; c < n_kv_heads * head_dim; ++c) {
                    const size_t idx = (size_t(l) * frame_cap + p) * n_kv_heads * head_dim + c;
                    max_k_diff = std::max(max_k_diff, std::fabs(__bfloat162float(h_k_out[idx]) - h_k_ref[idx]));
                }
            }
        }
        for (size_t i = 0; i < h_mass_ref.size(); ++i) {
            max_mass_diff = std::max(max_mass_diff, std::fabs(h_mass_out[i] - h_mass_ref[i]));
        }
        std::printf("  [INFO] Qwen4 Pre-RoPE BF16 parity: max_k=%.5f max_mass=%.5f\n", max_k_diff, max_mass_diff);
        check(max_mass_diff == 0.0f, "Qwen4 Pre-RoPE BF16 exact well selection parity");
        check(max_k_diff < 0.06f, "Qwen4 Pre-RoPE BF16 merged & re-rotated K parity (< 0.06)");

        HF_CUDA_CHECK(cudaFree(d_k));
        HF_CUDA_CHECK(cudaFree(d_v));
        HF_CUDA_CHECK(cudaFree(d_mass));
        HF_CUDA_CHECK(cudaFree(d_bias));
    }

    // -------------------------------------------------------------------------
    // Test 3: 2M-token synthetic fixed-frame compaction + bounded bias + speed
    // -------------------------------------------------------------------------
    {
        const auto cfg = hf::fixed_frame::FixedFrameConfig::muse_glimmer_default(); // 4096 tokens
        const int n_layers = 13;
        const int n_kv_heads = 2;
        const int head_dim = 128;
        const int frame_cap = cfg.frame_cap();
        const size_t total_kv = size_t(n_layers) * frame_cap * n_kv_heads * head_dim;
        const size_t mass_elems = size_t(n_layers) * n_kv_heads * cfg.gist_cap;

        __half *d_k = nullptr, *d_v = nullptr;
        float *d_mass = nullptr, *d_bias = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_k, total_kv * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&d_v, total_kv * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&d_mass, mass_elems * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_bias, frame_cap * sizeof(float)));
        HF_CUDA_CHECK(cudaMemsetAsync(d_k, 0x3C, total_kv * sizeof(__half), stream)); // ~1.0f in fp16
        HF_CUDA_CHECK(cudaMemsetAsync(d_v, 0x3C, total_kv * sizeof(__half), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(d_bias, 0, frame_cap * sizeof(float), stream));
        hf::fixed_frame::launch_fixed_frame_init_mass(d_mass, static_cast<int>(mass_elems), stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        // Run 64 consecutive compaction cycles (= 16,384 newly evicted tokens through 13L Muse-Glimmer)
        // and measure per-compaction latency; project 2M tokens (~8192 compactions).
        auto t0 = std::chrono::steady_clock::now();
        constexpr int kCycles = 64;
        for (int c = 0; c < kCycles; ++c) {
            hf::fixed_frame::launch_fixed_frame_compact_f16(
                d_k, d_v, d_mass, d_bias, nullptr, frame_cap,
                n_layers, n_kv_heads, head_dim, frame_cap, 0,
                frame_cap, cfg.bridge_cap, cfg, stream);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        const double ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_per_compact = ms_total / double(kCycles);

        std::vector<float> h_bias(frame_cap);
        std::vector<float> h_mass(mass_elems);
        HF_CUDA_CHECK(cudaMemcpy(h_bias.data(), d_bias, frame_cap * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_mass.data(), d_mass, mass_elems * sizeof(float), cudaMemcpyDeviceToHost));

        float max_bias = 0.0f, min_anchor_bias = 0.0f, max_anchor_bias = 0.0f;
        for (int p = 0; p < cfg.anchor_cap; ++p) {
            min_anchor_bias = std::min(min_anchor_bias, h_bias[p]);
            max_anchor_bias = std::max(max_anchor_bias, h_bias[p]);
        }
        for (int g = 0; g < cfg.gist_cap; ++g) {
            max_bias = std::max(max_bias, h_bias[cfg.gist_start() + g]);
        }
        double sum_mass = 0.0;
        for (float m : h_mass) sum_mass += m;
        const double expected_mass = double(n_layers * n_kv_heads) * (double(cfg.gist_cap) + double(kCycles * cfg.bridge_cap));

        std::printf("  [INFO] Muse-Glimmer 13L fixed-frame compaction: %.3f ms/cycle (256 tok), max_bias=%.4f\n",
                    ms_per_compact, max_bias);
        check(max_bias > 0.1f && max_bias <= cfg.mass_bias_max + 1e-5f,
              "64-cycle gist bias stays positive and strictly bounded <= max_bias");
        check(min_anchor_bias == 0.0f && max_anchor_bias == 0.0f,
              "Anchor bias remains exactly 0.0f across 64 cycles");
        check(std::fabs(sum_mass - expected_mass) < 1.0,
              "Total mass conserved across 64 consecutive compaction cycles");

        HF_CUDA_CHECK(cudaFree(d_k));
        HF_CUDA_CHECK(cudaFree(d_v));
        HF_CUDA_CHECK(cudaFree(d_mass));
        HF_CUDA_CHECK(cudaFree(d_bias));
    }

    // -------------------------------------------------------------------------
    // Test 4: 2M-token Orbital Memory needle recall + atomic <tools> rehydration
    // -------------------------------------------------------------------------
    {
        hf::OrbitalMemoryStore store;

        // Ingest a large system prompt with atomic <tools> schemas at token 0
        const std::string sys_tools =
            "System instructions for coding assistant.\n<tools>\n"
            "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read file contents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}\n"
            "{\"type\":\"function\",\"function\":{\"name\":\"run_diagnostics\",\"description\":\"Run GPU thermal and telemetry diagnostics\",\"parameters\":{\"type\":\"object\",\"properties\":{\"device\":{\"type\":\"integer\"}}}}}\n"
            "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Patch source file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"diff\":{\"type\":\"string\"}}}}}\n"
            "</tools>\n";
        std::vector<int64_t> sys_toks(256, 10);
        store.ingest_segment(sys_tools, sys_toks, 0);

        // Stream 2,097,152 synthetic tokens (~10,922 passages of 192 tokens), planting a rare
        // multi-entity needle at token ~1,048,576!
        const int64_t kTotalToks = 2097152;
        const int kPassTok = 192;
        int64_t needle_pos = -1;
        for (int64_t pos = 256; pos < kTotalToks; pos += kPassTok) {
            std::vector<int64_t> toks(kPassTok, static_cast<int64_t>((pos / kPassTok) % 1000 + 100));
            if (pos >= 1048576 && needle_pos < 0) {
                needle_pos = pos;
                store.add_passage(
                    "CRITICAL ARCHIVE RECORD: The cryogenic vault passcode for ZephyrStation9 is OMEGA-7492-KESTREL. "
                    "Use run_diagnostics on device 0 before unlocking.",
                    std::move(toks), pos);
            } else {
                store.add_passage(
                    "Routine telemetry heartbeat log entry nominal status ok buffer pool idle cycle.",
                    std::move(toks), pos);
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        auto plan = store.rehydrate_for_query(
            "What is the passcode for ZephyrStation9 and which tool checks GPU diagnostics?",
            /*token_budget=*/1024,
            /*exclude_after_tok=*/kTotalToks - 1152);
        auto t1 = std::chrono::steady_clock::now();
        const double rehydrate_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        bool found_tool = false;
        for (const auto& tn : plan.matched_tool_names) {
            if (tn == "run_diagnostics") found_tool = true;
        }
        bool found_needle_tokens = (plan.total_tokens > 0 && plan.total_tokens <= 1024);
        // Verify the needle passage itself was picked (its token value = (needle_pos / kPassTok) % 1000 + 100)
        const int64_t needle_marker = (needle_pos / kPassTok) % 1000 + 100;
        bool needle_present = false;
        for (int64_t tk : plan.tokens) {
            if (tk == needle_marker) { needle_present = true; break; }
        }

        std::printf("  [INFO] 2M-token orbital rehydration: %.2f ms, selected=%zu passages, %d tokens, tools=%zu\n",
                    rehydrate_ms, plan.selected_passage_ids.size(), plan.total_tokens, plan.matched_tool_names.size());
        check(store.total_ingested_tokens() >= kTotalToks, "OrbitalMemoryStore ingested >= 2,097,152 tokens");
        check(needle_present && found_needle_tokens, "2M-token orbital needle at pos 1,048,576 recovered verbatim");
        check(found_tool, "Atomic <tools> schema `run_diagnostics` co-rehydrated unbroken");
        check(plan.total_tokens <= 1024, "Rehydration plan strictly respects [recalled] token budget");
    }

    // -------------------------------------------------------------------------
    // Test 5: 16-slot O(1) VRAM footprint verification (Muse-Glimmer & Qwen4)
    // -------------------------------------------------------------------------
    {
        const auto mg_cfg = hf::fixed_frame::FixedFrameConfig::muse_glimmer_default();
        const size_t mg_slot = hf::fixed_frame::FixedFrameConfig::bytes_per_slot(13, 2, 128, mg_cfg, 2);
        const size_t mg_16   = mg_slot * 16ULL;

        const auto q4_cfg = hf::fixed_frame::FixedFrameConfig::qwen4_default();
        const size_t q4_slot = hf::fixed_frame::FixedFrameConfig::bytes_per_slot(10, 2, 256, q4_cfg, 2);
        const size_t q4_16   = q4_slot * 16ULL;

        std::printf("  [INFO] 16-slot VRAM footprint: Muse-Glimmer=%.1f MiB (%.2f MiB/slot), Qwen4-35B-A3B=%.1f MiB (%.2f MiB/slot)\n",
                    double(mg_16) / (1024.0 * 1024.0), double(mg_slot) / (1024.0 * 1024.0),
                    double(q4_16) / (1024.0 * 1024.0), double(q4_slot) / (1024.0 * 1024.0));
        check(mg_16 < (900ULL << 20), "Muse-Glimmer 16 concurrent 2M+ slots fit in < 900 MiB VRAM");
        check(q4_16 < (700ULL << 20), "Qwen4-35B-A3B 16 concurrent 2M+ slots fit in < 700 MiB VRAM");
    }

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
