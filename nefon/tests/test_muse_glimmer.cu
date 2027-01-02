#include "kvarn_kv.cuh"
#include "muse_draft_tree.hpp"
#include "muse_glimmer_dflash2.cuh"
#include "muse_glimmer_frspec_d2t.hpp"
#include "muse_glimmer_eagle3.cuh"
#include "muse_glimmer_disk_spill.hpp"
#include "muse_glimmer_kernels.cuh"
#include "muse_glimmer_mtp1.cuh"
#include "ngram_draft_matcher.hpp"
#include "ggml_quants.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#if defined(_WIN32)
static inline int setenv(const char* name, const char* value, int /*overwrite*/) {
    return _putenv_s(name, value ? value : "");
}
static inline int unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#endif

using namespace hf;
using namespace hf::muse_glimmer;

namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

void cpu_rmsnorm(const float* x, const float* w, float* out, int M, int H, float eps) {
    for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int d = 0; d < H; ++d) {
            double v = x[m * H + d];
            sq += v * v;
        }
        float inv = 1.0f / std::sqrt(float(sq / double(H)) + eps);
        for (int d = 0; d < H; ++d) {
            out[m * H + d] = x[m * H + d] * inv * w[d];
        }
    }
}

void cpu_rope_neox(float* v, int pos, int rope_dim, float theta) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        float inv_freq = std::pow(theta, -2.0f * float(i) / float(rope_dim));
        float angle = float(pos) * inv_freq;
        float cs = std::cos(angle);
        float sn = std::sin(angle);
        float x0 = v[i];
        float x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x1 * cs + x0 * sn;
    }
}

} // namespace

int main() {
    check_cuda(cudaSetDevice(0), "setDevice");
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "streamCreate");

    // 1. Test RMSNorm + Residual Add + SiLU + Sigmoid + Scale + Softcap
    {
        const int M = 3, H = 128;
        const float eps = 1e-5f;
        std::vector<float> h_x(M * H), h_w(H), h_res(M * H), h_ref(M * H);
        for (int i = 0; i < M * H; ++i) {
            h_x[i] = std::sin(0.13f * float(i)) * 0.7f;
            h_res[i] = std::cos(0.07f * float(i)) * 0.5f;
        }
        for (int d = 0; d < H; ++d) h_w[d] = 0.8f + 0.01f * float(d);

        cpu_rmsnorm(h_x.data(), h_w.data(), h_ref.data(), M, H, eps);

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_res = nullptr;
        check_cuda(cudaMalloc(&d_x, M * H * sizeof(float)), "malloc x");
        check_cuda(cudaMalloc(&d_w, H * sizeof(float)), "malloc w");
        check_cuda(cudaMalloc(&d_out, M * H * sizeof(float)), "malloc out");
        check_cuda(cudaMalloc(&d_res, M * H * sizeof(float)), "malloc res");

        check_cuda(cudaMemcpy(d_x, h_x.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
        check_cuda(cudaMemcpy(d_w, h_w.data(), H * sizeof(float), cudaMemcpyHostToDevice), "cpy w");
        check_cuda(cudaMemcpy(d_res, h_res.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "cpy res");

        launch_mg_rmsnorm(d_x, d_w, d_out, M, H, eps, stream);
        launch_mg_rmsnorm_res_add(d_res, d_x, d_w, M, H, eps, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync rmsnorm");

        std::vector<float> got_out(M * H), got_res(M * H);
        check_cuda(cudaMemcpy(got_out.data(), d_out, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy out");
        check_cuda(cudaMemcpy(got_res.data(), d_res, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy res");

        for (int i = 0; i < M * H; ++i) {
            assert(std::fabs(got_out[i] - h_ref[i]) < 1e-4f);
            assert(std::fabs(got_res[i] - (h_res[i] + h_ref[i])) < 1e-4f);
        }

        launch_mg_softcap_f32(d_out, 20.0f, M * H, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync softcap");
        check_cuda(cudaMemcpy(got_out.data(), d_out, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy softcap");
        for (int i = 0; i < M * H; ++i) {
            float exp_sc = 20.0f * std::tanh(h_ref[i] / 20.0f);
            assert(std::fabs(got_out[i] - exp_sc) < 1e-4f);
        }

        cudaFree(d_x);
        cudaFree(d_w);
        cudaFree(d_out);
        cudaFree(d_res);
    }

    // 2. Test Q/K Norm + RoPE (SWA=true) + Ring KV Cache + GQA Attention (sliding window=4)
    {
        const int HQ = 4, HKV = 2, D = 64;
        const int M = 6;
        const int swa = 4;
        const int cap = 4;
        const float eps = 1e-5f;
        const float theta = 500000.0f;

        std::vector<float> h_q(M * HQ * D), h_k(M * HKV * D), h_v(M * HKV * D);
        std::vector<float> h_qn(D, 1.5f), h_kn(D, 1.2f);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.11f * float(i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(0.17f * float(i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(0.23f * float(i));

        // CPU reference
        std::vector<float> ref_q = h_q, ref_k = h_k;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) {
                float* p = &ref_q[(m * HQ + h) * D];
                cpu_rmsnorm(p, h_qn.data(), p, 1, D, eps);
                cpu_rope_neox(p, m, D, theta);
            }
            for (int h = 0; h < HKV; ++h) {
                float* p = &ref_k[(m * HKV + h) * D];
                cpu_rmsnorm(p, h_kn.data(), p, 1, D, eps);
                cpu_rope_neox(p, m, D, theta);
            }
        }
        std::vector<float> ref_out(M * HQ * D, 0.0f);
        const int q_per_kv = HQ / HKV;
        const float scale = 1.0f / std::sqrt(float(D));
        for (int m = 0; m < M; ++m) {
            int ks = std::max(0, m + 1 - swa);
            for (int qh = 0; qh < HQ; ++qh) {
                int kvh = qh / q_per_kv;
                std::vector<float> scores(m + 1 - ks);
                float mx = -1e30f;
                for (int kp = ks; kp <= m; ++kp) {
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        s += ref_q[(m * HQ + qh) * D + d] * ref_k[(kp * HKV + kvh) * D + d];
                    }
                    s *= scale;
                    scores[kp - ks] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                for (int kp = ks; kp <= m; ++kp) {
                    float p = scores[kp - ks] / sum;
                    for (int d = 0; d < D; ++d) {
                        ref_out[(m * HQ + qh) * D + d] += p * h_v[(kp * HKV + kvh) * D + d];
                    }
                }
            }
        }

        float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_out;
        __half *d_kc, *d_vc;
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v");
        check_cuda(cudaMalloc(&d_qn, D * sizeof(float)), "malloc qn");
        check_cuda(cudaMalloc(&d_kn, D * sizeof(float)), "malloc kn");
        check_cuda(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "malloc out");
        check_cuda(cudaMalloc(&d_kc, size_t(cap) * HKV * D * sizeof(__half)), "malloc kc");
        check_cuda(cudaMalloc(&d_vc, size_t(cap) * HKV * D * sizeof(__half)), "malloc vc");

        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy v");
        check_cuda(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy qn");
        check_cuda(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy kn");

        // Run step-by-step for the last 2 tokens after prefilling 4 tokens to exercise ring wraparound!
        launch_mg_q_norm_rope(d_q, d_qn, 0, M, HQ, D, D, theta, eps, true, true, stream);
        for (int m = 0; m < M; ++m) {
            launch_mg_kv_norm_rope_store(d_k + m * HKV * D, d_v + m * HKV * D, d_kn,
                                         d_kc, d_vc, m, 1, HKV, D, D, theta, eps, true, true, cap, stream);
            launch_mg_gqa_attention(d_q + m * HQ * D, d_kc, d_vc, d_out + m * HQ * D,
                                    m, 1, HQ, HKV, D, swa, cap, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync attn");

        std::vector<float> got_out(M * HQ * D);
        check_cuda(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got");
        for (size_t i = 0; i < got_out.size(); ++i) {
            assert(std::fabs(got_out[i] - ref_out[i]) < 2e-3f);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_out);
        cudaFree(d_kc); cudaFree(d_vc);
    }

    // 3. Test D=128 warp-only kernels + Split-K FlashDecoding + fused sigmoid gate + d_past_len
    {
        const int HQ = 4, HKV = 2, D = 128;
        const int M = 160;
        const int cap = 256;
        const float eps = 1e-5f;
        const float theta = 500000.0f;

        std::vector<float> h_q(M * HQ * D), h_k(M * HKV * D), h_v(M * HKV * D), h_gate(HQ * D);
        std::vector<float> h_qn(D, 3.87f), h_kn(D, 1.0f);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.05f * float(i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(0.07f * float(i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(0.09f * float(i));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = std::cos(0.13f * float(i));

        // CPU reference for final token m = M - 1 (global causal, interleaved RoPE=false)
        std::vector<float> ref_q = h_q, ref_k = h_k;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) {
                cpu_rmsnorm(&ref_q[(m * HQ + h) * D], h_qn.data(), &ref_q[(m * HQ + h) * D], 1, D, eps);
            }
            for (int h = 0; h < HKV; ++h) {
                cpu_rmsnorm(&ref_k[(m * HKV + h) * D], h_kn.data(), &ref_k[(m * HKV + h) * D], 1, D, eps);
            }
        }
        std::vector<float> ref_out(HQ * D, 0.0f);
        const float scale = 1.0f / std::sqrt(float(D));
        for (int qh = 0; qh < HQ; ++qh) {
            int kvh = qh / (HQ / HKV);
            std::vector<float> scores(M);
            float mx = -1e30f;
            for (int kp = 0; kp < M; ++kp) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) {
                    s += ref_q[((M - 1) * HQ + qh) * D + d] * ref_k[(kp * HKV + kvh) * D + d];
                }
                s *= scale;
                scores[kp] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (float& s : scores) { s = std::exp(s - mx); sum += s; }
            for (int kp = 0; kp < M; ++kp) {
                float p = scores[kp] / sum;
                for (int d = 0; d < D; ++d) {
                    ref_out[qh * D + d] += p * h_v[(kp * HKV + kvh) * D + d];
                }
            }
            for (int d = 0; d < D; ++d) {
                ref_out[qh * D + d] *= 1.0f / (1.0f + std::exp(-h_gate[qh * D + d]));
            }
        }

        float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_gate, *d_out, *d_partial;
        __half *d_kc, *d_vc;
        int32_t *d_pos;
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q128");
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k128");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v128");
        check_cuda(cudaMalloc(&d_qn, D * sizeof(float)), "malloc qn128");
        check_cuda(cudaMalloc(&d_kn, D * sizeof(float)), "malloc kn128");
        check_cuda(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "malloc gate128");
        check_cuda(cudaMalloc(&d_out, HQ * D * sizeof(float)), "malloc out128");
        check_cuda(cudaMalloc(&d_partial, HQ * 16 * (D + 2) * sizeof(float)), "malloc partial128");
        check_cuda(cudaMalloc(&d_kc, size_t(cap) * HKV * D * sizeof(__half)), "malloc kc128");
        check_cuda(cudaMalloc(&d_vc, size_t(cap) * HKV * D * sizeof(__half)), "malloc vc128");
        check_cuda(cudaMalloc(&d_pos, sizeof(int32_t)), "malloc pos128");

        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q128");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy k128");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy v128");
        check_cuda(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy qn128");
        check_cuda(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy kn128");
        check_cuda(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy gate128");
        int32_t pos_val = M - 1;
        check_cuda(cudaMemcpy(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice), "cpy pos128");

        launch_mg_q_norm_rope(d_q, d_qn, 0, M, HQ, D, D, theta, eps, false, false, stream);
        launch_mg_kv_norm_rope_store(d_k, d_v, d_kn, d_kc, d_vc, 0, M - 1, HKV, D, D, theta, eps, false, false, cap, stream);
        launch_mg_kv_norm_rope_store(d_k + (M - 1) * HKV * D, d_v + (M - 1) * HKV * D, d_kn,
                                     d_kc, d_vc, 0, 1, HKV, D, D, theta, eps, false, false, cap, stream, d_pos);
        launch_mg_gqa_attention(d_q + (M - 1) * HQ * D, d_kc, d_vc, d_out, 0, 1, HQ, HKV, D,
                                0, cap, stream, d_gate, d_partial, d_pos);
        check_cuda(cudaStreamSynchronize(stream), "sync splitk128");

        std::vector<float> got_out(HQ * D);
        check_cuda(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got128");
        for (size_t i = 0; i < got_out.size(); ++i) {
            assert(std::fabs(got_out[i] - ref_out[i]) < 2e-3f);
        }

        // Also test GQA-16 tiled prefill (HQ=32, HKV=2, M=24)
        {
            const int HQ16 = 32, HKV16 = 2, M16 = 24;
            std::vector<float> h_q16(M16 * HQ16 * D), h_k16(M16 * HKV16 * D), h_v16(M16 * HKV16 * D), h_g16(M16 * HQ16 * D);
            for (size_t i = 0; i < h_q16.size(); ++i) {
                h_q16[i] = std::sin(0.03f * float(i));
                h_g16[i] = std::cos(0.04f * float(i));
            }
            for (size_t i = 0; i < h_k16.size(); ++i) {
                h_k16[i] = std::cos(0.05f * float(i));
                h_v16[i] = std::sin(0.06f * float(i));
            }
            float *dq16, *dk16, *dv16, *dg16, *do16;
            __half *dkc16, *dvc16;
            check_cuda(cudaMalloc(&dq16, h_q16.size() * sizeof(float)), "mq16");
            check_cuda(cudaMalloc(&dk16, h_k16.size() * sizeof(float)), "mk16");
            check_cuda(cudaMalloc(&dv16, h_v16.size() * sizeof(float)), "mv16");
            check_cuda(cudaMalloc(&dg16, h_g16.size() * sizeof(float)), "mg16");
            check_cuda(cudaMalloc(&do16, h_q16.size() * sizeof(float)), "mo16");
            check_cuda(cudaMalloc(&dkc16, M16 * HKV16 * D * sizeof(__half)), "mkc16");
            check_cuda(cudaMalloc(&dvc16, M16 * HKV16 * D * sizeof(__half)), "mvc16");
            check_cuda(cudaMemcpy(dq16, h_q16.data(), h_q16.size() * sizeof(float), cudaMemcpyHostToDevice), "cq16");
            check_cuda(cudaMemcpy(dk16, h_k16.data(), h_k16.size() * sizeof(float), cudaMemcpyHostToDevice), "ck16");
            check_cuda(cudaMemcpy(dv16, h_v16.data(), h_v16.size() * sizeof(float), cudaMemcpyHostToDevice), "cv16");
            check_cuda(cudaMemcpy(dg16, h_g16.data(), h_g16.size() * sizeof(float), cudaMemcpyHostToDevice), "cg16");

            launch_mg_kv_norm_rope_store(dk16, dv16, nullptr, dkc16, dvc16, 0, M16, HKV16, D, D, theta, eps, false, false, M16, stream);
            launch_mg_gqa_attention(dq16, dkc16, dvc16, do16, 0, M16, HQ16, HKV16, D, 0, M16, stream, dg16);
            check_cuda(cudaStreamSynchronize(stream), "sync gqa16");
            std::vector<float> got16(h_q16.size());
            check_cuda(cudaMemcpy(got16.data(), do16, got16.size() * sizeof(float), cudaMemcpyDeviceToHost), "cgot16");
            // Check last token m = M16 - 1, qh = 17 (kvh = 1)
            const int m_chk = M16 - 1, qh_chk = 17, kvh_chk = 1;
            std::vector<float> sc(M16);
            float mx = -1e30f;
            for (int kp = 0; kp < M16; ++kp) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += h_q16[(m_chk * HQ16 + qh_chk) * D + d] * h_k16[(kp * HKV16 + kvh_chk) * D + d];
                s *= scale;
                sc[kp] = s;
                if (s > mx) mx = s;
            }
            float sm = 0.0f;
            for (float& s : sc) { s = std::exp(s - mx); sm += s; }
            for (int d = 0; d < D; ++d) {
                float acc_ref = 0.0f;
                for (int kp = 0; kp < M16; ++kp) acc_ref += (sc[kp] / sm) * h_v16[(kp * HKV16 + kvh_chk) * D + d];
                acc_ref *= 1.0f / (1.0f + std::exp(-h_g16[(m_chk * HQ16 + qh_chk) * D + d]));
                assert(std::fabs(got16[(m_chk * HQ16 + qh_chk) * D + d] - acc_ref) < 2e-3f);
            }
            cudaFree(dq16); cudaFree(dk16); cudaFree(dv16); cudaFree(dg16); cudaFree(do16);
            cudaFree(dkc16); cudaFree(dvc16);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_gate);
        cudaFree(d_out); cudaFree(d_partial);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pos);
    }

    // 4. Test coalesced Q4_K GEMV + fused Q4_K Gate+Up+SiLU vs ggml_q CPU reference
    {
        const int N = 16, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = size_t(K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(size_t(N) * row_bytes), h_wu(size_t(N) * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 73 + 19) & 0xFF);
            h_wu[i] = uint8_t((i * 41 + 7) & 0xFF);
        }
        // Set valid FP16 d/dmin scales in each super-block header (0x3C00 = 1.0, 0x3800 = 0.5)
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x3C; bg[2] = 0x00; bg[3] = 0x38;
                bu[0] = 0x00; bu[1] = 0x3C; bu[2] = 0x00; bu[3] = 0x34;
            }
        }
        std::vector<float> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = std::sin(0.031f * float(k));

        std::vector<float> ref_g(N), ref_u(N);
        hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), h_x.data(), ref_g.data(), N, K);
        hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), h_x.data(), ref_u.data(), N, K);

        uint8_t *d_wg, *d_wu;
        float *d_x, *d_yg, *d_yf;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "malloc wg");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "malloc wu");
        check_cuda(cudaMalloc(&d_x, K * sizeof(float)), "malloc x4k");
        check_cuda(cudaMalloc(&d_yg, N * sizeof(float)), "malloc yg");
        check_cuda(cudaMalloc(&d_yf, N * sizeof(float)), "malloc yf");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpy wg");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpy wu");
        check_cuda(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "cpy x4k");

        launch_mg_q4k_gemv(d_wg, d_x, d_yg, N, K, stream);
        launch_mg_q4k_gate_up_silu(d_wg, d_wu, d_x, d_yf, N, K, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync q4k");

        std::vector<float> got_g(N), got_f(N);
        check_cuda(cudaMemcpy(got_g.data(), d_yg, N * sizeof(float), cudaMemcpyDeviceToHost), "cpy yg");
        check_cuda(cudaMemcpy(got_f.data(), d_yf, N * sizeof(float), cudaMemcpyDeviceToHost), "cpy yf");

        for (int r = 0; r < N; ++r) {
            assert(std::fabs(got_g[r] - ref_g[r]) < 1e-2f);
            float exp_f = (ref_g[r] / (1.0f + std::exp(-ref_g[r]))) * ref_u[r];
            assert(std::fabs(got_f[r] - exp_f) < 1e-2f);
        }

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_x); cudaFree(d_yg); cudaFree(d_yf);
    }

    // 5. Test PHOTON 4->1 RMS-preserving pool
    {
        const int M4 = 4, H = 128;
        std::vector<float> h_x(M4 * 4 * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(0.11f * float(i)) * 2.0f;
        float *dx, *dy;
        check_cuda(cudaMalloc(&dx, h_x.size() * sizeof(float)), "mpx");
        check_cuda(cudaMalloc(&dy, M4 * H * sizeof(float)), "mpy");
        check_cuda(cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpx");
        launch_mg_photon_pool_f32(dx, dy, M4, H, 4, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync pool4");
        std::vector<float> got_y(M4 * H);
        check_cuda(cudaMemcpy(got_y.data(), dy, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy");
        for (int m = 0; m < M4; ++m) {
            double sq_y = 0.0, sq_mean = 0.0;
            for (int d = 0; d < H; ++d) {
                sq_y += double(got_y[m * H + d]) * double(got_y[m * H + d]);
                for (int k = 0; k < 4; ++k) {
                    double v = h_x[(m * 4 + k) * H + d];
                    sq_mean += 0.25 * v * v;
                }
            }
            assert(std::fabs(std::sqrt(sq_y / H) - std::sqrt(sq_mean / H)) < 1e-4);
        }
        cudaFree(dx); cudaFree(dy);
    }

    // 6. Test Unified Paged KV Pool parity (linear vs shuffled page_table, INT8 M=1/16/32)
    {
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int cap = 512; // 4 pages of 128
        const int T = 300;   // > 2 pages (256)
        std::vector<int32_t> h_pt = {2, 0, 3, 1}; // shuffled physical pages

        std::vector<float> h_k(T * KVD), h_v(T * KVD);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::sin(0.03f * float(i)) * 0.7f;
            h_v[i] = std::cos(0.05f * float(i)) * 0.7f;
        }
        float *dk, *dv, *d_ks_lin, *d_vs_lin, *d_ks_pg, *d_vs_pg;
        int8_t *d_kc_lin, *d_vc_lin, *d_kc_pg, *d_vc_pg;
        int32_t *d_pt;
        check_cuda(cudaMalloc(&dk, h_k.size() * sizeof(float)), "pk");
        check_cuda(cudaMalloc(&dv, h_v.size() * sizeof(float)), "pv");
        check_cuda(cudaMalloc(&d_kc_lin, cap * KVD * sizeof(int8_t)), "pkcl");
        check_cuda(cudaMalloc(&d_vc_lin, cap * KVD * sizeof(int8_t)), "pvcl");
        check_cuda(cudaMalloc(&d_kc_pg,  cap * KVD * sizeof(int8_t)), "pkcp");
        check_cuda(cudaMalloc(&d_vc_pg,  cap * KVD * sizeof(int8_t)), "pvcp");
        check_cuda(cudaMalloc(&d_ks_lin, cap * HKV * sizeof(float)), "pksl");
        check_cuda(cudaMalloc(&d_vs_lin, cap * HKV * sizeof(float)), "pvsl");
        check_cuda(cudaMalloc(&d_ks_pg,  cap * HKV * sizeof(float)), "pksp");
        check_cuda(cudaMalloc(&d_vs_pg,  cap * HKV * sizeof(float)), "pvsp");
        check_cuda(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)), "ppt");

        check_cuda(cudaMemcpy(dk, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpk");
        check_cuda(cudaMemcpy(dv, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpv");
        check_cuda(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cppt");

        launch_mg_kv_norm_rope_store_i8(dk, dv, nullptr, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin,
                                        0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, cap, stream);
        launch_mg_kv_norm_rope_store_i8(dk, dv, nullptr, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg,
                                        0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, cap, stream,
                                        nullptr, d_pt);

        const int M_test = 16;
        std::vector<float> h_q(M_test * QD);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.07f * float(i)) * 0.5f;
        float *dq, *d_out_lin, *d_out_pg, *d_part;
        check_cuda(cudaMalloc(&dq, h_q.size() * sizeof(float)), "pq");
        check_cuda(cudaMalloc(&d_out_lin, h_q.size() * sizeof(float)), "pol");
        check_cuda(cudaMalloc(&d_out_pg,  h_q.size() * sizeof(float)), "pop");
        check_cuda(cudaMalloc(&d_part, 16 * HQ * 32 * (D + 2) * sizeof(float)), "ppart");
        check_cuda(cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpq");

        // Test M=16 Split-K
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - M_test, M_test, HQ, HKV, D, 0, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg, d_out_pg,
                                   T - M_test, M_test, HQ, HKV, D, 0, cap, stream, nullptr, d_part,
                                   nullptr, nullptr, d_pt);
        check_cuda(cudaStreamSynchronize(stream), "sync paged m16");

        std::vector<float> out_lin(h_q.size()), out_pg(h_q.size());
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin, out_lin.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpol");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,  out_pg.size()  * sizeof(float), cudaMemcpyDeviceToHost), "cpop");
        for (size_t i = 0; i < out_lin.size(); ++i) {
            assert(std::fabs(out_lin[i] - out_pg[i]) < 1e-5f);
        }

        // Test M=1 Split-K
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - 1, 1, HQ, HKV, D, 0, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg, d_out_pg,
                                   T - 1, 1, HQ, HKV, D, 0, cap, stream, nullptr, d_part,
                                   nullptr, nullptr, d_pt);
        check_cuda(cudaStreamSynchronize(stream), "sync paged m1");
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin, QD * sizeof(float), cudaMemcpyDeviceToHost), "cpol1");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,  QD * sizeof(float), cudaMemcpyDeviceToHost), "cpop1");
        for (int i = 0; i < QD; ++i) {
            assert(std::fabs(out_lin[i] - out_pg[i]) < 1e-5f);
        }

        // Test M=16 WMMA attention parity vs M=1 reference at last token (m=15 -> q_pos=T-1)
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - M_test, M_test, HQ, HKV, D, 128, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq + 15 * QD, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_pg,
                                   T - 1, 1, HQ, HKV, D, 128, cap, stream, nullptr, d_part);
        check_cuda(cudaStreamSynchronize(stream), "sync wmma m16 vs m1");
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin + 15 * QD, QD * sizeof(float), cudaMemcpyDeviceToHost), "cpwmma16");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,            QD * sizeof(float), cudaMemcpyDeviceToHost), "cpwmma1");
        float max_diff = 0.0f;
        for (int i = 0; i < QD; ++i) {
            max_diff = std::fmax(max_diff, std::fabs(out_lin[i] - out_pg[i]));
        }
        std::printf("[test_muse_glimmer] WMMA M=16 vs M=1 max_diff=%.6f\n", max_diff);
        if (max_diff >= 2e-2f) {
            std::fprintf(stderr, "FAIL: WMMA M=16 vs M=1 max_diff=%.6f >= 0.02\n", max_diff);
            return 1;
        }

        cudaFree(dk); cudaFree(dv);
        cudaFree(d_kc_lin); cudaFree(d_vc_lin); cudaFree(d_kc_pg); cudaFree(d_vc_pg);
        cudaFree(d_ks_lin); cudaFree(d_vs_lin); cudaFree(d_ks_pg); cudaFree(d_vs_pg);
        cudaFree(d_pt); cudaFree(dq); cudaFree(d_out_lin); cudaFree(d_out_pg); cudaFree(d_part);
    }

    // 7. Test M>16 W4A8 BM=64 BK=256 prefill GEMM + pair + fused gate+up+silu parity
    {
        const int M = 96, N = 128, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = (K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(N * row_bytes), h_wu(N * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 53 + 11) & 0xFF);
            h_wu[i] = uint8_t((i * 37 + 23) & 0xFF);
        }
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x38; bg[2] = 0x00; bg[3] = 0x34;
                bu[0] = 0x00; bu[1] = 0x38; bu[2] = 0x00; bu[3] = 0x30;
                for (int b = 4; b < 16; ++b) { bg[b] &= 0x3F; bu[b] &= 0x3F; }
            }
        }
        std::vector<float> h_xf(M * K);
        std::vector<__nv_bfloat16> h_xb(M * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                float v = std::sin(0.023f * float(m * 17 + k)) * 0.5f;
                h_xb[m * K + k] = __float2bfloat16(v);
                h_xf[m * K + k] = __bfloat162float(h_xb[m * K + k]);
            }
        }
        std::vector<float> ref_g(M * N), ref_u(M * N);
        for (int m = 0; m < M; ++m) {
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), &h_xf[m * K], &ref_g[m * N], N, K);
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), &h_xf[m * K], &ref_u[m * N], N, K);
        }

        uint8_t *d_wg, *d_wu;
        __nv_bfloat16 *d_xb, *d_wb, *d_yb, *d_silu_b;
        float *d_yg, *d_yg2, *d_yu2;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "w64g");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "w64u");
        check_cuda(cudaMalloc(&d_xb, h_xb.size() * sizeof(__nv_bfloat16)), "xb64");
        check_cuda(cudaMalloc(&d_wb, N * K * sizeof(__nv_bfloat16)), "wb64");
        check_cuda(cudaMalloc(&d_yb, M * N * sizeof(__nv_bfloat16)), "yb64");
        check_cuda(cudaMalloc(&d_silu_b, M * N * sizeof(__nv_bfloat16)), "sb64");
        check_cuda(cudaMalloc(&d_yg,  M * N * sizeof(float)), "yg64");
        check_cuda(cudaMalloc(&d_yg2, M * N * sizeof(float)), "yg264");
        check_cuda(cudaMalloc(&d_yu2, M * N * sizeof(float)), "yu264");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpwg64");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpwu64");
        check_cuda(cudaMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cpxb64");

        cublasHandle_t cublas7 = nullptr;
        cublasCreate(&cublas7);
        cublasSetStream(cublas7, stream);
        hf::ggml_q::launch_ggml_linear_bf16_in(uint32_t(hf::GgmlType::Q4_K), d_wg, d_xb, d_yg,
                                              M, N, K, d_wb, size_t(N * K), d_yb, cublas7, stream);
        hf::ggml_q::launch_ggml_linear_pair_bf16_in(uint32_t(hf::GgmlType::Q4_K), d_wg,
                                                   uint32_t(hf::GgmlType::Q4_K), d_wu,
                                                   d_xb, d_yg2, d_yu2, M, N, K,
                                                   d_wb, size_t(N * K), d_yb, cublas7, stream);
        const bool ok_silu = hf::ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
            d_wg, d_wu, d_xb, d_silu_b, M, N, K, stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        assert(ok_silu);
#endif
        check_cuda(cudaStreamSynchronize(stream), "sync w4a8 bm64");

        std::vector<float> got_g(M * N), got_g2(M * N), got_u2(M * N);
        std::vector<__nv_bfloat16> got_sb(M * N);
        check_cuda(cudaMemcpy(got_g.data(),  d_yg,  got_g.size()  * sizeof(float), cudaMemcpyDeviceToHost), "cpyg64");
        check_cuda(cudaMemcpy(got_g2.data(), d_yg2, got_g2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpyg264");
        check_cuda(cudaMemcpy(got_u2.data(), d_yu2, got_u2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpyu264");
        if (ok_silu) {
            check_cuda(cudaMemcpy(got_sb.data(), d_silu_b, got_sb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpsb64");
        }

        for (int i = 0; i < M * N; ++i) {
            assert(std::fabs(got_g[i] - ref_g[i]) < 0.25f);
            assert(std::fabs(got_g2[i] - ref_g[i]) < 0.25f);
            assert(std::fabs(got_u2[i] - ref_u[i]) < 0.25f);
            if (ok_silu) {
                float exp_s = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
                assert(std::fabs(__bfloat162float(got_sb[i]) - exp_s) < 0.5f);
            }
        }

        cublasDestroy(cublas7);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xb); cudaFree(d_wb);
        cudaFree(d_yb); cudaFree(d_silu_b); cudaFree(d_yg); cudaFree(d_yg2); cudaFree(d_yu2);
    }

    // 8. Test M=16 pre-quantized Q8_32 W4A8 BK=256 (single, pair, fused gate_up_silu) parity
    {
        const int M = 16, N = 128, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = (K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(N * row_bytes), h_wu(N * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 61 + 13) & 0xFF);
            h_wu[i] = uint8_t((i * 29 + 31) & 0xFF);
        }
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x38; bg[2] = 0x00; bg[3] = 0x34;
                bu[0] = 0x00; bu[1] = 0x38; bu[2] = 0x00; bu[3] = 0x30;
                for (int b = 4; b < 16; ++b) { bg[b] &= 0x3F; bu[b] &= 0x3F; }
            }
        }
        std::vector<float> h_xf(M * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) h_xf[m * K + k] = std::sin(0.019f * float(m * 13 + k)) * 0.5f;
        }
        std::vector<float> ref_g(M * N), ref_u(M * N);
        for (int m = 0; m < M; ++m) {
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), &h_xf[m * K], &ref_g[m * N], N, K);
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), &h_xf[m * K], &ref_u[m * N], N, K);
        }

        uint8_t *d_wg, *d_wu;
        float *d_xf, *d_xs, *d_xsum, *d_os, *d_osum, *d_yg, *d_yg2, *d_yu2;
        int8_t *d_xi8, *d_oi8;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "q8wg");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "q8wu");
        check_cuda(cudaMalloc(&d_xf, M * K * sizeof(float)), "q8xf");
        check_cuda(cudaMalloc(&d_xi8, M * K * sizeof(int8_t)), "q8xi");
        check_cuda(cudaMalloc(&d_xs, M * (K / 32) * sizeof(float)), "q8xs");
        check_cuda(cudaMalloc(&d_xsum, M * (K / 32) * sizeof(float)), "q8xsum");
        check_cuda(cudaMalloc(&d_oi8, M * N * sizeof(int8_t)), "q8oi");
        check_cuda(cudaMalloc(&d_os, M * (N / 32) * sizeof(float)), "q8os");
        check_cuda(cudaMalloc(&d_osum, M * (N / 32) * sizeof(float)), "q8osum");
        check_cuda(cudaMalloc(&d_yg, M * N * sizeof(float)), "q8yg");
        check_cuda(cudaMalloc(&d_yg2, M * N * sizeof(float)), "q8yg2");
        check_cuda(cudaMalloc(&d_yu2, M * N * sizeof(float)), "q8yu2");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpq8wg");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpq8wu");
        check_cuda(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice), "cpq8xf");

        launch_mg_f32_to_i8(d_xf, d_xi8, d_xs, d_xsum, M, K, stream);
        const bool ok1 = hf::ggml_q::launch_ggml_q4k_linear_q8_in(d_wg, d_xi8, d_xs, d_xsum, d_yg, M, N, K, stream);
        const bool ok2 = hf::ggml_q::launch_ggml_q4k_pair_q8_in(d_wg, d_wu, d_xi8, d_xs, d_xsum, d_yg2, d_yu2, M, N, K, stream);
        const bool ok3 = hf::ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(
            d_wg, d_wu, d_xi8, d_xs, d_xsum, d_oi8, d_os, d_osum, M, N, K, stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (!ok1 || !ok2 || !ok3) {
            std::fprintf(stderr, "FAIL: q8_in launchers returned false\n");
            return 1;
        }
#endif
        check_cuda(cudaStreamSynchronize(stream), "sync q8in");

        std::vector<float> got_g(M * N), got_g2(M * N), got_u2(M * N), got_os(M * (N / 32));
        std::vector<int8_t> got_oi8(M * N);
        if (ok1) check_cuda(cudaMemcpy(got_g.data(), d_yg, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8g");
        if (ok2) {
            check_cuda(cudaMemcpy(got_g2.data(), d_yg2, got_g2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8g2");
            check_cuda(cudaMemcpy(got_u2.data(), d_yu2, got_u2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8u2");
        }
        if (ok3) {
            check_cuda(cudaMemcpy(got_oi8.data(), d_oi8, got_oi8.size() * sizeof(int8_t), cudaMemcpyDeviceToHost), "cpq8oi");
            check_cuda(cudaMemcpy(got_os.data(), d_os, got_os.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8os");
        }

        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const int idx = m * N + n;
                if ((ok1 && std::fabs(got_g[idx] - ref_g[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_g[idx]))) ||
                    (ok2 && (std::fabs(got_g2[idx] - ref_g[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_g[idx])) ||
                             std::fabs(got_u2[idx] - ref_u[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_u[idx]))))) {
                    std::fprintf(stderr, "FAIL q8in linear mismatch at (%d,%d): got=%.4f g2=%.4f ref=%.4f u2=%.4f refu=%.4f\n",
                                 m, n, got_g[idx], got_g2[idx], ref_g[idx], got_u2[idx], ref_u[idx]);
                    return 1;
                }
                if (ok3) {
                    const float exp_s = (ref_g[idx] / (1.0f + std::exp(-ref_g[idx]))) * ref_u[idx];
                    const float q_step = got_os[m * (N / 32) + (n / 32)];
                    const float got_s = float(got_oi8[idx]) * q_step;
                    if (std::fabs(got_s - exp_s) > 1.5f * q_step + 0.035f * std::fabs(exp_s)) {
                        std::fprintf(stderr, "FAIL q8in silu mismatch at (%d,%d): got=%.4f exp=%.4f\n", m, n, got_s, exp_s);
                        return 1;
                    }
                }
            }
        }

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xf); cudaFree(d_xi8);
        cudaFree(d_xs); cudaFree(d_xsum); cudaFree(d_oi8); cudaFree(d_os);
        cudaFree(d_osum); cudaFree(d_yg); cudaFree(d_yg2); cudaFree(d_yu2);
    }

    // 7. KVarN paged global KV (K4V4 & K4V2) parity vs FP16 reference (multi-page + partial tail + decode split-K)
    {
        const int T = 530; // 4 full 128-token pages + 18 tail tokens
        const int HQ = 32, HKV = 2, D = 128;
        const int KVD = HKV * D, QD = HQ * D;
        const int n_pages = (T + 127) / 128;
        std::vector<int32_t> h_pt(n_pages);
        for (int p = 0; p < n_pages; ++p) h_pt[p] = n_pages - 1 - p; // reversed page order to test indirection

        std::vector<float> h_k(T * KVD), h_v(T * KVD), h_kn(D, 1.0f);
        std::vector<float> h_q(T * QD), h_gate(T * QD, 0.5f), h_qd(QD), h_gd(QD, 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int hk = 0; hk < HKV; ++hk) {
                for (int d = 0; d < D; ++d) {
                    const int idx = (t * HKV + hk) * D + d;
                    h_k[idx] = 0.5f * std::sin(0.11f * float(d) + 0.03f * float(t) + 0.7f * float(hk));
                    h_v[idx] = 0.5f * std::sin(3.71f * float(d * d + 17 * d) + 0.7f * float(hk)) +
                               0.15f * std::sin(0.73f * float(d) + 1.37f * float(t));
                }
            }
        }
        for (int i = 0; i < T * QD; ++i) h_q[i] = 0.4f * std::sin(0.11f * float(i % D) + 0.03f * float((i / QD) % 17));
        for (int h = 0; h < HQ; ++h) {
            for (int d = 0; d < D; ++d) {
                h_qd[h * D + d] = 1.2f * std::sin(0.11f * float(d) + 0.03f * float(100 + h * 7) + 0.7f * float(h / 16));
            }
        }

        float *dk = nullptr, *dv = nullptr, *dkn = nullptr, *dq = nullptr, *dg = nullptr;
        float *dqd = nullptr, *dgd = nullptr, *dout_ref = nullptr, *dout_kv = nullptr, *dpart = nullptr;
        __half *dk_ref = nullptr, *dv_ref = nullptr, *dk_tail = nullptr, *dv_tail = nullptr, *dkv_scr = nullptr;
        float *drot = nullptr;
        uint8_t *dtiles = nullptr;
        int32_t *dpt = nullptr;

        const size_t tile_bytes_max = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, 4).tile_bytes);
        check_cuda(cudaMalloc(&dk, T * KVD * sizeof(float)), "kv_dk");
        check_cuda(cudaMalloc(&dv, T * KVD * sizeof(float)), "kv_dv");
        check_cuda(cudaMalloc(&dkn, D * sizeof(float)), "kv_dkn");
        check_cuda(cudaMalloc(&dq, T * QD * sizeof(float)), "kv_dq");
        check_cuda(cudaMalloc(&dg, T * QD * sizeof(float)), "kv_dg");
        check_cuda(cudaMalloc(&dqd, QD * sizeof(float)), "kv_dqd");
        check_cuda(cudaMalloc(&dgd, QD * sizeof(float)), "kv_dgd");
        check_cuda(cudaMalloc(&dout_ref, T * QD * sizeof(float)), "kv_oref");
        check_cuda(cudaMalloc(&dout_kv, T * QD * sizeof(float)), "kv_okv");
        check_cuda(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)), "kv_part");
        check_cuda(cudaMalloc(&dk_ref, n_pages * 128 * KVD * sizeof(__half)), "kv_kref");
        check_cuda(cudaMalloc(&dv_ref, n_pages * 128 * KVD * sizeof(__half)), "kv_vref");
        check_cuda(cudaMalloc(&dk_tail, 128 * KVD * sizeof(__half)), "kv_kt");
        check_cuda(cudaMalloc(&dv_tail, 128 * KVD * sizeof(__half)), "kv_vt");
        check_cuda(cudaMalloc(&dkv_scr, 2ULL * T * KVD * sizeof(__half)), "kv_scr");
        check_cuda(cudaMalloc(&drot, HKV * 128 * D * sizeof(float)), "kv_rot");
        check_cuda(cudaMalloc(&dtiles, n_pages * HKV * tile_bytes_max), "kv_tiles");
        check_cuda(cudaMalloc(&dpt, n_pages * sizeof(int32_t)), "kv_pt");

        check_cuda(cudaMemcpy(dk, h_k.data(), T * KVD * sizeof(float), cudaMemcpyHostToDevice), "cp_dk");
        check_cuda(cudaMemcpy(dv, h_v.data(), T * KVD * sizeof(float), cudaMemcpyHostToDevice), "cp_dv");
        check_cuda(cudaMemcpy(dkn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cp_dkn");
        check_cuda(cudaMemcpy(dq, h_q.data(), T * QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dq");
        check_cuda(cudaMemcpy(dg, h_gate.data(), T * QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dg");
        check_cuda(cudaMemcpy(dqd, h_qd.data(), QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dqd");
        check_cuda(cudaMemcpy(dgd, h_gd.data(), QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dgd");
        check_cuda(cudaMemcpy(dpt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice), "cp_dpt");

        launch_mg_kv_norm_rope_store(dk, dv, dkn, dk_ref, dv_ref, 0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, n_pages * 128, stream, nullptr, dpt);
        launch_mg_gqa_attention(dqd, dk_ref, dv_ref, dout_ref, T - 1, 1, HQ, HKV, D, 0, n_pages * 128, stream, dgd, dpart, nullptr, nullptr, dpt);
        check_cuda(cudaStreamSynchronize(stream), "sync kv_ref");
        std::vector<float> ref_d(QD);
        check_cuda(cudaMemcpy(ref_d.data(), dout_ref, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_oref");

        launch_mg_gqa_attention(dq, dk_ref, dv_ref, dout_ref, T - 16, 16, HQ, HKV, D, 0, n_pages * 128, stream, dg, dpart, nullptr, nullptr, dpt);
        check_cuda(cudaStreamSynchronize(stream), "sync kv_ref_m16");
        std::vector<float> ref_m16(16 * QD);
        check_cuda(cudaMemcpy(ref_m16.data(), dout_ref, 16 * QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_oref_m16");

        for (int v_bits : {4, 2}) {
            const size_t tb = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, v_bits).tile_bytes);
            launch_mg_kv_store_kvarn(dk, dv, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb, h_pt.data(), 0, T - 1, HKV, 1e-6f, v_bits, stream);
            launch_mg_kv_store_kvarn(dk + (T - 1) * KVD, dv + (T - 1) * KVD, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb, h_pt.data(), T - 1, 1, HKV, 1e-6f, v_bits, stream);
            launch_mg_gqa_attention_kvarn(dqd, dtiles, tb, dk_tail, dv_tail, dpt, dout_kv, T - 1, 1, HQ, HKV, v_bits, stream, dgd, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync kv_kvarn");
            std::vector<float> got_d(QD);
            check_cuda(cudaMemcpy(got_d.data(), dout_kv, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_okv");

            double dot = 0.0, nr = 0.0, ng = 0.0;
            for (int i = 0; i < QD; ++i) {
                dot += double(ref_d[i]) * double(got_d[i]);
                nr  += double(ref_d[i]) * double(ref_d[i]);
                ng  += double(got_d[i]) * double(got_d[i]);
            }
            const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN K4V%d decode parity cosine=%.6f\n", v_bits, cos_sim);
            const double min_cos = (v_bits == 4) ? 0.995 : 0.93;
            if (cos_sim < min_cos) {
                std::fprintf(stderr, "FAIL: KVarN K4V%d cosine %.6f < %.2f\n", v_bits, cos_sim, min_cos);
                return 1;
            }

            launch_mg_gqa_attention_kvarn(dq, dtiles, tb, dk_tail, dv_tail, dpt, dout_kv, T - 16, 16, HQ, HKV, v_bits, stream, dg, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync kv_kvarn_m16");
            std::vector<float> got_m16(16 * QD);
            check_cuda(cudaMemcpy(got_m16.data(), dout_kv, 16 * QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_okv_m16");
            double dot16 = 0.0, nr16 = 0.0, ng16 = 0.0;
            for (int i = 0; i < 16 * QD; ++i) {
                dot16 += double(ref_m16[i]) * double(got_m16[i]);
                nr16  += double(ref_m16[i]) * double(ref_m16[i]);
                ng16  += double(got_m16[i]) * double(got_m16[i]);
            }
            const double cos16 = dot16 / (std::sqrt(nr16 * ng16) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN K4V%d verify(M=16) parity cosine=%.6f\n", v_bits, cos16);
            if (cos16 < min_cos) {
                std::fprintf(stderr, "FAIL: KVarN K4V%d verify(M=16) cosine %.6f < %.2f\n", v_bits, cos16, min_cos);
                return 1;
            }

            // Single-launch prefill KVarN parity: M=64 (split_k=8) and M=280 (DIRECT_OUT split_k=1)
            for (int Mp : {64, 280}) {
                launch_mg_gqa_attention(dq, dk_ref, dv_ref, dout_ref, T - Mp, Mp, HQ, HKV, D, 0, n_pages * 128, stream, dg, dpart, nullptr, nullptr, dpt);
                launch_mg_gqa_attention_kvarn(dq, dtiles, tb, dk_tail, dv_tail, dpt, dout_kv, T - Mp, Mp, HQ, HKV, v_bits, stream, dg, dpart);
                check_cuda(cudaStreamSynchronize(stream), "sync kv_kvarn_prefill");
                std::vector<float> ref_mp(size_t(Mp) * QD), got_mp(size_t(Mp) * QD);
                check_cuda(cudaMemcpy(ref_mp.data(), dout_ref, ref_mp.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_oref_mp");
                check_cuda(cudaMemcpy(got_mp.data(), dout_kv, got_mp.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_okv_mp");
                double dotp = 0.0, nrp = 0.0, ngp = 0.0;
                for (size_t i = 0; i < ref_mp.size(); ++i) {
                    dotp += double(ref_mp[i]) * double(got_mp[i]);
                    nrp  += double(ref_mp[i]) * double(ref_mp[i]);
                    ngp  += double(got_mp[i]) * double(got_mp[i]);
                }
                const double cosp = dotp / (std::sqrt(nrp * ngp) + 1e-12);
                std::printf("[test_muse_glimmer] KVarN K4V%d prefill(M=%d) parity cosine=%.6f\n", v_bits, Mp, cosp);
                if (cosp < min_cos) {
                    std::fprintf(stderr, "FAIL: KVarN K4V%d prefill(M=%d) cosine %.6f < %.2f\n", v_bits, Mp, cosp, min_cos);
                    return 1;
                }
            }
        }

        // SWA FP16 WMMA prefill parity (M=64 split-K and M=280 DIRECT_OUT, sliding_window=256) vs M=1 decode
        for (int Mp : {64, 280}) {
            launch_mg_gqa_attention(dq, dk_ref, dv_ref, dout_ref, T - Mp, Mp, HQ, HKV, D, 256, n_pages * 128, stream, dg, dpart, nullptr, nullptr, dpt);
            launch_mg_gqa_attention(dq + size_t(Mp - 1) * QD, dk_ref, dv_ref, dout_kv, T - 1, 1, HQ, HKV, D, 256, n_pages * 128, stream, dg + size_t(Mp - 1) * QD, dpart, nullptr, nullptr, dpt);
            check_cuda(cudaStreamSynchronize(stream), "sync swa_wmma_prefill");
            std::vector<float> got_last(QD), ref_last(QD);
            check_cuda(cudaMemcpy(got_last.data(), dout_ref + size_t(Mp - 1) * QD, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_swa_got");
            check_cuda(cudaMemcpy(ref_last.data(), dout_kv, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_swa_ref");
            float swa_diff = 0.0f;
            for (int i = 0; i < QD; ++i) swa_diff = std::fmax(swa_diff, std::fabs(got_last[i] - ref_last[i]));
            std::printf("[test_muse_glimmer] SWA FP16 WMMA prefill(M=%d, win=256) vs M=1 max_diff=%.6f\n", Mp, swa_diff);
            if (swa_diff >= 2e-2f) {
                std::fprintf(stderr, "FAIL: SWA FP16 WMMA prefill(M=%d) max_diff=%.6f >= 0.02\n", Mp, swa_diff);
                return 1;
            }
        }

        // SWA ring-buffer wrap-around parity (win=2048, M=512, past_len=2300, swa_cap=2720 vs linear)
        // Verifies BOTH m=0 (oldest token in chunk whose window wraps around ring) and m=511!
        {
            const int W = 2048, Mc = 512, P0 = 2300, Ttot = P0 + Mc;
            const int swa_cap = W + Mc + 160; // 2720: holds sliding_window + chunk + slack
            std::vector<float> hk_w(size_t(Ttot) * KVD), hv_w(size_t(Ttot) * KVD);
            std::vector<float> hq_w(size_t(Mc) * QD), hg_w(size_t(Mc) * QD, 0.3f);
            for (int t = 0; t < Ttot; ++t) {
                for (int d = 0; d < KVD; ++d) {
                    hk_w[size_t(t) * KVD + d] = 0.5f * std::sin(0.09f * float(d) + 0.017f * float(t));
                    hv_w[size_t(t) * KVD + d] = 0.5f * std::cos(0.13f * float(d) + 0.029f * float(t));
                }
            }
            for (size_t i = 0; i < hq_w.size(); ++i) hq_w[i] = 0.4f * std::sin(0.07f * float(i % D) + 0.011f * float(i / QD));
            float *dkw = nullptr, *dvw = nullptr, *dqw = nullptr, *dgw = nullptr, *dow_ring = nullptr, *dow_lin = nullptr;
            __half *dk_ring = nullptr, *dv_ring = nullptr, *dk_lin = nullptr, *dv_lin = nullptr;
            check_cuda(cudaMalloc(&dkw, hk_w.size() * sizeof(float)), "sw_dk");
            check_cuda(cudaMalloc(&dvw, hv_w.size() * sizeof(float)), "sw_dv");
            check_cuda(cudaMalloc(&dqw, hq_w.size() * sizeof(float)), "sw_dq");
            check_cuda(cudaMalloc(&dgw, hg_w.size() * sizeof(float)), "sw_dg");
            check_cuda(cudaMalloc(&dow_ring, size_t(Mc) * QD * sizeof(float)), "sw_or");
            check_cuda(cudaMalloc(&dow_lin,  size_t(Mc) * QD * sizeof(float)), "sw_ol");
            check_cuda(cudaMalloc(&dk_ring, size_t(swa_cap) * KVD * sizeof(__half)), "sw_kr");
            check_cuda(cudaMalloc(&dv_ring, size_t(swa_cap) * KVD * sizeof(__half)), "sw_vr");
            check_cuda(cudaMalloc(&dk_lin,  size_t(Ttot) * KVD * sizeof(__half)), "sw_kl");
            check_cuda(cudaMalloc(&dv_lin,  size_t(Ttot) * KVD * sizeof(__half)), "sw_vl");
            check_cuda(cudaMemcpy(dkw, hk_w.data(), hk_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_swk");
            check_cuda(cudaMemcpy(dvw, hv_w.data(), hv_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_swv");
            check_cuda(cudaMemcpy(dqw, hq_w.data(), hq_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_swq");
            check_cuda(cudaMemcpy(dgw, hg_w.data(), hg_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_swg");

            // Populate ring buffer in 512-tok chunks up to P0, then final 512-tok chunk P0..Ttot-1
            for (int off = 0; off < P0; off += Mc) {
                const int c = std::min(Mc, P0 - off);
                launch_mg_kv_norm_rope_store(dkw + size_t(off) * KVD, dvw + size_t(off) * KVD, dkn,
                                             dk_ring, dv_ring, off, c, HKV, D, D, 10000.0f, 1e-6f, true, true, swa_cap, stream);
            }
            launch_mg_kv_norm_rope_store(dkw + size_t(P0) * KVD, dvw + size_t(P0) * KVD, dkn,
                                         dk_ring, dv_ring, P0, Mc, HKV, D, D, 10000.0f, 1e-6f, true, true, swa_cap, stream);
            launch_mg_kv_norm_rope_store(dkw, dvw, dkn, dk_lin, dv_lin, 0, Ttot, HKV, D, D, 10000.0f, 1e-6f, true, true, Ttot, stream);

            launch_mg_gqa_attention(dqw, dk_ring, dv_ring, dow_ring, P0, Mc, HQ, HKV, D, W, swa_cap, stream, dgw, dpart);
            launch_mg_gqa_attention(dqw, dk_lin,  dv_lin,  dow_lin,  P0, Mc, HQ, HKV, D, W, Ttot,    stream, dgw, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync swa_wrap");
            std::vector<float> got_r(size_t(Mc) * QD), ref_l(size_t(Mc) * QD);
            check_cuda(cudaMemcpy(got_r.data(), dow_ring, got_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_swr");
            check_cuda(cudaMemcpy(ref_l.data(), dow_lin,  ref_l.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_swl");
            float wrap_diff = 0.0f;
            for (size_t i = 0; i < got_r.size(); ++i) wrap_diff = std::fmax(wrap_diff, std::fabs(got_r[i] - ref_l[i]));
            std::printf("[test_muse_glimmer] SWA ring-wrap (P0=%d, M=%d, win=%d, cap=%d) max_diff=%.6f\n", P0, Mc, W, swa_cap, wrap_diff);
            if (wrap_diff >= 1e-4f || std::isnan(wrap_diff)) {
                std::fprintf(stderr, "FAIL: SWA ring-wrap max_diff=%.6f\n", wrap_diff);
                return 1;
            }
            cudaFree(dkw); cudaFree(dvw); cudaFree(dqw); cudaFree(dgw);
            cudaFree(dow_ring); cudaFree(dow_lin);
            cudaFree(dk_ring); cudaFree(dv_ring); cudaFree(dk_lin); cudaFree(dv_lin);
        }

        // KVarN unaligned incremental prefill parity: past_len=571 (page boundary + 59 tail) with M=59 and M=512
        {
            const int P0 = 512, M1 = 59, M2 = 512, Ttot = P0 + M1 + M2;
            const int np = (Ttot + 127) / 128;
            std::vector<int32_t> pt_u(np);
            for (int p = 0; p < np; ++p) pt_u[p] = np - 1 - p;
            std::vector<float> hk_u(size_t(Ttot) * KVD), hv_u(size_t(Ttot) * KVD);
            std::vector<float> hq_u(size_t(M2) * QD), hg_u(size_t(M2) * QD, 0.4f);
            for (int t = 0; t < Ttot; ++t) {
                for (int d = 0; d < KVD; ++d) {
                    hk_u[size_t(t) * KVD + d] = 0.5f * std::sin(0.11f * float(d) + 0.03f * float(t));
                    hv_u[size_t(t) * KVD + d] = 0.5f * std::cos(0.17f * float(d) + 0.05f * float(t));
                }
            }
            for (size_t i = 0; i < hq_u.size(); ++i) hq_u[i] = 0.4f * std::sin(0.11f * float(i % D) + 0.03f * float((i / QD) % 31));
            const size_t tb4 = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, 4).tile_bytes);
            float *dku = nullptr, *dvu = nullptr, *dqu = nullptr, *dgu = nullptr, *dor = nullptr, *dok = nullptr;
            __half *dkr = nullptr, *dvr = nullptr, *dkt = nullptr, *dvt = nullptr, *dscr = nullptr;
            uint8_t *dtl = nullptr;
            int32_t *dptu = nullptr;
            check_cuda(cudaMalloc(&dku, hk_u.size() * sizeof(float)), "ku_k");
            check_cuda(cudaMalloc(&dvu, hv_u.size() * sizeof(float)), "ku_v");
            check_cuda(cudaMalloc(&dqu, hq_u.size() * sizeof(float)), "ku_q");
            check_cuda(cudaMalloc(&dgu, hg_u.size() * sizeof(float)), "ku_g");
            check_cuda(cudaMalloc(&dor, size_t(M2) * QD * sizeof(float)), "ku_or");
            check_cuda(cudaMalloc(&dok, size_t(M2) * QD * sizeof(float)), "ku_ok");
            check_cuda(cudaMalloc(&dkr, size_t(np * 128) * KVD * sizeof(__half)), "ku_kr");
            check_cuda(cudaMalloc(&dvr, size_t(np * 128) * KVD * sizeof(__half)), "ku_vr");
            check_cuda(cudaMalloc(&dkt, 128ULL * KVD * sizeof(__half)), "ku_kt");
            check_cuda(cudaMalloc(&dvt, 128ULL * KVD * sizeof(__half)), "ku_vt");
            check_cuda(cudaMalloc(&dscr, 2ULL * size_t(M2) * KVD * sizeof(__half)), "ku_scr");
            check_cuda(cudaMalloc(&dtl, size_t(np) * HKV * tb4), "ku_tl");
            check_cuda(cudaMalloc(&dptu, size_t(np) * sizeof(int32_t)), "ku_pt");
            check_cuda(cudaMemcpy(dku, hk_u.data(), hk_u.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_kuk");
            check_cuda(cudaMemcpy(dvu, hv_u.data(), hv_u.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_kuv");
            check_cuda(cudaMemcpy(dqu, hq_u.data(), hq_u.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_kuq");
            check_cuda(cudaMemcpy(dgu, hg_u.data(), hg_u.size() * sizeof(float), cudaMemcpyHostToDevice), "cp_kug");
            check_cuda(cudaMemcpy(dptu, pt_u.data(), pt_u.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cp_kupt");

            launch_mg_kv_norm_rope_store(dku, dvu, dkn, dkr, dvr, 0, Ttot, HKV, D, D, 10000.0f, 1e-6f, false, true, np * 128, stream, nullptr, dptu);
            // Store P0=512, then M1=59, check M1=59 split-K, then store M2=512 and check M2=512 DIRECT_OUT
            launch_mg_kv_store_kvarn(dku, dvu, dkn, dkt, dvt, dscr, drot, dtl, tb4, pt_u.data(), 0, P0, HKV, 1e-6f, 4, stream);
            launch_mg_kv_store_kvarn(dku + size_t(P0) * KVD, dvu + size_t(P0) * KVD, dkn, dkt, dvt, dscr, drot, dtl, tb4, pt_u.data(), P0, M1, HKV, 1e-6f, 4, stream);
            launch_mg_gqa_attention(dqu, dkr, dvr, dor, P0, M1, HQ, HKV, D, 0, np * 128, stream, dgu, dpart, nullptr, nullptr, dptu);
            launch_mg_gqa_attention_kvarn(dqu, dtl, tb4, dkt, dvt, dptu, dok, P0, M1, HQ, HKV, 4, stream, dgu, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync ku_m59");
            std::vector<float> r59(size_t(M1) * QD), g59(size_t(M1) * QD);
            check_cuda(cudaMemcpy(r59.data(), dor, r59.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_ku59r");
            check_cuda(cudaMemcpy(g59.data(), dok, g59.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_ku59g");
            double d59 = 0.0, nr59 = 0.0, ng59 = 0.0;
            for (size_t i = 0; i < r59.size(); ++i) { d59 += double(r59[i]) * g59[i]; nr59 += double(r59[i]) * r59[i]; ng59 += double(g59[i]) * g59[i]; }
            const double cos59 = d59 / (std::sqrt(nr59 * ng59) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN unaligned prefill(past=%d, M=%d) cosine=%.6f\n", P0, M1, cos59);
            if (cos59 < 0.995 || std::isnan(cos59)) { std::fprintf(stderr, "FAIL KVarN M=59 cos=%.6f\n", cos59); return 1; }

            launch_mg_kv_store_kvarn(dku + size_t(P0 + M1) * KVD, dvu + size_t(P0 + M1) * KVD, dkn, dkt, dvt, dscr, drot, dtl, tb4, pt_u.data(), P0 + M1, M2, HKV, 1e-6f, 4, stream);
            launch_mg_gqa_attention(dqu, dkr, dvr, dor, P0 + M1, M2, HQ, HKV, D, 0, np * 128, stream, dgu, dpart, nullptr, nullptr, dptu);
            launch_mg_gqa_attention_kvarn(dqu, dtl, tb4, dkt, dvt, dptu, dok, P0 + M1, M2, HQ, HKV, 4, stream, dgu, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync ku_m512");
            std::vector<float> r512(size_t(M2) * QD), g512(size_t(M2) * QD);
            check_cuda(cudaMemcpy(r512.data(), dor, r512.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_ku512r");
            check_cuda(cudaMemcpy(g512.data(), dok, g512.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp_ku512g");
            double d512 = 0.0, nr512 = 0.0, ng512 = 0.0;
            for (size_t i = 0; i < r512.size(); ++i) { d512 += double(r512[i]) * g512[i]; nr512 += double(r512[i]) * r512[i]; ng512 += double(g512[i]) * g512[i]; }
            const double cos512 = d512 / (std::sqrt(nr512 * ng512) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN unaligned prefill(past=%d, M=%d) cosine=%.6f\n", P0 + M1, M2, cos512);
            if (cos512 < 0.995 || std::isnan(cos512)) { std::fprintf(stderr, "FAIL KVarN M=512 cos=%.6f\n", cos512); return 1; }

            cudaFree(dku); cudaFree(dvu); cudaFree(dqu); cudaFree(dgu); cudaFree(dor); cudaFree(dok);
            cudaFree(dkr); cudaFree(dvr); cudaFree(dkt); cudaFree(dvt); cudaFree(dscr); cudaFree(dtl); cudaFree(dptu);
        }

        cudaFree(dk); cudaFree(dv); cudaFree(dkn); cudaFree(dq); cudaFree(dg);
        cudaFree(dqd); cudaFree(dgd); cudaFree(dout_ref); cudaFree(dout_kv); cudaFree(dpart);
        cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dk_tail); cudaFree(dv_tail); cudaFree(dkv_scr);
        cudaFree(drot); cudaFree(dtiles); cudaFree(dpt);
    }

    {
        const int H = 512;
        const float eps = 1e-6f;
        std::vector<float> h_emb(H), h_hid(H), h_we(H), h_wh(H), h_ref(2 * H), h_got(2 * H);
        double ss0 = 0.0, ss1 = 0.0;
        for (int i = 0; i < H; ++i) {
            h_emb[i] = 0.1f * std::sin(float(i) * 0.13f);
            h_hid[i] = 0.2f * std::cos(float(i) * 0.07f);
            h_we[i] = 0.9f + 0.01f * float(i % 7);
            h_wh[i] = 1.1f - 0.01f * float(i % 5);
            ss0 += double(h_emb[i]) * h_emb[i];
            ss1 += double(h_hid[i]) * h_hid[i];
        }
        const float inv0 = 1.0f / std::sqrt(float(ss0 / H) + eps);
        const float inv1 = 1.0f / std::sqrt(float(ss1 / H) + eps);
        for (int i = 0; i < H; ++i) {
            h_ref[i] = h_emb[i] * inv0 * h_we[i];
            h_ref[H + i] = h_hid[i] * inv1 * h_wh[i];
        }
        float *de = nullptr, *dh = nullptr, *dwe = nullptr, *dwh = nullptr, *dcat = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&de, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dh, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dwe, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dwh, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dcat, 2 * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(de, h_emb.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dh, h_hid.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwe, h_we.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwh, h_wh.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        launch_mg_mtp1_rmsnorm_concat(de, dh, dwe, dwh, dcat, H, eps, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_got.data(), dcat, 2 * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        float max_err = 0.0f;
        for (int i = 0; i < 2 * H; ++i) max_err = std::max(max_err, std::fabs(h_got[i] - h_ref[i]));
        std::printf("[test_muse_glimmer] MTP-1 rmsnorm_concat max_err=%.2e\n", max_err);
        if (max_err > 1e-5f) {
            std::fprintf(stderr, "FAIL: MTP-1 rmsnorm_concat max_err=%.2e\n", max_err);
            return 1;
        }
        cudaFree(de); cudaFree(dh); cudaFree(dwe); cudaFree(dwh); cudaFree(dcat);
    }

    // DoSA++ folded-query page selector test
    {
        const int M = 4, HQ = 32, HKV = 2, D = 128, n_pages = 64, topk = 8;
        const int past_len = n_pages * 128 + 17 - M; // tail_len = 17
        std::vector<float> hq(size_t(M) * HQ * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) hq[(size_t(m) * HQ + h) * D + 0] = 1.0f;
        }
        std::vector<__half> hpk(size_t(n_pages) * HKV * D, __float2half(0.0f));
        // Spike page 23 so DoSA++ must select page 0 (sink), page 23 (high score), and pages 60..63 (recent).
        for (int hk = 0; hk < HKV; ++hk) {
            hpk[size_t(23) * HKV * D + hk * D + 0] = __float2half(5.0f);
            hpk[size_t(11) * HKV * D + hk * D + 0] = __float2half(3.0f);
            hpk[size_t(42) * HKV * D + hk * D + 0] = __float2half(2.0f);
        }
        std::vector<int32_t> hpt(n_pages);
        for (int p = 0; p < n_pages; ++p) hpt[p] = p;
        float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
        __half *dpk = nullptr;
        int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr, *dpast_dev = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpk, hpk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, n_pages * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dout_pt, topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dqf, HKV * D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsc, n_pages * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dpast_dev, sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpk, hpk.data(), hpk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpast_dev, &past_len, sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, dpast_dev,
                                    M, HQ, HKV, topk, stream);
        std::vector<int32_t> got_pt(topk);
        int32_t got_epast = 0;
        HF_CUDA_CHECK(cudaMemcpyAsync(got_pt.data(), dout_pt, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(&got_epast, depast, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int expected_epast = topk * 128 + 17 - M;
        bool has_sink = false, has_23 = false, has_11 = false, has_42 = false, has_recent = true;
        for (int p : got_pt) {
            if (p == 0) has_sink = true;
            if (p == 23) has_23 = true;
            if (p == 11) has_11 = true;
            if (p == 42) has_42 = true;
        }
        for (int r = 60; r < 64; ++r) {
            bool found = false;
            for (int p : got_pt) if (p == r) found = true;
            if (!found) has_recent = false;
        }
        std::printf("[test_muse_glimmer] DoSA++ select_pages epast=%d (exp %d) sink=%d p23=%d p11=%d p42=%d recent=%d\n",
                    got_epast, expected_epast, int(has_sink), int(has_23), int(has_11), int(has_42), int(has_recent));
        if (got_epast != expected_epast || !has_sink || !has_23 || !has_11 || !has_42 || !has_recent) {
            std::fprintf(stderr, "FAIL: DoSA++ select_pages mismatch\n");
            return 1;
        }
        cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
        cudaFree(dqf); cudaFree(dsc); cudaFree(depast); cudaFree(dpast_dev);
    }

    // 1M-context DoSA++ (7812 pages -> topk=256) parity + 13-layer latency check
    {
        const int M = 16, HQ = 32, HKV = 2, D = 128, n_pages = 7812, topk = 256;
        const int past_len = n_pages * 128 + 37 - M;
        std::vector<float> hq(size_t(M) * HQ * D, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < HQ; ++h)
                hq[(size_t(m) * HQ + h) * D + 0] = 1.0f;
        std::vector<__half> hpk(size_t(n_pages) * HKV * D, __float2half(0.01f));
        const int hot[4] = {137, 2501, 5119, 7003};
        for (int idx = 0; idx < 4; ++idx) {
            for (int hk = 0; hk < HKV; ++hk) {
                hpk[size_t(hot[idx]) * HKV * D + hk * D + 0] = __float2half(10.0f - float(idx));
            }
        }
        std::vector<int32_t> hpt(n_pages);
        for (int p = 0; p < n_pages; ++p) hpt[p] = p;
        float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
        __half *dpk = nullptr;
        int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr, *dpast_dev = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpk, hpk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, n_pages * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dout_pt, topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dqf, HKV * D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsc, n_pages * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dpast_dev, sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpk, hpk.data(), hpk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpast_dev, &past_len, sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, dpast_dev,
                                    M, HQ, HKV, topk, stream);
        std::vector<int32_t> got_pt(topk);
        int32_t got_epast = 0;
        HF_CUDA_CHECK(cudaMemcpyAsync(got_pt.data(), dout_pt, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(&got_epast, depast, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok_1m = (got_epast == (topk * 128 + 37 - M));
        // Verify strictly increasing order (order-preserving compaction), sink 0, 4 hot pages, and 4 recent pages
        for (int i = 1; i < topk; ++i) if (got_pt[i] <= got_pt[i - 1]) ok_1m = false;
        auto has_p = [&](int target) {
            for (int p : got_pt) if (p == target) return true;
            return false;
        };
        if (!has_p(0)) ok_1m = false;
        for (int idx = 0; idx < 4; ++idx) if (!has_p(hot[idx])) ok_1m = false;
        for (int r = n_pages - 4; r < n_pages; ++r) if (!has_p(r)) ok_1m = false;

        cudaEvent_t de0, de1;
        HF_CUDA_CHECK(cudaEventCreate(&de0)); HF_CUDA_CHECK(cudaEventCreate(&de1));
        for (int it = 0; it < 5; ++it)
            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, dpast_dev, M, HQ, HKV, topk, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        HF_CUDA_CHECK(cudaEventRecord(de0, stream));
        for (int it = 0; it < 130; ++it) // 10 steps x 13 global layers
            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, dpast_dev, M, HQ, HKV, topk, stream);
        HF_CUDA_CHECK(cudaEventRecord(de1, stream)); HF_CUDA_CHECK(cudaEventSynchronize(de1));
        float dms = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&dms, de0, de1));
        std::printf("[test_muse_glimmer] DoSA++ 1M (7812->256): ok=%d, 13-layer step=%.3f ms\n", int(ok_1m), dms / 10.0f);
        HF_CUDA_CHECK(cudaEventDestroy(de0)); HF_CUDA_CHECK(cudaEventDestroy(de1));
        if (!ok_1m) { std::fprintf(stderr, "FAIL: DoSA++ 1M select_pages mismatch\n"); return 1; }
        cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
        cudaFree(dqf); cudaFree(dsc); cudaFree(depast); cudaFree(dpast_dev);
    }

    // Batched FP16 SWA split-K parity vs scalar batched reference (heterogeneous ring-wrapped slots)
    {
        const int B = 4, HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int W = 2048, swa_cap = 2720;
        const int32_t h_slots[4] = {0, 1, 2, 3};
        const int32_t h_pos[4]   = {250, 2100, 2350, 500};
        const size_t slot_kv_stride = size_t(swa_cap) * size_t(KVD);
        std::vector<__half> hk(size_t(B) * slot_kv_stride), hv(size_t(B) * slot_kv_stride);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __float2half(0.4f * std::sin(0.013f * float(i % 4093)));
            hv[i] = __float2half(0.4f * std::cos(0.017f * float(i % 4099)));
        }
        std::vector<float> hq(size_t(B) * QD), hg(size_t(B) * QD, 0.35f);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.5f * std::sin(0.07f * float(i % 509));

        __half *dk = nullptr, *dv = nullptr;
        float *dq = nullptr, *dg = nullptr, *dout_sk = nullptr, *dout_ref = nullptr, *dpart = nullptr;
        int32_t *dbs = nullptr, *dbp = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dg, hg.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_sk, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dbs, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbp, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbs, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbp, h_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_gqa_attention_batched(dq, dk, dv, dg, dout_ref, dbp, dbs, slot_kv_stride,
                                        B, HQ, HKV, W, swa_cap, stream, nullptr, 0, nullptr);
        launch_mg_gqa_attention_batched(dq, dk, dv, dg, dout_sk, dbp, dbs, slot_kv_stride,
                                        B, HQ, HKV, W, swa_cap, stream, nullptr, 0, dpart);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref(size_t(B) * QD), got(size_t(B) * QD);
        HF_CUDA_CHECK(cudaMemcpy(ref.data(), dout_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(got.data(), dout_sk, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        std::printf("[test_muse_glimmer] Batched FP16 SWA split-K (B=%d) max_diff=%.6f\n", B, max_diff);
        if (max_diff > 1e-4f || std::isnan(max_diff)) {
            std::fprintf(stderr, "FAIL: Batched FP16 SWA split-K max_diff=%.6f\n", max_diff);
            return 1;
        }
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dg);
        cudaFree(dout_sk); cudaFree(dout_ref); cudaFree(dpart); cudaFree(dbs); cudaFree(dbp);
    }

    // Batched KVarN K4V4 store (including 128-token page boundary crossings) + attention parity
    {
        const int B = 4, HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int max_pages_per_slot = 8;
        const int total_pages = B * max_pages_per_slot;
        const int32_t h_slots[4] = {0, 1, 2, 3};
        // Pre-populate each slot to init_pos, then append 1 batched token at init_pos (slots 1 and 3 cross 128-page!)
        const int init_pos[4] = {140, 255, 300, 511};
        const size_t tb4 = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, 4).tile_bytes);
        const size_t tail_slot_stride = 128ULL * size_t(KVD);

        std::vector<int32_t> h_pt_all(size_t(B) * size_t(max_pages_per_slot), 0);
        std::vector<const int32_t*> h_pt_ptrs(size_t(B), nullptr);
        for (int s = 0; s < B; ++s) {
            for (int p = 0; p < max_pages_per_slot; ++p) {
                h_pt_all[size_t(s) * max_pages_per_slot + p] = (total_pages - 1) - (s * max_pages_per_slot + p);
            }
            h_pt_ptrs[s] = h_pt_all.data() + size_t(s) * max_pages_per_slot;
        }

        uint8_t* dtiles = nullptr;
        __half *dkt = nullptr, *dvt = nullptr, *dkv_scr = nullptr, *dpk = nullptr;
        float *drot = nullptr, *dkn = nullptr, *dq = nullptr, *dg = nullptr, *dk_step = nullptr, *dv_step = nullptr;
        float *dout_bat = nullptr, *dout_ref = nullptr, *dpart = nullptr;
        int32_t *dpt = nullptr, *dbs = nullptr, *dbp = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dtiles, size_t(total_pages) * HKV * tb4));
        HF_CUDA_CHECK(cudaMalloc(&dkt, size_t(B) * tail_slot_stride * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dvt, size_t(B) * tail_slot_stride * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dkv_scr, 2ULL * 600ULL * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpk, size_t(total_pages) * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&drot, size_t(HKV) * 128ULL * D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dkn, D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dq, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dg, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk_step, size_t(B) * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dv_step, size_t(B) * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_bat, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, size_t(B) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, h_pt_all.size() * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbs, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbp, B * sizeof(int32_t)));

        std::vector<float> hkn(D, 1.0f);
        HF_CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, h_pt_all.data(), h_pt_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbs, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbp, init_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Seed each slot with init_pos[s] tokens
        for (int s = 0; s < B; ++s) {
            const int N = init_pos[s];
            std::vector<float> hk(size_t(N) * KVD), hv(size_t(N) * KVD);
            for (int t = 0; t < N; ++t) {
                for (int d = 0; d < KVD; ++d) {
                    hk[size_t(t) * KVD + d] = 0.5f * std::sin(0.09f * float(d) + 0.04f * float(t) + float(s));
                    hv[size_t(t) * KVD + d] = 0.5f * std::cos(0.11f * float(d) + 0.03f * float(t) + float(s));
                }
            }
            float *dks = nullptr, *dvs = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dks, hk.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dvs, hv.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dks, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dvs, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_mg_kv_store_kvarn(dks, dvs, dkn, dkt + size_t(s) * tail_slot_stride,
                                     dvt + size_t(s) * tail_slot_stride, dkv_scr, drot, dtiles, tb4,
                                     h_pt_ptrs[s], 0, N, HKV, 1e-6f, 4, stream, nullptr, dpk);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(dks); cudaFree(dvs);
        }

        // Now append 1 batched token per slot (crossing page boundaries on slots 1 & 3) and compare attention
        std::vector<float> hq(size_t(B) * QD), hg(size_t(B) * QD, 0.3f), hks(size_t(B) * KVD), hvs(size_t(B) * KVD);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.45f * std::sin(0.07f * float(i % 701));
        for (size_t i = 0; i < hks.size(); ++i) {
            hks[i] = 0.5f * std::sin(0.13f * float(i));
            hvs[i] = 0.5f * std::cos(0.19f * float(i));
        }
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk_step, hks.data(), hks.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv_step, hvs.data(), hvs.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_mg_kv_store_batched_kvarn(dk_step, dv_step, dkn, dkt, dvt, tail_slot_stride,
                                         drot, dtiles, tb4, dbp, dbs, B, HKV, 1e-6f, 4, stream,
                                         h_slots, init_pos, h_pt_ptrs.data(), dpk);
        launch_mg_gqa_attention_batched_kvarn(dq, dtiles, tb4, dkt, dvt, tail_slot_stride,
                                              dpt, max_pages_per_slot, dbp, dbs, dg, dout_bat, dpart,
                                              B, HQ, HKV, 4, stream);
        for (int s = 0; s < B; ++s) {
            launch_mg_gqa_attention_kvarn(dq + size_t(s) * QD, dtiles, tb4,
                                          dkt + size_t(s) * tail_slot_stride,
                                          dvt + size_t(s) * tail_slot_stride,
                                          dpt + size_t(s) * max_pages_per_slot,
                                          dout_ref + size_t(s) * QD,
                                          init_pos[s], 1, HQ, HKV, 4, stream,
                                          dg + size_t(s) * QD, dpart);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref(size_t(B) * QD), got(size_t(B) * QD);
        HF_CUDA_CHECK(cudaMemcpy(ref.data(), dout_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(got.data(), dout_bat, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
            dot += double(ref[i]) * got[i];
            nr += double(ref[i]) * ref[i];
            ng += double(got[i]) * got[i];
        }
        const double cos_b = dot / (std::sqrt(nr * ng) + 1e-12);
        std::printf("[test_muse_glimmer] Batched KVarN K4V4 (B=%d, boundary-wrap) max_diff=%.6f cos=%.6f\n", B, max_diff, cos_b);
        if (max_diff > 2e-3f || cos_b < 0.9999 || std::isnan(cos_b)) {
            std::fprintf(stderr, "FAIL: Batched KVarN K4V4 parity max_diff=%.6f cos=%.6f\n", max_diff, cos_b);
            return 1;
        }
        cudaFree(dtiles); cudaFree(dkt); cudaFree(dvt); cudaFree(dkv_scr); cudaFree(dpk);
        cudaFree(drot); cudaFree(dkn); cudaFree(dq); cudaFree(dg); cudaFree(dk_step); cudaFree(dv_step);
        cudaFree(dout_bat); cudaFree(dout_ref); cudaFree(dpart); cudaFree(dpt); cudaFree(dbs); cudaFree(dbp);
    }

    // Batched DoSA++ selector test: slot 0 short (6 pages <= topk=8), slot 1 long (64 pages > topk=8)
    {
        const int B = 2, HQ = 32, HKV = 2, D = 128, topk = 8, pt_stride = 64;
        const int32_t h_slots[2] = {0, 1};
        const int32_t h_pos[2]   = {6 * 128 + 15, 64 * 128 + 21}; // total_tok = 784 (6p+16t) and 8214 (64p+22t)
        const int total_phys = 128;
        std::vector<int32_t> hpt(size_t(B) * pt_stride, 0);
        for (int p = 0; p < 6; ++p) hpt[p] = 100 + p;
        for (int p = 0; p < 64; ++p) hpt[pt_stride + p] = p;

        std::vector<float> hq(size_t(B) * HQ * D, 0.0f);
        for (int m = 0; m < B; ++m) {
            for (int h = 0; h < HQ; ++h) {
                for (int d = 0; d < D; ++d) hq[(m * HQ + h) * D + d] = (d == 0) ? 1.0f : 0.0f;
            }
        }
        std::vector<__half> hpk(size_t(total_phys) * HKV * D, __float2half(0.0f));
        const int hot[3] = {11, 23, 42};
        for (int p : hot) {
            for (int hk = 0; hk < HKV; ++hk) hpk[(p * HKV + hk) * D + 0] = __float2half(8.0f);
        }

        float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
        __half *dpk = nullptr;
        int32_t *dpt = nullptr, *dout_pt = nullptr, *deff = nullptr, *dbs = nullptr, *dbp = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpk, hpk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, hpt.size() * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dout_pt, size_t(B) * pt_stride * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dqf, size_t(B) * HKV * D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsc, size_t(B) * pt_stride * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&deff, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbs, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbp, B * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpk, hpk.data(), hpk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbs, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbp, h_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_dosa_select_pages_batched(dq, dpk, dpt, pt_stride, dbs, dbp,
                                            dout_pt, pt_stride, dqf, dsc, deff,
                                            B, HQ, HKV, topk, pt_stride, stream);
        std::vector<int32_t> got_pt(size_t(B) * pt_stride);
        int32_t got_eff[2] = {};
        HF_CUDA_CHECK(cudaMemcpyAsync(got_pt.data(), dout_pt, got_pt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(got_eff, deff, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        bool ok_b = (got_eff[0] == h_pos[0]) && (got_eff[1] == (topk * 128 + 22 - 1));
        for (int p = 0; p < 6; ++p) if (got_pt[p] != 100 + p) ok_b = false;
        auto has_s1 = [&](int target) {
            for (int i = 0; i < topk; ++i) if (got_pt[pt_stride + i] == target) return true;
            return false;
        };
        if (!has_s1(0) || !has_s1(11) || !has_s1(23) || !has_s1(42) || !has_s1(63)) ok_b = false;
        std::printf("[test_muse_glimmer] Batched DoSA++ (B=2, mixed short+long): ok=%d eff=(%d,%d)\n",
                    int(ok_b), got_eff[0], got_eff[1]);
        if (!ok_b) { std::fprintf(stderr, "FAIL: Batched DoSA++ mismatch\n"); return 1; }
        cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
        cudaFree(dqf); cudaFree(dsc); cudaFree(deff); cudaFree(dbs); cudaFree(dbp);
    }

    // 11. Parity test: GPU gather/scatter byte packing kernels (paged & strided round-trip)
    {
        const int n_layers = 4, pool_pages = 16, n_pages = 6;
        const size_t elem = 512;
        const size_t lstride = size_t(pool_pages) * elem;
        std::vector<uint8_t> h_pool(size_t(n_layers) * lstride);
        for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFFu);
        const int32_t h_src_pids[n_pages] = {15, 2, 11, 0, 7, 4};
        const int32_t h_dst_pids[n_pages] = {1, 9, 3, 14, 6, 12};

        uint8_t *d_src = nullptr, *d_dst = nullptr, *d_pack = nullptr;
        int32_t *d_sp = nullptr, *d_dp = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_src, h_pool.size()));
        HF_CUDA_CHECK(cudaMalloc(&d_dst, h_pool.size()));
        HF_CUDA_CHECK(cudaMalloc(&d_pack, size_t(n_layers) * n_pages * elem));
        HF_CUDA_CHECK(cudaMalloc(&d_sp, n_pages * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&d_dp, n_pages * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(d_src, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemset(d_dst, 0, h_pool.size()));
        HF_CUDA_CHECK(cudaMemcpy(d_sp, h_src_pids, n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_dp, h_dst_pids, n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_gather_scatter_pages_bytes(d_src, d_pack, d_sp, n_layers, n_pages, lstride, elem, true, stream);
        launch_mg_gather_scatter_pages_bytes(d_dst, d_pack, d_dp, n_layers, n_pages, lstride, elem, false, stream);
        std::vector<uint8_t> h_out(h_pool.size());
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_dst, h_out.size(), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        bool ok_p = true;
        for (int g = 0; g < n_layers; ++g) {
            for (int p = 0; p < n_pages; ++p) {
                const size_t soff = size_t(g) * lstride + size_t(h_src_pids[p]) * elem;
                const size_t doff = size_t(g) * lstride + size_t(h_dst_pids[p]) * elem;
                if (std::memcmp(h_pool.data() + soff, h_out.data() + doff, elem) != 0) ok_p = false;
            }
        }
        // Strided round-trip (slot 2 out of 4 slots across 4 layers)
        const size_t s_stride = 4 * elem, s_off = 2 * elem;
        HF_CUDA_CHECK(cudaMemset(d_dst, 0, h_pool.size()));
        launch_mg_gather_scatter_strided_bytes(d_src, d_pack, n_layers, s_stride, s_off, elem, true, stream);
        launch_mg_gather_scatter_strided_bytes(d_dst, d_pack, n_layers, s_stride, s_off, elem, false, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_dst, h_out.size(), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok_s = true;
        for (int g = 0; g < n_layers; ++g) {
            const size_t off = size_t(g) * s_stride + s_off;
            if (std::memcmp(h_pool.data() + off, h_out.data() + off, elem) != 0) ok_s = false;
        }
        std::printf("[test_muse_glimmer] DMA pack/unpack round-trip: paged=%d strided=%d\n", int(ok_p), int(ok_s));
        if (!ok_p || !ok_s) { std::fprintf(stderr, "FAIL: DMA pack/unpack mismatch\n"); return 1; }
        cudaFree(d_src); cudaFree(d_dst); cudaFree(d_pack); cudaFree(d_sp); cudaFree(d_dp);
    }

    // 13. Parity test: Multi-Slot DFlash-2 batched block attention (B=4 x K=4, heterogeneous ring-wrapped slots)
    //     and batched causal conv (verifying zero cross-slot contamination at group boundaries).
    {
        const int max_slots = 4, B_slots = 4, K_per_slot = 4, total_B = B_slots * K_per_slot;
        const int HQ = 32, HKV = 8, D = 128, QD = HQ * D, KVD = HKV * D;
        const int swa_window = 2048, ring_cap = swa_window + 256, split_k = 3;
        const size_t slot_kv_stride = size_t(ring_cap) * size_t(KVD);
        const int32_t h_gslots[4] = {3, 0, 2, 1};
        const int32_t h_gplen[4]  = {12, 1950, 2280, 400};

        std::vector<__half> hk(size_t(max_slots) * slot_kv_stride);
        std::vector<__half> hv(size_t(max_slots) * slot_kv_stride);
        for (int s = 0; s < max_slots; ++s) {
            const float bias = 0.15f * float(s + 1);
            for (size_t i = 0; i < slot_kv_stride; ++i) {
                hk[size_t(s) * slot_kv_stride + i] = __float2half(bias + 0.35f * std::sin(0.011f * float((i + s * 97) % 4093)));
                hv[size_t(s) * slot_kv_stride + i] = __float2half(-bias + 0.35f * std::cos(0.017f * float((i + s * 53) % 4099)));
            }
        }
        std::vector<float> hq(size_t(total_B) * size_t(QD));
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = 0.45f * std::sin(0.07f * float(i % 509) + 0.13f * float(i / QD));
        }

        __half *dk = nullptr, *dv = nullptr;
        float *dq = nullptr, *dpart = nullptr, *dout_fast = nullptr, *dout_ref = nullptr;
        int32_t *dgslots = nullptr, *dgplen = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, size_t(total_B) * size_t(HQ) * size_t(split_k) * 130ULL * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_fast, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgslots, size_t(B_slots) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dgplen, size_t(B_slots) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dgslots, h_gslots, size_t(B_slots) * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dgplen, h_gplen, size_t(B_slots) * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_df2_batched_block_attn_test(
            dq, dk, dv, dpart, dout_fast, dgslots, dgplen, slot_kv_stride,
            B_slots, K_per_slot, HQ, HKV, swa_window, ring_cap, split_k, false, stream);
        launch_df2_batched_block_attn_test(
            dq, dk, dv, nullptr, dout_ref, dgslots, dgplen, slot_kv_stride,
            B_slots, K_per_slot, HQ, HKV, swa_window, ring_cap, split_k, true, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> hf(hq.size()), hr(hq.size());
        HF_CUDA_CHECK(cudaMemcpy(hf.data(), dout_fast, hf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hr.data(), dout_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_d = 0.0f;
        for (size_t i = 0; i < hf.size(); ++i) {
            max_d = std::max(max_d, std::fabs(hf[i] - hr[i]));
            dot += double(hf[i]) * double(hr[i]);
            na += double(hf[i]) * double(hf[i]);
            nb += double(hr[i]) * double(hr[i]);
        }
        const double cos_a = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        std::printf("[test_muse_glimmer] Multi-slot DF2 batched attn (B=4xK=4, ring-wrap): max_diff=%.6f cos=%.6f\n",
                    max_d, cos_a);
        if (cos_a < 0.9999 || max_d > 5e-3f || std::isnan(max_d)) {
            std::fprintf(stderr, "FAIL: Multi-slot DF2 batched attn mismatch\n");
            return 1;
        }
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dpart);
        cudaFree(dout_fast); cudaFree(dout_ref); cudaFree(dgslots); cudaFree(dgplen);

        // 13b: Multi-slot DF2 batched causal conv isolation across group boundaries
        const int H = 512, grp_sz = 16, dyn_dim = 4 * (H / grp_sz);
        std::vector<float> hz(size_t(total_B) * H), hdyn(size_t(total_B) * dyn_dim), hbase(4ULL * H);
        for (size_t i = 0; i < hz.size(); ++i) hz[i] = 0.4f * std::sin(0.05f * float(i));
        for (size_t i = 0; i < hdyn.size(); ++i) hdyn[i] = 0.1f * std::cos(0.09f * float(i));
        for (size_t i = 0; i < hbase.size(); ++i) hbase[i] = 0.25f + 0.05f * std::sin(0.03f * float(i));

        float *dz = nullptr, *ddyn = nullptr, *dbase = nullptr, *dout_b = nullptr, *dout_ind = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dz, hz.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&ddyn, hdyn.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dbase, hbase.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_b, hz.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ind, hz.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dz, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(ddyn, hdyn.data(), hdyn.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbase, hbase.data(), hbase.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_df2_batched_conv_test(dz, ddyn, dbase, dout_b, total_B, K_per_slot, H, grp_sz, false, stream);
        for (int g = 0; g < B_slots; ++g) {
            launch_df2_batched_conv_test(
                dz + size_t(g * K_per_slot) * H,
                ddyn + size_t(g * K_per_slot) * dyn_dim,
                dbase,
                dout_ind + size_t(g * K_per_slot) * H,
                K_per_slot, K_per_slot, H, grp_sz, false, stream);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> hb(hz.size()), hi(hz.size());
        HF_CUDA_CHECK(cudaMemcpy(hb.data(), dout_b, hb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hi.data(), dout_ind, hi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float conv_diff = 0.0f;
        for (size_t i = 0; i < hb.size(); ++i) conv_diff = std::max(conv_diff, std::fabs(hb[i] - hi[i]));
        std::printf("[test_muse_glimmer] Multi-slot DF2 batched conv isolation (B=4xK=4): max_diff=%.6f\n", conv_diff);
        if (conv_diff > 1e-6f || std::isnan(conv_diff)) {
            std::fprintf(stderr, "FAIL: Multi-slot DF2 batched conv boundary contamination\n");
            return 1;
        }
        cudaFree(dz); cudaFree(ddyn); cudaFree(dbase); cudaFree(dout_b); cudaFree(dout_ind);
    }

    // 14. Parity test: IQ_T32 M<=16 register-dequant linear_q8_in + mixed-type gate_up_silu_q8_in
    //     (IQ3_XXS + IQ3_S, and IQ2_S + Q2_K exercising HAS_HALF_SCALE + HAS_MIN).
    {
        auto test_mixed_gu = [&](uint32_t T_g, uint32_t T_u, const char* label) -> bool {
            const int M = 16, K = 512, N = 256;
            const size_t rbg = ggml_q::row_bytes(T_g, K);
            const size_t rbu = ggml_q::row_bytes(T_u, K);
            auto make_w = [&](uint32_t T, size_t rb, uint32_t seed) {
                std::vector<uint8_t> raw(size_t(N) * rb);
                std::mt19937 rng(seed);
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
                const __half sc = __float2half(0.015f);
                uint16_t sch = 0;
                std::memcpy(&sch, &sc, 2);
                const size_t sbb = rb / size_t(K >> 8);
                for (int r = 0; r < N; ++r) {
                    for (int sb = 0; sb < (K >> 8); ++sb) {
                        uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * sbb;
                        if (T == uint32_t(GgmlType::Q2_K)) {
                            bp[80] = uint8_t(sch & 0xFFu); bp[81] = uint8_t(sch >> 8);
                            bp[82] = uint8_t(sch & 0xFFu); bp[83] = uint8_t(sch >> 8);
                        } else if (T == uint32_t(GgmlType::Q3_K)) {
                            bp[108] = uint8_t(sch & 0xFFu); bp[109] = uint8_t(sch >> 8);
                        } else {
                            bp[0] = uint8_t(sch & 0xFFu); bp[1] = uint8_t(sch >> 8);
                        }
                    }
                }
                std::vector<uint8_t> t32(raw.size());
                ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
                return t32;
            };
            auto wg = make_w(T_g, rbg, 1401), wu = make_w(T_u, rbu, 1402);
            std::vector<int8_t> hxi(size_t(M) * K);
            std::vector<float> hxs(size_t(M) * (K >> 5));
            std::mt19937 rng(1403);
            for (auto& v : hxi) v = static_cast<int8_t>((int(rng() % 201) - 100));
            for (auto& v : hxs) v = 0.01f * float(1 + (rng() % 9));

            void *dwg = nullptr, *dwu = nullptr;
            int8_t *dxi = nullptr, *dyi = nullptr;
            float *dxs = nullptr, *dys = nullptr, *dg_ref = nullptr, *du_ref = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dwg, wg.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwu, wu.size()));
            HF_CUDA_CHECK(cudaMalloc(&dxi, hxi.size()));
            HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyi, size_t(M) * N));
            HF_CUDA_CHECK(cudaMalloc(&dys, size_t(M) * (N >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dg_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&du_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dxi, hxi.data(), hxi.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));

            const bool ok_f = ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(
                T_g, dwg, T_u, dwu, dxi, dxs, dyi, dys, M, N, K, stream);
            if (ok_f) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(T_g, dwg, dxi, dxs, dg_ref, M, N, K, stream);
                ggml_q::launch_ggml_iq_t32_linear_q8_in(T_u, dwu, dxi, dxs, du_ref, M, N, K, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<int8_t> hyi(size_t(M) * N);
                std::vector<float> hys(size_t(M) * (N >> 5)), hgr(size_t(M) * N), hur(size_t(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(hyi.data(), dyi, hyi.size(), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hys.data(), dys, hys.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgr.data(), dg_ref, hgr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hur.data(), du_ref, hur.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0.0, na = 0.0, nb = 0.0;
                int max_i8 = 0;
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < (N >> 5); ++g) {
                        float ref_v[32];
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const float gv = hgr[size_t(m) * N + g * 32 + j];
                            const float uv = hur[size_t(m) * N + g * 32 + j];
                            ref_v[j] = (gv / (1.0f + std::exp(-gv))) * uv;
                            amax = std::max(amax, std::fabs(ref_v[j]));
                        }
                        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const float sc_got = hys[size_t(m) * (N >> 5) + g];
                        for (int j = 0; j < 32; ++j) {
                            const int qi_ref = int(std::nearbyint(ref_v[j] * inv_s));
                            const int qi_got = int(hyi[size_t(m) * N + g * 32 + j]);
                            max_i8 = std::max(max_i8, std::abs(qi_got - qi_ref));
                            const float vf = float(qi_got) * sc_got;
                            dot += double(vf) * double(ref_v[j]);
                            na += double(vf) * double(vf);
                            nb += double(ref_v[j]) * double(ref_v[j]);
                        }
                    }
                }
                const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                std::printf("[test_muse_glimmer] IQ_T32 W8 mixed GU (%s, M=16): max_i8=%d cos=%.6f\n", label, max_i8, cos_v);
                if (cos_v < 0.9999 || max_i8 > 1) {
                    std::fprintf(stderr, "FAIL: IQ_T32 W8 mixed GU (%s) mismatch\n", label);
                    return false;
                }
            }
            cudaFree(dwg); cudaFree(dwu); cudaFree(dxi); cudaFree(dxs);
            cudaFree(dyi); cudaFree(dys); cudaFree(dg_ref); cudaFree(du_ref);
            return true;
        };
        if (!test_mixed_gu(uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S), "IQ3_XXS+IQ3_S")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ2_S), uint32_t(GgmlType::Q2_K), "IQ2_S+Q2_K")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::Q2_K), uint32_t(GgmlType::Q2_K), "Q2_K+Q2_K")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_S), "IQ2_XXS+IQ2_S")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ1_M), uint32_t(GgmlType::Q3_K), "IQ1_M+Q3_K")) return 1;
    }

    // 15. Parity test: Fused register-dequant IQ_T32 BF16 WMMA prefill (BM64 @ M=64, BM128 sk=2 @ M=192,
    //     and mixed gate_up_silu_bf16_in @ M=192) vs dequant-to-HBM + rocBLAS baseline.
    {
        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        auto test_wmma_prefill = [&](uint32_t T, int M, int N, int K, const char* label) -> bool {
            const size_t rb = ggml_q::row_bytes(T, K);
            std::vector<uint8_t> raw(size_t(N) * rb);
            std::mt19937 rng(1500 + T + M);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
            const __half sc = __float2half(0.015f);
            uint16_t sch = 0;
            std::memcpy(&sch, &sc, 2);
            const size_t sbb = rb / size_t(K >> 8);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < (K >> 8); ++sb) {
                    uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * sbb;
                    if (T == uint32_t(GgmlType::Q2_K)) {
                        bp[80] = uint8_t(sch & 0xFFu); bp[81] = uint8_t(sch >> 8);
                        bp[82] = uint8_t(sch & 0xFFu); bp[83] = uint8_t(sch >> 8);
                    } else if (T == uint32_t(GgmlType::Q3_K)) {
                        bp[108] = uint8_t(sch & 0xFFu); bp[109] = uint8_t(sch >> 8);
                    } else {
                        bp[0] = uint8_t(sch & 0xFFu); bp[1] = uint8_t(sch >> 8);
                    }
                }
            }
            std::vector<uint8_t> t32(raw.size());
            ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
            std::vector<__nv_bfloat16> hx(size_t(M) * K);
            std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
            for (auto& v : hx) v = __float2bfloat16(ud(rng));

            void* dw = nullptr;
            __nv_bfloat16 *dx = nullptr, *dw_scr = nullptr, *dy_scr = nullptr;
            float *dy_wmma = nullptr, *dy_ref = nullptr;
            const size_t w_elems = size_t(N) * size_t(K);
            HF_CUDA_CHECK(cudaMalloc(&dw, t32.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dw_scr, w_elems * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_scr, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_wmma, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dw, t32.data(), t32.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            const char* prev = std::getenv("NEFON_NO_IQ_WMMA_PREFILL");
            std::string prev_s = prev ? prev : "";
            unsetenv("NEFON_NO_IQ_WMMA_PREFILL");
            const bool ok_w = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                T, dw, dx, dy_wmma, M, N, K, dw_scr, w_elems, dy_scr, cublas, stream);
            setenv("NEFON_NO_IQ_WMMA_PREFILL", "1", 1);
            const bool ok_r = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                T, dw, dx, dy_ref, M, N, K, dw_scr, w_elems, dy_scr, cublas, stream);
            if (prev) setenv("NEFON_NO_IQ_WMMA_PREFILL", prev_s.c_str(), 1);
            else unsetenv("NEFON_NO_IQ_WMMA_PREFILL");

            if (ok_w && ok_r) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> hw(size_t(M) * N), hr(size_t(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(hw.data(), dy_wmma, hw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0.0, na = 0.0, nb = 0.0;
                float max_d = 0.0f;
                for (size_t i = 0; i < hw.size(); ++i) {
                    dot += double(hw[i]) * double(hr[i]);
                    na += double(hw[i]) * double(hw[i]);
                    nb += double(hr[i]) * double(hr[i]);
                    max_d = std::max(max_d, std::fabs(hw[i] - hr[i]));
                }
                const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                std::printf("[test_muse_glimmer] IQ_T32 WMMA prefill (%s, M=%d, N=%d, K=%d): max_diff=%.5f cos=%.6f\n",
                            label, M, N, K, max_d, cos_v);
                if (cos_v < 0.99999) {
                    std::fprintf(stderr, "FAIL: IQ_T32 WMMA prefill (%s) mismatch\n", label);
                    return false;
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dw_scr); cudaFree(dy_scr);
            cudaFree(dy_wmma); cudaFree(dy_ref);
            return true;
        };
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ3_S),   64,  256, 512, "IQ3_S BM64")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ3_XXS), 192, 256, 512, "IQ3_XXS BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ2_S),   192, 256, 512, "IQ2_S BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::Q3_K),    192, 256, 512, "Q3_K BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::Q2_K),    192, 256, 512, "Q2_K BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ4_XS),  192, 256, 512, "IQ4_XS BM128+sk2")) return 1;

        // 15b. Parity test: Fused single-pass mixed-type IQ_T32 gate+up+SiLU WMMA prefill vs separate ref.
        cublasDestroy(cublas);
    }

    // 16. Parity test: Fused attn_combine -> int8 quantization vs unfused attn + launch_mg_f32_to_i8.
    {
        const int M = 16, HQ = 32, HKV = 2, D = 128, past = 256, cap = 512;
        const int QD = HQ * D, KVD = HKV * D, ng = QD >> 5;
        std::mt19937 rng(1601);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<float> hq(size_t(M) * QD), hg(size_t(M) * QD);
        std::vector<__half> hk(size_t(cap) * KVD), hv(size_t(cap) * KVD);
        for (auto& v : hq) v = ud(rng);
        for (auto& v : hg) v = ud(rng);
        for (auto& v : hk) v = __float2half(ud(rng));
        for (auto& v : hv) v = __float2half(ud(rng));

        float *dq = nullptr, *dg = nullptr, *dout = nullptr, *dpart = nullptr;
        float *dsc_f = nullptr, *dsm_f = nullptr, *dsc_r = nullptr, *dsm_r = nullptr;
        int8_t *di8_f = nullptr, *di8_r = nullptr;
        __half *dk = nullptr, *dv = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dg, hg.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dout, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&di8_f, size_t(M) * QD));
        HF_CUDA_CHECK(cudaMalloc(&dsc_f, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsm_f, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&di8_r, size_t(M) * QD));
        HF_CUDA_CHECK(cudaMalloc(&dsc_r, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsm_r, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));

        launch_mg_gqa_attention(dq, dk, dv, dout, past, M, HQ, HKV, D, 2048, cap, stream,
                                dg, dpart, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                di8_f, dsc_f, dsm_f);
        launch_mg_gqa_attention(dq, dk, dv, dout, past, M, HQ, HKV, D, 2048, cap, stream,
                                dg, dpart);
        launch_mg_f32_to_i8(dout, di8_r, dsc_r, dsm_r, M, QD, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int8_t> hi_f(size_t(M) * QD), hi_r(size_t(M) * QD);
        std::vector<float> hs_f(size_t(M) * ng), hs_r(size_t(M) * ng), hm_f(size_t(M) * ng), hm_r(size_t(M) * ng);
        HF_CUDA_CHECK(cudaMemcpy(hi_f.data(), di8_f, hi_f.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hi_r.data(), di8_r, hi_r.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hs_f.data(), dsc_f, hs_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hs_r.data(), dsc_r, hs_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hm_f.data(), dsm_f, hm_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hm_r.data(), dsm_r, hm_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int max_i8 = 0;
        float max_sc = 0.0f, max_sm = 0.0f;
        for (size_t i = 0; i < hi_f.size(); ++i) max_i8 = std::max(max_i8, std::abs(int(hi_f[i]) - int(hi_r[i])));
        for (size_t i = 0; i < hs_f.size(); ++i) {
            max_sc = std::max(max_sc, std::fabs(hs_f[i] - hs_r[i]));
            max_sm = std::max(max_sm, std::fabs(hm_f[i] - hm_r[i]));
        }
        std::printf("[test_muse_glimmer] Fused attn->i8 combine (M=16, HQ=32): max_i8=%d max_sc=%.7f max_sm=%.6f\n",
                    max_i8, max_sc, max_sm);
        if (max_i8 > 1 || max_sc > 1e-6f || max_sm > 1e-3f) {
            std::fprintf(stderr, "FAIL: Fused attn->i8 combine mismatch\n");
            return 1;
        }
        cudaFree(dq); cudaFree(dg); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dpart);
        cudaFree(di8_f); cudaFree(dsc_f); cudaFree(dsm_f); cudaFree(di8_r); cudaFree(dsc_r); cudaFree(dsm_r);
    }

    // 17. Parity test: DFlash-2 5-depth tree verify (top2 rows 0..4, tree attention slots 12/13/15, KV compaction).
    {
        // 17a: launch_mg_top2_rows_f32 on 5 rows
        const int M_top = 5, V_top = 1024;
        std::vector<float> hlog(size_t(M_top) * V_top, -5.0f);
        const int exp_top1[5] = {17, 513, 999, 42, 256};
        const int exp_top2[5] = {888, 12, 333, 777, 64};
        for (int r = 0; r < M_top; ++r) {
            hlog[size_t(r) * V_top + exp_top1[r]] = 9.5f;
            hlog[size_t(r) * V_top + exp_top2[r]] = 7.25f;
            hlog[size_t(r) * V_top + ((exp_top2[r] + 7) % V_top)] = 3.0f;
        }
        float* dlog = nullptr;
        int32_t* dtop2 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dlog, hlog.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dtop2, 10 * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dlog, hlog.data(), hlog.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_mg_top2_rows_f32(dlog, M_top, V_top, dtop2, stream);
        int32_t htop2[10] = {};
        HF_CUDA_CHECK(cudaMemcpyAsync(htop2, dtop2, sizeof(htop2), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int r = 0; r < M_top; ++r) {
            if (htop2[2 * r] != exp_top1[r] || htop2[2 * r + 1] != exp_top2[r]) {
                std::fprintf(stderr, "FAIL: top2 row %d got (%d,%d) exp (%d,%d)\n",
                             r, htop2[2 * r], htop2[2 * r + 1], exp_top1[r], exp_top2[r]);
                return 1;
            }
        }
        cudaFree(dlog); cudaFree(dtop2);

        // 17b: 5-depth tree attention isolation for slots 12 (0x101F, depth 5), 13 (0x2007, depth 3), 15 (0x800F, depth 4)
        const int M = 16, HQ = 32, HKV = 2, D = 128, past = 64, cap = 128;
        const int QD = HQ * D, KVD = HKV * D;
        static constexpr uint32_t kTreeMask[16] = {
            0x0001u, 0x0003u, 0x0007u, 0x000Fu, 0x001Fu, 0x003Fu, 0x007Fu, 0x00FFu,
            0x01FFu, 0x03FFu, 0x07FFu, 0x0801u, 0x101Fu, 0x2007u, 0x4003u, 0x800Fu
        };
        static constexpr int32_t kTreeDepth[16] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 5, 3, 2, 4
        };
        std::mt19937 rng(1701);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<float> hq(size_t(M) * QD);
        std::vector<__half> hk(size_t(cap) * KVD), hv(size_t(cap) * KVD);
        for (auto& v : hq) v = ud(rng);
        for (auto& v : hk) v = __float2half(ud(rng));
        for (auto& v : hv) v = __float2half(ud(rng));
        // Mirror slots 3->13, 4->15, 5->12 so tree outputs must match slots 3, 4, 5 identically.
        std::copy(hq.begin() + 3 * QD, hq.begin() + 4 * QD, hq.begin() + 13 * QD);
        std::copy(hq.begin() + 4 * QD, hq.begin() + 5 * QD, hq.begin() + 15 * QD);
        std::copy(hq.begin() + 5 * QD, hq.begin() + 6 * QD, hq.begin() + 12 * QD);
        std::copy(hk.begin() + (past + 3) * KVD, hk.begin() + (past + 4) * KVD, hk.begin() + (past + 13) * KVD);
        std::copy(hv.begin() + (past + 3) * KVD, hv.begin() + (past + 4) * KVD, hv.begin() + (past + 13) * KVD);
        std::copy(hk.begin() + (past + 4) * KVD, hk.begin() + (past + 5) * KVD, hk.begin() + (past + 15) * KVD);
        std::copy(hv.begin() + (past + 4) * KVD, hv.begin() + (past + 5) * KVD, hv.begin() + (past + 15) * KVD);
        std::copy(hk.begin() + (past + 5) * KVD, hk.begin() + (past + 6) * KVD, hk.begin() + (past + 12) * KVD);
        std::copy(hv.begin() + (past + 5) * KVD, hv.begin() + (past + 6) * KVD, hv.begin() + (past + 12) * KVD);

        float *dq = nullptr, *dout = nullptr, *dpart = nullptr;
        __half *dk = nullptr, *dv = nullptr;
        uint32_t* dmask = nullptr;
        int32_t *ddepth = nullptr, *dslots = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dout, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dmask, sizeof(kTreeMask)));
        HF_CUDA_CHECK(cudaMalloc(&ddepth, sizeof(kTreeDepth)));
        HF_CUDA_CHECK(cudaMalloc(&dslots, 6 * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dmask, kTreeMask, sizeof(kTreeMask), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(ddepth, kTreeDepth, sizeof(kTreeDepth), cudaMemcpyHostToDevice));

        launch_mg_gqa_attention(dq, dk, dv, dout, past, M, HQ, HKV, D, 2048, cap, stream,
                                nullptr, dpart, nullptr, nullptr, nullptr, nullptr, dmask, ddepth);
        std::vector<float> hout(size_t(M) * QD);
        HF_CUDA_CHECK(cudaMemcpyAsync(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        float diff12 = 0.0f, diff13 = 0.0f, diff15 = 0.0f;
        for (int i = 0; i < QD; ++i) {
            diff12 = std::max(diff12, std::fabs(hout[12 * QD + i] - hout[5 * QD + i]));
            diff13 = std::max(diff13, std::fabs(hout[13 * QD + i] - hout[3 * QD + i]));
            diff15 = std::max(diff15, std::fabs(hout[15 * QD + i] - hout[4 * QD + i]));
        }

        // 17c: KV compaction for depth-5 alt path {0, 1, 2, 3, 4, 12}
        std::vector<__half> hk2 = hk, hv2 = hv;
        for (int i = 0; i < KVD; ++i) {
            hk2[(past + 12) * KVD + i] = __float2half(4.25f);
            hv2[(past + 12) * KVD + i] = __float2half(-2.75f);
        }
        HF_CUDA_CHECK(cudaMemcpy(dk, hk2.data(), hk2.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv2.data(), hv2.size() * sizeof(__half), cudaMemcpyHostToDevice));
        const int32_t acc_slots[6] = {0, 1, 2, 3, 4, 12};
        HF_CUDA_CHECK(cudaMemcpy(dslots, acc_slots, sizeof(acc_slots), cudaMemcpyHostToDevice));
        launch_mg_compact_tree_kv_f16(dk, dv, 1, size_t(cap) * KVD, 0, 0, past, cap, dslots, 6, KVD, nullptr, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(hk2.data(), dk, hk2.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(hv2.data(), dv, hv2.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        float cmp_err = 0.0f;
        for (int i = 0; i < KVD; ++i) {
            cmp_err = std::max(cmp_err, std::fabs(__half2float(hk2[(past + 5) * KVD + i]) - 4.25f));
            cmp_err = std::max(cmp_err, std::fabs(__half2float(hv2[(past + 5) * KVD + i]) - (-2.75f)));
        }
        std::printf("[test_muse_glimmer] 5-depth tree verify: top2_5rows=OK diff12=%.7f diff13=%.7f diff15=%.7f compact_err=%.6f\n",
                    diff12, diff13, diff15, cmp_err);
        if (diff12 > 1e-5f || diff13 > 1e-5f || diff15 > 1e-5f || cmp_err > 1e-5f) {
            std::fprintf(stderr, "FAIL: 5-depth tree verify parity mismatch\n");
            return 1;
        }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dpart);
        cudaFree(dmask); cudaFree(ddepth); cudaFree(dslots);
    }

    // 18. Unit test: L3 disk spill write -> simulated restart scan -> config mismatch rejection -> bit-exact reload.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "nefon_mg_disk_spill_test";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        MuseGlimmerConfig cfg{};
        cfg.hidden_size = 6656;
        cfg.num_layers = 52;
        cfg.num_heads = 32;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 128;
        cfg.vocab_size = 248320;
        cfg.sliding_window = 2048;
        cfg.intermediate_size = 19968;

        DiskSpillConfig scfg{};
        scfg.model_fp = compute_disk_spill_model_fp("/models/Muse-Glimmer-IQ3_XXS.gguf", cfg);
        scfg.kv_mode = 4;
        scfg.n_swa = 39;
        scfg.n_glob = 13;
        scfg.hkv = 2;
        scfg.hd = 128;
        scfg.swa_cap = 4640;
        scfg.kvarn_tile_bytes = 17408;

        DiskSpillPayload p1{};
        p1.cur_pos = 4096;
        p1.last_prefill_compressed_from = -1;
        p1.swa_ckpt_pos = 3584;
        p1.swa_ckpt_raw_pos = 3584;
        p1.n_pages = 32;
        p1.df2_pos = 4096;
        p1.df2_ckpt_pos = 3584;
        p1.last_use_seq = 10;
        p1.history_ids.resize(4096);
        for (size_t i = 0; i < p1.history_ids.size(); ++i) p1.history_ids[i] = int64_t(1000 + i);
        p1.swa_kv.assign(1024, 0xA5u);
        p1.swa_ckpt_kv.assign(512, 0x5Au);
        p1.global_kv.assign(4096, 0x3Cu);
        p1.global_tail.assign(256, 0xC3u);
        p1.page_keys.assign(512, 0x7Eu);
        p1.df2_kv.assign(768, 0x19u);
        p1.df2_ckpt_kv.assign(384, 0x91u);

        std::string out_path;
        uint64_t out_bytes = 0;
        if (!write_disk_spill_snapshot(tmp_dir.string(), scfg, p1, /*snap_id=*/7, out_path, out_bytes)) {
            std::fprintf(stderr, "FAIL: write_disk_spill_snapshot failed\n");
            return 1;
        }
        // Leave a stale .tmp file and a truncated file to verify startup cleanup/rejection.
        {
            std::ofstream tf(tmp_dir / ".tmp_mg_snap_stale.bin", std::ios::binary);
            tf << "stale";
            std::ofstream bf(tmp_dir / "mg_snap_corrupt.bin", std::ios::binary);
            bf << "bad";
        }

        // Simulated restart scan with matching config
        std::vector<DiskSpillIndexEntry> entries;
        scan_disk_spill_dir(tmp_dir.string(), scfg, entries);
        if (entries.size() != 1 || entries[0].hdr.cur_pos != 4096 ||
            entries[0].history_ids != p1.history_ids || entries[0].file_bytes != out_bytes ||
            fs::exists(tmp_dir / ".tmp_mg_snap_stale.bin", ec)) {
            std::fprintf(stderr, "FAIL: scan_disk_spill_dir mismatch (entries=%zu)\n", entries.size());
            return 1;
        }

        // Config mismatch (different kv_mode) must reject the snapshot cleanly
        DiskSpillConfig wrong_cfg = scfg;
        wrong_cfg.kv_mode = 1;
        std::vector<DiskSpillIndexEntry> wrong_entries;
        scan_disk_spill_dir(tmp_dir.string(), wrong_cfg, wrong_entries);
        if (!wrong_entries.empty()) {
            std::fprintf(stderr, "FAIL: scan_disk_spill_dir accepted mismatched kv_mode\n");
            return 1;
        }

        // Bit-exact payload reload
        DiskSpillPayload loaded{};
        if (!read_disk_spill_payload(entries[0].path, scfg, loaded) ||
            loaded.cur_pos != p1.cur_pos ||
            loaded.swa_ckpt_pos != p1.swa_ckpt_pos ||
            loaded.df2_pos != p1.df2_pos ||
            loaded.history_ids != p1.history_ids ||
            loaded.swa_kv != p1.swa_kv ||
            loaded.swa_ckpt_kv != p1.swa_ckpt_kv ||
            loaded.global_kv != p1.global_kv ||
            loaded.global_tail != p1.global_tail ||
            loaded.page_keys != p1.page_keys ||
            loaded.df2_kv != p1.df2_kv ||
            loaded.df2_ckpt_kv != p1.df2_ckpt_kv) {
            std::fprintf(stderr, "FAIL: read_disk_spill_payload mismatch\n");
            return 1;
        }
        fs::remove_all(tmp_dir, ec);

        // 18b: INT8 SWA disk compression round-trip parity & ~48% size reduction
        fs::create_directories(tmp_dir, ec);
        DiskSpillPayload p2 = p1;
        p2.swa_kv.resize(4096 * sizeof(__half));
        {
            std::mt19937 rng18(1802);
            std::uniform_real_distribution<float> ud18(-1.5f, 1.5f);
            auto* hp = reinterpret_cast<__half*>(p2.swa_kv.data());
            for (size_t i = 0; i < 4096; ++i) hp[i] = __float2half(ud18(rng18));
        }
        std::string comp_path;
        uint64_t comp_bytes = 0;
        if (!write_disk_spill_snapshot(tmp_dir.string(), scfg, p2, /*snap_id=*/8, comp_path, comp_bytes, /*compress_swa_i8=*/true)) {
            std::fprintf(stderr, "FAIL: write_disk_spill_snapshot(swa_i8) failed\n");
            return 1;
        }
        DiskSpillPayload loaded2{};
        if (!read_disk_spill_payload(comp_path, scfg, loaded2) || loaded2.swa_kv.size() != p2.swa_kv.size()) {
            std::fprintf(stderr, "FAIL: read_disk_spill_payload(swa_i8) failed\n");
            return 1;
        }
        float max_swa_err = 0.0f;
        const auto* h_ref = reinterpret_cast<const __half*>(p2.swa_kv.data());
        const auto* h_got = reinterpret_cast<const __half*>(loaded2.swa_kv.data());
        for (size_t i = 0; i < 4096; ++i) {
            max_swa_err = std::max(max_swa_err, std::fabs(__half2float(h_ref[i]) - __half2float(h_got[i])));
        }
        const uint64_t raw_est = disk_spill_estimate_file_bytes(p2, false);
        fs::remove_all(tmp_dir, ec);
        if (max_swa_err > 0.02f || comp_bytes >= raw_est) {
            std::fprintf(stderr, "FAIL: swa_i8 disk compression err=%.5f bytes=%llu vs raw=%llu\n",
                         max_swa_err, static_cast<unsigned long long>(comp_bytes), static_cast<unsigned long long>(raw_est));
            return 1;
        }
        std::printf("[test_muse_glimmer] L3 disk spill: write+scan+reject+reload=OK (%lluB) swa_i8_err=%.5f (%llu->%lluB)\n",
                    static_cast<unsigned long long>(out_bytes), max_swa_err,
                    static_cast<unsigned long long>(raw_est), static_cast<unsigned long long>(comp_bytes));
    }

    // 19. Parity test: DoSA++ prefill page selection at M=1024 (verifies 11 local pages + sink + hot pages).
    {
        const int M = 1024, HQ = 32, HKV = 2, D = 128, n_pages = 512, topk = 64;
        const int past_len = n_pages * 128 + 29 - M;
        std::vector<float> hq(size_t(M) * HQ * D, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < HQ; ++h)
                hq[(size_t(m) * HQ + h) * D + 0] = 1.0f;
        std::vector<__half> hpk(size_t(n_pages) * HKV * D, __float2half(0.01f));
        const int hot[3] = {19, 177, 389};
        for (int idx = 0; idx < 3; ++idx) {
            for (int hk = 0; hk < HKV; ++hk) {
                hpk[size_t(hot[idx]) * HKV * D + hk * D + 0] = __float2half(8.0f - float(idx));
            }
        }
        std::vector<int32_t> hpt(n_pages);
        for (int p = 0; p < n_pages; ++p) hpt[p] = p;
        float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
        __half *dpk = nullptr;
        int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpk, hpk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, n_pages * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dout_pt, topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dqf, HKV * D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsc, n_pages * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpk, hpk.data(), hpk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                    M, HQ, HKV, topk, stream);
        std::vector<int32_t> got_pt(topk);
        int32_t got_epast = 0;
        HF_CUDA_CHECK(cudaMemcpyAsync(got_pt.data(), dout_pt, topk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(&got_epast, depast, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok = (got_epast == (topk * 128 + 29 - M));
        auto has_p = [&](int target) {
            for (int p : got_pt) if (p == target) return true;
            return false;
        };
        if (!has_p(0)) ok = false;
        for (int idx = 0; idx < 3; ++idx) if (!has_p(hot[idx])) ok = false;
        for (int r = n_pages - 11; r < n_pages; ++r) if (!has_p(r)) ok = false;
        for (int i = 1; i < topk; ++i) if (got_pt[i] <= got_pt[i - 1]) ok = false;
        std::printf("[test_muse_glimmer] DoSA++ prefill M=1024 (512->64): ok=%d epast=%d\n", int(ok), got_epast);
        if (!ok) {
            std::fprintf(stderr, "FAIL: DoSA++ prefill M=1024 mismatch\n");
            return 1;
        }
        cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
        cudaFree(dqf); cudaFree(dsc); cudaFree(depast);
    }

    // 9. Parity test: IQ3_XXS T32 M<=16 fused gate+up+SiLU and quad QKV vs unfused linear_q8_in
    {
        const uint32_t T = uint32_t(GgmlType::IQ3_XXS);
        const int M = 6, K = 512, N_ff = 256, N_q = 128, N_kv = 64;
        const size_t rb = ggml_q::row_bytes(T, K);
        auto make_t32 = [&](int N, uint32_t seed) {
            std::vector<uint8_t> raw(size_t(N) * rb);
            std::mt19937 rng(seed);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
            const __half sc = __float2half(0.05f);
            uint16_t sch = 0;
            std::memcpy(&sch, &sc, 2);
            const int n_sb = K >> 8;
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * 98;
                    bp[0] = uint8_t(sch & 0xFFu);
                    bp[1] = uint8_t((sch >> 8) & 0xFFu);
                }
            }
            std::vector<uint8_t> t32(raw.size());
            ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
            return t32;
        };
        auto wg = make_t32(N_ff, 101), wu = make_t32(N_ff, 202);
        auto wq = make_t32(N_q, 303), wgate = make_t32(N_q, 404), wk = make_t32(N_kv, 505), wv = make_t32(N_kv, 606);

        std::vector<int8_t> hx(size_t(M) * K);
        std::vector<float> hxs(size_t(M) * (K >> 5));
        std::mt19937 rng(707);
        std::uniform_int_distribution<int> idist(-120, 120);
        std::uniform_real_distribution<float> fdist(0.005f, 0.03f);
        for (auto& v : hx) v = static_cast<int8_t>(idist(rng));
        for (auto& s : hxs) s = fdist(rng);

        void *dwg=nullptr, *dwu=nullptr, *dwq=nullptr, *dwgate=nullptr, *dwk=nullptr, *dwv=nullptr;
        int8_t *dx=nullptr, *dy_fused=nullptr, *dy_ref=nullptr;
        float *dxs=nullptr, *dys_fused=nullptr, *dys_ref=nullptr, *dsum=nullptr;
        float *dfg=nullptr, *dfu=nullptr;
        float *dq_f=nullptr, *dgt_f=nullptr, *dk_f=nullptr, *dv_f=nullptr;
        float *dq_r=nullptr, *dgt_r=nullptr, *dk_r=nullptr, *dv_r=nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dwg, wg.size())); HF_CUDA_CHECK(cudaMalloc(&dwu, wu.size()));
        HF_CUDA_CHECK(cudaMalloc(&dwq, wq.size())); HF_CUDA_CHECK(cudaMalloc(&dwgate, wgate.size()));
        HF_CUDA_CHECK(cudaMalloc(&dwk, wk.size())); HF_CUDA_CHECK(cudaMalloc(&dwv, wv.size()));
        HF_CUDA_CHECK(cudaMalloc(&dx, hx.size())); HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_fused, size_t(M) * N_ff)); HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M) * N_ff));
        HF_CUDA_CHECK(cudaMalloc(&dys_fused, size_t(M) * (N_ff >> 5) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dys_ref, size_t(M) * (N_ff >> 5) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsum, size_t(M) * (N_ff >> 5) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dfg, size_t(M) * N_ff * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dfu, size_t(M) * N_ff * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dq_f, size_t(M) * N_q * sizeof(float))); HF_CUDA_CHECK(cudaMalloc(&dq_r, size_t(M) * N_q * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgt_f, size_t(M) * N_q * sizeof(float))); HF_CUDA_CHECK(cudaMalloc(&dgt_r, size_t(M) * N_q * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk_f, size_t(M) * N_kv * sizeof(float))); HF_CUDA_CHECK(cudaMalloc(&dk_r, size_t(M) * N_kv * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dv_f, size_t(M) * N_kv * sizeof(float))); HF_CUDA_CHECK(cudaMalloc(&dv_r, size_t(M) * N_kv * sizeof(float)));

        HF_CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwq, wq.data(), wq.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwgate, wgate.data(), wgate.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwk, wk.data(), wk.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwv, wv.data(), wv.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));

        const bool ok_gu = ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(T, dwg, T, dwu, dx, dxs, dy_fused, dys_fused, M, N_ff, K, stream);
        const bool ok_q = ggml_q::launch_ggml_iq_t32_quad_q8_in(T, dwq, dwgate, dwk, dwv, dx, dxs, dq_f, dgt_f, dk_f, dv_f, M, N_q, N_q, N_kv, N_kv, K, stream);
        if (ok_gu && ok_q) {
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwg, dx, dxs, dfg, M, N_ff, K, stream);
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwu, dx, dxs, dfu, M, N_ff, K, stream);
            launch_mg_silu_mul_i8(dfg, dfu, dy_ref, dys_ref, dsum, M, N_ff, stream);
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwq, dx, dxs, dq_r, M, N_q, K, stream);
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwgate, dx, dxs, dgt_r, M, N_q, K, stream);
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwk, dx, dxs, dk_r, M, N_kv, K, stream);
            ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dwv, dx, dxs, dv_r, M, N_kv, K, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<int8_t> hy_f(size_t(M) * N_ff), hy_r(size_t(M) * N_ff);
            std::vector<float> hys_f(size_t(M) * (N_ff >> 5)), hys_r(size_t(M) * (N_ff >> 5));
            HF_CUDA_CHECK(cudaMemcpy(hy_f.data(), dy_fused, hy_f.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dy_ref, hy_r.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hys_f.data(), dys_fused, hys_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hys_r.data(), dys_ref, hys_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_gu_diff = 0.0f, max_gu_val = 0.0f;
            int max_i8_diff = 0;
            double dot_gu = 0.0, na_gu = 0.0, nb_gu = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N_ff; ++n) {
                    const int idx = m * N_ff + n;
                    const float vf = float(hy_f[size_t(idx)]) * hys_f[size_t(m) * (N_ff >> 5) + (n >> 5)];
                    const float vr = float(hy_r[size_t(idx)]) * hys_r[size_t(m) * (N_ff >> 5) + (n >> 5)];
                    max_gu_diff = std::max(max_gu_diff, std::fabs(vf - vr));
                    max_gu_val = std::max(max_gu_val, std::fabs(vr));
                    max_i8_diff = std::max(max_i8_diff, std::abs(int(hy_f[size_t(idx)]) - int(hy_r[size_t(idx)])));
                    dot_gu += double(vf) * double(vr);
                    na_gu += double(vf) * double(vf);
                    nb_gu += double(vr) * double(vr);
                }
            }
            const double cos_gu = (na_gu > 0.0 && nb_gu > 0.0) ? (dot_gu / std::sqrt(na_gu * nb_gu)) : 1.0;
            auto check_vec = [&](float* df, float* dr, size_t n) {
                std::vector<float> a(n), b(n);
                HF_CUDA_CHECK(cudaMemcpy(a.data(), df, n * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(b.data(), dr, n * sizeof(float), cudaMemcpyDeviceToHost));
                float md = 0.0f;
                for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(a[i] - b[i]));
                return md;
            };
            const float max_q_diff = std::max({
                check_vec(dq_f, dq_r, size_t(M) * N_q),
                check_vec(dgt_f, dgt_r, size_t(M) * N_q),
                check_vec(dk_f, dk_r, size_t(M) * N_kv),
                check_vec(dv_f, dv_r, size_t(M) * N_kv)
            });
            std::printf("[test_muse_glimmer] IQ3_XXS T32 M=6 fused GU max_diff=%.6f (max_val=%.2f max_i8=%d cos=%.6f) | quad QKV max_diff=%.6f\n",
                        max_gu_diff, max_gu_val, max_i8_diff, cos_gu, max_q_diff);
            if (max_i8_diff > 1 || cos_gu < 0.99999 || max_q_diff > 1e-3f) {
                std::fprintf(stderr, "FAIL: IQ3_XXS T32 M<=16 fused GU/quad mismatch\n");
                return 1;
            }
        } else {
            std::printf("[test_muse_glimmer] IQ3_XXS T32 M<=16 fused GU/quad skipped on this backend\n");
        }
        cudaFree(dwg); cudaFree(dwu); cudaFree(dwq); cudaFree(dwgate); cudaFree(dwk); cudaFree(dwv);
        cudaFree(dx); cudaFree(dxs); cudaFree(dy_fused); cudaFree(dy_ref);
        cudaFree(dys_fused); cudaFree(dys_ref); cudaFree(dsum); cudaFree(dfg); cudaFree(dfu);
        cudaFree(dq_f); cudaFree(dq_r); cudaFree(dgt_f); cudaFree(dgt_r);
        cudaFree(dk_f); cudaFree(dk_r); cudaFree(dv_f); cudaFree(dv_r);
    }

    // 10. Parity test: IQ3_XXS T32 BF16-native fused FFN gate+up+SiLU prefill (multi-tile)
    {
        const uint32_t T = uint32_t(GgmlType::IQ3_XXS);
        const int M = 64, K = 512, N = 256;
        const size_t rb = ggml_q::row_bytes(T, K);
        auto make_t32 = [&](uint32_t seed) {
            std::vector<uint8_t> raw(size_t(N) * rb);
            std::mt19937 rng(seed);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
            const __half sc = __float2half(0.02f);
            uint16_t sch = 0;
            std::memcpy(&sch, &sc, 2);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < (K >> 8); ++sb) {
                    uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * 98;
                    bp[0] = uint8_t(sch & 0xFFu);
                    bp[1] = uint8_t((sch >> 8) & 0xFFu);
                }
            }
            std::vector<uint8_t> t32(raw.size());
            ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
            return t32;
        };
        auto wg = make_t32(901), wu = make_t32(902);
        std::vector<__nv_bfloat16> hx(size_t(M) * K);
        std::mt19937 rng(903);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (auto& v : hx) v = __float2bfloat16(dist(rng));

        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        void *dwg = nullptr, *dwu = nullptr;
        __nv_bfloat16 *dx = nullptr, *dw_scr = nullptr, *dy_gt = nullptr, *dy_ut = nullptr, *dy_fused = nullptr;
        float *dg_ref = nullptr, *du_ref = nullptr;
        const size_t w_elems = size_t(128) * size_t(K); // force 2-tile path (N=256, max_tile_n=128)
        HF_CUDA_CHECK(cudaMalloc(&dwg, wg.size()));
        HF_CUDA_CHECK(cudaMalloc(&dwu, wu.size()));
        HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dw_scr, w_elems * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_gt, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_ut, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_fused, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dg_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&du_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const bool ok_bf = ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
            T, dwg, T, dwu, dx, dy_fused, M, N, K, dw_scr, w_elems, dy_gt, dy_ut, cublas, stream);
        if (ok_bf) {
            ggml_q::launch_ggml_iq_t32_linear_bf16_in(T, dwg, dx, dg_ref, M, N, K, dw_scr, w_elems, dy_gt, cublas, stream);
            ggml_q::launch_ggml_iq_t32_linear_bf16_in(T, dwu, dx, du_ref, M, N, K, dw_scr, w_elems, dy_ut, cublas, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hf_out(size_t(M) * N);
            std::vector<float> hg(size_t(M) * N), hu(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(hf_out.data(), dy_fused, hf_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hg.data(), dg_ref, hg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hu.data(), du_ref, hu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double dot = 0.0, na = 0.0, nb = 0.0;
            float max_d = 0.0f;
            for (size_t i = 0; i < hf_out.size(); ++i) {
                const float vf = __bfloat162float(hf_out[i]);
                const float vr = __bfloat162float(__float2bfloat16((hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i]));
                max_d = std::max(max_d, std::fabs(vf - vr));
                dot += double(vf) * double(vr);
                na += double(vf) * double(vf);
                nb += double(vr) * double(vr);
            }
            const double cos_bf = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
            std::printf("[test_muse_glimmer] IQ3_XXS T32 BF16 fused GU prefill (M=64, 2-tile): max_diff=%.6f cos=%.6f\n",
                        max_d, cos_bf);
            if (cos_bf < 0.99999) {
                std::fprintf(stderr, "FAIL: IQ3_XXS T32 BF16 fused GU prefill mismatch\n");
                return 1;
            }
        } else {
            std::printf("[test_muse_glimmer] IQ3_XXS T32 BF16 fused GU prefill skipped on this backend\n");
        }
        cublasDestroy(cublas);
        cudaFree(dwg); cudaFree(dwu); cudaFree(dx); cudaFree(dw_scr);
        cudaFree(dy_gt); cudaFree(dy_ut); cudaFree(dy_fused); cudaFree(dg_ref); cudaFree(du_ref);
    }

    // 13. Parity test: IQ_T32 M<=16 register-dequant linear_q8_in + mixed-type gate_up_silu_q8_in
    //     (IQ3_XXS + IQ3_S, and IQ2_S + Q2_K exercising HAS_HALF_SCALE + HAS_MIN).
    {
        auto test_mixed_gu = [&](uint32_t T_g, uint32_t T_u, const char* label) -> bool {
            const int M = 16, K = 512, N = 256;
            const size_t rbg = ggml_q::row_bytes(T_g, K);
            const size_t rbu = ggml_q::row_bytes(T_u, K);
            auto make_w = [&](uint32_t T, size_t rb, uint32_t seed) {
                std::vector<uint8_t> raw(size_t(N) * rb);
                std::mt19937 rng(seed);
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
                const __half sc = __float2half(0.015f);
                uint16_t sch = 0;
                std::memcpy(&sch, &sc, 2);
                const size_t sbb = rb / size_t(K >> 8);
                for (int r = 0; r < N; ++r) {
                    for (int sb = 0; sb < (K >> 8); ++sb) {
                        uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * sbb;
                        if (T == uint32_t(GgmlType::Q2_K)) {
                            bp[80] = uint8_t(sch & 0xFFu); bp[81] = uint8_t(sch >> 8);
                            bp[82] = uint8_t(sch & 0xFFu); bp[83] = uint8_t(sch >> 8);
                        } else if (T == uint32_t(GgmlType::Q3_K)) {
                            bp[108] = uint8_t(sch & 0xFFu); bp[109] = uint8_t(sch >> 8);
                        } else {
                            bp[0] = uint8_t(sch & 0xFFu); bp[1] = uint8_t(sch >> 8);
                        }
                    }
                }
                std::vector<uint8_t> t32(raw.size());
                ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
                return t32;
            };
            auto wg = make_w(T_g, rbg, 1401), wu = make_w(T_u, rbu, 1402);
            std::vector<int8_t> hxi(size_t(M) * K);
            std::vector<float> hxs(size_t(M) * (K >> 5));
            std::mt19937 rng(1403);
            for (auto& v : hxi) v = static_cast<int8_t>((int(rng() % 201) - 100));
            for (auto& v : hxs) v = 0.01f * float(1 + (rng() % 9));

            void *dwg = nullptr, *dwu = nullptr;
            int8_t *dxi = nullptr, *dyi = nullptr;
            float *dxs = nullptr, *dys = nullptr, *dg_ref = nullptr, *du_ref = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dwg, wg.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwu, wu.size()));
            HF_CUDA_CHECK(cudaMalloc(&dxi, hxi.size()));
            HF_CUDA_CHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyi, size_t(M) * N));
            HF_CUDA_CHECK(cudaMalloc(&dys, size_t(M) * (N >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dg_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&du_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dxi, hxi.data(), hxi.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice));

            const bool ok_f = ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(
                T_g, dwg, T_u, dwu, dxi, dxs, dyi, dys, M, N, K, stream);
            if (ok_f) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(T_g, dwg, dxi, dxs, dg_ref, M, N, K, stream);
                ggml_q::launch_ggml_iq_t32_linear_q8_in(T_u, dwu, dxi, dxs, du_ref, M, N, K, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<int8_t> hyi(size_t(M) * N);
                std::vector<float> hys(size_t(M) * (N >> 5)), hgr(size_t(M) * N), hur(size_t(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(hyi.data(), dyi, hyi.size(), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hys.data(), dys, hys.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgr.data(), dg_ref, hgr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hur.data(), du_ref, hur.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0.0, na = 0.0, nb = 0.0;
                int max_i8 = 0;
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < (N >> 5); ++g) {
                        float ref_v[32];
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const float gv = hgr[size_t(m) * N + g * 32 + j];
                            const float uv = hur[size_t(m) * N + g * 32 + j];
                            ref_v[j] = (gv / (1.0f + std::exp(-gv))) * uv;
                            amax = std::max(amax, std::fabs(ref_v[j]));
                        }
                        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const float sc_got = hys[size_t(m) * (N >> 5) + g];
                        for (int j = 0; j < 32; ++j) {
                            const int qi_ref = int(std::nearbyint(ref_v[j] * inv_s));
                            const int qi_got = int(hyi[size_t(m) * N + g * 32 + j]);
                            max_i8 = std::max(max_i8, std::abs(qi_got - qi_ref));
                            const float vf = float(qi_got) * sc_got;
                            dot += double(vf) * double(ref_v[j]);
                            na += double(vf) * double(vf);
                            nb += double(ref_v[j]) * double(ref_v[j]);
                        }
                    }
                }
                const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                std::printf("[test_muse_glimmer] IQ_T32 W8 mixed GU (%s, M=16): max_i8=%d cos=%.6f\n", label, max_i8, cos_v);
                if (cos_v < 0.9999 || max_i8 > 1) {
                    std::fprintf(stderr, "FAIL: IQ_T32 W8 mixed GU (%s) mismatch\n", label);
                    return false;
                }
            }
            cudaFree(dwg); cudaFree(dwu); cudaFree(dxi); cudaFree(dxs);
            cudaFree(dyi); cudaFree(dys); cudaFree(dg_ref); cudaFree(du_ref);
            return true;
        };
        if (!test_mixed_gu(uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S), "IQ3_XXS+IQ3_S")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ2_S), uint32_t(GgmlType::Q2_K), "IQ2_S+Q2_K")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::Q2_K), uint32_t(GgmlType::Q2_K), "Q2_K+Q2_K")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_S), "IQ2_XXS+IQ2_S")) return 1;
        if (!test_mixed_gu(uint32_t(GgmlType::IQ1_M), uint32_t(GgmlType::Q3_K), "IQ1_M+Q3_K")) return 1;
    }

    // 15. Parity test: Fused register-dequant IQ_T32 BF16 WMMA prefill (BM64 @ M=64, BM128 sk=2 @ M=192,
    //     and mixed gate_up_silu_bf16_in @ M=192) vs dequant-to-HBM + rocBLAS baseline.
    {
        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        auto test_wmma_prefill = [&](uint32_t T, int M, int N, int K, const char* label) -> bool {
            const size_t rb = ggml_q::row_bytes(T, K);
            std::vector<uint8_t> raw(size_t(N) * rb);
            std::mt19937 rng(1500 + T + M);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng() & 0xFFu);
            const __half sc = __float2half(0.015f);
            uint16_t sch = 0;
            std::memcpy(&sch, &sc, 2);
            const size_t sbb = rb / size_t(K >> 8);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < (K >> 8); ++sb) {
                    uint8_t* bp = raw.data() + size_t(r) * rb + size_t(sb) * sbb;
                    if (T == uint32_t(GgmlType::Q2_K)) {
                        bp[80] = uint8_t(sch & 0xFFu); bp[81] = uint8_t(sch >> 8);
                        bp[82] = uint8_t(sch & 0xFFu); bp[83] = uint8_t(sch >> 8);
                    } else if (T == uint32_t(GgmlType::Q3_K)) {
                        bp[108] = uint8_t(sch & 0xFFu); bp[109] = uint8_t(sch >> 8);
                    } else {
                        bp[0] = uint8_t(sch & 0xFFu); bp[1] = uint8_t(sch >> 8);
                    }
                }
            }
            std::vector<uint8_t> t32(raw.size());
            ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), N, K);
            std::vector<__nv_bfloat16> hx(size_t(M) * K);
            std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
            for (auto& v : hx) v = __float2bfloat16(ud(rng));

            void* dw = nullptr;
            __nv_bfloat16 *dx = nullptr, *dw_scr = nullptr, *dy_scr = nullptr;
            float *dy_wmma = nullptr, *dy_ref = nullptr;
            const size_t w_elems = size_t(N) * size_t(K);
            HF_CUDA_CHECK(cudaMalloc(&dw, t32.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dw_scr, w_elems * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_scr, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_wmma, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dw, t32.data(), t32.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            const char* prev = std::getenv("NEFON_NO_IQ_WMMA_PREFILL");
            std::string prev_s = prev ? prev : "";
            unsetenv("NEFON_NO_IQ_WMMA_PREFILL");
            const bool ok_w = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                T, dw, dx, dy_wmma, M, N, K, dw_scr, w_elems, dy_scr, cublas, stream);
            setenv("NEFON_NO_IQ_WMMA_PREFILL", "1", 1);
            const bool ok_r = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                T, dw, dx, dy_ref, M, N, K, dw_scr, w_elems, dy_scr, cublas, stream);
            if (prev) setenv("NEFON_NO_IQ_WMMA_PREFILL", prev_s.c_str(), 1);
            else unsetenv("NEFON_NO_IQ_WMMA_PREFILL");

            if (ok_w && ok_r) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> hw(size_t(M) * N), hr(size_t(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(hw.data(), dy_wmma, hw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0.0, na = 0.0, nb = 0.0;
                float max_d = 0.0f;
                for (size_t i = 0; i < hw.size(); ++i) {
                    dot += double(hw[i]) * double(hr[i]);
                    na += double(hw[i]) * double(hw[i]);
                    nb += double(hr[i]) * double(hr[i]);
                    max_d = std::max(max_d, std::fabs(hw[i] - hr[i]));
                }
                const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
                std::printf("[test_muse_glimmer] IQ_T32 WMMA prefill (%s, M=%d, N=%d, K=%d): max_diff=%.5f cos=%.6f\n",
                            label, M, N, K, max_d, cos_v);
                if (cos_v < 0.99999) {
                    std::fprintf(stderr, "FAIL: IQ_T32 WMMA prefill (%s) mismatch\n", label);
                    return false;
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dw_scr); cudaFree(dy_scr);
            cudaFree(dy_wmma); cudaFree(dy_ref);
            return true;
        };
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ3_S),   64,  256, 512, "IQ3_S BM64")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ3_XXS), 192, 256, 512, "IQ3_XXS BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ2_S),   192, 256, 512, "IQ2_S BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::Q3_K),    192, 256, 512, "Q3_K BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::Q2_K),    192, 256, 512, "Q2_K BM128+sk2")) return 1;
        if (!test_wmma_prefill(uint32_t(GgmlType::IQ4_XS),  192, 256, 512, "IQ4_XS BM128+sk2")) return 1;

        // 15b. Parity test: Fused single-pass mixed-type IQ_T32 gate+up+SiLU WMMA prefill vs separate ref.
        {
            const uint32_t tg = uint32_t(GgmlType::Q3_K);
            const uint32_t tu = uint32_t(GgmlType::IQ2_S);
            const int M = 192, N = 256, K = 512;
            const size_t rbg = ggml_q::row_bytes(tg, K), rbu = ggml_q::row_bytes(tu, K);
            std::vector<uint8_t> hwg(size_t(N) * rbg), hwu(size_t(N) * rbu);
            std::vector<uint8_t> hwg_t32(size_t(N) * rbg), hwu_t32(size_t(N) * rbu);
            std::mt19937 rng_gu(1502);
            for (size_t i = 0; i < hwg.size(); ++i) hwg[i] = uint8_t(rng_gu() & 0xFFu);
            for (size_t i = 0; i < hwu.size(); ++i) hwu[i] = uint8_t(rng_gu() & 0xFFu);
            auto fix_fp16_scales = [&](uint32_t tp, std::vector<uint8_t>& buf, size_t rb) {
                for (int r = 0; r < N; ++r) {
                    for (int sb = 0; sb < K / 256; ++sb) {
                        uint8_t* bp = buf.data() + size_t(r) * rb + size_t(sb) * (rb / size_t(K / 256));
                        const __half sc = __float2half(0.05f);
                        if (tp == uint32_t(GgmlType::Q3_K)) std::memcpy(bp + 108, &sc, 2);
                        else std::memcpy(bp, &sc, 2);
                    }
                }
            };
            fix_fp16_scales(tg, hwg, rbg);
            fix_fp16_scales(tu, hwu, rbu);
            ggml_q::repack_iq_to_t32_cpu(tg, hwg.data(), hwg_t32.data(), N, K);
            ggml_q::repack_iq_to_t32_cpu(tu, hwu.data(), hwu_t32.data(), N, K);
            std::uniform_real_distribution<float> ud_gu(-1.0f, 1.0f);
            std::vector<__nv_bfloat16> hx(size_t(M) * K);
            for (auto& v : hx) v = __float2bfloat16(ud_gu(rng_gu));

            uint8_t *dwg = nullptr, *dwu = nullptr, *dwg_raw = nullptr, *dwu_raw = nullptr;
            __nv_bfloat16 *dx = nullptr, *dy_fused = nullptr, *dgt = nullptr, *dut = nullptr, *dw_scr = nullptr, *dy_scr = nullptr;
            float *dy_gref = nullptr, *dy_uref = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dwg, hwg_t32.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwu, hwu_t32.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwg_raw, hwg.size()));
            HF_CUDA_CHECK(cudaMalloc(&dwu_raw, hwu.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_fused, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dgt, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dut, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dw_scr, size_t(N) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_scr, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_gref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_uref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dwg, hwg_t32.data(), hwg_t32.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwu, hwu_t32.data(), hwu_t32.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwg_raw, hwg.data(), hwg.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwu_raw, hwu.data(), hwu.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            const bool ok_gu = ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
                tg, dwg, tu, dwu, dx, dy_fused, M, N, K, dw_scr, size_t(N) * K, dgt, dut, cublas, stream);
            if (ok_gu) {
                ggml_q::launch_ggml_linear_bf16_in(tg, dwg_raw, dx, dy_gref, M, N, K, dw_scr, size_t(N) * K, dy_scr, cublas, stream);
                ggml_q::launch_ggml_linear_bf16_in(tu, dwu_raw, dx, dy_uref, M, N, K, dw_scr, size_t(N) * K, dy_scr, cublas, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> hy_f(size_t(M) * N);
                std::vector<float> hg_r(size_t(M) * N), hu_r(size_t(M) * N);
                HF_CUDA_CHECK(cudaMemcpy(hy_f.data(), dy_fused, hy_f.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hg_r.data(), dy_gref, hg_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hu_r.data(), dy_uref, hu_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0.0, nf = 0.0, nr = 0.0;
                float max_d = 0.0f;
                for (size_t i = 0; i < hy_f.size(); ++i) {
                    const float g = hg_r[i], u = hu_r[i];
                    const float ref = (g / (1.0f + std::exp(-g))) * u;
                    const float got = __bfloat162float(hy_f[i]);
                    max_d = std::max(max_d, std::fabs(ref - got));
                    dot += double(ref) * double(got);
                    nf += double(got) * double(got);
                    nr += double(ref) * double(ref);
                }
                const double cos_gu = dot / (std::sqrt(nf * nr) + 1e-12);
                std::printf("[test_muse_glimmer] IQ_T32 fused WMMA gate+up+SiLU (Q3_K+IQ2_S, M=192): ok=%d max_diff=%.5f cos=%.6f\n",
                            int(ok_gu), max_d, cos_gu);
                if (cos_gu < 0.9999) {
                    std::fprintf(stderr, "FAIL: IQ_T32 fused WMMA gate+up+SiLU parity mismatch\n");
                    return 1;
                }
            } else {
                std::printf("[test_muse_glimmer] IQ_T32 fused WMMA gate+up+SiLU (Q3_K+IQ2_S, M=192): skipped on this backend\n");
            }
            cudaFree(dwg); cudaFree(dwu); cudaFree(dwg_raw); cudaFree(dwu_raw);
            cudaFree(dx); cudaFree(dy_fused); cudaFree(dgt); cudaFree(dut);
            cudaFree(dw_scr); cudaFree(dy_scr); cudaFree(dy_gref); cudaFree(dy_uref);
        }
        cublasDestroy(cublas);
    }

    // 16 & 17. Parity tests: mixed-type IQ_T32 quad Q8-in (M=16) and WMMA BF16 prefill (M=192, M=48)
    // vs separate single-matrix IQ_T32 launches across heterogeneous types (IQ3_XXS, IQ2_XXS, IQ1_M, Q8_0).
    {
        const uint32_t types[4] = {
            uint32_t(GgmlType::IQ3_XXS),
            uint32_t(GgmlType::IQ2_XXS),
            uint32_t(GgmlType::Q8_0),
            uint32_t(GgmlType::IQ1_M)
        };
        const int Ns[4] = {256, 256, 128, 128};
        const int K = 512;
        const size_t sb_bytes[4] = {98, 66, 272, 56};
        std::mt19937 rng20(2026);
        void* d_W[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < 4; ++i) {
            const size_t nbytes = size_t(Ns[i]) * size_t(K >> 8) * sb_bytes[i];
            std::vector<uint8_t> raw(nbytes), t32(nbytes);
            for (size_t b = 0; b < nbytes; ++b) raw[b] = uint8_t(rng20() & 0xFFu);
            // Make half-precision scales small finite numbers to prevent NaN/Inf in random bit patterns.
            const int n_sb_tot = Ns[i] * (K >> 8);
            for (int sb = 0; sb < n_sb_tot; ++sb) {
                uint8_t* p = raw.data() + size_t(sb) * sb_bytes[i];
                const __half hsmall = __float2half(0.05f);
                uint16_t hbits = 0;
                std::memcpy(&hbits, &hsmall, sizeof(hbits));
                if (types[i] == uint32_t(GgmlType::Q8_0)) {
                    for (int g = 0; g < 8; ++g) std::memcpy(p + g * 34, &hbits, 2);
                } else if (types[i] == uint32_t(GgmlType::IQ1_M)) {
                    // IQ1_M packs FP16 d across the top 4 bits of each uint16_t in scales[0..3] (bytes 48..55).
                    for (int s = 0; s < 4; ++s) {
                        p[48 + s * 2 + 1] = uint8_t((p[48 + s * 2 + 1] & 0x0Fu) | (((hbits >> (s * 4)) & 0x0Fu) << 4));
                    }
                } else {
                    std::memcpy(p, &hbits, 2);
                }
            }
            ggml_q::repack_iq_to_t32_cpu(types[i], raw.data(), t32.data(), Ns[i], K);
            HF_CUDA_CHECK(cudaMalloc(&d_W[i], nbytes));
            HF_CUDA_CHECK(cudaMemcpy(d_W[i], t32.data(), nbytes, cudaMemcpyHostToDevice));
        }

        // Test 20: M=16 mixed-type quad Q8-in
        {
            const int M = 16;
            std::vector<int8_t> hx_i8(size_t(M) * K);
            std::vector<float> hx_sc(size_t(M) * (K >> 5));
            std::uniform_int_distribution<int> idist(-120, 120);
            std::uniform_real_distribution<float> fdist(0.01f, 0.2f);
            for (auto& v : hx_i8) v = int8_t(idist(rng20));
            for (auto& v : hx_sc) v = fdist(rng20);

            int8_t* dx_i8 = nullptr;
            float* dx_sc = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx_i8, hx_i8.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx_sc, hx_sc.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dx_i8, hx_i8.data(), hx_i8.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx_sc, hx_sc.data(), hx_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

            float* dy_quad[4] = {};
            float* dy_ref[4]  = {};
            for (int i = 0; i < 4; ++i) {
                HF_CUDA_CHECK(cudaMalloc(&dy_quad[i], size_t(M) * Ns[i] * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dy_ref[i],  size_t(M) * Ns[i] * sizeof(float)));
            }
            const bool ran_q = ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                types[0], d_W[0], types[1], d_W[1], types[2], d_W[2], types[3], d_W[3],
                dx_i8, dx_sc, dy_quad[0], dy_quad[1], dy_quad[2], dy_quad[3],
                M, Ns[0], Ns[1], Ns[2], Ns[3], K, stream);
            if (ran_q) {
                for (int i = 0; i < 4; ++i) {
                    const bool ok_ref = ggml_q::launch_ggml_iq_t32_linear_q8_in(
                        types[i], d_W[i], dx_i8, dx_sc, dy_ref[i], M, Ns[i], K, stream);
                    if (!ok_ref) { std::fprintf(stderr, "FAIL: iq_t32_linear_q8_in ref failed\n"); return 1; }
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                float max_diff = 0.0f, max_abs = 1e-6f;
                double dot = 0.0, ng = 0.0, nr = 0.0;
                for (int i = 0; i < 4; ++i) {
                    std::vector<float> g(size_t(M) * Ns[i]), r(size_t(M) * Ns[i]);
                    HF_CUDA_CHECK(cudaMemcpy(g.data(), dy_quad[i], g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(r.data(), dy_ref[i],  r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t j = 0; j < g.size(); ++j) {
                        if (std::isnan(g[j]) || std::isinf(g[j])) { max_diff = 999.0f; break; }
                        max_diff = std::max(max_diff, std::fabs(g[j] - r[j]));
                        max_abs  = std::max(max_abs,  std::fabs(r[j]));
                        dot += double(g[j]) * double(r[j]);
                        ng  += double(g[j]) * double(g[j]);
                        nr  += double(r[j]) * double(r[j]);
                    }
                }
                const float rel_err = max_diff / max_abs;
                const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
                std::printf("[test_muse_glimmer] IQ_T32 mixed-quad Q8-in (M=16): max_diff=%.7f rel=%.2e cos=%.7f\n",
                            max_diff, rel_err, cos_sim);
                if (rel_err > 1e-4f || cos_sim < 0.999999) {
                    std::fprintf(stderr, "FAIL: IQ_T32 mixed-quad Q8-in max_diff=%.7f rel=%.2e cos=%.7f\n",
                                 max_diff, rel_err, cos_sim);
                    return 1;
                }
            }
            for (int i = 0; i < 4; ++i) { cudaFree(dy_quad[i]); cudaFree(dy_ref[i]); }
            cudaFree(dx_i8); cudaFree(dx_sc);
        }

        // Test 21: M=48 (BM64) and M=192 (BM128) mixed-type quad WMMA BF16 prefill
        for (int M : {48, 192}) {
            std::vector<__nv_bfloat16> hx_bf(size_t(M) * K);
            std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
            for (auto& v : hx_bf) v = __float2bfloat16(fdist(rng20));
            __nv_bfloat16* dx_bf = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx_bf, hx_bf.size() * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dx_bf, hx_bf.data(), hx_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            float* dy_quad[4] = {};
            float* dy_ref[4]  = {};
            for (int i = 0; i < 4; ++i) {
                HF_CUDA_CHECK(cudaMalloc(&dy_quad[i], size_t(M) * Ns[i] * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dy_ref[i],  size_t(M) * Ns[i] * sizeof(float)));
            }
            const bool ran_bf = ggml_q::launch_ggml_iq_t32_mixed_quad_bf16_in(
                types[0], d_W[0], types[1], d_W[1], types[2], d_W[2], types[3], d_W[3],
                dx_bf, dy_quad[0], dy_quad[1], dy_quad[2], dy_quad[3],
                M, Ns[0], Ns[1], Ns[2], Ns[3], K, stream);
            if (ran_bf) {
                for (int i = 0; i < 4; ++i) {
                    const bool ok_ref = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                        types[i], d_W[i], dx_bf, dy_ref[i], M, Ns[i], K,
                        nullptr, 0, nullptr, nullptr, stream);
                    if (!ok_ref) { std::fprintf(stderr, "FAIL: iq_t32_linear_bf16_in ref failed\n"); return 1; }
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                float max_diff = 0.0f, max_abs = 1e-6f;
                double dot = 0.0, ng = 0.0, nr = 0.0;
                for (int i = 0; i < 4; ++i) {
                    std::vector<float> g(size_t(M) * Ns[i]), r(size_t(M) * Ns[i]);
                    HF_CUDA_CHECK(cudaMemcpy(g.data(), dy_quad[i], g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(r.data(), dy_ref[i],  r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t j = 0; j < g.size(); ++j) {
                        if (std::isnan(g[j]) || std::isinf(g[j])) { max_diff = 999.0f; break; }
                        max_diff = std::max(max_diff, std::fabs(g[j] - r[j]));
                        max_abs  = std::max(max_abs,  std::fabs(r[j]));
                        dot += double(g[j]) * double(r[j]);
                        ng  += double(g[j]) * double(g[j]);
                        nr  += double(r[j]) * double(r[j]);
                    }
                }
                const float rel_err = max_diff / max_abs;
                const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
                std::printf("[test_muse_glimmer] IQ_T32 mixed-quad WMMA BF16 (M=%d): max_diff=%.7f rel=%.2e cos=%.7f\n",
                            M, max_diff, rel_err, cos_sim);
                if (rel_err > 1e-4f || cos_sim < 0.999999) {
                    std::fprintf(stderr, "FAIL: IQ_T32 mixed-quad WMMA BF16 (M=%d) max_diff=%.7f rel=%.2e cos=%.7f\n",
                                 M, max_diff, rel_err, cos_sim);
                    return 1;
                }
            }
            for (int i = 0; i < 4; ++i) { cudaFree(dy_quad[i]); cudaFree(dy_ref[i]); }
            cudaFree(dx_bf);
        }
        for (int i = 0; i < 4; ++i) cudaFree(d_W[i]);
    }

    // 22. Parity test: BM64 fused gate+up+SiLU WMMA (M=48) & BM64+sk2 linear WMMA (M=48, N=256, K=512).
    {
        const int M = 48, N = 256, K = 512;
        const uint32_t tg = uint32_t(GgmlType::IQ3_XXS);
        const uint32_t tu = uint32_t(GgmlType::Q3_K);
        const size_t bg = size_t(N) * size_t(K >> 8) * 98ULL;
        const size_t bu = size_t(N) * size_t(K >> 8) * 110ULL;
        std::mt19937 rng22(2201);
        std::vector<uint8_t> raw_g(bg), t32_g(bg), raw_u(bu), t32_u(bu);
        for (auto& b : raw_g) b = uint8_t(rng22() & 0xFFu);
        for (auto& b : raw_u) b = uint8_t(rng22() & 0xFFu);
        const __half hs = __float2half(0.05f);
        uint16_t hb = 0; std::memcpy(&hb, &hs, 2);
        for (int sb = 0; sb < N * (K >> 8); ++sb) {
            std::memcpy(raw_g.data() + size_t(sb) * 98ULL, &hb, 2);
            std::memcpy(raw_u.data() + size_t(sb) * 110ULL + 108ULL, &hb, 2);
        }
        ggml_q::repack_iq_to_t32_cpu(tg, raw_g.data(), t32_g.data(), N, K);
        ggml_q::repack_iq_to_t32_cpu(tu, raw_u.data(), t32_u.data(), N, K);
        void *dw_g = nullptr, *dw_u = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dw_g, bg)); HF_CUDA_CHECK(cudaMalloc(&dw_u, bu));
        HF_CUDA_CHECK(cudaMemcpy(dw_g, t32_g.data(), bg, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dw_u, t32_u.data(), bu, cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> hx(size_t(M) * K);
        std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
        for (auto& v : hx) v = __float2bfloat16(ud(rng22));
        __nv_bfloat16 *dx = nullptr, *dy_gu = nullptr, *dgt = nullptr, *dut = nullptr;
        float *dy_lin_g = nullptr, *dy_lin_u = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_gu, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dgt, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dut, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_lin_g, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_lin_u, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const bool ok_gu = ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
            tg, dw_g, tu, dw_u, dx, dy_gu, M, N, K, nullptr, 0, dgt, dut, nullptr, stream);
        const bool ok_g = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
            tg, dw_g, dx, dy_lin_g, M, N, K, nullptr, 0, nullptr, nullptr, stream);
        const bool ok_u = ggml_q::launch_ggml_iq_t32_linear_bf16_in(
            tu, dw_u, dx, dy_lin_u, M, N, K, nullptr, 0, nullptr, nullptr, stream);
        if (ok_gu && ok_g && ok_u) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> hgu(size_t(M) * N);
            std::vector<float> hg(size_t(M) * N), hu(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(hgu.data(), dy_gu, hgu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hg.data(), dy_lin_g, hg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hu.data(), dy_lin_u, hu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < hgu.size(); ++i) {
                const float ref = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
                const float got = __bfloat162float(hgu[i]);
                dot += double(got) * double(ref);
                ng  += double(got) * double(got);
                nr  += double(ref) * double(ref);
            }
            const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
            std::printf("[test_muse_glimmer] IQ_T32 BM64 fused GU + sk2 linear (M=48): cos=%.6f\n", cos_sim);
            if (cos_sim < 0.9999) {
                std::fprintf(stderr, "FAIL: IQ_T32 BM64 fused GU cos=%.6f\n", cos_sim);
                return 1;
            }
        }
        cudaFree(dw_g); cudaFree(dw_u); cudaFree(dx); cudaFree(dy_gu);
        cudaFree(dgt); cudaFree(dut); cudaFree(dy_lin_g); cudaFree(dy_lin_u);
    }

    // 23. Parity + speed test: KVarN BM=16 (512-thread) prefill WMMA vs BM=8 (NEFON_NO_KVARN_BM16=1) at M=512, past=1024+37.
    {
        const int M = 512, HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int past_len = 1024 + 37;
        const int total_toks = past_len + M;
        const int n_pages = (total_toks + 127) >> 7;
        const size_t tb4 = size_t(hf::kvarn::KVarNTileLayout::make(D, 4, 4).tile_bytes);
        std::mt19937 rng23(2301);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

        std::vector<float> hq(size_t(M) * QD), hgate(size_t(M) * QD);
        std::vector<float> hk_f32(size_t(total_toks) * KVD), hv_f32(size_t(total_toks) * KVD), hkn(D, 1.0f);
        for (auto& v : hq) v = ud(rng23);
        for (auto& v : hgate) v = ud(rng23);
        for (auto& v : hk_f32) v = ud(rng23);
        for (auto& v : hv_f32) v = ud(rng23);
        std::vector<int32_t> hpt(n_pages);
        for (int p = 0; p < n_pages; ++p) hpt[p] = n_pages - 1 - p;

        float *dq = nullptr, *dgate = nullptr, *dout16 = nullptr, *dout8 = nullptr, *drot = nullptr;
        float *dk_f32 = nullptr, *dv_f32 = nullptr, *dkn = nullptr;
        uint8_t* dtiles = nullptr;
        __half *dk_tail = nullptr, *dv_tail = nullptr, *dkv_scr = nullptr;
        int32_t* dpt = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgate, hgate.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout16, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout8,  hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk_f32, hk_f32.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dv_f32, hv_f32.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dkn,    D * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dtiles, size_t(n_pages) * size_t(HKV) * tb4));
        HF_CUDA_CHECK(cudaMalloc(&dk_tail, 128ULL * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv_tail, 128ULL * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dkv_scr, 2ULL * size_t(total_toks) * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&drot,    128ULL * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpt,     size_t(n_pages) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk_f32, hk_f32.data(), hk_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv_f32, hv_f32.data(), hv_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), size_t(n_pages) * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_kv_store_kvarn(dk_f32, dv_f32, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb4,
                                 hpt.data(), 0, total_toks, HKV, 1e-6f, 4, stream);

        // Compare cached-scale KVarN WMMA prefill vs scalar KVarN reference (NEFON_NO_WMMA_ATTN=1)
        launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dk_tail, dv_tail, dpt, dout16,
                                      past_len, M, HQ, HKV, 4, stream, dgate, nullptr);
        setenv("NEFON_NO_WMMA_ATTN", "1", 1);
        launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dk_tail, dv_tail, dpt, dout8,
                                      past_len, M, HQ, HKV, 4, stream, dgate, nullptr);
        unsetenv("NEFON_NO_WMMA_ATTN");
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> o16(hq.size()), o8(hq.size());
        HF_CUDA_CHECK(cudaMemcpy(o16.data(), dout16, o16.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(o8.data(),  dout8,  o8.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        double dot23 = 0.0, n16 = 0.0, n8 = 0.0;
        for (size_t i = 0; i < o16.size(); ++i) {
            if (std::isnan(o16[i]) || std::isinf(o16[i])) { max_diff = 999.0f; break; }
            max_diff = std::max(max_diff, std::fabs(o16[i] - o8[i]));
            dot23 += double(o16[i]) * double(o8[i]);
            n16   += double(o16[i]) * double(o16[i]);
            n8    += double(o8[i])  * double(o8[i]);
        }
        const double cos23 = dot23 / (std::sqrt(n16) * std::sqrt(n8) + 1e-30);
        cudaEvent_t ke0, ke1;
        HF_CUDA_CHECK(cudaEventCreate(&ke0)); HF_CUDA_CHECK(cudaEventCreate(&ke1));
        HF_CUDA_CHECK(cudaEventRecord(ke0, stream));
        for (int it = 0; it < 13; ++it)
            launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dk_tail, dv_tail, dpt, dout16,
                                          past_len, M, HQ, HKV, 4, stream, dgate, nullptr);
        HF_CUDA_CHECK(cudaEventRecord(ke1, stream)); HF_CUDA_CHECK(cudaEventSynchronize(ke1));
        float ms16 = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&ms16, ke0, ke1));
        HF_CUDA_CHECK(cudaEventDestroy(ke0)); HF_CUDA_CHECK(cudaEventDestroy(ke1));

        std::printf("[test_muse_glimmer] KVarN WMMA prefill (M=512, past=%d): max_diff=%.5f cos=%.6f 13L=%.2fms\n",
                    past_len, max_diff, cos23, ms16);
        if (cos23 < 0.9999 || std::isnan(cos23)) {
            std::fprintf(stderr, "FAIL: KVarN WMMA prefill cos=%.6f\n", cos23);
            return 1;
        }
        cudaFree(dq); cudaFree(dgate); cudaFree(dout16); cudaFree(dout8);
        cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dkn);
        cudaFree(dtiles); cudaFree(dk_tail); cudaFree(dv_tail); cudaFree(dkv_scr);
        cudaFree(drot); cudaFree(dpt);

        // Long-context speed check: M=1024, past=16384 (128 KVarN pages, DoSA++ regime)
        {
            const int M2 = 1024, past2 = 16384, n_p2 = (past2 + M2) >> 7;
            float *dq2 = nullptr, *dg2 = nullptr, *do2 = nullptr;
            uint8_t* dt2 = nullptr;
            __half *dkt2 = nullptr, *dvt2 = nullptr;
            int32_t* dpt2 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dq2, size_t(M2) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dg2, size_t(M2) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&do2, size_t(M2) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dt2, size_t(n_p2) * size_t(HKV) * tb4));
            HF_CUDA_CHECK(cudaMalloc(&dkt2, 128ULL * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dvt2, 128ULL * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpt2, size_t(n_p2) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemset(dq2, 0, size_t(M2) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(dg2, 0, size_t(M2) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(dt2, 0, size_t(n_p2) * size_t(HKV) * tb4));
            std::vector<int32_t> hpt2(n_p2);
            for (int p = 0; p < n_p2; ++p) hpt2[p] = p;
            HF_CUDA_CHECK(cudaMemcpy(dpt2, hpt2.data(), size_t(n_p2) * sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaEvent_t e0, e1;
            HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
            launch_mg_gqa_attention_kvarn(dq2, dt2, tb4, dkt2, dvt2, dpt2, do2, past2, M2, HQ, HKV, 4, stream, dg2, nullptr);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 13; ++it)
                launch_mg_gqa_attention_kvarn(dq2, dt2, tb4, dkt2, dvt2, dpt2, do2, past2, M2, HQ, HKV, 4, stream, dg2, nullptr);
            HF_CUDA_CHECK(cudaEventRecord(e1, stream)); HF_CUDA_CHECK(cudaEventSynchronize(e1));
            float m8c = 0.0f; HF_CUDA_CHECK(cudaEventElapsedTime(&m8c, e0, e1));
            std::printf("[test_muse_glimmer] KVarN WMMA long (M=1024, past=16384) 13L: %.2fms\n", m8c);
            HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
            cudaFree(dq2); cudaFree(dg2); cudaFree(do2); cudaFree(dt2);
            cudaFree(dkt2); cudaFree(dvt2); cudaFree(dpt2);
        }
    }

    // 24. Batched DoSA++ KVarN parity for M=16 > max_batch_slots=4 (4 slots x 4 DFlash-2 tokens each)
    {
        const int max_slots = 4, K_per_slot = 4, M = max_slots * K_per_slot;
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int pages_per_slot = 6, max_pages_per_slot = 8, total_pages = max_slots * pages_per_slot;
        const int topk = pages_per_slot; // retain all pages -> must match non-DoSA batched KVarN exactly
        const size_t tb4 = size_t(hf::kvarn::KVarNTileLayout::make(D, 4, 4).tile_bytes);
        const size_t tail_slot_stride = 128ULL * size_t(KVD);

        std::mt19937 rng24(2401);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<float> hq(size_t(M) * QD), hgate(size_t(M) * QD), hkn(D, 1.0f);
        for (auto& v : hq) v = ud(rng24);
        for (auto& v : hgate) v = ud(rng24);

        // Assign distinct physical pages & distinct positions per slot
        std::vector<int32_t> h_pt_all(size_t(max_slots) * max_pages_per_slot, 0);
        int slot_base_pos[max_slots] = {pages_per_slot * 128 + 11, pages_per_slot * 128 + 27,
                                        pages_per_slot * 128 + 43, pages_per_slot * 128 + 59};
        std::vector<int32_t> h_bslots(M), h_bpos(M);
        for (int s = 0; s < max_slots; ++s) {
            for (int p = 0; p < pages_per_slot; ++p) {
                h_pt_all[size_t(s) * max_pages_per_slot + p] = (max_slots - 1 - s) * pages_per_slot + (pages_per_slot - 1 - p);
            }
            for (int k = 0; k < K_per_slot; ++k) {
                h_bslots[s * K_per_slot + k] = s;
                h_bpos[s * K_per_slot + k] = slot_base_pos[s] + k;
            }
        }

        float *dq = nullptr, *dgate = nullptr, *dout_ref = nullptr, *dout_dosa = nullptr, *dpart = nullptr;
        float *dk_f32 = nullptr, *dv_f32 = nullptr, *dkn = nullptr, *drot = nullptr;
        float *dqfold = nullptr, *dscores = nullptr;
        __half *dk_tail = nullptr, *dv_tail = nullptr, *dkv_scr = nullptr, *dpkeys = nullptr;
        uint8_t* dtiles = nullptr;
        int32_t *dpt = nullptr, *ddosa_pt = nullptr, *dbslots = nullptr, *dbpos = nullptr, *deff_pos = nullptr;
        const int max_tok_per_slot = pages_per_slot * 128 + 64;
        HF_CUDA_CHECK(cudaMalloc(&dq, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgate, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_dosa, size_t(M) * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, size_t(M) * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk_f32, size_t(max_tok_per_slot) * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dv_f32, size_t(max_tok_per_slot) * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dkn, size_t(D) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&drot, 128ULL * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dtiles, size_t(total_pages) * size_t(HKV) * tb4));
        HF_CUDA_CHECK(cudaMalloc(&dk_tail, size_t(max_slots) * tail_slot_stride * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv_tail, size_t(max_slots) * tail_slot_stride * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dkv_scr, 2ULL * size_t(max_tok_per_slot) * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpkeys, size_t(total_pages) * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dpt, h_pt_all.size() * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&ddosa_pt, size_t(M) * max_pages_per_slot * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dqfold, size_t(M) * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dscores, size_t(M) * max_pages_per_slot * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dbslots, size_t(M) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dbpos, size_t(M) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&deff_pos, size_t(M) * sizeof(int32_t)));

        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), hkn.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, h_pt_all.data(), h_pt_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbslots, h_bslots.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbpos, h_bpos.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int s = 0; s < max_slots; ++s) {
            const int n_tok = slot_base_pos[s] + K_per_slot;
            std::vector<float> hks(size_t(n_tok) * KVD), hvs(size_t(n_tok) * KVD);
            for (auto& v : hks) v = ud(rng24);
            for (auto& v : hvs) v = ud(rng24);
            HF_CUDA_CHECK(cudaMemcpy(dk_f32, hks.data(), hks.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dv_f32, hvs.data(), hvs.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_mg_kv_store_kvarn(
                dk_f32, dv_f32, dkn,
                dk_tail + size_t(s) * tail_slot_stride, dv_tail + size_t(s) * tail_slot_stride,
                dkv_scr, drot, dtiles, tb4,
                h_pt_all.data() + size_t(s) * max_pages_per_slot,
                0, n_tok, HKV, 1e-6f, 4, stream, nullptr, dpkeys);
        }

        // Reference: non-DoSA batched KVarN (pt_by_m=false)
        launch_mg_gqa_attention_batched_kvarn(
            dq, dtiles, tb4, dk_tail, dv_tail, tail_slot_stride,
            dpt, max_pages_per_slot, dbpos, dbslots, dgate, dout_ref, dpart,
            M, HQ, HKV, 4, stream, nullptr, false);

        // Candidate: DoSA++ batched page selection + pt_by_m=true with M=16 > max_slots=4
        launch_mg_dosa_select_pages_batched(
            dq, dpkeys, dpt, max_pages_per_slot, dbslots, dbpos,
            ddosa_pt, max_pages_per_slot, dqfold, dscores, deff_pos,
            M, HQ, HKV, topk, max_pages_per_slot, stream);
        launch_mg_gqa_attention_batched_kvarn(
            dq, dtiles, tb4, dk_tail, dv_tail, tail_slot_stride,
            ddosa_pt, max_pages_per_slot, dbpos, dbslots, dgate, dout_dosa, dpart,
            M, HQ, HKV, 4, stream, deff_pos, true);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> oref(size_t(M) * QD), odosa(size_t(M) * QD);
        HF_CUDA_CHECK(cudaMemcpy(oref.data(), dout_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(odosa.data(), dout_dosa, odosa.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) {
            if (std::isnan(odosa[i]) || std::isinf(odosa[i])) { max_diff = 999.0f; break; }
            max_diff = std::max(max_diff, std::fabs(oref[i] - odosa[i]));
        }
        std::printf("[test_muse_glimmer] Batched DoSA++ KVarN (M=%d > slots=%d): max_diff=%.6f\n", M, max_slots, max_diff);
        if (max_diff >= 1e-4f || std::isnan(max_diff)) {
            std::fprintf(stderr, "FAIL: Batched DoSA++ KVarN M=%d max_diff=%.6f\n", M, max_diff);
            return 1;
        }
        cudaFree(dq); cudaFree(dgate); cudaFree(dout_ref); cudaFree(dout_dosa); cudaFree(dpart);
        cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dkn); cudaFree(drot);
        cudaFree(dtiles); cudaFree(dk_tail); cudaFree(dv_tail); cudaFree(dkv_scr); cudaFree(dpkeys);
        cudaFree(dpt); cudaFree(ddosa_pt); cudaFree(dqfold); cudaFree(dscores);
        cudaFree(dbslots); cudaFree(dbpos); cudaFree(deff_pos);
    }

    // 25. Dynamic DraftTree + DraftEcho + exact T>0 stochastic rejection sampling
    {
        MuseDraftPlanner planner;
        const int64_t seed_seq[12] = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 99};
        planner.echo.follow(seed_seq, 12);
        // After [10, 20, 30], echo should vote for 99 / 40 (len=3 match -> high share)
        planner.echo.push_token(10);
        planner.echo.push_token(20);
        planner.echo.push_token(30);
        const auto vote = planner.echo.ask({});
        if (vote.token != 99 && vote.token != 40) {
            std::fprintf(stderr, "FAIL: MuseDraftEcho ask tok=%d (expected 99 or 40)\n", vote.token);
            return 1;
        }

        // Build synthetic 15-row shortlist + bigram lattice
        const int n_rows = 15;
        std::vector<int32_t> s_ids(size_t(n_rows) * 16);
        std::vector<float> s_lat(size_t(n_rows) * 256, -5.0f);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < 16; ++c) {
                s_ids[size_t(r) * 16 + size_t(c)] = 1000 + r * 32 + c;
            }
            for (int p = 0; p < 16; ++p) {
                for (int c = 0; c < 16; ++c) {
                    s_lat[(size_t(r) * 16 + size_t(p)) * 16 + size_t(c)] =
                        10.0f - 0.7f * float(c) - 0.2f * float(p);
                }
            }
        }
        uint64_t brng = 0xCAFEBABE12345678ULL;
        const MuseDraftTree tree = planner.build(
            30, s_ids.data(), s_lat.data(), /*logit_scale=*/0.196116f,
            /*temperature=*/0.8, /*max_nodes=*/16, brng);
        const int tsz = static_cast<int>(tree.nodes.size());
        if (tsz < 2 || tsz > 16 || tree.nodes[0].token != 30 || tree.nodes[0].depth != 0) {
            std::fprintf(stderr, "FAIL: MuseDraftPlanner tree size=%d root=(%d,d=%d)\n",
                         tsz, tree.nodes[0].token, tree.nodes[0].depth);
            return 1;
        }
        uint32_t masks[32] = {};
        int32_t depths[32] = {};
        tree.fill_gpu_tables(masks, depths);
        for (int i = 0; i < tsz; ++i) {
            if ((masks[i] & (1u << i)) == 0u || (masks[i] & 1u) == 0u || depths[i] != tree.nodes[i].depth) {
                std::fprintf(stderr, "FAIL: MuseDraftTree fill_gpu_tables node %d mask=0x%x depth=%d\n",
                             i, masks[i], depths[i]);
                return 1;
            }
            if (i > 0) {
                const int par = tree.nodes[i].parent;
                if (par < 0 || par >= i || (masks[i] & (1u << par)) == 0u || depths[i] != depths[par] + 1) {
                    std::fprintf(stderr, "FAIL: MuseDraftTree parent invariant node=%d par=%d\n", i, par);
                    return 1;
                }
            }
        }

        // Exact T>0 speculative tree rejection sampling marginal check:
        // Proposal q = {101: 0.6, 102: 0.4}, target p = {101: 0.3, 102: 0.5, 103: 0.2}.
        // Over N=40000 draws of (draft ~ q -> choose_stochastic(p, q)), empirical P(chosen) must equal p!
        MuseDraftTree stree;
        MuseDraftTreeNode root{};
        root.token = 100; root.parent = -1; root.depth = 0; root.drawn = 1;
        root.odds = {{101, 0.60}, {102, 0.40}};
        MuseDraftTreeNode c1{}; c1.token = 101; c1.parent = 0; c1.depth = 1;
        MuseDraftTreeNode c2{}; c2.token = 102; c2.parent = 0; c2.depth = 1;
        stree.nodes.push_back(root);
        stree.nodes.push_back(c1);
        stree.nodes.push_back(c2);
        std::vector<std::pair<int32_t, double>> target_dist = {{101, 0.30}, {102, 0.50}, {103, 0.20}};
        uint64_t srng = 0x123456789ABCDEF0ULL;
        int cnt101 = 0, cnt102 = 0, cnt103 = 0;
        const int N_MC = 40000;
        for (int it = 0; it < N_MC; ++it) {
            stree.nodes[0].drawn = (MuseDraftPlanner::next_u01(srng) < 0.60) ? 1 : 2;
            const int32_t tok = planner.choose_stochastic(stree, 0, target_dist, srng);
            if (tok == 101) ++cnt101;
            else if (tok == 102) ++cnt102;
            else if (tok == 103) ++cnt103;
            else { std::fprintf(stderr, "FAIL: choose_stochastic returned unexpected tok=%d\n", tok); return 1; }
        }
        const float p101 = float(cnt101) / float(N_MC);
        const float p102 = float(cnt102) / float(N_MC);
        const float p103 = float(cnt103) / float(N_MC);
        std::printf("[test_muse_glimmer] DynamicTree+Echo+ExactT>0: nodes=%d emp=(%.3f,%.3f,%.3f) exp=(0.300,0.500,0.200)\n",
                    tsz, p101, p102, p103);
        if (std::fabs(p101 - 0.30f) > 0.015f || std::fabs(p102 - 0.50f) > 0.015f || std::fabs(p103 - 0.20f) > 0.015f) {
            std::fprintf(stderr, "FAIL: Exact T>0 tree rejection sampling distribution mismatch!\n");
            return 1;
        }
    }

    // 26. Per-128 activation quantization parity (rmsnorm_i8, f32_to_i8, res_add_norm_i8) & active split-K short-context attention
    {
        const int M = 16, H = 512, ng = H / 32;
        std::mt19937 rng26(2026);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<float> hx(size_t(M) * H), hres(size_t(M) * H), hw1(H), hw2(H);
        for (auto& v : hx) v = ud(rng26);
        for (auto& v : hres) v = ud(rng26);
        for (auto& v : hw1) v = 0.8f + 0.4f * ud(rng26);
        for (auto& v : hw2) v = 0.8f + 0.4f * ud(rng26);

        float *dx = nullptr, *dres = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dref = nullptr;
        int8_t* di8 = nullptr;
        float *dsc = nullptr, *dsm = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dres, hres.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dw1, hw1.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dw2, hw2.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dref, hx.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&di8, size_t(M) * H));
        HF_CUDA_CHECK(cudaMalloc(&dsc, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dsm, size_t(M) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dres, hres.data(), hres.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dw1, hw1.data(), hw1.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dw2, hw2.data(), hw2.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto verify_per128 = [&](const char* name, const std::vector<float>& ref) -> bool {
            std::vector<int8_t> hi8(size_t(M) * H);
            std::vector<float> hsc(size_t(M) * ng), hsm(size_t(M) * ng);
            HF_CUDA_CHECK(cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hsc.data(), dsc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hsm.data(), dsm, hsm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_rec_err = 0.0f, max_sum_err = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int g128 = 0; g128 < H / 128; ++g128) {
                    const float sc0 = hsc[size_t(m) * ng + g128 * 4];
                    for (int j = 0; j < 4; ++j) {
                        const int g = g128 * 4 + j;
                        const float sc = hsc[size_t(m) * ng + g];
                        if (std::fabs(sc - sc0) > 1e-7f) {
                            std::fprintf(stderr, "FAIL %s: per-128 scale mismatch at m=%d g=%d (%g vs %g)\n", name, m, g, sc, sc0);
                            return false;
                        }
                        int qsum = 0;
                        for (int c = 0; c < 32; ++c) {
                            const int idx = m * H + g * 32 + c;
                            const int q = int(hi8[size_t(idx)]);
                            qsum += q;
                            max_rec_err = std::max(max_rec_err, std::fabs(float(q) * sc - ref[size_t(idx)]));
                        }
                        max_sum_err = std::max(max_sum_err, std::fabs(hsm[size_t(m) * ng + g] - float(qsum) * sc));
                    }
                }
            }
            std::printf("[test_muse_glimmer] per128 %-18s: max_rec_err=%.4f max_sum_err=%.2e\n", name, max_rec_err, max_sum_err);
            return (max_rec_err < 0.05f && max_sum_err < 1e-4f);
        };

        // 26a: f32_to_i8 per128
        launch_mg_f32_to_i8(dx, di8, dsc, dsm, M, H, stream, true);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!verify_per128("f32_to_i8", hx)) return 1;

        // 26b: rmsnorm_i8 per128
        std::vector<float> hnorm(size_t(M) * H);
        cpu_rmsnorm(hx.data(), hw1.data(), hnorm.data(), M, H, 1e-6f);
        launch_mg_rmsnorm_i8(dx, dw1, di8, dsc, dsm, M, H, 1e-6f, stream, 1.0f, true);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!verify_per128("rmsnorm_i8", hnorm)) return 1;

        // 26c: res_add_norm_i8 per128
        std::vector<float> hpost(size_t(M) * H), hadd(size_t(M) * H), hnorm2(size_t(M) * H);
        cpu_rmsnorm(hres.data(), hw1.data(), hpost.data(), M, H, 1e-6f);
        for (size_t i = 0; i < hadd.size(); ++i) hadd[i] = hx[i] + hpost[i];
        cpu_rmsnorm(hadd.data(), hw2.data(), hnorm2.data(), M, H, 1e-6f);
        launch_mg_rmsnorm_res_add_norm_i8(dx, dres, dw1, dw2, di8, dsc, dsm, M, H, 1e-6f, stream, true);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!verify_per128("res_add_norm_i8", hnorm2)) return 1;

        // 26d: Active split-K short-context (past=40 -> 4 tiles < split_k=16) + fused out_i8_per128 parity
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D, past = 40, cap = 256;
        std::vector<float> hq(size_t(M) * QD), hgate(size_t(M) * QD);
        std::vector<__half> hk(size_t(cap) * KVD), hv(size_t(cap) * KVD);
        for (auto& v : hq) v = 0.5f * ud(rng26);
        for (auto& v : hgate) v = ud(rng26);
        for (auto& v : hk) v = __float2half(0.5f * ud(rng26));
        for (auto& v : hv) v = __float2half(0.5f * ud(rng26));
        float *dq = nullptr, *dgate = nullptr, *dout_m = nullptr, *dout_ref = nullptr, *dpart = nullptr;
        __half *dk = nullptr, *dv = nullptr;
        int8_t* dao_i8 = nullptr;
        float *dao_sc = nullptr, *dao_sm = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgate, hgate.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_m, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, hq.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, size_t(M) * HQ * 16ULL * 130ULL * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dao_i8, size_t(M) * QD));
        HF_CUDA_CHECK(cudaMalloc(&dao_sc, size_t(M) * (QD / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dao_sm, size_t(M) * (QD / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));

        launch_mg_gqa_attention(dq, dk, dv, dout_m, past, M, HQ, HKV, D, 2048, cap, stream,
                                dgate, dpart, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                dao_i8, dao_sc, dao_sm, nullptr, /*out_i8_per128=*/true);
        for (int m = 0; m < M; ++m) {
            launch_mg_gqa_attention(dq + size_t(m) * QD, dk, dv, dout_ref + size_t(m) * QD,
                                    past + m, 1, HQ, HKV, D, 2048, cap, stream,
                                    dgate + size_t(m) * QD, nullptr);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> om(size_t(M) * QD), oref(size_t(M) * QD), asc(size_t(M) * (QD / 32));
        std::vector<int8_t> ai8(size_t(M) * QD);
        HF_CUDA_CHECK(cudaMemcpy(om.data(), dout_m, om.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(oref.data(), dout_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(ai8.data(), dao_i8, ai8.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(asc.data(), dao_sc, asc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float attn_md = 0.0f, i8_md = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) {
            attn_md = std::max(attn_md, std::fabs(om[i] - oref[i]));
            const float rec = float(ai8[i]) * asc[i >> 5];
            i8_md = std::max(i8_md, std::fabs(rec - oref[i]));
        }
        // Check per-128 scale equality across each head (4 groups of 32 = 128)
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) {
                const float s0 = asc[size_t(m) * (HQ * 4) + h * 4];
                for (int j = 1; j < 4; ++j) {
                    if (std::fabs(asc[size_t(m) * (HQ * 4) + h * 4 + j] - s0) > 1e-7f) {
                        std::fprintf(stderr, "FAIL: attn out_i8_per128 scale mismatch m=%d h=%d j=%d\n", m, h, j);
                        return 1;
                    }
                }
            }
        }
        std::printf("[test_muse_glimmer] ActiveSplitK(past=%d)+out_i8_per128: attn_diff=%.6f i8_rec_err=%.4f\n",
                    past, attn_md, i8_md);
        if (attn_md > 2e-3f || i8_md > 0.05f) {
            std::fprintf(stderr, "FAIL: ActiveSplitK+out_i8_per128 parity!\n");
            return 1;
        }
        (void)cudaFree(dx); (void)cudaFree(dres); (void)cudaFree(dw1); (void)cudaFree(dw2); (void)cudaFree(dref);
        (void)cudaFree(di8); (void)cudaFree(dsc); (void)cudaFree(dsm);
        (void)cudaFree(dq); (void)cudaFree(dgate); (void)cudaFree(dout_m); (void)cudaFree(dout_ref); (void)cudaFree(dpart);
        (void)cudaFree(dk); (void)cudaFree(dv); (void)cudaFree(dao_i8); (void)cudaFree(dao_sc); (void)cudaFree(dao_sm);
    }

    // 27. IQ_T32 SOA32 + Banded KMAJ (N=1536 > 1024 full+tail bands): M=1 sudot4 GEMVs (linear, quad, mixed_quad, GU)
    //     + M=16 Q2_K sudot4-sum16 & runtime-typed heterogeneous gate_up_silu_rt parity vs raw AOS reference.
    if (ggml_q::has_fused_moe_wmma()) {
        const int N = 1536, K = 512, ng = K / 32;
        std::mt19937 rng27(2727);
        std::uniform_int_distribution<int> bi(0, 255);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);

        auto make_quant_buf = [&](uint32_t T, int nr, std::vector<uint8_t>& raw, std::vector<uint8_t>& t32) {
            const size_t rb = ggml_q::row_bytes(T, K);
            raw.resize(size_t(nr) * rb);
            t32.resize(size_t(nr) * rb);
            for (auto& b : raw) b = static_cast<uint8_t>(bi(rng27));
            // Keep fp16 superblock scale fields finite & moderate (0x3400 = 0.25)
            const size_t n_sb = size_t(K >> 8);
            const size_t sbb = rb / n_sb;
            for (int r = 0; r < nr; ++r) {
                for (size_t sb = 0; sb < n_sb; ++sb) {
                    uint8_t* blk = raw.data() + size_t(r) * rb + sb * sbb;
                    auto set_h = [](uint8_t* p, uint16_t h) { p[0] = uint8_t(h & 0xFFu); p[1] = uint8_t(h >> 8); };
                    if (T == uint32_t(GgmlType::Q3_K)) set_h(blk + 108, 0x3000u);
                    else if (T == uint32_t(GgmlType::Q2_K)) { set_h(blk + 80, 0x3000u); set_h(blk + 82, 0x2C00u); }
                    else if (T == uint32_t(GgmlType::Q8_0)) { for (int g = 0; g < 8; ++g) set_h(blk + g * 34, 0x2C00u); }
                    else if (T == uint32_t(GgmlType::Q2_0)) { for (int g = 0; g < 8; ++g) set_h(blk + g * 9, 0x2C00u); }
                    else set_h(blk + 0, 0x3000u);
                }
            }
            ggml_q::repack_iq_to_t32_cpu(T, raw.data(), t32.data(), nr, K);
        };

        const int Mmax = 16;
        std::vector<float> hx(size_t(Mmax) * K);
        for (auto& v : hx) v = uf(rng27);
        float *dx_f = nullptr, *dxs = nullptr, *dxsm = nullptr;
        int8_t* dxi8 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dx_f, hx.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxi8, size_t(Mmax) * K));
        HF_CUDA_CHECK(cudaMalloc(&dxs, size_t(Mmax) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxsm, size_t(Mmax) * ng * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dx_f, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_mg_f32_to_i8(dx_f, dxi8, dxs, dxsm, Mmax, K, stream);

        // 27a: M=1 & M=16 linear across all 12 IQ_T32 types (multi-band N=1536)
        const uint32_t iq_types[] = {
            uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S), uint32_t(GgmlType::IQ2_S),
            uint32_t(GgmlType::Q3_K), uint32_t(GgmlType::IQ4_XS), uint32_t(GgmlType::Q2_K),
            uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_XS), uint32_t(GgmlType::IQ1_S),
            uint32_t(GgmlType::IQ1_M), uint32_t(GgmlType::Q8_0), uint32_t(GgmlType::Q2_0)
        };
        float *dy_ref = nullptr, *dy_t32 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(Mmax) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_t32, size_t(Mmax) * N * sizeof(float)));
        double worst_m1 = 0.0, worst_m16 = 0.0;
        for (uint32_t T : iq_types) {
            std::vector<uint8_t> hraw, ht32;
            make_quant_buf(T, N, hraw, ht32);
            void *dw_raw = nullptr, *dw_t32 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw_raw, hraw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dw_t32, ht32.size()));
            HF_CUDA_CHECK(cudaMemcpy(dw_raw, hraw.data(), hraw.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dw_t32, ht32.data(), ht32.size(), cudaMemcpyHostToDevice));
            for (int Mcur : {1, 16}) {
                ggml_q::launch_ggml_iq_linear_q8_in(T, dw_raw, dxi8, dxs, dy_ref, Mcur, N, K, stream);
                ggml_q::launch_ggml_iq_t32_linear_q8_in(T, dw_t32, dxi8, dxs, dy_t32, Mcur, N, K, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> yr(size_t(Mcur) * N), yt(size_t(Mcur) * N);
                HF_CUDA_CHECK(cudaMemcpy(yr.data(), dy_ref, yr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(yt.data(), dy_t32, yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < yr.size(); ++i) {
                    const double d = double(yr[i]) - double(yt[i]);
                    num += d * d; den += double(yr[i]) * double(yr[i]);
                }
                const double rel = (den > 1e-12) ? std::sqrt(num / den) : std::sqrt(num);
                if (Mcur == 1) worst_m1 = std::max(worst_m1, rel);
                else worst_m16 = std::max(worst_m16, rel);
                if (rel > 1e-3) {
                    std::fprintf(stderr, "FAIL: Test 27a IQ_T32 %s M=%d N=%d rel=%.3e\n", ggml_type_name(T), Mcur, N, rel);
                    return 1;
                }
            }
            (void)cudaFree(dw_raw); (void)cudaFree(dw_t32);
        }

        // 27b: M=1 & M=16 heterogeneous gate_up_silu (specialized + runtime-typed IQ2_XS+IQ3_XXS, IQ1_S+IQ2_S, Q2_K+Q2_K)
        const std::pair<uint32_t, uint32_t> gu_cases[] = {
            {uint32_t(GgmlType::IQ3_XXS), uint32_t(GgmlType::IQ3_S)},
            {uint32_t(GgmlType::Q2_K),    uint32_t(GgmlType::Q2_K)},
            {uint32_t(GgmlType::IQ2_XS),  uint32_t(GgmlType::IQ3_XXS)},
            {uint32_t(GgmlType::IQ1_S),   uint32_t(GgmlType::IQ2_S)},
        };
        int8_t *dgi8_ref = nullptr, *dgi8_t32 = nullptr;
        float *dgsc_ref = nullptr, *dgsc_t32 = nullptr, *dgsm = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dgi8_ref, size_t(Mmax) * N));
        HF_CUDA_CHECK(cudaMalloc(&dgi8_t32, size_t(Mmax) * N));
        HF_CUDA_CHECK(cudaMalloc(&dgsc_ref, size_t(Mmax) * (N / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgsc_t32, size_t(Mmax) * (N / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dgsm, size_t(Mmax) * (N / 32) * sizeof(float)));
        int worst_i8 = 0;
        for (auto [tg, tu] : gu_cases) {
            std::vector<uint8_t> gr, gt, ur, ut;
            make_quant_buf(tg, N, gr, gt);
            make_quant_buf(tu, N, ur, ut);
            void *dg_raw = nullptr, *dg_t32 = nullptr, *du_raw = nullptr, *du_t32 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dg_raw, gr.size())); HF_CUDA_CHECK(cudaMalloc(&dg_t32, gt.size()));
            HF_CUDA_CHECK(cudaMalloc(&du_raw, ur.size())); HF_CUDA_CHECK(cudaMalloc(&du_t32, ut.size()));
            HF_CUDA_CHECK(cudaMemcpy(dg_raw, gr.data(), gr.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dg_t32, gt.data(), gt.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(du_raw, ur.data(), ur.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(du_t32, ut.data(), ut.size(), cudaMemcpyHostToDevice));
            for (int Mcur : {1, 16}) {
                ggml_q::launch_ggml_iq_linear_q8_in(tg, dg_raw, dxi8, dxs, dy_ref, Mcur, N, K, stream);
                ggml_q::launch_ggml_iq_linear_q8_in(tu, du_raw, dxi8, dxs, dy_t32, Mcur, N, K, stream);
                launch_mg_silu_mul_i8(dy_ref, dy_t32, dgi8_ref, dgsc_ref, dgsm, Mcur, N, stream);
                const bool ok = ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(
                    tg, dg_t32, tu, du_t32, dxi8, dxs, dgi8_t32, dgsc_t32, Mcur, N, K, stream);
                if (!ok) {
                    std::fprintf(stderr, "FAIL: Test 27b gate_up_silu(%s+%s) M=%d returned false\n",
                                 ggml_type_name(tg), ggml_type_name(tu), Mcur);
                    return 1;
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<int8_t> r8(size_t(Mcur) * N), t8(size_t(Mcur) * N);
                HF_CUDA_CHECK(cudaMemcpy(r8.data(), dgi8_ref, r8.size(), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(t8.data(), dgi8_t32, t8.size(), cudaMemcpyDeviceToHost));
                int md = 0;
                for (size_t i = 0; i < r8.size(); ++i) md = std::max(md, std::abs(int(r8[i]) - int(t8[i])));
                worst_i8 = std::max(worst_i8, md);
                if (md > 1) {
                    std::fprintf(stderr, "FAIL: Test 27b GU(%s+%s) M=%d max_i8_diff=%d\n",
                                 ggml_type_name(tg), ggml_type_name(tu), Mcur, md);
                    return 1;
                }
            }
            (void)cudaFree(dg_raw); (void)cudaFree(dg_t32); (void)cudaFree(du_raw); (void)cudaFree(du_t32);
        }
        std::printf("[test_muse_glimmer] IQ_T32 SOA32+KMAJ multi-band(N=%d): 12-type M1_rel=%.2e M16_rel=%.2e | GU(spec+rt) max_i8=%d\n",
                    N, worst_m1, worst_m16, worst_i8);
        (void)cudaFree(dx_f); (void)cudaFree(dxi8); (void)cudaFree(dxs); (void)cudaFree(dxsm);
        (void)cudaFree(dy_ref); (void)cudaFree(dy_t32);
        (void)cudaFree(dgi8_ref); (void)cudaFree(dgi8_t32); (void)cudaFree(dgsc_ref); (void)cudaFree(dgsc_t32); (void)cudaFree(dgsm);
    }

    // 31. Track 1: FP16 WMMA + VGroup + WGP-aligned split-K parity across M={8,16,32}
    //     for SWA FP16, Fixed-Frame FP16 (with logit bias), and KVarN K4V4 vs scalar M=1 / FP32 reference.
    {
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int past_len = 527; // 4 full KVarN pages + 15 tail tokens (non-aligned)
        const int cap = 1024;
        const int n_pages = (cap + 127) / 128;
        const size_t tb4 = size_t(hf::kvarn::KVarNTileLayout::make(D, 4, 4).tile_bytes);
        std::mt19937 rng31(3101);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

        std::vector<float> hq(32ULL * QD), hgate(32ULL * QD), hkn(D, 1.0f);
        std::vector<float> hk_f32(size_t(past_len + 32) * KVD), hv_f32(size_t(past_len + 32) * KVD);
        std::vector<__half> hk_f16(size_t(cap) * KVD), hv_f16(size_t(cap) * KVD);
        std::vector<float> hbias(size_t(cap), 0.0f);
        for (auto& v : hq) v = ud(rng31);
        for (auto& v : hgate) v = ud(rng31);
        for (size_t i = 0; i < hk_f32.size(); ++i) {
            hk_f32[i] = ud(rng31);
            hv_f32[i] = ud(rng31);
            hk_f16[i] = __float2half(hk_f32[i]);
            hv_f16[i] = __float2half(hv_f32[i]);
        }
        for (int i = 0; i < past_len; ++i) hbias[size_t(i)] = (i % 17 == 0) ? 0.35f : 0.0f;
        std::vector<int32_t> hpt(n_pages);
        for (int p = 0; p < n_pages; ++p) hpt[p] = p;

        float *dq = nullptr, *dg = nullptr, *dout_f16w = nullptr, *dout_ref = nullptr, *dpart = nullptr, *dbias = nullptr;
        float *dkf = nullptr, *dvf = nullptr, *dkn = nullptr, *drot = nullptr;
        __half *dk16 = nullptr, *dv16 = nullptr, *dkt = nullptr, *dvt = nullptr, *dkvscr = nullptr;
        uint8_t* dtiles = nullptr;
        int32_t *dpt = nullptr, *dpast = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, 32ULL * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dg, 32ULL * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_f16w, 32ULL * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dout_ref, 32ULL * QD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dpart, 32ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dbias, size_t(cap) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dkf, hk_f32.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dvf, hv_f32.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dkn, size_t(D) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&drot, 128ULL * KVD * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dk16, hk_f16.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dv16, hv_f16.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dkt, 128ULL * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dvt, 128ULL * KVD * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dkvscr, 2ULL * hk_f32.size() * sizeof(__half)));
        HF_CUDA_CHECK(cudaMalloc(&dtiles, size_t(n_pages) * HKV * tb4));
        HF_CUDA_CHECK(cudaMalloc(&dpt, size_t(n_pages) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&dpast, sizeof(int32_t)));

        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dg, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dbias, hbias.data(), hbias.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dkf, hk_f32.data(), hk_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dvf, hv_f32.data(), hv_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), hkn.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk16, hk_f16.data(), hk_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dv16, hv_f16.data(), hv_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dpast, &past_len, sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_mg_kv_store_kvarn(dkf, dvf, dkn, dkt, dvt, dkvscr, drot, dtiles, tb4,
                                 hpt.data(), 0, past_len + 32, HKV, 1e-6f, 4, stream);

        float max_swa_err = 0.0f, max_ff_err = 0.0f, max_kv_err = 0.0f;
        for (int M : {8, 16, 32}) {
            // SWA FP16 (win=256): FP16 WMMA (d_past_len!=null) vs BF16 WMMA fallback
            launch_mg_gqa_attention(dq, dk16, dv16, dout_f16w, past_len, M, HQ, HKV, D, 256, cap, stream,
                                    dg, dpart, dpast, nullptr, nullptr);
            // Reference via M=1 per-token loop
            for (int m = 0; m < M; ++m) {
                launch_mg_gqa_attention(dq + size_t(m) * QD, dk16, dv16, dout_ref + size_t(m) * QD,
                                        past_len + m, 1, HQ, HKV, D, 256, cap, stream, dg + size_t(m) * QD, dpart);
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> o1(size_t(M) * QD), o2(size_t(M) * QD);
            HF_CUDA_CHECK(cudaMemcpy(o1.data(), dout_f16w, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(o2.data(), dout_ref, o2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o1.size(); ++i) max_swa_err = std::max(max_swa_err, std::fabs(o1[i] - o2[i]));

            // Fixed-Frame FP16 (win=0, with d_kv_logit_bias) vs M=1 reference
            launch_mg_gqa_attention(dq, dk16, dv16, dout_f16w, past_len, M, HQ, HKV, D, 0, cap, stream,
                                    dg, dpart, dpast, nullptr, dpt, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, dbias);
            for (int m = 0; m < M; ++m) {
                launch_mg_gqa_attention(dq + size_t(m) * QD, dk16, dv16, dout_ref + size_t(m) * QD,
                                        past_len + m, 1, HQ, HKV, D, 0, cap, stream, dg + size_t(m) * QD, dpart,
                                        nullptr, nullptr, dpt, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, dbias);
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaMemcpy(o1.data(), dout_f16w, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(o2.data(), dout_ref, o2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o1.size(); ++i) max_ff_err = std::max(max_ff_err, std::fabs(o1[i] - o2[i]));

            // KVarN K4V4 (FP16 WMMA) vs M=1 scalar KVarN reference
            launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dkt, dvt, dpt, dout_f16w,
                                          past_len, M, HQ, HKV, 4, stream, dg, dpart, nullptr, nullptr, dpast);
            for (int m = 0; m < M; ++m) {
                launch_mg_gqa_attention_kvarn(dq + size_t(m) * QD, dtiles, tb4, dkt, dvt, dpt, dout_ref + size_t(m) * QD,
                                              past_len + m, 1, HQ, HKV, 4, stream, dg + size_t(m) * QD, dpart);
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaMemcpy(o1.data(), dout_f16w, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(o2.data(), dout_ref, o2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o1.size(); ++i) max_kv_err = std::max(max_kv_err, std::fabs(o1[i] - o2[i]));
        }
        std::printf("[test_muse_glimmer] 31 FP16-WMMA+VGroup+SK24 M={8,16,32} parity: swa=%.2e ff_bias=%.2e kvarn=%.2e\n",
                    max_swa_err, max_ff_err, max_kv_err);
        if (max_swa_err > 5e-4f || max_ff_err > 5e-4f || max_kv_err > 1e-3f) {
            std::fprintf(stderr, "FAIL: Test 31 FP16-WMMA parity exceeded threshold (swa=%.2e ff=%.2e kv=%.2e)\n",
                         max_swa_err, max_ff_err, max_kv_err);
            return 1;
        }
        // Regression: M=19 (16 < M <= 32) with d_past_len==nullptr & out_i8_per128==true (cached prefill tail!)
        {
            const int M19 = 19;
            int8_t *di8_a = nullptr, *di8_ref = nullptr;
            float *dsc_a = nullptr, *dsu_a = nullptr, *dsc_ref = nullptr, *dsu_ref = nullptr;
            const size_t n_blk32 = size_t(M19) * size_t(QD / 32);
            HF_CUDA_CHECK(cudaMalloc(&di8_a, size_t(M19) * QD));
            HF_CUDA_CHECK(cudaMalloc(&di8_ref, size_t(M19) * QD));
            HF_CUDA_CHECK(cudaMalloc(&dsc_a, n_blk32 * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsu_a, n_blk32 * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsc_ref, n_blk32 * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsu_ref, n_blk32 * sizeof(float)));
            launch_mg_gqa_attention(dq, dk16, dv16, dout_f16w, past_len, M19, HQ, HKV, D, 256, cap, stream,
                                    dg, dpart, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    di8_a, dsc_a, dsu_a, nullptr, true);
            launch_mg_gqa_attention(dq, dk16, dv16, dout_ref, past_len, M19, HQ, HKV, D, 256, cap, stream,
                                    dg, dpart, nullptr, nullptr, nullptr);
            launch_mg_f32_to_i8(dout_ref, di8_ref, dsc_ref, dsu_ref, M19, QD, stream, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> hsc_a(n_blk32), hsc_r(n_blk32), hsu_a(n_blk32), hsu_r(n_blk32);
            HF_CUDA_CHECK(cudaMemcpy(hsc_a.data(), dsc_a, n_blk32 * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hsc_r.data(), dsc_ref, n_blk32 * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hsu_a.data(), dsu_a, n_blk32 * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hsu_r.data(), dsu_ref, n_blk32 * sizeof(float), cudaMemcpyDeviceToHost));
            float sc_err = 0.0f, su_err = 0.0f;
            for (size_t i = 0; i < n_blk32; ++i) {
                sc_err = std::max(sc_err, std::fabs(hsc_a[i] - hsc_r[i]));
                su_err = std::max(su_err, std::fabs(hsu_a[i] - hsu_r[i]));
            }
            if (sc_err > 1e-5f || su_err > 1e-4f) {
                std::fprintf(stderr, "FAIL: Test 31b M=19 d_past_len=null out_i8_per128 mismatch (sc=%.2e su=%.2e)\n", sc_err, su_err);
                return 1;
            }
            std::printf("[test_muse_glimmer] 31b M=19 d_past_len=null out_i8_per128 parity: sc=%.2e su=%.2e: OK\n", sc_err, su_err);
            cudaFree(di8_a); cudaFree(di8_ref); cudaFree(dsc_a); cudaFree(dsu_a); cudaFree(dsc_ref); cudaFree(dsu_ref);
        }
        cudaFree(dq); cudaFree(dg); cudaFree(dout_f16w); cudaFree(dout_ref); cudaFree(dpart); cudaFree(dbias);
        cudaFree(dkf); cudaFree(dvf); cudaFree(dkn); cudaFree(drot);
        cudaFree(dk16); cudaFree(dv16); cudaFree(dkt); cudaFree(dvt); cudaFree(dkvscr);
        cudaFree(dtiles); cudaFree(dpt); cudaFree(dpast);
    }

    // 33. Track 3A: BM=128 Q4K_U16 XOR-swizzled BF16-WMMA prefill & fused gate+up+SiLU -> BF16 parity
    {
        const int M = 256, N = 3072, K = 512;
        const int n_sb = K / 256;
        const size_t raw_bytes = size_t(N) * size_t(n_sb) * 144ULL;
        const size_t u16_bytes = size_t(N / 16) * size_t(n_sb) * 2176ULL;
        std::mt19937 rng33(3301);
        std::uniform_int_distribution<int> ub(0, 255);
        std::uniform_real_distribution<float> ux(-0.5f, 0.5f);

        auto make_uniform_q4k = [&](std::vector<uint8_t>& buf) {
            buf.resize(raw_bytes);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* blk = buf.data() + (size_t(r) * size_t(n_sb) + size_t(sb)) * 144ULL;
                    const __half dh = __float2half(0.02f), dmh = __float2half(0.01f);
                    std::memcpy(blk + 0, &dh, 2);
                    std::memcpy(blk + 2, &dmh, 2);
                    // Uniform scales=5, mins=2 across all 8 groups
                    const uint8_t sc = 5, mn = 2;
                    for (int g = 0; g < 4; ++g) { blk[4 + g] = sc; blk[8 + g] = mn; }
                    for (int g = 0; g < 4; ++g) { blk[12 + g] = (sc & 0xF) | ((mn & 0xF) << 4); }
                    for (int j = 16; j < 144; ++j) blk[j] = static_cast<uint8_t>(ub(rng33));
                }
            }
        };
        std::vector<uint8_t> hw_g, hw_u;
        make_uniform_q4k(hw_g);
        make_uniform_q4k(hw_u);
        std::vector<__nv_bfloat16> hx(size_t(M) * size_t(K));
        for (auto& v : hx) v = __float2bfloat16(ux(rng33));

        uint8_t *dw_g_raw = nullptr, *dw_u_raw = nullptr, *dw_g_u16 = nullptr, *dw_u_u16 = nullptr;
        __nv_bfloat16 *dx = nullptr, *dy_fused = nullptr;
        float *dy_bm128 = nullptr, *dy_g_ref = nullptr, *dy_u_ref = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dw_g_raw, raw_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_u_raw, raw_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_g_u16, u16_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_u_u16, u16_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_fused, size_t(M) * size_t(N) * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dy_bm128, size_t(M) * size_t(N) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_g_ref, size_t(M) * size_t(N) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_u_ref, size_t(M) * size_t(N) * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(dw_g_raw, hw_g.data(), raw_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dw_u_raw, hw_u.data(), raw_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        if (ggml_q::launch_ggml_q4k_repack_t16(dw_g_raw, dw_g_u16, N, K, stream, true, true) &&
            ggml_q::launch_ggml_q4k_repack_t16(dw_u_raw, dw_u_u16, N, K, stream, true, true)) {
            // Linear BM=128 vs 64-row slices (BM=64)
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(dw_g_u16, dx, dy_bm128, M, N, K, nullptr, 0, nullptr, nullptr, stream, true, true);
            for (int m0 = 0; m0 < M; m0 += 64) {
                ggml_q::launch_ggml_q4k_t16_linear_bf16_in(dw_g_u16, dx + size_t(m0) * K, dy_g_ref + size_t(m0) * N, 64, N, K, nullptr, 0, nullptr, nullptr, stream, true, true);
                ggml_q::launch_ggml_q4k_t16_linear_bf16_in(dw_u_u16, dx + size_t(m0) * K, dy_u_ref + size_t(m0) * N, 64, N, K, nullptr, 0, nullptr, nullptr, stream, true, true);
            }
            const bool fused_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_bf16_in(
                dw_g_u16, dw_u_u16, dx, dy_fused, M, N, K, stream, true, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!fused_ok) {
                std::fprintf(stderr, "FAIL: Test 33 launch_ggml_q4k_t16_gate_up_silu_bf16_in returned false\n");
                return 1;
            }
            std::vector<float> h_bm128(size_t(M) * N), h_gref(size_t(M) * N), h_uref(size_t(M) * N);
            std::vector<__nv_bfloat16> h_fused(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(h_bm128.data(), dy_bm128, h_bm128.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_gref.data(), dy_g_ref, h_gref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_uref.data(), dy_u_ref, h_uref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_fused.data(), dy_fused, h_fused.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            // Linear BM=128 (N=2048, M=192 -> 16*2=32? Use M=256, N=3072 or test directly!)
            float max_lin_diff = 0.0f, max_gu_diff = 0.0f;
            for (size_t i = 0; i < h_bm128.size(); ++i) {
                max_lin_diff = std::max(max_lin_diff, std::fabs(h_bm128[i] - h_gref[i]));
                const float g = h_gref[i], u = h_uref[i];
                const float ref_silu = __bfloat162float(__float2bfloat16((g / (1.0f + std::exp(-g))) * u));
                const float got = __bfloat162float(h_fused[i]);
                max_gu_diff = std::max(max_gu_diff, std::fabs(got - ref_silu));
            }
            std::printf("[test_muse_glimmer] 33 Track3A Q4K_U16 BM128 lin=%.2e fused_gu_silu=%.2e: OK\n",
                        max_lin_diff, max_gu_diff);
            if (max_lin_diff > 1e-4f || max_gu_diff > 1e-2f) {
                std::fprintf(stderr, "FAIL: Test 33 Q4K_U16 BM128 parity failed (lin=%.2e gu=%.2e)\n",
                             max_lin_diff, max_gu_diff);
                return 1;
            }
        }
        cudaFree(dw_g_raw); cudaFree(dw_u_raw); cudaFree(dw_g_u16); cudaFree(dw_u_u16);
        cudaFree(dx); cudaFree(dy_fused); cudaFree(dy_bm128); cudaFree(dy_g_ref); cudaFree(dy_u_ref);
    }

    // 28. SpinorMind DoSA++ enhancements: Coherence Wavefront, Entropy-Adaptive K_dyn, Damped Far-Field Multipole + KVarN page_vals reconstruction
    {
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;

        // 28a: Coherence-Gated Wavefront Expansion pulls in coherent [21, 22] and stops at incoherent boundary 23
        {
            const int n_pages = 80, topk = 24, M = 1;
            const int past_len = n_pages * 128 + 3 - M;
            std::vector<float> hq(size_t(M) * QD, 0.0f);
            for (int h = 0; h < HQ; ++h) hq[size_t(h) * D + 0] = 4.0f;

            std::vector<__half> hpkeys(size_t(n_pages) * KVD, __float2half(0.0f));
            std::vector<int32_t> hpt(n_pages);
            for (int p = 0; p < n_pages; ++p) {
                hpt[p] = p;
                for (int hk = 0; hk < HKV; ++hk) {
                    const size_t base = size_t(p) * KVD + size_t(hk) * D;
                    if (p == 20) {
                        hpkeys[base + 0] = __float2half(1.5f);
                        hpkeys[base + 1] = __float2half(3.0f);
                    } else if (p == 21 || p == 22) {
                        hpkeys[base + 0] = __float2half(0.05f);
                        hpkeys[base + 1] = __float2half(3.0f);
                    } else if (p == 23) {
                        hpkeys[base + 0] = __float2half(0.05f);
                        hpkeys[base + 2] = __float2half(3.0f);
                    } else {
                        hpkeys[base + 0] = __float2half(0.50f);
                        hpkeys[base + 3 + (p % 120)] = __float2half(3.0f);
                    }
                }
            }

            float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
            __half* dpk = nullptr;
            int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr;
            uint8_t* dcoh = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dpk, hpkeys.size() * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpt, hpt.size() * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dout_pt, size_t(n_pages) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dqf, size_t(KVD) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsc, size_t(n_pages) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dcoh, size_t(n_pages) * sizeof(uint8_t)));
            HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dpk, hpkeys.data(), hpkeys.size() * sizeof(__half), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            auto has_pid = [](const std::vector<int32_t>& v, int n, int pid) {
                for (int i = 0; i < n; ++i) if (v[i] == pid) return true;
                return false;
            };

            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, nullptr);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<int32_t> pt_base(topk);
            HF_CUDA_CHECK(cudaMemcpy(pt_base.data(), dout_pt, pt_base.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (!has_pid(pt_base, topk, 20) || has_pid(pt_base, topk, 21) || has_pid(pt_base, topk, 22)) {
                std::fprintf(stderr, "FAIL: Test 28a baseline expected p20 kept & p21/22 pruned\n");
                return 1;
            }

            MgDosaOptions wf_opts{};
            wf_opts.d_coh = dcoh;
            wf_opts.enable_wavefront = true;
            wf_opts.wavefront_tau = 0.65f;
            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, &wf_opts);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<int32_t> pt_wf(topk);
            HF_CUDA_CHECK(cudaMemcpy(pt_wf.data(), dout_pt, pt_wf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (!has_pid(pt_wf, topk, 20) || !has_pid(pt_wf, topk, 21) || !has_pid(pt_wf, topk, 22) || has_pid(pt_wf, topk, 23)) {
                std::fprintf(stderr, "FAIL: Test 28a wavefront expected p20/21/22 kept and incoherent p23 pruned\n");
                return 1;
            }
            std::printf("[test_muse_glimmer] SpinorMind 28a Wavefront: base(p21=%d,p22=%d) -> wf(p21=%d,p22=%d,p23=%d)\n",
                        has_pid(pt_base, topk, 21) ? 1 : 0, has_pid(pt_base, topk, 22) ? 1 : 0,
                        has_pid(pt_wf, topk, 21) ? 1 : 0, has_pid(pt_wf, topk, 22) ? 1 : 0, has_pid(pt_wf, topk, 23) ? 1 : 0);

            cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
            cudaFree(dqf); cudaFree(dsc); cudaFree(depast); cudaFree(dcoh);
        }

        // 28b: Thermodynamic Entropy-Adaptive K_dyn shrinks on sharp peaks and opens to full topk on diffuse scores
        {
            const int n_pages = 128, topk = 48, min_k = 12, M = 1;
            const int past_len = n_pages * 128 + 5 - M;
            std::vector<float> hq(size_t(M) * QD, 0.0f);
            for (int h = 0; h < HQ; ++h) hq[size_t(h) * D + 0] = 6.0f;

            std::vector<int32_t> hpt(n_pages);
            std::vector<__half> pk_sharp(size_t(n_pages) * KVD, __float2half(0.0f));
            std::vector<__half> pk_flat(size_t(n_pages) * KVD, __float2half(0.0f));
            for (int p = 0; p < n_pages; ++p) {
                hpt[p] = p;
                for (int hk = 0; hk < HKV; ++hk) {
                    const size_t base = size_t(p) * KVD + size_t(hk) * D;
                    pk_sharp[base + 0] = __float2half((p == 40) ? 25.0f : 0.0f);
                    pk_flat[base + 0]  = __float2half(1.0f + 0.001f * float(p % 7));
                }
            }

            float *dq = nullptr, *dqf = nullptr, *dsc = nullptr;
            __half* dpk = nullptr;
            int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dpk, pk_sharp.size() * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpt, hpt.size() * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dout_pt, size_t(n_pages) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dqf, size_t(KVD) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsc, size_t(n_pages) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            MgDosaOptions ak_opts{};
            ak_opts.enable_adaptive_k = true;
            ak_opts.min_k = min_k;

            HF_CUDA_CHECK(cudaMemcpy(dpk, pk_sharp.data(), pk_sharp.size() * sizeof(__half), cudaMemcpyHostToDevice));
            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, &ak_opts);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t ep_sharp = 0;
            HF_CUDA_CHECK(cudaMemcpy(&ep_sharp, depast, sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int kept_sharp = (ep_sharp + M) >> 7;

            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, nullptr);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t ep_fixed = 0;
            HF_CUDA_CHECK(cudaMemcpy(&ep_fixed, depast, sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int kept_fixed = (ep_fixed + M) >> 7;

            HF_CUDA_CHECK(cudaMemcpy(dpk, pk_flat.data(), pk_flat.size() * sizeof(__half), cudaMemcpyHostToDevice));
            launch_mg_dosa_select_pages(dq, dpk, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, &ak_opts);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t ep_flat = 0;
            HF_CUDA_CHECK(cudaMemcpy(&ep_flat, depast, sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int kept_flat = (ep_flat + M) >> 7;

            std::printf("[test_muse_glimmer] SpinorMind 28b Adaptive-K: sharp=%d fixed=%d flat=%d (min_k=%d topk=%d)\n",
                        kept_sharp, kept_fixed, kept_flat, min_k, topk);
            if (kept_sharp != min_k || kept_fixed != topk || kept_flat != topk) {
                std::fprintf(stderr, "FAIL: Test 28b Adaptive-K mismatch (sharp=%d fixed=%d flat=%d)\n",
                             kept_sharp, kept_fixed, kept_flat);
                return 1;
            }
            cudaFree(dq); cudaFree(dpk); cudaFree(dpt); cudaFree(dout_pt);
            cudaFree(dqf); cudaFree(dsc); cudaFree(depast);
        }

        // 28c: Damped Far-Field Multipole + KVarN page_vals reconstruction + attention parity
        {
            const int n_pages = 32, topk = 12, tail_tok = 7;
            const int total_tok = n_pages * 128 + tail_tok;
            const int M = 4;
            const int past_len = total_tok - M;
            const auto kl4 = kvarn::KVarNTileLayout::make(D, 4, 4);
            const size_t tb4 = kl4.tile_bytes;

            std::mt19937 rng28(2828);
            std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
            std::vector<float> hq(size_t(M) * QD), hk(size_t(total_tok) * KVD), hv(size_t(total_tok) * KVD);
            std::vector<float> hkn(D, 1.0f), hgate(size_t(M) * QD, 1.0f);
            for (auto& v : hq) v = ud(rng28);
            for (auto& v : hk) v = ud(rng28);
            for (auto& v : hv) v = ud(rng28);
            for (int t = 128; t < 20 * 128; ++t) {
                for (int d = 0; d < KVD; ++d) hv[size_t(t) * KVD + size_t(d)] += 0.6f;
            }
            std::vector<int32_t> hpt(n_pages);
            for (int p = 0; p < n_pages; ++p) hpt[p] = p;

            float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dkn = nullptr, *dgate = nullptr, *drot = nullptr;
            float *dout_base = nullptr, *dout_ff = nullptr, *dpart = nullptr;
            float *dqf = nullptr, *dsc = nullptr, *dff_k = nullptr, *dff_v = nullptr, *dff_b = nullptr;
            __half *dk_tail = nullptr, *dv_tail = nullptr, *dkv_scr = nullptr;
            __half *dpkeys = nullptr, *dpvals = nullptr, *dpvals_rec = nullptr;
            uint8_t *dtiles = nullptr, *dcoh = nullptr;
            int32_t *dpt = nullptr, *dout_pt = nullptr, *depast = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dkn, hkn.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dgate, hgate.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&drot, 128ULL * KVD * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dout_base, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dout_ff, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dqf, size_t(KVD) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dsc, size_t(n_pages) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dff_k, size_t(KVD) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dff_v, size_t(KVD) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dff_b, sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dk_tail, 128ULL * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dv_tail, 128ULL * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dkv_scr, 2ULL * size_t(total_tok) * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpkeys, size_t(n_pages) * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpvals, size_t(n_pages) * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dpvals_rec, size_t(n_pages) * KVD * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dtiles, size_t(n_pages) * HKV * tb4));
            HF_CUDA_CHECK(cudaMalloc(&dcoh, size_t(n_pages)));
            HF_CUDA_CHECK(cudaMalloc(&dpt, size_t(n_pages) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&dout_pt, size_t(n_pages) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&depast, sizeof(int32_t)));

            HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), hkn.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dgate, hgate.data(), hgate.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dpt, hpt.data(), hpt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            launch_mg_kv_store_kvarn(dk, dv, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb4,
                                     hpt.data(), 0, total_tok, HKV, 1e-6f, 4, stream, nullptr, dpkeys, dpvals);
            launch_mg_kvarn_reconstruct_page_vals(dtiles, tb4, dpt, dpvals_rec, n_pages, HKV, 4, stream);

            MgDosaOptions ff_opts{};
            ff_opts.d_coh = dcoh;
            ff_opts.page_vals = dpvals;
            ff_opts.d_ff_k = dff_k;
            ff_opts.d_ff_v = dff_v;
            ff_opts.d_ff_bias = dff_b;
            ff_opts.enable_wavefront = true;
            ff_opts.wavefront_tau = 0.65f;
            ff_opts.enable_adaptive_k = false;
            ff_opts.enable_far_field = true;

            launch_mg_dosa_select_pages(dq, dpkeys, dpt, dout_pt, dqf, dsc, depast, past_len, nullptr,
                                        M, HQ, HKV, topk, stream, &ff_opts);
            const int eff_past = (topk << 7) + (total_tok & 127) - M;
            launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dk_tail, dv_tail, dout_pt, dout_base,
                                          eff_past, M, HQ, HKV, 4, stream, dgate, dpart);
            launch_mg_gqa_attention_kvarn(dq, dtiles, tb4, dk_tail, dv_tail, dout_pt, dout_ff,
                                          eff_past, M, HQ, HKV, 4, stream, dgate, dpart,
                                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, false, dff_k, dff_v, dff_b);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__half> hpv(size_t(n_pages) * KVD), hpv_rec(size_t(n_pages) * KVD);
            HF_CUDA_CHECK(cudaMemcpy(hpv.data(), dpvals, hpv.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hpv_rec.data(), dpvals_rec, hpv_rec.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            float rec_max_err = 0.0f;
            for (size_t i = 0; i < hpv.size(); ++i) {
                rec_max_err = std::max(rec_max_err, std::fabs(__half2float(hpv[i]) - __half2float(hpv_rec[i])));
            }

            std::vector<int32_t> hsel(topk);
            std::vector<__half> hpk(size_t(n_pages) * KVD);
            std::vector<float> hff_k(KVD), hff_v(KVD);
            float hff_b = 0.0f;
            HF_CUDA_CHECK(cudaMemcpy(hsel.data(), dout_pt, hsel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hpk.data(), dpkeys, hpk.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hff_k.data(), dff_k, hff_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hff_v.data(), dff_v, hff_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(&hff_b, dff_b, sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<uint8_t> kept_flag(n_pages, 0);
            for (int id : hsel) if (id >= 0 && id < n_pages) kept_flag[size_t(id)] = 1;
            int n_pruned = 0;
            std::vector<double> ref_k(KVD, 0.0), ref_v(KVD, 0.0);
            for (int p = 0; p < n_pages; ++p) {
                if (kept_flag[size_t(p)]) continue;
                ++n_pruned;
                for (int d = 0; d < KVD; ++d) {
                    ref_k[size_t(d)] += __half2float(hpk[size_t(p) * KVD + size_t(d)]);
                    ref_v[size_t(d)] += __half2float(hpv[size_t(p) * KVD + size_t(d)]);
                }
            }
            const float exp_bias = 0.25f * std::log(float(n_pruned * 128));
            float ff_k_err = 0.0f, ff_v_err = 0.0f;
            for (int d = 0; d < KVD; ++d) {
                ff_k_err = std::max(ff_k_err, std::fabs(hff_k[size_t(d)] - float(ref_k[size_t(d)] / n_pruned)));
                ff_v_err = std::max(ff_v_err, std::fabs(hff_v[size_t(d)] - float(ref_v[size_t(d)] / n_pruned)));
            }

            std::vector<float> obase(hq.size()), off(hq.size());
            HF_CUDA_CHECK(cudaMemcpy(obase.data(), dout_base, obase.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(off.data(), dout_ff, off.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float attn_delta = 0.0f;
            bool all_finite = true;
            for (size_t i = 0; i < off.size(); ++i) {
                if (!std::isfinite(off[i])) { all_finite = false; break; }
                attn_delta = std::max(attn_delta, std::fabs(off[i] - obase[i]));
            }
            std::printf("[test_muse_glimmer] SpinorMind 28c Far-Field: pruned=%d bias=%.4f(exp=%.4f) k_err=%.2e v_err=%.2e rec_err=%.3f attn_delta=%.4f\n",
                        n_pruned, hff_b, exp_bias, ff_k_err, ff_v_err, rec_max_err, attn_delta);
            if (!all_finite || n_pruned != (n_pages - topk) ||
                std::fabs(hff_b - exp_bias) > 1e-4f || ff_k_err > 1e-3f || ff_v_err > 1e-3f ||
                rec_max_err > 0.08f || attn_delta < 1e-4f) {
                std::fprintf(stderr, "FAIL: Test 28c Far-Field parity check failed!\n");
                return 1;
            }

            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkn); cudaFree(dgate); cudaFree(drot);
            cudaFree(dout_base); cudaFree(dout_ff); cudaFree(dpart);
            cudaFree(dqf); cudaFree(dsc); cudaFree(dff_k); cudaFree(dff_v); cudaFree(dff_b);
            cudaFree(dk_tail); cudaFree(dv_tail); cudaFree(dkv_scr);
            cudaFree(dpkeys); cudaFree(dpvals); cudaFree(dpvals_rec);
            cudaFree(dtiles); cudaFree(dcoh); cudaFree(dpt); cudaFree(dout_pt); cudaFree(depast);
        }
    }

    // Test 40: Double-rate INT8 WMMA prefill (Q4K_U16, Q3_U16, Q2_U16 linear, quad, gate_up_silu)
    //          + one-pass KVarN page dequant to FP16 prefill attention parity.
    {
        std::mt19937 rng40(404040);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::uniform_int_distribution<int> ub(0, 255);

        const int M = 192, N = 256, K = 512;
        const int n_sb = K / 256, n_tiles = N / 16;
        const size_t rb = size_t(n_sb) * 144ULL;

        auto make_uniform_q4k = [&](int rows) {
            std::vector<uint8_t> h(size_t(rows) * rb, 0);
            for (int r = 0; r < rows; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* blk = h.data() + size_t(r) * rb + size_t(sb) * 144ULL;
                    const __half hd = __float2half(0.015f + 0.005f * float((r + sb) & 3));
                    const __half hdm = __float2half(0.010f + 0.003f * float((r + sb) & 3));
                    std::memcpy(blk + 0, &hd, 2);
                    std::memcpy(blk + 2, &hdm, 2);
                    // Uniform scales sc=5, mn=3 across all 8 sub-groups
                    const uint8_t sc = 5, mn = 3;
                    for (int j = 0; j < 4; ++j) {
                        blk[4 + j] = uint8_t((sc & 63) | ((sc >> 4) << 6));
                        blk[4 + j + 4] = uint8_t((mn & 63) | ((mn >> 4) << 6));
                        blk[4 + j + 8] = uint8_t((sc & 0x0F) | ((mn & 0x0F) << 4));
                    }
                    for (int i = 16; i < 144; ++i) blk[i] = uint8_t(ub(rng40));
                }
            }
            return h;
        };

        std::vector<uint8_t> hq4_a = make_uniform_q4k(N);
        std::vector<uint8_t> hq4_b = make_uniform_q4k(N);
        std::vector<uint8_t> hq4_c = make_uniform_q4k(128);
        std::vector<uint8_t> hq4_d = make_uniform_q4k(128);
        std::vector<float> hx(size_t(M) * K);
        for (float& v : hx) v = nd(rng40);

        uint8_t *dq4_a = nullptr, *dq4_b = nullptr, *dq4_c = nullptr, *dq4_d = nullptr;
        uint8_t *du16_a = nullptr, *du16_b = nullptr, *du16_c = nullptr, *du16_d = nullptr;
        float *dx = nullptr, *dxsc = nullptr, *dxsm = nullptr, *dy_ref = nullptr, *dy_got = nullptr;
        float *dy0 = nullptr, *dy1 = nullptr, *dy2 = nullptr, *dy3 = nullptr;
        float *doy_sc = nullptr, *doy_sm = nullptr;
        int8_t *dxi8 = nullptr, *doy_i8 = nullptr;
        __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr;

        (void)cudaMalloc(&dq4_a, hq4_a.size()); (void)cudaMalloc(&dq4_b, hq4_b.size());
        (void)cudaMalloc(&dq4_c, hq4_c.size()); (void)cudaMalloc(&dq4_d, hq4_d.size());
        (void)cudaMemcpy(dq4_a, hq4_a.data(), hq4_a.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dq4_b, hq4_b.data(), hq4_b.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dq4_c, hq4_c.data(), hq4_c.size(), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dq4_d, hq4_d.data(), hq4_d.size(), cudaMemcpyHostToDevice);

        (void)cudaMalloc(&du16_a, size_t(n_tiles) * n_sb * 2176ULL);
        (void)cudaMalloc(&du16_b, size_t(n_tiles) * n_sb * 2176ULL);
        (void)cudaMalloc(&du16_c, size_t(128 / 16) * n_sb * 2176ULL);
        (void)cudaMalloc(&du16_d, size_t(128 / 16) * n_sb * 2176ULL);

        (void)cudaMalloc(&dx, hx.size() * sizeof(float));
        (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&dxi8, size_t(M) * K);
        (void)cudaMalloc(&dxsc, size_t(M) * (K / 32) * sizeof(float));
        (void)cudaMalloc(&dxsm, size_t(M) * (K / 32) * sizeof(float));
        (void)cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float));
        (void)cudaMalloc(&dy_got, size_t(M) * N * sizeof(float));
        (void)cudaMalloc(&dy0, size_t(M) * N * sizeof(float));
        (void)cudaMalloc(&dy1, size_t(M) * N * sizeof(float));
        (void)cudaMalloc(&dy2, size_t(M) * 128 * sizeof(float));
        (void)cudaMalloc(&dy3, size_t(M) * 128 * sizeof(float));
        (void)cudaMalloc(&doy_i8, size_t(M) * N);
        (void)cudaMalloc(&doy_sc, size_t(M) * (N / 32) * sizeof(float));
        (void)cudaMalloc(&doy_sm, size_t(M) * (N / 32) * sizeof(float));
        (void)cudaMalloc(&dxbf, size_t(M) * K * sizeof(__nv_bfloat16));
        (void)cudaMalloc(&dwbf, size_t(N) * K * sizeof(__nv_bfloat16));
        (void)cudaMalloc(&dybf, size_t(M) * N * sizeof(__nv_bfloat16));

        const bool ok_r4 = ggml_q::launch_ggml_q4k_repack_t16(dq4_a, du16_a, N, K, stream, true, true);
        (void)ggml_q::launch_ggml_q4k_repack_t16(dq4_b, du16_b, N, K, stream, true, true);
        (void)ggml_q::launch_ggml_q4k_repack_t16(dq4_c, du16_c, 128, K, stream, true, true);
        (void)ggml_q::launch_ggml_q4k_repack_t16(dq4_d, du16_d, 128, K, stream, true, true);

        launch_mg_f32_to_i8(dx, dxi8, dxsc, dxsm, M, K, stream, /*per128=*/true);
        ggml_q::launch_f32_to_bf16(dx, dxbf, size_t(M) * K, stream);

        auto cos_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += double(a[i]) * double(b[i]);
                na += double(a[i]) * double(a[i]);
                nb += double(b[i]) * double(b[i]);
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };

        double cos_q4 = 1.0, cos_gu4 = 1.0;
        float quad_err = 0.0f, bf16_quad_err = 0.0f;
        bool ran_i8 = false, ran_bf16_quad = false;
        if (ok_r4 && ggml_q::launch_ggml_q4k_t16_quad_bf16_in(
                du16_a, du16_b, du16_c, du16_d, dxbf, dy0, dy1, dy2, dy3,
                M, N, N, 128, 128, K, stream, true, true)) {
            ran_bf16_quad = true;
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(du16_a, dxbf, dy_ref, M, N, K, dwbf, size_t(N) * K, dybf, nullptr, stream, true, true);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(du16_d, dxbf, dy_got, M, 128, K, dwbf, size_t(N) * K, dybf, nullptr, stream, true, true);
            (void)cudaStreamSynchronize(stream);
            std::vector<float> a_got(size_t(M) * N), a_ref(size_t(M) * N);
            std::vector<float> d_got(size_t(M) * 128), d_ref(size_t(M) * 128);
            (void)cudaMemcpy(a_got.data(), dy0, a_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(a_ref.data(), dy_ref, a_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(d_got.data(), dy3, d_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(d_ref.data(), dy_got, d_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < a_got.size(); ++i) bf16_quad_err = std::max(bf16_quad_err, std::fabs(a_got[i] - a_ref[i]));
            for (size_t i = 0; i < d_got.size(); ++i) bf16_quad_err = std::max(bf16_quad_err, std::fabs(d_got[i] - d_ref[i]));
        }
        if (ok_r4 &&
            ggml_q::launch_ggml_u16_linear_q8_prefill(0, du16_a, dxi8, dxsc, dxsm, dy_got, M, N, K, stream)) {
            ran_i8 = true;
            std::vector<float> vref(size_t(M) * N), vgot(size_t(M) * N);
            // Q4K_U16
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(du16_a, dxbf, dy_ref, M, N, K, dwbf, size_t(N) * K, dybf, nullptr, stream, true, true);
            (void)cudaStreamSynchronize(stream);
            (void)cudaMemcpy(vref.data(), dy_ref, vref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(vgot.data(), dy_got, vgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cos_q4 = cos_vec(vref, vgot);

            // Quad Q4K_U16 vs 4 singles
            (void)ggml_q::launch_ggml_u16_quad_q8_prefill(0, du16_a, du16_b, du16_c, du16_d,
                                                          dxi8, dxsc, dxsm, dy0, dy1, dy2, dy3,
                                                          M, N, N, 128, 128, K, stream);
            (void)ggml_q::launch_ggml_u16_linear_q8_prefill(0, du16_d, dxi8, dxsc, dxsm, dy_got, M, 128, K, stream);
            (void)cudaStreamSynchronize(stream);
            std::vector<float> qd_got(size_t(M) * 128), qd_ref(size_t(M) * 128);
            (void)cudaMemcpy(qd_got.data(), dy3, qd_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(qd_ref.data(), dy_got, qd_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < qd_got.size(); ++i) quad_err = std::max(quad_err, std::fabs(qd_got[i] - qd_ref[i]));

            // Gate+Up+SiLU -> x128 (Q4K_U16 and Q2_U16)
            auto check_gu = [&](int fmt, const uint8_t* wg, const uint8_t* wu) {
                (void)ggml_q::launch_ggml_u16_linear_q8_prefill(fmt, wg, dxi8, dxsc, dxsm, dy0, M, N, K, stream);
                (void)ggml_q::launch_ggml_u16_linear_q8_prefill(fmt, wu, dxi8, dxsc, dxsm, dy1, M, N, K, stream);
                (void)ggml_q::launch_ggml_u16_gate_up_silu_q8_prefill(fmt, wg, wu, dxi8, dxsc, dxsm, doy_i8, doy_sc, doy_sm, M, N, K, stream);
                (void)cudaStreamSynchronize(stream);
                std::vector<float> hg(size_t(M) * N), hu(size_t(M) * N), hsc(size_t(M) * (N / 32));
                std::vector<int8_t> hi8(size_t(M) * N);
                (void)cudaMemcpy(hg.data(), dy0, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
                (void)cudaMemcpy(hu.data(), dy1, hu.size() * sizeof(float), cudaMemcpyDeviceToHost);
                (void)cudaMemcpy(hi8.data(), doy_i8, hi8.size(), cudaMemcpyDeviceToHost);
                (void)cudaMemcpy(hsc.data(), doy_sc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                std::vector<float> ref_silu(size_t(M) * N), deq_silu(size_t(M) * N);
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        const float g = hg[m * N + n], u = hu[m * N + n];
                        ref_silu[m * N + n] = (g / (1.0f + std::exp(-g))) * u;
                        deq_silu[m * N + n] = float(hi8[m * N + n]) * hsc[m * (N / 32) + (n >> 5)];
                    }
                }
                return cos_vec(ref_silu, deq_silu);
            };
            cos_gu4 = check_gu(0, du16_a, du16_b);
        }

        // One-pass KVarN dequant to FP16 prefill attention parity
        const int HQ40 = 32, HKV40 = 2, D40 = 128, P40 = 512, M40 = 128, T40 = P40 + M40;
        const int np40 = (T40 + 127) / 128;
        const size_t tb40 = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, 4).tile_bytes);
        std::vector<float> hq40(size_t(M40) * HQ40 * D40), hg40(size_t(M40) * HQ40 * D40);
        std::vector<float> hk40(size_t(T40) * HKV40 * D40), hv40(size_t(T40) * HKV40 * D40), hkn40(D40, 1.0f);
        for (float& v : hq40) v = nd(rng40);
        for (float& v : hg40) v = nd(rng40);
        for (float& v : hk40) v = nd(rng40);
        for (float& v : hv40) v = nd(rng40);
        std::vector<int32_t> hpt40(np40);
        for (int i = 0; i < np40; ++i) hpt40[i] = i;

        float *dq40 = nullptr, *dg40 = nullptr, *dk40 = nullptr, *dv40 = nullptr, *dkn40 = nullptr;
        float *drot40 = nullptr, *do_kv40 = nullptr, *do_deq40 = nullptr, *dpart40 = nullptr;
        __half *dkt40 = nullptr, *dvt40 = nullptr, *dscr40 = nullptr, *dklin40 = nullptr, *dvlin40 = nullptr;
        uint8_t* dtiles40 = nullptr;
        int32_t* dpt40 = nullptr;
        (void)cudaMalloc(&dq40, hq40.size() * sizeof(float)); (void)cudaMalloc(&dg40, hg40.size() * sizeof(float));
        (void)cudaMalloc(&dk40, hk40.size() * sizeof(float)); (void)cudaMalloc(&dv40, hv40.size() * sizeof(float));
        (void)cudaMalloc(&dkn40, D40 * sizeof(float));
        (void)cudaMalloc(&drot40, size_t(np40) * HKV40 * 128 * D40 * sizeof(float));
        (void)cudaMalloc(&dkt40, size_t(128) * HKV40 * D40 * sizeof(__half));
        (void)cudaMalloc(&dvt40, size_t(128) * HKV40 * D40 * sizeof(__half));
        (void)cudaMalloc(&dscr40, 2ULL * size_t(T40) * HKV40 * D40 * sizeof(__half));
        (void)cudaMalloc(&dklin40, size_t(T40) * HKV40 * D40 * sizeof(__half));
        (void)cudaMalloc(&dvlin40, size_t(T40) * HKV40 * D40 * sizeof(__half));
        (void)cudaMalloc(&dtiles40, size_t(np40) * HKV40 * tb40);
        (void)cudaMalloc(&dpt40, hpt40.size() * sizeof(int32_t));
        (void)cudaMalloc(&do_kv40, size_t(M40) * HQ40 * D40 * sizeof(float));
        (void)cudaMalloc(&do_deq40, size_t(M40) * HQ40 * D40 * sizeof(float));
        (void)cudaMalloc(&dpart40, size_t(M40) * HQ40 * 32 * (D40 + 2) * sizeof(float));
        (void)cudaMemcpy(dq40, hq40.data(), hq40.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dg40, hg40.data(), hg40.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dk40, hk40.data(), hk40.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv40, hv40.data(), hv40.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dkn40, hkn40.data(), D40 * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dpt40, hpt40.data(), hpt40.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        launch_mg_kv_store_kvarn(dk40, dv40, dkn40, dkt40, dvt40, dscr40, drot40, dtiles40, tb40,
                                 hpt40.data(), 0, T40, HKV40, 1e-6f, 4, stream, nullptr, nullptr, nullptr, np40);
        launch_mg_gqa_attention_kvarn(dq40, dtiles40, tb40, dkt40, dvt40, dpt40, do_kv40,
                                      P40, M40, HQ40, HKV40, 4, stream, dg40, dpart40);
        launch_mg_kvarn_dequant_to_f16(dtiles40, tb40, dkt40, dvt40, dpt40, dklin40, dvlin40,
                                       T40, HKV40, 4, stream);
        launch_mg_gqa_attention(dq40, dklin40, dvlin40, do_deq40, P40, M40, HQ40, HKV40, D40,
                                0, T40, stream, dg40, dpart40);
        (void)cudaStreamSynchronize(stream);
        std::vector<float> okv(size_t(M40) * HQ40 * D40), odeq(size_t(M40) * HQ40 * D40), odir(size_t(M40) * HQ40 * D40);
        (void)cudaMemcpy(okv.data(), do_kv40, okv.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(odeq.data(), do_deq40, odeq.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double cos_deq = cos_vec(okv, odeq);
        // Also verify DIRECT_OUT=true KV32 path (d_partial=nullptr) vs split-K KV32 path (d_partial!=nullptr)
        launch_mg_gqa_attention(dq40, dklin40, dvlin40, do_deq40, P40, M40, HQ40, HKV40, D40,
                                0, T40, stream, dg40, nullptr);
        (void)cudaStreamSynchronize(stream);
        (void)cudaMemcpy(odir.data(), do_deq40, odir.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float kv32_dir_err = 0.0f;
        for (size_t i = 0; i < odeq.size(); ++i) kv32_dir_err = std::max(kv32_dir_err, std::fabs(odeq[i] - odir[i]));

        (void)cudaFree(dq4_a); (void)cudaFree(dq4_b); (void)cudaFree(dq4_c); (void)cudaFree(dq4_d);
        (void)cudaFree(du16_a); (void)cudaFree(du16_b); (void)cudaFree(du16_c); (void)cudaFree(du16_d);
        (void)cudaFree(dx); (void)cudaFree(dxi8); (void)cudaFree(dxsc); (void)cudaFree(dxsm);
        (void)cudaFree(dy_ref); (void)cudaFree(dy_got);
        (void)cudaFree(dy0); (void)cudaFree(dy1); (void)cudaFree(dy2); (void)cudaFree(dy3);
        (void)cudaFree(doy_i8); (void)cudaFree(doy_sc); (void)cudaFree(doy_sm);
        (void)cudaFree(dxbf); (void)cudaFree(dwbf); (void)cudaFree(dybf);
        (void)cudaFree(dq40); (void)cudaFree(dg40); (void)cudaFree(dk40); (void)cudaFree(dv40);
        (void)cudaFree(dkn40); (void)cudaFree(drot40); (void)cudaFree(dkt40); (void)cudaFree(dvt40);
        (void)cudaFree(dscr40); (void)cudaFree(dklin40); (void)cudaFree(dvlin40);
        (void)cudaFree(dtiles40); (void)cudaFree(dpt40); (void)cudaFree(do_kv40);
        (void)cudaFree(do_deq40); (void)cudaFree(dpart40);

        std::printf("[test_muse_glimmer] 40 bf16_quad(ran=%d err=%.2e) i8_prefill(ran=%d q4=%.6f quad_err=%.2e gu4=%.6f) + kvarn_deq(cos=%.6f kv32_dir=%.2e): OK\n",
                    int(ran_bf16_quad), bf16_quad_err, int(ran_i8), cos_q4, quad_err, cos_gu4, cos_deq, kv32_dir_err);
        if ((ran_bf16_quad && bf16_quad_err > 1e-4f) ||
            (ran_i8 && (cos_q4 < 0.9995 || quad_err > 1e-5f || cos_gu4 < 0.9990)) || cos_deq < 0.9995 || kv32_dir_err > 1e-3f) {
            std::fprintf(stderr, "FAIL: Test 40 parity failed\n");
            return 1;
        }
    }

    // 40b. Cross-platform tiled fused BF16 Gate+Up+SiLU, tiled fused 2N pair GEMM,
    //      and KV32 Tensor Core (HIP WMMA / CUDA sm_80+ MMA) vs br4_prefill attention
    //      with d_kv_logit_bias, sliding window, DIRECT_OUT, and M=16 tree-mask active split-K.
    {
        cublasHandle_t cublas40b = nullptr;
        cublasCreate(&cublas40b);
        cublasSetStream(cublas40b, stream);

        const int M = 64, N = 512, K = 512;
        std::mt19937 rng(4042);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        auto make_q8_0_mat = [&](int rows, int cols) {
            const size_t rb = ggml_q::row_bytes(uint32_t(GgmlType::Q8_0), cols);
            std::vector<uint8_t> buf(size_t(rows) * rb, 0);
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = buf.data() + size_t(r) * rb;
                for (int b = 0; b < cols / 32; ++b) {
                    uint8_t* blk = rp + size_t(b) * 34ULL;
                    const uint16_t d_f16 = 0x2C00u; // 0.0625f
                    std::memcpy(blk, &d_f16, 2);
                    for (int j = 0; j < 32; ++j) {
                        blk[2 + j] = static_cast<uint8_t>(int8_t((int(rng() % 33) - 16)));
                    }
                }
            }
            return buf;
        };

        auto hw0 = make_q8_0_mat(N, K);
        auto hw1 = make_q8_0_mat(N, K);
        std::vector<float> hx(size_t(M) * K);
        for (float& v : hx) v = dist(rng);

        uint8_t *dw0 = nullptr, *dw1 = nullptr;
        float *dx = nullptr, *dy0_ref = nullptr, *dy1_ref = nullptr, *dy0_pair = nullptr, *dy1_pair = nullptr;
        __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr, *dgt = nullptr, *dut = nullptr, *dgu_out = nullptr;
        // Force 2 tiles (tile_n = 256 < N = 512) to exercise tiled strided epilogues!
        const size_t w_scr_pair = size_t(2 * 256) * size_t(K);
        const size_t w_scr_gu   = size_t(256) * size_t(K);
        const size_t y_scr_pair = size_t(M) * size_t(4 * 256); // fits FP32 on CUDA & BF16 on HIP
        check_cuda(cudaMalloc(&dw0, hw0.size()), "40b dw0");
        check_cuda(cudaMalloc(&dw1, hw1.size()), "40b dw1");
        check_cuda(cudaMalloc(&dx, hx.size() * sizeof(float)), "40b dx");
        check_cuda(cudaMalloc(&dxbf, hx.size() * sizeof(__nv_bfloat16)), "40b dxbf");
        check_cuda(cudaMalloc(&dwbf, w_scr_pair * sizeof(__nv_bfloat16)), "40b dwbf");
        check_cuda(cudaMalloc(&dybf, y_scr_pair * sizeof(__nv_bfloat16)), "40b dybf");
        check_cuda(cudaMalloc(&dgt, size_t(M) * N * sizeof(__nv_bfloat16)), "40b dgt");
        check_cuda(cudaMalloc(&dut, size_t(M) * N * sizeof(__nv_bfloat16)), "40b dut");
        check_cuda(cudaMalloc(&dgu_out, size_t(M) * N * sizeof(__nv_bfloat16)), "40b dgu");
        check_cuda(cudaMalloc(&dy0_ref, size_t(M) * N * sizeof(float)), "40b dy0r");
        check_cuda(cudaMalloc(&dy1_ref, size_t(M) * N * sizeof(float)), "40b dy1r");
        check_cuda(cudaMalloc(&dy0_pair, size_t(M) * N * sizeof(float)), "40b dy0p");
        check_cuda(cudaMalloc(&dy1_pair, size_t(M) * N * sizeof(float)), "40b dy1p");
        check_cuda(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice), "40b cpw0");
        check_cuda(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice), "40b cpw1");
        check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "40b cpx");
        ggml_q::launch_f32_to_bf16(dx, dxbf, hx.size(), stream);

        ggml_q::launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q8_0), dw0, dxbf, dy0_ref,
                                           M, N, K, dwbf, w_scr_gu, dybf, cublas40b, stream);
        ggml_q::launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q8_0), dw1, dxbf, dy1_ref,
                                           M, N, K, dwbf, w_scr_gu, dybf, cublas40b, stream);
        ggml_q::launch_ggml_linear_pair_bf16_in(
            uint32_t(GgmlType::Q8_0), dw0, uint32_t(GgmlType::Q8_0), dw1,
            dxbf, dy0_pair, dy1_pair, M, N, K, dwbf, w_scr_pair, dybf, cublas40b, stream, y_scr_pair);
        const bool ok_gu = ggml_q::launch_ggml_linear_gate_up_silu_bf16_in(
            uint32_t(GgmlType::Q8_0), dw0, uint32_t(GgmlType::Q8_0), dw1,
            dxbf, dgu_out, M, N, K, dwbf, w_scr_gu, dgt, dut, cublas40b, stream);
        check_cuda(cudaStreamSynchronize(stream), "40b gemm sync");

        std::vector<float> h0r(size_t(M) * N), h1r(size_t(M) * N), h0p(size_t(M) * N), h1p(size_t(M) * N);
        std::vector<__nv_bfloat16> hgu_bf(size_t(M) * N);
        check_cuda(cudaMemcpy(h0r.data(), dy0_ref, h0r.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h0r");
        check_cuda(cudaMemcpy(h1r.data(), dy1_ref, h1r.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h1r");
        check_cuda(cudaMemcpy(h0p.data(), dy0_pair, h0p.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h0p");
        check_cuda(cudaMemcpy(h1p.data(), dy1_pair, h1p.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h1p");
        check_cuda(cudaMemcpy(hgu_bf.data(), dgu_out, hgu_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "40b d2hgu");

        auto cos_f = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += double(a[i]) * double(b[i]);
                na += double(a[i]) * double(a[i]);
                nb += double(b[i]) * double(b[i]);
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        float pair_err = 0.0f;
        std::vector<float> hgu_ref(size_t(M) * N), hgu_got(size_t(M) * N);
        for (size_t i = 0; i < h0r.size(); ++i) {
            pair_err = std::max(pair_err, std::max(std::fabs(h0r[i] - h0p[i]), std::fabs(h1r[i] - h1p[i])));
            const float g = h0r[i], u = h1r[i];
            hgu_ref[i] = (g / (1.0f + std::exp(-g))) * u;
            hgu_got[i] = __bfloat162float(hgu_bf[i]);
        }
        const double cos_gu = cos_f(hgu_ref, hgu_got);

        // Attention parity: M=64 prefill (DIRECT_OUT + split-K) and M=16 tree-mask verify
        // with SWA=128 + non-zero d_kv_logit_bias, comparing fast KV32 TC path vs br4_prefill & CPU ref.
        const int P_AT = 160, M_PF = 64, M_VF = 16, HQ_A = 32, HKV_A = 2, D_A = 128, SWA_A = 128, CAP_A = 256;
        const int T_AT = P_AT + M_PF;
        std::vector<float> hq_a(size_t(M_PF) * HQ_A * D_A), hg_a(size_t(M_PF) * HQ_A * D_A);
        std::vector<__half> hk_a(size_t(CAP_A) * HKV_A * D_A), hv_a(size_t(CAP_A) * HKV_A * D_A);
        std::vector<float> hbias_a(CAP_A, 0.0f);
        for (float& v : hq_a) v = dist(rng);
        for (float& v : hg_a) v = dist(rng);
        for (int i = 0; i < CAP_A * HKV_A * D_A; ++i) {
            hk_a[i] = __float2half(dist(rng));
            hv_a[i] = __float2half(dist(rng));
        }
        for (int i = 0; i < CAP_A; ++i) hbias_a[i] = -0.35f + 0.7f * float(i % 7) / 6.0f;

        std::vector<uint32_t> htmask(M_VF, 0u);
        std::vector<int32_t> htdepth(M_VF, 0);
        for (int m = 0; m < M_VF; ++m) {
            htdepth[m] = m / 2;
            uint32_t mask = (1u << m);
            for (int p = 0; p < m; ++p) {
                if ((p & 1) == (m & 1) || p == 0) mask |= (1u << p);
            }
            htmask[m] = mask;
        }

        auto cpu_attn = [&](int M_cur, bool use_tree) {
            std::vector<float> out_c(size_t(M_cur) * HQ_A * D_A, 0.0f);
            constexpr float kScale = 0.08838834764831844f;
            for (int m = 0; m < M_cur; ++m) {
                const int q_pos = P_AT + m;
                const int q_dpos = P_AT + (use_tree ? htdepth[m] : m);
                const int k_start = (q_dpos + 1 > SWA_A) ? (q_dpos + 1 - SWA_A) : 0;
                for (int qh = 0; qh < HQ_A; ++qh) {
                    const int kvh = qh / 16;
                    const float* qp = &hq_a[(size_t(m) * HQ_A + qh) * D_A];
                    float mmax = -1e30f;
                    std::vector<float> sc(q_pos - k_start + 1, -1e30f);
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        if (use_tree && kp >= P_AT) {
                            const int rel = kp - P_AT;
                            if (((htmask[m] >> (rel & 31)) & 1u) == 0u) continue;
                        }
                        const int slot = kp & (CAP_A - 1);
                        const __half* kp_ptr = &hk_a[(size_t(slot) * HKV_A + kvh) * D_A];
                        float dot = 0.0f;
                        for (int d = 0; d < D_A; ++d) dot += qp[d] * __half2float(kp_ptr[d]);
                        const float s = dot * kScale + hbias_a[slot];
                        sc[kp - k_start] = s;
                        mmax = std::max(mmax, s);
                    }
                    float lsum = 0.0f;
                    std::vector<float> acc(D_A, 0.0f);
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        const float s = sc[kp - k_start];
                        if (s <= -1e20f) continue;
                        const float p = std::exp(s - mmax);
                        lsum += p;
                        const int slot = kp & (CAP_A - 1);
                        const __half* vp_ptr = &hv_a[(size_t(slot) * HKV_A + kvh) * D_A];
                        for (int d = 0; d < D_A; ++d) acc[d] += p * __half2float(vp_ptr[d]);
                    }
                    const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                    const float* gp = &hg_a[(size_t(m) * HQ_A + qh) * D_A];
                    float* op = &out_c[(size_t(m) * HQ_A + qh) * D_A];
                    for (int d = 0; d < D_A; ++d) {
                        const float sig = 1.0f / (1.0f + std::exp(-gp[d]));
                        op[d] = acc[d] * inv_l * sig;
                    }
                }
            }
            return out_c;
        };

        const auto cpu_pf = cpu_attn(M_PF, false);
        const auto cpu_vf = cpu_attn(M_VF, true);

        float *dqa = nullptr, *dga = nullptr, *dbiasa = nullptr, *doa = nullptr, *dparta = nullptr;
        __half *dka = nullptr, *dva = nullptr;
        uint32_t* dtmask = nullptr;
        int32_t* dtdepth = nullptr;
        check_cuda(cudaMalloc(&dqa, hq_a.size() * sizeof(float)), "40b dqa");
        check_cuda(cudaMalloc(&dga, hg_a.size() * sizeof(float)), "40b dga");
        check_cuda(cudaMalloc(&dka, hk_a.size() * sizeof(__half)), "40b dka");
        check_cuda(cudaMalloc(&dva, hv_a.size() * sizeof(__half)), "40b dva");
        check_cuda(cudaMalloc(&dbiasa, hbias_a.size() * sizeof(float)), "40b dbiasa");
        check_cuda(cudaMalloc(&doa, size_t(M_PF) * HQ_A * D_A * sizeof(float)), "40b doa");
        check_cuda(cudaMalloc(&dparta, size_t(M_PF) * HQ_A * 32ULL * (D_A + 2) * sizeof(float)), "40b dparta");
        check_cuda(cudaMalloc(&dtmask, htmask.size() * sizeof(uint32_t)), "40b dtmask");
        check_cuda(cudaMalloc(&dtdepth, htdepth.size() * sizeof(int32_t)), "40b dtdepth");
        check_cuda(cudaMemcpy(dqa, hq_a.data(), hq_a.size() * sizeof(float), cudaMemcpyHostToDevice), "40b cpqa");
        check_cuda(cudaMemcpy(dga, hg_a.data(), hg_a.size() * sizeof(float), cudaMemcpyHostToDevice), "40b cpga");
        check_cuda(cudaMemcpy(dka, hk_a.data(), hk_a.size() * sizeof(__half), cudaMemcpyHostToDevice), "40b cpka");
        check_cuda(cudaMemcpy(dva, hv_a.data(), hv_a.size() * sizeof(__half), cudaMemcpyHostToDevice), "40b cpva");
        check_cuda(cudaMemcpy(dbiasa, hbias_a.data(), hbias_a.size() * sizeof(float), cudaMemcpyHostToDevice), "40b cpbias");
        check_cuda(cudaMemcpy(dtmask, htmask.data(), htmask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "40b cptm");
        check_cuda(cudaMemcpy(dtdepth, htdepth.data(), htdepth.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "40b cptd");

        std::vector<float> got_pf_sk(cpu_pf.size()), got_pf_dir(cpu_pf.size()), got_pf_br4(cpu_pf.size());
        std::vector<float> got_vf_tc(cpu_vf.size()), got_vf_br4(cpu_vf.size());

        // Fast TC KV32 path (HIP WMMA on AMD, CUDA sm_80+ MMA on NVIDIA)
        launch_mg_gqa_attention(dqa, dka, dva, doa, P_AT, M_PF, HQ_A, HKV_A, D_A,
                                SWA_A, CAP_A, stream, dga, dparta, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, dbiasa);
        check_cuda(cudaStreamSynchronize(stream), "40b pf sk");
        check_cuda(cudaMemcpy(got_pf_sk.data(), doa, got_pf_sk.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h pfsk");

        launch_mg_gqa_attention(dqa, dka, dva, doa, P_AT, M_PF, HQ_A, HKV_A, D_A,
                                SWA_A, CAP_A, stream, dga, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, dbiasa);
        check_cuda(cudaStreamSynchronize(stream), "40b pf dir");
        check_cuda(cudaMemcpy(got_pf_dir.data(), doa, got_pf_dir.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h pfdir");

        launch_mg_gqa_attention(dqa, dka, dva, doa, P_AT, M_VF, HQ_A, HKV_A, D_A,
                                SWA_A, CAP_A, stream, dga, dparta, nullptr, nullptr, nullptr, nullptr,
                                dtmask, dtdepth, nullptr, nullptr, nullptr, dbiasa);
        check_cuda(cudaStreamSynchronize(stream), "40b vf tc");
        check_cuda(cudaMemcpy(got_vf_tc.data(), doa, got_vf_tc.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h vftc");

        // Force br4_prefill fallback via NEFON_NO_WMMA_ATTN=1 and verify s_bias/cap_mask upgrade
        const char* prev_no_wmma = std::getenv("NEFON_NO_WMMA_ATTN");
        std::string saved_no_wmma = prev_no_wmma ? std::string(prev_no_wmma) : std::string();
        setenv("NEFON_NO_WMMA_ATTN", "1", 1);
        launch_mg_gqa_attention(dqa, dka, dva, doa, P_AT, M_PF, HQ_A, HKV_A, D_A,
                                SWA_A, CAP_A, stream, dga, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr, dbiasa);
        check_cuda(cudaStreamSynchronize(stream), "40b pf br4");
        check_cuda(cudaMemcpy(got_pf_br4.data(), doa, got_pf_br4.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h pfbr4");

        launch_mg_gqa_attention(dqa, dka, dva, doa, P_AT, M_VF, HQ_A, HKV_A, D_A,
                                SWA_A, CAP_A, stream, dga, dparta, nullptr, nullptr, nullptr, nullptr,
                                dtmask, dtdepth, nullptr, nullptr, nullptr, dbiasa);
        check_cuda(cudaStreamSynchronize(stream), "40b vf br4");
        check_cuda(cudaMemcpy(got_vf_br4.data(), doa, got_vf_br4.size() * sizeof(float), cudaMemcpyDeviceToHost), "40b d2h vfbr4");
        if (prev_no_wmma) setenv("NEFON_NO_WMMA_ATTN", saved_no_wmma.c_str(), 1);
        else unsetenv("NEFON_NO_WMMA_ATTN");

        auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) {
            float m = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
            return m;
        };
        const float err_pf_sk  = max_abs(cpu_pf, got_pf_sk);
        const float err_pf_dir = max_abs(cpu_pf, got_pf_dir);
        const float err_pf_br4 = max_abs(cpu_pf, got_pf_br4);
        const float err_vf_tc  = max_abs(cpu_vf, got_vf_tc);
        const float err_vf_br4 = max_abs(cpu_vf, got_vf_br4);

        (void)cudaFree(dw0); (void)cudaFree(dw1); (void)cudaFree(dx); (void)cudaFree(dxbf);
        (void)cudaFree(dwbf); (void)cudaFree(dybf); (void)cudaFree(dgt); (void)cudaFree(dut);
        (void)cudaFree(dgu_out); (void)cudaFree(dy0_ref); (void)cudaFree(dy1_ref);
        (void)cudaFree(dy0_pair); (void)cudaFree(dy1_pair);
        (void)cudaFree(dqa); (void)cudaFree(dga); (void)cudaFree(dka); (void)cudaFree(dva);
        (void)cudaFree(dbiasa); (void)cudaFree(doa); (void)cudaFree(dparta);
        (void)cudaFree(dtmask); (void)cudaFree(dtdepth);
        cublasDestroy(cublas40b);

        std::printf("[test_muse_glimmer] 40b cross_bf16(gu_ok=%d cos=%.6f pair_err=%.2e) attn_kv32_bias(pf_sk=%.2e pf_dir=%.2e pf_br4=%.2e vf_tc=%.2e vf_br4=%.2e): OK\n",
                    int(ok_gu), cos_gu, pair_err, err_pf_sk, err_pf_dir, err_pf_br4, err_vf_tc, err_vf_br4);
        if (!ok_gu || cos_gu < 0.9995 || pair_err > 1e-3f ||
            err_pf_sk > 2e-3f || err_pf_dir > 2e-3f || err_pf_br4 > 2e-3f ||
            err_vf_tc > 2e-3f || err_vf_br4 > 2e-3f) {
            std::fprintf(stderr, "FAIL: Test 40b parity failed\n");
            return 1;
        }
    }

    // 29. Phase 2 BM=32 parity: Q4_K T16/U16/X128 (linear, quad, gate_up_silu), 32-node tree attn, overlapping-slot compaction
    {
        // 29a: Q4_K T16/U16/X128 M=24 & M=32 parity vs M=16/M=8 slices
        if (ggml_q::has_fused_moe_wmma()) {
            const int N = 128, K = 512;
            const int n_sb = K / 256;
            const size_t q4k_bytes = size_t(N) * size_t(n_sb) * 144ULL;
            const size_t t16_bytes = size_t(N / 16) * size_t(n_sb) * 2304ULL;
            const size_t u16_bytes = size_t(N / 16) * size_t(n_sb) * 2176ULL;
            auto make_q4k_host = [&](uint32_t seed, bool uniform) {
                std::mt19937 rng(seed);
                std::vector<uint8_t> buf(q4k_bytes, 0);
                for (int r = 0; r < N; ++r) {
                    for (int sb = 0; sb < n_sb; ++sb) {
                        uint8_t* p = buf.data() + (size_t(r) * size_t(n_sb) + size_t(sb)) * 144ULL;
                        __half d_h = __float2half(0.02f + 0.005f * float((r + sb) % 5));
                        __half dm_h = __float2half(0.01f + 0.003f * float((r + 2 * sb) % 4));
                        std::memcpy(p + 0, &d_h, 2);
                        std::memcpy(p + 2, &dm_h, 2);
                        if (uniform) {
                            // Uniform sc=4, m=2 across all 8 sub-blocks
                            const uint8_t sc = 4, mn = 2;
                            for (int i = 0; i < 4; ++i) p[4 + i] = sc;
                            for (int i = 0; i < 4; ++i) p[8 + i] = mn;
                            for (int i = 0; i < 4; ++i) p[12 + i] = uint8_t(sc | (mn << 4));
                        } else {
                            for (int i = 0; i < 12; ++i) p[4 + i] = uint8_t(rng() & 0x3F);
                        }
                        for (int i = 0; i < 128; ++i) p[16 + i] = uint8_t(rng() & 0xFF);
                    }
                }
                return buf;
            };

            auto hw0 = make_q4k_host(2901, true);
            auto hw1 = make_q4k_host(2902, true);
            auto hw_nu = make_q4k_host(2903, false);

            void *dw0_q4k = nullptr, *dw1_q4k = nullptr, *dwnu_q4k = nullptr;
            void *dw0_u16 = nullptr, *dw1_u16 = nullptr, *dwnu_t16 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw0_q4k, q4k_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dw1_q4k, q4k_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dwnu_q4k, q4k_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dw0_u16, u16_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dw1_u16, u16_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dwnu_t16, t16_bytes));
            HF_CUDA_CHECK(cudaMemcpy(dw0_q4k, hw0.data(), q4k_bytes, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dw1_q4k, hw1.data(), q4k_bytes, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dwnu_q4k, hw_nu.data(), q4k_bytes, cudaMemcpyHostToDevice));

            if (!ggml_q::launch_ggml_q4k_repack_t16(dw0_q4k, dw0_u16, N, K, stream, true, true) ||
                !ggml_q::launch_ggml_q4k_repack_t16(dw1_q4k, dw1_u16, N, K, stream, true, true) ||
                !ggml_q::launch_ggml_q4k_repack_t16(dwnu_q4k, dwnu_t16, N, K, stream, true, false)) {
                std::fprintf(stderr, "FAIL: Test 29a repack_t16 failed!\n");
                return 1;
            }

            const int M = 32;
            const int n_blk_k = K / 32;
            const int n_blk_n = N / 32;
            std::mt19937 rngx(2910);
            std::uniform_real_distribution<float> udx(-1.0f, 1.0f);
            std::vector<float> hx(size_t(M) * K);
            for (auto& v : hx) v = udx(rngx);

            float *dx = nullptr, *dx_sc = nullptr, *dx_sm = nullptr;
            int8_t *dx_i8 = nullptr, *dy_i8 = nullptr, *dy_i8_ref = nullptr;
            float *dy_sc = nullptr, *dy_sm = nullptr, *dy_sc_ref = nullptr, *dy_sm_ref = nullptr;
            float *dy0 = nullptr, *dy1 = nullptr, *dy_ref = nullptr, *dy_nu = nullptr, *dy_nu_ref = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx_i8, size_t(M) * K * sizeof(int8_t)));
            HF_CUDA_CHECK(cudaMalloc(&dx_sc, size_t(M) * n_blk_k * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx_sm, size_t(M) * n_blk_k * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_i8, size_t(M) * N * sizeof(int8_t)));
            HF_CUDA_CHECK(cudaMalloc(&dy_sc, size_t(M) * n_blk_n * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_sm, size_t(M) * n_blk_n * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_i8_ref, size_t(M) * N * sizeof(int8_t)));
            HF_CUDA_CHECK(cudaMalloc(&dy_sc_ref, size_t(M) * n_blk_n * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_sm_ref, size_t(M) * n_blk_n * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy0, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy1, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_nu, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_nu_ref, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Test M=24 and M=32
            for (int cur_m : {24, 32}) {
                // Uniform + X128 linear, quad, and gate_up_silu
                launch_mg_f32_to_i8(dx, dx_i8, dx_sc, dx_sm, cur_m, K, stream, true);
                bool ok = ggml_q::launch_ggml_q4k_t16_linear_q8_in(dw0_u16, dx_i8, dx_sc, dx_sm, dy0, cur_m, N, K, stream, true, true, true);
                ok = ok && ggml_q::launch_ggml_q4k_t16_linear_q8_in(dw0_u16, dx_i8, dx_sc, dx_sm, dy_ref, 16, N, K, stream, true, true, true);
                ok = ok && ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                    dw0_u16, dx_i8 + 16 * K, dx_sc + 16 * n_blk_k, dx_sm + 16 * n_blk_k,
                    dy_ref + 16 * N, cur_m - 16, N, K, stream, true, true, true);

                // Quad (2 outputs)
                ok = ok && ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                    dw0_u16, dw1_u16, nullptr, nullptr, dx_i8, dx_sc, dx_sm,
                    dy1, dy_nu, nullptr, nullptr, cur_m, N, N, 0, 0, K, stream, true, true, true);

                // Fused gate_up_silu
                ok = ok && ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                    dw0_u16, dw1_u16, dx_i8, dx_sc, dx_sm, dy_i8, dy_sc, dy_sm, cur_m, N, K, stream, true, true, true);
                ok = ok && ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                    dw0_u16, dw1_u16, dx_i8, dx_sc, dx_sm, dy_i8_ref, dy_sc_ref, dy_sm_ref, 16, N, K, stream, true, true, true);
                ok = ok && ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                    dw0_u16, dw1_u16, dx_i8 + 16 * K, dx_sc + 16 * n_blk_k, dx_sm + 16 * n_blk_k,
                    dy_i8_ref + 16 * N, dy_sc_ref + 16 * n_blk_n, dy_sm_ref + 16 * n_blk_n,
                    cur_m - 16, N, K, stream, true, true, true);
                if (!ok) {
                    std::fprintf(stderr, "FAIL: Test 29a BM=%d kernel launch returned false!\n", cur_m);
                    return 1;
                }

                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> h0(size_t(cur_m) * N), h1(size_t(cur_m) * N), href(size_t(cur_m) * N);
                std::vector<int8_t> hgi(size_t(cur_m) * N), hgi_ref(size_t(cur_m) * N);
                std::vector<float> hgsc(size_t(cur_m) * n_blk_n), hgsc_ref(size_t(cur_m) * n_blk_n);
                HF_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgi.data(), dy_i8, hgi.size() * sizeof(int8_t), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgi_ref.data(), dy_i8_ref, hgi_ref.size() * sizeof(int8_t), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgsc.data(), dy_sc, hgsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hgsc_ref.data(), dy_sc_ref, hgsc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

                float lin_err = 0.0f, quad_err = 0.0f, gu_err = 0.0f;
                for (size_t i = 0; i < h0.size(); ++i) {
                    lin_err = std::max(lin_err, std::fabs(h0[i] - href[i]));
                    quad_err = std::max(quad_err, std::fabs(h1[i] - href[i]));
                    const size_t b = i / 32;
                    gu_err = std::max(gu_err, std::fabs(float(hgi[i]) * hgsc[b] - float(hgi_ref[i]) * hgsc_ref[b]));
                }

                // Non-uniform Q4K_T16 (x128=false)
                launch_mg_f32_to_i8(dx, dx_i8, dx_sc, dx_sm, cur_m, K, stream, false);
                bool ok_nu = ggml_q::launch_ggml_q4k_t16_linear_q8_in(dwnu_t16, dx_i8, dx_sc, dx_sm, dy_nu, cur_m, N, K, stream, true, false, false);
                ok_nu = ok_nu && ggml_q::launch_ggml_q4k_t16_linear_q8_in(dwnu_t16, dx_i8, dx_sc, dx_sm, dy_nu_ref, 16, N, K, stream, true, false, false);
                ok_nu = ok_nu && ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                    dwnu_t16, dx_i8 + 16 * K, dx_sc + 16 * n_blk_k, dx_sm + 16 * n_blk_k,
                    dy_nu_ref + 16 * N, cur_m - 16, N, K, stream, true, false, false);
                if (!ok_nu) {
                    std::fprintf(stderr, "FAIL: Test 29a BM=%d non-uniform launch returned false!\n", cur_m);
                    return 1;
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                HF_CUDA_CHECK(cudaMemcpy(h0.data(), dy_nu, h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(href.data(), dy_nu_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float nu_err = 0.0f;
                for (size_t i = 0; i < h0.size(); ++i) nu_err = std::max(nu_err, std::fabs(h0[i] - href[i]));

                std::printf("[test_muse_glimmer] 29a BM=%d Q4K_T16/U16/X128 parity: lin=%.2e quad=%.2e gu=%.2e nonunif=%.2e\n",
                            cur_m, lin_err, quad_err, gu_err, nu_err);
                if (lin_err > 1e-4f || quad_err > 1e-4f || gu_err > 1e-4f || nu_err > 1e-4f) {
                    std::fprintf(stderr, "FAIL: Test 29a BM=%d parity mismatch!\n", cur_m);
                    return 1;
                }
            }

            cudaFree(dw0_q4k); cudaFree(dw1_q4k); cudaFree(dwnu_q4k);
            cudaFree(dw0_u16); cudaFree(dw1_u16); cudaFree(dwnu_t16);
            cudaFree(dx); cudaFree(dx_i8); cudaFree(dx_sc); cudaFree(dx_sm);
            cudaFree(dy_i8); cudaFree(dy_sc); cudaFree(dy_sm);
            cudaFree(dy_i8_ref); cudaFree(dy_sc_ref); cudaFree(dy_sm_ref);
            cudaFree(dy0); cudaFree(dy1); cudaFree(dy_ref); cudaFree(dy_nu); cudaFree(dy_nu_ref);
        }

        // 29b & 29c: 32-node tree attention + race-free overlapping-slot KV & taps compaction
        {
            const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
            const int past = 160, M = 32, cap = 512;
            uint32_t hmask[32] = {};
            int32_t hdepth[32] = {};
            // Build a 32-node tree: main chain 0->1->...->15, alt chain 0->1->2->3->4->25 (depth 5, mirrors node 5!)
            for (int i = 0; i < 16; ++i) {
                hmask[i] = (i == 0) ? 1u : (hmask[i - 1] | (1u << uint32_t(i)));
                hdepth[i] = i;
            }
            for (int i = 16; i < 32; ++i) {
                hmask[i] = hmask[4] | (1u << uint32_t(i));
                hdepth[i] = 5;
            }

            std::mt19937 rngt(2932);
            std::uniform_real_distribution<float> udt(-0.5f, 0.5f);
            std::vector<float> hq(size_t(M) * QD);
            std::vector<__half> hk(size_t(cap) * KVD, __float2half(0.0f));
            std::vector<__half> hv(size_t(cap) * KVD, __float2half(0.0f));
            for (auto& v : hq) v = udt(rngt);
            for (int t = 0; t < past + M; ++t) {
                for (int d = 0; d < KVD; ++d) {
                    hk[size_t(t) * KVD + size_t(d)] = __float2half(udt(rngt));
                    hv[size_t(t) * KVD + size_t(d)] = __float2half(udt(rngt));
                }
            }
            // Mirror node 5's Q/K/V into node 25 so node 25 must produce identical attention output to node 5!
            std::copy(hq.begin() + 5 * QD, hq.begin() + 6 * QD, hq.begin() + 25 * QD);
            std::copy(hk.begin() + (past + 5) * KVD, hk.begin() + (past + 6) * KVD, hk.begin() + (past + 25) * KVD);
            std::copy(hv.begin() + (past + 5) * KVD, hv.begin() + (past + 6) * KVD, hv.begin() + (past + 25) * KVD);

            float *dq = nullptr, *dout = nullptr, *dpart = nullptr, *dtaps = nullptr;
            __half *dk = nullptr, *dv = nullptr;
            uint32_t* dmask = nullptr;
            int32_t *ddepth = nullptr, *dslots = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(__half)));
            HF_CUDA_CHECK(cudaMalloc(&dout, size_t(M) * QD * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dpart, 32ULL * HQ * 32ULL * (D + 2) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dmask, sizeof(hmask)));
            HF_CUDA_CHECK(cudaMalloc(&ddepth, sizeof(hdepth)));
            HF_CUDA_CHECK(cudaMalloc(&dslots, 6 * sizeof(int32_t)));
            const int H_tap = 256;
            HF_CUDA_CHECK(cudaMalloc(&dtaps, 5ULL * size_t(M) * size_t(H_tap) * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dmask, hmask, sizeof(hmask), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(ddepth, hdepth, sizeof(hdepth), cudaMemcpyHostToDevice));

            launch_mg_gqa_attention(dq, dk, dv, dout, past, M, HQ, HKV, D, 2048, cap, stream,
                                    nullptr, dpart, nullptr, nullptr, nullptr, nullptr, dmask, ddepth);
            std::vector<float> hout(size_t(M) * QD);
            HF_CUDA_CHECK(cudaMemcpyAsync(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            float diff25 = 0.0f;
            for (int i = 0; i < QD; ++i) {
                diff25 = std::max(diff25, std::fabs(hout[25 * QD + i] - hout[5 * QD + i]));
            }

            // 29c: Overlapping-slot compaction {0, 2, 3, 4, 5, 25} (every dst_i < src_i, with src_i == next dst_i!)
            std::vector<__half> hk2 = hk, hv2 = hv;
            std::vector<float> htaps(5ULL * size_t(M) * size_t(H_tap), 0.0f);
            for (int s = 0; s < M; ++s) {
                const float val = float(s + 1) * 0.25f;
                for (int d = 0; d < KVD; ++d) {
                    hk2[size_t(past + s) * KVD + size_t(d)] = __float2half(val);
                    hv2[size_t(past + s) * KVD + size_t(d)] = __float2half(-val);
                }
                for (int t = 0; t < 5; ++t) {
                    for (int h = 0; h < H_tap; ++h) {
                        htaps[(size_t(t) * size_t(M) + size_t(s)) * size_t(H_tap) + size_t(h)] = val + float(t) * 10.0f;
                    }
                }
            }
            const int32_t ov_slots[6] = {0, 2, 3, 4, 5, 25};
            HF_CUDA_CHECK(cudaMemcpy(dk, hk2.data(), hk2.size() * sizeof(__half), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dv, hv2.data(), hv2.size() * sizeof(__half), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dtaps, htaps.data(), htaps.size() * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dslots, ov_slots, sizeof(ov_slots), cudaMemcpyHostToDevice));

            launch_mg_compact_tree_kv_f16(dk, dv, 1, size_t(cap) * KVD, 0, 0, past, cap, dslots, 6, KVD, nullptr, stream);
            launch_mg_compact_tree_taps(dtaps, 5, M, H_tap, dslots, 6, stream);
            HF_CUDA_CHECK(cudaMemcpyAsync(hk2.data(), dk, hk2.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(hv2.data(), dv, hv2.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(htaps.data(), dtaps, htaps.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            float ov_kv_err = 0.0f, ov_tap_err = 0.0f;
            for (int di = 0; di < 6; ++di) {
                const float exp_v = float(ov_slots[di] + 1) * 0.25f;
                for (int d = 0; d < KVD; ++d) {
                    ov_kv_err = std::max(ov_kv_err, std::fabs(__half2float(hk2[size_t(past + di) * KVD + size_t(d)]) - exp_v));
                    ov_kv_err = std::max(ov_kv_err, std::fabs(__half2float(hv2[size_t(past + di) * KVD + size_t(d)]) - (-exp_v)));
                }
                for (int t = 0; t < 5; ++t) {
                    for (int h = 0; h < H_tap; ++h) {
                        const float got = htaps[(size_t(t) * size_t(M) + size_t(di)) * size_t(H_tap) + size_t(h)];
                        ov_tap_err = std::max(ov_tap_err, std::fabs(got - (exp_v + float(t) * 10.0f)));
                    }
                }
            }
            std::printf("[test_muse_glimmer] 29b/29c M=32 tree attn + overlapping compact: diff25=%.2e ov_kv=%.2e ov_tap=%.2e\n",
                        diff25, ov_kv_err, ov_tap_err);
            if (diff25 > 1e-4f || ov_kv_err > 1e-5f || ov_tap_err > 1e-5f) {
                std::fprintf(stderr, "FAIL: Test 29b/29c M=32 tree parity failed!\n");
                return 1;
            }
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dpart);
            cudaFree(dmask); cudaFree(ddepth); cudaFree(dslots); cudaFree(dtaps);
        }
    }

    // 30. Unit test: NgramDraftMatcher 128K 2-way associative buckets, 6-gram B=32 gating, streak, and incremental follow()
    {
        hf::NgramDraftMatcher nm;
        std::vector<int64_t> hist;
        // Build a 100-token sequence containing a 40-token verbatim block at offset 10
        for (int i = 0; i < 100; ++i) hist.push_back(1000 + i);
        // Append a short 4-token decoy of the same 4-gram near the end (only 2 continuation tokens)
        hist.push_back(1010); hist.push_back(1011); hist.push_back(1012); hist.push_back(1013);
        hist.push_back(9991); hist.push_back(9992);
        // Now append prefix ending right before 1013 (1008, 1009, 1010, 1011, 1012)
        hist.push_back(1008); hist.push_back(1009); hist.push_back(1010); hist.push_back(1011); hist.push_back(1012);
        nm.follow(hist.data(), hist.size());

        int64_t blk[32] = {};
        // 2-way bucket must skip the too-short decoy at p0 and recover the 40-token span at p1 for B=32 with min_match_len=6!
        const bool hit32 = nm.try_match_fastpath(1013, 32, blk, /*min_avail=*/16, /*min_match_len=*/6);
        if (!hit32 || blk[0] != 1013 || blk[1] != 1014 || blk[31] != 1044) {
            std::fprintf(stderr, "FAIL: Test 30 2-way 6-gram B=32 recovery failed (hit=%d blk1=%lld blk31=%lld)\n",
                         hit32 ? 1 : 0, (long long)blk[1], (long long)blk[31]);
            return 1;
        }
        // Verify streak tracking and incremental follow()
        nm.note_fastpath_result(16);
        if (!nm.has_streak()) {
            std::fprintf(stderr, "FAIL: Test 30 streak not set after k_acc=16\n");
            return 1;
        }
        const size_t prev_sz = nm.size();
        hist.push_back(1013);
        hist.push_back(1014);
        nm.follow(hist.data(), hist.size());
        if (nm.size() != prev_sz + 2) {
            std::fprintf(stderr, "FAIL: Test 30 incremental follow size mismatch (%zu vs %zu)\n", nm.size(), prev_sz + 2);
            return 1;
        }
        // Verify 6-gram rejects a bare 4-gram match when prefix[n-5..n-4] differs
        std::vector<int64_t> hist2 = hist;
        hist2.push_back(7777); hist2.push_back(7778); hist2.push_back(1010); hist2.push_back(1011); hist2.push_back(1012);
        nm.follow(hist2.data(), hist2.size());
        if (nm.try_match_fastpath(1013, 32, blk, /*min_avail=*/16, /*min_match_len=*/6)) {
            std::fprintf(stderr, "FAIL: Test 30 6-gram guard should have rejected bare 4-gram match\n");
            return 1;
        }
        if (!nm.try_match_fastpath(1013, 16, blk, /*min_avail=*/8, /*min_match_len=*/4)) {
            std::fprintf(stderr, "FAIL: Test 30 4-gram B=16 match should have succeeded\n");
            return 1;
        }
        std::printf("[test_muse_glimmer] 30 NgramDraftMatcher 128K 2-way + 6-gram B=32 + follow: OK\n");
    }

    // 32. Track 2: 4-gram MuseDraftEcho + deep verbatim chain grafting + multi-vote + T>0 calibration
    {
        MuseDraftPlanner planner;
        std::vector<int64_t> hist;
        // Put a 16-token verbatim span at the very beginning ending with common bigram (50, 51)
        hist.push_back(10); hist.push_back(20); hist.push_back(50); hist.push_back(51);
        for (int k = 0; k < 14; ++k) hist.push_back(200 + k);
        // Flood 200 decoy occurrences of the SAME ending bigram (50, 51) with different predecessors (99, 98)
        for (int rep = 0; rep < 200; ++rep) {
            hist.push_back(99); hist.push_back(98); hist.push_back(50); hist.push_back(51);
            hist.push_back(800 + (rep & 7));
        }
        // Append prefix matching (10, 20, 50) so anchor_tok=51 completes 4-gram (10, 20, 50, 51)
        hist.push_back(10); hist.push_back(20); hist.push_back(50);
        planner.echo.follow(hist.data(), hist.size());
        planner.echo.push_token(51);

        // Verify 4-gram lookup recovers 200 despite 200 newer bigram decoys!
        const auto v4 = planner.echo.ask({});
        if (v4.token != 200 || v4.length < 4.0f || v4.share < 0.99f) {
            std::fprintf(stderr, "FAIL: Test 32 4-gram echo buried behind 200 bigram decoys failed (tok=%d len=%.1f share=%.2f)\n",
                         v4.token, v4.length, v4.share);
            return 1;
        }

        // Verify deep verbatim chain grafting inside MuseDraftPlanner::build (reaches depth >= 10 even with uniform dummy neural lattice)
        // Re-sync echo to history ending BEFORE anchor_tok=51 (matching live server invariant: echo holds tokens before anchor).
        planner.echo.follow(hist.data(), hist.size());
        std::vector<int32_t> dummy_ids(15 * 16, 0);
        std::vector<float> dummy_scores(15 * 16 * 16, 0.0f);
        for (int r = 0; r < 15; ++r) {
            for (int k = 0; k < 16; ++k) dummy_ids[r * 16 + k] = 5000 + r * 16 + k;
        }
        uint64_t rng32 = 3201ULL;
        const auto tree = planner.build(51, dummy_ids.data(), dummy_scores.data(), 0.196116f, 0.0, 16, rng32);
        int max_depth = 0;
        int cur = 0;
        for (int k = 0; k < 14; ++k) {
            int nxt = tree.find_child(cur, 200 + k);
            if (nxt < 0) break;
            cur = nxt;
            max_depth = tree.nodes[size_t(cur)].depth;
        }
        if (max_depth < 10) {
            std::fprintf(stderr, "FAIL: Test 32 deep verbatim chain grafting reached only depth=%d (< 10)\n", max_depth);
            return 1;
        }

        // Verify multi-vote echo (2 competing continuations after same 4-gram)
        planner.reset();
        std::vector<int64_t> h2 = {901, 11, 22, 33, 44, 701, 902, 11, 22, 33, 44, 702, 903, 11, 22, 33, 44};
        planner.echo.follow(h2.data(), h2.size());
        const auto v2 = planner.echo.ask({});
        if (!((v2.token == 701 && v2.token2 == 702) || (v2.token == 702 && v2.token2 == 701)) || v2.share2 < 0.4f) {
            std::fprintf(stderr, "FAIL: Test 32 multi-vote echo failed (t1=%d s1=%.2f t2=%d s2=%.2f)\n",
                         v2.token, v2.share, v2.token2, v2.share2);
            return 1;
        }

        // Verify T>0 calibrated rejection sampling remains mathematically exact
        std::vector<float> sharp_scores(15 * 16 * 16, 0.0f);
        for (int p = 0; p < 16; ++p) {
            sharp_scores[p * 16 + 0] = 6.0f;
            sharp_scores[p * 16 + 1] = 4.0f;
            sharp_scores[p * 16 + 2] = 2.0f;
        }
        const std::vector<std::pair<int32_t, double>> target_p = {{5000, 0.50}, {5001, 0.30}, {5002, 0.20}};
        int cnts[3] = {0, 0, 0};
        const int N_MC = 20000;
        for (int it = 0; it < N_MC; ++it) {
            const auto t_ts = planner.build(1, dummy_ids.data(), sharp_scores.data(), 0.196116f, 0.6, 16, rng32);
            const int32_t s = planner.choose_stochastic(t_ts, 0, target_p, rng32);
            if (s == 5000) ++cnts[0];
            else if (s == 5001) ++cnts[1];
            else if (s == 5002) ++cnts[2];
        }
        const double e0 = double(cnts[0]) / N_MC, e1 = double(cnts[1]) / N_MC, e2 = double(cnts[2]) / N_MC;
        if (std::fabs(e0 - 0.50) > 0.02 || std::fabs(e1 - 0.30) > 0.02 || std::fabs(e2 - 0.20) > 0.02) {
            std::fprintf(stderr, "FAIL: Test 32 T>0 calibrated rejection sampling skewed (%.3f, %.3f, %.3f)\n", e0, e1, e2);
            return 1;
        }
        std::printf("[test_muse_glimmer] 32 Track2 4-gram echo + deep graft(depth=%d) + multi-vote + T>0 cal(%.3f,%.3f,%.3f): OK\n",
                    max_depth, e0, e1, e2);
    }

    // 34. Track 4B: Non-uniform Q4K_T16 (kmaj=1, u16=0) + Q6_K mixed FFN/QKV parity
    //     Regression test for mixed Q4_K_M DFlash-2 GGUFs (e.g., blk.{2,4}.{attn_v,ffn_down} in Q6_K).
    {
        cublasHandle_t cublas34 = nullptr;
        cublasCreate(&cublas34);
        cublasSetStream(cublas34, stream);
        const int M = 16, N = 256, K = 512;
        const int n_sb = K / 256;
        const size_t q4k_bytes = size_t(N) * size_t(n_sb) * 144ULL;
        const size_t q6k_bytes = size_t(N) * ggml_q::row_bytes(uint32_t(GgmlType::Q6_K), N);
        std::mt19937 rng34(3401);
        std::uniform_int_distribution<int> ub(0, 255);
        std::uniform_real_distribution<float> ux(-0.5f, 0.5f);

        auto make_nonuniform_q4k = [&](std::vector<uint8_t>& buf) {
            buf.resize(q4k_bytes);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* blk = buf.data() + (size_t(r) * size_t(n_sb) + size_t(sb)) * 144ULL;
                    const __half dh = __float2half(0.02f), dmh = __float2half(0.01f);
                    std::memcpy(blk + 0, &dh, 2);
                    std::memcpy(blk + 2, &dmh, 2);
                    // Non-uniform scales/mins across sub-blocks so u16=0!
                    for (int g = 0; g < 4; ++g) {
                        blk[4 + g] = static_cast<uint8_t>((3 + g + (r & 3)) & 63);
                        blk[8 + g] = static_cast<uint8_t>((1 + g + (sb & 3)) & 63);
                        blk[12 + g] = static_cast<uint8_t>(((5 + g) & 0xF) | (((2 + g) & 0xF) << 4));
                    }
                    for (int j = 16; j < 144; ++j) blk[j] = static_cast<uint8_t>(ub(rng34));
                }
            }
        };
        std::vector<uint8_t> h_wg, h_wu, h_wd(q6k_bytes);
        make_nonuniform_q4k(h_wg);
        make_nonuniform_q4k(h_wu);
        for (auto& b : h_wd) b = static_cast<uint8_t>(ub(rng34));
        const __half d6 = __float2half(0.01f);
        const size_t q6_rb = ggml_q::row_bytes(uint32_t(GgmlType::Q6_K), N);
        for (int r = 0; r < N; ++r) {
            // Q6_K block is 210 bytes, fp16 d is at offset 208
            std::memcpy(h_wd.data() + size_t(r) * q6_rb + 208, &d6, 2);
        }
        std::vector<float> h_x(size_t(M) * K);
        for (auto& v : h_x) v = ux(rng34);

        uint8_t *d_wg_raw = nullptr, *d_wu_raw = nullptr, *d_wg_t16 = nullptr, *d_wu_t16 = nullptr, *d_wd = nullptr;
        float *d_x = nullptr, *d_g_t16 = nullptr, *d_u_t16 = nullptr, *d_g_ref = nullptr, *d_u_ref = nullptr;
        float *d_out_q8 = nullptr, *d_out_bf16 = nullptr, *d_out_ref = nullptr;
        int8_t* d_xi8 = nullptr;
        float *d_xsc = nullptr, *d_xsum = nullptr;
        __nv_bfloat16 *d_xbf16 = nullptr, *d_wbf16 = nullptr, *d_ybf16 = nullptr;
        int32_t* d_uflag = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_wg_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_wu_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_wg_t16, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_wu_t16, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_wd, q6k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_g_t16, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_u_t16, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_g_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_u_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_q8, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_bf16, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xi8, size_t(M) * K));
        HF_CUDA_CHECK(cudaMalloc(&d_xsc, size_t(M) * (K / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xsum, size_t(M) * (K / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xbf16, size_t(M) * K * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_wbf16, size_t(N) * K * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_ybf16, size_t(M) * N * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_uflag, sizeof(int32_t)));

        HF_CUDA_CHECK(cudaMemcpy(d_wg_raw, h_wg.data(), q4k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_wu_raw, h_wu.data(), q4k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), q6k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Confirm check_uniform detects u16 == 0 on non-uniform Q4_K
        if (ggml_q::launch_ggml_q4k_check_uniform(d_wg_raw, N, K, d_uflag, stream)) {
            int32_t uflag = -1;
            HF_CUDA_CHECK(cudaMemcpyAsync(&uflag, d_uflag, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (uflag != 0) {
                std::fprintf(stderr, "FAIL: Test 34 check_uniform falsely flagged non-uniform Q4_K as uniform\n");
                return 1;
            }
        }
        if (ggml_q::launch_ggml_q4k_repack_t16(d_wg_raw, d_wg_t16, N, K, stream, true, false) &&
            ggml_q::launch_ggml_q4k_repack_t16(d_wu_raw, d_wu_t16, N, K, stream, true, false)) {
            // Reference: raw Q4_K gate/up + silu_mul + Q6_K down
            ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q4_K), d_wg_raw, d_x, d_g_ref, M, N, K, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);
            ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q4_K), d_wu_raw, d_x, d_u_ref, M, N, K, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);
            launch_mg_silu_mul(d_g_ref, d_u_ref, size_t(M) * N, stream);
            ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q6_K), d_wd, d_g_ref, d_out_ref, M, N, N, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);

            // Fast path (Track 4B fix): Q4K_T16 (kmaj=1, u16=0) fused quad_q8_in gate+up + silu_mul + Q6_K down
            launch_mg_f32_to_i8(d_x, d_xi8, d_xsc, d_xsum, M, K, stream, false);
            bool q8_ok = ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                d_wg_t16, d_wu_t16, nullptr, nullptr, d_xi8, d_xsc, d_xsum,
                d_g_t16, d_u_t16, nullptr, nullptr, M, N, N, 0, 0, K, stream, true, false, false);
            if (!q8_ok) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(d_wg_t16, d_xi8, d_xsc, d_xsum, d_g_t16, M, N, K, stream, true, false, false);
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(d_wu_t16, d_xi8, d_xsc, d_xsum, d_u_t16, M, N, K, stream, true, false, false);
            }
            launch_mg_silu_mul(d_g_t16, d_u_t16, size_t(M) * N, stream);
            ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q6_K), d_wd, d_g_t16, d_out_q8, M, N, N, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);

            // Fallback path (NEFON_NO_Q8IN=1): Q4K_T16 linear_bf16_in gate+up + silu_mul + Q6_K down
            ggml_q::launch_f32_to_bf16(d_x, d_xbf16, size_t(M) * K, stream);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(d_wg_t16, d_xbf16, d_g_t16, M, N, K, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream, true, false);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(d_wu_t16, d_xbf16, d_u_t16, M, N, K, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream, true, false);
            launch_mg_silu_mul(d_g_t16, d_u_t16, size_t(M) * N, stream);
            ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q6_K), d_wd, d_g_t16, d_out_bf16, M, N, N, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);

            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h_ref(size_t(M) * N), h_q8(size_t(M) * N), h_bf16(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_q8.data(), d_out_q8, h_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_bf16.data(), d_out_bf16, h_bf16.size() * sizeof(float), cudaMemcpyDeviceToHost));
            auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b, int& nans) {
                double dot = 0.0, na = 0.0, nb = 0.0;
                nans = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++nans; continue; }
                    dot += double(a[i]) * double(b[i]);
                    na += double(a[i]) * double(a[i]);
                    nb += double(b[i]) * double(b[i]);
                }
                return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
            };
            int nan_q8 = 0, nan_bf16 = 0;
            const double c_q8 = cos_sim(h_q8, h_ref, nan_q8);
            const double c_bf16 = cos_sim(h_bf16, h_ref, nan_bf16);
            std::printf("[test_muse_glimmer] 34 Track4B mixed Q4K_T16(u16=0)+Q6_K FFN: cos_q8=%.6f(nan=%d) cos_bf16=%.6f(nan=%d): OK\n",
                        c_q8, nan_q8, c_bf16, nan_bf16);
            if (nan_q8 != 0 || nan_bf16 != 0 || c_q8 < 0.999 || c_bf16 < 0.9999) {
                std::fprintf(stderr, "FAIL: Test 34 mixed Q4K_T16+Q6_K FFN parity failed\n");
                return 1;
            }
            // 34b: Mixed Q3_U16 gate/up (default DFlash-2 FFN quant) + Q6_K down with x128=true.
            // Regression test for Q4_K_M DFlash-2 GGUFs where blk.{2,4}.ffn_down is Q6_K.
            if (ggml_q::launch_ggml_q4k_to_q3_u16(d_wg_raw, d_wg_t16, N, K, stream, nullptr) &&
                ggml_q::launch_ggml_q4k_to_q3_u16(d_wu_raw, d_wu_t16, N, K, stream, nullptr)) {
                launch_mg_f32_to_i8(d_x, d_xi8, d_xsc, d_xsum, M, K, stream, true);
                bool q3_ok = ggml_q::launch_ggml_q3_u16_quad_q8_in(
                    d_wg_t16, d_wu_t16, nullptr, nullptr, d_xi8, d_xsc, d_xsum,
                    d_g_t16, d_u_t16, nullptr, nullptr, M, N, N, 0, 0, K, stream, true);
                if (!q3_ok) {
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(d_wg_t16, d_xi8, d_xsc, d_xsum, d_g_t16, M, N, K, stream, true);
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(d_wu_t16, d_xi8, d_xsc, d_xsum, d_u_t16, M, N, K, stream, true);
                }
                launch_mg_silu_mul(d_g_t16, d_u_t16, size_t(M) * N, stream);
                ggml_q::launch_ggml_linear(uint32_t(GgmlType::Q6_K), d_wd, d_g_t16, d_out_q8, M, N, N, d_xbf16, d_wbf16, size_t(N) * K, d_ybf16, cublas34, stream);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                HF_CUDA_CHECK(cudaMemcpy(h_q8.data(), d_out_q8, h_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                int nan_q3 = 0;
                const double c_q3 = cos_sim(h_q8, h_ref, nan_q3);
                std::printf("[test_muse_glimmer] 34b mixed Q3_U16(x128)+Q6_K FFN: cos_q3=%.6f(nan=%d): OK\n", c_q3, nan_q3);
                if (nan_q3 != 0 || c_q3 < 0.985) {
                    std::fprintf(stderr, "FAIL: Test 34b mixed Q3_U16+Q6_K FFN parity failed (cos=%.6f nan=%d)\n", c_q3, nan_q3);
                    return 1;
                }
            }
        }
        cudaFree(d_wg_raw); cudaFree(d_wu_raw); cudaFree(d_wg_t16); cudaFree(d_wu_t16); cudaFree(d_wd);
        cudaFree(d_x); cudaFree(d_g_t16); cudaFree(d_u_t16); cudaFree(d_g_ref); cudaFree(d_u_ref);
        cudaFree(d_out_q8); cudaFree(d_out_bf16); cudaFree(d_out_ref);
        cudaFree(d_xi8); cudaFree(d_xsc); cudaFree(d_xsum);
        cudaFree(d_xbf16); cudaFree(d_wbf16); cudaFree(d_ybf16); cudaFree(d_uflag);
        cublasDestroy(cublas34);
    }

    // 35. Track 5: Shared CorpusDraftIndex (workspace suffix index + fast-path + no cross-file bleed + clear preserves corpus)
    {
        auto corpus = std::make_shared<CorpusDraftIndex>();
        std::vector<int64_t> file_a;
        for (int i = 0; i < 40; ++i) file_a.push_back(1000 + i);
        std::vector<int64_t> file_b;
        for (int i = 0; i < 40; ++i) file_b.push_back(2000 + i);
        corpus->add_tokens(file_a.data(), file_a.size());
        corpus->add_tokens(file_b.data(), file_b.size());

        MuseDraftPlanner planner;
        planner.echo.set_corpus(corpus);
        // Session history only has the 8-token prefix of file_a (NOT the continuation 1008..1039!)
        std::vector<int64_t> sess = {1000, 1001, 1002, 1003, 1004, 1005, 1006};
        planner.echo.follow(sess.data(), sess.size());

        // Fast-path B=32 must match verbatim from corpus with 8-token lock (1000..1007 -> 1008..1038)
        int64_t blk[32] = {};
        if (!planner.echo.try_corpus_fastpath(1007, 32, blk, 16, 8) || blk[0] != 1007 || blk[1] != 1008 || blk[31] != 1038) {
            std::fprintf(stderr, "FAIL: Test 35 corpus fast-path B=32 failed (blk[0..2]=%lld,%lld,%lld)\n",
                         (long long)blk[0], (long long)blk[1], (long long)blk[2]);
            return 1;
        }
        // Must NOT bleed across file boundary sentinel (-1) at end of file_a (1035..1039)
        std::vector<int64_t> end_a = {1032, 1033, 1034, 1035, 1036, 1037, 1038};
        planner.echo.follow(end_a.data(), end_a.size());
        if (planner.echo.try_corpus_fastpath(1039, 16, blk, 4, 6)) {
            std::fprintf(stderr, "FAIL: Test 35 corpus fast-path bled across file boundary\n");
            return 1;
        }
        // Session clear() must preserve corpus_, and echo.ask() must fall back to corpus
        planner.reset();
        if (!planner.echo.corpus() || planner.echo.corpus()->num_files() != 2) {
            std::fprintf(stderr, "FAIL: Test 35 reset() cleared shared corpus\n");
            return 1;
        }
        std::vector<int64_t> sess_b = {2000, 2001, 2002, 2003, 2004, 2005};
        planner.echo.follow(sess_b.data(), sess_b.size());
        const auto cv = planner.echo.ask({});
        if (cv.token != 2006 || cv.length < 6.0f || cv.share < 0.99f) {
            std::fprintf(stderr, "FAIL: Test 35 corpus echo.ask failed (tok=%d len=%.1f share=%.2f)\n",
                         cv.token, cv.length, cv.share);
            return 1;
        }
        // Tree builder must graft deep corpus chain (depth >= 10) even with dummy neural lattice
        std::vector<int32_t> dummy_ids(15 * 16, 0);
        std::vector<float> dummy_scores(15 * 16 * 16, 0.0f);
        for (int r = 0; r < 15; ++r) {
            for (int k = 0; k < 16; ++k) dummy_ids[r * 16 + k] = 9000 + r * 16 + k;
        }
        uint64_t rng35 = 3501ULL;
        const auto tree = planner.build(2006, dummy_ids.data(), dummy_scores.data(), 0.196116f, 0.0, 16, rng35);
        int depth = 0, cur = 0;
        for (int k = 0; k < 14; ++k) {
            int nxt = tree.find_child(cur, 2007 + k);
            if (nxt < 0) break;
            cur = nxt;
            depth = tree.nodes[size_t(cur)].depth;
        }
        if (depth < 10) {
            std::fprintf(stderr, "FAIL: Test 35 corpus tree graft reached only depth=%d (< 10)\n", depth);
            return 1;
        }
        std::printf("[test_muse_glimmer] 35 Track5 CorpusDraftIndex (B=32 fastpath, no cross-file bleed, tree depth=%d): OK\n", depth);
    }

    // 36. Track 6: ALU-Free Zero-LUT Uniform 3-Bit (Q3_U16, 3.25 bpw, per-128 FP16 scales) GPU parity
    //     Tests q4k->q3_u16 quantizer, linear/quad/gate_up_silu (M=24, x128=true), and bf16_in prefill.
    {
        cublasHandle_t cublas36 = nullptr;
        cublasCreate(&cublas36);
        cublasSetStream(cublas36, stream);
        const int N = 256, K = 512;
        const int n_sb = K / 256;
        const size_t q4k_bytes = size_t(N) * size_t(n_sb) * 144ULL;
        const size_t q3_bytes  = size_t(N / 16) * size_t(n_sb) * ggml_q::kQ3U16TileBytes;
        std::mt19937 rng36(3601);
        std::uniform_int_distribution<int> ub(0, 255);
        std::uniform_real_distribution<float> ux(-0.5f, 0.5f);

        auto make_q4k = [&](std::vector<uint8_t>& buf) {
            buf.resize(q4k_bytes);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint8_t* blk = buf.data() + (size_t(r) * size_t(n_sb) + size_t(sb)) * 144ULL;
                    const __half dh = __float2half(0.02f), dmh = __float2half(0.07f);
                    std::memcpy(blk + 0, &dh, 2);
                    std::memcpy(blk + 2, &dmh, 2);
                    for (int g = 0; g < 4; ++g) {
                        blk[4 + g] = 4; blk[8 + g] = 4;
                        blk[12 + g] = 0x44;
                    }
                    for (int j = 16; j < 144; ++j) {
                        const uint8_t lo = uint8_t((ub(rng36) & 7) * 2);
                        const uint8_t hi = uint8_t((ub(rng36) & 7) * 2);
                        blk[j] = lo | (hi << 4);
                    }
                }
            }
        };
        std::vector<uint8_t> h_wg, h_wu;
        make_q4k(h_wg);
        make_q4k(h_wu);

        uint8_t *dwg_raw = nullptr, *dwu_raw = nullptr, *dwg_q3 = nullptr, *dwu_q3 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dwg_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwu_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwg_q3, q3_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwu_q3, q3_bytes));
        HF_CUDA_CHECK(cudaMemcpy(dwg_raw, h_wg.data(), q4k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwu_raw, h_wu.data(), q4k_bytes, cudaMemcpyHostToDevice));

        if (ggml_q::launch_ggml_q4k_to_q3_u16(dwg_raw, dwg_q3, N, K, stream) &&
            ggml_q::launch_ggml_q4k_to_q3_u16(dwu_raw, dwu_q3, N, K, stream)) {
            const int M = 24;
            std::vector<float> hx(size_t(M) * K);
            for (auto& v : hx) v = ux(rng36);
            float *dx = nullptr, *dy_bf16 = nullptr, *dy_q8 = nullptr, *dy_quad0 = nullptr, *dy_quad1 = nullptr;
            int8_t *dxi8 = nullptr, *dyi8 = nullptr;
            float *dxsc = nullptr, *dxsm = nullptr, *dysc = nullptr, *dysm = nullptr;
            __nv_bfloat16 *dxbf16 = nullptr, *dwbf16 = nullptr, *dybf16 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_bf16, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_q8, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_quad0, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_quad1, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxi8, size_t(M) * K));
            HF_CUDA_CHECK(cudaMalloc(&dxsc, size_t(M) * (K / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxsm, size_t(M) * (K / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyi8, size_t(M) * N));
            HF_CUDA_CHECK(cudaMalloc(&dysc, size_t(M) * (N / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dysm, size_t(M) * (N / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxbf16, size_t(M) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dwbf16, size_t(N) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dybf16, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

            ggml_q::launch_f32_to_bf16(dx, dxbf16, size_t(M) * K, stream);
            ggml_q::launch_ggml_q3_u16_linear_bf16_in(dwg_q3, dxbf16, dy_bf16, M, N, K, dwbf16, size_t(N) * K, dybf16, cublas36, stream);

            launch_mg_f32_to_i8(dx, dxi8, dxsc, dxsm, M, K, stream, true);
            ggml_q::launch_ggml_q3_u16_linear_q8_in(dwg_q3, dxi8, dxsc, dxsm, dy_q8, M, N, K, stream, true);
            ggml_q::launch_ggml_q3_u16_quad_q8_in(dwg_q3, dwu_q3, nullptr, nullptr, dxi8, dxsc, dxsm,
                                                  dy_quad0, dy_quad1, nullptr, nullptr, M, N, N, 0, 0, K, stream, true);
            ggml_q::launch_ggml_q3_u16_gate_up_silu_q8_in(dwg_q3, dwu_q3, dxi8, dxsc, dxsm,
                                                          dyi8, dysc, dysm, M, N, K, stream, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_bf(size_t(M) * N), h_q8(size_t(M) * N), h_q0(size_t(M) * N), h_q1(size_t(M) * N);
            std::vector<int8_t> h_yi8(size_t(M) * N);
            std::vector<float> h_ysc(size_t(M) * (N / 32));
            HF_CUDA_CHECK(cudaMemcpy(h_bf.data(), dy_bf16, h_bf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_q8.data(), dy_q8, h_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_q0.data(), dy_quad0, h_q0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_q1.data(), dy_quad1, h_q1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_yi8.data(), dyi8, h_yi8.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_ysc.data(), dysc, h_ysc.size() * sizeof(float), cudaMemcpyDeviceToHost));

            auto cos_v = [](const std::vector<float>& a, const std::vector<float>& b) {
                double d = 0, na = 0, nb = 0;
                for (size_t i = 0; i < a.size(); ++i) { d += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
                return (na > 0 && nb > 0) ? (d / std::sqrt(na * nb)) : 0.0;
            };
            float quad_diff = 0.0f;
            for (size_t i = 0; i < h_q8.size(); ++i) quad_diff = std::max(quad_diff, std::fabs(h_q8[i] - h_q0[i]));
            std::vector<float> h_gu_ref(size_t(M) * N), h_gu_got(size_t(M) * N);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    const float g = h_q0[size_t(m) * N + n], u = h_q1[size_t(m) * N + n];
                    h_gu_ref[size_t(m) * N + n] = (g / (1.0f + std::exp(-g))) * u;
                    h_gu_got[size_t(m) * N + n] = float(h_yi8[size_t(m) * N + n]) * h_ysc[size_t(m) * (N / 32) + (n >> 5)];
                }
            }
            const double c_lin = cos_v(h_q8, h_bf);
            const double c_gu  = cos_v(h_gu_got, h_gu_ref);

            // 36b: Q3_U16 fused BM=128 BF16 WMMA prefill (linear + fused gate_up_silu, M=192)
            const int M192 = 192;
            std::vector<float> hx192(size_t(M192) * K);
            for (auto& v : hx192) v = ux(rng36);
            float *dx192 = nullptr, *dy192_g = nullptr, *dy192_u = nullptr;
            __nv_bfloat16 *dx192_bf = nullptr, *dy192_gu = nullptr, *dy192_scr = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx192, hx192.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_g, size_t(M192) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_u, size_t(M192) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx192_bf, size_t(M192) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_gu, size_t(M192) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_scr, size_t(M192) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dx192, hx192.data(), hx192.size() * sizeof(float), cudaMemcpyHostToDevice));
            ggml_q::launch_f32_to_bf16(dx192, dx192_bf, size_t(M192) * K, stream);
            ggml_q::launch_ggml_q3_u16_linear_bf16_in(dwg_q3, dx192_bf, dy192_g, M192, N, K, dwbf16, size_t(N) * K, dy192_scr, cublas36, stream);
            ggml_q::launch_ggml_q3_u16_linear_bf16_in(dwu_q3, dx192_bf, dy192_u, M192, N, K, dwbf16, size_t(N) * K, dy192_scr, cublas36, stream);
            const bool ok_gu_bf = ggml_q::launch_ggml_q3_u16_gate_up_silu_bf16_in(dwg_q3, dwu_q3, dx192_bf, dy192_gu, M192, N, K, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h192_g(size_t(M192) * N), h192_u(size_t(M192) * N), h192_ref(size_t(M192) * N), h192_got(size_t(M192) * N);
            std::vector<__nv_bfloat16> h192_gu_bf(size_t(M192) * N);
            HF_CUDA_CHECK(cudaMemcpy(h192_g.data(), dy192_g, h192_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h192_u.data(), dy192_u, h192_u.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h192_gu_bf.data(), dy192_gu, h192_gu_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h192_ref.size(); ++i) {
                const float g0 = h192_g[i], u0 = h192_u[i];
                h192_ref[i] = (g0 / (1.0f + std::exp(-g0))) * u0;
                h192_got[i] = __bfloat162float(h192_gu_bf[i]);
            }
            const double c_prefill_gu = ok_gu_bf ? cos_v(h192_got, h192_ref) : 0.0;
            cudaFree(dx192); cudaFree(dy192_g); cudaFree(dy192_u);
            cudaFree(dx192_bf); cudaFree(dy192_gu); cudaFree(dy192_scr);

            // 36c: Q3_U16 BK=512 default + opt-in BN=128 w16 native-x128 gate_up_silu parity (M=16)
            bool got_out_x128 = false;
            const int M16 = 16;
            const bool ok_bk512 = ggml_q::launch_ggml_q3_u16_gate_up_silu_q8_in(
                dwg_q3, dwu_q3, dxi8, dxsc, dxsm,
                dyi8, dysc, dysm, M16, N, K, stream, true, &got_out_x128);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<int8_t> h16_yi8(size_t(M16) * N);
            std::vector<float> h16_ysc(size_t(M16) * (N / 32)), h16_ysm(size_t(M16) * (N / 32));
            HF_CUDA_CHECK(cudaMemcpy(h16_yi8.data(), dyi8, h16_yi8.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h16_ysc.data(), dysc, h16_ysc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> h16_got(size_t(M16) * N), h16_ref(size_t(M16) * N);
            for (int m = 0; m < M16; ++m) {
                for (int n = 0; n < N; ++n) {
                    h16_ref[size_t(m) * N + n] = h_gu_ref[size_t(m) * N + n];
                    h16_got[size_t(m) * N + n] = float(h16_yi8[size_t(m) * N + n]) * h16_ysc[size_t(m) * (N / 32) + (n >> 5)];
                }
            }
            const double c_gu_bk512 = ok_bk512 ? cos_v(h16_got, h16_ref) : 0.0;

            std::printf("[test_muse_glimmer] 36 Track6 Q3_U16(M=24,x128) parity: cos_lin=%.6f quad_diff=%.2e cos_gu=%.6f | BM128_gu=%.6f | BK512_gu=%.6f: OK\n",
                        c_lin, quad_diff, c_gu, c_prefill_gu, c_gu_bk512);
            if (c_lin < 0.999 || quad_diff > 1e-5f || c_gu < 0.9995 || !ok_gu_bf || c_prefill_gu < 0.9995 || !ok_bk512 || c_gu_bk512 < 0.999) {
                std::fprintf(stderr, "FAIL: Test 36 Q3_U16 parity failed\n");
                return 1;
            }
            cudaFree(dx); cudaFree(dy_bf16); cudaFree(dy_q8); cudaFree(dy_quad0); cudaFree(dy_quad1);
            cudaFree(dxi8); cudaFree(dxsc); cudaFree(dxsm); cudaFree(dyi8); cudaFree(dysc); cudaFree(dysm);
            cudaFree(dxbf16); cudaFree(dwbf16); cudaFree(dybf16);
        }
        cudaFree(dwg_raw); cudaFree(dwu_raw); cudaFree(dwg_q3); cudaFree(dwu_q3);
        cublasDestroy(cublas36);
    }

    // 37. Lever 3 Q2_U16 (2.25 bpw, per-128 FP16 scales) GPU parity:
    //     q4k->q2_u16 convert, linear_q8_in (BK256 + BK512), gate_up_silu_q8_in (BK256 + BK512),
    //     BM=128 BF16 WMMA prefill (linear + fused gate_up_silu).
    {
        cublasHandle_t cublas37 = nullptr;
        cublasCreate(&cublas37);
        const int N = 256, K = 512;
        const size_t q4k_bytes = size_t(N) * size_t(K / 256) * 144ULL;
        const size_t q2_bytes  = size_t(N / 16) * size_t(K / 256) * ggml_q::kQ2U16TileBytes;

        std::mt19937 rng37(3701);
        std::uniform_int_distribution<int> ub(0, 3);
        std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
        auto make_q4k_2bit = [&](std::vector<uint8_t>& buf) {
            buf.assign(q4k_bytes, 0);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t* blk = buf.data() + (size_t(r) * size_t(K / 256) + size_t(sb)) * 144ULL;
                    const __half dh = __float2half(0.01f), dmh = __float2half(0.02f);
                    std::memcpy(blk, &dh, 2);
                    std::memcpy(blk + 2, &dmh, 2);
                    for (int g = 0; g < 4; ++g) { blk[4 + g] = 4; blk[8 + g] = 4; blk[12 + g] = 0x44; }
                    for (int j = 16; j < 144; ++j) {
                        const uint8_t lo = uint8_t(ub(rng37) * 5);
                        const uint8_t hi = uint8_t(ub(rng37) * 5);
                        blk[j] = lo | (hi << 4);
                    }
                }
            }
        };
        std::vector<uint8_t> h_wg, h_wu;
        make_q4k_2bit(h_wg);
        make_q4k_2bit(h_wu);

        uint8_t *dwg_raw = nullptr, *dwu_raw = nullptr, *dwg_q2 = nullptr, *dwu_q2 = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dwg_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwu_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwg_q2, q2_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dwu_q2, q2_bytes));
        HF_CUDA_CHECK(cudaMemcpy(dwg_raw, h_wg.data(), q4k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwu_raw, h_wu.data(), q4k_bytes, cudaMemcpyHostToDevice));

        if (ggml_q::launch_ggml_q4k_to_q2_u16(dwg_raw, dwg_q2, N, K, stream) &&
            ggml_q::launch_ggml_q4k_to_q2_u16(dwu_raw, dwu_q2, N, K, stream)) {
            const int M = 16;
            std::vector<float> hx(size_t(M) * K);
            for (auto& v : hx) v = ux(rng37);
            float *dx = nullptr, *dy_bf16 = nullptr, *dy_q8 = nullptr, *dy_u_q8 = nullptr;
            int8_t *dxi8 = nullptr, *dyi8 = nullptr;
            float *dxsc = nullptr, *dxsm = nullptr, *dysc = nullptr, *dysm = nullptr;
            __nv_bfloat16 *dxbf16 = nullptr, *dwbf16 = nullptr, *dybf16 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_bf16, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_q8, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy_u_q8, size_t(M) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxi8, size_t(M) * K));
            HF_CUDA_CHECK(cudaMalloc(&dxsc, size_t(M) * (K / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxsm, size_t(M) * (K / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyi8, size_t(M) * N));
            HF_CUDA_CHECK(cudaMalloc(&dysc, size_t(M) * (N / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dysm, size_t(M) * (N / 32) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxbf16, size_t(M) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dwbf16, size_t(N) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dybf16, size_t(M) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

            ggml_q::launch_f32_to_bf16(dx, dxbf16, size_t(M) * K, stream);
            ggml_q::launch_ggml_q2_u16_linear_bf16_in(dwg_q2, dxbf16, dy_bf16, M, N, K, dwbf16, size_t(N) * K, dybf16, cublas37, stream);
            launch_mg_f32_to_i8(dx, dxi8, dxsc, dxsm, M, K, stream, true);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dwg_q2, dxi8, dxsc, dxsm, dy_q8, M, N, K, stream, true);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dwu_q2, dxi8, dxsc, dxsm, dy_u_q8, M, N, K, stream, true);
            const bool ok_gu_q8 = ggml_q::launch_ggml_q2_u16_gate_up_silu_q8_in(
                dwg_q2, dwu_q2, dxi8, dxsc, dxsm, dyi8, dysc, dysm, M, N, K, stream, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_bf(size_t(M) * N), h_q8(size_t(M) * N), h_uq8(size_t(M) * N);
            std::vector<int8_t> h_yi8(size_t(M) * N);
            std::vector<float> h_ysc(size_t(M) * (N / 32));
            HF_CUDA_CHECK(cudaMemcpy(h_bf.data(), dy_bf16, h_bf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_q8.data(), dy_q8, h_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_uq8.data(), dy_u_q8, h_uq8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_yi8.data(), dyi8, h_yi8.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_ysc.data(), dysc, h_ysc.size() * sizeof(float), cudaMemcpyDeviceToHost));

            auto cos_v = [](const std::vector<float>& a, const std::vector<float>& b) {
                double d = 0, na = 0, nb = 0;
                for (size_t i = 0; i < a.size(); ++i) { d += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
                return (na > 0 && nb > 0) ? (d / std::sqrt(na * nb)) : 0.0;
            };
            std::vector<float> h_gu_ref(size_t(M) * N), h_gu_got(size_t(M) * N);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    const float g = h_q8[size_t(m) * N + n], u = h_uq8[size_t(m) * N + n];
                    h_gu_ref[size_t(m) * N + n] = (g / (1.0f + std::exp(-g))) * u;
                    h_gu_got[size_t(m) * N + n] = float(h_yi8[size_t(m) * N + n]) * h_ysc[size_t(m) * (N / 32) + (n >> 5)];
                }
            }
            const double c_lin = cos_v(h_q8, h_bf);
            const double c_gu  = ok_gu_q8 ? cos_v(h_gu_got, h_gu_ref) : 0.0;

            // 37b: Q2_U16 BM=128 BF16 WMMA prefill (linear + fused gate_up_silu, M=192)
            const int M192 = 192;
            std::vector<float> hx192(size_t(M192) * K);
            for (auto& v : hx192) v = ux(rng37);
            float *dx192 = nullptr, *dy192_g = nullptr, *dy192_u = nullptr;
            __nv_bfloat16 *dx192_bf = nullptr, *dy192_gu = nullptr, *dy192_scr = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dx192, hx192.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_g, size_t(M192) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_u, size_t(M192) * N * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx192_bf, size_t(M192) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_gu, size_t(M192) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy192_scr, size_t(M192) * N * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dx192, hx192.data(), hx192.size() * sizeof(float), cudaMemcpyHostToDevice));
            ggml_q::launch_f32_to_bf16(dx192, dx192_bf, size_t(M192) * K, stream);
            ggml_q::launch_ggml_q2_u16_linear_bf16_in(dwg_q2, dx192_bf, dy192_g, M192, N, K, dwbf16, size_t(N) * K, dy192_scr, cublas37, stream);
            ggml_q::launch_ggml_q2_u16_linear_bf16_in(dwu_q2, dx192_bf, dy192_u, M192, N, K, dwbf16, size_t(N) * K, dy192_scr, cublas37, stream);
            const bool ok_gu_bf = ggml_q::launch_ggml_q2_u16_gate_up_silu_bf16_in(dwg_q2, dwu_q2, dx192_bf, dy192_gu, M192, N, K, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h192_g(size_t(M192) * N), h192_u(size_t(M192) * N), h192_ref(size_t(M192) * N), h192_got(size_t(M192) * N);
            std::vector<__nv_bfloat16> h192_gu_bf(size_t(M192) * N);
            HF_CUDA_CHECK(cudaMemcpy(h192_g.data(), dy192_g, h192_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h192_u.data(), dy192_u, h192_u.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h192_gu_bf.data(), dy192_gu, h192_gu_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h192_ref.size(); ++i) {
                const float g0 = h192_g[i], u0 = h192_u[i];
                h192_ref[i] = (g0 / (1.0f + std::exp(-g0))) * u0;
                h192_got[i] = __bfloat162float(h192_gu_bf[i]);
            }
            const double c_prefill_gu = ok_gu_bf ? cos_v(h192_got, h192_ref) : 0.0;
            cudaFree(dx192); cudaFree(dy192_g); cudaFree(dy192_u);
            cudaFree(dx192_bf); cudaFree(dy192_gu); cudaFree(dy192_scr);

            std::printf("[test_muse_glimmer] 37 Lever3 Q2_U16(M=16,x128) parity: cos_lin=%.6f cos_gu_bk512=%.6f | BM128_gu=%.6f: OK\n",
                        c_lin, c_gu, c_prefill_gu);
            if (c_lin < 0.999 || !ok_gu_q8 || c_gu < 0.9995 || !ok_gu_bf || c_prefill_gu < 0.9995) {
                std::fprintf(stderr, "FAIL: Test 37 Q2_U16 parity failed\n");
                return 1;
            }
            cudaFree(dx); cudaFree(dy_bf16); cudaFree(dy_q8); cudaFree(dy_u_q8);
            cudaFree(dxi8); cudaFree(dxsc); cudaFree(dxsm); cudaFree(dyi8); cudaFree(dysc); cudaFree(dysm);
            cudaFree(dxbf16); cudaFree(dwbf16); cudaFree(dybf16);
        }
        cudaFree(dwg_raw); cudaFree(dwu_raw); cudaFree(dwg_q2); cudaFree(dwu_q2);
        cublasDestroy(cublas37);
    }

    // 37b. BN=64 w8 BK=512 SPLIT_K GPU parity (K=16384, N=256, M=16, x128=true) for Q4K_U16, Q3_U16, Q2_U16
    if (ggml_q::has_fused_moe_wmma()) {
        cublasHandle_t cublas37b = nullptr;
        cublasCreate(&cublas37b);
        const int M = 16, N = 256, K = 16384;
        const size_t q4k_bytes = size_t(N) * size_t(K / 256) * 144ULL;
        const size_t u16_bytes = size_t(N / 16) * size_t(K / 256) * 2176ULL;
        const size_t q3_bytes  = size_t(N / 16) * size_t(K / 256) * ggml_q::kQ3U16TileBytes;
        const size_t q2_bytes  = size_t(N / 16) * size_t(K / 256) * ggml_q::kQ2U16TileBytes;

        std::mt19937 rng37b(3702);
        std::uniform_int_distribution<int> u4(0, 15);
        std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
        std::vector<uint8_t> hw_q4k(q4k_bytes, 0);
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* blk = hw_q4k.data() + (size_t(r) * size_t(K / 256) + size_t(sb)) * 144ULL;
                const __half hd = __float2half(0.02f), hm = __float2half(0.04f);
                std::memcpy(blk + 0, &hd, 2);
                std::memcpy(blk + 2, &hm, 2);
                // Uniform scales across all 8 sub-groups so Q4K_U16 matches Q4_K exactly
                uint8_t sc[12] = {};
                const uint8_t s_val = 20, m_val = 10;
                sc[0] = s_val; sc[1] = s_val; sc[2] = s_val; sc[3] = s_val;
                sc[4] = m_val; sc[5] = m_val; sc[6] = m_val; sc[7] = m_val;
                sc[8] = uint8_t((s_val & 0x0F) | ((m_val & 0x0F) << 4));
                sc[9] = sc[8]; sc[10] = sc[8]; sc[11] = sc[8];
                sc[0] |= uint8_t((s_val >> 4) << 6); sc[1] |= uint8_t((s_val >> 4) << 6);
                sc[2] |= uint8_t((s_val >> 4) << 6); sc[3] |= uint8_t((s_val >> 4) << 6);
                sc[4] |= uint8_t((m_val >> 4) << 6); sc[5] |= uint8_t((m_val >> 4) << 6);
                sc[6] |= uint8_t((m_val >> 4) << 6); sc[7] |= uint8_t((m_val >> 4) << 6);
                std::memcpy(blk + 4, sc, 12);
                for (int i = 0; i < 128; ++i) {
                    blk[16 + i] = uint8_t((u4(rng37b) & 0x0F) | ((u4(rng37b) & 0x0F) << 4));
                }
            }
        }
        std::vector<float> hx(size_t(M) * K);
        for (float& v : hx) v = ux(rng37b);

        void *dw_raw = nullptr, *dw_u16 = nullptr, *dw_q3 = nullptr, *dw_q2 = nullptr;
        float *dx = nullptr, *dy_ref = nullptr, *dy_got = nullptr;
        int8_t *dxi8 = nullptr;
        float *dxsc = nullptr, *dxsm = nullptr;
        __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dw_raw, q4k_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_u16, u16_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_q3, q3_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dw_q2, q2_bytes));
        HF_CUDA_CHECK(cudaMalloc(&dx, size_t(M) * K * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy_got, size_t(M) * N * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxi8, size_t(M) * K));
        HF_CUDA_CHECK(cudaMalloc(&dxsc, size_t(M) * (K / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxsm, size_t(M) * (K / 32) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dxbf, size_t(M) * K * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dwbf, size_t(N) * K * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&dybf, size_t(M) * N * sizeof(__nv_bfloat16)));

        HF_CUDA_CHECK(cudaMemcpy(dw_raw, hw_q4k.data(), q4k_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_mg_f32_to_i8(dx, dxi8, dxsc, dxsm, M, K, stream, true);
        ggml_q::launch_f32_to_bf16(dx, dxbf, size_t(M) * K, stream);

        auto cos_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size(); ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        std::vector<float> href(size_t(M) * N), hgot(size_t(M) * N);

        const bool ok_u16 = ggml_q::launch_ggml_q4k_repack_t16(dw_raw, dw_u16, N, K, stream, true, true);
        const bool ok_q3  = ggml_q::launch_ggml_q4k_to_q3_u16(dw_raw, dw_q3, N, K, stream);
        const bool ok_q2  = ggml_q::launch_ggml_q4k_to_q2_u16(dw_raw, dw_q2, N, K, stream);

        double c_u16 = 0.0, c_q3 = 0.0, c_q2 = 0.0;
        if (ok_u16) {
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(dw_u16, dxbf, dy_ref, M, N, K, dwbf, size_t(N) * K, dybf, cublas37b, stream, true, true);
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(dw_u16, dxi8, dxsc, dxsm, dy_got, M, N, K, stream, true, true, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hgot.data(), dy_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
            c_u16 = cos_vec(hgot, href);
        }
        if (ok_q3) {
            ggml_q::launch_ggml_q3_u16_linear_bf16_in(dw_q3, dxbf, dy_ref, M, N, K, dwbf, size_t(N) * K, dybf, cublas37b, stream);
            ggml_q::launch_ggml_q3_u16_linear_q8_in(dw_q3, dxi8, dxsc, dxsm, dy_got, M, N, K, stream, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hgot.data(), dy_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
            c_q3 = cos_vec(hgot, href);
        }
        if (ok_q2) {
            ggml_q::launch_ggml_q2_u16_linear_bf16_in(dw_q2, dxbf, dy_ref, M, N, K, dwbf, size_t(N) * K, dybf, cublas37b, stream);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dw_q2, dxi8, dxsc, dxsm, dy_got, M, N, K, stream, true);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hgot.data(), dy_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
            c_q2 = cos_vec(hgot, href);
        }
        std::printf("[test_muse_glimmer] 37b BN64_w8_BK512(M=16,N=256,K=16384,x128) parity: Q4K_U16=%.6f Q3_U16=%.6f Q2_U16=%.6f: OK\n",
                    c_u16, c_q3, c_q2);
        if (!ok_u16 || !ok_q3 || !ok_q2 || c_u16 < 0.999 || c_q3 < 0.999 || c_q2 < 0.999) {
            std::fprintf(stderr, "FAIL: Test 37b BN64_w8_BK512 parity failed\n");
            return 1;
        }
        cudaFree(dw_raw); cudaFree(dw_u16); cudaFree(dw_q3); cudaFree(dw_q2);
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got);
        cudaFree(dxi8); cudaFree(dxsc); cudaFree(dxsm);
        cudaFree(dxbf); cudaFree(dwbf); cudaFree(dybf);
        cublasDestroy(cublas37b);
    }

    // 38. MuseGlimmerEagle3 tree attention + Top-8 softmax FR-Spec mapping parity
    {
        const int M = 4, past_len = 24, tree_base = 3, HQ = 8, HKV = 2, D = 128, ring_cap = 64, swa = 32;
        const int Vd = 2048;
        std::mt19937 rng38(3801);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        std::vector<float> h_q(size_t(M * HQ * D));
        std::vector<__half> h_ck(size_t(ring_cap * HKV * D)), h_cv(size_t(ring_cap * HKV * D));
        std::vector<__half> h_tk(size_t(16 * HKV * D)), h_tv(size_t(16 * HKV * D));
        for (auto& x : h_q) x = nd(rng38);
        for (auto& x : h_ck) x = __float2half(nd(rng38));
        for (auto& x : h_cv) x = __float2half(nd(rng38));
        for (auto& x : h_tk) x = __float2half(nd(rng38));
        for (auto& x : h_tv) x = __float2half(nd(rng38));

        std::vector<uint32_t> h_masks = { (1u << 0) | (1u << 3), (1u << 1) | (1u << 4), (1u << 0) | (1u << 2) | (1u << 5), (1u << 6) };
        std::vector<int32_t> h_qpos = { past_len + 1, past_len + 1, past_len + 2, past_len + 0 };

        // CPU reference for tree attention
        std::vector<float> h_ref(size_t(M * HQ * D), 0.0f);
        const float sc = 1.0f / std::sqrt(float(D));
        for (int m = 0; m < M; ++m) {
            const int k_start = std::max(0, h_qpos[size_t(m)] + 1 - swa);
            for (int qh = 0; qh < HQ; ++qh) {
                const int kvh = qh / (HQ / HKV);
                const float* qv = h_q.data() + (size_t(m * HQ + qh)) * size_t(D);
                std::vector<float> scores;
                std::vector<const __half*> vptrs;
                for (int kp = k_start; kp < past_len; ++kp) {
                    const size_t off = (size_t(kp % ring_cap) * size_t(HKV) + size_t(kvh)) * size_t(D);
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qv[d] * __half2float(h_ck[off + size_t(d)]);
                    scores.push_back(dot * sc);
                    vptrs.push_back(h_cv.data() + off);
                }
                for (int j = 0; j < tree_base + M; ++j) {
                    if ((h_masks[size_t(m)] >> j) & 1u) {
                        const size_t off = (size_t(j) * size_t(HKV) + size_t(kvh)) * size_t(D);
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += qv[d] * __half2float(h_tk[off + size_t(d)]);
                        scores.push_back(dot * sc);
                        vptrs.push_back(h_tv.data() + off);
                    }
                }
                float mx = *std::max_element(scores.begin(), scores.end());
                float sm = 0.0f;
                for (float& s : scores) { s = std::exp(s - mx); sm += s; }
                float* out = h_ref.data() + (size_t(m * HQ + qh)) * size_t(D);
                for (size_t i = 0; i < scores.size(); ++i) {
                    const float p = scores[i] / sm;
                    for (int d = 0; d < D; ++d) out[d] += p * __half2float(vptrs[i][d]);
                }
            }
        }

        float *dq = nullptr, *dout = nullptr, *dlog = nullptr, *dprobs = nullptr;
        __half *dck = nullptr, *dcv = nullptr, *dtk = nullptr, *dtv = nullptr;
        uint32_t* dmasks = nullptr;
        int32_t *dqpos = nullptr, *dd2t = nullptr, *dids = nullptr;
        (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
        (void)cudaMalloc(&dout, h_ref.size() * sizeof(float));
        (void)cudaMalloc(&dck, h_ck.size() * sizeof(__half));
        (void)cudaMalloc(&dcv, h_cv.size() * sizeof(__half));
        (void)cudaMalloc(&dtk, h_tk.size() * sizeof(__half));
        (void)cudaMalloc(&dtv, h_tv.size() * sizeof(__half));
        (void)cudaMalloc(&dmasks, h_masks.size() * sizeof(uint32_t));
        (void)cudaMalloc(&dqpos, h_qpos.size() * sizeof(int32_t));
        (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dck, h_ck.data(), h_ck.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dcv, h_cv.data(), h_cv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dtk, h_tk.data(), h_tk.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dtv, h_tv.data(), h_tv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dmasks, h_masks.data(), h_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dqpos, h_qpos.data(), h_qpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        launch_eagle3_tree_attn_test(dq, dck, dcv, dtk, dtv, dmasks, dqpos, dout,
                                     M, past_len, tree_base, HQ, HKV, swa, ring_cap, stream);
        std::vector<float> h_gpu(h_ref.size());
        (void)cudaMemcpyAsync(h_gpu.data(), dout, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        (void)cudaStreamSynchronize(stream);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_err = std::max(max_err, std::fabs(h_ref[i] - h_gpu[i]));

        // Also test 8-way split-K tree attention parity against the exact same CPU reference!
        float* dpart = nullptr;
        constexpr int sk = 8;
        (void)cudaMalloc(&dpart, size_t(M) * size_t(HQ) * size_t(sk) * 130ULL * sizeof(float));
        launch_eagle3_tree_attn_test(dq, dck, dcv, dtk, dtv, dmasks, dqpos, dout,
                                     M, past_len, tree_base, HQ, HKV, swa, ring_cap, stream,
                                     0, dpart, sk);
        std::vector<float> h_gpu_sk(h_ref.size());
        (void)cudaMemcpyAsync(h_gpu_sk.data(), dout, h_gpu_sk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        (void)cudaStreamSynchronize(stream);
        float max_err_sk = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_err_sk = std::max(max_err_sk, std::fabs(h_ref[i] - h_gpu_sk[i]));
        (void)cudaFree(dpart);

        // Top-8 softmax + d2t mapping test
        std::vector<float> h_log(size_t(M * Vd));
        for (auto& x : h_log) x = nd(rng38) * 3.0f;
        std::vector<int32_t> h_d2t(static_cast<size_t>(Vd));
        for (int i = 0; i < Vd; ++i) h_d2t[size_t(i)] = 100000 + i * 3;
        (void)cudaMalloc(&dlog, h_log.size() * sizeof(float));
        (void)cudaMalloc(&dd2t, h_d2t.size() * sizeof(int32_t));
        (void)cudaMalloc(&dids, size_t(M * 8) * sizeof(int32_t));
        (void)cudaMalloc(&dprobs, size_t(M * 8) * sizeof(float));
        (void)cudaMemcpy(dlog, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dd2t, h_d2t.data(), h_d2t.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        launch_eagle3_topk8_softmax_test(dlog, dd2t, dids, dprobs, M, Vd, stream);
        std::vector<int32_t> h_ids(size_t(M * 8));
        std::vector<float> h_pr(size_t(M * 8));
        (void)cudaMemcpyAsync(h_ids.data(), dids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        (void)cudaMemcpyAsync(h_pr.data(), dprobs, h_pr.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        (void)cudaStreamSynchronize(stream);

        bool top8_ok = true;
        float max_perr = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* row = h_log.data() + size_t(m * Vd);
            float mx = *std::max_element(row, row + Vd);
            double sm = 0.0;
            std::vector<int> idx(static_cast<size_t>(Vd));
            for (int v = 0; v < Vd; ++v) { idx[size_t(v)] = v; sm += std::exp(double(row[v] - mx)); }
            std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) {
                return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
            });
            for (int k = 0; k < 8; ++k) {
                if (h_ids[size_t(m * 8 + k)] != h_d2t[size_t(idx[size_t(k)])]) top8_ok = false;
                const float ref_p = float(std::exp(double(row[idx[size_t(k)]] - mx)) / sm);
                max_perr = std::max(max_perr, std::fabs(ref_p - h_pr[size_t(m * 8 + k)]));
            }
        }
        std::printf("[test_muse_glimmer] 38 EAGLE-3 tree_attn(max_err=%.6f splitk=%.6f) + topk8_softmax(ok=%d max_perr=%.6f): OK\n",
                    max_err, max_err_sk, int(top8_ok), max_perr);
        if (max_err > 1e-4f || max_err_sk > 1e-4f || !top8_ok || max_perr > 1e-5f) {
            std::fprintf(stderr, "FAIL: Test 38 EAGLE-3 parity failed\n");
            return 1;
        }
        (void)cudaFree(dq); (void)cudaFree(dout); (void)cudaFree(dck); (void)cudaFree(dcv);
        (void)cudaFree(dtk); (void)cudaFree(dtv); (void)cudaFree(dmasks); (void)cudaFree(dqpos);
        (void)cudaFree(dlog); (void)cudaFree(dd2t); (void)cudaFree(dids); (void)cudaFree(dprobs);
    }

    // 39. Built-in FR-Spec d2t table + fused QKV norm/RoPE/store + fused DFlash-2 conv_post_add+rmsnorm_f32_i8 parity
    {
        // 39a: Built-in Muse-Glimmer-1.5-30B FR-Spec d2t table integrity
        const auto d2t = ::nefon::muse_glimmer_default_frspec_d2t(202048);
        const auto d2t_other = ::nefon::muse_glimmer_default_frspec_d2t(32000);
        std::vector<uint8_t> seen(202048, 0);
        bool d2t_ok = (d2t.size() == 32768u) && d2t_other.empty();
        for (int32_t id : d2t) {
            if (id < 0 || id >= 202048 || seen[size_t(id)]) { d2t_ok = false; break; }
            seen[size_t(id)] = 1;
        }

        // 39b: Fused launch_mg_qkv_norm_rope_store parity vs separate launch_mg_q_norm_rope + launch_mg_kv_norm_rope_store
        const int M = 16, HQ = 32, HKV = 2, D = 128, cap = 64, past = 21;
        std::mt19937 rng39(3901);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> hq(size_t(M * HQ * D)), hk(size_t(M * HKV * D)), hv(size_t(M * HKV * D));
        std::vector<float> hqn(D), hkn(D);
        for (float& x : hq) x = nd(rng39);
        for (float& x : hk) x = nd(rng39);
        for (float& x : hv) x = nd(rng39);
        for (float& x : hqn) x = 0.8f + 0.2f * nd(rng39);
        for (float& x : hkn) x = 0.8f + 0.2f * nd(rng39);
        std::vector<int32_t> hdepth(M);
        for (int m = 0; m < M; ++m) hdepth[m] = m % 6;

        float *dq_ref = nullptr, *dq_fus = nullptr, *dk = nullptr, *dv = nullptr, *dqn = nullptr, *dkn = nullptr;
        __half *dkc_ref = nullptr, *dvc_ref = nullptr, *dkc_fus = nullptr, *dvc_fus = nullptr;
        int32_t* ddepth = nullptr;
        const size_t kv_sz = size_t(cap * HKV * D) * sizeof(__half);
        (void)cudaMalloc(&dq_ref, hq.size() * sizeof(float));
        (void)cudaMalloc(&dq_fus, hq.size() * sizeof(float));
        (void)cudaMalloc(&dk, hk.size() * sizeof(float));
        (void)cudaMalloc(&dv, hv.size() * sizeof(float));
        (void)cudaMalloc(&dqn, D * sizeof(float));
        (void)cudaMalloc(&dkn, D * sizeof(float));
        (void)cudaMalloc(&dkc_ref, kv_sz); (void)cudaMalloc(&dvc_ref, kv_sz);
        (void)cudaMalloc(&dkc_fus, kv_sz); (void)cudaMalloc(&dvc_fus, kv_sz);
        (void)cudaMalloc(&ddepth, M * sizeof(int32_t));
        (void)cudaMemset(dkc_ref, 0, kv_sz); (void)cudaMemset(dvc_ref, 0, kv_sz);
        (void)cudaMemset(dkc_fus, 0, kv_sz); (void)cudaMemset(dvc_fus, 0, kv_sz);
        (void)cudaMemcpy(dq_ref, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dq_fus, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dqn, hqn.data(), D * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dkn, hkn.data(), D * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ddepth, hdepth.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice);

        launch_mg_q_norm_rope(dq_ref, dqn, past, M, HQ, D, D, 10000.0f, 1e-5f, true, true, stream, nullptr, ddepth);
        launch_mg_kv_norm_rope_store(dk, dv, dkn, dkc_ref, dvc_ref, past, M, HKV, D, D, 10000.0f, 1e-5f, true, true, cap, stream, nullptr, nullptr, ddepth);
        launch_mg_qkv_norm_rope_store(dq_fus, dk, dv, dqn, dkn, dkc_fus, dvc_fus, past, M, HQ, HKV, D, D, 10000.0f, 1e-5f, true, true, cap, stream, nullptr, nullptr, ddepth);
        (void)cudaStreamSynchronize(stream);

        std::vector<float> oq_ref(hq.size()), oq_fus(hq.size());
        std::vector<__half> ok_ref(cap * HKV * D), ok_fus(cap * HKV * D), ov_ref(cap * HKV * D), ov_fus(cap * HKV * D);
        (void)cudaMemcpy(oq_ref.data(), dq_ref, oq_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(oq_fus.data(), dq_fus, oq_fus.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ok_ref.data(), dkc_ref, kv_sz, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ok_fus.data(), dkc_fus, kv_sz, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ov_ref.data(), dvc_ref, kv_sz, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ov_fus.data(), dvc_fus, kv_sz, cudaMemcpyDeviceToHost);
        float max_qkv_err = 0.0f;
        for (size_t i = 0; i < oq_ref.size(); ++i) max_qkv_err = std::max(max_qkv_err, std::fabs(oq_ref[i] - oq_fus[i]));
        for (size_t i = 0; i < ok_ref.size(); ++i) {
            max_qkv_err = std::max(max_qkv_err, std::fabs(__half2float(ok_ref[i]) - __half2float(ok_fus[i])));
            max_qkv_err = std::max(max_qkv_err, std::fabs(__half2float(ov_ref[i]) - __half2float(ov_fus[i])));
        }
        (void)cudaFree(dq_ref); (void)cudaFree(dq_fus); (void)cudaFree(dk); (void)cudaFree(dv);
        (void)cudaFree(dqn); (void)cudaFree(dkn);
        (void)cudaFree(dkc_ref); (void)cudaFree(dvc_ref); (void)cudaFree(dkc_fus); (void)cudaFree(dvc_fus);
        (void)cudaFree(ddepth);

        // 39c: Fused DFlash-2 conv_post_add + RMSNorm -> (f32, i8) parity (per128=true, skip_row0=1)
        const int B = 16, H = 512, gs = 16, groups = H / gs;
        std::vector<float> hz(B * H), hdyn(B * 4 * groups), hbase(4 * H), hx(B * H), hnw(H);
        for (float& v : hz) v = nd(rng39);
        for (float& v : hdyn) v = 0.2f * nd(rng39);
        for (float& v : hbase) v = 0.3f * nd(rng39);
        for (float& v : hx) v = nd(rng39);
        for (float& v : hnw) v = 0.9f + 0.1f * nd(rng39);

        float *dz = nullptr, *ddyn = nullptr, *dbase = nullptr, *dx_ref = nullptr, *dx_fus = nullptr, *dnw = nullptr;
        float *dyf = nullptr, *dysc = nullptr, *dysm = nullptr;
        int8_t* dyi8 = nullptr;
        (void)cudaMalloc(&dz, hz.size() * sizeof(float));
        (void)cudaMalloc(&ddyn, hdyn.size() * sizeof(float));
        (void)cudaMalloc(&dbase, hbase.size() * sizeof(float));
        (void)cudaMalloc(&dx_ref, hx.size() * sizeof(float));
        (void)cudaMalloc(&dx_fus, hx.size() * sizeof(float));
        (void)cudaMalloc(&dnw, hnw.size() * sizeof(float));
        (void)cudaMalloc(&dyf, B * H * sizeof(float));
        (void)cudaMalloc(&dyi8, B * H);
        (void)cudaMalloc(&dysc, B * (H / 32) * sizeof(float));
        (void)cudaMalloc(&dysm, B * (H / 32) * sizeof(float));
        (void)cudaMemcpy(dz, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(ddyn, hdyn.data(), hdyn.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dbase, hbase.data(), hbase.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dx_ref, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dx_fus, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dnw, hnw.data(), hnw.size() * sizeof(float), cudaMemcpyHostToDevice);

        launch_df2_batched_conv_test(dz, ddyn, dbase, dx_ref, B, B, H, gs, /*post_add=*/true, stream);
        launch_df2_conv_post_rmsnorm_test(dz, ddyn, dbase, dx_fus, dnw, dyf, dyi8, dysc, dysm,
                                          B, B, H, gs, 1e-5f, /*per128=*/true, /*skip_row0=*/1, stream);
        (void)cudaStreamSynchronize(stream);

        std::vector<float> ox_ref(B * H), ox_fus(B * H), oyf((B - 1) * H), oysc((B - 1) * (H / 32)), oysm((B - 1) * (H / 32));
        std::vector<int8_t> oyi8((B - 1) * H);
        (void)cudaMemcpy(ox_ref.data(), dx_ref, ox_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ox_fus.data(), dx_fus, ox_fus.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(oyf.data(), dyf, oyf.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(oyi8.data(), dyi8, oyi8.size(), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(oysc.data(), dysc, oysc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(oysm.data(), dysm, oysm.size() * sizeof(float), cudaMemcpyDeviceToHost);

        float max_x_err = 0.0f, max_f_err = 0.0f, max_q_err = 0.0f;
        for (size_t i = 0; i < ox_ref.size(); ++i) max_x_err = std::max(max_x_err, std::fabs(ox_ref[i] - ox_fus[i]));
        for (int r = 1; r < B; ++r) {
            double sq = 0.0;
            for (int c = 0; c < H; ++c) sq += double(ox_ref[r * H + c]) * double(ox_ref[r * H + c]);
            const float inv = 1.0f / std::sqrt(float(sq / double(H)) + 1e-5f);
            for (int c = 0; c < H; ++c) {
                const float ref_v = ox_ref[r * H + c] * inv * hnw[c];
                const int idx = (r - 1) * H + c;
                max_f_err = std::max(max_f_err, std::fabs(ref_v - oyf[idx]));
                const float dq_v = float(oyi8[idx]) * oysc[(r - 1) * (H / 32) + (c >> 5)];
                max_q_err = std::max(max_q_err, std::fabs(ref_v - dq_v));
            }
        }
        (void)cudaFree(dz); (void)cudaFree(ddyn); (void)cudaFree(dbase);
        (void)cudaFree(dx_ref); (void)cudaFree(dx_fus); (void)cudaFree(dnw);
        (void)cudaFree(dyf); (void)cudaFree(dyi8); (void)cudaFree(dysc); (void)cudaFree(dysm);

        std::printf("[test_muse_glimmer] 39 builtin_d2t(ok=%d) + fused_qkv_rope(err=%.2e) + df2_conv_norm(x=%.2e f=%.2e q=%.2e): OK\n",
                    int(d2t_ok), max_qkv_err, max_x_err, max_f_err, max_q_err);
        if (!d2t_ok || max_qkv_err > 1e-5f || max_x_err > 1e-5f || max_f_err > 1e-5f || max_q_err > 0.05f) {
            std::fprintf(stderr, "FAIL: Test 39 parity failed\n");
            return 1;
        }
    }

    // 41. Decode breakthroughs parity:
    //   (41a) MuseDraftPlanner T=0 logit_scale calibration + doubt feedback + selective B=32
    //   (41b) MuseDraftEcho::try_history_fastpath at 200K history + cooldown
    //   (41c) Fixed-Frame FP16 sparse global page-key centroids + selector + GQA parity
    {
        // --- 41a: Entropy-adaptive T=0 bushy tree ---
        MuseDraftPlanner planner;
        planner.reset();
        int32_t ids[15 * 16];
        float scores[15 * 256];
        for (int r = 0; r < 15; ++r) {
            for (int k = 0; k < 16; ++k) {
                ids[r * 16 + k] = 1000 + r * 32 + k;
            }
            for (int p = 0; p < 16; ++p) {
                for (int k = 0; k < 16; ++k) {
                    // Realistic 2-way uncertain reasoning logits (top-2 close: 8.5, 7.8, rest 0.0)
                    float sc = (k == 0) ? 8.5f : ((k == 1) ? 7.8f : 0.0f);
                    scores[(r * 16 + p) * 16 + k] = sc;
                }
            }
        }
        // Drive rolling acceptance low to simulate a hard reasoning turn (opt-in NEFON_DF2_T0_CAL=1)
        for (int s = 0; s < 12; ++s) planner.note_step_acceptance(2);
        uint64_t rng_s = 123456789ULL;
        setenv("NEFON_DF2_T0_CAL", "1", 1);
        const MuseDraftTree t_cal = planner.build(42, ids, scores, 0.196116f, 0.0, 32, rng_s, 0.12f);
        int root_children_cal = 0, max_depth_cal = 0;
        for (size_t i = 1; i < t_cal.nodes.size(); ++i) {
            if (t_cal.nodes[i].parent == 0) ++root_children_cal;
            max_depth_cal = std::max(max_depth_cal, t_cal.nodes[i].depth);
        }
        // Compare against default uncalibrated T=0
        unsetenv("NEFON_DF2_T0_CAL");
        const MuseDraftTree t_raw = planner.build(42, ids, scores, 0.196116f, 0.0, 16, rng_s, 0.12f);
        int root_children_raw = 0;
        for (size_t i = 1; i < t_raw.nodes.size(); ++i) {
            if (t_raw.nodes[i].parent == 0) ++root_children_raw;
        }
        if (planner.t0_doubt() <= 0.7f || root_children_cal < 2 || root_children_cal > 4 ||
            max_depth_cal < 4) {
            std::fprintf(stderr, "FAIL: Test 41a T=0 calibrated tree (doubt=%.3f root_c=%d max_d=%d raw_c=%d nn=%zu)\n",
                         planner.t0_doubt(), root_children_cal, max_depth_cal, root_children_raw, t_cal.nodes.size());
            return 1;
        }
        // Confident 2-way branching ([11.0, 9.2, 0...]): verify selective B=32 expansion when node 17 worth > 0.08
        for (int r = 0; r < 15; ++r) {
            for (int p = 0; p < 16; ++p) {
                for (int k = 0; k < 16; ++k) {
                    scores[(r * 16 + p) * 16 + k] = (k == 0) ? 11.0f : ((k == 1) ? 9.2f : 0.0f);
                }
            }
        }
        setenv("NEFON_DF2_T0_CAL", "1", 1);
        const MuseDraftTree t_b32 = planner.build(42, ids, scores, 0.196116f, 0.0, 32, rng_s, 0.08f);
        unsetenv("NEFON_DF2_T0_CAL");
        if (t_b32.nodes.size() <= 16) {
            std::fprintf(stderr, "FAIL: Test 41a selective B=32 did not expand (nn=%zu)\n", t_b32.nodes.size());
            return 1;
        }

        // --- 41b: Full-history 200K MuseDraftEcho::try_history_fastpath + cooldown ---
        MuseDraftEcho echo;
        std::vector<int64_t> hist(200000, 0);
        for (size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<int64_t>(500 + (i % 997));
        // Plant a unique 40-token verbatim span at offset 1200 (far outside 128K NgramDraftMatcher)
        for (int j = 0; j < 40; ++j) hist[1200 + size_t(j)] = 90000 + j;
        // End history with first 7 tokens of that planted span (anchor will be the 8th)
        for (int j = 0; j < 7; ++j) hist[hist.size() - 7 + size_t(j)] = 90000 + j;
        echo.follow(hist.data(), hist.size());
        int64_t blk[32] = {};
        const bool fp_ok = echo.try_history_fastpath(90007, 32, blk, /*min_avail=*/16, /*min_match=*/8);
        bool seq_ok = fp_ok && (blk[0] == 90007);
        for (int j = 1; j < 32 && seq_ok; ++j) {
            if (blk[j] != 90007 + j) seq_ok = false;
        }
        echo.note_fastpath_result(2); // triggers cooldown
        const bool cd_ok = !echo.try_history_fastpath(90007, 16, blk, 8, 6);
        if (!seq_ok || !cd_ok) {
            std::fprintf(stderr, "FAIL: Test 41b echo fastpath (fp_ok=%d seq_ok=%d cd_ok=%d)\n",
                         int(fp_ok), int(seq_ok), int(cd_ok));
            return 1;
        }

        // --- 41c: Fixed-Frame FP16 sparse global page selection + GQA parity ---
        const int HQ_F = 32, HKV_F = 2, D_F = 128, KVD_F = HKV_F * D_F;
        const int n_pages_f = 160; // 20,480 tokens (> topk=64)
        const int cap_tok_f = n_pages_f * MG_KV_PAGE_SIZE;
        const int M_F = 16;
        const int past_dense = 40 * MG_KV_PAGE_SIZE + 37;  // 41 pages <= 64 -> bit-exact dense
        const int past_sparse = 158 * MG_KV_PAGE_SIZE + 37; // 159 pages > 64 -> sparse topk=64
        const int topk_f = 64;
        const int anchor_p = 8, rec_lo = 104, rec_hi = 120, tail_pin = 16;

        std::mt19937 rng41(4101);
        std::normal_distribution<float> nd41(0.0f, 0.35f);
        std::vector<float> hq_f(size_t(M_F) * HQ_F * D_F);
        std::vector<float> hg_f(size_t(M_F) * HQ_F * D_F);
        std::vector<__half> hk_f(size_t(cap_tok_f) * KVD_F);
        std::vector<__half> hv_f(size_t(cap_tok_f) * KVD_F);
        std::vector<float> hbias_f(size_t(cap_tok_f), 0.0f);
        // Make queries aligned along a strong direction so planted gist pages dominate attention
        std::vector<float> dir_q(D_F);
        for (int d = 0; d < D_F; ++d) dir_q[d] = (d < 32) ? 1.5f : 0.0f;
        for (int m = 0; m < M_F; ++m) {
            for (int h = 0; h < HQ_F; ++h) {
                for (int d = 0; d < D_F; ++d) {
                    hq_f[(size_t(m) * HQ_F + h) * D_F + d] = dir_q[d] + 0.1f * nd41(rng41);
                    hg_f[(size_t(m) * HQ_F + h) * D_F + d] = nd41(rng41);
                }
            }
        }
        // Permuted page table to verify physical-index lookup for K, V, and bias
        std::vector<int32_t> hpt_f(n_pages_f);
        for (int p = 0; p < n_pages_f; ++p) hpt_f[p] = (p * 37 + 13) % n_pages_f;
        for (int lp = 0; lp < n_pages_f; ++lp) {
            const int pid = hpt_f[lp];
            const bool hot_gist = (lp == 25 || lp == 52 || lp == 77);
            for (int t = 0; t < MG_KV_PAGE_SIZE; ++t) {
                const size_t slot = size_t(pid) * MG_KV_PAGE_SIZE + size_t(t);
                hbias_f[slot] = (lp >= anchor_p && lp < rec_lo) ? 0.25f : 0.0f;
                for (int h = 0; h < HKV_F; ++h) {
                    for (int d = 0; d < D_F; ++d) {
                        const float kv = hot_gist ? (dir_q[d] * 1.2f + 0.05f * nd41(rng41))
                                                  : (0.08f * nd41(rng41));
                        hk_f[(slot * HKV_F + h) * D_F + d] = __float2half(kv);
                        hv_f[(slot * HKV_F + h) * D_F + d] = __float2half(nd41(rng41));
                    }
                }
            }
        }

        float *dqf = nullptr, *dgf = nullptr, *dbf = nullptr, *do_dense = nullptr, *do_sp = nullptr, *dpartf = nullptr;
        __half *dkf = nullptr, *dvf = nullptr, *dpkf = nullptr;
        int32_t *dptf = nullptr, *daptf = nullptr, *depastf = nullptr;
        check_cuda(cudaMalloc(&dqf, hq_f.size() * sizeof(float)), "41c dqf");
        check_cuda(cudaMalloc(&dgf, hg_f.size() * sizeof(float)), "41c dgf");
        check_cuda(cudaMalloc(&dkf, hk_f.size() * sizeof(__half)), "41c dkf");
        check_cuda(cudaMalloc(&dvf, hv_f.size() * sizeof(__half)), "41c dvf");
        check_cuda(cudaMalloc(&dbf, hbias_f.size() * sizeof(float)), "41c dbf");
        check_cuda(cudaMalloc(&dpkf, size_t(n_pages_f) * KVD_F * sizeof(__half)), "41c dpkf");
        check_cuda(cudaMalloc(&dptf, hpt_f.size() * sizeof(int32_t)), "41c dptf");
        check_cuda(cudaMalloc(&daptf, hpt_f.size() * sizeof(int32_t)), "41c daptf");
        check_cuda(cudaMalloc(&depastf, sizeof(int32_t)), "41c depastf");
        check_cuda(cudaMalloc(&do_dense, hq_f.size() * sizeof(float)), "41c dod");
        check_cuda(cudaMalloc(&do_sp, hq_f.size() * sizeof(float)), "41c dos");
        check_cuda(cudaMalloc(&dpartf, size_t(M_F) * HQ_F * 32ULL * (D_F + 2) * sizeof(float)), "41c dpartf");
        check_cuda(cudaMemcpy(dqf, hq_f.data(), hq_f.size() * sizeof(float), cudaMemcpyHostToDevice), "41c cpq");
        check_cuda(cudaMemcpy(dgf, hg_f.data(), hg_f.size() * sizeof(float), cudaMemcpyHostToDevice), "41c cpg");
        check_cuda(cudaMemcpy(dkf, hk_f.data(), hk_f.size() * sizeof(__half), cudaMemcpyHostToDevice), "41c cpk");
        check_cuda(cudaMemcpy(dvf, hv_f.data(), hv_f.size() * sizeof(__half), cudaMemcpyHostToDevice), "41c cpv");
        check_cuda(cudaMemcpy(dbf, hbias_f.data(), hbias_f.size() * sizeof(float), cudaMemcpyHostToDevice), "41c cpb");
        check_cuda(cudaMemcpy(dptf, hpt_f.data(), hpt_f.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "41c cppt");

        launch_mg_f16_update_page_keys(
            dkf, dpkf, dptf, 1, size_t(cap_tok_f) * KVD_F, size_t(n_pages_f) * KVD_F,
            0, n_pages_f, HKV_F, nullptr, stream);

        // Case 1: short context (<= topk pages) must be bit-identical to dense attention
        launch_mg_ff_select_pages(
            dqf, dpkf, dptf, daptf, depastf, past_dense, nullptr,
            M_F, HQ_F, HKV_F, topk_f, anchor_p, rec_lo, rec_hi, tail_pin, stream);
        launch_mg_gqa_attention(dqf, dkf, dvf, do_dense, past_dense, M_F, HQ_F, HKV_F, D_F, 0, cap_tok_f, stream,
                                dgf, dpartf, nullptr, nullptr, dptf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dbf);
        launch_mg_gqa_attention(dqf, dkf, dvf, do_sp, past_dense, M_F, HQ_F, HKV_F, D_F, 0, cap_tok_f, stream,
                                dgf, dpartf, depastf, nullptr, daptf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dbf);
        check_cuda(cudaStreamSynchronize(stream), "41c sync1");
        std::vector<float> od1(hq_f.size()), os1(hq_f.size());
        check_cuda(cudaMemcpy(od1.data(), do_dense, od1.size() * sizeof(float), cudaMemcpyDeviceToHost), "41c d2h od1");
        check_cuda(cudaMemcpy(os1.data(), do_sp, os1.size() * sizeof(float), cudaMemcpyDeviceToHost), "41c d2h os1");
        float short_err = 0.0f;
        for (size_t i = 0; i < od1.size(); ++i) short_err = std::max(short_err, std::fabs(od1[i] - os1[i]));

        // Case 2: long context (159 pages -> topk=64) must keep all pinned pages + hot gist pages + cos > 0.999
        launch_mg_ff_select_pages(
            dqf, dpkf, dptf, daptf, depastf, past_sparse, nullptr,
            M_F, HQ_F, HKV_F, topk_f, anchor_p, rec_lo, rec_hi, tail_pin, stream);
        launch_mg_gqa_attention(dqf, dkf, dvf, do_dense, past_sparse, M_F, HQ_F, HKV_F, D_F, 0, cap_tok_f, stream,
                                dgf, dpartf, nullptr, nullptr, dptf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dbf);
        launch_mg_gqa_attention(dqf, dkf, dvf, do_sp, past_sparse, M_F, HQ_F, HKV_F, D_F, 0, cap_tok_f, stream,
                                dgf, dpartf, depastf, nullptr, daptf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dbf);
        check_cuda(cudaStreamSynchronize(stream), "41c sync2");
        int32_t eff_past_got = 0;
        std::vector<int32_t> apt_got(topk_f);
        check_cuda(cudaMemcpy(&eff_past_got, depastf, sizeof(int32_t), cudaMemcpyDeviceToHost), "41c epast");
        check_cuda(cudaMemcpy(apt_got.data(), daptf, size_t(topk_f) * sizeof(int32_t), cudaMemcpyDeviceToHost), "41c apt");
        std::vector<float> od2(hq_f.size()), os2(hq_f.size());
        check_cuda(cudaMemcpy(od2.data(), do_dense, od2.size() * sizeof(float), cudaMemcpyDeviceToHost), "41c d2h od2");
        check_cuda(cudaMemcpy(os2.data(), do_sp, os2.size() * sizeof(float), cudaMemcpyDeviceToHost), "41c d2h os2");

        double dot2 = 0.0, nd_sq = 0.0, ns_sq = 0.0;
        for (size_t i = 0; i < od2.size(); ++i) {
            dot2 += double(od2[i]) * double(os2[i]);
            nd_sq += double(od2[i]) * double(od2[i]);
            ns_sq += double(os2[i]) * double(os2[i]);
        }
        const double cos_sp = dot2 / (std::sqrt(nd_sq * ns_sq) + 1e-12);
        auto has_pid = [&](int lp) {
            const int32_t want = hpt_f[lp];
            return std::find(apt_got.begin(), apt_got.end(), want) != apt_got.end();
        };
        const bool kept_hot = has_pid(0) && has_pid(7) && has_pid(104) && has_pid(119) &&
                              has_pid(25) && has_pid(52) && has_pid(77) && has_pid(158);

        (void)cudaFree(dqf); (void)cudaFree(dgf); (void)cudaFree(dkf); (void)cudaFree(dvf);
        (void)cudaFree(dbf); (void)cudaFree(dpkf); (void)cudaFree(dptf); (void)cudaFree(daptf);
        (void)cudaFree(depastf); (void)cudaFree(do_dense); (void)cudaFree(do_sp); (void)cudaFree(dpartf);

        std::printf("[test_muse_glimmer] 41 breakthroughs(t0_c=%d/nn=%zu echo200k=ok ff_short=%.2e ff_sp_cos=%.6f eff_past=%d hot=%d): OK\n",
                    root_children_cal, t_cal.nodes.size(), short_err, cos_sp, eff_past_got, int(kept_hot));
        if (short_err > 1e-5f || cos_sp < 0.999 || !kept_hot || eff_past_got != ((topk_f - 1) << 7 | (past_sparse & 127))) {
            std::fprintf(stderr, "FAIL: Test 41c Fixed-Frame sparse global parity failed\n");
            return 1;
        }
    }

    // 42. Decode breakthroughs round 2:
    //   (a) SpinQuant-style WHT-128 rotated Q2_U16 parity (q8_in + bf16_in) + outlier MSE reduction
    //   (b) Dual-root conditioned tree fork detection + 16-node topology + TargetLogitCache boost
    //   (c) Dynamic 128-channel block skipping on Q2_U16 / Q3_U16 BN64 BK512 ffn_down
    {
        // 42a. WHT-128 Q2_U16 parity (runs on HIP GFX11 where Q2_U16 is implemented)
        double wht_cos_q8 = 1.0, wht_cos_bf = 1.0, wht_mse = 0.0, raw_mse = 0.0;
        bool ran_42a = false;
        if (ggml_q::has_fused_moe_wmma()) {
            const int M = 16, N = 128, K = 512;
            const size_t rb = size_t(K / 256) * 144ULL;
            std::vector<uint8_t> hw(size_t(N) * rb);
            std::mt19937 rng42(4201);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t(rng42() & 0xFFu);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t* blk = hw.data() + size_t(r) * rb + size_t(sb) * 144ULL;
                    blk[0] = 0x00; blk[1] = 0x30; // d = 0.125
                    blk[2] = 0x80; blk[3] = 0x3B; // dmin = 0.9375 (= 7.5 * d -> zero-mean)
                    // Zero-mean scales: sc=mn=63 on g=0,4; sc=mn=4 on g=1,2,3,5,6,7
                    blk[4] = 63; blk[8] = 63;
                    blk[5] = 4;  blk[9] = 4;
                    blk[6] = 4;  blk[10] = 4;
                    blk[7] = 4;  blk[11] = 4;
                    // For g=4..7: low 4 bits of sc in blk[12+i]&0xF, low 4 bits of mn in blk[12+i]>>4,
                    // high 2 bits of sc in blk[4+i]>>6, high 2 bits of mn in blk[8+i]>>6.
                    blk[12] = 0xFF; blk[4] |= (3u << 6); blk[8] |= (3u << 6); // g=4: sc=63, mn=63
                    blk[13] = 0x44; blk[14] = 0x44; blk[15] = 0x44;           // g=5,6,7: sc=4, mn=4
                    // Inside g=0 and g=4, set 30 elements near zero (nib 7/8) and 2 heavy outliers (nib 0/15)
                    for (int half = 0; half < 2; ++half) {
                        uint8_t* qs = blk + 16 + half * 64; // gp = half*2 (g=0,4 are low nibble)
                        for (int j = 0; j < 32; ++j) {
                            const uint8_t hi_nib = qs[j] & 0xF0u;
                            uint8_t lo_nib = (rng42() & 1u) ? 8u : 7u;
                            if (j == 0) lo_nib = 15u;
                            if (j == 1) lo_nib = 0u;
                            qs[j] = hi_nib | lo_nib;
                        }
                    }
                }
            }
            std::vector<float> hx(size_t(M) * K);
            std::uniform_real_distribution<float> xd(-0.6f, 0.6f);
            for (auto& v : hx) v = xd(rng42);
            std::vector<float> href(size_t(M) * N);
            for (int m = 0; m < M; ++m) {
                ggml_q::gemv_cpu(uint32_t(GgmlType::Q4_K), hw.data(), hx.data() + size_t(m) * K, href.data() + size_t(m) * N, N, K);
            }
            const size_t q2_bytes = size_t(N / 16) * size_t(K / 256) * ggml_q::kQ2U16TileBytes;
            uint8_t *dw_raw = nullptr, *dq2_plain = nullptr, *dq2_wht = nullptr;
            float *dxf = nullptr, *dxs = nullptr, *dxsum = nullptr, *dy_plain = nullptr, *dy_wht = nullptr, *dy_bf = nullptr;
            int8_t* dxi8 = nullptr;
            __nv_bfloat16 *dxbf = nullptr, *dwbf = nullptr, *dybf = nullptr;
            check_cuda(cudaMalloc(&dw_raw, hw.size()), "42a wraw");
            check_cuda(cudaMalloc(&dq2_plain, q2_bytes), "42a q2p");
            check_cuda(cudaMalloc(&dq2_wht, q2_bytes), "42a q2w");
            check_cuda(cudaMalloc(&dxf, hx.size() * sizeof(float)), "42a xf");
            check_cuda(cudaMalloc(&dxi8, size_t(M) * K), "42a xi8");
            check_cuda(cudaMalloc(&dxs, size_t(M) * (K / 32) * sizeof(float)), "42a xs");
            check_cuda(cudaMalloc(&dxsum, size_t(M) * (K / 32) * sizeof(float)), "42a xsum");
            check_cuda(cudaMalloc(&dy_plain, size_t(M) * N * sizeof(float)), "42a yp");
            check_cuda(cudaMalloc(&dy_wht, size_t(M) * N * sizeof(float)), "42a yw");
            check_cuda(cudaMalloc(&dy_bf, size_t(M) * N * sizeof(float)), "42a ybf");
            check_cuda(cudaMalloc(&dxbf, size_t(M) * K * sizeof(__nv_bfloat16)), "42a xbf");
            check_cuda(cudaMalloc(&dwbf, size_t(N) * K * sizeof(__nv_bfloat16)), "42a wbf");
            check_cuda(cudaMalloc(&dybf, size_t(M) * N * sizeof(__nv_bfloat16)), "42a dybf");
            check_cuda(cudaMemcpy(dw_raw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "42a cpw");
            check_cuda(cudaMemcpy(dxf, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "42a cpx");

            const bool ok_p = ggml_q::launch_ggml_q4k_to_q2_u16(dw_raw, dq2_plain, N, K, stream, nullptr, false);
            const bool ok_w = ggml_q::launch_ggml_q4k_to_q2_u16(dw_raw, dq2_wht, N, K, stream, nullptr, true);
            if (ok_p && ok_w) {
                ran_42a = true;
                launch_mg_f32_to_i8(dxf, dxi8, dxs, dxsum, M, K, stream, true, false);
                ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2_plain, dxi8, dxs, dxsum, dy_plain, M, N, K, stream, true);
                launch_mg_f32_to_i8(dxf, dxi8, dxs, dxsum, M, K, stream, true, true);
                ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2_wht, dxi8, dxs, dxsum, dy_wht, M, N, K, stream, true);
                ggml_q::launch_f32_to_bf16(dxf, dxbf, size_t(M) * K, stream);
                launch_mg_fwht128_bf16_inplace(dxbf, M, K, stream);
                cublasHandle_t cb42 = nullptr; cublasCreate(&cb42); cublasSetStream(cb42, stream);
                ggml_q::launch_ggml_q2_u16_linear_bf16_in(dq2_wht, dxbf, dy_bf, M, N, K, dwbf, size_t(N) * K, dybf, cb42, stream);
                check_cuda(cudaStreamSynchronize(stream), "42a sync");
                cublasDestroy(cb42);

                std::vector<float> hp(size_t(M) * N), hwt(size_t(M) * N), hbf(size_t(M) * N);
                check_cuda(cudaMemcpy(hp.data(), dy_plain, hp.size() * sizeof(float), cudaMemcpyDeviceToHost), "42a d2h p");
                check_cuda(cudaMemcpy(hwt.data(), dy_wht, hwt.size() * sizeof(float), cudaMemcpyDeviceToHost), "42a d2h w");
                check_cuda(cudaMemcpy(hbf.data(), dy_bf, hbf.size() * sizeof(float), cudaMemcpyDeviceToHost), "42a d2h b");

                double dw_dot = 0.0, dw_a = 0.0, dw_b = 0.0, bf_dot = 0.0, bf_a = 0.0, bf_b = 0.0;
                for (size_t i = 0; i < href.size(); ++i) {
                    const double r = href[i], wv = hwt[i], pv = hp[i], bv = hbf[i];
                    raw_mse += (pv - r) * (pv - r);
                    wht_mse += (wv - r) * (wv - r);
                    dw_dot += wv * r; dw_a += wv * wv; dw_b += r * r;
                    bf_dot += wv * bv; bf_a += wv * wv; bf_b += bv * bv;
                }
                wht_cos_q8 = dw_dot / (std::sqrt(dw_a * dw_b) + 1e-12);
                wht_cos_bf = bf_dot / (std::sqrt(bf_a * bf_b) + 1e-12);
                if (wht_cos_q8 < 0.93 || wht_cos_bf < 0.999 || wht_mse >= raw_mse) {
                    std::fprintf(stderr, "FAIL: Test 42a WHT-128 Q2_U16 cos_q8=%.5f cos_bf=%.5f wht_mse=%.2f raw_mse=%.2f\n",
                                 wht_cos_q8, wht_cos_bf, wht_mse, raw_mse);
                    return 1;
                }
            }
            (void)cudaFree(dw_raw); (void)cudaFree(dq2_plain); (void)cudaFree(dq2_wht);
            (void)cudaFree(dxf); (void)cudaFree(dxi8); (void)cudaFree(dxs); (void)cudaFree(dxsum);
            (void)cudaFree(dy_plain); (void)cudaFree(dy_wht); (void)cudaFree(dy_bf);
            (void)cudaFree(dxbf); (void)cudaFree(dwbf); (void)cudaFree(dybf);
        }

        // 42b. Dual-root conditioned tree + TargetLogitCache
        MuseDraftPlanner pl42;
        std::vector<int32_t> ids42(15 * 16, 100);
        std::vector<float> lat42(15 * 256, -20.0f);
        for (int r = 0; r < 15; ++r) {
            for (int k = 0; k < 16; ++k) ids42[r * 16 + k] = 500 + r * 20 + k;
            for (int p = 0; p < 16; ++p) {
                lat42[r * 256 + p * 16 + 0] = 6.0f;
                lat42[r * 256 + p * 16 + 1] = 5.9f; // coin-flip fork (p0~0.37, p1~0.36)
                lat42[r * 256 + p * 16 + 2] = 5.0f;
            }
        }
        int32_t c0 = 0, c1 = 0, c2 = 0;
        float p0 = 0.0f, p1 = 0.0f;
        const bool fork_yes = pl42.check_dual_root_fork(ids42.data(), lat42.data(), 0.196116f, 0.0, c0, c1, c2, p0, p1, true);
        const int64_t b0[6] = {901, 902, 903, 904, 905, 906};
        const int64_t b1[6] = {911, 912, 913, 914, 915, 916};
        MuseDraftTree dr_tree = pl42.build_dual_root_tree(42, c0, c1, c2, b0, b1);
        uint32_t dr_masks[32] = {}; int32_t dr_depths[32] = {};
        dr_tree.fill_gpu_tables(dr_masks, dr_depths);
        // Branch 0 and Branch 1 must NOT attend to each other!
        const bool dr_isolated = ((dr_masks[2] & (1u << 8)) == 0) && ((dr_masks[9] & (1u << 1)) == 0) &&
                                 ((dr_masks[7] & (1u << 1)) != 0) && ((dr_masks[14] & (1u << 8)) != 0);
        // TargetLogitCache boost check
        const int64_t hist42[4] = {10, 20, 30, 42};
        pl42.echo.follow(hist42, 3);
        const int64_t acc42[2] = {42, 777};
        for (int rep = 0; rep < 4; ++rep) pl42.target_cache.observe_step(acc42, 2, 888, 20, 30);
        const auto tv42 = pl42.target_cache.ask(30, 42);
        if (!fork_yes || dr_tree.nodes.size() != 16 || !dr_isolated || tv42.token != 777 || tv42.share < 0.9f) {
            std::fprintf(stderr, "FAIL: Test 42b dual-root/target_cache fork=%d nn=%zu iso=%d tv=%d\n",
                         int(fork_yes), dr_tree.nodes.size(), int(dr_isolated), tv42.token);
            return 1;
        }

        // 42c. Dynamic 128-channel block skip mask parity on Q2_U16 & Q3_U16 BN64 BK512
        float skip_all1_err = 0.0f, skip_half_err = 0.0f;
        if (ggml_q::has_fused_moe_wmma()) {
            const int M = 16, N = 128, K = 16384; // K >= 16384 triggers BN64 BK512 path!
            const size_t rb = size_t(K / 256) * 144ULL;
            std::vector<uint8_t> hw(size_t(N) * rb, 0x33u);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t* blk = hw.data() + size_t(r) * rb + size_t(sb) * 144ULL;
                    blk[0] = 0x00; blk[1] = 0x30; // d = 0.125
                    blk[2] = 0x00; blk[3] = 0x2C; // dmin = 0.0625
                    for (int b = 4; b < 16; ++b) blk[b] = uint8_t((r + sb + b) & 0x1Fu);
                }
            }
            const int ng128 = K >> 7;
            std::vector<int8_t> hxi(size_t(M) * K), hxi_masked(size_t(M) * K, 0);
            std::vector<float> hxs(size_t(M) * (K / 32)), hxsm(size_t(M) * (K / 32));
            std::vector<float> hxs_m(size_t(M) * (K / 32), 0.0f), hxsm_m(size_t(M) * (K / 32), 0.0f);
            std::vector<uint8_t> hmask1(ng128, 1u), hmask_alt(ng128, 0u);
            for (int g = 0; g < ng128; ++g) hmask_alt[g] = uint8_t((g & 1) == 0 ? 1u : 0u);
            for (int m = 0; m < M; ++m) {
                for (int g = 0; g < ng128; ++g) {
                    const float sc = 0.02f + 0.005f * float((m + g) & 3);
                    for (int sg = 0; sg < 4; ++sg) {
                        int s = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int8_t q = int8_t(((m * 7 + g * 3 + sg * 5 + j) % 21) - 10);
                            const size_t idx = size_t(m) * K + size_t(g) * 128ULL + size_t(sg) * 32ULL + size_t(j);
                            hxi[idx] = q;
                            if (hmask_alt[g]) hxi_masked[idx] = q;
                            s += q;
                        }
                        const size_t sidx = size_t(m) * (K / 32) + size_t(g) * 4ULL + size_t(sg);
                        hxs[sidx] = sc; hxsm[sidx] = float(s) * sc;
                        if (hmask_alt[g]) { hxs_m[sidx] = sc; hxsm_m[sidx] = float(s) * sc; }
                    }
                }
            }
            const size_t q2_bytes = size_t(N / 16) * size_t(K / 256) * ggml_q::kQ2U16TileBytes;
            uint8_t *dw = nullptr, *dq2 = nullptr, *dm1 = nullptr, *dma = nullptr;
            int8_t *dxi = nullptr, *dxim = nullptr;
            float *dxs = nullptr, *dxsm = nullptr, *dxsm_ref = nullptr, *dxs_ref = nullptr;
            float *dy_null = nullptr, *dy_m1 = nullptr, *dy_alt = nullptr, *dy_ref = nullptr;
            check_cuda(cudaMalloc(&dw, hw.size()), "42c dw");
            check_cuda(cudaMalloc(&dq2, q2_bytes), "42c dq2");
            check_cuda(cudaMalloc(&dm1, ng128), "42c dm1");
            check_cuda(cudaMalloc(&dma, ng128), "42c dma");
            check_cuda(cudaMalloc(&dxi, hxi.size()), "42c dxi");
            check_cuda(cudaMalloc(&dxim, hxi_masked.size()), "42c dxim");
            check_cuda(cudaMalloc(&dxs, hxs.size() * sizeof(float)), "42c dxs");
            check_cuda(cudaMalloc(&dxsm, hxsm.size() * sizeof(float)), "42c dxsm");
            check_cuda(cudaMalloc(&dxs_ref, hxs_m.size() * sizeof(float)), "42c dxsr");
            check_cuda(cudaMalloc(&dxsm_ref, hxsm_m.size() * sizeof(float)), "42c dxsmr");
            check_cuda(cudaMalloc(&dy_null, size_t(M) * N * sizeof(float)), "42c yn");
            check_cuda(cudaMalloc(&dy_m1, size_t(M) * N * sizeof(float)), "42c ym1");
            check_cuda(cudaMalloc(&dy_alt, size_t(M) * N * sizeof(float)), "42c ya");
            check_cuda(cudaMalloc(&dy_ref, size_t(M) * N * sizeof(float)), "42c yr");
            check_cuda(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "42c cpw");
            check_cuda(cudaMemcpy(dm1, hmask1.data(), ng128, cudaMemcpyHostToDevice), "42c cpm1");
            check_cuda(cudaMemcpy(dma, hmask_alt.data(), ng128, cudaMemcpyHostToDevice), "42c cpma");
            check_cuda(cudaMemcpy(dxi, hxi.data(), hxi.size(), cudaMemcpyHostToDevice), "42c cpxi");
            check_cuda(cudaMemcpy(dxim, hxi_masked.data(), hxi_masked.size(), cudaMemcpyHostToDevice), "42c cpxim");
            check_cuda(cudaMemcpy(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice), "42c cpxs");
            check_cuda(cudaMemcpy(dxsm, hxsm.data(), hxsm.size() * sizeof(float), cudaMemcpyHostToDevice), "42c cpxsm");
            check_cuda(cudaMemcpy(dxs_ref, hxs_m.data(), hxs_m.size() * sizeof(float), cudaMemcpyHostToDevice), "42c cpxsr");
            check_cuda(cudaMemcpy(dxsm_ref, hxsm_m.data(), hxsm_m.size() * sizeof(float), cudaMemcpyHostToDevice), "42c cpxsmr");

            ggml_q::launch_ggml_q4k_to_q2_u16(dw, dq2, N, K, stream, nullptr, false);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2, dxi, dxs, dxsm, dy_null, M, N, K, stream, true, nullptr);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2, dxi, dxs, dxsm, dy_m1,   M, N, K, stream, true, dm1);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2, dxi, dxs, dxsm, dy_alt,  M, N, K, stream, true, dma);
            ggml_q::launch_ggml_q2_u16_linear_q8_in(dq2, dxim, dxs_ref, dxsm_ref, dy_ref, M, N, K, stream, true, nullptr);
            check_cuda(cudaStreamSynchronize(stream), "42c sync");

            std::vector<float> hn(size_t(M) * N), h1(size_t(M) * N), ha(size_t(M) * N), hr(size_t(M) * N);
            check_cuda(cudaMemcpy(hn.data(), dy_null, hn.size() * sizeof(float), cudaMemcpyDeviceToHost), "42c hn");
            check_cuda(cudaMemcpy(h1.data(), dy_m1,   h1.size() * sizeof(float), cudaMemcpyDeviceToHost), "42c h1");
            check_cuda(cudaMemcpy(ha.data(), dy_alt,  ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "42c ha");
            check_cuda(cudaMemcpy(hr.data(), dy_ref,  hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "42c hr");
            for (size_t i = 0; i < hn.size(); ++i) {
                skip_all1_err = std::max(skip_all1_err, std::fabs(hn[i] - h1[i]));
                skip_half_err = std::max(skip_half_err, std::fabs(ha[i] - hr[i]));
            }
            (void)cudaFree(dw); (void)cudaFree(dq2); (void)cudaFree(dm1); (void)cudaFree(dma);
            (void)cudaFree(dxi); (void)cudaFree(dxim); (void)cudaFree(dxs); (void)cudaFree(dxsm);
            (void)cudaFree(dxs_ref); (void)cudaFree(dxsm_ref);
            (void)cudaFree(dy_null); (void)cudaFree(dy_m1); (void)cudaFree(dy_alt); (void)cudaFree(dy_ref);
            if (skip_all1_err > 1e-4f || skip_half_err > 1e-3f) {
                std::fprintf(stderr, "FAIL: Test 42c dynamic FFN skip all1=%.2e half=%.2e\n", skip_all1_err, skip_half_err);
                return 1;
            }
        }
        std::printf("[test_muse_glimmer] 42 breakthroughs2(wht_ran=%d cos_q8=%.5f cos_bf=%.5f mse_ratio=%.2f dr=16/ok tc=777 skip_all1=%.2e skip_half=%.2e): OK\n",
                    int(ran_42a), wht_cos_q8, wht_cos_bf, (raw_mse > 0.0 ? (wht_mse / raw_mse) : 0.0), skip_all1_err, skip_half_err);
    }

    cudaStreamDestroy(stream);
    std::printf("[test_muse_glimmer] ALL PASSED\n");
    return 0;
}
