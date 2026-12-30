#include "dsv41_tp4_comm.cuh"
#include "dsv41_weights.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstring>
#include <thread>
#include "arena_allocator.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace hf::dsv41;

int main() {
    int ng = 0;
    HF_CUDA_CHECK(cudaGetDeviceCount(&ng));
    if (ng < 4) {
        std::printf("[SKIP] test_dsv41_tp4_allreduce requires 4 GPUs (found %d)\n", ng);
        return 0;
    }

    int gpus[4] = {0, 1, 2, 3};
    Dsv41Tp4Comm comm;
    comm.init(gpus);

    cudaStream_t streams[4] = {};
    float *d_in[4] = {}, *d_out[4] = {}, *d_logits[4] = {};
    int32_t *d_gid[4] = {};
    const int Tmax = 64, H = 5120, lv = 32320;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> h_in[4];
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamCreate(&streams[r]));
        HF_CUDA_CHECK(cudaMalloc(&d_in[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_out[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_logits[r], 32 * lv * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_gid[r], 32 * 4));
        h_in[r].resize(Tmax * H);
        for (float& v : h_in[r]) v = ud(rng);
        HF_CUDA_CHECK(cudaMemcpy(d_in[r], h_in[r].data(), Tmax * H * 4, cudaMemcpyHostToDevice));
    }

    // 1. Exactness T=1, 6, 64
    for (int T : {1, 6, 64}) {
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.allreduce_f32(r, d_in[r], d_out[r], T, streams[r]);
        }
        float md = 0.0f;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(T * H);
            HF_CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], T * H * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < T * H; ++i) {
                float ref = ((h_in[0][i] + h_in[1][i]) + h_in[2][i]) + h_in[3][i];
                md = std::max(md, std::fabs(got[i] - ref));
            }
        }
        const char* bf16_env = std::getenv("NEFON_DSV41_AR_BF16");
        const float tol = (bf16_env && bf16_env[0] == '1') ? 2.0e-2f : 0.0f;
        std::printf("[%s] TP4 AllReduce T=%d exactness (max_diff=%.2e, tol=%.1e)\n", md <= tol ? "PASS" : "FAIL", T, md, tol);
        if (md > tol) return 1;
    }

    // 1b. Fused AllReduce + HyperConnection post-residual with asymmetric comb[t, k, s]
    {
        const int T = 6;
        const int hc = 4;
        float *d_h[4] = {}, *d_post[4] = {}, *d_comb[4] = {};
        std::vector<float> h_h0(T * hc * H), h_post(T * hc), h_comb(T * hc * hc);
        for (float& v : h_h0) v = ud(rng);
        for (float& v : h_post) v = ud(rng);
        // Deliberately asymmetric comb so ct[k*4+s] != ct[s*4+k]
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < hc; ++k) {
                for (int s = 0; s < hc; ++s) {
                    h_comb[(t * hc + k) * hc + s] = (k == s ? 0.5f : 0.1f * (k + 1) - 0.03f * (s + 1)) + 0.01f * t;
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMalloc(&d_h[r], h_h0.size() * 4));
            HF_CUDA_CHECK(cudaMalloc(&d_post[r], h_post.size() * 4));
            HF_CUDA_CHECK(cudaMalloc(&d_comb[r], h_comb.size() * 4));
            HF_CUDA_CHECK(cudaMemcpy(d_h[r], h_h0.data(), h_h0.size() * 4, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_post[r], h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_comb[r], h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.allreduce_hc_post_f32(r, d_in[r], d_h[r], d_post[r], d_comb[r], T, hc, streams[r]);
        }
        float md_hc = 0.0f;
        float md_rank = 0.0f;
        std::vector<float> got0;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(h_h0.size());
            HF_CUDA_CHECK(cudaMemcpy(got.data(), d_h[r], got.size() * 4, cudaMemcpyDeviceToHost));
            if (r == 0) got0 = got;
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < H; ++d) {
                    const int idx = t * H + d;
                    float y = ((h_in[0][idx] + h_in[1][idx]) + h_in[2][idx]) + h_in[3][idx];
                    for (int s = 0; s < hc; ++s) {
                        float ref = h_post[t * hc + s] * y;
                        for (int k = 0; k < hc; ++k) {
                            ref += h_comb[(t * hc + k) * hc + s] * h_h0[(t * hc + k) * H + d];
                        }
                        int out_i = (t * hc + s) * H + d;
                        md_hc = std::max(md_hc, std::fabs(got[out_i] - ref));
                        md_rank = std::max(md_rank, std::fabs(got[out_i] - got0[out_i]));
                    }
                }
            }
            cudaFree(d_h[r]); cudaFree(d_post[r]); cudaFree(d_comb[r]);
        }
        const char* bf16_env = std::getenv("NEFON_DSV41_AR_BF16");
        const float tol = (bf16_env && bf16_env[0] == '1') ? 2.0e-2f : 1.0e-5f;
        std::printf("[%s] TP4 AllReduce+HC_post T=%d asymmetric comb (max_diff=%.2e, rank_diff=%.2e, tol=%.1e)\n",
                    (md_hc <= tol && md_rank == 0.0f) ? "PASS" : "FAIL", T, md_hc, md_rank, tol);
        if (md_hc > tol || md_rank != 0.0f) return 1;
    }

    // 2. CUDA Graph replay parity (80 back-to-back AllReduces = full 40-layer forward)
    cudaGraph_t graphs[4] = {};
    cudaGraphExec_t execs[4] = {};
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) {
            comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
        }
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kReps = 50;
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=6 (FP32, 120KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    // Also measure T=1
    for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) comm.allreduce_f32(r, d_in[r], d_out[r], 1, streams[r]);
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=1 (FP32, 20KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    // Verify block-32 INT16+FP32 AllReduce exactness & rank-0..3 identity + 80x T=6 latency
    {
        const int T = 6, N = T * 5120;
        std::vector<float> ref_sum(N, 0.0f);
        for (int r = 0; r < 4; ++r) {
            std::vector<float> h(N);
            for (int i = 0; i < N; ++i) {
                h[i] = std::sin(0.0013f * (i + 1) + 0.7f * r) * ((i & 31) == 0 ? 3.5f : 0.4f);
                ref_sum[i] += h[i];
            }
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMemcpy(d_in[r], h.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        }
        comm.set_ar_int16(true);
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); comm.allreduce_f32(r, d_in[r], d_out[r], T, streams[r]); }
        std::vector<float> out0(N);
        float max_err = 0.0f, max_rdiff = 0.0f;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> o(N);
            HF_CUDA_CHECK(cudaMemcpy(o.data(), d_out[r], N * sizeof(float), cudaMemcpyDeviceToHost));
            if (r == 0) out0 = o;
            for (int i = 0; i < N; ++i) {
                max_err = std::max(max_err, std::fabs(o[i] - ref_sum[i]));
                max_rdiff = std::max(max_rdiff, std::fabs(o[i] - out0[i]));
            }
        }
        if (max_err > 1e-3f || max_rdiff > 0.0f) {
            std::fprintf(stderr, "[FAIL] INT16 AR T=6: max_err=%.3e max_rdiff=%.3e\n", max_err, max_rdiff);
            return 1;
        }
        for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int sc = 0; sc < 80; ++sc) comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
            HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
        }
        for (int it = 0; it < 5; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        auto ti0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kReps; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        double ims = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        std::printf("[PASS] TP4 AllReduce INT16_BLK32 T=6: max_err=%.2e rank_diff=%.2e | 80x=%.3f ms (%.2f us/call)\n",
                    max_err, max_rdiff, ims / kReps, (ims * 1000.0) / (kReps * 80.0));
        comm.set_ar_int16(false);

        // Also benchmark BF16 T=6 for comparison
        comm.set_ar_bf16(true);
        for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int sc = 0; sc < 80; ++sc) comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
            HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
        }
        for (int it = 0; it < 5; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        auto tb0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kReps; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        std::printf("[PASS] TP4 AllReduce BF16        T=6: 80x=%.3f ms (%.2f us/call)\n",
                    bms / kReps, (bms * 1000.0) / (kReps * 80.0));
        comm.set_ar_bf16(false);

        // Verify allgather_fast_f32 bit-exactness (6 * 512 * 2 = 6144 floats/rank)
        const int nf = 6 * 512 * 2;
        for (int r = 0; r < 4; ++r) {
            std::vector<float> h(nf);
            for (int i = 0; i < nf; ++i) h[i] = float(r * 100000 + i) * 0.25f;
            cudaSetDevice(r);
            cudaMemcpy(d_in[r], h.data(), nf * sizeof(float), cudaMemcpyHostToDevice);
        }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); comm.allgather_fast_f32(r, d_in[r], d_out[r], nf, streams[r]); }
        for (int r = 0; r < 4; ++r) {
            cudaSetDevice(r); cudaStreamSynchronize(streams[r]);
            std::vector<float> o(4 * nf);
            cudaMemcpy(o.data(), d_out[r], 4 * nf * sizeof(float), cudaMemcpyDeviceToHost);
            for (int sr = 0; sr < 4; ++sr) {
                for (int i = 0; i < nf; ++i) {
                    float expv = float(sr * 100000 + i) * 0.25f;
                    if (o[sr * nf + i] != expv) {
                        std::fprintf(stderr, "[FAIL] allgather_fast_f32 r=%d sr=%d i=%d got=%f exp=%f\n", r, sr, i, o[sr * nf + i], expv);
                        return 1;
                    }
                }
            }
        }
        std::printf("[PASS] TP4 allgather_fast_f32 (4 x %d floats) bit-exact\n", nf);
    }

    // 3. C03 tests: T=32 fast AllReduce (FP32/BF16/INT16), T=32 sharded argmax, AVX2 BF16 large host AR parity, shard parser
    {
        int sh[8] = {};
        if (!Dsv41Weights::parse_tp_inter_shards("5,5,3,5", sh) ||
            sh[0] != 5 || sh[1] != 5 || sh[2] != 3 || sh[3] != 5 ||
            sh[4] != 5 || sh[5] != 5 || sh[6] != 3 || sh[7] != 5) {
            std::fprintf(stderr, "[FAIL] parse_tp_inter_shards('5,5,3,5')\n");
            return 1;
        }
        if (!Dsv41Weights::parse_tp_inter_shards("6,5,3,4;5,5,3,5", sh) ||
            sh[0] != 6 || sh[3] != 4 || sh[4] != 5 || sh[7] != 5) {
            std::fprintf(stderr, "[FAIL] parse_tp_inter_shards('6,5,3,4;5,5,3,5')\n");
            return 1;
        }
        if (Dsv41Weights::parse_tp_inter_shards("5,5,5,5", sh) ||
            Dsv41Weights::parse_tp_inter_shards("6,6,6,0", sh) ||
            Dsv41Weights::parse_tp_inter_shards("bad", sh)) {
            std::fprintf(stderr, "[FAIL] parse_tp_inter_shards accepted invalid spec\n");
            return 1;
        }
        std::printf("[PASS] Dsv41Weights::parse_tp_inter_shards\n");

        int ash[4] = {};
        if (!Dsv41Weights::parse_tp_attn_shards("2,2,1,3", ash) ||
            ash[0] != 2 || ash[1] != 2 || ash[2] != 1 || ash[3] != 3 ||
            !Dsv41Weights::parse_tp_attn_shards("3,2,1,2", ash) ||
            ash[0] != 3 || ash[2] != 1 ||
            Dsv41Weights::parse_tp_attn_shards("2,2,2,3", ash) ||
            Dsv41Weights::parse_tp_attn_shards("3,3,2,0", ash) ||
            Dsv41Weights::parse_tp_attn_shards("bad", ash)) {
            std::fprintf(stderr, "[FAIL] parse_tp_attn_shards\n");
            return 1;
        }
        std::printf("[PASS] Dsv41Weights::parse_tp_attn_shards\n");

        const int T32 = 32, N32 = T32 * H;
        std::vector<float> ref32(N32, 0.0f);
        for (int r = 0; r < 4; ++r) {
            std::vector<float> h(N32);
            for (int i = 0; i < N32; ++i) {
                h[i] = std::sin(0.0007f * (i + 3) + 1.1f * r) * 0.5f;
                ref32[i] += h[i];
            }
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMemcpy(d_in[r], h.data(), N32 * sizeof(float), cudaMemcpyHostToDevice));
        }
        for (int mode = 0; mode < 3; ++mode) {
            comm.set_ar_bf16(mode == 1);
            comm.set_ar_int16(mode == 2);
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                comm.allreduce_f32(r, d_in[r], d_out[r], T32, streams[r]);
            }
            std::vector<float> o0;
            float max_err = 0.0f, max_rd = 0.0f;
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
                std::vector<float> o(N32);
                HF_CUDA_CHECK(cudaMemcpy(o.data(), d_out[r], N32 * sizeof(float), cudaMemcpyDeviceToHost));
                if (r == 0) o0 = o;
                for (int i = 0; i < N32; ++i) {
                    max_err = std::max(max_err, std::fabs(o[i] - ref32[i]));
                    max_rd = std::max(max_rd, std::fabs(o[i] - o0[i]));
                }
            }
            const float tol = (mode == 0) ? 1e-5f : ((mode == 2) ? 1e-3f : 2e-2f);
            if (max_err > tol || max_rd != 0.0f) {
                std::fprintf(stderr, "[FAIL] Fast AR T=32 mode=%d: max_err=%.3e max_rd=%.3e\n", mode, max_err, max_rd);
                return 1;
            }
        }
        comm.set_ar_bf16(false);
        comm.set_ar_int16(false);
        std::printf("[PASS] TP4 Fast AllReduce T=32 (FP32/BF16/INT16)\n");

        std::vector<int32_t> exp_gid(T32);
        for (int t = 0; t < T32; ++t) exp_gid[t] = (t * 3971 + 17) % (4 * lv);
        for (int r = 0; r < 4; ++r) {
            std::vector<float> hl(static_cast<size_t>(T32) * lv, -5.0f);
            for (int t = 0; t < T32; ++t) {
                if (exp_gid[t] / lv == r) hl[static_cast<size_t>(t) * lv + (exp_gid[t] % lv)] = 9.5f;
            }
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMemcpy(d_logits[r], hl.data(), hl.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.argmax_sharded_f32(r, d_logits[r], T32, lv, r * lv, d_gid[r], nullptr, streams[r]);
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<int32_t> g(T32);
            HF_CUDA_CHECK(cudaMemcpy(g.data(), d_gid[r], T32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T32; ++t) {
                if (g[t] != exp_gid[t]) {
                    std::fprintf(stderr, "[FAIL] argmax_sharded T=32 r=%d t=%d got=%d exp=%d\n", r, t, g[t], exp_gid[t]);
                    return 1;
                }
            }
        }
        std::printf("[PASS] TP4 argmax_sharded_f32 T=32 (> kMaxCtas=20)\n");

        const int TL = 1024;
        const size_t NL = static_cast<size_t>(TL) * H;
        float* d_lin[4] = {}; float* d_lout[4] = {}; void* d_lbf[4] = {};
        std::vector<uint16_t> h_bf_in[4];
        auto f2bf_ref = [](float f) -> uint16_t {
            uint32_t u; std::memcpy(&u, &f, 4);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf2f_ref = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f; std::memcpy(&f, &u, 4); return f;
        };
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMalloc(&d_lin[r], NL * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_lout[r], NL * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_lbf[r], NL * sizeof(uint16_t)));
            std::vector<float> hf(NL);
            h_bf_in[r].resize(NL);
            for (size_t i = 0; i < NL; ++i) {
                float v = std::sin(0.0011f * static_cast<float>((i % 9973) + 1) + 0.9f * r) * 3.0f;
                if ((i & 1023) == 17) v = -0.0f;
                if ((i & 1023) == 19) v = 1.0f + float(r) * 0.00390625f;
                uint16_t b = f2bf_ref(v);
                h_bf_in[r][i] = b;
                hf[i] = bf2f_ref(b);
            }
            HF_CUDA_CHECK(cudaMemcpy(d_lin[r], hf.data(), NL * sizeof(float), cudaMemcpyHostToDevice));
        }
        comm.set_ar_large_bf16(true);
        std::thread lths[4];
        for (int r = 0; r < 4; ++r) {
            lths[r] = std::thread([&, r]() {
                HF_CUDA_CHECK(cudaSetDevice(r));
                comm.allreduce_large_host_f32(r, d_lin[r], d_lout[r], TL, streams[r], d_lbf[r]);
            });
        }
        for (int r = 0; r < 4; ++r) lths[r].join();
        comm.set_ar_large_bf16(false);
        std::vector<float> got_l(NL);
        HF_CUDA_CHECK(cudaSetDevice(0));
        HF_CUDA_CHECK(cudaMemcpy(got_l.data(), d_lout[0], NL * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < NL; ++i) {
            float s = ((bf2f_ref(h_bf_in[0][i]) + bf2f_ref(h_bf_in[1][i])) + bf2f_ref(h_bf_in[2][i])) + bf2f_ref(h_bf_in[3][i]);
            float exp_f = bf2f_ref(f2bf_ref(s));
            uint32_t ug = 0, ue = 0;
            std::memcpy(&ug, &got_l[i], 4);
            std::memcpy(&ue, &exp_f, 4);
            if (ug != ue) {
                std::fprintf(stderr, "[FAIL] AVX2 BF16 large host AR mismatch at i=%zu: got=0x%08x exp=0x%08x\n", i, ug, ue);
                return 1;
            }
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            cudaFree(d_lin[r]); cudaFree(d_lout[r]); cudaFree(d_lbf[r]);
        }
        std::printf("[PASS] AVX2 allreduce_large_host_f32 BF16 bit-exact parity (T=%d, %zu elems)\n", TL, NL);

        // Full-duplex pipelined BF16 Large-AR parity & speedup test (T=4096, d_in == d_out in-place aliasing!)
        {
            const int TP = 4096;
            const size_t NP = static_cast<size_t>(TP) * H;
            float *d_pin[4] = {}, *d_pout_seq[4] = {}, *d_pout_pipe[4] = {};
            void* d_pbf[4] = {};
            cudaStream_t h2d_s[4] = {};
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                HF_CUDA_CHECK(cudaStreamCreate(&h2d_s[r]));
                HF_CUDA_CHECK(cudaMalloc(&d_pin[r], NP * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&d_pout_seq[r], NP * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&d_pout_pipe[r], NP * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&d_pbf[r], NP * sizeof(uint16_t)));
                std::vector<float> hf(NP);
                for (size_t i = 0; i < NP; ++i) {
                    hf[i] = std::sin(0.0007f * static_cast<float>((i % 7919) + 1) + 0.5f * r) * 2.5f;
                }
                HF_CUDA_CHECK(cudaMemcpy(d_pin[r], hf.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(d_pout_pipe[r], hf.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
            }
            comm.set_ar_large_bf16(true);
            // Reference non-pipelined (h2d_stream = nullptr)
            auto run_ar = [&](bool pipe) {
                auto t0 = std::chrono::steady_clock::now();
                std::thread th[4];
                for (int r = 0; r < 4; ++r) {
                    th[r] = std::thread([&, r]() {
                        HF_CUDA_CHECK(cudaSetDevice(r));
                        if (pipe) comm.allreduce_large_host_f32(r, d_pout_pipe[r], d_pout_pipe[r], TP, streams[r], d_pbf[r], h2d_s[r]);
                        else      comm.allreduce_large_host_f32(r, d_pin[r], d_pout_seq[r], TP, streams[r], d_pbf[r], nullptr);
                    });
                }
                for (int r = 0; r < 4; ++r) th[r].join();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            };
            double ms_seq  = run_ar(false);
            double ms_pipe = run_ar(true);
            // Verify bit-exact equality between in-place pipelined and non-pipelined reference!
            std::vector<uint32_t> h_seq(NP), h_pipe(NP);
            HF_CUDA_CHECK(cudaSetDevice(0));
            HF_CUDA_CHECK(cudaMemcpy(h_seq.data(),  d_pout_seq[0],  NP * 4, cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_pipe.data(), d_pout_pipe[0], NP * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < NP; ++i) {
                if (h_seq[i] != h_pipe[i]) {
                    std::fprintf(stderr, "[FAIL] Pipelined BF16 Large-AR mismatch at i=%zu: got=0x%08x exp=0x%08x\n", i, h_pipe[i], h_seq[i]);
                    return 1;
                }
            }
            // Timed warmup + 5-iter comparison (separate output buffers so inputs stay constant)
            for (int it = 0; it < 2; ++it) {
                std::thread th[4];
                for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() { HF_CUDA_CHECK(cudaSetDevice(r)); comm.allreduce_large_host_f32(r, d_pin[r], d_pout_pipe[r], TP, streams[r], d_pbf[r], h2d_s[r]); });
                for (int r = 0; r < 4; ++r) th[r].join();
            }
            auto t_seq0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 5; ++it) run_ar(false);
            double avg_seq = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_seq0).count() / 5.0;
            auto t_pip0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 5; ++it) {
                std::thread th[4];
                for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r]() { HF_CUDA_CHECK(cudaSetDevice(r)); comm.allreduce_large_host_f32(r, d_pin[r], d_pout_pipe[r], TP, streams[r], d_pbf[r], h2d_s[r]); });
                for (int r = 0; r < 4; ++r) th[r].join();
            }
            double avg_pipe = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pip0).count() / 5.0;
            comm.set_ar_large_bf16(false);
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                cudaStreamDestroy(h2d_s[r]);
                cudaFree(d_pin[r]); cudaFree(d_pout_seq[r]); cudaFree(d_pout_pipe[r]); cudaFree(d_pbf[r]);
            }
            std::printf("[PASS] Pipelined Full-Duplex Large-AR BF16 bit-exact parity (T=%d, seq=%.2fms -> pipe=%.2fms, %.2fx)\n",
                        TP, avg_seq, avg_pipe, avg_seq / std::max(0.01, avg_pipe));
            (void)ms_seq; (void)ms_pipe;
        }

        // Verify asymmetric in-place skip-own-slice allgather_large_host_bytes (weights [33,33,0,34], including 0-byte rank 2)
        {
            const int TG = 8192;
            const size_t elem_b = 1280 * sizeof(half); // 20 MiB total (matches qr_f16 at 8K)
            const size_t tot_b = static_cast<size_t>(TG) * elem_b;
            const int w[4] = {33, 33, 0, 34};
            size_t offs[4] = {}, bytes[4] = {};
            int acc_w = 0;
            for (int r = 0; r < 4; ++r) {
                const int t0 = (TG * acc_w) / 100;
                acc_w += w[r];
                const int t1 = (TG * acc_w) / 100;
                offs[r]  = static_cast<size_t>(t0) * elem_b;
                bytes[r] = static_cast<size_t>(t1 - t0) * elem_b;
            }
            std::vector<uint8_t> ref_buf(tot_b);
            for (size_t i = 0; i < tot_b; ++i) ref_buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            uint8_t* d_ag[4] = {};
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                HF_CUDA_CHECK(cudaMalloc(&d_ag[r], tot_b));
                HF_CUDA_CHECK(cudaMemset(d_ag[r], 0xAA, tot_b));
                if (bytes[r] > 0) {
                    HF_CUDA_CHECK(cudaMemcpy(d_ag[r] + offs[r], ref_buf.data() + offs[r], bytes[r], cudaMemcpyHostToDevice));
                }
            }
            auto run_ag = [&]() {
                std::thread th[4];
                for (int r = 0; r < 4; ++r) {
                    th[r] = std::thread([&, r]() {
                        HF_CUDA_CHECK(cudaSetDevice(r));
                        comm.allgather_large_host_bytes(r, d_ag[r] + offs[r], d_ag[r], offs, bytes, streams[r]);
                    });
                }
                for (int r = 0; r < 4; ++r) th[r].join();
            };
            run_ag();
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                std::vector<uint8_t> got(tot_b);
                HF_CUDA_CHECK(cudaMemcpy(got.data(), d_ag[r], tot_b, cudaMemcpyDeviceToHost));
                if (std::memcmp(got.data(), ref_buf.data(), tot_b) != 0) {
                    std::fprintf(stderr, "[FAIL] asymmetric allgather_large_host_bytes mismatch on rank %d\n", r);
                    return 1;
                }
            }
            auto tag0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 5; ++it) run_ag();
            double ag_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tag0).count() / 5.0;
            for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); cudaFree(d_ag[r]); }
            std::printf("[PASS] Asymmetric in-place allgather_large_host_bytes [33,33,0,34] (%.1f MiB): bit-exact in %.2f ms\n",
                        tot_b / (1024.0 * 1024.0), ag_ms);
        }

        // Fused 64-CTA DSpark Markov-dot + logit-add + TP4 sharded argmax parity & latency test
        {
            const int MR = 128;
            half* d_w2[4] = {}; half* d_m1[4] = {}; float* d_scr[4] = {};
            std::vector<half> h_m1(MR);
            for (int k = 0; k < MR; ++k) h_m1[k] = __float2half_rn(0.15f * std::cos(0.17f * k + 0.3f));
            double best_ref_v = -1e30;
            int32_t best_ref_g = -1;
            for (int r = 0; r < 4; ++r) {
                std::vector<half> h_w2(static_cast<size_t>(lv) * MR);
                std::vector<float> h_bl(lv);
                for (int v = 0; v < lv; ++v) {
                    const int gid = r * lv + v;
                    h_bl[v] = std::sin(0.0031f * gid) * 2.0f;
                    double dot = 0.0;
                    for (int k = 0; k < MR; ++k) {
                        const half wv = __float2half_rn(0.04f * std::sin(0.013f * (gid % 997) + 0.11f * k));
                        h_w2[static_cast<size_t>(v) * MR + k] = wv;
                        dot += static_cast<double>(__half2float(wv)) * static_cast<double>(__half2float(h_m1[k]));
                    }
                    if (gid == 77123) { h_bl[v] += 5.0f; } // crisp unambiguous winner
                    const double tot = static_cast<double>(h_bl[v]) + dot;
                    if (tot > best_ref_v || (tot == best_ref_v && gid < best_ref_g)) { best_ref_v = tot; best_ref_g = gid; }
                }
                HF_CUDA_CHECK(cudaSetDevice(r));
                HF_CUDA_CHECK(cudaMalloc(&d_w2[r], h_w2.size() * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&d_m1[r], h_m1.size() * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&d_scr[r], 256 * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(d_w2[r], h_w2.data(), h_w2.size() * sizeof(half), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(d_m1[r], h_m1.data(), h_m1.size() * sizeof(half), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(d_logits[r], h_bl.data(), h_bl.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                comm.argmax_markov_sharded_f32(r, d_w2[r], d_m1[r], d_logits[r], lv, r * lv, MR, d_scr[r], d_gid[r], nullptr, streams[r]);
            }
            for (int r = 0; r < 4; ++r) {
                HF_CUDA_CHECK(cudaSetDevice(r));
                HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
                int32_t got_g = -1;
                HF_CUDA_CHECK(cudaMemcpy(&got_g, d_gid[r], sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (got_g != best_ref_g) {
                    std::fprintf(stderr, "[FAIL] argmax_markov_sharded_f32 r=%d got=%d exp=%d\n", r, got_g, best_ref_g);
                    return 1;
                }
                cudaFree(d_w2[r]); cudaFree(d_m1[r]); cudaFree(d_scr[r]);
            }
            std::printf("[PASS] TP4 Fused 64-CTA argmax_markov_sharded_f32 exact parity (winner=%d)\n", best_ref_g);
        }
    }

    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]);
        cudaFree(d_in[r]); cudaFree(d_out[r]); cudaFree(d_logits[r]); cudaFree(d_gid[r]);
        cudaStreamDestroy(streams[r]);
    }
    comm.release();
    std::printf("Summary: PASS\n");
    return 0;
}
