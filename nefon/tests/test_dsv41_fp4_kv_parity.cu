#include <cuda_fp8.h>
#include "dsv41_kernels.cuh"
#include "hyperfold_config.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::dsv41;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; std::printf("[PASS] %s\n", msg); }
    else    { ++g_fail; std::printf("[FAIL] %s\n", msg); }
}

static float host_fp4_decode(uint8_t nib) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 15u];
}

int main() {
    HF_CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&s));

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.5f);

    // 1. FP4_E8M0 & FP4_E4M3 bit-exact roundtrip
    {
        const int N = 512, D = 512;
        std::vector<float> hx(N * D);
        for (float& v : hx) v = nd(rng);
        float *dx_ref = nullptr, *dx_pak = nullptr;
        uint8_t *dc = nullptr, *ds = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dx_ref, hx.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dx_pak, hx.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dc, N * (D / 2)));
        HF_CUDA_CHECK(cudaMalloc(&ds, N * (D / 16)));
        HF_CUDA_CHECK(cudaMemcpy(dx_ref, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dx_pak, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

        launch_dsv41_finish_pos(dx_ref, nullptr, 0.0f, N, D, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E4M3, nullptr, s);
        launch_dsv41_finish_pos(dx_pak, nullptr, 0.0f, N, D, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E4M3, nullptr, s, dc, ds);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<float> hr(N * D), hp(N * D);
        std::vector<uint8_t> hc(N * (D / 2)), hs(N * (D / 16));
        HF_CUDA_CHECK(cudaMemcpy(hr.data(), dx_ref, hx.size() * 4, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hp.data(), dx_pak, hx.size() * 4, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hc.data(), dc, hc.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hs.data(), ds, hs.size(), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < D / 2; ++b) {
                uint8_t pk = hc[n * (D / 2) + b];
                __nv_fp8_e4m3 qs; qs.__x = hs[n * (D / 16) + (b >> 3)];
                float sc = static_cast<float>(qs);
                float v0 = host_fp4_decode(pk & 0xF) * sc;
                float v1 = host_fp4_decode(pk >> 4) * sc;
                max_diff = std::max(max_diff, std::fabs(v0 - hr[n * D + 2 * b]));
                max_diff = std::max(max_diff, std::fabs(v1 - hr[n * D + 2 * b + 1]));
                max_diff = std::max(max_diff, std::fabs(hp[n * D + 2 * b] - hr[n * D + 2 * b]));
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "FP4_E4M3 packed bit-exact roundtrip (max_diff=%.2e)", max_diff);
        check(max_diff == 0.0f, msg);
        cudaFree(dx_ref); cudaFree(dx_pak); cudaFree(dc); cudaFree(ds);
    }

    // 2. FP4_E8M0 dp4a indexer score vs exact CPU FP32 reference
    {
        const int tb = 4, nh = 32, hd = 128, clen = 1024, cand_blk = 8;
        const int nb = (clen + cand_blk - 1) / cand_blk;
        const int cstride = (((nb + 31) >> 5) * 4 + 31) & ~31;
        std::vector<float> hq(tb * nh * hd), hk(clen * hd), hw(tb * nh);
        for (float& v : hq) v = nd(rng);
        for (float& v : hk) v = nd(rng);
        for (float& v : hw) v = nd(rng) * 0.5f;
        std::vector<uint8_t> hcand(tb * cstride, 0);
        for (int t = 0; t < tb; ++t) {
            uint32_t* cw = reinterpret_cast<uint32_t*>(hcand.data() + t * cstride);
            for (int b = 0; b < nb; ++b) {
                if ((b * 7 + t) % 3 != 0) cw[b >> 5] |= (1u << (b & 31));
            }
        }

        float *dq = nullptr, *dk = nullptr, *dw = nullptr, *dsc = nullptr;
        uint8_t *dqc = nullptr, *dqs = nullptr, *dkc = nullptr, *dks = nullptr, *dcand = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dk, hk.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dsc, tb * clen * 4));
        HF_CUDA_CHECK(cudaMalloc(&dqc, tb * nh * 64));
        HF_CUDA_CHECK(cudaMalloc(&dqs, tb * nh * 4));
        HF_CUDA_CHECK(cudaMalloc(&dkc, clen * 64));
        HF_CUDA_CHECK(cudaMalloc(&dks, clen * 4));
        HF_CUDA_CHECK(cudaMalloc(&dcand, hcand.size()));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dcand, hcand.data(), hcand.size(), cudaMemcpyHostToDevice));

        launch_dsv41_finish_pos(dq, nullptr, 0.0f, tb * nh, hd, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E8M0, nullptr, s, dqc, dqs);
        launch_dsv41_finish_pos(dk, nullptr, 0.0f, clen, hd, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E8M0, nullptr, s, dkc, dks);

        const float w_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt(32.0f));
        launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, dcand, cstride, cand_blk,
                                           0, tb, clen, clen - 4, 1, nh, hd, w_scale, dsc, s);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<float> hq_q(hq.size()), hk_q(hk.size()), got(tb * clen);
        HF_CUDA_CHECK(cudaMemcpy(hq_q.data(), dq, hq.size() * 4, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hk_q.data(), dk, hk.size() * 4, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(got.data(), dsc, got.size() * 4, cudaMemcpyDeviceToHost));

        float max_diff = 0.0f, max_rel = 0.0f;
        for (int t = 0; t < tb; ++t) {
            int q_len = (clen - 4) + t + 1;
            const uint32_t* cw = reinterpret_cast<const uint32_t*>(hcand.data() + t * cstride);
            for (int k = 0; k < clen; ++k) {
                float ref = -1e30f;
                int blk = k / cand_blk;
                if (k < q_len && ((cw[blk >> 5] >> (blk & 31)) & 1u)) {
                    double acc = 0.0;
                    for (int h = 0; h < nh; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            dot += static_cast<double>(hq_q[(t * nh + h) * hd + d]) *
                                   static_cast<double>(hk_q[k * hd + d]);
                        }
                        acc += std::max(dot, 0.0) * static_cast<double>(hw[t * nh + h] * w_scale);
                    }
                    ref = static_cast<float>(acc);
                }
                float df = std::fabs(got[t * clen + k] - ref);
                if (ref > -1e20f) {
                    max_diff = std::max(max_diff, df);
                    max_rel = std::max(max_rel, df / std::max(1.0f, std::fabs(ref)));
                } else {
                    max_diff = std::max(max_diff, (got[t * clen + k] < -1e29f) ? 0.0f : 1.0f);
                }
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "FP4_E8M0 dp4a indexer score vs FP64 ref (max_diff=%.2e, rel=%.2e)", max_diff, max_rel);
        check(max_rel < 1e-5f, msg);
        cudaFree(dq); cudaFree(dk); cudaFree(dw); cudaFree(dsc);
        cudaFree(dqc); cudaFree(dqs); cudaFree(dkc); cudaFree(dks); cudaFree(dcand);
    }

    // 3. Sparse attention FP4_E4M3 packed vs FP32 (scalar, split-k, WMMA H=8, H=16, H=24 & H=64)
    for (int mode = 0; mode < 6; ++mode) {
        const int T = (mode < 2) ? 4 : 20;
        const int H_arr[6] = {64, 64, 8, 16, 24, 64};
        const int H = H_arr[mode];
        const int D = 512, win = 128, n_ckv = 600, topk_cnt = 128;
        std::vector<float> hq(T * H * D), hkw(win * D), hckv(n_ckv * D), hsink(H);
        for (float& v : hq) v = nd(rng) * 0.2f;
        for (float& v : hkw) v = nd(rng) * 0.2f;
        for (float& v : hckv) v = nd(rng) * 0.2f;
        for (float& v : hsink) v = nd(rng) * 0.1f;
        std::vector<int32_t> htk(T * topk_cnt);
        for (int i = 0; i < T * topk_cnt; ++i) htk[i] = (i * 13) % n_ckv;

        float *dq, *dkw, *dckv, *dsink, *do_ref, *do_fp4, *dscr = nullptr;
        uint8_t *dcc, *dcs;
        int32_t *dtk;
        HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dkw, hkw.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dckv, hckv.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dsink, hsink.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&do_ref, hq.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&do_fp4, hq.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dcc, n_ckv * kDsv41CkvCodeBytes));
        HF_CUDA_CHECK(cudaMalloc(&dcs, n_ckv * kDsv41CkvScaleBytes));
        HF_CUDA_CHECK(cudaMalloc(&dtk, htk.size() * 4));
        if (mode == 1) HF_CUDA_CHECK(cudaMalloc(&dscr, 64ULL << 20));
        HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dkw, hkw.data(), hkw.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dckv, hckv.data(), hckv.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dsink, hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dtk, htk.data(), htk.size() * 4, cudaMemcpyHostToDevice));

        launch_dsv41_finish_pos(dckv, nullptr, 0.0f, n_ckv, D, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E4M3, nullptr, s, dcc, dcs);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        launch_dsv41_sparse_attn_fast(dq, dkw, dckv, dsink, dtk, topk_cnt, T, H, D, 200, 0, win,
                                      sc, do_ref, true, -1, dscr, nullptr, 0, s);
        launch_dsv41_sparse_attn_fast(dq, dkw, nullptr, dsink, dtk, topk_cnt, T, H, D, 200, 0, win,
                                      sc, do_fp4, true, -1, dscr, nullptr, 0, s, nullptr, 0, dcc, dcs);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<float> orf(hq.size()), ofp(hq.size());
        HF_CUDA_CHECK(cudaMemcpy(orf.data(), do_ref, hq.size() * 4, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(ofp.data(), do_fp4, hq.size() * 4, cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (size_t i = 0; i < orf.size(); ++i) md = std::max(md, std::fabs(orf[i] - ofp[i]));
        const char* names[6] = {"scalar", "splitk", "wmma-H8", "wmma-H16", "wmma-H24", "wmma-H64"};
        char msg[128];
        std::snprintf(msg, sizeof(msg), "SparseAttn %s FP4 vs FP32 bit-exact (max_diff=%.2e)", names[mode], md);
        check(md == 0.0f, msg);
        if (mode == 2 || mode == 4) {
            // Also verify non-16-aligned WMMA (H=8, H=24) against scalar FP32 reference!
            setenv("NEFON_DSV41_NO_WMMA", "1", 1);
            launch_dsv41_sparse_attn_fast(dq, dkw, dckv, dsink, dtk, topk_cnt, T, H, D, 200, 0, win,
                                          sc, do_fp4, true, -1, nullptr, nullptr, 0, s);
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            unsetenv("NEFON_DSV41_NO_WMMA");
            std::vector<float> osc(hq.size());
            HF_CUDA_CHECK(cudaMemcpy(osc.data(), do_fp4, hq.size() * 4, cudaMemcpyDeviceToHost));
            float mds = 0.0f;
            for (size_t i = 0; i < orf.size(); ++i) mds = std::max(mds, std::fabs(orf[i] - osc[i]));
            std::snprintf(msg, sizeof(msg), "SparseAttn %s WMMA vs scalar FP32 parity (max_diff=%.2e)", names[mode], mds);
            check(mds < 5e-4f, msg);
        }
        cudaFree(dq); cudaFree(dkw); cudaFree(dckv); cudaFree(dsink);
        cudaFree(do_ref); cudaFree(do_fp4); cudaFree(dcc); cudaFree(dcs); cudaFree(dtk);
        if (dscr) cudaFree(dscr);
    }

    // 4. Quick 500K packed FP4 indexer latency bench (T=1 and T=6)
    {
        // 3b. Bit-exact parity between T-tiled (T_TILE=4/8) and untiled scorer (with and without cand_mask)
        {
            const int clen_p = 4096, nh_p = 32, Tmax_p = 12, cs_p = 64;
            uint8_t *dqc, *dqs, *dkc, *dks, *dcm;
            float *dw, *dsc_ref, *dsc_t8, *dsc_t4;
            HF_CUDA_CHECK(cudaMalloc(&dqc, Tmax_p * nh_p * 64));
            HF_CUDA_CHECK(cudaMalloc(&dqs, Tmax_p * nh_p * 4));
            HF_CUDA_CHECK(cudaMalloc(&dkc, clen_p * 64));
            HF_CUDA_CHECK(cudaMalloc(&dks, clen_p * 4));
            HF_CUDA_CHECK(cudaMalloc(&dcm, Tmax_p * cs_p));
            HF_CUDA_CHECK(cudaMalloc(&dw, Tmax_p * nh_p * 4));
            HF_CUDA_CHECK(cudaMalloc(&dsc_ref, Tmax_p * clen_p * 4));
            HF_CUDA_CHECK(cudaMalloc(&dsc_t8, Tmax_p * clen_p * 4));
            HF_CUDA_CHECK(cudaMalloc(&dsc_t4, Tmax_p * clen_p * 4));
            std::mt19937 rng_p(42);
            std::vector<uint8_t> hqc(Tmax_p * nh_p * 64), hqs(Tmax_p * nh_p * 4), hkc(clen_p * 64), hks(clen_p * 4), hcm(Tmax_p * cs_p);
            std::vector<float> hw(Tmax_p * nh_p);
            for (auto& v : hqc) v = static_cast<uint8_t>(rng_p() & 0xFFu);
            for (auto& v : hqs) v = static_cast<uint8_t>(120 + (rng_p() % 15));
            for (auto& v : hkc) v = static_cast<uint8_t>(rng_p() & 0xFFu);
            for (auto& v : hks) v = static_cast<uint8_t>(120 + (rng_p() % 15));
            for (auto& v : hcm) v = static_cast<uint8_t>(rng_p() & 0xFFu);
            for (auto& v : hw)  v = (static_cast<int>(rng_p() % 200) - 100) * 0.01f;
            HF_CUDA_CHECK(cudaMemcpy(dqc, hqc.data(), hqc.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dqs, hqs.data(), hqs.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dkc, hkc.data(), hkc.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dks, hks.data(), hks.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dcm, hcm.data(), hcm.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            for (int use_c : {0, 1}) {
                for (int T : {1, 3, 4, 6, 8, 12}) {
                    const uint8_t* cm = use_c ? dcm : nullptr;
                    setenv("NEFON_DSV41_INDEXER_NO_TILE", "1", 1);
                    unsetenv("NEFON_DSV41_INDEXER_TILE4");
                    launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, cm, cs_p, 8, 0, T, clen_p, clen_p - 6, 1, nh_p, 128, 0.015f, dsc_ref, s);
                    unsetenv("NEFON_DSV41_INDEXER_NO_TILE");
                    launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, cm, cs_p, 8, 0, T, clen_p, clen_p - 6, 1, nh_p, 128, 0.015f, dsc_t8, s);
                    setenv("NEFON_DSV41_INDEXER_TILE4", "1", 1);
                    launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, cm, cs_p, 8, 0, T, clen_p, clen_p - 6, 1, nh_p, 128, 0.015f, dsc_t4, s);
                    unsetenv("NEFON_DSV41_INDEXER_TILE4");
                    HF_CUDA_CHECK(cudaStreamSynchronize(s));
                    std::vector<float> hr(T * clen_p), h8(T * clen_p), h4(T * clen_p);
                    HF_CUDA_CHECK(cudaMemcpy(hr.data(), dsc_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(h8.data(), dsc_t8, h8.size() * 4, cudaMemcpyDeviceToHost));
                    HF_CUDA_CHECK(cudaMemcpy(h4.data(), dsc_t4, h4.size() * 4, cudaMemcpyDeviceToHost));
                    float md = 0.0f;
                    for (size_t i = 0; i < hr.size(); ++i) md = std::max(md, std::max(std::fabs(hr[i] - h8[i]), std::fabs(hr[i] - h4[i])));
                    char msg[128];
                    std::snprintf(msg, sizeof(msg), "FP4 indexer tiled T=%d cand=%d bit-exact (max_diff=%.2e)", T, use_c, md);
                    check(md == 0.0f, msg);
                }
            }
            cudaFree(dqc); cudaFree(dqs); cudaFree(dkc); cudaFree(dks); cudaFree(dcm);
            cudaFree(dw); cudaFree(dsc_ref); cudaFree(dsc_t8); cudaFree(dsc_t4);
        }

        const int clen = 500000, nh = 32;
        uint8_t *dqc, *dqs, *dkc, *dks;
        float *dw, *dsc;
        HF_CUDA_CHECK(cudaMalloc(&dqc, 8 * nh * 64));
        HF_CUDA_CHECK(cudaMalloc(&dqs, 8 * nh * 4));
        HF_CUDA_CHECK(cudaMalloc(&dkc, clen * 64));
        HF_CUDA_CHECK(cudaMalloc(&dks, clen * 4));
        HF_CUDA_CHECK(cudaMalloc(&dw, 8 * nh * 4));
        HF_CUDA_CHECK(cudaMalloc(&dsc, 8 * clen * 4));
        cudaMemset(dqc, 0x25, 8 * nh * 64);
        cudaMemset(dqs, 127, 8 * nh * 4);
        cudaMemset(dkc, 0x31, clen * 64);
        cudaMemset(dks, 127, clen * 4);
        cudaMemset(dw, 0x3c, 8 * nh * 4);
        for (int T : {1, 4, 6, 8}) {
            launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, nullptr, 0, 8,
                                               0, T, clen, clen - 1, 1, nh, 128, 0.015f, dsc, s);
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, s);
            for (int r = 0; r < 10; ++r) {
                launch_dsv41_indexer_score_fp4_raw(dqc, dqs, dw, dkc, dks, nullptr, 0, 8,
                                                   0, T, clen, clen - 1, 1, nh, 128, 0.015f, dsc, s);
            }
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("[BENCH] 500K FP4_E8M0 dp4a indexer score T=%d: %.3f ms/call (34 MB read)\n", T, ms / 10.0f);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(dqc); cudaFree(dqs); cudaFree(dkc); cudaFree(dks); cudaFree(dw); cudaFree(dsc);
    }

    cudaStreamDestroy(s);
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
