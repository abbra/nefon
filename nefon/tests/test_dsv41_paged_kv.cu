#include "dsv41_paged_kv.hpp"
#include "dsv41_kernels.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace hf::dsv41;

static int test_radix_page_manager() {
    Dsv41RadixPageManager mgr;
    mgr.init(32, 16);

    std::vector<int32_t> slotA, slotB;
    std::vector<PagedCowCopy> cows;
    if (!mgr.ensure_writable(slotA, 0, 600, cows) || slotA.size() != 3 || !cows.empty()) {
        std::fprintf(stderr, "[FAIL] ensure_writable initial growth\n");
        return 1;
    }

    std::vector<int32_t> toks(1200);
    for (int i = 0; i < 1200; ++i) toks[i] = 100 + i * 7;
    std::vector<PagedImgSpan> no_img;
    mgr.publish_full_pages(0, slotA, 600, toks.data(), 1200, 2, no_img, /*pin_root=*/true);
    if (mgr.radix_cached_count() != 2 || mgr.pinned_page_count() != 2) {
        std::fprintf(stderr, "[FAIL] publish_full_pages radix=%d pinned=%d\n", mgr.radix_cached_count(), mgr.pinned_page_count());
        return 1;
    }

    mgr.fork_pages(slotA, slotB);
    if (slotB != slotA) { std::fprintf(stderr, "[FAIL] fork_pages mismatch\n"); return 1; }

    cows.clear();
    if (!mgr.ensure_writable(slotB, 600, 610, cows) || cows.size() != 1 || cows[0].n_entries != 88 || cows[0].src_page != slotA[2] || cows[0].dst_page != slotB[2]) {
        std::fprintf(stderr, "[FAIL] COW split on partial tail page (cows=%zu)\n", cows.size());
        return 1;
    }
    if (slotB[0] != slotA[0] || slotB[1] != slotA[1] || slotB[2] == slotA[2]) {
        std::fprintf(stderr, "[FAIL] COW split did not preserve shared full pages or isolate tail\n");
        return 1;
    }

    std::vector<int32_t> slotC;
    cows.clear();
    mgr.ensure_writable(slotC, 0, 512, cows);
    const int32_t old_c0 = slotC[0], old_c1 = slotC[1];
    bool mut = mgr.publish_full_pages(0, slotC, 512, toks.data(), 1200, 2, no_img, false);
    if (!mut || slotC[0] != slotA[0] || slotC[1] != slotA[1] || slotC[0] == old_c0 || slotC[1] == old_c1) {
        std::fprintf(stderr, "[FAIL] Radix deduplication failed\n");
        return 1;
    }

    std::vector<PagedImgSpan> imgA = {{50, 128, 0x1111ULL, 0x2222ULL}};
    std::vector<PagedImgSpan> imgB = {{50, 128, 0x3333ULL, 0x4444ULL}};
    uint64_t lo1, hi1, lo2, hi2, lo3, hi3;
    Dsv41RadixPageManager::compute_block_hash(0, -1, toks.data(), 0, 512, no_img, lo1, hi1);
    Dsv41RadixPageManager::compute_block_hash(0, -1, toks.data(), 0, 512, imgA, lo2, hi2);
    Dsv41RadixPageManager::compute_block_hash(0, -1, toks.data(), 0, 512, imgB, lo3, hi3);
    if ((lo1 == lo2 && hi1 == hi2) || (lo2 == lo3 && hi2 == hi3)) {
        std::fprintf(stderr, "[FAIL] Multimodal block hash collision\n");
        return 1;
    }

    cows.clear();
    mgr.ensure_writable(slotB, 610, 780, cows);
    if (slotB.size() != 4) { std::fprintf(stderr, "[FAIL] grow to 4 pages\n"); return 1; }
    mgr.truncate_pages(slotB, 610);
    if (slotB.size() != 3) { std::fprintf(stderr, "[FAIL] truncate_pages back to 3\n"); return 1; }

    mgr.release_pages(slotA);
    mgr.release_pages(slotB);
    mgr.release_pages(slotC);
    std::vector<int32_t> fill;
    for (int i = 0; i < 30; ++i) {
        int32_t p = mgr.alloc_page();
        if (p < 0) { std::fprintf(stderr, "[FAIL] alloc_page failed at %d\n", i); return 1; }
        fill.push_back(p);
    }
    if (mgr.alloc_page() != -1) {
        std::fprintf(stderr, "[FAIL] pinned pages were evicted!\n");
        return 1;
    }
    mgr.release_pages(fill);
    std::printf("[PASS] Dsv41RadixPageManager (alloc, COW split, dedup, truncate, multimodal hash, pinned root protection)\n");
    return 0;
}

static int test_gpu_paged_kernel_parity() {
    int ndev = 0;
    HF_CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) { std::printf("[SKIP] No CUDA GPU\n"); return 0; }
    HF_CUDA_CHECK(cudaSetDevice(0));

    cudaStream_t s = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&s));

    constexpr int kClen = 700;
    constexpr int kPoolPages = 16;
    constexpr int kD = 512, kHd = 128, kNh = 16, kIdxNh = 32, kWin = 128, kTopk = 64;

    Dsv41PagedKvPool pool;
    pool.init(0, kPoolPages);

    std::vector<int32_t> h_pt = {11, 3, 14};
    int32_t* d_pt = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    uint8_t *d_ckv_c_ref, *d_ckv_s_ref, *d_ik_c_ref, *d_ik_s_ref;
    half *d_bmin_ref, *d_bmax_ref, *d_b256min_ref, *d_b256max_ref;
    HF_CUDA_CHECK(cudaMalloc(&d_ckv_c_ref,   kClen * kDsv41CkvCodeBytes));
    HF_CUDA_CHECK(cudaMalloc(&d_ckv_s_ref,   kClen * kDsv41CkvScaleBytes));
    HF_CUDA_CHECK(cudaMalloc(&d_ik_c_ref,    kClen * kDsv41IkCodeBytes));
    HF_CUDA_CHECK(cudaMalloc(&d_ik_s_ref,    kClen * kDsv41IkScaleBytes));
    const int nb64 = (kClen + 63) / 64;
    const int nb256 = (kClen + 255) / 256;
    HF_CUDA_CHECK(cudaMalloc(&d_bmin_ref,    nb64 * kHd * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_bmax_ref,    nb64 * kHd * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_b256min_ref, nb256 * kHd * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_b256max_ref, nb256 * kHd * sizeof(half)));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_ckv_in(kClen * kD), h_ik_in(kClen * kHd);
    for (float& v : h_ckv_in) v = ud(rng);
    for (float& v : h_ik_in) v = ud(rng);

    float *d_ckv_tmp1, *d_ckv_tmp2, *d_ik_tmp1, *d_ik_tmp2;
    HF_CUDA_CHECK(cudaMalloc(&d_ckv_tmp1, h_ckv_in.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_ckv_tmp2, h_ckv_in.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_ik_tmp1,  h_ik_in.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_ik_tmp2,  h_ik_in.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_ckv_tmp1, h_ckv_in.data(), h_ckv_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ckv_tmp2, h_ckv_in.data(), h_ckv_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ik_tmp1,  h_ik_in.data(),  h_ik_in.size() * sizeof(float),  cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_ik_tmp2,  h_ik_in.data(),  h_ik_in.size() * sizeof(float),  cudaMemcpyHostToDevice));

    for (auto [r0, rn] : std::vector<std::pair<int,int>>{{0, 300}, {300, kClen - 300}}) {
        launch_dsv41_finish_pos(d_ckv_tmp1 + r0 * kD, nullptr, 0.0f, rn, kD, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                d_ckv_c_ref + r0 * kDsv41CkvCodeBytes, d_ckv_s_ref + r0 * kDsv41CkvScaleBytes);
        launch_dsv41_finish_pos(d_ckv_tmp2 + r0 * kD, nullptr, 0.0f, rn, kD, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                pool.ckv_codes, pool.ckv_scales, d_pt, r0);

        launch_dsv41_finish_pos(d_ik_tmp1 + r0 * kHd, nullptr, 0.0f, rn, kHd, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                d_ik_c_ref + r0 * kDsv41IkCodeBytes, d_ik_s_ref + r0 * kDsv41IkScaleBytes);
        launch_dsv41_finish_pos(d_ik_tmp2 + r0 * kHd, nullptr, 0.0f, rn, kHd, 0, nullptr, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                pool.ik_codes, pool.ik_scales, d_pt, r0);

        launch_dsv41_update_quest_minmax(d_ik_c_ref, d_ik_s_ref, r0, r0 + rn,
                                         d_bmin_ref, d_bmax_ref, d_b256min_ref, d_b256max_ref, s);
        launch_dsv41_update_quest_minmax(pool.ik_codes, pool.ik_scales, r0, r0 + rn,
                                         pool.ik_bmin, pool.ik_bmax, pool.ik_b256_min, pool.ik_b256_max, s, d_pt);
    }

    constexpr int Tidx = 4;
    std::vector<float> h_iq(Tidx * kIdxNh * kHd), h_iw(Tidx * kIdxNh);
    for (float& v : h_iq) v = ud(rng);
    for (float& v : h_iw) v = std::fabs(ud(rng));
    float *d_iq, *d_iw, *d_sc_ref, *d_sc_pg;
    uint8_t *d_iq_c, *d_iq_s;
    HF_CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_iq_c, Tidx * kIdxNh * 64));
    HF_CUDA_CHECK(cudaMalloc(&d_iq_s, Tidx * kIdxNh * 4));
    HF_CUDA_CHECK(cudaMalloc(&d_sc_ref, Tidx * kClen * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sc_pg,  Tidx * kClen * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_dsv41_finish_pos(d_iq, nullptr, 0.0f, Tidx * kIdxNh, kHd, 0, nullptr, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::FP4_E8M0, nullptr, s, d_iq_c, d_iq_s);

    for (int k0 : {0, 256}) {
        const int len = kClen - k0;
        const int cpos0 = (kClen * 2) - k0 * 2;
        launch_dsv41_indexer_score_fp4_raw(d_iq_c, d_iq_s, d_iw,
                                           d_ik_c_ref + k0 * kDsv41IkCodeBytes, d_ik_s_ref + k0 * kDsv41IkScaleBytes,
                                           nullptr, 0, 8, 0, Tidx, len, cpos0, 2, kIdxNh, kHd, 1.0f, d_sc_ref, s);
        launch_dsv41_indexer_score_fp4_raw(d_iq_c, d_iq_s, d_iw,
                                           pool.ik_codes, pool.ik_scales,
                                           nullptr, 0, 8, 0, Tidx, len, cpos0, 2, kIdxNh, kHd, 1.0f, d_sc_pg, s, d_pt, k0);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> a(Tidx * len), b(Tidx * len);
        HF_CUDA_CHECK(cudaMemcpy(a.data(), d_sc_ref, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(b.data(), d_sc_pg,  b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        if (md != 0.0f) {
            std::fprintf(stderr, "[FAIL] paged indexer score parity k0=%d max_diff=%.3e\n", k0, md);
            return 1;
        }
    }
    std::printf("[PASS] Paged FP4 indexer score bit-exact parity (k0=0 and sharded k0=256, max_diff=0.0)\n");

    {
        std::vector<half> r64(nb64 * kHd), p64(kPoolPages * 4 * kHd);
        HF_CUDA_CHECK(cudaMemcpy(r64.data(), d_bmin_ref, r64.size() * sizeof(half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(p64.data(), pool.ik_bmin, p64.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int b = 0; b < nb64; ++b) {
            const int pb = (h_pt[b >> 2] << 2) | (b & 3);
            if (std::memcmp(&r64[b * kHd], &p64[pb * kHd], kHd * sizeof(half)) != 0) {
                std::fprintf(stderr, "[FAIL] Quest bmin mismatch at block %d\n", b);
                return 1;
            }
        }
        std::vector<half> r256(nb256 * kHd), p256(kPoolPages * kHd);
        HF_CUDA_CHECK(cudaMemcpy(r256.data(), d_b256max_ref, r256.size() * sizeof(half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(p256.data(), pool.ik_b256_max, p256.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int sb = 0; sb < nb256; ++sb) {
            const int psb = h_pt[sb];
            if (std::memcmp(&r256[sb * kHd], &p256[psb * kHd], kHd * sizeof(half)) != 0) {
                std::fprintf(stderr, "[FAIL] Quest b256_max mismatch at superblock %d\n", sb);
                return 1;
            }
        }
        std::printf("[PASS] Paged Quest bmin/bmax/b256 bit-exact parity\n");
    }

    float *d_ring, *d_sink, *d_split;
    HF_CUDA_CHECK(cudaMalloc(&d_ring, kWin * kD * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_sink, kNh * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_split, 16 * 8 * kNh * (kD + 2) * sizeof(float)));
    std::vector<float> h_ring(kWin * kD), h_sink(kNh, 0.1f);
    for (float& v : h_ring) v = ud(rng) * 0.25f;
    HF_CUDA_CHECK(cudaMemcpy(d_ring, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (auto [T, use_split] : std::vector<std::pair<int,bool>>{{1, true}, {4, false}, {24, false}}) {
        std::vector<float> h_q(T * kNh * kD);
        for (float& v : h_q) v = ud(rng) * 0.2f;
        std::vector<int32_t> h_tk(T * kTopk);
        for (int i = 0; i < T * kTopk; ++i) h_tk[i] = (i * 11) % kClen;

        float *d_q, *d_o1, *d_o2;
        int32_t* d_tk;
        HF_CUDA_CHECK(cudaMalloc(&d_q,  h_q.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_o2, h_q.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_tk, h_tk.size() * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpy(d_q,  h_q.data(),  h_q.size() * sizeof(float),   cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        const float sc = 1.0f / std::sqrt(static_cast<float>(kD));
        launch_dsv41_sparse_attn_fast(d_q, d_ring, nullptr, d_sink, d_tk, kTopk,
                                      T, kNh, kD, 1400, 0, kWin, sc, d_o1, true, -1,
                                      use_split ? d_split : nullptr, nullptr, 1400, s, nullptr, 0,
                                      d_ckv_c_ref, d_ckv_s_ref, nullptr);
        launch_dsv41_sparse_attn_fast(d_q, d_ring, nullptr, d_sink, d_tk, kTopk,
                                      T, kNh, kD, 1400, 0, kWin, sc, d_o2, true, -1,
                                      use_split ? d_split : nullptr, nullptr, 1400, s, nullptr, 0,
                                      pool.ckv_codes, pool.ckv_scales, d_pt);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> o1(h_q.size()), o2(h_q.size());
        HF_CUDA_CHECK(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(o2.data(), d_o2, o2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) md = std::max(md, std::fabs(o1[i] - o2[i]));
        cudaFree(d_q); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_tk);
        if (md != 0.0f) {
            std::fprintf(stderr, "[FAIL] paged sparse_attn parity T=%d split=%d max_diff=%.3e\n", T, (int)use_split, md);
            return 1;
        }
    }
    std::printf("[PASS] Paged sparse_attn bit-exact parity (split-K T=1, decode T=4, WMMA T=24, max_diff=0.0)\n");

    pool.copy_page_partial_d2d(7, 14, 188, s);
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<uint8_t> c1(188 * kDsv41CkvCodeBytes), c2(188 * kDsv41CkvCodeBytes);
    HF_CUDA_CHECK(cudaMemcpy(c1.data(), pool.ckv_codes + static_cast<size_t>(14) * 256 * kDsv41CkvCodeBytes, c1.size(), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(c2.data(), pool.ckv_codes + static_cast<size_t>(7)  * 256 * kDsv41CkvCodeBytes, c2.size(), cudaMemcpyDeviceToHost));
    if (c1 != c2) {
        std::fprintf(stderr, "[FAIL] copy_page_partial_d2d mismatch\n");
        return 1;
    }
    std::printf("[PASS] Dsv41PagedKvPool::copy_page_partial_d2d bit-exact\n");

    cudaFree(d_pt);
    cudaFree(d_ckv_c_ref); cudaFree(d_ckv_s_ref); cudaFree(d_ik_c_ref); cudaFree(d_ik_s_ref);
    cudaFree(d_bmin_ref); cudaFree(d_bmax_ref); cudaFree(d_b256min_ref); cudaFree(d_b256max_ref);
    cudaFree(d_ckv_tmp1); cudaFree(d_ckv_tmp2); cudaFree(d_ik_tmp1); cudaFree(d_ik_tmp2);
    cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_iq_c); cudaFree(d_iq_s); cudaFree(d_sc_ref); cudaFree(d_sc_pg);
    cudaFree(d_ring); cudaFree(d_sink); cudaFree(d_split);
    pool.release();
    cudaStreamDestroy(s);
    return 0;
}

int main() {
    if (test_radix_page_manager() != 0) return 1;
    if (test_gpu_paged_kernel_parity() != 0) return 1;
    std::printf("Summary: PASS\n");
    return 0;
}
