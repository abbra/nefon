#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "inkling2_kernels.cuh"
#include "kernel_contract.cuh"
#include "kvarn_kv.cuh"
#include "qwen4exp_kernels.cuh"

namespace {

static bool contains_id(const std::vector<int32_t>& v, int off, int cnt, int32_t target) {
    for (int i = 0; i < cnt; ++i) {
        if (v[size_t(off + i)] == target) return true;
    }
    return false;
}

static bool has_duplicates(const std::vector<int32_t>& v, int cnt) {
    std::set<int32_t> s;
    for (int i = 0; i < cnt; ++i) {
        if (!s.insert(v[size_t(i)]).second) return true;
    }
    return false;
}

// ----------------------------------------------------------------------------
// 1. Inkling-2-Mini INT8 Quest Sparse Selector (Wavefront + Adaptive K_dyn)
// ----------------------------------------------------------------------------
static bool test_inkling2_int8_sparse(cudaStream_t stream) {
    constexpr int HQ = 8, HKV = 2, D = 128;
    constexpr int BLK = 64, SINK = 2, REC = 16, TOPK = 96;
    constexpr int TOTAL_BLKS = 180; // > 114 so sparse selector activates
    const int start_pos = (TOTAL_BLKS - 1) * BLK + 10;

    std::vector<__nv_bfloat16> hq(size_t(HQ) * D, __float2bfloat16(0.0f));
    for (int h = 0; h < HQ; ++h) hq[size_t(h) * D + 0] = __float2bfloat16(5.0f);

    // 1a: Wavefront pulls coherent blk=21,22 of anchor blk=20 and stops at incoherent blk=23
    std::vector<__nv_bfloat16> hkmin(size_t(TOTAL_BLKS) * HKV * D, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> hkmax(size_t(TOTAL_BLKS) * HKV * D, __float2bfloat16(0.0f));
    for (int b = 0; b < TOTAL_BLKS; ++b) {
        for (int hk = 0; hk < HKV; ++hk) {
            const size_t base = (size_t(b) * HKV + size_t(hk)) * D;
            if (b == 20) {
                hkmin[base + 0] = hkmax[base + 0] = __float2bfloat16(1.5f);
                hkmin[base + 1] = hkmax[base + 1] = __float2bfloat16(3.0f);
            } else if (b == 21 || b == 22) {
                hkmin[base + 0] = hkmax[base + 0] = __float2bfloat16(0.05f);
                hkmin[base + 1] = hkmax[base + 1] = __float2bfloat16(3.0f);
            } else if (b == 23) {
                hkmin[base + 0] = hkmax[base + 0] = __float2bfloat16(0.05f);
                hkmin[base + 2] = hkmax[base + 2] = __float2bfloat16(3.0f);
            } else {
                hkmin[base + 0] = hkmax[base + 0] = __float2bfloat16(0.50f);
                hkmin[base + 3 + (b % 120)] = hkmax[base + 3 + (b % 120)] = __float2bfloat16(3.0f);
            }
        }
    }

    __nv_bfloat16 *dq = nullptr, *dkmin = nullptr, *dkmax = nullptr;
    int32_t* dout = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&dkmin, hkmin.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&dkmax, hkmax.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&dout, size_t(HKV) * 128 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(dkmin, hkmin.data(), hkmin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(dkmax, hkmax.data(), hkmax.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Wavefront OFF, Adaptive OFF (exact baseline)
    hf::inkling2::Ink2SparseSelectOptions o_base{false, 0.65f, false, 24};
    hf::inkling2::launch_inkling2_sparse_select_blocks(
        dq, dkmin, dkmax, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, stream, &o_base);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_base(size_t(HKV) * 128);
    HF_CUDA_CHECK(cudaMemcpy(h_base.data(), dout, h_base.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int n_base = h_base[0];
    if (n_base != SINK + TOPK + REC ||
        !contains_id(h_base, 1, n_base, 20) ||
        contains_id(h_base, 1, n_base, 21) ||
        contains_id(h_base, 1, n_base, 22)) {
        std::fprintf(stderr, "FAIL: inkling2 INT8 baseline n=%d (exp %d)\n", n_base, SINK + TOPK + REC);
        return false;
    }

    // Wavefront ON, Adaptive OFF
    hf::inkling2::Ink2SparseSelectOptions o_wf{true, 0.65f, false, 24};
    hf::inkling2::launch_inkling2_sparse_select_blocks(
        dq, dkmin, dkmax, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, stream, &o_wf);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_wf(size_t(HKV) * 128);
    HF_CUDA_CHECK(cudaMemcpy(h_wf.data(), dout, h_wf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int n_wf = h_wf[0];
    if (!contains_id(h_wf, 1, n_wf, 20) ||
        !contains_id(h_wf, 1, n_wf, 21) ||
        !contains_id(h_wf, 1, n_wf, 22) ||
        contains_id(h_wf, 1, n_wf, 23)) {
        std::fprintf(stderr, "FAIL: inkling2 INT8 wavefront expected blk 20/21/22 kept and 23 pruned\n");
        return false;
    }

    // 1b: Adaptive K_dyn ON: sharp peak -> min_k=24 (total=42), diffuse -> full 96 (total=114)
    std::vector<__nv_bfloat16> sharp_k(size_t(TOTAL_BLKS) * HKV * D, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> flat_k(size_t(TOTAL_BLKS) * HKV * D, __float2bfloat16(0.0f));
    for (int b = 0; b < TOTAL_BLKS; ++b) {
        for (int hk = 0; hk < HKV; ++hk) {
            const size_t base = (size_t(b) * HKV + size_t(hk)) * D;
            sharp_k[base + 0] = __float2bfloat16((b == 50) ? 40.0f : 0.0f);
            flat_k[base + 0]  = __float2bfloat16(1.0f + 0.001f * float(b % 5));
        }
    }
    hf::inkling2::Ink2SparseSelectOptions o_ak{false, 0.65f, true, 24};

    HF_CUDA_CHECK(cudaMemcpy(dkmin, sharp_k.data(), sharp_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(dkmax, sharp_k.data(), sharp_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    hf::inkling2::launch_inkling2_sparse_select_blocks(
        dq, dkmin, dkmax, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, stream, &o_ak);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t cnt_sharp = 0;
    HF_CUDA_CHECK(cudaMemcpy(&cnt_sharp, dout, sizeof(int32_t), cudaMemcpyDeviceToHost));

    HF_CUDA_CHECK(cudaMemcpy(dkmin, flat_k.data(), flat_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(dkmax, flat_k.data(), flat_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    hf::inkling2::launch_inkling2_sparse_select_blocks(
        dq, dkmin, dkmax, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, stream, &o_ak);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t cnt_flat = 0;
    HF_CUDA_CHECK(cudaMemcpy(&cnt_flat, dout, sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::printf("[test_spinormind_sparse] Inkling-2 INT8: wf(b21=%d,b22=%d,b23=%d) | adaptive_k(sharp=%d flat=%d fixed=%d)\n",
                contains_id(h_wf, 1, n_wf, 21) ? 1 : 0,
                contains_id(h_wf, 1, n_wf, 22) ? 1 : 0,
                contains_id(h_wf, 1, n_wf, 23) ? 1 : 0,
                cnt_sharp, cnt_flat, n_base);
    if (cnt_sharp != SINK + 24 + REC || cnt_flat != SINK + TOPK + REC) {
        std::fprintf(stderr, "FAIL: inkling2 INT8 adaptive_k sharp=%d(exp %d) flat=%d(exp %d)\n",
                     cnt_sharp, SINK + 24 + REC, cnt_flat, SINK + TOPK + REC);
        return false;
    }

    (void)cudaFree(dq); (void)cudaFree(dkmin); (void)cudaFree(dkmax); (void)cudaFree(dout);
    return true;
}

// ----------------------------------------------------------------------------
// 2. Inkling-2-Mini KVarN Sparse Tile Selector (Wavefront + Adaptive K_dyn)
// ----------------------------------------------------------------------------
static bool test_inkling2_kvarn_sparse(cudaStream_t stream) {
    constexpr int HQ = 8, HKV = 2, D = 128;
    constexpr int REC = 8, TOPK = 48;
    constexpr int TOTAL_TILES = 120; // tiles 0..119 (max_q_tile = 119 > 56)
    const int start_pos = TOTAL_TILES * 128 + 10;
    const auto L = hf::kvarn::KVarNTileLayout::make(D, 4, 4);
    const size_t tb = L.tile_bytes;

    // Constant vector q = [1, 1, ..., 1] has FWHT(q) = [sqrt(128), 0, 0, ...] (all energy on Hadamard dim 0!)
    std::vector<__nv_bfloat16> hq(size_t(HQ) * D, __float2bfloat16(0.5f));

    std::vector<uint8_t> htiles(size_t(TOTAL_TILES) * HKV * tb, 0u);
    auto set_tile_box = [&](int tid, float dim0, int carrier_dim, float carrier_val) {
        for (int hk = 0; hk < HKV; ++hk) {
            uint8_t* tp = htiles.data() + (size_t(tid) * HKV + size_t(hk)) * tb;
            auto* k_sc = reinterpret_cast<__half*>(tp + L.k_s_col_off);
            auto* k_zp = reinterpret_cast<__half*>(tp + L.k_zp_off);
            auto* k_sr = reinterpret_cast<__half*>(tp + L.k_s_row_off);
            for (int d = 0; d < D; ++d) {
                k_sc[d] = __float2half(0.0f);
                k_zp[d] = __float2half(0.0f);
                k_sr[d] = __float2half(1.0f);
            }
            k_zp[0] = __float2half(dim0);
            if (carrier_dim > 0 && carrier_dim < D) {
                k_zp[carrier_dim] = __float2half(carrier_val);
            }
        }
    };

    for (int t = 1; t < TOTAL_TILES; ++t) {
        if (t == 20)      set_tile_box(t, 1.5f,  1, 3.0f);
        else if (t == 21 || t == 22) set_tile_box(t, 0.05f, 1, 3.0f);
        else if (t == 23) set_tile_box(t, 0.05f, 2, 3.0f);
        else              set_tile_box(t, 0.50f, 3 + (t % 120), 3.0f);
    }

    __nv_bfloat16* dq = nullptr;
    uint8_t* dtiles = nullptr;
    int32_t* dout = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&dtiles, htiles.size()));
    HF_CUDA_CHECK(cudaMalloc(&dout, size_t(HKV) * 128 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(dtiles, htiles.data(), htiles.size(), cudaMemcpyHostToDevice));

    hf::inkling2::Ink2SparseSelectOptions o_base{false, 0.65f, false, 16};
    hf::inkling2::launch_inkling2_kvarn_sparse_select_tiles(
        dq, dtiles, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, 4, stream, &o_base);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_base(size_t(HKV) * 128);
    HF_CUDA_CHECK(cudaMemcpy(h_base.data(), dout, h_base.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int n_base = h_base[0];
    if (n_base != TOPK + REC ||
        !contains_id(h_base, 1, n_base, 20) ||
        contains_id(h_base, 1, n_base, 21) ||
        contains_id(h_base, 1, n_base, 22)) {
        std::fprintf(stderr, "FAIL: inkling2 KVarN baseline n=%d (exp %d)\n", n_base, TOPK + REC);
        return false;
    }

    hf::inkling2::Ink2SparseSelectOptions o_wf{true, 0.65f, false, 16};
    hf::inkling2::launch_inkling2_kvarn_sparse_select_tiles(
        dq, dtiles, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, 4, stream, &o_wf);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_wf(size_t(HKV) * 128);
    HF_CUDA_CHECK(cudaMemcpy(h_wf.data(), dout, h_wf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int n_wf = h_wf[0];
    if (!contains_id(h_wf, 1, n_wf, 20) ||
        !contains_id(h_wf, 1, n_wf, 21) ||
        !contains_id(h_wf, 1, n_wf, 22) ||
        contains_id(h_wf, 1, n_wf, 23)) {
        std::fprintf(stderr, "FAIL: inkling2 KVarN wavefront expected tile 20/21/22 kept and 23 pruned\n");
        return false;
    }

    // Sharp vs diffuse adaptive K_dyn
    for (int t = 1; t < TOTAL_TILES; ++t) set_tile_box(t, (t == 40) ? 40.0f : 0.0f, 0, 0.0f);
    HF_CUDA_CHECK(cudaMemcpy(dtiles, htiles.data(), htiles.size(), cudaMemcpyHostToDevice));
    hf::inkling2::Ink2SparseSelectOptions o_ak{false, 0.65f, true, 16};
    hf::inkling2::launch_inkling2_kvarn_sparse_select_tiles(
        dq, dtiles, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, 4, stream, &o_ak);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t cnt_sharp = 0;
    HF_CUDA_CHECK(cudaMemcpy(&cnt_sharp, dout, sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int t = 1; t < TOTAL_TILES; ++t) set_tile_box(t, 1.0f + 0.001f * float(t % 5), 0, 0.0f);
    HF_CUDA_CHECK(cudaMemcpy(dtiles, htiles.data(), htiles.size(), cudaMemcpyHostToDevice));
    hf::inkling2::launch_inkling2_kvarn_sparse_select_tiles(
        dq, dtiles, nullptr, dout, 1, start_pos, nullptr, HQ, HKV, 4, stream, &o_ak);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t cnt_flat = 0;
    HF_CUDA_CHECK(cudaMemcpy(&cnt_flat, dout, sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::printf("[test_spinormind_sparse] Inkling-2 KVarN: wf(t21=%d,t22=%d,t23=%d) | adaptive_k(sharp=%d flat=%d fixed=%d)\n",
                contains_id(h_wf, 1, n_wf, 21) ? 1 : 0,
                contains_id(h_wf, 1, n_wf, 22) ? 1 : 0,
                contains_id(h_wf, 1, n_wf, 23) ? 1 : 0,
                cnt_sharp, cnt_flat, n_base);
    if (cnt_sharp != 16 + REC || cnt_flat != TOPK + REC) {
        std::fprintf(stderr, "FAIL: inkling2 KVarN adaptive_k sharp=%d(exp %d) flat=%d(exp %d)\n",
                     cnt_sharp, 16 + REC, cnt_flat, TOPK + REC);
        return false;
    }

    (void)cudaFree(dq); (void)cudaFree(dtiles); (void)cudaFree(dout);
    return true;
}

// ----------------------------------------------------------------------------
// 3 & 4. Qwen4-35B-A3B QSA + Qwen3.8-Flash-Next 176B QSA (Adaptive K_dyn + 1-Hop Wavefront)
// ----------------------------------------------------------------------------
static bool test_qsa_spinormind(cudaStream_t stream) {
    constexpr int NB = 2048;
    constexpr int TOPK = 512;
    constexpr int MIN_K = 128;
    const int past_len = NB * 4 - 1;

    // Sharp scores: anchor at b=400 (+80), 127 minor anchors at b=10,20,...,1270 (+2), rest 0.0
    std::vector<float> h_sharp(NB, 0.0f);
    h_sharp[400] = 80.0f;
    for (int i = 1; i < MIN_K; ++i) {
        const int b = i * 10;
        if (b != 400 && b != 399 && b != 401) h_sharp[size_t(b)] = 2.0f;
    }
    // Flat scores: all nearly identical -> opens to full 512
    std::vector<float> h_flat(NB, 1.0f);
    for (int b = 0; b < NB; ++b) h_flat[size_t(b)] = 1.0f + 0.001f * float(b % 7);

    // NoPE idx_pool [NB, 128]: make b=400 and b=401 coherent (dim 1 = 3.0), b=399 incoherent (dim 2 = 3.0),
    // and all other blocks orthogonal (unique dim) so ONLY b=401 gets expanded by 1-hop wavefront!
    std::vector<__half> h_idx(size_t(NB) * 128, __float2half(0.0f));
    for (int b = 0; b < NB; ++b) {
        const size_t base = size_t(b) * 128;
        if (b == 400 || b == 401) {
            h_idx[base + 1] = __float2half(3.0f);
        } else if (b == 399) {
            h_idx[base + 2] = __float2half(3.0f);
        } else {
            h_idx[base + 3 + (b % 120)] = __float2half(3.0f);
        }
    }

    float* d_sc = nullptr;
    __half* d_idx = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_sc, NB * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(__half)));
    HF_CUDA_CHECK(cudaMalloc(&d_sel, TOPK * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_sel(TOPK);
    int32_t h_cnt = 0;

    // --- 3. Qwen4-35B-A3B (qsa_paged_int8.cu) ---
    HF_CUDA_CHECK(cudaMemcpy(d_sc, h_sharp.data(), NB * sizeof(float), cudaMemcpyHostToDevice));
    hf::launch_qsa_select_top512_blocks_spinor(
        d_sc, d_sel, d_cnt, past_len, 1, NB, false, MIN_K, false, 0.65f, d_idx, NB, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int q4_fixed = h_cnt;

    hf::launch_qsa_select_top512_blocks_spinor(
        d_sc, d_sel, d_cnt, past_len, 1, NB, true, MIN_K, false, 0.65f, d_idx, NB, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int q4_sharp = h_cnt;

    hf::launch_qsa_select_top512_blocks_spinor(
        d_sc, d_sel, d_cnt, past_len, 1, NB, true, MIN_K, true, 0.65f, d_idx, NB, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel, size_t(TOPK) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int q4_wf_cnt = h_cnt;
    const bool q4_has_400 = contains_id(h_sel, 0, q4_wf_cnt, 400);
    const bool q4_has_401 = contains_id(h_sel, 0, q4_wf_cnt, 401);
    const bool q4_has_399 = contains_id(h_sel, 0, q4_wf_cnt, 399);
    const bool q4_dup     = has_duplicates(h_sel, q4_wf_cnt);

    HF_CUDA_CHECK(cudaMemcpy(d_sc, h_flat.data(), NB * sizeof(float), cudaMemcpyHostToDevice));
    hf::launch_qsa_select_top512_blocks_spinor(
        d_sc, d_sel, d_cnt, past_len, 1, NB, true, MIN_K, true, 0.65f, d_idx, NB, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int q4_flat = h_cnt;

    std::printf("[test_spinormind_sparse] Qwen4-35B QSA: fixed=%d sharp=%d wf_cnt=%d(b400=%d,b401=%d,b399=%d,dup=%d) flat=%d\n",
                q4_fixed, q4_sharp, q4_wf_cnt, q4_has_400 ? 1 : 0, q4_has_401 ? 1 : 0, q4_has_399 ? 1 : 0, q4_dup ? 1 : 0, q4_flat);
    if (q4_fixed != TOPK || q4_sharp != MIN_K || q4_flat != TOPK ||
        !q4_has_400 || !q4_has_401 || q4_has_399 || q4_dup || q4_wf_cnt != MIN_K + 1) {
        std::fprintf(stderr, "FAIL: Qwen4-35B QSA SpinorMind check failed\n");
        return false;
    }

    // --- 4. Qwen3.8-Flash-Next 176B (qwen4exp_kernels.cu) ---
    HF_CUDA_CHECK(cudaMemcpy(d_sc, h_sharp.data(), NB * sizeof(float), cudaMemcpyHostToDevice));
    hf::qwen4exp::Qwen4ExpQsaSpinorOptions qx_fixed{false, MIN_K, false, 0.65f};
    hf::qwen4exp::launch_qsa_idx_select_topk_spinor(
        d_sc, d_idx, d_sel, d_cnt, past_len, 1, NB, TOPK, stream, &qx_fixed);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int qe_fixed = h_cnt;

    hf::qwen4exp::Qwen4ExpQsaSpinorOptions qx_ak{true, MIN_K, false, 0.65f};
    hf::qwen4exp::launch_qsa_idx_select_topk_spinor(
        d_sc, d_idx, d_sel, d_cnt, past_len, 1, NB, TOPK, stream, &qx_ak);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int qe_sharp = h_cnt;

    hf::qwen4exp::Qwen4ExpQsaSpinorOptions qx_wf{true, MIN_K, true, 0.65f};
    hf::qwen4exp::launch_qsa_idx_select_topk_spinor(
        d_sc, d_idx, d_sel, d_cnt, past_len, 1, NB, TOPK, stream, &qx_wf);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel, size_t(TOPK) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int qe_wf_cnt = h_cnt;
    const bool qe_has_400 = contains_id(h_sel, 0, qe_wf_cnt, 400);
    const bool qe_has_401 = contains_id(h_sel, 0, qe_wf_cnt, 401);
    const bool qe_has_399 = contains_id(h_sel, 0, qe_wf_cnt, 399);
    const bool qe_dup     = has_duplicates(h_sel, qe_wf_cnt);

    HF_CUDA_CHECK(cudaMemcpy(d_sc, h_flat.data(), NB * sizeof(float), cudaMemcpyHostToDevice));
    hf::qwen4exp::launch_qsa_idx_select_topk_spinor(
        d_sc, d_idx, d_sel, d_cnt, past_len, 1, NB, TOPK, stream, &qx_wf);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int qe_flat = h_cnt;

    std::printf("[test_spinormind_sparse] Qwen4Exp-176B QSA: fixed=%d sharp=%d wf_cnt=%d(b400=%d,b401=%d,b399=%d,dup=%d) flat=%d\n",
                qe_fixed, qe_sharp, qe_wf_cnt, qe_has_400 ? 1 : 0, qe_has_401 ? 1 : 0, qe_has_399 ? 1 : 0, qe_dup ? 1 : 0, qe_flat);
    if (qe_fixed != TOPK || qe_sharp != MIN_K || qe_flat != TOPK ||
        !qe_has_400 || !qe_has_401 || qe_has_399 || qe_dup || qe_wf_cnt != MIN_K + 1) {
        std::fprintf(stderr, "FAIL: Qwen4Exp-176B QSA SpinorMind check failed\n");
        return false;
    }

    (void)cudaFree(d_sc); (void)cudaFree(d_idx); (void)cudaFree(d_sel); (void)cudaFree(d_cnt);
    return true;
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));
    if (!test_inkling2_int8_sparse(stream)) return 1;
    if (!test_inkling2_kvarn_sparse(stream)) return 1;
    if (!test_qsa_spinormind(stream)) return 1;
    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[test_spinormind_sparse] ALL PASSED\n");
    return 0;
}
