#include "dsv41_kernels.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::dsv41;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        std::fprintf(stderr, "FAIL %s: got %lld expected %lld\n", msg, (long long)(a), (long long)(b)); \
        std::exit(1); \
    } \
} while (0)

static void test_ragged_ring_backup_restore(cudaStream_t s) {
    constexpr int B = 4;
    constexpr int nl = 4;
    constexpr int D = 512;
    constexpr int W = 128;
    const int pos0[B]   = {5, 126, 250, 1024};
    const int len[B]    = {5, 7, 4, 8};
    const int keep_n[B] = {2, 7, 1, 4};

    Dsv41RaggedMeta h_meta{};
    h_meta.B = B;
    int M = 0;
    for (int b = 0; b < B; ++b) {
        h_meta.slot_pos0[b] = pos0[b];
        h_meta.slot_len[b] = len[b];
        h_meta.slot_off[b] = M;
        for (int lt = 0; lt < len[b]; ++lt) {
            h_meta.row_slot[M] = b;
            h_meta.row_pos[M] = pos0[b] + lt;
            h_meta.row_local_t[M] = lt;
            ++M;
        }
    }
    h_meta.M = M;
    CHECK_EQ(M, 24, "M == 24");

    std::vector<float> h_orig[nl][B], h_new_kv(M * D);
    float* d_ring[nl][B] = {};
    float* d_bak[nl][B] = {};
    float* d_dspark[3][B] = {};
    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) {
            h_orig[li][b].resize(W * D);
            for (int i = 0; i < W * D; ++i) h_orig[li][b][i] = static_cast<float>(li * 10000 + b * 1000 + (i % 97)) * 0.01f;
            CHECK_CUDA(cudaMalloc(&d_ring[li][b], W * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_bak[li][b], 8 * D * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_ring[li][b], h_orig[li][b].data(), W * D * sizeof(float), cudaMemcpyHostToDevice));
            h_meta.slot_ring_kv[li][b] = d_ring[li][b];
            h_meta.slot_bak_ring[li][b] = d_bak[li][b];
        }
        for (int mb = 0; mb < 3; ++mb) {
            CHECK_CUDA(cudaMalloc(&d_dspark[mb][b], W * D * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_dspark[mb][b], 0, W * D * sizeof(float)));
            h_meta.slot_dspark_ring[mb][b] = d_dspark[mb][b];
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) h_new_kv[m * D + d] = -100.0f - static_cast<float>(m * 1000 + d);
    }

    Dsv41RaggedMeta* d_meta = nullptr;
    int32_t* d_keep = nullptr;
    float* d_kv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Dsv41RaggedMeta)));
    CHECK_CUDA(cudaMalloc(&d_keep, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv, M * D * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_keep, keep_n, B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv, h_new_kv.data(), M * D * sizeof(float), cudaMemcpyHostToDevice));

    // Backup -> Write all M rows across all nl layers -> Restore rejected rows -> Write dspark ring
    launch_dsv41_ragged_ring_backup(d_meta, M, nl, s);
    for (int li = 0; li < nl; ++li) {
        launch_dsv41_ragged_write_ring(d_kv, d_meta, li, M, D, W, s);
    }
    launch_dsv41_ragged_ring_restore(d_meta, d_keep, M, nl, s);
    launch_dsv41_ragged_write_dspark_ring(d_kv, d_meta, d_keep, 0, M, D, W, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    // Verify ring state
    std::vector<float> got(W * D);
    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) {
            CHECK_CUDA(cudaMemcpy(got.data(), d_ring[li][b], W * D * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ref = h_orig[li][b];
            for (int lt = 0; lt < keep_n[b]; ++lt) {
                const int m = h_meta.slot_off[b] + lt;
                const int slot = (pos0[b] + lt) & (W - 1);
                std::memcpy(ref.data() + slot * D, h_new_kv.data() + m * D, D * sizeof(float));
            }
            for (int i = 0; i < W * D; ++i) {
                if (got[i] != ref[i]) {
                    std::fprintf(stderr, "FAIL ring restore b=%d li=%d i=%d got=%f ref=%f\n", b, li, i, got[i], ref[i]);
                    std::exit(1);
                }
            }
        }
        // Verify dspark ring wrote ONLY [0..keep_n[b])
        CHECK_CUDA(cudaMemcpy(got.data(), d_dspark[0][b], W * D * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> dref(W * D, 0.0f);
        for (int lt = 0; lt < keep_n[b]; ++lt) {
            const int m = h_meta.slot_off[b] + lt;
            const int slot = (pos0[b] + lt) & (W - 1);
            std::memcpy(dref.data() + slot * D, h_new_kv.data() + m * D, D * sizeof(float));
        }
        for (int i = 0; i < W * D; ++i) {
            if (got[i] != dref[i]) {
                std::fprintf(stderr, "FAIL dspark ring b=%d i=%d got=%f ref=%f\n", b, i, got[i], dref[i]);
                std::exit(1);
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) { cudaFree(d_ring[li][b]); cudaFree(d_bak[li][b]); }
        for (int mb = 0; mb < 3; ++mb) cudaFree(d_dspark[mb][b]);
    }
    cudaFree(d_meta); cudaFree(d_keep); cudaFree(d_kv);
    std::printf("[PASS] test_ragged_ring_backup_restore (B=4, M=24, nl=4, bit-exact)\n");
}

static void test_ragged_sparse_attn_parity(cudaStream_t s) {
    constexpr int B = 4;
    constexpr int H = 16;
    constexpr int D = 512;
    constexpr int W = 128;
    constexpr int kTopkStride = 512;
    constexpr int kNumPoolPages = 20;
    constexpr int kPageSz = 256;

    const int pos0[B]   = {10, 64, 150, 320};
    const int len[B]    = {5, 7, 4, 8};
    const int tk_cnt[B] = {0, 32, 128, 256};
    const int h_pt[B][3] = {
        {11, 3, 14},
        {7,  1, 9},
        {2, 13, 5},
        {15, 0, 8}
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::uniform_int_distribution<int> ub(0, 255);

    int M = 0;
    Dsv41RaggedMeta h_meta{};
    h_meta.B = B;
    for (int b = 0; b < B; ++b) {
        h_meta.slot_pos0[b] = pos0[b];
        h_meta.slot_len[b] = len[b];
        h_meta.slot_off[b] = M;
        h_meta.slot_topk_cnt[0][b] = tk_cnt[b];
        for (int lt = 0; lt < len[b]; ++lt) {
            h_meta.row_slot[M] = b;
            h_meta.row_pos[M] = pos0[b] + lt;
            h_meta.row_local_t[M] = lt;
            ++M;
        }
    }
    h_meta.M = M;
    CHECK_EQ(M, 24, "M == 24");

    // Shared paged FP4 KV pool
    const size_t pool_rows = kNumPoolPages * kPageSz;
    std::vector<uint8_t> h_codes(pool_rows * kDsv41CkvCodeBytes);
    std::vector<uint8_t> h_scales(pool_rows * kDsv41CkvScaleBytes);
    for (auto& v : h_codes) v = static_cast<uint8_t>(ub(rng));
    for (auto& v : h_scales) v = static_cast<uint8_t>(0x38 + (ub(rng) & 0x07)); // valid small FP8 E4M3 scales
    uint8_t *d_codes = nullptr, *d_scales = nullptr;
    CHECK_CUDA(cudaMalloc(&d_codes, h_codes.size()));
    CHECK_CUDA(cudaMalloc(&d_scales, h_scales.size()));
    CHECK_CUDA(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));

    float* d_ring[B] = {};
    int32_t* d_pt[B] = {};
    for (int b = 0; b < B; ++b) {
        std::vector<float> hr(W * D);
        for (auto& v : hr) v = u(rng);
        CHECK_CUDA(cudaMalloc(&d_ring[b], W * D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_ring[b], hr.data(), W * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_pt[b], 3 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_pt[b], h_pt[b], 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
        h_meta.slot_ring_kv[0][b] = d_ring[b];
        h_meta.slot_page_table[0][b] = d_pt[b];
        h_meta.slot_ckv_codes[0][b] = d_codes;
        h_meta.slot_ckv_scales[0][b] = d_scales;
    }

    std::vector<float> h_q(M * H * D), h_kv(M * D), h_sink(H);
    for (auto& v : h_q) v = u(rng);
    for (auto& v : h_kv) v = u(rng);
    for (auto& v : h_sink) v = u(rng) * 0.2f;

    std::vector<int32_t> h_topk(M * kTopkStride, -1);
    for (int b = 0; b < B; ++b) {
        const int tk = tk_cnt[b];
        const int off = h_meta.slot_off[b];
        for (int lt = 0; lt < len[b]; ++lt) {
            int32_t* dst = h_topk.data() + static_cast<size_t>(off) * kTopkStride + static_cast<size_t>(lt) * tk;
            for (int k = 0; k < tk; ++k) {
                dst[k] = (k * 3 + b * 17 + lt * 5) % (3 * kPageSz); // spans all 3 scrambled pages
            }
        }
    }

    float *d_q = nullptr, *d_kv = nullptr, *d_sink = nullptr;
    float *d_out_rag = nullptr, *d_out_ref = nullptr, *d_scratch = nullptr;
    int32_t* d_topk = nullptr;
    Dsv41RaggedMeta* d_meta = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_rag, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scratch, 16ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Dsv41RaggedMeta)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    launch_dsv41_ragged_sparse_attn_splitk(
        d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0,
        M, H, D, W, scale, d_out_rag, d_scratch, s);

    // Reference: 4 independent single-slot launch_dsv41_sparse_attn_fast calls
    for (int b = 0; b < B; ++b) {
        const int off = h_meta.slot_off[b];
        launch_dsv41_sparse_attn_fast(
            d_q + static_cast<size_t>(off) * H * D,
            d_ring[b], nullptr, d_sink,
            (tk_cnt[b] > 0) ? (d_topk + static_cast<size_t>(off) * kTopkStride) : nullptr,
            tk_cnt[b], len[b], H, D, pos0[b], 0, W, scale,
            d_out_ref + static_cast<size_t>(off) * H * D,
            true, -1, d_scratch, nullptr, pos0[b], s,
            d_kv + static_cast<size_t>(off) * D, pos0[b],
            d_codes, d_scales, d_pt[b]);
    }
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<float> got(h_q.size()), ref(h_q.size());
    CHECK_CUDA(cudaMemcpy(got.data(), d_out_rag, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref.data(), d_out_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    if (max_diff != 0.0f) {
        std::fprintf(stderr, "FAIL ragged_sparse_attn_parity: max_diff=%.9g\n", max_diff);
        std::exit(1);
    }

    for (int b = 0; b < B; ++b) { cudaFree(d_ring[b]); cudaFree(d_pt[b]); }
    cudaFree(d_codes); cudaFree(d_scales);
    cudaFree(d_q); cudaFree(d_kv); cudaFree(d_sink);
    cudaFree(d_out_rag); cudaFree(d_out_ref); cudaFree(d_scratch);
    cudaFree(d_topk); cudaFree(d_meta);
    std::printf("[PASS] test_ragged_sparse_attn_parity (B=4, M=24, scrambled pages, max_diff=0.0 bit-exact)\n");
}

static void test_flat_moe_resolve_t32(cudaStream_t s) {
    Dsv41DeviceWorkspace ws;
    ws.init_engine(0, 32, 32);
    ws.init_dev_moe();

    Dsv41DenseLayerWeights lw;
    lw.layer_id = 0;
    lw.num_experts = 128;
    lw.expert_layout.in_features = 5120;
    lw.expert_layout.inter_features = 640;
    lw.expert_layout.bits_w1 = 4;
    lw.expert_layout.bits_w3 = 4;
    lw.expert_layout.bits_w2 = 4;
    lw.expert_layout.off_w1_tr = 0;
    lw.expert_layout.off_w1_suh = 64;
    lw.expert_layout.off_w1_svh = 128;
    lw.expert_layout.off_w3_tr = 256;
    lw.expert_layout.off_w3_suh = 320;
    lw.expert_layout.off_w3_svh = 384;
    lw.expert_layout.off_w2_tr = 512;
    lw.expert_layout.off_w2_suh = 576;
    lw.expert_layout.off_w2_svh = 640;
    lw.expert_vram_ptrs.assign(128, nullptr);

    // Mark experts 0..99 as resident (fake non-null pointers), 100..127 as cold (nullptr)
    std::vector<const uint8_t*> h_ptrs(Dsv41GpuExpertLru::kMaxExperts, nullptr);
    std::vector<uint8_t> h_stat(Dsv41GpuExpertLru::kMaxExperts, 1);
    for (int e = 0; e < 100; ++e) {
        h_ptrs[e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x10000 + e * 0x1000));
        lw.expert_vram_ptrs[e] = h_ptrs[e];
    }
    CHECK_CUDA(cudaMemcpy(ws.d_expert_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_expert_is_static, h_stat.data(), h_stat.size(), cudaMemcpyHostToDevice));
    *ws.h_exact_prefix = 32;
    CHECK_CUDA(cudaMemcpy(ws.d_exact_prefix, ws.h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Build T=32, top_k=6 (192 routes):
    // Expert 0 hit by 19 tokens (chunks: 8 + 8 + 3)
    // Expert 1 hit by 16 tokens (chunks: 8 + 8)
    // Expert 105 (cold) hit by 10 tokens
    // Remaining routes spread across resident & cold experts
    constexpr int T = 32, K = 6;
    std::vector<int32_t> h_idx(T * K);
    std::vector<float> h_w(T * K);
    int expected_res_rows = 0, expected_miss_rows = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = 0;
            if (k == 0 && t < 19) e = 0;
            else if (k == 1 && t < 16) e = 1;
            else if (k == 2 && t < 10) e = 105; // cold
            else if (k == 5 && t >= 28) e = 110 + (t - 28); // cold
            else e = 2 + ((t * 7 + k * 13) % 90);
            h_idx[t * K + k] = e;
            h_w[t * K + k] = 0.1f + 0.01f * static_cast<float>(t * K + k);
            if (e < 100) ++expected_res_rows;
            else ++expected_miss_rows;
        }
    }

    int32_t* d_idx = nullptr;
    float* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (!dsv41_moe_dev_eligible(ws, lw, false, T, K)) {
        std::fprintf(stderr, "FAIL dsv41_moe_dev_eligible returned false for T=32, K=6\n");
        std::exit(1);
    }
    launch_dsv41_moe_dev_resolve(ws, lw, false, 0, nullptr, d_idx, d_w, T, 5120, 640, K, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    Dsv41DevMoePlan h_plan{};
    Dsv41DevMoeMiss h_miss{};
    CHECK_CUDA(cudaMemcpy(&h_plan, ws.d_moe_plan, sizeof(h_plan), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_miss, ws.d_moe_miss, sizeof(h_miss), cudaMemcpyDeviceToHost));

    CHECK_EQ(h_plan.flat_op.total_rows, expected_res_rows, "flat_op.total_rows");
    CHECK_EQ(h_miss.miss_off[h_miss.miss_cnt], expected_miss_rows, "miss total rows");
    CHECK_EQ(h_miss.miss_cnt, 5, "miss_cnt (exp 105 + 110..113)");

    int sum_mc = 0;
    int exp0_chunks = 0, exp0_rows = 0;
    const uint16_t* exp0_w1 = reinterpret_cast<const uint16_t*>(h_ptrs[0]);
    for (int fi = 0; fi < h_plan.flat_op.num_exp; ++fi) {
        const int mc = h_plan.flat_op.m_cnt[fi];
        if (mc <= 0 || mc > 8) {
            std::fprintf(stderr, "FAIL chunk %d has invalid m_cnt=%d (must be 1..8)\n", fi, mc);
            std::exit(1);
        }
        sum_mc += mc;
        if (h_plan.flat_op.w1_tr[fi] == exp0_w1) {
            ++exp0_chunks;
            exp0_rows += mc;
        }
    }
    CHECK_EQ(sum_mc, expected_res_rows, "sum(m_cnt) == total_rows");
    CHECK_EQ(exp0_chunks, 3, "expert 0 split into 3 chunks (8+8+3)");
    CHECK_EQ(exp0_rows, 19, "expert 0 total rows == 19");

    cudaFree(d_idx); cudaFree(d_w);
    ws.release();
    std::printf("[PASS] test_flat_moe_resolve_t32 (T=32, R=192, chunks<=8, exp0=8+8+3, miss=5)\n");
}


static void test_ptr_patch_coalesce_order(cudaStream_t s) {
    Dsv41DeviceWorkspace ws;
    ws.init_engine(0, 64, 64);
    ws.init_dev_moe();

    constexpr int kML = Dsv41GpuExpertLru::kMaxLayers;
    constexpr int kME = Dsv41GpuExpertLru::kMaxExperts;
    std::vector<const uint8_t*> expected(kML * kME, nullptr);

    auto apply = [&](int li, int e, const uint8_t* ptr) {
        ws.queue_ptr_patch(li, e, ptr, s);
        expected[li * kME + e] = ptr;
    };

    // Rapid insert -> evict -> re-insert -> evict on overlapping indices across multiple flush boundaries (> 128)
    for (int step = 0; step < 260; ++step) {
        const int li = (step * 7) % 40;
        const int e  = (step * 13) % 64;
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(0x100000ULL + static_cast<uintptr_t>(step) * 0x1000ULL);
        apply(li, e, p1);
        if ((step % 3) == 0) {
            apply(li, e, nullptr); // evict immediately in same batch
        } else if ((step % 5) == 0) {
            apply(li, e, nullptr);
            apply(li, e, p1 + 0x400); // evict then re-insert in same batch
        }
    }
    // Cross-order race case: insert early, evict late in same unflushed batch (exact warm_cache race!)
    for (int k = 0; k < 40; ++k) {
        apply(4, k, reinterpret_cast<const uint8_t*>(0x900000ULL + static_cast<uintptr_t>(k) * 0x1000ULL));
    }
    for (int k = 0; k < 40; k += 2) {
        apply(4, k, nullptr);
    }
    ws.flush_ptr_patches(s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<const uint8_t*> got(kML * kME, nullptr);
    CHECK_CUDA(cudaMemcpy(got.data(), ws.d_expert_ptrs, got.size() * sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i]) {
            std::fprintf(stderr, "FAIL ptr_patch idx=%zu (li=%zu e=%zu): got=%p expected=%p\n",
                         i, i / kME, i % kME, (const void*)got[i], (const void*)expected[i]);
            std::exit(1);
        }
    }
    ws.release();
    std::printf("[PASS] test_ptr_patch_coalesce_order (260 mixed ops + 40 cross-order insert/evict, 0 races)\n");
}

static void test_hc_mix_tiled_parity(cudaStream_t s) {
    constexpr int H = 5120, hc = 4, hcdim = H * hc;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_fn(24 * hcdim), h_scale = {0.5f, 0.7f, 0.6f}, h_base(24);
    for (float& v : h_fn) v = dist(rng);
    for (float& v : h_base) v = dist(rng) * 0.2f;

    float *d_fn = nullptr, *d_sc = nullptr, *d_bs = nullptr, *d_scr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fn, h_fn.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc, h_scale.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bs, h_base.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scr, 16ULL << 20));
    CHECK_CUDA(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_scale.data(), h_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bs, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int Ts[4] = {17, 69, 512, 4096};
    for (int ti = 0; ti < 4; ++ti) {
        const int T = Ts[ti];
        std::vector<float> hh(static_cast<size_t>(T) * hcdim);
        for (float& v : hh) v = dist(rng);
        float *d_h = nullptr, *d_p0 = nullptr, *d_o0 = nullptr, *d_c0 = nullptr;
        float *d_p1 = nullptr, *d_o1 = nullptr, *d_c1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_h, hh.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_p0, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_o0, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c0, T * hc * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_p1, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_o1, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c1, T * hc * hc * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Reference: d_mix_scratch=nullptr -> direct k_dsv41_hc_mix_split
        launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p0, d_o0, d_c0, s, nullptr);
        // Fast T-tiled path: d_mix_scratch=d_scr
        launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p1, d_o1, d_c1, s, d_scr);
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto max_diff_buf = [&](const float* a, const float* b, size_t n) {
            std::vector<float> ha(n), hb(n);
            CHECK_CUDA(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
            float md = 0.0f;
            for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(ha[i] - hb[i]));
            return md;
        };
        const float dp = max_diff_buf(d_p0, d_p1, static_cast<size_t>(T) * hc);
        const float do_ = max_diff_buf(d_o0, d_o1, static_cast<size_t>(T) * hc);
        const float dc = max_diff_buf(d_c0, d_c1, static_cast<size_t>(T) * hc * hc);
        const float md = std::max(dp, std::max(do_, dc));
        if (md > 5e-5f) {
            std::fprintf(stderr, "FAIL hc_mix_tiled T=%d max_diff=%.3e\n", T, md);
            std::exit(1);
        }
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        const int reps = (T >= 4096) ? 5 : 20;
        cudaEventRecord(e0, s);
        for (int r = 0; r < reps; ++r)
            launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p0, d_o0, d_c0, s, nullptr);
        cudaEventRecord(e1, s);
        for (int r = 0; r < reps; ++r)
            launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p1, d_o1, d_c1, s, d_scr);
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_fast = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_fast, e1, e2);
        std::printf("[PASS] test_hc_mix_tiled T=%4d max_diff=%.2e | ref=%.3fms -> tiled=%.3fms (%.2fx)\n",
                    T, md, ms_ref / reps, ms_fast / reps, ms_ref / std::max(1e-4f, ms_fast));
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cudaFree(d_h); cudaFree(d_p0); cudaFree(d_o0); cudaFree(d_c0);
        cudaFree(d_p1); cudaFree(d_o1); cudaFree(d_c1);
    }
    cudaFree(d_fn); cudaFree(d_sc); cudaFree(d_bs); cudaFree(d_scr);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreate(&s));
    test_ragged_ring_backup_restore(s);
    test_ragged_sparse_attn_parity(s);
    test_flat_moe_resolve_t32(s);
    test_ptr_patch_coalesce_order(s);
    test_hc_mix_tiled_parity(s);
    CHECK_CUDA(cudaStreamDestroy(s));
    std::printf("ALL C07 RAGGED KERNEL TESTS PASSED!\n");
    return 0;
}
