// GPU parity / recall tests for NEFON_QSA_IDX_INT8 (symmetric per-block INT8 indexer keys).
//
// Links nefon_core and only uses the exported hooks declared in kernel_contract.cuh:
//   hf::test_qsa_idx_quantize_i8  FP16 pooled keys -> INT8 keys + per-block half scales
//   hf::test_qsa_idx_score_i8     production INT8 scorer dispatch (MF warp kernel for
//                                M <= 8, generic kernel otherwise), exact causal mask
// The FP16 reference is computed on the CPU from the same host data, so the test is
// independent of any other GPU kernel.

#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int IDX_DIM = 128;
constexpr float INV_SQRT128 = 0.08838834764831845f;

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what, const char* detail = "") {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s %s\n", what, detail);
    }
}

void cuda_ok(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::printf("  FAIL %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
        std::exit(1);
    }
}

template <typename T>
T* alloc_device(size_t count) {
    void* ptr = nullptr;
    cuda_ok(cudaMalloc(&ptr, (count == 0 ? 1 : count) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(ptr);
}

template <typename T>
void free_device(T* ptr) {
    if (ptr != nullptr) cuda_ok(cudaFree(ptr), "cudaFree");
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (src.empty()) return;
    cuda_ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (dst.empty()) return;
    cuda_ok(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
}

// Skewed / gaussian indexer key or query: gaussian noise with a decaying per-dim
// envelope plus sparse large-magnitude dims, which resembles trained indexer heads.
void fill_skewed(std::vector<float>& v, size_t count, std::mt19937& rng, float gain) {
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    v.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const int d = static_cast<int>(i % IDX_DIM);
        const float envelope = 0.35f + std::exp(-static_cast<float>(d) / 40.0f);
        const float outlier = ((d % 16) == 0) ? 2.5f : 1.0f;
        v[i] = gain * gauss(rng) * envelope * outlier;
    }
}

// CPU FP16 key reference: Score(m, blk) = sum_h relu(dot(q[m,h], k[blk])) / sqrt(128),
// with the exact causal mask used by every QSA indexer scorer.
std::vector<float> reference_scores(const std::vector<float>& q,
                                    const std::vector<half>& keys,
                                    int M, int num_blocks, int score_stride, int past_len) {
    std::vector<float> out(static_cast<size_t>(M) * score_stride, -1e30f);
    for (int m = 0; m < M; ++m) {
        const int nb_q = (past_len + m + 1) >> 2;
        for (int b = 0; b < num_blocks; ++b) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < 4; ++h) {
                const float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * IDX_DIM;
                const half* kh = keys.data() + static_cast<size_t>(b) * IDX_DIM;
                float acc = 0.0f;
                for (int d = 0; d < IDX_DIM; ++d) acc += qh[d] * __half2float(kh[d]);
                s[h] = acc;
            }
            const size_t idx = static_cast<size_t>(m) * score_stride + b;
            out[idx] = (b >= nb_q)
                ? -1e30f
                : (std::fmax(s[0], 0.0f) + std::fmax(s[1], 0.0f) + std::fmax(s[2], 0.0f) + std::fmax(s[3], 0.0f)) * INV_SQRT128;
        }
    }
    return out;
}

int run_case(int M, int num_blocks, int seed) {
    const int score_stride = num_blocks;
    const int past_len = num_blocks * 4 - M; // ~all blocks visible, a few future blocks masked
    const int total_blks = (past_len + M) >> 2;
    std::printf("[case] M=%d num_blocks=%d past_len=%d\n", M, num_blocks, past_len);

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::vector<float> h_q;
    fill_skewed(h_q, static_cast<size_t>(M) * 4 * IDX_DIM, rng, 1.0f);
    std::vector<float> h_keys_f32;
    fill_skewed(h_keys_f32, static_cast<size_t>(num_blocks) * IDX_DIM, rng, 0.8f);
    // Per-block magnitude spread (log-normal): trained indexer pools are heavy tailed,
    // a few blocks dominate, which is what makes Top-512 selection well separated.
    std::normal_distribution<float> block_log(0.0f, 0.8f);
    for (int b = 0; b < num_blocks; ++b) {
        const float gain = std::exp(block_log(rng));
        for (int d = 0; d < IDX_DIM; ++d) h_keys_f32[static_cast<size_t>(b) * IDX_DIM + d] *= gain;
    }
    std::vector<half> h_keys(static_cast<size_t>(num_blocks) * IDX_DIM);
    for (size_t i = 0; i < h_keys.size(); ++i) h_keys[i] = __float2half(h_keys_f32[i]);

    float* d_q = alloc_device<float>(h_q.size());
    half* d_keys = alloc_device<half>(h_keys.size());
    int8_t* d_keys_i8 = alloc_device<int8_t>(h_keys.size());
    half* d_scales = alloc_device<half>(static_cast<size_t>(num_blocks));
    float* d_scores = alloc_device<float>(static_cast<size_t>(M) * score_stride);
    upload(d_q, h_q);
    upload(d_keys, h_keys);

    hf::test_qsa_idx_quantize_i8(d_keys, d_keys_i8, d_scales, num_blocks, /*stream=*/0);
    cuda_ok(cudaGetLastError(), "quantize launch");
    cuda_ok(cudaDeviceSynchronize(), "quantize sync");

    std::vector<int8_t> h_keys_i8(h_keys.size());
    std::vector<half> h_scales(static_cast<size_t>(num_blocks));
    download(h_keys_i8, d_keys_i8);
    download(h_scales, d_scales);

    // 1. Quantization: scale == max_abs / 127 (clamped), dequant error <= scale / 2.
    float max_dequant_err = 0.0f;
    float max_err_over_scale = 0.0f;
    bool scale_ok = true;
    for (int b = 0; b < num_blocks; ++b) {
        float amax = 0.0f;
        for (int d = 0; d < IDX_DIM; ++d) amax = std::fmax(amax, std::fabs(__half2float(h_keys[static_cast<size_t>(b) * IDX_DIM + d])));
        const float sc = __half2float(h_scales[b]);
        if (!(sc >= 1e-6f) || std::fabs(sc - std::fmax(amax / 127.0f, 1e-6f)) > 1e-3f * sc) scale_ok = false;
        for (int d = 0; d < IDX_DIM; ++d) {
            const size_t i = static_cast<size_t>(b) * IDX_DIM + d;
            const float deq = static_cast<float>(h_keys_i8[i]) * sc;
            const float err = std::fabs(deq - __half2float(h_keys[i]));
            max_dequant_err = std::fmax(max_dequant_err, err);
            max_err_over_scale = std::fmax(max_err_over_scale, err / sc);
        }
    }
    check(scale_ok, "per-block scale == max_abs/127 (>= 1e-6)");
    // Symmetric int8 quantization error <= 0.5*scale, plus <= 127 * 0.5 * 2^-10 ~= 0.062*scale from FP16 scale rounding.
    check(max_err_over_scale <= 0.57f, "quantization error <= 0.5*scale + fp16 scale rounding");
    std::printf("  max dequant err %.6g (%.3f x scale)\n", double(max_dequant_err), double(max_err_over_scale));

    // 2. Scoring parity vs the CPU FP16 reference.
    hf::test_qsa_idx_score_i8(d_q, d_keys_i8, d_scales, d_scores, M, num_blocks, score_stride, past_len, /*stream=*/0);
    cuda_ok(cudaGetLastError(), "score launch");
    cuda_ok(cudaDeviceSynchronize(), "score sync");

    std::vector<float> h_scores(static_cast<size_t>(M) * score_stride, 0.0f);
    download(h_scores, d_scores);
    const std::vector<float> h_ref = reference_scores(h_q, h_keys, M, num_blocks, score_stride, past_len);

    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    double l2_err = 0.0, l2_ref = 0.0;
    long long n = 0;
    int mask_bad = 0;
    int finite_bad = 0;
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < total_blks; ++b) {
            const size_t i = static_cast<size_t>(m) * score_stride + b;
            const float a = h_scores[i];
            const float r = h_ref[i];
            if (r <= -1e20f) { // future block: must be exactly -1e30f
                if (a != -1e30f) ++mask_bad;
                continue;
            }
            if (a <= -1e20f) { ++mask_bad; continue; } // visible block wrongly masked
            if (!std::isfinite(a) || !std::isfinite(r)) { ++finite_bad; continue; }
            sum_a += a; sum_b += r; sum_aa += double(a) * a; sum_bb += double(r) * r; sum_ab += double(a) * r;
            l2_err += double(a - r) * (a - r);
            l2_ref += double(r) * r;
            ++n;
        }
    }
    const double cov = sum_ab - sum_a * sum_b / double(n);
    const double var_a = sum_aa - sum_a * sum_a / double(n);
    const double var_b = sum_bb - sum_b * sum_b / double(n);
    const double corr = (var_a > 0.0 && var_b > 0.0) ? cov / std::sqrt(var_a * var_b) : 0.0;
    const double rel_l2 = (l2_ref > 0.0) ? std::sqrt(l2_err / l2_ref) : 0.0;
    std::printf("  pearson=%.6f relL2=%.5f mask_bad=%d nonfinite=%d\n", corr, rel_l2, mask_bad, finite_bad);
    check(corr > 0.999, "Pearson correlation > 0.999");
    check(rel_l2 < 0.02, "relative L2 error < 2%");
    check(mask_bad == 0, "exact causal -1e30 mask");
    check(finite_bad == 0, "all scores finite");

    // 3. Top-512 block overlap recall vs FP16 reference (visible blocks only).
    int worst_hits = 512;
    double sum_recall = 0.0;
    int n_rows = 0;
    for (int m = 0; m < M; ++m) {
        const int nb_q = std::min((past_len + m + 1) >> 2, num_blocks);
        const int top_k = std::min(512, nb_q);
        if (top_k <= 0) continue;
        const float* row_a = h_scores.data() + static_cast<size_t>(m) * score_stride;
        const float* row_r = h_ref.data() + static_cast<size_t>(m) * score_stride;
        std::vector<int> ia(static_cast<size_t>(nb_q)), ir(static_cast<size_t>(nb_q));
        for (int b = 0; b < nb_q; ++b) { ia[b] = b; ir[b] = b; }
        auto by_score = [&](const float* row) {
            return [row](int x, int y) { return row[x] > row[y]; };
        };
        std::partial_sort(ia.begin(), ia.begin() + top_k, ia.end(), by_score(row_a));
        std::partial_sort(ir.begin(), ir.begin() + top_k, ir.end(), by_score(row_r));
        std::vector<uint8_t> is_ref(static_cast<size_t>(nb_q), 0);
        for (int i = 0; i < top_k; ++i) is_ref[static_cast<size_t>(ir[i])] = 1;
        int hits = 0;
        for (int i = 0; i < top_k; ++i) hits += is_ref[static_cast<size_t>(ia[i])];
        worst_hits = std::min(worst_hits, hits);
        sum_recall += double(hits) / double(top_k);
        ++n_rows;
    }
    const double mean_recall = (n_rows > 0) ? sum_recall / double(n_rows) : 0.0;
    const double recall = double(worst_hits) / 512.0;
    std::printf("  top-512 overlap worst %d/512 (%.2f%%), mean %.3f%%\n",
                worst_hits, recall * 100.0, mean_recall * 100.0);
    check(mean_recall >= 0.97, "Top-512 block overlap recall >= 97%");

    free_device(d_q);
    free_device(d_keys);
    free_device(d_keys_i8);
    free_device(d_scales);
    free_device(d_scores);
    return 0;
}

} // namespace

int main() {
    // Skewed/gaussian keys with M = 1, 4, 8 (warp kernels) and 16 (generic fallback),
    // over small and long-context block counts.
    run_case(1, 2048, 1);
    run_case(1, 16384, 2);
    run_case(4, 2048, 3);
    run_case(4, 16384, 4);
    run_case(8, 2048, 5);
    run_case(8, 16384, 6);
    run_case(16, 16384, 7);

    std::printf("[qsa_int8_indexer] %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
