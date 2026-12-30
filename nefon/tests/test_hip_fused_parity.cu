// GPU parity tests for the fused paths added by PR #20.
//
// Covered paths:
//   1. HC single-pass 4-stream RMSNorm vs the baseline kernel.
//   2. Multi-WHT pair launcher vs two separate launch_wht128_in_f16 calls.
//   3. GDN prefill fusions (fused conv1d+SiLU+WY norm-prep, scatter bypass,
//      multi-WHT pair, and fused out_proj WHT) vs the all-off baseline path,
//      including a non-multiple-of-64 M=70 tail chunk and non-zero conv state.
//   4. MTP norm + suh*WHT-128 vs unfused norm followed by launch_wht128_in_f16.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

namespace hf {

// Test-only entry points defined in the corresponding production translation units.
void test_launch_fp8_e4m3_codec_roundtrip(
    const float* in_f32,
    uint8_t* out_fp8,
    float* out_rt_f32,
    int n,
    cudaStream_t stream);

void test_launch_gated_residual_mix_m1_mode(
    bool use_dp4a,
    float* streams_f32,
    const GatedResidualWeights& gr,
    const float* y_prev_f32,
    const float* post_prev_f32,
    half* out_mixed_f16,
    float* out_post_f32,
    void* scratch,
    cudaStream_t stream);

void test_launch_gr_apply_rmsnorm_inject_4h(
    bool singlepass,
    float* streams,
    const float* y_prev,
    const float* post_prev,
    const half* norm_w_p1,
    const half* inject_w,
    half* normed_f16,
    float* out_post_f32,
    int M,
    cudaStream_t stream);

void test_launch_mtp_norm_hidden_flat(
    const float* streams_f32,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream);

void test_launch_mtp_norm_embed(
    const __nv_bfloat16* emb_bf16,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream);

void launch_gdn_forward_for_test(
    const half* x_f16,
    const GDNWeights& gdn,
    int gdn_ord,
    DualSlotRecurrentState& state,
    float* out_f32,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool bypass_scatter,
    bool fused_conv_norm,
    bool prefill_fused_wht,
    bool prefill_multi_wht);

} // namespace hf

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;       // 2048
constexpr int kHcFlat = ModelConfig::HC_FLAT_DIM;       // 8192
constexpr int kHcMult = ModelConfig::HC_MULT;           // 4
constexpr int kGdnQkv = ModelConfig::GDN_QKV_DIM;       // 8192
constexpr int kGdnV = ModelConfig::GDN_V_DIM;           // 4096

int g_pass = 0;
int g_fail = 0;

void check(bool condition, const char* label) {
    if (condition) {
        ++g_pass;
        std::printf("  [ok]   %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) const {
        if (!src.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void download(std::vector<T>& dst) const {
        if (!dst.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
};

struct CublasHandle {
    cublasHandle_t handle = nullptr;

    CublasHandle() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
    }
    ~CublasHandle() {
        if (handle != nullptr) (void)cublasDestroy(handle);
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
};

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

// Deterministic value in [-scale, +scale] from a linear index and salt.
float pattern_f(size_t i, uint32_t salt, float scale) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    x = hash_u32(x);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

std::vector<float> make_f32(size_t n, uint32_t salt, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = pattern_f(i, salt, scale);
    return v;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(pattern_f(i, salt, scale));
    return v;
}

uint16_t float_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__nv_bfloat16 make_bf16(float f) {
    const uint16_t bits = float_to_bf16_bits(f);
    __nv_bfloat16 v{};
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::vector<__nv_bfloat16> make_bf16(size_t n, uint32_t salt, float scale) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = make_bf16(pattern_f(i, salt, scale));
    return v;
}

std::vector<uint16_t> read_half_bits(const half* d_ptr, size_t n) {
    std::vector<uint16_t> bits(n);
    HF_CUDA_CHECK(cudaMemcpy(bits.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return bits;
}

float half_bits_to_float(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

struct ParityStats {
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++s.bit_diffs;
        const float diff = std::fabs(a[i] - b[i]);
        s.max_abs = std::max(s.max_abs, diff);
        s.max_rel = std::max(s.max_rel, diff / std::max(1.0f, std::fabs(b[i])));
    }
    return s;
}

ParityStats compare_half_bits(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ParityStats s;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++s.bit_diffs;
        const float fa = half_bits_to_float(a[i]);
        const float fb = half_bits_to_float(b[i]);
        const float diff = std::fabs(fa - fb);
        s.max_abs = std::max(s.max_abs, diff);
        s.max_rel = std::max(s.max_rel, diff / std::max(1.0f, std::fabs(fb)));
    }
    return s;
}

void check_parity(const char* label, const ParityStats& s, bool require_exact, float abs_tol, float rel_tol) {
    bool ok = (s.bit_diffs == 0);
    if (!ok && !require_exact) {
        ok = (s.max_abs <= abs_tol && s.max_rel <= rel_tol);
    }
    check(ok, label);
    if (!ok) {
        std::printf("         bit_diffs=%zu max_abs=%.6g max_rel=%.6g\n", s.bit_diffs, s.max_abs, s.max_rel);
    }
}

void test_hc_singlepass_parity() {
    std::printf("[Test 1] HC single-pass 4-stream RMSNorm parity\n");
    cudaStream_t stream = nullptr;
    constexpr int kMValues[] = {1, 4, 64};

    for (int M : kMValues) {
        std::vector<half> h_norm_w(kHcMult * kHidden);
        for (size_t i = 0; i < h_norm_w.size(); ++i) {
            h_norm_w[i] = __float2half_rn(1.0f + pattern_f(i, 101u, 0.25f));
        }
        DeviceBuffer<half> d_norm_w(h_norm_w.size());
        d_norm_w.upload(h_norm_w);

        for (int mode = 0; mode < 2; ++mode) {
            const bool with_y_inj = (mode == 0);
            const size_t n_streams = static_cast<size_t>(M) * kHcMult * kHidden;
            const std::vector<float> h_streams_init = make_f32(n_streams, 111u, 0.25f);

            DeviceBuffer<float> d_streams_base(n_streams);
            DeviceBuffer<float> d_streams_sp(n_streams);
            d_streams_base.upload(h_streams_init);
            d_streams_sp.upload(h_streams_init);

            std::vector<float> h_y_prev;
            std::vector<float> h_post_prev;
            std::vector<half> h_inject;
            if (with_y_inj) {
                h_y_prev = make_f32(static_cast<size_t>(M) * kHidden, 121u, 0.2f);
                h_post_prev = make_f32(static_cast<size_t>(M) * kHcMult, 131u, 0.5f);
                h_inject = make_f16(static_cast<size_t>(kHcMult) * kHcFlat, 141u, 0.15f);
            }
            DeviceBuffer<float> d_y_prev(with_y_inj ? static_cast<size_t>(M) * kHidden : 1);
            DeviceBuffer<float> d_post_prev(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);
            DeviceBuffer<half> d_inject(with_y_inj ? static_cast<size_t>(kHcMult) * kHcFlat : 1);
            if (with_y_inj) {
                d_y_prev.upload(h_y_prev);
                d_post_prev.upload(h_post_prev);
                d_inject.upload(h_inject);
            }

            const size_t n_normed = static_cast<size_t>(M) * kHcFlat;
            DeviceBuffer<half> d_normed_base(n_normed);
            DeviceBuffer<half> d_normed_sp(n_normed);
            DeviceBuffer<float> d_post_base(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);
            DeviceBuffer<float> d_post_sp(with_y_inj ? static_cast<size_t>(M) * kHcMult : 1);

            const float* y_ptr = with_y_inj ? d_y_prev.ptr : nullptr;
            const float* post_prev_ptr = with_y_inj ? d_post_prev.ptr : nullptr;
            const half* inject_ptr = with_y_inj ? d_inject.ptr : nullptr;
            float* post_base_ptr = with_y_inj ? d_post_base.ptr : nullptr;
            float* post_sp_ptr = with_y_inj ? d_post_sp.ptr : nullptr;

            test_launch_gr_apply_rmsnorm_inject_4h(
                false, d_streams_base.ptr, y_ptr, post_prev_ptr, d_norm_w.ptr, inject_ptr,
                d_normed_base.ptr, post_base_ptr, M, stream);
            test_launch_gr_apply_rmsnorm_inject_4h(
                true, d_streams_sp.ptr, y_ptr, post_prev_ptr, d_norm_w.ptr, inject_ptr,
                d_normed_sp.ptr, post_sp_ptr, M, stream);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> out_streams_base(n_streams), out_streams_sp(n_streams);
            d_streams_base.download(out_streams_base);
            d_streams_sp.download(out_streams_sp);
            const auto streams_stats = compare_f32(out_streams_base, out_streams_sp);
            const auto normed_stats = compare_half_bits(
                read_half_bits(d_normed_base.ptr, n_normed),
                read_half_bits(d_normed_sp.ptr, n_normed));

            char label[160];
            std::snprintf(label, sizeof(label), "HC RMS4 M=%d (%s) streams",
                          M, with_y_inj ? "y_prev+inject" : "no-y_prev/no-inject");
            check_parity(label, streams_stats, false, 1e-5f, 1e-5f);
            std::snprintf(label, sizeof(label), "HC RMS4 M=%d (%s) normed_f16",
                          M, with_y_inj ? "y_prev+inject" : "no-y_prev/no-inject");
            check_parity(label, normed_stats, false, 1e-5f, 1e-5f);

            if (with_y_inj) {
                std::vector<float> post_base(static_cast<size_t>(M) * kHcMult);
                std::vector<float> post_sp(static_cast<size_t>(M) * kHcMult);
                d_post_base.download(post_base);
                d_post_sp.download(post_sp);
                const auto post_stats = compare_f32(post_base, post_sp);
                std::snprintf(label, sizeof(label), "HC RMS4 M=%d post_gate", M);
                check_parity(label, post_stats, false, 1e-5f, 1e-5f);
            }
        }
    }
}

void test_multi_wht_pair_parity() {
    std::printf("[Test 2] Multi-WHT pair vs two launch_wht128_in_f16 calls\n");
    cudaStream_t stream = nullptr;
    constexpr int kK = kHidden;
    constexpr int kMValues[] = {16, 64, 128};

    for (int M : kMValues) {
        const size_t elems = static_cast<size_t>(M) * kK;
        const std::vector<half> h_x = make_f16(elems, 201u, 0.5f);
        const std::vector<half> h_suh0 = make_f16(kK, 211u, 1.0f);
        const std::vector<half> h_suh1 = make_f16(kK, 221u, 1.0f);

        DeviceBuffer<half> d_x(elems);
        DeviceBuffer<half> d_suh0(kK);
        DeviceBuffer<half> d_suh1(kK);
        d_x.upload(h_x);
        d_suh0.upload(h_suh0);
        d_suh1.upload(h_suh1);

        DeviceBuffer<half> d_pair(2 * elems);
        DeviceBuffer<half> d_ref0(elems);
        DeviceBuffer<half> d_ref1(elems);

        launch_wht128_in_multi_f16_pair(d_x.ptr, d_suh0.ptr, d_suh1.ptr, d_pair.ptr, M, kK, stream);
        launch_wht128_in_f16(d_x.ptr, d_suh0.ptr, d_ref0.ptr, M, kK, stream);
        launch_wht128_in_f16(d_x.ptr, d_suh1.ptr, d_ref1.ptr, M, kK, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        const std::vector<uint16_t> pair_bits = read_half_bits(d_pair.ptr, 2 * elems);
        const std::vector<uint16_t> ref0_bits = read_half_bits(d_ref0.ptr, elems);
        const std::vector<uint16_t> ref1_bits = read_half_bits(d_ref1.ptr, elems);
        const std::vector<uint16_t> pair0(pair_bits.begin(), pair_bits.begin() + elems);
        const std::vector<uint16_t> pair1(pair_bits.begin() + elems, pair_bits.end());

        char label[128];
        std::snprintf(label, sizeof(label), "multi-WHT pair M=%d projection 0", M);
        const auto s0 = compare_half_bits(pair0, ref0_bits);
        check_parity(label, s0, true, 0.0f, 0.0f);
        std::snprintf(label, sizeof(label), "multi-WHT pair M=%d projection 1", M);
        const auto s1 = compare_half_bits(pair1, ref1_bits);
        check_parity(label, s1, true, 0.0f, 0.0f);
    }
}

void test_mtp_norm_wht_parity() {
    std::printf("[Test 3] MTP fused norm + suh*WHT-128 parity\n");
    cudaStream_t stream = nullptr;
    constexpr int kMValues[] = {1, 4, 17};

    for (int M : kMValues) {
        const size_t n_streams = static_cast<size_t>(M) * kHcFlat;
        const size_t n_hidden_out = n_streams;
        const size_t n_embed = static_cast<size_t>(M) * kHidden;

        const std::vector<float> h_streams = make_f32(n_streams, 301u, 0.5f);
        std::vector<float> h_norm_hidden(kHcFlat);
        for (size_t i = 0; i < h_norm_hidden.size(); ++i) {
            h_norm_hidden[i] = 1.0f + pattern_f(i, 311u, 0.25f);
        }
        const std::vector<__nv_bfloat16> h_embed = make_bf16(n_embed, 321u, 0.5f);
        std::vector<float> h_norm_embed(kHidden);
        for (size_t i = 0; i < h_norm_embed.size(); ++i) {
            h_norm_embed[i] = 1.0f + pattern_f(i, 331u, 0.25f);
        }
        const std::vector<half> h_suh_hidden = make_f16(kHidden, 341u, 1.0f);
        const std::vector<half> h_suh_embed = make_f16(kHidden, 351u, 1.0f);

        DeviceBuffer<float> d_streams(n_streams);
        DeviceBuffer<float> d_norm_hidden(kHcFlat);
        DeviceBuffer<float> d_norm_embed(kHidden);
        DeviceBuffer<__nv_bfloat16> d_embed(n_embed);
        DeviceBuffer<half> d_suh_hidden(kHidden);
        DeviceBuffer<half> d_suh_embed(kHidden);
        d_streams.upload(h_streams);
        d_norm_hidden.upload(h_norm_hidden);
        d_norm_embed.upload(h_norm_embed);
        d_embed.upload(h_embed);
        d_suh_hidden.upload(h_suh_hidden);
        d_suh_embed.upload(h_suh_embed);

        DeviceBuffer<half> d_hidden_fused(n_hidden_out);
        DeviceBuffer<half> d_hidden_unfused(n_hidden_out);
        DeviceBuffer<half> d_hidden_ref(n_hidden_out);
        DeviceBuffer<half> d_embed_fused(n_embed);
        DeviceBuffer<half> d_embed_unfused(n_embed);
        DeviceBuffer<half> d_embed_ref(n_embed);

        test_launch_mtp_norm_hidden_flat(
            d_streams.ptr, d_norm_hidden.ptr, d_suh_hidden.ptr, d_hidden_fused.ptr, M, stream);
        test_launch_mtp_norm_hidden_flat(
            d_streams.ptr, d_norm_hidden.ptr, nullptr, d_hidden_unfused.ptr, M, stream);
        launch_wht128_in_f16(
            d_hidden_unfused.ptr, d_suh_hidden.ptr, d_hidden_ref.ptr, M * kHcMult, kHidden, stream);

        test_launch_mtp_norm_embed(
            d_embed.ptr, d_norm_embed.ptr, d_suh_embed.ptr, d_embed_fused.ptr, M, stream);
        test_launch_mtp_norm_embed(
            d_embed.ptr, d_norm_embed.ptr, nullptr, d_embed_unfused.ptr, M, stream);
        launch_wht128_in_f16(
            d_embed_unfused.ptr, d_suh_embed.ptr, d_embed_ref.ptr, M, kHidden, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        char label[128];
        std::snprintf(label, sizeof(label), "MTP hidden norm+WHT M=%d", M);
        const auto hidden_stats = compare_half_bits(
            read_half_bits(d_hidden_fused.ptr, n_hidden_out),
            read_half_bits(d_hidden_ref.ptr, n_hidden_out));
        check_parity(label, hidden_stats, true, 0.0f, 0.0f);

        std::snprintf(label, sizeof(label), "MTP embed norm+WHT M=%d", M);
        const auto embed_stats = compare_half_bits(
            read_half_bits(d_embed_fused.ptr, n_embed),
            read_half_bits(d_embed_ref.ptr, n_embed));
        check_parity(label, embed_stats, true, 0.0f, 0.0f);
    }
}

size_t exl3_trellis_words(int K, int N, int bits) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
           static_cast<size_t>(16 * bits);
}

std::vector<uint16_t> make_trellis(size_t words, uint32_t salt) {
    std::vector<uint16_t> v(words);
    for (size_t i = 0; i < words; ++i) {
        const uint32_t x = hash_u32(static_cast<uint32_t>(i) * 2654435761u + salt * 97u);
        v[i] = static_cast<uint16_t>(x >> 16);
    }
    return v;
}

void test_gdn_prefill_fusion_parity() {
    std::printf("[Test 4] GDN prefill fusion parity (M=70, non-zero conv_state_in)\n");
    cudaStream_t stream = nullptr;
    constexpr int kM = 70;
    constexpr int kBits = 6;

    // Synthetic 6-bpw GDN projections.
    const size_t qkv_words = exl3_trellis_words(kHidden, kGdnQkv, kBits);
    const size_t z_words = exl3_trellis_words(kHidden, kGdnV, kBits);
    const size_t out_words = exl3_trellis_words(kGdnV, kHidden, kBits);

    DeviceBuffer<uint16_t> d_qkv_tr(qkv_words);
    DeviceBuffer<uint16_t> d_z_tr(z_words);
    DeviceBuffer<uint16_t> d_out_tr(out_words);
    d_qkv_tr.upload(make_trellis(qkv_words, 401u));
    d_z_tr.upload(make_trellis(z_words, 402u));
    d_out_tr.upload(make_trellis(out_words, 403u));

    DeviceBuffer<half> d_qkv_suh(kHidden);
    DeviceBuffer<half> d_qkv_svh(kGdnQkv);
    DeviceBuffer<half> d_z_suh(kHidden);
    DeviceBuffer<half> d_z_svh(kGdnV);
    DeviceBuffer<half> d_out_suh(kGdnV);
    DeviceBuffer<half> d_out_svh(kHidden);
    d_qkv_suh.upload(make_f16(kHidden, 411u, 0.5f));
    d_qkv_svh.upload(make_f16(kGdnQkv, 412u, 0.5f));
    d_z_suh.upload(make_f16(kHidden, 413u, 0.5f));
    d_z_svh.upload(make_f16(kGdnV, 414u, 0.5f));
    d_out_suh.upload(make_f16(kGdnV, 415u, 0.5f));
    d_out_svh.upload(make_f16(kHidden, 416u, 0.5f));

    GDNWeights gdn{};
    gdn.in_proj_qkv.trellis = d_qkv_tr.ptr;
    gdn.in_proj_qkv.suh = d_qkv_suh.ptr;
    gdn.in_proj_qkv.svh = d_qkv_svh.ptr;
    gdn.in_proj_qkv.in_features = kHidden;
    gdn.in_proj_qkv.out_features = kGdnQkv;
    gdn.in_proj_qkv.bits = kBits;

    gdn.in_proj_z.trellis = d_z_tr.ptr;
    gdn.in_proj_z.suh = d_z_suh.ptr;
    gdn.in_proj_z.svh = d_z_svh.ptr;
    gdn.in_proj_z.in_features = kHidden;
    gdn.in_proj_z.out_features = kGdnV;
    gdn.in_proj_z.bits = kBits;

    gdn.out_proj.trellis = d_out_tr.ptr;
    gdn.out_proj.suh = d_out_suh.ptr;
    gdn.out_proj.svh = d_out_svh.ptr;
    gdn.out_proj.in_features = kGdnV;
    gdn.out_proj.out_features = kHidden;
    gdn.out_proj.bits = kBits;

    DeviceBuffer<half> d_in_a(32 * kHidden);
    DeviceBuffer<half> d_in_b(32 * kHidden);
    DeviceBuffer<float> d_a_log(32);
    DeviceBuffer<float> d_dt_bias(32);
    DeviceBuffer<half> d_conv_w(kGdnQkv * ModelConfig::GDN_CONV_K);
    DeviceBuffer<float> d_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    d_in_a.upload(make_f16(32 * kHidden, 421u, 0.12f));
    d_in_b.upload(make_f16(32 * kHidden, 422u, 0.12f));

    std::vector<float> h_a_log(32), h_dt_bias(32), h_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    for (int i = 0; i < 32; ++i) {
        h_a_log[i] = -2.0f + 0.02f * static_cast<float>(i);
        h_dt_bias[i] = pattern_f(static_cast<size_t>(i), 423u, 0.1f);
    }
    for (int i = 0; i < ModelConfig::GDN_K_HEAD_DIM; ++i) {
        h_norm_w[i] = 1.0f + pattern_f(static_cast<size_t>(i), 424u, 0.25f);
    }
    d_a_log.upload(h_a_log);
    d_dt_bias.upload(h_dt_bias);
    d_norm_w.upload(h_norm_w);
    d_conv_w.upload(make_f16(kGdnQkv * ModelConfig::GDN_CONV_K, 425u, 0.08f));

    gdn.in_proj_a = d_in_a.ptr;
    gdn.in_proj_b = d_in_b.ptr;
    gdn.a_log = d_a_log.ptr;
    gdn.dt_bias = d_dt_bias.ptr;
    gdn.conv1d = d_conv_w.ptr;
    gdn.norm = d_norm_w.ptr;

    DeviceBuffer<half> d_x(static_cast<size_t>(kM) * kHidden);
    d_x.upload(make_f16(static_cast<size_t>(kM) * kHidden, 431u, 0.2f));

    const size_t state_elems = DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    const size_t conv_elems = DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
    const std::vector<float> h_state_init = make_f32(state_elems, 441u, 0.05f);
    const std::vector<half> h_conv_init = make_f16(conv_elems, 442u, 0.1f);

    std::vector<uint16_t> conv_init_bits(conv_elems);
    std::memcpy(conv_init_bits.data(), h_conv_init.data(), conv_elems * sizeof(uint16_t));
    bool conv_init_nonzero = false;
    for (uint16_t bits : conv_init_bits) {
        if (half_bits_to_float(bits) != 0.0f) {
            conv_init_nonzero = true;
            break;
        }
    }
    check(conv_init_nonzero, "GDN test starts from non-zero conv_state_in");

    DeviceBuffer<float> d_state_base(state_elems);
    DeviceBuffer<float> d_state_fused(state_elems);
    DeviceBuffer<half> d_conv_base(conv_elems);
    DeviceBuffer<half> d_conv_fused(conv_elems);
    d_state_base.upload(h_state_init);
    d_state_fused.upload(h_state_init);
    d_conv_base.upload(h_conv_init);
    d_conv_fused.upload(h_conv_init);

    const size_t out_elems = static_cast<size_t>(kM) * kHidden;
    DeviceBuffer<float> d_out_base(out_elems);
    DeviceBuffer<float> d_out_fused(out_elems);
    DeviceBuffer<uint8_t> d_scratch(340ULL << 20);

    CublasHandle cublas;

    DualSlotRecurrentState st_base{};
    st_base.gdn_state[0] = d_state_base.ptr;
    st_base.gdn_state[1] = d_state_base.ptr;
    st_base.gdn_conv[0] = d_conv_base.ptr;
    st_base.gdn_conv[1] = d_conv_base.ptr;
    st_base.committed = 0;
    st_base.working = 1;

    DualSlotRecurrentState st_fused{};
    st_fused.gdn_state[0] = d_state_fused.ptr;
    st_fused.gdn_state[1] = d_state_fused.ptr;
    st_fused.gdn_conv[0] = d_conv_fused.ptr;
    st_fused.gdn_conv[1] = d_conv_fused.ptr;
    st_fused.committed = 0;
    st_fused.working = 1;

    // Baseline: all four prefill fusions disabled.
    launch_gdn_forward_for_test(
        d_x.ptr, gdn, 0, st_base, d_out_base.ptr, d_scratch.ptr, cublas.handle, kM, stream,
        /*bypass_scatter=*/false, /*fused_conv_norm=*/false,
        /*prefill_fused_wht=*/false, /*prefill_multi_wht=*/false);

    // Fused: all four prefill fusions enabled.
    launch_gdn_forward_for_test(
        d_x.ptr, gdn, 0, st_fused, d_out_fused.ptr, d_scratch.ptr, cublas.handle, kM, stream,
        /*bypass_scatter=*/true, /*fused_conv_norm=*/true,
        /*prefill_fused_wht=*/true, /*prefill_multi_wht=*/true);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> out_base(out_elems), out_fused(out_elems);
    d_out_base.download(out_base);
    d_out_fused.download(out_fused);
    const auto out_stats = compare_f32(out_base, out_fused);
    check_parity("GDN prefill fused out_f32 vs baseline", out_stats, false, 1e-5f, 1e-5f);

    const std::vector<uint16_t> conv_base = read_half_bits(d_conv_base.ptr, conv_elems);
    const std::vector<uint16_t> conv_fused = read_half_bits(d_conv_fused.ptr, conv_elems);
    const auto conv_stats = compare_half_bits(conv_base, conv_fused);
    check_parity("GDN prefill updated conv_out vs baseline", conv_stats, true, 0.0f, 0.0f);

    check(conv_fused != conv_init_bits, "GDN prefill deferred tail conv update changed conv_out");

    std::vector<float> state_base(state_elems), state_fused(state_elems);
    d_state_base.download(state_base);
    d_state_fused.download(state_fused);
    const auto state_stats = compare_f32(state_base, state_fused);
    check_parity("GDN prefill updated gdn_state vs baseline", state_stats, false, 1e-5f, 1e-5f);
}

// Test 5: Block-scaled FP8 E4M3FN codec + 4-stream HyperConnections parity (Issue #28)
float ref_fp8_e4m3_decode(uint8_t b) {
    const bool neg = (b & 0x80u) != 0u;
    const int e = (b >> 3) & 0x0F;
    const int m = b & 0x07;
    if (e == 15 && m == 7) return std::nanf("");
    float v = (e == 0) ? (static_cast<float>(m) / 512.0f)
                       : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return neg ? -v : v;
}

void test_hc_fp8_streams_parity() {
    std::printf("[Test 5] Block-scaled FP8 E4M3FN codec & HC residual stream parity\n");
    cudaStream_t stream = nullptr;
    CublasHandle cublas;

    // 5a. Exhaustive 254 finite E4M3FN codepoints round-trip exact bit-for-bit + saturation bounds.
    {
        std::vector<float> in_vals;
        std::vector<uint8_t> exp_codes;
        for (int b = 0; b < 256; ++b) {
            if ((b & 0x7F) == 0x7F) continue; // skip NaN
            in_vals.push_back(ref_fp8_e4m3_decode(static_cast<uint8_t>(b)));
            exp_codes.push_back(static_cast<uint8_t>(b));
        }
        // Add saturation and zero edge cases (keep even length for x2 codec)
        in_vals.push_back(1000.0f);  exp_codes.push_back(0x7Eu);
        in_vals.push_back(-1000.0f); exp_codes.push_back(0xFEu);

        const int n = static_cast<int>(in_vals.size());
        DeviceBuffer<float> d_in(n), d_rt(n);
        DeviceBuffer<uint8_t> d_fp8(n);
        d_in.upload(in_vals);
        test_launch_fp8_e4m3_codec_roundtrip(d_in.ptr, d_fp8.ptr, d_rt.ptr, n, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> got_codes(n);
        std::vector<float> got_rt(n);
        d_fp8.download(got_codes);
        d_rt.download(got_rt);

        int code_mismatches = 0;
        int val_mismatches = 0;
        for (int i = 0; i < n; ++i) {
            if (got_codes[i] != exp_codes[i]) ++code_mismatches;
            const float expected_rt = ref_fp8_e4m3_decode(exp_codes[i]);
            if (got_rt[i] != expected_rt) ++val_mismatches;
        }
        check(code_mismatches == 0 && val_mismatches == 0,
              "FP8 E4M3FN exhaustive 254 finite codepoints + saturation exact round-trip");
    }

    // 5b. Pack/unpack block-128 fidelity and launch_gated_residual_mix_fp8 vs FP32 baseline across M=1,4,64.
    constexpr int kMValues[] = {1, 4, 64};
    constexpr int kRank = ModelConfig::HC_RANK;
    const auto norm_w_h  = make_f16(kHcFlat, 501, 0.25f);
    std::vector<half> norm_w_p1_h(kHcFlat);
    for (int i = 0; i < kHcFlat; ++i) norm_w_p1_h[i] = __float2half_rn(1.0f + __half2float(norm_w_h[i]));
    const auto down_h   = make_f16(static_cast<size_t>(kRank) * kHcFlat, 502, 0.04f);
    const auto up_h     = make_f16(static_cast<size_t>(kHcFlat) * kRank, 503, 0.04f);
    const auto inject_h = make_f16(static_cast<size_t>(kHcMult) * kHcFlat, 504, 0.04f);

    DeviceBuffer<half> d_norm(kHcFlat), d_down(down_h.size()), d_up(up_h.size()), d_inj(inject_h.size());
    d_norm.upload(norm_w_p1_h);
    d_down.upload(down_h);
    d_up.upload(up_h);
    d_inj.upload(inject_h);

    DeviceBuffer<int8_t> d_down_i8(down_h.size()), d_up_i8(up_h.size());
    DeviceBuffer<float>  d_down_sc(kRank * 4), d_up_sc(kHcFlat);
    launch_quantize_hc_f16_to_i8(d_down.ptr, d_down_i8.ptr, d_down_sc.ptr, kRank * 4, kHidden, stream);
    launch_quantize_hc_f16_to_i8(d_up.ptr, d_up_i8.ptr, d_up_sc.ptr, kHcFlat, kRank, stream);

    GatedResidualWeights gr{};
    gr.hc_norm_plus1 = d_norm.ptr;
    gr.down          = d_down.ptr;
    gr.up            = d_up.ptr;
    gr.inject        = d_inj.ptr;
    gr.down_i8       = d_down_i8.ptr;
    gr.down_scale    = d_down_sc.ptr;
    gr.up_i8         = d_up_i8.ptr;
    gr.up_scale      = d_up_sc.ptr;
    gr.has_inject    = true;

    DeviceBuffer<uint8_t> d_scratch(192ULL << 20);

    struct ModeSpec {
        HcStreamMode mode;
        const char* name;
        size_t elem_bytes;
        double min_pack_cos;
        double min_mix_cos;
    };
    const ModeSpec specs[] = {
        {HcStreamMode::INT8_B128, "INT8_B128", 1, 0.9999, 0.9995},
        {HcStreamMode::FP8_E4M3,  "FP8_E4M3",  1, 0.9990, 0.9980},
        {HcStreamMode::FP16,      "FP16",      2, 0.99999, 0.9995},
    };

    for (const auto& sp : specs) {
        for (int M : kMValues) {
            const size_t s_elems = static_cast<size_t>(M) * kHcFlat;
            const size_t g_elems = static_cast<size_t>(M) * kHcMult * HcFp8Streams::NUM_GROUPS;
            const auto s_init = make_f32(s_elems, 600 + M, 1.5f);
            const auto y_prev = make_f32(static_cast<size_t>(M) * kHidden, 610 + M, 0.35f);
            const auto p_prev = make_f32(static_cast<size_t>(M) * kHcMult, 620 + M, 0.8f);

            DeviceBuffer<float> d_s_ref(s_elems), d_s_rt(s_elems), d_y(y_prev.size()), d_p(p_prev.size());
            DeviceBuffer<uint8_t> d_fp8_data(s_elems * sp.elem_bytes);
            DeviceBuffer<half> d_fp8_sc(g_elems);
            DeviceBuffer<half> d_mix_ref(static_cast<size_t>(M) * kHidden);
            DeviceBuffer<half> d_mix_fp8(static_cast<size_t>(M) * kHidden);
            DeviceBuffer<float> d_post_ref(static_cast<size_t>(M) * kHcMult);
            DeviceBuffer<float> d_post_fp8(static_cast<size_t>(M) * kHcMult);

            d_s_ref.upload(s_init);
            d_y.upload(y_prev);
            d_p.upload(p_prev);

            HcFp8Streams fp8{d_fp8_data.ptr, (sp.mode == HcStreamMode::FP16) ? nullptr : d_fp8_sc.ptr, sp.mode};
            launch_pack_streams_f32_to_fp8(d_s_ref.ptr, fp8, M, stream);
            launch_unpack_streams_fp8_to_f32(fp8, d_s_rt.ptr, M, stream);

            launch_gated_residual_mix(
                d_s_ref.ptr, gr, d_y.ptr, d_p.ptr,
                d_mix_ref.ptr, d_post_ref.ptr, d_scratch.ptr, cublas.handle, M, stream);
            launch_gated_residual_mix_fp8(
                fp8, gr, d_y.ptr, d_p.ptr,
                d_mix_fp8.ptr, d_post_fp8.ptr, d_scratch.ptr, cublas.handle, M, stream);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> s_rt(s_elems), post_ref(M * kHcMult), post_fp8(M * kHcMult);
            d_s_rt.download(s_rt);
            d_post_ref.download(post_ref);
            d_post_fp8.download(post_fp8);
            const auto mix_ref_b = read_half_bits(d_mix_ref.ptr, static_cast<size_t>(M) * kHidden);
            const auto mix_fp8_b = read_half_bits(d_mix_fp8.ptr, static_cast<size_t>(M) * kHidden);

            double dot_s = 0.0, na_s = 0.0, nb_s = 0.0;
            for (size_t i = 0; i < s_elems; ++i) {
                dot_s += double(s_init[i]) * double(s_rt[i]);
                na_s  += double(s_init[i]) * double(s_init[i]);
                nb_s  += double(s_rt[i]) * double(s_rt[i]);
            }
            const double cos_s = dot_s / (std::sqrt(na_s * nb_s) + 1e-12);

            double dot_m = 0.0, na_m = 0.0, nb_m = 0.0;
            for (size_t i = 0; i < mix_ref_b.size(); ++i) {
                const double a = half_bits_to_float(mix_ref_b[i]);
                const double b = half_bits_to_float(mix_fp8_b[i]);
                dot_m += a * b; na_m += a * a; nb_m += b * b;
            }
            const double cos_m = dot_m / (std::sqrt(na_m * nb_m) + 1e-12);

            float post_max_abs = 0.0f;
            for (size_t i = 0; i < post_ref.size(); ++i) {
                post_max_abs = std::max(post_max_abs, std::fabs(post_ref[i] - post_fp8[i]));
            }

            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "[%s] M=%d pack/unpack cos=%.6f (>=%.5f)", sp.name, M, cos_s, sp.min_pack_cos);
            check(cos_s >= sp.min_pack_cos, lbl);
            std::snprintf(lbl, sizeof(lbl), "[%s] M=%d HC mix cos=%.6f (>=%.4f) post_max_abs=%.4g (<=0.05)",
                          sp.name, M, cos_m, sp.min_mix_cos, post_max_abs);
            check(cos_m >= sp.min_mix_cos && post_max_abs <= 0.05f, lbl);
        }
    }

    // 5c. Microbenchmark 81 x M=1 HC calls (full 40-layer token budget) FP32 baseline vs compact+dp4a.
    {
        DeviceBuffer<float> d_s(kHcFlat), d_y(kHidden), d_p(kHcMult), d_post(kHcMult);
        DeviceBuffer<uint8_t> d_c(kHcFlat * 2);
        DeviceBuffer<half> d_sc(kHcMult * HcFp8Streams::NUM_GROUPS), d_mix(kHidden);
        d_s.upload(make_f32(kHcFlat, 701, 1.0f));
        d_y.upload(make_f32(kHidden, 702, 0.2f));
        d_p.upload(make_f32(kHcMult, 703, 0.5f));

        cudaEvent_t e0, e1;
        HF_CUDA_CHECK(cudaEventCreate(&e0));
        HF_CUDA_CHECK(cudaEventCreate(&e1));

        auto bench_81 = [&](auto fn) -> float {
            for (int w = 0; w < 10; ++w) fn();
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            HF_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < 81; ++i) fn();
            HF_CUDA_CHECK(cudaEventRecord(e1, stream));
            HF_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms;
        };

        const float ms_fp32_legacy = bench_81([&]() {
            test_launch_gated_residual_mix_m1_mode(false, d_s.ptr, gr, d_y.ptr, d_p.ptr, d_mix.ptr, d_post.ptr,
                                                   d_scratch.ptr, stream);
        });
        const float ms_fp32_dp4a = bench_81([&]() {
            test_launch_gated_residual_mix_m1_mode(true, d_s.ptr, gr, d_y.ptr, d_p.ptr, d_mix.ptr, d_post.ptr,
                                                   d_scratch.ptr, stream);
        });
        HcFp8Streams s_i8{d_c.ptr, d_sc.ptr, HcStreamMode::INT8_B128};
        launch_pack_streams_f32_to_fp8(d_s.ptr, s_i8, 1, stream);
        const float ms_i8 = bench_81([&]() {
            launch_gated_residual_mix_fp8(s_i8, gr, d_y.ptr, d_p.ptr, d_mix.ptr, d_post.ptr,
                                          d_scratch.ptr, cublas.handle, 1, stream);
        });
        HcFp8Streams s_f16{d_c.ptr, nullptr, HcStreamMode::FP16};
        launch_pack_streams_f32_to_fp8(d_s.ptr, s_f16, 1, stream);
        const float ms_f16 = bench_81([&]() {
            launch_gated_residual_mix_fp8(s_f16, gr, d_y.ptr, d_p.ptr, d_mix.ptr, d_post.ptr,
                                          d_scratch.ptr, cublas.handle, 1, stream);
        });
        std::printf("  [bench 81x M=1 HC] legacy_f32=%.3f ms | f32+dp4a_v128=%.3f ms (%.2fx) | int8+dp4a=%.3f ms (%.2fx) | fp16+dp4a=%.3f ms (%.2fx)\n",
                    ms_fp32_legacy, ms_fp32_dp4a, ms_fp32_legacy / ms_fp32_dp4a,
                    ms_i8, ms_fp32_legacy / ms_i8, ms_f16, ms_fp32_legacy / ms_f16);

        // Parity check: M=1 lossless FP32 streams legacy vs dp4a_v128
        DeviceBuffer<float> d_s_a(kHcFlat), d_s_b(kHcFlat), d_post_a(kHcMult), d_post_b(kHcMult);
        DeviceBuffer<half> d_mix_a(kHidden), d_mix_b(kHidden);
        const auto s0 = make_f32(kHcFlat, 711, 1.5f);
        d_s_a.upload(s0);
        d_s_b.upload(s0);
        test_launch_gated_residual_mix_m1_mode(false, d_s_a.ptr, gr, d_y.ptr, d_p.ptr, d_mix_a.ptr, d_post_a.ptr, d_scratch.ptr, stream);
        test_launch_gated_residual_mix_m1_mode(true,  d_s_b.ptr, gr, d_y.ptr, d_p.ptr, d_mix_b.ptr, d_post_b.ptr, d_scratch.ptr, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> sa(kHcFlat), sb(kHcFlat);
        d_s_a.download(sa); d_s_b.download(sb);
        const auto s_st = compare_f32(sa, sb);
        check_parity("M=1 FP32+dp4a_v128 updated streams bit-exact vs legacy", s_st, false, 1e-5f, 1e-5f);
        const auto ma = read_half_bits(d_mix_a.ptr, kHidden);
        const auto mb = read_half_bits(d_mix_b.ptr, kHidden);
        double dm = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < ma.size(); ++i) {
            const double a = half_bits_to_float(ma[i]), b = half_bits_to_float(mb[i]);
            dm += a * b; na += a * a; nb += b * b;
        }
        const double cm = dm / (std::sqrt(na * nb) + 1e-12);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "M=1 FP32+dp4a_v128 mixed_f16 cos=%.6f (>=0.9999)", cm);
        check(cm >= 0.9999, lbl);
        HF_CUDA_CHECK(cudaEventDestroy(e0));
        HF_CUDA_CHECK(cudaEventDestroy(e1));
    }
}

void test_hc_q4_parity() {
    std::printf("\n=== 6. HC group-32 Q4 parity (M=1, M=6, M=24) ===\n");
    cudaStream_t stream = nullptr;
    CublasHandle cublas;

    constexpr int R = ModelConfig::HC_RANK; // 256
    constexpr size_t W_ELEMS = static_cast<size_t>(R) * kHcFlat; // 2,097,152
    constexpr int NUM_G32 = static_cast<int>(W_ELEMS / 32);

    std::vector<half> h_norm_p1(kHcFlat), h_down(W_ELEMS), h_up(W_ELEMS), h_inject(4 * kHcFlat);
    for (size_t i = 0; i < kHcFlat; ++i) {
        h_norm_p1[i] = __float2half(1.0f + 0.05f * std::sin(static_cast<float>(i) * 0.013f));
    }
    for (size_t i = 0; i < W_ELEMS; ++i) {
        h_down[i] = __float2half(0.06f * std::sin(static_cast<float>(i) * 0.0073f + 0.2f));
        h_up[i]   = __float2half(0.06f * std::cos(static_cast<float>(i) * 0.0091f - 0.3f));
    }
    for (size_t i = 0; i < 4 * kHcFlat; ++i) {
        h_inject[i] = __float2half(0.04f * std::sin(static_cast<float>(i) * 0.017f));
    }

    DeviceBuffer<half> d_norm_p1(kHcFlat), d_down_f16(W_ELEMS), d_up_f16(W_ELEMS), d_inject(4 * kHcFlat);
    d_norm_p1.upload(h_norm_p1);
    d_down_f16.upload(h_down);
    d_up_f16.upload(h_up);
    d_inject.upload(h_inject);

    DeviceBuffer<uint8_t> d_down_q4(W_ELEMS / 2), d_up_q4(W_ELEMS / 2);
    DeviceBuffer<half> d_down_sc(NUM_G32), d_up_sc(NUM_G32);
    launch_quantize_hc_f16_to_q4_g32(d_down_f16.ptr, d_down_q4.ptr, d_down_sc.ptr, NUM_G32, stream);
    launch_quantize_hc_f16_to_q4_g32(d_up_f16.ptr, d_up_q4.ptr, d_up_sc.ptr, NUM_G32, stream);

    GatedResidualWeights gr_f16{};
    gr_f16.hc_norm_plus1 = d_norm_p1.ptr;
    gr_f16.down          = d_down_f16.ptr;
    gr_f16.up            = d_up_f16.ptr;
    gr_f16.inject        = d_inject.ptr;
    gr_f16.has_inject    = true;

    GatedResidualWeights gr_q4{};
    gr_q4.hc_norm_plus1  = d_norm_p1.ptr;
    gr_q4.down_q4        = d_down_q4.ptr;
    gr_q4.down_q4_scale  = d_down_sc.ptr;
    gr_q4.up_q4          = d_up_q4.ptr;
    gr_q4.up_q4_scale    = d_up_sc.ptr;
    gr_q4.inject         = d_inject.ptr;
    gr_q4.has_inject     = true;

    DeviceBuffer<uint8_t> d_scratch(160ULL << 20);
    const int test_ms[3] = {1, 6, 24};
    for (int M : test_ms) {
        std::vector<float> h_streams(static_cast<size_t>(M) * kHcFlat);
        for (size_t i = 0; i < h_streams.size(); ++i) {
            h_streams[i] = 0.5f * std::sin(static_cast<float>(i) * 0.011f + 0.1f * static_cast<float>(M));
        }
        DeviceBuffer<float> d_s_f16(h_streams.size()), d_s_q4(h_streams.size());
        d_s_f16.upload(h_streams);
        d_s_q4.upload(h_streams);

        DeviceBuffer<half> d_mix_f16(static_cast<size_t>(M) * kHidden), d_mix_q4(static_cast<size_t>(M) * kHidden);
        DeviceBuffer<float> d_post_f16(static_cast<size_t>(M) * 4), d_post_q4(static_cast<size_t>(M) * 4);

        launch_gated_residual_mix(d_s_f16.ptr, gr_f16, nullptr, nullptr, d_mix_f16.ptr, d_post_f16.ptr,
                                  d_scratch.ptr, cublas.handle, M, stream);
        launch_gated_residual_mix(d_s_q4.ptr, gr_q4, nullptr, nullptr, d_mix_q4.ptr, d_post_q4.ptr,
                                  d_scratch.ptr, cublas.handle, M, stream);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        const auto mix_f16 = read_half_bits(d_mix_f16.ptr, static_cast<size_t>(M) * kHidden);
        const auto mix_q4  = read_half_bits(d_mix_q4.ptr,  static_cast<size_t>(M) * kHidden);
        const auto mix_stats = compare_half_bits(mix_f16, mix_q4);

        std::vector<float> post_f16(static_cast<size_t>(M) * 4), post_q4(static_cast<size_t>(M) * 4);
        d_post_f16.download(post_f16);
        d_post_q4.download(post_q4);
        const auto post_stats = compare_f32(post_f16, post_q4);

        char lbl_mix[96], lbl_post[96];
        std::snprintf(lbl_mix, sizeof(lbl_mix), "HC Q4 mixed_f16 vs FP16 (M=%d)", M);
        std::snprintf(lbl_post, sizeof(lbl_post), "HC Q4 post_f32 vs FP16 (M=%d)", M);
        check_parity(lbl_mix, mix_stats, false, 0.05f, 0.02f);
        check_parity(lbl_post, post_stats, false, 1e-4f, 1e-4f);
    }
}

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));
        test_hc_singlepass_parity();
        test_multi_wht_pair_parity();
        test_mtp_norm_wht_parity();
        test_gdn_prefill_fusion_parity();
        test_hc_fp8_streams_parity();
        test_hc_q4_parity();
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
