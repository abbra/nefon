// GPU CTest for Issue #25: `.hfp` binary serializer/loader round-trip, checkpoint
// fingerprint footer compatibility, and GPU Ridge+AdamW Skip-KV calibration convergence.
//
// Needs a CUDA/HIP GPU; exit code 0 = all checks passed, 1 = failure.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "arena_allocator.cuh"
#include "photon_adapter.cuh"

namespace {

using namespace hf;
namespace fs = std::filesystem;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

template <typename T>
bool gpu_eq_host(const T* d_ptr, const std::vector<T>& h_ref) {
    if (d_ptr == nullptr && !h_ref.empty()) return false;
    std::vector<T> got(h_ref.size());
    HF_CUDA_CHECK(cudaMemcpy(got.data(), d_ptr, h_ref.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return std::memcmp(got.data(), h_ref.data(), h_ref.size() * sizeof(T)) == 0;
}

bool gpu_half_eq_u16(const half* d_ptr, const std::vector<uint16_t>& h_ref) {
    if (d_ptr == nullptr && !h_ref.empty()) return false;
    std::vector<uint16_t> got(h_ref.size());
    HF_CUDA_CHECK(cudaMemcpy(got.data(), d_ptr, h_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return std::memcmp(got.data(), h_ref.data(), h_ref.size() * sizeof(uint16_t)) == 0;
}

void fill_deterministic_hfp(PhotonHostAdapter& ad, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
    auto fill_f32 = [&](std::vector<float>& v) { for (float& x : v) x = uf(rng); };
    auto fill_u16 = [&](std::vector<uint16_t>& v) {
        for (uint16_t& x : v) {
            half h = __float2half_rn(uf(rng));
            std::memcpy(&x, &h, sizeof(uint16_t));
        }
    };
    fill_f32(ad.collapse_w);
    fill_f32(ad.gate_norm_w);
    fill_u16(ad.gate_w1);
    fill_u16(ad.gate_w2);
    fill_f32(ad.gate_pos_bias);
    for (int s = 0; s < 4; ++s) {
        fill_f32(ad.refine_norm_w[s]);
        fill_u16(ad.refine_down[s]);
        fill_u16(ad.refine_up[s]);
    }
    for (int l = 0; l < ModelConfig::NUM_GDN_LAYERS; ++l) {
        fill_f32(ad.gdn_gates[l].decay_mult);
        fill_f32(ad.gdn_gates[l].beta_bias);
        fill_f32(ad.gdn_gates[l].v_scale);
        fill_f32(ad.gdn_gates[l].c_eff);
    }
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        auto& sk = ad.qsa_skip[q];
        fill_f32(sk.norm_w);
        fill_f32(sk.pos_bias);
        fill_f32(sk.conv_w);
        fill_f32(sk.diff_w);
        fill_f32(sk.coarse_alpha);
        fill_u16(sk.w1);
        fill_u16(sk.w2);
    }
}

void test_hfp_roundtrip_and_fingerprint() {
    std::printf("\n[1] HFP5 & HFP4 binary write -> read -> GPU PhotonAdapterWeights::load round-trip\n");
    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_photon_calib";
    fs::create_directories(tmp_dir);

    // Build synthetic HFP5 with small skip_hidden=128 (keeps test fast & <16 MiB)
    PhotonHostAdapter hfp5 = make_default_photon_adapter_hfp5(128);
    fill_deterministic_hfp(hfp5, 1337u);

    PhotonFooter ftr{};
    std::memcpy(ftr.magic, "HFFP", 4);
    ftr.version = 1;
    ftr.model_fingerprint = 0xCAFEBABE12345678ULL;
    ftr.calib_tokens = 16384;
    ftr.calib_steps = 200;
    ftr.final_mse = 0.0123f;
    ftr.reserved = 0;

    const std::string p_hfp5 = (tmp_dir / "test_hfp5.hfp").string();
    save_photon_adapter_hfp(p_hfp5, hfp5, &ftr);

    // Host read-back parity
    PhotonHostAdapter rd5{};
    PhotonFooter ftr_rd{};
    read_photon_adapter_hfp(p_hfp5, rd5, &ftr_rd);
    check(rd5.is_hfp5 && rd5.hdr.skip_hidden_dim == 128, "HFP5 host read-back header matches");
    check(std::memcmp(&ftr, &ftr_rd, sizeof(PhotonFooter)) == 0, "HFP5 PhotonFooter bit-exact round-trip");
    check(rd5.qsa_skip[9].w2 == hfp5.qsa_skip[9].w2 && rd5.gdn_gates[29].c_eff == hfp5.gdn_gates[29].c_eff,
          "HFP5 host tensors match bit-exactly");

    // GPU load parity + matching fingerprint
    StaticGpuArena arena;
    arena.init(0, 64ULL << 20);
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    PhotonAdapterWeights gpu5{};
    gpu5.load(p_hfp5, arena, stream, ftr.model_fingerprint);
    check(gpu5.loaded && gpu5.has_fingerprint && gpu5.model_fingerprint == ftr.model_fingerprint,
          "GPU PhotonAdapterWeights::load reads matching HFFP fingerprint");
    check(gpu_eq_host(gpu5.collapse_w, hfp5.collapse_w) &&
          gpu_eq_host(gpu5.gate_pos_bias, hfp5.gate_pos_bias) &&
          gpu_half_eq_u16(gpu5.refine_up[3], hfp5.refine_up[3]),
          "HFP5 GPU chunker weights bit-exact vs saved host buffers");
    check(gpu_eq_host(gpu5.gdn_gates[29].v_scale, hfp5.gdn_gates[29].v_scale) &&
          gpu_eq_host(gpu5.gdn_gates[29].c_eff, hfp5.gdn_gates[29].c_eff),
          "HFP5 GPU GDN gate tensors bit-exact");
    check(gpu_eq_host(gpu5.qsa_skip[0].conv_w, hfp5.qsa_skip[0].conv_w) &&
          gpu_eq_host(gpu5.qsa_skip[9].coarse_alpha, hfp5.qsa_skip[9].coarse_alpha) &&
          gpu_half_eq_u16(gpu5.qsa_skip[9].w1, hfp5.qsa_skip[9].w1) &&
          gpu_half_eq_u16(gpu5.qsa_skip[9].w2, hfp5.qsa_skip[9].w2),
          "HFP5 GPU QSA Skip-KV weights bit-exact across layers 0..9");

    // Mismatched fingerprint must warn cleanly without throwing
    StaticGpuArena arena_mis;
    arena_mis.init(0, 64ULL << 20);
    PhotonAdapterWeights gpu_mis{};
    gpu_mis.load(p_hfp5, arena_mis, stream, 0xDEADBEEF00000001ULL);
    check(gpu_mis.loaded && gpu_mis.has_fingerprint && gpu_mis.model_fingerprint == ftr.model_fingerprint,
          "Mismatched fingerprint warns non-fatally and still loads adapter");

    // Legacy footerless HFP4 backward compatibility
    PhotonHostAdapter hfp4 = make_default_photon_adapter_hfp5(128);
    hfp4.is_hfp5 = false;
    std::memcpy(hfp4.hdr.magic, "HFP4", 4);
    hfp4.hdr.version = 1;
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        hfp4.qsa_skip[q].norm_w.assign(ModelConfig::HIDDEN_SIZE, 1.0f);
        hfp4.qsa_skip[q].pos_bias.clear();
        hfp4.qsa_skip[q].conv_w.clear();
        hfp4.qsa_skip[q].diff_w.clear();
        hfp4.qsa_skip[q].coarse_alpha.clear();
    }
    fill_deterministic_hfp(hfp4, 2026u);
    const std::string p_hfp4 = (tmp_dir / "test_hfp4_legacy.hfp").string();
    save_photon_adapter_hfp(p_hfp4, hfp4, nullptr);
    StaticGpuArena arena4;
    arena4.init(0, 64ULL << 20);
    PhotonAdapterWeights gpu4{};
    gpu4.load(p_hfp4, arena4, stream, 0x12345678ULL);
    check(gpu4.loaded && !gpu4.has_fingerprint && !gpu4.qsa_skip[0].is_v3,
          "Legacy footerless HFP4 loads with has_fingerprint=false");
    check(gpu_half_eq_u16(gpu4.qsa_skip[5].w2, hfp4.qsa_skip[5].w2),
          "Legacy HFP4 GPU QSA Skip-KV weights bit-exact");

    // Deterministic model fingerprint check
    const fs::path fake_model = tmp_dir / "fake_model";
    fs::create_directories(fake_model);
    {
        std::ofstream(fake_model / "config.json") << "{\"hidden_size\":2048,\"num_hidden_layers\":40}";
        std::ofstream(fake_model / "model-00001.safetensors", std::ios::binary) << "dummy_exl3_shard";
    }
    const uint64_t fp1 = compute_model_fingerprint(fake_model.string());
    const uint64_t fp2 = compute_model_fingerprint(fake_model.string());
    {
        std::ofstream(fake_model / "model-00001.safetensors", std::ios::binary) << "different_quant_size_bytes";
    }
    const uint64_t fp3 = compute_model_fingerprint(fake_model.string());
    check(fp1 != 0 && fp1 == fp2 && fp1 != fp3,
          "compute_model_fingerprint is deterministic and sensitive to shard changes");

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

void test_gpu_ridge_and_adamw_convergence() {
    std::printf("\n[2] GPU cuBLAS/hipBLAS Ridge-Init + AdamW Skip-KV Calibration Convergence\n");
    constexpr int N  = 512;
    constexpr int MC = N / 8;
    constexpr int H  = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int SO = 1152;
    constexpr int SH = 256;

    // Synthesize h_bar_2, coarse_qsa, and exact_qsa generated by a ground-truth nonlinear map over h_bar_2
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_bar_f(static_cast<size_t>(N) * H);
    std::vector<uint16_t> h_hbar2(static_cast<size_t>(N) * H);
    for (size_t i = 0; i < h_bar_f.size(); ++i) {
        h_bar_f[i] = nd(rng) * 0.5f;
        half h = __float2half_rn(h_bar_f[i]);
        std::memcpy(&h_hbar2[i], &h, sizeof(uint16_t));
    }

    // Ground-truth low-rank nonlinear teacher: Y_true[t] = sum_k SiLU(x[t] . u_k) * v_k + coarse[m]
    constexpr int R_TRUE = 16;
    std::vector<float> U(R_TRUE * H), V(R_TRUE * SO);
    for (float& x : U) x = nd(rng) / std::sqrt(static_cast<float>(H));
    for (float& x : V) x = nd(rng) * 0.35f;

    std::vector<uint16_t> h_coarse(static_cast<size_t>(MC) * SO);
    std::vector<float> coarse_f(static_cast<size_t>(MC) * SO);
    for (size_t i = 0; i < coarse_f.size(); ++i) {
        coarse_f[i] = nd(rng) * 0.4f;
        half h = __float2half_rn(coarse_f[i]);
        std::memcpy(&h_coarse[i], &h, sizeof(uint16_t));
    }

    std::vector<uint16_t> h_exact(static_cast<size_t>(N) * SO);
    for (int t = 0; t < N; ++t) {
        const int m = t >> 3;
        // RMS-normalize h_bar_f[t] so teacher matches skip norm
        double sq = 0.0;
        const float* xr = h_bar_f.data() + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) sq += xr[d] * xr[d];
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / H + 1e-6));
        float z[R_TRUE];
        for (int r = 0; r < R_TRUE; ++r) {
            float dot = 0.0f;
            const float* ur = U.data() + static_cast<size_t>(r) * H;
            for (int d = 0; d < H; ++d) dot += (xr[d] * inv) * ur[d];
            z[r] = dot / (1.0f + std::exp(-dot));
        }
        for (int c = 0; c < SO; ++c) {
            float y = coarse_f[static_cast<size_t>(m) * SO + c];
            for (int r = 0; r < R_TRUE; ++r) y += z[r] * V[static_cast<size_t>(r) * SO + c];
            half h = __float2half_rn(y);
            std::memcpy(&h_exact[static_cast<size_t>(t) * SO + c], &h, sizeof(uint16_t));
        }
    }

    PhotonHostAdapter ad = make_default_photon_adapter_hfp5(SH);
    ad.qsa_skip[0].diff_w.assign(H, 0.0f); // match pure RMSNorm teacher cleanly

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));
    const auto m = calibrate_photon_qsa_skip_layer_gpu(
        N, h_hbar2.data(), h_exact.data(), h_coarse.data(),
        ad.qsa_skip[0], SH, /*is_v3=*/true,
        /*adam_steps=*/120, /*batch_size=*/256, /*lr=*/2.0e-3f,
        /*ridge_lambda=*/1e-2f, /*weight_decay=*/1e-4f, /*seed=*/42u, stream);
    HF_CUDA_CHECK(cudaStreamDestroy(stream));

    std::printf("  synthetic Skip-KV: raw_mse=%.5f -> ridge_mse=%.5f -> final_mse=%.5f (R2=%.1f%%)\n",
                m.raw_mse, m.ridge_mse, m.final_mse, m.r2 * 100.0f);
    check(std::isfinite(m.final_mse) && m.ridge_mse < m.raw_mse * 0.70f,
          "Ridge-regression initializer slashes raw residual MSE by >30%");
    check(m.final_mse < m.ridge_mse && m.final_mse < m.raw_mse * 0.25f && m.r2 > 0.75f,
          "120-step GPU AdamW reduces MSE >75% (R2 > 75%) with FP16 rounding");

    int bad = 0;
    for (uint16_t u : ad.qsa_skip[0].w1) {
        half h; std::memcpy(static_cast<void*>(&h), &u, sizeof(uint16_t));
        if (!std::isfinite(__half2float(h))) ++bad;
    }
    for (uint16_t u : ad.qsa_skip[0].w2) {
        half h; std::memcpy(static_cast<void*>(&h), &u, sizeof(uint16_t));
        if (!std::isfinite(__half2float(h))) ++bad;
    }
    check(bad == 0, "All calibrated FP16 W1/W2 weights are finite");
}

} // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA/HIP device available\n");
        return 0;
    }
    HF_CUDA_CHECK(cudaSetDevice(0));
    std::printf("=== Issue #25 On-Device PHOTON Calibration & .hfp Round-Trip Tests ===\n");
    test_hfp_roundtrip_and_fingerprint();
    test_gpu_ridge_and_adamw_convergence();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
