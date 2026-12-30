// GPU unit test for Issue #33:
//   1. CLI `--mtp-model <path>` argument parsing (`parse_serve_args`).
//   2. `NEFON_MTP_CATCHUP` and `NEFON_MTP_KVARN` runtime opt-in/opt-out helpers.
//   3. Compact KVarN MTP KV (`KVarNMode::K4V4`, `K4V2`) allocation & real synthetic
//      `launch_mtp_prefill_chunk` + `launch_mtp_single_step` forward execution vs INT8.
//   4. PrefixRing MTP Catch-Up GPU parity (`hf::test_mtp_ring_catchup_gpu_parity`):
//      restoring at `restored=4096` with poisoned unpopulated prefix slots (`slot_pos=-1`)
//      produces bit-clean, finite suffix attention matching exact dense ground truth.
//
// Needs a CUDA/HIP GPU; exit code 0 = all checks passed, 1 = failure.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "serve_cli.hpp"

namespace {

using namespace hf;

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

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

__global__ void fill_half_pat(half* p, size_t n, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = __float2half_rn(v);
}

__global__ void fill_f32_pat(float* p, size_t n, float base, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = base + v;
}

__global__ void fill_u16_pat(uint16_t* p, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 97u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
    p[i] = static_cast<uint16_t>(h >> 16);
}

struct TestBuffers {
    std::vector<void*> ptrs;
    ~TestBuffers() {
        for (void* p : ptrs) if (p) (void)cudaFree(p);
    }
    void* alloc_bytes(size_t bytes, bool zero) {
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, bytes == 0 ? 1 : bytes));
        if (zero && bytes > 0) HF_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ptrs.push_back(p);
        return p;
    }
    template <typename T> T* alloc_typed(size_t n, bool zero) {
        return static_cast<T*>(alloc_bytes(n * sizeof(T), zero));
    }
    half* make_half(size_t n, float amp, uint32_t salt) {
        half* p = alloc_typed<half>(n, false);
        fill_half_pat<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, amp, salt);
        return p;
    }
    float* make_f32(size_t n, float base, float amp, uint32_t salt) {
        float* p = alloc_typed<float>(n, false);
        fill_f32_pat<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, base, amp, salt);
        return p;
    }
    uint16_t* make_u16(size_t n, uint32_t salt) {
        uint16_t* p = alloc_typed<uint16_t>(n, false);
        fill_u16_pat<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, salt);
        return p;
    }
};

void setup_exl3(TestBuffers& b, Exl3Linear& lin, int K, int N, int bits, uint32_t salt) {
    const size_t words = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(16 * bits);
    lin.trellis = b.make_u16(words, salt);
    lin.suh = b.make_half(static_cast<size_t>(K), 0.25f, salt + 1u);
    lin.svh = b.make_half(static_cast<size_t>(N), 0.25f, salt + 2u);
    lin.in_features = K;
    lin.out_features = N;
    lin.bits = bits;
    lin.bits_x2 = bits * 2;
    lin.codebook = Exl3Codebook::MUL1;
}

GatedResidualWeights make_hc(TestBuffers& b, bool has_inject, uint32_t salt) {
    GatedResidualWeights gr{};
    gr.hc_norm_plus1 = b.make_half(static_cast<size_t>(ModelConfig::HC_FLAT_DIM), 0.05f, salt);
    gr.down = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK + 4) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 1u);
    gr.up = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 2u);
    gr.has_inject = has_inject;
    gr.inject = has_inject ? b.make_half(static_cast<size_t>(ModelConfig::HC_MULT) * ModelConfig::HC_FLAT_DIM, 0.05f, salt + 3u) : nullptr;
    return gr;
}

void setup_synthetic_mtp_weights(Qwen4ModelWeights& w, TestBuffers& b) {
    const int D = ModelConfig::HIDDEN_SIZE;
    const int HD = ModelConfig::HC_FLAT_DIM;
    const int MID = ModelConfig::MOE_INTERMEDIATE;

    w.mtp.loaded = true;
    w.mtp.pre_fc_norm_hidden_p1 = b.make_f32(static_cast<size_t>(HD), 1.0f, 0.05f, 11u);
    w.mtp.pre_fc_norm_embed_p1  = b.make_f32(static_cast<size_t>(D), 1.0f, 0.05f, 12u);
    setup_exl3(b, w.mtp.fc_hidden, D, D, 4, 13u);
    setup_exl3(b, w.mtp.fc_embedding, D, D, 4, 14u);

    w.mtp.layer0.layer_idx = 0;
    w.mtp.layer0.is_qsa = true;
    w.mtp.layer0.attn_hc = make_hc(b, true, 15u);
    w.mtp.layer0.mlp_hc  = make_hc(b, true, 19u);

    auto& qsa = w.mtp.layer0.qsa;
    setup_exl3(b, qsa.q_proj, D, ModelConfig::QSA_Q_OUT_DIM, 4, 23u);
    setup_exl3(b, qsa.k_proj, D, ModelConfig::QSA_KV_OUT_DIM, 4, 27u);
    setup_exl3(b, qsa.v_proj, D, ModelConfig::QSA_KV_OUT_DIM, 4, 31u);
    setup_exl3(b, qsa.o_proj, ModelConfig::QSA_O_IN_DIM, D, 4, 35u);
    setup_exl3(b, qsa.index_qk_proj, D, ModelConfig::QSA_IDX_OUT_DIM, 4, 39u);
    qsa.q_norm_p1     = b.make_f32(ModelConfig::QSA_HEAD_DIM, 1.0f, 0.05f, 43u);
    qsa.k_norm_p1     = b.make_f32(ModelConfig::QSA_HEAD_DIM, 1.0f, 0.05f, 44u);
    qsa.idx_q_norm_p1 = b.make_f32(ModelConfig::QSA_IDX_HEAD_DIM, 1.0f, 0.05f, 45u);
    qsa.idx_k_norm_p1 = b.make_f32(ModelConfig::QSA_IDX_HEAD_DIM, 1.0f, 0.05f, 46u);

    auto& moe = w.mtp.layer0.moe;
    moe.router_gate        = b.alloc_typed<half>(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * D, true);
    moe.shared_expert_gate = b.alloc_typed<half>(static_cast<size_t>(D), true);
    setup_exl3(b, moe.shared_gate, D, MID, 4, 52u);
    setup_exl3(b, moe.shared_up,   D, MID, 4, 56u);
    setup_exl3(b, moe.shared_down, MID, D, 4, 60u);

    constexpr int kExperts = 8;
    const size_t expert_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
    moe.gate_trellis = b.make_u16(expert_stride * kExperts, 64u);
    moe.up_trellis   = b.make_u16(expert_stride * kExperts, 68u);
    moe.down_trellis = b.make_u16(expert_stride * kExperts, 72u);
    moe.gate_suh     = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 74u);
    moe.gate_svh     = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 75u);
    moe.up_suh       = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 76u);
    moe.up_svh       = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 77u);
    moe.down_suh     = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 78u);
    moe.down_svh     = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 79u);

    w.mtp.final_mixer = make_hc(b, false, 80u);
    setup_exl3(b, w.lm_head, D, 256, 4, 90u);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
}

void test_cli_and_env_helpers() {
    std::printf("\n[1] CLI --mtp-model & env helpers\n");
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/base_exl3", "--mtp-model", "/tmp/mtp_4bpw.safetensors"};
        auto opts = parse_serve_cli(5, argv);
        check(opts.ecfg.load_mtp, "--mtp-model sets load_mtp=true");
        check(opts.ecfg.mtp_model_path == "/tmp/mtp_4bpw.safetensors", "--mtp-model stores sidecar path");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/base_exl3"};
        auto opts = parse_serve_cli(3, argv);
        check(!opts.ecfg.load_mtp && opts.ecfg.mtp_model_path.empty(), "default CLI leaves load_mtp=false and path empty");
    }
    set_env_var("NEFON_MTP_CATCHUP", nullptr);
    check(mtp_catchup_enabled(), "NEFON_MTP_CATCHUP defaults to enabled");
    set_env_var("NEFON_MTP_CATCHUP", "0");
    check(!mtp_catchup_enabled(), "NEFON_MTP_CATCHUP=0 disables catch-up");
    set_env_var("NEFON_MTP_CATCHUP", "1");
    check(mtp_catchup_enabled(), "NEFON_MTP_CATCHUP=1 enables catch-up");
    set_env_var("NEFON_MTP_CATCHUP", nullptr);

    set_env_var("NEFON_MTP_KVARN", nullptr);
    check(mtp_kvarn_env_mode() == kvarn::KVarNMode::OFF, "NEFON_MTP_KVARN defaults to OFF");
    set_env_var("NEFON_MTP_KVARN", "k4v4");
    check(mtp_kvarn_env_mode() == kvarn::KVarNMode::K4V4, "NEFON_MTP_KVARN=k4v4 -> K4V4");
    set_env_var("NEFON_MTP_KVARN", "k4v2");
    check(mtp_kvarn_env_mode() == kvarn::KVarNMode::K4V2, "NEFON_MTP_KVARN=k4v2 -> K4V2");
    set_env_var("NEFON_MTP_KVARN", "0");
    check(mtp_kvarn_env_mode() == kvarn::KVarNMode::OFF, "NEFON_MTP_KVARN=0 -> OFF");
    set_env_var("NEFON_MTP_KVARN", nullptr);
}

void test_mtp_kvarn_allocation_and_forward() {
    std::printf("\n[2] Compact KVarN MTP KV allocation & synthetic forward (INT8 vs K4V4 vs K4V2)\n");
    constexpr int MAX_TOK = 16384;

    StaticGpuArena a_i8, a_k4v4, a_k4v2;
    a_i8.init(0, 32ULL << 20);
    a_k4v4.init(0, 32ULL << 20);
    a_k4v2.init(0, 32ULL << 20);

    QsaPagedKvCache kv_i8{}, kv_k4v4{}, kv_k4v2{};
    init_mtp_kv_cache(kv_i8,   a_i8,   MAX_TOK, kvarn::KVarNMode::OFF);
    init_mtp_kv_cache(kv_k4v4, a_k4v4, MAX_TOK, kvarn::KVarNMode::K4V4);
    init_mtp_kv_cache(kv_k4v2, a_k4v2, MAX_TOK, kvarn::KVarNMode::K4V2);

    std::printf("  arena bytes @ 16K: INT8=%.2f MiB, K4V4=%.2f MiB, K4V2=%.2f MiB\n",
                double(a_i8.used()) / (1024.0 * 1024.0),
                double(a_k4v4.used()) / (1024.0 * 1024.0),
                double(a_k4v2.used()) / (1024.0 * 1024.0));
    check(kv_i8.kvarn_mode == kvarn::KVarNMode::OFF && kv_i8.ring_enabled(),
          "INT8 MTP KV enables sliding sink+ring");
    check(kv_k4v4.kvarn_mode == kvarn::KVarNMode::K4V4 && kv_k4v4.kvarn_tiles != nullptr && !kv_k4v4.ring_enabled(),
          "K4V4 MTP KV allocates KVarN tiles with ring disabled");
    check(kv_k4v2.kvarn_mode == kvarn::KVarNMode::K4V2 && kv_k4v2.kvarn_tiles != nullptr,
          "K4V2 MTP KV allocates KVarN tiles");
    check(a_k4v4.used() < a_i8.used() && a_k4v2.used() < a_k4v4.used(),
          "KVarN MTP KV strictly reduces VRAM vs INT8 (K4V2 < K4V4 < INT8)");

    // Run real synthetic prefill (160 tokens -> crosses 128-tok KVarN tile flush!) + 3 single steps
    TestBuffers buf;
    Qwen4ModelWeights w{};
    setup_synthetic_mtp_weights(w, buf);

    HostHugePageDma dma; // default/uninitialized: mtp drafter null-embed zero fallback

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        check(false, "cublasCreate succeeded");
        return;
    }
    void* scratch = buf.alloc_bytes(256ULL << 20, true);
    const int PREFILL_N = 160;
    float* d_in_streams  = buf.make_f32(static_cast<size_t>(PREFILL_N) * ModelConfig::HC_FLAT_DIM, 0.0f, 0.1f, 301u);
    float* d_out_streams = buf.alloc_typed<float>(ModelConfig::HC_FLAT_DIM, true);
    float* d_out_logits  = buf.alloc_typed<float>(ModelConfig::VOCAB_SIZE, true);
    std::vector<int64_t> toks(PREFILL_N);
    for (int i = 0; i < PREFILL_N; ++i) toks[i] = (i % 15) + 1;

    auto run_mode = [&](QsaPagedKvCache& kv, const char* label) {
        launch_mtp_prefill_chunk(d_in_streams, toks.data(), PREFILL_N, 0, w, dma, kv, scratch, cublas, nullptr);
        kv.seq_len = PREFILL_N;
        for (int s = 0; s < 3; ++s) {
            const float* src = (s == 0) ? d_in_streams : d_out_streams;
            launch_mtp_single_step(src, (s % 15) + 1, kv.seq_len, w, dma, kv,
                                   d_out_streams, d_out_logits, scratch, cublas, nullptr);
            kv.seq_len += 1;
        }
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_st(ModelConfig::HC_FLAT_DIM);
        HF_CUDA_CHECK(cudaMemcpy(h_st.data(), d_out_streams, h_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = 0;
        float max_abs = 0.0f;
        for (float v : h_st) {
            if (!std::isfinite(v)) ++bad;
            else max_abs = std::max(max_abs, std::fabs(v));
        }
        check(bad == 0 && max_abs > 1e-6f && max_abs < 1e4f,
              std::string(label) + ": prefill(160)+3 single-steps finite & non-trivial (max_abs=" +
              std::to_string(max_abs) + ")");
    };

    run_mode(kv_i8,   "MTP INT8");
    run_mode(kv_k4v4, "MTP KVarN K4V4");
    run_mode(kv_k4v2, "MTP KVarN K4V2");

    cublasDestroy(cublas);
}

void test_prefix_ring_catchup_parity() {
    std::printf("\n[3] PrefixRing MTP Catch-Up GPU Parity (restored=4096 + suffix=32, poisoned prefix)\n");
    const int fails = hf::test_mtp_ring_catchup_gpu_parity();
    check(fails == 0, "test_mtp_ring_catchup_gpu_parity: sparse & dense suffix attention skip -1 slots cleanly");
}

} // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA/HIP device available\n");
        return 0;
    }
    HF_CUDA_CHECK(cudaSetDevice(0));
    std::printf("=== Issue #33 MTP Sidecar, KVarN KV & PrefixRing Catch-Up Tests ===\n");
    test_cli_and_env_helpers();
    test_mtp_kvarn_allocation_and_forward();
    test_prefix_ring_catchup_parity();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
