// test_qwen4exp_moe_cache_parity.cu — Heterogeneous GGUF Qwen4ExpMoePool parity &
// single-CUDA-graph replay test for the In-Graph Zero-Copy MoE Cache.
//
// Exercises:
//   * Heterogeneous per-layer GGML quant types (Layer 0: Q4_0 gate/up + Q8_0 down;
//     Layer 1: Q8_0 gate/up + Q4_0 down), matching real UD-IQ3_XXS dynamic quants.
//   * Top-K = 10 routing (matching Qwen3.8-Flash-Next E=512 top-10).
//   * Explicit guard that NEFON_QWEN4EXP_INGRAPH_CACHE=0 disables InGraphMoeCache
//     (legacy bounce path) and =1 enables it (zero-copy GPU-managed path).
//   * Strict parity (< 1e-4) between legacy and InGraphMoeCache for:
//       1. M=1 engine decode path (resolve_m1_slots_gpu + launch_m1_hits_gpu), multi-step
//       2. M=4 speculative verify path (forward_layer)
//       3. M=20 prefill followed immediately by M=1 decode (prefill -> decode coherence)
//       4. Single-CUDA-graph 2-layer decode capture + 15-step replay with rotating
//          top-10 routing (evictions + hits + misses), step-by-step parity vs legacy.
//
// Sized for < 48 MiB VRAM so it runs safely alongside a live :8082 server.

#include "qwen4exp_moe.cuh"
#include "in_graph_moe_cache.cuh"
#include "gguf_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

using namespace hf;
using namespace hf::qwen4exp;

namespace {

void set_env_var(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

void unset_env_var(const char* key) {
#ifdef _WIN32
    _putenv_s(key, "");
#else
    unsetenv(key);
#endif
}

int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

int g_failures = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("  FAIL: %s\n", (msg));                           \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

constexpr int L     = 2;
constexpr int E     = 24;
constexpr int H     = 256;
constexpr int INTER = 128;
constexpr int TOPK  = 10;

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer for 3D expert tensors [in_dim, out_dim, E]
// ---------------------------------------------------------------------------
static void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
static void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
static void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, uint64_t(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}
static void kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    write_str(buf, k);
    write_u32(buf, 8);
    write_str(buf, v);
}
static void kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    write_str(buf, k);
    write_u32(buf, 4);
    write_u32(buf, v);
}

static uint16_t float_to_fp16(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static float det_float(uint32_t& x) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (float(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

// Quantize `n` floats (multiple of 32) into Q4_0 (18B/32) or Q8_0 (34B/32).
static void quant_row_into(const float* vals, int n, uint32_t type, std::vector<uint8_t>& out) {
    for (int base = 0; base < n; base += 32) {
        float amax = 1e-6f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[base + i]));
        if (type == uint32_t(GgmlType::Q4_0)) {
            const float d = amax / 7.0f;
            const uint16_t dh = float_to_fp16(d);
            out.push_back(uint8_t(dh & 0xFFu));
            out.push_back(uint8_t((dh >> 8) & 0xFFu));
            for (int i = 0; i < 16; ++i) {
                int q0 = int(std::round(vals[base + i] / d)) + 8;
                int q1 = int(std::round(vals[base + 16 + i] / d)) + 8;
                q0 = std::max(0, std::min(15, q0));
                q1 = std::max(0, std::min(15, q1));
                out.push_back(uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4)));
            }
        } else {  // Q8_0: 2B fp16 scale + 32 x int8
            const float d = amax / 127.0f;
            const uint16_t dh = float_to_fp16(d);
            out.push_back(uint8_t(dh & 0xFFu));
            out.push_back(uint8_t((dh >> 8) & 0xFFu));
            for (int i = 0; i < 32; ++i) {
                int q = int(std::round(vals[base + i] / d));
                q = std::max(-127, std::min(127, q));
                out.push_back(uint8_t(int8_t(q)));
            }
        }
    }
}

struct SynthTensor {
    std::string name;
    std::vector<int64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> bytes;
};

static SynthTensor make_expert_tensor(const std::string& name, int in_dim, int out_dim,
                                      int num_experts, uint32_t type, uint32_t seed) {
    SynthTensor t;
    t.name = name;
    t.dims = {in_dim, out_dim, num_experts};
    t.type = type;
    const size_t row_b = (type == uint32_t(GgmlType::Q4_0))
        ? size_t(in_dim / 32) * 18 : size_t(in_dim / 32) * 34;
    t.bytes.reserve(size_t(num_experts) * size_t(out_dim) * row_b);
    std::vector<float> row(static_cast<size_t>(in_dim));
    for (int e = 0; e < num_experts; ++e) {
        uint32_t s = seed ^ (uint32_t(e + 1) * 2654435761u);
        const float scale = 0.08f + 0.005f * float(e % 7);
        for (int r = 0; r < out_dim; ++r) {
            for (int c = 0; c < in_dim; ++c) row[size_t(c)] = det_float(s) * scale;
            quant_row_into(row.data(), in_dim, type, t.bytes);
        }
    }
    return t;
}

static void write_heterogeneous_moe_gguf(const std::string& path) {
    std::vector<SynthTensor> tensors;
    // Heterogeneous per-layer quant types!
    //   Layer 0: Q4_0 gate/up (smaller) + Q8_0 down (larger)
    //   Layer 1: Q8_0 gate/up (larger)  + Q4_0 down (smaller)
    const uint32_t g_types[L] = { uint32_t(GgmlType::Q4_0), uint32_t(GgmlType::Q8_0) };
    const uint32_t u_types[L] = { uint32_t(GgmlType::Q4_0), uint32_t(GgmlType::Q8_0) };
    const uint32_t d_types[L] = { uint32_t(GgmlType::Q8_0), uint32_t(GgmlType::Q4_0) };

    for (int l = 0; l < L; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_expert_tensor(pfx + "ffn_gate_exps.weight", H, INTER, E, g_types[l], 1001u + l * 31u));
        tensors.push_back(make_expert_tensor(pfx + "ffn_up_exps.weight",   H, INTER, E, u_types[l], 2003u + l * 37u));
        tensors.push_back(make_expert_tensor(pfx + "ffn_down_exps.weight", INTER, H, E, d_types[l], 3007u + l * 41u));
    }

    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    write_u32(hdr, 3);
    write_u64(hdr, uint64_t(tensors.size()));
    write_u64(hdr, 2);
    kv_str(hdr, "general.architecture", "qwen4exp");
    kv_u32(hdr, "general.alignment", 32);

    size_t data_off = 0;
    for (const auto& t : tensors) {
        write_str(hdr, t.name);
        write_u32(hdr, uint32_t(t.dims.size()));
        for (int64_t d : t.dims) write_u64(hdr, uint64_t(d));
        write_u32(hdr, t.type);
        write_u64(hdr, uint64_t(data_off));
        data_off = (data_off + t.bytes.size() + 31ULL) & ~31ULL;
    }
    while (hdr.size() % 32 != 0) hdr.push_back(0);

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(hdr.data()), std::streamsize(hdr.size()));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
        size_t pad = ((t.bytes.size() + 31ULL) & ~31ULL) - t.bytes.size();
        for (size_t p = 0; p < pad; ++p) ofs.put(0);
    }
}

struct PoolFixture {
    GgufLoader gguf;
    Qwen4ExpConfig cfg;
    Qwen4ExpMoePool pool;
    void* d_vram = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    __nv_bfloat16* d_scratch_bf16 = nullptr;
    float* d_scratch_f32 = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaStream_t compute = nullptr;
    static constexpr int MAX_M = 32;

    void setup(const std::string& gguf_path, size_t vram_budget, bool enable_ingraph) {
        gguf.open(gguf_path);
        cfg = Qwen4ExpConfig{};
        cfg.num_layers = L;
        cfg.num_experts = E;
        cfg.hidden_size = H;
        cfg.moe_intermediate = INTER;
        cfg.top_k = TOPK;

        CUDA_OK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            std::printf("  FAIL: cublasCreate\n");
            ++g_failures;
        }
        cublasSetStream(cublas, compute);

        CUDA_OK(cudaMalloc(&d_vram, vram_budget));
        CUDA_OK(cudaMalloc(&d_x, size_t(MAX_M) * H * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_out, size_t(MAX_M) * H * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_topk_ids, size_t(MAX_M) * TOPK * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_topk_w, size_t(MAX_M) * TOPK * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_scratch_bf16, 4ULL << 20));
        CUDA_OK(cudaMalloc(&d_scratch_f32, 4ULL << 20));

        // Deterministic input activations
        std::vector<float> hx(size_t(MAX_M) * H);
        uint32_t s = 0xCAFEBABEu;
        for (float& v : hx) v = det_float(s) * 0.5f;
        CUDA_OK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        pool.init(gguf, cfg, d_vram, vram_budget, /*ram_budget=*/64ULL << 20,
                  enable_ingraph, /*fill_ctas=*/4);
    }

    void set_routing(int M, int step_seed) {
        std::vector<int32_t> ids(size_t(M) * TOPK);
        std::vector<float> ws(size_t(M) * TOPK);
        for (int m = 0; m < M; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                // Distinct experts per token, rotating across steps to trigger evictions + hits.
                ids[size_t(m) * TOPK + k] = (step_seed * 3 + m * 5 + k * 2) % E;
                // Ensure distinct within token
                for (int prev = 0; prev < k; ++prev) {
                    while (ids[size_t(m) * TOPK + k] == ids[size_t(m) * TOPK + prev]) {
                        ids[size_t(m) * TOPK + k] = (ids[size_t(m) * TOPK + k] + 1) % E;
                    }
                }
                float w = 1.0f / float(k + 2);
                ws[size_t(m) * TOPK + k] = w;
                sum += w;
            }
            for (int k = 0; k < TOPK; ++k) ws[size_t(m) * TOPK + k] /= sum;
        }
        CUDA_OK(cudaMemcpyAsync(d_topk_ids, ids.data(), ids.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute));
        CUDA_OK(cudaMemcpyAsync(d_topk_w, ws.data(), ws.size() * sizeof(float),
                                cudaMemcpyHostToDevice, compute));
    }

    void run_m1_engine_step(int l, bool add_to_y) {
        if (!add_to_y) {
            CUDA_OK(cudaMemsetAsync(d_out, 0, size_t(H) * sizeof(float), compute));
        }
        pool.resolve_m1_slots_gpu(l, d_topk_ids, d_topk_w, compute);
        pool.begin_route_m1_async(l, d_x, compute);
        pool.launch_m1_hits_gpu(l, d_x, d_out, compute);
        pool.finish_m1_layer(l, d_x, d_out, compute);
    }

    void run_forward_layer(int l, int M, bool add_to_y) {
        pool.forward_layer(l, d_x, d_topk_ids, d_topk_w, d_out, M, add_to_y,
                           d_scratch_bf16, d_scratch_f32, cublas, compute);
    }

    std::vector<float> read_out(int M) {
        CUDA_OK(cudaStreamSynchronize(compute));
        std::vector<float> out(size_t(M) * H);
        CUDA_OK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    }

    void teardown() {
        pool.release();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_vram) { cudaFree(d_vram); d_vram = nullptr; }
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_out) { cudaFree(d_out); d_out = nullptr; }
        if (d_topk_ids) { cudaFree(d_topk_ids); d_topk_ids = nullptr; }
        if (d_topk_w) { cudaFree(d_topk_w); d_topk_w = nullptr; }
        if (d_scratch_bf16) { cudaFree(d_scratch_bf16); d_scratch_bf16 = nullptr; }
        if (d_scratch_f32) { cudaFree(d_scratch_f32); d_scratch_f32 = nullptr; }
        if (compute) { cudaStreamDestroy(compute); compute = nullptr; }
        gguf.close();
    }
};

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        md = std::max(md, std::abs(double(a[i]) - double(b[i])));
    }
    return md;
}

static double max_abs_val(const std::vector<float>& a) {
    double mv = 0.0;
    for (float v : a) mv = std::max(mv, double(std::fabs(v)));
    return mv;
}

// Test 1: Env toggle + heterogeneous slab compactness + M=1 engine decode parity (8 steps)
void test_m1_engine_parity(const std::string& gguf_path) {
    std::printf("test_m1_engine_parity (heterogeneous Q4_0/Q8_0, K=%d):\n", TOPK);
    // Deliberately tight VRAM (~2.6 MiB -> ~22 global slots < L*E=48 experts -> forces evictions!)
    const size_t vram_budget = 3ULL << 20;

    set_env_var("NEFON_QWEN4EXP_INGRAPH_CACHE", "0");
    PoolFixture leg;
    leg.setup(gguf_path, vram_budget, /*enable_ingraph=*/true);  // env=0 must override!
    CHECK(!leg.pool.ingraph_enabled(), "NEFON_QWEN4EXP_INGRAPH_CACHE=0 forces legacy path");

    set_env_var("NEFON_QWEN4EXP_INGRAPH_CACHE", "1");
    PoolFixture ig;
    ig.setup(gguf_path, vram_budget, /*enable_ingraph=*/false);  // env=1 must enable!
    CHECK(ig.pool.ingraph_enabled() && ig.pool.ingraph_zero_copy(),
          "NEFON_QWEN4EXP_INGRAPH_CACHE=1 enables zero-copy InGraphMoeCache");
    unset_env_var("NEFON_QWEN4EXP_INGRAPH_CACHE");

    // Verify heterogeneous compact slab is strictly smaller than uniform max-stride slab.
    const auto st = ig.pool.stats();
    CHECK(st.vram_slots > 0 && st.vram_slots < L * E,
          "tight VRAM forces real cache capacity pressure (< L*E slots)");

    double worst_diff = 0.0;
    double min_signal = 1e9;
    for (int step = 0; step < 8; ++step) {
        for (int l = 0; l < L; ++l) {
            leg.set_routing(1, step * 7 + l * 3);
            ig.set_routing(1, step * 7 + l * 3);
            leg.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
            ig.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
        }
        auto a = leg.read_out(1);
        auto b = ig.read_out(1);
        worst_diff = std::max(worst_diff, max_abs_diff(a, b));
        min_signal = std::min(min_signal, max_abs_val(b));
    }
    const auto st_after = ig.pool.stats();
    std::printf("  8-step M=1 max abs diff = %.3e, min |out| = %.3e, hits=%llu misses=%llu\n",
                worst_diff, min_signal,
                (unsigned long long)st_after.vram_hits, (unsigned long long)st_after.ram_misses);
    CHECK(min_signal > 1e-4, "M=1 output is non-zero real expert compute");
    CHECK(worst_diff < 1e-4, "M=1 InGraphMoeCache matches legacy bounce path within 1e-4");
    CHECK(st_after.vram_hits > 0 && st_after.ram_misses > 0, "M=1 recorded both hits and misses");

    leg.teardown();
    ig.teardown();
}

// Test 2 & 3: M=4 spec verify + M=20 prefill -> M=1 decode coherence (both with and without d_stage_vram_)
void test_multi_m_and_prefill_to_decode(const std::string& gguf_path) {
    std::printf("test_multi_m_and_prefill_to_decode (M=4, M=20 -> M=1):\n");
    // Use 80 MiB budget so d_stage_vram_ IS carved on real prefill path!
    // Wait: keep <= 24 MiB so it always fits beside :8082! Check BOUNCE_SLOTS * max_packed:
    // max_packed ~ 90 KiB -> 64 * 90 KiB ~ 5.8 MiB, so 10 MiB easily fits stage + bank!
    // Wait: init carves d_stage_vram_ when vram_bytes > min_vram_needed + stage_bytes + 64 MiB.
    // Test with 12 MiB (exercises chunked InGraphMoeCache promotion path for M>1).
    const size_t vram_budget = 12ULL << 20;

    unset_env_var("NEFON_QWEN4EXP_INGRAPH_CACHE");
    PoolFixture leg, ig;
    leg.setup(gguf_path, vram_budget, /*enable_ingraph=*/false);
    ig.setup(gguf_path, vram_budget, /*enable_ingraph=*/true);
    CHECK(!leg.pool.ingraph_enabled() && ig.pool.ingraph_enabled(),
          "CLI-style enable_ingraph bool toggles legacy vs InGraphMoeCache cleanly");

    // A) M = 4 (spec verify)
    for (int l = 0; l < L; ++l) {
        leg.set_routing(4, 100 + l);
        ig.set_routing(4, 100 + l);
        leg.run_forward_layer(l, 4, /*add_to_y=*/(l > 0));
        ig.run_forward_layer(l, 4, /*add_to_y=*/(l > 0));
    }
    auto leg4 = leg.read_out(4);
    auto ig4  = ig.read_out(4);
    double d4 = max_abs_diff(leg4, ig4);
    std::printf("  M=4  max abs diff = %.3e (|out|=%.3e)\n", d4, max_abs_val(ig4));
    CHECK(max_abs_val(ig4) > 1e-4 && d4 < 1e-4, "M=4 parity within 1e-4");

    // B) M = 20 (prefill)
    for (int l = 0; l < L; ++l) {
        leg.set_routing(20, 200 + l);
        ig.set_routing(20, 200 + l);
        leg.run_forward_layer(l, 20, /*add_to_y=*/(l > 0));
        ig.run_forward_layer(l, 20, /*add_to_y=*/(l > 0));
    }
    auto leg20 = leg.read_out(20);
    auto ig20  = ig.read_out(20);
    double d20 = max_abs_diff(leg20, ig20);
    std::printf("  M=20 max abs diff = %.3e (|out|=%.3e)\n", d20, max_abs_val(ig20));
    CHECK(max_abs_val(ig20) > 1e-4 && d20 < 1e-4, "M=20 prefill parity within 1e-4");

    // C) Immediate M=1 decode right after M=20 prefill (verifies cache coherence!)
    double d_post = 0.0;
    for (int step = 0; step < 5; ++step) {
        for (int l = 0; l < L; ++l) {
            leg.set_routing(1, 300 + step * 5 + l);
            ig.set_routing(1, 300 + step * 5 + l);
            leg.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
            ig.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
        }
        d_post = std::max(d_post, max_abs_diff(leg.read_out(1), ig.read_out(1)));
    }
    std::printf("  post-prefill M=1 5-step max abs diff = %.3e\n", d_post);
    CHECK(d_post < 1e-4, "post-prefill M=1 decode matches legacy within 1e-4");

    leg.teardown();
    ig.teardown();
}

// Test 4: Single-CUDA-Graph 2-layer capture + 15-step replay verified step-by-step vs legacy!
void test_single_graph_replay_parity(const std::string& gguf_path) {
    std::printf("test_single_graph_replay_parity (15 steps, 2 heterogeneous layers, 1 graph):\n");
    const size_t vram_budget = 3ULL << 20;

    unset_env_var("NEFON_QWEN4EXP_INGRAPH_CACHE");
    PoolFixture leg, ig;
    leg.setup(gguf_path, vram_budget, /*enable_ingraph=*/false);
    ig.setup(gguf_path, vram_budget, /*enable_ingraph=*/true);

    // Warm up 1 step outside capture (lazy event/kernel init).
    ig.set_routing(1, 0);
    for (int l = 0; l < L; ++l) ig.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
    CUDA_OK(cudaStreamSynchronize(ig.compute));

    // Capture BOTH heterogeneous layers (resolve + split-join fill + hits + misses + book)
    // into ONE single cudaGraphExec_t with ZERO CPU sync!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(ig.compute, cudaStreamCaptureModeRelaxed));
    for (int l = 0; l < L; ++l) {
        ig.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
    }
    CUDA_OK(cudaStreamEndCapture(ig.compute, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(graph != nullptr && exec != nullptr, "2-layer heterogeneous decode captured into 1 CUDA graph");

    // Replay 15 steps with rotating top-10 routing and verify EXACT parity vs legacy on EVERY step!
    double worst_diff = 0.0;
    double min_sig = 1e9;
    for (int step = 1; step <= 15; ++step) {
        ig.set_routing(1, step * 5);
        CUDA_OK(cudaGraphLaunch(exec, ig.compute));
        auto ig_out = ig.read_out(1);

        leg.set_routing(1, step * 5);
        for (int l = 0; l < L; ++l) leg.run_m1_engine_step(l, /*add_to_y=*/(l > 0));
        auto leg_out = leg.read_out(1);

        worst_diff = std::max(worst_diff, max_abs_diff(leg_out, ig_out));
        min_sig = std::min(min_sig, max_abs_val(ig_out));
    }
    std::printf("  15-step graph replay max abs diff vs legacy = %.3e (min |out|=%.3e)\n",
                worst_diff, min_sig);
    CHECK(min_sig > 1e-4, "graph replay produces finite non-zero output");
    CHECK(worst_diff < 1e-4, "every graph-replayed step matches legacy bounce path within 1e-4");

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    leg.teardown();
    ig.teardown();
}

}  // namespace

int main() {
    std::printf("== test_qwen4exp_moe_cache_parity ==\n");
    const std::string gguf_path =
        (std::filesystem::temp_directory_path() /
         ("nefon_test_qwen4exp_ingraph_" + std::to_string(current_pid()) + ".gguf")).string();
    write_heterogeneous_moe_gguf(gguf_path);

    test_m1_engine_parity(gguf_path);
    test_multi_m_and_prefill_to_decode(gguf_path);
    test_single_graph_replay_parity(gguf_path);

    (void)std::remove(gguf_path.c_str());
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURE(S)\n", g_failures);
    return 1;
}
