// GPU CTest for Issue #34: Unique Routed-Expert Fan-Out Telemetry & M=2..16 MoE Verify Parity.
//
// Verifies across M = 2, 4, 8, 12, 15, 16:
//   1. `get_moe_verify_fanout_stats()` reports exact unique active routed experts per M
//      matching synthetic router logits with known disjoint/overlapping expert assignments
//      (including M=15 regression guard for router worklist dispatch!).
//   2. `set_moe_verify_fanout_telemetry(false)` leaves counters at zero.
//   3. MoE outputs with telemetry ON vs OFF are bit-exact identical (`max_abs_diff == 0.0f`).

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"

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

struct GpuBufs {
    std::vector<void*> ptrs;
    ~GpuBufs() { for (void* p : ptrs) if (p) (void)cudaFree(p); }
    template <typename T>
    T* alloc(size_t n, bool zero = true) {
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, n * sizeof(T))));
        if (zero && n > 0) HF_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
};

void setup_exl3_zero(GpuBufs& b, Exl3Linear& lin, int K, int N, int bits) {
    const size_t words = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(16 * bits);
    lin.trellis = b.alloc<uint16_t>(words, true);
    lin.suh = b.alloc<half>(static_cast<size_t>(K), true);
    lin.svh = b.alloc<half>(static_cast<size_t>(N), true);
    lin.in_features = K;
    lin.out_features = N;
    lin.bits = bits;
    lin.bits_x2 = bits * 2;
    lin.codebook = Exl3Codebook::MUL1;
}

} // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA/HIP device available\n");
        return 0;
    }
    HF_CUDA_CHECK(cudaSetDevice(0));
    std::printf("=== Issue #34 MoE Verify Unique-Expert Fan-Out Telemetry GPU Tests ===\n");

    constexpr int D = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int MID = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int NE = ModelConfig::NUM_EXPERTS;     // 256

    GpuBufs b;
    MoEWeights moe{};
    moe.shared_expert_gate = b.alloc<half>(D, true);
    setup_exl3_zero(b, moe.shared_gate, D, MID, 6);
    setup_exl3_zero(b, moe.shared_up,   D, MID, 6);
    setup_exl3_zero(b, moe.shared_down, MID, D, 6);

    // Allocate all 256 expert slots with valid deterministic patterns so arbitrary top-8 ids work cleanly
    const size_t exp_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
    moe.gate_trellis = b.alloc<uint16_t>(exp_stride * NE, true);
    moe.up_trellis   = b.alloc<uint16_t>(exp_stride * NE, true);
    moe.down_trellis = b.alloc<uint16_t>(exp_stride * NE, true);
    moe.gate_suh     = b.alloc<half>(static_cast<size_t>(NE) * D, true);
    moe.gate_svh     = b.alloc<half>(static_cast<size_t>(NE) * MID, true);
    moe.up_suh       = b.alloc<half>(static_cast<size_t>(NE) * D, true);
    moe.up_svh       = b.alloc<half>(static_cast<size_t>(NE) * MID, true);
    moe.down_suh     = b.alloc<half>(static_cast<size_t>(NE) * MID, true);
    moe.down_svh     = b.alloc<half>(static_cast<size_t>(NE) * D, true);
    moe.gate_bits = moe.up_bits = moe.down_bits = 4;
    moe.gate_trellis_stride = moe.up_trellis_stride = moe.down_trellis_stride = exp_stride;

    // Craft orthogonal router_gate [256, 2048] + inputs x [16, 2048]:
    // Token m activates dimension m (= 1.0), and router_gate[e, m] = 10.0 for experts
    // e in [4*m .. 4*m + 7] -> exact overlap of 4 experts between adjacent tokens!
    // Therefore for M tokens, exact unique routed experts = 4*M + 4!
    std::vector<half> h_router(static_cast<size_t>(NE) * D, __float2half(0.0f));
    std::vector<half> h_x(16ULL * D, __float2half(0.0f));
    for (int m = 0; m < 16; ++m) {
        h_x[static_cast<size_t>(m) * D + m] = __float2half(1.0f);
        for (int k = 0; k < 8; ++k) {
            const int eid = 4 * m + k; // max eid for m=15 is 67 < 256
            h_router[static_cast<size_t>(eid) * D + m] = __float2half(10.0f - 0.1f * k);
        }
    }
    half* d_router = b.alloc<half>(h_router.size(), false);
    half* d_x      = b.alloc<half>(h_x.size(), false);
    HF_CUDA_CHECK(cudaMemcpy(d_router, h_router.data(), h_router.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    moe.router_gate = d_router;

    float* d_out_off = b.alloc<float>(16ULL * D, true);
    float* d_out_on  = b.alloc<float>(16ULL * D, true);
    void*  d_scratch = b.alloc<uint8_t>(64ULL << 20, true);

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    const int widths[] = {2, 4, 8, 12, 15, 16};
    for (int M : widths) {
        const uint64_t expected_uniq = static_cast<uint64_t>(4 * M + 4);

        // 1. Telemetry OFF: zero counter increment
        set_moe_verify_fanout_telemetry(false);
        reset_moe_verify_fanout_stats();
        launch_moe_forward(d_x, moe, d_out_off, d_scratch, M, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto st_off = get_moe_verify_fanout_stats();
        check(!st_off.enabled && st_off.total_calls == 0,
              "M=" + std::to_string(M) + " telemetry OFF records 0 calls");

        // 2. Telemetry ON: exact unique routed expert count + bit-exact MoE output parity
        set_moe_verify_fanout_telemetry(true);
        reset_moe_verify_fanout_stats();
        launch_moe_forward(d_x, moe, d_out_on, d_scratch, M, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto st_on = get_moe_verify_fanout_stats();

        std::vector<float> h_off(static_cast<size_t>(M) * D), h_on(static_cast<size_t>(M) * D);
        HF_CUDA_CHECK(cudaMemcpy(h_off.data(), d_out_off, h_off.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_on.data(),  d_out_on,  h_on.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_off.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_off[i] - h_on[i]));
        }

        check(st_on.enabled && st_on.calls[M] == 1 && st_on.unique_experts_sum[M] == expected_uniq,
              "M=" + std::to_string(M) + " exact unique_experts=" + std::to_string(st_on.unique_experts_sum[M]) +
              " (expected " + std::to_string(expected_uniq) + ")");
        check(max_diff == 0.0f,
              "M=" + std::to_string(M) + " telemetry ON vs OFF output bit-exact (diff=" + std::to_string(max_diff) + ")");
    }

    set_moe_verify_fanout_telemetry(false);
    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
