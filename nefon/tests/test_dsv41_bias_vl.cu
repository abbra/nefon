#include "dsv41_kernels.cuh"
#include "dsv41_vision.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;
static void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("[PASS] %s\n", msg);
    } else {
        std::printf("[FAIL] %s\n", msg);
        ++g_fail;
    }
}

int main() {
    using namespace hf::dsv41;
    // Test 1: MoE router uses gate_bias for is_vis=0 and gate_bias_vl for is_vis=1
    const int T = 4, H = 64, E = 384, top_k = 8;
    std::vector<half> h_x(T * H, __float2half(0.0f));
    std::vector<half> h_w(E * H, __float2half(0.0f));
    std::vector<float> h_bias(E, 0.0f);
    std::vector<float> h_bias_vl(E, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        h_bias[10 + k] = 5.0f - 0.1f * k;      // text experts: 10..17
        h_bias_vl[200 + k] = 5.0f - 0.1f * k;  // vision experts: 200..207
    }
    std::vector<uint8_t> h_vis = {0, 1, 0, 1};

    half *d_x = nullptr, *d_w = nullptr, *d_sc = nullptr;
    float *d_b = nullptr, *d_bvl = nullptr, *d_tw = nullptr;
    int32_t *d_ti = nullptr;
    uint8_t *d_vis = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(half));
    cudaMalloc(&d_w, h_w.size() * sizeof(half));
    cudaMalloc(&d_sc, T * E * sizeof(half));
    cudaMalloc(&d_b, E * sizeof(float));
    cudaMalloc(&d_bvl, E * sizeof(float));
    cudaMalloc(&d_tw, T * top_k * sizeof(float));
    cudaMalloc(&d_ti, T * top_k * sizeof(int32_t));
    cudaMalloc(&d_vis, T * sizeof(uint8_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bvl, h_bias_vl.data(), E * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vis, h_vis.data(), T * sizeof(uint8_t), cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    launch_dsv41_moe_route(cublas, d_x, d_w, d_b, 2.5f, T, H, E, top_k, d_ti, d_tw, d_sc, stream, d_bvl, d_vis);
    cudaStreamSynchronize(stream);

    std::vector<int32_t> got_idx(T * top_k);
    cudaMemcpy(got_idx.data(), d_ti, got_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    bool ok_text = true, ok_vis = true;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int e = got_idx[t * top_k + k];
            if (h_vis[t] == 0 && e != 10 + k) ok_text = false;
            if (h_vis[t] == 1 && e != 200 + k) ok_vis = false;
        }
    }
    check(ok_text, "MoE router selects gate.bias experts (10..17) for text tokens (is_vis=0)");
    check(ok_vis,  "MoE router selects gate.bias_vl experts (200..207) for vision tokens (is_vis=1)");

    // Test 2: nullptr fallback (text-only / decode path) uses gate_bias for all tokens
    launch_dsv41_moe_route(cublas, d_x, d_w, d_b, 2.5f, T, H, E, top_k, d_ti, d_tw, d_sc, stream, d_bvl, nullptr);
    cudaStreamSynchronize(stream);
    cudaMemcpy(got_idx.data(), d_ti, got_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    bool ok_null = true;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < top_k; ++k)
            if (got_idx[t * top_k + k] != 10 + k) ok_null = false;
    check(ok_null, "MoE router falls back to gate.bias when d_is_vision_tok == nullptr");

    // Test 3: Super-Res plan_resize at max_image_tokens=2048 preserves native 1920x1080
    Dsv41VisionConfig vc1024;
    vc1024.max_image_tokens = 1024;
    auto pl1024 = Dsv41VisionEncoder::plan_resize(1920, 1080, vc1024);
    Dsv41VisionConfig vc2048;
    vc2048.max_image_tokens = 2048;
    auto pl2048 = Dsv41VisionEncoder::plan_resize(1920, 1080, vc2048);
    check(pl2048.num_tokens() > pl1024.num_tokens() && pl2048.num_tokens() <= 2048 && pl2048.best_w >= 1900,
          "Vision plan_resize(1920x1080) with max_image_tokens=2048 preserves near-native resolution");

    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_sc); cudaFree(d_b);
    cudaFree(d_bvl); cudaFree(d_tw); cudaFree(d_ti); cudaFree(d_vis);
    return g_fail ? 1 : 0;
}
