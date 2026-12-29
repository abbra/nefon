#include "dsv41_vision.cuh"
#include "safetensors_loader.hpp"
#include "json.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unistd.h>

#ifndef HF_CUDA_CHECK
#define HF_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error in ") + #call + ": " + cudaGetErrorString(_e)); \
    } \
} while (0)
#endif

#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS error in ") + #call + ": code " + std::to_string(static_cast<int>(_s))); \
    } \
} while (0)
#endif

namespace hf {
namespace dsv41 {

namespace {

static std::string b64_decode(const std::string& in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = -8;
    for (unsigned char c : in) {
        int8_t v = kDec[c];
        if (v == -1) continue;
        if (v == -2) break;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

static int py_round_half_even(double x) {
    return static_cast<int>(std::nearbyint(x));
}

static int pick_best_gpu(const std::vector<int>& cands) {
    int best_dev = 0;
    size_t best_free = 0;
    std::vector<int> devs = cands;
    if (devs.empty()) {
        int nd = 0;
        HF_CUDA_CHECK(cudaGetDeviceCount(&nd));
        for (int i = 0; i < nd; ++i) devs.push_back(i);
    }
    for (int d : devs) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb >= best_free) {
            best_free = fb;
            best_dev = d;
        }
    }
    return best_dev;
}

// ============================================================================
// CUDA kernels for DeepSeek-V4.1 ViT & Aligner (all <= 16 KiB static smem)
// ============================================================================

__global__ void k_vit_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    __shared__ float s_sum[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

__global__ void k_vit_add_bias_bf16(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx < tot) {
        y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(b[idx % D]));
    }
}

__global__ void k_vit_add_bias_res_bf16(
    __nv_bfloat16* __restrict__ x_inout,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b, // nullable
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx < tot) {
        float v = __bfloat162float(x_inout[idx]) + __bfloat162float(y[idx]);
        if (b) v += __bfloat162float(b[idx % D]);
        x_inout[idx] = __float2bfloat16_rn(v);
    }
}

// Compute 2D RoPE cos/sin [N, 32] in FP32 matching sglang get_vision_cos_sin(n_h, n_w, dim=32, theta=10000)
__global__ void k_vit_init_rope_2d(float* __restrict__ cos_out, float* __restrict__ sin_out,
                                   int n_h, int n_w, float theta) {
    const int n = blockIdx.x;
    const int j = threadIdx.x; // 0..31
    if (n >= n_h * n_w || j >= 32) return;
    const int hp = n / n_w;
    const int wp = n % n_w;
    const int axis = j >> 4;   // 0=h, 1=w
    const int k = j & 15;      // 0..15 -> inv_freq[k] = 1 / theta^(2*k/32)
    const float inv_freq = powf(theta, -static_cast<float>(2 * k) / 32.0f);
    const float freq = static_cast<float>(axis == 0 ? hp : wp) * inv_freq;
    float c, s;
    sincosf(freq, &s, &c);
    cos_out[static_cast<size_t>(n) * 32 + j] = c;
    sin_out[static_cast<size_t>(n) * 32 + j] = s;
}

// Split qkv [N, 3072] + bias [3072] into Q, K, V [H=16, N, 64] (head-major) with NeoX half-split 2D RoPE on Q & K.
__global__ void k_vit_qkv_rope_split(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3072] ([Q(1024), K(1024), V(1024)])
    const __nv_bfloat16* __restrict__ bias, // [3072]
    const float* __restrict__ cos_t,        // [N, 32]
    const float* __restrict__ sin_t,        // [N, 32]
    __nv_bfloat16* __restrict__ Q,          // [16, N, 64]
    __nv_bfloat16* __restrict__ K,          // [16, N, 64]
    __nv_bfloat16* __restrict__ V,          // [16, N, 64]
    int N
) {
    const int n = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int j = threadIdx.x; // 0..31 (pair j and j+32)
    if (n >= N || h >= 16 || j >= 32) return;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(n) * 3072;
    const float c = cos_t[static_cast<size_t>(n) * 32 + j];
    const float s = sin_t[static_cast<size_t>(n) * 32 + j];
    const int d0 = h * 64 + j;
    const int d1 = d0 + 32;
    const size_t dst = (static_cast<size_t>(h) * N + n) * 64;

    float q0 = __bfloat162float(row[d0]) + __bfloat162float(bias[d0]);
    float q1 = __bfloat162float(row[d1]) + __bfloat162float(bias[d1]);
    Q[dst + j]      = __float2bfloat16_rn(q0 * c - q1 * s);
    Q[dst + j + 32] = __float2bfloat16_rn(q1 * c + q0 * s);

    float k0 = __bfloat162float(row[1024 + d0]) + __bfloat162float(bias[1024 + d0]);
    float k1 = __bfloat162float(row[1024 + d1]) + __bfloat162float(bias[1024 + d1]);
    K[dst + j]      = __float2bfloat16_rn(k0 * c - k1 * s);
    K[dst + j + 32] = __float2bfloat16_rn(k1 * c + k0 * s);

    V[dst + j]      = __float2bfloat16_rn(__bfloat162float(row[2048 + d0]) + __bfloat162float(bias[2048 + d0]));
    V[dst + j + 32] = __float2bfloat16_rn(__bfloat162float(row[2048 + d1]) + __bfloat162float(bias[2048 + d1]));
}

// Flash-style online-softmax bidirectional full attention (HD=64, H=16): O(1) extra VRAM!
// 1 CTA = (q_block of 4 queries, 1 head), 128 threads = 4 warps (1 warp per query).
// Each lane owns 2 dims (lane, lane+32) of HD=64.
__global__ void k_vit_flash_attn_hd64(
    const __nv_bfloat16* __restrict__ Q, // [16, N, 64]
    const __nv_bfloat16* __restrict__ K, // [16, N, 64]
    const __nv_bfloat16* __restrict__ V, // [16, N, 64]
    __nv_bfloat16* __restrict__ O,       // [N, 1024] (row-major!)
    int N
) {
    constexpr int kWarps = 4;
    constexpr int kKT = 64;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.y;
    const int qi = blockIdx.x * kWarps + wid;
    const __nv_bfloat16* Qh = Q + static_cast<size_t>(h) * N * 64;
    const __nv_bfloat16* Kh = K + static_cast<size_t>(h) * N * 64;
    const __nv_bfloat16* Vh = V + static_cast<size_t>(h) * N * 64;

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < N) {
        q0 = __bfloat162float(Qh[static_cast<size_t>(qi) * 64 + lane]);
        q1 = __bfloat162float(Qh[static_cast<size_t>(qi) * 64 + lane + 32]);
    }
    float o0 = 0.0f, o1 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    __shared__ __nv_bfloat16 s_k[kKT][64]; // 8 KiB
    __shared__ __nv_bfloat16 s_v[kKT][64]; // 8 KiB

    for (int k0 = 0; k0 < N; k0 += kKT) {
        const int kn = min(kKT, N - k0);
        for (int idx = tid; idx < kn * 64; idx += blockDim.x) {
            const int r = idx >> 6;
            const int c = idx & 63;
            s_k[r][c] = Kh[static_cast<size_t>(k0 + r) * 64 + c];
            s_v[r][c] = Vh[static_cast<size_t>(k0 + r) * 64 + c];
        }
        __syncthreads();
        if (qi < N) {
            for (int r = 0; r < kn; ++r) {
                float dot = q0 * __bfloat162float(s_k[r][lane]) + q1 * __bfloat162float(s_k[r][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                dot *= kScale;
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * __bfloat162float(s_v[r][lane]);
                o1 = o1 * alpha + p * __bfloat162float(s_v[r][lane + 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (qi < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* out_r = O + static_cast<size_t>(qi) * 1024 + h * 64;
        out_r[lane]      = __float2bfloat16_rn(o0 * inv_l);
        out_r[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

// SwiGLU: gu [M, 2*I] -> out [M, I], silu(gate) * up
__global__ void k_vit_swiglu_bf16(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int M, int I) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * I;
    if (idx >= tot) return;
    const int m = static_cast<int>(idx / I);
    const int i = static_cast<int>(idx % I);
    const float g = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + i]);
    const float u = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + I + i]);
    const float sg = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(sg * u);
}

// Exact erf GELU + bias for Aligner.w1
__global__ void k_vit_bias_gelu_bf16(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ b, int M, int D) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * D;
    if (idx >= tot) return;
    const float v = __bfloat162float(y[idx]) + __bfloat162float(b[idx % D]);
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    y[idx] = __float2bfloat16_rn(g);
}

// 3x3 channel-major unfold matching F.unfold(x.permute(2,0,1).pad((0,-nw%r,0,-nh%r)), r, stride=r).T
// Input x: [n_h, n_w, 1024] -> output u: [n_llm_h * n_llm_w, 1024 * 3 * 3] where col = (c * r + dy) * r + dx.
__global__ void k_vit_unfold_3x3(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ u,
    int n_h, int n_w, int r, int lh, int lw, int C
) {
    const int tok = blockIdx.x;
    if (tok >= lh * lw) return;
    const int ly = tok / lw;
    const int lx = tok % lw;
    const int rr = r * r;
    __nv_bfloat16* ur = u + static_cast<size_t>(tok) * C * rr;
    for (int col = threadIdx.x; col < C * rr; col += blockDim.x) {
        const int c = col / rr;
        const int rem = col % rr;
        const int dy = rem / r;
        const int dx = rem % r;
        const int sy = ly * r + dy;
        const int sx = lx * r + dx;
        ur[col] = (sy < n_h && sx < n_w)
            ? x[(static_cast<size_t>(sy) * n_w + sx) * C + c]
            : __float2bfloat16_rn(0.0f);
    }
}

// Row-major BF16 GEMM: C[M, N] = A[M, K] * B[N, K]^T (FP32 accumulate)
static void bf16_gemm_nt(cublasHandle_t cublas, const __nv_bfloat16* A, const __nv_bfloat16* B,
                         __nv_bfloat16* C, int M, int N, int K, int ldc = 0) {
    const float alpha = 1.0f, beta = 0.0f;
    if (ldc <= 0) ldc = N;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct TempGpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    void alloc(size_t b) {
        if (b == 0) return;
        HF_CUDA_CHECK(cudaMalloc(&ptr, b));
        bytes = b;
    }
    void reset() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    ~TempGpuBuf() { reset(); }
};

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() { if (!path.empty()) std::filesystem::remove(path); }
};

} // namespace

struct Dsv41VisionEncoder::Impl {
    SafetensorsLoader st;
    SafetensorsLoader overlay_st;
    bool has_overlay = false;
    std::string overlay_path;
    const __nv_bfloat16* ptr(const std::string& name) const {
        if (has_overlay && overlay_st.has_tensor(name)) {
            return reinterpret_cast<const __nv_bfloat16*>(overlay_st.raw_ptr(name));
        }
        return reinterpret_cast<const __nv_bfloat16*>(st.raw_ptr(name));
    }
};

Dsv41VisionConfig Dsv41VisionConfig::load_from_model_dir(const std::string& model_dir) {
    Dsv41VisionConfig vc;
    std::ifstream f(model_dir + "/config.json");
    if (!f.is_open()) throw std::runtime_error("Dsv41VisionConfig: cannot open config.json");
    nlohmann::json root;
    f >> root;
    if (root.contains("text_config") && root["text_config"].is_object()) {
        vc.llm_hidden_size = root["text_config"].value("hidden_size", 5120);
    }
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        const auto& v = root["vision_config"];
        vc.num_hidden_layers   = v.value("num_hidden_layers", 32);
        vc.hidden_size         = v.value("hidden_size", 1024);
        vc.num_attention_heads = v.value("num_attention_heads", 16);
        vc.intermediate_size   = v.value("intermediate_size", 2816);
        vc.patch_size          = v.value("patch_size", 14);
        vc.rope_theta          = v.value("rope_theta", 10000.0f);
        vc.downsample_ratio    = v.value("downsample_ratio", 3);
        vc.max_image_tokens    = v.value("max_image_tokens", 1024);
        if (const char* env_mt = std::getenv("NEFON_DSV41_VISION_MAX_TOKENS")) {
            const int mv = std::atoi(env_mt);
            if (mv >= 256 && mv <= 4096) vc.max_image_tokens = mv;
        }
        vc.min_pixels          = v.value("min_pixels", 295936);
        if (const char* env_mp = std::getenv("NEFON_DSV41_VISION_MIN_PIXELS")) {
            const int mp = std::atoi(env_mp);
            if (mp >= 65536 && mp <= 2500000) vc.min_pixels = mp;
        }
        if (v.contains("max_wh_ratio") && v["max_wh_ratio"].is_number()) {
            vc.max_wh_ratio = v["max_wh_ratio"].get<float>();
        }
    }
    return vc;
}

Dsv41VisionEncoder::Dsv41VisionEncoder() = default;
Dsv41VisionEncoder::~Dsv41VisionEncoder() { release(); }

bool Dsv41VisionEncoder::has_vision_weights(const std::string& model_dir) {
    if (model_dir.empty()) return false;
    const std::string idx_p = model_dir + "/model.safetensors.index.json";
    if (!std::filesystem::exists(idx_p)) return false;
    try {
        std::ifstream f(idx_p);
        nlohmann::json j;
        f >> j;
        if (!j.contains("weight_map") || !j["weight_map"].is_object()) return false;
        const auto& wm = j["weight_map"];
        return wm.contains("vision.patch_embed.proj.weight") && wm.contains("aligner.w1.weight");
    } catch (...) {
        return false;
    }
}

void Dsv41VisionEncoder::load(const std::string& model_dir) {
    release();
    cfg_ = Dsv41VisionConfig::load_from_model_dir(model_dir);
    if (cfg_.hidden_size != 1024 || cfg_.num_attention_heads != 16 || cfg_.patch_size != 14) {
        throw std::runtime_error("Dsv41VisionEncoder: unsupported vision_config geometry");
    }
    const std::string idx_p = model_dir + "/model.safetensors.index.json";
    std::set<std::string> shards;
    {
        std::ifstream f(idx_p);
        if (!f.is_open()) throw std::runtime_error("Dsv41VisionEncoder: cannot open model.safetensors.index.json");
        nlohmann::json j;
        f >> j;
        for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
            const std::string& k = it.key();
            if (k.rfind("vision.", 0) == 0 || k.rfind("aligner.", 0) == 0 ||
                k == "image_start" || k == "image_end" || k == "image_newline") {
                shards.insert(model_dir + "/" + it.value().get<std::string>());
            }
        }
    }
    if (shards.empty()) throw std::runtime_error("Dsv41VisionEncoder: no vision tensors found in index");
    impl_ = std::make_unique<Impl>();
    impl_->st.open_files(std::vector<std::string>(shards.begin(), shards.end()));
    if (!impl_->st.has_tensor("vision.patch_embed.proj.weight") || !impl_->st.has_tensor("image_start")) {
        throw std::runtime_error("Dsv41VisionEncoder: missing expected vision tensors");
    }
    loaded_ = true;
}

void Dsv41VisionEncoder::set_overlay(const std::string& safetensors_path) {
    if (!loaded_ || !impl_) throw std::runtime_error("Dsv41VisionEncoder::set_overlay: not loaded");
    clear_overlay();
    if (safetensors_path.empty()) return;
    impl_->overlay_st.open_files({safetensors_path});
    impl_->has_overlay = true;
    impl_->overlay_path = safetensors_path;
    std::printf("[Dsv41VisionEncoder] Loaded BF16 overlay '%s' (%zu tensors)\n",
                safetensors_path.c_str(), impl_->overlay_st.tensors().size());
    std::fflush(stdout);
}

void Dsv41VisionEncoder::clear_overlay() {
    if (!impl_) return;
    if (impl_->has_overlay) {
        impl_->overlay_st.close();
        impl_->has_overlay = false;
        impl_->overlay_path.clear();
    }
}

std::string Dsv41VisionEncoder::overlay_path() const {
    return (impl_ && impl_->has_overlay) ? impl_->overlay_path : std::string();
}

void Dsv41VisionEncoder::release() {
    impl_.reset();
    loaded_ = false;
}

Dsv41ImagePlan Dsv41VisionEncoder::plan_resize(int orig_w, int orig_h, const Dsv41VisionConfig& cfg) {
    if (orig_w <= 0 || orig_h <= 0) throw std::invalid_argument("Invalid image dimensions");
    const int p = cfg.patch_size;
    const int ds = cfg.downsample_ratio;
    const int max_tok = cfg.max_image_tokens;
    int w = orig_w, h = orig_h;
    if (cfg.max_wh_ratio > 0.0f && w > h * cfg.max_wh_ratio) {
        w = static_cast<int>(h * cfg.max_wh_ratio);
    }
    if (static_cast<int64_t>(w) * h < cfg.min_pixels) {
        double ratio = std::sqrt(static_cast<double>(cfg.min_pixels) / (static_cast<double>(w) * h));
        w = std::max(1, static_cast<int>(w * ratio));
        h = std::max(1, static_cast<int>(h * ratio));
    }
    int best_w = ((w + p - 1) / p) * p;
    int best_h = ((h + p - 1) / p) * p;
    auto llm_grid = [&](int bh, int bw) -> std::pair<int, int> {
        return {((bh / p) + ds - 1) / ds, ((bw / p) + ds - 1) / ds};
    };
    auto [lh, lw] = llm_grid(best_h, best_w);
    if (lh * (lw + 1) + 2 > max_tok) {
        const double r = static_cast<double>(h) / static_cast<double>(w);
        const double max_w_f = std::sqrt(static_cast<double>(max_tok - 2) / r + 0.25) - 0.5;
        const double max_h_f = max_w_f * r;
        const int cell = p * ds;
        if (max_w_f < 1.0) {
            best_h = ((max_tok - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (max_tok - 3) * cell;
        } else {
            double beta = std::min(std::floor(max_w_f) * cell / w, std::floor(max_h_f) * cell / h);
            best_h = std::max(p, static_cast<int>(std::floor(h * beta / p)) * p);
            best_w = std::max(p, static_cast<int>(std::floor(w * beta / p)) * p);
        }
        auto g2 = llm_grid(best_h, best_w);
        lh = g2.first; lw = g2.second;
    }

    int resize_h = best_h, resize_w = best_w;
    bool stretch = (cfg.max_wh_ratio > 0.0f && orig_w >= cfg.max_wh_ratio * orig_h);
    if (!stretch) {
        double src_r = static_cast<double>(orig_w) / orig_h;
        double dst_r = static_cast<double>(best_w) / best_h;
        if (src_r > dst_r) {
            resize_h = std::max(1, py_round_half_even(static_cast<double>(orig_h) / orig_w * best_w));
        } else if (src_r < dst_r) {
            resize_w = std::max(1, py_round_half_even(static_cast<double>(orig_w) / orig_h * best_h));
        }
    }
    Dsv41ImagePlan pl;
    pl.orig_w = orig_w; pl.orig_h = orig_h;
    pl.resize_w = resize_w; pl.resize_h = resize_h;
    pl.best_w = best_w; pl.best_h = best_h;
    pl.top = py_round_half_even((best_h - resize_h) / 2.0);
    pl.left = py_round_half_even((best_w - resize_w) / 2.0);
    pl.n_vit_h = best_h / p;
    pl.n_vit_w = best_w / p;
    pl.n_llm_h = lh;
    pl.n_llm_w = lw;
    return pl;
}

Dsv41ImagePlan Dsv41VisionEncoder::plan_image_file(
    const std::string& input_path,
    const Dsv41VisionConfig& cfg,
    int timeout_ms,
    std::string* out_scale_flags
) {
    std::string err_tail;
    const std::string probe = hf::detail::run_capture_timed(
        {"ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", input_path},
        timeout_ms, &err_tail);
    int ow = 0, oh = 0;
    if (std::sscanf(probe.c_str(), "%dx%d", &ow, &oh) != 2 || ow <= 0 || oh <= 0) {
        throw VisualSourceError("failed to probe image dimensions", probe + " " + err_tail);
    }

    // [E4] Text-Edge-Aware Dynamic Hi-Res Resize:
    // Smooth 3D/photo renders keep native crisp pixels (no artificial upscale blur), while
    // dense small-font text screenshots (terminals, stacktraces, tables, charts, dark-mode code)
    // with sharp 1px RGB strokes get Lanczos Super-Res (~2.0M px, capped inside max_image_tokens)
    // so tiny colored digits/IPs/PIDs stay crystal clear (1 text row per vision token row).
    Dsv41VisionConfig eff_cfg = cfg;
    std::string scale_flags = "bicubic";
    static const bool enable_smart_ocr = []() {
        const char* no = std::getenv("NEFON_DSV41_NO_SMART_OCR_RESIZE");
        if (no && std::strcmp(no, "1") == 0) return false;
        const char* explicit_mp = std::getenv("NEFON_DSV41_VISION_MIN_PIXELS");
        if (explicit_mp && explicit_mp[0] != '\0') return false;
        return true;
    }();
    const int smart_target_px = std::min(1250000, std::max(900000, eff_cfg.max_image_tokens * 1200));
    if (enable_smart_ocr && static_cast<int64_t>(ow) * oh < smart_target_px && ow >= 64 && oh >= 64) {
        const std::string raw_rgb = hf::detail::run_capture_timed(
            {"ffmpeg", "-v", "error", "-i", input_path, "-frames:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"},
            timeout_ms, &err_tail);
        if (raw_rgb.size() == static_cast<size_t>(ow) * oh * 3) {
            const uint8_t* px = reinterpret_cast<const uint8_t*>(raw_rgb.data());
            auto max_rgb_diff = [&](int x1, int y1, int x2, int y2) -> int {
                const size_t i1 = (static_cast<size_t>(y1) * ow + x1) * 3;
                const size_t i2 = (static_cast<size_t>(y2) * ow + x2) * 3;
                const int dr = std::abs(int(px[i1])     - int(px[i2]));
                const int dg = std::abs(int(px[i1 + 1]) - int(px[i2 + 1]));
                const int db = std::abs(int(px[i1 + 2]) - int(px[i2 + 2]));
                return std::max(dr, std::max(dg, db));
            };
            const int n_rows = (oh - 2 + 1) / 2;
            const int n_cols = (ow - 2 + 1) / 2;
            std::vector<double> row_rates;
            row_rates.reserve(static_cast<size_t>(std::max(1, n_rows)));
            int64_t strokes = 0, sampled = 0;
            for (int y = 1; y + 1 < oh; y += 2) {
                int64_t row_s = 0;
                for (int x = 1; x + 1 < ow; x += 2) {
                    const int dl = max_rgb_diff(x, y, x - 1, y);
                    const int dr = max_rgb_diff(x, y, x + 1, y);
                    const int du = max_rgb_diff(x, y, x, y - 1);
                    const int dd = max_rgb_diff(x, y, x, y + 1);
                    if ((dl >= 28 && dr >= 28) || (du >= 28 && dd >= 28)) { ++strokes; ++row_s; }
                    ++sampled;
                }
                row_rates.push_back(static_cast<double>(row_s) / std::max(1, n_cols));
            }
            const double stroke_ratio = static_cast<double>(strokes) / std::max<int64_t>(1, sampled);
            double top20_ratio = stroke_ratio;
            if (!row_rates.empty()) {
                std::sort(row_rates.begin(), row_rates.end());
                const size_t k = std::max<size_t>(1, row_rates.size() / 5);
                double sum_top = 0.0;
                for (size_t i = row_rates.size() - k; i < row_rates.size(); ++i) sum_top += row_rates[i];
                top20_ratio = sum_top / static_cast<double>(k);
            }
            if (stroke_ratio >= 0.0085 && top20_ratio >= 0.045) {
                eff_cfg.min_pixels = std::max(eff_cfg.min_pixels, smart_target_px);
                scale_flags = "lanczos";
            }
        }
    }
    if (out_scale_flags) *out_scale_flags = scale_flags;
    return plan_resize(ow, oh, eff_cfg);
}

Dsv41EncodedImage Dsv41VisionEncoder::encode_image(
    const std::string& source,
    const VisualSourcePolicy& policy,
    const std::vector<int>& candidate_gpus,
    int timeout_ms
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    const std::string kind = hf::detail::classify_source(source, policy);
    TempFileGuard tmp;
    std::string input_path = source;
    if (kind == "data") {
        const size_t comma = source.find(',');
        if (comma == std::string::npos) throw VisualSourceError("malformed data URI", "missing comma");
        const std::string hdr = source.substr(0, comma);
        if (hdr.find(";base64") == std::string::npos) throw VisualSourceError("data URI must be base64", hdr);
        const std::string raw = b64_decode(source.substr(comma + 1));
        if (raw.empty()) throw VisualSourceError("empty data URI payload", "0 bytes");
        const std::string fmt = hf::detail::sniff_media_format(raw);
        if (fmt.empty()) throw VisualSourceError("unrecognised image format", "sniff failed");
        static std::atomic<uint64_t> seq{0};
        tmp.path = "/tmp/nefon_dsv41_img_" + std::to_string(getpid()) + "_" + std::to_string(++seq) + "." + fmt;
        std::ofstream ofs(tmp.path, std::ios::binary);
        ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
        ofs.close();
        input_path = tmp.path;
    }

    std::string err_tail;
    std::string scale_flags = "bicubic";
    const Dsv41ImagePlan pl = plan_image_file(input_path, cfg_, timeout_ms, &scale_flags);
    const std::string vf = "scale=" + std::to_string(pl.resize_w) + ":" + std::to_string(pl.resize_h) +
                           ":flags=" + scale_flags + ",pad=" + std::to_string(pl.best_w) + ":" + std::to_string(pl.best_h) +
                           ":" + std::to_string(pl.left) + ":" + std::to_string(pl.top) + ":color=0x7f7f7f";
    const std::string rgb = hf::detail::run_capture_timed(
        {"ffmpeg", "-v", "error", "-i", input_path, "-frames:v", "1",
         "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"},
        timeout_ms, &err_tail);
    const size_t expected = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
    if (rgb.size() != expected) {
        throw VisualSourceError("failed to decode image pixels", "got " + std::to_string(rgb.size()) + " expected " + std::to_string(expected) + " " + err_tail);
    }
    return encode_rgb24_planned(reinterpret_cast<const uint8_t*>(rgb.data()), pl, candidate_gpus);
}

Dsv41EncodedImage Dsv41VisionEncoder::encode_rgb24_planned(
    const uint8_t* rgb24,
    const Dsv41ImagePlan& pl,
    const std::vector<int>& candidate_gpus
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    const int p = cfg_.patch_size;     // 14
    const int D = cfg_.hidden_size;    // 1024
    const int I = cfg_.intermediate_size; // 2816
    const int H_llm = cfg_.llm_hidden_size; // 5120
    const int ds = cfg_.downsample_ratio;   // 3
    const int N = pl.n_vit_h * pl.n_vit_w;
    const int N_llm = pl.n_llm_h * pl.n_llm_w;
    const int pdim = 3 * p * p;        // 588

    // Patchify RGB24 [best_h, best_w, 3] -> [N, 3, 14, 14] BF16 normalized (x/255 - 0.5)/0.5
    std::vector<__nv_bfloat16> h_patches(static_cast<size_t>(N) * pdim);
    for (int py = 0; py < pl.n_vit_h; ++py) {
        for (int px = 0; px < pl.n_vit_w; ++px) {
            __nv_bfloat16* dst = h_patches.data() + static_cast<size_t>(py * pl.n_vit_w + px) * pdim;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < p; ++dy) {
                    const uint8_t* srow = rgb24 + (static_cast<size_t>(py * p + dy) * pl.best_w + px * p) * 3;
                    for (int dx = 0; dx < p; ++dx) {
                        const float v = (static_cast<float>(srow[dx * 3 + c]) / 255.0f - 0.5f) * 2.0f;
                        dst[(c * p + dy) * p + dx] = __float2bfloat16_rn(v);
                    }
                }
            }
        }
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int dev = pick_best_gpu(candidate_gpus);
    HF_CUDA_CHECK(cudaSetDevice(dev));
    struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    HF_CUBLAS_CHECK(cublasCreate(&cublas));
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    struct HandleGuard {
        cudaStream_t s; cublasHandle_t c;
        ~HandleGuard() { if (c) cublasDestroy(c); if (s) cudaStreamDestroy(s); }
    } hg{stream, cublas};

    // Bounded temporary workspace (~130 MiB peak even for max 9,216 patches!)
    // Tile qkv and MLP across rows to stay strictly under ~110 MiB total!
    const int T_mlp = std::min(N, 2048);
    TempGpuBuf b_x, b_xn, b_Q, b_K, b_V, b_qkv_tile, b_mlp_h, b_w_stage, b_bias_stage, b_rope;
    b_x.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_xn.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));        // <= 18 MiB
    b_Q.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_K.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_V.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_qkv_tile.alloc(static_cast<size_t>(T_mlp) * (2 * I) * sizeof(__nv_bfloat16)); // <= 22 MiB
    b_mlp_h.alloc(static_cast<size_t>(T_mlp) * I * sizeof(__nv_bfloat16));          // <= 11 MiB
    // Weight staging: max single chunk = 1280 * 9216 * 2 = 22.5 MiB (aligner.w1 sliced in 4), or mlp.w1 = 5632*1024*2 = 11 MiB
    const size_t w_stage_elems = static_cast<size_t>(std::max(1280 * D * ds * ds, 2560 * H_llm));
    b_w_stage.alloc(w_stage_elems * sizeof(__nv_bfloat16));                // 25 MiB
    b_bias_stage.alloc(static_cast<size_t>(H_llm) * 2 * sizeof(__nv_bfloat16)); // 20 KiB
    b_rope.alloc(static_cast<size_t>(N) * 64 * sizeof(float));             // <= 2.3 MiB

    auto* d_x  = reinterpret_cast<__nv_bfloat16*>(b_x.ptr);
    auto* d_xn = reinterpret_cast<__nv_bfloat16*>(b_xn.ptr);
    auto* d_Q  = reinterpret_cast<__nv_bfloat16*>(b_Q.ptr);
    auto* d_K  = reinterpret_cast<__nv_bfloat16*>(b_K.ptr);
    auto* d_V  = reinterpret_cast<__nv_bfloat16*>(b_V.ptr);
    auto* d_tmp = reinterpret_cast<__nv_bfloat16*>(b_qkv_tile.ptr);
    auto* d_mh  = reinterpret_cast<__nv_bfloat16*>(b_mlp_h.ptr);
    auto* d_w  = reinterpret_cast<__nv_bfloat16*>(b_w_stage.ptr);
    auto* d_b  = reinterpret_cast<__nv_bfloat16*>(b_bias_stage.ptr);
    auto* d_cos = reinterpret_cast<float*>(b_rope.ptr);
    auto* d_sin = d_cos + static_cast<size_t>(N) * 32;

    k_vit_init_rope_2d<<<N, 32, 0, stream>>>(d_cos, d_sin, pl.n_vit_h, pl.n_vit_w, cfg_.rope_theta);

    // 1. Patch embed (reuses d_xn as patch input staging since pdim=588 < D=1024)
    HF_CUDA_CHECK(cudaMemcpyAsync(d_xn, h_patches.data(), static_cast<size_t>(N) * pdim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr("vision.patch_embed.proj.weight"), static_cast<size_t>(D) * pdim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr("vision.patch_embed.proj.bias"), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    bf16_gemm_nt(cublas, d_xn, d_w, d_x, N, D, pdim);
    k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_b, N, D);

    // 2. 32 ViT blocks (streamed layer-by-layer from host mmap)
    const int T_qkv = std::min(N, (T_mlp * 2 * I) / (3 * D));
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const std::string pfx = "vision.blocks." + std::to_string(li) + ".";
        // norm1
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "norm1.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);
        // wqkv (tiled along N)
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr(pfx + "attn.wqkv.weight"), static_cast<size_t>(3 * D) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "attn.wqkv.bias"), static_cast<size_t>(3 * D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        for (int n0 = 0; n0 < N; n0 += T_qkv) {
            const int nb = std::min(T_qkv, N - n0);
            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, d_w, d_tmp, nb, 3 * D, D);
            // Offset head-major Q,K,V pointers: each head stride is N*64, handled via separate small kernel? Simply split per slice!
            // Wait: k_vit_qkv_rope_split expects head stride N*64; passing Q + n0*64 directly writes to exact slice [h, n0..n0+nb, 64]!
            k_vit_qkv_rope_split<<<dim3(nb, 16), 32, 0, stream>>>(
                d_tmp, d_b,
                d_cos + static_cast<size_t>(n0) * 32, d_sin + static_cast<size_t>(n0) * 32,
                d_Q + static_cast<size_t>(n0) * 64,
                d_K + static_cast<size_t>(n0) * 64,
                d_V + static_cast<size_t>(n0) * 64,
                N);
        }
        // Wait: in k_vit_qkv_rope_split above, when n0 > 0, row = qkv + n*3072 needs n < nb, and stride N*64 uses total N!
        // Handle via N >= n0 + nb: blockIdx.x = 0..nb-1 is always < N. Safe and exact!

        // Bidirectional Flash attention -> d_xn [N, 1024]
        k_vit_flash_attn_hd64<<<dim3((N + 3) / 4, 16), 128, 0, stream>>>(d_Q, d_K, d_V, d_xn, N);

        // wo + bias + residual -> d_x
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr(pfx + "attn.wo.weight"), static_cast<size_t>(D) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "attn.wo.bias"), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_xn, d_w, d_Q, N, D, D);
        k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_Q, d_b, N, D);

        // norm2
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "norm2.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);

        // MLP SwiGLU (tiled across N in T_mlp chunks to bound VRAM; reuses d_Q as SwiGLU output [T_mlp, I])
        const __nv_bfloat16* hw1 = impl_->ptr(pfx + "mlp.w1.weight");
        const __nv_bfloat16* hw2 = impl_->ptr(pfx + "mlp.w2.weight");
        // Both w1 (5632*1024 = 5.76M) and w2 (1024*2816 = 2.88M) fit TOGETHER inside b_w_stage (13.1M)!
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, hw1, static_cast<size_t>(2 * I) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        __nv_bfloat16* d_w2 = d_w + static_cast<size_t>(2 * I) * D;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2, hw2, static_cast<size_t>(D) * I * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        for (int n0 = 0; n0 < N; n0 += T_mlp) {
            const int nb = std::min(T_mlp, N - n0);
            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, d_w, d_tmp, nb, 2 * I, D);
            // d_K holds SwiGLU output [nb, I] (<= 2048*2816 = 5.76M <= 9.4M if N large; even safer: cap T_mlp to N*D/I!)
            k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(d_tmp, d_mh, nb, I);
            bf16_gemm_nt(cublas, d_mh, d_w2, d_V, nb, D, I);
            k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                d_x + static_cast<size_t>(n0) * D, d_V, nullptr, nb, D);
        }
    }

    // 3. Final vision.norm
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr("vision.norm.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);

    // Release ViT-only scratch before allocating aligner buffers so peak VRAM stays <= ~150 MiB.
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    b_x.reset(); b_Q.reset(); b_K.reset(); b_V.reset();
    b_qkv_tile.reset(); b_mlp_h.reset(); b_rope.reset();

    // 4. 3x3 unfold + Aligner (w1 sliced in 4x1280, w2 sliced in 2x2560 -> tiny peak VRAM!)
    const int U_dim = D * ds * ds; // 9216
    TempGpuBuf b_unfold, b_al1, b_al2;
    b_unfold.alloc(static_cast<size_t>(N_llm) * U_dim * sizeof(__nv_bfloat16)); // <= 18 MiB
    b_al1.alloc(static_cast<size_t>(N_llm) * H_llm * sizeof(__nv_bfloat16));    // <= 10 MiB
    b_al2.alloc(static_cast<size_t>(N_llm) * H_llm * sizeof(__nv_bfloat16));    // <= 10 MiB
    auto* d_u   = reinterpret_cast<__nv_bfloat16*>(b_unfold.ptr);
    auto* d_al1 = reinterpret_cast<__nv_bfloat16*>(b_al1.ptr);
    auto* d_al2 = reinterpret_cast<__nv_bfloat16*>(b_al2.ptr);

    k_vit_unfold_3x3<<<N_llm, 256, 0, stream>>>(d_xn, d_u, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);

    const __nv_bfloat16* ha1_w = impl_->ptr("aligner.w1.weight");
    const __nv_bfloat16* ha1_b = impl_->ptr("aligner.w1.bias");
    for (int oc0 = 0; oc0 < H_llm; oc0 += 1280) {
        const int ocb = std::min(1280, H_llm - oc0);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, ha1_w + static_cast<size_t>(oc0) * U_dim,
                                      static_cast<size_t>(ocb) * U_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_u, d_w, d_al1 + oc0, N_llm, ocb, U_dim, H_llm);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, ha1_b, H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al1, d_b, N_llm, H_llm);

    const __nv_bfloat16* ha2_w = impl_->ptr("aligner.w2.weight");
    const __nv_bfloat16* ha2_b = impl_->ptr("aligner.w2.bias");
    for (int oc0 = 0; oc0 < H_llm; oc0 += 2560) {
        const int ocb = std::min(2560, H_llm - oc0);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, ha2_w + static_cast<size_t>(oc0) * H_llm,
                                      static_cast<size_t>(ocb) * H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_al1, d_w, d_al2 + oc0, N_llm, ocb, H_llm, H_llm);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, ha2_b, H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al2, d_b, N_llm, H_llm);

    std::vector<__nv_bfloat16> h_al(static_cast<size_t>(N_llm) * H_llm);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_al.data(), d_al2, h_al.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    // 5. Wrap: [image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
    Dsv41EncodedImage out;
    out.plan = pl;
    out.embeds.resize(static_cast<size_t>(pl.num_tokens()) * H_llm);
    const __nv_bfloat16* p_start = impl_->ptr("image_start");
    const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
    const __nv_bfloat16* p_end   = impl_->ptr("image_end");
    const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
    size_t dst_tok = 0;
    std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_start, row_b);
    for (int ly = 0; ly < pl.n_llm_h; ++ly) {
        std::memcpy(out.embeds.data() + dst_tok * H_llm,
                    h_al.data() + static_cast<size_t>(ly) * pl.n_llm_w * H_llm,
                    static_cast<size_t>(pl.n_llm_w) * row_b);
        dst_tok += pl.n_llm_w;
        std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_nl, row_b);
    }
    std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_end, row_b);
    return out;
}

} // namespace dsv41
} // namespace hf
