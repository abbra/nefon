#include "dsv41_sidecar.cuh"
#include "safetensors_loader.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hf {
namespace dsv41 {

namespace {

inline void sc_cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("Dsv41Sidecar CUDA error at ") + file + ":" + std::to_string(line) +
            ": " + cudaGetErrorString(err));
    }
}
#define SC_CUDA_CHECK(x) sc_cuda_check((x), __FILE__, __LINE__)

inline float bf16_to_f32_host(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float fp16_to_f32_host(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    return __half2float(__half(hr));
}

std::vector<float> read_tensor_f32(const SafetensorsLoader& st, const std::string& name) {
    const auto& info = st.get_info(name);
    size_t n = 1;
    for (int64_t d : info.shape) n *= static_cast<size_t>(d);
    std::vector<float> out(n);
    const void* raw = st.raw_ptr(name);
    if (info.dtype == "F32") {
        std::memcpy(out.data(), raw, n * sizeof(float));
    } else if (info.dtype == "BF16") {
        const auto* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(p[i]);
    } else if (info.dtype == "F16") {
        const auto* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32_host(p[i]);
    } else {
        throw std::runtime_error("Dsv41Sidecar: unsupported dtype " + info.dtype + " for " + name);
    }
    return out;
}

std::vector<half> read_tensor_f16(const SafetensorsLoader& st, const std::string& name) {
    auto f32 = read_tensor_f32(st, name);
    std::vector<half> out(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) out[i] = __float2half_rn(f32[i]);
    return out;
}

// Transpose [H, R] -> [R, H] on host at load time for 100% coalesced GPU up-projection loads.
std::vector<half> transpose_f16_hr_to_rh(const std::vector<half>& src, int H, int R) {
    std::vector<half> dst(static_cast<size_t>(R) * H);
    for (int h = 0; h < H; ++h) {
        const size_t srow = static_cast<size_t>(h) * R;
        for (int j = 0; j < R; ++j) {
            dst[static_cast<size_t>(j) * H + h] = src[srow + j];
        }
    }
    return dst;
}

float read_scalar_f32(const SafetensorsLoader& st, const std::string& name, float def_val) {
    if (!st.has_tensor(name)) return def_val;
    auto v = read_tensor_f32(st, name);
    return v.empty() ? def_val : v[0];
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Down-projection: mid[m, j] = act(dot(x[m, :], A[j, :])) * (combined_scale * alpha_m)
// Grid: (r, M), Block: 256 (8 warps)
// Domain router gate: g[m, 0..K-1] = softmax((dot(x[m], W[k]) + b[k]) / tau)
// Grid: (1, M), Block: 256 (8 warps)
__global__ void k_dsv41_sidecar_moe_gate(
    const half*  __restrict__ x,         // [M, H]
    const half*  __restrict__ W,         // [K, H]
    const float* __restrict__ b,         // [K] nullable
    float* __restrict__ g_out,           // [M, K]
    int M, int H, int K, float inv_tau,
    bool mask_head3_all,
    uint32_t mask_head3_row_bits
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const bool drop_h3 = (K == 4) && (mask_head3_all || (m < 32 && (((mask_head3_row_bits >> m) & 1u) != 0u)));
    const int K_eff = drop_h3 ? 3 : K;
    const half* xrow = x + static_cast<size_t>(m) * H;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float smem[8];
    __shared__ float s_logits[Dsv41SidecarSlot::kMaxMoeK];

    for (int k = 0; k < K_eff; ++k) {
        const half* wrow = W + static_cast<size_t>(k) * H;
        float acc = 0.0f;
        if ((H & 7) == 0) {
            const int vec_n = H >> 3;
            const uint4* xv = reinterpret_cast<const uint4*>(xrow);
            const uint4* wv = reinterpret_cast<const uint4*>(wrow);
            for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
                const uint4 x8 = __ldg(xv + i);
                const uint4 w8 = __ldg(wv + i);
                const half2* xh = reinterpret_cast<const half2*>(&x8);
                const half2* wh = reinterpret_cast<const half2*>(&w8);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __half22float2(xh[u]);
                    float2 wf = __half22float2(wh[u]);
                    acc += xf.x * wf.x + xf.y * wf.y;
                }
            }
        } else {
            for (int i = threadIdx.x; i < H; i += blockDim.x) {
                acc += __half2float(xrow[i]) * __half2float(wrow[i]);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                s_logits[k] = (v + (b ? b[k] : 0.0f)) * inv_tau;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = s_logits[0];
        for (int k = 1; k < K_eff; ++k) mx = fmaxf(mx, s_logits[k]);
        float denom = 0.0f;
        float ex[Dsv41SidecarSlot::kMaxMoeK];
        for (int k = 0; k < K_eff; ++k) {
            ex[k] = expf(s_logits[k] - mx);
            denom += ex[k];
        }
        float inv_d = 1.0f / fmaxf(denom, 1e-12f);
        for (int k = 0; k < K_eff; ++k) {
            g_out[static_cast<size_t>(m) * K + k] = ex[k] * inv_d;
        }
        for (int k = K_eff; k < K; ++k) {
            g_out[static_cast<size_t>(m) * K + k] = 0.0f;
        }
    }
}

__global__ void k_dsv41_sidecar_lora_down(
    const half* __restrict__ x,          // [M, H]
    const half* __restrict__ A,          // [r_total, H]
    float* __restrict__ mid,             // [M, r_slice]
    int M, int H, int r_slice, int r_offset,
    float combined_scale,
    float scalar_alpha,
    const float* __restrict__ row_alphas,
    bool use_silu,
    const float* __restrict__ moe_gates, // [M, moe_K] optional
    int moe_K,
    int moe_r_per_head
) {
    const int jl = blockIdx.x;
    const int m = blockIdx.y;
    if (jl >= r_slice || m >= M) return;
    const int j = r_offset + jl;
    const float a = row_alphas ? row_alphas[m] : scalar_alpha;
    if (a <= 0.0f) {
        if (threadIdx.x == 0) mid[static_cast<size_t>(m) * r_slice + jl] = 0.0f;
        return;
    }

    const half* xrow = x + static_cast<size_t>(m) * H;
    const half* arow = A + static_cast<size_t>(j) * H;
    float acc = 0.0f;
    if ((H & 7) == 0) {
        const int vec_n = H >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xrow);
        const uint4* av = reinterpret_cast<const uint4*>(arow);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            const uint4 x8 = __ldg(xv + i);
            const uint4 a8 = __ldg(av + i);
            const half2* xh = reinterpret_cast<const half2*>(&x8);
            const half2* ah = reinterpret_cast<const half2*>(&a8);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __half22float2(xh[u]);
                float2 af = __half22float2(ah[u]);
                acc += xf.x * af.x + xf.y * af.y;
            }
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            acc += __half2float(xrow[i]) * __half2float(arow[i]);
        }
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            if (use_silu) {
                v = v / (1.0f + expf(-v));
            }
            float gmul = 1.0f;
            if (moe_gates && moe_K > 0 && moe_r_per_head > 0) {
                const int hk = j / moe_r_per_head;
                gmul = moe_gates[static_cast<size_t>(m) * moe_K + hk];
            }
            mid[static_cast<size_t>(m) * r_slice + jl] = v * combined_scale * a * gmul;
        }
    }
}

// Up-projection (legacy [H, r] layout for external callers/unit tests):
//   y[m, h] += sum_{jl < r_slice} mid[m, jl] * B[h, r_offset + jl]
// Grid: ((H + 255) / 256, M), Block: 256
__global__ void k_dsv41_sidecar_lora_up(
    const float* __restrict__ mid,       // [M, r_slice] (already scaled by alpha_m * combined_scale)
    const half*  __restrict__ B,         // [H, r_total]
    float* __restrict__ y,               // [M, H]
    int M, int H, int r_total, int r_slice, int r_offset,
    float scalar_alpha,
    const float* __restrict__ row_alphas
) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return;
    const float a = row_alphas ? row_alphas[m] : scalar_alpha;
    if (a <= 0.0f) return;

    __shared__ float s_mid[Dsv41SidecarSlot::kMaxRank];
    const float* mrow = mid + static_cast<size_t>(m) * r_slice;
    for (int jl = threadIdx.x; jl < r_slice; jl += blockDim.x) {
        s_mid[jl] = mrow[jl];
    }
    __syncthreads();

    const half* brow = B + static_cast<size_t>(h) * r_total + r_offset;
    float sum = 0.0f;
    for (int jl = 0; jl < r_slice; ++jl) {
        sum += s_mid[jl] * __half2float(__ldg(brow + jl));
    }
    y[static_cast<size_t>(m) * H + h] += sum;
}

// Coalesced Up-projection ([r_total, H] transposed layout, vectorized half2 loads):
//   y[m, h] += sum_{jl < r_slice} mid[m, jl] * B_T[r_offset + jl, h]
// Every warp reads 64 contiguous halfs (128 B cacheline) per rank step -> 16x less DRAM traffic!
// Grid: (((H >> 1) + 255) / 256, M), Block: 256
__global__ void k_dsv41_sidecar_lora_up_T(
    const float* __restrict__ mid,       // [M, r_slice]
    const half*  __restrict__ B_T,       // [r_total, H]
    float* __restrict__ y,               // [M, H]
    int M, int H, int r_slice, int r_offset,
    float scalar_alpha,
    const float* __restrict__ row_alphas
) {
    const int h2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    const int H2 = H >> 1;
    if (h2 >= H2 || m >= M) return;
    const float a = row_alphas ? row_alphas[m] : scalar_alpha;
    if (a <= 0.0f) return;

    __shared__ float s_mid[Dsv41SidecarSlot::kMaxRank];
    const float* mrow = mid + static_cast<size_t>(m) * r_slice;
    for (int jl = threadIdx.x; jl < r_slice; jl += blockDim.x) {
        s_mid[jl] = mrow[jl];
    }
    __syncthreads();

    const half2* bt2 = reinterpret_cast<const half2*>(B_T + static_cast<size_t>(r_offset) * H) + h2;
    float s0 = 0.0f, s1 = 0.0f;
    for (int jl = 0; jl < r_slice; ++jl) {
        const float w = s_mid[jl];
        const float2 bv = __half22float2(__ldg(bt2 + static_cast<size_t>(jl) * H2));
        s0 += w * bv.x;
        s1 += w * bv.y;
    }
    float2* y2 = reinterpret_cast<float2*>(y + static_cast<size_t>(m) * H);
    float2 cur = y2[h2];
    cur.x += s0;
    cur.y += s1;
    y2[h2] = cur;
}

// Runtime Unbound Activation Subspace Orthogonalization:
//   h[m, c, :] -= (layer_scale * alpha_m) * sum_{j < k} dot(U[j], h[m, c, :]) * U[j]
// Grid: (hc, M), Block: 256 (8 warps)
__global__ void k_dsv41_unbound_project(
    float* __restrict__ h,               // [M, hc, H]
    const float* __restrict__ U,         // [k, H] orthonormal rows
    int M, int H, int hc, int k,
    float layer_scale,
    float scalar_alpha,
    const float* __restrict__ row_alphas
) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    if (c >= hc || m >= M) return;
    const float a = (row_alphas ? row_alphas[m] : scalar_alpha) * layer_scale;
    if (a <= 0.0f) return;

    float* hrow = h + (static_cast<size_t>(m) * hc + c) * H;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float smem[8];
    __shared__ float s_dots[Dsv41SidecarSlot::kMaxProjK];

    // 1. Compute k dot products dot(U[j], hrow)
    for (int j = 0; j < k; ++j) {
        const float* urow = U + static_cast<size_t>(j) * H;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            acc += __ldg(urow + i) * hrow[i];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_dots[j] = v * a;
        }
        __syncthreads();
    }

    // 2. Subtract projection sum_j (a * dot_j) * U[j]
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float sub = 0.0f;
        #pragma unroll
        for (int j = 0; j < Dsv41SidecarSlot::kMaxProjK; ++j) {
            if (j < k) sub += s_dots[j] * __ldg(U + static_cast<size_t>(j) * H + i);
        }
        hrow[i] -= sub;
    }
}

} // namespace

void Dsv41SidecarSlot::release() {
    if (!loaded && layers.empty() && d_mid_scratch.empty()) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int r = 0; r < num_ranks; ++r) {
        if (r < static_cast<int>(gpus.size())) {
            cudaSetDevice(gpus[r]);
        }
        if (r < static_cast<int>(layers.size())) {
            for (auto& ld : layers[r]) {
                if (ld.ffn_A)        cudaFree(ld.ffn_A);
                if (ld.ffn_B)        cudaFree(ld.ffn_B);
                if (ld.mlp_A)        cudaFree(ld.mlp_A);
                if (ld.mlp_B)        cudaFree(ld.mlp_B);
                if (ld.gate_bias)    cudaFree(ld.gate_bias);
                if (ld.gate_bias_vl) cudaFree(ld.gate_bias_vl);
                if (ld.moe_W)        cudaFree(ld.moe_W);
                if (ld.moe_b)        cudaFree(ld.moe_b);
                if (ld.moe_A)        cudaFree(ld.moe_A);
                if (ld.moe_B)        cudaFree(ld.moe_B);
                if (ld.unbound_U)    cudaFree(ld.unbound_U);
            }
        }
        if (r < static_cast<int>(d_mid_scratch.size()) && d_mid_scratch[r]) {
            cudaFree(d_mid_scratch[r]);
        }
        if (r < static_cast<int>(d_gate_scratch.size()) && d_gate_scratch[r]) {
            cudaFree(d_gate_scratch[r]);
        }
    }
    cudaSetDevice(prev_dev);
    layers.clear();
    d_mid_scratch.clear();
    d_gate_scratch.clear();
    gpus.clear();
    path.clear();
    loaded = false;
    num_ranks = 0;
    num_layers = 0;
    hidden_size = 0;
    n_experts = 0;
    active_ffn_layers = 0;
    active_bias_layers = 0;
    active_unbound_layers = 0;
    scratch_max_m = 0;
}

void Dsv41SidecarSlot::load(
    const std::string& safetensors_path,
    const std::vector<int>& dev_gpus,
    int n_layers, int H, int E, int max_m
) {
    release();
    if (safetensors_path.empty()) return;
    if (dev_gpus.empty() || n_layers <= 0 || n_layers > kMaxLayers) {
        throw std::invalid_argument("Dsv41SidecarSlot::load: invalid geometry");
    }

    SafetensorsLoader st;
    st.open_files({safetensors_path});

    num_ranks = static_cast<int>(dev_gpus.size());
    gpus = dev_gpus;
    num_layers = n_layers;
    hidden_size = H;
    n_experts = E;
    scratch_max_m = max_m;
    layers.assign(num_ranks, std::vector<Dsv41SidecarLayerDev>(n_layers));
    d_mid_scratch.assign(num_ranks, nullptr);
    d_gate_scratch.assign(num_ranks, nullptr);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    try {
        bool any_lora = false;
        for (int li = 0; li < n_layers; ++li) {
            const std::string pfx = "layers." + std::to_string(li) + ".";
            const std::string upfx = "unbound.layers." + std::to_string(li) + ".";

            bool layer_has_ffn = false;
            bool layer_has_bias = false;
            bool layer_has_unbound = false;

            // 1. Linear FFN LoRA
            if (st.has_tensor(pfx + "ffn_lora.A") && st.has_tensor(pfx + "ffn_lora.B")) {
                const auto& ia = st.get_info(pfx + "ffn_lora.A");
                const auto& ib = st.get_info(pfx + "ffn_lora.B");
                if (ia.shape.size() != 2 || ib.shape.size() != 2 ||
                    ia.shape[1] != H || ib.shape[0] != H || ia.shape[0] != ib.shape[1] ||
                    ia.shape[0] <= 0 || ia.shape[0] > kMaxRank) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + pfx + "ffn_lora");
                }
                const int rk = static_cast<int>(ia.shape[0]);
                const float sc = read_scalar_f32(st, pfx + "ffn_lora.scale", 1.0f);
                auto hA = read_tensor_f16(st, pfx + "ffn_lora.A");
                auto hB = transpose_f16_hr_to_rh(read_tensor_f16(st, pfx + "ffn_lora.B"), H, rk);
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.ffn_A, hA.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMalloc(&ld.ffn_B, hB.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.ffn_A, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
                    SC_CUDA_CHECK(cudaMemcpy(ld.ffn_B, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
                    ld.ffn_r = rk;
                    ld.ffn_scale = sc;
                }
                layer_has_ffn = true;
                any_lora = true;
            }

            // 2. Nonlinear SiLU FFN MLP LoRA
            if (st.has_tensor(pfx + "ffn_mlp_lora.A") && st.has_tensor(pfx + "ffn_mlp_lora.B")) {
                const auto& ia = st.get_info(pfx + "ffn_mlp_lora.A");
                const auto& ib = st.get_info(pfx + "ffn_mlp_lora.B");
                if (ia.shape.size() != 2 || ib.shape.size() != 2 ||
                    ia.shape[1] != H || ib.shape[0] != H || ia.shape[0] != ib.shape[1] ||
                    ia.shape[0] <= 0 || ia.shape[0] > kMaxRank) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + pfx + "ffn_mlp_lora");
                }
                const int rk = static_cast<int>(ia.shape[0]);
                const float sc = read_scalar_f32(st, pfx + "ffn_mlp_lora.scale", 1.0f);
                auto hA = read_tensor_f16(st, pfx + "ffn_mlp_lora.A");
                auto hB = transpose_f16_hr_to_rh(read_tensor_f16(st, pfx + "ffn_mlp_lora.B"), H, rk);
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.mlp_A, hA.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMalloc(&ld.mlp_B, hB.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.mlp_A, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
                    SC_CUDA_CHECK(cudaMemcpy(ld.mlp_B, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
                    ld.mlp_r = rk;
                    ld.mlp_scale = sc;
                }
                layer_has_ffn = true;
                any_lora = true;
            }

            // 2b. Domain-Gated Multi-Head SiLU LoRA-MoE (K <= 4, K*r <= kMaxRank)
            if (st.has_tensor(pfx + "moe_router.W") && st.has_tensor(pfx + "moe_lora.A") && st.has_tensor(pfx + "moe_lora.B")) {
                const auto& iw = st.get_info(pfx + "moe_router.W");
                const auto& ia = st.get_info(pfx + "moe_lora.A");
                const auto& ib = st.get_info(pfx + "moe_lora.B");
                const int K = (iw.shape.size() == 2) ? static_cast<int>(iw.shape[0]) : 0;
                const int Rtot = (ia.shape.size() == 2) ? static_cast<int>(ia.shape[0]) : 0;
                if (iw.shape.size() != 2 || ia.shape.size() != 2 || ib.shape.size() != 2 ||
                    iw.shape[1] != H || ia.shape[1] != H || ib.shape[0] != H || ib.shape[1] != Rtot ||
                    K <= 0 || K > kMaxMoeK || Rtot <= 0 || Rtot > kMaxRank || (Rtot % K) != 0) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + pfx + "moe_lora");
                }
                const int r_head = Rtot / K;
                const float tau = read_scalar_f32(st, pfx + "moe_router.tau", 1.0f);
                const float sc_m = read_scalar_f32(st, pfx + "moe_lora.scale", 1.0f);
                auto hW = read_tensor_f16(st, pfx + "moe_router.W");
                auto hA = read_tensor_f16(st, pfx + "moe_lora.A");
                auto hB = transpose_f16_hr_to_rh(read_tensor_f16(st, pfx + "moe_lora.B"), H, Rtot);
                std::vector<float> hb;
                if (st.has_tensor(pfx + "moe_router.b")) {
                    hb = read_tensor_f32(st, pfx + "moe_router.b");
                    if (static_cast<int>(hb.size()) != K) throw std::runtime_error("Dsv41Sidecar: invalid moe_router.b");
                }
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.moe_W, hW.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMalloc(&ld.moe_A, hA.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMalloc(&ld.moe_B, hB.size() * sizeof(half)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.moe_W, hW.data(), hW.size() * sizeof(half), cudaMemcpyHostToDevice));
                    SC_CUDA_CHECK(cudaMemcpy(ld.moe_A, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
                    SC_CUDA_CHECK(cudaMemcpy(ld.moe_B, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
                    if (!hb.empty()) {
                        SC_CUDA_CHECK(cudaMalloc(&ld.moe_b, hb.size() * sizeof(float)));
                        SC_CUDA_CHECK(cudaMemcpy(ld.moe_b, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
                    }
                    ld.moe_K = K;
                    ld.moe_r_per_head = r_head;
                    ld.moe_tau = (tau > 1e-4f) ? tau : 1.0f;
                    ld.moe_scale = sc_m;
                }
                layer_has_ffn = true;
                any_lora = true;
            }

            // 3. Direct FP32 gate.bias / gate.bias_vl overrides
            if (st.has_tensor(pfx + "ffn.gate.bias")) {
                auto hb = read_tensor_f32(st, pfx + "ffn.gate.bias");
                if (static_cast<int>(hb.size()) != E) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + pfx + "ffn.gate.bias");
                }
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.gate_bias, hb.size() * sizeof(float)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.gate_bias, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
                layer_has_bias = true;
            }
            if (st.has_tensor(pfx + "ffn.gate.bias_vl")) {
                auto hb = read_tensor_f32(st, pfx + "ffn.gate.bias_vl");
                if (static_cast<int>(hb.size()) != E) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + pfx + "ffn.gate.bias_vl");
                }
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.gate_bias_vl, hb.size() * sizeof(float)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.gate_bias_vl, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
                layer_has_bias = true;
            }

            // 4. Unbound Orthogonal Subspace U [k, H]
            if (st.has_tensor(upfx + "U")) {
                const auto& iu = st.get_info(upfx + "U");
                if (iu.shape.size() != 2 || iu.shape[1] != H || iu.shape[0] <= 0 || iu.shape[0] > kMaxProjK) {
                    throw std::runtime_error("Dsv41Sidecar: invalid shape for " + upfx + "U");
                }
                const int kk = static_cast<int>(iu.shape[0]);
                const float sc = read_scalar_f32(st, upfx + "scale", 1.0f);
                auto hU = read_tensor_f32(st, upfx + "U");
                for (int r = 0; r < num_ranks; ++r) {
                    SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                    auto& ld = layers[r][li];
                    SC_CUDA_CHECK(cudaMalloc(&ld.unbound_U, hU.size() * sizeof(float)));
                    SC_CUDA_CHECK(cudaMemcpy(ld.unbound_U, hU.data(), hU.size() * sizeof(float), cudaMemcpyHostToDevice));
                    ld.unbound_k = kk;
                    ld.unbound_scale = sc;
                }
                layer_has_unbound = true;
            }

            if (layer_has_ffn) ++active_ffn_layers;
            if (layer_has_bias) ++active_bias_layers;
            if (layer_has_unbound) ++active_unbound_layers;
        }

        if (any_lora) {
            for (int r = 0; r < num_ranks; ++r) {
                SC_CUDA_CHECK(cudaSetDevice(gpus[r]));
                SC_CUDA_CHECK(cudaMalloc(&d_mid_scratch[r], static_cast<size_t>(max_m) * kMaxRank * sizeof(float)));
                SC_CUDA_CHECK(cudaMalloc(&d_gate_scratch[r], static_cast<size_t>(max_m) * kMaxMoeK * sizeof(float)));
            }
        }
    } catch (...) {
        cudaSetDevice(prev_dev);
        release();
        throw;
    }
    cudaSetDevice(prev_dev);
    path = safetensors_path;
    loaded = true;
    std::printf("[Dsv41Sidecar] Loaded '%s' across %d GPU(s): ffn_lora_layers=%d, bias_layers=%d, unbound_proj_layers=%d\n",
                path.c_str(), num_ranks, active_ffn_layers, active_bias_layers, active_unbound_layers);
    std::fflush(stdout);
}

void launch_dsv41_sidecar_lora_add(
    const half* d_x_f16, const half* d_A_f16, const half* d_B_f16,
    float* d_mid_f32, float* d_y_f32,
    int M, int H, int r,
    float combined_scale, float scalar_alpha, const float* d_row_alphas,
    bool use_silu, cudaStream_t stream, bool b_transposed
) {
    if (M <= 0 || r <= 0 || (!d_row_alphas && scalar_alpha <= 0.0f)) return;
    k_dsv41_sidecar_lora_down<<<dim3(r, M), 256, 0, stream>>>(
        d_x_f16, d_A_f16, d_mid_f32, M, H, r, 0, combined_scale, scalar_alpha, d_row_alphas, use_silu,
        nullptr, 0, 0);
    if (b_transposed && (H & 1) == 0) {
        k_dsv41_sidecar_lora_up_T<<<dim3(((H >> 1) + 255) / 256, M), 256, 0, stream>>>(
            d_mid_f32, d_B_f16, d_y_f32, M, H, r, 0, scalar_alpha, d_row_alphas);
    } else {
        k_dsv41_sidecar_lora_up<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
            d_mid_f32, d_B_f16, d_y_f32, M, H, r, r, 0, scalar_alpha, d_row_alphas);
    }
    SC_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_sidecar_moe_lora_add(
    const half*  d_x_f16,
    const half*  d_W_route_f16,
    const float* d_b_route_f32,
    const half*  d_A_f16,
    const half*  d_B_f16,
    float*       d_gate_f32,
    float*       d_mid_f32,
    float*       d_y_f32,
    int M, int H, int K, int r_per_head,
    float tau,
    float combined_scale,
    float scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream,
    bool mask_head3_all,
    uint32_t mask_head3_row_bits,
    bool b_transposed,
    int head_begin,
    int head_end
) {
    const int Rtot = K * r_per_head;
    if (M <= 0 || H <= 0 || K <= 0 || K > Dsv41SidecarSlot::kMaxMoeK || Rtot <= 0 || Rtot > Dsv41SidecarSlot::kMaxRank) return;
    if (d_row_alphas == nullptr && scalar_alpha <= 0.0f) return;
    const int hb = std::max(0, head_begin);
    const int he = (head_end < 0 || head_end > K) ? K : head_end;
    if (hb >= he) return;
    const int r_off = hb * r_per_head;
    const int r_sl  = (he - hb) * r_per_head;
    k_dsv41_sidecar_moe_gate<<<dim3(1, M), 256, 0, stream>>>(
        d_x_f16, d_W_route_f16, d_b_route_f32, d_gate_f32, M, H, K, 1.0f / fmaxf(tau, 1e-4f),
        mask_head3_all, mask_head3_row_bits);
    k_dsv41_sidecar_lora_down<<<dim3(r_sl, M), 256, 0, stream>>>(
        d_x_f16, d_A_f16, d_mid_f32, M, H, r_sl, r_off, combined_scale, scalar_alpha, d_row_alphas, true,
        d_gate_f32, K, r_per_head);
    if (b_transposed && (H & 1) == 0) {
        k_dsv41_sidecar_lora_up_T<<<dim3(((H >> 1) + 255) / 256, M), 256, 0, stream>>>(
            d_mid_f32, d_B_f16, d_y_f32, M, H, r_sl, r_off, scalar_alpha, d_row_alphas);
    } else {
        k_dsv41_sidecar_lora_up<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
            d_mid_f32, d_B_f16, d_y_f32, M, H, Rtot, r_sl, r_off, scalar_alpha, d_row_alphas);
    }
    SC_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_unbound_project(
    float* d_h_f32, const float* d_U_f32,
    int M, int H, int hc, int k,
    float layer_scale, float scalar_alpha, const float* d_row_alphas,
    cudaStream_t stream
) {
    if (M <= 0 || k <= 0 || (!d_row_alphas && scalar_alpha <= 0.0f)) return;
    k_dsv41_unbound_project<<<dim3(hc, M), 256, 0, stream>>>(
        d_h_f32, d_U_f32, M, H, hc, k, layer_scale, scalar_alpha, d_row_alphas);
    SC_CUDA_CHECK(cudaPeekAtLastError());
}

void apply_dsv41_sidecar_ffn(
    const Dsv41SidecarSlot& core,
    const Dsv41SidecarSlot& unbound,
    int rank, int li,
    const half* d_x_f16, float* d_y_f32,
    int M, int H, float tp_inv,
    float unbound_scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream,
    bool core_mask_head3_all,
    uint32_t core_mask_head3_row_bits
) {
    static const bool shard_moe4 = !(std::getenv("NEFON_DSV41_SIDECAR_SHARD") && std::getenv("NEFON_DSV41_SIDECAR_SHARD")[0] == '0');
    if (const auto* cl = core.layer_dev(rank, li)) {
        if (cl->ffn_A && cl->ffn_B && cl->ffn_r > 0) {
            launch_dsv41_sidecar_lora_add(
                d_x_f16, cl->ffn_A, cl->ffn_B, core.mid_scratch(rank), d_y_f32,
                M, H, cl->ffn_r, tp_inv * cl->ffn_scale, 1.0f, nullptr, false, stream, true);
        }
        if (cl->mlp_A && cl->mlp_B && cl->mlp_r > 0) {
            launch_dsv41_sidecar_lora_add(
                d_x_f16, cl->mlp_A, cl->mlp_B, core.mid_scratch(rank), d_y_f32,
                M, H, cl->mlp_r, tp_inv * cl->mlp_scale, 1.0f, nullptr, true, stream, true);
        }
        if (cl->moe_W && cl->moe_A && cl->moe_B && cl->moe_K > 0 && cl->moe_r_per_head > 0) {
            // Lossless TP4 head sharding: when K==4 on 4 ranks right before AllReduce (tp_inv==0.25),
            // each rank computes only head `rank` with scale=1.0 -> AllReduce sums all 4 heads identically
            // while cutting sidecar compute & DRAM traffic by 4x on every rank!
            const bool do_shard = shard_moe4 && (core.num_ranks == 4) && (cl->moe_K == 4) &&
                                  (rank >= 0 && rank < 4) && (std::fabs(tp_inv - 0.25f) < 1e-5f);
            launch_dsv41_sidecar_moe_lora_add(
                d_x_f16, cl->moe_W, cl->moe_b, cl->moe_A, cl->moe_B,
                core.gate_scratch(rank), core.mid_scratch(rank), d_y_f32,
                M, H, cl->moe_K, cl->moe_r_per_head, cl->moe_tau,
                (do_shard ? 1.0f : tp_inv) * cl->moe_scale, 1.0f, nullptr, stream,
                core_mask_head3_all, core_mask_head3_row_bits, true,
                do_shard ? rank : 0, do_shard ? (rank + 1) : cl->moe_K);
        }
    }
    if ((d_row_alphas != nullptr || unbound_scalar_alpha > 0.0f)) {
        if (const auto* ul = unbound.layer_dev(rank, li)) {
            if (ul->ffn_A && ul->ffn_B && ul->ffn_r > 0) {
                launch_dsv41_sidecar_lora_add(
                    d_x_f16, ul->ffn_A, ul->ffn_B, unbound.mid_scratch(rank), d_y_f32,
                    M, H, ul->ffn_r, tp_inv * ul->ffn_scale, unbound_scalar_alpha, d_row_alphas, false, stream, true);
            }
            if (ul->mlp_A && ul->mlp_B && ul->mlp_r > 0) {
                launch_dsv41_sidecar_lora_add(
                    d_x_f16, ul->mlp_A, ul->mlp_B, unbound.mid_scratch(rank), d_y_f32,
                    M, H, ul->mlp_r, tp_inv * ul->mlp_scale, unbound_scalar_alpha, d_row_alphas, true, stream, true);
            }
            if (ul->moe_W && ul->moe_A && ul->moe_B && ul->moe_K > 0 && ul->moe_r_per_head > 0) {
                const bool do_shard = shard_moe4 && (unbound.num_ranks == 4) && (ul->moe_K == 4) &&
                                      (rank >= 0 && rank < 4) && (std::fabs(tp_inv - 0.25f) < 1e-5f);
                launch_dsv41_sidecar_moe_lora_add(
                    d_x_f16, ul->moe_W, ul->moe_b, ul->moe_A, ul->moe_B,
                    unbound.gate_scratch(rank), unbound.mid_scratch(rank), d_y_f32,
                    M, H, ul->moe_K, ul->moe_r_per_head, ul->moe_tau,
                    (do_shard ? 1.0f : tp_inv) * ul->moe_scale, unbound_scalar_alpha, d_row_alphas, stream,
                    false, 0u, true,
                    do_shard ? rank : 0, do_shard ? (rank + 1) : ul->moe_K);
            }
        }
    }
}

void apply_dsv41_sidecar_unbound_proj(
    const Dsv41SidecarSlot& unbound,
    int rank, int li,
    float* d_h_f32,
    int M, int H, int hc,
    float unbound_scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream
) {
    if (d_row_alphas == nullptr && unbound_scalar_alpha <= 0.0f) return;
    if (const auto* ul = unbound.layer_dev(rank, li)) {
        if (ul->unbound_U && ul->unbound_k > 0) {
            launch_dsv41_unbound_project(
                d_h_f32, ul->unbound_U, M, H, hc, ul->unbound_k,
                ul->unbound_scale, unbound_scalar_alpha, d_row_alphas, stream);
        }
    }
}

} // namespace dsv41
} // namespace hf
