#include "muse_glimmer_engine.hpp"
#include "bounded_log_mass_bias.hpp"
#include "photon_lexical_scorer.hpp"
#include "ggml_quants.cuh"
#include "inkling2_config.hpp"
#include "kernel_contract.cuh"
#include "muse_glimmer_kernels.cuh"
#include "rdna_barrier.cuh"
#include "safetensors_loader.hpp"
#include "server_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace hf {
namespace muse_glimmer {

namespace {

__global__ void mg_f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void mg_silu_mul_to_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * up[i]);
    }
}

__global__ void mg_col_imp_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_imp,
    int M, int K, float pwr)
{
    const int k = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (k >= K) return;
    float s = 0.0f;
    for (int m = 0; m < M; ++m) {
        const float v = x[size_t(m) * size_t(K) + size_t(k)];
        s += v * v;
    }
    const float ms = fmaxf(s / float(M), 1e-8f);
    out_imp[k] = (pwr == 1.0f) ? ms : powf(ms, pwr);
}

__global__ void mg_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int M, int H)
{
    const int ng = H >> 5;
    const int g = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int m = int(blockIdx.y);
    if (m >= M || g >= ng) return;
    const int lane = int(threadIdx.x) & 31;
    const int idx = g * 32 + lane;
    const float v = __bfloat162float(x[size_t(m) * size_t(H) + size_t(idx)]);
    float amax = fabsf(v);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    out_i8[size_t(m) * size_t(H) + size_t(idx)] = static_cast<int8_t>(q);
    if (lane == 0) out_scale[size_t(m) * size_t(ng) + size_t(g)] = sc;
}

__device__ __forceinline__ void mg_eng_fwht128_warp(float (&v)[4], int lane) {
    constexpr uint32_t kRhtMask[4] = {0xBDC4E756u, 0x0DC2A961u, 0xF2AC7A92u, 0xA914A3BFu};
    const uint32_t m4 = (kRhtMask[lane >> 3] >> ((lane & 7) << 2)) & 0xFu;
    if (m4 & 1u) v[0] = -v[0];
    if (m4 & 2u) v[1] = -v[1];
    if (m4 & 4u) v[2] = -v[2];
    if (m4 & 8u) v[3] = -v[3];
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
      v[0] = a0 + b0; v[2] = a0 - b0; v[1] = a1 + b1; v[3] = a1 - b1; }
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// In-place L2-resident rescale of group-32 Q8_0 (y_i8, y_scale, y_sum) -> group-128 X128 layout
// (with optional orthonormal WHT-128 rotation for SpinQuant-style rotated Q2_U16 ffn_down).
__global__ __launch_bounds__(128)
void mg_i8_g32_to_x128_inplace_kernel(
    int8_t* __restrict__ qi8,
    float* __restrict__ scale,
    float* __restrict__ sum,
    int M, int N, bool wht128 = false)
{
    const int ng128 = N >> 7;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int g128 = int(blockIdx.x) * 4 + warp;
    const int m = int(blockIdx.y);
    if (m >= M || g128 >= ng128) return;

    const int ng = N >> 5;
    float* sc_p = scale + size_t(m) * size_t(ng) + size_t(g128 * 4);
    float* sm_p = sum   + size_t(m) * size_t(ng) + size_t(g128 * 4);
    const float4 s4 = *reinterpret_cast<const float4*>(sc_p);
    const int sub = lane >> 3; // 0..3
    const float old_s = (sub == 0) ? s4.x : ((sub == 1) ? s4.y : ((sub == 2) ? s4.z : s4.w));
    uint32_t* p4 = reinterpret_cast<uint32_t*>(qi8 + size_t(m) * size_t(N) + size_t(g128 * 128 + lane * 4));
    const uint32_t raw = *p4;

    if (wht128) {
        float vr[4] = {
            float(static_cast<int8_t>(raw & 0xFFu)) * old_s,
            float(static_cast<int8_t>((raw >> 8) & 0xFFu)) * old_s,
            float(static_cast<int8_t>((raw >> 16) & 0xFFu)) * old_s,
            float(static_cast<int8_t>((raw >> 24) & 0xFFu)) * old_s
        };
        mg_eng_fwht128_warp(vr, lane);
        float mx = fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float new_s = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_s = 1.0f / new_s;
        const int q0 = max(-127, min(127, __float2int_rn(vr[0] * inv_s)));
        const int q1 = max(-127, min(127, __float2int_rn(vr[1] * inv_s)));
        const int q2 = max(-127, min(127, __float2int_rn(vr[2] * inv_s)));
        const int q3 = max(-127, min(127, __float2int_rn(vr[3] * inv_s)));
        *p4 = (uint32_t(uint8_t(int8_t(q0)))) |
              (uint32_t(uint8_t(int8_t(q1))) << 8) |
              (uint32_t(uint8_t(int8_t(q2))) << 16) |
              (uint32_t(uint8_t(int8_t(q3))) << 24);
        int qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        if ((lane & 7) == 0) {
            sc_p[sub] = new_s;
            sm_p[sub] = float(qsum) * new_s;
        }
        return;
    }

    const float new_s = fmaxf(fmaxf(s4.x, s4.y), fmaxf(s4.z, s4.w));
    if (old_s >= new_s || new_s <= 1e-12f) return;

    const float ratio = old_s / new_s;
    const int q0 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>(raw & 0xFFu)) * ratio)));
    const int q1 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 8) & 0xFFu)) * ratio)));
    const int q2 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 16) & 0xFFu)) * ratio)));
    const int q3 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 24) & 0xFFu)) * ratio)));
    *p4 = (uint32_t(uint8_t(int8_t(q0)))) |
          (uint32_t(uint8_t(int8_t(q1))) << 8) |
          (uint32_t(uint8_t(int8_t(q2))) << 16) |
          (uint32_t(uint8_t(int8_t(q3))) << 24);
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    if ((lane & 7) == 0) {
        sc_p[sub] = new_s;
        sm_p[sub] = float(qsum) * new_s;
    }
}

// Compute per-128-channel active mask for dynamic ffn_down block skipping (1 CTA, ~2 us, Graph-safe).
// Marks block g active iff max_{m<M} scale[m, g*4] >= skip_ratio * mean_g(max_{m<M} scale[m, g*4]).
__global__ __launch_bounds__(256)
void mg_ffn_active_mask_128_kernel(
    const float* __restrict__ y_scale, // [M, FF/32] (after X128 rescale, g*4 holds block-128 scale)
    uint8_t* __restrict__ out_mask,    // [FF/128]
    int M, int FF, float skip_ratio)
{
    const int tid = int(threadIdx.x);
    const int ng128 = FF >> 7;
    const int ng32  = FF >> 5;
    float local_sum = 0.0f;
    for (int g = tid; g < ng128; g += 256) {
        float bmax = 0.0f;
        for (int m = 0; m < M; ++m) {
            bmax = fmaxf(bmax, y_scale[size_t(m) * size_t(ng32) + size_t(g * 4)]);
        }
        local_sum += bmax;
    }
    __shared__ float s_red[256];
    s_red[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float thresh = (s_red[0] / float(max(1, ng128))) * skip_ratio;
    for (int g = tid; g < ng128; g += 256) {
        float bmax = 0.0f;
        for (int m = 0; m < M; ++m) {
            bmax = fmaxf(bmax, y_scale[size_t(m) * size_t(ng32) + size_t(g * 4)]);
        }
        out_mask[g] = (bmax >= thresh) ? 1u : 0u;
    }
}

} // namespace

MuseGlimmerEngine::~MuseGlimmerEngine() {
    release();
}

void MuseGlimmerEngine::release() {
    if (m1_graph_argmax_) {
        cudaGraphExecDestroy(m1_graph_argmax_);
        m1_graph_argmax_ = nullptr;
    }
    if (m1_graph_logits_) {
        cudaGraphExecDestroy(m1_graph_logits_);
        m1_graph_logits_ = nullptr;
    }
    for (int bi = 0; bi < 3; ++bi) {
        if (verify_graph_[bi]) {
            (void)cudaGraphExecDestroy(verify_graph_[bi]);
            verify_graph_[bi] = nullptr;
        }
        if (verify_topk_graph_[bi]) {
            (void)cudaGraphExecDestroy(verify_topk_graph_[bi]);
            verify_topk_graph_[bi] = nullptr;
        }
        if (verify_tree_graph_[bi]) {
            (void)cudaGraphExecDestroy(verify_tree_graph_[bi]);
            verify_tree_graph_[bi] = nullptr;
        }
        if (verify_topk_tree_graph_[bi]) {
            (void)cudaGraphExecDestroy(verify_topk_tree_graph_[bi]);
            verify_topk_tree_graph_[bi] = nullptr;
        }
        verify_graph_taps_[bi] = nullptr;
        verify_topk_taps_[bi] = nullptr;
        verify_tree_graph_taps_[bi] = nullptr;
        verify_topk_tree_taps_[bi] = nullptr;
        verify_graph_b_[bi] = 0;
        verify_topk_b_[bi] = 0;
        verify_tree_graph_b_[bi] = 0;
        verify_topk_tree_b_[bi] = 0;
        verify_graph_slot_[bi] = -1;
        verify_topk_slot_[bi] = -1;
        verify_tree_graph_slot_[bi] = -1;
        verify_topk_tree_slot_[bi] = -1;
    }
    for (int i = 0; i < 17; ++i) {
        if (batched_graphs_[i]) {
            cudaGraphExecDestroy(batched_graphs_[i]);
            batched_graphs_[i] = nullptr;
        }
        if (batched_graphs_topk_[i]) {
            cudaGraphExecDestroy(batched_graphs_topk_[i]);
            batched_graphs_topk_[i] = nullptr;
        }
        batched_graph_taps_[i] = nullptr;
        batched_graph_topk_taps_[i] = nullptr;
    }
    tree_tables_uploaded_ = false;
    if (h_dma_bounce_) {
        cudaFreeHost(h_dma_bounce_);
        h_dma_bounce_ = nullptr;
        dma_bounce_bytes_ = 0;
    }
    if (h_pinned_verify_) {
        (void)cudaFreeHost(h_pinned_verify_);
        h_pinned_verify_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (join_ev_) {
        (void)cudaEventDestroy(join_ev_);
        join_ev_ = nullptr;
    }
    if (fork_ev_) {
        (void)cudaEventDestroy(fork_ev_);
        fork_ev_ = nullptr;
    }
    if (aux_stream_) {
        (void)cudaStreamDestroy(aux_stream_);
        aux_stream_ = nullptr;
    }
    if (stream_) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    d_exl3_x_f16_ = nullptr;
    d_exl3_scratch_ = nullptr;
    arena_.release();
    stop_disk_spill_worker();
    clear_host_prefix_cache();
    layers_.clear();
    history_ids_.clear();
    cur_pos_ = 0;
    last_prefill_compressed_from_ = -1;
    is_exl3_ = false;
    initialized_ = false;
}

void MuseGlimmerEngine::linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M) {
    if (w.is_exl3) {
        const size_t n = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
        const int blocks = static_cast<int>((n + 255) / 256);
        mg_f32_to_f16_kernel<<<blocks, 256, 0, stream_>>>(d_x, d_exl3_x_f16_, n);
        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w.exl3, d_y, nullptr, M, stream_);
        return;
    }
    if (w.is_q2_u16) {
        if (M <= 32) {
            const bool x128 = w.is_wht128 || (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_, x128, w.is_wht128);
            if (ggml_q::launch_ggml_q2_u16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, w.rows, w.cols, stream_, x128)) {
                return;
            }
        }
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(w.cols), stream_);
        if (w.is_wht128) launch_mg_fwht128_bf16_inplace(d_x_bf16_, M, w.cols, stream_);
        ggml_q::launch_ggml_q2_u16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, w.rows, w.cols,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        return;
    }
    if (w.is_q3_u16) {
        if (M <= 32) {
            const bool x128 = (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_, x128);
            if (ggml_q::launch_ggml_q3_u16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, w.rows, w.cols, stream_, x128)) {
                return;
            }
        }
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(w.cols), stream_);
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, w.rows, w.cols,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        return;
    }
    if (w.is_q4k_t16) {
        if (M <= 32) {
            const bool x128 = w.is_q4k_uniform && w.is_q4k_t16_kmaj && (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_, x128);
            if (ggml_q::launch_ggml_q4k_t16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, w.rows, w.cols, stream_, w.is_q4k_t16_kmaj, w.is_q4k_uniform, x128)) {
                return;
            }
        }
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(w.cols), stream_);
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, w.rows, w.cols,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, w.is_q4k_t16_kmaj, w.is_q4k_uniform);
        return;
    }
    if (w.is_iq_t32) {
        launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_);
        ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, d_y, M, w.rows, w.cols, stream_);
        return;
    }
    ggml_q::launch_ggml_linear(w.type, w.ptr, d_x, d_y, M, w.rows, w.cols,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

static int muse_iq_rocblas_min_m() {
    static const int v = []() {
        if (std::getenv("NEFON_NO_IQ_BF16_PREFILL") != nullptr) return 1 << 30;
        if (const char* e = std::getenv("NEFON_IQ_ROCBLAS_MIN_M"); e && e[0]) {
            return std::max(17, std::atoi(e));
        }
        return (std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) ? 48 : 128;
    }();
    return v;
}

void MuseGlimmerEngine::linear_bf16_in(const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M) {
    if (w.is_q2_u16) {
        ggml_q::launch_ggml_q2_u16_linear_bf16_in(w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        return;
    }
    if (w.is_q3_u16) {
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        return;
    }
    if (w.is_q4k_t16) {
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, w.is_q4k_t16_kmaj, w.is_q4k_uniform);
        return;
    }
    if (w.is_iq_t32) {
        if (M >= muse_iq_rocblas_min_m() &&
            ggml_q::launch_ggml_iq_t32_linear_bf16_in(w.type, w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                      d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_)) {
            return;
        }
        const int ng = w.cols >> 5;
        dim3 grid((ng + 7) / 8, M);
        mg_bf16_to_i8_kernel<<<grid, 256, 0, stream_>>>(d_x_bf16, d_x_i8_, d_x_scale_, M, w.cols);
        ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, d_y, M, w.rows, w.cols, stream_);
        return;
    }
    ggml_q::launch_ggml_linear_bf16_in(w.type, w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                       d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

void MuseGlimmerEngine::output_exl3_logits_to(const float* d_x_norm, float* d_logits_out, int B, cudaStream_t stream) {
    cudaStream_t s = stream ? stream : stream_;
    const size_t n = static_cast<size_t>(B) * static_cast<size_t>(w_output_.cols);
    const int blocks = static_cast<int>((n + 255) / 256);
    mg_f32_to_f16_kernel<<<blocks, 256, 0, s>>>(d_x_norm, d_exl3_x_f16_, n);
    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w_output_.exl3, d_logits_out, nullptr, B, s);
}

void MuseGlimmerEngine::output_exl3_logits_f16_to(const float* d_x_norm, __half* d_logits_out, int B, cudaStream_t stream) {
    cudaStream_t s = stream ? stream : stream_;
    const size_t n = static_cast<size_t>(B) * static_cast<size_t>(w_output_.cols);
    const int blocks = static_cast<int>((n + 255) / 256);
    mg_f32_to_f16_kernel<<<blocks, 256, 0, s>>>(d_x_norm, d_exl3_x_f16_, n);
    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w_output_.exl3, nullptr, d_logits_out, B, s);
}

void MuseGlimmerEngine::output_logits_f32(const float* d_x_norm, int B) {
    if (w_output_.is_exl3 || w_output_.is_q4k_t16 || w_output_.is_iq_t32) {
        linear_f32(w_output_, d_x_norm, d_logits_, B);
        return;
    }
    if (B == 1) {
        ggml_q::launch_ggml_gemv_f32(w_output_.type, w_output_.ptr, d_x_norm, d_logits_,
                                     cfg_.vocab_size, cfg_.hidden_size, stream_);
        return;
    }
    ggml_q::launch_ggml_linear(w_output_.type, w_output_.ptr, d_x_norm, d_logits_, B, cfg_.vocab_size, cfg_.hidden_size,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

MuseGlimmerEngine::QuantWeight MuseGlimmerEngine::upload_tensor(const std::string& name, int rows, int cols) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEngine: missing tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    void* dst = arena_.alloc(ti.nbytes, "mg_weight", 256);
    HF_CUDA_CHECK(cudaMemcpyAsync(dst, src, ti.nbytes, cudaMemcpyHostToDevice, stream_));
    return QuantWeight{dst, ti.type, rows, cols};
}

float* MuseGlimmerEngine::upload_f32_required(const std::string& name, size_t expected_elems) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEngine: missing F32 tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    float* dst = arena_.alloc_typed<float>(expected_elems, "mg_norm", 256);
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, src, expected_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    } else {
        std::vector<float> tmp(expected_elems);
        ggml_q::dequant_row_cpu(ti.type, src, tmp.data(), int(expected_elems));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void MuseGlimmerEngine::init(const std::string& model_path, const MuseGlimmerInitOptions& opt) {
    release();
    device_id_ = opt.device_id;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    bool want_aux_stream = (std::getenv("NEFON_NO_PAR_STREAMS") == nullptr);
#if defined(__HIP_PLATFORM_AMD__)
    if (want_aux_stream && std::getenv("NEFON_PAR_STREAMS") == nullptr) {
        if (hf::nefon_gpu_profile(device_id_).is_small_uma) {
            // On small UMA iGPUs (e.g. 8-WGP / 16-CU gfx1150), single FFN/QKV kernels already saturate all WGPs;
            // running gate+up concurrently on aux_stream_ adds 100+ cross-stream HIP Graph barriers and L2 thrash.
            want_aux_stream = false;
        }
    }
#endif
    if (want_aux_stream) {
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
    }
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("MuseGlimmerEngine: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    const std::string resolved = resolve_inkling2_model_path(model_path);
    const bool is_gguf = (resolved.size() >= 5 && resolved.compare(resolved.size() - 5, 5, ".gguf") == 0);
    SafetensorsLoader st;
    int lm_head_rows = 0;
    if (is_gguf) {
        is_exl3_ = false;
        gguf_.open(resolved);
        cfg_ = MuseGlimmerConfig::from_gguf(gguf_);
        lm_head_rows = cfg_.vocab_size;
    } else {
        is_exl3_ = true;
        cfg_ = MuseGlimmerConfig::from_json(resolved);
        st.open_directory(resolved);
        lm_head_rows = st.has_tensor("lm_head.svh")
                           ? static_cast<int>(st.get_info("lm_head.svh").shape.at(0))
                           : cfg_.vocab_size;
    }

    if (const char* env_neox = std::getenv("NEFON_MUSE_ROPE_NEOX")) {
        rope_neox_ = (env_neox[0] == '1');
    } else {
        rope_neox_ = is_exl3_;
    }
    use_m1_graph_ = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    fixed_frame_global_ = opt.fixed_frame_global || hf::fixed_frame::fixed_frame_env_enabled();
    if (fixed_frame_global_) {
        fixed_frame_cfg_ = hf::fixed_frame::FixedFrameConfig::from_env(opt.fixed_frame_cfg);
        kvarn_mode_ = kvarn::KVarNMode::OFF;
        use_kvarn_global_ = false;
        kv_int8_ = false;
        const bool ff_no_photon = (std::getenv("NEFON_FIXED_FRAME_NO_PHOTON") != nullptr);
        enable_photon_ = !ff_no_photon && (opt.enable_photon || (std::getenv("NEFON_MUSE_PHOTON") != nullptr));
        enable_photon_dsa_ = !ff_no_photon && (opt.enable_photon_dsa || (std::getenv("NEFON_MUSE_PHOTON_DSA") != nullptr));
    } else {
        kvarn_mode_   = opt.kvarn_mode;
        if (kvarn_mode_ == kvarn::KVarNMode::OFF) {
            if (const char* env_kv = std::getenv("NEFON_KVARN_MODE")) {
                (void)kvarn::parse_kvarn_mode(env_kv, kvarn_mode_);
            }
        }
        use_kvarn_global_ = (kvarn_mode_ != kvarn::KVarNMode::OFF) && (cfg_.head_dim == 128);
        if (use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            kvarn_layout_ = kvarn::KVarNTileLayout::make(128, 4, v_bits);
        }
        kv_int8_ = use_kvarn_global_ || opt.kv_int8 || (std::getenv("NEFON_MUSE_KV_INT8") != nullptr);
        enable_photon_ = opt.enable_photon || (std::getenv("NEFON_MUSE_PHOTON") != nullptr);
        enable_photon_dsa_ = opt.enable_photon_dsa || (std::getenv("NEFON_MUSE_PHOTON_DSA") != nullptr);
    }
    photon_compress_    = opt.photon_compress;
    photon_min_tokens_  = (enable_photon_dsa_ && opt.photon_min_tokens == 4096)
                            ? 2048
                            : std::max(1024, opt.photon_min_tokens);
    photon_head_tokens_ = std::max(64, opt.photon_head_tokens);
    photon_tail_tokens_ = std::max(64, opt.photon_tail_tokens);

    max_seq_len_ = fixed_frame_global_
        ? std::max(fixed_frame_cfg_.frame_cap(), (opt.max_seq_len > 0 ? opt.max_seq_len : 2097152))
        : std::min(opt.max_seq_len > 0 ? opt.max_seq_len : 32768, cfg_.context_length);
    max_seq_len_ = (max_seq_len_ + 31) & ~31;
    if (use_kvarn_global_) {
        if (const char* dt = std::getenv("NEFON_DOSA_TOPK"); dt && dt[0] != '\0') {
            dosa_topk_ = std::max(0, std::atoi(dt));
        } else if (max_seq_len_ > 32768) {
            // Auto-enable DoSA++ sparse global page selection above 32K context (256 pages = 32K active).
            // Lossless no-op while cur_pos <= 32K; set NEFON_DOSA_TOPK=0 to force dense global attention.
            dosa_topk_ = 256;
        }
        if (dosa_topk_ > 0) {
            auto env_bool_on = [](const char* name, bool def_val) -> bool {
                const char* v = std::getenv(name);
                if (!v || !v[0]) return def_val;
                return (std::atoi(v) != 0);
            };
            dosa_wavefront_  = env_bool_on("NEFON_DOSA_WAVEFRONT", true);
            dosa_adaptive_k_ = env_bool_on("NEFON_DOSA_ADAPTIVE_K", true);
            dosa_far_field_  = env_bool_on("NEFON_DOSA_FAR_FIELD", true);
            if (const char* vt = std::getenv("NEFON_DOSA_WAVEFRONT_TAU"); vt && vt[0]) {
                dosa_wavefront_tau_ = std::clamp(std::strtof(vt, nullptr), -1.0f, 1.0f);
            }
            if (const char* mk = std::getenv("NEFON_DOSA_MIN_K"); mk && mk[0]) {
                dosa_min_k_ = std::clamp(std::atoi(mk), 8, dosa_topk_);
            } else {
                dosa_min_k_ = std::min(48, dosa_topk_);
            }
            fprintf(stderr,
                    "[muse_glimmer] DoSA++ sparse global attention enabled (top_k=%d pages = %d tok, max_seq=%d, "
                    "wavefront=%d[tau=%.2f], adaptive_k=%d[min_k=%d], far_field=%d)\n",
                    dosa_topk_, dosa_topk_ * MG_KV_PAGE_SIZE, max_seq_len_,
                    dosa_wavefront_ ? 1 : 0, dosa_wavefront_tau_,
                    dosa_adaptive_k_ ? 1 : 0, dosa_min_k_,
                    dosa_far_field_ ? 1 : 0);
        }
    }
    int req_chunk = opt.prefill_chunk;
    if (req_chunk <= 0) {
        if (const char* env_pc = std::getenv("HF_PREFILL_CHUNK")) {
            req_chunk = std::atoi(env_pc);
        }
    }
    const int default_max_chunk = (enable_photon_ || is_exl3_) ? 2048 : 512;
    max_chunk_   = std::clamp(req_chunk > 0 ? req_chunk : default_max_chunk, 1, std::min(2048, max_seq_len_));
    // Default dense GGUF prefill chunks to 512 so BF16 activation + weight tiles fit in RDNA3
    // 96 MiB Infinity Cache and incremental chunks stay within DoSA++ prefill (M <= 512), while
    // keeping max_chunk_ = 2048 when PHOTON layer-0 pooling is enabled. Explicit --prefill-chunk overrides.
    dense_chunk_ = (req_chunk > 0 || is_exl3_) ? max_chunk_ : std::min(max_chunk_, 512);
    const int sw_base = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048;
    // SWA ring capacity must be >= sliding_window + max_chunk_ (+ slack) so storing M <= max_chunk_
    // KV tokens before attention never overwrites tokens still inside query m=0's sliding window.
    swa_cap_     = std::min(sw_base + max_chunk_ + kSwaRingSlack, max_seq_len_);
    host_prefix_budget_bytes_ = opt.prefix_ring_bytes;
    if (const char* env_mb = std::getenv("NEFON_MUSE_HOST_PREFIX_MB"); env_mb && env_mb[0] != '\0') {
        host_prefix_budget_bytes_ = static_cast<size_t>(std::max(0LL, std::atoll(env_mb))) << 20;
    }
    if (host_prefix_budget_bytes_ > 0) {
        std::fprintf(stderr, "[MuseGlimmerEngine] Host-RAM prefix snapshot cache enabled (lazy budget=%.2f GiB)\n",
                     double(host_prefix_budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
    }
    max_batch_slots_ = std::clamp(opt.max_batch_slots, 1, 32);
    if (const char* mb_env = std::getenv("NEFON_MUSE_MAX_BATCH")) {
        const int mb = std::atoi(mb_env);
        if (mb >= 1 && mb <= 32) max_batch_slots_ = mb;
    }
    slot_pos_.assign(size_t(max_batch_slots_), 0);
    slot_logical_pos_.assign(size_t(max_batch_slots_), 0);
    slot_swa_pos_.assign(size_t(max_batch_slots_), 0);
    slot_history_.assign(size_t(max_batch_slots_), {});
    slot_photon_l02_pos_.assign(size_t(max_batch_slots_), 0);
    slot_photon_compressed_end_.assign(size_t(max_batch_slots_), 0);
    slot_pinned_exact_ranges_.assign(size_t(max_batch_slots_), {});
    slot_bloom_spill_.assign(size_t(max_batch_slots_), hf::WholeSymbolBloom{});
    slot_visual_spans_.assign(size_t(max_batch_slots_), {});
    slot_swa_ckpt_.assign(size_t(max_batch_slots_), SwaCheckpoint{});

    size_t weight_bytes = 0;
    if (is_exl3_) {
        for (const auto& kv : st.tensors()) {
            if (kv.first.rfind("model.vision_tower.", 0) == 0) continue;
            if (kv.first.size() >= 5 && kv.first.compare(kv.first.size() - 5, 5, ".mul1") == 0) continue;
            size_t sz = kv.second.nbytes;
            if (kv.first.find("norm.weight") != std::string::npos) {
                sz = size_t(cfg_.hidden_size) * sizeof(float);
            }
            weight_bytes += std::max<size_t>(sz, 4096) + 512;
        }
        weight_bytes += 2ULL * (size_t(cfg_.head_dim) * sizeof(float) + 512);
    } else {
        for (const auto& kv : gguf_.tensors()) {
            size_t sz = kv.second.nbytes;
            if (kv.second.type != uint32_t(GgmlType::F32) && kv.first.find("norm") != std::string::npos) {
                sz = size_t(cfg_.hidden_size) * sizeof(float);
            }
            weight_bytes += std::max<size_t>(sz, 4096) + 512;
        }
    }

    const size_t kv_dim = size_t(cfg_.kv_dim());
    const size_t kv_elem_bytes = kv_int8_ ? sizeof(int8_t) : sizeof(__half);
    const size_t kv_scale_extra = kv_int8_ ? (size_t(cfg_.num_kv_heads) * sizeof(float)) : 0ULL;
    const size_t swa_kv_bytes = 2ULL * size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) *
                                size_t(swa_cap_) * kv_dim * sizeof(__half);

    const int H  = cfg_.hidden_size;
    const int FF = cfg_.intermediate_size;
    const int QD = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();
    const int max_act = std::max({H, QD, FF});
    w_bf16_elems_ = is_exl3_ ? 0ULL : [this]() -> size_t {
        const char* e = std::getenv("NEFON_W_BF16_SCRATCH_MB");
        if (e && e[0]) return size_t(std::max(16, std::atoi(e))) << 19; // MiB -> BF16 elems
#if defined(__HIP_PLATFORM_AMD__)
        const auto& gprof = hf::nefon_gpu_profile(device_id_);
        if (!gprof.is_uma && !gprof.is_rdna35 && gprof.total_vram_bytes >= (16ULL << 30)) {
            return 32ULL << 20; // 64 MiB fits inside 96 MiB Infinity Cache (4 tiles vs 16)
        }
        return 8ULL << 20;
#else
        return 32ULL << 20;
#endif
    }();

    const size_t partial_elems = 32ULL * size_t(cfg_.num_heads) * 32ULL * size_t(cfg_.head_dim + 2);
    const int logits_stride = std::max(cfg_.vocab_size, lm_head_rows);
    const size_t logits_elems = size_t(std::max(32, max_batch_slots_)) * size_t(logits_stride);
    const size_t exl3_scratch_bytes = is_exl3_
        ? ((64ULL << 20) + size_t(max_chunk_) * size_t(max_act) * sizeof(__half) + 4096ULL)
        : 0ULL;
    const size_t ggml_scratch_bytes = is_exl3_
        ? 0ULL
        : ((2ULL * size_t(max_chunk_) * size_t(max_act) + w_bf16_elems_) * sizeof(__nv_bfloat16) +
           2ULL * size_t(max_chunk_) * size_t(max_act) +
           4ULL * size_t(max_chunk_) * size_t(max_act / 32 + 1) * sizeof(float));
    max_pages_per_slot_ = fixed_frame_global_
        ? ((fixed_frame_cfg_.frame_cap() + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE)
        : ((max_seq_len_ + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
    const int dosa_max_m = std::max(32, max_batch_slots_);
    const size_t dosa_scratch_bytes = (dosa_topk_ > 0)
        ? (size_t(dosa_max_m) * (size_t(max_pages_per_slot_) * (sizeof(int32_t) + sizeof(float) + sizeof(uint8_t)) +
                                 3ULL * size_t(KVD) * sizeof(float) + sizeof(int32_t) + sizeof(float)) + 8192ULL)
        : 0ULL;
    const size_t kvarn_scratch_bytes = use_kvarn_global_
        ? (2ULL * size_t(std::max(1, cfg_.num_global_layers)) * size_t(max_batch_slots_) * size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half) +
           2ULL * size_t(max_chunk_) * size_t(KVD) * sizeof(__half) +
           size_t(cfg_.num_kv_heads) * size_t(MG_KV_PAGE_SIZE) * size_t(cfg_.head_dim) * sizeof(float) +
           dosa_scratch_bytes + 4096ULL)
        : 0ULL;
    const size_t ff_mass_bytes = fixed_frame_global_
        ? (size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_global_layers)) *
           size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap) * sizeof(float) +
           size_t(max_pages_per_slot_) * sizeof(int32_t) + 8192ULL)
        : 0ULL;
    ff_topk_ = 0;
    bool ff_topk_auto = false;
    if (fixed_frame_global_ && !use_kvarn_global_ && !kv_int8_) {
        if (const char* fe = std::getenv("NEFON_FF_TOPK"); fe && fe[0] != '\0') {
            if (std::strcmp(fe, "0") == 0 || std::strcmp(fe, "off") == 0 || std::strcmp(fe, "none") == 0) {
                ff_topk_ = 0;
            } else if (std::strcmp(fe, "auto") == 0) {
                ff_topk_auto = true;
                ff_topk_ = (fixed_frame_cfg_.frame_cap() >= 24576) ? 80 : 0;
            } else {
                ff_topk_ = std::max(32, std::atoi(fe));
            }
        }
    }
    ffn_skip_ratio_ = 0.0f;
    if (const char* sr = std::getenv("NEFON_FFN_SKIP_RATIO"); sr && sr[0] != '\0') {
        ffn_skip_ratio_ = std::clamp(std::strtof(sr, nullptr), 0.0f, 1.5f);
    }
    const size_t scratch_bytes =
        size_t(max_chunk_) * (3ULL * H + 3ULL * QD + 2ULL * KVD + 2ULL * FF) * sizeof(float) +
        (logits_elems + partial_elems) * sizeof(float) +
        size_t(max_chunk_ + 16) * sizeof(int32_t) +
        ggml_scratch_bytes +
        exl3_scratch_bytes +
        kvarn_scratch_bytes +
        ff_mass_bytes +
        (18ULL << 20);

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    size_t free_mem = 0, total_mem = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    size_t kv_page_bytes = use_kvarn_global_
        ? (size_t(std::max(1, cfg_.num_global_layers)) *
           (size_t(cfg_.num_kv_heads) * size_t(kvarn_layout_.tile_bytes) +
            ((dosa_topk_ > 0) ? (size_t(KVD) * sizeof(__half) * (dosa_far_field_ ? 2ULL : 1ULL)) : 0ULL)))
        : (size_t(std::max(1, cfg_.num_global_layers)) *
           (2ULL * size_t(MG_KV_PAGE_SIZE) * (kv_dim * kv_elem_bytes + kv_scale_extra) +
            ((ff_topk_ > 0) ? (size_t(KVD) * sizeof(__half)) : 0ULL)));
    const size_t page_table_bytes = size_t(max_batch_slots_) * size_t(max_pages_per_slot_) * sizeof(int32_t);
    size_t lora_bytes = 0;
    int lora_r = 0;
    float lora_eff_scale = 0.0f;
    if (!opt.lora_dir.empty() && opt.lora_scale != 0.0f) {
        std::ifstream lcfg(opt.lora_dir + "/adapter_config.json");
        if (!lcfg) throw std::runtime_error("MuseGlimmerEngine LoRA: missing adapter_config.json in " + opt.lora_dir);
        nlohmann::json lc = nlohmann::json::parse(lcfg);
        if (lc.value("use_dora", false)) {
            throw std::runtime_error("MuseGlimmerEngine LoRA: use_dora=true is not supported");
        }
        lora_r = lc.at("r").get<int>();
        const float alpha = lc.at("lora_alpha").get<float>();
        const bool rslora = lc.value("use_rslora", false);
        lora_eff_scale = opt.lora_scale * (rslora ? (alpha / std::sqrt(float(lora_r))) : (alpha / float(lora_r)));
        SafetensorsLoader lprobe;
        lprobe.open_files({opt.lora_dir + "/adapter_model.safetensors"});
        for (const auto& kv : lprobe.tensors()) {
            const size_t elems = kv.second.nbytes / (kv.second.dtype == "F32" ? 4 : 2);
            lora_bytes += elems * sizeof(float) + 256;
        }
        lora_bytes += size_t(max_chunk_) * size_t(lora_r) * sizeof(float) + 4096;
    }

    size_t fixed_bytes = weight_bytes + swa_kv_bytes + scratch_bytes + page_table_bytes + lora_bytes;
    const size_t reserve_bytes = std::max<size_t>(opt.reserve_vram_mib, 256) << 20;
    size_t avail_for_kv = (free_mem > fixed_bytes + reserve_bytes) ? (free_mem - fixed_bytes - reserve_bytes) : 0ULL;

    // Auto-tier Fixed-Frame KV on GPUs with spare VRAM via shared FixedFrameConfig::auto_tier_for_vram
    // (32K / 16K / 8K / 4K; respects any explicit NEFON_FIXED_FRAME_* size override).
    if (fixed_frame_global_ &&
        hf::fixed_frame::FixedFrameConfig::auto_tier_for_vram(
            fixed_frame_cfg_, avail_for_kv, max_batch_slots_, kv_page_bytes)) {
        const size_t old_ff_mass = ff_mass_bytes;
        const size_t old_pt_bytes = page_table_bytes;
        max_pages_per_slot_ = (fixed_frame_cfg_.frame_cap() + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
        const size_t new_ff_mass = size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_global_layers)) *
                                   size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap) * sizeof(float) +
                                   size_t(max_pages_per_slot_) * sizeof(int32_t) + 8192ULL;
        const size_t new_pt_bytes = size_t(max_batch_slots_) * size_t(max_pages_per_slot_) * sizeof(int32_t);
        fixed_bytes = fixed_bytes - old_ff_mass - old_pt_bytes + new_ff_mass + new_pt_bytes;
        avail_for_kv = (free_mem > fixed_bytes + reserve_bytes) ? (free_mem - fixed_bytes - reserve_bytes) : 0ULL;
    }
    if (ff_topk_auto && fixed_frame_global_ && !use_kvarn_global_ && !kv_int8_ &&
        ff_topk_ == 0 && fixed_frame_cfg_.frame_cap() >= 24576) {
        ff_topk_ = 80;
        kv_page_bytes += size_t(std::max(1, cfg_.num_global_layers)) * size_t(KVD) * sizeof(__half);
    }

    const size_t max_needed_pages = size_t(max_batch_slots_) * size_t(max_pages_per_slot_);
    size_t pool_pages = std::min(max_needed_pages, avail_for_kv / kv_page_bytes);
    if (const char* env_pages = std::getenv("NEFON_MUSE_KV_PAGES")) {
        const size_t p = size_t(std::max(1, std::atoi(env_pages)));
        pool_pages = std::min(max_needed_pages, p);
    }
    if (pool_pages < 16) {
        throw std::runtime_error("MuseGlimmerEngine: insufficient free VRAM for paged global KV pool");
    }
    num_global_pages_ = static_cast<int>(pool_pages);
    if (num_global_pages_ < max_pages_per_slot_) {
        max_seq_len_ = num_global_pages_ * MG_KV_PAGE_SIZE;
        max_pages_per_slot_ = num_global_pages_;
    }
    // Ironclad safety invariant for Fixed-Frame KV: each slot owns a dedicated contiguous slice
    // `[slot * max_pages_per_slot_, (slot + 1) * max_pages_per_slot_)`, so never expose more
    // batch slots than fit inside `num_global_pages_`.
    if (fixed_frame_global_ && max_pages_per_slot_ > 0 &&
        num_global_pages_ < max_batch_slots_ * max_pages_per_slot_) {
        const int fit_slots = std::max(1, num_global_pages_ / max_pages_per_slot_);
        if (fit_slots < max_batch_slots_) {
            max_batch_slots_ = fit_slots;
            slot_pos_.resize(size_t(max_batch_slots_), 0);
            slot_logical_pos_.resize(size_t(max_batch_slots_), 0);
            slot_swa_pos_.resize(size_t(max_batch_slots_), 0);
            slot_history_.resize(size_t(max_batch_slots_));
            slot_photon_l02_pos_.resize(size_t(max_batch_slots_), 0);
            slot_photon_compressed_end_.resize(size_t(max_batch_slots_), 0);
            slot_pinned_exact_ranges_.resize(size_t(max_batch_slots_));
            slot_bloom_spill_.resize(size_t(max_batch_slots_));
            slot_swa_ckpt_.resize(size_t(max_batch_slots_));
            num_global_pages_ = max_batch_slots_ * max_pages_per_slot_;
        }
    }
    const size_t global_kv_bytes = size_t(num_global_pages_) * kv_page_bytes;

    const size_t arena_bytes =
        ((fixed_bytes + global_kv_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);

    std::fprintf(stderr,
                 "[MuseGlimmerEngine] Initializing '%s': %d layers (%d SWA-%d, %d global NoPE), H=%d, FF=%d, "
                 "HQ=%d, HKV=%d, D=%d, vocab=%d, max_seq=%d, global_pages=%d (%d tok, %.2f GiB), arena=%.2f GiB\n",
                 cfg_.name.c_str(), cfg_.num_layers, cfg_.num_swa_layers, swa_cap_, cfg_.num_global_layers,
                 H, FF, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.vocab_size,
                 max_seq_len_, num_global_pages_, num_global_pages_ * MG_KV_PAGE_SIZE,
                 double(global_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                 double(arena_bytes) / (1024.0 * 1024.0 * 1024.0));

    arena_.init(device_id_, arena_bytes);

    layers_.resize(size_t(cfg_.num_layers));
    int swa_ord = 0;
    int global_ord = 0;

    if (is_exl3_) {
        auto upload_st_raw = [&](const std::string& name, size_t expected_bytes) -> void* {
            const auto& info = st.get_info(name);
            if (expected_bytes > 0 && info.nbytes != expected_bytes) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: size mismatch for " + name);
            }
            void* dst = arena_.alloc(info.nbytes, "mg_weight", 256);
            st.copy_to_gpu(name, dst, info.nbytes, stream_);
            return dst;
        };
        auto upload_st_f32_norm = [&](const std::string& name, size_t expected_elems, bool add_one) -> float* {
            const auto& info = st.get_info(name);
            std::vector<float> tmp(expected_elems);
            if (info.dtype == "F32") {
                std::memcpy(tmp.data(), st.raw_ptr(name), expected_elems * sizeof(float));
            } else if (info.dtype == "BF16") {
                const uint16_t* p = static_cast<const uint16_t*>(st.raw_ptr(name));
                for (size_t i = 0; i < expected_elems; ++i) {
                    uint32_t u = uint32_t(p[i]) << 16;
                    std::memcpy(&tmp[i], &u, 4);
                }
            } else if (info.dtype == "F16") {
                const __half* p = static_cast<const __half*>(st.raw_ptr(name));
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] = __half2float(p[i]);
            } else {
                throw std::runtime_error("MuseGlimmerEngine EXL3: unsupported norm dtype " + info.dtype + " for " + name);
            }
            if (add_one) {
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] += 1.0f;
            }
            float* dst = arena_.alloc_typed<float>(expected_elems, "mg_norm", 256);
            HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
            return dst;
        };
        auto upload_st_exl3 = [&](const std::string& prefix, int in_feat, int out_feat_expected, bool allow_padded_out) -> QuantWeight {
            const auto& tinfo = st.get_info(prefix + ".trellis");
            if (tinfo.shape.size() != 3) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: expected 3D trellis for " + prefix);
            }
            const int bits = static_cast<int>(tinfo.shape[2] / 16);
            const int actual_in = static_cast<int>(tinfo.shape[0] * 16);
            const int actual_out = static_cast<int>(tinfo.shape[1] * 16);
            if (actual_in != in_feat || (!allow_padded_out && actual_out != out_feat_expected) ||
                (allow_padded_out && actual_out < out_feat_expected)) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: shape mismatch for " + prefix);
            }
            const uint32_t mul1 = *static_cast<const uint32_t*>(st.raw_ptr(prefix + ".mul1"));
            if (mul1 != 0x83DCD12Du) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: unsupported mul1 codebook in " + prefix);
            }
            QuantWeight qw;
            qw.is_exl3 = true;
            qw.rows = actual_out;
            qw.cols = actual_in;
            qw.exl3.trellis = static_cast<const uint16_t*>(upload_st_raw(prefix + ".trellis", 0));
            qw.exl3.suh     = static_cast<const half*>(upload_st_raw(prefix + ".suh", size_t(actual_in) * sizeof(half)));
            qw.exl3.svh     = static_cast<const half*>(upload_st_raw(prefix + ".svh", size_t(actual_out) * sizeof(half)));
            qw.exl3.in_features  = actual_in;
            qw.exl3.out_features = actual_out;
            qw.exl3.bits         = bits;
            return qw;
        };

        void* emb_ptr = upload_st_raw("model.language_model.embed_tokens.weight", size_t(cfg_.vocab_size) * size_t(H) * 2ULL);
        w_embd_     = QuantWeight{emb_ptr, uint32_t(GgmlType::BF16), cfg_.vocab_size, H};
        w_output_   = upload_st_exl3("lm_head", H, cfg_.vocab_size, true);
        w_out_norm_ = upload_st_f32_norm("model.language_model.norm.weight", size_t(H), false);

        std::vector<float> qn_host(size_t(cfg_.head_dim), cfg_.qk_scale_factor);
        std::vector<float> kn_host(size_t(cfg_.head_dim), 1.0f);
        float* d_const_q_norm = arena_.alloc_typed<float>(size_t(cfg_.head_dim), "mg_qnorm_const", 256);
        float* d_const_k_norm = arena_.alloc_typed<float>(size_t(cfg_.head_dim), "mg_knorm_const", 256);
        HF_CUDA_CHECK(cudaMemcpy(d_const_q_norm, qn_host.data(), size_t(cfg_.head_dim) * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_const_k_norm, kn_host.data(), size_t(cfg_.head_dim) * sizeof(float), cudaMemcpyHostToDevice));

        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            lw.is_swa = cfg_.is_swa(l);
            lw.cache_ord = lw.is_swa ? swa_ord++ : global_ord++;

            lw.attn_norm      = upload_st_f32_norm(p + "input_layernorm.weight", size_t(H), true);
            lw.post_attn_norm = upload_st_f32_norm(p + "post_attention_layernorm.weight", size_t(H), true);
            lw.ffn_norm       = upload_st_f32_norm(p + "pre_feedforward_layernorm.weight", size_t(H), true);
            lw.post_ffw_norm  = upload_st_f32_norm(p + "post_feedforward_layernorm.weight", size_t(H), true);
            lw.q_norm = st.has_tensor(p + "self_attn.q_norm.weight")
                            ? upload_st_f32_norm(p + "self_attn.q_norm.weight", size_t(cfg_.head_dim), false)
                            : d_const_q_norm;
            lw.k_norm = st.has_tensor(p + "self_attn.k_norm.weight")
                            ? upload_st_f32_norm(p + "self_attn.k_norm.weight", size_t(cfg_.head_dim), false)
                            : d_const_k_norm;

            lw.wq       = upload_st_exl3(p + "self_attn.q_proj", H, QD, false);
            lw.wk       = upload_st_exl3(p + "self_attn.k_proj", H, KVD, false);
            lw.wv       = upload_st_exl3(p + "self_attn.v_proj", H, KVD, false);
            lw.wgate    = upload_st_exl3(p + "self_attn.gate_proj", H, QD, false);
            lw.wo       = upload_st_exl3(p + "self_attn.o_proj", QD, H, false);
            lw.ffn_gate = upload_st_exl3(p + "mlp.gate_proj", H, FF, false);
            lw.ffn_up   = upload_st_exl3(p + "mlp.up_proj", H, FF, false);
            lw.ffn_down = upload_st_exl3(p + "mlp.down_proj", FF, H, false);
        }
    } else {
        w_embd_     = upload_tensor("token_embd.weight", cfg_.vocab_size, H);
        w_output_   = gguf_.has_tensor("output.weight")
                          ? upload_tensor("output.weight", cfg_.vocab_size, H)
                          : w_embd_;
        w_out_norm_ = upload_f32_required("output_norm.weight", size_t(H));

        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.is_swa = cfg_.is_swa(l);
            lw.cache_ord = lw.is_swa ? swa_ord++ : global_ord++;

            lw.attn_norm      = upload_f32_required(p + "attn_norm.weight", size_t(H));
            lw.post_attn_norm = upload_f32_required(p + "post_attention_norm.weight", size_t(H));
            lw.ffn_norm       = upload_f32_required(p + "ffn_norm.weight", size_t(H));
            lw.post_ffw_norm  = upload_f32_required(p + "post_ffw_norm.weight", size_t(H));
            lw.q_norm         = upload_f32_required(p + "attn_q_norm.weight", size_t(cfg_.head_dim));
            lw.k_norm         = upload_f32_required(p + "attn_k_norm.weight", size_t(cfg_.head_dim));

            lw.wq       = upload_tensor(p + "attn_q.weight", QD, H);
            lw.wk       = upload_tensor(p + "attn_k.weight", KVD, H);
            lw.wv       = upload_tensor(p + "attn_v.weight", KVD, H);
            lw.wgate    = upload_tensor(p + "attn_gate.weight", QD, H);
            lw.wo       = upload_tensor(p + "attn_output.weight", H, QD);
            lw.ffn_gate = upload_tensor(p + "ffn_gate.weight", FF, H);
            lw.ffn_up   = upload_tensor(p + "ffn_up.weight", FF, H);
            lw.ffn_down = upload_tensor(p + "ffn_down.weight", H, FF);
        }
    }

    const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
    d_swa_k_cache_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) * size_t(swa_cap_) * kv_dim, "mg_swa_k", 256);
    d_swa_v_cache_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) * size_t(swa_cap_) * kv_dim, "mg_swa_v", 256);
    if (kv_int8_) {
        if (use_kvarn_global_) {
            const size_t n_glob = size_t(std::max(1, cfg_.num_global_layers));
            d_global_kvarn_tiles_  = arena_.alloc_typed<uint8_t>(n_glob * size_t(num_global_pages_) * size_t(cfg_.num_kv_heads) * size_t(kvarn_layout_.tile_bytes), "mg_glob_kvarn", 256);
            d_global_kvarn_tail_k_ = arena_.alloc_typed<__half>(n_glob * size_t(max_batch_slots_) * size_t(MG_KV_PAGE_SIZE) * kv_dim, "mg_glob_tail_k", 256);
            d_global_kvarn_tail_v_ = arena_.alloc_typed<__half>(n_glob * size_t(max_batch_slots_) * size_t(MG_KV_PAGE_SIZE) * kv_dim, "mg_glob_tail_v", 256);
            d_kvarn_kv_f16_        = arena_.alloc_typed<__half>(2ULL * size_t(max_chunk_) * kv_dim, "mg_kvarn_kv16", 256);
            const int rot_pages = std::max(1, std::min(16, max_chunk_ / MG_KV_PAGE_SIZE));
            d_kvarn_rot_scratch_   = arena_.alloc_typed<float>(size_t(rot_pages) * size_t(cfg_.num_kv_heads) * size_t(MG_KV_PAGE_SIZE) * size_t(cfg_.head_dim), "mg_kvarn_rot", 256);
            if (dosa_topk_ > 0) {
                const int dosa_max_m = std::max(32, max_batch_slots_);
                d_global_kvarn_page_keys_ = arena_.alloc_typed<__half>(n_glob * size_t(num_global_pages_) * kv_dim, "mg_dosa_pkeys", 256);
                if (dosa_far_field_) {
                    d_global_kvarn_page_vals_ = arena_.alloc_typed<__half>(n_glob * size_t(num_global_pages_) * kv_dim, "mg_dosa_pvals", 256);
                    d_dosa_ff_k_              = arena_.alloc_typed<float>(size_t(dosa_max_m) * kv_dim, "mg_dosa_ffk", 256);
                    d_dosa_ff_v_              = arena_.alloc_typed<float>(size_t(dosa_max_m) * kv_dim, "mg_dosa_ffv", 256);
                    d_dosa_ff_bias_           = arena_.alloc_typed<float>(size_t(dosa_max_m), "mg_dosa_ffb", 256);
                }
                d_dosa_page_table_        = arena_.alloc_typed<int32_t>(size_t(dosa_max_m) * size_t(max_pages_per_slot_), "mg_dosa_pt", 256);
                d_dosa_scores_            = arena_.alloc_typed<float>(size_t(dosa_max_m) * size_t(max_pages_per_slot_), "mg_dosa_scores", 256);
                d_dosa_coh_               = arena_.alloc_typed<uint8_t>(size_t(dosa_max_m) * size_t(max_pages_per_slot_), "mg_dosa_coh", 256);
                d_dosa_q_fold_            = arena_.alloc_typed<float>(size_t(dosa_max_m) * kv_dim, "mg_dosa_qfold", 256);
                d_dosa_eff_past_len_      = arena_.alloc_typed<int32_t>(size_t(dosa_max_m), "mg_dosa_epast", 256);
            }
        } else {
            d_global_k_cache_i8_ = arena_.alloc_typed<int8_t>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_k_i8", 256);
            d_global_v_cache_i8_ = arena_.alloc_typed<int8_t>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_v_i8", 256);
            d_global_k_scale_    = arena_.alloc_typed<float>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * size_t(cfg_.num_kv_heads), "mg_glob_ks", 256);
            d_global_v_scale_    = arena_.alloc_typed<float>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * size_t(cfg_.num_kv_heads), "mg_glob_vs", 256);
        }
    } else {
        d_global_k_cache_ = arena_.alloc_typed<__half>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_k", 256);
        d_global_v_cache_ = arena_.alloc_typed<__half>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_v", 256);
    }
    d_global_page_table_ = arena_.alloc_typed<int32_t>(size_t(max_batch_slots_) * size_t(max_pages_per_slot_), "mg_glob_pt", 256);
    slot_page_tables_.assign(size_t(max_batch_slots_), {});
    global_bias_cap_ = global_pool_tokens;
    d_global_kv_logit_bias_ = arena_.alloc_typed<float>(global_bias_cap_, "mg_glob_bias", 256);
    HF_CUDA_CHECK(cudaMemsetAsync(d_global_kv_logit_bias_, 0, global_bias_cap_ * sizeof(float), stream_));
    slot_has_photon_bias_.assign(size_t(max_batch_slots_), 0u);
    if (fixed_frame_global_) {
        const size_t mass_elems = size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_global_layers)) *
                                  size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap);
        d_ff_gist_mass_ = arena_.alloc_typed<float>(mass_elems, "mg_ff_mass", 256);
        hf::fixed_frame::launch_fixed_frame_init_mass(d_ff_gist_mass_, static_cast<int>(mass_elems), stream_);
        if (ff_topk_ > 0 && !use_kvarn_global_ && !kv_int8_) {
            const size_t pk_elems = size_t(std::max(1, cfg_.num_global_layers)) * size_t(num_global_pages_) * size_t(KVD);
            d_ff_page_keys_ = arena_.alloc_typed<__half>(pk_elems, "mg_ff_pk", 256);
            HF_CUDA_CHECK(cudaMemsetAsync(d_ff_page_keys_, 0, pk_elems * sizeof(__half), stream_));
            d_ff_active_pt_ = arena_.alloc_typed<int32_t>(size_t(max_pages_per_slot_), "mg_ff_apt", 256);
            d_ff_eff_past_  = arena_.alloc_typed<int32_t>(1, "mg_ff_epast", 256);
        }
        std::fprintf(stderr,
            "[MuseGlimmerEngine] Opt-in O(1) Fixed-Frame NoPE KV enabled: frame=%d [anchor=%d|gist=%d|recalled=%d|bridge=%d|window=%d], %.1f MiB/slot x %d slots (ff_topk=%d)\n",
            fixed_frame_cfg_.frame_cap(), fixed_frame_cfg_.anchor_cap, fixed_frame_cfg_.gist_cap,
            fixed_frame_cfg_.recalled_cap, fixed_frame_cfg_.bridge_cap, fixed_frame_cfg_.window_cap,
            double(hf::fixed_frame::FixedFrameConfig::bytes_per_slot(
                std::max(1, cfg_.num_global_layers), cfg_.num_kv_heads, cfg_.head_dim, fixed_frame_cfg_, 2)) / (1024.0 * 1024.0),
            max_batch_slots_, ff_topk_);
    }

    d_tok_ids_      = arena_.alloc_typed<int32_t>(size_t(max_chunk_), "mg_tok", 256);
    d_argmax_       = arena_.alloc_typed<int32_t>(32, "mg_argmax", 256);
    d_topk_ids_     = arena_.alloc_typed<int32_t>(32ULL * 64ULL, "mg_topk_ids", 256);
    d_topk_vals_    = arena_.alloc_typed<float>(32ULL * 64ULL, "mg_topk_vals", 256);
    d_cur_pos_      = arena_.alloc_typed<int32_t>(1, "mg_curpos", 256);
    d_swa_cur_pos_  = arena_.alloc_typed<int32_t>(1, "mg_swacurpos", 256);
    d_tree_mask_    = arena_.alloc_typed<uint32_t>(32, "mg_tmask", 256);
    d_tree_depth_   = arena_.alloc_typed<int32_t>(32, "mg_tdepth", 256);
    d_tree_slots_   = arena_.alloc_typed<int32_t>(32, "mg_tslots", 256);
    d_ffn_active_mask_ = arena_.alloc_typed<uint8_t>(size_t(std::max(1, FF >> 7)), "mg_ffn_amask", 256);
    d_batch_slots_  = arena_.alloc_typed<int32_t>(32, "mg_bslots", 256);
    d_batch_pos_    = arena_.alloc_typed<int32_t>(32, "mg_bpos", 256);
    d_swa_batch_pos_= arena_.alloc_typed<int32_t>(32, "mg_swabpos", 256);
    d_attn_partial_ = arena_.alloc_typed<float>(32ULL * size_t(cfg_.num_heads) * 32ULL * size_t(cfg_.head_dim + 2), "mg_partial", 256);
    d_x_            = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_x", 256);
    d_x_norm_   = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_xnorm", 256);
    d_res_      = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_res", 256);
    d_q_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_q", 256);
    d_gate_     = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_gate", 256);
    d_attn_out_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_aout", 256);
    d_k_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(KVD), "mg_k", 256);
    d_v_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(KVD), "mg_v", 256);
    d_ffn_gate_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(FF), "mg_fgate", 256);
    d_ffn_up_   = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(FF), "mg_fup", 256);
    d_logits_   = arena_.alloc_typed<float>(logits_elems, "mg_logits", 256);
    (void)cudaMallocHost(&h_pinned_verify_, sizeof(PinnedVerifyStage));

    if (is_exl3_) {
        d_exl3_x_f16_   = arena_.alloc_typed<__half>(size_t(max_chunk_) * size_t(max_act), "mg_exl3_xf16", 256);
        d_exl3_scratch_ = arena_.alloc(64ULL << 20, "mg_exl3_scratch", 256);
    } else {
        d_x_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * size_t(max_act), "mg_xbf16", 256);
        d_y_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * size_t(max_act), "mg_ybf16", 256);
        d_w_bf16_   = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "mg_wbf16", 256);
        d_x_i8_     = arena_.alloc_typed<int8_t>(size_t(max_chunk_) * size_t(max_act), "mg_xi8", 256);
        d_y_i8_     = arena_.alloc_typed<int8_t>(size_t(max_chunk_) * size_t(max_act), "mg_yi8", 256);
        d_x_scale_  = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_xs", 256);
        d_x_sum_    = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_xsum", 256);
        d_y_scale_  = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_ys", 256);
        d_y_sum_    = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_ysum", 256);
    }

    if (lora_r > 0) {
        lora_rank_ = lora_r;
        d_lora_tmp_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(lora_r), "mg_loratmp", 256);
        SafetensorsLoader lloader;
        lloader.open_files({opt.lora_dir + "/adapter_model.safetensors"});
        auto upload_lora_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
            if (!lloader.has_tensor(name)) return nullptr;
            const auto& info = lloader.get_info(name);
            const size_t elems = info.nbytes / (info.dtype == "F32" ? 4 : 2);
            if (elems != expected_elems) return nullptr;
            std::vector<float> host_f32(elems);
            if (info.dtype == "F32") {
                std::memcpy(host_f32.data(), lloader.raw_ptr(name), info.nbytes);
            } else if (info.dtype == "BF16") {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(lloader.raw_ptr(name));
                for (size_t i = 0; i < elems; ++i) {
                    uint32_t u = uint32_t(p[i]) << 16;
                    std::memcpy(&host_f32[i], &u, 4);
                }
            } else if (info.dtype == "F16") {
                const __half* p = reinterpret_cast<const __half*>(lloader.raw_ptr(name));
                for (size_t i = 0; i < elems; ++i) host_f32[i] = __half2float(p[i]);
            }
            float* d_dst = arena_.alloc_typed<float>(elems, "mg_lora", 256);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dst, host_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
            return d_dst;
        };
        auto find_lora = [&](int l, const char* proj, int out_d, int in_d) -> LoraProj {
            LoraProj lp;
            const std::string s1 = "base_model.model.model.layers." + std::to_string(l) + ".self_attn." + proj;
            const std::string s2 = "base_model.model.model.layers." + std::to_string(l) + ".mlp." + proj;
            for (const auto& base : {s1, s2}) {
                float* a = upload_lora_f32(base + ".lora_A.weight", size_t(lora_r) * size_t(in_d));
                float* b = upload_lora_f32(base + ".lora_B.weight", size_t(out_d) * size_t(lora_r));
                if (a && b) { lp.A = a; lp.B = b; lp.rank = lora_r; lp.scale = lora_eff_scale; break; }
            }
            return lp;
        };
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            lw.lora_q    = find_lora(l, "q_proj", QD, H);
            lw.lora_k    = find_lora(l, "k_proj", KVD, H);
            lw.lora_v    = find_lora(l, "v_proj", KVD, H);
            lw.lora_o    = find_lora(l, "o_proj", H, QD);
            lw.lora_gate = find_lora(l, "gate_proj", FF, H);
            lw.lora_up   = find_lora(l, "up_proj", FF, H);
            lw.lora_down = find_lora(l, "down_proj", H, FF);
        }
        std::fprintf(stderr, "[MuseGlimmerEngine] Loaded PEFT LoRA r=%d eff_scale=%.4f from '%s'\n",
                     lora_r, lora_eff_scale, opt.lora_dir.c_str());
    }

    if (!is_exl3_ && ggml_q::has_fused_moe_wmma() && std::getenv("NEFON_NO_Q4K_T16") == nullptr) {
        const bool check_uniform = (std::getenv("NEFON_NO_Q4K_UNIFORM") == nullptr);
        int q4k_t16_cnt = 0, q4k_uniform_cnt = 0, q3_u16_cnt = 0, q2_u16_cnt = 0;
        int q3_mode = 0; // 0=off, 1=ffn, 2=all (attn+ffn)
        const char* q3_env = std::getenv("NEFON_Q3_U16");
        if (q3_env && q3_env[0]) {
            if (std::strcmp(q3_env, "ffn") == 0 || std::strcmp(q3_env, "1") == 0) q3_mode = 1;
            else if (std::strcmp(q3_env, "all") == 0 || std::strcmp(q3_env, "2") == 0) q3_mode = 2;
        }
        // Opt-in Q2_U16 (2.25 bpw) modes:
        //   ffn_mix     : Q2_U16 FFN on non-core layers + Q3_U16 FFN on sensitive mid-band [18..35] (~2.60 bpw)
        //   ffn         : Q2_U16 FFN on all 52 layers (2.25 bpw)
        //   ffn_mix_all : ffn_mix + Q3_U16 Attention (qkv/wo)
        //   ffn_all     : ffn + Q3_U16 Attention (qkv/wo)
        //   ffn_mix_qwo : ffn_mix + Q3_U16 wq/wgate/wo (keeping wk/wv lossless Q4K_U16 for clean KV cache)
        //   ffn_wht     : SpinQuant-style WHT-128 rotated Q2_U16 FFN on all 52 layers (or keep_ends via NEFON_Q2_WHT_KEEP_ENDS)
        //   ffn_wht_qwo : ffn_wht + Q3_U16 wq/wgate/wo
        //   ffn_mix_wht : ffn_mix with WHT-128 rotation on Q2_U16 FFN layers
        int q2_mode = 0; // 0=off, 1=ffn_mix, 2=ffn, 3=ffn_mix_all, 4=ffn_all, 5=ffn_mix_qwo, 6=ffn_wht_qwo
        bool q2_wht = (std::getenv("NEFON_Q2_WHT") != nullptr && std::strcmp(std::getenv("NEFON_Q2_WHT"), "0") != 0);
        const char* q2_env = std::getenv("NEFON_Q2_U16");
        if (q2_env && q2_env[0]) {
            if (std::strcmp(q2_env, "ffn_mix") == 0 || std::strcmp(q2_env, "mix") == 0 || std::strcmp(q2_env, "1") == 0) q2_mode = 1;
            else if (std::strcmp(q2_env, "ffn") == 0 || std::strcmp(q2_env, "2") == 0) q2_mode = 2;
            else if (std::strcmp(q2_env, "ffn_mix_all") == 0 || std::strcmp(q2_env, "mix_all") == 0) q2_mode = 3;
            else if (std::strcmp(q2_env, "ffn_all") == 0 || std::strcmp(q2_env, "all") == 0) q2_mode = 4;
            else if (std::strcmp(q2_env, "ffn_mix_qwo") == 0 || std::strcmp(q2_env, "mix_qwo") == 0 || std::strcmp(q2_env, "5") == 0) q2_mode = 5;
            else if (std::strcmp(q2_env, "ffn_wht") == 0) { q2_mode = 2; q2_wht = true; }
            else if (std::strcmp(q2_env, "ffn_wht_qwo") == 0) { q2_mode = 6; q2_wht = true; }
            else if (std::strcmp(q2_env, "ffn_mix_wht") == 0) { q2_mode = 1; q2_wht = true; }
        }
        int q2_wht_keep_ends = (q2_wht && (q2_mode == 2 || q2_mode == 6)) ? 2 : 0;
        if (const char* we = std::getenv("NEFON_Q2_WHT_KEEP_ENDS"); we && we[0]) {
            q2_wht_keep_ends = std::max(0, std::atoi(we));
        }
        int q2_mid_lo = 18, q2_mid_hi = 35;
        if (const char* km = std::getenv("NEFON_Q2_KEEP_MID"); km && km[0]) {
            int lo = -1, hi = -1;
            if (std::sscanf(km, "%d:%d", &lo, &hi) == 2) {
                q2_mid_lo = lo; q2_mid_hi = hi;
            }
        }
        int q3_keep_ends = 0;
        if (const char* ke = std::getenv("NEFON_Q3_U16_KEEP_ENDS"); ke && ke[0]) {
            q3_keep_ends = std::max(0, std::atoi(ke));
        }
        const bool q_calib = ((q3_mode > 0 || q2_mode > 0) &&
                              std::getenv("NEFON_NO_Q3_U16_CALIB") == nullptr &&
                              d_swa_k_cache_ != nullptr && d_swa_v_cache_ != nullptr &&
                              d_logits_ != nullptr && swa_cap_ >= 128 && max_chunk_ >= 64);
        float q3_calib_pow = 0.5f;
        if (const char* cp = std::getenv("NEFON_Q3_CALIB_POW"); cp && cp[0]) {
            q3_calib_pow = std::clamp(std::strtof(cp, nullptr), 0.1f, 3.0f);
        }
        float q2_calib_pow = 1.5f; // E[x^2]^1.5 = rms^3 (empirical optimum for Q2_U16 WLS MSE)
        if (const char* cp = std::getenv("NEFON_Q2_CALIB_POW"); cp && cp[0]) {
            q2_calib_pow = std::clamp(std::strtof(cp, nullptr), 0.1f, 3.0f);
        }
        int M_cal = 0;
        float* d_imp_attn = nullptr;
        float* d_imp_wo   = nullptr;
        float* d_imp_ffn  = nullptr;
        float* d_imp_dn   = nullptr;
        if (q_calib) {
            auto vocab_strs = gguf_.read_string_array("tokenizer.ggml.tokens");
            std::unordered_map<std::string, int32_t> tok_map;
            const size_t n_scan = std::min<size_t>(vocab_strs.size(), 100000);
            tok_map.reserve(n_scan);
            for (size_t i = 0; i < n_scan; ++i) {
                if (!vocab_strs[i].empty() && tok_map.find(vocab_strs[i]) == tok_map.end()) {
                    tok_map.emplace(vocab_strs[i], static_cast<int32_t>(i));
                }
            }
            const std::string cal_text =
                "The transformer attention mechanism computes scaled dot-product queries, keys, and values across heads. "
                "template <typename T> inline T clamp_val(T x, T lo, T hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n"
                "{\"tool\": \"read_file\", \"args\": {\"path\": \"src/engine.cu\", \"start_line\": 128, \"end_line\": 256}}\n"
                "For a 30B model quantized to 3.25 bits per weight, memory bandwidth determines decode throughput and latency. "
                "def solve(matrix, eps=1e-6):\n    norm = sum(v * v for v in matrix) ** 0.5\n    return [v / (norm + eps) for v in matrix]\n"
                "In Linux virtual memory, 4-level page tables map virtual addresses to physical frames; munmap triggers TLB shootdown IPIs. "
                "class SpscRing { std::atomic<size_t> head{0}, tail{0}; bool push(int v) { size_t t = tail.load(); return t < 64; } };\n";
            std::vector<int32_t> cal_ids;
            cal_ids.reserve(256);
            if (cfg_.vocab_size > 200000) cal_ids.push_back(200000); // BOS
            const int target_m = std::min({256, max_chunk_, swa_cap_});
            for (size_t pos = 0; pos < cal_text.size() && int(cal_ids.size()) < target_m; ) {
                int32_t best_id = -1;
                size_t best_len = 0;
                const size_t max_l = std::min<size_t>(16, cal_text.size() - pos);
                for (size_t len = max_l; len >= 1; --len) {
                    std::string sub = cal_text.substr(pos, len);
                    auto it = tok_map.find(sub);
                    if (it == tok_map.end() && !sub.empty() && sub[0] == ' ') {
                        std::string gsub = "\xC4\xA0" + sub.substr(1); // GPT-2 BPE 'Ġ'
                        it = tok_map.find(gsub);
                        if (it == tok_map.end()) {
                            std::string ssub = "\xE2\x96\x81" + sub.substr(1); // SentencePiece '▁'
                            it = tok_map.find(ssub);
                        }
                    }
                    if (it != tok_map.end()) {
                        best_id = it->second;
                        best_len = len;
                        break;
                    }
                }
                if (best_id >= 0) {
                    cal_ids.push_back(best_id);
                    pos += best_len;
                } else {
                    ++pos;
                }
            }
            if (int(cal_ids.size()) >= 32) {
                M_cal = int(cal_ids.size());
                HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, cal_ids.data(), size_t(M_cal) * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, stream_));
                ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, M_cal, H, stream_);
                launch_mg_rmsnorm(d_x_, nullptr, d_x_, M_cal, H, cfg_.rms_norm_eps, stream_);
                d_imp_attn = d_logits_;
                d_imp_wo   = d_imp_attn + H;
                d_imp_ffn  = d_imp_wo + QD;
                d_imp_dn   = d_imp_ffn + H;
            }
        }
        auto try_repack_q2_u16 = [&](QuantWeight& w, const float* d_col_imp, bool wht128 = false) -> bool {
            if (w.is_exl3 || w.ptr == nullptr || w.type != uint32_t(GgmlType::Q4_K) ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return false;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (chunk_rows < 1024 && w.rows > chunk_rows) return false;
            chunk_rows = std::min(1024, chunk_rows & ~1023);
            if (chunk_rows == 0) chunk_rows = w.rows;
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * ggml_q::kQ2U16TileBytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, stream_));
                if (!ggml_q::launch_ggml_q4k_to_q2_u16(d_w_bf16_, dst_p, nr, w.cols, stream_, d_col_imp, wht128)) return false;
            }
            w.is_q2_u16 = true;
            w.is_wht128 = wht128;
            ++q2_u16_cnt;
            return true;
        };
        auto try_repack_q3_u16 = [&](QuantWeight& w, const float* d_col_imp) -> bool {
            if (w.is_exl3 || w.ptr == nullptr || w.type != uint32_t(GgmlType::Q4_K) ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return false;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (chunk_rows < 1024 && w.rows > chunk_rows) return false;
            chunk_rows = std::min(1024, chunk_rows & ~1023);
            if (chunk_rows == 0) chunk_rows = w.rows;
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * ggml_q::kQ3U16TileBytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, stream_));
                if (!ggml_q::launch_ggml_q4k_to_q3_u16(d_w_bf16_, dst_p, nr, w.cols, stream_, d_col_imp)) return false;
            }
            w.is_q3_u16 = true;
            ++q3_u16_cnt;
            return true;
        };
        auto try_repack = [&](QuantWeight& w, bool kmaj) {
            if (w.is_exl3 || w.is_q3_u16 || w.is_q2_u16 || w.ptr == nullptr || w.type != uint32_t(GgmlType::Q4_K) ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
            bool is_unif = false;
            if (check_uniform && ggml_q::launch_ggml_q4k_check_uniform(w.ptr, w.rows, w.cols, d_argmax_, stream_)) {
                int32_t h_flag = 0;
                HF_CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                is_unif = (h_flag != 0);
            }
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            const size_t tile_bytes = is_unif ? 2176ULL : 2304ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (kmaj) {
                if (chunk_rows < 1024 && w.rows > chunk_rows) return;
                chunk_rows = std::min(1024, chunk_rows & ~1023);
                if (chunk_rows == 0) chunk_rows = w.rows;
            }
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * tile_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, stream_));
                if (!ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, dst_p, nr, w.cols, stream_, kmaj, is_unif)) return;
            }
            w.is_q4k_t16 = true;
            w.is_q4k_t16_kmaj = kmaj;
            w.is_q4k_uniform = is_unif;
            ++q4k_t16_cnt;
            if (is_unif) ++q4k_uniform_cnt;
        };
        const bool use_kmaj = (std::getenv("NEFON_NO_Q4K_KMAJ") == nullptr);
        for (int li = 0; li < int(layers_.size()); ++li) {
            auto& lw = layers_[size_t(li)];
            const bool l_elig = (li >= q3_keep_ends && li < int(layers_.size()) - q3_keep_ends);
            const bool is_q2_mix_core = (q2_mode == 1 || q2_mode == 3 || q2_mode == 5) && (li >= q2_mid_lo && li <= q2_mid_hi);
            const bool is_q2_wht_end  = q2_wht && (q2_wht_keep_ends > 0) &&
                                        (li < q2_wht_keep_ends || li >= int(layers_.size()) - q2_wht_keep_ends);
            const bool q2_ffn  = (q2_mode > 0) && !is_q2_mix_core && !is_q2_wht_end;
            const bool q3_attn = l_elig && (q3_mode >= 2 || q2_mode == 3 || q2_mode == 4);
            const bool q3_qwo  = l_elig && (q3_attn || q2_mode == 5 || q2_mode == 6);
            const bool q3_ffn  = !q2_ffn && ((q2_mode > 0 && (is_q2_mix_core || is_q2_wht_end)) || (l_elig && q3_mode >= 1));
            const float ffn_pow = q2_ffn ? q2_calib_pow : q3_calib_pow;
            if (M_cal > 0) {
                const int HQ  = cfg_.num_heads;
                const int HKV = cfg_.num_kv_heads;
                const int D   = cfg_.head_dim;
                const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta;
                launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, M_cal, H, cfg_.rms_norm_eps, stream_);
                mg_col_imp_f32_kernel<<<(H + 255) / 256, 256, 0, stream_>>>(d_x_norm_, d_imp_attn, M_cal, H, q3_calib_pow);
                linear_f32(lw.wq, d_x_norm_, d_q_, M_cal);
                linear_f32(lw.wgate, d_x_norm_, d_gate_, M_cal);
                linear_f32(lw.wk, d_x_norm_, d_k_, M_cal);
                linear_f32(lw.wv, d_x_norm_, d_v_, M_cal);
                launch_mg_q_norm_rope(d_q_, lw.q_norm, 0, M_cal, HQ, D, cfg_.rope_dim, theta,
                                      cfg_.rms_norm_eps, lw.is_swa, rope_neox_, stream_);
                launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, d_swa_k_cache_, d_swa_v_cache_,
                                             0, M_cal, HKV, D, cfg_.rope_dim, theta, cfg_.rms_norm_eps,
                                             lw.is_swa, rope_neox_, swa_cap_, stream_);
                launch_mg_gqa_attention(d_q_, d_swa_k_cache_, d_swa_v_cache_, d_attn_out_,
                                        0, M_cal, HQ, HKV, D, lw.is_swa ? cfg_.sliding_window : 0,
                                        swa_cap_, stream_, d_gate_);
                mg_col_imp_f32_kernel<<<(QD + 255) / 256, 256, 0, stream_>>>(d_attn_out_, d_imp_wo, M_cal, QD, q3_calib_pow);
                linear_f32(lw.wo, d_attn_out_, d_res_, M_cal);
                launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_attn_norm, M_cal, H, cfg_.rms_norm_eps, stream_);
                launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, M_cal, H, cfg_.rms_norm_eps, stream_);
                mg_col_imp_f32_kernel<<<(H + 255) / 256, 256, 0, stream_>>>(d_x_norm_, d_imp_ffn, M_cal, H, ffn_pow);
                linear_f32(lw.ffn_gate, d_x_norm_, d_ffn_gate_, M_cal);
                linear_f32(lw.ffn_up, d_x_norm_, d_ffn_up_, M_cal);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M_cal) * size_t(FF), stream_);
                mg_col_imp_f32_kernel<<<(FF + 255) / 256, 256, 0, stream_>>>(d_ffn_gate_, d_imp_dn, M_cal, FF, ffn_pow);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M_cal);
                launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_ffw_norm, M_cal, H, cfg_.rms_norm_eps, stream_);
            }
            if (!(q3_qwo  && try_repack_q3_u16(lw.wq, d_imp_attn)))      try_repack(lw.wq, use_kmaj);
            if (!(q3_qwo  && try_repack_q3_u16(lw.wgate, d_imp_attn)))   try_repack(lw.wgate, use_kmaj);
            if (!(q3_attn && try_repack_q3_u16(lw.wk, d_imp_attn)))      try_repack(lw.wk, use_kmaj);
            if (!(q3_attn && try_repack_q3_u16(lw.wv, d_imp_attn)))      try_repack(lw.wv, use_kmaj);
            if (!(q3_qwo  && try_repack_q3_u16(lw.wo, d_imp_wo)))        try_repack(lw.wo, use_kmaj);
            if (!(q2_ffn  && try_repack_q2_u16(lw.ffn_gate, d_imp_ffn, q2_wht)) &&
                !(q3_ffn  && try_repack_q3_u16(lw.ffn_gate, d_imp_ffn))) try_repack(lw.ffn_gate, use_kmaj);
            if (!(q2_ffn  && try_repack_q2_u16(lw.ffn_up, d_imp_ffn, q2_wht)) &&
                !(q3_ffn  && try_repack_q3_u16(lw.ffn_up, d_imp_ffn)))   try_repack(lw.ffn_up, use_kmaj);
            if (!(q2_ffn  && try_repack_q2_u16(lw.ffn_down, d_imp_dn, q2_wht)) &&
                !(q3_ffn  && try_repack_q3_u16(lw.ffn_down, d_imp_dn)))  try_repack(lw.ffn_down, use_kmaj);
        }
        if (std::getenv("NEFON_NO_EMBD_T16") == nullptr) {
            try_repack(w_embd_, use_kmaj);
            if (w_output_.ptr == w_embd_.ptr) {
                w_output_.is_q4k_t16 = w_embd_.is_q4k_t16;
                w_output_.is_q4k_t16_kmaj = w_embd_.is_q4k_t16_kmaj;
                w_output_.is_q4k_uniform = w_embd_.is_q4k_uniform;
            } else {
                try_repack(w_output_, use_kmaj);
            }
        }
        if (q4k_t16_cnt > 0 || q3_u16_cnt > 0 || q2_u16_cnt > 0) {
            std::fprintf(stderr, "[MuseGlimmerEngine] Repacked %d Q4_K tensors to T16/U16 (kmaj=%d, u16=%d/%d, x128=%d)\n",
                         q4k_t16_cnt, use_kmaj ? 1 : 0, q4k_uniform_cnt, q4k_t16_cnt,
                         (std::getenv("NEFON_NO_X128") == nullptr) ? 1 : 0);
            if (q3_u16_cnt > 0) {
                std::fprintf(stderr, "[MuseGlimmerEngine] Converted %d Q4_K tensors to Q3_U16 (mode=%s, keep_ends=%d, calib=%s%d pow=%.2f, 3.25 bpw, kmaj=1)\n",
                             q3_u16_cnt, (q2_mode == 5) ? "qwo+mid" : ((q3_mode == 2 || q2_mode >= 3) ? "all" : "ffn"), q3_keep_ends,
                             (M_cal > 0) ? "awq_m" : "off_", M_cal, q3_calib_pow);
            }
            if (q2_u16_cnt > 0) {
                const char* mstr = (q2_mode == 1) ? (q2_wht ? "ffn_mix_wht" : "ffn_mix")
                                 : (q2_mode == 2) ? (q2_wht ? "ffn_wht" : "ffn")
                                 : (q2_mode == 3) ? "ffn_mix_all"
                                 : (q2_mode == 4) ? "ffn_all"
                                 : (q2_mode == 5) ? "ffn_mix_qwo"
                                                  : "ffn_wht_qwo";
                std::fprintf(stderr, "[MuseGlimmerEngine] Converted %d Q4_K tensors to Q2_U16 (mode=%s, wht128=%d, keep_mid=%d:%d, keep_ends=%d, calib=%s%d pow=%.2f, 2.25 bpw, kmaj=1)\n",
                             q2_u16_cnt, mstr, q2_wht ? 1 : 0, q2_mid_lo, q2_mid_hi, q2_wht_keep_ends,
                             (M_cal > 0) ? "awq_m" : "off_", M_cal, q2_calib_pow);
            }
        }
    }
    if (!is_exl3_ && ggml_q::has_fused_moe_wmma() &&
        std::getenv("NEFON_NO_IQ_T32") == nullptr && std::getenv("NEFON_NO_Q8IN") == nullptr) {
        int repacked_iq_t32 = 0;
        auto try_repack_iq_t32 = [&](QuantWeight& w) {
            if (w.is_exl3 || w.is_q4k_t16 || w.ptr == nullptr ||
                w.type == uint32_t(GgmlType::Q4_K) ||
                !ggml_q::supports_iq_linear_q8_in(w.type) ||
                w.rows < 128 || (w.rows & 31) != 0 || (w.cols & 255) != 0) {
                return;
            }
            const size_t rb = ggml_q::row_bytes(w.type, w.cols);
            // Must be a multiple of IQ_T32 KMAJ band size (32 tiles * 32 rows = 1024 rows) so
            // chunk-local banded tile offsets match full-tensor iq_t32_tile_index() exactly.
            const int chunk_rows = 1024;
            std::vector<uint8_t> h_src(size_t(chunk_rows) * rb);
            std::vector<uint8_t> h_dst(size_t(chunk_rows) * rb);
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                const size_t bytes = size_t(nr) * rb;
                uint8_t* p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                HF_CUDA_CHECK(cudaMemcpy(h_src.data(), p, bytes, cudaMemcpyDeviceToHost));
                ggml_q::repack_iq_to_t32_cpu(w.type, h_src.data(), h_dst.data(), nr, w.cols);
                HF_CUDA_CHECK(cudaMemcpy(p, h_dst.data(), bytes, cudaMemcpyHostToDevice));
            }
            w.is_iq_t32 = true;
            ++repacked_iq_t32;
        };
        for (auto& lw : layers_) {
            try_repack_iq_t32(lw.wq);
            try_repack_iq_t32(lw.wgate);
            try_repack_iq_t32(lw.wk);
            try_repack_iq_t32(lw.wv);
            try_repack_iq_t32(lw.wo);
            try_repack_iq_t32(lw.ffn_gate);
            try_repack_iq_t32(lw.ffn_up);
            try_repack_iq_t32(lw.ffn_down);
        }
        if (w_output_.ptr != w_embd_.ptr) {
            try_repack_iq_t32(w_output_);
        }
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        // Fused register-dequant IQ_T32 BF16 WMMA prefill never materializes BF16 weight tiles in HBM/IC,
        // so discrete RDNA3/4 GPUs (non-UMA, >= 32 CUs) benefit from dense_chunk=1024 when scratch capacity
        // already allows it (e.g. photon/photon-dsa max_chunk_=2048): 2x fewer weight reads & no sk=2 atomics on ffn_down.
        if (repacked_iq_t32 > 0 && req_chunk <= 0 && max_chunk_ >= 1024 &&
            std::getenv("NEFON_NO_IQ_CHUNK1024") == nullptr &&
            std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) {
            const auto& gprof = hf::nefon_gpu_profile(device_id_);
            if (!gprof.is_uma && gprof.num_cus >= 32) {
                dense_chunk_ = std::min(max_chunk_, 1024);
                std::fprintf(stderr,
                    "[MuseGlimmerEngine] Discrete RDNA3/4 IQ_T32 WMMA prefill: dense_chunk=%d (repacked=%d, CUs=%d)\n",
                    dense_chunk_, repacked_iq_t32, gprof.num_cus);
            }
        }
#endif
    }

    arena_.freeze();
    if (std::getenv("NEFON_NO_PINNED_PREFIX_DMA") == nullptr && d_ffn_gate_ != nullptr) {
        const size_t stage_bytes = size_t(max_chunk_) * size_t(cfg_.intermediate_size) * sizeof(float);
        static constexpr size_t kBounceSizes[] = {32ULL << 20, 8ULL << 20, 4ULL << 20, 2ULL << 20};
        for (size_t sz : kBounceSizes) {
            const size_t want_bounce = std::min(stage_bytes, sz);
            if (want_bounce < (1ULL << 20)) continue;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_dma_bounce_), want_bounce, cudaHostAllocDefault) == cudaSuccess) {
                dma_bounce_bytes_ = want_bounce;
                std::fprintf(stderr, "[MuseGlimmerEngine] Pinned prefix DMA bounce buffer: %.1f MiB\n",
                             double(dma_bounce_bytes_) / (1024.0 * 1024.0));
                break;
            }
            (void)cudaGetLastError();
            h_dma_bounce_ = nullptr;
            dma_bounce_bytes_ = 0;
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    initialized_ = true;
    reset();
    init_disk_spill(model_path, opt);
}

int MuseGlimmerEngine::total_kv_capacity_tokens() const {
    return num_global_pages_ * MG_KV_PAGE_SIZE;
}

int MuseGlimmerEngine::used_kv_tokens() const {
    if (fixed_frame_global_) {
        int used = 0;
        for (size_t s = 0; s < slot_pos_.size(); ++s) {
            used += std::max(0, slot_pos_[s]);
        }
        return std::min(used, total_kv_capacity_tokens());
    }
    const int used_pages = std::max(0, num_global_pages_ - static_cast<int>(free_global_pages_.size()));
    return used_pages * MG_KV_PAGE_SIZE;
}

bool MuseGlimmerEngine::can_allocate_tokens(int total_tokens) const {
    if (total_tokens <= 0 || fixed_frame_global_) return true;
    const int needed_pages = (total_tokens + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
    return static_cast<int>(free_global_pages_.size()) >= needed_pages;
}

void MuseGlimmerEngine::ensure_slot_pages(int slot_id, int needed_tokens) {
    if (slot_id < 0 || slot_id >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::ensure_slot_pages: invalid slot");
    }
    if (needed_tokens <= 0) return;
    const size_t needed_pages = size_t((needed_tokens + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
    auto& pt = slot_page_tables_[size_t(slot_id)];
    if (pt.size() >= needed_pages) return;
    if (fixed_frame_global_) {
        // Each slot owns a dedicated contiguous slice `[slot * max_pages_per_slot_, (slot + 1) * max_pages_per_slot_)`.
        const size_t need = std::min(needed_pages, size_t(max_pages_per_slot_));
        if (pt.size() < need) {
            const size_t old_count = pt.size();
            const int32_t base_pid = slot_id * max_pages_per_slot_;
            for (size_t i = old_count; i < need; ++i) {
                const int32_t pid = base_pid + static_cast<int32_t>(i);
                pt.push_back(pid);
                if (pid >= 0 && pid < num_global_pages_) {
                    if (d_global_kv_logit_bias_ && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
                        HF_CUDA_CHECK(cudaMemsetAsync(
                            d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE), 0,
                            size_t(MG_KV_PAGE_SIZE) * sizeof(float), stream_));
                    }
                }
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_) + old_count,
                pt.data() + old_count,
                (need - old_count) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream_));
        }
        return;
    }
    if (needed_pages > size_t(max_pages_per_slot_)) {
        throw std::runtime_error("MuseGlimmerEngine: sequence exceeds max_seq_len");
    }
    const size_t add_count = needed_pages - pt.size();
    if (free_global_pages_.size() < add_count) {
        throw std::runtime_error("MuseGlimmerEngine: global KV page pool exhausted");
    }
    const size_t old_count = pt.size();
    for (size_t i = 0; i < add_count; ++i) {
        const int32_t pid = free_global_pages_.back();
        free_global_pages_.pop_back();
        if (pid >= 0 && pid < num_global_pages_) {
            global_page_refcnt_[size_t(pid)] = 1;
            if (d_global_kv_logit_bias_ && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
                HF_CUDA_CHECK(cudaMemsetAsync(
                    d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE), 0,
                    size_t(MG_KV_PAGE_SIZE) * sizeof(float), stream_));
            }
        }
        pt.push_back(pid);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_) + old_count,
        pt.data() + old_count,
        add_count * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream_));
}

int MuseGlimmerEngine::estimate_prefill_kv_tokens(int num_tokens) const {
    if (num_tokens <= 0) return 0;
    if (!enable_photon_ || num_tokens < photon_min_tokens_) return num_tokens;
    const int C = (photon_compress_ >= 2) ? photon_compress_
                : ((num_tokens >= 32768) ? 32 : ((num_tokens >= 16384) ? 16 : ((num_tokens >= 4096) ? 8 : 4)));
    const int cap_ht = (num_tokens >= 16384) ? 256 : ((num_tokens < 4096) ? 128 : 256);
    const int head = std::min(std::min(photon_head_tokens_, cap_ht), num_tokens);
    const int tail = std::min(std::min(photon_tail_tokens_, cap_ht), num_tokens - head);
    const int mid_raw = num_tokens - head - tail;
    const int mid_aligned = (mid_raw / C) * C;
    const int rem_tail = num_tokens - head - mid_aligned;
    const int max_salient = enable_photon_dsa_ ? std::min(mid_aligned, std::max(4, 512 / C) * C) : 0;
    return head + max_salient + (mid_aligned - max_salient) / C + rem_tail;
}

void MuseGlimmerEngine::reset() {
    cur_pos_ = 0;
    last_prefill_compressed_from_ = -1;
    history_ids_.clear();
    swa_ckpt_pos_ = 0;
    swa_ckpt_raw_pos_ = 0;
    swa_ckpts_.clear();
    for (auto& ck : slot_swa_ckpt_) { ck.pos = 0; ck.raw_pos = 0; ck.buf.clear(); }
    std::fill(slot_pos_.begin(), slot_pos_.end(), 0);
    std::fill(slot_logical_pos_.begin(), slot_logical_pos_.end(), 0);
    std::fill(slot_swa_pos_.begin(), slot_swa_pos_.end(), 0);
    for (auto& h : slot_history_) h.clear();
    std::fill(slot_photon_l02_pos_.begin(), slot_photon_l02_pos_.end(), 0);
    std::fill(slot_photon_compressed_end_.begin(), slot_photon_compressed_end_.end(), 0);
    std::fill(slot_has_photon_bias_.begin(), slot_has_photon_bias_.end(), 0u);
    if (d_global_kv_logit_bias_ && global_bias_cap_ > 0) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_global_kv_logit_bias_, 0, global_bias_cap_ * sizeof(float), stream_));
    }
    if (fixed_frame_global_ && d_ff_gist_mass_) {
        const int total_wells = max_batch_slots_ * std::max(1, cfg_.num_global_layers) *
                                cfg_.num_kv_heads * fixed_frame_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(d_ff_gist_mass_, total_wells, stream_);
    }
    for (auto& pt : slot_page_tables_) pt.clear();
    free_global_pages_.resize(size_t(num_global_pages_));
    global_page_refcnt_.assign(size_t(num_global_pages_), 0);
    for (int i = 0; i < num_global_pages_; ++i) {
        free_global_pages_[size_t(i)] = num_global_pages_ - 1 - i;
    }
}

void MuseGlimmerEngine::release_global_page(int32_t pid) {
    if (pid < 0 || pid >= num_global_pages_) return;
    if (global_page_refcnt_[size_t(pid)] > 0) {
        if (--global_page_refcnt_[size_t(pid)] == 0) {
            free_global_pages_.push_back(pid);
        }
    } else {
        free_global_pages_.push_back(pid);
    }
}

uint64_t MuseGlimmerEngine::cow_shared_pages_count() const {
    uint64_t cnt = 0;
    for (int rc : global_page_refcnt_) {
        if (rc > 1) ++cnt;
    }
    return cnt;
}

void MuseGlimmerEngine::swa_slot_copy_d2d(int dst_slot, int src_slot) {
    if (dst_slot < 0 || dst_slot >= max_batch_slots_ || src_slot < 0 || src_slot >= max_batch_slots_ ||
        dst_slot == src_slot) return;
    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int KVD = cfg_.kv_dim();
    const size_t slot_kv_stride = size_t(swa_cap_) * size_t(KVD);
    const size_t swa_layer_stride = size_t(max_batch_slots_) * slot_kv_stride;
    const size_t dst_off = size_t(dst_slot) * slot_kv_stride;
    const size_t src_off = size_t(src_slot) * slot_kv_stride;
    const size_t kv_bytes = slot_kv_stride * sizeof(__half);
    for (int s = 0; s < n_swa; ++s) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_swa_k_cache_ + size_t(s) * swa_layer_stride + dst_off,
            d_swa_k_cache_ + size_t(s) * swa_layer_stride + src_off,
            kv_bytes, cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_swa_v_cache_ + size_t(s) * swa_layer_stride + dst_off,
            d_swa_v_cache_ + size_t(s) * swa_layer_stride + src_off,
            kv_bytes, cudaMemcpyDeviceToDevice, stream_));
    }
}

bool MuseGlimmerEngine::can_fork_prefix_from_slot(int src_slot, int shared_tokens) const {
    if (!initialized_ || fixed_frame_global_ || std::getenv("NEFON_NO_COW_PREFIX") != nullptr) return false;
    if (src_slot < 0 || src_slot >= max_batch_slots_ || shared_tokens < 256 || (shared_tokens & 127) != 0) {
        return false;
    }
    const int src_pos = (src_slot == 0) ? cur_pos_ : slot_pos_[size_t(src_slot)];
    const auto& src_hist = (src_slot == 0) ? history_ids_ : slot_history_[size_t(src_slot)];
    // Require exact uncompressed token-to-KV correspondence for bit-exact CoW sharing.
    if (src_pos < shared_tokens || static_cast<int>(src_hist.size()) != src_pos) return false;
    const int n_shared_pages = shared_tokens >> 7;
    if (static_cast<int>(slot_page_tables_[size_t(src_slot)].size()) < n_shared_pages) return false;
    const int slack = swa_slack();
    const int ck_slack = swa_ckpt_slack();
    if (src_pos <= swa_cap_ || (src_pos - shared_tokens) <= slack) return true;
    if (src_slot == 0) {
        if (swa_ckpt_pos_ >= shared_tokens && (swa_ckpt_pos_ - shared_tokens) <= ck_slack && !swa_ckpt_buf_.empty()) {
            return true;
        }
        for (const auto& ck : swa_ckpts_) {
            if (ck.pos >= shared_tokens && (ck.pos - shared_tokens) <= ck_slack && !ck.buf.empty()) {
                return true;
            }
        }
    } else if (size_t(src_slot) < slot_swa_ckpt_.size()) {
        const auto& ck = slot_swa_ckpt_[size_t(src_slot)];
        if (ck.pos >= shared_tokens && (ck.pos - shared_tokens) <= ck_slack && !ck.buf.empty()) {
            return true;
        }
    }
    return false;
}

bool MuseGlimmerEngine::fork_prefix_from_slot(int dst_slot, int src_slot, int shared_tokens) {
    if (dst_slot < 0 || dst_slot >= max_batch_slots_ || dst_slot == src_slot) return false;
    if (!can_fork_prefix_from_slot(src_slot, shared_tokens)) return false;

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    const int src_pos = (src_slot == 0) ? cur_pos_ : slot_pos_[size_t(src_slot)];
    const auto& src_hist = (src_slot == 0) ? history_ids_ : slot_history_[size_t(src_slot)];
    const int slack = swa_slack();
    const int ck_slack = swa_ckpt_slack();
    const bool live_swa_ok = (src_pos <= swa_cap_ || (src_pos - shared_tokens) <= slack);
    std::vector<uint8_t>* ck_buf = nullptr;
    int ck_pos_used = 0;
    if (!live_swa_ok) {
        if (src_slot == 0) {
            if (swa_ckpt_pos_ >= shared_tokens && (swa_ckpt_pos_ - shared_tokens) <= ck_slack && !swa_ckpt_buf_.empty()) {
                ck_buf = &swa_ckpt_buf_;
                ck_pos_used = swa_ckpt_pos_;
            } else {
                for (int ci = static_cast<int>(swa_ckpts_.size()) - 1; ci >= 0; --ci) {
                    if (swa_ckpts_[size_t(ci)].pos >= shared_tokens &&
                        (swa_ckpts_[size_t(ci)].pos - shared_tokens) <= ck_slack &&
                        !swa_ckpts_[size_t(ci)].buf.empty()) {
                        ck_buf = &swa_ckpts_[size_t(ci)].buf;
                        ck_pos_used = swa_ckpts_[size_t(ci)].pos;
                        break;
                    }
                }
            }
        } else if (size_t(src_slot) < slot_swa_ckpt_.size()) {
            auto& ck = slot_swa_ckpt_[size_t(src_slot)];
            if (ck.pos >= shared_tokens && (ck.pos - shared_tokens) <= ck_slack && !ck.buf.empty()) {
                ck_buf = &ck.buf;
                ck_pos_used = ck.pos;
            }
        }
        if (ck_buf == nullptr) return false;
    }

    reset_slot(dst_slot);
    if (live_swa_ok) {
        swa_slot_copy_d2d(dst_slot, src_slot);
    } else {
        swa_slot_copy_window(dst_slot, ck_pos_used, false, *ck_buf);
    }

    const int n_shared_pages = shared_tokens >> 7;
    const auto& src_pt = slot_page_tables_[size_t(src_slot)];
    auto& dst_pt = slot_page_tables_[size_t(dst_slot)];
    dst_pt.resize(size_t(n_shared_pages));
    for (int p = 0; p < n_shared_pages; ++p) {
        const int32_t pid = src_pt[size_t(p)];
        dst_pt[size_t(p)] = pid;
        if (pid >= 0 && pid < num_global_pages_) {
            ++global_page_refcnt_[size_t(pid)];
        }
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_global_page_table_ + size_t(dst_slot) * size_t(max_pages_per_slot_),
        dst_pt.data(),
        size_t(n_shared_pages) * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    slot_pos_[size_t(dst_slot)] = shared_tokens;
    slot_history_[size_t(dst_slot)].assign(src_hist.begin(), src_hist.begin() + shared_tokens);
    if (size_t(src_slot) < slot_bloom_spill_.size() && size_t(dst_slot) < slot_bloom_spill_.size() &&
        slot_bloom_spill_[size_t(src_slot)].has_evictions()) {
        slot_bloom_spill_[size_t(dst_slot)] = slot_bloom_spill_[size_t(src_slot)];
    }
    if (dst_slot == 0) {
        cur_pos_ = shared_tokens;
        history_ids_ = slot_history_[0];
    }
    std::fprintf(stderr,
        "[MuseGlimmerEngine] CoW forked %d tok (%d shared global pages, swa=%s) slot %d -> slot %d\n",
        shared_tokens, n_shared_pages, live_swa_ok ? "d2d" : "ckpt", src_slot, dst_slot);
    return true;
}

void MuseGlimmerEngine::reset_slot(int slot) {
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::reset_slot: invalid slot");
    }
    slot_pos_[size_t(slot)] = 0;
    if (size_t(slot) < slot_logical_pos_.size()) slot_logical_pos_[size_t(slot)] = 0;
    if (size_t(slot) < slot_swa_pos_.size()) slot_swa_pos_[size_t(slot)] = 0;
    slot_history_[size_t(slot)].clear();
    slot_photon_l02_pos_[size_t(slot)] = 0;
    if (size_t(slot) < slot_photon_compressed_end_.size()) slot_photon_compressed_end_[size_t(slot)] = 0;
    if (size_t(slot) < slot_bloom_spill_.size()) {
        slot_bloom_spill_[size_t(slot)].clear();
    }
    if (size_t(slot) < slot_visual_spans_.size()) {
        slot_visual_spans_[size_t(slot)].clear();
    }
    if (slot < static_cast<int>(slot_has_photon_bias_.size())) {
        slot_has_photon_bias_[size_t(slot)] = 0u;
    }
    if (fixed_frame_global_ && d_ff_gist_mass_) {
        const int wells_per_slot = std::max(1, cfg_.num_global_layers) * cfg_.num_kv_heads * fixed_frame_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(
            d_ff_gist_mass_ + size_t(slot) * size_t(wells_per_slot), wells_per_slot, stream_);
    }
    if (size_t(slot) < slot_swa_ckpt_.size()) {
        slot_swa_ckpt_[size_t(slot)].pos = 0;
        slot_swa_ckpt_[size_t(slot)].raw_pos = 0;
        slot_swa_ckpt_[size_t(slot)].buf.clear();
    }
    auto& pt = slot_page_tables_[size_t(slot)];
    while (!pt.empty()) {
        release_global_page(pt.back());
        pt.pop_back();
    }
    if (slot == 0) {
        cur_pos_ = 0;
        last_prefill_compressed_from_ = -1;
        history_ids_.clear();
        swa_ckpt_pos_ = 0;
        swa_ckpt_raw_pos_ = 0;
        swa_ckpts_.clear();
    }
}

void MuseGlimmerEngine::dma_transfer_strided(
    uint8_t* pool_base, uint8_t* host_buf,
    int n_slices, size_t slice_stride_bytes, size_t slice_offset_bytes,
    size_t elem_bytes, bool to_host)
{
    if (n_slices <= 0 || elem_bytes == 0) return;
    const size_t stage_cap = (d_ffn_gate_ != nullptr)
        ? (size_t(max_chunk_) * size_t(cfg_.intermediate_size) * sizeof(float))
        : 0ULL;
    const size_t cap = std::min(stage_cap, dma_bounce_bytes_);
    if (h_dma_bounce_ != nullptr && cap >= elem_bytes) {
        uint8_t* d_stage = reinterpret_cast<uint8_t*>(d_ffn_gate_);
        const int slices_per_chunk = std::max(1, static_cast<int>(cap / elem_bytes));
        for (int s0 = 0; s0 < n_slices; s0 += slices_per_chunk) {
            const int sc = std::min(slices_per_chunk, n_slices - s0);
            const size_t bytes = size_t(sc) * elem_bytes;
            uint8_t* p_base = pool_base + size_t(s0) * slice_stride_bytes;
            uint8_t* h_ptr = host_buf + size_t(s0) * elem_bytes;
            if (to_host) {
                launch_mg_gather_scatter_strided_bytes(p_base, d_stage, sc, slice_stride_bytes, slice_offset_bytes, elem_bytes, true, stream_);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_dma_bounce_, d_stage, bytes, cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::memcpy(h_ptr, h_dma_bounce_, bytes);
            } else {
                std::memcpy(h_dma_bounce_, h_ptr, bytes);
                HF_CUDA_CHECK(cudaMemcpyAsync(d_stage, h_dma_bounce_, bytes, cudaMemcpyHostToDevice, stream_));
                launch_mg_gather_scatter_strided_bytes(p_base, d_stage, sc, slice_stride_bytes, slice_offset_bytes, elem_bytes, false, stream_);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            }
        }
        return;
    }
    const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    for (int s = 0; s < n_slices; ++s) {
        uint8_t* dev_p = pool_base + size_t(s) * slice_stride_bytes + slice_offset_bytes;
        uint8_t* h_p = host_buf + size_t(s) * elem_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(to_host ? h_p : dev_p, to_host ? dev_p : h_p, elem_bytes, kind, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::dma_transfer_paged(
    uint8_t* pool_base, uint8_t* host_buf,
    const int32_t* d_page_ids, int n_layers, int n_pages,
    size_t layer_stride_bytes, size_t elem_bytes, bool to_host)
{
    if (n_layers <= 0 || n_pages <= 0 || elem_bytes == 0) return;
    const size_t stage_cap = (d_ffn_gate_ != nullptr)
        ? (size_t(max_chunk_) * size_t(cfg_.intermediate_size) * sizeof(float))
        : 0ULL;
    const size_t cap = std::min(stage_cap, dma_bounce_bytes_);
    if (h_dma_bounce_ != nullptr && cap >= elem_bytes) {
        uint8_t* d_stage = reinterpret_cast<uint8_t*>(d_ffn_gate_);
        const size_t per_layer = size_t(n_pages) * elem_bytes;
        if (cap >= per_layer) {
            const int layers_per_chunk = std::max(1, static_cast<int>(cap / per_layer));
            for (int g0 = 0; g0 < n_layers; g0 += layers_per_chunk) {
                const int gc = std::min(layers_per_chunk, n_layers - g0);
                const size_t bytes = size_t(gc) * per_layer;
                uint8_t* p_base = pool_base + size_t(g0) * layer_stride_bytes;
                uint8_t* h_ptr = host_buf + size_t(g0) * per_layer;
                if (to_host) {
                    launch_mg_gather_scatter_pages_bytes(p_base, d_stage, d_page_ids, gc, n_pages, layer_stride_bytes, elem_bytes, true, stream_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_dma_bounce_, d_stage, bytes, cudaMemcpyDeviceToHost, stream_));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::memcpy(h_ptr, h_dma_bounce_, bytes);
                } else {
                    std::memcpy(h_dma_bounce_, h_ptr, bytes);
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_stage, h_dma_bounce_, bytes, cudaMemcpyHostToDevice, stream_));
                    launch_mg_gather_scatter_pages_bytes(p_base, d_stage, d_page_ids, gc, n_pages, layer_stride_bytes, elem_bytes, false, stream_);
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
            }
            return;
        }
        // Single layer exceeds cap: chunk across pages per layer.
        const int pages_per_chunk = std::max(1, static_cast<int>(cap / elem_bytes));
        for (int g = 0; g < n_layers; ++g) {
            uint8_t* p_base = pool_base + size_t(g) * layer_stride_bytes;
            for (int p0 = 0; p0 < n_pages; p0 += pages_per_chunk) {
                const int pc = std::min(pages_per_chunk, n_pages - p0);
                const size_t bytes = size_t(pc) * elem_bytes;
                uint8_t* h_ptr = host_buf + (size_t(g) * size_t(n_pages) + size_t(p0)) * elem_bytes;
                if (to_host) {
                    launch_mg_gather_scatter_pages_bytes(p_base, d_stage, d_page_ids + p0, 1, pc, layer_stride_bytes, elem_bytes, true, stream_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_dma_bounce_, d_stage, bytes, cudaMemcpyDeviceToHost, stream_));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::memcpy(h_ptr, h_dma_bounce_, bytes);
                } else {
                    std::memcpy(h_dma_bounce_, h_ptr, bytes);
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_stage, h_dma_bounce_, bytes, cudaMemcpyHostToDevice, stream_));
                    launch_mg_gather_scatter_pages_bytes(p_base, d_stage, d_page_ids + p0, 1, pc, layer_stride_bytes, elem_bytes, false, stream_);
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
            }
        }
        return;
    }
    // Fallback without pinned bounce buffer: copy page-by-page using host copy of page ids.
    std::vector<int32_t> h_pids(static_cast<size_t>(n_pages));
    HF_CUDA_CHECK(cudaMemcpy(h_pids.data(), d_page_ids, size_t(n_pages) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    size_t off = 0;
    for (int g = 0; g < n_layers; ++g) {
        for (int p = 0; p < n_pages; ++p) {
            uint8_t* dev_p = pool_base + size_t(g) * layer_stride_bytes + size_t(h_pids[size_t(p)]) * elem_bytes;
            uint8_t* h_p = host_buf + off;
            HF_CUDA_CHECK(cudaMemcpyAsync(to_host ? h_p : dev_p, to_host ? dev_p : h_p, elem_bytes, kind, stream_));
            off += elem_bytes;
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::swa_slot_copy(int slot, bool to_host, std::vector<uint8_t>& buf) {
    if (slot < 0 || slot >= max_batch_slots_) return;
    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int KVD = cfg_.kv_dim();
    const size_t slot_kv_stride = size_t(swa_cap_) * size_t(KVD);
    const size_t swa_layer_stride_bytes = size_t(max_batch_slots_) * slot_kv_stride * sizeof(__half);
    const size_t s_off_bytes = size_t(slot) * slot_kv_stride * sizeof(__half);
    const size_t kv_bytes = slot_kv_stride * sizeof(__half);
    const size_t half_bytes = size_t(n_swa) * kv_bytes;
    if (to_host) buf.resize(2ULL * half_bytes);

    dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_k_cache_), buf.data(),
                         n_swa, swa_layer_stride_bytes, s_off_bytes, kv_bytes, to_host);
    dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_v_cache_), buf.data() + half_bytes,
                         n_swa, swa_layer_stride_bytes, s_off_bytes, kv_bytes, to_host);
}

void MuseGlimmerEngine::swa_slot_copy_window(int slot, int pos, bool to_host, std::vector<uint8_t>& buf) {
    if (slot < 0 || slot >= max_batch_slots_) return;
    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int KVD = cfg_.kv_dim();
    const size_t row_bytes = size_t(KVD) * sizeof(__half);
    const size_t slot_kv_bytes = size_t(swa_cap_) * row_bytes;
    const size_t swa_layer_stride_bytes = size_t(max_batch_slots_) * slot_kv_bytes;
    const size_t s_off_bytes = size_t(slot) * slot_kv_bytes;
    const size_t full_bytes = 2ULL * size_t(n_swa) * slot_kv_bytes;

    if (!to_host && buf.size() == full_bytes) {
        swa_slot_copy(slot, false, buf);
        return;
    }

    const int keep_max = swa_ckpt_keep_tokens();
    const int keep = (pos > 0) ? std::min(pos, keep_max) : swa_cap_;
    if (keep >= swa_cap_) {
        swa_slot_copy(slot, to_host, buf);
        return;
    }
    const int start = (pos - keep) % swa_cap_;
    const int len1 = std::min(keep, swa_cap_ - start);
    const int len2 = keep - len1;
    const size_t seg1_bytes = size_t(len1) * row_bytes;
    const size_t seg2_bytes = size_t(len2) * row_bytes;
    const size_t kv_half_bytes = size_t(n_swa) * (seg1_bytes + seg2_bytes);
    if (to_host) {
        buf.resize(2ULL * kv_half_bytes);
    } else if (buf.size() != 2ULL * kv_half_bytes) {
        return;
    }

    const size_t off1 = s_off_bytes + size_t(start) * row_bytes;
    uint8_t* h_k = buf.data();
    uint8_t* h_v = buf.data() + kv_half_bytes;
    dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_k_cache_), h_k,
                         n_swa, swa_layer_stride_bytes, off1, seg1_bytes, to_host);
    dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_v_cache_), h_v,
                         n_swa, swa_layer_stride_bytes, off1, seg1_bytes, to_host);
    if (len2 > 0) {
        const size_t off2 = s_off_bytes;
        dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_k_cache_), h_k + size_t(n_swa) * seg1_bytes,
                             n_swa, swa_layer_stride_bytes, off2, seg2_bytes, to_host);
        dma_transfer_strided(reinterpret_cast<uint8_t*>(d_swa_v_cache_), h_v + size_t(n_swa) * seg1_bytes,
                             n_swa, swa_layer_stride_bytes, off2, seg2_bytes, to_host);
    }
}

int MuseGlimmerEngine::slot_swa_ckpt_raw_pos(int slot) const {
    if (slot == 0) return swa_ckpt_raw_pos_;
    if (slot > 0 && size_t(slot) < slot_swa_ckpt_.size()) return slot_swa_ckpt_[size_t(slot)].raw_pos;
    return 0;
}

void MuseGlimmerEngine::save_slot_prefill_checkpoint(int slot) {
    if (!initialized_ || slot < 0 || slot >= max_batch_slots_) return;
    if (slot == 0) {
        save_prefill_checkpoint();
        return;
    }
    const int pos = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
                        ? static_cast<int>(slot_swa_pos_[size_t(slot)])
                        : slot_pos_[size_t(slot)];
    const int raw_pos = static_cast<int>(slot_history_[size_t(slot)].size());
    auto& ck = slot_swa_ckpt_[size_t(slot)];
    if (pos < 128) {
        ck.pos = 0;
        ck.raw_pos = 0;
        ck.buf.clear();
        return;
    }
    if (ck.pos == pos && ck.raw_pos == raw_pos && !ck.buf.empty()) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    swa_slot_copy_window(slot, pos, true, ck.buf);
    ck.pos = pos;
    ck.raw_pos = raw_pos;
}

void MuseGlimmerEngine::save_prefill_checkpoint() {
    if (!initialized_) return;
    const int pos = (fixed_frame_global_ && !slot_swa_pos_.empty())
                        ? static_cast<int>(slot_swa_pos_[0])
                        : cur_pos_;
    const int raw_pos = static_cast<int>(history_ids_.size());
    if (pos < 128) {
        swa_ckpt_pos_ = 0;
        swa_ckpt_raw_pos_ = 0;
        return;
    }
    if (swa_ckpt_pos_ == pos && swa_ckpt_raw_pos_ == raw_pos && !swa_ckpt_buf_.empty()) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    swa_slot_copy_window(0, pos, true, swa_ckpt_buf_);
    swa_ckpt_pos_ = pos;
    swa_ckpt_raw_pos_ = raw_pos;
    // Also retain up to kMaxSwaCheckpoints distinct checkpoints (>32 tokens apart)
    // so short branch rewinds (e.g. tool-retry / aborted sub-turn) hit SWA ckpt.
    if (!swa_ckpts_.empty() && std::abs(swa_ckpts_.back().pos - pos) <= 32) {
        swa_ckpts_.back().pos = pos;
        swa_ckpts_.back().raw_pos = raw_pos;
        swa_ckpts_.back().buf = swa_ckpt_buf_;
    } else {
        if (static_cast<int>(swa_ckpts_.size()) >= kMaxSwaCheckpoints) {
            swa_ckpts_.erase(swa_ckpts_.begin());
        }
        SwaCheckpoint ck;
        ck.pos = pos;
        ck.raw_pos = raw_pos;
        ck.buf = swa_ckpt_buf_;
        swa_ckpts_.push_back(std::move(ck));
    }
}

bool MuseGlimmerEngine::try_reuse_prefix_slot(int slot, int new_raw_pos) {
    if (slot < 0 || slot >= max_batch_slots_) return false;
    const int cur = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    const int cur_raw = (slot == 0) ? static_cast<int>(history_ids_.size())
                                    : static_cast<int>(slot_history_[size_t(slot)].size());
    if (new_raw_pos < 0 || new_raw_pos > cur_raw) return false;
    const int trim = cur_raw - new_raw_pos;
    const int new_pos = cur - trim;
    if (slot == 0 && last_prefill_compressed_from_ >= 0 && new_raw_pos <= last_prefill_compressed_from_) {
        last_prefill_compressed_from_ = -1;
    }
    if (use_kvarn_global_ && (new_pos & 127) != 0 && (cur >> 7) != (new_pos >> 7)) {
        return false;
    }
    if (new_pos < 0 || new_pos > cur) return false;
    if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size() &&
        ((slot_logical_pos_[size_t(slot)] > cur && new_pos < fixed_frame_cfg_.tail_start()) ||
         (size_t(slot) < slot_photon_compressed_end_.size() && new_raw_pos < slot_photon_compressed_end_[size_t(slot)]))) {
        reset_slot(slot);
        return false;
    }
    const int slack = swa_slack();
    const int ck_slack = swa_ckpt_slack();
    const int cur_swa = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
                            ? static_cast<int>(slot_swa_pos_[size_t(slot)])
                            : cur;
    const int new_swa = cur_swa - trim;
    bool ok = (new_swa == cur_swa || cur_swa <= swa_cap_ || (cur_swa - new_swa) <= slack);
    bool need_swa_restore = false;
    std::vector<uint8_t>* restore_buf = nullptr;
    int restore_pos = 0;
    if (!ok && slot == 0 && swa_ckpt_pos_ > 0 && new_swa <= swa_ckpt_pos_ && (swa_ckpt_pos_ - new_swa) <= ck_slack) {
        ok = true;
        need_swa_restore = true;
        restore_buf = &swa_ckpt_buf_;
        restore_pos = swa_ckpt_pos_;
    }
    if (!ok && slot == 0 && !swa_ckpts_.empty()) {
        for (int ci = static_cast<int>(swa_ckpts_.size()) - 1; ci >= 0; --ci) {
            const auto& ck = swa_ckpts_[size_t(ci)];
            if (ck.pos > 0 && new_swa <= ck.pos && (ck.pos - new_swa) <= ck_slack) {
                ok = true;
                need_swa_restore = true;
                restore_buf = &swa_ckpts_[size_t(ci)].buf;
                restore_pos = ck.pos;
                break;
            }
        }
    }
    if (!ok && slot > 0 && size_t(slot) < slot_swa_ckpt_.size()) {
        const auto& ck = slot_swa_ckpt_[size_t(slot)];
        if (ck.pos > 0 && !ck.buf.empty() && new_swa <= ck.pos && (ck.pos - new_swa) <= ck_slack) {
            ok = true;
            need_swa_restore = true;
            restore_buf = &slot_swa_ckpt_[size_t(slot)].buf;
            restore_pos = ck.pos;
        }
    }
    if (ok) {
        if (need_swa_restore && restore_buf != nullptr) {
            swa_slot_copy_window(slot, restore_pos, false, *restore_buf);
        }
        if (slot == 0) {
            while (!swa_ckpts_.empty() && swa_ckpts_.back().pos > new_swa + ck_slack) {
                swa_ckpts_.pop_back();
            }
        }
        slot_pos_[size_t(slot)] = new_pos;
        if (slot == 0) {
            cur_pos_ = new_pos;
            if (history_ids_.size() > size_t(new_raw_pos)) history_ids_.resize(size_t(new_raw_pos));
        }
        if (slot_history_[size_t(slot)].size() > size_t(new_raw_pos)) {
            slot_history_[size_t(slot)].resize(size_t(new_raw_pos));
        }
        if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
            slot_logical_pos_[size_t(slot)] = new_raw_pos;
            if (size_t(slot) < slot_swa_pos_.size()) {
                slot_swa_pos_[size_t(slot)] = std::max<int64_t>(new_pos, slot_swa_pos_[size_t(slot)] - trim);
            }
            return true;
        }
        const size_t keep_pages = size_t((new_pos + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
        auto& pt = slot_page_tables_[size_t(slot)];
        while (pt.size() > keep_pages) {
            release_global_page(pt.back());
            pt.pop_back();
        }
        // CoW safety: if rewinding into the middle of a shared partial page (non-KVarN),
        // privatize that single tail page so subsequent writes never corrupt sibling slots.
        if (new_pos > 0 && (new_pos & 127) != 0 && !pt.empty()) {
            const int32_t tail_pid = pt.back();
            if (tail_pid >= 0 && tail_pid < num_global_pages_ &&
                global_page_refcnt_[size_t(tail_pid)] > 1 && !free_global_pages_.empty()) {
                const int32_t priv_pid = free_global_pages_.back();
                free_global_pages_.pop_back();
                global_page_refcnt_[size_t(priv_pid)] = 1;
                const int n_glob = std::max(1, cfg_.num_global_layers);
                const int KVD = cfg_.kv_dim();
                const int hkv = cfg_.num_kv_heads;
                const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
                const size_t src_tok_off = size_t(tail_pid) * size_t(MG_KV_PAGE_SIZE);
                const size_t dst_tok_off = size_t(priv_pid) * size_t(MG_KV_PAGE_SIZE);
                for (int g = 0; g < n_glob; ++g) {
                    if (kv_int8_ && !use_kvarn_global_) {
                        const size_t lstr = glob_pool_toks * size_t(KVD);
                        const size_t sstr = glob_pool_toks * size_t(hkv);
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                        const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_k_cache_i8_ + size_t(g) * lstr + dst_tok_off * size_t(KVD),
                            d_global_k_cache_i8_ + size_t(g) * lstr + src_tok_off * size_t(KVD), nb, cudaMemcpyDeviceToDevice, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_v_cache_i8_ + size_t(g) * lstr + dst_tok_off * size_t(KVD),
                            d_global_v_cache_i8_ + size_t(g) * lstr + src_tok_off * size_t(KVD), nb, cudaMemcpyDeviceToDevice, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_k_scale_ + size_t(g) * sstr + dst_tok_off * size_t(hkv),
                            d_global_k_scale_ + size_t(g) * sstr + src_tok_off * size_t(hkv), sb, cudaMemcpyDeviceToDevice, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_v_scale_ + size_t(g) * sstr + dst_tok_off * size_t(hkv),
                            d_global_v_scale_ + size_t(g) * sstr + src_tok_off * size_t(hkv), sb, cudaMemcpyDeviceToDevice, stream_));
                    } else if (!kv_int8_) {
                        const size_t lstr = glob_pool_toks * size_t(KVD);
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_k_cache_ + size_t(g) * lstr + dst_tok_off * size_t(KVD),
                            d_global_k_cache_ + size_t(g) * lstr + src_tok_off * size_t(KVD), nb, cudaMemcpyDeviceToDevice, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_global_v_cache_ + size_t(g) * lstr + dst_tok_off * size_t(KVD),
                            d_global_v_cache_ + size_t(g) * lstr + src_tok_off * size_t(KVD), nb, cudaMemcpyDeviceToDevice, stream_));
                    }
                }
                release_global_page(tail_pid);
                pt.back() = priv_pid;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_) + (pt.size() - 1),
                    &pt.back(), sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            }
        }
        return true;
    }
    if (const char* pd = std::getenv("NEFON_PREFIX_DIFF_LOG"); pd && pd[0] != '\0' && std::atoi(pd) != 0) {
        std::fprintf(stderr,
            "[PrefixReuseFail] slot=%d cur=%d cur_raw=%d new_raw=%d new_pos=%d swa_ckpt=%d swa_ckpt_raw=%d\n",
            slot, cur, cur_raw, new_raw_pos, new_pos, swa_ckpt_pos_, swa_ckpt_raw_pos_);
    }
    reset_slot(slot);
    return false;
}

bool MuseGlimmerEngine::can_reuse_prefix_slot(int slot, int new_raw_pos) const {
    if (slot < 0 || slot >= max_batch_slots_) return false;
    const int cur = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    const int cur_raw = (slot == 0) ? static_cast<int>(history_ids_.size())
                                    : static_cast<int>(slot_history_[size_t(slot)].size());
    if (new_raw_pos < 0 || new_raw_pos > cur_raw) return false;
    const int trim = cur_raw - new_raw_pos;
    const int new_pos = cur - trim;
    if (use_kvarn_global_ && (new_pos & 127) != 0 && (cur >> 7) != (new_pos >> 7)) {
        return false;
    }
    if (new_pos < 0 || new_pos > cur) return false;
    if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size() &&
        ((slot_logical_pos_[size_t(slot)] > cur && new_pos < fixed_frame_cfg_.tail_start()) ||
         (size_t(slot) < slot_photon_compressed_end_.size() && new_raw_pos < slot_photon_compressed_end_[size_t(slot)]))) {
        return false;
    }
    const int slack = swa_slack();
    const int ck_slack = swa_ckpt_slack();
    const int cur_swa = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
                            ? static_cast<int>(slot_swa_pos_[size_t(slot)])
                            : cur;
    const int new_swa = cur_swa - trim;
    if (new_swa == cur_swa || cur_swa <= swa_cap_ || (cur_swa - new_swa) <= slack) return true;
    if (slot == 0) {
        if (swa_ckpt_pos_ > 0 && new_swa <= swa_ckpt_pos_ && (swa_ckpt_pos_ - new_swa) <= ck_slack) return true;
        for (int ci = static_cast<int>(swa_ckpts_.size()) - 1; ci >= 0; --ci) {
            const auto& ck = swa_ckpts_[size_t(ci)];
            if (ck.pos > 0 && new_swa <= ck.pos && (ck.pos - new_swa) <= ck_slack) return true;
        }
    } else if (size_t(slot) < slot_swa_ckpt_.size()) {
        const auto& ck = slot_swa_ckpt_[size_t(slot)];
        if (ck.pos > 0 && !ck.buf.empty() && new_swa <= ck.pos && (ck.pos - new_swa) <= ck_slack) return true;
    }
    return false;
}

bool MuseGlimmerEngine::can_reuse_prefix(int new_raw_pos) const {
    return can_reuse_prefix_slot(0, new_raw_pos);
}

bool MuseGlimmerEngine::try_reuse_prefix(int new_pos) {
    return try_reuse_prefix_slot(0, new_pos);
}

void MuseGlimmerEngine::rebind_compacted_prefix_history(int slot, const int64_t* new_prefix, size_t new_len) {
    if (!initialized_ || !fixed_frame_global_ || slot < 0 || slot >= max_batch_slots_ ||
        (new_len > 0 && new_prefix == nullptr)) {
        return;
    }
    const size_t old_len = (slot == 0) ? history_ids_.size() : slot_history_[size_t(slot)].size();
    const int64_t delta = static_cast<int64_t>(new_len) - static_cast<int64_t>(old_len);
    slot_history_[size_t(slot)].assign(new_prefix, new_prefix + new_len);
    if (slot == 0) {
        history_ids_.assign(new_prefix, new_prefix + new_len);
        if (swa_ckpt_raw_pos_ > 0) {
            swa_ckpt_raw_pos_ = static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(swa_ckpt_raw_pos_) + delta));
        }
        for (auto& ck : swa_ckpts_) {
            if (ck.raw_pos > 0) {
                ck.raw_pos = static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(ck.raw_pos) + delta));
            }
        }
    } else if (size_t(slot) < slot_swa_ckpt_.size() && slot_swa_ckpt_[size_t(slot)].raw_pos > 0) {
        slot_swa_ckpt_[size_t(slot)].raw_pos =
            static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(slot_swa_ckpt_[size_t(slot)].raw_pos) + delta));
    }
    if (size_t(slot) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot)] = static_cast<int64_t>(new_len);
    }
    if (size_t(slot) < slot_photon_compressed_end_.size() && slot_photon_compressed_end_[size_t(slot)] > 0) {
        slot_photon_compressed_end_[size_t(slot)] =
            static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(slot_photon_compressed_end_[size_t(slot)]) + delta));
    }
}

void MuseGlimmerEngine::clear_host_prefix_cache() {
    host_prefix_cache_.clear();
    host_prefix_used_bytes_.store(0, std::memory_order_relaxed);
    host_prefix_count_.store(0, std::memory_order_relaxed);
    disk_spill_used_bytes_.store(0, std::memory_order_relaxed);
    disk_spill_count_.store(0, std::memory_order_relaxed);
}

void MuseGlimmerEngine::update_host_prefix_metrics() {
    size_t ram_bytes = 0;
    size_t disk_bytes = 0;
    size_t disk_cnt = 0;
    for (const auto& e : host_prefix_cache_) {
        if (!e.on_disk_only) ram_bytes += e.approx_bytes();
        if (!e.disk_path.empty()) {
            disk_bytes += static_cast<size_t>(e.disk_bytes);
            ++disk_cnt;
        }
    }
    host_prefix_used_bytes_.store(ram_bytes, std::memory_order_relaxed);
    host_prefix_count_.store(host_prefix_cache_.size(), std::memory_order_relaxed);
    disk_spill_used_bytes_.store(disk_bytes, std::memory_order_relaxed);
    disk_spill_count_.store(disk_cnt, std::memory_order_relaxed);
}

void MuseGlimmerEngine::unlink_snapshot_disk_file(HostPrefixSnapshot& snap) {
    if (snap.disk_path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(snap.disk_path, ec);
    snap.disk_path.clear();
    snap.disk_bytes = 0;
}

void MuseGlimmerEngine::enforce_disk_spill_budget(size_t incoming_bytes, uint64_t protect_snap_id) {
    if (disk_spill_budget_bytes_ == 0) return;
    auto current_disk_bytes = [&]() -> size_t {
        size_t sum = 0;
        for (const auto& e : host_prefix_cache_) {
            if (!e.disk_path.empty()) sum += static_cast<size_t>(e.disk_bytes);
        }
        return sum;
    };
    size_t used_disk = current_disk_bytes();
    while (used_disk + incoming_bytes > disk_spill_budget_bytes_) {
        std::vector<hf::HostPrefixMeta> metas;
        std::vector<size_t> idxs;
        for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
            const auto& e = host_prefix_cache_[i];
            if (e.disk_path.empty()) continue;
            if (protect_snap_id != 0 && e.id == protect_snap_id) continue;
            metas.push_back(hf::HostPrefixMeta{e.id, e.last_use_seq, e.cur_pos, static_cast<size_t>(e.disk_bytes)});
            idxs.push_back(i);
        }
        const size_t victim_sub = hf::select_host_prefix_eviction_victim(metas);
        if (victim_sub == static_cast<size_t>(-1)) break;
        const size_t victim = idxs[victim_sub];
        used_disk -= static_cast<size_t>(host_prefix_cache_[victim].disk_bytes);
        unlink_snapshot_disk_file(host_prefix_cache_[victim]);
        if (host_prefix_cache_[victim].on_disk_only) {
            host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(victim));
        }
    }
}

void MuseGlimmerEngine::stop_disk_spill_worker() {
    {
        std::lock_guard<std::mutex> lk(disk_spill_mu_);
        disk_spill_stop_ = true;
    }
    disk_spill_cv_.notify_all();
    if (disk_spill_thread_.joinable()) {
        disk_spill_thread_.join();
    }
    drain_disk_spill_completions();
    std::lock_guard<std::mutex> lk(disk_spill_mu_);
    disk_spill_stop_ = false;
}

void MuseGlimmerEngine::disk_spill_worker_loop() {
    for (;;) {
        DiskSpillWriteJob job;
        {
            std::unique_lock<std::mutex> lk(disk_spill_mu_);
            disk_spill_cv_.wait(lk, [&]() {
                return disk_spill_stop_ || !disk_spill_queue_.empty();
            });
            if (disk_spill_queue_.empty()) {
                if (disk_spill_stop_) break;
                continue;
            }
            job = std::move(disk_spill_queue_.front());
            disk_spill_queue_.pop_front();
            ++disk_spill_inflight_;
        }
        DiskSpillWriteResult res;
        res.snap_id = job.snap_id;
        res.ok = (job.payload != nullptr) &&
                 write_disk_spill_snapshot(job.dir, job.cfg, *job.payload, job.snap_id,
                                           res.path, res.bytes, job.compress_swa_i8, /*omit_ckpts=*/true);
        {
            std::lock_guard<std::mutex> lk(disk_spill_mu_);
            disk_spill_done_.push_back(std::move(res));
            if (disk_spill_inflight_ > 0) --disk_spill_inflight_;
        }
        disk_spill_cv_.notify_all();
    }
}

void MuseGlimmerEngine::drain_disk_spill_completions() {
    std::vector<DiskSpillWriteResult> done;
    {
        std::lock_guard<std::mutex> lk(disk_spill_mu_);
        if (disk_spill_done_.empty()) return;
        done.swap(disk_spill_done_);
    }
    bool changed = false;
    for (auto& r : done) {
        bool matched = false;
        for (auto& e : host_prefix_cache_) {
            if (e.id == r.snap_id) {
                matched = true;
                e.disk_pending = false;
                if (r.ok) {
                    if (!e.disk_path.empty() && e.disk_path != r.path) {
                        unlink_snapshot_disk_file(e);
                    }
                    e.disk_path = std::move(r.path);
                    e.disk_bytes = r.bytes;
                    changed = true;
                }
                break;
            }
        }
        if (!matched && r.ok && !r.path.empty()) {
            std::error_code ec;
            std::filesystem::remove(r.path, ec);
        }
    }
    if (changed) {
        enforce_disk_spill_budget(0, 0);
        update_host_prefix_metrics();
    }
}

void MuseGlimmerEngine::flush_disk_spill_writer() {
    if (disk_spill_thread_.joinable()) {
        std::unique_lock<std::mutex> lk(disk_spill_mu_);
        disk_spill_cv_.wait(lk, [&]() {
            return disk_spill_queue_.empty() && disk_spill_inflight_ == 0;
        });
    }
    drain_disk_spill_completions();
}

bool MuseGlimmerEngine::persist_snapshot_to_disk(HostPrefixSnapshot& snap, uint64_t protect_snap_id, bool sync_write) {
    if (disk_spill_dir_.empty() || disk_spill_budget_bytes_ == 0 || snap.on_disk_only || !snap.payload || snap.cur_pos <= 0) {
        return false;
    }
    if (!snap.disk_path.empty() || snap.disk_pending) return true;

    const uint64_t est_bytes = disk_spill_estimate_file_bytes(*snap.payload, disk_spill_swa_i8_, /*omit_ckpts=*/true);
    if (est_bytes > disk_spill_budget_bytes_) return false;
    enforce_disk_spill_budget(static_cast<size_t>(est_bytes), protect_snap_id);

    if (disk_spill_async_ && !sync_write && disk_spill_thread_.joinable()) {
        // Bound in-flight queue to 4 jobs to avoid unbounded host RAM spikes under rapid switches.
        {
            std::unique_lock<std::mutex> lk(disk_spill_mu_);
            if (disk_spill_queue_.size() >= 4) {
                disk_spill_cv_.wait(lk, [&]() { return disk_spill_queue_.size() < 4 || disk_spill_stop_; });
            }
            if (!disk_spill_stop_) {
                DiskSpillWriteJob job;
                job.snap_id = snap.id;
                job.dir = disk_spill_dir_;
                job.cfg = disk_spill_cfg_;
                job.payload = snap.payload; // Zero-copy shared_ptr refcount bump!
                job.compress_swa_i8 = disk_spill_swa_i8_;
                disk_spill_queue_.push_back(std::move(job));
                snap.disk_pending = true;
            }
        }
        disk_spill_cv_.notify_one();
        return snap.disk_pending;
    }

    std::string out_path;
    uint64_t out_bytes = 0;
    if (!write_disk_spill_snapshot(disk_spill_dir_, disk_spill_cfg_, *snap.payload, snap.id,
                                   out_path, out_bytes, disk_spill_swa_i8_, /*omit_ckpts=*/true)) {
        return false;
    }
    snap.disk_path = std::move(out_path);
    snap.disk_bytes = out_bytes;
    return true;
}

void MuseGlimmerEngine::init_disk_spill(const std::string& model_path, const MuseGlimmerInitOptions& opt) {
    stop_disk_spill_worker();
    disk_spill_dir_.clear();
    disk_spill_budget_bytes_ = 0;
    disk_spill_used_bytes_.store(0, std::memory_order_relaxed);
    disk_spill_count_.store(0, std::memory_order_relaxed);
    if (std::getenv("NEFON_NO_MUSE_DISK_SPILL") != nullptr) return;
    if (opt.prefix_spill_dir.empty() || opt.prefix_spill_bytes == 0) return;

    disk_spill_min_tokens_ = 4096;
    if (const char* mt = std::getenv("NEFON_MUSE_DISK_SPILL_MIN_TOKS"); mt && mt[0] != '\0') {
        disk_spill_min_tokens_ = std::max(512, std::atoi(mt));
    }
    disk_spill_swa_i8_ = (std::getenv("NEFON_NO_MUSE_DISK_SWA_I8") == nullptr);
    disk_spill_async_  = (std::getenv("NEFON_NO_MUSE_DISK_ASYNC") == nullptr);
    disk_spill_dir_ = opt.prefix_spill_dir;
    disk_spill_budget_bytes_ = opt.prefix_spill_bytes;
    disk_spill_cfg_.model_fp = compute_disk_spill_model_fp(model_path, cfg_);
    disk_spill_cfg_.kv_mode = use_kvarn_global_ ? (2 + static_cast<int32_t>(kvarn_mode_)) : (kv_int8_ ? 1 : 0);
    disk_spill_cfg_.n_swa = std::max(1, cfg_.num_swa_layers);
    disk_spill_cfg_.n_glob = std::max(1, cfg_.num_global_layers);
    disk_spill_cfg_.hkv = cfg_.num_kv_heads;
    disk_spill_cfg_.hd = cfg_.head_dim;
    disk_spill_cfg_.swa_cap = swa_cap_;
    disk_spill_cfg_.kvarn_tile_bytes = use_kvarn_global_ ? static_cast<int32_t>(kvarn_layout_.tile_bytes) : 0;

    std::vector<DiskSpillIndexEntry> entries;
    scan_disk_spill_dir(disk_spill_dir_, disk_spill_cfg_, entries);
    for (auto& e : entries) {
        if (e.hdr.cur_pos > max_seq_len_) continue;
        HostPrefixSnapshot snap;
        snap.id = host_prefix_next_id_++;
        snap.last_use_seq = ++host_prefix_use_seq_;
        snap.cur_pos = e.hdr.cur_pos;
        snap.last_prefill_compressed_from = e.hdr.last_prefill_compressed_from;
        snap.swa_ckpt_pos = e.hdr.swa_ckpt_pos;
        snap.swa_ckpt_raw_pos = e.hdr.swa_ckpt_raw_pos;
        snap.n_pages = e.hdr.n_pages;
        snap.df2_pos = e.hdr.df2_pos;
        snap.df2_ckpt_pos = e.hdr.df2_ckpt_pos;
        snap.on_disk_only = true;
        snap.disk_path = std::move(e.path);
        snap.disk_bytes = e.file_bytes;
        snap.history_ids = std::move(e.history_ids);
        host_prefix_cache_.push_back(std::move(snap));
    }
    enforce_disk_spill_budget(0, 0);
    update_host_prefix_metrics();
    if (disk_spill_async_) {
        disk_spill_stop_ = false;
        disk_spill_thread_ = std::thread(&MuseGlimmerEngine::disk_spill_worker_loop, this);
    }
    std::fprintf(stderr,
        "[MuseGlimmerEngine] L3 disk prefix spill ready (dir=%s, budget=%.2f GiB, min_tok=%d, swa_i8=%d, async=%d, recovered=%zu sessions, %.1f MiB)\n",
        disk_spill_dir_.c_str(),
        double(disk_spill_budget_bytes_) / (1024.0 * 1024.0 * 1024.0),
        disk_spill_min_tokens_, int(disk_spill_swa_i8_), int(disk_spill_async_),
        disk_spill_count_.load(std::memory_order_relaxed),
        double(disk_spill_used_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
}

int MuseGlimmerEngine::flush_active_slots_to_disk_spill(
    const std::function<bool(int slot, std::vector<uint8_t>& df2_kv, int& df2_pos,
                             std::vector<uint8_t>& df2_ckpt_kv, int& df2_ckpt_pos)>& export_df2)
{
    if (!initialized_ || disk_spill_budget_bytes_ == 0 || disk_spill_dir_.empty()) return 0;
    int flushed = 0;
    for (int s = 0; s < max_batch_slots_; ++s) {
        const int cpos = (s == 0) ? cur_pos_ : slot_pos_[size_t(s)];
        if (cpos < disk_spill_min_tokens_) continue;
        std::vector<uint8_t> df2_kv, df2_ckpt_kv;
        int df2_pos = 0, df2_ckpt_pos = 0;
        if (export_df2) {
            (void)export_df2(s, df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos);
        }
        if (stash_slot_prefix(s,
                              df2_kv.empty() ? nullptr : &df2_kv, df2_pos,
                              df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos,
                              0)) {
            ++flushed;
        }
    }
    flush_disk_spill_writer();
    if (flushed > 0) {
        std::fprintf(stderr,
            "[MuseGlimmerEngine] Flushed %d active slot(s) to L3 disk spill (%zu total files, %.1f/%.1f MiB)\n",
            flushed,
            disk_spill_count_.load(std::memory_order_relaxed),
            double(disk_spill_used_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
            double(disk_spill_budget_bytes_) / (1024.0 * 1024.0));
    }
    return flushed;
}

bool MuseGlimmerEngine::stash_slot_prefix(
    int slot,
    const std::vector<uint8_t>* df2_kv, int df2_pos,
    const std::vector<uint8_t>* df2_ckpt_kv, int df2_ckpt_pos,
    uint64_t protect_snap_id)
{
    if (!initialized_ || (host_prefix_budget_bytes_ == 0 && disk_spill_budget_bytes_ == 0) ||
        slot < 0 || slot >= max_batch_slots_) {
        return false;
    }
    if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size() &&
        slot_logical_pos_[size_t(slot)] > slot_pos_[size_t(slot)]) {
        // Compacted fixed-frame gist weights live on GPU per slot (52.2 MiB/slot) and are not serialized to host snapshots.
        return false;
    }
    drain_disk_spill_completions();
    const int cpos = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    const auto& hist_ref = (slot == 0) ? history_ids_ : slot_history_[size_t(slot)];
    if (cpos < 512 || hist_ref.empty()) {
        return false;
    }
    if (host_prefix_budget_bytes_ == 0 && cpos < disk_spill_min_tokens_) {
        return false;
    }
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const int KVD = cfg_.kv_dim();
    const int hkv = cfg_.num_kv_heads;
    const auto& pt_ref = slot_page_tables_[size_t(slot)];
    const int needed_pages = (cpos + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
    const int n_pages = std::min(static_cast<int>(pt_ref.size()), needed_pages);
    const int tail_toks = use_kvarn_global_ ? (cpos & 127) : 0;
    const size_t swa_bytes = size_t(n_swa) * 2ULL * size_t(swa_cap_) * size_t(KVD) * sizeof(__half);
    const size_t swa_keep_bytes = size_t(n_swa) * 2ULL * size_t(std::min(cpos, swa_ckpt_keep_tokens())) * size_t(KVD) * sizeof(__half);
    const int ck_pos = (slot == 0) ? swa_ckpt_pos_
        : ((size_t(slot) < slot_swa_ckpt_.size()) ? slot_swa_ckpt_[size_t(slot)].pos : 0);
    const int ck_raw = (slot == 0) ? swa_ckpt_raw_pos_
        : ((size_t(slot) < slot_swa_ckpt_.size()) ? slot_swa_ckpt_[size_t(slot)].raw_pos : 0);
    const std::vector<uint8_t>* ck_buf = (slot == 0) ? &swa_ckpt_buf_
        : ((size_t(slot) < slot_swa_ckpt_.size()) ? &slot_swa_ckpt_[size_t(slot)].buf : nullptr);
    const size_t ck_keep_bytes = (ck_pos > 0)
        ? (size_t(n_swa) * 2ULL * size_t(std::min(ck_pos, swa_ckpt_keep_tokens())) * size_t(KVD) * sizeof(__half))
        : 0ULL;
    const bool keep_ckpt = (ck_pos > 0 && ck_buf != nullptr && !ck_buf->empty() &&
                            (ck_buf->size() == ck_keep_bytes || ck_buf->size() == swa_bytes) &&
                            (cpos - ck_pos) > swa_slack());
    size_t glob_bytes = 0;
    size_t tail_bytes = 0;
    size_t pkey_bytes = 0;
    size_t pval_bytes = 0;
    if (use_kvarn_global_) {
        const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
        glob_bytes = size_t(n_glob) * size_t(n_pages) * tile_stride;
        if (tail_toks > 0) tail_bytes = size_t(n_glob) * 2ULL * size_t(tail_toks) * size_t(KVD) * sizeof(__half);
        if (d_global_kvarn_page_keys_ != nullptr && n_pages > 0) {
            pkey_bytes = size_t(n_glob) * size_t(n_pages) * size_t(KVD) * sizeof(__half);
        }
        if (d_global_kvarn_page_vals_ != nullptr && n_pages > 0) {
            pval_bytes = size_t(n_glob) * size_t(n_pages) * size_t(KVD) * sizeof(__half);
        }
    } else if (kv_int8_) {
        const size_t per_page = 2ULL * size_t(MG_KV_PAGE_SIZE) * (size_t(KVD) + size_t(hkv) * sizeof(float));
        glob_bytes = size_t(n_glob) * size_t(n_pages) * per_page;
    } else {
        const size_t per_page = 2ULL * size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
        glob_bytes = size_t(n_glob) * size_t(n_pages) * per_page;
    }
    const size_t est_bytes =
        hist_ref.size() * sizeof(int64_t) +
        swa_keep_bytes + (keep_ckpt ? ck_buf->size() : 0ULL) +
        glob_bytes + tail_bytes + pkey_bytes + pval_bytes +
        (df2_kv ? df2_kv->size() : 0ULL) +
        (df2_ckpt_kv ? df2_ckpt_kv->size() : 0ULL);
    const size_t max_budget = std::max(host_prefix_budget_bytes_,
                                       (cpos >= disk_spill_min_tokens_) ? disk_spill_budget_bytes_ : size_t(0));
    if (est_bytes > max_budget) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    HostPrefixSnapshot snap;
    snap.id = host_prefix_next_id_++;
    snap.last_use_seq = ++host_prefix_use_seq_;
    snap.cur_pos = cpos;
    snap.last_prefill_compressed_from = (slot == 0) ? last_prefill_compressed_from_ : -1;
    snap.n_pages = n_pages;
    snap.history_ids = hist_ref;
    if (size_t(slot) < slot_bloom_spill_.size()) {
        snap.bloom_spill = slot_bloom_spill_[size_t(slot)];
    }
    auto p = std::make_shared<DiskSpillPayload>();
    p->cur_pos = snap.cur_pos;
    p->last_prefill_compressed_from = snap.last_prefill_compressed_from;
    p->n_pages = n_pages;
    p->last_use_seq = snap.last_use_seq;
    p->history_ids = hist_ref;
    if (keep_ckpt) {
        snap.swa_ckpt_pos = ck_pos;
        snap.swa_ckpt_raw_pos = ck_raw;
        p->swa_ckpt_pos = ck_pos;
        p->swa_ckpt_raw_pos = ck_raw;
        p->swa_ckpt_kv = *ck_buf;
    }

    // Copy compact live SWA window + Global KV pages/tail/page_keys via GPU-packed pinned DMA.
    swa_slot_copy_window(slot, cpos, true, p->swa_kv);
    if (glob_bytes > 0) p->global_kv.resize(glob_bytes);
    if (tail_bytes > 0) p->global_tail.resize(tail_bytes);
    if (pkey_bytes > 0) p->page_keys.resize(pkey_bytes);
    if (pval_bytes > 0) p->page_vals.resize(pval_bytes);

    if (n_pages > 0 || tail_toks > 0) {
        const int32_t* d_pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t tail_slot_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
        const size_t tail_layer_stride_bytes = size_t(max_batch_slots_) * tail_slot_stride * sizeof(__half);
        const size_t tail_s_off_bytes = size_t(slot) * tail_slot_stride * sizeof(__half);
        if (use_kvarn_global_) {
            if (n_pages > 0) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                dma_transfer_paged(d_global_kvarn_tiles_, p->global_kv.data(), d_pt,
                                   n_glob, n_pages, layer_tile_stride, tile_stride, true);
                if (d_global_kvarn_page_keys_ != nullptr) {
                    const size_t pk_stride = size_t(KVD) * sizeof(__half);
                    const size_t pk_layer_stride = size_t(num_global_pages_) * pk_stride;
                    dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_kvarn_page_keys_), p->page_keys.data(), d_pt,
                                       n_glob, n_pages, pk_layer_stride, pk_stride, true);
                }
                if (d_global_kvarn_page_vals_ != nullptr && !p->page_vals.empty()) {
                    const size_t pk_stride = size_t(KVD) * sizeof(__half);
                    const size_t pk_layer_stride = size_t(num_global_pages_) * pk_stride;
                    dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_kvarn_page_vals_), p->page_vals.data(), d_pt,
                                       n_glob, n_pages, pk_layer_stride, pk_stride, true);
                }
            }
            if (tail_toks > 0) {
                const size_t tb = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                const size_t half_tb = size_t(n_glob) * tb;
                dma_transfer_strided(reinterpret_cast<uint8_t*>(d_global_kvarn_tail_k_), p->global_tail.data(),
                                     n_glob, tail_layer_stride_bytes, tail_s_off_bytes, tb, true);
                dma_transfer_strided(reinterpret_cast<uint8_t*>(d_global_kvarn_tail_v_), p->global_tail.data() + half_tb,
                                     n_glob, tail_layer_stride_bytes, tail_s_off_bytes, tb, true);
            }
        } else if (n_pages > 0) {
            if (kv_int8_) {
                const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                const size_t k_layer_bytes = glob_pool_toks * size_t(KVD);
                const size_t s_layer_bytes = glob_pool_toks * size_t(hkv) * sizeof(float);
                const size_t k_tot = size_t(n_glob) * size_t(n_pages) * nb;
                const size_t s_tot = size_t(n_glob) * size_t(n_pages) * sb;
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_cache_i8_), p->global_kv.data(), d_pt, n_glob, n_pages, k_layer_bytes, nb, true);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_cache_i8_), p->global_kv.data() + k_tot, d_pt, n_glob, n_pages, k_layer_bytes, nb, true);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_scale_), p->global_kv.data() + 2 * k_tot, d_pt, n_glob, n_pages, s_layer_bytes, sb, true);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_scale_), p->global_kv.data() + 2 * k_tot + s_tot, d_pt, n_glob, n_pages, s_layer_bytes, sb, true);
            } else {
                const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                const size_t k_layer_bytes = glob_pool_toks * size_t(KVD) * sizeof(__half);
                const size_t k_tot = size_t(n_glob) * size_t(n_pages) * nb;
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_cache_), p->global_kv.data(), d_pt, n_glob, n_pages, k_layer_bytes, nb, true);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_cache_), p->global_kv.data() + k_tot, d_pt, n_glob, n_pages, k_layer_bytes, nb, true);
            }
        }
    }

    if (df2_kv != nullptr && !df2_kv->empty() && df2_pos > 0) {
        snap.df2_pos = df2_pos;
        p->df2_pos = df2_pos;
        p->df2_kv = *df2_kv;
    }
    if (df2_ckpt_kv != nullptr && !df2_ckpt_kv->empty() && df2_ckpt_pos > 0) {
        snap.df2_ckpt_pos = df2_ckpt_pos;
        p->df2_ckpt_pos = df2_ckpt_pos;
        p->df2_ckpt_kv = *df2_ckpt_kv;
    }
    snap.payload = std::move(p);

    // Deduplicate against an older snapshot of the same conversation thread (never replace protect_snap_id).
    size_t protected_bytes = 0;
    std::vector<const std::vector<int64_t>*> existing_hists;
    std::vector<size_t> hist_to_cache_idx;
    existing_hists.reserve(host_prefix_cache_.size());
    hist_to_cache_idx.reserve(host_prefix_cache_.size());
    for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
        if (protect_snap_id != 0 && host_prefix_cache_[i].id == protect_snap_id) {
            if (!host_prefix_cache_[i].on_disk_only) {
                protected_bytes = host_prefix_cache_[i].approx_bytes();
            }
            continue;
        }
        existing_hists.push_back(&host_prefix_cache_[i].history_ids);
        hist_to_cache_idx.push_back(i);
    }
    const size_t dup_sub = hf::find_superseded_host_prefix(existing_hists, snap.history_ids, 512);
    if (dup_sub != static_cast<size_t>(-1)) {
        const size_t dup_idx = hist_to_cache_idx[dup_sub];
        auto& dup = host_prefix_cache_[dup_idx];
        if (!dup.disk_path.empty() &&
            dup.cur_pos == snap.cur_pos &&
            dup.history_ids == snap.history_ids &&
            dup.df2_pos == snap.df2_pos &&
            dup.swa_ckpt_pos == snap.swa_ckpt_pos) {
            snap.disk_path = std::move(dup.disk_path);
            snap.disk_bytes = dup.disk_bytes;
            dup.disk_path.clear();
            dup.disk_bytes = 0;
        } else {
            unlink_snapshot_disk_file(dup);
        }
        host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(dup_idx));
    }

    // Allow transient headroom for protect_snap_id because the caller is about to pop it via restore_host_prefix().
    const size_t effective_budget = host_prefix_budget_bytes_ + protected_bytes;
    const size_t new_bytes = snap.approx_bytes();
    auto calc_ram_used = [&]() -> size_t {
        size_t s = 0;
        for (const auto& e : host_prefix_cache_) {
            if (!e.on_disk_only) s += e.approx_bytes();
        }
        return s;
    };
    size_t used_now = calc_ram_used();
    while (host_prefix_budget_bytes_ > 0 && !host_prefix_cache_.empty() && used_now + new_bytes > effective_budget) {
        std::vector<hf::HostPrefixMeta> metas;
        std::vector<size_t> meta_to_cache_idx;
        metas.reserve(host_prefix_cache_.size());
        meta_to_cache_idx.reserve(host_prefix_cache_.size());
        for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
            const auto& e = host_prefix_cache_[i];
            if (e.on_disk_only) continue;
            if (protect_snap_id != 0 && e.id == protect_snap_id) continue;
            metas.push_back(hf::HostPrefixMeta{e.id, e.last_use_seq, e.cur_pos, e.approx_bytes()});
            meta_to_cache_idx.push_back(i);
        }
        const size_t victim_sub = hf::select_host_prefix_eviction_victim(metas);
        if (victim_sub == static_cast<size_t>(-1)) break;
        const size_t victim = meta_to_cache_idx[victim_sub];
        used_now -= host_prefix_cache_[victim].approx_bytes();
        if (host_prefix_cache_[victim].disk_pending) {
            flush_disk_spill_writer();
        }
        if (disk_spill_budget_bytes_ > 0 &&
            host_prefix_cache_[victim].cur_pos >= disk_spill_min_tokens_ &&
            host_prefix_cache_[victim].disk_path.empty()) {
            (void)persist_snapshot_to_disk(host_prefix_cache_[victim], protect_snap_id, /*sync_write=*/true);
        }
        if (!host_prefix_cache_[victim].disk_path.empty()) {
            host_prefix_cache_[victim].drop_ram_payload();
        } else {
            host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(victim));
        }
    }
    if (host_prefix_budget_bytes_ == 0 || used_now + new_bytes > effective_budget) {
        if (disk_spill_budget_bytes_ > 0 && snap.cur_pos >= disk_spill_min_tokens_ && snap.disk_path.empty()) {
            (void)persist_snapshot_to_disk(snap, protect_snap_id, /*sync_write=*/true);
        }
        if (!snap.disk_path.empty()) {
            snap.drop_ram_payload();
            host_prefix_cache_.push_back(std::move(snap));
            update_host_prefix_metrics();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                "[MuseGlimmerEngine] Spilled prefix snapshot #%llu to L3 disk only (%d tok, %.1f MiB in %.1f ms; disk=%zu files, %.1f/%.1f MiB)\n",
                static_cast<unsigned long long>(host_prefix_cache_.back().id), cpos,
                double(host_prefix_cache_.back().disk_bytes) / (1024.0 * 1024.0), ms,
                disk_spill_count_.load(std::memory_order_relaxed),
                double(disk_spill_used_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                double(disk_spill_budget_bytes_) / (1024.0 * 1024.0));
            return true;
        }
        update_host_prefix_metrics();
        return false;
    }

    host_prefix_cache_.push_back(std::move(snap));
    auto& stored = host_prefix_cache_.back();
    if (disk_spill_budget_bytes_ > 0 && stored.cur_pos >= disk_spill_min_tokens_ &&
        stored.disk_path.empty() && !stored.disk_pending) {
        (void)persist_snapshot_to_disk(stored, protect_snap_id, /*sync_write=*/false);
    }
    const bool has_disk_bg = stored.disk_pending || !stored.disk_path.empty();
    update_host_prefix_metrics();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[MuseGlimmerEngine] Stashed host prefix snapshot #%llu (%d tok, %zu raw, %.1f MiB in %.1f ms%s; cache=%zu entries, %.1f/%.1f MiB RAM, %.1f/%.1f MiB disk)\n",
        static_cast<unsigned long long>(stored.id), cpos,
        stored.history_ids.size(),
        double(new_bytes) / (1024.0 * 1024.0), ms,
        has_disk_bg ? "+disk(async)" : "",
        host_prefix_cache_.size(),
        double(host_prefix_used_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
        double(host_prefix_budget_bytes_) / (1024.0 * 1024.0),
        double(disk_spill_used_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
        double(disk_spill_budget_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool MuseGlimmerEngine::find_best_host_prefix(
    const std::vector<int64_t>& prompt_ids, size_t min_lcp,
    uint64_t& out_snap_id, size_t& out_raw_lcp) const
{
    out_snap_id = 0;
    out_raw_lcp = 0;
    if (!initialized_ || host_prefix_cache_.empty() || prompt_ids.size() <= 1) {
        return false;
    }
    const size_t max_allowed = prompt_ids.size() - 1;
    size_t best_lcp = 0;
    uint64_t best_id = 0;
    bool best_in_ram = false;
    for (const auto& e : host_prefix_cache_) {
        size_t lcp = hf::compute_token_lcp(e.history_ids, prompt_ids);
        if (lcp > max_allowed) lcp = max_allowed;
        const bool in_ram = !e.on_disk_only;
        if (lcp >= min_lcp && (lcp > best_lcp || (lcp == best_lcp && in_ram && !best_in_ram))) {
            best_lcp = lcp;
            best_id = e.id;
            best_in_ram = in_ram;
        }
    }
    if (best_id == 0) return false;
    out_snap_id = best_id;
    out_raw_lcp = best_lcp;
    return true;
}

bool MuseGlimmerEngine::restore_host_prefix_to_slot(
    int slot, uint64_t snap_id,
    std::vector<uint8_t>* out_df2_kv, int* out_df2_pos,
    std::vector<uint8_t>* out_df2_ckpt_kv, int* out_df2_ckpt_pos)
{
    if (!initialized_ || snap_id == 0 || slot < 0 || slot >= max_batch_slots_) return false;
    drain_disk_spill_completions();
    size_t idx = static_cast<size_t>(-1);
    for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
        if (host_prefix_cache_[i].id == snap_id) {
            idx = i;
            break;
        }
    }
    if (idx == static_cast<size_t>(-1)) return false;

    const auto& peek = host_prefix_cache_[idx];
    if (peek.cur_pos < 0 || peek.cur_pos > max_seq_len_) return false;
    const int needed_pages = (peek.cur_pos + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
    const int cur_slot_pages = static_cast<int>(slot_page_tables_[size_t(slot)].size());
    if (static_cast<int>(free_global_pages_.size()) + cur_slot_pages < needed_pages) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (host_prefix_cache_[idx].on_disk_only && host_prefix_cache_[idx].disk_pending) {
        flush_disk_spill_writer();
        idx = static_cast<size_t>(-1);
        for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
            if (host_prefix_cache_[i].id == snap_id) { idx = i; break; }
        }
        if (idx == static_cast<size_t>(-1)) return false;
    }
    const bool from_disk = host_prefix_cache_[idx].on_disk_only;
    hf::WholeSymbolBloom restored_bloom = host_prefix_cache_[idx].bloom_spill;
    uint64_t restored_id = host_prefix_cache_[idx].id;
    std::shared_ptr<DiskSpillPayload> p;
    if (from_disk) {
        p = std::make_shared<DiskSpillPayload>();
        if (!read_disk_spill_payload(host_prefix_cache_[idx].disk_path, disk_spill_cfg_, *p)) {
            unlink_snapshot_disk_file(host_prefix_cache_[idx]);
            host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(idx));
            update_host_prefix_metrics();
            return false;
        }
        host_prefix_cache_[idx].last_use_seq = ++host_prefix_use_seq_;
    } else if (!host_prefix_cache_[idx].disk_path.empty() || host_prefix_cache_[idx].disk_pending) {
        // Move shared_ptr out zero-copy while retaining the lightweight disk-backed fallback stub.
        auto& entry = host_prefix_cache_[idx];
        p = std::move(entry.payload);
        entry.drop_ram_payload();
        entry.last_use_seq = ++host_prefix_use_seq_;
    } else {
        p = std::move(host_prefix_cache_[idx].payload);
        host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(idx));
    }
    update_host_prefix_metrics();
    if (!p) return false;
    const bool unique_owner = (p.use_count() == 1);

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    reset_slot(slot);
    ensure_slot_pages(slot, p->cur_pos);
    auto& pt_ref = slot_page_tables_[size_t(slot)];
    if (static_cast<int>(pt_ref.size()) < p->n_pages) {
        reset_slot(slot);
        return false;
    }

    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const int KVD = cfg_.kv_dim();
    const int hkv = cfg_.num_kv_heads;
    const int tail_toks = use_kvarn_global_ ? (p->cur_pos & 127) : 0;

    swa_slot_copy_window(slot, p->cur_pos, false, p->swa_kv);

    if (p->n_pages > 0 || tail_toks > 0) {
        const int32_t* d_pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t tail_slot_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
        const size_t tail_layer_stride_bytes = size_t(max_batch_slots_) * tail_slot_stride * sizeof(__half);
        const size_t tail_s_off_bytes = size_t(slot) * tail_slot_stride * sizeof(__half);
        if (use_kvarn_global_) {
            if (p->n_pages > 0) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                dma_transfer_paged(d_global_kvarn_tiles_, p->global_kv.data(), d_pt,
                                   n_glob, p->n_pages, layer_tile_stride, tile_stride, false);
                if (d_global_kvarn_page_keys_ != nullptr && !p->page_keys.empty()) {
                    const size_t pk_stride = size_t(KVD) * sizeof(__half);
                    const size_t pk_layer_stride = size_t(num_global_pages_) * pk_stride;
                    dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_kvarn_page_keys_), p->page_keys.data(), d_pt,
                                       n_glob, p->n_pages, pk_layer_stride, pk_stride, false);
                }
                if (d_global_kvarn_page_vals_ != nullptr) {
                    if (!p->page_vals.empty()) {
                        const size_t pk_stride = size_t(KVD) * sizeof(__half);
                        const size_t pk_layer_stride = size_t(num_global_pages_) * pk_stride;
                        dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_kvarn_page_vals_), p->page_vals.data(), d_pt,
                                           n_glob, p->n_pages, pk_layer_stride, pk_stride, false);
                    } else {
                        const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
                        for (int gl = 0; gl < n_glob; ++gl) {
                            const uint8_t* ktiles_gl = d_global_kvarn_tiles_ + size_t(gl) * layer_tile_stride;
                            __half* pvals_gl = d_global_kvarn_page_vals_ + size_t(gl) * size_t(num_global_pages_) * size_t(KVD);
                            launch_mg_kvarn_reconstruct_page_vals(
                                ktiles_gl, size_t(kvarn_layout_.tile_bytes),
                                d_pt, pvals_gl, p->n_pages, hkv, v_bits, stream_);
                        }
                    }
                }
            }
            if (tail_toks > 0 && !p->global_tail.empty()) {
                const size_t tb = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                const size_t half_tb = size_t(n_glob) * tb;
                dma_transfer_strided(reinterpret_cast<uint8_t*>(d_global_kvarn_tail_k_), p->global_tail.data(),
                                     n_glob, tail_layer_stride_bytes, tail_s_off_bytes, tb, false);
                dma_transfer_strided(reinterpret_cast<uint8_t*>(d_global_kvarn_tail_v_), p->global_tail.data() + half_tb,
                                     n_glob, tail_layer_stride_bytes, tail_s_off_bytes, tb, false);
            }
        } else if (p->n_pages > 0) {
            if (kv_int8_) {
                const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                const size_t k_layer_bytes = glob_pool_toks * size_t(KVD);
                const size_t s_layer_bytes = glob_pool_toks * size_t(hkv) * sizeof(float);
                const size_t k_tot = size_t(n_glob) * size_t(p->n_pages) * nb;
                const size_t s_tot = size_t(n_glob) * size_t(p->n_pages) * sb;
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_cache_i8_), p->global_kv.data(), d_pt, n_glob, p->n_pages, k_layer_bytes, nb, false);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_cache_i8_), p->global_kv.data() + k_tot, d_pt, n_glob, p->n_pages, k_layer_bytes, nb, false);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_scale_), p->global_kv.data() + 2 * k_tot, d_pt, n_glob, p->n_pages, s_layer_bytes, sb, false);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_scale_), p->global_kv.data() + 2 * k_tot + s_tot, d_pt, n_glob, p->n_pages, s_layer_bytes, sb, false);
            } else {
                const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                const size_t k_layer_bytes = glob_pool_toks * size_t(KVD) * sizeof(__half);
                const size_t k_tot = size_t(n_glob) * size_t(p->n_pages) * nb;
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_k_cache_), p->global_kv.data(), d_pt, n_glob, p->n_pages, k_layer_bytes, nb, false);
                dma_transfer_paged(reinterpret_cast<uint8_t*>(d_global_v_cache_), p->global_kv.data() + k_tot, d_pt, n_glob, p->n_pages, k_layer_bytes, nb, false);
                if (fixed_frame_global_ && ff_topk_ > 0 && d_ff_page_keys_ != nullptr) {
                    refresh_ff_page_keys(slot, 0, p->n_pages);
                }
            }
        }
    }

    auto take_vec = [&](std::vector<uint8_t>& v) -> std::vector<uint8_t> {
        return unique_owner ? std::move(v) : v;
    };
    slot_pos_[size_t(slot)] = p->cur_pos;
    slot_history_[size_t(slot)] = unique_owner ? std::move(p->history_ids) : p->history_ids;
    if (size_t(slot) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot)] = static_cast<int64_t>(slot_history_[size_t(slot)].size());
    }
    if (size_t(slot) < slot_swa_pos_.size()) {
        slot_swa_pos_[size_t(slot)] = p->cur_pos;
    }
    if (size_t(slot) < slot_bloom_spill_.size()) {
        slot_bloom_spill_[size_t(slot)] = std::move(restored_bloom);
    }
    if (slot == 0) {
        cur_pos_ = p->cur_pos;
        last_prefill_compressed_from_ = p->last_prefill_compressed_from;
        history_ids_ = slot_history_[0];
        swa_ckpts_.clear();
        if (!p->swa_ckpt_kv.empty() && p->swa_ckpt_pos > 0) {
            swa_ckpt_pos_ = p->swa_ckpt_pos;
            swa_ckpt_raw_pos_ = p->swa_ckpt_raw_pos;
            swa_ckpt_buf_ = take_vec(p->swa_ckpt_kv);
            SwaCheckpoint ck;
            ck.pos = swa_ckpt_pos_;
            ck.raw_pos = swa_ckpt_raw_pos_;
            ck.buf = swa_ckpt_buf_;
            swa_ckpts_.push_back(std::move(ck));
        } else {
            swa_ckpt_pos_ = cur_pos_;
            swa_ckpt_raw_pos_ = static_cast<int>(history_ids_.size());
            swa_ckpt_buf_ = take_vec(p->swa_kv);
            SwaCheckpoint ck;
            ck.pos = swa_ckpt_pos_;
            ck.raw_pos = swa_ckpt_raw_pos_;
            ck.buf = swa_ckpt_buf_;
            swa_ckpts_.push_back(std::move(ck));
        }
    } else if (size_t(slot) < slot_swa_ckpt_.size()) {
        auto& ck = slot_swa_ckpt_[size_t(slot)];
        if (!p->swa_ckpt_kv.empty() && p->swa_ckpt_pos > 0) {
            ck.pos = p->swa_ckpt_pos;
            ck.raw_pos = p->swa_ckpt_raw_pos;
            ck.buf = take_vec(p->swa_ckpt_kv);
        } else {
            ck.pos = p->cur_pos;
            ck.raw_pos = static_cast<int>(slot_history_[size_t(slot)].size());
            ck.buf = take_vec(p->swa_kv);
        }
    }

    if (out_df2_kv && out_df2_pos) {
        *out_df2_kv = take_vec(p->df2_kv);
        *out_df2_pos = p->df2_pos;
    }
    if (out_df2_ckpt_kv && out_df2_ckpt_pos) {
        *out_df2_ckpt_kv = take_vec(p->df2_ckpt_kv);
        *out_df2_ckpt_pos = p->df2_ckpt_pos;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[MuseGlimmerEngine] Restored %s prefix snapshot #%llu -> slot %d (%d tok, %zu raw in %.1f ms; cache=%zu entries)\n",
        from_disk ? "L3-disk" : "host-RAM",
        static_cast<unsigned long long>(restored_id), slot, slot_pos_[size_t(slot)],
        slot_history_[size_t(slot)].size(), ms, host_prefix_cache_.size());
    return true;
}

bool MuseGlimmerEngine::save_session(const std::string& path) const {
    if (!initialized_ || path.empty()) return false;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    const bool is_ff_v2 = fixed_frame_global_;
    const uint32_t magic = is_ff_v2 ? 0x4D475332u : 0x4D475331u; // "MGS2" (fixed-frame) or "MGS1"
    const int32_t kv_i8 = use_kvarn_global_ ? (2 + static_cast<int32_t>(kvarn_mode_)) : (kv_int8_ ? 1 : 0);
    const int32_t n_swa = std::max(1, cfg_.num_swa_layers);
    const int32_t n_glob = std::max(1, cfg_.num_global_layers);
    const int32_t hkv = cfg_.num_kv_heads;
    const int32_t hd = cfg_.head_dim;
    const int32_t n_pages = static_cast<int32_t>(slot_page_tables_[0].size());
    const uint64_t hist_len = static_cast<uint64_t>(history_ids_.size());
    const int32_t cpos = cur_pos_;
    const int32_t scap = swa_cap_;
    const int64_t ff_logical_pos = (is_ff_v2 && !slot_logical_pos_.empty()) ? slot_logical_pos_[0] : static_cast<int64_t>(cpos);
    const int64_t ff_swa_pos = (is_ff_v2 && !slot_swa_pos_.empty()) ? slot_swa_pos_[0] : static_cast<int64_t>(cpos);
    const int32_t ff_photon_end = (is_ff_v2 && !slot_photon_compressed_end_.empty()) ? slot_photon_compressed_end_[0] : 0;

    auto wr = [&](const void* p, size_t b) { f.write(reinterpret_cast<const char*>(p), std::streamsize(b)); };
    wr(&magic, 4); wr(&cpos, 4); wr(&scap, 4); wr(&kv_i8, 4);
    wr(&n_swa, 4); wr(&n_glob, 4); wr(&hkv, 4); wr(&hd, 4);
    wr(&n_pages, 4); wr(&hist_len, 8);
    if (is_ff_v2) {
        const int32_t ff_a = fixed_frame_cfg_.anchor_cap;
        const int32_t ff_g = fixed_frame_cfg_.gist_cap;
        const int32_t ff_r = fixed_frame_cfg_.recalled_cap;
        const int32_t ff_b = fixed_frame_cfg_.bridge_cap;
        const int32_t ff_w = fixed_frame_cfg_.window_cap;
        wr(&ff_a, 4); wr(&ff_g, 4); wr(&ff_r, 4); wr(&ff_b, 4); wr(&ff_w, 4);
        wr(&ff_logical_pos, 8); wr(&ff_swa_pos, 8); wr(&ff_photon_end, 4);
    }
    if (hist_len > 0) wr(history_ids_.data(), hist_len * sizeof(int64_t));

    const int KVD = cfg_.kv_dim();
    const int swa_toks = is_ff_v2
        ? static_cast<int>(std::min<int64_t>(std::max<int64_t>(0, ff_swa_pos), scap))
        : std::min(cpos, scap);
    if (swa_toks > 0) {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(KVD);
        const size_t swa_s_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int s = 0; s < n_swa; ++s) {
            const size_t nb = size_t(swa_toks) * size_t(KVD) * sizeof(__half);
            buf.resize(nb);
            HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_swa_k_cache_ + size_t(s) * swa_layer_stride, nb, cudaMemcpyDeviceToHost));
            wr(buf.data(), nb);
            HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_swa_v_cache_ + size_t(s) * swa_layer_stride, nb, cudaMemcpyDeviceToHost));
            wr(buf.data(), nb);
        }
    }
    if (n_pages > 0 || (use_kvarn_global_ && (cpos & 127) > 0)) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                buf.resize(tile_stride);
                for (int32_t pid : slot_page_tables_[0]) {
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride, tile_stride, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tile_stride);
                }
                const int tail_toks = cpos & 127;
                if (tail_toks > 0) {
                    const size_t tail_bytes = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(max_batch_slots_) * size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(tail_bytes);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride, tail_bytes, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tail_bytes);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride, tail_bytes, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tail_bytes);
                }
                continue;
            }
            for (int32_t pid : slot_page_tables_[0]) {
                const size_t tok_off = size_t(pid) * size_t(MG_KV_PAGE_SIZE);
                if (kv_int8_) {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                    buf.resize(sb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), sb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), sb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), sb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), sb);
                } else {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                    buf.resize(nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                }
            }
        }
    }
    if (is_ff_v2) {
        const size_t wells_per_slot = size_t(n_glob) * size_t(hkv) * size_t(fixed_frame_cfg_.gist_cap);
        std::vector<float> fbuf(wells_per_slot, 0.0f);
        if (d_ff_gist_mass_ != nullptr && wells_per_slot > 0) {
            HF_CUDA_CHECK(cudaMemcpy(fbuf.data(), d_ff_gist_mass_, wells_per_slot * sizeof(float), cudaMemcpyDeviceToHost));
        }
        wr(fbuf.data(), wells_per_slot * sizeof(float));
        std::vector<float> pbias(size_t(MG_KV_PAGE_SIZE), 0.0f);
        for (int32_t pid : slot_page_tables_[0]) {
            if (d_global_kv_logit_bias_ != nullptr && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
                HF_CUDA_CHECK(cudaMemcpy(
                    pbias.data(),
                    d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE),
                    size_t(MG_KV_PAGE_SIZE) * sizeof(float),
                    cudaMemcpyDeviceToHost));
            } else {
                std::fill(pbias.begin(), pbias.end(), 0.0f);
            }
            wr(pbias.data(), size_t(MG_KV_PAGE_SIZE) * sizeof(float));
        }
        std::fprintf(stderr,
            "[MuseGlimmerEngine] Saved MGS2 fixed-frame session (%lld logical, %d phys tok, %d pages) -> %s\n",
            static_cast<long long>(ff_logical_pos), cpos, n_pages, path.c_str());
    } else {
        std::fprintf(stderr, "[MuseGlimmerEngine] Saved session (%d tok, %d pages) -> %s\n", cpos, n_pages, path.c_str());
    }
    return f.good();
}

bool MuseGlimmerEngine::load_session(const std::string& path) {
    if (!initialized_ || path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0;
    int32_t cpos = 0, scap = 0, kv_i8 = 0, n_swa = 0, n_glob = 0, hkv = 0, hd = 0, n_pages = 0;
    uint64_t hist_len = 0;
    auto rd = [&](void* p, size_t b) { f.read(reinterpret_cast<char*>(p), std::streamsize(b)); return f.good(); };
    if (!rd(&magic, 4) || (magic != 0x4D475331u && magic != 0x4D475332u) ||
        !rd(&cpos, 4) || !rd(&scap, 4) || !rd(&kv_i8, 4) ||
        !rd(&n_swa, 4) || !rd(&n_glob, 4) || !rd(&hkv, 4) || !rd(&hd, 4) ||
        !rd(&n_pages, 4) || !rd(&hist_len, 8)) {
        return false;
    }
    const bool is_ff_v2 = (magic == 0x4D475332u);
    if (is_ff_v2 != fixed_frame_global_) {
        if (!is_ff_v2 && fixed_frame_global_ && static_cast<int64_t>(hist_len) > cpos) {
            std::fprintf(stderr,
                "[MuseGlimmerEngine] Ignoring legacy MGS1 session with compacted fixed-frame history (%llu raw vs %d phys) <- %s\n",
                static_cast<unsigned long long>(hist_len), cpos, path.c_str());
            return false;
        }
        if (is_ff_v2 && !fixed_frame_global_) {
            return false;
        }
    }
    int32_t ff_a = 0, ff_g = 0, ff_r = 0, ff_b = 0, ff_w = 0, ff_photon_end = 0;
    int64_t ff_logical_pos = cpos, ff_swa_pos = cpos;
    if (is_ff_v2) {
        if (!rd(&ff_a, 4) || !rd(&ff_g, 4) || !rd(&ff_r, 4) || !rd(&ff_b, 4) || !rd(&ff_w, 4) ||
            !rd(&ff_logical_pos, 8) || !rd(&ff_swa_pos, 8) || !rd(&ff_photon_end, 4)) {
            return false;
        }
        if (ff_a != fixed_frame_cfg_.anchor_cap || ff_g != fixed_frame_cfg_.gist_cap ||
            ff_r != fixed_frame_cfg_.recalled_cap || ff_b != fixed_frame_cfg_.bridge_cap ||
            ff_w != fixed_frame_cfg_.window_cap || cpos > fixed_frame_cfg_.frame_cap() ||
            ff_logical_pos < cpos || ff_swa_pos < 0) {
            std::fprintf(stderr,
                "[MuseGlimmerEngine] Ignoring MGS2 session with mismatched fixed-frame tier (%d/%d/%d/%d/%d) <- %s\n",
                ff_a, ff_g, ff_r, ff_b, ff_w, path.c_str());
            return false;
        }
    }
    const int32_t expected_kv = use_kvarn_global_ ? (2 + static_cast<int32_t>(kvarn_mode_)) : (kv_int8_ ? 1 : 0);
    if (scap != swa_cap_ || kv_i8 != expected_kv ||
        n_swa != std::max(1, cfg_.num_swa_layers) || n_glob != std::max(1, cfg_.num_global_layers) ||
        hkv != cfg_.num_kv_heads || hd != cfg_.head_dim || cpos < 0 || cpos > max_seq_len_) {
        return false;
    }
    reset();
    if (hist_len > 0) {
        history_ids_.resize(size_t(hist_len));
        if (!rd(history_ids_.data(), hist_len * sizeof(int64_t))) { reset(); return false; }
        slot_history_[0] = history_ids_;
    }
    ensure_slot_pages(0, cpos);
    if (static_cast<int32_t>(slot_page_tables_[0].size()) < n_pages) { reset(); return false; }

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    const int KVD = cfg_.kv_dim();
    const int swa_toks = is_ff_v2
        ? static_cast<int>(std::min<int64_t>(std::max<int64_t>(0, ff_swa_pos), scap))
        : std::min(cpos, scap);
    if (swa_toks > 0) {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(KVD);
        const size_t swa_s_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int s = 0; s < n_swa; ++s) {
            const size_t nb = size_t(swa_toks) * size_t(KVD) * sizeof(__half);
            buf.resize(nb);
            if (!rd(buf.data(), nb)) { reset(); return false; }
            HF_CUDA_CHECK(cudaMemcpy(d_swa_k_cache_ + size_t(s) * swa_layer_stride, buf.data(), nb, cudaMemcpyHostToDevice));
            if (!rd(buf.data(), nb)) { reset(); return false; }
            HF_CUDA_CHECK(cudaMemcpy(d_swa_v_cache_ + size_t(s) * swa_layer_stride, buf.data(), nb, cudaMemcpyHostToDevice));
        }
    }
    if (n_pages > 0 || (use_kvarn_global_ && (cpos & 127) > 0)) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                buf.resize(tile_stride);
                for (int p = 0; p < n_pages; ++p) {
                    const int32_t pid = slot_page_tables_[0][size_t(p)];
                    if (!rd(buf.data(), tile_stride)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride, buf.data(), tile_stride, cudaMemcpyHostToDevice));
                }
                const int tail_toks = cpos & 127;
                if (tail_toks > 0) {
                    const size_t tail_bytes = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(max_batch_slots_) * size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(tail_bytes);
                    if (!rd(buf.data(), tail_bytes)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride, buf.data(), tail_bytes, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), tail_bytes)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride, buf.data(), tail_bytes, cudaMemcpyHostToDevice));
                }
                continue;
            }
            for (int p = 0; p < n_pages; ++p) {
                const size_t tok_off = size_t(slot_page_tables_[0][size_t(p)]) * size_t(MG_KV_PAGE_SIZE);
                if (kv_int8_) {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(nb);
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                    buf.resize(sb);
                    if (!rd(buf.data(), sb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), buf.data(), sb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), sb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), buf.data(), sb, cudaMemcpyHostToDevice));
                } else {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                    buf.resize(nb);
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                }
            }
        }
    }
    if (is_ff_v2) {
        const size_t wells_per_slot = size_t(n_glob) * size_t(hkv) * size_t(fixed_frame_cfg_.gist_cap);
        std::vector<float> fbuf(wells_per_slot, 0.0f);
        if (wells_per_slot > 0 && !rd(fbuf.data(), wells_per_slot * sizeof(float))) {
            reset();
            return false;
        }
        if (d_ff_gist_mass_ != nullptr && wells_per_slot > 0) {
            HF_CUDA_CHECK(cudaMemcpy(d_ff_gist_mass_, fbuf.data(), wells_per_slot * sizeof(float), cudaMemcpyHostToDevice));
        }
        std::vector<float> pbias(size_t(MG_KV_PAGE_SIZE), 0.0f);
        for (int p = 0; p < n_pages; ++p) {
            if (!rd(pbias.data(), size_t(MG_KV_PAGE_SIZE) * sizeof(float))) {
                reset();
                return false;
            }
            const int32_t pid = slot_page_tables_[0][size_t(p)];
            if (d_global_kv_logit_bias_ != nullptr && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
                HF_CUDA_CHECK(cudaMemcpy(
                    d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE),
                    pbias.data(),
                    size_t(MG_KV_PAGE_SIZE) * sizeof(float),
                    cudaMemcpyHostToDevice));
            }
        }
    }
    cur_pos_ = cpos;
    slot_pos_[0] = cpos;
    if (fixed_frame_global_) {
        if (!slot_logical_pos_.empty()) slot_logical_pos_[0] = ff_logical_pos;
        if (!slot_swa_pos_.empty()) slot_swa_pos_[0] = ff_swa_pos;
        if (!slot_photon_compressed_end_.empty()) slot_photon_compressed_end_[0] = ff_photon_end;
        if (ff_logical_pos > cpos && !slot_bloom_spill_.empty()) {
            const int comp_end = static_cast<int>(std::max<int64_t>(0, ff_logical_pos - fixed_frame_cfg_.window_cap));
            if (comp_end > 0) {
                slot_bloom_spill_[0].add_compressed_range(0, comp_end);
            }
        }
        if (ff_swa_pos >= 128) {
            save_prefill_checkpoint();
        }
        if (ff_topk_ > 0 && d_ff_page_keys_ != nullptr && n_pages > 0) {
            refresh_ff_page_keys(0, 0, n_pages);
        }
    }
    if (is_ff_v2) {
        std::fprintf(stderr,
            "[MuseGlimmerEngine] Resumed MGS2 fixed-frame session (%lld logical, %d phys tok, %d pages) <- %s\n",
            static_cast<long long>(ff_logical_pos), cpos, n_pages, path.c_str());
    } else {
        std::fprintf(stderr, "[MuseGlimmerEngine] Resumed session (%d tok, %d pages) <- %s\n", cpos, n_pages, path.c_str());
    }
    return true;
}

void MuseGlimmerEngine::rewind_slot_to(int slot, int new_pos) {
    if (slot < 0 || slot >= max_batch_slots_) return;
    const int cur = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    new_pos = std::clamp(new_pos, 0, cur);
    const int trim = cur - new_pos;
    if (slot == 0) {
        cur_pos_ = new_pos;
        if (trim > 0 && history_ids_.size() >= size_t(trim)) {
            history_ids_.resize(history_ids_.size() - size_t(trim));
        }
    }
    if (size_t(slot) < slot_pos_.size()) slot_pos_[size_t(slot)] = new_pos;
    if (fixed_frame_global_ && trim > 0 && size_t(slot) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot)] = std::max<int64_t>(new_pos, slot_logical_pos_[size_t(slot)] - trim);
    }
    if (fixed_frame_global_ && trim > 0 && size_t(slot) < slot_swa_pos_.size()) {
        slot_swa_pos_[size_t(slot)] = std::max<int64_t>(new_pos, slot_swa_pos_[size_t(slot)] - trim);
    }
    if (trim > 0 && size_t(slot) < slot_history_.size() && slot_history_[size_t(slot)].size() >= size_t(trim)) {
        slot_history_[size_t(slot)].resize(slot_history_[size_t(slot)].size() - size_t(trim));
    }
}

void MuseGlimmerEngine::set_tree_mode(bool enabled) {
    tree_mode_ = enabled;
    if (enabled && !tree_tables_uploaded_ && d_tree_mask_ && d_tree_depth_) {
        // 5-depth 16-slot DFlash-2 verify tree (exact conditioned top-2 branching at depths 1..5):
        //   Slots  0..10: linear top-1 main chain (depths 0..10)
        //   Slot      11: depth-1 alt leaf: 0 -> top2(row0)
        //   Slot      12: depth-5 alt leaf: 0 -> 1 -> 2 -> 3 -> 4 -> top2(row4)
        //   Slot      13: depth-3 alt leaf: 0 -> 1 -> 2 -> top2(row2)
        //   Slot      14: depth-2 alt leaf: 0 -> 1 -> top2(row1)
        //   Slot      15: depth-4 alt leaf: 0 -> 1 -> 2 -> 3 -> top2(row3)
        static constexpr uint32_t kTreeMask[16] = {
            0x0001u, 0x0003u, 0x0007u, 0x000Fu, 0x001Fu, 0x003Fu, 0x007Fu, 0x00FFu,
            0x01FFu, 0x03FFu, 0x07FFu, 0x0801u, 0x101Fu, 0x2007u, 0x4003u, 0x800Fu
        };
        static constexpr int32_t kTreeDepth[16] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 5, 3, 2, 4
        };
        HF_CUDA_CHECK(cudaSetDevice(device_id_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_, kTreeMask, sizeof(kTreeMask), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_depth_, kTreeDepth, sizeof(kTreeDepth), cudaMemcpyHostToDevice, stream_));
        tree_tables_uploaded_ = true;
    }
}

void MuseGlimmerEngine::set_dynamic_tree(const uint32_t* masks, const int32_t* depths, int n_nodes) {
    if (masks == nullptr || depths == nullptr || n_nodes <= 0 || n_nodes > 32 ||
        d_tree_mask_ == nullptr || d_tree_depth_ == nullptr) {
        tree_mode_ = false;
        return;
    }
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    const uint32_t* src_m = masks;
    const int32_t* src_d = depths;
    if (h_pinned_verify_ != nullptr) {
        std::memcpy(h_pinned_verify_->tree_mask, masks, size_t(n_nodes) * sizeof(uint32_t));
        std::memcpy(h_pinned_verify_->tree_depth, depths, size_t(n_nodes) * sizeof(int32_t));
        src_m = h_pinned_verify_->tree_mask;
        src_d = h_pinned_verify_->tree_depth;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_, src_m, size_t(n_nodes) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_depth_, src_d, size_t(n_nodes) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    tree_mode_ = true;
    tree_tables_uploaded_ = false; // re-upload static table if legacy set_tree_mode(true) is called later
}

void MuseGlimmerEngine::commit_tree_slots(
    int base_pos, const int* slots, int k_acc,
    const int64_t* accepted_tokens, float* d_taps, int taps_stride,
    int slot)
{
    if (k_acc <= 1 || k_acc > 32 || slots == nullptr || slot < 0 || slot >= max_batch_slots_) return;
    bool needs_compact = false;
    for (int i = 0; i < k_acc; ++i) {
        if (slots[i] != i) {
            needs_compact = true;
            break;
        }
    }
    if (!needs_compact) return;

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    int32_t stack_slots[32] = {};
    int32_t* h_slots = (h_pinned_verify_ != nullptr) ? h_pinned_verify_->tree_slots : stack_slots;
    for (int i = 0; i < k_acc; ++i) h_slots[i] = static_cast<int32_t>(slots[i]);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_slots_, h_slots, size_t(k_acc) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));

    const int HKV = cfg_.num_kv_heads;
    const int KVD = HKV * cfg_.head_dim;
    const size_t swa_slot_stride = size_t(swa_cap_) * size_t(KVD);
    const size_t swa_layer_stride = size_t(max_batch_slots_) * swa_slot_stride;
    const int cur_phys = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    const int swa_base_pos = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
        ? static_cast<int>(slot_swa_pos_[size_t(slot)] - static_cast<int64_t>(cur_phys - base_pos))
        : base_pos;
    launch_mg_compact_tree_kv_f16(
        d_swa_k_cache_ + size_t(slot) * swa_slot_stride,
        d_swa_v_cache_ + size_t(slot) * swa_slot_stride,
        cfg_.num_swa_layers, swa_layer_stride, 0, 0,
        swa_base_pos, swa_cap_, d_tree_slots_, k_acc, KVD, nullptr, stream_);

    if (use_kvarn_global_) {
        const size_t tail_slot_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
        const size_t tail_layer_stride = size_t(max_batch_slots_) * tail_slot_stride;
        launch_mg_compact_tree_kv_f16(
            d_global_kvarn_tail_k_ + size_t(slot) * tail_slot_stride,
            d_global_kvarn_tail_v_ + size_t(slot) * tail_slot_stride,
            cfg_.num_global_layers, tail_layer_stride, 0, 0,
            (base_pos & 127), MG_KV_PAGE_SIZE, d_tree_slots_, k_acc, KVD, nullptr, stream_);
    } else {
        const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = global_pool_tokens * size_t(KVD);
        const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
        if (kv_int8_) {
            const size_t glob_s_stride = global_pool_tokens * size_t(HKV);
            launch_mg_compact_tree_kv_i8(
                d_global_k_cache_i8_, d_global_v_cache_i8_,
                d_global_k_scale_, d_global_v_scale_,
                cfg_.num_global_layers, glob_layer_stride, glob_s_stride,
                base_pos, int(global_pool_tokens), d_tree_slots_, k_acc, KVD, HKV, pt, stream_);
        } else {
            launch_mg_compact_tree_kv_f16(
                d_global_k_cache_, d_global_v_cache_,
                cfg_.num_global_layers, glob_layer_stride, 0, 0,
                base_pos, int(global_pool_tokens), d_tree_slots_, k_acc, KVD, pt, stream_);
        }
    }

    if (d_taps != nullptr) {
        launch_mg_compact_tree_taps(d_taps, 5, taps_stride, cfg_.hidden_size, d_tree_slots_, k_acc, stream_);
    }

    if (accepted_tokens != nullptr) {
        const int cur = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
        const size_t appended = (cur >= base_pos) ? size_t(cur - base_pos) : 0;
        if (slot == 0) {
            const size_t raw_base = (history_ids_.size() >= appended)
                ? (history_ids_.size() - appended)
                : size_t(base_pos);
            for (int i = 0; i < k_acc; ++i) {
                const size_t pos = raw_base + size_t(i);
                if (pos < history_ids_.size()) history_ids_[pos] = accepted_tokens[i];
            }
        }
        if (size_t(slot) < slot_history_.size()) {
            auto& sh = slot_history_[size_t(slot)];
            const size_t slot_raw_base = (sh.size() >= appended)
                ? (sh.size() - appended)
                : size_t(base_pos);
            for (int i = 0; i < k_acc; ++i) {
                const size_t spos = slot_raw_base + size_t(i);
                if (spos < sh.size()) sh[spos] = accepted_tokens[i];
            }
        }
    }
}

int32_t MuseGlimmerEngine::forward_chunk(
    const int64_t* h_tokens, int M, bool compute_logits, float* h_logits_out,
    float* d_taps_out, const int* tap_layers, int num_taps,
    int slot_id, const int* batch_slots, const int32_t* d_past_len)
{
    const bool is_batched = (batch_slots != nullptr);
    const int past_len = is_batched ? 0 : ((max_batch_slots_ == 1) ? cur_pos_ : slot_pos_[size_t(slot_id)]);
    const int swa_past_len = is_batched
        ? 0
        : ((fixed_frame_global_ && size_t(slot_id) < slot_swa_pos_.size())
               ? static_cast<int>(slot_swa_pos_[size_t(slot_id)])
               : past_len);
    const int32_t* d_swa_past_len = (d_past_len != nullptr)
        ? (fixed_frame_global_ ? d_swa_cur_pos_ : d_past_len)
        : nullptr;
    const int raw_tok_base = (visual_raw_base_override_ >= 0)
        ? visual_raw_base_override_
        : ((!is_batched && !suppress_history_ && slot_id >= 0 &&
            slot_id < static_cast<int>(slot_history_.size()))
               ? static_cast<int>(slot_history_[size_t(slot_id)].size())
               : past_len);
    if (!is_batched && d_past_len == nullptr && past_len + M > max_seq_len_) {
        throw std::runtime_error("MuseGlimmerEngine: sequence exceeds max_seq_len");
    }
    if (fixed_frame_global_ && !is_batched && d_past_len == nullptr &&
        past_len + M > fixed_frame_cfg_.frame_cap()) {
        throw std::runtime_error("MuseGlimmerEngine: fixed-frame slot_pos exceeded frame_cap before compaction");
    }

    if (h_tokens != nullptr) {
        std::vector<int32_t> tok32(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            int64_t t = h_tokens[m];
            if (!suppress_history_) {
                if (!is_batched) {
                    slot_history_[size_t(slot_id)].push_back(t);
                    if (slot_id == 0) history_ids_.push_back(t);
                } else {
                    const int bs = batch_slots[m];
                    slot_history_[size_t(bs)].push_back(t);
                    if (bs == 0) history_ids_.push_back(t);
                }
            }
            if (t < 0 || t >= cfg_.vocab_size) t = 0;
            tok32[static_cast<size_t>(m)] = static_cast<int32_t>(t);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(M) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
    }
    if (is_batched && d_past_len == nullptr) {
        std::vector<int32_t> bslots(static_cast<size_t>(M));
        std::vector<int32_t> bpos(static_cast<size_t>(M));
        std::vector<int32_t> swa_bpos(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            const int s = batch_slots[m];
            if (s < 0 || s >= max_batch_slots_ || slot_pos_[size_t(s)] + 1 > max_seq_len_) {
                throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid slot or overflow");
            }
            bslots[static_cast<size_t>(m)] = s;
            bpos[static_cast<size_t>(m)]   = slot_pos_[size_t(s)];
            swa_bpos[static_cast<size_t>(m)] = (fixed_frame_global_ && size_t(s) < slot_swa_pos_.size())
                ? static_cast<int32_t>(slot_swa_pos_[size_t(s)])
                : slot_pos_[size_t(s)];
            cur_batch_slots_[m]            = s;
            cur_batch_pos_[m]              = slot_pos_[size_t(s)];
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, bslots.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_,   bpos.data(),   size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (fixed_frame_global_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_batch_pos_, swa_bpos.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }
        for (int m = 0; m < M; ++m) {
            ensure_slot_pages(batch_slots[m], slot_pos_[size_t(batch_slots[m])] + 1);
        }
        for (int s = 0; s < max_batch_slots_; ++s) {
            cur_slot_pt_ptrs_[s] = slot_page_tables_[size_t(s)].empty() ? nullptr : slot_page_tables_[size_t(s)].data();
        }
    } else if (!is_batched && d_past_len == nullptr) {
        ensure_slot_pages(slot_id, past_len + M);
    }

    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();

    if (w_embd_.is_q4k_t16) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(w_embd_.ptr, d_tok_ids_, d_x_, M, w_embd_.rows, H, stream_, w_embd_.is_q4k_t16_kmaj, w_embd_.is_q4k_uniform);
    } else {
        ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, M, H, stream_);
    }
    launch_mg_rmsnorm(d_x_, nullptr, d_x_, M, H, cfg_.rms_norm_eps, stream_);

    if (!is_batched && d_past_len == nullptr && h_tokens != nullptr &&
        slot_id >= 0 && slot_id < static_cast<int>(slot_visual_spans_.size()) &&
        !slot_visual_spans_[static_cast<size_t>(slot_id)].empty()) {
        const int chunk_end = raw_tok_base + M;
        for (const auto& sp : slot_visual_spans_[static_cast<size_t>(slot_id)]) {
            if (!sp.embeds || sp.num_tokens <= 0) continue;
            const int ov_begin = std::max(raw_tok_base, sp.token_offset);
            const int ov_end   = std::min(chunk_end, sp.token_offset + sp.num_tokens);
            if (ov_begin >= ov_end) continue;
            const int ov_len   = ov_end - ov_begin;
            const int src_row  = sp.row_offset + (ov_begin - sp.token_offset);
            const size_t need_elems = size_t(src_row + ov_len) * size_t(H);
            if (need_elems > sp.embeds->size()) {
                throw std::runtime_error("MuseGlimmerEngine::forward_chunk: VisualEmbedSpan out of bounds");
            }
            const int dst_row = ov_begin - raw_tok_base;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_x_ + size_t(dst_row) * size_t(H),
                sp.embeds->data() + size_t(src_row) * size_t(H),
                size_t(ov_len) * size_t(H) * sizeof(float),
                cudaMemcpyHostToDevice, stream_));
        }
    }

    const bool do_prof = ((M == 8 || M == 16 || M == 32 || M >= 256) && d_past_len == nullptr && std::getenv("NEFON_MUSE_PROFILE") != nullptr);
    double prof_qkv = 0, prof_attn = 0, prof_wo = 0, prof_ffn_gu = 0, prof_ffn_dn = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr, ev5 = nullptr;
    if (do_prof) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventCreate(&ev3); cudaEventCreate(&ev4); cudaEventCreate(&ev5);
    }

    bool pre_i8_ready = false;
    bool pre_bf16_ready = false;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (M > 1 && (l & 3) == 0 && cancel_check_ && cancel_check_()) {
            cur_pos_ = past_len + M;
            return 0;
        }
        if (d_taps_out != nullptr && tap_layers != nullptr) {
            for (int ti = 0; ti < num_taps; ++ti) {
                if (tap_layers[ti] == l) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_taps_out + size_t(ti) * size_t(M) * size_t(H),
                        d_x_,
                        size_t(M) * size_t(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_));
                }
            }
        }
        forward_layer_impl(l, M, past_len, slot_id, is_batched, d_past_len, true, false,
                           do_prof, ev0, ev1, ev2, ev3, ev4, ev5,
                           &prof_qkv, &prof_attn, &prof_wo, &prof_ffn_gu, &prof_ffn_dn,
                           &pre_i8_ready, &pre_bf16_ready,
                           swa_past_len, d_swa_past_len);
    }
    if (do_prof) {
        static int prof_cnt = 0;
        if (M >= 256 || (prof_cnt++ & 7) == 0) {
            std::fprintf(stderr,
                         "[LayerProfile M=%d past=%d] qkv=%.2fms attn=%.2fms wo=%.2fms ffn_gu=%.2fms ffn_dn=%.2fms sum=%.2fms\n",
                         M, past_len, prof_qkv, prof_attn, prof_wo, prof_ffn_gu, prof_ffn_dn,
                         prof_qkv + prof_attn + prof_wo + prof_ffn_gu + prof_ffn_dn);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaEventDestroy(ev3); cudaEventDestroy(ev4); cudaEventDestroy(ev5);
    }

    if (is_batched && d_past_len == nullptr) {
        for (int m = 0; m < M; ++m) {
            const int bs = batch_slots[m];
            slot_pos_[size_t(bs)] += 1;
            if (bs == 0) cur_pos_ = slot_pos_[0];
        }
    } else if (!is_batched && d_past_len == nullptr) {
        if (slot_id == 0) cur_pos_ = past_len + M;
        slot_pos_[size_t(slot_id)] = past_len + M;
    }
    if (!compute_logits) {
        return 0;
    }

    const float* d_last = d_x_ + size_t(M - 1) * size_t(H);
    launch_mg_rmsnorm(d_last, w_out_norm_, d_x_norm_, 1, H, cfg_.rms_norm_eps, stream_);
    if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
        launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(H), stream_);
    }

    if (h_logits_out != nullptr) {
        output_logits_f32(d_x_norm_, 1);
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, cfg_.vocab_size, stream_);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, size_t(cfg_.vocab_size) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        int32_t best_id = 0;
        float best_val = h_logits_out[0];
        for (int i = 1; i < cfg_.vocab_size; ++i) {
            if (h_logits_out[i] > best_val) {
                best_val = h_logits_out[i];
                best_id = i;
            }
        }
        return best_id;
    }

    if (w_output_.is_exl3) {
        output_exl3_logits_f16_to(d_x_norm_, reinterpret_cast<__half*>(d_logits_), 1);
        launch_mg_argmax_rows_f16(reinterpret_cast<const __half*>(d_logits_), 1, cfg_.vocab_size, d_argmax_, stream_, logits_stride());
    } else if (w_output_.is_q4k_t16 || w_output_.is_iq_t32) {
        linear_f32(w_output_, d_x_norm_, d_logits_, 1);
        launch_mg_argmax_rows_f32(d_logits_, 1, cfg_.vocab_size, d_argmax_, stream_, logits_stride());
    } else {
        ggml_q::launch_ggml_gemv_argmax_f32(w_output_.type, w_output_.ptr, d_x_norm_, d_logits_,
                                            d_argmax_, cfg_.vocab_size, H, stream_);
    }
    int32_t h_argmax = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&h_argmax, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_argmax;
}

void MuseGlimmerEngine::forward_layer_impl(
    int l, int M, int past_len, int slot_id, bool is_batched,
    const int32_t* d_past_len, bool allow_splitk, bool ensure_pages,
    bool do_prof,
    cudaEvent_t ev0, cudaEvent_t ev1, cudaEvent_t ev2,
    cudaEvent_t ev3, cudaEvent_t ev4, cudaEvent_t ev5,
    double* prof_qkv, double* prof_attn, double* prof_wo,
    double* prof_ffn_gu, double* prof_ffn_dn,
    bool* pre_i8_ready, bool* pre_bf16_ready,
    int swa_past_len, const int32_t* d_swa_past_len)
{
    const bool has_pre_i8   = (pre_i8_ready != nullptr && *pre_i8_ready);
    const bool has_pre_bf16 = (pre_bf16_ready != nullptr && *pre_bf16_ready);
    if (pre_i8_ready != nullptr)   *pre_i8_ready = false;
    if (pre_bf16_ready != nullptr) *pre_bf16_ready = false;
    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();
    const auto& lw = layers_[size_t(l)];
    if (do_prof) cudaEventRecord(ev0, stream_);

        const bool qkv_packed = (lw.wq.is_q4k_t16 || lw.wq.is_q3_u16) &&
                                (lw.wgate.is_q4k_t16 || lw.wgate.is_q3_u16) &&
                                (lw.wk.is_q4k_t16 || lw.wk.is_q3_u16) &&
                                (lw.wv.is_q4k_t16 || lw.wv.is_q3_u16);
        const int qkv_q8_max_m = qkv_packed ? 32 : 16;
        const bool use_q8in = ((M >= ((lw.wq.is_q4k_t16 || lw.wq.is_q3_u16) ? 1 : 2)) && M <= qkv_q8_max_m && (H & 255) == 0 &&
                               lw.wq.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wk.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wv.type == uint32_t(GgmlType::Q4_K) &&
                               std::getenv("NEFON_NO_Q8IN") == nullptr);
        const bool use_iq_bf16_prefill = (!is_exl3_ && M >= muse_iq_rocblas_min_m());
        const bool wq_iq = ggml_q::supports_iq_linear_q8_in(lw.wq.type);
        const bool wg_iq = ggml_q::supports_iq_linear_q8_in(lw.wgate.type);
        const bool iq_m1_ok = (lw.wq.is_iq_t32 || lw.wgate.is_iq_t32);
        const bool use_iq_qkv = (!is_exl3_ && !use_iq_bf16_prefill && M >= (iq_m1_ok ? 1 : 2) && (H & 255) == 0 && (wq_iq || wg_iq) &&
                                 std::getenv("NEFON_NO_Q8IN") == nullptr);
        const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
        if (use_q8in) {
            const bool all_q3 = lw.wq.is_q3_u16 && lw.wgate.is_q3_u16 && lw.wk.is_q3_u16 && lw.wv.is_q3_u16;
            const bool mix_qwo = lw.wq.is_q3_u16 && lw.wgate.is_q3_u16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16;
            const bool kv_t16_unif = lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            const bool mix_qwo_x128 = mix_qwo && lw.wk.is_q4k_t16_kmaj && lw.wv.is_q4k_t16_kmaj && kv_t16_unif;
            const bool all_t16 = lw.wq.is_q4k_t16 && lw.wgate.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16;
            const bool all_t16_unif = lw.wq.is_q4k_uniform && lw.wgate.is_q4k_uniform && lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            const bool qkv_x128 = allow_x128 && (all_q3 || mix_qwo_x128 || (all_t16 && all_t16_unif && lw.wq.is_q4k_t16_kmaj));
            if (!has_pre_i8) {
                launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, 1.0f, qkv_x128);
            }
            const bool none_packed = !lw.wq.is_q4k_t16 && !lw.wgate.is_q4k_t16 && !lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16 &&
                                     !lw.wq.is_q3_u16 && !lw.wgate.is_q3_u16 && !lw.wk.is_q3_u16 && !lw.wv.is_q3_u16;
            const bool qkv_ok = all_q3
                ? ggml_q::launch_ggml_q3_u16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                        d_x_i8_, d_x_scale_, d_x_sum_,
                                                        d_q_, d_gate_, d_k_, d_v_,
                                                        M, QD, QD, KVD, KVD, H, stream_, qkv_x128)
                : mix_qwo
                ? (ggml_q::launch_ggml_q3_u16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, nullptr, nullptr,
                                                         d_x_i8_, d_x_scale_, d_x_sum_,
                                                         d_q_, d_gate_, nullptr, nullptr,
                                                         M, QD, QD, 0, 0, H, stream_, qkv_x128) &&
                   ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                                                          d_x_i8_, d_x_scale_, d_x_sum_,
                                                          d_k_, d_v_, nullptr, nullptr,
                                                          M, KVD, KVD, 0, 0, H, stream_, lw.wk.is_q4k_t16_kmaj, kv_t16_unif, qkv_x128))
                : all_t16
                ? ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                         d_x_i8_, d_x_scale_, d_x_sum_,
                                                         d_q_, d_gate_, d_k_, d_v_,
                                                         M, QD, QD, KVD, KVD, H, stream_, lw.wq.is_q4k_t16_kmaj, all_t16_unif, qkv_x128)
                : (none_packed &&
                   (ggml_q::launch_ggml_q4k_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                       d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_q_, d_gate_, d_k_, d_v_,
                                                       M, QD, QD, KVD, KVD, H, stream_) ||
                    (ggml_q::launch_ggml_q4k_pair_q8_in(lw.wq.ptr, lw.wgate.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                        d_q_, d_gate_, M, QD, H, stream_) &&
                     ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                        d_k_, d_v_, M, KVD, H, stream_))));
            if (!qkv_ok) {
                launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
            }
        } else if (use_iq_qkv) {
            const bool wk_iq = ggml_q::supports_iq_linear_q8_in(lw.wk.type);
            const bool wv_iq = ggml_q::supports_iq_linear_q8_in(lw.wv.type);
            const bool wq_q4 = (M <= 16 && lw.wq.type == uint32_t(GgmlType::Q4_K));
            const bool wg_q4 = (M <= 16 && lw.wgate.type == uint32_t(GgmlType::Q4_K));
            const bool wk_q4 = (M <= 16 && lw.wk.type == uint32_t(GgmlType::Q4_K));
            const bool wv_q4 = (M <= 16 && lw.wv.type == uint32_t(GgmlType::Q4_K));
            if (!has_pre_i8) {
                launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
            }
            const bool all_q8 = (wq_iq || wq_q4) && (wg_iq || wg_q4) && (wk_iq || wk_q4) && (wv_iq || wv_q4);
            auto iq_lin = [&](const QuantWeight& w, float* y_out, int N_dim, cudaStream_t s) {
                if (w.is_iq_t32) {
                    ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, y_out, M, N_dim, H, s);
                } else {
                    ggml_q::launch_ggml_iq_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, y_out, M, N_dim, H, s);
                }
            };
            auto q4k_lin = [&](const QuantWeight& w, float* y_out, int N_dim, cudaStream_t s) {
                if (w.is_q3_u16) {
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, y_out, M, N_dim, H, s, false);
                } else if (w.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, y_out, M, N_dim, H, s, w.is_q4k_t16_kmaj, w.is_q4k_uniform);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, y_out, M, N_dim, H, s);
                }
            };
            const bool allow_iq_quad = (M <= 16 && std::getenv("NEFON_NO_IQ_QUAD_QKV") == nullptr);
            const bool allow_mixed_quad_q8 = (allow_iq_quad && std::getenv("NEFON_IQ_MIXED_QUAD") != nullptr);
            const bool allow_kv_pair = (allow_iq_quad && std::getenv("NEFON_NO_IQ_KV_PAIR") == nullptr &&
                                        wk_iq && wv_iq && lw.wk.is_iq_t32 && lw.wv.is_iq_t32);
            const bool iq_quad_ok = (allow_iq_quad && wq_iq && wg_iq && wk_iq && wv_iq &&
                                     lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 && lw.wk.is_iq_t32 && lw.wv.is_iq_t32 &&
                                     ((lw.wq.type == lw.wgate.type && lw.wq.type == lw.wk.type && lw.wq.type == lw.wv.type &&
                                       ggml_q::launch_ggml_iq_t32_quad_q8_in(
                                           lw.wq.type, lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                           d_x_i8_, d_x_scale_, d_q_, d_gate_, d_k_, d_v_,
                                           M, QD, QD, KVD, KVD, H, stream_)) ||
                                      (allow_mixed_quad_q8 &&
                                       ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                                           lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                           lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                           d_x_i8_, d_x_scale_, d_q_, d_gate_, d_k_, d_v_,
                                           M, QD, QD, KVD, KVD, H, stream_))));
            auto run_kv_pair_or_sep = [&](cudaStream_t s_k, cudaStream_t s_v) {
                if (allow_kv_pair &&
                    ((lw.wk.type == lw.wv.type &&
                      ggml_q::launch_ggml_iq_t32_quad_q8_in(
                          lw.wk.type, lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                          d_x_i8_, d_x_scale_, d_k_, d_v_, nullptr, nullptr,
                          M, KVD, KVD, 0, 0, H, s_k)) ||
                     (lw.wk.type != lw.wv.type &&
                      ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                          lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr, 0, nullptr, 0, nullptr,
                          d_x_i8_, d_x_scale_, d_k_, d_v_, nullptr, nullptr,
                          M, KVD, KVD, 0, 0, H, s_k)))) {
                    return;
                }
                if (wk_iq) iq_lin(lw.wk, d_k_, KVD, s_k);
                else if (wk_q4) q4k_lin(lw.wk, d_k_, KVD, s_k);
                if (wv_iq) iq_lin(lw.wv, d_v_, KVD, s_v);
                else if (wv_q4) q4k_lin(lw.wv, d_v_, KVD, s_v);
            };
            if (iq_quad_ok) {
                // All 4 QKV+Gate projections computed in one fused launch.
            } else if (allow_iq_quad && wq_iq && wg_iq && lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 &&
                       ((lw.wq.type == lw.wgate.type &&
                         ggml_q::launch_ggml_iq_t32_quad_q8_in(
                             lw.wq.type, lw.wq.ptr, lw.wgate.ptr, nullptr, nullptr,
                             d_x_i8_, d_x_scale_, d_q_, d_gate_, nullptr, nullptr,
                             M, QD, QD, 0, 0, H, stream_)) ||
                        (allow_mixed_quad_q8 &&
                         ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                             lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                             0, nullptr, 0, nullptr,
                             d_x_i8_, d_x_scale_, d_q_, d_gate_, nullptr, nullptr,
                             M, QD, QD, 0, 0, H, stream_)))) {
                run_kv_pair_or_sep(stream_, stream_);
            } else if (all_q8 && aux_stream_ != nullptr && std::getenv("NEFON_NO_PAR_STREAMS") == nullptr) {
                (void)cudaEventRecord(fork_ev_, stream_);
                (void)cudaStreamWaitEvent(aux_stream_, fork_ev_, 0);
                if (wq_iq) iq_lin(lw.wq, d_q_, QD, stream_);
                else q4k_lin(lw.wq, d_q_, QD, stream_);
                if (wg_iq) iq_lin(lw.wgate, d_gate_, QD, aux_stream_);
                else q4k_lin(lw.wgate, d_gate_, QD, aux_stream_);
                run_kv_pair_or_sep(stream_, aux_stream_);
                (void)cudaEventRecord(join_ev_, aux_stream_);
                (void)cudaStreamWaitEvent(stream_, join_ev_, 0);
            } else {
                if (wq_iq) iq_lin(lw.wq, d_q_, QD, stream_);
                else if (wq_q4) q4k_lin(lw.wq, d_q_, QD, stream_);
                if (wg_iq) iq_lin(lw.wgate, d_gate_, QD, stream_);
                else if (wg_q4) q4k_lin(lw.wgate, d_gate_, QD, stream_);
                run_kv_pair_or_sep(stream_, stream_);
            }
            if (!(wq_iq || wq_q4) || !(wg_iq || wg_q4) || !(wk_iq || wk_q4) || !(wv_iq || wv_q4)) {
                launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                if (!(wq_iq || wq_q4)) linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                if (!(wg_iq || wg_q4)) linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                if (!(wk_iq || wk_q4)) linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                if (!(wv_iq || wv_q4)) linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
            }
        } else if (!is_exl3_ && M >= 16) {
            auto u16_prefill_fmt = [](const QuantWeight& w) -> int {
                if (w.is_q4k_t16 && w.is_q4k_t16_kmaj && w.is_q4k_uniform) return 0;
                return -1;
            };
            const bool allow_i8_prefill =
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                (std::getenv("NEFON_NO_Q8IN") == nullptr && std::getenv("NEFON_INT8_PREFILL") != nullptr &&
                 std::getenv("NEFON_NO_INT8_PREFILL") == nullptr);
#else
                false;
#endif
            const int q_fmt = u16_prefill_fmt(lw.wq);
            const bool can_qkv_i8_prefill = (allow_i8_prefill && M >= 64 && q_fmt >= 0 &&
                q_fmt == u16_prefill_fmt(lw.wgate) && q_fmt == u16_prefill_fmt(lw.wk) && q_fmt == u16_prefill_fmt(lw.wv) &&
                (H & 255) == 0 && (QD & 127) == 0 && (KVD & 127) == 0);
            bool qkv_i8_done = false;
            if (can_qkv_i8_prefill) {
                if (!has_pre_i8) {
                    launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, 1.0f, true);
                }
                qkv_i8_done = ggml_q::launch_ggml_u16_quad_q8_prefill(
                    q_fmt, lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                    d_x_i8_, d_x_scale_, d_x_sum_, d_q_, d_gate_, d_k_, d_v_,
                    M, QD, QD, KVD, KVD, H, stream_);
            }
            if (!qkv_i8_done) {
                if (!has_pre_bf16) {
                    launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                }
                if (lw.wq.is_q4k_t16 && lw.wgate.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16 &&
                    lw.wq.is_q4k_t16_kmaj == lw.wgate.is_q4k_t16_kmaj &&
                    lw.wq.is_q4k_t16_kmaj == lw.wk.is_q4k_t16_kmaj &&
                    lw.wq.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj &&
                    lw.wq.is_q4k_uniform == lw.wgate.is_q4k_uniform &&
                    lw.wq.is_q4k_uniform == lw.wk.is_q4k_uniform &&
                    lw.wq.is_q4k_uniform == lw.wv.is_q4k_uniform &&
                    ggml_q::launch_ggml_q4k_t16_quad_bf16_in(
                        lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                        d_x_bf16_, d_q_, d_gate_, d_k_, d_v_,
                        M, QD, QD, KVD, KVD, H, stream_,
                        lw.wq.is_q4k_t16_kmaj, lw.wq.is_q4k_uniform)) {
                    // All 4 lossless BF16 WMMA QKV+Gate projections computed in one fused launch.
                } else if (lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 && lw.wk.is_iq_t32 && lw.wv.is_iq_t32 &&
                    M >= muse_iq_rocblas_min_m() && (QD & 127) == 0 && (KVD & 127) == 0 &&
                    ggml_q::launch_ggml_iq_t32_mixed_quad_bf16_in(
                        lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                        lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                        d_x_bf16_, d_q_, d_gate_, d_k_, d_v_,
                        M, QD, QD, KVD, KVD, H, stream_)) {
                    // All 4 BF16 WMMA QKV+Gate projections computed in one fused launch (zero memsets/atomics).
                } else if (lw.wq.is_q4k_t16 || lw.wgate.is_q4k_t16 || lw.wk.is_q4k_t16 || lw.wv.is_q4k_t16 ||
                    lw.wq.is_q3_u16 || lw.wgate.is_q3_u16 || lw.wk.is_q3_u16 || lw.wv.is_q3_u16 ||
                    lw.wq.is_q2_u16 || lw.wgate.is_q2_u16 || lw.wk.is_q2_u16 || lw.wv.is_q2_u16 ||
                    lw.wq.is_iq_t32 || lw.wgate.is_iq_t32 || lw.wk.is_iq_t32 || lw.wv.is_iq_t32) {
                    linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                    linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                    linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                    linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
                } else {
                    const size_t y_bf16_cap = size_t(max_chunk_) * size_t(std::max({H, QD, FF}));
                    ggml_q::launch_ggml_linear_pair_bf16_in(lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                                            d_x_bf16_, d_q_, d_gate_, M, QD, H,
                                                            d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, y_bf16_cap);
                    ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                            d_x_bf16_, d_k_, d_v_, M, KVD, H,
                                                            d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, y_bf16_cap);
                }
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_f16(d_x_, lw.attn_norm, d_exl3_x_f16_, M, H, cfg_.rms_norm_eps, stream_);
            const int qkv_bits = lw.wq.exl3.bits;
            if (M <= 16 && (qkv_bits == 3 || qkv_bits == 4 || qkv_bits == 5 || qkv_bits == 6) &&
                lw.wk.exl3.bits == qkv_bits && lw.wv.exl3.bits == qkv_bits &&
                lw.wgate.exl3.bits == qkv_bits &&
                (QD & 127) == 0 && (KVD & 127) == 0) {
                Exl3MultiProj6 qkv_spec{};
                qkv_spec.count = 4;
                qkv_spec.w[0] = &lw.wq.exl3;    qkv_spec.y_f32[0] = d_q_;
                qkv_spec.w[1] = &lw.wk.exl3;    qkv_spec.y_f32[1] = d_k_;
                qkv_spec.w[2] = &lw.wv.exl3;    qkv_spec.y_f32[2] = d_v_;
                qkv_spec.w[3] = &lw.wgate.exl3; qkv_spec.y_f32[3] = d_gate_;
                launch_exl3_multi_linear_kbit(d_exl3_x_f16_, d_exl3_scratch_, qkv_spec, M, qkv_bits, stream_);
            } else {
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wq.exl3, d_q_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wk.exl3, d_k_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wv.exl3, d_v_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wgate.exl3, d_gate_, nullptr, M, stream_);
            }
            if (do_prof) cudaEventRecord(ev1, stream_);
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.wq, d_x_norm_, d_q_, M);
            linear_f32(lw.wk, d_x_norm_, d_k_, M);
            linear_f32(lw.wv, d_x_norm_, d_v_, M);
            linear_f32(lw.wgate, d_x_norm_, d_gate_, M);
        }

        if (lora_rank_ > 0 && (lw.lora_q.A || lw.lora_k.A || lw.lora_v.A)) {
            auto apply_lora = [&](const LoraProj& lp, const float* d_in, float* d_out, int out_d, int in_d) {
                if (lp.A == nullptr || lp.B == nullptr || lp.rank <= 0) return;
                const float one = 1.0f, zero = 0.0f;
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, M, in_d,
                             &one, lp.A, CUDA_R_32F, in_d, d_in, CUDA_R_32F, in_d,
                             &zero, d_lora_tmp_, CUDA_R_32F, lp.rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, out_d, M, lp.rank,
                             &lp.scale, lp.B, CUDA_R_32F, lp.rank, d_lora_tmp_, CUDA_R_32F, lp.rank,
                             &one, d_out, CUDA_R_32F, out_d,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            if (is_exl3_ || use_q8in || (!is_exl3_ && M >= 16)) launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            apply_lora(lw.lora_q, d_x_norm_, d_q_, QD, H);
            apply_lora(lw.lora_k, d_x_norm_, d_k_, KVD, H);
            apply_lora(lw.lora_v, d_x_norm_, d_v_, KVD, H);
        }

        const int cache_cap = lw.is_swa ? swa_cap_ : (num_global_pages_ * MG_KV_PAGE_SIZE);
        const size_t slot_kv_stride = size_t(cache_cap) * size_t(KVD);
        const size_t layer_stride = lw.is_swa ? (size_t(max_batch_slots_) * slot_kv_stride) : slot_kv_stride;
        const size_t s_kv_off = (!lw.is_swa || is_batched) ? 0ULL : (size_t(slot_id) * slot_kv_stride);
        const int32_t* page_table = lw.is_swa ? nullptr : (is_batched ? d_global_page_table_ : (d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_)));
        const int page_table_stride = (!lw.is_swa && is_batched) ? max_pages_per_slot_ : 0;
        const bool apply_rope = lw.is_swa;
        const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta;
        const int eff_swa_past = (swa_past_len >= 0) ? swa_past_len : past_len;
        const int layer_past_len = lw.is_swa ? eff_swa_past : past_len;
        const int32_t* layer_d_past_len = lw.is_swa ? (d_swa_past_len ? d_swa_past_len : d_past_len) : d_past_len;
        const int32_t* layer_d_batch_pos = (lw.is_swa && fixed_frame_global_) ? d_swa_batch_pos_ : d_batch_pos_;
        if (ensure_pages && !lw.is_swa) ensure_slot_pages(slot_id, past_len + M);
        if (do_prof) cudaEventRecord(ev1, stream_);

        const bool fp16_kv_path = !(!lw.is_swa && use_kvarn_global_) && !(!lw.is_swa && kv_int8_);
        if (!fp16_kv_path) {
            if (is_batched) {
                launch_mg_q_norm_rope_batched(d_q_, lw.q_norm, layer_d_batch_pos, M, HQ, theta,
                                              cfg_.rms_norm_eps, apply_rope, rope_neox_, stream_);
            } else {
                launch_mg_q_norm_rope(d_q_, lw.q_norm, layer_past_len, M, HQ, D, cfg_.rope_dim, theta,
                                      cfg_.rms_norm_eps, apply_rope, rope_neox_, stream_, layer_d_past_len,
                                      verify_tree_active_ ? d_tree_depth_ : nullptr);
            }
        }
        if (!lw.is_swa && use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            const size_t tile_bytes = size_t(kvarn_layout_.tile_bytes);
            const size_t layer_tile_stride = size_t(num_global_pages_) * size_t(HKV) * tile_bytes;
            const size_t tail_slot_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
            const size_t tail_layer_stride = size_t(max_batch_slots_) * tail_slot_stride;
            uint8_t* ktiles = d_global_kvarn_tiles_ + size_t(lw.cache_ord) * layer_tile_stride;
            __half* ktail_layer = d_global_kvarn_tail_k_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* vtail_layer = d_global_kvarn_tail_v_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* pkeys = d_global_kvarn_page_keys_
                ? (d_global_kvarn_page_keys_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            __half* pvals = d_global_kvarn_page_vals_
                ? (d_global_kvarn_page_vals_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            if (is_batched) {
                launch_mg_kv_store_batched_kvarn(
                    d_k_, d_v_, lw.k_norm, ktail_layer, vtail_layer, tail_slot_stride,
                    d_kvarn_rot_scratch_, ktiles, tile_bytes,
                    d_batch_pos_, d_batch_slots_, M, HKV, cfg_.rms_norm_eps, v_bits, stream_,
                    (d_past_len == nullptr) ? cur_batch_slots_ : nullptr,
                    (d_past_len == nullptr) ? cur_batch_pos_ : nullptr,
                    (d_past_len == nullptr) ? cur_slot_pt_ptrs_ : nullptr,
                    pkeys, pvals);
                const int32_t* eff_pt = page_table;
                const int32_t* eff_d_pos = nullptr;
                bool pt_by_m = false;
                bool dosa_ran = false;
                const int dosa_max_m = std::max(32, max_batch_slots_);
                if (pkeys != nullptr && dosa_topk_ > 0 && M <= dosa_max_m &&
                    std::getenv("NEFON_NO_DOSA_BATCHED") == nullptr) {
                    MgDosaOptions dosa_opts{};
                    dosa_opts.d_coh             = d_dosa_coh_;
                    dosa_opts.page_vals         = pvals;
                    dosa_opts.d_ff_k            = d_dosa_ff_k_;
                    dosa_opts.d_ff_v            = d_dosa_ff_v_;
                    dosa_opts.d_ff_bias         = d_dosa_ff_bias_;
                    dosa_opts.enable_wavefront  = dosa_wavefront_;
                    dosa_opts.wavefront_tau     = dosa_wavefront_tau_;
                    dosa_opts.enable_adaptive_k = dosa_adaptive_k_;
                    dosa_opts.min_k             = dosa_min_k_;
                    dosa_opts.enable_far_field  = (dosa_far_field_ && pvals != nullptr);
                    launch_mg_dosa_select_pages_batched(
                        d_q_, pkeys, page_table, page_table_stride,
                        d_batch_slots_, d_batch_pos_,
                        d_dosa_page_table_, max_pages_per_slot_,
                        d_dosa_q_fold_, d_dosa_scores_, d_dosa_eff_past_len_,
                        M, HQ, HKV, dosa_topk_, max_pages_per_slot_, stream_, &dosa_opts);
                    eff_pt = d_dosa_page_table_;
                    eff_d_pos = d_dosa_eff_past_len_;
                    pt_by_m = true;
                    dosa_ran = true;
                }
                const bool use_ff = (dosa_ran && dosa_far_field_ && pvals != nullptr &&
                                     d_dosa_ff_k_ != nullptr && d_dosa_ff_v_ != nullptr && d_dosa_ff_bias_ != nullptr);
                const bool wo_iq = (!is_exl3_ && M >= 2 && (QD & 255) == 0 &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                    ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                const bool wo_q4k = (!is_exl3_ && M >= 2 && M <= 16 && (QD & 255) == 0 &&
                                     std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                     lw.wo.type == uint32_t(GgmlType::Q4_K));
                const bool want_wo_i8 = (wo_q4k || wo_iq);
                const bool fused_i8 = (want_wo_i8 && std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                const bool wo_x128 = allow_x128 && !wo_iq && (lw.wo.is_q3_u16 || (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform));
                launch_mg_gqa_attention_batched_kvarn(
                    d_q_, ktiles, tile_bytes, ktail_layer, vtail_layer, tail_slot_stride,
                    eff_pt, page_table_stride, d_batch_pos_, d_batch_slots_,
                    d_gate_, d_attn_out_, d_attn_partial_,
                    M, HQ, HKV, v_bits, stream_, eff_d_pos, pt_by_m,
                    fused_i8 ? d_x_i8_ : nullptr,
                    fused_i8 ? d_x_scale_ : nullptr,
                    fused_i8 ? d_x_sum_ : nullptr,
                    wo_x128,
                    use_ff ? d_dosa_ff_k_ : nullptr,
                    use_ff ? d_dosa_ff_v_ : nullptr,
                    use_ff ? d_dosa_ff_bias_ : nullptr);
                if (want_wo_i8) {
                    if (!fused_i8) {
                        launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_, wo_x128);
                    }
                    if (wo_iq) {
                        if (lw.wo.is_iq_t32) {
                            ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        } else {
                            ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        }
                    } else if (lw.wo.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, wo_x128);
                    } else if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform, wo_x128);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            } else {
            __half* ktail = ktail_layer + size_t(slot_id) * tail_slot_stride;
            __half* vtail = vtail_layer + size_t(slot_id) * tail_slot_stride;
            launch_mg_kv_store_kvarn(d_k_, d_v_, lw.k_norm, ktail, vtail, d_kvarn_kv_f16_, d_kvarn_rot_scratch_,
                                     ktiles, tile_bytes, slot_page_tables_[size_t(slot_id)].data(),
                                     past_len, M, HKV, cfg_.rms_norm_eps, v_bits, stream_, d_past_len, pkeys, pvals,
                                     std::max(1, std::min(16, max_chunk_ / MG_KV_PAGE_SIZE)));
            const int32_t* eff_pt = page_table;
            int eff_past = past_len;
            const int32_t* eff_d_past = d_past_len;
            bool dosa_ran = false;
            const bool dosa_allow_m = (M <= 32) || (M <= 1024 && std::getenv("NEFON_NO_DOSA_PREFILL") == nullptr);
            if (pkeys != nullptr && dosa_topk_ > 0 && dosa_allow_m &&
                (d_past_len != nullptr || ((past_len + M) >> 7) > dosa_topk_)) {
                const bool use_ak = (dosa_adaptive_k_ && M <= 16);
                MgDosaOptions dosa_opts{};
                dosa_opts.d_coh             = d_dosa_coh_;
                dosa_opts.page_vals         = pvals;
                dosa_opts.d_ff_k            = d_dosa_ff_k_;
                dosa_opts.d_ff_v            = d_dosa_ff_v_;
                dosa_opts.d_ff_bias         = d_dosa_ff_bias_;
                dosa_opts.enable_wavefront  = dosa_wavefront_;
                dosa_opts.wavefront_tau     = dosa_wavefront_tau_;
                dosa_opts.enable_adaptive_k = use_ak;
                dosa_opts.min_k             = dosa_min_k_;
                dosa_opts.enable_far_field  = (dosa_far_field_ && pvals != nullptr);
                launch_mg_dosa_select_pages(d_q_, pkeys, page_table, d_dosa_page_table_,
                                            d_dosa_q_fold_, d_dosa_scores_, d_dosa_eff_past_len_,
                                            past_len, d_past_len, M, HQ, HKV, dosa_topk_, stream_, &dosa_opts);
                eff_pt = d_dosa_page_table_;
                dosa_ran = true;
                if (d_past_len != nullptr || use_ak) {
                    eff_d_past = d_dosa_eff_past_len_;
                } else {
                    eff_past = (dosa_topk_ << 7) + ((past_len + M) & 127) - M;
                }
            }
            const bool use_ff = (dosa_ran && dosa_far_field_ && pvals != nullptr &&
                                 d_dosa_ff_k_ != nullptr && d_dosa_ff_v_ != nullptr && d_dosa_ff_bias_ != nullptr);
            const float* slot_bias = (d_global_kv_logit_bias_ &&
                                      slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                      slot_has_photon_bias_[size_t(slot_id)] != 0u)
                                         ? d_global_kv_logit_bias_
                                         : nullptr;
            if (M > 1 && HQ / HKV == 16 && D == 128) {
                const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                    ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                const bool wo_q4k = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && M <= ((lw.wo.is_q4k_t16 || lw.wo.is_q3_u16) ? 32 : 16) && (QD & 255) == 0 &&
                                     std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                     lw.wo.type == uint32_t(GgmlType::Q4_K));
                if (wo_q4k || wo_iq) {
                    const bool fused_i8 = (std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                    const bool wo_x128 = allow_x128 && !wo_iq && (lw.wo.is_q3_u16 || (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform));
                    launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                                  eff_past, M, HQ, HKV, v_bits, stream_,
                                                  d_gate_, d_attn_partial_,
                                                  nullptr, nullptr, eff_d_past,
                                                  verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                  fused_i8 ? d_x_i8_ : nullptr,
                                                  fused_i8 ? d_x_scale_ : nullptr,
                                                  fused_i8 ? d_x_sum_ : nullptr,
                                                  slot_bias,
                                                  wo_x128,
                                                  use_ff ? d_dosa_ff_k_ : nullptr,
                                                  use_ff ? d_dosa_ff_v_ : nullptr,
                                                  use_ff ? d_dosa_ff_bias_ : nullptr);
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    if (!fused_i8) {
                        launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_, wo_x128);
                    }
                    if (wo_iq) {
                        if (lw.wo.is_iq_t32) {
                            ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        } else {
                            ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        }
                    } else if (lw.wo.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, wo_x128);
                    } else if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform, wo_x128);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    const int wo_fmt = (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform) ? 0 : -1;
                    const bool wo_i8_prefill =
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                        (!is_exl3_ && M >= 64 && wo_fmt >= 0 && (QD & 255) == 0 && (H & 15) == 0 &&
                         std::getenv("NEFON_NO_Q8IN") == nullptr && std::getenv("NEFON_INT8_PREFILL") != nullptr &&
                         std::getenv("NEFON_NO_INT8_PREFILL") == nullptr);
#else
                        false;
#endif
                    const int eff_total = eff_past + M;
                    const bool use_kvarn_deq = (M >= 64 && eff_d_past == nullptr && !verify_tree_active_ &&
                                                slot_bias == nullptr && !use_ff &&
                                                d_ffn_gate_ != nullptr && d_ffn_up_ != nullptr &&
                                                size_t(eff_total) * size_t(KVD) * sizeof(__half) <= size_t(max_chunk_) * size_t(FF) * sizeof(float) &&
                                                std::getenv("NEFON_NO_KVARN_PREFILL_DEQUANT") == nullptr);
                    if (use_kvarn_deq) {
                        __half* k_lin = reinterpret_cast<__half*>(d_ffn_gate_);
                        __half* v_lin = reinterpret_cast<__half*>(d_ffn_up_);
                        launch_mg_kvarn_dequant_to_f16(ktiles, tile_bytes, ktail, vtail, eff_pt,
                                                       k_lin, v_lin, eff_total, HKV, v_bits, stream_);
                        launch_mg_gqa_attention(d_q_, k_lin, v_lin, d_attn_out_, eff_past, M, HQ, HKV, D,
                                                0, eff_total, stream_, d_gate_, d_attn_partial_, nullptr,
                                                (is_exl3_ || wo_i8_prefill) ? nullptr : d_x_bf16_,
                                                nullptr, is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                                nullptr, nullptr,
                                                wo_i8_prefill ? d_x_i8_ : nullptr,
                                                wo_i8_prefill ? d_x_scale_ : nullptr,
                                                wo_i8_prefill ? d_x_sum_ : nullptr,
                                                nullptr, wo_i8_prefill);
                    } else {
                        launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                                      eff_past, M, HQ, HKV, v_bits, stream_,
                                                      d_gate_, d_attn_partial_,
                                                      (is_exl3_ || wo_i8_prefill) ? nullptr : d_x_bf16_,
                                                      is_exl3_ ? d_exl3_x_f16_ : nullptr, eff_d_past,
                                                      verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                      wo_i8_prefill ? d_x_i8_ : nullptr,
                                                      wo_i8_prefill ? d_x_scale_ : nullptr,
                                                      wo_i8_prefill ? d_x_sum_ : nullptr,
                                                      slot_bias, wo_i8_prefill,
                                                      use_ff ? d_dosa_ff_k_ : nullptr,
                                                      use_ff ? d_dosa_ff_v_ : nullptr,
                                                      use_ff ? d_dosa_ff_bias_ : nullptr);
                    }
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    if (is_exl3_) {
                        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                    } else if (!wo_i8_prefill || !ggml_q::launch_ggml_u16_linear_q8_prefill(
                                   wo_fmt, lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_)) {
                        if (wo_i8_prefill) {
                            ggml_q::launch_f32_to_bf16(d_attn_out_, d_x_bf16_, size_t(M) * size_t(QD), stream_);
                        }
                        linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                    }
                }
            } else {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                              eff_past, M, HQ, HKV, v_bits, stream_,
                                              d_gate_, (M == 1) ? d_attn_partial_ : nullptr,
                                              nullptr, nullptr, eff_d_past,
                                              nullptr, nullptr, nullptr, nullptr, slot_bias, false,
                                              use_ff ? d_dosa_ff_k_ : nullptr,
                                              use_ff ? d_dosa_ff_v_ : nullptr,
                                              use_ff ? d_dosa_ff_bias_ : nullptr);
                if (do_prof) cudaEventRecord(ev2, stream_);
                linear_f32(lw.wo, d_attn_out_, d_res_, M);
            }
            }
        } else if (!lw.is_swa && kv_int8_) {
            const size_t slot_s_stride = size_t(cache_cap) * size_t(HKV);
            const size_t s_stride = slot_s_stride;
            const size_t s_sc_off = 0ULL;
            int8_t* kc = d_global_k_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            int8_t* vc = d_global_v_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            float* ks  = d_global_k_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            float* vs  = d_global_v_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            if (is_batched) {
                launch_mg_kv_norm_rope_store_batched_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs,
                                                        d_batch_pos_, d_batch_slots_, slot_kv_stride, slot_s_stride,
                                                        M, HKV, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                        cache_cap, stream_, page_table, page_table_stride);
                launch_mg_gqa_attention_batched_i8(d_q_, kc, vc, ks, vs, d_gate_, d_attn_out_,
                                                   d_batch_pos_, d_batch_slots_, slot_kv_stride, slot_s_stride,
                                                   M, HQ, HKV, lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   page_table, page_table_stride,
                                                   (M <= 32) ? d_attn_partial_ : nullptr);
                const bool wo_iq = (!is_exl3_ && M >= 2 && (QD & 255) == 0 &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                    ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                if ((use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) || wo_iq) {
                    launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                    if (wo_iq) {
                        if (lw.wo.is_iq_t32) {
                            ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        } else {
                            ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        }
                    } else if (lw.wo.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, false);
                    } else if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            } else {
                launch_mg_kv_norm_rope_store_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs, past_len, M, HKV, D,
                                                cfg_.rope_dim, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                cache_cap, stream_, d_past_len, page_table,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr);
                if (M > 1 && HQ / HKV == 16 && D == 128) {
                    const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                        std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                        ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                    const bool wo_q4k = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && M <= ((lw.wo.is_q4k_t16 || lw.wo.is_q3_u16) ? 32 : 16) && (QD & 255) == 0 &&
                                         std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                         lw.wo.type == uint32_t(GgmlType::Q4_K));
                    if (wo_q4k || wo_iq) {
                        launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                                   lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   d_gate_, d_attn_partial_, d_past_len, nullptr, page_table, nullptr,
                                                   verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                   verify_tree_active_ ? d_tree_depth_ : nullptr);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        const bool wo_x128 = allow_x128 && !wo_iq && (lw.wo.is_q3_u16 || (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform));
                        launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_, wo_x128);
                        if (wo_iq) {
                            if (lw.wo.is_iq_t32) {
                                ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            } else {
                                ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            }
                        } else if (lw.wo.is_q3_u16) {
                            ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, wo_x128);
                        } else if (lw.wo.is_q4k_t16) {
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform, wo_x128);
                        } else {
                            ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                        }
                    } else {
                        launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                                   lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   d_gate_, d_attn_partial_, d_past_len,
                                                   is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                                   is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                                   verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                   verify_tree_active_ ? d_tree_depth_ : nullptr);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (is_exl3_) {
                            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                        } else {
                            linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                        }
                    }
                } else {
                    launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                               lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                               d_gate_, (M == 1) ? d_attn_partial_ : nullptr, d_past_len, nullptr, page_table);
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            }
        } else {
            __half* k_cache = (lw.is_swa ? d_swa_k_cache_ : d_global_k_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            __half* v_cache = (lw.is_swa ? d_swa_v_cache_ : d_global_v_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;

            if (is_batched) {
                launch_mg_qkv_norm_rope_store_batched(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, k_cache, v_cache,
                                                      layer_d_batch_pos, d_batch_slots_, slot_kv_stride,
                                                      M, HQ, HKV, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                      cache_cap, stream_, page_table, page_table_stride);
                const bool wo_iq = (!is_exl3_ && M >= 2 && (QD & 255) == 0 &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                    ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                const bool wo_q4k = (!is_exl3_ && M >= 2 && M <= 16 && (QD & 255) == 0 &&
                                     std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                     lw.wo.type == uint32_t(GgmlType::Q4_K));
                const bool want_wo_i8 = (wo_q4k || wo_iq);
                const bool fused_i8 = (want_wo_i8 && std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                const float* batch_bias = (!lw.is_swa && d_global_kv_logit_bias_ && fixed_frame_global_)
                    ? d_global_kv_logit_bias_
                    : nullptr;
                launch_mg_gqa_attention_batched(d_q_, k_cache, v_cache, d_gate_, d_attn_out_,
                                                layer_d_batch_pos, d_batch_slots_, slot_kv_stride,
                                                M, HQ, HKV, lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                page_table, page_table_stride,
                                                (M <= 32) ? d_attn_partial_ : nullptr,
                                                fused_i8 ? d_x_i8_ : nullptr,
                                                fused_i8 ? d_x_scale_ : nullptr,
                                                fused_i8 ? d_x_sum_ : nullptr,
                                                batch_bias);
                if (want_wo_i8) {
                    if (!fused_i8) {
                        launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                    }
                    if (wo_iq) {
                        if (lw.wo.is_iq_t32) {
                            ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        } else {
                            ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        }
                    } else if (lw.wo.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, false);
                    } else if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            } else {
                const float* slot_bias = (!lw.is_swa && d_global_kv_logit_bias_ &&
                                          (fixed_frame_global_ ||
                                           (slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                            slot_has_photon_bias_[size_t(slot_id)] != 0u)))
                                             ? d_global_kv_logit_bias_
                                             : nullptr;
                launch_mg_qkv_norm_rope_store(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, k_cache, v_cache,
                                              layer_past_len, M, HQ, HKV, D, cfg_.rope_dim, theta,
                                              cfg_.rms_norm_eps, apply_rope, rope_neox_, cache_cap, stream_,
                                              layer_d_past_len, page_table,
                                              verify_tree_active_ ? d_tree_depth_ : nullptr);

                const int32_t* attn_pt = page_table;
                const int32_t* attn_d_past = layer_d_past_len;
                if (!lw.is_swa && fixed_frame_global_ && ff_topk_ > 0 && d_ff_page_keys_ != nullptr &&
                    page_table != nullptr && D == 128) {
                    const size_t pk_layer_stride = size_t(num_global_pages_) * size_t(KVD);
                    __half* layer_pk = d_ff_page_keys_ + size_t(lw.cache_ord) * pk_layer_stride;
                    if (M > 32 && layer_d_past_len == nullptr) {
                        const int sp = layer_past_len >> 7;
                        const int ep = (layer_past_len + M - 1) >> 7;
                        launch_mg_f16_update_page_keys(
                            k_cache, layer_pk, page_table,
                            1, layer_stride, pk_layer_stride,
                            sp, ep - sp + 1, HKV, nullptr, stream_);
                    } else if (M >= 1 && M <= 32) {
                        if (layer_d_past_len != nullptr) {
                            launch_mg_f16_update_page_keys(
                                k_cache, layer_pk, page_table,
                                1, layer_stride, pk_layer_stride,
                                0, 1, HKV, layer_d_past_len, stream_);
                        } else if ((layer_past_len >> 7) > 0) {
                            launch_mg_f16_update_page_keys(
                                k_cache, layer_pk, page_table,
                                1, layer_stride, pk_layer_stride,
                                (layer_past_len >> 7) - 1, 1, HKV, nullptr, stream_);
                        }
                        const int anchor_pages = (fixed_frame_cfg_.anchor_cap + 127) >> 7;
                        const int rec_lo = fixed_frame_cfg_.recalled_start() >> 7;
                        const int rec_hi = (fixed_frame_cfg_.tail_start() + 127) >> 7;
                        launch_mg_ff_select_pages(
                            d_q_, layer_pk, page_table,
                            d_ff_active_pt_, d_ff_eff_past_,
                            layer_past_len, layer_d_past_len,
                            M, HQ, HKV, ff_topk_,
                            anchor_pages, rec_lo, rec_hi, /*tail_pin_pages=*/16,
                            stream_);
                        attn_pt = d_ff_active_pt_;
                        attn_d_past = d_ff_eff_past_;
                    }
                }

                if (M > 1 && HQ / HKV == 16 && D == 128) {
                    const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                        std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                        ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                    const bool wo_q4k = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && M <= ((lw.wo.is_q4k_t16 || lw.wo.is_q3_u16) ? 32 : 16) && (QD & 255) == 0 &&
                                         std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                         lw.wo.type == uint32_t(GgmlType::Q4_K));
                    if (wo_q4k || wo_iq) {
                        const bool fused_i8 = (std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                        const bool wo_x128 = allow_x128 && !wo_iq && (lw.wo.is_q3_u16 || (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform));
                        launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, layer_past_len, M, HQ, HKV, D,
                                                lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                d_gate_, d_attn_partial_, attn_d_past,
                                                nullptr, attn_pt, nullptr,
                                                verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr,
                                                fused_i8 ? d_x_i8_ : nullptr,
                                                fused_i8 ? d_x_scale_ : nullptr,
                                                fused_i8 ? d_x_sum_ : nullptr,
                                                lw.is_swa ? nullptr : slot_bias,
                                                wo_x128);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (!fused_i8) {
                            launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_, wo_x128);
                        }
                        if (wo_iq) {
                            if (lw.wo.is_iq_t32) {
                                ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            } else {
                                ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            }
                        } else if (lw.wo.is_q3_u16) {
                            ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, wo_x128);
                        } else if (lw.wo.is_q4k_t16) {
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform, wo_x128);
                        } else {
                            ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                        }
                    } else {
                        const int wo_fmt = (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform) ? 0 : -1;
                        const bool wo_i8_prefill =
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                            (!is_exl3_ && M >= 64 && wo_fmt >= 0 && (QD & 255) == 0 && (H & 15) == 0 &&
                             std::getenv("NEFON_NO_Q8IN") == nullptr && std::getenv("NEFON_INT8_PREFILL") != nullptr &&
                             std::getenv("NEFON_NO_INT8_PREFILL") == nullptr);
#else
                            false;
#endif
                        launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, layer_past_len, M, HQ, HKV, D,
                                                lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                d_gate_, d_attn_partial_, attn_d_past,
                                                (is_exl3_ || wo_i8_prefill) ? nullptr : d_x_bf16_, attn_pt,
                                                is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                                verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr,
                                                wo_i8_prefill ? d_x_i8_ : nullptr,
                                                wo_i8_prefill ? d_x_scale_ : nullptr,
                                                wo_i8_prefill ? d_x_sum_ : nullptr,
                                                lw.is_swa ? nullptr : slot_bias,
                                                wo_i8_prefill);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (is_exl3_) {
                            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                        } else if (!wo_i8_prefill || !ggml_q::launch_ggml_u16_linear_q8_prefill(
                                       wo_fmt, lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_)) {
                            if (wo_i8_prefill) {
                                ggml_q::launch_f32_to_bf16(d_attn_out_, d_x_bf16_, size_t(M) * size_t(QD), stream_);
                            }
                            linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                        }
                    }
                } else {
                    launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, layer_past_len, M, HQ, HKV, D,
                                            lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                            d_gate_, (M == 1) ? d_attn_partial_ : nullptr, attn_d_past, nullptr, attn_pt,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            lw.is_swa ? nullptr : slot_bias);
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            }
        }
        if (do_prof) cudaEventRecord(ev3, stream_);

        const bool fg_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_gate.type);
        const bool fu_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_up.type);
        const bool fd_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_down.type);
        if (use_q8in && lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
            lw.ffn_up.type == uint32_t(GgmlType::Q4_K) && lw.ffn_down.type == uint32_t(GgmlType::Q4_K) &&
            (FF & 255) == 0) {
            const bool gu_q2 = lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16;
            const bool gu_q3 = lw.ffn_gate.is_q3_u16 && lw.ffn_up.is_q3_u16;
            const bool gu_t16_ok = lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16 &&
                                   lw.ffn_gate.is_q4k_t16_kmaj && (lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj);
            const bool gu_unif = lw.ffn_gate.is_q4k_uniform && lw.ffn_up.is_q4k_uniform;
            const bool gu_x128 = allow_x128 && (gu_q2 || gu_q3 || (gu_t16_ok && gu_unif));
            const bool gu_wht  = gu_q2 && lw.ffn_gate.is_wht128 && lw.ffn_up.is_wht128;
            launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                              d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_,
                                              gu_x128 || gu_wht, gu_wht);
            bool gu_ok = false;
            bool y_is_x128 = false;
            if (gu_q2) {
                if (M <= 32) {
                    gu_ok = ggml_q::launch_ggml_q2_u16_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_, gu_x128);
                }
                if (!gu_ok) {
                    gu_ok = ggml_q::launch_ggml_q2_u16_linear_q8_in(
                                lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, M, FF, H, stream_, gu_x128) &&
                            ggml_q::launch_ggml_q2_u16_linear_q8_in(
                                lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, M, FF, H, stream_, gu_x128);
                    if (gu_ok) {
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                    }
                }
            } else if (gu_q3) {
                if (M <= 32) {
                    const bool want_out_x128 = allow_x128 && lw.ffn_down.is_q3_u16;
                    gu_ok = ggml_q::launch_ggml_q3_u16_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_, gu_x128,
                        want_out_x128 ? &y_is_x128 : nullptr);
                }
                if (!gu_ok) {
                    gu_ok = ggml_q::launch_ggml_q3_u16_linear_q8_in(
                                lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, M, FF, H, stream_, gu_x128) &&
                            ggml_q::launch_ggml_q3_u16_linear_q8_in(
                                lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, M, FF, H, stream_, gu_x128);
                    if (gu_ok) {
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                    }
                }
            } else if (lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16) {
                if (M <= 32 && lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj) {
                    gu_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_, lw.ffn_gate.is_q4k_t16_kmaj, gu_unif, gu_x128);
                }
                if (!gu_ok) {
                    gu_ok = ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                                lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, M, FF, H, stream_, lw.ffn_gate.is_q4k_t16_kmaj, lw.ffn_gate.is_q4k_uniform, gu_x128) &&
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                                lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, M, FF, H, stream_, lw.ffn_up.is_q4k_t16_kmaj, lw.ffn_up.is_q4k_uniform, gu_x128);
                    if (gu_ok) {
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                    }
                }
            } else if (!lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16 &&
                       !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 && !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16) {
                gu_ok = ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                    d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_);
                if (!gu_ok) {
                    gu_ok = ggml_q::launch_ggml_q4k_pair_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_ffn_gate_, d_ffn_up_, M, FF, H, stream_);
                    if (gu_ok) {
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                    }
                }
            }
            if (gu_ok) {
                if (do_prof) cudaEventRecord(ev4, stream_);
                const bool dn_wht = lw.ffn_down.is_q2_u16 && lw.ffn_down.is_wht128;
                const bool dn_wants_x128 = (allow_x128 && !y_is_x128 && (FF & 127) == 0 &&
                    (std::getenv("NEFON_NO_FFN_DN_X128") == nullptr) &&
                    (lw.ffn_down.is_q2_u16 || lw.ffn_down.is_q3_u16)) || dn_wht;
                if (dn_wants_x128) {
                    dim3 g_x128(((FF >> 7) + 3) / 4, M);
                    mg_i8_g32_to_x128_inplace_kernel<<<g_x128, 128, 0, stream_>>>(
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, dn_wht);
                    y_is_x128 = true;
                }
                const uint8_t* dn_mask = nullptr;
                if (ffn_skip_ratio_ > 0.0f && y_is_x128 && M <= 16 && d_ffn_active_mask_ != nullptr &&
                    (lw.ffn_down.is_q2_u16 || lw.ffn_down.is_q3_u16)) {
                    mg_ffn_active_mask_128_kernel<<<1, 256, 0, stream_>>>(
                        d_y_scale_, d_ffn_active_mask_, M, FF, ffn_skip_ratio_);
                    dn_mask = d_ffn_active_mask_;
                }
                if (lw.ffn_down.is_q2_u16) {
                    ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                            d_res_, M, H, FF, stream_, y_is_x128, dn_mask);
                } else if (lw.ffn_down.is_q3_u16) {
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                            d_res_, M, H, FF, stream_, y_is_x128, dn_mask);
                } else if (lw.ffn_down.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                             d_res_, M, H, FF, stream_, lw.ffn_down.is_q4k_t16_kmaj, lw.ffn_down.is_q4k_uniform, y_is_x128);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                         d_res_, M, H, FF, stream_);
                }
            } else {
                launch_mg_rmsnorm_bf16(d_x_, lw.ffn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
            }
        } else if (!is_exl3_ && !use_iq_bf16_prefill && M >= ((lw.ffn_gate.is_iq_t32 || lw.ffn_up.is_iq_t32 || lw.ffn_down.is_iq_t32) ? 1 : 2) &&
                   (H & 255) == 0 && (FF & 255) == 0 &&
                   std::getenv("NEFON_NO_Q8IN") == nullptr && (fg_iq || fu_iq || fd_iq)) {
            auto iq_ffn = [&](const QuantWeight& w, const int8_t* xi8, const float* xs, float* y_out, int N_dim, int K_dim, cudaStream_t s) {
                if (w.is_iq_t32) {
                    ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, xi8, xs, y_out, M, N_dim, K_dim, s);
                } else {
                    ggml_q::launch_ggml_iq_linear_q8_in(w.type, w.ptr, xi8, xs, y_out, M, N_dim, K_dim, s);
                }
            };
            bool iq_gu_fused = false;
            if (fg_iq && fu_iq) {
                launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                  d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
                // For M==1, fused zero-barrier sudot4 gate+up+SiLU wins decisively; for M in [2..16],
                // concurrent 64T ffn_gate (stream_) + ffn_up (aux_stream_) achieves full CU occupancy
                // without 128T s_B[2] LDS pressure (opt-in NEFON_IQ_FUSED_GUS_M16=1 to force fused).
                const bool want_fused_gus =
                    (M == 1) ? (std::getenv("NEFON_NO_IQ_FUSED_GUS") == nullptr)
                    : (M > 16) ? true
                    : (std::getenv("NEFON_IQ_FUSED_GUS_M16") != nullptr && std::getenv("NEFON_NO_IQ_FUSED_GUS") == nullptr);
                if (fd_iq && lw.ffn_gate.is_iq_t32 == lw.ffn_up.is_iq_t32 &&
                    (lw.ffn_gate.type == lw.ffn_up.type || (M <= 16 && lw.ffn_gate.is_iq_t32)) &&
                    want_fused_gus) {
                    iq_gu_fused = lw.ffn_gate.is_iq_t32
                        ? ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(
                              lw.ffn_gate.type, lw.ffn_gate.ptr,
                              lw.ffn_up.type, lw.ffn_up.ptr,
                              d_x_i8_, d_x_scale_, d_y_i8_, d_y_scale_, M, FF, H, stream_)
                        : ggml_q::launch_ggml_iq_gate_up_silu_q8_in(
                              lw.ffn_gate.type, lw.ffn_gate.ptr,
                              lw.ffn_up.type, lw.ffn_up.ptr,
                              d_x_i8_, d_x_scale_, d_y_i8_, d_y_scale_, M, FF, H, stream_);
                }
                if (!iq_gu_fused) {
                    if (aux_stream_ != nullptr && std::getenv("NEFON_NO_PAR_STREAMS") == nullptr) {
                        (void)cudaEventRecord(fork_ev_, stream_);
                        (void)cudaStreamWaitEvent(aux_stream_, fork_ev_, 0);
                        iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                        iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, aux_stream_);
                        (void)cudaEventRecord(join_ev_, aux_stream_);
                        (void)cudaStreamWaitEvent(stream_, join_ev_, 0);
                    } else {
                        iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                        iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, stream_);
                    }
                }
            } else {
                launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                    d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                if (fg_iq || fu_iq) {
                    launch_mg_rmsnorm_i8(d_x_, lw.ffn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
                }
                if (fg_iq) iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                else linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                if (fu_iq) iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, stream_);
                else linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
            }
            if (do_prof) cudaEventRecord(ev4, stream_);
            if (fd_iq) {
                if (!iq_gu_fused) {
                    launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                }
                iq_ffn(lw.ffn_down, d_y_i8_, d_y_scale_, d_res_, H, FF, stream_);
            } else {
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
            }
        } else if (!is_exl3_ && M >= 16 && (H & 63) == 0) {
            auto u16_ffn_fmt = [](const QuantWeight& w) -> int {
                if (w.is_q2_u16) return 2;
                if (w.is_q3_u16) return 1;
                if (w.is_q4k_t16 && w.is_q4k_t16_kmaj && w.is_q4k_uniform) return 0;
                return -1;
            };
            const int gu_fmt = u16_ffn_fmt(lw.ffn_gate);
            const int dn_fmt = u16_ffn_fmt(lw.ffn_down);
            const bool can_ffn_i8_prefill =
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                (M >= 64 && gu_fmt >= 0 && gu_fmt == u16_ffn_fmt(lw.ffn_up) && dn_fmt >= 0 &&
                 (H & 255) == 0 && (FF & 255) == 0 &&
                 std::getenv("NEFON_NO_Q8IN") == nullptr && std::getenv("NEFON_INT8_PREFILL") != nullptr &&
                 std::getenv("NEFON_NO_INT8_PREFILL") == nullptr);
#else
                false;
#endif
            bool ffn_i8_done = false;
            const bool gu_wht_pf = lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16 &&
                                   lw.ffn_gate.is_wht128 && lw.ffn_up.is_wht128;
            const bool dn_wht_pf = lw.ffn_down.is_q2_u16 && lw.ffn_down.is_wht128;
            if (can_ffn_i8_prefill) {
                launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                  d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, true, gu_wht_pf);
                if (ggml_q::launch_ggml_u16_gate_up_silu_q8_prefill(
                        gu_fmt, lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    if (dn_wht_pf) {
                        dim3 g_x128(((FF >> 7) + 3) / 4, M);
                        mg_i8_g32_to_x128_inplace_kernel<<<g_x128, 128, 0, stream_>>>(
                            d_y_i8_, d_y_scale_, d_y_sum_, M, FF, true);
                    }
                    ffn_i8_done = ggml_q::launch_ggml_u16_linear_q8_prefill(
                        dn_fmt, lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_, d_res_, M, H, FF, stream_);
                }
            }
            if (!ffn_i8_done) {
                if (!can_ffn_i8_prefill) {
                    launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                        d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_, gu_wht_pf);
                } else {
                    launch_mg_rmsnorm_bf16(d_x_, lw.ffn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                    if (gu_wht_pf) launch_mg_fwht128_bf16_inplace(d_x_bf16_, M, H, stream_);
                }
                if (lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16 &&
                    ggml_q::launch_ggml_q2_u16_gate_up_silu_bf16_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, M, FF, H, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    if (dn_wht_pf) launch_mg_fwht128_bf16_inplace(d_y_bf16_, M, FF, stream_);
                    linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, M);
                } else if (lw.ffn_gate.is_q3_u16 && lw.ffn_up.is_q3_u16 &&
                    ggml_q::launch_ggml_q3_u16_gate_up_silu_bf16_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, M, FF, H, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, M);
                } else if (lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
                    lw.ffn_up.type == uint32_t(GgmlType::Q4_K) &&
                    lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16 &&
                    lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj &&
                    lw.ffn_gate.is_q4k_uniform == lw.ffn_up.is_q4k_uniform &&
                    ggml_q::launch_ggml_q4k_t16_gate_up_silu_bf16_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, M, FF, H, stream_,
                        lw.ffn_gate.is_q4k_t16_kmaj, lw.ffn_gate.is_q4k_uniform)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, M);
                } else if (lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
                    lw.ffn_up.type == uint32_t(GgmlType::Q4_K) &&
                    !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                    !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 &&
                    !lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16 &&
                    ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, M, FF, H, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, M);
                } else if (lw.ffn_gate.is_iq_t32 && lw.ffn_up.is_iq_t32 &&
                           M >= muse_iq_rocblas_min_m() &&
                           std::getenv("NEFON_NO_IQ_BF16_GU") == nullptr &&
                           ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
                               lw.ffn_gate.type, lw.ffn_gate.ptr,
                               lw.ffn_up.type, lw.ffn_up.ptr,
                               d_x_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_gate_),
                               M, FF, H, d_w_bf16_, w_bf16_elems_,
                               d_y_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_up_),
                               cublas_, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    linear_bf16_in(lw.ffn_down, reinterpret_cast<const __nv_bfloat16*>(d_ffn_gate_), d_res_, M);
                } else if (M > 16 &&
                           !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                           !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 &&
                           !lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16 &&
                           !lw.ffn_gate.is_iq_t32 && !lw.ffn_up.is_iq_t32 &&
                           ggml_q::launch_ggml_linear_gate_up_silu_bf16_in(
                               lw.ffn_gate.type, lw.ffn_gate.ptr,
                               lw.ffn_up.type, lw.ffn_up.ptr,
                               d_x_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_gate_),
                               M, FF, H, d_w_bf16_, w_bf16_elems_,
                               d_y_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_up_),
                               cublas_, stream_)) {
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    linear_bf16_in(lw.ffn_down, reinterpret_cast<const __nv_bfloat16*>(d_ffn_gate_), d_res_, M);
                } else {
                    linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                    linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
                    if (do_prof) cudaEventRecord(ev4, stream_);
                    const size_t n_ff = size_t(M) * size_t(FF);
                    mg_silu_mul_to_bf16_kernel<<<int((n_ff + 255) / 256), 256, 0, stream_>>>(
                        d_ffn_gate_, d_ffn_up_, d_x_bf16_, n_ff);
                    if (dn_wht_pf) launch_mg_fwht128_bf16_inplace(d_x_bf16_, M, FF, stream_);
                    linear_bf16_in(lw.ffn_down, d_x_bf16_, d_res_, M);
                }
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_res_add_norm_f16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                               d_exl3_x_f16_, M, H, cfg_.rms_norm_eps, stream_);
            __half* fg16 = reinterpret_cast<__half*>(d_ffn_gate_);
            __half* fu16 = reinterpret_cast<__half*>(d_ffn_up_);
            const int gu_bits = lw.ffn_gate.exl3.bits;
            if (M <= 16 && (gu_bits == 3 || gu_bits == 4 || gu_bits == 5 || gu_bits == 6) &&
                lw.ffn_up.exl3.bits == gu_bits && (FF & 127) == 0) {
                Exl3MultiProj6 gu_spec{};
                gu_spec.count = 2;
                gu_spec.w[0] = &lw.ffn_gate.exl3;
                gu_spec.w[1] = &lw.ffn_up.exl3;
                gu_spec.fuse_silu_mul_out = d_exl3_x_f16_;
                launch_exl3_multi_linear_kbit(d_exl3_x_f16_, d_exl3_scratch_, gu_spec, M, gu_bits, stream_);
            } else {
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_gate.exl3, nullptr, fg16, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_up.exl3, nullptr, fu16, M, stream_);
                launch_mg_silu_mul_f16_in(fg16, fu16, d_exl3_x_f16_, size_t(M) * size_t(FF), stream_);
            }
            if (do_prof) cudaEventRecord(ev4, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_down.exl3, d_res_, nullptr, M, stream_);
        } else {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_attn_norm, M, H, cfg_.rms_norm_eps, stream_);
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.ffn_gate, d_x_norm_, d_ffn_gate_, M);
            linear_f32(lw.ffn_up, d_x_norm_, d_ffn_up_, M);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
            linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
        }
        bool fused_interlayer = false;
        if (l + 1 < cfg_.num_layers && !is_exl3_ &&
            std::getenv("NEFON_NO_FUSED_INTERLAYER_NORM") == nullptr) {
            const auto& nlw = layers_[size_t(l + 1)];
            const bool next_qkv_packed = (nlw.wq.is_q4k_t16 || nlw.wq.is_q3_u16) &&
                                         (nlw.wgate.is_q4k_t16 || nlw.wgate.is_q3_u16) &&
                                         (nlw.wk.is_q4k_t16 || nlw.wk.is_q3_u16) &&
                                         (nlw.wv.is_q4k_t16 || nlw.wv.is_q3_u16);
            const int next_q8_max_m = next_qkv_packed ? 32 : 16;
            const bool next_q8in = ((M >= ((nlw.wq.is_q4k_t16 || nlw.wq.is_q3_u16) ? 1 : 2)) && M <= next_q8_max_m && (H & 255) == 0 &&
                                    nlw.wq.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wk.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wv.type == uint32_t(GgmlType::Q4_K) &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr);
            const bool next_iq_qkv = (!use_iq_bf16_prefill && M >= ((nlw.wq.is_iq_t32 || nlw.wgate.is_iq_t32) ? 1 : 2) && (H & 255) == 0 &&
                                      (ggml_q::supports_iq_linear_q8_in(nlw.wq.type) ||
                                       ggml_q::supports_iq_linear_q8_in(nlw.wgate.type)) &&
                                      std::getenv("NEFON_NO_Q8IN") == nullptr);
            const bool next_i8_prefill =
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
                (!next_q8in && !next_iq_qkv && M >= 64 &&
                 (H & 255) == 0 && (QD & 127) == 0 && (KVD & 127) == 0 &&
                 std::getenv("NEFON_NO_Q8IN") == nullptr &&
                 std::getenv("NEFON_INT8_PREFILL") != nullptr &&
                 std::getenv("NEFON_NO_INT8_PREFILL") == nullptr &&
                 (nlw.wq.is_q4k_t16 && nlw.wgate.is_q4k_t16 && nlw.wk.is_q4k_t16 && nlw.wv.is_q4k_t16 &&
                  nlw.wq.is_q4k_t16_kmaj && nlw.wgate.is_q4k_t16_kmaj && nlw.wk.is_q4k_t16_kmaj && nlw.wv.is_q4k_t16_kmaj &&
                  nlw.wq.is_q4k_uniform && nlw.wgate.is_q4k_uniform && nlw.wk.is_q4k_uniform && nlw.wv.is_q4k_uniform));
#else
                false;
#endif
            if (pre_i8_ready != nullptr && (next_q8in || next_iq_qkv || next_i8_prefill)) {
                const bool next_all_q3 = nlw.wq.is_q3_u16 && nlw.wgate.is_q3_u16 && nlw.wk.is_q3_u16 && nlw.wv.is_q3_u16;
                const bool next_mix_qwo_x128 = nlw.wq.is_q3_u16 && nlw.wgate.is_q3_u16 &&
                                               nlw.wk.is_q4k_t16 && nlw.wv.is_q4k_t16 &&
                                               nlw.wk.is_q4k_t16_kmaj && nlw.wv.is_q4k_t16_kmaj &&
                                               nlw.wk.is_q4k_uniform && nlw.wv.is_q4k_uniform;
                const bool next_x128 = next_i8_prefill || (next_q8in && allow_x128 &&
                                       (next_all_q3 || next_mix_qwo_x128 ||
                                        (nlw.wq.is_q4k_t16 && nlw.wgate.is_q4k_t16 && nlw.wk.is_q4k_t16 && nlw.wv.is_q4k_t16 &&
                                         nlw.wq.is_q4k_t16_kmaj &&
                                         nlw.wq.is_q4k_uniform && nlw.wgate.is_q4k_uniform && nlw.wk.is_q4k_uniform && nlw.wv.is_q4k_uniform)));
                launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_ffw_norm, nlw.attn_norm,
                                                  d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, next_x128);
                *pre_i8_ready = true;
                fused_interlayer = true;
            } else if (pre_bf16_ready != nullptr && M >= 16 && (H & 63) == 0 && !next_q8in && !next_iq_qkv) {
                launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_ffw_norm, nlw.attn_norm,
                                                    d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                *pre_bf16_ready = true;
                fused_interlayer = true;
            }
        }
        if (!fused_interlayer) {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_ffw_norm, M, H, cfg_.rms_norm_eps, stream_);
        }
        if (do_prof) {
            cudaEventRecord(ev5, stream_);
            cudaEventSynchronize(ev5);
            float d01 = 0, d12 = 0, d23 = 0, d34 = 0, d45 = 0;
            cudaEventElapsedTime(&d01, ev0, ev1);
            cudaEventElapsedTime(&d12, ev1, ev2);
            cudaEventElapsedTime(&d23, ev2, ev3);
            cudaEventElapsedTime(&d34, ev3, ev4);
            cudaEventElapsedTime(&d45, ev4, ev5);
            *prof_qkv += d01; *prof_attn += d12; *prof_wo += d23; *prof_ffn_gu += d34; *prof_ffn_dn += d45;
            if (std::getenv("NEFON_MUSE_PROFILE_LAYERS") != nullptr) {
                std::fprintf(stderr,
                    "  [L%02d] q=%-7s g=%-7s wo=%-7s fg=%-7s fu=%-7s fd=%-7s | qkv=%.3f attn=%.3f wo=%.3f gu=%.3f dn=%.3f\n",
                    l,
                    ggml_type_name(lw.wq.type), ggml_type_name(lw.wgate.type),
                    ggml_type_name(lw.wo.type), ggml_type_name(lw.ffn_gate.type),
                    ggml_type_name(lw.ffn_up.type), ggml_type_name(lw.ffn_down.type),
                    d01, d12, d23, d34, d45);
            }
        }
}

void MuseGlimmerEngine::verify_block_impl(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    float* h_logits_all,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out,
    int slot)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (B <= 0 || B > 32 || B > max_chunk_ || slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::verify_block: invalid block size or slot");
    }
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const bool want_topk = (h_topk_ids != nullptr && h_topk_vals != nullptr);
    int cur_slot_pos = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    if (fixed_frame_global_ && cur_slot_pos + B > fixed_frame_cfg_.frame_cap()) {
        compact_fixed_frame_slot(slot, B);
        cur_slot_pos = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    }

    auto run_out_proj = [&](bool allow_q8) {
        const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
        if (allow_q8 && w_output_.type == uint32_t(GgmlType::Q4_K) && (H & 255) == 0 &&
            (B <= 16 || w_output_.is_q4k_t16) &&
            std::getenv("NEFON_NO_Q8IN") == nullptr) {
            const bool out_x128 = w_output_.is_q4k_t16 && w_output_.is_q4k_t16_kmaj && w_output_.is_q4k_uniform &&
                                  (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls, out_x128);
            if (w_output_.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_, w_output_.is_q4k_t16_kmaj, w_output_.is_q4k_uniform, out_x128);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_);
            }
        } else if (allow_q8 && B >= (w_output_.is_iq_t32 ? 1 : 2) && B <= 16 && (H & 255) == 0 &&
                   std::getenv("NEFON_NO_Q8IN") == nullptr &&
                   ggml_q::supports_iq_linear_q8_in(w_output_.type)) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
            if (w_output_.is_iq_t32) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            } else {
                ggml_q::launch_ggml_iq_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            }
        } else {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, B, H, cfg_.rms_norm_eps, stream_);
            if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
                launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(B) * size_t(H), stream_);
            }
            output_logits_f32(d_x_norm_, B);
        }
        if (h_logits_all != nullptr && cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, B * logits_stride(), stream_);
        }
    };

    const bool use_tree = tree_mode_ && (B == 8 || B == 16 || B == 32) && (cur_slot_pos >= 64) &&
                          (!use_kvarn_global_ || ((cur_slot_pos & 127) + B < 128));

    if (use_m1_graph_ && B >= 4 && B <= 32 && h_logits_all == nullptr && h_argmax_all != nullptr &&
        cur_slot_pos >= 64 && cur_slot_pos + B <= max_seq_len_ &&
        (!use_kvarn_global_ || ((cur_slot_pos & 127) + B < 128))) {
        const int g_idx = (B <= 8) ? 0 : ((B <= 16) ? 1 : 2);
        cudaGraphExec_t& g_exec = use_tree
            ? (want_topk ? verify_topk_tree_graph_[g_idx] : verify_tree_graph_[g_idx])
            : (want_topk ? verify_topk_graph_[g_idx] : verify_graph_[g_idx]);
        float*& g_taps = use_tree
            ? (want_topk ? verify_topk_tree_taps_[g_idx] : verify_tree_graph_taps_[g_idx])
            : (want_topk ? verify_topk_taps_[g_idx] : verify_graph_taps_[g_idx]);
        int& g_b = use_tree
            ? (want_topk ? verify_topk_tree_b_[g_idx] : verify_tree_graph_b_[g_idx])
            : (want_topk ? verify_topk_b_[g_idx] : verify_graph_b_[g_idx]);
        int& g_slot = use_tree
            ? (want_topk ? verify_topk_tree_slot_[g_idx] : verify_tree_graph_slot_[g_idx])
            : (want_topk ? verify_topk_slot_[g_idx] : verify_graph_slot_[g_idx]);
        if (g_exec != nullptr && (g_taps != d_taps_out || g_b != B || g_slot != slot)) {
            (void)cudaGraphExecDestroy(g_exec);
            g_exec = nullptr;
        }
        int32_t stack_tok32[32];
        int32_t* tok32 = (h_pinned_verify_ != nullptr) ? h_pinned_verify_->tok_ids : stack_tok32;
        for (int i = 0; i < B; ++i) {
            int64_t t = h_tokens[i];
            if (slot == 0) history_ids_.push_back(t);
            if (size_t(slot) < slot_history_.size()) slot_history_[size_t(slot)].push_back(t);
            if (t < 0 || t >= V) t = 0;
            tok32[i] = static_cast<int32_t>(t);
        }
        const int32_t past = cur_slot_pos;
        const int32_t swa_past = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
            ? static_cast<int32_t>(slot_swa_pos_[size_t(slot)])
            : past;
        const int32_t* past_src = &past;
        const int32_t* swa_past_src = &swa_past;
        if (h_pinned_verify_ != nullptr) {
            h_pinned_verify_->cur_pos = past;
            h_pinned_verify_->swa_cur_pos = swa_past;
            past_src = &h_pinned_verify_->cur_pos;
            swa_past_src = &h_pinned_verify_->swa_cur_pos;
        }
        ensure_slot_pages(slot, past + B);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, past_src, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (fixed_frame_global_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_cur_pos_, swa_past_src, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }

        if (g_exec == nullptr) {
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            verify_tree_active_ = use_tree;
            forward_chunk(nullptr, B, false, nullptr, d_taps_out, kTapLayers, d_taps_out ? 5 : 0, slot, nullptr, d_cur_pos_);
            verify_tree_active_ = false;
            run_out_proj(true);
            if (want_topk) {
                launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
                if (cfg_.final_logit_softcapping > 0.0f) {
                    launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
                }
            } else {
                launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            g_taps = d_taps_out;
            g_b = B;
            g_slot = slot;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(g_exec, stream_));
        int32_t* dst_arg = (h_pinned_verify_ != nullptr) ? h_pinned_verify_->argmax : h_argmax_all;
        int32_t* dst_tki = (h_pinned_verify_ != nullptr) ? h_pinned_verify_->topk_ids : h_topk_ids;
        float*   dst_tkv = (h_pinned_verify_ != nullptr) ? h_pinned_verify_->topk_vals : h_topk_vals;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_arg, d_argmax_, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        if (want_topk) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_tki, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_tkv, d_topk_vals_, size_t(B) * 64ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (dst_arg != h_argmax_all) std::memcpy(h_argmax_all, dst_arg, size_t(B) * sizeof(int32_t));
        if (want_topk) {
            if (dst_tki != h_topk_ids) std::memcpy(h_topk_ids, dst_tki, size_t(B) * 64ULL * sizeof(int32_t));
            if (dst_tkv != h_topk_vals) std::memcpy(h_topk_vals, dst_tkv, size_t(B) * 64ULL * sizeof(float));
        }
        slot_pos_[size_t(slot)] = cur_slot_pos + B;
        if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
            slot_logical_pos_[size_t(slot)] += B;
        }
        if (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size()) {
            slot_swa_pos_[size_t(slot)] += B;
        }
        if (slot == 0) cur_pos_ = slot_pos_[0];
        return;
    }

    verify_tree_active_ = use_tree;
    forward_chunk(h_tokens, B, false, nullptr, d_taps_out, kTapLayers, d_taps_out ? 5 : 0, slot);
    if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot)] += B;
    }
    if (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size()) {
        slot_swa_pos_[size_t(slot)] += B;
    }
    verify_tree_active_ = false;
    const bool prof_out = (std::getenv("NEFON_MUSE_PROFILE") != nullptr);
    cudaEvent_t oev0 = nullptr, oev1 = nullptr, oev2 = nullptr;
    if (prof_out) {
        (void)cudaEventCreate(&oev0); (void)cudaEventCreate(&oev1); (void)cudaEventCreate(&oev2);
        (void)cudaEventRecord(oev0, stream_);
    }
    run_out_proj(B >= 4 && B <= 32);
    if (prof_out) (void)cudaEventRecord(oev1, stream_);

    if (want_topk) {
        launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
        }
        if (h_argmax_all != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_all, d_argmax_, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(B) * 64ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else if (h_logits_all != nullptr) {
        const int lstride = logits_stride();
        if (lstride != V && B > 1) {
            HF_CUDA_CHECK(cudaMemcpy2DAsync(h_logits_all, size_t(V) * sizeof(float),
                                            d_logits_, size_t(lstride) * sizeof(float),
                                            size_t(V) * sizeof(float), size_t(B),
                                            cudaMemcpyDeviceToHost, stream_));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_all, d_logits_, size_t(B) * size_t(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_argmax_all != nullptr) {
            for (int b = 0; b < B; ++b) {
                const float* row = h_logits_all + size_t(b) * size_t(V);
                int32_t best = 0;
                float bv = row[0];
                for (int i = 1; i < V; ++i) {
                    if (row[i] > bv) { bv = row[i]; best = i; }
                }
                h_argmax_all[b] = best;
            }
        }
    } else if (h_argmax_all != nullptr) {
        launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_all, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (prof_out) {
        (void)cudaEventRecord(oev2, stream_);
        (void)cudaEventSynchronize(oev2);
        float d_out = 0.f, d_arg = 0.f;
        (void)cudaEventElapsedTime(&d_out, oev0, oev1);
        (void)cudaEventElapsedTime(&d_arg, oev1, oev2);
        std::fprintf(stderr, "[VerifyOutProfile B=%d V=%d] out_proj=%.2fms argmax_d2h=%.2fms\n", B, V, d_out, d_arg);
        (void)cudaEventDestroy(oev0); (void)cudaEventDestroy(oev1); (void)cudaEventDestroy(oev2);
    }
}

void MuseGlimmerEngine::verify_block_topk64(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out,
    int slot)
{
    verify_block_impl(h_tokens, B, h_argmax_all, nullptr, h_topk_ids, h_topk_vals, d_taps_out, slot);
}

void MuseGlimmerEngine::verify_block(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    float* h_logits_all,
    float* d_taps_out,
    int slot)
{
    verify_block_impl(h_tokens, B, h_argmax_all, h_logits_all, nullptr, nullptr, d_taps_out, slot);
}

bool MuseGlimmerEngine::will_photon_compress(const int64_t* h_tokens, int num_tokens) const {
    if (!enable_photon_ || h_tokens == nullptr || num_tokens < photon_min_tokens_) {
        return false;
    }
    bool high_entropy = false;
    if (enable_photon_dsa_ && photon_compress_ < 2) {
        const int probe_s = std::min(256, num_tokens);
        const int probe_e = std::max(probe_s, num_tokens - std::min(2048, num_tokens / 4));
        const int probe_n = probe_e - probe_s;
        if (probe_n >= 256) {
            std::unordered_map<int64_t, int> probe_freq;
            probe_freq.reserve(static_cast<size_t>(probe_n));
            for (int i = probe_s; i < probe_e; ++i) {
                ++probe_freq[h_tokens[i]];
            }
            const float unique_ratio = static_cast<float>(probe_freq.size()) / static_cast<float>(probe_n);
            if (unique_ratio > 0.05f) {
                if (!fixed_frame_global_) return false;
                high_entropy = true;
            }
        }
    }
    const bool ff_adaptive_c = fixed_frame_global_ && !high_entropy && enable_photon_dsa_ &&
                               (std::getenv("NEFON_FF_NO_ADAPTIVE_C") == nullptr);
    const int C = (photon_compress_ >= 2) ? photon_compress_
                : ((fixed_frame_global_ && !ff_adaptive_c) ? 4
                : ((num_tokens >= 24576) ? 32 : (fixed_frame_global_ ? 4 : 8)));
    const int h_cfg = std::min(photon_head_tokens_, 512);
    const int t_cfg = std::max(photon_tail_tokens_, std::min(2048, std::max(256, num_tokens / 4)));
    const int head = std::min(h_cfg, num_tokens);
    const int tail = std::min(t_cfg, num_tokens - head);
    const int mid_raw = num_tokens - head - tail;
    const int mid_aligned = (mid_raw / C) * C;
    return mid_aligned >= 256;
}

int32_t MuseGlimmerEngine::prefill_slot(
    int slot, const int64_t* h_tokens, int num_tokens, float* h_logits_out,
    const int64_t* query_tail, int query_tail_len) {
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::prefill_slot: invalid slot");
    }
    if (num_tokens <= 0) return 0;

    if (enable_photon_ && num_tokens >= photon_min_tokens_) {
        bool has_visual_overlap = false;
        if (slot < static_cast<int>(slot_visual_spans_.size()) &&
            !slot_visual_spans_[static_cast<size_t>(slot)].empty()) {
            const int raw_base = static_cast<int>(slot_history_[static_cast<size_t>(slot)].size());
            const int raw_end  = raw_base + num_tokens;
            for (const auto& sp : slot_visual_spans_[static_cast<size_t>(slot)]) {
                if (sp.num_tokens > 0 && sp.token_offset < raw_end && (sp.token_offset + sp.num_tokens) > raw_base) {
                    has_visual_overlap = true;
                    break;
                }
            }
        }
        bool run_photon = fixed_frame_global_ ? true : !has_visual_overlap;
        bool dense_large = false;
        bool high_entropy = false;
        std::unordered_map<int64_t, int> probe_freq;
        if (enable_photon_dsa_ && photon_compress_ < 2) {
            const int probe_s = std::min(256, num_tokens);
            const int probe_e = std::max(probe_s, num_tokens - std::min(2048, num_tokens / 4));
            const int probe_n = probe_e - probe_s;
            if (probe_n >= 256) {
                probe_freq.reserve(static_cast<size_t>(probe_n));
                for (int i = probe_s; i < probe_e; ++i) {
                    ++probe_freq[h_tokens[i]];
                }
                const float unique_ratio = static_cast<float>(probe_freq.size()) / static_cast<float>(probe_n);
                if (unique_ratio > 0.05f) {
                    if (fixed_frame_global_) {
                        high_entropy = true;
                    } else {
                        run_photon = false;
                    }
                }
            }
        }

        const bool ff_adaptive_c = fixed_frame_global_ && !high_entropy && enable_photon_dsa_ &&
                                   (std::getenv("NEFON_FF_NO_ADAPTIVE_C") == nullptr);
        const int C = (photon_compress_ >= 2) ? photon_compress_
                    : ((fixed_frame_global_ && !ff_adaptive_c) ? 4
                    : (dense_large ? ((num_tokens >= 49152) ? 16 : 8)
                                   : ((num_tokens >= 24576) ? 32 : (fixed_frame_global_ ? 4 : 8))));
        const int cap_head = dense_large ? 1024 : 512;
        const int min_ff_tail = fixed_frame_global_ ? 1024 : 256;
        const int max_ff_tail = fixed_frame_global_
            ? std::min(4096, std::max(2048, fixed_frame_cfg_.window_cap / 2))
            : 2048;
        const int cap_tail = dense_large ? 4096 : std::min(max_ff_tail, std::max(min_ff_tail, num_tokens / 4));
        const int h_cfg = dense_large ? std::max(photon_head_tokens_, cap_head) : std::min(photon_head_tokens_, cap_head);
        const int t_cfg = std::max(photon_tail_tokens_, cap_tail);
        const int head = std::min(h_cfg, num_tokens);
        const int tail = std::min(t_cfg, num_tokens - head);
        const int mid_raw = num_tokens - head - tail;
        const int mid_aligned = (mid_raw / C) * C;
        const int rem_tail = num_tokens - head - mid_aligned;
        if (run_photon && mid_aligned >= 256) {
            std::unordered_map<int64_t, int> freq;
            std::vector<uint8_t> is_salient;
            const int n_win = mid_aligned / C;
            if (enable_photon_dsa_) {
                freq.reserve(static_cast<size_t>(mid_aligned));
                for (int i = 0; i < mid_aligned; ++i) {
                    ++freq[h_tokens[head + i]];
                }
                is_salient.assign(static_cast<size_t>(n_win), 0);
                // Group into contiguous macro-blocks (256-tok for dense_large, 128-tok otherwise)
                // so we preserve up to 1024 salient tokens without fragmenting forward_chunk.
                const int group_wins = dense_large ? std::max(1, 256 / C) : std::max(1, 128 / C);
                const int n_groups = (n_win + group_wins - 1) / group_wins;
                const int max_groups = dense_large ? std::min(8, std::max(2, n_groups / 8)) : std::min(8, std::max(2, n_groups / 8));
                std::unordered_set<int64_t> query_toks;
                if (std::getenv("NEFON_NO_PHOTON_QUERY_BOOST") == nullptr) {
                    const int64_t* q_src = (query_tail != nullptr && query_tail_len > 0) ? query_tail : h_tokens;
                    const int q_total = (query_tail != nullptr && query_tail_len > 0) ? query_tail_len : num_tokens;
                    const int q_take = std::min(256, q_total);
                    query_toks.reserve(static_cast<size_t>(q_take));
                    for (int qi = q_total - q_take; qi < q_total; ++qi) {
                        query_toks.insert(q_src[qi]);
                    }
                }
                std::vector<std::pair<float, int>> scored;
                scored.reserve(static_cast<size_t>(n_groups));
                for (int g = 0; g < n_groups; ++g) {
                    const int w0 = g * group_wins;
                    const int w1 = std::min(n_win, w0 + group_wins);
                    float score = 0.0f;
                    for (int w = w0; w < w1; ++w) {
                        for (int j = 0; j < C; ++j) {
                            const int64_t tok = h_tokens[head + w * C + j];
                            const int f = freq[tok];
                            if (f <= 2) {
                                score += 1.0f / static_cast<float>(f);
                            } else if (f <= 8) {
                                score += 0.1f / static_cast<float>(f);
                            }
                            if (f <= 4 && !query_toks.empty() && query_toks.count(tok) != 0) {
                                score += 6.0f / static_cast<float>(f);
                            }
                        }
                    }
                    if (score > 0.0f) {
                        score += 1e-4f * static_cast<float>(g) / static_cast<float>(std::max(1, n_groups));
                        scored.emplace_back(score, g);
                    }
                }
                const size_t keep = std::min(static_cast<size_t>(max_groups), scored.size());
                std::vector<int> chosen_groups;
                if (hf::photon_bm25_mmr_enabled() && n_groups > 0 && num_tokens > 0) {
                    const int64_t* q_src = (query_tail != nullptr && query_tail_len > 0) ? query_tail : h_tokens;
                    const int q_total = (query_tail != nullptr && query_tail_len > 0) ? query_tail_len : num_tokens;
                    const int q_take = std::min(256, q_total);
                    std::vector<hf::LexicalSpan> g_spans;
                    g_spans.reserve(static_cast<size_t>(n_groups));
                    std::vector<float> rarity_prior(static_cast<size_t>(n_groups), 0.0f);
                    for (const auto& sc_g : scored) {
                        if (sc_g.second >= 0 && sc_g.second < n_groups) {
                            rarity_prior[static_cast<size_t>(sc_g.second)] = sc_g.first;
                        }
                    }
                    for (int g = 0; g < n_groups; ++g) {
                        const int w0 = g * group_wins;
                        const int w1 = std::min(n_win, w0 + group_wins);
                        g_spans.push_back({
                            head + w0 * C,
                            head + w1 * C,
                            0.15f * rarity_prior[static_cast<size_t>(g)]
                        });
                    }
                    hf::LexicalScoreConfig lcfg;
                    lcfg.intent_tail_len = std::min(128, q_take);
                    lcfg.rare_entity_df_cap = 3;
                    lcfg.max_starved_lifts = std::max(2, max_groups / 2);
                    lcfg.min_score = 1e-4f;
                    chosen_groups = hf::select_spans_bm25_mmr(
                        h_tokens, num_tokens, g_spans,
                        q_src + (q_total - q_take), q_take,
                        max_groups, lcfg);
                }
                if (chosen_groups.empty() && keep > 0) {
                    std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(keep), scored.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    chosen_groups.reserve(keep);
                    for (size_t k = 0; k < keep; ++k) {
                        chosen_groups.push_back(scored[k].second);
                    }
                }
                for (int g : chosen_groups) {
                    // Include a +/- 1-window halo around each salient macro-block so identifiers
                    // or sentences straddling a 128-token boundary are never sliced in half.
                    const int w0 = std::max(0, g * group_wins - 1);
                    const int w1 = std::min(n_win, (g + 1) * group_wins + 1);
                    for (int w = w0; w < w1; ++w) {
                        is_salient[static_cast<size_t>(w)] = 1;
                    }
                }
                if (slot >= 0 && slot < static_cast<int>(slot_pinned_exact_ranges_.size()) &&
                    !slot_pinned_exact_ranges_[static_cast<size_t>(slot)].empty()) {
                    const int raw_base_pin = static_cast<int>(slot_history_[size_t(slot)].size());
                    const int mid_raw_b = raw_base_pin + head;
                    const int mid_raw_e = mid_raw_b + mid_aligned;
                    for (const auto& iv : slot_pinned_exact_ranges_[static_cast<size_t>(slot)]) {
                        if (iv.second <= mid_raw_b || iv.first >= mid_raw_e) continue;
                        const int w0 = std::max(0, (iv.first - mid_raw_b) / C);
                        const int w1 = std::min(n_win, (iv.second - mid_raw_b + C - 1) / C);
                        for (int w = w0; w < w1; ++w) {
                            is_salient[static_cast<size_t>(w)] = 1;
                        }
                    }
                    slot_pinned_exact_ranges_[static_cast<size_t>(slot)].clear();
                }
                // Preserve any visual token spans at full 1x resolution (never pool image patches).
                if (slot >= 0 && slot < static_cast<int>(slot_visual_spans_.size()) &&
                    !slot_visual_spans_[static_cast<size_t>(slot)].empty()) {
                    const int raw_base_vis = static_cast<int>(slot_history_[size_t(slot)].size());
                    const int mid_raw_b = raw_base_vis + head;
                    const int mid_raw_e = mid_raw_b + mid_aligned;
                    for (const auto& sp : slot_visual_spans_[static_cast<size_t>(slot)]) {
                        if (sp.num_tokens <= 0) continue;
                        const int sb = std::max(mid_raw_b, sp.token_offset);
                        const int se = std::min(mid_raw_e, sp.token_offset + sp.num_tokens);
                        if (sb >= se) continue;
                        const int w0 = std::max(0, (sb - mid_raw_b) / C - 1);
                        const int w1 = std::min(n_win, (se - mid_raw_b + C - 1) / C + 1);
                        for (int w = w0; w < w1; ++w) {
                            is_salient[static_cast<size_t>(w)] = 1;
                        }
                    }
                }
            }
                const int photon_raw_base = static_cast<int>(slot_history_[size_t(slot)].size());
                if (slot == 0 && last_prefill_compressed_from_ < 0) {
                    last_prefill_compressed_from_ = static_cast<int>(history_ids_.size()) + head;
                }
                slot_history_[size_t(slot)].insert(slot_history_[size_t(slot)].end(), h_tokens, h_tokens + num_tokens);
                if (slot == 0) {
                    history_ids_.insert(history_ids_.end(), h_tokens, h_tokens + num_tokens);
                }
                struct SuppressGuard {
                    bool& f;
                    int& vis_ov;
                    SuppressGuard(bool& flag, int& ov) : f(flag), vis_ov(ov) { f = true; }
                    ~SuppressGuard() { f = false; vis_ov = -1; }
                } suppress_guard(suppress_history_, visual_raw_base_override_);

                const int ff_cap = fixed_frame_cfg_.frame_cap();
                const int max_ff_step = fixed_frame_global_
                    ? std::min(dense_chunk_, std::max(fixed_frame_cfg_.bridge_cap, (ff_cap - fixed_frame_cfg_.tail_start()) / 2))
                    : max_chunk_;

                auto run_dense_span = [&](const int64_t* ptr, int len, int raw_pos, bool want_last_logits, float* logits_dst) -> int32_t {
                    int32_t tok_out = 0;
                    for (int off = 0; off < len; ) {
                        int c = std::min(fixed_frame_global_ ? max_ff_step : max_chunk_, len - off);
                        if (fixed_frame_global_) {
                            if (slot_pos_[size_t(slot)] + c > ff_cap) {
                                compact_fixed_frame_slot(slot, c);
                            }
                            const int free_room = std::max(1, ff_cap - slot_pos_[size_t(slot)]);
                            c = std::min(c, free_room);
                        }
                        const bool sub_last = want_last_logits && (off + c == len);
                        visual_raw_base_override_ = raw_pos + off;
                        tok_out = forward_chunk(ptr + off, c, sub_last, sub_last ? logits_dst : nullptr,
                                                nullptr, nullptr, 0, slot, nullptr);
                        visual_raw_base_override_ = -1;
                        if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
                            slot_logical_pos_[size_t(slot)] += c;
                        }
                        if (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size()) {
                            slot_swa_pos_[size_t(slot)] += c;
                        }
                        off += c;
                        if (prefill_progress_cb_) {
                            prefill_progress_cb_(static_cast<int64_t>(raw_pos + off));
                        }
                    }
                    return tok_out;
                };

                auto sync_l02_pos = [&]() {
                    slot_photon_l02_pos_[size_t(slot)] = (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size())
                        ? static_cast<int>(slot_swa_pos_[size_t(slot)])
                        : slot_pos_[size_t(slot)];
                };

                sync_l02_pos();
                (void)run_dense_span(h_tokens, head, photon_raw_base, false, nullptr);
                sync_l02_pos();
                const int photon_buf_cap = std::max(
                    1, std::min(512, static_cast<int>(
                        size_t(std::max(32, max_batch_slots_)) * size_t(logits_stride()) / size_t(cfg_.hidden_size))));
                const int max_wins_chunk = fixed_frame_global_
                    ? std::min({max_chunk_, photon_buf_cap, max_ff_step})
                    : std::min(max_chunk_, photon_buf_cap);
                if (enable_photon_dsa_) {
                    int w = 0;
                    while (w < n_win) {
                        if (is_salient[static_cast<size_t>(w)]) {
                            int w_end = w + 1;
                            while (w_end < n_win && is_salient[static_cast<size_t>(w_end)]) ++w_end;
                            const int tok_start = head + w * C;
                            const int tok_len = (w_end - w) * C;
                            (void)run_dense_span(h_tokens + tok_start, tok_len, photon_raw_base + tok_start, false, nullptr);
                            sync_l02_pos();
                            w = w_end;
                        } else {
                            int w_end = w + 1;
                            while (w_end < n_win && !is_salient[static_cast<size_t>(w_end)]) ++w_end;
                            const int run_wins = w_end - w;
                            if (size_t(slot) < slot_bloom_spill_.size()) {
                                slot_bloom_spill_[size_t(slot)].add_compressed_range(
                                    photon_raw_base + head + w * C,
                                    photon_raw_base + head + w_end * C);
                            }
                            if (size_t(slot) < slot_photon_compressed_end_.size()) {
                                slot_photon_compressed_end_[size_t(slot)] = std::max(
                                    slot_photon_compressed_end_[size_t(slot)],
                                    photon_raw_base + head + w_end * C);
                            }
                            for (int wo = 0; wo < run_wins; wo += max_wins_chunk) {
                                const int wc = std::min(max_wins_chunk, run_wins - wo);
                                if (fixed_frame_global_ && slot_pos_[size_t(slot)] + wc > ff_cap) {
                                    compact_fixed_frame_slot(slot, wc);
                                }
                                forward_photon_chunk(h_tokens + head + (w + wo) * C, wc, C, slot);
                                if (prefill_progress_cb_) {
                                    prefill_progress_cb_(static_cast<int64_t>(photon_raw_base + head + (w + wo + wc) * C));
                                }
                            }
                            w = w_end;
                        }
                        if (cancel_check_ && cancel_check_()) return 0;
                    }
                } else {
                    if (size_t(slot) < slot_bloom_spill_.size()) {
                        slot_bloom_spill_[size_t(slot)].add_compressed_range(
                            photon_raw_base + head,
                            photon_raw_base + head + mid_aligned);
                    }
                    if (size_t(slot) < slot_photon_compressed_end_.size()) {
                        slot_photon_compressed_end_[size_t(slot)] = std::max(
                            slot_photon_compressed_end_[size_t(slot)],
                            photon_raw_base + head + mid_aligned);
                    }
                    for (int off = 0; off < mid_aligned; ) {
                        const int wc = std::min(max_wins_chunk, (mid_aligned - off) / C);
                        if (fixed_frame_global_ && slot_pos_[size_t(slot)] + wc > ff_cap) {
                            compact_fixed_frame_slot(slot, wc);
                        }
                        forward_photon_chunk(h_tokens + head + off, wc, C, slot);
                        off += wc * C;
                        if (prefill_progress_cb_) {
                            prefill_progress_cb_(static_cast<int64_t>(photon_raw_base + head + off));
                        }
                        if (cancel_check_ && cancel_check_()) return 0;
                    }
                }
                int32_t last_tok = 0;
                if (fixed_frame_global_) {
                    last_tok = run_dense_span(
                        h_tokens + head + mid_aligned, rem_tail,
                        photon_raw_base + head + mid_aligned, true, h_logits_out);
                } else {
                    const int slot_cur_p = slot_pos_[size_t(slot)];
                    const int rem_aligned = use_kvarn_global_
                        ? (((slot_cur_p + rem_tail) & ~127) - slot_cur_p)
                        : 0;
                    for (int off = 0; off < rem_tail; ) {
                        int c = std::min(max_chunk_, rem_tail - off);
                        if (rem_aligned > 0 && off < rem_aligned && off + c > rem_aligned) {
                            c = rem_aligned - off;
                        }
                        const bool is_last = (off + c == rem_tail);
                        last_tok = forward_chunk(h_tokens + head + mid_aligned + off, c, is_last, is_last ? h_logits_out : nullptr,
                                                 nullptr, nullptr, 0, slot, nullptr);
                        off += c;
                        if (prefill_progress_cb_) {
                            prefill_progress_cb_(static_cast<int64_t>(photon_raw_base + head + mid_aligned + off));
                        }
                        if (rem_aligned > 0 && off == rem_aligned && off < rem_tail) {
                            save_slot_prefill_checkpoint(slot);
                        }
                    }
                }
                return last_tok;
        }
    }

    if (fixed_frame_global_) {
        int32_t last_tok = 0;
        const int fcap = fixed_frame_cfg_.frame_cap();
        const int max_ff_step = std::min(
            dense_chunk_,
            std::max(fixed_frame_cfg_.bridge_cap, (fcap - fixed_frame_cfg_.tail_start()) / 2));
        int offset = 0;
        while (offset < num_tokens) {
            const int rem = num_tokens - offset;
            const int step_cap = (rem > fixed_frame_cfg_.window_cap)
                ? max_ff_step
                : std::min(dense_chunk_, std::max(1, fixed_frame_cfg_.bridge_cap));
            int chunk = std::min(rem, step_cap);
            if (slot_pos_[size_t(slot)] + chunk > fcap) {
                compact_fixed_frame_slot(slot, chunk);
            }
            const int free_room = std::max(1, fcap - slot_pos_[size_t(slot)]);
            chunk = std::min(chunk, free_room);
            const bool is_last = (offset + chunk == num_tokens);
            last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                     nullptr, nullptr, 0, slot, nullptr);
            slot_logical_pos_[size_t(slot)] += chunk;
            if (size_t(slot) < slot_swa_pos_.size()) slot_swa_pos_[size_t(slot)] += chunk;
            offset += chunk;
            if (prefill_progress_cb_) {
                prefill_progress_cb_(static_cast<int64_t>(slot_history_[size_t(slot)].size()));
            }
            if (!is_last && cancel_check_ && cancel_check_()) {
                return 0;
            }
        }
        return last_tok;
    }

    int32_t last_tok = 0;
    const int slot_cur_p = slot_pos_[size_t(slot)];
    const int aligned_end = use_kvarn_global_
        ? (((slot_cur_p + num_tokens) & ~127) - slot_cur_p)
        : 0;
    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(dense_chunk_, num_tokens - offset);
        if (aligned_end > 0 && offset < aligned_end && offset + chunk > aligned_end) {
            chunk = aligned_end - offset;
        }
        const bool is_last = (offset + chunk == num_tokens);
        last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                 nullptr, nullptr, 0, slot, nullptr);
        offset += chunk;
        if (prefill_progress_cb_) {
            prefill_progress_cb_(static_cast<int64_t>(slot_history_[size_t(slot)].size()));
        }
        if (aligned_end > 0 && offset == aligned_end && offset < num_tokens) {
            save_slot_prefill_checkpoint(slot);
        }
        if (!is_last && cancel_check_ && cancel_check_()) {
            return 0;
        }
    }
    return last_tok;
}

int32_t MuseGlimmerEngine::prefill_slot_chunk(
    int slot, const int64_t* h_tokens, int chunk_len, bool is_last,
    float* h_logits_out,
    float* d_taps_out,
    const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_subchunk)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::prefill_slot_chunk: invalid slot");
    }
    if (chunk_len <= 0) return 0;
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    int32_t last_tok = 0;
    int offset = 0;
    while (offset < chunk_len) {
        int c = std::min(dense_chunk_, chunk_len - offset);
        if (fixed_frame_global_) {
            const int fcap = fixed_frame_cfg_.frame_cap();
            const int max_ff_step = std::min(
                dense_chunk_,
                std::max(fixed_frame_cfg_.bridge_cap, (fcap - fixed_frame_cfg_.tail_start()) / 2));
            const int step_cap = (!is_last || (chunk_len - offset) > fixed_frame_cfg_.window_cap)
                ? max_ff_step
                : std::min(dense_chunk_, std::max(1, fixed_frame_cfg_.bridge_cap));
            int want = std::min(c, step_cap);
            if (slot_pos_[size_t(slot)] + want > fcap) {
                compact_fixed_frame_slot(slot, want);
            }
            const int free_room = std::max(1, fcap - slot_pos_[size_t(slot)]);
            c = std::min(want, free_room);
        }
        const bool sub_last = is_last && (offset + c == chunk_len);
        const int past = slot_pos_[size_t(slot)];
        const int64_t lpast = (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size())
                                  ? slot_logical_pos_[size_t(slot)]
                                  : static_cast<int64_t>(past);
        last_tok = forward_chunk(h_tokens + offset, c, sub_last, sub_last ? h_logits_out : nullptr,
                                 d_taps_out, d_taps_out ? kTapLayers : nullptr, d_taps_out ? 5 : 0,
                                 slot, nullptr);
        if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
            slot_logical_pos_[size_t(slot)] += c;
        }
        if (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size()) {
            slot_swa_pos_[size_t(slot)] += c;
        }
        if (d_taps_out && on_subchunk) {
            on_subchunk(static_cast<int>(lpast), c, d_taps_out);
        }
        offset += c;
    }
    return last_tok;
}

void MuseGlimmerEngine::batched_decode_step(
    const int* h_slots,
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_out,
    float* h_logits_out,
    float* d_taps_out)
{
    batched_decode_step_impl(h_slots, h_tokens, B, h_argmax_out, h_logits_out, nullptr, nullptr, d_taps_out);
}

void MuseGlimmerEngine::batched_decode_step_topk64(
    const int* h_slots,
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_out,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out)
{
    batched_decode_step_impl(h_slots, h_tokens, B, h_argmax_out, nullptr, h_topk_ids, h_topk_vals, d_taps_out);
}

void MuseGlimmerEngine::batched_decode_step_impl(
    const int* h_slots,
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_out,
    float* h_logits_out,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (B <= 0 || B > max_batch_slots_ || B > max_chunk_) {
        throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid batch size");
    }
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const bool want_topk = (h_topk_ids != nullptr && h_topk_vals != nullptr);

    const bool use_q4k_out = (B >= 4 && B <= 16 && w_output_.type == uint32_t(GgmlType::Q4_K) &&
                              (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    const bool use_iq_out  = (!is_exl3_ && B >= 2 && B <= 16 && (H & 255) == 0 &&
                              std::getenv("NEFON_NO_Q8IN") == nullptr &&
                              ggml_q::supports_iq_linear_q8_in(w_output_.type));
    auto run_batched_out_proj = [&]() {
        const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
        if (use_q4k_out) {
            const bool out_x128 = w_output_.is_q4k_t16 && w_output_.is_q4k_t16_kmaj && w_output_.is_q4k_uniform &&
                                  (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls, out_x128);
            if (w_output_.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_, w_output_.is_q4k_t16_kmaj, w_output_.is_q4k_uniform, out_x128);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_);
            }
        } else if (use_iq_out) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
            if (w_output_.is_iq_t32) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            } else {
                ggml_q::launch_ggml_iq_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            }
        } else {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, B, H, cfg_.rms_norm_eps, stream_);
            if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
                launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(B) * size_t(H), stream_);
            }
            output_logits_f32(d_x_norm_, B);
        }
    };

    if (fixed_frame_global_) {
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            if (s >= 0 && s < max_batch_slots_ && slot_pos_[size_t(s)] + 1 > fixed_frame_cfg_.frame_cap()) {
                compact_fixed_frame_slot(s, 1);
            }
        }
    }
    bool any_kvarn_boundary = false;
    if (use_kvarn_global_) {
        for (int m = 0; m < B; ++m) {
            if ((slot_pos_[size_t(h_slots[m])] & 127) == 127) {
                any_kvarn_boundary = true;
                break;
            }
        }
    }

    if (use_m1_graph_ && B >= 1 && B <= 16 && h_logits_out == nullptr &&
        (want_topk || h_argmax_out != nullptr) && !any_kvarn_boundary) {
        int32_t tok32[16];
        int32_t bslots[16];
        int32_t bpos[16];
        int32_t swa_bpos[16];
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            if (s < 0 || s >= max_batch_slots_ || slot_pos_[size_t(s)] + 1 > max_seq_len_) {
                throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid slot or overflow");
            }
            int64_t t = h_tokens[m];
            if (t < 0 || t >= V) t = 0;
            tok32[m]  = static_cast<int32_t>(t);
            bslots[m] = s;
            bpos[m]   = slot_pos_[size_t(s)];
            swa_bpos[m] = (fixed_frame_global_ && size_t(s) < slot_swa_pos_.size())
                ? static_cast<int32_t>(slot_swa_pos_[size_t(s)])
                : slot_pos_[size_t(s)];
            if (!suppress_history_) {
                slot_history_[size_t(s)].push_back(t);
                if (s == 0) history_ids_.push_back(t);
            }
            ensure_slot_pages(s, bpos[m] + 1);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, bslots, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, bpos, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (fixed_frame_global_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_batch_pos_, swa_bpos, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }

        cudaGraphExec_t& g_exec = want_topk ? batched_graphs_topk_[B] : batched_graphs_[B];
        float*& g_taps = want_topk ? batched_graph_topk_taps_[B] : batched_graph_taps_[B];
        if (g_exec != nullptr && g_taps != d_taps_out) {
            (void)cudaGraphExecDestroy(g_exec);
            g_exec = nullptr;
            g_taps = nullptr;
        }
        if (g_exec == nullptr) {
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_chunk(nullptr, B, false, nullptr,
                          d_taps_out, d_taps_out ? kTapLayers : nullptr, d_taps_out ? 5 : 0,
                          0, h_slots, d_cur_pos_);
            run_batched_out_proj();
            if (want_topk) {
                launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
                if (cfg_.final_logit_softcapping > 0.0f) {
                    launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
                }
            } else {
                launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            g_taps = d_taps_out;
        }
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            slot_pos_[size_t(s)] += 1;
            if (fixed_frame_global_ && size_t(s) < slot_logical_pos_.size()) {
                slot_logical_pos_[size_t(s)] += 1;
            }
            if (fixed_frame_global_ && size_t(s) < slot_swa_pos_.size()) {
                slot_swa_pos_[size_t(s)] += 1;
            }
            if (s == 0) cur_pos_ = slot_pos_[0];
        }
        HF_CUDA_CHECK(cudaGraphLaunch(g_exec, stream_));
        if (h_argmax_out != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(B) * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        if (want_topk) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(B) * 64ULL * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }

    forward_chunk(h_tokens, B, false, nullptr,
                  d_taps_out, d_taps_out ? kTapLayers : nullptr, d_taps_out ? 5 : 0,
                  0, h_slots);
    if (fixed_frame_global_) {
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            if (size_t(s) < slot_logical_pos_.size()) slot_logical_pos_[size_t(s)] += 1;
            if (size_t(s) < slot_swa_pos_.size()) slot_swa_pos_[size_t(s)] += 1;
        }
    }
    run_batched_out_proj();

    if (want_topk) {
        launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
        }
        if (h_argmax_out != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(B) * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(B) * 64ULL * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else if (h_logits_out != nullptr) {
        const int lstride = logits_stride();
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, B * lstride, stream_);
        }
        if (lstride != V && B > 1) {
            HF_CUDA_CHECK(cudaMemcpy2DAsync(h_logits_out, size_t(V) * sizeof(float),
                                            d_logits_, size_t(lstride) * sizeof(float),
                                            size_t(V) * sizeof(float), size_t(B),
                                            cudaMemcpyDeviceToHost, stream_));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, size_t(B) * size_t(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_argmax_out != nullptr) {
            for (int b = 0; b < B; ++b) {
                const float* row = h_logits_out + size_t(b) * size_t(V);
                int32_t best = 0;
                float bv = row[0];
                for (int i = 1; i < V; ++i) {
                    if (row[i] > bv) { bv = row[i]; best = i; }
                }
                h_argmax_out[b] = best;
            }
        }
    } else if (h_argmax_out != nullptr) {
        launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void MuseGlimmerEngine::batched_verify_step(
    const int* h_slots,
    const int* h_pos,
    const int64_t* h_tokens,
    int M,
    int32_t* h_argmax_out,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (M <= 0 || M > 16 || M > max_chunk_) {
        throw std::runtime_error("MuseGlimmerEngine::batched_verify_step: invalid M");
    }
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const bool want_topk = (h_topk_ids != nullptr && h_topk_vals != nullptr);

    int32_t tok32[16];
    int32_t bslots[16];
    int32_t bpos[16];
    int32_t swa_bpos[16];
    for (int m = 0; m < M; ++m) {
        const int s = h_slots[m];
        const int p = h_pos[m];
        if (s < 0 || s >= max_batch_slots_ || p < 0 || p + 1 > max_seq_len_) {
            throw std::runtime_error("MuseGlimmerEngine::batched_verify_step: invalid slot/pos");
        }
        int64_t t = h_tokens[m];
        if (t < 0 || t >= V) t = 0;
        tok32[m]  = static_cast<int32_t>(t);
        bslots[m] = s;
        bpos[m]   = p;
        swa_bpos[m] = (fixed_frame_global_ && size_t(s) < slot_swa_pos_.size())
            ? static_cast<int32_t>(slot_swa_pos_[size_t(s)] + static_cast<int64_t>(p - slot_pos_[size_t(s)]))
            : p;
        ensure_slot_pages(s, p + 1);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, bslots, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, bpos, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (fixed_frame_global_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_batch_pos_, swa_bpos, size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    const bool use_q4k_out = (M >= 4 && M <= 16 && w_output_.type == uint32_t(GgmlType::Q4_K) &&
                              (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    const bool use_iq_out  = (!is_exl3_ && M >= 2 && M <= 16 && (H & 255) == 0 &&
                              std::getenv("NEFON_NO_Q8IN") == nullptr &&
                              ggml_q::supports_iq_linear_q8_in(w_output_.type));
    auto run_batched_out_proj = [&]() {
        const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
        if (use_q4k_out) {
            const bool out_x128 = w_output_.is_q4k_t16 && w_output_.is_q4k_t16_kmaj && w_output_.is_q4k_uniform &&
                                  (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, ls, out_x128);
            if (w_output_.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, M, V, H, stream_, w_output_.is_q4k_t16_kmaj, w_output_.is_q4k_uniform, out_x128);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, M, V, H, stream_);
            }
        } else if (use_iq_out) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_, ls);
            if (w_output_.is_iq_t32) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, M, V, H, stream_);
            } else {
                ggml_q::launch_ggml_iq_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, M, V, H, stream_);
            }
        } else {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
                launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(M) * size_t(H), stream_);
            }
            output_logits_f32(d_x_norm_, M);
        }
    };

    if (use_m1_graph_) {
        cudaGraphExec_t& g_exec = want_topk ? batched_graphs_topk_[M] : batched_graphs_[M];
        float*& g_taps = want_topk ? batched_graph_topk_taps_[M] : batched_graph_taps_[M];
        if (g_exec != nullptr && g_taps != d_taps_out) {
            (void)cudaGraphExecDestroy(g_exec);
            g_exec = nullptr;
            g_taps = nullptr;
        }
        if (g_exec == nullptr) {
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_chunk(nullptr, M, false, nullptr,
                          d_taps_out, d_taps_out ? kTapLayers : nullptr, d_taps_out ? 5 : 0,
                          0, h_slots, d_cur_pos_);
            run_batched_out_proj();
            if (want_topk) {
                launch_mg_topk64_rows_f32(d_logits_, M, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
                if (cfg_.final_logit_softcapping > 0.0f) {
                    launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, M * 64, stream_);
                }
            } else {
                launch_mg_argmax_rows_f32(d_logits_, M, V, d_argmax_, stream_, logits_stride());
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            g_taps = d_taps_out;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(g_exec, stream_));
    } else {
        forward_chunk(nullptr, M, false, nullptr,
                      d_taps_out, d_taps_out ? kTapLayers : nullptr, d_taps_out ? 5 : 0,
                      0, h_slots, d_cur_pos_);
        run_batched_out_proj();
        if (want_topk) {
            launch_mg_topk64_rows_f32(d_logits_, M, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
            if (cfg_.final_logit_softcapping > 0.0f) {
                launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, M * 64, stream_);
            }
        } else {
            launch_mg_argmax_rows_f32(d_logits_, M, V, d_argmax_, stream_, logits_stride());
        }
    }
    if (h_argmax_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(M) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
    }
    if (want_topk) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(M) * 64ULL * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(M) * 64ULL * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::commit_slot_tokens(int slot, const int64_t* tokens, int count) {
    if (slot < 0 || slot >= max_batch_slots_ || count <= 0) return;
    if (!suppress_history_ && tokens != nullptr) {
        auto& sh = slot_history_[size_t(slot)];
        for (int i = 0; i < count; ++i) {
            sh.push_back(tokens[i]);
            if (slot == 0) history_ids_.push_back(tokens[i]);
        }
    }
    slot_pos_[size_t(slot)] += count;
    if (fixed_frame_global_ && size_t(slot) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot)] += count;
    }
    if (fixed_frame_global_ && size_t(slot) < slot_swa_pos_.size()) {
        slot_swa_pos_[size_t(slot)] += count;
    }
    if (slot == 0) cur_pos_ = slot_pos_[0];
}

int32_t MuseGlimmerEngine::prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out) {
    return prefill_slot(0, h_tokens, num_tokens, h_logits_out);
}

void MuseGlimmerEngine::forward_photon_chunk(const int64_t* h_tokens, int M_out, int C, int slot_id) {
    const int photon_buf_cap = std::max(
        1, std::min(512, static_cast<int>(
            size_t(std::max(32, max_batch_slots_)) * size_t(logits_stride()) / size_t(cfg_.hidden_size))));
    if (M_out <= 0 || M_out > max_chunk_ || M_out > photon_buf_cap) {
        throw std::runtime_error("MuseGlimmerEngine: PHOTON M_out exceeds buffer");
    }
    if (slot_pos_[size_t(slot_id)] + M_out > max_seq_len_) {
        throw std::runtime_error("MuseGlimmerEngine: PHOTON sequence exceeds max_seq_len");
    }

    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();

    auto run_layer = [&](int l, int cur_m, int past_len) {
        const auto& lw = layers_[size_t(l)];
        const bool use_q8in_p = (cur_m >= 4 && cur_m < 16 && (H & 255) == 0 &&
                                 lw.wq.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wk.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wv.type == uint32_t(GgmlType::Q4_K) &&
                                 std::getenv("NEFON_NO_Q8IN") == nullptr);
        if (use_q8in_p) {
            const bool p_all_q3 = lw.wq.is_q3_u16 && lw.wgate.is_q3_u16 && lw.wk.is_q3_u16 && lw.wv.is_q3_u16;
            const bool p_mix_qwo = lw.wq.is_q3_u16 && lw.wgate.is_q3_u16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16;
            const bool p_kv_unif = lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            const bool p_mix_qwo_x128 = p_mix_qwo && lw.wk.is_q4k_t16_kmaj && lw.wv.is_q4k_t16_kmaj && p_kv_unif;
            const bool p_unif = lw.wq.is_q4k_t16 && lw.wq.is_q4k_uniform && lw.wgate.is_q4k_uniform && lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            const bool p_x128 = (p_all_q3 || p_mix_qwo_x128 || (p_unif && lw.wq.is_q4k_t16_kmaj)) && (std::getenv("NEFON_NO_X128") == nullptr);
            launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, cur_m, H, cfg_.rms_norm_eps, stream_, 1.0f, p_x128);
            if (p_all_q3) {
                ggml_q::launch_ggml_q3_u16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                      d_x_i8_, d_x_scale_, d_x_sum_,
                                                      d_q_, d_gate_, d_k_, d_v_,
                                                      cur_m, QD, QD, KVD, KVD, H, stream_, p_x128);
            } else if (p_mix_qwo) {
                ggml_q::launch_ggml_q3_u16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, nullptr, nullptr,
                                                      d_x_i8_, d_x_scale_, d_x_sum_,
                                                      d_q_, d_gate_, nullptr, nullptr,
                                                      cur_m, QD, QD, 0, 0, H, stream_, p_x128);
                ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                                                       d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_k_, d_v_, nullptr, nullptr,
                                                       cur_m, KVD, KVD, 0, 0, H, stream_, lw.wk.is_q4k_t16_kmaj, p_kv_unif, p_x128);
            } else if (lw.wq.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                       d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_q_, d_gate_, d_k_, d_v_,
                                                       cur_m, QD, QD, KVD, KVD, H, stream_, lw.wq.is_q4k_t16_kmaj, p_unif, p_x128);
            } else {
                ggml_q::launch_ggml_q4k_pair_q8_in(lw.wq.ptr, lw.wgate.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                   d_q_, d_gate_, cur_m, QD, H, stream_);
                ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                   d_k_, d_v_, cur_m, KVD, H, stream_);
            }
        } else if (!is_exl3_ && cur_m >= 16) {
            launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            if (lw.wq.is_q4k_t16 && lw.wgate.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16 &&
                lw.wq.is_q4k_t16_kmaj == lw.wgate.is_q4k_t16_kmaj &&
                lw.wq.is_q4k_t16_kmaj == lw.wk.is_q4k_t16_kmaj &&
                lw.wq.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj &&
                lw.wq.is_q4k_uniform == lw.wgate.is_q4k_uniform &&
                lw.wq.is_q4k_uniform == lw.wk.is_q4k_uniform &&
                lw.wq.is_q4k_uniform == lw.wv.is_q4k_uniform &&
                ggml_q::launch_ggml_q4k_t16_quad_bf16_in(
                    lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                    d_x_bf16_, d_q_, d_gate_, d_k_, d_v_,
                    cur_m, QD, QD, KVD, KVD, H, stream_,
                    lw.wq.is_q4k_t16_kmaj, lw.wq.is_q4k_uniform)) {
                // Fused lossless BF16 WMMA QKV+Gate projections.
            } else if (lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 && lw.wk.is_iq_t32 && lw.wv.is_iq_t32 &&
                cur_m >= muse_iq_rocblas_min_m() && (QD & 127) == 0 && (KVD & 127) == 0 &&
                ggml_q::launch_ggml_iq_t32_mixed_quad_bf16_in(
                    lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                    lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                    d_x_bf16_, d_q_, d_gate_, d_k_, d_v_,
                    cur_m, QD, QD, KVD, KVD, H, stream_)) {
                // Fused IQ_T32 BF16 WMMA QKV+Gate projections.
            } else if (lw.wq.is_q4k_t16 || lw.wgate.is_q4k_t16 || lw.wk.is_q4k_t16 || lw.wv.is_q4k_t16 ||
                lw.wq.is_q3_u16 || lw.wgate.is_q3_u16 || lw.wk.is_q3_u16 || lw.wv.is_q3_u16 ||
                lw.wq.is_q2_u16 || lw.wgate.is_q2_u16 || lw.wk.is_q2_u16 || lw.wv.is_q2_u16 ||
                lw.wq.is_iq_t32 || lw.wgate.is_iq_t32 || lw.wk.is_iq_t32 || lw.wv.is_iq_t32) {
                linear_bf16_in(lw.wq, d_x_bf16_, d_q_, cur_m);
                linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, cur_m);
                linear_bf16_in(lw.wk, d_x_bf16_, d_k_, cur_m);
                linear_bf16_in(lw.wv, d_x_bf16_, d_v_, cur_m);
            } else {
                const size_t y_bf16_cap = size_t(max_chunk_) * size_t(std::max({H, QD, FF}));
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                                        d_x_bf16_, d_q_, d_gate_, cur_m, QD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, y_bf16_cap);
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                        d_x_bf16_, d_k_, d_v_, cur_m, KVD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, y_bf16_cap);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_f16(d_x_, lw.attn_norm, d_exl3_x_f16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wq.exl3, d_q_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wk.exl3, d_k_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wv.exl3, d_v_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wgate.exl3, d_gate_, nullptr, cur_m, stream_);
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, cur_m, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.wq, d_x_norm_, d_q_, cur_m);
            linear_f32(lw.wk, d_x_norm_, d_k_, cur_m);
            linear_f32(lw.wv, d_x_norm_, d_v_, cur_m);
            linear_f32(lw.wgate, d_x_norm_, d_gate_, cur_m);
        }

        const int cache_cap = lw.is_swa ? swa_cap_ : (num_global_pages_ * MG_KV_PAGE_SIZE);
        const size_t slot_kv_stride = size_t(cache_cap) * size_t(KVD);
        const size_t layer_stride = lw.is_swa ? (size_t(max_batch_slots_) * slot_kv_stride) : slot_kv_stride;
        const size_t s_kv_off = lw.is_swa ? (size_t(slot_id) * slot_kv_stride) : 0ULL;
        const int32_t* page_table = lw.is_swa ? nullptr : (d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_));
        const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta;

        if (!lw.is_swa) ensure_slot_pages(slot_id, past_len + cur_m);

        launch_mg_q_norm_rope(d_q_, lw.q_norm, past_len, cur_m, HQ, D, cfg_.rope_dim, theta,
                              cfg_.rms_norm_eps, lw.is_swa, rope_neox_, stream_);
        if (!lw.is_swa && use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            const size_t tile_bytes = size_t(kvarn_layout_.tile_bytes);
            const size_t layer_tile_stride = size_t(num_global_pages_) * size_t(HKV) * tile_bytes;
            const size_t tail_slot_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
            const size_t tail_layer_stride = size_t(max_batch_slots_) * tail_slot_stride;
            uint8_t* ktiles = d_global_kvarn_tiles_ + size_t(lw.cache_ord) * layer_tile_stride;
            __half* ktail = d_global_kvarn_tail_k_ + size_t(lw.cache_ord) * tail_layer_stride + size_t(slot_id) * tail_slot_stride;
            __half* vtail = d_global_kvarn_tail_v_ + size_t(lw.cache_ord) * tail_layer_stride + size_t(slot_id) * tail_slot_stride;
            __half* pkeys = d_global_kvarn_page_keys_
                ? (d_global_kvarn_page_keys_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            __half* pvals = d_global_kvarn_page_vals_
                ? (d_global_kvarn_page_vals_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            launch_mg_kv_store_kvarn(d_k_, d_v_, lw.k_norm, ktail, vtail, d_kvarn_kv_f16_, d_kvarn_rot_scratch_,
                                     ktiles, tile_bytes, slot_page_tables_[size_t(slot_id)].data(),
                                     past_len, cur_m, HKV, cfg_.rms_norm_eps, v_bits, stream_, nullptr, pkeys, pvals,
                                     std::max(1, std::min(16, max_chunk_ / MG_KV_PAGE_SIZE)));
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, page_table, d_attn_out_,
                                              past_len, cur_m, HQ, HKV, v_bits, stream_,
                                              d_gate_, nullptr,
                                              is_exl3_ ? nullptr : d_x_bf16_,
                                              is_exl3_ ? d_exl3_x_f16_ : nullptr);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, page_table, d_attn_out_,
                                              past_len, cur_m, HQ, HKV, v_bits, stream_,
                                              d_gate_, nullptr);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        } else if (!lw.is_swa && kv_int8_) {
            const size_t slot_s_stride = size_t(cache_cap) * size_t(HKV);
            const size_t s_stride = slot_s_stride;
            const size_t s_sc_off = 0ULL;
            int8_t* kc = d_global_k_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            int8_t* vc = d_global_v_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            float* ks  = d_global_k_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            float* vs  = d_global_v_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            launch_mg_kv_norm_rope_store_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs, past_len, cur_m, HKV, D,
                                            cfg_.rope_dim, theta, cfg_.rms_norm_eps, lw.is_swa, rope_neox_,
                                            cache_cap, stream_, nullptr, page_table);
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                           lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                           d_gate_, nullptr, nullptr,
                                           is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                           is_exl3_ ? d_exl3_x_f16_ : nullptr);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                           lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                           d_gate_, nullptr, nullptr, nullptr, page_table);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        } else {
            __half* k_cache = (lw.is_swa ? d_swa_k_cache_ : d_global_k_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            __half* v_cache = (lw.is_swa ? d_swa_v_cache_ : d_global_v_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;

            launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, k_cache, v_cache, past_len, cur_m, HKV, D,
                                         cfg_.rope_dim, theta, cfg_.rms_norm_eps, lw.is_swa, rope_neox_,
                                         cache_cap, stream_, nullptr, page_table);
            const float* photon_bias = (!lw.is_swa && d_global_kv_logit_bias_ &&
                                        (fixed_frame_global_ ||
                                         (slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                          slot_has_photon_bias_[size_t(slot_id)] != 0u)))
                                           ? d_global_kv_logit_bias_
                                           : nullptr;
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                        lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                        d_gate_, nullptr, nullptr,
                                        is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                        is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        photon_bias);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                        lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                        d_gate_, nullptr, nullptr, nullptr, page_table,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        photon_bias);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        }
        if (!is_exl3_ && cur_m >= 16 && (H & 63) == 0 &&
            ((lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) && lw.ffn_up.type == uint32_t(GgmlType::Q4_K)) ||
             (lw.ffn_gate.is_iq_t32 && lw.ffn_up.is_iq_t32))) {
            const bool gu_wht_b = lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16 &&
                                  lw.ffn_gate.is_wht128 && lw.ffn_up.is_wht128;
            const bool dn_wht_b = lw.ffn_down.is_q2_u16 && lw.ffn_down.is_wht128;
            launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                d_x_bf16_, cur_m, H, cfg_.rms_norm_eps, stream_, gu_wht_b);
            if (lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16 &&
                ggml_q::launch_ggml_q2_u16_gate_up_silu_bf16_in(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, cur_m, FF, H, stream_)) {
                if (dn_wht_b) launch_mg_fwht128_bf16_inplace(d_y_bf16_, cur_m, FF, stream_);
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, cur_m);
            } else if (lw.ffn_gate.is_q3_u16 && lw.ffn_up.is_q3_u16 &&
                ggml_q::launch_ggml_q3_u16_gate_up_silu_bf16_in(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, cur_m, FF, H, stream_)) {
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, cur_m);
            } else if (lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
                       lw.ffn_up.type == uint32_t(GgmlType::Q4_K) &&
                       lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16 &&
                       lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj &&
                       lw.ffn_gate.is_q4k_uniform == lw.ffn_up.is_q4k_uniform &&
                       ggml_q::launch_ggml_q4k_t16_gate_up_silu_bf16_in(
                           lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, cur_m, FF, H, stream_,
                           lw.ffn_gate.is_q4k_t16_kmaj, lw.ffn_gate.is_q4k_uniform)) {
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, cur_m);
            } else if (lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
                       lw.ffn_up.type == uint32_t(GgmlType::Q4_K) &&
                       !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                       !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 &&
                       !lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16 &&
                ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, cur_m, FF, H, stream_)) {
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, cur_m);
            } else if (lw.ffn_gate.is_iq_t32 && lw.ffn_up.is_iq_t32 &&
                       cur_m >= muse_iq_rocblas_min_m() &&
                       std::getenv("NEFON_NO_IQ_BF16_GU") == nullptr &&
                       ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
                           lw.ffn_gate.type, lw.ffn_gate.ptr,
                           lw.ffn_up.type, lw.ffn_up.ptr,
                           d_x_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_gate_),
                           cur_m, FF, H, d_w_bf16_, w_bf16_elems_,
                           d_y_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_up_),
                           cublas_, stream_)) {
                linear_bf16_in(lw.ffn_down, reinterpret_cast<const __nv_bfloat16*>(d_ffn_gate_), d_res_, cur_m);
            } else if (cur_m > 16 &&
                !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 &&
                !lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16 &&
                !lw.ffn_gate.is_iq_t32 && !lw.ffn_up.is_iq_t32 &&
                ggml_q::launch_ggml_linear_gate_up_silu_bf16_in(
                    lw.ffn_gate.type, lw.ffn_gate.ptr,
                    lw.ffn_up.type, lw.ffn_up.ptr,
                    d_x_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_gate_),
                    cur_m, FF, H, d_w_bf16_, w_bf16_elems_,
                    d_y_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_up_),
                    cublas_, stream_)) {
                linear_bf16_in(lw.ffn_down, reinterpret_cast<const __nv_bfloat16*>(d_ffn_gate_), d_res_, cur_m);
            } else {
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, cur_m);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, cur_m);
                const size_t n_ff = size_t(cur_m) * size_t(FF);
                mg_silu_mul_to_bf16_kernel<<<int((n_ff + 255) / 256), 256, 0, stream_>>>(
                    d_ffn_gate_, d_ffn_up_, d_x_bf16_, n_ff);
                if (dn_wht_b) launch_mg_fwht128_bf16_inplace(d_x_bf16_, cur_m, FF, stream_);
                linear_bf16_in(lw.ffn_down, d_x_bf16_, d_res_, cur_m);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_res_add_norm_f16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                               d_exl3_x_f16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            __half* fg16 = reinterpret_cast<__half*>(d_ffn_gate_);
            __half* fu16 = reinterpret_cast<__half*>(d_ffn_up_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_gate.exl3, nullptr, fg16, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_up.exl3, nullptr, fu16, cur_m, stream_);
            launch_mg_silu_mul_f16_in(fg16, fu16, d_exl3_x_f16_, size_t(cur_m) * size_t(FF), stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_down.exl3, d_res_, nullptr, cur_m, stream_);
        } else {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_attn_norm, cur_m, H, cfg_.rms_norm_eps, stream_);
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, cur_m, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.ffn_gate, d_x_norm_, d_ffn_gate_, cur_m);
            linear_f32(lw.ffn_up, d_x_norm_, d_ffn_up_, cur_m);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(cur_m) * size_t(FF), stream_);
            linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, cur_m);
        }
        launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_ffw_norm, cur_m, H, cfg_.rms_norm_eps, stream_);
    };

    const int sub_wins_cap = std::max(1, max_chunk_ / C);
    for (int w_done = 0; w_done < M_out; ) {
        const int sub_wins = std::min(sub_wins_cap, M_out - w_done);
        const int sub_m = sub_wins * C;
        std::vector<int32_t> tok32(static_cast<size_t>(sub_m));
        const int64_t* src = h_tokens + size_t(w_done) * size_t(C);
        for (int m = 0; m < sub_m; ++m) {
            int64_t t = src[m];
            tok32[static_cast<size_t>(m)] = (t >= 0 && t < cfg_.vocab_size) ? static_cast<int32_t>(t) : 0;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(sub_m) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
        if (w_embd_.is_q4k_t16) {
            ggml_q::launch_ggml_q4k_t16_embed_lookup(w_embd_.ptr, d_tok_ids_, d_x_, sub_m, w_embd_.rows, H, stream_, w_embd_.is_q4k_t16_kmaj, w_embd_.is_q4k_uniform);
        } else {
            ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, sub_m, H, stream_);
        }
        launch_mg_rmsnorm(d_x_, nullptr, d_x_, sub_m, H, cfg_.rms_norm_eps, stream_);
        run_layer(0, sub_m, slot_photon_l02_pos_[size_t(slot_id)]);
        slot_photon_l02_pos_[size_t(slot_id)] += sub_m;
        launch_mg_photon_pool_f32(d_x_, d_logits_ + size_t(w_done) * size_t(H), sub_wins, H, C, stream_);
        w_done += sub_wins;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_x_, d_logits_, size_t(M_out) * size_t(H) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_));

    // Mark compressed PHOTON global KV slots with bounded log-mass bias: min(alpha * ln(C), max_bias)
    const float log_mass = hf::muse_glimmer_log_mass_bias(static_cast<float>(C));
    if (d_global_kv_logit_bias_ && log_mass > 0.0f) {
        ensure_slot_pages(slot_id, slot_pos_[size_t(slot_id)] + M_out);
        const int32_t* pt = d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_);
        launch_mg_fill_paged_f32(d_global_kv_logit_bias_, pt, slot_pos_[size_t(slot_id)], M_out, log_mass,
                                 static_cast<int>(global_bias_cap_), stream_);
        slot_has_photon_bias_[size_t(slot_id)] = 1u;
    }

    for (int l = 1; l < cfg_.num_layers; ++l) {
        const bool l_swa = layers_[size_t(l)].is_swa;
        const int l_past = (l_swa && fixed_frame_global_ && size_t(slot_id) < slot_swa_pos_.size())
            ? static_cast<int>(slot_swa_pos_[size_t(slot_id)])
            : slot_pos_[size_t(slot_id)];
        run_layer(l, M_out, l_past);
    }
    slot_pos_[size_t(slot_id)] += M_out;
    if (fixed_frame_global_ && size_t(slot_id) < slot_swa_pos_.size()) {
        slot_swa_pos_[size_t(slot_id)] += M_out;
    }
    if (fixed_frame_global_ && size_t(slot_id) < slot_logical_pos_.size()) {
        slot_logical_pos_[size_t(slot_id)] += static_cast<int64_t>(M_out) * static_cast<int64_t>(C);
    }
    if (slot_id == 0) cur_pos_ = slot_pos_[0];
    if (fixed_frame_global_ && ff_topk_ > 0 && d_ff_page_keys_ != nullptr && M_out > 0) {
        const int sp = std::max(0, (slot_pos_[size_t(slot_id)] - M_out) >> 7);
        const int ep = (slot_pos_[size_t(slot_id)] + 127) >> 7;
        refresh_ff_page_keys(slot_id, sp, ep);
    }
}

int32_t MuseGlimmerEngine::prefill_with_taps(
    const int64_t* h_tokens,
    int num_tokens,
    float* d_taps_buf,
    const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_chunk,
    float* h_logits_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (num_tokens <= 0) return 0;
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    int32_t last_tok = 0;
    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(dense_chunk_, num_tokens - offset);
        if (fixed_frame_global_) {
            const int fcap = fixed_frame_cfg_.frame_cap();
            const int max_ff_step = std::min(
                dense_chunk_,
                std::max(fixed_frame_cfg_.bridge_cap, (fcap - fixed_frame_cfg_.tail_start()) / 2));
            const int step_cap = ((num_tokens - offset) > fixed_frame_cfg_.window_cap)
                ? max_ff_step
                : std::min(dense_chunk_, std::max(1, fixed_frame_cfg_.bridge_cap));
            int want = std::min(chunk, step_cap);
            if (cur_pos_ + want > fcap) {
                compact_fixed_frame_slot(0, want);
            }
            const int free_room = std::max(1, fcap - cur_pos_);
            chunk = std::min(want, free_room);
        }
        const bool is_last = (offset + chunk == num_tokens);
        const int past = cur_pos_;
        const int64_t lpast = (fixed_frame_global_ && !slot_logical_pos_.empty())
                                  ? slot_logical_pos_[0]
                                  : static_cast<int64_t>(past);
        last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                 d_taps_buf, kTapLayers, 5);
        if (fixed_frame_global_ && !slot_logical_pos_.empty()) {
            slot_logical_pos_[0] += chunk;
        }
        if (fixed_frame_global_ && !slot_swa_pos_.empty()) {
            slot_swa_pos_[0] += chunk;
        }
        if (on_chunk) {
            on_chunk(static_cast<int>(lpast), chunk, d_taps_buf);
        }
        offset += chunk;
        if (!is_last && cancel_check_ && cancel_check_()) {
            return 0;
        }
    }
    return last_tok;
}

void MuseGlimmerEngine::prefill_with_taps_and_topk64(
    const int64_t* h_tokens,
    int num_tokens,
    float* d_taps_buf,
    const std::function<void(int past_len, int chunk_len, const float* d_taps,
                             const int32_t* h_topk_ids, const float* h_topk_vals)>& on_chunk)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (num_tokens <= 0) return;
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;

    std::vector<int32_t> h_tk_ids(size_t(dense_chunk_) * 64ULL);
    std::vector<float>   h_tk_vals(size_t(dense_chunk_) * 64ULL);

    int offset = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(dense_chunk_, num_tokens - offset);
        const int past = cur_pos_;
        (void)forward_chunk(h_tokens + offset, chunk, /*compute_logits=*/false, nullptr,
                            d_taps_buf, kTapLayers, 5);
        // Compute exact target Top-64 logits for all `chunk` tokens in 32-row sub-batches
        // (reuses existing d_logits_ / d_topk_ids_ / d_topk_vals_ with zero extra VRAM!).
        for (int s = 0; s < chunk; s += 32) {
            const int sub = std::min(32, chunk - s);
            const float* d_xs = d_x_ + size_t(s) * size_t(H);
            if (w_output_.type == uint32_t(GgmlType::Q4_K) && (H & 255) == 0 && w_output_.is_q4k_t16 &&
                std::getenv("NEFON_NO_Q8IN") == nullptr) {
                const bool out_x128 = w_output_.is_q4k_t16_kmaj && w_output_.is_q4k_uniform &&
                                      (std::getenv("NEFON_NO_X128") == nullptr);
                launch_mg_rmsnorm_i8(d_xs, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_,
                                     sub, H, cfg_.rms_norm_eps, stream_, ls, out_x128);
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                    w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, sub, V, H, stream_,
                    w_output_.is_q4k_t16_kmaj, w_output_.is_q4k_uniform, out_x128);
            } else {
                launch_mg_rmsnorm(d_xs, w_out_norm_, d_x_norm_, sub, H, cfg_.rms_norm_eps, stream_);
                if (ls != 1.0f) {
                    launch_mg_scale_f32(d_x_norm_, ls, size_t(sub) * size_t(H), stream_);
                }
                output_logits_f32(d_x_norm_, sub);
            }
            launch_mg_topk64_rows_f32(d_logits_, sub, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
            if (cfg_.final_logit_softcapping > 0.0f) {
                launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, sub * 64, stream_);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(h_tk_ids.data() + size_t(s) * 64ULL, d_topk_ids_,
                                          size_t(sub) * 64ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_tk_vals.data() + size_t(s) * 64ULL, d_topk_vals_,
                                          size_t(sub) * 64ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (on_chunk) {
            on_chunk(past, chunk, d_taps_buf, h_tk_ids.data(), h_tk_vals.data());
        }
        offset += chunk;
    }
}

void MuseGlimmerEngine::refresh_ff_page_keys(int slot, int start_page, int end_page) {
    if (!fixed_frame_global_ || ff_topk_ <= 0 || d_ff_page_keys_ == nullptr ||
        d_global_k_cache_ == nullptr || d_global_page_table_ == nullptr ||
        slot < 0 || slot >= max_batch_slots_) {
        return;
    }
    const int sp = std::max(0, start_page);
    const int ep = std::min(max_pages_per_slot_, end_page);
    if (ep <= sp) return;
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const int KVD = cfg_.kv_dim();
    const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
    const size_t layer_kv_stride = global_pool_tokens * size_t(KVD);
    const size_t layer_pk_stride = size_t(num_global_pages_) * size_t(KVD);
    const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
    launch_mg_f16_update_page_keys(
        d_global_k_cache_, d_ff_page_keys_, pt,
        n_glob, layer_kv_stride, layer_pk_stride,
        sp, ep - sp, cfg_.num_kv_heads, nullptr, stream_);
}

void MuseGlimmerEngine::compact_fixed_frame_slot(int slot, int min_free_needed) {
    if (!fixed_frame_global_ || !d_global_k_cache_ || !d_global_v_cache_ || !d_ff_gist_mass_) return;
    if (slot < 0 || slot >= max_batch_slots_) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int fcap = fixed_frame_cfg_.frame_cap();
    const int cur_p = std::min(slot_pos_[size_t(slot)], fcap);
    if (cur_p + min_free_needed <= fcap) return;

    const int avail = cur_p - fixed_frame_cfg_.tail_start();
    if (avail <= 0) return;

    const int deficit = cur_p + min_free_needed - fcap;
    const int eff_bridge = std::min(avail, std::max(fixed_frame_cfg_.bridge_cap, deficit));
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
    const int slot_base_tok = slot * max_pages_per_slot_ * MG_KV_PAGE_SIZE;
    const size_t wells_per_slot = size_t(n_glob) * size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap);
    const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);

    ensure_slot_pages(slot, cur_p);
    hf::fixed_frame::launch_fixed_frame_compact_f16(
        d_global_k_cache_,
        d_global_v_cache_,
        d_ff_gist_mass_ + size_t(slot) * wells_per_slot,
        d_global_kv_logit_bias_,
        pt,
        static_cast<int>(global_bias_cap_),
        n_glob,
        cfg_.num_kv_heads,
        cfg_.head_dim,
        global_pool_tokens,
        slot_base_tok,
        cur_p,
        eff_bridge,
        fixed_frame_cfg_,
        stream_);

    slot_pos_[size_t(slot)] = cur_p - eff_bridge;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    if (size_t(slot) < slot_bloom_spill_.size() && size_t(slot) < slot_logical_pos_.size()) {
        const int64_t lpos = slot_logical_pos_[size_t(slot)];
        const int64_t evict_begin = std::max<int64_t>(
            fixed_frame_cfg_.tail_start(),
            lpos - static_cast<int64_t>(cur_p - fixed_frame_cfg_.tail_start()));
        slot_bloom_spill_[size_t(slot)].add_compressed_range(
            static_cast<int>(evict_begin),
            static_cast<int>(evict_begin + eff_bridge));
    }
    if (slot < static_cast<int>(slot_has_photon_bias_.size())) {
        slot_has_photon_bias_[size_t(slot)] = 1u;
    }
    if (ff_topk_ > 0 && d_ff_page_keys_ != nullptr) {
        refresh_ff_page_keys(slot, 0, (slot_pos_[size_t(slot)] + 127) >> 7);
    }
}

void MuseGlimmerEngine::rehydrate_fixed_frame_recalled(
    int slot, const int64_t* h_tokens, int count, int recalled_offset, bool mask_unused_tail) {
    if (!fixed_frame_global_ || !h_tokens || count <= 0) return;
    if (slot < 0 || slot >= max_batch_slots_) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int off_clamped = std::clamp(recalled_offset, 0, fixed_frame_cfg_.recalled_cap);
    const int avail_cap = fixed_frame_cfg_.recalled_cap - off_clamped;
    const int cap = std::min(count, avail_cap);
    if (cap <= 0 || slot_pos_[size_t(slot)] < fixed_frame_cfg_.recalled_start() + off_clamped) return;

    // Save the slot's live SWA ring buffer before running recalled tokens through the
    // network so the 50 SWA layers keep the exact recent conversation window untouched.
    std::vector<uint8_t> saved_swa;
    swa_slot_copy(slot, /*to_host=*/true, saved_swa);

    // Temporarily rewind global write cursor to `[recalled_start + off_clamped, +cap)`
    // and SWA cursor to `0` so recalled passages attend cleanly to themselves in SWA while
    // refreshing exact K/V directly into the global recalled band (NoPE global layers are
    // position-invariant).
    const int saved_pos = slot_pos_[size_t(slot)];
    const int64_t saved_lpos = (size_t(slot) < slot_logical_pos_.size()) ? slot_logical_pos_[size_t(slot)] : 0;
    const int64_t saved_spos = (size_t(slot) < slot_swa_pos_.size()) ? slot_swa_pos_[size_t(slot)] : 0;
    struct SuppressGuard {
        bool& f;
        explicit SuppressGuard(bool& flag) : f(flag) { f = true; }
        ~SuppressGuard() { f = false; }
    } suppress_guard(suppress_history_);

    const int write_start = fixed_frame_cfg_.recalled_start() + off_clamped;
    slot_pos_[size_t(slot)] = write_start;
    if (size_t(slot) < slot_logical_pos_.size()) slot_logical_pos_[size_t(slot)] = 0;
    if (size_t(slot) < slot_swa_pos_.size()) slot_swa_pos_[size_t(slot)] = 0;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    ensure_slot_pages(slot, write_start + cap);
    if (d_global_kv_logit_bias_) {
        const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
        launch_mg_fill_paged_f32(d_global_kv_logit_bias_, pt, write_start, cap,
                                 0.0f, static_cast<int>(global_bias_cap_), stream_);
        if (mask_unused_tail) {
            const int rem_start = write_start + cap;
            const int rem_end = std::min(saved_pos, fixed_frame_cfg_.tail_start());
            if (rem_end > rem_start) {
                ensure_slot_pages(slot, rem_end);
                launch_mg_fill_paged_f32(d_global_kv_logit_bias_, pt, rem_start, rem_end - rem_start,
                                         -1e4f, static_cast<int>(global_bias_cap_), stream_);
            }
        }
        if (slot < static_cast<int>(slot_has_photon_bias_.size())) {
            slot_has_photon_bias_[size_t(slot)] = 1u;
        }
    }
    for (int off = 0; off < cap; off += dense_chunk_) {
        const int c = std::min(dense_chunk_, cap - off);
        (void)forward_chunk(h_tokens + off, c, false, nullptr, nullptr, nullptr, 0, slot, nullptr);
        if (size_t(slot) < slot_logical_pos_.size()) {
            slot_logical_pos_[size_t(slot)] += c;
        }
        if (size_t(slot) < slot_swa_pos_.size()) {
            slot_swa_pos_[size_t(slot)] += c;
        }
    }
    slot_pos_[size_t(slot)] = std::max(saved_pos, write_start + cap);
    if (size_t(slot) < slot_logical_pos_.size()) slot_logical_pos_[size_t(slot)] = saved_lpos;
    if (size_t(slot) < slot_swa_pos_.size()) slot_swa_pos_[size_t(slot)] = saved_spos;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    swa_slot_copy(slot, /*to_host=*/false, saved_swa);
    if (ff_topk_ > 0 && d_ff_page_keys_ != nullptr) {
        refresh_ff_page_keys(slot, write_start >> 7, (write_start + cap + 127) >> 7);
    }
}

int32_t MuseGlimmerEngine::decode_step(int64_t token_id, float* h_logits_out) {
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (fixed_frame_global_ && slot_pos_[0] + 1 > fixed_frame_cfg_.frame_cap()) {
        compact_fixed_frame_slot(0, 1);
    }
    const int32_t tok = forward_chunk(&token_id, 1, true, h_logits_out);
    if (fixed_frame_global_ && !slot_logical_pos_.empty()) {
        slot_logical_pos_[0] += 1;
    }
    if (fixed_frame_global_ && !slot_swa_pos_.empty()) {
        slot_swa_pos_[0] += 1;
    }
    return tok;
}

} // namespace muse_glimmer
} // namespace hf
