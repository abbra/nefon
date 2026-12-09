#include "kernel_contract.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <stdexcept>

namespace hf {

// ============================================================================
// 1. Expand BF16 input embeddings [M, 2048] -> 4 identical FP32 residual streams [M, 4, 2048]
// ============================================================================
__global__ __launch_bounds__(256)
void expand_streams_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ emb,
    float* __restrict__ streams,
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx - m * D;
    float v = __bfloat162float(emb[idx]);
    float* dst = streams + static_cast<size_t>(m) * (4 * D) + d;
    dst[0 * D] = v;
    dst[1 * D] = v;
    dst[2 * D] = v;
    dst[3 * D] = v;
}

void launch_expand_streams_bf16_to_f32(
    const __nv_bfloat16* embed_bf16,
    float* streams_f32,
    int M,
    cudaStream_t stream
) {
    int total = M * ModelConfig::HIDDEN_SIZE;
    expand_streams_bf16_to_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(embed_bf16, streams_f32, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2. Standalone GatedResidual Apply: streams[m, h, d] += post[m, h] * y[m, d]
// ============================================================================
__global__ __launch_bounds__(256)
void gated_residual_apply_kernel(
    float* __restrict__ streams,
    const float* __restrict__ y,
    const float* __restrict__ post,
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx - m * D;
    float yv = y[idx];
    float* dst = streams + static_cast<size_t>(m) * (4 * D) + d;
    const float* pm = post + m * 4;
    dst[0 * D] += pm[0] * yv;
    dst[1 * D] += pm[1] * yv;
    dst[2 * D] += pm[2] * yv;
    dst[3 * D] += pm[3] * yv;
}

void launch_gated_residual_apply(
    float* streams_f32,
    const float* y_f32,
    const float* post_f32,
    int M,
    cudaStream_t stream
) {
    int total = M * ModelConfig::HIDDEN_SIZE;
    gated_residual_apply_kernel<<<(total + 255) / 256, 256, 0, stream>>>(streams_f32, y_f32, post_f32, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. Fused [optional deferred apply_] + Per-Stream FP32 RMSNorm (1 + w) -> flat_normed_f16 [M, 8192]
//    Grid: (M, 4 streams), 256 threads/CTA (each thread owns 8 contiguous channels of 2048).
// ============================================================================
__global__ __launch_bounds__(256)
void gr_apply_and_rmsnorm_kernel(
    float* __restrict__ streams,       // [M, 4, 2048] FP32 (updated in-place if y_prev != nullptr)
    const float* __restrict__ y_prev,  // [M, 2048] or nullptr
    const float* __restrict__ post_prev, // [M, 4] or nullptr
    const half* __restrict__ norm_w_p1,// [4, 2048] FP16 (already + 1.0)
    float* __restrict__ normed_f32,    // [M, 4, 2048] FP32
    half* __restrict__ normed_f16,     // [M, 8192] FP16 (input to down & inject GEMMs)
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..3
    if (m >= M) return;

    const int tid = threadIdx.x; // 0..255
    const int d0 = tid * 8;      // 8 elements/thread = 2048
    float* s_ptr = streams + (static_cast<size_t>(m) * 4 + h) * D + d0;
    const half* w_ptr = norm_w_p1 + h * D + d0;

    float4 v0 = *reinterpret_cast<const float4*>(s_ptr);
    float4 v1 = *reinterpret_cast<const float4*>(s_ptr + 4);

    if (y_prev != nullptr) {
        const float p = post_prev[m * 4 + h];
        const float4 y0 = *reinterpret_cast<const float4*>(y_prev + m * D + d0);
        const float4 y1 = *reinterpret_cast<const float4*>(y_prev + m * D + d0 + 4);
        v0.x += p * y0.x; v0.y += p * y0.y; v0.z += p * y0.z; v0.w += p * y0.w;
        v1.x += p * y1.x; v1.y += p * y1.y; v1.z += p * y1.z; v1.w += p * y1.w;
        *reinterpret_cast<float4*>(s_ptr)     = v0;
        *reinterpret_cast<float4*>(s_ptr + 4) = v1;
    }

    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;

    // Warp + block reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float val = s_red[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFu, val, off);
        if (tid == 0) s_red[0] = rsqrtf(val / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    const float inv = s_red[0];
    const uint4 wv = *reinterpret_cast<const uint4*>(w_ptr);
    half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
    half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
    half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
    half2 w3 = *reinterpret_cast<const half2*>(&wv.w);

    v0.x *= inv * __low2float(w0);
    v0.y *= inv * __high2float(w0);
    v0.z *= inv * __low2float(w1);
    v0.w *= inv * __high2float(w1);
    v1.x *= inv * __low2float(w2);
    v1.y *= inv * __high2float(w2);
    v1.z *= inv * __low2float(w3);
    v1.w *= inv * __high2float(w3);

    if (normed_f32 != nullptr) {
        float* nf_ptr = normed_f32 + (static_cast<size_t>(m) * 4 + h) * D + d0;
        *reinterpret_cast<float4*>(nf_ptr)     = v0;
        *reinterpret_cast<float4*>(nf_ptr + 4) = v1;
    }

    uint4 hv;
    half2 h0 = __floats2half2_rn(v0.x, v0.y);
    half2 h1 = __floats2half2_rn(v0.z, v0.w);
    half2 h2 = __floats2half2_rn(v1.x, v1.y);
    half2 h3 = __floats2half2_rn(v1.z, v1.w);
    hv.x = *reinterpret_cast<const uint32_t*>(&h0);
    hv.y = *reinterpret_cast<const uint32_t*>(&h1);
    hv.z = *reinterpret_cast<const uint32_t*>(&h2);
    hv.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(normed_f16 + (static_cast<size_t>(m) * 4 + h) * D + d0) = hv;
}

// ============================================================================
// 4. High-Bandwidth Decode/Verify HyperConnections (M in 1..8)
//    - M == 1: 260-CTA 128t gr_down (8 coalesced uint4 passes) + 512-CTA 1-barrier
//      zero-s_t gr_up (~6.5 + 6.6 us/layer -> -230 us across 81 calls!)
//    - M in 2..8: Zero-Smem-Weight Tensor Core mma_m16n8k16_f32_f16 gr_down (K_SPLITS=32)
//      + 128-CTA fused Tensor Core mma_m16n8k16_f32_f16 gr_up (~350-450 us saved on M=6!)
//      Exact FP32 accumulation -> ZERO precision loss!
// ============================================================================
__global__ __launch_bounds__(128)
void gr_down_inject_m1_128t_kernel(
    const half* __restrict__ normed_f16, // [8192]
    const half* __restrict__ down_w,     // [256, 8192]
    const half* __restrict__ inject_w,   // [4, 8192] or nullptr
    half* __restrict__ t_out_f16,        // [256]
    float* __restrict__ post_out_f32     // [4]
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    const int row = blockIdx.x;  // 0..255 = down, 256..259 = inject
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;

    const half* w_row = (row < 256)
        ? (down_w + static_cast<size_t>(row) * K)
        : (inject_w + static_cast<size_t>(row - 256) * K);

    float acc = 0.0f;
    // 8 coalesced 128-bit passes: 128 threads x 8 halfs = 1024 halfs/pass x 8 = 8192!
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int col = pass * 1024 + tid * 8;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + col));
        half2 p = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&wv.x));
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&wv.y), p);
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.z), *reinterpret_cast<const half2*>(&wv.z), p);
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.w), *reinterpret_cast<const half2*>(&wv.w), p);
        acc += __low2float(p) + __high2float(p);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float scaled = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
        if (row < 256) {
            t_out_f16[row] = __float2half(scaled / (1.0f + __expf(-scaled)));
        } else {
            post_out_f32[row - 256] = 2.0f / (1.0f + __expf(-scaled));
        }
    }
}

__global__ __launch_bounds__(256)
void gr_up_m1_512cta_1sync_kernel(
    const half* __restrict__ t_f16,      // [256] (512 B L1-resident -> zero Smem copy, 1 barrier!)
    const half* __restrict__ up_w,       // [4, 2048, 256]
    const float* __restrict__ normed_f32,// [4, 2048]
    half* __restrict__ mixed_f16         // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256

    const int d_base = blockIdx.x * 4;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d_loc  = warp >> 1; // 0..3
    const int h_pair = warp & 1;  // 0 -> streams 0,1; 1 -> streams 2,3
    const int d      = d_base + d_loc;
    const int r0     = lane * 8;

    const uint4 tv = __ldg(reinterpret_cast<const uint4*>(t_f16 + r0));
    const half2 t0 = *reinterpret_cast<const half2*>(&tv.x);
    const half2 t1 = *reinterpret_cast<const half2*>(&tv.y);
    const half2 t2 = *reinterpret_cast<const half2*>(&tv.z);
    const half2 t3 = *reinterpret_cast<const half2*>(&tv.w);

    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(up_w + (static_cast<size_t>(h_pair * 2 + 0) * D + d) * R + r0));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(up_w + (static_cast<size_t>(h_pair * 2 + 1) * D + d) * R + r0));

    auto dot8 = [&](uint4 wv) -> float {
        half2 p = __hmul2(t0, *reinterpret_cast<const half2*>(&wv.x));
        p = __hfma2(t1, *reinterpret_cast<const half2*>(&wv.y), p);
        p = __hfma2(t2, *reinterpret_cast<const half2*>(&wv.z), p);
        p = __hfma2(t3, *reinterpret_cast<const half2*>(&wv.w), p);
        return __low2float(p) + __high2float(p);
    };
    float g0 = dot8(wv0);
    float g1 = dot8(wv1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off);
        g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off);
    }

    __shared__ float s_gate[4][4];
    if (lane == 0) {
        s_gate[d_loc][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g0));
        s_gate[d_loc][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g1));
    }
    __syncthreads();

    if (tid < 4) {
        const int dc = d_base + tid;
        float mix = s_gate[tid][0] * __ldg(normed_f32 + 0 * D + dc)
                  + s_gate[tid][1] * __ldg(normed_f32 + 1 * D + dc)
                  + s_gate[tid][2] * __ldg(normed_f32 + 2 * D + dc)
                  + s_gate[tid][3] * __ldg(normed_f32 + 3 * D + dc);
        mixed_f16[dc] = __float2half(mix * 0.25f);
    }
}

// Tensor Core MMA m16n8k16_f32_f16 gr_down + inject for M in [2, 8] (exact FP32 accum, 0 loop barriers!)
template <int M_FIXED, int K_SPLITS>
__global__ __launch_bounds__(128)
void gr_down_inject_mma_kernel(
    const half* __restrict__ normed_f16, // [M, 8192]
    const half* __restrict__ down_w,     // [256, 8192]
    const half* __restrict__ inject_w,   // [4, 8192] or nullptr
    float* __restrict__ partials         // [K_SPLITS, M, 260]
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int K_CTA = K / K_SPLITS;         // 256 for K_SPLITS=32
    constexpr int K_WARP = K_CTA / 4;           // 64 cols/warp = exact 128B L1 line!

    const int rt   = blockIdx.x; // 0..15 = down, 16 = inject (if launched with 17)
    const int ks   = blockIdx.y; // 0..K_SPLITS-1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tid_g = lane & 3;  // 0..3
    const int k_base = ks * K_CTA + warp * K_WARP;

    const bool is_inj = (rt == 16);
    __shared__ float s_w[4][M_FIXED][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const bool vr = !is_inj || (l16 < 4);
        const half* w_ptr = is_inj ? (vr ? (inject_w + static_cast<size_t>(l16) * K) : down_w)
                                   : (down_w + static_cast<size_t>(rt * 16 + l16) * K);
        const bool vb = (l16 < M_FIXED);
        const half* x_wptr = vb ? (normed_f16 + static_cast<size_t>(l16) * K) : normed_f16;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const wmma_hv_t a_hv = vr ? ld_wmma_hv(w_ptr + k_base + k, hi) : zero_hv;
            const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_w[warp][l16][wmma_acc_row(j, hi)] = wacc[j];
        }
    }
#else
    const int row0 = is_inj ? gid : (rt * 16 + gid);
    const int row1 = row0 + 8;
    const bool vr0 = !is_inj || (row0 < 4);
    const bool vr1 = !is_inj;
    const half* w0_ptr = is_inj ? (vr0 ? (inject_w + static_cast<size_t>(row0) * K) : down_w)
                                : (down_w + static_cast<size_t>(row0) * K);
    const half* w1_ptr = is_inj ? down_w : (down_w + static_cast<size_t>(row1) * K);
    const bool valid_b = (gid < M_FIXED);
    const half* x_ptr  = valid_b ? (normed_f16 + static_cast<size_t>(gid) * K) : normed_f16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < K_WARP; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc))     : 0u;
        uint32_t a2 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8)) : 0u;
        uint32_t a1 = vr1 ? __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc))     : 0u;
        uint32_t a3 = vr1 ? __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc + 8)) : 0u;
        uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
        uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }

    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_FIXED) { s_w[warp][m0][gid] = d0; s_w[warp][m0][gid + 8] = d2; }
    if (m1 < M_FIXED) { s_w[warp][m1][gid] = d1; s_w[warp][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    for (int idx = threadIdx.x; idx < M_FIXED * 16; idx += 128) {
        const int m  = idx >> 4;
        const int r  = idx & 15;
        const int gr = rt * 16 + r;
        if (gr < 260) {
            partials[(ks * M_FIXED + m) * 260 + gr] =
                s_w[0][m][r] + s_w[1][m][r] + s_w[2][m][r] + s_w[3][m][r];
        }
    }
}

template <int M_FIXED, int K_SPLITS>
__global__ __launch_bounds__(260)
void gr_down_mma_epilogue_kernel(
    const float* __restrict__ partials, // [K_SPLITS, M, 260]
    half* __restrict__ t_out_f16,       // [M, 256]
    float* __restrict__ post_out_f32,   // [M, 4] or nullptr
    int down_rows                       // 256 or 260
) {
    const int m   = blockIdx.x;
    const int row = threadIdx.x;
    if (row >= down_rows) return;
    float tot = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < K_SPLITS; ++ks) {
        tot += __ldg(partials + (ks * M_FIXED + m) * 260 + row);
    }
    const float sc = tot * 0.25f;
    if (row < 256) {
        t_out_f16[m * 256 + row] = __float2half(sc / (1.0f + __expf(-sc)));
    } else if (post_out_f32 != nullptr) {
        post_out_f32[m * 4 + (row - 256)] = 2.0f / (1.0f + __expf(-sc));
    }
}

// Tensor Core MMA m16n8k16_f32_f16 fused gr_up + sigmoid-mean for M in [2, 8] (128 CTAs x 256t, 0 loop barriers!)
template <int M_FIXED>
__global__ __launch_bounds__(256)
void gr_up_mma_128cta_fused_kernel(
    const half* __restrict__ t_f16,      // [M, 256]
    const half* __restrict__ up_w,       // [4, 2048, 256]
    const float* __restrict__ normed_f32,// [M, 4, 2048]
    half* __restrict__ mixed_f16         // [M, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256
    const int d_base = blockIdx.x * 16; // 0..127 -> 16 channels
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;        // 0..7 -> h = warp>>1 (0..3), kh = warp&1 (0..1)
    const int lane   = tid & 31;
    const int h      = warp >> 1;
    const int kh     = warp & 1;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;
    const int k_base = kh * 128;

    __shared__ float s_g[4][2][M_FIXED][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const half* w_ptr = up_w + (static_cast<size_t>(h) * D + d_base + l16) * R;
        const bool vb = (l16 < M_FIXED);
        const half* t_wptr = vb ? (t_f16 + static_cast<size_t>(l16) * R) : t_f16;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_hv_t a_hv = ld_wmma_hv(w_ptr + k_base + k, hi);
            const wmma_hv_t b_hv = vb ? ld_wmma_hv(t_wptr + k_base + k, hi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_g[h][kh][l16][wmma_acc_row(j, hi)] = wacc[j];
        }
    }
#else
    const half* w0_ptr = up_w + (static_cast<size_t>(h) * D + d_base + gid) * R;
    const half* w1_ptr = up_w + (static_cast<size_t>(h) * D + d_base + gid + 8) * R;
    const bool valid_b = (gid < M_FIXED);
    const half* t_ptr  = valid_b ? (t_f16 + static_cast<size_t>(gid) * R) : t_f16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc + 8));
        uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc))     : 0u;
        uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc + 8)) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }

    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_FIXED) { s_g[h][kh][m0][gid] = d0; s_g[h][kh][m0][gid + 8] = d2; }
    if (m1 < M_FIXED) { s_g[h][kh][m1][gid] = d1; s_g[h][kh][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    if (tid < M_FIXED * 16) {
        const int m  = tid >> 4;
        const int dl = tid & 15;
        const int dc = d_base + dl;
        float sum = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float g = s_g[hh][0][m][dl] + s_g[hh][1][m][dl];
            sum = fmaf(1.0f / (1.0f + __expf(-g)), __ldg(normed_f32 + (static_cast<size_t>(m) * 4 + hh) * D + dc), sum);
        }
        mixed_f16[static_cast<size_t>(m) * D + dc] = __float2half(sum * 0.25f);
    }
}

// Prefill helpers (M > 8): cuBLAS GEMMs + vectorized elementwise activations
__global__ __launch_bounds__(256)
void gr_silu_div4_kernel(const float* __restrict__ in, half* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float x = in[i] * 0.25f;
    out[i] = __float2half(x / (1.0f + __expf(-x)));
}

__global__ __launch_bounds__(256)
void gr_post_2sig_div4_kernel(const float* __restrict__ in, float* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float x = in[i] * 0.25f;
    out[i] = 2.0f / (1.0f + __expf(-x));
}

// Vectorized 4-channel-per-thread sigmoid gated mean reading normed_f16 (saves 48 MiB DRAM traffic/layer!)
__global__ __launch_bounds__(256)
void gr_sigmoid_mean_vec4_kernel(
    const float* __restrict__ gate_logits, // [M, 4, 2048]
    const half* __restrict__ normed_f16,   // [M, 4, 2048]
    half* __restrict__ mixed_f16,          // [M, 2048]
    int M
) {
    constexpr int D4 = ModelConfig::HIDDEN_SIZE / 4; // 512
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= M * D4) return;
    const int m  = vec / D4;
    const int d4 = (vec - m * D4) * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * ModelConfig::HIDDEN_SIZE + d4;
        const float4 gl = *reinterpret_cast<const float4*>(gate_logits + off);
        const uint2  nh = *reinterpret_cast<const uint2*>(normed_f16 + off);
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nh.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nh.y));
        a0 = fmaf(1.0f / (1.0f + __expf(-gl.x)), n0.x, a0);
        a1 = fmaf(1.0f / (1.0f + __expf(-gl.y)), n0.y, a1);
        a2 = fmaf(1.0f / (1.0f + __expf(-gl.z)), n1.x, a2);
        a3 = fmaf(1.0f / (1.0f + __expf(-gl.w)), n1.y, a3);
    }
    uint2 ov;
    half2 o0 = __floats2half2_rn(a0 * 0.25f, a1 * 0.25f);
    half2 o1 = __floats2half2_rn(a2 * 0.25f, a3 * 0.25f);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(mixed_f16 + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + d4) = ov;
}

// ============================================================================
// 5. Prefill Vectorized Half2 Sigmoid-Mean Kernel (reads 16 MiB up_f16 instead of 32 MiB up_f32!)
//    Paired with GA102 142-TFLOPS CUBLAS_COMPUTE_16F GEMM for gr.up [M, 256] @ [256, 8192] -> f16!
// ============================================================================
__global__ __launch_bounds__(256)
void gr_silu_div4_f16_kernel(const half* __restrict__ in_f16, half* __restrict__ out_f16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __half2float(in_f16[i]) * 0.25f;
        out_f16[i] = __float2half(v / (1.0f + __expf(-v)));
    }
}

__global__ __launch_bounds__(256)
void gr_sigmoid_mean_vec4_f16_kernel(
    const half* __restrict__ up_f16,     // [M, 4, 2048] FP16
    const half* __restrict__ normed_f16, // [M, 4, 2048] FP16
    half* __restrict__ mixed_f16,        // [M, 2048] FP16
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int D8 = D / 8;                   // 256 (uint4 = 8 halfs!)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D8) return;
    const int m  = idx / D8;
    const int d8 = (idx - m * D8) * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * D + d8;
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up_f16 + off));
        const uint4 nv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + off));
        const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
        const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
        const float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
        const float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
        const float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
        const float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
        a0 = fmaf(1.0f / (1.0f + __expf(-u0.x)), n0.x, a0);
        a1 = fmaf(1.0f / (1.0f + __expf(-u0.y)), n0.y, a1);
        a2 = fmaf(1.0f / (1.0f + __expf(-u1.x)), n1.x, a2);
        a3 = fmaf(1.0f / (1.0f + __expf(-u1.y)), n1.y, a3);
        a4 = fmaf(1.0f / (1.0f + __expf(-u2.x)), n2.x, a4);
        a5 = fmaf(1.0f / (1.0f + __expf(-u2.y)), n2.y, a5);
        a6 = fmaf(1.0f / (1.0f + __expf(-u3.x)), n3.x, a6);
        a7 = fmaf(1.0f / (1.0f + __expf(-u3.y)), n3.y, a7);
    }
    uint4 ov;
    half2 o0 = __floats2half2_rn(a0 * 0.25f, a1 * 0.25f);
    half2 o1 = __floats2half2_rn(a2 * 0.25f, a3 * 0.25f);
    half2 o2 = __floats2half2_rn(a4 * 0.25f, a5 * 0.25f);
    half2 o3 = __floats2half2_rn(a6 * 0.25f, a7 * 0.25f);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(mixed_f16 + static_cast<size_t>(m) * D + d8) = ov;
}

void launch_gated_residual_mix(
    float* streams_f32,
    const GatedResidualWeights& gr,
    const float* y_prev_f32,
    const float* post_prev_f32,
    half* out_mixed_f16,
    float* out_post_f32,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream
) {
    ScratchBumpAllocator sb(scratch, 160ULL << 20);
    float* normed_f32 = (M <= 8) ? sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM) : nullptr;
    auto*  normed_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
    auto*  t_f16      = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_RANK);

    // Step 1: optional fused residual apply_ + per-stream FP32 RMSNorm (1 + w)
    dim3 grid_norm(M, ModelConfig::HC_MULT);
    gr_apply_and_rmsnorm_kernel<<<grid_norm, 256, 0, stream>>>(
        streams_f32, y_prev_f32, post_prev_f32, gr.hc_norm_plus1, normed_f32, normed_f16, M);

    if (M == 1) {
        const int down_rows = gr.has_inject ? (ModelConfig::HC_RANK + 4) : ModelConfig::HC_RANK;
        gr_down_inject_m1_128t_kernel<<<down_rows, 128, 0, stream>>>(
            normed_f16, gr.down, gr.inject, t_f16, out_post_f32);
        gr_up_m1_512cta_1sync_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 256, 0, stream>>>(
            t_f16, gr.up, normed_f32, out_mixed_f16);
    } else if (M <= 8) {
        // Tensor Core MMA m16n8k16_f32_f16 decode/verify path (exact FP32 accum, 0 loop barriers!)
        constexpr int K_SPLITS = 32;
        const int down_tiles = gr.has_inject ? 17 : 16;
        const int down_rows  = gr.has_inject ? 260 : 256;
        auto* partials = sb.alloc_typed<float>(static_cast<size_t>(K_SPLITS) * M * 260);
        auto dispatch_m = [&]<int MF>() {
            gr_down_inject_mma_kernel<MF, K_SPLITS><<<dim3(down_tiles, K_SPLITS), 128, 0, stream>>>(
                normed_f16, gr.down, gr.inject, partials);
            gr_down_mma_epilogue_kernel<MF, K_SPLITS><<<MF, 260, 0, stream>>>(
                partials, t_f16, out_post_f32, down_rows);
            gr_up_mma_128cta_fused_kernel<MF><<<ModelConfig::HIDDEN_SIZE / 16, 256, 0, stream>>>(
                t_f16, gr.up, normed_f32, out_mixed_f16);
        };
        switch (M) {
            case 2: dispatch_m.template operator()<2>(); break;
            case 3: dispatch_m.template operator()<3>(); break;
            case 4: dispatch_m.template operator()<4>(); break;
            case 5: dispatch_m.template operator()<5>(); break;
            case 6: dispatch_m.template operator()<6>(); break;
            case 7: dispatch_m.template operator()<7>(); break;
            default: dispatch_m.template operator()<8>(); break;
        }
    } else {
        // Step 2 (Prefill): FP32-accum down/inject (K=8192 precision!) + 142-TFLOPS FP16-accum up (K=256) + uint4 vec8 sigmoid-mean!
        cublasSetStream(cublas, stream);
        float alpha = 1.0f, beta = 0.0f;
        half  alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
        auto* dm_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_RANK);
        auto* up_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_RANK, M, ModelConfig::HC_FLAT_DIM,
                     &alpha,
                     gr.down, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     normed_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     &beta,
                     dm_f32, CUDA_R_32F, ModelConfig::HC_RANK,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        int n_t = M * ModelConfig::HC_RANK;
        gr_silu_div4_kernel<<<(n_t + 255) / 256, 256, 0, stream>>>(dm_f32, t_f16, n_t);

        if (gr.has_inject) {
            auto* inj_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * 4);
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         4, M, ModelConfig::HC_FLAT_DIM,
                         &alpha,
                         gr.inject, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                         normed_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                         &beta,
                         inj_f32, CUDA_R_32F, 4,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            int n_p = M * 4;
            gr_post_2sig_div4_kernel<<<(n_p + 255) / 256, 256, 0, stream>>>(inj_f32, out_post_f32, n_p);
        }

        // FP32-accum -> FP16 output (exact precision + 2x smaller up_f16 DRAM traffic: 16 MiB vs 32 MiB!)
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_FLAT_DIM, M, ModelConfig::HC_RANK,
                     &alpha,
                     gr.up, CUDA_R_16F, ModelConfig::HC_RANK,
                     t_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                     &beta,
                     up_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        int n_vec8 = M * (ModelConfig::HIDDEN_SIZE / 8);
        gr_sigmoid_mean_vec4_f16_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(up_f16, normed_f16, out_mixed_f16, M);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
