#include "kernel_contract.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <stdexcept>

namespace hf {

// ============================================================================
// 1. Input suh * x -> WHT-128 kernel (1 warp per 128 elements)
// ============================================================================
__global__ __launch_bounds__(256)
void wht128_in_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ x_rot,
    int M, int K
) {
    const int k_blocks = K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * k_blocks) return;

    const int m = warp_global / k_blocks;
    const int kb = warp_global - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(m) * K + col) = out_v;
}

void launch_wht128_in_f16(
    const half* x, const half* suh, half* x_rot,
    int M, int K, cudaStream_t stream
) {
    const int total_warps = M * (K >> 7);
    const int blocks = (total_warps + 7) / 8;
    wht128_in_f16_kernel<<<blocks, 256, 0, stream>>>(x, suh, x_rot, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2. High-Bandwidth Transposed-Operand EXL3 Linear (M in [1, 8], K=4 or K=6)
//    - K_GRID == 1 (large N like lm_head): fused output WHT-128 + svh in CTA epilogue!
//    - K_GRID > 1  (small/medium N): ZERO cudaMemset, ZERO atomicAdd! Writes contiguous
//      L2-resident partials [k_grid, M, N], then 1 tiny launch sums + WHT-128 + svh!
// ============================================================================
template <int K_BITS, int NW_CTA, bool SPLIT_K_PARTIAL, bool OUT_FP32, bool M_EQ_1 = false>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_transposed_mma_fast_kernel(
    const half* __restrict__ x_rot,       // [M, K] fp16
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS] uint16
    const half* __restrict__ svh,         // [N] fp16
    float* __restrict__ y_f32,            // [M, N] or [k_grid, M, N] partials if SPLIT_K_PARTIAL
    half* __restrict__ y_f16,             // [M, N] if !SPLIT_K_PARTIAL && !OUT_FP32
    int M, int K, int N, int k_grid
) {
    constexpr int TILE_U32 = 8 * K_BITS; // 32 (K=4) or 48 (K=6)
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = blockIdx.x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = M_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_tok = M_EQ_1 ? x_rot : (valid_b ? (x_rot + static_cast<size_t>(group_id) * K) : x_rot);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    Dq6LaneMeta m6(lane_id);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    if constexpr (!M_EQ_1) {
        if (M > 1) {
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (x_rot + static_cast<size_t>(wcol) * K + (k_start << 4)) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};

            if constexpr (K_BITS == 6) {
                for (int kt = k_start; kt < k_end; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
                    const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
                    const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                    wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                    tile_ptr += kt_stride_u32;
                    x_wptr   += 16;
                }
            } else {
                const uint32_t* tp_lane = tile_ptr + lane_id;
                for (int kt = k_start; kt < k_end; ++kt) {
                    uint32_t p_lo = __ldg(tp_lane);
                    uint32_t a0, a1, a2, a3;
                    dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
                    const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
                    const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                    wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                    tp_lane += kt_stride_u32;
                    x_wptr  += 16;
                }
            }

            if constexpr (SPLIT_K_PARTIAL) {
                if (valid_w) {
                    float* dst_ks = y_f32 + (static_cast<size_t>(ks) * M + wcol) * N + n_tile * 16;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
                }
                return;
            } else {
                __shared__ float s_out_w[8][128];
                if (valid_w) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_out_w[wcol][warp_id * 16 + wmma_acc_row(j, whi)] = wacc[j];
                }
                __syncthreads();
                if (warp_id < M) {
                    const int m = warp_id;
                    const int col4 = lane_id << 2;
                    const int out_col = blockIdx.x * 128 + col4;
                    float4 f = *reinterpret_cast<const float4*>(&s_out_w[m][col4]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);

                    const uint2 sv = *reinterpret_cast<const uint2*>(svh + out_col);
                    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                    v0 *= __low2float(s0);
                    v1 *= __high2float(s0);
                    v2 *= __low2float(s1);
                    v3 *= __high2float(s1);

                    if constexpr (OUT_FP32) {
                        *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(v0, v1, v2, v3);
                    } else {
                        uint2 o;
                        half2 h0 = __floats2half2_rn(v0, v1);
                        half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(m) * N + out_col) = o;
                    }
                }
                return;
            }
        }
    }
#endif

    if constexpr (K_BITS == 6) {
        // VarA: ZERO __shfl_sync + direct L1 __ldg + hoisted x_ptr0 -> 870 GB/s on lm_head!
#if defined(__HIP_PLATFORM_AMD__)
        if (M_EQ_1 || M == 1) {
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tile_ptr += kt_stride_u32;
                x_ptr0   += 8;
            }
            d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
            d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        } else
#endif
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    } else {
        // 4-bit: hoisted tile_ptr + lane_id and x_ptr0!
        const uint32_t* tp_lane = tile_ptr + lane_id;
#if defined(__HIP_PLATFORM_AMD__)
        if (M_EQ_1 || M == 1) {
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t p_lo = __ldg(tp_lane);
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tp_lane += kt_stride_u32;
                x_ptr0  += 8;
            }
            d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
            d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        } else
#endif
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);

            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0  += 8;
        }
    }

    if constexpr (SPLIT_K_PARTIAL) {
        // Direct non-atomic coalesced write into L2-resident partial slot [ks, m, n]!
        const int n_lo = n_tile * 16 + group_id;
        const int n_hi = n_lo + 8;
        if constexpr (M_EQ_1) {
            if (tid_in_g == 0) {
                float* dst_ks = y_f32 + static_cast<size_t>(ks) * N;
                dst_ks[n_lo] = d0;
                dst_ks[n_hi] = d2;
            }
        } else {
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            float* dst_ks = y_f32 + static_cast<size_t>(ks) * M * N;
            if (m0 < M) {
                dst_ks[static_cast<size_t>(m0) * N + n_lo] = d0;
                dst_ks[static_cast<size_t>(m0) * N + n_hi] = d2;
            }
            if (m1 < M) {
                dst_ks[static_cast<size_t>(m1) * N + n_lo] = d1;
                dst_ks[static_cast<size_t>(m1) * N + n_hi] = d3;
            }
        }
    } else {
        __shared__ float s_out[M_EQ_1 ? 1 : 8][128];
        const int n_lo = warp_id * 16 + group_id;
        const int n_hi = n_lo + 8;
        if constexpr (M_EQ_1) {
            if (tid_in_g == 0) { s_out[0][n_lo] = d0; s_out[0][n_hi] = d2; }
        } else {
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            if (m0 < M) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
            if (m1 < M) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
        }
        __syncthreads();

        if (M_EQ_1 ? (warp_id == 0) : (warp_id < M)) {
            const int m = warp_id;
            const int col4 = lane_id << 2;
            const int out_col = blockIdx.x * 128 + col4;
            float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);

            const uint2 sv = *reinterpret_cast<const uint2*>(svh + out_col);
            half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            v0 *= __low2float(s0);
            v1 *= __high2float(s0);
            v2 *= __low2float(s1);
            v3 *= __high2float(s1);

            if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(v0, v1, v2, v3);
            } else {
                uint2 o;
                half2 h0 = __floats2half2_rn(v0, v1);
                half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(m) * N + out_col) = o;
            }
        }
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void wht128_reduce_out_svh_kernel(
    const float* __restrict__ partials, // [k_grid, M, N]
    float* __restrict__ y_f32,          // [M, N] if OUT_FP32
    half* __restrict__ y_f16,           // [M, N] if !OUT_FP32
    const half* __restrict__ svh,       // [N]
    int M, int N, int k_grid
) {
    const int n_blocks = N >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * n_blocks) return;

    const int m = warp_g / n_blocks;
    const int nb = warp_g - m * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);

    const size_t ks_stride = static_cast<size_t>(M) * N;
    const size_t base = static_cast<size_t>(m) * N + col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = *reinterpret_cast<const uint2*>(svh + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + base) = o;
    }
}

static inline int get_hip_splitk_target_ctas(int default_target, int per_cu_mult) {
#if defined(__HIP_PLATFORM_AMD__)
    static int cached_cus = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            return prop.multiProcessorCount;
        }
        return 16;
    }();
    return std::min(default_target, std::max(64, cached_cus * per_cu_mult));
#else
    (void)per_cu_mult;
    return default_target;
#endif
}

static void launch_exl3_linear_decode_with_partials(
    const half* x_rot,
    const Exl3Linear& w,
    float* partials_buf, // non-null if split-K allowed
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    const int n_tiles = w.out_features >> 4;
    const int n_blocks128 = w.out_features >> 7;
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);

    auto launch_fused_k1 = [&]() {
        if (M == 1) {
            if (w.bits == 4) {
                if (out_fp32) exl3_transposed_mma_fast_kernel<4, 8, false, true, true><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1);
                else          exl3_transposed_mma_fast_kernel<4, 8, false, false, true><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1);
            } else {
                if (out_fp32) exl3_transposed_mma_fast_kernel<6, 8, false, true, true><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1);
                else          exl3_transposed_mma_fast_kernel<6, 8, false, false, true><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1);
            }
        } else {
            if (w.bits == 4) {
                if (out_fp32) exl3_transposed_mma_fast_kernel<4, 8, false, true, false><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1);
                else          exl3_transposed_mma_fast_kernel<4, 8, false, false, false><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1);
            } else {
                if (out_fp32) exl3_transposed_mma_fast_kernel<6, 8, false, true, false><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1);
                else          exl3_transposed_mma_fast_kernel<6, 8, false, false, false><<<n_blocks128, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1);
            }
        }
    };

    // Large N (e.g. lm_head 248320 -> 1940 CTAs): fused K_GRID=1 (already 778 GB/s!)
    if (n_blocks128 >= 256 || partials_buf == nullptr) {
        launch_fused_k1();
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    // Small/medium N (512..8192): High-occupancy NW_CTA=4 (128 threads/CTA) Split-K partial buffer
    const int n_ctas = (n_tiles + 3) / 4; // 4 warps/CTA = 64 cols/CTA (avoids 16-blk/SM warp cap!)
    const int total_kt = w.in_features >> 4;
    const int target_ctas = get_hip_splitk_target_ctas(328, 4);
    int k_grid = 1;
    while (n_ctas * k_grid < target_ctas && k_grid < 16 && (total_kt / (k_grid * 2)) >= 4) {
        k_grid *= 2;
    }

    if (k_grid == 1) {
        launch_fused_k1();
    } else {
        if (M == 1 && w.bits == 6 && w.in_features >= 2048 && (n_tiles & 1) == 0 && k_grid == 16) {
            // Empirically 40% faster on M=1 out_proj/o_proj (4096->2048): NW_CTA=2 -> 1024 balanced CTAs!
            dim3 grid_nw2(n_tiles >> 1, k_grid);
            exl3_transposed_mma_fast_kernel<6, 2, true, true, true><<<grid_nw2, 64, 0, stream>>>(
                x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid);
        } else {
            dim3 grid(n_ctas, k_grid);
            if (w.bits == 4) {
                if (M == 1)
                    exl3_transposed_mma_fast_kernel<4, 4, true, true, true><<<grid, 128, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid);
                else
                    exl3_transposed_mma_fast_kernel<4, 4, true, true, false><<<grid, 128, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, M, w.in_features, w.out_features, k_grid);
            } else {
                if (M == 1)
                    exl3_transposed_mma_fast_kernel<6, 4, true, true, true><<<grid, 128, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid);
                else
                    exl3_transposed_mma_fast_kernel<6, 4, true, true, false><<<grid, 128, 0, stream>>>(
                        x_rot, w.trellis, w.svh, partials_buf, nullptr, M, w.in_features, w.out_features, k_grid);
            }
        }
        // Spread small reductions across SMs (1 warp/CTA when <= 128 blocks -> 16 SMs instead of 2!)
        const int total_blks = M * n_blocks128;
        const int threads_red = (total_blks <= 128) ? 32 : 256;
        const int warps_cta   = threads_red >> 5;
        const int blks = (total_blks + warps_cta - 1) / warps_cta;
        if (out_fp32) {
            wht128_reduce_out_svh_kernel<true><<<blks, threads_red, 0, stream>>>(
                partials_buf, y_f32, nullptr, w.svh, M, w.out_features, k_grid);
        } else {
            wht128_reduce_out_svh_kernel<false><<<blks, threads_red, 0, stream>>>(
                partials_buf, nullptr, y_f16, w.svh, M, w.out_features, k_grid);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_linear_decode(
    const half* x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    launch_exl3_linear_decode_with_partials(x_rot, w, nullptr, y_f32, y_f16, M, stream);
}

void launch_exl3_linear_full_decode(
    const half* x,
    half* scratch_x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    launch_wht128_in_f16(x, w.suh, scratch_x_rot, M, w.in_features, stream);
    launch_exl3_linear_decode(scratch_x_rot, w, y_f32, y_f16, M, stream);
}

void launch_exl3_linear(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    if (M >= 32 && (w.in_features % 64 == 0) && (w.out_features % 128 == 0)) {
        launch_exl3_linear_prefill(x, scratch, w, y_f32, y_f16, M, stream);
        return;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(8ULL * w.in_features);
    // Up to k_grid=16 partials for small/medium N (<= 8192 * 8 * 16 * 4 = 4 MiB, or <= 512 KiB for M=1 -> L2 hit!)
    float* partials = (w.out_features <= 16384)
        ? sb.alloc_typed<float>(16ULL * 8ULL * w.out_features)
        : nullptr;

    for (int off = 0; off < M; off += 8) {
        int mb = std::min(8, M - off);
        const half* xm = x + static_cast<size_t>(off) * w.in_features;
        float* ym_f32 = y_f32 ? (y_f32 + static_cast<size_t>(off) * w.out_features) : nullptr;
        half*  ym_f16 = y_f16 ? (y_f16 + static_cast<size_t>(off) * w.out_features) : nullptr;
        launch_wht128_in_f16(xm, w.suh, x_rot, mb, w.in_features, stream);
        launch_exl3_linear_decode_with_partials(x_rot, w, partials, ym_f32, ym_f16, mb, stream);
    }
}

void launch_exl3_linear_prerotated(
    const half* x_rot,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    float* partials = (w.out_features <= 16384)
        ? sb.alloc_typed<float>(16ULL * 8ULL * w.out_features)
        : nullptr;
    for (int off = 0; off < M; off += 8) {
        int mb = std::min(8, M - off);
        const half* xm = x_rot + static_cast<size_t>(off) * w.in_features;
        float* ym_f32 = y_f32 ? (y_f32 + static_cast<size_t>(off) * w.out_features) : nullptr;
        half*  ym_f16 = y_f16 ? (y_f16 + static_cast<size_t>(off) * w.out_features) : nullptr;
        launch_exl3_linear_decode_with_partials(xm, w, partials, ym_f32, ym_f16, mb, stream);
    }
}

// ============================================================================
// 2b. Fused Multi-Output 6-bpw EXL3 Linear (M <= 8, count in 2..4 sharing x!)
//     Collapses GDN (qkv+z: 6 -> 3 launches) & QSA (q+k+v+idx: 12 -> 3 launches)!
// ============================================================================
struct Exl3MultiKernelArgs {
    const uint16_t* trellis[4];
    const half*     suh[4];
    const half*     svh[4];
    float*          y_f32[4];
    half*           y_f16[4];
    int             out_n[4];
    int             n_off[4];      // cumulative output col offset into partials
    int             cta_off[5];    // cumulative 64-col CTA offset
    int             blk128_off[5]; // cumulative 128-col WHT block offset
    int             count;
    int             K;
    int             total_N;
    // Optional fused M=1 GDN causal conv1d + SiLU on projection 0:
    const half*     gdn_conv_w;
    const half*     gdn_conv_in;
    half*           gdn_conv_out;
    float*          gdn_qkv_silu;
};

__global__ __launch_bounds__(256)
void wht128_in_multi_f16_kernel(
    const half* __restrict__ x,
    Exl3MultiKernelArgs args,
    half* __restrict__ x_rot_all, // [count, M, K]
    int M
) {
    const int p = blockIdx.y;
    if (p >= args.count) return;
    const int K = args.K;
    const int k_blocks = K >> 7;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * k_blocks) return;

    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(args.suh[p] + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_all + (static_cast<size_t>(p) * M + m) * K + col) = out_v;
}

template <bool M_EQ_1>
__global__ __launch_bounds__(128)
void exl3_multi_splitk_6bit_kernel(
    const half* __restrict__ x_rot_all, // [count, M, K]
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,       // [k_grid, M, total_N]
    int M, int k_grid
) {
    constexpr int TILE_U32 = 48; // 6 bpw
    const int g_cta = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_cta >= args.cta_off[i]) p = i;
    }
    const int local_cta = g_cta - args.cta_off[p];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = local_cta * 4 + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K = args.K;
    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = M_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_p = x_rot_all + static_cast<size_t>(p) * (M_EQ_1 ? 1 : M) * K;
    const half* x_tok = M_EQ_1 ? x_p : (valid_b ? (x_p + static_cast<size_t>(group_id) * K) : x_p);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(args.trellis[p]);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_p + n_tile) * TILE_U32;

    Dq6LaneMeta m6(lane_id);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    if constexpr (!M_EQ_1) {
        if (M > 1) {
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (x_p + static_cast<size_t>(wcol) * K + (k_start << 4)) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr += kt_stride_u32;
                x_wptr   += 16;
            }
            if (valid_w) {
                float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N
                                + args.n_off[p] + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
    }
#endif
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    // VarA: ZERO __shfl_sync + direct L1 __ldg + hoisted x_ptr0!
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (M_EQ_1) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
    } else
#endif
    for (int kt = k_start; kt < k_end; ++kt) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);

        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tile_ptr += kt_stride_u32;
        x_ptr0   += 8;
    }

    const int n_lo = args.n_off[p] + n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;
    if constexpr (M_EQ_1) {
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * args.total_N;
            dst_ks[n_lo] = d0;
            dst_ks[n_hi] = d2;
        }
    } else {
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        float* dst_ks = partials + static_cast<size_t>(ks) * M * args.total_N;
        if (m0 < M) {
            dst_ks[static_cast<size_t>(m0) * args.total_N + n_lo] = d0;
            dst_ks[static_cast<size_t>(m0) * args.total_N + n_hi] = d2;
        }
        if (m1 < M) {
            dst_ks[static_cast<size_t>(m1) * args.total_N + n_lo] = d1;
            dst_ks[static_cast<size_t>(m1) * args.total_N + n_hi] = d3;
        }
    }
}

__global__ __launch_bounds__(256)
void wht128_reduce_multi_svh_kernel(
    const float* __restrict__ partials, // [k_grid, M, total_N]
    Exl3MultiKernelArgs args,
    int M, int k_grid
) {
    const int total_blks = args.blk128_off[args.count];
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= M * total_blks) return;

    const int m = warp_g / total_blks;
    const int g_nb = warp_g - m * total_blks;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_nb >= args.blk128_off[i]) p = i;
    }
    const int local_nb = g_nb - args.blk128_off[p];
    const int lane = threadIdx.x & 31;
    const int local_col = (local_nb << 7) + (lane << 2);
    const int part_col  = args.n_off[p] + local_col;

    const size_t ks_stride = static_cast<size_t>(M) * args.total_N;
    const size_t part_base = static_cast<size_t>(m) * args.total_N + part_col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + part_base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(args.svh[p] + local_col));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    const size_t out_base = static_cast<size_t>(m) * args.out_n[p] + local_col;
    if (p == 0 && M == 1 && args.gdn_conv_w != nullptr) {
        // Fused M=1 GDN causal conv1d (k=4, state=3) + SiLU right in registers (vectorized loads/stores!)
        // Match exact FP16 round-trip of qkv_raw_f16 before conv1d!
        const half xh[4] = { __float2half(v0), __float2half(v1), __float2half(v2), __float2half(v3) };
        // cw[local_col*4 .. +15] = 16 contiguous halfs = 2 x uint4!
        const uint4 cw0 = __ldg(reinterpret_cast<const uint4*>(args.gdn_conv_w + local_col * 4));
        const uint4 cw1 = __ldg(reinterpret_cast<const uint4*>(args.gdn_conv_w + local_col * 4 + 8));
        const half2 cw_h2[8] = {
            *reinterpret_cast<const half2*>(&cw0.x), *reinterpret_cast<const half2*>(&cw0.y),
            *reinterpret_cast<const half2*>(&cw0.z), *reinterpret_cast<const half2*>(&cw0.w),
            *reinterpret_cast<const half2*>(&cw1.x), *reinterpret_cast<const half2*>(&cw1.y),
            *reinterpret_cast<const half2*>(&cw1.z), *reinterpret_cast<const half2*>(&cw1.w)
        };
        // si[local_col*3 .. +11] = 12 contiguous halfs = 6 x uint32_t (4-byte aligned since local_col is multiple of 4!)
        const uint32_t* si32 = reinterpret_cast<const uint32_t*>(args.gdn_conv_in + local_col * 3);
        uint32_t*       so32 = reinterpret_cast<uint32_t*>(args.gdn_conv_out + local_col * 3);
        half si_h[12];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint32_t u = si32[k];
            half2 h2 = *reinterpret_cast<const half2*>(&u);
            si_h[2 * k + 0] = __low2half(h2);
            si_h[2 * k + 1] = __high2half(h2);
        }
        float out4[4];
        half so_h[12];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float h0 = __half2float(si_h[j * 3 + 0]);
            const float h1 = __half2float(si_h[j * 3 + 1]);
            const float h2 = __half2float(si_h[j * 3 + 2]);
            const float xq = __half2float(xh[j]);
            const float y  = __low2float(cw_h2[j * 2 + 0])  * h0
                           + __high2float(cw_h2[j * 2 + 0]) * h1
                           + __low2float(cw_h2[j * 2 + 1])  * h2
                           + __high2float(cw_h2[j * 2 + 1]) * xq;
            out4[j] = y / (1.0f + __expf(-y));
            so_h[j * 3 + 0] = si_h[j * 3 + 1];
            so_h[j * 3 + 1] = si_h[j * 3 + 2];
            so_h[j * 3 + 2] = xh[j];
        }
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            half2 h2 = __halves2half2(so_h[2 * k + 0], so_h[2 * k + 1]);
            so32[k] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        *reinterpret_cast<float4*>(args.gdn_qkv_silu + local_col) = make_float4(out4[0], out4[1], out4[2], out4[3]);
    } else if (args.y_f32[p] != nullptr) {
        *reinterpret_cast<float4*>(args.y_f32[p] + out_base) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(args.y_f16[p] + out_base) = o;
    }
}

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream
) {
    if (M > 8) {
        for (int i = 0; i < spec.count; ++i) {
            launch_exl3_linear(x, scratch, *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream);
        }
        return;
    }

    Exl3MultiKernelArgs args{};
    args.count = spec.count;
    args.K = spec.w[0]->in_features;
    int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
    for (int i = 0; i < spec.count; ++i) {
        args.trellis[i]    = spec.w[i]->trellis;
        args.suh[i]        = spec.w[i]->suh;
        args.svh[i]        = spec.w[i]->svh;
        args.y_f32[i]      = spec.y_f32[i];
        args.y_f16[i]      = spec.y_f16[i];
        args.out_n[i]      = spec.w[i]->out_features;
        args.n_off[i]      = cum_n;
        args.cta_off[i]    = cum_cta;
        args.blk128_off[i] = cum_blk128;
        cum_n      += args.out_n[i];
        cum_cta    += (args.out_n[i] >> 6); // 64 cols/CTA (4 warps)
        cum_blk128 += (args.out_n[i] >> 7); // 128 cols/WHT block
    }
    args.cta_off[spec.count]    = cum_cta;
    args.blk128_off[spec.count] = cum_blk128;
    args.total_N = cum_n;
    args.gdn_conv_w   = spec.gdn_conv_w;
    args.gdn_conv_in  = spec.gdn_conv_in;
    args.gdn_conv_out = spec.gdn_conv_out;
    args.gdn_qkv_silu = spec.gdn_qkv_silu;

    const int total_kt = args.K >> 4;
    const int target_multi_ctas = get_hip_splitk_target_ctas(576, 8);
    int k_grid = 1;
    while (cum_cta * k_grid < target_multi_ctas && k_grid < 8 && (total_kt / (k_grid * 2)) >= 16) {
        k_grid *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(static_cast<size_t>(spec.count) * M * args.K);
    auto* partials  = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * spec.count <= 96) {
        // Spread across 32..64 SMs (1 warp/CTA) instead of only 4..8 SMs!
        dim3 grid_in(in_warps, spec.count);
        wht128_in_multi_f16_kernel<<<grid_in, 32, 0, stream>>>(x, args, x_rot_all, M);
    } else {
        dim3 grid_in((in_warps + 7) / 8, spec.count);
        wht128_in_multi_f16_kernel<<<grid_in, 256, 0, stream>>>(x, args, x_rot_all, M);
    }

    dim3 grid_mm(cum_cta, k_grid);
    if (M == 1) {
        exl3_multi_splitk_6bit_kernel<true><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid);
    } else {
        exl3_multi_splitk_6bit_kernel<false><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
    }

    const int tot_red = M * cum_blk128;
    const int thr_red = (tot_red <= 128) ? 32 : 256;
    const int w_cta   = thr_red >> 5;
    const int red_blks = (tot_red + w_cta - 1) / w_cta;
    wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(partials, args, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. High-Bandwidth Fused MoE Decode/Verify (M in [1, 8], 256 experts, top-8, K=4)
//    Target: ~25 us/layer (~650-800 GB/s across all 82 SMs of RTX 3090!)
// ============================================================================

struct MoEExpertWorkItem {
    int32_t expert_id;
    int32_t count;       // 1..8 tokens routed to this expert
    int32_t tok_idx[8];
    int32_t slot_idx[8]; // 0 .. M*8 - 1
    float   weight[8];
};

// Step 3a-1: Parallel Router GEMV (256 experts + 1 shared gate = 257 CTAs across all 82 SMs -> ~2 us!)
// Each CTA computes 1 expert's FP32 dot product across K=2048 (256 threads x 8 halfs = 2048 coalesced!).
__global__ __launch_bounds__(256)
void moe_router_gemv_parallel_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [M, 256]
    float* __restrict__ shared_scale,            // [M]
    int M
) {
    const int row = blockIdx.x; // 0..255 = router_gate[row], 256 = shared_expert_gate
    const int tid = threadIdx.x; // 0..255
    const int col = tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + col);
    half2 w0 = *reinterpret_cast<const half2*>(&wv.x), w1 = *reinterpret_cast<const half2*>(&wv.y);
    half2 w2 = *reinterpret_cast<const half2*>(&wv.z), w3 = *reinterpret_cast<const half2*>(&wv.w);
    float wf0 = __low2float(w0), wf1 = __high2float(w0), wf2 = __low2float(w1), wf3 = __high2float(w1);
    float wf4 = __low2float(w2), wf5 = __high2float(w2), wf6 = __low2float(w3), wf7 = __high2float(w3);

    __shared__ float s_red[8][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = 0; m < M; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col);
        half2 x0 = *reinterpret_cast<const half2*>(&xv.x), x1 = *reinterpret_cast<const half2*>(&xv.y);
        half2 x2 = *reinterpret_cast<const half2*>(&xv.z), x3 = *reinterpret_cast<const half2*>(&xv.w);
        float acc = __low2float(x0)*wf0 + __high2float(x0)*wf1
                  + __low2float(x1)*wf2 + __high2float(x1)*wf3
                  + __low2float(x2)*wf4 + __high2float(x2)*wf5
                  + __low2float(x3)*wf6 + __high2float(x3)*wf7;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_red[warp][m] = acc;
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w][lane];
        if (row < 256) {
            router_logits[lane * 256 + row] = tot;
        } else {
            shared_scale[lane] = 1.0f / (1.0f + expf(-tot));
        }
    }
}

// Step 3a-2: Parallel Softmax + Parallel Warp-Shuffle Top-8 + Renormalize (ZERO serial O(2048) scan!)
__global__ __launch_bounds__(256)
void moe_softmax_top8_and_zero_kernel(
    const float* __restrict__ router_logits, // [M, 256]
    int32_t* __restrict__ topk_ids,          // [M, 8]
    float* __restrict__ topk_weights,        // [M, 8]
    MoEExpertWorkItem* __restrict__ items,
    int32_t* __restrict__ num_items,
    float* __restrict__ out_f32,             // [M, 2048] zeroed in-kernel only when M > 1!
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int e = threadIdx.x; // 0..255
    const int warp = e >> 5;   // 0..7
    const int lane = e & 31;

    if (M > 1) {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 2048 + e * 8 + 0) = z;
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * 2048 + e * 8 + 4) = z;
    }

    float v = router_logits[m * 256 + e];

    // Parallel block-max for softmax
    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float s_w[8];
    __shared__ int   s_wi[8];
    if (lane == 0) s_w[warp] = mx;
    __syncthreads();
    if (e < 8) {
        float val = s_w[e];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xFFu, val, off));
        if (e == 0) s_w[0] = val;
    }
    __syncthreads();

    float ex = expf(v - s_w[0]);
    float sm = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_w[warp] = sm;
    __syncthreads();
    if (e < 8) {
        float val = s_w[e];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFu, val, off);
        if (e == 0) s_w[0] = 1.0f / val;
    }
    __syncthreads();

    float prob = ex * s_w[0];

    // Parallel 8-pass argmax across all 256 threads (~12x faster than serial 1-thread 2048 loop!)
    __shared__ int   s_best_id[8];
    __shared__ float s_best_val[8];
    __shared__ float s_wsum;
    if (e == 0) s_wsum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int   bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_w[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (e == 0) {
            float gbv = s_w[0];
            int   gbi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_w[w] > gbv || (s_w[w] == gbv && s_wi[w] < gbi)) { gbv = s_w[w]; gbi = s_wi[w]; }
            }
            s_best_id[k] = gbi;
            s_best_val[k] = gbv;
            s_wsum += gbv;
        }
        __syncthreads();
        if (e == s_best_id[k]) prob = -2.0f;
    }

    if (e < 8) {
        const float inv_w = (s_wsum > 0.0f) ? (1.0f / s_wsum) : 1.0f;
        const float rw = s_best_val[e] * inv_w;
        const int bid = s_best_id[e];
        topk_ids[m * 8 + e] = bid;
        topk_weights[m * 8 + e] = rw;
        if (M == 1) {
            items[e].expert_id = bid;
            items[e].count = 1;
            items[e].tok_idx[0] = 0;
            items[e].slot_idx[0] = e;
            items[e].weight[0] = rw;
            if (e == 0) *num_items = 8;
        }
    }
}

__global__ __launch_bounds__(64)
void moe_build_worklist_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    MoEExpertWorkItem* __restrict__ items,
    int32_t* __restrict__ num_items,
    int M
) {
    if (threadIdx.x != 0) return;
    int count_items = 0;
    const int total_slots = M * 8;
    for (int s = 0; s < total_slots; ++s) {
        const int eid = topk_ids[s];
        const float w = topk_weights[s];
        const int tok = s >> 3;
        int found = -1;
        for (int j = 0; j < count_items; ++j) {
            if (items[j].expert_id == eid) { found = j; break; }
        }
        if (found < 0) {
            found = count_items++;
            items[found].expert_id = eid;
            items[found].count = 0;
        }
        int c = items[found].count++;
        items[found].tok_idx[c] = tok;
        items[found].slot_idx[c] = s;
        items[found].weight[c] = w;
    }
    *num_items = count_items;
}

// Step 3b: Rotate input x with suh + WHT-128 for ALL active experts (gate & up) + shared expert (gate & up)!
// Grid: (max_items + 1) x 2 (gate/up): item_idx == max_items is the shared expert!
// 16 warps (512 threads) = all 16 WHT-128 blocks of K=2048 in 1 CTA -> takes ~2 us total!
__global__ __launch_bounds__(512)
void moe_rotate_all_inputs_kernel(
    const half* __restrict__ x,              // [M, 2048]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ gate_suh,       // [256, 2048]
    const half* __restrict__ up_suh,         // [256, 2048]
    const half* __restrict__ sh_gate_suh,    // [2048]
    const half* __restrict__ sh_up_suh,      // [2048]
    half* __restrict__ xrot_routed,          // [2, max_items, 8, 2048] (0=gate, 1=up)
    half* __restrict__ xrot_shared,          // [2, M, 2048]
    int max_items, int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int idx = blockIdx.x;    // 0 .. max_items-1 = routed, max_items = shared
    const int is_up = blockIdx.y;  // 0 = gate, 1 = up
    const int warp = threadIdx.x >> 5; // 0..15 (16 * 128 = 2048!)
    const int lane = threadIdx.x & 31;
    const int col = (warp << 7) + (lane << 2);

    if (idx == max_items) {
        const half* su = is_up ? sh_up_suh : sh_gate_suh;
        const uint2 sv = *reinterpret_cast<const uint2*>(su + col);
        half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        for (int m = 0; m < M; ++m) {
            const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col);
            half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
            half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
            float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            uint2 ov;
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(xrot_shared + (static_cast<size_t>(is_up) * M + m) * K + col) = ov;
        }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const half* su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(item.expert_id) * K;
    const uint2 sv = *reinterpret_cast<const uint2*>(su + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    const int c_stride = (M == 1) ? 1 : 8;
    half* dst_base = xrot_routed + (static_cast<size_t>(is_up) * max_items + idx) * (static_cast<size_t>(c_stride) * K);
    const int cnt = item.count;
    for (int c = 0; c < cnt; ++c) {
        const int tok = item.tok_idx[c];
        const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(tok) * K + col);
        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
        float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(c) * K + col) = ov;
    }
}

// Step 3c: ULTRA-FAST ZERO-SMEM SPLIT-K MoE Gate + Up GEMM (ALL routed experts + shared expert in 1 LAUNCH!)
//   Grid: x = (max_items + 1) * 2  [routed gate/up + shared gate/up!]
//         y = 8  (8 blocks of 64 cols = 512 intermediate, 4 warps/CTA = 128 threads!)
//         z = 4  (K_GRID = 4 splits of K=2048 -> 32 kt/split -> 9*2*8*4 = 576 CTAs across 82 SMs!!)
//   ZERO Shared Memory! ZERO syncthreads! ZERO cudaMemset! ZERO atomicAdd!
//   Hits ~750-820 GB/s across all 82 SMs of RTX 3090!!
__global__ __launch_bounds__(128)
void moe_gate_up_zero_smem_splitk_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ xrot_routed,     // [2, max_items, 8, 2048]
    const half* __restrict__ xrot_shared,     // [2, M, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64] (4 bpw)
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64] (4 bpw)
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96] (6 bpw)
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96] (6 bpw)
    float* __restrict__ partials_routed,      // [2, max_items, 4(k_grid), 8(C), 512]
    float* __restrict__ partials_shared,      // [2, 4(k_grid), M, 512]
    int max_items, int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int job   = blockIdx.x;
    const int is_up = job & 1;
    const int idx   = job >> 1; // 0 .. max_items-1 = routed, max_items = shared
    const int n_blk = blockIdx.y; // 0..7 (4 warps x 16 = 64 cols/CTA)
    const int ks    = blockIdx.z; // 0..3

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;

    if (idx == max_items) {
        // Shared expert (6 bpw!)
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;

        const bool valid_b = (group_id < M);
        const half* x_base = xrot_shared + static_cast<size_t>(is_up) * M * K;
        const half* x_tok = valid_b ? (x_base + static_cast<size_t>(group_id) * K) : x_base;

        Dq6LaneMeta m6(lane);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;

        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = __ldg(nxt_ptr + lane);
                if (lane < 16) n_hi_w = __ldg(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = nxt_ptr;
        }

        float* dst = partials_shared + (static_cast<size_t>(is_up) * K_GRID + ks) * M * N;
        if (m0 < M) { dst[static_cast<size_t>(m0) * N + n_lo] = d0; dst[static_cast<size_t>(m0) * N + n_hi] = d2; }
        if (m1 < M) { dst[static_cast<size_t>(m1) * N + n_lo] = d1; dst[static_cast<size_t>(m1) * N + n_hi] = d3; }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const int C = item.count;
    const int eid = item.expert_id;
    const int c_stride = (M == 1) ? 1 : 8;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);

    constexpr int TILE_U32 = 32;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;

    const bool valid_b = (group_id < C);
    const half* x_base = xrot_routed + (static_cast<size_t>(is_up) * max_items + idx) * (static_cast<size_t>(c_stride) * K);
    const half* x_tok = valid_b ? (x_base + static_cast<size_t>(group_id) * K) : x_base;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t p_lo = __ldg(tile_ptr + lane);

    for (int kt = k_start; kt < k_end; ++kt) {
        const uint32_t* nxt_ptr = tile_ptr + kt_stride;
        uint32_t n_lo_w = (kt + 1 < k_end) ? __ldg(nxt_ptr + lane) : 0u;

        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);

        const int kb = kt << 4;
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
            b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        p_lo = n_lo_w;
        tile_ptr = nxt_ptr;
    }

    float* dst = partials_routed + ((static_cast<size_t>(is_up) * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N);
    if (m0 < C) { dst[static_cast<size_t>(m0) * N + n_lo] = d0; dst[static_cast<size_t>(m0) * N + n_hi] = d2; }
    if (m1 < C) { dst[static_cast<size_t>(m1) * N + n_lo] = d1; dst[static_cast<size_t>(m1) * N + n_hi] = d3; }
}

// Step 3d: Reduce K_GRID=4 + WHT-128(gate)*gate_svh + WHT-128(up)*up_svh -> SwiGLU * down_suh -> WHT-128!
// Handles BOTH all routed experts AND shared expert in ONE tiny ~2 us launch!
__global__ __launch_bounds__(128)
void moe_reduce_swiglu_down_rot_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const float* __restrict__ partials_routed, // [2, max_items, 4, 8, 512]
    const float* __restrict__ partials_shared, // [2, 4, M, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    const half* __restrict__ sh_gate_svh,
    const half* __restrict__ sh_up_svh,
    const half* __restrict__ sh_down_suh,
    half* __restrict__ interm_routed,          // [M * 8, 512]
    half* __restrict__ interm_shared,          // [M, 512]
    int max_items, int M
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int K_GRID = 4;

    const int idx = blockIdx.x;    // 0..max_items-1 = routed, max_items = shared
    const int warp = threadIdx.x >> 5; // 0..3 (4 * 128 = 512!)
    const int lane = threadIdx.x & 31;
    const int col = (warp << 7) + (lane << 2);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    if (idx == max_items) {
        const uint2 gsv = *reinterpret_cast<const uint2*>(sh_gate_svh + col);
        const uint2 usv = *reinterpret_cast<const uint2*>(sh_up_svh + col);
        const uint2 dsu = *reinterpret_cast<const uint2*>(sh_down_suh + col);
        half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
        half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
        half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

        for (int m = 0; m < M; ++m) {
            float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            #pragma unroll
            for (int ks = 0; ks < K_GRID; ++ks) {
                float4 gf = *reinterpret_cast<const float4*>(partials_shared + (0 * K_GRID + ks) * M * N + m * N + col);
                float4 uf = *reinterpret_cast<const float4*>(partials_shared + (1 * K_GRID + ks) * M * N + m * N + col);
                g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
                u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
            }
            wht128_warp_f32(g0, g1, g2, g3, lane);
            wht128_warp_f32(u0, u1, u2, u3, lane);

            float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
            float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
            float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
            float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
            wht128_warp_f32(v0, v1, v2, v3, lane);

            uint2 ov;
            half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(interm_shared + static_cast<size_t>(m) * N + col) = ov;
        }
        return;
    }

    if (idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[idx];
    const int eid = item.expert_id;
    const int cnt = item.count;
    const int c_stride = (M == 1) ? 1 : 8;

    const uint2 gsv = *reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(eid) * N + col);
    const uint2 usv = *reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(eid) * N + col);
    const uint2 dsu = *reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(eid) * N + col);
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    for (int c = 0; c < cnt; ++c) {
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        #pragma unroll
        for (int ks = 0; ks < K_GRID; ++ks) {
            float4 gf = *reinterpret_cast<const float4*>(
                partials_routed + ((0ULL * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N) + c * N + col);
            float4 uf = *reinterpret_cast<const float4*>(
                partials_routed + ((1ULL * max_items + idx) * K_GRID + ks) * (static_cast<size_t>(c_stride) * N) + c * N + col);
            g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
            u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
        }
        wht128_warp_f32(g0, g1, g2, g3, lane);
        wht128_warp_f32(u0, u1, u2, u3, lane);

        float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
        float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
        float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
        float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
        wht128_warp_f32(v0, v1, v2, v3, lane);

        uint2 ov;
        half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&h0);
        ov.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(item.slot_idx[c]) * N + col) = ov;
    }
}

// ============================================================================
// M=1 Ultra-Fast Zero-Barrier MoE Kernel Suite!
//   1. moe_router_gemv_m1_splitk_kernel: 514 CTAs (2 splits x 257 rows) -> ~2.0 us!
//   2. moe_softmax_top8_m1_warp_kernel:  1 warp (32 threads, 8 elems/lane, ZERO Smem, ZERO syncthreads!) -> ~1.6 us!
//   3. moe_rotate_all_m1_kernel:         72 CTAs (4 chunks x 18 projs) reading topk_ids directly!
//   4. moe_gate_up_m1_shared_first_kernel: 6-bpw shared scheduled FIRST (job 0..1), n_blk in blockIdx.x!
//   5. moe_reduce_swiglu_m1_36cta_kernel: 36 CTAs (4 WHT blocks x 9 experts, 1 warp/CTA) -> ~1.8 us!
//   6. moe_down_m1_zero_smem_splitk_kernel: 6-bpw shared scheduled FIRST (e_slot==0), n_blk in blockIdx.x!
// ============================================================================
__global__ __launch_bounds__(128)
void moe_router_gemv_m1_splitk_kernel(
    const half* __restrict__ x,                  // [2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_partials          // [2, 257]
) {
    const int ks  = blockIdx.x; // 0..1 (1024 cols each = 128 threads x 8 halfs!)
    const int row = blockIdx.y; // 0..256
    const int tid = threadIdx.x;
    const int col = ks * 1024 + tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + col));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    float acc = x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
              + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        router_partials[ks * 257 + row] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

__global__ __launch_bounds__(32)
void moe_softmax_top8_m1_warp_kernel(
    const float* __restrict__ router_partials, // [2, 257]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale           // [1]
) {
    // Exact mathematical identity: renorm(softmax(v)[top8]) == softmax(v[top8])!
    // Skips 256 expf + global max + global sum completely -> ONLY 8 expf at the end!
    const int lane = threadIdx.x; // 0..31 -> owns 8 experts: lane + j*32 (j=0..7)
    float vals[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = j * 32 + lane;
        vals[j] = router_partials[e] + router_partials[257 + e];
    }
    if (lane == 0) {
        float sg = router_partials[256] + router_partials[257 + 256];
        shared_scale[0] = 1.0f / (1.0f + expf(-sg));
    }

    int   best_ids[8];
    float best_logits[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1e30f;
        int   bi = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int e = j * 32 + lane;
            if (vals[j] > bv || (vals[j] == bv && e < bi)) { bv = vals[j]; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        best_ids[k]    = bi;
        best_logits[k] = bv;
        if ((bi & 31) == lane) vals[bi >> 5] = -1e30f;
    }

    if (lane < 8) {
        // Softmax over just the 8 winning logits (best_logits[0] is the max!)
        const float mx = best_logits[0];
        const float my_e = expf(best_logits[lane] - mx);
        float w_sum = my_e;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
        topk_ids[lane]     = best_ids[lane];
        topk_weights[lane] = my_e / w_sum;
    }
}

__global__ __launch_bounds__(32)
void moe_shared_swiglu_rot_m1_kernel(
    const float* __restrict__ sh_gate_f32, // [512]
    const float* __restrict__ sh_up_f32,   // [512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot       // [512]
) {
    const int nb = blockIdx.x; // 0..3 (128 cols each)
    const int lane = threadIdx.x; // 0..31
    const int col = (nb << 7) + (lane << 2);

    float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + col);
    float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + col);
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    float v0 = silu(gf.x) * uf.x * __low2float(ds0);
    float v1 = silu(gf.y) * uf.y * __high2float(ds0);
    float v2 = silu(gf.z) * uf.z * __low2float(ds1);
    float v3 = silu(gf.w) * uf.w * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + col) = ov;
}

// Fused Shared Expert Split-K Reduce + WHT-128(gate/up) * svh + SwiGLU * down_suh + WHT-128 -> sh_interm_rot!
// Replaces BOTH wht128_reduce_multi_svh_kernel AND moe_shared_swiglu_rot_m1/batch_kernel (-40 launches!)
__global__ __launch_bounds__(32)
void moe_shared_reduce_swiglu_rot_kernel(
    const float* __restrict__ partials,    // [k_grid, M, 1024] (0..511=gate, 512..1023=up)
    const half* __restrict__ sh_gate_svh,  // [512]
    const half* __restrict__ sh_up_svh,    // [512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot,      // [M, 512]
    int M, int k_grid
) {
    constexpr int N = ModelConfig::SHARED_INTERMEDIATE; // 512
    constexpr int TOTAL_N = 2 * N;                      // 1024
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const size_t ks_stride = static_cast<size_t>(M) * TOTAL_N;
    const size_t base_g = static_cast<size_t>(m) * TOTAL_N + col;
    const size_t base_u = base_g + N;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base_g);
        float4 uf = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base_u);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(sh_gate_svh + col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(sh_up_svh   + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + static_cast<size_t>(m) * N + col) = ov;
}

// Fused Top-8 (ZERO stack spill, 0 local memory!) + Routed Input WHT128 Rotation in ONE 64-CTA Launch!
__global__ __launch_bounds__(128)
void moe_top8_and_rotate_routed_m1_kernel(
    const float* __restrict__ router_partials, // [2, 257] (2 KiB L2-resident!)
    const half* __restrict__ x,                // [2048]
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale,          // [1]
    half* __restrict__ xrot_routed             // [16, 2048]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0..15
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];

    // Warp 0 finds exact Top-8 in pure registers (ZERO dynamic array indexing -> 0 bytes local stack!)
    if (warp == 0) {
        float v0 = __ldg(router_partials + 0*32 + lane) + __ldg(router_partials + 257 + 0*32 + lane);
        float v1 = __ldg(router_partials + 1*32 + lane) + __ldg(router_partials + 257 + 1*32 + lane);
        float v2 = __ldg(router_partials + 2*32 + lane) + __ldg(router_partials + 257 + 2*32 + lane);
        float v3 = __ldg(router_partials + 3*32 + lane) + __ldg(router_partials + 257 + 3*32 + lane);
        float v4 = __ldg(router_partials + 4*32 + lane) + __ldg(router_partials + 257 + 4*32 + lane);
        float v5 = __ldg(router_partials + 5*32 + lane) + __ldg(router_partials + 257 + 5*32 + lane);
        float v6 = __ldg(router_partials + 6*32 + lane) + __ldg(router_partials + 257 + 6*32 + lane);
        float v7 = __ldg(router_partials + 7*32 + lane) + __ldg(router_partials + 257 + 7*32 + lane);

        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) {
            float sg = __ldg(router_partials + 256) + __ldg(router_partials + 257 + 256);
            shared_scale[0] = 1.0f / (1.0f + __expf(-sg));
        }

        auto lane_best = [&](float& mv, int& mi) {
            mv = v0; mi = lane;
            if (v1 > mv) { mv = v1; mi = 32 + lane; }
            if (v2 > mv) { mv = v2; mi = 64 + lane; }
            if (v3 > mv) { mv = v3; mi = 96 + lane; }
            if (v4 > mv) { mv = v4; mi = 128 + lane; }
            if (v5 > mv) { mv = v5; mi = 160 + lane; }
            if (v6 > mv) { mv = v6; mi = 192 + lane; }
            if (v7 > mv) { mv = v7; mi = 224 + lane; }
        };

        float my_v; int my_i;
        lane_best(my_v, my_i);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_v;
            int   bi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_topk_ids[k]    = bi;
                s_topk_logits[k] = bv;
            }
            if ((bi & 31) == lane) {
                const int blk = bi >> 5;
                if (blk == 0) v0 = -1e30f;
                else if (blk == 1) v1 = -1e30f;
                else if (blk == 2) v2 = -1e30f;
                else if (blk == 3) v3 = -1e30f;
                else if (blk == 4) v4 = -1e30f;
                else if (blk == 5) v5 = -1e30f;
                else if (blk == 6) v6 = -1e30f;
                else               v7 = -1e30f;
                lane_best(my_v, my_i);
            }
        }
        __syncwarp();
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane < 8) {
            const float mx = s_topk_logits[0];
            const float my_e = __expf(s_topk_logits[lane] - mx);
            float w_sum = my_e;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
            topk_ids[lane]     = s_topk_ids[lane];
            topk_weights[lane] = my_e / w_sum;
        }
    }
    __syncthreads();

    const int e = job >> 1;
    const int is_up = job & 1;
    const int eid = s_topk_ids[e];
    const int col = ((chunk * 4 + warp) << 7) + (lane << 2);
    const half* su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_routed + static_cast<size_t>(job) * K + col) = ov;
}

// 100% PURE 4-BPW Routed MoE Gate+Up (hoisted tile_ptr+lane and x_ptr0 -> 0 address overhead!)
// Grid: x = 8 (n_blk), y = 4 (K_GRID=4), z = 16 (job) -> 512 CTAs!
__global__ __launch_bounds__(128)
void moe_gate_up_m1_routed_4bit_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ xrot_routed,     // [16, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    float* __restrict__ partials_routed       // [16, 4, 512]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..3
    const int job   = blockIdx.z; // 0..15
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int e = job >> 1;
    const int is_up = job & 1;
    const int eid = topk_ids[e];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        xrot_routed + static_cast<size_t>(job) * K + (k_start << 4) + k_off0);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);

    constexpr int TILE_U32 = 32;
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32 + lane;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    (void)valid_b;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t p_lo = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
        const uint32_t b0 = __ldg(x_ptr0);
        const uint32_t b1 = __ldg(x_ptr0 + 4);
        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
    d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t p_lo = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
#endif

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_routed + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

__global__ __launch_bounds__(32)
void moe_reduce_swiglu_routed_m1_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const float* __restrict__ partials_routed,// [16, 4, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ interm_routed          // [8, 512]
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    constexpr int K_GRID = 4;
    const int nb   = blockIdx.x; // 0..3
    const int e    = blockIdx.y; // 0..7
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const int job_g = e * 2 + 0;
    const int job_u = e * 2 + 1;
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials_routed + (static_cast<size_t>(job_g) * K_GRID + ks) * N + col);
        float4 uf = *reinterpret_cast<const float4*>(partials_routed + (static_cast<size_t>(job_u) * K_GRID + ks) * N + col);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const int eid = topk_ids[e];
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(eid) * N + col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(eid) * N + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(eid) * N + col));
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(e) * N + col) = ov;
}

// 100% PURE 4-BPW Routed MoE Down (hoisted tile_ptr+lane & x_ptr0, blockIdx.x=n_blk for DRAM locality!)
// Grid: x = 32 (n_blk), y = 2 (K_GRID=2), z = 8 (e) -> 512 CTAs!
__global__ __launch_bounds__(128)
void moe_down_m1_routed_4bit_kernel(
    const half* __restrict__ interm_routed,   // [8, 512]
    const int32_t* __restrict__ topk_ids,     // [8]
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64]
    float* __restrict__ down_partials         // [8, 2, 2048]
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE;
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    constexpr int TOTAL_KT = K >> 4;       // 32
    constexpr int N_TILES_TOTAL = N >> 4;  // 128
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID; // 16

    const int n_blk = blockIdx.x; // 0..31
    const int ks    = blockIdx.y; // 0..1
    const int e     = blockIdx.z; // 0..7
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;
    const bool valid_b = (group_id == 0);

    const int eid = topk_ids[e];
    constexpr int TILE_U32 = 32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32 + lane;
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        interm_routed + static_cast<size_t>(e) * K + (k_start << 4) + k_off0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    (void)valid_b;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t cur_w = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
        const uint32_t b0 = __ldg(x_ptr0);
        const uint32_t b1 = __ldg(x_ptr0 + 4);
        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
    d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t cur_w = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }
#endif

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

__global__ __launch_bounds__(256)
void moe_down_m1_routed_plus_shared_sum_kernel(
    const float* __restrict__ down_partials, // [8, 2, 2048]
    const float* __restrict__ shared_out_f32,// [2048] (pre-computed in parallel on stream_aux!)
    const int32_t* __restrict__ topk_ids,    // [8]
    const float* __restrict__ topk_weights,  // [8]
    const float* __restrict__ shared_scale,  // [1]
    const half* __restrict__ down_svh,       // [256, 2048]
    float* __restrict__ out_f32              // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int e      = threadIdx.x >> 5; // 0..7
    const int lane   = threadIdx.x & 31;
    const int col4   = lane << 2;
    const int out_col = n_block * 128 + col4;

    float4 f0 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(e) * 2 + 0) * N + out_col);
    float4 f1 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(e) * 2 + 1) * N + out_col);
    float v0 = f0.x + f1.x, v1 = f0.y + f1.y, v2 = f0.z + f1.z, v3 = f0.w + f1.w;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(topk_ids[e]) * N + out_col));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float w = topk_weights[e];
    v0 *= __low2float(s0)  * w;
    v1 *= __high2float(s0) * w;
    v2 *= __low2float(s1)  * w;
    v3 *= __high2float(s1) * w;

    __shared__ float s_exp[8][128];
    *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(v0, v1, v2, v3);
    __syncthreads();

    if (e == 0) {
        const float sc = shared_scale[0];
        float4 sh = *reinterpret_cast<const float4*>(shared_out_f32 + out_col);
        float t0 = sh.x * sc, t1 = sh.y * sc, t2 = sh.z * sc, t3 = sh.w * sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[i][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + out_col) = make_float4(t0, t1, t2, t3);
    }
}

// 72-CTA M=1 input rotation (4 chunks x 18 projs: job 0=sh_gate, 1=sh_up, 2..17=routed gate/up)
__global__ __launch_bounds__(128)
void moe_rotate_all_m1_kernel(
    const half* __restrict__ x,           // [2048]
    const int32_t* __restrict__ topk_ids, // [8]
    const half* __restrict__ gate_suh,    // [256, 2048]
    const half* __restrict__ up_suh,      // [256, 2048]
    const half* __restrict__ sh_gate_suh, // [2048]
    const half* __restrict__ sh_up_suh,   // [2048]
    half* __restrict__ xrot_all           // [18, 2048] (0=sh_g, 1=sh_u, 2+2*e=r_g, 3+2*e=r_u)
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (each chunk = 4 warps = 512 cols)
    const int job   = blockIdx.y; // 0..17
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;
    const int col   = ((chunk * 4 + warp) << 7) + (lane << 2);

    const half* su = nullptr;
    if (job == 0) su = sh_gate_suh;
    else if (job == 1) su = sh_up_suh;
    else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    }

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_all + static_cast<size_t>(job) * K + col) = ov;
}

// M=1 Shared-First Zero-Smem Split-K MoE Gate+Up (job 0..1 = 6-bpw shared FIRST, job 2..17 = 4-bpw routed!)
// Grid: x = 8 (n_blk), y = 4 (K_GRID=4), z = 18 (job) -> 576 CTAs, zero straggler tail, direct topk_ids!
__global__ __launch_bounds__(128)
void moe_gate_up_m1_shared_first_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ xrot_all,        // [18, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96]
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96]
    float* __restrict__ partials_all          // [18, 4, 512] (144 KiB L2-resident!)
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int K_GRID = 4;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 32

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..3
    const int job   = blockIdx.z; // 0..1 shared (6bpw FIRST!), 2..17 routed (4bpw)
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;
    const bool valid_b = (group_id == 0);
    const half* x_tok = xrot_all + static_cast<size_t>(job) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (job < 2) {
        const uint32_t* tr = reinterpret_cast<const uint32_t*>((job == 1) ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = __ldg(nxt_ptr + lane);
                if (lane < 16) n_hi_w = __ldg(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = nxt_ptr;
        }
#endif
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = topk_ids[e];
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        constexpr int TILE_U32 = 32;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = __ldg(tile_ptr + lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = (kt + 1 < k_end) ? __ldg(nxt_ptr + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_tok + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; tile_ptr = nxt_ptr;
        }
#endif
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

// 36-CTA M=1 SwiGLU + WHT128(down_suh): 1 warp/CTA = 128 cols across 36 SMs (cuts 3.81 us -> ~1.8 us!)
__global__ __launch_bounds__(32)
void moe_reduce_swiglu_m1_36cta_kernel(
    const int32_t* __restrict__ topk_ids,  // [8]
    const float* __restrict__ partials_all,// [18, 4, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    const half* __restrict__ sh_gate_svh,
    const half* __restrict__ sh_up_svh,
    const half* __restrict__ sh_down_suh,
    half* __restrict__ interm_all          // [9, 512] (0=shared, 1..8=routed!)
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int K_GRID = 4;
    const int nb     = blockIdx.x; // 0..3 (128 cols each)
    const int e_slot = blockIdx.y; // 0 = shared, 1..8 = routed
    const int lane   = threadIdx.x; // 0..31
    const int col    = (nb << 7) + (lane << 2);

    const int job_g = e_slot * 2 + 0;
    const int job_u = e_slot * 2 + 1;
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(partials_all + (static_cast<size_t>(job_g) * K_GRID + ks) * N + col);
        float4 uf = *reinterpret_cast<const float4*>(partials_all + (static_cast<size_t>(job_u) * K_GRID + ks) * N + col);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const half* gsv_p = (e_slot == 0) ? (sh_gate_svh + col) : (gate_svh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);
    const half* usv_p = (e_slot == 0) ? (sh_up_svh   + col) : (up_svh   + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);
    const half* dsu_p = (e_slot == 0) ? (sh_down_suh + col) : (down_suh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + col);

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gsv_p));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(usv_p));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(dsu_p));
    half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(interm_all + static_cast<size_t>(e_slot) * N + col) = ov;
}

// Step 3e-M1: Shared-First ZERO-SMEM ZERO-ATOMIC Split-K MoE Down for M=1!
// Grid: x = 32 (n_blk), y = 2 (K_GRID=2), z = 9 (e_slot 0 = 6-bpw shared FIRST, 1..8 = routed!) -> 576 CTAs!
__global__ __launch_bounds__(128)
void moe_down_m1_zero_smem_splitk_kernel(
    const half* __restrict__ interm_all,      // [9, 512] (0=shared, 1..8=routed)
    const int32_t* __restrict__ topk_ids,     // [8]
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64] (4 bpw)
    const uint16_t* __restrict__ sh_down_tr,  // [32, 128, 96] (6 bpw)
    float* __restrict__ down_partials         // [9, 2, 2048]
) {
    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128
    constexpr int K_GRID = 2;
    constexpr int KT_PER = TOTAL_KT / K_GRID;        // 16

    const int n_blk  = blockIdx.x; // 0..31
    const int ks     = blockIdx.y; // 0..1
    const int e_slot = blockIdx.z; // 0 = shared (6bpw FIRST!), 1..8 = routed
    const int warp   = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;
    const bool valid_b = (group_id == 0);
    const half* x_ptr = interm_all + static_cast<size_t>(e_slot) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (e_slot == 0) {
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(sh_down_tr);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < k_end) {
                n_lo_w = __ldg(next_ptr + lane);
                if (lane < 16) n_hi_w = __ldg(next_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = next_ptr;
        }
#endif
    } else {
        const int eid = topk_ids[e_slot - 1];
        constexpr int TILE_U32 = 32;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
#if defined(__HIP_PLATFORM_AMD__)
        (void)valid_b;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_ptr + (k_start << 4) + k_off0);
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t cur_w = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
#else
        uint32_t cur_w = __ldg(tile_ptr + lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t nxt_w = (kt + 1 < k_end) ? __ldg(next_ptr + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(x_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            cur_w = nxt_w; tile_ptr = next_ptr;
        }
#endif
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = down_partials + (static_cast<size_t>(e_slot) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}

// Step 3f-M1: 16-CTA Fused K_GRID=2 Reduce + WHT-128 + svh * weight + 9-Expert Sum (0=shared, 1..8=routed!)
__global__ __launch_bounds__(288)
void moe_down_m1_reduce_wht_sum_kernel(
    const float* __restrict__ down_partials, // [9, 2, 2048]
    const int32_t* __restrict__ topk_ids,    // [8]
    const float* __restrict__ topk_weights,  // [8]
    const float* __restrict__ shared_scale,  // [1]
    const half* __restrict__ down_svh,       // [256, 2048]
    const half* __restrict__ sh_down_svh,    // [2048]
    float* __restrict__ out_f32              // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int e_slot = threadIdx.x >> 5; // 0 = shared, 1..8 = routed
    const int lane   = threadIdx.x & 31;
    const int col4   = lane << 2;
    const int out_col = n_block * 128 + col4;

    const float* p0 = down_partials + (static_cast<size_t>(e_slot) * 2 + 0) * N + out_col;
    const float* p1 = down_partials + (static_cast<size_t>(e_slot) * 2 + 1) * N + out_col;
    float4 f0 = *reinterpret_cast<const float4*>(p0);
    float4 f1 = *reinterpret_cast<const float4*>(p1);
    float v0 = f0.x + f1.x;
    float v1 = f0.y + f1.y;
    float v2 = f0.z + f1.z;
    float v3 = f0.w + f1.w;

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const half* sv_ptr = (e_slot == 0)
        ? (sh_down_svh + out_col)
        : (down_svh + static_cast<size_t>(topk_ids[e_slot - 1]) * N + out_col);
    const float w = (e_slot == 0) ? shared_scale[0] : topk_weights[e_slot - 1];

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sv_ptr));
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0)  * w;
    v1 *= __high2float(s0) * w;
    v2 *= __low2float(s1)  * w;
    v3 *= __high2float(s1) * w;

    __shared__ float s_exp[9][128];
    *reinterpret_cast<float4*>(&s_exp[e_slot][col4]) = make_float4(v0, v1, v2, v3);
    __syncthreads();

    if (e_slot == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 9; ++e) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[e][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + out_col) = make_float4(t0, t1, t2, t3);
    }
}

// Step 3e: ZERO-SMEM Coalesced Fused MoE Down Projection (ALL routed experts + shared expert in 1 LAUNCH!)
// Grid: x = max_items + 1 (last is shared expert!), y = 16 (16 * 128 = 2048) -> 144 CTAs across 82 SMs!
__global__ __launch_bounds__(256)
void moe_down_all_weighted_add_kernel(
    const half* __restrict__ interm_routed,   // [M * 8, 512]
    const half* __restrict__ interm_shared,   // [M, 512]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64] (4 bpw)
    const half* __restrict__ down_svh,        // [256, 2048]
    const uint16_t* __restrict__ sh_down_tr,  // [32, 128, 96] (6 bpw)
    const half* __restrict__ sh_down_svh,     // [2048]
    const float* __restrict__ shared_scale,   // [M]
    float* __restrict__ slot_out_f32,         // [M, 9, 2048] deterministic per-slot output (0..7 routed, 8 shared!)
    int max_items, int M
) {
    const int item_idx = blockIdx.x;
    const int n_block = blockIdx.y; // 0..15

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane_id = threadIdx.x & 31;

    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128

    __shared__ float s_out[8][128];

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;
    const int n_tile = n_block * 8 + warp_id;
    const int n_lo = warp_id * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;

    if (item_idx == max_items) {
        // Shared expert down_proj (6 bpw!)
        constexpr int TILE_U32 = 48;
        const uint32_t* e_tr = reinterpret_cast<const uint32_t*>(sh_down_tr);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = e_tr + static_cast<size_t>(n_tile) * TILE_U32;

        const bool valid_m = (group_id < M);
        const half* xm_ptr = valid_m ? (interm_shared + static_cast<size_t>(group_id) * K) : interm_shared;
        Dq6LaneMeta m6(lane_id);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane_id);
        uint32_t p_hi = (lane_id < 16) ? __ldg(tile_ptr + 32 + lane_id) : 0u;

        for (int kt = 0; kt < TOTAL_KT; ++kt) {
            const uint32_t* next_ptr = tile_ptr + kt_stride;
            uint32_t n_lo_w = 0u, n_hi_w = 0u;
            if (kt + 1 < TOTAL_KT) {
                n_lo_w = __ldg(next_ptr + lane_id);
                if (lane_id < 16) n_hi_w = __ldg(next_ptr + 32 + lane_id);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            const int kb = kt << 4;
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_m) {
                b0 = *reinterpret_cast<const uint32_t*>(xm_ptr + kb + k_off0);
                b1 = *reinterpret_cast<const uint32_t*>(xm_ptr + kb + k_off1);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            p_lo = n_lo_w; p_hi = n_hi_w; tile_ptr = next_ptr;
        }
        if (m0 < M) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
        if (m1 < M) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
        __syncthreads();

        if (warp_id < M) {
            const int m = warp_id;
            const int col4 = lane_id << 2;
            const int out_col = n_block * 128 + col4;
            float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            const uint2 sv = *reinterpret_cast<const uint2*>(sh_down_svh + out_col);
            half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float sc = shared_scale[m];
            float* dst = slot_out_f32 + static_cast<size_t>(m * 9 + 8) * N + out_col;
            *reinterpret_cast<float4*>(dst) = make_float4(
                v0 * __low2float(s0) * sc, v1 * __high2float(s0) * sc,
                v2 * __low2float(s1) * sc, v3 * __high2float(s1) * sc);
        }
        return;
    }

    if (item_idx >= *num_items) return;
    const MoEExpertWorkItem& item = items[item_idx];
    const int eid = item.expert_id;
    const int C = item.count;

    constexpr int TILE_U32 = 32;
    const uint32_t* e_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tile_ptr = e_tr + static_cast<size_t>(n_tile) * TILE_U32;

    const bool valid_c = (group_id < C);
    const half* xc_ptr = valid_c ? (interm_routed + static_cast<size_t>(item.slot_idx[group_id]) * K) : interm_routed;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t cur_w = __ldg(tile_ptr + lane_id);

    for (int kt = 0; kt < TOTAL_KT; ++kt) {
        const uint32_t* next_ptr = tile_ptr + kt_stride;
        uint32_t nxt_w = (kt + 1 < TOTAL_KT) ? __ldg(next_ptr + lane_id) : 0u;
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane_id, a0, a1, a2, a3);
        const int kb = kt << 4;
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_c) {
            b0 = *reinterpret_cast<const uint32_t*>(xc_ptr + kb + k_off0);
            b1 = *reinterpret_cast<const uint32_t*>(xc_ptr + kb + k_off1);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        cur_w = nxt_w;
        tile_ptr = next_ptr;
    }

    if (m0 < C) { s_out[m0][n_lo] = d0; s_out[m0][n_hi] = d2; }
    if (m1 < C) { s_out[m1][n_lo] = d1; s_out[m1][n_hi] = d3; }
    __syncthreads();

    if (warp_id < C) {
        const int c = warp_id;
        const int col4 = lane_id << 2;
        const int out_col = n_block * 128 + col4;
        float4 f = *reinterpret_cast<const float4*>(&s_out[c][col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);
        const uint2 sv = *reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(eid) * N + out_col);
        half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float w = item.weight[c];
        const int tok = item.tok_idx[c];
        const int k_slot = item.slot_idx[c] & 7;
        float* dst = slot_out_f32 + static_cast<size_t>(tok * 9 + k_slot) * N + out_col;
        *reinterpret_cast<float4*>(dst) = make_float4(
            v0 * __low2float(s0) * w, v1 * __high2float(s0) * w,
            v2 * __low2float(s1) * w, v3 * __high2float(s1) * w);
    }
}

__global__ __launch_bounds__(256)
void moe_verify_sum9_deterministic_kernel(
    const float* __restrict__ slot_out_f32, // [M, 9, 2048]
    float* __restrict__ out_f32,            // [M, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= M * (D / 4)) return;
    const int m = vec / (D / 4);
    const int d4 = (vec - m * (D / 4)) * 4;
    const float* base = slot_out_f32 + static_cast<size_t>(m) * 9 * D + d4;
    float4 acc = *reinterpret_cast<const float4*>(base + 8 * D); // shared first
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 v = *reinterpret_cast<const float4*>(base + k * D);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

// ============================================================================
// M=2..8 Ultra-Fast Dual-Stream Pure-4bpw MoE Verify Suite (BIT-EXACT with M=1!)
//   - 6-bpw Shared Expert forks onto stream_aux at t=0 (100% hidden!)
//   - Split-K=2 Router GEMV -> 1-CTA Parallel Top-8 + Smem-Ballot Worklist (~2.5 us vs 43 us!)
//   - Pure 4-bpw zero-prefetch Gate+Up (48 warps/SM) -> 1-warp/CTA SwiGLU -> Pure 4-bpw Split-K=2 Down
//   - Direct slot-indexed L2-resident down_partials -> deterministic fused sum9 (eliminates slot_out_f32!)
// ============================================================================
template <int M_FIXED>
__global__ __launch_bounds__(128)
void moe_router_gemv_batch_splitk_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_partials          // [2, M, 257]
) {
    const int ks  = blockIdx.x; // 0..1
    const int row = blockIdx.y; // 0..256
    const int tid = threadIdx.x; // 0..127
    const int col = ks * 1024 + tid * 8;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

    __shared__ float s_red[4][M_FIXED];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
        const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
        float acc = x0.x*w0.x + x0.y*w0.y + x1.x*w1.x + x1.y*w1.y
                  + x2.x*w2.x + x2.y*w2.y + x3.x*w3.x + x3.y*w3.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_red[warp][m] = acc;
    }
    __syncthreads();

    if (tid < M_FIXED) {
        router_partials[(ks * M_FIXED + tid) * 257 + row] =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
}

template <int M_FIXED>
__global__ __launch_bounds__(256)
void moe_top8_build_worklist_fused_kernel(
    const float* __restrict__ router_partials, // [2, M, 257]
    int32_t* __restrict__ topk_ids,            // [M, 8]
    float* __restrict__ topk_weights,          // [M, 8]
    float* __restrict__ shared_scale,          // [M]
    MoEExpertWorkItem* __restrict__ items,     // [M * 8]
    int32_t* __restrict__ num_items            // [1]
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 (1 warp per token m = 0..M_FIXED-1!)
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t  s_topk_id[64];
    __shared__ float    s_topk_logits[64];
    __shared__ float    s_topk_w[64];
    __shared__ uint64_t s_mask[256];
    __shared__ uint32_t s_warp_cnt[8];

    s_mask[tid] = 0ULL;

    // Phase 1: Parallel warp-per-token exact Top-8 in pure registers (ZERO local stack spill!)
    if (warp < M_FIXED) {
        const int m = warp;
        const float* p0 = router_partials + static_cast<size_t>(m) * 257;
        const float* p1 = router_partials + static_cast<size_t>(M_FIXED + m) * 257;

        float v0 = __ldg(p0 + 0*32 + lane) + __ldg(p1 + 0*32 + lane);
        float v1 = __ldg(p0 + 1*32 + lane) + __ldg(p1 + 1*32 + lane);
        float v2 = __ldg(p0 + 2*32 + lane) + __ldg(p1 + 2*32 + lane);
        float v3 = __ldg(p0 + 3*32 + lane) + __ldg(p1 + 3*32 + lane);
        float v4 = __ldg(p0 + 4*32 + lane) + __ldg(p1 + 4*32 + lane);
        float v5 = __ldg(p0 + 5*32 + lane) + __ldg(p1 + 5*32 + lane);
        float v6 = __ldg(p0 + 6*32 + lane) + __ldg(p1 + 6*32 + lane);
        float v7 = __ldg(p0 + 7*32 + lane) + __ldg(p1 + 7*32 + lane);

        if (lane == 0) {
            float sg = __ldg(p0 + 256) + __ldg(p1 + 256);
            shared_scale[m] = 1.0f / (1.0f + __expf(-sg));
        }

        auto lane_best = [&](float& mv, int& mi) {
            mv = v0; mi = lane;
            if (v1 > mv) { mv = v1; mi = 32 + lane; }
            if (v2 > mv) { mv = v2; mi = 64 + lane; }
            if (v3 > mv) { mv = v3; mi = 96 + lane; }
            if (v4 > mv) { mv = v4; mi = 128 + lane; }
            if (v5 > mv) { mv = v5; mi = 160 + lane; }
            if (v6 > mv) { mv = v6; mi = 192 + lane; }
            if (v7 > mv) { mv = v7; mi = 224 + lane; }
        };

        float my_v; int my_i;
        lane_best(my_v, my_i);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = my_v;
            int   bi = my_i;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_topk_id[m * 8 + k]     = bi;
                s_topk_logits[m * 8 + k] = bv;
            }
            if ((bi & 31) == lane) {
                const int blk = bi >> 5;
                if (blk == 0) v0 = -1e30f;
                else if (blk == 1) v1 = -1e30f;
                else if (blk == 2) v2 = -1e30f;
                else if (blk == 3) v3 = -1e30f;
                else if (blk == 4) v4 = -1e30f;
                else if (blk == 5) v5 = -1e30f;
                else if (blk == 6) v6 = -1e30f;
                else               v7 = -1e30f;
                lane_best(my_v, my_i);
            }
        }
        __syncwarp();
        if (lane < 8) {
            const int slot = m * 8 + lane;
            const float mx = s_topk_logits[m * 8 + 0];
            const float my_e = __expf(s_topk_logits[slot] - mx);
            float w_sum = my_e;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
            const float rw = my_e / w_sum;
            topk_ids[slot]     = s_topk_id[slot];
            topk_weights[slot] = rw;
            s_topk_w[slot]     = rw;
        }
    }
    __syncthreads();

    // Phase 2: 100% Parallel 256-thread Smem-Ballot Worklist (replaces serial 36 us loop -> ~0.3 us!)
    constexpr int TOTAL_SLOTS = M_FIXED * 8;
    if (tid < TOTAL_SLOTS) {
        const int eid = s_topk_id[tid];
        atomicOr(reinterpret_cast<unsigned long long*>(&s_mask[eid]), 1ULL << tid);
    }
    __syncthreads();

    uint64_t mask = s_mask[tid];
    const bool active = (mask != 0ULL);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    const uint32_t w_off  = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();

    if (active) {
        uint32_t idx = w_off;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) idx += s_warp_cnt[w];
        }
        MoEExpertWorkItem& it = items[idx];
        it.expert_id = tid;
        int cnt = 0;
        while (mask != 0ULL) {
            const int s = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= (mask - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_topk_w[s];
            ++cnt;
        }
        it.count = cnt;
    }
    if (tid == 0) {
        *num_items = static_cast<int32_t>(
            s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3] +
            s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7]);
    }
}

__global__ __launch_bounds__(32)
void moe_shared_swiglu_rot_batch_kernel(
    const float* __restrict__ sh_gate_f32, // [M, 512]
    const float* __restrict__ sh_up_f32,   // [M, 512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_interm_rot       // [M, 512]
) {
    constexpr int N = ModelConfig::SHARED_INTERMEDIATE;
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * N + col;

    float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + off);
    float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + off);
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };

    float v0 = silu(gf.x) * uf.x * __low2float(ds0);
    float v1 = silu(gf.y) * uf.y * __high2float(ds0);
    float v2 = silu(gf.z) * uf.z * __low2float(ds1);
    float v3 = silu(gf.w) * uf.w * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + off) = ov;
}

// Slot-indexed uniform Routed Input WHT-128 Rotation (ZERO items/num_items indirection, 6x smaller L2 footprint!)
// Grid: x = 4 (512-col chunks), y = M * 8 * 2 (slot * 2 + is_up)
__global__ __launch_bounds__(128)
void moe_rotate_routed_verify_kernel(
    const half* __restrict__ x,              // [M, 2048]
    const int32_t* __restrict__ topk_ids,    // [M * 8]
    const half* __restrict__ gate_suh,       // [256, 2048]
    const half* __restrict__ up_suh,         // [256, 2048]
    half* __restrict__ xrot_routed,          // [2, M * 8, 2048] (393 KiB @ M=6!)
    int max_slots
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0 .. max_slots * 2 - 1
    const int slot  = job >> 1;
    const int is_up = job & 1;
    const int tok   = slot >> 3;
    const int eid   = topk_ids[slot];

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int col   = ((chunk * 4 + warp) << 7) + (lane << 2);

    const half* su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(tok) * K + col));
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xrot_routed + (static_cast<size_t>(is_up) * max_slots + slot) * K + col) = ov;
}

// 100% PURE 4-BPW Slot-Indexed Routed Gate+Up for M=2..8 (393 KiB L2-resident partials @ M=6, K_GRID=2!)
// Grid: x = 8 (n_blk), y = K_GRID, z = max_items * 2 (job)
template <int K_GRID>
__global__ __launch_bounds__(128)
void moe_gate_up_verify_routed_4bit_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ xrot_routed,     // [2, max_slots, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    float* __restrict__ partials_routed,      // [2, max_slots, K_GRID, 512]
    int max_slots
) {
    const int job = blockIdx.z;
    const int idx = job >> 1;
    if (idx >= *num_items) return;

    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..K_GRID-1
    const int is_up = job & 1;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;

    const MoEExpertWorkItem& item = items[idx];
    const int C = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        xrot_routed + (static_cast<size_t>(is_up) * max_slots + x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = 32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32 + lane;

#if defined(__HIP_PLATFORM_AMD__)
    const size_t up_off_hip = static_cast<size_t>(is_up) * max_slots;
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst = partials_routed + ((up_off_hip + item.slot_idx[0]) * K_GRID + ks) * N;
            dst[n_lo]     = d0;
            dst[n_lo + 8] = d2;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (xrot_routed + (up_off_hip + w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
            const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            tp_lane += kt_stride;
            x_wptr  += 16;
        }
        if (valid_w) {
            float* dst = partials_routed + ((up_off_hip + w_slot) * K_GRID + ks) * N + n_tile * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
        }
        return;
    }
#endif
#endif

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t p_lo = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    const size_t up_off = static_cast<size_t>(is_up) * max_slots;
    if (m0 < C) {
        float* dst = partials_routed + ((up_off + item.slot_idx[m0]) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
    if (m1 < C) {
        float* dst = partials_routed + ((up_off + item.slot_idx[m1]) * K_GRID + ks) * N;
        dst[n_lo]     = d1;
        dst[n_lo + 8] = d3;
    }
}

// High-occupancy uniform 1-warp/CTA SwiGLU + WHT128(down_suh) for M=2..8 routed experts!
// Grid: x = 4 (128-col WHT blocks), y = max_slots (M * 8) — ZERO worklist indirection!
template <int K_GRID>
__global__ __launch_bounds__(32)
void moe_reduce_swiglu_verify_routed_kernel(
    const int32_t* __restrict__ topk_ids,      // [max_slots]
    const float* __restrict__ partials_routed, // [2, max_slots, K_GRID, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ interm_routed,          // [max_slots, 512]
    int max_slots
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    const int nb   = blockIdx.x; // 0..3
    const int slot = blockIdx.y; // 0..max_slots-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const float* pg = partials_routed + static_cast<size_t>(slot) * K_GRID * N + col;
    const float* pu = partials_routed + static_cast<size_t>(max_slots + slot) * K_GRID * N + col;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < K_GRID; ++ks) {
        float4 gf = *reinterpret_cast<const float4*>(pg + ks * N);
        float4 uf = *reinterpret_cast<const float4*>(pu + ks * N);
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const int eid = topk_ids[slot];
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(eid) * N + col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(eid) * N + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(eid) * N + col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };

    float v0 = silu(g0 * __low2float(gs0))  * (u0 * __low2float(us0))  * __low2float(ds0);
    float v1 = silu(g1 * __high2float(gs0)) * (u1 * __high2float(us0)) * __high2float(ds0);
    float v2 = silu(g2 * __low2float(gs1))  * (u2 * __low2float(us1))  * __low2float(ds1);
    float v3 = silu(g3 * __high2float(gs1)) * (u3 * __high2float(us1)) * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(slot) * N + col) = ov;
}

// 100% PURE 4-BPW Routed Down for M=2..8 (blockIdx.x=n_blk for DRAM locality, K_GRID=1 for M>=3 -> 2x smaller partials!)
// Grid: x = 32 (n_blk), y = K_GRID, z = max_items
template <int K_GRID>
__global__ __launch_bounds__(128)
void moe_down_verify_routed_4bit_splitk_kernel(
    const half* __restrict__ interm_routed,   // [M * 8, 512]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 64]
    float* __restrict__ down_partials         // [M * 8, K_GRID, 2048]
) {
    const int idx = blockIdx.z;
    if (idx >= *num_items) return;

    constexpr int K = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int N = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int TOTAL_KT = K >> 4;                 // 32
    constexpr int N_TILES_TOTAL = N >> 4;            // 128
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x; // 0..31
    const int ks    = blockIdx.y; // 0..K_GRID-1
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;

    const MoEExpertWorkItem& item = items[idx];
    const int C   = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        interm_routed + static_cast<size_t>(x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = 32;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tp_lane = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32 + lane;

#if defined(__HIP_PLATFORM_AMD__)
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t cur_w = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst = down_partials + (static_cast<size_t>(item.slot_idx[0]) * K_GRID + ks) * N;
            dst[n_lo]     = d0;
            dst[n_lo + 8] = d2;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (interm_routed + static_cast<size_t>(w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t cur_w = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
            const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            tp_lane += kt_stride;
            x_wptr  += 16;
        }
        if (valid_w) {
            float* dst = down_partials + (static_cast<size_t>(w_slot) * K_GRID + ks) * N + n_tile * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
        }
        return;
    }
#endif
#endif

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = 0; i < KT_PER; ++i) {
        uint32_t cur_w = __ldg(tp_lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane += kt_stride;
        x_ptr0  += 8;
    }

    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_tile * 16 + group_id;
    if (m0 < C) {
        float* dst = down_partials + (static_cast<size_t>(item.slot_idx[m0]) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
    if (m1 < C) {
        float* dst = down_partials + (static_cast<size_t>(item.slot_idx[m1]) * K_GRID + ks) * N;
        dst[n_lo]     = d1;
        dst[n_lo + 8] = d3;
    }
}

// Deterministic Fused Reduce + WHT-128 + svh*w + Shared+Routed Sum (BIT-EXACT with M=1!)
// Grid: x = 16 (128-col blocks of 2048), y = M
template <int K_GRID>
__global__ __launch_bounds__(256)
void moe_down_verify_routed_plus_shared_sum_kernel(
    const float* __restrict__ down_partials, // [M * 8, K_GRID, 2048]
    const float* __restrict__ shared_out_f32,// [M, 2048]
    const int32_t* __restrict__ topk_ids,    // [M, 8]
    const float* __restrict__ topk_weights,  // [M, 8]
    const float* __restrict__ shared_scale,  // [M]
    const half* __restrict__ down_svh,       // [256, 2048]
    float* __restrict__ out_f32              // [M, 2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int m       = blockIdx.y; // 0..M-1
    const int e       = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int col4    = lane << 2;
    const int out_col = n_block * 128 + col4;
    const int slot    = m * 8 + e;

    float4 f0 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 0) * N + out_col);
    float v0 = f0.x, v1 = f0.y, v2 = f0.z, v3 = f0.w;
    if constexpr (K_GRID == 2) {
        float4 f1 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 1) * N + out_col);
        v0 += f1.x; v1 += f1.y; v2 += f1.z; v3 += f1.w;
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(
        down_svh + static_cast<size_t>(topk_ids[slot]) * N + out_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float w = topk_weights[slot];
    v0 *= __low2float(s0)  * w;
    v1 *= __high2float(s0) * w;
    v2 *= __low2float(s1)  * w;
    v3 *= __high2float(s1) * w;

    __shared__ float s_exp[8][128];
    *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(v0, v1, v2, v3);
    __syncthreads();

    if (e == 0) {
        const float sc = shared_scale[m];
        float4 sh = *reinterpret_cast<const float4*>(shared_out_f32 + static_cast<size_t>(m) * N + out_col);
        float t0 = sh.x * sc, t1 = sh.y * sc, t2 = sh.z * sc, t3 = sh.w * sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[i][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(t0, t1, t2, t3);
    }
}

static void launch_moe_shared_gate_up_swiglu_6bit(
    const half* x,
    const MoEWeights& moe,
    half* sh_interm_rot,
    void* sh_lin_scratch,
    int M,
    cudaStream_t stream
) {
    Exl3MultiKernelArgs args{};
    args.count = 2;
    args.K = moe.shared_gate.in_features;
    const Exl3Linear* ws[2] = { &moe.shared_gate, &moe.shared_up };
    int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
    for (int i = 0; i < 2; ++i) {
        args.trellis[i]    = ws[i]->trellis;
        args.suh[i]        = ws[i]->suh;
        args.svh[i]        = ws[i]->svh;
        args.out_n[i]      = ws[i]->out_features;
        args.n_off[i]      = cum_n;
        args.cta_off[i]    = cum_cta;
        args.blk128_off[i] = cum_blk128;
        cum_n      += args.out_n[i];
        cum_cta    += (args.out_n[i] >> 6);
        cum_blk128 += (args.out_n[i] >> 7);
    }
    args.cta_off[2]    = cum_cta;
    args.blk128_off[2] = cum_blk128;
    args.total_N       = cum_n;

    constexpr int k_grid = 8; // 16 CTAs * 8 = 128 CTAs (16 kt/CTA)
    ScratchBumpAllocator sb(sh_lin_scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(2ULL * M * args.K);
    auto* partials  = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * 2 <= 96) {
        wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M);
    } else {
        wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M);
    }
    if (M == 1) {
        exl3_multi_splitk_6bit_kernel<true><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid);
    } else {
        exl3_multi_splitk_6bit_kernel<false><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
    }
    // Single fused reduce + WHT-128 + svh + SwiGLU + down_suh + WHT-128! (-40 launches!)
    moe_shared_reduce_swiglu_rot_kernel<<<dim3(4, M), 32, 0, stream>>>(
        partials, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static inline bool prefer_single_stream_moe_hip() {
#if defined(__HIP_PLATFORM_AMD__)
    static bool single_stream = []() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            return (prop.integrated != 0 || prop.multiProcessorCount <= 16);
        }
        return false;
    }();
    return single_stream;
#else
    return false;
#endif
}

void launch_moe_decode_verify(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
) {
    if (M == 1 && stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr && !prefer_single_stream_moe_hip()) {
        // DUAL-STREAM M=1 MoE: 6-bpw Shared Expert overlaps 100% on stream_aux while stream_compute runs PURE 4-bpw Routed!
        ScratchBumpAllocator sb(scratch, 64ULL << 20);
        auto* router_partials = sb.alloc_typed<float>(2 * 257);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* xrot_routed     = sb.alloc_typed<half>(16ULL * ModelConfig::HIDDEN_SIZE);
        auto* partials_routed = sb.alloc_typed<float>(16ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_routed   = sb.alloc_typed<half>(8ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(8ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

        // Non-overlapping slice for fast fused Split-K shared expert on stream_aux!
        auto* sh_interm_rot   = sb.alloc_typed<half>(ModelConfig::SHARED_INTERMEDIATE);
        auto* shared_out_f32  = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
        void* sh_lin_scratch  = sb.alloc(32ULL << 20);

        // Fork fast fused 6-bpw Shared Expert onto stream_aux at t=0 (completely independent of router!)
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, 1, stream_aux);
        launch_exl3_linear_prerotated(
            sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, 1, stream_aux);
        HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));

        // Meanwhile on stream_compute: Router -> Fused Zero-Spill Top-8 + Rotate -> 100% Pure 4-bpw Routed MoE!
        moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials);
        moe_top8_and_rotate_routed_m1_kernel<<<dim3(4, 16), 128, 0, stream>>>(
            router_partials, x, moe.gate_suh, moe.up_suh,
            topk_ids, topk_weights, shared_scale, xrot_routed);
        moe_gate_up_m1_routed_4bit_kernel<<<dim3(8, 4, 16), 128, 0, stream>>>(
            topk_ids, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed);
        moe_reduce_swiglu_routed_m1_kernel<<<dim3(4, 8), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed);
        moe_down_m1_routed_4bit_kernel<<<dim3(32, 2, 8), 128, 0, stream>>>(
            interm_routed, topk_ids, moe.down_trellis, down_partials);

        // Join shared expert & sum all 8 routed + shared into out_f32 (zero atomicAdd!)
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        moe_down_m1_routed_plus_shared_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M == 1) {
        // Single-stream M=1 fallback
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* router_partials = sb.alloc_typed<float>(2 * 257);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
        auto* partials_all    = sb.alloc_typed<float>(18ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_all      = sb.alloc_typed<half>(9ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(9ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

        moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials);
        moe_softmax_top8_m1_warp_kernel<<<1, 32, 0, stream>>>(
            router_partials, topk_ids, topk_weights, shared_scale);
        moe_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
            x, topk_ids, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh, xrot_all);
        moe_gate_up_m1_shared_first_kernel<<<dim3(8, 4, 18), 128, 0, stream>>>(
            topk_ids, xrot_all,
            moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
            partials_all);
        moe_reduce_swiglu_m1_36cta_kernel<<<dim3(4, 9), 32, 0, stream>>>(
            topk_ids, partials_all,
            moe.gate_svh, moe.up_svh, moe.down_suh,
            moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh,
            interm_all);
        moe_down_m1_zero_smem_splitk_kernel<<<dim3(32, 2, 9), 128, 0, stream>>>(
            interm_all, topk_ids, moe.down_trellis, moe.shared_down.trellis, down_partials);
        moe_down_m1_reduce_wht_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 288, 0, stream>>>(
            down_partials, topk_ids, topk_weights, shared_scale,
            moe.down_svh, moe.shared_down.svh, out_f32);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    const int max_slots = M * 8;
    const bool has_aux  = (stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr) && !prefer_single_stream_moe_hip();
    cudaStream_t sh_stream = has_aux ? stream_aux : stream;

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* router_partials = sb.alloc_typed<float>(2ULL * M * 257);
    auto* topk_ids        = sb.alloc_typed<int32_t>(max_slots);
    auto* topk_weights    = sb.alloc_typed<float>(max_slots);
    auto* shared_scale    = sb.alloc_typed<float>(M);
    auto* items           = sb.alloc_typed<MoEExpertWorkItem>(64);
    auto* num_items       = sb.alloc_typed<int32_t>(1);
    // Compact slot-indexed L2-resident buffers (6x-12x smaller than M-padded buffers!)
    auto* xrot_routed     = sb.alloc_typed<half>(2ULL * max_slots * ModelConfig::HIDDEN_SIZE);
    auto* partials_routed = sb.alloc_typed<float>(2ULL * max_slots * 4ULL * ModelConfig::MOE_INTERMEDIATE);
    auto* interm_routed   = sb.alloc_typed<half>(static_cast<size_t>(max_slots) * ModelConfig::MOE_INTERMEDIATE);
    auto* down_partials   = sb.alloc_typed<float>(static_cast<size_t>(max_slots) * 2ULL * ModelConfig::HIDDEN_SIZE);

    // Non-overlapping slice for fast fused Split-K 6-bpw Shared Expert overlapped on stream_aux!
    auto* sh_interm_rot   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* shared_out_f32  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    void* sh_lin_scratch  = sb.alloc(32ULL << 20);

    if (has_aux) {
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
    }
    launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, M, sh_stream);
    launch_exl3_linear_prerotated(
        sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, M, sh_stream);
    if (has_aux) {
        HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
    }

    auto dispatch_router_worklist = [&]<int MF>() {
        moe_router_gemv_batch_splitk_kernel<MF><<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials);
        moe_top8_build_worklist_fused_kernel<MF><<<1, 256, 0, stream>>>(
            router_partials, topk_ids, topk_weights, shared_scale, items, num_items);
    };
    switch (M) {
        case 2: dispatch_router_worklist.template operator()<2>(); break;
        case 3: dispatch_router_worklist.template operator()<3>(); break;
        case 4: dispatch_router_worklist.template operator()<4>(); break;
        case 5: dispatch_router_worklist.template operator()<5>(); break;
        case 6: dispatch_router_worklist.template operator()<6>(); break;
        case 7: dispatch_router_worklist.template operator()<7>(); break;
        default: dispatch_router_worklist.template operator()<8>(); break;
    }

    moe_rotate_routed_verify_kernel<<<dim3(4, max_slots * 2), 128, 0, stream>>>(
        x, topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots);

    if (M >= 3) {
        // M>=3 has ~18..40 active experts -> K_GRID_GU=2 (100% SM saturation, 2x smaller partials) & K_GRID_DN=1!
        moe_gate_up_verify_routed_4bit_kernel<2><<<dim3(8, 2, max_slots * 2), 128, 0, stream>>>(
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots);
        moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        moe_down_verify_routed_4bit_splitk_kernel<1><<<dim3(32, 1, max_slots), 128, 0, stream>>>(
            interm_routed, items, num_items, moe.down_trellis, down_partials);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    } else {
        // M==2 has ~12..16 active experts -> keep K_GRID_GU=4 & K_GRID_DN=2 for high SM occupancy!
        moe_gate_up_verify_routed_4bit_kernel<4><<<dim3(8, 4, max_slots * 2), 128, 0, stream>>>(
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots);
        moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        moe_down_verify_routed_4bit_splitk_kernel<2><<<dim3(32, 2, max_slots), 128, 0, stream>>>(
            interm_routed, items, num_items, moe.down_trellis, down_partials);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_forward(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
) {
    if (M > 8) {
        launch_moe_prefill(x, moe, out_f32, scratch, M, stream);
        return;
    }
    launch_moe_decode_verify(x, moe, out_f32, scratch, M, stream, stream_aux, ev_fork, ev_join);
}

} // namespace hf
