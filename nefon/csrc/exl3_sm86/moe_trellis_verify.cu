#include "kernel_contract.cuh"
#include "in_graph_moe_cache.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <type_traits>
#include <cstdlib>
#include <cstring>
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
    int M, int K, int N, int k_grid,
    bool is_mcg = false
) {
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>(); // 32 (K=4) or 48 (K=6)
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
#if defined(NEFON_HIP_WMMA_GFX11)
        // Single-slot per-warp LDS transpose (3 KB for NW=4, 6 KB for NW=8 -> full 16 waves/SIMD!).
        // Only size s_out_w for non-split-K fused epilogue so SPLIT_K_PARTIAL stays at 3 KB LDS.
        union WmmaSmem {
            uint32_t s_w[NW_CTA][16][12];
            float s_out_w[SPLIT_K_PARTIAL ? 1 : 16][SPLIT_K_PARTIAL ? 1 : 128];
        };
        __shared__ WmmaSmem wsmem;
#endif
        if (M > 1) {
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            // Clamping out-of-range lanes to row 0 avoids divergent branches inside the K-loop;
            // WMMA columns are independent and stores are predicated by valid_w.
            const half* x_wptr = x_rot + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            auto run_wmma_generic = [&]() {
                for (int kt = k_start; kt < k_end; ++kt) {
                    const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                    uint32_t a0, a1, a2, a3;
                    dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tile_ptr, lane_id, is_mcg, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                    mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, wsmem.s_w[warp_id]);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const wmma_hv_t a_hv = ld_wmma_hv(&wsmem.s_w[warp_id][wcol][0], whi);
#else
                    const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                    wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                    tile_ptr += kt_stride_u32;
                    x_wptr   += 16;
                }
            };
            if constexpr (K_BITS == 6) {
                if (!is_mcg) {
                    for (int kt = k_start; kt < k_end; ++kt) {
                        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                        uint32_t a0, a1, a2, a3;
                        dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, wsmem.s_w[warp_id]);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const wmma_hv_t a_hv = ld_wmma_hv(&wsmem.s_w[warp_id][wcol][0], whi);
#else
                        const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                        wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                        tile_ptr += kt_stride_u32;
                        x_wptr   += 16;
                    }
                } else {
                    run_wmma_generic();
                }
            } else if constexpr (K_BITS == 4) {
                if (!is_mcg) {
                    const uint32_t* tp_lane = tile_ptr + lane_id;
                    uint32_t p_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
                    for (int kt = k_start; kt < k_end; ++kt) {
                        // Issue L1-hit x_wptr BEFORE HBM-miss p_next so WMMA waits on vmcnt(1), not vmcnt(0)!
                        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                        const uint32_t p_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                        uint32_t a0, a1, a2, a3;
                        dq8_mul1_4bit_reg_mma_a(p_cur, lane_id, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, wsmem.s_w[warp_id]);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const wmma_hv_t a_hv = ld_wmma_hv(&wsmem.s_w[warp_id][wcol][0], whi);
#else
                        const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                        wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                        tp_lane += kt_stride_u32;
                        x_wptr  += 16;
                        p_cur    = p_next;
                    }
                } else {
                    run_wmma_generic();
                }
            } else if constexpr (K_BITS == 3) {
                if (!is_mcg) {
                    const Dq3LaneMeta m3(lane_id);
                    const uint32_t* tp_lane = tile_ptr + (lane_id < 24 ? lane_id : 0);
                    uint32_t w_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
                    for (int kt = k_start; kt < k_end; ++kt) {
                        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                        const uint32_t w_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                        uint32_t a0, a1, a2, a3;
                        dq8_mul1_3bit_shfl_mma_a(w_cur, m3, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, wsmem.s_w[warp_id]);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const wmma_hv_t a_hv = ld_wmma_hv(&wsmem.s_w[warp_id][wcol][0], whi);
#else
                        const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                        wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                        tp_lane += kt_stride_u32;
                        x_wptr  += 16;
                        w_cur    = w_next;
                    }
                } else {
                    run_wmma_generic();
                }
            } else {
                run_wmma_generic();
            }

            if constexpr (SPLIT_K_PARTIAL) {
                if (valid_w) {
                    float* dst_ks = y_f32 + (static_cast<size_t>(ks) * M + wcol) * N + n_tile * 16;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
                }
                return;
            } else {
#if defined(NEFON_HIP_WMMA_GFX11)
                __syncthreads();
                float (&s_out_w)[16][128] = wsmem.s_out_w;
#else
                __shared__ float s_out_w[16][128];
#endif
                if (valid_w) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_out_w[wcol][warp_id * 16 + wmma_acc_row(j, whi)] = wacc[j];
                }
                __syncthreads();
                for (int m = warp_id; m < M; m += NW_CTA) {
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

    auto run_mma_generic = [&]() {
#if defined(__HIP_PLATFORM_AMD__)
        if (M_EQ_1 || M == 1) {
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t a0, a1, a2, a3;
                dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tile_ptr, lane_id, is_mcg, a0, a1, a2, a3);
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
            dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tile_ptr, lane_id, is_mcg, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
    };
    if constexpr (K_BITS == 6) {
        if (!is_mcg) {
            // VarA: ZERO __shfl_sync + software-pipelined 6-bpw c0/c1/c2 prefetch + hoisted x_ptr0!
#if defined(__HIP_PLATFORM_AMD__)
            if (M_EQ_1 || M == 1) {
                if (k_start < k_end) {
                    uint32_t c0 = __ldg(tile_ptr + m6.idx0);
                    uint32_t c1 = __ldg(tile_ptr + m6.idx1);
                    uint32_t c2 = __ldg(tile_ptr + m6.idx2);
                    for (int kt = k_start; kt < k_end; ++kt) {
                        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                        if (kt + 1 < k_end) {
                            const uint32_t* tpn = tile_ptr + kt_stride_u32;
                            n0 = __ldg(tpn + m6.idx0);
                            n1 = __ldg(tpn + m6.idx1);
                            n2 = __ldg(tpn + m6.idx2);
                        }
                        const uint32_t b0 = __ldg(x_ptr0);
                        const uint32_t b1 = __ldg(x_ptr0 + 4);
                        uint32_t lo  = __funnelshift_r(c2, c1, m6.sh);
                        uint32_t mid = __funnelshift_r(c1, c0, m6.sh);
                        uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
                        HF_FSHF_IMM(m0, lo, mid, 18);
                        w7 = lo & 0xFFFFu;
                        HF_BFE16_IMM(w6, lo, 6);
                        HF_BFE16_IMM(w5, lo, 12);
                        w4 = m0 & 0xFFFFu;
                        HF_BFE16_IMM(w3, m0, 6);
                        HF_BFE16_IMM(w2, m0, 12);
                        HF_BFE16_IMM(w1, mid, 4);
                        HF_BFE16_IMM(w0, mid, 10);
                        half2 f00 = decode_mul1_2(w0, w1);
                        half2 f01 = decode_mul1_2(w2, w3);
                        half2 f10 = decode_mul1_2(w4, w5);
                        half2 f11 = decode_mul1_2(w6, w7);
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&f00);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&f10);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&f01);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&f11);
                        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                        c0 = n0; c1 = n1; c2 = n2;
                        tile_ptr += kt_stride_u32;
                        x_ptr0   += 8;
                    }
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
            run_mma_generic();
        }
    } else if constexpr (K_BITS == 4) {
        if (!is_mcg) {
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
        } else {
            run_mma_generic();
        }
    } else if constexpr (K_BITS == 3) {
        if (!is_mcg) {
            const Dq3LaneMeta m3(lane_id);
            const uint32_t* tp_lane = tile_ptr + (lane_id < 24 ? lane_id : 0);
#if defined(__HIP_PLATFORM_AMD__)
            if (M_EQ_1 || M == 1) {
                uint32_t w_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
                for (int kt = k_start; kt < k_end; ++kt) {
                    const uint32_t b0 = __ldg(x_ptr0);
                    const uint32_t b1 = __ldg(x_ptr0 + 4);
                    const uint32_t w_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                    uint32_t a0, a1, a2, a3;
                    dq8_mul1_3bit_shfl_mma_a(w_cur, m3, a0, a1, a2, a3);
                    d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                    d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                    tp_lane += kt_stride_u32;
                    x_ptr0  += 8;
                    w_cur    = w_next;
                }
                d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
                d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
            } else
#endif
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_3bit_shfl_mma_a(__ldg(tp_lane), m3, a0, a1, a2, a3);
                uint32_t b0 = 0u, b1 = 0u;
                if (valid_b) {
                    b0 = __ldg(x_ptr0);
                    b1 = __ldg(x_ptr0 + 4);
                }
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                tp_lane += kt_stride_u32;
                x_ptr0  += 8;
            }
        } else {
            run_mma_generic();
        }
    } else {
        run_mma_generic();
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

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
// High-throughput multi-tile-per-warp WMMA split-K kernels for RDNA3/3.5 (gfx11):
// - 3-bit: 4 adjacent 16x16 tiles/warp (BN=64 = 384B = 3 aligned 128B cache lines, 1x b_hv reused 4x, 0 ds_bpermute)
// - 4-bit: 2 adjacent 16x16 tiles/warp (BN=32 = 256B = 2 aligned 128B cache lines, 1x b_hv reused 2x, 3 KB LDS -> 16 waves/SIMD)
__global__ __launch_bounds__(128)
void exl3_3bit_4tile_wmma_splitk_kernel(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ partials,
    int M, int K, int N, int k_grid
) {
    constexpr int NW_CTA = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int nt0 = (blockIdx.x * NW_CTA + warp_id) * 4;
    if (nt0 >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    __shared__ uint32_t s_tile[NW_CTA][96];
    __shared__ uint32_t s_w[NW_CTA][16][12];

    const int wcol = lane_id & 15;
    const int whi  = lane_id >> 4;
    const bool valid_w = (wcol < M);
    const half* x_wptr = x_rot + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);
    const Dq3LaneMeta m3(lane_id);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * 24;
    const uint32_t* tp = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + nt0) * 24 + lane_id;

    wmma_fv8_t wacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint32_t w0 = (k_start < k_end) ? __ldg(tp)      : 0u;
    uint32_t w1 = (k_start < k_end) ? __ldg(tp + 32) : 0u;
    uint32_t w2 = (k_start < k_end) ? __ldg(tp + 64) : 0u;

    for (int kt = k_start; kt < k_end; ++kt) {
        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
        const uint32_t* tp_nxt = tp + kt_stride_u32;
        const uint32_t w0_n = (kt + 1 < k_end) ? __ldg(tp_nxt)      : 0u;
        const uint32_t w1_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 32) : 0u;
        const uint32_t w2_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 64) : 0u;

        s_tile[warp_id][lane_id]      = w0;
        s_tile[warp_id][lane_id + 32] = w1;
        s_tile[warp_id][lane_id + 64] = w2;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        auto do_tile = [&](int t, wmma_fv8_t& acc) {
            const uint32_t u0 = s_tile[warp_id][t * 24 + m3.off0];
            const uint32_t u1 = s_tile[warp_id][t * 24 + m3.off1];
            uint32_t a0, a1, a2, a3;
            dq8_mul1_3bit_reg_mma_a(u0, u1, m3.s2, a0, a1, a2, a3);
            mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            acc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, acc);
        };
        do_tile(0, wacc0);
        do_tile(1, wacc1);
        do_tile(2, wacc2);
        do_tile(3, wacc3);

        tp = tp_nxt;
        x_wptr += 16;
        w0 = w0_n; w1 = w1_n; w2 = w2_n;
    }

    if (valid_w) {
        float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * N + nt0 * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wmma_acc_row(j, whi);
            dst_ks[r]      = wacc0[j];
            dst_ks[16 + r] = wacc1[j];
            dst_ks[32 + r] = wacc2[j];
            dst_ks[48 + r] = wacc3[j];
        }
    }
}

__global__ __launch_bounds__(128)
void exl3_4bit_2tile_wmma_splitk_kernel(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ partials,
    int M, int K, int N, int k_grid
) {
    constexpr int NW_CTA = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int nt0 = (blockIdx.x * NW_CTA + warp_id) * 2;
    if (nt0 >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    __shared__ uint32_t s_w[NW_CTA][16][12];

    const int wcol = lane_id & 15;
    const int whi  = lane_id >> 4;
    const bool valid_w = (wcol < M);
    const half* x_wptr = x_rot + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * 32;
    const uint32_t* tp = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + nt0) * 32 + lane_id;

    wmma_fv8_t wacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint32_t p0 = (k_start < k_end) ? __ldg(tp)      : 0u;
    uint32_t p1 = (k_start < k_end) ? __ldg(tp + 32) : 0u;

    for (int kt = k_start; kt < k_end; ++kt) {
        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
        const uint32_t* tp_nxt = tp + kt_stride_u32;
        const uint32_t p0_n = (kt + 1 < k_end) ? __ldg(tp_nxt)      : 0u;
        const uint32_t p1_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 32) : 0u;

        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p0, lane_id, a0, a1, a2, a3);
        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        wacc0 = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, wacc0);

        dq8_mul1_4bit_reg_mma_a(p1, lane_id, a0, a1, a2, a3);
        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        wacc1 = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, wacc1);

        tp = tp_nxt;
        x_wptr += 16;
        p0 = p0_n; p1 = p1_n;
    }

    if (valid_w) {
        float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * N + nt0 * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wmma_acc_row(j, whi);
            dst_ks[r]      = wacc0[j];
            dst_ks[16 + r] = wacc1[j];
        }
    }
}
#endif

static inline int get_hip_splitk_target_ctas(int default_target, int per_cu_mult) {
#if defined(__HIP_PLATFORM_AMD__)
    struct HipCuInfo {
        int cus;
        bool is_discrete_rdna34;
    };
    static HipCuInfo info = []() -> HipCuInfo {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            // RDNA3/4 (gfx11/gfx12) report WGPs (= CU_count / 2) in multiProcessorCount.
            // Keep RDNA3.5 UMA iGPUs (gfx1150 890M, gfx1151 AI HX, prop.integrated != 0)
            // at conservative WGP-scaled caps; only discrete RDNA3/4 uses physical CU count.
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            return {prop.multiProcessorCount, false};
#else
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            const bool is_rdna34 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                    std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
            const bool disc = (prop.integrated == 0 && is_rdna34 && !is_rdna35);
            return {disc ? (prop.multiProcessorCount * 2) : prop.multiProcessorCount, disc};
#endif
        }
        return {16, false};
    }();
    if (info.is_discrete_rdna34) {
        static int env_sk = []() {
            const char* s = std::getenv("NEFON_EXL3_SK_TARGET");
            return (s && s[0]) ? std::atoi(s) : 0;
        }();
        if (env_sk > 0) return env_sk;
        // Discrete RDNA3/4 (e.g. RX 7900 XTX 96 CUs): scale target CTAs with physical CU count
        // (~10 CTAs/CU -> 960 on 7900 XTX) instead of clamping at NVIDIA's 328-CTA cap.
        return std::max(default_target, info.cus * 10);
    }
    return std::min(default_target, std::max(64, info.cus * per_cu_mult));
#else
    (void)per_cu_mult;
    return default_target;
#endif
}

template <typename F>
static inline void exl3_dispatch_bits_verify(int bits, F&& fn) {
    switch (bits) {
        case 1:  fn.template operator()<1>();  break;
        case 2:  fn.template operator()<2>();  break;
        case 3:  fn.template operator()<3>();  break;
        case 4:  fn.template operator()<4>();  break;
        case 5:  fn.template operator()<5>();  break;
        case 6:  fn.template operator()<6>();  break;
        case 7:  fn.template operator()<7>();  break;
        case 8:  fn.template operator()<8>();  break;
        case 15: fn.template operator()<15>(); break;
        case 25: fn.template operator()<25>(); break;
        case 35: fn.template operator()<35>(); break;
        case 45: fn.template operator()<45>(); break;
        case 55: fn.template operator()<55>(); break;
        case 65: fn.template operator()<65>(); break;
        case 75: fn.template operator()<75>(); break;
        default:
            throw std::runtime_error("exl3_dispatch_bits_verify: unsupported EXL3 bit-width " + std::to_string(bits));
    }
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
    const bool is_mcg = w.is_mcg();

    auto launch_fused_k1 = [&]() {
        exl3_dispatch_bits_verify(w.bits, [&]<int KB>() {
            if constexpr (KB == 3 || KB == 4 || KB == 6 || KB == 8) {
                if (M == 1 && !is_mcg) {
                    if (out_fp32) exl3_transposed_mma_fast_kernel<KB, 8, false, true, true><<<n_blocks128, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1, false);
                    else          exl3_transposed_mma_fast_kernel<KB, 8, false, false, true><<<n_blocks128, 256, 0, stream>>>(
                        x_rot, w.trellis, w.svh, y_f32, y_f16, 1, w.in_features, w.out_features, 1, false);
                    return;
                }
            }
            if (out_fp32) exl3_transposed_mma_fast_kernel<KB, 8, false, true, false><<<n_blocks128, 256, 0, stream>>>(
                x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1, is_mcg);
            else          exl3_transposed_mma_fast_kernel<KB, 8, false, false, false><<<n_blocks128, 256, 0, stream>>>(
                x_rot, w.trellis, w.svh, y_f32, y_f16, M, w.in_features, w.out_features, 1, is_mcg);
        });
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
    const int target_ctas = get_hip_splitk_target_ctas(328, 6);
    int k_grid = 1;
    while (n_ctas * k_grid < target_ctas && k_grid < 16 && (total_kt / (k_grid * 2)) >= 4) {
        k_grid *= 2;
    }

    if (k_grid == 1) {
        launch_fused_k1();
    } else {
        if (!is_mcg && M == 1 && (w.bits == 6 || w.bits == 8) && w.in_features >= 2048 && (n_tiles & 1) == 0 && k_grid == 16) {
            // Empirically 40% faster on M=1 out_proj/o_proj (4096->2048): NW_CTA=2 -> 1024 balanced CTAs!
            dim3 grid_nw2(n_tiles >> 1, k_grid);
            if (w.bits == 8) {
                exl3_transposed_mma_fast_kernel<8, 2, true, true, true><<<grid_nw2, 64, 0, stream>>>(
                    x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, false);
            } else {
                exl3_transposed_mma_fast_kernel<6, 2, true, true, true><<<grid_nw2, 64, 0, stream>>>(
                    x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, false);
            }
        } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
            if (!is_mcg && M > 1 && w.bits == 3 && (n_tiles & 3) == 0) {
                const int n_ctas4 = (n_tiles + 15) / 16; // 4 warps x 4 tiles = 256 cols/CTA
                int kg4 = k_grid;
                while (n_ctas4 * kg4 < target_ctas && kg4 < 16 && (total_kt / (kg4 * 2)) >= 4) kg4 *= 2;
                k_grid = kg4;
                dim3 grid4(n_ctas4, k_grid);
                exl3_3bit_4tile_wmma_splitk_kernel<<<grid4, 128, 0, stream>>>(
                    x_rot, w.trellis, partials_buf, M, w.in_features, w.out_features, k_grid);
            } else if (!is_mcg && M > 1 && w.bits == 4 && (n_tiles & 1) == 0) {
                const int n_ctas2 = (n_tiles + 7) / 8; // 4 warps x 2 tiles = 128 cols/CTA
                int kg2 = k_grid;
                while (n_ctas2 * kg2 < target_ctas && kg2 < 16 && (total_kt / (kg2 * 2)) >= 4) kg2 *= 2;
                k_grid = kg2;
                dim3 grid2(n_ctas2, k_grid);
                exl3_4bit_2tile_wmma_splitk_kernel<<<grid2, 128, 0, stream>>>(
                    x_rot, w.trellis, partials_buf, M, w.in_features, w.out_features, k_grid);
            } else
#endif
            {
            dim3 grid(n_ctas, k_grid);
            exl3_dispatch_bits_verify(w.bits, [&]<int KB>() {
                if constexpr (KB == 3 || KB == 4 || KB == 6 || KB == 8) {
                    if (M == 1 && !is_mcg) {
                        exl3_transposed_mma_fast_kernel<KB, 4, true, true, true><<<grid, 128, 0, stream>>>(
                            x_rot, w.trellis, w.svh, partials_buf, nullptr, 1, w.in_features, w.out_features, k_grid, false);
                        return;
                    }
                }
                exl3_transposed_mma_fast_kernel<KB, 4, true, true, false><<<grid, 128, 0, stream>>>(
                    x_rot, w.trellis, w.svh, partials_buf, nullptr, M, w.in_features, w.out_features, k_grid, is_mcg);
            });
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

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
static constexpr int EXL3_MAX_DECODE_M = 16;
#else
static constexpr int EXL3_MAX_DECODE_M = 8;
#endif

void launch_exl3_linear(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    static const int pf_min_m = []() {
        const char* s = std::getenv("HF_EXL3_PREFILL_MIN_M");
        return (s && s[0] >= '1' && s[0] <= '9') ? std::atoi(s) : 17;
    }();
    const int eff_min_m = (w.in_features <= 5120 && w.out_features <= 8192)
        ? ((w.bits == 25) ? std::min(pf_min_m, 12) : pf_min_m)
        : 32;
    if (M >= eff_min_m && (w.in_features % 64 == 0) && (w.out_features % 128 == 0)) {
        launch_exl3_linear_prefill(x, scratch, w, y_f32, y_f16, M, stream);
        return;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(EXL3_MAX_DECODE_M) * w.in_features);
    // Up to k_grid=16 partials for small/medium/FFN N (16*16*24576*4 = 24 MiB < 32 MiB scratch)
    float* partials = (w.out_features <= 24576)
        ? sb.alloc_typed<float>(16ULL * static_cast<size_t>(EXL3_MAX_DECODE_M) * w.out_features)
        : nullptr;

    for (int off = 0; off < M; off += EXL3_MAX_DECODE_M) {
        int mb = std::min(EXL3_MAX_DECODE_M, M - off);
        const half* xm = x + static_cast<size_t>(off) * w.in_features;
        float* ym_f32 = y_f32 ? (y_f32 + static_cast<size_t>(off) * w.out_features) : nullptr;
        half*  ym_f16 = y_f16 ? (y_f16 + static_cast<size_t>(off) * w.out_features) : nullptr;
        launch_wht128_in_f16(xm, w.suh, x_rot, mb, w.in_features, stream);
        launch_exl3_linear_decode_with_partials(x_rot, w, partials, ym_f32, ym_f16, mb, stream);
    }
}

__global__ __launch_bounds__(256)
void wht128_in_f16_group_kernel(
    Exl3GroupOp op,
    half* __restrict__ x_rot,
    int M
) {
    const int k_blocks = op.K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int per_b = M * k_blocks;
    if (warp_global >= op.count * per_b) return;

    const int b = warp_global / per_b;
    const int rem = warp_global - b * per_b;
    const int m = rem / k_blocks;
    const int kb = rem - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = *reinterpret_cast<const uint2*>(op.x[b] + static_cast<size_t>(m) * op.K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(op.suh[b] + col);
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + (static_cast<size_t>(b) * M + m) * op.K + col) = out_v;
}

template <int K_BITS, int NW_CTA, bool M_EQ_1>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_transposed_mma_group_kernel(
    Exl3GroupOp op,
    const half* __restrict__ x_rot_all,
    float* __restrict__ partials_all,
    int M, int k_grid
) {
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();
    const int b = blockIdx.z;
    if (b >= op.count) return;
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(op.trellis[b]);
    const half* x_rot = x_rot_all + static_cast<size_t>(b) * M * op.K;
    float* partials = partials_all + static_cast<size_t>(b) * k_grid * M * op.N;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = blockIdx.x * NW_CTA + warp_id;
    const int n_tiles_total = op.N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int total_kt = op.K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end = min(total_kt, k_start + kt_per);

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = M_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_tok = M_EQ_1 ? x_rot : (valid_b ? (x_rot + static_cast<size_t>(group_id) * op.K) : x_rot);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    Dq6LaneMeta m6(lane_id);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (K_BITS == 6) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    }

    const int n_lo = n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;
    if constexpr (M_EQ_1) {
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * op.N;
            dst_ks[n_lo] = d0;
            dst_ks[n_hi] = d2;
        }
    } else {
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        float* dst_ks = partials + static_cast<size_t>(ks) * M * op.N;
        if (m0 < M) { dst_ks[static_cast<size_t>(m0) * op.N + n_lo] = d0; dst_ks[static_cast<size_t>(m0) * op.N + n_hi] = d2; }
        if (m1 < M) { dst_ks[static_cast<size_t>(m1) * op.N + n_lo] = d1; dst_ks[static_cast<size_t>(m1) * op.N + n_hi] = d3; }
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void wht128_reduce_out_svh_group_kernel(
    Exl3GroupOp op,
    const float* __restrict__ partials_all,
    int M, int k_grid
) {
    const int n_blocks = op.N >> 7;
    const int per_b = M * n_blocks;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= op.count * per_b) return;

    const int b = warp_g / per_b;
    const int rem = warp_g - b * per_b;
    const int m = rem / n_blocks;
    const int nb = rem - m * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);

    const float* partials = partials_all + static_cast<size_t>(b) * k_grid * M * op.N;
    const size_t ks_stride = static_cast<size_t>(M) * op.N;
    const size_t base = static_cast<size_t>(m) * op.N + col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = *reinterpret_cast<const uint2*>(op.svh[b] + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(op.y_f32[b] + base) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(op.y_f16[b] + base) = o;
    }
}

void launch_exl3_group_linear(
    const Exl3GroupOp& op,
    void* scratch,
    int M,
    cudaStream_t stream
) {
    if (op.count <= 0 || M <= 0) return;
    if (op.count == 1 || M > EXL3_MAX_DECODE_M || op.count > Exl3GroupOp::kMaxBatch ||
        (op.K & 127) != 0 || (op.N & 127) != 0) {
        for (int b = 0; b < op.count; ++b) {
            Exl3Linear lw;
            lw.trellis = op.trellis[b];
            lw.suh = op.suh[b];
            lw.svh = op.svh[b];
            lw.in_features = op.K;
            lw.out_features = op.N;
            lw.bits = op.bits;
            launch_exl3_linear(op.x[b], scratch, lw, op.y_f32[b], op.y_f16[b], M, stream);
        }
        return;
    }

    const int n_tiles = op.N >> 4;
    const int n_ctas = (n_tiles + 3) / 4;
    const int total_kt = op.K >> 4;
    int k_grid = 1;
    while (op.count * n_ctas * k_grid < 328 && k_grid < 16 && (total_kt / (k_grid * 2)) >= 4 &&
           (static_cast<size_t>(op.count) * (k_grid * 2) * M * op.N * sizeof(float) <= (24ULL << 20))) {
        k_grid *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(op.count) * M * op.K);
    auto* partials = sb.alloc_typed<float>(static_cast<size_t>(op.count) * k_grid * M * op.N);

    const int total_w_in = op.count * M * (op.K >> 7);
    wht128_in_f16_group_kernel<<<(total_w_in + 7) / 8, 256, 0, stream>>>(op, x_rot, M);

    dim3 grid(n_ctas, k_grid, op.count);
    auto dispatch_grp = [&](auto tag_bits) {
        constexpr int KB = decltype(tag_bits)::value;
        if (M == 1)
            exl3_transposed_mma_group_kernel<KB, 4, true><<<grid, 128, 0, stream>>>(op, x_rot, partials, 1, k_grid);
        else
            exl3_transposed_mma_group_kernel<KB, 4, false><<<grid, 128, 0, stream>>>(op, x_rot, partials, M, k_grid);
    };
    switch (op.bits) {
        case 2: dispatch_grp(std::integral_constant<int, 2>{}); break;
        case 15: dispatch_grp(std::integral_constant<int, 15>{}); break;
        case 25: dispatch_grp(std::integral_constant<int, 25>{}); break;
        case 35: dispatch_grp(std::integral_constant<int, 35>{}); break;
        case 3: dispatch_grp(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_grp(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_grp(std::integral_constant<int, 5>{}); break;
        default: dispatch_grp(std::integral_constant<int, 6>{}); break;
    }

    const int total_w_red = op.count * M * (op.N >> 7);
    const int threads_red = (total_w_red <= 128) ? 32 : 256;
    const int warps_cta = threads_red >> 5;
    const int blks_red = (total_w_red + warps_cta - 1) / warps_cta;
    if (op.y_f32[0] != nullptr) {
        wht128_reduce_out_svh_group_kernel<true><<<blks_red, threads_red, 0, stream>>>(op, partials, M, k_grid);
    } else {
        wht128_reduce_out_svh_group_kernel<false><<<blks_red, threads_red, 0, stream>>>(op, partials, M, k_grid);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


// Additive device-descriptor grouped EXL3 linear kernels (DSV41 zero-sync MoE; Qwen4 kernels untouched).
__global__ __launch_bounds__(256)
void wht128_in_f16_dev_group_kernel(
    const Exl3DevGroupOp* __restrict__ d_op,
    half* __restrict__ x_rot,
    int K, int M
) {
    const int cnt = d_op->count;
    const int k_blocks = K >> 7;
    const int per_b = M * k_blocks;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= cnt * per_b) return;

    const int b = warp_global / per_b;
    const int rem = warp_global - b * per_b;
    const int m = rem / k_blocks;
    const int kb = rem - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = *reinterpret_cast<const uint2*>(d_op->x[b] + static_cast<size_t>(m) * K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(d_op->suh[b] + col);
    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + (static_cast<size_t>(b) * M + m) * K + col) = out_v;
}

template <int K_BITS, int NW_CTA, bool M_EQ_1>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_transposed_mma_dev_group_kernel(
    const Exl3DevGroupOp* __restrict__ d_op,
    const half* __restrict__ x_rot_all,
    float* __restrict__ partials_all,
    int K, int N, int M, int k_grid
) {
    const int b = blockIdx.z;
    if (b >= d_op->count) return;
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(d_op->trellis[b]);
    const half* x_rot = x_rot_all + static_cast<size_t>(b) * M * K;
    float* partials = partials_all + static_cast<size_t>(b) * k_grid * M * N;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = blockIdx.x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end = min(total_kt, k_start + kt_per);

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
    if constexpr (K_BITS == 6) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    }

    const int n_lo = n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;
    if constexpr (M_EQ_1) {
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * N;
            dst_ks[n_lo] = d0;
            dst_ks[n_hi] = d2;
        }
    } else {
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        float* dst_ks = partials + static_cast<size_t>(ks) * M * N;
        if (m0 < M) { dst_ks[static_cast<size_t>(m0) * N + n_lo] = d0; dst_ks[static_cast<size_t>(m0) * N + n_hi] = d2; }
        if (m1 < M) { dst_ks[static_cast<size_t>(m1) * N + n_lo] = d1; dst_ks[static_cast<size_t>(m1) * N + n_hi] = d3; }
    }
}

__global__ __launch_bounds__(256)
void wht128_reduce_out_svh_dev_group_kernel(
    const Exl3DevGroupOp* __restrict__ d_op,
    const float* __restrict__ partials_all,
    int N, int M, int k_grid
) {
    const int cnt = d_op->count;
    const int n_blocks = N >> 7;
    const int per_b = M * n_blocks;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_g >= cnt * per_b) return;

    const int b = warp_g / per_b;
    const int rem = warp_g - b * per_b;
    const int m = rem / n_blocks;
    const int nb = rem - m * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);

    const float* partials = partials_all + static_cast<size_t>(b) * k_grid * M * N;
    const size_t ks_stride = static_cast<size_t>(M) * N;
    const size_t base = static_cast<size_t>(m) * N + col;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int ks = 0; ks < k_grid; ++ks) {
        float4 f = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }

    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = *reinterpret_cast<const uint2*>(d_op->svh[b] + col);
    half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);
    *reinterpret_cast<float4*>(d_op->y_f32[b] + base) = make_float4(v0, v1, v2, v3);
}

void launch_exl3_group_linear_dev(
    const Exl3DevGroupOp* d_op,
    void* scratch,
    int max_batch,
    int K,
    int N,
    int bits,
    int M,
    cudaStream_t stream
) {
    if (max_batch <= 0 || M <= 0 || M > EXL3_MAX_DECODE_M ||
        max_batch > Exl3DevGroupOp::kMaxBatch || (K & 127) != 0 || (N & 127) != 0) {
        return;
    }
    const int n_tiles = N >> 4;
    const int n_ctas = (n_tiles + 3) / 4;
    const int total_kt = K >> 4;
    const int eff_batch = (max_batch > 1) ? ((max_batch + 1) / 2) : 1;
    int k_grid = 1;
    while (eff_batch * n_ctas * k_grid < 328 && k_grid < 8 && (total_kt / (k_grid * 2)) >= 4 &&
           (static_cast<size_t>(max_batch) * (k_grid * 2) * M * N * sizeof(float) <= (24ULL << 20))) {
        k_grid *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(max_batch) * M * K);
    auto* partials = sb.alloc_typed<float>(static_cast<size_t>(max_batch) * k_grid * M * N);

    const int total_w_in = max_batch * M * (K >> 7);
    wht128_in_f16_dev_group_kernel<<<(total_w_in + 7) / 8, 256, 0, stream>>>(d_op, x_rot, K, M);

    dim3 grid(n_ctas, k_grid, max_batch);
    auto dispatch_grp = [&](auto tag_bits) {
        constexpr int KB = decltype(tag_bits)::value;
        if (M == 1)
            exl3_transposed_mma_dev_group_kernel<KB, 4, true><<<grid, 128, 0, stream>>>(d_op, x_rot, partials, K, N, 1, k_grid);
        else
            exl3_transposed_mma_dev_group_kernel<KB, 4, false><<<grid, 128, 0, stream>>>(d_op, x_rot, partials, K, N, M, k_grid);
    };
    switch (bits) {
        case 2: dispatch_grp(std::integral_constant<int, 2>{}); break;
        case 15: dispatch_grp(std::integral_constant<int, 15>{}); break;
        case 25: dispatch_grp(std::integral_constant<int, 25>{}); break;
        case 35: dispatch_grp(std::integral_constant<int, 35>{}); break;
        case 3: dispatch_grp(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_grp(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_grp(std::integral_constant<int, 5>{}); break;
        default: dispatch_grp(std::integral_constant<int, 6>{}); break;
    }

    const int total_w_red = max_batch * M * (N >> 7);
    const int threads_red = (total_w_red <= 128) ? 32 : 256;
    const int warps_cta = threads_red >> 5;
    const int blks_red = (total_w_red + warps_cta - 1) / warps_cta;
    wht128_reduce_out_svh_dev_group_kernel<<<blks_red, threads_red, 0, stream>>>(d_op, partials, N, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Additive 5-kernel fused flat-CSR variable-M MoE kernels for DSV41 (Qwen4 untouched).
__global__ __launch_bounds__(256)
void wht128_in_flat_gu_kernel(
    const Exl3FlatMoeOp* __restrict__ d_op,
    const half* __restrict__ d_x_f16,
    half* __restrict__ x_rot_gu,
    int max_rows, int H
) {
    const int k_blocks = H >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r = wg / (2 * k_blocks);
    if (r >= d_op->total_rows) return;
    const int rem = wg - r * (2 * k_blocks);
    const int is_w3 = (rem >= k_blocks) ? 1 : 0;
    const int kb = is_w3 ? (rem - k_blocks) : rem;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const int u = d_op->exp_of_row[r];
    const int t = d_op->tok_row[r];
    const half* suh = is_w3 ? d_op->w3_suh[u] : d_op->w1_suh[u];

    const uint2 xv = *reinterpret_cast<const uint2*>(d_x_f16 + static_cast<size_t>(t) * H + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    const half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
    const half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));

    float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 out_v;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_gu + (static_cast<size_t>(is_w3) * max_rows + r) * H + col) = out_v;
}

template <int K_BITS, int NW_CTA, bool IS_GU, bool T_EQ_1>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_mma_flat_kernel(
    const Exl3FlatMoeOp* __restrict__ d_op,
    const half* __restrict__ x_rot_base,
    float* __restrict__ partials_base,
    int max_rows, int K, int N, int k_grid
) {
    const int u = IS_GU ? (blockIdx.z >> 1) : blockIdx.z;
    if (u >= d_op->num_exp) return;
    const int is_w3 = IS_GU ? (blockIdx.z & 1) : 0;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = blockIdx.x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int M = T_EQ_1 ? 1 : d_op->m_cnt[u];
    const int r0 = d_op->row_off[u];
    const uint16_t* tr_p = IS_GU ? (is_w3 ? d_op->w3_tr[u] : d_op->w1_tr[u]) : d_op->w2_tr[u];
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(tr_p);
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();

    const size_t x_plane = IS_GU ? (static_cast<size_t>(is_w3) * max_rows) : 0;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0 = tid_in_g * 2;
    const bool valid_b = T_EQ_1 ? (group_id == 0) : (group_id < M);
    const half* x_tok = x_rot_base + (x_plane + r0 + (valid_b ? group_id : 0)) * K;

    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end = min(total_kt, k_start + kt_per);
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + (k_start << 4) + k_off0);

    Dq6LaneMeta m6(lane_id);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (K_BITS == 6) {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t p_lo = __ldg(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
    }

    const int n_lo = n_tile * 16 + group_id;
    const int n_hi = n_lo + 8;
    if constexpr (T_EQ_1) {
        if (tid_in_g == 0) {
            float* dst = partials_base + ((x_plane + r0) * k_grid + ks) * N;
            dst[n_lo] = d0;
            dst[n_hi] = d2;
        }
    } else {
        const int m0 = tid_in_g * 2;
        const int m1 = m0 + 1;
        if (m0 < M) {
            float* dst0 = partials_base + ((x_plane + r0 + m0) * k_grid + ks) * N;
            dst0[n_lo] = d0;
            dst0[n_hi] = d2;
        }
        if (m1 < M) {
            float* dst1 = partials_base + ((x_plane + r0 + m1) * k_grid + ks) * N;
            dst1[n_lo] = d1;
            dst1[n_hi] = d3;
        }
    }
}

// Fuses: gate reduce+WHT+svh, up reduce+WHT+svh, SwiGLU clamp, down suh, and WHT_in for w2.
__global__ __launch_bounds__(256)
void wht128_swiglu_rot_flat_kernel(
    const Exl3FlatMoeOp* __restrict__ d_op,
    const float* __restrict__ partials_gu,
    half* __restrict__ interm_rot,
    int max_rows, int inter, int k_grid_gu, float lim
) {
    const int n_blocks = inter >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r = wg / n_blocks;
    if (r >= d_op->total_rows) return;
    const int nb = wg - r * n_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (nb << 7) + (lane << 2);
    const int u = d_op->exp_of_row[r];

    const float* pg = partials_gu + static_cast<size_t>(r) * k_grid_gu * inter + col;
    const float* pu = partials_gu + (static_cast<size_t>(max_rows) + r) * k_grid_gu * inter + col;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (int ks = 0; ks < k_grid_gu; ++ks) {
        const float4 fg = *reinterpret_cast<const float4*>(pg + static_cast<size_t>(ks) * inter);
        const float4 fu = *reinterpret_cast<const float4*>(pu + static_cast<size_t>(ks) * inter);
        g0 += fg.x; g1 += fg.y; g2 += fg.z; g3 += fg.w;
        u0 += fu.x; u1 += fu.y; u2 += fu.z; u3 += fu.w;
    }
    wht128_warp_f32(g0, g1, g2, g3, lane);
    wht128_warp_f32(u0, u1, u2, u3, lane);

    const uint2 sg = *reinterpret_cast<const uint2*>(d_op->w1_svh[u] + col);
    const uint2 su = *reinterpret_cast<const uint2*>(d_op->w3_svh[u] + col);
    const uint2 sd = *reinterpret_cast<const uint2*>(d_op->w2_suh[u] + col);
    const half2 sg0 = *reinterpret_cast<const half2*>(&sg.x), sg1 = *reinterpret_cast<const half2*>(&sg.y);
    const half2 su0 = *reinterpret_cast<const half2*>(&su.x), su1 = *reinterpret_cast<const half2*>(&su.y);
    const half2 sd0 = *reinterpret_cast<const half2*>(&sd.x), sd1 = *reinterpret_cast<const half2*>(&sd.y);

    auto swiglu_h = [&](float gv, float uv) -> half {
        gv = fminf(gv, lim);
        uv = fmaxf(-lim, fminf(lim, uv));
        return __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
    };
    const half2 h0 = __hmul2(__halves2half2(swiglu_h(g0 * __low2float(sg0), u0 * __low2float(su0)),
                                            swiglu_h(g1 * __high2float(sg0), u1 * __high2float(su0))), sd0);
    const half2 h1 = __hmul2(__halves2half2(swiglu_h(g2 * __low2float(sg1), u2 * __low2float(su1)),
                                            swiglu_h(g3 * __high2float(sg1), u3 * __high2float(su1))), sd1);

    float o0 = __low2float(h0), o1 = __high2float(h0), o2 = __low2float(h1), o3 = __high2float(h1);
    wht128_warp_f32(o0, o1, o2, o3, lane);

    uint2 out_v;
    const half2 r0 = __floats2half2_rn(o0, o1);
    const half2 r1 = __floats2half2_rn(o2, o3);
    out_v.x = *reinterpret_cast<const uint32_t*>(&r0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&r1);
    *reinterpret_cast<uint2*>(interm_rot + static_cast<size_t>(r) * inter + col) = out_v;
}

// Fuses: down reduce+WHT+svh + deterministic weighted accumulate into d_out_f32[t, H].
__global__ __launch_bounds__(32)
void wht128_reduce_scatter_flat_kernel(
    const Exl3FlatMoeOp* __restrict__ d_op,
    const float* __restrict__ partials_dn,
    float* __restrict__ d_out_f32,
    int H, int k_grid_dn
) {
    const int nb = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = (nb << 7) + (lane << 2);
    const int R = d_op->total_rows;
    if (R <= 0) return;

    float4 acc = *reinterpret_cast<const float4*>(d_out_f32 + static_cast<size_t>(t) * H + col);
    bool touched = false;
    for (int r = 0; r < R; ++r) {
        if (d_op->tok_row[r] != t) continue;
        const float wt = d_op->row_wt[r];
        const int u = d_op->exp_of_row[r];
        const float* pd = partials_dn + static_cast<size_t>(r) * k_grid_dn * H + col;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int ks = 0; ks < k_grid_dn; ++ks) {
            const float4 f = *reinterpret_cast<const float4*>(pd + static_cast<size_t>(ks) * H);
            v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane);
        const uint2 sv = *reinterpret_cast<const uint2*>(d_op->w2_svh[u] + col);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        acc.x += (v0 * __low2float(s0)) * wt;
        acc.y += (v1 * __high2float(s0)) * wt;
        acc.z += (v2 * __low2float(s1)) * wt;
        acc.w += (v3 * __high2float(s1)) * wt;
        touched = true;
    }
    if (touched) {
        *reinterpret_cast<float4*>(d_out_f32 + static_cast<size_t>(t) * H + col) = acc;
    }
}

void launch_exl3_flat_moe_dev(
    const Exl3FlatMoeOp* d_op,
    const half* d_x_f16,
    float* d_out_f32,
    void* scratch,
    int max_exp,
    int max_rows,
    int T,
    int H,
    int inter,
    int bits_gu,
    int bits_dn,
    float swiglu_limit,
    cudaStream_t stream,
    cudaEvent_t ev_wait_down
) {
    if (max_exp <= 0 || max_rows <= 0 || T <= 0 || T > 32 ||
        max_exp > Exl3FlatMoeOp::kMaxExp || max_rows > Exl3FlatMoeOp::kMaxRows ||
        (H & 127) != 0 || (inter & 127) != 0) {
        return;
    }
    const int n_ctas_gu = ((inter >> 4) + 3) / 4;
    const int n_ctas_dn = ((H >> 4) + 3) / 4;
    const int eff_u = (T == 1) ? max_exp : std::max(1, (max_exp * 2 + 2) / 3);
    int k_grid_gu = 1;
    while (2 * eff_u * n_ctas_gu * k_grid_gu < 328 && k_grid_gu < 8 && ((H >> 4) / (k_grid_gu * 2)) >= 4 &&
           static_cast<size_t>(2) * max_rows * (k_grid_gu * 2) * inter * sizeof(float) <= (12ULL << 20)) {
        k_grid_gu *= 2;
    }
    int k_grid_dn = 1;
    while (eff_u * n_ctas_dn * k_grid_dn < 328 && k_grid_dn < 8 && ((inter >> 4) / (k_grid_dn * 2)) >= 4 &&
           static_cast<size_t>(max_rows) * (k_grid_dn * 2) * H * sizeof(float) <= (12ULL << 20)) {
        k_grid_dn *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot_gu    = sb.alloc_typed<half>(static_cast<size_t>(2) * max_rows * H);
    auto* partials_gu = sb.alloc_typed<float>(static_cast<size_t>(2) * max_rows * k_grid_gu * inter);
    auto* interm_rot  = sb.alloc_typed<half>(static_cast<size_t>(max_rows) * inter);
    auto* partials_dn = sb.alloc_typed<float>(static_cast<size_t>(max_rows) * k_grid_dn * H);

    const int w_in = 2 * max_rows * (H >> 7);
    wht128_in_flat_gu_kernel<<<(w_in + 7) / 8, 256, 0, stream>>>(d_op, d_x_f16, x_rot_gu, max_rows, H);

    auto run_mma = [&](auto is_gu_tag, int bits, dim3 grid, const half* xr, float* pa, int K, int N, int kg) {
        constexpr bool IS_GU = decltype(is_gu_tag)::value;
        auto go = [&](auto b_tag) {
            constexpr int KB = decltype(b_tag)::value;
            if (T == 1) exl3_mma_flat_kernel<KB, 4, IS_GU, true><<<grid, 128, 0, stream>>>(d_op, xr, pa, max_rows, K, N, kg);
            else        exl3_mma_flat_kernel<KB, 4, IS_GU, false><<<grid, 128, 0, stream>>>(d_op, xr, pa, max_rows, K, N, kg);
        };
        switch (bits) {
            case 2: go(std::integral_constant<int, 2>{}); break;
            case 15: go(std::integral_constant<int, 15>{}); break;
            case 25: go(std::integral_constant<int, 25>{}); break;
            case 35: go(std::integral_constant<int, 35>{}); break;
            case 3: go(std::integral_constant<int, 3>{}); break;
            case 4: go(std::integral_constant<int, 4>{}); break;
            case 5: go(std::integral_constant<int, 5>{}); break;
            default: go(std::integral_constant<int, 6>{}); break;
        }
    };

    run_mma(std::true_type{}, bits_gu, dim3(n_ctas_gu, k_grid_gu, 2 * max_exp), x_rot_gu, partials_gu, H, inter, k_grid_gu);

    const int w_sw = max_rows * (inter >> 7);
    wht128_swiglu_rot_flat_kernel<<<(w_sw + 7) / 8, 256, 0, stream>>>(
        d_op, partials_gu, interm_rot, max_rows, inter, k_grid_gu, swiglu_limit);

    // Split-join: gate the down MMA on ev_wait_down so it joins only after the
    // cache's down-bank fill has landed (graph-legal cudaStreamWaitEvent).
    if (ev_wait_down != nullptr) {
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_wait_down, 0));
    }

    run_mma(std::false_type{}, bits_dn, dim3(n_ctas_dn, k_grid_dn, max_exp), interm_rot, partials_dn, inter, H, k_grid_dn);

    wht128_reduce_scatter_flat_kernel<<<dim3(H >> 7, T), 32, 0, stream>>>(
        d_op, partials_dn, d_out_f32, H, k_grid_dn);
    HF_CUDA_CHECK(cudaPeekAtLastError());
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
    if (M > 8) {
        launch_exl3_linear_prefill(x_rot, scratch, w, y_f32, y_f16, M, stream, true);
        return;
    }
    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    float* partials = (w.out_features <= 16384)
        ? sb.alloc_typed<float>(16ULL * static_cast<size_t>(EXL3_MAX_DECODE_M) * w.out_features)
        : nullptr;
    for (int off = 0; off < M; off += EXL3_MAX_DECODE_M) {
        int mb = std::min(EXL3_MAX_DECODE_M, M - off);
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
    half*           fuse_silu_mul_out;
    float           fuse_silu_clamp;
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

void launch_wht128_in_multi_f16_pair(
    const half* x,
    const half* suh0,
    const half* suh1,
    half* x_rot_all,
    int M, int K, cudaStream_t stream
) {
    Exl3MultiKernelArgs args{};
    args.count = 2;
    args.K = K;
    args.suh[0] = suh0;
    args.suh[1] = suh1;
    const int in_warps = M * (K >> 7);
    if (in_warps * 2 <= 96) {
        wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M);
    } else {
        wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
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
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][4][16][12];
#endif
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
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane_id, s_w[warp_id][kt & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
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
        if (k_start < k_end) {
            uint32_t c0 = __ldg(tile_ptr + m6.idx0);
            uint32_t c1 = __ldg(tile_ptr + m6.idx1);
            uint32_t c2 = __ldg(tile_ptr + m6.idx2);
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (kt + 1 < k_end) {
                    const uint32_t* tpn = tile_ptr + kt_stride_u32;
                    n0 = __ldg(tpn + m6.idx0);
                    n1 = __ldg(tpn + m6.idx1);
                    n2 = __ldg(tpn + m6.idx2);
                }
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                uint32_t lo  = __funnelshift_r(c2, c1, m6.sh);
                uint32_t mid = __funnelshift_r(c1, c0, m6.sh);
                uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
                HF_FSHF_IMM(m0, lo, mid, 18);
                w7 = lo & 0xFFFFu;
                HF_BFE16_IMM(w6, lo, 6);
                HF_BFE16_IMM(w5, lo, 12);
                w4 = m0 & 0xFFFFu;
                HF_BFE16_IMM(w3, m0, 6);
                HF_BFE16_IMM(w2, m0, 12);
                HF_BFE16_IMM(w1, mid, 4);
                HF_BFE16_IMM(w0, mid, 10);
                half2 f00 = decode_mul1_2(w0, w1);
                half2 f01 = decode_mul1_2(w2, w3);
                half2 f10 = decode_mul1_2(w4, w5);
                half2 f11 = decode_mul1_2(w6, w7);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&f00);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&f10);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&f01);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&f11);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                c0 = n0; c1 = n1; c2 = n2;
                tile_ptr += kt_stride_u32;
                x_ptr0   += 8;
            }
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
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (args.fuse_silu_mul_out != nullptr && args.count == 2 && args.out_n[0] == args.out_n[1]) {
        const int n_blks = args.blk128_off[1];
        if (warp_g >= M * n_blks) return;
        const int m = warp_g / n_blks;
        const int local_nb = warp_g - m * n_blks;
        const int local_col = (local_nb << 7) + (lane << 2);
        const size_t ks_stride = static_cast<size_t>(M) * args.total_N;
        const size_t base0 = static_cast<size_t>(m) * args.total_N + args.n_off[0] + local_col;
        const size_t base1 = static_cast<size_t>(m) * args.total_N + args.n_off[1] + local_col;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int ks = 0; ks < k_grid; ++ks) {
            const float4 fg = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base0);
            const float4 fu = *reinterpret_cast<const float4*>(partials + ks * ks_stride + base1);
            g0 += fg.x; g1 += fg.y; g2 += fg.z; g3 += fg.w;
            u0 += fu.x; u1 += fu.y; u2 += fu.z; u3 += fu.w;
        }
        wht128_warp_f32(g0, g1, g2, g3, lane);
        wht128_warp_f32(u0, u1, u2, u3, lane);
        const uint2 sg = __ldg(reinterpret_cast<const uint2*>(args.svh[0] + local_col));
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(args.svh[1] + local_col));
        const half2 sg0 = *reinterpret_cast<const half2*>(&sg.x);
        const half2 sg1 = *reinterpret_cast<const half2*>(&sg.y);
        const half2 su0 = *reinterpret_cast<const half2*>(&su.x);
        const half2 su1 = *reinterpret_cast<const half2*>(&su.y);
        g0 *= __low2float(sg0); g1 *= __high2float(sg0);
        g2 *= __low2float(sg1); g3 *= __high2float(sg1);
        u0 *= __low2float(su0); u1 *= __high2float(su0);
        u2 *= __low2float(su1); u3 *= __high2float(su1);
        if (args.fuse_silu_clamp > 0.0f) {
            const float lim = args.fuse_silu_clamp;
            g0 = fminf(g0, lim); g1 = fminf(g1, lim); g2 = fminf(g2, lim); g3 = fminf(g3, lim);
            u0 = fmaxf(-lim, fminf(lim, u0)); u1 = fmaxf(-lim, fminf(lim, u1));
            u2 = fmaxf(-lim, fminf(lim, u2)); u3 = fmaxf(-lim, fminf(lim, u3));
        }
        auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
        const half2 h0 = __floats2half2_rn(silu(g0) * u0, silu(g1) * u1);
        const half2 h1 = __floats2half2_rn(silu(g2) * u2, silu(g3) * u3);
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
        const size_t out_base = static_cast<size_t>(m) * args.out_n[0] + local_col;
        *reinterpret_cast<uint2*>(args.fuse_silu_mul_out + out_base) = out_u2;
        return;
    }

    const int total_blks = args.blk128_off[args.count];
    if (warp_g >= M * total_blks) return;

    const int m = warp_g / total_blks;
    const int g_nb = warp_g - m * total_blks;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_nb >= args.blk128_off[i]) p = i;
    }
    const int local_nb = g_nb - args.blk128_off[p];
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

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// Fused K_GRID=1 Multi-Output 6-bpw EXL3 WMMA + WHT-128 + svh (M in 2..8):
// Eliminates partials DRAM round-trip and separate reduce kernel (40 launches/step across GDN+QSA!).
__global__ __launch_bounds__(256)
void exl3_multi_fused_k1_6bit_wmma_kernel(
    const half* __restrict__ x_rot_all, // [count, M, K]
    Exl3MultiKernelArgs args,
    int M
) {
    constexpr int TILE_U32 = 48; // 6 bpw
    const int g_blk = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_blk >= args.blk128_off[i]) p = i;
    }
    const int local_blk = g_blk - args.blk128_off[p];
    const int warp_id   = threadIdx.x >> 5; // 0..7
    const int lane_id   = threadIdx.x & 31;
    const int n_tile    = local_blk * 8 + warp_id;
    const int n_tiles_p = args.out_n[p] >> 4;
    if (n_tile >= n_tiles_p) return;

    const int K        = args.K;
    const int total_kt = K >> 4;
    const int wcol     = lane_id & 15;
    const int whi      = lane_id >> 4;
    const bool valid_w = (wcol < M);

    const half* x_p = x_rot_all + static_cast<size_t>(p) * M * K;
    const half* x_wptr = valid_w ? (x_p + static_cast<size_t>(wcol) * K) : nullptr;

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(args.trellis[p]);
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_p) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + static_cast<size_t>(n_tile) * TILE_U32;

    Dq6LaneMeta m6(lane_id);
    wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const wmma_hv_t zero_hv = {};
#if defined(NEFON_HIP_WMMA_GFX11)
    union MultiFusedSmem {
        uint32_t s_w[8][2][16][12];
        float s_out[8][128];
    };
    __shared__ MultiFusedSmem mfsmem;
#endif
    for (int kt = 0; kt < total_kt; ++kt) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane_id, mfsmem.s_w[warp_id][kt & 1]);
#else
        const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
        const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
        wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        tile_ptr += kt_stride_u32;
        x_wptr   += 16;
    }

#if defined(NEFON_HIP_WMMA_GFX11)
    __syncthreads();
    float (&s_out)[8][128] = mfsmem.s_out;
#else
    __shared__ float s_out[8][128];
#endif
    if (valid_w) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_out[wcol][warp_id * 16 + wmma_acc_row(j, whi)] = wacc[j];
    }
    __syncthreads();

    if (warp_id < M) {
        const int m = warp_id;
        const int col4 = lane_id << 2;
        const int out_col = local_blk * 128 + col4;
        float4 f = *reinterpret_cast<const float4*>(&s_out[m][col4]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht128_warp_f32(v0, v1, v2, v3, lane_id);

        const uint2 sv = *reinterpret_cast<const uint2*>(args.svh[p] + out_col);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0);
        v1 *= __high2float(s0);
        v2 *= __low2float(s1);
        v3 *= __high2float(s1);

        const int N = args.out_n[p];
        if (args.y_f32[p] != nullptr) {
            *reinterpret_cast<float4*>(args.y_f32[p] + static_cast<size_t>(m) * N + out_col) =
                make_float4(v0, v1, v2, v3);
        }
        if (args.y_f16[p] != nullptr) {
            uint2 o;
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            o.x = *reinterpret_cast<const uint32_t*>(&h0);
            o.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(args.y_f16[p] + static_cast<size_t>(m) * N + out_col) = o;
        }
    }
}
#endif

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream
) {
    if (M > EXL3_MAX_DECODE_M) {
        for (int i = 0; i < spec.count; ++i) {
            launch_exl3_linear(x, scratch, *spec.w[i], spec.y_f32[i], spec.y_f16[i], M, stream);
        }
        return;
    }

    // Mixed-BPW / MCG guard: if any projection is MCG or differs in bitrate, dispatch sequentially
    // via launch_exl3_linear (or delegate uniform non-6-bit mul1 sets to launch_exl3_multi_linear_kbit).
    const int b0 = spec.w[0]->bits;
    bool any_mcg = false;
    bool mixed_bits = false;
    for (int i = 0; i < spec.count; ++i) {
        if (spec.w[i]->is_mcg()) any_mcg = true;
        if (spec.w[i]->bits != b0) mixed_bits = true;
    }
    if (any_mcg || mixed_bits) {
        if (spec.gdn_conv_w != nullptr) {
            throw std::runtime_error("launch_exl3_multi_linear_6bit: mixed bitwidths/MCG incompatible with fused GDN conv1d");
        }
        for (int j = 0; j < spec.count; ++j) {
            launch_exl3_linear(x, scratch, *spec.w[j], spec.y_f32[j], spec.y_f16[j], M, stream);
        }
        return;
    }
    if (b0 != 6) {
        if (spec.gdn_conv_w != nullptr) {
            throw std::runtime_error("launch_exl3_multi_linear_6bit: fused GDN conv1d requires 6-bit projections");
        }
        launch_exl3_multi_linear_kbit(x, scratch, spec, M, b0, stream);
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
    args.fuse_silu_mul_out = (spec.count == 2 && args.out_n[0] == args.out_n[1]) ? spec.fuse_silu_mul_out : nullptr;
    args.fuse_silu_clamp   = spec.fuse_silu_clamp;
    args.gdn_conv_w   = spec.gdn_conv_w;
    args.gdn_conv_in  = spec.gdn_conv_in;
    args.gdn_conv_out = spec.gdn_conv_out;
    args.gdn_qkv_silu = spec.gdn_qkv_silu;

    const int total_kt = args.K >> 4;
    const int target_multi_ctas = get_hip_splitk_target_ctas(576, 8);
    const size_t x_rot_bytes = static_cast<size_t>(spec.count) * M * args.K * sizeof(half);
    const size_t part1_bytes = static_cast<size_t>(M) * args.total_N * sizeof(float);
    const size_t scratch_budget = (31ULL << 20);
    int k_grid = 1;
    while (cum_cta * k_grid < target_multi_ctas && k_grid < 8 && (total_kt / (k_grid * 2)) >= 16 &&
           (x_rot_bytes + static_cast<size_t>(k_grid * 2) * part1_bytes) <= scratch_budget) {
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

    if (M == 1) {
        dim3 grid_mm(cum_cta, k_grid);
        exl3_multi_splitk_6bit_kernel<true><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        if (k_grid == 1 && args.gdn_conv_w == nullptr) {
            exl3_multi_fused_k1_6bit_wmma_kernel<<<cum_blk128, 256, 0, stream>>>(x_rot_all, args, M);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
#endif
        dim3 grid_mm(cum_cta, k_grid);
        exl3_multi_splitk_6bit_kernel<false><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
    }

    const int tot_red = (args.fuse_silu_mul_out != nullptr) ? (M * args.blk128_off[1]) : (M * cum_blk128);
    const int thr_red = (tot_red <= 128) ? 32 : 256;
    const int w_cta   = thr_red >> 5;
    const int red_blks = (tot_red + w_cta - 1) / w_cta;
    wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(partials, args, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Additive 4/5-bit multi-projection split-K MMA kernel for DSV41 dense 5-bit MLA & 4-bit MTP (Qwen4 6-bit untouched).
template <int K_BITS, bool M_EQ_1>
__global__ __launch_bounds__(128)
void exl3_multi_splitk_kbit_kernel(
    const half* __restrict__ x_rot_all,
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,
    int M, int k_grid
) {
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();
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

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    if constexpr (!M_EQ_1) {
#if defined(NEFON_HIP_WMMA_GFX11)
        // Single-slot per-warp LDS transpose (3 KB total -> full 16 waves/SIMD!)
        __shared__ uint32_t s_w[4][16][12];
#endif
        const int wcol = lane_id & 15;
        const int whi  = lane_id >> 4;
        const bool valid_w = (wcol < M);
        const half* x_wptr = x_p + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (K_BITS == 4) {
            const uint32_t* tp_lane = tile_ptr + lane_id;
            uint32_t p_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
            for (int kt = k_start; kt < k_end; ++kt) {
                const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                const uint32_t p_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_cur, lane_id, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const wmma_hv_t a_hv = ld_wmma_hv(&s_w[warp_id][wcol][0], whi);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tp_lane += kt_stride_u32;
                x_wptr  += 16;
                p_cur    = p_next;
            }
        } else if constexpr (K_BITS == 3) {
            const Dq3LaneMeta m3(lane_id);
            const uint32_t* tp_lane = tile_ptr + (lane_id < 24 ? lane_id : 0);
            uint32_t w_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
            for (int kt = k_start; kt < k_end; ++kt) {
                const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                const uint32_t w_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_3bit_shfl_mma_a(w_cur, m3, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const wmma_hv_t a_hv = ld_wmma_hv(&s_w[warp_id][wcol][0], whi);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tp_lane += kt_stride_u32;
                x_wptr  += 16;
                w_cur    = w_next;
            }
        } else {
            for (int kt = k_start; kt < k_end; ++kt) {
                const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
                uint32_t a0, a1, a2, a3;
                dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const wmma_hv_t a_hv = ld_wmma_hv(&s_w[warp_id][wcol][0], whi);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr += kt_stride_u32;
                x_wptr   += 16;
            }
        }
        if (valid_w) {
            float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N
                          + args.n_off[p] + n_tile * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
        }
        return;
    }
#endif

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (M_EQ_1) {
            uint32_t p_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
            for (int kt = k_start; kt < k_end; ++kt) {
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                const uint32_t p_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(p_cur, lane_id, a0, a1, a2, a3);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tp_lane += kt_stride_u32;
                x_ptr0 += 8;
                p_cur = p_next;
            }
            d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
            d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        } else
#endif
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(__ldg(tp_lane), lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else if constexpr (K_BITS == 3) {
        const Dq3LaneMeta m3(lane_id);
        const uint32_t* tp_lane = tile_ptr + (lane_id < 24 ? lane_id : 0);
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (M_EQ_1) {
            uint32_t w_cur = (k_start < k_end) ? __ldg(tp_lane) : 0u;
            for (int kt = k_start; kt < k_end; ++kt) {
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                const uint32_t w_next = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride_u32) : 0u;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_3bit_shfl_mma_a(w_cur, m3, a0, a1, a2, a3);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tp_lane += kt_stride_u32;
                x_ptr0 += 8;
                w_cur = w_next;
            }
            d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
            d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        } else
#endif
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_3bit_shfl_mma_a(__ldg(tp_lane), m3, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tp_lane += kt_stride_u32;
            x_ptr0 += 8;
        }
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (M_EQ_1) {
            for (int kt = k_start; kt < k_end; ++kt) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
                const uint32_t b0 = __ldg(x_ptr0);
                const uint32_t b1 = __ldg(x_ptr0 + 4);
                d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
                d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
                tile_ptr += kt_stride_u32;
                x_ptr0 += 8;
            }
            d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
            d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        } else
#endif
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_kbit_ldg_mma_a<K_BITS>(tile_ptr, lane_id, a0, a1, a2, a3);
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_b) { b0 = __ldg(x_ptr0); b1 = __ldg(x_ptr0 + 4); }
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0 += 8;
        }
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
        if (m0 < M) { dst_ks[static_cast<size_t>(m0) * args.total_N + n_lo] = d0; dst_ks[static_cast<size_t>(m0) * args.total_N + n_hi] = d2; }
        if (m1 < M) { dst_ks[static_cast<size_t>(m1) * args.total_N + n_lo] = d1; dst_ks[static_cast<size_t>(m1) * args.total_N + n_hi] = d3; }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
__global__ __launch_bounds__(128)
void exl3_3bit_4tile_multi_wmma_splitk_kernel(
    const half* __restrict__ x_rot_all,
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,
    int M, int k_grid
) {
    constexpr int NW_CTA = 4;
    const int g_cta = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_cta >= args.cta_off[i]) p = i;
    }
    const int local_cta = g_cta - args.cta_off[p];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tiles_p = args.out_n[p] >> 4;
    const int nt0 = (local_cta * NW_CTA + warp_id) * 4;
    if (nt0 >= n_tiles_p) return;

    const int K = args.K;
    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    __shared__ uint32_t s_tile[NW_CTA][96];
    __shared__ uint32_t s_w[NW_CTA][16][12];

    const int wcol = lane_id & 15;
    const int whi  = lane_id >> 4;
    const bool valid_w = (wcol < M);
    const half* x_p = x_rot_all + static_cast<size_t>(p) * M * K;
    const half* x_wptr = x_p + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);
    const Dq3LaneMeta m3(lane_id);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(args.trellis[p]);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_p) * 24;
    const uint32_t* tp = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_p + nt0) * 24 + lane_id;

    wmma_fv8_t wacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint32_t w0 = (k_start < k_end) ? __ldg(tp)      : 0u;
    uint32_t w1 = (k_start < k_end) ? __ldg(tp + 32) : 0u;
    uint32_t w2 = (k_start < k_end) ? __ldg(tp + 64) : 0u;

    for (int kt = k_start; kt < k_end; ++kt) {
        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
        const uint32_t* tp_nxt = tp + kt_stride_u32;
        const uint32_t w0_n = (kt + 1 < k_end) ? __ldg(tp_nxt)      : 0u;
        const uint32_t w1_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 32) : 0u;
        const uint32_t w2_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 64) : 0u;

        s_tile[warp_id][lane_id]      = w0;
        s_tile[warp_id][lane_id + 32] = w1;
        s_tile[warp_id][lane_id + 64] = w2;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        auto do_tile = [&](int t, wmma_fv8_t& acc) {
            const uint32_t u0 = s_tile[warp_id][t * 24 + m3.off0];
            const uint32_t u1 = s_tile[warp_id][t * 24 + m3.off1];
            uint32_t a0, a1, a2, a3;
            dq8_mul1_3bit_reg_mma_a(u0, u1, m3.s2, a0, a1, a2, a3);
            mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            acc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, acc);
        };
        do_tile(0, wacc0);
        do_tile(1, wacc1);
        do_tile(2, wacc2);
        do_tile(3, wacc3);

        tp = tp_nxt;
        x_wptr += 16;
        w0 = w0_n; w1 = w1_n; w2 = w2_n;
    }

    if (valid_w) {
        float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N
                      + args.n_off[p] + nt0 * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wmma_acc_row(j, whi);
            dst_ks[r]      = wacc0[j];
            dst_ks[16 + r] = wacc1[j];
            dst_ks[32 + r] = wacc2[j];
            dst_ks[48 + r] = wacc3[j];
        }
    }
}

__global__ __launch_bounds__(128)
void exl3_4bit_2tile_multi_wmma_splitk_kernel(
    const half* __restrict__ x_rot_all,
    Exl3MultiKernelArgs args,
    float* __restrict__ partials,
    int M, int k_grid
) {
    constexpr int NW_CTA = 4;
    const int g_cta = blockIdx.x;
    int p = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < args.count && g_cta >= args.blk128_off[i]) p = i;
    }
    const int local_cta = g_cta - args.blk128_off[p];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tiles_p = args.out_n[p] >> 4;
    const int nt0 = (local_cta * NW_CTA + warp_id) * 2;
    if (nt0 >= n_tiles_p) return;

    const int K = args.K;
    const int total_kt = K >> 4;
    const int ks = blockIdx.y;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int k_start = ks * kt_per;
    const int k_end   = min(total_kt, k_start + kt_per);

    __shared__ uint32_t s_w[NW_CTA][16][12];

    const int wcol = lane_id & 15;
    const int whi  = lane_id >> 4;
    const bool valid_w = (wcol < M);
    const half* x_p = x_rot_all + static_cast<size_t>(p) * M * K;
    const half* x_wptr = x_p + static_cast<size_t>(valid_w ? wcol : 0) * K + (k_start << 4);

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(args.trellis[p]);
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_p) * 32;
    const uint32_t* tp = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_p + nt0) * 32 + lane_id;

    wmma_fv8_t wacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_fv8_t wacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint32_t p0 = (k_start < k_end) ? __ldg(tp)      : 0u;
    uint32_t p1 = (k_start < k_end) ? __ldg(tp + 32) : 0u;

    for (int kt = k_start; kt < k_end; ++kt) {
        const wmma_hv_t b_hv = ld_wmma_hv(x_wptr, whi);
        const uint32_t* tp_nxt = tp + kt_stride_u32;
        const uint32_t p0_n = (kt + 1 < k_end) ? __ldg(tp_nxt)      : 0u;
        const uint32_t p1_n = (kt + 1 < k_end) ? __ldg(tp_nxt + 32) : 0u;

        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(p0, lane_id, a0, a1, a2, a3);
        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        wacc0 = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, wacc0);

        dq8_mul1_4bit_reg_mma_a(p1, lane_id, a0, a1, a2, a3);
        mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w[warp_id]);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        wacc1 = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w[warp_id][wcol][0], whi), b_hv, wacc1);

        tp = tp_nxt;
        x_wptr += 16;
        p0 = p0_n; p1 = p1_n;
    }

    if (valid_w) {
        float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * args.total_N
                      + args.n_off[p] + nt0 * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wmma_acc_row(j, whi);
            dst_ks[r]      = wacc0[j];
            dst_ks[16 + r] = wacc1[j];
        }
    }
}
#endif

void launch_exl3_multi_linear_kbit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    int bits,
    cudaStream_t stream
) {
    if (bits == 6) {
        launch_exl3_multi_linear_6bit(x, scratch, spec, M, stream);
        return;
    }
    bool any_mcg = false;
    for (int i = 0; i < spec.count; ++i) {
        if (spec.w[i]->is_mcg()) any_mcg = true;
    }
    if (M > EXL3_MAX_DECODE_M || any_mcg ||
        (bits != 1 && bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 7 && bits != 8 &&
         bits != 15 && bits != 25 && bits != 35 && bits != 45 && bits != 55 && bits != 65 && bits != 75) ||
        spec.count <= 0) {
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
        if ((spec.w[i]->out_features & 127) != 0) {
            for (int j = 0; j < spec.count; ++j) launch_exl3_linear(x, scratch, *spec.w[j], spec.y_f32[j], spec.y_f16[j], M, stream);
            return;
        }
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
        cum_cta    += (args.out_n[i] >> 6);
        cum_blk128 += (args.out_n[i] >> 7);
    }
    args.cta_off[spec.count]    = cum_cta;
    args.blk128_off[spec.count] = cum_blk128;
    args.total_N = cum_n;
    args.fuse_silu_mul_out = (spec.count == 2 && args.out_n[0] == args.out_n[1]) ? spec.fuse_silu_mul_out : nullptr;
    args.fuse_silu_clamp   = spec.fuse_silu_clamp;

    const int total_kt = args.K >> 4;
    const int target_multi_ctas = get_hip_splitk_target_ctas(576, 8);
    int grid_x_mm = cum_cta;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    const bool use_3bit_4tile = (M > 1 && bits == 3);
    const bool use_4bit_2tile = (M > 1 && bits == 4);
    if (use_3bit_4tile) {
        int cum_cta4 = 0;
        for (int i = 0; i < spec.count; ++i) {
            args.cta_off[i] = cum_cta4;
            cum_cta4 += (args.out_n[i] + 255) >> 8;
        }
        args.cta_off[spec.count] = cum_cta4;
        grid_x_mm = cum_cta4;
    } else if (use_4bit_2tile) {
        grid_x_mm = cum_blk128;
    }
#endif
    const size_t x_rot_bytes = static_cast<size_t>(spec.count) * M * args.K * sizeof(half);
    const size_t part1_bytes = static_cast<size_t>(M) * args.total_N * sizeof(float);
    const size_t scratch_budget = (31ULL << 20);
    int k_grid = 1;
    while (grid_x_mm * k_grid < target_multi_ctas && k_grid < 8 && (total_kt / (k_grid * 2)) >= 16 &&
           (x_rot_bytes + static_cast<size_t>(k_grid * 2) * part1_bytes) <= scratch_budget) {
        k_grid *= 2;
    }

    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* x_rot_all = sb.alloc_typed<half>(static_cast<size_t>(spec.count) * M * args.K);
    auto* partials  = sb.alloc_typed<float>(static_cast<size_t>(k_grid) * M * args.total_N);

    const int in_warps = M * (args.K >> 7);
    if (in_warps * spec.count <= 96) {
        wht128_in_multi_f16_kernel<<<dim3(in_warps, spec.count), 32, 0, stream>>>(x, args, x_rot_all, M);
    } else {
        wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, spec.count), 256, 0, stream>>>(x, args, x_rot_all, M);
    }

    dim3 grid_mm(grid_x_mm, k_grid);
    auto launch_kbit = [&]<int KB>() {
        if (M == 1) exl3_multi_splitk_kbit_kernel<KB, true><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, 1, k_grid);
        else        exl3_multi_splitk_kbit_kernel<KB, false><<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
    };
    if (bits == 3) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (use_3bit_4tile) exl3_3bit_4tile_multi_wmma_splitk_kernel<<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
        else
#endif
        launch_kbit.template operator()<3>();
    } else if (bits == 4) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (use_4bit_2tile) exl3_4bit_2tile_multi_wmma_splitk_kernel<<<grid_mm, 128, 0, stream>>>(x_rot_all, args, partials, M, k_grid);
        else
#endif
        launch_kbit.template operator()<4>();
    } else {
        switch (bits) {
            case 1:  launch_kbit.template operator()<1>();  break;
            case 2:  launch_kbit.template operator()<2>();  break;
            case 5:  launch_kbit.template operator()<5>();  break;
            case 7:  launch_kbit.template operator()<7>();  break;
            case 8:  launch_kbit.template operator()<8>();  break;
            case 15: launch_kbit.template operator()<15>(); break;
            case 25: launch_kbit.template operator()<25>(); break;
            case 35: launch_kbit.template operator()<35>(); break;
            case 45: launch_kbit.template operator()<45>(); break;
            case 55: launch_kbit.template operator()<55>(); break;
            case 65: launch_kbit.template operator()<65>(); break;
            case 75: launch_kbit.template operator()<75>(); break;
            default: break;
        }
    }

    const int tot_red = (args.fuse_silu_mul_out != nullptr) ? (M * args.blk128_off[1]) : (M * cum_blk128);
    const int thr_red = (tot_red <= 128) ? 32 : 256;
    const int w_cta   = thr_red >> 5;
    wht128_reduce_multi_svh_kernel<<<(tot_red + w_cta - 1) / w_cta, thr_red, 0, stream>>>(partials, args, M, k_grid);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. High-Bandwidth Fused MoE Decode/Verify (M in [1, 8], 256 experts, top-8, K=4)
//    Target: ~25 us/layer (~650-800 GB/s across all 82 SMs of RTX 3090!)
// ============================================================================

struct MoEExpertWorkItem {
    int32_t expert_id;
    int32_t count;        // 1..16 tokens routed to this expert
    int32_t tok_idx[16];
    int32_t slot_idx[16]; // 0 .. M*8 - 1
    float   weight[16];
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
#if defined(__HIP_PLATFORM_AMD__)
    float acc = dot2_f16_acc(wv.x, xv.x,
                dot2_f16_acc(wv.y, xv.y,
                dot2_f16_acc(wv.z, xv.z,
                dot2_f16_acc(wv.w, xv.w, 0.0f))));
#else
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
#endif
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

// Fused Top-8 + All-18 Input WHT128 Rotation (job 0=sh_gate, 1=sh_up, 2..17=routed gate/up)
// Eliminates separate 1-warp moe_softmax_top8_m1_warp_kernel launch on single-stream M=1 (-40 launches/tok!).
__global__ __launch_bounds__(128)
void moe_top8_and_rotate_all_m1_kernel(
    const float* __restrict__ router_partials, // [2, 257]
    const half* __restrict__ x,                // [2048]
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    const half* __restrict__ sh_gate_suh,      // [2048]
    const half* __restrict__ sh_up_suh,        // [2048]
    int32_t* __restrict__ topk_ids,            // [8]
    float* __restrict__ topk_weights,          // [8]
    float* __restrict__ shared_scale,          // [1]
    half* __restrict__ xrot_all                // [18, 2048]
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0..17
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];

    const bool need_topk = (job >= 2) || (blockIdx.x == 0 && job == 0);
    if (need_topk && warp == 0) {
        float v0 = __ldg(router_partials + 0*32 + lane) + __ldg(router_partials + 257 + 0*32 + lane);
        float v1 = __ldg(router_partials + 1*32 + lane) + __ldg(router_partials + 257 + 1*32 + lane);
        float v2 = __ldg(router_partials + 2*32 + lane) + __ldg(router_partials + 257 + 2*32 + lane);
        float v3 = __ldg(router_partials + 3*32 + lane) + __ldg(router_partials + 257 + 3*32 + lane);
        float v4 = __ldg(router_partials + 4*32 + lane) + __ldg(router_partials + 257 + 4*32 + lane);
        float v5 = __ldg(router_partials + 5*32 + lane) + __ldg(router_partials + 257 + 5*32 + lane);
        float v6 = __ldg(router_partials + 6*32 + lane) + __ldg(router_partials + 257 + 6*32 + lane);
        float v7 = __ldg(router_partials + 7*32 + lane) + __ldg(router_partials + 257 + 7*32 + lane);

        if (blockIdx.x == 0 && job == 0 && lane == 0) {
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
        if (blockIdx.x == 0 && job == 0 && lane < 8) {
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

    const int col = ((chunk * 4 + warp) << 7) + (lane << 2);
    const half* su = nullptr;
    if (job == 0) su = sh_gate_suh;
    else if (job == 1) su = sh_up_suh;
    else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        const int eid = s_topk_ids[e];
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

#if defined(__HIP_PLATFORM_AMD__)
// Fused M=1 Router GEMV + Top-8 epilogue (replaces moe_router_gemv_m1_splitk_kernel +
// the Top-8/Softmax part of moe_top8_and_rotate_all_m1_kernel in ONE launch).
// Grid: 257 CTAs x 256 threads (one CTA per router row incl. shared gate; the two 128-thread
// halves compute the two split-K partials in parallel, preserving the baseline FP32
// accumulation order). The last CTA detects completion via a self-resetting device counter
// and runs the exact Top-8 + softmax + shared-gate sigmoid epilogue.
__device__ unsigned int g_moe_router_m1_done = 0u;

__device__ __forceinline__ float moe_router_ld_acq_f32(const float* p) {
    return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__global__ __launch_bounds__(256)
void moe_router_top8_m1_hip_fused_kernel(
    const half* __restrict__ x,                  // [2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [257] scratch
    int32_t* __restrict__ topk_ids,              // [8]
    float* __restrict__ topk_weights,            // [8]
    float* __restrict__ shared_scale,            // [1]
    int max_k = 8,
    float tail_skip = 0.0f
) {
    const int row  = blockIdx.x; // 0..256
    const int tid  = threadIdx.x; // 0..255 = 2 split-K halves x 128 threads
    const int ks   = tid >> 7;    // 0..1
    const int t    = tid & 127;
    const int col  = ks * 1024 + t * 8;
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const half* w_row = (row < 256)
        ? (router_gate + static_cast<size_t>(row) * ModelConfig::HIDDEN_SIZE)
        : shared_expert_gate;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + col));
    float acc = dot2_f16_acc(wv.x, xv.x,
                dot2_f16_acc(wv.y, xv.y,
                dot2_f16_acc(wv.z, xv.z,
                dot2_f16_acc(wv.w, xv.w, 0.0f))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);

    __shared__ float   s_red[8];
    __shared__ int32_t s_topk_ids[8];
    __shared__ float   s_topk_logits[8];
    __shared__ int     s_is_last;

    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float p0 = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float p1 = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        router_logits[row] = p0 + p1;
        __threadfence();
        const unsigned old = atomicAdd(&g_moe_router_m1_done, 1u);
        s_is_last = (old == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid == 0) __hip_atomic_store(&g_moe_router_m1_done, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    if (warp != 0) return;

    const float v0 = moe_router_ld_acq_f32(router_logits + 0 * 32 + lane);
    const float v1 = moe_router_ld_acq_f32(router_logits + 1 * 32 + lane);
    const float v2 = moe_router_ld_acq_f32(router_logits + 2 * 32 + lane);
    const float v3 = moe_router_ld_acq_f32(router_logits + 3 * 32 + lane);
    const float v4 = moe_router_ld_acq_f32(router_logits + 4 * 32 + lane);
    const float v5 = moe_router_ld_acq_f32(router_logits + 5 * 32 + lane);
    const float v6 = moe_router_ld_acq_f32(router_logits + 6 * 32 + lane);
    const float v7 = moe_router_ld_acq_f32(router_logits + 7 * 32 + lane);

    if (lane == 0) {
        const float sg = moe_router_ld_acq_f32(router_logits + 256);
        shared_scale[0] = 1.0f / (1.0f + __expf(-sg));
    }

    float w0 = v0, w1 = v1, w2 = v2, w3 = v3, w4 = v4, w5 = v5, w6 = v6, w7 = v7;
    auto lane_best = [&](float& mv, int& mi) {
        mv = w0; mi = lane;
        if (w1 > mv) { mv = w1; mi = 32 + lane; }
        if (w2 > mv) { mv = w2; mi = 64 + lane; }
        if (w3 > mv) { mv = w3; mi = 96 + lane; }
        if (w4 > mv) { mv = w4; mi = 128 + lane; }
        if (w5 > mv) { mv = w5; mi = 160 + lane; }
        if (w6 > mv) { mv = w6; mi = 192 + lane; }
        if (w7 > mv) { mv = w7; mi = 224 + lane; }
    };

    float my_v; int my_i;
    lane_best(my_v, my_i);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int   bi = my_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_topk_ids[k]    = bi;
            s_topk_logits[k] = bv;
        }
        if ((bi & 31) == lane) {
            const int blk = bi >> 5;
            if (blk == 0) w0 = -1e30f;
            else if (blk == 1) w1 = -1e30f;
            else if (blk == 2) w2 = -1e30f;
            else if (blk == 3) w3 = -1e30f;
            else if (blk == 4) w4 = -1e30f;
            else if (blk == 5) w5 = -1e30f;
            else if (blk == 6) w6 = -1e30f;
            else              w7 = -1e30f;
            lane_best(my_v, my_i);
        }
    }
    __syncwarp();
    if (lane < 8) {
        const float mx = s_topk_logits[0];
        const float my_e = __expf(s_topk_logits[lane] - mx);
        float w_sum = my_e;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xFFu, w_sum, off, 8);
        float rw = my_e / w_sum;
        int32_t eid = s_topk_ids[lane];
        if (max_k < 8 || tail_skip > 0.0f) {
            const bool keep = (lane < max_k) && (lane < 2 || rw >= tail_skip);
            float kw = keep ? rw : 0.0f;
            float k_sum = kw;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) k_sum += __shfl_xor_sync(0xFFu, k_sum, off, 8);
            if (keep && k_sum > 0.0f) {
                rw = kw / k_sum;
            } else {
                rw = 0.0f;
                eid = -1;
            }
        }
        topk_ids[lane]     = eid;
        topk_weights[lane] = rw;
    }
}
#endif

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
        uint32_t p_lo = __ldg(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t n_lo = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            p_lo     = n_lo;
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

#if defined(__HIP_PLATFORM_AMD__)
// M=1 fused Gate+Up Split-K with inline WHT-128 input rotation.
// Replaces moe_top8_and_rotate_all_m1_kernel's rotation with a per-CTA rotation of its
// 512-element K-slice into 1 KiB of static shared memory; the MMA loop reads the rotated
// x slice from shared memory. Same grid (8,4,18) and split-K work partition as
// moe_gate_up_m1_shared_first_kernel so every floating-point accumulation is identical.
__global__ __launch_bounds__(128)
void moe_gate_up_m1_hip_fused_rot_kernel(
    const int32_t* __restrict__ topk_ids,     // [8]
    const half* __restrict__ x,               // [2048]
    const half* __restrict__ gate_suh,        // [256, 2048]
    const half* __restrict__ up_suh,          // [256, 2048]
    const half* __restrict__ sh_gate_suh,     // [2048]
    const half* __restrict__ sh_up_suh,       // [2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 64]
    const uint16_t* __restrict__ sh_gate_tr,  // [128, 32, 96]
    const uint16_t* __restrict__ sh_up_tr,    // [128, 32, 96]
    float* __restrict__ partials_all          // [18, 4, 512]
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
    const int k_start = ks * KT_PER;
    const int k_end   = k_start + KT_PER;

    int eid = -1;
    const half* su = nullptr;
    if (job == 0) {
        su = sh_gate_suh;
    } else if (job == 1) {
        su = sh_up_suh;
    } else {
        const int e = (job - 2) >> 1;
        const int is_up = job & 1;
        eid = topk_ids[e];
        if (eid < 0) return;
        su = (is_up ? up_suh : gate_suh) + static_cast<size_t>(eid) * K;
    }

    // 1 KiB shared staging for the 4 x 128-element WHT slice (ks*512 .. ks*512+512).
    __shared__ uint32_t s_x_u32[256];
    {
        const int chunk = ks * 4 + warp; // 0..15 (matches moe_top8_and_rotate_all_m1_kernel)
        const int col = (chunk << 7) + (lane << 2);
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + col));
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(su + col));
        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&sv.x));
        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        const int dst = (warp << 6) + (lane << 1);
        s_x_u32[dst]     = *reinterpret_cast<const uint32_t*>(&h0);
        s_x_u32[dst + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    float d0 = 0.0f, d2 = 0.0f;
    if (job < 2) {
        const uint32_t* tr = reinterpret_cast<const uint32_t*>((job == 1) ? sh_up_tr : sh_gate_tr);
        constexpr int TILE_U32 = 48;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
        const uint32_t* x_ptr0 = s_x_u32 + tid_in_g;
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_vara_mma_a(tile_ptr, m6, a0, a1, a2, a3);
            const uint32_t b0 = x_ptr0[0];
            const uint32_t b1 = x_ptr0[4];
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tile_ptr += kt_stride;
            x_ptr0   += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
    } else {
        const int is_up = job & 1;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(
            (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
        constexpr int TILE_U32 = 32;
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        const uint32_t* tp_lane = tile_ptr + lane;
        const uint32_t* x_ptr0 = s_x_u32 + tid_in_g;
        uint32_t p_lo = __ldg(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t n_lo = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            const uint32_t b0 = x_ptr0[0];
            const uint32_t b1 = x_ptr0[4];
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            p_lo = n_lo;
            tp_lane += kt_stride;
            x_ptr0  += 8;
        }
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
    }

    if (tid_in_g == 0) {
        const int n_lo = n_tile * 16 + group_id;
        float* dst = partials_all + (static_cast<size_t>(job) * K_GRID + ks) * N;
        dst[n_lo]     = d0;
        dst[n_lo + 8] = d2;
    }
}
#endif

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
    if (e_slot > 0 && topk_ids[e_slot - 1] < 0) return;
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
    if (e_slot > 0 && topk_ids[e_slot - 1] < 0) return;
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
        uint32_t cur_w = __ldg(tp_lane);
        for (int kt = k_start; kt < k_end; ++kt) {
            const uint32_t nxt_w = (kt + 1 < k_end) ? __ldg(tp_lane + kt_stride) : 0u;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            const uint32_t b0 = __ldg(x_ptr0);
            const uint32_t b1 = __ldg(x_ptr0 + 4);
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            cur_w    = nxt_w;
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

    __shared__ float s_exp[9][128];
    const int32_t eid = (e_slot == 0) ? 0 : topk_ids[e_slot - 1];
    if (e_slot > 0 && eid < 0) {
        *reinterpret_cast<float4*>(&s_exp[e_slot][col4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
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
            : (down_svh + static_cast<size_t>(eid) * N + out_col);
        const float w = (e_slot == 0) ? shared_scale[0] : topk_weights[e_slot - 1];

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sv_ptr));
        half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0)  * w;
        v1 *= __high2float(s0) * w;
        v2 *= __low2float(s1)  * w;
        v3 *= __high2float(s1) * w;

        *reinterpret_cast<float4*>(&s_exp[e_slot][col4]) = make_float4(v0, v1, v2, v3);
    }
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
template <int M_CAP>
__global__ __launch_bounds__(128)
void moe_router_gemv_batch_splitk_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_partials,         // [2, M, 257]
    int M_act = M_CAP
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

    __shared__ float s_red[4][M_CAP];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = 0; m < M_act; ++m) {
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

    if (tid < M_act) {
        router_partials[(ks * M_act + tid) * 257 + row] =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
}

template <int M_CAP>
__global__ __launch_bounds__(256)
void moe_top8_build_worklist_fused_kernel(
    const float* __restrict__ router_partials, // [2, M, 257]
    int32_t* __restrict__ topk_ids,            // [M, 8]
    float* __restrict__ topk_weights,          // [M, 8]
    float* __restrict__ shared_scale,          // [M]
    MoEExpertWorkItem* __restrict__ items,     // [M * 8]
    int32_t* __restrict__ num_items,           // [1]
    int M_act = M_CAP,
    unsigned long long* __restrict__ d_fanout_sum = nullptr, // optional [17] unique-expert sum per M
    unsigned long long* __restrict__ d_fanout_cnt = nullptr, // optional [17] call count per M
    int max_k = 8,
    float tail_skip = 0.0f
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t  s_topk_id[128];
    __shared__ float    s_topk_logits[128];
    __shared__ float    s_topk_w[128];
    __shared__ uint64_t s_mask_lo[256];
    __shared__ uint64_t s_mask_hi[256];
    __shared__ uint32_t s_warp_cnt[8];

    s_mask_lo[tid] = 0ULL;
    s_mask_hi[tid] = 0ULL;

    // Phase 1: Parallel warp-per-token exact Top-8 in pure registers (handles M <= 16!)
    for (int m = warp; m < M_act; m += 8) {
        const float* p0 = router_partials + static_cast<size_t>(m) * 257;
        const float* p1 = router_partials + static_cast<size_t>(M_act + m) * 257;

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
            float rw = my_e / w_sum;
            int32_t eid = s_topk_id[slot];
            if (max_k < 8 || tail_skip > 0.0f) {
                const bool keep = (lane < max_k) && (lane < 2 || rw >= tail_skip);
                float kw = keep ? rw : 0.0f;
                float k_sum = kw;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) k_sum += __shfl_xor_sync(0xFFu, k_sum, off, 8);
                if (keep && k_sum > 0.0f) {
                    rw = kw / k_sum;
                } else {
                    rw = 0.0f;
                    eid = -1;
                }
            }
            s_topk_id[slot]    = eid;
            topk_ids[slot]     = eid;
            topk_weights[slot] = rw;
            s_topk_w[slot]     = rw;
        }
    }
    __syncthreads();

    // Phase 2: 100% Parallel 256-thread Smem-Ballot Worklist (handles up to 128 slots = M=16!)
    const int total_slots = M_act * 8;
    if (tid < total_slots) {
        const int eid = s_topk_id[tid];
        if (eid >= 0) {
            if (tid < 64) {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_lo[eid]), 1ULL << tid);
            } else {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_hi[eid]), 1ULL << (tid - 64));
            }
        }
    }
    __syncthreads();

    uint64_t mask_lo = s_mask_lo[tid];
    uint64_t mask_hi = s_mask_hi[tid];
    const bool active = ((mask_lo | mask_hi) != 0ULL);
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
        while (mask_lo != 0ULL) {
            const int s = __ffsll(static_cast<long long>(mask_lo)) - 1;
            mask_lo &= (mask_lo - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_topk_w[s];
            ++cnt;
        }
        while (mask_hi != 0ULL) {
            const int s = 64 + (__ffsll(static_cast<long long>(mask_hi)) - 1);
            mask_hi &= (mask_hi - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_topk_w[s];
            ++cnt;
        }
        it.count = cnt;
    }
    if (tid == 0) {
        const uint32_t tot_uniq =
            s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3] +
            s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7];
        *num_items = static_cast<int32_t>(tot_uniq);
        if (d_fanout_sum != nullptr && d_fanout_cnt != nullptr &&
            M_act >= 0 && M_act <= MoeVerifyFanoutStats::MAX_M) {
            atomicAdd(d_fanout_sum + M_act, static_cast<unsigned long long>(tot_uniq));
            atomicAdd(d_fanout_cnt + M_act, 1ULL);
        }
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

// Slot-indexed uniform Routed (+ optional Shared) Input WHT-128 Rotation
// Grid: x = 4 (512-col chunks), y = (max_slots + (sh_gate_suh ? M : 0)) * 2
__global__ __launch_bounds__(128)
void moe_rotate_routed_verify_kernel(
    const half* __restrict__ x,              // [M, 2048]
    const int32_t* __restrict__ topk_ids,    // [M * 8]
    const half* __restrict__ gate_suh,       // [256, 2048]
    const half* __restrict__ up_suh,         // [256, 2048]
    half* __restrict__ xrot_routed,          // [2, M * 8, 2048] (393 KiB @ M=6!)
    int max_slots,
    const half* __restrict__ sh_gate_suh = nullptr,
    const half* __restrict__ sh_up_suh   = nullptr,
    half* __restrict__ xrot_shared       = nullptr
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    const int chunk = blockIdx.x; // 0..3 (512 cols)
    const int job   = blockIdx.y; // 0 .. (max_slots + M_sh) * 2 - 1
    const int slot  = job >> 1;
    const int is_up = job & 1;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int col   = ((chunk * 4 + warp) << 7) + (lane << 2);

    const bool is_shared = (slot >= max_slots);
    if (!is_shared && topk_ids[slot] < 0) return;
    const int tok = is_shared ? (slot - max_slots) : (slot >> 3);
    const half* su = is_shared
        ? (is_up ? sh_up_suh : sh_gate_suh)
        : ((is_up ? up_suh : gate_suh) + static_cast<size_t>(topk_ids[slot]) * K);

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
    if (is_shared) {
        const int M_sh = (gridDim.y >> 1) - max_slots;
        *reinterpret_cast<uint2*>(xrot_shared + (static_cast<size_t>(is_up) * M_sh + tok) * K + col) = ov;
    } else {
        *reinterpret_cast<uint2*>(xrot_routed + (static_cast<size_t>(is_up) * max_slots + slot) * K + col) = ov;
    }
}

// Routed Gate+Up (+ optional 6-BPW Shared-First at blockIdx.z < 2) for M=1..8 (BITS in {1,2,3,4,5,6,8})
// Grid: x = 8 (n_blk), y = K_GRID, z = max_items * 2 (+ 2 when sh_gate_trellis != nullptr)
template <int K_GRID, bool X_PREFETCH = false, int BITS = 4>
__global__ __launch_bounds__(128)
void moe_gate_up_verify_routed_4bit_kernel(
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const half* __restrict__ xrot_routed,     // [2, max_slots, 2048]
    const uint16_t* __restrict__ gate_trellis,// [256, 128, 32, 16 * BITS]
    const uint16_t* __restrict__ up_trellis,  // [256, 128, 32, 16 * BITS]
    float* __restrict__ partials_routed,      // [2, max_slots, K_GRID, 512]
    int max_slots,
    const uint16_t* __restrict__ sh_gate_trellis = nullptr,
    const uint16_t* __restrict__ sh_up_trellis   = nullptr,
    const half* __restrict__ xrot_shared         = nullptr,
    float* __restrict__ partials_shared          = nullptr,
    int M_sh                                     = 0,
    size_t gate_trellis_stride                   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride                     = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                                  = false
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int N = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int TOTAL_KT = K >> 4;                 // 128
    constexpr int N_TILES = N >> 4;                  // 32
    constexpr int KT_PER = TOTAL_KT / K_GRID;

    const int n_blk = blockIdx.x; // 0..7
    const int ks    = blockIdx.y; // 0..K_GRID-1
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_tile = n_blk * 4 + warp;

    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_start = ks * KT_PER;

    const bool has_shared = (sh_gate_trellis != nullptr);
    if (has_shared && blockIdx.z < 2) {
        // 6-bpw Shared Expert Gate (z=0) / Up (z=1) launched FIRST for 100% GPU overlap with Routed!
        const int is_up = blockIdx.z;
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(is_up ? sh_up_trellis : sh_gate_trellis);
        const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[4][2][16][12];
#endif
            const int wcol = lane & 15;
            const int whi  = lane >> 4;
            const bool valid_w = (wcol < M_sh);
            const half* x_wptr = valid_w
                ? (xrot_shared + (static_cast<size_t>(is_up) * M_sh + wcol) * K + (k_start << 4))
                : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};
            uint32_t p_lo = __ldg(tile_ptr + lane);
            uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t* nxt_ptr = tile_ptr + kt_stride;
                uint32_t n_lo = 0u, n_hi = 0u;
                if (i + 1 < KT_PER) {
                    n_lo = __ldg(nxt_ptr + lane);
                    if (lane < 16) n_hi = __ldg(nxt_ptr + 32 + lane);
                }
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr = nxt_ptr;
                x_wptr  += 16;
                p_lo = n_lo; p_hi = n_hi;
            }
            if (valid_w) {
                float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + wcol) * K_GRID + ks) * N + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
#else
        const bool valid_b = (group_id < M_sh);
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
            xrot_shared + (static_cast<size_t>(is_up) * M_sh + (valid_b ? group_id : 0)) * K + (k_start << 4) + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        for (int i = 0; i < KT_PER; ++i) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo = 0u, n_hi = 0u;
            if (i + 1 < KT_PER) {
                n_lo = __ldg(nxt_ptr + lane);
                if (lane < 16) n_hi = __ldg(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr = nxt_ptr;
            x_ptr0  += 8;
            p_lo = n_lo; p_hi = n_hi;
        }
        const int m0 = tid_in_g * 2, m1 = m0 + 1;
        const int n_lo = n_tile * 16 + group_id;
        if (m0 < M_sh) {
            float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + m0) * K_GRID + ks) * N;
            dst[n_lo] = d0; dst[n_lo + 8] = d2;
        }
        if (m1 < M_sh) {
            float* dst = partials_shared + ((static_cast<size_t>(is_up) * M_sh + m1) * K_GRID + ks) * N;
            dst[n_lo] = d1; dst[n_lo + 8] = d3;
        }
        return;
#endif
    }

    const int job = has_shared ? (blockIdx.z - 2) : blockIdx.z;
    const int idx = job >> 1;
    if (idx >= *num_items) return;
    const int is_up = job & 1;

    const MoEExpertWorkItem& item = items[idx];
    const int C = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        xrot_routed + (static_cast<size_t>(is_up) * max_slots + x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        (is_up ? up_trellis : gate_trellis) + static_cast<size_t>(eid) * (is_up ? up_trellis_stride : gate_trellis_stride));
    const size_t kt_stride = static_cast<size_t>(N_TILES) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES + n_tile) * TILE_U32;
    const uint32_t* tp_lane = tile_ptr + lane;
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

#if defined(__HIP_PLATFORM_AMD__)
    const size_t up_off_hip = static_cast<size_t>(is_up) * max_slots;
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        uint32_t xb0 = 0u, xb1 = 0u;
        if constexpr (X_PREFETCH) {
            xb0 = __ldg(x_ptr0);
            xb1 = __ldg(x_ptr0 + 4);
        }
        uint32_t p_lo = 0u;
        if (BITS == 4 && !is_mcg) p_lo = __ldg(tp_lane);
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t p_next = 0u;
            if (BITS == 4 && !is_mcg) {
                p_next = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
            uint32_t b0, b1;
            if constexpr (X_PREFETCH) {
                b0 = xb0; b1 = xb1;
                if (i + 1 < KT_PER) {
                    xb0 = __ldg(x_ptr0 + 8);
                    xb1 = __ldg(x_ptr0 + 12);
                }
            } else {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            x_ptr0   += 8;
            p_lo      = p_next;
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
    if (C == 2) {
        const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(
            xrot_routed + (up_off_hip + item.slot_idx[0]) * K + (k_start << 4) + k_off0);
        const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(
            xrot_routed + (up_off_hip + item.slot_idx[1]) * K + (k_start << 4) + k_off0);
        float d0_0 = 0.0f, d2_0 = 0.0f, d0_1 = 0.0f, d2_1 = 0.0f;
        uint32_t p_lo = 0u;
        if (BITS == 4 && !is_mcg) p_lo = __ldg(tp_lane);
        uint32_t xb00 = 0u, xb01 = 0u, xb10 = 0u, xb11 = 0u;
        if constexpr (X_PREFETCH) {
            xb00 = __ldg(xp0); xb01 = __ldg(xp0 + 4);
            xb10 = __ldg(xp1); xb11 = __ldg(xp1 + 4);
        }
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t p_next = 0u;
            if (BITS == 4 && !is_mcg) {
                p_next = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
            uint32_t b00, b01, b10, b11;
            if constexpr (X_PREFETCH) {
                b00 = xb00; b01 = xb01;
                b10 = xb10; b11 = xb11;
                if (i + 1 < KT_PER) {
                    xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                    xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                }
            } else {
                b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
            }
            d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
            d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
            d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
            d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            xp0 += 8; xp1 += 8;
            p_lo = p_next;
        }
        d0_0 += __shfl_xor(d0_0, 1, 32); d0_0 += __shfl_xor(d0_0, 2, 32);
        d2_0 += __shfl_xor(d2_0, 1, 32); d2_0 += __shfl_xor(d2_0, 2, 32);
        d0_1 += __shfl_xor(d0_1, 1, 32); d0_1 += __shfl_xor(d0_1, 2, 32);
        d2_1 += __shfl_xor(d2_1, 1, 32); d2_1 += __shfl_xor(d2_1, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst0 = partials_routed + ((up_off_hip + item.slot_idx[0]) * K_GRID + ks) * N;
            float* dst1 = partials_routed + ((up_off_hip + item.slot_idx[1]) * K_GRID + ks) * N;
            dst0[n_lo] = d0_0; dst0[n_lo + 8] = d2_0;
            dst1[n_lo] = d0_1; dst1[n_lo + 8] = d2_1;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][4][16][12];
#endif
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (xrot_routed + (up_off_hip + w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        uint32_t p_lo = 0u;
        if (BITS == 4 && !is_mcg) p_lo = __ldg(tp_lane);
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t p_next = 0u;
            if (BITS == 4 && !is_mcg) {
                p_next = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(p_lo, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
#if defined(NEFON_HIP_WMMA_GFX11)
            const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
            const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            x_wptr   += 16;
            p_lo      = p_next;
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
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS == 4) {
            if (!is_mcg) {
                dq8_mul1_4bit_reg_mma_a(__ldg(tp_lane), lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
        } else {
            dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane  += kt_stride;
        tile_ptr += kt_stride;
        x_ptr0   += 8;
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

// High-occupancy uniform 1-warp/CTA SwiGLU + WHT128(down_suh) for M=2..8 routed (+ optional shared) experts!
// Grid: x = 4 (128-col WHT blocks), y = max_slots (+ M_sh when partials_shared != nullptr)
template <int K_GRID>
__global__ __launch_bounds__(32)
void moe_reduce_swiglu_verify_routed_kernel(
    const int32_t* __restrict__ topk_ids,      // [max_slots]
    const float* __restrict__ partials_routed, // [2, max_slots, K_GRID, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ interm_routed,          // [max_slots, 512]
    int max_slots,
    const float* __restrict__ partials_shared = nullptr, // [2, M_sh, K_GRID, 512]
    const half* __restrict__ sh_gate_svh      = nullptr,
    const half* __restrict__ sh_up_svh        = nullptr,
    const half* __restrict__ sh_down_suh      = nullptr,
    half* __restrict__ sh_interm_rot          = nullptr  // [M_sh, 512]
) {
    constexpr int N = ModelConfig::MOE_INTERMEDIATE;
    const int nb   = blockIdx.x; // 0..3
    const int slot = blockIdx.y; // 0..max_slots+M_sh-1
    const int lane = threadIdx.x;
    const int col  = (nb << 7) + (lane << 2);

    const bool is_shared = (slot >= max_slots);
    if (!is_shared && topk_ids[slot] < 0) return;
    const float* pg;
    const float* pu;
    if (is_shared) {
        const int m = slot - max_slots;
        const int M_sh = gridDim.y - max_slots;
        pg = partials_shared + static_cast<size_t>(m) * K_GRID * N + col;
        pu = partials_shared + static_cast<size_t>(M_sh + m) * K_GRID * N + col;
    } else {
        pg = partials_routed + static_cast<size_t>(slot) * K_GRID * N + col;
        pu = partials_routed + static_cast<size_t>(max_slots + slot) * K_GRID * N + col;
    }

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

    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_gate_svh + col) : (gate_svh + static_cast<size_t>(topk_ids[slot]) * N + col)));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_up_svh   + col) : (up_svh   + static_cast<size_t>(topk_ids[slot]) * N + col)));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(
        is_shared ? (sh_down_suh + col) : (down_suh + static_cast<size_t>(topk_ids[slot]) * N + col)));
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
    if (is_shared) {
        *reinterpret_cast<uint2*>(sh_interm_rot + static_cast<size_t>(slot - max_slots) * N + col) = ov;
    } else {
        *reinterpret_cast<uint2*>(interm_routed + static_cast<size_t>(slot) * N + col) = ov;
    }
}

// Routed Down (+ optional 6-BPW Shared-First at blockIdx.z == 0) for M=1..8 (BITS in {1,2,3,4,5,6,8})
// Grid: x = 32 (n_blk), y = K_GRID, z = max_items (+ 1 when sh_down_trellis != nullptr)
template <int K_GRID, bool X_PREFETCH = false, int BITS = 4>
__global__ __launch_bounds__(128)
void moe_down_verify_routed_4bit_splitk_kernel(
    const half* __restrict__ interm_routed,   // [M * 8, 512]
    const MoEExpertWorkItem* __restrict__ items,
    const int32_t* __restrict__ num_items,
    const uint16_t* __restrict__ down_trellis,// [256, 32, 128, 16 * BITS]
    float* __restrict__ down_partials,        // [M * 8, K_GRID, 2048]
    const half* __restrict__ sh_interm_rot      = nullptr, // [M_sh, 512]
    const uint16_t* __restrict__ sh_down_trellis = nullptr,
    float* __restrict__ sh_down_partials        = nullptr, // [M_sh, K_GRID, 2048]
    int M_sh                                    = 0,
    size_t down_trellis_stride                  = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                                 = false
) {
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

    const bool has_shared = (sh_down_trellis != nullptr);
    if (has_shared && blockIdx.z == 0) {
        constexpr int TILE_U32 = 48;
        const uint32_t* tr = reinterpret_cast<const uint32_t*>(sh_down_trellis);
        const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
        const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
        Dq6LaneMeta m6(lane);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[4][2][16][12];
#endif
            const int wcol = lane & 15;
            const int whi  = lane >> 4;
            const bool valid_w = (wcol < M_sh);
            const half* x_wptr = valid_w
                ? (sh_interm_rot + static_cast<size_t>(wcol) * K + (k_start << 4))
                : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wmma_hv_t zero_hv = {};
            uint32_t p_lo = __ldg(tile_ptr + lane);
            uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
            for (int i = 0; i < KT_PER; ++i) {
                const uint32_t* nxt_ptr = tile_ptr + kt_stride;
                uint32_t n_lo = 0u, n_hi = 0u;
                if (i + 1 < KT_PER) {
                    n_lo = __ldg(nxt_ptr + lane);
                    if (lane < 16) n_hi = __ldg(nxt_ptr + 32 + lane);
                }
                uint32_t a0, a1, a2, a3;
                dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
                const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
                const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
                const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
                tile_ptr = nxt_ptr;
                x_wptr  += 16;
                p_lo = n_lo; p_hi = n_hi;
            }
            if (valid_w) {
                float* dst = sh_down_partials + (static_cast<size_t>(wcol) * K_GRID + ks) * N + n_tile * 16;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[wmma_acc_row(j, whi)] = wacc[j];
            }
            return;
        }
#else
        const bool valid_b = (group_id < M_sh);
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
            sh_interm_rot + static_cast<size_t>(valid_b ? group_id : 0) * K + (k_start << 4) + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t p_lo = __ldg(tile_ptr + lane);
        uint32_t p_hi = (lane < 16) ? __ldg(tile_ptr + 32 + lane) : 0u;
        for (int i = 0; i < KT_PER; ++i) {
            const uint32_t* nxt_ptr = tile_ptr + kt_stride;
            uint32_t n_lo = 0u, n_hi = 0u;
            if (i + 1 < KT_PER) {
                n_lo = __ldg(nxt_ptr + lane);
                if (lane < 16) n_hi = __ldg(nxt_ptr + 32 + lane);
            }
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_reg_mma_a(p_lo, p_hi, m6, a0, a1, a2, a3);
            uint32_t b0 = valid_b ? __ldg(x_ptr0) : 0u;
            uint32_t b1 = valid_b ? __ldg(x_ptr0 + 4) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr = nxt_ptr;
            x_ptr0  += 8;
            p_lo = n_lo; p_hi = n_hi;
        }
        const int m0 = tid_in_g * 2, m1 = m0 + 1;
        const int n_lo = n_tile * 16 + group_id;
        if (m0 < M_sh) {
            float* dst = sh_down_partials + (static_cast<size_t>(m0) * K_GRID + ks) * N;
            dst[n_lo] = d0; dst[n_lo + 8] = d2;
        }
        if (m1 < M_sh) {
            float* dst = sh_down_partials + (static_cast<size_t>(m1) * K_GRID + ks) * N;
            dst[n_lo] = d1; dst[n_lo + 8] = d3;
        }
        return;
#endif
    }

    const int idx = has_shared ? (blockIdx.z - 1) : blockIdx.z;
    if (idx >= *num_items) return;

    const MoEExpertWorkItem& item = items[idx];
    const int C   = item.count;
    const int eid = item.expert_id;
    const bool valid_b = (group_id < C);
    const int x_slot = valid_b ? item.slot_idx[group_id] : item.slot_idx[0];
    const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(
        interm_routed + static_cast<size_t>(x_slot) * K + (k_start << 4) + k_off0);

    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(eid) * down_trellis_stride);
    const size_t kt_stride = static_cast<size_t>(N_TILES_TOTAL) * TILE_U32;
    const uint32_t* tile_ptr = tr + (static_cast<size_t>(k_start) * N_TILES_TOTAL + n_tile) * TILE_U32;
    const uint32_t* tp_lane = tile_ptr + lane;
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

#if defined(__HIP_PLATFORM_AMD__)
    if (C == 1) {
        float d0 = 0.0f, d2 = 0.0f;
        uint32_t cur_w = 0u;
        if (BITS == 4 && !is_mcg) cur_w = __ldg(tp_lane);
        uint32_t xb0 = 0u, xb1 = 0u;
        if constexpr (X_PREFETCH) {
            xb0 = __ldg(x_ptr0);
            xb1 = __ldg(x_ptr0 + 4);
        }
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t next_w = 0u;
            if (BITS == 4 && !is_mcg) {
                next_w = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
            uint32_t b0, b1;
            if constexpr (X_PREFETCH) {
                b0 = xb0; b1 = xb1;
                if (i + 1 < KT_PER) {
                    xb0 = __ldg(x_ptr0 + 8);
                    xb1 = __ldg(x_ptr0 + 12);
                }
            } else {
                b0 = __ldg(x_ptr0);
                b1 = __ldg(x_ptr0 + 4);
            }
            d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
            d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            x_ptr0   += 8;
            cur_w     = next_w;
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
    if (C == 2) {
        const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(
            interm_routed + static_cast<size_t>(item.slot_idx[0]) * K + (k_start << 4) + k_off0);
        const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(
            interm_routed + static_cast<size_t>(item.slot_idx[1]) * K + (k_start << 4) + k_off0);
        float d0_0 = 0.0f, d2_0 = 0.0f, d0_1 = 0.0f, d2_1 = 0.0f;
        uint32_t cur_w = 0u;
        if (BITS == 4 && !is_mcg) cur_w = __ldg(tp_lane);
        uint32_t xb00 = 0u, xb01 = 0u, xb10 = 0u, xb11 = 0u;
        if constexpr (X_PREFETCH) {
            xb00 = __ldg(xp0); xb01 = __ldg(xp0 + 4);
            xb10 = __ldg(xp1); xb11 = __ldg(xp1 + 4);
        }
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t next_w = 0u;
            if (BITS == 4 && !is_mcg) {
                next_w = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
            uint32_t b00, b01, b10, b11;
            if constexpr (X_PREFETCH) {
                b00 = xb00; b01 = xb01;
                b10 = xb10; b11 = xb11;
                if (i + 1 < KT_PER) {
                    xb00 = __ldg(xp0 + 8); xb01 = __ldg(xp0 + 12);
                    xb10 = __ldg(xp1 + 8); xb11 = __ldg(xp1 + 12);
                }
            } else {
                b00 = __ldg(xp0); b01 = __ldg(xp0 + 4);
                b10 = __ldg(xp1); b11 = __ldg(xp1 + 4);
            }
            d0_0 = dot2_f16_acc(a0, b00, dot2_f16_acc(a2, b01, d0_0));
            d2_0 = dot2_f16_acc(a1, b00, dot2_f16_acc(a3, b01, d2_0));
            d0_1 = dot2_f16_acc(a0, b10, dot2_f16_acc(a2, b11, d0_1));
            d2_1 = dot2_f16_acc(a1, b10, dot2_f16_acc(a3, b11, d2_1));
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            xp0 += 8; xp1 += 8;
            cur_w = next_w;
        }
        d0_0 += __shfl_xor(d0_0, 1, 32); d0_0 += __shfl_xor(d0_0, 2, 32);
        d2_0 += __shfl_xor(d2_0, 1, 32); d2_0 += __shfl_xor(d2_0, 2, 32);
        d0_1 += __shfl_xor(d0_1, 1, 32); d0_1 += __shfl_xor(d0_1, 2, 32);
        d2_1 += __shfl_xor(d2_1, 1, 32); d2_1 += __shfl_xor(d2_1, 2, 32);
        if (tid_in_g == 0) {
            const int n_lo = n_tile * 16 + group_id;
            float* dst0 = down_partials + (static_cast<size_t>(item.slot_idx[0]) * K_GRID + ks) * N;
            float* dst1 = down_partials + (static_cast<size_t>(item.slot_idx[1]) * K_GRID + ks) * N;
            dst0[n_lo] = d0_0; dst0[n_lo + 8] = d2_0;
            dst1[n_lo] = d0_1; dst1[n_lo + 8] = d2_1;
        }
        return;
    }
#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
    {
#if defined(NEFON_HIP_WMMA_GFX11)
        __shared__ uint32_t s_w[4][4][16][12];
#endif
        const int wcol = lane & 15;
        const int whi  = lane >> 4;
        const bool valid_w = (wcol < C);
        const int w_slot = valid_w ? item.slot_idx[wcol] : item.slot_idx[0];
        const half* x_wptr = valid_w
            ? (interm_routed + static_cast<size_t>(w_slot) * K + (k_start << 4))
            : nullptr;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        uint32_t cur_w = 0u;
        if (BITS == 4 && !is_mcg) cur_w = __ldg(tp_lane);
        for (int i = 0; i < KT_PER; ++i) {
            uint32_t a0, a1, a2, a3;
            uint32_t next_w = 0u;
            if (BITS == 4 && !is_mcg) {
                next_w = (i + 1 < KT_PER) ? __ldg(tp_lane + kt_stride) : 0u;
                dq8_mul1_4bit_reg_mma_a(cur_w, lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
#if defined(NEFON_HIP_WMMA_GFX11)
            const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, s_w[warp][i & 1]);
#else
            const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            tp_lane  += kt_stride;
            tile_ptr += kt_stride;
            x_wptr   += 16;
            cur_w     = next_w;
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
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS == 4) {
            if (!is_mcg) {
                dq8_mul1_4bit_reg_mma_a(__ldg(tp_lane), lane, a0, a1, a2, a3);
            } else {
                dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            }
        } else {
            dq8_exl3_bits_mma_a_cb<BITS>(tile_ptr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (valid_b) {
            b0 = __ldg(x_ptr0);
            b1 = __ldg(x_ptr0 + 4);
        }
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        tp_lane  += kt_stride;
        tile_ptr += kt_stride;
        x_ptr0   += 8;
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
// Block: 256 threads (8 warps routed + pre-reduced shared_out_f32) OR 288 threads (9 warps when sh_down_partials != nullptr)
template <int K_GRID>
__global__ __launch_bounds__(288)
void moe_down_verify_routed_plus_shared_sum_kernel(
    const float* __restrict__ down_partials, // [M * 8, K_GRID, 2048]
    const float* __restrict__ shared_out_f32,// [M, 2048] or nullptr when sh_down_partials != nullptr
    const int32_t* __restrict__ topk_ids,    // [M, 8]
    const float* __restrict__ topk_weights,  // [M, 8]
    const float* __restrict__ shared_scale,  // [M]
    const half* __restrict__ down_svh,       // [256, 2048]
    float* __restrict__ out_f32,             // [M, 2048]
    const float* __restrict__ sh_down_partials = nullptr, // [M, K_GRID, 2048]
    const half* __restrict__ sh_down_svh       = nullptr  // [2048]
) {
    constexpr int N = ModelConfig::HIDDEN_SIZE;
    const int n_block = blockIdx.x; // 0..15
    const int m       = blockIdx.y; // 0..M-1
    const int e       = threadIdx.x >> 5; // 0..7 (or 8 for unified shared)
    const int lane    = threadIdx.x & 31;
    const int col4    = lane << 2;
    const int out_col = n_block * 128 + col4;

    __shared__ float s_exp[9][128];

    if (e < 8) {
        const int slot = m * 8 + e;
        const int32_t eid = topk_ids[slot];
        if (eid < 0) {
            *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            float4 f0 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 0) * N + out_col);
            float v0 = f0.x, v1 = f0.y, v2 = f0.z, v3 = f0.w;
            if constexpr (K_GRID == 2) {
                float4 f1 = *reinterpret_cast<const float4*>(down_partials + (static_cast<size_t>(slot) * K_GRID + 1) * N + out_col);
                v0 += f1.x; v1 += f1.y; v2 += f1.z; v3 += f1.w;
            }
            wht128_warp_f32(v0, v1, v2, v3, lane);

            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(
                down_svh + static_cast<size_t>(eid) * N + out_col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float w = topk_weights[slot];
            v0 *= __low2float(s0)  * w;
            v1 *= __high2float(s0) * w;
            v2 *= __low2float(s1)  * w;
            v3 *= __high2float(s1) * w;
            *reinterpret_cast<float4*>(&s_exp[e][col4]) = make_float4(v0, v1, v2, v3);
        }
    } else if (sh_down_partials != nullptr) {
        float4 f0 = *reinterpret_cast<const float4*>(sh_down_partials + (static_cast<size_t>(m) * K_GRID + 0) * N + out_col);
        float v0 = f0.x, v1 = f0.y, v2 = f0.z, v3 = f0.w;
        if constexpr (K_GRID == 2) {
            float4 f1 = *reinterpret_cast<const float4*>(sh_down_partials + (static_cast<size_t>(m) * K_GRID + 1) * N + out_col);
            v0 += f1.x; v1 += f1.y; v2 += f1.z; v3 += f1.w;
        }
        wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sh_down_svh + out_col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sc = shared_scale[m];
        v0 *= __low2float(s0)  * sc;
        v1 *= __high2float(s0) * sc;
        v2 *= __low2float(s1)  * sc;
        v3 *= __high2float(s1) * sc;
        *reinterpret_cast<float4*>(&s_exp[8][col4]) = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (e == 0) {
        float t0, t1, t2, t3;
        if (sh_down_partials != nullptr) {
            float4 sh = *reinterpret_cast<const float4*>(&s_exp[8][col4]);
            t0 = sh.x; t1 = sh.y; t2 = sh.z; t3 = sh.w;
        } else {
            const float sc = shared_scale[m];
            float4 sh = *reinterpret_cast<const float4*>(shared_out_f32 + static_cast<size_t>(m) * N + out_col);
            t0 = sh.x * sc; t1 = sh.y * sc; t2 = sh.z * sc; t3 = sh.w * sc;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 ef = *reinterpret_cast<const float4*>(&s_exp[i][col4]);
            t0 += ef.x; t1 += ef.y; t2 += ef.z; t3 += ef.w;
        }
        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * N + out_col) = make_float4(t0, t1, t2, t3);
    }
}

__global__ __launch_bounds__(32)
void moe_shared_swiglu_rot_from_f32_kernel(
    const float* __restrict__ gate_f32, // [M, 512]
    const float* __restrict__ up_f32,   // [M, 512]
    const half* __restrict__ down_suh,  // [512]
    half* __restrict__ sh_interm_rot,   // [M, 512]
    int M
) {
    const int blk  = blockIdx.x; // 0..3 (512 / 128)
    const int m    = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int lane = threadIdx.x;
    const int c4   = blk * 128 + (lane << 2);
    const size_t off = static_cast<size_t>(m) * ModelConfig::SHARED_INTERMEDIATE + c4;
    const float4 gf = *reinterpret_cast<const float4*>(gate_f32 + off);
    const float4 uf = *reinterpret_cast<const float4*>(up_f32 + off);
    const uint2 du  = __ldg(reinterpret_cast<const uint2*>(down_suh + c4));
    const half2 d0  = *reinterpret_cast<const half2*>(&du.x);
    const half2 d1  = *reinterpret_cast<const half2*>(&du.y);
    auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
    float v0 = silu(gf.x) * uf.x * __low2float(d0);
    float v1 = silu(gf.y) * uf.y * __high2float(d0);
    float v2 = silu(gf.z) * uf.z * __low2float(d1);
    float v3 = silu(gf.w) * uf.w * __high2float(d1);
    wht128_warp_f32(v0, v1, v2, v3, lane);
    uint2 ov;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(sh_interm_rot + off) = ov;
}

static void launch_moe_shared_gate_up_swiglu_6bit(
    const half* x,
    const MoEWeights& moe,
    half* sh_interm_rot,
    void* sh_lin_scratch,
    int M,
    cudaStream_t stream
) {
    if (moe.shared_gate.bits != 6 || moe.shared_up.bits != 6 ||
        moe.shared_gate.is_mcg() || moe.shared_up.is_mcg()) {
        ScratchBumpAllocator sb(sh_lin_scratch, 32ULL << 20);
        auto* sh_gate_f32 = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_up_f32   = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        void* rest        = sb.alloc(24ULL << 20);
        launch_exl3_linear(x, rest, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear(x, rest, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
        moe_shared_swiglu_rot_from_f32_kernel<<<dim3(ModelConfig::SHARED_INTERMEDIATE / 128, M), 32, 0, stream>>>(
            sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_interm_rot, M);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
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

static inline bool moe_verify_xpf_enabled() {
    if (const char* s = std::getenv("NEFON_HIP_MOE_VERIFY_XPF")) {
        return std::atoi(s) != 0;
    }
#if defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    return false;
#endif
}

template <int K_GRID>
static inline void launch_moe_gate_up_verify_4bit(
    dim3 grid,
    cudaStream_t stream,
    const MoEExpertWorkItem* items,
    const int32_t* num_items,
    const half* xrot_routed,
    const uint16_t* gate_trellis,
    const uint16_t* up_trellis,
    float* partials_routed,
    int max_slots,
    const uint16_t* sh_gate_trellis,
    const uint16_t* sh_up_trellis,
    const half* xrot_shared,
    float* partials_shared,
    int M_sh,
    int bits = 4,
    size_t gate_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false
) {
    exl3_dispatch_bits_verify(bits, [&]<int B>() {
        if constexpr (B == 4) {
            if (!is_mcg && moe_verify_xpf_enabled()) {
                moe_gate_up_verify_routed_4bit_kernel<K_GRID, true, 4><<<grid, 128, 0, stream>>>(
                    items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                    sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                    gate_trellis_stride, up_trellis_stride, false);
            } else {
                moe_gate_up_verify_routed_4bit_kernel<K_GRID, false, 4><<<grid, 128, 0, stream>>>(
                    items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                    sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                    gate_trellis_stride, up_trellis_stride, is_mcg);
            }
        } else {
            moe_gate_up_verify_routed_4bit_kernel<K_GRID, false, B><<<grid, 128, 0, stream>>>(
                items, num_items, xrot_routed, gate_trellis, up_trellis, partials_routed, max_slots,
                sh_gate_trellis, sh_up_trellis, xrot_shared, partials_shared, M_sh,
                gate_trellis_stride, up_trellis_stride, is_mcg);
        }
    });
}

template <int K_GRID>
static inline void launch_moe_down_verify_4bit(
    dim3 grid,
    cudaStream_t stream,
    const half* interm_routed,
    const MoEExpertWorkItem* items,
    const int32_t* num_items,
    const uint16_t* down_trellis,
    float* down_partials,
    const half* sh_interm_rot,
    const uint16_t* sh_down_trellis,
    float* sh_down_partials,
    int M_sh,
    int bits = 4,
    size_t down_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false
) {
    exl3_dispatch_bits_verify(bits, [&]<int B>() {
        if constexpr (B == 4) {
            if (!is_mcg && moe_verify_xpf_enabled()) {
                moe_down_verify_routed_4bit_splitk_kernel<K_GRID, true, 4><<<grid, 128, 0, stream>>>(
                    interm_routed, items, num_items, down_trellis, down_partials,
                    sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                    down_trellis_stride, false);
            } else {
                moe_down_verify_routed_4bit_splitk_kernel<K_GRID, false, 4><<<grid, 128, 0, stream>>>(
                    interm_routed, items, num_items, down_trellis, down_partials,
                    sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                    down_trellis_stride, is_mcg);
            }
        } else {
            moe_down_verify_routed_4bit_splitk_kernel<K_GRID, false, B><<<grid, 128, 0, stream>>>(
                interm_routed, items, num_items, down_trellis, down_partials,
                sh_interm_rot, sh_down_trellis, sh_down_partials, M_sh,
                down_trellis_stride, is_mcg);
        }
    });
}

static inline bool prefer_single_stream_moe_hip() {
#if defined(__HIP_PLATFORM_AMD__)
    // Single-stream MoE inside HIP graphs avoids ROCm's alternating 2-stream fork/join
    // HW queue serialization (+10 ms on every odd hipGraphInstantiate!) AND eliminates
    // 80 cross-stream MES event syncs per token across all AMD RDNA/CDNA GPUs.
    if (const char* s = std::getenv("HF_HIP_DUAL_STREAM_MOE")) {
        return std::atoi(s) == 0;
    }
    return true;
#else
    return false;
#endif
}

static inline bool hip_fuse_epilogue_enabled(int fuse_override = -1) {
    if (fuse_override >= 0) return fuse_override != 0;
#if defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = []() {
        if (const char* s = std::getenv("NEFON_HIP_FUSE_EPILOGUE")) {
            return std::atoi(s) != 0;
        }
        return true;
    }();
    return enabled;
#else
    return false;
#endif
}

// ============================================================================
// 4. PEFT Shared-Expert LoRA Kernels (CUDA + HIP Wave32 clean, <= 8 KiB Smem)
//    - Portable GPU kernels for decode/verify/captured graphs (M <= MAX_VERIFY_TOK)
//      and whenever cublas == nullptr; optional cublasGemmEx for large prefill.
// ============================================================================
static inline void check_shared_lora_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(where) + " failed (status=" +
                                 std::to_string(static_cast<int>(st)) + ")");
    }
}

__global__ __launch_bounds__(256)
void shared_lora_a_small_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    if (r >= R_total || m >= M) return;
    const int tid = threadIdx.x;
    const half2* x2 = reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K);
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const float2 xf = __half22float2(x2[i]);
        const float2 af = __half22float2(a2[i]);
        acc += xf.x * af.x + xf.y * af.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        h_out[static_cast<size_t>(m) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void shared_lora_a_batch_kernel(
    const half* __restrict__ x,      // [M, K] (K divisible by 2, M <= 8)
    const half* __restrict__ A,      // [R_total, K]
    half* __restrict__ h_out,        // [M, R_total]
    int M, int K, int R_total
) {
    const int r = blockIdx.x;
    if (r >= R_total) return;
    const int tid = threadIdx.x;
    const int M_eff = (M < 8) ? M : 8;
    const half2* a2 = reinterpret_cast<const half2*>(A + static_cast<size_t>(r) * K);
    const int K2 = K >> 1;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int i = tid; i < K2; i += 256) {
        const float2 af = __half22float2(a2[i]);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M_eff) {
                const float2 xf = __half22float2(
                    reinterpret_cast<const half2*>(x + static_cast<size_t>(m) * K)[i]);
                acc[m] += af.x * xf.x + af.y * xf.y;
            }
        }
    }
    __shared__ float s_w[8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if ((tid & 31) == 0) s_w[tid >> 5][m] = v;
        }
    }
    __syncthreads();
    if (tid < M_eff) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w][tid];
        h_out[static_cast<size_t>(tid) * R_total + r] = __float2half(tot);
    }
}

__global__ __launch_bounds__(256)
void shared_lora_gu_b_add_small_kernel(
    const half* __restrict__ h_gu,   // [M, 2 * R]
    const half* __restrict__ gate_B, // [512, R] (pre-scaled)
    const half* __restrict__ up_B,   // [512, R] (pre-scaled)
    float* __restrict__ gate_f32,    // [M, 512]
    float* __restrict__ up_f32,      // [M, 512]
    int M, int R
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0..1023 (0..511=gate, 512..1023=up)
    const int R2 = 2 * R;

    __shared__ float s_h[256]; // supports R <= 128 (2 * 128 = 256)
    const half* hm = h_gu + static_cast<size_t>(m) * R2;
    for (int i = tid; i < R2; i += 256) s_h[i] = __half2float(hm[i]);
    __syncthreads();

    if (g_idx < I_DIM) {
        const half* row = gate_B + static_cast<size_t>(g_idx) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        gate_f32[static_cast<size_t>(m) * I_DIM + g_idx] += acc;
    } else if (g_idx < 2 * I_DIM) {
        const int col = g_idx - I_DIM;
        const half* row = up_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[R + r] * __half2float(row[r]);
        up_f32[static_cast<size_t>(m) * I_DIM + col] += acc;
    }
}

__global__ __launch_bounds__(256)
void shared_lora_gu_b_add_batch_kernel(
    const half* __restrict__ h_gu,   // [M, 2 * R] (M <= 8)
    const half* __restrict__ gate_B, // [512, R] (pre-scaled)
    const half* __restrict__ up_B,   // [512, R] (pre-scaled)
    float* __restrict__ gate_f32,    // [M, 512]
    float* __restrict__ up_f32,      // [M, 512]
    int M, int R
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int tid = threadIdx.x;
    const int g_idx = blockIdx.x * 256 + tid; // 0..1023
    const int R2 = 2 * R;
    const int M_eff = (M < 8) ? M : 8;

    __shared__ float s_h[8 * 256]; // 8 KiB, supports R <= 128
    const int total_h = M_eff * R2;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_gu[i]);
    __syncthreads();

    if (g_idx >= 2 * I_DIM) return;
    const bool is_gate = (g_idx < I_DIM);
    const int col = is_gate ? g_idx : (g_idx - I_DIM);
    const half* row = (is_gate ? gate_B : up_B) + static_cast<size_t>(col) * R;
    const int h_off = is_gate ? 0 : R;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R2 + h_off + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R2 + h_off + r] * wv;
            }
        }
    }

    float* dst_base = is_gate ? gate_f32 : up_f32;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) dst_base[static_cast<size_t>(m) * I_DIM + col] += acc[m];
    }
}

__global__ __launch_bounds__(256)
void shared_lora_down_b_add_small_kernel(
    const half* __restrict__ h_down, // [M, R]
    const half* __restrict__ down_B, // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    __shared__ float s_h[128]; // 512 B, supports R <= 128
    const half* hm = h_down + static_cast<size_t>(m) * R;
    if (tid < R) s_h[tid] = __half2float(hm[tid]);
    __syncthreads();
    if (col < H_DIM) {
        const half* row = down_B + static_cast<size_t>(col) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += s_h[r] * __half2float(row[r]);
        out_f32[static_cast<size_t>(m) * H_DIM + col] += acc;
    }
}

__global__ __launch_bounds__(256)
void shared_lora_down_b_add_batch_kernel(
    const half* __restrict__ h_down, // [M, R] (M <= 8)
    const half* __restrict__ down_B, // [2048, R] (pre-scaled)
    float* __restrict__ out_f32,     // [M, 2048]
    int M, int R
) {
    constexpr int H_DIM = ModelConfig::HIDDEN_SIZE; // 2048
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 256 + tid;
    const int M_eff = (M < 8) ? M : 8;
    __shared__ float s_h[8 * 128]; // 4 KiB, supports R <= 128
    const int total_h = M_eff * R;
    for (int i = tid; i < total_h; i += 256) s_h[i] = __half2float(h_down[i]);
    __syncthreads();
    if (col >= H_DIM) return;
    const half* row = down_B + static_cast<size_t>(col) * R;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const bool vec8 = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec8) {
        const int chunks = R >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int c = 0; c < chunks; ++c) {
            const uint4 w = row4[c];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            const int r0 = c * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) {
                    const float* hm = &s_h[m * R + r0];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&ws[j]));
                        acc[m] += hm[j * 2] * wf.x + hm[j * 2 + 1] * wf.y;
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < R; ++r) {
            const float wv = __half2float(row[r]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M_eff) acc[m] += s_h[m * R + r] * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M_eff) out_f32[static_cast<size_t>(m) * H_DIM + col] += acc[m];
    }
}

// Fused SwiGLU producing BOTH raw h_act (FP16 for down_proj LoRA-A) AND WHT-128 rotated
// (h_act * shared_down.suh) (FP16 for EXL3 shared_down). Grid: dim3(4, M), Block: 32.
__global__ __launch_bounds__(32)
void moe_shared_swiglu_dual_rot_kernel(
    const float* __restrict__ sh_gate_f32, // [M, 512]
    const float* __restrict__ sh_up_f32,   // [M, 512]
    const half* __restrict__ sh_down_suh,  // [512]
    half* __restrict__ sh_h_act_f16,       // [M, 512] raw FP16
    half* __restrict__ sh_interm_rot       // [M, 512] WHT128-rotated FP16
) {
    constexpr int I_DIM = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int nb   = blockIdx.x; // 0..3
    const int m    = blockIdx.y; // 0..M-1
    const int lane = threadIdx.x; // 0..31
    const int col  = (nb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * I_DIM + col;

    const float4 gf = *reinterpret_cast<const float4*>(sh_gate_f32 + off);
    const float4 uf = *reinterpret_cast<const float4*>(sh_up_f32 + off);
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };

    const float a0 = silu(gf.x) * uf.x;
    const float a1 = silu(gf.y) * uf.y;
    const float a2 = silu(gf.z) * uf.z;
    const float a3 = silu(gf.w) * uf.w;

    {
        uint2 av;
        const half2 ah0 = __floats2half2_rn(a0, a1);
        const half2 ah1 = __floats2half2_rn(a2, a3);
        av.x = *reinterpret_cast<const uint32_t*>(&ah0);
        av.y = *reinterpret_cast<const uint32_t*>(&ah1);
        *reinterpret_cast<uint2*>(sh_h_act_f16 + off) = av;
    }

    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(sh_down_suh + col));
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x);
    const half2 ds1 = *reinterpret_cast<const half2*>(&dsu.y);
    float v0 = a0 * __low2float(ds0);
    float v1 = a1 * __high2float(ds0);
    float v2 = a2 * __low2float(ds1);
    float v3 = a3 * __high2float(ds1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 h0 = __floats2half2_rn(v0, v1);
    const half2 h1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(sh_interm_rot + off) = ov;
}

void launch_shared_lora_gate_up_add(
    const half* x_f16,
    const SharedExpLoraWeights& lora,
    float* gate_f32,
    float* up_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    if (R <= 0 || R > 128) {
        throw std::runtime_error("SharedExpLora: unsupported rank " + std::to_string(R) + " (expected 1..128)");
    }
    const int R2 = 2 * R;
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        if (M <= 8) {
            shared_lora_a_batch_kernel<<<dim3(R2), 256, 0, stream>>>(
                x_f16, lora.gu_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R2);
            shared_lora_gu_b_add_batch_kernel<<<dim3(4), 256, 0, stream>>>(
                h_f16, lora.gate_B, lora.up_B, gate_f32, up_f32, M, R);
        } else {
            shared_lora_a_small_kernel<<<dim3(R2, M), 256, 0, stream>>>(
                x_f16, lora.gu_A, h_f16, M, ModelConfig::HIDDEN_SIZE, R2);
            shared_lora_gu_b_add_small_kernel<<<dim3(4, M), 256, 0, stream>>>(
                h_f16, lora.gate_B, lora.up_B, gate_f32, up_f32, M, R);
        }
    } else {
        check_shared_lora_cublas(cublasSetStream(cublas, stream), "shared_lora_gu cublasSetStream");
        const float one = 1.0f, zero = 0.0f;
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         R2, M, ModelConfig::HIDDEN_SIZE,
                         &one, lora.gu_A, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         x_f16, CUDA_R_16F, ModelConfig::HIDDEN_SIZE,
                         &zero, h_f16, CUDA_R_16F, R2,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu A GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::SHARED_INTERMEDIATE, M, R,
                         &one, lora.gate_B, CUDA_R_16F, R,
                         h_f16, CUDA_R_16F, R2,
                         &one, gate_f32, CUDA_R_32F, ModelConfig::SHARED_INTERMEDIATE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu gate_B GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::SHARED_INTERMEDIATE, M, R,
                         &one, lora.up_B, CUDA_R_16F, R,
                         h_f16 + R, CUDA_R_16F, R2,
                         &one, up_f32, CUDA_R_32F, ModelConfig::SHARED_INTERMEDIATE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_gu up_B GemmEx");
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_shared_lora_down_add(
    const half* h_act_f16,
    const SharedExpLoraWeights& lora,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!lora.active() || M <= 0) return;
    const int R = lora.rank;
    if (R <= 0 || R > 128) {
        throw std::runtime_error("SharedExpLora: unsupported rank " + std::to_string(R) + " (expected 1..128)");
    }
    auto* h_f16 = reinterpret_cast<half*>(scratch_buf);
    if (M <= DualSlotRecurrentState::MAX_VERIFY_TOK || cublas == nullptr) {
        if (M <= 8) {
            shared_lora_a_batch_kernel<<<dim3(R), 256, 0, stream>>>(
                h_act_f16, lora.down_A, h_f16, M, ModelConfig::SHARED_INTERMEDIATE, R);
            shared_lora_down_b_add_batch_kernel<<<dim3(8), 256, 0, stream>>>(
                h_f16, lora.down_B, out_f32, M, R);
        } else {
            shared_lora_a_small_kernel<<<dim3(R, M), 256, 0, stream>>>(
                h_act_f16, lora.down_A, h_f16, M, ModelConfig::SHARED_INTERMEDIATE, R);
            shared_lora_down_b_add_small_kernel<<<dim3(8, M), 256, 0, stream>>>(
                h_f16, lora.down_B, out_f32, M, R);
        }
    } else {
        check_shared_lora_cublas(cublasSetStream(cublas, stream), "shared_lora_down cublasSetStream");
        const float one = 1.0f, zero = 0.0f;
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         R, M, ModelConfig::SHARED_INTERMEDIATE,
                         &one, lora.down_A, CUDA_R_16F, ModelConfig::SHARED_INTERMEDIATE,
                         h_act_f16, CUDA_R_16F, ModelConfig::SHARED_INTERMEDIATE,
                         &zero, h_f16, CUDA_R_16F, R,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_down A GemmEx");
        check_shared_lora_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::HIDDEN_SIZE, M, R,
                         &one, lora.down_B, CUDA_R_16F, R,
                         h_f16, CUDA_R_16F, R,
                         &one, out_f32, CUDA_R_32F, ModelConfig::HIDDEN_SIZE,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "shared_lora_down B GemmEx");
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Compute complete Shared Expert with LoRA for decode/verify M <= EXL3_MAX_DECODE_M:
//   gate_total = shared_gate(x) + d_gate(x)
//   up_total   = shared_up(x)   + d_up(x)
//   h_act      = SiLU(gate_total) * up_total
//   shared_out = shared_down(h_act) + d_down(h_act)   (pre-sigmoid shared_expert_gate scaling)
static void launch_moe_shared_expert_with_lora(
    const half* x,
    const MoEWeights& moe,
    float* shared_out_f32,
    void* sh_scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;         // 2048
    constexpr int I = ModelConfig::SHARED_INTERMEDIATE; // 512

    ScratchBumpAllocator sb(sh_scratch, 4ULL << 20);
    auto* sh_gate_f32   = sb.alloc_typed<float>(static_cast<size_t>(M) * I);
    auto* sh_up_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * I);
    auto* sh_h_act_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * I);
    auto* sh_interm_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * I);
    auto* x_rot_all     = sb.alloc_typed<half>(2ULL * static_cast<size_t>(M) * K);
    auto* gu_partials   = sb.alloc_typed<float>(8ULL * static_cast<size_t>(M) * (2 * I));
    auto* down_partials = sb.alloc_typed<float>(16ULL * static_cast<size_t>(M) * K);
    auto* lora_h_f16    = sb.alloc_typed<half>(static_cast<size_t>(M) * static_cast<size_t>(2 * moe.shared_lora.rank));

    // 1. Base shared_gate(x) and shared_up(x) -> FP32 [M, 512]
    if (moe.shared_gate.bits == 6 && moe.shared_up.bits == 6) {
        Exl3MultiKernelArgs args{};
        args.count = 2;
        args.K = K;
        const Exl3Linear* ws[2] = { &moe.shared_gate, &moe.shared_up };
        float* ys[2] = { sh_gate_f32, sh_up_f32 };
        int cum_n = 0, cum_cta = 0, cum_blk128 = 0;
        for (int i = 0; i < 2; ++i) {
            args.trellis[i]    = ws[i]->trellis;
            args.suh[i]        = ws[i]->suh;
            args.svh[i]        = ws[i]->svh;
            args.y_f32[i]      = ys[i];
            args.y_f16[i]      = nullptr;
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

        constexpr int k_grid = 8;
        const int in_warps = M * (K >> 7);
        if (in_warps * 2 <= 96) {
            wht128_in_multi_f16_kernel<<<dim3(in_warps, 2), 32, 0, stream>>>(x, args, x_rot_all, M);
        } else {
            wht128_in_multi_f16_kernel<<<dim3((in_warps + 7) / 8, 2), 256, 0, stream>>>(x, args, x_rot_all, M);
        }
        if (M == 1) {
            exl3_multi_splitk_6bit_kernel<true><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(
                x_rot_all, args, gu_partials, 1, k_grid);
        } else {
            exl3_multi_splitk_6bit_kernel<false><<<dim3(cum_cta, k_grid), 128, 0, stream>>>(
                x_rot_all, args, gu_partials, M, k_grid);
        }
        const int tot_red = (args.fuse_silu_mul_out != nullptr) ? (M * args.blk128_off[1]) : (M * cum_blk128);
        const int thr_red = (tot_red <= 128) ? 32 : 256;
        const int w_cta   = thr_red >> 5;
        const int red_blks = (tot_red + w_cta - 1) / w_cta;
        wht128_reduce_multi_svh_kernel<<<red_blks, thr_red, 0, stream>>>(gu_partials, args, M, k_grid);
    } else {
        launch_wht128_in_f16(x, moe.shared_gate.suh, x_rot_all, M, K, stream);
        launch_exl3_linear_decode_with_partials(x_rot_all, moe.shared_gate, gu_partials, sh_gate_f32, nullptr, M, stream);
        launch_wht128_in_f16(x, moe.shared_up.suh, x_rot_all, M, K, stream);
        launch_exl3_linear_decode_with_partials(x_rot_all, moe.shared_up, gu_partials, sh_up_f32, nullptr, M, stream);
    }

    // 2. Add Shared-Expert Gate+Up LoRA deltas
    launch_shared_lora_gate_up_add(x, moe.shared_lora, sh_gate_f32, sh_up_f32, lora_h_f16, M, cublas, stream);

    // 3. Fused SwiGLU -> raw h_act (FP16) AND WHT128-rotated sh_interm_rot (FP16)
    moe_shared_swiglu_dual_rot_kernel<<<dim3(4, M), 32, 0, stream>>>(
        sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_h_act_f16, sh_interm_rot);

    // 4. Base shared_down(sh_interm_rot) -> shared_out_f32 [M, 2048]
    launch_exl3_linear_decode_with_partials(
        sh_interm_rot, moe.shared_down, down_partials, shared_out_f32, nullptr, M, stream);

    // 5. Add Shared-Expert Down LoRA delta
    launch_shared_lora_down_add(sh_h_act_f16, moe.shared_lora, shared_out_f32, lora_h_f16, M, cublas, stream);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

namespace {
struct MoeFanoutDeviceCounters {
    bool enabled = false;
    bool initialized_env = false;
    unsigned long long* d_sum = nullptr; // [17]
    unsigned long long* d_cnt = nullptr; // [17]

    void ensure_env() {
        if (!initialized_env) {
            const char* s = std::getenv("NEFON_MOE_FANOUT_TELEMETRY");
            enabled = (s != nullptr && *s != '\0' && std::atoi(s) != 0);
            initialized_env = true;
        }
    }
    void ensure_alloc() {
        if (d_sum == nullptr) {
            constexpr size_t N = static_cast<size_t>(MoeVerifyFanoutStats::MAX_M + 1);
            HF_CUDA_CHECK(cudaMalloc(&d_sum, N * sizeof(unsigned long long)));
            HF_CUDA_CHECK(cudaMalloc(&d_cnt, N * sizeof(unsigned long long)));
            HF_CUDA_CHECK(cudaMemset(d_sum, 0, N * sizeof(unsigned long long)));
            HF_CUDA_CHECK(cudaMemset(d_cnt, 0, N * sizeof(unsigned long long)));
        }
    }
};
MoeFanoutDeviceCounters g_moe_fanout{};
} // namespace

bool moe_verify_fanout_telemetry_enabled() {
    g_moe_fanout.ensure_env();
    return g_moe_fanout.enabled;
}

void set_moe_verify_fanout_telemetry(bool enabled) {
    g_moe_fanout.initialized_env = true;
    g_moe_fanout.enabled = enabled;
    if (enabled) g_moe_fanout.ensure_alloc();
}

void reset_moe_verify_fanout_stats() {
    if (g_moe_fanout.d_sum != nullptr && g_moe_fanout.d_cnt != nullptr) {
        constexpr size_t N = static_cast<size_t>(MoeVerifyFanoutStats::MAX_M + 1);
        HF_CUDA_CHECK(cudaMemset(g_moe_fanout.d_sum, 0, N * sizeof(unsigned long long)));
        HF_CUDA_CHECK(cudaMemset(g_moe_fanout.d_cnt, 0, N * sizeof(unsigned long long)));
    }
}

__global__ __launch_bounds__(256)
void moe_fanout_record_counts_kernel(
    const int32_t* __restrict__ expert_counts,
    int M_act,
    unsigned long long* __restrict__ d_fanout_sum,
    unsigned long long* __restrict__ d_fanout_cnt
) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ uint32_t s_warp_cnt[8];
    const bool active = (expert_counts[tid] > 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();
    if (tid == 0 && M_act >= 0 && M_act <= MoeVerifyFanoutStats::MAX_M) {
        const uint32_t tot = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3] +
                             s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7];
        atomicAdd(d_fanout_sum + M_act, static_cast<unsigned long long>(tot));
        atomicAdd(d_fanout_cnt + M_act, 1ULL);
    }
}

void record_moe_verify_fanout_from_counts(const int32_t* d_expert_counts, int M, cudaStream_t stream) {
    if (!moe_verify_fanout_telemetry_enabled() || M <= 0 || M > MoeVerifyFanoutStats::MAX_M) return;
    g_moe_fanout.ensure_alloc();
    moe_fanout_record_counts_kernel<<<1, 256, 0, stream>>>(
        d_expert_counts, M, g_moe_fanout.d_sum, g_moe_fanout.d_cnt);
}

MoeVerifyFanoutStats get_moe_verify_fanout_stats() {
    MoeVerifyFanoutStats st{};
    g_moe_fanout.ensure_env();
    st.enabled = g_moe_fanout.enabled;
    if (g_moe_fanout.d_sum != nullptr && g_moe_fanout.d_cnt != nullptr) {
        constexpr int N = MoeVerifyFanoutStats::MAX_M + 1;
        unsigned long long h_sum[N] = {};
        unsigned long long h_cnt[N] = {};
        HF_CUDA_CHECK(cudaMemcpy(h_sum, g_moe_fanout.d_sum, N * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_cnt, g_moe_fanout.d_cnt, N * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        for (int m = 0; m < N; ++m) {
            st.calls[m] = static_cast<uint64_t>(h_cnt[m]);
            st.unique_experts_sum[m] = static_cast<uint64_t>(h_sum[m]);
            st.total_calls += st.calls[m];
            st.total_unique_experts += st.unique_experts_sum[m];
        }
    }
    return st;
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
    cudaEvent_t ev_join,
    int fuse_override,
    cublasHandle_t cublas
) {
    const bool has_shared_lora = moe.shared_lora.active();
    const bool gu_mcg = (moe.gate_codebook == Exl3Codebook::MCG);
    const bool dn_mcg = (moe.down_codebook == Exl3Codebook::MCG);
    const bool routed_gu4 = (moe.gate_bits == 4 && moe.up_bits == 4 && !gu_mcg);
    const bool m1_routed4 = routed_gu4 && (moe.down_bits == 4 && !dn_mcg);
    const bool shared6 = (moe.shared_gate.bits == 6 && moe.shared_up.bits == 6 && moe.shared_down.bits == 6 &&
                          !moe.shared_gate.is_mcg() && !moe.shared_up.is_mcg() && !moe.shared_down.is_mcg());

    if (M == 1 && m1_routed4 && shared6 && stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr && !prefer_single_stream_moe_hip()) {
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
        void* sh_lin_scratch  = sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));

        // Fork fast fused 6-bpw Shared Expert onto stream_aux at t=0 (completely independent of router!)
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        if (has_shared_lora) {
            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream_aux, cublas);
        } else {
            launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, 1, stream_aux);
            launch_exl3_linear_prerotated(
                sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, 1, stream_aux);
        }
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

    if (M == 1 && m1_routed4 && shared6) {
        if (has_shared_lora) {
            // Single-stream M=1 with Shared-Expert LoRA: run isolated shared-expert+LoRA alongside
            // pure 4-bpw routed kernels so the shared expert is NEVER double-counted!
            (void)fuse_override;
            ScratchBumpAllocator sb(scratch, 32ULL << 20);
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* topk_ids        = sb.alloc_typed<int32_t>(8);
            auto* topk_weights    = sb.alloc_typed<float>(8);
            auto* shared_scale    = sb.alloc_typed<float>(1);
            auto* xrot_routed     = sb.alloc_typed<half>(16ULL * ModelConfig::HIDDEN_SIZE);
            auto* partials_routed = sb.alloc_typed<float>(16ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* interm_routed   = sb.alloc_typed<half>(8ULL * ModelConfig::MOE_INTERMEDIATE);
            auto* down_partials   = sb.alloc_typed<float>(8ULL * 2ULL * ModelConfig::HIDDEN_SIZE);
            auto* shared_out_f32  = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
            void* sh_lin_scratch  = sb.alloc(4ULL << 20);

            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, 1, stream, cublas);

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

            moe_down_m1_routed_plus_shared_sum_kernel<<<ModelConfig::HIDDEN_SIZE / 128, 256, 0, stream>>>(
                down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }

        // Single-stream M=1 fallback (optionally fused via NEFON_HIP_FUSE_EPILOGUE) — 100% untouched baseline!
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* topk_ids        = sb.alloc_typed<int32_t>(8);
        auto* topk_weights    = sb.alloc_typed<float>(8);
        auto* shared_scale    = sb.alloc_typed<float>(1);
        auto* partials_all    = sb.alloc_typed<float>(18ULL * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_all      = sb.alloc_typed<half>(9ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials   = sb.alloc_typed<float>(9ULL * 2ULL * ModelConfig::HIDDEN_SIZE);

#if defined(__HIP_PLATFORM_AMD__)
        static const int m1_moe_max_k = []() {
            if (const char* s = std::getenv("HF_MOE_MAX_K")) {
                return std::max(2, std::min(8, std::atoi(s)));
            }
            return 8;
        }();
        static const float m1_moe_tail_skip = []() {
            if (const char* s = std::getenv("HF_MOE_TAIL_SKIP")) {
                return std::max(0.0f, std::min(0.5f, static_cast<float>(std::atof(s))));
            }
            return 0.0f;
        }();
        if (hip_fuse_epilogue_enabled(fuse_override)) {
            auto* router_logits = sb.alloc_typed<float>(257);
            moe_router_top8_m1_hip_fused_kernel<<<257, 256, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_logits,
                topk_ids, topk_weights, shared_scale, m1_moe_max_k, m1_moe_tail_skip);
            moe_gate_up_m1_hip_fused_rot_kernel<<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
        } else
#else
        (void)fuse_override;
#endif
        {
            auto* router_partials = sb.alloc_typed<float>(2 * 257);
            auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
            moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
                x, moe.router_gate, moe.shared_expert_gate, router_partials);
            moe_top8_and_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
                router_partials, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
                topk_ids, topk_weights, shared_scale, xrot_all);
            moe_gate_up_m1_shared_first_kernel<<<dim3(8, 4, 18), 128, 0, stream>>>(
                topk_ids, xrot_all,
                moe.gate_trellis, moe.up_trellis, moe.shared_gate.trellis, moe.shared_up.trellis,
                partials_all);
        }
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
    auto* items           = sb.alloc_typed<MoEExpertWorkItem>(max_slots);
    auto* num_items       = sb.alloc_typed<int32_t>(1);
    // Compact slot-indexed L2-resident buffers (6x-12x smaller than M-padded buffers!)
    auto* xrot_routed     = sb.alloc_typed<half>(2ULL * max_slots * ModelConfig::HIDDEN_SIZE);
    auto* partials_routed = sb.alloc_typed<float>(2ULL * max_slots * 4ULL * ModelConfig::MOE_INTERMEDIATE);
    auto* interm_routed   = sb.alloc_typed<half>(static_cast<size_t>(max_slots) * ModelConfig::MOE_INTERMEDIATE);
    auto* down_partials   = sb.alloc_typed<float>(static_cast<size_t>(max_slots) * 2ULL * ModelConfig::HIDDEN_SIZE);

    // Unified single-stream Shared+Routed MoE on AMD HIP (!has_aux):
    // merges 5 sequential Shared Expert launches into the Routed verify grid (12 -> 7 launches/layer,
    // -200 launches/step, 100% GPU overlap of 6-bpw Shared with 4-bpw Routed!).
    // Disabled when Shared-Expert LoRA is active so SwiGLU(gate+d_gate)*(up+d_up) and down+d_down are exact!
    const bool fuse_shared = (!has_aux) && (!has_shared_lora) && shared6;
    auto* xrot_shared      = fuse_shared ? sb.alloc_typed<half>(2ULL * M * ModelConfig::HIDDEN_SIZE) : nullptr;
    auto* partials_shared  = fuse_shared ? sb.alloc_typed<float>(2ULL * M * 4ULL * ModelConfig::MOE_INTERMEDIATE) : nullptr;
    auto* sh_interm_rot    = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_down_partials = fuse_shared ? sb.alloc_typed<float>(static_cast<size_t>(M) * 2ULL * ModelConfig::HIDDEN_SIZE) : nullptr;
    auto* shared_out_f32   = fuse_shared ? nullptr : sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    void* sh_lin_scratch   = fuse_shared ? nullptr : sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));

    if (!fuse_shared) {
        if (has_aux) {
            HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
        }
        if (has_shared_lora) {
            launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, M, sh_stream, cublas);
        } else {
            launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, M, sh_stream);
            launch_exl3_linear_prerotated(
                sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, M, sh_stream);
        }
        if (has_aux) {
            HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
    }

    unsigned long long* d_fanout_sum = nullptr;
    unsigned long long* d_fanout_cnt = nullptr;
    if (moe_verify_fanout_telemetry_enabled()) {
        g_moe_fanout.ensure_alloc();
        d_fanout_sum = g_moe_fanout.d_sum;
        d_fanout_cnt = g_moe_fanout.d_cnt;
    }

    static const int moe_max_k = []() {
        if (const char* s = std::getenv("HF_MOE_MAX_K")) {
            return std::max(2, std::min(8, std::atoi(s)));
        }
        return 8;
    }();
    static const float moe_tail_skip = []() {
        if (const char* s = std::getenv("HF_MOE_TAIL_SKIP")) {
            return std::max(0.0f, std::min(0.5f, static_cast<float>(std::atof(s))));
        }
        return 0.0f;
    }();
    auto dispatch_router_worklist = [&]<int MCAP>() {
        moe_router_gemv_batch_splitk_kernel<MCAP><<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials, M);
        moe_top8_build_worklist_fused_kernel<MCAP><<<1, 256, 0, stream>>>(
            router_partials, topk_ids, topk_weights, shared_scale, items, num_items, M,
            d_fanout_sum, d_fanout_cnt, moe_max_k, moe_tail_skip);
    };
    switch (M) {
        case 1: dispatch_router_worklist.template operator()<2>(); break;
        case 2: dispatch_router_worklist.template operator()<2>(); break;
        case 3: dispatch_router_worklist.template operator()<3>(); break;
        case 4: dispatch_router_worklist.template operator()<4>(); break;
        case 5: dispatch_router_worklist.template operator()<5>(); break;
        case 6: dispatch_router_worklist.template operator()<6>(); break;
        case 7: dispatch_router_worklist.template operator()<7>(); break;
        case 8: dispatch_router_worklist.template operator()<8>(); break;
        default:
            if (M <= 12) dispatch_router_worklist.template operator()<12>();
            else         dispatch_router_worklist.template operator()<16>();
            break;
    }

    if (fuse_shared) {
        moe_rotate_routed_verify_kernel<<<dim3(4, (max_slots + M) * 2), 128, 0, stream>>>(
            x, topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots,
            moe.shared_gate.suh, moe.shared_up.suh, xrot_shared);
        if (M >= 3) {
            launch_moe_gate_up_verify_4bit<2>(dim3(8, 2, max_slots * 2 + 2), stream,
                items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                moe.shared_gate.trellis, moe.shared_up.trellis, xrot_shared, partials_shared, M,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
            moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots + M), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots,
                partials_shared, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot);
            launch_moe_down_verify_4bit<1>(dim3(32, 1, max_slots + 1), stream,
                interm_routed, items, num_items, moe.down_trellis, down_partials,
                sh_interm_rot, moe.shared_down.trellis, sh_down_partials, M,
                moe.down_bits, moe.down_trellis_stride, dn_mcg);
            moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 288, 0, stream>>>(
                down_partials, nullptr, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32,
                sh_down_partials, moe.shared_down.svh);
        } else {
            launch_moe_gate_up_verify_4bit<4>(dim3(8, 4, max_slots * 2 + 2), stream,
                items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                moe.shared_gate.trellis, moe.shared_up.trellis, xrot_shared, partials_shared, M,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
            moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots + M), 32, 0, stream>>>(
                topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots,
                partials_shared, moe.shared_gate.svh, moe.shared_up.svh, moe.shared_down.suh, sh_interm_rot);
            launch_moe_down_verify_4bit<2>(dim3(32, 2, max_slots + 1), stream,
                interm_routed, items, num_items, moe.down_trellis, down_partials,
                sh_interm_rot, moe.shared_down.trellis, sh_down_partials, M,
                moe.down_bits, moe.down_trellis_stride, dn_mcg);
            moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 288, 0, stream>>>(
                down_partials, nullptr, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32,
                sh_down_partials, moe.shared_down.svh);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    moe_rotate_routed_verify_kernel<<<dim3(4, max_slots * 2), 128, 0, stream>>>(
        x, topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots);

    if (M >= 3) {
        // M>=3 has ~18..40 active experts -> K_GRID_GU=2 (100% SM saturation, 2x smaller partials) & K_GRID_DN=1!
        launch_moe_gate_up_verify_4bit<2>(dim3(8, 2, max_slots * 2), stream,
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
            nullptr, nullptr, nullptr, nullptr, 0,
            moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
        moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        launch_moe_down_verify_4bit<1>(dim3(32, 1, max_slots), stream,
            interm_routed, items, num_items, moe.down_trellis, down_partials,
            nullptr, nullptr, nullptr, 0,
            moe.down_bits, moe.down_trellis_stride, dn_mcg);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    } else {
        // M==2 has ~12..16 active experts -> keep K_GRID_GU=4 & K_GRID_DN=2 for high SM occupancy!
        launch_moe_gate_up_verify_4bit<4>(dim3(8, 4, max_slots * 2), stream,
            items, num_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
            nullptr, nullptr, nullptr, nullptr, 0,
            moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
        moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots), 32, 0, stream>>>(
            topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
        launch_moe_down_verify_4bit<2>(dim3(32, 2, max_slots), stream,
            interm_routed, items, num_items, moe.down_trellis, down_partials,
            nullptr, nullptr, nullptr, 0,
            moe.down_bits, moe.down_trellis_stride, dn_mcg);
        if (has_aux) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        }
        moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(ModelConfig::HIDDEN_SIZE / 128, M), 256, 0, stream>>>(
            down_partials, shared_out_f32, topk_ids, topk_weights, shared_scale, moe.down_svh, out_f32);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Issue #37: Remap original expert IDs [0..255] -> VRAM hot slot [0..N-1], building a
// compact hot-only worklist while zeroing hot_topk_weights for CPU-cold slots so GPU
// kernels never read out-of-bounds VRAM slots and cold slots contribute 0.0f on GPU!
__global__ __launch_bounds__(256)
void moe_remap_hot_worklist_kernel(
    const int32_t* __restrict__ orig_topk_ids,      // [M * 8]
    const float* __restrict__ orig_topk_weights,    // [M * 8]
    const int32_t* __restrict__ d_expert_to_vram,   // [256] (>=0 hot slot, -1 cold)
    int32_t* __restrict__ hot_topk_ids,             // [M * 8]
    float* __restrict__ hot_topk_weights,           // [M * 8]
    MoEExpertWorkItem* __restrict__ hot_items,      // [M * 8]
    int32_t* __restrict__ num_hot_items,            // [1]
    int M_act
) {
    const int tid  = threadIdx.x; // 0..255 (covers all 256 possible VRAM slots!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_slots = M_act * 8;

    __shared__ uint64_t s_mask_lo[256];
    __shared__ uint64_t s_mask_hi[256];
    __shared__ float    s_hot_w[128];
    __shared__ uint32_t s_warp_cnt[8];

    s_mask_lo[tid] = 0ULL;
    s_mask_hi[tid] = 0ULL;
    __syncthreads();

    if (tid < total_slots) {
        const int orig_e = orig_topk_ids[tid];
        const int vs = (orig_e >= 0 && orig_e < ModelConfig::NUM_EXPERTS) ? __ldg(d_expert_to_vram + orig_e) : -1;
        if (vs >= 0) {
            hot_topk_ids[tid] = vs;
            const float w = orig_topk_weights[tid];
            hot_topk_weights[tid] = w;
            s_hot_w[tid] = w;
            if (tid < 64) {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_lo[vs]), 1ULL << tid);
            } else {
                atomicOr(reinterpret_cast<unsigned long long*>(&s_mask_hi[vs]), 1ULL << (tid - 64));
            }
        } else {
            hot_topk_ids[tid] = 0; // safe valid slot 0 for suh/svh loads; weight=0.0f zeroes contribution
            hot_topk_weights[tid] = 0.0f;
            s_hot_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    uint64_t mask_lo = s_mask_lo[tid];
    uint64_t mask_hi = s_mask_hi[tid];
    const bool active = ((mask_lo | mask_hi) != 0ULL);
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
        MoEExpertWorkItem& it = hot_items[idx];
        it.expert_id = tid; // VRAM hot slot index in [0..num_vram_experts-1]
        int cnt = 0;
        while (mask_lo != 0ULL) {
            const int s = __ffsll(static_cast<long long>(mask_lo)) - 1;
            mask_lo &= (mask_lo - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_hot_w[s];
            ++cnt;
        }
        while (mask_hi != 0ULL) {
            const int s = 64 + (__ffsll(static_cast<long long>(mask_hi)) - 1);
            mask_hi &= (mask_hi - 1ULL);
            it.tok_idx[cnt]  = s >> 3;
            it.slot_idx[cnt] = s;
            it.weight[cnt]   = s_hot_w[s];
            ++cnt;
        }
        it.count = cnt;
    }
    if (tid == 0) {
        *num_hot_items = static_cast<int32_t>(
            s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3] +
            s_warp_cnt[4] + s_warp_cnt[5] + s_warp_cnt[6] + s_warp_cnt[7]);
    }
}

__global__ __launch_bounds__(256)
void moe_add_cold_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Issue #37: Concurrent Hybrid GPU-Hot + CPU-Cold EXL3 MoE Executor (works for all M=1..2048, CUDA & HIP!).
void launch_moe_hybrid_offload(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas
) {
    constexpr int H = ModelConfig::HIDDEN_SIZE;
    constexpr int MAX_SUB = 8; // uses exact M<=8 decode/verify kernels on both CUDA & HIP
    const bool has_shared_lora = moe.shared_lora.active();
    const bool gu_mcg = (moe.gate_codebook == Exl3Codebook::MCG);
    const bool dn_mcg = (moe.down_codebook == Exl3Codebook::MCG);
    const auto& blk = *moe.cpu_offload;

    std::vector<uint16_t> h_x_f16;
    std::vector<int32_t>  h_topk_ids;
    std::vector<float>    h_topk_w;
    std::vector<float>    h_cold_out;

    for (int off = 0; off < M; off += MAX_SUB) {
        const int cur = std::min(MAX_SUB, M - off);
        const int max_slots = cur * 8;
        const half* x_sub   = x       + static_cast<size_t>(off) * H;
        float*      out_sub = out_f32 + static_cast<size_t>(off) * H;

        ScratchBumpAllocator sb(scratch, 64ULL << 20);
        auto* router_partials  = sb.alloc_typed<float>(2ULL * cur * 257);
        auto* orig_topk_ids    = sb.alloc_typed<int32_t>(max_slots);
        auto* orig_topk_w      = sb.alloc_typed<float>(max_slots);
        auto* shared_scale     = sb.alloc_typed<float>(cur);
        auto* tmp_items        = sb.alloc_typed<MoEExpertWorkItem>(max_slots);
        auto* tmp_num_items    = sb.alloc_typed<int32_t>(1);
        auto* hot_topk_ids     = sb.alloc_typed<int32_t>(max_slots);
        auto* hot_topk_w       = sb.alloc_typed<float>(max_slots);
        auto* hot_items        = sb.alloc_typed<MoEExpertWorkItem>(max_slots);
        auto* num_hot_items    = sb.alloc_typed<int32_t>(1);
        auto* xrot_routed      = sb.alloc_typed<half>(2ULL * max_slots * H);
        auto* partials_routed  = sb.alloc_typed<float>(2ULL * max_slots * 4ULL * ModelConfig::MOE_INTERMEDIATE);
        auto* interm_routed    = sb.alloc_typed<half>(static_cast<size_t>(max_slots) * ModelConfig::MOE_INTERMEDIATE);
        auto* down_partials    = sb.alloc_typed<float>(static_cast<size_t>(max_slots) * 2ULL * H);
        auto* sh_interm_rot    = sb.alloc_typed<half>(static_cast<size_t>(cur) * ModelConfig::SHARED_INTERMEDIATE);
        auto* shared_out_f32   = sb.alloc_typed<float>(static_cast<size_t>(cur) * H);
        auto* cold_out_gpu     = sb.alloc_typed<float>(static_cast<size_t>(cur) * H);
        void* sh_lin_scratch   = sb.alloc(has_shared_lora ? (4ULL << 20) : (16ULL << 20));

        // 1. Router + Top-8 on GPU
        auto run_router = [&]<int MCAP>() {
            moe_router_gemv_batch_splitk_kernel<MCAP><<<dim3(2, 257), 128, 0, stream>>>(
                x_sub, moe.router_gate, moe.shared_expert_gate, router_partials, cur);
            moe_top8_build_worklist_fused_kernel<MCAP><<<1, 256, 0, stream>>>(
                router_partials, orig_topk_ids, orig_topk_w, shared_scale, tmp_items, tmp_num_items, cur);
        };
        switch (cur) {
            case 1: case 2: run_router.template operator()<2>(); break;
            case 3: run_router.template operator()<3>(); break;
            case 4: run_router.template operator()<4>(); break;
            case 5: run_router.template operator()<5>(); break;
            case 6: run_router.template operator()<6>(); break;
            case 7: run_router.template operator()<7>(); break;
            default: run_router.template operator()<8>(); break;
        }

        // Copy compact router outputs + x_sub to host so CPU thread pool can execute cold experts concurrently!
        h_x_f16.resize(static_cast<size_t>(cur) * H);
        h_topk_ids.resize(static_cast<size_t>(max_slots));
        h_topk_w.resize(static_cast<size_t>(max_slots));
        h_cold_out.resize(static_cast<size_t>(cur) * H);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids.data(), orig_topk_ids, max_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_w.data(),   orig_topk_w,   max_slots * sizeof(float),   cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_x_f16.data(),    x_sub, static_cast<size_t>(cur) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        // 2. Enqueue GPU Shared Expert + Hot Routed Experts (runs asynchronously on GPU while CPU computes cold experts!)
        if (has_shared_lora) {
            launch_moe_shared_expert_with_lora(x_sub, moe, shared_out_f32, sh_lin_scratch, cur, stream, cublas);
        } else {
            launch_moe_shared_gate_up_swiglu_6bit(x_sub, moe, sh_interm_rot, sh_lin_scratch, cur, stream);
            launch_exl3_linear_prerotated(sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, cur, stream);
        }

        HF_CUDA_CHECK(cudaMemsetAsync(down_partials, 0, static_cast<size_t>(max_slots) * 2ULL * H * sizeof(float), stream));
        moe_remap_hot_worklist_kernel<<<1, 256, 0, stream>>>(
            orig_topk_ids, orig_topk_w, moe.d_expert_to_vram,
            hot_topk_ids, hot_topk_w, hot_items, num_hot_items, cur);
        moe_rotate_routed_verify_kernel<<<dim3(4, max_slots * 2), 128, 0, stream>>>(
            x_sub, hot_topk_ids, moe.gate_suh, moe.up_suh, xrot_routed, max_slots);
        if (cur >= 3) {
            launch_moe_gate_up_verify_4bit<2>(dim3(8, 2, max_slots * 2), stream,
                hot_items, num_hot_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                nullptr, nullptr, nullptr, nullptr, 0,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
            moe_reduce_swiglu_verify_routed_kernel<2><<<dim3(4, max_slots), 32, 0, stream>>>(
                hot_topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
            launch_moe_down_verify_4bit<1>(dim3(32, 1, max_slots), stream,
                interm_routed, hot_items, num_hot_items, moe.down_trellis, down_partials,
                nullptr, nullptr, nullptr, 0,
                moe.down_bits, moe.down_trellis_stride, dn_mcg);
            moe_down_verify_routed_plus_shared_sum_kernel<1><<<dim3(H / 128, cur), 256, 0, stream>>>(
                down_partials, shared_out_f32, hot_topk_ids, hot_topk_w, shared_scale, moe.down_svh, out_sub);
        } else {
            launch_moe_gate_up_verify_4bit<4>(dim3(8, 4, max_slots * 2), stream,
                hot_items, num_hot_items, xrot_routed, moe.gate_trellis, moe.up_trellis, partials_routed, max_slots,
                nullptr, nullptr, nullptr, nullptr, 0,
                moe.gate_bits, moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
            moe_reduce_swiglu_verify_routed_kernel<4><<<dim3(4, max_slots), 32, 0, stream>>>(
                hot_topk_ids, partials_routed, moe.gate_svh, moe.up_svh, moe.down_suh, interm_routed, max_slots);
            launch_moe_down_verify_4bit<2>(dim3(32, 2, max_slots), stream,
                interm_routed, hot_items, num_hot_items, moe.down_trellis, down_partials,
                nullptr, nullptr, nullptr, 0,
                moe.down_bits, moe.down_trellis_stride, dn_mcg);
            moe_down_verify_routed_plus_shared_sum_kernel<2><<<dim3(H / 128, cur), 256, 0, stream>>>(
                down_partials, shared_out_f32, hot_topk_ids, hot_topk_w, shared_scale, moe.down_svh, out_sub);
        }

        // 3. Concurrently compute all CPU-resident cold routed experts via AVX2/portable thread pool!
        const int cold_pairs = global_cpu_exl3_pool().run_cold_experts(
            blk, h_x_f16.data(), h_topk_ids.data(), h_topk_w.data(), cur, 8, h_cold_out.data());

        // 4. Upload compact cold expert partial sum [cur, 2048] and accumulate into GPU out_sub
        if (cold_pairs > 0) {
            const size_t n_elems = static_cast<size_t>(cur) * H;
            HF_CUDA_CHECK(cudaMemcpyAsync(cold_out_gpu, h_cold_out.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
            moe_add_cold_f32_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream>>>(
                out_sub, cold_out_gpu, n_elems);
        }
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
    cudaEvent_t ev_join,
    int fuse_override,
    cublasHandle_t cublas
) {
    if (moe.cpu_offload != nullptr) {
        launch_moe_hybrid_offload(x, moe, out_f32, scratch, M, stream, cublas);
        return;
    }
    if (M > EXL3_MAX_DECODE_M) {
        launch_moe_prefill(x, moe, out_f32, scratch, M, stream, cublas);
        return;
    }
    launch_moe_decode_verify(x, moe, out_f32, scratch, M, stream, stream_aux, ev_fork, ev_join, fuse_override, cublas);
}

__global__ void moe_add_scaled_shared_kernel(
    float* __restrict__ out_f32,
    const float* __restrict__ shared_f32,
    const float* __restrict__ shared_scale,
    int M, int H
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * H;
    if (idx >= total) return;
    const int m = idx / H;
    out_f32[idx] += shared_scale[m] * shared_f32[idx];
}

void launch_moe_forward_cached(
    int layer_id,
    InGraphMoeCache& cache,
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    cublasHandle_t cublas
) {
    if (M <= 0) return;
    if (M > 32) {
        launch_moe_prefill_cached(layer_id, cache, x, moe, out_f32, scratch, M, stream, cublas);
        return;
    }
    if (M > 8) {
        for (int off = 0; off < M; off += 8) {
            const int mb = std::min(8, M - off);
            launch_moe_forward_cached(
                layer_id, cache,
                x + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE,
                moe,
                out_f32 + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE,
                scratch, mb, stream, stream_aux, ev_fork, ev_join, cublas);
        }
        return;
    }

    // M in 1..8: 100% CUDA-Graph-capturable 2-pass split-join + overlapped shared expert.
    const int max_slots = M * ModelConfig::TOP_K;
    const bool has_aux = (stream_aux != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool has_shared_lora = moe.shared_lora.active();
    cudaStream_t sh_stream = has_aux ? stream_aux : stream;

    ScratchBumpAllocator sb(scratch, 96ULL << 20);
    auto* router_partials = sb.alloc_typed<float>(2ULL * M * 257);
    auto* topk_ids        = sb.alloc_typed<int32_t>(max_slots);
    auto* topk_weights    = sb.alloc_typed<float>(max_slots);
    auto* shared_scale    = sb.alloc_typed<float>(M);
    auto* items           = sb.alloc_typed<MoEExpertWorkItem>(max_slots);
    auto* num_items       = sb.alloc_typed<int32_t>(1);
    auto* sh_interm_rot   = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* shared_out_f32  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    void* sh_lin_scratch  = sb.alloc(has_shared_lora ? (4ULL << 20) : (32ULL << 20));
    auto* d_hit_op        = sb.alloc_typed<Exl3FlatMoeOp>(1);
    auto* d_miss_op       = sb.alloc_typed<Exl3FlatMoeOp>(1);
    void* flat_scratch    = sb.alloc(36ULL << 20);

    // 1. Fork 6-bpw Shared Expert onto aux stream (overlaps with router + cache fill + routed compute).
    if (has_aux) {
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
    }
    if (has_shared_lora) {
        launch_moe_shared_expert_with_lora(x, moe, shared_out_f32, sh_lin_scratch, M, sh_stream, cublas);
    } else {
        launch_moe_shared_gate_up_swiglu_6bit(x, moe, sh_interm_rot, sh_lin_scratch, M, sh_stream);
        launch_exl3_linear_prerotated(
            sh_interm_rot, sh_lin_scratch, moe.shared_down, shared_out_f32, nullptr, M, sh_stream);
    }
    if (has_aux) {
        HF_CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
    }

    // 2. Router GEMV + Top-8 softmax renormalization (exact match with launch_moe_decode_verify).
    auto dispatch_router = [&]<int MCAP>() {
        moe_router_gemv_batch_splitk_kernel<MCAP><<<dim3(2, 257), 128, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_partials, M);
        moe_top8_build_worklist_fused_kernel<MCAP><<<1, 256, 0, stream>>>(
            router_partials, topk_ids, topk_weights, shared_scale, items, num_items, M);
    };
    switch (M) {
        case 1: dispatch_router.template operator()<1>(); break;
        case 2: dispatch_router.template operator()<2>(); break;
        case 3: dispatch_router.template operator()<3>(); break;
        case 4: dispatch_router.template operator()<4>(); break;
        case 5: dispatch_router.template operator()<5>(); break;
        case 6: dispatch_router.template operator()<6>(); break;
        case 7: dispatch_router.template operator()<7>(); break;
        default: dispatch_router.template operator()<8>(); break;
    }

    // 3. In-Graph MoE Cache: assign -> async fill (split-join) + async book -> build hit/miss ops.
    HF_CUDA_CHECK(cudaMemsetAsync(
        out_f32, 0, static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE * sizeof(float), stream));
    cache.launch_assign(layer_id, topk_ids, topk_weights, M, ModelConfig::TOP_K, stream);
    cache.launch_fill_async(stream);
    cache.launch_book_async(stream);
    launch_moe_cache_build_exl3_ops_resident_scales(
        cache,
        moe.gate_suh, moe.gate_svh,
        moe.up_suh,   moe.up_svh,
        moe.down_suh, moe.down_svh,
        ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERMEDIATE,
        d_hit_op, d_miss_op, stream);

    // 4. Pass 1: resident hits (0 H2D wait, overlaps with miss fill on stream_fill_).
    launch_exl3_flat_moe_dev(
        d_hit_op, x, out_f32, flat_scratch,
        Exl3FlatMoeOp::kMaxExp, Exl3FlatMoeOp::kMaxRows,
        M, ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERMEDIATE,
        4, 4, 1e9f, stream, nullptr);

    // 5. Pass 2: misses (split-join: start gate+up once ev_gu_done, down waits on ev_down_done).
    cache.wait_gu_ready(stream);
    launch_exl3_flat_moe_dev(
        d_miss_op, x, out_f32, flat_scratch,
        Exl3FlatMoeOp::kMaxExp, Exl3FlatMoeOp::kMaxRows,
        M, ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERMEDIATE,
        4, 4, 1e9f, stream, cache.ev_down_done());

    // 6. Join Shared Expert and add shared_scale[m] * shared_out_f32[m, h] to out_f32.
    if (has_aux) {
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
    }
    const int total_h = M * ModelConfig::HIDDEN_SIZE;
    moe_add_scaled_shared_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
        out_f32, shared_out_f32, shared_scale, M, ModelConfig::HIDDEN_SIZE);

    // 7. Join async bookkeeping before next layer touches the LRU.
    cache.wait_book_ready(stream);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void test_launch_moe_router_top8_m1(
    const half* x,
    const MoEWeights& moe,
    int32_t* topk_ids,
    float* topk_weights,
    float* shared_scale,
    void* scratch,
    int fuse_override,
    cudaStream_t stream
) {
#if defined(__HIP_PLATFORM_AMD__)
    if (hip_fuse_epilogue_enabled(fuse_override)) {
        ScratchBumpAllocator sb(scratch, 32ULL << 20);
        auto* router_logits = sb.alloc_typed<float>(257);
        moe_router_top8_m1_hip_fused_kernel<<<257, 256, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_logits,
            topk_ids, topk_weights, shared_scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
#endif
    (void)fuse_override;
    ScratchBumpAllocator sb(scratch, 32ULL << 20);
    auto* router_partials = sb.alloc_typed<float>(2 * 257);
    auto* xrot_all        = sb.alloc_typed<half>(18ULL * ModelConfig::HIDDEN_SIZE);
    moe_router_gemv_m1_splitk_kernel<<<dim3(2, 257), 128, 0, stream>>>(
        x, moe.router_gate, moe.shared_expert_gate, router_partials);
    moe_top8_and_rotate_all_m1_kernel<<<dim3(4, 18), 128, 0, stream>>>(
        router_partials, x, moe.gate_suh, moe.up_suh, moe.shared_gate.suh, moe.shared_up.suh,
        topk_ids, topk_weights, shared_scale, xrot_all);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
