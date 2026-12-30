#include "kernel_contract.cuh"
#include "in_graph_moe_cache.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace hf {

cublasHandle_t g_exl3_prefill_cublas = nullptr;

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<uint4*>(smem_ptr) = pred
        ? *reinterpret_cast<const uint4*>(gmem_ptr)
        : make_uint4(0u, 0u, 0u, 0u);
#else
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory"
    );
#endif
}

// ============================================================================
// 1. Regime B (M >= 32): cp.async-Overlapped 142-TFLOPS EXL3 mul1 Prefill GEMM
//    - BM = 64, BN = 128 (matches WHT-128 block 1:1!), BK = 64 (32 barriers for K=2048!)
//    - Overlaps cp.async global->Smem of A[64][64] with 4-tile software-pipelined
//      trellis __ldg + dequant into bank-conflict-free B[128][72] (27 KiB Smem -> 2+ CTAs/SM!)
//    - Uses GA102 full-rate FP16-accum mma.sync.aligned.m16n8k16.f16.f16.f16.f16
//      with per-BK=64 FP32 master promotion (RMSE < 4e-5) + fused WHT-128 + svh epilogue!
// ============================================================================
template <int K_BITS, int BM, bool OUT_FP32, bool SPLIT_K = false>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_142t_kernel(
    const half* __restrict__ x_rot,       // [M, K] row-major FP16 (post suh * x -> WHT128)
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS] uint16
    const half* __restrict__ svh,         // [N] FP16
    float* __restrict__ y_f32,            // [M, N] if OUT_FP32 (or [split_k, M, N] raw pre-WHT partials if SPLIT_K)
    half* __restrict__ y_f16,             // [M, N] if !OUT_FP32
    int M, int K, int N,
    bool is_mcg = false
) {
    static_assert(BM == 64, "BM must be 64");
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16B-aligned + ZERO Smem bank conflicts!)
    constexpr int WN_TILES = 8;      // 2 warps along N -> WN = 64 (8 x n8 tiles)
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();

#if defined(__HIP_PLATFORM_AMD__)
    // 2D L2 cache swizzle: group 4 M-tiles across N-tiles so both x_rot (1 MiB)
    // and trellis tiles (0.5 MiB) stay resident in small L2 caches (e.g. gfx1150 2 MiB).
    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
#else
    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
#endif
    if (bn >= N || bm >= M) return;

    const int tid = threadIdx.x;       // 0..255
    const int warp_id = tid >> 5;      // 0..7
    const int lane_id = tid & 31;      // 0..31
    const int warp_m = warp_id >> 1;   // 0..3
    const int warp_n = warp_id & 1;    // 0..1
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3

    union SharedMem {
        struct {
            half A[BM][STRIDE_K]; // 9 KiB
            half B[BN][STRIDE_K]; // 18 KiB -> 27 KiB total!
        } gemm;
        float ep[64][BN];         // 32 KiB (reused in epilogue!)
    };
    __shared__ SharedMem smem;

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    wmma_fv8_t wacc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        wacc[ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
#else
    float acc[WN_TILES][4];
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }
#endif

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq6LaneMeta m6(lane_id);

    const int n_loc0 = group_id;
    const int n_loc1 = group_id + 8;
    const int k_loc0 = tid_in_g * 2;
    const int k_loc1 = k_loc0 + 8;

    // 64 x 64 / 8 = 512 uint4 -> 2 cp.async per thread!
    const int r0_a = tid >> 3;           // 0..31
    const int r1_a = r0_a + 32;          // 32..63
    const int c_a  = (tid & 7) << 3;     // 0, 8, ..., 56
    const bool v0_a = (bm + r0_a < M);
    const bool v1_a = (bm + r1_a < M);
    const half* a_ptr0 = v0_a ? (x_rot + static_cast<size_t>(bm + r0_a) * K + c_a) : x_rot;
    const half* a_ptr1 = v1_a ? (x_rot + static_cast<size_t>(bm + r1_a) * K + c_a) : x_rot;

    // Each warp owns 4 tiles per BK=64: nt_loc = warp_id (0..7), kt_loc = 0..3!
    const int nt_loc = warp_id;
    const int bn0 = nt_loc * 16 + n_loc0;
    const int bn1 = nt_loc * 16 + n_loc1;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    // Register-pipelined KB loop (gfx11/gfx12): prefetch next A tile + trellis words into
    // registers while current BK=64 WMMA runs (same K order/inputs -> bit-exact).
    const int l16 = lane_id & 15;
    const int hi  = lane_id >> 4;
    const int ar  = warp_m * 16 + l16;
    uint4 pf_a0 = v0_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr0)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_a1 = v1_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr1)) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_bw[4] = {0u, 0u, 0u, 0u};
    (void)pf_bw;
    if constexpr (K_BITS == 4) {
        if (!is_mcg) {
            pf_bw[0] = __ldg(tp_col + 0 * kt_stride_u32 + lane_id);
            pf_bw[1] = __ldg(tp_col + 1 * kt_stride_u32 + lane_id);
            pf_bw[2] = __ldg(tp_col + 2 * kt_stride_u32 + lane_id);
            pf_bw[3] = __ldg(tp_col + 3 * kt_stride_u32 + lane_id);
        }
    }

    for (int kb = 0; kb < K; kb += BK) {
        // 1. Stage prefetched A[64][64] and dequant current B[128][64].
        *reinterpret_cast<uint4*>(&smem.gemm.A[r0_a][c_a]) = pf_a0;
        *reinterpret_cast<uint4*>(&smem.gemm.A[r1_a][c_a]) = pf_a1;
        const uint32_t* tp = tp_col + static_cast<size_t>(kb >> 4) * kt_stride_u32;
        (void)tp;
        auto dequant_4tiles_generic = [&]() {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, is_mcg, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        };
        if constexpr (K_BITS == 4) {
            if (!is_mcg) {
                #pragma unroll
                for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                    uint32_t a0, a1, a2, a3;
                    dq8_mul1_4bit_reg_mma_a(pf_bw[kt_loc], lane_id, a0, a1, a2, a3);
                    const int bk0 = kt_loc * 16 + k_loc0;
                    const int bk1 = kt_loc * 16 + k_loc1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
                }
            } else {
                dequant_4tiles_generic();
            }
        } else if constexpr (K_BITS == 6) {
            if (!is_mcg) {
                uint32_t c0 = __ldg(tp + m6.idx0);
                uint32_t c1 = __ldg(tp + m6.idx1);
                uint32_t c2 = __ldg(tp + m6.idx2);
                #pragma unroll
                for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                    uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                    if (kt_loc < 3) {
                        const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride_u32;
                        n0 = __ldg(tpn + m6.idx0);
                        n1 = __ldg(tpn + m6.idx1);
                        n2 = __ldg(tpn + m6.idx2);
                    }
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
                    const int bk0 = kt_loc * 16 + k_loc0;
                    const int bk1 = kt_loc * 16 + k_loc1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = *reinterpret_cast<const uint32_t*>(&f00);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = *reinterpret_cast<const uint32_t*>(&f10);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = *reinterpret_cast<const uint32_t*>(&f01);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = *reinterpret_cast<const uint32_t*>(&f11);
                    c0 = n0; c1 = n1; c2 = n2;
                }
            } else {
                dequant_4tiles_generic();
            }
        } else {
            dequant_4tiles_generic();
        }
        __syncthreads();

        // 2. Prefetch next BK iteration into registers while WMMA executes.
        const int kb_next = kb + BK;
        if (kb_next < K) {
            pf_a0 = v0_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr0 + kb_next)) : make_uint4(0u, 0u, 0u, 0u);
            pf_a1 = v1_a ? __ldg(reinterpret_cast<const uint4*>(a_ptr1 + kb_next)) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K_BITS == 4) {
                if (!is_mcg) {
                    const uint32_t* tpn = tp_col + static_cast<size_t>(kb_next >> 4) * kt_stride_u32;
                    pf_bw[0] = __ldg(tpn + 0 * kt_stride_u32 + lane_id);
                    pf_bw[1] = __ldg(tpn + 1 * kt_stride_u32 + lane_id);
                    pf_bw[2] = __ldg(tpn + 2 * kt_stride_u32 + lane_id);
                    pf_bw[3] = __ldg(tpn + 3 * kt_stride_u32 + lane_id);
                }
            }
        }

        // 3. Native RDNA3 / RDNA3.5 / RDNA4 Wave32 16x16x16 FP16->FP32 WMMA over BK=64!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            const wmma_hv_t fa = ld_wmma_hv(&smem.gemm.A[ar][k_base], hi);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 64 + ni * 16 + l16;
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[br][k_base], hi);
                wacc[ni] = wmma_f16_f32_16x16x16(fa, fb, wacc[ni]);
            }
        }
        __syncthreads();
    }
#else
    int kb_begin = 0;
    int kb_end = K;
    if constexpr (SPLIT_K) {
        const int n_kt = K >> 6;
        const int sk = static_cast<int>(blockIdx.z);
        const int n_sk = static_cast<int>(gridDim.z);
        kb_begin = ((n_kt * sk) / n_sk) << 6;
        kb_end   = ((n_kt * (sk + 1)) / n_sk) << 6;
    }
    for (int kb = kb_begin; kb < kb_end; kb += BK) {
        // 1. Kick off async DMA of A[64][64] so it overlaps 100% with 4-tile trellis dequant!
        cp_async_cg_16_z(&smem.gemm.A[r0_a][c_a], a_ptr0 + (v0_a ? kb : 0), v0_a);
        cp_async_cg_16_z(&smem.gemm.A[r1_a][c_a], a_ptr1 + (v1_a ? kb : 0), v1_a);
        cp_async_commit();

        // 2. Software-pipelined 4-tile EXL3 dequant -> B[128][64] (prefetches tile t+1 while decoding tile t!)
        const uint32_t* tp = tp_col + static_cast<size_t>(kb >> 4) * kt_stride_u32;
        auto dequant_4tiles_generic = [&]() {
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, is_mcg, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
            }
        };
        if constexpr (K_BITS == 4) {
            if (!is_mcg) {
                uint32_t bw0 = __ldg(tp + 0 * kt_stride_u32 + lane_id);
                uint32_t bw1 = __ldg(tp + 1 * kt_stride_u32 + lane_id);
                uint32_t bw2 = __ldg(tp + 2 * kt_stride_u32 + lane_id);
                uint32_t bw3 = __ldg(tp + 3 * kt_stride_u32 + lane_id);
                uint32_t bws[4] = { bw0, bw1, bw2, bw3 };
                #pragma unroll
                for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                    uint32_t a0, a1, a2, a3;
                    dq8_mul1_4bit_reg_mma_a(bws[kt_loc], lane_id, a0, a1, a2, a3);
                    const int bk0 = kt_loc * 16 + k_loc0;
                    const int bk1 = kt_loc * 16 + k_loc1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = a0;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = a1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = a2;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = a3;
                }
            } else {
                dequant_4tiles_generic();
            }
        } else if constexpr (K_BITS == 6) {
            if (!is_mcg) {
                uint32_t c0 = __ldg(tp + m6.idx0);
                uint32_t c1 = __ldg(tp + m6.idx1);
                uint32_t c2 = __ldg(tp + m6.idx2);
                #pragma unroll
                for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                    uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                    if (kt_loc < 3) {
                        const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride_u32;
                        n0 = __ldg(tpn + m6.idx0);
                        n1 = __ldg(tpn + m6.idx1);
                        n2 = __ldg(tpn + m6.idx2);
                    }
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
                    const int bk0 = kt_loc * 16 + k_loc0;
                    const int bk1 = kt_loc * 16 + k_loc1;
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk0]) = *reinterpret_cast<const uint32_t*>(&f00);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk0]) = *reinterpret_cast<const uint32_t*>(&f10);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn0][bk1]) = *reinterpret_cast<const uint32_t*>(&f01);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[bn1][bk1]) = *reinterpret_cast<const uint32_t*>(&f11);
                    c0 = n0; c1 = n1; c2 = n2;
                }
            } else {
                dequant_4tiles_generic();
            }
        } else {
            dequant_4tiles_generic();
        }
        cp_async_wait<0>();
        __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        // 3. Native RDNA3 / RDNA3.5 / RDNA4 Wave32 16x16x16 FP16->FP32 WMMA over BK=64!
        const int l16 = lane_id & 15;
        const int hi  = lane_id >> 4;
        const int ar  = warp_m * 16 + l16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            const wmma_hv_t fa = ld_wmma_hv(&smem.gemm.A[ar][k_base], hi);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 64 + ni * 16 + l16;
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[br][k_base], hi);
                wacc[ni] = wmma_f16_f32_16x16x16(fa, fb, wacc[ni]);
            }
        }
#else
        // 3. Full-rate GA102 142-TFLOPS FP16-accum MMA over BK=64 (4 k16 steps), then FP32 promote!
        uint32_t h01[WN_TILES], h23[WN_TILES];
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) { h01[ni] = 0u; h23[ni] = 0u; }

        const int ar0 = warp_m * 16 + group_id;
        const int ar1 = ar0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_loc0;
            const int k1 = ks * 16 + k_loc1;
            const uint32_t fa0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar0][k0]);
            const uint32_t fa1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar1][k0]);
            const uint32_t fa2 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar0][k1]);
            const uint32_t fa3 = *reinterpret_cast<const uint32_t*>(&smem.gemm.A[ar1][k1]);

            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int br = warp_n * 64 + ni * 8 + group_id;
                const uint32_t fb0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.B[br][k0]);
                const uint32_t fb1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.B[br][k1]);
                mma_m16n8k16_f16_f16(h01[ni], h23[ni], fa0, fa1, fa2, fa3, fb0, fb1);
            }
        }

        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01[ni]));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23[ni]));
            acc[ni][0] += f01.x; acc[ni][1] += f01.y;
            acc[ni][2] += f23.x; acc[ni][3] += f23.y;
        }
#endif
        __syncthreads();
    }
#endif

    // 4. Fused Epilogue: WHT-128 + svh reusing smem.ep[64][128] (or raw partial store for SPLIT_K)!
    const int col4 = lane_id << 2;
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
    if constexpr (!SPLIT_K) {
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        sv0 = __low2float(s0); sv1 = __high2float(s0);
        sv2 = __low2float(s1); sv3 = __high2float(s1);
    }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int ep_l16 = lane_id & 15;
    const int ep_hi  = lane_id >> 4;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c = warp_n * 64 + ni * 16 + ep_l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = warp_m * 16 + wmma_acc_row(i, ep_hi);
            smem.ep[r][c] = wacc[ni][i];
        }
    }
#else
    const int r0 = warp_m * 16 + group_id;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int c0 = warp_n * 64 + ni * 8 + tid_in_g * 2;
        smem.ep[r0][c0]     = acc[ni][0];
        smem.ep[r0][c0 + 1] = acc[ni][1];
        smem.ep[r1][c0]     = acc[ni][2];
        smem.ep[r1][c0 + 1] = acc[ni][3];
    }
#endif
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int ep_r = warp_id * 8 + rr;
        const int g_r  = bm + ep_r;
        if (g_r < M) {
            float4 f = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
            if constexpr (SPLIT_K) {
                const size_t dst_off = (static_cast<size_t>(blockIdx.z) * M + g_r) * N + bn + col4;
                *reinterpret_cast<float4*>(y_f32 + dst_off) = f;
            } else {
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
            const size_t dst_off = static_cast<size_t>(g_r) * N + bn + col4;
            if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
            } else {
                uint2 o;
                half2 h0 = __floats2half2_rn(v0, v1);
                half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
            }
            }
        }
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_splitk_reduce_wht128_kernel(
    const float* __restrict__ partials, // [split_k, M, N]
    const half* __restrict__ svh,       // [N]
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int N, int split_k
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n0   = (blockIdx.x << 7) + (lane << 2);
    const size_t plane = static_cast<size_t>(M) * N;
    const size_t off0  = static_cast<size_t>(row) * N + n0;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float4 p = *reinterpret_cast<const float4*>(partials + static_cast<size_t>(sk) * plane + off0);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
    }
    wht128_warp_f32(v0, v1, v2, v3, lane);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n0));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0); v1 *= __high2float(s0);
    v2 *= __low2float(s1); v3 *= __high2float(s1);
    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + off0) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 o;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + off0) = o;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
// ============================================================================
// 1a-HIP. Double-Buffered Overlapped WMMA EXL3 Prefill GEMM (BM={64,128}, BN=128, BK=32)
//         - Ping-pong A[2][BM][40] + B[2][128][40] -> ONLY 1 __syncthreads() per BK=32!
//         - Issues global loads for kb+32 BEFORE ks=0 WMMAs, dequantizes into nxt buffer
//           between ks=0 and ks=1 WMMAs -> hides both global memory AND dequant/LDS latency!
//         - At BM=128, each dequantized B tile is reused across 128 M-rows (2x less dequant ALU/FLOP!).
// ============================================================================
template <int K_BITS, int BM, bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_hip_db_kernel(
    const half* __restrict__ x_rot,       // [M, K] row-major FP16
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS]
    const half* __restrict__ svh,         // [N] FP16
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M, int K, int N,
    bool is_mcg = false
) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STRIDE_K = BK + 8; // 40 halfs = 80 B (16B aligned, bank-conflict-free)
    constexpr int BM_TILES = BM / 64; // 1 or 2
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();

    constexpr int GROUP_M = 4;
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int linear = blockIdx.y * num_n + blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int group_id_l2 = linear / group_size;
    const int first_m = group_id_l2 * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id_l2 * group_size;
    const int tile_m = first_m + (in_group % cur_gm);
    const int tile_n = in_group / cur_gm;
    const int bn = tile_n * BN;
    const int bm = tile_m * BM;
    if (bn >= N || bm >= M) return;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;   // 0..7
    const int lane_id  = tid & 31;   // 0..31
    const int warp_m   = warp_id >> 1; // 0..3
    const int warp_n   = warp_id & 1;  // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2; // 0..7
    const int tid_in_g = lane_id & 3;  // 0..3

    union SharedMem {
        struct {
            half A[2][BM][STRIDE_K]; // 10 KiB (BM=64) or 20 KiB (BM=128)
            half B[2][BN][STRIDE_K]; // 20 KiB -> 30 or 40 KiB total!
        } gemm;
        float ep[64][BN];            // 32 KiB
    };
    __shared__ SharedMem smem;

    wmma_fv8_t wacc[BM_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = wmma_fv8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = N >> 4;
    const int nt_base = bn >> 4;
    const Dq6LaneMeta m6(lane_id);

    const int bn0    = warp_id * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_loc0 = tid_in_g * 2;
    const int k_loc1 = k_loc0 + 8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp_col = trellis_u32 + static_cast<size_t>(nt_base + warp_id) * TILE_U32;

    // 256 threads load 64x32 halfs (256 uint4s) in 1 load/thread (BM=64) or 2 loads/thread (BM=128)!
    const int r0_a = tid >> 2;       // 0..63
    const int c_a  = (tid & 3) << 3; // 0, 8, 16, 24
    bool v_a[BM_TILES];
    const half* a_ptr[BM_TILES];
    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const int gr = bm + mi * 64 + r0_a;
        v_a[mi] = (gr < M);
        a_ptr[mi] = v_a[mi] ? (x_rot + static_cast<size_t>(gr) * K + c_a) : x_rot;
    }

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base, uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12) {
        auto dequant_generic_2 = [&]() {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            uint32_t a0, a1, a2, a3;
            dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tp_base, lane_id, is_mcg, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_loc0])      = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_loc0])      = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_loc1])      = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_loc1])      = a3;
            dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tp_base + kt_stride_u32, lane_id, is_mcg, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][16 + k_loc0]) = a0;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][16 + k_loc0]) = a1;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][16 + k_loc1]) = a2;
            *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][16 + k_loc1]) = a3;
        };
        if constexpr (K_BITS == 4) {
            if (!is_mcg) {
                (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(bw0, lane_id, a0, a1, a2, a3);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_loc0])      = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_loc0])      = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_loc1])      = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_loc1])      = a3;
                dq8_mul1_4bit_reg_mma_a(bw1, lane_id, a0, a1, a2, a3);
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][16 + k_loc0]) = a0;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][16 + k_loc0]) = a1;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][16 + k_loc1]) = a2;
                *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][16 + k_loc1]) = a3;
            } else {
                dequant_generic_2();
            }
        } else if constexpr (K_BITS == 6) {
            if (!is_mcg) {
                (void)tp_base; (void)bw0; (void)bw1;
                auto dq6 = [&](uint32_t c0, uint32_t c1, uint32_t c2, int k_off) {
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
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_off + k_loc0]) = *reinterpret_cast<const uint32_t*>(&f00);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_off + k_loc0]) = *reinterpret_cast<const uint32_t*>(&f10);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][k_off + k_loc1]) = *reinterpret_cast<const uint32_t*>(&f01);
                    *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][k_off + k_loc1]) = *reinterpret_cast<const uint32_t*>(&f11);
                };
                dq6(c00, c01, c02, 0);
                dq6(c10, c11, c12, 16);
            } else {
                dequant_generic_2();
            }
        } else {
            dequant_generic_2();
        }
    };

    // Prologue: load & dequant kb = 0 into buf = 0
    {
        #pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            *reinterpret_cast<uint4*>(&smem.gemm.A[0][mi * 64 + r0_a][c_a]) =
                v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi])) : make_uint4(0u, 0u, 0u, 0u);
        }
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        if constexpr (K_BITS == 4) {
            if (!is_mcg) {
                bw0 = __ldg(tp_col + 0 * kt_stride_u32 + lane_id);
                bw1 = __ldg(tp_col + 1 * kt_stride_u32 + lane_id);
            }
        } else if constexpr (K_BITS == 6) {
            if (!is_mcg) {
                const uint32_t* tp1 = tp_col + kt_stride_u32;
                c00 = __ldg(tp_col + m6.idx0); c01 = __ldg(tp_col + m6.idx1); c02 = __ldg(tp_col + m6.idx2);
                c10 = __ldg(tp1    + m6.idx0); c11 = __ldg(tp1    + m6.idx1); c12 = __ldg(tp1    + m6.idx2);
            }
        }
        dequant_store_b(0, tp_col, bw0, bw1, c00, c01, c02, c10, c11, c12);
    }
    __syncthreads();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;

    // Main double-buffered loop: 1 __syncthreads() per BK=32!
    for (int kb = 0; kb < K; kb += BK) {
        const int cur = (kb >> 5) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + BK < K);

        // Stage A: Issue global loads for kb + BK into registers BEFORE ks=0 WMMA!
        uint4 a_reg[BM_TILES];
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
        if (has_next) {
            const int kb_n = kb + BK;
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                a_reg[mi] = v_a[mi] ? __ldg(reinterpret_cast<const uint4*>(a_ptr[mi] + kb_n)) : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t* tp_n = tp_col + static_cast<size_t>(kb_n >> 4) * kt_stride_u32;
            if constexpr (K_BITS == 4) {
                if (!is_mcg) {
                    bw0 = __ldg(tp_n + 0 * kt_stride_u32 + lane_id);
                    bw1 = __ldg(tp_n + 1 * kt_stride_u32 + lane_id);
                }
            } else if constexpr (K_BITS == 6) {
                if (!is_mcg) {
                    const uint32_t* tp_n1 = tp_n + kt_stride_u32;
                    c00 = __ldg(tp_n  + m6.idx0); c01 = __ldg(tp_n  + m6.idx1); c02 = __ldg(tp_n  + m6.idx2);
                    c10 = __ldg(tp_n1 + m6.idx0); c11 = __ldg(tp_n1 + m6.idx1); c12 = __ldg(tp_n1 + m6.idx2);
                }
            }
        }

        // Stage B: ks = 0 WMMA on cur buffer (overlaps global memory latency of kb + BK!)
        {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv(&smem.gemm.A[cur][mi * 64 + ar0][0], hi);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[cur][br0 + ni * 16][0], hi);
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_16x16x16(fa[mi], fb, wacc[mi][ni]);
                }
            }
        }

        // Stage C: Store A[nxt] + dequant B[nxt] into disjoint nxt buffer!
        if (has_next) {
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                *reinterpret_cast<uint4*>(&smem.gemm.A[nxt][mi * 64 + r0_a][c_a]) = a_reg[mi];
            }
            const uint32_t* tp_n = tp_col + static_cast<size_t>((kb + BK) >> 4) * kt_stride_u32;
            dequant_store_b(nxt, tp_n, bw0, bw1, c00, c01, c02, c10, c11, c12);
        }

        // Stage D: ks = 1 WMMA on cur buffer (overlaps ds_write latency of nxt buffer!)
        {
            wmma_hv_t fa[BM_TILES];
            #pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                fa[mi] = ld_wmma_hv(&smem.gemm.A[cur][mi * 64 + ar0][16], hi);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const wmma_hv_t fb = ld_wmma_hv(&smem.gemm.B[cur][br0 + ni * 16][16], hi);
                #pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    wacc[mi][ni] = wmma_f16_f32_16x16x16(fa[mi], fb, wacc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: WHT-128 + svh in BM_TILES x 64-row halves reusing smem.ep[64][128]!
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    #pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        if (bm + mi * 64 >= M) break;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = warp_n * 64 + ni * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = warp_m * 16 + wmma_acc_row(i, hi);
                smem.ep[r][c] = wacc[mi][ni][i];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int ep_r = warp_id * 8 + rr;
            const int g_r  = bm + mi * 64 + ep_r;
            if (g_r < M) {
                float4 f = *reinterpret_cast<const float4*>(&smem.ep[ep_r][col4]);
                float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                const size_t dst_off = static_cast<size_t>(g_r) * N + bn + col4;
                if constexpr (OUT_FP32) {
                    *reinterpret_cast<float4*>(y_f32 + dst_off) = make_float4(v0, v1, v2, v3);
                } else {
                    uint2 o;
                    half2 h0 = __floats2half2_rn(v0, v1);
                    half2 h1 = __floats2half2_rn(v2, v3);
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(y_f16 + dst_off) = o;
                }
            }
        }
        if (mi + 1 < BM_TILES && bm + (mi + 1) * 64 < M) __syncthreads();
    }
}
#endif

// 1b. Dequant-Once EXL3 -> row-major [N, K] FP16 buffer.
//     APPLY_WHT_SVH=true: folds WHT-128_out + svh into FP16 w_eff.
//     APPLY_WHT_SVH=false: exact raw FP16 trellis weights (ZERO extra rounding; FP32 WHT-128_out + svh applied post-GEMM!).
template <int K_BITS, bool APPLY_WHT_SVH>
__global__ __launch_bounds__(256)
void exl3_dequant_wht_svh_f16_kernel(
    const uint16_t* __restrict__ trellis, // [K/16, total_N/16, 16 * K_BITS]
    const half* __restrict__ svh,         // [total_N]
    half* __restrict__ w_eff,             // [N, K] row-major FP16 (chunk starting at n_offset)
    int K, int N,
    int n_offset = 0, int total_N = 0,
    bool is_mcg = false
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8;
    constexpr int TILE_U32 = exl3_tile_u32<K_BITS>();

    const int bn_loc = blockIdx.x * BN;
    const int bk = blockIdx.y * BK;
    if (bn_loc >= N || bk >= K) return;
    const int bn = n_offset + bn_loc;
    const int full_N = (total_N > 0) ? total_N : N;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    __shared__ half s_B[BN][STRIDE_K];

    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const int n_tiles_total = full_N >> 4;
    const int nt_base = bn >> 4;
    const Dq6LaneMeta m6(lane_id);

    const int n_loc0 = group_id;
    const int n_loc1 = group_id + 8;
    const int k_loc0 = tid_in_g * 2;
    const int k_loc1 = k_loc0 + 8;
    const int nt_loc = warp_id;
    const int bn0 = nt_loc * 16 + n_loc0;
    const int bn1 = nt_loc * 16 + n_loc1;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tp = trellis_u32 + static_cast<size_t>(bk >> 4) * kt_stride_u32
                                     + static_cast<size_t>(nt_base + nt_loc) * TILE_U32;

    auto dequant_4tiles_sb_generic = [&]() {
        #pragma unroll
        for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
            uint32_t a0, a1, a2, a3;
            dq8_exl3_kbit_ldg_mma_a_rt<K_BITS>(tp + static_cast<size_t>(kt_loc) * kt_stride_u32, lane_id, is_mcg, a0, a1, a2, a3);
            const int bk0 = kt_loc * 16 + k_loc0;
            const int bk1 = kt_loc * 16 + k_loc1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk1]) = a3;
        }
    };
    if constexpr (K_BITS == 4) {
        if (!is_mcg) {
            uint32_t bws[4] = {
                __ldg(tp + 0 * kt_stride_u32 + lane_id),
                __ldg(tp + 1 * kt_stride_u32 + lane_id),
                __ldg(tp + 2 * kt_stride_u32 + lane_id),
                __ldg(tp + 3 * kt_stride_u32 + lane_id)
            };
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(bws[kt_loc], lane_id, a0, a1, a2, a3);
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&s_B[bn0][bk0]) = a0;
                *reinterpret_cast<uint32_t*>(&s_B[bn1][bk0]) = a1;
                *reinterpret_cast<uint32_t*>(&s_B[bn0][bk1]) = a2;
                *reinterpret_cast<uint32_t*>(&s_B[bn1][bk1]) = a3;
            }
        } else {
            dequant_4tiles_sb_generic();
        }
    } else if constexpr (K_BITS == 6) {
        if (!is_mcg) {
            uint32_t c0 = __ldg(tp + m6.idx0);
            uint32_t c1 = __ldg(tp + m6.idx1);
            uint32_t c2 = __ldg(tp + m6.idx2);
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (kt_loc < 3) {
                    const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride_u32;
                    n0 = __ldg(tpn + m6.idx0);
                    n1 = __ldg(tpn + m6.idx1);
                    n2 = __ldg(tpn + m6.idx2);
                }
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
                const int bk0 = kt_loc * 16 + k_loc0;
                const int bk1 = kt_loc * 16 + k_loc1;
                *reinterpret_cast<uint32_t*>(&s_B[bn0][bk0]) = *reinterpret_cast<const uint32_t*>(&f00);
                *reinterpret_cast<uint32_t*>(&s_B[bn1][bk0]) = *reinterpret_cast<const uint32_t*>(&f10);
                *reinterpret_cast<uint32_t*>(&s_B[bn0][bk1]) = *reinterpret_cast<const uint32_t*>(&f01);
                *reinterpret_cast<uint32_t*>(&s_B[bn1][bk1]) = *reinterpret_cast<const uint32_t*>(&f11);
                c0 = n0; c1 = n1; c2 = n2;
            }
        } else {
            dequant_4tiles_sb_generic();
        }
    } else {
        dequant_4tiles_sb_generic();
    }
    if constexpr (APPLY_WHT_SVH) {
        __syncthreads();
        // Apply WHT-128 along N (128 rows) + svh scaling for all 64 K-columns (8 cols per warp)
        const int row4 = lane_id << 2;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + row4));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sv0 = __low2float(s0), sv1 = __high2float(s0);
        const float sv2 = __low2float(s1), sv3 = __high2float(s1);

        #pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            const int col = warp_id * 8 + cc;
            float v0 = __half2float(s_B[row4 + 0][col]);
            float v1 = __half2float(s_B[row4 + 1][col]);
            float v2 = __half2float(s_B[row4 + 2][col]);
            float v3 = __half2float(s_B[row4 + 3][col]);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            s_B[row4 + 0][col] = __float2half(v0 * sv0);
            s_B[row4 + 1][col] = __float2half(v1 * sv1);
            s_B[row4 + 2][col] = __float2half(v2 * sv2);
            s_B[row4 + 3][col] = __float2half(v3 * sv3);
        }
    }
    __syncthreads();

    // Coalesced uint4 store to w_eff[bn_loc..bn_loc+127, bk..bk+63]
    const int c_w = (tid & 7) << 3;
    const int r_base = tid >> 3;
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = r_base + rr * 32;
        *reinterpret_cast<uint4*>(w_eff + static_cast<size_t>(bn_loc + r) * K + bk + c_w) =
            *reinterpret_cast<const uint4*>(&s_B[r][c_w]);
    }
}

template <typename F>
static inline void exl3_dispatch_bits(int bits, F&& fn) {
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
            throw std::runtime_error("exl3_dispatch_bits: unsupported EXL3 bit-width " + std::to_string(bits));
    }
}

void launch_exl3_dequant_wht_svh_chunk_f16(
    const Exl3Linear& w,
    int n_offset,
    int chunk_n,
    half* d_w_eff,
    cudaStream_t stream
) {
    if (chunk_n <= 0) return;
    if (w.trellis == nullptr || w.svh == nullptr || d_w_eff == nullptr) {
        throw std::runtime_error("launch_exl3_dequant_wht_svh_chunk_f16: null pointer");
    }
    if ((w.in_features & 127) != 0 || (w.out_features & 127) != 0 ||
        (n_offset & 127) != 0 || (chunk_n & 127) != 0 ||
        n_offset < 0 || n_offset + chunk_n > w.out_features) {
        throw std::runtime_error("launch_exl3_dequant_wht_svh_chunk_f16: invalid chunk dimensions");
    }
    dim3 dq_grid(chunk_n >> 7, w.in_features >> 6);
    exl3_dispatch_bits(w.bits, [&]<int KB>() {
        exl3_dequant_wht_svh_f16_kernel<KB, true><<<dq_grid, 256, 0, stream>>>(
            w.trellis, w.svh, d_w_eff, w.in_features, chunk_n, n_offset, w.out_features, w.is_mcg());
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Bit-exact FP32 WHT-128 + svh epilogue over cuBLAS FP32 output Y_rot[M, N].
// 1 warp handles one 128-element N-block for 1 row (4 floats/lane, coalesced float4!).
// Grid: (N / 128, (M + 7) / 8), Block: 256 (8 warps = 8 rows per CTA).
template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_wht128_svh_f32_epilogue_kernel(
    const float* __restrict__ y_rot_f32,
    const half* __restrict__ svh,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int M,
    int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 8 + warp;
    if (row >= M) return;
    const int n0   = (blockIdx.x << 7) + (lane << 2);

    const float4 v = *reinterpret_cast<const float4*>(y_rot_f32 + static_cast<size_t>(row) * N + n0);
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n0));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v0 *= __low2float(s0);
    v1 *= __high2float(s0);
    v2 *= __low2float(s1);
    v3 *= __high2float(s1);

    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(y_f32 + static_cast<size_t>(row) * N + n0) = make_float4(v0, v1, v2, v3);
    } else {
        uint2 out_h;
        half2 h0 = __floats2half2_rn(v0, v1);
        half2 h1 = __floats2half2_rn(v2, v3);
        out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_f16 + static_cast<size_t>(row) * N + n0) = out_h;
    }
}

__global__ __launch_bounds__(256)
void exl3_f16_to_f32_vec_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 h = *reinterpret_cast<const uint2*>(src + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __half2float(src[j]);
    }
}

void launch_exl3_linear_prefill(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated
) {
    static const int cublas_mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0; // 1 = folded-WHT FP32-accum, 2 = folded-WHT FP16-accum, 3 = bit-exact raw-W + FP32-WHT epilogue!
    }();
    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    const size_t x_bytes = static_cast<size_t>(M) * w.in_features * sizeof(half);
    const size_t w_bytes = static_cast<size_t>(w.out_features) * w.in_features * sizeof(half);
    const size_t ytmp_bytes = (cublas_mode == 2 && out_fp32)
        ? (static_cast<size_t>(M) * w.out_features * sizeof(half))
        : ((cublas_mode == 3 && !out_fp32) ? (static_cast<size_t>(M) * w.out_features * sizeof(float)) : 0);
    const size_t scratch_lim = (!out_fp32 && w.out_features > 4096) ? (128ULL << 20)
                             : ((M > 1024 && w.out_features > 512) ? (96ULL << 20)
                             : ((w.out_features <= 512 && w.in_features <= 2048) ? (32ULL << 20) : (64ULL << 20)));
    static const int cublas_max_n = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS_MAX_N");
        return s ? std::atoi(s) : 8192;
    }();

    if (cublas_mode > 0 && g_exl3_prefill_cublas != nullptr && M >= 256 &&
        w.out_features <= cublas_max_n &&
        (x_bytes + w_bytes + ytmp_bytes + 4096) <= scratch_lim) {
        ScratchBumpAllocator sb(scratch, scratch_lim);
        auto* w_eff = sb.alloc_typed<half>(static_cast<size_t>(w.out_features) * w.in_features);
        const half* x_rot = x;
        if (!input_prerotated) {
            auto* x_rot_buf = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
            launch_wht128_in_f16(x, w.suh, x_rot_buf, M, w.in_features, stream);
            x_rot = x_rot_buf;
        }
        dim3 dq_grid(w.out_features >> 7, w.in_features >> 6);

        if (cublas_mode == 3) {
            // Mode 3 (Bit-Exact Lossless): raw FP16 W_raw -> FP32-accum cuBLAS -> FP32 WHT128 + svh!
            float* y_rot_f32 = out_fp32 ? y_f32
                : sb.alloc_typed<float>(static_cast<size_t>(M) * w.out_features);
            exl3_dispatch_bits(w.bits, [&]<int KB>() {
                exl3_dequant_wht_svh_f16_kernel<KB, false><<<dq_grid, 256, 0, stream>>>(
                    w.trellis, w.svh, w_eff, w.in_features, w.out_features, 0, 0, w.is_mcg());
            });
            cublasSetStream(g_exl3_prefill_cublas, stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(
                g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_features, M, w.in_features,
                &alpha,
                w_eff, CUDA_R_16F, w.in_features,
                x_rot, CUDA_R_16F, w.in_features,
                &beta,
                y_rot_f32, CUDA_R_32F, w.out_features,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            dim3 epi_grid(w.out_features >> 7, (M + 7) / 8);
            if (out_fp32) {
                exl3_wht128_svh_f32_epilogue_kernel<true><<<epi_grid, 256, 0, stream>>>(
                    y_rot_f32, w.svh, y_f32, nullptr, M, w.out_features);
            } else {
                exl3_wht128_svh_f32_epilogue_kernel<false><<<epi_grid, 256, 0, stream>>>(
                    y_rot_f32, w.svh, nullptr, y_f16, M, w.out_features);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }

        half* y_tmp = (ytmp_bytes > 0) ? sb.alloc_typed<half>(static_cast<size_t>(M) * w.out_features) : nullptr;
        exl3_dispatch_bits(w.bits, [&]<int KB>() {
            exl3_dequant_wht_svh_f16_kernel<KB, true><<<dq_grid, 256, 0, stream>>>(
                w.trellis, w.svh, w_eff, w.in_features, w.out_features, 0, 0, w.is_mcg());
        });

        cublasSetStream(g_exl3_prefill_cublas, stream);
        if (cublas_mode == 2) {
            const half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
            half* dst_h = out_fp32 ? y_tmp : y_f16;
            cublasGemmEx(
                g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_features, M, w.in_features,
                &alpha_h,
                w_eff, CUDA_R_16F, w.in_features,
                x_rot, CUDA_R_16F, w.in_features,
                &beta_h,
                dst_h, CUDA_R_16F, w.out_features,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (out_fp32) {
                const size_t n_tot = static_cast<size_t>(M) * w.out_features;
                exl3_f16_to_f32_vec_kernel<<<((n_tot + 3) / 4 + 255) / 256, 256, 0, stream>>>(
                    y_tmp, y_f32, n_tot);
            }
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(
                g_exl3_prefill_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.out_features, M, w.in_features,
                &alpha,
                w_eff, CUDA_R_16F, w.in_features,
                x_rot, CUDA_R_16F, w.in_features,
                &beta,
                out_fp32 ? static_cast<void*>(y_f32) : static_cast<void*>(y_f16),
                out_fp32 ? CUDA_R_32F : CUDA_R_16F, w.out_features,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    const half* x_rot = x;
    if (!input_prerotated) {
        auto* x_rot_buf = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
        launch_wht128_in_f16(x, w.suh, x_rot_buf, M, w.in_features, stream);
        x_rot = x_rot_buf;
    }

    const int n_blocks = w.out_features >> 7; // N / 128

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    static const int hip_db_mode = []() {
        const char* s = std::getenv("HF_EXL3_HIP_DB");
        return s ? std::atoi(s) : 128; // 0=legacy single-buf, 64=db BM=64, 128=db BM=128 (when M>=128)
    }();
    if (hip_db_mode > 0) {
        const bool use_bm128 = (hip_db_mode >= 128 && M >= 128);
        exl3_dispatch_bits(w.bits, [&]<int KB>() {
            if (use_bm128) {
                dim3 grid(n_blocks, (M + 127) / 128);
                if (out_fp32) exl3_prefill_gemm_hip_db_kernel<KB, 128, true><<<grid, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, w.is_mcg());
                else          exl3_prefill_gemm_hip_db_kernel<KB, 128, false><<<grid, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, w.is_mcg());
            } else {
                dim3 grid(n_blocks, (M + 63) / 64);
                if (out_fp32) exl3_prefill_gemm_hip_db_kernel<KB, 64, true><<<grid, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, w.is_mcg());
                else          exl3_prefill_gemm_hip_db_kernel<KB, 64, false><<<grid, 256, 0, stream>>>(
                    x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, w.is_mcg());
            }
        });
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
#endif

    // BM=64 uses 96 regs (2 CTAs/SM -> 2x occupancy over BM=128's 166 regs!) with 1-phase epilogue!
    // When n_blocks * m_blocks is small (e.g. TP4 MoE w1/w3 N=512..640 -> 4..5 CTAs vs 82 SMs!),
    // split along K into deterministic FP32 partials and reduce + WHT128 in one epilogue pass.
    const int m_blocks = (M + 63) / 64;
    const int k_tiles = w.in_features >> 6;
    static const bool allow_splitk = !(std::getenv("HF_EXL3_NO_SPLITK") && std::getenv("HF_EXL3_NO_SPLITK")[0] == '1');
    static const int splitk_max_ctas = []() {
        const char* s = std::getenv("HF_EXL3_SPLITK_MAX_CTAS");
        return (s && s[0] >= '1' && s[0] <= '9') ? std::atoi(s) : 64;
    }();
    int split_k = 1;
#if !defined(__HIP_PLATFORM_AMD__)
    if (allow_splitk && (n_blocks * m_blocks <= splitk_max_ctas) && k_tiles >= 16) {
        const int base_ctas = std::max(1, n_blocks * m_blocks);
        // BM=64 runs 2 CTAs/SM -> target up to 164 CTAs on 82-SM Ampere GPUs to avoid wave underutilization
        const int target_ctas = (base_ctas <= 24) ? 82 : 164;
        int want = std::min(16, (target_ctas + base_ctas - 1) / base_ctas);
        const size_t x_used = input_prerotated ? 0ULL : (static_cast<size_t>(M) * w.in_features * sizeof(half) + 4096ULL);
        const size_t one_p = static_cast<size_t>(M) * w.out_features * sizeof(float);
        while (want > 1 && (k_tiles < want * 2 || x_used + static_cast<size_t>(want) * one_p > (28ULL << 20))) {
            --want;
        }
        if (want >= 2) split_k = want;
    }
#endif
    float* sk_partials = (split_k > 1)
        ? sb.alloc_typed<float>(static_cast<size_t>(split_k) * M * w.out_features)
        : nullptr;
    dim3 grid(n_blocks, m_blocks, split_k);
    exl3_dispatch_bits(w.bits, [&]<int KB>() {
#if !defined(__HIP_PLATFORM_AMD__)
        if (split_k > 1) {
            exl3_prefill_gemm_142t_kernel<KB, 64, true, true><<<grid, 256, 0, stream>>>(
                x_rot, w.trellis, w.svh, sk_partials, nullptr, M, w.in_features, w.out_features, w.is_mcg());
            dim3 rgrid(n_blocks, (M + 7) / 8);
            if (out_fp32) exl3_splitk_reduce_wht128_kernel<true><<<rgrid, 256, 0, stream>>>(
                sk_partials, w.svh, y_f32, nullptr, M, w.out_features, split_k);
            else          exl3_splitk_reduce_wht128_kernel<false><<<rgrid, 256, 0, stream>>>(
                sk_partials, w.svh, nullptr, y_f16, M, w.out_features, split_k);
            return;
        }
#endif
        if (out_fp32) exl3_prefill_gemm_142t_kernel<KB, 64, true, false><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features, w.is_mcg());
        else          exl3_prefill_gemm_142t_kernel<KB, 64, false, false><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features, w.is_mcg());
    });
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2. Batched Grouped MoE Prefill (M > 8):
//    Zero host-device syncs! Reads each active 4-bpw expert ONCE for up to 16
//    grouped tokens per CTA, fuses gate+up+SiLU+mul+down_suh+WHT128 in 1 kernel,
//    and dispatches 6-bpw Shared Expert through the 142-TFLOPS Regime B GEMM!
// ============================================================================
struct MoEPrefillTask {
    int16_t expert_id;
    int16_t count;  // 1..16
    int32_t offset; // start index into sorted_tok / sorted_w / x_rot arrays
};

// Fast Tensor-Core Router + Shared-Gate GEMM for M > 8:
//   router_logits[M, 256] = x[M, 2048] @ router_gate[256, 2048]^T
//   shared_scale[M]       = sigmoid(x[M, 2048] @ shared_expert_gate[1, 2048]^T)
// Grid: (256/32 = 8 + 1 shared CTA, (M+15)/16) or tiled FP16 GEMM (BM=32, BN=32, BK=64)
__global__ __launch_bounds__(256)
void moe_prefill_router_gemm_kernel(
    const half* __restrict__ x,                  // [M, 2048]
    const half* __restrict__ router_gate,        // [256, 2048]
    const half* __restrict__ shared_expert_gate, // [1, 2048]
    float* __restrict__ router_logits,           // [M, 256]
    float* __restrict__ shared_scale,            // [M]
    int M
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE; // 2048
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 8) {
        // Shared expert gate scalar dot for tokens in this blockIdx.y tile (up to 32 tokens)
        const int m = blockIdx.y * 32 + warp;
        for (int tm = m; tm < min(M, (blockIdx.y + 1) * 32); tm += 8) {
            float acc = 0.0f;
            for (int c = lane * 8; c < K; c += 256) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tm) * K + c));
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(shared_expert_gate + c));
                float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
                float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
                acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
                acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
                acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
                acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) shared_scale[tm] = 1.0f / (1.0f + expf(-acc));
        }
        return;
    }

    // Tensor-Core FP32-accum GEMM: BM=32, BN=32, BK=64 (8 warps = 2 along M x 4 along N -> 16x8/warp!)
    const int bn = blockIdx.x * 32;
    const int bm = blockIdx.y * 32;
    const int wm = warp >> 2;   // 0..1
    const int wn = warp & 3;    // 0..3
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    __shared__ half sA[32][72];
    __shared__ half sB[32][72];

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    // Native 16x16x16 WMMA: 8 warps = 2x2 output tiles (16x16 each) x 2 K-split halves (0 shuffles!)
    const int tile = warp >> 1; // 0..3
    const int wk   = warp & 1;  // 0..1 (K half)
    const int wm_w = tile >> 1; // 0..1
    const int wn_w = tile & 1;  // 0..1
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = 0; kb < K; kb += 64) {
        const int r = tid >> 3;       // 0..31
        const int c = (tid & 7) << 3; // 0..56
        uint4 va = (bm + r < M)
            ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(bm + r) * K + kb + c))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = __ldg(reinterpret_cast<const uint4*>(router_gate + static_cast<size_t>(bn + r) * K + kb + c));
        *reinterpret_cast<uint4*>(&sA[r][c]) = va;
        *reinterpret_cast<uint4*>(&sB[r][c]) = vb;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = (wk * 2 + ks) * 16;
            const wmma_hv_t fa = ld_wmma_hv(&sA[wm_w * 16 + l16][k_base], hi);
            const wmma_hv_t fb = ld_wmma_hv(&sB[wn_w * 16 + l16][k_base], hi);
            wacc = wmma_f16_f32_16x16x16(fa, fb, wacc);
        }
        __syncthreads();
    }

    __shared__ float sC[4][16][16];
    if (wk == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sC[tile][wmma_acc_row(i, hi)][l16] = wacc[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        const int col = bn + wn_w * 16 + l16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_loc = wmma_acc_row(i, hi);
            const int row = bm + wm_w * 16 + r_loc;
            if (row < M) {
                router_logits[static_cast<size_t>(row) * 256 + col] = wacc[i] + sC[tile][r_loc][l16];
            }
        }
    }
#else
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb = 0; kb < K; kb += 64) {
        // 32x64 = 256 uint4 -> 1 uint4/thread for A and 1 uint4/thread for B!
        const int r = tid >> 3;       // 0..31
        const int c = (tid & 7) << 3; // 0..56
        uint4 va = (bm + r < M)
            ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(bm + r) * K + kb + c))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = __ldg(reinterpret_cast<const uint4*>(router_gate + static_cast<size_t>(bn + r) * K + kb + c));
        *reinterpret_cast<uint4*>(&sA[r][c]) = va;
        *reinterpret_cast<uint4*>(&sB[r][c]) = vb;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + t * 2;
            const int k1 = k0 + 8;
            const int ar0 = wm * 16 + g;
            const int ar1 = ar0 + 8;
            const int br  = wn * 8 + g;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar0][k0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar1][k0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar0][k1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar1][k1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[br][k0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[br][k1]);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int r0 = bm + wm * 16 + g;
    const int r1 = r0 + 8;
    const int c0 = bn + wn * 8 + t * 2;
    if (r0 < M) {
        router_logits[static_cast<size_t>(r0) * 256 + c0]     = d0;
        router_logits[static_cast<size_t>(r0) * 256 + c0 + 1] = d1;
    }
    if (r1 < M) {
        router_logits[static_cast<size_t>(r1) * 256 + c0]     = d2;
        router_logits[static_cast<size_t>(r1) * 256 + c0 + 1] = d3;
    }
#endif
}

// Per-token parallel warp-reduced Top-8-before-expf softmax + expert histogram (20x faster than serial!)
__global__ __launch_bounds__(256)
void moe_prefill_topk_hist_kernel(
    const float* __restrict__ router_logits, // [M, 256]
    int32_t* __restrict__ topk_ids,          // [M, 8]
    float* __restrict__ topk_weights,        // [M, 8]
    int32_t* __restrict__ expert_counts,     // [256]
    float* __restrict__ /*out_f32*/,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_v = router_logits[static_cast<size_t>(m) * 256 + tid];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0]; int gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            s_ids[k] = gi;
            s_vals[k] = gv;
        }
        __syncthreads();
        if (tid == s_ids[k]) my_v = -1e30f;
    }

    if (tid == 0) {
        const float max_v = s_vals[0];
        float sum_e = 0.0f;
        float w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = expf(s_vals[k] - max_v);
            sum_e += w[k];
        }
        const float inv_s = 1.0f / sum_e;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_ids[m * 8 + k] = s_ids[k];
            topk_weights[m * 8 + k] = w[k] * inv_s;
            atomicAdd(&expert_counts[s_ids[k]], 1);
        }
    }
}

// Single-CTA exclusive scan + task list builder (splits each active expert into <=tile_m tiles!)
__global__ __launch_bounds__(256)
void moe_prefill_build_tasks_kernel(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ expert_offsets,      // [257]
    int32_t* __restrict__ expert_cursors,      // [256] zeroed here
    MoEPrefillTask* __restrict__ tasks,        // [max_tasks]
    int32_t* __restrict__ num_tasks_out,
    int tile_m = 32
) {
    const int tid = threadIdx.x; // 0..255
    expert_cursors[tid] = 0;
    if (tid == 0) {
        int off = 0;
        int ntasks = 0;
        for (int e = 0; e < 256; ++e) {
            int cnt = expert_counts[e];
            expert_offsets[e] = off;
            int rem = cnt;
            int cur = off;
            while (rem > 0) {
                int take = (rem > tile_m) ? tile_m : rem;
                tasks[ntasks++] = MoEPrefillTask{
                    static_cast<int16_t>(e),
                    static_cast<int16_t>(take),
                    cur
                };
                cur += take;
                rem -= take;
            }
            off += cnt;
        }
        expert_offsets[256] = off;
        *num_tasks_out = ntasks;
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_scatter_pairs_kernel(
    const int32_t* __restrict__ topk_ids,     // [M * 8]
    const float* __restrict__ topk_weights,   // [M * 8]
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok,         // [M * 8]
    int32_t* __restrict__ sorted_pair_idx,    // [M * 8] original m*8 + k_slot for deterministic reduce!
    float* __restrict__ sorted_w,             // [M * 8]
    int total_pairs
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    const int pos = expert_offsets[e] + atomicAdd(&expert_cursors[e], 1);
    sorted_tok[pos]      = i >> 3; // m = i / 8
    sorted_pair_idx[pos] = i;      // m * 8 + k_slot
    sorted_w[pos]        = topk_weights[i];
}

// Fused Gather x[sorted_tok] and apply BOTH gate_suh[e] + up_suh[e] WHT-128 in ONE pass (2x less x DRAM reads!)
// Grid: (max_tasks)
__global__ __launch_bounds__(256)
void moe_prefill_gather_rotate_fused_kernel(
    const half* __restrict__ x,                // [M, 2048]
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_tok,
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    half* __restrict__ x_gate_rot,             // [M * 8, 2048]
    half* __restrict__ x_up_rot                // [M * 8, 2048]
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const half* gsuh_e = gate_suh + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;
    const half* usuh_e = up_suh   + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        const int kb = warp + bi * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gsuh_e + col));
        const uint2 usv = __ldg(reinterpret_cast<const uint2*>(usuh_e + col));
        const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
        const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);

        for (int ti = 0; ti < tk.count; ++ti) {
            const int pair_pos = tk.offset + ti;
            const int m = sorted_tok[pair_pos];
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
            const half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
            const half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
            {
                half2 p0 = __hmul2(x0, gs0), p1 = __hmul2(x1, gs1);
                float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
                wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                half2 o0 = __floats2half2_rn(v0, v1), o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(x_gate_rot + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
            }
            {
                half2 p0 = __hmul2(x0, us0), p1 = __hmul2(x1, us1);
                float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
                wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                half2 o0 = __floats2half2_rn(v0, v1), o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(x_up_rot + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
            }
        }
    }
}

// Grouped 4-bpw Gate + Up + WHT128 + svh + SiLU*Up + down_suh + WHT128 in ONE SINGLE KERNEL!
// Templated TILE_M (32 or 64): TILE_M=64 cuts 4-bpw trellis DRAM + dequant by ~2x on 2048-token prefill!
// Grid: (max_tasks, 4) where blockIdx.y = 0..3 selects the 128-col block of N=512!
template <int TILE_M, int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_gate_up_swiglu_t_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const half* __restrict__ x_gate_rot,       // [M*8, 2048]
    const half* __restrict__ x_up_rot,         // [M*8, 2048]
    const uint16_t* __restrict__ gate_trellis, // [256, 128, 32, 16*BITS]
    const uint16_t* __restrict__ up_trellis,   // [256, 128, 32, 16*BITS]
    const half* __restrict__ gate_svh,         // [256, 512]
    const half* __restrict__ up_svh,           // [256, 512]
    const half* __restrict__ down_suh,         // [256, 512]
    half* __restrict__ h_down_rot,             // [M*8, 512] pre-rotated for down_proj!
    size_t gate_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false
) {
    static_assert(TILE_M == 32 || TILE_M == 64, "TILE_M must be 32 or 64");
    constexpr int MAX_C = TILE_M / 8;      // 4 or 8
    constexpr int LD_PASSES = TILE_M / 32; // 1 or 2
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;      // 1..TILE_M
    const int off = tk.offset;
    const int nb128 = blockIdx.x;  // 0..3

    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..31
    constexpr int N_TILES = ModelConfig::MOE_INTERMEDIATE >> 4; // 32
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::HIDDEN_SIZE / BK; // 32
    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
        struct {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            half xg[1][TILE_M][STRIDE_K]; // single-buffered on HIP (cp_async is sync) -> fits ping-pong s_w inside 32 KiB!
            half xu[1][TILE_M][STRIDE_K];
            uint32_t s_w[8][2][16][12];   // 12 KiB ping-pong per-warp LDS transpose (wg -> [0], wu -> [1])
#else
            half xg[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64)
            half xu[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64) -> 36.8 KiB total for 64!
#endif
        } st;
        struct {
            float g[32][128]; // 16 KiB
            float u[32][128]; // 16 KiB -> 32 KiB total (reused in 1 or 2 epilogue passes!)
        } ep;
    };
    __shared__ SharedMem smem;

    const uint32_t* g_tr = reinterpret_cast<const uint32_t*>(
        gate_trellis + static_cast<size_t>(e) * gate_trellis_stride) + n_tile * TILE_U32;
    const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(
        up_trellis + static_cast<size_t>(e) * up_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* xg_base = x_gate_rot + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const half* xu_base = x_up_rot   + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const int n_chunks8 = (cnt + 7) >> 3; // 1..MAX_C

    const int ld_r = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 3;  // 0, 8, ..., 56

    auto issue_stage = [&](int stage, int kb) {
        #pragma unroll
        for (int lp = 0; lp < LD_PASSES; ++lp) {
            const int rr = lp * 32 + ld_r;
            const bool v = (rr < cnt);
            const half* gptr = v ? (xg_base + static_cast<size_t>(rr) * ModelConfig::HIDDEN_SIZE + kb + ld_c) : xg_base;
            const half* uptr = v ? (xu_base + static_cast<size_t>(rr) * ModelConfig::HIDDEN_SIZE + kb + ld_c) : xu_base;
            cp_async_cg_16_z(&smem.st.xg[stage][rr][ld_c], gptr, v);
            cp_async_cg_16_z(&smem.st.xu[stage][rr][ld_c], uptr, v);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    constexpr int W_CHUNKS = TILE_M / 16; // 2 (32) or 4 (64)
    const int n_chunks16 = (cnt + 15) >> 4;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wgd[W_CHUNKS];
    wmma_fv8_t wud[W_CHUNKS];
    #pragma unroll
    for (int c = 0; c < W_CHUNKS; ++c) {
        wgd[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wud[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            issue_stage(0, step * BK);
            cp_async_wait<0>();
            __syncthreads();
        }

        if (BITS == 4 && !is_mcg) {
            (void)m5; (void)m6;
            uint32_t gw_buf[4] = {
                __ldg(g_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 3 * KT_STRIDE_U32 + lane)
            };
            uint32_t uw_buf[4] = {
                __ldg(u_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 3 * KT_STRIDE_U32 + lane)
            };
            g_tr += 4 * KT_STRIDE_U32;
            u_tr += 4 * KT_STRIDE_U32;

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(gw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wgd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][c * 16 + l16][k_base], hi), wg, wgd[c]);
                    }
                }

                dq8_mul1_4bit_reg_mma_a(uw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wud[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][c * 16 + l16][k_base], hi), wu, wud[c]);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_exl3_bits_mma_a_cb<BITS>(g_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                g_tr += KT_STRIDE_U32;
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wgd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][c * 16 + l16][k_base], hi), wg, wgd[c]);
                    }
                }

                dq8_exl3_bits_mma_a_cb<BITS>(u_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                u_tr += KT_STRIDE_U32;
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wud[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][c * 16 + l16][k_base], hi), wu, wud[c]);
                    }
                }
            }
        }

        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        const int n_col = warp * 16 + l16;
        #pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int c = ep_p * 2 + lc;
            if (c < n_chunks16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = lc * 16 + wmma_acc_row(i, hi);
                    if (r_loc < r_cnt) {
                        smem.ep.g[r_loc][n_col] = wgd[c][i];
                        smem.ep.u[r_loc][n_col] = wud[c][i];
                    }
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
            float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
            wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
            wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

            auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
                float g = gv * gsv_f;
                float u = uv * usv_f;
                return __float2half((g / (1.0f + __expf(-g))) * u);
            };
            half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
            half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
            half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
            half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

            float d0 = __half2float(__hmul(h0, __low2half(ds0)));
            float d1 = __half2float(__hmul(h1, __high2half(ds0)));
            float d2 = __half2float(__hmul(h2, __low2half(ds1)));
            float d3 = __half2float(__hmul(h3, __high2half(ds1)));
            wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            half2 o0 = __floats2half2_rn(d0, d1);
            half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r_base + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#else
    float gd[MAX_C][4], ud[MAX_C][4];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        gd[c][0] = 0.0f; gd[c][1] = 0.0f; gd[c][2] = 0.0f; gd[c][3] = 0.0f;
        ud[c][0] = 0.0f; ud[c][1] = 0.0f; ud[c][2] = 0.0f; ud[c][3] = 0.0f;
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            issue_stage(nxt, (step + 1) * BK);
        }

        uint32_t gh01[MAX_C], gh23[MAX_C], uh01[MAX_C], uh23[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            gh01[c] = 0u; gh23[c] = 0u; uh01[c] = 0u; uh23[c] = 0u;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;

            uint32_t a0, a1, a2, a3;
            dq8_exl3_bits_mma_a_cb<BITS>(g_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            g_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(gh01[c], gh23[c], a0, a1, a2, a3, b0, b1);
                }
            }

            dq8_exl3_bits_mma_a_cb<BITS>(u_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            u_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(uh01[c], uh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < n_chunks8) {
                float2 gf01 = __half22float2(*reinterpret_cast<const half2*>(&gh01[c]));
                float2 gf23 = __half22float2(*reinterpret_cast<const half2*>(&gh23[c]));
                gd[c][0] += gf01.x; gd[c][1] += gf01.y; gd[c][2] += gf23.x; gd[c][3] += gf23.y;
                float2 uf01 = __half22float2(*reinterpret_cast<const half2*>(&uh01[c]));
                float2 uf23 = __half22float2(*reinterpret_cast<const half2*>(&uh23[c]));
                ud[c][0] += uf01.x; ud[c][1] += uf01.y; ud[c][2] += uf23.x; ud[c][3] += uf23.y;
            }
        }

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        #pragma unroll
        for (int lc = 0; lc < 4; ++lc) {
            const int c = ep_p * 4 + lc;
            if (c < n_chunks8) {
                if (lc * 8 + m0 < r_cnt) {
                    smem.ep.g[lc * 8 + m0][n_lo] = gd[c][0]; smem.ep.g[lc * 8 + m0][n_hi] = gd[c][2];
                    smem.ep.u[lc * 8 + m0][n_lo] = ud[c][0]; smem.ep.u[lc * 8 + m0][n_hi] = ud[c][2];
                }
                if (lc * 8 + m1 < r_cnt) {
                    smem.ep.g[lc * 8 + m1][n_lo] = gd[c][1]; smem.ep.g[lc * 8 + m1][n_hi] = gd[c][3];
                    smem.ep.u[lc * 8 + m1][n_lo] = ud[c][1]; smem.ep.u[lc * 8 + m1][n_hi] = ud[c][3];
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
            float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
            wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
            wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

            auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
                float g = gv * gsv_f;
                float u = uv * usv_f;
                return __float2half((g / (1.0f + __expf(-g))) * u);
            };
            half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
            half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
            half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
            half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

            float d0 = __half2float(__hmul(h0, __low2half(ds0)));
            float d1 = __half2float(__hmul(h1, __high2half(ds0)));
            float d2 = __half2float(__hmul(h2, __low2half(ds1)));
            float d3 = __half2float(__hmul(h3, __high2half(ds1)));
            wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            half2 o0 = __floats2half2_rn(d0, d1);
            half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r_base + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#endif
}

template <int TILE_M, int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_down_store_t_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_pair_idx,
    const float* __restrict__ sorted_w,
    const half* __restrict__ h_down_rot,       // [M*8, 512]
    const uint16_t* __restrict__ down_trellis, // [256, 32, 128, 16*BITS]
    const half* __restrict__ down_svh,         // [256, 2048]
    half* __restrict__ pair_out_f16,           // [M, 8, 2048] FP16
    size_t down_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false
) {
    static_assert(TILE_M == 32 || TILE_M == 64, "TILE_M must be 32 or 64");
    constexpr int MAX_C = TILE_M / 8;
    constexpr int LD_PASSES = TILE_M / 32;
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;
    const int off = tk.offset;
    const int nb128 = blockIdx.x; // 0..15

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..127
    constexpr int N_TILES = ModelConfig::HIDDEN_SIZE >> 4; // 128
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::MOE_INTERMEDIATE / BK; // 8
    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        struct {
            half h[1][TILE_M][STRIDE_K]; // single-buffered on HIP -> 21.5 KiB max (3 CTAs/WGP on 64 KiB LDS)
            uint32_t s_w[8][2][16][12];
        } st;
#else
        half h[2][TILE_M][STRIDE_K]; // 9.2 KiB (32) or 18.4 KiB (64)
#endif
        float d[32][128];            // 16 KiB (reused in 1 or 2 epilogue passes!)
    };
    __shared__ SharedMem smem;

    const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(e) * down_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* h_base = h_down_rot + static_cast<size_t>(off) * ModelConfig::MOE_INTERMEDIATE;
    const int n_chunks8 = (cnt + 7) >> 3;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) << 3;

    auto issue_stage = [&](int stage, int kb) {
        #pragma unroll
        for (int lp = 0; lp < LD_PASSES; ++lp) {
            const int rr = lp * 32 + ld_r;
            const bool v = (rr < cnt);
            const half* hptr = v ? (h_base + static_cast<size_t>(rr) * ModelConfig::MOE_INTERMEDIATE + kb + ld_c) : h_base;
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            cp_async_cg_16_z(&smem.st.h[stage][rr][ld_c], hptr, v);
#else
            cp_async_cg_16_z(&smem.h[stage][rr][ld_c], hptr, v);
#endif
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    constexpr int W_CHUNKS = TILE_M / 16; // 2 (32) or 4 (64)
    const int n_chunks16 = (cnt + 15) >> 4;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wd[W_CHUNKS];
    #pragma unroll
    for (int c = 0; c < W_CHUNKS; ++c) {
        wd[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            issue_stage(0, step * BK);
            cp_async_wait<0>();
            __syncthreads();
        }

        if (BITS == 4 && !is_mcg) {
            (void)m5; (void)m6;
            uint32_t dw_buf[4] = {
                __ldg(d_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 3 * KT_STRIDE_U32 + lane)
            };
            d_tr += 4 * KT_STRIDE_U32;

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(dw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);

                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][c * 16 + l16][k_base], hi), wmat, wd[c]);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_exl3_bits_mma_a_cb<BITS>(d_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                d_tr += KT_STRIDE_U32;
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);

                #pragma unroll
                for (int c = 0; c < W_CHUNKS; ++c) {
                    if (c < n_chunks16) {
                        wd[c] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][c * 16 + l16][k_base], hi), wmat, wd[c]);
                    }
                }
            }
        }

        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        const int n_col = warp * 16 + l16;
        #pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int c = ep_p * 2 + lc;
            if (c < n_chunks16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = lc * 16 + wmma_acc_row(i, hi);
                    if (r_loc < r_cnt) smem.d[r_loc][n_col] = wd[c][i];
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
            wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
            const float w = sorted_w[off + r_base + r];
            const int pair_idx = sorted_pair_idx[off + r_base + r];
            uint2 ov;
            half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
            half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#else
    float d[MAX_C][4];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        d[c][0] = 0.0f; d[c][1] = 0.0f; d[c][2] = 0.0f; d[c][3] = 0.0f;
    }

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            issue_stage(nxt, (step + 1) * BK);
        }

        uint32_t dh01[MAX_C], dh23[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) { dh01[c] = 0u; dh23[c] = 0u; }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;
            uint32_t a0, a1, a2, a3;
            dq8_exl3_bits_mma_a_cb<BITS>(d_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            d_tr += KT_STRIDE_U32;

            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(dh01[c], dh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < n_chunks8) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&dh01[c]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&dh23[c]));
                d[c][0] += f01.x; d[c][1] += f01.y; d[c][2] += f23.x; d[c][3] += f23.y;
            }
        }

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    #pragma unroll
    for (int ep_p = 0; ep_p < LD_PASSES; ++ep_p) {
        const int r_base = ep_p * 32;
        if (r_base >= cnt) break;
        const int r_cnt = min(32, cnt - r_base);
        #pragma unroll
        for (int lc = 0; lc < 4; ++lc) {
            const int c = ep_p * 4 + lc;
            if (c < n_chunks8) {
                if (lc * 8 + m0 < r_cnt) { smem.d[lc * 8 + m0][n_lo] = d[c][0]; smem.d[lc * 8 + m0][n_hi] = d[c][2]; }
                if (lc * 8 + m1 < r_cnt) { smem.d[lc * 8 + m1][n_lo] = d[c][1]; smem.d[lc * 8 + m1][n_hi] = d[c][3]; }
            }
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 8) {
            float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
            wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
            const float w = sorted_w[off + r_base + r];
            const int pair_idx = sorted_pair_idx[off + r_base + r];
            uint2 ov;
            half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
            half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
        }
        if (ep_p + 1 < LD_PASSES) __syncthreads();
    }
#endif
}

// Gather x[sorted_tok] and apply gate_suh[e] + up_suh[e] WHT-128 for all <=16 tokens in a task!
// Grid: (max_tasks, 2) where blockIdx.y==0 -> gate_rot, blockIdx.y==1 -> up_rot
__global__ __launch_bounds__(256)
void moe_prefill_gather_rotate_kernel(
    const half* __restrict__ x,                // [M, 2048]
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_tok,
    const half* __restrict__ gate_suh,         // [256, 2048]
    const half* __restrict__ up_suh,           // [256, 2048]
    half* __restrict__ x_gate_rot,             // [M * 8, 2048]
    half* __restrict__ x_up_rot                // [M * 8, 2048]
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const bool is_up = (blockIdx.y == 1);
    const half* suh_e = (is_up ? up_suh : gate_suh) + static_cast<size_t>(tk.expert_id) * ModelConfig::HIDDEN_SIZE;
    half* dst_base    = is_up ? x_up_rot : x_gate_rot;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    // 16 WHT-128 blocks cover K=2048 -> 2 blocks per warp, cached in registers across all tk.count tokens!
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        const int kb = warp + bi * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_e + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

        for (int ti = 0; ti < tk.count; ++ti) {
            const int pair_pos = tk.offset + ti;
            const int m = sorted_tok[pair_pos];
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + col));
            half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x), s0);
            half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y), s1);
            float v0 = __low2float(p0), v1 = __high2float(p0), v2 = __low2float(p1), v3 = __high2float(p1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            uint2 ov;
            half2 o0 = __floats2half2_rn(v0, v1);
            half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(pair_pos) * ModelConfig::HIDDEN_SIZE + col) = ov;
        }
    }
}

// Grouped 4-bpw Gate + Up + WHT128 + svh + SiLU*Up + down_suh + WHT128 in ONE SINGLE KERNEL!
// Upgraded with 2-stage cp.async Smem staging (18.4 KiB overlaid on 32 KiB epilogue -> ZERO extra Smem,
// 64x less activation cache-line traffic!) + GA102 FULL-RATE 142-TFLOPS FP16-accum MMA!
// Grid: (max_tasks, 4) where blockIdx.y = 0..3 selects the 128-col block of N=512!
template <int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_gate_up_swiglu_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const half* __restrict__ x_gate_rot,       // [M*8, 2048]
    const half* __restrict__ x_up_rot,         // [M*8, 2048]
    const uint16_t* __restrict__ gate_trellis, // [256, 128, 32, 16*BITS]
    const uint16_t* __restrict__ up_trellis,   // [256, 128, 32, 16*BITS]
    const half* __restrict__ gate_svh,         // [256, 512]
    const half* __restrict__ up_svh,           // [256, 512]
    const half* __restrict__ down_suh,         // [256, 512]
    half* __restrict__ h_down_rot,             // [M*8, 512] pre-rotated for down_proj!
    size_t gate_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    size_t up_trellis_stride   = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false,
    const int32_t* __restrict__ d_expert_slot_map = nullptr
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int tr_idx = (d_expert_slot_map != nullptr) ? d_expert_slot_map[e] : e;
    if (tr_idx < 0) return;
    const int cnt = tk.count;      // 1..32
    const int off = tk.offset;
    const int nb128 = blockIdx.x;  // 0..3

    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..31
    constexpr int N_TILES = ModelConfig::MOE_INTERMEDIATE >> 4; // 32
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16B-aligned + ZERO Smem bank conflicts!)
    constexpr int NUM_STEPS = ModelConfig::HIDDEN_SIZE / BK; // 32
    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
        struct {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
            half xg[1][32][STRIDE_K];    // 4,608 B
            half xu[1][32][STRIDE_K];    // 4,608 B
            uint32_t s_w[8][2][16][12];  // 12,288 B -> 21.5 KiB (fits inside 32 KiB epilogue union!)
#else
            half xg[2][32][STRIDE_K]; // 9,216 B
            half xu[2][32][STRIDE_K]; // 9,216 B -> 18.4 KiB total!
#endif
        } st;
        struct {
            float g[32][128]; // 16 KiB
            float u[32][128]; // 16 KiB -> 32 KiB total (3 CTAs/SM!)
        } ep;
    };
    __shared__ SharedMem smem;

    const uint32_t* g_tr = reinterpret_cast<const uint32_t*>(
        gate_trellis + static_cast<size_t>(tr_idx) * gate_trellis_stride) + n_tile * TILE_U32;
    const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(
        up_trellis + static_cast<size_t>(tr_idx) * up_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* xg_base = x_gate_rot + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const half* xu_base = x_up_rot   + static_cast<size_t>(off) * ModelConfig::HIDDEN_SIZE;
    const int n_chunks8 = (cnt + 7) >> 3; // 1..4

    // 32 x 64 / 8 = 256 uint4 -> EXACTLY 1 cp.async per thread for xg and 1 for xu!
    const int ld_r = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 3;  // 0, 8, ..., 56
    const bool ld_valid = (ld_r < cnt);
    const half* xg_ld = ld_valid ? (xg_base + static_cast<size_t>(ld_r) * ModelConfig::HIDDEN_SIZE + ld_c) : xg_base;
    const half* xu_ld = ld_valid ? (xu_base + static_cast<size_t>(ld_r) * ModelConfig::HIDDEN_SIZE + ld_c) : xu_base;

    // Prologue: async-load step 0 into stage 0
    cp_async_cg_16_z(&smem.st.xg[0][ld_r][ld_c], xg_ld, ld_valid);
    cp_async_cg_16_z(&smem.st.xu[0][ld_r][ld_c], xu_ld, ld_valid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wgd[2], wud[2];
    wgd[0] = wmma_fv8_t{0,0,0,0,0,0,0,0}; wgd[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    wud[0] = wmma_fv8_t{0,0,0,0,0,0,0,0}; wud[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    float gd[4][4] = {{0}}, ud[4][4] = {{0}};
#endif

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            const int kb_cur = step * BK;
            cp_async_cg_16_z(&smem.st.xg[0][ld_r][ld_c], xg_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_cg_16_z(&smem.st.xu[0][ld_r][ld_c], xu_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
        if (BITS == 4 && !is_mcg) {
            (void)m5; (void)m6;
            uint32_t gw_buf[4] = {
                __ldg(g_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(g_tr + 3 * KT_STRIDE_U32 + lane)
            };
            uint32_t uw_buf[4] = {
                __ldg(u_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(u_tr + 3 * KT_STRIDE_U32 + lane)
            };
            g_tr += 4 * KT_STRIDE_U32;
            u_tr += 4 * KT_STRIDE_U32;
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(gw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                wgd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][l16][k_base], hi), wg, wgd[0]);
                if (cnt > 16) {
                    wgd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][16 + l16][k_base], hi), wg, wgd[1]);
                }

                dq8_mul1_4bit_reg_mma_a(uw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                wud[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][l16][k_base], hi), wu, wud[0]);
                if (cnt > 16) {
                    wud[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][16 + l16][k_base], hi), wu, wud[1]);
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;

                uint32_t a0, a1, a2, a3;
                dq8_exl3_bits_mma_a_cb<BITS>(g_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                g_tr += KT_STRIDE_U32;
                const wmma_hv_t wg = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][0]);
                wgd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][l16][k_base], hi), wg, wgd[0]);
                if (cnt > 16) {
                    wgd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[0][16 + l16][k_base], hi), wg, wgd[1]);
                }

                dq8_exl3_bits_mma_a_cb<BITS>(u_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                u_tr += KT_STRIDE_U32;
                const wmma_hv_t wu = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][1]);
                wud[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][l16][k_base], hi), wu, wud[0]);
                if (cnt > 16) {
                    wud[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[0][16 + l16][k_base], hi), wu, wud[1]);
                }
            }
        }
        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
#else
    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.st.xg[nxt][ld_r][ld_c], xg_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_cg_16_z(&smem.st.xu[nxt][ld_r][ld_c], xu_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }
        // Full-rate GA102 142-TFLOPS FP16-accum MMA over BK=64 (4 ks steps), then FP32 promote!
        uint32_t gh01[4] = {0u, 0u, 0u, 0u}, gh23[4] = {0u, 0u, 0u, 0u};
        uint32_t uh01[4] = {0u, 0u, 0u, 0u}, uh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;

            uint32_t a0, a1, a2, a3;
            dq8_exl3_bits_mma_a_cb<BITS>(g_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            g_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(gh01[c], gh23[c], a0, a1, a2, a3, b0, b1);
                }
            }

            dq8_exl3_bits_mma_a_cb<BITS>(u_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            u_tr += KT_STRIDE_U32;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xu[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(uh01[c], uh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks8) {
                float2 gf01 = __half22float2(*reinterpret_cast<const half2*>(&gh01[c]));
                float2 gf23 = __half22float2(*reinterpret_cast<const half2*>(&gh23[c]));
                gd[c][0] += gf01.x; gd[c][1] += gf01.y; gd[c][2] += gf23.x; gd[c][3] += gf23.y;
                float2 uf01 = __half22float2(*reinterpret_cast<const half2*>(&uh01[c]));
                float2 uf23 = __half22float2(*reinterpret_cast<const half2*>(&uh23[c]));
                ud[c][0] += uf01.x; ud[c][1] += uf01.y; ud[c][2] += uf23.x; ud[c][3] += uf23.y;
            }
        }
        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#endif
    __syncthreads(); // ensure stage reads finished before reusing smem.ep!

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int n_col = warp * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wmma_acc_row(i, hi);
        if (r0 < cnt) {
            smem.ep.g[r0][n_col] = wgd[0][i];
            smem.ep.u[r0][n_col] = wud[0][i];
        }
        if (cnt > 16) {
            const int r1 = 16 + r0;
            if (r1 < cnt) {
                smem.ep.g[r1][n_col] = wgd[1][i];
                smem.ep.u[r1][n_col] = wud[1][i];
            }
        }
    }
#else
    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks8) {
            if (c * 8 + m0 < cnt) {
                smem.ep.g[c * 8 + m0][n_lo] = gd[c][0]; smem.ep.g[c * 8 + m0][n_hi] = gd[c][2];
                smem.ep.u[c * 8 + m0][n_lo] = ud[c][0]; smem.ep.u[c * 8 + m0][n_hi] = ud[c][2];
            }
            if (c * 8 + m1 < cnt) {
                smem.ep.g[c * 8 + m1][n_lo] = gd[c][1]; smem.ep.g[c * 8 + m1][n_hi] = gd[c][3];
                smem.ep.u[c * 8 + m1][n_lo] = ud[c][1]; smem.ep.u[c * 8 + m1][n_hi] = ud[c][3];
            }
        }
    }
#endif
    __syncthreads();

    // Load svh & down_suh once per lane
    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gate_svh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 usv = __ldg(reinterpret_cast<const uint2*>(up_svh   + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(down_suh + static_cast<size_t>(e) * ModelConfig::MOE_INTERMEDIATE + g_col));

    const half2 gs0 = *reinterpret_cast<const half2*>(&gsv.x), gs1 = *reinterpret_cast<const half2*>(&gsv.y);
    const half2 us0 = *reinterpret_cast<const half2*>(&usv.x), us1 = *reinterpret_cast<const half2*>(&usv.y);
    const half2 ds0 = *reinterpret_cast<const half2*>(&dsu.x), ds1 = *reinterpret_cast<const half2*>(&dsu.y);

    for (int r = warp; r < cnt; r += 8) {
        float4 fg = *reinterpret_cast<const float4*>(&smem.ep.g[r][col4]);
        float4 fu = *reinterpret_cast<const float4*>(&smem.ep.u[r][col4]);
        wht128_warp_f32(fg.x, fg.y, fg.z, fg.w, lane);
        wht128_warp_f32(fu.x, fu.y, fu.z, fu.w, lane);

        auto swiglu_f16 = [](float gv, float gsv_f, float uv, float usv_f) -> half {
            float g = gv * gsv_f;
            float u = uv * usv_f;
            return __float2half((g / (1.0f + __expf(-g))) * u);
        };
        half h0 = swiglu_f16(fg.x, __low2float(gs0),  fu.x, __low2float(us0));
        half h1 = swiglu_f16(fg.y, __high2float(gs0), fu.y, __high2float(us0));
        half h2 = swiglu_f16(fg.z, __low2float(gs1),  fu.z, __low2float(us1));
        half h3 = swiglu_f16(fg.w, __high2float(gs1), fu.w, __high2float(us1));

        float d0 = __half2float(__hmul(h0, __low2half(ds0)));
        float d1 = __half2float(__hmul(h1, __high2half(ds0)));
        float d2 = __half2float(__hmul(h2, __low2half(ds1)));
        float d3 = __half2float(__hmul(h3, __high2half(ds1)));
        wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        half2 o0 = __floats2half2_rn(d0, d1);
        half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(h_down_rot + static_cast<size_t>(off + r) * ModelConfig::MOE_INTERMEDIATE + g_col) = ov;
    }
}

// Grouped 4-bpw Down + WHT128 + down_svh -> FP16 deterministic per-(tok, slot) buffer (2x less DRAM traffic!)
// Upgraded with 2-stage cp.async Smem staging (9.2 KiB overlaid on 16 KiB epilogue!) + 142-TFLOPS FP16-accum MMA!
// Grid: (max_tasks, 16) where blockIdx.y = 0..15 selects the 128-col block of N=2048!
template <int BITS = 4>
__global__ __launch_bounds__(256)
void moe_prefill_grouped_down_store_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_pair_idx,
    const float* __restrict__ sorted_w,
    const half* __restrict__ h_down_rot,       // [M*8, 512]
    const uint16_t* __restrict__ down_trellis, // [256, 32, 128, 16*BITS]
    const half* __restrict__ down_svh,         // [256, 2048]
    half* __restrict__ pair_out_f16,           // [M, 8, 2048] FP16 (halves DRAM traffic!)
    size_t down_trellis_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE,
    bool is_mcg                = false,
    const int32_t* __restrict__ d_expert_slot_map = nullptr
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int tr_idx = (d_expert_slot_map != nullptr) ? d_expert_slot_map[e] : e;
    if (tr_idx < 0) return;
    const int cnt = tk.count;
    const int off = tk.offset;
    const int nb128 = blockIdx.x; // 0..15

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0 = tid_in_g * 2;
    const int k_off1 = k_off0 + 8;

    const int n_tile = nb128 * 8 + warp; // 0..127
    constexpr int N_TILES = ModelConfig::HIDDEN_SIZE >> 4; // 128
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B
    constexpr int NUM_STEPS = ModelConfig::MOE_INTERMEDIATE / BK; // 8
    constexpr int TILE_U32 = exl3_tile_u32<BITS>();
    const Dq5LaneMeta m5(lane);
    const Dq6LaneMeta m6(lane);

    union SharedMem {
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        struct {
            half h[1][32][STRIDE_K];    // 4,608 B
            uint32_t s_w[8][2][16][12]; // 12,288 B -> 16.9 KiB (3 CTAs/WGP on 64 KiB LDS)
        } st;
#else
        half h[2][32][STRIDE_K]; // 9,216 B
#endif
        float d[32][128];        // 16,384 B (reused in epilogue!)
    };
    __shared__ SharedMem smem;

    const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(tr_idx) * down_trellis_stride) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* h_base = h_down_rot + static_cast<size_t>(off) * ModelConfig::MOE_INTERMEDIATE;
    const int n_chunks8 = (cnt + 7) >> 3;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) << 3;
    const bool ld_valid = (ld_r < cnt);
    const half* h_ld = ld_valid ? (h_base + static_cast<size_t>(ld_r) * ModelConfig::MOE_INTERMEDIATE + ld_c) : h_base;

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    cp_async_cg_16_z(&smem.st.h[0][ld_r][ld_c], h_ld, ld_valid);
#else
    cp_async_cg_16_z(&smem.h[0][ld_r][ld_c], h_ld, ld_valid);
#endif
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wd[2];
    wd[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    wd[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    for (int step = 0; step < NUM_STEPS; ++step) {
        if (step > 0) {
            const int kb_cur = step * BK;
            cp_async_cg_16_z(&smem.st.h[0][ld_r][ld_c], h_ld + (ld_valid ? kb_cur : 0), ld_valid);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
        if (BITS == 4 && !is_mcg) {
            (void)m5; (void)m6;
            uint32_t dw_buf[4] = {
                __ldg(d_tr + 0 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 1 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 2 * KT_STRIDE_U32 + lane),
                __ldg(d_tr + 3 * KT_STRIDE_U32 + lane)
            };
            d_tr += 4 * KT_STRIDE_U32;
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_mul1_4bit_reg_mma_a(dw_buf[ks], lane, a0, a1, a2, a3);
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);
                wd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][l16][k_base], hi), wmat, wd[0]);
                if (cnt > 16) {
                    wd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][16 + l16][k_base], hi), wmat, wd[1]);
                }
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a0, a1, a2, a3;
                dq8_exl3_bits_mma_a_cb<BITS>(d_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
                d_tr += KT_STRIDE_U32;
                const wmma_hv_t wmat = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane, smem.st.s_w[warp][ks & 1]);
                wd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][l16][k_base], hi), wmat, wd[0]);
                if (cnt > 16) {
                    wd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.h[0][16 + l16][k_base], hi), wmat, wd[1]);
                }
            }
        }
        if (step + 1 < NUM_STEPS) {
            __syncthreads();
        }
    }
#else
    float d[4][4] = {{0}};

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.h[nxt][ld_r][ld_c], h_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }
        uint32_t dh01[4] = {0u, 0u, 0u, 0u}, dh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;
            uint32_t a0, a1, a2, a3;
            dq8_exl3_bits_mma_a_cb<BITS>(d_tr, lane, m5, m6, is_mcg, a0, a1, a2, a3);
            d_tr += KT_STRIDE_U32;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.h[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(dh01[c], dh23[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks8) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&dh01[c]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&dh23[c]));
                d[c][0] += f01.x; d[c][1] += f01.y; d[c][2] += f23.x; d[c][3] += f23.y;
            }
        }
        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#endif
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int n_col = warp * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wmma_acc_row(i, hi);
        if (r0 < cnt) {
            smem.d[r0][n_col] = wd[0][i];
        }
        if (cnt > 16) {
            const int r1 = 16 + r0;
            if (r1 < cnt) {
                smem.d[r1][n_col] = wd[1][i];
            }
        }
    }
#else
    const int n_lo = warp * 16 + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks8) {
            if (c * 8 + m0 < cnt) { smem.d[c * 8 + m0][n_lo] = d[c][0]; smem.d[c * 8 + m0][n_hi] = d[c][2]; }
            if (c * 8 + m1 < cnt) { smem.d[c * 8 + m1][n_lo] = d[c][1]; smem.d[c * 8 + m1][n_hi] = d[c][3]; }
        }
    }
#endif
    __syncthreads();

    const int col4 = lane << 2;
    const int g_col = nb128 * 128 + col4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * ModelConfig::HIDDEN_SIZE + g_col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

    for (int r = warp; r < cnt; r += 8) {
        float4 f = *reinterpret_cast<const float4*>(&smem.d[r][col4]);
        wht128_warp_f32(f.x, f.y, f.z, f.w, lane);
        const float w = sorted_w[off + r];
        const int pair_idx = sorted_pair_idx[off + r]; // m * 8 + k_slot
        uint2 ov;
        half2 o0 = __floats2half2_rn(f.x * sv0 * w, f.y * sv1 * w);
        half2 o1 = __floats2half2_rn(f.z * sv2 * w, f.w * sv3 * w);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(pair_out_f16 + static_cast<size_t>(pair_idx) * ModelConfig::HIDDEN_SIZE + g_col) = ov;
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    half* __restrict__ out_f16,
    int total
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = gate_f32[i];
    out_f16[i] = __float2half((g / (1.0f + __expf(-g))) * up_f32[i]);
}

// Fused Shared-Expert SwiGLU + shared_down.suh + WHT-128 -> pre-rotated FP16 for exl3_prefill_gemm_142t_kernel!
// Grid: ((M + 1) / 2), Block: 256 (8 warps = 2 tokens x 4 WHT-128 blocks of SHARED_INTERMEDIATE=512)
__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_wht128_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const half* __restrict__ down_suh,
    half* __restrict__ out_rot_f16,
    int M
) {
    constexpr int K = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int m    = blockIdx.x * 2 + (warp >> 2);
    if (m >= M) return;
    const int col4 = ((warp & 3) << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col4;

    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate_f32 + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
    const uint2  sv = __ldg(reinterpret_cast<const uint2*>(down_suh + col4));
    const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = (gv.x / (1.0f + __expf(-gv.x))) * uv.x * __low2float(s0);
    float v1 = (gv.y / (1.0f + __expf(-gv.y))) * uv.y * __high2float(s0);
    float v2 = (gv.z / (1.0f + __expf(-gv.z))) * uv.z * __low2float(s1);
    float v3 = (gv.w / (1.0f + __expf(-gv.w))) * uv.w * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    half2 o0 = __floats2half2_rn(v0, v1);
    half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out_rot_f16 + off) = ov;
}

// Dual-output variant for Shared-Expert LoRA prefill: writes BOTH raw h_act FP16 (for down_A)
// and WHT-128 rotated (h_act * down_suh) FP16 (for EXL3 shared_down GEMM) in one pass!
__global__ __launch_bounds__(256)
void moe_prefill_shared_swiglu_wht128_dual_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const half* __restrict__ down_suh,
    half* __restrict__ out_raw_f16,
    half* __restrict__ out_rot_f16,
    int M
) {
    constexpr int K = ModelConfig::SHARED_INTERMEDIATE; // 512
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int m    = blockIdx.x * 2 + (warp >> 2);
    if (m >= M) return;
    const int col4 = ((warp & 3) << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col4;

    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate_f32 + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
    const float a0 = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    const float a1 = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    const float a2 = (gv.z / (1.0f + __expf(-gv.z))) * uv.z;
    const float a3 = (gv.w / (1.0f + __expf(-gv.w))) * uv.w;

    {
        uint2 av;
        const half2 ao0 = __floats2half2_rn(a0, a1);
        const half2 ao1 = __floats2half2_rn(a2, a3);
        av.x = *reinterpret_cast<const uint32_t*>(&ao0);
        av.y = *reinterpret_cast<const uint32_t*>(&ao1);
        *reinterpret_cast<uint2*>(out_raw_f16 + off) = av;
    }

    const uint2  sv = __ldg(reinterpret_cast<const uint2*>(down_suh + col4));
    const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = a0 * __low2float(s0);
    float v1 = a1 * __high2float(s0);
    float v2 = a2 * __low2float(s1);
    float v3 = a3 * __high2float(s1);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out_rot_f16 + off) = ov;
}

// 100% Deterministic FP32 reduction over the 8 routed FP16 slots + shared expert (ZERO atomicAdd!)
__global__ __launch_bounds__(256)
void moe_prefill_reduce8_plus_shared_kernel(
    const half* __restrict__ pair_out_f16,  // [M, 8, 2048] FP16
    const float* __restrict__ shared_out,   // [M, 2048]
    const float* __restrict__ shared_scale, // [M]
    float* __restrict__ out_f32,            // [M, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vec = M * (D / 4);
    if (vec_idx >= total_vec) return;
    const int m  = vec_idx / (D / 4);
    const int d4 = (vec_idx - m * (D / 4)) * 4;

    const float sc = shared_scale[m];
    float4 acc = *reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * D + d4);
    acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;

    const half* base = pair_out_f16 + static_cast<size_t>(m) * 8 * D + d4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(base + static_cast<size_t>(k) * D));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
        acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

// Diagnostic override for prefix-only MoE acceleration experiments (0 = normal top-8, 1..7 = top-k, -1 = shared-only, -8 = C=8 coarse routed + 1x shared, -4 = C=4 coarse routed + 1x shared)
int g_hf_diag_moe_override = 0;

__global__ __launch_bounds__(256)
void moe_prefill_topk_hist_k_kernel(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int M, int K, float topp = 0.0f
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_v = router_logits[static_cast<size_t>(m) * 256 + tid];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    for (int k = 0; k < K; ++k) {
        float bv = my_v;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0]; int gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            s_ids[k] = gi;
            s_vals[k] = gv;
        }
        __syncthreads();
        if (tid == s_ids[k]) my_v = -1e30f;
    }

    if (tid == 0) {
        const float max_v = s_vals[0];
        float sum_e = 0.0f;
        float w[8];
        for (int k = 0; k < K; ++k) {
            w[k] = expf(s_vals[k] - max_v);
            sum_e += w[k];
        }
        const float inv_s = 1.0f / sum_e;
        if (topp > 0.0f && K == 8) {
            float cum = 0.0f;
            int keep_n = 0;
            for (int k = 0; k < 8; ++k) {
                float pk = w[k] * inv_s;
                cum += pk;
                keep_n = k + 1;
                if (keep_n >= 3 && cum >= topp) break;
            }
            const float renorm = 1.0f / fmaxf(cum, 1e-6f);
            for (int k = 0; k < 8; ++k) {
                if (k < keep_n) {
                    topk_ids[m * 8 + k] = s_ids[k];
                    topk_weights[m * 8 + k] = (w[k] * inv_s) * renorm;
                    atomicAdd(&expert_counts[s_ids[k]], 1);
                } else {
                    topk_ids[m * 8 + k] = -1;
                    topk_weights[m * 8 + k] = 0.0f;
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                topk_ids[m * K + k] = s_ids[k];
                topk_weights[m * K + k] = w[k] * inv_s;
                atomicAdd(&expert_counts[s_ids[k]], 1);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void moe_prefill_scatter_pairs_k_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_pair_idx,
    float* __restrict__ sorted_w,
    int total_pairs, int K
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    const int e = topk_ids[i];
    if (e < 0) return;
    const int pos = expert_offsets[e] + atomicAdd(&expert_cursors[e], 1);
    sorted_tok[pos]      = i / K;
    sorted_pair_idx[pos] = i;
    sorted_w[pos]        = topk_weights[i];
}

__global__ __launch_bounds__(256)
void moe_prefill_reducek_plus_shared_kernel(
    const half* __restrict__ pair_out_f16,  // [M_r, K, 2048] FP16 (or nullptr if K==0)
    const int32_t* __restrict__ topk_ids,   // [M_r, K] or nullptr (skip slot if < 0!)
    const float* __restrict__ shared_out,   // [M, 2048]
    const float* __restrict__ shared_scale, // [M]
    float* __restrict__ out_f32,            // [M, 2048]
    int M, int K, int coarse_c
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vec = M * (D / 4);
    if (vec_idx >= total_vec) return;
    const int m  = vec_idx / (D / 4);
    const int d4 = (vec_idx - m * (D / 4)) * 4;

    const float sc = shared_scale[m];
    float4 acc = *reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(m) * D + d4);
    acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;

    if (K > 0 && pair_out_f16 != nullptr) {
        const int mr = m / coarse_c;
        const half* base = pair_out_f16 + static_cast<size_t>(mr) * K * D + d4;
        for (int k = 0; k < K; ++k) {
            if (topk_ids != nullptr && topk_ids[mr * K + k] < 0) continue;
            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(base + static_cast<size_t>(k) * D));
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
        }
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D + d4) = acc;
}

__global__ __launch_bounds__(256)
void moe_pool_x_coarse_kernel(
    const half* __restrict__ x_in, // [M, 2048]
    half* __restrict__ x_out,      // [M_c, 2048]
    int M, int M_c, int C
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int mc = blockIdx.x;
    if (mc >= M_c) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const int t0 = mc * C;
    const int cnt = min(C, M - t0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int r = 0; r < cnt; ++r) {
        const half* p = x_in + static_cast<size_t>(t0 + r) * D + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += __half2float(p[i]);
    }
    const float inv = 1.0f / float(cnt);
    half* dst = x_out + static_cast<size_t>(mc) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = __float2half(acc[i] * inv);
}

namespace {
void launch_moe_prefill_impl(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas,
    InGraphMoeCache* cache,
    int layer_id
) {
    const bool has_shared_lora = moe.shared_lora.active();
    cublasHandle_t lora_cublas = (cublas != nullptr) ? cublas : g_exl3_prefill_cublas;

    const int mode = (cache != nullptr) ? 0 : g_hf_diag_moe_override;
    if (mode != 0 && M >= 16) {
        const bool shared_only = (mode == -1);
        const int coarse_c = (mode <= -2) ? (-mode) : 1;
        const float topp = (mode >= 100 && mode <= 200) ? ((mode - 100) * 0.01f) : 0.0f;
        const int K_eff = shared_only ? 0 : ((mode > 0 && mode < 8) ? mode : 8);
        const int M_r = (coarse_c > 1) ? ((M + coarse_c - 1) / coarse_c) : M;
        const int total_pairs_k = M_r * K_eff;
        const int max_tasks_k   = ModelConfig::NUM_EXPERTS + (total_pairs_k + 31) / 32;

        ScratchBumpAllocator sb(scratch, (M > 1024) ? (640ULL << 20) : (340ULL << 20));
        auto* router_logits  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::NUM_EXPERTS);
        auto* shared_scale   = sb.alloc_typed<float>(M);
        auto* sh_gate_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_up_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_interm_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
        auto* sh_out_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);

        half* pair_out_f16 = nullptr;
        int32_t* topk_ids_keep = nullptr;
        // 1. Router + shared_scale on full M (needed for shared_scale!)
        dim3 grid_r(9, (M + 31) / 32);
        moe_prefill_router_gemm_kernel<<<grid_r, 256, 0, stream>>>(
            x, moe.router_gate, moe.shared_expert_gate, router_logits, shared_scale, M);

        if (!shared_only && K_eff > 0) {
            const half* x_r = x;
            float* r_logits = router_logits;
            if (coarse_c > 1) {
                auto* x_c = sb.alloc_typed<half>(static_cast<size_t>(M_r) * ModelConfig::HIDDEN_SIZE);
                auto* rl_c = sb.alloc_typed<float>(static_cast<size_t>(M_r) * ModelConfig::NUM_EXPERTS);
                auto* ss_c = sb.alloc_typed<float>(M_r);
                moe_pool_x_coarse_kernel<<<M_r, 256, 0, stream>>>(x, x_c, M, M_r, coarse_c);
                dim3 grid_rc(9, (M_r + 31) / 32);
                moe_prefill_router_gemm_kernel<<<grid_rc, 256, 0, stream>>>(
                    x_c, moe.router_gate, moe.shared_expert_gate, rl_c, ss_c, M_r);
                x_r = x_c;
                r_logits = rl_c;
            }
            auto* topk_ids       = sb.alloc_typed<int32_t>(total_pairs_k);
            topk_ids_keep = (topp > 0.0f) ? topk_ids : nullptr;
            auto* topk_weights   = sb.alloc_typed<float>(total_pairs_k);
            auto* expert_counts  = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
            auto* expert_offsets = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS + 1);
            auto* expert_cursors = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
            auto* sorted_tok     = sb.alloc_typed<int32_t>(total_pairs_k);
            auto* sorted_pair    = sb.alloc_typed<int32_t>(total_pairs_k);
            auto* sorted_w       = sb.alloc_typed<float>(total_pairs_k);
            auto* tasks          = sb.alloc_typed<MoEPrefillTask>(max_tasks_k);
            auto* num_tasks      = sb.alloc_typed<int32_t>(1);
            auto* x_gate_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);
            auto* x_up_rot       = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);
            auto* h_down_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::MOE_INTERMEDIATE);
            pair_out_f16         = sb.alloc_typed<half>(static_cast<size_t>(total_pairs_k) * ModelConfig::HIDDEN_SIZE);

            HF_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, ModelConfig::NUM_EXPERTS * sizeof(int32_t), stream));
            moe_prefill_topk_hist_k_kernel<<<M_r, 256, 0, stream>>>(
                r_logits, topk_ids, topk_weights, expert_counts, M_r, K_eff, topp);
            moe_prefill_build_tasks_kernel<<<1, 256, 0, stream>>>(
                expert_counts, expert_offsets, expert_cursors, tasks, num_tasks);
            moe_prefill_scatter_pairs_k_kernel<<<(total_pairs_k + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, expert_offsets, expert_cursors, sorted_tok, sorted_pair, sorted_w, total_pairs_k, K_eff);
            moe_prefill_gather_rotate_kernel<<<dim3(max_tasks_k, 2), 256, 0, stream>>>(
                x_r, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
            const bool gu_mcg = (moe.gate_codebook == Exl3Codebook::MCG);
            const bool dn_mcg = (moe.down_codebook == Exl3Codebook::MCG);
            exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
                moe_prefill_grouped_gate_up_swiglu_kernel<B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks_k), 256, 0, stream>>>(
                    tasks, num_tasks, x_gate_rot, x_up_rot,
                    moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                    moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
            });
            exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
                moe_prefill_grouped_down_store_kernel<B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks_k), 256, 0, stream>>>(
                    tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                    moe.down_trellis_stride, dn_mcg);
            });
        }

        void* lin_scratch = sb.alloc(32ULL << 20);
        launch_exl3_linear(x, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear(x, lin_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_gate_up_add(
                x, moe.shared_lora, sh_gate_f32, sh_up_f32, lin_scratch, M, lora_cublas, stream);
        }
        const int sh_interm_n = M * ModelConfig::SHARED_INTERMEDIATE;
        moe_prefill_shared_swiglu_kernel<<<(sh_interm_n + 255) / 256, 256, 0, stream>>>(
            sh_gate_f32, sh_up_f32, sh_interm_f16, sh_interm_n);
        launch_exl3_linear(sh_interm_f16, lin_scratch, moe.shared_down, sh_out_f32, nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_interm_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }

        const int total_vec = M * (ModelConfig::HIDDEN_SIZE / 4);
        moe_prefill_reducek_plus_shared_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
            pair_out_f16, topk_ids_keep, sh_out_f32, shared_scale, out_f32, M, K_eff, coarse_c);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    static const int moe_tile_m = []() {
        if (const char* s = std::getenv("HF_MOE_TILE_M")) {
            return (std::atoi(s) == 64) ? 64 : 32;
        }
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.integrated == 0 && prop.multiProcessorCount >= 32) {
            return 64;
        }
#endif
        return 32;
    }();
    static const bool moe_fused_gather = []() {
        if (const char* s = std::getenv("HF_MOE_FUSED_GATHER")) {
            return std::atoi(s) != 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.integrated == 0 && prop.multiProcessorCount >= 32) {
            return true;
        }
#endif
        return false;
    }();
    static const bool moe_multi_wht = []() {
        if (const char* s = std::getenv("NEFON_HIP_PREFILL_MULTI_WHT")) {
            return std::atoi(s) != 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();

    const int eff_tile_m = (cache != nullptr) ? 32 : moe_tile_m;
    const int total_pairs = M * ModelConfig::TOP_K; // M * 8
    const int max_tasks   = ModelConfig::NUM_EXPERTS + (total_pairs + eff_tile_m - 1) / eff_tile_m;

    ScratchBumpAllocator sb(scratch, (M > 1024) ? (640ULL << 20) : (340ULL << 20));
    auto* router_logits  = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::NUM_EXPERTS);
    auto* shared_scale   = sb.alloc_typed<float>(M);
    auto* topk_ids       = sb.alloc_typed<int32_t>(total_pairs);
    auto* topk_weights   = sb.alloc_typed<float>(total_pairs);
    auto* expert_counts  = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
    auto* expert_offsets = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS + 1);
    auto* expert_cursors = sb.alloc_typed<int32_t>(ModelConfig::NUM_EXPERTS);
    auto* sorted_tok     = sb.alloc_typed<int32_t>(total_pairs);
    auto* sorted_pair    = sb.alloc_typed<int32_t>(total_pairs);
    auto* sorted_w       = sb.alloc_typed<float>(total_pairs);
    auto* tasks          = sb.alloc_typed<MoEPrefillTask>(max_tasks);
    auto* num_tasks      = sb.alloc_typed<int32_t>(1);

    auto* x_gate_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);
    auto* x_up_rot       = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);
    auto* h_down_rot     = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::MOE_INTERMEDIATE);
    auto* pair_out_f16   = sb.alloc_typed<half>(static_cast<size_t>(total_pairs) * ModelConfig::HIDDEN_SIZE);

    auto* sh_gate_f32    = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_up_f32      = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    auto* sh_interm_f16  = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE);
    half* sh_h_act_f16   = has_shared_lora
        ? sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::SHARED_INTERMEDIATE)
        : nullptr;
    auto* sh_out_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    half* sh_xrot = moe_multi_wht
        ? sb.alloc_typed<half>(2ULL * static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE)
        : nullptr;
    void* lin_scratch    = sb.alloc(32ULL << 20);

    HF_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, ModelConfig::NUM_EXPERTS * sizeof(int32_t), stream));

    // 1. Tensor-Core Router + Shared Gate GEMM
    dim3 grid_r(9, (M + 31) / 32);
    moe_prefill_router_gemm_kernel<<<grid_r, 256, 0, stream>>>(
        x, moe.router_gate, moe.shared_expert_gate, router_logits, shared_scale, M);

    // 2. Top-8 softmax + histogram -> task list -> scatter token pairs
    moe_prefill_topk_hist_kernel<<<M, 256, 0, stream>>>(
        router_logits, topk_ids, topk_weights, expert_counts, out_f32, M);
    if (M <= MoeVerifyFanoutStats::MAX_M && moe_verify_fanout_telemetry_enabled()) {
        record_moe_verify_fanout_from_counts(expert_counts, M, stream);
    }
    moe_prefill_build_tasks_kernel<<<1, 256, 0, stream>>>(
        expert_counts, expert_offsets, expert_cursors, tasks, num_tasks, eff_tile_m);
    moe_prefill_scatter_pairs_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, expert_offsets, expert_cursors, sorted_tok, sorted_pair, sorted_w, total_pairs);

    // 3. Gather & WHT-128 rotate routed inputs -> Grouped 4-bpw Gate+Up+SiLU+DownRot -> Deterministic Down Store
    if (moe_fused_gather) {
        moe_prefill_gather_rotate_fused_kernel<<<max_tasks, 256, 0, stream>>>(
            x, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
    } else {
        moe_prefill_gather_rotate_kernel<<<dim3(max_tasks, 2), 256, 0, stream>>>(
            x, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
    }
    const bool gu_mcg = (moe.gate_codebook == Exl3Codebook::MCG);
    const bool dn_mcg = (moe.down_codebook == Exl3Codebook::MCG);
    if (cache != nullptr) {
        // Selective prefill streaming: head hits execute in-place (0 H2D), cold experts stream
        // bit-exact through borrowed tail slots in ping-pong waves.
        int32_t h_counts[ModelConfig::NUM_EXPERTS] = {};
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_counts, expert_counts, ModelConfig::NUM_EXPERTS * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t h_unique[ModelConfig::NUM_EXPERTS];
        int n_unique = 0;
        for (int e = 0; e < ModelConfig::NUM_EXPERTS; ++e) {
            if (h_counts[e] > 0) h_unique[n_unique++] = e;
        }
        const bool auto_borrow = !cache->prefill_borrow_active();
        struct AutoBorrowGuard {
            InGraphMoeCache* cache = nullptr;
            cudaStream_t stream = nullptr;
            ~AutoBorrowGuard() {
                if (cache) {
                    try { cache->end_prefill_borrow(stream); } catch (...) {}
                }
            }
        } borrow_guard;
        if (auto_borrow) {
            const int n_slots = cache->config().num_slots;
            int borrow = std::min(std::max(n_slots / 2, 16), n_slots - 1);
            if (borrow < 2) borrow = std::max(1, n_slots);
            cache->begin_prefill_borrow(borrow, stream);
            borrow_guard.cache = cache;
            borrow_guard.stream = stream;
        }
        const MappedExpertLayout& lay = cache->store()->layout();
        const uint8_t* bank_gate = cache->bank_ptr(MoeTensorKind::Gate);
        const uint8_t* bank_up   = cache->bank_ptr(MoeTensorKind::Up);
        const uint8_t* bank_down = cache->bank_ptr(MoeTensorKind::Down);
        // Allocate per-wave device slot-map pool (256 waves * 1 KiB = 256 KiB from scratch).
        constexpr int kMaxWaveMaps = 256;
        int32_t* d_wave_maps = sb.alloc_typed<int32_t>(kMaxWaveMaps * ModelConfig::NUM_EXPERTS);
        int wave_counter = 0;
        PrefillWaveCallback cb;
        cb.run_wave = [&](const int32_t* exp_ids,
                          const uint8_t* const* g_ptrs,
                          const uint8_t* const* /*u_ptrs*/,
                          const uint8_t* const* /*d_ptrs*/,
                          int count,
                          cudaEvent_t ev_wait_down,
                          cudaStream_t s) {
            if (count <= 0) return;
            int32_t h_map[ModelConfig::NUM_EXPERTS];
            for (int e = 0; e < ModelConfig::NUM_EXPERTS; ++e) h_map[e] = -1;
            for (int w = 0; w < count; ++w) {
                const int e = exp_ids[w];
                const size_t slot = static_cast<size_t>(g_ptrs[w] - bank_gate) / lay.gate_stride;
                h_map[e] = static_cast<int32_t>(slot);
            }
            int32_t* d_map = d_wave_maps +
                static_cast<size_t>(wave_counter++ % kMaxWaveMaps) * ModelConfig::NUM_EXPERTS;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_map, h_map, ModelConfig::NUM_EXPERTS * sizeof(int32_t),
                cudaMemcpyHostToDevice, s));
            const size_t bank_g_stride = lay.gate_stride / sizeof(uint16_t);
            const size_t bank_u_stride = lay.up_stride   / sizeof(uint16_t);
            const size_t bank_d_stride = lay.down_stride / sizeof(uint16_t);
            exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
                moe_prefill_grouped_gate_up_swiglu_kernel<B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks), 256, 0, s>>>(
                    tasks, num_tasks, x_gate_rot, x_up_rot,
                    reinterpret_cast<const uint16_t*>(bank_gate),
                    reinterpret_cast<const uint16_t*>(bank_up),
                    moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                    bank_g_stride, bank_u_stride, gu_mcg, d_map);
            });
            if (ev_wait_down != nullptr) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(s, ev_wait_down, 0));
            }
            exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
                moe_prefill_grouped_down_store_kernel<B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks), 256, 0, s>>>(
                    tasks, num_tasks, sorted_pair, sorted_w, h_down_rot,
                    reinterpret_cast<const uint16_t*>(bank_down),
                    moe.down_svh, pair_out_f16, bank_d_stride, dn_mcg, d_map);
            });
        };
        cache->stream_prefill_layer(layer_id, h_unique, n_unique, cb, stream);
        if (auto_borrow) {
            borrow_guard.cache = nullptr;
            cache->end_prefill_borrow(stream);
        }
    } else if (eff_tile_m == 64) {
        exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
            moe_prefill_grouped_gate_up_swiglu_t_kernel<64, B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, x_gate_rot, x_up_rot,
                moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
        });
        exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
            moe_prefill_grouped_down_store_t_kernel<64, B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                moe.down_trellis_stride, dn_mcg);
        });
    } else {
        exl3_dispatch_bits(moe.gate_bits, [&]<int B>() {
            moe_prefill_grouped_gate_up_swiglu_kernel<B><<<dim3(ModelConfig::MOE_INTERMEDIATE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, x_gate_rot, x_up_rot,
                moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot,
                moe.gate_trellis_stride, moe.up_trellis_stride, gu_mcg);
        });
        exl3_dispatch_bits(moe.down_bits, [&]<int B>() {
            moe_prefill_grouped_down_store_kernel<B><<<dim3(ModelConfig::HIDDEN_SIZE / 128, max_tasks), 256, 0, stream>>>(
                tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16,
                moe.down_trellis_stride, dn_mcg);
        });
    }

    // 4. Shared Expert (6-bpw) via 142-TFLOPS Regime B GEMM (for M >= 32) or fast decode (for 9..31)
    if (moe_multi_wht) {
        launch_wht128_in_multi_f16_pair(x, moe.shared_gate.suh, moe.shared_up.suh, sh_xrot,
                                        M, ModelConfig::HIDDEN_SIZE, stream);
        launch_exl3_linear_prerotated(sh_xrot, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear_prerotated(sh_xrot + static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE,
                                      lin_scratch, moe.shared_up, sh_up_f32, nullptr, M, stream);
    } else {
        launch_exl3_linear(x, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
        launch_exl3_linear(x, lin_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
    }
    if (has_shared_lora) {
        launch_shared_lora_gate_up_add(
            x, moe.shared_lora, sh_gate_f32, sh_up_f32, lin_scratch, M, lora_cublas, stream);
    }
    static const bool exl3_cublas_off = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s == nullptr || std::atoi(s) == 0;
    }();
    const bool fused_sh_down = (M >= 32) && exl3_cublas_off && !moe.shared_down.is_mcg();
    if (fused_sh_down) {
        if (has_shared_lora) {
            moe_prefill_shared_swiglu_wht128_dual_kernel<<<(M + 1) / 2, 256, 0, stream>>>(
                sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_h_act_f16, sh_interm_f16, M);
        } else {
            moe_prefill_shared_swiglu_wht128_kernel<<<(M + 1) / 2, 256, 0, stream>>>(
                sh_gate_f32, sh_up_f32, moe.shared_down.suh, sh_interm_f16, M);
        }
#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        if (M >= 128) {
            dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 127) / 128);
            exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
                exl3_prefill_gemm_hip_db_kernel<B, 128, true><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
            });
        } else {
            dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 63) / 64);
            exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
                exl3_prefill_gemm_hip_db_kernel<B, 64, true><<<grid_sh, 256, 0, stream>>>(
                    sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                    sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
            });
        }
#else
        dim3 grid_sh(moe.shared_down.out_features >> 7, (M + 63) / 64);
        exl3_dispatch_bits(moe.shared_down.bits, [&]<int B>() {
            exl3_prefill_gemm_142t_kernel<B, 64, true><<<grid_sh, 256, 0, stream>>>(
                sh_interm_f16, moe.shared_down.trellis, moe.shared_down.svh,
                sh_out_f32, nullptr, M, moe.shared_down.in_features, moe.shared_down.out_features);
        });
#endif
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_h_act_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }
    } else {
        const int sh_interm_n = M * ModelConfig::SHARED_INTERMEDIATE;
        moe_prefill_shared_swiglu_kernel<<<(sh_interm_n + 255) / 256, 256, 0, stream>>>(
            sh_gate_f32, sh_up_f32, sh_interm_f16, sh_interm_n);
        launch_exl3_linear(sh_interm_f16, lin_scratch, moe.shared_down, sh_out_f32, nullptr, M, stream);
        if (has_shared_lora) {
            launch_shared_lora_down_add(
                sh_interm_f16, moe.shared_lora, sh_out_f32, lin_scratch, M, lora_cublas, stream);
        }
    }

    // 5. 100% Deterministic reduction of 8 routed slots + shared expert (ZERO atomicAdd!)
    const int total_vec = M * (ModelConfig::HIDDEN_SIZE / 4);
    moe_prefill_reduce8_plus_shared_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
        pair_out_f16, sh_out_f32, shared_scale, out_f32, M);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace

void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas
) {
    launch_moe_prefill_impl(x, moe, out_f32, scratch, M, stream, cublas, nullptr, -1);
}

void launch_moe_prefill_cached(
    int layer_id,
    InGraphMoeCache& cache,
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas
) {
    launch_moe_prefill_impl(x, moe, out_f32, scratch, M, stream, cublas, &cache, layer_id);
}

} // namespace hf
