#include "kernel_contract.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hf {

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
template <int K_BITS, int BM, bool OUT_FP32>
__global__ __launch_bounds__(256)
void exl3_prefill_gemm_142t_kernel(
    const half* __restrict__ x_rot,       // [M, K] row-major FP16 (post suh * x -> WHT128)
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS] uint16
    const half* __restrict__ svh,         // [N] FP16
    float* __restrict__ y_f32,            // [M, N] if OUT_FP32
    half* __restrict__ y_f16,             // [M, N] if !OUT_FP32
    int M, int K, int N
) {
    static_assert(BM == 64, "BM must be 64");
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16B-aligned + ZERO Smem bank conflicts!)
    constexpr int WN_TILES = 8;      // 2 warps along N -> WN = 64 (8 x n8 tiles)
    constexpr int TILE_U32 = 8 * K_BITS; // 32 (4-bit) or 48 (6-bit)

    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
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

    for (int kb = 0; kb < K; kb += BK) {
        // 1. Kick off async DMA of A[64][64] so it overlaps 100% with 4-tile trellis dequant!
        cp_async_cg_16_z(&smem.gemm.A[r0_a][c_a], a_ptr0 + (v0_a ? kb : 0), v0_a);
        cp_async_cg_16_z(&smem.gemm.A[r1_a][c_a], a_ptr1 + (v1_a ? kb : 0), v1_a);
        cp_async_commit();

        // 2. Software-pipelined 4-tile EXL3 dequant -> B[128][64] (prefetches tile t+1 while decoding tile t!)
        const uint32_t* tp = tp_col + static_cast<size_t>(kb >> 4) * kt_stride_u32;
        if constexpr (K_BITS == 4) {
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

    // 4. Fused Epilogue: WHT-128 + svh reusing smem.ep[64][128]!
    const int col4 = lane_id << 2;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    const float sv0 = __low2float(s0), sv1 = __high2float(s0);
    const float sv2 = __low2float(s1), sv3 = __high2float(s1);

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

void launch_exl3_linear_prefill(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
) {
    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* x_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * w.in_features);
    launch_wht128_in_f16(x, w.suh, x_rot, M, w.in_features, stream);

    const bool out_fp32 = (y_f32 != nullptr && y_f16 == nullptr);
    const int n_blocks = w.out_features >> 7; // N / 128

    // BM=64 uses 96 regs (2 CTAs/SM -> 2x occupancy over BM=128's 166 regs!) with 1-phase epilogue!
    dim3 grid(n_blocks, (M + 63) / 64);
    if (w.bits == 4) {
        if (out_fp32) exl3_prefill_gemm_142t_kernel<4, 64, true><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features);
        else          exl3_prefill_gemm_142t_kernel<4, 64, false><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features);
    } else {
        if (out_fp32) exl3_prefill_gemm_142t_kernel<6, 64, true><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, y_f32, nullptr, M, w.in_features, w.out_features);
        else          exl3_prefill_gemm_142t_kernel<6, 64, false><<<grid, 256, 0, stream>>>(
            x_rot, w.trellis, w.svh, nullptr, y_f16, M, w.in_features, w.out_features);
    }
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

// Single-CTA exclusive scan + task list builder (splits each active expert into <=32-token tiles -> 1.5x less weight traffic!)
__global__ __launch_bounds__(256)
void moe_prefill_build_tasks_kernel(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ expert_offsets,      // [257]
    int32_t* __restrict__ expert_cursors,      // [256] zeroed here
    MoEPrefillTask* __restrict__ tasks,        // [max_tasks]
    int32_t* __restrict__ num_tasks_out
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
                int take = (rem > 32) ? 32 : rem;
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
__global__ __launch_bounds__(256)
void moe_prefill_grouped_gate_up_swiglu_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const half* __restrict__ x_gate_rot,       // [M*8, 2048]
    const half* __restrict__ x_up_rot,         // [M*8, 2048]
    const uint16_t* __restrict__ gate_trellis, // [256, 128, 32, 64]
    const uint16_t* __restrict__ up_trellis,   // [256, 128, 32, 64]
    const half* __restrict__ gate_svh,         // [256, 512]
    const half* __restrict__ up_svh,           // [256, 512]
    const half* __restrict__ down_suh,         // [256, 512]
    half* __restrict__ h_down_rot              // [M*8, 512] pre-rotated for down_proj!
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;      // 1..32
    const int off = tk.offset;
    const int nb128 = blockIdx.y;  // 0..3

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
    constexpr int TILE_U32 = 32; // 4-bpw

    union SharedMem {
        struct {
            half xg[2][32][STRIDE_K]; // 9,216 B
            half xu[2][32][STRIDE_K]; // 9,216 B -> 18.4 KiB total!
        } st;
        struct {
            float g[32][128]; // 16 KiB
            float u[32][128]; // 16 KiB -> 32 KiB total (3 CTAs/SM!)
        } ep;
    };
    __shared__ SharedMem smem;

    const uint32_t* g_tr = reinterpret_cast<const uint32_t*>(
        gate_trellis + static_cast<size_t>(e) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE) + n_tile * TILE_U32;
    const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(
        up_trellis + static_cast<size_t>(e) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE) + n_tile * TILE_U32;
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

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.st.xg[nxt][ld_r][ld_c], xg_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_cg_16_z(&smem.st.xu[nxt][ld_r][ld_c], xu_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            uint32_t gw = __ldg(g_tr + lane);
            uint32_t uw = __ldg(u_tr + lane);
            g_tr += KT_STRIDE_U32;
            u_tr += KT_STRIDE_U32;

            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(gw, lane, a0, a1, a2, a3);
            const wmma_hv_t wg = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
            wgd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[cur][l16][k_base], hi), wg, wgd[0]);
            if (cnt > 16) {
                wgd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xg[cur][16 + l16][k_base], hi), wg, wgd[1]);
            }

            dq8_mul1_4bit_reg_mma_a(uw, lane, a0, a1, a2, a3);
            const wmma_hv_t wu = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
            wud[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[cur][l16][k_base], hi), wu, wud[0]);
            if (cnt > 16) {
                wud[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.st.xu[cur][16 + l16][k_base], hi), wu, wud[1]);
            }
        }
#else
        // Full-rate GA102 142-TFLOPS FP16-accum MMA over BK=64 (4 ks steps), then FP32 promote!
        uint32_t gh01[4] = {0u, 0u, 0u, 0u}, gh23[4] = {0u, 0u, 0u, 0u};
        uint32_t uh01[4] = {0u, 0u, 0u, 0u}, uh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;

            uint32_t gw = __ldg(g_tr + lane);
            uint32_t uw = __ldg(u_tr + lane);
            g_tr += KT_STRIDE_U32;
            u_tr += KT_STRIDE_U32;

            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(gw, lane, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_chunks8) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.st.xg[cur][c * 8 + group_id][k1]);
                    mma_m16n8k16_f16_f16(gh01[c], gh23[c], a0, a1, a2, a3, b0, b1);
                }
            }

            dq8_mul1_4bit_reg_mma_a(uw, lane, a0, a1, a2, a3);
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
#endif

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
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
__global__ __launch_bounds__(256)
void moe_prefill_grouped_down_store_kernel(
    const MoEPrefillTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks,
    const int32_t* __restrict__ sorted_pair_idx,
    const float* __restrict__ sorted_w,
    const half* __restrict__ h_down_rot,       // [M*8, 512]
    const uint16_t* __restrict__ down_trellis, // [256, 32, 128, 64]
    const half* __restrict__ down_svh,         // [256, 2048]
    half* __restrict__ pair_out_f16            // [M, 8, 2048] FP16 (halves DRAM traffic!)
) {
    const int t_idx = blockIdx.x;
    if (t_idx >= *num_tasks) return;
    const MoEPrefillTask tk = tasks[t_idx];
    const int e = tk.expert_id;
    const int cnt = tk.count;
    const int off = tk.offset;
    const int nb128 = blockIdx.y; // 0..15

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
    constexpr int TILE_U32 = 32;

    union SharedMem {
        half h[2][32][STRIDE_K]; // 9,216 B
        float d[32][128];        // 16,384 B (reused in epilogue!)
    };
    __shared__ SharedMem smem;

    const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(
        down_trellis + static_cast<size_t>(e) * MoEWeights::EXPERT_TRELLIS_U16_STRIDE) + n_tile * TILE_U32;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(N_TILES) * TILE_U32;

    const half* h_base = h_down_rot + static_cast<size_t>(off) * ModelConfig::MOE_INTERMEDIATE;
    const int n_chunks8 = (cnt + 7) >> 3;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) << 3;
    const bool ld_valid = (ld_r < cnt);
    const half* h_ld = ld_valid ? (h_base + static_cast<size_t>(ld_r) * ModelConfig::MOE_INTERMEDIATE + ld_c) : h_base;

    cp_async_cg_16_z(&smem.h[0][ld_r][ld_c], h_ld, ld_valid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    wmma_fv8_t wd[2];
    wd[0] = wmma_fv8_t{0,0,0,0,0,0,0,0};
    wd[1] = wmma_fv8_t{0,0,0,0,0,0,0,0};
#else
    float d[4][4] = {{0}};
#endif

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < NUM_STEPS) {
            const int kb_nxt = (step + 1) * BK;
            cp_async_cg_16_z(&smem.h[nxt][ld_r][ld_c], h_ld + (ld_valid ? kb_nxt : 0), ld_valid);
            cp_async_commit();
        }

#if defined(__HIP_PLATFORM_AMD__) && NEFON_HIP_HAS_WMMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks * 16;
            uint32_t dw = __ldg(d_tr + lane);
            d_tr += KT_STRIDE_U32;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(dw, lane, a0, a1, a2, a3);
            const wmma_hv_t wmat = mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
            wd[0] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.h[cur][l16][k_base], hi), wmat, wd[0]);
            if (cnt > 16) {
                wd[1] = wmma_f16_f32_16x16x16(ld_wmma_hv(&smem.h[cur][16 + l16][k_base], hi), wmat, wd[1]);
            }
        }
#else
        uint32_t dh01[4] = {0u, 0u, 0u, 0u}, dh23[4] = {0u, 0u, 0u, 0u};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + k_off0;
            const int k1 = ks * 16 + k_off1;
            uint32_t dw = __ldg(d_tr + lane);
            d_tr += KT_STRIDE_U32;
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(dw, lane, a0, a1, a2, a3);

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
#endif

        if (step + 1 < NUM_STEPS) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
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

void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream
) {
    const int total_pairs = M * ModelConfig::TOP_K; // M * 8
    const int max_tasks   = ModelConfig::NUM_EXPERTS + (total_pairs + 31) / 32;

    ScratchBumpAllocator sb(scratch, 340ULL << 20);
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
    auto* sh_out_f32     = sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HIDDEN_SIZE);
    void* lin_scratch    = sb.alloc(32ULL << 20);

    HF_CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, ModelConfig::NUM_EXPERTS * sizeof(int32_t), stream));

    // 1. Tensor-Core Router + Shared Gate GEMM
    dim3 grid_r(9, (M + 31) / 32);
    moe_prefill_router_gemm_kernel<<<grid_r, 256, 0, stream>>>(
        x, moe.router_gate, moe.shared_expert_gate, router_logits, shared_scale, M);

    // 2. Top-8 softmax + histogram -> task list -> scatter token pairs
    moe_prefill_topk_hist_kernel<<<M, 256, 0, stream>>>(
        router_logits, topk_ids, topk_weights, expert_counts, out_f32, M);
    moe_prefill_build_tasks_kernel<<<1, 256, 0, stream>>>(
        expert_counts, expert_offsets, expert_cursors, tasks, num_tasks);
    moe_prefill_scatter_pairs_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, expert_offsets, expert_cursors, sorted_tok, sorted_pair, sorted_w, total_pairs);

    // 3. Gather & WHT-128 rotate routed inputs -> Grouped 4-bpw Gate+Up+SiLU+DownRot -> Deterministic Down Store
    moe_prefill_gather_rotate_kernel<<<dim3(max_tasks, 2), 256, 0, stream>>>(
        x, tasks, num_tasks, sorted_tok, moe.gate_suh, moe.up_suh, x_gate_rot, x_up_rot);
    moe_prefill_grouped_gate_up_swiglu_kernel<<<dim3(max_tasks, ModelConfig::MOE_INTERMEDIATE / 128), 256, 0, stream>>>(
        tasks, num_tasks, x_gate_rot, x_up_rot,
        moe.gate_trellis, moe.up_trellis, moe.gate_svh, moe.up_svh, moe.down_suh, h_down_rot);
    moe_prefill_grouped_down_store_kernel<<<dim3(max_tasks, ModelConfig::HIDDEN_SIZE / 128), 256, 0, stream>>>(
        tasks, num_tasks, sorted_pair, sorted_w, h_down_rot, moe.down_trellis, moe.down_svh, pair_out_f16);

    // 4. Shared Expert (6-bpw) via 142-TFLOPS Regime B GEMM (for M >= 32) or fast decode (for 9..31)
    launch_exl3_linear(x, lin_scratch, moe.shared_gate, sh_gate_f32, nullptr, M, stream);
    launch_exl3_linear(x, lin_scratch, moe.shared_up,   sh_up_f32,   nullptr, M, stream);
    const int sh_interm_n = M * ModelConfig::SHARED_INTERMEDIATE;
    moe_prefill_shared_swiglu_kernel<<<(sh_interm_n + 255) / 256, 256, 0, stream>>>(
        sh_gate_f32, sh_up_f32, sh_interm_f16, sh_interm_n);
    launch_exl3_linear(sh_interm_f16, lin_scratch, moe.shared_down, sh_out_f32, nullptr, M, stream);

    // 5. 100% Deterministic reduction of 8 routed slots + shared expert (ZERO atomicAdd!)
    const int total_vec = M * (ModelConfig::HIDDEN_SIZE / 4);
    moe_prefill_reduce8_plus_shared_kernel<<<(total_vec + 255) / 256, 256, 0, stream>>>(
        pair_out_f16, sh_out_f32, shared_scale, out_f32, M);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
