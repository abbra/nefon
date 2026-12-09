#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace hf {

// Bit-exact EXL3 mul1 (cb == 2) codebook constants from ExLlamaV3 codebook.cuh
static constexpr uint32_t EXL3_MUL1_CONST  = 0x83DCD12Du;
static constexpr uint32_t EXL3_MUL1_ACC    = 0x6400u;     // fp16 1024.0 .. 2047.0
static constexpr uint32_t EXL3_MUL1_KINV2  = 0x1eee1eeeu; // fp16 0.00677 = 1/147.7
static constexpr uint32_t EXL3_MUL1_KBIAS2 = 0xc931c931u; // fp16 -10.39
static constexpr float    WHT128_RSCALE    = 0.08838834764831845f; // 2^(-7/2) = 1/sqrt(128)

#if defined(__HIP_PLATFORM_AMD__)
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    do { (dst) = __builtin_amdgcn_alignbit((hi), (lo), (imm)); } while (0)

#define HF_BFE16_IMM(dst, src, imm) \
    do { (dst) = __builtin_amdgcn_ubfe((src), (imm), 16u); } while (0)
#else
#define HF_FSHF_IMM(dst, lo, hi, imm) \
    asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))

#define HF_BFE16_IMM(dst, src, imm) \
    asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))
#endif

// Decode two 16-bit trellis states using EXL3 mul1 codebook -> half2 (bit-exact with ExLlamaV3).
__device__ __forceinline__ half2 decode_mul1_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t x1 = (w1 & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, EXL3_MUL1_ACC);
    uint32_t h01  = __byte_perm(sum0, sum1, 0x5410u);
    uint32_t ki   = EXL3_MUL1_KINV2;
    uint32_t kb   = EXL3_MUL1_KBIAS2;
    return __hfma2(*reinterpret_cast<const half2*>(&h01),
                   *reinterpret_cast<const half2*>(&ki),
                   *reinterpret_cast<const half2*>(&kb));
}

// Single-value EXL3 mul1 decode (used by PLE tail-biting ring dequant).
__device__ __forceinline__ half decode_mul1_1(uint32_t w) {
    uint32_t x = (w & 0xFFFFu) * EXL3_MUL1_CONST;
    uint32_t sum = __dp4a(x, 0x01010101u, EXL3_MUL1_ACC);
    uint16_t h16 = static_cast<uint16_t>(sum);
    return __hfma(__ushort_as_half(h16), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

// Precomputed lane metadata for K=6 bit extraction (hoisted outside K-loop).
struct Dq6LaneMeta {
    uint32_t idx0, idx1, idx2, sh;
    __device__ __forceinline__ explicit Dq6LaneMeta(int lane_id) {
        idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
        idx1 = idx2 - 1u;
        idx0 = idx1 ? (idx1 - 1u) : 47u;
        sh   = (lane_id & 1) ? 0u : 16u;
    }
};

// Decode 8 weights of a 16x16 EXL3 mul1 trellis tile for `lane_id` directly into
// mma.sync.aligned.m16n8k16.row.col Operand-A registers of W^T (16 N-rows x 16 K-cols):
//   a0 = frag0[0] (n=lane>>2,   k=(lane&3)*2..+1)
//   a1 = frag1[0] (n=lane>>2+8, k=(lane&3)*2..+1)
//   a2 = frag0[1] (n=lane>>2,   k=(lane&3)*2+8..+9)
//   a3 = frag1[1] (n=lane>>2+8, k=(lane&3)*2+8..+9)
// Zero shuffle / zero transpose required!
// Zero-Smem register-shuffle K=4 decode: 1 coalesced 128-byte LDG across the warp + 1 warp shuffle!
__device__ __forceinline__ void dq8_mul1_4bit_reg_mma_a(
    uint32_t b, // tile_u32[lane_id] loaded via coalesced LDG
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane_id + 31) & 31);
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, b, a, 20);
    // Reuse b_sh4 = b >> 4 so w4 uses single-instruction PRMT instead of SHF+SGXT!
    uint32_t b_sh4 = b >> 4;
    w7 = b & 0xFFFFu;
    w6 = b_sh4 & 0xFFFFu;
    w5 = __byte_perm(b, 0u, 0x7721u);
    w4 = __byte_perm(b_sh4, 0u, 0x7721u);
    w3 = b >> 16;
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    w0 = __byte_perm(s, 0u, 0x7721u);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// VarA Zero-Shuffle K=6 decode via direct L1 __ldg (0 __shfl_sync, 40 regs -> 48 warps/SM, 870 GB/s!)
__device__ __forceinline__ void dq8_mul1_6bit_vara_mma_a(
    const uint32_t* __restrict__ tile_ptr,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t u0 = __ldg(tile_ptr + m.idx0);
    uint32_t u1 = __ldg(tile_ptr + m.idx1);
    uint32_t u2 = __ldg(tile_ptr + m.idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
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

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Zero-Smem register-shuffle K=6 decode: 48 u32s = 128B (lanes 0..31) + 64B (lanes 0..15)!
__device__ __forceinline__ void dq8_mul1_6bit_reg_mma_a(
    uint32_t w_lo, // tile_u32[lane_id]
    uint32_t w_hi, // (lane_id < 16) ? tile_u32[32 + lane_id] : 0
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    auto fetch48 = [&](uint32_t idx) -> uint32_t {
        uint32_t lo_val = __shfl_sync(0xFFFFFFFFu, w_lo, idx & 31u);
        uint32_t hi_val = __shfl_sync(0xFFFFFFFFu, w_hi, idx & 15u);
        return (idx < 32u) ? lo_val : hi_val;
    };
    uint32_t u0 = fetch48(m.idx0);
    uint32_t u1 = fetch48(m.idx1);
    uint32_t u2 = fetch48(m.idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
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

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_4bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    // t_offset = lane_id << 3 -> i1 = lane_id
    uint32_t i1 = static_cast<uint32_t>(lane_id);
    uint32_t i0 = (i1 + 31u) & 31u;
    uint32_t a = tile_u32[i0];
    uint32_t b = tile_u32[i1];
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xFFFFu;
    HF_BFE16_IMM(w6, b, 4);
    HF_BFE16_IMM(w5, b, 8);
    HF_BFE16_IMM(w4, b, 12);
    HF_BFE16_IMM(w3, b, 16);
    w2 = s & 0xFFFFu;
    HF_BFE16_IMM(w1, s, 4);
    HF_BFE16_IMM(w0, s, 8);

    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

__device__ __forceinline__ void dq8_mul1_6bit_mma_a(
    const uint32_t* __restrict__ tile_u32,
    const Dq6LaneMeta& m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    uint32_t u0 = tile_u32[m.idx0];
    uint32_t u1 = tile_u32[m.idx1];
    uint32_t u2 = tile_u32[m.idx2];
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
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

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Also unpack directly to FragB layout (f00, f01, f10, f11) for Smem-staged prefill
template <int K_BITS>
__device__ __forceinline__ void dq8_mul1_fragb(
    const uint32_t* __restrict__ tile_u32,
    int lane_id,
    const Dq6LaneMeta& m6,
    half2& f00, half2& f01, half2& f10, half2& f11
) {
    uint32_t a0, a1, a2, a3;
    if constexpr (K_BITS == 4) {
        dq8_mul1_4bit_mma_a(tile_u32, lane_id, a0, a1, a2, a3);
    } else {
        dq8_mul1_6bit_mma_a(tile_u32, m6, a0, a1, a2, a3);
    }
    f00 = *reinterpret_cast<const half2*>(&a0);
    f10 = *reinterpret_cast<const half2*>(&a1);
    f01 = *reinterpret_cast<const half2*>(&a2);
    f11 = *reinterpret_cast<const half2*>(&a3);
}

// Exact warp-level WHT-128 butterfly (32 threads x 4 floats = 128 elements),
// matching ExLlamaV3 hadamard_inner.cuh bit-for-bit.
__device__ __forceinline__ void wht128_warp_f32(float& v0, float& v1, float& v2, float& v3, int lane_id) {
    // 4-element in-thread WHT
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32-element across-warp WHT
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        uint64_t q01 = __shfl_xor_sync(0xFFFFFFFFu, p01, stride);
        uint64_t q23 = __shfl_xor_sync(0xFFFFFFFFu, p23, stride);
        float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFu));
        float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFu));
        float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        uint32_t sign_mask = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sign_mask) + q0;
        h1 = __uint_as_float(i1 ^ sign_mask) + q1;
        h2 = __uint_as_float(i2 ^ sign_mask) + q2;
        h3 = __uint_as_float(i3 ^ sign_mask) + q3;
    }

    v0 = h0 * WHT128_RSCALE;
    v1 = h1 * WHT128_RSCALE;
    v2 = h2 * WHT128_RSCALE;
    v3 = h3 * WHT128_RSCALE;
}

#if defined(__HIP_PLATFORM_AMD__)
// Hardware v_dot2_f32_f16 (single-instruction FP16 dot2 -> FP32 accumulate on RDNA2/3/3.5/4).
using hf_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_f16_acc(uint32_t u, uint32_t v, float acc) {
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hf_f16x2_t, u),
                                  __builtin_bit_cast(hf_f16x2_t, v),
                                  acc, false);
#else
    const float2 fu = __half22float2(*reinterpret_cast<const half2*>(&u));
    const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&v));
    return fmaf(fu.x, fv.x, fmaf(fu.y, fv.y, acc));
#endif
}

// Native RDNA3 / RDNA3.5 (gfx11) and RDNA4 (gfx12) Wave32 16x16x16 FP16->FP32 WMMA helpers.
// Note: clang's host pass does not define __gfx11xx__/__gfx12xx__, so CMake defines
// NEFON_HIP_WMMA_GFX11 / NEFON_HIP_WMMA_GFX12 and the builtin call is guarded by __HIP_DEVICE_COMPILE__.
#if defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define NEFON_HIP_HAS_WMMA 1
using wmma_hv_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_fv8_t = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int /*hi*/) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Prevent LLVM -O3 from sinking v_wmma into divergent lane-predicated blocks (e.g. if (l16 < 8)).
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 2 * i + hi; }

#elif defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
#define NEFON_HIP_HAS_WMMA 1
using wmma_hv_t = _Float16 __attribute__((ext_vector_type(8)));
using wmma_fv8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_hv_t ld_wmma_hv(const void* p, int hi) {
    const uint4 a = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(p) + hi * 8);
    return __builtin_bit_cast(wmma_hv_t, a);
}

__device__ __forceinline__ wmma_fv8_t wmma_f16_f32_16x16x16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    wmma_fv8_t res = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    asm volatile("" : "+v"(res));
    return res;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ int wmma_acc_row(int i, int hi) { return 8 * hi + i; }
#else
#define NEFON_HIP_HAS_WMMA 0
#endif

#if NEFON_HIP_HAS_WMMA
// Convert Ampere m16n8k16 Operand-A registers (a0,a1,a2,a3 holding W[16][16] across the warp)
// into native RDNA3/3.5/4 Wave32 16x16x16 WMMA operand layout (zero shared memory).
// Note: use an opaque mask barrier so LLVM -O3 cannot sink __shfl (ds_bpermute) into a
// divergent branch where source lanes would be masked off in EXEC.
__device__ __forceinline__ wmma_hv_t mma_a_to_wmma_hv(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int lane
) {
    const int l16 = lane & 15;
    const int g_src = l16 & 7;
    const int base = g_src << 2;
    uint32_t m = (l16 >= 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
    auto sel = [m](uint32_t lo, uint32_t hi_v) -> uint32_t {
        return (lo & ~m) | (hi_v & m);
    };
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = lane >> 4;
    const uint32_t s0_lo = hi ? a2 : a0;
    const uint32_t s0_hi = hi ? a3 : a1;
    uint32_t r0 = __shfl(s0_lo, base | 0, 32), r1 = __shfl(s0_lo, base | 1, 32);
    uint32_t r2 = __shfl(s0_lo, base | 2, 32), r3 = __shfl(s0_lo, base | 3, 32);
    uint32_t h0 = __shfl(s0_hi, base | 0, 32), h1 = __shfl(s0_hi, base | 1, 32);
    uint32_t h2 = __shfl(s0_hi, base | 2, 32), h3 = __shfl(s0_hi, base | 3, 32);
    uint4 u = make_uint4(sel(r0, h0), sel(r1, h1), sel(r2, h2), sel(r3, h3));
    return __builtin_bit_cast(wmma_hv_t, u);
#else
    uint32_t r0 = __shfl(a0, base | 0, 32), r1 = __shfl(a0, base | 1, 32);
    uint32_t r2 = __shfl(a0, base | 2, 32), r3 = __shfl(a0, base | 3, 32);
    uint32_t h0 = __shfl(a1, base | 0, 32), h1 = __shfl(a1, base | 1, 32);
    uint32_t h2 = __shfl(a1, base | 2, 32), h3 = __shfl(a1, base | 3, 32);
    uint32_t r4 = __shfl(a2, base | 0, 32), r5 = __shfl(a2, base | 1, 32);
    uint32_t r6 = __shfl(a2, base | 2, 32), r7 = __shfl(a2, base | 3, 32);
    uint32_t h4 = __shfl(a3, base | 0, 32), h5 = __shfl(a3, base | 1, 32);
    uint32_t h6 = __shfl(a3, base | 2, 32), h7 = __shfl(a3, base | 3, 32);
    wmma_u32x8_t v = {
        sel(r0, h0), sel(r1, h1), sel(r2, h2), sel(r3, h3),
        sel(r4, h4), sel(r5, h5), sel(r6, h6), sel(r7, h7)
    };
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}

// Convert Ampere m16n8k16 Operand-B registers (b0,b1 holding 8 rows x 16 cols across the warp)
// into native 16x16x16 WMMA operand layout (rows 0..7 valid, rows 8..15 zero-padded).
__device__ __forceinline__ wmma_hv_t mma_b8_to_wmma_hv(uint32_t b0, uint32_t b1, int lane) {
    const int l16 = lane & 15;
    const int base = (l16 & 7) << 2;
    uint32_t m = (l16 < 8) ? 0xFFFFFFFFu : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(m));
#endif
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = lane >> 4;
    const uint32_t s = hi ? b1 : b0;
    uint32_t r0 = __shfl(s, base | 0, 32), r1 = __shfl(s, base | 1, 32);
    uint32_t r2 = __shfl(s, base | 2, 32), r3 = __shfl(s, base | 3, 32);
    uint4 u = make_uint4(r0 & m, r1 & m, r2 & m, r3 & m);
    return __builtin_bit_cast(wmma_hv_t, u);
#else
    uint32_t r0 = __shfl(b0, base | 0, 32), r1 = __shfl(b0, base | 1, 32);
    uint32_t r2 = __shfl(b0, base | 2, 32), r3 = __shfl(b0, base | 3, 32);
    uint32_t r4 = __shfl(b1, base | 0, 32), r5 = __shfl(b1, base | 1, 32);
    uint32_t r6 = __shfl(b1, base | 2, 32), r7 = __shfl(b1, base | 3, 32);
    wmma_u32x8_t v = {
        r0 & m, r1 & m, r2 & m, r3 & m,
        r4 & m, r5 & m, r6 & m, r7 & m
    };
    return __builtin_bit_cast(wmma_hv_t, v);
#endif
}
#endif

// Wave32 HIP implementations matching exact PTX mma.sync.aligned.m16n8k* fragment layouts.
__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    return __float_as_uint(x);
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const float fa0 = __uint_as_float(a0);
    const float fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2);
    const float fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0);
    const float fb1 = __uint_as_float(b1);

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int src_a  = (g << 2) | kg;
        const int src_b0 = (t << 3) | kg;
        const int src_b1 = src_b0 | 4;

        const float ra0 = __shfl(fa0, src_a, 32);
        const float ra1 = __shfl(fa1, src_a, 32);
        const float ra2 = __shfl(fa2, src_a, 32);
        const float ra3 = __shfl(fa3, src_a, 32);

        const float rb0_0 = __shfl(fb0, src_b0, 32);
        const float rb1_0 = __shfl(fb1, src_b0, 32);
        const float rb0_1 = __shfl(fb0, src_b1, 32);
        const float rb1_1 = __shfl(fb1, src_b1, 32);

        d0 = fmaf(ra0, rb0_0, fmaf(ra2, rb1_0, d0));
        d1 = fmaf(ra0, rb0_1, fmaf(ra2, rb1_1, d1));
        d2 = fmaf(ra1, rb0_0, fmaf(ra3, rb1_0, d2));
        d3 = fmaf(ra1, rb0_1, fmaf(ra3, rb1_1, d3));
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int src_a  = (g << 2) | kg;
        const int src_b0 = (t << 3) | kg;
        const int src_b1 = src_b0 | 4;

        const uint32_t ra0 = __shfl(a0, src_a, 32);
        const uint32_t ra1 = __shfl(a1, src_a, 32);
        const uint32_t ra2 = __shfl(a2, src_a, 32);
        const uint32_t ra3 = __shfl(a3, src_a, 32);

        const uint32_t rb0_0 = __shfl(b0, src_b0, 32);
        const uint32_t rb1_0 = __shfl(b1, src_b0, 32);
        const uint32_t rb0_1 = __shfl(b0, src_b1, 32);
        const uint32_t rb1_1 = __shfl(b1, src_b1, 32);

        d0 = dot2_f16_acc(ra0, rb0_0, dot2_f16_acc(ra2, rb1_0, d0));
        d1 = dot2_f16_acc(ra0, rb0_1, dot2_f16_acc(ra2, rb1_1, d1));
        d2 = dot2_f16_acc(ra1, rb0_0, dot2_f16_acc(ra3, rb1_0, d2));
        d3 = dot2_f16_acc(ra1, rb0_1, dot2_f16_acc(ra3, rb1_1, d3));
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
    mma_m16n8k16_f32_f16(f01.x, f01.y, f23.x, f23.y, a0, a1, a2, a3, b0, b1);
    half2 h01 = __float22half2_rn(f01);
    half2 h23 = __float22half2_rn(f23);
    d01 = *reinterpret_cast<const uint32_t*>(&h01);
    d23 = *reinterpret_cast<const uint32_t*>(&h23);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
}

__device__ __forceinline__ void cp_async_commit() {}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {}
#else
// Inline PTX mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 (sm_80/sm_86 71-TFLOPS TF32!)
__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// GA102 full-rate 142-TFLOPS mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// cp.async.cg.shared.global (16-byte global -> shared bypass L1)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(glob_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

} // namespace hf
