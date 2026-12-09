#pragma once
// CUDA device intrinsics compatibility for wave32 AMD HIP targets (RDNA2/3/3.5/4).
// Adapted from Strata's hip_compat/intrinsics.hpp, extended with unsigned __dp4a
// (required for EXL3 mul1 codebook decoding), __funnelshift_r, and __any_sync.

#if defined(__HIPCC__)
#include <hip/hip_version.h>
#include <cstdint>

namespace nefon::hip_compat {

__device__ __forceinline__ int signed_byte(uint32_t word, int lane) {
    const unsigned value = (word >> (lane * 8)) & 0xffu;
    return value < 0x80u ? static_cast<int>(value) : static_cast<int>(value) - 0x100;
}

// Signed __dp4a: four signed byte products accumulated modulo 2^32.
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        sum += static_cast<uint32_t>(signed_byte(ua, lane) * signed_byte(ub, lane));
    }
    return static_cast<int>(sum);
#endif
}

// Unsigned __dp4a: four UNSIGNED byte products accumulated modulo 2^32.
// Critical for EXL3 mul1 codebook: __dp4a(x0, 0x01010101u, EXL3_MUL1_ACC).
__device__ __forceinline__ uint32_t dp4a(uint32_t a, uint32_t b, uint32_t c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
    return static_cast<uint32_t>(__builtin_amdgcn_sudot4(false, static_cast<int>(a), false, static_cast<int>(b), static_cast<int>(c), false));
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)) && __has_builtin(__builtin_amdgcn_udot4)
    return __builtin_amdgcn_udot4(a, b, c, false);
#else
    uint32_t sum = c;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        uint32_t ba = (a >> (lane * 8)) & 0xffu;
        uint32_t bb = (b >> (lane * 8)) & 0xffu;
        sum += ba * bb;
    }
    return sum;
#endif
}

// CUDA's __byte_perm mapped directly to single-instruction v_perm_b32.
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

// CUDA's __funnelshift_r(lo, hi, shift): extracts 32 bits from {hi:lo} >> (shift & 31).
__device__ __forceinline__ uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
    return __builtin_amdgcn_alignbit(hi, lo, shift & 31u);
}

// Wave32 syncwarp: accepts full wave (0xFFFFFFFFu), half-wave (0xFFFFu), or 0 args.
__device__ __forceinline__ void syncwarp(uint64_t /*mask*/ = 0xffffffffull) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t /*mask*/, T value, int lane_mask, int width = 32) {
    return __shfl_xor(value, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t /*mask*/, T value, unsigned delta, int width = 32) {
    return __shfl_down(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t /*mask*/, T value, unsigned delta, int width = 32) {
    return __shfl_up(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t /*mask*/, T value, int source_lane, int width = 32) {
    return __shfl(value, source_lane, width);
}

__device__ __forceinline__ uint32_t ballot_sync(uint32_t /*mask*/, int predicate) {
    return static_cast<uint32_t>(__ballot(predicate));
}

__device__ __forceinline__ int any_sync(uint32_t /*mask*/, int predicate) {
    return __any(predicate);
}

__device__ __forceinline__ int all_sync(uint32_t /*mask*/, int predicate) {
    return __all(predicate);
}

} // namespace nefon::hip_compat

#define __dp4a(a, b, c) (::nefon::hip_compat::dp4a((a), (b), (c)))
#define __byte_perm(x, y, s) (::nefon::hip_compat::byte_perm((x), (y), (s)))
#define __funnelshift_r(lo, hi, s) (::nefon::hip_compat::funnelshift_r((lo), (hi), (s)))
#define __shfl_xor_sync(...) (::nefon::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_down_sync(...) (::nefon::hip_compat::shfl_down_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::nefon::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::nefon::hip_compat::shfl_sync(__VA_ARGS__))
#define __ballot_sync(mask, predicate) (::nefon::hip_compat::ballot_sync((mask), (predicate)))
#define __any_sync(mask, predicate) (::nefon::hip_compat::any_sync((mask), (predicate)))
#define __all_sync(mask, predicate) (::nefon::hip_compat::all_sync((mask), (predicate)))
#define __syncwarp(...) (::nefon::hip_compat::syncwarp(__VA_ARGS__))

#endif // defined(__HIPCC__)
