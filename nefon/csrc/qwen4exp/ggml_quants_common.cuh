#pragma once
// Internal shared device/host helpers for the split ggml_quants translation units.
#include "ggml_quants.cuh"
#include "ggml_iq_tables.cuh"
#include "rdna_barrier.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hf {
namespace ggml_q {

// Host-side launchers for shared BF16 strided epilogue kernels (defined in ggml_quants.cu)
void launch_bf16_tile_to_f32_strided_vec4(
    const __nv_bfloat16* y_bf16_scratch, float* y_f32,
    int M, int N, int n0, int tn, cudaStream_t stream);

void launch_bf16_gate_up_silu_strided_vec4(
    const __nv_bfloat16* gate_tile_bf16, const __nv_bfloat16* up_tile_bf16,
    __nv_bfloat16* y_bf16_out,
    int M, int N, int n0, int tn, cudaStream_t stream);

static inline bool ggml_is_small_uma_igpu() {
    return ::hf::nefon_gpu_profile().is_small_uma;
}

static inline int ggml_wmma_group_m() {
    return ::hf::nefon_gpu_profile().wmma_group_m;
}

__device__ __forceinline__ void ggml_swizzle_cta_mn(int group_m, int& out_tile_m, int& out_tile_n) {
    if (group_m <= 1) {
        out_tile_m = int(blockIdx.y);
        out_tile_n = int(blockIdx.x);
    } else {
        const int num_n = int(gridDim.x);
        const int num_m = int(gridDim.y);
        const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
        const int group_size = group_m * num_n;
        const int group_id = linear / group_size;
        const int first_m = group_id * group_m;
        const int cur_gm = min(group_m, num_m - first_m);
        const int in_group = linear - group_id * group_size;
        out_tile_m = first_m + (in_group % cur_gm);
        out_tile_n = in_group / cur_gm;
    }
}

__host__ __device__ __forceinline__ size_t iq_t32_tile_index(int tn32, int sb, int n_tiles32, int n_sb) {
    const int band0 = tn32 & ~31;
    const int band_len = (n_tiles32 - band0 < 32) ? (n_tiles32 - band0) : 32;
    const int local = tn32 & 31;
    return size_t(band0) * size_t(n_sb) + size_t(sb) * size_t(band_len) + size_t(local);
}

struct Q4kQuadSpec {
    const uint8_t* w[4];
    float* y[4];
    int n[4];
    int cta_off[5];
};

namespace {

// Portable IEEE-754 fp16 -> fp32 conversion for host & device
__host__ __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
#else
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ uint16_t load_u16(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
#else
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
#endif
}

__host__ __device__ __forceinline__ uint32_t load_u32(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
#endif
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__host__ __device__ __forceinline__ uint32_t ksigns_parity(uint32_t x7) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return x7 | ((uint32_t(__popc(x7)) & 1u) << 7);
#else
    return x7 | ((uint32_t(__builtin_popcount(x7)) & 1u) << 7);
#endif
}

// ============================================================================
// Unified Bit-Exact 32-Element Group Dequantizer (Host + Device)
// Every supported GGML type divides cleanly into 32-element groups g32 = 0..K/32-1.
// ============================================================================
template <uint32_t TYPE>
__host__ __device__ __forceinline__ void dequant_group32(const uint8_t* __restrict__ row, int g32, float out[32]) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
    const auto* tbl_iq1s   = d_iq1s_grid;
#else
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
    const auto* tbl_iq1s   = h_iq1s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::F32)) {
        const float* p = reinterpret_cast<const float*>(row) + size_t(g32) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = p[j];
    } else if constexpr (TYPE == uint32_t(GgmlType::F16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = fp16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = bf16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = float(int(qs[j] & 0x0Fu) - 8) * d;
            out[j + 16] = float(int(qs[j] >> 4)    - 8) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = int(((qh >> j) << 4) & 0x10u);
            const int xh1 = int((qh >> (j + 12)) & 0x10u);
            out[j]      = float((int(qs[j] & 0x0Fu) | xh0) - 16) * d;
            out[j + 16] = float((int(qs[j] >> 4)    | xh1) - 16) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = float(qs[j]) * d;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        // 64 elems per 18-byte block: fp16 d + 16B sequential 2-bit quants, val = (q - 1) * d
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int e0 = (g32 & 1) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + (e >> 2)] >> ((e & 3) * 2)) & 3;
            out[j] = float(q - 1) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = d * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] & 0x0Fu) - dm;
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] >> 4) - dm;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint8_t u = uint8_t(1u << ib);
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] & 0x0Fu) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] >> 4) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_off = (qtr & 1) * 32;
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q = int(((ql[ql_off + l] >> ql_shr) & 0x0Fu) | (((qh[l] >> qh_shr) & 3u) << 4)) - 32;
            out[l] = d * float(sc[sc_off + is]) * float(q);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = dl * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = dl * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((sg & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t signs = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t signs = ksigns_parity(uint32_t(q16 >> 9));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 50;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t qh = load_u16(b + 34 + ib * 2);
        const float dl = d * float(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint8_t* qs = b + 2 + ib * 4;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
            const uint64_t g = tbl_iq1s[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>(uint8_t((g >> (8 * j)) & 0xFFu));
                out[l * 8 + j] = dl * (float(gv) + delta);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_M)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 56;
        const uint16_t sc0 = load_u16(b + 48);
        const uint16_t sc1 = load_u16(b + 50);
        const uint16_t sc2 = load_u16(b + 52);
        const uint16_t sc3 = load_u16(b + 54);
        const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_bits_to_f32(d_u16);
        const uint16_t sc_ib = load_u16(b + 48 + (ib >> 1) * 2);
        const int sh = 6 * (ib & 1);
        const float dl1 = d * float(2 * ((sc_ib >> (sh + 0)) & 7u) + 1);
        const float dl2 = d * float(2 * ((sc_ib >> (sh + 3)) & 7u) + 1);
        const uint8_t* qs = b + ib * 4;
        const uint8_t* qh = b + 32 + ib * 2;
        const uint32_t idxs[4] = {
            uint32_t(qs[0]) | ((uint32_t(qh[0]) << 8) & 0x700u),
            uint32_t(qs[1]) | ((uint32_t(qh[0]) << 4) & 0x700u),
            uint32_t(qs[2]) | ((uint32_t(qh[1]) << 8) & 0x700u),
            uint32_t(qs[3]) | ((uint32_t(qh[1]) << 4) & 0x700u)
        };
        const float deltas[4] = {
            (qh[0] & 0x08u) ? -0.125f : 0.125f,
            (qh[0] & 0x80u) ? -0.125f : 0.125f,
            (qh[1] & 0x08u) ? -0.125f : 0.125f,
            (qh[1] & 0x80u) ? -0.125f : 0.125f
        };
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const float delta = deltas[l];
            const uint64_t g = tbl_iq1s[idxs[l]];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>(uint8_t((g >> (8 * j)) & 0xFFu));
                out[l * 8 + j] = dl * (float(gv) + delta);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 84;
        const uint8_t* scales = b + 0;
        const uint8_t* qs = b + 16 + (ib >> 2) * 32 + ((ib & 1) ? 16 : 0);
        const int shift = ((ib & 3) >> 1) * 4;
        // Q2_K layout: 2 halves of 128 elems, each 128 = 4 groups of 32 (shift 0,2,4,6 across 32 bytes)
        const int half128 = ib >> 2;
        const int sub = ib & 3; // 0..3 -> shift = 0,2,4,6
        const uint8_t* qptr = b + 16 + half128 * 32;
        const float d    = fp16_bits_to_f32(load_u16(b + 80));
        const float dmin = fp16_bits_to_f32(load_u16(b + 82));
        const uint8_t sc0 = scales[half128 * 8 + sub * 2 + 0];
        const uint8_t sc1 = scales[half128 * 8 + sub * 2 + 1];
        const float dl0 = d * float(sc0 & 0x0Fu), ml0 = dmin * float(sc0 >> 4);
        const float dl1 = d * float(sc1 & 0x0Fu), ml1 = dmin * float(sc1 >> 4);
        const int sh = sub * 2;
        (void)qs; (void)shift;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            out[l]      = dl0 * float((qptr[l]      >> sh) & 3u) - ml0;
            out[l + 16] = dl1 * float((qptr[l + 16] >> sh) & 3u) - ml1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q3_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const uint8_t* hmask = b + 0;
        const uint8_t* qs    = b + 32;
        const uint8_t* sc_p  = b + 96;
        const float d_all = fp16_bits_to_f32(load_u16(b + 108));
        // Unpack 16 6-bit scales
        uint32_t aux[4];
        aux[0] = load_u32(sc_p + 0);
        aux[1] = load_u32(sc_p + 4);
        aux[2] = load_u32(sc_p + 8);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

        const int half128 = ib >> 2;
        const int sub = ib & 3;
        const uint8_t* qptr = qs + half128 * 32;
        const int sh = sub * 2;
        const uint8_t m = uint8_t(1u << ib);
        const float dl0 = d_all * float(int(scales[ib * 2 + 0]) - 32);
        const float dl1 = d_all * float(int(scales[ib * 2 + 1]) - 32);
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int q0 = int((qptr[l]      >> sh) & 3u) - ((hmask[l]      & m) ? 0 : 4);
            const int q1 = int((qptr[l + 16] >> sh) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
            out[l]      = dl0 * float(q0);
            out[l + 16] = dl1 * float(q1);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = 0.0f;
    }
}

__host__ __device__ __forceinline__ float4 load_f4(const float* p) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<const float4*>(p);
#else
    return float4{p[0], p[1], p[2], p[3]};
#endif
}

__host__ __device__ __forceinline__ float dot4_u32_signed(uint32_t g, uint32_t signs, float4 x) {
    const float v0 = float(g & 0xFFu);
    const float v1 = float((g >> 8) & 0xFFu);
    const float v2 = float((g >> 16) & 0xFFu);
    const float v3 = float(g >> 24);
    const float x0 = (signs & 1u) ? -x.x : x.x;
    const float x1 = (signs & 2u) ? -x.y : x.y;
    const float x2 = (signs & 4u) ? -x.z : x.z;
    const float x3 = (signs & 8u) ? -x.w : x.w;
    return fmaf(v0, x0, fmaf(v1, x1, fmaf(v2, x2, v3 * x3)));
}

// Direct-register, float4-vectorized 32-element quantized dot product.
// Eliminates the float w[32] local array (cuts VGPRs from 97-142 down to <= 48-64 for 2-4x occupancy!)
// and factors out block scales once per group/subgroup instead of 32x per element.
template <uint32_t TYPE>
__host__ __device__ __forceinline__ float dot_group32(const uint8_t* __restrict__ row, int g32, const float* __restrict__ x32) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
    const auto* tbl_iq1s   = d_iq1s_grid;
#else
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
    const auto* tbl_iq1s   = h_iq1s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2 + ((g32 & 1) ? 8 : 0);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t q = qs[k];
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(int(q & 3u) - 1), x.x,
                  fmaf(float(int((q >> 2) & 3u) - 1), x.y,
                  fmaf(float(int((q >> 4) & 3u) - 1), x.z,
                  fmaf(float(int(q >> 6) - 1), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4 * k + 0], q1 = qs[4 * k + 1];
            const uint8_t q2 = qs[4 * k + 2], q3 = qs[4 * k + 3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = load_u32(qs + 4 * k);
            const uint32_t q0 = q4 & 0xFFu, q1 = (q4 >> 8) & 0xFFu;
            const uint32_t q2 = (q4 >> 16) & 0xFFu, q3 = q4 >> 24;
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return dl * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t sg = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            acc += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint32_t sg = signs[l];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 50;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t qh = load_u16(b + 34 + ib * 2);
        const float dl = d * float(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint8_t* qs = b + 2 + ib * 4;
        float sum_gx = 0.0f;
        float sum_x = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
            const uint64_t g = tbl_iq1s[idx];
            const float4 x_lo = load_f4(x32 + l * 8);
            const float4 x_hi = load_f4(x32 + l * 8 + 4);
            const uint32_t g_lo = static_cast<uint32_t>(g & 0xFFFFFFFFu);
            const uint32_t g_hi = static_cast<uint32_t>(g >> 32);
            sum_gx += float(static_cast<int8_t>(uint8_t(g_lo & 0xFFu))) * x_lo.x;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 8) & 0xFFu))) * x_lo.y;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 16) & 0xFFu))) * x_lo.z;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 24) & 0xFFu))) * x_lo.w;
            sum_gx += float(static_cast<int8_t>(uint8_t(g_hi & 0xFFu))) * x_hi.x;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 8) & 0xFFu))) * x_hi.y;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 16) & 0xFFu))) * x_hi.z;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 24) & 0xFFu))) * x_hi.w;
            sum_x += (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w) + (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);
        }
        return dl * (sum_gx + delta * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_M)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 56;
        const uint16_t sc0 = load_u16(b + 48);
        const uint16_t sc1 = load_u16(b + 50);
        const uint16_t sc2 = load_u16(b + 52);
        const uint16_t sc3 = load_u16(b + 54);
        const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_bits_to_f32(d_u16);
        const uint16_t sc_ib = load_u16(b + 48 + (ib >> 1) * 2);
        const int sh = 6 * (ib & 1);
        const float dl1 = d * float(2 * ((sc_ib >> (sh + 0)) & 7u) + 1);
        const float dl2 = d * float(2 * ((sc_ib >> (sh + 3)) & 7u) + 1);
        const uint8_t* qs = b + ib * 4;
        const uint8_t* qh = b + 32 + ib * 2;
        const uint32_t idxs[4] = {
            uint32_t(qs[0]) | ((uint32_t(qh[0]) << 8) & 0x700u),
            uint32_t(qs[1]) | ((uint32_t(qh[0]) << 4) & 0x700u),
            uint32_t(qs[2]) | ((uint32_t(qh[1]) << 8) & 0x700u),
            uint32_t(qs[3]) | ((uint32_t(qh[1]) << 4) & 0x700u)
        };
        const float deltas[4] = {
            (qh[0] & 0x08u) ? -0.125f : 0.125f,
            (qh[0] & 0x80u) ? -0.125f : 0.125f,
            (qh[1] & 0x08u) ? -0.125f : 0.125f,
            (qh[1] & 0x80u) ? -0.125f : 0.125f
        };
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const float delta = deltas[l];
            const uint64_t g = tbl_iq1s[idxs[l]];
            const float4 x_lo = load_f4(x32 + l * 8);
            const float4 x_hi = load_f4(x32 + l * 8 + 4);
            const uint32_t g_lo = static_cast<uint32_t>(g & 0xFFFFFFFFu);
            const uint32_t g_hi = static_cast<uint32_t>(g >> 32);
            float sum_gx = 0.0f;
            sum_gx += float(static_cast<int8_t>(uint8_t(g_lo & 0xFFu))) * x_lo.x;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 8) & 0xFFu))) * x_lo.y;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 16) & 0xFFu))) * x_lo.z;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_lo >> 24) & 0xFFu))) * x_lo.w;
            sum_gx += float(static_cast<int8_t>(uint8_t(g_hi & 0xFFu))) * x_hi.x;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 8) & 0xFFu))) * x_hi.y;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 16) & 0xFFu))) * x_hi.z;
            sum_gx += float(static_cast<int8_t>(uint8_t((g_hi >> 24) & 0xFFu))) * x_hi.w;
            const float sum_x = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w) + (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);
            acc += dl * (sum_gx + delta * sum_x);
        }
        return acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        float sum_q = 0.0f, sum_x = 0.0f;
        const int shift = (ib & 1) ? 4 : 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q4 = load_u32(ql + 4 * k) >> shift;
            const float4 x = load_f4(x32 + k * 4);
            sum_q = fmaf(float(q4 & 0x0Fu), x.x,
                    fmaf(float((q4 >> 8) & 0x0Fu), x.y,
                    fmaf(float((q4 >> 16) & 0x0Fu), x.z,
                    fmaf(float((q4 >> 24) & 0x0Fu), x.w, sum_q))));
            sum_x += (x.x + x.y) + (x.z + x.w);
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint32_t u = uint32_t(1u << ib);
        float sum_q = 0.0f, sum_x = 0.0f;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int(ql4 & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 8) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int((ql4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int((ql4 >> 4) & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int(ql4 >> 28) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64 + (qtr & 1) * 32;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s0 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s0))));
        }
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s1 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s1))));
        }
        return d * fmaf(float(sc[sc_off]), s0, float(sc[sc_off + 1]) * s1);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(qs[4*k+0]), x.x,
                  fmaf(float(qs[4*k+1]), x.y,
                  fmaf(float(qs[4*k+2]), x.z,
                  fmaf(float(qs[4*k+3]), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4*k+0], q1 = qs[4*k+1], q2 = qs[4*k+2], q3 = qs[4*k+3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(int(q0 & 0x0Fu) - 8), xlo.x,
                  fmaf(float(int(q1 & 0x0Fu) - 8), xlo.y,
                  fmaf(float(int(q2 & 0x0Fu) - 8), xlo.z,
                  fmaf(float(int(q3 & 0x0Fu) - 8), xlo.w,
                  fmaf(float(int(q0 >> 4) - 8), xhi.x,
                  fmaf(float(int(q1 >> 4) - 8), xhi.y,
                  fmaf(float(int(q2 >> 4) - 8), xhi.z,
                  fmaf(float(int(q3 >> 4) - 8), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            const int j0 = 4 * k;
            const int a0 = (int(qs[j0+0] & 0x0Fu) | int(((qh >> (j0+0)) << 4) & 0x10u)) - 16;
            const int a1 = (int(qs[j0+1] & 0x0Fu) | int(((qh >> (j0+1)) << 4) & 0x10u)) - 16;
            const int a2 = (int(qs[j0+2] & 0x0Fu) | int(((qh >> (j0+2)) << 4) & 0x10u)) - 16;
            const int a3 = (int(qs[j0+3] & 0x0Fu) | int(((qh >> (j0+3)) << 4) & 0x10u)) - 16;
            const int b0 = (int(qs[j0+0] >> 4)    | int((qh >> (j0+12)) & 0x10u)) - 16;
            const int b1 = (int(qs[j0+1] >> 4)    | int((qh >> (j0+13)) & 0x10u)) - 16;
            const int b2 = (int(qs[j0+2] >> 4)    | int((qh >> (j0+14)) & 0x10u)) - 16;
            const int b3 = (int(qs[j0+3] >> 4)    | int((qh >> (j0+15)) & 0x10u)) - 16;
            acc = fmaf(float(a0), xlo.x, fmaf(float(a1), xlo.y, fmaf(float(a2), xlo.z, fmaf(float(a3), xlo.w,
                  fmaf(float(b0), xhi.x, fmaf(float(b1), xhi.y, fmaf(float(b2), xhi.z, fmaf(float(b3), xhi.w, acc))))))));
        }
        return d * acc;
    } else {
        float w[32];
        dequant_group32<TYPE>(row, g32, w);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
        }
        return acc;
    }
}

} // namespace

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
namespace {

using wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using wmma_f32x8_t   = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_bf16x16_t ld_bf16x16_wmma(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

__device__ __forceinline__ wmma_f32x8_t wmma_bf16_16x16x16(wmma_bf16x16_t a, wmma_bf16x16_t b, wmma_f32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_bf16_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a); ua += 0x7FFFu + ((ua >> 16) & 1u);
    uint32_t ub = __float_as_uint(b); ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ void store_f32x32_to_bf16_lds(const float vals[32], __nv_bfloat16* dst) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint16_t h[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = __float_as_uint(vals[k * 8 + j]);
            u += 0x7FFFu + ((u >> 16) & 1u);
            h[j] = uint16_t(u >> 16);
        }
        uint4 v;
        v.x = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
        v.y = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
        v.z = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
        v.w = uint32_t(h[6]) | (uint32_t(h[7]) << 16);
        d4[k] = v;
    }
}

using wmma_iu8x16_t = int __attribute__((ext_vector_type(4)));
using wmma_i32x8_t  = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_i32x8_t wmma_iu8_16x16x16(wmma_iu8x16_t a, wmma_iu8x16_t b, wmma_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
}

__device__ __forceinline__ wmma_i32x8_t wmma_i8_16x16x16(wmma_iu8x16_t a, wmma_iu8x16_t b, wmma_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

__device__ __forceinline__ wmma_bf16x16_t ld_bf16x16_wmma_swiz(
    const __nv_bfloat16* __restrict__ row_ptr, int row_id, int ks)
{
    const uint4* r4 = reinterpret_cast<const uint4*>(row_ptr);
    const int sw = row_id & 7;
    const uint4 a = r4[(ks * 2 + 0) ^ sw];
    const uint4 b = r4[(ks * 2 + 1) ^ sw];
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

typedef uint32_t gfx11_u32x4_t __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ uint4 gfx11_nt_load_u4(const void* ptr) {
    return __builtin_bit_cast(
        uint4, __builtin_nontemporal_load(reinterpret_cast<const gfx11_u32x4_t*>(ptr)));
}
static __device__ __forceinline__ int gfx11_sdot4(int a_i8x4, uint32_t b_u8x4, int c) {
#if __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a_i8x4, false, int(b_u8x4), c, false);
#else
    int acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int a_v = int(int8_t((a_i8x4 >> (i * 8)) & 0xFF));
        int b_v = int((b_u8x4 >> (i * 8)) & 0xFFu);
        acc += a_v * b_v;
    }
    return acc;
#endif
}

__device__ __forceinline__ uint32_t pack_u32_signed(uint32_t g, uint32_t sg4) {
    // All IQ2/IQ3 grid bytes are strictly in [1..62] (zero never appears), so
    // two's-complement byte negation (g ^ m) + bits never carries across bytes!
    const uint32_t bits = ((sg4 & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (bits << 8) - bits;
    return (g ^ m) + bits;
}

// Register-only 4-lane IQ4_NL LUT lookup (zero global/LDS memory loads):
// maps 4 packed nibbles (each byte in 0..15) through d_kvalues_iq4nl[16]
// = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}.
__device__ __forceinline__ uint32_t iq4nl_lookup4_u32(uint32_t nibs4) {
    constexpr uint32_t W0 = 0xBFAD9881u; // [-127, -104, -83, -65]
    constexpr uint32_t W1 = 0xF6EADDCFu; // [ -49,  -35, -22, -10]
    constexpr uint32_t W2 = 0x26190D01u; // [   1,   13,  25,  38]
    constexpr uint32_t W3 = 0x71594535u; // [  53,   69,  89, 113]
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(W1, W0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(W3, W2, sel);
#else
    const uint32_t sel_c = (nibs4 & 7u) | (((nibs4 >> 8) & 7u) << 4) |
                           (((nibs4 >> 16) & 7u) << 8) | (((nibs4 >> 24) & 7u) << 12);
    const uint32_t lo = __byte_perm(W0, W1, sel_c);
    const uint32_t hi = __byte_perm(W2, W3, sel_c);
#endif
    const uint32_t mask = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~mask) | (hi & mask);
}

template <uint32_t TYPE>
__device__ __forceinline__ void dequant_iq_group32_to_i8(
    const uint8_t* __restrict__ blk, int g,
    int8_t* __restrict__ dst32, float& db0, float& db1, float& dm0, float& dm1)
{
    dm0 = 0.0f; dm1 = 0.0f;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst32);
    if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint8_t* qs    = blk + 2 + g * 8;
        const uint8_t  qh_b  = blk[66 + g];
        const uint8_t* signs = blk + 74 + g * 4;
        const uint8_t  sc_b  = blk[106 + (g >> 1)];
        const int sc4 = (g & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        db0 = d * float(1 + 2 * sc4);
        db1 = db0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = d_iq3s_grid[idx1];
            const uint32_t g2 = d_iq3s_grid[idx2];
            const uint8_t sg = signs[l];
            dst_u32[2 * l + 0] = pack_u32_signed(g1, sg);
            dst_u32[2 * l + 1] = pack_u32_signed(g2, sg >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint8_t* qs = blk + 2 + g * 8;
        const uint32_t aux32 = load_u32(blk + 66 + g * 4);
        db0 = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        db1 = db0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = d_iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = d_iq3xxs_grid[qs[2 * l + 1]];
            dst_u32[2 * l + 0] = pack_u32_signed(g1, signs);
            dst_u32[2 * l + 1] = pack_u32_signed(g2, signs >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint32_t aux0 = load_u32(blk + 2 + g * 8);
        const uint32_t aux1 = load_u32(blk + 2 + g * 8 + 4);
        db0 = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        db1 = db0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t signs = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g64 = d_iq2xxs_grid[idx];
            dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), signs);
            dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), signs >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint8_t sc_b = blk[66 + g];
        db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = load_u16(blk + 2 + (4 * g + l) * 2);
            const uint64_t g64 = d_iq2xs_grid[q16 & 511u];
            const uint32_t signs = ksigns_parity(uint32_t(q16 >> 9));
            dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), signs);
            dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), signs >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint8_t* qs    = blk + 2 + g * 4;
        const uint8_t* signs = blk + 34 + g * 4;
        const uint8_t  qh_b  = blk[66 + g];
        const uint8_t  sc_b  = blk[74 + g];
        db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = d_iq2s_grid[idx];
            const uint8_t sg = signs[l];
            dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), sg);
            dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), sg >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint16_t scales_h = load_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const int ls = int((scales_l[g >> 1] >> (4 * (g & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * g)) & 3u) << 4);
        db0 = d * float(ls - 32);
        db1 = db0;
        const uint8_t* qs = blk + 8 + g * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = load_u32(qs + 4 * k);
            dst_u32[k]     = iq4nl_lookup4_u32(q4 & 0x0F0F0F0Fu);
            dst_u32[k + 4] = iq4nl_lookup4_u32((q4 >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q3_K)) {
        const uint8_t* hmask = blk + 0;
        const uint8_t* qs    = blk + 32;
        const uint8_t* sc_p  = blk + 96;
        const float d_all = fp16_bits_to_f32(load_u16(blk + 108));
        const int idx0 = g * 2;
        const int byte_idx = idx0 & 7;
        const int lo_sh = (idx0 & 8) ? 4 : 0;
        const int hi_sh = (idx0 >> 2) * 2;
        const int sc_off = (idx0 & 2);
        const int s0 = ((sc_p[byte_idx]     >> lo_sh) & 0x0F) | (((sc_p[8 + sc_off]     >> hi_sh) & 3) << 4);
        const int s1 = ((sc_p[byte_idx + 1] >> lo_sh) & 0x0F) | (((sc_p[8 + sc_off + 1] >> hi_sh) & 3) << 4);
        db0 = d_all * float(s0 - 32);
        db1 = d_all * float(s1 - 32);
        const int half128 = g >> 2;
        const int sub = g & 3;
        const uint8_t* qptr = qs + half128 * 32;
        const int sh = sub * 2;
        const uint8_t m = uint8_t(1u << g);
        const uint32_t hm_mask = 0x01010101u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4_0 = load_u32(qptr + k * 4);
            const uint32_t q4_1 = load_u32(qptr + 16 + k * 4);
            const uint32_t hm0  = load_u32(hmask + k * 4);
            const uint32_t hm1  = load_u32(hmask + 16 + k * 4);
            const uint32_t q0 = (q4_0 >> sh) & 0x03030303u;
            const uint32_t q1 = (q4_1 >> sh) & 0x03030303u;
            const uint32_t h0 = (hm0 >> g) & hm_mask;
            const uint32_t h1 = (hm1 >> g) & hm_mask;
            dst_u32[k]     = q0 | ((hm_mask - h0) * 0xFCu);
            dst_u32[k + 4] = q1 | ((hm_mask - h1) * 0xFCu);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_S)) {
        const float d = fp16_bits_to_f32(load_u16(blk + 0));
        const uint16_t qh = load_u16(blk + 34 + g * 2);
        db0 = d * float(2 * ((qh >> 12) & 7u) + 1) * 0.125f;
        db1 = db0;
        const int8_t dlt = (qh & 0x8000u) ? int8_t(-1) : int8_t(1);
        const uint8_t* qs = blk + 2 + g * 4;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
            const uint64_t g64 = d_iq1s_grid[idx];
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>(uint8_t((g64 >> (8 * j)) & 0xFFu)) * int8_t(8) + dlt;
                const int8_t v1 = static_cast<int8_t>(uint8_t((g64 >> (8 * (j + 4))) & 0xFFu)) * int8_t(8) + dlt;
                w0 |= (uint32_t(uint8_t(v0)) << (8 * j));
                w1 |= (uint32_t(uint8_t(v1)) << (8 * j));
            }
            dst_u32[2 * l + 0] = w0;
            dst_u32[2 * l + 1] = w1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_M)) {
        const uint16_t sc0 = load_u16(blk + 48);
        const uint16_t sc1 = load_u16(blk + 50);
        const uint16_t sc2 = load_u16(blk + 52);
        const uint16_t sc3 = load_u16(blk + 54);
        const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_bits_to_f32(d_u16);
        const uint16_t sc_ib = load_u16(blk + 48 + (g >> 1) * 2);
        const int sh = 6 * (g & 1);
        db0 = d * float(2 * ((sc_ib >> (sh + 0)) & 7u) + 1) * 0.125f;
        db1 = d * float(2 * ((sc_ib >> (sh + 3)) & 7u) + 1) * 0.125f;
        const uint8_t* qs = blk + g * 4;
        const uint8_t* qh = blk + 32 + g * 2;
        const uint32_t idxs[4] = {
            uint32_t(qs[0]) | ((uint32_t(qh[0]) << 8) & 0x700u),
            uint32_t(qs[1]) | ((uint32_t(qh[0]) << 4) & 0x700u),
            uint32_t(qs[2]) | ((uint32_t(qh[1]) << 8) & 0x700u),
            uint32_t(qs[3]) | ((uint32_t(qh[1]) << 4) & 0x700u)
        };
        const int8_t dlts[4] = {
            (qh[0] & 0x08u) ? int8_t(-1) : int8_t(1),
            (qh[0] & 0x80u) ? int8_t(-1) : int8_t(1),
            (qh[1] & 0x08u) ? int8_t(-1) : int8_t(1),
            (qh[1] & 0x80u) ? int8_t(-1) : int8_t(1)
        };
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = d_iq1s_grid[idxs[l]];
            const int8_t dlt = dlts[l];
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>(uint8_t((g64 >> (8 * j)) & 0xFFu)) * int8_t(8) + dlt;
                const int8_t v1 = static_cast<int8_t>(uint8_t((g64 >> (8 * (j + 4))) & 0xFFu)) * int8_t(8) + dlt;
                w0 |= (uint32_t(uint8_t(v0)) << (8 * j));
                w1 |= (uint32_t(uint8_t(v1)) << (8 * j));
            }
            dst_u32[2 * l + 0] = w0;
            dst_u32[2 * l + 1] = w1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* gb = blk + size_t(g) * 34;
        db0 = fp16_bits_to_f32(load_u16(gb + 0));
        db1 = db0;
        const uint8_t* qs = gb + 2;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst_u32[k] = load_u32(qs + 4 * k);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const uint8_t* scales = blk + 0;
        const int half128 = g >> 2;
        const int sub = g & 3;
        const uint8_t* qptr = blk + 16 + half128 * 32;
        const float d    = fp16_bits_to_f32(load_u16(blk + 80));
        const float dmin = fp16_bits_to_f32(load_u16(blk + 82));
        const uint8_t sc0 = scales[half128 * 8 + sub * 2 + 0];
        const uint8_t sc1 = scales[half128 * 8 + sub * 2 + 1];
        db0 = d * float(sc0 & 0x0Fu);
        db1 = d * float(sc1 & 0x0Fu);
        dm0 = dmin * float(sc0 >> 4);
        dm1 = dmin * float(sc1 >> 4);
        const int sh = sub * 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4_0 = load_u32(qptr + k * 4);
            const uint32_t q4_1 = load_u32(qptr + 16 + k * 4);
            dst_u32[k]     = (q4_0 >> sh) & 0x03030303u;
            dst_u32[k + 4] = (q4_1 >> sh) & 0x03030303u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        const uint8_t* b = blk + size_t(g >> 1) * 18;
        db0 = fp16_bits_to_f32(load_u16(b));
        db1 = db0;
        const uint8_t* qs = b + 2 + size_t(g & 1) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t qb = qs[k];
            const int8_t v0 = int8_t(int((qb >> 0) & 3) - 1);
            const int8_t v1 = int8_t(int((qb >> 2) & 3) - 1);
            const int8_t v2 = int8_t(int((qb >> 4) & 3) - 1);
            const int8_t v3 = int8_t(int((qb >> 6) & 3) - 1);
            dst_u32[k] = uint32_t(uint8_t(v0)) | (uint32_t(uint8_t(v1)) << 8) |
                         (uint32_t(uint8_t(v2)) << 16) | (uint32_t(uint8_t(v3)) << 24);
        }
    }
}

__device__ __forceinline__ int gfx11_sdot4_ss(int a_i8x4, int b_i8x4, int c) {
#if __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a_i8x4, true, b_i8x4, c, false);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a_i8x4, b_i8x4, c);
#else
    int s = c;
    s += int(int8_t(a_i8x4 & 0xFF)) * int(int8_t(b_i8x4 & 0xFF));
    s += int(int8_t((a_i8x4 >> 8) & 0xFF)) * int(int8_t((b_i8x4 >> 8) & 0xFF));
    s += int(int8_t((a_i8x4 >> 16) & 0xFF)) * int(int8_t((b_i8x4 >> 16) & 0xFF));
    s += int(int8_t((a_i8x4 >> 24) & 0xFF)) * int(int8_t((b_i8x4 >> 24) & 0xFF));
    return s;
#endif
}

__device__ __forceinline__ int sum16_i8_u4(uint4 v) {
    int s = gfx11_sdot4_ss(int(v.x), 0x01010101, 0);
    s = gfx11_sdot4_ss(int(v.y), 0x01010101, s);
    s = gfx11_sdot4_ss(int(v.z), 0x01010101, s);
    s = gfx11_sdot4_ss(int(v.w), 0x01010101, s);
    return s;
}

template <uint32_t TYPE>
constexpr size_t iq_t32_sb_bytes() {
    return (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
           (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98  :
           (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66  :
           (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74  :
           (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82  :
           (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
           (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50  :
           (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56  :
           (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
           (TYPE == uint32_t(GgmlType::Q2_K))    ? 84  :
           (TYPE == uint32_t(GgmlType::Q2_0))    ? 72  : 136;
}

template <uint32_t TYPE>
constexpr bool iq_t32_has_dual() {
    return (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
           (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
           (TYPE == uint32_t(GgmlType::Q2_K));
}

typedef uint32_t iq_u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t iq_u32x2_t __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ uint4 iq_nt_load_u4(const void* ptr) {
#if __has_builtin(__builtin_nontemporal_load)
    return __builtin_bit_cast(
        uint4, __builtin_nontemporal_load(reinterpret_cast<const iq_u32x4_t*>(ptr)));
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}
static __device__ __forceinline__ uint2 iq_nt_load_u2(const void* ptr) {
#if __has_builtin(__builtin_nontemporal_load)
    return __builtin_bit_cast(
        uint2, __builtin_nontemporal_load(reinterpret_cast<const iq_u32x2_t*>(ptr)));
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}
static __device__ __forceinline__ uint32_t iq_nt_load_u32(const void* ptr) {
#if __has_builtin(__builtin_nontemporal_load)
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

// Pack an 8-element IQ2 grid entry (all bytes in {8, 25, 43} -> (b >> 4) in {0, 1, 2}) into uint16_t:
// element j (0..7) occupies bits [2*j+1 : 2*j]. Shrinks IQ2_S/XS/XXS LDS LUTs 4x (8->2, 4->1, 2->0.5 KiB).
__device__ __forceinline__ uint16_t iq2_pack_u64_to_u16(uint64_t g64) {
    uint32_t w = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = uint32_t((g64 >> (8 * j + 4)) & 3ULL);
        w |= (q << (2 * j));
    }
    return static_cast<uint16_t>(w);
}

// Register-only signed decode of 4 packed 2-bit IQ2 codes (c8) with 4 sign bits (sg4) -> int8x4.
// Uses a single v_perm_b32 / __byte_perm selecting from POS={+8,+25,+43,0} and NEG={-8,-25,-43,0}.
__device__ __forceinline__ uint32_t iq2_decode4_signed_u32(uint32_t c8, uint32_t sg4) {
    constexpr uint32_t POS = 0x002B1908u; // [ +8, +25, +43, 0]
    constexpr uint32_t NEG = 0x00D5E7F8u; // [ -8, -25, -43, 0]
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t qsel = (((c8 & 0x0Fu) * 0x00000041u) & 0x00000303u) |
                          (((c8 & 0xF0u) * 0x00041000u) & 0x03030000u);
    const uint32_t sgn  = ((sg4 & 0x0Fu) * 0x00810204u) & 0x04040404u;
    return __builtin_amdgcn_perm(NEG, POS, qsel | sgn);
#else
    const uint32_t qsel16 = (c8 & 0x03u) | ((c8 & 0x0Cu) << 2) |
                            ((c8 & 0x30u) << 4) | ((c8 & 0xC0u) << 6);
    const uint32_t sgn16  = ((sg4 & 1u) << 2) | ((sg4 & 2u) << 5) |
                            ((sg4 & 4u) << 8) | ((sg4 & 8u) << 11);
    return __byte_perm(POS, NEG, qsel16 | sgn16);
#endif
}

template <uint32_t TYPE>
struct IqLdsLut {
    uint32_t tbl[1];
    __device__ __forceinline__ void load(int) {}
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ3_XXS)> {
    uint32_t tbl[256];
    __device__ __forceinline__ void load(int tid) { tbl[tid] = d_iq3xxs_grid[tid]; }
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ3_S)> {
    uint32_t tbl[512];
    __device__ __forceinline__ void load(int tid) {
        tbl[tid] = d_iq3s_grid[tid];
        tbl[tid + 256] = d_iq3s_grid[tid + 256];
    }
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ2_XXS)> {
    uint16_t tbl[256];
    __device__ __forceinline__ void load(int tid) { tbl[tid] = iq2_pack_u64_to_u16(d_iq2xxs_grid[tid]); }
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ2_XS)> {
    uint16_t tbl[512];
    __device__ __forceinline__ void load(int tid) {
        tbl[tid]       = iq2_pack_u64_to_u16(d_iq2xs_grid[tid]);
        tbl[tid + 256] = iq2_pack_u64_to_u16(d_iq2xs_grid[tid + 256]);
    }
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ2_S)> {
    uint16_t tbl[1024];
    __device__ __forceinline__ void load(int tid) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) tbl[tid + k * 256] = iq2_pack_u64_to_u16(d_iq2s_grid[tid + k * 256]);
    }
};
template <> struct IqLdsLut<uint32_t(GgmlType::IQ4_XS)> {
    int8_t tbl[16];
    __device__ __forceinline__ void load(int tid) {
        if (tid < 16) tbl[tid] = d_kvalues_iq4nl[tid];
    }
};

template <uint32_t TYPE>
constexpr bool iq_has_small_lut() {
    return (TYPE == uint32_t(GgmlType::IQ3_XXS)) ||
           (TYPE == uint32_t(GgmlType::IQ3_S))   ||
           (TYPE == uint32_t(GgmlType::IQ2_XXS)) ||
           (TYPE == uint32_t(GgmlType::IQ2_XS))  ||
           (TYPE == uint32_t(GgmlType::IQ2_S));
}

// LDS-only workgroup barrier for WMMA K-loops (threads communicate solely via __shared__ LDS).
// Avoids HIP __syncthreads()'s buffer_gl0_inv on RDNA3/3.5 so the 32 KiB L0 data cache stays hot
// for X_i8/X_bf16, X_scale, superblock scale headers, and non-LDS grid tables.
__device__ __forceinline__ void iq_lds_barrier() {
    ::hf::nefon_lds_barrier();
}

template <uint32_t TYPE>
struct IqLdsLutSmall {
    uint32_t tbl[1];
    __device__ __forceinline__ void load64(int) {}
};
template <> struct IqLdsLutSmall<uint32_t(GgmlType::IQ3_XXS)> {
    uint32_t tbl[256];
    __device__ __forceinline__ void load64(int tid) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) tbl[tid + k * 64] = d_iq3xxs_grid[tid + k * 64];
    }
};
template <> struct IqLdsLutSmall<uint32_t(GgmlType::IQ3_S)> {
    uint32_t tbl[512];
    __device__ __forceinline__ void load64(int tid) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) tbl[tid + k * 64] = d_iq3s_grid[tid + k * 64];
    }
};
template <> struct IqLdsLutSmall<uint32_t(GgmlType::IQ2_XXS)> {
    uint16_t tbl[256];
    __device__ __forceinline__ void load64(int tid) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) tbl[tid + k * 64] = iq2_pack_u64_to_u16(d_iq2xxs_grid[tid + k * 64]);
    }
};
template <> struct IqLdsLutSmall<uint32_t(GgmlType::IQ2_XS)> {
    uint16_t tbl[512];
    __device__ __forceinline__ void load64(int tid) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) tbl[tid + k * 64] = iq2_pack_u64_to_u16(d_iq2xs_grid[tid + k * 64]);
    }
};
template <> struct IqLdsLutSmall<uint32_t(GgmlType::IQ2_S)> {
    uint16_t tbl[1024];
    __device__ __forceinline__ void load64(int tid) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) tbl[tid + k * 64] = iq2_pack_u64_to_u16(d_iq2s_grid[tid + k * 64]);
    }
};

// Coalesced Group-Major SOA32 dequantizer: reads 100% coalesced, naturally aligned
// non-temporal uint4/uint2/uint32 fields directly from W_t32 tile_sb (32 * SB bytes)
// into registers with optional per-CTA LDS grid LUT (zero W_raw LDS, zero 4x-8x read amp).
template <uint32_t TYPE, bool USE_LUT = false, typename LutPtr = const IqLdsLut<TYPE>*>
__device__ __forceinline__ void dequant_iq_t32_soa_group32(
    const uint8_t* __restrict__ tile, int r, int g, LutPtr lut,
    int8_t* __restrict__ dst32, float& db0, float& db1, float& dm0, float& dm1)
{
    dm0 = 0.0f; dm1 = 0.0f;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst32);
    const int gr = g * 32 + r;
    if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint2 q2 = iq_nt_load_u2(tile + 64 + gr * 8);
        const uint32_t aux32 = iq_nt_load_u32(tile + 2112 + gr * 4);
        db0 = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        db1 = db0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t qw = (l < 2) ? q2.x : q2.y;
            const int sh = (l & 1) * 16;
            const uint32_t i1 = (qw >> sh) & 0xFFu;
            const uint32_t i2 = (qw >> (sh + 8)) & 0xFFu;
            uint32_t g1, g2;
            if constexpr (USE_LUT) { g1 = lut->tbl[i1]; g2 = lut->tbl[i2]; }
            else                   { g1 = d_iq3xxs_grid[i1]; g2 = d_iq3xxs_grid[i2]; }
            dst_u32[2 * l + 0] = pack_u32_signed(g1, signs);
            dst_u32[2 * l + 1] = pack_u32_signed(g2, signs >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint32_t sc_w = __ldg(reinterpret_cast<const uint32_t*>(tile + 64) + r);
        const int sc4 = int((sc_w >> (4 * g)) & 0x0Fu);
        db0 = d * float(1 + 2 * sc4);
        db1 = db0;
        const uint2 q2 = iq_nt_load_u2(tile + 192 + gr * 8);
        const uint32_t sg4 = iq_nt_load_u32(tile + 2240 + gr * 4);
        const uint32_t qh_b = uint32_t(tile[3264 + gr]);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? q2.x : q2.y;
            const int sh = (l & 1) * 16;
            const uint32_t idx1 = ((qw >> sh) & 0xFFu) | ((qh_b << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = ((qw >> (sh + 8)) & 0xFFu) | ((qh_b << (7 - 2 * l)) & 256u);
            uint32_t g1, g2;
            if constexpr (USE_LUT) { g1 = lut->tbl[idx1]; g2 = lut->tbl[idx2]; }
            else                   { g1 = d_iq3s_grid[idx1]; g2 = d_iq3s_grid[idx2]; }
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            dst_u32[2 * l + 0] = pack_u32_signed(g1, sg);
            dst_u32[2 * l + 1] = pack_u32_signed(g2, sg >> 4);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint2 qs_sg = iq_nt_load_u2(tile + 64 + gr * 8);
        const uint16_t hs = reinterpret_cast<const uint16_t*>(tile + 2112)[gr];
        const uint32_t qh_b = uint32_t(hs & 0xFFu);
        const uint32_t sc_b = uint32_t(hs >> 8);
        db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs_sg.x >> (8 * l)) & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x300u);
            const uint32_t sg = (qs_sg.y >> (8 * l)) & 0xFFu;
            if constexpr (USE_LUT) {
                const uint32_t p16 = uint32_t(lut->tbl[idx]);
                dst_u32[2 * l + 0] = iq2_decode4_signed_u32(p16 & 0xFFu, sg);
                dst_u32[2 * l + 1] = iq2_decode4_signed_u32(p16 >> 8, sg >> 4);
            } else {
                const uint64_t g64 = d_iq2s_grid[idx];
                dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), sg);
                dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), sg >> 4);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q3_K)) {
        const float d_all = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const int idx0 = g * 2;
        const int lo_sh = (idx0 & 8) ? 4 : 0;
        const int hi_sh = (idx0 >> 2) * 2;
        const int bshift = (idx0 & 2) * 8;
        const uint32_t sc_lo = __ldg(reinterpret_cast<const uint32_t*>(tile + ((idx0 & 4) ? 192 : 64)) + r);
        const uint32_t sc_hi = __ldg(reinterpret_cast<const uint32_t*>(tile + 320) + r);
        const int s0 = int(((sc_lo >> (bshift + lo_sh)) & 0x0Fu) | (((sc_hi >> (bshift + hi_sh)) & 3u) << 4));
        const int s1 = int(((sc_lo >> (bshift + 8 + lo_sh)) & 0x0Fu) | (((sc_hi >> (bshift + 8 + hi_sh)) & 3u) << 4));
        db0 = d_all * float(s0 - 32);
        db1 = d_all * float(s1 - 32);
        const uint2 ql = iq_nt_load_u2(tile + 448 + gr * 8);
        const uint32_t hmv = iq_nt_load_u32(tile + 2496 + gr * 4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q0 = (ql.x >> (2 * k)) & 0x03030303u;
            const uint32_t q1 = (ql.y >> (2 * k)) & 0x03030303u;
            const uint32_t h0 = (hmv >> k) & 0x01010101u;
            const uint32_t h1 = (hmv >> (k + 4)) & 0x01010101u;
            dst_u32[k]     = q0 | ((0x01010101u - h0) * 0xFCu);
            dst_u32[k + 4] = q1 | ((0x01010101u - h1) * 0xFCu);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint16_t scales_h = __ldg(reinterpret_cast<const uint16_t*>(tile + 64) + r);
        const uint32_t scales_l = __ldg(reinterpret_cast<const uint32_t*>(tile + 128) + r);
        const int ls = int((scales_l >> (4 * g)) & 0x0Fu) | int(((scales_h >> (2 * g)) & 3u) << 4);
        db0 = d * float(ls - 32);
        db1 = db0;
        const uint4 qv = iq_nt_load_u4(tile + 256 + gr * 16);
        const uint32_t q4s[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = q4s[k];
            dst_u32[k]     = iq4nl_lookup4_u32(q4 & 0x0F0F0F0Fu);
            dst_u32[k + 4] = iq4nl_lookup4_u32((q4 >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(tile) + r);
        const float d    = fp16_bits_to_f32(uint16_t(dd & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(dd >> 16));
        const uint16_t scp = reinterpret_cast<const uint16_t*>(tile + 128)[gr];
        const uint32_t sc0 = uint32_t(scp & 0xFFu);
        const uint32_t sc1 = uint32_t(scp >> 8);
        db0 = d * float(sc0 & 0x0Fu);
        db1 = d * float(sc1 & 0x0Fu);
        dm0 = dmin * float(sc0 >> 4);
        dm1 = dmin * float(sc1 >> 4);
        const uint2 ql = iq_nt_load_u2(tile + 640 + gr * 8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst_u32[k]     = (ql.x >> (2 * k)) & 0x03030303u;
            dst_u32[k + 4] = (ql.y >> (2 * k)) & 0x03030303u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        db0 = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(tile)[gr]);
        db1 = db0;
        const uint4 q0 = iq_nt_load_u4(tile + 512 + gr * 16);
        const uint4 q1 = iq_nt_load_u4(tile + 4608 + gr * 16);
        dst_u32[0] = q0.x; dst_u32[1] = q0.y; dst_u32[2] = q0.z; dst_u32[3] = q0.w;
        dst_u32[4] = q1.x; dst_u32[5] = q1.y; dst_u32[6] = q1.z; dst_u32[7] = q1.w;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint2 aux = iq_nt_load_u2(tile + 64 + gr * 8);
        db0 = d * (0.5f + float(aux.y >> 28)) * 0.25f;
        db1 = db0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux.x >> (8 * l)) & 0xFFu;
            const uint32_t signs = ksigns_parity((aux.y >> (7 * l)) & 127u);
            if constexpr (USE_LUT) {
                const uint32_t p16 = uint32_t(lut->tbl[idx]);
                dst_u32[2 * l + 0] = iq2_decode4_signed_u32(p16 & 0xFFu, signs);
                dst_u32[2 * l + 1] = iq2_decode4_signed_u32(p16 >> 8, signs >> 4);
            } else {
                const uint64_t g64 = d_iq2xxs_grid[idx];
                dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), signs);
                dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), signs >> 4);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint2 qv = iq_nt_load_u2(tile + 64 + gr * 8);
        const uint8_t sc_b = tile[2112 + gr];
        db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qv.x : qv.y;
            const uint16_t q16 = uint16_t((qw >> ((l & 1) * 16)) & 0xFFFFu);
            const uint32_t signs = ksigns_parity(uint32_t(q16 >> 9));
            if constexpr (USE_LUT) {
                const uint32_t p16 = uint32_t(lut->tbl[q16 & 511u]);
                dst_u32[2 * l + 0] = iq2_decode4_signed_u32(p16 & 0xFFu, signs);
                dst_u32[2 * l + 1] = iq2_decode4_signed_u32(p16 >> 8, signs >> 4);
            } else {
                const uint64_t g64 = d_iq2xs_grid[q16 & 511u];
                dst_u32[2 * l + 0] = pack_u32_signed(static_cast<uint32_t>(g64), signs);
                dst_u32[2 * l + 1] = pack_u32_signed(static_cast<uint32_t>(g64 >> 32), signs >> 4);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_S)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + r));
        const uint32_t qs4 = iq_nt_load_u32(tile + 64 + gr * 4);
        const uint16_t qh = reinterpret_cast<const uint16_t*>(tile + 1088)[gr];
        db0 = d * float(2 * ((qh >> 12) & 7u) + 1) * 0.125f;
        db1 = db0;
        const int8_t dlt = (qh & 0x8000u) ? int8_t(-1) : int8_t(1);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs4 >> (8 * l)) & 0xFFu) | (((uint32_t(qh) >> (3 * l)) & 7u) << 8);
            const uint64_t g64 = d_iq1s_grid[idx];
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>(uint8_t((g64 >> (8 * j)) & 0xFFu)) * int8_t(8) + dlt;
                const int8_t v1 = static_cast<int8_t>(uint8_t((g64 >> (8 * (j + 4))) & 0xFFu)) * int8_t(8) + dlt;
                w0 |= (uint32_t(uint8_t(v0)) << (8 * j));
                w1 |= (uint32_t(uint8_t(v1)) << (8 * j));
            }
            dst_u32[2 * l + 0] = w0;
            dst_u32[2 * l + 1] = w1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ1_M)) {
        const uint16_t* sc_arr = reinterpret_cast<const uint16_t*>(tile);
        const uint16_t sc0 = __ldg(sc_arr + 0 * 32 + r);
        const uint16_t sc1 = __ldg(sc_arr + 1 * 32 + r);
        const uint16_t sc2 = __ldg(sc_arr + 2 * 32 + r);
        const uint16_t sc3 = __ldg(sc_arr + 3 * 32 + r);
        const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_bits_to_f32(d_u16);
        const uint16_t sc_ib = (g < 2) ? sc0 : ((g < 4) ? sc1 : ((g < 6) ? sc2 : sc3));
        const int sh = 6 * (g & 1);
        db0 = d * float(2 * ((sc_ib >> (sh + 0)) & 7u) + 1) * 0.125f;
        db1 = d * float(2 * ((sc_ib >> (sh + 3)) & 7u) + 1) * 0.125f;
        const uint32_t qs4 = iq_nt_load_u32(tile + 256 + gr * 4);
        const uint16_t qh16 = reinterpret_cast<const uint16_t*>(tile + 1280)[gr];
        const uint8_t qh0 = uint8_t(qh16 & 0xFFu), qh1 = uint8_t(qh16 >> 8);
        const uint32_t idxs[4] = {
            ((qs4 >> 0)  & 0xFFu) | ((uint32_t(qh0) << 8) & 0x700u),
            ((qs4 >> 8)  & 0xFFu) | ((uint32_t(qh0) << 4) & 0x700u),
            ((qs4 >> 16) & 0xFFu) | ((uint32_t(qh1) << 8) & 0x700u),
            ((qs4 >> 24) & 0xFFu) | ((uint32_t(qh1) << 4) & 0x700u)
        };
        const int8_t dlts[4] = {
            (qh0 & 0x08u) ? int8_t(-1) : int8_t(1),
            (qh0 & 0x80u) ? int8_t(-1) : int8_t(1),
            (qh1 & 0x08u) ? int8_t(-1) : int8_t(1),
            (qh1 & 0x80u) ? int8_t(-1) : int8_t(1)
        };
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = d_iq1s_grid[idxs[l]];
            const int8_t dlt = dlts[l];
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = static_cast<int8_t>(uint8_t((g64 >> (8 * j)) & 0xFFu)) * int8_t(8) + dlt;
                const int8_t v1 = static_cast<int8_t>(uint8_t((g64 >> (8 * (j + 4))) & 0xFFu)) * int8_t(8) + dlt;
                w0 |= (uint32_t(uint8_t(v0)) << (8 * j));
                w1 |= (uint32_t(uint8_t(v1)) << (8 * j));
            }
            dst_u32[2 * l + 0] = w0;
            dst_u32[2 * l + 1] = w1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        db0 = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile) + (g >> 1) * 32 + r));
        db1 = db0;
        const uint2 qv = iq_nt_load_u2(tile + 256 + gr * 8);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qw = (k < 4) ? qv.x : qv.y;
            const uint32_t qb = (qw >> ((k & 3) * 8)) & 0xFFu;
            const int8_t v0 = int8_t(int((qb >> 0) & 3) - 1);
            const int8_t v1 = int8_t(int((qb >> 2) & 3) - 1);
            const int8_t v2 = int8_t(int((qb >> 4) & 3) - 1);
            const int8_t v3 = int8_t(int((qb >> 6) & 3) - 1);
            dst_u32[k] = uint32_t(uint8_t(v0)) | (uint32_t(uint8_t(v1)) << 8) |
                         (uint32_t(uint8_t(v2)) << 16) | (uint32_t(uint8_t(v3)) << 24);
        }
    }
}

__device__ __forceinline__ size_t iq_t32_sb_bytes_rt(uint32_t type) {
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   return 110;
        case uint32_t(GgmlType::IQ3_XXS): return 98;
        case uint32_t(GgmlType::IQ2_XXS): return 66;
        case uint32_t(GgmlType::IQ2_XS):  return 74;
        case uint32_t(GgmlType::IQ2_S):   return 82;
        case uint32_t(GgmlType::Q3_K):    return 110;
        case uint32_t(GgmlType::IQ1_S):   return 50;
        case uint32_t(GgmlType::IQ1_M):   return 56;
        case uint32_t(GgmlType::Q8_0):    return 272;
        case uint32_t(GgmlType::Q2_K):    return 84;
        case uint32_t(GgmlType::Q2_0):    return 72;
        default:                          return 136;
    }
}

__device__ __forceinline__ void dequant_iq_t32_soa_rt(
    uint32_t type, const uint8_t* tile, int r, int g,
    int8_t* dst32, float& db0, float& db1, float& dm0, float& dm1)
{
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ3_S),   false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ3_XXS): dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ3_XXS), false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ2_XXS): dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ2_XXS), false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ2_XS):  dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ2_XS),  false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ2_S):   dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ2_S),   false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ4_XS):  dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ4_XS),  false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::Q3_K):    dequant_iq_t32_soa_group32<uint32_t(GgmlType::Q3_K),    false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ1_S):   dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ1_S),   false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::IQ1_M):   dequant_iq_t32_soa_group32<uint32_t(GgmlType::IQ1_M),   false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::Q8_0):    dequant_iq_t32_soa_group32<uint32_t(GgmlType::Q8_0),    false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::Q2_K):    dequant_iq_t32_soa_group32<uint32_t(GgmlType::Q2_K),    false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        case uint32_t(GgmlType::Q2_0):    dequant_iq_t32_soa_group32<uint32_t(GgmlType::Q2_0),    false>(tile, r, g, nullptr, dst32, db0, db1, dm0, dm1); break;
        default: break;
    }
}

__device__ __forceinline__ uint32_t iq_f2_to_bf16x2_rne(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    const uint32_t ra = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    const uint32_t rb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
    return (ra & 0xFFFFu) | (rb << 16);
}

// Fast symmetric round-to-nearest FP32x2 -> BF16x2 pack (<= 0.5 ULP, zero sign bias).
// Cuts 96 -> 48 VALU ops per thread per K-step on RDNA3/3.5 via v_add_nc_u32 + v_perm_b32.
__device__ __forceinline__ uint32_t iq_f2_to_bf16x2_fast(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t ua = __float_as_uint(a) + 0x8000u;
    const uint32_t ub = __float_as_uint(b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return iq_f2_to_bf16x2_rne(a, b);
#endif
}

// Fast SiLU * up for BF16 epilogues (v_rcp_f32 has 1 ULP FP32 precision >> 7-bit BF16 mantissa).
__device__ __forceinline__ float iq_fast_silu_mul(float g, float u) {
#if defined(__HIP_PLATFORM_AMD__)
    return (g * __builtin_amdgcn_rcpf(1.0f + __expf(-g))) * u;
#else
    return __fdividef(g, 1.0f + __expf(-g)) * u;
#endif
}


} // namespace
#endif

} // namespace ggml_q
} // namespace hf
