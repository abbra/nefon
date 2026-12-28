#include "ggml_quants.cuh"
#include "rdna_barrier.cuh"
#include "ggml_iq_tables.cuh"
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

// ============================================================================
// Runtime Type Dispatch Macro (covers all 19 GGML quant types cleanly)
// ============================================================================
#define DISPATCH_GGML_TYPE(TYPE_VAR, FN, ...)                                    \
    do {                                                                         \
        switch (TYPE_VAR) {                                                      \
            case uint32_t(GgmlType::F32):     FN<uint32_t(GgmlType::F32)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::F16):     FN<uint32_t(GgmlType::F16)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::BF16):    FN<uint32_t(GgmlType::BF16)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_0):    FN<uint32_t(GgmlType::Q4_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_0):    FN<uint32_t(GgmlType::Q5_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q8_0):    FN<uint32_t(GgmlType::Q8_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_0):    FN<uint32_t(GgmlType::Q2_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_K):    FN<uint32_t(GgmlType::Q2_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q3_K):    FN<uint32_t(GgmlType::Q3_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_K):    FN<uint32_t(GgmlType::Q4_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_K):    FN<uint32_t(GgmlType::Q5_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q6_K):    FN<uint32_t(GgmlType::Q6_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::IQ4_NL):  FN<uint32_t(GgmlType::IQ4_NL)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ4_XS):  FN<uint32_t(GgmlType::IQ4_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ3_XXS): FN<uint32_t(GgmlType::IQ3_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ3_S):   FN<uint32_t(GgmlType::IQ3_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ2_XXS): FN<uint32_t(GgmlType::IQ2_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ2_XS):  FN<uint32_t(GgmlType::IQ2_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ2_S):   FN<uint32_t(GgmlType::IQ2_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ1_S):   FN<uint32_t(GgmlType::IQ1_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ1_M):   FN<uint32_t(GgmlType::IQ1_M)>(__VA_ARGS__); break;   \
            default:                                                             \
                throw std::runtime_error("ggml_q: unsupported GGML type " + std::to_string(TYPE_VAR)); \
        }                                                                        \
    } while (0)

template <uint32_t TYPE>
void dequant_row_cpu_impl(const void* src, float* dst, int K) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        dequant_group32<TYPE>(p, g, dst + g * 32);
    }
}

template <uint32_t TYPE>
void vec_dot_cpu_impl(const void* w_row, const float* x, int K, float* out) {
    const uint8_t* p = static_cast<const uint8_t*>(w_row);
    const int ng = K / 32;
    float sum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        sum += dot_group32<TYPE>(p, g, x + g * 32);
    }
    *out = sum;
}

template <uint32_t TYPE>
void gemv_rows_cpu_impl(const void* W, const float* x, float* y, int r0, int r1, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = base + size_t(r) * rb;
        float sum = 0.0f;
        for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, x + g * 32);
        y[r] = sum;
    }
}

template <uint32_t TYPE>
void moe_down_accum_rows_cpu_impl(
    const void* const* down_ptrs, const float* weights, const float* inter_all,
    int num_experts, float* y_out, int d0, int d1, int FF)
{
    const size_t rb = row_bytes(TYPE, FF);
    const int ng = FF / 32;
    for (int d = d0; d < d1; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(d) * rb;
            const float* inter = inter_all + size_t(e) * size_t(FF);
            float sum = 0.0f;
            for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, inter + g * 32);
            acc += weights[e] * sum;
        }
        y_out[d] = acc;
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

// M=1 GEMV: 128 threads (4 warps) per CTA, 1 warp = 1 output row (4 rows/CTA).
// Each lane processes strided 32-element groups g32 = lane, lane+32, ...
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_warp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast vectorized BF16 GEMV: 128-bit coalesced uint4 loads (8 BF16 weights + 2x float4 x per step)
// Accelerates HC down/up/inject (97x/tok), router (48x/tok), and GDN alpha/beta (72x/tok) by ~2.5x!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// M=1 GEMV for K with (ng <= 20) or ((ng & 31) == 16) (e.g. K=640, K=2560):
// 16-lane half-warp per row (8 rows/128-thread CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row0 = blockIdx.x * 16 + hw * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast 4-warp Split-K BF16 GEMV (1 block per row) for small/medium N <= 512, K >= 2048
// Saturates all 48 WGPs on router (512x2560), gdn_alpha/beta (48x2560), shexp_gate_inp (1x2560)!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_splitk_f32_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    const int which = blockIdx.y;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = ((which == 0) ? W0 : W1) + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (which == 0) y0[row] = val;
        else            y1[row] = val;
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_halfwarp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_warp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_splitk_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fused LM-Head M=1 GEMV + CTA-level Argmax (16-lane half-warps, 8 rows/CTA, ZERO x-LDS overhead!):
// Reduces 248,320 rows -> 31,040 (max_val, max_idx) pairs without writing/reading full logits in VRAM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_argmax_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    const int ng   = K >> 5;

    float val = -3.402823466e+38f;
    const uint8_t* w_row = W + size_t(min(row, N - 1)) * rbytes;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (row < N) {
        val = acc;
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[hw] = val;
        s_i[hw] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (s_v[j] > bv) { bv = s_v[j]; bi = s_i[j]; }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(256)
void ggml_argmax_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_argmax,
    int nblocks)
{
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < nblocks; i += 256) {
        const float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        }
        *out_argmax = fi;
    }
}

template <uint32_t TYPE>
void launch_gemv_impl(const void* W, const float* x, float* y, int N, int K,
                      cudaStream_t stream, bool add_to_y, float scale) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemv_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int blocks = (N + 3) / 4;
            ggml_gemv_bf16_vec8_kernel<<<blocks, 128, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        ggml_gemv_splitk_f32_kernel<TYPE><<<N, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    // Use 16-lane half-warps when ng is not a multiple of 32 (e.g. K=640 ng=20, K=2560 ng=80 -> 5 exact iters, 0 idle lanes!)
    if ((ng <= 20) || ((ng & 31) == 16)) {
        if (N >= 4096 && (N & 15) == 0) {
            const int blocks = N / 16;
            ggml_gemv_f32_halfwarp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int blocks = (N + 7) / 8;
        ggml_gemv_f32_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 4096 && (N & 7) == 0) {
        const int blocks = N / 8;
        ggml_gemv_f32_warp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_f32_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_pair_impl(const void* W0, const void* W1, const float* x,
                           float* y0, float* y1, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        dim3 grid(N, 2);
        ggml_gemv_pair_splitk_f32_kernel<TYPE><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_pair_warp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
        x, y0, y1, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_argmax_impl(const void* W, const float* x, float* d_scratch, int32_t* d_argmax,
                             int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int blocks = (N + 7) / 8;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    ggml_gemv_argmax_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, b_vals, b_idxs, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    ggml_argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_argmax, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// GPU Dequantize W[N, K] -> BF16 [N, K]: 1 thread per 32-element group, vectorized 4x uint4 (128-bit) stores!
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_bf16_kernel(
    const uint8_t* __restrict__ W,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, size_t rbytes)
{
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_bf16_impl(const void* W, __nv_bfloat16* dst, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    const int blocks = int((total_g + 255) / 256);
    ggml_dequant_bf16_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W), dst, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = src[idx];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[idx] = out;
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, tile_N]
    float* __restrict__ dst,               // [M, N]
    int M, int N, int n0, int tile_N)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N));
    const int j = int(idx - size_t(m) * size_t(tile_N));
    dst[size_t(m) * size_t(N) + size_t(n0 + j)] = __bfloat162float(src[idx]);
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4, // [M, tile_N/4]
    float4* __restrict__ dst4,      // [M, N/4]
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    dst4[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Embed lookup for M tokens: 1 thread per 32-element group
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_embed_lookup_kernel(
    const uint8_t* __restrict__ embd,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int M, int H, size_t rbytes)
{
    const int ng = H >> 5;
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= size_t(M) * size_t(ng)) return;
    const int m = int(gid / size_t(ng));
    const int g = int(gid - size_t(m) * size_t(ng));
    const int tok = tok_ids[m];
    float vals[32];
    dequant_group32<TYPE>(embd + size_t(tok) * rbytes, g, vals);
    float* dst = out + size_t(m) * size_t(H) + size_t(g) * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = vals[j];
}

template <uint32_t TYPE>
void launch_embed_impl(const void* embd, const int32_t* tok_ids, float* out, int M, int H, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    const size_t tot = size_t(M) * size_t(H >> 5);
    const int blocks = int((tot + 255) / 256);
    ggml_embed_lookup_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(embd), tok_ids, out, M, H, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Gate+Up+SiLU across `num_active` experts (16-lane half-warp, 0 idle lanes for H=2560!)
template <uint32_t GTYPE, uint32_t UTYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_m1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int num_active, int H, int FF,
    size_t g_rbytes, size_t u_rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int hw   = threadIdx.x >> 4; // 0..7 (16-lane half-warp: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (e >= n_act || row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(gate_ptrs[e]) + size_t(row) * g_rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(up_ptrs[e])   + size_t(row) * u_rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<GTYPE>(g_row, g, x32);
        u_acc += dot_group32<UTYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        inter[e * FF + row] = silu_g * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[e * FF + row] = acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_up_mul_silu_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[e * FF + row];
        gate_inout[e * FF + row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_same_impl(const void* const* g_ptrs, const void* const* u_ptrs,
                                  const float* x, float* inter, int num_active, int H, int FF,
                                  const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_active);
    ggml_moe_gate_up_silu_m1_kernel<TYPE, TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, x, inter, num_active, H, FF, rb, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_gate_only_impl(const void* const* g_ptrs, const float* x, float* inter,
                               int num_active, int H, int FF,
                               const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_proj_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_up_mul_impl(const void* const* u_ptrs, const float* x, float* inter,
                            int num_active, int H, int FF,
                            const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_up_mul_silu_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        u_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Down+Accumulate across `num_active` experts (16-lane half-warps, 8 rows/CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_accum_m1_hw_kernel(
    const void* const* __restrict__ down_ptrs,
    const float* __restrict__ weights,
    const float* __restrict__ inter,
    float* __restrict__ y_out,
    int num_active, int H, int FF, size_t rbytes, bool add_to_y,
    const int32_t* __restrict__ d_num_active)
{
    const int n_act = d_num_active ? *d_num_active : num_active;
    if (n_act <= 0 && add_to_y) return;
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int e = 0; e < n_act; ++e) {
        const uint8_t* w_row = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(row) * rbytes;
        const float* in_e = inter + size_t(e) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_e + (g << 5));
        }
        total = fmaf(weights[e], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        if (add_to_y) y_out[row] += total;
        else          y_out[row]  = total;
    }
}

template <uint32_t TYPE>
void launch_moe_down_impl(const void* const* d_ptrs, const float* weights, const float* inter,
                          float* y_out, int num_active, int H, int FF, bool add_to_y,
                          const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    const int blocks = (H + 7) / 8;
    ggml_moe_down_accum_m1_hw_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        d_ptrs, weights, inter, y_out, num_active, H, FF, rb, add_to_y, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 Shared Expert Gate+Up+SiLU (16-lane half-warps: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gate_up_silu_single_same_m1_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int H, int FF, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= FF) return;
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter[row] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_up_mul_silu_single_m1_kernel(
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int H, int FF, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= FF) return;
    const uint8_t* u_row = up_w + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(u_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[row];
        gate_inout[row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_shexp_down_gated_m1_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter,
    const float* __restrict__ d_logit,
    float* __restrict__ y_out,
    int H, int FF, size_t rbytes, bool add_to_y)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;
    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) acc += dot_group32<TYPE>(w_row, g, inter + (g << 5));
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-d_logit[0]));
        const float val = g * acc;
        if (add_to_y) y_out[row] += val;
        else          y_out[row]  = val;
    }
}

template <uint32_t TYPE>
void launch_gate_up_single_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                     float* inter, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_gate_up_silu_single_same_m1_kernel<TYPE><<<(FF + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_up_mul_silu_single_impl(const void* u_dev, const float* x, float* inter,
                                    int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_up_mul_silu_single_m1_kernel<TYPE><<<(FF + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_shexp_down_gated_impl(const void* d_dev, const float* inter, const float* d_logit,
                                  float* y_out, int H, int FF, bool add_to_y, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    ggml_shexp_down_gated_m1_kernel<TYPE><<<(H + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, d_logit, y_out, H, FF, rb, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Batched M>1 direct-quant MoE across many (expert, token) pairs in 2 total GPU launches!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_gate_up_silu_same_kernel(
    const void* const* __restrict__ pair_gate_ptrs,
    const void* const* __restrict__ pair_up_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_pairs, int H, int FF, size_t rbytes)
{
    const int p    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* g_row = static_cast<const uint8_t*>(pair_gate_ptrs[p]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(pair_up_ptrs[p])   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter_f32[size_t(p) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_proj_kernel(
    const void* const* __restrict__ pair_w_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_pairs, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int p    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* w_row = static_cast<const uint8_t*>(pair_w_ptrs[p]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(p) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_down_accum_kernel(
    const void* const* __restrict__ tok_down_ptrs,
    const int32_t* __restrict__ tok_pair_idx,
    const float* __restrict__ tok_weights,
    const int32_t* __restrict__ tok_offsets,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int M, int H, int FF, size_t rbytes)
{
    const int m    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (m >= M || row >= H) return;

    const int beg = tok_offsets[m];
    const int end = tok_offsets[m + 1];
    if (beg >= end) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int j = beg; j < end; ++j) {
        const uint8_t* w_row = static_cast<const uint8_t*>(tok_down_ptrs[j]) + size_t(row) * rbytes;
        const float* in_p = inter_f32 + size_t(tok_pair_idx[j]) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_p + (g << 5));
        }
        total = fmaf(tok_weights[j], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        y_out_f32[size_t(m) * size_t(H) + size_t(row)] += total;
    }
}

template <uint32_t TYPE>
void launch_moe_batched_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs, const int32_t* pair_tok,
    const float* x, float* inter, int num_pairs, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_pairs);
    ggml_moe_batched_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, pair_tok, x, inter, num_pairs, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_proj_impl(
    const void* const* w_ptrs, const int32_t* pair_tok,
    const float* x, float* out, int num_pairs, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_pairs);
    ggml_moe_batched_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, pair_tok, x, out, num_pairs, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_down_impl(
    const void* const* d_ptrs, const int32_t* pair_idx, const float* weights,
    const int32_t* tok_offsets, const float* inter, float* y_out,
    int M, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, M);
    ggml_moe_batched_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, pair_idx, weights, tok_offsets, inter, y_out, M, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Direct-quant small-M (cnt <= 8) MoE kernels for prefill: avoids 10 MB BF16 dequant + 3x rocBLAS GEMM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_small_m_same_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ inter_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        inter_f32[size_t(t) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_small_m_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ out_f32,
    int cnt, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(t) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_scatter_small_m_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter_f32,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= H) return;

    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const float* in_t = inter_f32 + size_t(t) * size_t(FF);
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, in_t + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        y_out_f32[size_t(tok_idx[t]) * size_t(H) + size_t(row)] += tok_w[t] * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_small_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                        const int32_t* tok_idx, float* inter, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_gate_up_silu_small_m_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev),
        x, tok_idx, inter, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_proj_small_impl(const void* w_dev, const float* x, const int32_t* tok_idx,
                                float* out, int cnt, int H, int FF, bool mul_silu, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_proj_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_dev), x, tok_idx, out, cnt, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_down_scatter_small_impl(const void* d_dev, const float* inter, const int32_t* tok_idx,
                                        const float* tok_w, float* y_out, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 3) / 4, cnt);
    ggml_moe_down_scatter_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, tok_idx, tok_w, y_out, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Expert-Grouped Multi-Token (TILE_T=8) Direct-Quant MoE Kernels
// Reads & dequantizes each expert weight matrix ONCE per tile of up to 8 tokens!
// ============================================================================
__device__ __forceinline__ float dot32_w_x_f4(const float w[32], const float* __restrict__ x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = x4[k];
        acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
    }
    return acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_gate_up_silu_same_kernel(
    const void* const* __restrict__ tile_gate_ptrs,
    const void* const* __restrict__ tile_up_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(tile_gate_ptrs[tile]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(tile_up_ptrs[tile])   + size_t(row) * rbytes;
    const int ng = H >> 5;

    if (cnt == 1) {
        const float* x0 = s_x[0];
        float ga = 0.0f, ua = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            const float* x32 = x0 + (g << 5);
            ga += dot_group32<TYPE>(g_row, g, x32);
            ua += dot_group32<TYPE>(u_row, g, x32);
        }
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
        return;
    }

    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(g_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            g_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
        dequant_group32<TYPE>(u_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            u_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float ga = g_acc[t], ua = u_acc[t];
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0 + t) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_proj_kernel(
    const void* const* __restrict__ tile_w_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_tiles, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_w_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cnt == 1) {
        const float* x0 = s_x[0];
        for (int g = lane; g < ng; g += 16) acc[0] += dot_group32<TYPE>(w_row, g, x0 + (g << 5));
    } else {
        float w[32];
        for (int g = lane; g < ng; g += 16) {
            const int xoff = g << 5;
            dequant_group32<TYPE>(w_row, g, w);
            for (int t = 0; t < cnt; ++t) acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            const size_t idx = size_t(p0 + t) * size_t(FF) + size_t(row);
            if (mul_silu) {
                const float gv = out_f32[idx];
                out_f32[idx] = (gv / (1.0f + __expf(-gv))) * a;
            } else {
                out_f32[idx] = a;
            }
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_down_accum_kernel(
    const void* const* __restrict__ tile_down_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ pair_w,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ int s_tok[8];
    __shared__ float s_w[8];
    if (threadIdx.x < cnt) {
        s_tok[threadIdx.x] = pair_tok[p0 + threadIdx.x];
        s_w[threadIdx.x]   = pair_w[p0 + threadIdx.x];
    }
    __syncthreads();
    if (row >= H) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_down_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = FF >> 5;
    if (cnt == 1) {
        const float* in0 = inter_f32 + size_t(p0) * size_t(FF);
        float a = 0.0f;
        for (int g = lane; g < ng; g += 16) a += dot_group32<TYPE>(w_row, g, in0 + (g << 5));
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[0]) * size_t(H) + size_t(row)], s_w[0] * a);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int ioff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            acc[t] += dot32_w_x_f4(w, inter_f32 + size_t(p0 + t) * size_t(FF) + ioff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[t]) * size_t(H) + size_t(row)], s_w[t] * a);
        }
    }
}

template <uint32_t TYPE>
void launch_moe_grouped_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs,
    const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_tok,
    const float* x, float* inter, int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, tile_off, tile_cnt, pair_tok, x, inter, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_proj_impl(
    const void* const* w_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* x, float* out,
    int num_tiles, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, tile_off, tile_cnt, pair_tok, x, out, num_tiles, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_down_impl(
    const void* const* d_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* pair_w, const float* inter, float* y_out,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, num_tiles);
    ggml_moe_grouped_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, tile_off, tile_cnt, pair_tok, pair_w, inter, y_out, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Multi-M MoE helper kernels
__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ dst,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    dst[idx] = __float2bfloat16(x[size_t(tok_idx[t]) * size_t(H) + size_t(d)]);
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float v = __bfloat162float(src[idx]) * tok_w[t];
    y_out[size_t(tok_idx[t]) * size_t(H) + size_t(d)] += v;
}

// Vectorized Wave-Batched BF16 WMMA MoE helpers (122 TFLOPS RDNA3 prefill!)
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_batch_bf16_kernel(
    const void* const* __restrict__ w_ptrs,
    __nv_bfloat16* __restrict__ dst_base,
    int B, int N, int K, size_t rbytes)
{
    const int b = blockIdx.y;
    if (b >= B) return;
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    const uint8_t* W = static_cast<const uint8_t*>(w_ptrs[b]);
    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    __nv_bfloat16* dst = dst_base + size_t(b) * size_t(N) * size_t(K);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_batch_bf16_impl(
    const void* const* w_ptrs, __nv_bfloat16* dst, int B, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    dim3 grid(int((total_g + 255) / 256), B);
    ggml_dequant_batch_bf16_kernel<TYPE><<<grid, 256, 0, stream>>>(w_ptrs, dst, B, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_vec4_kernel(
    const float4* __restrict__ x4,
    const int32_t* __restrict__ tok_idx,
    uint2* __restrict__ dst4,
    int total_pairs, int H4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d = int(idx - size_t(p) * size_t(H4));
    const float4 v = x4[size_t(tok_idx[p]) * size_t(H4) + size_t(d)];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst4[idx] = out;
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_vec4_kernel(
    const uint2* __restrict__ gate4,
    const uint2* __restrict__ up4,
    uint2* __restrict__ out4,
    size_t n4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const uint2 g = gate4[idx];
    const uint2 u = up4[idx];
    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
    const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float r0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
    const float r1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
    const float r2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
    const float r3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(r2), __float2bfloat16(r3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4[idx] = out;
}

__device__ __forceinline__ uint32_t bf16_silu_mul2(uint32_t gp, uint32_t up) {
    const __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162 ub = *reinterpret_cast<const __nv_bfloat162*>(&up);
    const float2 gf = __bfloat1622float2(gb);
    const float2 uf = __bfloat1622float2(ub);
    const float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
    const float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
    const __nv_bfloat162 rb = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    return *reinterpret_cast<const uint32_t*>(&rb);
}

__global__ __launch_bounds__(256)
void bf16_gate_up_silu_strided_vec4_kernel(
    const uint2* __restrict__ gate_tile,
    const uint2* __restrict__ up_tile,
    uint2* __restrict__ dst_bf16,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 g2 = gate_tile[idx];
    const uint2 u2 = up_tile[idx];
    uint2 out;
    out.x = bf16_silu_mul2(g2.x, u2.x);
    out.y = bf16_silu_mul2(g2.y, u2.y);
    dst_bf16[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = out;
}

__global__ __launch_bounds__(256)
void bf16_pair_split_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4,
    float4* __restrict__ y0_4,
    float4* __restrict__ y1_4,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const size_t row_base = size_t(m) * size_t(tile_N4 * 2);
    const uint2 p0 = src4[row_base + size_t(j)];
    const uint2 p1 = src4[row_base + size_t(tile_N4 + j)];
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.y));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.y));
    const size_t dst_off = size_t(m) * size_t(N4) + size_t(n0_4 + j);
    y0_4[dst_off] = make_float4(a0.x, a0.y, a1.x, a1.y);
    y1_4[dst_off] = make_float4(b0.x, b0.y, b1.x, b1.y);
}

__global__ __launch_bounds__(256)
void f32_pair_split_strided_vec4_kernel(
    const float4* __restrict__ src4,
    float4* __restrict__ y0_4,
    float4* __restrict__ y1_4,
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const size_t row_base = size_t(m) * size_t(tile_N4 * 2);
    const size_t dst_off = size_t(m) * size_t(N4) + size_t(n0_4 + j);
    y0_4[dst_off] = src4[row_base + size_t(j)];
    y1_4[dst_off] = src4[row_base + size_t(tile_N4 + j)];
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_atomic_f32_kernel(
    const uint2* __restrict__ src4,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int total_pairs, int H)
{
    const int H4 = H >> 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d4 = int(idx - size_t(p) * size_t(H4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float w = tok_w[p];
    float* dst = y_out + size_t(tok_idx[p]) * size_t(H) + size_t(d4 << 2);
    atomicAdd(dst + 0, f0.x * w);
    atomicAdd(dst + 1, f0.y * w);
    atomicAdd(dst + 2, f1.x * w);
    atomicAdd(dst + 3, f1.y * w);
}

// ============================================================================
// Direct-Quant Small-M (2 <= M <= 8) FP32 GEMM
// Reads & dequantizes each weight row ONCE across all M tokens (zero BF16 scratch
// write+read, zero rocBLAS overhead, and exact FP32 parity with M=1 GEMV!).
// ============================================================================
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

__device__ __forceinline__ float dot32_w_x_bf16(const float w[32], const __nv_bfloat16* __restrict__ x32) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 u = x_u4[k];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        const int base = k * 8;
        acc = fmaf(w[base + 0], f0.x,
              fmaf(w[base + 1], f0.y,
              fmaf(w[base + 2], f1.x,
              fmaf(w[base + 3], f1.y,
              fmaf(w[base + 4], f2.x,
              fmaf(w[base + 5], f2.y,
              fmaf(w[base + 6], f3.x,
              fmaf(w[base + 7], f3.y, acc))))))));
    }
    return acc;
}

template <uint32_t TYPE, typename X_T, int MAX_M>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_kernel(
    const uint8_t* __restrict__ W,
    const X_T* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (sizeof(X_T) == 4) {
                    acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
                } else {
                    acc[m] += dot32_w_x_bf16(w, X + size_t(m) * size_t(K) + xoff);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float a = acc[m];
            a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
            if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
        }
    }
}

template <uint32_t TYPE, typename X_T, int MAX_M>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_splitk_kernel(
    const uint8_t* __restrict__ W,
    const X_T* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    float w[32];
    for (int g = tid; g < ng; g += 128) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (sizeof(X_T) == 4) {
                    acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
                } else {
                    acc[m] += dot32_w_x_bf16(w, X + size_t(m) * size_t(K) + xoff);
                }
            }
        }
    }
    __shared__ float s_w[4][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0) s_w[warp][m] = a;
        }
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
void launch_gemm_small_m_impl(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if (M <= 8 && (K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemm_small_m_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            } else {
                ggml_gemm_small_m_bf16_vec8_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 4) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 4><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 4><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else if (M <= 8) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 8><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 8><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, float, 16><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, float, 16><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemm_small_m_bf16_in_impl(const void* W, const __nv_bfloat16* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 4) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 4><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 4><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else if (M <= 8) {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 8><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 8><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    } else {
        if (N <= 512 && K >= 1024) {
            ggml_gemm_small_m_splitk_kernel<TYPE, __nv_bfloat16, 16><<<N, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        } else {
            ggml_gemm_small_m_kernel<TYPE, __nv_bfloat16, 16><<<(N + 7) / 8, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

// ============================================================================
// Public CPU & GPU Entry Points
// ============================================================================

void dequant_row_cpu(uint32_t type, const void* src, float* dst, int K) {
    DISPATCH_GGML_TYPE(type, dequant_row_cpu_impl, src, dst, K);
}

float vec_dot_cpu(uint32_t type, const void* w_row, const float* x, int K) {
    float out = 0.0f;
    DISPATCH_GGML_TYPE(type, vec_dot_cpu_impl, w_row, x, K, &out);
    return out;
}

void gemv_cpu(uint32_t type, const void* W, const float* x, float* y, int N, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(type, K);
    for (int r = 0; r < N; ++r) {
        y[r] = vec_dot_cpu(type, base + size_t(r) * rb, x, K);
    }
}

void moe_expert_accum_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    uint32_t down_type, const void* down_w,
    const float* x, float* y_accum,
    float weight, int H, int FF)
{
    std::vector<float> inter(static_cast<size_t>(FF));
    const uint8_t* g_base = static_cast<const uint8_t*>(gate_w);
    const uint8_t* u_base = static_cast<const uint8_t*>(up_w);
    const uint8_t* d_base = static_cast<const uint8_t*>(down_w);
    const size_t g_rb = row_bytes(gate_type, H);
    const size_t u_rb = row_bytes(up_type, H);
    const size_t d_rb = row_bytes(down_type, FF);
    for (int j = 0; j < FF; ++j) {
        const float gv = vec_dot_cpu(gate_type, g_base + size_t(j) * g_rb, x, H);
        const float uv = vec_dot_cpu(up_type,   u_base + size_t(j) * u_rb, x, H);
        inter[j] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    for (int r = 0; r < H; ++r) {
        y_accum[r] += weight * vec_dot_cpu(down_type, d_base + size_t(r) * d_rb, inter.data(), FF);
    }
}

void moe_gate_up_silu_rows_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    const float* x, float* inter_out,
    int j0, int j1, int H)
{
    if (j0 >= j1) return;
    float up_tmp[640];
    const int cnt = j1 - j0;
    DISPATCH_GGML_TYPE(gate_type, gemv_rows_cpu_impl, gate_w, x, inter_out, j0, j1, H);
    if (cnt <= 640) {
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, up_tmp - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * up_tmp[j - j0];
        }
    } else {
        std::vector<float> uvec(static_cast<size_t>(cnt));
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, uvec.data() - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * uvec[size_t(j - j0)];
        }
    }
}

void moe_down_accum_rows_cpu(
    uint32_t down_type,
    const void* const* down_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0, int d1, int FF)
{
    if (d0 >= d1 || num_experts <= 0) return;
    DISPATCH_GGML_TYPE(down_type, moe_down_accum_rows_cpu_impl,
                       down_ptrs, weights, inter_all, num_experts, y_out, d0, d1, FF);
}

void launch_ggml_gemv_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int N, int K, cudaStream_t stream, bool add_to_y, float scale)
{
    DISPATCH_GGML_TYPE(type, launch_gemv_impl, W_dev, x_f32, y_f32, N, K, stream, add_to_y, scale);
}

void launch_ggml_gemv_pair_f32(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const float* x_f32, float* y0_f32, float* y1_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if (type0 == type1) {
        DISPATCH_GGML_TYPE(type0, launch_gemv_pair_impl, W0_dev, W1_dev, x_f32, y0_f32, y1_f32, N, K, stream);
        return;
    }
    launch_ggml_gemv_f32(type0, W0_dev, x_f32, y0_f32, N, K, stream, false, 1.0f);
    launch_ggml_gemv_f32(type1, W1_dev, x_f32, y1_f32, N, K, stream, false, 1.0f);
}

bool launch_ggml_q4k_gate_up_silu_f32(
    const void* W_gate_dev, const void* W_up_dev,
    const float* x_f32, float* out_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    const int ng = K >> 5;
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    } else {
        const int blocks = (N + 3) / 4;
        ggml_gemv_pair_warp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
void launch_ggml_gemv_argmax_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* d_scratch,
    int32_t* d_argmax_out, int N, int K, cudaStream_t stream)
{
    if ((K & 255) == 0 && K <= 8192 && N >= 256) {
        DISPATCH_GGML_TYPE(type, launch_gemv_argmax_impl, W_dev, x_f32, d_scratch, d_argmax_out, N, K, stream);
        return;
    }
    // Fallback for tiny/unaligned shapes: materialize logits then argmax via caller's scratch
    launch_ggml_gemv_f32(type, W_dev, x_f32, d_scratch, N, K, stream, false, 1.0f);
    // Simple 1-block argmax fallback
    const int blocks = (N + 255) / 256;
    (void)blocks;
    // Note: callers only invoke launch_ggml_gemv_argmax_f32 for LM head (K=2560, N=248320 -> always hits fast path!)
    throw std::runtime_error("launch_ggml_gemv_argmax_f32: requires K%256==0, K<=6144, N>=256");
}

void launch_ggml_dequant_bf16(
    uint32_t type, const void* W_dev, __nv_bfloat16* dst_bf16,
    int N, int K, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_dequant_bf16_impl, W_dev, dst_bf16, N, K, stream);
}

// Tile index for the IQ_T32 band-major layout. Defined outside the HIP WMMA block below:
// repack_iq_to_t32_cpu() uses it on every backend, so CUDA builds need it too.
__host__ __device__ __forceinline__ size_t iq_t32_tile_index(int tn32, int sb, int n_tiles32, int n_sb) {
    const int band0 = tn32 & ~31;
    const int band_len = (n_tiles32 - band0 < 32) ? (n_tiles32 - band0) : 32;
    const int local = tn32 & 31;
    return size_t(band0) * size_t(n_sb) + size_t(sb) * size_t(band_len) + size_t(local);
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream);

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_quant_bm16_f32in_gfx11_impl(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_quant_bm16_bf16in_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);
#endif

#if !defined(__HIP_PLATFORM_AMD__)
static bool cuda_can_use_bf16_mma();
static bool launch_ggml_bf16_linear_m16_cuda(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);
#endif

void launch_ggml_linear(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M == 1) {
        launch_ggml_gemv_f32(type, W_dev, x_f32, y_f32, N, K, stream, false, 1.0f);
        return;
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (type == uint32_t(GgmlType::BF16) && M >= 2 && M <= 16 && (N & 15) == 0 && (K & 127) == 0 &&
        x_bf16_buf != nullptr && ((reinterpret_cast<uintptr_t>(W_dev) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0) && cuda_can_use_bf16_mma()) {
        const size_t x_elems = size_t(M) * size_t(K);
        if ((x_elems & 3ULL) == 0) {
            const size_t n4 = x_elems >> 2;
            f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
        } else {
            f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        if (launch_ggml_bf16_linear_m16_cuda(W_dev, x_bf16_buf, y_f32, M, N, K, stream)) return;
    }
#endif
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 9 && M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        const size_t x_elems = size_t(M) * size_t(K);
        if ((x_elems & 3ULL) == 0) {
            const size_t n4 = x_elems >> 2;
            f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
        } else {
            f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M >= 9 && M <= 16 && N > 512 && (K & 63) == 0 &&
        type != uint32_t(GgmlType::BF16) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        DISPATCH_GGML_TYPE(type, launch_linear_quant_bm16_f32in_gfx11_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
#endif
    if (M >= 2 && M <= 16 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
    // Convert X [M, K] FP32 -> BF16 (vectorized float4->uint2 when 4-aligned)
    const size_t x_elems = size_t(M) * size_t(K);
    if ((x_elems & 3ULL) == 0) {
        const size_t n4 = x_elems >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
    } else {
        f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    launch_ggml_linear_bf16_in(type, W_dev, x_bf16_buf, y_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

#if !defined(__HIP_PLATFORM_AMD__)
static inline bool ggml_cuda_has_sm80() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    static int cache[32] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    if (dev < 32 && cache[dev] >= 0) return cache[dev] != 0;
    int major = 0;
    const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (major >= 8);
    if (dev < 32) cache[dev] = ok ? 1 : 0;
    return ok;
}
#endif

void launch_ggml_linear_bf16_in(
    uint32_t type, const void* W_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::BF16)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_bf16_bm16_gfx11_impl(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M >= 9 && M <= 16 && N > 512 && (K & 63) == 0 &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        DISPATCH_GGML_TYPE(type, launch_linear_quant_bm16_bf16in_gfx11_impl, W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
#endif
#if !defined(__HIP_PLATFORM_AMD__)
    if (type == uint32_t(GgmlType::BF16) && M >= 1 && M <= 16 && (N & 15) == 0 && (K & 127) == 0) {
        if (launch_ggml_bf16_linear_m16_cuda(W_dev, x_bf16_buf, y_f32, M, N, K, stream)) return;
    }
#endif
    if (M <= 16 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_bf16_in_impl, W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }

    const int max_tile_n = std::max(1, int(w_bf16_scratch_elems / size_t(K)));
    const size_t rb = row_bytes(type, K);
    const uint8_t* w_base = static_cast<const uint8_t*>(W_dev);

#if !defined(__HIP_PLATFORM_AMD__)
    const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                 (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#endif
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* w_ptr = nullptr;
        if (type == uint32_t(GgmlType::BF16)) {
            w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_base + size_t(n0) * rb);
        } else {
            launch_ggml_dequant_bf16(type, w_base + size_t(n0) * rb, w_bf16_scratch, tn, K, stream);
            w_ptr = w_bf16_scratch;
        }
        // Row-major Y[M, tn] = X[M, K] @ W[tn, K]^T  <=>  Col-major Y^T[tn, M] = W^T[tn, K] @ X^T[K, M]
#if !defined(__HIP_PLATFORM_AMD__)
        if (cuda_direct_f32) {
            // On NVIDIA sm_80+, cuBLAS natively writes FP32 strided directly into y_f32 + n0 (ldc = N),
            // avoiding the intermediate y_bf16_scratch round-trip and BF16->F32 conversion kernel.
            cublasStatus_t st = cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tn, M, K,
                &alpha,
                w_ptr, CUDA_R_16BF, K,
                x_bf16_buf, CUDA_R_16BF, K,
                &beta,
                y_f32 + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("launch_ggml_linear(direct_f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
            }
            continue;
        }
#endif
        // Output BF16 with CUBLAS_COMPUTE_32F (avoids rocBLAS BF16->F32 fallback on AMD RDNA3).
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K,
            &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta,
            y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if (((tn & 3) == 0) && ((N & 3) == 0) && ((n0 & 3) == 0)) {
            const size_t tot4 = size_t(M) * size_t(tn >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        } else {
            const size_t y_elems = size_t(M) * size_t(tn);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_f32, M, N, n0, tn);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_linear_pair_bf16_in(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const __nv_bfloat16* x_bf16_buf,
    float* y0_f32, float* y1_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    size_t y_bf16_scratch_elems)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 &&
        type0 == uint32_t(GgmlType::Q4_K) && type1 == uint32_t(GgmlType::Q4_K) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_pair_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(
            W0_dev, W1_dev, x_bf16_buf, y0_f32, y1_f32, M, N, K, stream);
        return;
    }
#endif

    // Cross-platform tiled fused 2N cublasGemmEx: dequantizes W0[tn, K] and W1[tn, K] side-by-side
    // into w_bf16_scratch so X_bf16[M, K] is read ONCE across both projections.
    if (M > 16 && (N & 3) == 0 && cublas != nullptr &&
        w_bf16_scratch != nullptr && y_bf16_scratch != nullptr && y_bf16_scratch_elems > 0 &&
        type0 != uint32_t(GgmlType::BF16) && type1 != uint32_t(GgmlType::BF16) &&
        std::getenv("NEFON_NO_FUSED_PAIR_BF16") == nullptr) {
#if !defined(__HIP_PLATFORM_AMD__)
        const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                     (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#else
        const bool cuda_direct_f32 = false;
#endif
        const size_t tn_w = w_bf16_scratch_elems / (2ULL * size_t(K));
        const size_t y_per_tn = size_t(M) * (cuda_direct_f32 ? 4ULL : 2ULL);
        const size_t tn_y = y_bf16_scratch_elems / y_per_tn;
        const int max_tile_n = int(std::min<size_t>(size_t(N), std::min(tn_w, tn_y))) & ~3;
        if (max_tile_n >= 64) {
            const size_t rb0 = row_bytes(type0, K);
            const size_t rb1 = row_bytes(type1, K);
            const uint8_t* w0_base = static_cast<const uint8_t*>(W0_dev);
            const uint8_t* w1_base = static_cast<const uint8_t*>(W1_dev);
            const float alpha = 1.0f, beta = 0.0f;
            for (int n0 = 0; n0 < N; n0 += max_tile_n) {
                const int tn = std::min(max_tile_n, N - n0);
                launch_ggml_dequant_bf16(type0, w0_base + size_t(n0) * rb0, w_bf16_scratch, tn, K, stream);
                launch_ggml_dequant_bf16(type1, w1_base + size_t(n0) * rb1, w_bf16_scratch + size_t(tn) * size_t(K), tn, K, stream);
                const size_t tot4 = size_t(M) * size_t(tn >> 2);
                if (cuda_direct_f32) {
                    float* y_pair_f32 = reinterpret_cast<float*>(y_bf16_scratch);
                    cublasStatus_t st = cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tn * 2, M, K, &alpha,
                        w_bf16_scratch, CUDA_R_16BF, K,
                        x_bf16_buf, CUDA_R_16BF, K, &beta,
                        y_pair_f32, CUDA_R_32F, tn * 2,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("launch_ggml_linear_pair_bf16_in(f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
                    }
                    f32_pair_split_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(y_pair_f32),
                        reinterpret_cast<float4*>(y0_f32),
                        reinterpret_cast<float4*>(y1_f32),
                        M, N >> 2, n0 >> 2, tn >> 2);
                } else {
                    cublasStatus_t st = cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tn * 2, M, K, &alpha,
                        w_bf16_scratch, CUDA_R_16BF, K,
                        x_bf16_buf, CUDA_R_16BF, K, &beta,
                        y_bf16_scratch, CUDA_R_16BF, tn * 2,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("launch_ggml_linear_pair_bf16_in: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
                    }
                    bf16_pair_split_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const uint2*>(y_bf16_scratch),
                        reinterpret_cast<float4*>(y0_f32),
                        reinterpret_cast<float4*>(y1_f32),
                        M, N >> 2, n0 >> 2, tn >> 2);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            return;
        }
    }

    launch_ggml_linear_bf16_in(type0, W0_dev, x_bf16_buf, y0_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
    launch_ggml_linear_bf16_in(type1, W1_dev, x_bf16_buf, y1_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

bool launch_ggml_linear_gate_up_silu_bf16_in(
    uint32_t type_gate, const void* W_gate_dev,
    uint32_t type_up, const void* W_up_dev,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* gate_tile_bf16, __nv_bfloat16* up_tile_bf16,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 16 || N <= 0 || K <= 0 || (N & 3) != 0) return false;
    if (!cublas || !w_bf16_scratch || !gate_tile_bf16 || !up_tile_bf16) return false;
    if (std::getenv("NEFON_NO_FUSED_BF16_GU") != nullptr) return false;

    int max_tile_n = int(std::min<size_t>(size_t(N), w_bf16_scratch_elems / size_t(K))) & ~3;
    if (max_tile_n < 4) return false;
    // Keep per-tile gate+up BF16 footprints L2-cache-friendly (<= 4096 cols at large M)
    if (M >= 128 && max_tile_n > 4096) max_tile_n = 4096;

    const size_t rb_g = row_bytes(type_gate, K);
    const size_t rb_u = row_bytes(type_up, K);
    const uint8_t* wg_base = static_cast<const uint8_t*>(W_gate_dev);
    const uint8_t* wu_base = static_cast<const uint8_t*>(W_up_dev);
    const float alpha = 1.0f, beta = 0.0f;

    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* wg_ptr = nullptr;
        if (type_gate == uint32_t(GgmlType::BF16)) {
            wg_ptr = reinterpret_cast<const __nv_bfloat16*>(wg_base + size_t(n0) * rb_g);
        } else {
            launch_ggml_dequant_bf16(type_gate, wg_base + size_t(n0) * rb_g, w_bf16_scratch, tn, K, stream);
            wg_ptr = w_bf16_scratch;
        }
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            wg_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            gate_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_gate_up_silu_bf16_in(gate): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }

        const __nv_bfloat16* wu_ptr = nullptr;
        if (type_up == uint32_t(GgmlType::BF16)) {
            wu_ptr = reinterpret_cast<const __nv_bfloat16*>(wu_base + size_t(n0) * rb_u);
        } else {
            launch_ggml_dequant_bf16(type_up, wu_base + size_t(n0) * rb_u, w_bf16_scratch, tn, K, stream);
            wu_ptr = w_bf16_scratch;
        }
        st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            wu_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            up_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_gate_up_silu_bf16_in(up): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }

        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_gate_up_silu_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(gate_tile_bf16),
            reinterpret_cast<const uint2*>(up_tile_bf16),
            reinterpret_cast<uint2*>(y_bf16_out),
            M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    return true;
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if ((n & 3ULL) == 0) {
        const size_t n4 = n >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_linear_tiled_m(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, int tile_m,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= tile_m || size_t(N) * size_t(K) > w_bf16_scratch_elems) {
        for (int off = 0; off < M; off += tile_m) {
            const int m = std::min(tile_m, M - off);
            launch_ggml_linear(type, W_dev, x_f32 + size_t(off) * size_t(K),
                               y_f32 + size_t(off) * size_t(N), m, N, K,
                               x_bf16_buf, w_bf16_scratch, w_bf16_scratch_elems,
                               y_bf16_scratch, cublas, stream);
        }
        return;
    }

    // Dequantize W[N, K] ONCE into w_bf16_scratch, then stream X/Y in tile_m slices!
    const __nv_bfloat16* w_ptr = nullptr;
    if (type == uint32_t(GgmlType::BF16)) {
        w_ptr = reinterpret_cast<const __nv_bfloat16*>(W_dev);
    } else {
        launch_ggml_dequant_bf16(type, W_dev, w_bf16_scratch, N, K, stream);
        w_ptr = w_bf16_scratch;
    }

#if !defined(__HIP_PLATFORM_AMD__)
    const bool cuda_direct_f32 = ggml_cuda_has_sm80() &&
                                 (std::getenv("NEFON_NO_CUDA_DIRECT_F32_GEMM") == nullptr);
#endif
    const float alpha = 1.0f, beta = 0.0f;
    for (int off = 0; off < M; off += tile_m) {
        const int m = std::min(tile_m, M - off);
        const float* x_s = x_f32 + size_t(off) * size_t(K);
        float* y_s = y_f32 + size_t(off) * size_t(N);
        launch_f32_to_bf16(x_s, x_bf16_buf, size_t(m) * size_t(K), stream);
#if !defined(__HIP_PLATFORM_AMD__)
        if (cuda_direct_f32) {
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, m, K, &alpha,
                w_ptr, CUDA_R_16BF, K,
                x_bf16_buf, CUDA_R_16BF, K, &beta,
                y_s, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("launch_ggml_linear_tiled_m(direct_f32): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
            }
            continue;
        }
#endif
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, m, K, &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            y_bf16_scratch, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_tiled_m: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if ((N & 3) == 0) {
            const size_t tot4 = size_t(m) * size_t(N >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_s), m, N >> 2, 0, N >> 2);
        } else {
            const size_t y_elems = size_t(m) * size_t(N);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_s, m, N, 0, N);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_embed_lookup(
    uint32_t type, const void* embd_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int H, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_embed_impl, embd_dev, d_token_ids, out_f32, M, H, stream);
}

void launch_ggml_moe_gate_up_silu_m1(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const float* x_f32, float* inter_f32,
    int num_active, int H, int FF, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_same_impl,
                           d_gate_ptrs, d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_only_impl,
                           d_gate_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_up_mul_impl,
                           d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    }
}

void launch_ggml_moe_down_accum_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs, const float* d_weights,
    const float* inter_f32, float* y_out_f32,
    int num_active, int H, int FF, bool add_to_y, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_down_impl,
                       d_down_ptrs, d_weights, inter_f32, y_out_f32, num_active, H, FF, add_to_y, d_num_active, stream);
}

void launch_ggml_moe_expert_multi_m(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    uint32_t down_type, const void* down_dev,
    const float* x_f32, float* y_out_f32,
    const int32_t* d_tok_idx, const float* d_tok_weight,
    int cnt, int H, int FF,
    __nv_bfloat16* scratch_bf16,
    float* /*scratch_f32*/,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (cnt <= 0) return;
    // Fast direct-quant path for small token counts per expert (typical for 512-expert MoE prefill!)
    if (cnt <= 8) {
        float* inter = reinterpret_cast<float*>(scratch_bf16);
        if (gate_type == up_type) {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_small_same_impl,
                               gate_dev, up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, stream);
        } else {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_proj_small_impl,
                               gate_dev, x_f32, d_tok_idx, inter, cnt, H, FF, false, stream);
            DISPATCH_GGML_TYPE(up_type, launch_moe_proj_small_impl,
                               up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, true, stream);
        }
        DISPATCH_GGML_TYPE(down_type, launch_moe_down_scatter_small_impl,
                           down_dev, inter, d_tok_idx, d_tok_weight, y_out_f32, cnt, H, FF, stream);
        return;
    }
    // Partition scratch_bf16:
    //   x_g    [cnt, H]
    //   gate_o [cnt, FF]
    //   up_o   [cnt, FF]
    //   w_buf  [H * FF]  (reused for gate [FF, H], up [FF, H], down [H, FF])
    //   y_g    [cnt, H]  (aliased over x_g after gate & up finish!)
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(cnt) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(cnt) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(cnt) * size_t(FF);

    const size_t x_n = size_t(cnt) * size_t(H);
    gather_rows_f32_to_bf16_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_f32, d_tok_idx, x_g, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 1. Gate: [cnt, FF] = x_g[cnt, H] @ gate[FF, H]^T
    launch_ggml_dequant_bf16(gate_type, gate_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 gate_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 2. Up: [cnt, FF] = x_g[cnt, H] @ up[FF, H]^T
    launch_ggml_dequant_bf16(up_type, up_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 up_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. SiLU(gate) * up -> gate_o
    const size_t f_n = size_t(cnt) * size_t(FF);
    silu_mul_bf16_kernel<<<int((f_n + 255) / 256), 256, 0, stream>>>(gate_o, up_o, gate_o, f_n);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4. Down: y_g[cnt, H] = gate_o[cnt, FF] @ down[H, FF]^T (reuse x_g as y_g!)
    launch_ggml_dequant_bf16(down_type, down_dev, w_buf, H, FF, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
                 w_buf, CUDA_R_16BF, FF, gate_o, CUDA_R_16BF, FF, &beta,
                 x_g, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. Weighted scatter-add into y_out_f32[tok_idx[t], :]
    scatter_weighted_add_bf16_to_f32_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_g, d_tok_idx, d_tok_weight, y_out_f32, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_batched_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_pair_gate_ptrs,
    const void* const* d_pair_up_ptrs,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_pairs, int H, int FF, cudaStream_t stream)
{
    if (num_pairs <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_gate_up_same_impl,
                           d_pair_gate_ptrs, d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32,
                           num_pairs, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_proj_impl,
                           d_pair_gate_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_batched_proj_impl,
                           d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, true, stream);
    }
}

void launch_ggml_moe_batched_down_accum(
    uint32_t down_type,
    const void* const* d_tok_down_ptrs,
    const int32_t* d_tok_pair_idx,
    const float* d_tok_weights,
    const int32_t* d_tok_offsets,
    const float* inter_f32, float* y_out_f32,
    int M, int H, int FF, cudaStream_t stream)
{
    if (M <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_batched_down_impl,
                       d_tok_down_ptrs, d_tok_pair_idx, d_tok_weights, d_tok_offsets,
                       inter_f32, y_out_f32, M, H, FF, stream);
}

void launch_ggml_moe_grouped_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_tile_gate_ptrs,
    const void* const* d_tile_up_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_gate_up_same_impl,
                           d_tile_gate_ptrs, d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt,
                           d_pair_tok, x_f32, inter_f32, num_tiles, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_proj_impl,
                           d_tile_gate_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_grouped_proj_impl,
                           d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, true, stream);
    }
}

void launch_ggml_moe_grouped_down_accum(
    uint32_t down_type,
    const void* const* d_tile_down_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* inter_f32, float* y_out_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_grouped_down_impl,
                       d_tile_down_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                       d_pair_w, inter_f32, y_out_f32, num_tiles, H, FF, stream);
}

void launch_ggml_moe_batched_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int* h_pair_off,
    const int* h_cnt,
    int B, int total_pairs,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* x_f32, float* y_out_f32,
    int H, int FF,
    __nv_bfloat16* scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (B <= 0 || total_pairs <= 0) return;
    // Scratch layout (guaranteed <= 55 MiB < 64 MiB for B <= 12, total_pairs <= 2048):
    //   x_g    [total_pairs, H]   (aliased with y_g after gate+up finish!)
    //   gate_o [total_pairs, FF]
    //   up_o   [total_pairs, FF]
    //   w_buf  [B, H * FF]
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(total_pairs) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(total_pairs) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(total_pairs) * size_t(FF);
    const size_t w_stride = size_t(H) * size_t(FF);

    // 1. Vectorized gather X[pair_tok] F32 -> x_g BF16 (1 launch for all B experts!)
    const size_t x_n4 = size_t(total_pairs) * size_t(H >> 2);
    gather_rows_f32_to_bf16_vec4_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x_f32), d_pair_tok, reinterpret_cast<uint2*>(x_g), total_pairs, H >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 2. Batch-dequant all B gate matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(gate_type, launch_dequant_batch_bf16_impl, d_gate_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: gate GEMM failed");
        }
    }

    // 3. Batch-dequant all B up matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(up_type, launch_dequant_batch_bf16_impl, d_up_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            up_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: up GEMM failed");
        }
    }

    // 4. Vectorized fused SiLU(gate) * up across all pairs in 1 launch!
    const size_t i_n4 = (size_t(total_pairs) * size_t(FF)) >> 2;
    silu_mul_bf16_vec4_kernel<<<int((i_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_o), reinterpret_cast<const uint2*>(up_o),
        reinterpret_cast<uint2*>(gate_o), i_n4);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 5. Batch-dequant all B down matrices in 1 launch + B back-to-back BF16 WMMA GEMMs -> y_g (aliased over x_g)!
    DISPATCH_GGML_TYPE(down_type, launch_dequant_batch_bf16_impl, d_down_ptrs, w_buf, B, H, FF, stream);
    __nv_bfloat16* y_g = x_g;
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, FF,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF, &beta,
            y_g + size_t(off) * size_t(H), CUDA_R_16BF, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: down GEMM failed");
        }
    }

    // 6. Single vectorized atomic scatter-add into y_out_f32!
    scatter_weighted_add_bf16_atomic_f32_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_g), d_pair_tok, d_pair_w, y_out_f32, total_pairs, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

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

__device__ __forceinline__ void store_f32x32_to_bf16_lds(const float vals[32], __nv_bfloat16* dst);

__device__ __forceinline__ void prefetch_q4k_pair_u4(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, uint4& hdr, uint4& my_q)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    hdr = *reinterpret_cast<const uint4*>(b);
    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
}

__device__ __forceinline__ void unpack_q4k_pair_u4_to_bf16_lds(
    int k0, int b_g, uint4 hdr, uint4 my_q, __nv_bfloat16* __restrict__ dst)
{
    const int g32 = (k0 >> 5) + b_g;
    const int ib = g32 & 7;
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    const float ds = d * float(sc);
    const float dm = dmin * float(m);

    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    float vals[32];
    const int nib_shift = b_g * 4;
    auto unpack4 = [&](uint32_t w, int base) {
        vals[base + 0] = ds * float((w >> (0  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 1] = ds * float((w >> (8  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 2] = ds * float((w >> (16 + nib_shift)) & 0x0Fu) - dm;
        vals[base + 3] = ds * float((w >> (24 + nib_shift)) & 0x0Fu) - dm;
    };
    unpack4(q0.x, 0);
    unpack4(q0.y, 4);
    unpack4(q0.z, 8);
    unpack4(q0.w, 12);
    unpack4(q1.x, 16);
    unpack4(q1.y, 20);
    unpack4(q1.z, 24);
    unpack4(q1.w, 28);
    store_f32x32_to_bf16_lds(vals, dst);
}

__device__ __forceinline__ void dequant_q4k_pair_u4_to_bf16_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, __nv_bfloat16* __restrict__ dst)
{
    uint4 hdr, my_q;
    prefetch_q4k_pair_u4(w_row_ptr, k0, b_g, hdr, my_q);
    unpack_q4k_pair_u4_to_bf16_lds(k0, b_g, hdr, my_q, dst);
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = (tid < 128) ? (W + size_t(min(cta_n + b_r, N - 1)) * rbytes) : nullptr;

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 + l16][ks * 16]);
                const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                acc1 = wmma_bf16_16x16x16(a, b1, acc1);
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
            if (n1 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)] = acc1[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_bn128_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 128;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (64 cols of N each -> 128)

    const int b_r = tid >> 1; // 0..127
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, &s_B[b_r][b_g * 32]);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, &s_B[b_r][b_g * 32]);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 + l16;
    const int n1 = n0 + 16;
    const int n2 = n0 + 32;
    const int n3 = n0 + 48;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr = Y_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) yr[n0] = acc0[i];
            if (n1 < N) yr[n1] = acc1[i];
            if (n2 < N) yr[n2] = acc2[i];
            if (n3 < N) yr[n3] = acc3[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_pair_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W0 : W1;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_B0[b_r][b_g * 32] : &s_B1[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc0_w1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W0) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W1) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, s_B_dst);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr0 = Y0_f32 + size_t(m_idx) * size_t(N);
            float* yr1 = Y1_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) { yr0[n0] = acc0_w0[i]; yr1[n0] = acc0_w1[i]; }
            if (n1 < N) { yr0[n1] = acc1_w0[i]; yr1[n1] = acc1_w1[i]; }
        }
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

__device__ __forceinline__ void dequant_q4k_pair_u4_to_u8_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g,
    uint8_t* __restrict__ dst, float& out_ds, float& out_dm)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    out_ds = d * float(sc);
    out_dm = dmin * float(m);

    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    const uint4 my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    const int shift = b_g * 4;
    uint4 u0, u1;
    u0.x = (q0.x >> shift) & 0x0F0F0F0Fu;
    u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
    u0.z = (q0.z >> shift) & 0x0F0F0F0Fu;
    u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
    u1.x = (q1.x >> shift) & 0x0F0F0F0Fu;
    u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
    u1.z = (q1.z >> shift) & 0x0F0F0F0Fu;
    u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
    *reinterpret_cast<uint4*>(dst)      = u0;
    *reinterpret_cast<uint4*>(dst + 16) = u1;
}

__device__ __forceinline__ void quant_x_bf16_to_i8_lds(
    const __nv_bfloat16* __restrict__ X_bf16,
    int M, int K, int k0, int tid,
    int8_t s_A[16][72], float s_xs[16][2], float s_xsum[16][2])
{
    const int mg  = tid >> 2; // 0..31 -> (row 0..15, grp 0..1)
    const int sub = tid & 3;  // 0..3  -> 8 elements each
    const int a_r = mg >> 1;  // 0..15
    const int a_g = mg & 1;   // 0..1
    const __nv_bfloat16* xp = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K) + size_t(k0 + a_g * 32 + sub * 8);
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __bfloat1622float2(b2[j]);
        f[j * 2 + 0] = p.x;
        f[j * 2 + 1] = p.y;
        mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    const float inv_xs = 1.0f / xs;
    int8_t q[8];
    int qsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
        q[j] = static_cast<int8_t>(qi);
        qsum += qi;
    }
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    *reinterpret_cast<uint2*>(&s_A[a_r][a_g * 32 + sub * 8]) = *reinterpret_cast<const uint2*>(q);
    if (sub == 0) {
        s_xs[a_r][a_g] = xs;
        s_xsum[a_r][a_g] = float(qsum) * xs;
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3; // 0..31
    const int b_g = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int mg  = tid >> 1; // 0..127
    const int sub = tid & 1;  // 0..1
    const int a_r = mg >> 3;  // 0..15
    const int a_g = mg & 7;   // 0..7
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint4 my_q = make_uint4(0, 0, 0, 0);
    uint4 xv0 = make_uint4(0, 0, 0, 0);
    uint4 xv1 = make_uint4(0, 0, 0, 0);
    if (sb_start < sb_end) {
        const uint8_t* blk0 = w_row_ptr + size_t(sb_start) * 144;
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk0);
        my_q = *reinterpret_cast<const uint4*>(blk0 + 16 + b_g * 16);
        const __nv_bfloat16* xp0 = x_base + size_t(sb_start * 256 + a_g * 32 + sub * 16);
        xv0 = *reinterpret_cast<const uint4*>(xp0);
        xv1 = *reinterpret_cast<const uint4*>(xp0 + 8);
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;

        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }
        __syncthreads();

        uint4 hdr_next = make_uint4(0, 0, 0, 0);
        uint4 my_q_next = make_uint4(0, 0, 0, 0);
        uint4 xv0_next = make_uint4(0, 0, 0, 0);
        uint4 xv1_next = make_uint4(0, 0, 0, 0);
        if (sb + 1 < sb_end) {
            const uint8_t* blk_n = w_row_ptr + size_t(sb + 1) * 144;
            if (b_g == 0) hdr_next = *reinterpret_cast<const uint4*>(blk_n);
            my_q_next = *reinterpret_cast<const uint4*>(blk_n + 16 + b_g * 16);
            const __nv_bfloat16* xpn = x_base + size_t((sb + 1) * 256 + a_g * 32 + sub * 16);
            xv0_next = *reinterpret_cast<const uint4*>(xpn);
            xv1_next = *reinterpret_cast<const uint4*>(xpn + 8);
        }

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        hdr = hdr_next; my_q = my_q_next; xv0 = xv0_next; xv1 = xv1_next;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wk][wn][lane][i] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float tot = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] + s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], tot);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = tot;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm64_bn64_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B[64][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 2; // 0..1 (32 M-rows per warp)
    const int wn    = warp & 3;  // 0..3 (16 N-cols per warp)

    const int row   = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3 (2 sub-blocks per thread)
    const int leader = tid & ~3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + row, N - 1)) * rbytes;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + row, M - 1)) * size_t(K);

    float acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;
    }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(p * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(p * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[row][p * 2 + 0] = d * float(sc0);
        s_dm[row][p * 2 + 0] = dmin * float(m0);
        s_ds[row][p * 2 + 1] = d * float(sc1);
        s_dm[row][p * 2 + 1] = dmin * float(m1);

        const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 0);
        const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 16);
        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 48]) = u3;

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[row][g] = xs;
            s_xsum[row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int a_row = wm * 32 + mt * 16 + l16;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_loc = wm * 32 + mt * 16 + 2 * i + hi;
                    acc[mt][i] += (s_xs[m_loc][g] * ds) * float(iacc[i]) - dm * s_xsum[m_loc][g];
                }
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = cta_m + wm * 32 + mt * 16 + 2 * i + hi;
                if (m_idx < M) {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[mt][i];
                }
            }
        }
    }
}

template <bool FUSED_SILU>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm64_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B0[32][264];
    __shared__ uint8_t s_B1[32][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds0[32][8], s_dm0[32][8];
    __shared__ float   s_ds1[32][8], s_dm1[32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 M-rows per warp)
    const int wn    = warp & 1;  // 0..1 (16 N-cols per warp)

    const int b_r    = tid >> 3; // 0..31
    const int b_g    = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_row = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + a_row, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto load_w_tile = [&](const uint8_t* w_ptr, uint8_t s_B[32][264],
                           float s_ds[32][8], float s_dm[32][8], int sb) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
    };

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        load_w_tile(w0_ptr, s_B0, s_ds0, s_dm0, sb);
        load_w_tile(w1_ptr, s_B1, s_ds1, s_dm1, sb);

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[a_row][g] = xs;
            s_xsum[a_row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int a_r = wm * 16 + l16;
        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc0 = wmma_iu8_16x16x16(a0, b00, iacc0);
            iacc0 = wmma_iu8_16x16x16(a1, b01, iacc0);
            iacc1 = wmma_iu8_16x16x16(a0, b10, iacc1);
            iacc1 = wmma_iu8_16x16x16(a1, b11, iacc1);
            const float ds0 = s_ds0[col][g], dm0 = s_dm0[col][g];
            const float ds1 = s_ds1[col][g], dm1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_loc = wm * 16 + 2 * i + hi;
                const float xs = s_xs[m_loc][g];
                const float xsum = s_xsum[m_loc][g];
                acc0[i] += (xs * ds0) * float(iacc0[i]) - dm0 * xsum;
                acc1[i] += (xs * ds1) * float(iacc1[i]) - dm1 * xsum;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                if constexpr (FUSED_SILU) {
                    const float g = acc0[i];
                    const float silu_g = g / (1.0f + __expf(-g));
                    out_bf16[off] = __float2bfloat16(silu_g * acc1[i]);
                } else {
                    Y0_f32[off] = acc0[i];
                    Y1_f32[off] = acc1[i];
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds[64][2];
    __shared__ float   s_dm[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds_v = 0.0f, dm_v = 0.0f;
        dequant_q4k_pair_u4_to_u8_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32], ds_v, dm_v);
        s_ds[b_r][b_g] = ds_v;
        s_dm[b_r][b_g] = dm_v;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        // 1) Quantize X [16, 256] + load W_gate [32, 256]
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        const uint8_t* blk_g = wg_row + size_t(sb) * 144;
        const uint8_t* blk_u = wu_row + size_t(sb) * 144;
        uint4 hdr_g = make_uint4(0, 0, 0, 0);
        uint4 hdr_u = make_uint4(0, 0, 0, 0);
        if (b_g == 0) {
            hdr_g = *reinterpret_cast<const uint4*>(blk_g);
            hdr_u = *reinterpret_cast<const uint4*>(blk_u);
        }
        const uint4 my_qg = *reinterpret_cast<const uint4*>(blk_g + 16 + b_g * 16);
        const uint4 my_qu = *reinterpret_cast<const uint4*>(blk_u + 16 + b_g * 16);

        auto unpack_sb_u8 = [&](uint4 hdr, const uint4& my_q) {
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        unpack_sb_u8(hdr_g, my_qg);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_g[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        // 2) Unpack prefetched W_up [32, 256] from registers into shared s_B
        unpack_sb_u8(hdr_u, my_qu);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_u[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    float g_tot[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_g[i];
    __syncthreads();
    if (wk == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            g_tot[i] = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                       s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_u[i];
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float g = g_tot[i];
                    const float u = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                                    s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    const float silu = g / (1.0f + __expf(-g));
                    out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * u);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_Bg[64][72];
    __shared__ uint8_t s_Bu[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_dsg[64][2], s_dmg[64][2];
    __shared__ float   s_dsu[64][2], s_dmu[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        float dsg = 0, dmg = 0, dsu = 0, dmu = 0;
        dequant_q4k_pair_u4_to_u8_lds(wg_row, k0, b_g, &s_Bg[b_r][b_g * 32], dsg, dmg);
        dequant_q4k_pair_u4_to_u8_lds(wu_row, k0, b_g, &s_Bu[b_r][b_g * 32], dsu, dmu);
        s_dsg[b_r][b_g] = dsg; s_dmg[b_r][b_g] = dmg;
        s_dsu[b_r][b_g] = dsu; s_dmu[b_r][b_g] = dmu;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t bg0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 0]));
            const wmma_iu8x16_t bg1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 16]));
            const wmma_iu8x16_t bu0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 0]));
            const wmma_iu8x16_t bu1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 16]));
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, bg0, ig);
            ig = wmma_iu8_16x16x16(a1, bg1, ig);
            iu = wmma_iu8_16x16x16(a0, bu0, iu);
            iu = wmma_iu8_16x16x16(a1, bu1, iu);
            const float dsg_c = s_dsg[col][g], dmg_c = s_dmg[col][g];
            const float dsu_c = s_dsu[col][g], dmu_c = s_dmu[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc_g[i] += (xs_m * dsg_c) * float(ig[i]) - dmg_c * xsum_m;
                acc_u[i] += (xs_m * dsu_c) * float(iu[i]) - dmu_c * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3; // 0..15
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
        } else {
            float vals[32];
            dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
            store_f32x32_to_bf16_lds(vals, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                } else {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
                }
            }
        }
    }
}


template <uint32_t TYPE, bool SPLIT_K, bool T32 = false>
__global__ __launch_bounds__(64)
void ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[32][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int a_r0 = tid >> 2;
    const int a_k8 = (tid & 3) * 2;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w0_row) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(w1_row) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32]);
                dequant_q4k_pair_u4_to_bf16_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32]);
            } else {
                float v0[32], v1[32];
                dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
                dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
                store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
                store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
            }
        } else {
            float v0[32], v1[32];
            dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
            dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
            store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
            store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
        }
        const int k8 = (k0 >> 3) + a_k8;
        *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])       = x_row[k8];
        *reinterpret_cast<uint4*>(&s_A[a_r0][(a_k8 + 1) * 8]) = x_row[k8 + 1];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B0[warp * 16 + l16][ks * 16]);
            const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B1[warp * 16 + l16][ks * 16]);
            acc0 = wmma_bf16_16x16x16(a, b0, acc0);
            acc1 = wmma_bf16_16x16x16(a, b1, acc1);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if ((reinterpret_cast<uintptr_t>(wg_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wg_row, k0, b_g, s_B_dst);
        } else {
            float vg[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wg_row, (k0 >> 5) + b_g, vg);
            store_f32x32_to_bf16_lds(vg, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_g = wmma_bf16_16x16x16(a, bg, acc_g);
        }
        __syncthreads();

        if ((reinterpret_cast<uintptr_t>(wu_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wu_row, k0, b_g, s_B_dst);
        } else {
            float vu[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wu_row, (k0 >> 5) + b_g, vu);
            store_f32x32_to_bf16_lds(vu, s_B_dst);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_u = wmma_bf16_16x16x16(a, bu, acc_u);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

} // namespace

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B0[64][72];
    __shared__ uint8_t s_B1[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds0[64][2], s_dm0[64][2];
    __shared__ float   s_ds1[64][2], s_dm1[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds0 = 0, dm0 = 0, ds1 = 0, dm1 = 0;
        dequant_q4k_pair_u4_to_u8_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32], ds0, dm0);
        dequant_q4k_pair_u4_to_u8_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32], ds1, dm1);
        s_ds0[b_r][b_g] = ds0; s_dm0[b_r][b_g] = dm0;
        s_ds1[b_r][b_g] = ds1; s_dm1[b_r][b_g] = dm1;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t i0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t i1 = {0, 0, 0, 0, 0, 0, 0, 0};
            i0 = wmma_iu8_16x16x16(a0, b00, i0);
            i0 = wmma_iu8_16x16x16(a1, b01, i0);
            i1 = wmma_iu8_16x16x16(a0, b10, i1);
            i1 = wmma_iu8_16x16x16(a1, b11, i1);
            const float d0 = s_ds0[col][g], m0 = s_dm0[col][g];
            const float d1 = s_ds1[col][g], m1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc0[i] += (xs_m * d0) * float(i0[i]) - m0 * xsum_m;
                acc1[i] += (xs_m * d1) * float(i1[i]) - m1 * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_linear_bf16_bm16_bn64_gfx11_kernel(
    const __nv_bfloat16* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r  = tid >> 1; // 0..63
    const int b_k8 = (tid & 1) * 4; // 0 or 4
    const uint4* w_row = reinterpret_cast<const uint4*>(W_dev + size_t(min(cta_n + b_r, N - 1)) * size_t(K));

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int wk8 = (k0 >> 3) + b_k8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint4*>(&s_B[b_r][(b_k8 + j) * 8]) = w_row[wk8 + j];
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    dim3 grid((N + 63) / 64);
    ggml_linear_bf16_bm16_bn64_gfx11_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE, typename X_T, int BK>
__global__ __launch_bounds__((BK == 128) ? 128 : 64)
void ggml_linear_quant_bm16_bn32_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const X_T* __restrict__ X_in,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = BK + 8;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[32][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r   = (BK == 128) ? (tid >> 2) : (tid >> 1); // 0..31
    const int g_off = (BK == 128) ? (tid & 3)  : (tid & 1);  // 0..3 or 0..1
    const bool b_valid = (cta_n + b_r) < N;
    const uint8_t* w_row = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r   = (BK == 128) ? (tid >> 3) : (tid >> 2); // 0..15
    const int a_k16 = (BK == 128) ? (tid & 7)  : (tid & 3);  // 0..7 or 0..3
    const bool a_valid = a_r < M;
    const X_T* x_row = X_in + size_t(min(a_r, M - 1)) * size_t(K);

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    auto fast_bf16x2 = [](float a, float b) -> uint32_t {
        const uint32_t ua = __float_as_uint(a);
        const uint32_t ub = __float_as_uint(b);
        const uint32_t ba = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
        const uint32_t bb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
        return ba | (bb << 16);
    };

    auto store_b32 = [&](int dst_k, const float vals[32]) {
        uint4* sb4 = reinterpret_cast<uint4*>(&s_B[b_r][dst_k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 out;
            out.x = fast_bf16x2(vals[j * 8 + 0], vals[j * 8 + 1]);
            out.y = fast_bf16x2(vals[j * 8 + 2], vals[j * 8 + 3]);
            out.z = fast_bf16x2(vals[j * 8 + 4], vals[j * 8 + 5]);
            out.w = fast_bf16x2(vals[j * 8 + 6], vals[j * 8 + 7]);
            sb4[j] = out;
        }
    };

    auto load_a16 = [&](int k_base_elem) {
        uint4 a_u4_0 = {0, 0, 0, 0};
        uint4 a_u4_1 = {0, 0, 0, 0};
        if (a_valid) {
            const int base_k8 = (k_base_elem >> 3) + a_k16 * 2;
            if constexpr (sizeof(X_T) == 2) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
                a_u4_0 = x_u4[base_k8 + 0];
                a_u4_1 = x_u4[base_k8 + 1];
            } else {
                const float4* x_f4 = reinterpret_cast<const float4*>(x_row);
                auto cvt = [&](float4 v0, float4 v1) -> uint4 {
                    uint4 u;
                    u.x = fast_bf16x2(v0.x, v0.y);
                    u.y = fast_bf16x2(v0.z, v0.w);
                    u.z = fast_bf16x2(v1.x, v1.y);
                    u.w = fast_bf16x2(v1.z, v1.w);
                    return u;
                };
                a_u4_0 = cvt(x_f4[base_k8 * 2 + 0], x_f4[base_k8 * 2 + 1]);
                a_u4_1 = cvt(x_f4[base_k8 * 2 + 2], x_f4[base_k8 * 2 + 3]);
            }
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k16 * 16 + 0]) = a_u4_0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k16 * 16 + 8]) = a_u4_1;
    };

    const int n_warp = (BK == 128) ? (warp & 1) : warp;
    const int k_warp = (BK == 128) ? (warp >> 1) : 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (b_valid) {
            float vals[32];
            dequant_group32<TYPE>(w_row, (k0 >> 5) + g_off, vals);
            store_b32(g_off * 32, vals);
        }
        load_a16(k0);
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_tile = (k_warp * 4 + ks) * 16;
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][k_tile]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[n_warp * 16 + l16][k_tile]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    if constexpr (BK == 128) {
        float* s_red = reinterpret_cast<float*>(&s_A[0][0]);
        const int n_local = n_warp * 16 + l16;
        if (k_warp == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                s_red[m_idx * 32 + n_local] = acc[i];
            }
        }
        __syncthreads();
        if (k_warp == 0) {
            const int n0 = cta_n + n_local;
            if (n0 < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    if (m_idx < M) {
                        Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i] + s_red[m_idx * 32 + n_local];
                    }
                }
            }
        }
    } else {
        const int n0 = cta_n + warp * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
                }
            }
        }
    }
}

template <uint32_t TYPE>
void launch_linear_quant_bm16_f32in_gfx11_impl(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    dim3 grid((N + 31) / 32);
    if ((K & 127) == 0) {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, float, 128><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_f32, y_f32, M, N, K, rb);
    } else {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, float, 64><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_f32, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_linear_quant_bm16_bf16in_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    dim3 grid((N + 31) / 32);
    if ((K & 127) == 0) {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, __nv_bfloat16, 128><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    } else {
        ggml_linear_quant_bm16_bn32_gfx11_kernel<TYPE, __nv_bfloat16, 64><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red0[4][2][32][8];
    __shared__ float   s_red1[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        auto load_sb_u8 = [&](const uint8_t* w_row) {
            const uint8_t* blk = w_row + size_t(sb) * 144;
            uint4 hdr = make_uint4(0, 0, 0, 0);
            if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        load_sb_u8(w0_row);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc0[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        load_sb_u8(w1_row);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc1[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][wn][lane][i] = acc0[i];
        s_red1[wk][wn][lane][i] = acc1[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float t0 = s_red0[0][wn][lane][i] + s_red0[1][wn][lane][i] +
                                     s_red0[2][wn][lane][i] + s_red0[3][wn][lane][i];
                    const float t1 = s_red1[0][wn][lane][i] + s_red1[1][wn][lane][i] +
                                     s_red1[2][wn][lane][i] + s_red1[3][wn][lane][i];
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t0);
                        atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t1);
                    } else {
                        Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t0;
                        Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t1;
                    }
                }
            }
        }
    }
}

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        if (TYPE == uint32_t(GgmlType::Q4_K) &&
            ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int gx = (N + 63) / 64;
            const int k_chunks = K >> 6;
            const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int gx = (N + 31) / 32;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, true><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, false><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ggml_linear_pair_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W0_dev),
        static_cast<const uint8_t*>(W1_dev),
        x_bf16, y0_f32, y1_f32, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        const int gx = (N + 63) / 64;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        const bool use_w4a8 = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                              ((reinterpret_cast<uintptr_t>(W_dev) & 15u) == 0) &&
                              ((rb & 15u) == 0) &&
                              (std::getenv("NEFON_NO_W4A8") == nullptr);
        if (use_w4a8) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 1024) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        ggml_linear_wmma_bn128_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_linear_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (16 cols of N each -> 32)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_n + b_r, N - 1);
        w_row_ptr = (is_up ? W_up : W_gate) + size_t(gr) * rbytes;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, dst);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M && cta_n + wn * 16 < N) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
            }
        }
        __syncthreads();
    }

    const int n_idx = cta_n + wn * 16 + l16;
    if (n_idx < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const float g = g_acc[i];
                const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n_idx)] = __float2bfloat16(act);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W_gate : W_up;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t g_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = ((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) {
                const float g = g_acc0[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc0[i]);
            }
            if (n1 < N) {
                const float g = g_acc1[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n1)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc1[i]);
            }
        }
    }
}

bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void* W_gate, const void* W_up,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* out_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    if (M < 16 || (K & 63) != 0 || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (M <= 16) {
        if (((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                dim3 grid((N + 31) / 32);
                ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_gate),
                    static_cast<const uint8_t*>(W_up),
                    x_bf16, out_bf16, M, N, K, rb);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            dim3 grid((N + 63) / 64);
            ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate),
                static_cast<const uint8_t*>(W_up),
                x_bf16, out_bf16, M, N, K, rb);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        dim3 grid((N + 63) / 64);
        ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (N >= 1024) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    } else {
        dim3 grid((N + 31) / 32, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool SPLIT_K, int MAX_M = 16>
__device__ __forceinline__ void ggml_linear_q4k_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes, int cta_n)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_ds[32][9];
    __shared__ float   s_dm[32][9];
    __shared__ float   s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1
    const int wk    = warp >> 1; // 0..1
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 2; // 0..31
    const int gp     = tid & 3;  // 0..3
    const int leader = tid & ~3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto prefetch_sb = [&](int sb, uint4& hdr, uint4& q_lo, uint4& q_hi, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        if (gp == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        q_lo  = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        q_hi  = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto unpack_sb = [&](uint4 hdr, uint4 q_lo, uint4 q_hi, uint4 ax0, uint4 ax1, float axs, float axsum) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[b_r][gp * 2 + 0] = d * float(sc0);
        s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
        s_ds[b_r][gp * 2 + 1] = d * float(sc1);
        s_dm[b_r][gp * 2 + 1] = dmin * float(m1);

        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 48]) = u3;

        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 hdr = make_uint4(0, 0, 0, 0), q_lo, q_hi, ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    if (sb_start < sb_end) {
        prefetch_sb(sb_start, hdr, q_lo, q_hi, ax0, ax1, axs, axsum);
        unpack_sb(hdr, q_lo, q_hi, ax0, ax1, axs, axsum);
        __syncthreads();
    }

    const int col = wn * 16 + l16;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        uint4 hdr_n = make_uint4(0, 0, 0, 0), q_lo_n, q_hi_n, ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < sb_end) {
            prefetch_sb(sb + 1, hdr_n, q_lo_n, q_hi_n, ax0_n, ax1_n, axs_n, axsum_n);
        }

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        if (sb + 1 < sb_end) {
            unpack_sb(hdr_n, q_lo_n, q_hi_n, ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    ggml_linear_q4k_bn32_bk256_q8in_impl<SPLIT_K, MAX_M>(
        W_dev, X_i8, X_scale, X_sum, Y_f32, M, N, K, rbytes, int(blockIdx.x) * 32);
}

struct Q4kQuadSpec {
    const uint8_t* w[4];
    float* y[4];
    int n[4];
    int cta_off[5];
};

__global__ __launch_bounds__(128)
void ggml_linear_q4k_quad_bm16_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K, size_t rbytes)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    const int cta_n = (bx - spec.cta_off[p]) * 32;
    ggml_linear_q4k_bn32_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, rbytes, cta_n);
}

template <bool SPLIT_K, bool FUSED_SILU>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    union PairSmem {
        struct {
            int8_t  s_A[16][272];
            uint8_t s_B[32][272];
            float   s_xs[16][9];
            float   s_xsum[16][9];
            float   s_ds[32][9];
            float   s_dm[32][9];
        } k;
        struct {
            float s_red0[2][16][32];
            float s_red1[2][16][32];
        } e;
    };
    __shared__ PairSmem psmem;
    auto& s_A    = psmem.k.s_A;
    auto& s_B    = psmem.k.s_B;
    auto& s_xs   = psmem.k.s_xs;
    auto& s_xsum = psmem.k.s_xsum;
    auto& s_ds   = psmem.k.s_ds;
    auto& s_dm   = psmem.k.s_dm;
    auto& s_red0 = psmem.e.s_red0;
    auto& s_red1 = psmem.e.s_red1;

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1
    const int wk    = warp >> 1; // 0..1
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 2; // 0..31
    const int gp     = tid & 3;  // 0..3
    const int leader = tid & ~3;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto prefetch_w = [&](const uint8_t* w_ptr, int sb, uint4& hdr, uint4& q_lo, uint4& q_hi) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        if (gp == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
    };
    auto unpack_w = [&](uint4 hdr, uint4 q_lo, uint4 q_hi) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[b_r][gp * 2 + 0] = d * float(sc0);
        s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
        s_ds[b_r][gp * 2 + 1] = d * float(sc1);
        s_dm[b_r][gp * 2 + 1] = dmin * float(m1);

        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 48]) = u3;
    };

    const int col = wn * 16 + l16;
    auto run_w_loop = [&](const uint8_t* w_ptr, float (&acc)[8]) {
        uint4 h = make_uint4(0, 0, 0, 0), q_lo, q_hi, ax0, ax1;
        float axs = 0.0f, axsum = 0.0f;
        if (sb_start < sb_end) {
            prefetch_w(w_ptr, sb_start, h, q_lo, q_hi);
            ax0 = *reinterpret_cast<const uint4*>(x_row + sb_start * 256 + a_g * 32 + 0);
            ax1 = *reinterpret_cast<const uint4*>(x_row + sb_start * 256 + a_g * 32 + 16);
            axs = xs_row[sb_start * 8 + a_g];
            axsum = xsum_row[sb_start * 8 + a_g];
            unpack_w(h, q_lo, q_hi);
            *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
            s_xs[a_r][a_g] = axs;
            s_xsum[a_r][a_g] = axsum;
            __syncthreads();
        }
        for (int sb = sb_start; sb < sb_end; ++sb) {
            uint4 h_n = make_uint4(0, 0, 0, 0), q_lo_n, q_hi_n, ax0_n, ax1_n;
            float axs_n = 0.0f, axsum_n = 0.0f;
            if (sb + 1 < sb_end) {
                prefetch_w(w_ptr, sb + 1, h_n, q_lo_n, q_hi_n);
                ax0_n = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 0);
                ax1_n = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 16);
                axs_n = xs_row[(sb + 1) * 8 + a_g];
                axsum_n = xsum_row[(sb + 1) * 8 + a_g];
            }
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
            if (sb + 1 < sb_end) {
                unpack_w(h_n, q_lo_n, q_hi_n);
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0_n;
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1_n;
                s_xs[a_r][a_g] = axs_n;
                s_xsum[a_r][a_g] = axsum_n;
                __syncthreads();
            }
        }
    };
    run_w_loop(w0_ptr, acc0);
    run_w_loop(w1_ptr, acc1);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = acc0[i];
        s_red1[wk][2 * i + hi][col] = acc1[i];
    }
    __syncthreads();

    if constexpr (FUSED_SILU) {
        const int ng_out = N >> 5;
        const int g_out = cta_n >> 5;
        for (int r = warp; r < M; r += 4) {
            const float g = s_red0[0][r][lane] + s_red0[1][r][lane];
            const float u = s_red1[0][r][lane] + s_red1[1][r][lane];
            const float v = (cta_n + lane < N) ? ((g / (1.0f + __expf(-g))) * u) : 0.0f;
            float mx = fabsf(v);
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const int qi = max(-127, min(127, __float2int_rn(v / xs)));
            if (cta_n + lane < N) out_i8[size_t(r) * size_t(N) + size_t(cta_n + lane)] = static_cast<int8_t>(qi);
            float qsum = float(qi);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 16);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if (lane == 0) {
                const size_t sg = size_t(r) * size_t(ng_out) + size_t(g_out);
                out_scale[sg] = xs;
                out_sum[sg] = qsum * xs;
            }
        }
    } else if (wk == 0) {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float v0 = s_red0[0][m_idx][col] + s_red0[1][m_idx][col];
                    const float v1 = s_red1[0][m_idx][col] + s_red1[1][m_idx][col];
                    const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[off], v0);
                        atomicAdd(&Y1_f32[off], v1);
                    } else {
                        Y0_f32[off] = v0;
                        Y1_f32[off] = v1;
                    }
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][136];
    __shared__ uint8_t s_B[64][136];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 1; // 0..63
    const int p      = tid & 1;  // 0..1
    const int leader = tid & ~1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    const int col = warp * 16 + l16;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int gp = p * 2 + sp;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            s_ds[b_r][gp * 2 + 0] = d * float(sc0);
            s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
            s_ds[b_r][gp * 2 + 1] = d * float(sc1);
            s_dm[b_r][gp * 2 + 1] = dmin * float(m1);
        }
        s_xs[a_r][a_g] = xs_row[sb * 8 + a_g];
        s_xsum[a_r][a_g] = xsum_row[sb * 8 + a_g];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int gp = half * 2 + p;
            const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
            const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
            uint4 u0, u1, u2, u3;
            u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
            u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
            u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
            u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 16]) = u1;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 32]) = u2;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 48]) = u3;

            const int a_r2 = tid >> 2; // 0..31 -> first 16 rows x 2 halves of 16 bytes
            const int a_c2 = tid & 3;  // 0..3 (groups of 32 bytes)
            const int a_m  = a_r2 & 15;
            const int a_h  = a_r2 >> 4; // 0..1 (16-byte half)
            *reinterpret_cast<uint4*>(&s_A[a_m][a_c2 * 32 + a_h * 16]) =
                *reinterpret_cast<const uint4*>(X_i8 + size_t(min(a_m, M - 1)) * size_t(K) + size_t(sb * 256 + half * 128 + a_c2 * 32 + a_h * 16));
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g];
                const float dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <bool SPLIT_K, bool FUSED_SILU>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn64_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][136];
    __shared__ uint8_t s_B[64][136];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 1;
    const int p      = tid & 1;
    const int leader = tid & ~1;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto load_hdr = [&](const uint8_t* w_ptr, int sb) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int gp = p * 2 + sp;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            s_ds[b_r][gp * 2 + 0] = d * float(sc0);
            s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
            s_ds[b_r][gp * 2 + 1] = d * float(sc1);
            s_dm[b_r][gp * 2 + 1] = dmin * float(m1);
        }
    };
    auto load_half_b = [&](const uint8_t* w_ptr, int sb, int half) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        const int gp = half * 2 + p;
        const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 48]) = u3;
    };

    const int col = warp * 16 + l16;
    const int a_r2 = tid >> 2;
    const int a_c2 = tid & 3;
    const int a_m  = a_r2 & 15;
    const int a_h  = a_r2 >> 4;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        s_xs[a_r][a_g] = xs_row[sb * 8 + a_g];
        s_xsum[a_r][a_g] = xsum_row[sb * 8 + a_g];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            *reinterpret_cast<uint4*>(&s_A[a_m][a_c2 * 32 + a_h * 16]) =
                *reinterpret_cast<const uint4*>(X_i8 + size_t(min(a_m, M - 1)) * size_t(K) + size_t(sb * 256 + half * 128 + a_c2 * 32 + a_h * 16));
            load_hdr(w0_ptr, sb);
            load_half_b(w0_ptr, sb, half);
            __syncthreads();
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc0[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();

            load_hdr(w1_ptr, sb);
            load_half_b(w1_ptr, sb, half);
            __syncthreads();
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc1[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
        }
    }

    if constexpr (FUSED_SILU) {
        float* s_out = reinterpret_cast<float*>(&s_B[0][0]); // [16][64] = 4 KB <= 8.7 KB
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc0[i];
                s_out[m_idx * 64 + col] = (g / (1.0f + __expf(-g))) * acc1[i];
            }
        }
        __syncthreads();
        const int ng_out = N >> 5;
        const int g_base = cta_n >> 5;
        for (int r = warp; r < M; r += 4) {
            #pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int n_off = cta_n + c2 * 32 + lane;
                const float v = (n_off < N) ? s_out[r * 64 + c2 * 32 + lane] : 0.0f;
                float mx = fabsf(v);
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(v / xs)));
                if (n_off < N) out_i8[size_t(r) * size_t(N) + size_t(n_off)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 16);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
                if (lane == 0 && (cta_n + c2 * 32) < N) {
                    const size_t sg = size_t(r) * size_t(ng_out) + size_t(g_base + c2);
                    out_scale[sg] = xs;
                    out_sum[sg] = qsum * xs;
                }
            }
        }
    } else {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[off], acc0[i]);
                        atomicAdd(&Y1_f32[off], acc1[i]);
                    } else {
                        Y0_f32[off] = acc0[i];
                        Y1_f32[off] = acc1[i];
                    }
                }
            }
        }
    }
}

#if defined(NEFON_HIP_WMMA_GFX11)
using half2_t = _Float16 __attribute__((ext_vector_type(2)));

__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_fdot2_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ _Float16 s_A[16][256];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0   = int(blockIdx.x) * 4 + warp;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int off_lo = gp * 64 + k4 * 4;
    const int off_hi = off_lo + 32;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    const uint8_t* w_row_ptr = W_dev + size_t(min(n0, N - 1)) * rbytes;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        {
            const float xs = xs_row[sb * 8 + a_g];
            const int8_t* xp = x_row + sb * 256 + a_g * 32;
            const int4 v0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 v1 = *reinterpret_cast<const int4*>(xp + 16);
            auto store16 = [&](int4 v, int base) {
                const int32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t w = words[j];
                    s_A[a_r][base + j * 4 + 0] = _Float16(float(int8_t(w & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 1] = _Float16(float(int8_t((w >> 8) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 2] = _Float16(float(int8_t((w >> 16) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 3] = _Float16(float(int8_t((w >> 24) & 0xFF)) * xs);
                }
            };
            store16(v0, a_g * 32 + 0);
            store16(v1, a_g * 32 + 16);
        }
        __syncthreads();

        if (n0 < N) {
            const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
            uint4 hdr = make_uint4(0, 0, 0, 0);
            if (lane == 0) hdr = *reinterpret_cast<const uint4*>(blk);
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            const float ds0 = d * float(sc0), dm0 = dmin * float(m0);
            const float ds1 = d * float(sc1), dm1 = dmin * float(m1);

            const uint32_t q = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
            const half2_t w_lo0 = { _Float16(ds0 * float(q & 15u) - dm0), _Float16(ds0 * float((q >> 8) & 15u) - dm0) };
            const half2_t w_lo1 = { _Float16(ds0 * float((q >> 16) & 15u) - dm0), _Float16(ds0 * float((q >> 24) & 15u) - dm0) };
            const half2_t w_hi0 = { _Float16(ds1 * float((q >> 4) & 15u) - dm1), _Float16(ds1 * float((q >> 12) & 15u) - dm1) };
            const half2_t w_hi1 = { _Float16(ds1 * float((q >> 20) & 15u) - dm1), _Float16(ds1 * float((q >> 28) & 15u) - dm1) };

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < M) {
                    const half2_t a0 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 0]);
                    const half2_t a1 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 2]);
                    const half2_t a2 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 0]);
                    const half2_t a3 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 2]);
                    acc[m] = __builtin_amdgcn_fdot2(w_lo0, a0, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_lo1, a1, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_hi0, a2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_hi1, a3, acc[m], false);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < N) {
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) Y_f32[size_t(m) * size_t(N) + size_t(n0)] = v;
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_fdot2_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ _Float16 s_A[16][256];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0   = int(blockIdx.x) * 4 + warp;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int off_lo = gp * 64 + k4 * 4;
    const int off_hi = off_lo + 32;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    const int n_clamped = min(n0, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_clamped) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_clamped) * rbytes;

    float acc0[16], acc1[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        {
            const float xs = xs_row[sb * 8 + a_g];
            const int8_t* xp = x_row + sb * 256 + a_g * 32;
            const int4 v0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 v1 = *reinterpret_cast<const int4*>(xp + 16);
            auto store16 = [&](int4 v, int base) {
                const int32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t w = words[j];
                    s_A[a_r][base + j * 4 + 0] = _Float16(float(int8_t(w & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 1] = _Float16(float(int8_t((w >> 8) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 2] = _Float16(float(int8_t((w >> 16) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 3] = _Float16(float(int8_t((w >> 24) & 0xFF)) * xs);
                }
            };
            store16(v0, a_g * 32 + 0);
            store16(v1, a_g * 32 + 16);
        }
        __syncthreads();

        if (n0 < N) {
            auto run_w = [&](const uint8_t* w_ptr, float* acc) {
                const uint8_t* blk = w_ptr + size_t(sb) * 144;
                uint4 hdr = make_uint4(0, 0, 0, 0);
                if (lane == 0) hdr = *reinterpret_cast<const uint4*>(blk);
                hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
                hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
                hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
                hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);
                const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
                uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
                get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
                const float ds0 = d * float(sc0), dm0 = dmin * float(m0);
                const float ds1 = d * float(sc1), dm1 = dmin * float(m1);

                const uint32_t q = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
                const half2_t w_lo0 = { _Float16(ds0 * float(q & 15u) - dm0), _Float16(ds0 * float((q >> 8) & 15u) - dm0) };
                const half2_t w_lo1 = { _Float16(ds0 * float((q >> 16) & 15u) - dm0), _Float16(ds0 * float((q >> 24) & 15u) - dm0) };
                const half2_t w_hi0 = { _Float16(ds1 * float((q >> 4) & 15u) - dm1), _Float16(ds1 * float((q >> 12) & 15u) - dm1) };
                const half2_t w_hi1 = { _Float16(ds1 * float((q >> 20) & 15u) - dm1), _Float16(ds1 * float((q >> 28) & 15u) - dm1) };

                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m < M) {
                        const half2_t a0 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 0]);
                        const half2_t a1 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 2]);
                        const half2_t a2 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 0]);
                        const half2_t a3 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 2]);
                        acc[m] = __builtin_amdgcn_fdot2(w_lo0, a0, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_lo1, a1, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_hi0, a2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_hi1, a3, acc[m], false);
                    }
                }
            };
            run_w(w0_ptr, acc0);
            run_w(w1_ptr, acc1);
        }
        __syncthreads();
    }

    if (n0 < N) {
        for (int m = 0; m < M; ++m) {
            float v0 = acc0[m], v1 = acc1[m];
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);  v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);  v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            if (lane == 0) {
                const size_t off = size_t(m) * size_t(N) + size_t(n0);
                Y0_f32[off] = v0;
                Y1_f32[off] = v1;
            }
        }
    }
}
#endif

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

static inline int ggml_wmma_group_m() {
    return ::hf::nefon_gpu_profile().wmma_group_m;
}

static inline bool ggml_is_small_uma_igpu() {
    return ::hf::nefon_gpu_profile().is_small_uma;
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

static inline void launch_bf16_tile_to_f32_strided_vec4(
    const __nv_bfloat16* y_bf16_scratch, float* y_f32,
    int M, int N, int n0, int tn, cudaStream_t stream)
{
    const size_t tot4 = size_t(M) * size_t(tn >> 2);
    bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_bf16_scratch),
        reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static inline void launch_bf16_gate_up_silu_strided_vec4(
    const __nv_bfloat16* gate_tile_bf16, const __nv_bfloat16* up_tile_bf16,
    __nv_bfloat16* y_bf16_out,
    int M, int N, int n0, int tn, cudaStream_t stream)
{
    const size_t tot4 = size_t(M) * size_t(tn >> 2);
    bf16_gate_up_silu_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_tile_bf16),
        reinterpret_cast<const uint2*>(up_tile_bf16),
        reinterpret_cast<uint2*>(y_bf16_out), M, N >> 2, n0 >> 2, tn >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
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

// ============================================================================
// Dedicated M == 1 Zero-Barrier-Loop SOA32 + LDS-LUT sudot4 Streaming GEMVs
// 256 threads/CTA: warp g = 0..7 (group of 32 K), lane r = 0..31 (32 rows).
// - 100% coalesced 128B/256B wave32 NT weight loads directly to registers!
// - 100% warp-uniform scalar broadcast loads for X_i8 and X_scale!
// - ZERO __syncthreads() inside the K-loop!
// ============================================================================
template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_gemv_iq_t32_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int N, int K)
{
    constexpr bool DUAL = iq_t32_has_dual<TYPE>();
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB = iq_t32_sb_bytes<TYPE>();
    constexpr size_t TILE_BYTES = 32 * SB;

    __shared__ union {
        IqLdsLut<TYPE> lut;
        float red[8][32];
    } smem;

    const int bx  = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int g   = tid >> 5;  // 0..7
    const int r   = tid & 31;  // 0..31
    const int n_sb = K >> 8;

    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    smem.lut.load(tid);
    __syncthreads();

    const int n_tiles = N >> 5;
    float acc = 0.0f;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile = W_t32 + iq_t32_tile_index(bx, sb, n_tiles, n_sb) * TILE_BYTES;
        uint32_t q_u32[8];
        float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
        dequant_iq_t32_soa_group32<TYPE, true>(tile, r, g, &smem.lut, reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);

        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 0));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 16));
        const float xs = __ldg(X_scale + sb * 8 + g);

        int i0 = 0, i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);

        if constexpr (HAS_MIN) {
            acc += xs * (db0 * float(i0) - dm0 * float(sum16_i8_u4(x0)) +
                         db1 * float(i1) - dm1 * float(sum16_i8_u4(x1)));
        } else if constexpr (DUAL) {
            acc += xs * (db0 * float(i0) + db1 * float(i1));
        } else {
            acc += (xs * db0) * float(i0 + i1);
        }
    }

    __syncthreads();
    smem.red[g][r] = acc;
    __syncthreads();
    if (tid < 32) {
        const int n0 = bx * 32 + tid;
        if (n0 < N) {
            const float sum = smem.red[0][tid] + smem.red[1][tid] + smem.red[2][tid] + smem.red[3][tid] +
                              smem.red[4][tid] + smem.red[5][tid] + smem.red[6][tid] + smem.red[7][tid];
            if constexpr (SPLIT_K) atomicAdd(&Y_f32[n0], sum);
            else Y_f32[n0] = sum;
        }
    }
}

template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_gemv_iq_t32_quad_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int N0, int N1, int N2, int N3, int K)
{
    constexpr bool DUAL = iq_t32_has_dual<TYPE>();
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB = iq_t32_sb_bytes<TYPE>();
    constexpr size_t TILE_BYTES = 32 * SB;

    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        W_dev = W3; Y_f32 = Y3; N = N3;
    }

    __shared__ union {
        IqLdsLut<TYPE> lut;
        float red[8][32];
    } smem;

    const int tid = int(threadIdx.x);
    const int g   = tid >> 5;
    const int r   = tid & 31;
    const int n_sb = K >> 8;

    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    smem.lut.load(tid);
    __syncthreads();

    const int n_tiles = N >> 5;
    float acc = 0.0f;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile = W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * TILE_BYTES;
        uint32_t q_u32[8];
        float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
        dequant_iq_t32_soa_group32<TYPE, true>(tile, r, g, &smem.lut, reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);

        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 0));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 16));
        const float xs = __ldg(X_scale + sb * 8 + g);

        int i0 = 0, i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);

        if constexpr (HAS_MIN) {
            acc += xs * (db0 * float(i0) - dm0 * float(sum16_i8_u4(x0)) +
                         db1 * float(i1) - dm1 * float(sum16_i8_u4(x1)));
        } else if constexpr (DUAL) {
            acc += xs * (db0 * float(i0) + db1 * float(i1));
        } else {
            acc += (xs * db0) * float(i0 + i1);
        }
    }

    __syncthreads();
    smem.red[g][r] = acc;
    __syncthreads();
    if (tid < 32) {
        const int n0 = gx * 32 + tid;
        if (n0 < N) {
            const float sum = smem.red[0][tid] + smem.red[1][tid] + smem.red[2][tid] + smem.red[3][tid] +
                              smem.red[4][tid] + smem.red[5][tid] + smem.red[6][tid] + smem.red[7][tid];
            if constexpr (SPLIT_K) atomicAdd(&Y_f32[n0], sum);
            else Y_f32[n0] = sum;
        }
    }
}

template <uint32_t TG, uint32_t TU>
__global__ __launch_bounds__(256)
void ggml_gemv_iq_t32_gate_up_silu_q8in_gfx11_kernel(
    const uint8_t* __restrict__ Wg_t32,
    const uint8_t* __restrict__ Wu_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int N, int K)
{
    constexpr bool DUAL_G = iq_t32_has_dual<TG>();
    constexpr bool DUAL_U = iq_t32_has_dual<TU>();
    constexpr bool MIN_G  = (TG == uint32_t(GgmlType::Q2_K));
    constexpr bool MIN_U  = (TU == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_G = iq_t32_sb_bytes<TG>();
    constexpr size_t SB_U = iq_t32_sb_bytes<TU>();
    constexpr size_t TILE_G = 32 * SB_G;
    constexpr size_t TILE_U = 32 * SB_U;

    __shared__ union {
        struct {
            IqLdsLut<TG> lut_g;
            IqLdsLut<(TG == TU) ? uint32_t(GgmlType::Q3_K) : TU> lut_u;
        } l;
        float red[2][8][32];
    } smem;

    const int bx  = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int g   = tid >> 5;
    const int r   = tid & 31;
    const int n_sb = K >> 8;

    smem.l.lut_g.load(tid);
    if constexpr (TG != TU) smem.l.lut_u.load(tid);
    __syncthreads();

    const int n_tiles = N >> 5;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const size_t tidx = iq_t32_tile_index(bx, sb, n_tiles, n_sb);
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 0));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 16));
        const float xs = __ldg(X_scale + sb * 8 + g);
        const float sx0 = (MIN_G || MIN_U) ? float(sum16_i8_u4(x0)) : 0.0f;
        const float sx1 = (MIN_G || MIN_U) ? float(sum16_i8_u4(x1)) : 0.0f;

        uint32_t q_u32[8];
        float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
        dequant_iq_t32_soa_group32<TG, true>(Wg_t32 + tidx * TILE_G, r, g, &smem.l.lut_g,
                                             reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        int i0 = 0, i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);
        if constexpr (MIN_G) acc_g += xs * (db0 * float(i0) - dm0 * sx0 + db1 * float(i1) - dm1 * sx1);
        else if constexpr (DUAL_G) acc_g += xs * (db0 * float(i0) + db1 * float(i1));
        else acc_g += (xs * db0) * float(i0 + i1);

        db0 = db1 = dm0 = dm1 = 0.f;
        if constexpr (TG == TU) {
            dequant_iq_t32_soa_group32<TU, true>(Wu_t32 + tidx * TILE_U, r, g, &smem.l.lut_g,
                                                 reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        } else {
            dequant_iq_t32_soa_group32<TU, true>(Wu_t32 + tidx * TILE_U, r, g, &smem.l.lut_u,
                                                 reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        }
        i0 = 0; i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);
        if constexpr (MIN_U) acc_u += xs * (db0 * float(i0) - dm0 * sx0 + db1 * float(i1) - dm1 * sx1);
        else if constexpr (DUAL_U) acc_u += xs * (db0 * float(i0) + db1 * float(i1));
        else acc_u += (xs * db0) * float(i0 + i1);
    }

    __syncthreads();
    smem.red[0][g][r] = acc_g;
    smem.red[1][g][r] = acc_u;
    __syncthreads();
    if (tid < 32) {
        const float g0 = smem.red[0][0][tid] + smem.red[0][1][tid] + smem.red[0][2][tid] + smem.red[0][3][tid] +
                         smem.red[0][4][tid] + smem.red[0][5][tid] + smem.red[0][6][tid] + smem.red[0][7][tid];
        const float u0 = smem.red[1][0][tid] + smem.red[1][1][tid] + smem.red[1][2][tid] + smem.red[1][3][tid] +
                         smem.red[1][4][tid] + smem.red[1][5][tid] + smem.red[1][6][tid] + smem.red[1][7][tid];
        const float v = (g0 / (1.0f + __expf(-g0))) * u0;
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        Y_i8[bx * 32 + tid] = static_cast<int8_t>(__float2int_rn(v * inv_s));
        if (tid == 0) Y_scale[bx] = scale;
    }
}

__global__ __launch_bounds__(256)
void ggml_gemv_iq_t32_mixed_quad_q8in_gfx11_kernel(
    uint32_t t0, const uint8_t* __restrict__ W0,
    uint32_t t1, const uint8_t* __restrict__ W1,
    uint32_t t2, const uint8_t* __restrict__ W2,
    uint32_t t3, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int N0, int N1, int N2, int N3, int K)
{
    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    uint32_t my_type;
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        my_type = t0; W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        my_type = t1; W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        my_type = t2; W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        my_type = t3; W_dev = W3; Y_f32 = Y3; N = N3;
    }
    __shared__ float red[8][32];
    const int tid = int(threadIdx.x);
    const int g   = tid >> 5;
    const int r   = tid & 31;

    const bool has_dual =
        (my_type == uint32_t(GgmlType::IQ2_XS)) || (my_type == uint32_t(GgmlType::IQ2_S)) ||
        (my_type == uint32_t(GgmlType::Q3_K))   || (my_type == uint32_t(GgmlType::IQ1_M)) ||
        (my_type == uint32_t(GgmlType::Q2_K));
    const bool has_min = (my_type == uint32_t(GgmlType::Q2_K));
    const size_t tile_bytes = 32 * iq_t32_sb_bytes_rt(my_type);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    float acc = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        uint32_t q_u32[8];
        float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
        dequant_iq_t32_soa_rt(my_type, W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * tile_bytes, r, g,
                              reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);

        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 0));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 16));
        const float xs = __ldg(X_scale + sb * 8 + g);

        int i0 = 0, i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);

        if (has_min) {
            acc += xs * (db0 * float(i0) - dm0 * float(sum16_i8_u4(x0)) +
                         db1 * float(i1) - dm1 * float(sum16_i8_u4(x1)));
        } else if (has_dual) {
            acc += xs * (db0 * float(i0) + db1 * float(i1));
        } else {
            acc += (xs * db0) * float(i0 + i1);
        }
    }

    red[g][r] = acc;
    __syncthreads();
    if (tid < 32) {
        const int n0 = gx * 32 + tid;
        if (n0 < N) {
            Y_f32[n0] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid] +
                        red[4][tid] + red[5][tid] + red[6][tid] + red[7][tid];
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_gemv_iq_t32_gate_up_silu_rt_q8in_gfx11_kernel(
    uint32_t type_g, const uint8_t* __restrict__ Wg_t32,
    uint32_t type_u, const uint8_t* __restrict__ Wu_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int N, int K)
{
    __shared__ float red[2][8][32];
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int g   = tid >> 5;
    const int r   = tid & 31;
    const int n_sb = K >> 8;

    const bool dual_g =
        (type_g == uint32_t(GgmlType::IQ2_XS)) || (type_g == uint32_t(GgmlType::IQ2_S)) ||
        (type_g == uint32_t(GgmlType::Q3_K))   || (type_g == uint32_t(GgmlType::IQ1_M)) ||
        (type_g == uint32_t(GgmlType::Q2_K));
    const bool dual_u =
        (type_u == uint32_t(GgmlType::IQ2_XS)) || (type_u == uint32_t(GgmlType::IQ2_S)) ||
        (type_u == uint32_t(GgmlType::Q3_K))   || (type_u == uint32_t(GgmlType::IQ1_M)) ||
        (type_u == uint32_t(GgmlType::Q2_K));
    const bool min_g = (type_g == uint32_t(GgmlType::Q2_K));
    const bool min_u = (type_u == uint32_t(GgmlType::Q2_K));

    const size_t tile_g = 32 * iq_t32_sb_bytes_rt(type_g);
    const size_t tile_u = 32 * iq_t32_sb_bytes_rt(type_u);
    const int n_tiles = N >> 5;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const size_t tidx = iq_t32_tile_index(bx, sb, n_tiles, n_sb);
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 0));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X_i8 + sb * 256 + g * 32 + 16));
        const float xs = __ldg(X_scale + sb * 8 + g);
        const float sx0 = (min_g || min_u) ? float(sum16_i8_u4(x0)) : 0.0f;
        const float sx1 = (min_g || min_u) ? float(sum16_i8_u4(x1)) : 0.0f;

        uint32_t q_u32[8];
        float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
        dequant_iq_t32_soa_rt(type_g, Wg_t32 + tidx * tile_g, r, g,
                              reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        int i0 = 0, i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);
        if (min_g) acc_g += xs * (db0 * float(i0) - dm0 * sx0 + db1 * float(i1) - dm1 * sx1);
        else if (dual_g) acc_g += xs * (db0 * float(i0) + db1 * float(i1));
        else acc_g += (xs * db0) * float(i0 + i1);

        db0 = db1 = dm0 = dm1 = 0.f;
        dequant_iq_t32_soa_rt(type_u, Wu_t32 + tidx * tile_u, r, g,
                              reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        i0 = 0; i1 = 0;
        i0 = gfx11_sdot4_ss(int(x0.x), int(q_u32[0]), i0);
        i0 = gfx11_sdot4_ss(int(x0.y), int(q_u32[1]), i0);
        i0 = gfx11_sdot4_ss(int(x0.z), int(q_u32[2]), i0);
        i0 = gfx11_sdot4_ss(int(x0.w), int(q_u32[3]), i0);
        i1 = gfx11_sdot4_ss(int(x1.x), int(q_u32[4]), i1);
        i1 = gfx11_sdot4_ss(int(x1.y), int(q_u32[5]), i1);
        i1 = gfx11_sdot4_ss(int(x1.z), int(q_u32[6]), i1);
        i1 = gfx11_sdot4_ss(int(x1.w), int(q_u32[7]), i1);
        if (min_u) acc_u += xs * (db0 * float(i0) - dm0 * sx0 + db1 * float(i1) - dm1 * sx1);
        else if (dual_u) acc_u += xs * (db0 * float(i0) + db1 * float(i1));
        else acc_u += (xs * db0) * float(i0 + i1);
    }

    red[0][g][r] = acc_g;
    red[1][g][r] = acc_u;
    __syncthreads();
    if (tid < 32) {
        const float g0 = red[0][0][tid] + red[0][1][tid] + red[0][2][tid] + red[0][3][tid] +
                         red[0][4][tid] + red[0][5][tid] + red[0][6][tid] + red[0][7][tid];
        const float u0 = red[1][0][tid] + red[1][1][tid] + red[1][2][tid] + red[1][3][tid] +
                         red[1][4][tid] + red[1][5][tid] + red[1][6][tid] + red[1][7][tid];
        const float v = (g0 / (1.0f + __expf(-g0))) * u0;
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        Y_i8[bx * 32 + tid] = static_cast<int8_t>(__float2int_rn(v * inv_s));
        if (tid == 0) Y_scale[bx] = scale;
    }
}

// ============================================================================
// Software-Pipelined Register-Prefetched SOA32 Half-SB (4 groups = 128 K-elems)
// Mirrors Q4K_U16's zero-s_B, zero-shuffle, 1-barrier-per-SB architecture!
// ============================================================================
// ============================================================================
// High-Occupancy Coalesced Wave32 + LDS-LUT IQ_T32 M<=16 Kernels:
// - 64T linear/quad/mixed_quad: b_r=lane, p=warp -> 100% coalesced wave32 NT loads,
//   zero duplicate dequant work, 16B-aligned bank-conflict-free 144B LDS stride,
//   ~44 VGPRs (5-6 CTAs/CU = 10-12 waves/SIMD) + per-CTA IqLdsLutSmall!
// - 128T parallel wg=0/1 gate_up_silu (+ runtime-typed): warps 0..1 = Gate,
//   warps 2..3 = Up, shared s_A, parallel s_B[2], zero duplicate dequant,
//   100% coalesced wave32 loads, fuses all 52 heterogeneous (TG, TU) layers!
// ============================================================================
template <uint32_t TYPE, bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(64)
void ggml_iq_t32_linear_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    constexpr bool DUAL = iq_t32_has_dual<TYPE>();
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool USE_LUT = iq_has_small_lut<TYPE>();
    constexpr int ACC_N = MAX_M / 2;
    constexpr size_t SB = iq_t32_sb_bytes<TYPE>();
    constexpr size_t TILE_BYTES = 32 * SB;

    alignas(16) __shared__ int8_t s_A[MAX_M][144];
    alignas(16) __shared__ int8_t s_B[32][144];
    __shared__ float s_xs[MAX_M][8];
    __shared__ float s_ds0[32][4];
    __shared__ float s_ds1[DUAL ? 32 : 1][4];
    __shared__ float s_dm0[HAS_MIN ? 32 : 1][4];
    __shared__ float s_dm1[HAS_MIN ? 32 : 1][4];
    __shared__ float s_asum[HAS_MIN ? MAX_M : 1][8];
    __shared__ IqLdsLutSmall<TYPE> s_lut;

    const int bx   = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..1
    const int lane = tid & 31;   // 0..31
    const int l16  = lane & 15;
    const int a_l  = (MAX_M == 8) ? (l16 & 7) : l16;
    const int hi   = lane >> 4;
    const int col  = warp * 16 + l16;

    // Coalesced SOA32 mapping: all 32 lanes of each warp read r=0..31 contiguously!
    const int b_r  = lane;
    const int p    = warp;

    const int a_r  = (MAX_M == 8) ? (tid >> 3) : (tid >> 2);
    const int a_c  = (MAX_M == 8) ? (tid & 7)  : (tid & 3);
    const int m_cl = min(a_r, M - 1);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int8_t* x_row = X_i8 + size_t(m_cl) * size_t(K);
    const float* xs_row = X_scale + size_t(m_cl) * size_t(K >> 5);

    if constexpr (USE_LUT) {
        s_lut.load64(tid);
        __syncthreads();
    }

    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    float acc[ACC_N];
    #pragma unroll
    for (int i = 0; i < ACC_N; ++i) acc[i] = 0.f;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile_sb = W_t32 + iq_t32_tile_index(bx, sb, n_tiles, n_sb) * TILE_BYTES;
        if constexpr (MAX_M == 8) {
            s_xs[a_r][a_c] = xs_row[sb * 8 + a_c];
        } else {
            s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
            s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];
        }

        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int sg_w = p * 2 + sp;
                const int g = half * 4 + sg_w;
                uint4 q_tmp[2];
                float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                dequant_iq_t32_soa_group32<TYPE, USE_LUT>(
                    tile_sb, b_r, g, &s_lut, reinterpret_cast<int8_t*>(q_tmp), db0, db1, dm0, dm1);
                *reinterpret_cast<uint4*>(&s_B[b_r][sg_w * 32 + 0])  = q_tmp[0];
                *reinterpret_cast<uint4*>(&s_B[b_r][sg_w * 32 + 16]) = q_tmp[1];
                s_ds0[b_r][sg_w] = db0;
                if constexpr (DUAL) s_ds1[b_r][sg_w] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][sg_w] = dm0;
                    s_dm1[b_r][sg_w] = dm1;
                }
            }
            const int8_t* xr = x_row + size_t(sb * 256 + half * 128);
            if constexpr (MAX_M == 8) {
                const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
                *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16]) = ax0;
                if constexpr (HAS_MIN) {
                    s_asum[a_r][a_c] = s_xs[a_r][half * 4 + (a_c >> 1)] * float(sum16_i8_u4(ax0));
                }
            } else {
                const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
                const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
                *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
                *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
                if constexpr (HAS_MIN) {
                    s_asum[a_r][a_c]     = s_xs[a_r][half * 4 + (a_c >> 1)]     * float(sum16_i8_u4(ax0));
                    s_asum[a_r][a_c + 4] = s_xs[a_r][half * 4 + 2 + (a_c >> 1)] * float(sum16_i8_u4(ax1));
                }
            }
            iq_lds_barrier();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_l][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_l][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if constexpr (DUAL) {
                    wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][sg];
                    const float ds1 = s_ds1[col][sg];
                    if constexpr (HAS_MIN) {
                        const float dm0 = s_dm0[col][sg];
                        const float dm1 = s_dm1[col][sg];
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            const float xs = s_xs[m_idx][g];
                            acc[i] += fmaf(xs, fmaf(ds0, float(iacc0[i]), ds1 * float(iacc1[i])),
                                           -fmaf(dm0, s_asum[m_idx][sg * 2 + 0], dm1 * s_asum[m_idx][sg * 2 + 1]));
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][sg];
                    #pragma unroll
                    for (int i = 0; i < ACC_N; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            iq_lds_barrier();
        }
    }

    const int n0 = bx * 32 + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <uint32_t TYPE, bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(64)
void ggml_iq_t32_quad_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K)
{
    constexpr bool DUAL = iq_t32_has_dual<TYPE>();
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool USE_LUT = iq_has_small_lut<TYPE>();
    constexpr int ACC_N = MAX_M / 2;
    constexpr size_t SB = iq_t32_sb_bytes<TYPE>();
    constexpr size_t TILE_BYTES = 32 * SB;

    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        W_dev = W3; Y_f32 = Y3; N = N3;
    }

    alignas(16) __shared__ int8_t s_A[MAX_M][144];
    alignas(16) __shared__ int8_t s_B[32][144];
    __shared__ float s_xs[MAX_M][8];
    __shared__ float s_ds0[32][4];
    __shared__ float s_ds1[DUAL ? 32 : 1][4];
    __shared__ float s_dm0[HAS_MIN ? 32 : 1][4];
    __shared__ float s_dm1[HAS_MIN ? 32 : 1][4];
    __shared__ float s_asum[HAS_MIN ? MAX_M : 1][8];
    __shared__ IqLdsLutSmall<TYPE> s_lut;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int a_l  = (MAX_M == 8) ? (l16 & 7) : l16;
    const int hi   = lane >> 4;
    const int col  = warp * 16 + l16;
    const int b_r  = lane;
    const int p    = warp;

    const int a_r  = (MAX_M == 8) ? (tid >> 3) : (tid >> 2);
    const int a_c  = (MAX_M == 8) ? (tid & 7)  : (tid & 3);
    const int m_cl = min(a_r, M - 1);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int8_t* x_row = X_i8 + size_t(m_cl) * size_t(K);
    const float* xs_row = X_scale + size_t(m_cl) * size_t(K >> 5);

    if constexpr (USE_LUT) {
        s_lut.load64(tid);
        __syncthreads();
    }

    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    float acc[ACC_N];
    #pragma unroll
    for (int i = 0; i < ACC_N; ++i) acc[i] = 0.f;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile_sb = W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * TILE_BYTES;
        if constexpr (MAX_M == 8) {
            s_xs[a_r][a_c] = xs_row[sb * 8 + a_c];
        } else {
            s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
            s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];
        }

        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int sg_w = p * 2 + sp;
                const int g = half * 4 + sg_w;
                uint4 q_tmp[2];
                float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                dequant_iq_t32_soa_group32<TYPE, USE_LUT>(
                    tile_sb, b_r, g, &s_lut, reinterpret_cast<int8_t*>(q_tmp), db0, db1, dm0, dm1);
                *reinterpret_cast<uint4*>(&s_B[b_r][sg_w * 32 + 0])  = q_tmp[0];
                *reinterpret_cast<uint4*>(&s_B[b_r][sg_w * 32 + 16]) = q_tmp[1];
                s_ds0[b_r][sg_w] = db0;
                if constexpr (DUAL) s_ds1[b_r][sg_w] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][sg_w] = dm0;
                    s_dm1[b_r][sg_w] = dm1;
                }
            }
            const int8_t* xr = x_row + size_t(sb * 256 + half * 128);
            if constexpr (MAX_M == 8) {
                const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
                *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16]) = ax0;
                if constexpr (HAS_MIN) {
                    s_asum[a_r][a_c] = s_xs[a_r][half * 4 + (a_c >> 1)] * float(sum16_i8_u4(ax0));
                }
            } else {
                const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
                const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
                *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
                *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
                if constexpr (HAS_MIN) {
                    s_asum[a_r][a_c]     = s_xs[a_r][half * 4 + (a_c >> 1)]     * float(sum16_i8_u4(ax0));
                    s_asum[a_r][a_c + 4] = s_xs[a_r][half * 4 + 2 + (a_c >> 1)] * float(sum16_i8_u4(ax1));
                }
            }
            iq_lds_barrier();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_l][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_l][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if constexpr (DUAL) {
                    wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][sg];
                    const float ds1 = s_ds1[col][sg];
                    if constexpr (HAS_MIN) {
                        const float dm0 = s_dm0[col][sg];
                        const float dm1 = s_dm1[col][sg];
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            const float xs = s_xs[m_idx][g];
                            acc[i] += fmaf(xs, fmaf(ds0, float(iacc0[i]), ds1 * float(iacc1[i])),
                                           -fmaf(dm0, s_asum[m_idx][sg * 2 + 0], dm1 * s_asum[m_idx][sg * 2 + 1]));
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][sg];
                    #pragma unroll
                    for (int i = 0; i < ACC_N; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            iq_lds_barrier();
        }
    }

    const int n0 = gx * 32 + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(64)
void ggml_iq_t32_mixed_quad_bn32_w8_q8in_gfx11_kernel(
    uint32_t t0, const uint8_t* __restrict__ W0,
    uint32_t t1, const uint8_t* __restrict__ W1,
    uint32_t t2, const uint8_t* __restrict__ W2,
    uint32_t t3, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K)
{
    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    uint32_t my_type;
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        my_type = t0; W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        my_type = t1; W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        my_type = t2; W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        my_type = t3; W_dev = W3; Y_f32 = Y3; N = N3;
    }

    const bool has_dual =
        (my_type == uint32_t(GgmlType::IQ2_XS)) || (my_type == uint32_t(GgmlType::IQ2_S)) ||
        (my_type == uint32_t(GgmlType::Q3_K))   || (my_type == uint32_t(GgmlType::IQ1_M)) ||
        (my_type == uint32_t(GgmlType::Q2_K));
    const bool has_min = (my_type == uint32_t(GgmlType::Q2_K));

    alignas(16) __shared__ int8_t s_A[16][144];
    alignas(16) __shared__ int8_t s_B[32][144];
    __shared__ float s_xs[16][8];
    __shared__ float s_ds0[32][8];
    __shared__ float s_ds1[32][8];
    __shared__ float s_dm0[32][8];
    __shared__ float s_dm1[32][8];
    __shared__ float s_asum[16][8];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int col  = warp * 16 + l16;
    const int b_r  = lane;
    const int p    = warp;

    const int a_r  = tid >> 2;
    const int a_c  = tid & 3;
    const int m_cl = min(a_r, M - 1);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int8_t* x_row = X_i8 + size_t(m_cl) * size_t(K);
    const float* xs_row = X_scale + size_t(m_cl) * size_t(K >> 5);
    const size_t tile_bytes = 32 * iq_t32_sb_bytes_rt(my_type);

    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile_sb = W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * tile_bytes;
        s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
        s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                dequant_iq_t32_soa_rt(my_type, tile_sb, b_r, g, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                s_ds0[b_r][g] = db0;
                if (has_dual) s_ds1[b_r][g] = db1;
                if (has_min) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            const int8_t* xr = x_row + size_t(sb * 256 + half * 128);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
            if (has_min) {
                s_asum[a_r][a_c]     = float(sum16_i8_u4(ax0));
                s_asum[a_r][a_c + 4] = float(sum16_i8_u4(ax1));
            }
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if (has_dual) {
                    wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][g];
                    const float ds1 = s_ds1[col][g];
                    if (has_min) {
                        const float dm0 = s_dm0[col][g];
                        const float dm1 = s_dm1[col][g];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                        dm0 * s_asum[m_idx][sg * 2 + 0] - dm1 * s_asum[m_idx][sg * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n0 = gx * 32 + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

// High-occupancy 128T (4-warp) Parallel wg=0/1 Coalesced + LDS-LUT fused gate+up+SiLU -> int8:
// - warps 0..1 compute Gate (TG) into s_B[0], warps 2..3 compute Up (TU) into s_B[1] IN PARALLEL
// - Shared s_A[16][144] loaded once by all 128T (1 uint4/thread), zero duplicate dequant work
// - b_r = lane -> 100% coalesced wave32 NT loads, 4 barriers/SB, ~45 VGPRs -> 3-4 CTAs/CU!
template <uint32_t TG, uint32_t TU, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_iq_t32_gate_up_silu_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ Wg_t32,
    const uint8_t* __restrict__ Wu_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int M, int N, int K)
{
    constexpr int ACC_N = MAX_M / 2;
    constexpr bool DUAL_G = iq_t32_has_dual<TG>();
    constexpr bool DUAL_U = iq_t32_has_dual<TU>();
    constexpr bool ANY_DUAL = DUAL_G || DUAL_U;
    constexpr bool MIN_G = (TG == uint32_t(GgmlType::Q2_K));
    constexpr bool MIN_U = (TU == uint32_t(GgmlType::Q2_K));
    constexpr bool ANY_MIN = MIN_G || MIN_U;
    constexpr bool LUT_G = iq_has_small_lut<TG>();
    constexpr bool LUT_U = iq_has_small_lut<TU>();
    constexpr size_t SB_G = iq_t32_sb_bytes<TG>();
    constexpr size_t SB_U = iq_t32_sb_bytes<TU>();
    constexpr size_t TILE_G = 32 * SB_G;
    constexpr size_t TILE_U = 32 * SB_U;

    alignas(16) __shared__ union {
        struct {
            alignas(16) int8_t A[MAX_M][144];
            alignas(16) int8_t B[2][32][144];
            float xs[MAX_M][8];
            float ds0[2][32][8];
            float ds1[ANY_DUAL ? 2 : 1][ANY_DUAL ? 32 : 1][8];
            float dm0[ANY_MIN ? 2 : 1][ANY_MIN ? 32 : 1][8];
            float dm1[ANY_MIN ? 2 : 1][ANY_MIN ? 32 : 1][8];
            float asum[ANY_MIN ? MAX_M : 1][8];
            IqLdsLutSmall<TG> lut_g;
            IqLdsLutSmall<(TG == TU) ? uint32_t(GgmlType::Q3_K) : TU> lut_u;
        } s;
        struct {
            float u[MAX_M][32];
            float amax[MAX_M][2];
        } ep;
    } smem;

    const int bx   = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int wg   = warp >> 1;  // 0: Gate, 1: Up
    const int wn   = warp & 1;   // 0..1
    const int lane = tid & 31;   // 0..31
    const int l16  = lane & 15;
    const int al   = (MAX_M == 8) ? (l16 & 7) : l16;
    const int hi   = lane >> 4;
    const int col  = wn * 16 + l16;
    const int b_r  = lane;
    const int p    = wn;

    const int a_r  = tid >> 3;   // 0..15
    const int a_c  = tid & 7;    // 0..7
    const int m_cl = min(a_r, M - 1);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int8_t* x_row = X_i8 + size_t(m_cl) * size_t(K);
    const float* xs_row = X_scale + size_t(m_cl) * size_t(K >> 5);

    if constexpr (LUT_G) { if (tid < 64) smem.s.lut_g.load64(tid); }
    if constexpr (TG != TU && LUT_U) { if (tid >= 64) smem.s.lut_u.load64(tid - 64); }
    if constexpr (LUT_G || (TG != TU && LUT_U)) iq_lds_barrier();

    float acc[ACC_N];
    #pragma unroll
    for (int i = 0; i < ACC_N; ++i) acc[i] = 0.f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const size_t tidx = iq_t32_tile_index(bx, sb, n_tiles, n_sb);
        const uint8_t* tile_g = Wg_t32 + tidx * TILE_G;
        const uint8_t* tile_u = Wu_t32 + tidx * TILE_U;
        if (MAX_M == 16 || a_r < MAX_M) {
            smem.s.xs[a_r][a_c] = xs_row[sb * 8 + a_c];
        }

        for (int half = 0; half < 2; ++half) {
            if (wg == 0) {
                #pragma unroll
                for (int sp = 0; sp < 2; ++sp) {
                    const int g = half * 4 + p * 2 + sp;
                    float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                    dequant_iq_t32_soa_group32<TG, LUT_G>(
                        tile_g, b_r, g, &smem.s.lut_g, &smem.s.B[0][b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                    smem.s.ds0[0][b_r][g] = db0;
                    if constexpr (DUAL_G) smem.s.ds1[0][b_r][g] = db1;
                    if constexpr (MIN_G) {
                        smem.s.dm0[0][b_r][g] = dm0;
                        smem.s.dm1[0][b_r][g] = dm1;
                    }
                }
            } else {
                #pragma unroll
                for (int sp = 0; sp < 2; ++sp) {
                    const int g = half * 4 + p * 2 + sp;
                    float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                    if constexpr (TG == TU) {
                        dequant_iq_t32_soa_group32<TU, LUT_U>(
                            tile_u, b_r, g, &smem.s.lut_g, &smem.s.B[1][b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                    } else {
                        dequant_iq_t32_soa_group32<TU, LUT_U>(
                            tile_u, b_r, g, &smem.s.lut_u, &smem.s.B[1][b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                    }
                    smem.s.ds0[1][b_r][g] = db0;
                    if constexpr (DUAL_U) smem.s.ds1[1][b_r][g] = db1;
                    if constexpr (MIN_U) {
                        smem.s.dm0[1][b_r][g] = dm0;
                        smem.s.dm1[1][b_r][g] = dm1;
                    }
                }
            }
            if (MAX_M == 16 || a_r < MAX_M) {
                const uint4 ax = *reinterpret_cast<const uint4*>(x_row + size_t(sb * 256 + half * 128 + a_c * 16));
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_c * 16]) = ax;
                if constexpr (ANY_MIN) {
                    smem.s.asum[a_r][a_c] = float(sum16_i8_u4(ax));
                }
            }
            iq_lds_barrier();

            if (wg == 0) {
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = half * 4 + sg;
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 0]));
                    const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[0][col][sg * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 16]));
                    const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[0][col][sg * 32 + 16]));
                    if constexpr (DUAL_G) {
                        wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                        iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                        iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                        const float ds0 = smem.s.ds0[0][col][g];
                        const float ds1 = smem.s.ds1[0][col][g];
                        if constexpr (MIN_G) {
                            const float dm0 = smem.s.dm0[0][col][g];
                            const float dm1 = smem.s.dm1[0][col][g];
                            #pragma unroll
                            for (int i = 0; i < ACC_N; ++i) {
                                const int m_idx = 2 * i + hi;
                                acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                                 dm0 * smem.s.asum[m_idx][sg * 2 + 0] - dm1 * smem.s.asum[m_idx][sg * 2 + 1]);
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < ACC_N; ++i) {
                                const int m_idx = 2 * i + hi;
                                acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                            }
                        }
                    } else {
                        wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                        iacc = wmma_i8_16x16x16(a0, b0, iacc);
                        iacc = wmma_i8_16x16x16(a1, b1, iacc);
                        const float ds = smem.s.ds0[0][col][g];
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += (smem.s.xs[m_idx][g] * ds) * float(iacc[i]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = half * 4 + sg;
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 0]));
                    const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[1][col][sg * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 16]));
                    const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[1][col][sg * 32 + 16]));
                    if constexpr (DUAL_U) {
                        wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                        iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                        iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                        const float ds0 = smem.s.ds0[1][col][g];
                        const float ds1 = smem.s.ds1[1][col][g];
                        if constexpr (MIN_U) {
                            const float dm0 = smem.s.dm0[1][col][g];
                            const float dm1 = smem.s.dm1[1][col][g];
                            #pragma unroll
                            for (int i = 0; i < ACC_N; ++i) {
                                const int m_idx = 2 * i + hi;
                                acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                                 dm0 * smem.s.asum[m_idx][sg * 2 + 0] - dm1 * smem.s.asum[m_idx][sg * 2 + 1]);
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < ACC_N; ++i) {
                                const int m_idx = 2 * i + hi;
                                acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                            }
                        }
                    } else {
                        wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                        iacc = wmma_i8_16x16x16(a0, b0, iacc);
                        iacc = wmma_i8_16x16x16(a1, b1, iacc);
                        const float ds = smem.s.ds0[1][col][g];
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += (smem.s.xs[m_idx][g] * ds) * float(iacc[i]);
                        }
                    }
                }
            }
            iq_lds_barrier();
        }
    }

    if (wg == 1) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            smem.ep.u[2 * i + hi][col] = acc[i];
        }
    }
    iq_lds_barrier();

    float v_arr[ACC_N];
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            const int m_idx = 2 * i + hi;
            const float g0 = acc[i];
            const float v = (m_idx < M) ? ((g0 / (1.0f + __expf(-g0))) * smem.ep.u[m_idx][col]) : 0.0f;
            v_arr[i] = v;
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            if (l16 == 0) smem.ep.amax[m_idx][wn] = amax;
        }
    }
    iq_lds_barrier();

    if (wg == 0) {
        const int n0 = bx * 32 + col;
        const int ng_out = N >> 5;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < ACC_N; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float amax = fmaxf(smem.ep.amax[m_idx][0], smem.ep.amax[m_idx][1]);
                    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    Y_i8[size_t(m_idx) * size_t(N) + size_t(n0)] = static_cast<int8_t>(__float2int_rn(v_arr[i] * inv_s));
                    if (wn == 0 && l16 == 0) {
                        Y_scale[size_t(m_idx) * size_t(ng_out) + size_t(bx)] = scale;
                    }
                }
            }
        }
    }
}

// Runtime-typed 128T parallel wg=0/1 fallback for remaining singleton heterogeneous FFN pairs.
template <int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_iq_t32_gate_up_silu_rt_bn32_w8_q8in_gfx11_kernel(
    uint32_t type_g, const uint8_t* __restrict__ Wg_t32,
    uint32_t type_u, const uint8_t* __restrict__ Wu_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int M, int N, int K)
{
    constexpr int ACC_N = MAX_M / 2;
    const int bx   = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int wg   = warp >> 1;  // 0: Gate, 1: Up (warp-uniform!)
    const int wn   = warp & 1;   // 0..1
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int al   = (MAX_M == 8) ? (l16 & 7) : l16;
    const int hi   = lane >> 4;
    const int col  = wn * 16 + l16;
    const int b_r  = lane;
    const int p    = wn;

    const uint32_t my_type = (wg == 0) ? type_g : type_u;
    const uint8_t* W_dev   = (wg == 0) ? Wg_t32 : Wu_t32;
    const bool has_dual =
        (my_type == uint32_t(GgmlType::IQ2_XS)) || (my_type == uint32_t(GgmlType::IQ2_S)) ||
        (my_type == uint32_t(GgmlType::Q3_K))   || (my_type == uint32_t(GgmlType::IQ1_M)) ||
        (my_type == uint32_t(GgmlType::Q2_K));
    const bool has_min = (my_type == uint32_t(GgmlType::Q2_K));
    const bool any_min = (type_g == uint32_t(GgmlType::Q2_K)) || (type_u == uint32_t(GgmlType::Q2_K));

    alignas(16) __shared__ union {
        struct {
            alignas(16) int8_t A[MAX_M][144];
            alignas(16) int8_t B[2][32][144];
            float xs[MAX_M][8];
            float ds0[2][32][8];
            float ds1[2][32][8];
            float dm0[2][32][8];
            float dm1[2][32][8];
            float asum[MAX_M][8];
        } s;
        struct {
            float u[MAX_M][32];
            float amax[MAX_M][2];
        } ep;
    } smem;

    const int a_r  = tid >> 3;
    const int a_c  = tid & 7;
    const int m_cl = min(a_r, M - 1);
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int8_t* x_row = X_i8 + size_t(m_cl) * size_t(K);
    const float* xs_row = X_scale + size_t(m_cl) * size_t(K >> 5);
    const size_t tile_bytes = 32 * iq_t32_sb_bytes_rt(my_type);

    float acc[ACC_N];
    #pragma unroll
    for (int i = 0; i < ACC_N; ++i) acc[i] = 0.f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* tile_sb = W_dev + iq_t32_tile_index(bx, sb, n_tiles, n_sb) * tile_bytes;
        if (MAX_M == 16 || a_r < MAX_M) {
            smem.s.xs[a_r][a_c] = xs_row[sb * 8 + a_c];
        }

        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.f, db1 = 0.f, dm0 = 0.f, dm1 = 0.f;
                dequant_iq_t32_soa_rt(my_type, tile_sb, b_r, g, &smem.s.B[wg][b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                smem.s.ds0[wg][b_r][g] = db0;
                if (has_dual) smem.s.ds1[wg][b_r][g] = db1;
                if (has_min) {
                    smem.s.dm0[wg][b_r][g] = dm0;
                    smem.s.dm1[wg][b_r][g] = dm1;
                }
            }
            if (MAX_M == 16 || a_r < MAX_M) {
                const uint4 ax = *reinterpret_cast<const uint4*>(x_row + size_t(sb * 256 + half * 128 + a_c * 16));
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_c * 16]) = ax;
                if (any_min) {
                    smem.s.asum[a_r][a_c] = float(sum16_i8_u4(ax));
                }
            }
            iq_lds_barrier();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[wg][col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[al][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.B[wg][col][sg * 32 + 16]));
                if (has_dual) {
                    wmma_i32x8_t iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = smem.s.ds0[wg][col][g];
                    const float ds1 = smem.s.ds1[wg][col][g];
                    if (has_min) {
                        const float dm0 = smem.s.dm0[wg][col][g];
                        const float dm1 = smem.s.dm1[wg][col][g];
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                             dm0 * smem.s.asum[m_idx][sg * 2 + 0] - dm1 * smem.s.asum[m_idx][sg * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < ACC_N; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += smem.s.xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = smem.s.ds0[wg][col][g];
                    #pragma unroll
                    for (int i = 0; i < ACC_N; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (smem.s.xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            iq_lds_barrier();
        }
    }

    if (wg == 1) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            smem.ep.u[2 * i + hi][col] = acc[i];
        }
    }
    iq_lds_barrier();

    float v_arr[ACC_N];
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < ACC_N; ++i) {
            const int m_idx = 2 * i + hi;
            const float g0 = acc[i];
            const float v = (m_idx < M) ? ((g0 / (1.0f + __expf(-g0))) * smem.ep.u[m_idx][col]) : 0.0f;
            v_arr[i] = v;
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            if (l16 == 0) smem.ep.amax[m_idx][wn] = amax;
        }
    }
    iq_lds_barrier();

    if (wg == 0) {
        const int n0 = bx * 32 + col;
        const int ng_out = N >> 5;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < ACC_N; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float amax = fmaxf(smem.ep.amax[m_idx][0], smem.ep.amax[m_idx][1]);
                    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    Y_i8[size_t(m_idx) * size_t(N) + size_t(n0)] = static_cast<int8_t>(__float2int_rn(v_arr[i] * inv_s));
                    if (wn == 0 && l16 == 0) {
                        Y_scale[size_t(m_idx) * size_t(ng_out) + size_t(bx)] = scale;
                    }
                }
            }
        }
    }
}

static inline int iq_t32_w8_choose_sk(int gx32, int n_sb, bool is_m1 = false) {
    static const int env_sk = []() {
        const char* e = std::getenv("NEFON_IQ_W8_SK");
        return (e && e[0]) ? std::max(0, std::atoi(e)) : 0;
    }();
    if (env_sk > 0) return (gx32 <= 624 && n_sb >= env_sk * 2) ? env_sk : 1;
    static const int target_ctas = []() -> int {
#if defined(__HIP_PLATFORM_AMD__)
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
        return 128;
#else
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            if (prop.integrated != 0 || is_rdna35 || prop.multiProcessorCount <= 16) {
                return std::max(128, prop.multiProcessorCount * 16);
            }
        }
        return 1248;
#endif
#else
        return 1248;
#endif
    }();
    const bool is_small_uma = (target_ctas <= 256);
    if (is_m1) {
        if (is_small_uma) {
            // Avoid unnecessary cudaMemsetAsync + UMA atomicAdd contention on small integrated APUs:
            // only split-K narrow projections (e.g. K/V gx32=8..32), keep q/gate/wo/ffn_down at sk=1.
            if (gx32 <= 16 && n_sb >= 8)  return std::min(4, n_sb / 2);
            if (gx32 <= 32 && n_sb >= 12) return 2;
            return 1;
        }
        if (gx32 <= 32 && n_sb >= 8)   return std::min(6, n_sb / 2);
        if (gx32 <= 64 && n_sb >= 12)  return 3;
        if (gx32 <= 128 && n_sb >= 16) return 2;
        if (gx32 <= 256 && n_sb >= 32) return 3;
        return 1;
    }
    // Target ~1248 CTAs (= 13 CTAs/CU on 96-CU RDNA3, zero tail wave) for narrow-N 64T linear/quad;
    // on small UMA iGPUs (e.g. 16-CU / 8-WGP gfx1150, target_ctas=128), keep q/gate/wo/ffn_down at sk=1
    // to eliminate 156+ memsets and 4-6x LPDDR5X atomicAdd contention per verify step.
    if (gx32 < target_ctas && gx32 <= 256 && n_sb >= 8) {
        int sk = std::min(6, std::max(1, (target_ctas + gx32 - 1) / gx32));
        while (sk > 1 && (n_sb / sk) < 4) --sk;
        return sk;
    }
    return 1;
}

template <uint32_t TYPE>
void launch_iq_t32_w8_linear_dispatch(
    const void* W_t32, const int8_t* x_i8, const float* x_scale,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    const int gx32 = N >> 5;
    const int n_sb = K >> 8;
    if (M == 1 && std::getenv("NEFON_NO_IQ_GEMV_M1") == nullptr) {
        const int sk = iq_t32_w8_choose_sk(gx32, n_sb, true);
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(N) * sizeof(float), stream));
            ggml_gemv_iq_t32_q8in_gfx11_kernel<TYPE, true><<<dim3(gx32, sk), 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, N, K);
        } else {
            ggml_gemv_iq_t32_q8in_gfx11_kernel<TYPE, false><<<gx32, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int sk = iq_t32_w8_choose_sk(gx32, n_sb, false);
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        if (M <= 8) {
            ggml_iq_t32_linear_bn32_w8_q8in_gfx11_kernel<TYPE, true, 8><<<dim3(gx32, sk), 64, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, M, N, K);
        } else {
            ggml_iq_t32_linear_bn32_w8_q8in_gfx11_kernel<TYPE, true, 16><<<dim3(gx32, sk), 64, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, M, N, K);
        }
    } else {
        if (M <= 8) {
            ggml_iq_t32_linear_bn32_w8_q8in_gfx11_kernel<TYPE, false, 8><<<gx32, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, M, N, K);
        } else {
            ggml_iq_t32_linear_bn32_w8_q8in_gfx11_kernel<TYPE, false, 16><<<gx32, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_i8, x_scale, y_f32, M, N, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_iq_t32_w8_quad_dispatch(
    const void* W0, const void* W1, const void* W2, const void* W3,
    const int8_t* x_i8, const float* x_scale,
    float* y0, float* y1, float* y2, float* y3,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    const int gx_tot = (N0 + N1 + N2 + N3) >> 5;
    const int n_sb = K >> 8;
    if (M == 1 && std::getenv("NEFON_NO_IQ_GEMV_M1") == nullptr) {
        const int sk = iq_t32_w8_choose_sk(gx_tot, n_sb, true);
        if (sk > 1) {
            if (N0 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y0, 0, size_t(N0) * sizeof(float), stream));
            if (N1 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y1, 0, size_t(N1) * sizeof(float), stream));
            if (N2 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y2, 0, size_t(N2) * sizeof(float), stream));
            if (N3 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y3, 0, size_t(N3) * sizeof(float), stream));
            ggml_gemv_iq_t32_quad_q8in_gfx11_kernel<TYPE, true><<<dim3(gx_tot, sk), 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, N0, N1, N2, N3, K);
        } else {
            ggml_gemv_iq_t32_quad_q8in_gfx11_kernel<TYPE, false><<<gx_tot, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, N0, N1, N2, N3, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int sk = iq_t32_w8_choose_sk(gx_tot, n_sb, false);
    if (sk > 1) {
        if (N0 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y0, 0, size_t(M) * size_t(N0) * sizeof(float), stream));
        if (N1 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y1, 0, size_t(M) * size_t(N1) * sizeof(float), stream));
        if (N2 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y2, 0, size_t(M) * size_t(N2) * sizeof(float), stream));
        if (N3 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y3, 0, size_t(M) * size_t(N3) * sizeof(float), stream));
        if (M <= 8) {
            ggml_iq_t32_quad_bn32_w8_q8in_gfx11_kernel<TYPE, true, 8><<<dim3(gx_tot, sk), 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
        } else {
            ggml_iq_t32_quad_bn32_w8_q8in_gfx11_kernel<TYPE, true, 16><<<dim3(gx_tot, sk), 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
        }
    } else {
        if (M <= 8) {
            ggml_iq_t32_quad_bn32_w8_q8in_gfx11_kernel<TYPE, false, 8><<<gx_tot, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
        } else {
            ggml_iq_t32_quad_bn32_w8_q8in_gfx11_kernel<TYPE, false, 16><<<gx_tot, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
                x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TG, uint32_t TU>
void launch_iq_t32_gu_w8_pair(
    const void* W_gate_t32, const void* W_up_t32,
    const int8_t* x_i8, const float* x_scale,
    int8_t* y_i8, float* y_scale,
    int M, int N, int K, cudaStream_t stream)
{
    dim3 grid(N >> 5);
    if (M == 1 && std::getenv("NEFON_NO_IQ_GEMV_M1") == nullptr) {
        ggml_gemv_iq_t32_gate_up_silu_q8in_gfx11_kernel<TG, TU><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32),
            x_i8, x_scale, y_i8, y_scale, N, K);
    } else if (M <= 8) {
        ggml_iq_t32_gate_up_silu_bn32_w8_q8in_gfx11_kernel<TG, TU, 8><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32),
            x_i8, x_scale, y_i8, y_scale, M, N, K);
    } else {
        ggml_iq_t32_gate_up_silu_bn32_w8_q8in_gfx11_kernel<TG, TU, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32),
            x_i8, x_scale, y_i8, y_scale, M, N, K);
    }
}

template <uint32_t TG>
bool launch_iq_t32_gu_w8_specialized_up(
    uint32_t type_up, const void* W_gate_t32, const void* W_up_t32,
    const int8_t* x_i8, const float* x_scale,
    int8_t* y_i8, float* y_scale,
    int M, int N, int K, cudaStream_t stream)
{
    switch (type_up) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_gu_w8_pair<TG, uint32_t(GgmlType::IQ3_S)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_gu_w8_pair<TG, uint32_t(GgmlType::IQ3_XXS)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_gu_w8_pair<TG, uint32_t(GgmlType::IQ2_S)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_t32_gu_w8_pair<TG, uint32_t(GgmlType::Q3_K)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_t32_gu_w8_pair<TG, uint32_t(GgmlType::Q2_K)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        default: return false;
    }
}

template <uint32_t TYPE, bool SPLIT_K, bool T32 = false>
__global__ __launch_bounds__(64)
void ggml_linear_iq_bm16_bn32_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr bool HAS_HALF_SCALE =
        (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
        (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
        (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_BYTES =
        (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
        (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98 :
        (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66 :
        (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74 :
        (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82 :
        (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
        (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50 :
        (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56 :
        (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
        (TYPE == uint32_t(GgmlType::Q2_K))    ? 84 :
        (TYPE == uint32_t(GgmlType::Q2_0))    ? 72 : 136;

    __shared__ int8_t s_A[16][136];
    __shared__ int8_t s_B[32][136];
    __shared__ float  s_xs[16][8];
    __shared__ float  s_ds0[32][8];
    __shared__ float  s_ds1[HAS_HALF_SCALE ? 32 : 1][8];
    __shared__ float  s_dm0[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_dm1[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_asum[HAS_MIN ? 16 : 1][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int p   = tid & 1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 2;
    const int a_c = tid & 3;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    const int col = warp * 16 + l16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile_sb = T32
            ? (W_dev + iq_t32_tile_index(int(blockIdx.x), sb, n_tiles, n_sb) * (32 * SB_BYTES))
            : nullptr;
        const uint8_t* blk = T32 ? nullptr : (w_row_ptr + size_t(sb) * SB_BYTES);
        s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
        s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (T32) {
                    dequant_iq_t32_soa_group32<TYPE, false>(tile_sb, b_r, g, nullptr, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                } else {
                    dequant_iq_group32_to_i8<TYPE>(blk, g, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                }
                s_ds0[b_r][g] = db0;
                if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            const int8_t* xr = X_i8 + size_t(m_clamped) * size_t(K) + size_t(sb * 256 + half * 128);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
            if constexpr (HAS_MIN) {
                auto sum4_i8 = [](uint32_t v) -> int {
                    const uint32_t u = v ^ 0x80808080u;
                    const uint32_t lo = (u & 0x00FF00FFu) * 0x00010001u;
                    const uint32_t hi = ((u >> 8) & 0x00FF00FFu) * 0x00010001u;
                    return int((lo >> 16) + (hi >> 16));
                };
                s_asum[a_r][a_c]     = float(sum4_i8(ax0.x) + sum4_i8(ax0.y) + sum4_i8(ax0.z) + sum4_i8(ax0.w) - 2048);
                s_asum[a_r][a_c + 4] = float(sum4_i8(ax1.x) + sum4_i8(ax1.y) + sum4_i8(ax1.z) + sum4_i8(ax1.w) - 2048);
            }
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if constexpr (HAS_HALF_SCALE) {
                    wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][g];
                    const float ds1 = s_ds1[col][g];
                    if constexpr (HAS_MIN) {
                        const float dm0 = s_dm0[col][g];
                        const float dm1 = s_dm1[col][g];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                        dm0 * s_asum[m_idx][sg * 2 + 0] - dm1 * s_asum[m_idx][sg * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <uint32_t TYPE, bool T32 = false>
void launch_iq_q8in_dispatch(
    const void* W_dev, const int8_t* x_i8, const float* x_scale,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const int n_sb = K >> 8;
    const int gx32 = (N + 31) / 32;
    static const int sk_target = []() {
        const char* e = std::getenv("NEFON_IQ_SK_TARGET");
        if (e && e[0]) return std::max(1, std::atoi(e));
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            // RDNA3.5 UMA iGPUs (890M gfx1150, AI HX gfx1151): keep split-K conservative to avoid
            // atomicAdd / cudaMemsetAsync overhead on unified LPDDR5X.
            return std::max(128, prop.multiProcessorCount * 16);
#else
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            const bool is_rdna34 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                    std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
            if (prop.integrated != 0 || is_rdna35) {
                return std::max(128, prop.multiProcessorCount * 16);
            }
            if (is_rdna34) {
                // Discrete RDNA3/4 (e.g. RX 7900 XTX: 48 WGPs = 96 CUs -> 1536 CTAs).
                return std::max(512, prop.multiProcessorCount * 2 * 16);
            }
            return std::max(256, prop.multiProcessorCount * 8);
#endif
        }
        return 256;
#else
        return 624;
#endif
    }();
    const int sk = (gx32 < sk_target && n_sb >= 4) ? std::min(12, std::max(1, sk_target / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        ggml_linear_iq_bm16_bn32_bk128_q8in_gfx11_kernel<TYPE, true, T32><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_i8, x_scale, y_f32, M, N, K, rb);
    } else {
        dim3 grid(gx32);
        ggml_linear_iq_bm16_bn32_bk128_q8in_gfx11_kernel<TYPE, false, T32><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_i8, x_scale, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused gate+up+SiLU -> int8 quantization kernel for M <= 16 (BN=32 = 1 exact quant group).
template <uint32_t TYPE, bool T32 = false>
__global__ __launch_bounds__(64)
void ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int M, int N, int K, size_t rbytes)
{
    constexpr bool HAS_HALF_SCALE =
        (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
        (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
        (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_BYTES =
        (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
        (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98 :
        (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66 :
        (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74 :
        (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82 :
        (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
        (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50 :
        (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56 :
        (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
        (TYPE == uint32_t(GgmlType::Q2_K))    ? 84 :
        (TYPE == uint32_t(GgmlType::Q2_0))    ? 72 : 136;

    __shared__ int8_t s_A[16][136];
    __shared__ int8_t s_B[32][136];
    __shared__ float  s_xs[16][8];
    __shared__ float  s_ds0[32][8];
    __shared__ float  s_ds1[HAS_HALF_SCALE ? 32 : 1][8];
    __shared__ float  s_dm0[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_dm1[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_asum[HAS_MIN ? 16 : 1][8];
    __shared__ float  s_amax[16][2];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int p   = tid & 1;
    const uint8_t* wg_row = W_gate + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 2;
    const int a_c = tid & 3;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    float acc[8]   = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int col = warp * 16 + l16;

    for (int sb = 0; sb < n_sb; ++sb) {
        const size_t t32_tile_off = T32
            ? (iq_t32_tile_index(int(blockIdx.x), sb, n_tiles, n_sb) * (32 * SB_BYTES))
            : 0;
        const uint8_t* tile_g = T32 ? (W_gate + t32_tile_off) : nullptr;
        const uint8_t* tile_u = T32 ? (W_up   + t32_tile_off) : nullptr;
        const uint8_t* blk_g = T32 ? nullptr : (wg_row + size_t(sb) * SB_BYTES);
        const uint8_t* blk_u = T32 ? nullptr : (wu_row + size_t(sb) * SB_BYTES);

        s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
        s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (T32) {
                    dequant_iq_t32_soa_group32<TYPE, false>(tile_g, b_r, g, nullptr, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                } else {
                    dequant_iq_group32_to_i8<TYPE>(blk_g, g, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                }
                s_ds0[b_r][g] = db0;
                if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            const int8_t* xr = X_i8 + size_t(m_clamped) * size_t(K) + size_t(sb * 256 + half * 128);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
            if constexpr (HAS_MIN) {
                auto sum4_i8 = [](uint32_t v) -> int {
                    const uint32_t u = v ^ 0x80808080u;
                    const uint32_t lo = (u & 0x00FF00FFu) * 0x00010001u;
                    const uint32_t hi = ((u >> 8) & 0x00FF00FFu) * 0x00010001u;
                    return int((lo >> 16) + (hi >> 16));
                };
                s_asum[a_r][a_c]     = float(sum4_i8(ax0.x) + sum4_i8(ax0.y) + sum4_i8(ax0.z) + sum4_i8(ax0.w) - 2048);
                s_asum[a_r][a_c + 4] = float(sum4_i8(ax1.x) + sum4_i8(ax1.y) + sum4_i8(ax1.z) + sum4_i8(ax1.w) - 2048);
            }
            __syncthreads();

            auto run_wmma_pass = [&](float* p_acc) {
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = half * 4 + sg;
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                    const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                    const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                    if constexpr (HAS_HALF_SCALE) {
                        wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                        wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                        iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                        iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                        const float ds0 = s_ds0[col][g];
                        const float ds1 = s_ds1[col][g];
                        if constexpr (HAS_MIN) {
                            const float dm0 = s_dm0[col][g];
                            const float dm1 = s_dm1[col][g];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int m_idx = 2 * i + hi;
                                p_acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                              dm0 * s_asum[m_idx][sg * 2 + 0] - dm1 * s_asum[m_idx][sg * 2 + 1]);
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int m_idx = 2 * i + hi;
                                p_acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                            }
                        }
                    } else {
                        wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                        iacc = wmma_i8_16x16x16(a0, b0, iacc);
                        iacc = wmma_i8_16x16x16(a1, b1, iacc);
                        const float ds = s_ds0[col][g];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            p_acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                        }
                    }
                }
            };

            run_wmma_pass(acc);
            __syncthreads();
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                if constexpr (T32) {
                    dequant_iq_t32_soa_group32<TYPE, false>(tile_u, b_r, g, nullptr, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                } else {
                    dequant_iq_group32_to_i8<TYPE>(blk_u, g, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                }
                s_ds0[b_r][g] = db0;
                if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            __syncthreads();
            run_wmma_pass(u_acc);
            __syncthreads();
        }
    }

    float v_arr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = 2 * i + hi;
        const float g0 = acc[i];
        const float v = (m_idx < M) ? ((g0 / (1.0f + __expf(-g0))) * u_acc[i]) : 0.0f;
        v_arr[i] = v;
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        if (l16 == 0) {
            s_amax[m_idx][warp] = amax;
        }
    }
    __syncthreads();

    const int n0 = cta_n + col;
    const int ng_out = N >> 5;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float amax = fmaxf(s_amax[m_idx][0], s_amax[m_idx][1]);
                const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                Y_i8[size_t(m_idx) * size_t(N) + size_t(n0)] = static_cast<int8_t>(__float2int_rn(v_arr[i] * inv_s));
                if (warp == 0 && l16 == 0) {
                    Y_scale[size_t(m_idx) * size_t(ng_out) + size_t(blockIdx.x)] = scale;
                }
            }
        }
    }
}

// Fused quad (or pair when N2==0 && N3==0) T32 linear kernel for M <= 16 (QKV+Gate in 1 launch).
template <uint32_t TYPE, bool SPLIT_K = false>
__global__ __launch_bounds__(64)
void ggml_linear_iq_t32_bm16_bn32_bk128_quad_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1,
    float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K)
{
    constexpr bool HAS_HALF_SCALE =
        (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
        (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
        (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_BYTES =
        (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
        (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98 :
        (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66 :
        (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74 :
        (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82 :
        (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
        (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50 :
        (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56 :
        (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
        (TYPE == uint32_t(GgmlType::Q2_K))    ? 84 :
        (TYPE == uint32_t(GgmlType::Q2_0))    ? 72 : 136;

    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        W_dev = W3; Y_f32 = Y3; N = N3;
    }

    __shared__ int8_t s_A[16][136];
    __shared__ int8_t s_B[32][136];
    __shared__ float  s_xs[16][8];
    __shared__ float  s_ds0[32][8];
    __shared__ float  s_ds1[HAS_HALF_SCALE ? 32 : 1][8];
    __shared__ float  s_dm0[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_dm1[HAS_MIN ? 32 : 1][8];
    __shared__ float  s_asum[HAS_MIN ? 16 : 1][8];

    const int cta_n = gx * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int p   = tid & 1;
    const int a_r = tid >> 2;
    const int a_c = tid & 3;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const int col = warp * 16 + l16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile_sb = W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * (32 * SB_BYTES);
        s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
        s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                dequant_iq_t32_soa_group32<TYPE, false>(tile_sb, b_r, g, nullptr, &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                s_ds0[b_r][g] = db0;
                if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = db1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            const int8_t* xr = X_i8 + size_t(m_clamped) * size_t(K) + size_t(sb * 256 + half * 128);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
            if constexpr (HAS_MIN) {
                auto sum4_i8 = [](uint32_t v) -> int {
                    const uint32_t u = v ^ 0x80808080u;
                    const uint32_t lo = (u & 0x00FF00FFu) * 0x00010001u;
                    const uint32_t hi = ((u >> 8) & 0x00FF00FFu) * 0x00010001u;
                    return int((lo >> 16) + (hi >> 16));
                };
                s_asum[a_r][a_c]     = float(sum4_i8(ax0.x) + sum4_i8(ax0.y) + sum4_i8(ax0.z) + sum4_i8(ax0.w) - 2048);
                s_asum[a_r][a_c + 4] = float(sum4_i8(ax1.x) + sum4_i8(ax1.y) + sum4_i8(ax1.z) + sum4_i8(ax1.w) - 2048);
            }
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if constexpr (HAS_HALF_SCALE) {
                    wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][g];
                    const float ds1 = s_ds1[col][g];
                    if constexpr (HAS_MIN) {
                        const float dm0 = s_dm0[col][g];
                        const float dm1 = s_dm1[col][g];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                        dm0 * s_asum[m_idx][sg * 2 + 0] - dm1 * s_asum[m_idx][sg * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <uint32_t TYPE>
void launch_iq_t32_quad_q8in_dispatch(
    const void* W0, const void* W1, const void* W2, const void* W3,
    const int8_t* x_i8, const float* x_scale,
    float* y0, float* y1, float* y2, float* y3,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    const int n_sb = K >> 8;
    const int gx_tot = (N0 + N1 + N2 + N3) >> 5;
    static const int sk_target = []() {
        const char* e = std::getenv("NEFON_IQ_SK_TARGET");
        if (e && e[0]) return std::max(1, std::atoi(e));
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            return std::max(128, prop.multiProcessorCount * 16);
#else
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            const bool is_rdna34 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                    std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
            if (prop.integrated != 0 || is_rdna35) return std::max(128, prop.multiProcessorCount * 16);
            if (is_rdna34) return std::max(512, prop.multiProcessorCount * 2 * 16);
            return std::max(256, prop.multiProcessorCount * 8);
#endif
        }
        return 256;
#else
        return 624;
#endif
    }();
    const int sk = (gx_tot < sk_target && n_sb >= 4) ? std::min(8, std::max(1, sk_target / gx_tot)) : 1;
    if (sk > 1) {
        if (N0 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y0, 0, size_t(M) * size_t(N0) * sizeof(float), stream));
        if (N1 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y1, 0, size_t(M) * size_t(N1) * sizeof(float), stream));
        if (N2 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y2, 0, size_t(M) * size_t(N2) * sizeof(float), stream));
        if (N3 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y3, 0, size_t(M) * size_t(N3) * sizeof(float), stream));
        dim3 grid(gx_tot, sk);
        ggml_linear_iq_t32_bm16_bn32_bk128_quad_q8in_gfx11_kernel<TYPE, true><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
            x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
    } else {
        dim3 grid(gx_tot);
        ggml_linear_iq_t32_bm16_bn32_bk128_quad_q8in_gfx11_kernel<TYPE, false><<<grid, 64, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(W3),
            x_i8, x_scale, y0, y1, y2, y3, M, N0, N1, N2, N3, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__device__ __forceinline__ void dequant_iq_group32_to_i8_rt(
    uint32_t type, const uint8_t* W_dev, int gx, int sb, int n_tiles, int n_sb, int b_r, int g,
    int8_t* dst32, float& db0, float& db1, float& dm0, float& dm1)
{
    const size_t tile_bytes = 32 * iq_t32_sb_bytes_rt(type);
    const uint8_t* tile_sb = W_dev + iq_t32_tile_index(gx, sb, n_tiles, n_sb) * tile_bytes;
    dequant_iq_t32_soa_rt(type, tile_sb, b_r, g, dst32, db0, db1, dm0, dm1);
}

template <bool SPLIT_K>
__global__ __launch_bounds__(64)
void ggml_linear_iq_t32_bm16_bn32_bk128_mixed_quad_q8in_gfx11_kernel(
    uint32_t t0, const uint8_t* __restrict__ W0,
    uint32_t t1, const uint8_t* __restrict__ W1,
    uint32_t t2, const uint8_t* __restrict__ W2,
    uint32_t t3, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K)
{
    const int b0 = N0 >> 5;
    const int b1 = N1 >> 5;
    const int b2 = N2 >> 5;
    int gx = int(blockIdx.x);
    uint32_t my_type;
    const uint8_t* W_dev;
    float* Y_f32;
    int N;
    if (gx < b0) {
        my_type = t0; W_dev = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        my_type = t1; W_dev = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        my_type = t2; W_dev = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        my_type = t3; W_dev = W3; Y_f32 = Y3; N = N3;
    }

    const bool has_half_scale =
        (my_type == uint32_t(GgmlType::IQ2_XXS) || my_type == uint32_t(GgmlType::IQ2_XS) ||
         my_type == uint32_t(GgmlType::IQ2_S)   || my_type == uint32_t(GgmlType::Q3_K)   ||
         my_type == uint32_t(GgmlType::IQ1_M)   || my_type == uint32_t(GgmlType::Q2_K)   ||
         my_type == uint32_t(GgmlType::Q2_0));
    const bool has_min = (my_type == uint32_t(GgmlType::Q2_K) || my_type == uint32_t(GgmlType::Q2_0));

    __shared__ int8_t s_A[16][136];
    __shared__ int8_t s_B[32][136];
    __shared__ float  s_xs[16][8];
    __shared__ float  s_ds0[32][8];
    __shared__ float  s_ds1[32][8];
    __shared__ float  s_dm0[32][8];
    __shared__ float  s_dm1[32][8];
    __shared__ float  s_asum[16][8];

    const int cta_n = gx * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int p   = tid & 1;
    const int a_r = tid >> 2;
    const int a_c = tid & 3;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const int col = warp * 16 + l16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        s_xs[a_r][a_c]     = xs_row[sb * 8 + a_c];
        s_xs[a_r][a_c + 4] = xs_row[sb * 8 + a_c + 4];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int g = half * 4 + p * 2 + sp;
                float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
                dequant_iq_group32_to_i8_rt(my_type, W_dev, gx, sb, N >> 5, n_sb, b_r, g,
                                            &s_B[b_r][p * 64 + sp * 32], db0, db1, dm0, dm1);
                s_ds0[b_r][g] = db0;
                if (has_half_scale) s_ds1[b_r][g] = db1;
                if (has_min) {
                    s_dm0[b_r][g] = dm0;
                    s_dm1[b_r][g] = dm1;
                }
            }
            const int8_t* xr = X_i8 + size_t(m_clamped) * size_t(K) + size_t(sb * 256 + half * 128);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(xr + size_t(a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(xr + size_t(64 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][64 + a_c * 16]) = ax1;
            if (has_min) {
                auto sum4_i8 = [](uint32_t v) -> int {
                    const uint32_t u = v ^ 0x80808080u;
                    const uint32_t lo = (u & 0x00FF00FFu) * 0x00010001u;
                    const uint32_t hi_v = ((u >> 8) & 0x00FF00FFu) * 0x00010001u;
                    return int((lo >> 16) + (hi_v >> 16));
                };
                s_asum[a_r][a_c]     = float(sum4_i8(ax0.x) + sum4_i8(ax0.y) + sum4_i8(ax0.z) + sum4_i8(ax0.w) - 2048);
                s_asum[a_r][a_c + 4] = float(sum4_i8(ax1.x) + sum4_i8(ax1.y) + sum4_i8(ax1.z) + sum4_i8(ax1.w) - 2048);
            }
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                if (has_half_scale) {
                    wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc0 = wmma_i8_16x16x16(a0, b0, iacc0);
                    iacc1 = wmma_i8_16x16x16(a1, b1, iacc1);
                    const float ds0 = s_ds0[col][g];
                    const float ds1 = s_ds1[col][g];
                    if (has_min) {
                        const float dm0 = s_dm0[col][g];
                        const float dm1 = s_dm1[col][g];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]) -
                                                        dm0 * s_asum[m_idx][sg * 2 + 0] - dm1 * s_asum[m_idx][sg * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m_idx = 2 * i + hi;
                            acc[i] += s_xs[m_idx][g] * (ds0 * float(iacc0[i]) + ds1 * float(iacc1[i]));
                        }
                    }
                } else {
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_i8_16x16x16(a0, b0, iacc);
                    iacc = wmma_i8_16x16x16(a1, b1, iacc);
                    const float ds = s_ds0[col][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 2 * i + hi;
                        acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <uint32_t TYPE, bool FUSED_GATE_UP = false, bool T32 = false, bool SPLIT_K = false>
__global__ __launch_bounds__(256)
void ggml_linear_iq_bm64_bn64_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const uint8_t* __restrict__ W_up_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int8_t* __restrict__ Y_i8,
    float* __restrict__ Y_scale,
    int M, int N, int K, size_t rbytes)
{
    constexpr bool HAS_HALF_SCALE =
        (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
        (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
        (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_BYTES =
        (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
        (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98 :
        (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66 :
        (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74 :
        (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82 :
        (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
        (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50 :
        (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56 :
        (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
        (TYPE == uint32_t(GgmlType::Q2_K))    ? 84 :
        (TYPE == uint32_t(GgmlType::Q2_0))    ? 72 : 136;

    __shared__ int8_t s_A[64][136];
    __shared__ int8_t s_B[64][136];
    __shared__ float  s_xs[64][8];
    __shared__ float  s_ds0[64][8];
    __shared__ float  s_ds1[HAS_HALF_SCALE ? 64 : 1][8];
    __shared__ float  s_dm0[HAS_MIN ? 64 : 1][8];
    __shared__ float  s_dm1[HAS_MIN ? 64 : 1][8];
    __shared__ float  s_asum[HAS_MIN ? 64 : 1][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 2;
    const int p   = tid & 3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    const uint8_t* w_up_row_ptr = FUSED_GATE_UP ? (W_up_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes) : nullptr;

    const int a_r0 = tid >> 3; // 0..31
    const int a_c  = tid & 7;  // 0..7
    const int ng_tot = K >> 5;
    const int m0 = min(cta_m + a_r0, M - 1);
    const int m1 = min(cta_m + a_r0 + 32, M - 1);
    const int8_t* x_row0 = X_i8 + size_t(m0) * size_t(K);
    const int8_t* x_row1 = X_i8 + size_t(m1) * size_t(K);
    const float* xs_row0 = X_scale + size_t(m0) * size_t(ng_tot);
    const float* xs_row1 = X_scale + size_t(m1) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc0[FUSED_GATE_UP ? 8 : 1] = {};
    float u_acc1[FUSED_GATE_UP ? 8 : 1] = {};

    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K && !FUSED_GATE_UP) {
        const int sid = int(blockIdx.z), ns = int(gridDim.z);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool warp_active = (cta_m + wm * 16 < M);
    const int m_off = wm * 16 + l16;
    const int col0 = wn * 32 + l16;
    const int col1 = wn * 32 + 16 + l16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const size_t t32_tile_off = T32
            ? (iq_t32_tile_index(int(blockIdx.x) * 2 + (b_r >> 5), sb, n_tiles, n_sb) * (32 * SB_BYTES))
            : 0;
        const uint8_t* tile_sb = T32 ? (W_dev + t32_tile_off) : nullptr;
        const uint8_t* tile_up = (FUSED_GATE_UP && T32) ? (W_up_dev + t32_tile_off) : nullptr;
        const uint8_t* blk = T32 ? nullptr : (w_row_ptr + size_t(sb) * SB_BYTES);
        const uint8_t* blk_up = (FUSED_GATE_UP && !T32) ? (w_up_row_ptr + size_t(sb) * SB_BYTES) : nullptr;
        s_xs[a_r0][a_c]      = xs_row0[sb * 8 + a_c];
        s_xs[a_r0 + 32][a_c] = xs_row1[sb * 8 + a_c];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int g = half * 4 + p;
            float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
            if constexpr (T32) {
                dequant_iq_t32_soa_group32<TYPE, false>(tile_sb, b_r & 31, g, nullptr, &s_B[b_r][p * 32], db0, db1, dm0, dm1);
            } else {
                dequant_iq_group32_to_i8<TYPE>(blk, g, &s_B[b_r][p * 32], db0, db1, dm0, dm1);
            }
            s_ds0[b_r][g] = db0;
            if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = db1;
            if constexpr (HAS_MIN) {
                s_dm0[b_r][g] = dm0;
                s_dm1[b_r][g] = dm1;
            }
            const uint4 ax0 = *reinterpret_cast<const uint4*>(x_row0 + size_t(sb * 256 + half * 128 + a_c * 16));
            const uint4 ax1 = *reinterpret_cast<const uint4*>(x_row1 + size_t(sb * 256 + half * 128 + a_c * 16));
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_c * 16])      = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r0 + 32][a_c * 16]) = ax1;
            if constexpr (HAS_MIN) {
                auto sum4_i8 = [](uint32_t v) -> int {
                    const uint32_t u = v ^ 0x80808080u;
                    const uint32_t lo = (u & 0x00FF00FFu) * 0x00010001u;
                    const uint32_t hi = ((u >> 8) & 0x00FF00FFu) * 0x00010001u;
                    return int((lo >> 16) + (hi >> 16));
                };
                s_asum[a_r0][a_c]      = float(sum4_i8(ax0.x) + sum4_i8(ax0.y) + sum4_i8(ax0.z) + sum4_i8(ax0.w) - 2048);
                s_asum[a_r0 + 32][a_c] = float(sum4_i8(ax1.x) + sum4_i8(ax1.y) + sum4_i8(ax1.z) + sum4_i8(ax1.w) - 2048);
            }
            __syncthreads();

            auto run_wmma_pass = [&](float* p_acc0, float* p_acc1) {
                if (!warp_active) return;
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int gg = half * 4 + sg;
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[m_off][sg * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[m_off][sg * 32 + 16]));
                    const wmma_iu8x16_t b0_0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col0][sg * 32 + 0]));
                    const wmma_iu8x16_t b1_0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col0][sg * 32 + 16]));
                    const wmma_iu8x16_t b0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col1][sg * 32 + 0]));
                    const wmma_iu8x16_t b1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col1][sg * 32 + 16]));
                    if constexpr (HAS_HALF_SCALE) {
                        wmma_i32x8_t i0_0 = {0,0,0,0,0,0,0,0}, i1_0 = {0,0,0,0,0,0,0,0};
                        wmma_i32x8_t i0_1 = {0,0,0,0,0,0,0,0}, i1_1 = {0,0,0,0,0,0,0,0};
                        i0_0 = wmma_i8_16x16x16(a0, b0_0, i0_0); i1_0 = wmma_i8_16x16x16(a1, b1_0, i1_0);
                        i0_1 = wmma_i8_16x16x16(a0, b0_1, i0_1); i1_1 = wmma_i8_16x16x16(a1, b1_1, i1_1);
                        const float ds0_0 = s_ds0[col0][gg], ds1_0 = s_ds1[col0][gg];
                        const float ds0_1 = s_ds0[col1][gg], ds1_1 = s_ds1[col1][gg];
                        if constexpr (HAS_MIN) {
                            const float dm0_0 = s_dm0[col0][gg], dm1_0 = s_dm1[col0][gg];
                            const float dm0_1 = s_dm0[col1][gg], dm1_1 = s_dm1[col1][gg];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int mr = wm * 16 + 2 * i + hi;
                                const float xs = s_xs[mr][gg];
                                const float as0 = s_asum[mr][sg * 2 + 0];
                                const float as1 = s_asum[mr][sg * 2 + 1];
                                p_acc0[i] += xs * (ds0_0 * float(i0_0[i]) + ds1_0 * float(i1_0[i]) - dm0_0 * as0 - dm1_0 * as1);
                                p_acc1[i] += xs * (ds0_1 * float(i0_1[i]) + ds1_1 * float(i1_1[i]) - dm0_1 * as0 - dm1_1 * as1);
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int mr = wm * 16 + 2 * i + hi;
                                const float xs = s_xs[mr][gg];
                                p_acc0[i] += xs * (ds0_0 * float(i0_0[i]) + ds1_0 * float(i1_0[i]));
                                p_acc1[i] += xs * (ds0_1 * float(i0_1[i]) + ds1_1 * float(i1_1[i]));
                            }
                        }
                    } else {
                        wmma_i32x8_t i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
                        i0 = wmma_i8_16x16x16(a0, b0_0, i0); i0 = wmma_i8_16x16x16(a1, b1_0, i0);
                        i1 = wmma_i8_16x16x16(a0, b0_1, i1); i1 = wmma_i8_16x16x16(a1, b1_1, i1);
                        const float ds0 = s_ds0[col0][gg], ds1 = s_ds0[col1][gg];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int mr = wm * 16 + 2 * i + hi;
                            const float xs = s_xs[mr][gg];
                            p_acc0[i] += (xs * ds0) * float(i0[i]);
                            p_acc1[i] += (xs * ds1) * float(i1[i]);
                        }
                    }
                }
            };

            run_wmma_pass(acc0, acc1);
            __syncthreads();
            if constexpr (FUSED_GATE_UP) {
                float udb0 = 0.0f, udb1 = 0.0f, udm0 = 0.0f, udm1 = 0.0f;
                if constexpr (T32) {
                    dequant_iq_t32_soa_group32<TYPE, false>(tile_up, b_r & 31, g, nullptr, &s_B[b_r][p * 32], udb0, udb1, udm0, udm1);
                } else {
                    dequant_iq_group32_to_i8<TYPE>(blk_up, g, &s_B[b_r][p * 32], udb0, udb1, udm0, udm1);
                }
                s_ds0[b_r][g] = udb0;
                if constexpr (HAS_HALF_SCALE) s_ds1[b_r][g] = udb1;
                if constexpr (HAS_MIN) {
                    s_dm0[b_r][g] = udm0;
                    s_dm1[b_r][g] = udm1;
                }
                __syncthreads();
                run_wmma_pass(u_acc0, u_acc1);
                __syncthreads();
            }
        }
    }

    const int n0 = cta_n + col0;
    const int n1 = cta_n + col1;
    if constexpr (FUSED_GATE_UP) {
        const int ng_out = N >> 5;
        const int gg_out = (cta_n >> 5) + wn;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = cta_m + wm * 16 + 2 * i + hi;
            if (gm < M) {
                const float g0 = acc0[i], g1 = acc1[i];
                const float v0 = (g0 / (1.0f + __expf(-g0))) * u_acc0[i];
                const float v1 = (g1 / (1.0f + __expf(-g1))) * u_acc1[i];
                float amax = fmaxf(fabsf(v0), fabsf(v1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                Y_i8[size_t(gm) * size_t(N) + size_t(n0)] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
                Y_i8[size_t(gm) * size_t(N) + size_t(n1)] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
                if (l16 == 0) {
                    Y_scale[size_t(gm) * size_t(ng_out) + size_t(gg_out)] = scale;
                }
            }
        }
    } else if (warp_active) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = cta_m + wm * 16 + 2 * i + hi;
            if (gm < M) {
                if constexpr (SPLIT_K) {
                    if (n0 < N) atomicAdd(&Y_f32[size_t(gm) * size_t(N) + size_t(n0)], acc0[i]);
                    if (n1 < N) atomicAdd(&Y_f32[size_t(gm) * size_t(N) + size_t(n1)], acc1[i]);
                } else {
                    if (n0 < N) Y_f32[size_t(gm) * size_t(N) + size_t(n0)] = acc0[i];
                    if (n1 < N) Y_f32[size_t(gm) * size_t(N) + size_t(n1)] = acc1[i];
                }
            }
        }
    }
}

template <uint32_t TYPE, bool T32 = false>
void launch_iq_q8in_prefill_dispatch(
    const void* W_dev, const int8_t* x_i8, const float* x_scale,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const int gx = (N + 63) / 64;
    const int gy = (M + 63) / 64;
    const int n_sb = K >> 8;
    const int total_mn = gx * gy;
    static const int prefill_sk_target = []() {
        const char* e = std::getenv("NEFON_IQ_PREFILL_SK_TARGET");
        if (e && e[0]) return std::max(1, std::atoi(e));
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            return std::max(64, prop.multiProcessorCount * 4);
#else
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            if (prop.integrated != 0 || is_rdna35) return std::max(64, prop.multiProcessorCount * 4);
            return std::max(256, prop.multiProcessorCount * 8);
#endif
        }
#endif
        return 256;
    }();
    const int sk = (total_mn < prefill_sk_target && n_sb >= 4)
        ? std::min(8, std::max(1, prefill_sk_target / std::max(1, total_mn)))
        : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx, gy, sk);
        ggml_linear_iq_bm64_bn64_bk128_q8in_gfx11_kernel<TYPE, false, T32, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), nullptr, x_i8, x_scale, y_f32, nullptr, nullptr, M, N, K, rb);
    } else {
        dim3 grid(gx, gy);
        ggml_linear_iq_bm64_bn64_bk128_q8in_gfx11_kernel<TYPE, false, T32, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), nullptr, x_i8, x_scale, y_f32, nullptr, nullptr, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_iq_t32_to_bf16_kernel(
    const uint8_t* __restrict__ W_t32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int tn_start, int n_tiles, int K, int n_sb)
{
    constexpr bool HAS_HALF_SCALE =
        (TYPE == uint32_t(GgmlType::IQ2_XS)) || (TYPE == uint32_t(GgmlType::IQ2_S)) ||
        (TYPE == uint32_t(GgmlType::Q3_K))   || (TYPE == uint32_t(GgmlType::IQ1_M)) ||
        (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
    constexpr size_t SB_BYTES =
        (TYPE == uint32_t(GgmlType::IQ3_S))   ? 110 :
        (TYPE == uint32_t(GgmlType::IQ3_XXS)) ? 98 :
        (TYPE == uint32_t(GgmlType::IQ2_XXS)) ? 66 :
        (TYPE == uint32_t(GgmlType::IQ2_XS))  ? 74 :
        (TYPE == uint32_t(GgmlType::IQ2_S))   ? 82 :
        (TYPE == uint32_t(GgmlType::Q3_K))    ? 110 :
        (TYPE == uint32_t(GgmlType::IQ1_S))   ? 50 :
        (TYPE == uint32_t(GgmlType::IQ1_M))   ? 56 :
        (TYPE == uint32_t(GgmlType::Q8_0))    ? 272 :
        (TYPE == uint32_t(GgmlType::Q2_K))    ? 84 :
        (TYPE == uint32_t(GgmlType::Q2_0))    ? 72 : 136;

    const int local_tile = int(blockIdx.x);
    const int tile32     = tn_start + local_tile;
    const int sb         = int(blockIdx.y);
    const int tid        = int(threadIdx.x); // 0..255
    const int r          = tid >> 3;         // 0..31
    const int g          = tid & 7;          // 0..7

    const uint8_t* tile_sb = W_t32 + iq_t32_tile_index(tile32, sb, n_tiles, n_sb) * (32ULL * SB_BYTES);
    int8_t q8[32];
    float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    dequant_iq_t32_soa_group32<TYPE, false>(tile_sb, r, g, nullptr, q8, db0, db1, dm0, dm1);

    __nv_bfloat16* out = dst_bf16 + size_t(local_tile * 32 + r) * size_t(K) + size_t(sb * 256 + g * 32);
    const float s0 = db0;
    const float s1 = HAS_HALF_SCALE ? db1 : db0;
    const float m0 = HAS_MIN ? dm0 : 0.0f;
    const float m1 = HAS_MIN ? dm1 : 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 pack;
        uint32_t* p32 = reinterpret_cast<uint32_t*>(&pack);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = j * 8 + u * 2;
            const __nv_bfloat162 b = __halves2bfloat162(
                __float2bfloat16(float(q8[idx + 0]) * s0 - m0),
                __float2bfloat16(float(q8[idx + 1]) * s0 - m0));
            p32[u] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(out + j * 8) = pack;
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 pack;
        uint32_t* p32 = reinterpret_cast<uint32_t*>(&pack);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = 16 + j * 8 + u * 2;
            const __nv_bfloat162 b = __halves2bfloat162(
                __float2bfloat16(float(q8[idx + 0]) * s1 - m1),
                __float2bfloat16(float(q8[idx + 1]) * s1 - m1));
            p32[u] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(out + 16 + j * 8) = pack;
    }
}

template <uint32_t TYPE>
void launch_iq_t32_to_bf16_tile(
    const uint8_t* w_t32_base, __nv_bfloat16* dst_bf16,
    int tn_start, int n_tiles, int tn, int K, int n_sb, cudaStream_t stream)
{
    dim3 grid(tn >> 5, n_sb);
    ggml_iq_t32_to_bf16_kernel<TYPE><<<grid, 256, 0, stream>>>(w_t32_base, dst_bf16, tn_start, n_tiles, K, n_sb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE, bool T32 = false>
void launch_iq_q8in_gate_up_silu_dispatch(
    const void* W_gate, const void* W_up,
    const int8_t* x_i8, const float* x_scale,
    int8_t* y_i8, float* y_scale,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    dim3 grid(N / 64, (M + 63) / 64);
    ggml_linear_iq_bm64_bn64_bk128_q8in_gfx11_kernel<TYPE, true, T32><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
        x_i8, x_scale, nullptr, y_i8, y_scale, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

bool supports_iq_linear_q8_in(uint32_t type) {
    if ((std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):
        case uint32_t(GgmlType::IQ3_XXS):
        case uint32_t(GgmlType::IQ2_XXS):
        case uint32_t(GgmlType::IQ2_XS):
        case uint32_t(GgmlType::IQ2_S):
        case uint32_t(GgmlType::IQ4_XS):
        case uint32_t(GgmlType::Q3_K):
        case uint32_t(GgmlType::IQ1_S):
        case uint32_t(GgmlType::IQ1_M):
        case uint32_t(GgmlType::Q8_0):
        case uint32_t(GgmlType::Q2_K):
        case uint32_t(GgmlType::Q2_0):
            return true;
        default:
            return false;
    }
}

bool launch_ggml_iq_linear_q8_in(
    uint32_t type, const void* W_dev,
    const int8_t* x_i8, const float* x_scale,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || (K & 255) != 0 || !supports_iq_linear_q8_in(type)) {
        return false;
    }
    if (M > 16) {
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ3_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_XS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ4_XS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q3_K)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ1_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ1_M)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q8_0)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q2_K)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q2_0)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            default: return false;
        }
    }
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ3_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_XS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ4_XS)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q3_K)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ1_S)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ1_M)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q8_0)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q2_K)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q2_0)>(W_dev, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        default: return false;
    }
}

bool launch_ggml_iq_t32_linear_q8_in(
    uint32_t type, const void* W_t32,
    const int8_t* x_i8, const float* x_scale,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || (N & 31) != 0 || (K & 255) != 0 || !supports_iq_linear_q8_in(type)) {
        return false;
    }
    if (M > 16) {
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ3_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ3_XXS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_XXS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_XS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ2_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ4_XS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q3_K), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ1_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::IQ1_M), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q8_0), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q2_K), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_prefill_dispatch<uint32_t(GgmlType::Q2_0), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            default: return false;
        }
    }
    if (std::getenv("NEFON_NO_IQ_T32_W8") == nullptr && ((reinterpret_cast<uintptr_t>(W_t32) & 15u) == 0)) {
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ3_S)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ2_XS)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ2_S)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ4_XS)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q3_K):    launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::Q3_K)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ1_S)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::IQ1_M)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q8_0):    launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::Q8_0)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_K):    launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::Q2_K)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            case uint32_t(GgmlType::Q2_0):    launch_iq_t32_w8_linear_dispatch<uint32_t(GgmlType::Q2_0)>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
            default: return false;
        }
    }
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ3_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ3_XXS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_XXS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_XS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ2_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ4_XS), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q3_K), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ1_S), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_dispatch<uint32_t(GgmlType::IQ1_M), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q8_0), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q2_K), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_dispatch<uint32_t(GgmlType::Q2_0), true>(W_t32, x_i8, x_scale, y_f32, M, N, K, stream); return true;
        default: return false;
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

// 128-byte LDS sign-mask table mapping 4 sign bits -> two BF16x2 sign-bit XOR masks.
struct IqBf16SignLut {
    uint2 tbl[16];
    __device__ __forceinline__ void load(int tid) {
        if (tid < 16) {
            const uint32_t mx = ((tid & 1) ? 0x00008000u : 0u) | ((tid & 2) ? 0x80000000u : 0u);
            const uint32_t my = ((tid & 4) ? 0x00008000u : 0u) | ((tid & 8) ? 0x80000000u : 0u);
            tbl[tid] = make_uint2(mx, my);
        }
    }
};

// Pack an 8-element IQ2 grid entry (all bytes in {8, 25, 43} -> (b >> 4) in {0, 1, 2}) into uint16_t:
// pair p (0..3) stores even index at bits (2*p..2*p+1) and odd index at bits (8+2*p..8+2*p+1).
__device__ __forceinline__ uint16_t iq_pack_iq2_u64_to_2b(uint64_t g64) {
    uint32_t w = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t q0 = uint32_t((g64 >> (16 * p + 0)) >> 4) & 3u;
        const uint32_t q1 = uint32_t((g64 >> (16 * p + 8)) >> 4) & 3u;
        w |= (q0 << (2 * p)) | (q1 << (8 + 2 * p));
    }
    return static_cast<uint16_t>(w);
}

// Compact per-CTA LDS grid LUT for BF16 WMMA prefill (<= 2 KiB per type so even dual-LUT
// gate+up pairs stay <= 41,088 B total LDS = 3 CTAs/WGP on RDNA3/3.5).
template <uint32_t TYPE>
struct IqBf16LdsLut {
    static constexpr bool HAS_LUT = false;
    uint32_t tbl[1];
    __device__ __forceinline__ void load(int) {}
};
template <> struct IqBf16LdsLut<uint32_t(GgmlType::IQ3_XXS)> {
    static constexpr bool HAS_LUT = true;
    uint32_t tbl[256];
    __device__ __forceinline__ void load(int tid) { tbl[tid] = d_iq3xxs_grid[tid]; }
};
template <> struct IqBf16LdsLut<uint32_t(GgmlType::IQ3_S)> {
    static constexpr bool HAS_LUT = true;
    uint32_t tbl[512];
    __device__ __forceinline__ void load(int tid) {
        tbl[tid]       = d_iq3s_grid[tid];
        tbl[tid + 256] = d_iq3s_grid[tid + 256];
    }
};
template <> struct IqBf16LdsLut<uint32_t(GgmlType::IQ2_XXS)> {
    static constexpr bool HAS_LUT = true;
    uint16_t tbl[256];
    __device__ __forceinline__ void load(int tid) {
        tbl[tid] = iq_pack_iq2_u64_to_2b(d_iq2xxs_grid[tid]);
    }
};
template <> struct IqBf16LdsLut<uint32_t(GgmlType::IQ2_XS)> {
    static constexpr bool HAS_LUT = true;
    uint16_t tbl[512];
    __device__ __forceinline__ void load(int tid) {
        tbl[tid]       = iq_pack_iq2_u64_to_2b(d_iq2xs_grid[tid]);
        tbl[tid + 256] = iq_pack_iq2_u64_to_2b(d_iq2xs_grid[tid + 256]);
    }
};
template <> struct IqBf16LdsLut<uint32_t(GgmlType::IQ2_S)> {
    static constexpr bool HAS_LUT = true;
    uint16_t tbl[1024];
    __device__ __forceinline__ void load(int tid) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tbl[tid + k * 256] = iq_pack_iq2_u64_to_2b(d_iq2s_grid[tid + k * 256]);
        }
    }
};

template <uint32_t TYPE>
__device__ __forceinline__ void dequant_iq_group32_to_bf16_lds(
    const uint8_t* __restrict__ tile_sb, int r, int g, __nv_bfloat16* __restrict__ dst32,
    const IqBf16LdsLut<TYPE>* lut, const IqBf16SignLut* sign_lut)
{
    uint4* dst = reinterpret_cast<uint4*>(dst32);
    const int gr = g * 32 + r;
    if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_sb) + r));
        const uint2 q2 = iq_nt_load_u2(tile_sb + 64 + gr * 8);
        const uint32_t aux32 = iq_nt_load_u32(tile_sb + 2112 + gr * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t qw = (l < 2) ? q2.x : q2.y;
            const int sh = (l & 1) * 16;
            const uint32_t g1 = lut->tbl[(qw >> sh) & 0xFFu];
            const uint32_t g2 = lut->tbl[(qw >> (sh + 8)) & 0xFFu];
            const uint2 m0 = sign_lut->tbl[signs & 15u];
            const uint2 m1 = sign_lut->tbl[signs >> 4];
            uint4 u;
            u.x = iq_f2_to_bf16x2_fast(float(uint8_t(g1)) * db,        float(uint8_t(g1 >> 8)) * db)  ^ m0.x;
            u.y = iq_f2_to_bf16x2_fast(float(uint8_t(g1 >> 16)) * db,  float(uint8_t(g1 >> 24)) * db) ^ m0.y;
            u.z = iq_f2_to_bf16x2_fast(float(uint8_t(g2)) * db,        float(uint8_t(g2 >> 8)) * db)  ^ m1.x;
            u.w = iq_f2_to_bf16x2_fast(float(uint8_t(g2 >> 16)) * db,  float(uint8_t(g2 >> 24)) * db) ^ m1.y;
            dst[l] = u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_sb) + r));
        const uint32_t sc_w = __ldg(reinterpret_cast<const uint32_t*>(tile_sb + 64) + r);
        const float db = d * float(1 + 2 * int((sc_w >> (4 * g)) & 0x0Fu));
        const uint2 q2 = iq_nt_load_u2(tile_sb + 192 + gr * 8);
        const uint32_t sg4 = iq_nt_load_u32(tile_sb + 2240 + gr * 4);
        const uint32_t qh_b = uint32_t(tile_sb[3264 + gr]);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? q2.x : q2.y;
            const int sh = (l & 1) * 16;
            const uint32_t idx1 = ((qw >> sh) & 0xFFu) | ((qh_b << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = ((qw >> (sh + 8)) & 0xFFu) | ((qh_b << (7 - 2 * l)) & 256u);
            const uint32_t g1 = lut->tbl[idx1];
            const uint32_t g2 = lut->tbl[idx2];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint2 m0 = sign_lut->tbl[sg & 15u];
            const uint2 m1 = sign_lut->tbl[sg >> 4];
            uint4 u;
            u.x = iq_f2_to_bf16x2_fast(float(uint8_t(g1)) * db,        float(uint8_t(g1 >> 8)) * db)  ^ m0.x;
            u.y = iq_f2_to_bf16x2_fast(float(uint8_t(g1 >> 16)) * db,  float(uint8_t(g1 >> 24)) * db) ^ m0.y;
            u.z = iq_f2_to_bf16x2_fast(float(uint8_t(g2)) * db,        float(uint8_t(g2 >> 8)) * db)  ^ m1.x;
            u.w = iq_f2_to_bf16x2_fast(float(uint8_t(g2 >> 16)) * db,  float(uint8_t(g2 >> 24)) * db) ^ m1.y;
            dst[l] = u;
        }
#if defined(__HIP_PLATFORM_AMD__)
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_sb) + r));
        const uint2 qs_sg = iq_nt_load_u2(tile_sb + 64 + gr * 8);
        const uint16_t hs = reinterpret_cast<const uint16_t*>(tile_sb + 2112)[gr];
        const uint32_t qh_b = uint32_t(hs & 0xFFu);
        const uint32_t sc_b = uint32_t(hs >> 8);
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        const uint32_t L0_lo = iq_f2_to_bf16x2_fast(db0 * 8.0f, db0 * 25.0f);
        const uint32_t L0_hi = iq_f2_to_bf16x2_fast(db0 * 43.0f, 0.0f);
        const uint32_t L1_lo = iq_f2_to_bf16x2_fast(db1 * 8.0f, db1 * 25.0f);
        const uint32_t L1_hi = iq_f2_to_bf16x2_fast(db1 * 43.0f, 0.0f);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs_sg.x >> (8 * l)) & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x300u);
            const uint32_t c16 = uint32_t(lut->tbl[idx]);
            const uint32_t sg = (qs_sg.y >> (8 * l)) & 0xFFu;
            const uint2 m0 = sign_lut->tbl[sg & 15u];
            const uint2 m1 = sign_lut->tbl[sg >> 4];
            const uint32_t Llo = (l < 2) ? L0_lo : L1_lo;
            const uint32_t Lhi = (l < 2) ? L0_hi : L1_hi;
            auto mk_sel = [&](int sh) -> uint32_t {
                const uint32_t t = c16 >> sh;
                return (((t & 3u) | ((t & 0x300u) << 8)) * 0x0202u) + 0x01000100u;
            };
            uint4 u;
            u.x = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(0)) ^ m0.x;
            u.y = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(2)) ^ m0.y;
            u.z = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(4)) ^ m1.x;
            u.w = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(6)) ^ m1.y;
            dst[l] = u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_sb) + r));
        const uint2 qv = iq_nt_load_u2(tile_sb + 64 + gr * 8);
        const uint8_t sc_b = tile_sb[2112 + gr];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        const uint32_t L0_lo = iq_f2_to_bf16x2_fast(db0 * 8.0f, db0 * 25.0f);
        const uint32_t L0_hi = iq_f2_to_bf16x2_fast(db0 * 43.0f, 0.0f);
        const uint32_t L1_lo = iq_f2_to_bf16x2_fast(db1 * 8.0f, db1 * 25.0f);
        const uint32_t L1_hi = iq_f2_to_bf16x2_fast(db1 * 43.0f, 0.0f);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qv.x : qv.y;
            const uint16_t q16 = uint16_t((qw >> ((l & 1) * 16)) & 0xFFFFu);
            const uint32_t c16 = uint32_t(lut->tbl[q16 & 511u]);
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            const uint2 m0 = sign_lut->tbl[sg & 15u];
            const uint2 m1 = sign_lut->tbl[sg >> 4];
            const uint32_t Llo = (l < 2) ? L0_lo : L1_lo;
            const uint32_t Lhi = (l < 2) ? L0_hi : L1_hi;
            auto mk_sel = [&](int sh) -> uint32_t {
                const uint32_t t = c16 >> sh;
                return (((t & 3u) | ((t & 0x300u) << 8)) * 0x0202u) + 0x01000100u;
            };
            uint4 u;
            u.x = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(0)) ^ m0.x;
            u.y = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(2)) ^ m0.y;
            u.z = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(4)) ^ m1.x;
            u.w = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(6)) ^ m1.y;
            dst[l] = u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const float d = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_sb) + r));
        const uint2 aux = iq_nt_load_u2(tile_sb + 64 + gr * 8);
        const float db = d * (0.5f + float(aux.y >> 28)) * 0.25f;
        const uint32_t Llo = iq_f2_to_bf16x2_fast(db * 8.0f, db * 25.0f);
        const uint32_t Lhi = iq_f2_to_bf16x2_fast(db * 43.0f, 0.0f);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c16 = uint32_t(lut->tbl[(aux.x >> (8 * l)) & 0xFFu]);
            const uint32_t sg = ksigns_parity((aux.y >> (7 * l)) & 127u);
            const uint2 m0 = sign_lut->tbl[sg & 15u];
            const uint2 m1 = sign_lut->tbl[sg >> 4];
            auto mk_sel = [&](int sh) -> uint32_t {
                const uint32_t t = c16 >> sh;
                return (((t & 3u) | ((t & 0x300u) << 8)) * 0x0202u) + 0x01000100u;
            };
            uint4 u;
            u.x = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(0)) ^ m0.x;
            u.y = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(2)) ^ m0.y;
            u.z = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(4)) ^ m1.x;
            u.w = __builtin_amdgcn_perm(Lhi, Llo, mk_sel(6)) ^ m1.y;
            dst[l] = u;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(tile_sb) + r);
        const float d    = fp16_bits_to_f32(uint16_t(dd & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(dd >> 16));
        const uint16_t scp = reinterpret_cast<const uint16_t*>(tile_sb + 128)[gr];
        const uint32_t sc0 = uint32_t(scp & 0xFFu);
        const uint32_t sc1 = uint32_t(scp >> 8);
        const float db0 = d * float(sc0 & 0x0Fu), dm0 = dmin * float(sc0 >> 4);
        const float db1 = d * float(sc1 & 0x0Fu), dm1 = dmin * float(sc1 >> 4);
        const uint2 ql = iq_nt_load_u2(tile_sb + 640 + gr * 8);
        auto do_half = [&](uint32_t qlw, float db, float dm, int out_base) {
            const uint32_t L01 = iq_f2_to_bf16x2_fast(-dm, db - dm);
            const uint32_t L23 = iq_f2_to_bf16x2_fast(fmaf(2.0f, db, -dm), fmaf(3.0f, db, -dm));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t w0 = (qlw >> (4 * p))     & 0x03030303u;
                const uint32_t w1 = (qlw >> (4 * p + 2)) & 0x03030303u;
                const uint32_t s0a = ((w0 & 0x00000003u) | ((w0 & 0x00000300u) << 8)) * 0x0202u + 0x01000100u;
                const uint32_t s0b = (((w0 >> 16) & 0x3u) | ((w0 >> 8) & 0x00030000u)) * 0x0202u + 0x01000100u;
                const uint32_t s1a = ((w1 & 0x00000003u) | ((w1 & 0x00000300u) << 8)) * 0x0202u + 0x01000100u;
                const uint32_t s1b = (((w1 >> 16) & 0x3u) | ((w1 >> 8) & 0x00030000u)) * 0x0202u + 0x01000100u;
                uint4 u;
                u.x = __builtin_amdgcn_perm(L23, L01, s0a);
                u.y = __builtin_amdgcn_perm(L23, L01, s0b);
                u.z = __builtin_amdgcn_perm(L23, L01, s1a);
                u.w = __builtin_amdgcn_perm(L23, L01, s1b);
                dst[out_base + p] = u;
            }
        };
        do_half(ql.x, db0, dm0, 0);
        do_half(ql.y, db1, dm1, 2);
#endif
    } else {
        uint32_t q_u32[8];
        float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
        dequant_iq_t32_soa_group32<TYPE, false>(tile_sb, r, g, nullptr, reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
        constexpr bool HAS_MIN = (TYPE == uint32_t(GgmlType::Q2_K));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t w0 = q_u32[2 * p + 0];
            const uint32_t w1 = q_u32[2 * p + 1];
            uint4 u;
            u.x = iq_f2_to_bf16x2_fast(float(int8_t(w0 & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f),
                                       float(int8_t((w0 >> 8) & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f));
            u.y = iq_f2_to_bf16x2_fast(float(int8_t((w0 >> 16) & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f),
                                       float(int8_t(w0 >> 24)) * db0 - (HAS_MIN ? dm0 : 0.0f));
            u.z = iq_f2_to_bf16x2_fast(float(int8_t(w1 & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f),
                                       float(int8_t((w1 >> 8) & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f));
            u.w = iq_f2_to_bf16x2_fast(float(int8_t((w1 >> 16) & 0xFFu)) * db0 - (HAS_MIN ? dm0 : 0.0f),
                                       float(int8_t(w1 >> 24)) * db0 - (HAS_MIN ? dm0 : 0.0f));
            dst[p] = u;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t w0 = q_u32[4 + 2 * p + 0];
            const uint32_t w1 = q_u32[4 + 2 * p + 1];
            uint4 u;
            u.x = iq_f2_to_bf16x2_fast(float(int8_t(w0 & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f),
                                       float(int8_t((w0 >> 8) & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f));
            u.y = iq_f2_to_bf16x2_fast(float(int8_t((w0 >> 16) & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f),
                                       float(int8_t(w0 >> 24)) * db1 - (HAS_MIN ? dm1 : 0.0f));
            u.z = iq_f2_to_bf16x2_fast(float(int8_t(w1 & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f),
                                       float(int8_t((w1 >> 8) & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f));
            u.w = iq_f2_to_bf16x2_fast(float(int8_t((w1 >> 16) & 0xFFu)) * db1 - (HAS_MIN ? dm1 : 0.0f),
                                       float(int8_t(w1 >> 24)) * db1 - (HAS_MIN ? dm1 : 0.0f));
            dst[2 + p] = u;
        }
    }
}

template <uint32_t TYPE>
constexpr size_t iq_t32_sb_bytes_ct() {
    if constexpr (TYPE == uint32_t(GgmlType::IQ3_S))   return 110;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) return 98;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) return 66;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS))  return 74;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S))   return 82;
    else if constexpr (TYPE == uint32_t(GgmlType::Q3_K))    return 110;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ1_S))   return 50;
    else if constexpr (TYPE == uint32_t(GgmlType::IQ1_M))   return 56;
    else if constexpr (TYPE == uint32_t(GgmlType::Q8_0))    return 272;
    else if constexpr (TYPE == uint32_t(GgmlType::Q2_K))    return 84;
    else if constexpr (TYPE == uint32_t(GgmlType::Q2_0))    return 72;
    else return 136; // IQ4_XS
}

// Fused on-the-fly IQ_T32 BF16 WMMA prefill (BM=64, BN=128, BK=64, zero HBM weight expansion):
// Optimal for small/medium prefill chunks (17 <= M <= 96); 256 threads = 128 rows x 2 groups of 32.
// Optional SPLIT_K=true (gridDim.z=2) doubles CU occupancy on narrow-N layers (wo, ffn_down) for discrete RDNA3/4.
template <uint32_t TYPE, bool SPLIT_K = false>
__global__ __launch_bounds__(256)
void ggml_linear_iq_t32_bm64_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    constexpr size_t SB_BYTES = iq_t32_sb_bytes_ct<TYPE>();
    constexpr int K_STRIDE = 72;
    alignas(16) __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_B[128][K_STRIDE];
    __shared__ IqBf16LdsLut<TYPE> s_lut;
    __shared__ IqBf16SignLut s_sign;

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 64;
    const int cta_n = tile_n * 128;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp >> 1; // 0..3
    const int wn = warp & 1;  // 0..1

    if constexpr (IqBf16LdsLut<TYPE>::HAS_LUT) {
        s_lut.load(tid);
        s_sign.load(tid);
        __syncthreads();
    }

    const int r_in = tid & 31;
    const int t_off = (tid >> 5) & 3;
    const int load_g = tid >> 7;
    const int row_b = t_off * 32 + r_in;
    const int n_sb = K >> 8;
    const int n_t32 = N >> 5;
    const int t32_b = min((cta_n >> 5) + t_off, n_t32 - 1);

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    const int total_steps = K >> 6;
    const int sid = SPLIT_K ? int(blockIdx.z) : 0;
    const int ns = SPLIT_K ? int(gridDim.z) : 1;
    const int s0 = SPLIT_K ? ((sid * total_steps) / ns) : 0;
    const int s1 = SPLIT_K ? (((sid + 1) * total_steps) / ns) : total_steps;

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int s = s0; s < s1; ++s) {
        const int sb = s >> 2;
        const int g = ((s & 3) << 1) + load_g;
        const uint8_t* tile_sb = W_t32 + iq_t32_tile_index(t32_b, sb, n_t32, n_sb) * (32 * SB_BYTES);
        dequant_iq_group32_to_bf16_lds<TYPE>(tile_sb, r_in, g, &s_B[row_b][load_g * 32], &s_lut, &s_sign);
        const int k8 = (s << 3) + a_k8;
        const uint4 xa0 = x_row0[k8];
        const uint4 xa1 = x_row1[k8];
        *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])      = xa0;
        *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
        iq_lds_barrier();

        if (cta_m + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                acc3 = wmma_bf16_16x16x16(a, b3, acc3);
            }
        }
        iq_lds_barrier();
    }

    const int n0 = cta_n + wn * 64 + l16;
    if constexpr (!SPLIT_K) {
        if (Y_bf16 != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = cta_m + wm * 16 + 2 * i + hi;
                if (m < M) {
                    __nv_bfloat16* yr = Y_bf16 + size_t(m) * size_t(N);
                    if (n0 +  0 < N) yr[n0 +  0] = __float2bfloat16(acc0[i]);
                    if (n0 + 16 < N) yr[n0 + 16] = __float2bfloat16(acc1[i]);
                    if (n0 + 32 < N) yr[n0 + 32] = __float2bfloat16(acc2[i]);
                    if (n0 + 48 < N) yr[n0 + 48] = __float2bfloat16(acc3[i]);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = cta_m + wm * 16 + 2 * i + hi;
        if (m < M) {
            float* yr = Y_f32 + size_t(m) * size_t(N);
            if constexpr (SPLIT_K) {
                if (n0 +  0 < N) atomicAdd(&yr[n0 +  0], acc0[i]);
                if (n0 + 16 < N) atomicAdd(&yr[n0 + 16], acc1[i]);
                if (n0 + 32 < N) atomicAdd(&yr[n0 + 32], acc2[i]);
                if (n0 + 48 < N) atomicAdd(&yr[n0 + 48], acc3[i]);
            } else {
                if (n0 +  0 < N) yr[n0 +  0] = acc0[i];
                if (n0 + 16 < N) yr[n0 + 16] = acc1[i];
                if (n0 + 32 < N) yr[n0 + 32] = acc2[i];
                if (n0 + 48 < N) yr[n0 + 48] = acc3[i];
            }
        }
    }
}

// Fused on-the-fly IQ_T32 BF16 WMMA prefill (BM=128, BN=128, BK=64, zero HBM weight expansion):
// Optimal for large prefill chunks (M > 96): halves HBM weight re-reads vs BM64, hits 85-95 TFLOPS on RX 7900 XTX.
// Optional SPLIT_K=true (gridDim.z=2) eliminates the 208-CTA tail wave on narrow-N projections (ffn_down, qkv).
template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(256)
#if defined(__HIP_PLATFORM_AMD__)
__attribute__((amdgpu_waves_per_eu(6, 16)))
#endif
void ggml_linear_iq_t32_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    constexpr size_t SB_BYTES = iq_t32_sb_bytes_ct<TYPE>();
    constexpr int K_STRIDE = 72;
    alignas(16) __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_B[128][K_STRIDE];
    __shared__ IqBf16LdsLut<TYPE> s_lut;
    __shared__ IqBf16SignLut s_sign;

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 128;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp >> 1; // 0..3 (32M each)
    const int wn = warp & 1;  // 0..1 (64N each)

    if constexpr (IqBf16LdsLut<TYPE>::HAS_LUT) {
        s_lut.load(tid);
        s_sign.load(tid);
        __syncthreads();
    }

    const int r_in = tid & 31;
    const int t_off = (tid >> 5) & 3;
    const int load_g = tid >> 7;
    const int row_b = t_off * 32 + r_in;
    const int n_sb = K >> 8;
    const int n_t32 = N >> 5;
    const int t32_b = min((cta_n >> 5) + t_off, n_t32 - 1);

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* xr0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +  0 + a_r0, M - 1)) * size_t(K));
    const uint4* xr1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* xr2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* xr3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    const int total_steps = K >> 6;
    const int sid = SPLIT_K ? int(blockIdx.z) : 0;
    const int ns = SPLIT_K ? int(gridDim.z) : 1;
    const int s0 = SPLIT_K ? ((sid * total_steps) / ns) : 0;
    const int s1 = SPLIT_K ? (((sid + 1) * total_steps) / ns) : total_steps;

    wmma_f32x8_t a0[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t a1[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    for (int s = s0; s < s1; ++s) {
        const int sb = s >> 2;
        const int g = ((s & 3) << 1) + load_g;
        const uint8_t* tile_sb = W_t32 + iq_t32_tile_index(t32_b, sb, n_t32, n_sb) * (32 * SB_BYTES);
        dequant_iq_group32_to_bf16_lds<TYPE>(tile_sb, r_in, g, &s_B[row_b][load_g * 32], &s_lut, &s_sign);
        const int k8 = (s << 3) + a_k8;
        const uint4 xa0 = xr0[k8];
        const uint4 xa1 = xr1[k8];
        const uint4 xa2 = xr2[k8];
        const uint4 xa3 = xr3[k8];
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
        *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
        *reinterpret_cast<uint4*>(&s_A[64 + a_r0][a_k8 * 8]) = xa2;
        *reinterpret_cast<uint4*>(&s_A[96 + a_r0][a_k8 * 8]) = xa3;
        iq_lds_barrier();

        if (cta_m + wm * 32 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t ma0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t ma1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t mb0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t mb1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t mb2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                const wmma_bf16x16_t mb3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                a0[0] = wmma_bf16_16x16x16(ma0, mb0, a0[0]);
                a1[0] = wmma_bf16_16x16x16(ma1, mb0, a1[0]);
                a0[1] = wmma_bf16_16x16x16(ma0, mb1, a0[1]);
                a1[1] = wmma_bf16_16x16x16(ma1, mb1, a1[1]);
                a0[2] = wmma_bf16_16x16x16(ma0, mb2, a0[2]);
                a1[2] = wmma_bf16_16x16x16(ma1, mb2, a1[2]);
                a0[3] = wmma_bf16_16x16x16(ma0, mb3, a0[3]);
                a1[3] = wmma_bf16_16x16x16(ma1, mb3, a1[3]);
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
        iq_lds_barrier();
    }

    const int n0 = cta_n + wn * 64 + l16;
    if constexpr (!SPLIT_K) {
        if (Y_bf16 != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
                const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
                if (m0 < M) {
                    __nv_bfloat16* yr = Y_bf16 + size_t(m0) * size_t(N);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) yr[n0 + ni * 16] = __float2bfloat16(a0[ni][i]);
                }
                if (m1 < M) {
                    __nv_bfloat16* yr = Y_bf16 + size_t(m1) * size_t(N);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) yr[n0 + ni * 16] = __float2bfloat16(a1[ni][i]);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            float* yr = Y_f32 + size_t(m0) * size_t(N);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) {
                if constexpr (SPLIT_K) atomicAdd(&yr[n0 + ni * 16], a0[ni][i]);
                else yr[n0 + ni * 16] = a0[ni][i];
            }
        }
        if (m1 < M) {
            float* yr = Y_f32 + size_t(m1) * size_t(N);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) {
                if constexpr (SPLIT_K) atomicAdd(&yr[n0 + ni * 16], a1[ni][i]);
                else yr[n0 + ni * 16] = a1[ni][i];
            }
        }
    }
}

// Runtime-type warp-uniform helper for fused mixed-type IQ_T32 BF16 WMMA prefill kernels.
// Hoists the 32x FP32->BF16 RNE conversion + 4x uint4 LDS store out of the 12-way switch so the
// compiled kernel stays well under RDNA3/3.5's 32 KiB L0 instruction cache.
__device__ __forceinline__ void dequant_iq_group32_to_bf16_lds_rt(
    uint32_t type, const uint8_t* W_t32, int t32_b, int sb, int n_t32, int n_sb, int r_in, int g, __nv_bfloat16* dst32)
{
    uint32_t q_u32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float db0 = 0.0f, db1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr size_t SB_BYTES = iq_t32_sb_bytes_ct<T>();
        const uint8_t* tile_sb = W_t32 + iq_t32_tile_index(t32_b, sb, n_t32, n_sb) * (32 * SB_BYTES);
        dequant_iq_t32_soa_group32<T, false>(tile_sb, r_in, g, nullptr, reinterpret_cast<int8_t*>(q_u32), db0, db1, dm0, dm1);
    };
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ3_S)>{});   break;
        case uint32_t(GgmlType::IQ3_XXS): run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ3_XXS)>{}); break;
        case uint32_t(GgmlType::IQ2_XXS): run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ2_XXS)>{}); break;
        case uint32_t(GgmlType::IQ2_XS):  run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ2_XS)>{});  break;
        case uint32_t(GgmlType::IQ2_S):   run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ2_S)>{});   break;
        case uint32_t(GgmlType::IQ4_XS):  run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ4_XS)>{});  break;
        case uint32_t(GgmlType::Q3_K):    run(std::integral_constant<uint32_t, uint32_t(GgmlType::Q3_K)>{});    break;
        case uint32_t(GgmlType::IQ1_S):   run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ1_S)>{});   break;
        case uint32_t(GgmlType::IQ1_M):   run(std::integral_constant<uint32_t, uint32_t(GgmlType::IQ1_M)>{});   break;
        case uint32_t(GgmlType::Q8_0):    run(std::integral_constant<uint32_t, uint32_t(GgmlType::Q8_0)>{});    break;
        case uint32_t(GgmlType::Q2_K):    run(std::integral_constant<uint32_t, uint32_t(GgmlType::Q2_K)>{});    break;
        case uint32_t(GgmlType::Q2_0):    run(std::integral_constant<uint32_t, uint32_t(GgmlType::Q2_0)>{});    break;
        default: break;
    }
    uint4* dst = reinterpret_cast<uint4*>(dst32);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t w0 = q_u32[2 * p + 0];
        const uint32_t w1 = q_u32[2 * p + 1];
        uint4 u;
        u.x = iq_f2_to_bf16x2_fast(fmaf(float(int8_t(w0 & 0xFFu)), db0, -dm0),
                                   fmaf(float(int8_t((w0 >> 8) & 0xFFu)), db0, -dm0));
        u.y = iq_f2_to_bf16x2_fast(fmaf(float(int8_t((w0 >> 16) & 0xFFu)), db0, -dm0),
                                   fmaf(float(int8_t(w0 >> 24)), db0, -dm0));
        u.z = iq_f2_to_bf16x2_fast(fmaf(float(int8_t(w1 & 0xFFu)), db0, -dm0),
                                   fmaf(float(int8_t((w1 >> 8) & 0xFFu)), db0, -dm0));
        u.w = iq_f2_to_bf16x2_fast(fmaf(float(int8_t((w1 >> 16) & 0xFFu)), db0, -dm0),
                                   fmaf(float(int8_t(w1 >> 24)), db0, -dm0));
        dst[p] = u;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t w0 = q_u32[4 + 2 * p + 0];
        const uint32_t w1 = q_u32[4 + 2 * p + 1];
        uint4 u;
        u.x = iq_f2_to_bf16x2_fast(fmaf(float(int8_t(w0 & 0xFFu)), db1, -dm1),
                                   fmaf(float(int8_t((w0 >> 8) & 0xFFu)), db1, -dm1));
        u.y = iq_f2_to_bf16x2_fast(fmaf(float(int8_t((w0 >> 16) & 0xFFu)), db1, -dm1),
                                   fmaf(float(int8_t(w0 >> 24)), db1, -dm1));
        u.z = iq_f2_to_bf16x2_fast(fmaf(float(int8_t(w1 & 0xFFu)), db1, -dm1),
                                   fmaf(float(int8_t((w1 >> 8) & 0xFFu)), db1, -dm1));
        u.w = iq_f2_to_bf16x2_fast(fmaf(float(int8_t((w1 >> 16) & 0xFFu)), db1, -dm1),
                                   fmaf(float(int8_t(w1 >> 24)), db1, -dm1));
        dst[2 + p] = u;
    }
}

// Single-body mixed-type IQ_T32 quad BF16 WMMA prefill (BM=64 or BM=128, BN=128, BK=64):
// Static LDS + __forceinline__ warp-uniform dequant avoids AMDGPU __noinline__ ABI scratch spills.
template <int BM>
__global__ __launch_bounds__(256)
void ggml_linear_iq_t32_mixed_quad_wmma_bf16_gfx11_kernel(
    uint32_t t0, const uint8_t* __restrict__ W0,
    uint32_t t1, const uint8_t* __restrict__ W1,
    uint32_t t2, const uint8_t* __restrict__ W2,
    uint32_t t3, const uint8_t* __restrict__ W3,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0, float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K, int group_m = 4)
{
    constexpr int K_STRIDE = 72;
    alignas(16) __shared__ __nv_bfloat16 s_A[BM][K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    int tile_m, gx;
    ggml_swizzle_cta_mn(group_m, tile_m, gx);
    const int cta_m = tile_m * BM;

    const int b0 = N0 >> 7;
    const int b1 = N1 >> 7;
    const int b2 = N2 >> 7;
    uint32_t my_type;
    const uint8_t* W_t32;
    float* Y_f32;
    int N;
    if (gx < b0) {
        my_type = t0; W_t32 = W0; Y_f32 = Y0; N = N0;
    } else if ((gx -= b0) < b1) {
        my_type = t1; W_t32 = W1; Y_f32 = Y1; N = N1;
    } else if ((gx -= b1) < b2) {
        my_type = t2; W_t32 = W2; Y_f32 = Y2; N = N2;
    } else {
        gx -= b2;
        my_type = t3; W_t32 = W3; Y_f32 = Y3; N = N3;
    }
    const int cta_n = gx * 128;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    const int r_in = tid & 31;
    const int t_off = (tid >> 5) & 3;
    const int load_g = tid >> 7;
    const int row_b = t_off * 32 + r_in;
    const int n_sb = K >> 8;
    const int n_t32 = N >> 5;
    const int t32_b = min((cta_n >> 5) + t_off, n_t32 - 1);

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* xr0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +  0 + a_r0, M - 1)) * size_t(K));
    const uint4* xr1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* xr2 = (BM == 128) ? reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K)) : nullptr;
    const uint4* xr3 = (BM == 128) ? reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K)) : nullptr;

    wmma_f32x8_t a0[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t a1[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    const int total_steps = K >> 6;
    for (int s = 0; s < total_steps; ++s) {
        const int sb = s >> 2;
        const int g = ((s & 3) << 1) + load_g;
        dequant_iq_group32_to_bf16_lds_rt(my_type, W_t32, t32_b, sb, n_t32, n_sb, r_in, g, &s_B[row_b][load_g * 32]);
        const int k8 = (s << 3) + a_k8;
        const uint4 xa0 = xr0[k8];
        const uint4 xa1 = xr1[k8];
        if constexpr (BM == 128) {
            const uint4 xa2 = xr2[k8];
            const uint4 xa3 = xr3[k8];
#if defined(__HIP_PLATFORM_AMD__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
            *reinterpret_cast<uint4*>(&s_A[64 + a_r0][a_k8 * 8]) = xa2;
            *reinterpret_cast<uint4*>(&s_A[96 + a_r0][a_k8 * 8]) = xa3;
        } else {
            *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
        }
        iq_lds_barrier();

        if constexpr (BM == 64) {
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t ma = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const wmma_bf16x16_t mb = ld_bf16x16_wmma(&s_B[wn * 64 + ni * 16 + l16][ks * 16]);
                        a0[ni] = wmma_bf16_16x16x16(ma, mb, a0[ni]);
                    }
                }
            }
        } else {
            if (cta_m + wm * 32 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t ma0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t ma1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t mb0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t mb1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t mb2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t mb3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
#if defined(__HIP_PLATFORM_AMD__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    a0[0] = wmma_bf16_16x16x16(ma0, mb0, a0[0]);
                    a1[0] = wmma_bf16_16x16x16(ma1, mb0, a1[0]);
                    a0[1] = wmma_bf16_16x16x16(ma0, mb1, a0[1]);
                    a1[1] = wmma_bf16_16x16x16(ma1, mb1, a1[1]);
                    a0[2] = wmma_bf16_16x16x16(ma0, mb2, a0[2]);
                    a1[2] = wmma_bf16_16x16x16(ma1, mb2, a1[2]);
                    a0[3] = wmma_bf16_16x16x16(ma0, mb3, a0[3]);
                    a1[3] = wmma_bf16_16x16x16(ma1, mb3, a1[3]);
#if defined(__HIP_PLATFORM_AMD__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        iq_lds_barrier();
    }

    const int n0 = cta_n + wn * 64 + l16;
    if constexpr (BM == 64) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = cta_m + wm * 16 + 2 * i + hi;
            if (m < M) {
                float* yr = Y_f32 + size_t(m) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) yr[n0 + ni * 16] = a0[ni][i];
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
            const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
            if (m0 < M) {
                float* yr = Y_f32 + size_t(m0) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) yr[n0 + ni * 16] = a0[ni][i];
            }
            if (m1 < M) {
                float* yr = Y_f32 + size_t(m1) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) if (n0 + ni * 16 < N) yr[n0 + ni * 16] = a1[ni][i];
            }
        }
    }
}

// Fused single-pass mixed-type IQ_T32 gate + up + SiLU BF16 WMMA prefill (BM=64 or BM=128, BN=64, BK=64):
// Reads X_bf16 once per K-step, dequantizes W_gate (threads 0..127) and W_up (threads 128..255) in parallel,
// and writes only silu(gate)*up directly to Y_bf16. BM=64 halves VGPR accumulators and LDS (27 KiB) for M<=64.
template <int BM = 128>
__global__ __launch_bounds__(256)
#if defined(__HIP_PLATFORM_AMD__)
__attribute__((amdgpu_waves_per_eu(6, 16)))
#endif
void ggml_linear_iq_t32_bm_bn64_bk64_gate_up_silu_wmma_bf16_gfx11_kernel(
    uint32_t type_gate, const uint8_t* __restrict__ W_gate_t32,
    uint32_t type_up,   const uint8_t* __restrict__ W_up_t32,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    constexpr int K_STRIDE = 72;
    alignas(16) __shared__ __nv_bfloat16 s_A[BM][K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_B[128][K_STRIDE]; // [0..63] = gate, [64..127] = up

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * BM;
    const int cta_n = tile_n * 64;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp >> 1; // 0..3 (16M for BM=64, 32M for BM=128)
    const int wn = warp & 1;  // 0..1 (32N each)

#if defined(__HIP_PLATFORM_AMD__)
    const bool is_up = (__builtin_amdgcn_readfirstlane(tid) >= 128);
#else
    const bool is_up = (tid >= 128);
#endif
    const int tid_h = tid & 127;
    const int r_in = tid_h & 31;
    const int t_off = (tid_h >> 5) & 1;
    const int load_g = tid_h >> 6;       // 0..1
    const int row_b = t_off * 32 + r_in; // 0..63
    const int n_sb = K >> 8;
    const int n_t32 = N >> 5;
    const int t32_b = min((cta_n >> 5) + t_off, n_t32 - 1);
    const uint32_t my_type = is_up ? type_up : type_gate;
    const uint8_t* my_W = is_up ? W_up_t32 : W_gate_t32;
    const int sB_row = (is_up ? 64 : 0) + row_b;

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* xr0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +  0 + a_r0, M - 1)) * size_t(K));
    const uint4* xr1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* xr2 = (BM == 128) ? reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K)) : nullptr;
    const uint4* xr3 = (BM == 128) ? reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K)) : nullptr;

    wmma_f32x8_t ag0[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t ag1[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t au0[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t au1[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    const int total_steps = K >> 6;
    for (int s = 0; s < total_steps; ++s) {
        const int sb = s >> 2;
        const int g = ((s & 3) << 1) + load_g;
        dequant_iq_group32_to_bf16_lds_rt(my_type, my_W, t32_b, sb, n_t32, n_sb, r_in, g, &s_B[sB_row][load_g * 32]);
        const int k8 = (s << 3) + a_k8;
        const uint4 xa0 = xr0[k8];
        const uint4 xa1 = xr1[k8];
        if constexpr (BM == 128) {
            const uint4 xa2 = xr2[k8];
            const uint4 xa3 = xr3[k8];
#if defined(__HIP_PLATFORM_AMD__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
            *reinterpret_cast<uint4*>(&s_A[64 + a_r0][a_k8 * 8]) = xa2;
            *reinterpret_cast<uint4*>(&s_A[96 + a_r0][a_k8 * 8]) = xa3;
        } else {
            *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
        }
        iq_lds_barrier();

        if constexpr (BM == 64) {
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t ma0 = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const wmma_bf16x16_t mbg = ld_bf16x16_wmma(&s_B[     wn * 32 + ni * 16 + l16][ks * 16]);
                        const wmma_bf16x16_t mbu = ld_bf16x16_wmma(&s_B[64 + wn * 32 + ni * 16 + l16][ks * 16]);
                        ag0[ni] = wmma_bf16_16x16x16(ma0, mbg, ag0[ni]);
                        au0[ni] = wmma_bf16_16x16x16(ma0, mbu, au0[ni]);
                    }
                }
            }
        } else {
            if (cta_m + wm * 32 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t ma0  = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t ma1  = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t mbg0 = ld_bf16x16_wmma(&s_B[     wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t mbg1 = ld_bf16x16_wmma(&s_B[     wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t mbu0 = ld_bf16x16_wmma(&s_B[64 + wn * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t mbu1 = ld_bf16x16_wmma(&s_B[64 + wn * 32 + 16 + l16][ks * 16]);
#if defined(__HIP_PLATFORM_AMD__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    ag0[0] = wmma_bf16_16x16x16(ma0, mbg0, ag0[0]);
                    ag1[0] = wmma_bf16_16x16x16(ma1, mbg0, ag1[0]);
                    ag0[1] = wmma_bf16_16x16x16(ma0, mbg1, ag0[1]);
                    ag1[1] = wmma_bf16_16x16x16(ma1, mbg1, ag1[1]);
                    au0[0] = wmma_bf16_16x16x16(ma0, mbu0, au0[0]);
                    au1[0] = wmma_bf16_16x16x16(ma1, mbu0, au1[0]);
                    au0[1] = wmma_bf16_16x16x16(ma0, mbu1, au0[1]);
                    au1[1] = wmma_bf16_16x16x16(ma1, mbu1, au1[1]);
#if defined(__HIP_PLATFORM_AMD__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        iq_lds_barrier();
    }

    const int n0 = cta_n + wn * 32 + l16;
    if constexpr (BM == 64) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = cta_m + wm * 16 + 2 * i + hi;
            if (m0 < M) {
                __nv_bfloat16* yr = Y_bf16 + size_t(m0) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    if (n0 + ni * 16 < N) {
                        yr[n0 + ni * 16] = __float2bfloat16(iq_fast_silu_mul(ag0[ni][i], au0[ni][i]));
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
            const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
            if (m0 < M) {
                __nv_bfloat16* yr = Y_bf16 + size_t(m0) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    if (n0 + ni * 16 < N) {
                        yr[n0 + ni * 16] = __float2bfloat16(iq_fast_silu_mul(ag0[ni][i], au0[ni][i]));
                    }
                }
            }
            if (m1 < M) {
                __nv_bfloat16* yr = Y_bf16 + size_t(m1) * size_t(N);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    if (n0 + ni * 16 < N) {
                        yr[n0 + ni * 16] = __float2bfloat16(iq_fast_silu_mul(ag1[ni][i], au1[ni][i]));
                    }
                }
            }
        }
    }
}

// Compile-time specialized fused gate+up+SiLU BF16 WMMA prefill (BM=128, BN=64, BK=64, 256T):
// Zero runtime switch inside K-loop, compact <= 2 KiB LDS LUTs for BOTH TA and TB
// (total LDS <= 41,088 B + <= 160 VGPRs = 3 CTAs/WGP on RDNA3/3.5).
// swap_gu=true handles the symmetric (TB, TA) pair without doubling kernel instantiations.
template <uint32_t TA, uint32_t TB>
__global__ __launch_bounds__(256)
#if defined(__HIP_PLATFORM_AMD__)
__attribute__((amdgpu_waves_per_eu(6, 16)))
#endif
void ggml_linear_iq_t32_bm128_bn64_bk64_gate_up_silu_spec_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_a_t32,
    const uint8_t* __restrict__ W_b_t32,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, bool swap_gu, int group_m = 4)
{
    constexpr int K_STRIDE = 72;
    alignas(16) __shared__ __nv_bfloat16 s_A[128][K_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_B[128][K_STRIDE]; // [0..63] = gate, [64..127] = up

    constexpr bool HAS_LUT_A = IqBf16LdsLut<TA>::HAS_LUT;
    constexpr bool HAS_LUT_B = (TB != TA) && IqBf16LdsLut<TB>::HAS_LUT;
    __shared__ IqBf16LdsLut<TA> s_lut_a;
    __shared__ IqBf16LdsLut<HAS_LUT_B ? TB : uint32_t(GgmlType::Q3_K)> s_lut_b;
    __shared__ IqBf16SignLut s_sign;

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 64;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    if constexpr (HAS_LUT_A || HAS_LUT_B) {
        if constexpr (HAS_LUT_A) s_lut_a.load(tid);
        if constexpr (HAS_LUT_B) s_lut_b.load(tid);
        s_sign.load(tid);
        __syncthreads();
    }

#if defined(__HIP_PLATFORM_AMD__)
    const bool is_b = (__builtin_amdgcn_readfirstlane(tid) >= 128);
#else
    const bool is_b = (tid >= 128);
#endif
    const int tid_h = tid & 127;
    const int r_in = tid_h & 31;
    const int t_off = (tid_h >> 5) & 1;
    const int load_g = tid_h >> 6;
    const int row_b = t_off * 32 + r_in;
    const int n_sb = K >> 8;
    const int n_t32 = N >> 5;
    const int t32_b = min((cta_n >> 5) + t_off, n_t32 - 1);
    const int sB_row = ((is_b ^ swap_gu) ? 64 : 0) + row_b;

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* xr0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +  0 + a_r0, M - 1)) * size_t(K));
    const uint4* xr1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* xr2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* xr3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t ag0[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t ag1[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t au0[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    wmma_f32x8_t au1[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    constexpr size_t SB_A = iq_t32_sb_bytes_ct<TA>();
    constexpr size_t SB_B = iq_t32_sb_bytes_ct<TB>();
    const int total_steps = K >> 6;
    for (int s = 0; s < total_steps; ++s) {
        const int sb = s >> 2;
        const int g = ((s & 3) << 1) + load_g;
        const size_t tidx = iq_t32_tile_index(t32_b, sb, n_t32, n_sb);
        if constexpr (TA == TB) {
            const uint8_t* tile_sb = (is_b ? W_b_t32 : W_a_t32) + tidx * (32 * SB_A);
            dequant_iq_group32_to_bf16_lds<TA>(tile_sb, r_in, g, &s_B[sB_row][load_g * 32], &s_lut_a, &s_sign);
        } else if (!is_b) {
            const uint8_t* tile_sb = W_a_t32 + tidx * (32 * SB_A);
            dequant_iq_group32_to_bf16_lds<TA>(tile_sb, r_in, g, &s_B[sB_row][load_g * 32], &s_lut_a, &s_sign);
        } else {
            const uint8_t* tile_sb = W_b_t32 + tidx * (32 * SB_B);
            if constexpr (HAS_LUT_B) {
                dequant_iq_group32_to_bf16_lds<TB>(tile_sb, r_in, g, &s_B[sB_row][load_g * 32], &s_lut_b, &s_sign);
            } else {
                dequant_iq_group32_to_bf16_lds<TB>(tile_sb, r_in, g, &s_B[sB_row][load_g * 32], nullptr, &s_sign);
            }
        }
        const int k8 = (s << 3) + a_k8;
        const uint4 xa0 = xr0[k8];
        const uint4 xa1 = xr1[k8];
        const uint4 xa2 = xr2[k8];
        const uint4 xa3 = xr3[k8];
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        *reinterpret_cast<uint4*>(&s_A[ 0 + a_r0][a_k8 * 8]) = xa0;
        *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xa1;
        *reinterpret_cast<uint4*>(&s_A[64 + a_r0][a_k8 * 8]) = xa2;
        *reinterpret_cast<uint4*>(&s_A[96 + a_r0][a_k8 * 8]) = xa3;
        iq_lds_barrier();

        if (cta_m + wm * 32 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t ma0  = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t ma1  = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t mbg0 = ld_bf16x16_wmma(&s_B[     wn * 32 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t mbg1 = ld_bf16x16_wmma(&s_B[     wn * 32 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t mbu0 = ld_bf16x16_wmma(&s_B[64 + wn * 32 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t mbu1 = ld_bf16x16_wmma(&s_B[64 + wn * 32 + 16 + l16][ks * 16]);
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                ag0[0] = wmma_bf16_16x16x16(ma0, mbg0, ag0[0]);
                ag1[0] = wmma_bf16_16x16x16(ma1, mbg0, ag1[0]);
                ag0[1] = wmma_bf16_16x16x16(ma0, mbg1, ag0[1]);
                ag1[1] = wmma_bf16_16x16x16(ma1, mbg1, ag1[1]);
                au0[0] = wmma_bf16_16x16x16(ma0, mbu0, au0[0]);
                au1[0] = wmma_bf16_16x16x16(ma1, mbu0, au1[0]);
                au0[1] = wmma_bf16_16x16x16(ma0, mbu1, au0[1]);
                au1[1] = wmma_bf16_16x16x16(ma1, mbu1, au1[1]);
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
        iq_lds_barrier();
    }

    const int n0 = cta_n + wn * 32 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            __nv_bfloat16* yr = Y_bf16 + size_t(m0) * size_t(N);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (n0 + ni * 16 < N) {
                    yr[n0 + ni * 16] = __float2bfloat16(iq_fast_silu_mul(ag0[ni][i], au0[ni][i]));
                }
            }
        }
        if (m1 < M) {
            __nv_bfloat16* yr = Y_bf16 + size_t(m1) * size_t(N);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (n0 + ni * 16 < N) {
                    yr[n0 + ni * 16] = __float2bfloat16(iq_fast_silu_mul(ag1[ni][i], au1[ni][i]));
                }
            }
        }
    }
}

static bool launch_iq_t32_gus_spec_bf16_128(
    uint32_t tg, const uint8_t* Wg, uint32_t tu, const uint8_t* Wu,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* y_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    auto try_pair = [&](auto tagA, auto tagB) -> bool {
        constexpr uint32_t TA = decltype(tagA)::value;
        constexpr uint32_t TB = decltype(tagB)::value;
        if (tg == TA && tu == TB) {
            ggml_linear_iq_t32_bm128_bn64_bk64_gate_up_silu_spec_wmma_bf16_gfx11_kernel<TA, TB><<<grid, 256, 0, stream>>>(
                Wg, Wu, x_bf16, y_bf16, M, N, K, false);
            return true;
        }
        if constexpr (TA != TB) {
            if (tg == TB && tu == TA) {
                ggml_linear_iq_t32_bm128_bn64_bk64_gate_up_silu_spec_wmma_bf16_gfx11_kernel<TA, TB><<<grid, 256, 0, stream>>>(
                    Wu, Wg, x_bf16, y_bf16, M, N, K, true);
                return true;
            }
        }
        return false;
    };
    using I3X = std::integral_constant<uint32_t, uint32_t(GgmlType::IQ3_XXS)>;
    using I3S = std::integral_constant<uint32_t, uint32_t(GgmlType::IQ3_S)>;
    using I2S = std::integral_constant<uint32_t, uint32_t(GgmlType::IQ2_S)>;
    using I2X = std::integral_constant<uint32_t, uint32_t(GgmlType::IQ2_XXS)>;
    using I1M = std::integral_constant<uint32_t, uint32_t(GgmlType::IQ1_M)>;
    using Q2K = std::integral_constant<uint32_t, uint32_t(GgmlType::Q2_K)>;
    using Q3K = std::integral_constant<uint32_t, uint32_t(GgmlType::Q3_K)>;
    return try_pair(I3X{}, I2S{}) ||
           try_pair(I3S{}, I3X{}) ||
           try_pair(I2S{}, Q2K{}) ||
           try_pair(I3S{}, I2S{}) ||
           try_pair(I3X{}, I3X{}) ||
           try_pair(I1M{}, Q3K{}) ||
           try_pair(I2X{}, I2S{}) ||
           try_pair(I3S{}, I3S{}) ||
           try_pair(I2S{}, I2S{});
}

static bool iq_wmma_prefill_is_discrete_rdna() {
    static const bool v = []() {
#if defined(__HIP_PLATFORM_AMD__)
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
        return false;
#else
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            return (prop.integrated == 0 && !is_rdna35 && prop.multiProcessorCount >= 32);
        }
        return false;
#endif
#else
        return false;
#endif
    }();
    return v;
}

template <uint32_t TYPE>
void launch_iq_t32_wmma_bf16_one(
    const void* W_t32, const __nv_bfloat16* x_bf16,
    float* y_f32, __nv_bfloat16* y_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 96) {
        const int gx = (N + 127) / 128;
        const int gy = (M + 63) / 64;
        const bool use_sk2 = (y_bf16 == nullptr && iq_wmma_prefill_is_discrete_rdna() &&
                              gx * gy < 96 && (K >> 6) >= 8 &&
                              std::getenv("NEFON_NO_IQ_BM64_SK2") == nullptr);
        if (use_sk2) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, gy, 2);
            ggml_linear_iq_t32_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, nullptr, M, N, K);
        } else {
            dim3 grid(gx, gy);
            ggml_linear_iq_t32_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, y_bf16, M, N, K);
        }
    } else {
        const int gx = (N + 127) / 128;
        const int gy = (M + 127) / 128;
        const bool use_sk2 = (y_bf16 == nullptr && iq_wmma_prefill_is_discrete_rdna() &&
                              gx * gy < 288 && (K >> 6) >= 8);
        if (use_sk2) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, gy, 2);
            ggml_linear_iq_t32_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, nullptr, M, N, K);
        } else {
            dim3 grid(gx, gy);
            ggml_linear_iq_t32_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, y_bf16, M, N, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

static bool launch_iq_t32_wmma_bf16_dispatch(
    uint32_t type, const void* W_t32, const __nv_bfloat16* x_bf16,
    float* y_f32, __nv_bfloat16* y_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ3_S)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ3_XXS)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ2_XXS)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ2_XS)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ2_S)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ4_XS)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::Q3_K)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ1_S)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::IQ1_M)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::Q8_0)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::Q2_K)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_t32_wmma_bf16_one<uint32_t(GgmlType::Q2_0)>(W_t32, x_bf16, y_f32, y_bf16, M, N, K, stream); return true;
        default: return false;
    }
}

bool launch_ggml_iq_t32_linear_bf16_in(
    uint32_t type, const void* W_t32,
    const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        !supports_iq_linear_q8_in(type) || std::getenv("NEFON_NO_IQ_BF16_PREFILL") != nullptr) {
        return false;
    }
    if (M >= 17 && ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0) &&
        std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) {
        return launch_iq_t32_wmma_bf16_dispatch(type, W_t32, x_bf16_buf, y_f32, nullptr, M, N, K, stream);
    }
    if (w_bf16_scratch == nullptr || y_bf16_scratch == nullptr) {
        return false;
    }
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int max_tile_n = int((w_bf16_scratch_elems / size_t(K)) & ~31ULL);
    if (max_tile_n < 32) return false;
    const uint8_t* w_base = static_cast<const uint8_t*>(W_t32);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const int tn_start = n0 >> 5;
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ3_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ3_XXS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_XXS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_XS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ4_XS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::Q3_K):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q3_K)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ1_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ1_M)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::Q8_0):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q8_0)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::Q2_K):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q2_K)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            case uint32_t(GgmlType::Q2_0):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q2_0)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); break;
            default: return false;
        }
        cublasSetStream(cublas, stream);
        // Always output BF16 with CUBLAS_COMPUTE_32F to avoid rocBLAS BF16->F32 fallback on AMD RDNA3.
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_iq_t32_linear_bf16_in: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        launch_bf16_tile_to_f32_strided_vec4(y_bf16_scratch, y_f32, M, N, n0, tn, stream);
    }
    return true;
}

bool launch_ggml_iq_t32_gate_up_silu_bf16_in(
    uint32_t type_gate, const void* W_gate_t32,
    uint32_t type_up, const void* W_up_t32,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* gate_tile_bf16, __nv_bfloat16* up_tile_bf16,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        gate_tile_bf16 == nullptr || up_tile_bf16 == nullptr ||
        !supports_iq_linear_q8_in(type_gate) || !supports_iq_linear_q8_in(type_up) ||
        std::getenv("NEFON_NO_IQ_BF16_PREFILL") != nullptr ||
        std::getenv("NEFON_NO_IQ_BF16_FUSED_GU") != nullptr) {
        return false;
    }
    if (M >= 17 && ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0) &&
        std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) {
        if ((N & 63) == 0 && std::getenv("NEFON_NO_IQ_WMMA_FUSED_GU") == nullptr) {
            if (M <= 64) {
                dim3 grid((N + 63) / 64, (M + 63) / 64);
                ggml_linear_iq_t32_bm_bn64_bk64_gate_up_silu_wmma_bf16_gfx11_kernel<64><<<grid, 256, 0, stream>>>(
                    type_gate, static_cast<const uint8_t*>(W_gate_t32),
                    type_up,   static_cast<const uint8_t*>(W_up_t32),
                    x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
            } else if (std::getenv("NEFON_NO_IQ_GUS_SPEC_PREFILL") == nullptr &&
                       launch_iq_t32_gus_spec_bf16_128(
                           type_gate, static_cast<const uint8_t*>(W_gate_t32),
                           type_up,   static_cast<const uint8_t*>(W_up_t32),
                           x_bf16_buf, y_bf16_out, M, N, K, stream)) {
                // Specialized compile-time (TA, TB) gate+up+SiLU with <= 38.9 KiB LDS (3 CTAs/WGP).
            } else {
                dim3 grid((N + 63) / 64, (M + 127) / 128);
                ggml_linear_iq_t32_bm_bn64_bk64_gate_up_silu_wmma_bf16_gfx11_kernel<128><<<grid, 256, 0, stream>>>(
                    type_gate, static_cast<const uint8_t*>(W_gate_t32),
                    type_up,   static_cast<const uint8_t*>(W_up_t32),
                    x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        if (!launch_iq_t32_wmma_bf16_dispatch(type_gate, W_gate_t32, x_bf16_buf, nullptr, gate_tile_bf16, M, N, K, stream)) return false;
        if (!launch_iq_t32_wmma_bf16_dispatch(type_up,   W_up_t32,   x_bf16_buf, nullptr, up_tile_bf16,   M, N, K, stream)) return false;
        launch_bf16_gate_up_silu_strided_vec4(gate_tile_bf16, up_tile_bf16, y_bf16_out, M, N, 0, N, stream);
        return true;
    }
    if (w_bf16_scratch == nullptr) {
        return false;
    }
    const int n_sb = K >> 8;
    const int n_tiles = N >> 5;
    const int max_tile_n = int((w_bf16_scratch_elems / size_t(K)) & ~31ULL);
    if (max_tile_n < 32) return false;
    auto dequant_tile = [&](uint32_t type, const uint8_t* w_base, int tn_start, int tn) -> bool {
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ3_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ3_XXS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_XXS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_XS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ2_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ4_XS)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::Q3_K):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q3_K)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ1_S)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::IQ1_M)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::Q8_0):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q8_0)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::Q2_K):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q2_K)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            case uint32_t(GgmlType::Q2_0):    launch_iq_t32_to_bf16_tile<uint32_t(GgmlType::Q2_0)>(w_base, w_bf16_scratch, tn_start, n_tiles, tn, K, n_sb, stream); return true;
            default: return false;
        }
    };
    const uint8_t* wg_base = static_cast<const uint8_t*>(W_gate_t32);
    const uint8_t* wu_base = static_cast<const uint8_t*>(W_up_t32);
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(cublas, stream);
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const int tn_start = n0 >> 5;
        if (!dequant_tile(type_gate, wg_base, tn_start, tn)) return false;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, gate_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_iq_t32_gate_up_silu_bf16_in(gate): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if (!dequant_tile(type_up, wu_base, tn_start, tn)) return false;
        st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, up_tile_bf16, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_iq_t32_gate_up_silu_bf16_in(up): cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        launch_bf16_gate_up_silu_strided_vec4(gate_tile_bf16, up_tile_bf16, y_bf16_out, M, N, n0, tn, stream);
    }
    return true;
}

bool launch_ggml_iq_t32_gate_up_silu_q8_in(
    uint32_t type_gate, const void* W_gate_t32,
    uint32_t type_up, const void* W_up_t32,
    const int8_t* x_i8, const float* x_scale,
    int8_t* y_i8, float* y_scale,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || (K & 255) != 0 || !supports_iq_linear_q8_in(type_gate) || !supports_iq_linear_q8_in(type_up)) {
        return false;
    }
    if (M <= 16) {
        if ((N & 31) != 0 || std::getenv("NEFON_NO_IQ_BM16_FUSED_GU") != nullptr) return false;
        static const bool use_w8 = (std::getenv("NEFON_NO_IQ_T32_W8") == nullptr);
        dim3 grid(N >> 5);
        if (use_w8 && ((reinterpret_cast<uintptr_t>(W_gate_t32) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(W_up_t32) & 15u) == 0)) {
            if (type_gate != type_up && std::getenv("NEFON_NO_IQ_MIXED_GU") != nullptr) return false;
            // Fast specialized <TG, TU> paths (zero switch overhead, coalesced NT W_raw + LDS LUT) for both M==1 and M<=16.
            switch (type_gate) {
                case uint32_t(GgmlType::IQ3_S):   if (launch_iq_t32_gu_w8_specialized_up<uint32_t(GgmlType::IQ3_S)>(type_up, W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream)) { HF_CUDA_CHECK(cudaPeekAtLastError()); return true; } break;
                case uint32_t(GgmlType::IQ3_XXS): if (launch_iq_t32_gu_w8_specialized_up<uint32_t(GgmlType::IQ3_XXS)>(type_up, W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream)) { HF_CUDA_CHECK(cudaPeekAtLastError()); return true; } break;
                case uint32_t(GgmlType::IQ2_S):   if (launch_iq_t32_gu_w8_specialized_up<uint32_t(GgmlType::IQ2_S)>(type_up, W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream)) { HF_CUDA_CHECK(cudaPeekAtLastError()); return true; } break;
                case uint32_t(GgmlType::Q3_K):    if (launch_iq_t32_gu_w8_specialized_up<uint32_t(GgmlType::Q3_K)>(type_up, W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream)) { HF_CUDA_CHECK(cudaPeekAtLastError()); return true; } break;
                case uint32_t(GgmlType::Q2_K):    if (launch_iq_t32_gu_w8_specialized_up<uint32_t(GgmlType::Q2_K)>(type_up, W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream)) { HF_CUDA_CHECK(cudaPeekAtLastError()); return true; } break;
                default: break;
            }
            if (type_gate == type_up) {
                switch (type_gate) {
                    case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_XXS)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ2_XS),  uint32_t(GgmlType::IQ2_XS)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ4_XS),  uint32_t(GgmlType::IQ4_XS)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ1_S),   uint32_t(GgmlType::IQ1_S)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ1_M),   uint32_t(GgmlType::IQ1_M)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::Q8_0):    launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::Q8_0),    uint32_t(GgmlType::Q8_0)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    case uint32_t(GgmlType::Q2_0):    launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::Q2_0),    uint32_t(GgmlType::Q2_0)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); HF_CUDA_CHECK(cudaPeekAtLastError()); return true;
                    default: return false;
                }
            }
            if (type_gate == uint32_t(GgmlType::IQ1_M) && type_up == uint32_t(GgmlType::Q3_K)) {
                launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ1_M), uint32_t(GgmlType::Q3_K)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            if (type_gate == uint32_t(GgmlType::IQ2_XXS) && type_up == uint32_t(GgmlType::IQ2_S)) {
                launch_iq_t32_gu_w8_pair<uint32_t(GgmlType::IQ2_XXS), uint32_t(GgmlType::IQ2_S)>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            if (M == 1 && std::getenv("NEFON_NO_IQ_GEMV_M1") == nullptr) {
                ggml_gemv_iq_t32_gate_up_silu_rt_q8in_gfx11_kernel<<<grid, 256, 0, stream>>>(
                    type_gate, static_cast<const uint8_t*>(W_gate_t32),
                    type_up, static_cast<const uint8_t*>(W_up_t32),
                    x_i8, x_scale, y_i8, y_scale, N, K);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            // Runtime-typed fallback fuses all remaining heterogeneous (TG, TU) pairs in 1 launch!
            if (M <= 8) {
                ggml_iq_t32_gate_up_silu_rt_bn32_w8_q8in_gfx11_kernel<8><<<grid, 128, 0, stream>>>(
                    type_gate, static_cast<const uint8_t*>(W_gate_t32),
                    type_up, static_cast<const uint8_t*>(W_up_t32),
                    x_i8, x_scale, y_i8, y_scale, M, N, K);
            } else {
                ggml_iq_t32_gate_up_silu_rt_bn32_w8_q8in_gfx11_kernel<16><<<grid, 128, 0, stream>>>(
                    type_gate, static_cast<const uint8_t*>(W_gate_t32),
                    type_up, static_cast<const uint8_t*>(W_up_t32),
                    x_i8, x_scale, y_i8, y_scale, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        if (type_gate != type_up) return false;
        const size_t rb = row_bytes(type_gate, K);
        switch (type_gate) {
            case uint32_t(GgmlType::IQ3_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ3_S), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ3_XXS): ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ3_XXS), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_XXS): ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_XXS), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_XS):  ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_XS), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_S), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ4_XS):  ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ4_XS), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q3_K):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q3_K), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ1_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ1_S), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ1_M):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ1_M), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q8_0):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q8_0), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q2_K):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q2_K), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q2_0):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q2_0), true><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            default: return false;
        }
    }
    if (type_gate != type_up || (N & 63) != 0) return false;
    switch (type_gate) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ3_S), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ3_XXS), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_XXS), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_XS), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_S), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ4_XS), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q3_K), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ1_S), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ1_M), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q8_0), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q2_K), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q2_0), true>(W_gate_t32, W_up_t32, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        default: return false;
    }
}

bool launch_ggml_iq_t32_quad_q8_in(
    uint32_t type,
    const void* W0_t32, const void* W1_t32, const void* W2_t32, const void* W3_t32,
    const int8_t* x_i8, const float* x_scale,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (N0 & 31) != 0 || (N1 & 31) != 0 || (N2 & 31) != 0 || (N3 & 31) != 0 ||
        (N0 + N1 + N2 + N3) <= 0 || (K & 255) != 0 || !supports_iq_linear_q8_in(type) ||
        std::getenv("NEFON_NO_IQ_QUAD") != nullptr) {
        return false;
    }
    const bool aligned16 =
        (N0 <= 0 || ((reinterpret_cast<uintptr_t>(W0_t32) & 15u) == 0)) &&
        (N1 <= 0 || ((reinterpret_cast<uintptr_t>(W1_t32) & 15u) == 0)) &&
        (N2 <= 0 || ((reinterpret_cast<uintptr_t>(W2_t32) & 15u) == 0)) &&
        (N3 <= 0 || ((reinterpret_cast<uintptr_t>(W3_t32) & 15u) == 0));
    if (std::getenv("NEFON_NO_IQ_T32_W8") == nullptr && aligned16) {
        switch (type) {
            case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ3_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ2_XS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ2_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ4_XS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::Q3_K):    launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::Q3_K)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ1_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::IQ1_M)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::Q8_0):    launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::Q8_0)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::Q2_K):    launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::Q2_K)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            case uint32_t(GgmlType::Q2_0):    launch_iq_t32_w8_quad_dispatch<uint32_t(GgmlType::Q2_0)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
            default: return false;
        }
    }
    switch (type) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ3_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ2_XS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ2_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ4_XS)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::Q3_K)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ1_S)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::IQ1_M)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::Q8_0)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::Q2_K)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_t32_quad_q8in_dispatch<uint32_t(GgmlType::Q2_0)>(W0_t32, W1_t32, W2_t32, W3_t32, x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, stream); return true;
        default: return false;
    }
}

bool launch_ggml_iq_t32_mixed_quad_q8_in(
    uint32_t t0, const void* W0_t32,
    uint32_t t1, const void* W1_t32,
    uint32_t t2, const void* W2_t32,
    uint32_t t3, const void* W3_t32,
    const int8_t* x_i8, const float* x_scale,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || N0 < 0 || N1 < 0 || N2 < 0 || N3 < 0 ||
        (N0 & 31) != 0 || (N1 & 31) != 0 || (N2 & 31) != 0 || (N3 & 31) != 0 ||
        (N0 + N1 + N2 + N3) <= 0 || (K & 255) != 0 ||
        std::getenv("NEFON_NO_IQ_QUAD") != nullptr ||
        std::getenv("NEFON_NO_IQ_MIXED_QUAD") != nullptr) {
        return false;
    }
    if ((N0 > 0 && (W0_t32 == nullptr || y0_f32 == nullptr || !supports_iq_linear_q8_in(t0))) ||
        (N1 > 0 && (W1_t32 == nullptr || y1_f32 == nullptr || !supports_iq_linear_q8_in(t1))) ||
        (N2 > 0 && (W2_t32 == nullptr || y2_f32 == nullptr || !supports_iq_linear_q8_in(t2))) ||
        (N3 > 0 && (W3_t32 == nullptr || y3_f32 == nullptr || !supports_iq_linear_q8_in(t3)))) {
        return false;
    }
    uint32_t common_t = 0xFFFFFFFFu;
    bool all_same = true;
    auto check_t = [&](int n, uint32_t t) {
        if (n <= 0) return;
        if (common_t == 0xFFFFFFFFu) common_t = t;
        else if (common_t != t) all_same = false;
    };
    check_t(N0, t0); check_t(N1, t1); check_t(N2, t2); check_t(N3, t3);
    if (all_same && common_t != 0xFFFFFFFFu) {
        return launch_ggml_iq_t32_quad_q8_in(
            common_t, W0_t32, W1_t32, W2_t32, W3_t32,
            x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32,
            M, N0, N1, N2, N3, K, stream);
    }
    const int n_sb = K >> 8;
    const int gx_tot = (N0 + N1 + N2 + N3) >> 5;
    const bool aligned16 =
        (N0 <= 0 || ((reinterpret_cast<uintptr_t>(W0_t32) & 15u) == 0)) &&
        (N1 <= 0 || ((reinterpret_cast<uintptr_t>(W1_t32) & 15u) == 0)) &&
        (N2 <= 0 || ((reinterpret_cast<uintptr_t>(W2_t32) & 15u) == 0)) &&
        (N3 <= 0 || ((reinterpret_cast<uintptr_t>(W3_t32) & 15u) == 0));
    if (M == 1 && aligned16 && std::getenv("NEFON_NO_IQ_GEMV_M1") == nullptr) {
        ggml_gemv_iq_t32_mixed_quad_q8in_gfx11_kernel<<<gx_tot, 256, 0, stream>>>(
            t0, static_cast<const uint8_t*>(W0_t32),
            t1, static_cast<const uint8_t*>(W1_t32),
            t2, static_cast<const uint8_t*>(W2_t32),
            t3, static_cast<const uint8_t*>(W3_t32),
            x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, N0, N1, N2, N3, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (aligned16 && std::getenv("NEFON_NO_IQ_T32_W8") == nullptr) {
        int sk = 1;
        if (gx_tot <= 32 && n_sb >= 8) sk = std::min(6, n_sb / 2);
        else if (gx_tot < 128 && n_sb >= 16) sk = 2;
        if (sk > 1) {
            if (N0 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N0) * sizeof(float), stream));
            if (N1 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N1) * sizeof(float), stream));
            if (N2 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y2_f32, 0, size_t(M) * size_t(N2) * sizeof(float), stream));
            if (N3 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y3_f32, 0, size_t(M) * size_t(N3) * sizeof(float), stream));
            ggml_iq_t32_mixed_quad_bn32_w8_q8in_gfx11_kernel<true><<<dim3(gx_tot, sk), 64, 0, stream>>>(
                t0, static_cast<const uint8_t*>(W0_t32),
                t1, static_cast<const uint8_t*>(W1_t32),
                t2, static_cast<const uint8_t*>(W2_t32),
                t3, static_cast<const uint8_t*>(W3_t32),
                x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K);
        } else {
            ggml_iq_t32_mixed_quad_bn32_w8_q8in_gfx11_kernel<false><<<gx_tot, 64, 0, stream>>>(
                t0, static_cast<const uint8_t*>(W0_t32),
                t1, static_cast<const uint8_t*>(W1_t32),
                t2, static_cast<const uint8_t*>(W2_t32),
                t3, static_cast<const uint8_t*>(W3_t32),
                x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    static const int sk_target = []() {
        const char* e = std::getenv("NEFON_IQ_SK_TARGET");
        if (e && e[0]) return std::max(1, std::atoi(e));
#if defined(__HIP_PLATFORM_AMD__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            prop.multiProcessorCount > 0) {
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            return std::max(128, prop.multiProcessorCount * 16);
#else
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            const bool is_rdna34 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                    std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
            if (prop.integrated != 0 || is_rdna35) return std::max(128, prop.multiProcessorCount * 16);
            if (is_rdna34) return std::max(512, prop.multiProcessorCount * 2 * 16);
            return std::max(256, prop.multiProcessorCount * 8);
#endif
        }
        return 256;
#else
        return 624;
#endif
    }();
    const int sk = (gx_tot < sk_target && n_sb >= 4) ? std::min(12, std::max(1, sk_target / gx_tot)) : 1;
    if (sk > 1) {
        if (N0 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N0) * sizeof(float), stream));
        if (N1 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N1) * sizeof(float), stream));
        if (N2 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y2_f32, 0, size_t(M) * size_t(N2) * sizeof(float), stream));
        if (N3 > 0) HF_CUDA_CHECK(cudaMemsetAsync(y3_f32, 0, size_t(M) * size_t(N3) * sizeof(float), stream));
        dim3 grid(gx_tot, sk);
        ggml_linear_iq_t32_bm16_bn32_bk128_mixed_quad_q8in_gfx11_kernel<true><<<grid, 64, 0, stream>>>(
            t0, static_cast<const uint8_t*>(W0_t32),
            t1, static_cast<const uint8_t*>(W1_t32),
            t2, static_cast<const uint8_t*>(W2_t32),
            t3, static_cast<const uint8_t*>(W3_t32),
            x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32,
            M, N0, N1, N2, N3, K);
    } else {
        dim3 grid(gx_tot);
        ggml_linear_iq_t32_bm16_bn32_bk128_mixed_quad_q8in_gfx11_kernel<false><<<grid, 64, 0, stream>>>(
            t0, static_cast<const uint8_t*>(W0_t32),
            t1, static_cast<const uint8_t*>(W1_t32),
            t2, static_cast<const uint8_t*>(W2_t32),
            t3, static_cast<const uint8_t*>(W3_t32),
            x_i8, x_scale, y0_f32, y1_f32, y2_f32, y3_f32,
            M, N0, N1, N2, N3, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_iq_t32_mixed_quad_bf16_in(
    uint32_t t0, const void* W0_t32,
    uint32_t t1, const void* W1_t32,
    uint32_t t2, const void* W2_t32,
    uint32_t t3, const void* W3_t32,
    const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M < 17 || K <= 0 || (K & 255) != 0 ||
        N0 < 0 || N1 < 0 || N2 < 0 || N3 < 0 ||
        (N0 & 127) != 0 || (N1 & 127) != 0 || (N2 & 127) != 0 || (N3 & 127) != 0 ||
        (N0 + N1 + N2 + N3) <= 0 ||
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0) ||
        std::getenv("NEFON_NO_IQ_BF16_PREFILL") != nullptr ||
        std::getenv("NEFON_NO_IQ_WMMA_PREFILL") != nullptr ||
        std::getenv("NEFON_NO_IQ_WMMA_QUAD") != nullptr) {
        return false;
    }
    // On small UMA RDNA3.5 (e.g. 8-WGP / 2 MiB L2 gfx1150), compile-time specialized
    // bm128_bn128_bk64<TYPE> + IqLdsLut beats runtime-typed mixed-quad by ~20% on QKV
    // (opt-in NEFON_IQ_WMMA_QUAD=1).
    if (ggml_is_small_uma_igpu() && M > 96 && std::getenv("NEFON_IQ_WMMA_QUAD") == nullptr) {
        return false;
    }
    if ((N0 > 0 && (W0_t32 == nullptr || y0_f32 == nullptr || !supports_iq_linear_q8_in(t0))) ||
        (N1 > 0 && (W1_t32 == nullptr || y1_f32 == nullptr || !supports_iq_linear_q8_in(t1))) ||
        (N2 > 0 && (W2_t32 == nullptr || y2_f32 == nullptr || !supports_iq_linear_q8_in(t2))) ||
        (N3 > 0 && (W3_t32 == nullptr || y3_f32 == nullptr || !supports_iq_linear_q8_in(t3)))) {
        return false;
    }
    const int gx_tot = (N0 + N1 + N2 + N3) >> 7;
    if (M <= 96) {
        dim3 grid(gx_tot, (M + 63) / 64);
        ggml_linear_iq_t32_mixed_quad_wmma_bf16_gfx11_kernel<64><<<grid, 256, 0, stream>>>(
            t0, static_cast<const uint8_t*>(W0_t32),
            t1, static_cast<const uint8_t*>(W1_t32),
            t2, static_cast<const uint8_t*>(W2_t32),
            t3, static_cast<const uint8_t*>(W3_t32),
            x_bf16, y0_f32, y1_f32, y2_f32, y3_f32,
            M, N0, N1, N2, N3, K, ggml_wmma_group_m());
    } else {
        dim3 grid(gx_tot, (M + 127) / 128);
        ggml_linear_iq_t32_mixed_quad_wmma_bf16_gfx11_kernel<128><<<grid, 256, 0, stream>>>(
            t0, static_cast<const uint8_t*>(W0_t32),
            t1, static_cast<const uint8_t*>(W1_t32),
            t2, static_cast<const uint8_t*>(W2_t32),
            t3, static_cast<const uint8_t*>(W3_t32),
            x_bf16, y0_f32, y1_f32, y2_f32, y3_f32,
            M, N0, N1, N2, N3, K, ggml_wmma_group_m());
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_iq_gate_up_silu_q8_in(
    uint32_t type_gate, const void* W_gate,
    uint32_t type_up, const void* W_up,
    const int8_t* x_i8, const float* x_scale,
    int8_t* y_i8, float* y_scale,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || type_gate != type_up || (K & 255) != 0 || !supports_iq_linear_q8_in(type_gate)) {
        return false;
    }
    if (M <= 16) {
        if ((N & 31) != 0 || std::getenv("NEFON_NO_IQ_BM16_FUSED_GU") != nullptr) return false;
        const size_t rb = row_bytes(type_gate, K);
        dim3 grid(N >> 5);
        switch (type_gate) {
            case uint32_t(GgmlType::IQ3_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ3_S), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ3_XXS): ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ3_XXS), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_XXS): ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_XXS), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_XS):  ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_XS), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ2_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ2_S), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ4_XS):  ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ4_XS), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q3_K):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q3_K), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ1_S):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ1_S), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::IQ1_M):   ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::IQ1_M), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q8_0):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q8_0), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q2_K):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q2_K), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            case uint32_t(GgmlType::Q2_0):    ggml_linear_iq_bm16_bn32_bk128_gate_up_silu_q8in_gfx11_kernel<uint32_t(GgmlType::Q2_0), false><<<grid, 64, 0, stream>>>(static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x_i8, x_scale, y_i8, y_scale, M, N, K, rb); return true;
            default: return false;
        }
    }
    if ((N & 63) != 0) return false;
    switch (type_gate) {
        case uint32_t(GgmlType::IQ3_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ3_S)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ3_XXS): launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ3_XXS)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XXS): launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_XXS)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_XS):  launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_XS)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ2_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ2_S)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ4_XS):  launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ4_XS)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q3_K):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q3_K)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_S):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ1_S)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::IQ1_M):   launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::IQ1_M)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q8_0):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q8_0)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_K):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q2_K)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        case uint32_t(GgmlType::Q2_0):    launch_iq_q8in_gate_up_silu_dispatch<uint32_t(GgmlType::Q2_0)>(W_gate, W_up, x_i8, x_scale, y_i8, y_scale, M, N, K, stream); return true;
        default: return false;
    }
}

bool launch_ggml_q4k_linear_q8_in(
    const void* W_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    const int n_sb = K >> 8;
    const int gx32 = (N + 31) / 32;
    const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        if (M <= 8) {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<true, 8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        } else {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<true, 16><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        }
    } else {
        dim3 grid(gx32);
        if (M <= 8) {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<false, 8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        } else {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_pair_q8_in(
    const void* W0_dev, const void* W1_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    if (N > 256) {
        return launch_ggml_q4k_linear_q8_in(W0_dev, x_i8, x_scale, x_sum, y0_f32, M, N, K, stream) &&
               launch_ggml_q4k_linear_q8_in(W1_dev, x_i8, x_scale, x_sum, y1_f32, M, N, K, stream);
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const int gx32 = (N + 31) / 32;
    const int sk = (gx32 < 512 && n_sb >= 4) ? std::min(std::min(8, n_sb), std::max(1, 512 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<true, false><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, nullptr, nullptr, nullptr, M, N, K, rb);
    } else {
        dim3 grid(gx32);
        ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<false, false><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, nullptr, nullptr, nullptr, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 31) / 32;
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_quad_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(32)
void ggml_q4k_repack_t32_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_t32,
    int n_sb, size_t rbytes)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 32 + r) * rbytes + size_t(sb) * 144ULL;
    uint8_t* dst_tile = dst_t32 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 4608ULL;

    *reinterpret_cast<uint4*>(dst_tile + r * 16) = *reinterpret_cast<const uint4*>(src_blk);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gp = g >> 1;
        const int sh = (g & 1) * 4;
        const uint4 lo = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 0);
        const uint4 hi = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 16);
        uint4 out;
        out.x = ((lo.x >> sh) & 0x0F0F0F0Fu) | (((hi.x >> sh) & 0x0F0F0F0Fu) << 4);
        out.y = ((lo.y >> sh) & 0x0F0F0F0Fu) | (((hi.y >> sh) & 0x0F0F0F0Fu) << 4);
        out.z = ((lo.z >> sh) & 0x0F0F0F0Fu) | (((hi.z >> sh) & 0x0F0F0F0Fu) << 4);
        out.w = ((lo.w >> sh) & 0x0F0F0F0Fu) | (((hi.w >> sh) & 0x0F0F0F0Fu) << 4);
        *reinterpret_cast<uint4*>(dst_tile + 512 + g * 512 + r * 16) = out;
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__device__ __forceinline__ void ggml_linear_q4k_t32_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int tn)
{
    __shared__ int8_t  s_A[16][264];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const bool take_self = (hi == wn);

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const uint8_t* tn_base = W_t32 + size_t(tn) * size_t(n_sb) * 4608ULL;

    auto load_a_sb = [&](int sb, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto store_a_sb = [&](uint4 ax0, uint4 ax1, float axs, float axsum) {
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    if (sb_start < sb_end) {
        load_a_sb(sb_start, ax0, ax1, axs, axsum);
        store_a_sb(ax0, ax1, axs, axsum);
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        uint4 ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < sb_end) load_a_sb(sb + 1, ax0_n, ax1_n, axs_n, axsum_n);

        const uint8_t* tile = tn_base + size_t(sb) * 4608ULL;
        const uint4 hdr_self = *reinterpret_cast<const uint4*>(tile + lane * 16);
        auto shfl16 = [&](uint32_t v) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            return take_self ? v : o;
        };
        uint4 hdr;
        hdr.x = shfl16(hdr_self.x);
        hdr.y = shfl16(hdr_self.y);
        hdr.z = shfl16(hdr_self.z);
        hdr.w = shfl16(hdr_self.w);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q_self = *reinterpret_cast<const uint4*>(tile + 512 + g * 512 + lane * 16);
            const uint32_t qx_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.x, 16);
            const uint32_t qy_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.y, 16);
            const uint32_t qz_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.z, 16);
            const uint32_t qw_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.w, 16);
            uint4 q;
            q.x = take_self ? q_self.x : qx_o;
            q.y = take_self ? q_self.y : qy_o;
            q.z = take_self ? q_self.z : qz_o;
            q.w = take_self ? q_self.w : qw_o;

            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        if (sb + 1 < sb_end) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = tn * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t32_bn32_bk256_q8in_impl<SPLIT_K, MAX_M>(
        W_t32, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

__global__ __launch_bounds__(128)
void ggml_linear_q4k_t32_quad_bm16_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    const int tn = bx - spec.cta_off[p];
    ggml_linear_q4k_t32_bn32_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, tn);
}

__global__ __launch_bounds__(128)
void ggml_q4k_t32_gate_up_silu_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t32,
    const uint8_t* __restrict__ W_up_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[16][264];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_red0[2][16][32];
    __shared__ float   s_red1[2][16][32];

    const int tn    = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const bool take_self = (hi == wn);

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const uint8_t* g_base = W_gate_t32 + size_t(tn) * size_t(n_sb) * 4608ULL;
    const uint8_t* u_base = W_up_t32   + size_t(tn) * size_t(n_sb) * 4608ULL;

    auto load_a_sb = [&](int sb, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto store_a_sb = [&](uint4 ax0, uint4 ax1, float axs, float axsum) {
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    load_a_sb(0, ax0, ax1, axs, axsum);
    store_a_sb(ax0, ax1, axs, axsum);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        uint4 ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < n_sb) load_a_sb(sb + 1, ax0_n, ax1_n, axs_n, axsum_n);

        const uint8_t* tg = g_base + size_t(sb) * 4608ULL;
        const uint8_t* tu = u_base + size_t(sb) * 4608ULL;
        const uint4 hg_s = *reinterpret_cast<const uint4*>(tg + lane * 16);
        const uint4 hu_s = *reinterpret_cast<const uint4*>(tu + lane * 16);
        auto shfl16 = [&](uint32_t v) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            return take_self ? v : o;
        };
        uint4 hg, hu;
        hg.x = shfl16(hg_s.x); hg.y = shfl16(hg_s.y); hg.z = shfl16(hg_s.z); hg.w = shfl16(hg_s.w);
        hu.x = shfl16(hu_s.x); hu.y = shfl16(hu_s.y); hu.z = shfl16(hu_s.z); hu.w = shfl16(hu_s.w);
        const float dg    = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
        const float dmg   = fp16_bits_to_f32(uint16_t(hg.x >> 16));
        const float du    = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
        const float dmu   = fp16_bits_to_f32(uint16_t(hu.x >> 16));
        const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
        const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scg, mng, scu, mnu;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
            const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
            const float dsu = du * float(scu), dmu_f = dmu * float(mnu);

            const uint4 qg_s = *reinterpret_cast<const uint4*>(tg + 512 + g * 512 + lane * 16);
            const uint4 qu_s = *reinterpret_cast<const uint4*>(tu + 512 + g * 512 + lane * 16);
            uint4 qg, qu;
            qg.x = shfl16(qg_s.x); qg.y = shfl16(qg_s.y); qg.z = shfl16(qg_s.z); qg.w = shfl16(qg_s.w);
            qu.x = shfl16(qu_s.x); qu.y = shfl16(qu_s.y); qu.z = shfl16(qu_s.z); qu.w = shfl16(qu_s.w);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
            w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
            w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
            ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);

            w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
            w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
            w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
            iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[m_idx][g], xsm = s_xsum[m_idx][g];
                acc0[i] += (xs * dsg) * float(ig[i]) - dmg_f * xsm;
                acc1[i] += (xs * dsu) * float(iu[i]) - dmu_f * xsm;
            }
        }
        __syncthreads();
        if (sb + 1 < n_sb) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = acc0[i];
        s_red1[wk][2 * i + hi][col] = acc1[i];
    }
    __syncthreads();

    if (wk == 0 && wn == 0) {
        const int ng_out = N >> 5;
        const int m0 = hi * 8 + (l16 >> 1);
        const int m1 = m0 + 0; // handled below: warp 0, lane 0..31 -> 2 rows per lane? Wait: 32 lanes, M <= 16
        (void)m1;
        // Let lane 0..31 compute SiLU(gate)*up for rows m = 0..M-1 in s_red0/s_red1
        for (int m = 0; m < M; ++m) {
            const float vg = s_red0[0][m][lane] + s_red0[1][m][lane];
            const float vu = s_red1[0][m][lane] + s_red1[1][m][lane];
            const float val = (vg / (1.0f + expf(-vg))) * vu;
            float mx = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const int qi = max(-127, min(127, __float2int_rn(val / xs)));
            out_i8[size_t(m) * size_t(N) + size_t(tn * 32 + lane)] = static_cast<int8_t>(qi);
            float qsum = float(qi);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            if (lane == 0) {
                out_scale[size_t(m) * size_t(ng_out) + size_t(tn)] = xs;
                out_sum[size_t(m) * size_t(ng_out) + size_t(tn)]   = qsum * xs;
            }
        }
    }
}

bool launch_ggml_q4k_repack_t32(
    const void* src_q4k, void* dst_t32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_t32) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    dim3 grid(N >> 5, n_sb);
    ggml_q4k_repack_t32_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t32), n_sb, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_linear_q8_in(
    const void* W_t32_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_t32_dev) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const int gx32 = N >> 5;
    const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel<true, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t32_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
    } else {
        dim3 grid(gx32);
        ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t32_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 ||
        ((N0 | N1 | N2 | N3) & 31) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0)) {
        return false;
    }
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] >> 5);
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_t32_quad_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_gate_up_silu_q8_in(
    const void* W_gate_t32, const void* W_up_t32,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_gate_t32) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_t32) & 15u) != 0)) {
        return false;
    }
    dim3 grid(N >> 5);
    ggml_q4k_t32_gate_up_silu_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(32)
void ggml_q4k_t32_to_bf16_kernel(
    const uint8_t* __restrict__ src_t32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int K, int n_sb)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* tile = src_t32 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 4608ULL;
    const uint4 hdr = *reinterpret_cast<const uint4*>(tile + r * 16);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    __nv_bfloat16* out = dst_bf16 + size_t(tn * 32 + r) * size_t(K) + size_t(sb * 256);

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint8_t sc, mn;
        get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
        const float ds = d * float(sc);
        const float dm = dmin * float(mn);
        const uint4 q = *reinterpret_cast<const uint4*>(tile + 512 + g * 512 + r * 16);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = words[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (qw >> (b * 8)) & 0xFFu;
                out[g * 32 + w * 4 + b]      = __float2bfloat16(ds * float(byte_v & 0xFu) - dm);
                out[g * 32 + w * 4 + b + 16] = __float2bfloat16(ds * float((byte_v >> 4) & 0xFu) - dm);
            }
        }
    }
}

void launch_ggml_q4k_t32_linear_bf16_in(
    const void* W_t32_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_sb = K >> 8;
    const int max_tile_n = std::max(32, int((w_bf16_scratch_elems / size_t(K)) & ~31ULL));
    const uint8_t* w_base = static_cast<const uint8_t*>(W_t32_dev);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        dim3 grid(tn >> 5, n_sb);
        ggml_q4k_t32_to_bf16_kernel<<<grid, 32, 0, stream>>>(
            w_base + size_t(n0 >> 5) * size_t(n_sb) * 4608ULL,
            w_bf16_scratch, K, n_sb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(y_bf16_scratch),
            reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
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

template <bool KMAJ = false, bool U16 = false>
__device__ __forceinline__ void ggml_gemv_q4k_t16_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int N, int K, int tn)
{
    __shared__ float s_red[4][16];

    const int tid  = int(threadIdx.x); // 0..127 (4 Wave32 warps)
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int l16  = lane & 15;        // output row 0..15 in tile
    const int hi   = lane >> 4;        // sub-block parity 0..1
    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    float acc = 0.0f;
    for (int sb = warp; sb < n_sb; sb += 4) {
        const uint8_t* tile = get_tile(sb);
        uint4 q_arr[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            q_arr[p] = gfx11_nt_load_u4(tile + Q_OFF + (2 * p) * 256 + lane * 16);
        }

        if constexpr (U16) {
            const float2 dm2 = *reinterpret_cast<const float2*>(tile + l16 * 8);
            const float ds = dm2.x;
            const float dm = dm2.y;
            float sb_dot = 0.0f;
            float sb_xsum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int g = 2 * p + hi;
                const uint4 q = q_arr[p];
                const int4 x_lo = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 0);
                const int4 x_hi = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 16);
                int idot = 0;
                idot = gfx11_sdot4(x_lo.x, q.x & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.y, q.y & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.z, q.z & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.w, q.w & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.x, (q.x >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.y, (q.y >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.z, (q.z >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.w, (q.w >> 4) & 0x0F0F0F0Fu, idot);
                sb_dot  += X_scale[sb * 8 + g] * float(idot);
                sb_xsum += X_sum[sb * 8 + g];
            }
            acc += ds * sb_dot - dm * sb_xsum;
        } else {
            const uint4 hdr = *reinterpret_cast<const uint4*>(tile + l16 * 16);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int g = 2 * p + hi;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);
                const uint4 q = q_arr[p];
                const int4 x_lo = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 0);
                const int4 x_hi = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 16);
                int idot = 0;
                idot = gfx11_sdot4(x_lo.x, q.x & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.y, q.y & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.z, q.z & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.w, q.w & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.x, (q.x >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.y, (q.y >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.z, (q.z >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.w, (q.w >> 4) & 0x0F0F0F0Fu, idot);
                acc += (X_scale[sb * 8 + g] * ds) * float(idot) - dm * X_sum[sb * 8 + g];
            }
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (hi == 0) s_red[warp][l16] = acc;
    __syncthreads();
    if (tid < 16) {
        const int n0 = tn * 16 + tid;
        if (n0 < N) {
            Y_f32[n0] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
    }
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(128)
void ggml_gemv_q4k_t16_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int N, int K)
{
    ggml_gemv_q4k_t16_q8in_impl<KMAJ, U16>(W_t16, X_i8, X_scale, X_sum, Y_f32, N, K, int(blockIdx.x));
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(128)
void ggml_gemv_q4k_t16_quad_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_gemv_q4k_t16_q8in_impl<KMAJ, U16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], spec.n[p], K, bx - spec.cta_off[p]);
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_gemv_q4k_t16_gate_up_silu_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int N, int K)
{
    __shared__ float s_red[2][2][32];

    const int tid  = int(threadIdx.x); // 0..255 (8 Wave32 warps)
    const int warp = tid >> 5;         // 0..7
    const int wg   = warp >> 2;        // 0: gate, 1: up
    const int wn   = warp & 1;         // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk   = (warp >> 1) & 1;  // 0..1 (K split across 2 warps)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = int(blockIdx.x);
    const int tn   = bx * 2 + wn;
    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_t16 : W_up_t16;
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_base;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_base + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    float acc = 0.0f;
    for (int sb = wk; sb < n_sb; sb += 2) {
        const uint8_t* tile = get_tile(sb);
        uint4 q_arr[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            q_arr[p] = gfx11_nt_load_u4(tile + Q_OFF + (2 * p) * 256 + lane * 16);
        }

        if constexpr (U16) {
            const float2 dm2 = *reinterpret_cast<const float2*>(tile + l16 * 8);
            const float ds = dm2.x;
            const float dm = dm2.y;
            float sb_dot = 0.0f;
            float sb_xsum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int g = 2 * p + hi;
                const uint4 q = q_arr[p];
                const int4 x_lo = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 0);
                const int4 x_hi = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 16);
                int idot = 0;
                idot = gfx11_sdot4(x_lo.x, q.x & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.y, q.y & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.z, q.z & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.w, q.w & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.x, (q.x >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.y, (q.y >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.z, (q.z >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.w, (q.w >> 4) & 0x0F0F0F0Fu, idot);
                sb_dot  += X_scale[sb * 8 + g] * float(idot);
                sb_xsum += X_sum[sb * 8 + g];
            }
            acc += ds * sb_dot - dm * sb_xsum;
        } else {
            const uint4 hdr = *reinterpret_cast<const uint4*>(tile + l16 * 16);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int g = 2 * p + hi;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);
                const uint4 q = q_arr[p];
                const int4 x_lo = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 0);
                const int4 x_hi = *reinterpret_cast<const int4*>(X_i8 + sb * 256 + g * 32 + 16);
                int idot = 0;
                idot = gfx11_sdot4(x_lo.x, q.x & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.y, q.y & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.z, q.z & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_lo.w, q.w & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.x, (q.x >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.y, (q.y >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.z, (q.z >> 4) & 0x0F0F0F0Fu, idot);
                idot = gfx11_sdot4(x_hi.w, (q.w >> 4) & 0x0F0F0F0Fu, idot);
                acc += (X_scale[sb * 8 + g] * ds) * float(idot) - dm * X_sum[sb * 8 + g];
            }
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (hi == 0) s_red[wg][wk][wn * 16 + l16] = acc;
    __syncthreads();

    if (warp == 0 && (bx * 32 + lane) < N) {
        const float g = s_red[0][0][lane] + s_red[0][1][lane];
        const float u = s_red[1][0][lane] + s_red[1][1][lane];
        const float val = (g / (1.0f + __expf(-g))) * u;
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        out_i8[size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            out_scale[size_t(bx)] = xs;
            out_sum[size_t(bx)]   = qsum * xs;
        }
    }
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(16)
void ggml_q4k_repack_t16_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_t16,
    int n_sb, size_t rbytes)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 16 + r) * rbytes + size_t(sb) * 144ULL;
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    uint8_t* dst_tile;
    if constexpr (KMAJ) {
        const int n_tiles = int(gridDim.x);
        const int band_tn0 = tn & ~63;
        const int band_tiles = min(64, n_tiles - band_tn0);
        const int local_tn = tn & 63;
        dst_tile = dst_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
    } else {
        dst_tile = dst_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
    }

    const uint4 hdr = *reinterpret_cast<const uint4*>(src_blk);
    if constexpr (U16) {
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const float ds   = d * float(hdr.y & 0x3Fu);
        const float dm   = dmin * float(hdr.z & 0x3Fu);
        *reinterpret_cast<float2*>(dst_tile + r * 8) = make_float2(ds, dm);
    } else {
        *reinterpret_cast<uint4*>(dst_tile + r * 16) = hdr;
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gp = g >> 1;
        const int sh = (g & 1) * 4;
        const uint4 lo = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 0);
        const uint4 hi = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 16);
        uint4 out;
        out.x = ((lo.x >> sh) & 0x0F0F0F0Fu) | (((hi.x >> sh) & 0x0F0F0F0Fu) << 4);
        out.y = ((lo.y >> sh) & 0x0F0F0F0Fu) | (((hi.y >> sh) & 0x0F0F0F0Fu) << 4);
        out.z = ((lo.z >> sh) & 0x0F0F0F0Fu) | (((hi.z >> sh) & 0x0F0F0F0Fu) << 4);
        out.w = ((lo.w >> sh) & 0x0F0F0F0Fu) | (((hi.w >> sh) & 0x0F0F0F0Fu) << 4);
        *reinterpret_cast<uint4*>(dst_tile + Q_OFF + g * 256 + r * 16) = out;
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn64_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][272];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][64];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..7
    const int wn    = warp & 3;  // 0..3 (16 cols/warp -> 64 cols/CTA)
    const int wk    = warp >> 2; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 4 + wn;

    const int a_r = tid >> 4; // 0..15
    const int a_g = tid & 15; // 0..15 (only 0..7 active)
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    constexpr bool U16 = (MODE > 0);
    constexpr bool X128 = (MODE == 2);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8 && a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* tile) -> HdrT {
        if constexpr (U16) return *reinterpret_cast<const float2*>(tile + l16 * 8);
        else               return *reinterpret_cast<const uint4*>(tile + l16 * 16);
    };

    int cur = 0;
    HdrT hdr_cur{};
    uint4 q_cur[4];
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tile0 = get_tile(sb_start);
        hdr_cur = load_hdr(tile0);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = gfx11_nt_load_u4(tile0 + Q_OFF + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        HdrT hdr_nxt{};
        uint4 q_nxt[4];
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = load_hdr(tile_nxt);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = gfx11_nt_load_u4(tile_nxt + Q_OFF + g * 256 + l16 * 16);
            }
        }

        if constexpr (X128) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                }
            }
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int i = 0; i < TILE0_N; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                    acc[8 + i] += (xs128 * ds) * float(iacc1[i]) - dm * xsum4;
                }
            }
        } else if constexpr (U16) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iacc[i]);
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        sb_acc[8 + i] += smem.s.xsc[cur][m_idx][g].x * float(iacc1[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        } else {
            const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
            const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);

                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[cur][m_idx][g];
                    acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        const float2 xsc = smem.s.xsc[cur][m_idx][g];
                        acc[8 + i] += (xsc.x * ds) * float(iacc1[i]) - dm * xsc.y;
                    }
                }
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 64 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn64_bk256_q8in_impl<SPLIT_K, MAX_M, KMAJ, MODE>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][272];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = warp >> 1; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7 (all 128 threads active!)
    const int m_clamped = min(a_r, M - 1);
    const int m_clamped1 = min(a_r + 16, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);
    const int8_t* x_row1 = X_i8 + size_t(m_clamped1) * size_t(K);
    const float* xs_row1 = X_scale + size_t(m_clamped1) * size_t(ng_tot);
    const float* xsum_row1 = X_sum + size_t(m_clamped1) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    constexpr bool U16 = (MODE > 0);
    constexpr bool X128 = (MODE == 2);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
        if constexpr (MAX_M > 16) {
            const int r1 = a_r + 16;
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r1][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row1 + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r1][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row1 + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][r1][a_g] = make_float2(xs_row1[sb * 8 + a_g], xsum_row1[sb * 8 + a_g]);
        }
    };

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* tile) -> HdrT {
        if constexpr (U16) return *reinterpret_cast<const float2*>(tile + l16 * 8);
        else               return *reinterpret_cast<const uint4*>(tile + l16 * 16);
    };

    int cur = 0;
    HdrT hdr_cur{};
    uint4 q_cur[4];
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tile0 = get_tile(sb_start);
        hdr_cur = load_hdr(tile0);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = gfx11_nt_load_u4(tile0 + Q_OFF + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        HdrT hdr_nxt{};
        uint4 q_nxt[4];
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = load_hdr(tile_nxt);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = gfx11_nt_load_u4(tile_nxt + Q_OFF + g * 256 + l16 * 16);
            }
        }

        if constexpr (X128) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                }
            }
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int i = 0; i < TILE0_N; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                    acc[8 + i] += (xs128 * ds) * float(iacc1[i]) - dm * xsum4;
                }
            }
        } else if constexpr (U16) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iacc[i]);
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        sb_acc[8 + i] += smem.s.xsc[cur][m_idx][g].x * float(iacc1[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        } else {
            const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
            const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);

                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[cur][m_idx][g];
                    acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        const float2 xsc = smem.s.xsc[cur][m_idx][g];
                        acc[8 + i] += (xsc.x * ds) * float(iacc1[i]) - dm * xsc.y;
                    }
                }
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn32_bk256_q8in_impl<SPLIT_K, MAX_M, KMAJ, MODE>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_linear_q4k_t16_bn32_bk256_q8in_impl<false, MAX_M, KMAJ, MODE>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, bx - spec.cta_off[p]);
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, bool U16 = false>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn32_bk512_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[MAX_M][528];
            float2 xsc[MAX_M][16];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };
    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* tile) -> HdrT {
        if constexpr (U16) return *reinterpret_cast<const float2*>(tile + l16 * 8);
        else               return *reinterpret_cast<const uint4*>(tile + l16 * 16);
    };

    for (int sb = sb_start; sb < sb_end; sb += 2) {
        const bool has1 = (sb + 1 < sb_end);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 0);
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 16);
                smem.s.xsc[a_r][8 + a_g] = make_float2(xs_row[(sb + 1) * 8 + a_g], xsum_row[(sb + 1) * 8 + a_g]);
            }
        }
        const uint8_t* t0 = get_tile(sb);
        const HdrT hdr0 = load_hdr(t0);
        uint4 q0[4], q1[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q0[sg] = gfx11_nt_load_u4(t0 + Q_OFF + g * 256 + l16 * 16);
        }
        HdrT hdr1{};
        if (has1) {
            const uint8_t* t1 = get_tile(sb + 1);
            hdr1 = load_hdr(t1);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q1[sg] = gfx11_nt_load_u4(t1 + Q_OFF + g * 256 + l16 * 16);
            }
        }
        __syncthreads();

        auto run_sb = [&](const HdrT& hdr, const uint4* q_arr, int a_off, int x_off) {
            if constexpr (U16) {
                const float ds = hdr.x;
                const float dm = hdr.y;
                float sb_acc[MAX_M / 2];
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    const uint4 q = q_arr[sg];
                    int4 w0, w1;
                    w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                    w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                    w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                    w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                    #pragma unroll
                    for (int i = 0; i < (MAX_M / 2); ++i) {
                        const int m_idx = 2 * i + hi;
                        sb_acc[i] += smem.s.xsc[m_idx][x_off + g].x * float(iacc[i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float xsum4 = smem.s.xsc[m_idx][x_off + wk * 4 + 0].y
                                      + smem.s.xsc[m_idx][x_off + wk * 4 + 1].y
                                      + smem.s.xsc[m_idx][x_off + wk * 4 + 2].y
                                      + smem.s.xsc[m_idx][x_off + wk * 4 + 3].y;
                    acc[i] += ds * sb_acc[i] - dm * xsum4;
                }
            } else {
                const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
                const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    uint8_t sc, mn;
                    get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                    const float ds = d * float(sc);
                    const float dm = dmin * float(mn);
                    const uint4 q = q_arr[sg];
                    int4 w0, w1;
                    w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                    w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                    w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                    w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                    #pragma unroll
                    for (int i = 0; i < (MAX_M / 2); ++i) {
                        const int m_idx = 2 * i + hi;
                        const float2 xsc = smem.s.xsc[m_idx][x_off + g];
                        acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
                    }
                }
            }
        };
        run_sb(hdr0, q0, 0, 0);
        if (has1) run_sb(hdr1, q1, 256, 8);
        __syncthreads();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn32_bk512_q8in_impl<SPLIT_K, MAX_M, KMAJ, U16>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_nol_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ float s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = warp >> 1; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int ng_tot = K >> 5;
    const int m_l16 = min(l16, M - 1);
    const int8_t* x_l16 = X_i8 + size_t(m_l16) * size_t(K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* tn_base = valid_tn ? (W_t16 + size_t(tn) * size_t(n_sb) * 2304ULL) : W_t16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile = tn_base + size_t(sb) * 2304ULL;
        const uint4 hdr = *reinterpret_cast<const uint4*>(tile + l16 * 16);
        uint4 q_arr[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = *reinterpret_cast<const uint4*>(tile + 256 + g * 256 + l16 * 16);
        }
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q = q_arr[sg];
            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const int x_off = sb * 256 + g * 32;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(x_l16 + x_off + 0));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(x_l16 + x_off + 16));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
            iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);

            const int g_off = sb * 8 + g;
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = min(2 * i + hi, M - 1);
                const float xs  = X_scale[size_t(m_idx) * size_t(ng_tot) + size_t(g_off)];
                const float xsm = X_sum[size_t(m_idx) * size_t(ng_tot) + size_t(g_off)];
                acc[i] += (xs * ds) * float(iacc[i]) - dm * xsm;
            }
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_quad_bn64_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_linear_q4k_t16_bn64_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, bx - spec.cta_off[p]);
}

__global__ __launch_bounds__(256)
void ggml_q4k_t16_gate_up_silu_bn64_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[2][16][272];
    __shared__ float   s_xs[2][16][9];
    __shared__ float   s_xsum[2][16][9];
    __shared__ __half  s_red0[2][16][64];
    __shared__ __half  s_red1[2][16][64];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 3;
    const int wk    = warp >> 2;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = int(blockIdx.x) * 4 + wn;

    const int a_r = tid >> 4;
    const int a_g = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* g_base = valid_tn ? (W_gate_t16 + size_t(tn) * size_t(n_sb) * 2304ULL) : W_gate_t16;
    const uint8_t* u_base = valid_tn ? (W_up_t16   + size_t(tn) * size_t(n_sb) * 2304ULL) : W_up_t16;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8) {
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            s_xs[buf][a_r][a_g]   = xs_row[sb * 8 + a_g];
            s_xsum[buf][a_r][a_g] = xsum_row[sb * 8 + a_g];
        }
    };

    int cur = 0;
    load_a_sb(cur, 0);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < n_sb) load_a_sb(nxt, sb + 1);

        const uint8_t* tg = g_base + size_t(sb) * 2304ULL;
        const uint8_t* tu = u_base + size_t(sb) * 2304ULL;
        const uint4 hg = *reinterpret_cast<const uint4*>(tg + l16 * 16);
        const uint4 hu = *reinterpret_cast<const uint4*>(tu + l16 * 16);
        const float dg  = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
        const float dmg = fp16_bits_to_f32(uint16_t(hg.x >> 16));
        const float du  = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
        const float dmu = fp16_bits_to_f32(uint16_t(hu.x >> 16));
        const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
        const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scg, mng, scu, mnu;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
            const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
            const float dsu = du * float(scu), dmu_f = dmu * float(mnu);

            const uint4 qg = *reinterpret_cast<const uint4*>(tg + 256 + g * 256 + l16 * 16);
            const uint4 qu = *reinterpret_cast<const uint4*>(tu + 256 + g * 256 + l16 * 16);
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
            w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
            w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
            ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);

            w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
            w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
            w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
            iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[cur][m_idx][g], xsm = s_xsum[cur][m_idx][g];
                acc0[i] += (xs * dsg) * float(ig[i]) - dmg_f * xsm;
                acc1[i] += (xs * dsu) * float(iu[i]) - dmu_f * xsm;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = __float2half(acc0[i]);
        s_red1[wk][2 * i + hi][col] = __float2half(acc1[i]);
    }
    __syncthreads();

    if (wk == 0 && (wn & 1) == 0) {
        const int g32 = int(blockIdx.x) * 2 + (wn >> 1);
        if (g32 * 32 < N) {
            const int ng_out = N >> 5;
            const int c_off = wn * 16 + lane;
            for (int m = 0; m < M; ++m) {
                const float vg = __half2float(s_red0[0][m][c_off]) + __half2float(s_red0[1][m][c_off]);
                const float vu = __half2float(s_red1[0][m][c_off]) + __half2float(s_red1[1][m][c_off]);
                const float val = (vg / (1.0f + expf(-vg))) * vu;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(g32 * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(g32)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(g32)]   = qsum * xs;
                }
            }
        }
    }
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(128)
void ggml_q4k_t16_to_bf16_kernel(
    const uint8_t* __restrict__ src_t16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int K, int n_sb, int tn_off = 0, int n_tiles_tot = 0)
{
    const int tn   = int(blockIdx.x);
    const int sb   = int(blockIdx.y);
    const int tid  = int(threadIdx.x); // 0..127 (4 Wave32 warps)
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31

    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    const uint8_t* tile;
    if constexpr (KMAJ) {
        const int g_tn = tn_off + tn;
        const int band_tn0 = g_tn & ~63;
        const int band_tiles = min(64, n_tiles_tot - band_tn0);
        const int local_tn = g_tn & 63;
        tile = src_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
    } else {
        tile = src_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
    }

    // Coalesced 16-byte loads into LDS; stride-17 padding eliminates bank conflicts across g=0..7.
    __shared__ std::conditional_t<U16, float2, uint4> s_hdr[16];
    __shared__ uint4 s_q[8][17];
    if (tid < 16) {
        if constexpr (U16) s_hdr[tid] = *reinterpret_cast<const float2*>(tile + tid * 8);
        else               s_hdr[tid] = *reinterpret_cast<const uint4*>(tile + tid * 16);
    }
    s_q[tid >> 4][tid & 15] = *reinterpret_cast<const uint4*>(tile + Q_OFF + tid * 16);
    __syncthreads();

    // Each full Wave32 writes one row (256 BF16 = 512 B = 32 x 16 B) in 4 coalesced 128 B cache lines.
    const int g        = lane >> 2;          // 0..7
    const int sub      = lane & 3;           // 0..3
    const int half_off = (sub & 1) * 2;      // 0 or 2 uint32 words
    const int shift    = (sub & 2) ? 4 : 0;  // low or high nibble

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = warp + it * 4;
        float ds, dm;
        if constexpr (U16) {
            ds = s_hdr[r].x;
            dm = s_hdr[r].y;
        } else {
            const uint4 hdr = s_hdr[r];
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            ds = d * float(sc);
            dm = dmin * float(mn);
        }

        const uint2 qw = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(&s_q[g][r]) + half_off);
        const uint32_t w0 = qw.x >> shift;
        const uint32_t w1 = qw.y >> shift;

        const __nv_bfloat162 b0 = __halves2bfloat162(
            __float2bfloat16(ds * float((w0 >>  0) & 0xFu) - dm),
            __float2bfloat16(ds * float((w0 >>  8) & 0xFu) - dm));
        const __nv_bfloat162 b1 = __halves2bfloat162(
            __float2bfloat16(ds * float((w0 >> 16) & 0xFu) - dm),
            __float2bfloat16(ds * float((w0 >> 24) & 0xFu) - dm));
        const __nv_bfloat162 b2 = __halves2bfloat162(
            __float2bfloat16(ds * float((w1 >>  0) & 0xFu) - dm),
            __float2bfloat16(ds * float((w1 >>  8) & 0xFu) - dm));
        const __nv_bfloat162 b3 = __halves2bfloat162(
            __float2bfloat16(ds * float((w1 >> 16) & 0xFu) - dm),
            __float2bfloat16(ds * float((w1 >> 24) & 0xFu) - dm));
        uint4 out_v;
        out_v.x = *reinterpret_cast<const uint32_t*>(&b0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_v.z = *reinterpret_cast<const uint32_t*>(&b2);
        out_v.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(dst_bf16 + size_t(tn * 16 + r) * size_t(K) + size_t(sb * 256) + size_t(lane * 8)) = out_v;
    }
}

bool launch_ggml_q4k_repack_t16(
    const void* src_q4k, void* dst_t16,
    int N, int K, cudaStream_t stream, bool kmaj, bool u16)
{
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_t16) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    dim3 grid(N >> 4, n_sb);
    if (kmaj) {
        if (u16) ggml_q4k_repack_t16_kernel<true, true><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
        else     ggml_q4k_repack_t16_kernel<true, false><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
    } else {
        if (u16) ggml_q4k_repack_t16_kernel<false, true><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
        else     ggml_q4k_repack_t16_kernel<false, false><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bn128_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[2][16][272];
    __shared__ float   s_xs[2][16][9];
    __shared__ float   s_xsum[2][16][9];
    __shared__ float   s_red[2][16][64];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 3;
    const int wk    = warp >> 2;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn0   = int(blockIdx.x) * 8 + wn;
    const int tn1   = tn0 + 4;

    const int a_r = tid >> 4;
    const int a_g = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const uint8_t* base0 = W_t16 + size_t(tn0) * size_t(n_sb) * 2304ULL;
    const uint8_t* base1 = (tn1 * 16 < N) ? (W_t16 + size_t(tn1) * size_t(n_sb) * 2304ULL) : base0;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8) {
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            s_xs[buf][a_r][a_g]   = xs_row[sb * 8 + a_g];
            s_xsum[buf][a_r][a_g] = xsum_row[sb * 8 + a_g];
        }
    };

    int cur = 0;
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < sb_end) load_a_sb(nxt, sb + 1);

        const uint8_t* t0 = base0 + size_t(sb) * 2304ULL;
        const uint8_t* t1 = base1 + size_t(sb) * 2304ULL;
        const uint4 hdr0 = *reinterpret_cast<const uint4*>(t0 + l16 * 16);
        const uint4 hdr1 = *reinterpret_cast<const uint4*>(t1 + l16 * 16);
        const float d0    = fp16_bits_to_f32(uint16_t(hdr0.x & 0xFFFFu));
        const float dmin0 = fp16_bits_to_f32(uint16_t(hdr0.x >> 16));
        const float d1    = fp16_bits_to_f32(uint16_t(hdr1.x & 0xFFFFu));
        const float dmin1 = fp16_bits_to_f32(uint16_t(hdr1.x >> 16));
        const uint32_t sc0_u[3] = {hdr0.y, hdr0.z, hdr0.w};
        const uint32_t sc1_u[3] = {hdr1.y, hdr1.z, hdr1.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc0_u), sc0, mn0);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc1_u), sc1, mn1);
            const float ds0 = d0 * float(sc0), dm0 = dmin0 * float(mn0);
            const float ds1 = d1 * float(sc1), dm1 = dmin1 * float(mn1);

            const uint4 q0 = *reinterpret_cast<const uint4*>(t0 + 256 + g * 256 + l16 * 16);
            const uint4 q1 = *reinterpret_cast<const uint4*>(t1 + 256 + g * 256 + l16 * 16);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(q0.x & 0x0F0F0F0Fu); w0.y = int(q0.y & 0x0F0F0F0Fu);
            w0.z = int(q0.z & 0x0F0F0F0Fu); w0.w = int(q0.w & 0x0F0F0F0Fu);
            w1.x = int((q0.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q0.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q0.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q0.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc0 = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc0);
            iacc0 = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc0);

            w0.x = int(q1.x & 0x0F0F0F0Fu); w0.y = int(q1.y & 0x0F0F0F0Fu);
            w0.z = int(q1.z & 0x0F0F0F0Fu); w0.w = int(q1.w & 0x0F0F0F0Fu);
            w1.x = int((q1.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q1.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q1.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q1.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc1 = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc1);
            iacc1 = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc1);

            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[cur][m_idx][g];
                const float xsm = s_xsum[cur][m_idx][g];
                acc0[i] += (xs * ds0) * float(iacc0[i]) - dm0 * xsm;
                acc1[i] += (xs * ds1) * float(iacc1[i]) - dm1 * xsm;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc0[i];
    __syncthreads();
    if (wk == 0) {
        const int n0 = tn0 * 16 + l16;
        if (n0 < N) {
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc1[i];
    __syncthreads();
    if (wk == 0) {
        const int n1 = tn1 * 16 + l16;
        if (n1 < N) {
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)] = val;
                }
            }
        }
    }
}


bool launch_ggml_q4k_t16_linear_q8_in(
    const void* W_t16_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream, bool kmaj, bool u16, bool x128)
{
    if (M <= 0 || M > 32 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_t16_dev) & 15u) != 0)) {
        return false;
    }
    const bool use_x128 = u16 && kmaj && x128 && (std::getenv("NEFON_NO_X128") == nullptr);
    if (M == 1 && std::getenv("NEFON_NO_Q4K_GEMV_M1") == nullptr) {
        dim3 grid(N >> 4);
        if (kmaj) {
            if (u16) ggml_gemv_q4k_t16_q8in_gfx11_kernel<true, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, N, K);
            else     ggml_gemv_q4k_t16_q8in_gfx11_kernel<true, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, N, K);
        } else {
            if (u16) ggml_gemv_q4k_t16_q8in_gfx11_kernel<false, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, N, K);
            else     ggml_gemv_q4k_t16_q8in_gfx11_kernel<false, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int n_sb = K >> 8;
    if (!u16 && std::getenv("NEFON_T16_NOL") != nullptr) {
        const int gx32 = (N + 31) / 32;
        dim3 grid(gx32);
        ggml_linear_q4k_t16_bn32_nol_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const bool use_bn64 = (M <= 16) && ((std::getenv("NEFON_T16_BN64") != nullptr) ||
                          (M > 8 && N >= 65536 && std::getenv("NEFON_NO_LMHEAD_BN64") == nullptr));
    if (!use_bn64) {
        const int gx32 = (N + 31) / 32;
        static const bool allow_sk3_wgp48 = []() -> bool {
#if defined(__HIP_PLATFORM_AMD__)
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
            return false;
#else
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
                return (prop.integrated == 0 && !is_rdna35 && prop.multiProcessorCount >= 32);
            }
            return false;
#endif
#else
            return true;
#endif
        }();
        int sk = 1;
        if (ggml_is_small_uma_igpu()) {
            if (gx32 < 32 && n_sb >= 8) sk = std::min(4, std::max(1, 64 / gx32));
        } else {
            sk = (gx32 < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / gx32)) : 1;
            if (allow_sk3_wgp48 && sk == 1 && gx32 >= 144 && gx32 < 288 && (gx32 % 48) != 0 && n_sb >= 32 &&
                std::getenv("NEFON_NO_SK3") == nullptr) {
                sk = 3;
            }
        }
        const bool use_bk512 = (M <= 16) && ((!use_x128 && K >= 16384 && std::getenv("NEFON_NO_BK512") == nullptr) ||
                               (std::getenv("NEFON_T16_BK512") != nullptr));
        auto dispatch_bn32_bk256 = [&](auto tag_sk, auto tag_km, auto tag_mode) {
            constexpr bool SK = decltype(tag_sk)::value;
            constexpr bool KM = decltype(tag_km)::value;
            constexpr int MD  = decltype(tag_mode)::value;
            dim3 grid = SK ? dim3(gx32, sk) : dim3(gx32);
            if (M <= 8) {
                ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel<SK, 8, KM, MD><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else if (M <= 16) {
                ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel<SK, 16, KM, MD><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel<SK, 32, KM, MD><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        };
        auto dispatch_bn32_bk512 = [&](auto tag_sk, auto tag_km, auto tag_u) {
            constexpr bool SK = decltype(tag_sk)::value;
            constexpr bool KM = decltype(tag_km)::value;
            constexpr bool UF = decltype(tag_u)::value;
            dim3 grid = SK ? dim3(gx32, sk) : dim3(gx32);
            if (M <= 8) {
                ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel<SK, 8, KM, UF><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel<SK, 16, KM, UF><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        };
        auto dispatch_bn32_km = [&](auto tag_sk) {
            if (use_bk512) {
                if (kmaj) {
                    if (u16) dispatch_bn32_bk512(tag_sk, std::true_type{}, std::true_type{});
                    else     dispatch_bn32_bk512(tag_sk, std::true_type{}, std::false_type{});
                } else {
                    if (u16) dispatch_bn32_bk512(tag_sk, std::false_type{}, std::true_type{});
                    else     dispatch_bn32_bk512(tag_sk, std::false_type{}, std::false_type{});
                }
            } else if (kmaj) {
                if (use_x128) dispatch_bn32_bk256(tag_sk, std::true_type{}, std::integral_constant<int, 2>{});
                else if (u16) dispatch_bn32_bk256(tag_sk, std::true_type{}, std::integral_constant<int, 1>{});
                else          dispatch_bn32_bk256(tag_sk, std::true_type{}, std::integral_constant<int, 0>{});
            } else {
                if (u16) dispatch_bn32_bk256(tag_sk, std::false_type{}, std::integral_constant<int, 1>{});
                else     dispatch_bn32_bk256(tag_sk, std::false_type{}, std::integral_constant<int, 0>{});
            }
        };
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dispatch_bn32_km(std::true_type{});
        } else {
            dispatch_bn32_km(std::false_type{});
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int gx64 = (N + 63) / 64;
    const int sk = (std::getenv("NEFON_T16_SK2") != nullptr && n_sb >= 4)
        ? 2
        : ((gx64 < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / gx64)) : 1);
    auto dispatch_bn64 = [&](auto tag_sk, auto tag_km, auto tag_mode) {
        constexpr bool SK = decltype(tag_sk)::value;
        constexpr bool KM = decltype(tag_km)::value;
        constexpr int MD  = decltype(tag_mode)::value;
        dim3 grid = SK ? dim3(gx64, sk) : dim3(gx64);
        ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel<SK, 16, KM, MD><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
    };
    auto dispatch_bn64_km = [&](auto tag_sk) {
        if (kmaj) {
            if (use_x128) dispatch_bn64(tag_sk, std::true_type{}, std::integral_constant<int, 2>{});
            else if (u16) dispatch_bn64(tag_sk, std::true_type{}, std::integral_constant<int, 1>{});
            else          dispatch_bn64(tag_sk, std::true_type{}, std::integral_constant<int, 0>{});
        } else {
            if (u16) dispatch_bn64(tag_sk, std::false_type{}, std::integral_constant<int, 1>{});
            else     dispatch_bn64(tag_sk, std::false_type{}, std::integral_constant<int, 0>{});
        }
    };
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dispatch_bn64_km(std::true_type{});
    } else {
        dispatch_bn64_km(std::false_type{});
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t16_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream, bool kmaj, bool u16, bool x128)
{
    if (M <= 0 || M > 32 || (K & 255) != 0 || ((N0 | N1 | N2 | N3) & 15) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T16") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0)) {
        return false;
    }
    const bool use_x128 = u16 && kmaj && x128 && (std::getenv("NEFON_NO_X128") == nullptr);
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    if (M == 1 && std::getenv("NEFON_NO_Q4K_GEMV_M1") == nullptr) {
        for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] >> 4);
        dim3 grid(spec.cta_off[4]);
        if (kmaj) {
            if (u16) ggml_gemv_q4k_t16_quad_q8in_gfx11_kernel<true, true><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, K);
            else     ggml_gemv_q4k_t16_quad_q8in_gfx11_kernel<true, false><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, K);
        } else {
            if (u16) ggml_gemv_q4k_t16_quad_q8in_gfx11_kernel<false, true><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, K);
            else     ggml_gemv_q4k_t16_quad_q8in_gfx11_kernel<false, false><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (M > 16 || std::getenv("NEFON_T16_BN64") == nullptr) {
        for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 31) / 32;
        dim3 grid(spec.cta_off[4]);
        auto launch_q = [&](auto tag_km, auto tag_mode) {
            constexpr bool KM = decltype(tag_km)::value;
            constexpr int MD  = decltype(tag_mode)::value;
            if (M <= 8) {
                ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<8, KM, MD><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
            } else if (M <= 16) {
                ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<16, KM, MD><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
            } else {
                ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<32, KM, MD><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
            }
        };
        if (kmaj) {
            if (use_x128) launch_q(std::true_type{}, std::integral_constant<int, 2>{});
            else if (u16) launch_q(std::true_type{}, std::integral_constant<int, 1>{});
            else          launch_q(std::true_type{}, std::integral_constant<int, 0>{});
        } else {
            if (u16) launch_q(std::false_type{}, std::integral_constant<int, 1>{});
            else     launch_q(std::false_type{}, std::integral_constant<int, 0>{});
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (kmaj || u16) return false;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 63) / 64;
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_t16_quad_bn64_bk256_q8in_gfx11_kernel<<<grid, 256, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <int MAX_M = 8, bool KMAJ = false, int MODE = 0>
__global__ __launch_bounds__(128)
void ggml_q4k_t16_gate_up_silu_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][272];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc_g[MAX_M / 2];
    float acc_u[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    constexpr bool U16 = (MODE > 0);
    constexpr bool X128 = (MODE == 2);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    auto get_tile = [&](const uint8_t* W, int sb) -> const uint8_t* {
        if (!valid_tn) return W;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    int cur = 0;
    load_a_sb(cur, 0);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < n_sb) load_a_sb(nxt, sb + 1);

        const uint8_t* tg = get_tile(W_gate_t16, sb);
        const uint8_t* tu = get_tile(W_up_t16, sb);
        uint4 q_arr[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = gfx11_nt_load_u4(tg + Q_OFF + g * 256 + l16 * 16);
        }
        if constexpr (X128) {
            const float2 hg = *reinterpret_cast<const float2*>(tg + l16 * 8);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qg = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
                w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
                w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
                ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
                ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc_g[i] += (xs128 * hg.x) * float(ig[i]) - hg.y * xsum4;
            }
        } else if constexpr (U16) {
            const float2 hg = *reinterpret_cast<const float2*>(tg + l16 * 8);
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qg = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
                w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
                w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
                wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
                ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
                ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(ig[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc_g[i] += hg.x * sb_acc[i] - hg.y * xsum4;
            }
        } else {
            const uint4 hg = *reinterpret_cast<const uint4*>(tg + l16 * 16);
            const float dg  = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
            const float dmg = fp16_bits_to_f32(uint16_t(hg.x >> 16));
            const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t scg, mng;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
                const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qg = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
                w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
                w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
                wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
                ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
                ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[cur][m_idx][g];
                    acc_g[i] += (xsc.x * dsg) * float(ig[i]) - dmg_f * xsc.y;
                }
            }
        }

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = gfx11_nt_load_u4(tu + Q_OFF + g * 256 + l16 * 16);
        }
        if constexpr (X128) {
            const float2 hu = *reinterpret_cast<const float2*>(tu + l16 * 8);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qu = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
                w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
                w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
                iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
                iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc_u[i] += (xs128 * hu.x) * float(iu[i]) - hu.y * xsum4;
            }
        } else if constexpr (U16) {
            const float2 hu = *reinterpret_cast<const float2*>(tu + l16 * 8);
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qu = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
                w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
                w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
                wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
                iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
                iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iu[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc_u[i] += hu.x * sb_acc[i] - hu.y * xsum4;
            }
        } else {
            const uint4 hu = *reinterpret_cast<const uint4*>(tu + l16 * 16);
            const float du  = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
            const float dmu = fp16_bits_to_f32(uint16_t(hu.x >> 16));
            const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t scu, mnu;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
                const float dsu = du * float(scu), dmu_f = dmu * float(mnu);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const uint4 qu = q_arr[sg];
                int4 w0, w1;
                w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
                w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
                w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
                wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
                iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
                iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[cur][m_idx][g];
                    acc_u[i] += (xsc.x * dsu) * float(iu[i]) - dmu_f * xsc.y;
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_g[i];
    }
    __syncthreads();
    float g_vals[MAX_M / 4];
    #pragma unroll
    for (int k = 0; k < (MAX_M / 4); ++k) {
        const int m = warp + k * 4;
        g_vals[k] = smem.red[0][m][lane] + smem.red[1][m][lane];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_u[i];
    }
    __syncthreads();

    if (bx * 32 + lane < N) {
        const int ng_out = N >> 5;
        #pragma unroll
        for (int k = 0; k < (MAX_M / 4); ++k) {
            const int m = warp + k * 4;
            if (m < M) {
                const float g = g_vals[k];
                const float u = smem.red[0][m][lane] + smem.red[1][m][lane];
                const float val = (g / (1.0f + __expf(-g))) * u;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
                }
            }
        }
    }
}

template <int MAX_M = 16, bool KMAJ = false, int MODE = 0>
__global__ __launch_bounds__(256)
void ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][272];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;       // 0..7
    const int wg    = warp >> 2;      // 0: gate, 1: up
    const int wn    = warp & 1;       // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = (warp >> 1) & 1;// 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;         // 0..15 when tid < 128
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_t16 : W_up_t16;
    constexpr bool U16 = (MODE > 0);
    constexpr bool X128 = (MODE == 2);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_base;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_base + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* tile) -> HdrT {
        if constexpr (U16) return *reinterpret_cast<const float2*>(tile + l16 * 8);
        else               return *reinterpret_cast<const uint4*>(tile + l16 * 16);
    };

    int cur = 0;
    HdrT hdr_cur{};
    uint4 q_cur[4];
    if (n_sb > 0) {
        load_a_sb(cur, 0);
        const uint8_t* tile0 = get_tile(0);
        hdr_cur = load_hdr(tile0);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = gfx11_nt_load_u4(tile0 + Q_OFF + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        HdrT hdr_nxt{};
        uint4 q_nxt[4];
        if (sb + 1 < n_sb) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = load_hdr(tile_nxt);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = gfx11_nt_load_u4(tile_nxt + Q_OFF + g * 256 + l16 * 16);
            }
        }

        if constexpr (X128) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                }
            }
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int i = 0; i < TILE0_N; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                    acc[8 + i] += (xs128 * ds) * float(iacc1[i]) - dm * xsum4;
                }
            }
        } else if constexpr (U16) {
            const float ds = hdr_cur.x;
            const float dm = hdr_cur.y;
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iacc[i]);
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        sb_acc[8 + i] += smem.s.xsc[cur][m_idx][g].x * float(iacc1[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        } else {
            const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
            const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);

                const uint4 q = q_cur[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[cur][m_idx][g];
                    acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        const float2 xsc = smem.s.xsc[cur][m_idx][g];
                        acc[8 + i] += (xsc.x * ds) * float(iacc1[i]) - dm * xsc.y;
                    }
                }
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wg][wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (bx * 32 + lane < N) {
        const int ng_out = N >> 5;
        #pragma unroll
        for (int k = 0; k < (MAX_M / 8); ++k) {
            const int m = warp + k * 8;
            if (m < M) {
                const float g = smem.red[0][0][m][lane] + smem.red[0][1][m][lane];
                const float u = smem.red[1][0][m][lane] + smem.red[1][1][m][lane];
                const float val = (g / (1.0f + __expf(-g))) * u;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
                }
            }
        }
    }
}

bool launch_ggml_q4k_t16_gate_up_silu_q8_in(
    const void* W_gate_t16, const void* W_up_t16,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream, bool kmaj, bool u16, bool x128)
{
    if (M <= 0 || M > 32 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T16") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_gate_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_t16) & 15u) != 0)) {
        return false;
    }
    const bool use_x128 = u16 && kmaj && x128 && (std::getenv("NEFON_NO_X128") == nullptr);
    if (M == 1 && std::getenv("NEFON_NO_Q4K_GEMV_M1") == nullptr) {
        dim3 grid((N + 31) / 32);
        if (kmaj) {
            if (u16) ggml_gemv_q4k_t16_gate_up_silu_q8in_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, N, K);
            else     ggml_gemv_q4k_t16_gate_up_silu_q8in_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, N, K);
        } else {
            if (u16) ggml_gemv_q4k_t16_gate_up_silu_q8in_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, N, K);
            else     ggml_gemv_q4k_t16_gate_up_silu_q8in_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (M <= 8) {
        dim3 grid((N + 31) / 32);
        auto launch_m8 = [&](auto tag_km, auto tag_mode) {
            constexpr bool KM = decltype(tag_km)::value;
            constexpr int MD  = decltype(tag_mode)::value;
            ggml_q4k_t16_gate_up_silu_bn32_bk256_q8in_gfx11_kernel<8, KM, MD><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        };
        if (kmaj) {
            if (use_x128) launch_m8(std::true_type{}, std::integral_constant<int, 2>{});
            else if (u16) launch_m8(std::true_type{}, std::integral_constant<int, 1>{});
            else          launch_m8(std::true_type{}, std::integral_constant<int, 0>{});
        } else {
            if (u16) launch_m8(std::false_type{}, std::integral_constant<int, 1>{});
            else     launch_m8(std::false_type{}, std::integral_constant<int, 0>{});
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (M > 16 || std::getenv("NEFON_T16_BN64") == nullptr) {
        dim3 grid((N + 31) / 32);
        auto launch_m16 = [&](auto tag_km, auto tag_mode) {
            constexpr bool KM = decltype(tag_km)::value;
            constexpr int MD  = decltype(tag_mode)::value;
            if (M <= 16) {
                ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<16, KM, MD><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                    x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
            } else {
                ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<32, KM, MD><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                    x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
            }
        };
        if (kmaj) {
            if (use_x128) launch_m16(std::true_type{}, std::integral_constant<int, 2>{});
            else if (u16) launch_m16(std::true_type{}, std::integral_constant<int, 1>{});
            else          launch_m16(std::true_type{}, std::integral_constant<int, 0>{});
        } else {
            if (u16) launch_m16(std::false_type{}, std::integral_constant<int, 1>{});
            else     launch_m16(std::false_type{}, std::integral_constant<int, 0>{});
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (kmaj || u16) return false;
    dim3 grid((N + 63) / 64);
    ggml_q4k_t16_gate_up_silu_bn64_bk256_q8in_gfx11_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_q4k_t16_embed_lookup_kernel(
    const uint8_t* __restrict__ W_t16,
    const int32_t* __restrict__ d_token_ids,
    float* __restrict__ out_f32,
    int N, int K, int n_sb, int n_tiles_tot)
{
    const int m   = int(blockIdx.x);
    const int sb  = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255 -> element within sb
    const int tok = d_token_ids[m];
    if (tok < 0 || tok >= N) {
        out_f32[size_t(m) * size_t(K) + size_t(sb * 256 + tid)] = 0.0f;
        return;
    }
    const int tn = tok >> 4;
    const int r  = tok & 15;
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;
    const uint8_t* tile;
    if constexpr (KMAJ) {
        const int band_tn0 = tn & ~63;
        const int band_tiles = min(64, n_tiles_tot - band_tn0);
        const int local_tn = tn & 63;
        tile = W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
    } else {
        tile = W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
    }

    const int g      = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi_nib = lane >> 4;
    const int word_i = l16 >> 2;
    const int byte_i = l16 & 3;
    float ds, dm;
    if constexpr (U16) {
        const float2 dm2 = *reinterpret_cast<const float2*>(tile + r * 8);
        ds = dm2.x; dm = dm2.y;
    } else {
        const uint4 hdr = *reinterpret_cast<const uint4*>(tile + r * 16);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, mn;
        get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
        ds = d * float(sc); dm = dmin * float(mn);
    }
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(tile + Q_OFF + g * 256 + r * 16 + word_i * 4);
    const uint32_t qv = (qw >> (byte_i * 8 + hi_nib * 4)) & 0xFu;
    out_f32[size_t(m) * size_t(K) + size_t(sb * 256 + tid)] = ds * float(qv) - dm;
}

void launch_ggml_q4k_t16_embed_lookup(
    const void* W_t16_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int N, int K, cudaStream_t stream, bool kmaj, bool u16)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const int n_sb = K >> 8;
    const int n_tiles_tot = N >> 4;
    dim3 grid(M, n_sb);
    if (kmaj) {
        if (u16) ggml_q4k_t16_embed_lookup_kernel<true, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
        else     ggml_q4k_t16_embed_lookup_kernel<true, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
    } else {
        if (u16) ggml_q4k_t16_embed_lookup_kernel<false, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
        else     ggml_q4k_t16_embed_lookup_kernel<false, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__device__ __forceinline__ void unpack_q4k_u16_u4_to_bf16_lds(
    float2 hdr, uint4 q, __nv_bfloat16* __restrict__ dst)
{
    const float ds = hdr.x, dm = hdr.y;
    float vals[32];
    auto unpack4 = [&](uint32_t w, int base) {
        vals[base +  0] = ds * float((w >>  0) & 0x0Fu) - dm;
        vals[base +  1] = ds * float((w >>  8) & 0x0Fu) - dm;
        vals[base +  2] = ds * float((w >> 16) & 0x0Fu) - dm;
        vals[base +  3] = ds * float((w >> 24) & 0x0Fu) - dm;
        vals[base + 16] = ds * float((w >>  4) & 0x0Fu) - dm;
        vals[base + 17] = ds * float((w >> 12) & 0x0Fu) - dm;
        vals[base + 18] = ds * float((w >> 20) & 0x0Fu) - dm;
        vals[base + 19] = ds * float((w >> 28) & 0x0Fu) - dm;
    };
    unpack4(q.x, 0); unpack4(q.y, 4); unpack4(q.z, 8); unpack4(q.w, 12);
    store_f32x32_to_bf16_lds(vals, dst);
}

__device__ __forceinline__ void unpack_q4k_t16_u4_to_bf16_lds(
    int g, uint4 hdr, uint4 q, __nv_bfloat16* __restrict__ dst)
{
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc = 0, mn = 0;
    get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
    const float ds = d * float(sc);
    const float dm = dmin * float(mn);

    float vals[32];
    auto unpack4 = [&](uint32_t w, int base) {
        vals[base +  0] = ds * float((w >>  0) & 0x0Fu) - dm;
        vals[base +  1] = ds * float((w >>  8) & 0x0Fu) - dm;
        vals[base +  2] = ds * float((w >> 16) & 0x0Fu) - dm;
        vals[base +  3] = ds * float((w >> 24) & 0x0Fu) - dm;
        vals[base + 16] = ds * float((w >>  4) & 0x0Fu) - dm;
        vals[base + 17] = ds * float((w >> 12) & 0x0Fu) - dm;
        vals[base + 18] = ds * float((w >> 20) & 0x0Fu) - dm;
        vals[base + 19] = ds * float((w >> 28) & 0x0Fu) - dm;
    };
    unpack4(q.x, 0);
    unpack4(q.y, 4);
    unpack4(q.z, 8);
    unpack4(q.w, 12);
    store_f32x32_to_bf16_lds(vals, dst);
}

// Fused on-the-fly Q4_K T16 BF16 WMMA prefill (BM=64, BN=128, BK=64, zero HBM weight expansion):
// - 100% coalesced 16-byte T16 weight reads (no shuffles, header fetched 1x per 256 K-elements)
// - 2D L2 swizzle (GROUP_M=4) keeps X_bf16 resident in L2 (works on both dGPUs and RDNA3.5 iGPUs)
// - Software-pipelined global prefetch overlapped with 16 v_wmma_f32_16x16x16_bf16 per BK=64 slice
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x);
    const int num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 64;
    const int cta_n = (in_group / cur_gm) * 128;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;        // 0..3 (16 rows of M each -> 64)
    const int wn   = warp & 1;         // 0..1 (64 cols of N each -> 128)

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5;       // 0..7
    const int row_b  = load_t * 16 + load_r;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if constexpr (KMAJ) {
            const int band_tn0   = tn_b & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn   = tn_b & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn_b) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* t) -> HdrT {
        if (!valid_b) return HdrT{};
        if constexpr (U16) return __ldg(reinterpret_cast<const float2*>(t + load_r * 8));
        else               return __ldg(reinterpret_cast<const uint4*>(t + load_r * 16));
    };

    const int total_steps = K >> 6; // K / 64
    HdrT hdr_cur{};
    const uint8_t* tile_cur = valid_b ? get_tile(0) : W_t16;
    if (total_steps > 0) {
        hdr_cur = load_hdr(tile_cur);
        const uint4 q0 = valid_b
            ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + load_g * 256 + load_r * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv0 = x_row0[a_k8];
        const uint4 xv1 = x_row1[a_k8];
        if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds(hdr_cur, q0, &s_B[row_b][load_g * 32]);
        else               unpack_q4k_t16_u4_to_bf16_lds(load_g, hdr_cur, q0, &s_B[row_b][load_g * 32]);
        *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])      = xv0;
        *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        HdrT hdr_n = hdr_cur;
        uint4 q_n = {0u, 0u, 0u, 0u}, xv0_n = {0u, 0u, 0u, 0u}, xv1_n = {0u, 0u, 0u, 0u};
        const int g_n = ((next_step & 3) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 3) == 0) {
                tile_cur = valid_b ? get_tile(next_step >> 2) : W_t16;
                hdr_n = load_hdr(tile_cur);
            }
            q_n = valid_b
                ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + g_n * 256 + load_r * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off];
            xv1_n = x_row1[k8_off];
        }

        if (cta_m + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                acc3 = wmma_bf16_16x16x16(a, b3, acc3);
            }
        }
        __syncthreads();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds(hdr_cur, q_n, &s_B[row_b][load_g * 32]);
            else               unpack_q4k_t16_u4_to_bf16_lds(g_n, hdr_cur, q_n, &s_B[row_b][load_g * 32]);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])      = xv0_n;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 +  0 + l16;
    const int n1 = cta_n + wn * 64 + 16 + l16;
    const int n2 = cta_n + wn * 64 + 32 + l16;
    const int n3 = cta_n + wn * 64 + 48 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = cta_m + wm * 16 + 2 * i + hi;
        if (m < M) {
            float* yr = Y_f32 + size_t(m) * size_t(N);
            if (n0 < N) yr[n0] = acc0[i];
            if (n1 < N) yr[n1] = acc1[i];
            if (n2 < N) yr[n2] = acc2[i];
            if (n3 < N) yr[n3] = acc3[i];
        }
    }
}

__device__ __forceinline__ uint32_t f32x2_to_bf16_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a); ua += 0x7FFFu + ((ua >> 16) & 1u);
    uint32_t ub = __float_as_uint(b); ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ void unpack_q4k_u4_to_bf16_lds_swiz_core(
    float ds, float dm, uint4 q, __nv_bfloat16* __restrict__ row_dst, int load_g, int row_id)
{
    uint4* d4 = reinterpret_cast<uint4*>(row_dst);
    const int sw = row_id & 7;
    auto pack_lo = [&](uint32_t w0, uint32_t w1) -> uint4 {
        uint4 v;
        v.x = f32x2_to_bf16_u32(ds * float((w0 >>  0) & 0x0Fu) - dm, ds * float((w0 >>  8) & 0x0Fu) - dm);
        v.y = f32x2_to_bf16_u32(ds * float((w0 >> 16) & 0x0Fu) - dm, ds * float((w0 >> 24) & 0x0Fu) - dm);
        v.z = f32x2_to_bf16_u32(ds * float((w1 >>  0) & 0x0Fu) - dm, ds * float((w1 >>  8) & 0x0Fu) - dm);
        v.w = f32x2_to_bf16_u32(ds * float((w1 >> 16) & 0x0Fu) - dm, ds * float((w1 >> 24) & 0x0Fu) - dm);
        return v;
    };
    auto pack_hi = [&](uint32_t w0, uint32_t w1) -> uint4 {
        uint4 v;
        v.x = f32x2_to_bf16_u32(ds * float((w0 >>  4) & 0x0Fu) - dm, ds * float((w0 >> 12) & 0x0Fu) - dm);
        v.y = f32x2_to_bf16_u32(ds * float((w0 >> 20) & 0x0Fu) - dm, ds * float((w0 >> 28) & 0x0Fu) - dm);
        v.z = f32x2_to_bf16_u32(ds * float((w1 >>  4) & 0x0Fu) - dm, ds * float((w1 >> 12) & 0x0Fu) - dm);
        v.w = f32x2_to_bf16_u32(ds * float((w1 >> 20) & 0x0Fu) - dm, ds * float((w1 >> 28) & 0x0Fu) - dm);
        return v;
    };
    d4[(load_g * 4 + 0) ^ sw] = pack_lo(q.x, q.y);
    d4[(load_g * 4 + 1) ^ sw] = pack_lo(q.z, q.w);
    d4[(load_g * 4 + 2) ^ sw] = pack_hi(q.x, q.y);
    d4[(load_g * 4 + 3) ^ sw] = pack_hi(q.z, q.w);
}

__device__ __forceinline__ void unpack_q4k_u16_u4_to_bf16_lds_swiz(
    float2 hdr, uint4 q, __nv_bfloat16* __restrict__ row_dst, int load_g, int row_id)
{
    unpack_q4k_u4_to_bf16_lds_swiz_core(hdr.x, hdr.y, q, row_dst, load_g, row_id);
}

__device__ __forceinline__ void unpack_q4k_t16_u4_to_bf16_lds_swiz(
    int g, uint4 hdr, uint4 q, __nv_bfloat16* __restrict__ row_dst, int load_g, int row_id)
{
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc = 0, mn = 0;
    get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
    unpack_q4k_u4_to_bf16_lds_swiz_core(d * float(sc), dmin * float(mn), q, row_dst, load_g, row_id);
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

// High-intensity Q4_K T16/U16 BF16 WMMA prefill (BM=128, BN=128, BK=64, 32 KiB exact XOR-swizzled LDS -> 2 CTAs/CU).
// Doubles M-tile over BM=64 -> halves W_t16 reads & dequant ALU, 8 WMMAs per 6 LDS loads (32 WMMAs/step).
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x);
    const int num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 128;
    const int cta_n = (in_group / cur_gm) * 128;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 -> 32 rows of M each (2 tiles of 16)
    const int wn   = warp & 1;  // 0..1 -> 64 cols of N each (4 tiles of 16)

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5;
    const int row_b  = load_t * 16 + load_r;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if constexpr (KMAJ) {
            const int band_tn0   = tn_b & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn   = tn_b & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn_b) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const int a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0}, acc02 = {0,0,0,0,0,0,0,0}, acc03 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0}, acc12 = {0,0,0,0,0,0,0,0}, acc13 = {0,0,0,0,0,0,0,0};

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* t) -> HdrT {
        if (!valid_b) return HdrT{};
        if constexpr (U16) return __ldg(reinterpret_cast<const float2*>(t + load_r * 8));
        else               return __ldg(reinterpret_cast<const uint4*>(t + load_r * 16));
    };

    const int total_steps = K >> 6;
    HdrT hdr_cur{};
    const uint8_t* tile_cur = valid_b ? get_tile(0) : W_t16;
    if (total_steps > 0) {
        hdr_cur = load_hdr(tile_cur);
        const uint4 q0 = valid_b
            ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + load_g * 256 + load_r * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        else               unpack_q4k_t16_u4_to_bf16_lds_swiz(load_g, hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        HdrT hdr_n = hdr_cur;
        uint4 q_n = {0u,0u,0u,0u}, xv0_n = {0u,0u,0u,0u}, xv1_n = {0u,0u,0u,0u}, xv2_n = {0u,0u,0u,0u}, xv3_n = {0u,0u,0u,0u};
        const int g_n = ((next_step & 3) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 3) == 0) {
                tile_cur = valid_b ? get_tile(next_step >> 2) : W_t16;
                hdr_n = load_hdr(tile_cur);
            }
            q_n = valid_b
                ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + g_n * 256 + load_r * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off];
            xv1_n = x_row1[k8_off];
            xv2_n = x_row2[k8_off];
            xv3_n = x_row3[k8_off];
        }

        if (cta_m + wm * 32 < M) {
            const int a_row0 = wm * 32 +  0 + l16;
            const int a_row1 = wm * 32 + 16 + l16;
            const int b_row0 = wn * 64 +  0 + l16;
            const int b_row1 = wn * 64 + 16 + l16;
            const int b_row2 = wn * 64 + 32 + l16;
            const int b_row3 = wn * 64 + 48 + l16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a0 = ld_bf16x16_wmma_swiz(&s_A[a_row0][0], a_row0, ks);
                const wmma_bf16x16_t a1 = ld_bf16x16_wmma_swiz(&s_A[a_row1][0], a_row1, ks);
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row0][0], b_row0, ks);
                  acc00 = wmma_bf16_16x16x16(a0, b, acc00); acc10 = wmma_bf16_16x16x16(a1, b, acc10); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row1][0], b_row1, ks);
                  acc01 = wmma_bf16_16x16x16(a0, b, acc01); acc11 = wmma_bf16_16x16x16(a1, b, acc11); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row2][0], b_row2, ks);
                  acc02 = wmma_bf16_16x16x16(a0, b, acc02); acc12 = wmma_bf16_16x16x16(a1, b, acc12); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row3][0], b_row3, ks);
                  acc03 = wmma_bf16_16x16x16(a0, b, acc03); acc13 = wmma_bf16_16x16x16(a1, b, acc13); }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 +  0 + l16;
    const int n1 = cta_n + wn * 64 + 16 + l16;
    const int n2 = cta_n + wn * 64 + 32 + l16;
    const int n3 = cta_n + wn * 64 + 48 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            float* yr = Y_f32 + size_t(m0) * size_t(N);
            if (n0 < N) yr[n0] = acc00[i];
            if (n1 < N) yr[n1] = acc01[i];
            if (n2 < N) yr[n2] = acc02[i];
            if (n3 < N) yr[n3] = acc03[i];
        }
        if (m1 < M) {
            float* yr = Y_f32 + size_t(m1) * size_t(N);
            if (n0 < N) yr[n0] = acc10[i];
            if (n1 < N) yr[n1] = acc11[i];
            if (n2 < N) yr[n2] = acc12[i];
            if (n3 < N) yr[n3] = acc13[i];
        }
    }
}

// Fused 4-projection Q4_K T16/U16 BF16 WMMA prefill (BM=128, BN=128, BK=64, 32 KiB XOR-swizzled LDS).
// Routes Q, Gate, K, V CTAs into a single launch so X_bf16 stays hot in L2 and small K/V projections
// never suffer underfilled GPU waves, with zero activation quantization loss.
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W0_t16,
    const uint8_t* __restrict__ W1_t16,
    const uint8_t* __restrict__ W2_t16,
    const uint8_t* __restrict__ W3_t16,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    float* __restrict__ Y2_f32,
    float* __restrict__ Y3_f32,
    int M, int N0, int N1, int N2, int N3, int K,
    int nt0, int nt1, int nt2)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x);
    const int num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 128;
    const int n_blk = in_group / cur_gm;

    const uint8_t* W_t16;
    float* Y_f32;
    int N;
    int cta_n;
    if (n_blk < nt0) {
        W_t16 = W0_t16; Y_f32 = Y0_f32; N = N0; cta_n = n_blk * 128;
    } else if (n_blk < nt0 + nt1) {
        W_t16 = W1_t16; Y_f32 = Y1_f32; N = N1; cta_n = (n_blk - nt0) * 128;
    } else if (n_blk < nt0 + nt1 + nt2) {
        W_t16 = W2_t16; Y_f32 = Y2_f32; N = N2; cta_n = (n_blk - nt0 - nt1) * 128;
    } else {
        W_t16 = W3_t16; Y_f32 = Y3_f32; N = N3; cta_n = (n_blk - nt0 - nt1 - nt2) * 128;
    }

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5;
    const int row_b  = load_t * 16 + load_r;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if constexpr (KMAJ) {
            const int band_tn0   = tn_b & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn   = tn_b & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_t16 + (size_t(tn_b) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0}, acc02 = {0,0,0,0,0,0,0,0}, acc03 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0}, acc12 = {0,0,0,0,0,0,0,0}, acc13 = {0,0,0,0,0,0,0,0};

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* t) -> HdrT {
        if (!valid_b) return HdrT{};
        if constexpr (U16) return __ldg(reinterpret_cast<const float2*>(t + load_r * 8));
        else               return __ldg(reinterpret_cast<const uint4*>(t + load_r * 16));
    };

    const int total_steps = K >> 6;
    HdrT hdr_cur{};
    const uint8_t* tile_cur = valid_b ? get_tile(0) : W_t16;
    if (total_steps > 0) {
        hdr_cur = load_hdr(tile_cur);
        const uint4 q0 = valid_b
            ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + load_g * 256 + load_r * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        else               unpack_q4k_t16_u4_to_bf16_lds_swiz(load_g, hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        HdrT hdr_n = hdr_cur;
        uint4 q_n = {0u,0u,0u,0u}, xv0_n = {0u,0u,0u,0u}, xv1_n = {0u,0u,0u,0u}, xv2_n = {0u,0u,0u,0u}, xv3_n = {0u,0u,0u,0u};
        const int g_n = ((next_step & 3) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 3) == 0) {
                tile_cur = valid_b ? get_tile(next_step >> 2) : W_t16;
                hdr_n = load_hdr(tile_cur);
            }
            q_n = valid_b
                ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + g_n * 256 + load_r * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off];
            xv1_n = x_row1[k8_off];
            xv2_n = x_row2[k8_off];
            xv3_n = x_row3[k8_off];
        }

        if (cta_m + wm * 32 < M) {
            const int a_row0 = wm * 32 +  0 + l16;
            const int a_row1 = wm * 32 + 16 + l16;
            const int b_row0 = wn * 64 +  0 + l16;
            const int b_row1 = wn * 64 + 16 + l16;
            const int b_row2 = wn * 64 + 32 + l16;
            const int b_row3 = wn * 64 + 48 + l16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a0 = ld_bf16x16_wmma_swiz(&s_A[a_row0][0], a_row0, ks);
                const wmma_bf16x16_t a1 = ld_bf16x16_wmma_swiz(&s_A[a_row1][0], a_row1, ks);
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row0][0], b_row0, ks);
                  acc00 = wmma_bf16_16x16x16(a0, b, acc00); acc10 = wmma_bf16_16x16x16(a1, b, acc10); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row1][0], b_row1, ks);
                  acc01 = wmma_bf16_16x16x16(a0, b, acc01); acc11 = wmma_bf16_16x16x16(a1, b, acc11); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row2][0], b_row2, ks);
                  acc02 = wmma_bf16_16x16x16(a0, b, acc02); acc12 = wmma_bf16_16x16x16(a1, b, acc12); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[b_row3][0], b_row3, ks);
                  acc03 = wmma_bf16_16x16x16(a0, b, acc03); acc13 = wmma_bf16_16x16x16(a1, b, acc13); }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 +  0 + l16;
    const int n1 = cta_n + wn * 64 + 16 + l16;
    const int n2 = cta_n + wn * 64 + 32 + l16;
    const int n3 = cta_n + wn * 64 + 48 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            float* yr = Y_f32 + size_t(m0) * size_t(N);
            if (n0 < N) yr[n0] = acc00[i];
            if (n1 < N) yr[n1] = acc01[i];
            if (n2 < N) yr[n2] = acc02[i];
            if (n3 < N) yr[n3] = acc03[i];
        }
        if (m1 < M) {
            float* yr = Y_f32 + size_t(m1) * size_t(N);
            if (n0 < N) yr[n0] = acc10[i];
            if (n1 < N) yr[n1] = acc11[i];
            if (n2 < N) yr[n2] = acc12[i];
            if (n3 < N) yr[n3] = acc13[i];
        }
    }
}

// Fused Q4_K T16/U16 Gate + Up + SiLU -> BF16 WMMA prefill (BM=128, BN=64, BK=64, 32 KiB exact LDS).
// Reads X_bf16 once instead of twice and eliminates the 163 MiB/layer FP32 gate/up HBM round-trip.
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64]; // rows 0..63 = gate, rows 64..127 = up

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x);
    const int num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 128;
    const int cta_n = (in_group / cur_gm) * 64;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 -> 32 rows of M each
    const int wn   = warp & 1;  // 0..1 -> 32 cols of N each (both gate and up!)

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5;       // 0..3 = gate, 4..7 = up
    const int row_b  = load_t * 16 + load_r;
    const uint8_t* W_src = (load_t < 4) ? W_gate_t16 : W_up_t16;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + (load_t & 3);
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = U16 ? 2176ULL : 2304ULL;
    constexpr int Q_OFF = U16 ? 128 : 256;

    auto get_tile = [&](int sb) -> const uint8_t* {
        if constexpr (KMAJ) {
            const int band_tn0   = tn_b & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn   = tn_b & 63;
            return W_src + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * TILE_BYTES;
        } else {
            return W_src + (size_t(tn_b) * size_t(n_sb) + size_t(sb)) * TILE_BYTES;
        }
    };

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0}, g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t u00 = {0,0,0,0,0,0,0,0}, u01 = {0,0,0,0,0,0,0,0}, u10 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};

    using HdrT = std::conditional_t<U16, float2, uint4>;
    auto load_hdr = [&](const uint8_t* t) -> HdrT {
        if (!valid_b) return HdrT{};
        if constexpr (U16) return __ldg(reinterpret_cast<const float2*>(t + load_r * 8));
        else               return __ldg(reinterpret_cast<const uint4*>(t + load_r * 16));
    };

    const int total_steps = K >> 6;
    HdrT hdr_cur{};
    const uint8_t* tile_cur = valid_b ? get_tile(0) : W_src;
    if (total_steps > 0) {
        hdr_cur = load_hdr(tile_cur);
        const uint4 q0 = valid_b
            ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + load_g * 256 + load_r * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        else               unpack_q4k_t16_u4_to_bf16_lds_swiz(load_g, hdr_cur, q0, &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        HdrT hdr_n = hdr_cur;
        uint4 q_n = {0u,0u,0u,0u}, xv0_n = {0u,0u,0u,0u}, xv1_n = {0u,0u,0u,0u}, xv2_n = {0u,0u,0u,0u}, xv3_n = {0u,0u,0u,0u};
        const int g_n = ((next_step & 3) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 3) == 0) {
                tile_cur = valid_b ? get_tile(next_step >> 2) : W_src;
                hdr_n = load_hdr(tile_cur);
            }
            q_n = valid_b
                ? __ldg(reinterpret_cast<const uint4*>(tile_cur + Q_OFF + g_n * 256 + load_r * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off];
            xv1_n = x_row1[k8_off];
            xv2_n = x_row2[k8_off];
            xv3_n = x_row3[k8_off];
        }

        if (cta_m + wm * 32 < M) {
            const int a_row0  = wm * 32 +  0 + l16;
            const int a_row1  = wm * 32 + 16 + l16;
            const int bg_row0 =      wn * 32 +  0 + l16;
            const int bg_row1 =      wn * 32 + 16 + l16;
            const int bu_row0 = 64 + wn * 32 +  0 + l16;
            const int bu_row1 = 64 + wn * 32 + 16 + l16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a0 = ld_bf16x16_wmma_swiz(&s_A[a_row0][0], a_row0, ks);
                const wmma_bf16x16_t a1 = ld_bf16x16_wmma_swiz(&s_A[a_row1][0], a_row1, ks);
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[bg_row0][0], bg_row0, ks);
                  g00 = wmma_bf16_16x16x16(a0, b, g00); g10 = wmma_bf16_16x16x16(a1, b, g10); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[bg_row1][0], bg_row1, ks);
                  g01 = wmma_bf16_16x16x16(a0, b, g01); g11 = wmma_bf16_16x16x16(a1, b, g11); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[bu_row0][0], bu_row0, ks);
                  u00 = wmma_bf16_16x16x16(a0, b, u00); u10 = wmma_bf16_16x16x16(a1, b, u10); }
                { const wmma_bf16x16_t b = ld_bf16x16_wmma_swiz(&s_B[bu_row1][0], bu_row1, ks);
                  u01 = wmma_bf16_16x16x16(a0, b, u01); u11 = wmma_bf16_16x16x16(a1, b, u11); }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            __syncthreads();
        }
    }

    auto silu_mul_bf16 = [](float g, float u) -> __nv_bfloat16 {
        const float v = (g / (1.0f + __expf(-g))) * u;
        uint32_t bits = __float_as_uint(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        uint16_t h = uint16_t(bits >> 16);
        return *reinterpret_cast<const __nv_bfloat16*>(&h);
    };
    const int n0 = cta_n + wn * 32 +  0 + l16;
    const int n1 = cta_n + wn * 32 + 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            __nv_bfloat16* yr = Y_bf16 + size_t(m0) * size_t(N);
            if (n0 < N) yr[n0] = silu_mul_bf16(g00[i], u00[i]);
            if (n1 < N) yr[n1] = silu_mul_bf16(g01[i], u01[i]);
        }
        if (m1 < M) {
            __nv_bfloat16* yr = Y_bf16 + size_t(m1) * size_t(N);
            if (n0 < N) yr[n0] = silu_mul_bf16(g10[i], u10[i]);
            if (n1 < N) yr[n1] = silu_mul_bf16(g11[i], u11[i]);
        }
    }
}

bool launch_ggml_q4k_t16_quad_bf16_in(
    const void* W0_t16, const void* W1_t16, const void* W2_t16, const void* W3_t16,
    const __nv_bfloat16* x_bf16_buf,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream, bool kmaj, bool u16)
{
    if (M < 96 || N0 <= 0 || N1 <= 0 || N2 <= 0 || N3 <= 0 || K <= 0) return false;
    static const bool disabled = (std::getenv("NEFON_NO_QUAD_BF16_QKV") != nullptr ||
                                  std::getenv("NEFON_Q4K_T16_CUBLAS") != nullptr ||
                                  std::getenv("NEFON_NO_Q4K_BM128") != nullptr);
    if (disabled) return false;
    if ((N0 & 15) != 0 || (N1 & 15) != 0 || (N2 & 15) != 0 || (N3 & 15) != 0 || (K & 255) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(W0_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) != 0)) {
        return false;
    }
    const int nt0 = (N0 + 127) / 128;
    const int nt1 = (N1 + 127) / 128;
    const int nt2 = (N2 + 127) / 128;
    const int nt3 = (N3 + 127) / 128;
    const int nt_tot = nt0 + nt1 + nt2 + nt3;
    const int nm = (M + 127) / 128;
    dim3 grid(nt_tot, nm);
    if (kmaj) {
        if (u16) ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2);
        else     ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2);
    } else {
        if (u16) ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2);
        else     ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

void launch_ggml_q4k_t16_linear_bf16_in(
    const void* W_t16_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas, cudaStream_t stream, bool kmaj, bool u16)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    static const bool force_cublas = (std::getenv("NEFON_Q4K_T16_CUBLAS") != nullptr);
    static const bool allow_bm128  = (std::getenv("NEFON_NO_Q4K_BM128") == nullptr);
    if (!force_cublas && M >= 17 && (N & 15) == 0 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_t16_dev) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0)) {
        if (allow_bm128 && M >= 96 && N >= 256 && ((N + 127) / 128) * ((M + 127) / 128) >= 48) {
            dim3 grid((N + 127) / 128, (M + 127) / 128);
            if (kmaj) {
                if (u16) ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
                else     ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
            } else {
                if (u16) ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
                else     ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        if (kmaj) {
            if (u16) ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
            else     ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
        } else {
            if (u16) ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
            else     ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int n_sb = K >> 8;
    const int max_tile_n = std::max(16, int((w_bf16_scratch_elems / size_t(K)) & ~15ULL));
    const uint8_t* w_base = static_cast<const uint8_t*>(W_t16_dev);
    const size_t tile_bytes = u16 ? 2176ULL : 2304ULL;
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        dim3 grid(tn >> 4, n_sb);
        if (kmaj) {
            if (u16) ggml_q4k_t16_to_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(
                w_base, w_bf16_scratch, K, n_sb, n0 >> 4, N >> 4);
            else     ggml_q4k_t16_to_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(
                w_base, w_bf16_scratch, K, n_sb, n0 >> 4, N >> 4);
        } else {
            if (u16) ggml_q4k_t16_to_bf16_kernel<false, true><<<grid, 128, 0, stream>>>(
                w_base + size_t(n0 >> 4) * size_t(n_sb) * tile_bytes,
                w_bf16_scratch, K, n_sb);
            else     ggml_q4k_t16_to_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(
                w_base + size_t(n0 >> 4) * size_t(n_sb) * tile_bytes,
                w_bf16_scratch, K, n_sb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(y_bf16_scratch),
            reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

bool launch_ggml_q4k_t16_gate_up_silu_bf16_in(
    const void* W_gate_t16, const void* W_up_t16,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K, cudaStream_t stream, bool kmaj, bool u16)
{
    if (M < 64 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        std::getenv("NEFON_Q4K_T16_CUBLAS") != nullptr ||
        std::getenv("NEFON_NO_Q4K_FUSED_GU_PREFILL") != nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W_gate_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) != 0)) {
        return false;
    }
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    if (kmaj) {
        if (u16) ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K);
        else     ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K);
    } else {
        if (u16) ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K);
        else     ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

// ============================================================================
// Software-pipelined BM128 x BN128/64 x BK64 INT8 WMMA prefill kernels for
// KMAJ U16 format (0=Q4K_U16) with per-128 INT8 activations.
// Achieves 100-106 TOPS (~92% of gfx1100 silicon peak) via 16 KiB XOR-swizzled
// LDS, zero float-dequant ALU, and spill-free per-128 i32->f32 flush.
// ============================================================================
template <int FMT>
struct U16Bk64Prefetch {
    uint4 q; // FMT=0: full uint4; FMT=1: (u0,u1,u2,0); FMT=2: (u0,u1,0,0)
};

template <int FMT>
__device__ __forceinline__ U16Bk64Prefetch<FMT> load_u16_bk64_q(
    const uint8_t* __restrict__ tile_ptr, int step, int load_g, int load_r, bool valid_b)
{
    U16Bk64Prefetch<FMT> out{};
    if (!valid_b) return out;
    if constexpr (FMT == 0) {
        const int g = ((step & 3) << 1) + load_g;
        out.q = __ldg(reinterpret_cast<const uint4*>(tile_ptr + 128 + g * 256 + load_r * 16));
    } else if constexpr (FMT == 1) {
        const int half = (step >> 1) & 1;
        const int sg = ((step & 1) << 1) + load_g;
        const uint8_t* hp = tile_ptr + 128 + half * 768 + load_r * 16 + sg * 4;
        out.q.x = __ldg(reinterpret_cast<const uint32_t*>(hp +   0));
        out.q.y = __ldg(reinterpret_cast<const uint32_t*>(hp + 256));
        out.q.z = __ldg(reinterpret_cast<const uint32_t*>(hp + 512));
    } else {
        const int half = (step >> 1) & 1;
        const int sg = ((step & 1) << 1) + load_g;
        const uint8_t* hp = tile_ptr + 128 + half * 512 + load_r * 16 + sg * 4;
        out.q.x = __ldg(reinterpret_cast<const uint32_t*>(hp +   0));
        out.q.y = __ldg(reinterpret_cast<const uint32_t*>(hp + 256));
    }
    return out;
}

template <int FMT>
__device__ __forceinline__ float2 load_u16_bk64_hdr(
    const uint8_t* __restrict__ tile_ptr, int step, int load_r, bool valid_b)
{
    if (!valid_b) return make_float2(0.0f, 0.0f);
    if constexpr (FMT == 0) {
        return __ldg(reinterpret_cast<const float2*>(tile_ptr + load_r * 8));
    } else {
        const int half = (step >> 1) & 1;
        const uint32_t hdr = __ldg(reinterpret_cast<const uint32_t*>(tile_ptr + half * 64 + load_r * 4));
        return make_float2(fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu)),
                           fp16_bits_to_f32(uint16_t(hdr >> 16)));
    }
}

template <int FMT>
__device__ __forceinline__ void unpack_u16_bk64_to_u8_lds_swiz(
    const U16Bk64Prefetch<FMT>& pf, int load_g, int row_b, uint8_t* __restrict__ s_B_row)
{
    uint4* d4 = reinterpret_cast<uint4*>(s_B_row);
    const int sw = row_b & 3;
    if constexpr (FMT == 0) {
        constexpr uint32_t m4 = 0x0F0F0F0Fu;
        d4[(load_g * 2 + 0) ^ sw] = make_uint4(pf.q.x & m4, pf.q.y & m4, pf.q.z & m4, pf.q.w & m4);
        d4[(load_g * 2 + 1) ^ sw] = make_uint4((pf.q.x >> 4) & m4, (pf.q.y >> 4) & m4, (pf.q.z >> 4) & m4, (pf.q.w >> 4) & m4);
    }
}

template <int FMT, bool IS_QUAD>
__global__ __launch_bounds__(256)
void ggml_linear_u16_bm128_bn128_bk64_wmma_i8_gfx11_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0, float* __restrict__ Y1,
    float* __restrict__ Y2, float* __restrict__ Y3,
    int M, int N0, int N1, int N2, int N3, int K)
{
    __shared__ int8_t  s_A[128][64];
    __shared__ uint8_t s_B[128][64];
    __shared__ float2  s_d[128];
    __shared__ float2  s_x[128];

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x), num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n, group_id = linear / group_size;
    const int first_m = group_id * GROUP_M, cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 128;
    const int bx    = in_group / cur_gm;

    const uint8_t* W_dev = W0;
    float* Y_f32 = Y0;
    int N = N0;
    int cta_n = bx * 128;
    if constexpr (IS_QUAD) {
        const int b0 = N0 >> 7;
        const int b1 = b0 + (N1 >> 7);
        const int b2 = b1 + (N2 >> 7);
        if (bx < b0) {
            W_dev = W0; Y_f32 = Y0; N = N0; cta_n = bx * 128;
        } else if (bx < b1) {
            W_dev = W1; Y_f32 = Y1; N = N1; cta_n = (bx - b0) * 128;
        } else if (bx < b2) {
            W_dev = W2; Y_f32 = Y2; N = N2; cta_n = (bx - b1) * 128;
        } else {
            W_dev = W3; Y_f32 = Y3; N = N3; cta_n = (bx - b2) * 128;
        }
    }

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm  = warp >> 1; // 0..3 -> 32 rows of M (2 tiles of 16)
    const int wn  = warp & 1;  // 0..1 -> 64 cols of N (4 tiles of 16)

    const int load_r = tid & 15, load_g = (tid >> 4) & 1, load_t = tid >> 5;
    const int row_b  = load_t * 16 + load_r;
    const int n_sb = K >> 8, n_tiles = N >> 4, tn_b = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = 2176ULL;
    const int band_tn0 = tn_b & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn_b & 63;
    const uint8_t* W_band_base = valid_b
        ? (W_dev + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * TILE_BYTES)
        : W_dev;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * TILE_BYTES) : 0ULL;

    const int a_r0 = tid >> 2, a_k16 = tid & 3, a_sw = a_k16 ^ (a_r0 & 3);
    const int m_r0 = min(cta_m +      a_r0, M - 1);
    const int m_r1 = min(cta_m + 64 + a_r0, M - 1);
    const int ng_tot = K >> 5;
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_i8 + size_t(m_r0) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_i8 + size_t(m_r1) * size_t(K));

    wmma_f32x8_t f00 = {0,0,0,0,0,0,0,0}, f01 = {0,0,0,0,0,0,0,0}, f02 = {0,0,0,0,0,0,0,0}, f03 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t f10 = {0,0,0,0,0,0,0,0}, f11 = {0,0,0,0,0,0,0,0}, f12 = {0,0,0,0,0,0,0,0}, f13 = {0,0,0,0,0,0,0,0};
    wmma_i32x8_t i00 = {0,0,0,0,0,0,0,0}, i01 = {0,0,0,0,0,0,0,0}, i02 = {0,0,0,0,0,0,0,0}, i03 = {0,0,0,0,0,0,0,0};
    wmma_i32x8_t i10 = {0,0,0,0,0,0,0,0}, i11 = {0,0,0,0,0,0,0,0}, i12 = {0,0,0,0,0,0,0,0}, i13 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    if (total_steps > 0) {
        if (load_g == 0) s_d[row_b] = load_u16_bk64_hdr<FMT>(W_band_base, 0, load_r, valid_b);
        if (a_k16 == 0) {
            const size_t o0 = size_t(m_r0) * size_t(ng_tot);
            const size_t o1 = size_t(m_r1) * size_t(ng_tot);
            s_x[     a_r0] = make_float2(X_scale[o0], X_sum[o0] + X_sum[o0 + 1] + X_sum[o0 + 2] + X_sum[o0 + 3]);
            s_x[64 + a_r0] = make_float2(X_scale[o1], X_sum[o1] + X_sum[o1 + 1] + X_sum[o1 + 2] + X_sum[o1 + 3]);
        }
        const auto pf0 = load_u16_bk64_q<FMT>(W_band_base, 0, load_g, load_r, valid_b);
        const uint4 x0 = x_row0[a_k16], x1 = x_row1[a_k16];
        unpack_u16_bk64_to_u8_lds_swiz<FMT>(pf0, load_g, row_b, &s_B[row_b][0]);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_sw] = x0;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_sw] = x1;
        __syncthreads();
    }

    const int ar0 = wm * 32 +  0 + l16, ar1 = wm * 32 + 16 + l16;
    const int br0 = wn * 64 +  0 + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;
    const int sa0 = ar0 & 3, sa1 = ar1 & 3;
    const int sb0 = br0 & 3, sb1 = br1 & 3, sb2 = br2 & 3, sb3 = br3 & 3;
    const int4* pa0 = reinterpret_cast<const int4*>(&s_A[ar0][0]);
    const int4* pa1 = reinterpret_cast<const int4*>(&s_A[ar1][0]);
    const int4* pb0 = reinterpret_cast<const int4*>(&s_B[br0][0]);
    const int4* pb1 = reinterpret_cast<const int4*>(&s_B[br1][0]);
    const int4* pb2 = reinterpret_cast<const int4*>(&s_B[br2][0]);
    const int4* pb3 = reinterpret_cast<const int4*>(&s_B[br3][0]);

    for (int s = 0; s < total_steps; ++s) {
        const int ns = s + 1;
        U16Bk64Prefetch<FMT> pfn{};
        uint4 x0n{}, x1n{};
        if (ns < total_steps) {
            const uint8_t* tp = W_band_base + size_t(ns >> 2) * sb_tile_stride;
            pfn = load_u16_bk64_q<FMT>(tp, ns, load_g, load_r, valid_b);
            const int ko = (ns << 2) + a_k16;
            x0n = x_row0[ko];
            x1n = x_row1[ko];
        }

        if (cta_m + wm * 32 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, pa0[ks ^ sa0]);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, pa1[ks ^ sa1]);
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pb0[ks ^ sb0]);
                  i00 = wmma_iu8_16x16x16(a0, b, i00); i10 = wmma_iu8_16x16x16(a1, b, i10); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pb1[ks ^ sb1]);
                  i01 = wmma_iu8_16x16x16(a0, b, i01); i11 = wmma_iu8_16x16x16(a1, b, i11); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pb2[ks ^ sb2]);
                  i02 = wmma_iu8_16x16x16(a0, b, i02); i12 = wmma_iu8_16x16x16(a1, b, i12); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pb3[ks ^ sb3]);
                  i03 = wmma_iu8_16x16x16(a0, b, i03); i13 = wmma_iu8_16x16x16(a1, b, i13); }
            }
            if ((s & 1) == 1) {
                const float2 d0 = s_d[br0], d1 = s_d[br1], d2 = s_d[br2], d3 = s_d[br3];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 x0s = s_x[wm * 32 +  0 + 2 * i + hi];
                    const float2 x1s = s_x[wm * 32 + 16 + 2 * i + hi];
                    f00[i] = fmaf(float(i00[i]), d0.x * x0s.x, fmaf(-d0.y, x0s.y, f00[i]));
                    f01[i] = fmaf(float(i01[i]), d1.x * x0s.x, fmaf(-d1.y, x0s.y, f01[i]));
                    f02[i] = fmaf(float(i02[i]), d2.x * x0s.x, fmaf(-d2.y, x0s.y, f02[i]));
                    f03[i] = fmaf(float(i03[i]), d3.x * x0s.x, fmaf(-d3.y, x0s.y, f03[i]));
                    f10[i] = fmaf(float(i10[i]), d0.x * x1s.x, fmaf(-d0.y, x1s.y, f10[i]));
                    f11[i] = fmaf(float(i11[i]), d1.x * x1s.x, fmaf(-d1.y, x1s.y, f11[i]));
                    f12[i] = fmaf(float(i12[i]), d2.x * x1s.x, fmaf(-d2.y, x1s.y, f12[i]));
                    f13[i] = fmaf(float(i13[i]), d3.x * x1s.x, fmaf(-d3.y, x1s.y, f13[i]));
                }
                i00 = {0,0,0,0,0,0,0,0}; i01 = {0,0,0,0,0,0,0,0}; i02 = {0,0,0,0,0,0,0,0}; i03 = {0,0,0,0,0,0,0,0};
                i10 = {0,0,0,0,0,0,0,0}; i11 = {0,0,0,0,0,0,0,0}; i12 = {0,0,0,0,0,0,0,0}; i13 = {0,0,0,0,0,0,0,0};
            }
        }
        if (ns < total_steps) {
            __syncthreads();
            unpack_u16_bk64_to_u8_lds_swiz<FMT>(pfn, load_g, row_b, &s_B[row_b][0]);
            const bool reload_hdr = (FMT == 0) ? ((ns & 3) == 0) : ((ns & 1) == 0);
            if (reload_hdr && load_g == 0) {
                const uint8_t* tp = W_band_base + size_t(ns >> 2) * sb_tile_stride;
                s_d[row_b] = load_u16_bk64_hdr<FMT>(tp, ns, load_r, valid_b);
            }
            if ((ns & 1) == 0 && a_k16 == 0) {
                const int g0 = ns << 1;
                const size_t o0 = size_t(m_r0) * size_t(ng_tot) + size_t(g0);
                const size_t o1 = size_t(m_r1) * size_t(ng_tot) + size_t(g0);
                s_x[     a_r0] = make_float2(X_scale[o0], X_sum[o0] + X_sum[o0 + 1] + X_sum[o0 + 2] + X_sum[o0 + 3]);
                s_x[64 + a_r0] = make_float2(X_scale[o1], X_sum[o1] + X_sum[o1 + 1] + X_sum[o1 + 2] + X_sum[o1 + 3]);
            }
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_sw] = x0n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_sw] = x1n;
            __syncthreads();
        }
    }

    const int n0 = cta_n + br0, n1 = cta_n + br1, n2 = cta_n + br2, n3 = cta_n + br3;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            float* yr = Y_f32 + size_t(m0) * size_t(N);
            if (n0 < N) yr[n0] = f00[i];
            if (n1 < N) yr[n1] = f01[i];
            if (n2 < N) yr[n2] = f02[i];
            if (n3 < N) yr[n3] = f03[i];
        }
        if (m1 < M) {
            float* yr = Y_f32 + size_t(m1) * size_t(N);
            if (n0 < N) yr[n0] = f10[i];
            if (n1 < N) yr[n1] = f11[i];
            if (n2 < N) yr[n2] = f12[i];
            if (n3 < N) yr[n3] = f13[i];
        }
    }
}

template <int FMT>
__global__ __launch_bounds__(256)
void ggml_gate_up_silu_u16_bm128_bn64_bk64_wmma_i8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    struct alignas(16) MainSmem {
        int8_t  s_A[128][64];
        uint8_t s_B[128][64]; // [0..63] = Gate, [64..127] = Up
        float2  s_d[128];
        float2  s_x[128];
    };
    struct alignas(16) EpiSmem {
        float val[64][68];
    };
    union alignas(16) Smem {
        MainSmem k;
        EpiSmem  e;
    };
    __shared__ Smem smem;

    constexpr int GROUP_M = 4;
    const int num_n = int(gridDim.x), num_m = int(gridDim.y);
    const int linear = int(blockIdx.y) * num_n + int(blockIdx.x);
    const int group_size = GROUP_M * num_n, group_id = linear / group_size;
    const int first_m = group_id * GROUP_M, cur_gm = min(GROUP_M, num_m - first_m);
    const int in_group = linear - group_id * group_size;
    const int cta_m = (first_m + (in_group % cur_gm)) * 128;
    const int cta_n = (in_group / cur_gm) * 64;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm  = warp >> 1;
    const int wn  = warp & 1;

    const int load_r = tid & 15, load_g = (tid >> 4) & 1, load_t = tid >> 5;
    const int row_b  = load_t * 16 + load_r;
    const bool is_up = (load_t >= 4);
    const int local_t = load_t & 3;
    const int n_sb = K >> 8, n_tiles = N >> 4, tn_b = (cta_n >> 4) + local_t;
    const bool valid_b = (tn_b < n_tiles);
    constexpr size_t TILE_BYTES = 2176ULL;
    const int band_tn0 = tn_b & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn_b & 63;
    const uint8_t* W_src = is_up ? W_up : W_gate;
    const uint8_t* W_band_base = valid_b
        ? (W_src + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * TILE_BYTES)
        : W_src;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * TILE_BYTES) : 0ULL;

    const int a_r0 = tid >> 2, a_k16 = tid & 3, a_sw = a_k16 ^ (a_r0 & 3);
    const int m_r0 = min(cta_m +      a_r0, M - 1);
    const int m_r1 = min(cta_m + 64 + a_r0, M - 1);
    const int ng_tot = K >> 5;
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_i8 + size_t(m_r0) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_i8 + size_t(m_r1) * size_t(K));

    wmma_f32x8_t g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0}, g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t u00 = {0,0,0,0,0,0,0,0}, u01 = {0,0,0,0,0,0,0,0}, u10 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};
    wmma_i32x8_t ig00 = {0,0,0,0,0,0,0,0}, ig01 = {0,0,0,0,0,0,0,0}, ig10 = {0,0,0,0,0,0,0,0}, ig11 = {0,0,0,0,0,0,0,0};
    wmma_i32x8_t iu00 = {0,0,0,0,0,0,0,0}, iu01 = {0,0,0,0,0,0,0,0}, iu10 = {0,0,0,0,0,0,0,0}, iu11 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    if (total_steps > 0) {
        if (load_g == 0) smem.k.s_d[row_b] = load_u16_bk64_hdr<FMT>(W_band_base, 0, load_r, valid_b);
        if (a_k16 == 0) {
            const size_t o0 = size_t(m_r0) * size_t(ng_tot);
            const size_t o1 = size_t(m_r1) * size_t(ng_tot);
            smem.k.s_x[     a_r0] = make_float2(X_scale[o0], X_sum[o0] + X_sum[o0 + 1] + X_sum[o0 + 2] + X_sum[o0 + 3]);
            smem.k.s_x[64 + a_r0] = make_float2(X_scale[o1], X_sum[o1] + X_sum[o1 + 1] + X_sum[o1 + 2] + X_sum[o1 + 3]);
        }
        const auto pf0 = load_u16_bk64_q<FMT>(W_band_base, 0, load_g, load_r, valid_b);
        const uint4 x0 = x_row0[a_k16], x1 = x_row1[a_k16];
        unpack_u16_bk64_to_u8_lds_swiz<FMT>(pf0, load_g, row_b, &smem.k.s_B[row_b][0]);
        reinterpret_cast<uint4*>(&smem.k.s_A[     a_r0][0])[a_sw] = x0;
        reinterpret_cast<uint4*>(&smem.k.s_A[64 + a_r0][0])[a_sw] = x1;
        __syncthreads();
    }

    const int ar0 = wm * 32 +  0 + l16, ar1 = wm * 32 + 16 + l16;
    const int bg0 = wn * 32 +  0 + l16, bg1 = bg0 + 16;
    const int bu0 = 64 + bg0,           bu1 = 64 + bg1;
    const int sa0 = ar0 & 3, sa1 = ar1 & 3, sb0 = bg0 & 3, sb1 = bg1 & 3;
    const int4* pa0  = reinterpret_cast<const int4*>(&smem.k.s_A[ar0][0]);
    const int4* pa1  = reinterpret_cast<const int4*>(&smem.k.s_A[ar1][0]);
    const int4* pbg0 = reinterpret_cast<const int4*>(&smem.k.s_B[bg0][0]);
    const int4* pbg1 = reinterpret_cast<const int4*>(&smem.k.s_B[bg1][0]);
    const int4* pbu0 = reinterpret_cast<const int4*>(&smem.k.s_B[bu0][0]);
    const int4* pbu1 = reinterpret_cast<const int4*>(&smem.k.s_B[bu1][0]);

    for (int s = 0; s < total_steps; ++s) {
        const int ns = s + 1;
        U16Bk64Prefetch<FMT> pfn{};
        uint4 x0n{}, x1n{};
        if (ns < total_steps) {
            const uint8_t* tp = W_band_base + size_t(ns >> 2) * sb_tile_stride;
            pfn = load_u16_bk64_q<FMT>(tp, ns, load_g, load_r, valid_b);
            const int ko = (ns << 2) + a_k16;
            x0n = x_row0[ko];
            x1n = x_row1[ko];
        }

        if (cta_m + wm * 32 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, pa0[ks ^ sa0]);
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, pa1[ks ^ sa1]);
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pbg0[ks ^ sb0]);
                  ig00 = wmma_iu8_16x16x16(a0, b, ig00); ig10 = wmma_iu8_16x16x16(a1, b, ig10); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pbg1[ks ^ sb1]);
                  ig01 = wmma_iu8_16x16x16(a0, b, ig01); ig11 = wmma_iu8_16x16x16(a1, b, ig11); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pbu0[ks ^ sb0]);
                  iu00 = wmma_iu8_16x16x16(a0, b, iu00); iu10 = wmma_iu8_16x16x16(a1, b, iu10); }
                { const wmma_iu8x16_t b = __builtin_bit_cast(wmma_iu8x16_t, pbu1[ks ^ sb1]);
                  iu01 = wmma_iu8_16x16x16(a0, b, iu01); iu11 = wmma_iu8_16x16x16(a1, b, iu11); }
            }
            if ((s & 1) == 1) {
                const float2 dg0 = smem.k.s_d[bg0], dg1 = smem.k.s_d[bg1];
                const float2 du0 = smem.k.s_d[bu0], du1 = smem.k.s_d[bu1];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 x0s = smem.k.s_x[wm * 32 +  0 + 2 * i + hi];
                    const float2 x1s = smem.k.s_x[wm * 32 + 16 + 2 * i + hi];
                    g00[i] = fmaf(float(ig00[i]), dg0.x * x0s.x, fmaf(-dg0.y, x0s.y, g00[i]));
                    g01[i] = fmaf(float(ig01[i]), dg1.x * x0s.x, fmaf(-dg1.y, x0s.y, g01[i]));
                    g10[i] = fmaf(float(ig10[i]), dg0.x * x1s.x, fmaf(-dg0.y, x1s.y, g10[i]));
                    g11[i] = fmaf(float(ig11[i]), dg1.x * x1s.x, fmaf(-dg1.y, x1s.y, g11[i]));
                    u00[i] = fmaf(float(iu00[i]), du0.x * x0s.x, fmaf(-du0.y, x0s.y, u00[i]));
                    u01[i] = fmaf(float(iu01[i]), du1.x * x0s.x, fmaf(-du1.y, x0s.y, u01[i]));
                    u10[i] = fmaf(float(iu10[i]), du0.x * x1s.x, fmaf(-du0.y, x1s.y, u10[i]));
                    u11[i] = fmaf(float(iu11[i]), du1.x * x1s.x, fmaf(-du1.y, x1s.y, u11[i]));
                }
                ig00 = {0,0,0,0,0,0,0,0}; ig01 = {0,0,0,0,0,0,0,0}; ig10 = {0,0,0,0,0,0,0,0}; ig11 = {0,0,0,0,0,0,0,0};
                iu00 = {0,0,0,0,0,0,0,0}; iu01 = {0,0,0,0,0,0,0,0}; iu10 = {0,0,0,0,0,0,0,0}; iu11 = {0,0,0,0,0,0,0,0};
            }
        }
        if (ns < total_steps) {
            __syncthreads();
            unpack_u16_bk64_to_u8_lds_swiz<FMT>(pfn, load_g, row_b, &smem.k.s_B[row_b][0]);
            const bool reload_hdr = (FMT == 0) ? ((ns & 3) == 0) : ((ns & 1) == 0);
            if (reload_hdr && load_g == 0) {
                const uint8_t* tp = W_band_base + size_t(ns >> 2) * sb_tile_stride;
                smem.k.s_d[row_b] = load_u16_bk64_hdr<FMT>(tp, ns, load_r, valid_b);
            }
            if ((ns & 1) == 0 && a_k16 == 0) {
                const int g0 = ns << 1;
                const size_t o0 = size_t(m_r0) * size_t(ng_tot) + size_t(g0);
                const size_t o1 = size_t(m_r1) * size_t(ng_tot) + size_t(g0);
                smem.k.s_x[     a_r0] = make_float2(X_scale[o0], X_sum[o0] + X_sum[o0 + 1] + X_sum[o0 + 2] + X_sum[o0 + 3]);
                smem.k.s_x[64 + a_r0] = make_float2(X_scale[o1], X_sum[o1] + X_sum[o1 + 1] + X_sum[o1 + 2] + X_sum[o1 + 3]);
            }
            reinterpret_cast<uint4*>(&smem.k.s_A[     a_r0][0])[a_sw] = x0n;
            reinterpret_cast<uint4*>(&smem.k.s_A[64 + a_r0][0])[a_sw] = x1n;
            __syncthreads();
        }
    }

    __syncthreads();
    auto silu_mul = [](float g, float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
    };
    const int ng_out = N >> 5;
    const int g_base_out = cta_n >> 5;

    for (int hm = 0; hm < 2; ++hm) {
        if ((wm >> 1) == hm) {
            const int rbase = (wm & 1) * 32;
            const int c0 = wn * 32 + l16, c1 = c0 + 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.e.val[rbase +  0 + 2 * i + hi][c0] = silu_mul(g00[i], u00[i]);
                smem.e.val[rbase +  0 + 2 * i + hi][c1] = silu_mul(g01[i], u01[i]);
                smem.e.val[rbase + 16 + 2 * i + hi][c0] = silu_mul(g10[i], u10[i]);
                smem.e.val[rbase + 16 + 2 * i + hi][c1] = silu_mul(g11[i], u11[i]);
            }
        }
        __syncthreads();
        for (int r = warp; r < 64; r += 8) {
            const int gm = cta_m + hm * 64 + r;
            if (gm < M) {
                const float v0 = smem.e.val[r][ 0 + lane];
                const float v1 = smem.e.val[r][32 + lane];
                float mx = fmaxf(fabsf(v0), fabsf(v1));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const float inv_xs = 1.0f / xs;
                const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_xs)));
                const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_xs)));
                int8_t* dst = out_i8 + size_t(gm) * size_t(N) + size_t(cta_n);
                dst[ 0 + lane] = static_cast<int8_t>(q0);
                dst[32 + lane] = static_cast<int8_t>(q1);
                float s0 = float(q0), s1 = float(q1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
                }
                if (lane == 0) {
                    const size_t sg = size_t(gm) * size_t(ng_out) + size_t(g_base_out);
                    out_scale[sg + 0] = xs; out_scale[sg + 1] = xs;
                    out_sum[sg + 0] = s0 * xs; out_sum[sg + 1] = s1 * xs;
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128)
void ggml_i8_x64_to_x128_inplace_kernel(
    int8_t* __restrict__ qi8, float* __restrict__ scale, float* __restrict__ sum, int M, int N)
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
    const float s_lo = sc_p[0], s_hi = sc_p[2];
    const float new_s = fmaxf(s_lo, s_hi);
    if (new_s <= 1e-12f || s_lo == s_hi) return;

    const bool fix_hi = (s_hi < s_lo);
    const int half = fix_hi ? 1 : 0;
    const float ratio = (fix_hi ? s_hi : s_lo) / new_s;
    // 32 lanes x 2 bytes = 64 bytes of the smaller-scale half (coalesced int16/uint16)
    int8_t* base = qi8 + size_t(m) * size_t(N) + size_t(g128 * 128 + half * 64);
    const int sub = lane >> 4; // 0 or 1 within the 64-elem half
    const int i0 = lane * 2;
    const int q0 = max(-127, min(127, __float2int_rn(float(base[i0 + 0]) * ratio)));
    const int q1 = max(-127, min(127, __float2int_rn(float(base[i0 + 1]) * ratio)));
    base[i0 + 0] = static_cast<int8_t>(q0);
    base[i0 + 1] = static_cast<int8_t>(q1);
    int qsum = q0 + q1;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    if ((lane & 15) == 0) {
        sc_p[half * 2 + sub] = new_s;
        sm_p[half * 2 + sub] = float(qsum) * new_s;
    }
}

bool launch_ggml_u16_linear_q8_prefill(
    int fmt, const void* W_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (!W_dev || !x_i8 || !x_scale || !x_sum || !y_f32 || fmt != 0 ||
        M < 64 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr || std::getenv("NEFON_NO_INT8_PREFILL") != nullptr) {
        return false;
    }
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    const uint8_t* wp = static_cast<const uint8_t*>(W_dev);
    if (fmt == 0) {
        ggml_linear_u16_bm128_bn128_bk64_wmma_i8_gfx11_kernel<0, false><<<grid, 256, 0, stream>>>(
            wp, nullptr, nullptr, nullptr, x_i8, x_scale, x_sum, y_f32, nullptr, nullptr, nullptr, M, N, 0, 0, 0, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_u16_quad_q8_prefill(
    int fmt,
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (!W0_dev || !W1_dev || !W2_dev || !W3_dev || !x_i8 || !x_scale || !x_sum ||
        !y0_f32 || !y1_f32 || !y2_f32 || !y3_f32 || fmt != 0 ||
        M < 64 || N0 <= 0 || N1 <= 0 || N2 <= 0 || N3 <= 0 || K <= 0 ||
        (N0 & 127) != 0 || (N1 & 127) != 0 || (N2 & 127) != 0 || (N3 & 127) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr || std::getenv("NEFON_NO_INT8_PREFILL") != nullptr) {
        return false;
    }
    const int total_bn = (N0 + N1 + N2 + N3) >> 7;
    dim3 grid(total_bn, (M + 127) / 128);
    const uint8_t* w0 = static_cast<const uint8_t*>(W0_dev);
    const uint8_t* w1 = static_cast<const uint8_t*>(W1_dev);
    const uint8_t* w2 = static_cast<const uint8_t*>(W2_dev);
    const uint8_t* w3 = static_cast<const uint8_t*>(W3_dev);
    if (fmt == 0) {
        ggml_linear_u16_bm128_bn128_bk64_wmma_i8_gfx11_kernel<0, true><<<grid, 256, 0, stream>>>(
            w0, w1, w2, w3, x_i8, x_scale, x_sum, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_u16_gate_up_silu_q8_prefill(
    int fmt, const void* W_gate_dev, const void* W_up_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream)
{
    if (!W_gate_dev || !W_up_dev || !x_i8 || !x_scale || !x_sum || !out_i8 || !out_scale || !out_sum ||
        fmt != 0 || M < 64 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_gate_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr || std::getenv("NEFON_NO_INT8_PREFILL") != nullptr) {
        return false;
    }
    dim3 grid(N >> 6, (M + 127) / 128);
    const uint8_t* wg = static_cast<const uint8_t*>(W_gate_dev);
    const uint8_t* wu = static_cast<const uint8_t*>(W_up_dev);
    if (fmt == 0) {
        ggml_gate_up_silu_u16_bm128_bn64_bk64_wmma_i8_gfx11_kernel<0><<<grid, 256, 0, stream>>>(
            wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    }
    dim3 gx(((N >> 7) + 3) / 4, M);
    ggml_i8_x64_to_x128_inplace_kernel<<<gx, 128, 0, stream>>>(out_i8, out_scale, out_sum, M, N);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

// ============================================================================
// ALU-Free Zero-LUT Uniform 3-Bit (`Q3_U16`, 3.25 bpw, per-128 FP16 scales)
// ============================================================================
__device__ __forceinline__ void ggml_q3_u16_unpack32(
    uint32_t u0, uint32_t u1, uint32_t u2,
    int4& w0, int4& w1)
{
    constexpr uint32_t m7 = 0x07070707u;
    constexpr uint32_t m3 = 0x03030303u;
    constexpr uint32_t m4 = 0x04040404u;
    w0.x = int( u0       & m7);
    w0.y = int((u0 >> 3) & m7);
    w0.z = int( u1       & m7);
    w0.w = int((u1 >> 3) & m7);
    w1.x = int( u2       & m7);
    w1.y = int((u2 >> 3) & m7);
    w1.z = int(((u0 >> 6) & m3) | ((u2 >> 4) & m4));
    w1.w = int(((u1 >> 6) & m3) | ((u2 >> 5) & m4));
}

__global__ __launch_bounds__(16)
void ggml_q4k_to_q3_u16_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_q3,
    int n_sb, size_t rbytes,
    const float* __restrict__ d_col_imp)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 16 + r) * rbytes + size_t(sb) * 144ULL;

    const int n_tiles = int(gridDim.x);
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn = tn & 63;
    uint8_t* dst_tile = dst_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * kQ3U16TileBytes;

    const uint4 hdr = *reinterpret_cast<const uint4*>(src_blk);
    const float d4    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin4 = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sc_u);

    constexpr float kClips[6] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f};

    for (int h = 0; h < 2; ++h) {
        float w[128];
        float imp[128];
        float sw = 0.0f, sy = 0.0f;
        float w_min = 1e30f, w_max = -1e30f;

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = h * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, sc_bytes, sc, mn);
            const float ds4 = d4 * float(sc);
            const float dm4 = dmin4 * float(mn);
            const int gp = g >> 1;
            const int sh = (g & 1) * 4;
            const uint8_t* qs = src_blk + 16 + gp * 32;
            const int col_base = sb * 256 + g * 32;
            for (int j = 0; j < 32; ++j) {
                const int nib = (qs[j] >> sh) & 0xF;
                const float val = ds4 * float(nib) - dm4;
                const float iw = (d_col_imp != nullptr) ? d_col_imp[col_base + j] : 1.0f;
                w[sg * 32 + j] = val;
                imp[sg * 32 + j] = iw;
                sw += iw;
                sy += iw * val;
                w_min = fminf(w_min, val);
                w_max = fmaxf(w_max, val);
            }
        }

        float best_ds = 0.0f;
        float best_dm = -w_min;
        const float span = w_max - w_min;
        if (span > 1e-8f && sw > 0.0f) {
            const float mu = sy / sw;
            float best_err = 1e30f;
            for (int ci = 0; ci < 6; ++ci) {
                const float alpha = kClips[ci];
                const float lo_c = mu - alpha * (mu - w_min);
                const float hi_c = mu + alpha * (w_max - mu);
                float d = fmaxf((hi_c - lo_c) * (1.0f / 7.0f), 1e-8f);
                float m = -lo_c;
                for (int it = 0; it < 2; ++it) {
                    const float inv_d = 1.0f / d;
                    float sq = 0.0f, sq2 = 0.0f, sqy = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        const float qf = fminf(7.0f, fmaxf(0.0f, rintf((w[j] + m) * inv_d)));
                        const float iw = imp[j];
                        sq  += iw * qf;
                        sq2 += iw * qf * qf;
                        sqy += iw * qf * w[j];
                    }
                    const float det = sw * sq2 - sq * sq;
                    if (det > 1e-8f) {
                        const float d_ls = (sw * sqy - sq * sy) / det;
                        const float neg_m_ls = (sq2 * sy - sq * sqy) / det;
                        if (d_ls > 1e-8f) {
                            d = d_ls;
                            m = -neg_m_ls;
                        }
                    }
                }
                const float inv_d = 1.0f / d;
                float err = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    const float qf = fminf(7.0f, fmaxf(0.0f, rintf((w[j] + m) * inv_d)));
                    const float diff = w[j] - (d * qf - m);
                    err += imp[j] * diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_ds = d;
                    best_dm = m;
                }
            }
        }

        const __half h_ds = __float2half_rn(best_ds);
        const __half h_dm = __float2half_rn(best_dm);
        const float ds_f = __half2float(h_ds);
        const float dm_f = __half2float(h_dm);
        const float inv_ds = (ds_f > 1e-8f) ? (1.0f / ds_f) : 0.0f;

        uint32_t u0_a[4] = {0, 0, 0, 0};
        uint32_t u1_a[4] = {0, 0, 0, 0};
        uint32_t u2_a[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            uint32_t qv[32];
            for (int e = 0; e < 32; ++e) {
                qv[e] = (inv_ds > 0.0f)
                    ? uint32_t(max(0, min(7, __float2int_rn((w[sg * 32 + e] + dm_f) * inv_ds))))
                    : 0u;
            }
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte0 = qv[0  + b] | (qv[4  + b] << 3) | ((qv[24 + b] & 3u) << 6);
                const uint32_t byte1 = qv[8  + b] | (qv[12 + b] << 3) | ((qv[28 + b] & 3u) << 6);
                const uint32_t byte2 = qv[16 + b] | (qv[20 + b] << 3) | (((qv[24 + b] >> 2) & 1u) << 6) | (((qv[28 + b] >> 2) & 1u) << 7);
                u0 |= (byte0 << (b * 8));
                u1 |= (byte1 << (b * 8));
                u2 |= (byte2 << (b * 8));
            }
            u0_a[sg] = u0;
            u1_a[sg] = u1;
            u2_a[sg] = u2;
        }

        const __half2 h2 = __halves2half2(h_ds, h_dm);
        *reinterpret_cast<__half2*>(dst_tile + h * 64 + r * 4) = h2;
        uint8_t* wp = dst_tile + 128 + size_t(h) * 768ULL + r * 16;
        *reinterpret_cast<uint4*>(wp + 0)   = make_uint4(u0_a[0], u0_a[1], u0_a[2], u0_a[3]);
        *reinterpret_cast<uint4*>(wp + 256) = make_uint4(u1_a[0], u1_a[1], u1_a[2], u1_a[3]);
        *reinterpret_cast<uint4*>(wp + 512) = make_uint4(u2_a[0], u2_a[1], u2_a[2], u2_a[3]);
    }
}

bool launch_ggml_q4k_to_q3_u16(
    const void* src_q4k, void* dst_q3_u16,
    int N, int K, cudaStream_t stream,
    const float* d_col_imp)
{
    if (!src_q4k || !dst_q3_u16 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_q3_u16) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    dim3 grid(N >> 4, n_sb);
    ggml_q4k_to_q3_u16_kernel<<<grid, 16, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_q3_u16),
        n_sb, rb, d_col_imp);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool SPLIT_K, int MAX_M = 16, bool X128 = true>
__device__ __forceinline__ void ggml_linear_q3_u16_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_q3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = warp >> 1; // 0..1 (128 K/warp -> half 0 or half 1)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;    // 0..15
    const int a_g = tid & 7;     // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int m_clamped1 = min(a_r + 16, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);
    const int8_t* x_row1 = X_i8 + size_t(m_clamped1) * size_t(K);
    const float* xs_row1 = X_scale + size_t(m_clamped1) * size_t(ng_tot);
    const float* xsum_row1 = X_sum + size_t(m_clamped1) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_q3;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
        if constexpr (MAX_M > 16) {
            const int r1 = a_r + 16;
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r1][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row1 + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r1][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row1 + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][r1][a_g] = make_float2(xs_row1[sb * 8 + a_g], xsum_row1[sb * 8 + a_g]);
        }
    };

    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 768 + l16 * 16;

    int cur = 0;
    uint32_t hdr_cur = 0;
    uint4 u0_cur{}, u1_cur{}, u2_cur{};
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tp = W_band_base + size_t(sb_start) * sb_tile_stride;
        hdr_cur = *reinterpret_cast<const uint32_t*>(tp + hdr_off);
        u0_cur  = gfx11_nt_load_u4(tp + w_off + 0);
        u1_cur  = gfx11_nt_load_u4(tp + w_off + 256);
        u2_cur  = gfx11_nt_load_u4(tp + w_off + 512);
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        uint32_t hdr_nxt = 0;
        uint4 u0_nxt{}, u1_nxt{}, u2_nxt{};
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tp = W_band_base + size_t(sb + 1) * sb_tile_stride;
            hdr_nxt = *reinterpret_cast<const uint32_t*>(tp + hdr_off);
            u0_nxt  = gfx11_nt_load_u4(tp + w_off + 0);
            u1_nxt  = gfx11_nt_load_u4(tp + w_off + 256);
            u2_nxt  = gfx11_nt_load_u4(tp + w_off + 512);
        }

        const float ds = fp16_bits_to_f32(uint16_t(hdr_cur & 0xFFFFu));
        const float dm = fp16_bits_to_f32(uint16_t(hdr_cur >> 16));
        const uint32_t u0_a[4] = {u0_cur.x, u0_cur.y, u0_cur.z, u0_cur.w};
        const uint32_t u1_a[4] = {u1_cur.x, u1_cur.y, u1_cur.z, u1_cur.w};
        const uint32_t u2_a[4] = {u2_cur.x, u2_cur.y, u2_cur.z, u2_cur.w};

        if constexpr (X128) {
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0_a[sg], u1_a[sg], u2_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                }
            }
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int i = 0; i < TILE0_N; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                    acc[8 + i] += (xs128 * ds) * float(iacc1[i]) - dm * xsum4;
                }
            }
        } else {
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0_a[sg], u1_a[sg], u2_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iacc[i]);
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        sb_acc[8 + i] += smem.s.xsc[cur][m_idx][g].x * float(iacc1[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        u0_cur = u0_nxt;
        u1_cur = u1_nxt;
        u2_cur = u2_nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(128)
void ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q3_u16_bn32_bk256_q8in_impl<SPLIT_K, MAX_M, X128>(
        W_q3, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(128)
void ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_linear_q3_u16_bn32_bk256_q8in_impl<false, MAX_M, X128>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, bx - spec.cta_off[p]);
}

template <int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(256)
void ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_q3,
    const uint8_t* __restrict__ W_up_q3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wg    = warp >> 2;
    const int wn    = warp & 1;
    const int wk    = (warp >> 1) & 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_q3 : W_up_q3;
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_base;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 768 + l16 * 16;

    int cur = 0;
    uint32_t hdr_cur = 0;
    uint4 u0_cur{}, u1_cur{}, u2_cur{};
    if (n_sb > 0) {
        load_a_sb(cur, 0);
        const uint8_t* tp = W_band_base;
        hdr_cur = *reinterpret_cast<const uint32_t*>(tp + hdr_off);
        u0_cur  = gfx11_nt_load_u4(tp + w_off + 0);
        u1_cur  = gfx11_nt_load_u4(tp + w_off + 256);
        u2_cur  = gfx11_nt_load_u4(tp + w_off + 512);
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        uint32_t hdr_nxt = 0;
        uint4 u0_nxt{}, u1_nxt{}, u2_nxt{};
        if (sb + 1 < n_sb) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tp = W_band_base + size_t(sb + 1) * sb_tile_stride;
            hdr_nxt = *reinterpret_cast<const uint32_t*>(tp + hdr_off);
            u0_nxt  = gfx11_nt_load_u4(tp + w_off + 0);
            u1_nxt  = gfx11_nt_load_u4(tp + w_off + 256);
            u2_nxt  = gfx11_nt_load_u4(tp + w_off + 512);
        }

        const float ds = fp16_bits_to_f32(uint16_t(hdr_cur & 0xFFFFu));
        const float dm = fp16_bits_to_f32(uint16_t(hdr_cur >> 16));
        const uint32_t u0_a[4] = {u0_cur.x, u0_cur.y, u0_cur.z, u0_cur.w};
        const uint32_t u1_a[4] = {u1_cur.x, u1_cur.y, u1_cur.z, u1_cur.w};
        const uint32_t u2_a[4] = {u2_cur.x, u2_cur.y, u2_cur.z, u2_cur.w};

        if constexpr (X128) {
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0_a[sg], u1_a[sg], u2_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                }
            }
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int i = 0; i < TILE0_N; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                    acc[8 + i] += (xs128 * ds) * float(iacc1[i]) - dm * xsum4;
                }
            }
        } else {
            float sb_acc[MAX_M / 2];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
            constexpr int TILE0_N = (MAX_M > 16) ? 8 : (MAX_M / 2);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0_a[sg], u1_a[sg], u2_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) {
                    const int m_idx = 2 * i + hi;
                    sb_acc[i] += smem.s.xsc[cur][m_idx][g].x * float(iacc[i]);
                }
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m_idx = 16 + 2 * i + hi;
                        sb_acc[8 + i] += smem.s.xsc[cur][m_idx][g].x * float(iacc1[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        u0_cur = u0_nxt;
        u1_cur = u1_nxt;
        u2_cur = u2_nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wg][wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (bx * 32 + lane < N) {
        const int ng_out = N >> 5;
        #pragma unroll
        for (int k = 0; k < (MAX_M / 8); ++k) {
            const int m = warp + k * 8;
            if (m < M) {
                const float g = smem.red[0][0][m][lane] + smem.red[0][1][m][lane];
                const float u = smem.red[1][0][m][lane] + smem.red[1][1][m][lane];
                const float val = (g / (1.0f + __expf(-g))) * u;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_dequant_q3_u16_bf16_kernel(
    const uint8_t* __restrict__ src_q3,
    __nv_bfloat16* __restrict__ dst_bf16,
    int n_tiles_total, int tile_off, int n_sb, int K)
{
    const int local_tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int r = tid & 15;   // 0..15
    const int g = tid >> 4;   // 0..7
    const int tn = tile_off + local_tn;
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles_total - band_tn0);
    const int b_local = tn & 63;
    const uint8_t* tile = src_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(b_local)) * kQ3U16TileBytes;

    const int h = g >> 2;
    const int sg = g & 3;
    const uint32_t hdr = *reinterpret_cast<const uint32_t*>(tile + h * 64 + r * 4);
    const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
    const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
    const uint8_t* wp = tile + 128 + size_t(h) * 768ULL + r * 16;
    const uint4 u0_v = *reinterpret_cast<const uint4*>(wp + 0);
    const uint4 u1_v = *reinterpret_cast<const uint4*>(wp + 256);
    const uint4 u2_v = *reinterpret_cast<const uint4*>(wp + 512);
    const uint32_t u0 = (sg == 0) ? u0_v.x : ((sg == 1) ? u0_v.y : ((sg == 2) ? u0_v.z : u0_v.w));
    const uint32_t u1 = (sg == 0) ? u1_v.x : ((sg == 1) ? u1_v.y : ((sg == 2) ? u1_v.z : u1_v.w));
    const uint32_t u2 = (sg == 0) ? u2_v.x : ((sg == 1) ? u2_v.y : ((sg == 2) ? u2_v.z : u2_v.w));

    int4 w0, w1;
    ggml_q3_u16_unpack32(u0, u1, u2, w0, w1);
    const uint8_t* qb0 = reinterpret_cast<const uint8_t*>(&w0);
    const uint8_t* qb1 = reinterpret_cast<const uint8_t*>(&w1);
    __nv_bfloat16* dst = dst_bf16 + size_t(local_tn * 16 + r) * size_t(K) + size_t(sb * 256 + g * 32);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dst[j]      = __float2bfloat16(ds * float(qb0[j]) - dm);
        dst[16 + j] = __float2bfloat16(ds * float(qb1[j]) - dm);
    }
}

bool launch_ggml_q3_u16_linear_q8_in(
    const void* W_q3,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K,
    cudaStream_t stream, bool x128)
{
    if (!W_q3 || M <= 0 || M > 32 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_q3) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const int n_ctas = (N + 31) / 32;
    const int n_sb = K >> 8;
    int sk = (n_ctas < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / n_ctas)) : 1;
    if (sk == 1 && n_ctas >= 144 && n_ctas < 288 && (n_ctas % 48) != 0 && n_sb >= 32 &&
        std::getenv("NEFON_NO_SK3") == nullptr) {
        sk = 3;
    }
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
    }
    dim3 grid(n_ctas, sk);
    const uint8_t* wp = static_cast<const uint8_t*>(W_q3);
    if (M <= 8) {
        if (sk > 1) {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    } else if (M <= 16) {
        if (sk > 1) {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    } else {
        if (sk > 1) {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 32, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<true, 32, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 32, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q3_u16_bn32_bk256_q8in_gfx11_kernel<false, 32, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q3_u16_quad_q8_in(
    const void* W0_q3, const void* W1_q3, const void* W2_q3, const void* W3_q3,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K,
    cudaStream_t stream, bool x128)
{
    if (M <= 0 || M > 32 || (K & 255) != 0 || std::getenv("NEFON_NO_Q8IN") != nullptr) return false;
    Q4kQuadSpec spec{};
    const void* ws[4] = {W0_q3, W1_q3, W2_q3, W3_q3};
    float* ys[4] = {y0_f32, y1_f32, y2_f32, y3_f32};
    const int ns[4] = {N0, N1, N2, N3};
    int tot = 0;
    for (int i = 0; i < 4; ++i) {
        spec.cta_off[i] = tot;
        if (ws[i] != nullptr && ys[i] != nullptr && ns[i] > 0) {
            if ((ns[i] & 15) != 0 || ((reinterpret_cast<uintptr_t>(ws[i]) & 15u) != 0)) return false;
            spec.w[i] = static_cast<const uint8_t*>(ws[i]);
            spec.y[i] = ys[i];
            spec.n[i] = ns[i];
            tot += (ns[i] + 31) / 32;
        }
    }
    if (tot <= 0) return false;
    if (M <= 8) {
        if (x128) ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<8, true><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
        else      ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<8, false><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
    } else if (M <= 16) {
        if (x128) ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<16, true><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
        else      ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<16, false><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
    } else {
        if (x128) ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<32, true><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
        else      ggml_linear_q3_u16_quad_bn32_bk256_q8in_gfx11_kernel<32, false><<<tot, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q3_u16_gate_up_silu_q8_in(
    const void* W_gate_q3, const void* W_up_q3,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K,
    cudaStream_t stream, bool x128)
{
    if (!W_gate_q3 || !W_up_q3 || M <= 0 || M > 32 || N <= 0 || K <= 0 ||
        (N & 31) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_gate_q3) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_q3) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const int n_ctas = N >> 5;
    const uint8_t* wg = static_cast<const uint8_t*>(W_gate_q3);
    const uint8_t* wu = static_cast<const uint8_t*>(W_up_q3);
    if (M <= 8) {
        if (x128) ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<8, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<8, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    } else if (M <= 16) {
        if (x128) ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<16, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<16, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    } else {
        if (x128) ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<32, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q3_u16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<32, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

void launch_ggml_q3_u16_linear_bf16_in(
    const void* W_q3,
    const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!W_q3 || M <= 0 || N <= 0 || K <= 0 || !w_bf16_scratch || !y_bf16_scratch || !cublas) return;
    const int n_sb = K >> 8;
    const int n_tiles_total = N >> 4;
    const int tile_n = std::max(16, int(w_bf16_scratch_elems / size_t(K)) & ~15);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += tile_n) {
        const int tn = std::min(tile_n, N - n0);
        dim3 dgrid(tn >> 4, n_sb);
        ggml_dequant_q3_u16_bf16_kernel<<<dgrid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_q3), w_bf16_scratch, n_tiles_total, n0 >> 4, n_sb, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(y_bf16_scratch),
            reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void* W_gate, const void* W_up,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (N & 31) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    dim3 grid((N + 31) / 32);
    ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<false, true><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
        x_i8, x_scale, x_sum, nullptr, nullptr, out_i8, out_scale, out_sum, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

namespace {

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

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_gate_up_silu_wmma_gfx11_kernel(
    const void* const* __restrict__ d_gate_ptrs,
    const void* const* __restrict__ d_up_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ inter_bf16,
    int H, int FF, size_t row_bytes_h)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];
    __shared__ int32_t s_tok[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];

    const uint8_t* gate_base = static_cast<const uint8_t*>(d_gate_ptrs[e]);
    const uint8_t* up_base   = static_cast<const uint8_t*>(d_up_ptrs[e]);

    const int cta_row = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (16 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (16 rows/warp   -> 32 rows/CTA)

    // Precompute weight row pointers for warps 0..3 (gate: 0..63, up: 64..127)
    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_row + b_r, FF - 1);
        w_row_ptr = (is_up ? up_base : gate_base) + size_t(gr) * row_bytes_h;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? d_pair_tok[p_base + p0 + tid] : d_pair_tok[p_base + p0];
        }
        __syncthreads();

        const uint4* x_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                x_rows[t4] = reinterpret_cast<const uint4*>(x_bf16 + size_t(s_tok[t4 * 16 + a_r0]) * size_t(H));
            }
        }

        wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < H; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
                store_f32x32_to_bf16_lds(vals, dst);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_row + wn * 16 < FF && wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                    u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
                }
            }
            __syncthreads();
        }

        const int out_row = cta_row + wn * 16 + l16;
        if (out_row < FF) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = wm * 16 + 2 * i + hi;
                if (ti < cnt) {
                    const float g = g_acc[i];
                    const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                    inter_bf16[size_t(p_base + p0 + ti) * size_t(FF) + size_t(out_row)] = __float2bfloat16(act);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_down_scatter_wmma_gfx11_kernel(
    const void* const* __restrict__ d_down_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const float* __restrict__ d_pair_w,
    const __nv_bfloat16* __restrict__ inter_bf16,
    float* __restrict__ y_out_f32,
    int H, int FF, size_t row_bytes_ff)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];
    __shared__ int32_t s_tok[64];
    __shared__ float s_w[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];
    const uint8_t* down_base = static_cast<const uint8_t*>(d_down_ptrs[e]);

    const int cta_col = blockIdx.x * 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 2; // 0..1 (32 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 3;  // 0..3 (16 cols/warp   -> 64 cols/CTA)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        b_r = tid >> 1; // 0..63
        b_g = tid & 1;  // 0..1
        const int gc = min(cta_col + b_r, H - 1);
        w_row_ptr = down_base + size_t(gc) * row_bytes_ff;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            const int pidx = p_base + p0 + ((tid < cnt) ? tid : 0);
            s_tok[tid] = d_pair_tok[pidx];
            s_w[tid]   = d_pair_w[pidx];
        }
        __syncthreads();

        const uint4* a_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int r = t4 * 16 + a_r0;
                const int pr = p_base + p0 + ((r < cnt) ? r : 0);
                a_rows[t4] = reinterpret_cast<const uint4*>(inter_bf16 + size_t(pr) * size_t(FF));
            }
        }

        wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < FF; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = a_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_col + wn * 16 < H && wm * 32 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b  = ld_bf16x16_wmma(&s_B[wn * 16 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a0, b, acc0);
                    acc1 = wmma_bf16_16x16x16(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        const int out_col = cta_col + wn * 16 + l16;
        if (out_col < H) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti0]) * size_t(H) + size_t(out_col)], s_w[ti0] * acc0[i]);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti1]) * size_t(H) + size_t(out_col)], s_w[ti1] * acc1[i]);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
void launch_moe_fused_gu_wmma_impl(
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt, const int32_t* d_pair_tok,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* inter_bf16,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((FF + 31) / 32, num_exps);
    moe_ggml_gate_up_silu_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
        x_bf16, inter_bf16, H, FF, row_bytes(TYPE, H));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_fused_down_wmma_impl(
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt,
    const int32_t* d_pair_tok, const float* d_pair_w,
    const __nv_bfloat16* inter_bf16, float* y_out_f32,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((H + 63) / 64, num_exps);
    moe_ggml_down_scatter_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
        inter_bf16, y_out_f32, H, FF, row_bytes(TYPE, FF));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace
#else
bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t) {
    return false;
}
bool supports_iq_linear_q8_in(uint32_t) {
    return false;
}
bool launch_ggml_iq_linear_q8_in(
    uint32_t, const void*, const int8_t*, const float*,
    float*, int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_iq_gate_up_silu_q8_in(
    uint32_t, const void*, uint32_t, const void*,
    const int8_t*, const float*, int8_t*, float*,
    int, int, int, cudaStream_t) {
    return false;
}
#if defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_pair_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    float*, float*, int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) {
    return false;
}
#endif
bool launch_ggml_q4k_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_repack_t32(const void*, void*, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_linear_q8_in(
    uint32_t, const void*, const int8_t*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_linear_bf16_in(
    uint32_t, const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_gate_up_silu_bf16_in(
    uint32_t, const void*, uint32_t, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, __nv_bfloat16*, size_t, __nv_bfloat16*, __nv_bfloat16*,
    cublasHandle_t, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_gate_up_silu_q8_in(
    uint32_t, const void*, uint32_t, const void*, const int8_t*, const float*,
    int8_t*, float*, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_quad_q8_in(
    uint32_t, const void*, const void*, const void*, const void*,
    const int8_t*, const float*, float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_mixed_quad_q8_in(
    uint32_t, const void*, uint32_t, const void*,
    uint32_t, const void*, uint32_t, const void*,
    const int8_t*, const float*, float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_mixed_quad_bf16_in(
    uint32_t, const void*, uint32_t, const void*,
    uint32_t, const void*, uint32_t, const void*,
    const __nv_bfloat16*, float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) { return false; }
void launch_ggml_q4k_t32_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) {}
bool launch_ggml_q4k_repack_t16(const void*, void*, int, int, cudaStream_t, bool, bool) { return false; }

bool launch_ggml_q4k_t16_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t, bool, bool, bool) { return false; }
bool launch_ggml_q4k_t16_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t, bool, bool, bool) { return false; }
bool launch_ggml_q4k_t16_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t, bool, bool, bool) { return false; }
void launch_ggml_q4k_t16_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t, bool, bool) {}
bool launch_ggml_q4k_t16_quad_bf16_in(
    const void*, const void*, const void*, const void*,
    const __nv_bfloat16*, float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t, bool, bool) { return false; }
bool launch_ggml_q4k_t16_gate_up_silu_bf16_in(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t, bool, bool) { return false; }
void launch_ggml_q4k_t16_embed_lookup(
    const void*, const int32_t*, float*, int, int, int, cudaStream_t, bool, bool) {}
bool launch_ggml_u16_linear_q8_prefill(
    int, const void*, const int8_t*, const float*, const float*,
    float*, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_u16_quad_q8_prefill(
    int, const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_u16_gate_up_silu_q8_prefill(
    int, const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_to_q3_u16(const void*, void*, int, int, cudaStream_t, const float*) { return false; }
bool launch_ggml_q3_u16_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q3_u16_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q3_u16_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t, bool) { return false; }
void launch_ggml_q3_u16_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) {}
#endif

__global__ void ggml_q4k_init_flag_kernel(int32_t* d_flag, int32_t val) {
    *d_flag = val;
}

__global__ __launch_bounds__(256)
void ggml_q4k_check_uniform_kernel(
    const uint8_t* __restrict__ src_q4k,
    size_t n_sb_total,
    int32_t* __restrict__ d_flag)
{
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx >= n_sb_total) return;
    if (*d_flag == 0) return;
    const uint8_t* sc_bytes = src_q4k + idx * 144ULL + 4ULL;
    uint8_t sc0, mn0;
    get_scale_min_k4(0, sc_bytes, sc0, mn0);
    #pragma unroll
    for (int g = 1; g < 8; ++g) {
        uint8_t sc, mn;
        get_scale_min_k4(g, sc_bytes, sc, mn);
        if (sc != sc0 || mn != mn0) {
            *d_flag = 0;
            return;
        }
    }
}

bool launch_ggml_q4k_check_uniform(
    const void* src_q4k, int N, int K, int32_t* d_flag, cudaStream_t stream)
{
    if (!src_q4k || !d_flag || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    const size_t n_sb_total = size_t(N) * size_t(K >> 8);
    ggml_q4k_init_flag_kernel<<<1, 1, 0, stream>>>(d_flag, 1);
    const size_t blocks = (n_sb_total + 255ULL) / 256ULL;
    ggml_q4k_check_uniform_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), n_sb_total, d_flag);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

#if !defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// CUDA Q4_K Q8-input GEMM kernels (runtime-dispatched by compute capability):
//   1. sm_80+ (Ampere/Ada/Hopper/Blackwell): INT8 Tensor Core
//      `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, BN=64 single / BN=32 pair,
//      plus fused gate+up+SiLU -> Q8_32 (`launch_ggml_q4k_gate_up_silu_q8_in`).
//   2. Universal sm_75+ fallback (or NEFON_CUDA_DP4A_ONLY=1): tiled BN=32 single /
//      BN=16 pair coalesced, bank-conflict-free `__dp4a` with 4x activation register reuse.
// ============================================================================

__device__ __forceinline__ void cuda_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(zero), "r"(zero), "r"(zero), "r"(zero));
#else
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
#endif
}

// Pure-register Q4_K 6-bit scale/min pair decode from the 12-byte scales field
// packed into (hy=q[0..3], hz=q[4..7], hw=q[8..11]), avoiding any local-memory array.
__device__ __forceinline__ void decode_q4k_scale_min_pair_u32(
    int gp, uint32_t hy, uint32_t hz, uint32_t hw,
    uint32_t& sc0, uint32_t& m0, uint32_t& sc1, uint32_t& m1)
{
    if (gp < 2) {
        const uint32_t sh0 = uint32_t(gp) * 16u;
        const uint32_t sh1 = sh0 + 8u;
        sc0 = (hy >> sh0) & 63u;
        m0  = (hz >> sh0) & 63u;
        sc1 = (hy >> sh1) & 63u;
        m1  = (hz >> sh1) & 63u;
    } else {
        const uint32_t sh0 = uint32_t(gp - 2) * 16u;
        const uint32_t sh1 = sh0 + 8u;
        sc0 = ((hw >> sh0) & 0x0Fu) | (((hy >> (sh0 + 6u)) & 0x03u) << 4);
        m0  = ((hw >> (sh0 + 4u)) & 0x0Fu) | (((hz >> (sh0 + 6u)) & 0x03u) << 4);
        sc1 = ((hw >> sh1) & 0x0Fu) | (((hy >> (sh1 + 6u)) & 0x03u) << 4);
        m1  = ((hw >> (sh1 + 4u)) & 0x0Fu) | (((hz >> (sh1 + 6u)) & 0x03u) << 4);
    }
}

__device__ __forceinline__ void cuda_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cuda_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cuda_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cuda_prefetch_l1(const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("prefetch.global.L1 [%0];\n" :: "l"(gmem_ptr));
#else
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cuda_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// sm_80+ INT8 Tensor Core Q4_K linear / pair kernel:
//   - 256 threads = 8 warps, each warp computes a 16x8 output tile (4 float acc regs/thread).
//   - IS_PAIR=false: BN=64 (8 warps x 8 rows of W0) -> 16x less X_i8 L2 traffic vs BN=4.
//   - IS_PAIR=true : BN=32 (warps 0..3 -> 32 rows of W0, warps 4..7 -> matching 32 rows of W1).
//   - Double-buffered cp.async s_A[2][16][272] + packed float2 s_xsm[2][16][9] (11.0 KB total ->
//     keeps 4 CTAs/SM), halving barriers to 1/super-block, halving scale/sum LDS MIO traffic,
//     issuing all 8 qs loads upfront, and L1-prefetching super-block sb+1 weights.
template <bool IS_PAIR, bool SPLIT_K>
__global__ __launch_bounds__(256, 4)
void ggml_linear_q4k_pair_q8in_tc_cuda_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    struct alignas(16) Staging {
        int8_t s_A[2][16][272];
        float2 s_xsm[2][16][9];
    };
    __shared__ Staging smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    constexpr int BN = IS_PAIR ? 32 : 64;
    const bool is_w1 = IS_PAIR && (warp >= 4);
    const int wn = IS_PAIR ? (warp & 3) : warp;
    const int n_base = int(blockIdx.x) * BN + wn * 8;
    const int n_load = min(n_base + gid, N - 1);
    const uint8_t* w_row = (is_w1 ? W1_dev : W0_dev) + size_t(n_load) * rbytes;

    const int a_r = tid >> 4; // 0..15
    const int a_u = tid & 15; // 0..15 (16 bytes each = 256 bytes/row)
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int g_base_lane = gid * 4;
    const int src_c0 = (t4 * 2 + 0) * 4;
    const int src_c1 = (t4 * 2 + 1) * 4;

    if (sb_start < sb_end) {
        cuda_cp_async_16b(&smem.s_A[0][a_r][a_u * 16], x_row + size_t(sb_start) * 256ULL + size_t(a_u) * 16ULL);
        cuda_cp_async_commit();
        if (a_u < 8) {
            smem.s_xsm[0][a_r][a_u] = make_float2(
                xs_row[size_t(sb_start) * 8ULL + size_t(a_u)],
                xsum_row[size_t(sb_start) * 8ULL + size_t(a_u)]);
        }
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int cur = (sb - sb_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (sb + 1 < sb_end);
        if (has_next) {
            cuda_cp_async_16b(&smem.s_A[nxt][a_r][a_u * 16], x_row + size_t(sb + 1) * 256ULL + size_t(a_u) * 16ULL);
            cuda_cp_async_commit();
            if (a_u < 8) {
                smem.s_xsm[nxt][a_r][a_u] = make_float2(
                    xs_row[size_t(sb + 1) * 8ULL + size_t(a_u)],
                    xsum_row[size_t(sb + 1) * 8ULL + size_t(a_u)]);
            }
        }

        const uint8_t* blk = w_row + size_t(sb) * 144ULL;
        const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(blk) + t4);
        uint32_t q0_all[4], q1_all[4];
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const uint8_t* qp = blk + 16 + gp * 32;
            q0_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + t4 * 4));
            q1_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + 16 + t4 * 4));
        }
        if (has_next) {
            const uint8_t* blk_next = blk + 144;
            cuda_prefetch_l1(blk_next + t4 * 32);
            if (t4 == 0) cuda_prefetch_l1(blk_next + 128);
        }

        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 0);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 1);
        const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 2);
        const uint32_t hww = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 3);
        const float d_row  = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
        const float dm_row = fp16_bits_to_f32(uint16_t(hx >> 16));

        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const int g0 = gp * 2 + 0;
            const int g1 = gp * 2 + 1;
            uint32_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair_u32(gp, hy, hz, hww, sc0, m0, sc1, m1);
            const float ds0_r = d_row * float(sc0), dm0_r = dm_row * float(m0);
            const float ds1_r = d_row * float(sc1), dm1_r = dm_row * float(m1);

            const float ds0_c0 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c0);
            const float dm0_c0 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c0);
            const float ds0_c1 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c1);
            const float dm0_c1 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c1);
            const float ds1_c0 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c0);
            const float dm1_c0 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c0);
            const float ds1_c1 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c1);
            const float dm1_c1 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c1);

            const uint32_t q0 = q0_all[gp];
            const uint32_t q1 = q1_all[gp];

            // Sub-group g0 (low nibbles)
            {
                const int32_t b0 = int32_t(q0 & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t(q1 & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g0 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g0 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g0 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g0 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s_xsm[cur][gid    ][g0];
                const float2 xm1 = smem.s_xsm[cur][gid + 8][g0];
                acc0 = fmaf(float(d0), xm0.x * ds0_c0, fmaf(-dm0_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds0_c1, fmaf(-dm0_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds0_c0, fmaf(-dm0_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds0_c1, fmaf(-dm0_c1, xm1.y, acc3));
            }
            // Sub-group g1 (high nibbles)
            {
                const int32_t b0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g1 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g1 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid    ][g1 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s_A[cur][gid + 8][g1 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s_xsm[cur][gid    ][g1];
                const float2 xm1 = smem.s_xsm[cur][gid + 8][g1];
                acc0 = fmaf(float(d0), xm0.x * ds1_c0, fmaf(-dm1_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds1_c1, fmaf(-dm1_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds1_c0, fmaf(-dm1_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds1_c1, fmaf(-dm1_c1, xm1.y, acc3));
            }
        }
        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }

    float* Yp = is_w1 ? Y1_f32 : Y0_f32;
    const int m0 = gid, m1 = gid + 8;
    const int n0 = n_base + t4 * 2 + 0, n1 = n_base + t4 * 2 + 1;
    auto write_val = [&](int m, int n, float v) {
        if (m < M && n < N) {
            if constexpr (SPLIT_K) atomicAdd(&Yp[size_t(m) * size_t(N) + size_t(n)], v);
            else Yp[size_t(m) * size_t(N) + size_t(n)] = v;
        }
    };
    write_val(m0, n0, acc0);
    write_val(m0, n1, acc1);
    write_val(m1, n0, acc2);
    write_val(m1, n1, acc3);
}

// sm_80+ fused Q4_K Gate + Up + SiLU -> Q8_32 Tensor Core kernel (BN=32, 256 threads).
// Eliminates FP32 gate/up HBM round-trips and the separate silu_mul_i8 launch across all 52 FFNs.
// Double-buffered cp.async s_A[2][16][272] + float2 s_xsm[2][16][9] + upfront qs loads + L1 prefetch.
__global__ __launch_bounds__(256, 4)
void ggml_q4k_gate_up_silu_tc_cuda_kernel(
    const uint8_t* __restrict__ W_gate_dev,
    const uint8_t* __restrict__ W_up_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    struct Staging {
        int8_t s_A[2][16][272];
        float2 s_xsm[2][16][9];
    };
    struct Epi {
        float g[16][33];
        float u[16][33];
    };
    union alignas(16) Smem {
        Staging s;
        Epi epi;
    };
    __shared__ Smem smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int bx   = int(blockIdx.x);

    const bool is_up = (warp >= 4);
    const int wn = warp & 3;
    const int n_base = bx * 32 + wn * 8;
    const int n_load = min(n_base + gid, N - 1);
    const uint8_t* w_row = (is_up ? W_up_dev : W_gate_dev) + size_t(n_load) * rbytes;

    const int a_r = tid >> 4;
    const int a_u = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    const int n_sb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int g_base_lane = gid * 4;
    const int src_c0 = (t4 * 2 + 0) * 4;
    const int src_c1 = (t4 * 2 + 1) * 4;

    if (n_sb > 0) {
        cuda_cp_async_16b(&smem.s.s_A[0][a_r][a_u * 16], x_row + size_t(a_u) * 16ULL);
        cuda_cp_async_commit();
        if (a_u < 8) {
            smem.s.s_xsm[0][a_r][a_u] = make_float2(xs_row[size_t(a_u)], xsum_row[size_t(a_u)]);
        }
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (sb + 1 < n_sb);
        if (has_next) {
            cuda_cp_async_16b(&smem.s.s_A[nxt][a_r][a_u * 16], x_row + size_t(sb + 1) * 256ULL + size_t(a_u) * 16ULL);
            cuda_cp_async_commit();
            if (a_u < 8) {
                smem.s.s_xsm[nxt][a_r][a_u] = make_float2(
                    xs_row[size_t(sb + 1) * 8ULL + size_t(a_u)],
                    xsum_row[size_t(sb + 1) * 8ULL + size_t(a_u)]);
            }
        }

        const uint8_t* blk = w_row + size_t(sb) * 144ULL;
        const uint32_t hw = __ldg(reinterpret_cast<const uint32_t*>(blk) + t4);
        uint32_t q0_all[4], q1_all[4];
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const uint8_t* qp = blk + 16 + gp * 32;
            q0_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + t4 * 4));
            q1_all[gp] = __ldg(reinterpret_cast<const uint32_t*>(qp + 16 + t4 * 4));
        }
        if (has_next) {
            const uint8_t* blk_next = blk + 144;
            cuda_prefetch_l1(blk_next + t4 * 32);
            if (t4 == 0) cuda_prefetch_l1(blk_next + 128);
        }

        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 0);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 1);
        const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 2);
        const uint32_t hww = __shfl_sync(0xFFFFFFFFu, hw, g_base_lane + 3);
        const float d_row  = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
        const float dm_row = fp16_bits_to_f32(uint16_t(hx >> 16));

        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const int g0 = gp * 2 + 0;
            const int g1 = gp * 2 + 1;
            uint32_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair_u32(gp, hy, hz, hww, sc0, m0, sc1, m1);
            const float ds0_r = d_row * float(sc0), dm0_r = dm_row * float(m0);
            const float ds1_r = d_row * float(sc1), dm1_r = dm_row * float(m1);

            const float ds0_c0 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c0);
            const float dm0_c0 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c0);
            const float ds0_c1 = __shfl_sync(0xFFFFFFFFu, ds0_r, src_c1);
            const float dm0_c1 = __shfl_sync(0xFFFFFFFFu, dm0_r, src_c1);
            const float ds1_c0 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c0);
            const float dm1_c0 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c0);
            const float ds1_c1 = __shfl_sync(0xFFFFFFFFu, ds1_r, src_c1);
            const float dm1_c1 = __shfl_sync(0xFFFFFFFFu, dm1_r, src_c1);

            const uint32_t q0 = q0_all[gp];
            const uint32_t q1 = q1_all[gp];

            {
                const int32_t b0 = int32_t(q0 & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t(q1 & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g0 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g0 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g0 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g0 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s.s_xsm[cur][gid    ][g0];
                const float2 xm1 = smem.s.s_xsm[cur][gid + 8][g0];
                acc0 = fmaf(float(d0), xm0.x * ds0_c0, fmaf(-dm0_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds0_c1, fmaf(-dm0_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds0_c0, fmaf(-dm0_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds0_c1, fmaf(-dm0_c1, xm1.y, acc3));
            }
            {
                const int32_t b0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
                const int32_t b1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
                const int32_t a0 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g1 * 32 + t4 * 4]);
                const int32_t a1 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g1 * 32 + t4 * 4]);
                const int32_t a2 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid    ][g1 * 32 + 16 + t4 * 4]);
                const int32_t a3 = *reinterpret_cast<const int32_t*>(&smem.s.s_A[cur][gid + 8][g1 * 32 + 16 + t4 * 4]);
                int32_t d0, d1, d2, d3;
                cuda_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float2 xm0 = smem.s.s_xsm[cur][gid    ][g1];
                const float2 xm1 = smem.s.s_xsm[cur][gid + 8][g1];
                acc0 = fmaf(float(d0), xm0.x * ds1_c0, fmaf(-dm1_c0, xm0.y, acc0));
                acc1 = fmaf(float(d1), xm0.x * ds1_c1, fmaf(-dm1_c1, xm0.y, acc1));
                acc2 = fmaf(float(d2), xm1.x * ds1_c0, fmaf(-dm1_c0, xm1.y, acc2));
                acc3 = fmaf(float(d3), xm1.x * ds1_c1, fmaf(-dm1_c1, xm1.y, acc3));
            }
        }
        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }
    // Synchronize before aliasing union smem.s with smem.epi!
    __syncthreads();

    const int col0 = wn * 8 + t4 * 2 + 0;
    const int col1 = wn * 8 + t4 * 2 + 1;
    if (!is_up) {
        smem.epi.g[gid    ][col0] = acc0;
        smem.epi.g[gid    ][col1] = acc1;
        smem.epi.g[gid + 8][col0] = acc2;
        smem.epi.g[gid + 8][col1] = acc3;
    } else {
        smem.epi.u[gid    ][col0] = acc0;
        smem.epi.u[gid    ][col1] = acc1;
        smem.epi.u[gid + 8][col0] = acc2;
        smem.epi.u[gid + 8][col1] = acc3;
    }
    __syncthreads();

    const int ng_out = N >> 5;
    for (int m = warp; m < M; m += 8) {
        const float g = smem.epi.g[m][lane];
        const float u = smem.epi.u[m][lane];
        const float val = (g / (1.0f + __expf(-g))) * u;
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
            out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
        }
    }
}

// sm_80+ direct BF16 M<=16 Tensor Core GEMM (mma.sync m16n8k16, FP32 acc, zero cuBLAS, CUDA-Graph safe):
//   - Replaces scalar ggml_gemm_small_m_kernel<30, float, 16> on DFlash-2 conv_proj (10x 1664x6656) & selector.
//   - 256 threads = 8 warps = 2 N-warps (BN=16) x 4 K-slices (BK=128 = 256B/row).
//   - Double-buffered cp.async s_A[2][16][136] (8,704 B -> 4 CTAs/SM, 0 bank conflicts) + L1 prefetch.
template <bool SPLIT_K>
__global__ __launch_bounds__(256, 4)
void ggml_bf16_linear_m16_tc_cuda_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    float* __restrict__ Y_f32,                // [M, N]
    int M, int N, int K)
{
    union alignas(16) Smem {
        __nv_bfloat16 s_A[2][16][136]; // 2 * 16 * 136 * 2B = 8,704 B (272 B stride = 68 banks = 4 mod 32)
        float red[4][16][17];          // 4 * 16 * 17 * 4B = 4,352 B
    };
    __shared__ Smem smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    const int wn = warp & 1;    // 0..1 (2 x 8 rows = 16 output rows)
    const int wk = warp >> 1;   // 0..3 (4 K-slices of 32 BF16 each = 128 K/iter)
    const int n_base = int(blockIdx.x) * 16;
    const int n_row  = min(n_base + wn * 8 + gid, N - 1);
    const __nv_bfloat16* w_row = W_bf16 + size_t(n_row) * size_t(K);

    const int a_r = tid >> 4;   // 0..15
    const int a_u = tid & 15;   // 0..15 (8 BF16 = 16 bytes each = 128 BF16/row)
    const int m_clamped = min(a_r, M - 1);
    const __nv_bfloat16* x_row = X_bf16 + size_t(m_clamped) * size_t(K);

    const int n_kb = K >> 7;
    int kb_start = 0, kb_end = n_kb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        kb_start = (sid * n_kb) / ns;
        kb_end   = ((sid + 1) * n_kb) / ns;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (kb_start < kb_end) {
        cuda_cp_async_16b(&smem.s_A[0][a_r][a_u * 8], x_row + size_t(kb_start) * 128ULL + size_t(a_u) * 8ULL);
        cuda_cp_async_commit();
        cuda_cp_async_wait_all();
        __syncthreads();
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + 1 < kb_end);
        if (has_next) {
            cuda_cp_async_16b(&smem.s_A[nxt][a_r][a_u * 8], x_row + size_t(kb + 1) * 128ULL + size_t(a_u) * 8ULL);
            cuda_cp_async_commit();
        }

        const size_t k_off = size_t(kb) * 128ULL + size_t(wk) * 32ULL;
        const __nv_bfloat16* wp = w_row + k_off;
        const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(wp + t4 * 2));
        const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(wp + 8 + t4 * 2));
        const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 16 + t4 * 2));
        const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(wp + 24 + t4 * 2));
        if (has_next && t4 < 2) {
            cuda_prefetch_l1(wp + 128 + t4 * 16);
        }

        const int kl0 = wk * 32 + t4 * 2;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl0]);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl0]);
        const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl0 + 8]);
        const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl0 + 8]);
        cuda_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);

        const int kl1 = wk * 32 + 16 + t4 * 2;
        const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl1]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl1]);
        const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid    ][kl1 + 8]);
        const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][gid + 8][kl1 + 8]);
        cuda_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);

        if (has_next) {
            cuda_cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();

    const int col0 = wn * 8 + t4 * 2 + 0;
    const int col1 = wn * 8 + t4 * 2 + 1;
    smem.red[wk][gid    ][col0] = acc0;
    smem.red[wk][gid    ][col1] = acc1;
    smem.red[wk][gid + 8][col0] = acc2;
    smem.red[wk][gid + 8][col1] = acc3;
    __syncthreads();

    const int out_m = tid >> 4; // 0..15
    const int out_c = tid & 15; // 0..15
    const int out_n = n_base + out_c;
    if (out_m < M && out_n < N) {
        const float sum = smem.red[0][out_m][out_c] + smem.red[1][out_m][out_c] +
                          smem.red[2][out_m][out_c] + smem.red[3][out_m][out_c];
        if constexpr (SPLIT_K) {
            atomicAdd(&Y_f32[size_t(out_m) * size_t(N) + size_t(out_n)], sum);
        } else {
            Y_f32[size_t(out_m) * size_t(N) + size_t(out_n)] = sum;
        }
    }
}

// Universal CUDA sm_75+ tiled BN=32 (single) / BN=16 (pair) coalesced bank-conflict-free dp4a kernel:
//   - 512 threads = 16 warps = 2 M-halves (wm=0..1) x 8 N-groups (wn=0..7), 4 rows/warp.
//   - Contiguous uint2 global X_i8 staging (32/32 B sector efficiency).
//   - Split s_Alo + 64B bank shift + s_Ahi -> 0-way bank conflicts on both staging and compute reads.
//   - 4x activation register reuse across 4 output rows/warp; max 32 float acc regs -> 0 spills.
template <bool IS_PAIR, int MAX_M>
__global__ __launch_bounds__(512, 2)
void ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int M_HALF = MAX_M / 2;
    constexpr int BN = IS_PAIR ? 16 : 32;
    struct alignas(16) Smem {
        int8_t   s_Alo[MAX_M][128];
        uint32_t pad_bank[16]; // +64B = +16 banks -> 0 bank conflicts on half-warp uint2 stores
        int8_t   s_Ahi[MAX_M][128];
        float    s_xs[MAX_M][8];
        float    s_xsum[MAX_M][8];
    };
    __shared__ Smem smem;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 3;        // 0..1 (M-half)
    const int wn_raw = warp & 7;         // 0..7
    const bool is_w1 = IS_PAIR && (wn_raw >= 4);
    const int wn     = IS_PAIR ? (wn_raw & 3) : wn_raw;
    const int m_base = wm * M_HALF;
    const int n_base = int(blockIdx.x) * BN + wn * 4;
    const uint8_t* Wp = is_w1 ? W1_dev : W0_dev;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int g0 = gp * 2 + 0;
    const int g1 = gp * 2 + 1;

    const int a_r = tid >> 5; // 0..15 (1 warp per row)
    const int ng_tot = K >> 5;
    const int m_clamped = min(a_r, M - 1);
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);
    const int chunk_gp = lane >> 3;
    const int is_hi    = (lane >> 2) & 1;
    const int dst_u2   = chunk_gp * 4 + (lane & 3);

    const uint8_t* w_hdr_ptr = Wp + size_t(min(n_base + (lane & 3), N - 1)) * rbytes;
    const uint8_t* w_ptrs[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        w_ptrs[r] = Wp + size_t(min(n_base + r, N - 1)) * rbytes;
    }

    float acc[4][M_HALF];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < M_HALF; ++m) acc[r][m] = 0.0f;
    }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        if (a_r < MAX_M) {
            const uint2 xv = *reinterpret_cast<const uint2*>(x_row + size_t(sb) * 256ULL + size_t(lane) * 8ULL);
            if (!is_hi) reinterpret_cast<uint2*>(&smem.s_Alo[a_r][0])[dst_u2] = xv;
            else        reinterpret_cast<uint2*>(&smem.s_Ahi[a_r][0])[dst_u2] = xv;
            if (lane < 8) {
                smem.s_xs[a_r][lane]   = xs_row[size_t(sb) * 8ULL + size_t(lane)];
                smem.s_xsum[a_r][lane] = xsum_row[size_t(sb) * 8ULL + size_t(lane)];
            }
        }
        __syncthreads();

        if (m_base < M && n_base < N) {
            uint4 hdr_l = make_uint4(0, 0, 0, 0);
            if (lane < 4) {
                hdr_l = __ldg(reinterpret_cast<const uint4*>(w_hdr_ptr + size_t(sb) * 144ULL));
            }
            int32_t w_lo[4], w_hi[4];
            float ds0[4], dm0[4], ds1[4], dm1[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t hx = __shfl_sync(0xFFFFFFFFu, hdr_l.x, r);
                const uint32_t hy = __shfl_sync(0xFFFFFFFFu, hdr_l.y, r);
                const uint32_t hz = __shfl_sync(0xFFFFFFFFu, hdr_l.z, r);
                const uint32_t hw = __shfl_sync(0xFFFFFFFFu, hdr_l.w, r);
                const float d    = fp16_bits_to_f32(uint16_t(hx & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hx >> 16));
                uint32_t sc0, m0, sc1, m1;
                decode_q4k_scale_min_pair_u32(gp, hy, hz, hw, sc0, m0, sc1, m1);
                ds0[r] = d * float(sc0); dm0[r] = dmin * float(m0);
                ds1[r] = d * float(sc1); dm1[r] = dmin * float(m1);
                const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(w_ptrs[r] + size_t(sb) * 144ULL + 16) + lane);
                w_lo[r] = int32_t(q & 0x0F0F0F0Fu);
                w_hi[r] = int32_t((q >> 4) & 0x0F0F0F0Fu);
            }

            #pragma unroll
            for (int m = 0; m < M_HALF; ++m) {
                const int32_t a_lo = reinterpret_cast<const int32_t*>(&smem.s_Alo[m_base + m][0])[lane];
                const int32_t a_hi = reinterpret_cast<const int32_t*>(&smem.s_Ahi[m_base + m][0])[lane];
                const float xs0 = smem.s_xs[m_base + m][g0];
                const float xs1 = smem.s_xs[m_base + m][g1];
                const float xm0 = smem.s_xsum[m_base + m][g0];
                const float xm1 = smem.s_xsum[m_base + m][g1];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t d0 = __dp4a(w_lo[r], a_lo, 0);
                    const int32_t d1 = __dp4a(w_hi[r], a_hi, 0);
                    float a = acc[r][m];
                    a = fmaf(float(d0), xs0 * ds0[r], a);
                    a = fmaf(float(d1), xs1 * ds1[r], a);
                    if (k4 == 0) {
                        a = fmaf(-dm0[r], xm0, fmaf(-dm1[r], xm1, a));
                    }
                    acc[r][m] = a;
                }
            }
        }
        __syncthreads();
    }

    if (m_base < M && n_base < N) {
        float* Yp = is_w1 ? Y1_f32 : Y0_f32;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row_n = n_base + r;
            #pragma unroll
            for (int m = 0; m < M_HALF; ++m) {
                float v = acc[r][m];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0 && row_n < N && (m_base + m) < M) {
                    Yp[size_t(m_base + m) * size_t(N) + size_t(row_n)] = v;
                }
            }
        }
    }
}

static inline bool cuda_can_use_int8_tc() {
    const bool forced_dp4a = (std::getenv("NEFON_CUDA_DP4A_ONLY") != nullptr);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::atomic<int> cc_cache[32]{};
    if (!forced_dp4a && dev >= 0 && dev < 32) {
        const int cached = cc_cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0, minor = 0;
    bool ok = false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (!forced_dp4a && major >= 8) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(
                ggml_linear_q4k_pair_q8in_tc_cuda_kernel<false, false>)) == cudaSuccess &&
            attr.binaryVersion >= 80) {
            ok = true;
        }
    }
    if (!forced_dp4a && dev >= 0 && dev < 32) {
        cc_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[ggml_quants] CUDA Q4_K Q8-in dispatch (dev=%d sm_%d%d): %s%s\n",
                     dev, major, minor,
                     ok ? "INT8 Tensor Core (mma.sync m16n8k32, BN=64/32)" : "tiled BN=32/16 coalesced dp4a",
                     forced_dp4a ? " [NEFON_CUDA_DP4A_ONLY]" : "");
    }
    return ok;
}

static bool cuda_can_use_bf16_mma() {
    if (std::getenv("NEFON_NO_CUDA_BF16_MMA") != nullptr) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::atomic<int> cc_cache[32]{};
    if (dev >= 0 && dev < 32) {
        const int cached = cc_cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0;
    bool ok = false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major >= 8) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(
                ggml_bf16_linear_m16_tc_cuda_kernel<false>)) == cudaSuccess &&
            attr.binaryVersion >= 80) {
            ok = true;
        }
    }
    if (dev >= 0 && dev < 32) {
        cc_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

static bool launch_ggml_bf16_linear_m16_cuda(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    if (!W_dev || !x_bf16 || !y_f32 || M <= 0 || M > 16 || N <= 0 || (N & 15) != 0 || (K & 127) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0) ||
        !cuda_can_use_bf16_mma()) {
        return false;
    }
    const int n_ctas = N >> 4;
    const int n_kb = K >> 7;
    int sk = 1;
    if (std::getenv("NEFON_CUDA_NO_SPLITK") == nullptr) {
        if (n_ctas <= 32 && n_kb >= 16) sk = 4;
        else if (n_ctas <= 128 && n_kb >= 16) sk = 2;
    }
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(n_ctas, sk);
        ggml_bf16_linear_m16_tc_cuda_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    } else {
        dim3 grid(n_ctas);
        ggml_bf16_linear_m16_tc_cuda_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool IS_PAIR>
static inline void launch_q4k_dp4a_cuda_dispatch(
    const void* W0_dev, const void* W1_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32,
    int M, int N, int K, size_t rb, cudaStream_t stream)
{
    if (cuda_can_use_int8_tc()) {
        constexpr int BN = IS_PAIR ? 32 : 64;
        const int n_ctas = (N + BN - 1) / BN;
        const int n_sb = K >> 8;
        int sk = 1;
        if (std::getenv("NEFON_CUDA_NO_SPLITK") == nullptr) {
            if (n_ctas <= 16 && n_sb >= 16) sk = 8;
            else if (n_ctas <= 64 && n_sb >= 16) sk = 4;
            else if (n_ctas <= 128 && n_sb >= 32) sk = 4;
            else if (n_ctas <= 128 && n_sb >= 8) sk = 2;
        }
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            if constexpr (IS_PAIR) {
                HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            }
            dim3 grid(n_ctas, sk);
            ggml_linear_q4k_pair_q8in_tc_cuda_kernel<IS_PAIR, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
        } else {
            dim3 grid(n_ctas);
            ggml_linear_q4k_pair_q8in_tc_cuda_kernel<IS_PAIR, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    constexpr int BN = IS_PAIR ? 16 : 32;
    dim3 grid((N + BN - 1) / BN);
    if (M <= 4) {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 4><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    } else if (M <= 8) {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 8><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    } else {
        ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<IS_PAIR, 16><<<grid, 512, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void* W_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    launch_q4k_dp4a_cuda_dispatch<false>(W_dev, nullptr, x_i8, x_scale, x_sum, y_f32, nullptr, M, N, K, rb, stream);
    return true;
}
bool launch_ggml_q4k_pair_q8_in(
    const void* W0_dev, const void* W1_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    launch_q4k_dp4a_cuda_dispatch<true>(W0_dev, W1_dev, x_i8, x_scale, x_sum, y0_f32, y1_f32, M, N, K, rb, stream);
    return true;
}
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void* W_gate_dev, const void* W_up_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream) {
    if (!W_gate_dev || !W_up_dev || M <= 0 || M > 16 || N <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        std::getenv("NEFON_NO_Q8IN") != nullptr || std::getenv("NEFON_NO_CUDA_FUSED_GU") != nullptr ||
        !cuda_can_use_int8_tc()) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_gate_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    dim3 grid(N >> 5);
    ggml_q4k_gate_up_silu_tc_cuda_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
#endif

bool has_fused_moe_wmma() {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    return true;
#else
    return false;
#endif
}

void launch_ggml_moe_fused_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off,
    const int32_t* d_cnt,
    int num_exps,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* inter_bf16,
    float* y_out_f32,
    int H, int FF,
    cudaStream_t stream)
{
    if (num_exps <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (gate_type != up_type || (H & 63) != 0 || (FF & 63) != 0) {
        throw std::runtime_error("launch_ggml_moe_fused_wmma: requires gate_type==up_type and H,FF % 64 == 0");
    }
    DISPATCH_GGML_TYPE(gate_type, launch_moe_fused_gu_wmma_impl,
                       d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
                       x_bf16, inter_bf16, num_exps, H, FF, stream);
    DISPATCH_GGML_TYPE(down_type, launch_moe_fused_down_wmma_impl,
                       d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
                       inter_bf16, y_out_f32, num_exps, H, FF, stream);
#else
    (void)gate_type; (void)up_type; (void)down_type;
    (void)d_gate_ptrs; (void)d_up_ptrs; (void)d_down_ptrs;
    (void)d_pair_off; (void)d_cnt; (void)num_exps;
    (void)d_pair_tok; (void)d_pair_w; (void)x_bf16;
    (void)inter_bf16; (void)y_out_f32; (void)H; (void)FF; (void)stream;
    throw std::runtime_error("launch_ggml_moe_fused_wmma: unsupported on this architecture");
#endif
}

void launch_ggml_gate_up_silu_single_m1(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    const float* x_f32, float* inter_f32,
    int H, int FF, cudaStream_t stream)
{
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_gate_up_single_same_impl,
                           gate_dev, up_dev, x_f32, inter_f32, H, FF, stream);
    } else {
        launch_ggml_gemv_f32(gate_type, gate_dev, x_f32, inter_f32, FF, H, stream, false, 1.0f);
        DISPATCH_GGML_TYPE(up_type, launch_up_mul_silu_single_impl,
                           up_dev, x_f32, inter_f32, H, FF, stream);
    }
}

void launch_ggml_shexp_down_gated_m1(
    uint32_t down_type, const void* down_dev,
    const float* inter_f32, const float* d_shexp_logit,
    float* y_out_f32, int H, int FF, bool add_to_y, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(down_type, launch_shexp_down_gated_impl,
                       down_dev, inter_f32, d_shexp_logit, y_out_f32, H, FF, add_to_y, stream);
}

void repack_iq_to_t32_cpu(uint32_t type, const void* src, void* dst, int N, int K) {
    const size_t rb = row_bytes(type, K);
    const size_t n_sb = size_t(K) >> 8;
    const size_t sb_bytes = rb / n_sb;
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    const int n_tiles = N / 32;
    auto copy_u16 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 2); };
    auto copy_u32 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 4); };
    auto copy_u64 = [](uint8_t* p, const uint8_t* q) { std::memcpy(p, q, 8); };
    for (int tn = 0; tn < n_tiles; ++tn) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t* tile = d + iq_t32_tile_index(tn, int(sb), n_tiles, int(n_sb)) * (32 * sb_bytes);
            for (int r = 0; r < 32; ++r) {
                const uint8_t* sr = s + size_t(tn * 32 + r) * rb + sb * sb_bytes;
                switch (type) {
                    case uint32_t(GgmlType::IQ3_XXS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64   + (g * 32 + r) * 8, sr + 2  + g * 8);
                            copy_u32(tile + 2112 + (g * 32 + r) * 4, sr + 66 + g * 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ3_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        copy_u32(tile + 64 + r * 4, sr + 106);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 192  + (g * 32 + r) * 8, sr + 2  + g * 8);
                            copy_u32(tile + 2240 + (g * 32 + r) * 4, sr + 74 + g * 4);
                            tile[3264 + g * 32 + r] = sr[66 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 64 + (g * 32 + r) * 8 + 0, sr + 2  + g * 4);
                            copy_u32(tile + 64 + (g * 32 + r) * 8 + 4, sr + 34 + g * 4);
                            tile[2112 + (g * 32 + r) * 2 + 0] = sr[66 + g];
                            tile[2112 + (g * 32 + r) * 2 + 1] = sr[74 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q3_K): {
                        copy_u16(tile + r * 2, sr + 108);
                        copy_u32(tile + 64  + r * 4, sr + 96);
                        copy_u32(tile + 192 + r * 4, sr + 100);
                        copy_u32(tile + 320 + r * 4, sr + 104);
                        const uint8_t* hmask = sr + 0;
                        for (int g = 0; g < 8; ++g) {
                            const int half128 = g >> 2;
                            const int sub = g & 3;
                            const int sh = sub * 2;
                            const uint8_t* qptr = sr + 32 + half128 * 32;
                            uint32_t ql0 = 0, ql1 = 0, hmv = 0;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const int j0 = k * 4 + b;
                                    const int j1 = 16 + k * 4 + b;
                                    const uint32_t v0 = (uint32_t(qptr[j0]) >> sh) & 3u;
                                    const uint32_t v1 = (uint32_t(qptr[j1]) >> sh) & 3u;
                                    ql0 |= (v0 << (b * 8 + k * 2));
                                    ql1 |= (v1 << (b * 8 + k * 2));
                                    const uint32_t hb0 = (uint32_t(hmask[j0]) >> g) & 1u;
                                    const uint32_t hb1 = (uint32_t(hmask[j1]) >> g) & 1u;
                                    hmv |= (hb0 << (b * 8 + k)) | (hb1 << (b * 8 + 4 + k));
                                }
                            }
                            std::memcpy(tile + 448  + (g * 32 + r) * 8 + 0, &ql0, 4);
                            std::memcpy(tile + 448  + (g * 32 + r) * 8 + 4, &ql1, 4);
                            std::memcpy(tile + 2496 + (g * 32 + r) * 4,     &hmv, 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ4_XS): {
                        copy_u16(tile + r * 2, sr + 0);
                        copy_u16(tile + 64  + r * 2, sr + 2);
                        copy_u32(tile + 128 + r * 4, sr + 4);
                        for (int g = 0; g < 8; ++g) {
                            std::memcpy(tile + 256 + (g * 32 + r) * 16, sr + 8 + g * 16, 16);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q2_K): {
                        copy_u32(tile + r * 4, sr + 80);
                        for (int g = 0; g < 8; ++g) {
                            copy_u16(tile + 128 + (g * 32 + r) * 2, sr + g * 2);
                            const int half128 = g >> 2;
                            const int sub = g & 3;
                            const int sh = sub * 2;
                            const uint8_t* qptr = sr + 16 + half128 * 32;
                            uint32_t ql0 = 0, ql1 = 0;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const int j0 = k * 4 + b;
                                    const int j1 = 16 + k * 4 + b;
                                    ql0 |= (((uint32_t(qptr[j0]) >> sh) & 3u) << (b * 8 + k * 2));
                                    ql1 |= (((uint32_t(qptr[j1]) >> sh) & 3u) << (b * 8 + k * 2));
                                }
                            }
                            std::memcpy(tile + 640 + (g * 32 + r) * 8 + 0, &ql0, 4);
                            std::memcpy(tile + 640 + (g * 32 + r) * 8 + 4, &ql1, 4);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q8_0): {
                        for (int g = 0; g < 8; ++g) {
                            copy_u16(tile + (g * 32 + r) * 2, sr + g * 34);
                            std::memcpy(tile + 512  + (g * 32 + r) * 16, sr + g * 34 + 2,  16);
                            std::memcpy(tile + 4608 + (g * 32 + r) * 16, sr + g * 34 + 18, 16);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_XXS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64 + (g * 32 + r) * 8, sr + 2 + g * 8);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ2_XS): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 64 + (g * 32 + r) * 8, sr + 2 + g * 8);
                            tile[2112 + g * 32 + r] = sr[66 + g];
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ1_S): {
                        copy_u16(tile + r * 2, sr + 0);
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 64   + (g * 32 + r) * 4, sr + 2  + g * 4);
                            copy_u16(tile + 1088 + (g * 32 + r) * 2, sr + 34 + g * 2);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::IQ1_M): {
                        for (int k = 0; k < 4; ++k) {
                            copy_u16(tile + (k * 32 + r) * 2, sr + 48 + k * 2);
                        }
                        for (int g = 0; g < 8; ++g) {
                            copy_u32(tile + 256  + (g * 32 + r) * 4, sr + g * 4);
                            copy_u16(tile + 1280 + (g * 32 + r) * 2, sr + 32 + g * 2);
                        }
                        break;
                    }
                    case uint32_t(GgmlType::Q2_0): {
                        for (int k = 0; k < 4; ++k) {
                            copy_u16(tile + (k * 32 + r) * 2, sr + k * 18);
                        }
                        for (int g = 0; g < 8; ++g) {
                            copy_u64(tile + 256 + (g * 32 + r) * 8, sr + (g >> 1) * 18 + 2 + (g & 1) * 8);
                        }
                        break;
                    }
                    default: {
                        std::memcpy(tile + size_t(r) * sb_bytes, sr, sb_bytes);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace ggml_q
} // namespace hf
