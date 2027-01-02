#include "ggml_quants_common.cuh"

namespace hf {
namespace ggml_q {

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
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
                Wg, Wu, x_bf16, y_bf16, M, N, K, false, ggml_wmma_group_m());
            return true;
        }
        if constexpr (TA != TB) {
            if (tg == TB && tu == TA) {
                ggml_linear_iq_t32_bm128_bn64_bk64_gate_up_silu_spec_wmma_bf16_gfx11_kernel<TA, TB><<<grid, 256, 0, stream>>>(
                    Wu, Wg, x_bf16, y_bf16, M, N, K, true, ggml_wmma_group_m());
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
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, nullptr, M, N, K, ggml_wmma_group_m());
        } else {
            dim3 grid(gx, gy);
            ggml_linear_iq_t32_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, y_bf16, M, N, K, ggml_wmma_group_m());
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
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, nullptr, M, N, K, ggml_wmma_group_m());
        } else {
            dim3 grid(gx, gy);
            ggml_linear_iq_t32_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<TYPE, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t32), x_bf16, y_f32, y_bf16, M, N, K, ggml_wmma_group_m());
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

#else
bool launch_ggml_iq_t32_linear_bf16_in(
    uint32_t, const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_gate_up_silu_bf16_in(
    uint32_t, const void*, uint32_t, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, __nv_bfloat16*, size_t, __nv_bfloat16*, __nv_bfloat16*,
    cublasHandle_t, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_mixed_quad_bf16_in(
    uint32_t, const void*, uint32_t, const void*,
    uint32_t, const void*, uint32_t, const void*,
    const __nv_bfloat16*, float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
#endif

} // namespace ggml_q
} // namespace hf
