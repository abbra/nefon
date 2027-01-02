#include "ggml_quants_common.cuh"

namespace hf {
namespace ggml_q {

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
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

#else
bool supports_iq_linear_q8_in(uint32_t) { return false; }
bool launch_ggml_iq_linear_q8_in(
    uint32_t, const void*, const int8_t*, const float*,
    float*, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_gate_up_silu_q8_in(
    uint32_t, const void*, uint32_t, const void*,
    const int8_t*, const float*, int8_t*, float*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_iq_t32_linear_q8_in(
    uint32_t, const void*, const int8_t*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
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
#endif

} // namespace ggml_q
} // namespace hf
