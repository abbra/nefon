#include "ggml_quants_common.cuh"

namespace hf {
namespace ggml_q {

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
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

template <uint32_t SRC_TYPE = uint32_t(GgmlType::Q4_K)>
__global__ __launch_bounds__(16)
void ggml_q4k_to_q3_u16_kernel(
    const uint8_t* __restrict__ src_w,
    uint8_t* __restrict__ dst_q3,
    int n_sb, size_t rbytes,
    const float* __restrict__ d_col_imp)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_row = src_w + size_t(tn * 16 + r) * rbytes;
    const uint8_t* src_blk = src_row + size_t(sb) * 144ULL;

    const int n_tiles = int(gridDim.x);
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn = tn & 63;
    uint8_t* dst_tile = dst_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * kQ3U16TileBytes;

    float d4 = 0.0f, dmin4 = 0.0f;
    uint32_t sc_u[3] = {0, 0, 0};
    if constexpr (SRC_TYPE == uint32_t(GgmlType::Q4_K)) {
        const uint4 hdr = *reinterpret_cast<const uint4*>(src_blk);
        d4    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        dmin4 = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        sc_u[0] = hdr.y; sc_u[1] = hdr.z; sc_u[2] = hdr.w;
    }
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
            const int col_base = sb * 256 + g * 32;
            if constexpr (SRC_TYPE == uint32_t(GgmlType::Q4_K)) {
                uint8_t sc, mn;
                get_scale_min_k4(g, sc_bytes, sc, mn);
                const float ds4 = d4 * float(sc);
                const float dm4 = dmin4 * float(mn);
                const int gp = g >> 1;
                const int sh = (g & 1) * 4;
                const uint8_t* qs = src_blk + 16 + gp * 32;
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
            } else {
                float gvals[32];
                dequant_group32<SRC_TYPE>(src_row, sb * 8 + g, gvals);
                for (int j = 0; j < 32; ++j) {
                    const float val = gvals[j];
                    const float iw = (d_col_imp != nullptr) ? d_col_imp[col_base + j] : 1.0f;
                    w[sg * 32 + j] = val;
                    imp[sg * 32 + j] = iw;
                    sw += iw;
                    sy += iw * val;
                    w_min = fminf(w_min, val);
                    w_max = fmaxf(w_max, val);
                }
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
    ggml_q4k_to_q3_u16_kernel<uint32_t(GgmlType::Q4_K)><<<grid, 16, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_q3_u16),
        n_sb, rb, d_col_imp);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q6k_to_q3_u16(
    const void* src_q6k, void* dst_q3_u16,
    int N, int K, cudaStream_t stream,
    const float* d_col_imp)
{
    if (!src_q6k || !dst_q3_u16 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(dst_q3_u16) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q6_K), K);
    dim3 grid(N >> 4, n_sb);
    ggml_q4k_to_q3_u16_kernel<uint32_t(GgmlType::Q6_K)><<<grid, 16, 0, stream>>>(
        static_cast<const uint8_t*>(src_q6k), static_cast<uint8_t*>(dst_q3_u16),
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
    nefon_lds_barrier();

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

template <bool SPLIT_K, int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(128)
void ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[MAX_M][520];
            float2 xsc[MAX_M][16];
            float2 xsc128[MAX_M][4];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5, wn = warp & 1, wk = warp >> 1;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 2 + wn;
    const int a_r = tid >> 3, a_g = tid & 7, m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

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
    const int n_tiles = N >> 4, band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_q3;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 768 + l16 * 16;

    for (int sb = sb_start; sb < sb_end; sb += 2) {
        const bool has1 = (sb + 1 < sb_end);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            if constexpr (X128) {
                if (a_g < 2) {
                    const int g0 = sb * 8 + a_g * 4;
                    smem.s.xsc128[a_r][a_g] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                }
            } else {
                smem.s.xsc[a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
            }
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 0);
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 16);
                if constexpr (X128) {
                    if (a_g < 2) {
                        const int g0 = (sb + 1) * 8 + a_g * 4;
                        smem.s.xsc128[a_r][2 + a_g] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                    }
                } else {
                    smem.s.xsc[a_r][8 + a_g] = make_float2(xs_row[(sb + 1) * 8 + a_g], xsum_row[(sb + 1) * 8 + a_g]);
                }
            }
        }
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
        const uint4 u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
        const uint4 u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
        const uint4 u2_0 = gfx11_nt_load_u4(t0 + w_off + 512);
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{}, u2_1{};
        if (has1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
            u2_1 = gfx11_nt_load_u4(t1 + w_off + 512);
        }
        nefon_lds_barrier();

        auto run_sb = [&](uint32_t hdr, uint4 u0, uint4 u1, uint4 u2, int a_off, int x_off, int sc_idx) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            const uint32_t u2a[4] = {u2.x, u2.y, u2.z, u2.w};
            if constexpr (X128) {
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    int4 w0, w1;
                    ggml_q3_u16_unpack32(u0a[sg], u1a[sg], u2a[sg], w0, w1);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                }
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                    acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
                }
            } else {
                float sb_acc[MAX_M / 2];
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    int4 w0, w1;
                    ggml_q3_u16_unpack32(u0a[sg], u1a[sg], u2a[sg], w0, w1);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                    #pragma unroll
                    for (int i = 0; i < (MAX_M / 2); ++i) {
                        sb_acc[i] += smem.s.xsc[2 * i + hi][x_off + g].x * float(iacc[i]);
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
            }
        };
        run_sb(hdr0, u0_0, u1_0, u2_0, 0, 0, wk);
        if (has1) run_sb(hdr1, u0_1, u1_1, u2_1, 256, 8, 2 + wk);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) smem.red[wk][2 * i + hi][col] = acc[i];
    nefon_lds_barrier();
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

// 16-warp (512T: 2 wg x 8 wn x 1 wk) BN=128 fused Q3_U16 gate+up+SiLU emitting native per-128 X128 scales.
template <int MAX_M>
__global__ __launch_bounds__(512)
void ggml_q3_u16_gate_up_silu_bn128_w16_x128_gfx11_kernel(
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
            float2 xsc128[2][MAX_M][2];
        } s;
        struct {
            float g[MAX_M][128];
            float u[MAX_M][128];
            float max4[MAX_M][4];
        } epi;
    } smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5, wg = warp >> 3, wn = warp & 7;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx   = int(blockIdx.x), tn = bx * 8 + wn;
    const int ng_tot = K >> 5, n_sb = K >> 8, n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_q3 : W_up_q3;
    const int band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_base;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    const int a_r = tid >> 4, a_u = tid & 15, m_clamped = min(a_r, M - 1);
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_u * 16);
            if (a_u < 2) {
                const int g0 = sb * 8 + a_u * 4;
                const float xsum4 = xsum_row[g0 + 0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3];
                smem.s.xsc128[buf][a_r][a_u] = make_float2(xs_row[g0], xsum4);
            }
        }
    };

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    int cur = 0;
    uint32_t hdr0 = 0; uint4 u0_0{}, u1_0{}, u2_0{};
    if (n_sb > 0) {
        load_a_sb(cur, 0);
        const uint8_t* tp = W_band_base;
        hdr0 = *reinterpret_cast<const uint32_t*>(tp + l16 * 4);
        u0_0 = gfx11_nt_load_u4(tp + 128 + l16 * 16);
        u1_0 = gfx11_nt_load_u4(tp + 128 + 256 + l16 * 16);
        u2_0 = gfx11_nt_load_u4(tp + 128 + 512 + l16 * 16);
        nefon_lds_barrier();
    }

    auto run_half = [&](int buf, int h, uint32_t hdr, uint4 u0, uint4 u1, uint4 u2) {
        const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
        const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
        const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
        const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
        const uint32_t u2a[4] = {u2.x, u2.y, u2.z, u2.w};
        wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = h * 4 + sg;
            int4 w0, w1;
            ggml_q3_u16_unpack32(u0a[sg], u1a[sg], u2a[sg], w0, w1);
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[buf][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[buf][l16][g * 32 + 16]));
            iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
            iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
        }
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) {
            const float2 sc = smem.s.xsc128[buf][2 * i + hi][h];
            acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
        }
    };

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        const uint8_t* tp = W_band_base + size_t(sb) * sb_tile_stride;
        const uint32_t hdr1 = *reinterpret_cast<const uint32_t*>(tp + 64 + l16 * 4);
        const uint8_t* wp1 = tp + 128 + 768 + l16 * 16;
        const uint4 u0_1 = gfx11_nt_load_u4(wp1 + 0);
        const uint4 u1_1 = gfx11_nt_load_u4(wp1 + 256);
        const uint4 u2_1 = gfx11_nt_load_u4(wp1 + 512);

        run_half(cur, 0, hdr0, u0_0, u1_0, u2_0);

        uint32_t hdr0_n = 0; uint4 u0_0n{}, u1_0n{}, u2_0n{};
        if (sb + 1 < n_sb) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tpn = tp + sb_tile_stride;
            hdr0_n = *reinterpret_cast<const uint32_t*>(tpn + l16 * 4);
            u0_0n = gfx11_nt_load_u4(tpn + 128 + l16 * 16);
            u1_0n = gfx11_nt_load_u4(tpn + 128 + 256 + l16 * 16);
            u2_0n = gfx11_nt_load_u4(tpn + 128 + 512 + l16 * 16);
        }

        run_half(cur, 1, hdr1, u0_1, u1_1, u2_1);

        nefon_lds_barrier();
        cur = nxt; hdr0 = hdr0_n; u0_0 = u0_0n; u1_0 = u1_0n; u2_0 = u2_0n;
    }

    const int col = wn * 16 + l16;
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.epi.g[2 * i + hi][col] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.epi.u[2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();

    const int row_grp = tid >> 7, c128 = tid & 127, subw = c128 >> 5, ng_out = N >> 5;
    for (int pass = 0; pass < (MAX_M / 4); ++pass) {
        const int m = pass * 4 + row_grp;
        float val = 0.0f;
        if (m < M && (bx * 128 + c128) < N) {
            const float g = smem.epi.g[m][c128];
            const float u = smem.epi.u[m][c128];
            val = (g / (1.0f + __expf(-g))) * u;
        }
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0 && m < M) smem.epi.max4[m][subw] = mx;
        nefon_lds_barrier();
        if (m < M && (bx * 128 + c128) < N) {
            const float mx128 = fmaxf(fmaxf(smem.epi.max4[m][0], smem.epi.max4[m][1]),
                                      fmaxf(smem.epi.max4[m][2], smem.epi.max4[m][3]));
            const float xs = fmaxf(mx128 * (1.0f / 127.0f), 1e-8f);
            const int qi = max(-127, min(127, __float2int_rn(val / xs)));
            out_i8[size_t(m) * size_t(N) + size_t(bx * 128 + c128)] = static_cast<int8_t>(qi);
            float qsum = float(qi);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            if (lane == 0) {
                const int g_out = bx * 4 + subw;
                out_scale[size_t(m) * size_t(ng_out) + size_t(g_out)] = xs;
                out_sum[size_t(m) * size_t(ng_out) + size_t(g_out)]   = qsum * xs;
            }
        }
        nefon_lds_barrier();
    }
}

// High-BW BK=512 (2 superblocks/iter) BN=32 w8 Q3_U16 Gate+Up+SiLU -> Q8_32 (803 GB/s on gfx1100!)
template <int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_q3_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel(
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
        struct { int8_t A[MAX_M][520]; float2 xsc128[MAX_M][4]; } s;
        struct { float g[2][MAX_M][32]; float u[2][MAX_M][32]; } red;
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5;
    const int wg = warp >> 2, wn = (warp >> 1) & 1, wk = warp & 1;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 2 + wn;
    const int ng_tot = K >> 5, n_sb = K >> 8, n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_q3 : W_up_q3;
    const int band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_base;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    const int a_r = tid >> 4, a_u = tid & 15, m_clamped = min(a_r, M - 1);
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 768 + l16 * 16;

    for (int sb = 0; sb < n_sb; sb += 2) {
        const bool has1 = (sb + 1 < n_sb);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_u * 16);
            if (a_u < 2) {
                const int g0 = sb * 8 + a_u * 4;
                smem.s.xsc128[a_r][a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
            }
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_u * 16);
                if (a_u < 2) {
                    const int g0 = (sb + 1) * 8 + a_u * 4;
                    smem.s.xsc128[a_r][2 + a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                }
            }
        }
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
        const uint4 u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
        const uint4 u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
        const uint4 u2_0 = gfx11_nt_load_u4(t0 + w_off + 512);
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{}, u2_1{};
        if (has1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
            u2_1 = gfx11_nt_load_u4(t1 + w_off + 512);
        }
        nefon_lds_barrier();

        auto run = [&](uint32_t hdr, uint4 u0, uint4 u1, uint4 u2, int a_off, int sc_idx) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            const uint32_t u2a[4] = {u2.x, u2.y, u2.z, u2.w};
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0a[sg], u1a[sg], u2a[sg], w0, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
            }
        };
        run(hdr0, u0_0, u1_0, u2_0, 0, wk);
        if (has1) run(hdr1, u0_1, u1_1, u2_1, 256, 2 + wk);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.g[wk][2 * i + hi][col] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.u[wk][2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();

    const int ng_out = N >> 5;
    for (int m = warp; m < M; m += 8) {
        const float g = smem.red.g[0][m][lane] + smem.red.g[1][m][lane];
        const float u = smem.red.u[0][m][lane] + smem.red.u[1][m][lane];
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

// High-BW BN=64 (8 warps = 4 N-tiles x 2 K-halves) BK=512 Q3_U16 linear_q8_in (X128=true).
// Halves X_i8 global/LDS traffic per weight byte vs BN=32 and matches gate_up_silu's 8-warp occupancy.
template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_linear_q3_u16_bn64_w8_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q3,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K,
    const uint8_t* __restrict__ d_g128_active = nullptr)
{
    __shared__ union {
        struct {
            int8_t A[MAX_M][520];
            float2 xsc128[MAX_M][4];
        } s;
        float red[2][MAX_M][64];
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5, wn = warp & 3, wk = warp >> 2;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 4 + wn;
    const int a_r = tid >> 4, a_u = tid & 15, m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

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
    const int n_tiles = N >> 4, band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_q3;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 768 + l16 * 16;

    for (int sb = sb_start; sb < sb_end; sb += 2) {
        const bool has1 = (sb + 1 < sb_end);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_u * 16);
            if (a_u < 2) {
                const int g0 = sb * 8 + a_u * 4;
                smem.s.xsc128[a_r][a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
            }
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_u * 16);
                if (a_u < 2) {
                    const int g0 = (sb + 1) * 8 + a_u * 4;
                    smem.s.xsc128[a_r][2 + a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                }
            }
        }
        const bool act0 = (d_g128_active == nullptr) || (d_g128_active[sb * 2 + wk] != 0);
        const bool act1 = has1 && ((d_g128_active == nullptr) || (d_g128_active[(sb + 1) * 2 + wk] != 0));
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        uint32_t hdr0 = 0; uint4 u0_0{}, u1_0{}, u2_0{};
        if (act0) {
            hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
            u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
            u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
            u2_0 = gfx11_nt_load_u4(t0 + w_off + 512);
        }
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{}, u2_1{};
        if (act1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
            u2_1 = gfx11_nt_load_u4(t1 + w_off + 512);
        }
        nefon_lds_barrier();

        auto run_sb = [&](uint32_t hdr, uint4 u0, uint4 u1, uint4 u2, int a_off, int sc_idx) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            const uint32_t u2a[4] = {u2.x, u2.y, u2.z, u2.w};
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q3_u16_unpack32(u0a[sg], u1a[sg], u2a[sg], w0, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
            }
        };
        if (act0) run_sb(hdr0, u0_0, u1_0, u2_0, 0, wk);
        if (act1) run_sb(hdr1, u0_1, u1_1, u2_1, 256, 2 + wk);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) smem.red[wk][2 * i + hi][col] = acc[i];
    nefon_lds_barrier();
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

bool launch_ggml_q3_u16_linear_q8_in(
    const void* W_q3,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K,
    cudaStream_t stream, bool x128,
    const uint8_t* d_g128_active)
{
    if (!W_q3 || M <= 0 || M > 32 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_q3) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const int n_sb = K >> 8;
    const uint8_t* wp = static_cast<const uint8_t*>(W_q3);
    const bool use_bn64 = x128 && (M <= 16) && ((N & 63) == 0) &&
        ((K >= 16384) || (std::getenv("NEFON_BN64_ALL") != nullptr && K >= 2048)) &&
        (std::getenv("NEFON_NO_BN64") == nullptr) &&
        (std::getenv("NEFON_NO_BK512") == nullptr);
    if (use_bn64) {
        const int n_ctas64 = N >> 6;
        int sk = 1;
        if (const char* env_sk = std::getenv("NEFON_BN64_SK"); env_sk && env_sk[0] != '\0') {
            sk = std::max(1, std::min(8, std::atoi(env_sk)));
            if (n_sb < sk * 2) sk = 1;
        } else if (ggml_is_small_uma_igpu()) {
            sk = (n_ctas64 < 32 && n_sb >= 8) ? std::min(4, std::max(1, 64 / n_ctas64)) : 1;
        } else if (n_ctas64 < 192 && n_sb >= 8) {
            sk = std::min(4, std::max(1, 416 / n_ctas64));
        }
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        }
        dim3 grid(n_ctas64, sk);
        if (M <= 8) {
            if (sk > 1) ggml_linear_q3_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
            else        ggml_linear_q3_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
        } else {
            if (sk > 1) ggml_linear_q3_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
            else        ggml_linear_q3_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int n_ctas = (N + 31) / 32;
    int sk = 1;
    if (ggml_is_small_uma_igpu()) {
        if (n_ctas < 32 && n_sb >= 8) sk = std::min(4, std::max(1, 64 / n_ctas));
    } else {
        sk = (n_ctas < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / n_ctas)) : 1;
        if (sk == 1 && n_ctas >= 144 && n_ctas < 288 && (n_ctas % 48) != 0 && n_sb >= 32 &&
            std::getenv("NEFON_NO_SK3") == nullptr) {
            sk = 3;
        }
    }
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
    }
    dim3 grid(n_ctas, sk);
    const bool use_bk512 = (M <= 16) && (K >= 16384) && (std::getenv("NEFON_NO_BK512") == nullptr);
    if (use_bk512) {
        if (M <= 8) {
            if (sk > 1) {
                if (x128) ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<true, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<true, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                if (x128) ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<false, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<false, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        } else {
            if (sk > 1) {
                if (x128) ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<true, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<true, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                if (x128) ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<false, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q3_u16_bn32_bk512_q8in_gfx11_kernel<false, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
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

__device__ __forceinline__ uint32_t q3_f32x2_to_bf16_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a); ua += 0x7FFFu + ((ua >> 16) & 1u);
    uint32_t ub = __float_as_uint(b); ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ wmma_bf16x16_t q3_ld_bf16x16_wmma_swiz(
    const __nv_bfloat16* __restrict__ row_ptr, int row_id, int ks)
{
    const uint4* r4 = reinterpret_cast<const uint4*>(row_ptr);
    const int sw = row_id & 7;
    const uint4 a = r4[(ks * 2 + 0) ^ sw];
    const uint4 b = r4[(ks * 2 + 1) ^ sw];
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

__device__ __forceinline__ uint32_t q3_select_sg(uint4 v, int sg) {
    return (sg == 0) ? v.x : ((sg == 1) ? v.y : ((sg == 2) ? v.z : v.w));
}

__device__ __forceinline__ void unpack_q3_u16_to_bf16_lds_swiz(
    uint32_t hdr, uint32_t u0, uint32_t u1, uint32_t u2,
    __nv_bfloat16* __restrict__ row_dst, int load_g, int row_id)
{
    const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
    const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
    int4 w0, w1;
    ggml_q3_u16_unpack32(u0, u1, u2, w0, w1);
    uint4* d4 = reinterpret_cast<uint4*>(row_dst);
    const int sw = row_id & 7;
    auto pack2 = [&](uint32_t a, uint32_t b) -> uint4 {
        uint4 v;
        v.x = q3_f32x2_to_bf16_u32(ds * float((a >>  0) & 0xFFu) - dm, ds * float((a >>  8) & 0xFFu) - dm);
        v.y = q3_f32x2_to_bf16_u32(ds * float((a >> 16) & 0xFFu) - dm, ds * float((a >> 24) & 0xFFu) - dm);
        v.z = q3_f32x2_to_bf16_u32(ds * float((b >>  0) & 0xFFu) - dm, ds * float((b >>  8) & 0xFFu) - dm);
        v.w = q3_f32x2_to_bf16_u32(ds * float((b >> 16) & 0xFFu) - dm, ds * float((b >> 24) & 0xFFu) - dm);
        return v;
    };
    d4[(load_g * 4 + 0) ^ sw] = pack2(uint32_t(w0.x), uint32_t(w0.y));
    d4[(load_g * 4 + 1) ^ sw] = pack2(uint32_t(w0.z), uint32_t(w0.w));
    d4[(load_g * 4 + 2) ^ sw] = pack2(uint32_t(w1.x), uint32_t(w1.y));
    d4[(load_g * 4 + 3) ^ sw] = pack2(uint32_t(w1.z), uint32_t(w1.w));
}

// Fused register-dequant Q3_U16 BF16 WMMA prefill (BM=128, BN=128, BK=64, 32 KiB XOR-swizzled LDS).
// Loads each 128-col half once every 2 BK=64 steps -> zero weight HBM loads on odd steps.
__global__ __launch_bounds__(256)
void ggml_linear_q3_u16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_q3,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 128;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 -> 32 rows of M
    const int wn   = warp & 1;  // 0..1 -> 64 cols of N

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5; // 0..7
    const int row_b  = load_t * 16 + load_r;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    const int band_tn0   = tn_b & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn   = tn_b & 63;
    const uint8_t* W_band_base = valid_b
        ? (W_q3 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_q3;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0}, acc02 = {0,0,0,0,0,0,0,0}, acc03 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0}, acc12 = {0,0,0,0,0,0,0,0}, acc13 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    uint32_t hdr_cur = 0;
    uint4 u0_cur{}, u1_cur{}, u2_cur{};
    if (total_steps > 0) {
        if (valid_b) {
            hdr_cur = __ldg(reinterpret_cast<const uint32_t*>(W_band_base + load_r * 4));
            u0_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 128 + load_r * 16));
            u1_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 384 + load_r * 16));
            u2_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 640 + load_r * 16));
        }
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        unpack_q3_u16_to_bf16_lds_swiz(hdr_cur,
            q3_select_sg(u0_cur, load_g), q3_select_sg(u1_cur, load_g), q3_select_sg(u2_cur, load_g),
            &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        nefon_lds_barrier();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        uint32_t hdr_n = hdr_cur;
        uint4 u0_n = u0_cur, u1_n = u1_cur, u2_n = u2_cur;
        uint4 xv0_n{}, xv1_n{}, xv2_n{}, xv3_n{};
        const int sg_n = ((next_step & 1) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 1) == 0 && valid_b) {
                const uint8_t* tp = W_band_base + size_t(next_step >> 2) * sb_tile_stride;
                const int h_n = (next_step >> 1) & 1;
                hdr_n = __ldg(reinterpret_cast<const uint32_t*>(tp + h_n * 64 + load_r * 4));
                const uint8_t* wp = tp + 128 + h_n * 768 + load_r * 16;
                u0_n = __ldg(reinterpret_cast<const uint4*>(wp + 0));
                u1_n = __ldg(reinterpret_cast<const uint4*>(wp + 256));
                u2_n = __ldg(reinterpret_cast<const uint4*>(wp + 512));
            }
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off]; xv1_n = x_row1[k8_off]; xv2_n = x_row2[k8_off]; xv3_n = x_row3[k8_off];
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
                const wmma_bf16x16_t a0 = q3_ld_bf16x16_wmma_swiz(&s_A[a_row0][0], a_row0, ks);
                const wmma_bf16x16_t a1 = q3_ld_bf16x16_wmma_swiz(&s_A[a_row1][0], a_row1, ks);
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[b_row0][0], b_row0, ks);
                  acc00 = wmma_bf16_16x16x16(a0, b, acc00); acc10 = wmma_bf16_16x16x16(a1, b, acc10); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[b_row1][0], b_row1, ks);
                  acc01 = wmma_bf16_16x16x16(a0, b, acc01); acc11 = wmma_bf16_16x16x16(a1, b, acc11); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[b_row2][0], b_row2, ks);
                  acc02 = wmma_bf16_16x16x16(a0, b, acc02); acc12 = wmma_bf16_16x16x16(a1, b, acc12); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[b_row3][0], b_row3, ks);
                  acc03 = wmma_bf16_16x16x16(a0, b, acc03); acc13 = wmma_bf16_16x16x16(a1, b, acc13); }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n; u0_cur = u0_n; u1_cur = u1_n; u2_cur = u2_n;
            unpack_q3_u16_to_bf16_lds_swiz(hdr_cur,
                q3_select_sg(u0_cur, sg_n), q3_select_sg(u1_cur, sg_n), q3_select_sg(u2_cur, sg_n),
                &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            nefon_lds_barrier();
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

// Fused register-dequant Q3_U16 Gate+Up+SiLU -> BF16 WMMA prefill (BM=128, BN=64, BK=64, 32 KiB LDS).
__global__ __launch_bounds__(256)
void ggml_gate_up_silu_q3_u16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_q3,
    const uint8_t* __restrict__ W_up_q3,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64]; // 0..63 = gate, 64..127 = up

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 64;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;

    const int load_r = tid & 15;
    const int load_g = (tid >> 4) & 1;
    const int load_t = tid >> 5; // 0..3 = gate, 4..7 = up
    const int row_b  = load_t * 16 + load_r;
    const uint8_t* W_src = (load_t < 4) ? W_gate_q3 : W_up_q3;
    const int n_sb    = K >> 8;
    const int n_tiles = N >> 4;
    const int tn_b    = (cta_n >> 4) + (load_t & 3);
    const bool valid_b = (tn_b < n_tiles);
    const int band_tn0   = tn_b & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn   = tn_b & 63;
    const uint8_t* W_band_base = valid_b
        ? (W_src + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ3U16TileBytes)
        : W_src;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * kQ3U16TileBytes) : 0ULL;

    const int a_r0 = tid >> 3;
    const int a_k8 = tid & 7;
    const int a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0}, g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t u00 = {0,0,0,0,0,0,0,0}, u01 = {0,0,0,0,0,0,0,0}, u10 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    uint32_t hdr_cur = 0;
    uint4 u0_cur{}, u1_cur{}, u2_cur{};
    if (total_steps > 0) {
        if (valid_b) {
            hdr_cur = __ldg(reinterpret_cast<const uint32_t*>(W_band_base + load_r * 4));
            u0_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 128 + load_r * 16));
            u1_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 384 + load_r * 16));
            u2_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 640 + load_r * 16));
        }
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        unpack_q3_u16_to_bf16_lds_swiz(hdr_cur,
            q3_select_sg(u0_cur, load_g), q3_select_sg(u1_cur, load_g), q3_select_sg(u2_cur, load_g),
            &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        nefon_lds_barrier();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        uint32_t hdr_n = hdr_cur;
        uint4 u0_n = u0_cur, u1_n = u1_cur, u2_n = u2_cur;
        uint4 xv0_n{}, xv1_n{}, xv2_n{}, xv3_n{};
        const int sg_n = ((next_step & 1) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 1) == 0 && valid_b) {
                const uint8_t* tp = W_band_base + size_t(next_step >> 2) * sb_tile_stride;
                const int h_n = (next_step >> 1) & 1;
                hdr_n = __ldg(reinterpret_cast<const uint32_t*>(tp + h_n * 64 + load_r * 4));
                const uint8_t* wp = tp + 128 + h_n * 768 + load_r * 16;
                u0_n = __ldg(reinterpret_cast<const uint4*>(wp + 0));
                u1_n = __ldg(reinterpret_cast<const uint4*>(wp + 256));
                u2_n = __ldg(reinterpret_cast<const uint4*>(wp + 512));
            }
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off]; xv1_n = x_row1[k8_off]; xv2_n = x_row2[k8_off]; xv3_n = x_row3[k8_off];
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
                const wmma_bf16x16_t a0 = q3_ld_bf16x16_wmma_swiz(&s_A[a_row0][0], a_row0, ks);
                const wmma_bf16x16_t a1 = q3_ld_bf16x16_wmma_swiz(&s_A[a_row1][0], a_row1, ks);
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[bg_row0][0], bg_row0, ks);
                  g00 = wmma_bf16_16x16x16(a0, b, g00); g10 = wmma_bf16_16x16x16(a1, b, g10); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[bg_row1][0], bg_row1, ks);
                  g01 = wmma_bf16_16x16x16(a0, b, g01); g11 = wmma_bf16_16x16x16(a1, b, g11); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[bu_row0][0], bu_row0, ks);
                  u00 = wmma_bf16_16x16x16(a0, b, u00); u10 = wmma_bf16_16x16x16(a1, b, u10); }
                { const wmma_bf16x16_t b = q3_ld_bf16x16_wmma_swiz(&s_B[bu_row1][0], bu_row1, ks);
                  u01 = wmma_bf16_16x16x16(a0, b, u01); u11 = wmma_bf16_16x16x16(a1, b, u11); }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n; u0_cur = u0_n; u1_cur = u1_n; u2_cur = u2_n;
            unpack_q3_u16_to_bf16_lds_swiz(hdr_cur,
                q3_select_sg(u0_cur, sg_n), q3_select_sg(u1_cur, sg_n), q3_select_sg(u2_cur, sg_n),
                &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            nefon_lds_barrier();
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

bool launch_ggml_q3_u16_gate_up_silu_q8_in(
    const void* W_gate_q3, const void* W_up_q3,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K,
    cudaStream_t stream, bool x128, bool* out_is_x128)
{
    if (out_is_x128) *out_is_x128 = false;
    if (!W_gate_q3 || !W_up_q3 || M <= 0 || M > 32 || N <= 0 || K <= 0 ||
        (N & 31) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_gate_q3) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_q3) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const uint8_t* wg = static_cast<const uint8_t*>(W_gate_q3);
    const uint8_t* wu = static_cast<const uint8_t*>(W_up_q3);
    if (out_is_x128 != nullptr && x128 && M <= 16 && (N & 127) == 0 &&
        std::getenv("NEFON_Q3_BN128") != nullptr &&
        std::getenv("NEFON_NO_Q3_BN128") == nullptr) {
        const int n_ctas128 = N >> 7;
        if (M <= 8) {
            ggml_q3_u16_gate_up_silu_bn128_w16_x128_gfx11_kernel<8><<<n_ctas128, 512, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        } else {
            ggml_q3_u16_gate_up_silu_bn128_w16_x128_gfx11_kernel<16><<<n_ctas128, 512, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        }
        *out_is_x128 = true;
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int n_ctas = N >> 5;
    if (x128 && M <= 16 && (K >= 512) && std::getenv("NEFON_NO_BK512") == nullptr) {
        if (M <= 8) {
            ggml_q3_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel<8><<<n_ctas, 256, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        } else {
            ggml_q3_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel<16><<<n_ctas, 256, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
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
    if (!W_q3 || M <= 0 || N <= 0 || K <= 0) return;
    static const bool force_cublas = (std::getenv("NEFON_Q3_U16_CUBLAS") != nullptr);
    if (!force_cublas && M >= 17 && (N & 15) == 0 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_q3) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0)) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        ggml_linear_q3_u16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_q3), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (!w_bf16_scratch || !y_bf16_scratch || !cublas) return;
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
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        launch_bf16_tile_to_f32_strided_vec4(y_bf16_scratch, y_f32, M, N, n0, tn, stream);
    }
}

bool launch_ggml_q3_u16_gate_up_silu_bf16_in(
    const void* W_gate_q3, const void* W_up_q3,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K, cudaStream_t stream)
{
    if (!W_gate_q3 || !W_up_q3 || M < 64 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        std::getenv("NEFON_Q3_U16_CUBLAS") != nullptr ||
        std::getenv("NEFON_NO_Q3_FUSED_GU_PREFILL") != nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W_gate_q3) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_q3) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) != 0)) {
        return false;
    }
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    ggml_gate_up_silu_q3_u16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_q3), static_cast<const uint8_t*>(W_up_q3),
        x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

// ============================================================================
// ALU-Free Zero-LUT Uniform 2-Bit (`Q2_U16`, 2.25 bpw, per-128 FP16 scales)
// ============================================================================
__device__ __forceinline__ void ggml_q2_u16_unpack32(
    uint32_t u0, uint32_t u1,
    int4& w0, int4& w1)
{
    constexpr uint32_t m3 = 0x03030303u;
    w0.x = int( u0       & m3);
    w0.y = int((u0 >> 2) & m3);
    w0.z = int((u0 >> 4) & m3);
    w0.w = int((u0 >> 6) & m3);
    w1.x = int( u1       & m3);
    w1.y = int((u1 >> 2) & m3);
    w1.z = int((u1 >> 4) & m3);
    w1.w = int((u1 >> 6) & m3);
}

__global__ __launch_bounds__(16)
void ggml_q4k_to_q2_u16_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_q2,
    int n_sb, size_t rbytes,
    const float* __restrict__ d_col_imp,
    bool wht128)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 16 + r) * rbytes + size_t(sb) * 144ULL;

    const int n_tiles = int(gridDim.x);
    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles - band_tn0);
    const int local_tn = tn & 63;
    uint8_t* dst_tile = dst_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * kQ2U16TileBytes;

    const uint4 hdr = *reinterpret_cast<const uint4*>(src_blk);
    const float d4    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin4 = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sc_u);

    constexpr float kClips[7]  = {1.00f, 0.90f, 0.80f, 0.72f, 0.64f, 0.56f, 0.48f};
    constexpr float kSigmas[7] = {1.15f, 1.35f, 1.55f, 1.75f, 2.00f, 2.30f, 2.65f};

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

        if (wht128) {
            // In-place 7-stage Randomized Walsh-Hadamard Transform (RHT-128 = H_128 * D),
            // bit-exact match to hf::fused_norm::detail::fwht128_warp.
            // Spreads weight outliers across all 128 channels without DC spikes; under RHT-128,
            // diagonal activation variance is uniform across each 128-block, so imp=1.0 is optimal.
            constexpr uint32_t kRhtMask[4] = {0xBDC4E756u, 0x0DC2A961u, 0xF2AC7A92u, 0xA914A3BFu};
            for (int k = 0; k < 128; ++k) {
                if ((kRhtMask[k >> 5] >> (k & 31)) & 1u) w[k] = -w[k];
            }
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += (len << 1)) {
                    for (int j = 0; j < len; ++j) {
                        const float a = w[i + j];
                        const float b = w[i + j + len];
                        w[i + j]       = a + b;
                        w[i + j + len] = a - b;
                    }
                }
            }
            constexpr float kInvSqrt128 = 0.08838834764831845f;
            sw = 128.0f;
            sy = 0.0f;
            w_min = 1e30f;
            w_max = -1e30f;
            for (int j = 0; j < 128; ++j) {
                const float rv = w[j] * kInvSqrt128;
                w[j] = rv;
                imp[j] = 1.0f;
                sy += rv;
                w_min = fminf(w_min, rv);
                w_max = fmaxf(w_max, rv);
            }
        }

        float best_ds = 0.0f;
        float best_dm = -w_min;
        const float span = w_max - w_min;
        if (span > 1e-8f && sw > 0.0f) {
            const float mu = sy / sw;
            float var = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const float dv = w[j] - mu;
                var += imp[j] * dv * dv;
            }
            const float sigma = sqrtf(fmaxf(var / sw, 1e-12f));
            float best_err = 1e30f;

            auto try_range = [&](float lo_c, float hi_c) {
                if (hi_c <= lo_c + 1e-8f) return;
                float d = fmaxf((hi_c - lo_c) * (1.0f / 3.0f), 1e-8f);
                float m = -lo_c;
                for (int it = 0; it < 2; ++it) {
                    const float inv_d = 1.0f / d;
                    float sq = 0.0f, sq2 = 0.0f, sqy = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        const float qf = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + m) * inv_d)));
                        const float iw = imp[j];
                        sq  += iw * qf;
                        sq2 += iw * qf * qf;
                        sqy += iw * qf * w[j];
                    }
                    const float det = sw * sq2 - sq * sq;
                    if (det > 1e-10f) {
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
                    const float qf = fminf(3.0f, fmaxf(0.0f, rintf((w[j] + m) * inv_d)));
                    const float diff = w[j] - (d * qf - m);
                    err += imp[j] * diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_ds = d;
                    best_dm = m;
                }
            };

            for (int ci = 0; ci < 7; ++ci) {
                const float alpha = kClips[ci];
                try_range(mu - alpha * (mu - w_min), mu + alpha * (w_max - mu));
            }
            for (int si = 0; si < 7; ++si) {
                const float ks = kSigmas[si];
                try_range(mu - ks * sigma, mu + ks * sigma);
            }
            // Asymmetric 2-step fine polish around winning (lo, hi)
            const float b_lo = -best_dm;
            const float b_hi = best_ds * 3.0f - best_dm;
            const float step = 0.08f * (b_hi - b_lo);
            if (step > 1e-8f) {
                try_range(b_lo - step, b_hi);
                try_range(b_lo + step, b_hi);
                try_range(b_lo, b_hi - step);
                try_range(b_lo, b_hi + step);
            }
        }

        const __half h_ds = __float2half_rn(best_ds);
        const __half h_dm = __float2half_rn(best_dm);
        const float ds_f = __half2float(h_ds);
        const float dm_f = __half2float(h_dm);
        const float inv_ds = (ds_f > 1e-8f) ? (1.0f / ds_f) : 0.0f;

        uint32_t u0_a[4] = {0, 0, 0, 0};
        uint32_t u1_a[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            uint32_t qv[32];
            for (int e = 0; e < 32; ++e) {
                qv[e] = (inv_ds > 0.0f)
                    ? uint32_t(max(0, min(3, __float2int_rn((w[sg * 32 + e] + dm_f) * inv_ds))))
                    : 0u;
            }
            uint32_t u0 = 0, u1 = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte0 = qv[0  + b] | (qv[4  + b] << 2) | (qv[8  + b] << 4) | (qv[12 + b] << 6);
                const uint32_t byte1 = qv[16 + b] | (qv[20 + b] << 2) | (qv[24 + b] << 4) | (qv[28 + b] << 6);
                u0 |= (byte0 << (b * 8));
                u1 |= (byte1 << (b * 8));
            }
            u0_a[sg] = u0;
            u1_a[sg] = u1;
        }

        const __half2 h2 = __halves2half2(h_ds, h_dm);
        *reinterpret_cast<__half2*>(dst_tile + h * 64 + r * 4) = h2;
        uint8_t* wp = dst_tile + 128 + size_t(h) * 512ULL + r * 16;
        *reinterpret_cast<uint4*>(wp + 0)   = make_uint4(u0_a[0], u0_a[1], u0_a[2], u0_a[3]);
        *reinterpret_cast<uint4*>(wp + 256) = make_uint4(u1_a[0], u1_a[1], u1_a[2], u1_a[3]);
    }
}

bool launch_ggml_q4k_to_q2_u16(
    const void* src_q4k, void* dst_q2_u16,
    int N, int K, cudaStream_t stream,
    const float* d_col_imp,
    bool wht128)
{
    if (!src_q4k || !dst_q2_u16 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_q2_u16) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rbytes = size_t(n_sb) * 144ULL;
    dim3 grid(N >> 4, n_sb);
    ggml_q4k_to_q2_u16_kernel<<<grid, 16, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_q2_u16),
        n_sb, rbytes, d_col_imp, wht128);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(128)
void ggml_dequant_q2_u16_bf16_kernel(
    const uint8_t* __restrict__ W_q2,
    __nv_bfloat16* __restrict__ dst_bf16,
    int n_tiles_total, int tn_start, int n_sb, int K)
{
    const int local_t = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int tn = tn_start + local_t;
    const int tid = int(threadIdx.x);
    const int r = tid & 15;
    const int g = tid >> 4; // 0..7
    const int h = g >> 2;
    const int sg = g & 3;

    const int band_tn0 = tn & ~63;
    const int band_tiles = min(64, n_tiles_total - band_tn0);
    const int local_tn = tn & 63;
    const uint8_t* tp = W_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * kQ2U16TileBytes;

    const uint32_t hdr = *reinterpret_cast<const uint32_t*>(tp + h * 64 + r * 4);
    const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
    const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
    const uint8_t* wp = tp + 128 + size_t(h) * 512ULL + r * 16;
    const uint32_t u0 = reinterpret_cast<const uint32_t*>(wp + 0)[sg];
    const uint32_t u1 = reinterpret_cast<const uint32_t*>(wp + 256)[sg];
    int4 w0, w1;
    ggml_q2_u16_unpack32(u0, u1, w0, w1);

    __nv_bfloat16* dst = dst_bf16 + size_t(local_t * 16 + r) * size_t(K) + size_t(sb * 256 + g * 32);
    const uint32_t ws[8] = {
        uint32_t(w0.x), uint32_t(w0.y), uint32_t(w0.z), uint32_t(w0.w),
        uint32_t(w1.x), uint32_t(w1.y), uint32_t(w1.z), uint32_t(w1.w)
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q4 = ws[i];
        dst[i * 4 + 0] = __float2bfloat16(ds * float((q4 >>  0) & 0xFFu) - dm);
        dst[i * 4 + 1] = __float2bfloat16(ds * float((q4 >>  8) & 0xFFu) - dm);
        dst[i * 4 + 2] = __float2bfloat16(ds * float((q4 >> 16) & 0xFFu) - dm);
        dst[i * 4 + 3] = __float2bfloat16(ds * float((q4 >> 24) & 0xFFu) - dm);
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(128)
void ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q2,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ union {
        struct { int8_t A[2][MAX_M][264]; float2 xsc[2][MAX_M][8]; } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int wn   = warp & 1;
    const int wk   = warp >> 1;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = int(blockIdx.x);
    const int tn   = bx * 2 + wn;

    const int a_r = tid >> 3, a_g = tid & 7;
    const int ng_tot = K >> 5;

    auto load_a_sb = [&](int buf, int sb) {
        #pragma unroll
        for (int r0 = 0; r0 < MAX_M; r0 += 16) {
            const int r = r0 + a_r;
            const int m_clamped = min(r, M - 1);
            const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K) + sb * 256 + a_g * 32;
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + 16);
            smem.s.xsc[buf][r][a_g] = make_float2(
                X_scale[size_t(m_clamped) * size_t(ng_tot) + sb * 8 + a_g],
                X_sum[size_t(m_clamped) * size_t(ng_tot) + sb * 8 + a_g]);
        }
    };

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
    const int n_tiles = N >> 4, band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_q2;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 512 + l16 * 16;

    int cur = 0;
    uint32_t hdr_cur = 0; uint4 u0_cur{}, u1_cur{};
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tp = W_band_base + size_t(sb_start) * sb_tile_stride;
        hdr_cur = *reinterpret_cast<const uint32_t*>(tp + hdr_off);
        u0_cur = gfx11_nt_load_u4(tp + w_off + 0);
        u1_cur = gfx11_nt_load_u4(tp + w_off + 256);
        nefon_lds_barrier();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        uint32_t hdr_nxt = 0; uint4 u0_nxt{}, u1_nxt{};
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tpn = W_band_base + size_t(sb + 1) * sb_tile_stride;
            hdr_nxt = *reinterpret_cast<const uint32_t*>(tpn + hdr_off);
            u0_nxt = gfx11_nt_load_u4(tpn + w_off + 0);
            u1_nxt = gfx11_nt_load_u4(tpn + w_off + 256);
        }

        const float ds = fp16_bits_to_f32(uint16_t(hdr_cur & 0xFFFFu));
        const float dm = fp16_bits_to_f32(uint16_t(hdr_cur >> 16));
        const uint32_t u0_a[4] = {u0_cur.x, u0_cur.y, u0_cur.z, u0_cur.w};
        const uint32_t u1_a[4] = {u1_cur.x, u1_cur.y, u1_cur.z, u1_cur.w};

        if constexpr (X128) {
            wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q2_u16_unpack32(u0_a[sg], u1_a[sg], w0, w1);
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
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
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
                ggml_q2_u16_unpack32(u0_a[sg], u1_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) sb_acc[i] += smem.s.xsc[cur][2 * i + hi][g].x * float(iacc[i]);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0,0,0,0,0,0,0,0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sb_acc[8 + i] += smem.s.xsc[cur][16 + 2 * i + hi][g].x * float(iacc1[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        }
        nefon_lds_barrier();
        cur = nxt; hdr_cur = hdr_nxt; u0_cur = u0_nxt; u1_cur = u1_nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) smem.red[wk][2 * i + hi][col] = acc[i];
    nefon_lds_barrier();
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

// High-BW BK=512 (2 superblocks/iter) Q2_U16 linear_q8_in for K >= 16384 (ffn_down)
template <bool SPLIT_K, int MAX_M = 16, bool X128 = false>
__global__ __launch_bounds__(128)
void ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q2,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ union {
        struct { int8_t A[MAX_M][520]; float2 xsc[MAX_M][16]; } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5, wn = warp & 1, wk = warp >> 1;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4, bx = int(blockIdx.x), tn = bx * 2 + wn;
    const int a_r = tid >> 3, a_g = tid & 7, m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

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
    const int n_tiles = N >> 4, band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_q2;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 512 + l16 * 16;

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
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
        const uint4 u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
        const uint4 u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{};
        if (has1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
        }
        nefon_lds_barrier();

        auto run_sb = [&](uint32_t hdr, uint4 u0, uint4 u1, int a_off, int g_base) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            if constexpr (X128) {
                wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    int4 w0, w1;
                    ggml_q2_u16_unpack32(u0a[sg], u1a[sg], w0, w1);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                }
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float xs128 = smem.s.xsc[m_idx][g_base + wk * 4].x;
                    const float xsum4 = smem.s.xsc[m_idx][g_base + wk * 4 + 0].y + smem.s.xsc[m_idx][g_base + wk * 4 + 1].y
                                      + smem.s.xsc[m_idx][g_base + wk * 4 + 2].y + smem.s.xsc[m_idx][g_base + wk * 4 + 3].y;
                    acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
                }
            } else {
                float sb_acc[MAX_M / 2];
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) sb_acc[i] = 0.0f;
                #pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
                    const int g = wk * 4 + sg;
                    int4 w0, w1;
                    ggml_q2_u16_unpack32(u0a[sg], u1a[sg], w0, w1);
                    const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                    const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                    wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                    iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                    iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                    #pragma unroll
                    for (int i = 0; i < (MAX_M / 2); ++i) {
                        sb_acc[i] += smem.s.xsc[2 * i + hi][g_base + g].x * float(iacc[i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float xsum4 = smem.s.xsc[m_idx][g_base + wk * 4 + 0].y + smem.s.xsc[m_idx][g_base + wk * 4 + 1].y
                                      + smem.s.xsc[m_idx][g_base + wk * 4 + 2].y + smem.s.xsc[m_idx][g_base + wk * 4 + 3].y;
                    acc[i] += ds * sb_acc[i] - dm * xsum4;
                }
            }
        };
        run_sb(hdr0, u0_0, u1_0, 0, 0);
        if (has1) run_sb(hdr1, u0_1, u1_1, 256, 8);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) smem.red[wk][2 * i + hi][col] = acc[i];
    nefon_lds_barrier();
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

template <int MAX_M = 16, bool X128 = true>
__global__ __launch_bounds__(256)
void ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_q2,
    const uint8_t* __restrict__ W_up_q2,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct { int8_t A[2][MAX_M][264]; float2 xsc[2][MAX_M][8]; } s;
        struct { float g[2][MAX_M][32]; float u[2][MAX_M][32]; } red;
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5;
    const int wg = warp >> 2, wn = (warp >> 1) & 1, wk = warp & 1;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 2 + wn;
    const int ng_tot = K >> 5, n_sb = K >> 8, n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_q2 : W_up_q2;
    const int band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_base;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;

    const int a_r = tid >> 4, a_u = tid & 15;
    auto load_a_sb = [&](int buf, int sb) {
        #pragma unroll
        for (int r0 = 0; r0 < MAX_M; r0 += 16) {
            const int r = r0 + a_r;
            const int m_clamped = min(r, M - 1);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][r][a_u * 16]) =
                *reinterpret_cast<const uint4*>(X_i8 + size_t(m_clamped) * size_t(K) + sb * 256 + a_u * 16);
            if (a_u < 8) {
                smem.s.xsc[buf][r][a_u] = make_float2(
                    X_scale[size_t(m_clamped) * size_t(ng_tot) + sb * 8 + a_u],
                    X_sum[size_t(m_clamped) * size_t(ng_tot) + sb * 8 + a_u]);
            }
        }
    };

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 512 + l16 * 16;

    int cur = 0;
    uint32_t hdr_cur = 0; uint4 u0_cur{}, u1_cur{};
    if (n_sb > 0) {
        load_a_sb(cur, 0);
        hdr_cur = *reinterpret_cast<const uint32_t*>(W_band_base + hdr_off);
        u0_cur = gfx11_nt_load_u4(W_band_base + w_off + 0);
        u1_cur = gfx11_nt_load_u4(W_band_base + w_off + 256);
        nefon_lds_barrier();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        uint32_t hdr_nxt = 0; uint4 u0_nxt{}, u1_nxt{};
        if (sb + 1 < n_sb) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tpn = W_band_base + size_t(sb + 1) * sb_tile_stride;
            hdr_nxt = *reinterpret_cast<const uint32_t*>(tpn + hdr_off);
            u0_nxt = gfx11_nt_load_u4(tpn + w_off + 0);
            u1_nxt = gfx11_nt_load_u4(tpn + w_off + 256);
        }
        const float ds = fp16_bits_to_f32(uint16_t(hdr_cur & 0xFFFFu));
        const float dm = fp16_bits_to_f32(uint16_t(hdr_cur >> 16));
        const uint32_t u0_a[4] = {u0_cur.x, u0_cur.y, u0_cur.z, u0_cur.w};
        const uint32_t u1_a[4] = {u1_cur.x, u1_cur.y, u1_cur.z, u1_cur.w};
        if constexpr (X128) {
            wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1; ggml_q2_u16_unpack32(u0_a[sg], u1_a[sg], w0, w1);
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
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += (xs128 * ds) * float(iacc[i]) - dm * xsum4;
            }
            if constexpr (MAX_M > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 16 + 2 * i + hi;
                    const float xs128 = smem.s.xsc[cur][m_idx][wk * 4].x;
                    const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                      + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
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
                int4 w0, w1; ggml_q2_u16_unpack32(u0_a[sg], u1_a[sg], w0, w1);
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
                wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < TILE0_N; ++i) sb_acc[i] += smem.s.xsc[cur][2 * i + hi][g].x * float(iacc[i]);
                if constexpr (MAX_M > 16) {
                    const wmma_iu8x16_t a0_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 0]));
                    const wmma_iu8x16_t a1_1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][16 + l16][g * 32 + 16]));
                    wmma_i32x8_t iacc1 = {0,0,0,0,0,0,0,0};
                    iacc1 = wmma_iu8_16x16x16(a0_1, b0, iacc1);
                    iacc1 = wmma_iu8_16x16x16(a1_1, b1, iacc1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sb_acc[8 + i] += smem.s.xsc[cur][16 + 2 * i + hi][g].x * float(iacc1[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xsum4 = smem.s.xsc[cur][m_idx][wk * 4 + 0].y + smem.s.xsc[cur][m_idx][wk * 4 + 1].y
                                  + smem.s.xsc[cur][m_idx][wk * 4 + 2].y + smem.s.xsc[cur][m_idx][wk * 4 + 3].y;
                acc[i] += ds * sb_acc[i] - dm * xsum4;
            }
        }
        nefon_lds_barrier();
        cur = nxt; hdr_cur = hdr_nxt; u0_cur = u0_nxt; u1_cur = u1_nxt;
    }

    const int col = wn * 16 + l16;
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.g[wk][2 * i + hi][col] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.u[wk][2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();
    const int ng_out = N >> 5;
    for (int m = warp; m < M; m += 8) {
        const float g = smem.red.g[0][m][lane] + smem.red.g[1][m][lane];
        const float u = smem.red.u[0][m][lane] + smem.red.u[1][m][lane];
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

// High-BW BK=512 (2 superblocks/iter) BN=32 w8 Q2_U16 Gate+Up+SiLU -> Q8_32 (638 GB/s, 6.09ms/52L!)
template <int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_q2_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_q2,
    const uint8_t* __restrict__ W_up_q2,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct { int8_t A[MAX_M][520]; float2 xsc128[MAX_M][4]; } s;
        struct { float g[2][MAX_M][32]; float u[2][MAX_M][32]; } red;
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5;
    const int wg = warp >> 2, wn = (warp >> 1) & 1, wk = warp & 1;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 2 + wn;
    const int ng_tot = K >> 5, n_sb = K >> 8, n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_q2 : W_up_q2;
    const int band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_base;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;

    const int a_r = tid >> 4, a_u = tid & 15, m_clamped = min(a_r, M - 1);
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 512 + l16 * 16;

    for (int sb = 0; sb < n_sb; sb += 2) {
        const bool has1 = (sb + 1 < n_sb);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_u * 16);
            if (a_u < 2) {
                const int g0 = sb * 8 + a_u * 4;
                smem.s.xsc128[a_r][a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
            }
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_u * 16);
                if (a_u < 2) {
                    const int g0 = (sb + 1) * 8 + a_u * 4;
                    smem.s.xsc128[a_r][2 + a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                }
            }
        }
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
        const uint4 u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
        const uint4 u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{};
        if (has1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
        }
        nefon_lds_barrier();

        auto run = [&](uint32_t hdr, uint4 u0, uint4 u1, int a_off, int sc_idx) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            wmma_i32x8_t iacc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q2_u16_unpack32(u0a[sg], u1a[sg], w0, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
            }
        };
        run(hdr0, u0_0, u1_0, 0, wk);
        if (has1) run(hdr1, u0_1, u1_1, 256, 2 + wk);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    if (wg == 0) {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.g[wk][2 * i + hi][col] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < (MAX_M / 2); ++i) smem.red.u[wk][2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();
    const int ng_out = N >> 5;
    for (int m = warp; m < M; m += 8) {
        const float g = smem.red.g[0][m][lane] + smem.red.g[1][m][lane];
        const float u = smem.red.u[0][m][lane] + smem.red.u[1][m][lane];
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

__device__ __forceinline__ void unpack_q2_u16_to_bf16_lds_swiz(
    uint32_t hdr, uint32_t u0, uint32_t u1,
    __nv_bfloat16* __restrict__ row_dst, int load_g, int row_id)
{
    const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
    const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
    int4 w0, w1;
    ggml_q2_u16_unpack32(u0, u1, w0, w1);
    uint4* d4 = reinterpret_cast<uint4*>(row_dst);
    const int sw = row_id & 7;
    auto pack2 = [&](uint32_t a, uint32_t b) -> uint4 {
        uint4 v;
        v.x = f32x2_to_bf16_u32(ds * float((a >>  0) & 0xFFu) - dm, ds * float((a >>  8) & 0xFFu) - dm);
        v.y = f32x2_to_bf16_u32(ds * float((a >> 16) & 0xFFu) - dm, ds * float((a >> 24) & 0xFFu) - dm);
        v.z = f32x2_to_bf16_u32(ds * float((b >>  0) & 0xFFu) - dm, ds * float((b >>  8) & 0xFFu) - dm);
        v.w = f32x2_to_bf16_u32(ds * float((b >> 16) & 0xFFu) - dm, ds * float((b >> 24) & 0xFFu) - dm);
        return v;
    };
    d4[(load_g * 4 + 0) ^ sw] = pack2(uint32_t(w0.x), uint32_t(w0.y));
    d4[(load_g * 4 + 1) ^ sw] = pack2(uint32_t(w0.z), uint32_t(w0.w));
    d4[(load_g * 4 + 2) ^ sw] = pack2(uint32_t(w1.x), uint32_t(w1.y));
    d4[(load_g * 4 + 3) ^ sw] = pack2(uint32_t(w1.z), uint32_t(w1.w));
}

// Fused register-dequant Q2_U16 BF16 WMMA prefill (BM=128, BN=128, BK=64, 32 KiB XOR-swizzled LDS).
__global__ __launch_bounds__(256)
void ggml_linear_q2_u16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_q2,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 128;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;

    const int load_r = tid & 15, load_g = (tid >> 4) & 1, load_t = tid >> 5;
    const int row_b = load_t * 16 + load_r;
    const int n_sb = K >> 8, n_tiles = N >> 4, tn_b = (cta_n >> 4) + load_t;
    const bool valid_b = (tn_b < n_tiles);
    const int band_tn0 = tn_b & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn_b & 63;
    const uint8_t* W_band_base = valid_b
        ? (W_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_q2;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;

    const int a_r0 = tid >> 3, a_k8 = tid & 7, a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0}, acc02 = {0,0,0,0,0,0,0,0}, acc03 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0}, acc12 = {0,0,0,0,0,0,0,0}, acc13 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    uint32_t hdr_cur = 0; uint4 u0_cur{}, u1_cur{};
    if (total_steps > 0) {
        if (valid_b) {
            hdr_cur = __ldg(reinterpret_cast<const uint32_t*>(W_band_base + load_r * 4));
            u0_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 128 + load_r * 16));
            u1_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 384 + load_r * 16));
        }
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        unpack_q2_u16_to_bf16_lds_swiz(hdr_cur, q3_select_sg(u0_cur, load_g), q3_select_sg(u1_cur, load_g),
            &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        nefon_lds_barrier();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        uint32_t hdr_n = hdr_cur; uint4 u0_n = u0_cur, u1_n = u1_cur;
        uint4 xv0_n{}, xv1_n{}, xv2_n{}, xv3_n{};
        const int sg_n = ((next_step & 1) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 1) == 0 && valid_b) {
                const uint8_t* tp = W_band_base + size_t(next_step >> 2) * sb_tile_stride;
                const int h_n = (next_step >> 1) & 1;
                hdr_n = __ldg(reinterpret_cast<const uint32_t*>(tp + h_n * 64 + load_r * 4));
                const uint8_t* wp = tp + 128 + h_n * 512 + load_r * 16;
                u0_n = __ldg(reinterpret_cast<const uint4*>(wp + 0));
                u1_n = __ldg(reinterpret_cast<const uint4*>(wp + 256));
            }
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off]; xv1_n = x_row1[k8_off]; xv2_n = x_row2[k8_off]; xv3_n = x_row3[k8_off];
        }

        if (cta_m + wm * 32 < M) {
            const int a_row0 = wm * 32 +  0 + l16, a_row1 = wm * 32 + 16 + l16;
            const int b_row0 = wn * 64 +  0 + l16, b_row1 = wn * 64 + 16 + l16;
            const int b_row2 = wn * 64 + 32 + l16, b_row3 = wn * 64 + 48 + l16;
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n; u0_cur = u0_n; u1_cur = u1_n;
            unpack_q2_u16_to_bf16_lds_swiz(hdr_cur, q3_select_sg(u0_cur, sg_n), q3_select_sg(u1_cur, sg_n),
                &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            nefon_lds_barrier();
        }
    }

    const int n0 = cta_n + wn * 64 +  0 + l16, n1 = cta_n + wn * 64 + 16 + l16;
    const int n2 = cta_n + wn * 64 + 32 + l16, n3 = cta_n + wn * 64 + 48 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m0 = cta_m + wm * 32 +  0 + 2 * i + hi;
        const int m1 = cta_m + wm * 32 + 16 + 2 * i + hi;
        if (m0 < M) {
            float* yr = Y_f32 + size_t(m0) * size_t(N);
            if (n0 < N) yr[n0] = acc00[i]; if (n1 < N) yr[n1] = acc01[i];
            if (n2 < N) yr[n2] = acc02[i]; if (n3 < N) yr[n3] = acc03[i];
        }
        if (m1 < M) {
            float* yr = Y_f32 + size_t(m1) * size_t(N);
            if (n0 < N) yr[n0] = acc10[i]; if (n1 < N) yr[n1] = acc11[i];
            if (n2 < N) yr[n2] = acc12[i]; if (n3 < N) yr[n3] = acc13[i];
        }
    }
}

// Fused register-dequant Q2_U16 Gate+Up+SiLU -> BF16 WMMA prefill (BM=128, BN=64, BK=64, 32 KiB LDS).
__global__ __launch_bounds__(256)
void ggml_gate_up_silu_q2_u16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_q2,
    const uint8_t* __restrict__ W_up_q2,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 64;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 1, wn = warp & 1;

    const int load_r = tid & 15, load_g = (tid >> 4) & 1, load_t = tid >> 5;
    const int row_b = load_t * 16 + load_r;
    const uint8_t* W_src = (load_t < 4) ? W_gate_q2 : W_up_q2;
    const int n_sb = K >> 8, n_tiles = N >> 4, tn_b = (cta_n >> 4) + (load_t & 3);
    const bool valid_b = (tn_b < n_tiles);
    const int band_tn0 = tn_b & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn_b & 63;
    const uint8_t* W_band_base = valid_b
        ? (W_src + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_src;
    const size_t sb_tile_stride = valid_b ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;

    const int a_r0 = tid >> 3, a_k8 = tid & 7, a_k8_sw = a_k8 ^ (a_r0 & 7);
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m +      a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row2 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 64 + a_r0, M - 1)) * size_t(K));
    const uint4* x_row3 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 96 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g00 = {0,0,0,0,0,0,0,0}, g01 = {0,0,0,0,0,0,0,0}, g10 = {0,0,0,0,0,0,0,0}, g11 = {0,0,0,0,0,0,0,0};
    wmma_f32x8_t u00 = {0,0,0,0,0,0,0,0}, u01 = {0,0,0,0,0,0,0,0}, u10 = {0,0,0,0,0,0,0,0}, u11 = {0,0,0,0,0,0,0,0};

    const int total_steps = K >> 6;
    uint32_t hdr_cur = 0; uint4 u0_cur{}, u1_cur{};
    if (total_steps > 0) {
        if (valid_b) {
            hdr_cur = __ldg(reinterpret_cast<const uint32_t*>(W_band_base + load_r * 4));
            u0_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 128 + load_r * 16));
            u1_cur  = __ldg(reinterpret_cast<const uint4*>(W_band_base + 384 + load_r * 16));
        }
        const uint4 xv0 = x_row0[a_k8], xv1 = x_row1[a_k8], xv2 = x_row2[a_k8], xv3 = x_row3[a_k8];
        unpack_q2_u16_to_bf16_lds_swiz(hdr_cur, q3_select_sg(u0_cur, load_g), q3_select_sg(u1_cur, load_g),
            &s_B[row_b][0], load_g, row_b);
        reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0;
        reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1;
        reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2;
        reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3;
        nefon_lds_barrier();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int next_step = step + 1;
        uint32_t hdr_n = hdr_cur; uint4 u0_n = u0_cur, u1_n = u1_cur;
        uint4 xv0_n{}, xv1_n{}, xv2_n{}, xv3_n{};
        const int sg_n = ((next_step & 1) << 1) + load_g;
        if (next_step < total_steps) {
            if ((next_step & 1) == 0 && valid_b) {
                const uint8_t* tp = W_band_base + size_t(next_step >> 2) * sb_tile_stride;
                const int h_n = (next_step >> 1) & 1;
                hdr_n = __ldg(reinterpret_cast<const uint32_t*>(tp + h_n * 64 + load_r * 4));
                const uint8_t* wp = tp + 128 + h_n * 512 + load_r * 16;
                u0_n = __ldg(reinterpret_cast<const uint4*>(wp + 0));
                u1_n = __ldg(reinterpret_cast<const uint4*>(wp + 256));
            }
            const int k8_off = (next_step << 3) + a_k8;
            xv0_n = x_row0[k8_off]; xv1_n = x_row1[k8_off]; xv2_n = x_row2[k8_off]; xv3_n = x_row3[k8_off];
        }

        if (cta_m + wm * 32 < M) {
            const int a_row0  = wm * 32 +  0 + l16, a_row1  = wm * 32 + 16 + l16;
            const int bg_row0 =      wn * 32 +  0 + l16, bg_row1 =      wn * 32 + 16 + l16;
            const int bu_row0 = 64 + wn * 32 +  0 + l16, bu_row1 = 64 + wn * 32 + 16 + l16;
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n; u0_cur = u0_n; u1_cur = u1_n;
            unpack_q2_u16_to_bf16_lds_swiz(hdr_cur, q3_select_sg(u0_cur, sg_n), q3_select_sg(u1_cur, sg_n),
                &s_B[row_b][0], load_g, row_b);
            reinterpret_cast<uint4*>(&s_A[     a_r0][0])[a_k8_sw] = xv0_n;
            reinterpret_cast<uint4*>(&s_A[32 + a_r0][0])[a_k8_sw] = xv1_n;
            reinterpret_cast<uint4*>(&s_A[64 + a_r0][0])[a_k8_sw] = xv2_n;
            reinterpret_cast<uint4*>(&s_A[96 + a_r0][0])[a_k8_sw] = xv3_n;
            nefon_lds_barrier();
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

// High-BW BN=64 (8 warps = 4 N-tiles x 2 K-halves) BK=512 Q2_U16 linear_q8_in (X128=true).
// Halves X_i8 global/LDS traffic per weight byte vs BN=32 and matches gate_up_silu's 8-warp occupancy.
template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_linear_q2_u16_bn64_w8_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_q2,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K,
    const uint8_t* __restrict__ d_g128_active = nullptr)
{
    __shared__ union {
        struct {
            int8_t A[MAX_M][520];
            float2 xsc128[MAX_M][4];
        } s;
        float red[2][MAX_M][64];
    } smem;

    const int tid = int(threadIdx.x), warp = tid >> 5, wn = warp & 3, wk = warp >> 2;
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = int(blockIdx.x), tn = bx * 4 + wn;
    const int a_r = tid >> 4, a_u = tid & 15, m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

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
    const int n_tiles = N >> 4, band_tn0 = tn & ~63, band_tiles = min(64, n_tiles - band_tn0), local_tn = tn & 63;
    const uint8_t* W_band_base = valid_tn
        ? (W_q2 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * kQ2U16TileBytes)
        : W_q2;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * kQ2U16TileBytes) : 0ULL;
    const int hdr_off = wk * 64 + l16 * 4;
    const int w_off   = 128 + wk * 512 + l16 * 16;

    for (int sb = sb_start; sb < sb_end; sb += 2) {
        const bool has1 = (sb + 1 < sb_end);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_u * 16);
            if (a_u < 2) {
                const int g0 = sb * 8 + a_u * 4;
                smem.s.xsc128[a_r][a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
            }
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_u * 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_u * 16);
                if (a_u < 2) {
                    const int g0 = (sb + 1) * 8 + a_u * 4;
                    smem.s.xsc128[a_r][2 + a_u] = make_float2(xs_row[g0], xsum_row[g0] + xsum_row[g0 + 1] + xsum_row[g0 + 2] + xsum_row[g0 + 3]);
                }
            }
        }
        const bool act0 = (d_g128_active == nullptr) || (d_g128_active[sb * 2 + wk] != 0);
        const bool act1 = has1 && ((d_g128_active == nullptr) || (d_g128_active[(sb + 1) * 2 + wk] != 0));
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        uint32_t hdr0 = 0; uint4 u0_0{}, u1_0{};
        if (act0) {
            hdr0 = *reinterpret_cast<const uint32_t*>(t0 + hdr_off);
            u0_0 = gfx11_nt_load_u4(t0 + w_off + 0);
            u1_0 = gfx11_nt_load_u4(t0 + w_off + 256);
        }
        uint32_t hdr1 = 0; uint4 u0_1{}, u1_1{};
        if (act1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const uint32_t*>(t1 + hdr_off);
            u0_1 = gfx11_nt_load_u4(t1 + w_off + 0);
            u1_1 = gfx11_nt_load_u4(t1 + w_off + 256);
        }
        nefon_lds_barrier();

        auto run_sb = [&](uint32_t hdr, uint4 u0, uint4 u1, int a_off, int sc_idx) {
            const float ds = fp16_bits_to_f32(uint16_t(hdr & 0xFFFFu));
            const float dm = fp16_bits_to_f32(uint16_t(hdr >> 16));
            const uint32_t u0a[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t u1a[4] = {u1.x, u1.y, u1.z, u1.w};
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                int4 w0, w1;
                ggml_q2_u16_unpack32(u0a[sg], u1a[sg], w0, w1);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
            }
        };
        if (act0) run_sb(hdr0, u0_0, u1_0, 0, wk);
        if (act1) run_sb(hdr1, u0_1, u1_1, 256, 2 + wk);
        nefon_lds_barrier();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) smem.red[wk][2 * i + hi][col] = acc[i];
    nefon_lds_barrier();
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

bool launch_ggml_q2_u16_linear_q8_in(
    const void* W_q2,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K,
    cudaStream_t stream, bool x128,
    const uint8_t* d_g128_active)
{
    if (!W_q2 || M <= 0 || M > 32 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_q2) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const int n_sb = K >> 8;
    const uint8_t* wp = static_cast<const uint8_t*>(W_q2);
    const bool use_bn64 = x128 && (M <= 16) && ((N & 63) == 0) &&
        ((K >= 16384) || (std::getenv("NEFON_BN64_ALL") != nullptr && K >= 2048)) &&
        (std::getenv("NEFON_NO_BN64") == nullptr) &&
        (std::getenv("NEFON_NO_BK512") == nullptr);
    if (use_bn64) {
        const int n_ctas64 = N >> 6;
        int sk = 1;
        if (const char* env_sk = std::getenv("NEFON_BN64_SK"); env_sk && env_sk[0] != '\0') {
            sk = std::max(1, std::min(8, std::atoi(env_sk)));
            if (n_sb < sk * 2) sk = 1;
        } else if (ggml_is_small_uma_igpu()) {
            sk = (n_ctas64 < 32 && n_sb >= 8) ? std::min(4, std::max(1, 64 / n_ctas64)) : 1;
        } else if (n_ctas64 < 192 && n_sb >= 8) {
            sk = std::min(4, std::max(1, 416 / n_ctas64));
        }
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        }
        dim3 grid(n_ctas64, sk);
        if (M <= 8) {
            if (sk > 1) ggml_linear_q2_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
            else        ggml_linear_q2_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
        } else {
            if (sk > 1) ggml_linear_q2_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
            else        ggml_linear_q2_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K, d_g128_active);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int n_ctas = (N + 31) / 32;
    int sk = 1;
    if (ggml_is_small_uma_igpu()) {
        if (n_ctas < 32 && n_sb >= 8) sk = std::min(4, std::max(1, 64 / n_ctas));
    } else {
        sk = (n_ctas < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / n_ctas)) : 1;
        if (sk == 1 && n_ctas >= 144 && n_ctas < 288 && (n_ctas % 48) != 0 && n_sb >= 32 &&
            std::getenv("NEFON_NO_SK3") == nullptr) {
            sk = 3;
        }
    }
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
    }
    dim3 grid(n_ctas, sk);
    const bool use_bk512 = (M <= 16) && (K >= 16384) && (std::getenv("NEFON_NO_BK512") == nullptr);
    if (use_bk512) {
        if (M <= 8) {
            if (sk > 1) {
                if (x128) ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<true, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<true, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                if (x128) ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<false, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<false, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        } else {
            if (sk > 1) {
                if (x128) ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<true, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<true, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                if (x128) ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<false, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
                else      ggml_linear_q2_u16_bn32_bk512_q8in_gfx11_kernel<false, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (M <= 8) {
        if (sk > 1) {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 8, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 8, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    } else if (M <= 16) {
        if (sk > 1) {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 16, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 16, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    } else {
        if (sk > 1) {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 32, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<true, 32, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (x128) ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 32, true><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else      ggml_linear_q2_u16_bn32_bk256_q8in_gfx11_kernel<false, 32, false><<<grid, 128, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q2_u16_gate_up_silu_q8_in(
    const void* W_gate_q2, const void* W_up_q2,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K,
    cudaStream_t stream, bool x128)
{
    if (!W_gate_q2 || !W_up_q2 || M <= 0 || M > 32 || N <= 0 || K <= 0 ||
        (N & 31) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_gate_q2) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_q2) & 15u) != 0) ||
        std::getenv("NEFON_NO_Q8IN") != nullptr) {
        return false;
    }
    const uint8_t* wg = static_cast<const uint8_t*>(W_gate_q2);
    const uint8_t* wu = static_cast<const uint8_t*>(W_up_q2);
    const int n_ctas = N >> 5;
    if (x128 && M <= 16 && (K >= 512) && std::getenv("NEFON_NO_BK512") == nullptr) {
        if (M <= 8) {
            ggml_q2_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel<8><<<n_ctas, 256, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        } else {
            ggml_q2_u16_gate_up_silu_bn32_w8_bk512_q8in_gfx11_kernel<16><<<n_ctas, 256, 0, stream>>>(
                wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (M <= 8) {
        if (x128) ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<8, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<8, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    } else if (M <= 16) {
        if (x128) ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<16, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<16, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    } else {
        if (x128) ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<32, true><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        else      ggml_q2_u16_gate_up_silu_bn32_w8_bk256_q8in_gfx11_kernel<32, false><<<n_ctas, 256, 0, stream>>>(wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

void launch_ggml_q2_u16_linear_bf16_in(
    const void* W_q2,
    const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!W_q2 || M <= 0 || N <= 0 || K <= 0) return;
    static const bool force_cublas = (std::getenv("NEFON_Q2_U16_CUBLAS") != nullptr);
    if (!force_cublas && M >= 17 && (N & 15) == 0 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_q2) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) == 0)) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        ggml_linear_q2_u16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_q2), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (!w_bf16_scratch || !y_bf16_scratch || !cublas) return;
    const int n_sb = K >> 8;
    const int n_tiles_total = N >> 4;
    const int tile_n = std::max(16, int(w_bf16_scratch_elems / size_t(K)) & ~15);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += tile_n) {
        const int tn = std::min(tile_n, N - n0);
        dim3 dgrid(tn >> 4, n_sb);
        ggml_dequant_q2_u16_bf16_kernel<<<dgrid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_q2), w_bf16_scratch, n_tiles_total, n0 >> 4, n_sb, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        launch_bf16_tile_to_f32_strided_vec4(y_bf16_scratch, y_f32, M, N, n0, tn, stream);
    }
}

bool launch_ggml_q2_u16_gate_up_silu_bf16_in(
    const void* W_gate_q2, const void* W_up_q2,
    const __nv_bfloat16* x_bf16_buf, __nv_bfloat16* y_bf16_out,
    int M, int N, int K, cudaStream_t stream)
{
    if (!W_gate_q2 || !W_up_q2 || M < 64 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        std::getenv("NEFON_Q2_U16_CUBLAS") != nullptr ||
        std::getenv("NEFON_NO_Q2_FUSED_GU_PREFILL") != nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W_gate_q2) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_q2) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(x_bf16_buf) & 15u) != 0)) {
        return false;
    }
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    ggml_gate_up_silu_q2_u16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_q2), static_cast<const uint8_t*>(W_up_q2),
        x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

#else
bool launch_ggml_q4k_to_q3_u16(const void*, void*, int, int, cudaStream_t, const float*) { return false; }
bool launch_ggml_q6k_to_q3_u16(const void*, void*, int, int, cudaStream_t, const float*) { return false; }
bool launch_ggml_q3_u16_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t, bool, const uint8_t*) { return false; }
bool launch_ggml_q3_u16_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q3_u16_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t, bool, bool* out_is_x128) {
    if (out_is_x128) *out_is_x128 = false;
    return false;
}
void launch_ggml_q3_u16_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) {}
bool launch_ggml_q3_u16_gate_up_silu_bf16_in(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_to_q2_u16(const void*, void*, int, int, cudaStream_t, const float*, bool) { return false; }
bool launch_ggml_q2_u16_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t, bool, const uint8_t*) { return false; }
bool launch_ggml_q2_u16_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t, bool) { return false; }
void launch_ggml_q2_u16_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) {}
bool launch_ggml_q2_u16_gate_up_silu_bf16_in(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t) { return false; }
#endif

} // namespace ggml_q
} // namespace hf
