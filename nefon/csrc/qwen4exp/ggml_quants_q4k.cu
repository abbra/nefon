#include "ggml_quants_common.cuh"

namespace hf {
namespace ggml_q {

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
        if (sb + 1 < sb_end) {
            unpack_sb(hdr_n, q_lo_n, q_hi_n, ax0_n, ax1_n, axs_n, axsum_n);
            nefon_lds_barrier();
        }
    }

    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();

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
            nefon_lds_barrier();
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
            nefon_lds_barrier();
            if (sb + 1 < sb_end) {
                unpack_w(h_n, q_lo_n, q_hi_n);
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0_n;
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1_n;
                s_xs[a_r][a_g] = axs_n;
                s_xsum[a_r][a_g] = axsum_n;
                nefon_lds_barrier();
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
    nefon_lds_barrier();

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
            nefon_lds_barrier();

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
            nefon_lds_barrier();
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
            nefon_lds_barrier();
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
            nefon_lds_barrier();

            load_hdr(w1_ptr, sb);
            load_half_b(w1_ptr, sb, half);
            nefon_lds_barrier();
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
            nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
        if (sb + 1 < sb_end) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            nefon_lds_barrier();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    nefon_lds_barrier();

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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
        if (sb + 1 < n_sb) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            nefon_lds_barrier();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = acc0[i];
        s_red1[wk][2 * i + hi][col] = acc1[i];
    }
    nefon_lds_barrier();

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
        launch_bf16_tile_to_f32_strided_vec4(y_bf16_scratch, y_f32, M, N, n0, tn, stream);
    }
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
    nefon_lds_barrier();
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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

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
        nefon_lds_barrier();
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

// High-BW BN=64 (8 warps = 4 N-tiles x 2 K-halves) BK=512 Q4K_U16 (kmaj=true, u16=true, x128=true)
// linear_q8_in for K >= 16384 (ffn_down on lossless Q4_K).
template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_u16_bn64_w8_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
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
    constexpr size_t TILE_BYTES = 2176ULL;
    constexpr int Q_OFF = 128;
    const uint8_t* W_band_base = valid_tn
        ? (W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(local_tn)) * TILE_BYTES)
        : W_t16;
    const size_t sb_tile_stride = valid_tn ? (size_t(band_tiles) * TILE_BYTES) : 0ULL;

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
        const uint8_t* t0 = W_band_base + size_t(sb) * sb_tile_stride;
        const float2 hdr0 = *reinterpret_cast<const float2*>(t0 + l16 * 8);
        uint4 q0[4], q1[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q0[sg] = gfx11_nt_load_u4(t0 + Q_OFF + g * 256 + l16 * 16);
        }
        float2 hdr1 = make_float2(0.0f, 0.0f);
        if (has1) {
            const uint8_t* t1 = t0 + sb_tile_stride;
            hdr1 = *reinterpret_cast<const float2*>(t1 + l16 * 8);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q1[sg] = gfx11_nt_load_u4(t1 + Q_OFF + g * 256 + l16 * 16);
            }
        }
        nefon_lds_barrier();

        auto run_sb = [&](float2 hdr, const uint4* q_arr, int a_off, int sc_idx) {
            const float ds = hdr.x;
            const float dm = hdr.y;
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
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
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
            }
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const float2 sc = smem.s.xsc128[2 * i + hi][sc_idx];
                acc[i] += (sc.x * ds) * float(iacc[i]) - dm * sc.y;
            }
        };
        run_sb(hdr0, q0, 0, wk);
        if (has1) run_sb(hdr1, q1, 256, 2 + wk);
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
    nefon_lds_barrier();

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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = __float2half(acc0[i]);
        s_red1[wk][2 * i + hi][col] = __float2half(acc1[i]);
    }
    nefon_lds_barrier();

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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc0[i];
    nefon_lds_barrier();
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
    nefon_lds_barrier();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc1[i];
    nefon_lds_barrier();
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
    const bool use_u16_bn64_bk512 = use_x128 && (M <= 16) && ((N & 63) == 0) &&
        ((K >= 16384) || (std::getenv("NEFON_BN64_ALL") != nullptr && K >= 2048)) &&
        (std::getenv("NEFON_NO_BN64") == nullptr) &&
        (std::getenv("NEFON_NO_BK512") == nullptr);
    if (use_u16_bn64_bk512) {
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
        const uint8_t* wp = static_cast<const uint8_t*>(W_t16_dev);
        if (M <= 8) {
            if (sk > 1) ggml_linear_q4k_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else        ggml_linear_q4k_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 8><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            if (sk > 1) ggml_linear_q4k_u16_bn64_w8_bk512_q8in_gfx11_kernel<true, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
            else        ggml_linear_q4k_u16_bn64_w8_bk512_q8in_gfx11_kernel<false, 16><<<grid, 256, 0, stream>>>(wp, x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const bool use_bn64 = (M <= 16) && ((std::getenv("NEFON_T16_BN64") != nullptr) ||
                          (M > 8 && N >= 32768 && std::getenv("NEFON_NO_LMHEAD_BN64") == nullptr));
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
    nefon_lds_barrier();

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
        nefon_lds_barrier();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_g[i];
    }
    nefon_lds_barrier();
    float g_vals[MAX_M / 4];
    #pragma unroll
    for (int k = 0; k < (MAX_M / 4); ++k) {
        const int m = warp + k * 4;
        g_vals[k] = smem.red[0][m][lane] + smem.red[1][m][lane];
    }
    nefon_lds_barrier();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_u[i];
    }
    nefon_lds_barrier();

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
    int M, int N, int K, int group_m = 4)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 64;
    const int cta_n = tile_n * 128;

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds(hdr_cur, q_n, &s_B[row_b][load_g * 32]);
            else               unpack_q4k_t16_u4_to_bf16_lds(g_n, hdr_cur, q_n, &s_B[row_b][load_g * 32]);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])      = xv0_n;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
            nefon_lds_barrier();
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


// High-intensity Q4_K T16/U16 BF16 WMMA prefill (BM=128, BN=128, BK=64, 32 KiB exact XOR-swizzled LDS -> 2 CTAs/CU).
// Doubles M-tile over BM=64 -> halves W_t16 reads & dequant ALU, 8 WMMAs per 6 LDS loads (32 WMMAs/step).
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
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
    int nt0, int nt1, int nt2, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64];

    int tile_m, n_blk;
    ggml_swizzle_cta_mn(group_m, tile_m, n_blk);
    const int cta_m = tile_m * 128;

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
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

// Fused Q4_K T16/U16 Gate + Up + SiLU -> BF16 WMMA prefill (BM=128, BN=64, BK=64, 32 KiB exact LDS).
// Reads X_bf16 once instead of twice and eliminates the 163 MiB/layer FP32 gate/up HBM round-trip.
template <bool KMAJ = false, bool U16 = false>
__global__ __launch_bounds__(256)
void ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int group_m = 4)
{
    __shared__ __nv_bfloat16 s_A[128][64];
    __shared__ __nv_bfloat16 s_B[128][64]; // rows 0..63 = gate, rows 64..127 = up

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 64;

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
        nefon_lds_barrier();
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
        nefon_lds_barrier();

        if (next_step < total_steps) {
            hdr_cur = hdr_n;
            if constexpr (U16) unpack_q4k_u16_u4_to_bf16_lds_swiz(hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
            else               unpack_q4k_t16_u4_to_bf16_lds_swiz(g_n, hdr_cur, q_n, &s_B[row_b][0], load_g, row_b);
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
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2, ggml_wmma_group_m());
        else     ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2, ggml_wmma_group_m());
    } else {
        if (u16) ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2, ggml_wmma_group_m());
        else     ggml_quad_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W0_t16), static_cast<const uint8_t*>(W1_t16),
            static_cast<const uint8_t*>(W2_t16), static_cast<const uint8_t*>(W3_t16),
            x_bf16_buf, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, nt0, nt1, nt2, ggml_wmma_group_m());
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
        if (allow_bm128 && M >= 96 && N >= 256 && ((N + 127) / 128) * ((M + 127) / 128) >= (ggml_is_small_uma_igpu() ? 16 : 48)) {
            dim3 grid((N + 127) / 128, (M + 127) / 128);
            if (kmaj) {
                if (u16) ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
                else     ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
            } else {
                if (u16) ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
                else     ggml_linear_q4k_t16_bm128_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        if (kmaj) {
            if (u16) ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<true, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
            else     ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
        } else {
            if (u16) ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
            else     ggml_linear_q4k_t16_bm64_bn128_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_bf16_buf, y_f32, M, N, K, ggml_wmma_group_m());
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
        launch_bf16_tile_to_f32_strided_vec4(y_bf16_scratch, y_f32, M, N, n0, tn, stream);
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
            x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
        else     ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<true, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
    } else {
        if (u16) ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<false, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
        else     ggml_gate_up_silu_q4k_t16_bm128_bn64_bk64_wmma_bf16_gfx11_kernel<false, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
            x_bf16_buf, y_bf16_out, M, N, K, ggml_wmma_group_m());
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
    int M, int N0, int N1, int N2, int N3, int K, int group_m = 4)
{
    __shared__ int8_t  s_A[128][64];
    __shared__ uint8_t s_B[128][64];
    __shared__ float2  s_d[128];
    __shared__ float2  s_x[128];

    int tile_m, bx;
    ggml_swizzle_cta_mn(group_m, tile_m, bx);
    const int cta_m = tile_m * 128;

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
        nefon_lds_barrier();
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
            nefon_lds_barrier();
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
            nefon_lds_barrier();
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
    int M, int N, int K, int group_m = 4)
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

    int tile_m, tile_n;
    ggml_swizzle_cta_mn(group_m, tile_m, tile_n);
    const int cta_m = tile_m * 128;
    const int cta_n = tile_n * 64;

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
        nefon_lds_barrier();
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
            nefon_lds_barrier();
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
            nefon_lds_barrier();
        }
    }

    nefon_lds_barrier();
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
        nefon_lds_barrier();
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
        nefon_lds_barrier();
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
            wp, nullptr, nullptr, nullptr, x_i8, x_scale, x_sum, y_f32, nullptr, nullptr, nullptr, M, N, 0, 0, 0, K, ggml_wmma_group_m());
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
            w0, w1, w2, w3, x_i8, x_scale, x_sum, y0_f32, y1_f32, y2_f32, y3_f32, M, N0, N1, N2, N3, K, ggml_wmma_group_m());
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
            wg, wu, x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K, ggml_wmma_group_m());
    }
    dim3 gx(((N >> 7) + 3) / 4, M);
    ggml_i8_x64_to_x128_inplace_kernel<<<gx, 128, 0, stream>>>(out_i8, out_scale, out_sum, M, N);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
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

#else
#if defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_pair_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    float*, float*, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) { return false; }
#endif
bool launch_ggml_q4k_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_repack_t32(const void*, void*, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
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
#endif

} // namespace ggml_q
} // namespace hf
