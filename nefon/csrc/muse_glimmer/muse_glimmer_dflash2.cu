#include "muse_glimmer_dflash2.cuh"
#include "muse_glimmer_frspec_d2t.hpp"
#include "ggml_quants.cuh"
#include "muse_glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace hf {
namespace muse_glimmer {

namespace {

// Gather [5, taps_stride, H] -> [M, 5*H] starting at `tap_row_offset`
__global__ __launch_bounds__(256)
void mg_df2_gather_taps_kernel(
    const float* __restrict__ taps,
    float* __restrict__ out,
    int M, int taps_stride, int H, int tap_row_offset = 0)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    float* dst = out + size_t(m) * size_t(5 * H);
    const int src_m = tap_row_offset + m;
    for (int t = 0; t < 5; ++t) {
        const float* src = taps + (size_t(t) * size_t(taps_stride) + size_t(src_m)) * size_t(H);
        for (int d = int(threadIdx.x); d < H; d += 256) {
            dst[size_t(t) * size_t(H) + size_t(d)] = src[d];
        }
    }
}

// Gather arbitrary indexed rows `d_tap_rows[0..M-1]` from [5, taps_stride, H] -> [M, 5*H]
__global__ __launch_bounds__(256)
void mg_df2_gather_taps_indexed_kernel(
    const float* __restrict__ taps,
    float* __restrict__ out,
    const int32_t* __restrict__ d_tap_rows,
    int M, int taps_stride, int H)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int src_m = d_tap_rows[m];
    float* dst = out + size_t(m) * size_t(5 * H);
    for (int t = 0; t < 5; ++t) {
        const float* src = taps + (size_t(t) * size_t(taps_stride) + size_t(src_m)) * size_t(H);
        for (int d = int(threadIdx.x); d < H; d += 256) {
            dst[size_t(t) * size_t(H) + size_t(d)] = src[d];
        }
    }
}

// Fill batched x[g*K + 0] = anchor_embds[g], x[g*K + 1..K-1] = mask_embd
__global__ __launch_bounds__(256)
void mg_df2_init_batched_x_kernel(
    const float* __restrict__ anchor_embds, // [B_slots, H]
    const float* __restrict__ mask_embd,    // [H]
    float* __restrict__ x,                  // [total_B, H]
    int total_B, int K_per_slot, int H)
{
    const int r = int(blockIdx.x);
    if (r >= total_B) return;
    const int g = r / K_per_slot;
    const int local_r = r - g * K_per_slot;
    const float* src = (local_r == 0) ? (anchor_embds + size_t(g) * size_t(H)) : mask_embd;
    float* dst = x + size_t(r) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        dst[d] = src[d];
    }
}

// Fill dual-root x[0..15]:
//   group 0 (rows 0..7) : [anchor_embd, c0_embd, mask, mask, mask, mask, mask, mask]
//   group 1 (rows 8..15): [anchor_embd, c1_embd, mask, mask, mask, mask, mask, mask]
__global__ __launch_bounds__(256)
void mg_df2_init_dual_root_x_kernel(
    const float* __restrict__ tok_embds, // [3, H]: [anchor, c0, c1]
    const float* __restrict__ mask_embd, // [H]
    float* __restrict__ x,               // [16, H]
    int H)
{
    const int r = int(blockIdx.x);
    if (r >= 16) return;
    const int g = r >> 3;       // 0 or 1
    const int local_r = r & 7;  // 0..7
    const float* src = (local_r == 0) ? (tok_embds + 0)
                     : ((local_r == 1) ? (tok_embds + size_t(1 + g) * size_t(H)) : mask_embd);
    float* dst = x + size_t(r) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        dst[d] = src[d];
    }
}

// Gather non-anchor prediction rows x[g*K + 1 + j] -> out[g*(K-1) + j] for LM head
__global__ __launch_bounds__(256)
void mg_df2_gather_pred_rows_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int B_slots, int K_per_slot, int H)
{
    const int p = int(blockIdx.x);
    const int pred_per_slot = K_per_slot - 1;
    if (p >= B_slots * pred_per_slot) return;
    const int g = p / pred_per_slot;
    const int j = p - g * pred_per_slot;
    const float* src = x + size_t(g * K_per_slot + 1 + j) * size_t(H);
    float* dst = out + size_t(p) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        dst[d] = src[d];
    }
}

// Fused RMSNorm -> F32 + BF16 in a single pass over x[B, H] (for BF16 conv_proj).
__global__ __launch_bounds__(256)
void mg_df2_rmsnorm_f32_bf16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int B, int H, float eps)
{
    const int m = int(blockIdx.x);
    if (m >= B) return;
    const int tid = int(threadIdx.x);
    const float* xr = x + size_t(m) * size_t(H);
    float* yf       = out_f32 + size_t(m) * size_t(H);
    __nv_bfloat16* yb = out_bf16 + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        const float val = xr[d] * inv * (w != nullptr ? w[d] : 1.0f);
        yf[d] = val;
        yb[d] = __float2bfloat16(val);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
// Direct BF16 M<=16 WMMA GEMM: Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T.
// BN=16, BK=256 (4 warps split K 4-ways, 4 WMMAs/warp/iter, 128B contiguous W reads/lane, half barriers).
__global__ __launch_bounds__(128)
void mg_df2_bf16_linear_m16_wmma_gfx11_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K]
    float* __restrict__ Y_f32,                // [M, N]
    int M, int N, int K)
{
    typedef short    wmma_bf16x16_t __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t   __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t   __attribute__((ext_vector_type(8)));

    const int n0 = int(blockIdx.x) * 16;
    if (n0 >= N) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> K split
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n_row = n0 + l16;

    __shared__ __nv_bfloat16 s_A[16][264];
    __shared__ float s_red[4][16][16];

    auto load_bf16_16 = [](const __nv_bfloat16* p) -> wmma_bf16x16_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_bf16x16_t, v);
    };

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int load_m = tid >> 3;          // 0..15
    const int load_c = (tid & 7) * 32;    // 0, 32, ..., 224 (32 BF16 = 64B = 4 x uint4)
    const __nv_bfloat16* x_row = (load_m < M) ? (X_bf16 + size_t(load_m) * size_t(K)) : nullptr;
    const __nv_bfloat16* w_row = W_bf16 + size_t(n_row) * size_t(K);

    for (int k0 = 0; k0 < K; k0 += 256) {
        if (x_row != nullptr) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + k0 + load_c);
            uint4* dst = reinterpret_cast<uint4*>(&s_A[load_m][load_c]);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&s_A[load_m][load_c]);
            dst[0] = make_uint4(0, 0, 0, 0); dst[1] = make_uint4(0, 0, 0, 0);
            dst[2] = make_uint4(0, 0, 0, 0); dst[3] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int kw0 = warp * 64;
        const wmma_bf16x16_t wb0 = load_bf16_16(w_row + k0 + kw0);
        const wmma_bf16x16_t wb1 = load_bf16_16(w_row + k0 + kw0 + 16);
        const wmma_bf16x16_t wa0 = load_bf16_16(&s_A[l16][kw0]);
        const wmma_bf16x16_t wa1 = load_bf16_16(&s_A[l16][kw0 + 16]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, wb0, acc);
        const wmma_bf16x16_t wb2 = load_bf16_16(w_row + k0 + kw0 + 32);
        const wmma_bf16x16_t wb3 = load_bf16_16(w_row + k0 + kw0 + 48);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, wb1, acc);
        const wmma_bf16x16_t wa2 = load_bf16_16(&s_A[l16][kw0 + 32]);
        const wmma_bf16x16_t wa3 = load_bf16_16(&s_A[l16][kw0 + 48]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa2, wb2, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa3, wb3, acc);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[warp][2 * i + hi][l16] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 2 * i + hi;
            if (m < M) {
                const float sum = s_red[0][m][l16] + s_red[1][m][l16] +
                                  s_red[2][m][l16] + s_red[3][m][l16];
                Y_f32[size_t(m) * size_t(N) + size_t(n_row)] = sum;
            }
        }
    }
}

// Quantize & repack a slice [row_off .. row_off + n_rows) of BF16 [n_rows, K] into coalesced per-row INT8-T16:
//   W_i8_t16[tn, g, half, r, 16] (size N*K bytes, 2x smaller than BF16) + W_row_scale[N].
__global__ __launch_bounds__(256)
void mg_df2_bf16_to_i8_t16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int8_t* __restrict__ dst_i8_t16,
    float* __restrict__ dst_row_scale,
    int row_off, int n_rows, int K)
{
    const int local_row = int(blockIdx.x);
    if (local_row >= n_rows) return;
    const int row = row_off + local_row;
    const int tid = int(threadIdx.x);
    const __nv_bfloat16* src_row = src_bf16 + size_t(local_row) * size_t(K);

    float mx = 0.0f;
    for (int k = tid; k < K; k += 256) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src_row[k])));
    }
    __shared__ float s_mx[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float gmx = s_mx[0];
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_mx[w]);
        s_mx[0] = fmaxf(gmx * (1.0f / 127.0f), 1e-8f);
        dst_row_scale[row] = s_mx[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / s_mx[0];
    const int tn = row >> 4;
    const int r  = row & 15;
    const int ng = K >> 5;
    for (int k = tid; k < K; k += 256) {
        const int g  = k >> 5;
        const int c  = k & 31;
        const int hi = c >> 4;
        const int c16 = c & 15;
        const int qi = max(-127, min(127, __float2int_rn(__bfloat162float(src_row[k]) * inv_s)));
        const size_t tile_off = (size_t(tn) * size_t(ng) + size_t(g)) * 512ULL;
        dst_i8_t16[tile_off + size_t(hi) * 256ULL + size_t(r) * 16ULL + size_t(c16)] = static_cast<int8_t>(qi);
    }
}

// Coalesced INT8-T16 WMMA linear for DFlash-2 conv_proj (M<=16, N%16==0, K%256==0):
// 8 Wave32 warps/CTA (each warp owns 1 group of 32 K-elements per BK=256 slice),
// non-temporal weight loads, signed INT8xINT8 WMMA, zero nibble unpack or x_sum!
__global__ __launch_bounds__(256)
void mg_df2_i8_t16_linear_m16_wmma_gfx11_kernel(
    const int8_t* __restrict__ W_i8_t16,
    const float* __restrict__ W_row_scale,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    typedef int wmma_i8x16_t __attribute__((ext_vector_type(4)));
    typedef int wmma_i32x8_t __attribute__((ext_vector_type(8)));

    __shared__ union {
        struct {
            int8_t A[2][16][264];
            float  xs[2][16][9];
        } s;
        float red[8][16][16];
    } smem;

    const int tn   = int(blockIdx.x);
    const int n0   = tn * 16;
    if (n0 >= N) return;
    const int tid  = int(threadIdx.x);
    const int wk   = tid >> 5;   // 0..7 (each warp handles g = wk in 0..7 per sb)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int a_r = tid >> 4;    // 0..15
    const int a_g = tid & 15;    // 0..7 active
    const int m_clamped = min(a_r, M - 1);
    const int ng = K >> 5;
    const int n_sb = K >> 8;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng);
    const int8_t* w_tn = W_i8_t16 + size_t(tn) * size_t(ng) * 512ULL;

    auto nt_u4 = [](const void* p) -> uint4 {
        return __builtin_bit_cast(uint4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(p)));
    };
    auto load_a = [&](int buf, int sb) {
        if (a_g < 8) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xs[buf][a_r][a_g] = xs_row[sb * 8 + a_g];
        }
    };

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int cur = 0;
    uint4 w0_cur = {0, 0, 0, 0}, w1_cur = {0, 0, 0, 0};
    if (n_sb > 0) {
        load_a(cur, 0);
        const int8_t* gptr = w_tn + size_t(wk) * 512ULL + size_t(l16) * 16ULL;
        w0_cur = nt_u4(gptr);
        w1_cur = nt_u4(gptr + 256);
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        uint4 w0_nxt = {0, 0, 0, 0}, w1_nxt = {0, 0, 0, 0};
        if (sb + 1 < n_sb) {
            load_a(nxt, sb + 1);
            const int8_t* gptr = w_tn + size_t((sb + 1) * 8 + wk) * 512ULL + size_t(l16) * 16ULL;
            w0_nxt = nt_u4(gptr);
            w1_nxt = nt_u4(gptr + 256);
        }
        const wmma_i8x16_t a0 = __builtin_bit_cast(wmma_i8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][wk * 32 + 0]));
        const wmma_i8x16_t a1 = __builtin_bit_cast(wmma_i8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][wk * 32 + 16]));
        const wmma_i8x16_t b0 = __builtin_bit_cast(wmma_i8x16_t, w0_cur);
        const wmma_i8x16_t b1 = __builtin_bit_cast(wmma_i8x16_t, w1_cur);
        wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, iacc, false);
        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, iacc, false);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            acc[i] += smem.s.xs[cur][m_idx][wk] * float(iacc[i]);
        }
        __syncthreads();
        cur = nxt;
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem.red[wk][2 * i + hi][l16] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const float ws = W_row_scale[n0 + l16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 2 * i + hi;
            if (m < M) {
                const float sum = (smem.red[0][m][l16] + smem.red[1][m][l16])
                                + (smem.red[2][m][l16] + smem.red[3][m][l16])
                                + (smem.red[4][m][l16] + smem.red[5][m][l16])
                                + (smem.red[6][m][l16] + smem.red[7][m][l16]);
                Y_f32[size_t(m) * size_t(N) + size_t(n0 + l16)] = sum * ws;
            }
        }
    }
}

// Native FP16 WMMA FlashAttention for DFlash-2 (B_slots groups x K<=16, GQA=4, D=128):
// 1 CTA per (kvh, split_k, group_g), 4 warps = 4 Q heads per KV head, each warp processes all
// K<=16 draft tokens of group `g` via 16x16x16 FP16 WMMA directly on FP16 slot ctx_k/ctx_v.
__global__ __launch_bounds__(128)
void mg_df2_block_attn_b16_gqa4_wmma_gfx11_kernel(
    const float* __restrict__ q,          // [B_slots * K, 32, 128]
    const __half* __restrict__ ctx_k,     // [max_slots, RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [max_slots, RING_CAP, 8, 128]
    float* __restrict__ partial,          // [B_slots * K, n_q_heads, split_k, 130]
    int past_len_arg, int B,              // B = K_per_slot (<= 16)
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    const int32_t* __restrict__ d_group_past_len = nullptr,
    const int32_t* __restrict__ d_group_slots = nullptr,
    size_t slot_kv_stride = 0)
{
    typedef _Float16 wmma_f16x16_t __attribute__((ext_vector_type(16)));
    typedef float    wmma_f32x8_t  __attribute__((ext_vector_type(8)));
    typedef uint32_t wmma_u32x8_t  __attribute__((ext_vector_type(8)));

    const int kvh = int(blockIdx.x);
    const int sp  = int(blockIdx.y);
    const int g   = int(blockIdx.z);
    if (kvh >= n_kv_heads || sp >= split_k) return;

    const int slot_id = d_group_slots ? d_group_slots[g] : 0;
    const __half* slot_k = ctx_k + size_t(slot_id) * slot_kv_stride;
    const __half* slot_v = ctx_v + size_t(slot_id) * slot_kv_stride;
    const float* q_grp = q + size_t(g * B) * size_t(n_q_heads) * 128;
    float* partial_grp = partial + size_t(g * B) * size_t(n_q_heads) * size_t(split_k) * 130;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> 4 Q heads per KV head
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int qh   = kvh * 4 + warp;

    const int past_len = d_group_past_len ? d_group_past_len[g] : past_len_arg;
    const int k_end    = past_len + B;
    const int blk_k_start = (swa_window > 0 && past_len + 1 > swa_window)
                                ? (past_len + 1 - swa_window)
                                : 0;
    const int total_tiles = (k_end > blk_k_start) ? ((k_end - blk_k_start + 15) >> 4) : 0;
    const int t0 = (sp * total_tiles) / split_k;
    const int t1 = ((sp + 1) * total_tiles) / split_k;

    constexpr float kScale = 0.08838834764831844f;
    wmma_f16x16_t q_f16[8];
    if (l16 < B) {
        const float* qp = q_grp + (size_t(l16) * size_t(n_q_heads) + size_t(qh)) * 128;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            wmma_u32x8_t qv;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 f4 = reinterpret_cast<const float4*>(qp + kc * 16)[j];
                const __half2 h0 = __halves2half2(__float2half(f4.x * kScale), __float2half(f4.y * kScale));
                const __half2 h1 = __halves2half2(__float2half(f4.z * kScale), __float2half(f4.w * kScale));
                qv[j * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
                qv[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
            q_f16[kc] = __builtin_bit_cast(wmma_f16x16_t, qv);
        }
    } else {
        wmma_u32x8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) q_f16[kc] = __builtin_bit_cast(wmma_f16x16_t, z);
    }

    int k_start_row[8];
    float m_max[8];
    float l_sum[8];
    wmma_f32x8_t o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = 2 * i + hi;
        if (b < B) {
            const int q_pos = past_len + b;
            k_start_row[i] = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
        } else {
            k_start_row[i] = k_end;
        }
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    __shared__ __half s_K[16][136];
    __shared__ __half s_V[128][24];
    __shared__ __half s_P[4][16][24];

    auto load_lds_f16 = [](const __half* p) -> wmma_f16x16_t {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
        wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(wmma_f16x16_t, v);
    };

    const int lt = tid >> 3;        // 0..15 (KV token in tile)
    const int lc = (tid & 7) * 16;  // 0, 16, ..., 112 (16 FP16 elems = 32B)

    for (int kt = t0; kt < t1; ++kt) {
        const int kp_base  = blk_k_start + (kt << 4);
        const int tile_len = min(16, k_end - kp_base);
        if (lt < tile_len) {
            const int slot = (kp_base + lt) % ring_cap;
            const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128 + size_t(lc);
            const uint4* ksrc = reinterpret_cast<const uint4*>(slot_k + kv_off);
            uint4* kdst = reinterpret_cast<uint4*>(&s_K[lt][lc]);
            kdst[0] = ksrc[0];
            kdst[1] = ksrc[1];

            const uint4 v0 = reinterpret_cast<const uint4*>(slot_v + kv_off)[0];
            const uint4 v1 = reinterpret_cast<const uint4*>(slot_v + kv_off)[1];
            const __half* vh0 = reinterpret_cast<const __half*>(&v0);
            const __half* vh1 = reinterpret_cast<const __half*>(&v1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_V[lc + j][lt] = vh0[j];
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_V[lc + 8 + j][lt] = vh1[j];
        } else {
            const __half hz = __float2half(0.0f);
            uint4* kdst = reinterpret_cast<uint4*>(&s_K[lt][lc]);
            kdst[0] = make_uint4(0, 0, 0, 0);
            kdst[1] = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int j = 0; j < 16; ++j) s_V[lc + j][lt] = hz;
        }
        __syncthreads();

        wmma_f32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const wmma_f16x16_t kb = load_lds_f16(&s_K[l16][kc * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_f16[kc], kb, s_acc);
        }

        const int k_pos = kp_base + l16;
        float alpha_arr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool k_ok = (l16 < tile_len) && (k_pos >= k_start_row[i]);
            const float s = k_ok ? s_acc[i] : -1e30f;
            float tmax = s;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
            const float new_max = fmaxf(m_max[i], tmax);
            const float alpha = __expf(m_max[i] - new_max);
            const float p = k_ok ? __expf(s - new_max) : 0.0f;
            float tsum = p;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 8);
            l_sum[i] = l_sum[i] * alpha + tsum;
            m_max[i] = new_max;
            alpha_arr[i] = alpha;
            s_P[warp][2 * i + hi][l16] = __float2half(p);
        }
        __syncwarp();

        const wmma_f16x16_t pa = load_lds_f16(&s_P[warp][l16][0]);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dc][i] *= alpha_arr[i];
            const wmma_f16x16_t vb = load_lds_f16(&s_V[dc * 16 + l16][0]);
            o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o_acc[dc]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = 2 * i + hi;
        if (b < B) {
            const size_t p_idx = ((size_t(b) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(sp)) * 130;
            if (l16 == 0) {
                partial_grp[p_idx + 128] = m_max[i];
                partial_grp[p_idx + 129] = l_sum[i];
            }
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                partial_grp[p_idx + dc * 16 + l16] = o_acc[dc][i];
            }
        }
    }
}
#endif

// Fused RMSNorm -> F32 + symmetric Q8_0 (group-32 or group-128) in a single pass over x[B, H].
__global__ __launch_bounds__(256)
void mg_df2_rmsnorm_f32_i8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int B, int H, float eps,
    bool per128 = false)
{
    const int m = int(blockIdx.x);
    if (m >= B) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + size_t(m) * size_t(H);
    float* yf       = out_f32 + size_t(m) * size_t(H);
    int8_t* yi      = out_i8 + size_t(m) * size_t(H);
    const int ng    = H >> 5;
    float* sr       = out_scale + size_t(m) * size_t(ng);
    float* sumr     = out_sum + size_t(m) * size_t(ng);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);

    if (per128 && (H & 127) == 0) {
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int d4 = g128 * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4*>(xr + d4);
            const float4 wv = (w != nullptr) ? *reinterpret_cast<const float4*>(w + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 val = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
            *reinterpret_cast<float4*>(yf + d4) = val;
            float mx = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            const int q0 = max(-127, min(127, __float2int_rn(val.x * inv_xs)));
            const int q1 = max(-127, min(127, __float2int_rn(val.y * inv_xs)));
            const int q2 = max(-127, min(127, __float2int_rn(val.z * inv_xs)));
            const int q3 = max(-127, min(127, __float2int_rn(val.w * inv_xs)));
            const uint32_t packed = (uint32_t(uint8_t(int8_t(q0)))) |
                                    (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                    (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                    (uint32_t(uint8_t(int8_t(q3))) << 24);
            *reinterpret_cast<uint32_t*>(yi + d4) = packed;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if ((lane & 7) == 0) {
                const int g = g128 * 4 + (lane >> 3);
                sr[g] = xs;
                sumr[g] = float(qsum) * xs;
            }
        }
        return;
    }

    for (int g = warp; g < ng; g += 8) {
        const int d = g * 32 + lane;
        const float val = xr[d] * inv * (w != nullptr ? w[d] : 1.0f);
        yf[d] = val;
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
        }
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        yi[d] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0) {
            sr[g] = xs;
            sumr[g] = qsum * xs;
        }
    }
}

// Fused 2-tap group-16 dynamic causal pre-conv -> symmetric Q8_0 (group-32 or group-128), skipping d_conv_ HBM round-trip.
// When `group_len > 0`, resets the causal tap at each independent batch group boundary (`r % group_len == 0`).
__global__ __launch_bounds__(256)
void mg_df2_conv_pre_i8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int B, int H, int group_size,
    int group_len = 0,
    bool per128 = false)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int local_r = (group_len > 0) ? (r % group_len) : r;
    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int groups = H / group_size;
    const int ng     = H >> 5;
    const float* dr  = dyn + size_t(r) * size_t(4 * groups);
    const float* zr  = z + size_t(r) * size_t(H);
    int8_t* yi       = out_i8 + size_t(r) * size_t(H);
    float* sr        = out_scale + size_t(r) * size_t(ng);
    float* sumr      = out_sum + size_t(r) * size_t(ng);

    if (per128 && (H & 127) == 0 && (group_size & 3) == 0) {
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int c4 = g128 * 128 + lane * 4;
            const int cg = c4 / group_size;
            const float4 b0 = *reinterpret_cast<const float4*>(base + c4);
            const float4 z0 = *reinterpret_cast<const float4*>(zr + c4);
            const float d0  = dr[cg];
            float4 val = make_float4((b0.x + d0) * z0.x, (b0.y + d0) * z0.y,
                                     (b0.z + d0) * z0.z, (b0.w + d0) * z0.w);
            if (local_r > 0) {
                const float4 b1 = *reinterpret_cast<const float4*>(base + H + c4);
                const float4 z1 = *reinterpret_cast<const float4*>(zr + c4 - H);
                const float d1  = dr[groups + cg];
                val.x = fmaf(b1.x + d1, z1.x, val.x);
                val.y = fmaf(b1.y + d1, z1.y, val.y);
                val.z = fmaf(b1.z + d1, z1.z, val.z);
                val.w = fmaf(b1.w + d1, z1.w, val.w);
            }
            float mx = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            const int q0 = max(-127, min(127, __float2int_rn(val.x * inv_xs)));
            const int q1 = max(-127, min(127, __float2int_rn(val.y * inv_xs)));
            const int q2 = max(-127, min(127, __float2int_rn(val.z * inv_xs)));
            const int q3 = max(-127, min(127, __float2int_rn(val.w * inv_xs)));
            const uint32_t packed = (uint32_t(uint8_t(int8_t(q0)))) |
                                    (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                    (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                    (uint32_t(uint8_t(int8_t(q3))) << 24);
            *reinterpret_cast<uint32_t*>(yi + c4) = packed;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if ((lane & 7) == 0) {
                const int g = g128 * 4 + (lane >> 3);
                sr[g] = xs;
                sumr[g] = float(qsum) * xs;
            }
        }
        return;
    }

    for (int g = warp; g < ng; g += 8) {
        const int c = g * 32 + lane;
        const int cg = c / group_size;
        float val = (base[c] + dr[cg]) * zr[c];
        if (local_r > 0) val += (base[H + c] + dr[groups + cg]) * zr[c - H];
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
        }
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        yi[c] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_down_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0) {
            sr[g] = xs;
            sumr[g] = qsum * xs;
        }
    }
}

// 2-tap group-16 dynamic causal pre-conv over B rows
__global__ __launch_bounds__(256)
void mg_df2_conv_pre_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    float* __restrict__ out,
    int B, int H, int group_size,
    int group_len = 0)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int local_r = (group_len > 0) ? (r % group_len) : r;
    const int groups = H / group_size;
    const int dyn_dim = 4 * groups;
    const float* dr = dyn + size_t(r) * size_t(dyn_dim);
    const float* zr = z + size_t(r) * size_t(H);
    float* yr = out + size_t(r) * size_t(H);
    for (int c = int(threadIdx.x); c < H; c += 256) {
        const int g = c / group_size;
        float acc = (base[c] + dr[g]) * zr[c];
        if (local_r > 0) acc += (base[H + c] + dr[groups + g]) * zr[c - H];
        yr[c] = acc;
    }
}

// 2-tap group-16 dynamic causal post-conv + residual add into x[B, H]
__global__ __launch_bounds__(256)
void mg_df2_conv_post_add_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    float* __restrict__ x,
    int B, int H, int group_size,
    int group_len = 0)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int local_r = (group_len > 0) ? (r % group_len) : r;
    const int groups = H / group_size;
    const int dyn_dim = 4 * groups;
    const float* dr = dyn + size_t(r) * size_t(dyn_dim) + 2 * groups;
    const float* b2 = base + 2 * H;
    const float* zr = z + size_t(r) * size_t(H);
    float* xr = x + size_t(r) * size_t(H);
    for (int c = int(threadIdx.x); c < H; c += 256) {
        const int g = c / group_size;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (local_r > 0) acc += (b2[H + c] + dr[groups + g]) * zr[c - H];
        xr[c] += acc;
    }
}

// Fused 2-tap causal post-conv + residual add into x[B, H] + next RMSNorm -> (out_f32, out_i8, out_scale, out_sum).
// When skip_row0 != 0, row 0 updates x[0, :] but skips writing norm outputs, while rows r >= 1 write to row (r - 1).
__global__ __launch_bounds__(256)
void mg_df2_conv_post_add_rmsnorm_f32_i8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int B, int H, int group_size, int group_len,
    float eps, bool per128 = false, int skip_row0 = 0)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_r = (group_len > 0) ? (r % group_len) : r;
    const int groups = H / group_size;
    const int dyn_dim = 4 * groups;
    const float* dr = dyn + size_t(r) * size_t(dyn_dim) + 2 * groups;
    const float* b2 = base + 2 * H;
    const float* zr = z + size_t(r) * size_t(H);
    float* xr = x + size_t(r) * size_t(H);

    float sq = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int g = c / group_size;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (local_r > 0) acc += (b2[H + c] + dr[groups + g]) * zr[c - H];
        const float xn = xr[c] + acc;
        xr[c] = xn;
        sq = fmaf(xn, xn, sq);
    }
    if (skip_row0 && r == 0) return;

    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(s_red[0] / float(H) + eps);

    const int out_r = skip_row0 ? (r - 1) : r;
    float* yf       = out_f32 + size_t(out_r) * size_t(H);
    int8_t* yi      = out_i8 + size_t(out_r) * size_t(H);
    const int ng    = H >> 5;
    float* sr       = out_scale + size_t(out_r) * size_t(ng);
    float* sumr     = out_sum + size_t(out_r) * size_t(ng);

    if (per128 && (H & 127) == 0) {
        const int ng128 = H >> 7;
        for (int g128 = warp; g128 < ng128; g128 += 8) {
            const int d4 = g128 * 128 + lane * 4;
            const float4 xv = *reinterpret_cast<const float4*>(xr + d4);
            const float4 wv = (norm_w != nullptr) ? *reinterpret_cast<const float4*>(norm_w + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 val = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
            *reinterpret_cast<float4*>(yf + d4) = val;
            float mx = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            const int q0 = max(-127, min(127, __float2int_rn(val.x * inv_xs)));
            const int q1 = max(-127, min(127, __float2int_rn(val.y * inv_xs)));
            const int q2 = max(-127, min(127, __float2int_rn(val.z * inv_xs)));
            const int q3 = max(-127, min(127, __float2int_rn(val.w * inv_xs)));
            const uint32_t packed = (uint32_t(uint8_t(int8_t(q0)))) |
                                    (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                    (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                    (uint32_t(uint8_t(int8_t(q3))) << 24);
            *reinterpret_cast<uint32_t*>(yi + d4) = packed;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if ((lane & 7) == 0) {
                const int g = g128 * 4 + (lane >> 3);
                sr[g] = xs;
                sumr[g] = float(qsum) * xs;
            }
        }
        return;
    }

    for (int g = warp; g < ng; g += 8) {
        const int d = g * 32 + lane;
        const float val = xr[d] * inv * (norm_w != nullptr ? norm_w[d] : 1.0f);
        yf[d] = val;
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        yi[d] = static_cast<int8_t>(qi);
        float qsum = float(qi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            sr[g] = xs;
            sumr[g] = qsum * xs;
        }
    }
}

// In-place L2-resident rescale of group-32 Q8_0 -> group-128 X128 layout for DFlash-2 Q3/Q2 ffn_down.
__global__ __launch_bounds__(128)
void mg_df2_i8_g32_to_x128_inplace_kernel(
    int8_t* __restrict__ qi8,
    float* __restrict__ scale,
    float* __restrict__ sum,
    int M, int N)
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
    const float4 s4 = *reinterpret_cast<const float4*>(sc_p);
    const float new_s = fmaxf(fmaxf(s4.x, s4.y), fmaxf(s4.z, s4.w));
    const int sub = lane >> 3;
    const float old_s = (sub == 0) ? s4.x : ((sub == 1) ? s4.y : ((sub == 2) ? s4.z : s4.w));
    if (old_s >= new_s || new_s <= 1e-12f) return;

    const float ratio = old_s / new_s;
    uint32_t* p4 = reinterpret_cast<uint32_t*>(qi8 + size_t(m) * size_t(N) + size_t(g128 * 128 + lane * 4));
    const uint32_t raw = *p4;
    const int q0 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>(raw & 0xFFu)) * ratio)));
    const int q1 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 8) & 0xFFu)) * ratio)));
    const int q2 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 16) & 0xFFu)) * ratio)));
    const int q3 = max(-127, min(127, __float2int_rn(float(static_cast<int8_t>((raw >> 24) & 0xFFu)) * ratio)));
    *p4 = (uint32_t(uint8_t(int8_t(q0)))) |
          (uint32_t(uint8_t(int8_t(q1))) << 8) |
          (uint32_t(uint8_t(int8_t(q2))) << 16) |
          (uint32_t(uint8_t(int8_t(q3))) << 24);
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    if ((lane & 7) == 0) {
        sc_p[sub] = new_s;
        sm_p[sub] = float(qsum) * new_s;
    }
}

// Non-causal block-K SWA-2048 GQA 32:8 attention over [slot_ctx_kv[c0..past_len-1], block_kv[0..K-1]]
// Supports multi-slot batched groups (`total_B = B_slots * K_per_slot`, `group_len = K_per_slot`).
// 1 warp per (b, qh), 4 warps/CTA.
__global__ __launch_bounds__(128)
void mg_df2_block_attn_d128_kernel(
    const float* __restrict__ q,          // [total_B, 32, 128]
    const __half* __restrict__ ctx_k,     // [max_slots, RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [max_slots, RING_CAP, 8, 128]
    float* __restrict__ out,              // [total_B, 32, 128]
    int past_len_arg, int B,              // total_B
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap,
    const int32_t* __restrict__ d_group_past_len = nullptr,
    int group_len = 0,
    const int32_t* __restrict__ d_group_slots = nullptr,
    size_t slot_kv_stride = 0)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * n_q_heads;
    if (warp_global >= total) return;

    const int b = warp_global / n_q_heads;
    const int qh = warp_global - b * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int K = (group_len > 0) ? group_len : B;
    const int g = b / K;
    const int local_b = b - g * K;
    const int slot_id = d_group_slots ? d_group_slots[g] : 0;
    const __half* slot_k = ctx_k + size_t(slot_id) * slot_kv_stride;
    const __half* slot_v = ctx_v + size_t(slot_id) * slot_kv_stride;

    const int past_len = d_group_past_len ? d_group_past_len[g] : past_len_arg;
    const int q_pos = past_len + local_b;
    const int k_start = (swa_window > 0 && q_pos + 1 > swa_window)
                            ? (q_pos + 1 - swa_window)
                            : 0;
    const int k_end = past_len + K; // non-causal across the group's K draft block!

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(warp_global) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    auto unpack_h4 = [](const uint2& u) -> float4 {
        const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = k_start; kp < k_end; ++kp) {
        const int slot = kp % ring_cap;
        const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(slot_k + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(slot_v + kv_off)[lane]);
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + size_t(warp_global) * 128)[lane] = acc;
}

// Fused multi-Q-token block-K SWA-2048 GQA 32:8 attention (supports multi-slot `blockIdx.z = g * split_k + ks`):
// Each CTA handles 8 draft tokens x 4 Q heads (32 queries across 8 warps = 4 queries/warp)
// and stages 8 KV tokens per barrier in LDS -> 8x less KV HBM traffic and 12x fewer barriers.
__global__ __launch_bounds__(256)
void mg_df2_block_attn_b16_gqa4_splitk_kernel(
    const float* __restrict__ q,          // [B_slots * K, 32, 128]
    const __half* __restrict__ ctx_k,     // [max_slots, RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [max_slots, RING_CAP, 8, 128]
    float* __restrict__ partial,          // [B_slots * K, n_q_heads, split_k, 130]
    int past_len_arg, int B,              // K_per_slot (<= 16)
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    const int32_t* __restrict__ d_group_past_len = nullptr,
    const int32_t* __restrict__ d_group_slots = nullptr,
    size_t slot_kv_stride = 0)
{
    const int b0  = int(blockIdx.x) * 8;
    const int kvh = int(blockIdx.y);
    const int g   = int(blockIdx.z) / split_k;
    const int ks  = int(blockIdx.z) - g * split_k;
    if (b0 >= B || kvh >= n_kv_heads || ks >= split_k) return;

    const int slot_id = d_group_slots ? d_group_slots[g] : 0;
    const __half* slot_k = ctx_k + size_t(slot_id) * slot_kv_stride;
    const __half* slot_v = ctx_v + size_t(slot_id) * slot_kv_stride;
    const float* q_grp = q + size_t(g * B) * size_t(n_q_heads) * 128;
    float* partial_grp = partial + size_t(g * B) * size_t(n_q_heads) * size_t(split_k) * 130;

    const int warp      = int(threadIdx.x) >> 5; // 0..7
    const int lane      = int(threadIdx.x) & 31; // 0..31
    const int q_h_local = warp & 3;              // 0..3 -> 4 Q heads per KV head
    const int qh        = kvh * 4 + q_h_local;
    const int b_sub     = b0 + ((warp >> 2) << 2); // warps 0..3 -> b0+0..3, warps 4..7 -> b0+4..7

    const int past_len    = d_group_past_len ? d_group_past_len[g] : past_len_arg;
    const int k_start_min = (swa_window > 0 && past_len + b0 + 1 > swa_window)
                                ? (past_len + b0 + 1 - swa_window)
                                : 0;
    const int k_end       = past_len + B;
    const int total_k     = (k_end > k_start_min) ? (k_end - k_start_min) : 0;
    const int k_per       = (total_k + split_k - 1) / split_k;
    const int ks_start    = k_start_min + ks * k_per;
    const int ks_end      = min(k_end, ks_start + k_per);

    constexpr float kScale = 0.08838834764831844f;
    float4 q4[4];
    int k_start_j[4];
    float m_max[4];
    float l_sum[4];
    float4 acc[4];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tb = b_sub + j;
        if (tb < B) {
            const float4 qv = reinterpret_cast<const float4*>(
                q_grp + (size_t(tb) * size_t(n_q_heads) + size_t(qh)) * 128)[lane];
            q4[j] = make_float4(qv.x * kScale, qv.y * kScale, qv.z * kScale, qv.w * kScale);
            const int q_pos = past_len + tb;
            k_start_j[j] = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
        } else {
            q4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            k_start_j[j] = k_end;
        }
        m_max[j] = -1e30f;
        l_sum[j] = 0.0f;
        acc[j]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ float4 s_k[8][32];
    __shared__ float4 s_v[8][32];

    for (int kp0 = ks_start; kp0 < ks_end; kp0 += 8) {
        const int n_tile = min(8, ks_end - kp0);
        if (warp < n_tile) {
            const int kp = kp0 + warp;
            const int slot = kp % ring_cap;
            const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
            const uint2 ku = reinterpret_cast<const uint2*>(slot_k + kv_off)[lane];
            const uint2 vu = reinterpret_cast<const uint2*>(slot_v + kv_off)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            s_k[warp][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            s_v[warp][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            const int kp = kp0 + t;
            const float4 k4 = s_k[t][lane];
            const float4 v4 = s_v[t][lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dot = q4[j].x * k4.x + q4[j].y * k4.y + q4[j].z * k4.z + q4[j].w * k4.w;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
                }
                const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
                if (kp >= k_start_j[j]) {
                    const float new_max = fmaxf(m_max[j], score);
                    const float alpha   = __expf(m_max[j] - new_max);
                    const float p       = __expf(score - new_max);
                    l_sum[j] = l_sum[j] * alpha + p;
                    acc[j].x = acc[j].x * alpha + p * v4.x;
                    acc[j].y = acc[j].y * alpha + p * v4.y;
                    acc[j].z = acc[j].z * alpha + p * v4.z;
                    acc[j].w = acc[j].w * alpha + p * v4.w;
                    m_max[j] = new_max;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tb = b_sub + j;
        if (tb < B) {
            float* dst = partial_grp + ((size_t(tb) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(ks)) * 130;
            mg_store_f4_a8(dst + 4 * lane, acc[j]);
            if (lane == 0) {
                dst[128] = m_max[j];
                dst[129] = l_sum[j];
            }
        }
    }
}

__global__ __launch_bounds__(128)
void mg_df2_block_attn_gqa4_splitk_kernel(
    const float* __restrict__ q,          // [B_slots * K, 32, 128]
    const __half* __restrict__ ctx_k,     // [max_slots, RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [max_slots, RING_CAP, 8, 128]
    float* __restrict__ partial,          // [B_slots * K, n_q_heads, split_k, 130]
    int past_len_arg, int B,              // K_per_slot
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    const int32_t* __restrict__ d_group_past_len = nullptr,
    const int32_t* __restrict__ d_group_slots = nullptr,
    size_t slot_kv_stride = 0)
{
    const int b   = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int g   = int(blockIdx.z) / split_k;
    const int ks  = int(blockIdx.z) - g * split_k;
    if (b >= B || kvh >= n_kv_heads || ks >= split_k) return;

    const int slot_id = d_group_slots ? d_group_slots[g] : 0;
    const __half* slot_k = ctx_k + size_t(slot_id) * slot_kv_stride;
    const __half* slot_v = ctx_v + size_t(slot_id) * slot_kv_stride;
    const float* q_grp = q + size_t(g * B) * size_t(n_q_heads) * 128;
    float* partial_grp = partial + size_t(g * B) * size_t(n_q_heads) * size_t(split_k) * 130;

    const int warp = threadIdx.x >> 5; // 0..3 -> 4 Q heads per KV head
    const int lane = threadIdx.x & 31;
    const int qh   = kvh * 4 + warp;

    const int past_len = d_group_past_len ? d_group_past_len[g] : past_len_arg;
    const int q_pos    = past_len + b;
    const int k_start  = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int k_end    = past_len + B;
    const int total_k  = (k_end > k_start) ? (k_end - k_start) : 0;
    const int k_per    = (total_k + split_k - 1) / split_k;
    const int ks_start = k_start + ks * k_per;
    const int ks_end   = min(k_end, ks_start + k_per);

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q_grp + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    __shared__ float4 s_k[32];
    __shared__ float4 s_v[32];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = ks_start; kp < ks_end; ++kp) {
        if (warp == 0) {
            const int slot = kp % ring_cap;
            const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
            const uint2 ku = reinterpret_cast<const uint2*>(slot_k + kv_off)[lane];
            const uint2 vu = reinterpret_cast<const uint2*>(slot_v + kv_off)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            s_k[lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            s_v[lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();

        const float4 k4 = s_k[lane];
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float new_max = fmaxf(m_max, score);
        const float alpha   = __expf(m_max - new_max);
        const float p       = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = s_v[lane];
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
        __syncthreads();
    }

    float* dst = partial_grp + ((size_t(b) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(ks)) * 130;
    mg_store_f4_a8(dst + 4 * lane, acc);
    if (lane == 0) {
        dst[128] = m_max;
        dst[129] = l_sum;
    }
}

__global__ __launch_bounds__(32)
void mg_df2_block_attn_combine_kernel(
    const float* __restrict__ partial, // [B, n_q_heads, split_k, 130]
    float* __restrict__ out,           // [B, n_q_heads, 128]
    int B, int n_q_heads, int split_k,
    int8_t* __restrict__ out_i8 = nullptr,
    float* __restrict__ out_scale = nullptr,
    float* __restrict__ out_sum = nullptr,
    bool out_i8_per128 = false)
{
    const int b  = int(blockIdx.x);
    const int qh = int(blockIdx.y);
    if (b >= B || qh >= n_q_heads) return;
    const int lane = threadIdx.x & 31;
    const float* base = partial + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) * 130;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < split_k; ++ks) {
        const float* p = base + size_t(ks) * 130;
        const float mk = p[128];
        const float lk = p[129];
        if (lk <= 0.0f) continue;
        const float4 vk = mg_load_f4_a8(p + 4 * lane);
        const float new_max = fmaxf(m_max, mk);
        const float a = __expf(m_max - new_max);
        const float b_w = __expf(mk - new_max);
        l_sum = l_sum * a + lk * b_w;
        acc.x = acc.x * a + vk.x * b_w;
        acc.y = acc.y * a + vk.y * b_w;
        acc.z = acc.z * a + vk.z * b_w;
        acc.w = acc.w * a + vk.w * b_w;
        m_max = new_max;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    if (out != nullptr) {
        reinterpret_cast<float4*>(out + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * 128)[lane] = acc;
    }
    if (out_i8 != nullptr && out_scale != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
        if (out_i8_per128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(acc.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(acc.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(acc.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(acc.w * inv)));
        const uint32_t packed = (uint32_t(uint8_t(int8_t(q0)))) |
                                (uint32_t(uint8_t(int8_t(q1))) << 8) |
                                (uint32_t(uint8_t(int8_t(q2))) << 16) |
                                (uint32_t(uint8_t(int8_t(q3))) << 24);
        reinterpret_cast<uint32_t*>(out_i8 + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * 128)[lane] = packed;
        int qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        if ((lane & 7) == 0) {
            const size_t gidx = size_t(b) * size_t(n_q_heads * 4) + size_t(qh * 4 + (lane >> 3));
            out_scale[gidx] = sc;
            if (out_sum != nullptr) out_sum[gidx] = float(qsum) * sc;
        }
    }
}

__global__ __launch_bounds__(256)
void mg_df2_argmax_rows_kernel(
    const float* __restrict__ logits, // [M, V]
    int M, int V,
    int32_t* __restrict__ out)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* row = logits + size_t(m) * size_t(V);
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out[m] = s_idx[0];
}

// Load 8 values (j*32 + lane, j=0..7) from a 256-dim selector embedding row stored in BF16 (type 30)
// or Q4_K (type 12, 144 bytes per 256-element row).
__device__ __forceinline__ void df2_load_sel256_row8(
    const void* __restrict__ table,
    uint32_t table_type,
    int32_t tok_id,
    int lane,
    float (&out)[8])
{
    if (table_type == 30u) {
        const uint16_t* row = static_cast<const uint16_t*>(table) + size_t(tok_id) * 256ULL;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = __uint_as_float(static_cast<uint32_t>(row[j * 32 + lane]) << 16);
        }
        return;
    }
    // Q4_K (type == 12): 144 bytes = [fp16 d, fp16 dmin, uint8_t scales[12], uint8_t qs[128]]
    const uint8_t* blk = static_cast<const uint8_t*>(table) + size_t(tok_id) * 144ULL;
    const __half* dh = reinterpret_cast<const __half*>(blk);
    const float d    = __half2float(dh[0]);
    const float dmin = __half2float(dh[1]);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint8_t s_val, m_val;
        if (g < 4) {
            s_val = sc[g] & 63u;
            m_val = sc[g + 4] & 63u;
        } else {
            s_val = (sc[g + 4] & 0x0Fu) | ((sc[g - 4] >> 6) << 4);
            m_val = (sc[g + 4] >> 4)    | ((sc[g] >> 6) << 4);
        }
        const uint8_t qbyte = qs[(g >> 1) * 32 + lane];
        const int q = (g & 1) ? int(qbyte >> 4) : int(qbyte & 0x0Fu);
        out[g] = d * float(s_val) * float(q) - dmin * float(m_val);
    }
}

// Exact top-16 (token_id, raw_logit) shortlist per draft prediction row (sorted descending).
// When `d_d2t != nullptr`, maps shortlisted draft indices back to target vocabulary IDs.
template <typename T>
__global__ __launch_bounds__(256)
void mg_df2_shortlist16_kernel(
    const T* __restrict__ logits,
    int n_rows, int vocab, int row_stride,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores,
    const int32_t* __restrict__ d_d2t = nullptr)
{
    const int r = int(blockIdx.x);
    if (r >= n_rows) return;
    const int tid = int(threadIdx.x);
    const T* row = logits + size_t(r) * size_t(row_stride);

    __shared__ float   s_rank_v[256];
    __shared__ int32_t s_rank_i[256];
    __shared__ float   s_cand_v[512];
    __shared__ int32_t s_cand_i[512];
    __shared__ int32_t s_cand_n;
    __shared__ float   s_floor;

    float best_v = -1e30f;
    int32_t best_i = 0;
    if constexpr (sizeof(T) == 4) {
        const int v4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int j = tid; j < v4; j += 256) {
            const float4 q = row4[j];
            const int base = j << 2;
            if (q.x > best_v) { best_v = q.x; best_i = base; }
            if (q.y > best_v) { best_v = q.y; best_i = base + 1; }
            if (q.z > best_v) { best_v = q.z; best_i = base + 2; }
            if (q.w > best_v) { best_v = q.w; best_i = base + 3; }
        }
        for (int j = (v4 << 2) + tid; j < vocab; j += 256) {
            const float v = static_cast<float>(row[j]);
            if (v > best_v) { best_v = v; best_i = j; }
        }
    } else {
        for (int j = tid; j < vocab; j += 256) {
            const float v = __half2float(row[j]);
            if (v > best_v) { best_v = v; best_i = j; }
        }
    }
    s_rank_v[tid] = best_v;
    s_rank_i[tid] = best_i;
    __syncthreads();

    if (tid == 0) {
        float floor_v = -1e30f;
        for (int k = 0; k < 16; ++k) {
            int bp = 0;
            float bv = -1e30f;
            int32_t bi = 0;
            for (int i = 0; i < 256; ++i) {
                const float cv = s_rank_v[i];
                const int32_t ci = s_rank_i[i];
                if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; bp = i; }
            }
            floor_v = bv;
            s_rank_v[bp] = -1e30f;
        }
        s_floor = floor_v;
        s_cand_n = 0;
    }
    __syncthreads();

    const float thr = s_floor;
    if constexpr (sizeof(T) == 4) {
        const int v4 = vocab >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int j = tid; j < v4; j += 256) {
            const float4 q = row4[j];
            const int base = j << 2;
            if (q.x >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = q.x; s_cand_i[p] = base; } }
            if (q.y >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = q.y; s_cand_i[p] = base + 1; } }
            if (q.z >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = q.z; s_cand_i[p] = base + 2; } }
            if (q.w >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = q.w; s_cand_i[p] = base + 3; } }
        }
        for (int j = (v4 << 2) + tid; j < vocab; j += 256) {
            const float v = static_cast<float>(row[j]);
            if (v >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = v; s_cand_i[p] = j; } }
        }
    } else {
        for (int j = tid; j < vocab; j += 256) {
            const float v = __half2float(row[j]);
            if (v >= thr) { const int p = atomicAdd(&s_cand_n, 1); if (p < 512) { s_cand_v[p] = v; s_cand_i[p] = j; } }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int total = min(s_cand_n, 512);
        int32_t prev_id = -1;
        float bound = 1e30f;
        for (int k = 0; k < 16; ++k) {
            float bv = -1e30f;
            int32_t bi = 0;
            for (int i = 0; i < total; ++i) {
                const float v = s_cand_v[i];
                const int32_t idx = s_cand_i[i];
                if ((v < bound || (v == bound && idx > prev_id)) &&
                    (v > bv || (v == bv && idx < bi))) {
                    bv = v;
                    bi = idx;
                }
            }
            prev_id = bi;
            bound = bv;
            out_ids[r * 16 + k] = (d_d2t != nullptr) ? d_d2t[bi] : bi;
            out_scores[r * 16 + k] = bv;
        }
    }
}

__global__ __launch_bounds__(64)
void mg_df2_map_ids_kernel(
    int32_t* __restrict__ ids,
    int count,
    const int32_t* __restrict__ d_d2t)
{
    const int i = int(threadIdx.x);
    if (i < count) {
        const int32_t idx = ids[i];
        if (idx >= 0) ids[i] = d_d2t[idx];
    }
}

static bool is_gpt2_pure_ascii_token(const std::string& tok) {
    if (tok.empty()) return false;
    size_t i = 0;
    const size_t n = tok.size();
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(tok[i]);
        uint32_t cp = 0;
        if (c < 0x80u) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((uint32_t(c & 0x1Fu) << 6) | uint32_t(uint8_t(tok[i + 1]) & 0x3Fu));
            i += 2;
        } else {
            return false;
        }
        // GPT-2 byte-to-unicode maps ASCII bytes 0x00..0x7F exclusively to [33..126] U [256..289].
        if (!((cp >= 33u && cp <= 126u) || (cp >= 256u && cp <= 289u))) {
            return false;
        }
    }
    return true;
}

// Conditioned sequential bigram selector across each slot's draft positions (grid=B_slots, block=(32,16)).
// Picks conditioned greedy chain into `d_argmax` and (when B_slots==1 & d_top2!=nullptr) conditioned
// top-1 / top-2 alternatives for rows 0..4 into `d_top2`.
__global__ __launch_bounds__(512)
void mg_df2_selector_choose_kernel(
    const int32_t* __restrict__ d_anchors,  // [B_slots]
    const int32_t* __restrict__ d_ids,      // [B_slots * n_rows, 16]
    const float*   __restrict__ d_scores,   // [B_slots * n_rows, 16]
    const float*   __restrict__ d_feat,     // [B_slots * n_rows, 256]
    const void*    __restrict__ d_pred, uint32_t pred_type,
    const void*    __restrict__ d_succ, uint32_t succ_type,
    int n_rows_per_slot,
    int32_t* __restrict__ d_argmax,         // [B_slots * n_rows]
    int32_t* __restrict__ d_top2)           // [10] or nullptr
{
    const int g = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int cand = int(threadIdx.y);

    __shared__ int32_t s_prev;
    __shared__ float   s_vals[16];

    if (lane == 0 && cand == 0) {
        s_prev = d_anchors[g];
    }
    __syncthreads();

    for (int r = 0; r < n_rows_per_slot; ++r) {
        const int row = g * n_rows_per_slot + r;
        const int32_t prev_tok = s_prev;
        const int32_t cand_tok = d_ids[row * 16 + cand];

        float lv[8], rv[8];
        df2_load_sel256_row8(d_pred, pred_type, prev_tok, lane, lv);
        df2_load_sel256_row8(d_succ, succ_type, cand_tok, lane, rv);

        const float* fh = d_feat + size_t(row) * 256ULL;
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum = fmaf(lv[j] * rv[j], fh[j * 32 + lane], sum);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0) {
            s_vals[cand] = sum + d_scores[row * 16 + cand];
        }
        __syncthreads();

        if (lane == 0 && cand == 0) {
            int best1 = 0, best2 = 1;
            if (s_vals[1] > s_vals[0]) { best1 = 1; best2 = 0; }
            for (int k = 2; k < 16; ++k) {
                if (s_vals[k] > s_vals[best1]) {
                    best2 = best1;
                    best1 = k;
                } else if (s_vals[k] > s_vals[best2]) {
                    best2 = k;
                }
            }
            const int32_t tok1 = d_ids[row * 16 + best1];
            const int32_t tok2 = d_ids[row * 16 + best2];
            s_prev = tok1;
            d_argmax[row] = tok1;
            if (d_top2 != nullptr && g == 0 && r < 5) {
                d_top2[r * 2 + 0] = tok1;
                d_top2[r * 2 + 1] = tok2;
            }
        }
        __syncthreads();
    }
}

// Compute full conditioned bigram transition lattice [n_rows, 16, 16] (grid=n_rows, block=(32,16)).
// Row 0 uses p=0 (anchor token); rows r>=1 evaluate all 16 predecessors p=0..15 from row r-1.
__global__ __launch_bounds__(512)
void mg_df2_selector_links_kernel(
    const int32_t* __restrict__ d_anchor,   // [1]
    const int32_t* __restrict__ d_ids,      // [n_rows, 16]
    const float*   __restrict__ d_scores,   // [n_rows, 16]
    const float*   __restrict__ d_feat,     // [n_rows, 256]
    const void*    __restrict__ d_pred, uint32_t pred_type,
    const void*    __restrict__ d_succ, uint32_t succ_type,
    float* __restrict__ d_lattice)          // [n_rows, 16, 16]
{
    const int r = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int cand = int(threadIdx.y);

    const int32_t cand_tok = d_ids[r * 16 + cand];
    float rv[8];
    df2_load_sel256_row8(d_succ, succ_type, cand_tok, lane, rv);

    const float* fh = d_feat + size_t(r) * 256ULL;
    float mine[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mine[j] = rv[j] * fh[j * 32 + lane];
    }

    const float base_score = d_scores[r * 16 + cand];
    const int n_prev = (r > 0) ? 16 : 1;
    for (int p = 0; p < n_prev; ++p) {
        const int32_t prev_tok = (r > 0) ? d_ids[(r - 1) * 16 + p] : d_anchor[0];
        float lv[8];
        df2_load_sel256_row8(d_pred, pred_type, prev_tok, lane, lv);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum = fmaf(lv[j], mine[j], sum);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0) {
            d_lattice[(r * 16 + p) * 16 + cand] = sum + base_score;
        }
    }
}

} // namespace

MuseGlimmerDFlash2::~MuseGlimmerDFlash2() {
    release();
}

void MuseGlimmerDFlash2::release() {
    if (draft_graph_ != nullptr) {
        (void)cudaGraphExecDestroy(draft_graph_);
        draft_graph_ = nullptr;
    }
    if (lattice_graph_ != nullptr) {
        (void)cudaGraphExecDestroy(lattice_graph_);
        lattice_graph_ = nullptr;
    }
    if (dual_root_graph_ != nullptr) {
        (void)cudaGraphExecDestroy(dual_root_graph_);
        dual_root_graph_ = nullptr;
    }
    for (auto& kv : batched_graphs_) {
        if (kv.second != nullptr) {
            (void)cudaGraphExecDestroy(kv.second);
        }
    }
    batched_graphs_.clear();
    for (auto& kv : accept_graphs_) {
        if (kv.second != nullptr) {
            (void)cudaGraphExecDestroy(kv.second);
        }
    }
    accept_graphs_.clear();
    if (h_pinned_sel_ids_ != nullptr) {
        (void)cudaFreeHost(h_pinned_sel_ids_);
        h_pinned_sel_ids_ = nullptr;
    }
    if (h_pinned_sel_lattice_ != nullptr) {
        (void)cudaFreeHost(h_pinned_sel_lattice_);
        h_pinned_sel_lattice_ = nullptr;
    }
    if (h_pinned_step_args_ != nullptr) {
        (void)cudaFreeHost(h_pinned_step_args_);
        h_pinned_step_args_ = nullptr;
    }
    if (h_pinned_draft_out_ != nullptr) {
        (void)cudaFreeHost(h_pinned_draft_out_);
        h_pinned_draft_out_ = nullptr;
    }
    arena_.release();
    layers_.clear();
    slot_ctx_pos_.clear();
    slot_ckpts_.clear();
    target_ = nullptr;
    initialized_ = false;
    has_selector_ = false;
    w_sel_hidden_ = {};
    w_sel_predecessor_ = {};
    w_sel_successor_ = {};
    w_frspec_lm_ = {};
    d_frspec_d2t_ = nullptr;
    frspec_vocab_ = 0;
    frspec_static_n_ = 0;
    frspec_dyn_cap_ = 0;
    frspec_static_mask_.clear();
    frspec_orig_tail_.clear();
    frspec_dyn_ids_.clear();
    max_slots_ = 1;
    slot_kv_stride_ = 0;
}

MuseGlimmerDFlash2::QuantWeight MuseGlimmerDFlash2::upload_tensor(const std::string& name, int rows, int cols) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerDFlash2: missing tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    void* dst = arena_.alloc(ti.nbytes, "df2_w", 256);
    HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), ti.nbytes, cudaMemcpyHostToDevice, target_->stream()));
    return QuantWeight{dst, ti.type, rows, cols};
}

float* MuseGlimmerDFlash2::upload_f32(const std::string& name, size_t expected_elems) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerDFlash2: missing F32 tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    float* dst = arena_.alloc_typed<float>(expected_elems, "df2_f32", 256);
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), expected_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, target_->stream()));
    } else {
        std::vector<float> tmp(expected_elems);
        ggml_q::dequant_row_cpu(ti.type, gguf_.raw_ptr(name), tmp.data(), int(expected_elems));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void MuseGlimmerDFlash2::init(const std::string& gguf_path, MuseGlimmerEngine& target_engine) {
    release();
    target_ = &target_engine;
    HF_CUDA_CHECK(cudaSetDevice(target_->device_id()));

    gguf_.open(gguf_path);
    num_layers_  = int(gguf_.get_int("dflash.block_count", 5));
    block_size_  = int(gguf_.get_int("dflash.block_size", 16));
    if (const char* b_env = std::getenv("NEFON_DF2_BLOCK")) {
        const int b_ov = std::atoi(b_env);
        if (b_ov >= 2 && b_ov <= block_size_) block_size_ = b_ov;
    }
    hidden_size_ = int(gguf_.get_int("dflash.embedding_length", 6656));
    ff_size_     = int(gguf_.get_int("dflash.feed_forward_length", 19968));
    n_q_heads_   = int(gguf_.get_int("dflash.attention.head_count", 32));
    n_kv_heads_  = int(gguf_.get_int("dflash.attention.head_count_kv", 8));
    head_dim_    = int(gguf_.get_int("dflash.attention.key_length", 128));
    conv_group_  = int(gguf_.get_int("dflash.conv_group_size", 16));
    swa_window_  = int(gguf_.get_int("dflash.attention.sliding_window", 2048));
    ring_cap_    = swa_window_ + 256;
    rope_theta_  = float(gguf_.get_float("dflash.rope.freq_base", 500000.0));
    rms_eps_     = float(gguf_.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-5));
    mask_id_     = gguf_.get_int("tokenizer.ggml.mask_token_id", 201818);

    max_slots_ = (std::getenv("NEFON_NO_MULTI_SLOT_DF2") != nullptr)
                     ? 1
                     : std::clamp(target_->max_batch_slots(), 1, 8);
    if (const char* ds = std::getenv("NEFON_DF2_MAX_SLOTS"); ds && ds[0] != '\0') {
        max_slots_ = std::clamp(std::atoi(ds), 1, std::min(16, std::max(1, target_->max_batch_slots())));
    }

    const int H = hidden_size_;
    const int FF = ff_size_;
    const int B = block_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int DYN = 4 * (H / conv_group_);
    const int V = target_->config().vocab_size;

    bool want_selector =
        (std::getenv("NEFON_DF2_NO_SELECTOR") == nullptr) &&
        gguf_.has_tensor("selector_hidden.weight") &&
        gguf_.has_tensor("selector_predecessor.weight") &&
        gguf_.has_tensor("selector_successor.weight");
    size_t selector_bytes = 0;
    if (want_selector) {
        const auto& th = gguf_.get_tensor("selector_hidden.weight");
        const auto& tp = gguf_.get_tensor("selector_predecessor.weight");
        const auto& ts = gguf_.get_tensor("selector_successor.weight");
        const bool ok_types =
            (tp.type == 30u || tp.type == 12u) &&
            (ts.type == 30u || ts.type == 12u) &&
            (tp.dims.size() >= 2 && tp.dims[0] == 256 && int(tp.dims[1]) == V) &&
            (ts.dims.size() >= 2 && ts.dims[0] == 256 && int(ts.dims[1]) == V) &&
            (th.dims.size() >= 2 && int(th.dims[0]) == H && th.dims[1] == 256);
        if (ok_types) {
            selector_bytes = th.nbytes + tp.nbytes + ts.nbytes + 4096;
        } else {
            want_selector = false;
        }
    }

    size_t weight_bytes = 0;
    for (const auto& kv : gguf_.tensors()) {
        if (kv.first.rfind("selector_", 0) == 0) continue;
        weight_bytes += std::max<size_t>(kv.second.nbytes, 4096) + 512;
    }

    slot_kv_stride_ = size_t(ring_cap_) * size_t(KVD);
    slot_ctx_pos_.assign(size_t(max_slots_), 0);
    slot_ckpts_.assign(size_t(max_slots_), {});

    const int max_tap_m = 2048;
    const size_t kv_bytes = 2ULL * size_t(num_layers_) * size_t(max_slots_) * slot_kv_stride_ * sizeof(__half);
    {
        int mp_count = 0;
        (void)cudaDeviceGetAttribute(&mp_count, cudaDevAttrMultiProcessorCount, target_->device_id());
#if defined(NEFON_HIP_ARCH_RDNA35)
        attn_split_k_ = 4;
#else
        attn_split_k_ = (mp_count > 0 && mp_count <= 24) ? 4 : 12;
#endif
    }
    // 10M BF16 elems (20 MiB) allows 1024-row kmaj T16 repacking of w_fc_ (K=33280 -> 19.2 MiB/stripe).
    w_bf16_elems_ = 10ULL << 20;
    const int max_act = std::max({5 * H, QD, FF});
    const size_t max_y_bf16_elems = std::max({
        size_t(max_tap_m) * size_t(H),
        size_t(B) * size_t(FF),
        size_t(B) * size_t(V),
    });
    const size_t attn_partial_bytes = size_t(B) * size_t(n_q_heads_) * size_t(attn_split_k_) * 130ULL * sizeof(float);
    const size_t scratch_bytes =
        (5ULL * size_t(max_tap_m) * size_t(H) + size_t(max_tap_m) * size_t(5 * H + H) +
         size_t(B) * size_t(6 * H + 2 * QD + 2 * KVD + 2 * FF + DYN) +
         size_t(max_tap_m) * size_t(2 * KVD) +
         size_t(B - 1) * size_t(V) + size_t(H)) * sizeof(float) +
        attn_partial_bytes +
        size_t(B * 2 + 128) * sizeof(int32_t) +
        (size_t(max_tap_m) * size_t(max_act) + max_y_bf16_elems + w_bf16_elems_) * sizeof(__nv_bfloat16) +
        (24ULL << 20);

    if (want_selector) {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            const size_t with_sel = ((weight_bytes + selector_bytes + kv_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
            // StaticGpuArena reserves 320 MiB driver headroom by default; require 352 MiB
            // so enabling selector_* can never cause StaticGpuArena::init() to truncate the arena.
            if (with_sel + (352ULL << 20) <= free_vram) {
                weight_bytes += selector_bytes;
                has_selector_ = true;
            } else {
                std::fprintf(stderr, "[MuseGlimmerDFlash2] Skipping selector_* (+%.1f MiB) due to low free VRAM (%.1f MiB)\n",
                             double(selector_bytes) / (1024.0 * 1024.0), double(free_vram) / (1024.0 * 1024.0));
            }
        } else {
            weight_bytes += selector_bytes;
            has_selector_ = true;
        }
    }
    // Optional FR-Spec draft lm_head (strictly lossless on target verification).
    // Modes: 0/off, q4k_32k, q4k_48k, q4k_64k, q4k_98k, q4k_131k,
    //        q3_32k..q3_full, q2_32k..q2_full.
    // Optional frequency-sorted d2t source (NEFON_DF2_FRSPEC_D2T or sidecar next to draft GGUF):
    //   - raw int32_t[] or "FRD2" + uint32_t count + int32_t[count] binary file
    //   - .gguf file containing "dflash.frspec_d2t" or "eagle3.d2t" int32 array metadata
    std::vector<int32_t> freq_d2t;
    std::string freq_d2t_src;
    auto try_load_freq_d2t = [&](const std::string& path) -> bool {
        if (path.empty()) return false;
        if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
            try {
                GgufLoader gf;
                gf.open(path);
                auto v = gf.read_i32_array("dflash.frspec_d2t");
                if (v.empty()) v = gf.read_i32_array("eagle3.d2t");
                if (!v.empty()) {
                    freq_d2t = std::move(v);
                    freq_d2t_src = path;
                    return true;
                }
            } catch (...) {
                return false;
            }
            return false;
        }
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        const long fsz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (fsz < 16) {
            std::fclose(fp);
            return false;
        }
        char magic[4] = {};
        if (std::fread(magic, 1, 4, fp) != 4) {
            std::fclose(fp);
            return false;
        }
        size_t count = 0;
        if (std::memcmp(magic, "FRD2", 4) == 0) {
            uint32_t n32 = 0;
            if (std::fread(&n32, sizeof(uint32_t), 1, fp) != 1 ||
                size_t(n32) * sizeof(int32_t) + 8ULL > size_t(fsz)) {
                std::fclose(fp);
                return false;
            }
            count = size_t(n32);
        } else {
            std::fseek(fp, 0, SEEK_SET);
            count = size_t(fsz) / sizeof(int32_t);
        }
        if (count == 0) {
            std::fclose(fp);
            return false;
        }
        freq_d2t.resize(count);
        const size_t nread = std::fread(freq_d2t.data(), sizeof(int32_t), count, fp);
        std::fclose(fp);
        if (nread != count) {
            freq_d2t.clear();
            return false;
        }
        freq_d2t_src = path;
        return true;
    };
    {
        auto embedded = gguf_.read_i32_array("dflash.frspec_d2t");
        if (embedded.empty()) embedded = gguf_.read_i32_array("eagle3.d2t");
        if (!embedded.empty()) {
            freq_d2t = std::move(embedded);
            freq_d2t_src = gguf_path;
        } else if (const char* d2t_env = std::getenv("NEFON_DF2_FRSPEC_D2T"); d2t_env && d2t_env[0] != '\0') {
            if (!try_load_freq_d2t(std::string(d2t_env))) {
                std::fprintf(stderr, "[MuseGlimmerDFlash2] Warning: failed to load NEFON_DF2_FRSPEC_D2T='%s'\n", d2t_env);
            }
        } else {
            const size_t slash = gguf_path.find_last_of("/\\");
            const std::string dir = (slash != std::string::npos) ? gguf_path.substr(0, slash + 1) : std::string();
            if (!try_load_freq_d2t(dir + "dflash_frspec_d2t.bin") &&
                !try_load_freq_d2t(dir + "eagle3-Muse-Glimmer-1.5-30B-Q4_K.gguf")) {
                auto builtin = ::nefon::muse_glimmer_default_frspec_d2t(V);
                if (!builtin.empty()) {
                    freq_d2t = std::move(builtin);
                    freq_d2t_src = "builtin";
                }
            }
        }
    }
    int want_frspec_v = 0;
    int want_frspec_fmt = 4; // 5=IQ_T32 native, 4=Q4K_U16 (zero extra quant loss), 3=Q3_U16, 2=Q2_U16
    const uint32_t out_type = target_->output_type();
    const bool out_is_q4k = (out_type == 12u);
    const bool out_is_iq  = !out_is_q4k && ggml_q::supports_iq_linear_q8_in(out_type);
    {
        const char* env = std::getenv("NEFON_DF2_FRSPEC");
        // Auto-enable lossless-on-target 48K FR-Spec when a corpus frequency-sorted d2t
        // table is present (embedded, sidecar, or builtin) unless explicitly disabled with NEFON_DF2_FRSPEC=0.
        std::string mode = (env != nullptr) ? std::string(env) : (!freq_d2t.empty() ? std::string("auto") : std::string("0"));
        if (mode == "0" || mode == "off" || mode == "none" || mode == "false") {
            want_frspec_v = 0;
        } else if (ggml_q::has_fused_moe_wmma() &&
                   !target_->is_exl3() &&
                   (out_is_q4k || out_is_iq) &&
                   target_->gguf().has_tensor("output.weight") &&
                   (H & 255) == 0 && (V & 15) == 0) {
            if (out_is_iq) {
                want_frspec_fmt = 5;
                if (mode == "q4k_32k" || mode == "q3_32k" || mode == "q2_32k" || mode == "32k") want_frspec_v = 32768;
                else if (mode == "q4k_48k" || mode == "q3_48k" || mode == "q2_48k" || mode == "48k") want_frspec_v = 49152;
                else if (mode == "q4k_64k" || mode == "q3_64k" || mode == "q2_64k" || mode == "64k") want_frspec_v = 65536;
                else if (mode == "q4k_98k" || mode == "q3_98k" || mode == "q2_98k" || mode == "98k") want_frspec_v = 98304;
                else if (mode == "q4k_131k" || mode == "q3_131k" || mode == "q2_131k" || mode == "131k") want_frspec_v = 131072;
                else if (mode == "1" || mode == "on" || mode == "auto") {
                    want_frspec_v = !freq_d2t.empty() ? 49152 : 131072;
                } else {
                    int parsed = std::atoi(mode.c_str());
                    if (parsed >= 16384) want_frspec_v = std::min(V, parsed & ~31);
                }
                if (want_frspec_v > V) want_frspec_v = V;
                want_frspec_v &= ~31;
                if (want_frspec_v >= V) want_frspec_v = 0; // already full IQ_T32 in target_
            } else {
                if (mode == "q4k_32k")       { want_frspec_v = 32768;  want_frspec_fmt = 4; }
                else if (mode == "q4k_48k")  { want_frspec_v = 49152;  want_frspec_fmt = 4; }
                else if (mode == "q4k_64k")  { want_frspec_v = 65536;  want_frspec_fmt = 4; }
                else if (mode == "q4k_98k")  { want_frspec_v = 98304;  want_frspec_fmt = 4; }
                else if (mode == "q4k_131k") { want_frspec_v = 131072; want_frspec_fmt = 4; }
                else if (mode == "1" || mode == "on" || mode == "auto") {
                    want_frspec_v = !freq_d2t.empty() ? 49152 : 131072;
                    want_frspec_fmt = 4;
                }
                else if (mode == "q3_32k")   { want_frspec_v = 32768;  want_frspec_fmt = 3; }
                else if (mode == "q2_32k")   { want_frspec_v = 32768;  want_frspec_fmt = 2; }
                else if (mode == "q3_48k")   { want_frspec_v = 49152;  want_frspec_fmt = 3; }
                else if (mode == "q2_48k")   { want_frspec_v = 49152;  want_frspec_fmt = 2; }
                else if (mode == "q3_64k")   { want_frspec_v = 65536;  want_frspec_fmt = 3; }
                else if (mode == "q2_64k")   { want_frspec_v = 65536;  want_frspec_fmt = 2; }
                else if (mode == "q3_98k")   { want_frspec_v = 98304;  want_frspec_fmt = 3; }
                else if (mode == "q2_98k")   { want_frspec_v = 98304;  want_frspec_fmt = 2; }
                else if (mode == "q3_131k")  { want_frspec_v = 131072; want_frspec_fmt = 3; }
                else if (mode == "q2_131k")  { want_frspec_v = 131072; want_frspec_fmt = 2; }
                else if (mode == "q3_full")  { want_frspec_v = V;      want_frspec_fmt = 3; }
                else if (mode == "q2_full")  { want_frspec_v = V;      want_frspec_fmt = 2; }
                else {
                    int parsed = std::atoi(mode.c_str());
                    if (parsed >= 16384) { want_frspec_v = std::min(V, parsed & ~15); want_frspec_fmt = 4; }
                }
                if (want_frspec_v > V) want_frspec_v = V;
                want_frspec_v &= ~15;
                if (want_frspec_fmt == 4 && want_frspec_v >= V) want_frspec_v = 0; // already full Q4K_U16 in target_
            }
        }
    }
    const bool frspec_q4k_unif = (want_frspec_fmt == 4) && target_->output_is_q4k_uniform();
    size_t frspec_bytes = 0;
    if (want_frspec_v > 0) {
        const size_t tile_b = (want_frspec_fmt == 2) ? ggml_q::kQ2U16TileBytes
                            : (want_frspec_fmt == 3) ? ggml_q::kQ3U16TileBytes
                            : (frspec_q4k_unif ? 2176ULL : 2304ULL);
        const size_t lm_b = (want_frspec_fmt == 5)
            ? (size_t(want_frspec_v) * ggml_q::row_bytes(out_type, H))
            : (size_t(want_frspec_v >> 4) * size_t(H >> 8) * tile_b);
        const size_t d2t_b = (want_frspec_v < V) ? (size_t(want_frspec_v) * sizeof(int32_t)) : 0ULL;
        const size_t cand_b = lm_b + d2t_b + 4096ULL;
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            const size_t with_fr = ((weight_bytes + cand_b + kv_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
            if (with_fr + (512ULL << 20) <= free_vram) {
                frspec_bytes = cand_b;
                weight_bytes += frspec_bytes;
            } else {
                std::fprintf(stderr, "[MuseGlimmerDFlash2] Skipping FR-Spec draft lm_head (+%.1f MiB) due to low free VRAM (%.1f MiB)\n",
                             double(cand_b) / (1024.0 * 1024.0), double(free_vram) / (1024.0 * 1024.0));
                want_frspec_v = 0;
            }
        } else {
            frspec_bytes = cand_b;
            weight_bytes += frspec_bytes;
        }
    }

    const size_t arena_bytes = ((weight_bytes + kv_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
    std::fprintf(stderr, "[MuseGlimmerDFlash2] Initializing '%s': %d layers, block=%d, slots=%d, selector=%s, arena=%.2f GiB\n",
                 gguf_path.c_str(), num_layers_, block_size_, max_slots_,
                 has_selector_ ? "on" : "off",
                 double(arena_bytes) / (1024.0 * 1024.0 * 1024.0));

    arena_.init(target_->device_id(), arena_bytes);

    w_fc_       = upload_tensor("fc.weight", H, 5 * H);
    w_enc_norm_ = upload_f32("enc.output_norm.weight", size_t(H));
    w_out_norm_ = upload_f32("output_norm.weight", size_t(H));
    if (has_selector_) {
        w_sel_hidden_      = upload_tensor("selector_hidden.weight", selector_dim_, H);
        w_sel_predecessor_ = upload_tensor("selector_predecessor.weight", V, selector_dim_);
        w_sel_successor_   = upload_tensor("selector_successor.weight", V, selector_dim_);
    }

    layers_.resize(size_t(num_layers_));
    for (int l = 0; l < num_layers_; ++l) {
        auto& lw = layers_[size_t(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm      = upload_f32(p + "attn_norm.weight", size_t(H));
        lw.ffn_norm       = upload_f32(p + "ffn_norm.weight", size_t(H));
        lw.q_norm         = upload_f32(p + "attn_q_norm.weight", size_t(head_dim_));
        lw.k_norm         = upload_f32(p + "attn_k_norm.weight", size_t(head_dim_));
        lw.attn_conv_base = upload_f32(p + "attn_conv_base", size_t(4) * size_t(H));
        lw.ffn_conv_base  = upload_f32(p + "ffn_conv_base", size_t(4) * size_t(H));

        lw.attn_conv_proj = upload_tensor(p + "attn_conv_proj.weight", DYN, H);
        lw.ffn_conv_proj  = upload_tensor(p + "ffn_conv_proj.weight", DYN, H);
        lw.wq             = upload_tensor(p + "attn_q.weight", QD, H);
        lw.wk             = upload_tensor(p + "attn_k.weight", KVD, H);
        lw.wv             = upload_tensor(p + "attn_v.weight", KVD, H);
        lw.wo             = upload_tensor(p + "attn_output.weight", H, QD);
        lw.ffn_gate       = upload_tensor(p + "ffn_gate.weight", FF, H);
        lw.ffn_up         = upload_tensor(p + "ffn_up.weight", FF, H);
        lw.ffn_down       = upload_tensor(p + "ffn_down.weight", H, FF);

        lw.k_cache = arena_.alloc_typed<__half>(size_t(max_slots_) * slot_kv_stride_, "df2_k", 256);
        lw.v_cache = arena_.alloc_typed<__half>(size_t(max_slots_) * slot_kv_stride_, "df2_v", 256);
    }

    d_taps_buf_      = arena_.alloc_typed<float>(size_t(5) * size_t(max_tap_m) * size_t(H), "df2_taps", 256);
    d_taps_cat_      = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(5 * H), "df2_tcat", 256);
    d_ctx_x_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(H), "df2_ctxx", 256);
    d_mask_embd_     = arena_.alloc_typed<float>(size_t(H), "df2_mask", 256);
    d_step_args_     = arena_.alloc_typed<int32_t>(96, "df2_sargs", 256);
    d_tok_           = d_step_args_ + 0;
    d_batch_pos_     = d_step_args_ + 16;
    d_batch_slots_   = d_step_args_ + 32;
    d_group_slots_   = d_step_args_ + 48;
    d_group_past_len_= d_step_args_ + 64;
    d_tap_rows_      = d_step_args_ + 80;
    d_x_         = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_x", 256);
    d_x_norm_    = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_xn", 256);
    d_dyn_       = arena_.alloc_typed<float>(size_t(B) * size_t(DYN), "df2_dyn", 256);
    d_conv_      = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_conv", 256);
    d_q_         = arena_.alloc_typed<float>(size_t(B) * size_t(QD), "df2_q", 256);
    d_k_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "df2_k", 256);
    d_v_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "df2_v", 256);
    d_attn_out_  = arena_.alloc_typed<float>(size_t(B) * size_t(QD), "df2_ao", 256);
    d_attn_partial_ = arena_.alloc_typed<float>(size_t(B) * size_t(n_q_heads_) * size_t(attn_split_k_) * 130ULL, "df2_apart", 256);
    d_res_       = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_res", 256);
    d_ffn_gate_  = arena_.alloc_typed<float>(size_t(B) * size_t(FF), "df2_fg", 256);
    d_ffn_up_    = arena_.alloc_typed<float>(size_t(B) * size_t(FF), "df2_fu", 256);
    d_logits_    = arena_.alloc_typed<float>(size_t(B - 1) * size_t(target_->logits_stride()), "df2_log", 256);
    d_argmax_    = arena_.alloc_typed<int32_t>(size_t(B), "df2_arg", 256);
    d_top2_      = arena_.alloc_typed<int32_t>(10, "df2_top2", 256);
    d_sel_feat_    = arena_.alloc_typed<float>(size_t(B) * size_t(selector_dim_), "df2_sfeat", 256);
    d_sel_ids_     = arena_.alloc_typed<int32_t>(size_t(B - 1) * 16ULL, "df2_sids", 256);
    d_sel_scores_  = arena_.alloc_typed<float>(size_t(B - 1) * 16ULL, "df2_ssc", 256);
    d_sel_lattice_ = arena_.alloc_typed<float>(size_t(B - 1) * 256ULL, "df2_slat", 256);
    if (has_selector_) {
        (void)cudaMallocHost(&h_pinned_sel_ids_, size_t(B - 1) * 16ULL * sizeof(int32_t));
        (void)cudaMallocHost(&h_pinned_sel_lattice_, size_t(B - 1) * 256ULL * sizeof(float));
    }
    (void)cudaMallocHost(&h_pinned_step_args_, 96ULL * sizeof(int32_t));
    (void)cudaMallocHost(&h_pinned_draft_out_, 64ULL * sizeof(int32_t));

    d_x_bf16_    = arena_.alloc_typed<__nv_bfloat16>(size_t(max_tap_m) * size_t(max_act), "df2_xbf16", 256);
    d_y_bf16_    = arena_.alloc_typed<__nv_bfloat16>(max_y_bf16_elems, "df2_ybf16", 256);
    d_w_bf16_    = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "df2_wbf16", 256);

    const int max_q8_act = std::max({5 * H, QD, FF});
    const int max_q8_blk = (max_q8_act + 31) / 32;
    const int ff_q8_blk  = (FF + 31) / 32;
    const int q8_m       = std::max(B, 32);
    d_x_i8_      = arena_.alloc_typed<int8_t>(size_t(q8_m) * size_t(max_q8_act), "df2_xi8", 256);
    d_y_i8_      = arena_.alloc_typed<int8_t>(size_t(B) * size_t(FF), "df2_yi8", 256);
    d_x_scale_   = arena_.alloc_typed<float>(size_t(q8_m) * size_t(max_q8_blk), "df2_xsc", 256);
    d_x_sum_     = arena_.alloc_typed<float>(size_t(q8_m) * size_t(max_q8_blk), "df2_xsu", 256);
    d_y_scale_   = arena_.alloc_typed<float>(size_t(B) * size_t(ff_q8_blk), "df2_ysc", 256);
    d_y_sum_     = arena_.alloc_typed<float>(size_t(B) * size_t(ff_q8_blk), "df2_ysu", 256);

    // Precompute mask token embedding (weightless RMSNorm per MuseGlimmerTextNormedEmbedding)
    const int32_t m32 = static_cast<int32_t>(mask_id_);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_, &m32, sizeof(int32_t), cudaMemcpyHostToDevice, target_->stream()));
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(target_->embed_ptr(), d_tok_, d_mask_embd_, 1, target_->config().vocab_size, H, target_->stream(), target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_tok_, d_mask_embd_, 1, H, target_->stream());
    }
    launch_mg_rmsnorm(d_mask_embd_, nullptr, d_mask_embd_, 1, H, rms_eps_, target_->stream());

    if (ggml_q::has_fused_moe_wmma() && std::getenv("NEFON_NO_Q4K_T16") == nullptr) {
        const bool check_uniform = (std::getenv("NEFON_NO_Q4K_UNIFORM") == nullptr);
        int q4k_t16_cnt = 0, q4k_uniform_cnt = 0;
        auto try_repack = [&](QuantWeight& w, bool kmaj) {
            if (w.ptr == nullptr || w.type != 12u || (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
            bool is_unif = false;
            if (check_uniform && ggml_q::launch_ggml_q4k_check_uniform(w.ptr, w.rows, w.cols, d_argmax_, target_->stream())) {
                int32_t h_flag = 0;
                HF_CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, target_->stream()));
                HF_CUDA_CHECK(cudaStreamSynchronize(target_->stream()));
                is_unif = (h_flag != 0);
            }
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            const size_t tile_bytes = is_unif ? 2176ULL : 2304ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (kmaj) {
                if (chunk_rows < 1024 && w.rows > chunk_rows) return;
                chunk_rows = std::min(1024, chunk_rows & ~1023);
                if (chunk_rows == 0) chunk_rows = w.rows;
            }
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * tile_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                if (!ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), kmaj, is_unif)) return;
            }
            w.is_q4k_t16 = true;
            w.is_q4k_t16_kmaj = kmaj;
            w.is_q4k_uniform = is_unif;
            ++q4k_t16_cnt;
            if (is_unif) ++q4k_uniform_cnt;
        };
        const bool use_kmaj = (std::getenv("NEFON_NO_Q4K_KMAJ") == nullptr);
        const char* df2_q2_env = std::getenv("NEFON_DF2_Q2_U16");
        const char* tgt_q2_env = std::getenv("NEFON_Q2_U16");
        bool df2_q2_ffn = false;
        if (std::getenv("NEFON_NO_DF2_Q2_U16") == nullptr) {
            // Only quantize the small 5-layer drafter FFN to 2-bit Q2_U16 when explicitly
            // requested via NEFON_DF2_Q2_U16; when the target uses NEFON_Q2_U16, default
            // DFlash-2 FFN to 3-bit Q3_U16 to preserve acceptance length (+5..10 t/s net).
            if (df2_q2_env && df2_q2_env[0] != '\0' && std::string(df2_q2_env) != "0" && std::string(df2_q2_env) != "off") {
                df2_q2_ffn = true;
            }
        }
        const char* df2_q3_env = std::getenv("NEFON_DF2_Q3_U16");
        bool df2_q3_ffn = false;
        if (!df2_q2_ffn && std::getenv("NEFON_NO_DF2_Q3_U16") == nullptr) {
            // Default DFlash-2 FFN to 3-bit Q3_U16 on WMMA GPUs (strictly lossless on target
            // verification, saves ~0.5-0.6 ms/step draft latency and ~250 MiB VRAM).
            if (df2_q3_env && df2_q3_env[0] != '\0') {
                df2_q3_ffn = (std::string(df2_q3_env) != "0" && std::string(df2_q3_env) != "off");
            } else {
                df2_q3_ffn = true;
            }
        }
        int df2_q3_cnt = 0, df2_q3_attn_cnt = 0, df2_q2_cnt = 0;
        const char* df2_q3_attn_env = std::getenv("NEFON_DF2_Q3_ATTN");
        const bool df2_q3_attn = df2_q3_ffn && use_kmaj &&
                                 (df2_q3_attn_env != nullptr && df2_q3_attn_env[0] != '\0' &&
                                  std::strcmp(df2_q3_attn_env, "0") != 0 && std::strcmp(df2_q3_attn_env, "off") != 0);
        auto try_repack_q2 = [&](QuantWeight& w) -> bool {
            if (!df2_q2_ffn || !use_kmaj || w.ptr == nullptr || w.type != 12u ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return false;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (chunk_rows < 1024 && w.rows > chunk_rows) return false;
            chunk_rows = std::min(1024, chunk_rows & ~1023);
            if (chunk_rows == 0) chunk_rows = w.rows;
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * ggml_q::kQ2U16TileBytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                if (!ggml_q::launch_ggml_q4k_to_q2_u16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), nullptr)) return false;
            }
            w.is_q2_u16 = true;
            ++df2_q2_cnt;
            return true;
        };
        auto try_repack_q3 = [&](QuantWeight& w, bool is_attn = false) -> bool {
            if (!(is_attn ? df2_q3_attn : df2_q3_ffn) || !use_kmaj || w.ptr == nullptr ||
                (w.type != 12u && w.type != 14u) ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return false;
            const bool is_q6k = (w.type == 14u);
            const size_t rb = size_t(w.cols >> 8) * (is_q6k ? 210ULL : 144ULL);
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (chunk_rows < 1024 && w.rows > chunk_rows) return false;
            chunk_rows = std::min(1024, chunk_rows & ~1023);
            if (chunk_rows == 0) chunk_rows = w.rows;
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* src_p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                uint8_t* dst_p = static_cast<uint8_t*>(w.ptr) + size_t(r0 >> 4) * size_t(w.cols >> 8) * ggml_q::kQ3U16TileBytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                const bool ok = is_q6k
                    ? ggml_q::launch_ggml_q6k_to_q3_u16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), nullptr)
                    : ggml_q::launch_ggml_q4k_to_q3_u16(d_w_bf16_, dst_p, nr, w.cols, target_->stream(), nullptr);
                if (!ok) return false;
            }
            w.is_q3_u16 = true;
            w.type = 12u;
            if (is_attn) ++df2_q3_attn_cnt;
            else ++df2_q3_cnt;
            return true;
        };
        if (!try_repack_q3(w_fc_, true)) try_repack(w_fc_, use_kmaj);
        if (has_selector_) {
            try_repack(w_sel_hidden_, use_kmaj);
        }
        for (auto& lw : layers_) {
            try_repack(lw.attn_conv_proj, use_kmaj);
            try_repack(lw.ffn_conv_proj, use_kmaj);
            if (!try_repack_q3(lw.wq, true)) try_repack(lw.wq, use_kmaj);
            if (!try_repack_q3(lw.wk, true)) try_repack(lw.wk, use_kmaj);
            if (!try_repack_q3(lw.wv, true)) try_repack(lw.wv, use_kmaj);
            if (!try_repack_q3(lw.wo, true)) try_repack(lw.wo, use_kmaj);
            if (!try_repack_q2(lw.ffn_gate) && !try_repack_q3(lw.ffn_gate)) try_repack(lw.ffn_gate, use_kmaj);
            if (!try_repack_q2(lw.ffn_up)   && !try_repack_q3(lw.ffn_up))   try_repack(lw.ffn_up, use_kmaj);
            if (!try_repack_q2(lw.ffn_down) && !try_repack_q3(lw.ffn_down)) try_repack(lw.ffn_down, use_kmaj);
        }
        if (q4k_t16_cnt > 0 || df2_q3_cnt > 0 || df2_q3_attn_cnt > 0 || df2_q2_cnt > 0) {
            std::fprintf(stderr, "[MuseGlimmerDFlash2] Repacked %d Q4_K tensors to T16/U16 (kmaj=%d, u16=%d/%d, x128=%d), %d FFN + %d fc/attn to Q3_U16, %d FFN to Q2_U16\n",
                         q4k_t16_cnt, use_kmaj ? 1 : 0, q4k_uniform_cnt, q4k_t16_cnt,
                         (std::getenv("NEFON_NO_X128") == nullptr) ? 1 : 0, df2_q3_cnt, df2_q3_attn_cnt, df2_q2_cnt);
        }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (std::getenv("NEFON_DF2_NO_I8_CONV") == nullptr) {
            int i8_conv_cnt = 0;
            auto try_repack_bf16_i8 = [&](QuantWeight& w) {
                if (w.ptr == nullptr || w.type != 30u || (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
                const size_t bf16_bytes = size_t(w.rows) * size_t(w.cols) * sizeof(__nv_bfloat16);
                const size_t i8_bytes   = size_t(w.rows) * size_t(w.cols);
                if (bf16_bytes < i8_bytes + size_t(w.rows) * sizeof(float) + 256ULL) return;
                const int chunk_rows = std::max(16, int(w_bf16_elems_ / size_t(w.cols)) & ~15);
                if (chunk_rows < 16) return;
                uint8_t* dst_base = static_cast<uint8_t*>(w.ptr);
                const size_t scale_off = (i8_bytes + 255ULL) & ~255ULL;
                float* d_scales = reinterpret_cast<float*>(dst_base + scale_off);
                // Safe in-place: output bytes [0..r0*K) strictly lag input BF16 bytes [r0*2K..(r0+nr)*2K)
                for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                    const int nr = std::min(chunk_rows, w.rows - r0);
                    const __nv_bfloat16* src_p = static_cast<const __nv_bfloat16*>(w.ptr) + size_t(r0) * size_t(w.cols);
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, src_p, size_t(nr) * size_t(w.cols) * sizeof(__nv_bfloat16),
                                                  cudaMemcpyDeviceToDevice, target_->stream()));
                    mg_df2_bf16_to_i8_t16_kernel<<<nr, 256, 0, target_->stream()>>>(
                        d_w_bf16_, reinterpret_cast<int8_t*>(dst_base), d_scales, r0, nr, w.cols);
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                }
                w.is_i8_t16 = true;
                w.i8_row_scale = d_scales;
                ++i8_conv_cnt;
            };
            for (auto& lw : layers_) {
                try_repack_bf16_i8(lw.attn_conv_proj);
                try_repack_bf16_i8(lw.ffn_conv_proj);
            }
            if (i8_conv_cnt > 0) {
                std::fprintf(stderr, "[MuseGlimmerDFlash2] Quantized %d BF16 conv_proj tensors to INT8-T16\n", i8_conv_cnt);
            }
        }
#endif
    }

    if (want_frspec_v > 0) {
        const size_t tile_b = (want_frspec_fmt == 2) ? ggml_q::kQ2U16TileBytes
                            : (want_frspec_fmt == 3) ? ggml_q::kQ3U16TileBytes
                            : (frspec_q4k_unif ? 2176ULL : 2304ULL);
        const size_t lm_b = (want_frspec_fmt == 5)
            ? (size_t(want_frspec_v) * ggml_q::row_bytes(out_type, H))
            : (size_t(want_frspec_v >> 4) * size_t(H >> 8) * tile_b);
        void* lm_dst = arena_.alloc(lm_b, "df2_frlm", 256);
        std::vector<int32_t> h_d2t;
        int freq_used = 0;
        if (want_frspec_v < V) {
            h_d2t.reserve(size_t(want_frspec_v));
            std::vector<uint8_t> seen(size_t(V), 0);
            auto push_id = [&](int32_t id) -> bool {
                if (id >= 0 && id < V && !seen[size_t(id)] && int(h_d2t.size()) < want_frspec_v) {
                    seen[size_t(id)] = 1;
                    h_d2t.push_back(id);
                    return true;
                }
                return false;
            };
            // Bucket 0: core active special/control tokens [200000..200064) so BOS/EOT/EOM
            // are always kept without evicting 2K real tokens from a 32K freq_d2t table.
            const int spec_start = std::max(0, V - 2048);
            const int spec_core_end = std::min(V, spec_start + 64);
            for (int id = spec_start; id < spec_core_end; ++id) (void)push_id(id);
            // Bucket 0.5 (when available): corpus frequency-sorted d2t entries.
            for (int32_t id : freq_d2t) {
                if (push_id(id)) ++freq_used;
                if (int(h_d2t.size()) >= want_frspec_v) break;
            }
            // Bucket 0.75: remaining special tokens [spec_core_end..V) when space remains.
            for (int id = spec_core_end; id < V && int(h_d2t.size()) < want_frspec_v; ++id) (void)push_id(id);
            // Bucket 1: base bytes + top multilingual/punctuation [0..16384)
            const int low_end = std::min(16384, spec_start);
            for (int id = 0; id < low_end && int(h_d2t.size()) < want_frspec_v; ++id) (void)push_id(id);
            // Bucket 2: pure-ASCII GPT-2 BPE tokens in [low_end..spec_start)
            if (int(h_d2t.size()) < want_frspec_v) {
                const auto toks = target_->gguf().read_string_array("tokenizer.ggml.tokens");
                if (int(toks.size()) >= spec_start) {
                    for (int id = low_end; id < spec_start && int(h_d2t.size()) < want_frspec_v; ++id) {
                        if (is_gpt2_pure_ascii_token(toks[size_t(id)])) (void)push_id(id);
                    }
                }
            }
            // Bucket 3: fill any remainder sequentially
            for (int id = low_end; id < spec_start && int(h_d2t.size()) < want_frspec_v; ++id) {
                (void)push_id(id);
            }
            d_frspec_d2t_ = arena_.alloc_typed<int32_t>(size_t(want_frspec_v), "df2_d2t", 256);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_frspec_d2t_, h_d2t.data(), size_t(want_frspec_v) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, target_->stream()));
        }
        const uint8_t* raw_out = static_cast<const uint8_t*>(target_->gguf().raw_ptr("output.weight"));
        const size_t rb = (want_frspec_fmt == 5) ? ggml_q::row_bytes(out_type, H) : (size_t(H >> 8) * 144ULL);
        constexpr int kChunkRows = 1024;
        std::vector<uint8_t> h_chunk(size_t(kChunkRows) * rb);
        std::vector<uint8_t> h_t32((want_frspec_fmt == 5) ? (size_t(kChunkRows) * rb) : 0ULL);
        bool ok = true;
        for (int r0 = 0; r0 < want_frspec_v && ok; r0 += kChunkRows) {
            const int nr = std::min(kChunkRows, want_frspec_v - r0);
            if (!h_d2t.empty()) {
                for (int i = 0; i < nr; ++i) {
                    std::memcpy(h_chunk.data() + size_t(i) * rb,
                                raw_out + size_t(h_d2t[size_t(r0 + i)]) * rb, rb);
                }
            }
            if (want_frspec_fmt == 5) {
                const uint8_t* src_rows = !h_d2t.empty() ? h_chunk.data() : (raw_out + size_t(r0) * rb);
                ggml_q::repack_iq_to_t32_cpu(out_type, src_rows, h_t32.data(), nr, H);
                uint8_t* dst_p = static_cast<uint8_t*>(lm_dst) + size_t(r0) * rb;
                HF_CUDA_CHECK(cudaMemcpy(dst_p, h_t32.data(), size_t(nr) * rb, cudaMemcpyHostToDevice));
            } else {
                if (!h_d2t.empty()) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, h_chunk.data(), size_t(nr) * rb,
                                                  cudaMemcpyHostToDevice, target_->stream()));
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, raw_out + size_t(r0) * rb, size_t(nr) * rb,
                                                  cudaMemcpyHostToDevice, target_->stream()));
                }
                uint8_t* dst_p = static_cast<uint8_t*>(lm_dst) + size_t(r0 >> 4) * size_t(H >> 8) * tile_b;
                if (want_frspec_fmt == 2) {
                    ok = ggml_q::launch_ggml_q4k_to_q2_u16(d_w_bf16_, dst_p, nr, H, target_->stream(), nullptr);
                } else if (want_frspec_fmt == 3) {
                    ok = ggml_q::launch_ggml_q4k_to_q3_u16(d_w_bf16_, dst_p, nr, H, target_->stream(), nullptr);
                } else {
                    ok = ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, dst_p, nr, H, target_->stream(), /*kmaj=*/true, frspec_q4k_unif);
                }
            }
        }
        if (ok) {
            w_frspec_lm_.ptr = lm_dst;
            w_frspec_lm_.type = (want_frspec_fmt == 5) ? out_type : 12u;
            w_frspec_lm_.rows = want_frspec_v;
            w_frspec_lm_.cols = H;
            w_frspec_lm_.is_q2_u16 = (want_frspec_fmt == 2);
            w_frspec_lm_.is_q3_u16 = (want_frspec_fmt == 3);
            w_frspec_lm_.is_q4k_t16 = (want_frspec_fmt == 4);
            w_frspec_lm_.is_q4k_t16_kmaj = (want_frspec_fmt == 4);
            w_frspec_lm_.is_q4k_uniform = frspec_q4k_unif;
            w_frspec_lm_.is_iq_t32 = (want_frspec_fmt == 5);
            frspec_vocab_ = want_frspec_v;
            frspec_fmt_ = want_frspec_fmt;
            frspec_q4k_unif_ = frspec_q4k_unif;
            if (!h_d2t.empty() && d_frspec_d2t_ != nullptr &&
                want_frspec_v >= 32768 && (want_frspec_v & 1023) == 0 &&
                std::getenv("NEFON_DF2_NO_SESSION_FRSPEC") == nullptr) {
                frspec_dyn_cap_ = 4096;
                frspec_static_n_ = want_frspec_v - frspec_dyn_cap_;
                frspec_static_mask_.assign(size_t(V), 0u);
                for (int i = 0; i < frspec_static_n_; ++i) {
                    const int32_t id = h_d2t[size_t(i)];
                    if (id >= 0 && id < V) frspec_static_mask_[size_t(id)] = 1u;
                }
                frspec_orig_tail_.assign(h_d2t.begin() + frspec_static_n_, h_d2t.end());
                frspec_dyn_ids_ = frspec_orig_tail_;
            }
            std::fprintf(stderr, "[MuseGlimmerDFlash2] Built FR-Spec draft lm_head: %s V=%d/%d (%.1f MiB, d2t=%s:%d, dyn_hot=%d)\n",
                         (want_frspec_fmt == 5) ? "IQ_T32" : (want_frspec_fmt == 2) ? "Q2_U16" : (want_frspec_fmt == 3) ? "Q3_U16" : (frspec_q4k_unif ? "Q4K_U16" : "Q4K_T16"),
                         frspec_vocab_, V, double(lm_b) / (1024.0 * 1024.0),
                         (freq_used > 0) ? "freq" : "ascii", freq_used, frspec_dyn_cap_);
        } else {
            d_frspec_d2t_ = nullptr;
            frspec_vocab_ = 0;
        }
    }

    arena_.freeze();
    HF_CUDA_CHECK(cudaStreamSynchronize(target_->stream()));
    initialized_ = true;
    reset();
}

void MuseGlimmerDFlash2::update_session_hot_tokens(const int64_t* ids, size_t n) {
    if (!initialized_ || target_ == nullptr || frspec_dyn_cap_ <= 0 ||
        w_frspec_lm_.ptr == nullptr || d_frspec_d2t_ == nullptr ||
        ids == nullptr || n == 0 || !target_->gguf().has_tensor("output.weight") ||
        (frspec_fmt_ != 5 && target_->output_type() != 12u) ||
        (frspec_fmt_ == 5 && !w_frspec_lm_.is_iq_t32)) {
        return;
    }
    const int V = target_->config().vocab_size;
    const int H = hidden_size_;
    if (int(frspec_static_mask_.size()) != V) return;

    std::unordered_map<int32_t, uint32_t> counts;
    counts.reserve(4096);
    auto scan_range = [&](size_t s, size_t e) {
        for (size_t i = s; i < e; ++i) {
            const int64_t t = ids[i];
            if (t >= 0 && t < V && frspec_static_mask_[size_t(t)] == 0u) {
                ++counts[static_cast<int32_t>(t)];
            }
        }
    };
    if (n <= 262144ULL) {
        scan_range(0, n);
    } else {
        scan_range(0, 32768ULL);
        scan_range(n - 229376ULL, n);
    }
    if (counts.empty()) return;

    std::vector<std::pair<uint32_t, int32_t>> ranked;
    ranked.reserve(counts.size());
    for (const auto& kv : counts) {
        ranked.emplace_back(kv.second, kv.first);
    }
    const size_t take = std::min<size_t>(ranked.size(), size_t(frspec_dyn_cap_));
    if (take < ranked.size()) {
        std::nth_element(ranked.begin(), ranked.begin() + ptrdiff_t(take), ranked.end(),
                         [](const auto& a, const auto& b) {
                             return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                         });
        ranked.resize(take);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });

    std::vector<int32_t> new_dyn;
    new_dyn.reserve(size_t(frspec_dyn_cap_));
    std::vector<uint8_t> picked(size_t(V), 0u);
    for (const auto& p : ranked) {
        new_dyn.push_back(p.second);
        picked[size_t(p.second)] = 1u;
    }
    for (int32_t orig_id : frspec_orig_tail_) {
        if (int(new_dyn.size()) >= frspec_dyn_cap_) break;
        if (orig_id >= 0 && orig_id < V && !picked[size_t(orig_id)]) {
            new_dyn.push_back(orig_id);
            picked[size_t(orig_id)] = 1u;
        }
    }
    if (int(new_dyn.size()) != frspec_dyn_cap_) return;

    // Skip GPU repack if < 16 dynamic tokens differ from the already-resident tail.
    int diff_cnt = 0;
    for (int32_t id : frspec_dyn_ids_) {
        if (id >= 0 && id < V && !picked[size_t(id)]) ++diff_cnt;
    }
    if (diff_cnt < 16) return;

    const uint8_t* raw_out = static_cast<const uint8_t*>(target_->gguf().raw_ptr("output.weight"));
    const uint32_t out_type = target_->output_type();
    const size_t rb = (frspec_fmt_ == 5) ? ggml_q::row_bytes(out_type, H) : (size_t(H >> 8) * 144ULL);
    const size_t tile_b = (frspec_fmt_ == 2) ? ggml_q::kQ2U16TileBytes
                        : (frspec_fmt_ == 3) ? ggml_q::kQ3U16TileBytes
                        : (frspec_q4k_unif_ ? 2176ULL : 2304ULL);
    constexpr int kChunkRows = 1024;
    std::vector<uint8_t> h_chunk(size_t(kChunkRows) * rb);
    std::vector<uint8_t> h_t32((frspec_fmt_ == 5) ? (size_t(kChunkRows) * rb) : 0ULL);
    cudaStream_t stream = target_->stream();
    bool ok = true;
    for (int r0 = 0; r0 < frspec_dyn_cap_ && ok; r0 += kChunkRows) {
        const int nr = std::min(kChunkRows, frspec_dyn_cap_ - r0);
        for (int i = 0; i < nr; ++i) {
            std::memcpy(h_chunk.data() + size_t(i) * rb,
                        raw_out + size_t(new_dyn[size_t(r0 + i)]) * rb, rb);
        }
        const int dst_row = frspec_static_n_ + r0;
        if (frspec_fmt_ == 5) {
            ggml_q::repack_iq_to_t32_cpu(out_type, h_chunk.data(), h_t32.data(), nr, H);
            uint8_t* dst_p = static_cast<uint8_t*>(w_frspec_lm_.ptr) + size_t(dst_row) * rb;
            HF_CUDA_CHECK(cudaMemcpy(dst_p, h_t32.data(), size_t(nr) * rb, cudaMemcpyHostToDevice));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, h_chunk.data(), size_t(nr) * rb,
                                          cudaMemcpyHostToDevice, stream));
            uint8_t* dst_p = static_cast<uint8_t*>(w_frspec_lm_.ptr) + size_t(dst_row >> 4) * size_t(H >> 8) * tile_b;
            if (frspec_fmt_ == 2) {
                ok = ggml_q::launch_ggml_q4k_to_q2_u16(d_w_bf16_, dst_p, nr, H, stream, nullptr);
            } else if (frspec_fmt_ == 3) {
                ok = ggml_q::launch_ggml_q4k_to_q3_u16(d_w_bf16_, dst_p, nr, H, stream, nullptr);
            } else {
                ok = ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, dst_p, nr, H, stream, /*kmaj=*/true, frspec_q4k_unif_);
            }
        }
    }
    if (ok) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_frspec_d2t_ + frspec_static_n_, new_dyn.data(),
                                      size_t(frspec_dyn_cap_) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
        frspec_dyn_ids_ = std::move(new_dyn);
    }
}

void MuseGlimmerDFlash2::reset() {
    for (int s = 0; s < max_slots_; ++s) {
        reset_slot(s);
    }
}

void MuseGlimmerDFlash2::reset_slot(int slot) {
    if (slot < 0 || slot >= max_slots_) return;
    slot_ctx_pos_[size_t(slot)] = 0;
    slot_ckpts_[size_t(slot)].clear();
    if (!initialized_ || target_ == nullptr) return;
    cudaStream_t stream = target_->stream();
    const size_t bytes = slot_kv_stride_ * sizeof(__half);
    const size_t elem_off = size_t(slot) * slot_kv_stride_;
    for (int l = 0; l < num_layers_; ++l) {
        HF_CUDA_CHECK(cudaMemsetAsync(layers_[size_t(l)].k_cache + elem_off, 0, bytes, stream));
        HF_CUDA_CHECK(cudaMemsetAsync(layers_[size_t(l)].v_cache + elem_off, 0, bytes, stream));
    }
}

void MuseGlimmerDFlash2::save_checkpoint_slot(int slot, int pos) {
    if (!initialized_ || pos <= 0 || slot < 0 || slot >= max_slots_) return;
    cudaStream_t stream = target_->stream();
    const size_t per_layer_bytes = slot_kv_stride_ * sizeof(__half);
    const size_t elem_off = size_t(slot) * slot_kv_stride_;
    const size_t total_bytes = size_t(num_layers_) * 2ULL * per_layer_bytes;

    auto& ckpts = slot_ckpts_[size_t(slot)];
    Df2Checkpoint* dst = nullptr;
    const bool back_aligned = (!ckpts.empty() && (ckpts.back().pos & 127) == 0);
    const bool pos_aligned  = ((pos & 127) == 0);
    if (!ckpts.empty() && (ckpts.back().pos == pos ||
                           (std::abs(ckpts.back().pos - pos) <= 32 && !(back_aligned && !pos_aligned)))) {
        dst = &ckpts.back();
    } else {
        if (static_cast<int>(ckpts.size()) >= kMaxDf2Checkpoints) {
            ckpts.erase(ckpts.begin());
        }
        ckpts.emplace_back();
        dst = &ckpts.back();
    }
    dst->pos = pos;
    dst->buf.resize(total_bytes);
    size_t off = 0;
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        HF_CUDA_CHECK(cudaMemcpyAsync(dst->buf.data() + off, lw.k_cache + elem_off, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst->buf.data() + off, lw.v_cache + elem_off, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool MuseGlimmerDFlash2::restore_checkpoint_slot(int slot, int pos) {
    if (!initialized_ || pos <= 0 || slot < 0 || slot >= max_slots_) return false;
    const int slack = std::max(32, ring_cap_ - swa_window_);
    if (slot_ctx_pos_[size_t(slot)] >= pos && (slot_ctx_pos_[size_t(slot)] - pos) <= slack) {
        slot_ctx_pos_[size_t(slot)] = pos;
        return true;
    }
    auto& ckpts = slot_ckpts_[size_t(slot)];
    const size_t elem_off = size_t(slot) * slot_kv_stride_;
    for (int ci = static_cast<int>(ckpts.size()) - 1; ci >= 0; --ci) {
        const auto& ck = ckpts[size_t(ci)];
        if (ck.pos > 0 && pos <= ck.pos && (ck.pos - pos) <= slack) {
            cudaStream_t stream = target_->stream();
            const size_t per_layer_bytes = slot_kv_stride_ * sizeof(__half);
            size_t off = 0;
            for (int l = 0; l < num_layers_; ++l) {
                const auto& lw = layers_[size_t(l)];
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_cache + elem_off, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_cache + elem_off, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
            }
            slot_ctx_pos_[size_t(slot)] = pos;
            while (!ckpts.empty() && ckpts.back().pos > pos + slack) {
                ckpts.pop_back();
            }
            return true;
        }
    }
    return false;
}

bool MuseGlimmerDFlash2::copy_slot_kv(int dst_slot, int src_slot, int pos) {
    if (!initialized_ || target_ == nullptr || pos <= 0) return false;
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ || dst_slot == src_slot) {
        return false;
    }
    const int slack = std::max(32, ring_cap_ - swa_window_);
    cudaStream_t stream = target_->stream();
    const size_t per_layer_bytes = slot_kv_stride_ * sizeof(__half);
    const size_t dst_off = size_t(dst_slot) * slot_kv_stride_;
    const size_t src_off = size_t(src_slot) * slot_kv_stride_;

    if (slot_ctx_pos_[size_t(src_slot)] >= pos && (slot_ctx_pos_[size_t(src_slot)] - pos) <= slack) {
        for (int l = 0; l < num_layers_; ++l) {
            const auto& lw = layers_[size_t(l)];
            HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_cache + dst_off, lw.k_cache + src_off, per_layer_bytes, cudaMemcpyDeviceToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_cache + dst_off, lw.v_cache + src_off, per_layer_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        slot_ctx_pos_[size_t(dst_slot)] = pos;
        slot_ckpts_[size_t(dst_slot)].clear();
        return true;
    }
    const auto& src_ckpts = slot_ckpts_[size_t(src_slot)];
    for (int ci = static_cast<int>(src_ckpts.size()) - 1; ci >= 0; --ci) {
        const auto& ck = src_ckpts[size_t(ci)];
        if (ck.pos > 0 && pos <= ck.pos && (ck.pos - pos) <= slack) {
            size_t off = 0;
            for (int l = 0; l < num_layers_; ++l) {
                const auto& lw = layers_[size_t(l)];
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_cache + dst_off, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_cache + dst_off, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
            }
            slot_ctx_pos_[size_t(dst_slot)] = pos;
            slot_ckpts_[size_t(dst_slot)].clear();
            return true;
        }
    }
    return false;
}

bool MuseGlimmerDFlash2::export_kv_snapshot_slot(
    int slot,
    std::vector<uint8_t>& out_kv, int& out_pos,
    std::vector<uint8_t>& out_ckpt_kv, int& out_ckpt_pos) const
{
    out_kv.clear();
    out_pos = 0;
    out_ckpt_kv.clear();
    out_ckpt_pos = 0;
    if (!initialized_ || slot < 0 || slot >= max_slots_ || slot_ctx_pos_[size_t(slot)] <= 0 || target_ == nullptr) {
        return false;
    }
    cudaStream_t stream = target_->stream();
    const size_t per_layer_bytes = slot_kv_stride_ * sizeof(__half);
    const size_t elem_off = size_t(slot) * slot_kv_stride_;
    const size_t total_bytes = size_t(num_layers_) * 2ULL * per_layer_bytes;
    out_kv.resize(total_bytes);
    size_t off = 0;
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        HF_CUDA_CHECK(cudaMemcpyAsync(out_kv.data() + off, lw.k_cache + elem_off, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(out_kv.data() + off, lw.v_cache + elem_off, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    out_pos = slot_ctx_pos_[size_t(slot)];
    const int slack = std::max(32, ring_cap_ - swa_window_);
    const auto& ckpts = slot_ckpts_[size_t(slot)];
    if (!ckpts.empty() && ckpts.back().pos > 0 && (out_pos - ckpts.back().pos) > slack) {
        out_ckpt_pos = ckpts.back().pos;
        out_ckpt_kv = ckpts.back().buf;
    }
    return true;
}

bool MuseGlimmerDFlash2::import_kv_snapshot_slot(
    int slot,
    const std::vector<uint8_t>& kv, int pos,
    const std::vector<uint8_t>* ckpt_kv, int ckpt_pos)
{
    if (!initialized_ || pos <= 0 || slot < 0 || slot >= max_slots_ || target_ == nullptr) return false;
    const size_t per_layer_bytes = slot_kv_stride_ * sizeof(__half);
    const size_t elem_off = size_t(slot) * slot_kv_stride_;
    const size_t total_bytes = size_t(num_layers_) * 2ULL * per_layer_bytes;
    if (kv.size() != total_bytes) return false;
    cudaStream_t stream = target_->stream();
    size_t off = 0;
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_cache + elem_off, kv.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
        off += per_layer_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_cache + elem_off, kv.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
        off += per_layer_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_ctx_pos_[size_t(slot)] = pos;
    auto& ckpts = slot_ckpts_[size_t(slot)];
    ckpts.clear();
    if (ckpt_kv != nullptr && ckpt_pos > 0 && ckpt_kv->size() == total_bytes) {
        Df2Checkpoint ck;
        ck.pos = ckpt_pos;
        ck.buf = *ckpt_kv;
        ckpts.push_back(std::move(ck));
    }
    {
        Df2Checkpoint live_ck;
        live_ck.pos = pos;
        live_ck.buf = kv;
        ckpts.push_back(std::move(live_ck));
    }
    return true;
}

void MuseGlimmerDFlash2::accept_context_slot(
    int slot, int past_len, int M_acc, const float* d_taps, int taps_stride, int tap_row_offset)
{
    if (M_acc <= 0 || !initialized_ || slot < 0 || slot >= max_slots_) return;
    if (taps_stride < tap_row_offset + M_acc) taps_stride = tap_row_offset + M_acc;
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    const int H = hidden_size_;
    const int KVD = n_kv_heads_ * head_dim_;
    const size_t elem_off = size_t(slot) * slot_kv_stride_;

    auto run_accept_body = [&](const int32_t* d_past_ptr) {
        mg_df2_gather_taps_kernel<<<M_acc, 256, 0, stream>>>(d_taps, d_taps_cat_, M_acc, taps_stride, H, tap_row_offset);
        const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
        const int q8_max_m = (w_fc_.is_q4k_t16 || w_fc_.is_q3_u16) ? 32 : 16;
        const bool use_q8in = (M_acc >= 1 && M_acc <= q8_max_m && (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
        if (use_q8in && w_fc_.type == 12) {
            const bool fc_x128 = allow_x128 && (w_fc_.is_q3_u16 || (w_fc_.is_q4k_t16 && w_fc_.is_q4k_t16_kmaj && w_fc_.is_q4k_uniform));
            launch_mg_f32_to_i8(d_taps_cat_, d_x_i8_, d_x_scale_, d_x_sum_, M_acc, 5 * H, stream, fc_x128);
            if (w_fc_.is_q3_u16) {
                ggml_q::launch_ggml_q3_u16_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, M_acc, H, 5 * H, stream, fc_x128);
            } else if (w_fc_.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, M_acc, H, 5 * H, stream, w_fc_.is_q4k_t16_kmaj, w_fc_.is_q4k_uniform, fc_x128);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, M_acc, H, 5 * H, stream);
            }
        } else if (w_fc_.is_q3_u16) {
            ggml_q::launch_f32_to_bf16(d_taps_cat_, d_x_bf16_, size_t(M_acc) * size_t(5 * H), stream);
            ggml_q::launch_ggml_q3_u16_linear_bf16_in(w_fc_.ptr, d_x_bf16_, d_ctx_x_, M_acc, H, 5 * H,
                                                      d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        } else if (w_fc_.is_q4k_t16) {
            ggml_q::launch_f32_to_bf16(d_taps_cat_, d_x_bf16_, size_t(M_acc) * size_t(5 * H), stream);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w_fc_.ptr, d_x_bf16_, d_ctx_x_, M_acc, H, 5 * H,
                                                       d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream, w_fc_.is_q4k_t16_kmaj, w_fc_.is_q4k_uniform);
        } else {
            ggml_q::launch_ggml_linear(w_fc_.type, w_fc_.ptr, d_taps_cat_, d_ctx_x_, M_acc, H, 5 * H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        }
        bool any_q8_kv = false;
        bool all_q8_kv = (num_layers_ > 0);
        bool all_kv_x128 = allow_x128;
        for (int l = 0; l < num_layers_; ++l) {
            const auto& lw = layers_[size_t(l)];
            const bool wk_q8 = use_q8in && lw.wk.type == 12 && (M_acc <= 16 || lw.wk.is_q4k_t16 || lw.wk.is_q3_u16);
            const bool wv_q8 = use_q8in && lw.wv.type == 12 && (M_acc <= 16 || lw.wv.is_q4k_t16 || lw.wv.is_q3_u16);
            if (!wk_q8 || !wv_q8) all_q8_kv = false;
            if (wk_q8) {
                any_q8_kv = true;
                if (!lw.wk.is_q3_u16 && (!lw.wk.is_q4k_t16 || !lw.wk.is_q4k_t16_kmaj || !lw.wk.is_q4k_uniform)) all_kv_x128 = false;
            }
            if (wv_q8) {
                any_q8_kv = true;
                if (!lw.wv.is_q3_u16 && (!lw.wv.is_q4k_t16 || !lw.wv.is_q4k_t16_kmaj || !lw.wv.is_q4k_uniform)) all_kv_x128 = false;
            }
        }
        all_kv_x128 = all_kv_x128 && any_q8_kv;
        if (all_q8_kv) {
            launch_mg_rmsnorm_i8(d_ctx_x_, w_enc_norm_, d_x_i8_, d_x_scale_, d_x_sum_, M_acc, H, rms_eps_, stream, 1.0f, all_kv_x128);
        } else {
            launch_mg_rmsnorm(d_ctx_x_, w_enc_norm_, d_ctx_x_, M_acc, H, rms_eps_, stream);
            if (any_q8_kv) {
                launch_mg_f32_to_i8(d_ctx_x_, d_x_i8_, d_x_scale_, d_x_sum_, M_acc, H, stream, all_kv_x128);
            }
        }
        for (int l = 0; l < num_layers_; ++l) {
            const auto& lw = layers_[size_t(l)];
            const bool wk_q8 = use_q8in && lw.wk.type == 12 && (M_acc <= 16 || lw.wk.is_q4k_t16 || lw.wk.is_q3_u16);
            const bool wv_q8 = use_q8in && lw.wv.type == 12 && (M_acc <= 16 || lw.wv.is_q4k_t16 || lw.wv.is_q3_u16);
            bool kv_fused_done = false;
            if (wk_q8 && wv_q8) {
                const bool kv_q3 = lw.wk.is_q3_u16 && lw.wv.is_q3_u16;
                const bool kv_t16 = lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16 &&
                                    (lw.wk.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj);
                const bool kv_unif = lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
                if (kv_q3 && ggml_q::launch_ggml_q3_u16_quad_q8_in(
                                 lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                                 d_x_i8_, d_x_scale_, d_x_sum_,
                                 d_k_, d_v_, nullptr, nullptr,
                                 M_acc, KVD, KVD, 0, 0, H, stream, all_kv_x128)) {
                    kv_fused_done = true;
                } else if (kv_t16 && ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                                  lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                                  d_x_i8_, d_x_scale_, d_x_sum_,
                                  d_k_, d_v_, nullptr, nullptr,
                                  M_acc, KVD, KVD, 0, 0, H, stream, lw.wk.is_q4k_t16_kmaj, kv_unif, all_kv_x128)) {
                    kv_fused_done = true;
                } else if (!lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16 && !lw.wk.is_q3_u16 && !lw.wv.is_q3_u16) {
                    ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_k_, d_v_, M_acc, KVD, H, stream);
                    kv_fused_done = true;
                }
            }
            if (!kv_fused_done) {
                if (wk_q8) {
                    const bool ok = lw.wk.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, M_acc, KVD, H, stream, all_kv_x128)
                        : lw.wk.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, M_acc, KVD, H, stream, lw.wk.is_q4k_t16_kmaj, lw.wk.is_q4k_uniform, all_kv_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, M_acc, KVD, H, stream);
                    if (!ok) linear_f32(lw.wk, d_ctx_x_, d_k_, M_acc, KVD, H);
                } else {
                    linear_f32(lw.wk, d_ctx_x_, d_k_, M_acc, KVD, H);
                }
                if (wv_q8) {
                    const bool ok = lw.wv.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, M_acc, KVD, H, stream, all_kv_x128)
                        : lw.wv.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, M_acc, KVD, H, stream, lw.wv.is_q4k_t16_kmaj, lw.wv.is_q4k_uniform, all_kv_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, M_acc, KVD, H, stream);
                    if (!ok) linear_f32(lw.wv, d_ctx_x_, d_v_, M_acc, KVD, H);
                } else {
                    linear_f32(lw.wv, d_ctx_x_, d_v_, M_acc, KVD, H);
                }
            }
            launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, lw.k_cache + elem_off, lw.v_cache + elem_off,
                                         past_len, M_acc, n_kv_heads_, head_dim_, head_dim_,
                                         rope_theta_, rms_eps_, true, true, ring_cap_, stream, d_past_ptr);
        }
    };

    const bool use_accept_graph =
        (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr) &&
        (std::getenv("NEFON_DF2_NO_ACCEPT_GRAPH") == nullptr) &&
        (d_taps == d_taps_buf_) && (tap_row_offset == 0) &&
        (M_acc >= 1 && M_acc <= 16) && (taps_stride == 8 || taps_stride == 16 || taps_stride == 32);
    if (use_accept_graph) {
        const int32_t p32 = static_cast<int32_t>(past_len);
        int32_t* d_acc_past = d_step_args_ + 95;
        const int32_t* p_src = &p32;
        if (h_pinned_step_args_ != nullptr) {
            h_pinned_step_args_[95] = p32;
            p_src = h_pinned_step_args_ + 95;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_acc_past, p_src, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const uint64_t akey = (uint64_t(slot) << 16) | (uint64_t(taps_stride) << 8) | uint64_t(M_acc);
        auto it = accept_graphs_.find(akey);
        if (it == accept_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_accept_body(d_acc_past);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            it = accept_graphs_.emplace(akey, exec).first;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    } else {
        run_accept_body(nullptr);
    }
    slot_ctx_pos_[size_t(slot)] = past_len + M_acc;
}

void MuseGlimmerDFlash2::accept_context_batched(
    const int* h_slots,
    const int* h_pos,
    const int* h_tap_rows,
    int total_acc,
    const float* d_taps,
    int taps_stride)
{
    if (total_acc <= 0 || !initialized_) return;
    if (total_acc > 16) {
        // Fallback chunking if ever called with > 16 tokens
        for (int off = 0; off < total_acc; off += 16) {
            const int c = std::min(16, total_acc - off);
            accept_context_batched(h_slots + off, h_pos + off, h_tap_rows + off, c, d_taps, taps_stride);
        }
        return;
    }
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    const int H = hidden_size_;
    const int KVD = n_kv_heads_ * head_dim_;

    int32_t h_args[96] = {};
    for (int i = 0; i < total_acc; ++i) {
        h_args[16 + i] = static_cast<int32_t>(h_pos[i]);
        h_args[32 + i] = static_cast<int32_t>(h_slots[i]);
        h_args[80 + i] = static_cast<int32_t>(h_tap_rows[i]);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_step_args_, h_args, sizeof(h_args), cudaMemcpyHostToDevice, stream));

    mg_df2_gather_taps_indexed_kernel<<<total_acc, 256, 0, stream>>>(
        d_taps, d_taps_cat_, d_tap_rows_, total_acc, taps_stride, H);

    const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
    const bool use_q8in = (total_acc >= 1 && total_acc <= 16 && (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    if (use_q8in && w_fc_.type == 12) {
        const bool fc_x128 = allow_x128 && (w_fc_.is_q3_u16 || (w_fc_.is_q4k_t16 && w_fc_.is_q4k_t16_kmaj && w_fc_.is_q4k_uniform));
        launch_mg_f32_to_i8(d_taps_cat_, d_x_i8_, d_x_scale_, d_x_sum_, total_acc, 5 * H, stream, fc_x128);
        if (w_fc_.is_q3_u16) {
            ggml_q::launch_ggml_q3_u16_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, total_acc, H, 5 * H, stream, fc_x128);
        } else if (w_fc_.is_q4k_t16) {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, total_acc, H, 5 * H, stream, w_fc_.is_q4k_t16_kmaj, w_fc_.is_q4k_uniform, fc_x128);
        } else {
            ggml_q::launch_ggml_q4k_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, total_acc, H, 5 * H, stream);
        }
    } else if (w_fc_.is_q3_u16) {
        ggml_q::launch_f32_to_bf16(d_taps_cat_, d_x_bf16_, size_t(total_acc) * size_t(5 * H), stream);
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(w_fc_.ptr, d_x_bf16_, d_ctx_x_, total_acc, H, 5 * H,
                                                  d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    } else if (w_fc_.is_q4k_t16) {
        ggml_q::launch_f32_to_bf16(d_taps_cat_, d_x_bf16_, size_t(total_acc) * size_t(5 * H), stream);
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w_fc_.ptr, d_x_bf16_, d_ctx_x_, total_acc, H, 5 * H,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream, w_fc_.is_q4k_t16_kmaj, w_fc_.is_q4k_uniform);
    } else {
        ggml_q::launch_ggml_linear(w_fc_.type, w_fc_.ptr, d_taps_cat_, d_ctx_x_, total_acc, H, 5 * H,
                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    }
    launch_mg_rmsnorm(d_ctx_x_, w_enc_norm_, d_ctx_x_, total_acc, H, rms_eps_, stream);

    bool any_q8_kv = false;
    bool all_kv_x128 = allow_x128;
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        const bool wk_q8 = use_q8in && lw.wk.type == 12;
        const bool wv_q8 = use_q8in && lw.wv.type == 12;
        if (wk_q8) {
            any_q8_kv = true;
            if (!lw.wk.is_q3_u16 && (!lw.wk.is_q4k_t16 || !lw.wk.is_q4k_t16_kmaj || !lw.wk.is_q4k_uniform)) all_kv_x128 = false;
        }
        if (wv_q8) {
            any_q8_kv = true;
            if (!lw.wv.is_q3_u16 && (!lw.wv.is_q4k_t16 || !lw.wv.is_q4k_t16_kmaj || !lw.wv.is_q4k_uniform)) all_kv_x128 = false;
        }
    }
    all_kv_x128 = all_kv_x128 && any_q8_kv;
    if (any_q8_kv) {
        launch_mg_f32_to_i8(d_ctx_x_, d_x_i8_, d_x_scale_, d_x_sum_, total_acc, H, stream, all_kv_x128);
    }
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        const bool wk_q8 = use_q8in && lw.wk.type == 12;
        const bool wv_q8 = use_q8in && lw.wv.type == 12;
        bool kv_fused_done = false;
        if (wk_q8 && wv_q8) {
            const bool kv_q3 = lw.wk.is_q3_u16 && lw.wv.is_q3_u16;
            const bool kv_t16 = lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16 &&
                                (lw.wk.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj);
            const bool kv_unif = lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            if (kv_q3 && ggml_q::launch_ggml_q3_u16_quad_q8_in(
                             lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                             d_x_i8_, d_x_scale_, d_x_sum_,
                             d_k_, d_v_, nullptr, nullptr,
                             total_acc, KVD, KVD, 0, 0, H, stream, all_kv_x128)) {
                kv_fused_done = true;
            } else if (kv_t16 && ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                              lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                              d_x_i8_, d_x_scale_, d_x_sum_,
                              d_k_, d_v_, nullptr, nullptr,
                              total_acc, KVD, KVD, 0, 0, H, stream, lw.wk.is_q4k_t16_kmaj, kv_unif, all_kv_x128)) {
                kv_fused_done = true;
            } else if (!lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16 && !lw.wk.is_q3_u16 && !lw.wv.is_q3_u16) {
                ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                   d_k_, d_v_, total_acc, KVD, H, stream);
                kv_fused_done = true;
            }
        }
        if (!kv_fused_done) {
            if (wk_q8) {
                const bool ok = lw.wk.is_q3_u16
                    ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_acc, KVD, H, stream, all_kv_x128)
                    : lw.wk.is_q4k_t16
                    ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_acc, KVD, H, stream, lw.wk.is_q4k_t16_kmaj, lw.wk.is_q4k_uniform, all_kv_x128)
                    : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_acc, KVD, H, stream);
                if (!ok) linear_f32(lw.wk, d_ctx_x_, d_k_, total_acc, KVD, H);
            } else {
                linear_f32(lw.wk, d_ctx_x_, d_k_, total_acc, KVD, H);
            }
            if (wv_q8) {
                const bool ok = lw.wv.is_q3_u16
                    ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_acc, KVD, H, stream, all_kv_x128)
                    : lw.wv.is_q4k_t16
                    ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_acc, KVD, H, stream, lw.wv.is_q4k_t16_kmaj, lw.wv.is_q4k_uniform, all_kv_x128)
                    : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_acc, KVD, H, stream);
                if (!ok) linear_f32(lw.wv, d_ctx_x_, d_v_, total_acc, KVD, H);
            } else {
                linear_f32(lw.wv, d_ctx_x_, d_v_, total_acc, KVD, H);
            }
        }
        launch_mg_kv_norm_rope_store_batched(
            d_k_, d_v_, lw.k_norm, lw.k_cache, lw.v_cache,
            d_batch_pos_, d_batch_slots_, slot_kv_stride_,
            total_acc, n_kv_heads_, rope_theta_, rms_eps_, true, true, ring_cap_, stream);
    }
    for (int i = 0; i < total_acc; ++i) {
        const int s = h_slots[i];
        if (s >= 0 && s < max_slots_) {
            slot_ctx_pos_[size_t(s)] = h_pos[i] + 1;
        }
    }
}

void MuseGlimmerDFlash2::linear_f32(
    const QuantWeight& w, const float* d_x, float* d_y, int M, int N, int K)
{
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    if (w.is_q2_u16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q2_u16_linear_bf16_in(
            w.ptr, d_x_bf16_, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        return;
    }
    if (w.is_q3_u16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(
            w.ptr, d_x_bf16_, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        return;
    }
    if (w.is_q4k_t16) {
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(K), stream);
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(
            w.ptr, d_x_bf16_, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream,
            w.is_q4k_t16_kmaj, w.is_q4k_uniform);
        return;
    }
    ggml_q::launch_ggml_linear(
        w.type, w.ptr, d_x, d_y, M, N, K,
        d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
}

void MuseGlimmerDFlash2::linear_bf16_in(
    const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M, int N, int K,
    __nv_bfloat16* y_bf16_scratch)
{
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    __nv_bfloat16* y_scr = y_bf16_scratch ? y_bf16_scratch : d_y_bf16_;
    if (w.is_q2_u16) {
        ggml_q::launch_ggml_q2_u16_linear_bf16_in(
            w.ptr, d_x_bf16, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, y_scr, cublas, stream);
        return;
    }
    if (w.is_q3_u16) {
        ggml_q::launch_ggml_q3_u16_linear_bf16_in(
            w.ptr, d_x_bf16, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, y_scr, cublas, stream);
        return;
    }
    if (w.is_q4k_t16) {
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(
            w.ptr, d_x_bf16, d_y, M, N, K,
            d_w_bf16_, w_bf16_elems_, y_scr, cublas, stream,
            w.is_q4k_t16_kmaj, w.is_q4k_uniform);
        return;
    }
    ggml_q::launch_ggml_linear_bf16_in(
        w.type, w.ptr, d_x_bf16, d_y, M, N, K,
        d_w_bf16_, w_bf16_elems_, y_scr, cublas, stream);
}

void MuseGlimmerDFlash2::run_draft_layers(
    int B_slots, int K_per_slot, int total_B, int past_len_hint, bool use_graph, bool compute_top2, bool lattice_only, bool dual_root)
{
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    const int H = hidden_size_;
    const int FF = ff_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int DYN = 4 * (H / conv_group_);
    const int n_pred = B_slots * (K_per_slot - 1);

    const bool allow_x128 = (std::getenv("NEFON_NO_X128") == nullptr);
    const bool use_q8in = (total_B >= 4 && total_B <= 16 && (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    const int n_emb = dual_root ? 3 : B_slots;
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(target_->embed_ptr(), d_tok_, d_res_, n_emb, target_->config().vocab_size, H, stream, target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_tok_, d_res_, n_emb, H, stream);
    }
    launch_mg_rmsnorm(d_res_, nullptr, d_res_, n_emb, H, rms_eps_, stream);
    if (dual_root) {
        mg_df2_init_dual_root_x_kernel<<<16, 256, 0, stream>>>(d_res_, d_mask_embd_, d_x_, H);
    } else {
        mg_df2_init_batched_x_kernel<<<total_B, 256, 0, stream>>>(d_res_, d_mask_embd_, d_x_, total_B, K_per_slot, H);
    }

    const bool do_prof = (!use_graph && std::getenv("NEFON_DF2_PROFILE") != nullptr);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr, ev5 = nullptr, ev6 = nullptr, ev7 = nullptr;
    float p_conv = 0.0f, p_qkv = 0.0f, p_attn = 0.0f, p_wo = 0.0f, p_ffn = 0.0f, p_lm = 0.0f;
    if (do_prof) {
        (void)cudaEventCreate(&ev0); (void)cudaEventCreate(&ev1); (void)cudaEventCreate(&ev2); (void)cudaEventCreate(&ev3);
        (void)cudaEventCreate(&ev4); (void)cudaEventCreate(&ev5); (void)cudaEventCreate(&ev6); (void)cudaEventCreate(&ev7);
    }

    const bool fuse_conv_norm = (std::getenv("NEFON_DF2_NO_FUSED_CONV_NORM") == nullptr);
    const bool use_selector = has_selector_ && (n_pred >= 1) && (n_pred <= block_size_ - 1);
    const bool use_frspec = (use_q8in && n_pred >= 1 && n_pred <= 32 &&
                             w_frspec_lm_.ptr != nullptr && frspec_vocab_ > 0);
    bool pre_attn_norm_done = false;
    bool pre_out_norm_done = false;
    bool pre_out_norm_per128 = false;

    auto conv_proj_wants_f32_i8 = [&](const QuantWeight& cp, bool& want_per128) -> bool {
        if (use_q8in && cp.type == 12) {
            want_per128 = allow_x128 && cp.is_q4k_t16 && cp.is_q4k_t16_kmaj && cp.is_q4k_uniform;
            return true;
        }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        if (cp.is_i8_t16 && total_B <= 16 && (DYN & 15) == 0 && (H & 255) == 0) {
            want_per128 = false;
            return true;
        }
#endif
        want_per128 = false;
        return false;
    };

    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        if (do_prof) (void)cudaEventRecord(ev0, stream);

        if (use_q8in && lw.attn_conv_proj.type == 12) {
            const bool conv_x128 = allow_x128 && lw.attn_conv_proj.is_q4k_t16 && lw.attn_conv_proj.is_q4k_t16_kmaj && lw.attn_conv_proj.is_q4k_uniform;
            if (!pre_attn_norm_done) {
                mg_df2_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                    d_x_, lw.attn_norm, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, rms_eps_, conv_x128);
            }
            const bool conv_ok = lw.attn_conv_proj.is_q4k_t16
                ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.attn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                           d_dyn_, total_B, DYN, H, stream, lw.attn_conv_proj.is_q4k_t16_kmaj, lw.attn_conv_proj.is_q4k_uniform, conv_x128)
                : ggml_q::launch_ggml_q4k_linear_q8_in(lw.attn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_dyn_, total_B, DYN, H, stream);
            if (!conv_ok) {
                linear_f32(lw.attn_conv_proj, d_x_norm_, d_dyn_, total_B, DYN, H);
            }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        } else if (lw.attn_conv_proj.is_i8_t16 && total_B <= 16 && (DYN & 15) == 0 && (H & 255) == 0) {
            if (!pre_attn_norm_done) {
                mg_df2_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                    d_x_, lw.attn_norm, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, rms_eps_);
            }
            mg_df2_i8_t16_linear_m16_wmma_gfx11_kernel<<<DYN / 16, 256, 0, stream>>>(
                static_cast<const int8_t*>(lw.attn_conv_proj.ptr), lw.attn_conv_proj.i8_row_scale,
                d_x_i8_, d_x_scale_, d_dyn_, total_B, DYN, H);
        } else if (lw.attn_conv_proj.type == 30 && total_B <= 16 && (DYN & 15) == 0 && (H & 255) == 0 &&
                   std::getenv("NEFON_DF2_NO_WMMA_CONV") == nullptr) {
            mg_df2_rmsnorm_f32_bf16_kernel<<<total_B, 256, 0, stream>>>(
                d_x_, lw.attn_norm, d_x_norm_, d_x_bf16_, total_B, H, rms_eps_);
            mg_df2_bf16_linear_m16_wmma_gfx11_kernel<<<DYN / 16, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(lw.attn_conv_proj.ptr), d_x_bf16_, d_dyn_, total_B, DYN, H);
#elif !defined(__HIP_PLATFORM_AMD__)
        } else if (lw.attn_conv_proj.type == 30 && total_B <= 16 && (DYN & 15) == 0 && (H & 127) == 0 &&
                   std::getenv("NEFON_DF2_NO_WMMA_CONV") == nullptr) {
            mg_df2_rmsnorm_f32_bf16_kernel<<<total_B, 256, 0, stream>>>(
                d_x_, lw.attn_norm, d_x_norm_, d_x_bf16_, total_B, H, rms_eps_);
            ggml_q::launch_ggml_linear_bf16_in(lw.attn_conv_proj.type, lw.attn_conv_proj.ptr, d_x_bf16_, d_dyn_,
                                               total_B, DYN, H, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
#endif
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, total_B, H, rms_eps_, stream);
            linear_f32(lw.attn_conv_proj, d_x_norm_, d_dyn_, total_B, DYN, H);
        }
        pre_attn_norm_done = false;

        if (do_prof) (void)cudaEventRecord(ev1, stream);

        if (use_q8in && lw.wq.type == 12 && lw.wk.type == 12 && lw.wv.type == 12) {
            const bool qkv_q3 = lw.wq.is_q3_u16 && lw.wk.is_q3_u16 && lw.wv.is_q3_u16;
            const bool qkv_t16 = lw.wq.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16 &&
                                 (lw.wq.is_q4k_t16_kmaj == lw.wk.is_q4k_t16_kmaj) &&
                                 (lw.wq.is_q4k_t16_kmaj == lw.wv.is_q4k_t16_kmaj);
            const bool qkv_unif = lw.wq.is_q4k_uniform && lw.wk.is_q4k_uniform && lw.wv.is_q4k_uniform;
            const bool qkv_x128 = allow_x128 && (qkv_q3 || (qkv_t16 && qkv_unif && lw.wq.is_q4k_t16_kmaj));
            mg_df2_conv_pre_i8_kernel<<<total_B, 256, 0, stream>>>(
                d_x_norm_, d_dyn_, lw.attn_conv_base, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, conv_group_, K_per_slot, qkv_x128);
            const bool qkv_fused = qkv_q3
                ? ggml_q::launch_ggml_q3_u16_quad_q8_in(
                      lw.wq.ptr, lw.wk.ptr, lw.wv.ptr, nullptr,
                      d_x_i8_, d_x_scale_, d_x_sum_,
                      d_q_, d_k_, d_v_, nullptr,
                      total_B, QD, KVD, KVD, 0, H, stream, qkv_x128)
                : (qkv_t16 && ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                                  lw.wq.ptr, lw.wk.ptr, lw.wv.ptr, nullptr,
                                  d_x_i8_, d_x_scale_, d_x_sum_,
                                  d_q_, d_k_, d_v_, nullptr,
                                  total_B, QD, KVD, KVD, 0, H, stream, lw.wq.is_q4k_t16_kmaj, qkv_unif, qkv_x128));
            if (!qkv_fused) {
                if (lw.wq.is_q3_u16) {
                    ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream, qkv_x128);
                } else if (lw.wq.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream, lw.wq.is_q4k_t16_kmaj, lw.wq.is_q4k_uniform, qkv_x128);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream);
                }
                if (!lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16 && !lw.wk.is_q3_u16 && !lw.wv.is_q3_u16) {
                    ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_k_, d_v_, total_B, KVD, H, stream);
                } else {
                    if (lw.wk.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream, qkv_x128);
                    } else if (lw.wk.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream, lw.wk.is_q4k_t16_kmaj, lw.wk.is_q4k_uniform, qkv_x128);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream);
                    }
                    if (lw.wv.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream, qkv_x128);
                    } else if (lw.wv.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream, lw.wv.is_q4k_t16_kmaj, lw.wv.is_q4k_uniform, qkv_x128);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream);
                    }
                }
            }
        } else if (use_q8in && (lw.wq.type == 12 || lw.wk.type == 12 || lw.wv.type == 12)) {
            // Mixed Q4_K + non-Q4_K QKV (e.g. Q4_K_M where attn_v is Q6_K): keep fast Q3_U16 / Q4K_T16 Q8-in for Q4_K projections.
            const bool q_q8 = (lw.wq.type == 12);
            const bool k_q8 = (lw.wk.type == 12);
            const bool v_q8 = (lw.wv.type == 12);
            const bool qkv_x128 = allow_x128 &&
                (!q_q8 || lw.wq.is_q3_u16 || (lw.wq.is_q4k_t16 && lw.wq.is_q4k_t16_kmaj && lw.wq.is_q4k_uniform)) &&
                (!k_q8 || lw.wk.is_q3_u16 || (lw.wk.is_q4k_t16 && lw.wk.is_q4k_t16_kmaj && lw.wk.is_q4k_uniform)) &&
                (!v_q8 || lw.wv.is_q3_u16 || (lw.wv.is_q4k_t16 && lw.wv.is_q4k_t16_kmaj && lw.wv.is_q4k_uniform));
            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.attn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
            launch_mg_f32_to_i8(d_conv_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, stream, qkv_x128);
            bool qk_fused = false;
            if (q_q8 && k_q8 && lw.wq.is_q3_u16 && lw.wk.is_q3_u16) {
                qk_fused = ggml_q::launch_ggml_q3_u16_quad_q8_in(
                    lw.wq.ptr, lw.wk.ptr, nullptr, nullptr,
                    d_x_i8_, d_x_scale_, d_x_sum_,
                    d_q_, d_k_, nullptr, nullptr,
                    total_B, QD, KVD, 0, 0, H, stream, qkv_x128);
            } else if (q_q8 && k_q8 && lw.wq.is_q4k_t16 && lw.wk.is_q4k_t16 && (lw.wq.is_q4k_t16_kmaj == lw.wk.is_q4k_t16_kmaj)) {
                const bool qk_unif = lw.wq.is_q4k_uniform && lw.wk.is_q4k_uniform;
                qk_fused = ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                    lw.wq.ptr, lw.wk.ptr, nullptr, nullptr,
                    d_x_i8_, d_x_scale_, d_x_sum_,
                    d_q_, d_k_, nullptr, nullptr,
                    total_B, QD, KVD, 0, 0, H, stream, lw.wq.is_q4k_t16_kmaj, qk_unif, qkv_x128);
            }
            if (!qk_fused) {
                if (q_q8) {
                    const bool ok = lw.wq.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream, qkv_x128)
                        : lw.wq.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream, lw.wq.is_q4k_t16_kmaj, lw.wq.is_q4k_uniform, qkv_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, total_B, QD, H, stream);
                    if (!ok) linear_f32(lw.wq, d_conv_, d_q_, total_B, QD, H);
                } else {
                    linear_f32(lw.wq, d_conv_, d_q_, total_B, QD, H);
                }
                if (k_q8) {
                    const bool ok = lw.wk.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream, qkv_x128)
                        : lw.wk.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream, lw.wk.is_q4k_t16_kmaj, lw.wk.is_q4k_uniform, qkv_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wk.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_k_, total_B, KVD, H, stream);
                    if (!ok) linear_f32(lw.wk, d_conv_, d_k_, total_B, KVD, H);
                } else {
                    linear_f32(lw.wk, d_conv_, d_k_, total_B, KVD, H);
                }
            }
            if (v_q8) {
                const bool ok = lw.wv.is_q3_u16
                    ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream, qkv_x128)
                    : lw.wv.is_q4k_t16
                    ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream, lw.wv.is_q4k_t16_kmaj, lw.wv.is_q4k_uniform, qkv_x128)
                    : ggml_q::launch_ggml_q4k_linear_q8_in(lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_v_, total_B, KVD, H, stream);
                if (!ok) linear_f32(lw.wv, d_conv_, d_v_, total_B, KVD, H);
            } else {
                linear_f32(lw.wv, d_conv_, d_v_, total_B, KVD, H);
            }
        } else if (total_B >= 16 && lw.wq.type == 12 && lw.wk.type == 12 && lw.wv.type == 12 && (H & 63) == 0 &&
                   !lw.wq.is_q4k_t16 && !lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16 &&
                   !lw.wq.is_q3_u16 && !lw.wk.is_q3_u16 && !lw.wv.is_q3_u16) {
            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.attn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(total_B) * size_t(H), stream);
            ggml_q::launch_ggml_linear_bf16_in(lw.wq.type, lw.wq.ptr, d_x_bf16_, d_q_, total_B, QD, H,
                                               d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
            ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                    d_x_bf16_, d_k_, d_v_, total_B, KVD, H,
                                                    d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        } else {
            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.attn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(total_B) * size_t(H), stream);
            linear_bf16_in(lw.wq, d_x_bf16_, d_q_, total_B, QD, H);
            linear_bf16_in(lw.wk, d_x_bf16_, d_k_, total_B, KVD, H);
            linear_bf16_in(lw.wv, d_x_bf16_, d_v_, total_B, KVD, H);
        }

        if (do_prof) (void)cudaEventRecord(ev2, stream);

        launch_mg_qkv_norm_rope_store_batched(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm, lw.k_cache, lw.v_cache,
                                              d_batch_pos_, d_batch_slots_, slot_kv_stride_,
                                              total_B, n_q_heads_, n_kv_heads_, rope_theta_, rms_eps_,
                                              true, true, ring_cap_, stream);

        const bool df2_wo_q8 = (use_q8in && lw.wo.type == 12 && (QD & 255) == 0);
        const bool df2_wo_x128 = allow_x128 && df2_wo_q8 && (lw.wo.is_q3_u16 || (lw.wo.is_q4k_t16 && lw.wo.is_q4k_t16_kmaj && lw.wo.is_q4k_uniform));
        const bool df2_fused_i8 = (df2_wo_q8 && std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
        bool df2_attn_i8_done = false;
        if (n_kv_heads_ > 0 && (n_q_heads_ / n_kv_heads_) == 4 && d_attn_partial_ != nullptr) {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
            if (K_per_slot <= 16 && std::getenv("NEFON_DF2_NO_WMMA_ATTN") == nullptr) {
                const int sk = (B_slots <= 1) ? attn_split_k_ : std::max(3, attn_split_k_ / B_slots);
                mg_df2_block_attn_b16_gqa4_wmma_gfx11_kernel<<<dim3(n_kv_heads_, sk, B_slots), 128, 0, stream>>>(
                    d_q_, lw.k_cache, lw.v_cache, d_attn_partial_, past_len_hint, K_per_slot, n_q_heads_, n_kv_heads_,
                    swa_window_, ring_cap_, sk, d_group_past_len_, d_group_slots_, slot_kv_stride_);
                mg_df2_block_attn_combine_kernel<<<dim3(total_B, n_q_heads_), 32, 0, stream>>>(
                    d_attn_partial_, df2_fused_i8 ? nullptr : d_attn_out_, total_B, n_q_heads_, sk,
                    df2_fused_i8 ? d_x_i8_ : nullptr, df2_fused_i8 ? d_x_scale_ : nullptr, df2_fused_i8 ? d_x_sum_ : nullptr,
                    df2_wo_x128);
                df2_attn_i8_done = df2_fused_i8;
            } else
#endif
            if (K_per_slot <= 16 && std::getenv("NEFON_DF2_NO_FUSED_ATTN") == nullptr) {
                const int b_tiles = (K_per_slot + 7) / 8;
                const int sk = std::min(6, std::max(2, attn_split_k_ / std::max(1, B_slots)));
                mg_df2_block_attn_b16_gqa4_splitk_kernel<<<dim3(b_tiles, n_kv_heads_, sk * B_slots), 256, 0, stream>>>(
                    d_q_, lw.k_cache, lw.v_cache, d_attn_partial_, past_len_hint, K_per_slot, n_q_heads_, n_kv_heads_,
                    swa_window_, ring_cap_, sk, d_group_past_len_, d_group_slots_, slot_kv_stride_);
                mg_df2_block_attn_combine_kernel<<<dim3(total_B, n_q_heads_), 32, 0, stream>>>(
                    d_attn_partial_, df2_fused_i8 ? nullptr : d_attn_out_, total_B, n_q_heads_, sk,
                    df2_fused_i8 ? d_x_i8_ : nullptr, df2_fused_i8 ? d_x_scale_ : nullptr, df2_fused_i8 ? d_x_sum_ : nullptr,
                    df2_wo_x128);
                df2_attn_i8_done = df2_fused_i8;
            } else {
                const int sk = std::min(4, std::max(1, attn_split_k_ / std::max(1, B_slots)));
                mg_df2_block_attn_gqa4_splitk_kernel<<<dim3(K_per_slot, n_kv_heads_, sk * B_slots), 128, 0, stream>>>(
                    d_q_, lw.k_cache, lw.v_cache, d_attn_partial_, past_len_hint, K_per_slot, n_q_heads_, n_kv_heads_,
                    swa_window_, ring_cap_, sk, d_group_past_len_, d_group_slots_, slot_kv_stride_);
                mg_df2_block_attn_combine_kernel<<<dim3(total_B, n_q_heads_), 32, 0, stream>>>(
                    d_attn_partial_, df2_fused_i8 ? nullptr : d_attn_out_, total_B, n_q_heads_, sk,
                    df2_fused_i8 ? d_x_i8_ : nullptr, df2_fused_i8 ? d_x_scale_ : nullptr, df2_fused_i8 ? d_x_sum_ : nullptr,
                    df2_wo_x128);
                df2_attn_i8_done = df2_fused_i8;
            }
        } else {
            const int warps = total_B * n_q_heads_;
            mg_df2_block_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                d_q_, lw.k_cache, lw.v_cache, d_attn_out_, past_len_hint, total_B, n_q_heads_, n_kv_heads_,
                swa_window_, ring_cap_, d_group_past_len_, K_per_slot, d_group_slots_, slot_kv_stride_);
        }

        if (do_prof) (void)cudaEventRecord(ev3, stream);

        if (df2_wo_q8) {
            if (!df2_attn_i8_done) {
                launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, QD, stream, df2_wo_x128);
            }
            if (lw.wo.is_q3_u16) {
                ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, total_B, H, QD, stream, df2_wo_x128);
            } else if (lw.wo.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, total_B, H, QD, stream, lw.wo.is_q4k_t16_kmaj, lw.wo.is_q4k_uniform, df2_wo_x128);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, total_B, H, QD, stream);
            }
        } else {
            linear_f32(lw.wo, d_attn_out_, d_res_, total_B, H, QD);
        }
        bool ffn_norm_per128 = false;
        const bool fuse_ffn_norm = fuse_conv_norm && conv_proj_wants_f32_i8(lw.ffn_conv_proj, ffn_norm_per128);
        if (fuse_ffn_norm) {
            mg_df2_conv_post_add_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                d_res_, d_dyn_, lw.attn_conv_base, d_x_, lw.ffn_norm,
                d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_,
                total_B, H, conv_group_, K_per_slot, rms_eps_, ffn_norm_per128, 0);
        } else {
            mg_df2_conv_post_add_kernel<<<total_B, 256, 0, stream>>>(d_res_, d_dyn_, lw.attn_conv_base, d_x_, total_B, H, conv_group_, K_per_slot);
        }
        if (do_prof) (void)cudaEventRecord(ev4, stream);

        if (use_q8in && lw.ffn_conv_proj.type == 12) {
            const bool fconv_x128 = allow_x128 && lw.ffn_conv_proj.is_q4k_t16 && lw.ffn_conv_proj.is_q4k_t16_kmaj && lw.ffn_conv_proj.is_q4k_uniform;
            if (!fuse_ffn_norm) {
                mg_df2_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                    d_x_, lw.ffn_norm, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, rms_eps_, fconv_x128);
            }
            const bool fconv_ok = lw.ffn_conv_proj.is_q4k_t16
                ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                           d_dyn_, total_B, DYN, H, stream, lw.ffn_conv_proj.is_q4k_t16_kmaj, lw.ffn_conv_proj.is_q4k_uniform, fconv_x128)
                : ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_dyn_, total_B, DYN, H, stream);
            if (!fconv_ok) {
                linear_f32(lw.ffn_conv_proj, d_x_norm_, d_dyn_, total_B, DYN, H);
            }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        } else if (lw.ffn_conv_proj.is_i8_t16 && total_B <= 16 && (DYN & 15) == 0 && (H & 255) == 0) {
            if (!fuse_ffn_norm) {
                mg_df2_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                    d_x_, lw.ffn_norm, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, rms_eps_);
            }
            mg_df2_i8_t16_linear_m16_wmma_gfx11_kernel<<<DYN / 16, 256, 0, stream>>>(
                static_cast<const int8_t*>(lw.ffn_conv_proj.ptr), lw.ffn_conv_proj.i8_row_scale,
                d_x_i8_, d_x_scale_, d_dyn_, total_B, DYN, H);
        } else if (lw.ffn_conv_proj.type == 30 && total_B <= 16 && (DYN & 15) == 0 && (H & 255) == 0 &&
                   std::getenv("NEFON_DF2_NO_WMMA_CONV") == nullptr) {
            mg_df2_rmsnorm_f32_bf16_kernel<<<total_B, 256, 0, stream>>>(
                d_x_, lw.ffn_norm, d_x_norm_, d_x_bf16_, total_B, H, rms_eps_);
            mg_df2_bf16_linear_m16_wmma_gfx11_kernel<<<DYN / 16, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(lw.ffn_conv_proj.ptr), d_x_bf16_, d_dyn_, total_B, DYN, H);
#elif !defined(__HIP_PLATFORM_AMD__)
        } else if (lw.ffn_conv_proj.type == 30 && total_B <= 16 && (DYN & 15) == 0 && (H & 127) == 0 &&
                   std::getenv("NEFON_DF2_NO_WMMA_CONV") == nullptr) {
            mg_df2_rmsnorm_f32_bf16_kernel<<<total_B, 256, 0, stream>>>(
                d_x_, lw.ffn_norm, d_x_norm_, d_x_bf16_, total_B, H, rms_eps_);
            ggml_q::launch_ggml_linear_bf16_in(lw.ffn_conv_proj.type, lw.ffn_conv_proj.ptr, d_x_bf16_, d_dyn_,
                                               total_B, DYN, H, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
#endif
        } else {
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, total_B, H, rms_eps_, stream);
            linear_f32(lw.ffn_conv_proj, d_x_norm_, d_dyn_, total_B, DYN, H);
        }

        if (do_prof) (void)cudaEventRecord(ev5, stream);

        if (use_q8in && lw.ffn_gate.type == 12 && lw.ffn_up.type == 12 && (FF & 255) == 0) {
            const bool gu_q2 = lw.ffn_gate.is_q2_u16 && lw.ffn_up.is_q2_u16;
            const bool gu_q3 = lw.ffn_gate.is_q3_u16 && lw.ffn_up.is_q3_u16;
            const bool gu_t16_ok = lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16 &&
                                   lw.ffn_gate.is_q4k_t16_kmaj && (lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj);
            const bool gu_unif = lw.ffn_gate.is_q4k_uniform && lw.ffn_up.is_q4k_uniform;
            const bool gu_x128 = allow_x128 && (gu_q2 || gu_q3 || (gu_t16_ok && gu_unif));
            mg_df2_conv_pre_i8_kernel<<<total_B, 256, 0, stream>>>(
                d_x_norm_, d_dyn_, lw.ffn_conv_base, d_x_i8_, d_x_scale_, d_x_sum_, total_B, H, conv_group_, K_per_slot, gu_x128);
            if (lw.ffn_down.type == 12) {
                bool ffn_down_done = false;
                bool y_is_x128 = false;
                if (gu_q2) {
                    bool gus_ok = false;
                    if (total_B <= 32) {
                        gus_ok = ggml_q::launch_ggml_q2_u16_gate_up_silu_q8_in(
                            lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                            d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, H, stream, gu_x128);
                    }
                    if (!gus_ok) {
                        ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, gu_x128);
                        ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, gu_x128);
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, stream);
                    }
                } else if (gu_q3) {
                    bool gus_ok = false;
                    if (total_B <= 32) {
                        const bool want_out_x128 = allow_x128 && lw.ffn_down.is_q3_u16;
                        gus_ok = ggml_q::launch_ggml_q3_u16_gate_up_silu_q8_in(
                            lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                            d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, H, stream, gu_x128,
                            want_out_x128 ? &y_is_x128 : nullptr);
                    }
                    if (!gus_ok) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, gu_x128);
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, gu_x128);
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, stream);
                    }
                } else if (lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16) {
                    bool gus_ok = false;
                    if (total_B <= 16 && lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj) {
                        gus_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                            lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                            d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, H, stream, lw.ffn_gate.is_q4k_t16_kmaj, gu_unif, gu_x128);
                    }
                    if (!gus_ok) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                            lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, lw.ffn_gate.is_q4k_t16_kmaj, lw.ffn_gate.is_q4k_uniform, gu_x128);
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                            lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, lw.ffn_up.is_q4k_t16_kmaj, lw.ffn_up.is_q4k_uniform, gu_x128);
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, stream);
                    }
                } else {
                    bool gus_ok = ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr,
                        d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, H, stream);
                    if (!gus_ok) {
                        const bool pair_ok = ggml_q::launch_ggml_q4k_pair_q8_in(
                            lw.ffn_gate.ptr, lw.ffn_up.ptr,
                            d_x_i8_, d_x_scale_, d_x_sum_,
                            d_ffn_gate_, d_ffn_up_, total_B, FF, H, stream);
                        if (pair_ok) {
                            launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF, stream);
                        } else {
                            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
                            ggml_q::launch_ggml_linear(lw.ffn_gate.type, lw.ffn_gate.ptr, d_conv_, d_ffn_gate_, total_B, FF, H,
                                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                            ggml_q::launch_ggml_linear(lw.ffn_up.type, lw.ffn_up.ptr, d_conv_, d_ffn_up_, total_B, FF, H,
                                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(total_B) * size_t(FF), stream);
                            ggml_q::launch_ggml_linear(lw.ffn_down.type, lw.ffn_down.ptr, d_ffn_gate_, d_res_, total_B, H, FF,
                                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                            ffn_down_done = true;
                        }
                    }
                }
                if (!ffn_down_done) {
                    const bool df2_dn_x128 = allow_x128 && !y_is_x128 && (FF & 127) == 0 &&
                        (std::getenv("NEFON_NO_FFN_DN_X128") == nullptr) &&
                        (lw.ffn_down.is_q2_u16 || lw.ffn_down.is_q3_u16);
                    if (df2_dn_x128) {
                        dim3 g_x128(((FF >> 7) + 3) / 4, total_B);
                        mg_df2_i8_g32_to_x128_inplace_kernel<<<g_x128, 128, 0, stream>>>(
                            d_y_i8_, d_y_scale_, d_y_sum_, total_B, FF);
                        y_is_x128 = true;
                    }
                    if (lw.ffn_down.is_q2_u16) {
                        ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                                d_res_, total_B, H, FF, stream, y_is_x128);
                    } else if (lw.ffn_down.is_q3_u16) {
                        ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                                d_res_, total_B, H, FF, stream, y_is_x128);
                    } else if (lw.ffn_down.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                                 d_res_, total_B, H, FF, stream, lw.ffn_down.is_q4k_t16_kmaj, lw.ffn_down.is_q4k_uniform);
                    } else if (!ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_, d_res_, total_B, H, FF, stream)) {
                        mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
                        ggml_q::launch_ggml_linear(lw.ffn_gate.type, lw.ffn_gate.ptr, d_conv_, d_ffn_gate_, total_B, FF, H,
                                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                        ggml_q::launch_ggml_linear(lw.ffn_up.type, lw.ffn_up.ptr, d_conv_, d_ffn_up_, total_B, FF, H,
                                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                        launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(total_B) * size_t(FF), stream);
                        ggml_q::launch_ggml_linear(lw.ffn_down.type, lw.ffn_down.ptr, d_ffn_gate_, d_res_, total_B, H, FF,
                                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
                    }
                }
            } else {
                // Mixed FFN (e.g., Q4_K repacked to Q3_U16/Q2_U16/Q4K_T16 gate/up + Q6_K ffn_down):
                // dispatch gate/up using their exact repacked format, then ffn_down via linear_f32.
                bool gu_fused = false;
                if (gu_q3) {
                    gu_fused = ggml_q::launch_ggml_q3_u16_quad_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, nullptr, nullptr,
                        d_x_i8_, d_x_scale_, d_x_sum_,
                        d_ffn_gate_, d_ffn_up_, nullptr, nullptr,
                        total_B, FF, FF, 0, 0, H, stream, gu_x128);
                } else if (!gu_q2 && lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16 &&
                           (lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj)) {
                    gu_fused = ggml_q::launch_ggml_q4k_t16_quad_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, nullptr, nullptr,
                        d_x_i8_, d_x_scale_, d_x_sum_,
                        d_ffn_gate_, d_ffn_up_, nullptr, nullptr,
                        total_B, FF, FF, 0, 0, H, stream, lw.ffn_gate.is_q4k_t16_kmaj, gu_unif, gu_x128);
                }
                if (!gu_fused) {
                    bool g_ok = lw.ffn_gate.is_q2_u16
                        ? ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, gu_x128)
                        : lw.ffn_gate.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, gu_x128)
                        : lw.ffn_gate.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream, lw.ffn_gate.is_q4k_t16_kmaj, lw.ffn_gate.is_q4k_uniform, gu_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, total_B, FF, H, stream);
                    bool u_ok = lw.ffn_up.is_q2_u16
                        ? ggml_q::launch_ggml_q2_u16_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, gu_x128)
                        : lw.ffn_up.is_q3_u16
                        ? ggml_q::launch_ggml_q3_u16_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, gu_x128)
                        : lw.ffn_up.is_q4k_t16
                        ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream, lw.ffn_up.is_q4k_t16_kmaj, lw.ffn_up.is_q4k_uniform, gu_x128)
                        : ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, total_B, FF, H, stream);
                    if (!g_ok || !u_ok) {
                        mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
                        if (!g_ok) linear_f32(lw.ffn_gate, d_conv_, d_ffn_gate_, total_B, FF, H);
                        if (!u_ok) linear_f32(lw.ffn_up, d_conv_, d_ffn_up_, total_B, FF, H);
                    }
                }
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(total_B) * size_t(FF), stream);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, total_B, H, FF);
            }
        } else if (total_B >= 9 && total_B <= 16 && lw.ffn_gate.type == 12 && lw.ffn_up.type == 12 && (H & 63) == 0 &&
                   !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                   !lw.ffn_gate.is_q3_u16 && !lw.ffn_up.is_q3_u16 &&
                   !lw.ffn_gate.is_q2_u16 && !lw.ffn_up.is_q2_u16) {
            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(total_B) * size_t(H), stream);
            if (ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, total_B, FF, H, stream)) {
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, total_B, H, FF, d_x_bf16_);
            } else {
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, total_B, FF, H);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, total_B, FF, H);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(total_B) * size_t(FF), stream);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, total_B, H, FF);
            }
        } else {
            mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, total_B, H, conv_group_, K_per_slot);
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(total_B) * size_t(H), stream);
            linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, total_B, FF, H);
            linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, total_B, FF, H);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(total_B) * size_t(FF), stream);
            linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, total_B, H, FF);
        }
        bool did_fused_post = false;
        if (fuse_conv_norm) {
            if (l + 1 < num_layers_) {
                bool next_per128 = false;
                if (conv_proj_wants_f32_i8(layers_[size_t(l + 1)].attn_conv_proj, next_per128)) {
                    mg_df2_conv_post_add_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                        d_res_, d_dyn_, lw.ffn_conv_base, d_x_, layers_[size_t(l + 1)].attn_norm,
                        d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_,
                        total_B, H, conv_group_, K_per_slot, rms_eps_, next_per128, 0);
                    pre_attn_norm_done = true;
                    did_fused_post = true;
                }
            } else if (B_slots == 1 && use_selector) {
                bool out_wants_fused = false;
                bool out_x128 = false;
                if (use_frspec) {
                    out_wants_fused = true;
                    out_x128 = allow_x128 && !w_frspec_lm_.is_iq_t32 &&
                               (w_frspec_lm_.is_q2_u16 || w_frspec_lm_.is_q3_u16 ||
                                (w_frspec_lm_.is_q4k_t16 && w_frspec_lm_.is_q4k_t16_kmaj && w_frspec_lm_.is_q4k_uniform));
                } else if (use_q8in && n_pred >= 4 && target_->output_type() == 12) {
                    out_wants_fused = true;
                    out_x128 = allow_x128 && target_->output_is_q4k_t16() && target_->output_is_q4k_t16_kmaj() && target_->output_is_q4k_uniform();
                } else if (use_q8in && (n_pred >= 9 || target_->output_is_iq_t32()) &&
                           ggml_q::supports_iq_linear_q8_in(target_->output_type())) {
                    out_wants_fused = true;
                    out_x128 = false;
                }
                if (out_wants_fused) {
                    mg_df2_conv_post_add_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
                        d_res_, d_dyn_, lw.ffn_conv_base, d_x_, w_out_norm_,
                        d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_,
                        total_B, H, conv_group_, K_per_slot, rms_eps_, out_x128, /*skip_row0=*/1);
                    pre_out_norm_done = true;
                    pre_out_norm_per128 = out_x128;
                    did_fused_post = true;
                }
            }
        }
        if (!did_fused_post) {
            mg_df2_conv_post_add_kernel<<<total_B, 256, 0, stream>>>(d_res_, d_dyn_, lw.ffn_conv_base, d_x_, total_B, H, conv_group_, K_per_slot);
        }
        if (do_prof) {
            (void)cudaEventRecord(ev6, stream);
            (void)cudaEventSynchronize(ev6);
            float d01 = 0, d12 = 0, d23 = 0, d34 = 0, d45 = 0, d56 = 0;
            (void)cudaEventElapsedTime(&d01, ev0, ev1);
            (void)cudaEventElapsedTime(&d12, ev1, ev2);
            (void)cudaEventElapsedTime(&d23, ev2, ev3);
            (void)cudaEventElapsedTime(&d34, ev3, ev4);
            (void)cudaEventElapsedTime(&d45, ev4, ev5);
            (void)cudaEventElapsedTime(&d56, ev5, ev6);
            p_conv += d01 + d45; p_qkv += d12; p_attn += d23; p_wo += d34; p_ffn += d56;
        }
    }
    if (do_prof) (void)cudaEventRecord(ev6, stream);

    const float* lm_in = d_x_ + size_t(H);
    if (B_slots > 1) {
        mg_df2_gather_pred_rows_kernel<<<n_pred, 256, 0, stream>>>(d_x_, d_res_, B_slots, K_per_slot, H);
        lm_in = d_res_;
    }

    const int V = target_->config().vocab_size;
    const float ls = target_->config().logit_scale;
    // Meta's DFlash-2 selector_* bigram scorer was trained against raw unscaled (output @ z) logits;
    // when selector is active we keep ls_mult=1.0 so bigram dot products match the logit scale.
    const float ls_mult = (!use_selector && ls > 0.0f) ? ls : 1.0f;
    bool have_unscaled_norm_f32 = pre_out_norm_done;
    bool have_unscaled_i8 = pre_out_norm_done;
    bool unscaled_i8_is_per128 = pre_out_norm_per128;
    const int lm_vocab = use_frspec ? frspec_vocab_ : V;
    const int lm_stride = use_frspec ? frspec_vocab_ : target_->logits_stride();
    const int32_t* lm_d2t = use_frspec ? d_frspec_d2t_ : nullptr;

    if (use_frspec) {
        const bool out_x128 = allow_x128 && !w_frspec_lm_.is_iq_t32 &&
                              (w_frspec_lm_.is_q2_u16 || w_frspec_lm_.is_q3_u16 ||
                               (w_frspec_lm_.is_q4k_t16 && w_frspec_lm_.is_q4k_t16_kmaj && w_frspec_lm_.is_q4k_uniform));
        if (use_selector) {
            if (!have_unscaled_i8 || unscaled_i8_is_per128 != out_x128) {
                mg_df2_rmsnorm_f32_i8_kernel<<<n_pred, 256, 0, stream>>>(
                    lm_in, w_out_norm_, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_, out_x128);
                have_unscaled_norm_f32 = true;
                have_unscaled_i8 = true;
                unscaled_i8_is_per128 = out_x128;
            }
        } else {
            launch_mg_rmsnorm_i8(lm_in, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_, stream, ls_mult, out_x128);
        }
        if (w_frspec_lm_.is_iq_t32) {
            ggml_q::launch_ggml_iq_t32_linear_q8_in(w_frspec_lm_.type, w_frspec_lm_.ptr,
                                                    d_x_i8_, d_x_scale_, d_logits_, n_pred, lm_vocab, H, stream);
        } else if (w_frspec_lm_.is_q2_u16) {
            ggml_q::launch_ggml_q2_u16_linear_q8_in(w_frspec_lm_.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                    d_logits_, n_pred, lm_vocab, H, stream, out_x128);
        } else if (w_frspec_lm_.is_q3_u16) {
            ggml_q::launch_ggml_q3_u16_linear_q8_in(w_frspec_lm_.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                    d_logits_, n_pred, lm_vocab, H, stream, out_x128);
        } else {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_frspec_lm_.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                     d_logits_, n_pred, lm_vocab, H, stream,
                                                     w_frspec_lm_.is_q4k_t16_kmaj, w_frspec_lm_.is_q4k_uniform, out_x128);
        }
    } else if (use_q8in && n_pred >= 4 && target_->output_type() == 12) {
        const bool out_x128 = allow_x128 && target_->output_is_q4k_t16() && target_->output_is_q4k_t16_kmaj() && target_->output_is_q4k_uniform();
        if (use_selector) {
            if (!have_unscaled_i8 || unscaled_i8_is_per128 != out_x128) {
                mg_df2_rmsnorm_f32_i8_kernel<<<n_pred, 256, 0, stream>>>(
                    lm_in, w_out_norm_, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_, out_x128);
                have_unscaled_norm_f32 = true;
                have_unscaled_i8 = true;
                unscaled_i8_is_per128 = out_x128;
            }
        } else {
            launch_mg_rmsnorm_i8(lm_in, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_, stream, ls_mult, out_x128);
        }
        if (target_->output_is_q4k_t16()) {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(target_->output_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                                     d_logits_, n_pred, V, H, stream, target_->output_is_q4k_t16_kmaj(), target_->output_is_q4k_uniform(), out_x128);
        } else {
            ggml_q::launch_ggml_q4k_linear_q8_in(target_->output_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                                 d_logits_, n_pred, V, H, stream);
        }
    } else if (use_q8in && (n_pred >= 9 || target_->output_is_iq_t32()) &&
               ggml_q::supports_iq_linear_q8_in(target_->output_type())) {
        if (use_selector) {
            if (!have_unscaled_i8 || unscaled_i8_is_per128 != false) {
                mg_df2_rmsnorm_f32_i8_kernel<<<n_pred, 256, 0, stream>>>(
                    lm_in, w_out_norm_, d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_);
                have_unscaled_norm_f32 = true;
                have_unscaled_i8 = true;
                unscaled_i8_is_per128 = false;
            }
        } else {
            launch_mg_rmsnorm_i8(lm_in, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, rms_eps_, stream, ls_mult);
        }
        if (target_->output_is_iq_t32()) {
            ggml_q::launch_ggml_iq_t32_linear_q8_in(target_->output_type(), target_->output_ptr(),
                                                    d_x_i8_, d_x_scale_, d_logits_, n_pred, V, H, stream);
        } else {
            ggml_q::launch_ggml_iq_linear_q8_in(target_->output_type(), target_->output_ptr(),
                                                d_x_i8_, d_x_scale_, d_logits_, n_pred, V, H, stream);
        }
    } else {
        launch_mg_rmsnorm(lm_in, w_out_norm_, d_x_norm_, n_pred, H, rms_eps_, stream);
        have_unscaled_norm_f32 = use_selector;
        if (ls_mult != 1.0f) {
            launch_mg_scale_f32(d_x_norm_, ls_mult, size_t(n_pred) * size_t(H), stream);
        }
        if (target_->is_exl3()) {
            target_->output_exl3_logits_f16_to(d_x_norm_, reinterpret_cast<__half*>(d_logits_), n_pred, stream);
        } else if (target_->output_is_q4k_t16()) {
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(n_pred) * size_t(H), stream);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(target_->output_ptr(), d_x_bf16_, d_logits_,
                                                       n_pred, V, H, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream, target_->output_is_q4k_t16_kmaj(), target_->output_is_q4k_uniform());
        } else {
            ggml_q::launch_ggml_linear(target_->output_type(), target_->output_ptr(), d_x_norm_, d_logits_,
                                       n_pred, V, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        }
    }

    if (use_selector) {
        if (!have_unscaled_norm_f32) {
            launch_mg_rmsnorm(lm_in, w_out_norm_, d_x_norm_, n_pred, H, rms_eps_, stream);
        }
        // Project selector_hidden: [n_pred, H] -> [n_pred, 256]
        if (use_q8in && w_sel_hidden_.type == 12u) {
            const bool sh_x128 = allow_x128 && w_sel_hidden_.is_q4k_t16 && w_sel_hidden_.is_q4k_t16_kmaj && w_sel_hidden_.is_q4k_uniform;
            if (!have_unscaled_i8 || unscaled_i8_is_per128 != sh_x128) {
                launch_mg_f32_to_i8(d_x_norm_, d_x_i8_, d_x_scale_, d_x_sum_, n_pred, H, stream, sh_x128);
            }
            const bool sh_ok = w_sel_hidden_.is_q4k_t16
                ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_sel_hidden_.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                           d_sel_feat_, n_pred, selector_dim_, H, stream, w_sel_hidden_.is_q4k_t16_kmaj, w_sel_hidden_.is_q4k_uniform, sh_x128)
                : ggml_q::launch_ggml_q4k_linear_q8_in(w_sel_hidden_.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_sel_feat_, n_pred, selector_dim_, H, stream);
            if (!sh_ok) {
                linear_f32(w_sel_hidden_, d_x_norm_, d_sel_feat_, n_pred, selector_dim_, H);
            }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        } else if (w_sel_hidden_.type == 30u && n_pred <= 16 && (selector_dim_ & 15) == 0 && (H & 255) == 0) {
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(n_pred) * size_t(H), stream);
            mg_df2_bf16_linear_m16_wmma_gfx11_kernel<<<selector_dim_ / 16, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(w_sel_hidden_.ptr), d_x_bf16_, d_sel_feat_, n_pred, selector_dim_, H);
#elif !defined(__HIP_PLATFORM_AMD__)
        } else if (w_sel_hidden_.type == 30u && n_pred <= 16 && (selector_dim_ & 15) == 0 && (H & 127) == 0) {
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(n_pred) * size_t(H), stream);
            ggml_q::launch_ggml_linear_bf16_in(w_sel_hidden_.type, w_sel_hidden_.ptr, d_x_bf16_, d_sel_feat_,
                                               n_pred, selector_dim_, H, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
#endif
        } else {
            linear_f32(w_sel_hidden_, d_x_norm_, d_sel_feat_, n_pred, selector_dim_, H);
        }

        if (target_->is_exl3() && !use_frspec) {
            mg_df2_shortlist16_kernel<__half><<<n_pred, 256, 0, stream>>>(
                reinterpret_cast<const __half*>(d_logits_), n_pred, lm_vocab, lm_stride, d_sel_ids_, d_sel_scores_, lm_d2t);
        } else {
            mg_df2_shortlist16_kernel<float><<<n_pred, 256, 0, stream>>>(
                d_logits_, n_pred, lm_vocab, lm_stride, d_sel_ids_, d_sel_scores_, lm_d2t);
        }

        if (!lattice_only) {
            mg_df2_selector_choose_kernel<<<B_slots, dim3(32, 16), 0, stream>>>(
                d_tok_, d_sel_ids_, d_sel_scores_, d_sel_feat_,
                w_sel_predecessor_.ptr, w_sel_predecessor_.type,
                w_sel_successor_.ptr, w_sel_successor_.type,
                K_per_slot - 1, d_argmax_,
                (compute_top2 && B_slots == 1) ? d_top2_ : nullptr);
        }

        if (B_slots == 1) {
            mg_df2_selector_links_kernel<<<n_pred, dim3(32, 16), 0, stream>>>(
                d_tok_, d_sel_ids_, d_sel_scores_, d_sel_feat_,
                w_sel_predecessor_.ptr, w_sel_predecessor_.type,
                w_sel_successor_.ptr, w_sel_successor_.type,
                d_sel_lattice_);
        }
    } else if (target_->is_exl3() && !use_frspec) {
        launch_mg_argmax_rows_f16(reinterpret_cast<const __half*>(d_logits_), n_pred, V, d_argmax_, stream, target_->logits_stride());
        if (compute_top2) {
            launch_mg_top2_rows_f16(reinterpret_cast<const __half*>(d_logits_), std::min(5, n_pred), V, d_top2_, stream, target_->logits_stride());
        }
    } else {
        launch_mg_argmax_rows_f32(d_logits_, n_pred, lm_vocab, d_argmax_, stream, lm_stride);
        if (lm_d2t != nullptr) {
            mg_df2_map_ids_kernel<<<1, 64, 0, stream>>>(d_argmax_, n_pred, lm_d2t);
        }
        if (compute_top2) {
            const int n_t2 = std::min(5, n_pred);
            launch_mg_top2_rows_f32(d_logits_, n_t2, lm_vocab, d_top2_, stream, lm_stride);
            if (lm_d2t != nullptr) {
                mg_df2_map_ids_kernel<<<1, 64, 0, stream>>>(d_top2_, n_t2 * 2, lm_d2t);
            }
        }
    }

    if (do_prof) {
        (void)cudaEventRecord(ev7, stream);
        (void)cudaEventSynchronize(ev7);
        (void)cudaEventElapsedTime(&p_lm, ev6, ev7);
        static int prof_cnt = 0;
        if (prof_cnt++ < 8 || (prof_cnt % 10) == 0) {
            std::fprintf(stderr, "[DF2Profile B_slots=%d K=%d past=%d] conv=%.2f qkv=%.2f attn=%.2f wo=%.2f ffn=%.2f lm=%.2f sum=%.2f ms\n",
                         B_slots, K_per_slot, past_len_hint, p_conv, p_qkv, p_attn, p_wo, p_ffn, p_lm,
                         p_conv + p_qkv + p_attn + p_wo + p_ffn + p_lm);
        }
        (void)cudaEventDestroy(ev0); (void)cudaEventDestroy(ev1); (void)cudaEventDestroy(ev2); (void)cudaEventDestroy(ev3);
        (void)cudaEventDestroy(ev4); (void)cudaEventDestroy(ev5); (void)cudaEventDestroy(ev6); (void)cudaEventDestroy(ev7);
    }
}

void MuseGlimmerDFlash2::draft_block_slot(
    int slot, int64_t anchor_tok, int past_len, int64_t* out_block, int64_t mtp1_override, int64_t* out_top2_04)
{
    out_block[0] = anchor_tok;
    if (!initialized_ || slot < 0 || slot >= max_slots_) return;
    cudaStream_t stream = target_->stream();
    const int B = block_size_;

    int32_t stack_args[80];
    int32_t* h_args = (h_pinned_step_args_ != nullptr) ? h_pinned_step_args_ : stack_args;
    std::memset(h_args, 0, 80 * sizeof(int32_t));
    h_args[0] = static_cast<int32_t>(anchor_tok);
    for (int j = 0; j < B; ++j) {
        h_args[16 + j] = static_cast<int32_t>(past_len + j);
        h_args[32 + j] = static_cast<int32_t>(slot);
    }
    h_args[48] = static_cast<int32_t>(slot);
    h_args[64] = static_cast<int32_t>(past_len);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_step_args_, h_args, 80 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool use_graph = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    if (use_graph && draft_graph_ != nullptr) {
        HF_CUDA_CHECK(cudaGraphLaunch(draft_graph_, stream));
    } else if (use_graph) {
        cudaGraph_t graph = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run_draft_layers(1, B, B, past_len, true, true);
        HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        HF_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_, graph, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(graph));
        HF_CUDA_CHECK(cudaGraphLaunch(draft_graph_, stream));
    } else {
        run_draft_layers(1, B, B, past_len, false, true);
    }

    int32_t stack_arg[32] = {};
    int32_t stack_top2[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int32_t* dst_arg = (h_pinned_draft_out_ != nullptr) ? h_pinned_draft_out_ : stack_arg;
    int32_t* dst_top2 = (h_pinned_draft_out_ != nullptr) ? (h_pinned_draft_out_ + 32) : stack_top2;
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_arg, d_argmax_, size_t(B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (out_top2_04 != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_top2, d_top2_, 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < B - 1; ++i) {
        out_block[i + 1] = dst_arg[i];
    }
    if (mtp1_override >= 0 && B >= 2) {
        out_block[1] = mtp1_override;
    }
    if (out_top2_04 != nullptr) {
        for (int i = 0; i < 10; ++i) out_top2_04[i] = dst_top2[i];
    }
}

bool MuseGlimmerDFlash2::draft_lattice_slot(
    int slot, int64_t anchor_tok, int past_len,
    int32_t* out_ids, float* out_scores,
    int64_t* out_block)
{
    if (!initialized_ || !has_selector_ || slot < 0 || slot >= max_slots_ ||
        out_ids == nullptr || out_scores == nullptr) {
        return false;
    }
    cudaStream_t stream = target_->stream();
    const int B = block_size_;
    const int n_rows = B - 1;

    int32_t stack_args[80];
    int32_t* h_args = (h_pinned_step_args_ != nullptr) ? h_pinned_step_args_ : stack_args;
    std::memset(h_args, 0, 80 * sizeof(int32_t));
    h_args[0] = static_cast<int32_t>(anchor_tok);
    for (int j = 0; j < B; ++j) {
        h_args[16 + j] = static_cast<int32_t>(past_len + j);
        h_args[32 + j] = static_cast<int32_t>(slot);
    }
    h_args[48] = static_cast<int32_t>(slot);
    h_args[64] = static_cast<int32_t>(past_len);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_step_args_, h_args, 80 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool use_graph = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    if (use_graph && lattice_graph_ != nullptr) {
        HF_CUDA_CHECK(cudaGraphLaunch(lattice_graph_, stream));
    } else if (use_graph) {
        cudaGraph_t graph = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run_draft_layers(1, B, B, past_len, true, false, /*lattice_only=*/true);
        HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        HF_CUDA_CHECK(cudaGraphInstantiate(&lattice_graph_, graph, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(graph));
        HF_CUDA_CHECK(cudaGraphLaunch(lattice_graph_, stream));
    } else {
        run_draft_layers(1, B, B, past_len, false, false, /*lattice_only=*/true);
    }

    const size_t ids_bytes = size_t(n_rows) * 16ULL * sizeof(int32_t);
    const size_t lat_bytes = size_t(n_rows) * 256ULL * sizeof(float);
    int32_t* dst_ids = (h_pinned_sel_ids_ != nullptr) ? h_pinned_sel_ids_ : out_ids;
    float* dst_lat = (h_pinned_sel_lattice_ != nullptr) ? h_pinned_sel_lattice_ : out_scores;
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_ids, d_sel_ids_, ids_bytes, cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_lat, d_sel_lattice_, lat_bytes, cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (dst_ids != out_ids) std::memcpy(out_ids, dst_ids, ids_bytes);
    if (dst_lat != out_scores) std::memcpy(out_scores, dst_lat, lat_bytes);
    if (out_block != nullptr) {
        out_block[0] = anchor_tok;
        for (int r = 0; r < n_rows; ++r) {
            out_block[r + 1] = out_ids[r * 16];
        }
    }
    return true;
}

bool MuseGlimmerDFlash2::draft_dual_root_slot(
    int slot, int64_t anchor_tok, int64_t c0, int64_t c1, int past_len,
    int64_t* out_b0_6, int64_t* out_b1_6)
{
    if (!initialized_ || block_size_ < 16 || slot < 0 || slot >= max_slots_ ||
        out_b0_6 == nullptr || out_b1_6 == nullptr) {
        return false;
    }
    cudaStream_t stream = target_->stream();
    int32_t stack_args[80];
    int32_t* h_args = (h_pinned_step_args_ != nullptr) ? h_pinned_step_args_ : stack_args;
    std::memset(h_args, 0, 80 * sizeof(int32_t));
    h_args[0] = static_cast<int32_t>(anchor_tok);
    h_args[1] = static_cast<int32_t>(c0);
    h_args[2] = static_cast<int32_t>(c1);
    for (int g = 0; g < 2; ++g) {
        h_args[48 + g] = static_cast<int32_t>(slot);
        h_args[64 + g] = static_cast<int32_t>(past_len);
        for (int j = 0; j < 8; ++j) {
            const int r = g * 8 + j;
            h_args[16 + r] = static_cast<int32_t>(past_len + j);
            h_args[32 + r] = static_cast<int32_t>(slot);
        }
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_step_args_, h_args, 80 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool use_graph = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    if (use_graph && dual_root_graph_ != nullptr) {
        HF_CUDA_CHECK(cudaGraphLaunch(dual_root_graph_, stream));
    } else if (use_graph) {
        cudaGraph_t graph = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run_draft_layers(2, 8, 16, past_len, true, false, false, /*dual_root=*/true);
        HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        HF_CUDA_CHECK(cudaGraphInstantiate(&dual_root_graph_, graph, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(graph));
        HF_CUDA_CHECK(cudaGraphLaunch(dual_root_graph_, stream));
    } else {
        run_draft_layers(2, 8, 16, past_len, false, false, false, /*dual_root=*/true);
    }

    int32_t stack_arg[16] = {};
    int32_t* dst_arg = (h_pinned_draft_out_ != nullptr) ? h_pinned_draft_out_ : stack_arg;
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_arg, d_argmax_, 14ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int j = 0; j < 6; ++j) {
        out_b0_6[j] = dst_arg[1 + j]; // group 0 rows 2..7 (conditioned on [anchor, c0])
        out_b1_6[j] = dst_arg[8 + j]; // group 1 rows 2..7 (conditioned on [anchor, c1])
    }
    return true;
}

void MuseGlimmerDFlash2::draft_batched(
    const int* h_slots,
    const int64_t* h_anchors,
    const int* h_past_lens,
    int B_slots,
    int K_per_slot,
    int64_t* out_blocks)
{
    if (!initialized_ || B_slots <= 0 || K_per_slot < 2) return;
    if (B_slots == 1 && K_per_slot == block_size_) {
        draft_block_slot(h_slots[0], h_anchors[0], h_past_lens[0], out_blocks, -1, nullptr);
        return;
    }
    const int total_B = B_slots * K_per_slot;
    if (total_B > block_size_ || B_slots > max_slots_) {
        throw std::runtime_error("MuseGlimmerDFlash2::draft_batched: total_B exceeds block_size_ or B_slots exceeds max_slots_");
    }
    cudaStream_t stream = target_->stream();

    int32_t stack_args[80];
    int32_t* h_args = (h_pinned_step_args_ != nullptr) ? h_pinned_step_args_ : stack_args;
    std::memset(h_args, 0, 80 * sizeof(int32_t));
    for (int g = 0; g < B_slots; ++g) {
        out_blocks[g * K_per_slot] = h_anchors[g];
        h_args[g]      = static_cast<int32_t>(h_anchors[g]);
        h_args[48 + g] = static_cast<int32_t>(h_slots[g]);
        h_args[64 + g] = static_cast<int32_t>(h_past_lens[g]);
        for (int j = 0; j < K_per_slot; ++j) {
            const int r = g * K_per_slot + j;
            h_args[16 + r] = static_cast<int32_t>(h_past_lens[g] + j);
            h_args[32 + r] = static_cast<int32_t>(h_slots[g]);
        }
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_step_args_, h_args, 80 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool use_graph = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    const int gkey = (B_slots << 8) | K_per_slot;
    if (use_graph) {
        auto it = batched_graphs_.find(gkey);
        if (it == batched_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_draft_layers(B_slots, K_per_slot, total_B, h_past_lens[0], true, false);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            it = batched_graphs_.emplace(gkey, exec).first;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    } else {
        run_draft_layers(B_slots, K_per_slot, total_B, h_past_lens[0], false, false);
    }

    const int n_pred = B_slots * (K_per_slot - 1);
    int32_t h_arg[32] = {};
    HF_CUDA_CHECK(cudaMemcpyAsync(h_arg, d_argmax_, size_t(n_pred) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int g = 0; g < B_slots; ++g) {
        for (int j = 0; j < K_per_slot - 1; ++j) {
            out_blocks[g * K_per_slot + 1 + j] = h_arg[g * (K_per_slot - 1) + j];
        }
    }
}

void launch_df2_batched_block_attn_test(
    const float* d_q,
    const __half* d_ctx_k,
    const __half* d_ctx_v,
    float* d_partial,
    float* d_out,
    const int32_t* d_group_slots,
    const int32_t* d_group_past_len,
    size_t slot_kv_stride,
    int B_slots, int K_per_slot,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    bool force_ref,
    cudaStream_t stream)
{
    const int total_B = B_slots * K_per_slot;
    if (force_ref || n_kv_heads <= 0 || (n_q_heads / n_kv_heads) != 4 || d_partial == nullptr) {
        const int warps = total_B * n_q_heads;
        mg_df2_block_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
            d_q, d_ctx_k, d_ctx_v, d_out, 0, total_B, n_q_heads, n_kv_heads,
            swa_window, ring_cap, d_group_past_len, K_per_slot, d_group_slots, slot_kv_stride);
        return;
    }
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (K_per_slot <= 16 && std::getenv("NEFON_DF2_NO_WMMA_ATTN") == nullptr) {
        mg_df2_block_attn_b16_gqa4_wmma_gfx11_kernel<<<dim3(n_kv_heads, split_k, B_slots), 128, 0, stream>>>(
            d_q, d_ctx_k, d_ctx_v, d_partial, 0, K_per_slot, n_q_heads, n_kv_heads,
            swa_window, ring_cap, split_k, d_group_past_len, d_group_slots, slot_kv_stride);
        mg_df2_block_attn_combine_kernel<<<dim3(total_B, n_q_heads), 32, 0, stream>>>(
            d_partial, d_out, total_B, n_q_heads, split_k);
        return;
    }
#endif
    const int b_tiles = (K_per_slot + 7) / 8;
    mg_df2_block_attn_b16_gqa4_splitk_kernel<<<dim3(b_tiles, n_kv_heads, split_k * B_slots), 256, 0, stream>>>(
        d_q, d_ctx_k, d_ctx_v, d_partial, 0, K_per_slot, n_q_heads, n_kv_heads,
        swa_window, ring_cap, split_k, d_group_past_len, d_group_slots, slot_kv_stride);
    mg_df2_block_attn_combine_kernel<<<dim3(total_B, n_q_heads), 32, 0, stream>>>(
        d_partial, d_out, total_B, n_q_heads, split_k);
}

void launch_df2_batched_conv_test(
    const float* d_z,
    const float* d_dyn,
    const float* d_base,
    float* d_out,
    int total_B, int group_len, int H, int group_size,
    bool post_add,
    cudaStream_t stream)
{
    if (post_add) {
        mg_df2_conv_post_add_kernel<<<total_B, 256, 0, stream>>>(d_z, d_dyn, d_base, d_out, total_B, H, group_size, group_len);
    } else {
        mg_df2_conv_pre_kernel<<<total_B, 256, 0, stream>>>(d_z, d_dyn, d_base, d_out, total_B, H, group_size, group_len);
    }
}

void launch_df2_conv_post_rmsnorm_test(
    const float* d_z,
    const float* d_dyn,
    const float* d_base,
    float* d_x,
    const float* d_norm_w,
    float* d_out_f32,
    int8_t* d_out_i8,
    float* d_out_scale,
    float* d_out_sum,
    int total_B, int group_len, int H, int group_size,
    float eps, bool per128, int skip_row0,
    cudaStream_t stream)
{
    mg_df2_conv_post_add_rmsnorm_f32_i8_kernel<<<total_B, 256, 0, stream>>>(
        d_z, d_dyn, d_base, d_x, d_norm_w, d_out_f32, d_out_i8, d_out_scale, d_out_sum,
        total_B, H, group_size, group_len, eps, per128, skip_row0);
}

void launch_df2_selector_test(
    const float* d_logits,
    const float* d_sel_feat,
    const void* d_sel_pred, uint32_t pred_type,
    const void* d_sel_succ, uint32_t succ_type,
    const int32_t* d_anchor,
    int32_t* d_ids_out,
    float* d_scores_out,
    int32_t* d_chosen_out,
    int32_t* d_top2_out,
    float* d_lattice_out,
    int n_rows, int vocab_size, int row_stride,
    cudaStream_t stream)
{
    if (n_rows <= 0 || vocab_size < 16) return;
    const int eff_stride = (row_stride > 0) ? row_stride : vocab_size;
    mg_df2_shortlist16_kernel<float><<<n_rows, 256, 0, stream>>>(
        d_logits, n_rows, vocab_size, eff_stride, d_ids_out, d_scores_out);
    mg_df2_selector_choose_kernel<<<1, dim3(32, 16), 0, stream>>>(
        d_anchor, d_ids_out, d_scores_out, d_sel_feat,
        d_sel_pred, pred_type, d_sel_succ, succ_type,
        n_rows, d_chosen_out, d_top2_out);
    if (d_lattice_out != nullptr) {
        mg_df2_selector_links_kernel<<<n_rows, dim3(32, 16), 0, stream>>>(
            d_anchor, d_ids_out, d_scores_out, d_sel_feat,
            d_sel_pred, pred_type, d_sel_succ, succ_type,
            d_lattice_out);
    }
}

} // namespace muse_glimmer
} // namespace hf
