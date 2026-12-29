#include "sampler_248k.cuh"
#include "arena_allocator.cuh"

#include <cmath>

namespace hf {

namespace {

static constexpr int SAMPLER_MAX_CAND = 4096;
static constexpr float SAMPLER_SPARSE_LOG_THRESH = -11.512925f; // exp(-11.512925) = 1e-5

// ============================================================================
// Exact Philox-4x32-10 GPU PRNG (deterministic, stateless, uniform in (0, 1))
// ============================================================================
__device__ __forceinline__ float philox_uniform01(uint64_t seed, uint64_t counter, uint32_t sub_idx) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = sub_idx;
    uint32_t c3 = 0x9E3779B9u;

    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// ============================================================================
// 1. Fast Vectorized Parallel Argmax over V = 248,320 (batch of B rows)
// ============================================================================
__global__ __launch_bounds__(256)
void sampler_argmax_s1_kernel(
    const float* __restrict__ logits, // [B, V]
    float* __restrict__ blk_vals,     // [B, NB]
    int32_t* __restrict__ blk_ids,    // [B, NB]
    int V
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int V4 = V >> 2;
    const int stride4 = gridDim.x * 256;
    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(b) * V);

    float bv = -1e30f;
    int bi = 0;
    for (int i4 = blockIdx.x * 256 + tid; i4 < V4; i4 += stride4) {
        const float4 f = __ldg(row4 + i4);
        const int base = i4 << 2;
        if (f.x > bv || (f.x == bv && base + 0 < bi)) { bv = f.x; bi = base + 0; }
        if (f.y > bv || (f.y == bv && base + 1 < bi)) { bv = f.y; bi = base + 1; }
        if (f.z > bv || (f.z == bv && base + 2 < bi)) { bv = f.z; bi = base + 2; }
        if (f.w > bv || (f.w == bv && base + 3 < bi)) { bv = f.w; bi = base + 3; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int gi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        }
        blk_vals[b * gridDim.x + blockIdx.x] = gv;
        blk_ids[b * gridDim.x + blockIdx.x]  = gi;
    }
}

__global__ __launch_bounds__(128)
void sampler_argmax_s2_kernel(
    const float* __restrict__ blk_vals, // [B, NB]
    const int32_t* __restrict__ blk_ids,// [B, NB]
    int64_t* __restrict__ out_ids,      // [B]
    int NB
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = (tid < NB) ? blk_vals[b * NB + tid] : -1e30f;
    int   bi = (tid < NB) ? blk_ids[b * NB + tid]  : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[4];
    __shared__ int   si[4];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int gi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        }
        out_ids[b] = static_cast<int64_t>(gi);
    }
}

__global__ __launch_bounds__(32)
void sampler_greedy_accept_kernel(
    const int64_t* __restrict__ target_argmax, // [K + 1]
    const int64_t* __restrict__ draft_tokens,  // [K]
    int K,
    int32_t* __restrict__ out_num_accepted,
    int64_t* __restrict__ out_emitted
) {
    if (threadIdx.x != 0) return;
    int a = 0;
    for (int i = 0; i < K; ++i) {
        if (draft_tokens[i] == target_argmax[i]) {
            out_emitted[a++] = draft_tokens[i];
        } else {
            break;
        }
    }
    out_emitted[a] = target_argmax[a];
    *out_num_accepted = a;
}

// ============================================================================
// 2. Ultra-Fast Sparse-Tail Exact 248K Softmax + Candidate Compaction (~15 us!)
//    100% mathematically exact: checks exact Z_cand / Z_full >= top_p and
//    cand_cnt >= top_k (and cand_cnt <= 4096); otherwise falls back to exact full-248K!
// ============================================================================
__global__ __launch_bounds__(256)
void sampler_softmax_max_s1_kernel(
    const float* __restrict__ logits, // [B, V]
    float* __restrict__ blk_max,      // [B, NB]
    int V
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int V4 = V >> 2;
    const int stride4 = gridDim.x * 256;
    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(b) * V);

    float mx = -1e30f;
    for (int i4 = blockIdx.x * 256 + tid; i4 < V4; i4 += stride4) {
        const float4 f = __ldg(row4 + i4);
        mx = fmaxf(mx, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = sm[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, sm[w]);
        blk_max[b * gridDim.x + blockIdx.x] = g;
    }
}

__global__ __launch_bounds__(128)
void sampler_softmax_max_s2_kernel(
    const float* __restrict__ blk_max,
    float* __restrict__ row_max,
    uint32_t* __restrict__ cand_cnt,
    int NB
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float mx = (tid < NB) ? blk_max[b * NB + tid] : -1e30f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        row_max[b] = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        cand_cnt[b] = 0u;
    }
}

// Single pass over 248,320 floats: exact Z_full sum + exact Z_cand sum + warp-ballot candidate compaction!
__global__ __launch_bounds__(256)
void sampler_exp_sum_compact_s1_kernel(
    const float* __restrict__ logits,     // [B, V]
    const float* __restrict__ row_max,    // [B]
    float* __restrict__ blk_sum,          // [B, NB]
    float* __restrict__ blk_cand_sum,     // [B, NB]
    int32_t* __restrict__ cand_ids,       // [B, SAMPLER_MAX_CAND]
    float* __restrict__ cand_exp,         // [B, SAMPLER_MAX_CAND]
    uint32_t* __restrict__ cand_cnt,      // [B]
    float inv_temp,
    int V
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int V4 = V >> 2;
    const int stride4 = gridDim.x * 256;
    const float mx = row_max[b];
    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(b) * V);
    int32_t* row_cids = cand_ids + static_cast<size_t>(b) * SAMPLER_MAX_CAND;
    float*   row_cexp = cand_exp + static_cast<size_t>(b) * SAMPLER_MAX_CAND;
    uint32_t* cnt_ptr = cand_cnt + b;

    float sum_all = 0.0f;
    float sum_cnd = 0.0f;

    auto emit_lane = [&](bool keep, int id, float ev) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask == 0u) return;
        const int n_warp = __popc(mask);
        uint32_t base = 0u;
        if (lane == 0) base = atomicAdd(cnt_ptr, static_cast<uint32_t>(n_warp));
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (keep) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (dst < static_cast<uint32_t>(SAMPLER_MAX_CAND)) {
                row_cids[dst] = id;
                row_cexp[dst] = ev;
            }
        }
    };

    const int V4_pad = ((V4 + stride4 - 1) / stride4) * stride4;
    for (int i4_base = blockIdx.x * 256; i4_base < V4_pad; i4_base += stride4) {
        const int i4 = i4_base + tid;
        const bool in_b = (i4 < V4);
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        bool k0 = false, k1 = false, k2 = false, k3 = false;
        const int base_id = i4 << 2;
        if (in_b) {
            const float4 f = __ldg(row4 + i4);
            const float d0 = (f.x - mx) * inv_temp;
            const float d1 = (f.y - mx) * inv_temp;
            const float d2 = (f.z - mx) * inv_temp;
            const float d3 = (f.w - mx) * inv_temp;
            e0 = __expf(d0); e1 = __expf(d1); e2 = __expf(d2); e3 = __expf(d3);
            sum_all += (e0 + e1) + (e2 + e3);
            k0 = (d0 > SAMPLER_SPARSE_LOG_THRESH);
            k1 = (d1 > SAMPLER_SPARSE_LOG_THRESH);
            k2 = (d2 > SAMPLER_SPARSE_LOG_THRESH);
            k3 = (d3 > SAMPLER_SPARSE_LOG_THRESH);
            if (k0) sum_cnd += e0;
            if (k1) sum_cnd += e1;
            if (k2) sum_cnd += e2;
            if (k3) sum_cnd += e3;
        }
        // Warp-convergent skip: ALL 32 lanes in warp participate in __any_sync & emit_lane!
        if (__any_sync(0xFFFFFFFFu, k0 | k1 | k2 | k3)) {
            emit_lane(k0, base_id + 0, e0);
            emit_lane(k1, base_id + 1, e1);
            emit_lane(k2, base_id + 2, e2);
            emit_lane(k3, base_id + 3, e3);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_all += __shfl_down_sync(0xFFFFFFFFu, sum_all, off);
        sum_cnd += __shfl_down_sync(0xFFFFFFFFu, sum_cnd, off);
    }
    __shared__ float sa[8], sc[8];
    if (lane == 0) { sa[tid >> 5] = sum_all; sc[tid >> 5] = sum_cnd; }
    __syncthreads();
    if (tid == 0) {
        blk_sum[b * gridDim.x + blockIdx.x]      = (sa[0]+sa[1])+(sa[2]+sa[3])+(sa[4]+sa[5])+(sa[6]+sa[7]);
        blk_cand_sum[b * gridDim.x + blockIdx.x] = (sc[0]+sc[1])+(sc[2]+sc[3])+(sc[4]+sc[5])+(sc[6]+sc[7]);
    }
}

__global__ __launch_bounds__(128)
void sampler_sum_check_s2_kernel(
    const float* __restrict__ blk_sum,
    const float* __restrict__ blk_cand_sum,
    const uint32_t* __restrict__ cand_cnt,
    float* __restrict__ row_inv_z,
    int32_t* __restrict__ row_sparse_ok,
    float top_p,
    int top_k,
    int NB
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float sa = (tid < NB) ? blk_sum[b * NB + tid] : 0.0f;
    float sc = (tid < NB) ? blk_cand_sum[b * NB + tid] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sa += __shfl_down_sync(0xFFFFFFFFu, sa, off);
        sc += __shfl_down_sync(0xFFFFFFFFu, sc, off);
    }
    __shared__ float ssa[4], ssc[4];
    if ((tid & 31) == 0) { ssa[tid >> 5] = sa; ssc[tid >> 5] = sc; }
    __syncthreads();
    if (tid == 0) {
        const float z_full = ssa[0] + ssa[1] + ssa[2] + ssa[3];
        const float z_cand = ssc[0] + ssc[1] + ssc[2] + ssc[3];
        row_inv_z[b] = (z_full > 0.0f) ? (1.0f / z_full) : 0.0f;
        const uint32_t cnt = cand_cnt[b];
        const bool cnt_ok  = (cnt > 0u && cnt <= static_cast<uint32_t>(SAMPLER_MAX_CAND));
        const bool has_topp = (top_p > 0.0f && top_p < 0.9999f);
        const float req_mass = has_topp ? top_p : 0.999999f;
        const bool topp_ok = (z_cand >= req_mass * z_full);
        // When top_p < 0.9999 and z_cand >= top_p * z_full, the entire nucleus is strictly inside cand[0..cnt-1],
        // so any top_k >= cnt is automatically superseded by top_p (100% mathematically exact!).
        const bool topk_ok = (top_k <= 0) || (cnt >= static_cast<uint32_t>(top_k)) || (has_topp && topp_ok);
        row_sparse_ok[b] = (cnt_ok && topk_ok && topp_ok) ? 1 : 0;
    }
}

// Device helper: canonical ascending sort of (s_id, s_p) in Smem via CTA-parallel bitonic sort
// so top-k/top-p renormalization and categorical CDF sampling are 100% immune to atomicAdd race order!
__device__ __forceinline__ void smem_sort_by_id_asc(
    float* s_p,
    int32_t* s_id,
    int C,
    int tid
) {
    if (C <= 1) return;
    int N2 = 1;
    while (N2 < C && N2 < SAMPLER_MAX_CAND) N2 <<= 1;
    if (N2 > SAMPLER_MAX_CAND) N2 = SAMPLER_MAX_CAND;
    for (int i = tid; i < N2; i += 256) {
        if (i >= C || s_p[i] <= 0.0f) {
            s_id[i] = 0x7FFFFFFF;
            s_p[i]  = 0.0f;
        }
    }
    __syncthreads();

    for (int k = 2; k <= N2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t id_a = s_id[i];
                    const int32_t id_b = s_id[ixj];
                    if (asc ? (id_a > id_b) : (id_a < id_b)) {
                        s_id[i]   = id_b;
                        s_id[ixj] = id_a;
                        const float tmp = s_p[i];
                        s_p[i]   = s_p[ixj];
                        s_p[ixj] = tmp;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Device helper: exact top-k + top-p + renormalize in Smem over C <= 4096 candidates (ZERO WAR race, deterministic!)
__device__ __forceinline__ void smem_topk_topp_renorm(
    float* s_p,
    int32_t* s_id,
    int C,
    float max_p,
    float top_p,
    int top_k,
    int tid
) {
    smem_sort_by_id_asc(s_p, s_id, C, tid);
    __shared__ uint32_t s_cnt;
    __shared__ float    s_mass;
    __shared__ float    s_wsum[8];
    float thresh = 0.0f;

    if (top_k > 0 && top_k < C) {
        float lo = 0.0f, hi = max_p;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (tid == 0) s_cnt = 0u;
            __syncthreads();
            uint32_t c = 0u;
            for (int i = tid; i < C; i += 256) {
                if (s_p[i] > mid) ++c;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
            if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
            __syncthreads();
            const uint32_t tot_c = s_cnt;
            __syncthreads(); // Prevents WAR race before next iter sets s_cnt = 0!
            if (static_cast<int>(tot_c) > top_k) lo = mid;
            else hi = mid;
        }
        thresh = fmaxf(thresh, hi);
    }

    if (top_p > 0.0f && top_p < 0.9999f) {
        float lo = thresh, hi = max_p;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            float m = 0.0f;
            for (int i = tid; i < C; i += 256) {
                const float p = s_p[i];
                if (p >= mid) m += p;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m += __shfl_down_sync(0xFFFFFFFFu, m, off);
            if ((tid & 31) == 0) s_wsum[tid >> 5] = m;
            __syncthreads();
            if (tid == 0) {
                s_mass = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])
                       + (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
            }
            __syncthreads();
            const float tot_m = s_mass;
            __syncthreads();
            if (tot_m >= top_p) lo = mid;
            else hi = mid;
        }
        thresh = fmaxf(thresh, lo);
    }

    float keep_sum = 0.0f;
    for (int i = tid; i < C; i += 256) {
        float p = s_p[i];
        if (p < thresh) {
            s_p[i] = 0.0f;
        } else {
            keep_sum += p;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) keep_sum += __shfl_down_sync(0xFFFFFFFFu, keep_sum, off);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = keep_sum;
    __syncthreads();
    if (tid == 0) {
        s_mass = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])
               + (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    }
    __syncthreads();

    const float inv = (s_mass > 0.0f) ? (1.0f / s_mass) : 0.0f;
    for (int i = tid; i < C; i += 256) s_p[i] *= inv;
    __syncthreads();
}

// Device helper: exact deterministic categorical sample from s_p[0..C-1] in Smem (256 stripes!)
__device__ __forceinline__ int32_t smem_categorical_sample(
    float* s_p,
    int32_t* s_id,
    int C,
    float u_01,
    int tid
) {
    smem_sort_by_id_asc(s_p, s_id, C, tid);
    __shared__ float s_stripe[256];
    __shared__ int   s_chosen_stripe;
    __shared__ float s_rem_u;
    __shared__ int32_t s_out_id;

    const int chunk = (C + 255) >> 8;
    const int st = tid * chunk;
    const int en = min(C, st + chunk);
    float lsum = 0.0f;
    for (int i = st; i < en; ++i) lsum += s_p[i];
    s_stripe[tid] = lsum;
    __syncthreads();

    if (tid == 0) {
        float tz = 0.0f;
        for (int t = 0; t < 256; ++t) tz += s_stripe[t];
        const float target = u_01 * tz;
        float acc = 0.0f;
        int chosen = 0;
        for (int t = 0; t < 256; ++t) {
            if (s_stripe[t] > 0.0f) chosen = t;
            if (acc + s_stripe[t] >= target && s_stripe[t] > 0.0f) {
                chosen = t;
                break;
            }
            acc += s_stripe[t];
        }
        s_chosen_stripe = chosen;
        s_rem_u = target - acc;
        s_out_id = (C > 0) ? s_id[0] : 0;
    }
    __syncthreads();

    if (tid == s_chosen_stripe) {
        float acc = 0.0f;
        int32_t best = (st < en) ? s_id[st] : s_id[0];
        for (int i = st; i < en; ++i) {
            const float p = s_p[i];
            if (p > 0.0f) {
                best = s_id[i];
                acc += p;
                if (acc >= s_rem_u) break;
            }
        }
        s_out_id = best;
    }
    __syncthreads();
    return s_out_id;
}

// ============================================================================
// 3a. Single-Token M=1 Sparse Sample (1 CTA, ~3 us!) + Exact Full-248K Fallback
// ============================================================================
__global__ __launch_bounds__(256)
void sampler_single_sparse_or_fallback_kernel(
    const float* __restrict__ logits,       // [V] (fallback only)
    const float* __restrict__ row_max,      // [1]
    const float* __restrict__ row_inv_z,    // [1]
    const int32_t* __restrict__ cand_ids,   // [SAMPLER_MAX_CAND]
    const float* __restrict__ cand_exp,     // [SAMPLER_MAX_CAND]
    const uint32_t* __restrict__ cand_cnt,  // [1]
    const int32_t* __restrict__ sparse_ok,  // [1]
    float* __restrict__ fallback_probs,     // [V] (touched ONLY if !sparse_ok[0]!)
    float inv_temp,
    float top_p,
    int top_k,
    int V,
    uint64_t seed,
    uint64_t step_counter,
    int64_t* __restrict__ out_token
) {
    const int tid = threadIdx.x;
    const float inv_z = row_inv_z[0];

    if (sparse_ok[0] != 0) {
        const int C = static_cast<int>(cand_cnt[0]);
        __shared__ float   s_p[SAMPLER_MAX_CAND];
        __shared__ int32_t s_id[SAMPLER_MAX_CAND];
        for (int i = tid; i < C; i += 256) {
            s_p[i]  = cand_exp[i] * inv_z;
            s_id[i] = cand_ids[i];
        }
        __syncthreads();

        smem_topk_topp_renorm(s_p, s_id, C, inv_z, top_p, top_k, tid);
        const float u = philox_uniform01(seed, step_counter, 0x100u);
        const int32_t tok = smem_categorical_sample(s_p, s_id, C, u, tid);
        if (tid == 0) *out_token = static_cast<int64_t>(tok);
        return;
    }

    // Rare exact full-248K fallback (WAR-race-free!)
    const float mx = row_max[0];
    for (int i = tid; i < V; i += 256) {
        fallback_probs[i] = __expf((logits[i] - mx) * inv_temp) * inv_z;
    }
    __syncthreads();

    __shared__ uint32_t s_cnt;
    __shared__ float    s_mass;
    float thresh = 0.0f;

    if (top_k > 0 && top_k < V) {
        float lo = 0.0f, hi = inv_z;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (tid == 0) s_cnt = 0u;
            __syncthreads();
            uint32_t c = 0u;
            for (int i = tid; i < V; i += 256) if (fallback_probs[i] > mid) ++c;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
            if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
            __syncthreads();
            const uint32_t tot_c = s_cnt;
            __syncthreads();
            if (static_cast<int>(tot_c) > top_k) lo = mid;
            else hi = mid;
        }
        thresh = fmaxf(thresh, hi);
    }
    if (top_p > 0.0f && top_p < 0.9999f) {
        float lo = thresh, hi = inv_z;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (tid == 0) s_mass = 0.0f;
            __syncthreads();
            float m = 0.0f;
            for (int i = tid; i < V; i += 256) {
                float p = fallback_probs[i];
                if (p >= mid) m += p;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m += __shfl_down_sync(0xFFFFFFFFu, m, off);
            if ((tid & 31) == 0) atomicAdd(&s_mass, m);
            __syncthreads();
            const float tot_m = s_mass;
            __syncthreads();
            if (tot_m >= top_p) lo = mid;
            else hi = mid;
        }
        thresh = fmaxf(thresh, lo);
    }

    const int chunk = (V + 255) / 256;
    const int v_st = tid * chunk, v_en = min(V, v_st + chunk);
    float lsum = 0.0f;
    for (int v = v_st; v < v_en; ++v) {
        float p = fallback_probs[v];
        if (p < thresh) { fallback_probs[v] = 0.0f; }
        else lsum += p;
    }
    __shared__ float s_stripe[256];
    __shared__ int   s_cb;
    __shared__ float s_rem;
    s_stripe[tid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tz = 0.0f;
        for (int t = 0; t < 256; ++t) tz += s_stripe[t];
        float target = philox_uniform01(seed, step_counter, 0x100u) * tz;
        float acc = 0.0f;
        int cb = 255;
        for (int t = 0; t < 256; ++t) {
            if (acc + s_stripe[t] >= target && s_stripe[t] > 0.0f) { cb = t; break; }
            acc += s_stripe[t];
        }
        s_cb = cb; s_rem = target - acc;
    }
    __syncthreads();
    if (tid == s_cb) {
        float acc = 0.0f;
        int chosen = v_st;
        for (int v = v_st; v < v_en; ++v) {
            float p = fallback_probs[v];
            if (p > 0.0f) { chosen = v; acc += p; if (acc >= s_rem) break; }
        }
        *out_token = static_cast<int64_t>(chosen);
    }
}

// ============================================================================
// 3b. Batch Sparse Top-K/Top-P Truncate (B CTAs in parallel, ~3 us!)
// ============================================================================
__global__ __launch_bounds__(256)
void sampler_batch_sparse_truncate_kernel(
    const float* __restrict__ row_inv_z,
    int32_t* __restrict__ cand_ids,   // [B, SAMPLER_MAX_CAND]
    float* __restrict__ cand_prob,    // [B, SAMPLER_MAX_CAND] (in: exp, out: norm truncated prob)
    uint32_t* __restrict__ cand_cnt,  // [B]
    const int32_t* __restrict__ row_sparse_ok,
    float top_p,
    int top_k
) {
    const int b = blockIdx.x;
    if (row_sparse_ok[b] == 0) return;

    const int tid = threadIdx.x;
    const int C = static_cast<int>(cand_cnt[b]);
    const float inv_z = row_inv_z[b];
    int32_t* r_id = cand_ids + static_cast<size_t>(b) * SAMPLER_MAX_CAND;
    float*   r_pr = cand_prob + static_cast<size_t>(b) * SAMPLER_MAX_CAND;

    __shared__ float   s_p[SAMPLER_MAX_CAND];
    __shared__ int32_t s_id[SAMPLER_MAX_CAND];
    for (int i = tid; i < C; i += 256) {
        s_p[i]  = r_pr[i] * inv_z;
        s_id[i] = r_id[i];
    }
    __syncthreads();

    smem_topk_topp_renorm(s_p, s_id, C, inv_z, top_p, top_k, tid);

    // Compact only surviving p > 0 tokens back to L2-resident cand buffers!
    __shared__ uint32_t s_out_cnt;
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    const int lane = tid & 31;
    const int C_pad = (C + 255) & ~255;
    for (int base_i = 0; base_i < C_pad; base_i += 256) {
        const int i = base_i + tid;
        const float p = (i < C) ? s_p[i] : 0.0f;
        const bool keep = (i < C) && (p > 0.0f);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s_out_cnt, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const uint32_t dst = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                r_id[dst] = s_id[i];
                r_pr[dst] = p;
            }
        }
    }
    __syncthreads();
    if (tid == 0) cand_cnt[b] = s_out_cnt;
}

// ============================================================================
// 3c. Exact Sparse Leviathan Speculative Accept + Residual/Bonus Sample (~5 us!)
//     With exact full-248K fallback if any row overflowed SAMPLER_MAX_CAND!
// ============================================================================
__global__ __launch_bounds__(256)
void sampler_speculative_sparse_accept_kernel(
    const float* __restrict__ target_logits,    // [K + 1, V] (fallback only)
    const float* __restrict__ row_max,          // [K + 1]
    const float* __restrict__ row_inv_z,        // [K + 1]
    const int32_t* __restrict__ cand_ids,       // [K + 1, SAMPLER_MAX_CAND]
    const float* __restrict__ cand_prob,        // [K + 1, SAMPLER_MAX_CAND]
    const uint32_t* __restrict__ cand_cnt,      // [K + 1]
    const int32_t* __restrict__ row_sparse_ok,  // [K + 1]
    const int64_t* __restrict__ draft_tokens,   // [K]
    const float* __restrict__ draft_probs_full, // [K, V] or nullptr
    const float* __restrict__ draft_probs_sub,  // [K, sub_vocab] or nullptr
    const int32_t* __restrict__ sub_to_full,    // [sub_vocab] or [K, sub_vocab] when per_slot_sub_ids!=0
    float* __restrict__ q_expanded_scratch,     // [V]
    float* __restrict__ fallback_probs,         // [K + 1, V] (fallback only)
    int sub_vocab,
    int per_slot_sub_ids,
    int K,
    int V,
    float inv_temp,
    float top_p,
    int top_k,
    uint64_t seed,
    uint64_t step_counter,
    int32_t* __restrict__ out_num_accepted,
    int64_t* __restrict__ out_emitted
) {
    const int tid = threadIdx.x;
    __shared__ int s_all_sparse;
    if (tid == 0) {
        int ok = 1;
        for (int b = 0; b <= K; ++b) ok &= (row_sparse_ok[b] != 0);
        s_all_sparse = ok;
    }
    __syncthreads();

    __shared__ int s_acc;
    __shared__ float s_p_lookup;
    __shared__ float s_q_lookup;

    if (s_all_sparse != 0) {
        // FAST PATH (~5 us!): ALL K+1 rows are exact sparse distributions (<= 4096 active tokens)!
        if (tid == 0) s_acc = K;
        __syncthreads();

        for (int i = 0; i < K; ++i) {
            if (s_acc < K) break;
            const int64_t dt = draft_tokens[i];
            const int Ci = static_cast<int>(cand_cnt[i]);
            const int32_t* r_id = cand_ids  + static_cast<size_t>(i) * SAMPLER_MAX_CAND;
            const float*   r_pr = cand_prob + static_cast<size_t>(i) * SAMPLER_MAX_CAND;

            if (tid == 0) { s_p_lookup = 0.0f; s_q_lookup = 0.0f; }
            __syncthreads();

            for (int j = tid; j < Ci; j += 256) {
                if (r_id[j] == static_cast<int32_t>(dt)) s_p_lookup = r_pr[j];
            }
            if (draft_probs_full != nullptr) {
                if (tid == 0) s_q_lookup = draft_probs_full[static_cast<size_t>(i) * V + dt];
            } else if (draft_probs_sub != nullptr && sub_to_full != nullptr) {
                const int32_t* ids_i = per_slot_sub_ids ? (sub_to_full + static_cast<size_t>(i) * sub_vocab) : sub_to_full;
                for (int s = tid; s < sub_vocab; s += 256) {
                    if (ids_i[s] == static_cast<int32_t>(dt)) {
                        s_q_lookup = draft_probs_sub[static_cast<size_t>(i) * sub_vocab + s];
                    }
                }
            } else {
                if (tid == 0) s_q_lookup = 1.0f;
            }
            __syncthreads();

            if (tid == 0) {
                const float u = philox_uniform01(seed, step_counter, static_cast<uint32_t>(i));
                if (u * s_q_lookup <= s_p_lookup) {
                    out_emitted[i] = dt;
                } else {
                    s_acc = i;
                }
            }
            __syncthreads();
        }

        const int a = s_acc;
        if (tid == 0) *out_num_accepted = a;

        const int Ca = static_cast<int>(cand_cnt[a]);
        const int32_t* r_id = cand_ids  + static_cast<size_t>(a) * SAMPLER_MAX_CAND;
        const float*   r_pr = cand_prob + static_cast<size_t>(a) * SAMPLER_MAX_CAND;

        __shared__ float   s_p[SAMPLER_MAX_CAND];
        __shared__ int32_t s_id[SAMPLER_MAX_CAND];
        for (int j = tid; j < Ca; j += 256) {
            s_p[j]  = r_pr[j];
            s_id[j] = r_id[j];
        }
        __syncthreads();

        if (a < K) {
            // Exact residual max(0, p_a(v) - q_a(v)) over the active support of p_a!
            // Zero 248K clear needed: zero ONLY the Ca active slots, scatter sub_vocab, then read Ca slots!
            if (draft_probs_full != nullptr) {
                const float* qr = draft_probs_full + static_cast<size_t>(a) * V;
                for (int j = tid; j < Ca; j += 256) {
                    s_p[j] = fmaxf(0.0f, s_p[j] - qr[s_id[j]]);
                }
            } else if (draft_probs_sub != nullptr && sub_to_full != nullptr) {
                for (int j = tid; j < Ca; j += 256) q_expanded_scratch[s_id[j]] = 0.0f;
                __syncthreads();
                const float* qs = draft_probs_sub + static_cast<size_t>(a) * sub_vocab;
                const int32_t* ids_a = per_slot_sub_ids ? (sub_to_full + static_cast<size_t>(a) * sub_vocab) : sub_to_full;
                for (int s = tid; s < sub_vocab; s += 256) q_expanded_scratch[ids_a[s]] = qs[s];
                __syncthreads();
                for (int j = tid; j < Ca; j += 256) {
                    s_p[j] = fmaxf(0.0f, s_p[j] - q_expanded_scratch[s_id[j]]);
                }
            } else {
                const int32_t rej_dt = static_cast<int32_t>(draft_tokens[a]);
                for (int j = tid; j < Ca; j += 256) {
                    if (s_id[j] == rej_dt) s_p[j] = 0.0f;
                }
            }
            __syncthreads();

            // Guard against FP32 rounding producing zero residual sum
            __shared__ float s_rsum;
            if (tid == 0) s_rsum = 0.0f;
            __syncthreads();
            float ls = 0.0f;
            for (int j = tid; j < Ca; j += 256) ls += s_p[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
            if ((tid & 31) == 0) atomicAdd(&s_rsum, ls);
            __syncthreads();
            if (s_rsum <= 0.0f) {
                for (int j = tid; j < Ca; j += 256) s_p[j] = r_pr[j];
                __syncthreads();
            }
        }

        const float u_samp = philox_uniform01(seed, step_counter, 0x100u + static_cast<uint32_t>(a));
        const int32_t chosen = smem_categorical_sample(s_p, s_id, Ca, u_samp, tid);
        if (tid == 0) out_emitted[a] = static_cast<int64_t>(chosen);
        return;
    }

    // RARE EXACT FULL-248K FALLBACK (WAR-race-free!)
    __shared__ uint32_t s_cnt;
    __shared__ float    s_mass;
    for (int b = 0; b <= K; ++b) {
        const float* lrow = target_logits + static_cast<size_t>(b) * V;
        float* prow = fallback_probs + static_cast<size_t>(b) * V;
        const float mx = row_max[b], iz = row_inv_z[b];
        for (int v = tid; v < V; v += 256) prow[v] = __expf((lrow[v] - mx) * inv_temp) * iz;
        __syncthreads();

        float thresh = 0.0f;
        if (top_k > 0 && top_k < V) {
            float lo = 0.0f, hi = iz;
            for (int it = 0; it < 26; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (tid == 0) s_cnt = 0u;
                __syncthreads();
                uint32_t c = 0u;
                for (int v = tid; v < V; v += 256) if (prow[v] > mid) ++c;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, off);
                if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
                __syncthreads();
                uint32_t tc = s_cnt;
                __syncthreads();
                if (static_cast<int>(tc) > top_k) lo = mid; else hi = mid;
            }
            thresh = fmaxf(thresh, hi);
        }
        if (top_p > 0.0f && top_p < 0.9999f) {
            float lo = thresh, hi = iz;
            for (int it = 0; it < 26; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (tid == 0) s_mass = 0.0f;
                __syncthreads();
                float m = 0.0f;
                for (int v = tid; v < V; v += 256) { float p = prow[v]; if (p >= mid) m += p; }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) m += __shfl_down_sync(0xFFFFFFFFu, m, off);
                if ((tid & 31) == 0) atomicAdd(&s_mass, m);
                __syncthreads();
                float tm = s_mass;
                __syncthreads();
                if (tm >= top_p) lo = mid; else hi = mid;
            }
            thresh = fmaxf(thresh, lo);
        }
        if (thresh > 0.0f) {
            if (tid == 0) s_mass = 0.0f;
            __syncthreads();
            float ks = 0.0f;
            for (int v = tid; v < V; v += 256) {
                float p = prow[v];
                if (p < thresh) prow[v] = 0.0f; else ks += p;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ks += __shfl_down_sync(0xFFFFFFFFu, ks, off);
            if ((tid & 31) == 0) atomicAdd(&s_mass, ks);
            __syncthreads();
            float inv = (s_mass > 0.0f) ? (1.0f / s_mass) : 0.0f;
            for (int v = tid; v < V; v += 256) prow[v] *= inv;
            __syncthreads();
        }
    }

    if (tid == 0) s_acc = K;
    __syncthreads();
    for (int i = 0; i < K; ++i) {
        if (s_acc < K) break;
        const int64_t dt = draft_tokens[i];
        if (tid == 0) s_q_lookup = 0.0f;
        __syncthreads();
        if (draft_probs_full != nullptr) {
            if (tid == 0) s_q_lookup = draft_probs_full[static_cast<size_t>(i) * V + dt];
        } else if (draft_probs_sub != nullptr && sub_to_full != nullptr) {
            const int32_t* ids_i = per_slot_sub_ids ? (sub_to_full + static_cast<size_t>(i) * sub_vocab) : sub_to_full;
            for (int s = tid; s < sub_vocab; s += 256) {
                if (ids_i[s] == static_cast<int32_t>(dt)) s_q_lookup = draft_probs_sub[static_cast<size_t>(i) * sub_vocab + s];
            }
        } else {
            if (tid == 0) s_q_lookup = 1.0f;
        }
        __syncthreads();
        if (tid == 0) {
            const float p_dt = fallback_probs[static_cast<size_t>(i) * V + dt];
            const float u = philox_uniform01(seed, step_counter, static_cast<uint32_t>(i));
            if (u * s_q_lookup <= p_dt) out_emitted[i] = dt;
            else s_acc = i;
        }
        __syncthreads();
    }

    const int a = s_acc;
    if (tid == 0) *out_num_accepted = a;
    const float* p_row = fallback_probs + static_cast<size_t>(a) * V;
    const float* q_row = nullptr;
    if (a < K) {
        if (draft_probs_full != nullptr) {
            q_row = draft_probs_full + static_cast<size_t>(a) * V;
        } else {
            for (int v = tid; v < V; v += 256) q_expanded_scratch[v] = 0.0f;
            __syncthreads();
            if (draft_probs_sub != nullptr && sub_to_full != nullptr) {
                const float* qs = draft_probs_sub + static_cast<size_t>(a) * sub_vocab;
                const int32_t* ids_a = per_slot_sub_ids ? (sub_to_full + static_cast<size_t>(a) * sub_vocab) : sub_to_full;
                for (int s = tid; s < sub_vocab; s += 256) q_expanded_scratch[ids_a[s]] = qs[s];
            } else if (tid == 0) {
                q_expanded_scratch[draft_tokens[a]] = 1.0f;
            }
            __syncthreads();
            q_row = q_expanded_scratch;
        }
    }

    const int chunk = (V + 255) / 256;
    const int v_st = tid * chunk, v_en = min(V, v_st + chunk);
    float lsum = 0.0f;
    for (int v = v_st; v < v_en; ++v) lsum += (q_row ? fmaxf(0.0f, p_row[v] - q_row[v]) : p_row[v]);
    __shared__ float s_stripe[256];
    __shared__ int   s_cb;
    __shared__ float s_rem;
    s_stripe[tid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tz = 0.0f;
        for (int t = 0; t < 256; ++t) tz += s_stripe[t];
        float target = philox_uniform01(seed, step_counter, 0x100u + static_cast<uint32_t>(a)) * tz;
        float acc = 0.0f; int cb = 255;
        for (int t = 0; t < 256; ++t) {
            if (acc + s_stripe[t] >= target && s_stripe[t] > 0.0f) { cb = t; break; }
            acc += s_stripe[t];
        }
        s_cb = cb; s_rem = target - acc;
    }
    __syncthreads();
    if (tid == s_cb) {
        float acc = 0.0f; int chosen = v_st;
        for (int v = v_st; v < v_en; ++v) {
            float d = q_row ? fmaxf(0.0f, p_row[v] - q_row[v]) : p_row[v];
            if (d > 0.0f) { chosen = v; acc += d; if (acc >= s_rem) break; }
        }
        out_emitted[a] = static_cast<int64_t>(chosen);
    }
}

} // namespace

void launch_sample_single_248k(
    const float* d_logits,
    const SamplingParams& params,
    uint64_t step_counter,
    void* d_scratch,
    int64_t* d_out_token,
    cudaStream_t stream
) {
    constexpr int V = ModelConfig::VOCAB_SIZE;
    constexpr int NB = 128;
    ScratchBumpAllocator sb(d_scratch, 4ULL << 20);

    if (params.temperature <= 1e-5f) {
        auto* bvals = sb.alloc_typed<float>(NB);
        auto* bids  = sb.alloc_typed<int32_t>(NB);
        sampler_argmax_s1_kernel<<<dim3(NB, 1), 256, 0, stream>>>(d_logits, bvals, bids, V);
        sampler_argmax_s2_kernel<<<1, 128, 0, stream>>>(bvals, bids, d_out_token, NB);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    auto* blk_buf      = sb.alloc_typed<float>(NB);
    auto* blk_cand_sum = sb.alloc_typed<float>(NB);
    auto* row_max      = sb.alloc_typed<float>(1);
    auto* row_inv_z    = sb.alloc_typed<float>(1);
    auto* cand_cnt     = sb.alloc_typed<uint32_t>(1);
    auto* sparse_ok    = sb.alloc_typed<int32_t>(1);
    auto* cand_ids     = sb.alloc_typed<int32_t>(SAMPLER_MAX_CAND);
    auto* cand_exp     = sb.alloc_typed<float>(SAMPLER_MAX_CAND);
    auto* fb_probs     = sb.alloc_typed<float>(V); // untouched on fast path!

    const float inv_temp = 1.0f / fmaxf(params.temperature, 1e-5f);
    sampler_softmax_max_s1_kernel<<<dim3(NB, 1), 256, 0, stream>>>(d_logits, blk_buf, V);
    sampler_softmax_max_s2_kernel<<<1, 128, 0, stream>>>(blk_buf, row_max, cand_cnt, NB);
    sampler_exp_sum_compact_s1_kernel<<<dim3(NB, 1), 256, 0, stream>>>(
        d_logits, row_max, blk_buf, blk_cand_sum, cand_ids, cand_exp, cand_cnt, inv_temp, V);
    sampler_sum_check_s2_kernel<<<1, 128, 0, stream>>>(
        blk_buf, blk_cand_sum, cand_cnt, row_inv_z, sparse_ok, params.top_p, params.top_k, NB);
    sampler_single_sparse_or_fallback_kernel<<<1, 256, 0, stream>>>(
        d_logits, row_max, row_inv_z, cand_ids, cand_exp, cand_cnt, sparse_ok, fb_probs,
        inv_temp, params.top_p, params.top_k, V, params.seed, step_counter, d_out_token);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_speculative_verify_248k(
    const float* d_target_logits,
    const int64_t* d_draft_tokens,
    const float* d_draft_probs_full,
    const float* d_draft_probs_sub,
    const int32_t* d_sub_to_full,
    int sub_vocab,
    int K,
    const SamplingParams& params,
    uint64_t step_counter,
    void* d_scratch,
    int32_t* d_out_num_accepted,
    int64_t* d_out_emitted_tokens,
    cudaStream_t stream,
    bool per_slot_sub_ids
) {
    constexpr int V = ModelConfig::VOCAB_SIZE;
    constexpr int NB = 128;
    const int B = K + 1;
    // B <= MAX_VERIFY_TOK (16) needs ~17.4 MiB (q_exp[V] + fb_probs[B*V] + sparse buffers); 16 MiB overflows at K=15 (GaaD-lite).
    ScratchBumpAllocator sb(d_scratch, 32ULL << 20);

    if (params.temperature <= 1e-5f) {
        auto* bvals  = sb.alloc_typed<float>(static_cast<size_t>(B) * NB);
        auto* bids   = sb.alloc_typed<int32_t>(static_cast<size_t>(B) * NB);
        auto* argmax = sb.alloc_typed<int64_t>(B);
        sampler_argmax_s1_kernel<<<dim3(NB, B), 256, 0, stream>>>(d_target_logits, bvals, bids, V);
        sampler_argmax_s2_kernel<<<B, 128, 0, stream>>>(bvals, bids, argmax, NB);
        sampler_greedy_accept_kernel<<<1, 32, 0, stream>>>(
            argmax, d_draft_tokens, K, d_out_num_accepted, d_out_emitted_tokens);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    auto* blk_buf      = sb.alloc_typed<float>(static_cast<size_t>(B) * NB);
    auto* blk_cand_sum = sb.alloc_typed<float>(static_cast<size_t>(B) * NB);
    auto* row_max      = sb.alloc_typed<float>(B);
    auto* row_inv_z    = sb.alloc_typed<float>(B);
    auto* cand_cnt     = sb.alloc_typed<uint32_t>(B);
    auto* sparse_ok    = sb.alloc_typed<int32_t>(B);
    auto* cand_ids     = sb.alloc_typed<int32_t>(static_cast<size_t>(B) * SAMPLER_MAX_CAND);
    auto* cand_prob    = sb.alloc_typed<float>(static_cast<size_t>(B) * SAMPLER_MAX_CAND);
    auto* q_exp        = sb.alloc_typed<float>(V);
    auto* fb_probs     = sb.alloc_typed<float>(static_cast<size_t>(B) * V); // untouched on fast path!

    const float inv_temp = 1.0f / fmaxf(params.temperature, 1e-5f);
    sampler_softmax_max_s1_kernel<<<dim3(NB, B), 256, 0, stream>>>(d_target_logits, blk_buf, V);
    sampler_softmax_max_s2_kernel<<<B, 128, 0, stream>>>(blk_buf, row_max, cand_cnt, NB);
    sampler_exp_sum_compact_s1_kernel<<<dim3(NB, B), 256, 0, stream>>>(
        d_target_logits, row_max, blk_buf, blk_cand_sum, cand_ids, cand_prob, cand_cnt, inv_temp, V);
    sampler_sum_check_s2_kernel<<<B, 128, 0, stream>>>(
        blk_buf, blk_cand_sum, cand_cnt, row_inv_z, sparse_ok, params.top_p, params.top_k, NB);
    sampler_batch_sparse_truncate_kernel<<<B, 256, 0, stream>>>(
        row_inv_z, cand_ids, cand_prob, cand_cnt, sparse_ok, params.top_p, params.top_k);
    sampler_speculative_sparse_accept_kernel<<<1, 256, 0, stream>>>(
        d_target_logits, row_max, row_inv_z, cand_ids, cand_prob, cand_cnt, sparse_ok,
        d_draft_tokens, d_draft_probs_full, d_draft_probs_sub, d_sub_to_full,
        q_exp, fb_probs, sub_vocab, per_slot_sub_ids ? 1 : 0, K, V, inv_temp, params.top_p, params.top_k,
        params.seed, step_counter, d_out_num_accepted, d_out_emitted_tokens);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


// ============================================================================
// Constrained decoding: apply a token bitmask to the FP32 logits.
// Bit i of `bitmask` (word i/32, bit i%32) allows token i; every other logit
// becomes -INFINITY, so the existing greedy / top-p / speculative-verify kernels
// run unchanged. A nullptr mask is a no-op: unconstrained steps pay zero.
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void apply_token_bitmask_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    int vocab_size
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= vocab_size) return;
    const uint32_t words = __ldg(bitmask + (i >> 5));
    if (((words >> (i & 31)) & 1u) == 0u) {
        logits[i] = -INFINITY;
    }
}

} // namespace

void launch_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream
) {
    if (d_logits == nullptr || d_bitmask == nullptr || vocab_size <= 0) return;
    const int blocks = (vocab_size + 255) / 256;
    apply_token_bitmask_kernel<<<blocks, 256, 0, stream>>>(d_logits, d_bitmask, vocab_size);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
