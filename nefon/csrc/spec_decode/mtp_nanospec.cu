#include "mtp_nanospec.cuh"
#include "model_weights.cuh"
#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hf {

namespace {

static constexpr float NANOSPEC_NEG_INF = -3.402823466e+38f;
static constexpr int   NANOSPEC_MAX_SMEM_K = 4096; // 16 KiB float / 4 KiB int4 static __shared__

__device__ __forceinline__ int nanospec_clamp_i8(int q) {
    return (q < -127) ? -127 : ((q > 127) ? 127 : q);
}

__device__ __forceinline__ uint32_t nanospec_pack4_i8(int q0, int q1, int q2, int q3) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Symmetric per-row FP16 -> INT8 quantizer (scale = amax / 127.0f).
// Grid: num_rows CTAs, Block: 256 threads (8 Wave32 warps), static __shared__ = 32 B.
__global__ __launch_bounds__(256)
void nanospec_quantize_rows_f16_to_i8_kernel(
    const half* __restrict__ src_f16, // [num_rows, K]
    int8_t* __restrict__ dst_i8,      // [num_rows, K]
    float* __restrict__ dst_scales,   // [num_rows]
    int K
) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3; // K is a multiple of 128 -> exact multiple of 8

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_f16 + static_cast<size_t>(row) * K);
    uint2*       dst_u2 = reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(row) * K);

    float amax = 0.0f;
    for (int i8 = tid; i8 < K8; i8 += 256) {
        const uint4 v = __ldg(src_u4 + i8);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = s_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, s_max[w]);
        }
        s_max[0] = gmax;
    }
    __syncthreads();

    const float gmax = s_max[0];
    const float sc   = (gmax > 1e-12f) ? (gmax / 127.0f) : 0.0f;
    const float inv  = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) {
        dst_scales[row] = sc;
    }

    for (int i8 = tid; i8 < K8; i8 += 256) {
        const uint4 v = __ldg(src_u4 + i8);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        const int q0 = nanospec_clamp_i8(__float2int_rn(f0.x * inv));
        const int q1 = nanospec_clamp_i8(__float2int_rn(f0.y * inv));
        const int q2 = nanospec_clamp_i8(__float2int_rn(f1.x * inv));
        const int q3 = nanospec_clamp_i8(__float2int_rn(f1.y * inv));
        const int q4 = nanospec_clamp_i8(__float2int_rn(f2.x * inv));
        const int q5 = nanospec_clamp_i8(__float2int_rn(f2.y * inv));
        const int q6 = nanospec_clamp_i8(__float2int_rn(f3.x * inv));
        const int q7 = nanospec_clamp_i8(__float2int_rn(f3.y * inv));
        uint2 out_v;
        out_v.x = nanospec_pack4_i8(q0, q1, q2, q3);
        out_v.y = nanospec_pack4_i8(q4, q5, q6, q7);
        dst_u2[i8] = out_v;
    }
}

// Stage 0: Fused suh * x -> WHT-128 -> symmetric per-vector INT8 activation quantization.
// Grid: 1 CTA, Block: 256 threads (8 Wave32 warps), static __shared__ = 16,416 B (<= 48 KiB).
__global__ __launch_bounds__(256)
void nanospec_rotate_quant_x_kernel(
    const half* __restrict__ x_f16,  // [K]
    const half* __restrict__ suh,    // [K]
    int8_t* __restrict__ d_x_i8,     // [K]
    float* __restrict__ d_x_scale,   // [1]
    int K
) {
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int k_blocks = K >> 7;
    const bool use_smem = (K <= NANOSPEC_MAX_SMEM_K);

    __shared__ float s_xrot[NANOSPEC_MAX_SMEM_K]; // 16 KiB
    __shared__ float s_red[8];                    // 32 B

    float amax = 0.0f;
    for (int kb = warp; kb < k_blocks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_f16 + col));
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
        const half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x),
                                 *reinterpret_cast<const half2*>(&sv.x));
        const half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y),
                                 *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p0), v1 = __high2float(p0);
        float v2 = __low2float(p1), v3 = __high2float(p1);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        if (use_smem) {
            s_xrot[col + 0] = v0;
            s_xrot[col + 1] = v1;
            s_xrot[col + 2] = v2;
            s_xrot[col + 3] = v3;
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0) s_red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, s_red[w]);
        }
        s_red[0] = gmax;
    }
    __syncthreads();

    const float gmax    = s_red[0];
    const float x_scale = (gmax > 1e-12f) ? (gmax / 127.0f) : 0.0f;
    const float x_inv   = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) {
        *d_x_scale = x_scale;
    }

    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(d_x_i8);
    if (use_smem) {
        const int K4 = K >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            const int col = i4 << 2;
            const int q0 = nanospec_clamp_i8(__float2int_rn(s_xrot[col + 0] * x_inv));
            const int q1 = nanospec_clamp_i8(__float2int_rn(s_xrot[col + 1] * x_inv));
            const int q2 = nanospec_clamp_i8(__float2int_rn(s_xrot[col + 2] * x_inv));
            const int q3 = nanospec_clamp_i8(__float2int_rn(s_xrot[col + 3] * x_inv));
            dst_u32[i4] = nanospec_pack4_i8(q0, q1, q2, q3);
        }
    } else {
        for (int kb = warp; kb < k_blocks; kb += 8) {
            const int col = (kb << 7) + (lane << 2);
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_f16 + col));
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + col));
            const half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&xv.x),
                                     *reinterpret_cast<const half2*>(&sv.x));
            const half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&xv.y),
                                     *reinterpret_cast<const half2*>(&sv.y));
            float v0 = __low2float(p0), v1 = __high2float(p0);
            float v2 = __low2float(p1), v3 = __high2float(p1);
            wht128_warp_f32(v0, v1, v2, v3, lane);
            const int q0 = nanospec_clamp_i8(__float2int_rn(v0 * x_inv));
            const int q1 = nanospec_clamp_i8(__float2int_rn(v1 * x_inv));
            const int q2 = nanospec_clamp_i8(__float2int_rn(v2 * x_inv));
            const int q3 = nanospec_clamp_i8(__float2int_rn(v3 * x_inv));
            dst_u32[col >> 2] = nanospec_pack4_i8(q0, q1, q2, q3);
        }
    }
}

// Stage 1: Portable INT8 __dp4a GEMV over active_count rows + Fused Tile Argmax
//          mapping active slot -> global token ID.
// Grid: (active_count + 15) / 16 CTAs (8 warps x 2 rows/warp = 16 rows/CTA).
// Block: 256 threads (8 Wave32 warps), static __shared__ = 4,160 B (<= 48 KiB).
__global__ __launch_bounds__(256)
void nanospec_gemv_tile_argmax_kernel(
    const int8_t* __restrict__ d_x_i8,              // [K]
    const float* __restrict__ d_x_scale,            // [1]
    const int8_t* __restrict__ d_w_i8,              // [cap, K]
    const float* __restrict__ d_scales,             // [cap]
    const int32_t* __restrict__ d_active_to_global, // [cap]
    float* __restrict__ d_blk_vals,                 // [num_blocks]
    int32_t* __restrict__ d_blk_gids,               // [num_blocks]
    float* __restrict__ d_out_logits_debug,         // [active_count] or nullptr
    int active_count,
    int K
) {
    const int tid       = threadIdx.x;
    const int warp      = tid >> 5; // 0..7
    const int lane      = tid & 31; // 0..31
    const int num_vec16 = K >> 4;   // 128 for K=2048
    const bool x_in_smem = (num_vec16 <= (NANOSPEC_MAX_SMEM_K >> 4));

    __shared__ int4    s_x_i4[NANOSPEC_MAX_SMEM_K >> 4]; // 4096 B
    __shared__ float   s_tile_val[8];                    // 32 B
    __shared__ int32_t s_tile_gid[8];                    // 32 B

    const int4* d_x_i4 = reinterpret_cast<const int4*>(d_x_i8);
    if (x_in_smem) {
        if (tid < num_vec16) {
            s_x_i4[tid] = __ldg(d_x_i4 + tid);
        }
        __syncthreads();
    }

    const float x_scale = __ldg(d_x_scale);
    float   best_val = NANOSPEC_NEG_INF;
    int32_t best_gid = 0x7FFFFFFF;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + r * 8 + warp;
        if (row < active_count) {
            const int4* w_row_i4 = reinterpret_cast<const int4*>(
                d_w_i8 + static_cast<size_t>(row) * K);
            int acc = 0;
            if (x_in_smem) {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    const int4 xv = s_x_i4[v];
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            } else {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    const int4 xv = __ldg(d_x_i4 + v);
                    acc = __dp4a(wv.x, xv.x, acc);
                    acc = __dp4a(wv.y, xv.y, acc);
                    acc = __dp4a(wv.z, xv.z, acc);
                    acc = __dp4a(wv.w, xv.w, acc);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }

            if (lane == 0) {
                const float logit = static_cast<float>(acc) * __ldg(d_scales + row) * x_scale;
                if (d_out_logits_debug != nullptr) {
                    d_out_logits_debug[row] = logit;
                }
                const int32_t gid = __ldg(d_active_to_global + row);
                if (logit > best_val || (logit == best_val && gid < best_gid)) {
                    best_val = logit;
                    best_gid = gid;
                }
            }
        }
    }

    if (lane == 0) {
        s_tile_val[warp] = best_val;
        s_tile_gid[warp] = best_gid;
    }
    __syncthreads();

    if (tid == 0) {
        float   gv = s_tile_val[0];
        int32_t gi = s_tile_gid[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   v = s_tile_val[w];
            const int32_t g = s_tile_gid[w];
            if (v > gv || (v == gv && g < gi)) {
                gv = v;
                gi = g;
            }
        }
        d_blk_vals[blockIdx.x] = gv;
        d_blk_gids[blockIdx.x] = gi;
    }
}

// Stage 2: Final GPU Argmax over tile winners -> writes single global int32 token ID.
// Grid: 1 CTA, Block: 256 threads (8 Wave32 warps), static __shared__ = 64 B.
__global__ __launch_bounds__(256)
void nanospec_argmax_stage2_kernel(
    const float* __restrict__ d_blk_vals,
    const int32_t* __restrict__ d_blk_gids,
    int32_t* __restrict__ d_out_tok_i32,
    int num_blocks
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float   bv = NANOSPEC_NEG_INF;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < num_blocks; i += 256) {
        const float   v = __ldg(d_blk_vals + i);
        const int32_t g = __ldg(d_blk_gids + i);
        if (v > bv || (v == bv && g < bi)) {
            bv = v;
            bi = g;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_gid[8];
    if (lane == 0) {
        s_val[warp] = bv;
        s_gid[warp] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float   gv = s_val[0];
        int32_t gi = s_gid[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   v = s_val[w];
            const int32_t g = s_gid[w];
            if (v > gv || (v == gv && g < gi)) {
                gv = v;
                gi = g;
            }
        }
        d_out_tok_i32[0] = (gi == 0x7FFFFFFF) ? 0 : gi;
    }
}

struct ScopedGpuPtr {
    void* ptr = nullptr;
    ~ScopedGpuPtr() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
};

} // namespace

int mtp_nanospec_normalize_cap(int raw_cap) {
    if (raw_cap <= 0) raw_cap = MtpNanoSpecHead::DEFAULT_CAP;
    int rounded = ((raw_cap + 64) / 128) * 128;
    if (rounded < MtpNanoSpecHead::MIN_CAP) rounded = MtpNanoSpecHead::MIN_CAP;
    if (rounded > MtpNanoSpecHead::MAX_CAP) rounded = MtpNanoSpecHead::MAX_CAP;
    return rounded;
}

bool mtp_nanospec_env_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_MTP_NANOSPEC");
        return (s != nullptr && *s != '\0' && std::atoi(s) != 0);
    }();
    return enabled;
}

int mtp_nanospec_default_core(int cap) {
    const int half_cap = std::max(256, cap / 2);
    return std::clamp(std::min(half_cap, 2048), 256, half_cap);
}

int mtp_nanospec_env_core(int cap) {
    static const int raw_override = []() {
        const char* s = std::getenv("NEFON_MTP_NANOSPEC_CORE");
        return (s != nullptr && *s != '\0') ? std::atoi(s) : -1;
    }();
    const int half_cap = std::max(256, cap / 2);
    if (raw_override > 0) {
        return std::clamp(raw_override, 256, half_cap);
    }
    return mtp_nanospec_default_core(cap);
}

int mtp_nanospec_env_cap() {
    static const int cap = []() {
        const char* s = std::getenv("NEFON_MTP_NANOSPEC_CAP");
        if (s != nullptr && *s != '\0') {
            return mtp_nanospec_normalize_cap(std::atoi(s));
        }
        return MtpNanoSpecHead::DEFAULT_CAP;
    }();
    return cap;
}

void MtpNanoSpecHead::destroy() {
    if (ev_stage_done != nullptr) {
        if (stage_in_flight) {
            (void)cudaEventSynchronize(ev_stage_done);
        }
        (void)cudaEventDestroy(ev_stage_done);
        ev_stage_done = nullptr;
    }
    stage_in_flight   = false;
    last_stage_stream = nullptr;

    if (stage_pinned) {
        if (h_stage_w_i8 != nullptr)   { (void)cudaFreeHost(h_stage_w_i8);   h_stage_w_i8   = nullptr; }
        if (h_stage_scales != nullptr) { (void)cudaFreeHost(h_stage_scales); h_stage_scales = nullptr; }
        if (h_stage_gids != nullptr)   { (void)cudaFreeHost(h_stage_gids);   h_stage_gids   = nullptr; }
    } else {
        delete[] h_stage_w_i8;   h_stage_w_i8   = nullptr;
        delete[] h_stage_scales; h_stage_scales = nullptr;
        delete[] h_stage_gids;   h_stage_gids   = nullptr;
    }
    stage_cap    = 0;
    stage_cursor = 0;
    stage_pinned = false;

    if (d_w_i8 != nullptr)             { (void)cudaFree(d_w_i8);             d_w_i8             = nullptr; }
    if (d_scales != nullptr)           { (void)cudaFree(d_scales);           d_scales           = nullptr; }
    if (d_active_to_global != nullptr) { (void)cudaFree(d_active_to_global); d_active_to_global = nullptr; }

    std::vector<int8_t>().swap(h_w_i8);
    std::vector<float>().swap(h_scales);
    std::vector<int32_t>().swap(global_to_slot);
    std::vector<int32_t>().swap(slot_to_global);

    vocab_size        = 0;
    hidden_size       = 0;
    cap               = 0;
    static_core_count = 0;
    active_count      = 0;
    fifo_cursor       = 0;
}

void MtpNanoSpecHead::upload_slot_range(int slot_begin, int count, cudaStream_t stream) {
    if (count <= 0 || d_w_i8 == nullptr || d_scales == nullptr || d_active_to_global == nullptr) return;
    if (slot_begin < 0 || slot_begin + count > cap) {
        throw std::runtime_error("MtpNanoSpecHead::upload_slot_range: slot range out of bounds");
    }

    const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(int8_t);
    int done = 0;
    while (done < count) {
        const int batch = std::min(count - done, stage_cap);
        if (stage_cursor + batch > stage_cap) {
            if (stage_in_flight && ev_stage_done != nullptr) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
                stage_in_flight   = false;
                last_stage_stream = nullptr;
            }
            stage_cursor = 0;
        } else if (stage_in_flight && ev_stage_done != nullptr && stream != last_stage_stream) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
            stage_in_flight   = false;
            last_stage_stream = nullptr;
        }

        const int st_base = stage_cursor;
        int8_t*  st_w = h_stage_w_i8 + static_cast<size_t>(st_base) * hidden_size;
        float*   st_s = h_stage_scales + st_base;
        int32_t* st_g = h_stage_gids + st_base;

        for (int i = 0; i < batch; ++i) {
            const int slot = slot_begin + done + i;
            const int32_t gid = slot_to_global[static_cast<size_t>(slot)];
            std::memcpy(st_w + static_cast<size_t>(i) * hidden_size,
                        h_w_i8.data() + static_cast<size_t>(gid) * hidden_size,
                        row_bytes);
            st_s[i] = h_scales[static_cast<size_t>(gid)];
            st_g[i] = gid;
        }

        const int dst_slot = slot_begin + done;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_w_i8 + static_cast<size_t>(dst_slot) * hidden_size,
            st_w,
            static_cast<size_t>(batch) * row_bytes,
            cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_scales + dst_slot,
            st_s,
            static_cast<size_t>(batch) * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_active_to_global + dst_slot,
            st_g,
            static_cast<size_t>(batch) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));

        stage_cursor += batch;
        if (stage_pinned && ev_stage_done != nullptr) {
            HF_CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            last_stage_stream = stream;
            stage_in_flight   = true;
        } else {
            // Non-pinned staging fallback: sync before staging buffer can be reused.
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            stage_cursor = 0;
        }
        done += batch;
    }
}

void MtpNanoSpecHead::seed_static_core(cudaStream_t stream, int target_core) {
    if (d_w_i8 == nullptr || vocab_size <= 0 || cap <= 0) return;

    const int max_core = std::min({target_core, cap / 2, vocab_size});
    std::fill(global_to_slot.begin(), global_to_slot.end(), -1);
    std::fill(slot_to_global.begin(), slot_to_global.end(), -1);
    static_core_count = 0;
    active_count      = 0;
    fifo_cursor       = 0;

    auto add_core_tok = [&](int32_t gid) {
        if (static_core_count >= max_core) return;
        if (gid < 0 || gid >= vocab_size) return;
        if (global_to_slot[static_cast<size_t>(gid)] >= 0) return;
        const int slot = static_core_count++;
        global_to_slot[static_cast<size_t>(gid)] = slot;
        slot_to_global[static_cast<size_t>(slot)] = gid;
    };

    // 1. 0..255 byte/ASCII tokens (covers single-byte UTF-8, digits, ASCII punctuation, whitespace).
    for (int32_t t = 0; t < 256 && static_core_count < max_core; ++t) {
        add_core_tok(t);
    }

    // 2. Qwen4 structural/special tokens (EOS/im_start/im_end/think/tool tags) when inside vocab.
    if (vocab_size > 248044) {
        const int32_t special_end = std::min<int32_t>(vocab_size, 248076);
        for (int32_t t = 248044; t < special_end && static_core_count < max_core; ++t) {
            add_core_tok(t);
        }
    }

    // 3. Top BPE merges (256..): highest-frequency whitespace, punctuation, and function words.
    for (int32_t t = 256; t < vocab_size && static_core_count < max_core; ++t) {
        add_core_tok(t);
    }

    active_count = static_core_count;
    fifo_cursor  = (static_core_count < cap) ? static_core_count : 0;

    if (static_core_count > 0) {
        upload_slot_range(0, static_core_count, stream);
    }
}

int MtpNanoSpecHead::ingest_tokens(const int64_t* ids, int n, cudaStream_t stream) {
    if (!valid() || ids == nullptr || n <= 0) return 0;
    const int dyn_cap = cap - static_core_count;
    if (dyn_cap <= 0) return 0;

    const int start_active = active_count;
    const int start_cursor = fifo_cursor;
    int num_writes = 0;

    for (int i = 0; i < n; ++i) {
        const int64_t raw = ids[i];
        if (raw < 0 || raw >= static_cast<int64_t>(vocab_size)) continue;
        const int32_t gid = static_cast<int32_t>(raw);
        if (global_to_slot[static_cast<size_t>(gid)] >= 0) continue; // O(1) dedup hit

        int slot = 0;
        if (active_count < cap) {
            slot = active_count++;
            slot_to_global[static_cast<size_t>(slot)] = gid;
            global_to_slot[static_cast<size_t>(gid)]  = slot;
        } else {
            slot = fifo_cursor;
            const int32_t evicted = slot_to_global[static_cast<size_t>(slot)];
            if (evicted >= 0 && evicted < vocab_size) {
                global_to_slot[static_cast<size_t>(evicted)] = -1;
            }
            slot_to_global[static_cast<size_t>(slot)] = gid;
            global_to_slot[static_cast<size_t>(gid)]  = slot;
            fifo_cursor = (fifo_cursor + 1 >= cap) ? static_core_count : (fifo_cursor + 1);
        }
        ++num_writes;
    }

    if (num_writes == 0) {
        return 0; // Steady-state decode: zero DMA, zero host stall!
    }

    // Upload ONLY the 1 or 2 contiguous modified slot ranges to GPU asynchronously.
    if (active_count < cap) {
        upload_slot_range(start_active, active_count - start_active, stream);
    } else if (num_writes >= dyn_cap) {
        upload_slot_range(static_core_count, dyn_cap, stream);
    } else if (start_active < cap) {
        const int fill_n = cap - start_active;
        const int ring_n = num_writes - fill_n;
        upload_slot_range(start_active, fill_n, stream);
        if (ring_n > 0) {
            upload_slot_range(static_core_count, ring_n, stream);
        }
    } else {
        if (start_cursor + num_writes <= cap) {
            upload_slot_range(start_cursor, num_writes, stream);
        } else {
            const int tail_n = cap - start_cursor;
            const int head_n = num_writes - tail_n;
            upload_slot_range(start_cursor, tail_n, stream);
            if (head_n > 0) {
                upload_slot_range(static_core_count, head_n, stream);
            }
        }
    }

    return num_writes;
}

bool build_mtp_nanospec_head(
    const Exl3Linear& lm_head,
    MtpNanoSpecHead& head,
    cudaStream_t stream,
    int cap_override,
    bool force_enable,
    int core_override
) {
    if (!force_enable && !mtp_nanospec_env_enabled()) {
        head.destroy();
        return false;
    }
    if (lm_head.trellis == nullptr || lm_head.suh == nullptr || lm_head.svh == nullptr ||
        lm_head.in_features <= 0 || lm_head.out_features <= 0 ||
        (lm_head.in_features & 127) != 0 || (lm_head.out_features & 127) != 0 ||
        (lm_head.bits != 4 && lm_head.bits != 6)) {
        throw std::runtime_error("build_mtp_nanospec_head: invalid lm_head Exl3Linear descriptor");
    }

    const auto t0 = std::chrono::steady_clock::now();
    head.destroy();

    try {
        int resolved_cap = (cap_override > 0)
            ? mtp_nanospec_normalize_cap(cap_override)
            : mtp_nanospec_env_cap();
        if (resolved_cap > lm_head.out_features) {
            resolved_cap = lm_head.out_features;
        }

        head.vocab_size  = lm_head.out_features;
        head.hidden_size = lm_head.in_features;
        head.cap         = resolved_cap;

        // 1. Allocate Host RAM quantized shadow table (ZERO permanent VRAM for full 248K rows!).
        head.h_w_i8.resize(static_cast<size_t>(head.vocab_size) * head.hidden_size);
        head.h_scales.resize(static_cast<size_t>(head.vocab_size));
        head.global_to_slot.assign(static_cast<size_t>(head.vocab_size), -1);
        head.slot_to_global.assign(static_cast<size_t>(head.cap), -1);

        // 2. Chunked GPU dequant (20 x 128 = 2560 rows -> 10 MiB FP16 temp, freed right after!)
        //    reusing exl3_dequant_wht_svh_f16_kernel -> symmetric per-row INT8 quantize -> D2H.
        const int chunk_rows = std::min(20 * 128, head.vocab_size);
        ScopedGpuPtr tmp_f16_guard, tmp_i8_guard, tmp_sc_guard;
        HF_CUDA_CHECK(cudaMalloc(&tmp_f16_guard.ptr,
                                 static_cast<size_t>(chunk_rows) * head.hidden_size * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&tmp_i8_guard.ptr,
                                 static_cast<size_t>(chunk_rows) * head.hidden_size * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMalloc(&tmp_sc_guard.ptr,
                                 static_cast<size_t>(chunk_rows) * sizeof(float)));

        auto* d_tmp_f16 = static_cast<half*>(tmp_f16_guard.ptr);
        auto* d_tmp_i8  = static_cast<int8_t*>(tmp_i8_guard.ptr);
        auto* d_tmp_sc  = static_cast<float*>(tmp_sc_guard.ptr);

        for (int n_off = 0; n_off < head.vocab_size; n_off += chunk_rows) {
            const int cur_rows = std::min(chunk_rows, head.vocab_size - n_off);
            launch_exl3_dequant_wht_svh_chunk_f16(lm_head, n_off, cur_rows, d_tmp_f16, stream);
            nanospec_quantize_rows_f16_to_i8_kernel<<<cur_rows, 256, 0, stream>>>(
                d_tmp_f16, d_tmp_i8, d_tmp_sc, head.hidden_size);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            HF_CUDA_CHECK(cudaMemcpyAsync(
                head.h_w_i8.data() + static_cast<size_t>(n_off) * head.hidden_size,
                d_tmp_i8,
                static_cast<size_t>(cur_rows) * head.hidden_size * sizeof(int8_t),
                cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                head.h_scales.data() + n_off,
                d_tmp_sc,
                static_cast<size_t>(cur_rows) * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Explicitly release temporary chunk buffers before allocating permanent active sub-vocab.
        (void)cudaFree(tmp_f16_guard.ptr); tmp_f16_guard.ptr = nullptr;
        (void)cudaFree(tmp_i8_guard.ptr);  tmp_i8_guard.ptr  = nullptr;
        (void)cudaFree(tmp_sc_guard.ptr);  tmp_sc_guard.ptr  = nullptr;

        // 3. Allocate compact active GPU sub-vocab buffers (<= 6.0 MiB at cap=3072, K=2048).
        HF_CUDA_CHECK(cudaMalloc(&head.d_w_i8,
                                 static_cast<size_t>(head.cap) * head.hidden_size * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMalloc(&head.d_scales,
                                 static_cast<size_t>(head.cap) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&head.d_active_to_global,
                                 static_cast<size_t>(head.cap) * sizeof(int32_t)));

        // 4. Allocate pinned host staging ring for zero-stall async H2D uploads.
        head.stage_cap    = head.cap;
        head.stage_cursor = 0;
        const size_t st_w_bytes = static_cast<size_t>(head.stage_cap) * head.hidden_size * sizeof(int8_t);
        const size_t st_s_bytes = static_cast<size_t>(head.stage_cap) * sizeof(float);
        const size_t st_g_bytes = static_cast<size_t>(head.stage_cap) * sizeof(int32_t);

        cudaError_t e0 = cudaHostAlloc(&head.h_stage_w_i8, st_w_bytes, cudaHostAllocDefault);
        cudaError_t e1 = (e0 == cudaSuccess)
            ? cudaHostAlloc(&head.h_stage_scales, st_s_bytes, cudaHostAllocDefault)
            : e0;
        cudaError_t e2 = (e1 == cudaSuccess)
            ? cudaHostAlloc(&head.h_stage_gids, st_g_bytes, cudaHostAllocDefault)
            : e1;
        if (e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess) {
            head.stage_pinned = true;
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&head.ev_stage_done, cudaEventDisableTiming));
        } else {
            if (head.h_stage_w_i8 != nullptr)   { (void)cudaFreeHost(head.h_stage_w_i8);   head.h_stage_w_i8   = nullptr; }
            if (head.h_stage_scales != nullptr) { (void)cudaFreeHost(head.h_stage_scales); head.h_stage_scales = nullptr; }
            if (head.h_stage_gids != nullptr)   { (void)cudaFreeHost(head.h_stage_gids);   head.h_stage_gids   = nullptr; }
            (void)cudaGetLastError(); // clear sticky error from failed pinned host alloc
            head.stage_pinned   = false;
            head.h_stage_w_i8   = new int8_t[static_cast<size_t>(head.stage_cap) * head.hidden_size];
            head.h_stage_scales = new float[static_cast<size_t>(head.stage_cap)];
            head.h_stage_gids   = new int32_t[static_cast<size_t>(head.stage_cap)];
        }

        // 5. Seed static core slots and upload to GPU.
        const int half_cap = std::max(256, head.cap / 2);
        const int resolved_core = (core_override > 0)
            ? std::clamp(core_override, 256, half_cap)
            : mtp_nanospec_env_core(head.cap);
        head.seed_static_core(stream, resolved_core);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        head.destroy();
        throw;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double vram_mib = static_cast<double>(head.gpu_vram_bytes()) / (1024.0 * 1024.0);
    const double host_mib = static_cast<double>(head.h_w_i8.size() + head.h_scales.size() * sizeof(float))
                          / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[NanoSpec] Built MTP sub-vocab INT8 LM-head (vocab=%d, cap=%d, core=%d, K=%d): "
                 "%.2f MiB VRAM, %.1f MiB Host shadow in %.2fs\n",
                 head.vocab_size, head.cap, head.static_core_count, head.hidden_size,
                 vram_mib, host_mib, secs);
    return true;
}

void launch_mtp_nanospec_argmax(
    const half* x_f16,
    const Exl3Linear& lm_head,
    const MtpNanoSpecHead& head,
    int32_t* d_out_tok_i32,
    float* d_scratch,
    cudaStream_t stream,
    float* d_out_logits_debug
) {
    if (!head.valid() || x_f16 == nullptr || lm_head.suh == nullptr ||
        d_out_tok_i32 == nullptr || d_scratch == nullptr) {
        throw std::runtime_error("launch_mtp_nanospec_argmax: invalid argument or uninitialized head");
    }
    const int K = lm_head.in_features;
    if (K != head.hidden_size || (K & 127) != 0) {
        throw std::runtime_error("launch_mtp_nanospec_argmax: hidden_size mismatch");
    }

    const int active_count = head.active_count;
    const int num_blocks   = (active_count + 15) / 16;

    // 16-byte aligned scratch layout inside d_scratch (<= 8 KiB for K=2048, cap=8192).
    const uintptr_t base = reinterpret_cast<uintptr_t>(d_scratch);
    const uintptr_t p_x  = (base + 15u) & ~uintptr_t(15u);
    auto* d_x_i8         = reinterpret_cast<int8_t*>(p_x);
    const uintptr_t p_sc = (p_x + static_cast<size_t>(K) + 15u) & ~uintptr_t(15u);
    auto* d_x_scale      = reinterpret_cast<float*>(p_sc);
    const uintptr_t p_bv = p_sc + 16u;
    auto* d_blk_vals     = reinterpret_cast<float*>(p_bv);
    const uintptr_t p_bi = (p_bv + static_cast<size_t>(num_blocks) * sizeof(float) + 15u) & ~uintptr_t(15u);
    auto* d_blk_gids     = reinterpret_cast<int32_t*>(p_bi);

    // Stage 0: suh * x -> WHT-128 -> symmetric INT8 activation quantize.
    nanospec_rotate_quant_x_kernel<<<1, 256, 0, stream>>>(
        x_f16, lm_head.suh, d_x_i8, d_x_scale, K);

    // Stage 1: Portable INT8 __dp4a GEMV + Tile-Argmax mapping active slot -> global token ID.
    nanospec_gemv_tile_argmax_kernel<<<num_blocks, 256, 0, stream>>>(
        d_x_i8, d_x_scale,
        head.d_w_i8, head.d_scales, head.d_active_to_global,
        d_blk_vals, d_blk_gids, d_out_logits_debug,
        active_count, K);

    // Stage 2: Final GPU Argmax over tile winners -> d_out_tok_i32[0].
    nanospec_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
        d_blk_vals, d_blk_gids, d_out_tok_i32, num_blocks);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

namespace {

// Multi-row INT8 __dp4a GEMM for DFlash-2 sub-vocab logits (1 <= M <= 7):
//   Grid: (ceil(active_count / 16)), Block: 256 (8 warps x 2 rows/warp).
//   Reads each INT8 weight row ONCE across all M tokens (Mx less DRAM traffic!).
template <int MAX_M = 7>
__global__ __launch_bounds__(256)
void nanospec_gemm_m_logits_kernel(
    const int8_t* __restrict__ d_x_i8,    // [M, K]
    const float* __restrict__ d_x_scale,  // [M]
    const int8_t* __restrict__ d_w_i8,    // [cap, K]
    const float* __restrict__ d_scales,   // [cap]
    float* __restrict__ d_logits_sub,     // [M, active_count]
    int active_count,
    int K,
    int M
) {
    const int tid       = threadIdx.x;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int num_vec16 = K >> 4;
    const bool x_in_smem = (num_vec16 <= 128); // 7 * 128 * 16 B = 14 KiB LDS (exact for K=2048)

    __shared__ int4  s_x_i4[MAX_M][128];
    __shared__ float s_x_sc[MAX_M];
    const int4* x_base_i4 = reinterpret_cast<const int4*>(d_x_i8);
    if (tid < M) s_x_sc[tid] = __ldg(d_x_scale + tid);
    if (x_in_smem) {
        const int total_v = M * num_vec16;
        for (int idx = tid; idx < total_v; idx += 256) {
            const int mm = idx / num_vec16;
            const int vv = idx - mm * num_vec16;
            s_x_i4[mm][vv] = __ldg(x_base_i4 + idx);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + r * 8 + warp;
        if (row < active_count) {
            const int4* w_row_i4 = reinterpret_cast<const int4*>(d_w_i8 + static_cast<size_t>(row) * K);
            int acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

            if (x_in_smem) {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const int4 xv = s_x_i4[m][v];
                            acc[m] = __dp4a(wv.x, xv.x, acc[m]);
                            acc[m] = __dp4a(wv.y, xv.y, acc[m]);
                            acc[m] = __dp4a(wv.z, xv.z, acc[m]);
                            acc[m] = __dp4a(wv.w, xv.w, acc[m]);
                        }
                    }
                }
            } else {
                for (int v = lane; v < num_vec16; v += 32) {
                    const int4 wv = __ldg(w_row_i4 + v);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const int4 xv = __ldg(x_base_i4 + static_cast<size_t>(m) * num_vec16 + v);
                            acc[m] = __dp4a(wv.x, xv.x, acc[m]);
                            acc[m] = __dp4a(wv.y, xv.y, acc[m]);
                            acc[m] = __dp4a(wv.z, xv.z, acc[m]);
                            acc[m] = __dp4a(wv.w, xv.w, acc[m]);
                        }
                    }
                }
            }
            const float r_scale = __ldg(d_scales + row);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    int a = acc[m];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        a += __shfl_down_sync(0xFFFFFFFFu, a, off);
                    }
                    if (lane == 0) {
                        d_logits_sub[static_cast<size_t>(m) * active_count + row] =
                            static_cast<float>(a) * s_x_sc[m] * r_scale;
                    }
                }
            }
        }
    }
}

// Exact Top-16 over [M, active_count] mapping active slot -> global vocab token ID.
// Grid: (M), Block: 256. Each thread gathers its top-4 (1024 candidates total), then 16-pass block argmax.
__global__ __launch_bounds__(256)
void nanospec_topk16_mapped_kernel(
    const float* __restrict__ d_logits_sub,         // [M, active_count]
    const int32_t* __restrict__ d_active_to_global, // [active_count]
    int32_t* __restrict__ d_cand_ids,               // [M, 16]
    float* __restrict__ d_cand_vals,                // [M, 16]
    int active_count
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = d_logits_sub + static_cast<size_t>(m) * active_count;

    float   tv[4] = {NANOSPEC_NEG_INF, NANOSPEC_NEG_INF, NANOSPEC_NEG_INF, NANOSPEC_NEG_INF};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int i = tid; i < active_count; i += 256) {
        const float v = __ldg(row + i);
        if (v > tv[3]) {
            tv[3] = v; ti[3] = i;
            if (tv[3] > tv[2]) { float fv = tv[2]; tv[2] = tv[3]; tv[3] = fv; int32_t fi = ti[2]; ti[2] = ti[3]; ti[3] = fi; }
            if (tv[2] > tv[1]) { float fv = tv[1]; tv[1] = tv[2]; tv[2] = fv; int32_t fi = ti[1]; ti[1] = ti[2]; ti[2] = fi; }
            if (tv[1] > tv[0]) { float fv = tv[0]; tv[0] = tv[1]; tv[1] = fv; int32_t fi = ti[0]; ti[0] = ti[1]; ti[1] = fi; }
        }
    }

    __shared__ float   s_cand_v[1024];
    __shared__ int32_t s_cand_i[1024];
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wpos[8];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s_cand_v[tid * 4 + k] = tv[k];
        s_cand_i[tid * 4 + k] = ti[k];
    }
    __syncthreads();

    for (int rank = 0; rank < 16; ++rank) {
        float   bv = NANOSPEC_NEG_INF;
        int32_t bp = -1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid * 4 + k;
            const float v = s_cand_v[idx];
            if (v > bv) { bv = v; bp = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int32_t op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv) { bv = ov; bp = op; }
        }
        if (lane == 0) { s_wval[warp] = bv; s_wpos[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float   best_v = NANOSPEC_NEG_INF;
            int32_t best_p = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_wval[w] > best_v) { best_v = s_wval[w]; best_p = s_wpos[w]; }
            }
            int32_t gid = 0;
            if (best_p >= 0) {
                const int32_t slot = s_cand_i[best_p];
                gid = (slot >= 0 && slot < active_count) ? __ldg(d_active_to_global + slot) : 0;
                s_cand_v[best_p] = NANOSPEC_NEG_INF;
            }
            d_cand_ids[m * 16 + rank]  = gid;
            d_cand_vals[m * 16 + rank] = best_v;
        }
        __syncthreads();
    }
}

} // namespace

void launch_mtp_nanospec_topk16(
    const half* x_f16,
    const Exl3Linear& lm_head,
    const MtpNanoSpecHead& head,
    int32_t* d_cand_ids,
    float* d_cand_vals,
    float* d_logits_sub,
    float* d_scratch,
    int M,
    cudaStream_t stream
) {
    if (!head.valid() || x_f16 == nullptr || lm_head.suh == nullptr ||
        d_cand_ids == nullptr || d_cand_vals == nullptr ||
        d_logits_sub == nullptr || d_scratch == nullptr || M <= 0 || M > 7) {
        throw std::runtime_error("launch_mtp_nanospec_topk16: invalid argument or uninitialized head");
    }
    const int K = lm_head.in_features;
    if (K != head.hidden_size || (K & 127) != 0) {
        throw std::runtime_error("launch_mtp_nanospec_topk16: hidden_size mismatch");
    }
    const int active_count = head.active_count;
    const int num_blocks   = (active_count + 15) / 16;

    const uintptr_t base = reinterpret_cast<uintptr_t>(d_scratch);
    const uintptr_t p_x  = (base + 15u) & ~uintptr_t(15u);
    auto* d_x_i8         = reinterpret_cast<int8_t*>(p_x);
    const uintptr_t p_sc = (p_x + static_cast<size_t>(M) * K + 15u) & ~uintptr_t(15u);
    auto* d_x_scale      = reinterpret_cast<float*>(p_sc);

    for (int m = 0; m < M; ++m) {
        nanospec_rotate_quant_x_kernel<<<1, 256, 0, stream>>>(
            x_f16 + static_cast<size_t>(m) * K, lm_head.suh,
            d_x_i8 + static_cast<size_t>(m) * K, d_x_scale + m, K);
    }

    nanospec_gemm_m_logits_kernel<7><<<num_blocks, 256, 0, stream>>>(
        d_x_i8, d_x_scale, head.d_w_i8, head.d_scales, d_logits_sub, active_count, K, M);

    nanospec_topk16_mapped_kernel<<<M, 256, 0, stream>>>(
        d_logits_sub, head.d_active_to_global, d_cand_ids, d_cand_vals, active_count);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
