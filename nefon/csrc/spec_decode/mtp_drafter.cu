#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "mtp_nanospec.cuh"
#include "sampler_248k.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace hf {

namespace {

static inline bool mtp_fused_norm_wht_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_HIP_MTP_FUSED_NORM_WHT");
        if (s && *s) return std::atoi(s) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

// Flat RMSNorm over all HC_FLAT_DIM = 8192 elements per token with pre_fc_norm_hidden (+1.0) -> [M, 8192] FP16.
// Qwen4ExpMTPInputLayer normalizes the flattened 4-stream stack with a single 8192-element RMS (not per-stream 2048).
__global__ __launch_bounds__(256)
void mtp_norm_hidden_flat_kernel(
    const float* __restrict__ streams_f32, // [M, 8192]
    const float* __restrict__ norm_w_p1,   // [8192]
    half* __restrict__ out_f16,            // [M, 8192]
    const half* __restrict__ out_suh       // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int HD = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int D  = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 32 elems/thread (4 float4s x 2)
    const float* row_in = streams_f32 + static_cast<size_t>(m) * HD;
    half* row_out       = out_f16     + static_cast<size_t>(m) * HD;

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d0 = (k * 256 + tid) * 8;
        float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
        float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
        sq += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
            + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(HD) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    if (out_suh == nullptr) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d0 = (k * 256 + tid) * 8;
            float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
            float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
            float4 w0 = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
            float4 w1 = *reinterpret_cast<const float4*>(norm_w_p1 + d0 + 4);
            half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
            half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
            half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
            half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            ov.z = *reinterpret_cast<const uint32_t*>(&h2);
            ov.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(row_out + d0) = ov;
        }
        return;
    }

    // Fused suh * WHT-128: same bit-exact path as norm half -> __hmul2(suh) -> wht128_warp_f32.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int b   = warp + pass * 8; // 0..63 = 4 rows x 16 blocks of 128
        const int k   = b >> 4;          // 0..3
        const int kb  = b & 15;          // 0..15
        const int col = (kb << 7) + (lane << 2);
        const int d0  = k * D + col;
        float4 a = *reinterpret_cast<const float4*>(row_in + d0);
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + d0) = ov;
    }
}

// RMSNorm [M, 2048] BF16 embedding with pre_fc_norm_embed (+1.0) -> [M, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_embed_kernel(
    const __nv_bfloat16* __restrict__ emb_bf16, // [M, 2048]
    const float* __restrict__ norm_w_p1,        // [2048]
    half* __restrict__ out_f16,                 // [M, 2048]
    const half* __restrict__ out_suh            // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid * 8;
    const __nv_bfloat16* row_in = emb_bf16 + static_cast<size_t>(m) * D;
    half* row_out               = out_f16  + static_cast<size_t>(m) * D;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(row_in[d0 + i]);
        sq += v[i] * v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];
    if (out_suh == nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            row_out[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
        }
        return;
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = warp + pass * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const __nv_bfloat16* p = row_in + col;
        float4 a = make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]),
                               __bfloat162float(p[2]), __bfloat162float(p[3]));
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + col);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + col) = ov;
    }
}


// Combine streams[m, s, d] = fc_hidden_out[m, s, d] + fc_embed_out[m, d] -> [M, 4, 2048] FP32
__global__ __launch_bounds__(256)
void mtp_combine_streams_kernel(
    const float* __restrict__ h_f32, // [M, 4, 2048]
    const float* __restrict__ e_f32, // [M, 2048]
    float* __restrict__ streams_out, // [M, 4, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    constexpr int HD = ModelConfig::HC_FLAT_DIM;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * HD) return;
    const size_t m = idx / HD;
    const size_t d = idx & (D - 1);
    streams_out[idx] = h_f32[idx] + e_f32[m * D + d];
}

__global__ __launch_bounds__(256)
void mtp_gather_embed_bf16_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [VOCAB_SIZE, 2048] mapped host or GPU table
    const int64_t* __restrict__ d_tok_id,          // [1] device-resident token id
    __nv_bfloat16* __restrict__ d_emb_out)         // [2048]
{
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int64_t tid = *d_tok_id;
    if (tid < 0) tid = 0;
    if (tid >= ModelConfig::VOCAB_SIZE) tid = ModelConfig::VOCAB_SIZE - 1;
    const __nv_bfloat16* src = embed_table + static_cast<size_t>(tid) * D;
    // 256 threads x 8 BF16s (uint4) = 2048 BF16s in 1 coalesced vector load/store!
    const int idx = threadIdx.x;
    reinterpret_cast<uint4*>(d_emb_out)[idx] = __ldg(reinterpret_cast<const uint4*>(src) + idx);
}

__global__ __launch_bounds__(1)
void mtp_i32_to_i64_kernel(const int32_t* __restrict__ src, int64_t* __restrict__ dst) {
    *dst = static_cast<int64_t>(*src);
}

__global__ __launch_bounds__(1)
void mtp_ring_tag_slot_kernel(
    int32_t* __restrict__ slot_pos,
    const int32_t* __restrict__ d_pos,
    int max_tokens
) {
    const int p = *d_pos;
    if (p >= 0 && p < max_tokens) slot_pos[p] = p;
}

__global__ __launch_bounds__(256)
void mtp_argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int V
) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        blk_vals[blockIdx.x] = gv;
        blk_ids[blockIdx.x]  = gi;
    }
}

__global__ __launch_bounds__(128)
void mtp_argmax_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int64_t* __restrict__ out_id,
    int num_blks
) {
    const int tid = threadIdx.x;
    float bv = (tid < num_blks) ? blk_vals[tid] : -1e30f;
    int   bi = (tid < num_blks) ? blk_ids[tid]  : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int   s_i[4];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0]; int gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *out_id = static_cast<int64_t>(gi);
    }
}

static void launch_mtp_argmax_vocab(
    const float* logits, void* scratch, int64_t* out_id, int V, cudaStream_t stream
) {
    constexpr int NB = 128;
    float*   bvals = static_cast<float*>(scratch);
    int32_t* bids  = reinterpret_cast<int32_t*>(bvals + NB);
    mtp_argmax_stage1_kernel<<<NB, 256, 0, stream>>>(logits, bvals, bids, V);
    mtp_argmax_stage2_kernel<<<1, 128, 0, stream>>>(bvals, bids, out_id, NB);
}

} // namespace

// Allocate a compact 1-layer QSA KV cache for the EXL3 MTP drafter:
//   - INT8 (default, ~18 MiB @ 16K) with sliding sink+ring (`NEFON_MTP_RING=1`) & PrefixRing catch-up
//   - Optional KVarN K4V4 (~9.6 MiB) / K4V2 (~7.8 MiB) via `NEFON_MTP_KVARN=k4v4|k4v2`
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens,
                       kvarn::KVarNMode kv_mode) {
    const int pages = (max_tokens + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
    mtp_kv = {};
    mtp_kv.num_pages = pages;
    mtp_kv.max_tokens = pages * QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.seq_len = 0;
    mtp_kv.kvarn_mode = kv_mode;

    // 1 single QSA layer (qsa_ord = 0)
    const size_t idx_elem = static_cast<size_t>(pages) * QsaPagedKvCache::BLOCKS_PAGE * 128;

    if (kv_mode != kvarn::KVarNMode::OFF) {
        const int v_bits = (kv_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
        const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(QsaPagedKvCache::HEAD_DIM, 4, v_bits);
        mtp_kv.kvarn_num_tiles  = pages * 2;
        mtp_kv.kvarn_tile_bytes = L.tile_bytes;
        mtp_kv.kvarn_max_slots  = 1;
        mtp_kv.kvarn_tiles      = arena.alloc_typed<uint8_t>(
            static_cast<size_t>(mtp_kv.kvarn_num_tiles) * 2ULL * static_cast<size_t>(L.tile_bytes),
            "mtp_kv_kvarn_tiles");
        mtp_kv.k_kvarn_sink     = arena.alloc_typed<half>(128ULL * 2ULL * 256ULL, "mtp_kv_k_sink");
        mtp_kv.v_kvarn_sink     = arena.alloc_typed<half>(128ULL * 2ULL * 256ULL, "mtp_kv_v_sink");
        mtp_kv.k_kvarn_tail     = arena.alloc_typed<half>(256ULL * 2ULL * 256ULL, "mtp_kv_k_tail");
        mtp_kv.v_kvarn_tail     = arena.alloc_typed<half>(256ULL * 2ULL * 256ULL, "mtp_kv_v_tail");
        mtp_kv.kvarn_rot_scratch = arena.alloc_typed<float>(16ULL * 2ULL * 128ULL * 256ULL, "mtp_kv_kvarn_rot");
    } else {
        const size_t kv_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 256;
        const size_t sc_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 8;
        mtp_kv.k_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_k");
        mtp_kv.v_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_v");
        mtp_kv.k_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_ks");
        mtp_kv.v_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_vs");
    }
    if (qsa_idx_int8_enabled()) {
        mtp_kv.idx_pool_i8       = arena.alloc_typed<int8_t>(idx_elem, "mtp_kv_idx_i8");
        mtp_kv.idx_pool_i8_scale = arena.alloc_typed<half>(static_cast<size_t>(pages) * QsaPagedKvCache::BLOCKS_PAGE, "mtp_kv_idx_i8s");
    } else {
        mtp_kv.idx_pool       = arena.alloc_typed<half>(idx_elem, "mtp_kv_idx");
    }
    mtp_kv.idx_raw        = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw");
    mtp_kv.idx_raw_saved  = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw_sav");
    mtp_kv.idx_raw_replay = arena.alloc_typed<half>(DualSlotRecurrentState::MAX_VERIFY_TOK * 128, "mtp_kv_raw_rep");

    // MTP Step-0 QSA indexer selection reuse (NEFON_MTP_IDX_REUSE).
    mtp_kv.idx_reuse_top_blks = arena.alloc_typed<int32_t>(ModelConfig::QSA_IDX_TOPK_BLOCKS, "mtp_kv_idx_reuse_top");
    mtp_kv.idx_reuse_cnt      = arena.alloc_typed<int32_t>(1, "mtp_kv_idx_reuse_cnt");
    HF_CUDA_CHECK(cudaMemset(mtp_kv.idx_reuse_cnt, 0, sizeof(int32_t)));
    mtp_kv.idx_reuse_base_pos = -1;
    mtp_kv.idx_reuse_num_blks = 0;
    // Windowed-MTP sliding sink+ring inside the same persistent allocation (INT8 mode).
    // NEFON_MTP_RING=0 restores the strict linear baseline with no wrapping.
    bool ring_on = (kv_mode == kvarn::KVarNMode::OFF);
    if (ring_on) {
        if (const char* s = std::getenv("NEFON_MTP_RING")) {
            if (*s) ring_on = (std::atoi(s) != 0);
        }
    }
    mtp_kv.ring_wrapped_flag = 0;
    mtp_kv.slot_logical_pos = nullptr;
    if (ring_on && mtp_kv.max_tokens > 0) {
        int sink = 128;
        if (const char* s = std::getenv("NEFON_MTP_SINK")) {
            if (*s) sink = std::atoi(s);
        }
        const int max_sink = mtp_kv.max_tokens / 4;
        sink = std::max(0, std::min(sink, max_sink));
        sink = (sink / 4) * 4; // keep QSA 4-token block alignment: phys_slot % 4 == logical_pos % 4
        if (sink >= mtp_kv.max_tokens) sink = 0; // fallback cleanly to no-sink modulo max_tokens
        int ring_len = mtp_kv.max_tokens - sink;
        if (ring_len <= 0) { sink = 0; ring_len = mtp_kv.max_tokens; }
        mtp_kv.ring_sink = sink;
        mtp_kv.ring_len = ring_len;
        mtp_kv.slot_logical_pos = arena.alloc_typed<int32_t>(mtp_kv.max_tokens, "mtp_kv_slot_pos");
        HF_CUDA_CHECK(cudaMemset(mtp_kv.slot_logical_pos, 0xFF,
                                 static_cast<size_t>(mtp_kv.max_tokens) * sizeof(int32_t)));
    } else {
        mtp_kv.ring_sink = -1;
        mtp_kv.ring_len = 0;
    }
}

// Run 1 autoregressive MTP draft step:
//   Input: `d_in_streams` [4, 2048] FP32 + `token_id` (embedded via HugePage host table)
//   Output: `d_out_streams` [4, 2048] FP32 (for chaining next draft step) + `d_out_logits` [248320] FP32
void launch_mtp_single_step(
    const float* d_in_streams,
    int64_t token_id,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int32_t* d_out_tok_i32,
    int idx_reuse_mode
) {
    if (!weights.mtp.loaded || mtp_pos < 0) return;
    if (!mtp_kv.ring_enabled() && mtp_pos >= mtp_kv.max_tokens) return;
    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Copy 4 KB BF16 token embedding from 2MB HugePages host DRAM -> GPU
    const int64_t tid_clamped = std::max<int64_t>(0, std::min<int64_t>(token_id, ModelConfig::VOCAB_SIZE - 1));
    const __nv_bfloat16* emb_table = host_dma.embed_table_ptr();
    if (emb_table != nullptr) {
        const __nv_bfloat16* h_emb = emb_table + static_cast<size_t>(tid_clamped) * ModelConfig::HIDDEN_SIZE;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream));
    } else {
        HF_CUDA_CHECK(cudaMemsetAsync(d_emb_bf16, 0, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), stream));
    }
    // 2. Qwen4ExpMTPInputLayer: fc_hidden(rmsnorm_flat(streams)) + fc_embedding(rmsnorm(embed))
    const bool fused_nw = mtp_fused_norm_wht_enabled();
    mtp_norm_hidden_flat_kernel<<<1, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
        fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
        fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

    if (fused_nw) {
        launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    }
    mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
        d_fc_h, d_fc_e, d_out_streams, 1);

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`)
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos, d_sub_y, work, 1, stream,
        /*d_past_len=*/nullptr, /*force_sparse_graph=*/false, /*cublas=*/nullptr, /*speculative_verify=*/false,
        /*photon=*/nullptr, /*tier2=*/nullptr, /*d_branch_b_idx=*/nullptr, /*batch_desc=*/nullptr,
        /*kv_base_offset=*/0, /*idx_raw_override=*/nullptr, /*hoist_wht_override=*/-1, /*kv_slot_id=*/0, idx_reuse_mode);
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams via mtp.final_mixer -> NanoSpec sub-vocab INT8 argmax OR shared 6-bpw lm_head
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (d_out_tok_i32 != nullptr && weights.mtp_nanospec.valid()) {
        launch_mtp_nanospec_argmax(
            d_mixed, weights.lm_head, weights.mtp_nanospec,
            d_out_tok_i32, reinterpret_cast<float*>(work), stream);
    } else if (d_out_logits != nullptr) {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_mtp_single_step_graphable(
    const float* d_in_streams,
    const int64_t* d_tok_id,
    const __nv_bfloat16* d_embed_mapped,
    const int32_t* d_mtp_pos,
    bool force_sparse_graph,
    const Qwen4ModelWeights& weights,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    int64_t* d_out_tok_i64,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!weights.mtp.loaded || d_tok_id == nullptr || d_mtp_pos == nullptr) return;
    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_tok_i32   = sb.alloc_typed<int32_t>(1);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Gather 4 KB BF16 token embedding directly on GPU via zero-copy mapped table (graph-safe!)
    if (d_embed_mapped != nullptr) {
        mtp_gather_embed_bf16_kernel<<<1, 256, 0, stream>>>(d_embed_mapped, d_tok_id, d_emb_bf16);
    } else {
        HF_CUDA_CHECK(cudaMemsetAsync(d_emb_bf16, 0, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), stream));
    }

    // 2. Qwen4ExpMTPInputLayer: fc_hidden(rmsnorm_flat(streams)) + fc_embedding(rmsnorm(embed))
    const bool fused_nw = mtp_fused_norm_wht_enabled();
    mtp_norm_hidden_flat_kernel<<<1, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
        fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
        fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

    if (fused_nw) {
        launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    }
    mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
        d_fc_h, d_fc_e, d_out_streams, 1);

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`) with device-resident d_mtp_pos!
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, /*past_len=*/0, d_sub_y, work, 1, stream,
        /*d_past_len=*/d_mtp_pos, /*force_sparse_graph=*/force_sparse_graph, /*cublas=*/nullptr,
        /*speculative_verify=*/false, /*photon=*/nullptr, /*tier2=*/nullptr,
        /*d_branch_b_idx=*/nullptr, /*batch_desc=*/nullptr, /*kv_base_offset=*/0,
        /*idx_raw_override=*/nullptr, /*hoist_wht_override=*/-1, /*kv_slot_id=*/0, /*idx_reuse_mode=*/0);
    if (mtp_kv.slot_logical_pos != nullptr) {
        mtp_ring_tag_slot_kernel<<<1, 1, 0, stream>>>(
            mtp_kv.slot_logical_pos, d_mtp_pos, mtp_kv.max_tokens);
    }
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams via mtp.final_mixer -> NanoSpec argmax OR shared 6-bpw lm_head + argmax
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (d_out_tok_i64 != nullptr && weights.mtp_nanospec.valid()) {
        launch_mtp_nanospec_argmax(
            d_mixed, weights.lm_head, weights.mtp_nanospec,
            d_tok_i32, reinterpret_cast<float*>(work), stream);
        mtp_i32_to_i64_kernel<<<1, 1, 0, stream>>>(d_tok_i32, d_out_tok_i64);
    } else if (d_out_logits != nullptr) {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
        if (d_out_tok_i64 != nullptr) {
            const int V = (weights.lm_head.out_features > 0)
                ? weights.lm_head.out_features
                : ModelConfig::VOCAB_SIZE;
            launch_mtp_argmax_vocab(d_out_logits, work, d_out_tok_i64, V, stream);
        }
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Prefill / refresh MTP QSA KV cache for M positions [mtp_pos .. mtp_pos + M - 1]
// using exact backbone streams `d_in_streams[M, 8192]` and next-token IDs `tokens_next[M]`.
// Only runs up through mtp.layers.0.self_attn (skips MoE + final_mixer + lm_head).
void launch_mtp_prefill_chunk(
    const float* d_in_streams,
    const int64_t* tokens_next,
    int M,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!weights.mtp.loaded || M <= 0 || mtp_pos < 0) return;
    if (!mtp_kv.ring_enabled()) {
        if (mtp_pos >= mtp_kv.max_tokens) return;
        M = std::min(M, mtp_kv.max_tokens - mtp_pos);
    }
    if (M <= 0) return;

    constexpr int MAX_SUB = 128;
    std::vector<__nv_bfloat16> h_emb_buf(static_cast<size_t>(std::min(M, MAX_SUB)) * ModelConfig::HIDDEN_SIZE);

    int off = 0;
    while (off < M) {
        const int sub = std::min(M - off, MAX_SUB);
        ScratchBumpAllocator sb(scratch, 256ULL << 20);
        auto* d_emb_bf16 = sb.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_norm_h   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_norm_e   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_fc_h     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_fc_e     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_streams  = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_mixed    = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_sub_y    = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_post_a   = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_MULT);
        void* work       = sb.alloc(160ULL << 20);

        const __nv_bfloat16* emb_table = host_dma.embed_table_ptr();
        if (emb_table != nullptr) {
            for (int i = 0; i < sub; ++i) {
                const int64_t tid = std::max<int64_t>(0, std::min<int64_t>(tokens_next[off + i], ModelConfig::VOCAB_SIZE - 1));
                std::memcpy(h_emb_buf.data() + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                            emb_table + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                            ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            }
        } else {
            std::memset(h_emb_buf.data(), 0,
                        static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb_buf.data(),
                                      static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream));

        const float* cur_in = d_in_streams + static_cast<size_t>(off) * ModelConfig::HC_FLAT_DIM;
        const bool fused_nw = mtp_fused_norm_wht_enabled();
        mtp_norm_hidden_flat_kernel<<<sub, 256, 0, stream>>>(
            cur_in, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
            fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
        mtp_norm_embed_kernel<<<sub, 256, 0, stream>>>(
            d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
            fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

        if (fused_nw) {
            launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, sub * ModelConfig::HC_MULT, stream);
            launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, sub, stream);
        } else {
            launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, sub * ModelConfig::HC_MULT, stream);
            launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, sub, stream);
        }
        const size_t total_hd = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
        mtp_combine_streams_kernel<<<(total_hd + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_streams, sub);

        const auto& l0 = weights.mtp.layer0;
        launch_gated_residual_mix(
            d_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, sub, stream);
        launch_qsa_forward(
            d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos + off, d_sub_y, work, sub, stream,
            /*d_past_len=*/nullptr, /*force_sparse_graph=*/false, cublas);

        // Sync before reusing h_emb_buf on next sub-chunk
        if (off + sub < M) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        off += sub;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Test-only launch wrappers for the MTP input norm kernels (used by the GPU parity test).
void test_launch_mtp_norm_hidden_flat(
    const float* streams_f32,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    mtp_norm_hidden_flat_kernel<<<M, 256, 0, stream>>>(streams_f32, norm_w_p1, out_f16, out_suh);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void test_launch_mtp_norm_embed(
    const __nv_bfloat16* emb_bf16,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    mtp_norm_embed_kernel<<<M, 256, 0, stream>>>(emb_bf16, norm_w_p1, out_f16, out_suh);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

bool mtp_graph_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_MTP_GRAPH");
        return s ? (std::atoi(s) != 0) : true;
    }();
    return enabled;
}

bool mtp_catchup_enabled() {
    const char* s = std::getenv("NEFON_MTP_CATCHUP");
    if (!s || !*s) return true;
    return std::atoi(s) != 0;
}

kvarn::KVarNMode mtp_kvarn_env_mode() {
    const char* s = std::getenv("NEFON_MTP_KVARN");
    if (!s || !*s) return kvarn::KVarNMode::OFF;
    std::string v(s);
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "k4v2" || v == "kvarn-k4v2") return kvarn::KVarNMode::K4V2;
    if (v == "k4v4" || v == "kvarn-k4v4" || v == "1") return kvarn::KVarNMode::K4V4;
    return kvarn::KVarNMode::OFF;
}

} // namespace hf
