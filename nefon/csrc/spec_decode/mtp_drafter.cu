#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "sampler_248k.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace hf {

namespace {

// RMSNorm [4, 2048] FP32 stack per stream with pre_fc_norm_hidden (+1.0) -> [4, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_hidden_4streams_kernel(
    const float* __restrict__ streams_f32, // [4, 2048]
    const float* __restrict__ norm_w_p1,   // [4, 2048]
    half* __restrict__ out_f16             // [4, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int s = blockIdx.x; // 0..3
    const int tid = threadIdx.x; // 0..255 -> 8 elems/thread
    const int d0 = tid * 8;
    const float* src = streams_f32 + static_cast<size_t>(s) * D + d0;
    const float* w   = norm_w_p1   + static_cast<size_t>(s) * D + d0;

    float4 v0 = *reinterpret_cast<const float4*>(src);
    float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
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

    float4 w0 = *reinterpret_cast<const float4*>(w);
    float4 w1 = *reinterpret_cast<const float4*>(w + 4);
    half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
    half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
    half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
    half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    ov.z = *reinterpret_cast<const uint32_t*>(&h2);
    ov.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(s) * D + d0) = ov;
}

// RMSNorm [1, 2048] BF16 embedding with pre_fc_norm_embed (+1.0) -> [1, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_embed_kernel(
    const __nv_bfloat16* __restrict__ emb_bf16, // [2048]
    const float* __restrict__ norm_w_p1,        // [2048]
    half* __restrict__ out_f16                  // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(emb_bf16[d0 + i]);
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
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_f16[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
    }
}

// Combine streams_i = fc_hidden_out[s, d] + fc_embed_out[d] -> [4, 2048] FP32
__global__ __launch_bounds__(256)
void mtp_combine_streams_kernel(
    const float* __restrict__ h_f32, // [4, 2048]
    const float* __restrict__ e_f32, // [2048]
    float* __restrict__ streams_out  // [4, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * D) return;
    const int d = idx & (D - 1);
    streams_out[idx] = h_f32[idx] + e_f32[d];
}

} // namespace

// Allocate a compact 1-layer QSA KV cache for the temporary M2 MTP drafter (16,384 tokens = ~18 MiB)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens) {
    const int pages = (max_tokens + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.num_pages = pages;
    mtp_kv.max_tokens = pages * QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.seq_len = 0;

    // 1 single QSA layer (qsa_ord = 0)
    const size_t kv_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 256;
    const size_t sc_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 8;
    const size_t idx_elem = static_cast<size_t>(pages) * QsaPagedKvCache::BLOCKS_PAGE * 128;

    mtp_kv.k_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_k");
    mtp_kv.v_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_v");
    mtp_kv.k_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_ks");
    mtp_kv.v_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_vs");
    mtp_kv.idx_pool       = arena.alloc_typed<half>(idx_elem, "mtp_kv_idx");
    mtp_kv.idx_raw        = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw");
    mtp_kv.idx_raw_saved  = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw_sav");
    mtp_kv.idx_raw_replay = arena.alloc_typed<half>(8 * 128, "mtp_kv_raw_rep");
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
    cudaStream_t stream
) {
    if (!weights.mtp.loaded) return;
    if (mtp_pos >= mtp_kv.max_tokens) return;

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
    const __nv_bfloat16* h_emb = host_dma.embed_table_ptr() + static_cast<size_t>(tid_clamped) * ModelConfig::HIDDEN_SIZE;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));

    // 2. Qwen4ExpMTPInputLayer: fc_hidden(norm(streams)) + fc_embedding(norm(embed))
    mtp_norm_hidden_4streams_kernel<<<4, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e);

    launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
    launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
        d_fc_h, d_fc_e, d_out_streams);

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`)
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos, d_sub_y, work, 1, stream);
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams via mtp.final_mixer -> shared 6-bpw lm_head (248,320 vocab)
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
