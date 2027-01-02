#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hf {
namespace muse_glimmer {

static constexpr int MG_KV_PAGE_SHIFT = 7;
static constexpr int MG_KV_PAGE_SIZE  = 1 << MG_KV_PAGE_SHIFT;
static constexpr int MG_KV_PAGE_MASK  = MG_KV_PAGE_SIZE - 1;

#if defined(__CUDACC__) || defined(__HIPCC__)
// Split-K attention partials are 130-float records ([m, l, acc[128]] or [acc[128], m, l]), so
// a record's float4 slots are only 8-byte aligned (130 * 4 = 520 bytes is not a multiple of 16).
// NVIDIA GPUs fault on misaligned 16-byte global accesses ("misaligned address"); AMD tolerates
// them. Move these slots as two float2 (always 8-byte aligned) instead of one float4.
__device__ __forceinline__ void mg_store_f4_a8(float* p, const float4 v) {
    reinterpret_cast<float2*>(p)[0] = make_float2(v.x, v.y);
    reinterpret_cast<float2*>(p)[1] = make_float2(v.z, v.w);
}
__device__ __forceinline__ float4 mg_load_f4_a8(const float* p) {
    const float2 a = reinterpret_cast<const float2*>(p)[0];
    const float2 b = reinterpret_cast<const float2*>(p)[1];
    return make_float4(a.x, a.y, b.x, b.y);
}
#endif

// out[m, d] = x[m, d] * rsqrt(mean(x[m, :]^2) + eps) * w[d]
void launch_mg_rmsnorm(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream);

// RMSNorm FP32 -> BF16 direct (eliminates f32_to_bf16 conversion kernel before GEMM)
void launch_mg_rmsnorm_bf16(
    const float* x,
    const float* w,
    __nv_bfloat16* out_bf16,
    int M, int H, float eps,
    cudaStream_t stream);

// RMSNorm FP32 -> FP16 direct (eliminates f32_to_f16 conversion kernel before EXL3)
void launch_mg_rmsnorm_f16(
    const float* x,
    const float* w,
    __half* out_f16,
    int M, int H, float eps,
    cudaStream_t stream);

// RMSNorm FP32 -> Q8_32 (int8_t[M, H], float scale[M, H/32], float sum[M, H/32])
void launch_mg_rmsnorm_i8(
    const float* x,
    const float* w,
    int8_t* out_i8,
    float* out_scale,
    float* out_sum,
    int M, int H, float eps,
    cudaStream_t stream,
    float out_scale_mult = 1.0f,
    bool per128 = false);

// FP32 -> Q8_32 (or Q8_128 when per128=true, with optional orthonormal WHT-128 when wht128=true)
void launch_mg_f32_to_i8(
    const float* x,
    int8_t* out_i8,
    float* out_scale,
    float* out_sum,
    int M, int H,
    cudaStream_t stream,
    bool per128 = false,
    bool wht128 = false);

// In-place orthonormal 128-point FWHT on BF16 [M, H] (H % 128 == 0)
void launch_mg_fwht128_bf16_inplace(
    __nv_bfloat16* x,
    int M, int H,
    cudaStream_t stream);

// residual[m, d] += x[m, d] * rsqrt(mean(x[m, :]^2) + eps) * w[d]
void launch_mg_rmsnorm_res_add(
    float* residual,
    const float* x,
    const float* w,
    int M, int H, float eps,
    cudaStream_t stream);

// Fused residual_add + next RMSNorm:
//   residual[m, d] += x[m, d] * rsqrt(mean(x[m, :]^2) + eps) * w_post[d]
//   out_norm[m, d]  = residual[m, d] * rsqrt(mean(residual[m, :]^2) + eps) * w_next[d]
void launch_mg_rmsnorm_res_add_norm(
    float* residual,
    const float* x,
    const float* w_post,
    const float* w_next,
    float* out_norm,
    int M, int H, float eps,
    cudaStream_t stream);

void launch_mg_rmsnorm_res_add_norm_i8(
    float* residual, const float* x, const float* w_post, const float* w_next,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, float eps, cudaStream_t stream, bool per128 = false, bool wht128 = false);

void launch_mg_rmsnorm_res_add_norm_bf16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __nv_bfloat16* out_bf16, int M, int H, float eps, cudaStream_t stream, bool wht128 = false);

void launch_mg_rmsnorm_res_add_norm_f16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __half* out_f16, int M, int H, float eps, cudaStream_t stream);

void launch_mg_silu_mul_f16_in(const __half* gate, const __half* up, __half* out, size_t n, cudaStream_t stream);

// Per-head Q RMSNorm + optional RoPE (for SWA local layers; global layers are NoPE).
// If `d_past_len != nullptr`, reads past_len from device memory (for Graph capture).
void launch_mg_q_norm_rope(
    float* q,
    const float* q_norm,
    int past_len, int M,
    int n_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_tree_depth = nullptr);

// Per-head K RMSNorm + optional RoPE + store (K, V) into FP16 cache ring/linear buffer.
void launch_mg_kv_norm_rope_store(
    const float* k,
    const float* v,
    const float* k_norm,
    __half* k_cache,
    __half* v_cache,
    int past_len, int M,
    int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox,
    int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_page_table = nullptr,
    const int32_t* d_tree_depth = nullptr);

// Fused per-head D=128 Q RMSNorm+RoPE and K RMSNorm+RoPE + (K,V) FP16 cache store in one launch.
void launch_mg_qkv_norm_rope_store(
    float* q,
    const float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    __half* k_cache,
    __half* v_cache,
    int past_len, int M,
    int n_q_heads, int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox,
    int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_page_table = nullptr,
    const int32_t* d_tree_depth = nullptr);

// Causal GQA attention with optional sliding window (sliding_window <= 0 -> full causal),
// optional fused `gate` (out *= sigmoid(gate)), and optional Split-K FlashDecoding scratch `d_partial`.
// `d_partial` (when non-null) must hold at least `n_q_heads * 16 * (head_dim + 2)` floats.
void launch_mg_gqa_attention(
    const float* q,
    const __half* k_cache,
    const __half* v_cache,
    float* out,
    int past_len, int M,
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const float* gate = nullptr,
    float* d_partial = nullptr,
    const int32_t* d_past_len = nullptr,
    __nv_bfloat16* out_bf16 = nullptr,
    const int32_t* d_page_table = nullptr,
    __half* out_f16 = nullptr,
    const uint32_t* d_tree_mask = nullptr,
    const int32_t* d_tree_depth = nullptr,
    int8_t* out_i8 = nullptr,
    float* out_scale = nullptr,
    float* out_sum = nullptr,
    const float* d_kv_logit_bias = nullptr,
    bool out_i8_per128 = false);

// Fill physical KV logit bias slots [start_pos, start_pos + count) with `value`.
// When `d_page_table != nullptr`, writes physical index `(d_page_table[p >> 7] << 7) + (p & 127)`.
void launch_mg_fill_paged_f32(
    float* d_buf, const int32_t* d_page_table,
    int start_pos, int count, float value, int capacity,
    cudaStream_t stream);

// Symmetric per-head-token INT8 KV store (k_scale, v_scale: [cache_capacity, n_kv_heads])
void launch_mg_kv_norm_rope_store_i8(
    const float* k,
    const float* v,
    const float* k_norm,
    int8_t* k_cache,
    int8_t* v_cache,
    float* k_scale,
    float* v_scale,
    int past_len, int M,
    int n_kv_heads, int head_dim,
    int rope_dim, float rope_theta, float eps,
    bool apply_rope, bool neox,
    int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_page_table = nullptr,
    const int32_t* d_tree_depth = nullptr);

// Causal GQA attention over INT8 KV cache (D=128)
void launch_mg_gqa_attention_i8(
    const float* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scale,
    const float* v_scale,
    float* out,
    int past_len, int M,
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const float* gate = nullptr,
    float* d_partial = nullptr,
    const int32_t* d_past_len = nullptr,
    __nv_bfloat16* out_bf16 = nullptr,
    const int32_t* d_page_table = nullptr,
    __half* out_f16 = nullptr,
    const uint32_t* d_tree_mask = nullptr,
    const int32_t* d_tree_depth = nullptr,
    int8_t* out_i8 = nullptr,
    float* out_scale = nullptr,
    float* out_sum = nullptr);

// out[i] *= sigmoid(gate[i])
void launch_mg_sigmoid_gate_mul(
    float* out,
    const float* gate,
    size_t n,
    cudaStream_t stream);

// gate[i] = silu(gate[i]) * up[i]
void launch_mg_silu_mul(
    float* gate,
    const float* up,
    size_t n,
    cudaStream_t stream);

// out_f16[i] = half(silu(gate[i]) * up[i])
void launch_mg_silu_mul_f16(
    const float* gate,
    const float* up,
    __half* out_f16,
    size_t n,
    cudaStream_t stream);

// Q8_32(silu(gate) * up): out_i8 [M, FF], out_scale/out_sum [M, FF/32]
void launch_mg_silu_mul_i8(
    const float* gate,
    const float* up,
    int8_t* out_i8,
    float* out_scale,
    float* out_sum,
    int M,
    int FF,
    cudaStream_t stream);

// x[i] *= scale
void launch_mg_scale_f32(
    float* x,
    float scale,
    size_t n,
    cudaStream_t stream);

// logits[i] = softcap * tanhf(logits[i] / softcap)
void launch_mg_softcap_f32(
    float* logits,
    float softcap,
    int vocab_size,
    cudaStream_t stream);

// d_argmax_out[0] = argmax_i(logits[i])
void launch_mg_argmax_f32(
    const float* logits,
    int vocab_size,
    int32_t* d_argmax_out,
    cudaStream_t stream);

// Coalesced Q4_K M=1 GEMV: y[N] = W_q4k[N, K] @ x[K] (K % 256 == 0)
void launch_mg_q4k_gemv(
    const void* W_q4k,
    const float* x,
    float* y,
    int N, int K,
    cudaStream_t stream);

// Fused Q4_K M=1 FFN Gate+Up+SiLU: out[N] = silu(W_gate @ x) * (W_up @ x) (K % 256 == 0)
void launch_mg_q4k_gate_up_silu(
    const void* W_gate_q4k,
    const void* W_up_q4k,
    const float* x,
    float* out,
    int N, int K,
    cudaStream_t stream);

// RMS-preserving C->1 sequence pooling for PHOTON middle compression: [M_out*C, H] -> [M_out, H]
void launch_mg_photon_pool_f32(
    const float* x,
    float* out,
    int M_out, int H, int C,
    cudaStream_t stream);

void launch_mg_argmax_rows_f32(
    const float* logits,
    int M, int vocab_size,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    int row_stride = 0);

void launch_mg_argmax_rows_f16(
    const __half* logits,
    int M, int vocab_size,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    int row_stride = 0);

void launch_mg_topk64_rows_f32(
    const float* logits,
    int M, int vocab_size,
    int32_t* d_argmax_out,
    int32_t* d_topk_ids_out,
    float* d_topk_vals_out,
    cudaStream_t stream,
    int row_stride = 0);

void launch_mg_q_norm_rope_batched(
    float* q, const float* q_norm, const int32_t* d_batch_pos,
    int M, int n_heads, float rope_theta, float eps, bool apply_rope, bool neox,
    cudaStream_t stream);

void launch_mg_kv_norm_rope_store_batched(
    const float* k, const float* v, const float* k_norm,
    __half* k_cache, __half* v_cache,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table = nullptr, int page_table_stride = 0);

void launch_mg_qkv_norm_rope_store_batched(
    float* q, const float* k, const float* v,
    const float* q_norm, const float* k_norm,
    __half* k_cache, __half* v_cache,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_q_heads, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table = nullptr, int page_table_stride = 0);

void launch_mg_kv_norm_rope_store_batched_i8(
    const float* k, const float* v, const float* k_norm,
    int8_t* k_cache, int8_t* v_cache, float* k_scale, float* v_scale,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    size_t slot_kv_stride, size_t slot_scale_stride,
    int M, int n_kv_heads, float rope_theta, float eps,
    bool apply_rope, bool neox, int cache_capacity, cudaStream_t stream,
    const int32_t* d_page_table = nullptr, int page_table_stride = 0);

void launch_mg_gqa_attention_batched(
    const float* q, const __half* k_cache, const __half* v_cache,
    const float* gate, float* out,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots, size_t slot_kv_stride,
    int M, int n_q_heads, int n_kv_heads, int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_page_table = nullptr, int page_table_stride = 0,
    float* d_partial = nullptr,
    int8_t* out_i8 = nullptr, float* out_scale = nullptr, float* out_sum = nullptr,
    const float* d_kv_logit_bias = nullptr);

void launch_mg_gqa_attention_batched_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale,
    const float* gate, float* out,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    size_t slot_kv_stride, size_t slot_scale_stride,
    int M, int n_q_heads, int n_kv_heads, int sliding_window, int cache_capacity,
    cudaStream_t stream,
    const int32_t* d_page_table = nullptr, int page_table_stride = 0,
    float* d_partial = nullptr,
    int8_t* out_i8 = nullptr, float* out_scale = nullptr, float* out_sum = nullptr);

struct MgDosaOptions {
    uint8_t*      d_coh             = nullptr; // [max_m, max_pages_per_slot] adjacent NoPE coherence flags
    const __half* page_vals         = nullptr; // [num_global_pages, KVD] FP16 page mean V summaries
    float*        d_ff_k            = nullptr; // [max_m, KVD] FP32 far-field background mean K
    float*        d_ff_v            = nullptr; // [max_m, KVD] FP32 far-field background mean V
    float*        d_ff_bias         = nullptr; // [max_m] FP32 damped far-field logit bias or -1e30f
    bool          enable_wavefront  = false;
    float         wavefront_tau     = 0.65f;
    bool          enable_adaptive_k = false;
    int           min_k             = 48;
    bool          enable_far_field  = false;
};

void launch_mg_kv_store_kvarn(
    const float* k, const float* v, const float* k_norm,
    __half* k_tail, __half* v_tail, __half* kv_f16_scratch, float* rot_scratch,
    uint8_t* kvarn_tiles, size_t tile_bytes, const int32_t* h_page_table,
    int past_len, int M, int n_kv_heads, float eps, int v_bits, cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    __half* page_keys = nullptr,
    __half* page_vals = nullptr,
    int max_rot_pages = 1);

// One-pass dequantization + inverse-FWHT of KVarN quantized pages + unrotated FP16 tail
// into contiguous linear FP16 [total_tokens, n_kv_heads, 128] buffers for fast prefill attention.
void launch_mg_kvarn_dequant_to_f16(
    const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail, const __half* v_tail,
    const int32_t* d_page_table,
    __half* k_out_f16, __half* v_out_f16,
    int total_tokens, int n_kv_heads, int v_bits, cudaStream_t stream);

void launch_mg_kv_store_batched_kvarn(
    const float* k, const float* v, const float* k_norm,
    __half* k_tail_base, __half* v_tail_base, size_t tail_slot_stride,
    float* rot_scratch, uint8_t* kvarn_tiles, size_t tile_bytes,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    int M, int n_kv_heads, float eps, int v_bits, cudaStream_t stream,
    const int* h_batch_slots = nullptr, const int* h_batch_pos = nullptr,
    const int32_t* const* h_slot_page_tables = nullptr,
    __half* page_keys = nullptr,
    __half* page_vals = nullptr);

void launch_mg_kvarn_reconstruct_page_vals(
    const uint8_t* kvarn_tiles, size_t tile_bytes,
    const int32_t* d_page_table, __half* page_vals,
    int n_pages, int n_kv_heads, int v_bits, cudaStream_t stream);

void launch_mg_dosa_select_pages(
    const float* q, const __half* page_keys,
    const int32_t* d_page_table, int32_t* d_out_page_table,
    float* d_q_fold, float* d_scores, int32_t* d_out_eff_past_len,
    int past_len, const int32_t* d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk,
    cudaStream_t stream,
    const MgDosaOptions* opts = nullptr);

void launch_mg_dosa_select_pages_batched(
    const float* q, const __half* page_keys,
    const int32_t* d_page_table_all, int page_table_stride,
    const int32_t* d_batch_slots, const int32_t* d_batch_pos,
    int32_t* d_out_page_table_all, int out_pt_stride,
    float* d_q_fold_all, float* d_scores_all, int32_t* d_out_eff_pos,
    int M, int n_q_heads, int n_kv_heads, int topk, int max_pages_hint,
    cudaStream_t stream,
    const MgDosaOptions* opts = nullptr);

void launch_mg_gqa_attention_kvarn(
    const float* q, const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail, const __half* v_tail,
    const int32_t* d_page_table, float* out,
    int past_len, int M, int n_q_heads, int n_kv_heads, int v_bits,
    cudaStream_t stream, const float* gate = nullptr, float* d_partial = nullptr,
    __nv_bfloat16* out_bf16 = nullptr, __half* out_f16 = nullptr,
    const int32_t* d_past_len = nullptr,
    const uint32_t* d_tree_mask = nullptr,
    int8_t* out_i8 = nullptr,
    float* out_scale = nullptr,
    float* out_sum = nullptr,
    const float* d_kv_logit_bias = nullptr,
    bool out_i8_per128 = false,
    const float* d_ff_k = nullptr,
    const float* d_ff_v = nullptr,
    const float* d_ff_bias = nullptr);

void launch_mg_gqa_attention_batched_kvarn(
    const float* q, const uint8_t* kvarn_tiles, size_t tile_bytes,
    const __half* k_tail_base, const __half* v_tail_base, size_t tail_slot_stride,
    const int32_t* d_page_table, int page_table_stride,
    const int32_t* d_batch_pos, const int32_t* d_batch_slots,
    const float* gate, float* out, float* d_partial,
    int M, int n_q_heads, int n_kv_heads, int v_bits,
    cudaStream_t stream,
    const int32_t* d_eff_pos = nullptr,
    bool pt_indexed_by_m = false,
    int8_t* out_i8 = nullptr, float* out_scale = nullptr, float* out_sum = nullptr,
    bool out_i8_per128 = false,
    const float* d_ff_k = nullptr,
    const float* d_ff_v = nullptr,
    const float* d_ff_bias = nullptr);

void launch_mg_top2_rows_f32(
    const float* logits, int M, int V, int32_t* d_top2_ids,
    cudaStream_t stream, int stride = 0);
void launch_mg_top2_rows_f16(
    const __half* logits, int M, int V, int32_t* d_top2_ids,
    cudaStream_t stream, int stride = 0);

void launch_mg_compact_tree_kv_f16(
    __half* k_cache, __half* v_cache,
    int num_layers, size_t layer_stride, size_t slot_kv_stride,
    int slot_id, int base_pos, int cache_cap,
    const int32_t* d_src_slots, int k_acc, int kvd,
    const int32_t* d_page_table, cudaStream_t stream);

void launch_mg_compact_tree_kv_i8(
    int8_t* k_cache, int8_t* v_cache, float* k_scale, float* v_scale,
    int num_layers, size_t layer_stride, size_t s_stride,
    int base_pos, int cache_cap,
    const int32_t* d_src_slots, int k_acc, int kvd, int n_kv_heads,
    const int32_t* d_page_table, cudaStream_t stream);

void launch_mg_compact_tree_taps(
    float* d_taps, int num_taps, int taps_stride, int H,
    const int32_t* d_src_slots, int k_acc, cudaStream_t stream);

// GPU gather/scatter byte packing for high-throughput pinned-DMA KV snapshot swaps.
void launch_mg_gather_scatter_pages_bytes(
    uint8_t* pool_base, uint8_t* packed_buf,
    const int32_t* d_page_ids, int n_layers, int n_pages,
    size_t layer_stride_bytes, size_t elem_bytes,
    bool gather, cudaStream_t stream);

void launch_mg_gather_scatter_strided_bytes(
    uint8_t* pool_base, uint8_t* packed_buf,
    int n_slices, size_t slice_stride_bytes, size_t slice_offset_bytes,
    size_t elem_bytes, bool gather, cudaStream_t stream);

// Fixed-Frame FP16 global KV page-key centroid update (D=128).
// Computes mean K per 128-token page into `d_page_keys[layer, phys_page, hkv, 128]`.
// When `d_past_len != nullptr` (and `n_pages == 1`), updates page `(*d_past_len >> 7) - 1`
// dynamically for CUDA/HIP Graph capture.
void launch_mg_f16_update_page_keys(
    const __half* k_cache,
    __half* d_page_keys,
    const int32_t* d_page_table,
    int n_layers, size_t layer_kv_stride_elems, size_t layer_pk_stride_elems,
    int start_page, int n_pages, int n_kv_heads,
    const int32_t* d_past_len,
    cudaStream_t stream);

// Fixed-Frame FP16 global sparse page selection (D=128, single-block, Graph-safe).
// Always pins `[0..anchor_pages)`, `[recalled_lo..recalled_hi)`, the last `tail_pin_pages`
// full pages, and the active tail page(s) containing `[past_len..past_len+M-1]`.
// When `total_pages <= topk`, copies `d_page_table` verbatim and sets `*d_out_eff_past = past_len`.
void launch_mg_ff_select_pages(
    const float* q,
    const __half* page_keys,
    const int32_t* d_page_table,
    int32_t* d_out_page_table,
    int32_t* d_out_eff_past,
    int past_len, const int32_t* d_past_len,
    int M, int n_q_heads, int n_kv_heads, int topk,
    int anchor_pages, int recalled_lo, int recalled_hi, int tail_pin_pages,
    cudaStream_t stream);

} // namespace muse_glimmer
} // namespace hf
