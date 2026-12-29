#pragma once

#include "kvarn_kv.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hf {
namespace inkling2 {

// Weighted RMSNorm: out = (weight * x * rsqrt(mean(x^2) + eps))
// Supports BF16 input/output and BF16 or FP32 weight.
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

void launch_rmsnorm_f32_to_bf16(
    const float* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Unweighted per-head RMSNorm (e.g. V states [T, num_heads, head_dim]).
void launch_unweighted_rmsnorm_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int num_rows,
    int row_dim,
    float eps,
    cudaStream_t stream);

// L2Clip / ScaledL2Clip / LogScaledL2Clip per head:
//   x_f = x * (scale ? scale[h, d] : 1.0f)
//   x_f *= min(threshold / (||x_f||_2 + 1e-6f), 1.0f)
//   if (log_scaling) x_f *= (1.0f + alpha * logf(fmaxf((pos_id[t] + 1) / n_floor, 1.0f)))
void launch_l2_clip_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* scale,       // nullable [num_heads, head_dim]
    __nv_bfloat16* out,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold,
    bool log_scaling,
    int start_pos,                    // pos_id[t] = (d_pos ? *d_pos : start_pos) + t
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr,
    const int32_t* d_branch_b_spec = nullptr,
    const int32_t* d_batch_pos = nullptr);

// Static causal depthwise short convolution (kernel_size = 4):
//   weight: [C, 4] FP32 in PyTorch Conv1d order (weight[c*4 + 0] = lag 3, weight[c*4 + 3] = lag 0)
//   state:  [C, 3] FP32 holding [t-3, t-2, t-1] (updated in-place to last 3 inputs)
//   hist:   nullable [K, C] FP32 recording x[0..K-1] for exact speculative rollback
//   out = (conv + x) / sqrt(5.0f)
void launch_sconv_static_bf16(
    const __nv_bfloat16* x,           // [T, C]
    const float* weight,              // [C, 4]
    float* state,                     // [C, 3] (in/out)
    __nv_bfloat16* out,               // [T, C]
    int num_tokens,
    int channels,
    cudaStream_t stream,
    float* hist_out = nullptr,
    const int32_t* d_branch_b_spec = nullptr);

// Dynamic causal depthwise short convolution (kernel_size = 4):
//   static_w: [4, C] FP32 where static_w[lag * C + c] weights x[t - lag] (lag 0 = current)
//   dyn_w:    [T, num_heads, 4] BF16 projected from dynamic_input
//   state:    [C, 3] FP32 holding [t-3, t-2, t-1] (updated in-place)
//   out = (conv + x) / 3.0f  (sqrt(2*4 + 1))
void launch_sconv_dynamic_bf16(
    const __nv_bfloat16* x,           // [T, C]
    const float* static_w,            // [4, C]
    const __nv_bfloat16* dyn_w,       // [T, num_heads, 4]
    float* state,                     // [C, 3] (in/out)
    __nv_bfloat16* out,               // [T, C]
    int num_tokens,
    int num_heads,
    int head_dim,
    cudaStream_t stream,
    float* hist_out = nullptr,
    const int32_t* d_branch_b_spec = nullptr);

// Reconstruct exact conv_state[C, 3] after accepting `num_accepted` tokens (1..K) from a verify step:
//   pre_state: [C, 3] saved before verify
//   hist:      [K, C] inputs recorded during verify
//   state_out: [C, 3] exact state after token `num_accepted - 1`
void launch_sconv_commit_state(
    const float* pre_state,
    const float* hist,
    float* state_out,
    int channels,
    int num_accepted,
    cudaStream_t stream);

struct SconvCommitEntry {
    const float* pre_state;
    const float* hist;
    float* state_out;
    int channels;
};

void launch_sconv_commit_state_batched(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    int num_accepted,
    cudaStream_t stream);

// Batched conv-state snapshot across all logical layers before speculative verify (192 memcpys -> 1 launch).
void launch_sconv_snapshot_state_batched(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    cudaStream_t stream);

struct Ink2BranchBCompactEntry {
    __nv_bfloat16* k_cache;
    __nv_bfloat16* v_cache;
    int8_t*        k_cache_i8;
    int8_t*        v_cache_i8;
    __nv_bfloat16* k_scale;
    __nv_bfloat16* v_scale;
    __nv_bfloat16* k_blk_min;
    __nv_bfloat16* k_blk_max;
    float*         k_conv_hist;
    float*         v_conv_hist;
    float*         attn_conv_hist;
    float*         mlp_conv_hist;
    int            cache_slots;
    int            use_int8_kv;
    int            is_global;
};

// Batched Branch-B slot compaction across all 48 logical layers (KV + scales + Quest MinMax + 4x conv_hist).
void launch_inkling2_compact_verify_branch_b(
    const Ink2BranchBCompactEntry* d_entries,
    int num_layers,
    int num_kv_heads,
    int hidden_size,
    int base_pos,
    int branch_b_idx,
    int fork_depth,
    cudaStream_t stream);

// Block Attention Residual (Inkling2LoopBlockAttentionResidual & MessageAttentionResidual):
//   block_states: [num_blocks, T, H] FP32 (num_blocks in 0..5)
//   partial:      [T, H] FP32 (current partial block state)
//   queries:      [num_queries, H] FP32 (num_queries in 1, 3, or 4)
//   out:          [num_queries, T, H] FP32
// Computes unweighted RMSNorm on each of (num_blocks + 1) states, then softmax attention
// with scale = 1/sqrt(H) and returns weighted sum of normalized states.
void launch_block_attn_res_f32(
    const float* block_states,
    const float* partial,
    const float* queries,
    float* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream);

// MessageGate prep: concat([unweighted_rmsnorm(h), unweighted_rmsnorm(m)]) -> [T, 2*H] BF16
void launch_message_gate_prep(
    const float* h,                   // [T, H]
    const float* m,                   // [T, H]
    __nv_bfloat16* out_concat,        // [T, 2*H]
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// MessageGate apply: out = (1 - tanh(forget)) * h + tanh(gain) * m
void launch_message_gate_apply(
    const float* h,                   // [T, H]
    const float* m,                   // [T, H]
    const float* forget_raw,          // [T, H]
    const float* gain_raw,            // [T, H]
    float* out,                       // [T, H]
    int num_tokens,
    int hidden_size,
    cudaStream_t stream);

// Fast M=1 vectorized 128-bit Wave32 GEMV kernels (K must be multiple of 8 for BF16, 4 for F32):
//   y[N] = x[K] @ W[N, K]^T
void launch_gemv_bf16_to_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N, int K,
    cudaStream_t stream);

void launch_gemv_bf16_to_f32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* y,
    int N, int K,
    cudaStream_t stream);

// Fast small-M (2 <= M <= 8) vectorized 128-bit Wave32 GEMM (reads each W row ONCE from DRAM):
//   C[M, N] = A[M, K] @ B[N, K]^T
void launch_gemm_small_m_bf16_to_bf16(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemm_small_m_bf16_to_f32(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream);

// Fast per-row INT8 vectorized 128-bit Wave32 GEMV/small-M GEMM (1 <= M <= 8, K % 16 == 0):
//   C[M, N] = A[M, K] @ (W_i8[N, K] * scale[N])^T
void launch_gemv_int8_to_bf16(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemv_int8_to_f32(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream);

// Fast group-32 symmetric Q4_0 vectorized 128-bit Wave32 GEMV/small-M GEMM (1 <= M <= 8, K % 32 == 0):
//   W_q4: [N, K/2] packed uint8 (nibble - 8 in [-7..+7]), scale: [N, K/32] BF16
void launch_gemv_q4_to_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemv_q4_to_f32(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream);

// Fused batched MessageGate second stage (R multiple of 4):
void launch_message_gate_fused_batch(
    const float* z,                   // [T, R]
    const float* forget_w,            // [H, R]
    const float* gain_w,              // [H, R]
    const float* h,                   // [T, H]
    const float* m,                   // [T, H]
    float* out,                       // [T, H]
    int num_tokens,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream);

// BF16 block_states BlockAttnRes (halves DRAM reads on block_states; partial remains FP32):
void launch_block_attn_res_bf16_to_f32(
    const __nv_bfloat16* block_states, // [num_blocks, T, H] BF16
    const float* partial,              // [T, H] FP32
    const float* queries,              // [num_queries, H] FP32
    float* out,                        // [num_queries, T, H] FP32
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream);

void launch_block_attn_res_bf16_to_bf16(
    const __nv_bfloat16* block_states, // [num_blocks, T, H] BF16
    const float* partial,              // [T, H] FP32
    const float* queries,              // [num_queries, H] FP32
    __nv_bfloat16* out,                // [num_queries, T, H] BF16
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream);

// MessageGate prep reading BF16 messages m:
void launch_message_gate_prep_m_bf16(
    const float* h,                    // [T, H] FP32
    const __nv_bfloat16* m,            // [T, H] BF16
    __nv_bfloat16* out_concat,         // [T, 2*H] BF16
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Fused M=1 MessageGate reading BF16 messages m and BF16 forget/gain weights:
void launch_message_gate_fused_m1_m_bf16(
    const float* z,                    // [R]
    const __nv_bfloat16* forget_w,     // [H, R] BF16
    const __nv_bfloat16* gain_w,       // [H, R] BF16
    const float* h,                    // [H] FP32
    const __nv_bfloat16* m,            // [H] BF16
    float* out,                        // [H] FP32
    int hidden_size,
    int gate_rank,
    cudaStream_t stream);

// Fused MessageGate -> BF16 output + per-token sum-of-squares, followed by in-place BF16 RMSNorm:
void launch_message_gate_fused_batch_bf16_norm(
    const float* z,                    // [T, R]
    const __nv_bfloat16* forget_w,     // [H, R] BF16
    const __nv_bfloat16* gain_w,       // [H, R] BF16
    const float* h,                    // [T, H] FP32
    const __nv_bfloat16* m,            // [T, H] BF16
    const __nv_bfloat16* norm_w,       // [H] BF16
    float* sq_scratch,                 // [T] FP32
    __nv_bfloat16* out_bf16,           // [T, H] BF16 (normalized!)
    int num_tokens,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

void launch_gemv_f32_to_f32(
    const float* x,
    const float* W,
    float* y,
    int N, int K,
    cudaStream_t stream);

// Fused M=1 MessageGate second stage:
//   f[i] = dot(z[R], forget_w[i, R]), g[i] = dot(z[R], gain_w[i, R])
//   out[i] = (1 - tanh(f[i])) * h[i] + tanh(g[i]) * m[i]
void launch_message_gate_fused_m1(
    const float* z,                   // [R]
    const float* forget_w,            // [H, R]
    const float* gain_w,              // [H, R]
    const float* h,                   // [H]
    const float* m,                   // [H]
    float* out,                       // [H]
    int hidden_size,
    int gate_rank,
    cudaStream_t stream);

// Fused Q4 gate projection + in-place sigmoid multiply:
//   attn_out[m, n] *= sigmoid(dot(A[m, :], W_q4[n, :]))  (for 1 <= M <= 8, K % 32 == 0)
void launch_gemm_q4_sigmoid_mul_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* attn_out_inout,
    int M, int N, int K,
    cudaStream_t stream);

// Fused dual BF16 GEMM sharing input A [M, K] (1 <= M <= 8, K % 8 == 0):
//   C1[m, n1] = dot(A[m], W1[n1]),  C2[m, n2] = dot(A[m], W2[n2])
void launch_gemm_dual_bf16_small_m(
    const __nv_bfloat16* A,
    const __nv_bfloat16* W1,
    const __nv_bfloat16* W2,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    int M, int N1, int N2, int K,
    cudaStream_t stream);

// Fused BF16 input x FP32 weights -> FP32 output (1 <= M <= 8, K % 8 == 0; eliminates bf16_to_f32 copy for router):
void launch_gemm_bf16_wf32_to_f32_small_m(
    const __nv_bfloat16* A_bf16,
    const float* W_f32,
    float* C_f32,
    int M, int N, int K,
    cudaStream_t stream);

// Gated attention output: out = attn_out * sigmoid(gate)
void launch_gated_sigmoid_mul_bf16(
    const __nv_bfloat16* attn_out,    // [T, D]
    const __nv_bfloat16* gate,        // [T, D]
    __nv_bfloat16* out,               // [T, D]
    int num_elements,
    cudaStream_t stream);

// Residual add helpers: dst_f32 = a_f32 + bf16_to_f32(b)
void launch_add_f32_bf16(
    const float* a,
    const __nv_bfloat16* b,
    float* out,
    int num_elements,
    cudaStream_t stream);

void launch_bf16_to_f32(
    const __nv_bfloat16* src,
    float* dst,
    int num_elements,
    cudaStream_t stream);

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    int num_elements,
    cudaStream_t stream);

// BF16 <-> FP16 conversion helpers for bridging Inkling-2 BF16 activations with native EXL3 kernels.
void launch_bf16_to_f16(
    const __nv_bfloat16* src,
    half* dst,
    int num_elements,
    cudaStream_t stream);

void launch_f16_to_bf16(
    const half* src,
    __nv_bfloat16* dst,
    int num_elements,
    cudaStream_t stream);

// Quantize a BF16 [N, K] weight matrix into symmetric group-32 Q4_0 (w [N, K/2], scale [N, K/32] BF16) on GPU.
void launch_quantize_bf16_to_q4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_q4,
    __nv_bfloat16* dst_scale,
    int N,
    int K,
    cudaStream_t stream);

// Universal EXL3 trellis dequantizer (bits in 1..8, mul1 codebook) -> contiguous [N, K] BF16.
// Used as load-time fallback for non-4/6 bpw EXL3 tensors (e.g. 2/3/5/8 bpw).
void launch_exl3_dequant_to_bf16(
    const uint16_t* trellis, // [K/16, N/16, 16*bits]
    const half* suh,         // [K]
    const half* svh,         // [N]
    __nv_bfloat16* out_nk_bf16, // [N, K] row-major BF16
    int K,
    int N,
    int bits,
    cudaStream_t stream);

// Chunked variant: dequantizes 128-aligned row slice [n_start, n_start + n_chunk) of [N, K]
// into contiguous [n_chunk, K] BF16 without allocating full [N, K] temporary FP32/BF16 buffers.
void launch_exl3_dequant_rows_to_bf16(
    const uint16_t* trellis, // [K/16, N/16, 16*bits]
    const half* suh,         // [K]
    const half* svh,         // [N]
    __nv_bfloat16* out_chunk_bf16, // [n_chunk, K] row-major BF16
    int K,
    int N_total,
    int n_start,
    int n_chunk,
    int bits,
    cudaStream_t stream);

// ExLlamaV3 tail-biting ring embedding table dequantizer (embed.trellis + embed.signs) -> [vocab, H] BF16.
void launch_exl3_embed_dequant_bf16(
    const int16_t* trellis_rows, // [vocab, groups * (1 + group_dim * K_bits / 16)]
    const half* signs,           // [groups, group_dim]
    __nv_bfloat16* out_bf16,     // [vocab, hidden_size]
    int vocab_size,
    int hidden_size,
    int groups,
    int group_dim,
    int K_bits,
    cudaStream_t stream);

// Top-K Router (128 experts, top-8, sigmoid + e_score_correction_bias):
//   logits: [T, num_experts] FP32
//   bias:   [num_experts] FP32
//   out_indices: [T, top_k] int32
//   out_weights: [T, top_k] FP32
void launch_router_topk_f32(
    const float* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream);

void launch_router_topk_bf16(
    const __nv_bfloat16* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream);

// Fused M=1 BF16 Router GEMV + Wave32 Top-K (single launch, self-resetting done_cnt, 2x less DRAM than FP32 router).
void launch_router_gemv_topk_m1_bf16(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* router_w_bf16,
    const float* bias,
    float* logits_scratch,
    int32_t* done_cnt,
    int32_t* out_indices,
    float* out_weights,
    int num_experts,
    int hidden_size,
    int top_k,
    float route_scale,
    cudaStream_t stream);

// Fused M=1 wr_du + sink_proj + L2Clip(d_rel<=32) + rel_proj -> rel_logits & sinks in ONE launch.
void launch_rel_sinks_l2clip_logits_m1_bf16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* wr_du,
    const __nv_bfloat16* sink_proj,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_st_scratch,
    __nv_bfloat16* sinks_out,
    __nv_bfloat16* rel_log_out,
    int32_t* done_cnts,
    int hidden_size,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream);

// Softcap in-place: x = tanh(x / cap) * cap
void launch_softcap_f32(
    float* x,
    int num_elements,
    float cap,
    cudaStream_t stream);

// Softcapped SwiGLU: out = tanh(g / gate_cap)*gate_cap * sigmoid(g) * tanh(u / up_cap)*up_cap
void launch_softcapped_swiglu_bf16(
    const __nv_bfloat16* gate_up,     // [T, 2 * inter]
    __nv_bfloat16* out,               // [T, inter]
    int num_tokens,
    int inter_size,
    float gate_cap,
    float up_cap,
    cudaStream_t stream);

// Inkling-2 Causal Attention (supports both Sliding Window and Full Attention,
// per-token relative position bias, and per-token attention sinks).
//   q:          [T, num_q_heads, head_dim] BF16
//   k_cache:    [cache_slots, num_kv_heads, head_dim] BF16 (ring buffer if sliding_window > 0)
//   v_cache:    [cache_slots, num_kv_heads, head_dim] BF16
//   rel_logits: [T, num_q_heads, rel_extent] BF16 (bias at backward distance d in [0, rel_extent))
//   sinks:      [T, num_q_heads] BF16 (sink logit absorbing softmax mass with 0 value)
//   out:        [T, num_q_heads, head_dim] BF16
//   start_pos:  absolute sequence position of token 0 in this batch
//   cache_slots: ring buffer capacity (for SWA, e.g. 1024; for full, max_seq_len)
//   sliding_window: >0 for SWA (attends to keys with 0 <= pos_q - pos_k < sliding_window), 0 for full
void launch_inkling2_attention_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr,
    float* split_scratch = nullptr,
    const float* kv_logit_bias = nullptr,
    int max_splits = 8,
    const int32_t* d_branch_b_spec = nullptr,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_pos = nullptr,
    int slot_kv_cap = 0);

// Training-free PHOTON C=4 RMS-preserving pooling (4 consecutive tokens -> 1 coarse token):
void launch_photon_rms_pool4_f32(
    const float* in,
    float* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream);

void launch_photon_rms_pool4_bf16(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream);

void launch_fill_f32(
    float* dst,
    float val,
    int num_elements,
    cudaStream_t stream);

// Scatter newly computed K/V [T, num_kv_heads, head_dim] into ring/linear KV cache at [start_pos..start_pos+T).
void launch_kv_cache_write_bf16(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr);

// Multi-slot batched BF16 global KV write (for Fixed-Frame / BF16 batched decode & verify).
void launch_kv_cache_write_bf16_batch(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    const int32_t* d_batch_slot_ids,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream);

// Per-group-32 symmetric INT8 KV cache write (head_dim == 128 -> 4 groups per head):
//   k_cache_i8, v_cache_i8: [cache_slots, num_kv_heads, 128] int8_t
//   k_scale,    v_scale:    [cache_slots, num_kv_heads, 4]   BF16
void launch_kv_cache_write_int8(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr);

// Update per-64-token Quest K min/max bounding boxes for INT8 global KV cache (head_dim == 128):
//   k_blk_min, k_blk_max: [max_blocks, num_kv_heads, 128] BF16
void launch_kv_update_k_minmax_int8(
    const int8_t* k_cache_i8,
    const __nv_bfloat16* k_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr);

// Inkling-2 SpinorMind sparse block/tile selection options (zero extra VRAM, graph-safe)
struct Ink2SparseSelectOptions {
    bool  enable_wavefront  = true;
    float wavefront_tau     = 0.65f;
    bool  enable_adaptive_k = true;
    int   min_k             = 0; // 0 => kernel default (24 for INT8 64-tok blocks, 16 for KVarN 128-tok tiles)
};

// Host launcher wrappers for Inkling-2 sparse block/tile selectors (also used by GPU parity tests)
void launch_inkling2_sparse_select_blocks(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_blk_min,
    const __nv_bfloat16* k_blk_max,
    const float* kv_logit_bias,
    int32_t* out_blocks,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_q_heads,
    int num_kv_heads,
    cudaStream_t stream,
    const Ink2SparseSelectOptions* opts = nullptr);

void launch_inkling2_kvarn_sparse_select_tiles(
    const __nv_bfloat16* q,
    const uint8_t* kvarn_tiles,
    const float* kv_logit_bias,
    int32_t* out_tiles,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_q_heads,
    int num_kv_heads,
    int v_bits,
    cudaStream_t stream,
    const Ink2SparseSelectOptions* opts = nullptr);

// Inkling-2 Causal Attention reading per-group-32 INT8 KV cache (head_dim == 128):
void launch_inkling2_attention_int8kv(
    const __nv_bfloat16* q,
    const int8_t* k_cache_i8,
    const int8_t* v_cache_i8,
    const __nv_bfloat16* k_scale,
    const __nv_bfloat16* v_scale,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr,
    float* split_scratch = nullptr,
    const float* kv_logit_bias = nullptr,
    const __nv_bfloat16* k_blk_min = nullptr,
    const __nv_bfloat16* k_blk_max = nullptr,
    int32_t* sparse_blk_scratch = nullptr,
    int max_splits = 8,
    const int32_t* d_branch_b_spec = nullptr,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_pos = nullptr,
    int slot_kv_cap = 0);

// Relative position logits: out[t, h, e] = sum_{r=0..d_rel-1} rel_st[t, h, r] * rel_proj[r, e]
// Replaces hipblasGemmEx for M=1 decode so the entire decode pass is 100% HIP-graph capturable.
void launch_rel_logits_bf16(
    const __nv_bfloat16* rel_st,      // [T * H_q, d_rel]
    const __nv_bfloat16* rel_proj,    // [d_rel, rel_extent]
    __nv_bfloat16* out,               // [T * H_q, rel_extent]
    int num_rows,                     // T * H_q
    int rel_extent,
    int d_rel,
    cudaStream_t stream);

// KVarN (K4V2 / K4V4, G=128) global KV cache write + tile flush (head_dim == 128).
// Sink tile 0 ([0..127]) and active partial tail ([num_full_tiles*128..total-1]) stay in BF16;
// completed tiles t >= 1 are quantized via Hadamard + Sinkhorn + asymmetric RTN into `kvarn_tiles`.
void launch_kv_cache_write_kvarn(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_sink,          // [128, num_kv_heads, 128] BF16 (or [max_slots, 128, ...] when batched)
    __nv_bfloat16* v_sink,          // [128, num_kv_heads, 128] BF16
    __nv_bfloat16* k_tail,          // [256, num_kv_heads, 128] BF16
    __nv_bfloat16* v_tail,          // [256, num_kv_heads, 128] BF16
    uint8_t* kvarn_tiles,           // [max_tiles, num_kv_heads, tile_bytes]
    float* rot_scratch,             // [max_batch_tiles * num_kv_heads, 128, 128] FP32
    int max_batch_tiles,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr,
    int pp_scale_override = -1,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_pos = nullptr,
    int slot_kv_cap = 0);

// Inkling-2 Global Causal Attention reading KVarN (K4V2 / K4V4, G=128) tiles + BF16 sink/tail.
void launch_inkling2_attention_kvarn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_sink,
    const __nv_bfloat16* v_sink,
    const __nv_bfloat16* k_tail,
    const __nv_bfloat16* v_tail,
    const uint8_t* kvarn_tiles,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos = nullptr,
    float* split_scratch = nullptr,
    const float* kv_logit_bias = nullptr,
    int max_splits = 8,
    int32_t* sparse_tile_scratch = nullptr,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_pos = nullptr,
    int slot_kv_cap = 0,
    int hoist_wht_override = -1);

// Fused BlockAttnRes (BF16 block_states + FP32 partial) + RMSNorm -> BF16 (1 or 3 queries).
void launch_block_attn_res_rmsnorm_bf16(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    const __nv_bfloat16* norm_w0,
    const __nv_bfloat16* norm_w1,
    const __nv_bfloat16* norm_w2,
    __nv_bfloat16* out0,
    __nv_bfloat16* out1,
    __nv_bfloat16* out2,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream);

// Fused Q+K+V Q4 GEMM for small M (1 <= M <= 8, K % 32 == 0): 1 launch instead of 3.
void launch_gemm_q4_qkv_bf16(
    const __nv_bfloat16* Aq,
    const __nv_bfloat16* Ak,
    const __nv_bfloat16* Av,
    const uint8_t* Wq, const __nv_bfloat16* Sq,
    const uint8_t* Wk, const __nv_bfloat16* Sk,
    const uint8_t* Wv, const __nv_bfloat16* Sv,
    __nv_bfloat16* Cq,
    __nv_bfloat16* Ck,
    __nv_bfloat16* Cv,
    int M, int Nq, int Nkv, int K,
    cudaStream_t stream);

// Fused M=1..16 SWA ShortConv + L2Clip(K) + RMSNorm(V) + KV Ring Write (5 launches -> 1 launch).
void launch_sconv_kv_write_small_m_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state,
    float* v_conv_state,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec = nullptr);

// Fused M=1 SWA ShortConv + L2Clip(K) + RMSNorm(V) + KV Ring Write (5 launches -> 1 launch).
void launch_sconv_kv_write_m1_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state,
    float* v_conv_state,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int start_pos,
    const int32_t* d_pos,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

// Fused Static ShortConv + Residual Add (FP32): out_f32 = residual_f32 + sconv_bf16(x).
void launch_sconv_static_add_f32(
    const __nv_bfloat16* x,
    const float* weight,
    float* state,
    const float* residual_f32,
    float* out_f32,
    int num_tokens,
    int channels,
    cudaStream_t stream,
    float* hist_out = nullptr,
    const int32_t* d_branch_b_spec = nullptr);

// Fused M=1..16 L2Clip(d_rel<=32) + Relative Position Logits (2 launches -> 1 launch).
void launch_rel_l2clip_logits_small_m_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_log_out,
    int num_tokens,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec = nullptr,
    const int32_t* d_batch_pos = nullptr);

// Fused M=1 L2Clip(d_rel=16) + Relative Position Logits (2 launches -> 1 launch).
void launch_rel_l2clip_logits_m1_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_l2_scale,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* rel_log_out,
    int num_q_heads,
    int rel_extent,
    int d_rel,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* d_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream);

// Quantize a [rows, cols] BF16 matrix on GPU to per-row symmetric INT8 + FP32 scale.
void launch_quantize_bf16_to_i8_rowwise(
    const __nv_bfloat16* src,
    int8_t* dst,
    float* scales,
    int rows,
    int cols,
    cudaStream_t stream);

// Fused BlockAttnRes + Batched small-M (1 <= M <= 8) MessageGate + RMSNorm for 3 controllers (Q, K, V)
// with optional per-row INT8 weights (2x less DRAM, eliminates rocBLAS BF16->F32 fallback on verify).
void launch_bar_message_gate_qkv_small_m_norm(
    const __nv_bfloat16* block_states, // [num_blocks, M, H] BF16
    const float* partial,              // [M, H] FP32
    const float* queries,              // [num_queries, H] FP32 (nullable)
    int num_blocks,
    int num_queries,                   // 1 (sliding) or 3 (global)
    int num_tokens,                    // 1..8
    float* h_out_buf,                  // [num_queries, M, H] FP32 scratch
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2, // each [M, H]
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const int8_t* dw0_i8, const float* dw0_sc,
    const int8_t* dw1_i8, const float* dw1_sc,
    const int8_t* dw2_i8, const float* dw2_sc,
    const int8_t* fw0_i8, const float* fw0_sc,
    const int8_t* fw1_i8, const float* fw1_sc,
    const int8_t* fw2_i8, const float* fw2_sc,
    const int8_t* gw0_i8, const float* gw0_sc,
    const int8_t* gw1_i8, const float* gw1_sc,
    const int8_t* gw2_i8, const float* gw2_sc,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch, // [3 * M * 2 * H]
    float* z_scratch,              // [3 * M * R]
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2, // each [M, H]
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// Fused BlockAttnRes + Single small-M (1 <= M <= 8) MessageGate + RMSNorm (for MLP controller).
void launch_bar_message_gate_single_small_m_norm(
    const __nv_bfloat16* block_states, // [num_blocks, M, H] BF16
    const float* partial,              // [M, H] FP32
    const float* query,                // [H] FP32
    int num_blocks,
    int num_tokens,                    // 1..8
    float* h_out_buf,                  // [M, H] FP32 scratch
    const __nv_bfloat16* m,            // [M, H]
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const int8_t* down_i8, const float* down_sc,
    const int8_t* forget_i8, const float* forget_sc,
    const int8_t* gain_i8, const float* gain_sc,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch, // [M * 2 * H]
    float* z_scratch,              // [M * R]
    __nv_bfloat16* out_bf16,       // [M, H]
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// Fused BlockAttnRes + Batched M=1 MessageGate + RMSNorm for 3 controllers (Q, K, V) in 4 launches
// (bar_mg_prep + mg_down + mg_apply + mg_rmsnorm), with optional per-row INT8 weights (2x less DRAM).
void launch_bar_message_gate_qkv_m1_norm(
    const __nv_bfloat16* block_states, // [num_blocks, H] BF16
    const float* partial,              // [H] FP32
    const float* queries,              // [num_queries, H] FP32 (nullable -> skips BlockAttnRes, uses partial)
    int num_blocks,
    int num_queries,                   // 1 (sliding) or 3 (global)
    float* h_out_buf,                  // [num_queries, H] FP32 scratch
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2,
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const int8_t* dw0_i8, const float* dw0_sc,
    const int8_t* dw1_i8, const float* dw1_sc,
    const int8_t* dw2_i8, const float* dw2_sc,
    const int8_t* fw0_i8, const float* fw0_sc,
    const int8_t* fw1_i8, const float* fw1_sc,
    const int8_t* fw2_i8, const float* fw2_sc,
    const int8_t* gw0_i8, const float* gw0_sc,
    const int8_t* gw1_i8, const float* gw1_sc,
    const int8_t* gw2_i8, const float* gw2_sc,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// Fused BlockAttnRes + Single M=1 MessageGate + RMSNorm (for MLP controller) in 4 launches,
// with optional per-row INT8 weights (2x less DRAM).
void launch_bar_message_gate_single_m1_norm(
    const __nv_bfloat16* block_states, // [num_blocks, H] BF16
    const float* partial,              // [H] FP32
    const float* query,                // [H] FP32
    int num_blocks,
    float* h_out_buf,                  // [H] FP32 scratch
    const __nv_bfloat16* m,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const int8_t* down_i8, const float* down_sc,
    const int8_t* forget_i8, const float* forget_sc,
    const int8_t* gain_i8, const float* gain_sc,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// Batched M=1 MessageGate + RMSNorm for 3 controllers (Q, K, V) in 4 launches instead of 12 (BF16 weights)!
void launch_message_gate_qkv_m1_norm(
    const float* h0, const float* h1, const float* h2,
    const __nv_bfloat16* m0, const __nv_bfloat16* m1, const __nv_bfloat16* m2,
    const __nv_bfloat16* dw0, const __nv_bfloat16* dw1, const __nv_bfloat16* dw2,
    const __nv_bfloat16* fw0, const __nv_bfloat16* fw1, const __nv_bfloat16* fw2,
    const __nv_bfloat16* gw0, const __nv_bfloat16* gw1, const __nv_bfloat16* gw2,
    const __nv_bfloat16* nw0, const __nv_bfloat16* nw1, const __nv_bfloat16* nw2,
    __nv_bfloat16* concat_scratch, // [3 * 2 * H] (uses d_mg_concat_, needs T >= 3!)
    float* z_scratch,              // [3 * R]
    float* sq_scratch,             // [3]
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// High-occupancy M=1 single MessageGate + RMSNorm (for MLP controller, BF16 weights).
void launch_message_gate_single_m1_norm(
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* down_w,
    const __nv_bfloat16* forget_w,
    const __nv_bfloat16* gain_w,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* concat_scratch,
    float* z_scratch,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream);

// Fused M=1 Global Attention Dynamic ShortConv + L2Clip(K) + RMSNorm(V) + INT8 KV Cache Write + MinMax Update
// (collapses 8 launches including 2 hipBLAS calls into 2 lightweight fused launches).
void launch_sconv_dynamic_kv_write_int8_m1_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state,
    float* v_conv_state,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int start_pos,
    const int32_t* d_pos,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

// Fused small-M (2 <= M <= 16) Global Attention Dynamic ShortConv + L2Clip(K) + RMSNorm(V) +
// INT8 KV Cache Write + MinMax Update (with optional speculative conv history recording).
void launch_sconv_dynamic_kv_write_int8_small_m_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state,
    float* v_conv_state,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream,
    const int32_t* d_branch_b_spec = nullptr);

// Fused M=1 Q4 output projection + Static ShortConv + Residual Add (FP32) (2 launches -> 1 launch).
void launch_gemv_q4_sconv_add_m1_f32(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    const float* sconv_w,
    float* conv_state,
    const float* residual_f32,
    float* out_f32,
    int N, int K,
    cudaStream_t stream);

// Fused MessageGate apply + RMSNorm for prefill (T > 32) after hipBLAS/cuBLAS forget & gain GEMMs:
// out = rmsnorm((1 - tanh(forget)) * h + tanh(gain) * m, norm_w) in 1 pass (zero DRAM temp round-trip).
void launch_message_gate_apply_rmsnorm_bf16(
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* forget,
    const __nv_bfloat16* gain,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Continuous-batching (B = 1..8 independent requests) ShortConv & KV write kernels:
void launch_sconv_kv_write_batch_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    float* v_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    __nv_bfloat16* k_cache_slots,    // [max_slots, cache_slots, H_kv, 128]
    __nv_bfloat16* v_cache_slots,    // [max_slots, cache_slots, H_kv, 128]
    int B,
    const int32_t* d_batch_slot_ids, // [B]
    const int32_t* d_batch_pos,      // [B]
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_dynamic_kv_write_int8_batch_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    float* v_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int B,
    const int32_t* d_batch_slot_ids, // [B]
    const int32_t* d_batch_pos,      // [B]
    int slot_kv_cap,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_dynamic_kv_batch_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    float* v_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    __nv_bfloat16* dyn_w_scratch,
    __nv_bfloat16* k_out_bf16,       // [B, H_kv * 128]
    __nv_bfloat16* v_out_bf16,       // [B, H_kv * 128]
    int B,
    const int32_t* d_batch_slot_ids, // [B]
    int hidden_size,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_static_batch_bf16(
    const __nv_bfloat16* x,          // [B, C]
    const float* weight,             // [C, 4]
    float* state_slots,              // [max_slots, C, 3]
    __nv_bfloat16* out,              // [B, C]
    int B,
    const int32_t* d_batch_slot_ids, // [B]
    int channels,
    cudaStream_t stream);

void launch_sconv_static_add_batch_f32(
    const __nv_bfloat16* x,          // [B, C]
    const float* weight,             // [C, 4]
    float* state_slots,              // [max_slots, C, 3]
    const float* residual_f32,       // [B, C]
    float* out_f32,                  // [B, C]
    int B,
    const int32_t* d_batch_slot_ids, // [B]
    int channels,
    cudaStream_t stream);

// Multi-slot batched speculative verify ShortConv + KV write + rollback kernels
// (num_groups active slots, group g owns contiguous rows [group_offs[g] .. +group_lens[g]-1]).
void launch_sconv_kv_write_batch_verify_bf16(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const float* k_sconv_w,
    const float* v_sconv_w,
    float* k_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    float* v_conv_state_slots,       // [max_slots, H_kv * 128, 3]
    float* k_conv_pre_slots,         // [max_slots, H_kv * 128, 3]
    float* v_conv_pre_slots,         // [max_slots, H_kv * 128, 3]
    float* k_conv_hist,              // [total_M, H_kv * 128]
    float* v_conv_hist,              // [total_M, H_kv * 128]
    __nv_bfloat16* k_cache_slots,    // [max_slots, cache_slots, H_kv, 128]
    __nv_bfloat16* v_cache_slots,    // [max_slots, cache_slots, H_kv, 128]
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    const int32_t* d_batch_pos,      // [total_M]
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_dynamic_kv_batch_verify_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    float* k_conv_pre_slots,
    float* v_conv_pre_slots,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    __nv_bfloat16* k_out_bf16,       // [total_M, H_kv * 128]
    __nv_bfloat16* v_out_bf16,       // [total_M, H_kv * 128]
    int total_M,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int hidden_size,
    int num_kv_heads,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_dynamic_kv_write_int8_batch_verify_bf16(
    const __nv_bfloat16* k_in_norm,
    const __nv_bfloat16* v_in_norm,
    const __nv_bfloat16* k_proj_w,
    const __nv_bfloat16* v_proj_w,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const float* k_sconv_static,
    const float* v_sconv_static,
    float* k_conv_state_slots,
    float* v_conv_state_slots,
    float* k_conv_pre_slots,
    float* v_conv_pre_slots,
    float* k_conv_hist,
    float* v_conv_hist,
    __nv_bfloat16* dyn_w_scratch,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int total_M,
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    const int32_t* d_batch_pos,
    int slot_kv_cap,
    int hidden_size,
    int num_kv_heads,
    int cache_slots,
    float qk_clip_threshold,
    float rms_eps,
    cudaStream_t stream);

void launch_sconv_static_batch_verify_bf16(
    const __nv_bfloat16* x,          // [total_M, C]
    const float* weight,             // [C, 4]
    float* state_slots,              // [max_slots, C, 3]
    float* pre_slots,                // [max_slots, C, 3]
    float* hist,                     // [total_M, C]
    __nv_bfloat16* out,              // [total_M, C]
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int channels,
    cudaStream_t stream);

void launch_sconv_static_add_batch_verify_f32(
    const __nv_bfloat16* x,          // [total_M, C]
    const float* weight,             // [C, 4]
    float* state_slots,              // [max_slots, C, 3]
    float* pre_slots,                // [max_slots, C, 3]
    float* hist,                     // [total_M, C]
    const float* residual_f32,       // [total_M, C]
    float* out_f32,                  // [total_M, C]
    int num_groups,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_lens,
    int channels,
    cudaStream_t stream);

void launch_sconv_commit_state_multi_slot(
    const SconvCommitEntry* d_entries,
    int num_entries,
    int max_channels,
    const int32_t* d_group_slots,
    const int32_t* d_group_offs,
    const int32_t* d_group_accepted,
    int num_groups,
    cudaStream_t stream);

} // namespace inkling2
} // namespace hf
