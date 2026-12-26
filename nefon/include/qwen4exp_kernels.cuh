#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hf {
namespace qwen4exp {

// 1. Expand [M, H] FP32 embeddings -> 4 identical FP32 residual streams [M, 4, H]
void launch_expand_streams_f32(
    const float* emb_f32, float* streams_f32,
    int M, int H, int hc_mult, cudaStream_t stream);

// 2. Gated Residual (HC): optional deferred apply + per-stream RMSNorm (1-centered GGUF weight)
void launch_hc_apply_and_rmsnorm(
    float* streams_f32,        // [M, hc_mult, H] updated in-place if y_prev != nullptr
    const float* y_prev,       // [M, H] or nullptr
    const float* post_prev,    // [M, hc_mult] or nullptr
    const float* norm_w,       // [hc_mult * H] F32 (already 1-centered!)
    float* normed_f32,         // [M, hc_mult * H] F32 output
    int M, int H, int hc_mult, float eps, cudaStream_t stream);

// 3. HC post-down & post-inject elementwise:
//    t[m, r] = silu(down[m, r] * inv_mult)
//    if post != nullptr: post[m, h] = 2 * sigmoid(inject[m, h] * inv_mult)
void launch_hc_down_inject_act(
    float* down_t_f32,         // [M, R] in-place
    float* post_f32,           // [M, hc_mult] in-place or nullptr
    int M, int R, int hc_mult, cudaStream_t stream);

// 4. HC up-mix: mixed[m, d] = inv_mult * sum_h sigmoid(up[m, h, d]) * normed[m, h, d]
void launch_hc_up_mix(
    const float* up_f32,       // [M, hc_mult, H]
    const float* normed_f32,   // [M, hc_mult, H]
    float* mixed_f32,          // [M, H]
    int M, int H, int hc_mult, cudaStream_t stream);

// 4b. Fused M=1 BF16 HC fast-paths (cuts 97x/tok HC launches in half + LDS-cached hc_up)
void launch_hc_down_inject_bf16_m1(
    const void* w_down_bf16,   // [R, F] BF16
    const void* w_inject_bf16, // [hc_mult, F] BF16 or nullptr
    const float* normed_f32,   // [F] F32
    float* down_t_out,         // [R] F32
    float* post_out,           // [hc_mult] F32 or nullptr
    int R, int F, int hc_mult, cudaStream_t stream);

void launch_hc_up_mix_bf16_m1(
    const void* w_up_bf16,     // [hc_mult * H, R] BF16
    const float* down_t_f32,   // [R] F32
    const float* normed_f32,   // [hc_mult * H] F32
    float* mixed_out,          // [H] F32
    int H, int R, int hc_mult, cudaStream_t stream);

// 4c. Fused M=1 Q8_0 HC fast-paths (halves HC VRAM & bandwidth: 1.22 GiB -> 0.65 GiB!)
void launch_hc_down_inject_q8_m1(
    const void* w_down_q8,     // [R, F] GGML Q8_0
    const void* w_inject_q8,   // [hc_mult, F] GGML Q8_0 or nullptr
    const float* normed_f32,   // [F] F32
    float* down_t_out,         // [R] F32
    float* post_out,           // [hc_mult] F32 or nullptr
    int R, int F, int hc_mult, cudaStream_t stream);

void launch_hc_up_mix_q8_m1(
    const void* w_up_q8,       // [hc_mult * H, R] GGML Q8_0
    const float* down_t_f32,   // [R] F32
    const float* normed_f32,   // [hc_mult * H] F32
    float* mixed_out,          // [H] F32
    int H, int R, int hc_mult, cudaStream_t stream);

// 4d. Fused small-M (2 <= M <= 8) Q8_0 HC fast-paths (for speculative verify: reads weights ONCE!)
void launch_hc_down_inject_q8_small_m(
    const void* w_down_q8,     // [R, F] GGML Q8_0
    const void* w_inject_q8,   // [hc_mult, F] GGML Q8_0 or nullptr
    const float* normed_f32,   // [M, F] F32
    float* down_t_out,         // [M, R] F32
    float* post_out,           // [M, hc_mult] F32 or nullptr
    int M, int R, int F, int hc_mult, cudaStream_t stream);

void launch_hc_up_mix_q8_small_m(
    const void* w_up_q8,       // [hc_mult * H, R] GGML Q8_0
    const float* down_t_f32,   // [M, R] F32
    const float* normed_f32,   // [M, hc_mult * H] F32
    float* mixed_out,          // [M, H] F32
    int M, int H, int R, int hc_mult, cudaStream_t stream);

// 4e. Opt-in Fused M=1 & Small-M (2 <= M <= 8) Q4_0 HC fast-paths (-300 MiB further VRAM!)
void launch_hc_down_inject_q4_m1(
    const void* w_down_q4,     // [R, F] GGML Q4_0
    const void* w_inject_q4,   // [hc_mult, F] GGML Q4_0 or nullptr
    const float* normed_f32,   // [F] F32
    float* down_t_out,         // [R] F32
    float* post_out,           // [hc_mult] F32 or nullptr
    int R, int F, int hc_mult, cudaStream_t stream);

void launch_hc_up_mix_q4_m1(
    const void* w_up_q4,       // [hc_mult * H, R] GGML Q4_0
    const float* down_t_f32,   // [R] F32
    const float* normed_f32,   // [hc_mult * H] F32
    float* mixed_out,          // [H] F32
    int H, int R, int hc_mult, cudaStream_t stream);

void launch_hc_down_inject_q4_small_m(
    const void* w_down_q4,     // [R, F] GGML Q4_0
    const void* w_inject_q4,   // [hc_mult, F] GGML Q4_0 or nullptr
    const float* normed_f32,   // [M, F] F32
    float* down_t_out,         // [M, R] F32
    float* post_out,           // [M, hc_mult] F32 or nullptr
    int M, int R, int F, int hc_mult, cudaStream_t stream);

void launch_hc_up_mix_q4_small_m(
    const void* w_up_q4,       // [hc_mult * H, R] GGML Q4_0
    const float* down_t_f32,   // [M, R] F32
    const float* normed_f32,   // [M, hc_mult * H] F32
    float* mixed_out,          // [M, H] F32
    int M, int H, int R, int hc_mult, cudaStream_t stream);

// 5. PLE (Per-Layer N-Gram Embedding) kernels
void launch_ple_norm_dot_gate(
    const float* key_raw,      // [M, hc_mult, H]
    const float* streams,      // [M, hc_mult, H]
    const float* norm_key,     // [hc_mult, H] F32
    const float* norm_query,   // [hc_mult, H] F32
    float* gate_alpha,         // [M, hc_mult] F32
    int M, int H, int hc_mult, float eps, cudaStream_t stream);

void launch_ple_gate_and_conv_norm(
    const float* gate_alpha,   // [M, hc_mult]
    const float* val_raw,      // [M, H]
    const float* norm_conv,    // [hc_mult, H] F32
    float* gated_f32,          // [M, hc_mult, H]
    float* normed_conv_f32,    // [M, hc_mult * H]
    int M, int H, int hc_mult, float eps, cudaStream_t stream);

void launch_ple_dilated_conv_add(
    const float* normed_conv,  // [M, C]
    const float* gated_f32,    // [M, C]
    const __half* conv_w_f16,  // [C, 4] F16 (GGUF dims (4, C))
    float* conv_state,         // [C, 9] F32 (updated in-place!)
    float* streams_f32,        // [M, C] F32 (updated += gated + silu(conv))
    int M, int C, int dil, cudaStream_t stream,
    float* state_hist = nullptr, size_t hist_stride = 0);

// 6. Gated DeltaNet (GDN) kernels (16 K heads, 48 V heads, D=128, C=10240)
void launch_gdn_conv1d_silu(
    float* qkv_f32,            // [M, C] updated in-place with silu(conv1d(qkv))
    const float* conv_w_f32,   // [C, 4] F32 (GGUF dims (4, C))
    float* conv_state_f32,     // [C, 3] F32 updated in-place
    int M, int C, cudaStream_t stream,
    float* state_hist = nullptr, size_t hist_stride = 0);

void launch_gdn_compute_gates(
    const float* alpha_in,     // [M, V_HEADS]
    const float* beta_in,      // [M, V_HEADS]
    const float* ssm_a,        // [V_HEADS] (already -exp(A_log) in GGUF!)
    const float* dt_bias,      // [V_HEADS]
    float* g_out,              // [M, V_HEADS]
    float* beta_out,           // [M, V_HEADS]
    int M, int V_HEADS, cudaStream_t stream,
    float coarse_c = 1.0f);

// Fused M=1 BF16 GDN alpha + beta GEMV + gate compute (replaces 3 launches/layer with 1!)
void launch_gdn_alpha_beta_gates_bf16_m1(
    const void* w_alpha_bf16,  // [V_HEADS, H] BF16
    const void* w_beta_bf16,   // [V_HEADS, H] BF16
    const float* x_f32,        // [H]
    const float* ssm_a,        // [V_HEADS]
    const float* dt_bias,      // [V_HEADS]
    float* g_out,              // [V_HEADS]
    float* beta_out,           // [V_HEADS]
    int V_HEADS, int H, cudaStream_t stream);

void launch_gdn_recurrence(
    float* qkv_f32,            // [M, 2*K_DIM + V_DIM] (Q/K may be L2-normalized in-place for M>=16)
    const float* g_f32,        // [M, V_HEADS]
    const float* beta_f32,     // [M, V_HEADS]
    float* state_f32,          // [V_HEADS, DK, DV] updated in-place
    float* out_f32,            // [M, V_HEADS * DV]
    int M, int K_HEADS, int V_HEADS, int D, cudaStream_t stream,
    float* state_hist = nullptr, size_t hist_stride = 0);

void launch_gdn_norm_and_gate(
    float* out_f32,            // [M, V_HEADS * D] updated in-place: rmsnorm(o, w) * silu(z)
    const float* z_gate_f32,   // [M, V_HEADS * D]
    const float* ssm_norm_w,   // [D] F32 (1-centered)
    int M, int V_HEADS, int D, float eps, cudaStream_t stream);

// 7. Qwen Sparse Attention (QSA) kernels (24 Q heads, 2 KV heads, D=256, rope=64, INT8 KV)
void launch_qsa_q_norm_rope(
    const float* qg_in,        // [M, H_Q * 2 * D] interleaved [Q_h(D), gate_h(D)]
    const float* q_norm_w,     // [D] F32 (1-centered)
    float* q_out,              // [M, H_Q * D]
    float* gate_out,           // [M, H_Q * D]
    int past_len, int M, int H_Q, int D, int rope_dim, float rope_theta, float eps,
    cudaStream_t stream);

// kv_mode: 0 = INT8 (256B K + 256B V), 1 = KVarN K4V4 (128B K + 128B V), 2 = KVarN K4V2 (128B K + 64B V)
void launch_qsa_kv_norm_rope_quant_store(
    const float* k_in,         // [M, H_KV * D]
    const float* v_in,         // [M, H_KV * D]
    const float* k_norm_w,     // [D] F32 (1-centered)
    int8_t* k_cache,           // [max_seq, H_KV, D] (INT8) or [max_seq, H_KV, D/2] (K4V4/K4V2)
    int8_t* v_cache,           // [max_seq, H_KV, D] (INT8), [D/2] (K4V4), or [D/4] (K4V2)
    __half* k_scales,          // [max_seq, H_KV, D/32] (INT8) or [max_seq, H_KV, 2*(D/32)] (K4V4/K4V2)
    __half* v_scales,          // [max_seq, H_KV, D/32] (INT8) or [max_seq, H_KV, 2*(D/32)] (K4V4/K4V2)
    int past_len, int M, int max_seq, int H_KV, int D, int rope_dim, float rope_theta, float eps,
    cudaStream_t stream,
    int kv_mode = 0);

void launch_qsa_idx_q_norm_rope(
    const float* idx_q_in,     // [M, IDX_Q_HEADS * IDX_D]
    const float* idx_q_norm,   // [IDX_D] F32
    float* idx_q_out,          // [M, IDX_Q_HEADS * IDX_D]
    int past_len, int M, int IDX_Q_HEADS, int IDX_D, int rope_dim, float rope_theta, float eps,
    cudaStream_t stream);

void launch_qsa_idx_update_pool(
    const float* idx_k_in,     // [M, IDX_D]
    const float* idx_k_norm,   // [IDX_D] F32
    __half* idx_raw_tail,      // [4, IDX_D] updated in-place
    __half* idx_pool,          // [max_blocks, IDX_D]
    int past_len, int M, int max_blocks, int IDX_D, int rope_dim, float rope_theta, float eps,
    cudaStream_t stream,
    __half* raw_hist = nullptr, size_t hist_stride = 0);

struct Qwen4ExpQsaSpinorOptions {
    bool  enable_adaptive_k = true;
    int   min_k             = 128;
    bool  enable_wavefront  = true;
    float wavefront_tau     = 0.65f;
};

// Score blocks + select top-K blocks for sparse queries (used when past_len + M > 2051)
void launch_qsa_idx_score_and_select(
    const float* idx_q,        // [M, 4, 128]
    const __half* idx_pool,    // [max_blocks, 128]
    float* block_scores,       // [M, score_stride] scratch
    int32_t* topk_blocks,      // [M, topk_cap] output
    int32_t* topk_counts,      // [M] output
    int past_len, int M, int score_stride, int topk_cap,
    cudaStream_t stream,
    const Qwen4ExpQsaSpinorOptions* opts = nullptr);

// Direct selector wrapper for GPU parity tests
void launch_qsa_idx_select_topk_spinor(
    const float* block_scores,
    const __half* idx_pool,
    int32_t* topk_blocks,
    int32_t* topk_counts,
    int past_len, int M, int score_stride, int topk_cap,
    cudaStream_t stream,
    const Qwen4ExpQsaSpinorOptions* opts = nullptr);

// QSA INT8 causal attention (dense when seq <= sparse_thresh, block-sparse when > sparse_thresh)
// Applies fused output gating: out[m, h, d] *= sigmoid(q_gate[m, h, d])
void launch_qsa_attention_int8(
    const float* q_in,         // [M, H_Q, D]
    const float* q_gate,       // [M, H_Q, D]
    const int8_t* k_cache,     // [max_seq, H_KV, D] (INT8) or [max_seq, H_KV, D/2] (K4V4/K4V2)
    const int8_t* v_cache,     // [max_seq, H_KV, D] (INT8), [D/2] (K4V4), or [D/4] (K4V2)
    const __half* k_scales,    // [max_seq, H_KV, D/32] (INT8) or [max_seq, H_KV, 2*(D/32)] (K4V4/K4V2)
    const __half* v_scales,    // [max_seq, H_KV, D/32] (INT8) or [max_seq, H_KV, 2*(D/32)] (K4V4/K4V2)
    const int32_t* topk_blocks,// [M, topk_cap] or nullptr (dense)
    const int32_t* topk_counts,// [M] or nullptr (dense)
    float* out_f32,            // [M, H_Q * D]
    int past_len, int M, int H_Q, int H_KV, int D, int topk_cap, int compress,
    cudaStream_t stream,
    const float* kv_logit_bias = nullptr,
    int kv_mode = 0);

// 8. MoE Router Softmax + Top-K + Renormalize (512 experts -> top-10)
void launch_router_and_shexp_gate_bf16_m1(
    const void* w_router_bf16,     // [num_experts, H] BF16
    const void* w_shexp_gate_bf16, // [1, H] BF16
    const float* x_f32,            // [H] F32
    float* router_logits_out,      // [num_experts] F32
    float* shexp_logit_out,        // [1] F32
    int num_experts, int H, cudaStream_t stream);

void launch_router_and_shexp_gate_q8_m1(
    const void* w_router_q8,       // [num_experts, H] GGML Q8_0
    const void* w_shexp_gate_bf16, // [1, H] BF16
    const float* x_f32,            // [H] F32
    float* router_logits_out,      // [num_experts] F32
    float* shexp_logit_out,        // [1] F32
    int num_experts, int H, cudaStream_t stream);

void launch_moe_router_softmax_topk(
    const float* router_logits,// [M, num_experts]
    int32_t* topk_ids,         // [M, top_k]
    float* topk_weights,       // [M, top_k]
    int M, int num_experts, int top_k, cudaStream_t stream);

// Shared expert helpers:
//   inter = silu(gate) * up
//   y_out[m, d] += sigmoid(shexp_gate_logit[m]) * shexp_out[m, d]
void launch_silu_mul_f32(
    const float* gate, const float* up, float* out, size_t n, cudaStream_t stream);

void launch_shexp_gated_add(
    const float* shexp_out,    // [M, H]
    const float* shexp_logit,  // [M]
    float* y_out,              // [M, H] (accumulated += or written)
    int M, int H, bool add_to_y, cudaStream_t stream);

// 9. GPU Argmax over vocab logits (single or batched M tokens)
void launch_argmax_f32(
    const float* logits, int32_t* out_idx, int vocab_size, cudaStream_t stream);

void launch_argmax_batch_f32(
    const float* logits, int32_t* out_idx, int M, int vocab_size, cudaStream_t stream);

// 10. Training-Free Post-L2 PHOTON helpers (C=4 RMS-preserving 4-stream pool + flush + logit bias fill)
void launch_hc_apply_only(
    float* streams_f32,        // [M, hc_mult * H] updated in-place += post * y_prev
    const float* y_prev_f32,   // [M, H]
    const float* post_prev_f32,// [M, hc_mult]
    int M, int H, int hc_mult, cudaStream_t stream);

void launch_photon_rms_pool_streams_f32_to_bf16(
    const float* streams_in,   // [M_c * C, hc_mult * H] FP32
    __nv_bfloat16* coarse_out, // [M_c, hc_mult * H] BF16
    int M_c, int C, int H, int hc_mult, float eps, cudaStream_t stream);

void launch_photon_bf16_to_f32(
    const __nv_bfloat16* src, float* dst, size_t n, cudaStream_t stream);

void launch_photon_fill_f32(
    float* dst, float val, int n, cudaStream_t stream);

} // namespace qwen4exp
} // namespace hf
