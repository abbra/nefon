#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace hf {
namespace dsv41 {

// ============================================================================
// Dsv41Sidecar: Zero-Loss Dual-Slot BF16/FP16 LoRA + FP32 Router Bias Override
// + Runtime Unbound Activation Subspace Orthogonalization (TP=4, Hot-Reloadable).
//
// Supported tensor names inside a .safetensors sidecar file:
//   1. Linear FFN Residual LoRA (added to FFN y_f32 before allreduce_hc_post):
//        layers.<L>.ffn_lora.A      : [r, H] (F16/BF16/F32 -> stored F16)
//        layers.<L>.ffn_lora.B      : [H, r] (F16/BF16/F32 -> stored F16)
//        layers.<L>.ffn_lora.scale  : scalar F32 (optional, default 1.0)
//   2. Nonlinear SiLU FFN Residual LoRA (y += scale * B @ silu(A @ x)):
//        layers.<L>.ffn_mlp_lora.A      : [r, H]
//        layers.<L>.ffn_mlp_lora.B      : [H, r]
//        layers.<L>.ffn_mlp_lora.scale  : scalar F32 (optional, default 1.0)
//   3. Direct FP32 MoE Router Bias replacement/override (Core slot only, 0 ns overhead):
//        layers.<L>.ffn.gate.bias       : [E] F32
//        layers.<L>.ffn.gate.bias_vl    : [E] F32
//   4. Runtime Unbound Activation Subspace Orthogonalization (applied post-FFN hc_post):
//        unbound.layers.<L>.U           : [k, H] (k <= 8, orthonormal rows, stored F32)
//        unbound.layers.<L>.scale       : scalar F32 (optional, default 1.0)
// ============================================================================

struct Dsv41SidecarLayerDev {
    // Linear FFN LoRA: y += (tp_inv * scale * row_alpha) * ((x @ A^T) @ B^T)
    half*  ffn_A = nullptr;          // [r, H] F16
    half*  ffn_B = nullptr;          // [H, r] F16
    int    ffn_r = 0;
    float  ffn_scale = 1.0f;

    // Nonlinear SiLU FFN LoRA: y += (tp_inv * scale * row_alpha) * (silu(x @ A^T) @ B^T)
    half*  mlp_A = nullptr;          // [r, H] F16
    half*  mlp_B = nullptr;          // [H, r] F16
    int    mlp_r = 0;
    float  mlp_scale = 1.0f;

    // Optional FP32 MoE Router Bias override
    float* gate_bias = nullptr;      // [E] F32
    float* gate_bias_vl = nullptr;   // [E] F32

    // Domain-Gated Multi-Head SiLU LoRA-MoE:
    //   g = softmax((x @ moe_W^T + moe_b) / moe_tau)   [M, K], K <= 4
    //   y += (tp_inv * moe_scale * alpha) * sum_{k<K} g[m,k] * (silu(x @ A_k^T) @ B_k^T)
    // Packed contiguously as moe_A [K*r, H], moe_B [H, K*r] so all K heads run in 1 fused kernel pair!
    half*  moe_W = nullptr;          // [K, H] F16 router weights
    float* moe_b = nullptr;          // [K] F32 router bias (optional, zeros if null)
    half*  moe_A = nullptr;          // [K*r, H] F16
    half*  moe_B = nullptr;          // [H, K*r] F16
    int    moe_K = 0;
    int    moe_r_per_head = 0;
    float  moe_tau = 1.0f;
    float  moe_scale = 1.0f;

    // Optional Unbound Activation Subspace Orthogonalization basis U [k, H] F32
    float* unbound_U = nullptr;      // [k, H] F32
    int    unbound_k = 0;
    float  unbound_scale = 1.0f;

    bool has_ffn_adapter() const {
        return (ffn_A && ffn_B && ffn_r > 0) || (mlp_A && mlp_B && mlp_r > 0) ||
               (moe_W && moe_A && moe_B && moe_K > 0 && moe_r_per_head > 0);
    }
    bool has_unbound_proj() const { return (unbound_U && unbound_k > 0); }
};

struct Dsv41SidecarSlot {
    static constexpr int kMaxLayers = 64;
    static constexpr int kMaxRank   = 128;
    static constexpr int kMaxProjK  = 8;
    static constexpr int kMaxMoeK   = 4;

    bool loaded = false;
    std::string path;
    int num_layers = 0;
    int hidden_size = 0;
    int n_experts = 0;
    int active_ffn_layers = 0;
    int active_bias_layers = 0;
    int active_unbound_layers = 0;

    // Per-rank GPU data (size 4 for TP4, or 1 for single-GPU test)
    int num_ranks = 0;
    std::vector<int> gpus;
    std::vector<std::vector<Dsv41SidecarLayerDev>> layers; // [rank][layer]
    std::vector<float*> d_mid_scratch;  // [rank], [max_M * kMaxRank] F32
    std::vector<float*> d_gate_scratch; // [rank], [max_M * kMaxMoeK] F32
    int scratch_max_m = 0;

    Dsv41SidecarSlot() = default;
    ~Dsv41SidecarSlot() { release(); }
    Dsv41SidecarSlot(const Dsv41SidecarSlot&) = delete;
    Dsv41SidecarSlot& operator=(const Dsv41SidecarSlot&) = delete;

    // Load .safetensors sidecar onto all `gpus` (replicated per rank; fast <200ms).
    void load(const std::string& safetensors_path, const std::vector<int>& dev_gpus,
              int n_layers, int H, int E, int max_m = 8192);
    void release();

    const Dsv41SidecarLayerDev* layer_dev(int rank, int li) const {
        if (!loaded || rank < 0 || rank >= num_ranks || li < 0 || li >= num_layers) return nullptr;
        return &layers[rank][li];
    }
    float* mid_scratch(int rank) const {
        if (!loaded || rank < 0 || rank >= num_ranks) return nullptr;
        return d_mid_scratch[rank];
    }
    float* gate_scratch(int rank) const {
        if (!loaded || rank < 0 || rank >= num_ranks || rank >= static_cast<int>(d_gate_scratch.size())) return nullptr;
        return d_gate_scratch[rank];
    }
};

// Apply linear or SiLU FFN LoRA:
//   y_f32[m, :] += (tp_scale * lora_scale * alpha_m) * act(x_f16[m, :] @ A^T) @ B^T
// where alpha_m = d_row_alphas ? d_row_alphas[m] : scalar_alpha.
// When `b_transposed` is true, `d_B_f16` has coalesced [r, H] row-major layout instead of [H, r].
void launch_dsv41_sidecar_lora_add(
    const half*  d_x_f16,         // [M, H] F16
    const half*  d_A_f16,         // [r, H] F16
    const half*  d_B_f16,         // [H, r] F16 (or [r, H] when b_transposed=true)
    float*       d_mid_f32,       // [M, r] F32 scratch
    float*       d_y_f32,         // [M, H] F32 in-place accumulate
    int M, int H, int r,
    float combined_scale,         // tp_inv * lora_scale
    float scalar_alpha,           // used when d_row_alphas == nullptr
    const float* d_row_alphas,    // [M] optional per-row gate (0.0 => skip)
    bool use_silu,
    cudaStream_t stream,
    bool b_transposed = false
);

// Apply Domain-Gated Multi-Head SiLU LoRA-MoE:
//   g[m, 0..K-1] = softmax((x[m] @ W_route^T + b_route) / tau)
//   y_f32[m, :] += (tp_scale * moe_scale * alpha_m) * sum_{k in [head_begin, head_end)} g[m,k] * (silu(x[m] @ A_k^T) @ B_k^T)
// When `b_transposed` is true, `d_B_f16` has coalesced [K*r, H] row-major layout instead of [H, K*r].
// Setting `head_begin`/`head_end` computes only a subset of heads (e.g. 1 head per TP4 rank before AllReduce).
void launch_dsv41_sidecar_moe_lora_add(
    const half*  d_x_f16,         // [M, H] F16
    const half*  d_W_route_f16,   // [K, H] F16
    const float* d_b_route_f32,   // [K] F32 (nullable)
    const half*  d_A_f16,         // [K*r, H] F16
    const half*  d_B_f16,         // [H, K*r] F16 (or [K*r, H] when b_transposed=true)
    float*       d_gate_f32,      // [M, K] F32 scratch
    float*       d_mid_f32,       // [M, K*r] F32 scratch
    float*       d_y_f32,         // [M, H] F32 in-place accumulate
    int M, int H, int K, int r_per_head,
    float tau,
    float combined_scale,
    float scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream,
    bool mask_head3_all = false,
    uint32_t mask_head3_row_bits = 0u,
    bool b_transposed = false,
    int head_begin = 0,
    int head_end = -1
);

// Apply Runtime Unbound Activation Subspace Orthogonalization on h [M, hc, H]:
//   h[m, c, :] -= (layer_scale * alpha_m) * sum_{j < k} (U[j] . h[m, c, :]) * U[j]
// where alpha_m = d_row_alphas ? d_row_alphas[m] : scalar_alpha (<=0 => bit-exact no-op).
void launch_dsv41_unbound_project(
    float*       d_h_f32,         // [M, hc, H] F32 in-place
    const float* d_U_f32,         // [k, H] F32 orthonormal rows
    int M, int H, int hc, int k,
    float layer_scale,
    float scalar_alpha,
    const float* d_row_alphas,    // [M] optional per-row gate (0.0 => bit-exact no-op)
    cudaStream_t stream
);

// Helper: apply both Core (Slot 0) and optional Unbound (Slot 1) FFN LoRA deltas for layer `li`.
void apply_dsv41_sidecar_ffn(
    const Dsv41SidecarSlot& core,
    const Dsv41SidecarSlot& unbound,
    int rank, int li,
    const half* d_x_f16, float* d_y_f32,
    int M, int H, float tp_inv,
    float unbound_scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream,
    bool core_mask_head3_all = false,
    uint32_t core_mask_head3_row_bits = 0u
);

// Helper: apply Unbound (Slot 1) orthogonal projection on h [M, hc, H] after FFN hc_post.
void apply_dsv41_sidecar_unbound_proj(
    const Dsv41SidecarSlot& unbound,
    int rank, int li,
    float* d_h_f32,
    int M, int H, int hc,
    float unbound_scalar_alpha,
    const float* d_row_alphas,
    cudaStream_t stream
);

} // namespace dsv41
} // namespace hf
