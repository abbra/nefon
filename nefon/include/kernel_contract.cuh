#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>

#include "hyperfold_config.hpp"
#include "model_weights.cuh"

namespace hf {

struct PhotonGdnLayerGate;
struct QsaPhotonCoarseHooks;
struct Tier2ColdKvPool;

// ============================================================================
// Dual-Slot Recurrent States (30x GDN + 1x PLE dilated conv1d, 124 MiB total)
// ============================================================================
struct DualSlotRecurrentState {
    // 30x GDN FP32 states: [2 slots (committed/working)][30 layers][32 V-heads][128 K][128 V] = 120 MiB
    float* gdn_state[2] = {nullptr, nullptr};
    // 30x GDN conv1d states: [2 slots][30 layers][8192 ch][3] fp16 = 2.81 MiB
    half*  gdn_conv[2]  = {nullptr, nullptr};
    // 1x PLE dilated conv1d state: [2 slots][8192 ch][9] fp16 = 0.28 MiB
    half*  ple_conv[2]  = {nullptr, nullptr};

    // Transient verify replay ring for M <= 8 tokens (~432 KiB total):
    // Stores post-conv (q, k, v, g, beta) for the last speculative verify step so partial accept (a < K)
    // replays only tokens 0..a across all 30 layers simultaneously in ~18 us!
    static constexpr int MAX_VERIFY_TOK = 8;
    float* gdn_replay_k    = nullptr; // [30][8][16][128] (post-L2norm)
    float* gdn_replay_v    = nullptr; // [30][8][32][128]
    float* gdn_replay_g    = nullptr; // [30][8][32]
    float* gdn_replay_beta = nullptr; // [30][8][32]
    half*  gdn_replay_qkv_raw = nullptr; // [30][8][8192] pre-conv raw qkv for exact conv rollback
    half*  ple_replay_normed  = nullptr; // [8][8192] pre-conv normed PLE gated values for exact PLE conv rollback

    int committed = 0;
    int working   = 1;

    // Host-side PLE token ID history (last 2 committed tokens, eos-padded at sequence start)
    int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};

    void alloc(StaticGpuArena& arena);
    void reset(cudaStream_t stream);

    static constexpr size_t GDN_LAYER_STATE_FLOATS =
        ModelConfig::GDN_NUM_V_HEADS * ModelConfig::GDN_K_HEAD_DIM * ModelConfig::GDN_V_HEAD_DIM; // 524,288
    static constexpr size_t GDN_LAYER_CONV_HALFS =
        ModelConfig::GDN_QKV_DIM * ModelConfig::GDN_CONV_STATE_LEN; // 24,576
    static constexpr size_t PLE_CONV_HALFS =
        ModelConfig::HC_FLAT_DIM * ModelConfig::PLE_CONV_STATE_LEN; // 73,728
};

// ============================================================================
// Dedicated Paged INT8 QSA KV Cache + FP16 Block Indexer Arena (~5,225 MiB)
// ============================================================================
struct QsaPagedKvCache {
    static constexpr int PAGE_SIZE    = ModelConfig::KV_PAGE_SIZE;   // 256 tokens/page
    static constexpr int BLOCKS_PAGE  = PAGE_SIZE / ModelConfig::QSA_IDX_COMPRESS; // 64 blocks/page
    static constexpr int KV_HEADS     = ModelConfig::QSA_NUM_KV_HEADS; // 2
    static constexpr int HEAD_DIM     = ModelConfig::QSA_HEAD_DIM;     // 256
    static constexpr int GROUPS_HEAD  = HEAD_DIM / ModelConfig::KV_QUANT_GROUP; // 8 groups of 32
    static constexpr int IDX_DIM      = ModelConfig::QSA_IDX_HEAD_DIM; // 128

    // Per-layer contiguous paged pools across all 10 QSA layers:
    int8_t* k_int8   = nullptr; // [10][num_pages][PAGE_SIZE][2][256]
    int8_t* v_int8   = nullptr; // [10][num_pages][PAGE_SIZE][2][256]
    half*   k_scale  = nullptr; // [10][num_pages][PAGE_SIZE][2][8]
    half*   v_scale  = nullptr; // [10][num_pages][PAGE_SIZE][2][8]
    half*   idx_raw  = nullptr; // [10][4][128] tiny tail buffer for incomplete 4-tok block (0.01 MiB!)
    half*   idx_raw_saved  = nullptr; // [10][4][128] committed backup for exact speculative rollback
    half*   idx_raw_replay = nullptr; // [10][8][128] raw indexer keys captured during verify for replay
    half*   idx_pool = nullptr; // [10][num_pages][64][128] fp16 pooled+normed+roped block keys

    // LazyPHOTON On-Demand Decode-Time Exact KV Materialization telemetry (~0.35% of KV pool):
    uint8_t*  d_exact_blk_mask   = nullptr; // [max_blocks] 1 = exact 1x KV, 0 = coarse PHOTON Skip-KV
    uint32_t* d_unexact_blk_hits = nullptr; // [max_blocks] accumulated Top-512 block hits during decode
    int32_t*  d_lazy_max_blk     = nullptr; // [1] active compressed block upper bound (0 when inactive!)
    int       max_blocks         = 0;

    int num_pages = 0;
    int max_tokens = 0;
    int seq_len = 0;            // committed token count currently in KV cache

    void init_from_remaining_arena(StaticGpuArena& arena);
    void reset() { seq_len = 0; }
};

// ============================================================================
// EXL3 sm_86 Kernels (Regime A Decode/Verify M<=8 & Regime B Prefill M>=64)
// ============================================================================
void launch_wht128_in_f16(
    const half* x, const half* suh, half* x_rot,
    int M, int K, cudaStream_t stream
);

void launch_exl3_linear_decode(
    const half* x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
);

void launch_exl3_linear_full_decode(
    const half* x,
    half* scratch_x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
);

// General batch EXL3 linear (handles ANY M >= 1: calls Transposed-MMA for M < 32,
// and 142-TFLOPS Smem-staged Regime B prefill GEMM for M >= 32).
void launch_exl3_linear(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
);

// Regime B (M >= 32) Smem-staged 142-TFLOPS EXL3 mul1 Prefill GEMM with fused WHT-128 + svh epilogue.
void launch_exl3_linear_prefill(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
);

// Batched Grouped MoE Prefill (M > 8): reads each active 4-bpw expert once per <=16-token group!
void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream
);

// Same as launch_exl3_linear for M <= 8, when caller ALREADY applied suh * x -> WHT-128!
void launch_exl3_linear_prerotated(
    const half* x_rot,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream
);

// Fused multi-projection 6-bpw EXL3 linear sharing the same input x (M <= 8, count in 2..4).
// Used by GDN (qkv+z: 6 -> 3 launches, plus optional fused M=1 conv1d+SiLU!) and QSA (q+k+v+idx: 12 -> 3 launches).
struct Exl3MultiProj6 {
    const Exl3Linear* w[4] = {nullptr, nullptr, nullptr, nullptr};
    float* y_f32[4]        = {nullptr, nullptr, nullptr, nullptr};
    half*  y_f16[4]        = {nullptr, nullptr, nullptr, nullptr};
    int count = 0;

    // Optional fused M=1 causal conv1d (k=4, state=3) + SiLU on projection 0 (GDN qkv):
    const half* gdn_conv_w     = nullptr; // [8192, 4]
    const half* gdn_conv_in    = nullptr; // [8192, 3]
    half*       gdn_conv_out   = nullptr; // [8192, 3]
    float*      gdn_qkv_silu   = nullptr; // [8192] FP32 post-conv+SiLU output
};

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream
);

void launch_moe_decode_verify(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr
);

// General MoE forward (handles any M >= 1; chunks M > 8 into verified micro-batches until M2 Regime B)
void launch_moe_forward(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr
);

// ============================================================================
// HyperConnections (Qwen4 GatedResidual) & Stream Expand Kernels
// ============================================================================
void launch_expand_streams_bf16_to_f32(
    const __nv_bfloat16* embed_bf16, // [M, 2048]
    float* streams_f32,              // [M, 4, 2048]
    int M,
    cudaStream_t stream
);

void launch_gated_residual_mix(
    float* streams_f32,              // [M, 4, 2048] FP32 (updated in-place if y_prev != nullptr)
    const GatedResidualWeights& gr,
    const float* y_prev_f32,         // optional deferred residual output from prior sublayer [M, 2048]
    const float* post_prev_f32,      // optional deferred inject gate [M, 4]
    half* out_mixed_f16,             // [M, 2048] fp16 collapsed output
    float* out_post_f32,             // [M, 4] fp32 inject gate (ignored if !gr.has_inject)
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream
);

void launch_gated_residual_apply(
    float* streams_f32,              // [M, 4, 2048] in-place FP32
    const float* y_f32,              // [M, 2048]
    const float* post_f32,           // [M, 4]
    int M,
    cudaStream_t stream
);

// ============================================================================
// PLE / EXL3-4bpw N-Gram Embedding Layer (0-indexed layers.1)
// ============================================================================
void launch_ple_engram_forward(
    float* streams_f32,                  // [M, 4, 2048] FP32 updated in-place!
    const PLEWeights& ple,
    const int16_t* d_ngram_rows,         // [num_unique, 33] packed EXL3-4bpw rings
    const int32_t* d_ngram_heads,        // [num_unique]
    const int32_t* d_ngram_inv,          // [M, 16]
    int num_unique,
    DualSlotRecurrentState& state,
    bool speculative_verify,             // if true, read committed -> write working + replay buf
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool reset_per_64 = false,
    uint32_t span_reset_mask = 0xFFFFFFFFu
);

// ============================================================================
// GatedDeltaNet (30 layers) + 18 us Dual-Slot Speculative Rollback
// ============================================================================
void launch_gdn_forward(
    const half* x_f16,                   // [M, 2048]
    const GDNWeights& gdn,
    int gdn_ord,                         // 0..29
    DualSlotRecurrentState& state,
    bool speculative_verify,             // true: committed -> working + save replay vectors
    float* out_f32,                      // [M, 2048]
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    const PhotonGdnLayerGate* photon_gate = nullptr, // optional M4 Post-L2 PHOTON coarse jump-step gate
    bool reset_per_64 = false,                       // true => independent/merged 64-tok chunks!
    uint32_t span_reset_mask = 0xFFFFFFFFu,          // bit c = 1 => reset chunk c to s_anchor_f16 (or 0); 0 => continuous!
    const half* s_anchor_layer_f16 = nullptr         // optional [32, 128, 128] FP16 stationary GDN seed for span refresh!
);

// Commit accepted tokens `num_accepted` (in 1..K+1) after speculative verify:
//   - Full accept (num_accepted == total_verify): 0 ns pointer swap!
//   - Partial accept: ~18 us parallel replay across all 30 GDN layers + PLE conv1d!
void launch_commit_recurrent_state(
    DualSlotRecurrentState& state,
    const Qwen4ModelWeights& weights,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
);

// ============================================================================
// QSA Full Sparse Attention (10 layers) + Paged INT8 KV + FP16 Block Indexer
// ============================================================================
void launch_qsa_forward(
    const half* x_f16,                   // [M, 2048]
    const QSAWeights& qsa,
    int qsa_ord,                         // 0..9
    QsaPagedKvCache& kv,
    int past_len,                        // absolute starting position (ignored if d_past_len != nullptr)
    float* out_f32,                      // [M, 2048]
    void* scratch,
    int M,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr, // optional GPU past_len pointer for static CUDA Graph decode
    bool force_sparse_graph = false,     // when d_past_len != nullptr, selects dense vs sparse graph topology
    cublasHandle_t cublas = nullptr,     // optional cuBLAS handle for fast M>8 Tensor-Core indexer scoring
    bool speculative_verify = false,     // when true, saves committed idx_raw & replay keys for exact rollback
    const QsaPhotonCoarseHooks* photon = nullptr, // optional M4 Post-L2 PHOTON coarse Mode A/B + trace hooks
    const Tier2ColdKvPool* tier2 = nullptr        // optional M4 Tier-2 Host DRAM Cold KV overflow
);

// Commit accepted tokens `num_accepted` (in 1..total_verify) for all 10 QSA layers' indexer tail buffer
void launch_commit_qsa_indexer_state(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& weights,
    int past_len_before,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
);

// Temporary Milestone 2 Built-In MTP Drafter Helpers (unloaded in Milestone 3 for DFly2)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens);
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
);
void launch_mtp_prefill_chunk(
    const float* d_in_streams,   // [M, 8192] FP32 backbone streams for positions mtp_pos..mtp_pos+M-1
    const int64_t* tokens_next,  // [M] host token IDs for positions mtp_pos+1..mtp_pos+M
    int M,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
);

} // namespace hf
