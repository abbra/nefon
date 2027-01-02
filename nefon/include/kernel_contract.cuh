#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdlib>

#include "hyperfold_config.hpp"
#include "kvarn_kv.cuh"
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

    // Transient verify replay ring for M <= 16 tokens (~864 KiB total):
    // Stores post-conv (q, k, v, g, beta) for the last speculative verify step so partial accept (a < K)
    // replays only tokens 0..a across all 30 layers simultaneously in ~18 us!
    static constexpr int MAX_VERIFY_TOK = 16;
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
// Compressed indexer key storage mode: NEFON_QSA_IDX_INT8=1 opts into symmetric
// per-block INT8 keys (128 B + 2 B scale) scored with v_dot4 / __dp4a, halving
// indexer bandwidth & VRAM at long context. Default 0 keeps the FP16 idx_pool
// path bit-identical.
// ============================================================================
inline bool qsa_idx_int8_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_QSA_IDX_INT8");
        return s != nullptr && *s != '\0' && std::atoi(s) != 0;
    }();
    return enabled;
}

// ============================================================================
// Dedicated Paged INT8 QSA KV Cache + Block Indexer Arena (~5,225 MiB)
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
    // NEFON_QSA_IDX_INT8=1 alternative to `idx_pool` (allocated instead of it, ~49% smaller):
    int8_t* idx_pool_i8       = nullptr; // [10][num_pages][64][128] symmetric INT8 block keys, 128 B aligned/block
    half*   idx_pool_i8_scale = nullptr; // [10][num_pages][64] per-block scale = max_abs / 127 (clamped >= 1e-6)

    // LazyPHOTON On-Demand Decode-Time Exact KV Materialization telemetry (~0.35% of KV pool):
    uint8_t*  d_exact_blk_mask   = nullptr; // [max_blocks] 1 = exact 1x KV, 0 = coarse PHOTON Skip-KV
    uint32_t* d_unexact_blk_hits = nullptr; // [max_blocks] accumulated Top-512 block hits during decode
    int32_t*  d_lazy_max_blk     = nullptr; // [1] active compressed block upper bound (0 when inactive!)
    int       max_blocks         = 0;

    // Issue #32: Opt-in Attention-Matching Spill Compaction telemetry & bias-aware scoring
    // (allocated ONLY when --prefix-spill-compact is active -> 0 bytes / 0 overhead when OFF!).
    uint32_t* d_blk_sel_hits     = nullptr; // [max_blocks] cumulative QSA Top-512 selection count per 4-tok block
    half*     tok_attn_bias      = nullptr; // [10][max_tokens][2] FP16 per-token log-mass logit bias (+beta / -1e4 mask)
    bool      has_compacted_bias = false;   // true iff at least one promoted compacted chunk wrote non-zero tok_attn_bias

    int num_pages = 0;
    int max_tokens = 0;
    int seq_len = 0;            // committed token count currently in KV cache

    // Optional KVarN (K4V2 / K4V4, G=128) KV cache storage (replaces k_int8/v_int8/k_scale/v_scale):
    kvarn::KVarNMode kvarn_mode = kvarn::KVarNMode::OFF;
    int kvarn_num_tiles   = 0;  // num_pages * 2 (128 tokens/tile)
    int kvarn_tile_bytes  = 0;
    int kvarn_max_slots   = 1;  // number of batch slots allocated for sink/tail buffers
    uint8_t* kvarn_tiles  = nullptr; // [10][kvarn_num_tiles][2][kvarn_tile_bytes]
    half* k_kvarn_sink    = nullptr; // [kvarn_max_slots][10][128][2][256] rotated FP16 sink tile 0
    half* v_kvarn_sink    = nullptr; // [kvarn_max_slots][10][128][2][256] rotated FP16 sink tile 0
    half* k_kvarn_tail    = nullptr; // [kvarn_max_slots][10][256][2][256] rotated FP16 256-slot tail ring
    half* v_kvarn_tail    = nullptr; // [kvarn_max_slots][10][256][2][256] rotated FP16 256-slot tail ring
    float* kvarn_rot_scratch = nullptr; // [16 * 2][128][256] FP32 shared quantizer scratch

    void init_from_remaining_arena(StaticGpuArena& arena, kvarn::KVarNMode mode = kvarn::KVarNMode::OFF,
                                   int num_batch_slots = 1, bool enable_spill_compact = false);
    int idx_reuse_num_blks = 0;            // host telemetry (device cnt is authoritative)
    int idx_reuse_base_pos = -1;           // logical past_len at snapshot (-1 = none)
    int32_t* idx_reuse_top_blks = nullptr; // [QSA_IDX_TOPK_BLOCKS] selected block snapshot (MTP only)
    int32_t* idx_reuse_cnt = nullptr;      // [1] snapshot selection count (MTP only)

    void reset() { seq_len = 0; ring_wrapped_flag = 0; idx_reuse_base_pos = -1; idx_reuse_num_blks = 0; has_compacted_bias = false; }

    // Optional windowed sliding sink+ring mode (MTP drafter KV cache only; default off).
    // Logical position -> physical slot mapping is identity while logical_pos < max_tokens,
    // then wraps inside [ring_sink .. max_tokens). Non-MTP caches keep ring_sink = -1.
    int ring_sink = -1;            // >= 0 => ring enabled; number of permanent sink tokens
    int ring_len = 0;              // max_tokens - ring_sink (or max_tokens for no-sink fallback)
    int ring_wrapped_flag = 0;     // sticky host flag: a write reached logical pos >= max_tokens
    int32_t* slot_logical_pos = nullptr; // [max_tokens] logical pos per physical slot, -1 = empty
    bool ring_enabled() const { return ring_sink >= 0 && ring_len > 0 && slot_logical_pos != nullptr; }
    void reset_ring(cudaStream_t stream = nullptr);
};

// ============================================================================
// EXL3 sm_86 Kernels (Regime A Decode/Verify M<=8 & Regime B Prefill M>=64)
// ============================================================================
void launch_wht128_in_f16(
    const half* x, const half* suh, half* x_rot,
    int M, int K, cudaStream_t stream
);

// Multi-suh input rotation for 2 projections sharing the same x (bit-exact, count=2).
// Writes x_rot_all layout [2, M, K] (projection 0 at offset 0, projection 1 at M*K).
void launch_wht128_in_multi_f16_pair(
    const half* x,
    const half* suh0,
    const half* suh1,
    half* x_rot_all,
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
    cudaStream_t stream,
    bool input_prerotated = false
);

// Dequantize a 128-aligned row chunk `[n_offset .. n_offset + chunk_n)` of an EXL3 linear
// with output WHT-128 + svh folded into FP16 `d_w_eff [chunk_n, w.in_features]`.
void launch_exl3_dequant_wht_svh_chunk_f16(
    const Exl3Linear& w,
    int n_offset,
    int chunk_n,
    half* d_w_eff,
    cudaStream_t stream
);

// Batched Grouped MoE Prefill (M > 8): reads each active 4-bpw expert once per <=16-token group!
void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas = nullptr
);

// PEFT Shared-Expert LoRA delta additions (portable CUDA/HIP kernels for M <= MAX_VERIFY_TOK or cublas==nullptr;
// optional cuBLAS/hipBLAS GEMM for eager prefill M > MAX_VERIFY_TOK).
void launch_shared_lora_gate_up_add(
    const half* x_f16,
    const SharedExpLoraWeights& lora,
    float* gate_f32,
    float* up_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas = nullptr,
    cudaStream_t stream = nullptr
);

void launch_shared_lora_down_add(
    const half* h_act_f16,
    const SharedExpLoraWeights& lora,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas = nullptr,
    cudaStream_t stream = nullptr
);

// Input is ALREADY suh * x -> WHT-128 rotated: decode path for M <= 8, prefill path for M > 8.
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
    // Optional fused SiLU(proj0) * proj1 -> FP16 output (when count == 2 && out_n[0] == out_n[1]):
    half*       fuse_silu_mul_out = nullptr;
    // Optional SwiGLU clamp limit (0.0 = disabled; >0 = clamp g<=lim, |u|<=lim matching DSV41 swiglu_limit):
    float       fuse_silu_clamp   = 0.0f;
};

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream
);

// Additive k-bit (4, 5, 6) multi-projection launcher (delegates 6-bit directly to launch_exl3_multi_linear_6bit).
void launch_exl3_multi_linear_kbit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    int bits,
    cudaStream_t stream
);

struct Exl3GroupOp {
    static constexpr int kMaxBatch = 24;
    int count = 0;
    int K = 0;
    int N = 0;
    int bits = 0;
    const uint16_t* trellis[kMaxBatch] = {};
    const half*     suh[kMaxBatch]     = {};
    const half*     svh[kMaxBatch]     = {};
    const half*     x[kMaxBatch]       = {};
    float*          y_f32[kMaxBatch]   = {};
    half*           y_f16[kMaxBatch]   = {};
};

void launch_exl3_group_linear(
    const Exl3GroupOp& op,
    void* scratch,
    int M,
    cudaStream_t stream
);

// Device-resident descriptor for zero-sync / CUDA-Graph-safe grouped EXL3 linear (used by DSV41 MoE).
// Kernels read d_op->count on device and early-exit for b >= d_op->count.
struct Exl3DevGroupOp {
    static constexpr int kMaxBatch = 96;
    int count;
    int pad;
    const uint16_t* trellis[kMaxBatch];
    const half*     suh[kMaxBatch];
    const half*     svh[kMaxBatch];
    const half*     x[kMaxBatch];
    float*          y_f32[kMaxBatch];
};

void launch_exl3_group_linear_dev(
    const Exl3DevGroupOp* d_op,
    void* scratch,
    int max_batch,
    int K,
    int N,
    int bits,
    int M,
    cudaStream_t stream
);

// Additive flat-CSR variable-M fused MoE descriptor & launcher (DSV41; Qwen4 untouched).
// Eliminates M=T bucket padding and fuses gate/up WHT+SwiGLU+down_suh and down WHT+scatter.
struct Exl3FlatMoeOp {
    static constexpr int kMaxExp = 192;  // T <= 32, top_k <= 6 (with <=8-row chunking)
    static constexpr int kMaxRows = 192; // sum(m_cnt) <= T * top_k <= 192
    int32_t num_exp;                     // unique resident expert chunks U <= 192
    int32_t total_rows;                  // total resident (token, expert) pairs R <= 192
    const uint16_t* w1_tr[kMaxExp];
    const half*     w1_suh[kMaxExp];
    const half*     w1_svh[kMaxExp];
    const uint16_t* w3_tr[kMaxExp];
    const half*     w3_suh[kMaxExp];
    const half*     w3_svh[kMaxExp];
    const uint16_t* w2_tr[kMaxExp];
    const half*     w2_suh[kMaxExp];
    const half*     w2_svh[kMaxExp];
    int32_t row_off[kMaxExp];
    int32_t m_cnt[kMaxExp];
    int32_t tok_row[kMaxRows];
    int32_t exp_of_row[kMaxRows];
    float   row_wt[kMaxRows];
};

void launch_exl3_flat_moe_dev(
    const Exl3FlatMoeOp* d_op,
    const half* d_x_f16,       // [T, H]
    float* d_out_f32,          // [T, H] (accumulated into in-place, deterministic per token)
    void* scratch,             // >= 32 MiB
    int max_exp,
    int max_rows,
    int T,
    int H,
    int inter,
    int bits_gu,
    int bits_dn,
    float swiglu_limit,
    cudaStream_t stream,
    cudaEvent_t ev_wait_down = nullptr  // split-join: gate the down MMA on this event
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
    cudaEvent_t ev_join = nullptr,
    int fuse_override = -1,
    cublasHandle_t cublas = nullptr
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
    cudaEvent_t ev_join = nullptr,
    int fuse_override = -1,
    cublasHandle_t cublas = nullptr
);

// Task 8: In-Graph MoE Cache forward (trellis streamed through `cache`, suh/svh resident in `moe`).
// M <= 8: 100% CUDA-Graph-capturable 2-pass split-join + overlapped shared expert.
// 9 <= M <= 32: micro-batched in chunks of <= 8 (also CUDA-Graph-capturable).
// M > 32: delegates to launch_moe_prefill_cached using Task 7 borrowed-VRAM wave streaming.
class InGraphMoeCache;
void launch_moe_forward_cached(
    int layer_id,
    InGraphMoeCache& cache,
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    cublasHandle_t cublas = nullptr
);

void launch_moe_prefill_cached(
    int layer_id,
    InGraphMoeCache& cache,
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas = nullptr
);

// Test-only: runs M=1 Router GEMV + Top-8 epilogue (fuse_override: -1=env, 0=baseline, 1=fused).
void test_launch_moe_router_top8_m1(
    const half* x,
    const MoEWeights& moe,
    int32_t* topk_ids,
    float* topk_weights,
    float* shared_scale,
    void* scratch,
    int fuse_override,
    cudaStream_t stream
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

// GPU symmetric group-wise INT8 quantizer for GatedResidualWeights (1 CTA per group of group_size elements).
void launch_quantize_hc_f16_to_i8(
    const half* src_f16,
    int8_t* dst_i8,
    float* dst_scale,
    int num_groups,
    int group_size,
    cudaStream_t stream
);

// GPU symmetric group-32 Q4 quantizer for GatedResidualWeights (HF_HC_Q4=1; 2x smaller than INT8).
void launch_quantize_hc_f16_to_q4_g32(
    const half* src_f16,
    uint8_t* dst_q4,
    half* dst_scale,
    int num_groups_32,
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

// Compact inter-layer residual stream storage modes (Issue #28):
//   0 = OFF (FP32 baseline, 32,768 B/tok)
//   1 = INT8_B128 (block-128 symmetric INT8 + FP16 scale, 8,320 B/tok, 3.94x reduction, 7-bit mantissa)
//   2 = FP8_E4M3  (block-128 OCP E4M3FN + FP16 scale,     8,320 B/tok, 3.94x reduction, hardware sm_89+/gfx1200)
//   3 = FP16      (direct FP16 streams,                  16,384 B/tok, 2.00x reduction, 10-bit mantissa)
enum class HcStreamMode : int {
    OFF       = 0,
    INT8_B128 = 1,
    FP8_E4M3  = 2,
    FP16      = 3,
};

struct HcFp8Streams {
    static constexpr int GROUP_SIZE = 128;
    static constexpr int NUM_GROUPS = ModelConfig::HIDDEN_SIZE / GROUP_SIZE; // 16
    uint8_t*     data   = nullptr; // [M, 4, 2048] bytes (INT8/FP8) or halfs (FP16)
    half*        scales = nullptr; // [M, 4, 16]   FP16 per-128 scales (INT8/FP8)
    HcStreamMode mode   = HcStreamMode::INT8_B128;
};

// Runtime toggle `NEFON_HC_FP8_STREAMS=0|int8|fp8|fp16` (default OFF=FP32 accumulator;
// opt-in compact streams). M=1 hardware dp4a/sudot4 HC path is controlled by `NEFON_HC_DP4A=1/0` (default 1).
HcStreamMode hc_fp8_streams_mode();
inline bool hc_fp8_streams_enabled() { return hc_fp8_streams_mode() != HcStreamMode::OFF; }

void launch_pack_streams_f32_to_fp8(
    const float* streams_f32,        // [M, 4, 2048] FP32
    const HcFp8Streams& streams_fp8, // [M, 4, 2048] E4M3 + [M, 4, 16] FP16 scales
    int M,
    cudaStream_t stream
);

void launch_unpack_streams_fp8_to_f32(
    const HcFp8Streams& streams_fp8, // [M, 4, 2048] E4M3 + [M, 4, 16] FP16 scales
    float* streams_f32,              // [M, 4, 2048] FP32
    int M,
    cudaStream_t stream
);

void launch_gated_residual_mix_fp8(
    const HcFp8Streams& streams_fp8, // [M, 4, 2048] E4M3 updated in-place if y_prev != nullptr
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
    uint32_t span_reset_mask = 0xFFFFFFFFu,
    const int32_t* d_branch_b_idx = nullptr,
    half* const* batch_ple_conv_ptrs = nullptr
);

// Test-only: runs the fused PLE key/value projection kernel for M tokens
// (exercised by tests/test_ple_decode_parity.cu).
void test_launch_ple_key_val_proj_decode(
    const half* emb_f16,      // [M, PLE_EMBED_DIM]
    const half* key_proj,     // [HC_FLAT_DIM, PLE_EMBED_DIM]
    const half* value_proj,   // [HIDDEN_SIZE, PLE_EMBED_DIM]
    float* key_out,          // [M, HC_FLAT_DIM]
    float* val_out,          // [M, HIDDEN_SIZE]
    int M,
    cudaStream_t stream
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
    const half* s_anchor_layer_f16 = nullptr,        // optional [32, 128, 128] FP16 stationary GDN seed for span refresh!
    const int32_t* d_branch_b_idx = nullptr,         // optional 2-branch tree verify fork index (0 = linear; >0 = slot forks from 0)
    float* const* batch_gdn_state_ptrs = nullptr,    // optional [M] per-request base ptrs to [30][32][128][128] FP32 states
    half* const*  batch_gdn_conv_ptrs = nullptr      // optional [M] per-request base ptrs to [30][8192][3] FP16 conv states
);

// Compact winning Branch B slots `[branch_b_idx .. branch_b_idx + count - 1]` ->
// `[fork_depth + 1 .. fork_depth + count]` in GDN + PLE replay rings before partial commit.
void launch_compact_recurrent_branch_b(
    DualSlotRecurrentState& state,
    int branch_b_idx,
    cudaStream_t stream,
    int fork_depth = 0,
    int count = 1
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
// Install / clear the Interleaved-MRoPE position override read by the QSA RoPE kernels
// (see qsa_paged_int8.cu). d_table: [count][3] = (t, h, w) per prompt slot in device
// memory (must stay valid until cleared); nullptr restores plain text behaviour.
void qsa_set_rope_override(const int32_t* d_table, int32_t count, int32_t delta);

void launch_qsa_kvarn_write_and_flush(
    const half* k_new,
    const half* v_new,
    half* k_sink,
    half* v_sink,
    half* k_tail,
    half* v_tail,
    uint8_t* kvarn_tiles,
    float* rot_scratch,
    int M,
    int past_len,
    const int32_t* d_past_len,
    int max_tokens,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    int pp_scale_override = -1,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_past_len = nullptr,
    const int32_t* d_batch_kv_base = nullptr,
    int slot_kv_cap = 0,
    size_t slot_sink_stride = 0,
    size_t slot_tail_stride = 0,
    const int32_t* const* d_batch_page_table_ptrs = nullptr,
    const int32_t* d_prefill_page_table = nullptr
);

// Host-callable Split-KV QSA KVarN attention (used by parity tests; no cross-TU __global__ launch).
void launch_qsa_kvarn_splitkv_attend_test(
    const float* q_buf,
    const half* k_sink,
    const half* v_sink,
    const half* k_tail,
    const half* v_tail,
    const uint8_t* kvarn_tiles,
    const half* gate_f16,
    const half* suh,
    half* attn_f16,
    void* scratch,
    int M,
    int past_len,
    int S_SPLITS,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    bool hoist_wht = true,
    const int32_t* d_batch_slot_ids = nullptr,
    const int32_t* d_batch_past_len = nullptr,
    const int32_t* d_batch_kv_base = nullptr,
    size_t slot_sink_stride = 0,
    size_t slot_tail_stride = 0
);

void launch_qsa_lora_qkv_add(
    const half* x_f16,
    const QsaLoraWeights& lora,
    float* qg_f32,
    float* k_f32,
    float* v_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode = -1
);

void launch_qsa_lora_o_add(
    const half* attn_f16,
    const QsaLoraWeights& lora,
    bool prerotated,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode = -1
);

struct QsaBatchDesc {
    const int32_t* d_past_len = nullptr;     // [M] logical pos before this token
    const int32_t* d_kv_base  = nullptr;     // [M] physical token base = slot * slot_kv_cap (fallback when page tables unused)
    half* const*   d_idx_raw_ptrs = nullptr; // [M] per-request base ptrs to [10][4][128] FP16
    int            slot_kv_cap = 0;          // per-slot token capacity (multiple of 256)
    const int32_t* d_slot_ids = nullptr;     // [M] batch slot index 0..max_batch_slots-1 (for KVarN sink/tail)
    const int32_t* const* d_page_table_ptrs = nullptr; // [M] optional ptr to [max_pages] physical 256-tok page IDs (Issue #35 CoW)
    int            max_pages = 0;            // entries per slot page table (max logical tokens = max_pages * 256)
};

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
    const Tier2ColdKvPool* tier2 = nullptr,       // optional M4 Tier-2 Host DRAM Cold KV overflow
    const int32_t* d_branch_b_idx = nullptr,      // optional 2-branch tree verify fork index (0 = linear; >0 = slot forks from 0)
    const QsaBatchDesc* batch_desc = nullptr,     // optional continuous-batching per-slot descriptor (M=1..8 independent reqs)
    int kv_base_offset = 0,                       // optional page-aligned KV offset for single-slot prefill into slot s > 0
    half* idx_raw_override = nullptr,             // optional [10][4][128] idx_raw buffer for single-slot prefill into slot s > 0
    int hoist_wht_override = -1,                  // optional split-KV KVarN inverse-WHT hoist override (-1 env, 0 off, 1 on)
    int kv_slot_id = 0,                           // optional slot index 0..max_batch_slots-1 for single-slot prefill KVarN sink/tail
    int idx_reuse_mode = 0,                       // MTP Step-0 indexer reuse: 0 normal, 1 snapshot step-0, 2 reuse+patch
    const int32_t* d_prefill_page_table = nullptr // optional [max_pages] physical 256-tok page map for CoW prefill_slot
);

// Copy leading `n_tokens` (1..256) of physical page `src_page` into `dst_page` across all 10 QSA layers
// (INT8 K/V + scales + FP16/INT8 indexer pool, or KVarN 128-tok tiles) for CoW partial tail page privatization.
void launch_qsa_copy_kv_page_partial(
    QsaPagedKvCache& kv,
    int dst_page,
    int src_page,
    int n_tokens,
    cudaStream_t stream
);

// Copy per-slot KVarN sink [10, 128, 2, 256] and tail [10, 256, 2, 256] FP16 buffers from parent to child slot.
void launch_qsa_copy_kvarn_slot_buffers(
    QsaPagedKvCache& kv,
    int dst_slot,
    int src_slot,
    cudaStream_t stream
);

// Issue #35 GPU parity test hook (defined in csrc/attention/qsa_paged_int8.cu):
// Verifies paged-table QSA KV store, indexer pool update, batch indexer scoring, dense/sparse
// batch attention, and partial-page CoW copy against contiguous single-stream reference.
int test_qsa_paged_cow_gpu_parity();

// ---------------------------------------------------------------------------
// NEFON_QSA_IDX_INT8 test hooks (defined in csrc/attention/qsa_paged_int8.cu).
// They expose the INT8 indexer quantizer/scorer so tests link nefon_core
// without including the kernel translation unit (zero duplicate symbols).
// ---------------------------------------------------------------------------
// Symmetric per-block quantization of FP16 pooled keys [num_blocks][128] ->
// INT8 keys + per-block half scale = max_abs / 127 (clamped >= 1e-6).
void test_qsa_idx_quantize_i8(
    const half* d_keys_f16, int8_t* d_keys_i8, half* d_scales,
    int num_blocks, cudaStream_t stream
);
// INT8 indexer scoring with the production dispatch (MF warp kernel for M <= 8,
// generic kernel otherwise): scores[M][score_stride], exact causal -1e30 mask.
void test_qsa_idx_score_i8(
    const float* d_q, const int8_t* d_keys_i8, const half* d_k_scale,
    float* d_scores, int M, int num_blocks, int score_stride, int past_len,
    cudaStream_t stream
);

// Compact winning Branch B slots `[branch_b_idx .. branch_b_idx + count - 1]` ->
// `[fork_depth + 1 .. fork_depth + count]` in QSA KV + indexer before partial commit.
// PHOTON-DSA v3: Score last P query tokens against compressed-region QSA Indexer keys [comp_blk_start .. comp_blk_start + n_tiles*12)
// and reduce per 48-token tile into `out_tile_scores[n_tiles]`.
void launch_qsa_probe_idx_tile_scores(
    const half* x_f16,
    const QSAWeights& qsa,
    int qsa_ord,
    const QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,
    int P,
    int q_past_len,
    int comp_blk_start,
    int n_tiles,
    float* out_tile_scores,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
);

void launch_compact_qsa_branch_b(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& weights,
    int past_len_before,
    int branch_b_idx,
    cudaStream_t stream,
    const Tier2ColdKvPool* tier2 = nullptr,
    int fork_depth = 0,
    int count = 1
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

// Built-in / Sidecar EXL3 MTP Drafter Helpers (Issue #33)
bool mtp_catchup_enabled();
kvarn::KVarNMode mtp_kvarn_env_mode();
int test_mtp_ring_catchup_gpu_parity();

// Issue #32 GPU parity helper: verifies QSA selection-frequency hit counter (`d_blk_sel_hits`)
// and bias-aware QSA decode/prefill attention (`tok_attn_bias` +beta & masked duplicate slots).
int test_attn_match_qsa_bias_gpu_parity();
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens,
                       kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF);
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
    int32_t* d_out_tok_i32 = nullptr,
    int idx_reuse_mode = 0
);
// Graph-capturable MTP draft packet (Issue #29): holds per-step device-resident logical
// positions and chained draft token IDs so a single CUDA/HIP Graph runs all k=1..7 draft steps
// with zero host launch gaps and zero per-step D2H syncs.
struct alignas(256) MtpGraphPacket {
    static constexpr int MAX_DRAFT_STEPS = 8;
    int32_t step_pos[MAX_DRAFT_STEPS];
    int64_t draft_toks[MAX_DRAFT_STEPS + 1]; // [0]=pending_token, [k+1]=argmax(step k)
};

// Runtime toggle `NEFON_MTP_GRAPH=1/0` (default 1; =0 restores eager per-step MTP draft loop).
bool mtp_graph_enabled();

// Graph-capturable single MTP draft step reading `*d_tok_id` from zero-copy mapped BF16
// `d_embed_mapped` and `*d_mtp_pos` on GPU, writing greedy argmax to `*d_out_tok_i64`.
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

// SpinorMind-enhanced QSA top-512 selector wrapper (adaptive K_dyn + 1-hop coherent anchor expansion)
void launch_qsa_select_top512_blocks_spinor(
    const float* scores,
    int32_t* sel_blocks,
    int32_t* sel_counts,
    int past_len,
    int M,
    int score_stride,
    bool enable_adaptive_k,
    int min_k,
    bool enable_wavefront,
    float wavefront_tau,
    const half* idx_pool,
    int vram_blocks,
    cudaStream_t stream
);

// Issue #34: Optional Unique Routed-Expert Fan-Out Telemetry for MoE Verify (`M = 1..16`).
// Disabled by default (`NEFON_MOE_FANOUT_TELEMETRY=0`) for zero runtime overhead; when enabled,
// tracks exact unique active routed experts per verify width M across all MoE layers.
struct MoeVerifyFanoutStats {
    static constexpr int MAX_M = 16;
    bool enabled = false;
    uint64_t calls[MAX_M + 1] = {};
    uint64_t unique_experts_sum[MAX_M + 1] = {};
    uint64_t total_calls = 0;
    uint64_t total_unique_experts = 0;
};

bool moe_verify_fanout_telemetry_enabled();
void set_moe_verify_fanout_telemetry(bool enabled);
void reset_moe_verify_fanout_stats();
MoeVerifyFanoutStats get_moe_verify_fanout_stats();
void record_moe_verify_fanout_from_counts(const int32_t* d_expert_counts, int M, cudaStream_t stream);

} // namespace hf
