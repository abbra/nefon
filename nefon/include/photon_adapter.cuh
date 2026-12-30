#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

namespace hf {

// ============================================================================
// Post-L2 PHOTON Adapter Binary Format (`.hfp`, ~79.6 MiB <= 248 MiB budget)
// Strictly applied AFTER Layer 2 (L0 -> L1.ple -> L1 -> L2 run at exact 1x!):
//   1. Context Chunker (C = 8): 4-stream collapse + content-gated attention pool
//      + per-stream SwiGLU/SiLU bottleneck residual refinement (2048->512->2048)
//   2. 30x GDN Coarse Jump-Step Gates: per-layer, per-head (log_decay_mult, beta_bias, v_scale)
//   3. 10x QSA Layer-2 Skip-KV MLPs (Mode A exact-position high-recall):
//      RMSNorm(h_bar^(2)[t]) -> 2048 -> 1024 (SiLU) -> 1152 [dK_raw(512) | dV(512) | dIdxK_raw(128)]
//      added onto coarse (K_c, V_c, idx_k_c) BEFORE exact k_norm + exact position-t NEOX RoPE!
// ============================================================================
struct PhotonHeader {
    char     magic[4];         // "HFP4"
    uint32_t version;          // 1 (HFP4) or 2 (HFP5)
    uint32_t hidden_size;      // 2048
    uint32_t num_streams;      // 4
    uint32_t compress_factor;  // 8
    uint32_t chunk_gate_dim;   // 256
    uint32_t chunk_refine_dim; // 512
    uint32_t skip_hidden_dim;  // 1024 or 1536
    uint32_t skip_out_dim;     // 1152 (512 K + 512 V + 128 IdxK)
    uint32_t num_gdn_layers;   // 30
    uint32_t num_qsa_layers;   // 10
};

// Optional 32-byte trailing calibration footer appended after standard HFP4/HFP5 payload.
// Legacy .hfp files without this footer continue to load unchanged (has_fingerprint = false).
struct PhotonFooter {
    char     magic[4];           // "HFFP"
    uint32_t version;            // 1
    uint64_t model_fingerprint;  // Deterministic FNV-1a 64-bit checkpoint fingerprint
    uint32_t calib_tokens;       // Total tokens used during on-device self-calibration
    uint32_t calib_steps;        // AdamW steps per QSA Skip-KV layer
    float    final_mse;          // Mean calibrated Skip-KV MSE across all 10 QSA layers
    uint32_t reserved;           // 0
};
static_assert(sizeof(PhotonFooter) == 32, "PhotonFooter must be 32 bytes");

struct PhotonGdnLayerGate {
    const float* decay_mult   = nullptr; // [32] exp(log_decay_mult), ~8.0 for C=8 post-L2 GDN layers
    const float* beta_bias    = nullptr; // [32] additive pre-sigmoid bias on b_t
    const float* v_scale      = nullptr; // [32] multiplicative value write scale
    const float* c_eff        = nullptr; // [32] closed-form multi-step Delta-rule exponent: beta_eff = 1 - (1 - beta)^c_eff
    const uint8_t* step_spans = nullptr; // optional [M] per-step span {1, 4, 8} for mixed 1:1/4:1/8:1 PHOTON (Issue #24)
};

struct PhotonQsaSkipLayer {
    const float* norm_w       = nullptr; // [2048] (HFP4) or [8, 2048] phase-r RMSNorm weight (HFP5)
    const half*  w1           = nullptr; // [skip_hidden, 2048] FP16 (row-major out x in)
    const half*  w2           = nullptr; // [1152, skip_hidden] FP16 (row-major out x in: 512 dK | 512 dV | 128 dIdxK)
    const float* conv_w       = nullptr; // [4, 2048] FP32 4-tap causal depthwise conv1d over h_bar_2 (HFP5)
    const float* diff_w       = nullptr; // [2048] FP32 intra-chunk mean-differential scale (HFP5)
    const float* pos_bias     = nullptr; // [8, 2048] FP32 intra-chunk phase-r post-norm bias (HFP5)
    const float* coarse_alpha = nullptr; // [8, 3] FP32 causal left-chunk coarse interpolation weights (K, V, IdxK) (HFP5)
    int  skip_hidden          = 1024;    // 1024 or 1536/2048 from PhotonHeader::skip_hidden_dim
    bool is_v3                = false;   // true when loaded from HFP5 v2+ adapter
};

struct PhotonAdapterWeights {
    bool loaded = false;
    bool chunker_fast_rmspool = false;   // true when gate/refine MLPs are zero -> 1-kernel fused RMS-preserving pool!
    PhotonHeader hdr{};

    // 1. Post-L2 Chunker (C = 8)
    const float* collapse_w      = nullptr; // [4] FP32 stream collapse weights -> h_bar^(2)
    const float* gate_norm_w     = nullptr; // [2048] FP32
    const half*  gate_w1         = nullptr; // [256, 2048] FP16
    const half*  gate_w2         = nullptr; // [4, 256] FP16 (per-stream content score)
    const float* gate_pos_bias   = nullptr; // [4, 8] FP32 (per-stream positional bias in chunk)
    const float* refine_norm_w[4]= {};      // [2048] FP32 per stream
    const half*  refine_down[4]  = {};      // [512, 2048] FP16 per stream
    const half*  refine_up[4]    = {};      // [2048, 512] FP16 per stream

    // 2. 30x GDN Coarse Jump-Step Gates (layers 0..2 unused since L0..L2 are exact 1x!)
    PhotonGdnLayerGate gdn_gates[ModelConfig::NUM_GDN_LAYERS];

    // 3. 10x QSA Layer-2 Skip-KV MLPs
    PhotonQsaSkipLayer qsa_skip[ModelConfig::NUM_QSA_LAYERS];

    size_t total_vram_bytes = 0;
    bool has_fingerprint = false;
    uint64_t model_fingerprint = 0;

    void load(const std::string& hfp_path, StaticGpuArena& arena, cudaStream_t stream,
              uint64_t expected_model_fingerprint = 0);
};

// ============================================================================
// Issue #25: Host-Side PHOTON `.hfp` Representation, Fingerprint & On-Device GPU Calibrator
// ============================================================================
struct PhotonHostGdnGate {
    std::vector<float> decay_mult; // [32]
    std::vector<float> beta_bias;  // [32]
    std::vector<float> v_scale;    // [32]
    std::vector<float> c_eff;      // [32] (used by HFP5)
};

struct PhotonHostQsaSkip {
    std::vector<float>    norm_w;       // [2048] (HFP4) or [8*2048] (HFP5)
    std::vector<float>    pos_bias;     // [8*2048] (HFP5)
    std::vector<float>    conv_w;       // [4*2048] (HFP5)
    std::vector<float>    diff_w;       // [2048]   (HFP5)
    std::vector<float>    coarse_alpha; // [8*3]    (HFP5)
    std::vector<uint16_t> w1;           // [SH * 2048] FP16 raw bits
    std::vector<uint16_t> w2;           // [1152 * SH] FP16 raw bits
};

struct PhotonHostAdapter {
    PhotonHeader hdr{};
    bool is_hfp5 = true;

    std::vector<float>    collapse_w;      // [4]
    std::vector<float>    gate_norm_w;     // [2048]
    std::vector<uint16_t> gate_w1;         // [256 * 2048]
    std::vector<uint16_t> gate_w2;         // [4 * 256]
    std::vector<float>    gate_pos_bias;   // [4 * 8]
    std::vector<float>    refine_norm_w[4];// [2048]
    std::vector<uint16_t> refine_down[4];  // [512 * 2048]
    std::vector<uint16_t> refine_up[4];    // [2048 * 512]

    PhotonHostGdnGate gdn_gates[ModelConfig::NUM_GDN_LAYERS];
    PhotonHostQsaSkip qsa_skip[ModelConfig::NUM_QSA_LAYERS];
};

struct PhotonSkipCalibMetrics {
    float raw_mse    = 0.0f; // MSE of uncalibrated coarse KV vs exact KV
    float interp_mse = 0.0f; // MSE after closed-form coarse_alpha causal interpolation
    float warm_mse   = 0.0f; // MSE of initial W1/W2 before ridge/AdamW (0 if cold-start)
    float ridge_mse  = 0.0f; // MSE after closed-form cuBLAS/hipBLAS ridge initializer
    float final_mse  = 0.0f; // Final MSE after AdamW + FP16 quantization
    float r2         = 0.0f; // Fraction of residual variance explained (1 - final/interp)
};

// Deterministic 64-bit checkpoint fingerprint from config.json + sorted shard names & sizes.
uint64_t compute_model_fingerprint(const std::string& model_dir);

// Construct a clean HFP5 v2 adapter initialized for on-device self-calibration.
PhotonHostAdapter make_default_photon_adapter_hfp5(uint32_t skip_hidden_dim = 1024);

// Binary serializer & reader for HFP4/HFP5 `.hfp` files (with optional 32-byte PhotonFooter).
void save_photon_adapter_hfp(const std::string& path, const PhotonHostAdapter& ad,
                             const PhotonFooter* footer = nullptr);
void read_photon_adapter_hfp(const std::string& path, PhotonHostAdapter& out,
                             PhotonFooter* footer_out = nullptr);

// On-device GPU calibrator for one QSA Skip-KV MLP layer (`q = 0..9`):
//   1. Closed-form per-phase `coarse_alpha[8, 3]` (HFP5)
//   2. Exact runtime feature extraction (`photon_skip_v3_conv_diff_rmsnorm_kernel` / RMSNorm)
//   3. In-VRAM cuBLAS/hipBLAS ridge-regression initializer + FP64 Cholesky solve for W2
//   4. `adam_steps` mini-batch GPU AdamW loop updating W1 & W2 with cosine LR decay
//   5. Quantizes calibrated W1/W2 back to FP16 in `skip`.
PhotonSkipCalibMetrics calibrate_photon_qsa_skip_layer_gpu(
    int N_tokens,                         // multiple of 8
    const uint16_t* h_hbar2_f16,          // [N_tokens, 2048] FP16
    const uint16_t* h_exact_qsa_f16,      // [N_tokens, 1152] FP16
    const uint16_t* h_coarse_qsa_f16,     // [N_tokens / 8, 1152] FP16
    PhotonHostQsaSkip& skip,
    int skip_hidden,
    bool is_v3,
    int adam_steps,
    int batch_size,
    float lr,
    float ridge_lambda,
    float weight_decay,
    uint32_t seed,
    cudaStream_t stream
);

// Optional hook passed into launch_qsa_forward during Post-L2 PHOTON coarse sweep (L3..L39):
//   - Applies chunk-center RoPE `p_m = coarse_base_pos + 8*m + 3.5` to Q_coarse
//   - Writes Mode A exact-position KV + Indexer keys [coarse_base_pos .. coarse_base_pos + 8*M_c - 1]
//     from (K_coarse_raw, V_coarse, idx_k_coarse_raw) + SkipKV_MLP(h_bar_2) BEFORE attention!
//   - Or Mode B RecGen: stores 1 compressed KV slot per 8-token chunk (8x VRAM capacity -> 3.6M tokens!)
struct QsaPhotonCoarseHooks {
    const PhotonQsaSkipLayer* skip_layer = nullptr; // nullptr => Mode B RecGen only (no Skip-KV)
    const half* h_bar_2 = nullptr;                  // [8 * M_c, 2048] FP16 post-L2 collapsed hidden states
    int coarse_base_pos = 0;                        // exact token start position of this macro-window
    int coarse_c        = 8;                        // compression ratio C (8 default; 2/4/8 for v4 experiments)
    bool mode_b_recgen  = false;                    // true => write 1 compressed KV slot per chunk
    // Optional capture buffers for offline 4-GPU PHOTON distillation trace dumping:
    half* dump_k_raw_out     = nullptr;             // [M, 512] FP16 (exact or coarse)
    half* dump_v_out         = nullptr;             // [M, 512] FP16
    half* dump_idx_k_raw_out = nullptr;             // [M, 128] FP16
    bool  trace_attend_exact_kv = false;            // Pass 2 trace: chunk-center RoPE (8m+3.5) over Pass-1 exact KV!
    // Optional QSA Block Indexer excess accumulator for Stage 3a/3b Sparse Exact KV Refinement:
    float* probe_blk_excess    = nullptr;           // [probe_prefix_blocks] FP32 atomicAdd accumulator
    int    probe_blk_start     = 0;                 // compressed middle start block (eff_start / 4)
    int    probe_prefix_blocks = 0;                 // compressed middle end block ((eff_start + N_pre) / 4)
    int    probe_m_start       = 0;                 // query offset inside current chunk to begin probing
    // Optional Batched Stage 3b / LazyPHOTON Span Refresh: M = num_spans_64 * 64 tokens at 4-aligned starts!
    const int32_t* span_starts_64  = nullptr;       // [num_spans_64] device array of 64-tok chunk start positions
    int            num_spans_64    = 0;
    int            max_span_end_pos= 0;             // max(p0 + 64) across all chunks
    int            span_halo_tokens= 0;             // causal warm-up prefix on island-start chunks (e.g. 16)
    uint32_t       span_reset_mask = 0xFFFFFFFFu;   // bit c = 1 => chunk c starts a new disjoint island; 0 => contiguous!
    // Optional LSA pre-RoPE indexer query capture (zero overhead when nullptr):
    //   In launch_qsa_forward: [M, 4, 128] FP16 pre-RoPE RMSNorm(q) * idx_q_norm_p1
    //   In forward_tokens:     [10, total_M, 4, 128] FP16 (per-layer stride = dump_idx_q_layer_stride elems)
    half*          dump_idx_q_nope_out     = nullptr;
    size_t         dump_idx_q_layer_stride = 0;
    // Optional Issue #24 Mixed 1:1 / 4:1 / 8:1 Entropy-Gated PHOTON Schedule:
    // When mixed_win_tokens > 0, each step m in [0..M-1] has its exact logical RoPE center
    // `d_step_rope_pos[m]`, causal upper token bound `d_step_causal_end[m]`, and span `d_step_span[m]`
    // in {1, 4, 8}, while `d_tok_to_step[rel_t]` maps every token in [0..mixed_win_tokens-1] to step m.
    const float*   d_step_rope_pos         = nullptr; // [M] FP32 exact logical RoPE center
    const int32_t* d_step_causal_end       = nullptr; // [M] INT32 last logical token covered by step m
    const int32_t* d_tok_to_step           = nullptr; // [mixed_win_tokens] INT32 token -> step index
    const uint8_t* d_step_span             = nullptr; // [M] UINT8 span in {1, 4, 8}
    int            mixed_win_tokens        = 0;       // 0 => legacy uniform coarse_c schedule
};

// ============================================================================
// Tier-2 Host DRAM Cold QSA KV Pool (20 GiB 2MB HugePages, cudaHostRegisterMapped)
// Seamlessly extends Mode-A exact QSA KV beyond single-RTX 3090 VRAM (~460K tokens)
// up to 1.5M-2.0M+ tokens with zero-copy on-demand PCIe Gen4 block access!
// ============================================================================
struct Tier2ColdKvPool {
    bool enabled = false;
    int vram_token_cap  = 0;  // tokens [0 .. vram_token_cap - 1] reside in GPU GDDR6X VRAM
    int cold_max_tokens = 0;  // tokens [vram_token_cap .. vram_token_cap + cold_max_tokens - 1] in 2MB HugePages
    size_t host_bytes   = 0;
    void* host_base     = nullptr;
    bool used_hugetlb   = false;

    // Device-accessible mapped pointers (via cudaHostGetDevicePointer) for zero-copy GPU QSA read/write!
    // Layout per QSA layer (10 layers):
    //   k_int8  [10, cold_max_tokens, 2, 256]
    //   v_int8  [10, cold_max_tokens, 2, 256]
    //   k_scale [10, cold_max_tokens, 2, 8]
    //   v_scale [10, cold_max_tokens, 2, 8]
    //   idx_pool[10, cold_max_tokens / 4, 128] (in VRAM when has_vram_idx == true!)
    int8_t* d_k_int8   = nullptr;
    int8_t* d_v_int8   = nullptr;
    half*   d_k_scale  = nullptr;
    half*   d_v_scale  = nullptr;
    half*   d_idx_pool = nullptr;

    // Optional Tier-1 VRAM Hot Structures (MFlashKV-style DRAM-tier acceleration):
    //   1) VRAM-resident idx_pool (0.625 KiB/tok across 10 QSA layers -> eliminates PCIe indexer GEMM!)
    //   2) GPU-native CLOCK-1 VRAM Hot Block Cache (32K-64K tok/layer -> 95-98% VRAM hit, CUDA-Graph safe!)
    //   3) 4,096-token VRAM Local-Tail Ring Buffer (42.5 MiB -> 100% VRAM hit for DFly2 + local tail!)
    static constexpr int MAX_MISS_PER_CALL = 16384;
    static constexpr int LOCAL_RING_TOKENS = 4096;
    static constexpr int LOCAL_RING_MASK   = LOCAL_RING_TOKENS - 1;
    bool      has_vram_idx            = false;
    bool      has_vram_idx_i8         = false;
    int8_t*   d_idx_i8                = nullptr; // [10, cold_blks, 128] INT8 quantized VRAM idx_pool (0.3125 KiB/tok!)
    half*     d_idx_sc                = nullptr; // [10, cold_blks] FP16 per-block max-abs/127 scale (0.0049 KiB/tok!)
    int       cache_blocks_per_layer  = 0;     // e.g., 8192 blocks = 32,768 tok/layer (~325 MiB total)
    int8_t*   d_ring_k                = nullptr; // [10, 4096, 2, 256] (20 MiB VRAM)
    int8_t*   d_ring_v                = nullptr; // [10, 4096, 2, 256] (20 MiB VRAM)
    half*     d_ring_ks               = nullptr; // [10, 4096, 2, 8]   (1.25 MiB VRAM)
    half*     d_ring_vs               = nullptr; // [10, 4096, 2, 8]   (1.25 MiB VRAM)
    int8_t*   d_cache_k               = nullptr; // [10, cache_blks * 4, 2, 256]
    int8_t*   d_cache_v               = nullptr; // [10, cache_blks * 4, 2, 256]
    half*     d_cache_ks              = nullptr; // [10, cache_blks * 4, 2, 8]
    half*     d_cache_vs              = nullptr; // [10, cache_blks * 4, 2, 8]
    int32_t*  d_blk_to_slot           = nullptr; // [10, cold_max_tokens / 4] (-1 = cold in DRAM)
    int32_t*  d_slot_to_blk           = nullptr; // [10, cache_blks] (-1 = empty)
    uint8_t*  d_slot_ref              = nullptr; // [10, cache_blks] (CLOCK 1-bit ref)
    uint32_t* d_slot_gen              = nullptr; // [10, cache_blks] (intra-call pin generation)
    int32_t*  d_clock_hand            = nullptr; // [10]
    uint32_t* d_gen_counter           = nullptr; // [10]
    int32_t*  d_miss_cb               = nullptr; // [MAX_MISS_PER_CALL]
    int32_t*  d_miss_slot             = nullptr; // [MAX_MISS_PER_CALL]
    int32_t*  d_miss_cnt              = nullptr; // [1]

    bool owns_mapping = false;
    void init_from_mapped_region(void* mapped_host_ptr, size_t bytes, int vram_cap_tokens);
    void init(int vram_cap_tokens, size_t max_host_bytes, bool strict_hugepages = false);
    void init_vram_hot_tier(StaticGpuArena& arena, int cache_blks_per_layer, bool vram_idx,
                            bool idx_i8 = true, size_t min_kv_reserve_bytes = (768ULL << 20));
    static size_t estimate_host_bytes_for_tokens(int cold_tokens);
    static size_t estimate_vram_hot_tier_bytes(int cold_tokens, int cache_blks_per_layer, bool vram_idx, bool idx_i8);
    void reset_cache(cudaStream_t stream);
    void sync_local_ring_from_cold(int seq_len, cudaStream_t stream);
    void destroy();
    ~Tier2ColdKvPool() { destroy(); }
};

// ============================================================================
// Post-L2 PHOTON CUDA Kernels
// ============================================================================

// Collapse post-L2 4-stream tensor H^(2) [N_sub, 4, 2048] FP32 (N_sub multiple of 8):
//   - Writes h_bar^(2) [N_sub, 2048] FP16 (exact 1x lexical/Engram stream for Skip-KV)
//   - Writes H_coarse  [N_sub / 8, 4, 2048] FP32 (C=8 content-gated + refined coarse stream for L3..L39)
void launch_photon_chunk_post_l2(
    const float* d_streams_in,      // [N_sub, 4, 2048] FP32
    const PhotonAdapterWeights& ph,
    half* d_h_bar_out,              // [N_sub, 2048] FP16
    float* d_coarse_streams_out,    // [N_sub / 8, 4, 2048] FP32
    void* d_scratch,                // >= 32 MiB
    cublasHandle_t cublas,
    int N_sub,
    cudaStream_t stream
);

// Mode A High-Recall Skip-KV Writer:
// Given coarse QSA projections (K_coarse_raw[M_c, 512], V_coarse[M_c, 512], idx_k_coarse_raw[M_c, 128])
// and exact 1x h_bar^(2) [8*M_c, 2048] FP16:
//   - Runs SkipKV MLP (2048 -> 1024 SiLU -> 1152) via 142-TFLOPS cuBLAS FP16 GEMMs
//   - Adds coarse + skip residuals, applies EXACT qsa.k_norm_p1 + exact position-t NEOX RoPE,
//     quantizes per-32-group INT8 K & V into QsaPagedKvCache (and Tier-2 Cold KV if pos >= vram_cap!)
//   - Pools every 4 consecutive exact idx_k_raw -> exact idx_k_norm_p1 + block-start RoPE -> idx_pool!
void launch_photon_skip_kv_write_mode_a(
    const float* k_coarse_raw,      // [M_c, 512] FP32
    const float* v_coarse,          // [M_c, 512] FP32
    const float* idx_qk_coarse,     // [M_c, 640] FP32 (raw K at cols 512..639)
    const half* h_bar_2,            // [8*M_c, 2048] FP16
    const PhotonQsaSkipLayer& skip,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,   // optional Tier-2 HugePage overflow
    int base_token_pos,             // exact starting token position (multiple of 8)
    int M_c,                        // number of C=8 chunks
    void* d_scratch,                // >= 64 MiB
    cublasHandle_t cublas,
    cudaStream_t stream
);

// Issue #24: Post-L2 Surprisal / Hidden-Delta Gate (GPU):
// Measures per-8-token-group mean normalized hidden delta `||h_t - h_{t-1}||_2 / (||h_t||_2 + eps)`
// directly on exact Post-L2 `h_bar_2` [N_tok, 2048] FP16 -> `d_delta_out` [N_tok / 8] FP32.
void launch_photon_post_l2_surprisal(
    const half* d_h_bar_2,          // [N_tok, 2048] FP16
    float* d_delta_out,             // [N_tok / 8] FP32
    int N_tok,                      // positive multiple of 8
    cudaStream_t stream
);

// Issue #24: Mixed 1:1 / 4:1 / 8:1 Post-L2 Chunker (GPU):
// Pools FP16 Post-L2 4-stream tensor `d_h2_streams_f16` [win_tokens, 4, 2048] according to
// per-step `(d_step_tok_start[m], d_step_span[m])` where span in {1, 4, 8}:
//   - span == 1: exact verbatim copy (zero pooling distortion)
//   - span == 4: RMS-energy-preserving 4->1 weighted pool
//   - span == 8: RMS-energy-preserving 8->1 weighted pool
void launch_photon_mixed_pool_post_l2(
    const half* d_h2_streams_f16,   // [win_tokens, 4, 2048] FP16
    const float* d_gate_pos_bias,   // [4, 8] FP32 (optional, nullptr => uniform weights)
    const int32_t* d_step_tok_start,// [M_sched] INT32 window-relative start token
    const uint8_t* d_step_span,     // [M_sched] UINT8 span in {1, 4, 8}
    float* d_mixed_streams_out,     // [M_sched, 4, 2048] FP32
    int M_sched,
    cudaStream_t stream
);

// Issue #24: Mixed 1:1 / 4:1 / 8:1 Mode-A Skip-KV Writer (GPU):
// For `span == 1` steps writes exact (k_step_raw, v_step, idx_k_step_raw) directly with zero
// Skip-KV approximation; for `span == 4` and `span == 8` steps applies exact-position Mode-A
// Skip-KV residuals from `h_bar_2` with exact `k_norm_p1` and true logical `pos_id` NEOX RoPE!
void launch_photon_skip_kv_mixed_write_mode_a(
    const float* k_step_raw,        // [M_sched, 512] FP32
    const float* v_step,            // [M_sched, 512] FP32
    const float* idx_qk_step,       // [M_sched, 640] FP32 (raw K at cols 512..639)
    const half* h_bar_2,            // [win_tokens, 2048] FP16
    const int32_t* d_tok_to_step,   // [win_tokens] INT32
    const uint8_t* d_step_span,     // [M_sched] UINT8
    const PhotonQsaSkipLayer& skip,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,
    int base_token_pos,
    int win_tokens,
    int M_sched,
    void* d_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
);

// Mode B RecGen Compaction: collapses `num_exact_tokens` (multiple of 8) in QsaPagedKvCache
// from exact 1x slots into 1/8 compressed RecGen summary slots (dequant -> mean-pool 8->1 -> requant INT8)
// freeing 87.5% of VRAM KV space to reach 2M-3.8M tokens purely in VRAM!
void launch_photon_mode_b_compact(
    QsaPagedKvCache& kv,
    int num_exact_tokens,           // multiple of 8 (prefix region to compact 8->1)
    cudaStream_t stream
);

// Direct GPU launchers for Tier-2 hot-tier unit tests (CLOCK-LFU resolver & INT8 indexer scorer).
void launch_tier2_clock_resolve(
    const Tier2ColdKvPool& tier2,
    int qsa_ord,
    const int32_t* sel_blks,
    const int32_t* sel_cnts,
    int M,
    int past_len,
    bool has_local_ring,
    cudaStream_t stream
);

void launch_qsa_indexer_score_m1(
    const float* idx_q_f32,
    const half* idx_pool_l,
    float* scores_out,
    int past_len,
    int score_stride,
    int vram_blocks,
    const half* t2_idx_l,
    const int8_t* t2_idx_i8_l,
    const half* t2_idx_sc_l,
    cudaStream_t stream
);

} // namespace hf
