#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <string>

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
    uint32_t version;          // 1
    uint32_t hidden_size;      // 2048
    uint32_t num_streams;      // 4
    uint32_t compress_factor;  // 8
    uint32_t chunk_gate_dim;   // 256
    uint32_t chunk_refine_dim; // 512
    uint32_t skip_hidden_dim;  // 1024
    uint32_t skip_out_dim;     // 1152 (512 K + 512 V + 128 IdxK)
    uint32_t num_gdn_layers;   // 30
    uint32_t num_qsa_layers;   // 10
};

struct PhotonGdnLayerGate {
    const float* decay_mult = nullptr; // [32] exp(log_decay_mult), ~8.0 for C=8 post-L2 GDN layers
    const float* beta_bias  = nullptr; // [32] additive pre-sigmoid bias on b_t
    const float* v_scale    = nullptr; // [32] multiplicative value write scale
    const float* c_eff      = nullptr; // [32] closed-form multi-step Delta-rule exponent: beta_eff = 1 - (1 - beta)^c_eff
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

    void load(const std::string& hfp_path, StaticGpuArena& arena, cudaStream_t stream);
};

// Optional hook passed into launch_qsa_forward during Post-L2 PHOTON coarse sweep (L3..L39):
//   - Applies chunk-center RoPE `p_m = coarse_base_pos + 8*m + 3.5` to Q_coarse
//   - Writes Mode A exact-position KV + Indexer keys [coarse_base_pos .. coarse_base_pos + 8*M_c - 1]
//     from (K_coarse_raw, V_coarse, idx_k_coarse_raw) + SkipKV_MLP(h_bar_2) BEFORE attention!
//   - Or Mode B RecGen: stores 1 compressed KV slot per 8-token chunk (8x VRAM capacity -> 3.6M tokens!)
struct QsaPhotonCoarseHooks {
    const PhotonQsaSkipLayer* skip_layer = nullptr; // nullptr => Mode B RecGen only (no Skip-KV)
    const half* h_bar_2 = nullptr;                  // [8 * M_c, 2048] FP16 post-L2 collapsed hidden states
    int coarse_base_pos = 0;                        // exact token start position of this macro-window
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
    //   idx_pool[10, cold_max_tokens / 4, 128]
    int8_t* d_k_int8   = nullptr;
    int8_t* d_v_int8   = nullptr;
    half*   d_k_scale  = nullptr;
    half*   d_v_scale  = nullptr;
    half*   d_idx_pool = nullptr;

    bool owns_mapping = false;
    void init_from_mapped_region(void* mapped_host_ptr, size_t bytes, int vram_cap_tokens);
    void init(int vram_cap_tokens, size_t max_host_bytes, bool strict_hugepages = false);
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

// Mode B RecGen Compaction: collapses `num_exact_tokens` (multiple of 8) in QsaPagedKvCache
// from exact 1x slots into 1/8 compressed RecGen summary slots (dequant -> mean-pool 8->1 -> requant INT8)
// freeing 87.5% of VRAM KV space to reach 2M-3.8M tokens purely in VRAM!
void launch_photon_mode_b_compact(
    QsaPagedKvCache& kv,
    int num_exact_tokens,           // multiple of 8 (prefix region to compact 8->1)
    cudaStream_t stream
);

} // namespace hf
