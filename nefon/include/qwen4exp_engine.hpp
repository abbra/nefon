#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"
#include "qwen4exp_config.hpp"
#include "qwen4exp_moe.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace hf {
namespace qwen4exp {

struct Qwen4ExpCancelled : public std::exception {
    const char* what() const noexcept override { return "qwen4exp generation cancelled"; }
};

struct Qwen4ExpInitOptions {
    int device_id          = 0;
    int max_seq_len        = 65536;    // QSA INT8 KV cap (65536 = ~864 MiB VRAM; up to 262144)
    int prefill_chunk      = 8192;     // Super-chunk size (8192 amortizes off-VRAM MoE PCIe across 8K tokens; dense ops micro-batch at 1024!)
    size_t vram_arena_mib  = 0;        // 0 = auto (free VRAM - 640 MiB headroom)
    size_t moe_ram_gib     = 0;        // 0 = auto (MemAvailable - 8 GiB)
    bool enable_spec_verify = true;    // Allocate per-step recurrent checkpoints for lossless M<=7 speculative verify
    float moe_tail_skip    = 0.0f;     // Opt-in VRAM-aware cold tail skip threshold (0.0 = 100% lossless!)
    std::string hc_quant   = "q8";     // Load-time HC weight format: "q8" (default, lossless), "q4" (-300 MiB opt-in), "bf16"
    int prefix_cache_slots = 8;        // Zero-VRAM host-RAM prefix state ring cache slots (0 = disable; ~130 MiB per 4K prefix)
    size_t prefix_ram_mib  = 2048;     // Max host RAM for prefix state ring cache (MiB)
    bool enable_photon     = false;    // Training-free Post-L2 PHOTON C=4 Mode-B prefill (4x KV capacity, 2-4x long-ctx prefill!)
    int photon_compress    = 4;        // PHOTON compression factor C (2, 4, or 8; default 4)
    int photon_head_tokens = 256;      // Exact 1x head tokens preserved at prompt start
    int photon_tail_tokens = 512;      // Exact 1x tail tokens preserved at prompt end
    int photon_min_tokens  = 2048;     // Minimum prompt tokens before activating PHOTON
    std::string kv_cache_mode = "int8";// QSA KV cache format: "int8" (default), "k4v4", or "k4v2"
    int max_batch_slots    = 1;        // Continuous batching slots (1 = default; 2..4 via --max-batch)
    bool enable_ingraph_moe_cache = false; // Opt-in GPU-managed zero-copy InGraphMoeCache (--moe-cache-fit)
    int moe_fill_ctas      = 4;        // Fill kernel CTA count for InGraphMoeCache (--moe-fill-ctas)
};

struct Qwen4ExpPrefixCacheStats {
    bool     enabled    = false;
    int      live_slots = 0;
    int      max_slots  = 0;
    uint64_t hits       = 0;
    uint64_t saves      = 0;
    size_t   ram_bytes  = 0;
};

struct Qwen4ExpVerifyResult {
    static constexpr int MAX_OUT = 7;
    int32_t tokens[MAX_OUT] = {};
    int count      = 0; // Total tokens emitted (n_accepted + 1, range 1..draft_k+1)
    int n_drafts   = 0; // Draft tokens proposed
    int n_accepted = 0; // Draft tokens matched exactly (0..n_drafts)
};

// Standalone inference engine for Qwen3.8-Flash-Next (general.architecture = "qwen4exp",
// 125B-A6B MoE + 51B NVMe-mmap PLE N-gram table) with 3-tier VRAM/Host-RAM/NVMe MoE offloading.
class Qwen4ExpEngine {
public:
    Qwen4ExpEngine() = default;
    ~Qwen4ExpEngine();

    Qwen4ExpEngine(const Qwen4ExpEngine&) = delete;
    Qwen4ExpEngine& operator=(const Qwen4ExpEngine&) = delete;

    void init(const std::string& model_path, const Qwen4ExpInitOptions& opt = {});
    void release();

    // Reset KV cache, GDN/PLE recurrent states, and token history for a fresh sequence.
    void reset();

    // Optional mid-prefill cancellation callback (polled between chunks & every 4 layers).
    void set_cancel_check(std::function<bool()> fn) { cancel_check_ = std::move(fn); }

    // Multimodal visual embedding override (replaces <|image_pad|>/<|video_pad|> token embeddings
    // in order via a persistent cursor during prefill, forcing exact 1x resolution).
    void set_visual_embedding_override(int64_t image_pad_id, int64_t video_pad_id, std::vector<float> rows);
    void clear_visual_embedding_override();
    bool has_visual_override() const { return !vis_rows_.empty(); }

    // Prefill `num_tokens` starting at current `cur_pos_` (internally chunked).
    // If `h_logits_out != nullptr`, writes the final token's vocab_size FP32 logits to host.
    // Returns greedy argmax token ID of the final token.
    int32_t prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);

    // Prefill `num_tokens` without running the final LM head (for snapshotting shared prefixes).
    void prefill_no_logits(const int64_t* h_tokens, int num_tokens);

    // Training-Free Post-L2 PHOTON Mode-B middle sweep (C=4 default):
    // Runs L0 -> L1.PLE -> L1 -> L2 at exact 1x, RMS-preserving pools 4->1, then sweeps L3..L47 at 1/C!
    void forward_photon_middle(const int64_t* h_tokens, int num_tokens);

    bool photon_enabled() const { return enable_photon_; }
    int  photon_compress() const { return photon_compress_; }
    bool kv_is_k4v4() const { return kv_mode_ == 1; }
    int  kv_mode() const { return kv_mode_; }
    const char* kv_cache_mode() const { return (kv_mode_ == 2) ? "k4v2" : ((kv_mode_ == 1) ? "k4v4" : "int8"); }

    // Zero-VRAM Host-RAM Prefix State Ring Cache (GDN + PLE + QSA INT8/K4V4 KV snapshots):
    // Restores a 4K-token prefix in ~6 ms (~650K tok/s effective TTFT) with 0 B VRAM cost!
    bool save_prefix_snapshot();
    size_t restore_longest_prefix(const int64_t* prompt_ids, size_t prompt_len);
    void clear_prefix_cache();
    bool save_prefix_ring_disk(const std::string& path) const;
    size_t load_prefix_ring_disk(const std::string& path);
    Qwen4ExpPrefixCacheStats prefix_cache_stats() const;

    // Multi-slot continuous batching API (max_batch_slots = 1..4):
    int max_batch_slots() const { return max_batch_slots_; }
    int active_slot() const { return active_slot_; }
    void set_active_slot(int slot);
    void reset_slot(int slot);
    int slot_cur_pos(int slot) const;
    const std::vector<int64_t>& slot_history_ids(int slot) const;

    // Batched decode across B active slots (B = 1..max_batch_slots_):
    // Reads ALL 3.22 GiB dense weights, Shared Expert, LM head, and shared hot MoE experts ONCE for all B tokens!
    void decode_batch(const int* slot_ids, const int64_t* token_ids, int B,
                      float* h_logits_batch, int32_t* h_argmax_batch);

    // Single-token decode step at `cur_pos_`.
    // If `h_logits_out != nullptr`, copies vocab_size FP32 logits to host.
    // Returns greedy argmax token ID.
    int32_t decode_step(int64_t token_id, float* h_logits_out = nullptr);

    // Zero-VRAM prompt-lookup N-gram drafter (4-gram then 3-gram suffix match over history_ids_).
    // Returns number of draft tokens written to `out_draft` (0..max_k).
    int lookup_ngram_draft(int64_t pending_token, int max_k, int64_t* out_draft) const;

    // Lossless multi-token speculative verification (M = draft_k + 1 <= 5):
    // Runs [pending_token, draft_ids[0..draft_k-1]] in ONE forward pass (reading dense weights ONCE
    // via direct-quant small-M GEMM and MoE via TILE_T=8 grouped kernels!), verifies greedy argmax,
    // and instantly rewinds recurrent states (0.12 ms D2D, 0 replay) if n_accepted < draft_k.
    Qwen4ExpVerifyResult verify_draft_tokens(int64_t pending_token, const int64_t* draft_ids, int draft_k);

    // Lower-level speculative verification for custom temperature/top-p sampling:
    // Runs M = draft_k + 1 tokens saving per-step checkpoints and writes [M, vocab_size] logits to host.
    // Caller MUST subsequently call commit_verify_accept(n_accepted, draft_k, base_pos).
    void forward_verify_logits(int64_t pending_token, const int64_t* draft_ids, int draft_k,
                               float* h_logits_all_out, int32_t* h_argmax_all_out = nullptr);
    void commit_verify_accept(int n_accepted, int draft_k, int base_pos);

    static constexpr int MAX_SPEC_K = 6;
    static constexpr int MAX_SPEC_M = MAX_SPEC_K + 1;
    bool has_spec_verify() const { return d_gdn_state_hist_ != nullptr; }

    const Qwen4ExpConfig& config() const { return cfg_; }
    const GgufLoader& gguf() const { return gguf_; }
    const std::vector<int64_t>& history_ids() const { return history_ids_; }
    int cur_pos() const { return cur_pos_; }
    int max_seq_len() const { return max_seq_len_; }
    MoeCacheStats moe_stats() const { return moe_pool_.stats(); }
    void reset_moe_counters() { moe_pool_.reset_counters(); }
    bool ingraph_moe_cache_enabled() const { return moe_pool_.ingraph_enabled(); }
    bool ingraph_moe_cache_zero_copy() const { return moe_pool_.ingraph_zero_copy(); }
    void set_moe_tail_skip(float thresh);
    float moe_tail_skip() const { return moe_pool_.tail_skip_thresh(); }
    size_t arena_capacity_bytes() const { return arena_.capacity(); }
    size_t arena_used_bytes() const { return arena_.used(); }
    size_t dense_vram_bytes() const { return dense_vram_bytes_; }

private:
    struct QuantWeight {
        void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;
        int cols = 0;
    };

    struct HcWeights {
        float* norm = nullptr;      // [hc_flat] F32
        QuantWeight down;           // [hc_rank, hc_flat]
        QuantWeight up;             // [hc_flat, hc_rank]
        QuantWeight inject;         // [hc_mult, hc_flat] (ptr == nullptr for final output_hc)
    };

    struct LayerWeights {
        bool is_qsa = false;
        int ordinal = 0;

        HcWeights hc_attn;
        HcWeights hc_ffn;

        // GDN weights (when !is_qsa)
        QuantWeight gdn_qkv;        // [10240, 2560]
        QuantWeight gdn_gate;       // [6144, 2560]
        QuantWeight gdn_alpha;      // [48, 2560]
        QuantWeight gdn_beta;       // [48, 2560]
        QuantWeight gdn_out;        // [2560, 6144]
        float* gdn_conv1d = nullptr;// [10240, 4] F32
        float* gdn_a      = nullptr;// [48] F32 (already -exp(A_log))
        float* gdn_dt_bias = nullptr;// [48] F32
        float* gdn_norm   = nullptr;// [128] F32

        // QSA weights (when is_qsa)
        QuantWeight qsa_q;          // [12288, 2560]
        QuantWeight qsa_k;          // [512, 2560]
        QuantWeight qsa_v;          // [512, 2560]
        QuantWeight qsa_out;        // [2560, 6144]
        float* qsa_q_norm = nullptr;// [256] F32
        float* qsa_k_norm = nullptr;// [256] F32
        QuantWeight idx_q_proj;     // [512, 2560]
        QuantWeight idx_k_proj;     // [128, 2560]
        float* idx_q_norm = nullptr;// [128] F32
        float* idx_k_norm = nullptr;// [128] F32

        // MoE router + shared expert (dense, always VRAM-resident)
        QuantWeight router;         // [512, 2560]
        QuantWeight shexp_gate_inp; // [1, 2560]
        QuantWeight shexp_gate;     // [640, 2560]
        QuantWeight shexp_up;       // [640, 2560]
        QuantWeight shexp_down;     // [2560, 640]
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    QuantWeight upload_hc_tensor(const std::string& name, int rows, int cols, uint32_t target_type);
    float* upload_f32_tensor(const std::string& name);

    void run_hc_mix(const HcWeights& hc, const float* y_prev, const float* post_prev,
                    float* mixed_out, float* post_out, int M, int tok_offset = 0);
    void gather_ple_cpu(int past_len, int M);
    void begin_ple_gather_async(int past_len, int M);
    void join_ple_gather();
    void run_ple_layer(const int64_t* new_tokens, int past_len, int M, bool save_spec_hist);
    void run_layer_multi(int l, int M, int past_len, float coarse_c,
                         const float*& pend_y, const float*& pend_post,
                         float*& cur_post, float*& alt_post, bool save_spec_hist,
                         double& t_hc, double& t_gdn, double& t_qsa, double& t_router_sh, double& t_moe,
                         bool prof);
    void forward_chunk(const int64_t* h_tokens, int M, bool compute_logits,
                       float* h_logits_out, int32_t* argmax_out,
                       bool all_token_logits = false, bool save_spec_hist = false);

    GgufLoader gguf_;
    Qwen4ExpConfig cfg_;
    Qwen4ExpInitOptions opt_;
    StaticGpuArena arena_;
    Qwen4ExpMoePool moe_pool_;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    // Dense weights in VRAM
    QuantWeight w_embd_;
    QuantWeight w_output_;
    HcWeights w_output_hc_;
    std::vector<LayerWeights> layers_;

    // PLE dense weights (at cfg_.ple_layer_idx) + NVMe mmap pointer to per_layer_token_embd.weight
    QuantWeight w_ple_key_;         // [10240, 2560]
    QuantWeight w_ple_val_;         // [2560, 2560]
    __half* w_ple_conv1d_ = nullptr;// [10240, 4] F16
    float* w_ple_norm_k_  = nullptr;// [10240] F32
    float* w_ple_norm_q_  = nullptr;// [10240] F32
    float* w_ple_norm_c_  = nullptr;// [10240] F32
    const uint8_t* ple_table_mmap_ = nullptr;
    uint32_t ple_table_type_ = 0;
    size_t ple_row_bytes_ = 0;
    int64_t ple_total_rows_ = 0;

    // Recurrent states (VRAM) + per-step checkpoints for instant lossless speculative rollback
    int max_batch_slots_      = 1;
    int active_slot_          = 0;
    float* d_gdn_state_base_      = nullptr;
    float* d_gdn_conv_state_base_ = nullptr;
    float* d_ple_conv_state_base_ = nullptr;
    __half* d_idx_raw_base_       = nullptr;
    int8_t* d_k_cache_base_       = nullptr;
    int8_t* d_v_cache_base_       = nullptr;
    __half* d_k_scales_base_      = nullptr;
    __half* d_v_scales_base_      = nullptr;
    __half* d_idx_pool_base_      = nullptr;
    float* d_kv_logit_bias_base_  = nullptr;
    size_t k_slot_elems_          = 0;
    size_t v_slot_elems_          = 0;
    size_t sc_slot_elems_         = 0;
    size_t ip_slot_elems_         = 0;
    std::vector<int> slot_cur_pos_;
    std::vector<std::vector<int64_t>> slot_history_ids_;

    float* d_gdn_state_       = nullptr; // active slot view [num_gdn, 48, 128, 128]
    float* d_gdn_conv_state_  = nullptr; // active slot view [num_gdn, 10240, 3]
    float* d_ple_conv_state_  = nullptr; // [10240, 9]
    float* d_gdn_state_hist_  = nullptr; // [MAX_SPEC_K, num_gdn, 48, 128, 128]
    float* d_gdn_conv_hist_   = nullptr; // [MAX_SPEC_K, num_gdn, 10240, 3]
    float* d_ple_conv_hist_   = nullptr; // [MAX_SPEC_K, 10240, 9]
    __half* d_idx_raw_hist_   = nullptr; // [MAX_SPEC_K, num_qsa, 4, 128]
    size_t gdn_state_elems_   = 0;
    size_t gdn_conv_elems_    = 0;
    size_t ple_conv_elems_    = 0;
    size_t idx_raw_elems_     = 0;

    // QSA INT8 / KVarN K4V4 / K4V2 KV cache + indexer pool (VRAM)
    int kv_mode_ = 0;                 // 0 = int8, 1 = k4v4, 2 = k4v2
    size_t k_bytes_per_head_ = 256;   // 256 (INT8), 128 (K4V4/K4V2)
    size_t v_bytes_per_head_ = 256;   // 256 (INT8), 128 (K4V4), 64 (K4V2)
    size_t sc_halfs_per_head_ = 8;    // 8 (INT8), 16 (K4V4/K4V2: scale+min)
    int max_seq_len_ = 0;
    int max_blocks_  = 0;
    int8_t* d_k_cache_   = nullptr; // [num_qsa, max_seq, 2, 256]
    int8_t* d_v_cache_   = nullptr; // [num_qsa, max_seq, 2, 256]
    __half* d_k_scales_  = nullptr; // [num_qsa, max_seq, 2, 8]
    __half* d_v_scales_  = nullptr; // [num_qsa, max_seq, 2, 8]
    __half* d_idx_pool_  = nullptr; // [num_qsa, max_blocks, 128]
    __half* d_idx_raw_   = nullptr; // [num_qsa, 4, 128]

    // Activation & GEMM scratch (VRAM): MoE super-chunk up to 8192, dense micro-batches at 1024!
    int max_chunk_   = 8192;
    int dense_chunk_ = 512;
    int32_t* d_tok_ids_      = nullptr; // [max_chunk]
    float* d_streams_        = nullptr; // [max_chunk, 10240]
    float* d_normed_         = nullptr; // [max_chunk, 10240]
    float* d_hc_t_           = nullptr; // [max_chunk, 320]
    float* d_hc_up_          = nullptr; // [max_chunk, 10240]
    float* d_post_a_         = nullptr; // [max_chunk, 4]
    float* d_post_b_         = nullptr; // [max_chunk, 4]
    float* d_mixed_          = nullptr; // [max_chunk, 2560]
    float* d_sublayer_y_     = nullptr; // [max_chunk, 2560]
    float* d_buf_a_          = nullptr; // [max_chunk, 12288] (qkv / qg / ple_key)
    float* d_buf_b_          = nullptr; // [max_chunk, 6144]  (z_gate / q / gdn_out / qsa_out)
    float* d_buf_c_          = nullptr; // [max_chunk, 6144]  (q_gate / ple_gated_high)
    float* d_buf_d_          = nullptr; // [max_chunk, 10240] (ple_gated / ple_normed_conv)
    float* d_kv_tmp_k_       = nullptr; // [max_chunk, 512]
    float* d_kv_tmp_v_       = nullptr; // [max_chunk, 512]
    float* d_gdn_alpha_      = nullptr; // [max_chunk, 48]
    float* d_gdn_beta_       = nullptr; // [max_chunk, 48]
    float* d_gdn_g_          = nullptr; // [max_chunk, 48]
    float* d_idx_q_          = nullptr; // [max_chunk, 512]
    float* d_idx_k_          = nullptr; // [max_chunk, 128]
    float* d_idx_scores_     = nullptr; // [max_chunk, max_blocks]
    int32_t* d_idx_topk_     = nullptr; // [max_chunk, 512]
    int32_t* d_idx_counts_   = nullptr; // [max_chunk]
    float* d_router_logits_  = nullptr; // [max_chunk, 512]
    int32_t* d_topk_ids_     = nullptr; // [max_chunk, 10]
    float* d_topk_weights_   = nullptr; // [max_chunk, 10]
    float* d_shexp_logit_    = nullptr; // [max_chunk]
    float* d_shexp_gate_     = nullptr; // [max_chunk, 640]
    float* d_shexp_up_       = nullptr; // [max_chunk, 640]
    float* d_shexp_out_      = nullptr; // [max_chunk, 2560]
    float* d_logits_         = nullptr; // [vocab_size]
    int32_t* d_argmax_       = nullptr; // [1]

    __nv_bfloat16* d_x_bf16_ = nullptr; // [max_chunk, 12288]
    __nv_bfloat16* d_w_bf16_ = nullptr; // [32M] BF16 (64 MiB GEMM tile scratch)
    __nv_bfloat16* d_y_bf16_ = nullptr; // [max_chunk, 12288]
    size_t w_bf16_elems_     = 0;

    // Host buffers for PLE & token history
    std::function<bool()> cancel_check_;
    void check_cancelled();
    int64_t vis_image_pad_id_ = -1;
    int64_t vis_video_pad_id_ = -1;
    std::vector<float> vis_rows_;
    size_t vis_cursor_ = 0;
    std::vector<int64_t> history_ids_;
    std::vector<float> h_ple_emb_;
    float* h_ple_emb_pinned_ = nullptr;
    // Lock-free per-worker L3-resident direct-mapped PLE row cache (12 workers x 2048 rows x 160 F32 = 15 MiB RAM, 0 B VRAM)
    static constexpr int PLE_CACHE_WORKERS = 12;
    static constexpr int PLE_CACHE_SLOTS   = 2048;
    std::vector<int64_t> ple_cache_keys_;
    std::vector<float>   ple_cache_vals_;
    std::thread          ple_gather_thread_;
    bool                 ple_gather_active_ = false;
    int cur_pos_ = 0;
    size_t dense_vram_bytes_ = 0;
    bool initialized_ = false;

    // Per-layer M=1 static HIP/CUDA Graphs (pure single-stream kernel graphs: zero cross-stream events!)
    void destroy_m1_graphs();
    bool use_m1_graphs_ = false;
    std::vector<cudaGraphExec_t> m1_graph_a_; // GDN: HC_attn..ResolveSlots; QSA: HC_ffn..ResolveSlots
    std::vector<cudaGraphExec_t> m1_graph_b_; // All layers: SharedExp + MoE VRAM-hit experts
    cudaGraphExec_t m1_head_graph_ = nullptr; // Final output_hc + LM head GEMV + argmax

    // Zero-VRAM Host-RAM Prefix State Ring Cache (LRU)
    struct PrefixSnapshot {
        std::vector<int64_t> tokens;
        std::vector<float>   gdn_state;
        std::vector<float>   gdn_conv_state;
        std::vector<float>   ple_conv_state;
        std::vector<__half>  idx_raw;
        std::vector<int8_t>  qsa_k;
        std::vector<int8_t>  qsa_v;
        std::vector<__half>  qsa_ks;
        std::vector<__half>  qsa_vs;
        std::vector<__half>  qsa_idx_pool;
        std::vector<float>   kv_logit_bias;
        int                  kv_pos   = 0;
        int                  n_blocks = 0;
        uint64_t             last_use = 0;
        size_t               bytes    = 0;
    };
    int prefix_max_slots_ = 0;
    size_t prefix_max_ram_bytes_ = 0;
    size_t prefix_ram_used_ = 0;
    uint64_t prefix_clock_ = 0;
    uint64_t prefix_hits_ = 0;
    uint64_t prefix_saves_ = 0;
    std::vector<PrefixSnapshot> prefix_ring_;

    // Training-Free Post-L2 PHOTON state (0 B VRAM when enable_photon_ == false!)
    bool enable_photon_       = false;
    int  photon_compress_     = 4;
    int  photon_head_tokens_  = 256;
    int  photon_tail_tokens_  = 512;
    int  photon_min_tokens_   = 2048;
    int  photon_coarse_cap_   = 4096;
    float* d_kv_logit_bias_   = nullptr; // [max_seq_len_] FP32 (+log(C) for Mode-B coarse slots, 0 for exact)
    __nv_bfloat16* d_photon_coarse_ = nullptr; // [photon_coarse_cap_, hc_flat_dim] BF16 (80 MiB compact staging)
};

} // namespace qwen4exp
} // namespace hf
