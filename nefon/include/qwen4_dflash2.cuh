#pragma once

#include "arena_allocator.cuh"
#include "hyperfold_config.hpp"
#include "safetensors_loader.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace hf {

// Native Qwen4-35B-A3B DFlash-2 Block-8 Speculative Drafter (RadixArk/Qwen4-35B-A3B-Dflash2):
//   - 5 sliding-window (2048) GQA layers (16 Q / 2 KV heads, head_dim=128, H=2048, inter=6144)
//   - Grouped dynamic 2-tap depthwise conv (group_size=16) around attention & MLP
//   - Taps 5 target QSA layers [19, 23, 27, 31, 35] -> fc [2048, 10240] -> hidden_norm
//   - Bilinear CandidateSelector lattice walk (rank=256, top_k=16) over target lm_head candidates
//   - Shares target embed_tokens + lm_head (0 extra embed/unembed VRAM; codebooks stay in mmap)
class Qwen4DFlash2 {
public:
    static constexpr int NUM_TAPS        = 5;
    static constexpr int NUM_LAYERS      = 5;
    static constexpr int H               = 2048;
    static constexpr int H_Q             = 16;
    static constexpr int H_KV            = 2;
    static constexpr int HEAD_DIM        = 128;
    static constexpr int INTER           = 6144;
    static constexpr int SWA             = 2048;
    static constexpr int BLOCK_SIZE      = 8;
    static constexpr int MAX_DRAFT       = BLOCK_SIZE - 1; // 7
    static constexpr int CONV_TAPS       = 2;
    static constexpr int CONV_GROUP_SIZE = 16;
    static constexpr int CONV_NUM_GROUPS = H / CONV_GROUP_SIZE; // 128
    static constexpr int CONV_PROJ_OUT   = 2 * CONV_TAPS * CONV_NUM_GROUPS; // 512
    static constexpr int SEL_RANK        = 256;
    static constexpr int SEL_TOP_K       = 16;
    static constexpr int MASK_TOKEN_ID   = 248077;

    Qwen4DFlash2() = default;
    ~Qwen4DFlash2();

    Qwen4DFlash2(const Qwen4DFlash2&) = delete;
    Qwen4DFlash2& operator=(const Qwen4DFlash2&) = delete;

    // Load model.safetensors (+ optional config.json) from `path` (file or directory).
    void init(const std::string& path, StaticGpuArena& arena, int max_tap_chunk, cudaStream_t stream);
    void release();
    void reset();

    bool loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int ctx_len() const { return ctx_len_; }
    int mask_token_id() const { return mask_token_id_; }
    const int* target_layer_ids() const { return tap_layers_; }

    // Map target layer index l in [0..39] -> tap slot [0..4], or -1 if not tapped.
    int tap_slot_for_layer(int l) const {
        for (int i = 0; i < NUM_TAPS; ++i) {
            if (tap_layers_[i] == l) return i;
        }
        return -1;
    }

    // Capture collapsed hidden state of target layer `l` for `M` tokens into `d_taps_`:
    //   h[t, d] = sum_{s=0..3} (d_streams[t, s, d] + pend_post[t, s] * pend_y[t, d])
    void capture_tap(
        int tap_slot,
        const float* d_streams,
        const float* pend_y,
        const float* pend_post,
        int M,
        cudaStream_t stream);

    // Project `M` captured tokens in `d_taps_[tap_offset..tap_offset+M-1]` into the 5 draft layers'
    // SWA-2048 KV rings starting at sequence position `start_pos` (updates `ctx_len_ = start_pos + M`).
    // When `M > 8` and `cublas`/`d_work_scratch` are provided, uses hipBLAS/cuBLAS Tensor Core GEMM.
    void ingest_taps(
        int start_pos,
        int M,
        cudaStream_t stream,
        cublasHandle_t cublas = nullptr,
        void* d_work_scratch = nullptr,
        int tap_offset = 0);

    // Rewind context length (e.g. on cache reset / prefix rollback).
    void set_ctx_len(int len) {
        ctx_len_ = len;
        if (ctx_valid_start_ > ctx_len_) ctx_valid_start_ = ctx_len_;
    }

    // Invalidate prefix slots [0..pos-1] after a prefix-ring restore whose taps weren't captured.
    void invalidate_prefix(int pos) {
        ctx_len_ = pos;
        ctx_valid_start_ = pos;
    }

    // Run 5-layer Block-8 parallel draft given `pending_token` at `cur_pos`:
    //   1. Embeds [pending_token, MASK x 7] via `d_embed_mapped` (target embedding table).
    //   2. Runs 5 layers of grouped-conv + SWA-2048 block attention + grouped-conv MLP (HIP-graphed).
    //   3. Outputs `d_out_fp16` [7, 2048] FP16 for target `lm_head`, and `d_sel_hidden` [7, 256] FP32.
    void forward_block8_hidden(
        int64_t pending_token,
        int cur_pos,
        const __nv_bfloat16* d_embed_mapped,
        half* d_out_fp16,
        cudaStream_t stream);

    // Launch GPU top-16 extraction from target `lm_head` logits [draft_k, vocab_size] FP32
    // (safe to capture inside a CUDA/HIP graph together with `lm_head`).
    void launch_topk16(
        const float* d_logits_7xV,
        int vocab_size,
        int draft_k,
        cudaStream_t stream);

    int32_t* cand_ids_buf() { return d_cand_ids_; }
    float*   cand_vals_buf() { return d_cand_vals_; }

    // Extract top-16 candidates (unless `skip_topk` is true, when already run via graph)
    // and run the exact bilinear CandidateSelector lattice walk to produce `draft_k` (<= 7) draft tokens.
    int select_candidates(
        int64_t anchor_token,
        const float* d_logits_7xV,
        int vocab_size,
        int draft_k,
        float temperature,
        uint64_t rng_seed,
        int64_t* h_draft_out,
        cudaStream_t stream,
        float top_p = 1.0f,
        int top_k = 0,
        bool skip_topk = false);

    // Copy one captured tap token slot `src_slot` -> `dst_slot` (for 2-branch tree verify Branch B win).
    void copy_tap_slot(int src_slot, int dst_slot, cudaStream_t stream);

    // Zero-GPU-cost bilinear CandidateSelector rollout for a multi-token Branch B starting at
    // `fork_depth` (0..draft_k-1) with alternative token `alt_tok`, using the host-staged Top-16
    // candidates and selector hiddens already populated by select_candidates().
    // Writes `out_branch_b[0] = alt_tok` and continuations `out_branch_b[1..n-1]`; returns n >= 1.
    // Also uploads Branch B's candidate probabilities for slots [fork_depth+1 ..] when temperature > 0.
    int rollout_branch_b(
        int fork_depth,
        int64_t alt_tok,
        int max_b_len,
        float temperature,
        uint64_t rng_seed,
        int64_t* out_branch_b,
        float* out_branch_confs = nullptr,
        float top_p = 1.0f,
        int top_k = 0);

    // Upload Branch B candidate probabilities to GPU (for stochastic Leviathan verification of Branch B)
    // and return device pointers [MAX_DRAFT, SEL_TOP_K].
    void upload_branch_b_probs(int fork_depth, int b_len, cudaStream_t stream);
    const int32_t* branch_b_cand_ids(int fork_depth) const {
        return d_cand_ids_ + static_cast<size_t>(fork_depth + 1) * SEL_TOP_K;
    }
    const float* branch_b_cand_probs() const { return d_branch_b_probs_; }

    // Device buffers populated by select_candidates() for exact stochastic Leviathan verification:
    //   draft_cand_ids():   [draft_k, SEL_TOP_K] int32 candidate vocab IDs
    //   draft_cand_probs(): [draft_k, SEL_TOP_K] float32 normalized q(c | prev) probabilities (when T > 0)
    const int32_t* draft_cand_ids()   const { return d_cand_ids_; }
    const float*   draft_cand_probs() const { return d_cand_vals_; }

    // Per-slot candidate stats from last select_candidates():
    int64_t      last_slot0_alt_tok() const { return last_slot_alt_tok_[0]; }
    float        last_slot0_p1()      const { return last_slot_p1_[0]; }
    float        last_slot0_p2()      const { return last_slot_p2_[0]; }
    int64_t      last_slot_alt_tok(int e) const { return last_slot_alt_tok_[e]; }
    float        last_slot_p1(int e)      const { return last_slot_p1_[e]; }
    float        last_slot_p2(int e)      const { return last_slot_p2_[e]; }
    const float* last_slot_confs()    const { return last_slot_confs_; }

private:
    enum class WeightPrec { Q4 = 0, Q8 = 1, BF16 = 2 };

    struct WeightMat {
        void*          w     = nullptr; // Q4: uint8_t[N,K/2], Q8: int8_t[N,K], BF16: bf16[N,K]
        __nv_bfloat16* scale = nullptr; // Q4/Q8: bf16[N,K/32], BF16: nullptr
    };

    struct LayerWeights {
        __nv_bfloat16* input_ln       = nullptr; // [H]
        __nv_bfloat16* post_attn_ln   = nullptr; // [H]
        __nv_bfloat16* q_norm         = nullptr; // [HEAD_DIM]
        __nv_bfloat16* k_norm         = nullptr; // [HEAD_DIM]
        WeightMat q_proj{};                      // [H, H]
        WeightMat k_proj{};                      // [H_KV * HEAD_DIM, H]
        WeightMat v_proj{};                      // [H_KV * HEAD_DIM, H]
        WeightMat o_proj{};                      // [H, H]
        WeightMat gate_proj{};                   // [INTER, H]
        WeightMat up_proj{};                     // [INTER, H]
        WeightMat down_proj{};                   // [H, INTER]
        __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, H]
        WeightMat attn_conv_proj{};              // [512, H]
        __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, H]
        WeightMat mlp_conv_proj{};               // [512, H]
        // SWA-2048 ring buffer KV cache (context tokens only)
        __nv_bfloat16* k_ring         = nullptr; // [SWA, H_KV, HEAD_DIM]
        __nv_bfloat16* v_ring         = nullptr; // [SWA, H_KV, HEAD_DIM]
    };

    struct PinnedStage {
        int64_t  block_ids[BLOCK_SIZE];
        int32_t  block_meta[3];
        int32_t  ingest_pos;
        int32_t  cids[MAX_DRAFT][SEL_TOP_K];
        float    cvals[MAX_DRAFT][SEL_TOP_K];
        uint16_t sel_bf16[MAX_DRAFT][SEL_RANK];
        float    q_probs[MAX_DRAFT][SEL_TOP_K];
    };

    bool loaded_ = false;
    WeightPrec prec_ = WeightPrec::Q4;
    size_t vram_bytes_ = 0;
    int max_tap_chunk_ = 1024;
    int ctx_len_ = 0;
    int ctx_valid_start_ = 0;
    PinnedStage* h_stage_ = nullptr; // ~5 KiB pinned host DMA staging (zero pageable copies)
    int64_t last_slot_alt_tok_[MAX_DRAFT] = {};
    float   last_slot_p1_[MAX_DRAFT] = {};
    float   last_slot_p2_[MAX_DRAFT] = {};
    float   last_slot_confs_[MAX_DRAFT] = {};
    int     last_draft_k_ = 0;
    float   h_branch_b_probs_[MAX_DRAFT][SEL_TOP_K] = {};
    int mask_token_id_ = MASK_TOKEN_ID;
    int tap_layers_[NUM_TAPS] = {19, 23, 27, 31, 35};
    float rope_theta_ = 10000000.0f;
    float rms_eps_ = 1e-6f;

    // Keep safetensors mmap open for zero-VRAM host access to candidate_selector codebooks
    SafetensorsLoader st_;
    const uint16_t* h_pred_codebook_ = nullptr; // [V, 256] BF16 in mmap
    const uint16_t* h_succ_codebook_ = nullptr; // [V, 256] BF16 in mmap
    int codebook_vocab_ = 0;

    // Weights in GPU arena
    WeightMat fc_{};                         // [H, NUM_TAPS * H]
    __nv_bfloat16* hidden_norm_ = nullptr;   // [H]
    __nv_bfloat16* final_norm_  = nullptr;   // [H]
    WeightMat sel_hidden_proj_{};            // [SEL_RANK, H]
    LayerWeights layers_[NUM_LAYERS];

    // Scratch buffers in GPU arena
    __nv_bfloat16* d_taps_        = nullptr; // [max_tap_chunk, NUM_TAPS * H]
    __nv_bfloat16* d_ctx_h_       = nullptr; // [max_tap_chunk, H]
    __nv_bfloat16* d_ctx_k_       = nullptr; // [max_tap_chunk, H_KV * HEAD_DIM]
    __nv_bfloat16* d_ctx_v_       = nullptr; // [max_tap_chunk, H_KV * HEAD_DIM]

    // Block-8 draft scratch
    int64_t*       d_block_ids_   = nullptr; // [8]
    int32_t*       d_block_meta_  = nullptr; // [3] = {cur_pos, ctx_len, ctx_start}
    __nv_bfloat16* d_h_           = nullptr; // [8, H]
    __nv_bfloat16* d_norm_        = nullptr; // [8, H]
    __nv_bfloat16* d_conv_coeff_  = nullptr; // [8, 512]
    __nv_bfloat16* d_conv_out_    = nullptr; // [8, H]
    __nv_bfloat16* d_q_           = nullptr; // [8, H]
    __nv_bfloat16* d_k_blk_       = nullptr; // [8, H_KV * HEAD_DIM]
    __nv_bfloat16* d_v_blk_       = nullptr; // [8, H_KV * HEAD_DIM]
    __nv_bfloat16* d_attn_out_    = nullptr; // [8, H]
    __nv_bfloat16* d_proj_        = nullptr; // [8, H]
    __nv_bfloat16* d_gate_        = nullptr; // [8, INTER]
    __nv_bfloat16* d_up_          = nullptr; // [8, INTER]
    __nv_bfloat16* d_sel_h_       = nullptr; // [7, SEL_RANK] BF16
    int8_t*        d_act_q8_      = nullptr; // [8, max(INTER, NUM_TAPS * H)] group-32 INT8 activations
    float*         d_act_sc_      = nullptr; // [8, max(INTER, NUM_TAPS * H) / 32] FP32 scales

    // Top-16 selector scratch
    int32_t*       d_topk_blk_id_ = nullptr; // [7, 64, 16]
    float*         d_topk_blk_v_  = nullptr; // [7, 64, 16]
    int32_t*       d_cand_ids_    = nullptr; // [7, 16]
    float*         d_cand_vals_   = nullptr; // [7, 16]
    float*         d_branch_b_probs_ = nullptr; // [7, 16] Branch B stochastic q_probs

    // Cached HIP/CUDA graph for 5-layer Block-8 draft forward (94 kernels -> 1 launch)
    cudaGraphExec_t graph_blk8_exec_  = nullptr;
    const __nv_bfloat16* graph_embed_ = nullptr;
    half*           graph_out_fp16_   = nullptr;

    // Cached HIP/CUDA graphs for ingest_taps(M=1..8, tap_offset=0): 22 kernels -> 1 launch
    cudaGraphExec_t graph_ingest_exec_[9] = {};
};

// Test-only entry point (nefon/tests/test_df2_fused_kv.cu): Q8 K/V projection
// dispatch used by Qwen4DFlash2::ingest_taps for M in 1..8.
void test_launch_df2_kv_q8(
    const __nv_bfloat16* A,
    int8_t* A_q8,
    float* A_sc,
    const int8_t* Wk_q8,
    const __nv_bfloat16* Sk,
    __nv_bfloat16* Ck,
    const int8_t* Wv_q8,
    const __nv_bfloat16* Sv,
    __nv_bfloat16* Cv,
    int M,
    int Nkv,
    int K,
    bool fused,
    cudaStream_t stream);

} // namespace hf
