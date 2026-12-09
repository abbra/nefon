#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "model_weights.cuh"
#include "kernel_contract.cuh"
#include "prefix_ring_cache.cuh"
#include "sampler_248k.cuh"
#include "dfly2_drafter.cuh"
#include "photon_adapter.cuh"

namespace hf {

struct ForwardDebugHooks {
    // Optional callback invoked at key checkpoints with (name, d_ptr_f32_or_f16, num_floats, is_f16)
    std::function<void(const char*, const void*, size_t, bool)> on_snap;
};

// Thrown from long prefill when the client of the current request has gone away.
struct RequestCancelled : std::runtime_error {
    RequestCancelled() : std::runtime_error("request cancelled: client disconnected") {}
};

// Standalone Single-GPU Hybrid Inference Engine (HyperFold-3090)
class HyperFoldEngine {
public:
    HyperFoldEngine() = default;
    ~HyperFoldEngine();

    HyperFoldEngine(const HyperFoldEngine&) = delete;
    HyperFoldEngine& operator=(const HyperFoldEngine&) = delete;

    void init(const std::string& model_dir, const EngineRuntimeConfig& cfg = {});
    void release();

    // Reset KV cache + recurrent GDN/PLE states for a fresh conversation
    void reset_state();

    // Exact forward pass for `tokens` (length M >= 1), updating committed state/KV.
    // Computes full 248,320-vocab FP32 logits for the LAST token.
    // Returns pointer to GPU FP32 logits buffer `[1, 248320]` (valid until next forward call).
    const float* forward_tokens(
        const int64_t* tokens,
        int M,
        bool compute_logits = true,
        const ForwardDebugHooks* hooks = nullptr,
        const QsaPhotonCoarseHooks* qsa_probe_hooks = nullptr
    );

    // Prefill a full prompt, reusing the cheapest valid state, in order:
    //   1. In-place session resume: the live KV is rolled back (`kv_.seq_len = P`, 0 bytes) to the end of the
    //      previous prompt (or to the pinned prefix) and its saved recurrent checkpoint (~62 MiB host RAM each)
    //      is restored, so only the new suffix is prefilled.
    //   2. 24 GiB Prefix Imprint Ring lookup/restore (when enabled).
    // `pinned_prefix` tokens (system + tools) are always prefilled at exact 1x and checkpointed, so PHOTON
    // compression never blurs tool schemas. Post-L2 PHOTON routing applies to the remaining suffix when
    // >= photon_threshold. Returns the number of prompt tokens reused (not prefilled).
    int prefill_with_prefix_cache(
        const int64_t* tokens,
        int M,
        bool compute_logits = true,
        bool save_imprints = true,
        int pinned_prefix = 0
    );

    // Guest mode: lets a small unrelated request (title generation, prediction, ...) run without evicting the
    // session that prefill_with_prefix_cache() keeps resumable. Only the KV the guest can overwrite
    // ([0, min(footprint, session length)), <= ~90 MiB) is spilled to host RAM; the checkpoints are set aside
    // and everything is put back by end_guest(). Returns false (nothing changed) when the request is not a guest:
    // no live session, the prompt shares the session's system/tools prefix (same agent: it becomes the session),
    // or it is too large (`footprint` = prompt + max new tokens). Prefer GuestScope below.
    bool begin_guest(const int64_t* tokens, int M, int footprint);
    void end_guest();

    // Polled between prefill chunks; returning true aborts the prefill with RequestCancelled. Set per request.
    void set_cancel_check(std::function<bool()> f) { cancel_ = std::move(f); }

    // Post-L2 PHOTON Prefill (Invariant 4):
    //   - N < photon_threshold (or adapter unloaded): falls back to exact 1x `forward_tokens`.
    //   - N >= photon_threshold: executes L0 -> L1.ple -> L1 -> L2 at EXACT 1x resolution,
    //     compresses prefix N_pre = 8*floor((N-1024)/8) by C=8 in 8,192-tok macro-windows
    //     through L3..L39 (writing exact-position Mode A Skip-KV or Mode B RecGen),
    //     then executes the trailing >= 1,024 tokens at EXACT 1x resolution across all 40 layers!
    const float* prefill_photon_post_l2(
        const int64_t* tokens,
        int M,
        bool compute_logits = true
    );

    // Offset-aware Post-L2 PHOTON Prefill for PrefixRingCache suffix continuation:
    //   `full_tokens` points to token 0 of the full prompt (length `total_M`),
    //   with `[0 .. start_offset)` already restored into `kv_` and `state_`.
    const float* prefill_photon_post_l2_range(
        const int64_t* full_tokens,
        int total_M,
        int start_offset,
        bool compute_logits = true
    );

    // Mode B RecGen KV Compaction: collapses `num_exact_tokens` (multiple of 32) in VRAM 8->1!
    void compact_kv_mode_b(int num_exact_tokens);

    // Offline 4-GPU PHOTON distillation trace helper:
    // Runs exact L0..L2 on `N_pre` (multiple of 8), captures post-L2 4-stream H^(2) mean-collapsed
    // h_bar_exact [N_pre, 2048] + exact 10x QSA (K_raw, V, idx_k_raw) + exact 27x GDN end states,
    // AND runs the C=8 mean-pooled coarse pass on L3..L39 capturing coarse 10x QSA (K_c, V_c, idx_k_c)!
    void run_photon_trace_pair(
        const int64_t* tokens,
        int N_pre,
        uint16_t* h_out_hbar2_f16,          // [N_pre, 2048] FP16
        uint16_t* h_out_exact_qsa_f16,      // [10, N_pre, 1152] FP16 (512 K | 512 V | 128 IdxK)
        uint16_t* h_out_coarse_qsa_f16,     // [10, N_pre/8, 1152] FP16
        uint16_t* h_out_exact_gdn_s_f16,    // [27, 32, 128, 128] FP16 (gdn_ord 3..29 at t=N_pre)
        uint16_t* h_out_coarse_gdn_s_f16    // [27, 32, 128, 128] FP16 (with default 8x decay)
    );

    // Speculative Verify pass for M in [1..8] candidate tokens:
    //   - Reads COMMITTED recurrent state -> writes WORKING state + replay buffers.
    //   - Captures QSA idx_raw backup + replay keys.
    //   - Does NOT advance kv_.seq_len or committed state until `commit_speculative(...)`.
    //   - Computes full 248,320-vocab FP32 logits for ALL M tokens -> returns `[M, 248320]`.
    const float* forward_verify_speculative(const int64_t* tokens, int M);

    // Commit `num_accepted` tokens (in [1..total_verify]) after `forward_verify_speculative`:
    //   - Full accept: 0 ns dual-slot pointer swap!
    //   - Partial accept: ~18 us parallel replay across all 30 GDN layers + PLE conv + 10 QSA idx_raw!
    void commit_speculative(const int64_t* verify_tokens, int num_accepted, int total_verify);

    // End-to-end lossless speculative decode step using the temporary M2 built-in MTP drafter.
    // Given the pending un-verified token `pending_token` (produced by prefill or prior step),
    // drafts `draft_k` tokens, verifies `draft_k + 1` tokens in parallel, samples losslessly
    // over full 248,320 vocab, and commits accepted state/KV!
    SpeculativeAcceptResult decode_step_speculative_mtp(
        int64_t pending_token,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter
    );

    // End-to-end mathematically lossless speculative decode step using our 130 MiB
    // 3-Layer Cross-QSA DFly2 Drafter (static CUDA Graph 5-step draft <= 0.95 ms +
    // 6-token Target Verify + full-248K exact Leviathan rejection sampling + dual-slot rollback)!
    SpeculativeAcceptResult decode_step_speculative_dfly2(
        int64_t pending_token,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter,
        double* out_draft_ms = nullptr,
        double* out_verify_ms = nullptr
    );

    SpeculativeAcceptResult decode_step_speculative_external(
        int64_t pending_token,
        const int64_t* draft_tokens,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter
    );

    bool has_dfly2() const { return dfly2_.loaded; }
    // In-place session resume and guest requests are active for this server.
    bool session_resume_enabled() const {
        return initialized_ && !cfg_.photon_mode_b && !cfg_.no_session_resume && !tier2_kv_.enabled;
    }
    bool has_mtp() const { return weights_.mtp.loaded; }
    bool has_spec_drafter() const { return dfly2_.loaded || weights_.mtp.loaded; }
    bool has_ngram_lookup_match(int64_t pending_token) const {
        int64_t tmp[4];
        return lookup_ngram_draft(pending_token, 4, tmp) >= 2;
    }
    int  spec_max_draft_k() const {
        if (dfly2_.loaded) return cfg_.dfly2_draft_k;
        if (weights_.mtp.loaded) return std::min(cfg_.dfly2_draft_k, 3);
        return 0;
    }
    int  mtp_remaining_slots() const {
        return weights_.mtp.loaded ? std::max(0, mtp_kv_.max_tokens - mtp_kv_.seq_len) : 0;
    }
    SpeculativeAcceptResult decode_step_speculative(
        int64_t pending_token,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter
    ) {
        int64_t lookup_draft[4] = {};
        const int max_lk = std::min({4, std::max(draft_k, 2),
                                     std::max(0, total_context_capacity() - kv_.seq_len - 1)});
        const int lk = (max_lk >= 2) ? lookup_ngram_draft(pending_token, max_lk, lookup_draft) : 0;
        if (lk >= 2 && (!weights_.mtp.loaded || dfly2_.loaded || lk <= mtp_remaining_slots() - 1)) {
            return decode_step_speculative_external(pending_token, lookup_draft, lk, params, step_counter);
        }
        if (dfly2_.loaded) {
            return decode_step_speculative_dfly2(pending_token, draft_k, params, step_counter);
        }
        return decode_step_speculative_mtp(pending_token, draft_k, params, step_counter);
    }
    int  dfly2_draft_k() const { return cfg_.dfly2_draft_k; }
    size_t vram_dfly2_mib() const { return dfly2_.total_vram_bytes >> 20; }
    bool has_photon() const { return photon_.loaded; }
    size_t vram_photon_mib() const { return photon_.total_vram_bytes >> 20; }
    bool has_tier2_kv() const { return tier2_kv_.enabled; }
    int  total_context_capacity() const { return kv_.max_tokens + (tier2_kv_.enabled ? tier2_kv_.cold_max_tokens : 0); }

    // Greedy argmax on GPU from the last computed logits (zero 1MB D2H copy!)
    int64_t sample_argmax_gpu();

    // Sample a single token on GPU with full-248K temperature / top-p / top-k (Philox-4x32)
    int64_t sample_token_gpu(const SamplingParams& params, uint64_t step_counter);

    // Copy last-token FP32 logits [248320] to host vector (for parity tests / custom sampling)
    void copy_last_logits_to_host(std::vector<float>& out_logits) const;

    // Telemetry / state accessors
    int seq_len() const { return kv_.seq_len; }
    int max_context_tokens() const { return kv_.max_tokens; }
    size_t vram_total_mib() const { return arena_.capacity() >> 20; }
    size_t vram_weights_mib() const { return weights_.total_gpu_weight_bytes >> 20; }
    cudaStream_t compute_stream() const { return stream_compute_; }

    const Qwen4ModelWeights& weights() const { return weights_; }
    const DualSlotRecurrentState& state() const { return state_; }
    const QsaPagedKvCache& kv_cache() const { return kv_; }
    const HostHugePageDma& host_dma() const { return host_dma_; }
    PrefixRingCache& prefix_ring() { return prefix_ring_; }
    const float* last_pre_collapse_streams_gpu() const { return d_prev_streams_; }
    const half*  last_collapsed_hidden_gpu() const { return d_last_mixed_; }
    const half*  chunk_mixed_hidden_gpu() const { return d_mixed_; }
    void*        work_scratch_gpu() const { return d_work_scratch_; }

    // Run forward on `M <= max_prefill_chunk` tokens and leave ALL M collapsed post-final_mixer
    // hidden states in `chunk_mixed_hidden_gpu()` `[M, 2048]` FP16 (used by offline M3/M4 trace dumpers!)
    void forward_chunk_all_hidden(const int64_t* tokens, int M);

private:
    EngineRuntimeConfig cfg_{};
    StaticGpuArena arena_;
    HostHugePageDma host_dma_;
    Qwen4ModelWeights weights_;
    DualSlotRecurrentState state_;
    QsaPagedKvCache kv_;
    QsaPagedKvCache mtp_kv_;
    PrefixRingCache prefix_ring_;
    DFly2Weights dfly2_;
    PhotonAdapterWeights photon_;
    Tier2ColdKvPool tier2_kv_;
    const __nv_bfloat16* d_embed_mapped_ = nullptr; // zero-copy GPU pointer to 2MB HugePage embed_tokens

    cudaStream_t stream_compute_ = nullptr;
    cudaStream_t stream_aux_     = nullptr;
    cudaEvent_t  ev_fork_        = nullptr;
    cudaEvent_t  ev_join_        = nullptr;
    cudaEvent_t  ev_ple_done_    = nullptr;
    bool         ple_dma_in_flight_ = false;
    cublasHandle_t cublas_ = nullptr;

    // Static pre-allocated scratch buffers inside Arena Partition 5 (zero runtime cudaMalloc!)
    void* scratch_base_ = nullptr;
    size_t scratch_bytes_ = 0;

    // Fixed hot buffers inside scratch partition
    __nv_bfloat16* d_embed_stage_ = nullptr;   // [MAX_CHUNK, 2048]
    int16_t*       d_ngram_rows_  = nullptr;   // [MAX_CHUNK * 16, 33]
    int32_t*       d_ngram_inv_   = nullptr;   // [MAX_CHUNK * 16]
    int32_t*       d_ngram_heads_ = nullptr;   // [MAX_CHUNK * 16]
    float*         d_streams_     = nullptr;   // [MAX_CHUNK, 4, 2048] FP32
    half*          d_mixed_       = nullptr;   // [MAX_CHUNK, 2048] FP16 (L2-pinned!)
    float*         d_sublayer_y_  = nullptr;   // [MAX_CHUNK, 2048] FP32
    float*         d_post_a_      = nullptr;   // [MAX_CHUNK, 4] FP32 (ping-pong!)
    float*         d_post_b_      = nullptr;   // [MAX_CHUNK, 4] FP32
    float*         d_logits_        = nullptr; // [8, 248320] FP32
    int64_t*       d_argmax_out_    = nullptr; // [1]
    float*         d_prev_streams_  = nullptr; // [1, 4, 2048] FP32 pre-collapse stack for drafter
    float*         d_verify_streams_= nullptr; // [8, 4, 2048] FP32 pre-collapse stacks from verify
    half*          d_last_mixed_    = nullptr; // [1, 2048] FP16 post-mixer hidden for DFly2
    float*         d_mtp_streams_a_ = nullptr; // [1, 4, 2048] FP32 MTP chain buffer A
    float*         d_mtp_streams_b_ = nullptr; // [1, 4, 2048] FP32 MTP chain buffer B
    float*         d_mtp_logits_    = nullptr; // [1, 248320] FP32 MTP draft logits
    int64_t*       d_spec_draft_    = nullptr; // [8] draft token IDs on GPU
    int64_t*       d_spec_emitted_  = nullptr; // [8] emitted token IDs on GPU
    int32_t*       d_spec_acc_      = nullptr; // [1] accepted draft count on GPU
    float*         d_dfly_probs_sub_= nullptr; // [6, 32768] FlashHead-32K draft probs on GPU
    DFly2RuntimePacket* h_dfly_pkt_ = nullptr; // pinned host packet
    DFly2RuntimePacket* d_dfly_pkt_ = nullptr; // GPU packet
    cudaGraphExec_t graph_dfly2_exec_[6] = {}; // cached static CUDA Graph per draft_k in [1..5]
    void*          d_work_scratch_  = nullptr; // remaining ~385 MiB scratch
    size_t         work_scratch_bytes_ = 0;

    // Single-packet M=1 Static CUDA Graph subsystem (1 H2D 5KB DMA + 1 cudaGraphLaunch per token!)
    struct alignas(256) M1InputPacket {
        __nv_bfloat16 embed[ModelConfig::HIDDEN_SIZE];
        int16_t       ngram_rows[ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS];
        int32_t       past_len;
        int32_t       _pad[15];
    };
    static constexpr int M1_PKT_RING = 16;
    M1InputPacket* h_m1_packet_ = nullptr;      // pinned host staging ring [16]
    cudaEvent_t    ev_m1_dma_[M1_PKT_RING] = {};// sync fence before reusing a ring slot
    int            m1_pkt_cursor_ = 0;
    M1InputPacket* d_m1_packet_ = nullptr;      // inside scratch arena
    int32_t*       d_m1_seq16_  = nullptr;      // static [0, 1, ..., 15] on GPU
    cudaGraphExec_t graph_m1_exec_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}}; // [committed_slot][is_sparse]

    // Static CUDA Graph for M=2..8 Speculative Target Verify (eliminates ~1,000 eager kernel launches!)
    struct alignas(256) VerifyInputPacket {
        __nv_bfloat16 embed[8 * ModelConfig::HIDDEN_SIZE];
        int16_t       ngram_rows[8 * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS];
        int32_t       past_len;
        int32_t       _pad[15];
    };
    VerifyInputPacket* h_ver_pkt_   = nullptr;
    VerifyInputPacket* d_ver_pkt_   = nullptr;
    int32_t*           d_ver_inv_   = nullptr; // static [0..127]
    int32_t*           d_ver_heads_ = nullptr; // static [0..15 repeated 8x]
    cudaGraphExec_t graph_ver_exec_[2][9][2] = {}; // [committed_slot][M in 1..8][is_sparse]

    bool last_fwd_computed_argmax_ = false;
    bool use_m1_cuda_graph_ = true;

    void capture_m1_graph(int slot, int is_sparse);
    void capture_verify_graph(int slot, int M, int is_sparse);
    void destroy_m1_graphs();

    // Shared Batched Halo-Warmed Seeded Contiguous Exact 1x Span Refresher (Prefill Stage 3b + LazyPHOTON Decode!)
    void refresh_compressed_spans_exact(
        const int64_t* full_tokens,
        const int32_t* span_starts_64,
        const uint32_t* span_is_island_head,
        int num_spans,
        int halo_tokens
    );
    void disarm_lazy_photon();
    void maybe_lazy_refresh_decode();
    // Re-arm LazyPHOTON over the compressed range of a restored PHOTON leaf
    // (see prefill_with_prefix_cache).
    void arm_lazy_photon_from_leaf(const int64_t* tokens, int total_M, const PrefixRingCache::LeafInfo& leaf);
    // GDN anchor (state right after the exact front) for a restored leaf's span refreshes.
    // Runs before the leaf restore; leaves the compute stream synchronized.
    void resolve_photon_anchor(const int64_t* tokens, int comp_start);
    static constexpr int kMaxFrontRebuild = 4096; // largest exact front re-run for an anchor

    // Stationary 30-layer GDN anchor snapshot [30, 32, 128, 128] FP16 (30 MiB static arena) captured after Exact Front Anchor!
    half* d_photon_gdn_anchor_f16_ = nullptr;
    bool  has_photon_gdn_anchor_   = false;

    // LazyPHOTON On-Demand Decode-Time Exact KV Materialization state:
    bool                 lazy_active_          = false;
    int                  lazy_comp_start_      = 0; // 4-aligned start of PHOTON-compressed region
    int                  lazy_comp_end_        = 0; // 4-aligned end of PHOTON-compressed region
    int                  lazy_decode_steps_    = 0; // decode steps since prefill
    int                  lazy_triggers_used_   = 0; // bounded on-demand refresh bursts used so far
    int                  lazy_max_triggers_    = 4; // max bounded lazy-refresh bursts per request
    int                  lazy_max_tiles_burst_ = 6; // max 64-tok tiles refreshed per burst
    std::vector<int64_t> lazy_prompt_tokens_;       // host copy of prompt token IDs (~256 KiB @ 32K)
    std::vector<uint8_t> lazy_exact_blk_mask_;      // host mirror of 4-token block exactness mask
    std::vector<int>     lazy_exact_tiles_;         // compressed tiles made exact so far (leaf memory)
    // LazyPHOTON memory of the live session: a turn resumed in place after a PHOTON prompt
    // reuses the compressed KV as it is, so the range, the exact tiles and the front anchor
    // survive the request (see remember_session_refinement / resume_session).
    int sess_comp_start_ = 0;
    int sess_comp_end_   = 0;
    std::vector<int>     sess_tiles_;
    std::vector<uint8_t> sess_anchor_f16_;
    static constexpr size_t kAnchorBytes =
        static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS * sizeof(half);
    void remember_session_refinement(bool resumed);
    // Cache-hit turn: probe the last `n` prompt tokens, exact the compressed tiles the
    // question looks for, roll the state back so the caller can run them again.
    void probe_refresh_for_question(const int64_t* tokens, int pos, int n);
    void arm_lazy_photon(const int64_t* tokens, int total_M, int comp_start, int comp_end,
                         const std::vector<int>& tiles, bool replay_spans);

    // Hybrid Prompt-Lookup / N-gram suffix ring (recent prompt + generated tokens)
    std::vector<int64_t> recent_tokens_;
    void append_recent_tokens(const int64_t* toks, int n);

    // In-place session resume: host copy of the recurrent state (GDN + conv + PLE conv + QSA idx tail) at `len`.
    // QSA KV is append-only, so rolling back to `len` needs only `kv_.seq_len = len`.
    struct RecurrentCheckpoint {
        std::vector<uint8_t> buf;
        int64_t ple_last_ids[2] = {0, 0};
        int len = 0; // 0 = invalid
    };
    RecurrentCheckpoint ckpt_sys_;            // end of the pinned system/tools prefix
    RecurrentCheckpoint ckpt_last_;           // end of the last prefilled prompt (= start of the assistant turn)
    std::vector<int64_t> session_prompt_;     // prompt whose KV occupies kv_[0, size); empty = nothing reusable
    void save_checkpoint(RecurrentCheckpoint& c, int len);
    void restore_checkpoint(const RecurrentCheckpoint& c);
    int  resume_session(const int64_t* tokens, int M);
    int  session_resume_len(const int64_t* tokens, int M) const;
    struct SessionStash {
        RecurrentCheckpoint sys, last;
        std::vector<int64_t> prompt;
        std::vector<uint8_t> kv; // packed KV chunks [0, kv_chunks * BLOCK_TOKENS)
        int kv_chunks = 0;
        int sess_comp_start = 0;  // the session's LazyPHOTON memory, set aside with it
        int sess_comp_end   = 0;
        std::vector<int>     sess_tiles;
        std::vector<uint8_t> sess_anchor;
    };
    SessionStash stash_;
    bool guest_ = false;
    std::function<bool()> cancel_;
    void check_cancel() const { if (cancel_ && cancel_()) throw RequestCancelled(); }
    int  lookup_ngram_draft(int64_t pending_token, int max_k, int64_t* out_draft) const;

    bool initialized_ = false;
};

// Scope of a guest request; see HyperFoldEngine::begin_guest().
class GuestScope {
public:
    GuestScope(HyperFoldEngine& e, const int64_t* tokens, int M, int footprint)
        : e_(e), on_(e.begin_guest(tokens, M, footprint)) {}
    ~GuestScope() { if (on_) e_.end_guest(); }
    GuestScope(const GuestScope&) = delete;
    GuestScope& operator=(const GuestScope&) = delete;

private:
    HyperFoldEngine& e_;
    bool on_;
};

} // namespace hf
