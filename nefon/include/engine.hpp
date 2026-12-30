#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "evict_planner.hpp"
#include "cow_page_pool.hpp"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "in_graph_moe_cache.cuh"
#include "model_weights.cuh"
#include "kernel_contract.cuh"
#include "prefix_ring_cache.cuh"
#include "cache_scout.hpp"
#include "sampler_248k.cuh"
#include "dfly2_drafter.cuh"
#include "qwen4_dflash2.cuh"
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

// Cached environment toggle (default on; =0 restores exact baseline).
bool mtp_idx_reuse_enabled();

// Standalone Single-GPU Hybrid Inference Engine (HyperFold-3090)
class HyperFoldEngine {
public:
    HyperFoldEngine();
    ~HyperFoldEngine();

    HyperFoldEngine(const HyperFoldEngine&) = delete;
    HyperFoldEngine& operator=(const HyperFoldEngine&) = delete;

    void init(const std::string& model_dir, const EngineRuntimeConfig& cfg = {});
    void release();

    // Reset KV cache + recurrent GDN/PLE states for a fresh conversation
    void reset_state(bool skip_state_reset = false);

    // --- Multimodal (visual) support ----------------------------------------
    // Inject precomputed visual embeddings (FP32 rows, [N, HIDDEN_SIZE], e.g.
    // from VisionTower::embed) for the <|image_pad|>/<|video_pad|> tokens of a
    // multimodal request. The override replaces the embed_tokens table lookup
    // during the next embedding gather. Because prefill runs in chunks, pads are
    // matched by TOKEN ID (not absolute position) and rows are consumed in order
    // via a cursor that persists across chunks. `image_pad_id`/`video_pad_id`
    // identify the pad tokens. Clear with clear_visual_embedding_override() once
    // the request is done.
    void set_visual_embedding_override(int64_t image_pad_id,
                                       int64_t video_pad_id,
                                       std::vector<float> rows);
    void clear_visual_embedding_override();

    // --- Multimodal: Interleaved-MRoPE positions ---------------------------------
    // `pos3` is [M][3] = (t, h, w) for every token of the prompt about to be
    // prefilled from slot 0 (a visual request never resumes or reuses a cached
    // prefix). Tokens generated afterwards continue at slot + (max(pos) + 1 - M),
    // the same delta the reference processor reports for decoding. Clear with
    // clear_mrope_positions() once the request is done.
    void set_mrope_positions(const std::vector<int32_t>& pos3);
    void clear_mrope_positions();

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
    //
    // `use_prefix_cache=false` skips the ring lookup/restore (exact cold prefill) —
    // use it for multimodal requests, where identical token IDs can carry different
    // visual embeddings and a restored prefix would hold stale visual KV.
    int prefill_with_prefix_cache(
        const int64_t* tokens,
        int M,
        bool compute_logits = true,
        bool save_imprints = true,
        bool use_prefix_cache = true,
        int pinned_prefix = 0,
        Hash128 tenant_salt = {}
    );

    // Guest mode: lets a small unrelated request (title generation, prediction, ...) run without evicting the
    // session that prefill_with_prefix_cache() keeps resumable. Only the KV the guest can overwrite
    // ([0, min(footprint, session length)), <= ~90 MiB) is spilled to host RAM; the checkpoints are set aside
    // and everything is put back by end_guest(). Returns false (nothing changed) when the request is not a guest:
    // no live session, the prompt shares the session's system/tools prefix (same agent: it becomes the session),
    // or it is too large (`footprint` = prompt + max new tokens). Prefer GuestScope below.
    bool begin_guest(const int64_t* tokens, int M, int footprint, Hash128 tenant_salt = {});
    void end_guest();

    // Polled between prefill chunks; returning true aborts the prefill with RequestCancelled. Set per request.
    void set_cancel_check(std::function<bool()> f) { cancel_ = std::move(f); }
    // Optional atomic exact token ranges [tok_begin, tok_end) (e.g., matched tool schemas) pinned
    // as unbroken exact tiles during PHOTON-DSA prefill. Cleared automatically after prefill.
    const EngineRuntimeConfig& config() const { return cfg_; }
    void set_next_pinned_exact_ranges(std::vector<std::pair<int, int>> ranges) {
        next_pinned_exact_ranges_ = std::move(ranges);
    }
    // Optional per-8-token-group structural compression floors ({1, 4, 8}) from CPU pre-classifier
    // for Issue #24 dynamic 1:1 / 4:1 / 8:1 entropy-gated PHOTON. Cleared automatically after prefill.
    void set_next_photon_structural_ratios(std::vector<uint8_t> ratios) {
        next_photon_structural_ratios_ = std::move(ratios);
    }

    // True if the most recent decode step ran one-time overhead (CUDA graph capture or LazyPHOTON
    // span refresh) whose latency must not poison AdaptiveSpecController's steady-state timing EMA.
    bool consume_step_overhead() {
        bool v = last_step_had_overhead_;
        last_step_had_overhead_ = false;
        return v;
    }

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
        bool compute_logits = true,
        int pinned_prefix = 0,
        Hash128 tenant_salt = {}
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

    // LSA Stage-0 extractor: runs prefill on `tokens[0..M-1]` (after reset_state()) and returns:
    //   - `out_k_blks_f16`: [10, M/4, 128] FP16 pre-RoPE pooled normalized QSA indexer keys
    //   - `out_q_f16`:      [10, M, 4, 128] FP16 pre-RoPE normalized QSA indexer queries
    void extract_qsa_indexer_nope(
        const int64_t* tokens,
        int M,
        bool extract_keys,
        bool extract_queries,
        bool use_photon,
        std::vector<uint16_t>& out_k_blks_f16,
        std::vector<uint16_t>& out_q_f16
    );

    // Speculative Verify pass for M in [1..8] candidate tokens:
    //   - Reads COMMITTED recurrent state -> writes WORKING state + replay buffers.
    //   - Captures QSA idx_raw backup + replay keys.
    //   - Does NOT advance kv_.seq_len or committed state until `commit_speculative(...)`.
    //   - Computes full 248,320-vocab FP32 logits for ALL M tokens -> returns `[M, 248320]`.
    const float* forward_verify_speculative(const int64_t* tokens, int M, int branch_b_idx = 0);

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
        uint64_t step_counter,
        int64_t stop_token = -1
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
        double* out_verify_ms = nullptr,
        int64_t stop_token = -1
    );

    SpeculativeAcceptResult decode_step_speculative_dflash2(
        int64_t pending_token,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter,
        double* out_draft_ms = nullptr,
        double* out_verify_ms = nullptr,
        int64_t stop_token = -1
    );

    SpeculativeAcceptResult decode_step_speculative_external(
        int64_t pending_token,
        const int64_t* draft_tokens,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter,
        int64_t stop_token = -1
    );

    bool has_dfly2() const { return dfly2_.loaded; }
    bool has_dflash2() const { return dflash2_.loaded(); }
    const char* kv_cache_mode_name() const {
        return cfg_.kv_cache_mode.empty() ? "int8" : cfg_.kv_cache_mode.c_str();
    }
    // In-place session resume and guest requests are active for this server.
    bool session_resume_enabled() const {
        return initialized_ && !cfg_.photon_mode_b && cfg_.session_resume && !tier2_kv_.enabled;
    }
    bool has_mtp() const { return weights_.mtp.loaded; }
    bool has_spec_drafter() const { return dflash2_.loaded() || dfly2_.loaded || weights_.mtp.loaded; }
    bool has_ngram_lookup_match(int64_t pending_token) const {
        if (!cfg_.ngram_draft) return false;
        int64_t tmp[4];
        return lookup_ngram_draft(pending_token, 4, tmp) >= 2;
    }
    int  spec_max_draft_k() const {
        if (dflash2_.loaded()) return std::min(cfg_.dfly2_draft_k, Qwen4DFlash2::MAX_DRAFT);
        if (dfly2_.loaded) return cfg_.dfly2_draft_k;
        if (weights_.mtp.loaded) return std::min(cfg_.dfly2_draft_k, 3);
        return 0;
    }
    int  mtp_remaining_slots() const {
        if (!weights_.mtp.loaded) return 0;
        if (mtp_kv_.ring_enabled()) {
            // Windowed-MTP ring: logical positions wrap in place; only main context capacity bounds drafting.
            return std::max(0, total_context_capacity() - kv_.seq_len);
        }
        return std::max(0, mtp_kv_.max_tokens - mtp_kv_.seq_len);
    }
    // Speculation room separating non-MTP drafters/n-gram from MTP slot gating.
    int  speculative_room(int context_cap, int64_t pending_token) const {
        const int ctx_room = context_cap - kv_.seq_len - 1;
        const bool non_mtp = has_dflash2() || has_dfly2() || has_ngram_lookup_match(pending_token);
        return non_mtp ? ctx_room : std::min(ctx_room, mtp_remaining_slots() - 1);
    }
    SpeculativeAcceptResult decode_step_speculative(
        int64_t pending_token,
        int draft_k,
        const SamplingParams& params,
        uint64_t step_counter,
        int64_t stop_token = -1
    ) {
        if (dflash2_.loaded()) {
            return decode_step_speculative_dflash2(pending_token, draft_k, params, step_counter,
                                                   /*out_draft_ms=*/nullptr, /*out_verify_ms=*/nullptr,
                                                   stop_token);
        }
        int64_t lookup_draft[4] = {};
        const int max_lk = std::min({4, std::max(draft_k, 2),
                                     std::max(0, total_context_capacity() - kv_.seq_len - 1)});
        const int lk = (max_lk >= 2 && cfg_.ngram_draft) ? lookup_ngram_draft(pending_token, max_lk, lookup_draft) : 0;
        if (lk >= 2) {
            return decode_step_speculative_external(pending_token, lookup_draft, lk, params, step_counter,
                                                    stop_token);
        }
        if (dfly2_.loaded) {
            return decode_step_speculative_dfly2(pending_token, draft_k, params, step_counter,
                                                 /*out_draft_ms=*/nullptr, /*out_verify_ms=*/nullptr,
                                                 stop_token);
        }
        return decode_step_speculative_mtp(pending_token, draft_k, params, step_counter, stop_token);
    }
    int  dfly2_draft_k() const { return cfg_.dfly2_draft_k; }
    size_t vram_dfly2_mib() const { return dfly2_.total_vram_bytes >> 20; }
    size_t vram_dflash2_mib() const { return dflash2_.vram_bytes() >> 20; }
    bool has_photon() const { return photon_.loaded; }
    size_t vram_photon_mib() const { return photon_.total_vram_bytes >> 20; }
    bool has_lora() const { return weights_.lora_rank > 0; }
    int  lora_rank() const { return weights_.lora_rank; }
    double vram_lora_mib() const { return double(weights_.total_lora_bytes) / (1024.0 * 1024.0); }
    const PrefixRingCache& prefix_ring() const { return prefix_ring_; }

    // --- CacheScout: non-blocking NVMe->RAM prefix warm-up ---
    // Computes block hashes for `prompt_tokens` and queues spilled 2,048-token KV chunks on a
    // single background worker (deduplicated in-flight). Never touches GPU memory/streams and
    // never holds inference locks during disk I/O. Returns tokens covered by queued blocks
    // (0 when NEFON_CACHE_SCOUT=0, no L3 spill, or the prompt has no full block).
    size_t prefetch_prefix_async(const std::vector<int64_t>& prompt_tokens,
                                 int pinned_prefix = 0, Hash128 tenant_salt = {});
    // Stop/join the background prefetch worker and drop pending block hashes.
    void stop_prefetch_async();
    // Server wires its inference lock here so RAM-ring installs run only while inference is idle.
    void set_prefetch_install_gate(std::function<void(const std::function<void()>&)> gate);
    bool has_tier2_kv() const { return tier2_kv_.enabled; }
    int  total_context_capacity() const { return kv_.max_tokens + (tier2_kv_.enabled ? tier2_kv_.cold_max_tokens : 0); }

    // Greedy argmax on GPU from the last computed logits (zero 1MB D2H copy!)
    int64_t sample_argmax_gpu();

    // Sample a single token on GPU with full-248K temperature / top-p / top-k (Philox-4x32)
    int64_t sample_token_gpu(const SamplingParams& params, uint64_t step_counter);

    // Copy last-token FP32 logits [248320] to host vector (for parity tests / custom sampling)
    void copy_last_logits_to_host(std::vector<float>& out_logits) const;

    // Exact teacher-forced sequence logprobs over `tokens[0..M-1]` via chunked forward_tokens +
    // MV-strip lm_head projection using pre-allocated arena buffers (zero runtime cudaMalloc).
    // If `start_pos > 0`, assumes caller already prefilled `[0..start_pos)` into engine state and
    // evaluates `tokens[start_pos..M-1]` (producing log P(tokens[t+1] | tokens[0..t]) for t in [start_pos, M-2]).
    // If `out_last_logits != nullptr`, fills exact FP32 [248320] logits for position M-1.
    void eval_sequence_logprobs(
        const int64_t* tokens,
        int M,
        std::vector<float>& out_token_logprobs,
        std::vector<float>* out_last_logits = nullptr,
        int start_pos = 0
    );

    // Telemetry / state accessors
    static constexpr int MAX_BATCH_SLOTS = 8;
    int max_batch_slots() const { return max_batch_slots_; }
    int slot_kv_cap() const { return slot_kv_cap_; }
    bool cow_paged_kv_enabled() const { return cow_enabled_; }
    bool can_solo_spec_slot0() const {
        return !cow_enabled_ || (cow_pool_.is_solo_slot0() && cow_pool_.is_slot_contiguous_from_zero(0));
    }
    int cow_used_pages() const { return cow_pool_.used_pages(); }
    int cow_shared_pages() const { return cow_pool_.shared_pages(); }
    int cow_free_pages() const { return cow_pool_.free_pages(); }
    int slot_seq_len(int slot) const;
    void reset_slot(int slot);
    // Release CoW KV pages owned by `slot` (safe to call when a batch job finishes;
    // preserves solo slot-0 contiguous state for in-place session resume).
    void release_slot_pages(int slot);
    // Instant Copy-on-Write fork: branches `child_slot` from `parent_slot` at `parent_slot`'s
    // current `seq_len` by refcounting shared 256-token KV pages (0 bytes copied for full pages),
    // privatizing any partial tail page (<256 tokens), and D2D-copying the GDN+conv+PLE state (<0.2 ms).
    // Returns shared token count (>0) on success, or 0 if CoW fork could not be performed.
    int fork_slot_cow(int parent_slot, int child_slot);
    // Staggered shared-prefix CoW fork: shares `parent_slot`'s already-resident physical KV pages
    // [0 .. shared_len) (2048-aligned) ZERO-COPY and restores ONLY the recurrent GDN+conv+PLE
    // imprint from PrefixRingCache (zero KV H2D DMA, zero duplicate prefix VRAM!).
    int fork_slot_cow_from_ring_prefix(
        int parent_slot,
        int child_slot,
        const int64_t* tokens,
        int shared_len,
        int pinned_prefix,
        Hash128 tenant_salt,
        Hash128& out_cur_hash
    );
    const float* prefill_slot(int slot, const int64_t* tokens, int M, bool compute_logits = true);
    int prefill_slot_with_prefix_cache(
        int slot,
        const int64_t* tokens,
        int M,
        bool compute_logits = true,
        int pinned_prefix = 0,
        Hash128 tenant_salt = {}
    );
    // Incremental chunked slot prefill with PrefixRingCache restore + boundary capture
    // (enables SRPT + prefill/decode interleaving across batch slots).
    int begin_slot_prefill_with_prefix_cache(
        int slot,
        const int64_t* tokens,
        int M,
        int pinned_prefix,
        Hash128 tenant_salt,
        Hash128& out_cur_hash
    );
    void advance_slot_prefill_chunk(
        int slot,
        const int64_t* tokens,
        int pos,
        int chunk,
        int M,
        bool compute_logits,
        int pinned_prefix,
        Hash128 tenant_salt,
        Hash128& io_cur_hash
    );
    const float* forward_batch_decode_logits(const int32_t* slot_ids, const int64_t* tokens, int B);
    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const SamplingParams* params,
        const uint64_t* step_counters,
        int B,
        int64_t* out_tokens
    );

    int seq_len() const { return kv_.seq_len; }
    int max_context_tokens() const { return kv_.max_tokens; }
    size_t vram_total_mib() const { return arena_.capacity() >> 20; }
    size_t vram_weights_mib() const { return weights_.total_gpu_weight_bytes >> 20; }
    cudaStream_t compute_stream() const { return stream_compute_; }

    // CUDA/HIP Graph execution hit-rate telemetry (Issue #29)
    uint64_t graph_hits() const { return graph_hits_.load(std::memory_order_relaxed); }
    uint64_t graph_misses() const { return graph_misses_.load(std::memory_order_relaxed); }
    double graph_hit_rate() const {
        const uint64_t h = graph_hits_.load(std::memory_order_relaxed);
        const uint64_t m = graph_misses_.load(std::memory_order_relaxed);
        return (h + m > 0) ? (static_cast<double>(h) / static_cast<double>(h + m)) : 1.0;
    }
    void reset_graph_stats() {
        graph_hits_.store(0, std::memory_order_relaxed);
        graph_misses_.store(0, std::memory_order_relaxed);
    }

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

    // Task 8/9: In-Graph MoE Cache telemetry accessors (for /health & /metrics).
    bool moe_cache_enabled() const { return use_moe_cache_; }
    bool moe_cache_zero_copy() const { return use_moe_cache_ && moe_host_store_.zero_copy_mapped(); }
    int  moe_cache_slots() const { return use_moe_cache_ ? moe_cache_.config().num_slots : 0; }
    double moe_cache_vram_mib() const {
        return use_moe_cache_ ? (double(moe_cache_.bank_bytes()) / (1024.0 * 1024.0)) : 0.0;
    }
    MoeCacheStats moe_cache_stats() const {
        return use_moe_cache_ ? moe_cache_.read_stats_sync(stream_compute_) : MoeCacheStats{};
    }

private:
    EngineRuntimeConfig cfg_{};
    StaticGpuArena arena_;
    HostHugePageDma host_dma_;
    bool use_moe_cache_ = false;
    MoeVramPlan moe_vram_plan_{};
    MappedHostExpertStore moe_host_store_;
    InGraphMoeCache moe_cache_;
    void* d_moe_cache_bank_ = nullptr;
    Qwen4ModelWeights weights_;
    DualSlotRecurrentState state_;
    QsaPagedKvCache kv_;
    QsaPagedKvCache mtp_kv_;
    PrefixRingCache prefix_ring_;
    DFly2Weights dfly2_;
    Qwen4DFlash2 dflash2_;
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
    HcFp8Streams   d_streams_fp8_{};           // [MAX_CHUNK, 4, 2048] E4M3 + [MAX_CHUNK, 4, 16] FP16 scales
    bool           use_hc_fp8_streams_ = false;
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
    MtpGraphPacket*     h_mtp_pkt_  = nullptr; // pinned host packet for graph-captured MTP drafts
    MtpGraphPacket*     d_mtp_pkt_  = nullptr; // GPU packet for graph-captured MTP drafts
    cudaGraphExec_t graph_dfly2_exec_[6] = {}; // cached static CUDA Graph per draft_k in [1..5]
    cudaGraphExec_t graph_df2_head_exec_[8] = {}; // cached static CUDA Graph for DFlash-2 lm_head + topk16 per draft_k in [1..7]
    cudaGraphExec_t graph_mtp_exec_[MtpGraphPacket::MAX_DRAFT_STEPS + 1][2] = {}; // [draft_k][is_sparse]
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

    // Static CUDA/HIP Graph for M=2..16 Speculative Target Verify (eliminates ~1,000 eager kernel launches!)
    struct alignas(256) VerifyInputPacket {
        __nv_bfloat16 embed[DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::HIDDEN_SIZE];
        int16_t       ngram_rows[DualSlotRecurrentState::MAX_VERIFY_TOK * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS];
        int32_t       past_len;
        int32_t       branch_b_idx; // 0 = linear; >0 = branch_b_start | (fork_depth << 8)
        int32_t       _pad[14];
    };
    VerifyInputPacket* h_ver_pkt_   = nullptr;
    VerifyInputPacket* d_ver_pkt_   = nullptr;
    int32_t*           d_ver_inv_   = nullptr; // static [0..MAX_VERIFY_TOK*16-1]
    int32_t*           d_ver_heads_ = nullptr; // static [0..15 repeated MAX_VERIFY_TOK x]
    cudaGraphExec_t graph_ver_exec_[2][DualSlotRecurrentState::MAX_VERIFY_TOK + 1][2] = {}; // [committed_slot][M][is_sparse]

    // Continuous Batching (B = 1..MAX_BATCH_SLOTS concurrent requests)
    struct BatchSlotState {
        float*  gdn_state   = nullptr; // [30][32][128][128] FP32 (120 MiB)
        half*   gdn_conv    = nullptr; // [30][8192][3] FP16 (2.81 MiB)
        half*   ple_conv    = nullptr; // [8192][9] FP16 (0.28 MiB)
        half*   qsa_idx_raw = nullptr; // [10][4][128] FP16 (10 KiB)
        int     seq_len     = 0;
        int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};
    };
    struct alignas(256) BatchDecodePacket {
        __nv_bfloat16 embed[MAX_BATCH_SLOTS * ModelConfig::HIDDEN_SIZE];
        int16_t       ngram_rows[MAX_BATCH_SLOTS * ModelConfig::PLE_NUM_HEADS * ModelConfig::PLE_ROW_WORDS];
        int32_t       past_len[MAX_BATCH_SLOTS];
        int32_t       kv_base[MAX_BATCH_SLOTS];
        int32_t       slot_ids[MAX_BATCH_SLOTS];
        float*        gdn_state_ptrs[MAX_BATCH_SLOTS];
        half*         gdn_conv_ptrs[MAX_BATCH_SLOTS];
        half*         ple_conv_ptrs[MAX_BATCH_SLOTS];
        half*         idx_raw_ptrs[MAX_BATCH_SLOTS];
        const int32_t* page_table_ptrs[MAX_BATCH_SLOTS];
    };
    int                max_batch_slots_ = 1;
    int                slot_kv_cap_     = 0;
    bool               cow_enabled_     = false;
    int                cow_max_pages_   = 0;
    int32_t*           d_slot_page_tables_ = nullptr; // [MAX_BATCH_SLOTS][cow_max_pages_] static arena
    CowPagePool        cow_pool_;
    BatchSlotState     extra_slots_[MAX_BATCH_SLOTS - 1] = {};
    BatchDecodePacket* h_batch_pkt_     = nullptr;
    BatchDecodePacket* d_batch_pkt_     = nullptr;
    cudaEvent_t        ev_batch_dma_    = nullptr;
    cudaGraphExec_t    graph_batch_exec_[MAX_BATCH_SLOTS + 1][2] = {}; // [B][is_sparse]

    void sync_slot_page_table_to_gpu(int slot);
    void sync_slot0_if_solo();
    void apply_cow_copies(const std::vector<CowPageCopyOp>& copies);

    bool last_fwd_computed_argmax_ = false;
    bool use_m1_cuda_graph_ = true;
    mutable std::atomic<uint64_t> graph_hits_{0};
    mutable std::atomic<uint64_t> graph_misses_{0};

    void capture_m1_graph(int slot, int is_sparse);
    void capture_verify_graph(int slot, int M, int is_sparse);
    void capture_batch_graph(int B, int is_sparse);
    void capture_mtp_graph(int draft_k, int is_sparse);
    void destroy_m1_graphs();
    void run_moe_layer(int layer_id, const half* x, const MoEWeights& moe, float* out_f32,
                       void* scratch, int M, bool use_aux = false);

    // Shared Batched Halo-Warmed Seeded Contiguous Exact 1x Span Refresher (Prefill Stage 3b + LazyPHOTON Decode!)
    void refresh_compressed_spans_exact(
        const int64_t* full_tokens,
        const int32_t* span_starts_64,
        const uint32_t* span_is_island_head,
        int num_spans,
        int halo_tokens,
        int max_spans_override = 0
    );
    void disarm_lazy_photon();
    void maybe_lazy_refresh_decode();
    // Re-arm LazyPHOTON over the compressed range of a restored PHOTON leaf
    // (see prefill_with_prefix_cache).
    void arm_lazy_photon_from_leaf(
        const int64_t* tokens, int total_M, const PrefixRingCache::LeafInfo& leaf,
        const std::vector<uint8_t>* restored_exact_mask = nullptr
    );
    // Write back dirty 2,048-token KV chunks touched by span_starts_64 into PrefixRing (L2 + L3).
    void writeback_dirty_photon_chunks(
        const int64_t* full_tokens, const int32_t* span_starts_64, int num_spans
    );
    // GDN anchor (state right after the exact front) for a restored leaf's span refreshes.
    // Runs before the leaf restore; leaves the compute stream synchronized.
    void resolve_photon_anchor(const int64_t* tokens, int comp_start, int pinned_prefix = 0, Hash128 tenant_salt = {});
    static constexpr int kMaxFrontRebuild = 4096; // largest exact front re-run for an anchor

    // Per-prefix PHOTON-DSA FP16 GDN checkpoints (replaces global static vector; spills to L3 NVMe when enabled).
    struct GdnCkptItem {
        int pos = 0;
        bool on_disk = false;
        std::vector<half> f16;
    };
    struct GdnCkptBucket {
        Hash128 root{};
        uint64_t epoch = 0;
        std::vector<GdnCkptItem> items;
    };
    std::vector<GdnCkptBucket> gdn_ckpt_buckets_;
    uint64_t gdn_ckpt_epoch_ = 0;
    std::vector<half> gdn_ckpt_io_buf_; // reusable 30 MiB staging buffer for L3 disk I/O
    Hash128 active_gdn_ckpt_root_{};
    static Hash128 compute_gdn_ckpt_root(const int64_t* full_tokens, int n_tokens, Hash128 tenant_salt = {});
    GdnCkptBucket* find_gdn_ckpt_bucket(Hash128 root);
    GdnCkptBucket& reset_gdn_ckpt_bucket(Hash128 root);

    // Stationary 30-layer GDN anchor snapshot [30, 32, 128, 128] FP16 (30 MiB static arena) captured after Exact Front Anchor!
    half* d_photon_gdn_anchor_f16_ = nullptr;
    bool  has_photon_gdn_anchor_   = false;

    // LazyPHOTON On-Demand Decode-Time Exact KV Materialization state:
    bool                 lazy_active_          = false;
    int                  lazy_comp_start_      = 0; // 4-aligned start of PHOTON-compressed region
    int                  lazy_comp_end_        = 0; // 4-aligned end of PHOTON-compressed region
    int                  lazy_pinned_prefix_   = 0; // KVGov pinned system prefix for dirty-chunk writeback
    Hash128              lazy_tenant_salt_{};       // KVGov tenant salt for dirty-chunk writeback
    int                  lazy_decode_steps_    = 0; // decode steps since prefill
    int                  lazy_triggers_used_   = 0; // bounded on-demand refresh bursts used so far
    int                  lazy_max_triggers_    = 1; // max bounded lazy-refresh bursts per request
    int                  lazy_max_tiles_burst_ = 4; // max 64-tok tiles refreshed per burst
    std::vector<int64_t> lazy_prompt_tokens_;       // host copy of prompt token IDs (~256 KiB @ 32K)
    std::vector<uint8_t> lazy_exact_blk_mask_;      // host mirror of 4-token block exactness mask
    std::vector<int>     lazy_exact_tiles_;         // compressed tiles made exact so far (leaf memory)
    std::vector<std::pair<int, int>> next_pinned_exact_ranges_; // atomic exact ranges (e.g. tool schemas)
    std::vector<uint8_t> next_photon_structural_ratios_;        // Issue #24 per-8-tok structural floors ({1,4,8})
    // LazyPHOTON memory of the live session: a turn resumed in place after a PHOTON prompt
    // reuses the compressed KV as it is, so the range, the exact tiles and the front anchor
    // survive the request (see remember_session_refinement / resume_session).
    int sess_comp_start_ = 0;
    int sess_comp_end_   = 0;
    int sess_pinned_prefix_ = 0;
    Hash128 sess_tenant_salt_{};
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
    // Device table behind the MRoPE override ([mrope_cap_] = 3 * prompt length).
    int32_t* d_mrope_table_ = nullptr;
    size_t mrope_cap_ = 0;
    std::vector<int64_t> recent_tokens_;
    void append_recent_tokens(const int64_t* toks, int n, bool advance_cursor = true);

    // In-place session resume: host copy of the recurrent state (GDN + conv + PLE conv + QSA idx tail) at `len`.
    // QSA KV is append-only, so rolling back to `len` needs only `kv_.seq_len = len` (+ Tier-2 ring refresh).
    struct RecurrentCheckpoint {
        std::vector<uint8_t> buf;
        int64_t ple_last_ids[2] = {0, 0};
        int len = 0; // 0 = invalid
    };
    RecurrentCheckpoint ckpt_sys_;            // end of the pinned system/tools prefix
    RecurrentCheckpoint ckpt_last_;           // end of the last prefilled prompt (= start of the assistant turn)
    std::vector<int64_t> session_prompt_;     // prompt whose KV occupies kv_[0, size); empty = nothing reusable
    Hash128 session_tenant_salt_{};           // KVGov tenant salt owning the live VRAM session checkpoints
    void save_checkpoint(RecurrentCheckpoint& c, int len);
    void restore_checkpoint(const RecurrentCheckpoint& c);
    int  resume_session(const int64_t* tokens, int M, Hash128 tenant_salt = {});
    int  session_resume_len(const int64_t* tokens, int M, Hash128 tenant_salt = {}) const;
    struct SessionStash {
        RecurrentCheckpoint sys, last;
        std::vector<int64_t> prompt;
        Hash128 tenant_salt{};
        std::vector<uint8_t> kv; // packed KV chunks [0, kv_chunks * BLOCK_TOKENS)
        int kv_chunks = 0;
        int sess_comp_start = 0;  // the session's LazyPHOTON memory, set aside with it
        int sess_comp_end   = 0;
        int sess_pinned_prefix = 0;
        Hash128 sess_tenant_salt{};
        std::vector<int>     sess_tiles;
        std::vector<uint8_t> sess_anchor;
    };
    SessionStash stash_;
    bool guest_ = false;

    // Sub-block active-session live cursor (KVarN tail snapshot).
    struct PendingBoundary {
        int prefix_len = 0;
        Hash128 parent_hash{};
        Hash128 hash{};
    };
    Hash128 live_chain_hash_{};
    int live_chain_base_ = 0;
    bool live_cursor_valid_ = false;
    bool last_turn_had_visuals_ = false;
    std::vector<int64_t> live_tail_toks_;
    std::vector<PendingBoundary> live_pending_boundaries_;
    void invalidate_live_cursor();
    void seed_live_cursor(const Hash128& chain_hash, int chain_base, const int64_t* tail_toks, int tail_count);
    void advance_live_cursor(const int64_t* toks, int n);
    void capture_live_tail_if_eligible();
    int consecutive_guests_ = 0;
    bool last_step_had_overhead_ = false;
    std::function<bool()> cancel_;
    void check_cancel() const { if (cancel_ && cancel_()) throw RequestCancelled(); }
    int  lookup_ngram_draft(int64_t pending_token, int max_k, int64_t* out_draft) const;

    // CacheScout worker + install gate (gate serializes only brief host-RAM ring installs).
    void prefetch_one_block_(const Hash128& hash, const std::atomic<bool>& stop);
    void run_prefetch_gate_(const std::function<void()>& fn);
    CacheScout cache_scout_;
    mutable std::mutex prefetch_gate_mtx_;
    std::function<void(const std::function<void()>&)> prefetch_install_gate_;

    // EVICT-lite startup cost-model planner for adaptive MTP verification depth
    // (arXiv:2605.00342). Opt-in via NEFON_MTP_EVICT=1; disabled by default so
    // upstream draft-length selection is bit-identical.
    bool         mtp_evict_enabled_ = false;
    EvictPlanner evict_planner_;
    void init_evict_planner();
    void profile_evict_costs();

    bool initialized_ = false;
};

// Scope of a guest request; see HyperFoldEngine::begin_guest().
class GuestScope {
public:
    GuestScope(HyperFoldEngine& e, const int64_t* tokens, int M, int footprint, Hash128 tenant_salt = {})
        : e_(e), on_(e.begin_guest(tokens, M, footprint, tenant_salt)) {}
    ~GuestScope() { if (on_) e_.end_guest(); }
    GuestScope(const GuestScope&) = delete;
    GuestScope& operator=(const GuestScope&) = delete;

private:
    HyperFoldEngine& e_;
    bool on_;
};

} // namespace hf
