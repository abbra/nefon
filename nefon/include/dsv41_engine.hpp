#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_cpu_exl3.hpp"
#include "dsv41_kernels.cuh"
#include "dsv41_paged_kv.hpp"
#include "dsv41_sidecar.cuh"
#include "dsv41_dsml_drafter.hpp"
#include "dsv41_tokenizer.hpp"
#include "dsv41_tp4_comm.cuh"
#include "dsv41_weights.cuh"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace hf {
namespace dsv41 {

struct Dsv41EngineOptions {
    std::vector<int> gpus = {0, 1, 2, 3};
    int max_seq_len = 131072;
    int prefill_chunk = 4096;
    int attn_tile_t = 512;
    int moe_slice_t = 1024;
    size_t vram_reserve_bytes = 2432ULL << 20;
    size_t lru_safety_margin_bytes = 800ULL << 20;  // Reserve headroom for 366 MiB KV pool + BF16 sidecars + concurrent VisionEncoder/cuBLAS
    bool enable_dspark = true;
    float dspark_conf_threshold = 0.35f;
    bool enable_photon = true;
    int photon_compress = 8;
    int photon_min_tokens = 4096;
    int photon_tail_tokens = 256;
    bool enable_tp = true;
    bool verbose = true;
    size_t prefix_cache_bytes = 16384ULL << 20; // 0 = disabled (--no-prefix-ring); env NEFON_DSV41_PREFIX_CACHE_MIB overrides
    std::string session_file;      // optional disk persistence file (--session-resume / --prefix-ring-file)
    int max_batch_slots = 1;       // 1..16 concurrent KV slots for paged continuous batching (--max-batch)
};

struct Dsv41GenParams {
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0.0f;
    bool adaptive_sampling = false; // true when client omitted temperature and NEFON_DSV41_ADAPTIVE_SAMPLER!=0
    float unbound_alpha = 0.0f;     // >0 activates Runtime Unbound Switch (0.0 = default OFF, 0% perturbation)
    bool use_dspark = true;
    int harness_prefix_tokens = 0; // if >= 256 and < N, pin an exact full-ring snapshot at this boundary
    std::vector<int32_t> stop_token_ids;
    std::function<bool(int32_t token_id)> on_token;
    const std::atomic<bool>* should_yield = nullptr; // optional: return finish_reason="yield" after current step (keeps KV intact)
    const std::atomic<bool>* clean_stop = nullptr;   // optional: set by on_token on clean DSML fast-stop (preserves prefix cache)
    int think_budget_tokens = 0;                     // soft think-budget ceiling (auto 80% reserve when >=512)
    int reasoning_effort = 75;                       // 1..100 parsed reasoning effort
    int min_think_tokens = 0;                        // soft </think> logit floor for xhigh/max deep/creative prompts
    bool creative_post_think = false;                // auto creative T=0.70, min_p=0.045 AFTER </think> on poetry/music/story
    bool started_in_thinking = false;                // true if generation prompt ends inside <think>
    bool enable_loop_guard = true;                   // Dsv41LoopGuard (also gated by NEFON_DSV41_LOOP_GUARD!=0)
    std::shared_ptr<const DsmlTrieDrafter> dsml_drafter; // optional compiled per-request DSML Token-ID Trie drafter
    std::string response_format_json;                // optional serialized OpenAI response_format for ConstrainedGrammar
    // DeepSeek Harness (/v1/messages) scheduling & session metadata
    std::string session_id;
    std::string parent_session_id;
    std::string user_id;
    bool is_compact = false;
    int priority_lane = -1; // -1=auto, 0=micro/urgent, 1=interactive, 2=bulk
};

struct Dsv41GenResult {
    std::vector<int32_t> gen_ids;
    std::string finish_reason = "length";
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int cached_prompt_tokens = 0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    int suffix_steps = 0;
    int suffix_accepted = 0;
    int dsml_trie_steps = 0;
    int dsml_trie_accepted = 0;
    int decode_steps = 0;
    bool used_photon = false;
    bool loop_guard_triggered = false;
    bool aborted = false;
};

struct Dsv41KvState {
    int max_seq_len = 0;
    int pos = 0;
    int dspark_pos = 0;

    std::vector<float*> layer_ring_kv;
    std::vector<int> layer_gpu_idx;

    static constexpr int kNumKvSrc = 4;
    static constexpr int kKvSrcLayers[kNumKvSrc] = {2, 8, 14, 20};
    struct CompKvBuf {
        int ratio = 1;
        int owner_gpu = 0;
        int clen = 0;
        int cap = 0;
        int causal_offset = 0;
        bool use_fp4 = true;
        bool paged = false;            // if true, ckv_codes..ik_b256_max alias Dsv41PagedKvPool (non-owning!)
        int32_t* d_page_table = nullptr;
        int page_table_cap = 0;
        float* ckv = nullptr;
        float* ik  = nullptr;
        uint8_t* ckv_codes = nullptr;
        uint8_t* ckv_scales = nullptr;
        uint8_t* ik_codes = nullptr;
        uint8_t* ik_scales = nullptr;
        static constexpr int kQuestBlock = 64;
        static constexpr int kQuestSuper = 256;
        int quest_cap = 0;
        int quest256_cap = 0;
        half* ik_bmin = nullptr;      // [quest_cap, 128] FP16 round-down exact lower bound
        half* ik_bmax = nullptr;      // [quest_cap, 128] FP16 round-up exact upper bound
        half* ik_b256_min = nullptr;  // [quest256_cap, 128]
        half* ik_b256_max = nullptr;  // [quest256_cap, 128]
        int mirror_gpu = -1;
        int mirror_clen = 0;
        float* mirror_ckv = nullptr;
        float* mirror_ik  = nullptr;
        uint8_t* mirror_ckv_codes = nullptr;
        uint8_t* mirror_ckv_scales = nullptr;
        uint8_t* mirror_ik_codes = nullptr;
        uint8_t* mirror_ik_scales = nullptr;
        bool has_half = false;
        float* half_kvc = nullptr;
        float* half_sc  = nullptr;
        float* spec_kvc = nullptr;
        float* spec_sc  = nullptr;
    };
    CompKvBuf comp[kNumKvSrc];

    int dspark_gpu = 0;
    float* dspark_ring_kv[3] = {};

    static constexpr int kMaxSpecBackup = 16;
    int bak_pos = 0;
    int bak_clen[kNumKvSrc] = {};
    bool bak_has_half[kNumKvSrc] = {};
    float* bak_half_kvc[kNumKvSrc] = {};
    float* bak_half_sc[kNumKvSrc] = {};
    std::vector<float*> bak_layer_rings;
    std::vector<int> bak_ring_slots;

    void init(const Dsv41Weights& w, int max_seq);
    void init_for_rank(const Dsv41Weights& w, int max_seq, int rank);
    void init_for_rank_paged(const Dsv41Weights& w, int max_seq, int rank, const Dsv41PagedKvPool& pool);
    void reset(const std::vector<cudaStream_t>& streams);
    void release(const Dsv41Weights& w);
    void save_spec_checkpoint(int n_tokens, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus);
    void rollback_spec_checkpoint(int keep_pos, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus);
};

class Dsv41Engine {
public:
    Dsv41Engine() = default;
    ~Dsv41Engine();

    Dsv41Engine(const Dsv41Engine&) = delete;
    Dsv41Engine& operator=(const Dsv41Engine&) = delete;

    void init(const std::string& model_dir, const Dsv41EngineOptions& opts = {});
    void release();
    void reset();
    size_t promote_hot_experts(int max_swaps_per_layer = 24);

    void forward_trunk(
        const int32_t* tokens,
        int T,
        bool need_all_logits,
        std::vector<float>* host_logits = nullptr,
        int max_layer_excl = -1,
        bool capture_dspark_taps = true
    );

    bool prefill_prompt(
        const int32_t* tokens,
        int N,
        std::vector<float>& last_logits,
        bool allow_photon = true
    );

    Dsv41GenResult generate(
        const std::vector<int32_t>& prompt_tokens,
        const Dsv41GenParams& params
    );

    static int32_t sample_logits(
        const float* logits,
        int vocab_size,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state,
        float min_p = 0.0f
    );

    void dspark_seed(int p0, int n_rows, int tap_row_offset = 0);
    void dspark_draft(
        int32_t prev_tok,
        int p0,
        std::vector<int32_t>& out_tokens,
        std::vector<float>& out_confs
    );

    const Dsv41Weights& weights() const { return weights_; }
    const Dsv41Tokenizer& tokenizer() const { return tokenizer_; }
    const Dsv41Config& config() const { return weights_.config(); }
    const Dsv41EngineOptions& options() const { return opts_; }
    const Dsv41KvState& kv_state() const { return kv_; }
    static constexpr int kMaxBatchSlots = 16;
    int max_batch_slots() const { return max_batch_slots_; }
    bool paged_kv_enabled() const { return paged_kv_enabled_; }
    int active_slot() const { return active_slot_; }
    void set_active_slot(int slot);
    void set_slot_unbound_alpha(int slot, float alpha);
    float slot_unbound_alpha(int slot) const;
    void set_slot_has_vision(int slot, bool has_vis);
    bool slot_has_vision(int slot) const;
    struct SidecarStatus {
        uint64_t epoch = 0;
        std::string core_path;
        std::string unbound_path;
        int core_ffn_layers = 0;
        int core_bias_layers = 0;
        int unbound_ffn_layers = 0;
        int unbound_proj_layers = 0;
    };
    // Hot-reload Core (Slot 0) and/or Unbound (Slot 1) sidecars on all TP4 GPUs (<1s). Caller must hold exclusive access.
    void reload_sidecar_tp4(bool update_core, const std::string& core_path,
                            bool update_unbound, const std::string& unbound_path);
    void set_vision_overlay_path(const std::string& path) { vision_overlay_path_ = path; }
    uint64_t sidecar_fingerprint() const;
    SidecarStatus sidecar_status() const;
    // Run exact TP4 forward on `tokens` (<= prefill_chunk) and capture HC-averaged last-token residual [5120] F32
    // at each layer in `layers`, plus optional per-layer [384] routed expert hit counts. Resets slot 0 afterwards.
    void extract_last_layer_states_tp4(
        const std::vector<int32_t>& tokens,
        const std::vector<int>& layers,
        std::vector<std::vector<float>>& out_mean_h,
        std::vector<std::vector<uint32_t>>* out_moe_hist = nullptr,
        float unbound_alpha = 0.0f
    );
    size_t prefix_match_len(const std::vector<int32_t>& prompt_tokens) const;
    void prefill_for_batch_slot(int slot, const std::vector<int32_t>& prompt_tokens, int harness_prefix_tokens,
                                std::vector<float>& out_logits, int& out_cached, bool& out_photon);
    void save_slot_prefix_cache(int slot);
    void decode_batch_tp4(const int* slots, const int32_t* tokens, int B, bool all_greedy,
                          int32_t* out_argmax, std::vector<float>* out_logits);

    struct RaggedSpecSlotIn {
        int slot = 0;
        int32_t cur_tok = 0;
        float temperature = 0.0f;
        float top_p = 1.0f;
        int top_k = 0;
        float min_p = 0.0f;
        int32_t suppress_tok = -1;                   // optional token ID to softly bias (e.g. </think>)
        float suppress_bias = 0.0f;                  // additive logit bias (negative suppresses)
        uint64_t* rng = nullptr;
        std::vector<int32_t> drafts;
        std::vector<float> confs;
        // Optional speculative tree topology (size == 1 + drafts.size(), [0] = -1, [i] = parent row in [0, i-1]).
        // Empty => standard linear chain verification.
        std::vector<int32_t> tree_parents;
        // Optional Constrained JSON grammar mask:
        //   - Forced-literal mode (`grammar_mask_stride == 0`): drafts[0..forced_accept_count-1]
        //     are deterministically forced, then row `forced_accept_count` is masked by `grammar_mask`.
        //   - Speculative grammar mode (`grammar_mask_stride > 0`): row `lt` (0..drafts.size()) is
        //     masked by `grammar_mask + lt * grammar_mask_stride`.
        const uint32_t* grammar_mask = nullptr;
        int forced_accept_count = 0;
        int grammar_mask_stride = 0;
        // Optional boundary token (e.g. </think>): stop verifying speculative drafts right after emitting it
        // so grammar constraints activate cleanly on the very next token.
        int32_t stop_spec_at_tok = -1;
    };
    struct RaggedSpecSlotOut {
        int accepted = 0;
        std::vector<int32_t> emitted; // always 1 + accepted lossless verified tokens
    };
    bool dspark_enabled() const { return opts_.enable_dspark && weights_.num_mtp_layers() == 3; }
    int dspark_block_size() const { return weights_.config().dspark_block_size; }
    void get_slot_token_history(int slot, std::vector<int32_t>& out) const;
    void dspark_draft_batch_tp4(
        const int* slots, const int32_t* prev_toks, int B_ds,
        std::vector<int32_t>* out_tokens, std::vector<float>* out_confs
    );
    // 3-Branch 8-Node lossless DSpark Markov Tree drafter for solo B=1 decode (<0.15ms extra Markov GEMV).
    void dspark_draft_tree_tp4(
        int slot, int32_t prev_tok, int max_nodes,
        std::vector<int32_t>& out_drafts,
        std::vector<float>& out_confs,
        std::vector<int32_t>& out_parents
    );
    void decode_ragged_spec_tp4(const RaggedSpecSlotIn* inputs, int B, RaggedSpecSlotOut* outputs);

    struct MultiPrefillReq {
        int slot = 0;
        const int32_t* tokens = nullptr;
        int len = 0;
        bool run_l21_39 = true;
        std::vector<float>* out_last_logits = nullptr;
        const std::unordered_map<int, const __nv_bfloat16*>* embed_overrides = nullptr;
    };
    void prefill_multi_tp4(const MultiPrefillReq* reqs, int K);
    int prepare_slot_prefix_tp4(int slot, const std::vector<int32_t>& prompt_tokens,
                                std::vector<float>* out_exact_logits = nullptr, int max_hit_pos = -1);
    void finalize_slot_prefill_tp4(int slot, int N_prompt, int p_hit,
                                   const std::vector<float>& last_logits,
                                   bool save_snapshot = true, bool pin_root = false);
    void dspark_seed_slot_tp4(int slot, int p0, int n_rows, int tap_row_offset);

    int slot_pos(int slot) const;
    void invalidate_slot_live_logits();
    void print_tp4_graph_stats() const;
    void save_hot_profile(const std::string& path);
    uint64_t get_pg_issued() const { return ws_.empty() ? 0 : ws_[0].stat_pg_issued; }
    uint64_t get_pg_hits() const { return ws_.empty() ? 0 : ws_[0].stat_pg_hits; }
    uint64_t get_ghost_skipped() const { return ws_.empty() ? 0 : ws_[0].stat_ghost_skipped; }
    void set_dspark_conf_threshold(float v) { opts_.dspark_conf_threshold = v; }
    void set_dspark_cum_threshold(float v) { dspark_cum_th_ = v; }
    float dspark_cum_threshold() const { return dspark_cum_th_; }
    void set_moe_tail_skip(float frac, int min_keep);
    float moe_tail_skip_frac() const { return (!ws_.empty() && ws_[0].h_tail_skip) ? ws_[0].h_tail_skip->frac : 0.0f; }
    int moe_tail_min_keep() const { return (!ws_.empty() && ws_[0].h_tail_skip) ? ws_[0].h_tail_skip->min_keep : 4; }
    bool tp4_ar_bf16() const { return tp4_comm_.ar_bf16(); }
    void set_tp4_ar_bf16(bool v) { if (tp4_comm_.ar_bf16() != v) { tp4_comm_.set_ar_bf16(v); invalidate_tp4_graphs(); } }
    bool tp4_ar_int16() const { return tp4_comm_.ar_int16(); }
    void set_tp4_ar_int16(bool v) { if (tp4_comm_.ar_int16() != v) { tp4_comm_.set_ar_int16(v); invalidate_tp4_graphs(); } }
    int ghost_cold_mode() const { return ghost_cold_mode_; }
    void set_ghost_cold_mode(int m) { ghost_cold_mode_ = m; }
    float cpu_cold_ratio() const { return cpu_cold_ratio_; }
    void set_cpu_cold_ratio(float v) { cpu_cold_ratio_ = v; }
    int cpu_cold_max_m() const { return cpu_cold_max_m_; }
    void set_cpu_cold_max_m(int v) { cpu_cold_max_m_ = v; }
    int cpu_cold_min_gpu() const { return cpu_cold_min_gpu_; }
    void set_cpu_cold_min_gpu(int v) { cpu_cold_min_gpu_ = v; }
    float cpu_cold_credit() const { return cpu_cold_credit_; }
    void set_cpu_cold_credit(float v) { cpu_cold_credit_ = v; }
    int pf_cpu_max_t() const { return pf_cpu_max_t_; }
    void set_pf_cpu_max_t(int v) { pf_cpu_max_t_ = v; }
    int pf_cpu_max_m() const { return pf_cpu_max_m_; }
    void set_pf_cpu_max_m(int v) { pf_cpu_max_m_ = v; }
    float pf_cpu_ratio() const { return pf_cpu_ratio_; }
    void set_pf_cpu_ratio(float v) { pf_cpu_ratio_ = v; }
    void clear_prefix_cache();
    size_t prefix_cache_bytes() const { return prefix_cache_bytes_; }
    size_t prefix_cache_entries() const { return prefix_cache_.size(); }
    size_t prefix_cache_pinned() const {
        size_t n = 0;
        for (const auto& sn : prefix_cache_) if (sn.pinned) ++n;
        return n;
    }
    size_t prefix_cache_limit_bytes() const;
    bool save_prefix_ring_disk(const std::string& path, bool pinned_only = false, size_t max_bytes = 0) const;
    size_t load_prefix_ring_disk(const std::string& path);
    void set_embed_overrides(std::vector<int> positions, std::vector<__nv_bfloat16> rows_bf16);
    void clear_embed_overrides();
    void extract_l20_boundary_tp4(
        const std::vector<int32_t>& tokens,
        std::vector<uint16_t>& out_h20_bf16,
        std::vector<float>& out_pre19,
        std::vector<float>& out_ref_logprobs,
        std::vector<int32_t>& out_top1_ids,
        std::vector<float>& out_top1_vals
    );
    void get_moe_stats(uint64_t& vram_hits, uint64_t& lru_hits, uint64_t& cold_misses) const {
        vram_hits = lru_hits = cold_misses = 0;
        if (weights_.is_tp() && !ws_.empty()) {
            vram_hits = ws_[0].stat_vram_hits;
            lru_hits = ws_[0].stat_lru_hits;
            cold_misses = ws_[0].stat_cold_misses;
            return;
        }
        for (const auto& w : ws_) { vram_hits += w.stat_vram_hits; lru_hits += w.stat_lru_hits; cold_misses += w.stat_cold_misses; }
    }

private:
    struct GpuActBuffers {
        int device_id = 0;
        float* h = nullptr;
        float* pre = nullptr;
        float* a_pre = nullptr;
        float* a_post = nullptr;
        float* a_comb = nullptr;
        float* f_pre = nullptr;
        float* f_post = nullptr;
        float* f_comb = nullptr;
        float* x_f32 = nullptr;
        half*  x_f16 = nullptr;
        float* y_f32 = nullptr;
        float* qr = nullptr;
        half*  qr_f16 = nullptr;
        float* kv = nullptr;
        half*  wo_cat = nullptr;
        half*  wo_parts = nullptr;

        float* q = nullptr;
        float* o_attn = nullptr;
        half*  o_f16 = nullptr;
        float* kv_win_stage = nullptr;

        float*   idx_work = nullptr;
        size_t   idx_work_elems = 0;
        uint8_t* cand_mask = nullptr;
        int      cand_stride = 0;
        int32_t* topk_idx = nullptr;
        int32_t* d_pos_ids = nullptr;
        int32_t* moe_idx = nullptr;
        float*   moe_w = nullptr;
        half*    moe_sc = nullptr;
        uint8_t* d_is_vis = nullptr; // [T_act] 1=vision token, 0=text
        float*   d_row_alphas = nullptr; // [T_act] per-row Unbound Switch alpha (0.0 = OFF)

        float2* rope_win = nullptr;
        float2* rope_comp = nullptr;

        uint8_t* eg_codes = nullptr;
        uint8_t* eg_scales = nullptr;
        half*    eg_e16 = nullptr;
        float*   eg_kv = nullptr;

        float* comp_scr = nullptr;
        half*  comp_scr16 = nullptr;
        float* ckv_tmp = nullptr;
        float* ik_tmp = nullptr;

        // TP=4 per-rank buffers
        __nv_bfloat16* d_embed_in = nullptr;
        int32_t* d_iota_tok = nullptr;
        float* d_logits_local = nullptr;
        int32_t* d_argmax_gid = nullptr;
        float* d_taps = nullptr;
        float* d_ds_main_x = nullptr;
        float* d_ds_kv_tmp = nullptr;
        float* d_ds_h = nullptr;
        float* d_ds_pre = nullptr;
        float* d_ds_allkv = nullptr;
        float* d_ds_logits = nullptr;
        float* d_ds_m_logits = nullptr;
        half*  d_ds_m1_f16 = nullptr;
        float* d_ds_conf = nullptr;
        __nv_bfloat16* d_ds_noise = nullptr;
        int32_t* d_ds_prev_toks = nullptr;
        Dsv41RaggedMeta* d_ragged_meta = nullptr;
        int32_t* d_ragged_keep = nullptr;
        // Tiny (<1 MiB/GPU) scratch buffers for lossless DSpark 8-node tree verification:
        float*    d_tree_kv_save   = nullptr; // [40, 8, head_dim]
        half*     d_tree_comp_x    = nullptr; // [4, 8, H]
        uint32_t* d_tree_comp_mask = nullptr; // [4, 8]
        int32_t*  d_tree_pair_pos  = nullptr; // [8]
        int32_t*  d_tree_win_rows  = nullptr; // [8]
        float*    d_y_cpu_f32      = nullptr; // [32, H] rank-0 staging for CPU-offloaded cold experts
    };

    void run_layer_range(
        int l_begin,
        int l_end_excl,
        const int32_t* h_tokens,
        int T,
        int pos0,
        bool capture_dspark_taps,
        std::vector<int>& out_src_clen,
        const int32_t* h_pos_ids = nullptr,
        float* h_l20_probe_scores = nullptr,
        int l20_probe_rows = 0,
        int ring_win_base = 0,
        bool write_ring_orig_pos = false,
        bool resume_from_l20 = false
    );

    bool prefill_photon_dsa(const int32_t* tokens, int N, std::vector<float>& last_logits);

    void handoff_gpu(int src_gi, int dst_gi, int T, const std::vector<int>& src_clen, int cur_topk_cnt, bool copy_cand);
    void compute_head_logits(int T, bool need_all_logits, std::vector<float>& host_logits);

    Dsv41EngineOptions opts_;
    Dsv41Tokenizer tokenizer_;
    Dsv41Weights weights_;
    Dsv41KvState kv_;
    std::vector<Dsv41DeviceWorkspace> ws_;
    std::vector<GpuActBuffers> gb_;
    bool initialized_ = false;
    int verify_exact_prefix_ = 0;  // 0 = all tokens exact; [1..T-1] = ghost-cold suffix gating
    bool last_flat_moe_ = true;
    bool record_pf_hist_ = false;
    bool pf_hist_valid_ = false;
    bool has_vis_toks_ = false;
    float dspark_cum_th_ = -1.0f; // <0 => use default/env NEFON_DSV41_DSPARK_CUM
    int ghost_cold_mode_ = -1;    // <0 => use env NEFON_DSV41_GHOST_COLD; 0=off, 1=on
    float cpu_cold_ratio_ = -1.0f;  // <0 => use env NEFON_DSV41_CPU_COLD_RATIO (default 0.85); 0=off
    int cpu_cold_max_m_ = -1;       // <0 => use env NEFON_DSV41_CPU_COLD_MAX_M (default 2)
    int cpu_cold_min_gpu_ = -1;     // <0 => use env NEFON_DSV41_CPU_COLD_MIN_GPU (default 1)
    float cpu_cold_credit_ = -1.0f; // <0 => use env NEFON_DSV41_CPU_COLD_CREDIT (default 0.0 ms)
    int pf_cpu_max_t_ = -1;         // <0 => use env NEFON_DSV41_PREFILL_CPU_MAX_T (default 1280); 0=off
    int pf_cpu_max_m_ = -1;         // <0 => use env NEFON_DSV41_PREFILL_CPU_MAX_M (default 6)
    float pf_cpu_ratio_ = -1.0f;    // <0 => use env NEFON_DSV41_PREFILL_CPU_RATIO (default 0.80)

    __nv_bfloat16* d_embed_noise_last_ = nullptr;
    __nv_bfloat16* d_embed_row_last_ = nullptr;
    float* d_taps_last_ = nullptr;
    int tap_cap_ = 0;
    float* d_dspark_main_x_ = nullptr;
    float* d_dspark_kv_tmp_ = nullptr;
    float* d_dspark_h_ = nullptr;
    float* d_dspark_pre_ = nullptr;
    float* d_dspark_allkv_ = nullptr;
    float* d_dspark_logits_ = nullptr;
    float* d_dspark_m_logits_ = nullptr;
    half*  d_dspark_m1_f16_ = nullptr;
    float* d_dspark_conf_ = nullptr;
    int32_t* d_dspark_tok_ = nullptr;
    int32_t* h_dspark_tok_pin_ = nullptr;
    float*   h_dspark_conf_pin_ = nullptr;

    int32_t* d_tok_gpu0_ = nullptr;
    float*   d_head_logits_last_ = nullptr;
    int head_logits_cap_ = 0;

    void*  h_bounce_ = nullptr;
    size_t h_bounce_bytes_ = 0;
    std::vector<uint8_t> eg_codes_host_[2];
    std::vector<uint8_t> eg_scales_host_[2];
    std::vector<int64_t> eg_row_ids_host_;
    std::vector<int64_t> eg_flat_ids_[2];
    std::vector<int32_t> token_history_;
    half*  h_l1_f16_ = nullptr;
    float* h_l1_pre_ = nullptr;
    size_t h_l1_cap_ = 0;

    // TP=4 helpers (implemented in dsv41_engine_tp4.cu)
    void init_tp4();
    void release_tp4();
    void start_tp4_pool();
    void stop_tp4_pool();
    void run_tp4_parallel(const std::function<void(int rank)>& fn);
    void run_layer_range_tp4(int l_begin, int l_end_excl, int T, int pos0, bool capture_dspark_taps, bool need_cand_out = true);
    void forward_trunk_tp4(const int32_t* tokens, int T, bool need_all_logits,
                           std::vector<float>* host_logits, int max_layer_excl, bool capture_dspark_taps);
    void prefill_causal_cone_tp4(const int32_t* tokens, int N, std::vector<float>& last_logits);
    void warm_cache_from_prefill_tp4(bool fresh_prompt);
    void ensure_ephemeral_tp4(bool enable);
    void compute_head_logits_tp4(int T_rows, bool need_all_logits, std::vector<float>& host_logits);
    void compute_head_argmax_tp4(int T_rows, bool need_all, std::vector<int32_t>& out_gids);
    // Exact sharded GPU threshold-filtered top-K sampler (returns false if any row exceeds per-rank candidate cap -> caller falls back to full logits).
    bool compute_head_sample_tp4(int T_rows, int max_chk, float temperature, float top_p, int top_k,
                                 uint64_t& rng_state, const int32_t* drafts, int K,
                                 std::vector<int32_t>& out_toks);
    void compute_head_sample_ragged_tp4(
        int M_rows, int B,
        const int32_t* slot_off, const int32_t* slot_len,
        const float* slot_temp, const float* slot_top_p, const int* slot_top_k,
        const float* slot_min_p,
        uint64_t* const* slot_rng, const int32_t* const* slot_drafts,
        std::vector<int32_t>& out_toks,
        const int32_t* slot_sup_tok = nullptr, const float* slot_sup_bias = nullptr,
        const uint32_t* const* slot_grammar_mask = nullptr, const int* slot_forced_cnt = nullptr,
        const int* slot_grammar_stride = nullptr);
    void dspark_seed_ragged_tp4(const int32_t keep_n[kDsv41RaggedMaxSlots], int M, int B, const int* slots, const int* pos0_arr);
    void dspark_seed_tp4(int p0, int n_rows, int tap_row_offset);
    void dspark_draft_tp4(int32_t prev_tok, int p0, std::vector<int32_t>& out_tokens, std::vector<float>& out_confs);
    void save_spec_checkpoint_tp4(int n_tokens);
    void rollback_spec_checkpoint_tp4(int keep_pos);
    void sync_dev_moe_tables_tp4();
    void pull_dev_moe_hits_tp4();
    void invalidate_tp4_graphs();
    void flush_engram_prefetch();
    void prefetch_engram_reset(int pos0);
    void prefetch_engram_append(int32_t tok);
    int try_restore_prefix_tp4(const int32_t* tokens, int N, std::vector<float>* out_exact_logits, int max_hit_pos = -1);
    bool save_prefix_snapshot_tp4(bool include_mid_ckpts, const std::vector<float>* exact_logits, bool pinned = false);
    void capture_mid_ckpt_tp4(int pos);
    void capture_mid_ckpt_slot_tp4(int slot, int pos);

    Dsv41Tp4Comm tp4_comm_;
    int tp4_prefill_w_[4] = {25, 25, 25, 25};
    Dsv41KvState tp_kv_[4];
    struct ImgOverrideSpan {
        int start = 0;
        int len = 0;
        uint64_t hash_lo = 0;
        uint64_t hash_hi = 0;
        bool operator==(const ImgOverrideSpan& o) const {
            return start == o.start && len == o.len && hash_lo == o.hash_lo && hash_hi == o.hash_hi;
        }
    };
    struct PrefixRingCkpt {
        int pos = 0;
        std::vector<float> rings21;
        size_t bytes() const { return rings21.size() * sizeof(float); }
    };
    struct BatchSlotState {
        Dsv41KvState tp_kv[4];
        float** d_ring_ptrs[4] = {};
        float** d_bak_ptrs[4] = {};
        int pos = 0;
        int dspark_pos = 0;
        std::vector<int32_t> token_history;
        std::vector<float> live_last_logits;
        int live_last_logits_pos = -1;
        int live_first_img_pos = -1;
        std::vector<ImgOverrideSpan> live_img_spans;
        std::vector<PrefixRingCkpt> active_mid_ckpts;
        std::vector<int32_t> comp_pages[Dsv41KvState::kNumKvSrc];
    };
    int max_batch_slots_ = 1;
    int active_slot_ = 0;
    std::vector<BatchSlotState> batch_slots_;
    bool paged_kv_enabled_ = false;
    int paged_kv_num_pages_ = 0;
    Dsv41PagedKvPool tp_kv_pool_[4];
    Dsv41RadixPageManager kv_page_mgr_;
    std::vector<int32_t> slot_comp_pages_[Dsv41KvState::kNumKvSrc];

    std::vector<int32_t>& slot_pages_ref(int slot, int ks) {
        return (slot == active_slot_) ? slot_comp_pages_[ks] : batch_slots_[slot].comp_pages[ks];
    }
    const std::vector<int32_t>& slot_pages_cref(int slot, int ks) const {
        return (slot == active_slot_) ? slot_comp_pages_[ks] : batch_slots_[slot].comp_pages[ks];
    }
    void sync_slot_page_table_tp4(int slot, int ks);
    void prepare_slot_pages_for_write_tp4(int slot, int ks, int old_clen, int new_clen);
    void clear_slot_pages_tp4(int slot);
    void publish_slot_radix_tp4(int slot, bool pin_root);
    bool fork_slot_cow_tp4(int src_slot, int dst_slot);
    __nv_bfloat16* h_embed_stage_ = nullptr;
    uint8_t* h_is_vis_stage_ = nullptr;
    float*   h_row_alphas_stage_ = nullptr;
    Dsv41SidecarSlot core_sidecar_;
    Dsv41SidecarSlot unbound_sidecar_;
    std::string vision_overlay_path_;
    uint64_t sidecar_epoch_ = 0;
    float    slot_unbound_alpha_[kMaxBatchSlots] = {};
    uint8_t  slot_has_vision_[kMaxBatchSlots] = {};
    uint64_t slot_mode_salt_[kMaxBatchSlots] = {};
    uint64_t live_slot_kv_salt_[kMaxBatchSlots] = {};
    static uint64_t compute_mode_salt(uint64_t epoch, float unbound_alpha);
    int32_t* h_argmax_pin_ = nullptr;
    float** d_ring_ptrs_[4] = {};
    float** d_bak_ptrs_[4] = {};

    static constexpr int kMaxEgPrefetch = 32;
    Dsv41RaggedMeta* h_ragged_meta_pin_[4] = {};
    int32_t*         h_ragged_keep_pin_ = nullptr;
    half*            h_x_cpu_f16_ = nullptr;  // pinned [32, H] D2H MoE input for CPU cold pool
    float*           h_y_cpu_f32_ = nullptr;  // pinned [32, H] CPU cold-expert partial sum
    half*            h_x_pf_f16_ = nullptr;   // lazily allocated pinned [h_pf_cpu_cap_t_, H] for NEF-06 hybrid prefill
    float*           h_y_pf_f32_ = nullptr;   // lazily allocated pinned [h_pf_cpu_cap_t_, H] for NEF-06 hybrid prefill
    int              h_pf_cpu_cap_t_ = 0;
    cudaEvent_t      ev_pf_x_ready_ = nullptr;
    cudaEvent_t      ev_pf_x_done_  = nullptr;
    Dsv41CpuExl3Pool cpu_exl3_pool_;
    double           tp4_pcie_mib_per_ms_[4] = {19.0, 19.0, 19.0, 19.0};
    uint8_t* h_eg_codes_pin_[2] = {};
    uint8_t* h_eg_scales_pin_[2] = {};
    int eg_pf_pos_ = -1;
    std::vector<int32_t> eg_pf_toks_;
    std::shared_ptr<Dsv41EngramBatch> eg_pf_batches_[2][kMaxEgPrefetch];

    struct Tp4GraphSlot {
        cudaGraphExec_t exec = nullptr;
        uint8_t state = 0; // 0 = cold (run eager), 1 = warmed (capture), 2 = ready, 3 = disabled (fallback)
    };
    static constexpr int kGraphMaxL = 48;
    static constexpr int kGraphMaxT = 8;
    static constexpr int kGraphBuckets = 12; // {1,2,3,4,5,6,7,8,12,16,24,32}
    struct Tp4RankGraphs {
        Tp4GraphSlot attn_pre[kGraphMaxL][kGraphBuckets][2];
        Tp4GraphSlot attn_post[kGraphMaxL][kGraphBuckets];
        Tp4GraphSlot moe_pre[kGraphMaxL][kGraphBuckets];
        Tp4GraphSlot moe_buckets[kGraphMaxL][kGraphBuckets][2]; // [0]=raw MoE, [1]=MoE + core sidecar baked in
        Tp4GraphSlot ds_pre[4];
        Tp4GraphSlot ds_post[4];
        Tp4GraphSlot ds_head;
    };
    std::unique_ptr<Tp4RankGraphs> tp_graphs_[4];
    std::thread tp_threads_[4];
    std::mutex tp_mu_;
    std::condition_variable tp_cv_;
    std::condition_variable tp_done_cv_;
    std::atomic<uint64_t> tp_epoch_{0};
    std::atomic<int> tp_rem_{0};
    std::atomic<int> tp_sleepers_{0};
    std::atomic<bool> tp_main_sleeping_{false};
    bool tp_stop_ = false;
    const std::function<void(int)>* tp_fn_ = nullptr;
    std::mutex tp_err_mu_;
    std::exception_ptr tp_err_;

    std::vector<int> last_topk_cnt_per_gpu_;
    bool last_have_cand_ = false;

    struct HostPrefixSnapshot {
        std::vector<int32_t> tokens;
        int pos = 0;
        uint64_t mode_salt = 0;
        int dspark_pos = 0;
        bool has_full_rings = false;
        bool pinned = false;
        int clen[Dsv41KvState::kNumKvSrc] = {};
        int causal_offset[Dsv41KvState::kNumKvSrc] = {};
        bool has_half[Dsv41KvState::kNumKvSrc] = {};
        std::vector<uint8_t> ckv_codes[Dsv41KvState::kNumKvSrc];
        std::vector<uint8_t> ckv_scales[Dsv41KvState::kNumKvSrc];
        std::vector<uint8_t> ik_codes[Dsv41KvState::kNumKvSrc];
        std::vector<uint8_t> ik_scales[Dsv41KvState::kNumKvSrc];
        std::vector<float> half_kvc[Dsv41KvState::kNumKvSrc];
        std::vector<float> half_sc[Dsv41KvState::kNumKvSrc];
        std::vector<float> full_rings;
        std::vector<float> dspark_rings;
        std::vector<float> last_logits;
        std::vector<PrefixRingCkpt> mid_ckpts;
        std::vector<ImgOverrideSpan> img_spans;
        uint64_t last_use = 0;
        size_t total_bytes() const {
            size_t b = tokens.size() * sizeof(int32_t)
                     + img_spans.size() * sizeof(ImgOverrideSpan)
                     + (full_rings.size() + dspark_rings.size() + last_logits.size()) * sizeof(float);
            for (int s = 0; s < Dsv41KvState::kNumKvSrc; ++s) {
                b += ckv_codes[s].size() + ckv_scales[s].size() + ik_codes[s].size() + ik_scales[s].size()
                   + (half_kvc[s].size() + half_sc[s].size()) * sizeof(float);
            }
            for (const auto& ck : mid_ckpts) b += ck.bytes();
            return b;
        }
    };
    std::vector<HostPrefixSnapshot> prefix_cache_;
    std::vector<PrefixRingCkpt> active_mid_ckpts_;
    std::vector<float> live_last_logits_;
    int live_last_logits_pos_ = -1;
    int live_first_img_pos_ = -1;
    std::vector<ImgOverrideSpan> live_img_spans_;
    std::vector<ImgOverrideSpan> pending_img_spans_;
    uint64_t prefix_clock_ = 0;
    size_t prefix_cache_bytes_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<__nv_bfloat16> embed_override_buf_;
    std::unordered_map<int, const __nv_bfloat16*> embed_override_map_;
};

} // namespace dsv41
} // namespace hf
