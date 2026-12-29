#pragma once

#include "fixed_frame_controller.hpp"
#include "http_server.hpp"
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include <atomic>
#include <functional>
#include <mutex>

namespace hf {
namespace inkling2 {

struct Inkling2GenParams {
    int max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    int think_budget = -1; // >0 fixed cap, 0 = max_tokens/2, <0 unlimited
    bool start_in_text = false;
    bool start_in_tool = false;
    std::string initial_tool_prefix; // if start_in_tool: partial tool JSON already injected in prompt
    std::vector<std::string> stop_sequences;
    std::vector<int32_t> forced_after_think; // if non-empty, inject after </think> instead of <|content_text|>
};

struct Inkling2GenResult {
    std::vector<int32_t> gen_ids;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int spec_steps = 0;
    int spec_accepted_total = 0;
    int batch_steps = 0;
    bool aborted = false;
};

// OpenAI + Anthropic Messages HTTP/1.1 + SSE server backed by Inkling2Engine.
class Inkling2HttpServer {
public:
    Inkling2HttpServer(Inkling2Engine& engine,
                       const Inkling2Tokenizer& tokenizer,
                       const ServerConfig& cfg,
                       DSparkDrafter* dspark = nullptr,
                       DFlash2Drafter* dflash2 = nullptr,
                       bool is_igpu = false,
                       std::string session_file = {},
                       bool use_photon = false,
                       size_t host_cache_bytes = 0);
    ~Inkling2HttpServer();

    void run();
    void stop();

private:
    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    // Exact rejection-sampling verification for a deterministic draft token at temperature > 0.
    // Returns true if `draft_tok` is accepted; otherwise sets `resample_tok` from the exact
    // residual distribution (norm(max(0, p_target - q_draft)) when q_ids/q_probs are given,
    // or p_target with draft_tok zeroed for deterministic drafters).
    bool verify_draft_token_stochastic(
        const float* logits,
        int vocab_size,
        int32_t draft_tok,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state,
        int32_t& resample_tok,
        const int32_t* q_ids = nullptr,
        const float* q_probs = nullptr,
        int q_count = 0) const;

    // Lossless multi-turn prefix cache helper (must be called under gen_mtx_).
    // Returns number of prefix tokens reused without recomputation.
    size_t prefill_with_prefix_cache(
        const std::vector<int32_t>& prompt_ids,
        const std::string& prompt_text,
        float* logits_out);

    void update_cached_tokens(const std::vector<int32_t>& history);

    // Fixed-Frame [recalled] band & WholeSymbolBloom helpers (delegates to shared FixedFrameSlotController).
    int find_sys_end(const std::vector<int32_t>& prompt_ids) const;
    void pin_fixed_frame_subband1(int slot, const std::string& prompt_text);
    void handle_fixed_frame_post_prefill(
        int slot,
        const std::vector<int32_t>& prompt_ids,
        const std::string& prompt_text,
        size_t hit_lcp,
        bool is_cold_or_restored);

    // Unified speculative + thinking-budget generation loop (acquires gen_mtx_).
    // `on_token(tok_id)` returns false to abort generation immediately on client disconnect.
    Inkling2GenResult run_generation_loop(
        uint64_t rid,
        const std::vector<int32_t>& prompt_ids,
        const std::string& prompt_text,
        const Inkling2GenParams& params,
        uint64_t& rng,
        const std::function<bool(int32_t)>& on_token,
        bool is_anthropic = false,
        bool is_stream = false);

    int resolve_think_budget(int req_budget, const std::string& effort, int max_tokens, bool disable_thinking) const;

    Inkling2Engine& engine_;
    const Inkling2Tokenizer& tok_;
    ServerConfig cfg_;
    DSparkDrafter* dspark_ = nullptr;
    DFlash2Drafter* dflash2_ = nullptr;
    bool is_igpu_ = false;
    bool use_photon_ = false;
    std::string session_file_;
    std::mutex gen_mtx_;
    std::vector<int32_t> cached_tokens_;
    int cached_kv_len_ = 0;
    bool cached_has_photon_ = false;
    std::vector<int32_t> snap_tokens_[Inkling2Engine::NUM_PREFIX_SNAPS];
    int snap_kv_len_[Inkling2Engine::NUM_PREFIX_SNAPS] = {};
    bool snap_has_photon_[Inkling2Engine::NUM_PREFIX_SNAPS] = {};
    struct HostPrefixCache;
    std::unique_ptr<HostPrefixCache> host_cache_;
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_gen_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_errors_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<int64_t> last_activity_s_{0};
    std::atomic<bool> session_dirty_{false};
    LiveTelemetry telemetry_;
    void* svr_ptr_ = nullptr;

    // Cached special token IDs for streaming & thinking-budget enforcement
    int32_t tok_think_ = -1;
    int32_t tok_text_  = -1;
    int32_t tok_tool_  = -1;
    int32_t tok_end_msg_ = -1;
    int32_t tok_model_ = -1;
    int32_t tok_user_  = -1;
    std::vector<int32_t> forced_close_think_;
    hf::fixed_frame::FixedFrameSlotController ff_ctrl_;
    std::vector<hf::WholeSymbolBloom> slot_bloom_;
    std::atomic<uint64_t> bloom_hits_{0};
    std::atomic<uint64_t> bloom_fp_{0};
    struct BatchScheduler;
    std::unique_ptr<BatchScheduler> scheduler_;
    struct DiskWriter;
    std::unique_ptr<DiskWriter> disk_writer_;
    std::atomic<int> exclusive_waiters_{0};
};

} // namespace inkling2
} // namespace hf
