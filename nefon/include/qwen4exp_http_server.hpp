#pragma once

#include "chat_encoder.hpp"
#include "http_server.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_engine.hpp"
#include "tokenizer.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hf {
namespace qwen4exp {

struct Qwen4ExpGenParams {
    int max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int top_k = 40;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int think_budget = -1;
    bool start_in_think = false;
    std::vector<std::string> stop_sequences;
};

struct Qwen4ExpGenResult {
    std::vector<int64_t> gen_ids;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_accepted = 0;
    uint64_t m1_steps = 0;
    bool aborted = false;
    bool think_forced = false;
};

// Standalone OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/1.1 + SSE server
// backed by Qwen4ExpEngine (3-tier VRAM / Host-RAM / NVMe MoE offloading).
class Qwen4ExpHttpServer {
public:
    Qwen4ExpHttpServer(Qwen4ExpEngine& engine,
                       const Qwen4Tokenizer& tokenizer,
                       const ServerConfig& cfg,
                       Qwen4ExpDraftModel* draft_model = nullptr,
                       int draft_k = 5,
                       std::string session_file = {},
                       std::string mmproj_path = {});
    ~Qwen4ExpHttpServer();

    void run();
    void stop();

private:
    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        const Qwen4ExpGenParams& params,
        const std::vector<int64_t>& gen_ids,
        uint64_t& rng_state) const;

    // Runs prefill (reusing exact history prefix if prompt extends current engine sequence)
    // and token-by-token decode under gen_mtx_. `on_token(tok_id)` returns false to abort.
    Qwen4ExpGenResult run_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const Qwen4ExpGenParams& params,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check = nullptr,
        const std::vector<float>* visual_rows = nullptr);

    bool extract_visual_embeddings(const nlohmann::json& messages,
                                   nlohmann::json& out_messages,
                                   std::vector<float>& out_rows) const;

    int effective_max_ctx() const;

    Qwen4ExpEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    Qwen4ExpDraftModel* draft_ = nullptr;
    int draft_k_ = 5;
    std::string session_file_;
    std::unique_ptr<VisionTower> vision_;
    std::mutex gen_mtx_;

    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> cancelled_{0};
    std::atomic<uint64_t> zero_output_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_reasoning_tokens_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_m1_steps_{0};
    std::atomic<uint64_t> total_think_forced_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_requested_{false};
    LiveTelemetry telemetry_;
    mutable std::mutex moe_health_mtx_;
    MoeCacheHealthInfo last_moe_health_{};
    void* svr_ptr_ = nullptr;

    // Continuous batching scheduler (active when engine_.max_batch_slots() > 1)
    struct BatchJob {
        uint64_t rid = 0;
        std::vector<int64_t> prompt_ids;
        Qwen4ExpGenParams params;
        uint64_t rng = 0;
        bool is_anthropic = false;
        bool is_stream = false;

        std::mutex mtx;
        std::condition_variable cv;
        std::deque<int64_t> out_queue;
        bool done = false;
        std::atomic<bool> cancel{false};
        Qwen4ExpGenResult res;

        // Scheduler-private state while resident in a slot
        int slot = -1;
        int64_t next_tok = -1;
        int max_new = 0;
        int emitted = 0;
        int think_cap = -1;
        bool in_think = false;
        int think_tokens = 0;
        std::string raw_text;
        std::chrono::steady_clock::time_point td0;
    };
    void start_batch_scheduler();
    void stop_batch_scheduler();
    void batch_loop();
    Qwen4ExpGenResult run_generation_batched(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const Qwen4ExpGenParams& params,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool is_anthropic,
        bool is_stream,
        const std::function<bool()>& cancel_check);

    std::mutex batch_mtx_;
    std::condition_variable batch_cv_;
    std::condition_variable batch_idle_cv_;
    std::deque<std::shared_ptr<BatchJob>> batch_pending_;
    std::atomic<int> exclusive_waiters_{0};
    bool batch_active_ = false;
    std::atomic<bool> batch_stop_{false};
    std::thread batch_thread_;

    std::vector<int64_t> forced_close_think_;
};

} // namespace qwen4exp
} // namespace hf
