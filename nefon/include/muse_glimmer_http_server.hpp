#pragma once

#include "http_server.hpp"
#include "http_common.hpp"
#include "muse_glimmer_chat.hpp"
#include "muse_draft_tree.hpp"
#include "muse_glimmer_dflash2.cuh"
#include "muse_glimmer_eagle3.cuh"
#include "muse_glimmer_engine.hpp"
#include "muse_glimmer_mtp1.cuh"
#include "muse_glimmer_vision.hpp"
#include "ngram_draft_matcher.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace httplib {
class Server;
}

namespace hf {
namespace muse_glimmer {

struct TokenLogprobEntry {
    int64_t token_id = 0;
    float logprob = 0.0f;
    std::vector<std::pair<int64_t, float>> top;
};

struct MuseGlimmerGenParams {
    int max_tokens = 4096;
    int think_budget = 0;
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 64;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    bool return_logprobs = false;
    int top_logprobs = 0;
    std::string response_format_type;
    std::string response_format_schema;
    std::vector<std::string> stop_sequences;
};

struct MuseGlimmerGenResult {
    std::vector<int64_t> gen_ids;
    std::vector<TokenLogprobEntry> token_logprobs;
    std::string finish_reason = "length";
    std::string matched_stop_sequence;
    size_t prefix_hit = 0;
    std::string prefix_miss_reason = "hit";
    std::string spill_status = "within_capacity";
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t spec_steps = 0;
    uint64_t spec_accepted = 0;
    uint64_t m1_steps = 0;
    bool aborted = false;
};

// OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/1.1 + SSE server
// backed by MuseGlimmerEngine.
class MuseGlimmerHttpServer {
public:
    MuseGlimmerHttpServer(MuseGlimmerEngine& engine,
                          const MuseGlimmerTokenizer& tokenizer,
                          const ServerConfig& cfg,
                          MuseGlimmerDFlash2* dflash = nullptr,
                          MuseGlimmerMtp1* mtp1 = nullptr,
                          MuseGlimmerVisionTower* vision = nullptr,
                          MuseGlimmerEagle3* eagle3 = nullptr);
    ~MuseGlimmerHttpServer();

    void run();
    void stop();

private:
    int32_t sample_logits(
        const float* logits,
        int vocab_size,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state,
        float min_p = 0.0f,
        float repeat_penalty = 1.0f,
        float presence_penalty = 0.0f,
        float frequency_penalty = 0.0f,
        const std::vector<int64_t>* recent_tokens = nullptr,
        TokenLogprobEntry* logprob_out = nullptr,
        int top_logprobs = 0) const;

    void prepare_multimodal_prompt(
        const nlohmann::json& messages,
        std::vector<int64_t>& prompt_ids,
        std::vector<VisualEmbedSpan>& out_spans);

    MuseGlimmerGenResult run_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const MuseGlimmerGenParams& params,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        bool allow_batch = true,
        const std::function<bool()>& should_abort = {},
        const std::string& session_id = "default",
        const std::vector<VisualEmbedSpan>& visual_spans = {});

    struct BatchRequest;
    MuseGlimmerGenResult run_batched_generation(
        uint64_t rid,
        const std::vector<int64_t>& prompt_ids,
        const MuseGlimmerGenParams& params,
        uint64_t& rng_state,
        const std::function<bool(int64_t)>& on_token,
        const std::function<bool()>& should_abort = {},
        const std::string& session_id = "default",
        const std::vector<VisualEmbedSpan>& visual_spans = {});
    void batch_loop();

    MuseGlimmerEngine& engine_;
    const MuseGlimmerTokenizer& tok_;
    ServerConfig cfg_;
    MuseGlimmerDFlash2* dflash_ = nullptr;
    MuseGlimmerEagle3* eagle3_ = nullptr;
    MuseGlimmerMtp1* mtp1_ = nullptr;
    MuseGlimmerVisionTower* vision_ = nullptr;
    struct VisionCacheEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        VisualKind kind = VisualKind::Image;
        int num_groups = 1;
        int tokens_per_group = 0;
        std::vector<std::string> timestamps;
        std::shared_ptr<const std::vector<float>> embeds;
        uint64_t last_use = 0;
    };
    std::mutex vision_cache_mtx_;
    std::mutex vision_encode_mtx_;
    std::vector<VisionCacheEntry> vision_cache_;
    uint64_t vision_cache_seq_ = 0;
    std::atomic<int> vision_inflight_{0};
    std::atomic<int64_t> vision_start_ns_{0};
    std::unique_ptr<httplib::Server> svr_;
    std::mutex gen_mtx_;
    std::mutex batch_mtx_;
    std::condition_variable batch_cv_;
    std::deque<BatchRequest*> batch_queue_;
    bool batch_stop_ = false;
    std::thread batch_thread_;
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> error_count_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_prefix_hit_tokens_{0};
    std::atomic<uint64_t> total_gen_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> total_tool_calls_{0};
    std::atomic<uint64_t> total_bloom_probes_{0};
    std::atomic<uint64_t> total_bloom_hits_{0};
    std::atomic<uint64_t> total_bloom_fp_filtered_{0};
    std::atomic<uint64_t> total_bloom_escalations_{0};
    std::atomic<uint64_t> queue_depth_{0};
    std::atomic<int64_t> last_activity_s_{0};
    std::atomic<bool> session_switched_{false};
    std::atomic<bool> no_cache_req_{false};
    std::string last_session_id_;
    std::string last_prefix_diff_snippet_;
    http_common::LogRingBuffer log_ring_{128};
    std::chrono::steady_clock::time_point start_time_ = std::chrono::steady_clock::now();

    struct RecentRecord {
        uint64_t id = 0;
        double uptime_s = 0.0;
        std::string api = "oai";
        std::string session_id = "default";
        size_t in_tokens = 0;
        size_t prefix_hit = 0;
        std::string prefix_miss_reason;
        size_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_tps = 0.0;
        std::string finish_reason;
    };
    struct SessionStats {
        std::string session_id = "default";
        uint64_t requests = 0;
        uint64_t prompt_tokens = 0;
        uint64_t prefix_hit_tokens = 0;
        uint64_t output_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        uint64_t spec_steps = 0;
        uint64_t spec_accepted = 0;
        double last_uptime_s = 0.0;
        std::deque<double> decode_tps_samples;
        std::deque<double> prefill_tps_samples;
        std::deque<double> prefill_ms_samples;
    };
    struct LifetimeBucket {
        uint64_t minute = 0;
        uint64_t reqs = 0;
        uint64_t in_tokens = 0;
        uint64_t prefix_hit = 0;
        uint64_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
    };
    struct ActiveTelemetry {
        bool busy = false;
        int phase = 0; // 0=idle, 1=prefill, 2=decode
        uint64_t req_id = 0;
        size_t prompt_tokens = 0;
        size_t prefix_hit = 0;
        size_t output_tokens = 0;
        std::chrono::steady_clock::time_point start{};
        std::string session_id = "default";
    };
    std::mutex stats_mtx_;
    std::deque<RecentRecord> recent_records_;
    std::unordered_map<std::string, SessionStats> session_stats_;
    std::string active_session_id_ = "default";
    std::string last_prefix_miss_reason_ = "cold_empty";
    std::deque<LifetimeBucket> history_buckets_;
    hf::ContextScaleStats scale_stats_;
    ActiveTelemetry active_snap_{};
    std::atomic<bool> active_busy_{false};
    std::atomic<uint64_t> active_req_id_{0};
    std::atomic<int> active_phase_{0}; // 0=idle, 1=prefill, 2=decode
    std::atomic<size_t> active_prompt_tokens_{0};
    std::atomic<size_t> active_prefix_hit_{0};
    std::atomic<size_t> active_output_tokens_{0};
    std::atomic<int> active_seq_len_{-1};
    std::atomic<int> active_kv_used_tokens_{0};
    std::chrono::steady_clock::time_point active_start_{};
    hf::NgramDraftMatcher solo_ngram_;
    MuseDraftPlanner solo_planner_;
    std::shared_ptr<const CorpusDraftIndex> draft_corpus_;
};

} // namespace muse_glimmer
} // namespace hf
