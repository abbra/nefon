#pragma once

#include <atomic>
#include <mutex>
#include <string>

#include "engine.hpp"
#include "tokenizer.hpp"
#include "chat_encoder.hpp"

namespace hf {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8902;
    std::string model_id = "qwen4-35b-a3b-heretic-exl3-4bpw";
    int default_max_tokens = 4096;
    int cap_max_tokens = 32768;
    int max_context_override = 0; // 0 = use engine_.total_context_capacity()
    // Cap on <think> tokens per request, so a turn still ends in an answer or tool call:
    // >0 fixed budget, 0 = half of the request's max_tokens, <0 off (the default: forcing
    // </think> changes what the model writes, so an operator has to ask for it).
    int think_budget = -1;
};

// 100% Standalone C++20 OpenAI-Compatible HTTP/1.1 + SSE Server (zero Python at runtime).
// Exposes:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls, timings)
class OpenAiHttpServer {
public:
    OpenAiHttpServer(HyperFoldEngine& engine,
                     const Qwen4Tokenizer& tokenizer,
                     const ServerConfig& cfg);

    // Blocking listen loop (handles SIGINT/SIGTERM cleanly).
    void run();
    void stop();

private:
    int64_t sample_token_from_logits(
        const std::vector<float>& logits,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    HyperFoldEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    std::mutex gen_mtx_;
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<bool> busy_{false};
    void* svr_ptr_ = nullptr;
};

} // namespace hf
