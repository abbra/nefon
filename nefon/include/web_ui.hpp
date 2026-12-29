#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <json.hpp>

namespace hf {

// Exact quantile helper on a copy of a bounded sample sequence (q in [0.0, 1.0]).
inline double compute_quantile(const std::deque<double>& samples, double q) {
    if (samples.empty()) return 0.0;
    std::vector<double> v(samples.begin(), samples.end());
    std::sort(v.begin(), v.end());
    if (v.size() == 1) return v[0];
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

inline double round1(double x) noexcept { return std::round(x * 10.0) / 10.0; }

// Per-context-bucket & global scalability statistics (medians p50, p10, p90, averages)
// across log-scale prompt-length buckets from 0 to 1M+ tokens.
// Bounded memory: keeps at most kMaxBucketSamples per bucket and kMaxGlobalSamples overall.
class ContextScaleStats {
public:
    static constexpr size_t kNumBuckets = 10;
    static constexpr size_t kMaxBucketSamples = 2048;
    static constexpr size_t kMaxGlobalSamples = 4096;

    struct BucketSpec {
        const char* label;
        size_t min_tokens;
        size_t max_tokens; // 0 = unbounded upper
    };

    static constexpr std::array<BucketSpec, kNumBuckets> kSpecs = {{
        {"0-4K",      0,       4096},
        {"4K-8K",     4096,    8192},
        {"8K-16K",    8192,    16384},
        {"16K-32K",   16384,   32768},
        {"32K-64K",   32768,   65536},
        {"64K-128K",  65536,   131072},
        {"128K-256K", 131072,  262144},
        {"256K-512K", 262144,  524288},
        {"512K-1M",   524288,  1048576},
        {"1M+",       1048576, 0}
    }};

    static size_t bucket_index(size_t in_tokens) noexcept {
        for (size_t i = 0; i + 1 < kNumBuckets; ++i) {
            if (in_tokens < kSpecs[i].max_tokens) return i;
        }
        return kNumBuckets - 1;
    }

    struct BucketData {
        uint64_t reqs = 0;
        uint64_t in_tokens = 0;
        uint64_t prefix_hit = 0;
        uint64_t new_prefill = 0;
        uint64_t out_tokens = 0;
        double prefill_ms_sum = 0.0;
        double decode_ms_sum = 0.0;
        std::deque<double> decode_tps;
        std::deque<double> prefill_tps;
        std::deque<double> prefill_tps_256plus;
        std::deque<double> prefill_ms;
    };

    void record(size_t in_tokens, size_t prefix_hit, size_t out_tokens,
                double prefill_ms, double decode_ms) {
        const size_t new_pre = (in_tokens > prefix_hit) ? (in_tokens - prefix_hit) : 0;
        const double pre_tps = (prefill_ms > 0.1 && new_pre > 0)
            ? (static_cast<double>(new_pre) * 1000.0 / prefill_ms) : 0.0;
        const double dec_tps = (decode_ms > 0.1 && out_tokens > 0)
            ? (static_cast<double>(out_tokens) * 1000.0 / decode_ms) : 0.0;

        auto push_ring = [](std::deque<double>& q, double v, size_t cap) {
            q.push_back(v);
            while (q.size() > cap) q.pop_front();
        };
        auto accum = [&](BucketData& b, size_t cap) {
            b.reqs += 1;
            b.in_tokens += in_tokens;
            b.prefix_hit += prefix_hit;
            b.new_prefill += new_pre;
            b.out_tokens += out_tokens;
            if (prefill_ms > 0.0) {
                b.prefill_ms_sum += prefill_ms;
                push_ring(b.prefill_ms, prefill_ms, cap);
            }
            if (decode_ms > 0.0) {
                b.decode_ms_sum += decode_ms;
            }
            if (dec_tps > 0.0) push_ring(b.decode_tps, dec_tps, cap);
            if (pre_tps > 0.0) {
                push_ring(b.prefill_tps, pre_tps, cap);
                if (new_pre >= 256) push_ring(b.prefill_tps_256plus, pre_tps, cap);
            }
        };

        accum(global_, kMaxGlobalSamples);
        accum(buckets_[bucket_index(in_tokens)], kMaxBucketSamples);
    }

    nlohmann::json medians_json() const {
        return format_bucket_(global_, nullptr);
    }

    nlohmann::json context_buckets_json() const {
        nlohmann::json arr = nlohmann::json::array();
        for (size_t i = 0; i < kNumBuckets; ++i) {
            if (buckets_[i].reqs == 0) continue;
            arr.push_back(format_bucket_(buckets_[i], &kSpecs[i]));
        }
        return arr;
    }

private:
    static nlohmann::json format_bucket_(const BucketData& b, const BucketSpec* spec) {
        const double hit_pct = (b.in_tokens > 0)
            ? (100.0 * static_cast<double>(b.prefix_hit) / static_cast<double>(b.in_tokens)) : 0.0;
        const double dec_avg = (b.decode_ms_sum > 0.0 && b.out_tokens > 0)
            ? (static_cast<double>(b.out_tokens) * 1000.0 / b.decode_ms_sum) : 0.0;
        const double pre_avg = (b.prefill_ms_sum > 0.0 && b.new_prefill > 0)
            ? (static_cast<double>(b.new_prefill) * 1000.0 / b.prefill_ms_sum) : 0.0;
        nlohmann::json j = {
            {"reqs", b.reqs},
            {"in_tokens", b.in_tokens},
            {"prefix_hit_tokens", b.prefix_hit},
            {"new_prefill_tokens", b.new_prefill},
            {"out_tokens", b.out_tokens},
            {"hit_pct", round1(hit_pct)},
            {"avg_in_tokens", b.reqs > 0 ? (b.in_tokens / b.reqs) : 0},
            {"avg_out_tokens", b.reqs > 0 ? (b.out_tokens / b.reqs) : 0},
            {"decode_tps_p50", round1(compute_quantile(b.decode_tps, 0.50))},
            {"decode_tps_p10", round1(compute_quantile(b.decode_tps, 0.10))},
            {"decode_tps_p90", round1(compute_quantile(b.decode_tps, 0.90))},
            {"decode_tps_avg", round1(dec_avg)},
            {"prefill_tps_p50", round1(compute_quantile(b.prefill_tps, 0.50))},
            {"prefill_tps_p90", round1(compute_quantile(b.prefill_tps, 0.90))},
            {"prefill_tps_avg", round1(pre_avg)},
            {"prefill_tps_256plus_p50", round1(compute_quantile(b.prefill_tps_256plus, 0.50))},
            {"prefill_ms_p50", round1(compute_quantile(b.prefill_ms, 0.50))},
            {"prefill_ms_p90", round1(compute_quantile(b.prefill_ms, 0.90))}
        };
        if (spec != nullptr) {
            j["bucket"] = spec->label;
            j["min_tokens"] = spec->min_tokens;
            j["max_tokens"] = spec->max_tokens;
        }
        return j;
    }

    BucketData global_{};
    std::array<BucketData, kNumBuckets> buckets_{};
};

// Live in-flight request telemetry + recent request history ring buffer shared
// between both Qwen4 (OpenAiHttpServer) and Inkling-2-Mini (Inkling2HttpServer).
class LiveTelemetry {
public:
    static constexpr size_t kMaxHistory = 64;
    static constexpr size_t kMaxBuckets = 120;
    static constexpr size_t kMaxTpotSamples = 4096;

    struct LifetimeBucket {
        uint64_t minute = 0;
        uint64_t reqs = 0;
        uint64_t in_tokens = 0;
        uint64_t prefix_hit = 0;
        uint64_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
    };

    struct RequestRecord {
        uint64_t id = 0;
        int64_t ts_ms = 0;
        std::string api;           // "openai" | "anthropic"
        size_t in_tokens = 0;
        size_t prefix_hit = 0;
        size_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int spec_steps = 0;
        int spec_accepted = 0;
        std::string finish_reason;
        bool stream = true;
    };

    struct ActiveGuard {
        LiveTelemetry& t;
        explicit ActiveGuard(LiveTelemetry& telemetry) : t(telemetry) {}
        ~ActiveGuard() { t.end_request(); }
        ActiveGuard(const ActiveGuard&) = delete;
        ActiveGuard& operator=(const ActiveGuard&) = delete;
    };

    LiveTelemetry() : server_start_ms_(now_ms()) {}

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    double uptime_seconds() const {
        int64_t diff = now_ms() - server_start_ms_;
        return diff > 0 ? (diff / 1000.0) : 0.0;
    }

    void begin_prefill(uint64_t req_id, bool is_anthropic, size_t prompt_tokens) {
        active_req_id_.store(req_id, std::memory_order_relaxed);
        active_api_.store(is_anthropic ? 1 : 0, std::memory_order_relaxed);
        active_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
        active_prefix_hit_.store(0, std::memory_order_relaxed);
        active_output_tokens_.store(0, std::memory_order_relaxed);
        active_reasoning_tokens_.store(0, std::memory_order_relaxed);
        active_start_ms_.store(now_ms(), std::memory_order_relaxed);
        active_first_token_ms_.store(0, std::memory_order_relaxed);
        active_phase_.store(1, std::memory_order_release);
    }

    void set_prefix_hit(size_t prefix_hit) {
        active_prefix_hit_.store(prefix_hit, std::memory_order_relaxed);
    }

    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void mark_prefill_done(size_t prefix_hit, size_t initial_out_tokens = 1) {
        flush_pending_tpot_burst();
        active_prefix_hit_.store(prefix_hit, std::memory_order_relaxed);
        active_output_tokens_.store(initial_out_tokens, std::memory_order_relaxed);
        active_first_token_ms_.store(now_ms(), std::memory_order_relaxed);
        last_tok_ns_.store(now_ns(), std::memory_order_relaxed);
        active_phase_.store(2, std::memory_order_release);
    }

    void record_tpot_ms(double ms, size_t count = 1) {
        if (!(ms > 0.0) || !std::isfinite(ms) || count == 0) return;
        const double per_tok = ms / static_cast<double>(count);
        std::lock_guard<std::mutex> lk(tpot_mtx_);
        push_tpot_locked(per_tok, count);
    }

    void flush_pending_tpot_burst() {
        std::lock_guard<std::mutex> lk(tpot_mtx_);
        flush_burst_locked();
    }

    // Coalesce sub-250us synchronous burst ticks (multiple tokens emitted by one speculative step)
    // into a single amortized step latency so TPOT p50/p99 stays accurate under speculative decode.
    void add_output_tokens(size_t n_tokens, size_t n_reasoning = 0) {
        if (n_tokens > 0) {
            const size_t prev = active_output_tokens_.fetch_add(n_tokens, std::memory_order_relaxed);
            const int64_t now = now_ns();
            const int64_t prev_ns = last_tok_ns_.exchange(now, std::memory_order_relaxed);
            if (prev >= 1 && prev_ns > 0 && now > prev_ns && active_phase_.load(std::memory_order_relaxed) == 2) {
                const double dt_ms = static_cast<double>(now - prev_ns) * 1e-6;
                if (dt_ms < 60000.0) {
                    record_tpot_interval_ms(dt_ms, n_tokens);
                }
            }
        }
        if (n_reasoning > 0) {
            active_reasoning_tokens_.fetch_add(n_reasoning, std::memory_order_relaxed);
        }
    }

    // Deterministic entry point for burst-coalesced inter-token interval accounting (also unit-tested).
    void record_tpot_interval_ms(double dt_ms, size_t n_tokens = 1) {
        if (!(dt_ms > 0.0) || !std::isfinite(dt_ms) || n_tokens == 0) return;
        std::lock_guard<std::mutex> lk(tpot_mtx_);
        if (pending_burst_count_ > 0 && dt_ms < kBurstCoalesceMs) {
            pending_burst_ms_ += dt_ms;
            pending_burst_count_ += n_tokens;
        } else {
            flush_burst_locked();
            pending_burst_ms_ = dt_ms;
            pending_burst_count_ = n_tokens;
        }
    }

    double tpot_percentile_ms(double q) const {
        std::vector<double> tmp;
        {
            std::lock_guard<std::mutex> lk(tpot_mtx_);
            tmp = tpot_samples_;
            if (pending_burst_count_ > 0 && pending_burst_ms_ > 0.0) {
                const double per_tok = pending_burst_ms_ / static_cast<double>(pending_burst_count_);
                const size_t n = std::min<size_t>(pending_burst_count_, 16);
                for (size_t i = 0; i < n; ++i) tmp.push_back(per_tok);
            }
            if (tmp.empty()) return 0.0;
        }
        std::sort(tmp.begin(), tmp.end());
        const double idx = std::max(0.0, std::min(1.0, q)) * static_cast<double>(tmp.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(tmp.size() - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return tmp[lo] * (1.0 - frac) + tmp[hi] * frac;
    }

    double tpot_p50_ms() const { return tpot_percentile_ms(0.50); }
    double tpot_p99_ms() const { return tpot_percentile_ms(0.99); }
    size_t tpot_sample_count() const {
        std::lock_guard<std::mutex> lk(tpot_mtx_);
        return std::min(kMaxTpotSamples, tpot_samples_.size() + std::min<size_t>(pending_burst_count_, 16));
    }

    void end_request() {
        flush_pending_tpot_burst();
        active_phase_.store(0, std::memory_order_release);
    }

    void record_history(RequestRecord rec) {
        if (rec.ts_ms == 0) rec.ts_ms = now_ms();
        const int64_t diff_ms = std::max<int64_t>(0, rec.ts_ms - server_start_ms_);
        const uint64_t min_idx = static_cast<uint64_t>(diff_ms / 60000);
        std::lock_guard<std::mutex> lk(hist_mtx_);
        if (buckets_.empty() || buckets_.back().minute != min_idx) {
            LifetimeBucket b;
            b.minute = min_idx;
            buckets_.push_back(b);
            while (buckets_.size() > kMaxBuckets) {
                buckets_.pop_front();
            }
        }
        auto& cur_b = buckets_.back();
        cur_b.reqs += 1;
        cur_b.in_tokens += rec.in_tokens;
        cur_b.prefix_hit += rec.prefix_hit;
        cur_b.out_tokens += rec.out_tokens;
        cur_b.prefill_ms += rec.prefill_ms;
        cur_b.decode_ms += rec.decode_ms;

        scale_stats_.record(rec.in_tokens, rec.prefix_hit, rec.out_tokens,
                            rec.prefill_ms, rec.decode_ms);

        history_.push_front(std::move(rec));
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
    }

    nlohmann::json active_json() const {
        const int phase = active_phase_.load(std::memory_order_acquire);
        const char* phase_str = (phase == 1) ? "prefill" : ((phase == 2) ? "decode" : "idle");
        const int64_t now = now_ms();
        const int64_t start = active_start_ms_.load(std::memory_order_relaxed);
        const int64_t first = active_first_token_ms_.load(std::memory_order_relaxed);
        const size_t out_toks = active_output_tokens_.load(std::memory_order_relaxed);
        const double elapsed_ms = (phase > 0 && start > 0 && now >= start) ? double(now - start) : 0.0;
        double live_tps = 0.0;
        if (phase == 2 && first > 0 && now > first && out_toks > 1) {
            live_tps = double(out_toks - 1) / (double(now - first) / 1000.0);
        }
        return {
            {"phase", phase_str},
            {"req_id", active_req_id_.load(std::memory_order_relaxed)},
            {"api", active_api_.load(std::memory_order_relaxed) == 1 ? "anthropic" : "openai"},
            {"prompt_tokens", active_prompt_tokens_.load(std::memory_order_relaxed)},
            {"prefix_hit", active_prefix_hit_.load(std::memory_order_relaxed)},
            {"output_tokens", out_toks},
            {"reasoning_tokens", active_reasoning_tokens_.load(std::memory_order_relaxed)},
            {"elapsed_ms", std::round(elapsed_ms)},
            {"prefill_ms", (phase == 2 && first >= start) ? double(first - start) : (phase == 1 ? elapsed_ms : 0.0)},
            {"live_decode_tps", std::round(live_tps * 10.0) / 10.0}
        };
    }

    nlohmann::json recent_json() const {
        nlohmann::json arr = nlohmann::json::array();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        for (const auto& r : history_) {
            const size_t new_prefill = (r.in_tokens > r.prefix_hit) ? (r.in_tokens - r.prefix_hit) : 0;
            const double prefill_tps = (r.prefill_ms > 1.0 && new_prefill > 0)
                ? (double(new_prefill) / (r.prefill_ms / 1000.0)) : 0.0;
            const double decode_tps = (r.decode_ms > 1.0 && r.out_tokens > 1)
                ? (double(r.out_tokens - 1) / (r.decode_ms / 1000.0)) : 0.0;
            const double spec_avg = (r.spec_steps > 0)
                ? (double(r.spec_accepted) / double(r.spec_steps)) : 0.0;
            arr.push_back({
                {"id", r.id},
                {"ts_ms", r.ts_ms},
                {"api", r.api},
                {"in_tokens", r.in_tokens},
                {"prefix_hit", r.prefix_hit},
                {"out_tokens", r.out_tokens},
                {"prefill_ms", std::round(r.prefill_ms * 10.0) / 10.0},
                {"decode_ms", std::round(r.decode_ms * 10.0) / 10.0},
                {"prefill_tps", std::round(prefill_tps * 10.0) / 10.0},
                {"decode_tps", std::round(decode_tps * 10.0) / 10.0},
                {"spec_steps", r.spec_steps},
                {"spec_accepted", r.spec_accepted},
                {"spec_avg", std::round(spec_avg * 100.0) / 100.0},
                {"finish_reason", r.finish_reason},
                {"stream", r.stream}
            });
        }
        return arr;
    }

    nlohmann::json history_buckets_json() const {
        nlohmann::json arr = nlohmann::json::array();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        for (const auto& b : buckets_) {
            const uint64_t new_tok = (b.in_tokens > b.prefix_hit) ? (b.in_tokens - b.prefix_hit) : 0;
            const double pre_tps = (b.prefill_ms > 0.0 && new_tok > 0) ? (double(new_tok) * 1000.0 / b.prefill_ms) : 0.0;
            const double dec_tps = (b.decode_ms > 0.0 && b.out_tokens > 0) ? (double(b.out_tokens) * 1000.0 / b.decode_ms) : 0.0;
            const double hit_pct = (b.in_tokens > 0) ? (100.0 * double(b.prefix_hit) / double(b.in_tokens)) : 0.0;
            arr.push_back({
                {"minute", b.minute},
                {"reqs", b.reqs},
                {"in_tokens", b.in_tokens},
                {"prefix_hit", b.prefix_hit},
                {"out_tokens", b.out_tokens},
                {"prefill_tps", std::round(pre_tps * 10.0) / 10.0},
                {"decode_tps", std::round(dec_tps * 10.0) / 10.0},
                {"hit_pct", std::round(hit_pct * 10.0) / 10.0}
            });
        }
        return arr;
    }

    nlohmann::json medians_json() const {
        std::lock_guard<std::mutex> lk(hist_mtx_);
        return scale_stats_.medians_json();
    }

    nlohmann::json context_buckets_json() const {
        std::lock_guard<std::mutex> lk(hist_mtx_);
        return scale_stats_.context_buckets_json();
    }

private:
    int64_t server_start_ms_ = 0;
    std::atomic<int> active_phase_{0}; // 0=idle, 1=prefill, 2=decode
    std::atomic<uint64_t> active_req_id_{0};
    std::atomic<int> active_api_{0};
    std::atomic<size_t> active_prompt_tokens_{0};
    std::atomic<size_t> active_prefix_hit_{0};
    std::atomic<size_t> active_output_tokens_{0};
    std::atomic<size_t> active_reasoning_tokens_{0};
    std::atomic<int64_t> active_start_ms_{0};
    std::atomic<int64_t> active_first_token_ms_{0};
    std::atomic<int64_t> last_tok_ns_{0};

    static constexpr double kBurstCoalesceMs = 0.25;
    mutable std::mutex tpot_mtx_;
    std::vector<double> tpot_samples_;
    size_t tpot_cursor_ = 0;
    double pending_burst_ms_ = 0.0;
    size_t pending_burst_count_ = 0;

    void push_tpot_locked(double per_tok, size_t count) {
        const size_t n = std::min<size_t>(count, 16);
        for (size_t i = 0; i < n; ++i) {
            if (tpot_samples_.size() < kMaxTpotSamples) {
                tpot_samples_.push_back(per_tok);
            } else {
                tpot_samples_[tpot_cursor_] = per_tok;
                tpot_cursor_ = (tpot_cursor_ + 1) % kMaxTpotSamples;
            }
        }
    }

    void flush_burst_locked() {
        if (pending_burst_count_ > 0 && pending_burst_ms_ > 0.0) {
            push_tpot_locked(pending_burst_ms_ / static_cast<double>(pending_burst_count_), pending_burst_count_);
        }
        pending_burst_ms_ = 0.0;
        pending_burst_count_ = 0;
    }

    mutable std::mutex hist_mtx_;
    std::deque<RequestRecord> history_;
    std::deque<LifetimeBucket> buckets_;
    ContextScaleStats scale_stats_;
};

// Self-contained single-page Web UI (zero external dependencies) for realtime
// telemetry and interactive streaming chat across both Qwen4 and Inkling-2-Mini.
inline std::string_view web_ui_html() {
    static constexpr std::string_view kHtml = R"NEFON_WEB_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nefon Studio — Realtime Stats & Chat</title>
<style>
:root{
  --bg:#0b0f17;--panel:#111827;--panel2:#161f30;--border:#243045;
  --text:#e5ecf6;--muted:#8a99b3;--accent:#38bdf8;--accent2:#818cf8;
  --ok:#34d399;--warn:#fbbf24;--err:#f87171;--code-bg:#0a0e16;
  --btn-hover:#1b263b;--user-bg:#16243a;--user-border:#264166;
  --spark-line:#38bdf8;--spark-grid:rgba(56,189,248,0.14);--spark-fill:rgba(56,189,248,0.28);
  --radius:10px;--font:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
}
[data-theme="light"]{
  --bg:#f3f6fb;--panel:#ffffff;--panel2:#eef2f8;--border:#d4dce8;
  --text:#0f172a;--muted:#526077;--accent:#0284c7;--accent2:#4f46e5;
  --ok:#059669;--warn:#d97706;--err:#dc2626;--code-bg:#f8fafc;
  --btn-hover:#e2e8f0;--user-bg:#e0f2fe;--user-border:#7dd3fc;
  --spark-line:#0284c7;--spark-grid:rgba(2,132,199,0.14);--spark-fill:rgba(2,132,199,0.22);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font-family:var(--font);font-size:14px;overflow:hidden}
.app{display:flex;flex-direction:column;height:100vh}
header{
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);flex-shrink:0;flex-wrap:wrap;
}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.logo{
  width:28px;height:28px;border-radius:8px;
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  display:grid;place-items:center;font-weight:800;color:#06101c;font-size:15px;flex-shrink:0;
}
.title{font-weight:700;font-size:15px;white-space:nowrap}
.badges{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.badge{
  font-size:11px;font-family:var(--mono);padding:3px 8px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);white-space:nowrap;
}
.badge.accent{color:var(--accent);border-color:rgba(56,189,248,.35)}
.badge.ok{color:var(--ok);border-color:rgba(52,211,153,.35)}
.badge.warn{color:var(--warn);border-color:rgba(251,191,36,.35)}
.badge.err{color:var(--err);border-color:rgba(248,113,113,.35)}
.phase-pill{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok)}
.dot.prefill{background:var(--warn);animation:pulse 1s infinite}
.dot.vision{background:#a855f7;animation:pulse .9s infinite}
.dot.decode{background:var(--accent);animation:pulse .7s infinite}
.dot.offline{background:var(--err)}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}
.controls{display:flex;align-items:center;gap:6px}
.btn{
  background:var(--panel2);color:var(--text);border:1px solid var(--border);
  border-radius:7px;padding:6px 11px;font-size:12px;cursor:pointer;font-weight:500;
  transition:border-color .15s,background .15s;
}
.btn:hover{border-color:var(--accent);background:var(--btn-hover)}
.btn.active{background:rgba(56,189,248,.16);border-color:var(--accent);color:var(--accent)}
.btn.primary{background:var(--accent);color:#ffffff;border-color:var(--accent);font-weight:600}
.btn.primary:hover{filter:brightness(1.1)}
.btn.danger{background:rgba(248,113,113,.15);border-color:rgba(248,113,113,.45);color:var(--err)}
.btn:disabled{opacity:.45;cursor:not-allowed}

main{display:flex;flex:1;min-height:0;overflow:hidden}
.chat-pane{display:flex;flex-direction:column;flex:1 1 58%;min-width:0;border-right:1px solid var(--border)}
.stats-pane{
  flex:0 0 430px;max-width:46%;display:flex;flex-direction:column;
  overflow-y:auto;padding:14px;gap:12px;background:var(--bg);
}
main.mode-chat .stats-pane{display:none}
main.mode-chat .chat-pane{border-right:none}
main.mode-stats .chat-pane{display:none}
main.mode-stats .stats-pane{flex:1 1 100%;max-width:100%}
@media (max-width:960px){
  main{flex-direction:column}
  .chat-pane{border-right:none;border-bottom:1px solid var(--border)}
  .stats-pane{flex:0 0 42%;max-width:100%}
}

/* Chat */
.settings-bar{
  background:var(--panel);border-bottom:1px solid var(--border);padding:10px 14px;
  display:none;flex-direction:column;gap:8px;
}
.settings-bar.open{display:flex}
.settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.field{display:flex;flex-direction:column;gap:3px}
.field label{font-size:11px;color:var(--muted)}
.field input,.field select,.field textarea{
  background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:6px;padding:6px 8px;font-family:var(--mono);font-size:12px;
}
.field textarea{font-family:var(--font);resize:vertical;min-height:48px}
.messages{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:14px}
.empty-state{
  margin:auto;text-align:center;max-width:440px;color:var(--muted);line-height:1.6;
}
.empty-state h2{color:var(--text);margin:0 0 6px;font-size:18px}
.msg{display:flex;flex-direction:column;gap:5px;max-width:92%}
.msg.user{align-self:flex-end}
.msg.assistant{align-self:flex-start;width:100%;max-width:96%}
.msg-role{font-size:11px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.msg.user .msg-role{text-align:right}
.bubble{
  padding:12px 16px;border-radius:var(--radius);line-height:1.62;word-break:break-word;
  background:var(--panel);border:1px solid var(--border);
}
.bubble p{margin:0 0 10px}
.bubble p:last-child{margin-bottom:0}
.msg.user .bubble{background:var(--user-bg);border-color:var(--user-border)}
.msg-meta{font-size:11px;font-family:var(--mono);color:var(--muted)}
.think-box{
  border:1px solid var(--border);border-radius:8px;background:rgba(129,140,248,.06);
  margin-bottom:8px;overflow:hidden;
}
.think-box summary{
  padding:6px 10px;font-size:12px;color:var(--accent2);cursor:pointer;user-select:none;
  font-weight:500;display:flex;align-items:center;justify-content:space-between;
}
.think-body{
  padding:8px 10px;border-top:1px solid var(--border);font-family:var(--mono);
  font-size:12px;color:var(--muted);white-space:pre-wrap;max-height:260px;overflow-y:auto;
}
.tool-card{
  border:1px solid var(--border);border-radius:8px;background:var(--panel2);
  margin:6px 0;overflow:hidden;font-family:var(--mono);font-size:12px;
}
.tool-card summary{
  padding:6px 10px;cursor:pointer;user-select:none;display:flex;
  align-items:center;justify-content:space-between;gap:8px;color:var(--accent);font-weight:600;
}
.tool-card .tool-status{font-size:11px;font-weight:500;color:var(--muted)}
.tool-card .tool-status.ok{color:var(--ok)}
.tool-card .tool-status.err{color:var(--err)}
.tool-body{
  padding:8px 10px;border-top:1px solid var(--border);color:var(--muted);
  white-space:pre-wrap;max-height:220px;overflow-y:auto;background:var(--code-bg);
}
.bubble pre{
  background:var(--code-bg);border:1px solid var(--border);border-radius:8px;
  padding:10px;overflow-x:auto;position:relative;margin:8px 0;
}
.bubble code{font-family:var(--mono);font-size:12.5px}
.bubble :not(pre)>code{background:var(--code-bg);padding:2px 5px;border-radius:4px;border:1px solid var(--border)}
.bubble h2,.bubble h3,.bubble h4{margin:14px 0 6px;line-height:1.3}
.bubble h2:first-child,.bubble h3:first-child,.bubble h4:first-child{margin-top:0}
.bubble h2{font-size:16px;padding-bottom:4px;border-bottom:1px solid var(--border)}
.bubble h3{font-size:14.5px;color:var(--accent)}
.bubble h4{font-size:13.5px}
.bubble ul,.bubble ol{margin:6px 0 10px;padding-left:22px}
.bubble li{margin:4px 0}
.wx-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(108px,1fr));gap:8px;margin:8px 0 10px}
.wx-card{
  background:var(--panel2);border:1px solid var(--border);border-radius:10px;
  padding:9px 10px;display:flex;flex-direction:column;align-items:center;text-align:center;gap:4px;
}
.wx-day{font-size:11.5px;font-weight:700;color:var(--text)}
.wx-icon{width:34px;height:34px;display:flex;align-items:center;justify-content:center}
.wx-temp{font-family:var(--mono);font-size:13.5px;font-weight:700;color:var(--accent)}
.wx-cond{font-size:11px;color:var(--muted);line-height:1.25}
.wx-extra{font-size:10.5px;font-family:var(--mono);color:var(--muted)}
.spark-wrap{position:relative}
.spark-tip{
  position:absolute;top:4px;left:8px;padding:2px 6px;border-radius:4px;font-size:10.5px;
  font-family:var(--mono);background:var(--panel);border:1px solid var(--border);
  color:var(--text);pointer-events:none;display:none;white-space:nowrap;z-index:2;
}
.pill{
  display:inline-block;padding:1px 6px;border-radius:999px;font-size:10.5px;
  font-family:var(--mono);border:1px solid var(--border);background:var(--panel2);color:var(--muted);
}
.pill.ok{color:var(--ok);border-color:rgba(52,211,153,.35)}
.pill.info{color:var(--accent);border-color:rgba(56,189,248,.35)}
.pill.warn{color:var(--warn);border-color:rgba(251,191,36,.35)}
.pill.err{color:var(--err);border-color:rgba(248,113,113,.35)}
.copy-md-btn{
  margin-left:8px;padding:1px 6px;border-radius:4px;border:1px solid var(--border);
  background:var(--panel2);color:var(--muted);font-size:10.5px;cursor:pointer;
}
.copy-md-btn:hover{color:var(--text);border-color:var(--accent)}
.chart-card{
  background:var(--panel2);border:1px solid var(--border);border-radius:10px;
  padding:10px 12px;margin:8px 0 10px;
}
.chart-title{font-size:12px;font-weight:600;color:var(--text);margin-bottom:6px}
.thread-bar{
  display:flex;align-items:center;gap:6px;padding:6px 14px;background:var(--panel2);
  border-bottom:1px solid var(--border);font-size:12px;
}
.thread-bar select{
  flex:1;max-width:320px;background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:6px;padding:4px 8px;font-size:12px;
}
.jump-btn{
  position:sticky;bottom:10px;align-self:flex-end;margin-right:8px;z-index:5;
  display:none;padding:5px 10px;border-radius:999px;border:1px solid var(--accent);
  background:var(--panel);color:var(--accent);font-size:11.5px;font-weight:600;cursor:pointer;
  box-shadow:0 4px 12px rgba(0,0,0,.35);
}
.tok-kw{color:#c084fc;font-weight:600}
.tok-str{color:#34d399}
.tok-num{color:#fbbf24}
.tok-cmt{color:#64748b;font-style:italic}
.bubble blockquote{margin:6px 0;padding:4px 10px;border-left:3px solid var(--accent);color:var(--muted);background:var(--panel2);border-radius:0 6px 6px 0}
.bubble hr{border:none;border-top:1px solid var(--border);margin:10px 0}
.bubble a{color:var(--accent);text-decoration:underline}
.md-table-wrap{overflow-x:auto;margin:8px 0;border:1px solid var(--border);border-radius:8px}
.bubble table.md-table{width:100%;border-collapse:collapse;font-family:var(--font);font-size:13px}
.bubble table.md-table th,.bubble table.md-table td{
  padding:7px 10px;border-bottom:1px solid var(--border);border-right:1px solid var(--border);
  text-align:left;white-space:normal;vertical-align:top;
}
.bubble table.md-table th:last-child,.bubble table.md-table td:last-child{border-right:none}
.bubble table.md-table tr:last-child td{border-bottom:none}
.bubble table.md-table thead th{background:var(--panel2);color:var(--text);font-weight:600;position:static}
.bubble table.md-table tbody tr:nth-child(even){background:rgba(128,128,128,.04)}
.copy-btn{
  position:absolute;top:6px;right:6px;font-size:11px;padding:2px 7px;
  background:var(--panel2);color:var(--muted);border:1px solid var(--border);border-radius:5px;cursor:pointer;
}
.copy-btn:hover{color:var(--text);border-color:var(--accent)}
.composer{
  padding:12px 14px;background:var(--panel);border-top:1px solid var(--border);
  display:flex;gap:8px;align-items:flex-end;
}
.composer textarea{
  flex:1;background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:8px;padding:10px 12px;font-family:var(--font);font-size:14px;
  resize:none;min-height:44px;max-height:180px;line-height:1.45;outline:none;
}
.composer textarea:focus{border-color:var(--accent)}

/* Stats */
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
  padding:12px;display:flex;flex-direction:column;gap:8px;
}
.card-title{
  font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);
  font-weight:700;display:flex;justify-content:space-between;align-items:center;
}
.kpi-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px}
.kpi-label{font-size:11px;color:var(--muted)}
.kpi-val{font-size:20px;font-weight:700;font-family:var(--mono);margin-top:2px;color:var(--text)}
.kpi-sub{font-size:11px;font-family:var(--mono);color:var(--muted);margin-top:2px}
.bar-row{display:flex;flex-direction:column;gap:4px}
.bar-head{display:flex;justify-content:space-between;font-size:12px;font-family:var(--mono)}
.bar-track{height:8px;border-radius:999px;background:var(--bg);overflow:hidden;border:1px solid var(--border)}
.bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .25s}
.bar-fill.ok{background:linear-gradient(90deg,#10b981,#34d399)}
.bar-fill.warn{background:linear-gradient(90deg,#f59e0b,#fbbf24)}
.active-banner{
  background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.35);
  border-radius:8px;padding:9px 11px;font-family:var(--mono);font-size:12px;
  display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;
}
.active-banner.idle{background:var(--panel2);border-color:var(--border);color:var(--muted)}
canvas.spark{width:100%;height:74px;display:block;background:var(--code-bg);border:1px solid var(--border);border-radius:6px}
main.mode-stats canvas.spark{height:150px}
.tbl-wrap{overflow-x:auto;max-height:240px;overflow-y:auto}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:11.5px}
th,td{padding:5px 6px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--panel)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">N</div>
      <div class="title">Nefon</div>
      <div class="badges">
        <span class="badge accent" id="b-model">connecting...</span>
        <span class="badge" id="b-engine">—</span>
        <span class="badge" id="b-kv">—</span>
        <span class="badge" id="b-drafter">—</span>
        <span class="badge phase-pill" id="b-phase"><span class="dot" id="b-dot"></span><span id="b-phase-txt">IDLE</span></span>
      </div>
    </div>
    <div class="controls">
      <button class="btn active" id="v-split" onclick="setView('split')">Split</button>
      <button class="btn" id="v-chat" onclick="setView('chat')">Chat</button>
      <button class="btn" id="v-stats" onclick="setView('stats')">Stats</button>
      <button class="btn active" id="btn-tools" onclick="toggleTools()" title="Enable/disable built-in chat tools (web_fetch, web_search, calculate, time, server stats)">Tools: ON</button>
      <button class="btn" id="btn-settings" onclick="toggleSettings()">Settings</button>
      <button class="btn" id="btn-theme" onclick="toggleTheme()" title="Toggle light/dark mode">Light</button>
      <button class="btn" id="btn-debug" onclick="exportDebugContext()" title="Download/copy full context, tool calls, and stats for debugging">Debug</button>
      <button class="btn" id="btn-md" onclick="exportMarkdown()" title="Download conversation as Markdown">Export MD</button>
      <button class="btn" onclick="clearChat()" title="Clear chat (Ctrl+L)">Clear</button>
    </div>
  </header>

  <main id="main" class="mode-split">
    <section class="chat-pane" id="chat-pane">
      <div class="settings-bar" id="settings-bar">
        <div class="field">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px">
            <label>System Prompt</label>
            <span style="display:flex;gap:4px">
              <button type="button" class="copy-md-btn" onclick="applyPreset('default')">Default</button>
              <button type="button" class="copy-md-btn" onclick="applyPreset('coding')">Coding</button>
              <button type="button" class="copy-md-btn" onclick="applyPreset('visual')">Rich Visuals</button>
            </span>
          </div>
          <textarea id="sys-prompt" placeholder="Optional system prompt..."></textarea>
        </div>
        <div class="settings-grid">
          <div class="field"><label>Temperature</label><input id="opt-temp" type="number" step="0.05" min="0" max="2" value="0.6"></div>
          <div class="field"><label>Top-P</label><input id="opt-topp" type="number" step="0.05" min="0.05" max="1" value="0.95"></div>
          <div class="field"><label>Max Tokens</label><input id="opt-max" type="number" step="128" min="16" max="32768" value="8192"></div>
          <div class="field">
            <label>Reasoning Effort</label>
            <select id="opt-effort">
              <option value="">Server Default</option>
              <option value="none">none (no thinking)</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </div>
          <div class="field"><label>Think Budget (-1=off)</label><input id="opt-think" type="number" step="128" min="-1" max="16384" value="-1"></div>
          <div class="field"><label>API Key (optional)</label><input id="opt-apikey" type="password" placeholder="Bearer token..."></div>
        </div>
      </div>

      <div class="thread-bar">
        <span style="color:var(--muted);font-weight:600">Session:</span>
        <select id="thread-sel" onchange="switchThread(this.value)"></select>
        <button type="button" class="copy-md-btn" onclick="newThread()">+ New</button>
        <button type="button" class="copy-md-btn" onclick="deleteThread()">Del</button>
        <button type="button" class="copy-md-btn" id="btn-undo-clear" style="display:none" onclick="undoClear()">Undo Clear</button>
      </div>
      <div class="messages" id="messages">
        <div class="empty-state" id="empty-state">
          <h2>Nefon Local Inference</h2>
          <p>Chat directly with the running server while watching live GPU, KV cache, prefix-hit, and speculative decoding telemetry in real time.</p>
        </div>
      </div>
      <button type="button" class="jump-btn" id="jump-latest" onclick="jumpToBottom()">&#8595; Latest</button>

      <div class="composer">
        <input type="file" id="file-input" multiple style="display:none" onchange="handleFiles(this.files)">
        <button class="btn" type="button" onclick="document.getElementById('file-input').click()" title="Attach text/code file">+ Attach</button>
        <textarea id="input" rows="1" placeholder="Send a message or drop a file... (Enter to send, Shift+Enter for newline, Esc to stop)"></textarea>
        <button class="btn primary" id="btn-send" onclick="sendMessage()">Send</button>
        <button class="btn danger" id="btn-stop" style="display:none" onclick="stopGen()">Stop</button>
      </div>
    </section>

    <aside class="stats-pane">
      <div class="active-banner idle" id="active-banner">
        <span id="active-left">Idle — waiting for requests</span>
        <span id="active-right">uptime 0s</span>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;margin:6px 0 4px">
        <span style="font-size:11px;color:var(--muted)" id="scope-label">Rates: Current Session</span>
        <span style="display:flex;gap:4px">
          <button type="button" class="btn" id="sc-session" style="padding:2px 6px;font-size:10px;border-color:var(--accent)" onclick="setStatsScope('session')">Session</button>
          <button type="button" class="btn" id="sc-global" style="padding:2px 6px;font-size:10px" onclick="setStatsScope('global')">Global</button>
        </span>
      </div>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Decode Speed</div>
          <div class="kpi-val" id="k-dec">—</div>
          <div class="kpi-sub" id="k-dec-sub">avg tok/s</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Prefill Speed</div>
          <div class="kpi-val" id="k-pre">—</div>
          <div class="kpi-sub" id="k-pre-sub">avg tok/s</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Prefix Cache Hit</div>
          <div class="kpi-val" id="k-hit">—</div>
          <div class="kpi-sub" id="k-hit-sub">0 / 0 tok</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Speculative Accept</div>
          <div class="kpi-val" id="k-spec">—</div>
          <div class="kpi-sub" id="k-spec-sub">0 steps</div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Resources</span><span id="r-reqs">0 reqs</span></div>
        <div class="bar-row">
          <div class="bar-head"><span>VRAM</span><span id="r-vram">—</span></div>
          <div class="bar-track"><div class="bar-fill" id="bar-vram" style="width:0%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-head"><span>Context</span><span id="r-ctx">—</span></div>
          <div class="bar-track"><div class="bar-fill ok" id="bar-ctx" style="width:0%"></div></div>
        </div>
        <div class="bar-row" id="row-kvpool" style="display:none">
          <div class="bar-head"><span>KV Pool</span><span id="r-kvpool">—</span></div>
          <div class="bar-track"><div class="bar-fill" id="bar-kvpool" style="width:0%"></div></div>
        </div>
        <div class="bar-row" id="row-ring" style="display:none">
          <div class="bar-head"><span>Prefix Ring / L3 Spill</span><span id="r-ring">—</span></div>
          <div class="bar-track"><div class="bar-fill warn" id="bar-ring" style="width:0%"></div></div>
        </div>
        <div class="bar-row" id="row-moe" style="display:none">
          <div class="bar-head"><span>MoE Offload Cache</span><span id="r-moe">—</span></div>
          <div class="bar-track"><div class="bar-fill ok" id="bar-moe" style="width:0%"></div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Current Session</span><span id="cs-id" style="font-family:var(--mono)">default</span></div>
        <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 10px;font-size:12px">
          <div><span style="color:var(--muted)">Processed:</span> <span id="cs-toks" style="font-family:var(--mono)">—</span></div>
          <div><span style="color:var(--muted)">Cache Hit:</span> <span id="cs-hit" style="font-family:var(--mono);color:var(--ok)">—</span></div>
          <div><span style="color:var(--muted)">Requests:</span> <span id="cs-reqs" style="font-family:var(--mono)">—</span></div>
          <div><span style="color:var(--muted)">Throughput:</span> <span id="cs-avg" style="font-family:var(--mono)">—</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Global Lifetime</span><span id="lt-uptime">—</span></div>
        <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 10px;font-size:12px">
          <div><span style="color:var(--muted)">Processed:</span> <span id="lt-toks" style="font-family:var(--mono)">—</span></div>
          <div><span style="color:var(--muted)">Cache Saved:</span> <span id="lt-saved" style="font-family:var(--mono);color:var(--ok)">—</span></div>
          <div><span style="color:var(--muted)">Active GPU:</span> <span id="lt-busy" style="font-family:var(--mono)">—</span></div>
          <div><span style="color:var(--muted)">Throughput:</span> <span id="lt-avg" style="font-family:var(--mono)">—</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Decode Throughput (tok/s)</span>
          <span style="display:flex;gap:4px;align-items:center">
            <button type="button" class="btn" id="hz-live" style="padding:2px 6px;font-size:10px" onclick="setHorizon('live')">Live</button>
            <button type="button" class="btn" id="hz-reqs" style="padding:2px 6px;font-size:10px" onclick="setHorizon('reqs')">Reqs</button>
            <button type="button" class="btn" id="hz-life" style="padding:2px 6px;font-size:10px" onclick="setHorizon('life')">1m</button>
            <span id="spark-max" style="margin-left:4px">—</span>
          </span>
        </div>
        <div class="spark-wrap">
          <canvas class="spark" id="spark-dec"></canvas>
          <div class="spark-tip" id="tip-dec"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Prefill Throughput (tok/s)</span><span id="spark-pre-max">—</span></div>
        <div class="spark-wrap">
          <canvas class="spark" id="spark-pre"></canvas>
          <div class="spark-tip" id="tip-pre"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Context Scalability (p50 Medians)</span><span id="scale-summary">—</span></div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Ctx</th><th>Reqs</th><th>Hit%</th><th>Dec p50 (p10–90)</th><th>Pre p50 (≥256)</th><th>Pre ms</th></tr></thead>
            <tbody id="scale-body"><tr><td colspan="6" style="text-align:center;color:var(--muted)">No context buckets yet</td></tr></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Recent Requests</span>
          <span style="display:flex;gap:6px;align-items:center">
            <button type="button" class="copy-md-btn" onclick="exportStatsCsv()">CSV</button>
            <span id="hist-count">0</span>
          </span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>#</th><th>API</th><th>In (Hit)</th><th>Out</th><th>Prefill</th><th>Dec</th><th>Stop</th></tr></thead>
            <tbody id="hist-body"><tr><td colspan="7" style="text-align:center;color:var(--muted)">No completed requests yet</td></tr></tbody>
          </table>
        </div>
      </div>
    </aside>
  </main>
</div>

<script>
let historyMsgs = [];
let abortCtrl = null;
let modelId = '';
let toolsEnabled = true;
let webFetchEnabled = false;
let webSearchEnabled = false;
let extTools = [];
const extToolNames = new Set();

async function loadExtTools(){
  try{
    const r = await fetch('/api/tools/ext', { cache:'no-store', headers: authHeaders() });
    if(!r.ok) return;
    const d = await r.json();
    if(d && d.ok && Array.isArray(d.tools)){
      extTools = d.tools;
      extToolNames.clear();
      for(const t of extTools){
        if(t && t.function && t.function.name) extToolNames.add(t.function.name);
      }
    }
  } catch{}
}
const decSeries = [];
const preSeries = [];
const sparkState = { dec: { pts: [], meta: [], line: null, fill: null }, pre: { pts: [], meta: [], line: '#34d399', fill: 'rgba(52,211,153,0.24)' } };
let seededHistory = false;
let chartHorizon = 'live';
const MAX_POINTS = 240;

let statsScope = 'session';
function setStatsScope(sc){
  statsScope = sc;
  const sEl = document.getElementById('sc-session');
  const gEl = document.getElementById('sc-global');
  if(sEl) sEl.style.borderColor = (sc === 'session') ? 'var(--accent)' : 'var(--border)';
  if(gEl) gEl.style.borderColor = (sc === 'global') ? 'var(--accent)' : 'var(--border)';
  if(window.__nefonLastStats) pollStats();
}

function setHorizon(hz){
  chartHorizon = hz;
  for(const k of ['live','reqs','life']){
    const el = document.getElementById('hz-' + k);
    if(el) el.style.borderColor = (k === hz) ? 'var(--accent)' : 'var(--border)';
  }
  renderChartsFromStats(window.__nefonLastStats);
}

const BUILTIN_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'web_fetch',
      description: 'Fetch a public http:// or https:// web page and return its readable text content.',
      parameters: {
        type: 'object',
        properties: {
          url: { type: 'string', description: 'The http:// or https:// URL to fetch.' },
          max_chars: { type: 'integer', description: 'Maximum characters to return (500..32000, default 12000).' }
        },
        required: ['url']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search the web using DuckDuckGo and return top result titles, URLs, and snippets.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Search query string.' },
          max_results: { type: 'integer', description: 'Number of results to return (1..10, default 5).' }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_current_time',
      description: 'Return the current local date, time, weekday, and timezone.',
      parameters: { type: 'object', properties: {} }
    }
  },
  {
    type: 'function',
    function: {
      name: 'calculate',
      description: 'Evaluate a mathematical expression (supports +, -, *, /, %, ^, parentheses, and Math functions like sqrt, sin, cos, log, abs, pow, round, PI, E).',
      parameters: {
        type: 'object',
        properties: {
          expression: { type: 'string', description: 'Arithmetic or math expression to evaluate.' }
        },
        required: ['expression']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_server_stats',
      description: 'Inspect live Nefon inference server statistics (model, KV cache, VRAM, context usage, decode/prefill throughput, prefix hit rate).',
      parameters: { type: 'object', properties: {} }
    }
  }
];

function applyToolsState(on){
  toolsEnabled = !!on;
  const btn = document.getElementById('btn-tools');
  if(btn){
    btn.textContent = toolsEnabled ? 'Tools: ON' : 'Tools: OFF';
    btn.classList.toggle('active', toolsEnabled);
  }
  try{ localStorage.setItem('nefon_tools', toolsEnabled ? '1' : '0'); } catch{}
}

function toggleTools(){
  applyToolsState(!toolsEnabled);
}

(function initTools(){
  let saved = null;
  try{ saved = localStorage.getItem('nefon_tools'); } catch{}
  applyToolsState(saved === null ? true : saved === '1');
})();

function safeCalc(expr){
  const s = String(expr || '').trim();
  if(!s || s.length > 256) throw new Error('Expression empty or too long');
  const FUNCS = {
    sqrt:Math.sqrt, abs:Math.abs, sin:Math.sin, cos:Math.cos, tan:Math.tan,
    asin:Math.asin, acos:Math.acos, atan:Math.atan, log:Math.log, log10:Math.log10,
    log2:Math.log2, exp:Math.exp, pow:Math.pow, min:Math.min, max:Math.max,
    floor:Math.floor, ceil:Math.ceil, round:Math.round, cbrt:Math.cbrt, hypot:Math.hypot
  };
  const CONSTS = { PI:Math.PI, E:Math.E };
  let i = 0;
  const skipWs = () => { while(i < s.length && /\s/.test(s[i])) i++; };
  const parseExpr = () => {
    let v = parseTerm();
    while(true){
      skipWs();
      if(s[i] === '+'){ i++; v += parseTerm(); }
      else if(s[i] === '-'){ i++; v -= parseTerm(); }
      else break;
    }
    return v;
  };
  const parseTerm = () => {
    let v = parsePow();
    while(true){
      skipWs();
      if(s[i] === '*' && s[i+1] !== '*'){ i++; v *= parsePow(); }
      else if(s[i] === '/'){ i++; v /= parsePow(); }
      else if(s[i] === '%'){ i++; v %= parsePow(); }
      else break;
    }
    return v;
  };
  const parsePow = () => {
    let v = parseUnary();
    skipWs();
    if(s[i] === '^'){ i++; v = Math.pow(v, parsePow()); }
    else if(s[i] === '*' && s[i+1] === '*'){ i += 2; v = Math.pow(v, parsePow()); }
    return v;
  };
  const parseUnary = () => {
    skipWs();
    if(s[i] === '+'){ i++; return parseUnary(); }
    if(s[i] === '-'){ i++; return -parseUnary(); }
    return parsePrimary();
  };
  const parsePrimary = () => {
    skipWs();
    if(s[i] === '('){
      i++;
      const v = parseExpr();
      skipWs();
      if(s[i] !== ')') throw new Error('Expected closing parenthesis');
      i++;
      return v;
    }
    const numM = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(s.slice(i));
    if(numM){ i += numM[0].length; return Number(numM[0]); }
    const idM = /^[A-Za-z_][A-Za-z0-9_]*/.exec(s.slice(i));
    if(idM){
      const name = idM[0];
      i += name.length;
      if(Object.prototype.hasOwnProperty.call(CONSTS, name)) return CONSTS[name];
      if(Object.prototype.hasOwnProperty.call(FUNCS, name)){
        skipWs();
        if(s[i] !== '(') throw new Error('Expected ( after ' + name);
        i++;
        const args = [];
        skipWs();
        if(s[i] !== ')'){
          args.push(parseExpr());
          while(true){
            skipWs();
            if(s[i] === ','){ i++; args.push(parseExpr()); }
            else break;
          }
        }
        if(s[i] !== ')') throw new Error('Expected ) after arguments to ' + name);
        i++;
        return FUNCS[name](...args);
      }
      throw new Error('Unsupported identifier: ' + name);
    }
    throw new Error('Unexpected token at position ' + i);
  };
  const val = parseExpr();
  skipWs();
  if(i !== s.length) throw new Error('Unexpected trailing input at position ' + i);
  if(typeof val !== 'number' || !Number.isFinite(val)) throw new Error('Result is not a finite number');
  return val;
}

async function executeBuiltinTool(name, rawArgs, signal){
  let args = {};
  if(typeof rawArgs === 'string'){
    try{ args = rawArgs.trim() ? JSON.parse(rawArgs) : {}; } catch{ args = {}; }
  } else if(rawArgs && typeof rawArgs === 'object'){
    args = rawArgs;
  }

  if(extToolNames.has(name)){
    const r = await fetch('/api/tools/ext', {
      method: 'POST',
      headers: authHeaders({'Content-Type':'application/json'}),
      body: JSON.stringify({ name, arguments: args }),
      signal
    });
    return await r.text();
  }
  if(name === 'get_current_time'){
    const now = new Date();
    return JSON.stringify({
      iso: now.toISOString(),
      local: now.toString(),
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || 'local',
      unix_ms: now.getTime()
    });
  }
  if(name === 'calculate'){
    try{
      const result = safeCalc(args.expression);
      return JSON.stringify({ expression: args.expression, result });
    } catch(e){
      return JSON.stringify({ error: e.message });
    }
  }
  if(name === 'get_server_stats'){
    const r = await fetch('/api/stats', { signal, cache:'no-store' });
    const d = await r.json();
    return JSON.stringify({
      engine: d.engine, model_id: d.model_id, kv_cache: d.kv_cache, drafter: d.drafter,
      vram: d.vram, context: d.context, totals: d.totals, uptime_s: Math.round(d.uptime_s || 0)
    });
  }
  if(name === 'web_fetch'){
    const r = await fetch('/api/tools/web_fetch', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ url: args.url || '', max_chars: args.max_chars || 12000 }),
      signal
    });
    const d = await r.json();
    return JSON.stringify(d);
  }
  if(name === 'web_search'){
    const r = await fetch('/api/tools/web_search', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ query: args.query || '', max_results: args.max_results || 5 }),
      signal
    });
    const d = await r.json();
    return JSON.stringify(d);
  }
  return JSON.stringify({ error: 'Unknown tool: ' + name });
}

function escHtml(s){
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderInline(raw){
  const codeSpans = [];
  let s = String(raw).replace(/`([^`\n]+)`/g, (_, c) => {
    const idx = codeSpans.length;
    codeSpans.push('<code>' + escHtml(c) + '</code>');
    return '\x00IC' + idx + '\x00';
  });
  s = escHtml(s)
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/~~([^~]+)~~/g, '<del>$1</del>')
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  return s.replace(/\x00IC(\d+)\x00/g, (_, i) => codeSpans[Number(i)]);
}

function splitMdRow(line){
  let s = line.trim();
  if(s.startsWith('|')) s = s.slice(1);
  if(s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  const cells = [];
  let cur = '';
  for(let i = 0; i < s.length; i++){
    if(s[i] === '\\' && i + 1 < s.length && s[i + 1] === '|'){
      cur += '|';
      i++;
    } else if(s[i] === '|'){
      cells.push(cur.trim());
      cur = '';
    } else {
      cur += s[i];
    }
  }
  cells.push(cur.trim());
  return cells;
}

function parseTableAligns(sepLine){
  const trimmed = sepLine.trim();
  if(!trimmed.includes('-')) return null;
  if(!/^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trimmed) &&
     !/^\|\s*:?-{2,}:?\s*\|$/.test(trimmed)){
    return null;
  }
  return splitMdRow(trimmed).map(c => {
    const l = c.startsWith(':'), r = c.endsWith(':');
    if(l && r) return 'center';
    if(r) return 'right';
    return 'left';
  });
}

function weatherSvgIcon(txt){
  const s = String(txt || '').toLowerCase();
  if(/thunder|storm|lightning|гроз|шторм|молн|ukkon|⛈|⚡/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><path d="M9 20h14a5 5 0 0 0 .5-10A7 7 0 0 0 9.8 8.6 5.5 5.5 0 0 0 9 20z" fill="#64748b"/><path d="M16 18l-3 6h3l-1 5 5-7h-3l2-4z" fill="#fbbf24"/></svg>';
  }
  if(/snow|sleet|blizzard|flurr|ice|freezing|снег|снеж|метел|голол|мороз|lumi|räntä|❄|🌨/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><path d="M9 19h14a5 5 0 0 0 .5-10A7 7 0 0 0 9.8 7.6 5.5 5.5 0 0 0 9 19z" fill="#94a3b8"/><circle cx="11" cy="24" r="1.5" fill="#e0f2fe"/><circle cx="16" cy="26" r="1.5" fill="#e0f2fe"/><circle cx="21" cy="24" r="1.5" fill="#e0f2fe"/></svg>';
  }
  if(/rain|shower|drizzle|wet|дожд|ливен|морос|осад|sade|kuuro|🌧|🌦/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><path d="M9 19h14a5 5 0 0 0 .5-10A7 7 0 0 0 9.8 7.6 5.5 5.5 0 0 0 9 19z" fill="#64748b"/><path d="M11 22l-1.5 4M16 22l-1.5 4M21 22l-1.5 4" stroke="#38bdf8" stroke-width="2" stroke-linecap="round"/></svg>';
  }
  if(/fog|mist|haze|туман|дымк|sumu|🌫/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><path d="M6 14h20M4 19h24M8 24h16" stroke="#94a3b8" stroke-width="2.2" stroke-linecap="round"/></svg>';
  }
  if(/partly|mostly sunny|broken|scattered|few clouds|перемен|малообл|небольш.*облач|puolipilv|⛅|🌤/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><circle cx="12" cy="12" r="5" fill="#fbbf24"/><path d="M11 23h12a4.5 4.5 0 0 0 .4-9A6 6 0 0 0 11.5 12.8 4.5 4.5 0 0 0 11 23z" fill="#cbd5e1"/></svg>';
  }
  if(/cloud|overcast|облач|пасмур|хмур|pilv|☁/.test(s)){
    return '<svg viewBox="0 0 32 32" width="32" height="32"><path d="M9 22h14a5 5 0 0 0 .5-10A7 7 0 0 0 9.8 10.6 5.5 5.5 0 0 0 9 22z" fill="#94a3b8"/></svg>';
  }
  return '<svg viewBox="0 0 32 32" width="32" height="32"><circle cx="16" cy="16" r="6" fill="#fbbf24"/><g stroke="#fbbf24" stroke-width="2" stroke-linecap="round"><path d="M16 4v3M16 25v3M4 16h3M25 16h3M7.5 7.5l2.1 2.1M22.4 22.4l2.1 2.1M24.5 7.5l-2.1 2.1M9.6 22.4l-2.1 2.1"/></g></svg>';
}

function tryRenderWeatherTable(headers, rows){
  if(!headers || !rows || rows.length === 0) return null;
  const hLow = headers.map(h => h.toLowerCase());
  const idxDay = hLow.findIndex(h => /day|date|time|period|weekday|день|дата|врем|период|день недели|päivä|pvm|aika/.test(h));
  let idxTemp = hLow.findIndex(h => /temp|high|low|°|max|min|темп|макс|мин|воздух|днём|днем|ночь|t°|град|lämpö/.test(h));
  const idxCond = hLow.findIndex(h => /cond|weather|forecast|sky|desc|summary|погод|услов|явлен|небо|опис|прогноз|sää|tila/.test(h));
  if(idxTemp < 0 && rows[0]){
    idxTemp = rows[0].findIndex((c, idx) => idx !== idxDay && idx !== idxCond && /[+-]?\d+\s*°/.test(String(c || '')));
  }
  if(idxDay < 0 || (idxTemp < 0 && idxCond < 0)) return null;
  const idxHi = hLow.findIndex(h => /high|max|макс|днём|днем/.test(h));
  const idxLo = hLow.findIndex(h => /low|min|мин|ночь|ночью/.test(h));
  const idxExtra = hLow.findIndex(h => /precip|rain|wind|hum|prob|осад|ветер|влаж|вероят|sade|tuul/.test(h));
  let html = '<div class="wx-strip">';
  for(const r of rows){
    const day = r[idxDay] || '';
    const cond = idxCond >= 0 ? (r[idxCond] || '') : '';
    let tempStr = '';
    if(idxHi >= 0 && idxLo >= 0 && idxHi !== idxLo){
      tempStr = (r[idxHi] || '') + ' / ' + (r[idxLo] || '');
    } else if(idxTemp >= 0){
      tempStr = r[idxTemp] || '';
    }
    const extra = idxExtra >= 0 ? (r[idxExtra] || '') : '';
    html += '<div class="wx-card">' +
      '<div class="wx-day">' + escHtml(day) + '</div>' +
      '<div class="wx-icon">' + weatherSvgIcon(cond + ' ' + tempStr) + '</div>' +
      (tempStr ? '<div class="wx-temp">' + escHtml(tempStr) + '</div>' : '') +
      (cond ? '<div class="wx-cond">' + escHtml(cond) + '</div>' : '') +
      (extra ? '<div class="wx-extra">' + escHtml(extra) + '</div>' : '') +
      '</div>';
  }
  html += '</div>';
  return html;
}

function highlightCode(code, lang){
  const l = String(lang || '').toLowerCase();
  if(!l || l === 'txt' || l === 'text') return escHtml(code);
  const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b\d+(?:\.\d+)?\b|\b(?:fn|let|mut|pub|struct|enum|impl|match|if|else|for|while|loop|return|async|await|use|mod|const|static|def|class|import|from|try|except|with|as|yield|lambda|function|var|export|default|switch|case|break|continue|int|float|double|void|bool|auto|template|typename|namespace|include|true|false|null|None|True|False|self|Self|Result|Option|Ok|Err)\b)/g;
  let out = '', last = 0, m;
  while((m = re.exec(code)) !== null){
    if(m.index > last) out += escHtml(code.slice(last, m.index));
    const tok = m[0];
    let cls = 'tok-kw';
    if(tok.startsWith('//') || tok.startsWith('/*') || tok.startsWith('#')) cls = 'tok-cmt';
    else if(tok[0] === '"' || tok[0] === "'" || tok[0] === '`') cls = 'tok-str';
    else if(/^\d/.test(tok)) cls = 'tok-num';
    out += '<span class="' + cls + '">' + escHtml(tok) + '</span>';
    last = re.lastIndex;
  }
  if(last < code.length) out += escHtml(code.slice(last));
  return out;
}

function renderChartBlock(code){
  try{
    const cj = JSON.parse(code);
    const vals = Array.isArray(cj.values) ? cj.values.map(Number).filter(v => !isNaN(v)) : [];
    const labels = Array.isArray(cj.labels) ? cj.labels : [];
    if(!vals.length) return null;
    const W = 420, H = 130, padL = 10, padR = 10, padT = 14, padB = 24;
    const maxV = Math.max(1e-6, ...vals);
    const minV = Math.min(0, ...vals);
    const span = Math.max(1e-6, maxV - minV);
    const unit = cj.unit ? (' ' + String(cj.unit)) : '';
    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" style="max-width:460px;display:block">';
    const plotW = W - padL - padR, plotH = H - padT - padB;
    if((cj.type || 'bar').toLowerCase() === 'line' && vals.length > 1){
      let pts = '';
      vals.forEach((v, i) => {
        const x = padL + (i / (vals.length - 1)) * plotW;
        const y = padT + plotH - ((v - minV) / span) * plotH;
        pts += x.toFixed(1) + ',' + y.toFixed(1) + ' ';
      });
      svg += '<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="' + pts.trim() + '"/>';
      vals.forEach((v, i) => {
        const x = padL + (i / (vals.length - 1)) * plotW;
        const y = padT + plotH - ((v - minV) / span) * plotH;
        svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3" fill="#38bdf8"/>';
        if(labels[i]) svg += '<text x="' + x.toFixed(1) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#8a99b3" font-size="9.5">' + escHtml(String(labels[i]).slice(0,8)) + '</text>';
      });
    } else {
      const bw = plotW / vals.length;
      const barW = Math.max(8, bw * 0.65);
      vals.forEach((v, i) => {
        const bh = Math.max(2, ((v - minV) / span) * plotH);
        const x = padL + i * bw + (bw - barW) / 2;
        const y = padT + plotH - bh;
        svg += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + bh.toFixed(1) + '" rx="3" fill="#38bdf8" opacity="0.85"/>';
        svg += '<text x="' + (x + barW/2).toFixed(1) + '" y="' + (y - 3).toFixed(1) + '" text-anchor="middle" fill="#e5ecf6" font-size="9.5">' + escHtml(String(v) + unit) + '</text>';
        if(labels[i]) svg += '<text x="' + (x + barW/2).toFixed(1) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#8a99b3" font-size="9.5">' + escHtml(String(labels[i]).slice(0,8)) + '</text>';
      });
    }
    svg += '</svg>';
    return '<div class="chart-card">' + (cj.title ? ('<div class="chart-title">' + escHtml(cj.title) + '</div>') : '') + svg + '</div>';
  } catch{
    return null;
  }
}

function sanitizeAndRenderSvg(rawSvg){
  try{
    const doc = new DOMParser().parseFromString(String(rawSvg || '').trim(), 'image/svg+xml');
    const root = doc.documentElement;
    if(!root || root.tagName.toLowerCase() !== 'svg' || doc.querySelector('parsererror')) return null;
    const blocked = new Set(['script','foreignobject','iframe','object','embed','link','meta','base']);
    const walk = (el) => {
      for(const ch of Array.from(el.children)){
        if(blocked.has(ch.tagName.toLowerCase())){ ch.remove(); continue; }
        for(const attr of Array.from(ch.attributes)){
          const n = attr.name.toLowerCase();
          const v = (attr.value || '').trim().toLowerCase();
          if(n.startsWith('on') || ((n === 'href' || n === 'xlink:href' || n === 'src') && (v.startsWith('javascript:') || v.startsWith('data:text/html')))){
            ch.removeAttribute(attr.name);
          }
        }
        walk(ch);
      }
    };
    for(const attr of Array.from(root.attributes)){
      if(attr.name.toLowerCase().startsWith('on')) root.removeAttribute(attr.name);
    }
    walk(root);
    root.style.maxWidth = '100%';
    root.style.height = 'auto';
    root.style.display = 'block';
    const xml = new XMLSerializer().serializeToString(root);
    return '<div class="chart-card">' + xml +
      '<div style="display:flex;justify-content:flex-end;gap:4px;margin-top:6px">' +
      '<button type="button" class="copy-md-btn" onclick="downloadSvg(this)">Save SVG</button>' +
      '</div></div>';
  } catch{
    return null;
  }
}

function downloadSvg(btn){
  const card = btn && btn.closest ? btn.closest('.chart-card') : null;
  const svgEl = card ? card.querySelector('svg') : null;
  if(!svgEl) return;
  const blob = new Blob([new XMLSerializer().serializeToString(svgEl)], {type: 'image/svg+xml'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'nefon-graphic.svg';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function renderMd(raw){
  if(!raw) return '';
  const blocks = [];
  let text = String(raw).replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    const l = (lang || '').toLowerCase();
    if(l === 'weather' || l === 'forecast'){
      try{
        const wj = JSON.parse(code);
        const days = Array.isArray(wj.daily) ? wj.daily
                   : (Array.isArray(wj.forecast) ? wj.forecast
                   : (Array.isArray(wj.days) ? wj.days
                   : (Array.isArray(wj.weather) ? wj.weather : [])));
        if(days.length > 0){
          const pick = (obj, keys) => {
            for(const k of keys){
              if(obj && obj[k] !== undefined && obj[k] !== null && obj[k] !== '') return obj[k];
            }
            return undefined;
          };
          const fmtT = (v) => (typeof v === 'number') ? (String(v) + '°') : String(v);
          const hdrs = ['Day','Temp','Condition','Wind'];
          const rws = days.map(d => {
            const dayV = pick(d, ['day','date','weekday','time','label','name','день','дата']) || '';
            const hiV = pick(d, ['high','temp_max','max_temp','max','t_max','high_c','temp_high','day_temp','днем','днём','макс']);
            const loV = pick(d, ['low','temp_min','min_temp','min','t_min','low_c','temp_low','night_temp','ночью','мин']);
            const oneV = pick(d, ['temp','temperature','temp_c','temp_f','t','температура']);
            let tStr = '';
            if(hiV !== undefined && loV !== undefined) tStr = fmtT(hiV) + ' / ' + fmtT(loV);
            else if(hiV !== undefined) tStr = fmtT(hiV);
            else if(loV !== undefined) tStr = fmtT(loV);
            else if(oneV !== undefined) tStr = fmtT(oneV);
            const condV = pick(d, ['condition','weather','summary','desc','description','sky','погода','условия']) || '';
            const exV = pick(d, ['precip','precipitation','rain','wind','humidity','осадки','ветер']) || '';
            return [String(dayV), tStr, String(condV), String(exV)];
          });
          const wx = tryRenderWeatherTable(hdrs, rws);
          if(wx){ blocks.push((wj.location ? ('<h4>' + escHtml(wj.location) + '</h4>') : '') + wx); return '\n\x00BLOCK' + idx + '\x00\n'; }
        }
      } catch{}
    }
    if(l === 'chart'){
      const ch = renderChartBlock(code);
      if(ch){ blocks.push(ch); return '\n\x00BLOCK' + idx + '\x00\n'; }
    }
    if(l === 'svg' || (l === 'xml' && code.trim().startsWith('<svg'))){
      const sv = sanitizeAndRenderSvg(code);
      if(sv){ blocks.push(sv); return '\n\x00BLOCK' + idx + '\x00\n'; }
    }
    blocks.push('<pre><button class="copy-btn" onclick="copyCode(this)">Copy</button><code>' + highlightCode(code, l) + '</code></pre>');
    return '\n\x00BLOCK' + idx + '\x00\n';
  });
  text = text.replace(/<svg\b[\s\S]*?<\/svg>/gi, (m) => {
    const sv = sanitizeAndRenderSvg(m);
    if(!sv) return m;
    const idx = blocks.length;
    blocks.push(sv);
    return '\n\x00BLOCK' + idx + '\x00\n';
  });

  const lines = text.split(/\r?\n/);
  const out = [];
  let para = [];
  const flushPara = () => {
    if(!para.length) return;
    out.push('<p>' + para.map(l => renderInline(l)).join('<br>') + '</p>');
    para = [];
  };

  for(let i = 0; i < lines.length; i++){
    const line = lines[i];
    const trimmed = line.trim();

    if(!trimmed){
      flushPara();
      continue;
    }
    const blkMatch = /^\x00BLOCK(\d+)\x00$/.exec(trimmed);
    if(blkMatch){
      flushPara();
      out.push(blocks[Number(blkMatch[1])]);
      continue;
    }
    // GFM Table: header row + separator row + 0+ body rows
    if(line.includes('|') && i + 1 < lines.length){
      const aligns = parseTableAligns(lines[i + 1]);
      if(aligns && aligns.length > 0){
        flushPara();
        const headers = splitMdRow(line);
        const colCount = Math.max(headers.length, aligns.length);
        let thtml = '<div class="md-table-wrap"><table class="md-table"><thead><tr>';
        for(let c = 0; c < colCount; c++){
          const al = aligns[c] || 'left';
          thtml += '<th style="text-align:' + al + '">' + renderInline(headers[c] || '') + '</th>';
        }
        thtml += '</tr></thead><tbody>';
        const bodyRows = [];
        i += 2;
        while(i < lines.length && lines[i].trim() && lines[i].includes('|')){
          if(/^\x00BLOCK\d+\x00$/.test(lines[i].trim())) break;
          const cells = splitMdRow(lines[i]);
          bodyRows.push(cells);
          thtml += '<tr>';
          for(let c = 0; c < colCount; c++){
            const al = aligns[c] || 'left';
            thtml += '<td style="text-align:' + al + '">' + renderInline(cells[c] || '') + '</td>';
          }
          thtml += '</tr>';
          i++;
        }
        i--;
        thtml += '</tbody></table></div>';
        const csvBtn = '<div style="display:flex;justify-content:flex-end;margin:-4px 0 8px"><button type="button" class="copy-md-btn" onclick="copyTableCsv(this)">Copy CSV</button></div>';
        const wxHtml = tryRenderWeatherTable(headers, bodyRows);
        out.push((wxHtml ? (wxHtml + thtml) : thtml) + csvBtn);
        continue;
      }
    }
    // Headings
    const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if(hMatch){
      flushPara();
      const lvl = Math.min(4, hMatch[1].length + 1);
      out.push('<h' + lvl + '>' + renderInline(hMatch[2]) + '</h' + lvl + '>');
      continue;
    }
    // Horizontal rule
    if(/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)){
      flushPara();
      out.push('<hr>');
      continue;
    }
    // Blockquote
    if(trimmed.startsWith('> ')){
      flushPara();
      const qLines = [];
      while(i < lines.length && lines[i].trim().startsWith('> ')){
        qLines.push(renderInline(lines[i].trim().slice(2)));
        i++;
      }
      i--;
      out.push('<blockquote>' + qLines.join('<br>') + '</blockquote>');
      continue;
    }
    // Unordered list
    if(/^[-*+]\s+/.test(trimmed)){
      flushPara();
      const items = [];
      while(i < lines.length && /^[-*+]\s+/.test(lines[i].trim())){
        items.push('<li>' + renderInline(lines[i].trim().replace(/^[-*+]\s+/, '')) + '</li>');
        i++;
      }
      i--;
      out.push('<ul>' + items.join('') + '</ul>');
      continue;
    }
    // Ordered list
    if(/^\d+\.\s+/.test(trimmed)){
      flushPara();
      const items = [];
      while(i < lines.length && /^\d+\.\s+/.test(lines[i].trim())){
        items.push('<li>' + renderInline(lines[i].trim().replace(/^\d+\.\s+/, '')) + '</li>');
        i++;
      }
      i--;
      out.push('<ol>' + items.join('') + '</ol>');
      continue;
    }
    para.push(line);
  }
  flushPara();
  return out.join('').replace(/\x00BLOCK(\d+)\x00/g, (_, i) => blocks[Number(i)]);
}

function copyTextFallback(text, onDone){
  const fallback = () => {
    try{
      const el = document.createElement('textarea');
      el.value = text;
      el.setAttribute('readonly', '');
      el.style.position = 'fixed';
      el.style.left = '-9999px';
      document.body.appendChild(el);
      el.select();
      const ok = document.execCommand('copy');
      el.remove();
      if(ok && onDone) onDone();
    } catch{}
  };
  if(navigator.clipboard && navigator.clipboard.writeText && window.isSecureContext){
    navigator.clipboard.writeText(text).then(() => { if(onDone) onDone(); }).catch(fallback);
  } else {
    fallback();
  }
}

function copyTableCsv(btn){
  const wrap = btn && btn.parentElement ? btn.parentElement.previousElementSibling : null;
  const tbl = wrap ? wrap.querySelector('table') : null;
  if(!tbl) return;
  const rows = Array.from(tbl.querySelectorAll('tr')).map(tr =>
    Array.from(tr.children).map(td => {
      const s = (td.innerText || '').replace(/"/g, '""');
      return (/[",\n]/.test(s)) ? ('"' + s + '"') : s;
    }).join(',')
  );
  copyTextFallback(rows.join('\n'), () => {
    btn.textContent = 'Copied CSV';
    setTimeout(() => btn.textContent = 'Copy CSV', 1200);
  });
}

function applyPreset(name){
  const sp = document.getElementById('sys-prompt');
  const temp = document.getElementById('opt-temp');
  if(name === 'coding'){
    sp.value = 'You are a precise software engineering assistant. Be concise, verify assumptions, and provide clean, idiomatic code.';
    temp.value = '0.2';
  } else if(name === 'visual'){
    sp.value = 'When presenting weather forecasts, use a ```weather JSON block or a Markdown table with Day, Temp, Condition, Wind columns. For numeric comparisons or trends, use a ```chart JSON block with title, type ("bar" or "line"), labels, values, and unit.';
    temp.value = '0.6';
  } else {
    sp.value = '';
    temp.value = '0.6';
  }
  saveSettings();
}

function authHeaders(extra){
  const h = Object.assign({}, extra || {});
  const ak = (document.getElementById('opt-apikey') ? document.getElementById('opt-apikey').value.trim() : '');
  if(ak) h['Authorization'] = 'Bearer ' + ak;
  return h;
}

function saveSettings(){
  try{
    localStorage.setItem('nefon_settings_v1', JSON.stringify({
      sys: document.getElementById('sys-prompt').value,
      temp: document.getElementById('opt-temp').value,
      topp: document.getElementById('opt-topp').value,
      max: document.getElementById('opt-max').value,
      effort: document.getElementById('opt-effort').value,
      think: document.getElementById('opt-think').value,
      apikey: document.getElementById('opt-apikey').value
    }));
  } catch{}
}

(function restoreSettings(){
  try{
    const s = JSON.parse(localStorage.getItem('nefon_settings_v1') || 'null');
    if(!s) return;
    if(typeof s.sys === 'string') document.getElementById('sys-prompt').value = s.sys;
    if(s.temp !== undefined) document.getElementById('opt-temp').value = s.temp;
    if(s.topp !== undefined) document.getElementById('opt-topp').value = s.topp;
    if(s.max !== undefined) document.getElementById('opt-max').value = s.max;
    if(s.effort !== undefined) document.getElementById('opt-effort').value = s.effort;
    if(s.think !== undefined) document.getElementById('opt-think').value = s.think;
    if(typeof s.apikey === 'string') document.getElementById('opt-apikey').value = s.apikey;
  } catch{}
})();

for(const id of ['sys-prompt','opt-temp','opt-topp','opt-max','opt-effort','opt-think','opt-apikey']){
  const el = document.getElementById(id);
  if(el) el.addEventListener('change', () => { saveSettings(); if(id === 'opt-apikey') loadExtTools(); });
}

function exportStatsCsv(){
  const d = window.__nefonLastStats;
  if(!d || !Array.isArray(d.recent)) return;
  const lines = ['id,api,in_tokens,prefix_hit,out_tokens,prefill_ms,decode_tps,finish_reason'];
  for(const r of d.recent){
    lines.push([r.id, r.api, r.in_tokens, r.prefix_hit||0, r.out_tokens, (r.prefill_ms||0).toFixed(2), (r.decode_tps||0).toFixed(2), r.finish_reason||''].join(','));
  }
  const blob = new Blob([lines.join('\n')], {type: 'text/csv'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'nefon-requests.csv';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function exportMarkdown(){
  let md = '# Nefon Chat Transcript\n\n';
  for(const m of historyMsgs){
    if(m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && m.content){
      md += '## ' + (m.role === 'user' ? 'User' : 'Assistant') + '\n\n' + m.content + '\n\n';
    }
  }
  const blob = new Blob([md], {type: 'text/markdown'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'nefon-chat.md';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function handleFiles(files){
  if(!files || !files.length) return;
  const taEl = document.getElementById('input');
  for(const f of files){
    if(f.size > 512 * 1024){
      taEl.value += (taEl.value ? '\n\n' : '') + '[Skipped ' + f.name + ': > 512 KiB]';
      continue;
    }
    const r = new FileReader();
    r.onload = () => {
      const ext = (f.name.split('.').pop() || '').toLowerCase();
      const block = '```' + ext + '\n// ' + f.name + '\n' + String(r.result || '') + '\n```';
      taEl.value += (taEl.value ? '\n\n' : '') + block;
      taEl.dispatchEvent(new Event('input'));
    };
    r.readAsText(f);
  }
}

function copyCode(btn){
  const code = btn.nextElementSibling ? btn.nextElementSibling.innerText : '';
  copyTextFallback(code, () => {
    btn.textContent = 'Copied';
    setTimeout(() => btn.textContent = 'Copy', 1200);
  });
}

function setView(mode){
  const m = document.getElementById('main');
  m.className = 'mode-' + mode;
  for(const k of ['split','chat','stats']){
    document.getElementById('v-' + k).classList.toggle('active', k === mode);
  }
  scheduleSparkRedraw();
}

function toggleSettings(){
  document.getElementById('settings-bar').classList.toggle('open');
  document.getElementById('btn-settings').classList.toggle('active');
}

function applyTheme(theme){
  document.documentElement.setAttribute('data-theme', theme);
  const btn = document.getElementById('btn-theme');
  if(btn) btn.textContent = (theme === 'light') ? 'Dark' : 'Light';
  try{ localStorage.setItem('nefon_theme', theme); } catch{}
  renderChartsFromStats(window.__nefonLastStats);
}

function toggleTheme(){
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'light' ? 'dark' : 'light');
}

(function initTheme(){
  let saved = null;
  try{ saved = localStorage.getItem('nefon_theme'); } catch{}
  if(saved === 'light' || saved === 'dark'){
    applyTheme(saved);
  } else if(window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches){
    applyTheme('light');
  } else {
    applyTheme('dark');
  }
})();

let activeThreadId = 'default';
let threadsMap = {};
let lastClearedSnapshot = null;

function loadThreadsStore(){
  try{
    threadsMap = JSON.parse(localStorage.getItem('nefon_threads_v1') || '{}') || {};
    activeThreadId = localStorage.getItem('nefon_active_thread') || 'default';
    if(!threadsMap[activeThreadId]){
      const legacy = JSON.parse(localStorage.getItem('nefon_chat_history') || '[]');
      threadsMap[activeThreadId] = { title: 'Session 1', msgs: Array.isArray(legacy) ? legacy : [] };
    }
  } catch{
    threadsMap = { default: { title: 'Session 1', msgs: [] } };
    activeThreadId = 'default';
  }
}

function renderThreadSelect(){
  const sel = document.getElementById('thread-sel');
  if(!sel) return;
  sel.innerHTML = Object.keys(threadsMap).map(id => {
    const t = threadsMap[id];
    return '<option value="' + escHtml(id) + '"' + (id === activeThreadId ? ' selected' : '') + '>' + escHtml(t.title || id) + ' (' + (t.msgs ? t.msgs.length : 0) + ')</option>';
  }).join('');
}

function saveChatHistory(){
  try{
    if(!threadsMap[activeThreadId]) threadsMap[activeThreadId] = { title: 'Session', msgs: [] };
    const firstUser = historyMsgs.find(m => m && m.role === 'user' && typeof m.content === 'string');
    if(firstUser) threadsMap[activeThreadId].title = firstUser.content.slice(0, 32).replace(/\s+/g, ' ');
    threadsMap[activeThreadId].msgs = historyMsgs.slice(-60);
    localStorage.setItem('nefon_threads_v1', JSON.stringify(threadsMap));
    localStorage.setItem('nefon_active_thread', activeThreadId);
    localStorage.setItem('nefon_chat_history', JSON.stringify(historyMsgs.slice(-60)));
    renderThreadSelect();
  } catch{}
}

function setAssistantMeta(metaEl, metaText, rawCopy){
  if(!metaEl) return;
  metaEl.textContent = metaText || '';
  if(rawCopy){
    const cbtn = document.createElement('button');
    cbtn.type = 'button';
    cbtn.className = 'copy-md-btn';
    cbtn.textContent = 'Copy';
    cbtn.onclick = () => {
      copyTextFallback(rawCopy, () => {
        cbtn.textContent = 'Copied';
        setTimeout(() => cbtn.textContent = 'Copy', 1200);
      });
    };
    metaEl.appendChild(cbtn);
  }
  const rbtn = document.createElement('button');
  rbtn.type = 'button';
  rbtn.className = 'copy-md-btn';
  rbtn.textContent = 'Retry';
  rbtn.onclick = retryLastTurn;
  metaEl.appendChild(rbtn);
}

function renderThreadMessages(){
  const box = document.getElementById('messages');
  box.innerHTML = '';
  if(!historyMsgs.length){
    box.innerHTML = '<div class="empty-state" id="empty-state"><h2>Nefon Local Inference</h2><p>Chat directly with the running server while watching live GPU, KV cache, prefix-hit, and speculative decoding telemetry in real time.</p></div>';
    return;
  }
  for(let i = 0; i < historyMsgs.length; i++){
    const m = historyMsgs[i];
    if(m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && m.content){
      const el = appendMsgEl(m.role, m.content, i);
      if(m.role === 'assistant'){
        let html = '';
        if(m._think){
          html += '<details class="think-box"><summary><span>Thinking</span><span>' + m._think.length + ' chars</span></summary><div class="think-body">' + escHtml(m._think) + '</div></details>';
        }
        html += renderMd(m.content);
        el.querySelector('.bubble').innerHTML = html;
        setAssistantMeta(el.querySelector('.msg-meta'), m._meta || '', m.content);
      }
    }
  }
}

function switchThread(id){
  if(abortCtrl) stopGen();
  if(!threadsMap[id]) return;
  activeThreadId = id;
  historyMsgs = (threadsMap[id].msgs || []).slice();
  saveChatHistory();
  renderThreadMessages();
}

function newThread(){
  if(abortCtrl) stopGen();
  const id = 's_' + Date.now();
  const n = Object.keys(threadsMap).length + 1;
  threadsMap[id] = { title: 'Session ' + n, msgs: [] };
  switchThread(id);
}

function deleteThread(){
  const keys = Object.keys(threadsMap);
  if(keys.length <= 1){ clearChat(); return; }
  delete threadsMap[activeThreadId];
  const nextId = Object.keys(threadsMap)[0];
  switchThread(nextId);
}

function clearChat(){
  if(abortCtrl) stopGen();
  if(historyMsgs.length > 0){
    lastClearedSnapshot = historyMsgs.slice();
    const ub = document.getElementById('btn-undo-clear');
    if(ub) ub.style.display = 'inline-block';
  }
  historyMsgs = [];
  window.__nefonDebugRounds = [];
  saveChatHistory();
  renderThreadMessages();
}

function undoClear(){
  if(!lastClearedSnapshot) return;
  historyMsgs = lastClearedSnapshot.slice();
  lastClearedSnapshot = null;
  const ub = document.getElementById('btn-undo-clear');
  if(ub) ub.style.display = 'none';
  saveChatHistory();
  renderThreadMessages();
}

function exportDebugContext(){
  const payload = {
    exported_at: new Date().toISOString(),
    model_id: modelId,
    settings: {
      system_prompt: document.getElementById('sys-prompt').value,
      temperature: document.getElementById('opt-temp').value,
      top_p: document.getElementById('opt-topp').value,
      max_tokens: document.getElementById('opt-max').value,
      reasoning_effort: document.getElementById('opt-effort').value,
      think_budget: document.getElementById('opt-think').value,
      tools_enabled: toolsEnabled,
      web_fetch_enabled: webFetchEnabled,
      web_search_enabled: webSearchEnabled
    },
    messages: historyMsgs,
    rounds: window.__nefonDebugRounds || [],
    last_stats: window.__nefonLastStats || null
  };
  const txt = JSON.stringify(payload, null, 2);
  if(navigator.clipboard && navigator.clipboard.writeText){
    navigator.clipboard.writeText(txt).catch(()=>{});
  }
  const blob = new Blob([txt], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'nefon-debug-context.json';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function fmtNum(n){
  if(n >= 1e6) return (n/1e6).toFixed(2) + 'M';
  if(n >= 1e3) return (n/1e3).toFixed(1) + 'k';
  return String(Math.round(n));
}

function fmtDur(s){
  s = Math.floor(s || 0);
  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), sec = s%60;
  if(h > 0) return h + 'h ' + m + 'm';
  if(m > 0) return m + 'm ' + sec + 's';
  return sec + 's';
}

let sparkRedrawRaf = 0;
function scheduleSparkRedraw(){
  if(sparkRedrawRaf) return;
  sparkRedrawRaf = requestAnimationFrame(() => {
    sparkRedrawRaf = 0;
    renderChartsFromStats(window.__nefonLastStats);
  });
}

function syncSparkCanvasSize(canvas){
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.round(rect.width);
  const cssH = Math.round(rect.height);
  if(cssW < 2 || cssH < 2) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const bufW = Math.max(1, Math.round(cssW * dpr));
  const bufH = Math.max(1, Math.round(cssH * dpr));
  if(canvas.width !== bufW || canvas.height !== bufH){
    canvas.width = bufW;
    canvas.height = bufH;
  }
  return { w: cssW, h: cssH, dpr };
}

function drawSpark(canvas, pts, labelId, customLine, customFill, hoverIdx){
  if(!canvas) return;
  const sz = syncSparkCanvasSize(canvas);
  if(!sz) return;
  const ctx = canvas.getContext('2d');
  const w = sz.w, h = sz.h;
  ctx.setTransform(sz.dpr, 0, 0, sz.dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if(pts.length < 1) return;
  const peak = Math.max(...pts);
  const avg = pts.reduce((a, b) => a + b, 0) / pts.length;
  const maxV = Math.max(1, peak) * 1.15;
  const fmtTick = v => v >= 1000 ? (v / 1000).toFixed(1) + 'k' : (v >= 100 ? Math.round(v) : v.toFixed(1));
  const lbl = document.getElementById(labelId || 'spark-max');
  if(lbl) lbl.textContent = 'peak ' + (peak >= 1000 ? (peak/1000).toFixed(1)+'k' : peak.toFixed(1)) + ' · avg ' + (avg >= 1000 ? (avg/1000).toFixed(1)+'k' : avg.toFixed(1));
  const cs = getComputedStyle(document.documentElement);
  const gridCol = cs.getPropertyValue('--spark-grid').trim() || 'rgba(56,189,248,0.14)';
  const lineCol = customLine || cs.getPropertyValue('--spark-line').trim() || '#38bdf8';
  const fillCol = customFill || cs.getPropertyValue('--spark-fill').trim() || 'rgba(56,189,248,0.28)';
  const mutedCol = cs.getPropertyValue('--muted').trim() || '#8a99b3';
  const padY = Math.max(6, Math.round(h * 0.08));
  const plotH = Math.max(4, h - padY * 2);
  const yOf = v => (h - padY) - (v / maxV) * plotH;

  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  for(let g = 1; g <= 3; g++){
    const gy = Math.floor(h - (h * g / 4)) + 0.5;
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }
  const avgY = Math.floor(yOf(avg)) + 0.5;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.beginPath(); ctx.moveTo(0, avgY); ctx.lineTo(w, avgY); ctx.stroke();
  ctx.restore();

  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  if(pts.length === 1){
    const y = yOf(pts[0]);
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    const grad1 = ctx.createLinearGradient(0, y, 0, h);
    grad1.addColorStop(0, fillCol);
    grad1.addColorStop(1, 'rgba(0,0,0,0.0)');
    ctx.fillStyle = grad1;
    ctx.fillRect(0, y, w, h - y);
    ctx.fillStyle = lineCol;
    ctx.beginPath(); ctx.arc(w - 6, y, 3, 0, Math.PI * 2); ctx.fill();
    return;
  }
  const denom = Math.max(1, pts.length - 1);
  ctx.beginPath();
  pts.forEach((v, i) => {
    const x = (i / denom) * w;
    const y = yOf(v);
    if(i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = lineCol;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, fillCol);
  grad.addColorStop(1, 'rgba(0,0,0,0.0)');
  ctx.fillStyle = grad;
  ctx.fill();

  if(pts.length <= 64 && (w / denom) >= 14){
    ctx.fillStyle = lineCol;
    for(let i = 0; i < pts.length; i++){
      ctx.beginPath();
      ctx.arc((i / denom) * w, yOf(pts[i]), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if(h >= 100){
    ctx.save();
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.fillStyle = mutedCol;
    ctx.globalAlpha = 0.72;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(fmtTick(maxV), w - 6, 4);
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtTick(maxV * 0.5), w - 6, h * 0.5);
    ctx.restore();
  }

  if(typeof hoverIdx === 'number' && hoverIdx >= 0 && hoverIdx < pts.length){
    const hx = Math.floor((hoverIdx / denom) * w) + 0.5;
    const hy = yOf(pts[hoverIdx]);
    ctx.strokeStyle = 'rgba(229,236,246,0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, 0); ctx.lineTo(hx, h); ctx.stroke();
    ctx.fillStyle = lineCol;
    ctx.beginPath(); ctx.arc(hx, hy, 3.5, 0, Math.PI * 2); ctx.fill();
  }
}

function attachSparkHover(canvasId, tipId, key, labelId){
  const c = document.getElementById(canvasId);
  const tip = document.getElementById(tipId);
  if(!c || !tip) return;
  c.addEventListener('mousemove', e => {
    const st = sparkState[key];
    if(!st || !st.pts.length) return;
    const rect = c.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const idx = (st.pts.length === 1) ? 0 : Math.round(frac * (st.pts.length - 1));
    tip.style.display = 'block';
    tip.textContent = (st.meta[idx] || (st.pts[idx].toFixed(1) + ' tok/s'));
    drawSpark(c, st.pts, labelId, st.line, st.fill, idx);
  });
  c.addEventListener('mouseleave', () => {
    tip.style.display = 'none';
    const st = sparkState[key];
    if(st) drawSpark(c, st.pts, labelId, st.line, st.fill);
  });
}

function renderChartsFromStats(d){
  let dPts = decSeries, pPts = preSeries;
  let dMeta = decSeries.map(v => v.toFixed(1) + ' tok/s');
  let pMeta = preSeries.map(v => (v >= 1000 ? (v/1000).toFixed(2)+'k' : v.toFixed(0)) + ' tok/s');
  if(d && chartHorizon === 'reqs'){
    const rev = (d.recent || []).slice().reverse();
    const dRows = rev.filter(r => (r.decode_tps || 0) > 0);
    dPts = dRows.map(r => r.decode_tps);
    dMeta = dRows.map(r => '#' + r.id + ' · ' + r.decode_tps.toFixed(1) + ' tok/s (' + r.out_tokens + ' out)');
    const pRows = rev.map(r => {
      const nt = Math.max(0, (r.in_tokens||0) - (r.prefix_hit||0));
      const tps = (r.prefill_ms > 0 && nt > 0) ? (nt * 1000.0 / r.prefill_ms) : 0;
      return { r, tps, nt };
    }).filter(x => x.tps > 0);
    pPts = pRows.map(x => x.tps);
    pMeta = pRows.map(x => '#' + x.r.id + ' · ' + (x.tps >= 1000 ? (x.tps/1000).toFixed(2)+'k' : x.tps.toFixed(0)) + ' tok/s (' + fmtNum(x.nt) + ' new)');
  } else if(d && chartHorizon === 'life'){
    const bks = d.history_buckets || [];
    if(bks.length > 0){
      const db = bks.filter(b => (b.decode_tps || 0) > 0);
      dPts = db.map(b => b.decode_tps);
      dMeta = db.map(b => 'm' + b.minute + ' · ' + b.reqs + ' reqs · ' + b.decode_tps.toFixed(1) + ' tok/s');
      const pb = bks.filter(b => (b.prefill_tps || 0) > 0);
      pPts = pb.map(b => b.prefill_tps);
      pMeta = pb.map(b => 'm' + b.minute + ' · ' + b.reqs + ' reqs · ' + (b.prefill_tps >= 1000 ? (b.prefill_tps/1000).toFixed(2)+'k' : b.prefill_tps.toFixed(0)) + ' tok/s · hit ' + (b.hit_pct||0).toFixed(0) + '%');
    }
  }
  sparkState.dec.pts = dPts; sparkState.dec.meta = dMeta;
  sparkState.pre.pts = pPts; sparkState.pre.meta = pMeta;
  drawSpark(document.getElementById('spark-dec'), dPts, 'spark-max');
  drawSpark(document.getElementById('spark-pre'), pPts, 'spark-pre-max', '#34d399', 'rgba(52,211,153,0.24)');
}

async function pollStats(){
  try{
    const res = await fetch('/api/stats', {cache:'no-store', headers: authHeaders()});
    if(!res.ok) throw new Error('HTTP ' + res.status);
    const d = await res.json();
    window.__nefonLastStats = d;
    modelId = d.model_id || '';
    if(typeof d.web_fetch_enabled === 'boolean') webFetchEnabled = d.web_fetch_enabled;
    if(typeof d.web_search_enabled === 'boolean') webSearchEnabled = d.web_search_enabled;
    document.getElementById('b-model').textContent = modelId || 'model';
    document.getElementById('b-engine').textContent = (d.engine || 'nefon') + ' · ' + (d.backend || 'gpu');
    document.getElementById('b-kv').textContent = 'KV: ' + (d.kv_cache || 'int8');
    document.getElementById('b-drafter').textContent = 'Draft: ' + (d.drafter || 'none') + (d.photon_enabled ? ' + PHOTON' : '');

    const act = d.active || {};
    const c = d.context || {};
    const phase = act.phase || (d.busy ? 'decode' : 'idle');
    const preDone = Math.max(0, (c.seq_len || 0) - (act.prefix_hit || 0));
    const livePreTps = (phase === 'prefill' && (act.elapsed_ms || 0) > 200 && preDone > 0)
      ? (preDone * 1000.0 / act.elapsed_ms) : 0;
    const dot = document.getElementById('b-dot');
    dot.className = 'dot ' + (phase === 'idle' ? '' : phase);
    document.getElementById('b-phase-txt').textContent =
      phase === 'decode' ? ('DECODE ' + (act.live_decode_tps || 0).toFixed(1) + ' t/s')
      : (phase === 'prefill' ? ('PREFILL ' + (livePreTps > 0 ? (livePreTps.toFixed(0) + ' t/s') : fmtNum(act.prompt_tokens || 0)))
      : (phase === 'vision' ? ('VISION ' + ((act.elapsed_ms || 0) / 1000).toFixed(1) + 's') : 'IDLE'));

    const banner = document.getElementById('active-banner');
    banner.className = 'active-banner' + (phase === 'idle' ? ' idle' : '');
    if(phase === 'prefill'){
      document.getElementById('active-left').textContent =
        '#' + act.req_id + ' [' + (act.session_id || act.api) + '] Prefilling ' + fmtNum(c.seq_len||0) + ' / ' + fmtNum(act.prompt_tokens) + ' tok' +
        (livePreTps > 0 ? (' @ ' + livePreTps.toFixed(0) + ' t/s') : '') + ' (' + ((act.elapsed_ms||0)/1000).toFixed(1) + 's)';
    } else if(phase === 'vision'){
      const vInf = d.vision_inflight || 1;
      const vBack = (d.vision_backend || 'cpu').toUpperCase();
      document.getElementById('active-left').textContent =
        'Encoding vision (' + vBack + (vInf > 1 ? (', ' + vInf + ' inflight') : '') + ') — ' + ((act.elapsed_ms||0)/1000).toFixed(1) + 's';
    } else if(phase === 'decode'){
      document.getElementById('active-left').textContent =
        '#' + act.req_id + ' [' + (act.session_id || act.api) + '] Decoding ' + act.output_tokens + ' tok @ ' + (act.live_decode_tps||0).toFixed(1) + ' tok/s (hit ' + fmtNum(act.prefix_hit||0) + ')';
    } else {
      document.getElementById('active-left').textContent = 'Idle — ready (' + (act.session_id || 'default') + ')';
    }
    document.getElementById('active-right').textContent = 'uptime ' + fmtDur(d.uptime_s);

    const t = d.totals || {};
    const avgDec = (t.decode_s > 0 && t.decode_tokens > 0) ? (t.decode_tokens / t.decode_s) : 0;
    const newPre = Math.max(0, (t.prompt_tokens || 0) - (t.prefix_hit_tokens || 0));
    const avgPre = (t.prefill_s > 0 && newPre > 0) ? (newPre / t.prefill_s) : 0;
    const hitPct = (t.prompt_tokens > 0) ? (100.0 * (t.prefix_hit_tokens || 0) / t.prompt_tokens) : 0;
    const specAvg = (t.spec_steps > 0) ? ((t.spec_accepted || 0) / t.spec_steps) : 0;

    const cs = d.current_session || {};
    const csSid = cs.session_id || act.session_id || 'default';
    const csDec = cs.avg_decode_tps || 0;
    const csPre = cs.avg_prefill_tps || 0;
    const csNewPre = cs.new_prefill_tokens || Math.max(0, (cs.prompt_tokens||0) - (cs.prefix_hit_tokens||0));
    const csHitPct = cs.hit_pct || 0;
    const csSpecAvg = cs.spec_avg || 0;

    const sl = document.getElementById('scope-label');
    if(sl) sl.textContent = (statsScope === 'session') ? ('Rates: Session (' + csSid + ')') : 'Rates: Global Lifetime';

    const useSess = (statsScope === 'session');
    const kDecBase = useSess ? csDec : avgDec;
    const kPreBase = useSess ? csPre : avgPre;
    const kHitPct = useSess ? csHitPct : hitPct;
    const kHitTok = useSess ? (cs.prefix_hit_tokens||0) : (t.prefix_hit_tokens||0);
    const kPromptTok = useSess ? (cs.prompt_tokens||0) : (t.prompt_tokens||0);
    const kOutTok = useSess ? (cs.output_tokens||0) : (t.output_tokens||0);
    const kNewPre = useSess ? csNewPre : newPre;
    const kPreS = useSess ? (cs.prefill_s||0) : (t.prefill_s||0);
    const kSpecAvg = useSess ? csSpecAvg : specAvg;
    const kSpecAcc = useSess ? (cs.spec_accepted||0) : (t.spec_accepted||0);
    const kSpecSteps = useSess ? (cs.spec_steps||0) : (t.spec_steps||0);

    const med = d.medians || {};
    const decMed = useSess ? (cs.decode_tps_p50 || med.decode_tps_p50 || 0) : (med.decode_tps_p50 || 0);
    const preMed = useSess ? (cs.prefill_tps_p50 || med.prefill_tps_p50 || 0) : (med.prefill_tps_p50 || 0);

    const showDec = (phase === 'decode' && act.live_decode_tps > 0) ? act.live_decode_tps : kDecBase;
    document.getElementById('k-dec').textContent = showDec > 0 ? showDec.toFixed(1) + ' t/s' : '—';
    document.getElementById('k-dec-sub').textContent = (phase === 'decode' ? 'live · ' : '') +
      'avg ' + kDecBase.toFixed(1) + (decMed > 0 ? (' · p50 ' + decMed.toFixed(1)) : '') + ' t/s';
    const showPre = (phase === 'prefill' && livePreTps > 0) ? livePreTps : kPreBase;
    document.getElementById('k-pre').textContent = showPre > 0 ? showPre.toFixed(0) + ' t/s' : '—';
    document.getElementById('k-pre-sub').textContent = (phase === 'prefill' && livePreTps > 0 ? 'live · ' : '') +
      (preMed > 0 ? ('p50 ' + preMed.toFixed(0) + ' t/s · ') : '') + fmtNum(kNewPre) + ' new / ' + kPreS.toFixed(1) + 's';
    document.getElementById('k-hit').textContent = (kPromptTok > 0) ? kHitPct.toFixed(1) + '%' : '—';
    document.getElementById('k-hit-sub').textContent = fmtNum(kHitTok) + ' / ' + fmtNum(kPromptTok) + ' tok';
    document.getElementById('k-spec').textContent = (kSpecSteps > 0) ? ('+' + kSpecAvg.toFixed(2)) : '—';
    document.getElementById('k-spec-sub').textContent = fmtNum(kSpecAcc) + ' / ' + fmtNum(kSpecSteps) + ' steps';

    document.getElementById('cs-id').textContent = csSid;
    document.getElementById('cs-toks').textContent = fmtNum(cs.prompt_tokens||0) + ' in / ' + fmtNum(cs.output_tokens||0) + ' out';
    document.getElementById('cs-hit').textContent = (cs.prompt_tokens > 0 ? csHitPct.toFixed(1) + '%' : '—') + ' (' + fmtNum(cs.prefix_hit_tokens||0) + ')';
    document.getElementById('cs-reqs').textContent = (cs.requests||0) + ' reqs · +' + csSpecAvg.toFixed(2) + ' spec';
    document.getElementById('cs-avg').textContent = (csPre > 0 ? csPre.toFixed(0) : '—') + ' pre / ' + (csDec > 0 ? csDec.toFixed(1) : '—') + ' dec';

    const v = d.vram || {};
    const vPct = v.total_mib > 0 ? Math.min(100, 100 * v.used_mib / v.total_mib) : 0;
    document.getElementById('r-vram').textContent =
      (v.used_mib/1024).toFixed(2) + ' / ' + (v.total_mib/1024).toFixed(2) + ' GiB' +
      (v.arena_mib ? (' (arena ' + (v.arena_mib/1024).toFixed(1) + 'G)') : '');
    document.getElementById('bar-vram').style.width = vPct.toFixed(1) + '%';

    const cPct = c.max_context > 0 ? Math.min(100, 100 * c.seq_len / c.max_context) : 0;
    document.getElementById('r-ctx').textContent = fmtNum(c.seq_len||0) + ' / ' + fmtNum(c.max_context||0) + ' tok';
    document.getElementById('bar-ctx').style.width = cPct.toFixed(1) + '%';
    document.getElementById('r-reqs').textContent =
      (t.requests||0) + ' reqs · ' + (t.errors||0) + ' err' + (d.max_batch_slots ? (' · ' + d.max_batch_slots + ' slots') : '');

    if(d.global_kv_tokens > 0){
      document.getElementById('row-kvpool').style.display = 'flex';
      const kvUsed = (d.global_kv_used_tokens !== undefined && d.global_kv_used_tokens !== null)
        ? d.global_kv_used_tokens : (c.seq_len||0);
      const kpPct = Math.min(100, 100 * kvUsed / d.global_kv_tokens);
      document.getElementById('r-kvpool').textContent = fmtNum(kvUsed) + ' / ' + fmtNum(d.global_kv_tokens) + ' tok (' + kpPct.toFixed(1) + '%)';
      document.getElementById('bar-kvpool').style.width = kpPct.toFixed(1) + '%';
    } else {
      document.getElementById('row-kvpool').style.display = 'none';
    }

    const pr = d.prefix_ring;
    if(pr && pr.enabled){
      document.getElementById('row-ring').style.display = 'flex';
      const pPct = pr.kv_slots > 0 ? Math.min(100, 100 * pr.kv_live / pr.kv_slots) : 0;
      document.getElementById('r-ring').textContent =
        pr.kv_live + '/' + pr.kv_slots + ' KV' +
        (pr.spill_enabled ? (' · L3 ' + pr.l3_hits + ' hits (' + (pr.spill_mib||0).toFixed(0) + ' MiB)') : '');
      document.getElementById('bar-ring').style.width = pPct.toFixed(1) + '%';
    } else {
      document.getElementById('row-ring').style.display = 'none';
    }

    const mc = d.moe_cache;
    if(mc && mc.total_experts > 0){
      document.getElementById('row-moe').style.display = 'flex';
      const hr = (mc.vram_hit_rate || 0) * 100.0;
      document.getElementById('r-moe').textContent =
        hr.toFixed(1) + '% VRAM hit (' + (mc.vram_slots||0) + '/' + mc.total_experts + ' exp · ' +
        ((mc.vram_mib||0)/1024).toFixed(1) + 'G)';
      document.getElementById('bar-moe').style.width = Math.min(100, hr).toFixed(1) + '%';
    } else {
      document.getElementById('row-moe').style.display = 'none';
    }

    const ltTok = fmtNum(t.prompt_tokens||0) + ' in / ' + fmtNum(t.output_tokens||0) + ' out';
    document.getElementById('lt-toks').textContent = ltTok;
    const savedS = (avgPre > 0 && (t.prefix_hit_tokens||0) > 0) ? ((t.prefix_hit_tokens||0) / avgPre) : 0;
    document.getElementById('lt-saved').textContent =
      fmtNum(t.prefix_hit_tokens||0) + ' tok' + (savedS > 0 ? (' (~' + fmtDur(savedS) + ')') : '');
    const activeS = (t.prefill_s||0) + (t.decode_s||0);
    const busyPct = (d.uptime_s > 0) ? Math.min(100, 100.0 * activeS / d.uptime_s) : 0;
    document.getElementById('lt-busy').textContent = fmtDur(activeS) + ' (' + busyPct.toFixed(1) + '%)';
    document.getElementById('lt-avg').textContent =
      (avgPre > 0 ? avgPre.toFixed(0) : '—') + ' pre / ' + (avgDec > 0 ? avgDec.toFixed(1) : '—') + ' dec';
    document.getElementById('lt-uptime').textContent = fmtDur(d.uptime_s);

    const recent = d.recent || [];
    if(!seededHistory && recent.length > 0){
      seededHistory = true;
      const rev = recent.slice().reverse();
      for(const r of rev){
        if(r.decode_tps > 0) decSeries.push(r.decode_tps);
        const newTok = Math.max(0, (r.in_tokens||0) - (r.prefix_hit||0));
        if(r.prefill_ms > 0 && newTok > 0) preSeries.push(newTok * 1000.0 / r.prefill_ms);
      }
      while(decSeries.length > MAX_POINTS) decSeries.shift();
      while(preSeries.length > MAX_POINTS) preSeries.shift();
    }

    const sampleDec = (phase === 'decode' && act.live_decode_tps > 0)
      ? act.live_decode_tps
      : ((recent.length > 0) ? (recent[0].decode_tps || 0) : 0);
    if(sampleDec > 0 || decSeries.length > 0){
      if(decSeries.length === 0 || phase === 'decode' || (recent.length > 0 && decSeries[decSeries.length - 1] !== sampleDec)){
        decSeries.push(sampleDec);
        if(decSeries.length > MAX_POINTS) decSeries.shift();
      }
    }
    if(phase === 'prefill' && livePreTps > 0){
      preSeries.push(livePreTps);
      if(preSeries.length > MAX_POINTS) preSeries.shift();
    } else if(recent.length > 0){
      const r0 = recent[0];
      const newTok0 = Math.max(0, (r0.in_tokens||0) - (r0.prefix_hit||0));
      const preTps0 = (r0.prefill_ms > 0 && newTok0 > 0) ? (newTok0 * 1000.0 / r0.prefill_ms) : 0;
      if(preTps0 > 0 && (preSeries.length === 0 || Math.abs(preSeries[preSeries.length - 1] - preTps0) > 1e-3)){
        preSeries.push(preTps0);
        if(preSeries.length > MAX_POINTS) preSeries.shift();
      }
    }
    renderChartsFromStats(d);

    const cbks = d.context_buckets || [];
    const sb = document.getElementById('scale-body');
    const ss = document.getElementById('scale-summary');
    if(ss){
      ss.textContent = (med.reqs > 0)
        ? ('p50 dec ' + (med.decode_tps_p50||0).toFixed(1) + ' · pre ' + (med.prefill_tps_p50||0).toFixed(0) + ' t/s')
        : '—';
    }
    if(sb){
      if(cbks.length === 0){
        sb.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--muted)">No context buckets yet</td></tr>';
      } else {
        sb.innerHTML = cbks.map(b => {
          const p50 = (b.decode_tps_p50||0);
          const p10 = (b.decode_tps_p10||0);
          const p90 = (b.decode_tps_p90||0);
          const preP50 = (b.prefill_tps_p50||0);
          const pre256 = (b.prefill_tps_256plus_p50||0);
          const preMs = (b.prefill_ms_p50||0);
          const preStr = (preP50 > 0 ? Math.round(preP50) : '—') +
            (pre256 > 0 ? (' <span style="color:var(--muted)">(' + Math.round(pre256) + ')</span>') : '');
          const msStr = preMs >= 1000 ? (preMs/1000).toFixed(1)+'s' : (preMs > 0 ? Math.round(preMs)+'ms' : '—');
          return '<tr><td><b>' + escHtml(b.bucket) + '</b></td><td>' + b.reqs +
            '</td><td style="color:var(--ok)">' + (b.hit_pct||0).toFixed(0) + '%</td><td><b>' +
            (p50 > 0 ? p50.toFixed(1) : '—') + '</b> <span style="color:var(--muted)">(' +
            p10.toFixed(0) + '–' + p90.toFixed(0) + ')</span></td><td>' + preStr + '</td><td>' + msStr + '</td></tr>';
        }).join('');
      }
    }

    document.getElementById('hist-count').textContent = recent.length;
    const tb = document.getElementById('hist-body');
    if(recent.length === 0){
      tb.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--muted)">No completed requests yet</td></tr>';
    } else {
      tb.innerHTML = recent.map(r => {
        const newTok = Math.max(0, (r.in_tokens||0) - (r.prefix_hit||0));
        const preTps = (r.prefill_ms > 0 && newTok > 0) ? (newTok * 1000.0 / r.prefill_ms) : 0;
        const preTpsStr = preTps >= 1000 ? (preTps/1000).toFixed(1) + 'k/s' : (preTps > 0 ? Math.round(preTps) + '/s' : '');
        const hitPctR = (r.in_tokens > 0 && r.prefix_hit > 0) ? (100.0 * r.prefix_hit / r.in_tokens) : 0;
        const hitBadge = r.prefix_hit > 0
          ? (' <span style="color:var(--ok);font-weight:600">(' + hitPctR.toFixed(0) + '%)</span>')
          : '';
        const fr = r.finish_reason || '—';
        const frCls = (fr === 'tool_calls' || fr === 'tool_use') ? 'info'
                    : ((fr === 'stop' || fr === 'end_turn') ? 'ok'
                    : ((fr === 'length' || fr === 'max_tokens') ? 'warn' : ''));
        return '<tr><td>#' + r.id + '</td><td>' + escHtml(r.api === 'anthropic' ? 'anth' : 'oai') +
          '</td><td>' + fmtNum(r.in_tokens) + hitBadge +
          '</td><td>' + r.out_tokens +
          '</td><td>' + (r.prefill_ms >= 1000 ? (r.prefill_ms/1000).toFixed(1)+'s' : Math.round(r.prefill_ms)+'ms') +
          (preTpsStr ? (' <span style="color:var(--muted)">' + preTpsStr + '</span>') : '') +
          '</td><td>' + (r.decode_tps > 0 ? r.decode_tps.toFixed(1) : '—') +
          '</td><td><span class="pill ' + frCls + '">' + escHtml(fr) + '</span></td></tr>';
      }).join('');
    }
  } catch(e){
    document.getElementById('b-dot').className = 'dot offline';
    document.getElementById('b-phase-txt').textContent = 'OFFLINE';
  }
}

let autoScrollPinned = true;
function scrollBottomIfPinned(){
  const box = document.getElementById('messages');
  if(autoScrollPinned && box) box.scrollTop = box.scrollHeight;
}
function jumpToBottom(){
  autoScrollPinned = true;
  const box = document.getElementById('messages');
  if(box) box.scrollTop = box.scrollHeight;
  const jb = document.getElementById('jump-latest');
  if(jb) jb.style.display = 'none';
}
(function initScrollLock(){
  const box = document.getElementById('messages');
  if(!box) return;
  box.addEventListener('scroll', () => {
    const dist = box.scrollHeight - box.scrollTop - box.clientHeight;
    autoScrollPinned = (dist < 48);
    const jb = document.getElementById('jump-latest');
    if(jb) jb.style.display = autoScrollPinned ? 'none' : 'inline-block';
  });
})();

function appendMsgEl(role, text, msgIdx){
  const empty = document.getElementById('empty-state');
  if(empty) empty.remove();
  const box = document.getElementById('messages');
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  if(typeof msgIdx === 'number') el.dataset.msgIdx = String(msgIdx);
  el.innerHTML = '<div class="msg-role">' + role + '</div><div class="bubble"></div><div class="msg-meta"></div>';
  if(role === 'user'){
    el.querySelector('.bubble').innerHTML = renderMd(text);
    const ebtn = document.createElement('button');
    ebtn.type = 'button';
    ebtn.className = 'copy-md-btn';
    ebtn.textContent = 'Edit';
    ebtn.onclick = () => {
      const idx = parseInt(el.dataset.msgIdx || '-1', 10);
      if(idx >= 0 && idx < historyMsgs.length){
        historyMsgs = historyMsgs.slice(0, idx);
        saveChatHistory();
      }
      while(el.nextSibling) el.nextSibling.remove();
      el.remove();
      const taEl = document.getElementById('input');
      taEl.value = text;
      taEl.dispatchEvent(new Event('input'));
      taEl.focus();
    };
    el.querySelector('.msg-meta').appendChild(ebtn);
  }
  box.appendChild(el);
  scrollBottomIfPinned();
  return el;
}

function retryLastTurn(){
  if(abortCtrl) return;
  let lastUserIdx = -1;
  for(let i = historyMsgs.length - 1; i >= 0; i--){
    if(historyMsgs[i] && historyMsgs[i].role === 'user' && typeof historyMsgs[i].content === 'string'){
      lastUserIdx = i;
      break;
    }
  }
  if(lastUserIdx < 0) return;
  const prompt = historyMsgs[lastUserIdx].content;
  historyMsgs = historyMsgs.slice(0, lastUserIdx);
  saveChatHistory();
  const box = document.getElementById('messages');
  const nodes = Array.from(box.querySelectorAll('.msg'));
  for(let i = nodes.length - 1; i >= 0; i--){
    const idx = parseInt(nodes[i].dataset.msgIdx || '-1', 10);
    nodes[i].remove();
    if(idx === lastUserIdx) break;
  }
  document.getElementById('input').value = prompt;
  sendMessage();
}

function stopGen(){
  if(abortCtrl){ abortCtrl.abort(); abortCtrl = null; }
}

async function sendMessage(){
  const ta = document.getElementById('input');
  const prompt = ta.value.trim();
  if(!prompt || abortCtrl) return;
  ta.value = '';
  ta.style.height = 'auto';

  const userIdx = historyMsgs.length;
  appendMsgEl('user', prompt, userIdx);
  historyMsgs.push({role:'user', content:prompt});
  saveChatHistory();

  abortCtrl = new AbortController();
  document.getElementById('btn-send').style.display = 'none';
  document.getElementById('btn-stop').style.display = 'inline-block';

  const MAX_TOOL_ROUNDS = 12;
  try{
    for(let round = 0; round <= MAX_TOOL_ROUNDS; round++){
      const allowToolsThisRound = toolsEnabled && (round < MAX_TOOL_ROUNDS);
      const msgsPayload = [];
      const sys = document.getElementById('sys-prompt').value.trim();
      if(sys) msgsPayload.push({role:'system', content:sys});
      for(const m of historyMsgs){
        if(!m || !m.role) continue;
        const clean = Object.assign({}, m);
        delete clean._meta;
        delete clean._think;
        msgsPayload.push(clean);
      }

      const body = {
        model: modelId || 'default',
        messages: msgsPayload,
        stream: true,
        stream_options: { include_usage: true },
        temperature: parseFloat(document.getElementById('opt-temp').value) || 0,
        top_p: parseFloat(document.getElementById('opt-topp').value) || 0.95,
        max_tokens: parseInt(document.getElementById('opt-max').value, 10) || 4096
      };
      if(allowToolsThisRound){
        const baseTools = BUILTIN_TOOLS.filter(t => {
          const n = t.function.name;
          if(n === 'web_fetch' && !webFetchEnabled) return false;
          if(n === 'web_search' && !webSearchEnabled) return false;
          return true;
        });
        body.tools = baseTools.concat(extTools);
      }
      const effort = document.getElementById('opt-effort').value;
      if(effort) body.reasoning_effort = effort;
      const tb = parseInt(document.getElementById('opt-think').value, 10);
      if(!isNaN(tb) && tb >= 0) body.think_budget = tb;
      if(!window.__nefonDebugRounds) window.__nefonDebugRounds = [];
      window.__nefonDebugRounds.push({round, ts: new Date().toISOString(), request: body});

      const aEl = appendMsgEl('assistant', '');
      const bubble = aEl.querySelector('.bubble');
      const meta = aEl.querySelector('.msg-meta');
      bubble.innerHTML = '<span style="color:var(--muted)">Waiting for first token...</span>';

      let thinkAcc = '', textAcc = '', lastMetaStr = '';
      let tokCount = 0;
      let finishReason = '';
      const toolCallsMap = new Map();
      const toolResultsView = [];
      const t0 = performance.now();
      let tFirst = 0;

      const paint = () => {
        let html = '';
        if(thinkAcc){
          html += '<details class="think-box"' + ((textAcc || toolResultsView.length) ? '' : ' open') + '><summary><span>Thinking</span><span>' + thinkAcc.length + ' chars</span></summary><div class="think-body">' + escHtml(thinkAcc) + '</div></details>';
        }
        if(textAcc){
          html += renderMd(textAcc);
        }
        for(const tv of toolResultsView){
          const stCls = tv.status === 'ok' ? 'ok' : (tv.status === 'err' ? 'err' : '');
          html += '<details class="tool-card"' + (tv.status === 'running' ? ' open' : '') + '>' +
            '<summary><span>Tool: ' + escHtml(tv.name) + '</span><span class="tool-status ' + stCls + '">' + escHtml(tv.label) + '</span></summary>' +
            '<div class="tool-body">Args: ' + escHtml(tv.args) + (tv.result !== null ? ('\n\nResult:\n' + escHtml(tv.result.slice(0, 2000)) + (tv.result.length > 2000 ? '\n... [preview truncated]' : '')) : '') + '</div></details>';
        }
        if(!html) html = '<span style="color:var(--muted)">...</span>';
        bubble.innerHTML = html;
        scrollBottomIfPinned();
      };

      const resp = await fetch('/v1/chat/completions', {
        method:'POST',
        headers: authHeaders({'Content-Type':'application/json', 'X-Nefon-Session-Id': activeThreadId || 'default'}),
        body:JSON.stringify(body),
        signal:abortCtrl.signal
      });
      if(!resp.ok){
        const errTxt = await resp.text();
        throw new Error('HTTP ' + resp.status + ': ' + errTxt);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while(true){
        const {value, done} = await reader.read();
        if(done) break;
        buf += dec.decode(value, {stream:true});
        let nl;
        while((nl = buf.indexOf('\n')) !== -1){
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if(!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if(data === '[DONE]') continue;
          let obj;
          try{ obj = JSON.parse(data); } catch{ continue; }
          const ch = obj.choices && obj.choices[0];
          if(!ch) continue;
          const dl = ch.delta || {};
          if(dl.reasoning_content){
            if(!tFirst) tFirst = performance.now();
            thinkAcc += dl.reasoning_content;
            tokCount++;
            paint();
          }
          if(dl.content){
            if(!tFirst) tFirst = performance.now();
            textAcc += dl.content;
            tokCount++;
            paint();
          }
          if(Array.isArray(dl.tool_calls)){
            if(!tFirst) tFirst = performance.now();
            for(const tc of dl.tool_calls){
              const idx = (tc.index !== undefined) ? tc.index : toolCallsMap.size;
              let entry = toolCallsMap.get(idx);
              if(!entry){
                entry = { id: tc.id || ('call_ui_' + round + '_' + idx), type: 'function', function: { name: '', arguments: '' } };
                toolCallsMap.set(idx, entry);
              }
              if(tc.id) entry.id = tc.id;
              if(tc.function){
                if(tc.function.name) entry.function.name += tc.function.name;
                if(tc.function.arguments) entry.function.arguments += tc.function.arguments;
              }
            }
          }
          if(ch.finish_reason){
            finishReason = ch.finish_reason;
            const tEnd = performance.now();
            const ttft = tFirst ? (tFirst - t0) : (tEnd - t0);
            const decS = tFirst ? Math.max(0.001, (tEnd - tFirst)/1000) : 0;
            lastMetaStr = 'TTFT ' + Math.round(ttft) + 'ms · ' + tokCount + ' chunks' +
              (decS > 0 && tokCount > 1 ? (' · ' + ((tokCount - 1)/decS).toFixed(1) + ' ch/s') : '') +
              (thinkAcc ? (' · think ' + thinkAcc.length + 'c / ans ' + textAcc.length + 'c') : '') +
              ' · stop=' + finishReason;
            setAssistantMeta(meta, lastMetaStr, textAcc);
          }
        }
      }

      const toolCalls = Array.from(toolCallsMap.entries()).sort((a,b) => a[0]-b[0]).map(x => x[1]);
      if(toolCalls.length > 0 && allowToolsThisRound){
        historyMsgs.push({
          role: 'assistant',
          content: textAcc || '',
          tool_calls: toolCalls
        });
        for(const tc of toolCalls){
          const tv = { name: tc.function.name, args: tc.function.arguments || '{}', result: null, status: 'running', label: 'running...' };
          toolResultsView.push(tv);
          paint();
          let outStr = '';
          try{
            outStr = await executeBuiltinTool(tc.function.name, tc.function.arguments, abortCtrl.signal);
            tv.status = 'ok';
            tv.label = 'done (' + outStr.length + ' chars)';
            tv.result = outStr;
          } catch(err){
            if(err.name === 'AbortError') throw err;
            outStr = JSON.stringify({ error: err.message });
            tv.status = 'err';
            tv.label = 'error';
            tv.result = outStr;
          }
          paint();
          historyMsgs.push({
            role: 'tool',
            tool_call_id: tc.id,
            name: tc.function.name,
            content: outStr
          });
        }
        continue; // run next assistant turn with tool results
      }

      if(textAcc || thinkAcc){
        const entry = {role:'assistant', content:textAcc || '', _meta: lastMetaStr};
        if(thinkAcc) entry._think = thinkAcc;
        historyMsgs.push(entry);
        saveChatHistory();
      }
      break;
    }
  } catch(e){
    if(e.name === 'AbortError'){
      const lastMeta = document.querySelector('#messages .msg:last-child .msg-meta');
      if(lastMeta) lastMeta.textContent = 'Stopped by user';
    } else {
      const lastBubble = document.querySelector('#messages .msg:last-child .bubble');
      if(lastBubble) lastBubble.innerHTML = '<span style="color:var(--err)">Error: ' + escHtml(e.message) + '</span>';
    }
  } finally {
    saveChatHistory();
    abortCtrl = null;
    document.getElementById('btn-send').style.display = 'inline-block';
    document.getElementById('btn-stop').style.display = 'none';
    pollStats();
  }
}

const ta = document.getElementById('input');
ta.addEventListener('keydown', e => {
  if(e.key === 'Enter' && !e.shiftKey){
    e.preventDefault();
    sendMessage();
  }
});
ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = Math.min(180, ta.scrollHeight) + 'px';
});

const chatPane = document.getElementById('chat-pane');
if(chatPane){
  chatPane.addEventListener('dragover', e => { e.preventDefault(); });
  chatPane.addEventListener('drop', e => {
    e.preventDefault();
    if(e.dataTransfer && e.dataTransfer.files) handleFiles(e.dataTransfer.files);
  });
}

document.addEventListener('keydown', e => {
  if(e.key === 'Escape' && abortCtrl){
    e.preventDefault();
    stopGen();
  } else if((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'l'){
    e.preventDefault();
    clearChat();
  }
});

(function restoreChatHistory(){
  loadThreadsStore();
  historyMsgs = (threadsMap[activeThreadId] && threadsMap[activeThreadId].msgs) ? threadsMap[activeThreadId].msgs.slice() : [];
  renderThreadSelect();
  renderThreadMessages();
})();

attachSparkHover('spark-dec', 'tip-dec', 'dec', 'spark-max');
attachSparkHover('spark-pre', 'tip-pre', 'pre', 'spark-pre-max');
if(typeof ResizeObserver === 'function'){
  const ro = new ResizeObserver(() => scheduleSparkRedraw());
  const sd = document.getElementById('spark-dec');
  const sp = document.getElementById('spark-pre');
  if(sd) ro.observe(sd);
  if(sp) ro.observe(sp);
}
window.addEventListener('resize', scheduleSparkRedraw);
loadExtTools();
pollStats();
setInterval(pollStats, 500);
</script>
</body>
</html>
)NEFON_WEB_UI";
    return kHtml;
}

} // namespace hf
