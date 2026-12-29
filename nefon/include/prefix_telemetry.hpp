#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace hf {

// Prefix-hit diagnostics buckets for a completed request:
//   full_hit       restored >= prompt, within 16 tokens of prompt, or >= 95% of prompt
//   cold           no usable cache hit (0..63 tokens)
//   mismatch_early >= 64 hit tokens but < 25% of the prompt
//   mismatch_late  >= 25% and < 95% of the prompt (and not within 16 tokens)
enum class PrefixHitClass {
    full_hit = 0,
    cold,
    mismatch_early,
    mismatch_late,
};

inline const char* prefix_hit_class_name(PrefixHitClass c) noexcept {
    switch (c) {
        case PrefixHitClass::full_hit: return "full_hit";
        case PrefixHitClass::cold: return "cold";
        case PrefixHitClass::mismatch_early: return "mismatch_early";
        case PrefixHitClass::mismatch_late: return "mismatch_late";
    }
    return "unknown";
}

inline PrefixHitClass classify_prefix_hit(size_t prompt_tokens, size_t hit_tokens) noexcept {
    if (prompt_tokens == 0) return PrefixHitClass::cold;
    if (hit_tokens >= prompt_tokens ||
        hit_tokens + 16 >= prompt_tokens ||
        hit_tokens * 100 >= prompt_tokens * 95) {
        return PrefixHitClass::full_hit;
    }
    if (hit_tokens == 0 || hit_tokens < 64) return PrefixHitClass::cold;
    if (hit_tokens * 4 < prompt_tokens) return PrefixHitClass::mismatch_early;
    return PrefixHitClass::mismatch_late;
}

inline double prefix_hit_ratio(size_t prompt_tokens, size_t hit_tokens) noexcept {
    return prompt_tokens ? static_cast<double>(hit_tokens) / static_cast<double>(prompt_tokens) : 0.0;
}

// Aggregate counters exposed by /api/stats and /metrics. Relaxed atomics keep the
// per-request accounting off the inference critical path.
struct PrefixHitTelemetry {
    std::atomic<uint64_t> prefix_prompt_tokens_total{0};
    std::atomic<uint64_t> prefix_hit_tokens_total{0};
    std::atomic<uint64_t> prefix_full_hits{0};
    std::atomic<uint64_t> prefix_cold{0};
    std::atomic<uint64_t> prefix_mismatch_early{0};
    std::atomic<uint64_t> prefix_mismatch_late{0};

    PrefixHitClass record(size_t prompt_tokens, size_t hit_tokens) noexcept {
        const PrefixHitClass cls = classify_prefix_hit(prompt_tokens, hit_tokens);
        prefix_prompt_tokens_total.fetch_add(prompt_tokens, std::memory_order_relaxed);
        prefix_hit_tokens_total.fetch_add(hit_tokens, std::memory_order_relaxed);
        switch (cls) {
            case PrefixHitClass::full_hit:
                prefix_full_hits.fetch_add(1, std::memory_order_relaxed);
                break;
            case PrefixHitClass::cold:
                prefix_cold.fetch_add(1, std::memory_order_relaxed);
                break;
            case PrefixHitClass::mismatch_early:
                prefix_mismatch_early.fetch_add(1, std::memory_order_relaxed);
                break;
            case PrefixHitClass::mismatch_late:
                prefix_mismatch_late.fetch_add(1, std::memory_order_relaxed);
                break;
        }
        return cls;
    }

    double ratio() const noexcept {
        const uint64_t prompt = prefix_prompt_tokens_total.load(std::memory_order_relaxed);
        const uint64_t hit = prefix_hit_tokens_total.load(std::memory_order_relaxed);
        return prompt ? static_cast<double>(hit) / static_cast<double>(prompt) : 0.0;
    }
};

} // namespace hf
