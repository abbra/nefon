// CPU-only tests for prefix-hit telemetry classification and the CacheScout async prefetch worker.
//
// Verifies:
//   1. classify_prefix_hit() buckets and edge cases (prompt=0, hit=0, <64, early/late mismatch,
//      95%+ and within-16-token full hits) + exact prefix_hit_ratio().
//   2. PrefixHitTelemetry aggregate counters (prompt/hit totals and per-class counts).
//   3. NEFON_CACHE_SCOUT env parser (default enabled, "0" disables).
//   4. CacheScout worker: in-flight block-hash deduplication, concurrent queuing, and clean
//      stop/join shutdown (mock callback; no GPU/model required).
//
// Exit code: 0 = all checks passed, 1 = at least one failed.

#include "cache_scout.hpp"
#include "prefix_telemetry.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace hf;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

Hash128 mk_hash(uint64_t seed) {
    return Hash128{seed * 0x9E3779B97F4A7C15ULL + 1ULL, seed * 0xBF58476D1CE4E5B9ULL + 7ULL};
}

bool wait_until(const std::function<bool()>& pred, int timeout_ms = 3000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

} // namespace

int main() {
    std::printf("== prefix-hit telemetry ==\n");

    check(classify_prefix_hit(0, 0) == PrefixHitClass::cold, "prompt=0, hit=0 -> cold");
    check(classify_prefix_hit(0, 128) == PrefixHitClass::cold, "prompt=0 with hit -> cold");
    check(classify_prefix_hit(4096, 0) == PrefixHitClass::cold, "hit=0 -> cold");
    check(classify_prefix_hit(4096, 32) == PrefixHitClass::cold, "hit=32 (<64) -> cold");
    check(classify_prefix_hit(4096, 63) == PrefixHitClass::cold, "hit=63 (<64) -> cold");
    check(classify_prefix_hit(4096, 64) == PrefixHitClass::mismatch_early, "hit=64 (<25%) -> mismatch_early");
    check(classify_prefix_hit(4096, 409) == PrefixHitClass::mismatch_early, "10% mismatch -> mismatch_early");
    check(classify_prefix_hit(4096, 1023) == PrefixHitClass::mismatch_early, "just under 25% -> mismatch_early");
    check(classify_prefix_hit(4096, 1024) == PrefixHitClass::mismatch_late, "exactly 25% -> mismatch_late");
    check(classify_prefix_hit(4096, 2457) == PrefixHitClass::mismatch_late, "60% mismatch -> mismatch_late");
    check(classify_prefix_hit(4096, 3891) == PrefixHitClass::mismatch_late, "just under 95% -> mismatch_late");
    check(classify_prefix_hit(4096, 3892) == PrefixHitClass::full_hit, "just over 95% -> full_hit");
    check(classify_prefix_hit(4096, 3932) == PrefixHitClass::full_hit, "96% hit -> full_hit");
    check(classify_prefix_hit(4096, 4096) == PrefixHitClass::full_hit, "hit == prompt -> full_hit");
    check(classify_prefix_hit(4096, 5000) == PrefixHitClass::full_hit, "hit > prompt -> full_hit");
    check(classify_prefix_hit(100, 85) == PrefixHitClass::full_hit, "within 16 tokens of prompt -> full_hit");
    check(classify_prefix_hit(100, 83) == PrefixHitClass::mismatch_late, "outside 16 tokens and <95% -> mismatch_late");
    check(std::string(prefix_hit_class_name(PrefixHitClass::full_hit)) == "full_hit", "class name full_hit");
    check(std::string(prefix_hit_class_name(PrefixHitClass::cold)) == "cold", "class name cold");
    check(std::string(prefix_hit_class_name(PrefixHitClass::mismatch_early)) == "mismatch_early",
          "class name mismatch_early");
    check(std::string(prefix_hit_class_name(PrefixHitClass::mismatch_late)) == "mismatch_late",
          "class name mismatch_late");

    check(prefix_hit_ratio(0, 0) == 0.0, "ratio(0, 0) == 0");
    check(std::fabs(prefix_hit_ratio(100, 25) - 0.25) < 1e-12, "ratio(100, 25) == 0.25");
    check(std::fabs(prefix_hit_ratio(4096, 2048) - 0.5) < 1e-12, "ratio(4096, 2048) == 0.5");

    PrefixHitTelemetry tel;
    tel.record(4096, 0);      // cold
    tel.record(4096, 32);     // cold
    tel.record(4096, 409);    // mismatch_early
    tel.record(4096, 2048);   // mismatch_late
    tel.record(4096, 3932);   // full_hit
    const uint64_t expected_hits = 0 + 32 + 409 + 2048 + 3932;
    check(tel.prefix_prompt_tokens_total.load() == 5ULL * 4096ULL, "telemetry prompt token total");
    check(tel.prefix_hit_tokens_total.load() == expected_hits, "telemetry hit token total");
    check(tel.prefix_full_hits.load() == 1, "telemetry full_hit count");
    check(tel.prefix_cold.load() == 2, "telemetry cold count");
    check(tel.prefix_mismatch_early.load() == 1, "telemetry mismatch_early count");
    check(tel.prefix_mismatch_late.load() == 1, "telemetry mismatch_late count");
    check(std::fabs(tel.ratio() - static_cast<double>(expected_hits) / (5.0 * 4096.0)) < 1e-12,
          "telemetry aggregate ratio");

    std::printf("== CacheScout env parser ==\n");
    check(parse_cache_scout_enabled(nullptr), "unset NEFON_CACHE_SCOUT -> enabled");
    check(parse_cache_scout_enabled(""), "empty NEFON_CACHE_SCOUT -> enabled");
    check(parse_cache_scout_enabled("1"), "NEFON_CACHE_SCOUT=1 -> enabled");
    check(parse_cache_scout_enabled("2"), "NEFON_CACHE_SCOUT=2 -> enabled");
    check(!parse_cache_scout_enabled("0"), "NEFON_CACHE_SCOUT=0 -> disabled");

    std::printf("== CacheScout worker ==\n");

    // Batch deduplication: duplicates within one enqueue are accepted once; zero hash skipped.
    {
        std::mutex seen_m;
        std::vector<Hash128> seen;
        CacheScout scout([&](const Hash128& h, const std::atomic<bool>&) {
            std::lock_guard<std::mutex> lk(seen_m);
            seen.push_back(h);
        });
        const Hash128 a = mk_hash(1), b = mk_hash(2), c = mk_hash(3);
        const size_t accepted = scout.enqueue_blocks({a, a, b, Hash128{}, c, b});
        check(accepted == 3, "batch duplicates accepted once (zero hash skipped)");
        check(wait_until([&] { return scout.processed_count() == 3; }), "worker processes 3 unique hashes");
        check(scout.deduped_count() >= 2, "deduped counter records batch duplicates");
        std::lock_guard<std::mutex> lk(seen_m);
        check(seen.size() == 3, "callback invoked once per unique hash");
    }

    // In-flight deduplication: a hash queued while the worker is busy is rejected until finished.
    {
        std::mutex gate_m;
        std::condition_variable gate_cv;
        bool entered = false;
        bool release = false;
        std::atomic<int> calls{0};
        CacheScout scout([&](const Hash128&, const std::atomic<bool>& stop) {
            calls.fetch_add(1, std::memory_order_relaxed);
            std::unique_lock<std::mutex> lk(gate_m);
            if (!entered) {
                entered = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release || stop.load(); });
            }
        });
        const Hash128 a = mk_hash(10), b = mk_hash(11);
        check(scout.enqueue_hash(a) == 1, "first hash accepted");
        {
            std::unique_lock<std::mutex> lk(gate_m);
            gate_cv.wait(lk, [&] { return entered; });
        }
        check(scout.enqueue_hash(a) == 0, "in-flight duplicate hash rejected");
        check(scout.deduped_count() == 1, "in-flight dedupe counter incremented");
        check(scout.enqueue_hash(b) == 1, "different hash queued while worker busy");
        {
            std::lock_guard<std::mutex> lk(gate_m);
            release = true;
        }
        gate_cv.notify_all();
        check(wait_until([&] { return scout.processed_count() == 2; }), "both unique hashes processed");
        check(calls.load() == 2, "callback called once per unique hash");
    }

    // Concurrent queuing: many threads enqueue the same block set; each hash runs once.
    {
        std::mutex gate_m;
        std::condition_variable gate_cv;
        bool entered = false;
        bool release = false;
        std::atomic<uint64_t> calls{0};
        CacheScout scout([&](const Hash128&, const std::atomic<bool>& stop) {
            calls.fetch_add(1, std::memory_order_relaxed);
            std::unique_lock<std::mutex> lk(gate_m);
            if (!entered) {
                entered = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release || stop.load(); });
            }
        });
        std::vector<Hash128> batch;
        for (int i = 0; i < 16; ++i) batch.push_back(mk_hash(100 + static_cast<uint64_t>(i)));
        check(scout.enqueue_hash(batch[0]) == 1, "seed hash enters worker");
        {
            std::unique_lock<std::mutex> lk(gate_m);
            gate_cv.wait(lk, [&] { return entered; });
        }
        std::atomic<size_t> accepted_sum{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t] {
                std::vector<Hash128> v;
                v.reserve(batch.size());
                for (size_t i = 0; i < batch.size(); ++i) {
                    v.push_back(batch[(i + static_cast<size_t>(t)) % batch.size()]);
                }
                accepted_sum.fetch_add(scout.enqueue_blocks(v), std::memory_order_relaxed);
            });
        }
        for (auto& th : threads) th.join();
        check(accepted_sum.load() == 15, "concurrent enqueues accept each unique block hash once");
        {
            std::lock_guard<std::mutex> lk(gate_m);
            release = true;
        }
        gate_cv.notify_all();
        check(wait_until([&] { return scout.processed_count() == 16; }), "worker processes all 16 unique hashes");
        check(calls.load() == 16, "callback runs once per unique hash under concurrent queuing");
    }

    // Clean shutdown: stop() interrupts an active callback, drops pending hashes, and joins.
    {
        std::atomic<bool> entered{false};
        std::atomic<bool> saw_stop{false};
        {
            CacheScout scout([&](const Hash128&, const std::atomic<bool>& stop) {
                entered.store(true, std::memory_order_release);
                while (!stop.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                saw_stop.store(true, std::memory_order_release);
            });
            for (int i = 0; i < 8; ++i) scout.enqueue_hash(mk_hash(500 + static_cast<uint64_t>(i)));
            check(wait_until([&] { return entered.load(std::memory_order_acquire); }),
                  "shutdown test: worker entered callback");
            scout.stop();
            check(scout.queued_count() == 0 && scout.in_flight_count() == 0,
                  "stop() clears pending queue and in-flight set");
            check(scout.enqueue_hash(mk_hash(999)) == 0, "enqueue after stop() is rejected");
            check(saw_stop.load(std::memory_order_acquire), "callback observed stop flag before join");
        }
        check(true, "CacheScout destructor joins cleanly after stop()");
    }

    // Destructor with in-flight work and pending queue must not hang.
    {
        std::atomic<bool> entered{false};
        std::atomic<bool> saw_stop{false};
        {
            CacheScout scout([&](const Hash128&, const std::atomic<bool>& stop) {
                entered.store(true, std::memory_order_release);
                while (!stop.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                saw_stop.store(true, std::memory_order_release);
            });
            for (int i = 0; i < 8; ++i) scout.enqueue_hash(mk_hash(700 + static_cast<uint64_t>(i)));
            check(wait_until([&] { return entered.load(std::memory_order_acquire); }),
                  "destructor test: worker entered callback");
        }
        check(saw_stop.load(std::memory_order_acquire), "destructor set stop flag and joined worker");
    }

    std::printf("== prefix scout: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
