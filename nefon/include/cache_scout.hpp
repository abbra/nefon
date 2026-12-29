#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "prefix_hash.hpp"

namespace hf {

// Cached opt-out toggle: NEFON_CACHE_SCOUT defaults to 1; "0" disables async prefetch.
inline bool parse_cache_scout_enabled(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return true;
    return std::atoi(value) != 0;
}

inline bool cache_scout_env_enabled() noexcept {
    static const bool enabled = parse_cache_scout_enabled(std::getenv("NEFON_CACHE_SCOUT"));
    return enabled;
}

// Single background worker for non-blocking NVMe->RAM prefix warm-up.
// Block hashes are deduplicated while queued/in-flight; work runs without any caller lock.
// The worker thread starts lazily on the first enqueue and is joined in stop()/~CacheScout().
class CacheScout {
public:
    using WorkFn = std::function<void(const Hash128&, const std::atomic<bool>& stop)>;

    explicit CacheScout(WorkFn work, size_t max_queued = 4096)
        : work_(std::move(work)), max_queued_(max_queued == 0 ? 1 : max_queued) {}

    ~CacheScout() { stop(); }

    CacheScout(const CacheScout&) = delete;
    CacheScout& operator=(const CacheScout&) = delete;

    // Queue unique block hashes. Returns the number accepted (0 when stopped/full/no work fn).
    size_t enqueue_blocks(const std::vector<Hash128>& hashes) {
        if (!work_) return 0;
        start();
        size_t accepted = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stop_) return 0;
            for (const Hash128& h : hashes) {
                if (h.is_zero()) continue;
                if (in_flight_.find(h) != in_flight_.end()) {
                    deduped_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (queue_.size() >= max_queued_) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                queue_.push_back(h);
                in_flight_.insert(h);
                ++accepted;
            }
        }
        if (accepted > 0) cv_.notify_one();
        return accepted;
    }

    size_t enqueue_hash(const Hash128& h) {
        std::vector<Hash128> one{h};
        return enqueue_blocks(one);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            stop_flag_.store(true, std::memory_order_release);
            queue_.clear();
            in_flight_.clear();
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            if (worker_.get_id() == std::this_thread::get_id()) {
                worker_.detach();
            } else {
                worker_.join();
            }
        }
    }

    // Re-arm a stopped worker (used when an engine is re-initialized).
    void reset() {
        stop();
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = false;
        stop_flag_.store(false, std::memory_order_release);
    }

    size_t queued_count() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return queue_.size();
    }
    size_t in_flight_count() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return in_flight_.size();
    }
    uint64_t processed_count() const { return processed_.load(std::memory_order_relaxed); }
    uint64_t deduped_count() const { return deduped_.load(std::memory_order_relaxed); }
    uint64_t dropped_count() const { return dropped_.load(std::memory_order_relaxed); }

private:
    void start() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (worker_.joinable() || stop_ || !work_) return;
        worker_ = std::thread(&CacheScout::loop_, this);
    }

    void loop_() {
        for (;;) {
            Hash128 h{};
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_) return;
                h = queue_.front();
                queue_.pop_front();
            }
            work_(h, stop_flag_);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                in_flight_.erase(h);
            }
            processed_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    WorkFn work_;
    size_t max_queued_ = 4096;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<Hash128> queue_;
    std::unordered_set<Hash128, Hash128Hasher> in_flight_;
    std::thread worker_;
    bool stop_ = false;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> processed_{0};
    std::atomic<uint64_t> deduped_{0};
    std::atomic<uint64_t> dropped_{0};
};

} // namespace hf
