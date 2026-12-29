#pragma once

// Zero-dependency async NVMe batch reader for Engram / PLE tables (`--mmap-ngram`).
//
// On Linux (>= 5.6), uses raw `io_uring` syscalls (`SYS_io_uring_setup` / `SYS_io_uring_enter`,
// `IORING_OP_READ`) with zero external `liburing` dependency to submit up to 256 concurrent
// NVMe reads per ring wave directly into pinned DMA staging memory, overlapped with GPU Layer 0
// execution via a persistent background worker thread.
//
// Gracefully falls back to portable `pread` (POSIX) or `ReadFile` with `OVERLAPPED` offsets
// (Windows) if `io_uring` is unavailable (e.g., restricted container seccomp or non-Linux OS).
//
// Runtime opt-out toggle: `NEFON_PLE_IO_URING=0` restores legacy synchronous `mmap` memcpy.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__) && __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#include <linux/io_uring.h>
#include <sys/syscall.h>
// <linux/io_uring.h> transitively pulls in <linux/fs.h>, which defines BLOCK_SIZE as a macro
// and collides with class constants like Qwen4DFlash2::BLOCK_SIZE.
#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif
#ifdef BLOCK_SIZE_BITS
#undef BLOCK_SIZE_BITS
#endif
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define NEFON_HAS_LINUX_IO_URING 1
#endif
#endif
#endif

namespace hf {

inline bool ple_io_uring_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_PLE_IO_URING");
        return s ? (std::atoi(s) != 0) : true;
    }();
    return enabled;
}

struct PleReadOp {
    int fd = -1;
    void* win_file = nullptr;  // HANDLE on Windows (unused on POSIX)
    uint64_t offset = 0;
    void* dst = nullptr;
    uint32_t len = 0;
};

namespace detail {

inline void read_single_sync_fallback(const PleReadOp& op) {
    if (op.len == 0) return;
#if defined(_WIN32)
    HANDLE h = static_cast<HANDLE>(op.win_file);
    uint8_t* out = static_cast<uint8_t*>(op.dst);
    uint64_t off = op.offset;
    uint32_t rem = op.len;
    while (rem > 0) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, out, rem, &got, &ov) || got == 0) {
            throw std::runtime_error("PleAsyncIo: ReadFile failed at offset " + std::to_string(off));
        }
        out += got;
        off += got;
        rem -= got;
    }
#else
    uint8_t* out = static_cast<uint8_t*>(op.dst);
    uint64_t off = op.offset;
    uint32_t rem = op.len;
    while (rem > 0) {
        ssize_t r = ::pread(op.fd, out, rem, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("PleAsyncIo: pread failed (errno=" + std::to_string(errno) + ")");
        }
        if (r == 0) {
            throw std::runtime_error("PleAsyncIo: unexpected EOF during pread at offset " + std::to_string(off));
        }
        out += r;
        off += static_cast<uint64_t>(r);
        rem -= static_cast<uint32_t>(r);
    }
#endif
}

inline void read_batch_portable(const PleReadOp* ops, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        read_single_sync_fallback(ops[i]);
    }
}

} // namespace detail

#if defined(NEFON_HAS_LINUX_IO_URING)

class LinuxIoUringRing {
public:
    static constexpr uint32_t kDefaultDepth = 256;

    LinuxIoUringRing() = default;
    ~LinuxIoUringRing() { destroy(); }

    LinuxIoUringRing(const LinuxIoUringRing&) = delete;
    LinuxIoUringRing& operator=(const LinuxIoUringRing&) = delete;

    bool init(uint32_t depth = kDefaultDepth) {
        destroy();
        struct io_uring_params p{};
        int fd = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &p));
        if (fd < 0) {
            return false;
        }
        ring_fd_ = fd;

        sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }

        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) {
            sq_ring_ptr_ = nullptr;
            destroy();
            return false;
        }

        if (single_mmap_) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) {
                cq_ring_ptr_ = nullptr;
                destroy();
                return false;
            }
        }

        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            destroy();
            return false;
        }

        auto* sq_base = static_cast<uint8_t*>(sq_ring_ptr_);
        auto* cq_base = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_    = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.head);
        sq_tail_    = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.tail);
        sq_mask_    = *reinterpret_cast<uint32_t*>(sq_base + p.sq_off.ring_mask);
        sq_entries_ = *reinterpret_cast<uint32_t*>(sq_base + p.sq_off.ring_entries);
        sq_array_   = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.array);

        cq_head_    = reinterpret_cast<uint32_t*>(cq_base + p.cq_off.head);
        cq_tail_    = reinterpret_cast<uint32_t*>(cq_base + p.cq_off.tail);
        cq_mask_    = *reinterpret_cast<uint32_t*>(cq_base + p.cq_off.ring_mask);
        cqes_       = reinterpret_cast<struct io_uring_cqe*>(cq_base + p.cq_off.cqes);

        for (uint32_t i = 0; i < sq_entries_; ++i) {
            sq_array_[i] = i;
        }
        return true;
    }

    void destroy() {
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ring_ptr_ && !single_mmap_) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        cq_ring_ptr_ = nullptr;
        if (sq_ring_ptr_) {
            ::munmap(sq_ring_ptr_, sq_ring_sz_);
            sq_ring_ptr_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        sq_entries_ = 0;
    }

    bool valid() const { return ring_fd_ >= 0 && sqes_ != nullptr && sq_entries_ > 0; }

    // Submit and complete all `count` reads in pipelined waves up to `sq_entries_`.
    void read_batch(const PleReadOp* ops, size_t count) {
        if (count == 0) return;
        size_t submitted = 0;
        size_t completed = 0;
        uint32_t inflight = 0;

        while (completed < count) {
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            uint32_t to_submit = 0;
            while (submitted < count && inflight < sq_entries_) {
                const uint32_t idx = tail & sq_mask_;
                struct io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                const PleReadOp& op = ops[submitted];
                sqe.opcode = IORING_OP_READ;
                sqe.fd = op.fd;
                sqe.off = op.offset;
                sqe.addr = reinterpret_cast<uint64_t>(op.dst);
                sqe.len = op.len;
                sqe.user_data = static_cast<uint64_t>(submitted);
                sq_array_[idx] = idx;
                ++tail;
                ++submitted;
                ++to_submit;
                ++inflight;
            }
            if (to_submit > 0) {
                __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            }

            // Wait for at least 1 completion if more ops remain to pipeline, or all remaining inflight.
            const uint32_t min_complete = (submitted < count)
                ? std::min<uint32_t>(inflight, std::max<uint32_t>(1u, sq_entries_ / 4u))
                : inflight;

            int ret = 0;
            do {
                ret = static_cast<int>(::syscall(
                    __NR_io_uring_enter, ring_fd_, to_submit, min_complete,
                    IORING_ENTER_GETEVENTS, nullptr, 0));
            } while (ret < 0 && errno == EINTR);

            if (ret < 0) {
                // Unexpected syscall failure: finish any uncompleted ops via portable pread.
                detail::read_batch_portable(ops + completed, count - completed);
                return;
            }

            // Reap all available CQEs.
            uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            const uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (head != cq_tail) {
                const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                const size_t op_idx = static_cast<size_t>(cqe.user_data);
                const int32_t res = cqe.res;
                ++head;
                ++completed;
                if (inflight > 0) --inflight;

                if (op_idx < count) {
                    const PleReadOp& op = ops[op_idx];
                    if (res == static_cast<int32_t>(op.len)) {
                        continue;
                    } else if (res > 0 && static_cast<uint32_t>(res) < op.len) {
                        PleReadOp tail_op = op;
                        tail_op.offset += static_cast<uint64_t>(res);
                        tail_op.dst = static_cast<uint8_t*>(op.dst) + res;
                        tail_op.len -= static_cast<uint32_t>(res);
                        detail::read_single_sync_fallback(tail_op);
                    } else if (res == -EAGAIN || res == -EINTR || res == -EOPNOTSUPP || res == -EINVAL) {
                        detail::read_single_sync_fallback(op);
                    } else {
                        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                        throw std::runtime_error(
                            "PleAsyncIo: io_uring IORING_OP_READ failed with res=" + std::to_string(res));
                    }
                }
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
    }

private:
    int ring_fd_ = -1;
    bool single_mmap_ = false;
    void* sq_ring_ptr_ = nullptr;
    void* cq_ring_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqes_sz_ = 0;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t  sq_mask_ = 0;
    uint32_t  sq_entries_ = 0;
    uint32_t* sq_array_ = nullptr;

    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t  cq_mask_ = 0;
    struct io_uring_cqe* cqes_ = nullptr;
};

#endif // NEFON_HAS_LINUX_IO_URING

// Persistent async PLE NVMe batch I/O engine with Layer-0 lookahead overlap.
class PleAsyncIoEngine {
public:
    PleAsyncIoEngine() = default;
    ~PleAsyncIoEngine() { shutdown(); }

    PleAsyncIoEngine(const PleAsyncIoEngine&) = delete;
    PleAsyncIoEngine& operator=(const PleAsyncIoEngine&) = delete;

    void init(bool force_fallback = false) {
        shutdown();
        use_io_uring_ = false;
#if defined(NEFON_HAS_LINUX_IO_URING)
        if (!force_fallback) {
            use_io_uring_ = ring_.init(LinuxIoUringRing::kDefaultDepth);
        }
#else
        (void)force_fallback;
#endif
        stop_ = false;
        job_pending_ = false;
        worker_ = std::thread([this]() { worker_loop(); });
        initialized_ = true;
    }

    void shutdown() {
        if (!initialized_) return;
        wait_async();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_one();
        if (worker_.joinable()) worker_.join();
#if defined(NEFON_HAS_LINUX_IO_URING)
        ring_.destroy();
#endif
        use_io_uring_ = false;
        initialized_ = false;
    }

    bool initialized() const { return initialized_; }
    bool uses_io_uring() const { return use_io_uring_; }
    const char* backend_name() const {
        if (use_io_uring_) return "io_uring";
#if defined(_WIN32)
        return "win32-readfile";
#else
        return "pread";
#endif
    }

    // Launch an asynchronous NVMe batch read on the persistent background worker thread.
    // Caller must keep `dst` memory valid until `wait_async()` returns.
    void submit_async(std::vector<PleReadOp>& ops) {
        if (!initialized_) init();
        wait_async();
        if (ops.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            job_ops_.swap(ops);
            ops.clear();
            job_err_ = nullptr;
            job_pending_ = true;
        }
        cv_work_.notify_one();
    }

    // Block until any in-flight async NVMe batch completes. Returns host wait duration in ms.
    double wait_async() {
        if (!initialized_) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        std::exception_ptr err;
        bool had_job = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            had_job = job_pending_;
            cv_done_.wait(lk, [this]() { return !job_pending_; });
            err = job_err_;
            job_err_ = nullptr;
        }
        const double ms = had_job
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()
            : 0.0;
        if (had_job) {
            last_wait_ms_ = ms;
            total_wait_ms_ += ms;
        }
        if (err) std::rethrow_exception(err);
        return ms;
    }

    // Synchronous concurrent batch read (used for graphed M=1 / verify / batch packets).
    void read_batch_sync(const PleReadOp* ops, size_t count) {
        if (count == 0) return;
        if (!initialized_) init();
        wait_async();
        std::lock_guard<std::mutex> lk(io_mtx_);
        execute_batch(ops, count);
    }

    uint64_t total_reads() const { return total_reads_.load(std::memory_order_relaxed); }
    uint64_t total_batches() const { return total_batches_.load(std::memory_order_relaxed); }
    double last_wait_ms() const { return last_wait_ms_; }
    double total_wait_ms() const { return total_wait_ms_; }

private:
    void execute_batch(const PleReadOp* ops, size_t count) {
#if defined(NEFON_HAS_LINUX_IO_URING)
        if (use_io_uring_ && ring_.valid()) {
            ring_.read_batch(ops, count);
        } else {
            detail::read_batch_portable(ops, count);
        }
#else
        detail::read_batch_portable(ops, count);
#endif
        total_reads_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
        total_batches_.fetch_add(1u, std::memory_order_relaxed);
    }

    void worker_loop() {
        while (true) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk, [this]() { return stop_ || job_pending_; });
            if (stop_ && !job_pending_) break;
            lk.unlock();

            std::exception_ptr err;
            try {
                std::lock_guard<std::mutex> iolk(io_mtx_);
                execute_batch(job_ops_.data(), job_ops_.size());
            } catch (...) {
                err = std::current_exception();
            }

            lk.lock();
            job_err_ = err;
            job_pending_ = false;
            lk.unlock();
            cv_done_.notify_one();
        }
    }

    bool initialized_ = false;
    bool use_io_uring_ = false;
#if defined(NEFON_HAS_LINUX_IO_URING)
    LinuxIoUringRing ring_;
#endif
    std::mutex mtx_;
    std::mutex io_mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool stop_ = false;
    bool job_pending_ = false;
    std::vector<PleReadOp> job_ops_;
    std::exception_ptr job_err_;

    std::atomic<uint64_t> total_reads_{0};
    std::atomic<uint64_t> total_batches_{0};
    double last_wait_ms_ = 0.0;
    double total_wait_ms_ = 0.0;
};

} // namespace hf
