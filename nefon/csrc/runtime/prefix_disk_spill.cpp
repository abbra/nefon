#include "prefix_disk_spill.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include "win_compat.hpp"
#else
#include <sys/file.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>

namespace fs = std::filesystem;

#if defined(_WIN32)
// The spill writer is written against POSIX fd calls; map them to the MSVC CRT.
#define close _close
#define read  _read
#define write _write
#define unlink _unlink
#define fstat _fstat64
#define stat  _stat64

// _rename fails when the target exists; POSIX rename replaces it.
static int win_rename(const char* from, const char* to) {
    return ::MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
}
#define rename win_rename

static int win_pread(int fd, void* buf, size_t len, long long off) {
    if (_lseeki64(fd, off, SEEK_SET) < 0) return -1;
    return _read(fd, buf, static_cast<unsigned>(std::min<size_t>(len, 1u << 30)));
}
#define pread win_pread
#endif

namespace hf {

namespace {

// Opens a spill file with explicit binary mode on Windows: these files hold raw
// KV/state bytes and must never go through the CRT's text translation.
int spill_open(const std::string& path, int flags, int mode = 0) {
#if defined(_WIN32)
    return _open(path.c_str(), flags | _O_BINARY, mode);
#else
    return ::open(path.c_str(), flags, mode);
#endif
}

std::string hex128(Hash128 h) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        int64_t n;
#if defined(_WIN32)
        // _write takes an unsigned 32-bit count and returns int: clamp per call
        // (a 4 GiB-multiple remainder would otherwise narrow to 0 and spin).
        n = ::write(fd, p + done, static_cast<unsigned>(std::min<size_t>(len - done, 1u << 30)));
#else
        n = ::write(fd, p + done, len - done);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pread_all_fd(int fd, void* buf, size_t len, int64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        auto n = ::pread(fd, p + done, len - done, off + static_cast<int64_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static std::atomic<uint64_t> g_tmp_ctr{0};

unsigned long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(::_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t avalanche64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

bool fsync_fd_all(int fd) {
#if defined(_WIN32)
    return ::_commit(fd) == 0;
#else
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
#endif
}

bool fsync_parent_dir(const std::string& path, std::string* err_out = nullptr) {
#if !defined(_WIN32)
    const fs::path parent = fs::path(path).parent_path();
    if (parent.empty()) return true;
    int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) {
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: failed to open parent dir %s for fsync: %s\n",
                     parent.c_str(), std::strerror(err));
        if (err_out) *err_out = "open parent dir " + parent.string() + ": " + std::strerror(err);
        return false;
    }
    bool ok = true;
    while (::fsync(dfd) != 0) {
        if (errno == EINTR) continue;
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: fsync failed on parent dir %s: %s\n",
                     parent.c_str(), std::strerror(err));
        if (err_out) *err_out = "fsync parent dir " + parent.string() + ": " + std::strerror(err);
        ok = false;
        break;
    }
    if (::close(dfd) != 0) {
        const int err = errno;
        std::fprintf(stderr, "[PrefixSpill] Warning: close failed on parent dir %s: %s\n",
                     parent.c_str(), std::strerror(err));
        if (ok && err_out) *err_out = "close parent dir " + parent.string() + ": " + std::strerror(err);
        ok = false;
    }
    return ok;
#else
    (void)path;
    (void)err_out;
    return true;
#endif
}

bool unlink_spill_file(const std::string& path) {
    if (::unlink(path.c_str()) == 0) return true;
    if (errno == ENOENT) return true;
    std::fprintf(stderr, "[PrefixSpill] Warning: failed to unlink %s: %s\n",
                 path.c_str(), std::strerror(errno));
    return false;
}

bool is_temp_spill_file(const fs::path& p) {
    const std::string name = p.filename().string();
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) return true;
    return name.find(".tmp.") != std::string::npos;
}

bool is_16_hex_dirname(const std::string& name) noexcept {
    if (name.size() != 16) return false;
    for (char c : name) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

bool has_suffix(const std::string& s, const char* suffix) noexcept {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

struct SiblingLockGuard {
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool locked = false;

    SiblingLockGuard() = default;
    SiblingLockGuard(const SiblingLockGuard&) = delete;
    SiblingLockGuard& operator=(const SiblingLockGuard&) = delete;

    // Attempts to acquire a non-blocking exclusive lock if `lock_path` exists.
    // If `lock_path` does not exist, returns true (unlocked) with `locked == false`.
    bool try_lock_if_exists(const std::string& lock_path) {
        if (lock_path.empty()) return true;
#if defined(_WIN32)
        h = ::CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return true;
        OVERLAPPED ov{};
        if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
            ::CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
            return false;
        }
        locked = true;
        return true;
#else
        std::error_code ec;
        if (!fs::exists(lock_path, ec) || ec) return true;
        fd = ::open(lock_path.c_str(), O_RDWR);
        if (fd < 0) return true;
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        locked = true;
        return true;
#endif
    }

    ~SiblingLockGuard() {
#if defined(_WIN32)
        if (h != INVALID_HANDLE_VALUE) {
            if (locked) {
                OVERLAPPED ov{};
                (void)::UnlockFileEx(h, 0, 1, 0, &ov);
            }
            ::CloseHandle(h);
        }
#else
        if (fd >= 0) {
            if (locked) (void)::flock(fd, LOCK_UN);
            ::close(fd);
        }
#endif
    }
};

struct WriteFileResult {
    bool committed = false;
    bool dir_synced = false;
    std::string error;
};

WriteFileResult atomic_write_file(const std::string& final_path,
                                  const void* hdr, size_t hdr_bytes,
                                  const void* payload, size_t payload_bytes) {
    WriteFileResult res;
    const uint64_t seq = g_tmp_ctr.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);
    int fd = spill_open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        const int err = errno;
        res.error = "open " + tmp_path + ": " + std::strerror(err);
        return res;
    }
    bool ok = true;
    if (hdr && hdr_bytes > 0) {
        ok = write_all_fd(fd, hdr, hdr_bytes);
        if (!ok) res.error = "write header " + tmp_path + ": " + std::strerror(errno);
    }
    if (ok && payload && payload_bytes > 0) {
        ok = write_all_fd(fd, payload, payload_bytes);
        if (!ok) res.error = "write payload " + tmp_path + ": " + std::strerror(errno);
    }
    if (ok) {
        ok = fsync_fd_all(fd);
        if (!ok) res.error = "fsync " + tmp_path + ": " + std::strerror(errno);
    }
    if (::close(fd) != 0) {
        const int err = errno;
        if (ok) res.error = "close " + tmp_path + ": " + std::strerror(err);
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return res;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        const int err = errno;
        res.error = "rename " + tmp_path + " -> " + final_path + ": " + std::strerror(err);
        ::unlink(tmp_path.c_str());
        return res;
    }
    res.committed = true;
    std::string dir_err;
    res.dir_synced = fsync_parent_dir(final_path, &dir_err);
    if (!res.dir_synced) {
        res.error = std::move(dir_err);
    }
    return res;
}

} // namespace

uint64_t PrefixDiskSpill::compute_payload_checksum(const void* data, size_t bytes) noexcept {
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t P5 = 0x27D4EB2F165667C5ULL;

    static_assert(sizeof(DiskKvHeader) == 136, "DiskKvHeader layout changed");
    static_assert(offsetof(DiskKvHeader, flags) == 44, "DiskKvHeader::flags offset changed");
    static_assert(offsetof(DiskKvHeader, payload_bytes) == 112, "DiskKvHeader::payload_bytes offset changed");
    static_assert(offsetof(DiskKvHeader, payload_checksum) == 120, "DiskKvHeader::payload_checksum offset changed");
    static_assert(offsetof(DiskKvHeader, model_fp) == 128, "DiskKvHeader::model_fp offset changed");
    static_assert(sizeof(DiskStateHeader) == 1128, "DiskStateHeader layout changed");
    static_assert(offsetof(DiskStateHeader, flags) == 56, "DiskStateHeader::flags offset changed");
    static_assert(offsetof(DiskStateHeader, payload_bytes) == 80, "DiskStateHeader::payload_bytes offset changed");
    static_assert(offsetof(DiskStateHeader, payload_checksum) == 88, "DiskStateHeader::payload_checksum offset changed");
    static_assert(offsetof(DiskStateHeader, model_fp) == 96, "DiskStateHeader::model_fp offset changed");
    static_assert(offsetof(DiskStateHeader, tiles) == 104, "DiskStateHeader::tiles offset changed");

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = bytes;
    uint64_t h = 0;

    if (p && rem >= 32) {
        uint64_t v1 = P1 + P2;
        uint64_t v2 = P2;
        uint64_t v3 = 0;
        uint64_t v4 = 0ULL - P1;
        while (rem >= 32) {
            v1 = rotl64(v1 + load_le64(p + 0) * P2, 31) * P1;
            v2 = rotl64(v2 + load_le64(p + 8) * P2, 31) * P1;
            v3 = rotl64(v3 + load_le64(p + 16) * P2, 31) * P1;
            v4 = rotl64(v4 + load_le64(p + 24) * P2, 31) * P1;
            p += 32;
            rem -= 32;
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = (h ^ (rotl64(v1 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v2 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v3 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (rotl64(v4 * P2, 31) * P1)) * P1 + P4;
    } else {
        h = P5;
    }

    h += static_cast<uint64_t>(bytes);
    if (p) {
        while (rem >= 8) {
            const uint64_t k1 = rotl64(load_le64(p) * P2, 31) * P1;
            h = rotl64(h ^ k1, 27) * P1 + P4;
            p += 8;
            rem -= 8;
        }
        while (rem > 0) {
            h = rotl64(h ^ (static_cast<uint64_t>(*p++) * P5), 11) * P1;
            --rem;
        }
    }
    return avalanche64(h);
}

PrefixDiskSpill::~PrefixDiskSpill() {
    release();
}

void PrefixDiskSpill::release_lock() noexcept {
#if defined(_WIN32)
    if (lock_handle_) {
        HANDLE h = static_cast<HANDLE>(lock_handle_);
        OVERLAPPED ov{};
        (void)::UnlockFileEx(h, 0, 1, 0, &ov);
        (void)::CloseHandle(h);
        lock_handle_ = nullptr;
    }
    lock_fd_ = -1;
#else
    if (lock_fd_ >= 0) {
        (void)::flock(lock_fd_, LOCK_UN);
        (void)::close(lock_fd_);
        lock_fd_ = -1;
    }
    lock_handle_ = nullptr;
#endif
}

std::string PrefixDiskSpill::kv_path(Hash128 h) const {
    return kv_dir_ + "/" + hex128(h) + ".kv";
}

std::string PrefixDiskSpill::state_path(Hash128 h) const {
    return st_dir_ + "/" + hex128(h) + ".st";
}

std::string PrefixDiskSpill::gdn_path(Hash128 root_h, int pos) const {
    return gdn_dir_ + "/" + hex128(root_h) + "_" + std::to_string(pos) + ".f16";
}

bool PrefixDiskSpill::init(const std::string& dir, size_t max_bytes,
                           size_t kv_payload_bytes, size_t state_payload_bytes,
                           uint32_t kv_layout_tag, uint64_t model_fp, bool scan_siblings,
                           bool allow_variable_kv) {
    release();
    if (dir.empty() || max_bytes < (kv_payload_bytes + state_payload_bytes) * 2) {
        return false;
    }
    try {
        fs::create_directories(dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[PrefixSpill] Failed to create dir %s: %s\n", dir.c_str(), e.what());
        return false;
    }

    // Acquire exclusive non-blocking process lock before touching any spill files.
    const std::string lock_path = dir + "/.lock";
#if defined(_WIN32)
    HANDLE lh = ::CreateFileA(
        lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
        OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (lh == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[PrefixSpill] Failed to open lock file %s (err=%lu); disabling disk spill\n",
                     lock_path.c_str(), static_cast<unsigned long>(::GetLastError()));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    OVERLAPPED ov{};
    if (!::LockFileEx(lh, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
        const unsigned long err = static_cast<unsigned long>(::GetLastError());
        ::CloseHandle(lh);
        std::fprintf(stderr,
                     "[PrefixSpill] Spill directory %s is locked by another process (err=%lu); disabling disk spill\n",
                     dir.c_str(), err);
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    lock_handle_ = lh;
#else
    int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lfd < 0) {
        std::fprintf(stderr, "[PrefixSpill] Failed to open lock file %s: %s; disabling disk spill\n",
                     lock_path.c_str(), std::strerror(errno));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        ::close(lfd);
        std::fprintf(stderr,
                     "[PrefixSpill] Spill directory %s is locked by another process (%s); disabling disk spill\n",
                     dir.c_str(), std::strerror(err));
        enabled_.store(false, std::memory_order_release);
        return false;
    }
    lock_fd_ = lfd;
#endif

    kv_layout_tag_ = kv_layout_tag & KV_LAYOUT_MASK;
    model_fp_ = model_fp;
    try {
        kv_dir_  = dir + "/kv";
        st_dir_  = dir + "/st";
        gdn_dir_ = dir + "/gdn";
        fs::create_directories(kv_dir_);
        fs::create_directories(st_dir_);
        fs::create_directories(gdn_dir_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[PrefixSpill] Failed to create subdirs under %s: %s\n", dir.c_str(), e.what());
        release_lock();
        model_fp_ = 0;
        enabled_.store(false, std::memory_order_release);
        return false;
    }

    dir_ = dir;
    scan_siblings_ = scan_siblings;
    allow_variable_kv_ = allow_variable_kv;
    max_bytes_ = max_bytes;
    kv_payload_bytes_ = kv_payload_bytes;
    state_payload_bytes_ = state_payload_bytes;
    stop_ = false;
    write_errors_.store(0, std::memory_order_relaxed);
    last_write_failed_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        last_error_.clear();
        foreign_files_.clear();
        foreign_bytes_ = 0;
        errors_at_last_flush_ = 0;
    }

    scan_existing();
    writer_ = std::thread(&PrefixDiskSpill::writer_loop, this);
    enabled_.store(true, std::memory_order_release);

    std::fprintf(stderr,
                 "[PrefixSpill] L3 NVMe spillover ready at %s (fp=%016llx, budget=%.1f GiB, loaded %zu KV + %zu state, %.2f GiB on disk)\n",
                 dir_.c_str(),
                 static_cast<unsigned long long>(model_fp_),
                 static_cast<double>(max_bytes_) / static_cast<double>(1ULL << 30),
                 kv_index_.size(), st_index_.size(),
                 static_cast<double>(total_bytes_.load()) / static_cast<double>(1ULL << 30));
    return true;
}

void PrefixDiskSpill::release() {
    const bool was_enabled = enabled_.exchange(false, std::memory_order_acq_rel);
    if (was_enabled || writer_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        cv_space_.notify_all();
        if (writer_.joinable()) writer_.join();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            pending_.clear();
            kv_index_.clear();
            st_index_.clear();
            kv_gen_.clear();
            st_gen_.clear();
            gdn_files_.clear();
            foreign_files_.clear();
            foreign_bytes_ = 0;
            errors_at_last_flush_ = 0;
            total_bytes_.store(0);
            last_write_failed_.store(false, std::memory_order_relaxed);
            last_error_.clear();
        }
    }
    model_fp_ = 0;
    release_lock();
}

bool PrefixDiskSpill::flush() {
    if (!enabled()) return false;
    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&]() { return stop_ || (pending_.empty() && !writer_busy_); });
    // Detect any write/dir-sync error since the previous flush even if a later write succeeded.
    const uint64_t cur_errs = write_errors_.load(std::memory_order_relaxed);
    const bool ok = !stop_ && (cur_errs == errors_at_last_flush_);
    errors_at_last_flush_ = cur_errs;
    return ok;
}

std::string PrefixDiskSpill::last_error() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return last_error_;
}

void PrefixDiskSpill::clear() {
    if (!enabled()) return;
    flush();
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = kv_index_.begin(); it != kv_index_.end(); ) {
        if (unlink_spill_file(kv_path(it->first))) {
            const uint64_t sz = it->second.file_bytes;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = kv_index_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = st_index_.begin(); it != st_index_.end(); ) {
        if (unlink_spill_file(state_path(it->first))) {
            const uint64_t sz = it->second.file_bytes;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = st_index_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = gdn_files_.begin(); it != gdn_files_.end(); ) {
        if (unlink_spill_file(it->first)) {
            const uint64_t sz = it->second;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = gdn_files_.erase(it);
        } else {
            ++it;
        }
    }
    if (kv_index_.empty() && st_index_.empty() && gdn_files_.empty()) {
        // Preserve foreign_bytes_ when active maps are cleared.
        total_bytes_.store(foreign_bytes_, std::memory_order_relaxed);
    }
}

void PrefixDiskSpill::scan_existing() {
    std::error_code ec;
    uint64_t bytes = 0;

    // Scan KV chunks
    for (const auto& ent : fs::directory_iterator(kv_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (is_temp_spill_file(ent.path())) {
            (void)unlink_spill_file(p);
            continue;
        }
        int fd = spill_open(p, O_RDONLY);
        if (fd < 0) continue;
        DiskKvHeader hdr{};
        struct stat st{};
        const bool hdr_ok = (::fstat(fd, &st) == 0) &&
                            pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                            hdr.magic == KV_MAGIC &&
                            hdr.version == FORMAT_VER;
        if (!hdr_ok) {
            ::close(fd);
            (void)unlink_spill_file(p);
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_ || hdr.model_fp != model_fp_) {
            // Written under a different --kv-cache/state-format mode or model fingerprint;
            // keep intact unless over budget, but count its bytes so disk budget holds.
            const uint64_t fsz = static_cast<uint64_t>(st.st_size);
            const int64_t f_mtime = static_cast<int64_t>(st.st_mtime);
            ::close(fd);
            foreign_files_.push_back(ForeignFile{p, std::string{}, fsz, f_mtime});
            foreign_bytes_ += fsz;
            bytes += fsz;
            continue;
        }
        const bool size_match = allow_variable_kv_
            ? (hdr.payload_bytes > 0 && hdr.payload_bytes <= kv_payload_bytes_)
            : (hdr.payload_bytes == kv_payload_bytes_);
        const bool ok = size_match &&
                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + hdr.payload_bytes;
        ::close(fd);
        if (!ok) {
            (void)unlink_spill_file(p);
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        KvDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(m.exact_mask, hdr.exact_mask, sizeof(m.exact_mask));
        m.has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        kv_index_[h] = m;
        kv_gen_[h] = next_gen_++;
        bytes += m.file_bytes;
    }

    // Scan State files
    for (const auto& ent : fs::directory_iterator(st_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (is_temp_spill_file(ent.path())) {
            (void)unlink_spill_file(p);
            continue;
        }
        int fd = spill_open(p, O_RDONLY);
        if (fd < 0) continue;
        DiskStateHeader hdr{};
        struct stat st{};
        const bool hdr_ok = (::fstat(fd, &st) == 0) &&
                            pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                            hdr.magic == STATE_MAGIC &&
                            hdr.version == FORMAT_VER;
        if (!hdr_ok) {
            ::close(fd);
            (void)unlink_spill_file(p);
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_ || hdr.model_fp != model_fp_) {
            // Written under a different --kv-cache/state-format mode or model fingerprint;
            // keep intact unless over budget, but count its bytes so disk budget holds.
            const uint64_t fsz = static_cast<uint64_t>(st.st_size);
            const int64_t f_mtime = static_cast<int64_t>(st.st_mtime);
            ::close(fd);
            foreign_files_.push_back(ForeignFile{p, std::string{}, fsz, f_mtime});
            foreign_bytes_ += fsz;
            bytes += fsz;
            continue;
        }
        const bool ok = hdr.payload_bytes == state_payload_bytes_ &&
                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + state_payload_bytes_;
        ::close(fd);
        if (!ok) {
            (void)unlink_spill_file(p);
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        StateDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        m.comp_start = hdr.comp_start;
        m.comp_end = hdr.comp_end;
        m.n_tiles = std::clamp(hdr.n_tiles, 0, MAX_HDR_TILES);
        std::memcpy(m.tiles, hdr.tiles, static_cast<size_t>(m.n_tiles) * sizeof(int));
        m.ple_last_ids[0] = hdr.ple_last_ids[0];
        m.ple_last_ids[1] = hdr.ple_last_ids[1];
        m.kv_has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        st_index_[h] = m;
        st_gen_[h] = next_gen_++;
        bytes += m.file_bytes;
    }

    // Prune stale pre-restart GDN checkpoints: engine bucket metadata starts empty on boot,
    // so orphaned .f16 files would otherwise permanently eat into the L3 KV/state disk budget.
    for (const auto& ent : fs::directory_iterator(gdn_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        (void)unlink_spill_file(ent.path().string());
    }

    if (scan_siblings_) {
        scan_sibling_fp_dirs();
    }
    std::sort(foreign_files_.begin(), foreign_files_.end(),
              [](const ForeignFile& a, const ForeignFile& b) {
                  return a.mtime_sec < b.mtime_sec;
              });
    uint64_t total = bytes;
    // Account for any sibling foreign bytes appended by scan_sibling_fp_dirs().
    uint64_t active_sum = 0;
    for (const auto& kv : kv_index_) active_sum += kv.second.file_bytes;
    for (const auto& st : st_index_) active_sum += st.second.file_bytes;
    total = active_sum + foreign_bytes_;
    total_bytes_.store(total);
    enforce_disk_budget_locked();
}

void PrefixDiskSpill::scan_sibling_fp_dirs() {
    std::error_code ec;
    const fs::path cur_dir = fs::path(dir_);
    const fs::path parent = cur_dir.parent_path();
    if (parent.empty() || !fs::exists(parent, ec) || ec) return;
    const fs::path cur_canon = fs::weakly_canonical(cur_dir, ec);
    if (ec) return;

    for (const auto& ent : fs::directory_iterator(parent, ec)) {
        if (ec || !ent.is_directory(ec)) continue;
        std::error_code cec;
        const fs::path sib = ent.path();
        // Only inspect canonical 16-lowercase-hex model fingerprint directories.
        if (!is_16_hex_dirname(sib.filename().string())) continue;
        if (fs::weakly_canonical(sib, cec) == cur_canon || cec) continue;

        // Respect active .lock files on sibling fingerprint dirs (never touch live sibling dirs!).
        const std::string sib_lock = (sib / ".lock").string();
        {
            SiblingLockGuard guard;
            if (!guard.try_lock_if_exists(sib_lock)) continue;
            for (const char* sub : {"kv", "st"}) {
                const bool is_st = (std::strcmp(sub, "st") == 0);
                const char* expected_ext = is_st ? ".st" : ".kv";
                const fs::path sd = sib / sub;
                std::error_code sec;
                if (!fs::exists(sd, sec) || sec || !fs::is_directory(sd, sec)) continue;
                for (const auto& fe : fs::directory_iterator(sd, sec)) {
                    if (sec || !fe.is_regular_file(sec)) continue;
                    if (is_temp_spill_file(fe.path())) continue;
                    const std::string fname = fe.path().filename().string();
                    if (!has_suffix(fname, expected_ext)) continue;
                    const std::string p = fe.path().string();
                    int fd = spill_open(p, O_RDONLY);
                    if (fd < 0) continue;
                    struct stat st{};
                    bool valid_hdr = false;
                    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                        if (is_st) {
                            DiskStateHeader hdr{};
                            valid_hdr = pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                                        hdr.magic == STATE_MAGIC &&
                                        hdr.version == FORMAT_VER &&
                                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + hdr.payload_bytes;
                        } else {
                            DiskKvHeader hdr{};
                            valid_hdr = pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                                        hdr.magic == KV_MAGIC &&
                                        hdr.version == FORMAT_VER &&
                                        static_cast<uint64_t>(st.st_size) == sizeof(hdr) + hdr.payload_bytes;
                        }
                    }
                    ::close(fd);
                    if (!valid_hdr) continue;
                    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
                    foreign_files_.push_back(ForeignFile{p, sib_lock, fsz, static_cast<int64_t>(st.st_mtime)});
                    foreign_bytes_ += fsz;
                }
            }
        }
    }
}

void PrefixDiskSpill::remove_foreign_file_locked(const std::string& path) {
    for (auto it = foreign_files_.begin(); it != foreign_files_.end(); ) {
        if (it->path == path) {
            const uint64_t sz = it->file_bytes;
            foreign_bytes_ = (foreign_bytes_ > sz) ? (foreign_bytes_ - sz) : 0;
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = foreign_files_.erase(it);
        } else {
            ++it;
        }
    }
}

bool PrefixDiskSpill::enqueue_kv(Hash128 hash, const KvDiskMeta& meta,
                                 const void* payload, size_t payload_bytes) {
    const bool valid_sz = allow_variable_kv_
        ? (payload_bytes > 0 && payload_bytes <= kv_payload_bytes_)
        : (payload_bytes == kv_payload_bytes_);
    if (!enabled() || !payload || !valid_sz) return false;
    std::unique_lock<std::mutex> lk(mtx_);
    if (stop_) return false;
    // Update newest queued duplicate if not currently being written by writer_loop (index 0 when writer_busy_)
    const size_t start_idx = writer_busy_ ? 1 : 0;
    for (size_t i = pending_.size(); i > start_idx; --i) {
        auto& pw = pending_[i - 1];
        if (!pw.is_state && pw.hash == hash) {
            pw.kv_meta = meta;
            pw.kv_meta.last_epoch = ++epoch_;
            pw.kv_meta.file_bytes = sizeof(DiskKvHeader) + payload_bytes;
            pw.payload.resize(payload_bytes);
            std::memcpy(pw.payload.data(), payload, payload_bytes);
            return true;
        }
    }
    // Backpressure instead of dropping chunks during a burst eviction (e.g. 100 chunks from a 200K user),
    // so an evicted chain never loses a middle link while keeping staging RAM bounded to MAX_PENDING_WRITES.
    cv_space_.wait(lk, [&]() { return stop_ || pending_.size() < MAX_PENDING_WRITES; });
    if (stop_) return false;
    PendingWrite pw;
    pw.is_state = false;
    pw.hash = hash;
    pw.kv_meta = meta;
    pw.kv_meta.last_epoch = ++epoch_;
    pw.kv_meta.file_bytes = sizeof(DiskKvHeader) + payload_bytes;
    pw.payload.resize(payload_bytes);
    std::memcpy(pw.payload.data(), payload, payload_bytes);
    pending_.push_back(std::move(pw));
    cv_.notify_one();
    return true;
}

bool PrefixDiskSpill::enqueue_state(Hash128 hash, const StateDiskMeta& meta,
                                    const void* payload, size_t payload_bytes) {
    if (!enabled() || !payload || payload_bytes != state_payload_bytes_) return false;
    std::unique_lock<std::mutex> lk(mtx_);
    if (stop_) return false;
    const size_t start_idx = writer_busy_ ? 1 : 0;
    for (size_t i = pending_.size(); i > start_idx; --i) {
        auto& pw = pending_[i - 1];
        if (pw.is_state && pw.hash == hash) {
            pw.st_meta = meta;
            pw.st_meta.last_epoch = ++epoch_;
            pw.st_meta.file_bytes = sizeof(DiskStateHeader) + payload_bytes;
            std::memcpy(pw.payload.data(), payload, payload_bytes);
            return true;
        }
    }
    cv_space_.wait(lk, [&]() { return stop_ || pending_.size() < MAX_PENDING_WRITES; });
    if (stop_) return false;
    PendingWrite pw;
    pw.is_state = true;
    pw.hash = hash;
    pw.st_meta = meta;
    pw.st_meta.last_epoch = ++epoch_;
    pw.st_meta.file_bytes = sizeof(DiskStateHeader) + payload_bytes;
    pw.payload.resize(payload_bytes);
    std::memcpy(pw.payload.data(), payload, payload_bytes);
    pending_.push_back(std::move(pw));
    cv_.notify_one();
    return true;
}

void PrefixDiskSpill::writer_loop() {
    while (true) {
        const PendingWrite* pw_ptr = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
            if (stop_ && pending_.empty()) return;
            pw_ptr = &pending_.front();
            writer_busy_ = true;
        }
        // std::deque::push_back does not invalidate references to existing elements,
        // and only writer_loop calls pop_front(), so *pw_ptr stays alive and visible
        // to concurrent has_kv/read_kv lookups until write_one finishes and indexes it.
        write_one(*pw_ptr);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            pending_.pop_front();
            writer_busy_ = false;
            cv_space_.notify_all();
            if (pending_.empty()) cv_done_.notify_all();
        }
    }
}

void PrefixDiskSpill::write_one(const PendingWrite& pw) {
    if (!pw.is_state) {
        DiskKvHeader hdr{};
        hdr.magic = KV_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.kv_meta.parent_hash.hi;
        hdr.parent_lo = pw.kv_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.kv_meta.prefix_tokens;
        hdr.flags = (pw.kv_meta.has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        std::memcpy(hdr.exact_mask, pw.kv_meta.exact_mask, sizeof(hdr.exact_mask));
        hdr.payload_bytes = pw.payload.size();
        hdr.payload_checksum = compute_payload_checksum(pw.payload.data(), pw.payload.size());
        hdr.model_fp = model_fp_;

        const std::string path = kv_path(pw.hash);
        const WriteFileResult wres = atomic_write_file(
            path, &hdr, sizeof(hdr), pw.payload.data(), pw.payload.size());
        if (!wres.committed) {
            write_errors_.fetch_add(1, std::memory_order_relaxed);
            last_write_failed_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "[PrefixSpill] Error: failed to persist KV %s: %s\n",
                         path.c_str(), wres.error.c_str());
            std::lock_guard<std::mutex> lk(mtx_);
            last_error_ = wres.error;
        } else {
            if (!wres.dir_synced) {
                write_errors_.fetch_add(1, std::memory_order_relaxed);
                last_write_failed_.store(true, std::memory_order_relaxed);
            } else {
                last_write_failed_.store(false, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (!wres.dir_synced) {
                last_error_ = wres.error;
            }
            // Drop matching foreign file entry if committing overwrites it.
            remove_foreign_file_locked(path);
            auto it = kv_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + pw.payload.size();
            if (it == kv_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            } else {
                const uint64_t old_sz = it->second.file_bytes;
                if (new_sz != old_sz) {
                    const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                    total_bytes_.store((cur > old_sz ? cur - old_sz : 0) + new_sz, std::memory_order_relaxed);
                }
            }
            KvDiskMeta m = pw.kv_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            kv_index_[pw.hash] = m;
            kv_gen_[pw.hash] = next_gen_++;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            enforce_disk_budget_locked();
        }
    } else {
        DiskStateHeader hdr{};
        hdr.magic = STATE_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.st_meta.parent_hash.hi;
        hdr.parent_lo = pw.st_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.st_meta.prefix_tokens;
        hdr.comp_start = pw.st_meta.comp_start;
        hdr.comp_end = pw.st_meta.comp_end;
        hdr.n_tiles = std::clamp(pw.st_meta.n_tiles, 0, MAX_HDR_TILES);
        hdr.flags = (pw.st_meta.kv_has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        hdr.ple_last_ids[0] = pw.st_meta.ple_last_ids[0];
        hdr.ple_last_ids[1] = pw.st_meta.ple_last_ids[1];
        hdr.payload_bytes = pw.payload.size();
        hdr.payload_checksum = compute_payload_checksum(pw.payload.data(), pw.payload.size());
        hdr.model_fp = model_fp_;
        std::memcpy(hdr.tiles, pw.st_meta.tiles, static_cast<size_t>(hdr.n_tiles) * sizeof(int));

        const std::string path = state_path(pw.hash);
        const WriteFileResult wres = atomic_write_file(
            path, &hdr, sizeof(hdr), pw.payload.data(), pw.payload.size());
        if (!wres.committed) {
            write_errors_.fetch_add(1, std::memory_order_relaxed);
            last_write_failed_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "[PrefixSpill] Error: failed to persist state %s: %s\n",
                         path.c_str(), wres.error.c_str());
            std::lock_guard<std::mutex> lk(mtx_);
            last_error_ = wres.error;
        } else {
            if (!wres.dir_synced) {
                write_errors_.fetch_add(1, std::memory_order_relaxed);
                last_write_failed_.store(true, std::memory_order_relaxed);
            } else {
                last_write_failed_.store(false, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (!wres.dir_synced) {
                last_error_ = wres.error;
            }
            // Drop matching foreign file entry if committing overwrites it.
            remove_foreign_file_locked(path);
            auto it = st_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + pw.payload.size();
            if (it == st_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            } else {
                const uint64_t old_sz = it->second.file_bytes;
                if (new_sz != old_sz) {
                    const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                    total_bytes_.store((cur > old_sz ? cur - old_sz : 0) + new_sz, std::memory_order_relaxed);
                }
            }
            StateDiskMeta m = pw.st_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            st_index_[pw.hash] = m;
            st_gen_[pw.hash] = next_gen_++;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            enforce_disk_budget_locked();
        }
    }
}

void PrefixDiskSpill::enforce_disk_budget_locked() {
    // Collect oldest foreign-model/other-layout files first when over budget.
    size_t foreign_skip = 0;
    while (total_bytes_.load(std::memory_order_relaxed) > max_bytes_ &&
           foreign_skip < foreign_files_.size()) {
        const ForeignFile ff = foreign_files_[foreign_skip];
        // Re-check and hold sibling .lock immediately before deleting a sibling foreign file.
        SiblingLockGuard guard;
        if (!ff.sib_lock_path.empty() && !guard.try_lock_if_exists(ff.sib_lock_path)) {
            ++foreign_skip;
            continue;
        }
        if (unlink_spill_file(ff.path)) {
            foreign_bytes_ = (foreign_bytes_ > ff.file_bytes) ? (foreign_bytes_ - ff.file_bytes) : 0;
            foreign_files_.erase(foreign_files_.begin() + static_cast<ptrdiff_t>(foreign_skip));
            const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > ff.file_bytes ? cur - ff.file_bytes : 0, std::memory_order_relaxed);
        } else {
            ++foreign_skip;
        }
    }
    std::vector<std::pair<bool, Hash128>> failed_evictions;
    auto is_skipped = [&](bool is_st, Hash128 h) {
        for (const auto& fe : failed_evictions) {
            if (fe.first == is_st && fe.second == h) return true;
        }
        return false;
    };
    while (total_bytes_.load(std::memory_order_relaxed) > max_bytes_) {
        // Evict oldest LRU entry across KV and State files
        bool found_st = false;
        Hash128 best_h{};
        uint64_t best_ep = UINT64_MAX;
        for (const auto& kv : kv_index_) {
            if (kv.second.last_epoch < best_ep && !is_skipped(false, kv.first)) {
                best_ep = kv.second.last_epoch;
                best_h = kv.first;
                found_st = false;
            }
        }
        for (const auto& st : st_index_) {
            if (st.second.last_epoch < best_ep && !is_skipped(true, st.first)) {
                best_ep = st.second.last_epoch;
                best_h = st.first;
                found_st = true;
            }
        }
        if (best_ep == UINT64_MAX) break;
        if (found_st) {
            auto it = st_index_.find(best_h);
            uint64_t sz = it->second.file_bytes;
            if (unlink_spill_file(state_path(best_h))) {
                st_index_.erase(it);
                uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            } else {
                failed_evictions.emplace_back(true, best_h);
            }
        } else {
            auto it = kv_index_.find(best_h);
            uint64_t sz = it->second.file_bytes;
            if (unlink_spill_file(kv_path(best_h))) {
                kv_index_.erase(it);
                uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            } else {
                failed_evictions.emplace_back(false, best_h);
            }
        }
    }
}

bool PrefixDiskSpill::has_pending_locked(bool is_state, Hash128 hash) const noexcept {
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (it->is_state == is_state && it->hash == hash) return true;
    }
    return false;
}

bool PrefixDiskSpill::try_handle_bad_kv_locked(Hash128 hash, const std::string& path,
                                               uint64_t read_gen, bool unlink_file) {
    if (has_pending_locked(/*is_state=*/false, hash)) return false;
    auto it = kv_index_.find(hash);
    if (it == kv_index_.end()) return false;
    auto git = kv_gen_.find(hash);
    const uint64_t cur_gen = (git != kv_gen_.end()) ? git->second : 0;
    if (cur_gen != read_gen) return false;
    bool unlinked = false;
    if (unlink_file) {
        unlinked = unlink_spill_file(path);
    }
    if (unlinked) {
        const uint64_t sz = it->second.file_bytes;
        const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
        total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
    }
    kv_index_.erase(it);
    return true;
}

bool PrefixDiskSpill::try_handle_bad_state_locked(Hash128 hash, const std::string& path,
                                                  uint64_t read_gen, bool unlink_file) {
    if (has_pending_locked(/*is_state=*/true, hash)) return false;
    auto it = st_index_.find(hash);
    if (it == st_index_.end()) return false;
    auto git = st_gen_.find(hash);
    const uint64_t cur_gen = (git != st_gen_.end()) ? git->second : 0;
    if (cur_gen != read_gen) return false;
    bool unlinked = false;
    if (unlink_file) {
        unlinked = unlink_spill_file(path);
    }
    if (unlinked) {
        const uint64_t sz = it->second.file_bytes;
        const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
        total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
    }
    st_index_.erase(it);
    return true;
}

bool PrefixDiskSpill::has_kv(Hash128 hash, KvDiskMeta* out_meta) const {
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (!it->is_state && it->hash == hash) {
            if (out_meta) *out_meta = it->kv_meta;
            return true;
        }
    }
    auto it = kv_index_.find(hash);
    if (it == kv_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::has_state(Hash128 hash, StateDiskMeta* out_meta) const {
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
        if (it->is_state && it->hash == hash) {
            if (out_meta) *out_meta = it->st_meta;
            return true;
        }
    }
    auto it = st_index_.find(hash);
    if (it == st_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta) {
    if (!enabled() || !dst_payload || payload_bytes != kv_payload_bytes_) return false;
    uint64_t read_epoch = 0;
    uint64_t read_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (!it->is_state && it->hash == hash) {
                if (it->payload.size() != payload_bytes) return false;
                std::memcpy(dst_payload, it->payload.data(), payload_bytes);
                if (out_meta) *out_meta = it->kv_meta;
                l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = kv_index_.find(hash);
        if (it == kv_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        read_epoch = it->second.last_epoch;
        auto git = kv_gen_.find(hash);
        read_gen = (git != kv_gen_.end()) ? git->second : 0;
    }

    const std::string path = kv_path(hash);
    int fd = spill_open(path, O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_pending_locked(/*is_state=*/false, hash)) {
            auto it = kv_index_.find(hash);
            auto git = kv_gen_.find(hash);
            const uint64_t cur_gen = (git != kv_gen_.end()) ? git->second : 0;
            if (it != kv_index_.end() && cur_gen == read_gen) {
                const uint64_t sz = it->second.file_bytes;
                const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                kv_index_.erase(it);
            }
        }
        return false;
    }
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
    DiskKvHeader hdr{};
    const bool hdr_read = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
    const bool hdr_base_ok = stat_ok && hdr_read &&
                             hdr.magic == KV_MAGIC &&
                             hdr.version == FORMAT_VER &&
                             hdr.hash_hi == hash.hi &&
                             hdr.hash_lo == hash.lo &&
                             hdr.payload_bytes == payload_bytes;
    const bool foreign_scope = hdr_base_ok &&
                               ((((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) != kv_layout_tag_) ||
                                (hdr.model_fp != model_fp_));
    const bool size_ok = hdr_base_ok &&
                         (static_cast<uint64_t>(st.st_size) == sizeof(DiskKvHeader) + payload_bytes);
    const bool hdr_struct_ok = hdr_base_ok && size_ok;
    bool payload_ok = false;
    if (hdr_struct_ok && !foreign_scope) {
        payload_ok = pread_all_fd(fd, dst_payload, payload_bytes, static_cast<int64_t>(sizeof(DiskKvHeader))) &&
                     compute_payload_checksum(dst_payload, payload_bytes) == hdr.payload_checksum;
    }
    ::close(fd);
    if (!hdr_struct_ok || foreign_scope || !payload_ok) {
        if (!foreign_scope) {
            std::fprintf(stderr,
                         "[PrefixSpill] Rejecting corrupted KV spill file %s (hdr_ok=%d payload_ok=%d)\n",
                         path.c_str(), hdr_struct_ok ? 1 : 0, payload_ok ? 1 : 0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        (void)try_handle_bad_kv_locked(hash, path, read_gen, /*unlink_file=*/!foreign_scope);
        return false;
    }
    if (out_meta) {
        KvDiskMeta verified{};
        verified.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        verified.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(verified.exact_mask, hdr.exact_mask, sizeof(verified.exact_mask));
        verified.has_exact_mask = (hdr.flags & 1u) != 0;
        verified.last_epoch = read_epoch;
        verified.file_bytes = static_cast<uint64_t>(st.st_size);
        *out_meta = verified;
    }
    l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::read_kv_var(Hash128 hash, std::vector<uint8_t>& out_payload, KvDiskMeta* out_meta) {
    if (!enabled()) return false;
    uint64_t read_epoch = 0;
    uint64_t read_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (!it->is_state && it->hash == hash) {
                out_payload = it->payload;
                if (out_meta) *out_meta = it->kv_meta;
                l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = kv_index_.find(hash);
        if (it == kv_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        read_epoch = it->second.last_epoch;
        auto git = kv_gen_.find(hash);
        read_gen = (git != kv_gen_.end()) ? git->second : 0;
    }

    const std::string path = kv_path(hash);
    int fd = spill_open(path, O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_pending_locked(/*is_state=*/false, hash)) {
            auto it = kv_index_.find(hash);
            auto git = kv_gen_.find(hash);
            const uint64_t cur_gen = (git != kv_gen_.end()) ? git->second : 0;
            if (it != kv_index_.end() && cur_gen == read_gen) {
                const uint64_t sz = it->second.file_bytes;
                const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                kv_index_.erase(it);
            }
        }
        return false;
    }
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
    DiskKvHeader hdr{};
    const bool hdr_read = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
    const bool size_valid = allow_variable_kv_
        ? (hdr.payload_bytes > 0 && hdr.payload_bytes <= kv_payload_bytes_)
        : (hdr.payload_bytes == kv_payload_bytes_);
    const bool hdr_base_ok = stat_ok && hdr_read &&
                             hdr.magic == KV_MAGIC &&
                             hdr.version == FORMAT_VER &&
                             hdr.hash_hi == hash.hi &&
                             hdr.hash_lo == hash.lo &&
                             size_valid;
    const bool foreign_scope = hdr_base_ok &&
                               ((((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) != kv_layout_tag_) ||
                                (hdr.model_fp != model_fp_));
    const bool size_ok = hdr_base_ok &&
                         (static_cast<uint64_t>(st.st_size) == sizeof(DiskKvHeader) + hdr.payload_bytes);
    const bool hdr_struct_ok = hdr_base_ok && size_ok;
    bool payload_ok = false;
    if (hdr_struct_ok && !foreign_scope) {
        out_payload.resize(static_cast<size_t>(hdr.payload_bytes));
        payload_ok = pread_all_fd(fd, out_payload.data(), out_payload.size(), static_cast<int64_t>(sizeof(DiskKvHeader))) &&
                     compute_payload_checksum(out_payload.data(), out_payload.size()) == hdr.payload_checksum;
    }
    ::close(fd);
    if (!hdr_struct_ok || foreign_scope || !payload_ok) {
        out_payload.clear();
        if (!foreign_scope) {
            std::fprintf(stderr,
                         "[PrefixSpill] Rejecting corrupted KV spill file %s (hdr_ok=%d payload_ok=%d)\n",
                         path.c_str(), hdr_struct_ok ? 1 : 0, payload_ok ? 1 : 0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        (void)try_handle_bad_kv_locked(hash, path, read_gen, /*unlink_file=*/!foreign_scope);
        return false;
    }
    if (out_meta) {
        KvDiskMeta verified{};
        verified.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        verified.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(verified.exact_mask, hdr.exact_mask, sizeof(verified.exact_mask));
        verified.has_exact_mask = (hdr.flags & 1u) != 0;
        verified.last_epoch = read_epoch;
        verified.file_bytes = static_cast<uint64_t>(st.st_size);
        *out_meta = verified;
    }
    l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta) {
    if (!enabled() || !dst_payload || payload_bytes != state_payload_bytes_) return false;
    uint64_t read_epoch = 0;
    uint64_t read_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (it->is_state && it->hash == hash) {
                if (it->payload.size() != payload_bytes) return false;
                std::memcpy(dst_payload, it->payload.data(), payload_bytes);
                if (out_meta) *out_meta = it->st_meta;
                l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = st_index_.find(hash);
        if (it == st_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        read_epoch = it->second.last_epoch;
        auto git = st_gen_.find(hash);
        read_gen = (git != st_gen_.end()) ? git->second : 0;
    }

    const std::string path = state_path(hash);
    int fd = spill_open(path, O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_pending_locked(/*is_state=*/true, hash)) {
            auto it = st_index_.find(hash);
            auto git = st_gen_.find(hash);
            const uint64_t cur_gen = (git != st_gen_.end()) ? git->second : 0;
            if (it != st_index_.end() && cur_gen == read_gen) {
                const uint64_t sz = it->second.file_bytes;
                const uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                st_index_.erase(it);
            }
        }
        return false;
    }
    struct stat st{};
    const bool stat_ok = (::fstat(fd, &st) == 0);
    DiskStateHeader hdr{};
    const bool hdr_read = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
    const bool hdr_base_ok = stat_ok && hdr_read &&
                             hdr.magic == STATE_MAGIC &&
                             hdr.version == FORMAT_VER &&
                             hdr.hash_hi == hash.hi &&
                             hdr.hash_lo == hash.lo &&
                             hdr.payload_bytes == payload_bytes;
    const bool foreign_scope = hdr_base_ok &&
                               ((((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) != kv_layout_tag_) ||
                                (hdr.model_fp != model_fp_));
    const bool size_ok = hdr_base_ok &&
                         (static_cast<uint64_t>(st.st_size) == sizeof(DiskStateHeader) + payload_bytes);
    const bool hdr_struct_ok = hdr_base_ok && size_ok;
    bool payload_ok = false;
    if (hdr_struct_ok && !foreign_scope) {
        payload_ok = pread_all_fd(fd, dst_payload, payload_bytes, static_cast<int64_t>(sizeof(DiskStateHeader))) &&
                     compute_payload_checksum(dst_payload, payload_bytes) == hdr.payload_checksum;
    }
    ::close(fd);
    if (!hdr_struct_ok || foreign_scope || !payload_ok) {
        if (!foreign_scope) {
            std::fprintf(stderr,
                         "[PrefixSpill] Rejecting corrupted state spill file %s (hdr_ok=%d payload_ok=%d)\n",
                         path.c_str(), hdr_struct_ok ? 1 : 0, payload_ok ? 1 : 0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        (void)try_handle_bad_state_locked(hash, path, read_gen, /*unlink_file=*/!foreign_scope);
        return false;
    }
    if (out_meta) {
        StateDiskMeta verified{};
        verified.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        verified.prefix_tokens = hdr.prefix_tokens;
        verified.comp_start = hdr.comp_start;
        verified.comp_end = hdr.comp_end;
        verified.n_tiles = std::clamp(hdr.n_tiles, 0, MAX_HDR_TILES);
        std::memcpy(verified.tiles, hdr.tiles, static_cast<size_t>(verified.n_tiles) * sizeof(int));
        verified.ple_last_ids[0] = hdr.ple_last_ids[0];
        verified.ple_last_ids[1] = hdr.ple_last_ids[1];
        verified.kv_has_exact_mask = (hdr.flags & 1u) != 0;
        verified.last_epoch = read_epoch;
        verified.file_bytes = static_cast<uint64_t>(st.st_size);
        *out_meta = verified;
    }
    l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes) {
    if (!enabled() || !f16_data || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    const WriteFileResult wres = atomic_write_file(p, nullptr, 0, f16_data, bytes);
    if (!wres.committed) {
        write_errors_.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[PrefixSpill] Error: failed to persist GDN ckpt %s: %s\n",
                     p.c_str(), wres.error.c_str());
        std::lock_guard<std::mutex> lk(mtx_);
        last_error_ = wres.error;
        return false;
    }
    if (!wres.dir_synced) {
        write_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lk(mtx_);
    if (!wres.dir_synced) {
        last_error_ = wres.error;
    }
    auto it = gdn_files_.find(p);
    if (it == gdn_files_.end()) {
        gdn_files_[p] = bytes;
        total_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        enforce_disk_budget_locked();
    }
    return true;
}

bool PrefixDiskSpill::read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes) {
    if (!enabled() || !dst_f16 || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    int fd = spill_open(p, O_RDONLY);
    if (fd < 0) return false;
    bool ok = pread_all_fd(fd, dst_f16, bytes, 0);
    ::close(fd);
    return ok;
}

void PrefixDiskSpill::prune_gdn_ckpts_for_prefix(Hash128 root_hash) {
    if (!enabled()) return;
    const std::string prefix = gdn_dir_ + "/" + hex128(root_hash) + "_";
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = gdn_files_.begin(); it != gdn_files_.end(); ) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) {
            if (unlink_spill_file(it->first)) {
                uint64_t sz = it->second;
                uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
                total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
                it = gdn_files_.erase(it);
            } else {
                ++it;
            }
        } else {
            ++it;
        }
    }
}

size_t PrefixDiskSpill::num_kv_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return kv_index_.size();
}

size_t PrefixDiskSpill::num_state_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return st_index_.size();
}

} // namespace hf
