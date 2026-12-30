#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "prefix_hash.hpp"

namespace hf {

// L3 Cold Disk Spillover for PrefixRingCache (NVMe + OS Page Cache).
//
// Evicted protected KV chunks (22.5 MiB) and recurrent states (61.56 MiB) are written
// asynchronously by a single background thread using temp-file + atomic rename.
// On startup, init() scans existing files' headers to rebuild the in-memory index so
// cached multi-user sessions survive server restarts.
// Also stores per-prefix PHOTON-DSA FP16 GDN checkpoints on disk so 200K+ contexts do
// not bloat host heap RAM.
class PrefixDiskSpill {
public:
    static constexpr uint32_t KV_MAGIC      = 0x4E464B56u; // "NFKV"
    static constexpr uint32_t STATE_MAGIC   = 0x4E465354u; // "NFST"
    static constexpr uint32_t FORMAT_VER    = 2u;
    static constexpr uint32_t KV_LAYOUT_SHIFT = 1u;
    // Full 31-bit tag mask in bits [31:1] of flags (bit 0 = has_exact_mask) so
    // wider layout/format tags are never truncated.
    static constexpr uint32_t KV_LAYOUT_MASK  = 0x7FFFFFFFu;
    static constexpr int      MAX_HDR_TILES = 256;

    struct KvDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        uint64_t exact_mask[8] = {
            ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL
        };
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
        bool     has_exact_mask = false;
    };

    struct StateDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        int      comp_start = 0;
        int      comp_end = 0;
        int      n_tiles = 0;
        int      tiles[MAX_HDR_TILES] = {};
        int64_t  ple_last_ids[2] = {248044, 248044};
        bool     kv_has_exact_mask = false;
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
    };

    PrefixDiskSpill() = default;
    ~PrefixDiskSpill();

    PrefixDiskSpill(const PrefixDiskSpill&) = delete;
    PrefixDiskSpill& operator=(const PrefixDiskSpill&) = delete;

    // Initialize L3 directory and scan existing headers. Returns true if enabled.
    // `kv_layout_tag` identifies the KV byte layout (0=int8, 1=kvarn-k4v2, 2=kvarn-k4v4) so
    // files written under a different --kv-cache mode are never loaded into an incompatible layout.
    // `model_fp` identifies the model/tokenizer/decensor fingerprint so files from another model
    // revision or decensor config are never cross-loaded.
    bool init(const std::string& dir, size_t max_bytes, size_t kv_payload_bytes, size_t state_payload_bytes,
              uint32_t kv_layout_tag = 0, uint64_t model_fp = 0, bool scan_siblings = false,
              bool allow_variable_kv = false);
    void release();
    // Blocks until all queued writes finish. Returns true if enabled, not stopped,
    // and no write/directory-sync errors occurred since the previous flush()
    // (the return status is non-sticky across subsequent clean flushes).
    bool flush();
    void clear();

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    uint64_t model_fp() const noexcept { return model_fp_; }
    const std::string& dir() const { return dir_; }

    // Fast deterministic 64-bit payload checksum (zero external deps, identical layout on MSVC & GCC).
    static uint64_t compute_payload_checksum(const void* data, size_t bytes) noexcept;

    // Non-blocking async spill of a KV chunk or recurrent state from L2 pinned RAM.
    // Returns true if accepted into the write queue (or merged with an existing queued entry).
    bool enqueue_kv(Hash128 hash, const KvDiskMeta& meta, const void* payload, size_t payload_bytes);
    bool enqueue_state(Hash128 hash, const StateDiskMeta& meta, const void* payload, size_t payload_bytes);

    // Index queries (metadata only, no disk I/O).
    bool has_kv(Hash128 hash, KvDiskMeta* out_meta = nullptr) const;
    bool has_state(Hash128 hash, StateDiskMeta* out_meta = nullptr) const;

    // Synchronous read directly into a pinned L2 slot buffer (checks pending queue first).
    bool read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta = nullptr);
    // Variable-size KV read supporting compacted (NFKC) and raw payloads when allow_variable_kv is enabled.
    bool read_kv_var(Hash128 hash, std::vector<uint8_t>& out_payload, KvDiskMeta* out_meta = nullptr);
    bool read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta = nullptr);

    // Per-prefix PHOTON-DSA FP16 GDN checkpoints on L3 disk (keeps 200K+ heap usage ~0).
    bool write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes);
    bool read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes);
    void prune_gdn_ckpts_for_prefix(Hash128 root_hash);

    // Telemetry
    size_t num_kv_entries() const;
    size_t num_state_entries() const;
    uint64_t total_bytes() const { return total_bytes_.load(std::memory_order_relaxed); }
    uint64_t l3_kv_hits() const { return l3_kv_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_state_hits() const { return l3_state_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_spills() const { return l3_spills_.load(std::memory_order_relaxed); }
    uint64_t write_errors() const noexcept { return write_errors_.load(std::memory_order_relaxed); }
    bool last_write_ok() const noexcept { return !last_write_failed_.load(std::memory_order_relaxed); }
    std::string last_error() const;

private:
    friend struct PrefixDiskSpillTestAccess;

    struct DiskKvHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        uint32_t flags;
        uint64_t exact_mask[8];
        uint64_t payload_bytes;
        uint64_t payload_checksum;
        uint64_t model_fp;
    };

    struct DiskStateHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        int32_t  comp_start;
        int32_t  comp_end;
        int32_t  n_tiles;
        uint32_t flags;
        uint32_t reserved;
        int64_t  ple_last_ids[2];
        uint64_t payload_bytes;
        uint64_t payload_checksum;
        uint64_t model_fp;
        int32_t  tiles[MAX_HDR_TILES];
    };

    struct PendingWrite {
        bool is_state = false;
        Hash128 hash{};
        KvDiskMeta kv_meta{};
        StateDiskMeta st_meta{};
        std::vector<uint8_t> payload;
    };

    std::string kv_path(Hash128 h) const;
    std::string state_path(Hash128 h) const;
    std::string gdn_path(Hash128 root_h, int pos) const;
    void writer_loop();
    void write_one(const PendingWrite& pw);
    bool try_handle_bad_kv_locked(Hash128 hash, const std::string& path, uint64_t read_gen, bool unlink_file);
    bool try_handle_bad_state_locked(Hash128 hash, const std::string& path, uint64_t read_gen, bool unlink_file);
    bool has_pending_locked(bool is_state, Hash128 hash) const noexcept;
    void enforce_disk_budget_locked();
    void scan_existing();
    void scan_sibling_fp_dirs();
    void remove_foreign_file_locked(const std::string& path);
    void release_lock() noexcept;

    std::atomic<bool> enabled_{false};
    bool scan_siblings_ = false;
    bool allow_variable_kv_ = false;
    std::string dir_;
    std::string kv_dir_;
    std::string st_dir_;
    std::string gdn_dir_;
    size_t max_bytes_ = 0;
    uint32_t kv_layout_tag_ = 0;
    uint64_t model_fp_ = 0;
    size_t kv_payload_bytes_ = 0;
    size_t state_payload_bytes_ = 0;
    int lock_fd_ = -1;
    void* lock_handle_ = nullptr;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::condition_variable cv_space_;
    bool stop_ = false;
    bool writer_busy_ = false;
    std::thread writer_;

    static constexpr size_t MAX_PENDING_WRITES = 6;
    std::deque<PendingWrite> pending_;

    std::unordered_map<Hash128, KvDiskMeta, Hash128Hasher> kv_index_;
    std::unordered_map<Hash128, StateDiskMeta, Hash128Hasher> st_index_;
    std::unordered_map<Hash128, uint64_t, Hash128Hasher> kv_gen_;
    std::unordered_map<Hash128, uint64_t, Hash128Hasher> st_gen_;
    uint64_t next_gen_ = 1;
    struct ForeignFile {
        std::string path;
        std::string sib_lock_path; // non-empty for files discovered in sibling 16-hex fp dirs
        uint64_t file_bytes = 0;
        int64_t mtime_sec = 0;
    };
    std::unordered_map<std::string, uint64_t> gdn_files_; // path -> size
    std::vector<ForeignFile> foreign_files_; // other model_fp / layout files counted in budget
    uint64_t foreign_bytes_ = 0; // guarded by mtx_
    uint64_t errors_at_last_flush_ = 0; // guarded by mtx_

    uint64_t epoch_ = 0;
    std::atomic<uint64_t> total_bytes_{0};
    std::atomic<uint64_t> l3_kv_hits_{0};
    std::atomic<uint64_t> l3_state_hits_{0};
    std::atomic<uint64_t> l3_spills_{0};
    std::atomic<uint64_t> write_errors_{0};
    std::atomic<bool> last_write_failed_{false};
    std::string last_error_; // guarded by mtx_
};

} // namespace hf
