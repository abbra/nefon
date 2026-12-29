// CPU unit tests + optional throughput check for PrefixDiskSpill (L3 NVMe spillover).
//
// Verifies:
//   1. Async KV + state spill, zero-race pending read, and bit-exact disk round-trip.
//   2. Per-chunk 64-byte exact_mask and ple_last_ids persistence in headers.
//   3. Restart persistence: a freshly constructed PrefixDiskSpill scans headers and recovers entries.
//   4. Disk budget LRU enforcement (evicts oldest files when max_bytes is exceeded).
//   5. Per-prefix PHOTON-DSA FP16 GDN checkpoint write/read/prune.
//
// usage: test_prefix_disk_spill [--dir <path>]   Exit code: 0 = passed, 1 = failed.

#include "prefix_disk_spill.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <vector>

using namespace hf;
namespace fs = std::filesystem;

namespace hf {
struct PrefixDiskSpillTestAccess {
    static void push_dup_pair_kv(PrefixDiskSpill& sp, Hash128 h,
                                 const PrefixDiskSpill::KvDiskMeta& meta_old,
                                 const std::vector<uint8_t>& payload_old,
                                 const PrefixDiskSpill::KvDiskMeta& meta_new,
                                 const std::vector<uint8_t>& payload_new) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        PrefixDiskSpill::PendingWrite pw1;
        pw1.is_state = false;
        pw1.hash = h;
        pw1.kv_meta = meta_old;
        pw1.payload = payload_old;
        sp.pending_.push_back(std::move(pw1));

        PrefixDiskSpill::PendingWrite pw2;
        pw2.is_state = false;
        pw2.hash = h;
        pw2.kv_meta = meta_new;
        pw2.payload = payload_new;
        sp.pending_.push_back(std::move(pw2));
    }

    static void push_dup_pair_state(PrefixDiskSpill& sp, Hash128 h,
                                    const PrefixDiskSpill::StateDiskMeta& meta_old,
                                    const std::vector<uint8_t>& payload_old,
                                    const PrefixDiskSpill::StateDiskMeta& meta_new,
                                    const std::vector<uint8_t>& payload_new) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        PrefixDiskSpill::PendingWrite pw1;
        pw1.is_state = true;
        pw1.hash = h;
        pw1.st_meta = meta_old;
        pw1.payload = payload_old;
        sp.pending_.push_back(std::move(pw1));

        PrefixDiskSpill::PendingWrite pw2;
        pw2.is_state = true;
        pw2.hash = h;
        pw2.st_meta = meta_new;
        pw2.payload = payload_new;
        sp.pending_.push_back(std::move(pw2));
    }

    static uint64_t kv_gen(PrefixDiskSpill& sp, Hash128 h) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        auto it = sp.kv_gen_.find(h);
        return it != sp.kv_gen_.end() ? it->second : 0;
    }

    static uint64_t st_gen(PrefixDiskSpill& sp, Hash128 h) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        auto it = sp.st_gen_.find(h);
        return it != sp.st_gen_.end() ? it->second : 0;
    }

    static bool try_handle_bad_kv(PrefixDiskSpill& sp, Hash128 h, const std::string& path,
                                  uint64_t read_gen, bool unlink_file) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        return sp.try_handle_bad_kv_locked(h, path, read_gen, unlink_file);
    }

    static bool try_handle_bad_state(PrefixDiskSpill& sp, Hash128 h, const std::string& path,
                                     uint64_t read_gen, bool unlink_file) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        return sp.try_handle_bad_state_locked(h, path, read_gen, unlink_file);
    }

    static void poison_cached_kv_meta(PrefixDiskSpill& sp, Hash128 h, int bad_prefix_tokens) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        auto it = sp.kv_index_.find(h);
        if (it != sp.kv_index_.end()) it->second.prefix_tokens = bad_prefix_tokens;
    }

    static void poison_cached_state_meta(PrefixDiskSpill& sp, Hash128 h, int bad_prefix_tokens) {
        std::lock_guard<std::mutex> lk(sp.mtx_);
        auto it = sp.st_index_.find(h);
        if (it != sp.st_index_.end()) it->second.prefix_tokens = bad_prefix_tokens;
    }

    static std::string kv_path(PrefixDiskSpill& sp, Hash128 h) { return sp.kv_path(h); }
    static std::string state_path(PrefixDiskSpill& sp, Hash128 h) { return sp.state_path(h); }
};
} // namespace hf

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

std::vector<uint8_t> mk_payload(size_t bytes, uint8_t tag) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        v[i] = static_cast<uint8_t>((i * 31u + tag * 17u) & 0xFFu);
    }
    return v;
}

std::string hex128_test(Hash128 h) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

bool patch_file_bytes(const std::string& path, size_t offset, const void* data, size_t len) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) return false;
    f.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    f.flush();
    return f.good();
}

bool flip_file_byte(const std::string& path, size_t offset, uint8_t xor_mask = 0x01) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    char b = 0;
    f.read(&b, 1);
    if (!f) return false;
    b = static_cast<char>(static_cast<uint8_t>(b) ^ xor_mask);
    f.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    f.write(&b, 1);
    f.flush();
    return f.good();
}

} // namespace

int main(int argc, char** argv) {
    std::string base_dir = fs::temp_directory_path().string();
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) base_dir = argv[++i];
        else if (a == "--bench") run_bench = true;
    }

    const std::string test_dir = base_dir + "/test_prefix_disk_spill_" + std::to_string(getpid());
    std::printf("== prefix disk spill (%s) ==\n", test_dir.c_str());

    constexpr size_t KV_SZ = 256 * 1024;    // 256 KiB test chunks (fast unit test)
    constexpr size_t ST_SZ = 512 * 1024;    // 512 KiB test state
    constexpr size_t GDN_SZ = 128 * 1024;   // 128 KiB test GDN ckpt

    {
        PrefixDiskSpill sp;
        check(sp.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ), "init() enables L3 spill");

        const Hash128 h1 = mk_hash(1), h2 = mk_hash(2), h3 = mk_hash(3);
        auto kv1 = mk_payload(KV_SZ, 11);
        auto kv2 = mk_payload(KV_SZ, 22);
        auto st2 = mk_payload(ST_SZ, 33);

        PrefixDiskSpill::KvDiskMeta km1{};
        km1.parent_hash = Hash128{};
        km1.prefix_tokens = 2048;
        km1.has_exact_mask = true;
        km1.exact_mask[0] = 0xDEADBEEFCAFEBABEULL;
        km1.exact_mask[7] = 0x0123456789ABCDEFULL;

        PrefixDiskSpill::KvDiskMeta km2{};
        km2.parent_hash = h1;
        km2.prefix_tokens = 4096;
        km2.has_exact_mask = true;

        PrefixDiskSpill::StateDiskMeta sm2{};
        sm2.parent_hash = h1;
        sm2.prefix_tokens = 4096;
        sm2.comp_start = 2048;
        sm2.comp_end = 4096;
        sm2.n_tiles = 3;
        sm2.tiles[0] = 1; sm2.tiles[1] = 5; sm2.tiles[2] = 9;
        sm2.ple_last_ids[0] = 12345;
        sm2.ple_last_ids[1] = 67890;
        sm2.kv_has_exact_mask = true;

        check(sp.enqueue_kv(h1, km1, kv1.data(), KV_SZ), "enqueue_kv(h1) returns true when active");
        check(sp.enqueue_kv(h2, km2, kv2.data(), KV_SZ), "enqueue_kv(h2) returns true when active");
        check(sp.enqueue_state(h2, sm2, st2.data(), ST_SZ), "enqueue_state(h2) returns true when active");

        // Zero-race read immediately (may hit pending queue or disk)
        std::vector<uint8_t> rd_kv1(KV_SZ, 0);
        PrefixDiskSpill::KvDiskMeta out_km{};
        check(sp.read_kv(h1, rd_kv1.data(), KV_SZ, &out_km) && rd_kv1 == kv1,
              "immediate read_kv() is bit-exact before/during flush");
        check(out_km.has_exact_mask && out_km.exact_mask[0] == 0xDEADBEEFCAFEBABEULL &&
                  out_km.exact_mask[7] == 0x0123456789ABCDEFULL,
              "exact_mask preserved in KvDiskMeta");

        sp.flush();
        check(sp.num_kv_entries() == 2 && sp.num_state_entries() == 1 && sp.l3_spills() >= 3,
              "flush() persists 2 KV + 1 state entries on disk");

        // Per-prefix GDN checkpoint write/read/prune
        auto gdn_a = mk_payload(GDN_SZ, 77);
        auto gdn_b = mk_payload(GDN_SZ, 88);
        check(sp.write_gdn_ckpt(h1, 0, gdn_a.data(), GDN_SZ) &&
                  sp.write_gdn_ckpt(h1, 16128, gdn_b.data(), GDN_SZ),
              "write_gdn_ckpt() writes per-prefix checkpoints");
        std::vector<uint8_t> rd_gdn(GDN_SZ, 0);
        check(sp.read_gdn_ckpt(h1, 16128, rd_gdn.data(), GDN_SZ) && rd_gdn == gdn_b,
              "read_gdn_ckpt() returns bit-exact FP16 GDN checkpoint");
        sp.prune_gdn_ckpts_for_prefix(h1);
        check(!sp.read_gdn_ckpt(h1, 16128, rd_gdn.data(), GDN_SZ),
              "prune_gdn_ckpts_for_prefix() removes all checkpoints for prefix");

        // Ensure unknown hash returns false
        check(!sp.has_kv(h3) && !sp.has_state(h3), "unknown hash misses cleanly");
    }

    // Cross-KV-mode isolation + KVarN KV/State round-trip persistence test
    {
        const Hash128 hk = mk_hash(9001);
        const std::string kvarn_dir = test_dir + "_kvarn";
        fs::remove_all(kvarn_dir);
        {
            PrefixDiskSpill sp_kvarn;
            check(sp_kvarn.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kv-mode isolation: kvarn-k4v4 instance mounts existing int8 dir");
            check(sp_kvarn.num_kv_entries() == 0 && sp_kvarn.num_state_entries() == 0 && !sp_kvarn.has_kv(mk_hash(1)),
                  "kv-mode isolation: int8 KV + state files are skipped under kvarn-k4v4 tag");
        }
        {
            PrefixDiskSpill sp_kw;
            check(sp_kw.init(kvarn_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kvarn-k4v4 spill dir initializes cleanly");
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 2048; km.has_exact_mask = true;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 2048; sm.kv_has_exact_mask = true;
            auto kv_k = mk_payload(KV_SZ, 55);
            auto st_k = mk_payload(ST_SZ, 66);
            sp_kw.enqueue_kv(hk, km, kv_k.data(), KV_SZ);
            sp_kw.enqueue_state(hk, sm, st_k.data(), ST_SZ);
            sp_kw.flush();
        }
        {
            PrefixDiskSpill sp_kr;
            check(sp_kr.init(kvarn_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kvarn-k4v4 restart mounts same dir");
            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            check(sp_kr.num_kv_entries() == 1 && sp_kr.num_state_entries() == 1 &&
                  sp_kr.read_kv(hk, rd_kv.data(), KV_SZ) && rd_kv == mk_payload(KV_SZ, 55) &&
                  sp_kr.read_state(hk, rd_st.data(), ST_SZ) && rd_st == mk_payload(ST_SZ, 66),
                  "kvarn-k4v4 restart recovers both KV and state bit-exact");
        }
        fs::remove_all(kvarn_dir);
    }

    // Restart persistence test: fresh PrefixDiskSpill mounts same directory
    {
        PrefixDiskSpill sp2;
        check(sp2.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ), "restart: second instance mounts same dir");
        const Hash128 h1 = mk_hash(1), h2 = mk_hash(2);
        check(sp2.num_kv_entries() == 2 && sp2.num_state_entries() == 1,
              "restart: startup header scan recovered 2 KV + 1 state entries");

        std::vector<uint8_t> rd_kv1(KV_SZ, 0), rd_st2(ST_SZ, 0);
        PrefixDiskSpill::KvDiskMeta out_km{};
        PrefixDiskSpill::StateDiskMeta out_sm{};
        check(sp2.read_kv(h1, rd_kv1.data(), KV_SZ, &out_km) && rd_kv1 == mk_payload(KV_SZ, 11) &&
                  out_km.exact_mask[0] == 0xDEADBEEFCAFEBABEULL,
              "restart: KV chunk + exact_mask recovered bit-exact");
        check(sp2.read_state(h2, rd_st2.data(), ST_SZ, &out_sm) && rd_st2 == mk_payload(ST_SZ, 33) &&
                  out_sm.ple_last_ids[0] == 12345 && out_sm.ple_last_ids[1] == 67890 &&
                  out_sm.comp_start == 2048 && out_sm.comp_end == 4096 && out_sm.kv_has_exact_mask,
              "restart: state + ple_last_ids + comp range + kv_has_exact_mask recovered bit-exact");

        // Disk budget LRU eviction test (4 MiB budget, push 20 x 256 KiB = 5 MiB)
        for (uint64_t k = 10; k < 30; ++k) {
            PrefixDiskSpill::KvDiskMeta m{};
            m.prefix_tokens = 2048;
            auto p = mk_payload(KV_SZ, static_cast<uint8_t>(k));
            sp2.enqueue_kv(mk_hash(k), m, p.data(), KV_SZ);
            if ((k % 4) == 0) sp2.flush();
        }
        sp2.flush();
        check(sp2.total_bytes() <= (4ULL << 20), "budget enforcement keeps disk usage <= max_bytes");
        check(sp2.has_kv(mk_hash(29)), "LRU disk eviction retains newest entries");
        sp2.clear();
    }

    // Audit fixes verification: checksum corruption, header verification, .lock, model_fp isolation, shutdown enqueue
    {
        constexpr size_t KV_HDR_SZ = 136;
        constexpr size_t ST_HDR_SZ = 1128;
        constexpr size_t ST_FLAGS_OFF = 56;
        const std::string audit_dir = test_dir + "_audit";
        fs::remove_all(audit_dir);

        // (a) Payload bit-flip & zero-fill corruption rejected by BOTH read_kv and read_state
        {
            const Hash128 hk_flip = mk_hash(2001), hk_zero = mk_hash(2002);
            const Hash128 hs_flip = mk_hash(2003), hs_zero = mk_hash(2004);
            auto p_kv_f = mk_payload(KV_SZ, 101);
            auto p_kv_z = mk_payload(KV_SZ, 102);
            auto p_st_f = mk_payload(ST_SZ, 103);
            auto p_st_z = mk_payload(ST_SZ, 104);
            {
                PrefixDiskSpill sp;
                check(sp.init(audit_dir, 8ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/0x4200u, /*model_fp=*/0xABCDEF1234567890ULL),
                      "audit: init succeeds with model_fp");
                PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
                PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;
                sp.enqueue_kv(hk_flip, km, p_kv_f.data(), KV_SZ);
                sp.enqueue_kv(hk_zero, km, p_kv_z.data(), KV_SZ);
                sp.enqueue_state(hs_flip, sm, p_st_f.data(), ST_SZ);
                sp.enqueue_state(hs_zero, sm, p_st_z.data(), ST_SZ);
                sp.flush();
                sp.release();
            }

            const std::string kv_flip_p = audit_dir + "/kv/" + hex128_test(hk_flip) + ".kv";
            const std::string kv_zero_p = audit_dir + "/kv/" + hex128_test(hk_zero) + ".kv";
            const std::string st_flip_p = audit_dir + "/st/" + hex128_test(hs_flip) + ".st";
            const std::string st_zero_p = audit_dir + "/st/" + hex128_test(hs_zero) + ".st";
            std::vector<uint8_t> zeros(4096, 0);
            check(flip_file_byte(kv_flip_p, KV_HDR_SZ + 1234, 0x04), "audit: flipped 1 bit in KV payload");
            check(patch_file_bytes(kv_zero_p, KV_HDR_SZ + 4096, zeros.data(), zeros.size()), "audit: zero-filled slice in KV payload");
            check(flip_file_byte(st_flip_p, ST_HDR_SZ + 5678, 0x80), "audit: flipped 1 bit in state payload");
            check(patch_file_bytes(st_zero_p, ST_HDR_SZ + 8192, zeros.data(), zeros.size()), "audit: zero-filled slice in state payload");

            // Also drop a stale unique temp file (.tmp.<pid>.<ctr>) and confirm startup scan deletes it
            const std::string stale_tmp = audit_dir + "/kv/0000000000000001_0000000000000002.kv.tmp.99999.7";
            {
                std::ofstream f(stale_tmp, std::ios::binary);
                f << "partial";
            }

            PrefixDiskSpill sp_chk;
            check(sp_chk.init(audit_dir, 8ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/0x4200u, /*model_fp=*/0xABCDEF1234567890ULL),
                  "audit: remount succeeds after corruption");
            check(!fs::exists(stale_tmp), "audit: startup scan removes stale .tmp.<pid>.<ctr> file");
            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            check(!sp_chk.read_kv(hk_flip, rd_kv.data(), KV_SZ) && !fs::exists(kv_flip_p) && !sp_chk.has_kv(hk_flip),
                  "audit: read_kv rejects bit-flip, deletes file, and evicts index");
            check(!sp_chk.read_kv(hk_zero, rd_kv.data(), KV_SZ) && !fs::exists(kv_zero_p) && !sp_chk.has_kv(hk_zero),
                  "audit: read_kv rejects zero-fill, deletes file, and evicts index");
            check(!sp_chk.read_state(hs_flip, rd_st.data(), ST_SZ) && !fs::exists(st_flip_p) && !sp_chk.has_state(hs_flip),
                  "audit: read_state rejects bit-flip, deletes file, and evicts index");
            check(!sp_chk.read_state(hs_zero, rd_st.data(), ST_SZ) && !fs::exists(st_zero_p) && !sp_chk.has_state(hs_zero),
                  "audit: read_state rejects zero-fill, deletes file, and evicts index");
        }

        // (b) Wrong DiskStateHeader tag / version / magic rejected by read_state
        {
            const Hash128 h_tag = mk_hash(2101), h_ver = mk_hash(2102), h_mag = mk_hash(2103);
            auto p_st = mk_payload(ST_SZ, 111);
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;
            PrefixDiskSpill sp;
            check(sp.init(audit_dir, 8ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/0x4200u, /*model_fp=*/0xABCDEF1234567890ULL),
                  "audit(b): init succeeds");
            sp.enqueue_state(h_tag, sm, p_st.data(), ST_SZ);
            sp.enqueue_state(h_ver, sm, p_st.data(), ST_SZ);
            sp.enqueue_state(h_mag, sm, p_st.data(), ST_SZ);
            sp.flush();

            const std::string p_tag = audit_dir + "/st/" + hex128_test(h_tag) + ".st";
            const std::string p_ver = audit_dir + "/st/" + hex128_test(h_ver) + ".st";
            const std::string p_mag = audit_dir + "/st/" + hex128_test(h_mag) + ".st";
            const uint32_t bad_flags = (0x9999u << PrefixDiskSpill::KV_LAYOUT_SHIFT);
            const uint32_t bad_ver = 1u;
            const uint32_t bad_magic = 0xDEADBEEFu;
            check(patch_file_bytes(p_tag, ST_FLAGS_OFF, &bad_flags, sizeof(bad_flags)), "audit(b): patched state layout tag");
            check(patch_file_bytes(p_ver, 4, &bad_ver, sizeof(bad_ver)), "audit(b): patched state version");
            check(patch_file_bytes(p_mag, 0, &bad_magic, sizeof(bad_magic)), "audit(b): patched state magic");

            std::vector<uint8_t> rd_st(ST_SZ, 0);
            check(!sp.read_state(h_tag, rd_st.data(), ST_SZ) && fs::exists(p_tag) && !sp.has_state(h_tag),
                  "audit(b): read_state rejects wrong layout tag without deleting foreign file");
            check(!sp.read_state(h_ver, rd_st.data(), ST_SZ) && !fs::exists(p_ver) && !sp.has_state(h_ver),
                  "audit(b): read_state rejects wrong version and deletes file");
            check(!sp.read_state(h_mag, rd_st.data(), ST_SZ) && !fs::exists(p_mag) && !sp.has_state(h_mag),
                  "audit(b): read_state rejects wrong magic and deletes file");
            sp.release();
        }

        // (c) Exclusive .lock prevents second instance from mounting/corrupting active dir
        {
            const std::string lock_dir = audit_dir + "_lock";
            const Hash128 hl = mk_hash(2201);
            auto p_kv = mk_payload(KV_SZ, 121);
            PrefixDiskSpill sp1;
            check(sp1.init(lock_dir, 4ULL << 20, KV_SZ, ST_SZ, 0, 0x1111ULL),
                  "audit(c): first instance acquires .lock");
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
            check(sp1.enqueue_kv(hl, km, p_kv.data(), KV_SZ), "audit(c): first instance enqueue_kv succeeds");
            sp1.flush();

            PrefixDiskSpill sp2;
            check(!sp2.init(lock_dir, 4ULL << 20, KV_SZ, ST_SZ, 0, 0x1111ULL) && !sp2.enabled(),
                  "audit(c): second instance detects .lock and disables itself cleanly");
            check(!sp2.enqueue_kv(mk_hash(2202), km, p_kv.data(), KV_SZ),
                  "audit(c): locked-out second instance rejects enqueue_kv");
            // First instance's file must remain intact and readable
            std::vector<uint8_t> rd_kv(KV_SZ, 0);
            check(sp1.read_kv(hl, rd_kv.data(), KV_SZ) && rd_kv == p_kv,
                  "audit(c): first instance files untouched after second instance lock failure");

            sp1.release();
            // After first releases, second can acquire and recover
            check(sp2.init(lock_dir, 4ULL << 20, KV_SZ, ST_SZ, 0, 0x1111ULL) && sp2.enabled(),
                  "audit(c): second instance mounts after first releases .lock");
            std::fill(rd_kv.begin(), rd_kv.end(), 0);
            check(sp2.read_kv(hl, rd_kv.data(), KV_SZ) && rd_kv == p_kv,
                  "audit(c): second instance recovers first instance entry after handoff");
            sp2.release();
        }

        // (d) Different model fingerprints isolate cleanly and never cross-load
        {
            const std::string fp_dir = audit_dir + "_fp";
            const Hash128 hf = mk_hash(2301);
            auto p_kv_a = mk_payload(KV_SZ, 131);
            auto p_st_a = mk_payload(ST_SZ, 132);
            constexpr uint64_t FP_V3 = 0x3333333333333333ULL;
            constexpr uint64_t FP_V4 = 0x4444444444444444ULL;
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;
            {
                PrefixDiskSpill sp_v3;
                check(sp_v3.init(fp_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, FP_V3), "audit(d): v3 model_fp init");
                sp_v3.enqueue_kv(hf, km, p_kv_a.data(), KV_SZ);
                sp_v3.enqueue_state(hf, sm, p_st_a.data(), ST_SZ);
                sp_v3.flush();
            }
            {
                PrefixDiskSpill sp_v4;
                check(sp_v4.init(fp_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, FP_V4), "audit(d): v4 model_fp init on same dir");
                check(sp_v4.num_kv_entries() == 0 && sp_v4.num_state_entries() == 0 &&
                          !sp_v4.has_kv(hf) && !sp_v4.has_state(hf),
                      "audit(d): v4 model_fp skips v3 KV and state entries");
                sp_v4.release();
            }
            {
                PrefixDiskSpill sp_v3_again;
                check(sp_v3_again.init(fp_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, FP_V3), "audit(d): v3 model_fp remount");
                std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
                check(sp_v3_again.read_kv(hf, rd_kv.data(), KV_SZ) && rd_kv == p_kv_a &&
                          sp_v3_again.read_state(hf, rd_st.data(), ST_SZ) && rd_st == p_st_a,
                      "audit(d): v3 files preserved untouched and recovered");
                sp_v3_again.release();
            }
        }

        // (e) enqueue_kv and enqueue_state return false after shutdown (release)
        {
            const std::string sd_dir = audit_dir + "_shutdown";
            PrefixDiskSpill sp_sd;
            check(sp_sd.init(sd_dir, 4ULL << 20, KV_SZ, ST_SZ), "audit(e): init succeeds");
            auto p_kv = mk_payload(KV_SZ, 141);
            auto p_st = mk_payload(ST_SZ, 142);
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;
            check(sp_sd.enqueue_kv(mk_hash(2401), km, p_kv.data(), KV_SZ) &&
                      sp_sd.enqueue_state(mk_hash(2402), sm, p_st.data(), ST_SZ),
                  "audit(e): enqueue_kv/enqueue_state return true before release()");
            sp_sd.release();
            check(!sp_sd.enabled() &&
                      !sp_sd.enqueue_kv(mk_hash(2403), km, p_kv.data(), KV_SZ) &&
                      !sp_sd.enqueue_state(mk_hash(2404), sm, p_st.data(), ST_SZ),
                  "audit(e): enqueue_kv/enqueue_state return false after release()");
        }

        fs::remove_all(audit_dir);
        fs::remove_all(audit_dir + "_lock");
        fs::remove_all(audit_dir + "_fp");
        fs::remove_all(audit_dir + "_shutdown");
    }

    // Pending reads, per-key generation guards, metadata validation, and flush error ack
    {
        const std::string p1_dir = test_dir + "_p1";
        fs::remove_all(p1_dir);

        // (a) Newest-first pending-queue shadow returns newest payload & metadata for duplicate keys
        {
            PrefixDiskSpill sp;
            check(sp.init(p1_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, 0xA1B2C3D4ULL),
                  "p1(a): init succeeds");
            const Hash128 hk = mk_hash(3001), hs = mk_hash(3002);
            auto kv_old = mk_payload(KV_SZ, 1);
            auto kv_new = mk_payload(KV_SZ, 2);
            auto st_old = mk_payload(ST_SZ, 3);
            auto st_new = mk_payload(ST_SZ, 4);

            PrefixDiskSpill::KvDiskMeta km_old{}; km_old.prefix_tokens = 256;
            PrefixDiskSpill::KvDiskMeta km_new{}; km_new.prefix_tokens = 512; km_new.has_exact_mask = true;
            km_new.exact_mask[0] = 0xCAFEBABE11223344ULL;
            PrefixDiskSpill::StateDiskMeta sm_old{}; sm_old.prefix_tokens = 256;
            PrefixDiskSpill::StateDiskMeta sm_new{}; sm_new.prefix_tokens = 768;
            sm_new.ple_last_ids[0] = 777; sm_new.ple_last_ids[1] = 888;

            // Inject old then new directly into pending_ under lock (simulating in-flight write_one
            // holding old entry at front while newer replacement sits behind it) and verify reads
            // strictly shadow oldest with newest before writer drains them.
            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            PrefixDiskSpill::KvDiskMeta out_km{};
            PrefixDiskSpill::StateDiskMeta out_sm{};
            sp.flush();
            PrefixDiskSpillTestAccess::push_dup_pair_kv(sp, hk, km_old, kv_old, km_new, kv_new);
            // read_kv must search newest-first and return kv_new + km_new (not kv_old + km_old)
            const bool kv_ok = sp.read_kv(hk, rd_kv.data(), KV_SZ, &out_km);
            check(kv_ok && rd_kv == kv_new && out_km.prefix_tokens == 512 &&
                      out_km.has_exact_mask && out_km.exact_mask[0] == 0xCAFEBABE11223344ULL,
                  "p1(a): duplicate pending KV returns newest payload and metadata");

            PrefixDiskSpillTestAccess::push_dup_pair_state(sp, hs, sm_old, st_old, sm_new, st_new);
            const bool st_ok = sp.read_state(hs, rd_st.data(), ST_SZ, &out_sm);
            check(st_ok && rd_st == st_new && out_sm.prefix_tokens == 768 &&
                      out_sm.ple_last_ids[0] == 777 && out_sm.ple_last_ids[1] == 888,
                  "p1(a): duplicate pending state returns newest payload and metadata");
            // Wake writer via a dummy enqueue so flush() drains the manually pushed entries cleanly.
            auto p_wake = mk_payload(KV_SZ, 99);
            PrefixDiskSpill::KvDiskMeta km_wake{}; km_wake.prefix_tokens = 256;
            sp.enqueue_kv(mk_hash(3099), km_wake, p_wake.data(), KV_SZ);
            check(sp.flush() && sp.write_errors() == 0,
                  "p1(a): flush() returns true with zero write errors");
            sp.release();
        }

        // (b) Per-key generation guard prevents stale read failure from unlinking newer replacement
        {
            PrefixDiskSpill sp;
            check(sp.init(p1_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, 0xA1B2C3D4ULL),
                  "p1(b): init succeeds");
            const Hash128 hk = mk_hash(3101), hs = mk_hash(3102);
            auto kv_v1 = mk_payload(KV_SZ, 10), kv_v2 = mk_payload(KV_SZ, 20);
            auto st_v1 = mk_payload(ST_SZ, 30), st_v2 = mk_payload(ST_SZ, 40);
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 256;

            sp.enqueue_kv(hk, km, kv_v1.data(), KV_SZ);
            sp.enqueue_state(hs, sm, st_v1.data(), ST_SZ);
            check(sp.flush(), "p1(b): initial flush succeeds");
            const uint64_t kv_gen_v1 = PrefixDiskSpillTestAccess::kv_gen(sp, hk);
            const uint64_t st_gen_v1 = PrefixDiskSpillTestAccess::st_gen(sp, hs);
            check(kv_gen_v1 > 0 && st_gen_v1 > 0, "p1(b): initial generations assigned");

            // Replace both keys with v2 -> generations must advance monotonically
            sp.enqueue_kv(hk, km, kv_v2.data(), KV_SZ);
            sp.enqueue_state(hs, sm, st_v2.data(), ST_SZ);
            check(sp.flush(), "p1(b): replacement flush succeeds");
            const uint64_t kv_gen_v2 = PrefixDiskSpillTestAccess::kv_gen(sp, hk);
            const uint64_t st_gen_v2 = PrefixDiskSpillTestAccess::st_gen(sp, hs);
            check(kv_gen_v2 > kv_gen_v1 && st_gen_v2 > st_gen_v1,
                  "p1(b): per-key generations advance monotonically on replacement");

            const std::string kv_p = PrefixDiskSpillTestAccess::kv_path(sp, hk);
            const std::string st_p = PrefixDiskSpillTestAccess::state_path(sp, hs);

            // Attempt stale failure cleanup using v1 generations -> MUST NOT unlink or evict v2!
            check(!PrefixDiskSpillTestAccess::try_handle_bad_kv(sp, hk, kv_p, kv_gen_v1, true) &&
                      fs::exists(kv_p) && sp.has_kv(hk),
                  "p1(b): stale KV generation guard refuses to unlink/evict newer v2");
            check(!PrefixDiskSpillTestAccess::try_handle_bad_state(sp, hs, st_p, st_gen_v1, true) &&
                      fs::exists(st_p) && sp.has_state(hs),
                  "p1(b): stale state generation guard refuses to unlink/evict newer v2");

            // Verify v2 data is still readable bit-exact
            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            check(sp.read_kv(hk, rd_kv.data(), KV_SZ) && rd_kv == kv_v2 &&
                      sp.read_state(hs, rd_st.data(), ST_SZ) && rd_st == st_v2,
                  "p1(b): newer v2 KV and state remain intact and readable");

            // Cleanup using current v2 generation MUST succeed and unlink
            check(PrefixDiskSpillTestAccess::try_handle_bad_kv(sp, hk, kv_p, kv_gen_v2, true) &&
                      !fs::exists(kv_p) && !sp.has_kv(hk),
                  "p1(b): matching KV generation unlinks and evicts");
            check(PrefixDiskSpillTestAccess::try_handle_bad_state(sp, hs, st_p, st_gen_v2, true) &&
                      !fs::exists(st_p) && !sp.has_state(hs),
                  "p1(b): matching state generation unlinks and evicts");
            sp.release();
        }

        // (c) Validated metadata returned directly from verified read fd (not pre-open cache)
        {
            PrefixDiskSpill sp;
            check(sp.init(p1_dir, 8ULL << 20, KV_SZ, ST_SZ, 0, 0xA1B2C3D4ULL),
                  "p1(c): init succeeds");
            const Hash128 hk = mk_hash(3201), hs = mk_hash(3202);
            auto kv_p_data = mk_payload(KV_SZ, 51);
            auto st_p_data = mk_payload(ST_SZ, 52);
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 1024;
            km.has_exact_mask = true; km.exact_mask[0] = 0x1234567890ABCDEFULL;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 2048;
            sm.ple_last_ids[0] = 42; sm.ple_last_ids[1] = 84;
            sp.enqueue_kv(hk, km, kv_p_data.data(), KV_SZ);
            sp.enqueue_state(hs, sm, st_p_data.data(), ST_SZ);
            check(sp.flush(), "p1(c): flush succeeds");

            // Poison in-memory cached index metadata; read_kv/read_state MUST return the
            // real verified metadata read from the same file descriptor.
            PrefixDiskSpillTestAccess::poison_cached_kv_meta(sp, hk, 999999);
            PrefixDiskSpillTestAccess::poison_cached_state_meta(sp, hs, 888888);

            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            PrefixDiskSpill::KvDiskMeta out_km{};
            PrefixDiskSpill::StateDiskMeta out_sm{};
            check(sp.read_kv(hk, rd_kv.data(), KV_SZ, &out_km) &&
                      out_km.prefix_tokens == 1024 && out_km.has_exact_mask &&
                      out_km.exact_mask[0] == 0x1234567890ABCDEFULL,
                  "p1(c): read_kv returns verified metadata from read fd");
            check(sp.read_state(hs, rd_st.data(), ST_SZ, &out_sm) &&
                      out_sm.prefix_tokens == 2048 && out_sm.ple_last_ids[0] == 42 &&
                      out_sm.ple_last_ids[1] == 84,
                  "p1(c): read_state returns verified metadata from read fd");

            // Trailing garbage appended to KV file must be rejected via fstat on same fd
            const std::string kv_p = PrefixDiskSpillTestAccess::kv_path(sp, hk);
            {
                std::ofstream f(kv_p, std::ios::binary | std::ios::app);
                f << "EXTRA";
            }
            check(!sp.read_kv(hk, rd_kv.data(), KV_SZ, &out_km) && !fs::exists(kv_p),
                  "p1(c): read_kv rejects file with trailing bytes via fstat");
            sp.release();
        }

        // (d) flush() returns true on clean persistence and false with write_errors > 0 on failure
        {
            const std::string err_dir = p1_dir + "_err";
            fs::remove_all(err_dir);
            PrefixDiskSpill sp;
            check(sp.init(err_dir, 4ULL << 20, KV_SZ, ST_SZ, 0, 0xA1B2C3D4ULL),
                  "p1(d): init succeeds");
            const Hash128 h_ok = mk_hash(3301), h_bad = mk_hash(3302);
            auto p_kv = mk_payload(KV_SZ, 77);
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 256;
            check(sp.enqueue_kv(h_ok, km, p_kv.data(), KV_SZ) && sp.flush() && sp.write_errors() == 0,
                  "p1(d): flush() returns true and write_errors()==0 on clean write");

            // Replace target final path with a directory so atomic rename() fails with EISDIR (even as root).
            const std::string bad_path = PrefixDiskSpillTestAccess::kv_path(sp, h_bad);
            fs::create_directory(bad_path);
            check(sp.enqueue_kv(h_bad, km, p_kv.data(), KV_SZ),
                  "p1(d): enqueue_kv accepts write whose rename will fail");
            // Even if a subsequent small write succeeds before flush(), flush() must report false
            // AND preserve last_error() (not clear it on the subsequent clean write).
            const Hash128 h_after = mk_hash(3303);
            check(sp.enqueue_kv(h_after, km, p_kv.data(), KV_SZ),
                  "flush_ack: enqueue subsequent good write before flush");
            check(!sp.flush() && sp.write_errors() >= 1 && !sp.has_kv(h_bad) && sp.has_kv(h_after),
                  "flush_ack: flush() returns false even when later write succeeded");
            check(!sp.last_error().empty(),
                  "flush_ack: last_error() preserved after subsequent succeeding write");
            // Next flush with no new errors returns true (non-sticky!).
            const Hash128 h_clean = mk_hash(3304);
            check(sp.enqueue_kv(h_clean, km, p_kv.data(), KV_SZ) && sp.flush(),
                  "flush_ack: subsequent clean flush() returns true (non-sticky)");
            sp.release();
            fs::remove_all(err_dir);
        }

        // (e) foreign_bytes_ preserved on clear(), sibling scan requires 16-hex dirs + valid spill headers,
        //     and re-checks sibling .lock right before deletion.
        {
            const std::string sib_root = p1_dir + "_sib";
            fs::remove_all(sib_root);
            const std::string dir_a = sib_root + "/0000000000000001";
            const std::string dir_b = sib_root + "/0000000000000002";
            const std::string dir_c = sib_root + "/0000000000000003";
            const std::string dir_nonhex = sib_root + "/not_a_fp_dir_xx";
            const std::string dir_relock = sib_root + "/0000000000000004";
            fs::create_directories(dir_nonhex + "/kv");

            const size_t min_budget = (KV_SZ + ST_SZ) * 2;
            const size_t sib_kv_sz = min_budget + 4096;
            auto write_valid_sib_kv = [&](const std::string& d, uint64_t fp, uint64_t seed) -> std::string {
                PrefixDiskSpill tmp;
                if (!tmp.init(d, sib_kv_sz * 4, sib_kv_sz, ST_SZ, 0, fp, /*scan_siblings=*/false)) return {};
                const Hash128 h = mk_hash(seed);
                std::vector<uint8_t> payload(sib_kv_sz, 0x42);
                PrefixDiskSpill::KvDiskMeta km{};
                km.prefix_tokens = 256;
                tmp.enqueue_kv(h, km, payload.data(), sib_kv_sz);
                tmp.flush();
                const std::string p = PrefixDiskSpillTestAccess::kv_path(tmp, h);
                tmp.release();
                return p;
            };

            const std::string sib_file = write_valid_sib_kv(dir_b, 0xBBBBULL, 4101);
            const std::string sib_c_file = write_valid_sib_kv(dir_c, 0xCCCCULL, 4102);
            const std::string sib_relock_file = write_valid_sib_kv(dir_relock, 0xDDDDULL, 4103);
            check(!sib_file.empty() && !sib_c_file.empty() && !sib_relock_file.empty(),
                  "sibling: wrote valid spill-header sibling KV files");

            // Invalid/non-header file inside a 16-hex dir must NOT be scanned or deleted.
            const std::string sib_bad_hdr = dir_b + "/kv/junk.kv";
            {
                std::ofstream f(sib_bad_hdr, std::ios::binary);
                std::string pad(sib_kv_sz, 'J');
                f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            }
            // Non-16-hex sibling dir must NOT be scanned or deleted even with .kv extension.
            const std::string nonhex_file = dir_nonhex + "/kv/keep_me.kv";
            {
                std::ofstream f(nonhex_file, std::ios::binary);
                std::string pad(sib_kv_sz, 'N');
                f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            }

#if !defined(_WIN32)
            const std::string sib_c_lock = dir_c + "/.lock";
            int c_lfd = ::open(sib_c_lock.c_str(), O_CREAT | O_RDWR, 0644);
            const bool locked_c = (c_lfd >= 0 && ::flock(c_lfd, LOCK_EX | LOCK_NB) == 0);
            check(locked_c, "sibling: locked sibling dir_c");
#endif

            // Budget == min_budget < sib_kv_sz forces unlocked valid sibling_b to be evicted;
            // locked dir_c, non-hex dir, and invalid-header junk.kv must all remain intact.
            PrefixDiskSpill sp;
            check(sp.init(dir_a, min_budget, KV_SZ, ST_SZ, 0, 0xAAAAULL, /*scan_siblings=*/true),
                  "sibling: init with scan_siblings=true");
            check(!fs::exists(sib_file), "sibling: unlocked valid-header sibling foreign file evicted over budget");
#if !defined(_WIN32)
            check(fs::exists(sib_c_file), "sibling: locked sibling file preserved");
#endif
            check(fs::exists(sib_bad_hdr), "sibling: invalid-header file inside 16-hex sibling dir preserved");
            check(fs::exists(nonhex_file), "sibling: non-16-hex sibling dir untouched");
            sp.release();

            // Re-test re-checking .lock right before deletion during enforce_disk_budget_locked()
            // + clear() preserving foreign_bytes_ when under budget.
            const std::string sib_small = write_valid_sib_kv(dir_b, 0xBBBBULL, 4104);
            PrefixDiskSpill sp2;
            check(sp2.init(dir_a, sib_kv_sz * 4, KV_SZ, ST_SZ, 0, 0xAAAAULL, /*scan_siblings=*/true),
                  "sibling: init keeping foreign file under budget");
            const uint64_t tb_before = sp2.total_bytes();
            sp2.clear();
            check(sp2.total_bytes() == tb_before && tb_before >= sib_kv_sz,
                  "sibling: clear() preserves foreign_bytes_");
            sp2.release();

#if !defined(_WIN32)
            if (c_lfd >= 0) { (void)::flock(c_lfd, LOCK_UN); ::close(c_lfd); }
#endif
            fs::remove_all(sib_root);
        }

        fs::remove_all(p1_dir);
    }

    if (run_bench) {
        // Real 22.5 MiB chunk throughput benchmark on target NVMe (20 chunks = 450 MiB)
        constexpr size_t REAL_KV = 23592960;
        constexpr size_t REAL_ST = 64552960;
        const std::string bdir = test_dir + "_bench";
        PrefixDiskSpill spb;
        spb.init(bdir, 4ULL << 30, REAL_KV, REAL_ST);
        std::vector<uint8_t> buf(REAL_KV, 0x5A);
        PrefixDiskSpill::KvDiskMeta km{};
        km.prefix_tokens = 2048;

        auto t0 = std::chrono::steady_clock::now();
        constexpr int N = 20;
        for (int i = 0; i < N; ++i) {
            spb.enqueue_kv(mk_hash(1000 + i), km, buf.data(), REAL_KV);
            if ((i % 4) == 3) spb.flush();
        }
        spb.flush();
        auto t1 = std::chrono::steady_clock::now();
        double w_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            bool ok = spb.read_kv(mk_hash(1000 + i), buf.data(), REAL_KV, nullptr);
            if (!ok) ++g_fail;
        }
        auto t3 = std::chrono::steady_clock::now();
        double r_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        double mb = static_cast<double>(N) * static_cast<double>(REAL_KV) / (1024.0 * 1024.0);
        std::printf("  [bench] %d x 22.5 MiB (%.1f MiB): write=%.1f ms (%.2f GB/s), read=%.1f ms (%.2f GB/s)\n",
                    N, mb, w_ms, (mb / 1024.0) / (w_ms / 1000.0), r_ms, (mb / 1024.0) / (r_ms / 1000.0));
        std::printf("  [bench] projected 200K restore (100 chunks = 2.25 GiB): %.0f ms\n", r_ms * (100.0 / N));
        spb.clear();
        std::error_code ec;
        fs::remove_all(bdir, ec);
    }

    std::error_code ec;
    fs::remove_all(test_dir, ec);
    std::printf("== prefix disk spill: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
