#pragma once

#include "muse_glimmer_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hf {
namespace muse_glimmer {

static constexpr uint32_t kDiskSpillMagic       = 0x5344474Du; // "MGDS"
static constexpr uint32_t kDiskSpillVersion     = 1u;
static constexpr uint32_t kDiskSpillFlagSwaInt8 = 1u;

struct DiskSpillConfig {
    uint64_t model_fp        = 0;
    int32_t kv_mode          = 0;
    int32_t n_swa            = 0;
    int32_t n_glob           = 0;
    int32_t hkv              = 0;
    int32_t hd               = 0;
    int32_t swa_cap          = 0;
    int32_t kvarn_tile_bytes = 0;

    bool operator==(const DiskSpillConfig& o) const {
        return model_fp == o.model_fp &&
               kv_mode == o.kv_mode &&
               n_swa == o.n_swa &&
               n_glob == o.n_glob &&
               hkv == o.hkv &&
               hd == o.hd &&
               swa_cap == o.swa_cap &&
               kvarn_tile_bytes == o.kvarn_tile_bytes;
    }
};

struct DiskSpillHeader {
    uint32_t magic                       = kDiskSpillMagic;
    uint32_t version                     = kDiskSpillVersion;
    uint64_t model_fp                    = 0;
    int32_t kv_mode                      = 0;
    int32_t n_swa                        = 0;
    int32_t n_glob                       = 0;
    int32_t hkv                          = 0;
    int32_t hd                           = 0;
    int32_t swa_cap                      = 0;
    int32_t kvarn_tile_bytes             = 0;
    int32_t cur_pos                      = 0;
    int32_t last_prefill_compressed_from = -1;
    int32_t swa_ckpt_pos                 = 0;
    int32_t swa_ckpt_raw_pos             = 0;
    int32_t n_pages                      = 0;
    int32_t df2_pos                      = 0;
    int32_t df2_ckpt_pos                 = 0;
    uint32_t flags                       = 0; // bit 0: kDiskSpillFlagSwaInt8
    uint64_t last_use_seq                = 0;
    uint64_t hist_len                    = 0;
    uint64_t swa_kv_bytes                = 0;
    uint64_t swa_ckpt_kv_bytes           = 0;
    uint64_t global_kv_bytes             = 0;
    uint64_t global_tail_bytes           = 0;
    uint64_t page_keys_bytes             = 0;
    uint64_t df2_kv_bytes                = 0;
    uint64_t df2_ckpt_kv_bytes           = 0;
};

struct DiskSpillPayload {
    int32_t cur_pos                      = 0;
    int32_t last_prefill_compressed_from = -1;
    int32_t swa_ckpt_pos                 = 0;
    int32_t swa_ckpt_raw_pos             = 0;
    int32_t n_pages                      = 0;
    int32_t df2_pos                      = 0;
    int32_t df2_ckpt_pos                 = 0;
    uint64_t last_use_seq                = 0;
    std::vector<int64_t> history_ids;
    std::vector<uint8_t> swa_kv;
    std::vector<uint8_t> swa_ckpt_kv;
    std::vector<uint8_t> global_kv;
    std::vector<uint8_t> global_tail;
    std::vector<uint8_t> page_keys;
    std::vector<uint8_t> page_vals; // RAM prefix cache only (reconstructed from KVarN tiles on disk restore)
    std::vector<uint8_t> df2_kv;
    std::vector<uint8_t> df2_ckpt_kv;
};

struct DiskSpillIndexEntry {
    std::string path;
    uint64_t file_bytes = 0;
    DiskSpillHeader hdr{};
    std::vector<int64_t> history_ids;
};

inline float disk_spill_fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t disk_spill_f32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exp = int((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | (m & 0x03FFu));
    }
    const uint32_t rounded = (mant + 0x00001000u) >> 13;
    if (rounded >= 0x0400u) {
        const int e2 = exp + 1;
        if (e2 > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (uint16_t(e2 + 15) << 10));
    }
    return static_cast<uint16_t>(sign | (uint16_t(exp + 15) << 10) | uint16_t(rounded));
}

// Symmetric per-128-element INT8 compression for FP16 SWA KV buffers (~48.4% size reduction).
// Layout: [uint64_t raw_fp16_bytes] followed by N groups of [float scale (4B), int8_t q[128] (128B)].
inline bool compress_swa_fp16_to_i8(const std::vector<uint8_t>& fp16_bytes, std::vector<uint8_t>& out_i8) {
    out_i8.clear();
    if (fp16_bytes.empty()) return true;
    if ((fp16_bytes.size() & 255ULL) != 0) return false; // must be multiple of 128 FP16 elems (256B)
    const size_t n_elems = fp16_bytes.size() / 2ULL;
    const size_t n_groups = n_elems / 128ULL;
    const uint64_t raw_bytes = static_cast<uint64_t>(fp16_bytes.size());
    out_i8.resize(sizeof(uint64_t) + n_groups * (sizeof(float) + 128ULL));
    std::memcpy(out_i8.data(), &raw_bytes, sizeof(uint64_t));

    const auto* src = reinterpret_cast<const uint16_t*>(fp16_bytes.data());
    uint8_t* dst = out_i8.data() + sizeof(uint64_t);
    float tmp[128];
    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t* gp = src + g * 128ULL;
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = disk_spill_fp16_to_f32(gp[i]);
            tmp[i] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        std::memcpy(dst, &sc, sizeof(float));
        auto* qdst = reinterpret_cast<int8_t*>(dst + sizeof(float));
        for (int i = 0; i < 128; ++i) {
            int q = static_cast<int>(std::lrintf(tmp[i] * inv));
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qdst[i] = static_cast<int8_t>(q);
        }
        dst += sizeof(float) + 128ULL;
    }
    return true;
}

inline bool decompress_swa_i8_to_fp16(const std::vector<uint8_t>& in_i8, std::vector<uint8_t>& out_fp16) {
    out_fp16.clear();
    if (in_i8.empty()) return true;
    if (in_i8.size() < sizeof(uint64_t)) return false;
    uint64_t raw_bytes = 0;
    std::memcpy(&raw_bytes, in_i8.data(), sizeof(uint64_t));
    if ((raw_bytes & 255ULL) != 0) return false;
    const size_t n_groups = static_cast<size_t>(raw_bytes / 256ULL);
    if (in_i8.size() != sizeof(uint64_t) + n_groups * (sizeof(float) + 128ULL)) return false;

    out_fp16.resize(static_cast<size_t>(raw_bytes));
    const uint8_t* src = in_i8.data() + sizeof(uint64_t);
    auto* dst = reinterpret_cast<uint16_t*>(out_fp16.data());
    for (size_t g = 0; g < n_groups; ++g) {
        float sc = 0.0f;
        std::memcpy(&sc, src, sizeof(float));
        const auto* qsrc = reinterpret_cast<const int8_t*>(src + sizeof(float));
        uint16_t* gp = dst + g * 128ULL;
        for (int i = 0; i < 128; ++i) {
            gp[i] = disk_spill_f32_to_fp16(static_cast<float>(qsrc[i]) * sc);
        }
        src += sizeof(float) + 128ULL;
    }
    return true;
}

inline uint64_t disk_spill_fnv1a_update(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t compute_disk_spill_model_fp(const std::string& model_path, const MuseGlimmerConfig& cfg) {
    uint64_t h = 14695981039346656037ULL;
    std::filesystem::path mp(model_path);
    const std::string base = mp.filename().string();
    h = disk_spill_fnv1a_update(h, base.data(), base.size());
    const int32_t dims[8] = {
        cfg.hidden_size, cfg.num_layers, cfg.num_heads, cfg.num_kv_heads,
        cfg.head_dim, cfg.vocab_size, cfg.sliding_window, cfg.intermediate_size
    };
    h = disk_spill_fnv1a_update(h, dims, sizeof(dims));
    return h;
}

inline bool disk_spill_header_matches_config(const DiskSpillHeader& hdr, const DiskSpillConfig& cfg) {
    return hdr.magic == kDiskSpillMagic &&
           hdr.version == kDiskSpillVersion &&
           hdr.model_fp == cfg.model_fp &&
           hdr.kv_mode == cfg.kv_mode &&
           hdr.n_swa == cfg.n_swa &&
           hdr.n_glob == cfg.n_glob &&
           hdr.hkv == cfg.hkv &&
           hdr.hd == cfg.hd &&
           hdr.swa_cap == cfg.swa_cap &&
           hdr.kvarn_tile_bytes == cfg.kvarn_tile_bytes &&
           hdr.cur_pos > 0 &&
           hdr.n_pages >= 0;
}

inline uint64_t disk_spill_expected_file_bytes(const DiskSpillHeader& hdr) {
    uint64_t total = sizeof(DiskSpillHeader);
    auto add_checked = [&](uint64_t v) -> bool {
        if (v > UINT64_MAX - total) return false;
        total += v;
        return true;
    };
    if (hdr.hist_len > (UINT64_MAX / sizeof(int64_t))) return 0;
    if (!add_checked(hdr.hist_len * sizeof(int64_t))) return 0;
    if (!add_checked(hdr.swa_kv_bytes)) return 0;
    if (!add_checked(hdr.swa_ckpt_kv_bytes)) return 0;
    if (!add_checked(hdr.global_kv_bytes)) return 0;
    if (!add_checked(hdr.global_tail_bytes)) return 0;
    if (!add_checked(hdr.page_keys_bytes)) return 0;
    if (!add_checked(hdr.df2_kv_bytes)) return 0;
    if (!add_checked(hdr.df2_ckpt_kv_bytes)) return 0;
    return total;
}

inline uint64_t disk_spill_estimate_file_bytes(
    const DiskSpillPayload& p, bool compress_swa_i8 = false, bool omit_ckpts = false)
{
    uint64_t swa_b = uint64_t(p.swa_kv.size());
    if (compress_swa_i8 && !p.swa_kv.empty() && (p.swa_kv.size() & 255ULL) == 0) {
        swa_b = sizeof(uint64_t) + (uint64_t(p.swa_kv.size()) / 256ULL) * (sizeof(float) + 128ULL);
    }
    return uint64_t(sizeof(DiskSpillHeader)) +
           uint64_t(p.history_ids.size()) * sizeof(int64_t) +
           swa_b +
           (omit_ckpts ? 0ULL : uint64_t(p.swa_ckpt_kv.size())) +
           uint64_t(p.global_kv.size()) +
           uint64_t(p.global_tail.size()) +
           uint64_t(p.page_keys.size()) +
           uint64_t(p.df2_kv.size()) +
           (omit_ckpts ? 0ULL : uint64_t(p.df2_ckpt_kv.size()));
}

inline bool write_disk_spill_snapshot(
    const std::string& dir,
    const DiskSpillConfig& cfg,
    const DiskSpillPayload& p,
    uint64_t snap_id,
    std::string& out_path,
    uint64_t& out_bytes,
    bool compress_swa_i8 = false,
    bool omit_ckpts = false)
{
    out_path.clear();
    out_bytes = 0;
    if (dir.empty() || p.cur_pos <= 0 || p.history_ids.empty()) return false;

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    std::vector<uint8_t> swa_comp;
    const std::vector<uint8_t>* swa_ptr = &p.swa_kv;
    uint32_t flags = 0u;
    if (compress_swa_i8 && !p.swa_kv.empty() && compress_swa_fp16_to_i8(p.swa_kv, swa_comp)) {
        swa_ptr = &swa_comp;
        flags |= kDiskSpillFlagSwaInt8;
    }

    DiskSpillHeader hdr{};
    hdr.magic = kDiskSpillMagic;
    hdr.version = kDiskSpillVersion;
    hdr.model_fp = cfg.model_fp;
    hdr.kv_mode = cfg.kv_mode;
    hdr.n_swa = cfg.n_swa;
    hdr.n_glob = cfg.n_glob;
    hdr.hkv = cfg.hkv;
    hdr.hd = cfg.hd;
    hdr.swa_cap = cfg.swa_cap;
    hdr.kvarn_tile_bytes = cfg.kvarn_tile_bytes;
    hdr.cur_pos = p.cur_pos;
    hdr.last_prefill_compressed_from = p.last_prefill_compressed_from;
    hdr.swa_ckpt_pos = omit_ckpts ? 0 : p.swa_ckpt_pos;
    hdr.swa_ckpt_raw_pos = omit_ckpts ? 0 : p.swa_ckpt_raw_pos;
    hdr.n_pages = p.n_pages;
    hdr.df2_pos = p.df2_pos;
    hdr.df2_ckpt_pos = omit_ckpts ? 0 : p.df2_ckpt_pos;
    hdr.flags = flags;
    hdr.last_use_seq = p.last_use_seq;
    hdr.hist_len = static_cast<uint64_t>(p.history_ids.size());
    hdr.swa_kv_bytes = static_cast<uint64_t>(swa_ptr->size());
    hdr.swa_ckpt_kv_bytes = omit_ckpts ? 0ULL : static_cast<uint64_t>(p.swa_ckpt_kv.size());
    hdr.global_kv_bytes = static_cast<uint64_t>(p.global_kv.size());
    hdr.global_tail_bytes = static_cast<uint64_t>(p.global_tail.size());
    hdr.page_keys_bytes = static_cast<uint64_t>(p.page_keys.size());
    hdr.df2_kv_bytes = static_cast<uint64_t>(p.df2_kv.size());
    hdr.df2_ckpt_kv_bytes = omit_ckpts ? 0ULL : static_cast<uint64_t>(p.df2_ckpt_kv.size());

#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(::_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
    char tmp_name[128];
    char final_name[128];
    std::snprintf(tmp_name, sizeof(tmp_name), ".tmp_mg_snap_%lu_%llu.bin",
                  pid, static_cast<unsigned long long>(snap_id));
    std::snprintf(final_name, sizeof(final_name), "mg_snap_%016llx_%08llu_%llu.bin",
                  static_cast<unsigned long long>(cfg.model_fp),
                  static_cast<unsigned long long>(p.last_use_seq),
                  static_cast<unsigned long long>(snap_id));

    const std::filesystem::path tmp_path = std::filesystem::path(dir) / tmp_name;
    const std::filesystem::path fin_path = std::filesystem::path(dir) / final_name;

    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        auto wr = [&](const void* ptr, size_t n) -> bool {
            if (n == 0) return true;
            f.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
            return f.good();
        };
        const bool ok =
            wr(&hdr, sizeof(hdr)) &&
            wr(p.history_ids.data(), p.history_ids.size() * sizeof(int64_t)) &&
            wr(swa_ptr->data(), swa_ptr->size()) &&
            wr(p.swa_ckpt_kv.data(), omit_ckpts ? 0 : p.swa_ckpt_kv.size()) &&
            wr(p.global_kv.data(), p.global_kv.size()) &&
            wr(p.global_tail.data(), p.global_tail.size()) &&
            wr(p.page_keys.data(), p.page_keys.size()) &&
            wr(p.df2_kv.data(), p.df2_kv.size()) &&
            wr(p.df2_ckpt_kv.data(), omit_ckpts ? 0 : p.df2_ckpt_kv.size());
        f.flush();
        if (!ok || !f.good()) {
            f.close();
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }

    std::filesystem::rename(tmp_path, fin_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    out_path = fin_path.string();
    out_bytes = disk_spill_expected_file_bytes(hdr);
    return true;
}

inline void scan_disk_spill_dir(
    const std::string& dir,
    const DiskSpillConfig& cfg,
    std::vector<DiskSpillIndexEntry>& out_entries)
{
    out_entries.clear();
    if (dir.empty()) return;

    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec) return;

    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec) || ec) continue;
        const std::string fname = de.path().filename().string();
        if (fname.rfind(".tmp_mg_snap_", 0) == 0) {
            std::filesystem::remove(de.path(), ec);
            continue;
        }
        if (fname.rfind("mg_snap_", 0) != 0) continue;
        if (fname.size() < 4 || fname.compare(fname.size() - 4, 4, ".bin") != 0) continue;

        const uint64_t fsz = de.file_size(ec);
        if (ec || fsz < sizeof(DiskSpillHeader)) continue;

        std::ifstream f(de.path(), std::ios::binary);
        if (!f) continue;
        DiskSpillHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f.good()) continue;
        if (!disk_spill_header_matches_config(hdr, cfg)) continue;

        const uint64_t exp_sz = disk_spill_expected_file_bytes(hdr);
        if (exp_sz == 0 || exp_sz != fsz || hdr.hist_len == 0 || hdr.hist_len > 2000000ULL) continue;

        DiskSpillIndexEntry entry;
        entry.path = de.path().string();
        entry.file_bytes = fsz;
        entry.hdr = hdr;
        entry.history_ids.resize(static_cast<size_t>(hdr.hist_len));
        f.read(reinterpret_cast<char*>(entry.history_ids.data()),
               static_cast<std::streamsize>(hdr.hist_len * sizeof(int64_t)));
        if (!f.good()) continue;
        out_entries.push_back(std::move(entry));
    }

    std::sort(out_entries.begin(), out_entries.end(),
              [](const DiskSpillIndexEntry& a, const DiskSpillIndexEntry& b) {
                  return a.hdr.last_use_seq < b.hdr.last_use_seq;
              });
}

inline bool read_disk_spill_payload(
    const std::string& path,
    const DiskSpillConfig& cfg,
    DiskSpillPayload& out)
{
    out = DiskSpillPayload{};
    if (path.empty()) return false;

    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < sizeof(DiskSpillHeader)) return false;

    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    DiskSpillHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f.good() || !disk_spill_header_matches_config(hdr, cfg)) return false;
    const uint64_t exp_sz = disk_spill_expected_file_bytes(hdr);
    if (exp_sz == 0 || exp_sz != fsz) return false;

    auto rd_vec = [&](std::vector<uint8_t>& v, uint64_t n) -> bool {
        v.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n));
        return f.good();
    };

    out.cur_pos = hdr.cur_pos;
    out.last_prefill_compressed_from = hdr.last_prefill_compressed_from;
    out.swa_ckpt_pos = hdr.swa_ckpt_pos;
    out.swa_ckpt_raw_pos = hdr.swa_ckpt_raw_pos;
    out.n_pages = hdr.n_pages;
    out.df2_pos = hdr.df2_pos;
    out.df2_ckpt_pos = hdr.df2_ckpt_pos;
    out.last_use_seq = hdr.last_use_seq;

    out.history_ids.resize(static_cast<size_t>(hdr.hist_len));
    if (hdr.hist_len > 0) {
        f.read(reinterpret_cast<char*>(out.history_ids.data()),
               static_cast<std::streamsize>(hdr.hist_len * sizeof(int64_t)));
        if (!f.good()) return false;
    }
    if ((hdr.flags & kDiskSpillFlagSwaInt8) != 0u) {
        std::vector<uint8_t> swa_raw;
        if (!rd_vec(swa_raw, hdr.swa_kv_bytes)) return false;
        if (!decompress_swa_i8_to_fp16(swa_raw, out.swa_kv)) return false;
    } else {
        if (!rd_vec(out.swa_kv, hdr.swa_kv_bytes)) return false;
    }
    return rd_vec(out.swa_ckpt_kv, hdr.swa_ckpt_kv_bytes) &&
           rd_vec(out.global_kv, hdr.global_kv_bytes) &&
           rd_vec(out.global_tail, hdr.global_tail_bytes) &&
           rd_vec(out.page_keys, hdr.page_keys_bytes) &&
           rd_vec(out.df2_kv, hdr.df2_kv_bytes) &&
           rd_vec(out.df2_ckpt_kv, hdr.df2_ckpt_kv_bytes);
}

} // namespace muse_glimmer
} // namespace hf
