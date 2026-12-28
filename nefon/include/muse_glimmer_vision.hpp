#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "video_ingest.hpp"

namespace hf {
namespace muse_glimmer {

// CPU host-RAM vision encoder for Muse-Glimmer-1.5-30B (mmproj-Muse-Glimmer-1.5-30B-*.gguf).
//
// Zero VRAM overhead: keeps the GGUF mmproj file mmap'd and dequantizes each layer's
// quantized weight matrices (Q4_1 / Q8_0 / BF16 / F16 / F32) on the fly across an OpenMP
// thread team into a single reusable ~55 MiB transposed scratch buffer.
//
// Exact architecture (verified against HuggingFace MuseGlimmerVisionModel & llama.cpp):
//   - patch_embed: Conv3d (C=3, tp=2, P=14x14 -> 1536, no bias) via v.patch_embd.weight{,.1}
//   - pos_embed  : [32x32, 1536] bilinear (align_corners=False, padding=zeros, swapped w/h)
//   - ln_pre     : LayerNorm(1536, eps=1e-5)
//   - window perm: 32x32 patch windows per frame (window_size = 448 px)
//   - 50 blocks  : pre-LN attention (16 heads, head_dim=96, 1-indexed 2D axial RoPE with
//                  width in first half and height in second half; every 4th + last layer
//                  global full-frame, all others window_attention) + pre-LN GELU(erf) MLP
//                  (1536 -> 8960 -> 1536)
//   - inv_perm + ln_post: LayerNorm(1536, eps=1e-5)
//   - pixel_shuffle: 2x2 spatial gather, channel-outer layout [c*4 + s] -> 6144
//   - projector  : mm.0 (6144->4096) -> GELU(erf) -> mm.1 (4096->4096) -> GELU(erf)
//                  -> mm.2 (4096->6656) -> weightless RMSNorm (perception_emb_norm, eps=1e-5)
// Output: [N_out, 6656] FP32 row-major, one row per <|patch|> / <|video|> token.
class MuseGlimmerVisionTower {
public:
    struct Config {
        int depth = 50;
        int hidden_size = 1536;
        int num_heads = 16;
        int intermediate_size = 8960;
        int projector_hidden_size = 4096;
        int out_hidden_size = 6656;
        int patch_size = 14;
        int spatial_merge_size = 2;
        int temporal_patch_size = 2;
        int in_channels = 3;
        int pos_grid = 32;            // 32x32 learned position grid (window = 32 patches = 448 px)
        int sparse_factor = 4;        // every 4th + last layer is global full-frame attention
        int video_pool_factor = 2;    // video_compression_ratio=4 -> 2x2 avg pool before pixel_shuffle
        bool swap_pos_wh = false;     // true for muse-glimmer 1.0, false for muse-glimmer-1.5
        float rope_theta = 10000.0f;
        float ln_eps = 1e-5f;
        float text_rms_eps = 1e-5f;
        float image_mean[3] = {0.5f, 0.5f, 0.5f};
        float image_std[3]  = {0.5f, 0.5f, 0.5f};
    };

    MuseGlimmerVisionTower() = default;
    ~MuseGlimmerVisionTower();

    MuseGlimmerVisionTower(const MuseGlimmerVisionTower&) = delete;
    MuseGlimmerVisionTower& operator=(const MuseGlimmerVisionTower&) = delete;

    // Load mmproj-Muse-Glimmer-*.gguf (keeps file mmap'd; ~24 MiB host RAM for F32 norms/biases).
    void load_from_gguf(const std::string& gguf_path);

    // Optional streaming GPU acceleration (CUDA + ROCm/HIP) using a pre-allocated StaticGpuArena
    // (~260-395 MiB VRAM, zero runtime cudaMalloc). Returns true if GPU ViT is active; returns
    // false (staying on CPU) when NEFON_VISION_CPU=1 or insufficient free VRAM.
    bool init_gpu(int device_id = 0);
    void release_gpu();
    bool gpu_enabled() const { return gpu_ctx_ != nullptr; }

    bool loaded() const { return loaded_; }
    const Config& config() const { return cfg_; }
    const std::string& gguf_path() const { return gguf_path_; }

    VisualPreprocessConfig preprocess_config() const {
        VisualPreprocessConfig pcfg;
        pcfg.patch_size = cfg_.patch_size;
        pcfg.temporal_patch_size = cfg_.temporal_patch_size;
        pcfg.merge_size = cfg_.spatial_merge_size;
        for (int c = 0; c < 3; ++c) {
            pcfg.mean[c] = cfg_.image_mean[c];
            pcfg.std[c]  = cfg_.image_std[c];
        }
        return pcfg;
    }

    // Number of merged output tokens for a preprocessed clip.
    int output_token_count(const PreprocessedClip& pp, bool is_video = false) const;

    // Embed preprocessed frames ([T, tp, H, W, 3]) into [N_out, out_hidden_size] FP32 rows.
    // Thread-safe (serialized internally via mutex so concurrent HTTP workers do not oversubscribe OpenMP).
    std::vector<float> embed(const PreprocessedClip& pp, bool is_video = false) const;

    // Helpers exposed for unit testing.
    static void interp_pos_embed_muse(
        const float* pos_table, int pos_grid, int hidden,
        int gh, int gw, std::vector<float>& out, bool swap_wh = false);
    static void build_window_perm(
        int T, int gh, int gw, int win_p,
        std::vector<int>& sp_perm,
        std::vector<std::pair<int, int>>& win_bounds);

private:
    struct RawMatrix {
        const void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;   // out features (N)
        int cols = 0;   // in features (K)
    };

    struct BlockMeta {
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> q_b, k_b, v_b, out_b;
        std::vector<float> fc1_b, fc2_b;
        RawMatrix q_w, k_w, v_w, out_w;
        RawMatrix fc1_w, fc2_w;
    };

    Config cfg_;
    bool loaded_ = false;
    std::string gguf_path_;
    GgufLoader gguf_;

    // Small F32 host tensors (~24 MiB total)
    std::vector<float> patch_embed_w0_; // [H, C, P, P]
    std::vector<float> patch_embed_w1_; // [H, C, P, P] (optional; if empty, reuse w0)
    std::vector<float> pos_embed_;      // [pos_grid * pos_grid, H]
    std::vector<float> pre_ln_w_, pre_ln_b_;
    std::vector<float> post_ln_w_, post_ln_b_;
    std::vector<BlockMeta> blocks_;

    RawMatrix mm0_w_; // [4096, 6144]
    RawMatrix mm1_w_; // [4096, 4096]
    RawMatrix mm2_w_; // [6656, 4096]

    struct GpuContext;
    GpuContext* gpu_ctx_ = nullptr;
    bool embed_gpu(const PreprocessedClip& pp, bool is_video, std::vector<float>& out) const;
};

// Cross-restart atomic disk cache for encoded Vision embeddings (exact FP32, FNV-64 verified, LRU capped).
// Default directory: $HOME/.cache/nefon/vision (override: NEFON_VISION_CACHE_DIR, disable: NEFON_VISION_DISK_CACHE=0).
class VisionDiskCache {
public:
    struct DiskEntry {
        int num_groups = 1;
        int tokens_per_group = 0;
        std::vector<std::string> timestamps;
        std::vector<float> embeds;
    };

    static bool enabled() {
        const char* e = std::getenv("NEFON_VISION_DISK_CACHE");
        if (e && e[0] != '\0' && (e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F')) {
            return false;
        }
        return true;
    }

    static std::string resolve_dir() {
        if (!enabled()) return {};
        if (const char* d = std::getenv("NEFON_VISION_CACHE_DIR"); d && d[0] != '\0') {
            return std::string(d);
        }
        const char* home = std::getenv("HOME");
        if (!home || home[0] == '\0') return {};
        return std::string(home) + "/.cache/nefon/vision";
    }

    static uint64_t max_bytes() {
        if (const char* mb = std::getenv("NEFON_VISION_DISK_CACHE_MB"); mb && mb[0] != '\0') {
            const long long v = std::atoll(mb);
            if (v <= 0) return 0ULL;
            return static_cast<uint64_t>(v) << 20;
        }
        return 1024ULL << 20; // 1 GiB default (~52 full 729x6656 images)
    }

    static uint64_t model_fingerprint(const MuseGlimmerVisionTower& vt) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        const auto& cfg = vt.config();
        mix(static_cast<uint64_t>(cfg.hidden_size));
        mix(static_cast<uint64_t>(cfg.out_hidden_size));
        mix(static_cast<uint64_t>(cfg.depth));
        mix(static_cast<uint64_t>(cfg.patch_size));
        mix(static_cast<uint64_t>(cfg.spatial_merge_size));
        mix(static_cast<uint64_t>(cfg.temporal_patch_size));
        const std::string& gp = vt.gguf_path();
        for (unsigned char c : gp) mix(c);
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(gp, ec);
        if (!ec) mix(static_cast<uint64_t>(fsz));
        return h;
    }

    static std::string entry_path(
        const std::string& dir, uint64_t model_fp, uint64_t h1, uint64_t h2, VisualKind kind)
    {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%016llx_%016llx_%016llx_%u.nvis",
                      static_cast<unsigned long long>(model_fp),
                      static_cast<unsigned long long>(h1),
                      static_cast<unsigned long long>(h2),
                      static_cast<unsigned>(kind == VisualKind::Video ? 1u : 0u));
        return dir + "/" + std::string(buf);
    }

    static bool load(
        const std::string& dir, uint64_t model_fp, uint64_t h1, uint64_t h2,
        VisualKind kind, int expected_hidden, DiskEntry& out)
    {
        if (dir.empty()) return false;
        const std::string path = entry_path(dir, model_fp, h1, h2, kind);
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        Header hdr{};
        if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (hdr.magic != kMagic || hdr.version != kVersion ||
            hdr.model_fp != model_fp || hdr.h1 != h1 || hdr.h2 != h2 ||
            hdr.kind != (kind == VisualKind::Video ? 1u : 0u) ||
            hdr.out_hidden_size != expected_hidden ||
            hdr.num_groups <= 0 || hdr.tokens_per_group < 0 ||
            hdr.n_timestamps > 4096u || hdr.n_floats > (1ULL << 28)) {
            return false;
        }
        const uint64_t exp_floats =
            static_cast<uint64_t>(hdr.num_groups) *
            static_cast<uint64_t>(hdr.tokens_per_group) *
            static_cast<uint64_t>(expected_hidden);
        if (hdr.n_floats != exp_floats) return false;

        std::vector<std::string> ts;
        ts.reserve(hdr.n_timestamps);
        uint64_t chk = 14695981039346656037ULL;
        for (uint32_t i = 0; i < hdr.n_timestamps; ++i) {
            uint32_t slen = 0;
            if (!f.read(reinterpret_cast<char*>(&slen), sizeof(slen)) || slen > 256u) return false;
            std::string s(slen, '\0');
            if (slen > 0 && !f.read(s.data(), slen)) return false;
            chk = fnv64_bytes(chk, s.data(), slen);
            ts.push_back(std::move(s));
        }

        std::vector<float> emb(static_cast<size_t>(hdr.n_floats));
        if (hdr.n_floats > 0) {
            if (!f.read(reinterpret_cast<char*>(emb.data()), static_cast<std::streamsize>(hdr.n_floats * sizeof(float)))) {
                return false;
            }
            chk = fnv64_bytes(chk, emb.data(), static_cast<size_t>(hdr.n_floats * sizeof(float)));
        }
        if (chk != hdr.payload_fnv64) return false;

        out.num_groups = hdr.num_groups;
        out.tokens_per_group = hdr.tokens_per_group;
        out.timestamps = std::move(ts);
        out.embeds = std::move(emb);

        std::error_code ec;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    static bool save(
        const std::string& dir, uint64_t model_fp, uint64_t h1, uint64_t h2,
        VisualKind kind, int out_hidden_size, const DiskEntry& in, uint64_t budget_bytes)
    {
        if (dir.empty() || budget_bytes == 0ULL) return false;
        const uint64_t est_bytes = sizeof(Header) + in.embeds.size() * sizeof(float);
        if (est_bytes > budget_bytes) return false;

        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;

        Header hdr{};
        hdr.magic = kMagic;
        hdr.version = kVersion;
        hdr.model_fp = model_fp;
        hdr.h1 = h1;
        hdr.h2 = h2;
        hdr.kind = (kind == VisualKind::Video) ? 1u : 0u;
        hdr.num_groups = in.num_groups;
        hdr.tokens_per_group = in.tokens_per_group;
        hdr.out_hidden_size = out_hidden_size;
        hdr.n_timestamps = static_cast<uint32_t>(in.timestamps.size());
        hdr.n_floats = static_cast<uint64_t>(in.embeds.size());

        uint64_t chk = 14695981039346656037ULL;
        for (const auto& s : in.timestamps) chk = fnv64_bytes(chk, s.data(), s.size());
        if (!in.embeds.empty()) {
            chk = fnv64_bytes(chk, in.embeds.data(), in.embeds.size() * sizeof(float));
        }
        hdr.payload_fnv64 = chk;

        const std::string final_path = entry_path(dir, model_fp, h1, h2, kind);
        static std::atomic<uint64_t> tmp_seq{0};
        const std::string tmp_path = final_path + ".tmp." + std::to_string(++tmp_seq);

        {
            std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
            if (!f.is_open()) return false;
            f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            for (const auto& s : in.timestamps) {
                const uint32_t slen = static_cast<uint32_t>(s.size());
                f.write(reinterpret_cast<const char*>(&slen), sizeof(slen));
                if (slen > 0) f.write(s.data(), slen);
            }
            if (!in.embeds.empty()) {
                f.write(reinterpret_cast<const char*>(in.embeds.data()),
                        static_cast<std::streamsize>(in.embeds.size() * sizeof(float)));
            }
            f.flush();
            if (!f.good()) {
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        prune_lru(dir, budget_bytes, final_path);
        return true;
    }

    static void prune_lru(const std::string& dir, uint64_t budget_bytes, const std::string& keep_path = {}) {
        struct Item {
            std::filesystem::path path;
            uint64_t size = 0;
            std::filesystem::file_time_type mtime{};
        };
        std::vector<Item> items;
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const auto p = de.path();
            if (p.extension() != ".nvis") continue;
            const uint64_t sz = static_cast<uint64_t>(de.file_size(ec));
            if (ec) continue;
            const auto mt = de.last_write_time(ec);
            items.push_back({p, sz, mt});
            total += sz;
        }
        if (total <= budget_bytes) return;
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.mtime < b.mtime;
        });
        for (const auto& it : items) {
            if (total <= budget_bytes) break;
            if (!keep_path.empty() && it.path.string() == keep_path) continue;
            if (std::filesystem::remove(it.path, ec)) {
                total = (total >= it.size) ? (total - it.size) : 0ULL;
            }
        }
    }

private:
    static constexpr uint32_t kMagic = 0x5349564Eu; // "NVIS"
    static constexpr uint32_t kVersion = 1u;

    struct Header {
        uint32_t magic = 0;
        uint32_t version = 0;
        uint64_t model_fp = 0;
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        uint32_t kind = 0;
        int32_t  num_groups = 0;
        int32_t  tokens_per_group = 0;
        int32_t  out_hidden_size = 0;
        uint32_t n_timestamps = 0;
        uint64_t n_floats = 0;
        uint64_t payload_fnv64 = 0;
    };

    static uint64_t fnv64_bytes(uint64_t h, const void* data, size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

} // namespace muse_glimmer
} // namespace hf
