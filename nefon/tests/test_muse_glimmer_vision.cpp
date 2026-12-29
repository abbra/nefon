#include "muse_glimmer_vision.hpp"
#include "serve_cli.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <vector>

using namespace hf;
using namespace hf::muse_glimmer;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_pos_embed_identity() {
    constexpr int G = 4;
    constexpr int H = 3;
    std::vector<float> table(G * G * H);
    for (int i = 0; i < G * G * H; ++i) {
        table[static_cast<size_t>(i)] = static_cast<float>(i + 1) * 0.25f;
    }
    std::vector<float> out;
    MuseGlimmerVisionTower::interp_pos_embed_muse(table.data(), G, H, G, G, out);
    CHECK(out.size() == table.size());
    for (size_t i = 0; i < table.size(); ++i) {
        CHECK(std::fabs(out[i] - table[i]) < 1e-5f);
    }
}

void test_pos_embed_swapped_wh_non_square() {
    // Verify swapped (w, h) bilinear sampling with align_corners=False:
    // Table is 2x2 with linear coordinates f(y, x) = 10*y + x.
    // For gh=2, gw=4: raster patch p has row_p = p / 2 (over gw=4), col_p = p % 2 (over gh=2).
    // At p=0: row_p=0, col_p=0 -> iy_norm=(0.5/4)*2 - 0.5 = -0.25 (zero-padded out-of-bounds weight 0.25)
    //                             ix_norm=(0.5/2)*2 - 0.5 = 0.0 -> exact x=0.
    constexpr int G = 2;
    constexpr int H = 1;
    const float table[4] = {1.0f, 2.0f, 11.0f, 12.0f}; // (y=0,x=0)=1, (0,1)=2, (1,0)=11, (1,1)=12
    std::vector<float> out;
    MuseGlimmerVisionTower::interp_pos_embed_muse(table, G, H, /*gh=*/2, /*gw=*/4, out, /*swap_wh=*/true);
    CHECK(out.size() == 8);
    // p=0: row_p=0 (y=-0.25 -> 0.75 * y0), col_p=0 (x=0 -> x0): 0.75 * 1.0 = 0.75
    CHECK(std::fabs(out[0] - 0.75f) < 1e-5f);
    // p=1: row_p=0 (y=-0.25 -> 0.75 * y0), col_p=1 (x=1 -> x1): 0.75 * 2.0 = 1.50
    CHECK(std::fabs(out[1] - 1.50f) < 1e-5f);
    // p=2: row_p=1 (y=(1.5/4)*2 - 0.5 = 0.25 -> 0.75*y0 + 0.25*y1), col_p=0 (x=0): 0.75*1 + 0.25*11 = 3.5
    CHECK(std::fabs(out[2] - 3.50f) < 1e-5f);
}

void test_window_perm_bijection_and_sizes() {
    std::vector<int> perm;
    std::vector<std::pair<int, int>> bounds;
    MuseGlimmerVisionTower::build_window_perm(/*T=*/2, /*gh=*/40, /*gw=*/36, /*win_p=*/32, perm, bounds);
    CHECK(perm.size() == static_cast<size_t>(2 * 40 * 36));
    CHECK(bounds.size() == 8); // 4 windows per frame * 2 frames

    // Expected per-frame window sizes: 32*32=1024, 32*4=128, 8*32=256, 8*4=32
    const int exp_sizes[4] = {1024, 128, 256, 32};
    int cur = 0;
    for (int f = 0; f < 2; ++f) {
        for (int w = 0; w < 4; ++w) {
            const auto& b = bounds[static_cast<size_t>(f * 4 + w)];
            CHECK(b.first == cur);
            CHECK((b.second - b.first) == exp_sizes[w]);
            cur = b.second;
        }
    }
    CHECK(cur == 2 * 40 * 36);

    std::vector<int> sorted = perm;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
        CHECK(sorted[i] == static_cast<int>(i));
    }
}

void test_config_json_vision_fields() {
    ServeCliOptions opt;
    nlohmann::json j = {
        {"mmproj", "/tmp/fake-mmproj.gguf"},
        {"vision", false},
        {"vision_max_pixels", 262144},
        {"vision_min_pixels", 16384},
        {"vision_max_attachments", 4}
    };
    apply_serve_config_json(j, opt);
    CHECK(opt.mmproj_path == "/tmp/fake-mmproj.gguf");
    CHECK(opt.scfg.vision_enabled == false);
    CHECK(opt.scfg.vision_max_pixels == 262144);
    CHECK(opt.scfg.vision_min_pixels == 16384);
    CHECK(opt.scfg.vision_max_attachments == 4);
}

void test_real_mmproj_if_available() {
    std::string path;
    if (const char* env = std::getenv("NEFON_TEST_MMPROJ"); env && env[0] != '\0') {
        path = env;
    } else {
        const std::string local_default =
            "/home/abokovoy/src/nefon/models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
        if (std::filesystem::exists(local_default)) {
            path = local_default;
        }
    }
    if (path.empty()) {
        std::printf("[SKIP] test_real_mmproj_if_available (no mmproj GGUF found)\n");
        return;
    }

    MuseGlimmerVisionTower vt;
    vt.load_from_gguf(path);
    CHECK(vt.loaded());
    CHECK(vt.config().depth == 50);
    CHECK(vt.config().hidden_size == 1536);
    CHECK(vt.config().out_hidden_size == 6656);
    CHECK(vt.config().patch_size == 14);
    CHECK(vt.config().spatial_merge_size == 2);

    // Tiny 56x56 synthetic gradient image (4x4 patches -> 2x2 = 4 visual tokens)
    VideoClip clip;
    clip.kind = VisualKind::Image;
    VideoFrame fr;
    fr.width = 56;
    fr.height = 56;
    fr.rgb.resize(56 * 56 * 3);
    for (int y = 0; y < 56; ++y) {
        for (int x = 0; x < 56; ++x) {
            const size_t idx = static_cast<size_t>((y * 56 + x) * 3);
            fr.rgb[idx + 0] = static_cast<uint8_t>((x * 255) / 55);
            fr.rgb[idx + 1] = static_cast<uint8_t>((y * 255) / 55);
            fr.rgb[idx + 2] = static_cast<uint8_t>(((x + y) * 127) / 55);
        }
    }
    clip.frames.push_back(std::move(fr));

    const PreprocessedClip pp = preprocess_clip(clip, vt.preprocess_config());
    CHECK(vt.output_token_count(pp, false) == 4);

    const std::vector<float> emb = vt.embed(pp, false);
    CHECK(emb.size() == static_cast<size_t>(4 * 6656));

    // Every row must be finite and unit-RMS (perception_emb_norm).
    for (int r = 0; r < 4; ++r) {
        double ss = 0.0;
        for (int c = 0; c < 6656; ++c) {
            const float v = emb[static_cast<size_t>(r * 6656 + c)];
            CHECK(std::isfinite(v));
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const double rms = std::sqrt(ss / 6656.0);
        CHECK(std::fabs(rms - 1.0) < 1e-2);
    }
    // Distinct spatial quadrants should produce distinct embeddings.
    double diff01 = 0.0;
    for (int c = 0; c < 6656; ++c) {
        diff01 += std::fabs(emb[static_cast<size_t>(c)] - emb[static_cast<size_t>(6656 + c)]);
    }
    CHECK(diff01 > 10.0);
    std::printf("[PASS] test_real_mmproj_if_available (4x6656 finite unit-RMS, L1(tok0,tok1)=%.1f)\n", diff01);

    if (const char* gpu_t = std::getenv("NEFON_TEST_GPU_VISION"); gpu_t && gpu_t[0] && std::atoi(gpu_t) != 0) {
        CHECK(vt.init_gpu(0));
        CHECK(vt.gpu_enabled());
        const std::vector<float> gpu_emb = vt.embed(pp, false);
        CHECK(gpu_emb.size() == emb.size());
        double dot = 0.0, n_cpu = 0.0, n_gpu = 0.0;
        double max_abs = 0.0;
        for (size_t i = 0; i < emb.size(); ++i) {
            CHECK(std::isfinite(gpu_emb[i]));
            dot += double(emb[i]) * double(gpu_emb[i]);
            n_cpu += double(emb[i]) * double(emb[i]);
            n_gpu += double(gpu_emb[i]) * double(gpu_emb[i]);
            max_abs = std::max(max_abs, std::fabs(double(emb[i]) - double(gpu_emb[i])));
        }
        const double cos_sim = dot / (std::sqrt(n_cpu * n_gpu) + 1e-12);
        std::printf("[GPU PARITY] cos_sim=%.6f max_abs=%.4f\n", cos_sim, max_abs);
        CHECK(cos_sim > 0.995);
        vt.release_gpu();
        CHECK(!vt.gpu_enabled());
    }
}

} // namespace

void test_vision_disk_cache() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "nefon_test_vision_disk_cache";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    const std::string dir = tmp.string();
    const uint64_t fp = 0x123456789ABCDEF0ULL;
    const int H = 64;

    VisionDiskCache::DiskEntry in;
    in.num_groups = 2;
    in.tokens_per_group = 4;
    in.timestamps = {"00:00", "00:02"};
    in.embeds.resize(size_t(in.num_groups * in.tokens_per_group * H));
    for (size_t i = 0; i < in.embeds.size(); ++i) {
        in.embeds[i] = static_cast<float>(i) * 0.125f - 10.0f;
    }

    CHECK(VisionDiskCache::save(dir, fp, 111ULL, 222ULL, VisualKind::Video, H, in, 1ULL << 20));
    VisionDiskCache::DiskEntry out;
    CHECK(VisionDiskCache::load(dir, fp, 111ULL, 222ULL, VisualKind::Video, H, out));
    CHECK(out.num_groups == in.num_groups);
    CHECK(out.tokens_per_group == in.tokens_per_group);
    CHECK(out.timestamps == in.timestamps);
    CHECK(out.embeds == in.embeds); // bit-exact FP32!

    // Mismatched fingerprint or hidden size must miss
    VisionDiskCache::DiskEntry miss;
    CHECK(!VisionDiskCache::load(dir, fp ^ 1ULL, 111ULL, 222ULL, VisualKind::Video, H, miss));
    CHECK(!VisionDiskCache::load(dir, fp, 111ULL, 222ULL, VisualKind::Video, H + 1, miss));
    CHECK(!VisionDiskCache::load(dir, fp, 111ULL, 222ULL, VisualKind::Image, H, miss));

    // Corrupting a payload byte must fail FNV-64 verification
    const std::string p1 = VisionDiskCache::entry_path(dir, fp, 111ULL, 222ULL, VisualKind::Video);
    {
        std::fstream cf(p1, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(cf.is_open());
        cf.seekg(-4, std::ios::end);
        char b = 0;
        cf.read(&b, 1);
        b ^= 0x5A;
        cf.seekp(-4, std::ios::end);
        cf.write(&b, 1);
    }
    CHECK(!VisionDiskCache::load(dir, fp, 111ULL, 222ULL, VisualKind::Video, H, miss));

    // LRU pruning: budget fits 1 entry (~2.1 KiB) -> saving 2nd entry must evict 1st
    const uint64_t one_entry_sz = static_cast<uint64_t>(in.embeds.size() * sizeof(float)) + 256ULL;
    CHECK(VisionDiskCache::save(dir, fp, 333ULL, 444ULL, VisualKind::Image, H, in, one_entry_sz + 512ULL));
    CHECK(VisionDiskCache::save(dir, fp, 555ULL, 666ULL, VisualKind::Image, H, in, one_entry_sz + 512ULL));
    CHECK(VisionDiskCache::load(dir, fp, 555ULL, 666ULL, VisualKind::Image, H, out));
    CHECK(!VisionDiskCache::load(dir, fp, 333ULL, 444ULL, VisualKind::Image, H, miss));

    fs::remove_all(tmp, ec);
    std::printf("[PASS] test_vision_disk_cache (round-trip bit-exact, fp/corrupt reject, LRU prune)\n");
}

int main() {
    test_pos_embed_identity();
    test_pos_embed_swapped_wh_non_square();
    test_window_perm_bijection_and_sizes();
    test_config_json_vision_fields();
    test_vision_disk_cache();
    test_real_mmproj_if_available();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_muse_glimmer_vision: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_muse_glimmer_vision: ALL PASSED\n");
    return 0;
}
