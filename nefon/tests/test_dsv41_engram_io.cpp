// Pure-CPU bit-exact parity & NVMe throughput test for Dsv41EngramReader (NEF-08c):
//   1. Synthetic 2-layer safetensors parity: RAM reference == io_uring == pread fallback,
//      covering scales-in-RAM ON/OFF, intra-batch duplicates, out-of-bounds rows,
//      16-way sharded clock cache hits/evictions, and concurrent L1+L14 batches across
//      batch sizes {1, 24, 64, 192, 4096, 32768}.
//   2. Optional `--bench-model <model_dir>` cold-row NVMe throughput A/B benchmark
//      (io_uring=1 vs io_uring=0) on 196,608 rows (8K prefill chunk) with 0 GPU VRAM required.

#include "dsv41_weights.cuh"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace hf::dsv41;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [ok]   %s\n", msg);
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

void write_synthetic_engram_safetensors(
    const fs::path& path, int layer_id, int64_t num_rows,
    const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales
) {
    const size_t c_bytes = static_cast<size_t>(num_rows) * 256ULL;
    const size_t s_bytes = static_cast<size_t>(num_rows) * 8ULL;
    const std::string kw = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string ks = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    std::string hdr = "{\"" + kw + "\":{\"dtype\":\"F8_E4M3\",\"shape\":[" + std::to_string(num_rows) +
                      ",256],\"data_offsets\":[0," + std::to_string(c_bytes) + "]},\"" +
                      ks + "\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(num_rows) +
                      ",8],\"data_offsets\":[" + std::to_string(c_bytes) + "," +
                      std::to_string(c_bytes + s_bytes) + "]}}";
    uint64_t hlen = hdr.size();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ofs.write(reinterpret_cast<const char*>(codes.data()), static_cast<std::streamsize>(c_bytes));
    ofs.write(reinterpret_cast<const char*>(scales.data()), static_cast<std::streamsize>(s_bytes));
}

void run_synthetic_tests() {
    constexpr int64_t kRows = 16384;
    const fs::path tmp_root = fs::temp_directory_path() / "nefon_test_dsv41_engram_io";
    const fs::path eng_dir = tmp_root / "engram";
    fs::remove_all(tmp_root);
    fs::create_directories(eng_dir);

    std::vector<uint8_t> ref_c[2], ref_s[2];
    for (int li = 0; li < 2; ++li) {
        ref_c[li].resize(static_cast<size_t>(kRows) * 256ULL);
        ref_s[li].resize(static_cast<size_t>(kRows) * 8ULL);
        uint64_t s = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(li + 7);
        for (size_t i = 0; i < ref_c[li].size(); ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            ref_c[li][i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
        }
        for (size_t i = 0; i < ref_s[li].size(); ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            ref_s[li][i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
        }
    }
    write_synthetic_engram_safetensors(eng_dir / "model-00047-of-00048.safetensors", 1,  kRows, ref_c[0], ref_s[0]);
    write_synthetic_engram_safetensors(eng_dir / "model-00048-of-00048.safetensors", 14, kRows, ref_c[1], ref_s[1]);

    Dsv41Config cfg{};
    cfg.engram_layer_ids = {1, 14};

    auto verify_mode = [&](const char* label, bool use_uring, bool scales_in_ram, size_t cache_cap) {
        ::setenv("NEFON_DSV41_ENGRAM_IO_URING", use_uring ? "1" : "0", 1);
        if (scales_in_ram) ::unsetenv("NEFON_DSV41_ENGRAM_NO_SCALE_RAM");
        else ::setenv("NEFON_DSV41_ENGRAM_NO_SCALE_RAM", "1", 1);
        ::unsetenv("NEFON_DSV41_ENGRAM_CACHE_ROWS");
        ::unsetenv("NEFON_DSV41_ENGRAM_THREADS");

        Dsv41EngramReader rdr;
        rdr.open(tmp_root.string(), cfg, /*io_threads=*/8, cache_cap);
        check(rdr.is_open(), (std::string(label) + ": opened cleanly").c_str());
        if (!use_uring) {
            check(!rdr.uses_io_uring(), (std::string(label) + ": pread fallback active").c_str());
        } else {
            std::printf("  [info] %s: io_uring active=%d\n", label, int(rdr.uses_io_uring()));
        }

        std::mt19937_64 rng(20261230ULL);
        for (int n : {1, 24, 64, 192, 4096, 32768}) {
            std::vector<int64_t> ids0(n), ids1(n);
            for (int i = 0; i < n; ++i) {
                ids0[i] = static_cast<int64_t>(rng() % static_cast<uint64_t>(kRows));
                ids1[i] = static_cast<int64_t>(rng() % static_cast<uint64_t>(kRows));
            }
            // Inject deliberate duplicates + one out-of-bounds row when n >= 24
            if (n >= 24) {
                ids0[n - 1] = ids0[0];
                ids0[n / 2] = ids0[1];
                ids0[n - 2] = kRows + 99;
                ids1[n - 1] = ids1[0];
                ids1[n - 2] = -5;
            }

            std::vector<uint8_t> c0(static_cast<size_t>(n) * 256ULL, 0xCC);
            std::vector<uint8_t> s0(static_cast<size_t>(n) * 8ULL, 0xDD);
            std::vector<uint8_t> c1(static_cast<size_t>(n) * 256ULL, 0xCC);
            std::vector<uint8_t> s1(static_cast<size_t>(n) * 8ULL, 0xDD);

            // Submit both L1 and L14 concurrently!
            auto b0 = rdr.submit_rows(0, ids0.data(), n, c0.data(), s0.data());
            auto b1 = rdr.submit_rows(1, ids1.data(), n, c1.data(), s1.data());
            rdr.wait_batch(b0);
            rdr.wait_batch(b1);

            bool ok = true;
            for (int li = 0; li < 2 && ok; ++li) {
                const auto& ids = (li == 0) ? ids0 : ids1;
                const auto& gc  = (li == 0) ? c0 : c1;
                const auto& gs  = (li == 0) ? s0 : s1;
                for (int i = 0; i < n; ++i) {
                    const uint8_t* pc = gc.data() + static_cast<size_t>(i) * 256ULL;
                    const uint8_t* ps = gs.data() + static_cast<size_t>(i) * 8ULL;
                    if (ids[i] < 0 || ids[i] >= kRows) {
                        for (int k = 0; k < 256; ++k) if (pc[k] != 0) ok = false;
                        for (int k = 0; k < 8; ++k) if (ps[k] != 127) ok = false;
                    } else {
                        if (std::memcmp(pc, ref_c[li].data() + static_cast<size_t>(ids[i]) * 256ULL, 256ULL) != 0 ||
                            std::memcmp(ps, ref_s[li].data() + static_cast<size_t>(ids[i]) * 8ULL, 8ULL) != 0) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s n=%d concurrent L1+L14 bit-exact parity", label, n);
            check(ok, msg);

            // Second lookup with ample cache must achieve 100% cache hit (excluding OOB rows)
            if (cache_cap >= static_cast<size_t>(kRows * 2) && n == 192) {
                std::vector<int64_t> valid_ids(192);
                for (int i = 0; i < 192; ++i) valid_ids[i] = ids0[i] >= 0 && ids0[i] < kRows ? ids0[i] : 0;
                std::vector<uint8_t> c2(192 * 256ULL), s2(192 * 8ULL);
                auto b2a = rdr.submit_rows(0, valid_ids.data(), 192, c2.data(), s2.data());
                rdr.wait_batch(b2a);
                std::vector<uint8_t> c3(192 * 256ULL), s3(192 * 8ULL);
                auto b2b = rdr.submit_rows(0, valid_ids.data(), 192, c3.data(), s3.data());
                check(b2b->misses.empty(), (std::string(label) + ": 100% sharded clock cache hit on repeat").c_str());
                rdr.wait_batch(b2b);
                check(c2 == c3 && s2 == s3, (std::string(label) + ": cached lookup bit-exact").c_str());
            }
        }
        rdr.close();
    };

    verify_mode("io_uring+scaleRAM+cache",    true,  true,  65536);
    verify_mode("io_uring+diskScale+smallC",  true,  false, 2048);
    verify_mode("io_uring+nocache",           true,  true,  0);
    verify_mode("pread+scaleRAM+cache",       false, true,  65536);
    verify_mode("pread+diskScale+nocache",    false, false, 0);

    fs::remove_all(tmp_root);
}

void run_real_nvme_bench(const std::string& model_dir, uint64_t seed_base) {
    std::printf("\n=== Real NVMe Engram Cold-Miss Benchmark (%s) ===\n", model_dir.c_str());
    Dsv41Config cfg{};
    cfg.engram_layer_ids = {1, 14};

    // 8192 tokens * 24 hashes = 196,608 rows per layer (exact 8K prefill chunk!)
    constexpr int kRows8k = 8192 * 24;
    std::vector<uint8_t> c0(static_cast<size_t>(kRows8k) * 256ULL);
    std::vector<uint8_t> s0(static_cast<size_t>(kRows8k) * 8ULL);
    std::vector<uint8_t> c1(static_cast<size_t>(kRows8k) * 256ULL);
    std::vector<uint8_t> s1(static_cast<size_t>(kRows8k) * 8ULL);
    std::vector<uint8_t> ref_c0, ref_s0;

    // Test both backends with distinct non-overlapping random slices so OS page cache stays cold!
    for (int mode : {0, 1}) {
        ::setenv("NEFON_DSV41_ENGRAM_IO_URING", mode ? "1" : "0", 1);
        ::setenv("NEFON_DSV41_ENGRAM_NO_SCALE_RAM", "1", 1); // skip 5.7 GB scale RAM load in quick microbench
        ::unsetenv("NEFON_DSV41_ENGRAM_CACHE_ROWS");
        ::unsetenv("NEFON_DSV41_ENGRAM_THREADS");

        Dsv41EngramReader rdr;
        rdr.open(model_dir, cfg, /*io_threads=*/24, /*cache_rows=*/2097152);
        const int64_t n0 = rdr.num_embeddings(0);
        const int64_t n1 = rdr.num_embeddings(1);

        // First: bit-exact parity check on 4096 shared rows across both backends
        std::vector<int64_t> p_ids(4096);
        std::mt19937_64 prng(987654321ULL);
        for (int i = 0; i < 4096; ++i) p_ids[i] = static_cast<int64_t>(prng() % static_cast<uint64_t>(n0));
        std::vector<uint8_t> pc(4096 * 256ULL), ps(4096 * 8ULL);
        auto pb = rdr.submit_rows(0, p_ids.data(), 4096, pc.data(), ps.data());
        rdr.wait_batch(pb);
        if (mode == 0) {
            ref_c0 = pc;
            ref_s0 = ps;
        } else {
            check(pc == ref_c0 && ps == ref_s0, "Real NVMe 4096-row parity: io_uring == pread bit-exact");
        }

        // Second: 2 cold 8K prefill waves (196,608 rows each on L1 + L14)
        for (int wave = 0; wave < 2; ++wave) {
            std::vector<int64_t> ids0(kRows8k), ids1(kRows8k);
            std::mt19937_64 wrng(seed_base + static_cast<uint64_t>(mode) * 100ULL + static_cast<uint64_t>(wave));
            for (int i = 0; i < kRows8k; ++i) {
                ids0[i] = static_cast<int64_t>(wrng() % static_cast<uint64_t>(n0));
                ids1[i] = static_cast<int64_t>(wrng() % static_cast<uint64_t>(n1));
            }
            const auto t0 = std::chrono::steady_clock::now();
            auto b0 = rdr.submit_rows(0, ids0.data(), kRows8k, c0.data(), s0.data());
            auto b1 = rdr.submit_rows(1, ids1.data(), kRows8k, c1.data(), s1.data());
            const auto t_sub = std::chrono::steady_clock::now();
            rdr.wait_batch(b0);
            rdr.wait_batch(b1);
            const auto t1 = std::chrono::steady_clock::now();
            const double sub_ms = std::chrono::duration<double, std::milli>(t_sub - t0).count();
            const double tot_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  [mode=%s wave=%d] 2x196608 rows (misses=%zu+%zu): submit=%.1f ms, total=%.1f ms\n",
                        mode ? "io_uring" : "pread   ", wave, b0->misses.size(), b1->misses.size(), sub_ms, tot_ms);
        }
        rdr.close();
    }
}

} // namespace

int main(int argc, char** argv) {
    std::printf("=== Dsv41EngramReader NEF-08c Unit Tests ===\n");
    run_synthetic_tests();
    if (argc >= 3 && std::string(argv[1]) == "--bench-model") {
        uint64_t sb = (argc >= 4) ? std::strtoull(argv[3], nullptr, 10) : 100000ULL;
        run_real_nvme_bench(argv[2], sb);
    }
    std::printf("\nSummary: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
