// CPU + GPU parity test for Issue #32:
//   1. CLI parsing for `--prefix-spill-compact`, `--prefix-spill-compact-ratio <4|8>`,
//      `--prefix-spill-compact-min-hits`, `--prefix-spill-compact-cos`.
//   2. Attention-Matching KV compaction codec (`compact_int8_kv_chunk` / `decompress_int8_kv_chunk`):
//      - Cold 4:1 (`~3.77x`) and 8:1 (`~7.50x`) compression ratios verified.
//      - QSA selection-frequency detector (`blk_sel_hits_512 >= 1`) keeps hot anchor/needle blocks 100% bit-exact.
//      - Anti-needle-washout dispersion guard protects unselected high-salience needle blocks (`hits == 0`) 100% bit-exact.
//      - All-hot chunk automatically falls back to raw uncompacted storage.
//      - Attention-Matching softmax output parity (`(k_bar, v_bar, +beta)` vs exact uncompacted `R` tokens).
//   3. `PrefixDiskSpill` variable-size `NFKC` roundtrip across cold reopen (`scan_existing` + `read_kv_var`).
//   4. GPU kernel parity (`test_attn_match_qsa_bias_gpu_parity()`): `d_blk_sel_hits` top-512 counter,
//      bias-aware `qsa_gqa8_splitkv_attend_kernel` & `qsa_gqa8_int8_attend_prefill_kernel`, and
//      bit-exact `0.000e+00` zero-overhead OFF path.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "kernel_contract.cuh"
#include "prefix_disk_spill.hpp"
#include "prefix_ring_cache.cuh"
#include "prefix_spill_compact.hpp"
#include "serve_cli.hpp"

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", msg.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg.c_str());
    }
}

// Build a synthetic 22.50 MiB INT8 KV chunk with:
//   - smooth/coherent cold clusters (identical/near-identical keys within every 8-token window)
//   - an optional sharp orthogonal "needle" block at `needle_blk` (4 tokens with distinct spike dims)
std::vector<uint8_t> make_synthetic_kv_chunk(int needle_blk) {
    constexpr int L = 10, T = 2048, B = 512, H = 2, D = 256, G = 8, ID = 128;
    constexpr size_t K_BYTES  = PrefixRingCache::KV_CHUNK_K_BYTES;
    constexpr size_t SC_BYTES = PrefixRingCache::KV_CHUNK_SC_BYTES;
    std::vector<uint8_t> buf(PrefixRingCache::KV_CHUNK_BYTES, 0);

    int8_t*   pk   = reinterpret_cast<int8_t*>(buf.data());
    int8_t*   pv   = reinterpret_cast<int8_t*>(buf.data() + K_BYTES);
    uint16_t* pks  = reinterpret_cast<uint16_t*>(buf.data() + 2 * K_BYTES);
    uint16_t* pvs  = reinterpret_cast<uint16_t*>(buf.data() + 2 * K_BYTES + SC_BYTES);
    uint16_t* pidx = reinterpret_cast<uint16_t*>(buf.data() + 2 * K_BYTES + 2 * SC_BYTES);

    const uint16_t sc_std = spill_f32_to_f16_bits(0.05f);
    for (int l = 0; l < L; ++l) {
        for (int g8 = 0; g8 < T / 8; ++g8) {
            const int8_t base_k = static_cast<int8_t>(((g8 * 13 + l * 7) % 60) + 20);
            const int8_t base_v = static_cast<int8_t>(((g8 * 29 + l * 5) % 80) - 40);
            for (int r = 0; r < 8; ++r) {
                const int t = g8 * 8 + r;
                for (int h = 0; h < H; ++h) {
                    const size_t bt = (static_cast<size_t>(l) * T + t) * H + h;
                    for (int d = 0; d < D; ++d) {
                        const int s = ((d + g8 + h) & 1) ? 1 : -1;
                        pk[bt * D + d] = static_cast<int8_t>(base_k * s);
                        pv[bt * D + d] = static_cast<int8_t>(base_v * (((d + h) & 1) ? 1 : -1));
                    }
                    for (int grp = 0; grp < G; ++grp) {
                        pks[bt * G + grp] = sc_std;
                        pvs[bt * G + grp] = sc_std;
                    }
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < ID; ++d) {
                pidx[(static_cast<size_t>(l) * B + b) * ID + d] =
                    spill_f32_to_f16_bits(0.25f * (((b + d) & 1) ? 1.0f : -1.0f));
            }
        }
    }

    // Inject a sharp high-contrast orthogonal needle block at `needle_blk` (tokens needle_blk*4 .. +3)
    if (needle_blk >= 0 && needle_blk < B) {
        const uint16_t sc_hi = spill_f32_to_f16_bits(0.12f);
        for (int l = 0; l < L; ++l) {
            for (int r = 0; r < 4; ++r) {
                const int t = needle_blk * 4 + r;
                for (int h = 0; h < H; ++h) {
                    const size_t bt = (static_cast<size_t>(l) * T + t) * H + h;
                    for (int d = 0; d < D; ++d) {
                        // Orthogonal across the 4 tokens in the needle block so min_cos ~ 0.0!
                        const bool active_band = (d >= r * 64 && d < (r + 1) * 64);
                        pk[bt * D + d] = active_band ? static_cast<int8_t>(115) : static_cast<int8_t>(0);
                        pv[bt * D + d] = static_cast<int8_t>(active_band ? (50 + r * 15) : -10);
                    }
                    for (int grp = 0; grp < G; ++grp) {
                        pks[bt * G + grp] = sc_hi;
                        pvs[bt * G + grp] = sc_hi;
                    }
                }
            }
        }
    }
    return buf;
}

bool bytes_equal_block(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int blk) {
    constexpr int L = 10, T = 2048, H = 2, D = 256, G = 8;
    constexpr size_t K_BYTES  = PrefixRingCache::KV_CHUNK_K_BYTES;
    constexpr size_t SC_BYTES = PrefixRingCache::KV_CHUNK_SC_BYTES;
    for (int l = 0; l < L; ++l) {
        for (int r = 0; r < 4; ++r) {
            const int t = blk * 4 + r;
            for (int h = 0; h < H; ++h) {
                const size_t bt = (static_cast<size_t>(l) * T + t) * H + h;
                if (std::memcmp(a.data() + bt * D, b.data() + bt * D, D) != 0) return false;
                if (std::memcmp(a.data() + K_BYTES + bt * D, b.data() + K_BYTES + bt * D, D) != 0) return false;
                if (std::memcmp(a.data() + 2 * K_BYTES + bt * G * 2, b.data() + 2 * K_BYTES + bt * G * 2, G * 2) != 0) return false;
                if (std::memcmp(a.data() + 2 * K_BYTES + SC_BYTES + bt * G * 2,
                                b.data() + 2 * K_BYTES + SC_BYTES + bt * G * 2, G * 2) != 0) return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    std::printf("=== Issue #32 Attention-Matching L2/L3 Prefix Spill Compaction Tests ===\n");

    // 1. CLI parsing
    {
        std::printf("[1/4] CLI flag parsing\n");
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m", "--prefix-spill-compact",
            "--prefix-spill-compact-ratio", "8", "--prefix-spill-compact-min-hits", "2",
            "--prefix-spill-compact-cos", "0.75"
        };
        const auto opt = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                         const_cast<char**>(argv));
        check(opt.ecfg.prefix_spill_compact && opt.ecfg.prefix_spill_compact_ratio == 8 &&
              opt.ecfg.prefix_spill_compact_min_hits == 2 &&
              std::fabs(opt.ecfg.prefix_spill_compact_cos - 0.75f) < 1e-5f &&
              opt.unknown_flags.empty(),
              "CLI --prefix-spill-compact-ratio 8 / min-hits / cos parsed cleanly");

        const char* argv_def[] = {"nefon-serve", "--model", "/tmp/m"};
        const auto opt_def = parse_serve_cli(3, const_cast<char**>(argv_def));
        check(!opt_def.ecfg.prefix_spill_compact, "Spill compaction defaults to OFF (zero overhead)");
    }

    // 2. Codec compaction ratios, hot-hit protection, anti-needle-washout guard, & fallback
    std::printf("[2/4] Attention-Matching codec (4x, 8x, hot anchor + needle washout guard)\n");
    constexpr int kHotBlk = 42;
    constexpr int kNeedleBlk = 300;
    const auto raw_chunk = make_synthetic_kv_chunk(kNeedleBlk);
    std::vector<uint32_t> hits(512, 0u);
    hits[kHotBlk] = 5u; // hot anchor selected by QSA; kNeedleBlk has 0 hits (must be caught by dispersion guard!)

    std::vector<uint8_t> comp4, comp8;
    SpillCompactStats st4{}, st8{};
    {
        SpillCompactConfig cfg4{};
        cfg4.enabled = true;
        cfg4.ratio = 4;
        cfg4.min_hot_hits = 1;
        cfg4.needle_cos_thresh = 0.70f;
        const bool ok4 = compact_int8_kv_chunk(raw_chunk.data(), raw_chunk.size(), hits.data(), cfg4, comp4, &st4);
        char msg[200];
        std::snprintf(msg, sizeof(msg), "4:1 compaction: %.2f MiB -> %.2f MiB (%.2fx), hot=%d guard=%d comp=%d beta=%.3f",
                      st4.raw_bytes / 1048576.0, st4.compact_bytes / 1048576.0, st4.compression_ratio(),
                      st4.exact_hot_groups, st4.exact_guard_groups, st4.compacted_groups, st4.mean_beta);
        check(ok4 && st4.compression_ratio() > 3.5 && st4.exact_hot_groups == 1 && st4.exact_guard_groups == 1 &&
              st4.compacted_groups == 510 && std::fabs(st4.mean_beta - std::log(4.0f)) < 0.05f, msg);

        std::vector<uint8_t> recon4(raw_chunk.size());
        std::vector<uint16_t> bias4;
        CompactChunkHeader hdr4{};
        const bool dec4 = decompress_int8_kv_chunk(comp4.data(), comp4.size(), recon4.data(), recon4.size(), &bias4, &hdr4);
        check(dec4 && hdr4.ratio == 4u && bias4.size() == 10ULL * 2048 * 2, "4:1 decompress & bias table shape valid");
        check(bytes_equal_block(raw_chunk, recon4, kHotBlk), "4:1 hot QSA anchor block preserved 100% bit-exact");
        check(bytes_equal_block(raw_chunk, recon4, kNeedleBlk), "4:1 unselected needle block preserved 100% bit-exact by dispersion guard");

        // Verify bias entries: hot & needle tokens = 0.0, cold slot t0 = +ln(4), cold t0+1..3 = -10000
        const float b_hot = spill_f16_bits_to_f32(bias4[(0ULL * 2048 + kHotBlk * 4) * 2 + 0]);
        const float b_ndl = spill_f16_bits_to_f32(bias4[(0ULL * 2048 + kNeedleBlk * 4) * 2 + 0]);
        const float b_c0  = spill_f16_bits_to_f32(bias4[(0ULL * 2048 + 0) * 2 + 0]);
        const float b_c1  = spill_f16_bits_to_f32(bias4[(0ULL * 2048 + 1) * 2 + 0]);
        check(b_hot == 0.0f && b_ndl == 0.0f && std::fabs(b_c0 - std::log(4.0f)) < 0.05f && b_c1 < -9000.0f,
              "4:1 per-token logit bias exact (hot/needle=0, cold_t0=+ln4, masked=-1e4)");
    }

    {
        SpillCompactConfig cfg8{};
        cfg8.enabled = true;
        cfg8.ratio = 8;
        cfg8.min_hot_hits = 1;
        cfg8.needle_cos_thresh = 0.70f;
        const bool ok8 = compact_int8_kv_chunk(raw_chunk.data(), raw_chunk.size(), hits.data(), cfg8, comp8, &st8);
        char msg[200];
        std::snprintf(msg, sizeof(msg), "8:1 compaction: %.2f MiB -> %.2f MiB (%.2fx), hot=%d guard=%d comp=%d beta=%.3f",
                      st8.raw_bytes / 1048576.0, st8.compact_bytes / 1048576.0, st8.compression_ratio(),
                      st8.exact_hot_groups, st8.exact_guard_groups, st8.compacted_groups, st8.mean_beta);
        check(ok8 && st8.compression_ratio() > 6.8 && st8.exact_hot_groups == 1 && st8.exact_guard_groups == 1 &&
              st8.compacted_groups == 254 && std::fabs(st8.mean_beta - std::log(8.0f)) < 0.05f, msg);

        std::vector<uint8_t> recon8(raw_chunk.size());
        std::vector<uint16_t> bias8;
        const bool dec8 = decompress_int8_kv_chunk(comp8.data(), comp8.size(), recon8.data(), recon8.size(), &bias8);
        check(dec8 && bytes_equal_block(raw_chunk, recon8, kHotBlk) && bytes_equal_block(raw_chunk, recon8, kNeedleBlk),
              "8:1 hot anchor & unselected needle blocks preserved 100% bit-exact");
    }

    // All-hot fallback check
    {
        std::vector<uint32_t> all_hot(512, 8u);
        SpillCompactConfig cfg4{};
        cfg4.enabled = true;
        cfg4.ratio = 4;
        std::vector<uint8_t> dummy;
        SpillCompactStats st_hot{};
        const bool compacted = compact_int8_kv_chunk(raw_chunk.data(), raw_chunk.size(), all_hot.data(), cfg4, dummy, &st_hot);
        check(!compacted && st_hot.fell_back_raw, "All-hot chunk cleanly falls back to raw uncompacted storage");
    }

    // 3. PrefixDiskSpill variable-size NFKC persistence + cold reopen roundtrip
    {
        std::printf("[3/4] PrefixDiskSpill variable-size NFKC roundtrip across reopen\n");
        const std::string dir = (std::filesystem::temp_directory_path() / "nefon_test_spill_compact_32").string();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);

        const Hash128 h_raw{0x1111ULL, 0x2222ULL};
        const Hash128 h_c4{0x3333ULL, 0x4444ULL};
        const Hash128 h_c8{0x5555ULL, 0x6666ULL};
        PrefixDiskSpill::KvDiskMeta meta{};
        meta.prefix_tokens = 4096;

        {
            PrefixDiskSpill spill;
            const bool init_ok = spill.init(dir, 256ULL << 20, raw_chunk.size(), 1024, 0u, 0xABCDULL, false, /*allow_variable_kv=*/true);
            check(init_ok, "PrefixDiskSpill initialized with allow_variable_kv=true");
            check(spill.enqueue_kv(h_raw, meta, raw_chunk.data(), raw_chunk.size()), "Enqueued raw 22.5 MiB chunk");
            check(spill.enqueue_kv(h_c4,  meta, comp4.data(), comp4.size()), "Enqueued 4:1 NFKC compacted chunk");
            check(spill.enqueue_kv(h_c8,  meta, comp8.data(), comp8.size()), "Enqueued 8:1 NFKC compacted chunk");
            check(spill.flush(), "Spill writer flushed all 3 chunks cleanly");
            const uint64_t expected_min = raw_chunk.size() + comp4.size() + comp8.size();
            check(spill.total_bytes() < expected_min + 4096 && spill.total_bytes() >= expected_min,
                  "On-disk footprint accurately tracks compacted variable-size files");
            spill.release();
        }

        // Reopen cold and verify scan_existing + read_kv_var
        {
            PrefixDiskSpill spill2;
            const bool init2 = spill2.init(dir, 256ULL << 20, raw_chunk.size(), 1024, 0u, 0xABCDULL, false, /*allow_variable_kv=*/true);
            check(init2 && spill2.num_kv_entries() == 3, "Cold reopen indexed all 3 (raw + 4x + 8x) KV files");
            std::vector<uint8_t> got_c8;
            PrefixDiskSpill::KvDiskMeta m_out{};
            const bool rd_ok = spill2.read_kv_var(h_c8, got_c8, &m_out);
            check(rd_ok && got_c8 == comp8 && is_compacted_kv_payload(got_c8.data(), got_c8.size()),
                  "Cold reopen read_kv_var returned bit-exact 8:1 NFKC payload");
            spill2.release();
        }
        std::filesystem::remove_all(dir, ec);
    }

    // 4. GPU kernel parity (QSA d_blk_sel_hits + bias-aware SplitKV decode & prefill attend)
    {
        std::printf("[4/4] GPU QSA selection-frequency counter & bias-aware attend parity\n");
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            std::printf("  [SKIP] no CUDA/HIP device available\n");
        } else {
            HF_CUDA_CHECK(cudaSetDevice(0));
            const int gpu_fails = test_attn_match_qsa_bias_gpu_parity();
            check(gpu_fails == 0, "GPU QSA selection counter & +beta bias-aware decode/prefill parity");
        }
    }

    std::printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
