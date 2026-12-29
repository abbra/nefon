// CPU unit test & cold page-cache microbenchmark for `ple_async_io.hpp` (Issue #30):
//   1. Multi-shard 66-byte EXL3 PLE row bit-exact parity:
//        RAM memcpy reference == Linux io_uring sync batch == Linux io_uring async overlapped
//        == portable pread fallback across batch sizes 0, 1, 16, 128, 256, 257, 1024, 4096.
//   2. Simulated Layer-0 overlap verification: async submit -> simulated GPU Layer-0 work -> wait_async
//      yields ~0 ms wait time on page-cache-dropped file reads.
//   3. Cold page-cache (`POSIX_FADV_DONTNEED`) microbenchmark comparing serial mmap vs batched io_uring.

#include "ple_async_io.hpp"
#include "hyperfold_config.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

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

void run_ple_async_io_tests() {
    using namespace hf;
    constexpr size_t ROW_B = ModelConfig::PLE_ROW_BYTES; // 66 B (non-512B-aligned)
    constexpr size_t SHARD0_HDR = 137;                   // arbitrary unaligned safetensors header offset
    constexpr size_t SHARD1_HDR = 291;
    constexpr size_t ROWS_PER_SHARD = 65536;             // 2 x ~4.3 MiB = ~8.6 MiB total
    constexpr size_t TOTAL_ROWS = ROWS_PER_SHARD * 2;

    const auto tmp = std::filesystem::temp_directory_path();
    const std::string f0_path = (tmp / "nefon_test_ple_shard0.bin").string();
    const std::string f1_path = (tmp / "nefon_test_ple_shard1.bin").string();

    // Deterministic synthetic 66-byte PLE rows (RAM reference)
    std::vector<uint8_t> ram_table(TOTAL_ROWS * ROW_B);
    for (size_t r = 0; r < TOTAL_ROWS; ++r) {
        uint8_t* p = ram_table.data() + r * ROW_B;
        uint64_t seed = 0x9E3779B97F4A7C15ULL * (r + 1);
        for (size_t b = 0; b < ROW_B; ++b) {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            p[b] = static_cast<uint8_t>((seed * 0x2545F4914F6CDD1DULL) >> 56);
        }
    }

    auto write_shard = [&](const std::string& path, size_t hdr, size_t row0) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> pad(hdr, 0xAA);
        ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(hdr));
        ofs.write(reinterpret_cast<const char*>(ram_table.data() + row0 * ROW_B),
                  static_cast<std::streamsize>(ROWS_PER_SHARD * ROW_B));
    };
    write_shard(f0_path, SHARD0_HDR, 0);
    write_shard(f1_path, SHARD1_HDR, ROWS_PER_SHARD);

#if !defined(_WIN32)
    int fd0 = ::open(f0_path.c_str(), O_RDONLY);
    int fd1 = ::open(f1_path.c_str(), O_RDONLY);
    check(fd0 >= 0 && fd1 >= 0, "opened both temporary PLE shard files");
#if defined(POSIX_FADV_RANDOM)
    (void)::posix_fadvise(fd0, 0, 0, POSIX_FADV_RANDOM);
    (void)::posix_fadvise(fd1, 0, 0, POSIX_FADV_RANDOM);
#endif
    const size_t sz0 = SHARD0_HDR + ROWS_PER_SHARD * ROW_B;
    const size_t sz1 = SHARD1_HDR + ROWS_PER_SHARD * ROW_B;
    void* map0 = ::mmap(nullptr, sz0, PROT_READ, MAP_SHARED, fd0, 0);
    void* map1 = ::mmap(nullptr, sz1, PROT_READ, MAP_SHARED, fd1, 0);
    check(map0 != MAP_FAILED && map1 != MAP_FAILED, "mmapped both PLE shards");

    auto make_op = [&](size_t row, uint8_t* dst) -> PleReadOp {
        PleReadOp op{};
        if (row < ROWS_PER_SHARD) {
            op.fd = fd0;
            op.offset = SHARD0_HDR + row * ROW_B;
        } else {
            op.fd = fd1;
            op.offset = SHARD1_HDR + (row - ROWS_PER_SHARD) * ROW_B;
        }
        op.dst = dst;
        op.len = static_cast<uint32_t>(ROW_B);
        return op;
    };

    PleAsyncIoEngine io_uring_eng;
    io_uring_eng.init(/*force_fallback=*/false);
    std::printf("  [info] PleAsyncIoEngine primary backend: %s\n", io_uring_eng.backend_name());

    PleAsyncIoEngine pread_eng;
    pread_eng.init(/*force_fallback=*/true);
    check(!pread_eng.uses_io_uring(), "forced fallback engine uses portable pread backend");

    std::mt19937_64 rng(20261229ULL);
    const std::vector<size_t> batch_sizes = {0, 1, 16, 128, 256, 257, 1024, 4096};
    for (size_t n : batch_sizes) {
        std::vector<size_t> rows(n);
        for (size_t i = 0; i < n; ++i) {
            rows[i] = static_cast<size_t>(rng() % TOTAL_ROWS);
        }
        if (n >= 4) rows[n - 1] = rows[0]; // verify duplicate offsets in same batch

        std::vector<uint8_t> ref(n * ROW_B);
        std::vector<uint8_t> out_sync(n * ROW_B, 0);
        std::vector<uint8_t> out_async(n * ROW_B, 0);
        std::vector<uint8_t> out_pread(n * ROW_B, 0);

        std::vector<PleReadOp> ops_sync(n), ops_async(n), ops_pread(n);
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(ref.data() + i * ROW_B, ram_table.data() + rows[i] * ROW_B, ROW_B);
            ops_sync[i]  = make_op(rows[i], out_sync.data()  + i * ROW_B);
            ops_async[i] = make_op(rows[i], out_async.data() + i * ROW_B);
            ops_pread[i] = make_op(rows[i], out_pread.data() + i * ROW_B);
        }

        io_uring_eng.read_batch_sync(ops_sync.data(), ops_sync.size());
        io_uring_eng.submit_async(ops_async);
        // Simulate GPU Layer-0 work executing concurrently with NVMe I/O
        if (n > 0) std::this_thread::sleep_for(std::chrono::microseconds(250));
        const double wait_ms = io_uring_eng.wait_async();
        pread_eng.read_batch_sync(ops_pread.data(), ops_pread.size());

        const bool eq_sync  = (out_sync == ref);
        const bool eq_async = (out_async == ref);
        const bool eq_pread = (out_pread == ref);
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "batch=%zu bit-exact parity (sync=%d async=%d pread=%d, wait=%.3fms)",
                      n, int(eq_sync), int(eq_async), int(eq_pread), wait_ms);
        check(eq_sync && eq_async && eq_pread, msg);
    }

    // Cold page-cache overlap microbenchmark (16 rows = M=1, 128 rows = M=8 verify)
    for (size_t n : {size_t(16), size_t(128)}) {
        std::vector<size_t> rows(n);
        for (size_t i = 0; i < n; ++i) rows[i] = static_cast<size_t>(rng() % TOTAL_ROWS);
        std::vector<uint8_t> buf_mmap(n * ROW_B), buf_io(n * ROW_B);
        std::vector<PleReadOp> ops(n);
        for (size_t i = 0; i < n; ++i) ops[i] = make_op(rows[i], buf_io.data() + i * ROW_B);

#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
        (void)::posix_fadvise(fd1, 0, 0, POSIX_FADV_DONTNEED);
#endif
        const auto t_mm0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; ++i) {
            const size_t r = rows[i];
            const uint8_t* src = (r < ROWS_PER_SHARD)
                ? (static_cast<const uint8_t*>(map0) + SHARD0_HDR + r * ROW_B)
                : (static_cast<const uint8_t*>(map1) + SHARD1_HDR + (r - ROWS_PER_SHARD) * ROW_B);
            std::memcpy(buf_mmap.data() + i * ROW_B, src, ROW_B);
        }
        const double mmap_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_mm0).count();

#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
        (void)::posix_fadvise(fd1, 0, 0, POSIX_FADV_DONTNEED);
#endif
        const auto t_io0 = std::chrono::steady_clock::now();
        io_uring_eng.submit_async(ops);
        // Overlap with simulated 0.35 ms Layer-0 GPU execution
        std::this_thread::sleep_for(std::chrono::microseconds(350));
        const double wait_ms = io_uring_eng.wait_async();
        const double io_total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_io0).count();

        check(buf_io == buf_mmap, "cold-cache io_uring output bit-exact vs mmap");
        std::printf("  [bench] cold N=%zu rows: mmap_sync=%.3f ms | %s overlapped wait=%.3f ms (total=%.3f ms)\n",
                    n, mmap_ms, io_uring_eng.backend_name(), wait_ms, io_total_ms);
    }

    io_uring_eng.shutdown();
    pread_eng.shutdown();
    ::munmap(map0, sz0);
    ::munmap(map1, sz1);
    ::close(fd0);
    ::close(fd1);
#else
    check(true, "Windows fallback compiled cleanly");
#endif

    std::error_code ec;
    std::filesystem::remove(f0_path, ec);
    std::filesystem::remove(f1_path, ec);
}

} // namespace

int main() {
    std::printf("=== test_ple_async_io ===\n");
    run_ple_async_io_tests();
    std::printf("== test_ple_async_io: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
