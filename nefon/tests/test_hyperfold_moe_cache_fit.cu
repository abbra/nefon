// test_hyperfold_moe_cache_fit.cu — Task 8 of the In-Graph MoE Cache plan.
//
// Tests HyperFoldEngine's --moe-cache-fit budget planner, CLI flags, env override,
// and synthetic 1-layer EXL3 MoE parity (resident VRAM suh/svh + host-mapped
// trellis + InGraphMoeCache vs full-VRAM reference) across M=1 and M=4.
//
// Sized for < 32 MiB VRAM so it runs alongside a live :8082 server.

#include "in_graph_moe_cache.cuh"
#include "kernel_contract.cuh"
#include "dsv41_weights.cuh"
#include "serve_cli.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void set_env_var(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

void unset_env_var(const char* key) {
#ifdef _WIN32
    _putenv_s(key, "");
#else
    unsetenv(key);
#endif
}

int g_failures = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("  FAIL: %s\n", (msg));                           \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kGiB = 1ULL << 30;

void test_budget_planner_fits_resident() {
    std::printf("[test_budget_planner_fits_resident]\n");
    // 24 GiB GPU: arena_rem=18 GiB, experts=14 GiB, kv_min=2 GiB, force_enable=false
    // -> fits fully resident in VRAM, zero cache overhead.
    const hf::MoeVramPlan plan = hf::compute_moe_cache_budget(
        /*arena_remaining_bytes=*/18ULL * kGiB,
        /*all_routed_experts_bytes=*/14ULL * kGiB,
        /*bytes_per_expert_slot=*/1536ULL * 1024ULL,
        /*kv_min_bytes=*/2ULL * kGiB,
        /*explicit_moe_cache_bytes=*/0,
        /*force_enable=*/false);
    CHECK(!plan.use_moe_cache, "fits-resident model should set use_moe_cache == false");
    CHECK(plan.moe_cache_bytes == 0, "fits-resident model should set moe_cache_bytes == 0");
    CHECK(plan.moe_cache_slots == 0, "fits-resident model should set moe_cache_slots == 0");
    CHECK(plan.kv_vram_bytes == 4ULL * kGiB, "remaining 4 GiB after 14 GiB experts goes to KV");
}

void test_budget_planner_oversized_100b() {
    std::printf("[test_budget_planner_oversized_100b]\n");
    // 24 GiB GPU: arena_rem=15 GiB, experts=50 GiB, slot=1.5 MiB, kv_min=2 GiB
    // -> auto-enables cache, allocates 13 GiB to cache, 2 GiB to KV floor.
    const size_t slot_bytes = 1536ULL * 1024ULL;  // 1.5 MiB
    const hf::MoeVramPlan plan = hf::compute_moe_cache_budget(
        /*arena_remaining_bytes=*/15ULL * kGiB,
        /*all_routed_experts_bytes=*/50ULL * kGiB,
        /*bytes_per_expert_slot=*/slot_bytes,
        /*kv_min_bytes=*/2ULL * kGiB,
        /*explicit_moe_cache_bytes=*/0,
        /*force_enable=*/false);
    const size_t expected_cache = 13ULL * kGiB;
    const int expected_slots = static_cast<int>(expected_cache / slot_bytes);
    CHECK(plan.use_moe_cache, "oversized 100B model should auto-enable use_moe_cache");
    CHECK(plan.moe_cache_bytes == expected_cache, "oversized model should get 13 GiB cache");
    CHECK(plan.moe_cache_slots == expected_slots, "moe_cache_slots == 13 GiB / 1.5 MiB");
    CHECK(plan.kv_vram_bytes == 2ULL * kGiB, "kv_vram_bytes should keep 2 GiB floor");
}

void test_budget_planner_explicit_cap() {
    std::printf("[test_budget_planner_explicit_cap]\n");
    const size_t slot_bytes = 1536ULL * 1024ULL;
    const hf::MoeVramPlan plan = hf::compute_moe_cache_budget(
        /*arena_remaining_bytes=*/18ULL * kGiB,
        /*all_routed_experts_bytes=*/15ULL * kGiB,
        /*bytes_per_expert_slot=*/slot_bytes,
        /*kv_min_bytes=*/2ULL * kGiB,
        /*explicit_moe_cache_bytes=*/4ULL * kGiB,
        /*force_enable=*/true);
    CHECK(plan.use_moe_cache, "explicit cap with force_enable should enable cache");
    CHECK(plan.moe_cache_bytes == 4ULL * kGiB, "explicit cap should set moe_cache_bytes == 4 GiB");
    CHECK(plan.moe_cache_slots == static_cast<int>((4ULL * kGiB) / slot_bytes),
          "explicit cap slots should match 4 GiB / slot_bytes");
    CHECK(plan.kv_vram_bytes == 14ULL * kGiB, "remaining 14 GiB after 4 GiB cache goes to KV");
}

void test_cli_parse_moe_cache_flags() {
    std::printf("[test_cli_parse_moe_cache_flags]\n");
    unset_env_var("NEFON_MOE_CACHE_FIT");
    // Default-OFF contract: omitting both --moe-cache-fit and --moe-cache-mib keeps both disabled.
    {
        const char* argv_def[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt_def = hf::parse_serve_cli(3, argv_def);
        CHECK(opt_def.ecfg.moe_cache_fit == false, "default moe_cache_fit is false");
        CHECK(opt_def.ecfg.moe_cache_mib == 0, "default moe_cache_mib is 0");
    }
    const char* argv[] = {
        "nefon-serve", "--model", "/tmp/m",
        "--moe-cache-fit",
        "--moe-cache-mib", "4096",
        "--kv-min-tokens", "32768",
        "--moe-fill-ctas", "4"
    };
    const int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
    auto opt = hf::parse_serve_cli(argc, argv);
    CHECK(opt.unknown_flags.empty(), "no unknown flags when parsing moe-cache CLI options");
    CHECK(opt.ecfg.moe_cache_fit == true, "--moe-cache-fit enables moe_cache_fit");
    CHECK(opt.ecfg.moe_cache_mib == 4096, "--moe-cache-mib 4096 sets moe_cache_mib");
    CHECK(opt.ecfg.kv_min_tokens == 32768, "--kv-min-tokens 32768 sets kv_min_tokens");
    CHECK(opt.ecfg.moe_fill_ctas == 4, "--moe-fill-ctas 4 sets moe_fill_ctas");

    // Env kill-switch: NEFON_MOE_CACHE_FIT=0 overrides both --moe-cache-fit and --moe-cache-mib.
    set_env_var("NEFON_MOE_CACHE_FIT", "0");
    auto opt_off = hf::parse_serve_cli(argc, argv);
    CHECK(opt_off.ecfg.moe_cache_fit == false, "NEFON_MOE_CACHE_FIT=0 overrides --moe-cache-fit");
    CHECK(opt_off.ecfg.moe_cache_mib == 0, "NEFON_MOE_CACHE_FIT=0 also clears --moe-cache-mib");
    unset_env_var("NEFON_MOE_CACHE_FIT");
}

// Synthetic 1-layer EXL3 MoE matching HyperFoldEngine's split layout:
//   - suh/svh stay resident in VRAM indexed by expert_id
//   - gate/up/down trellis live in MappedHostExpertStore and stream into
//     InGraphMoeCache VRAM banks indexed by slot_id.
void test_exl3_cached_layer_parity() {
    std::printf("[test_exl3_cached_layer_parity]\n");
    CHECK(hf::Exl3FlatMoeOp::kMaxExp >= 64, "Exl3FlatMoeOp::kMaxExp >= 64 for Qwen4 T=8 K=8");
    CHECK(hf::Exl3FlatMoeOp::kMaxRows >= 64, "Exl3FlatMoeOp::kMaxRows >= 64 for Qwen4 T=8 K=8");

    constexpr int L     = 1;
    constexpr int E     = 16;
    constexpr int H     = 256;
    constexpr int INTER = 128;
    constexpr int K     = 4;
    constexpr int SLOTS = 12;  // >= max unique experts per M=4 step (<=12), < E=16 so evictions fire every step
    constexpr int BITS  = 4;

    const size_t trellis_u16_per_exp =
        (H / 16) * (INTER / 16) * hf::dsv41_trellis_u16_per_tile(BITS);
    const size_t tr_bytes = trellis_u16_per_exp * sizeof(uint16_t);
    const hf::MappedExpertLayout lay = hf::MappedExpertLayout::make(L, E, tr_bytes, tr_bytes, tr_bytes);

    hf::MappedHostExpertStore store;
    CHECK(store.init(0, lay), "MappedHostExpertStore::init");
    CHECK(store.zero_copy_mapped(), "MappedHostExpertStore zero-copy mapped");

    // Populate host trellis + resident VRAM suh/svh scales.
    std::vector<half> h_g_suh(E * H), h_g_svh(E * INTER);
    std::vector<half> h_u_suh(E * H), h_u_svh(E * INTER);
    std::vector<half> h_d_suh(E * INTER), h_d_svh(E * H);
    std::vector<uint16_t> h_full_g_tr(E * trellis_u16_per_exp);
    std::vector<uint16_t> h_full_u_tr(E * trellis_u16_per_exp);
    std::vector<uint16_t> h_full_d_tr(E * trellis_u16_per_exp);

    for (int e = 0; e < E; ++e) {
        auto* g_tr = reinterpret_cast<uint16_t*>(store.host_expert_ptr(0, e, hf::MoeTensorKind::Gate));
        auto* u_tr = reinterpret_cast<uint16_t*>(store.host_expert_ptr(0, e, hf::MoeTensorKind::Up));
        auto* d_tr = reinterpret_cast<uint16_t*>(store.host_expert_ptr(0, e, hf::MoeTensorKind::Down));
        for (size_t i = 0; i < trellis_u16_per_exp; ++i) {
            g_tr[i] = static_cast<uint16_t>((i + e * 7) & 0x3F);
            u_tr[i] = static_cast<uint16_t>((i + e * 13 + 5) & 0x3F);
            d_tr[i] = static_cast<uint16_t>((i + e * 19 + 11) & 0x3F);
        }
        std::memcpy(h_full_g_tr.data() + e * trellis_u16_per_exp, g_tr, tr_bytes);
        std::memcpy(h_full_u_tr.data() + e * trellis_u16_per_exp, u_tr, tr_bytes);
        std::memcpy(h_full_d_tr.data() + e * trellis_u16_per_exp, d_tr, tr_bytes);

        const half s_in = __float2half(0.20f + 0.015f * (e % 7));
        const half s_out = __float2half(0.18f + 0.012f * (e % 5));
        for (int i = 0; i < H; ++i) {
            h_g_suh[e * H + i] = s_in;
            h_u_suh[e * H + i] = s_in;
            h_d_svh[e * H + i] = s_out;
        }
        for (int i = 0; i < INTER; ++i) {
            h_g_svh[e * INTER + i] = s_out;
            h_u_svh[e * INTER + i] = s_out;
            h_d_suh[e * INTER + i] = s_in;
        }
    }

    // Allocate resident VRAM scales + full-VRAM reference trellis + cache bank.
    half *d_g_suh = nullptr, *d_g_svh = nullptr;
    half *d_u_suh = nullptr, *d_u_svh = nullptr;
    half *d_d_suh = nullptr, *d_d_svh = nullptr;
    uint16_t *d_full_g_tr = nullptr, *d_full_u_tr = nullptr, *d_full_d_tr = nullptr;
    CUDA_OK(cudaMalloc(&d_g_suh, E * H * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_g_svh, E * INTER * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_u_suh, E * H * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_u_svh, E * INTER * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_d_suh, E * INTER * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_d_svh, E * H * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_full_g_tr, E * tr_bytes));
    CUDA_OK(cudaMalloc(&d_full_u_tr, E * tr_bytes));
    CUDA_OK(cudaMalloc(&d_full_d_tr, E * tr_bytes));

    CUDA_OK(cudaMemcpy(d_g_suh, h_g_suh.data(), E * H * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_g_svh, h_g_svh.data(), E * INTER * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u_suh, h_u_suh.data(), E * H * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u_svh, h_u_svh.data(), E * INTER * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d_suh, h_d_suh.data(), E * INTER * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d_svh, h_d_svh.data(), E * H * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_full_g_tr, h_full_g_tr.data(), E * tr_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_full_u_tr, h_full_u_tr.data(), E * tr_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_full_d_tr, h_full_d_tr.data(), E * tr_bytes, cudaMemcpyHostToDevice));

    const size_t bank_bytes = static_cast<size_t>(SLOTS) * (lay.gate_stride + lay.up_stride + lay.down_stride);
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));

    hf::MoeCacheConfig cfg{};
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = SLOTS;
    cfg.fill_ctas = 4;
    cfg.crf_halflife = 256.0f;
    cfg.enable_split_join = true;
    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, 0);

    void* d_scratch = nullptr;
    CUDA_OK(cudaMalloc(&d_scratch, 16ULL * kMiB));
    hf::Exl3FlatMoeOp *d_hit_op = nullptr, *d_miss_op = nullptr, *d_ref_op = nullptr;
    CUDA_OK(cudaMalloc(&d_hit_op, sizeof(hf::Exl3FlatMoeOp)));
    CUDA_OK(cudaMalloc(&d_miss_op, sizeof(hf::Exl3FlatMoeOp)));
    CUDA_OK(cudaMalloc(&d_ref_op, sizeof(hf::Exl3FlatMoeOp)));

    half* d_x = nullptr;
    float *d_out = nullptr, *d_ref = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    CUDA_OK(cudaMalloc(&d_x, 4 * H * sizeof(half)));
    CUDA_OK(cudaMalloc(&d_out, 4 * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref, 4 * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_topk_ids, 4 * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_topk_w, 4 * K * sizeof(float)));

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    for (int M : {1, 4}) {
        cache.reset(stream);
        std::vector<half> hx(M * H);
        for (int i = 0; i < M * H; ++i) hx[i] = __float2half(0.05f * std::sin(0.13f * i + M));
        CUDA_OK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice, stream));

        double worst = 0.0;
        for (int step = 0; step < 10; ++step) {
            std::vector<int32_t> h_ids(M * K);
            std::vector<float> h_w(M * K);
            for (int t = 0; t < M; ++t) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    // Mix hot experts (0..3) and rotating cold experts across all 16.
                    h_ids[t * K + k] = (k < 2) ? ((t + k) % 4) : ((step * 3 + t * 2 + k) % E);
                    // Avoid duplicate expert for same token.
                    for (int j = 0; j < k; ++j) {
                        if (h_ids[t * K + k] == h_ids[t * K + j]) {
                            h_ids[t * K + k] = (h_ids[t * K + k] + 1) % E;
                            j = -1;
                        }
                    }
                    h_w[t * K + k] = 0.1f * (k + 1);
                    sum += h_w[t * K + k];
                }
                for (int k = 0; k < K; ++k) h_w[t * K + k] /= sum;
            }
            CUDA_OK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_topk_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

            // 1. Build full-VRAM reference Exl3FlatMoeOp on host and run reference.
            hf::Exl3FlatMoeOp h_ref{};
            std::vector<int> uniq;
            for (int id : h_ids) {
                bool found = false;
                for (int u : uniq) if (u == id) { found = true; break; }
                if (!found) uniq.push_back(id);
            }
            h_ref.num_exp = static_cast<int32_t>(uniq.size());
            int cur_row = 0;
            for (int u = 0; u < h_ref.num_exp; ++u) {
                const int e = uniq[u];
                h_ref.w1_tr[u]  = d_full_g_tr + static_cast<size_t>(e) * trellis_u16_per_exp;
                h_ref.w1_suh[u] = d_g_suh + static_cast<size_t>(e) * H;
                h_ref.w1_svh[u] = d_g_svh + static_cast<size_t>(e) * INTER;
                h_ref.w3_tr[u]  = d_full_u_tr + static_cast<size_t>(e) * trellis_u16_per_exp;
                h_ref.w3_suh[u] = d_u_suh + static_cast<size_t>(e) * H;
                h_ref.w3_svh[u] = d_u_svh + static_cast<size_t>(e) * INTER;
                h_ref.w2_tr[u]  = d_full_d_tr + static_cast<size_t>(e) * trellis_u16_per_exp;
                h_ref.w2_suh[u] = d_d_suh + static_cast<size_t>(e) * INTER;
                h_ref.w2_svh[u] = d_d_svh + static_cast<size_t>(e) * H;
                h_ref.row_off[u] = cur_row;
                int cnt = 0;
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < K; ++k) {
                        if (h_ids[t * K + k] == e) {
                            h_ref.tok_row[cur_row] = t;
                            h_ref.exp_of_row[cur_row] = u;
                            h_ref.row_wt[cur_row] = h_w[t * K + k];
                            ++cur_row;
                            ++cnt;
                        }
                    }
                }
                h_ref.m_cnt[u] = cnt;
            }
            h_ref.total_rows = cur_row;
            CUDA_OK(cudaMemcpyAsync(d_ref_op, &h_ref, sizeof(h_ref), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemsetAsync(d_ref, 0, M * H * sizeof(float), stream));
            hf::launch_exl3_flat_moe_dev(
                d_ref_op, d_x, d_ref, d_scratch,
                hf::Exl3FlatMoeOp::kMaxExp, hf::Exl3FlatMoeOp::kMaxRows,
                M, H, INTER, BITS, BITS, 1e9f, stream);

            // 2. Run InGraphMoeCache 2-pass split-join path with resident VRAM scales.
            CUDA_OK(cudaMemsetAsync(d_out, 0, M * H * sizeof(float), stream));
            cache.launch_assign(0, d_topk_ids, d_topk_w, M, K, stream);
            cache.launch_fill_async(stream);
            cache.launch_book_async(stream);
            hf::launch_moe_cache_build_exl3_ops_resident_scales(
                cache,
                d_g_suh, d_g_svh,
                d_u_suh, d_u_svh,
                d_d_suh, d_d_svh,
                H, INTER,
                d_hit_op, d_miss_op, stream);
            hf::launch_exl3_flat_moe_dev(
                d_hit_op, d_x, d_out, d_scratch,
                hf::Exl3FlatMoeOp::kMaxExp, hf::Exl3FlatMoeOp::kMaxRows,
                M, H, INTER, BITS, BITS, 1e9f, stream);
            cache.wait_gu_ready(stream);
            hf::launch_exl3_flat_moe_dev(
                d_miss_op, d_x, d_out, d_scratch,
                hf::Exl3FlatMoeOp::kMaxExp, hf::Exl3FlatMoeOp::kMaxRows,
                M, H, INTER, BITS, BITS, 1e9f, stream, cache.ev_down_done());
            cache.wait_book_ready(stream);
            CUDA_OK(cudaStreamSynchronize(stream));

            std::vector<float> out_h(M * H), ref_h(M * H);
            CUDA_OK(cudaMemcpy(out_h.data(), d_out, M * H * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(ref_h.data(), d_ref, M * H * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < M * H; ++i) {
                worst = std::max(worst, std::abs(static_cast<double>(out_h[i]) - static_cast<double>(ref_h[i])));
            }
        }
        std::printf("  M=%d worst max abs diff vs full-VRAM = %.3e\n", M, worst);
        CHECK(worst < 1e-3, "EXL3 cached layer matches full-VRAM within 1e-3");
    }

    cache.sync_all(stream);
    cudaStreamDestroy(stream);
    cache.release();
    store.release();
    cudaFree(d_bank);
    cudaFree(d_scratch);
    cudaFree(d_hit_op);
    cudaFree(d_miss_op);
    cudaFree(d_ref_op);
    cudaFree(d_x);
    cudaFree(d_out);
    cudaFree(d_ref);
    cudaFree(d_topk_ids);
    cudaFree(d_topk_w);
    cudaFree(d_g_suh); cudaFree(d_g_svh);
    cudaFree(d_u_suh); cudaFree(d_u_svh);
    cudaFree(d_d_suh); cudaFree(d_d_svh);
    cudaFree(d_full_g_tr); cudaFree(d_full_u_tr); cudaFree(d_full_d_tr);
}

}  // namespace

int main() {
    std::printf("== test_hyperfold_moe_cache_fit ==\n");
    test_budget_planner_fits_resident();
    test_budget_planner_oversized_100b();
    test_budget_planner_explicit_cap();
    test_cli_parse_moe_cache_flags();
    test_exl3_cached_layer_parity();
    std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASS", g_failures);
    return g_failures ? 1 : 0;
}
