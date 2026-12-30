// GPU + CPU parity test for Issue #37:
//   1. Dynamic `ModelArchConfig` loading from `config.json` (standard 40L, custom layer_types, invalid-dim rejection)
//      and `--vram-experts` / `--hot-experts` CLI flag parsing.
//   2. `CpuExl3MoEPool::eval_exl3_linear_cpu` vs GPU `launch_exl3_linear` across 4bpw mul1, 3bpw mul1, 6bpw mul1, 4bpw mcg.
//   3. Hybrid GPU-Hot + DDR5-CPU-Cold `launch_moe_forward` vs Full-VRAM 256-expert GPU reference across
//      M = 1, 4, 8, 16 (mixed hot+cold, all-hot, and extreme 1-hot/255-cold zero-hot-hit edge case).

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu_exl3_moe.hpp"
#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "serve_cli.hpp"

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

struct GpuBufs {
    std::vector<void*> ptrs;
    ~GpuBufs() { for (void* p : ptrs) if (p) (void)cudaFree(p); }
    template <typename T>
    T* alloc(size_t n, bool zero = false) {
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, n * sizeof(T))));
        if (zero && n > 0) HF_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size(), false);
        if (!v.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
        return p;
    }
};

double rel_rmse(const std::vector<float>& a, const std::vector<float>& b, float* out_max_abs = nullptr) {
    double num = 0.0, den = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (out_max_abs) *out_max_abs = 1e9f;
            return 1e9;
        }
        const float diff = std::fabs(a[i] - b[i]);
        ma = std::max(ma, diff);
        num += static_cast<double>(diff) * static_cast<double>(diff);
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (out_max_abs) *out_max_abs = ma;
    return std::sqrt(num / std::max(den, 1e-12));
}

void test_arch_config_and_cli() {
    std::printf("[1/3] ModelArchConfig config.json & CLI parsing\n");
    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "nefon_test_arch_37").string();
    std::filesystem::create_directories(tmp_dir);

    // 1a. Standard 40-layer Qwen4 config.json
    {
        const std::string p = tmp_dir + "/qwen4.json";
        std::ofstream ofs(p);
        ofs << R"({
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "hc_count": 4,
                "hc_lowrank": 256,
                "vocab_size": 248320,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "full_attention_interval": 4
            }
        })";
        ofs.close();
        const auto cfg = ModelArchConfig::load_from_json_file(p);
        bool valid_ok = true;
        try { cfg.validate_exl3_runtime(); } catch (...) { valid_ok = false; }
        check(cfg.loaded_from_config_json && valid_ok &&
              cfg.num_layers == 40 && cfg.num_qsa_layers() == 10 && cfg.num_gdn_layers() == 30 &&
              cfg.is_qsa_layer(3) && !cfg.is_qsa_layer(2) && cfg.qsa_layer_ordinal(39) == 9,
              "Standard 40L Qwen4 config.json parsed and validated");
    }

    // 1b. Custom layer_types array (e.g. 8 layers with 3 full_attention)
    {
        const std::string p = tmp_dir + "/custom_lt.json";
        std::ofstream ofs(p);
        ofs << R"({
            "num_hidden_layers": 8,
            "hidden_size": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "head_dim": 256,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "layer_types": [
                "linear_attention", "full_attention", "linear_attention", "linear_attention",
                "full_attention", "linear_attention", "linear_attention", "full_attention"
            ]
        })";
        ofs.close();
        const auto cfg = ModelArchConfig::load_from_json_file(p);
        bool valid_ok = true;
        try { cfg.validate_exl3_runtime(); } catch (...) { valid_ok = false; }
        check(valid_ok && cfg.num_layers == 8 && cfg.num_qsa_layers() == 3 && cfg.num_gdn_layers() == 5 &&
              cfg.is_qsa_layer(1) && cfg.is_qsa_layer(4) && cfg.is_qsa_layer(7) &&
              cfg.qsa_layer_ordinal(4) == 1 && cfg.gdn_layer_ordinal(5) == 3,
              "Custom layer_types schedule parsed dynamically");
    }

    // 1c. Invalid hidden_size must throw cleanly
    {
        const std::string p = tmp_dir + "/bad_dim.json";
        std::ofstream ofs(p);
        ofs << R"({"num_hidden_layers": 40, "hidden_size": 4096, "num_experts": 256})";
        ofs.close();
        const auto cfg = ModelArchConfig::load_from_json_file(p);
        bool threw = false;
        try { cfg.validate_exl3_runtime(); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "Invalid hidden_size=4096 cleanly rejected by validate_exl3_runtime()");
    }

    // 1d. CLI flags --vram-experts & --hot-experts
    {
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m", "--vram-arena-mib", "14800",
            "--vram-experts", "144", "--hot-experts", "/tmp/hot.txt"
        };
        const auto opt = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                         const_cast<char**>(argv));
        check(opt.ecfg.vram_experts == 144 && opt.ecfg.vram_experts_explicit &&
              opt.ecfg.hot_experts_path == "/tmp/hot.txt" && opt.ecfg.vram_arena_mib == 14800 &&
              opt.unknown_flags.empty(),
              "CLI --vram-experts 144 --hot-experts /tmp/hot.txt parsed cleanly");
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

void test_cpu_vs_gpu_exl3_linear(cudaStream_t stream) {
    std::printf("[2/3] CpuExl3MoEPool::eval_exl3_linear_cpu vs GPU launch_exl3_linear\n");
    std::mt19937 rng(3701);
    std::uniform_int_distribution<uint32_t> u16_dist(0, 0xFFFFu);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> s_dist(0.05f, 0.15f);

    struct Case { int bits_x2; Exl3Codebook cb; const char* name; };
    const Case cases[] = {
        {8,  Exl3Codebook::MUL1, "4bpw mul1"},
        {6,  Exl3Codebook::MUL1, "3bpw mul1"},
        {12, Exl3Codebook::MUL1, "6bpw mul1"},
        {8,  Exl3Codebook::MCG,  "4bpw mcg"},
    };

    constexpr int M = 4;
    constexpr int K = 512;
    constexpr int N = 256;

    GpuBufs gb;
    void* d_scratch = gb.alloc<uint8_t>(16ULL << 20, false);

    std::vector<half> h_x_f16(static_cast<size_t>(M) * K);
    std::vector<float> h_x_f32(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x_f16.size(); ++i) {
        h_x_f16[i] = __float2half(f_dist(rng));
        h_x_f32[i] = __half2float(h_x_f16[i]);
    }
    half* d_x = gb.upload(h_x_f16);
    float* d_y = gb.alloc<float>(static_cast<size_t>(M) * N, false);

    for (const auto& tc : cases) {
        const size_t tr_u16 = static_cast<size_t>(K / 16) * (N / 16) * (8 * tc.bits_x2);
        std::vector<uint16_t> h_tr(tr_u16);
        for (auto& w : h_tr) w = static_cast<uint16_t>(u16_dist(rng));

        std::vector<half> h_suh(K), h_svh(N);
        std::vector<uint16_t> h_suh_u16(K), h_svh_u16(N);
        for (int i = 0; i < K; ++i) {
            const float sign = (rng() & 1u) ? 1.0f : -1.0f;
            h_suh[i] = __float2half(sign * s_dist(rng));
            std::memcpy(&h_suh_u16[i], static_cast<const void*>(&h_suh[i]), sizeof(uint16_t));
        }
        for (int i = 0; i < N; ++i) {
            const float sign = (rng() & 1u) ? 1.0f : -1.0f;
            h_svh[i] = __float2half(sign * s_dist(rng));
            std::memcpy(&h_svh_u16[i], static_cast<const void*>(&h_svh[i]), sizeof(uint16_t));
        }

        Exl3Linear lin{};
        lin.trellis = gb.upload(h_tr);
        lin.suh     = gb.upload(h_suh);
        lin.svh     = gb.upload(h_svh);
        lin.in_features  = K;
        lin.out_features = N;
        lin.bits     = exl3_bits_from_x2(tc.bits_x2);
        lin.bits_x2  = tc.bits_x2;
        lin.codebook = tc.cb;

        launch_exl3_linear(d_x, d_scratch, lin, d_y, nullptr, M, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> y_gpu(static_cast<size_t>(M) * N);
        HF_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> y_cpu(static_cast<size_t>(M) * N, 0.0f);
        CpuExl3MoEPool::eval_exl3_linear_cpu(
            h_tr.data(), h_suh_u16.data(), h_svh_u16.data(),
            K, N, tc.bits_x2, tc.cb == Exl3Codebook::MCG,
            h_x_f32.data(), y_cpu.data(), M);

        float max_abs = 0.0f;
        const double rr = rel_rmse(y_cpu, y_gpu, &max_abs);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "EXL3 linear %s (M=%d, K=%d, N=%d): rel_rmse=%.2e max_abs=%.2e",
                      tc.name, M, K, N, rr, max_abs);
        check(rr < 1.5e-3 && max_abs < 5e-3f, buf);
    }
}

void test_hybrid_moe_gpu_parity(cudaStream_t stream, cudaStream_t stream_aux,
                                cudaEvent_t ev_fork, cudaEvent_t ev_join) {
    std::printf("[3/3] Hybrid GPU+CPU launch_moe_forward vs Full-VRAM 256-expert GPU reference\n");
    constexpr int H = ModelConfig::HIDDEN_SIZE;      // 2048
    constexpr int I = ModelConfig::MOE_INTERMEDIATE; // 512
    constexpr int E = ModelConfig::NUM_EXPERTS;      // 256
    constexpr size_t TS = MoEWeights::EXPERT_TRELLIS_U16_STRIDE; // 2048*512 -> 128*32*64 = 262144 u16

    std::mt19937 rng(3702);
    std::uniform_int_distribution<uint32_t> u16_dist(0, 0xFFFFu);
    std::uniform_real_distribution<float> f_dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> s_dist(0.15f, 0.35f);

    // Build 16 distinct synthetic expert templates and tile across 256 experts so setup is fast (<0.5s)
    // while every active routed expert has rich non-trivial weights!
    constexpr int N_TMPL = 16;
    std::vector<uint16_t> t_gate(N_TMPL * TS), t_up(N_TMPL * TS), t_down(N_TMPL * TS);
    for (auto& w : t_gate) w = static_cast<uint16_t>(u16_dist(rng));
    for (auto& w : t_up)   w = static_cast<uint16_t>(u16_dist(rng));
    for (auto& w : t_down) w = static_cast<uint16_t>(u16_dist(rng));

    std::vector<half> h_g_suh(static_cast<size_t>(E) * H), h_g_svh(static_cast<size_t>(E) * I);
    std::vector<half> h_u_suh(static_cast<size_t>(E) * H), h_u_svh(static_cast<size_t>(E) * I);
    std::vector<half> h_d_suh(static_cast<size_t>(E) * I), h_d_svh(static_cast<size_t>(E) * H);
    auto fill_scales = [&](std::vector<half>& v) {
        for (auto& x : v) x = __float2half(((rng() & 1u) ? 1.0f : -1.0f) * s_dist(rng));
    };
    fill_scales(h_g_suh); fill_scales(h_g_svh);
    fill_scales(h_u_suh); fill_scales(h_u_svh);
    fill_scales(h_d_suh); fill_scales(h_d_svh);

    std::vector<uint16_t> h_g_tr(static_cast<size_t>(E) * TS);
    std::vector<uint16_t> h_u_tr(static_cast<size_t>(E) * TS);
    std::vector<uint16_t> h_d_tr(static_cast<size_t>(E) * TS);
    for (int e = 0; e < E; ++e) {
        const int ti = e % N_TMPL;
        std::memcpy(h_g_tr.data() + static_cast<size_t>(e) * TS, t_gate.data() + static_cast<size_t>(ti) * TS, TS * sizeof(uint16_t));
        std::memcpy(h_u_tr.data() + static_cast<size_t>(e) * TS, t_up.data()   + static_cast<size_t>(ti) * TS, TS * sizeof(uint16_t));
        std::memcpy(h_d_tr.data() + static_cast<size_t>(e) * TS, t_down.data() + static_cast<size_t>(ti) * TS, TS * sizeof(uint16_t));
    }

    // Shared expert 6-bpw weights
    const size_t sh_ts = static_cast<size_t>(H / 16) * (I / 16) * 96;
    std::vector<uint16_t> h_sh_g(sh_ts), h_sh_u(sh_ts), h_sh_d(sh_ts);
    for (auto& w : h_sh_g) w = static_cast<uint16_t>(u16_dist(rng));
    for (auto& w : h_sh_u) w = static_cast<uint16_t>(u16_dist(rng));
    for (auto& w : h_sh_d) w = static_cast<uint16_t>(u16_dist(rng));
    std::vector<half> h_sh_suh(H), h_sh_svh(I), h_sh_dsuh(I), h_sh_dsvh(H), h_sh_gate(H);
    fill_scales(h_sh_suh); fill_scales(h_sh_svh); fill_scales(h_sh_dsuh); fill_scales(h_sh_dsvh);
    for (auto& x : h_sh_gate) x = __float2half(f_dist(rng));

    // Router gate crafted so tokens 0..15 hit:
    //   m=0..3: mix of hot [0..127] and cold [128..255]
    //   m=4..7: ALL cold [200..215] (0 hot experts!)
    //   m=8..11: ALL hot [0..15] (0 cold experts!)
    //   m=12..15: overlapping mix across hot/cold boundary [124..135]
    std::vector<half> h_router(static_cast<size_t>(E) * H, __float2half(0.0f));
    std::vector<half> h_x(16ULL * H);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2half(f_dist(rng));
    for (int m = 0; m < 16; ++m) {
        h_x[static_cast<size_t>(m) * H + m] = __float2half(2.5f);
        int base_e = 0;
        if (m < 4)       base_e = 124 + (m % 2); // spans hot & cold
        else if (m < 8)  base_e = 200 + m;       // all cold for V=128
        else if (m < 12) base_e = m;             // all hot for V=128
        else             base_e = 125;           // shared across m=12..15
        for (int k = 0; k < 8; ++k) {
            const int eid = (base_e + k) % E;
            h_router[static_cast<size_t>(eid) * H + m] = __float2half(6.0f - 0.15f * k);
        }
    }

    GpuBufs gb;
    half* d_x = gb.upload(h_x);
    half* d_router = gb.upload(h_router);
    half* d_sh_gate_w = gb.upload(h_sh_gate);
    void* d_scratch = gb.alloc<uint8_t>(64ULL << 20, false);
    float* d_out_ref = gb.alloc<float>(16ULL * H, false);
    float* d_out_hyb = gb.alloc<float>(16ULL * H, false);

    MoEWeights moe_ref{};
    moe_ref.router_gate        = d_router;
    moe_ref.shared_expert_gate = d_sh_gate_w;
    moe_ref.shared_gate = {gb.upload(h_sh_g), gb.upload(h_sh_suh), gb.upload(h_sh_svh), H, I, 6, 12, Exl3Codebook::MUL1};
    moe_ref.shared_up   = {gb.upload(h_sh_u), gb.upload(h_sh_suh), gb.upload(h_sh_svh), H, I, 6, 12, Exl3Codebook::MUL1};
    moe_ref.shared_down = {gb.upload(h_sh_d), gb.upload(h_sh_dsuh), gb.upload(h_sh_dsvh), I, H, 6, 12, Exl3Codebook::MUL1};
    moe_ref.gate_trellis = gb.upload(h_g_tr);
    moe_ref.gate_suh     = gb.upload(h_g_suh);
    moe_ref.gate_svh     = gb.upload(h_g_svh);
    moe_ref.up_trellis   = gb.upload(h_u_tr);
    moe_ref.up_suh       = gb.upload(h_u_suh);
    moe_ref.up_svh       = gb.upload(h_u_svh);
    moe_ref.down_trellis = gb.upload(h_d_tr);
    moe_ref.down_suh     = gb.upload(h_d_suh);
    moe_ref.down_svh     = gb.upload(h_d_svh);
    moe_ref.gate_bits = moe_ref.up_bits = moe_ref.down_bits = 4;
    moe_ref.gate_bits_x2 = moe_ref.up_bits_x2 = moe_ref.down_bits_x2 = 8;
    moe_ref.gate_trellis_stride = moe_ref.up_trellis_stride = moe_ref.down_trellis_stride = TS;
    moe_ref.num_vram_experts = E;

    global_cpu_exl3_pool().init(8);

    auto run_split_case = [&](int num_vram, const char* label) {
        CpuExl3LayerBlock blk{};
        blk.num_experts = E;
        blk.num_vram_experts = num_vram;
        blk.num_host_experts = E - num_vram;
        blk.hidden_size = H;
        blk.intermediate_size = I;
        blk.gate_bits_x2 = blk.up_bits_x2 = blk.down_bits_x2 = 8;
        blk.gate_codebook = blk.up_codebook = blk.down_codebook = static_cast<uint8_t>(Exl3Codebook::MUL1);
        blk.gate_trellis_stride = blk.up_trellis_stride = blk.down_trellis_stride = TS;
        blk.expert_to_vram.assign(E, -1);
        blk.expert_to_host.assign(E, -1);

        // Permute hot/cold placement (even-indexed permutation) so remap indices != original IDs!
        std::vector<int> order(E);
        for (int i = 0; i < E; ++i) order[i] = i;
        std::reverse(order.begin(), order.begin() + num_vram); // reverses hot IDs to prove remap works!
        for (int i = 0; i < E; ++i) {
            if (i < num_vram) blk.expert_to_vram[order[i]] = i;
            else              blk.expert_to_host[order[i]] = i - num_vram;
        }

        const int C = blk.num_host_experts;
        std::vector<uint16_t> vg_tr(static_cast<size_t>(num_vram) * TS), vu_tr(static_cast<size_t>(num_vram) * TS), vd_tr(static_cast<size_t>(num_vram) * TS);
        std::vector<half> vg_su(static_cast<size_t>(num_vram) * H), vg_sv(static_cast<size_t>(num_vram) * I);
        std::vector<half> vu_su(static_cast<size_t>(num_vram) * H), vu_sv(static_cast<size_t>(num_vram) * I);
        std::vector<half> vd_su(static_cast<size_t>(num_vram) * I), vd_sv(static_cast<size_t>(num_vram) * H);

        blk.gate_trellis.resize(static_cast<size_t>(C) * TS);
        blk.up_trellis.resize(static_cast<size_t>(C) * TS);
        blk.down_trellis.resize(static_cast<size_t>(C) * TS);
        blk.gate_suh.resize(static_cast<size_t>(C) * H); blk.gate_svh.resize(static_cast<size_t>(C) * I);
        blk.up_suh.resize(static_cast<size_t>(C) * H);   blk.up_svh.resize(static_cast<size_t>(C) * I);
        blk.down_suh.resize(static_cast<size_t>(C) * I); blk.down_svh.resize(static_cast<size_t>(C) * H);

        for (int e = 0; e < E; ++e) {
            const int vs = blk.expert_to_vram[e];
            if (vs >= 0) {
                std::memcpy(vg_tr.data() + static_cast<size_t>(vs) * TS, h_g_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(vu_tr.data() + static_cast<size_t>(vs) * TS, h_u_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(vd_tr.data() + static_cast<size_t>(vs) * TS, h_d_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(vg_su.data() + static_cast<size_t>(vs) * H, h_g_suh.data() + static_cast<size_t>(e) * H, H * 2);
                std::memcpy(vg_sv.data() + static_cast<size_t>(vs) * I, h_g_svh.data() + static_cast<size_t>(e) * I, I * 2);
                std::memcpy(vu_su.data() + static_cast<size_t>(vs) * H, h_u_suh.data() + static_cast<size_t>(e) * H, H * 2);
                std::memcpy(vu_sv.data() + static_cast<size_t>(vs) * I, h_u_svh.data() + static_cast<size_t>(e) * I, I * 2);
                std::memcpy(vd_su.data() + static_cast<size_t>(vs) * I, h_d_suh.data() + static_cast<size_t>(e) * I, I * 2);
                std::memcpy(vd_sv.data() + static_cast<size_t>(vs) * H, h_d_svh.data() + static_cast<size_t>(e) * H, H * 2);
            } else {
                const int hs = blk.expert_to_host[e];
                std::memcpy(blk.gate_trellis.data() + static_cast<size_t>(hs) * TS, h_g_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(blk.up_trellis.data()   + static_cast<size_t>(hs) * TS, h_u_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(blk.down_trellis.data() + static_cast<size_t>(hs) * TS, h_d_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
                std::memcpy(blk.gate_suh.data() + static_cast<size_t>(hs) * H, static_cast<const void*>(h_g_suh.data() + static_cast<size_t>(e) * H), H * 2);
                std::memcpy(blk.gate_svh.data() + static_cast<size_t>(hs) * I, static_cast<const void*>(h_g_svh.data() + static_cast<size_t>(e) * I), I * 2);
                std::memcpy(blk.up_suh.data()   + static_cast<size_t>(hs) * H, static_cast<const void*>(h_u_suh.data() + static_cast<size_t>(e) * H), H * 2);
                std::memcpy(blk.up_svh.data()   + static_cast<size_t>(hs) * I, static_cast<const void*>(h_u_svh.data() + static_cast<size_t>(e) * I), I * 2);
                std::memcpy(blk.down_suh.data() + static_cast<size_t>(hs) * I, static_cast<const void*>(h_d_suh.data() + static_cast<size_t>(e) * I), I * 2);
                std::memcpy(blk.down_svh.data() + static_cast<size_t>(hs) * H, static_cast<const void*>(h_d_svh.data() + static_cast<size_t>(e) * H), H * 2);
            }
        }

        GpuBufs local_gb;
        MoEWeights moe_hyb = moe_ref;
        moe_hyb.gate_trellis = local_gb.upload(vg_tr);
        moe_hyb.gate_suh     = local_gb.upload(vg_su);
        moe_hyb.gate_svh     = local_gb.upload(vg_sv);
        moe_hyb.up_trellis   = local_gb.upload(vu_tr);
        moe_hyb.up_suh       = local_gb.upload(vu_su);
        moe_hyb.up_svh       = local_gb.upload(vu_sv);
        moe_hyb.down_trellis = local_gb.upload(vd_tr);
        moe_hyb.down_suh     = local_gb.upload(vd_su);
        moe_hyb.down_svh     = local_gb.upload(vd_sv);
        moe_hyb.num_vram_experts = num_vram;
        moe_hyb.d_expert_to_vram = local_gb.upload(blk.expert_to_vram);
        moe_hyb.cpu_offload = &blk;

        const int ms[] = {1, 4, 8, 16};
        for (int M : ms) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(M) * H * sizeof(float), stream));
            HF_CUDA_CHECK(cudaMemsetAsync(d_out_hyb, 0, static_cast<size_t>(M) * H * sizeof(float), stream));
            launch_moe_forward(d_x, moe_ref, d_out_ref, d_scratch, M, stream, stream_aux, ev_fork, ev_join);
            launch_moe_forward(d_x, moe_hyb, d_out_hyb, d_scratch, M, stream, stream_aux, ev_fork, ev_join);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> y_ref(static_cast<size_t>(M) * H), y_hyb(static_cast<size_t>(M) * H);
            HF_CUDA_CHECK(cudaMemcpy(y_ref.data(), d_out_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(y_hyb.data(), d_out_hyb, y_hyb.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_abs = 0.0f;
            const double rr = rel_rmse(y_hyb, y_ref, &max_abs);
            char buf[180];
            std::snprintf(buf, sizeof(buf), "Hybrid MoE (%s, M=%d): rel_rmse=%.2e max_abs=%.2e",
                          label, M, rr, max_abs);
            const double rr_tol = (M > 8) ? 3.5e-3 : 1.5e-3;
            check(rr < rr_tol && max_abs < 5e-3f, buf);
        }
    };

    run_split_case(128, "128-VRAM + 128-CPU");
    run_split_case(1,   "1-VRAM + 255-CPU edge");
}

} // namespace

int main() {
    std::printf("=== Issue #37 Dynamic Arch Config & Hybrid CPU+GPU EXL3 MoE Tests ===\n");
    test_arch_config_and_cli();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP GPU parity: no CUDA/HIP device available\n");
        std::printf("Result: %d passed, %d failed\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
    HF_CUDA_CHECK(cudaSetDevice(0));

    cudaStream_t stream = nullptr, stream_aux = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_aux));
    HF_CUDA_CHECK(cudaEventCreate(&ev_fork));
    HF_CUDA_CHECK(cudaEventCreate(&ev_join));

    test_cpu_vs_gpu_exl3_linear(stream);
    test_hybrid_moe_gpu_parity(stream, stream_aux, ev_fork, ev_join);

    HF_CUDA_CHECK(cudaEventDestroy(ev_fork));
    HF_CUDA_CHECK(cudaEventDestroy(ev_join));
    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    HF_CUDA_CHECK(cudaStreamDestroy(stream_aux));

    std::printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
