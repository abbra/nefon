#include "model_weights.cuh"
#include "in_graph_moe_cache.cuh"
#include "kernel_contract.cuh"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <sstream>
#include <vector>
#include <unordered_set>
#include <fstream>
namespace hf {

namespace {

inline float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Convert FP16 or BF16 safetensor to FP32 on GPU with optional +bias (e.g., +1.0 for zero-init norms)
const float* load_norm_f32(const SafetensorsLoader& loader, StaticGpuArena& arena,
                           const std::string& key, float add_bias, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    size_t numel = 1;
    for (auto d : info.shape) numel *= static_cast<size_t>(d);

    std::vector<float> tmp(numel);
    const void* raw = loader.raw_ptr(key);
    if (info.dtype == "F16") {
        const half* p = static_cast<const half*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __half2float(p[i]) + add_bias;
    } else if (info.dtype == "BF16") {
        const uint16_t* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = bf16_bits_to_float(p[i]) + add_bias;
    } else if (info.dtype == "F32") {
        const float* p = static_cast<const float*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = p[i] + add_bias;
    } else {
        throw std::runtime_error("Unsupported norm dtype '" + info.dtype + "' for " + key);
    }

    float* d_ptr = arena.alloc_typed<float>(numel, key.c_str());
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), numel * sizeof(float), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return d_ptr;
}

// Convert FP16 or BF16 safetensor to FP16 on GPU with optional +bias
const half* load_f16(const SafetensorsLoader& loader, StaticGpuArena& arena,
                     const std::string& key, float add_bias, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    size_t numel = 1;
    for (auto d : info.shape) numel *= static_cast<size_t>(d);

    half* d_ptr = arena.alloc_typed<half>(numel, key.c_str());
    if (info.dtype == "F16" && add_bias == 0.0f) {
        loader.copy_to_gpu(key, d_ptr, numel * sizeof(half), stream);
        return d_ptr;
    }

    std::vector<half> tmp(numel);
    const void* raw = loader.raw_ptr(key);
    if (info.dtype == "F16") {
        const half* p = static_cast<const half*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(__half2float(p[i]) + add_bias);
    } else if (info.dtype == "BF16") {
        const uint16_t* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(bf16_bits_to_float(p[i]) + add_bias);
    } else if (info.dtype == "F32") {
        const float* p = static_cast<const float*>(raw);
        for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(p[i] + add_bias);
    } else {
        throw std::runtime_error("Unsupported f16 dtype '" + info.dtype + "' for " + key);
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return d_ptr;
}

static int parse_exl3_bits_x2(int64_t last_dim, const std::string& tkey) {
    if (last_dim <= 0 || (last_dim % 8) != 0) {
        throw std::runtime_error("Unsupported EXL3 trellis dim2=" + std::to_string(last_dim) + " for " + tkey);
    }
    const int bits_x2 = static_cast<int>(last_dim / 8);
    if (!exl3_valid_bits_x2(bits_x2)) {
        throw std::runtime_error("Unsupported EXL3 bitrate bits_x2=" + std::to_string(bits_x2) + " for " + tkey);
    }
    return bits_x2;
}

static Exl3Codebook detect_exl3_codebook(const SafetensorsLoader& loader, const std::string& prefix) {
    const std::string k_mul1 = prefix + ".mul1";
    const std::string k_mcg  = prefix + ".mcg";
    const bool has_mul1 = loader.has_tensor(k_mul1);
    const bool has_mcg  = loader.has_tensor(k_mcg);
    if (has_mul1 && has_mcg) {
        throw std::runtime_error("Ambiguous EXL3 codebook (both .mul1 and .mcg present) for " + prefix);
    }
    if (has_mcg) {
        const auto& info = loader.get_info(k_mcg);
        if (info.nbytes >= 4) {
            uint32_t v = 0;
            std::memcpy(&v, loader.raw_ptr(k_mcg), sizeof(uint32_t));
            if (v != 0xCBAC1FEDu) {
                throw std::runtime_error("Unsupported EXL3 mcg constant for " + prefix);
            }
        }
        return Exl3Codebook::MCG;
    }
    if (has_mul1) {
        const auto& info = loader.get_info(k_mul1);
        if (info.nbytes >= 4) {
            uint32_t v = 0;
            std::memcpy(&v, loader.raw_ptr(k_mul1), sizeof(uint32_t));
            if (v != 0x83DCD12Du) {
                throw std::runtime_error("Unsupported EXL3 mul1 constant for " + prefix);
            }
        }
        return Exl3Codebook::MUL1;
    }
    return Exl3Codebook::MUL1;
}

Exl3Linear load_exl3_linear(const SafetensorsLoader& loader, StaticGpuArena& arena,
                            const std::string& prefix, int in_f, int out_f, cudaStream_t stream) {
    Exl3Linear w{};
    w.in_features = in_f;
    w.out_features = out_f;

    const std::string tkey = prefix + ".trellis";
    const auto& tinfo = loader.get_info(tkey);
    if (tinfo.shape.size() != 3 || tinfo.shape[0] != in_f / 16 || tinfo.shape[1] != out_f / 16) {
        throw std::runtime_error("Unexpected EXL3 trellis shape for " + tkey);
    }
    w.bits_x2  = parse_exl3_bits_x2(tinfo.shape[2], tkey);
    w.bits     = exl3_bits_from_x2(w.bits_x2);
    w.codebook = detect_exl3_codebook(loader, prefix);

    uint16_t* d_trellis = arena.alloc_typed<uint16_t>(tinfo.nbytes / 2, tkey.c_str());
    loader.copy_to_gpu(tkey, d_trellis, tinfo.nbytes, stream);
    w.trellis = d_trellis;

    w.suh = load_f16(loader, arena, prefix + ".suh", 0.0f, stream);
    w.svh = load_f16(loader, arena, prefix + ".svh", 0.0f, stream);
    return w;
}

// Quantize a 2D FP16/BF16/F32 safetensor to symmetric group-wise INT8 + FP32 scales on GPU (~0.02s total!).
void load_i8_grouped_gpu(const SafetensorsLoader& loader, StaticGpuArena& arena,
                         const std::string& key, int num_groups, int group_size,
                         half* d_stage_f16,
                         const int8_t*& out_i8, const float*& out_scale, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    const size_t numel = static_cast<size_t>(num_groups) * static_cast<size_t>(group_size);
    if (info.dtype == "F16") {
        loader.copy_to_gpu(key, d_stage_f16, numel * sizeof(half), stream);
    } else {
        std::vector<half> tmp(numel);
        const void* raw = loader.raw_ptr(key);
        if (info.dtype == "BF16") {
            const uint16_t* p = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(bf16_bits_to_float(p[i]));
        } else if (info.dtype == "F32") {
            const float* p = static_cast<const float*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype '" + info.dtype + "' for INT8 grouped " + key);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_stage_f16, tmp.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream));
    }

    int8_t* d_q  = arena.alloc_typed<int8_t>(numel, (key + ".i8").c_str());
    float*  d_sc = arena.alloc_typed<float>(num_groups, (key + ".i8_scale").c_str());
    launch_quantize_hc_f16_to_i8(d_stage_f16, d_q, d_sc, num_groups, group_size, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    out_i8    = d_q;
    out_scale = d_sc;
}

// Quantize a 2D FP16/BF16/F32 safetensor to symmetric group-32 Q4 + FP16 scales on GPU (HF_HC_Q4=1).
void load_q4_g32_gpu(const SafetensorsLoader& loader, StaticGpuArena& arena,
                     const std::string& key, int rows, int cols,
                     half* d_stage_f16,
                     const uint8_t*& out_q4, const half*& out_scale, cudaStream_t stream) {
    const auto& info = loader.get_info(key);
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (info.dtype == "F16") {
        loader.copy_to_gpu(key, d_stage_f16, numel * sizeof(half), stream);
    } else {
        std::vector<half> tmp(numel);
        const void* raw = loader.raw_ptr(key);
        if (info.dtype == "BF16") {
            const uint16_t* p = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(bf16_bits_to_float(p[i]));
        } else if (info.dtype == "F32") {
            const float* p = static_cast<const float*>(raw);
            for (size_t i = 0; i < numel; ++i) tmp[i] = __float2half(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype '" + info.dtype + "' for Q4 grouped " + key);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_stage_f16, tmp.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream));
    }

    const int num_groups_32 = static_cast<int>(numel / 32);
    uint8_t* d_q  = arena.alloc_typed<uint8_t>(numel / 2, (key + ".q4").c_str());
    half*    d_sc = arena.alloc_typed<half>(static_cast<size_t>(num_groups_32), (key + ".q4_scale").c_str());
    launch_quantize_hc_f16_to_q4_g32(d_stage_f16, d_q, d_sc, num_groups_32, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    out_q4    = d_q;
    out_scale = d_sc;
}

GatedResidualWeights load_gated_residual(const SafetensorsLoader& loader, StaticGpuArena& arena,
                                         const std::string& prefix, bool has_inject,
                                         half* d_hc_stage_f16, cudaStream_t stream) {
    static const bool use_hc_fp16 = (std::getenv("HF_HC_FP16") != nullptr && std::atoi(std::getenv("HF_HC_FP16")) != 0);
    static const bool use_hc_q4   = (std::getenv("HF_HC_Q4") != nullptr && std::atoi(std::getenv("HF_HC_Q4")) != 0);
    GatedResidualWeights gr{};
    gr.has_inject = has_inject;
    gr.hc_norm_plus1 = load_f16(loader, arena, prefix + ".hc_norm.weight", 1.0f, stream);
    if (use_hc_fp16 || d_hc_stage_f16 == nullptr) {
        gr.down = load_f16(loader, arena, prefix + ".input_mix_weight_down.weight", 0.0f, stream);
        gr.up   = load_f16(loader, arena, prefix + ".input_mix_weight_up.weight", 0.0f, stream);
    } else if (use_hc_q4) {
        load_q4_g32_gpu(loader, arena, prefix + ".input_mix_weight_down.weight",
                        ModelConfig::HC_RANK, ModelConfig::HC_FLAT_DIM,
                        d_hc_stage_f16, gr.down_q4, gr.down_q4_scale, stream);
        load_q4_g32_gpu(loader, arena, prefix + ".input_mix_weight_up.weight",
                        ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK,
                        d_hc_stage_f16, gr.up_q4, gr.up_q4_scale, stream);
    } else {
        // down [256, 8192]: 4 scales per row (1 per 2048-element stream); up [8192, 256]: 1 scale per 256-elem row.
        load_i8_grouped_gpu(loader, arena, prefix + ".input_mix_weight_down.weight",
                            ModelConfig::HC_RANK * ModelConfig::HC_MULT, ModelConfig::HIDDEN_SIZE,
                            d_hc_stage_f16, gr.down_i8, gr.down_scale, stream);
        load_i8_grouped_gpu(loader, arena, prefix + ".input_mix_weight_up.weight",
                            ModelConfig::HC_FLAT_DIM, ModelConfig::HC_RANK,
                            d_hc_stage_f16, gr.up_i8, gr.up_scale, stream);
    }
    if (has_inject) {
        gr.inject = load_f16(loader, arena, prefix + ".block_inject_weight.weight", 0.0f, stream);
    }
    return gr;
}

void load_moe_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, MoEWeights& moe, cudaStream_t stream,
                    int vram_experts = 0,
                    const std::vector<int>* hot_order = nullptr,
                    std::unique_ptr<CpuExl3LayerBlock>* out_cpu_block = nullptr,
                    MappedHostExpertStore* moe_host_store = nullptr, int layer_idx = -1) {
    moe.router_gate = load_f16(loader, arena, prefix + ".gate.weight", 0.0f, stream);
    moe.shared_expert_gate = load_f16(loader, arena, prefix + ".shared_expert_gate.weight", 0.0f, stream);
    moe.shared_gate = load_exl3_linear(loader, arena, prefix + ".shared_expert.gate_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_up   = load_exl3_linear(loader, arena, prefix + ".shared_expert.up_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_down = load_exl3_linear(loader, arena, prefix + ".shared_expert.down_proj",
                                       ModelConfig::SHARED_INTERMEDIATE, ModelConfig::HIDDEN_SIZE, stream);

    constexpr int E = ModelConfig::NUM_EXPERTS;
    constexpr size_t H  = ModelConfig::HIDDEN_SIZE;              // 2048
    constexpr size_t I  = ModelConfig::MOE_INTERMEDIATE;         // 512

    auto detect_family = [&](const char* proj, size_t in_f, size_t out_f,
                             int& bits, int& bits_x2, Exl3Codebook& cb, size_t& stride) {
        const std::string ep0_pfx = prefix + ".experts.0." + proj;
        const std::string ep0 = ep0_pfx + ".trellis";
        const auto& info0 = loader.get_info(ep0);
        if (info0.shape.size() != 3 || info0.shape[0] != static_cast<int64_t>(in_f / 16) ||
            info0.shape[1] != static_cast<int64_t>(out_f / 16)) {
            throw std::runtime_error("Unexpected routed EXL3 trellis shape for " + ep0);
        }
        bits_x2 = parse_exl3_bits_x2(info0.shape[2], ep0);
        bits    = exl3_bits_from_x2(bits_x2);
        cb      = detect_exl3_codebook(loader, ep0_pfx);
        stride  = static_cast<size_t>(info0.nbytes / sizeof(uint16_t));
    };
    detect_family("gate_proj", H, I, moe.gate_bits, moe.gate_bits_x2, moe.gate_codebook, moe.gate_trellis_stride);
    detect_family("up_proj",   H, I, moe.up_bits,   moe.up_bits_x2,   moe.up_codebook,   moe.up_trellis_stride);
    detect_family("down_proj", I, H, moe.down_bits, moe.down_bits_x2, moe.down_codebook, moe.down_trellis_stride);
    // The grouped gate+up kernel decodes both projections with one BITS template parameter & codebook.
    if (moe.gate_bits != moe.up_bits || moe.gate_codebook != moe.up_codebook) {
        throw std::runtime_error("Routed gate/up experts must share bitrate and codebook (gate_x2=" +
                                 std::to_string(moe.gate_bits_x2) + ", up_x2=" + std::to_string(moe.up_bits_x2) + ")");
    }

    const bool offload_trellis = (moe_host_store != nullptr && layer_idx >= 0);
    const int eff_vram_e = (!offload_trellis && vram_experts > 0 && vram_experts < E) ? vram_experts : E;
    moe.num_vram_experts = eff_vram_e;
    moe.d_expert_to_vram = nullptr;
    moe.cpu_offload = nullptr;

    if (offload_trellis || eff_vram_e == E) {
        uint16_t* g_tr = offload_trellis ? nullptr : arena.alloc_typed<uint16_t>(E * moe.gate_trellis_stride, "moe.gate.trellis");
        half* g_su     = arena.alloc_typed<half>(E * H, "moe.gate.suh");
        half* g_sv     = arena.alloc_typed<half>(E * I, "moe.gate.svh");

        uint16_t* u_tr = offload_trellis ? nullptr : arena.alloc_typed<uint16_t>(E * moe.up_trellis_stride, "moe.up.trellis");
        half* u_su     = arena.alloc_typed<half>(E * H, "moe.up.suh");
        half* u_sv     = arena.alloc_typed<half>(E * I, "moe.up.svh");

        uint16_t* d_tr = offload_trellis ? nullptr : arena.alloc_typed<uint16_t>(E * moe.down_trellis_stride, "moe.down.trellis");
        half* d_su     = arena.alloc_typed<half>(E * I, "moe.down.suh");
        half* d_sv     = arena.alloc_typed<half>(E * H, "moe.down.svh");

        // Batch-copy contiguous host buffer -> single GPU memcpy per tensor family (zero repacking, fast load!)
        auto load_family = [&](const char* proj, MoeTensorKind kind, size_t ts,
                               uint16_t* d_t, half* d_s1, half* d_s2, size_t s1_dim, size_t s2_dim) {
            std::vector<uint16_t> h_tr;
            if (!offload_trellis) h_tr.resize(E * ts);
            std::vector<half> hb1(E * s1_dim);
            std::vector<half> hb2(E * s2_dim);
            for (int e = 0; e < E; ++e) {
                std::string ep = prefix + ".experts." + std::to_string(e) + "." + proj;
                if (loader.get_info(ep + ".trellis").nbytes != ts * sizeof(uint16_t)) {
                    throw std::runtime_error("Heterogeneous per-expert EXL3 bit widths are not supported: " + ep);
                }
                if (offload_trellis) {
                    loader.copy_to_host(ep + ".trellis",
                                        moe_host_store->host_expert_ptr(layer_idx, e, kind), ts * sizeof(uint16_t));
                } else {
                    loader.copy_to_host(ep + ".trellis", h_tr.data() + static_cast<size_t>(e) * ts, ts * sizeof(uint16_t));
                }
                loader.copy_to_host(ep + ".suh", hb1.data() + static_cast<size_t>(e) * s1_dim, s1_dim * 2);
                loader.copy_to_host(ep + ".svh", hb2.data() + static_cast<size_t>(e) * s2_dim, s2_dim * 2);
            }
            if (!offload_trellis) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_t, h_tr.data(), E * ts * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_s1, hb1.data(), E * s1_dim * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_s2, hb2.data(), E * s2_dim * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        };

        load_family("gate_proj", MoeTensorKind::Gate, moe.gate_trellis_stride, g_tr, g_su, g_sv, H, I);
        load_family("up_proj",   MoeTensorKind::Up,   moe.up_trellis_stride,   u_tr, u_su, u_sv, H, I);
        load_family("down_proj", MoeTensorKind::Down, moe.down_trellis_stride, d_tr, d_su, d_sv, I, H);

        moe.gate_trellis = g_tr; moe.gate_suh = g_su; moe.gate_svh = g_sv;
        moe.up_trellis   = u_tr; moe.up_suh   = u_su; moe.up_svh   = u_sv;
        moe.down_trellis = d_tr; moe.down_suh = d_su; moe.down_svh = d_sv;
        return;
    }

    // Issue #37: Hybrid VRAM Hot + DDR5 CPU Cold EXL3 Routed-Expert Placement!
    // Rank experts using external router histogram (`--hot-experts`) if supplied, else L2 norm of router_gate[e].
    std::vector<int> ranked;
    ranked.reserve(E);
    if (hot_order != nullptr && !hot_order->empty()) {
        std::vector<uint8_t> seen(E, 0);
        for (int e : *hot_order) {
            if (e >= 0 && e < E && !seen[e]) { seen[e] = 1; ranked.push_back(e); }
        }
        for (int e = 0; e < E; ++e) if (!seen[e]) ranked.push_back(e);
    } else {
        const auto& rinfo = loader.get_info(prefix + ".gate.weight");
        const void* raw = loader.raw_ptr(prefix + ".gate.weight");
        std::vector<std::pair<double, int>> norms(E);
        for (int e = 0; e < E; ++e) {
            double sq = 0.0;
            if (rinfo.dtype == "F16") {
                const half* p = static_cast<const half*>(raw) + static_cast<size_t>(e) * H;
                for (size_t d = 0; d < H; ++d) { double v = __half2float(p[d]); sq += v * v; }
            } else if (rinfo.dtype == "BF16") {
                const uint16_t* p = static_cast<const uint16_t*>(raw) + static_cast<size_t>(e) * H;
                for (size_t d = 0; d < H; ++d) { double v = bf16_bits_to_float(p[d]); sq += v * v; }
            } else {
                const float* p = static_cast<const float*>(raw) + static_cast<size_t>(e) * H;
                for (size_t d = 0; d < H; ++d) { double v = p[d]; sq += v * v; }
            }
            norms[e] = {sq, e};
        }
        std::sort(norms.begin(), norms.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (const auto& kv : norms) ranked.push_back(kv.second);
    }

    auto blk = std::make_unique<CpuExl3LayerBlock>();
    blk->num_experts       = E;
    blk->num_vram_experts  = eff_vram_e;
    blk->num_host_experts  = E - eff_vram_e;
    blk->hidden_size       = static_cast<int>(H);
    blk->intermediate_size = static_cast<int>(I);
    blk->gate_bits_x2      = moe.gate_bits_x2;
    blk->up_bits_x2        = moe.up_bits_x2;
    blk->down_bits_x2      = moe.down_bits_x2;
    blk->gate_codebook     = static_cast<uint8_t>(moe.gate_codebook);
    blk->up_codebook       = static_cast<uint8_t>(moe.up_codebook);
    blk->down_codebook     = static_cast<uint8_t>(moe.down_codebook);
    blk->gate_trellis_stride = moe.gate_trellis_stride;
    blk->up_trellis_stride   = moe.up_trellis_stride;
    blk->down_trellis_stride = moe.down_trellis_stride;
    blk->expert_to_vram.assign(E, -1);
    blk->expert_to_host.assign(E, -1);
    for (int i = 0; i < E; ++i) {
        const int e = ranked[static_cast<size_t>(i)];
        if (i < eff_vram_e) blk->expert_to_vram[e] = i;
        else                blk->expert_to_host[e] = i - eff_vram_e;
    }

    const int C = blk->num_host_experts;
    uint16_t* g_tr = arena.alloc_typed<uint16_t>(static_cast<size_t>(eff_vram_e) * moe.gate_trellis_stride, "moe.hot.gate.tr");
    half* g_su     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * H, "moe.hot.gate.suh");
    half* g_sv     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * I, "moe.hot.gate.svh");
    uint16_t* u_tr = arena.alloc_typed<uint16_t>(static_cast<size_t>(eff_vram_e) * moe.up_trellis_stride, "moe.hot.up.tr");
    half* u_su     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * H, "moe.hot.up.suh");
    half* u_sv     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * I, "moe.hot.up.svh");
    uint16_t* d_tr = arena.alloc_typed<uint16_t>(static_cast<size_t>(eff_vram_e) * moe.down_trellis_stride, "moe.hot.down.tr");
    half* d_su     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * I, "moe.hot.down.suh");
    half* d_sv     = arena.alloc_typed<half>(static_cast<size_t>(eff_vram_e) * H, "moe.hot.down.svh");

    auto load_split_family = [&](const char* proj, size_t ts,
                                 uint16_t* d_t, half* d_s1, half* d_s2,
                                 std::vector<uint16_t>& c_t, std::vector<uint16_t>& c_s1, std::vector<uint16_t>& c_s2,
                                 size_t s1_dim, size_t s2_dim) {
        std::vector<uint16_t> hv_tr(static_cast<size_t>(eff_vram_e) * ts);
        std::vector<half>     hv_s1(static_cast<size_t>(eff_vram_e) * s1_dim);
        std::vector<half>     hv_s2(static_cast<size_t>(eff_vram_e) * s2_dim);
        c_t.resize(static_cast<size_t>(C) * ts);
        c_s1.resize(static_cast<size_t>(C) * s1_dim);
        c_s2.resize(static_cast<size_t>(C) * s2_dim);
        for (int e = 0; e < E; ++e) {
            const std::string ep = prefix + ".experts." + std::to_string(e) + "." + proj;
            if (loader.get_info(ep + ".trellis").nbytes != ts * sizeof(uint16_t)) {
                throw std::runtime_error("Heterogeneous per-expert EXL3 bit widths are not supported: " + ep);
            }
            const int vs = blk->expert_to_vram[e];
            if (vs >= 0) {
                loader.copy_to_host(ep + ".trellis", hv_tr.data() + static_cast<size_t>(vs) * ts, ts * sizeof(uint16_t));
                loader.copy_to_host(ep + ".suh", hv_s1.data() + static_cast<size_t>(vs) * s1_dim, s1_dim * 2);
                loader.copy_to_host(ep + ".svh", hv_s2.data() + static_cast<size_t>(vs) * s2_dim, s2_dim * 2);
            } else {
                const int hs = blk->expert_to_host[e];
                loader.copy_to_host(ep + ".trellis", c_t.data() + static_cast<size_t>(hs) * ts, ts * sizeof(uint16_t));
                loader.copy_to_host(ep + ".suh", c_s1.data() + static_cast<size_t>(hs) * s1_dim, s1_dim * 2);
                loader.copy_to_host(ep + ".svh", c_s2.data() + static_cast<size_t>(hs) * s2_dim, s2_dim * 2);
            }
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_t,  hv_tr.data(), hv_tr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s1, hv_s1.data(), hv_s1.size() * sizeof(half), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s2, hv_s2.data(), hv_s2.size() * sizeof(half), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    load_split_family("gate_proj", moe.gate_trellis_stride, g_tr, g_su, g_sv,
                      blk->gate_trellis, blk->gate_suh, blk->gate_svh, H, I);
    load_split_family("up_proj",   moe.up_trellis_stride,   u_tr, u_su, u_sv,
                      blk->up_trellis,   blk->up_suh,   blk->up_svh,   H, I);
    load_split_family("down_proj", moe.down_trellis_stride, d_tr, d_su, d_sv,
                      blk->down_trellis, blk->down_suh, blk->down_svh, I, H);

    int32_t* d_map = arena.alloc_typed<int32_t>(E, "moe.expert_to_vram");
    HF_CUDA_CHECK(cudaMemcpyAsync(d_map, blk->expert_to_vram.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    moe.gate_trellis = g_tr; moe.gate_suh = g_su; moe.gate_svh = g_sv;
    moe.up_trellis   = u_tr; moe.up_suh   = u_su; moe.up_svh   = u_sv;
    moe.down_trellis = d_tr; moe.down_suh = d_su; moe.down_svh = d_sv;
    moe.d_expert_to_vram = d_map;
    moe.cpu_offload = blk.get();
    if (out_cpu_block != nullptr) *out_cpu_block = std::move(blk);
}

void load_qsa_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, QSAWeights& qsa, cudaStream_t stream) {
    qsa.q_proj = load_exl3_linear(loader, arena, prefix + ".q_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_Q_OUT_DIM, stream);
    qsa.k_proj = load_exl3_linear(loader, arena, prefix + ".k_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.v_proj = load_exl3_linear(loader, arena, prefix + ".v_proj", ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_KV_OUT_DIM, stream);
    qsa.o_proj = load_exl3_linear(loader, arena, prefix + ".o_proj", ModelConfig::QSA_O_IN_DIM, ModelConfig::HIDDEN_SIZE, stream);
    qsa.index_qk_proj = load_exl3_linear(loader, arena, prefix + ".indexer.index_qk_proj",
                                         ModelConfig::HIDDEN_SIZE, ModelConfig::QSA_IDX_OUT_DIM, stream);
    qsa.q_norm_p1     = load_norm_f32(loader, arena, prefix + ".q_norm.weight", 1.0f, stream);
    qsa.k_norm_p1     = load_norm_f32(loader, arena, prefix + ".k_norm.weight", 1.0f, stream);
    qsa.idx_q_norm_p1 = load_norm_f32(loader, arena, prefix + ".indexer.q_layernorm.weight", 1.0f, stream);
    qsa.idx_k_norm_p1 = load_norm_f32(loader, arena, prefix + ".indexer.k_layernorm.weight", 1.0f, stream);
}

void load_gdn_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, GDNWeights& gdn, cudaStream_t stream) {
    gdn.in_proj_qkv = load_exl3_linear(loader, arena, prefix + ".in_proj_qkv", ModelConfig::HIDDEN_SIZE, ModelConfig::GDN_QKV_DIM, stream);
    gdn.in_proj_z   = load_exl3_linear(loader, arena, prefix + ".in_proj_z",   ModelConfig::HIDDEN_SIZE, ModelConfig::GDN_V_DIM, stream);
    gdn.out_proj    = load_exl3_linear(loader, arena, prefix + ".out_proj",    ModelConfig::GDN_V_DIM,   ModelConfig::HIDDEN_SIZE, stream);
    gdn.in_proj_a   = load_f16(loader, arena, prefix + ".in_proj_a.weight", 0.0f, stream);
    gdn.in_proj_b   = load_f16(loader, arena, prefix + ".in_proj_b.weight", 0.0f, stream);
    gdn.a_log       = load_norm_f32(loader, arena, prefix + ".A_log", 0.0f, stream);
    gdn.dt_bias     = load_norm_f32(loader, arena, prefix + ".dt_bias", 0.0f, stream);
    gdn.conv1d      = load_f16(loader, arena, prefix + ".conv1d.weight", 0.0f, stream);
    gdn.norm        = load_norm_f32(loader, arena, prefix + ".norm.weight", 0.0f, stream); // NO +1 bias!
}

} // namespace

ModelArchConfig ModelArchConfig::load_from_json_file(const std::string& json_path) {
    ModelArchConfig cfg{};
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("Cannot open model config.json: " + json_path);
    nlohmann::json root = nlohmann::json::parse(f);
    const nlohmann::json& tc = (root.contains("text_config") && root["text_config"].is_object())
        ? root["text_config"] : root;

    auto rd_int = [&](const char* k, int def_v) -> int {
        return (tc.contains(k) && tc[k].is_number_integer()) ? tc[k].get<int>() : def_v;
    };
    auto rd_flt = [&](const char* k, float def_v) -> float {
        return (tc.contains(k) && tc[k].is_number()) ? tc[k].get<float>() : def_v;
    };

    cfg.num_layers               = rd_int("num_hidden_layers", cfg.num_layers);
    cfg.hidden_size              = rd_int("hidden_size", cfg.hidden_size);
    cfg.hc_mult                  = rd_int("hc_count", cfg.hc_mult);
    cfg.hc_rank                  = rd_int("hc_lowrank", cfg.hc_rank);
    cfg.vocab_size               = rd_int("vocab_size", cfg.vocab_size);
    cfg.max_position_embeddings  = rd_int("max_position_embeddings", cfg.max_position_embeddings);
    cfg.num_experts              = rd_int("num_experts", cfg.num_experts);
    cfg.top_k                    = rd_int("num_experts_per_tok", cfg.top_k);
    cfg.moe_intermediate_size    = rd_int("moe_intermediate_size", cfg.moe_intermediate_size);
    cfg.shared_intermediate_size = rd_int("shared_expert_intermediate_size", cfg.shared_intermediate_size);
    cfg.qsa_num_q_heads          = rd_int("num_attention_heads", cfg.qsa_num_q_heads);
    cfg.qsa_num_kv_heads         = rd_int("num_key_value_heads", cfg.qsa_num_kv_heads);
    cfg.qsa_head_dim             = rd_int("head_dim", cfg.qsa_head_dim);
    cfg.qsa_idx_q_heads          = rd_int("indexer_n_heads", cfg.qsa_idx_q_heads);
    cfg.qsa_idx_head_dim         = rd_int("indexer_head_dim", cfg.qsa_idx_head_dim);
    cfg.qsa_idx_compress         = rd_int("indexer_compress_ratio", cfg.qsa_idx_compress);
    cfg.qsa_idx_budget           = rd_int("indexer_budget", cfg.qsa_idx_budget);
    cfg.gdn_num_k_heads          = rd_int("linear_num_key_heads", cfg.gdn_num_k_heads);
    cfg.gdn_num_v_heads          = rd_int("linear_num_value_heads", cfg.gdn_num_v_heads);
    cfg.gdn_k_head_dim           = rd_int("linear_key_head_dim", cfg.gdn_k_head_dim);
    cfg.gdn_v_head_dim           = rd_int("linear_value_head_dim", cfg.gdn_v_head_dim);
    cfg.gdn_conv_k               = rd_int("linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.rms_norm_eps             = rd_flt("rms_norm_eps", cfg.rms_norm_eps);

    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const auto& rp = tc["rope_parameters"];
        if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) {
            cfg.qsa_rope_theta = rp["rope_theta"].get<float>();
        }
        if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
            cfg.qsa_rope_dim = static_cast<int>(std::lround(rp["partial_rotary_factor"].get<double>() * cfg.qsa_head_dim));
        }
    } else if (tc.contains("rope_theta") && tc["rope_theta"].is_number()) {
        cfg.qsa_rope_theta = tc["rope_theta"].get<float>();
    }

    cfg.layer_is_qsa.assign(static_cast<size_t>(std::max(0, cfg.num_layers)), 0u);
    if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
        static_cast<int>(tc["layer_types"].size()) == cfg.num_layers) {
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string t = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
            cfg.layer_is_qsa[static_cast<size_t>(l)] = (t == "full_attention") ? 1u : 0u;
        }
    } else {
        const int interval = std::max(1, rd_int("full_attention_interval", 4));
        for (int l = 0; l < cfg.num_layers; ++l) {
            cfg.layer_is_qsa[static_cast<size_t>(l)] = ((l % interval) == (interval - 1)) ? 1u : 0u;
        }
    }
    cfg.loaded_from_config_json = true;
    return cfg;
}

ModelArchConfig ModelArchConfig::load_from_model_dir(const std::string& model_dir) {
    const auto p = std::filesystem::path(model_dir) / "config.json";
    if (std::filesystem::is_regular_file(p)) {
        return load_from_json_file(p.string());
    }
    ModelArchConfig def{};
    def.layer_is_qsa.resize(ModelConfig::NUM_LAYERS, 0u);
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        def.layer_is_qsa[static_cast<size_t>(l)] = ModelConfig::is_qsa_layer(l) ? 1u : 0u;
    }
    return def;
}

void ModelArchConfig::validate_exl3_runtime() const {
    if (num_layers <= 0 || num_layers > ModelConfig::NUM_LAYERS) {
        throw std::runtime_error("ModelArchConfig: unsupported num_hidden_layers=" + std::to_string(num_layers) +
                                 " (compiled max=" + std::to_string(ModelConfig::NUM_LAYERS) + ")");
    }
    if (hidden_size != ModelConfig::HIDDEN_SIZE ||
        qsa_head_dim != ModelConfig::QSA_HEAD_DIM ||
        gdn_k_head_dim != ModelConfig::GDN_K_HEAD_DIM ||
        gdn_v_head_dim != ModelConfig::GDN_V_HEAD_DIM) {
        throw std::runtime_error("ModelArchConfig: unsupported head/hidden dims (H=" + std::to_string(hidden_size) +
                                 ", qsa_hd=" + std::to_string(qsa_head_dim) +
                                 ", gdn_hd=" + std::to_string(gdn_k_head_dim) + ")");
    }
    if (num_experts != ModelConfig::NUM_EXPERTS || top_k != ModelConfig::TOP_K ||
        moe_intermediate_size != ModelConfig::MOE_INTERMEDIATE) {
        throw std::runtime_error("ModelArchConfig: unsupported MoE dims (E=" + std::to_string(num_experts) +
                                 ", top_k=" + std::to_string(top_k) +
                                 ", inter=" + std::to_string(moe_intermediate_size) + ")");
    }
}

static std::vector<std::vector<int>> load_hot_experts_file(const std::string& path, int num_layers) {
    std::vector<std::vector<int>> per_layer(static_cast<size_t>(num_layers));
    if (path.empty()) return per_layer;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open --hot-experts file: " + path);
    std::string line;
    int l = 0;
    while (l < num_layers && std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tok;
        while (iss >> tok) {
            if (tok.back() == ':' || tok.find("layer") != std::string::npos) continue;
            try {
                int id = std::stoi(tok);
                if (id >= 0 && id < ModelConfig::NUM_EXPERTS) per_layer[static_cast<size_t>(l)].push_back(id);
            } catch (...) {}
        }
        ++l;
    }
    return per_layer;
}

void Qwen4ModelWeights::load(const std::string& model_dir,
                             StaticGpuArena& arena,
                             HostHugePageDma& host_dma,
                             bool load_mtp,
                             cudaStream_t stream,
                             const std::string& mtp_model_path,
                             int vram_experts,
                             const std::string& hot_experts_path,
                             MappedHostExpertStore* moe_host_store) {
    auto t0 = std::chrono::steady_clock::now();
    arch = ModelArchConfig::load_from_model_dir(model_dir);
    arch.validate_exl3_runtime();
    if (arch.loaded_from_config_json) {
        std::fprintf(stderr,
                     "[Arch] Loaded config.json: L=%d (GDN=%d, QSA=%d), H=%d, E=%d top-%d, inter=%d, V=%d\n",
                     arch.num_layers, arch.num_gdn_layers(), arch.num_qsa_layers(),
                     arch.hidden_size, arch.num_experts, arch.top_k,
                     arch.moe_intermediate_size, arch.vocab_size);
    }

    SafetensorsLoader loader;
    loader.open_directory(model_dir);

    const size_t start_off = arena.used();
    cpu_offload_layers.clear();
    total_host_offload_bytes = 0;
    const int eff_vram_e = (vram_experts > 0 && vram_experts < ModelConfig::NUM_EXPERTS)
        ? vram_experts : ModelConfig::NUM_EXPERTS;
    vram_experts_per_layer = eff_vram_e;
    const auto hot_orders = load_hot_experts_file(hot_experts_path, arch.num_layers);

    // 1. Host DRAM HugePages: embed_tokens (BF16) + 128 EXL3-4bpw ngram shards + metadata
    loader.copy_to_host("model.language_model.embed_tokens.weight",
                        host_dma.embed_table_ptr(),
                        static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::HIDDEN_SIZE * 2);

    const std::string ng_pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    int64_t offs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t szs[ModelConfig::PLE_NUM_HEADS]{};
    int64_t mults[ModelConfig::PLE_NGRAM_SIZE]{};
    loader.copy_to_host(ng_pfx + "head_offsets", offs, sizeof(offs));
    loader.copy_to_host(ng_pfx + "head_vocab_sizes", szs, sizeof(szs));
    loader.copy_to_host(ng_pfx + "layer_multipliers", mults, sizeof(mults));
    host_dma.set_ngram_metadata(offs, szs, mults);
    if (host_dma.uses_mmap_ngram()) {
        auto locs = loader.get_ngram_shard_locations();
        std::vector<HostHugePageDma::NgramMmapShardDesc> descs;
        descs.reserve(locs.size());
        for (auto& l : locs) {
            descs.push_back({std::move(l.path), l.file_offset, l.nbytes});
        }
        host_dma.mount_mmap_ngram_shards(descs);
    } else {
        loader.load_ngram_shards_to_host(host_dma.ngram_table_ptr(), host_dma.ngram_table_bytes());
    }

    // 2. GPU PLE weights (layers.1.ple)
    const std::string ple_pfx = "model.language_model.layers.1.ple";
    ple.key_proj      = load_f16(loader, arena, ple_pfx + ".key_proj.weight", 0.0f, stream);
    ple.value_proj    = load_f16(loader, arena, ple_pfx + ".value_proj.weight", 0.0f, stream);
    ple.norm_key_p1   = load_norm_f32(loader, arena, ple_pfx + ".norm_key.weight", 1.0f, stream);
    ple.norm_query_p1 = load_norm_f32(loader, arena, ple_pfx + ".norm_query.weight", 1.0f, stream);
    ple.norm_conv_p1  = load_norm_f32(loader, arena, ple_pfx + ".norm_conv.weight", 1.0f, stream);
    ple.conv1d        = load_f16(loader, arena, ple_pfx + ".conv1d.weight", 0.0f, stream);
    ple.head_bias     = load_f16(loader, arena, ng_pfx + "head_bias", 0.0f, stream);

    // Temporary 4 MiB GPU staging buffer for fast GPU INT8 HC quantization (freed right after loading).
    half* d_hc_stage = nullptr;
    const bool use_hc_fp16 = (std::getenv("HF_HC_FP16") != nullptr && std::atoi(std::getenv("HF_HC_FP16")) != 0);
    if (!use_hc_fp16) {
        HF_CUDA_CHECK(cudaMalloc(&d_hc_stage, size_t(ModelConfig::HC_RANK) * ModelConfig::HC_FLAT_DIM * sizeof(half)));
    }

    // 3. Backbone Layers (driven by config.json arch.num_layers & arch.is_qsa_layer(l))
    for (int l = 0; l < arch.num_layers; ++l) {
        auto& lw = layers[l];
        lw.layer_idx = l;
        lw.is_qsa = arch.is_qsa_layer(l);
        const std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_gated_residual(loader, arena, lp + ".attn_hyper_connection", true, d_hc_stage, stream);
        lw.mlp_hc  = load_gated_residual(loader, arena, lp + ".mlp_hyper_connection", true, d_hc_stage, stream);

        if (lw.is_qsa) {
            load_qsa_block(loader, arena, lp + ".self_attn", lw.qsa, stream);
        } else {
            load_gdn_block(loader, arena, lp + ".linear_attn", lw.gdn, stream);
        }
        std::unique_ptr<CpuExl3LayerBlock> cpu_blk;
        const auto* hot_ptr = (!hot_orders[static_cast<size_t>(l)].empty())
            ? &hot_orders[static_cast<size_t>(l)] : nullptr;
        load_moe_block(loader, arena, lp + ".mlp", lw.moe, stream, eff_vram_e, hot_ptr, &cpu_blk,
                       moe_host_store, l);
        if (cpu_blk) {
            total_host_offload_bytes += cpu_blk->host_bytes();
            cpu_offload_layers.push_back(std::move(cpu_blk));
        }
    }

    // 4. Final combine-less hyper_connection_mixer + 6-bpw lm_head
    final_mixer = load_gated_residual(loader, arena, "model.language_model.hyper_connection_mixer", false, d_hc_stage, stream);
    lm_head = load_exl3_linear(loader, arena, "lm_head", ModelConfig::HIDDEN_SIZE, ModelConfig::VOCAB_SIZE, stream);

    // 5. Optional EXL3 MTP drafter (~432 MiB): bundled in base checkpoint OR standalone --mtp-model sidecar
    mtp.loaded = false;
    bool mtp_from_sidecar = false;
    if (load_mtp) {
        SafetensorsLoader sidecar_loader;
        SafetensorsLoader* mtp_src = &loader;
        if (!mtp_model_path.empty()) {
            namespace fs = std::filesystem;
            if (!fs::exists(mtp_model_path)) {
                throw std::runtime_error("MTP sidecar path does not exist: " + mtp_model_path);
            }
            if (fs::is_directory(mtp_model_path)) {
                sidecar_loader.open_directory(mtp_model_path);
            } else {
                sidecar_loader.open_files({mtp_model_path});
            }
            if (!sidecar_loader.has_tensor("mtp.fc_hidden.trellis")) {
                throw std::runtime_error("MTP sidecar missing required EXL3 tensor 'mtp.fc_hidden.trellis': " + mtp_model_path);
            }
            mtp_src = &sidecar_loader;
            mtp_from_sidecar = true;
        }
        if (mtp_src->has_tensor("mtp.fc_hidden.trellis")) {
            mtp.pre_fc_norm_hidden_p1 = load_norm_f32(*mtp_src, arena, "mtp.pre_fc_norm_hidden.weight", 1.0f, stream);
            mtp.pre_fc_norm_embed_p1  = load_norm_f32(*mtp_src, arena, "mtp.pre_fc_norm_embedding.weight", 1.0f, stream);
            mtp.fc_hidden    = load_exl3_linear(*mtp_src, arena, "mtp.fc_hidden", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
            mtp.fc_embedding = load_exl3_linear(*mtp_src, arena, "mtp.fc_embedding", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
            mtp.layer0.layer_idx = 0;
            mtp.layer0.is_qsa = true;
            mtp.layer0.attn_hc = load_gated_residual(*mtp_src, arena, "mtp.layers.0.attn_hyper_connection", true, d_hc_stage, stream);
            mtp.layer0.mlp_hc  = load_gated_residual(*mtp_src, arena, "mtp.layers.0.mlp_hyper_connection", true, d_hc_stage, stream);
            load_qsa_block(*mtp_src, arena, "mtp.layers.0.self_attn", mtp.layer0.qsa, stream);
            load_moe_block(*mtp_src, arena, "mtp.layers.0.mlp", mtp.layer0.moe, stream);
            mtp.final_mixer = load_gated_residual(*mtp_src, arena, "mtp.hyper_connection_mixer", false, d_hc_stage, stream);
            mtp.loaded = true;
        }
    }
    if (d_hc_stage != nullptr) {
        (void)cudaFree(d_hc_stage);
    }

    // 5b. Optional NanoSpec sub-vocab INT8 LM-head (NEFON_MTP_NANOSPEC=1 or NEFON_DF2_NANOSPEC=1)
    mtp_nanospec.destroy();
    const bool df2_nanospec = (std::getenv("NEFON_DF2_NANOSPEC") != nullptr &&
                               std::atoi(std::getenv("NEFON_DF2_NANOSPEC")) != 0);
    if ((mtp.loaded && mtp_nanospec_env_enabled()) || df2_nanospec) {
        const int cap_ov = (df2_nanospec && std::getenv("NEFON_MTP_NANOSPEC_CAP") == nullptr) ? 8192 : 0;
        build_mtp_nanospec_head(lm_head, mtp_nanospec, stream, cap_ov, /*force_enable=*/df2_nanospec);
    }

    total_gpu_weight_bytes = arena.used() - start_off;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[Weights] Loaded Qwen4-35B-A3B (mtp=%s, vram_experts=%d/%d) into static GPU arena: %.2f MiB VRAM%s in %.2fs\n",
                 mtp.loaded ? (mtp_from_sidecar ? "ON[sidecar]" : "ON[bundled]") : "OFF",
                 vram_experts_per_layer, ModelConfig::NUM_EXPERTS,
                 double(total_gpu_weight_bytes) / (1024.0 * 1024.0),
                 total_host_offload_bytes > 0
                     ? (" + " + std::to_string(static_cast<int>(total_host_offload_bytes / (1024ULL * 1024ULL))) + " MiB DDR5 cold experts").c_str()
                     : "",
                 secs);
}


namespace {

inline void wht128_cpu_inplace(float* v) {
    // Exact 128-point normalized Walsh-Hadamard transform (matching wht128_warp_f32: H * H = I).
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

std::vector<float> read_tensor_f32(const SafetensorsLoader& loader, const std::string& key,
                                   int64_t exp_rows, int64_t exp_cols) {
    const auto& info = loader.get_info(key);
    if (info.shape.size() != 2 || info.shape[0] != exp_rows || info.shape[1] != exp_cols) {
        throw std::runtime_error("LoRA tensor shape mismatch for " + key);
    }
    const size_t n = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
    std::vector<float> out(n);
    const void* raw = loader.raw_ptr(key);
    if (info.dtype == "F32") {
        std::memcpy(out.data(), raw, n * sizeof(float));
    } else if (info.dtype == "F16") {
        const half* p = static_cast<const half*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = __half2float(p[i]);
    } else if (info.dtype == "BF16") {
        const uint16_t* p = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_float(p[i]);
    } else {
        throw std::runtime_error("Unsupported LoRA dtype '" + info.dtype + "' for " + key);
    }
    return out;
}

const half* upload_f32_as_f16(StaticGpuArena& arena, const std::vector<float>& src,
                              float scale, const char* tag, cudaStream_t stream) {
    std::vector<half> tmp(src.size());
    for (size_t i = 0; i < src.size(); ++i) tmp[i] = __float2half(src[i] * scale);
    half* d_ptr = arena.alloc_typed<half>(tmp.size(), tag);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), tmp.size() * sizeof(half), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return d_ptr;
}

} // namespace

void Qwen4ModelWeights::load_peft_lora(const std::string& lora_dir,
                                       float user_scale,
                                       StaticGpuArena& arena,
                                       cudaStream_t stream) {
    lora_rank = 0;
    total_lora_bytes = 0;
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        layers[l].qsa.lora = {};
        layers[l].moe.shared_lora = {};
    }
    if (lora_dir.empty() || user_scale == 0.0f) return;

    const std::string cfg_path = lora_dir + "/adapter_config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) throw std::runtime_error("LoRA: failed to open " + cfg_path);
    nlohmann::json cfg = nlohmann::json::parse(ifs);
    if (cfg.value("use_dora", false)) {
        throw std::runtime_error("LoRA: DoRA adapters (use_dora=true) are not supported; please provide a standard LoRA/rsLoRA adapter");
    }

    const int rank = cfg.at("r").get<int>();
    const float alpha = cfg.at("lora_alpha").get<float>();
    const bool use_rslora = cfg.value("use_rslora", false);
    if (rank <= 0 || rank > 128) {
        throw std::runtime_error("LoRA: unsupported rank " + std::to_string(rank) + " (expected 1..128)");
    }
    auto compute_eff_scale = [&](float a, int r) -> float {
        return user_scale * (use_rslora ? (a / std::sqrt(static_cast<float>(r)))
                                        : (a / static_cast<float>(r)));
    };
    const float eff_scale = compute_eff_scale(alpha, rank);

    auto resolve_pattern_float = [&](const char* field, const std::string& full_key,
                                     const char* proj_name, float fallback) -> float {
        if (!cfg.contains(field) || !cfg[field].is_object()) return fallback;
        const auto& pat_map = cfg[field];
        std::string mod_path = full_key;
        const size_t pos = mod_path.rfind(".lora_");
        if (pos != std::string::npos) mod_path.resize(pos);

        size_t best_len = 0;
        float best_val = fallback;
        bool found = false;
        for (auto it = pat_map.begin(); it != pat_map.end(); ++it) {
            if (!it.value().is_number()) continue;
            const std::string& pat = it.key();
            bool match = (mod_path == pat) ||
                         (mod_path.size() > pat.size() &&
                          mod_path.compare(mod_path.size() - pat.size(), pat.size(), pat) == 0 &&
                          mod_path[mod_path.size() - pat.size() - 1] == '.');
            if (!match && pat == proj_name) match = true;
            if (match && pat.size() >= best_len) {
                best_len = pat.size();
                best_val = it.value().get<float>();
                found = true;
            }
        }
        return found ? best_val : fallback;
    };

    auto resolve_alpha = [&](const std::string& full_key, const char* proj_name) -> float {
        return resolve_pattern_float("alpha_pattern", full_key, proj_name, alpha);
    };
    auto resolve_rank = [&](const std::string& full_key, const char* proj_name) -> int {
        const float rf = resolve_pattern_float("rank_pattern", full_key, proj_name, static_cast<float>(rank));
        const int r = static_cast<int>(std::lround(rf));
        if (r <= 0 || r > 128) {
            throw std::runtime_error("LoRA: unsupported pattern rank " + std::to_string(r) +
                                     " for " + full_key + " (expected 1..128)");
        }
        return r;
    };

    std::unordered_set<std::string> consumed_lora_keys;
    SafetensorsLoader loader;
    loader.open_directory(lora_dir);

    auto find_key = [&](int layer_idx, const char* submod, const char* proj, const char* ab) -> std::string {
        const std::string ls = std::to_string(layer_idx);
        const std::string rel = "layers." + ls + "." + submod + "." + proj + ".lora_" + ab + ".weight";
        static const char* kPrefixes[] = {
            "base_model.model.model.language_model.",
            "base_model.model.model.",
            "base_model.model.",
            "model.language_model.",
            "model.",
            "",
        };
        for (const char* p : kPrefixes) {
            std::string cand = std::string(p) + rel;
            if (loader.has_tensor(cand)) return cand;
        }
        return {};
    };

    const size_t start_off = arena.used();
    int loaded_qsa_layers = 0;
    int loaded_shared_layers = 0;
    std::vector<half> h_suh(ModelConfig::QSA_O_IN_DIM);

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        // 1. QSA self_attn LoRA (q_proj, k_proj, v_proj, o_proj) on QSA layers
        if (layers[l].is_qsa) {
            const std::string k_qA = find_key(l, "self_attn", "q_proj", "A");
            const std::string k_qB = find_key(l, "self_attn", "q_proj", "B");
            const std::string k_kA = find_key(l, "self_attn", "k_proj", "A");
            const std::string k_kB = find_key(l, "self_attn", "k_proj", "B");
            const std::string k_vA = find_key(l, "self_attn", "v_proj", "A");
            const std::string k_vB = find_key(l, "self_attn", "v_proj", "B");
            const std::string k_oA = find_key(l, "self_attn", "o_proj", "A");
            const std::string k_oB = find_key(l, "self_attn", "o_proj", "B");
            if (!k_qA.empty() || !k_qB.empty() || !k_kA.empty() || !k_kB.empty() ||
                !k_vA.empty() || !k_vB.empty() || !k_oA.empty() || !k_oB.empty()) {
                if (k_qA.empty() || k_qB.empty() || k_kA.empty() || k_kB.empty() ||
                    k_vA.empty() || k_vB.empty() || k_oA.empty() || k_oB.empty()) {
                    throw std::runtime_error("LoRA: partial QSA layer " + std::to_string(l) + " (expected q/k/v/o)");
                }

                const int r_q = resolve_rank(k_qA, "q_proj");
                const int r_k = resolve_rank(k_kA, "k_proj");
                const int r_v = resolve_rank(k_vA, "v_proj");
                const int r_o = resolve_rank(k_oA, "o_proj");
                if (r_q != r_k || r_q != r_v || r_q != r_o) {
                    throw std::runtime_error("LoRA: mismatched QSA projection ranks on layer " + std::to_string(l));
                }

                auto qA = read_tensor_f32(loader, k_qA, r_q, ModelConfig::HIDDEN_SIZE);
                auto kA = read_tensor_f32(loader, k_kA, r_q, ModelConfig::HIDDEN_SIZE);
                auto vA = read_tensor_f32(loader, k_vA, r_q, ModelConfig::HIDDEN_SIZE);
                auto qB = read_tensor_f32(loader, k_qB, ModelConfig::QSA_Q_OUT_DIM, r_q);
                auto kB = read_tensor_f32(loader, k_kB, ModelConfig::QSA_KV_OUT_DIM, r_q);
                auto vB = read_tensor_f32(loader, k_vB, ModelConfig::QSA_KV_OUT_DIM, r_q);
                auto oA = read_tensor_f32(loader, k_oA, r_q, ModelConfig::QSA_O_IN_DIM);
                auto oB = read_tensor_f32(loader, k_oB, ModelConfig::HIDDEN_SIZE, r_q);

                consumed_lora_keys.insert({k_qA, k_qB, k_kA, k_kB, k_vA, k_vB, k_oA, k_oB});
                // Pack fused [3*r_q, 2048] QKV LoRA-A matrix
                std::vector<float> qkvA;
                qkvA.reserve(qA.size() + kA.size() + vA.size());
                qkvA.insert(qkvA.end(), qA.begin(), qA.end());
                qkvA.insert(qkvA.end(), kA.begin(), kA.end());
                qkvA.insert(qkvA.end(), vA.begin(), vA.end());

                // Pre-rotate o_proj LoRA-A by WHT128(oA / o_proj.suh) once for zero-overhead prerotated decode path.
                auto& qsa = layers[l].qsa;
                HF_CUDA_CHECK(cudaMemcpyAsync(h_suh.data(), qsa.o_proj.suh,
                                              h_suh.size() * sizeof(half), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> oA_prerot(oA.size());
                for (int r = 0; r < r_q; ++r) {
                    const float* src_row = oA.data() + static_cast<size_t>(r) * ModelConfig::QSA_O_IN_DIM;
                    float* dst_row       = oA_prerot.data() + static_cast<size_t>(r) * ModelConfig::QSA_O_IN_DIM;
                    for (int c = 0; c < ModelConfig::QSA_O_IN_DIM; ++c) {
                        const float s = __half2float(h_suh[c]);
                        dst_row[c] = (std::fabs(s) > 1e-8f) ? (src_row[c] / s) : 0.0f;
                    }
                    for (int b = 0; b < ModelConfig::QSA_O_IN_DIM; b += 128) {
                        wht128_cpu_inplace(dst_row + b);
                    }
                }

                const float eff_q = compute_eff_scale(resolve_alpha(k_qB, "q_proj"), r_q);
                const float eff_k = compute_eff_scale(resolve_alpha(k_kB, "k_proj"), r_q);
                const float eff_v = compute_eff_scale(resolve_alpha(k_vB, "v_proj"), r_q);
                const float eff_o = compute_eff_scale(resolve_alpha(k_oB, "o_proj"), r_q);

                auto& lw = qsa.lora;
                lw.rank       = r_q;
                lw.qkv_A      = upload_f32_as_f16(arena, qkvA, 1.0f, "lora.qkv_A", stream);
                lw.q_B        = upload_f32_as_f16(arena, qB, eff_q, "lora.q_B", stream);
                lw.k_B        = upload_f32_as_f16(arena, kB, eff_k, "lora.k_B", stream);
                lw.v_B        = upload_f32_as_f16(arena, vB, eff_v, "lora.v_B", stream);
                lw.o_A        = upload_f32_as_f16(arena, oA, 1.0f, "lora.o_A", stream);
                lw.o_A_prerot = upload_f32_as_f16(arena, oA_prerot, 1.0f, "lora.o_A_prerot", stream);
                lw.o_B        = upload_f32_as_f16(arena, oB, eff_o, "lora.o_B", stream);
                ++loaded_qsa_layers;
            }
        }

        // 2. MoE shared_expert LoRA (gate_proj, up_proj, down_proj) across all 40 layers
        {
            const std::string k_gA = find_key(l, "mlp.shared_expert", "gate_proj", "A");
            const std::string k_gB = find_key(l, "mlp.shared_expert", "gate_proj", "B");
            const std::string k_uA = find_key(l, "mlp.shared_expert", "up_proj", "A");
            const std::string k_uB = find_key(l, "mlp.shared_expert", "up_proj", "B");
            const std::string k_dA = find_key(l, "mlp.shared_expert", "down_proj", "A");
            const std::string k_dB = find_key(l, "mlp.shared_expert", "down_proj", "B");
            if (!k_gA.empty() || !k_gB.empty() || !k_uA.empty() ||
                !k_uB.empty() || !k_dA.empty() || !k_dB.empty()) {
                if (k_gA.empty() || k_gB.empty() || k_uA.empty() ||
                    k_uB.empty() || k_dA.empty() || k_dB.empty()) {
                    throw std::runtime_error("LoRA: partial shared_expert layer " + std::to_string(l) +
                                             " (expected gate_proj/up_proj/down_proj)");
                }

                const int r_g = resolve_rank(k_gA, "gate_proj");
                const int r_u = resolve_rank(k_uA, "up_proj");
                const int r_d = resolve_rank(k_dA, "down_proj");
                if (r_g != r_u || r_g != r_d) {
                    throw std::runtime_error("LoRA: mismatched shared_expert projection ranks on layer " +
                                             std::to_string(l));
                }

                auto gA = read_tensor_f32(loader, k_gA, r_g, ModelConfig::HIDDEN_SIZE);
                auto uA = read_tensor_f32(loader, k_uA, r_g, ModelConfig::HIDDEN_SIZE);
                auto gB = read_tensor_f32(loader, k_gB, ModelConfig::SHARED_INTERMEDIATE, r_g);
                auto uB = read_tensor_f32(loader, k_uB, ModelConfig::SHARED_INTERMEDIATE, r_g);
                auto dA = read_tensor_f32(loader, k_dA, r_g, ModelConfig::SHARED_INTERMEDIATE);
                auto dB = read_tensor_f32(loader, k_dB, ModelConfig::HIDDEN_SIZE, r_g);

                consumed_lora_keys.insert({k_gA, k_gB, k_uA, k_uB, k_dA, k_dB});

                // Pack fused [2*r_g, 2048] Gate+Up LoRA-A matrix ([0..r)=gate_A, [r..2r)=up_A)
                std::vector<float> guA;
                guA.reserve(gA.size() + uA.size());
                guA.insert(guA.end(), gA.begin(), gA.end());
                guA.insert(guA.end(), uA.begin(), uA.end());

                const float eff_g = compute_eff_scale(resolve_alpha(k_gB, "gate_proj"), r_g);
                const float eff_u = compute_eff_scale(resolve_alpha(k_uB, "up_proj"), r_g);
                const float eff_d = compute_eff_scale(resolve_alpha(k_dB, "down_proj"), r_g);

                auto& slw = layers[l].moe.shared_lora;
                slw.rank   = r_g;
                slw.gu_A   = upload_f32_as_f16(arena, guA, 1.0f,  "lora.sh_gu_A",   stream);
                slw.gate_B = upload_f32_as_f16(arena, gB,  eff_g, "lora.sh_gate_B", stream);
                slw.up_B   = upload_f32_as_f16(arena, uB,  eff_u, "lora.sh_up_B",   stream);
                slw.down_A = upload_f32_as_f16(arena, dA,  1.0f,  "lora.sh_down_A", stream);
                slw.down_B = upload_f32_as_f16(arena, dB,  eff_d, "lora.sh_down_B", stream);
                ++loaded_shared_layers;
            }
        }
    }

    int skipped_unsupported = 0;
    for (const auto& entry : loader.tensors()) {
        const std::string& name = entry.first;
        if (consumed_lora_keys.find(name) != consumed_lora_keys.end()) continue;
        if (name.find("lora_A") != std::string::npos || name.find("lora_B") != std::string::npos) {
            ++skipped_unsupported;
        }
    }
    if (skipped_unsupported > 0) {
        std::fprintf(stderr,
                     "[LoRA] Warning: skipped %d unsupported LoRA tensors (only QSA self_attn q/k/v/o_proj and mlp.shared_expert gate/up/down_proj adapters are applied)\n",
                     skipped_unsupported);
    }

    if (loaded_qsa_layers == 0 && loaded_shared_layers == 0) {
        throw std::runtime_error("LoRA: no QSA or shared_expert adapter layers found in " + lora_dir);
    }
    lora_rank = rank;
    total_lora_bytes = arena.used() - start_off;
    std::fprintf(stderr,
                 "[LoRA] Loaded PEFT adapter from %s: qsa_layers=%d shared_layers=%d rank=%d alpha=%.1f eff_scale=%.3f (%.2f MiB VRAM)\n",
                 lora_dir.c_str(), loaded_qsa_layers, loaded_shared_layers, rank, alpha, eff_scale,
                 double(total_lora_bytes) / (1024.0 * 1024.0));
}

} // namespace hf
