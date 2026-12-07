#include "model_weights.cuh"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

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
    w.bits = static_cast<int>(tinfo.shape[2] / 16);

    uint16_t* d_trellis = arena.alloc_typed<uint16_t>(tinfo.nbytes / 2, tkey.c_str());
    loader.copy_to_gpu(tkey, d_trellis, tinfo.nbytes, stream);
    w.trellis = d_trellis;

    w.suh = load_f16(loader, arena, prefix + ".suh", 0.0f, stream);
    w.svh = load_f16(loader, arena, prefix + ".svh", 0.0f, stream);
    return w;
}

GatedResidualWeights load_gated_residual(const SafetensorsLoader& loader, StaticGpuArena& arena,
                                         const std::string& prefix, bool has_inject, cudaStream_t stream) {
    GatedResidualWeights gr{};
    gr.has_inject = has_inject;
    gr.hc_norm_plus1 = load_f16(loader, arena, prefix + ".hc_norm.weight", 1.0f, stream);
    gr.down = load_f16(loader, arena, prefix + ".input_mix_weight_down.weight", 0.0f, stream);
    gr.up   = load_f16(loader, arena, prefix + ".input_mix_weight_up.weight", 0.0f, stream);
    if (has_inject) {
        gr.inject = load_f16(loader, arena, prefix + ".block_inject_weight.weight", 0.0f, stream);
    }
    return gr;
}

void load_moe_block(const SafetensorsLoader& loader, StaticGpuArena& arena,
                    const std::string& prefix, MoEWeights& moe, cudaStream_t stream) {
    moe.router_gate = load_f16(loader, arena, prefix + ".gate.weight", 0.0f, stream);
    moe.shared_expert_gate = load_f16(loader, arena, prefix + ".shared_expert_gate.weight", 0.0f, stream);
    moe.shared_gate = load_exl3_linear(loader, arena, prefix + ".shared_expert.gate_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_up   = load_exl3_linear(loader, arena, prefix + ".shared_expert.up_proj",
                                       ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERMEDIATE, stream);
    moe.shared_down = load_exl3_linear(loader, arena, prefix + ".shared_expert.down_proj",
                                       ModelConfig::SHARED_INTERMEDIATE, ModelConfig::HIDDEN_SIZE, stream);

    constexpr int E = ModelConfig::NUM_EXPERTS;
    constexpr size_t TS = MoEWeights::EXPERT_TRELLIS_U16_STRIDE; // 262,144 u16 = 512 KiB
    constexpr size_t H  = ModelConfig::HIDDEN_SIZE;              // 2048
    constexpr size_t I  = ModelConfig::MOE_INTERMEDIATE;         // 512

    uint16_t* g_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.gate.trellis");
    half* g_su     = arena.alloc_typed<half>(E * H, "moe.gate.suh");
    half* g_sv     = arena.alloc_typed<half>(E * I, "moe.gate.svh");

    uint16_t* u_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.up.trellis");
    half* u_su     = arena.alloc_typed<half>(E * H, "moe.up.suh");
    half* u_sv     = arena.alloc_typed<half>(E * I, "moe.up.svh");

    uint16_t* d_tr = arena.alloc_typed<uint16_t>(E * TS, "moe.down.trellis");
    half* d_su     = arena.alloc_typed<half>(E * I, "moe.down.suh");
    half* d_sv     = arena.alloc_typed<half>(E * H, "moe.down.svh");

    // Batch-copy contiguous host buffer -> single GPU memcpy per tensor family (zero repacking, fast load!)
    std::vector<uint16_t> h_tr(E * TS);
    std::vector<half> h_h(E * H);
    std::vector<half> h_i(E * I);

    auto load_family = [&](const char* proj, uint16_t* d_t, half* d_s1, half* d_s2, size_t s1_dim, size_t s2_dim) {
        std::vector<half> hb1(E * s1_dim);
        std::vector<half> hb2(E * s2_dim);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e) + "." + proj;
            loader.copy_to_host(ep + ".trellis", h_tr.data() + static_cast<size_t>(e) * TS, TS * 2);
            loader.copy_to_host(ep + ".suh", hb1.data() + static_cast<size_t>(e) * s1_dim, s1_dim * 2);
            loader.copy_to_host(ep + ".svh", hb2.data() + static_cast<size_t>(e) * s2_dim, s2_dim * 2);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_t, h_tr.data(), E * TS * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s1, hb1.data(), E * s1_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_s2, hb2.data(), E * s2_dim * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    load_family("gate_proj", g_tr, g_su, g_sv, H, I);
    load_family("up_proj",   u_tr, u_su, u_sv, H, I);
    load_family("down_proj", d_tr, d_su, d_sv, I, H);

    moe.gate_trellis = g_tr; moe.gate_suh = g_su; moe.gate_svh = g_sv;
    moe.up_trellis   = u_tr; moe.up_suh   = u_su; moe.up_svh   = u_sv;
    moe.down_trellis = d_tr; moe.down_suh = d_su; moe.down_svh = d_sv;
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

void Qwen4ModelWeights::load(const std::string& model_dir,
                             StaticGpuArena& arena,
                             HostHugePageDma& host_dma,
                             bool load_mtp,
                             cudaStream_t stream) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsLoader loader;
    loader.open_directory(model_dir);

    const size_t start_off = arena.used();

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
    loader.load_ngram_shards_to_host(host_dma.ngram_table_ptr(), host_dma.ngram_table_bytes());

    // 2. GPU PLE weights (layers.1.ple)
    const std::string ple_pfx = "model.language_model.layers.1.ple";
    ple.key_proj      = load_f16(loader, arena, ple_pfx + ".key_proj.weight", 0.0f, stream);
    ple.value_proj    = load_f16(loader, arena, ple_pfx + ".value_proj.weight", 0.0f, stream);
    ple.norm_key_p1   = load_norm_f32(loader, arena, ple_pfx + ".norm_key.weight", 1.0f, stream);
    ple.norm_query_p1 = load_norm_f32(loader, arena, ple_pfx + ".norm_query.weight", 1.0f, stream);
    ple.norm_conv_p1  = load_norm_f32(loader, arena, ple_pfx + ".norm_conv.weight", 1.0f, stream);
    ple.conv1d        = load_f16(loader, arena, ple_pfx + ".conv1d.weight", 0.0f, stream);
    ple.head_bias     = load_f16(loader, arena, ng_pfx + "head_bias", 0.0f, stream);

    // 3. 40 Backbone Layers (30x GDN + 10x QSA + 40x MoE + 80x GatedResidual)
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        auto& lw = layers[l];
        lw.layer_idx = l;
        lw.is_qsa = ModelConfig::is_qsa_layer(l);
        const std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_gated_residual(loader, arena, lp + ".attn_hyper_connection", true, stream);
        lw.mlp_hc  = load_gated_residual(loader, arena, lp + ".mlp_hyper_connection", true, stream);

        if (lw.is_qsa) {
            load_qsa_block(loader, arena, lp + ".self_attn", lw.qsa, stream);
        } else {
            load_gdn_block(loader, arena, lp + ".linear_attn", lw.gdn, stream);
        }
        load_moe_block(loader, arena, lp + ".mlp", lw.moe, stream);
    }

    // 4. Final combine-less hyper_connection_mixer + 6-bpw lm_head
    final_mixer = load_gated_residual(loader, arena, "model.language_model.hyper_connection_mixer", false, stream);
    lm_head = load_exl3_linear(loader, arena, "lm_head", ModelConfig::HIDDEN_SIZE, ModelConfig::VOCAB_SIZE, stream);

    // 5. Optional Milestone 2 built-in MTP shard (432.2 MiB)
    mtp.loaded = false;
    if (load_mtp && loader.has_tensor("mtp.fc_hidden.trellis")) {
        mtp.pre_fc_norm_hidden_p1 = load_norm_f32(loader, arena, "mtp.pre_fc_norm_hidden.weight", 1.0f, stream);
        mtp.pre_fc_norm_embed_p1  = load_norm_f32(loader, arena, "mtp.pre_fc_norm_embedding.weight", 1.0f, stream);
        mtp.fc_hidden    = load_exl3_linear(loader, arena, "mtp.fc_hidden", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
        mtp.fc_embedding = load_exl3_linear(loader, arena, "mtp.fc_embedding", ModelConfig::HIDDEN_SIZE, ModelConfig::HIDDEN_SIZE, stream);
        mtp.layer0.layer_idx = 0;
        mtp.layer0.is_qsa = true;
        mtp.layer0.attn_hc = load_gated_residual(loader, arena, "mtp.layers.0.attn_hyper_connection", true, stream);
        mtp.layer0.mlp_hc  = load_gated_residual(loader, arena, "mtp.layers.0.mlp_hyper_connection", true, stream);
        load_qsa_block(loader, arena, "mtp.layers.0.self_attn", mtp.layer0.qsa, stream);
        load_moe_block(loader, arena, "mtp.layers.0.mlp", mtp.layer0.moe, stream);
        mtp.final_mixer = load_gated_residual(loader, arena, "mtp.hyper_connection_mixer", false, stream);
        mtp.loaded = true;
    }

    total_gpu_weight_bytes = arena.used() - start_off;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[Weights] Loaded Qwen4-35B-A3B (mtp=%s) into static GPU arena: %.2f MiB in %.2fs\n",
                 mtp.loaded ? "ON" : "OFF",
                 double(total_gpu_weight_bytes) / (1024.0 * 1024.0), secs);
}

} // namespace hf
