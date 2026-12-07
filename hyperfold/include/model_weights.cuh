#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "safetensors_loader.hpp"

namespace hf {

struct Exl3Linear {
    const uint16_t* trellis = nullptr; // [K/16, N/16, 16 * bits] uint16 (mul1 codebook, cb=2)
    const half* suh = nullptr;         // [K] fp16 input Hadamard sign/scale
    const half* svh = nullptr;         // [N] fp16 output Hadamard sign/scale
    int in_features = 0;
    int out_features = 0;
    int bits = 4;                      // 4 (routed MoE / MTP) or 6 (GDN / QSA / shared / lm_head)
};

struct GatedResidualWeights {
    const half* hc_norm_plus1 = nullptr; // [4 * 2048] fp16 pre-added (raw + 1.0)
    const half* down = nullptr;          // [256, 8192] fp16
    const half* up = nullptr;            // [8192, 256] fp16
    const half* inject = nullptr;        // [4, 8192] fp16 (nullptr for final hyper_connection_mixer)
    bool has_inject = true;
};

struct PLEWeights {
    const half* key_proj = nullptr;       // [8192, 2048] fp16
    const half* value_proj = nullptr;     // [2048, 2048] fp16
    const float* norm_key_p1 = nullptr;   // [8192] fp32 pre-added (raw + 1.0)
    const float* norm_query_p1 = nullptr; // [8192] fp32 pre-added (raw + 1.0)
    const float* norm_conv_p1 = nullptr;  // [8192] fp32 pre-added (raw + 1.0)
    const half* conv1d = nullptr;         // [8192, 4] fp16
    const half* head_bias = nullptr;      // [16, 128] fp16 (from ngram_embedding.safetensors)
};

struct GDNWeights {
    Exl3Linear in_proj_qkv;              // 2048 -> 8192 (6 bpw)
    Exl3Linear in_proj_z;                // 2048 -> 4096 (6 bpw)
    Exl3Linear out_proj;                 // 4096 -> 2048 (6 bpw)
    const half* in_proj_a = nullptr;     // [32, 2048] fp16
    const half* in_proj_b = nullptr;     // [32, 2048] fp16
    const float* a_log = nullptr;        // [32] fp32 (promoted from bf16 at load)
    const float* dt_bias = nullptr;      // [32] fp32 (promoted from bf16 at load)
    const half* conv1d = nullptr;        // [8192, 4] fp16 (converted from bf16 at load)
    const float* norm = nullptr;         // [128] fp32 (GatedRMSNorm weight, NO +1 bias!)
};

struct QSAWeights {
    Exl3Linear q_proj;                   // 2048 -> 8192 (6 bpw, interleaved Q + gate)
    Exl3Linear k_proj;                   // 2048 -> 512  (6 bpw)
    Exl3Linear v_proj;                   // 2048 -> 512  (6 bpw)
    Exl3Linear o_proj;                   // 4096 -> 2048 (6 bpw)
    Exl3Linear index_qk_proj;            // 2048 -> 640  (6 bpw)
    const float* q_norm_p1 = nullptr;    // [256] fp32 pre-added (+1.0)
    const float* k_norm_p1 = nullptr;    // [256] fp32 pre-added (+1.0)
    const float* idx_q_norm_p1 = nullptr;// [128] fp32 pre-added (+1.0)
    const float* idx_k_norm_p1 = nullptr;// [128] fp32 pre-added (+1.0)
};

struct MoEWeights {
    const half* router_gate = nullptr;        // [256, 2048] fp16
    const half* shared_expert_gate = nullptr; // [1, 2048] fp16
    Exl3Linear shared_gate;                   // 2048 -> 512 (6 bpw)
    Exl3Linear shared_up;                     // 2048 -> 512 (6 bpw)
    Exl3Linear shared_down;                   // 512 -> 2048 (6 bpw)

    // Routed experts packed contiguously [256, ...] with zero bit-stream repacking!
    // Stride per expert (in elements):
    //   gate/up trellis: 128 * 32 * 64 = 262,144 uint16 (512 KiB)
    //   down trellis:    32 * 128 * 64 = 262,144 uint16 (512 KiB)
    //   gate/up suh: 2048 half, svh: 512 half
    //   down suh: 512 half, svh: 2048 half
    const uint16_t* gate_trellis = nullptr;   // [256, 128, 32, 64]
    const half* gate_suh = nullptr;           // [256, 2048]
    const half* gate_svh = nullptr;           // [256, 512]
    const uint16_t* up_trellis = nullptr;     // [256, 128, 32, 64]
    const half* up_suh = nullptr;             // [256, 2048]
    const half* up_svh = nullptr;             // [256, 512]
    const uint16_t* down_trellis = nullptr;   // [256, 32, 128, 64]
    const half* down_suh = nullptr;           // [256, 512]
    const half* down_svh = nullptr;           // [256, 2048]

    static constexpr size_t EXPERT_TRELLIS_U16_STRIDE = 128ULL * 32ULL * 64ULL; // 262,144 u16
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_qsa = false;
    GatedResidualWeights attn_hc;
    GatedResidualWeights mlp_hc;
    GDNWeights gdn;
    QSAWeights qsa;
    MoEWeights moe;
};

struct MTPWeights {
    bool loaded = false;
    const float* pre_fc_norm_hidden_p1 = nullptr; // [8192] fp32 (+1.0)
    const float* pre_fc_norm_embed_p1 = nullptr;  // [2048] fp32 (+1.0)
    Exl3Linear fc_hidden;                         // 2048 -> 2048 (4 bpw)
    Exl3Linear fc_embedding;                      // 2048 -> 2048 (4 bpw)
    LayerWeights layer0;                          // QSA + MoE (4 bpw)
    GatedResidualWeights final_mixer;
};

struct Qwen4ModelWeights {
    PLEWeights ple;
    LayerWeights layers[ModelConfig::NUM_LAYERS];
    GatedResidualWeights final_mixer;
    Exl3Linear lm_head; // 2048 -> 248320 (6 bpw)
    MTPWeights mtp;
    size_t total_gpu_weight_bytes = 0;

    // Load entire text-only backbone into `arena` + Engram/Embed into `host_dma` (zero repacking).
    void load(const std::string& model_dir,
              StaticGpuArena& arena,
              HostHugePageDma& host_dma,
              bool load_mtp = false,
              cudaStream_t stream = nullptr);
};

} // namespace hf
