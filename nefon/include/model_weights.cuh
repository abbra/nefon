#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "cpu_exl3_moe.hpp"
#include "host_hugepage_dma.cuh"
#include "mtp_nanospec.cuh"
#include "safetensors_loader.hpp"

namespace hf {

enum class Exl3Codebook : uint8_t {
    MCG  = 1, // ExLlamaV3 cb=1 (0xCBAC1FED)
    MUL1 = 2, // ExLlamaV3 cb=2 (0x83DCD12D)
};

// Map bits_x2 = trellis.shape[2] / 8 (2..16 -> 1.0..8.0 bpw) to internal K_ENC template ID
// (integer 1..8; half-bit 15=1.5, 25=2.5, 35=3.5, 45=4.5, 55=5.5, 65=6.5, 75=7.5).
inline constexpr int exl3_bits_from_x2(int bits_x2) {
    return ((bits_x2 & 1) == 0) ? (bits_x2 >> 1) : (bits_x2 * 5);
}

inline constexpr int exl3_x2_from_bits(int bits) {
    return (bits == 15 || bits == 25 || bits == 35 || bits == 45 ||
            bits == 55 || bits == 65 || bits == 75)
        ? (bits / 5)
        : (bits * 2);
}

inline constexpr bool exl3_valid_bits_x2(int bits_x2) {
    return bits_x2 >= 2 && bits_x2 <= 16;
}

struct Exl3Linear {
    const uint16_t* trellis = nullptr; // [K/16, N/16, 8 * bits_x2] uint16
    const half* suh = nullptr;         // [K] fp16 input Hadamard sign/scale
    const half* svh = nullptr;         // [N] fp16 output Hadamard sign/scale
    int in_features = 0;
    int out_features = 0;
    int bits = 4;                      // K_ENC: 1..8 (integer) or 15,25,35,45,55,65,75 (half-bit)
    int bits_x2 = 8;                   // 2 * bpw in [2..16] (e.g. 5=2.5, 7=3.5, 9=4.5, 11=5.5)
    Exl3Codebook codebook = Exl3Codebook::MUL1;
    bool is_mcg() const { return codebook == Exl3Codebook::MCG; }
};

struct GatedResidualWeights {
    const half* hc_norm_plus1 = nullptr; // [4 * 2048] fp16 pre-added (raw + 1.0)
    const half* down = nullptr;          // [256, 8192] fp16 (nullable when INT8 quantized)
    const half* up = nullptr;            // [8192, 256] fp16 (nullable when INT8 quantized)
    const int8_t* down_i8 = nullptr;     // [256, 8192] symmetric per-row INT8
    const float* down_scale = nullptr;   // [256] fp32 per-row scale (amax / 127)
    const int8_t* up_i8 = nullptr;       // [8192, 256] symmetric per-row INT8
    const float* up_scale = nullptr;     // [8192] fp32 per-row scale (amax / 127)
    const uint8_t* down_q4 = nullptr;    // [256, 4096] packed group-32 symmetric Q4 (HF_HC_Q4=1)
    const half* down_q4_scale = nullptr; // [256, 256] fp16 group-32 scales (amax / 7)
    const uint8_t* up_q4 = nullptr;      // [8192, 128] packed group-32 symmetric Q4 (HF_HC_Q4=1)
    const half* up_q4_scale = nullptr;   // [8192, 8] fp16 group-32 scales (amax / 7)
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

struct QsaLoraWeights {
    int rank = 0;                     // 0 = disabled
    // Fused QKV LoRA-A: [3 * rank, 2048] fp16 (rows [0..r)=Q, [r..2r)=K, [2r..3r)=V)
    const half* qkv_A = nullptr;
    // Pre-scaled by (lora_alpha / rank) * user_scale at load time:
    const half* q_B = nullptr;        // [8192, rank] fp16
    const half* k_B = nullptr;        // [512,  rank] fp16
    const half* v_B = nullptr;        // [512,  rank] fp16
    // o_proj LoRA-A in raw space AND pre-rotated by WHT128(o_A / o_proj.suh) for prerotated decode path
    const half* o_A = nullptr;        // [rank, 4096] fp16
    const half* o_A_prerot = nullptr; // [rank, 4096] fp16
    const half* o_B = nullptr;        // [2048, rank] fp16 (pre-scaled)
    bool active() const { return rank > 0 && qkv_A != nullptr; }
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
    QsaLoraWeights lora;
};

struct SharedExpLoraWeights {
    int rank = 0;                     // 0 = disabled
    // Fused Gate+Up LoRA-A: [2 * rank, 2048] fp16 (rows [0..r)=gate_A, [r..2r)=up_A)
    const half* gu_A = nullptr;
    // Pre-scaled by (lora_alpha / rank) * user_scale (or rsLoRA) at load time:
    const half* gate_B = nullptr;     // [512, rank] fp16
    const half* up_B = nullptr;       // [512, rank] fp16
    // down_proj LoRA-A (unscaled) and pre-scaled LoRA-B:
    const half* down_A = nullptr;     // [rank, 512] fp16
    const half* down_B = nullptr;     // [2048, rank] fp16
    bool active() const {
        return rank > 0 && gu_A != nullptr && gate_B != nullptr &&
               up_B != nullptr && down_A != nullptr && down_B != nullptr;
    }
};

struct MoEWeights {
    const half* router_gate = nullptr;        // [256, 2048] fp16
    const half* shared_expert_gate = nullptr; // [1, 2048] fp16
    Exl3Linear shared_gate;                   // 2048 -> 512 (6 bpw)
    Exl3Linear shared_up;                     // 2048 -> 512 (6 bpw)
    Exl3Linear shared_down;                   // 512 -> 2048 (6 bpw)
    SharedExpLoraWeights shared_lora;

    // Routed experts packed contiguously [256, ...] with zero bit-stream repacking!
    // Stride per expert is *_trellis_stride below (262,144 u16 = 512 KiB at 4 bpw; scales with bits):
    //   gate/up trellis: (2048/16) * (512/16) * 16 * bits = 65,536 * bits uint16
    //   down trellis:    (512/16) * (2048/16) * 16 * bits = 65,536 * bits uint16
    //   gate/up suh: 2048 half, svh: 512 half
    //   down suh: 512 half, svh: 2048 half
    const uint16_t* gate_trellis = nullptr;   // [256, 128, 32, 16 * gate_bits]
    const half* gate_suh = nullptr;           // [256, 2048]
    const half* gate_svh = nullptr;           // [256, 512]
    const uint16_t* up_trellis = nullptr;     // [256, 128, 32, 16 * up_bits]
    const half* up_suh = nullptr;             // [256, 2048]
    const half* up_svh = nullptr;             // [256, 512]
    const uint16_t* down_trellis = nullptr;   // [256, 32, 128, 16 * down_bits]
    const half* down_suh = nullptr;           // [256, 512]
    const half* down_svh = nullptr;           // [256, 2048]

    static constexpr size_t EXPERT_TRELLIS_U16_STRIDE = 128ULL * 32ULL * 64ULL; // 262,144 u16

    // Per-projection routed-expert bit widths (K_ENC), packed trellis strides (u16), and codebooks.
    // Stride = (K/16) * (N/16) * 8 * bits_x2 = 32,768 * bits_x2.
    int gate_bits = 4;
    int up_bits = 4;
    int down_bits = 4;
    int gate_bits_x2 = 8;
    int up_bits_x2 = 8;
    int down_bits_x2 = 8;
    Exl3Codebook gate_codebook = Exl3Codebook::MUL1;
    Exl3Codebook up_codebook   = Exl3Codebook::MUL1;
    Exl3Codebook down_codebook = Exl3Codebook::MUL1;
    size_t gate_trellis_stride = EXPERT_TRELLIS_U16_STRIDE;
    size_t up_trellis_stride   = EXPERT_TRELLIS_U16_STRIDE;
    size_t down_trellis_stride = EXPERT_TRELLIS_U16_STRIDE;

    // Issue #37: Cold-expert CPU offload metadata (nullptr / 256 => 0-overhead full-VRAM path)
    int num_vram_experts = ModelConfig::NUM_EXPERTS;
    const int32_t* d_expert_to_vram = nullptr;       // [256] GPU map: 0..N-1 if hot, -1 if cold
    const CpuExl3LayerBlock* cpu_offload = nullptr;  // Host-resident cold experts (non-null iff offloaded)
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
    ModelArchConfig arch;
    PLEWeights ple;
    LayerWeights layers[ModelConfig::NUM_LAYERS];
    GatedResidualWeights final_mixer;
    Exl3Linear lm_head; // 2048 -> 248320 (6 bpw)
    MTPWeights mtp;
    MtpNanoSpecHead mtp_nanospec; // Optional NanoSpec sub-vocab INT8 MTP LM-head (NEFON_MTP_NANOSPEC=1)
    std::vector<std::unique_ptr<CpuExl3LayerBlock>> cpu_offload_layers;
    size_t total_gpu_weight_bytes = 0;
    size_t total_host_offload_bytes = 0;
    size_t total_lora_bytes = 0;
    int lora_rank = 0;
    int vram_experts_per_layer = ModelConfig::NUM_EXPERTS;

    bool has_cpu_offload() const noexcept { return total_host_offload_bytes > 0; }

    // Load entire text-only backbone into `arena` + Engram/Embed into `host_dma` (zero repacking).
    // If `moe_host_store` is non-null, routed MoE trellis weights are loaded directly into
    // `moe_host_store` (zero-copy mapped host slab) while suh/svh scales stay resident in `arena`.
    void load(const std::string& model_dir,
              StaticGpuArena& arena,
              HostHugePageDma& host_dma,
              bool load_mtp = false,
              cudaStream_t stream = nullptr,
              const std::string& mtp_model_path = "",
              int vram_experts = 0,
              const std::string& hot_experts_path = "",
              class MappedHostExpertStore* moe_host_store = nullptr);

    // Load optional PEFT LoRA adapter (QSA + Shared-Expert; adapter_config.json + adapter_model.safetensors) into `arena`.
    void load_peft_lora(const std::string& lora_dir,
                        float user_scale,
                        StaticGpuArena& arena,
                        cudaStream_t stream = nullptr);
};

} // namespace hf
