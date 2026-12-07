#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>
#include <vector>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#include "sampler_248k.cuh"

namespace hf {

// ============================================================================
// DFly2 Cross-QSA Drafter Binary Format (`.hfd`, <= 131 MiB VRAM, Zero KV Cache!)
//   - 3 Cross-QSA layers reading Target QSA KV [L15, L27, L39] (qsa_ord = 3, 6, 9) directly!
//   - Group-32 symmetric INT4 for input fusion + 3 layers (61.9 MiB)
//   - Group-32 symmetric INT8 for FlashHead-32K output projection (68.0 MiB)
//   - Total VRAM footprint: ~130.5 MiB (<= 148 MiB budget), 5-step draft <= 0.95 ms!
// ============================================================================
struct DFly2Header {
    char     magic[4];       // "HFD2"
    uint32_t version;        // 1 = Q8 FlashHead, 2 = Q4 FlashHead
    uint32_t hidden_size;    // 2048
    uint32_t num_layers;     // 3
    uint32_t q_heads;        // 16
    uint32_t kv_heads;       // 2
    uint32_t head_dim;       // 256
    uint32_t ffn_dim;        // 3072
    uint32_t sub_vocab;      // 32768 or 49152 (<= 65536, multiple of 1024)
    uint32_t quant_group;    // 32
    int32_t  qsa_src_ord[4]; // {3, 6, 9, -1} -> target layers L15, L27, L39
};

struct Q4Linear {
    const uint8_t* qweight = nullptr; // [out_features, in_features / 2] biased-8 nibbles (lo=even, hi=odd)
    const half*    scales  = nullptr; // [out_features, in_features / 32] FP16 scales
    int in_features = 0;
    int out_features = 0;
};

struct Q8Linear {
    const int8_t* qweight = nullptr;  // [out_features, in_features] symmetric INT8
    const half*   scales  = nullptr;  // [out_features, in_features / 32] FP16 scales
    int in_features = 0;
    int out_features = 0;
};

struct DFly2LayerWeights {
    int qsa_src_ord = 3; // 3 (L15), 6 (L27), or 9 (L39)
    const float* attn_norm = nullptr; // [2048] FP32
    const float* q_norm    = nullptr; // [256]  FP32 (already +1.0 folded!)
    const float* ffn_norm  = nullptr; // [2048] FP32
    Q4Linear q_proj;                  // 2048 -> 4096 (16 heads x 256)
    Q4Linear o_proj;                  // 4096 -> 2048
    Q4Linear gate_proj;               // 2048 -> 3072
    Q4Linear up_proj;                 // 2048 -> 3072
    Q4Linear down_proj;               // 3072 -> 2048
};

struct DFly2Weights {
    bool loaded = false;
    DFly2Header hdr{};
    const float* pre_fc_norm_h = nullptr; // [2048] FP32
    const float* pre_fc_norm_e = nullptr; // [2048] FP32
    Q4Linear fc_hidden;                   // 2048 -> 2048
    Q4Linear fc_embed;                    // 2048 -> 2048
    DFly2LayerWeights layers[3];
    const float* final_norm = nullptr;    // [2048] FP32
    bool     flash_head_is_q4 = false;
    Q8Linear flash_head;                  // 2048 -> sub_vocab (INT8 group-32, version 1)
    Q4Linear flash_head_q4;               // 2048 -> sub_vocab (INT4 group-32, version 2)
    const int32_t* sub_to_full = nullptr; // [sub_vocab] GPU mapping sub_id -> full 248,320 token ID
    std::vector<int32_t> h_sub_to_full;   // host copy for fast lookup
    size_t total_vram_bytes = 0;

    void load(const std::string& hfd_path, StaticGpuArena& arena, cudaStream_t stream);
};

// GPU-side launch packet enabling 100% static CUDA Graph capture of all K DFly2 draft steps!
struct alignas(64) DFly2RuntimePacket {
    int64_t  pending_token;
    uint64_t seed;
    uint64_t step_counter;
    int32_t  target_past_len;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  _pad[4];
};

// ============================================================================
// DFly2 Cross-QSA Drafter Execution & Unified Static CUDA Graph Runner
// ============================================================================
// Run K autoregressive DFly2 draft steps purely on GPU (NO host sync between steps! 100% CUDA Graph capturable!):
//   - Reads runtime params from `d_pkt` on GPU so the entire ~45-kernel 5-step draft chain
//     captures into ONE static cudaGraphExec_t (<= 0.95 ms total!).
struct Tier2ColdKvPool;

void launch_dfly2_draft_k_gpu(
    const DFly2Weights& dfly,
    const half* d_h_target_f16,          // [2048] collapsed L39 hidden state
    const __nv_bfloat16* d_embed_mapped, // GPU-mapped pointer to 2MB HugePage embed_tokens [248320, 2048]
    const QsaPagedKvCache& target_kv,
    const DFly2RuntimePacket* d_pkt,     // GPU runtime packet (pending_token, target_past_len, T, seed, ctr)
    int K,                               // 1..5 draft tokens
    int64_t* d_out_draft_tokens,         // [K] full-248K token IDs
    float* d_out_draft_probs_sub,        // [K, 32768] FP32 (written when d_pkt->temperature > 1e-5f, else untouched)
    void* d_scratch,                     // >= 8 MiB
    cudaStream_t stream,
    const Tier2ColdKvPool* tier2 = nullptr
);

} // namespace hf
