#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace hf {

// Exact architectural constants verified against Qwen4-35B-A3B (exl3-ablit) config.json
struct ModelConfig {
    static constexpr int NUM_LAYERS            = 40;
    static constexpr int HIDDEN_SIZE           = 2048;
    static constexpr int HC_MULT               = 4;
    static constexpr int HC_FLAT_DIM           = HC_MULT * HIDDEN_SIZE; // 8192
    static constexpr int HC_RANK               = 256;
    static constexpr int VOCAB_SIZE            = 248320;
    static constexpr int MAX_POSITION_EMB      = 1048576;

    // MoE
    static constexpr int NUM_EXPERTS           = 256;
    static constexpr int TOP_K                 = 8;
    static constexpr int MOE_INTERMEDIATE      = 512;
    static constexpr int SHARED_INTERMEDIATE   = 512;

    // GatedDeltaNet (30 layers: l % 4 != 3)
    static constexpr int NUM_GDN_LAYERS        = 30;
    static constexpr int GDN_NUM_K_HEADS       = 16;
    static constexpr int GDN_NUM_V_HEADS       = 32;
    static constexpr int GDN_V_PER_K           = GDN_NUM_V_HEADS / GDN_NUM_K_HEADS; // 2
    static constexpr int GDN_K_HEAD_DIM        = 128;
    static constexpr int GDN_V_HEAD_DIM        = 128;
    static constexpr int GDN_K_DIM             = GDN_NUM_K_HEADS * GDN_K_HEAD_DIM;  // 2048
    static constexpr int GDN_V_DIM             = GDN_NUM_V_HEADS * GDN_V_HEAD_DIM;  // 4096
    static constexpr int GDN_QKV_DIM           = 2 * GDN_K_DIM + GDN_V_DIM;         // 8192
    static constexpr int GDN_CONV_K            = 4;
    static constexpr int GDN_CONV_STATE_LEN    = GDN_CONV_K - 1;                    // 3

    // QSA Full Sparse Attention (10 layers: l % 4 == 3)
    static constexpr int NUM_QSA_LAYERS        = 10;
    static constexpr int QSA_NUM_Q_HEADS       = 16;
    static constexpr int QSA_NUM_KV_HEADS      = 2;
    static constexpr int QSA_Q_PER_KV          = QSA_NUM_Q_HEADS / QSA_NUM_KV_HEADS; // 8
    static constexpr int QSA_HEAD_DIM          = 256;
    static constexpr int QSA_Q_OUT_DIM         = QSA_NUM_Q_HEADS * QSA_HEAD_DIM * 2; // 8192 (Q + gate)
    static constexpr int QSA_KV_OUT_DIM        = QSA_NUM_KV_HEADS * QSA_HEAD_DIM;    // 512
    static constexpr int QSA_O_IN_DIM          = QSA_NUM_Q_HEADS * QSA_HEAD_DIM;     // 4096
    static constexpr int QSA_ROPE_DIM          = 64; // partial_rotary_factor = 0.25 * 256
    static constexpr float QSA_ROPE_THETA      = 10000000.0f;

    // QSA Block Indexer
    static constexpr int QSA_IDX_Q_HEADS       = 4;
    static constexpr int QSA_IDX_K_HEADS       = 1;
    static constexpr int QSA_IDX_HEAD_DIM      = 128;
    static constexpr int QSA_IDX_OUT_DIM       = (QSA_IDX_Q_HEADS + QSA_IDX_K_HEADS) * QSA_IDX_HEAD_DIM; // 640
    static constexpr int QSA_IDX_COMPRESS      = 4;
    static constexpr int QSA_IDX_BUDGET        = 2048;
    static constexpr int QSA_IDX_TOPK_BLOCKS   = QSA_IDX_BUDGET / QSA_IDX_COMPRESS; // 512
    static constexpr int QSA_SPARSE_THRESHOLD  = QSA_IDX_COMPRESS * QSA_IDX_TOPK_BLOCKS + (QSA_IDX_COMPRESS - 1); // 2051

    // PLE / EXL3-4bpw N-Gram Embedding (runs before 0-indexed layer 1)
    static constexpr int PLE_LAYER_IDX         = 1;
    static constexpr int PLE_EMBED_DIM         = 2048;
    static constexpr int PLE_NGRAM_SIZE        = 3;
    static constexpr int PLE_HEADS_PER_NGRAM   = 8;
    static constexpr int PLE_NUM_HEADS         = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM; // 16
    static constexpr int PLE_HEAD_DIM          = PLE_EMBED_DIM / PLE_NUM_HEADS;              // 128
    static constexpr int PLE_CONV_K            = 4;
    static constexpr int PLE_CONV_DILATION     = PLE_NGRAM_SIZE;                             // 3
    static constexpr int PLE_CONV_STATE_LEN    = (PLE_CONV_K - 1) * PLE_CONV_DILATION;       // 9
    static constexpr int64_t PLE_EOS_TOKEN_ID  = 248044;
    static constexpr int PLE_NGRAM_SHARDS      = 128;
    static constexpr int64_t PLE_SHARD_ROWS    = 1250028;
    static constexpr int64_t PLE_TOTAL_ROWS    = PLE_NGRAM_SHARDS * PLE_SHARD_ROWS;          // 160,003,584
    static constexpr int PLE_ROW_WORDS         = 33; // 1 scale word + 32 trellis words (4 bpw * 128 / 16)
    static constexpr int PLE_ROW_BYTES         = PLE_ROW_WORDS * 2;                          // 66 B

    static constexpr float RMS_NORM_EPS        = 1e-6f;
    static constexpr int KV_PAGE_SIZE          = 256;
    static constexpr int KV_QUANT_GROUP        = 32;

    static constexpr bool is_qsa_layer(int layer_idx) {
        return (layer_idx % 4) == 3;
    }

    static constexpr int qsa_layer_ordinal(int layer_idx) {
        return layer_idx / 4; // valid when is_qsa_layer(layer_idx)
    }

    static constexpr int gdn_layer_ordinal(int layer_idx) {
        return layer_idx - (layer_idx / 4); // valid when !is_qsa_layer(layer_idx)
    }
};

struct EngineRuntimeConfig {
    int device_id = 0;
    size_t vram_arena_mib = 24256;       // Static GPU arena target (leaves ~320 MiB driver headroom on 3090)
    bool load_mtp = false;               // Milestone 2 temporary 432 MiB built-in MTP shard
    bool load_dfly2 = false;             // Milestone 3 130 MiB DFly2 Cross-QSA drafter
    std::string dfly2_path;              // Path to quantized .hfd file
    int dfly2_draft_k = 5;               // Speculative draft length (1..5)
    bool dfly2_draft_k_explicit = false; // True when set explicitly via --draft-k
    // In-place session resume and guest requests. Off by default: on a long PHOTON
    // conversation the agent test's last turn lost its passkeys with it on (--session-resume).
    bool session_resume = false;
    bool load_photon = false;            // Milestone 4 Post-L2 PHOTON adapter (~80 MiB <= 248 MiB)
    std::string photon_path;             // Path to .hfp adapter file
    bool photon_mode_b = false;          // false = Mode A Skip-KV (high recall); true = Mode B RecGen (8x KV)
    bool alloc_prefix_ring = true;       // HugePage DRAM Prefix Imprint Ring
    size_t prefix_ring_gib = 24;         // Configurable PrefixRing size in GiB
    bool alloc_tier2_cold_kv = false;    // 20 GiB HugePage Tier-2 Cold QSA KV spillover
    int vram_kv_cap_override = 0;        // Optional artificial VRAM KV cap (tokens) for Tier-2 spillover testing
    bool strict_hugepages = false;       // Prefer MAP_HUGETLB (2MB HugePages); auto-fallback to THP if unreserved
    int max_prefill_chunk = 1024;
    int photon_threshold = 8192;         // Exact 1x if N <= 4096, PHOTON if N >= 8192
    // Tokens at the start of a PHOTON prompt kept exact (system prompt, tool schemas).
    // 512 is what the engine always used: cold prefill costs nothing extra. Raise it to
    // 2048-10240 when cold turns must see a large <tools> block exactly; a cache-hit
    // turn does not depend on it.
    int photon_front_exact = 512;
};

} // namespace hf
