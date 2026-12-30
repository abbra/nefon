#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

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

// Issue #37: Runtime `config.json`-driven architecture descriptor for EXL3 checkpoints.
// Defaults match Qwen4-35B-A3B and dynamically parse layer counts, GDN/QSA schedule
// (`layer_types` or `full_attention_interval`), expert counts, and intermediate dims
// from `<model_dir>/config.json` without recompilation.
struct ModelArchConfig {
    int num_layers                  = ModelConfig::NUM_LAYERS;
    int hidden_size                 = ModelConfig::HIDDEN_SIZE;
    int hc_mult                     = ModelConfig::HC_MULT;
    int hc_rank                     = ModelConfig::HC_RANK;
    int vocab_size                  = ModelConfig::VOCAB_SIZE;
    int max_position_embeddings     = ModelConfig::MAX_POSITION_EMB;

    int num_experts                 = ModelConfig::NUM_EXPERTS;
    int top_k                       = ModelConfig::TOP_K;
    int moe_intermediate_size       = ModelConfig::MOE_INTERMEDIATE;
    int shared_intermediate_size    = ModelConfig::SHARED_INTERMEDIATE;

    int qsa_num_q_heads             = ModelConfig::QSA_NUM_Q_HEADS;
    int qsa_num_kv_heads            = ModelConfig::QSA_NUM_KV_HEADS;
    int qsa_head_dim                = ModelConfig::QSA_HEAD_DIM;
    int qsa_rope_dim                = ModelConfig::QSA_ROPE_DIM;
    float qsa_rope_theta            = ModelConfig::QSA_ROPE_THETA;
    int qsa_idx_q_heads             = ModelConfig::QSA_IDX_Q_HEADS;
    int qsa_idx_head_dim            = ModelConfig::QSA_IDX_HEAD_DIM;
    int qsa_idx_compress            = ModelConfig::QSA_IDX_COMPRESS;
    int qsa_idx_budget              = ModelConfig::QSA_IDX_BUDGET;

    int gdn_num_k_heads             = ModelConfig::GDN_NUM_K_HEADS;
    int gdn_num_v_heads             = ModelConfig::GDN_NUM_V_HEADS;
    int gdn_k_head_dim              = ModelConfig::GDN_K_HEAD_DIM;
    int gdn_v_head_dim              = ModelConfig::GDN_V_HEAD_DIM;
    int gdn_conv_k                  = ModelConfig::GDN_CONV_K;

    float rms_norm_eps              = ModelConfig::RMS_NORM_EPS;
    int ple_layer_idx               = ModelConfig::PLE_LAYER_IDX;
    std::vector<uint8_t> layer_is_qsa; // [num_layers]: 1=full_attention(QSA), 0=linear_attention(GDN)
    bool loaded_from_config_json    = false;

    bool is_qsa_layer(int l) const noexcept {
        if (l >= 0 && l < static_cast<int>(layer_is_qsa.size())) return layer_is_qsa[static_cast<size_t>(l)] != 0;
        return ModelConfig::is_qsa_layer(l);
    }
    int num_qsa_layers() const noexcept {
        if (layer_is_qsa.empty()) return ModelConfig::NUM_QSA_LAYERS;
        int n = 0;
        for (uint8_t f : layer_is_qsa) if (f) ++n;
        return n;
    }
    int num_gdn_layers() const noexcept {
        return num_layers - num_qsa_layers();
    }
    int qsa_layer_ordinal(int l) const noexcept {
        if (layer_is_qsa.empty()) return ModelConfig::qsa_layer_ordinal(l);
        int ord = 0;
        for (int i = 0; i < l && i < static_cast<int>(layer_is_qsa.size()); ++i) if (layer_is_qsa[i]) ++ord;
        return ord;
    }
    int gdn_layer_ordinal(int l) const noexcept {
        if (layer_is_qsa.empty()) return ModelConfig::gdn_layer_ordinal(l);
        int ord = 0;
        for (int i = 0; i < l && i < static_cast<int>(layer_is_qsa.size()); ++i) if (!layer_is_qsa[i]) ++ord;
        return ord;
    }

    static ModelArchConfig load_from_json_file(const std::string& json_path);
    static ModelArchConfig load_from_model_dir(const std::string& model_dir);
    void validate_exl3_runtime() const;
};

struct EngineRuntimeConfig {
    int device_id = 0;
    size_t vram_arena_mib = 24256;       // Static GPU arena target (leaves ~448 MiB driver headroom on 3090)
    bool load_mtp = false;               // Milestone 2 432 MiB EXL3 MTP drafter (bundled or --mtp-model sidecar)
    std::string mtp_model_path;          // Optional standalone EXL3 MTP sidecar .safetensors file or dir (--mtp-model)
    bool load_dfly2 = false;             // Milestone 3 130 MiB DFly2 Cross-QSA drafter
    bool ngram_draft = true;             // prompt-lookup (n-gram) speculative drafting; off = bit-reproducible greedy
    std::string dfly2_path;              // Path to quantized .hfd file
    bool load_dflash2 = false;           // RadixArk Qwen4-35B-A3B DFlash-2 Block-8 drafter
    std::string dflash2_path;            // Path to DFlash-2 model dir / safetensors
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
    std::string prefix_ring_file;        // Optional sparse SSD-backed mmap file for PrefixRing (0 GiB locked RAM)
    bool mmap_ngram = false;             // Read-only mmap of 128 PLE ngram shards directly from SSD (~9.8 GiB RAM saved)
    int prefix_kv_pct = 67;              // % of PrefixRing bytes allocated to KV chunks (67 = 2/3 default, 85 recommended for 200K+ multi-user)
    std::string prefix_spill_dir;        // Optional L3 NVMe cold spillover directory (empty = disabled)
    size_t prefix_spill_gib = 64;        // L3 NVMe disk budget in GiB when prefix_spill_dir is set
    bool alloc_tier2_cold_kv = false;    // HugePage Tier-2 Cold QSA KV spillover
    int tier2_max_tokens = 0;            // Optional exact Tier-2 cold token capacity (0 => default 20 GiB = ~1.86M tok)
    int t2_cache_blks = -1;              // Optional CLOCK-1 cache blocks/layer (-1 => env/default 8192)
    bool t2_idx_int8 = false;            // Opt-in INT8 + FP16-scale VRAM Tier-2 idx_pool (0.317 KiB/tok; enabled by --min-vram or --t2-idx-int8)
    bool t2_idx_explicit = false;        // True when --t2-idx-int8 or --t2-idx-fp16 was explicitly specified
    bool min_vram = false;               // Opt-in minimal-VRAM 500K mode (auto-sizes GPU static arena + Tier-2 DRAM + INT8 idx)
    bool vram_arena_explicit = false;    // True when --vram-arena-mib was explicitly specified
    int vram_kv_cap_override = 0;        // Optional artificial VRAM KV cap (tokens) for Tier-2 spillover testing
    bool strict_hugepages = false;       // Prefer MAP_HUGETLB (2MB HugePages); auto-fallback to THP if unreserved
    int max_prefill_chunk = 1024;
    int photon_threshold = 8192;         // Exact 1x if N <= 4096, PHOTON if N >= 8192
    // Tokens at the start of a PHOTON prompt kept exact (system prompt, tool schemas).
    // 512 is what the engine always used: cold prefill costs nothing extra. Raise it to
    // 2048-10240 when cold turns must see a large <tools> block exactly; a cache-hit
    // turn does not depend on it.
    int photon_front_exact = 512;
    // Causal Exact-Tail Window (Issue #24): trailing tokens forced to 1:1 exact resolution
    // matching the QSA local/selection window (0 = engine default 2304 w/ PrefixRing or 1024;
    // set e.g. 2048-4096 via --photon-tail-exact).
    int photon_tail_exact = 0;
    // Entropy-Gated PHOTON dynamic 1:1 / 4:1 / 8:1 compression (Issue #24; opt-out via
    // --no-photon-entropy-gate or NEFON_PHOTON_ENTROPY_GATE=0).
    bool photon_entropy_gate = true;
    float photon_entropy_tau_mid = 1.22f;
    float photon_entropy_tau_high = 1.36f;
    float photon_entropy_max_exact_frac = 0.25f;
    // Decode-time LazyPHOTON refresh budget (-1 = engine default: 1 burst x 4 tiles on CUDA;
    // 0 = disable decode-time bursts for max decode throughput after prefill/probe refresh).
    int photon_lazy_bursts = -1;
    int photon_lazy_tiles  = -1;
    // KV cache quantization mode ("int8" default, "kvarn-k4v2", or "kvarn-k4v4")
    std::string kv_cache_mode = "int8";
    // Continuous batching concurrent request slots (0 = auto: 4 on discrete GPU >= 20 GiB INT8 KV, else 1; 1 = off; 2..8 = explicit)
    int max_batch_slots = 0;
    // Host RAM budget (GiB) for Tier-1 MoE offloading / background page-cache warming (qwen4exp; 0 = auto)
    size_t moe_ram_gib = 0;
    // Task 8: In-Graph Zero-Copy MoE Cache for oversized models
    bool moe_cache_fit = false;
    size_t moe_cache_mib = 0;
    int kv_min_tokens = 16384;
    int moe_fill_ctas = 4;
    // Issue #37: Cold-expert CPU EXL3 offload for 16 GB GPUs:
    //   0 = all experts in VRAM (default on >=20 GiB GPUs; auto-fits when --vram-arena-mib < 18200)
    //   1..255 = keep top-N hottest routed experts/layer in VRAM, offload (256-N) to DDR5 CPU SIMD pool
    int vram_experts = 0;
    bool vram_experts_explicit = false;
    std::string hot_experts_path;        // Optional per-layer router histogram file (--hot-experts)
    // Issue #32: Opt-in Attention-Matching KV compaction for L2->L3 prefix spills (default OFF = 0 overhead).
    bool  prefix_spill_compact = false;
    int   prefix_spill_compact_ratio = 4;        // 4 (4:1, ~3.8x) or 8 (8:1, ~7.5x)
    int   prefix_spill_compact_min_hits = 4;     // QSA decode top-512 hits >= N stays 1:1 exact
    float prefix_spill_compact_cos = 0.65f;      // Anti-needle-washout min-cosine guard (0 = off)
    // Optional PEFT QSA LoRA adapter directory (adapter_config.json + adapter_model.safetensors)
    std::string lora_dir;
    float lora_scale = 1.0f;
};

} // namespace hf
