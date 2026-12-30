#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf {

// ============================================================================
// Issue #32: Attention-Matching KV Compaction for L2/L3 Prefix Spills
//
// Compacts cold historical 2,048-token QSA INT8 KV chunks (22.50 MiB raw) by
// 4x (~5.97 MiB) or 8x (~3.00 MiB) prior to L3 NVMe spill using:
//   1. QSA Selection-Frequency Cold-Span Detector: any 4-token block with
//      QSA top-512 hit count >= `min_hot_hits` is kept 1:1 exact (never merged).
//   2. Anti-Needle-Washout Dispersion Guard (coordinate-wise key spread +
//      min-cosine outlier test): protects unselected high-salience needle
//      blocks from mean-centroid washout even on cold spans.
//   3. Attention-Matching Centroid Merging `(k_bar, v_bar, beta)`: merges R
//      consecutive cold tokens (R=4 or R=8) into a norm-energy-preserving
//      representative `(k_bar, v_bar)` plus bounded log-mass bias `beta` so
//      the softmax partition denominator `sum exp(q.k/sqrt(d))` is preserved.
//   4. Bias-Aware QSA Rehydration: restores exact blocks 1:1 (`beta = 0`) and
//      compacted spans as `(k_bar, v_bar)` at slot `t0` with `+beta` while
//      masking duplicate slots `t0+1..t0+R-1` with `-10000.0` FP16 bias.
// ============================================================================

struct SpillCompactConfig {
    bool     enabled            = false;
    int      ratio              = 4;     // 4 (4:1, ~3.8x) or 8 (8:1, ~7.5x)
    uint32_t min_hot_hits       = 4;     // QSA decode top-512 hits >= min_hot_hits -> keep 1:1 exact
    float    needle_cos_thresh  = 0.65f; // min cos(k_t, k_mean) below this -> protect 1:1 exact (0 = disable guard)
    float    beta_alpha         = 1.0f;  // bounded log-mass slope
    float    beta_max           = 2.15f; // cap >= ln(8)=2.0794
    bool     protect_sink_chunk = true;  // chunk 0 (prefix_len <= 2048) always stays 1:1 exact

    bool active() const noexcept { return enabled && (ratio == 4 || ratio == 8); }
};

struct SpillCompactStats {
    size_t   raw_bytes          = 0;
    size_t   compact_bytes      = 0;
    int      ratio              = 0;
    int      total_groups       = 0;
    int      exact_hot_groups   = 0; // protected by QSA selection-frequency detector
    int      exact_guard_groups = 0; // protected by cosine/(kmin,kmax) anti-needle-washout guard
    int      compacted_groups   = 0;
    float    mean_cos           = 0.0f;
    float    mean_beta          = 0.0f;
    bool     fell_back_raw      = false;

    double compression_ratio() const noexcept {
        return (compact_bytes > 0) ? (static_cast<double>(raw_bytes) / static_cast<double>(compact_bytes)) : 1.0;
    }
};

struct CompactChunkHeader {
    static constexpr uint32_t MAGIC   = 0x434B464Eu; // "NFKC"
    static constexpr uint32_t VERSION = 1u;

    uint32_t magic;
    uint32_t version;
    uint32_t ratio;              // 4 or 8
    uint32_t num_groups;         // 512 (ratio=4) or 256 (ratio=8)
    uint32_t num_exact_groups;
    uint32_t num_compact_groups;
    uint32_t raw_bytes;
    uint32_t compact_bytes;
    uint64_t exact_group_bitmap[8]; // bit g == 1 => group g is 1:1 exact; 0 => R:1 compacted
    uint32_t mean_cos_x1000;
    uint32_t mean_beta_x1000;
};

static_assert(sizeof(CompactChunkHeader) == 104, "CompactChunkHeader layout must stay fixed");

// Returns true iff `payload` begins with a valid NFKC compacted KV chunk header.
bool is_compacted_kv_payload(const void* payload, size_t bytes) noexcept;

// Inspect header of a compacted payload without decompressing.
bool peek_compacted_kv_header(const void* payload, size_t bytes, CompactChunkHeader& out_hdr) noexcept;

// Compact a raw 22.50 MiB (23,592,960 B) 2,048-token INT8 QSA KV chunk into an `NFKC` payload.
// `blk_sel_hits_512` may be nullptr (all 512 blocks treated as 0 hits, still guarded by cosine/(kmin,kmax)).
// If compaction saves < 10% (e.g. heavily active hot chunk), sets `out_stats->fell_back_raw = true`
// and returns false so the caller stores the raw uncompacted chunk cleanly.
bool compact_int8_kv_chunk(
    const uint8_t* raw_chunk,
    size_t raw_bytes,
    const uint32_t* blk_sel_hits_512,
    const SpillCompactConfig& cfg,
    std::vector<uint8_t>& out_compact,
    SpillCompactStats* out_stats = nullptr
);

// Rehydrate an `NFKC` compacted payload back into a 22.50 MiB INT8 QSA KV chunk plus a
// `[10][2048][2]` FP16 raw-bit per-token attention logit bias array (`out_tok_bias_f16`,
// size `10 * 2048 * 2 = 40,960` uint16 elements = 80 KiB):
//   - exact 1:1 tokens get `0.0` (0x0000)
//   - compacted centroid slot `t0` gets `+beta` (FP16)
//   - masked duplicate slots `t0+1..t0+R-1` get `-10000.0` (FP16)
bool decompress_int8_kv_chunk(
    const uint8_t* compact_payload,
    size_t compact_bytes,
    uint8_t* out_raw_chunk,
    size_t out_raw_bytes,
    std::vector<uint16_t>* out_tok_bias_f16 = nullptr,
    CompactChunkHeader* out_hdr = nullptr
);

// Helper: FP16 raw bits <-> FP32 conversion (portable C++20, zero CUDA/HIP dependency).
uint16_t spill_f32_to_f16_bits(float f) noexcept;
float    spill_f16_bits_to_f32(uint16_t h) noexcept;

} // namespace hf
