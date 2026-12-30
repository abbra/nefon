#include "prefix_spill_compact.hpp"
#include "bounded_log_mass_bias.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace hf {

namespace {

constexpr int    kNumLayers   = 10;
constexpr int    kBlockTokens = 2048;
constexpr int    kBlockIdxBlk = 512;
constexpr int    kKvHeads     = 2;
constexpr int    kHeadDim     = 256;
constexpr int    kGroupsHead  = 8; // 8 groups of 32 dims
constexpr int    kGroupSize   = 32;
constexpr int    kIdxDim      = 128;

constexpr size_t kChunkKBytes   = static_cast<size_t>(kNumLayers) * kBlockTokens * kKvHeads * kHeadDim;
constexpr size_t kChunkScBytes  = static_cast<size_t>(kNumLayers) * kBlockTokens * kKvHeads * kGroupsHead * 2;
constexpr size_t kChunkIdxBytes = static_cast<size_t>(kNumLayers) * kBlockIdxBlk * kIdxDim * 2;
constexpr size_t kRawChunkBytes = 2 * kChunkKBytes + 2 * kChunkScBytes + kChunkIdxBytes; // 23,592,960 B

constexpr size_t kOffK   = 0;
constexpr size_t kOffV   = kChunkKBytes;
constexpr size_t kOffKs  = 2 * kChunkKBytes;
constexpr size_t kOffVs  = 2 * kChunkKBytes + kChunkScBytes;
constexpr size_t kOffIdx = 2 * kChunkKBytes + 2 * kChunkScBytes;

// Per-token raw (K_i8[256] + V_i8[256] + K_sc[8*2] + V_sc[8*2]) = 544 B per (layer, head)
constexpr size_t kTokenHeadBytes   = 256 + 256 + 16 + 16; // 544 B
constexpr size_t kCompactHeadBytes = kTokenHeadBytes + 2; // + FP16 beta = 546 B
constexpr size_t kIdxI8BlockBytes  = kIdxDim + 2;         // int8[128] + FP16 scale = 130 B

constexpr float  kMaskOutBiasF32   = -10000.0f;

inline void dequant_vec256(const int8_t* q, const uint16_t* sc_f16, float* out) noexcept {
    for (int g = 0; g < kGroupsHead; ++g) {
        const float sc = spill_f16_bits_to_f32(sc_f16[g]);
        const int base = g * kGroupSize;
        for (int i = 0; i < kGroupSize; ++i) {
            out[base + i] = static_cast<float>(q[base + i]) * sc;
        }
    }
}

inline void quant_vec256(const float* src, int8_t* q_out, uint16_t* sc_out_f16) noexcept {
    for (int g = 0; g < kGroupsHead; ++g) {
        const int base = g * kGroupSize;
        float amax = 0.0f;
        for (int i = 0; i < kGroupSize; ++i) {
            amax = std::max(amax, std::fabs(src[base + i]));
        }
        const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        sc_out_f16[g] = spill_f32_to_f16_bits(sc);
        const float sc_q = spill_f16_bits_to_f32(sc_out_f16[g]);
        const float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        for (int i = 0; i < kGroupSize; ++i) {
            const float v = std::clamp(src[base + i] * inv, -127.0f, 127.0f);
            q_out[base + i] = static_cast<int8_t>(std::lrintf(v));
        }
    }
}

inline void quant_idx128(const float* src, int8_t* q_out, uint16_t* sc_out_f16) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < kIdxDim; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
    *sc_out_f16 = spill_f32_to_f16_bits(sc);
    const float sc_q = spill_f16_bits_to_f32(*sc_out_f16);
    const float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    for (int i = 0; i < kIdxDim; ++i) {
        q_out[i] = static_cast<int8_t>(std::lrintf(std::clamp(src[i] * inv, -127.0f, 127.0f)));
    }
}

inline void dequant_idx128(const int8_t* q_in, uint16_t sc_f16, uint16_t* dst_f16) noexcept {
    const float sc = spill_f16_bits_to_f32(sc_f16);
    for (int i = 0; i < kIdxDim; ++i) {
        dst_f16[i] = spill_f32_to_f16_bits(static_cast<float>(q_in[i]) * sc);
    }
}

inline bool test_bit(const uint64_t bmp[8], int g) noexcept {
    return ((bmp[g >> 6] >> (g & 63)) & 1ULL) != 0ULL;
}

inline void set_bit(uint64_t bmp[8], int g) noexcept {
    bmp[g >> 6] |= (1ULL << (g & 63));
}

} // namespace

float spill_f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

uint16_t spill_f32_to_f16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite fp16 (+/- 65504)
    }
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
        const uint32_t round_bit = (mant & 0x1000u) ? 1u : 0u;
        uint32_t h_mant = (mant >> 13) + round_bit;
        if (h_mant >= 0x0400u) {
            if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        const uint32_t h_mant = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | h_mant);
    }
    return static_cast<uint16_t>(sign);
}

bool is_compacted_kv_payload(const void* payload, size_t bytes) noexcept {
    if (!payload || bytes < sizeof(CompactChunkHeader)) return false;
    CompactChunkHeader hdr{};
    std::memcpy(&hdr, payload, sizeof(hdr));
    return hdr.magic == CompactChunkHeader::MAGIC &&
           hdr.version == CompactChunkHeader::VERSION &&
           (hdr.ratio == 4u || hdr.ratio == 8u) &&
           hdr.compact_bytes == bytes;
}

bool peek_compacted_kv_header(const void* payload, size_t bytes, CompactChunkHeader& out_hdr) noexcept {
    if (!is_compacted_kv_payload(payload, bytes)) return false;
    std::memcpy(&out_hdr, payload, sizeof(out_hdr));
    return true;
}

bool compact_int8_kv_chunk(
    const uint8_t* raw_chunk,
    size_t raw_bytes,
    const uint32_t* blk_sel_hits_512,
    const SpillCompactConfig& cfg,
    std::vector<uint8_t>& out_compact,
    SpillCompactStats* out_stats
) {
    SpillCompactStats st{};
    st.raw_bytes = raw_bytes;
    st.ratio = cfg.ratio;
    if (!raw_chunk || raw_bytes != kRawChunkBytes || !cfg.active()) {
        st.fell_back_raw = true;
        st.compact_bytes = raw_bytes;
        if (out_stats) *out_stats = st;
        return false;
    }

    const int R = cfg.ratio;             // 4 or 8 tokens per group
    const int G_blks = R / 4;            // 1 or 2 QSA 4-token blocks per group
    const int num_groups = kBlockTokens / R; // 512 or 256
    st.total_groups = num_groups;

    const int8_t*   raw_k   = reinterpret_cast<const int8_t*>(raw_chunk + kOffK);
    const int8_t*   raw_v   = reinterpret_cast<const int8_t*>(raw_chunk + kOffV);
    const uint16_t* raw_ks  = reinterpret_cast<const uint16_t*>(raw_chunk + kOffKs);
    const uint16_t* raw_vs  = reinterpret_cast<const uint16_t*>(raw_chunk + kOffVs);
    const uint16_t* raw_idx = reinterpret_cast<const uint16_t*>(raw_chunk + kOffIdx);

    // 1. Classify every group: HOT (QSA selection-frequency) vs GUARD (anti-needle-washout) vs COLD (compact)
    uint64_t exact_bmp[8] = {};
    int exact_hot = 0;
    int exact_guard = 0;
    int compacted_cnt = 0;

    std::array<std::array<float, kHeadDim>, 8> k_buf{};
    std::array<float, kHeadDim> k_mean{};
    std::array<float, kHeadDim> k_min{};
    std::array<float, kHeadDim> k_max{};

    for (int g = 0; g < num_groups; ++g) {
        bool is_hot = false;
        if (blk_sel_hits_512 != nullptr && cfg.min_hot_hits > 0) {
            for (int sb = 0; sb < G_blks; ++sb) {
                if (blk_sel_hits_512[g * G_blks + sb] >= cfg.min_hot_hits) {
                    is_hot = true;
                    break;
                }
            }
        }
        if (is_hot) {
            set_bit(exact_bmp, g);
            ++exact_hot;
            continue;
        }

        // Anti-needle-washout guard: check key directional coherence + coordinate-wise (kmin, kmax)
        // dispersion on a fast 3-layer probe (layers 0, 4, 9 — early/mid/late QSA) so sharp
        // outlier/needle keys in cold spans are automatically protected 1:1!
        bool need_guard = false;
        if (cfg.needle_cos_thresh > 0.0f) {
            static constexpr int kProbeLayers[3] = {0, 4, 9};
            const int t0 = g * R;
            for (int pl = 0; pl < 3 && !need_guard; ++pl) {
                const int l = kProbeLayers[pl];
                for (int h = 0; h < kKvHeads && !need_guard; ++h) {
                    k_mean.fill(0.0f);
                    for (int d = 0; d < kHeadDim; ++d) {
                        k_min[d] = 1e30f;
                        k_max[d] = -1e30f;
                    }
                    double sum_n2 = 0.0;
                    for (int r = 0; r < R; ++r) {
                        const size_t base_t = (static_cast<size_t>(l) * kBlockTokens + (t0 + r)) * kKvHeads + h;
                        dequant_vec256(raw_k + base_t * kHeadDim, raw_ks + base_t * kGroupsHead, k_buf[r].data());
                        double n2 = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            const float kv = k_buf[r][d];
                            k_mean[d] += kv;
                            k_min[d] = std::min(k_min[d], kv);
                            k_max[d] = std::max(k_max[d], kv);
                            n2 += static_cast<double>(kv) * static_cast<double>(kv);
                        }
                        sum_n2 += n2;
                    }
                    const float inv_r = 1.0f / static_cast<float>(R);
                    double mn2 = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        k_mean[d] *= inv_r;
                        mn2 += static_cast<double>(k_mean[d]) * static_cast<double>(k_mean[d]);
                    }
                    const double mean_norm = std::sqrt(mn2);
                    const double rms_elem = std::sqrt(sum_n2 / (static_cast<double>(R) * kHeadDim));
                    if (mean_norm < 1e-6 || rms_elem < 1e-6) continue;

                    // Min cosine alignment to group centroid
                    float min_cos = 1.0f;
                    for (int r = 0; r < R; ++r) {
                        double dot = 0.0, rn2 = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            dot += static_cast<double>(k_buf[r][d]) * static_cast<double>(k_mean[d]);
                            rn2 += static_cast<double>(k_buf[r][d]) * static_cast<double>(k_buf[r][d]);
                        }
                        const float c = static_cast<float>(dot / (std::sqrt(rn2) * mean_norm + 1e-12));
                        min_cos = std::min(min_cos, c);
                    }

                    // Coordinate-wise (kmin, kmax) envelope jump check (catches sparse high-spike needle dims)
                    float max_span = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        max_span = std::max(max_span, k_max[d] - k_min[d]);
                    }
                    if (min_cos < cfg.needle_cos_thresh || max_span > static_cast<float>(rms_elem) * 14.0f) {
                        need_guard = true;
                    }
                }
            }
        }
        if (need_guard) {
            set_bit(exact_bmp, g);
            ++exact_guard;
        } else {
            ++compacted_cnt;
        }
    }

    const int num_exact = exact_hot + exact_guard;
    const size_t comp_kv_bytes  = static_cast<size_t>(kNumLayers) * compacted_cnt * kKvHeads * kCompactHeadBytes;
    const size_t exact_kv_bytes = static_cast<size_t>(kNumLayers) * num_exact * R * kKvHeads * kTokenHeadBytes;
    const size_t idx_blocks_stored = static_cast<size_t>(num_exact) * G_blks + static_cast<size_t>(compacted_cnt);
    const size_t idx_bytes = static_cast<size_t>(kNumLayers) * idx_blocks_stored * kIdxI8BlockBytes;
    const size_t total_compact_bytes = sizeof(CompactChunkHeader) + comp_kv_bytes + exact_kv_bytes + idx_bytes;

    st.exact_hot_groups   = exact_hot;
    st.exact_guard_groups = exact_guard;
    st.compacted_groups   = compacted_cnt;
    st.compact_bytes      = total_compact_bytes;

    // If too many blocks were hot/guarded (< 10% savings), keep raw chunk cleanly.
    if (compacted_cnt == 0 || total_compact_bytes >= (raw_bytes * 9ULL) / 10ULL) {
        st.fell_back_raw = true;
        st.compact_bytes = raw_bytes;
        if (out_stats) *out_stats = st;
        return false;
    }

    out_compact.resize(total_compact_bytes);
    uint8_t* dst = out_compact.data() + sizeof(CompactChunkHeader);

    // 2. Write Attention-Matching compacted groups: (k_bar, v_bar, beta)
    std::array<std::array<float, kHeadDim>, 8> v_buf{};
    std::array<float, kHeadDim> k_bar{};
    std::array<float, kHeadDim> v_bar{};
    double cos_accum = 0.0;
    double beta_accum = 0.0;
    size_t merge_count = 0;

    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (test_bit(exact_bmp, g)) continue;
            const int t0 = g * R;
            for (int h = 0; h < kKvHeads; ++h) {
                std::array<float, 8> norms{};
                double norm_sum = 0.0;
                double norm_sq_sum = 0.0;
                for (int r = 0; r < R; ++r) {
                    const size_t bt = (static_cast<size_t>(l) * kBlockTokens + (t0 + r)) * kKvHeads + h;
                    dequant_vec256(raw_k + bt * kHeadDim, raw_ks + bt * kGroupsHead, k_buf[r].data());
                    dequant_vec256(raw_v + bt * kHeadDim, raw_vs + bt * kGroupsHead, v_buf[r].data());
                    double n2 = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        n2 += static_cast<double>(k_buf[r][d]) * static_cast<double>(k_buf[r][d]);
                    }
                    norms[r] = static_cast<float>(std::sqrt(n2));
                    norm_sum += norms[r];
                    norm_sq_sum += n2;
                }

                k_bar.fill(0.0f);
                v_bar.fill(0.0f);
                for (int r = 0; r < R; ++r) {
                    const float w = (norm_sum > 1e-8)
                        ? static_cast<float>(norms[r] / norm_sum)
                        : (1.0f / static_cast<float>(R));
                    for (int d = 0; d < kHeadDim; ++d) {
                        k_bar[d] += w * k_buf[r][d];
                        v_bar[d] += w * v_buf[r][d];
                    }
                }

                // Energy-preserving rescale: ||k_bar||_2 = RMS(||k_r||_2) so centroid never shrinks
                double kb_n2 = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    kb_n2 += static_cast<double>(k_bar[d]) * static_cast<double>(k_bar[d]);
                }
                const double kb_norm = std::sqrt(kb_n2);
                const double rms_norm = std::sqrt(norm_sq_sum / static_cast<double>(R));
                if (kb_norm > 1e-8 && rms_norm > 1e-8) {
                    const float rescale = static_cast<float>(rms_norm / kb_norm);
                    for (int d = 0; d < kHeadDim; ++d) k_bar[d] *= rescale;
                }

                // Mean cosine alignment to k_bar -> Attention-Matching effective mass & bounded beta
                double mean_cos = 0.0;
                for (int r = 0; r < R; ++r) {
                    double dot = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        dot += static_cast<double>(k_buf[r][d]) * static_cast<double>(k_bar[d]);
                    }
                    const double c = dot / (static_cast<double>(norms[r]) * rms_norm + 1e-12);
                    mean_cos += std::clamp(c, 0.0, 1.0);
                }
                mean_cos /= static_cast<double>(R);
                const float eff_mass = std::max(1.0f, static_cast<float>(R) * static_cast<float>(std::clamp(mean_cos, 0.25, 1.0)));
                const float beta = compute_bounded_log_mass_bias(eff_mass, cfg.beta_alpha, cfg.beta_max);

                cos_accum += mean_cos;
                beta_accum += beta;
                ++merge_count;

                int8_t*   dk = reinterpret_cast<int8_t*>(dst);
                int8_t*   dv = reinterpret_cast<int8_t*>(dst + 256);
                uint16_t* dks = reinterpret_cast<uint16_t*>(dst + 512);
                uint16_t* dvs = reinterpret_cast<uint16_t*>(dst + 528);
                uint16_t* db  = reinterpret_cast<uint16_t*>(dst + 544);
                quant_vec256(k_bar.data(), dk, dks);
                quant_vec256(v_bar.data(), dv, dvs);
                *db = spill_f32_to_f16_bits(beta);
                dst += kCompactHeadBytes;
            }
        }
    }

    // 3. Write protected 1:1 exact groups (bit-exact lossless copy!)
    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (!test_bit(exact_bmp, g)) continue;
            const int t0 = g * R;
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < kKvHeads; ++h) {
                    const size_t bt = (static_cast<size_t>(l) * kBlockTokens + (t0 + r)) * kKvHeads + h;
                    std::memcpy(dst,       raw_k  + bt * kHeadDim,    256);
                    std::memcpy(dst + 256, raw_v  + bt * kHeadDim,    256);
                    std::memcpy(dst + 512, raw_ks + bt * kGroupsHead, 16);
                    std::memcpy(dst + 528, raw_vs + bt * kGroupsHead, 16);
                    dst += kTokenHeadBytes;
                }
            }
        }
    }

    // 4. Write compact INT8 QSA indexer keys (exact groups keep 1:1 blocks; cold R=8 pairs merge 2:1)
    std::array<float, kIdxDim> idx_acc{};
    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (test_bit(exact_bmp, g)) {
                for (int sb = 0; sb < G_blks; ++sb) {
                    const int b = g * G_blks + sb;
                    const uint16_t* src_i = raw_idx + (static_cast<size_t>(l) * kBlockIdxBlk + b) * kIdxDim;
                    for (int d = 0; d < kIdxDim; ++d) idx_acc[d] = spill_f16_bits_to_f32(src_i[d]);
                    quant_idx128(idx_acc.data(), reinterpret_cast<int8_t*>(dst),
                                 reinterpret_cast<uint16_t*>(dst + kIdxDim));
                    dst += kIdxI8BlockBytes;
                }
            } else {
                idx_acc.fill(0.0f);
                for (int sb = 0; sb < G_blks; ++sb) {
                    const int b = g * G_blks + sb;
                    const uint16_t* src_i = raw_idx + (static_cast<size_t>(l) * kBlockIdxBlk + b) * kIdxDim;
                    for (int d = 0; d < kIdxDim; ++d) idx_acc[d] += spill_f16_bits_to_f32(src_i[d]);
                }
                if (G_blks > 1) {
                    const float inv = 1.0f / static_cast<float>(G_blks);
                    for (int d = 0; d < kIdxDim; ++d) idx_acc[d] *= inv;
                }
                quant_idx128(idx_acc.data(), reinterpret_cast<int8_t*>(dst),
                             reinterpret_cast<uint16_t*>(dst + kIdxDim));
                dst += kIdxI8BlockBytes;
            }
        }
    }

    const float mean_cos_f  = (merge_count > 0) ? static_cast<float>(cos_accum / merge_count) : 1.0f;
    const float mean_beta_f = (merge_count > 0) ? static_cast<float>(beta_accum / merge_count) : 0.0f;
    st.mean_cos  = mean_cos_f;
    st.mean_beta = mean_beta_f;

    CompactChunkHeader hdr{};
    hdr.magic = CompactChunkHeader::MAGIC;
    hdr.version = CompactChunkHeader::VERSION;
    hdr.ratio = static_cast<uint32_t>(R);
    hdr.num_groups = static_cast<uint32_t>(num_groups);
    hdr.num_exact_groups = static_cast<uint32_t>(num_exact);
    hdr.num_compact_groups = static_cast<uint32_t>(compacted_cnt);
    hdr.raw_bytes = static_cast<uint32_t>(raw_bytes);
    hdr.compact_bytes = static_cast<uint32_t>(total_compact_bytes);
    std::memcpy(hdr.exact_group_bitmap, exact_bmp, sizeof(exact_bmp));
    hdr.mean_cos_x1000 = static_cast<uint32_t>(std::lround(mean_cos_f * 1000.0f));
    hdr.mean_beta_x1000 = static_cast<uint32_t>(std::lround(mean_beta_f * 1000.0f));
    std::memcpy(out_compact.data(), &hdr, sizeof(hdr));

    if (out_stats) *out_stats = st;
    return true;
}

bool decompress_int8_kv_chunk(
    const uint8_t* compact_payload,
    size_t compact_bytes,
    uint8_t* out_raw_chunk,
    size_t out_raw_bytes,
    std::vector<uint16_t>* out_tok_bias_f16,
    CompactChunkHeader* out_hdr
) {
    CompactChunkHeader hdr{};
    if (!peek_compacted_kv_header(compact_payload, compact_bytes, hdr)) return false;
    if (!out_raw_chunk || out_raw_bytes != kRawChunkBytes || hdr.raw_bytes != kRawChunkBytes) return false;

    const int R = static_cast<int>(hdr.ratio);
    const int G_blks = R / 4;
    const int num_groups = static_cast<int>(hdr.num_groups);
    if (num_groups != kBlockTokens / R) return false;

    const size_t exp_comp_kv  = static_cast<size_t>(kNumLayers) * hdr.num_compact_groups * kKvHeads * kCompactHeadBytes;
    const size_t exp_exact_kv = static_cast<size_t>(kNumLayers) * hdr.num_exact_groups * R * kKvHeads * kTokenHeadBytes;
    const size_t exp_idx_blks = static_cast<size_t>(hdr.num_exact_groups) * G_blks + static_cast<size_t>(hdr.num_compact_groups);
    const size_t exp_total = sizeof(CompactChunkHeader) + exp_comp_kv + exp_exact_kv +
                             static_cast<size_t>(kNumLayers) * exp_idx_blks * kIdxI8BlockBytes;
    if (exp_total != compact_bytes) return false;

    std::memset(out_raw_chunk, 0, out_raw_bytes);
    int8_t*   dst_k   = reinterpret_cast<int8_t*>(out_raw_chunk + kOffK);
    int8_t*   dst_v   = reinterpret_cast<int8_t*>(out_raw_chunk + kOffV);
    uint16_t* dst_ks  = reinterpret_cast<uint16_t*>(out_raw_chunk + kOffKs);
    uint16_t* dst_vs  = reinterpret_cast<uint16_t*>(out_raw_chunk + kOffVs);
    uint16_t* dst_idx = reinterpret_cast<uint16_t*>(out_raw_chunk + kOffIdx);

    const uint16_t mask_bias_bits = spill_f32_to_f16_bits(kMaskOutBiasF32);
    if (out_tok_bias_f16 != nullptr) {
        out_tok_bias_f16->assign(static_cast<size_t>(kNumLayers) * kBlockTokens * kKvHeads, 0u);
    }

    const uint8_t* src = compact_payload + sizeof(CompactChunkHeader);

    // 1. Rehydrate compacted groups: put (k_bar, v_bar) into slot t0 with +beta, mask slots t0+1..t0+R-1!
    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (test_bit(hdr.exact_group_bitmap, g)) continue;
            const int t0 = g * R;
            for (int h = 0; h < kKvHeads; ++h) {
                const size_t bt0 = (static_cast<size_t>(l) * kBlockTokens + t0) * kKvHeads + h;
                std::memcpy(dst_k  + bt0 * kHeadDim,    src,       256);
                std::memcpy(dst_v  + bt0 * kHeadDim,    src + 256, 256);
                std::memcpy(dst_ks + bt0 * kGroupsHead, src + 512, 16);
                std::memcpy(dst_vs + bt0 * kGroupsHead, src + 528, 16);
                uint16_t beta_bits = 0;
                std::memcpy(&beta_bits, src + 544, 2);
                if (out_tok_bias_f16 != nullptr) {
                    (*out_tok_bias_f16)[bt0] = beta_bits;
                    for (int r = 1; r < R; ++r) {
                        const size_t btr = (static_cast<size_t>(l) * kBlockTokens + (t0 + r)) * kKvHeads + h;
                        (*out_tok_bias_f16)[btr] = mask_bias_bits;
                    }
                }
                src += kCompactHeadBytes;
            }
        }
    }

    // 2. Restore protected 1:1 exact groups bit-for-bit (bias stays 0.0)
    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (!test_bit(hdr.exact_group_bitmap, g)) continue;
            const int t0 = g * R;
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < kKvHeads; ++h) {
                    const size_t bt = (static_cast<size_t>(l) * kBlockTokens + (t0 + r)) * kKvHeads + h;
                    std::memcpy(dst_k  + bt * kHeadDim,    src,       256);
                    std::memcpy(dst_v  + bt * kHeadDim,    src + 256, 256);
                    std::memcpy(dst_ks + bt * kGroupsHead, src + 512, 16);
                    std::memcpy(dst_vs + bt * kGroupsHead, src + 528, 16);
                    src += kTokenHeadBytes;
                }
            }
        }
    }

    // 3. Reconstruct FP16 QSA indexer pool
    for (int l = 0; l < kNumLayers; ++l) {
        for (int g = 0; g < num_groups; ++g) {
            if (test_bit(hdr.exact_group_bitmap, g)) {
                for (int sb = 0; sb < G_blks; ++sb) {
                    const int b = g * G_blks + sb;
                    uint16_t sc = 0;
                    std::memcpy(&sc, src + kIdxDim, 2);
                    dequant_idx128(reinterpret_cast<const int8_t*>(src), sc,
                                   dst_idx + (static_cast<size_t>(l) * kBlockIdxBlk + b) * kIdxDim);
                    src += kIdxI8BlockBytes;
                }
            } else {
                uint16_t sc = 0;
                std::memcpy(&sc, src + kIdxDim, 2);
                const int b0 = g * G_blks;
                uint16_t* dst0 = dst_idx + (static_cast<size_t>(l) * kBlockIdxBlk + b0) * kIdxDim;
                dequant_idx128(reinterpret_cast<const int8_t*>(src), sc, dst0);
                for (int sb = 1; sb < G_blks; ++sb) {
                    std::memcpy(dst_idx + (static_cast<size_t>(l) * kBlockIdxBlk + (b0 + sb)) * kIdxDim,
                                dst0, kIdxDim * sizeof(uint16_t));
                }
                src += kIdxI8BlockBytes;
            }
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return true;
}

} // namespace hf
