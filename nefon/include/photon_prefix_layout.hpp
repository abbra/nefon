#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {

// Pure arithmetic and CPU scheduling of a Post-L2 PHOTON prefill (Mode A, PrefixRing on)
// that decides what stays exact, what compresses at 4:1 vs 8:1, and what the ring captures.
// Extracted from HyperFoldEngine::prefill_photon_post_l2_range so every invariant can be
// unit tested on the CPU (tests/test_photon_prefix_layout.cpp). No state, no CUDA.

constexpr int PHOTON_FRONT_ANCHOR_MIN    = 512;   // tokens: BOS + attention sinks
constexpr int PHOTON_FRONT_ANCHOR_ALIGN  = 16;
constexpr int PHOTON_FRONT_ANCHOR_MARGIN = 2048;  // exact tokens that must follow the anchor
constexpr int PHOTON_TAIL_PROBE          = 256;   // trailing probe tokens, never captured

// Runtime opt-out switch for Issue #24 dynamic 1:1 / 4:1 / 8:1 entropy-gated PHOTON.
// Default ON when cfg.photon_entropy_gate is true; set NEFON_PHOTON_ENTROPY_GATE=0 to force
// legacy static 8:1 compression.
inline bool photon_entropy_gate_env_enabled() {
    const char* s = std::getenv("NEFON_PHOTON_ENTROPY_GATE");
    if (!s || !*s) return true;
    return std::atoi(s) != 0;
}

// End of the Exact Front Anchor: [0 .. target) runs at exact 1x on every layer.
// `requested` is cfg.photon_front_exact. Returns 0 when the prompt has no room for one.
inline int photon_front_anchor_target(int requested, int total_tokens) {
    const int want = std::max(PHOTON_FRONT_ANCHOR_MIN,
                              (requested / PHOTON_FRONT_ANCHOR_ALIGN) * PHOTON_FRONT_ANCHOR_ALIGN);
    if (total_tokens - want >= PHOTON_FRONT_ANCHOR_MARGIN) return want;
    // Too short for the requested anchor: keep the minimum sink anchor instead of
    // dropping it. A prompt routed through PHOTON is always long enough for this, and
    // without it the BOS + attention-sink tokens are compressed like any other text.
    if (total_tokens - PHOTON_FRONT_ANCHOR_MIN >= PHOTON_FRONT_ANCHOR_MARGIN) return PHOTON_FRONT_ANCHOR_MIN;
    return 0;
}

struct PhotonSplit {
    int align_unit = 8;    // granularity of the compressed prefix (48 = gap-free refresh tiles)
    int min_tail   = 1024; // trailing tokens that always run at exact 1x
    int n_pre      = 0;    // compressed prefix, multiple of align_unit; 0 = exact fallback
    int n_tail     = 0;
};

// Split `m` new tokens that start at absolute position `eff_start` (after the front
// anchor) into the compressed middle prefix and the causal exact tail.
// `requested_tail_exact` honors `--photon-tail-exact <tokens>` (e.g. 2048-4096) while
// preserving the PrefixRing 2,304-token invariant when PrefixRing is enabled in Mode A.
inline PhotonSplit photon_split_prefix(
    int m,
    int eff_start,
    bool mode_b,
    bool prefix_ring_enabled,
    int requested_tail_exact = 0
) {
    PhotonSplit s;
    s.align_unit = (!mode_b && eff_start >= 16) ? 48 : 8;
    const int base_tail = (prefix_ring_enabled && !mode_b) ? 2304 : 1024;
    if (requested_tail_exact > 0 && !mode_b) {
        s.min_tail = std::max(base_tail, requested_tail_exact);
    } else {
        s.min_tail = base_tail;
    }
    if (m <= s.min_tail) return s; // exact fallback
    s.n_pre  = s.align_unit * ((m - s.min_tail) / s.align_unit);
    s.n_tail = m - s.n_pre;
    return s;
}

// Last `block_tokens`-aligned ring boundary inside the exact tail [tail_start, tail_end),
// or 0 when none falls there. `total_tokens` bounds it to the prompt.
inline int photon_tail_leaf_boundary(int tail_start, int tail_end, int total_tokens, int block_tokens) {
    const int last_b = (tail_end / block_tokens) * block_tokens;
    if (last_b >= tail_start && last_b < total_tokens) return last_b;
    return 0;
}

// ============================================================================
// Issue #24: Dynamic 1:1 / 4:1 / 8:1 Structural Pre-Classifier & Mixed Schedule
// ============================================================================
enum class PhotonGroupRatio : uint8_t {
    EXACT_1X  = 1,
    MEDIUM_4X = 4,
    COARSE_8X = 8,
};

struct PhotonMixedStep {
    int32_t tok_start  = 0;    // window-relative offset [0 .. win-1]
    int32_t abs_start  = 0;    // true logical pos_id [kv_win_start .. kv_win_start + win - 1]
    int32_t causal_end = 0;    // abs_start + span - 1 (last logical token covered by step)
    float   rope_pos   = 0.0f; // abs_start + 0.5f * (span - 1) -> exact logical RoPE center
    uint8_t span       = 8;    // 1, 4, or 8
};

struct PhotonMixedSchedule {
    int win_tokens = 0;                    // multiple of 8
    int num_steps  = 0;                    // M_sched <= max_steps
    int n_exact_groups  = 0;               // 8-token groups at 1:1 (8 steps each)
    int n_medium_groups = 0;               // 8-token groups at 4:1 (2 steps each)
    int n_coarse_groups = 0;               // 8-token groups at 8:1 (1 step each)
    std::vector<PhotonMixedStep> steps;    // [num_steps]
    std::vector<int32_t> tok_to_step;      // [win_tokens] -> step index in [0..num_steps-1]
    std::vector<uint8_t> exact_blk_flags;  // [win_tokens / 4] -> 1 iff all 4 tokens ran at 1:1
};

// Fast O(N) CPU Structural Pre-Classifier (text-aware):
// Scans decoded token pieces across [0 .. total_tokens) in a single linear pass and outputs
// a per-8-token-group compression floor ratio (`1`, `4`, or `8`) for every group `g` covering
// `[8*g .. 8*g + 7]`:
//   - 1 (1:1 exact): JSON tool schemas (<tools>, "inputSchema", "parameters", ...),
//                    fenced code blocks (``` ... ```), stack traces / line-numbered diffs
//   - 4 (4:1 med):   technical prose, inline code / identifiers, or recent half of prompt
//   - 8 (8:1 coarse): older conversational history and repetitive verbose logs
template <typename IntT, typename DecodeOneFn>
inline std::vector<uint8_t> photon_classify_structural_from_tokens(
    const IntT* prompt_ids,
    int total_tokens,
    DecodeOneFn&& decode_one,
    int scan_start = 0,
    int scan_end = -1
) {
    const int n_groups = total_tokens / 8;
    std::vector<uint8_t> ratios(static_cast<size_t>(std::max(0, n_groups)),
                                static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X));
    if (!prompt_ids || n_groups <= 0) return ratios;

    const int lo_tok = std::clamp(scan_start & ~7, 0, n_groups * 8);
    const int hi_tok = (scan_end < 0) ? (n_groups * 8) : std::clamp((scan_end + 7) & ~7, lo_tok, n_groups * 8);
    if (hi_tok <= lo_tok) return ratios;

    bool in_code_fence = false;
    bool in_tool_block = false;
    int  trace_carry_groups = 0;

    std::string grp_buf;
    grp_buf.reserve(128);

    for (int g = lo_tok / 8; g < hi_tok / 8; ++g) {
        grp_buf.clear();
        for (int r = 0; r < 8; ++r) {
            grp_buf += decode_one(prompt_ids[g * 8 + r]);
        }

        // Fast O(1) repetition detector against the preceding 64 tokens (verbose/repetitive logs -> 8:1)
        int rep_hits = 0;
        if (g >= 2) {
            const int win_lo = std::max(lo_tok, g * 8 - 64);
            const int win_hi = g * 8;
            for (int r = 0; r < 8; ++r) {
                const IntT tid = prompt_ids[g * 8 + r];
                for (int k = win_lo; k < win_hi; ++k) {
                    if (prompt_ids[k] == tid) { ++rep_hits; break; }
                }
            }
        }
        const bool is_repetitive_span = (rep_hits >= 5);

        // Toggle fenced code block state on each ``` occurrence
        bool group_has_fence = false;
        size_t pos = 0;
        while ((pos = grp_buf.find("```", pos)) != std::string::npos) {
            group_has_fence = true;
            in_code_fence = !in_code_fence;
            pos += 3;
        }

        // Track tool schema wrapper regions
        if (grp_buf.find("<tools") != std::string::npos ||
            grp_buf.find("<tool_definitions") != std::string::npos ||
            grp_buf.find("<functions") != std::string::npos ||
            grp_buf.find("\"inputSchema\"") != std::string::npos ||
            grp_buf.find("\"input_schema\"") != std::string::npos ||
            grp_buf.find("\"parameters\"") != std::string::npos ||
            grp_buf.find("\"function_declarations\"") != std::string::npos ||
            grp_buf.find("// Function schemas") != std::string::npos) {
            in_tool_block = true;
        }

        const bool is_diff_or_trace =
            (grp_buf.find("@@ -") != std::string::npos) ||
            (grp_buf.find("+++ ") != std::string::npos) ||
            (grp_buf.find("--- ") != std::string::npos) ||
            (grp_buf.find("Traceback (") != std::string::npos) ||
            (grp_buf.find("File \"") != std::string::npos) ||
            (grp_buf.find("error[E") != std::string::npos) ||
            (grp_buf.find("Exception") != std::string::npos) ||
            (grp_buf.find("AssertionError") != std::string::npos) ||
            (grp_buf.find("stack trace") != std::string::npos) ||
            (grp_buf.find("0x") != std::string::npos);

        // Count syntax / code / identifier cues in O(bytes)
        int code_punct = 0;
        int digits = 0;
        int underscores = 0;
        int backticks = 0;
        int colons_eq = 0;
        int upper_in_word = 0;
        bool prev_lower = false;
        for (unsigned char ch : grp_buf) {
            if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == ';' || ch == '<' || ch == '>') {
                ++code_punct;
            } else if (ch == ':' || ch == '=') {
                ++colons_eq;
            } else if (ch == '_') {
                ++underscores;
            } else if (ch == '`') {
                ++backticks;
            } else if (std::isdigit(ch)) {
                ++digits;
            }
            if (prev_lower && std::isupper(ch)) ++upper_in_word;
            prev_lower = (std::islower(ch) != 0);
        }

        const bool dense_code_syntax =
            !is_repetitive_span &&
            ((code_punct >= 4) ||
             (code_punct >= 2 && colons_eq >= 2) ||
             (underscores >= 3 && (digits >= 2 || code_punct >= 1)));

        const bool medium_tech_prose =
            !is_repetitive_span &&
            ((backticks >= 2) ||
             (underscores >= 1) ||
             (upper_in_word >= 1) ||
             (code_punct >= 2));

        if (is_diff_or_trace) trace_carry_groups = 3;

        uint8_t r = static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X);
        if (in_tool_block || in_code_fence || group_has_fence || trace_carry_groups > 0 || dense_code_syntax) {
            r = static_cast<uint8_t>(PhotonGroupRatio::EXACT_1X);
        } else if (medium_tech_prose) {
            r = static_cast<uint8_t>(PhotonGroupRatio::MEDIUM_4X);
        }
        ratios[static_cast<size_t>(g)] = r;

        if (trace_carry_groups > 0) --trace_carry_groups;
        if (in_tool_block &&
            (grp_buf.find("</tools>") != std::string::npos ||
             grp_buf.find("</tool_definitions>") != std::string::npos ||
             grp_buf.find("</functions>") != std::string::npos ||
             grp_buf.find("<|im_end|>") != std::string::npos ||
             grp_buf.find("<|eot|>") != std::string::npos)) {
            in_tool_block = false;
        }
    }
    return ratios;
}

// Fast O(N) token-ID-only fallback pre-classifier (used when caller has no tokenizer callback).
// Assigns 1:1 on high-ID special structural boundaries / high lexical novelty groups,
// 4:1 on medium-diversity groups or recent half, and 8:1 on repetitive low-entropy spans.
inline std::vector<uint8_t> photon_classify_structural_token_ids(
    const int64_t* tokens,
    int win_tokens
) {
    const int n_groups = win_tokens / 8;
    std::vector<uint8_t> ratios(static_cast<size_t>(std::max(0, n_groups)),
                                static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X));
    if (!tokens || n_groups <= 0) return ratios;

    const int recent_g = n_groups / 2;
    for (int g = 0; g < n_groups; ++g) {
        const int64_t* p = tokens + g * 8;
        bool has_special = false;
        int uniq = 0;
        for (int i = 0; i < 8; ++i) {
            if (p[i] >= 151640) has_special = true;
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (p[i] == p[j]) { dup = true; break; }
            }
            if (!dup) ++uniq;
        }
        // Check repetition against previous group (repetitive boilerplate/logs -> 8:1)
        int prev_overlap = 0;
        if (g > 0) {
            const int64_t* prev = tokens + (g - 1) * 8;
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 8; ++j) {
                    if (p[i] == prev[j]) { ++prev_overlap; break; }
                }
            }
        }
        if (has_special) {
            ratios[static_cast<size_t>(g)] = static_cast<uint8_t>(PhotonGroupRatio::EXACT_1X);
        } else if (prev_overlap >= 5 || uniq <= 4) {
            ratios[static_cast<size_t>(g)] = static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X);
        } else if (uniq >= 7 && g >= recent_g) {
            ratios[static_cast<size_t>(g)] = static_cast<uint8_t>(PhotonGroupRatio::MEDIUM_4X);
        }
    }
    return ratios;
}

// Merge per-8-token-group CPU structural ratios with GPU Post-L2 hidden-delta surprisal scores
// (`||h_t - h_{t-1}||_2 / ||h_t||_2`) into a gap-free, strictly monotonic mixed schedule
// bounded by `max_steps` (static arena capacity `MC`) and `max_exact_frac`.
inline PhotonMixedSchedule photon_build_mixed_schedule(
    int kv_win_start,
    int win_tokens,
    const std::vector<uint8_t>& cpu_ratios,   // [win_tokens / 8] or empty -> all 8
    const std::vector<float>& gpu_surprisal,  // [win_tokens / 8] or empty -> 0
    float tau_mid,
    float tau_high,
    float max_exact_frac,
    int max_steps
) {
    PhotonMixedSchedule sched;
    if (win_tokens <= 0 || (win_tokens & 7) != 0) return sched;
    const int n_groups = win_tokens / 8;
    sched.win_tokens = win_tokens;

    const float eff_tau_mid  = std::max(0.0f, tau_mid);
    const float eff_tau_high = std::max(eff_tau_mid, tau_high);

    std::vector<uint8_t> eff(static_cast<size_t>(n_groups), static_cast<uint8_t>(PhotonGroupRatio::COARSE_8X));
    std::vector<float> priority(static_cast<size_t>(n_groups), 0.0f);

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t cr = (g < static_cast<int>(cpu_ratios.size())) ? cpu_ratios[static_cast<size_t>(g)] : 8u;
        const float d    = (g < static_cast<int>(gpu_surprisal.size())) ? gpu_surprisal[static_cast<size_t>(g)] : 0.0f;
        uint8_t gr = 8u;
        if (d > eff_tau_high) gr = 1u;
        else if (d > eff_tau_mid) gr = 4u;
        const uint8_t merged = std::min(cr, gr);
        eff[static_cast<size_t>(g)] = (merged <= 1u) ? 1u : ((merged <= 4u) ? 4u : 8u);
        // Priority for budget enforcement: structural 1:1 gets +10.0 so code/tools beat prose spikes.
        priority[static_cast<size_t>(g)] = d + ((cr == 1u) ? 10.0f : ((cr == 4u) ? 2.0f : 0.0f));
    }

    // 1. Cap 1:1 exact groups to `max_exact_frac` (downgrading lowest-priority exact groups -> 4:1)
    const int max_exact_groups = std::clamp(
        static_cast<int>(std::floor(std::max(0.0f, std::min(1.0f, max_exact_frac)) * static_cast<float>(n_groups))),
        0, n_groups);
    std::vector<int> exact_idx;
    exact_idx.reserve(static_cast<size_t>(n_groups));
    for (int g = 0; g < n_groups; ++g) {
        if (eff[static_cast<size_t>(g)] == 1u) exact_idx.push_back(g);
    }
    if (static_cast<int>(exact_idx.size()) > max_exact_groups) {
        std::sort(exact_idx.begin(), exact_idx.end(), [&](int a, int b) {
            if (priority[static_cast<size_t>(a)] != priority[static_cast<size_t>(b)]) {
                return priority[static_cast<size_t>(a)] < priority[static_cast<size_t>(b)];
            }
            return a < b;
        });
        const int to_drop = static_cast<int>(exact_idx.size()) - max_exact_groups;
        for (int i = 0; i < to_drop; ++i) {
            eff[static_cast<size_t>(exact_idx[static_cast<size_t>(i)])] = 4u;
        }
    }

    // 2. Enforce static arena step budget `M_sched <= max_steps` (never needs runtime cudaMalloc!)
    const int step_cap = std::max(n_groups, max_steps);
    auto count_steps = [&]() -> int {
        int s = 0;
        for (uint8_t r : eff) s += (r == 1u) ? 8 : ((r == 4u) ? 2 : 1);
        return s;
    };
    int cur_steps = count_steps();
    if (cur_steps > step_cap) {
        // First downgrade lowest-priority 1:1 -> 4:1 (-6 steps each)
        std::vector<int> order(static_cast<size_t>(n_groups));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (priority[static_cast<size_t>(a)] != priority[static_cast<size_t>(b)]) {
                return priority[static_cast<size_t>(a)] < priority[static_cast<size_t>(b)];
            }
            return a < b;
        });
        for (int g : order) {
            if (cur_steps <= step_cap) break;
            if (eff[static_cast<size_t>(g)] == 1u) {
                eff[static_cast<size_t>(g)] = 4u;
                cur_steps -= 6;
            }
        }
        // Then downgrade lowest-priority 4:1 -> 8:1 (-1 step each)
        for (int g : order) {
            if (cur_steps <= step_cap) break;
            if (eff[static_cast<size_t>(g)] == 4u) {
                eff[static_cast<size_t>(g)] = 8u;
                cur_steps -= 1;
            }
        }
    }

    // 3. Emit strictly monotonic, gap-free steps + exact tok_to_step + 4-token exact_blk_flags
    sched.steps.reserve(static_cast<size_t>(cur_steps));
    sched.tok_to_step.assign(static_cast<size_t>(win_tokens), 0);
    sched.exact_blk_flags.assign(static_cast<size_t>(win_tokens / 4), 0u);

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t r = eff[static_cast<size_t>(g)];
        const int g_tok = g * 8;
        if (r == 1u) {
            ++sched.n_exact_groups;
            sched.exact_blk_flags[static_cast<size_t>(g * 2 + 0)] = 1u;
            sched.exact_blk_flags[static_cast<size_t>(g * 2 + 1)] = 1u;
            for (int k = 0; k < 8; ++k) {
                const int32_t sid = static_cast<int32_t>(sched.steps.size());
                const int32_t t0 = g_tok + k;
                const int32_t abs0 = kv_win_start + t0;
                sched.steps.push_back(PhotonMixedStep{t0, abs0, abs0, static_cast<float>(abs0), 1u});
                sched.tok_to_step[static_cast<size_t>(t0)] = sid;
            }
        } else if (r == 4u) {
            ++sched.n_medium_groups;
            for (int h = 0; h < 2; ++h) {
                const int32_t sid = static_cast<int32_t>(sched.steps.size());
                const int32_t t0 = g_tok + h * 4;
                const int32_t abs0 = kv_win_start + t0;
                sched.steps.push_back(PhotonMixedStep{
                    t0, abs0, abs0 + 3, static_cast<float>(abs0) + 1.5f, 4u});
                for (int k = 0; k < 4; ++k) {
                    sched.tok_to_step[static_cast<size_t>(t0 + k)] = sid;
                }
            }
        } else {
            ++sched.n_coarse_groups;
            const int32_t sid = static_cast<int32_t>(sched.steps.size());
            const int32_t abs0 = kv_win_start + g_tok;
            sched.steps.push_back(PhotonMixedStep{
                g_tok, abs0, abs0 + 7, static_cast<float>(abs0) + 3.5f, 8u});
            for (int k = 0; k < 8; ++k) {
                sched.tok_to_step[static_cast<size_t>(g_tok + k)] = sid;
            }
        }
    }
    sched.num_steps = static_cast<int>(sched.steps.size());
    return sched;
}

} // namespace hf
