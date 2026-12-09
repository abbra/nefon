#pragma once

#include <algorithm>

namespace hf {

// Pure arithmetic of a Post-L2 PHOTON prefill (Mode A, PrefixRing on) that decides what
// stays exact and what the ring captures. Extracted from
// HyperFoldEngine::prefill_photon_post_l2_range so the guards can be unit tested on the
// CPU (tests/test_photon_prefix_layout.cpp). No state, no CUDA.

constexpr int PHOTON_FRONT_ANCHOR_MIN    = 512;   // tokens: BOS + attention sinks
constexpr int PHOTON_FRONT_ANCHOR_ALIGN  = 16;
constexpr int PHOTON_FRONT_ANCHOR_MARGIN = 2048;  // exact tokens that must follow the anchor
constexpr int PHOTON_TAIL_PROBE          = 256;   // trailing probe tokens, never captured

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
    int align_unit = 8;   // granularity of the compressed prefix (48 = gap-free refresh tiles)
    int min_tail   = 1024; // trailing tokens that always run at exact 1x
    int n_pre      = 0;    // compressed prefix, multiple of align_unit; 0 = exact fallback
    int n_tail     = 0;
};

// Split `m` new tokens that start at absolute position `eff_start` (after the front
// anchor) into the C=8 compressed prefix and the exact tail.
inline PhotonSplit photon_split_prefix(int m, int eff_start, bool mode_b, bool prefix_ring_enabled) {
    PhotonSplit s;
    s.align_unit = (!mode_b && eff_start >= 16) ? 48 : 8;
    s.min_tail   = (prefix_ring_enabled && !mode_b) ? 2304 : 1024;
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

} // namespace hf
