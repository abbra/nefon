// Unit test: the guards of a PHOTON prefill that decide what stays exact and what the
// PrefixRing captures (include/photon_prefix_layout.hpp). Pure arithmetic, CPU only.
//
// Invariants, each a behaviour the engine relies on:
//   I1 A prompt routed through PHOTON that does not already have an exact front keeps an
//      Exact Front Anchor of at least 512 tokens (BOS + attention sinks).
//   I2 An anchor is a multiple of 16 and always leaves 2,048 exact tokens behind it.
//   I3 The compressed prefix is a multiple of its alignment; the tail is >= min_tail.
//   I4 The split covers exactly the new tokens: eff_start + N_pre + N_tail == total.
//   I5 With the ring on, every PHOTON prefill that reaches the tail stage has a 2,048
//      boundary at or inside its exact pre-probe tail [tail_start, tail_end], so the
//      tail capture has a leaf to write.
//
// The sweep walks every prompt length up to 200K against restored offsets, the front
// sizes a user can pass, and the ring on/off.
//
// Exit code: 0 = all invariants hold, 1 = at least one violated.

#include <algorithm>
#include <climits>
#include <cstdio>

#include "photon_prefix_layout.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

constexpr int BLOCK = 2048;
constexpr int PHOTON_THRESHOLD = 8192;     // cfg.photon_threshold
constexpr int SINK_MIN = 512;              // BOS + attention sinks that must stay exact
constexpr int MAX_TOTAL = 200000;
constexpr int kStarts[] = {0, 1, 511, 512, 2048, 6144, 8192, 16384};
constexpr int kRequested[] = {0, 512, 4096, 8192, 10240, 16384};

} // namespace

int main() {
    long routed = 0;
    int i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
    int i1_min_total = INT_MAX, i1_max_total = -1, i1_start = 0, i1_requested = 0;

    for (int total = 1; total <= MAX_TOTAL; ++total) {
        for (const int start : kStarts) {
            if (start >= total) continue;
            if (total - start < PHOTON_THRESHOLD) continue; // not routed through PHOTON
            for (const int requested : kRequested) {
                for (int ring = 0; ring < 2; ++ring) {
                    ++routed;
                    const int anchor = hf::photon_front_anchor_target(requested, total);
                    if (start < SINK_MIN && anchor < SINK_MIN) {
                        ++i1;
                        i1_min_total = std::min(i1_min_total, total);
                        i1_max_total = std::max(i1_max_total, total);
                        i1_start = start;
                        i1_requested = requested;
                    }
                    if (anchor > 0 && ((anchor % hf::PHOTON_FRONT_ANCHOR_ALIGN) != 0 ||
                                       total - anchor < hf::PHOTON_FRONT_ANCHOR_MARGIN)) {
                        ++i2;
                    }
                    // Stage 0 ends at the anchor unless the restored prefix is already past it.
                    const int eff_start = std::max(start, anchor);
                    const hf::PhotonSplit s = hf::photon_split_prefix(total - eff_start, eff_start, /*mode_b=*/false, ring != 0);
                    if (s.n_pre <= 0) continue; // exact fallback
                    if (s.n_pre % s.align_unit != 0 || s.n_tail < s.min_tail) ++i3;
                    if (eff_start + s.n_pre + s.n_tail != total) ++i4;
                    if (s.n_pre >= 64) { // only these reach the tail stage (N_pre < 64 returns early)
                        const int tail_start = eff_start + s.n_pre;
                        const int tail_end = tail_start + s.n_tail - hf::PHOTON_TAIL_PROBE;
                        const int leaf = hf::photon_tail_leaf_boundary(tail_start, tail_end, total, BLOCK);
                        if (ring && (leaf <= 0 || leaf % BLOCK != 0 || leaf < tail_start || leaf > tail_end)) ++i5;
                    }
                }
            }
        }
    }

    std::printf("== photon prefix layout: %ld routed (prompt, offset, front, ring) combinations ==\n", routed);

    // The anchor a cold prompt gets, as a table: this is where a too-large default shows.
    std::printf("  %-9s %-9s %s\n", "tokens", "front", "exact front anchor");
    for (const int total : {2560, 8192, 9000, 10239, 10240, 12288, 137047}) {
        for (const int requested : {512, 8192}) {
            std::printf("  %-9d %-9d %d\n", total, requested, hf::photon_front_anchor_target(requested, total));
        }
    }

    char buf[256];
    if (i1 == 0) {
        check(true, "I1: every PHOTON-routed prompt without an exact front keeps a >= 512-token front anchor");
    } else {
        std::snprintf(buf, sizeof(buf),
                      "I1: %d PHOTON-routed prompts lose the front anchor entirely (e.g. %d tokens, offset %d, "
                      "--photon-front-exact %d: attention sinks get compressed)", i1, i1_min_total, i1_start, i1_requested);
        check(false, buf);
    }
    std::snprintf(buf, sizeof(buf), "I2: anchor is 16-aligned and leaves 2,048 exact tokens (%d violations)", i2);
    check(i2 == 0, buf);
    std::snprintf(buf, sizeof(buf), "I3: compressed prefix aligned, tail >= min_tail (%d violations)", i3);
    check(i3 == 0, buf);
    std::snprintf(buf, sizeof(buf), "I4: eff_start + N_pre + N_tail == prompt length (%d violations)", i4);
    check(i4 == 0, buf);
    std::snprintf(buf, sizeof(buf), "I5: with the ring on, the exact tail always holds a 2,048 leaf boundary (%d violations)", i5);
    check(i5 == 0, buf);

    // Named cases, so a failure reads as a sentence.
    check(hf::photon_front_anchor_target(8192, 9000) >= SINK_MIN,
          "a 9,000-token cold prompt with the default front keeps an exact front for the sinks");
    check(hf::photon_front_anchor_target(8192, 137047) == 8192, "a 137K prompt with the default front gets its 8,192-token anchor");
    check(hf::photon_front_anchor_target(512, 137047) == 512, "--photon-front-exact 512 keeps the pre-PR anchor");
    check(hf::photon_front_anchor_target(16384, 17000) == 512,
          "a 17,000-token prompt with --photon-front-exact 16384 falls back to the 512-token sink anchor");
    check(hf::photon_front_anchor_target(8192, 2559) == 0,
          "a prompt with no room for the 512-token sink anchor plus its 2,048-token margin gets no anchor");

    std::printf("== photon prefix layout: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
