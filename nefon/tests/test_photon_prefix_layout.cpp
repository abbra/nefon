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

    // Issue #24: --photon-tail-exact sweep preserves all split & PrefixRing invariants
    {
        int tail_v = 0;
        for (const int req_tail : {2048, 3072, 4096}) {
            for (const int total : {8192, 10000, 16384, 32768, 65536, 137047}) {
                for (const int start : {0, 512, 2048, 8192}) {
                    if (total - start < PHOTON_THRESHOLD) continue;
                    const int anchor = hf::photon_front_anchor_target(512, total);
                    const int eff_start = std::max(start, anchor);
                    const hf::PhotonSplit s = hf::photon_split_prefix(
                        total - eff_start, eff_start, /*mode_b=*/false, /*ring=*/true, req_tail);
                    if (s.n_pre <= 0) continue;
                    if (s.n_pre % s.align_unit != 0) ++tail_v;
                    if (s.n_tail < std::max(2304, req_tail)) ++tail_v;
                    if (eff_start + s.n_pre + s.n_tail != total) ++tail_v;
                    const int tail_start = eff_start + s.n_pre;
                    const int tail_end = tail_start + s.n_tail - hf::PHOTON_TAIL_PROBE;
                    const int leaf = hf::photon_tail_leaf_boundary(tail_start, tail_end, total, BLOCK);
                    if (leaf <= 0 || leaf % BLOCK != 0 || leaf < tail_start || leaf > tail_end) ++tail_v;
                }
            }
        }
        check(tail_v == 0, "Issue #24: --photon-tail-exact (2048/3072/4096) preserves alignment and ring leaf invariants");
        const hf::PhotonSplit s_big = hf::photon_split_prefix(12000, 512, false, true, 4096);
        check(s_big.n_tail >= 4096 && s_big.n_pre > 0 && (s_big.n_pre % 48) == 0,
              "Issue #24: --photon-tail-exact 4096 expands exact tail to >= 4096");
        const hf::PhotonSplit s_exact = hf::photon_split_prefix(3500, 512, false, true, 4096);
        check(s_exact.n_pre == 0,
              "Issue #24: prompt shorter than --photon-tail-exact falls back cleanly to exact 1x");
    }

    // Issue #24: CPU structural pre-classifier (text-aware)
    {
        std::vector<std::string> pieces;
        // Group 0: older boring prose -> 8:1
        for (int i = 0; i < 8; ++i) pieces.push_back("hello ");
        // Group 1: JSON tool schema -> 1:1
        pieces.push_back("<tools>"); pieces.push_back("{\"name\":"); pieces.push_back("\"read\"");
        pieces.push_back(",\"inputSchema\":"); pieces.push_back("{\"type\":"); pieces.push_back("\"object\"");
        pieces.push_back("}}"); pieces.push_back("</tools>");
        // Group 2: boring prose -> 8:1
        for (int i = 0; i < 8; ++i) pieces.push_back("normal ");
        // Group 3: fenced code block start -> 1:1
        pieces.push_back("```python\n"); pieces.push_back("def "); pieces.push_back("solve");
        pieces.push_back("(x):\n"); pieces.push_back("  return "); pieces.push_back("x * 2\n");
        pieces.push_back("```"); pieces.push_back("\n");
        // Group 4: technical prose with identifier in recent half -> 4:1
        pieces.push_back("The "); pieces.push_back("variable "); pieces.push_back("`max_tokens` ");
        pieces.push_back("controls "); pieces.push_back("the "); pieces.push_back("decode ");
        pieces.push_back("budget "); pieces.push_back("today.");
        // Group 5: stack trace / diff -> 1:1
        pieces.push_back("@@ -10,4 +10,5 @@\n"); pieces.push_back("Traceback (");
        pieces.push_back("most "); pieces.push_back("recent "); pieces.push_back("call ");
        pieces.push_back("last):\n"); pieces.push_back("  line "); pieces.push_back("42\n");

        std::vector<int64_t> ids(pieces.size());
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>(i);
        const auto ratios = hf::photon_classify_structural_from_tokens(
            ids.data(), static_cast<int>(ids.size()),
            [&](int64_t id) -> std::string { return pieces[static_cast<size_t>(id)]; });
        check(ratios.size() == 6, "Issue #24: structural classifier returns total_tokens/8 groups");
        check(ratios[0] == 8u && ratios[2] == 8u, "Issue #24: boring early prose classified as 8:1");
        check(ratios[1] == 1u, "Issue #24: JSON tool schema classified as 1:1 exact");
        check(ratios[3] == 1u, "Issue #24: fenced code block classified as 1:1 exact");
        check(ratios[4] == 4u, "Issue #24: technical prose with identifier classified as 4:1");
        check(ratios[5] == 1u, "Issue #24: unified diff / traceback classified as 1:1 exact");

        // Repetitive verbose access logs with timestamps/numbers/underscores stay 8:1!
        std::vector<std::string> log_vocab = {
            "2026-11-14T08:00:00Z ", "INFO ", "worker_01 ", "GET ", "/healthz ", "200 ", "req_id=", "ok\n"
        };
        std::vector<int64_t> log_ids;
        for (int rep = 0; rep < 6; ++rep) {
            for (int k = 0; k < 8; ++k) log_ids.push_back(k);
        }
        const auto log_r = hf::photon_classify_structural_from_tokens(
            log_ids.data(), static_cast<int>(log_ids.size()),
            [&](int64_t id) -> std::string { return log_vocab[static_cast<size_t>(id)]; });
        check(log_r.size() == 6 && log_r[2] == 8u && log_r[3] == 8u && log_r[4] == 8u && log_r[5] == 8u,
              "Issue #24: repetitive verbose logs with timestamps/underscores stay at 8:1");
    }

    // Issue #24: Token-ID-only fallback classifier & mixed schedule invariants + budget caps
    {
        std::vector<int64_t> toks(64, 100); // 8 groups
        for (int i = 0; i < 8; ++i) toks[i] = 100;             // g=0 repetitive -> 8:1
        toks[8] = 151644;                                      // g=1 special token -> 1:1
        for (int i = 48; i < 56; ++i) toks[i] = 2000 + i;      // g=6 diverse recent -> 4:1
        const auto fb = hf::photon_classify_structural_token_ids(toks.data(), 64);
        check(fb.size() == 8 && fb[0] == 8u && fb[1] == 1u && fb[6] == 4u,
              "Issue #24: token-ID fallback classifier distinguishes special/repetitive/diverse groups");

        // Build mixed schedule with GPU surprisal spikes + max_exact_frac + max_steps caps
        std::vector<uint8_t> cpu_r = {1u, 8u, 8u, 8u, 4u, 8u, 1u, 8u};
        std::vector<float>   gpu_s = {0.20f, 0.92f, 0.70f, 0.10f, 0.30f, 0.95f, 0.15f, 0.05f};
        // 4 groups want 1:1 (g=0,1,5,6); max_exact_frac=0.25 caps 1:1 to 2 groups -> structural g=0,6 beat prose spikes g=1,5!
        const hf::PhotonMixedSchedule sc = hf::photon_build_mixed_schedule(
            /*kv_win_start=*/512, /*win_tokens=*/64, cpu_r, gpu_s,
            /*tau_mid=*/0.62f, /*tau_high=*/0.85f, /*max_exact_frac=*/0.25f, /*max_steps=*/64);
        check(sc.n_exact_groups == 2, "Issue #24: max_exact_frac=0.25 caps 1:1 groups to floor(0.25*8)=2");
        check(sc.exact_blk_flags.size() == 16 &&
              sc.exact_blk_flags[0] == 1u && sc.exact_blk_flags[1] == 1u &&
              sc.exact_blk_flags[12] == 1u && sc.exact_blk_flags[13] == 1u &&
              sc.exact_blk_flags[2] == 0u,
              "Issue #24: structural 1:1 groups outrank prose surprisal spikes under max_exact_frac cap");

        // Verify monotonicity, gap-free coverage, RoPE centers, causal bounds, and tok_to_step mapping
        bool mono_ok = (sc.num_steps == static_cast<int>(sc.steps.size())) && (sc.tok_to_step.size() == 64);
        int cursor = 0;
        for (int s = 0; s < sc.num_steps; ++s) {
            const auto& st = sc.steps[static_cast<size_t>(s)];
            if (st.tok_start != cursor) mono_ok = false;
            if (st.abs_start != 512 + cursor) mono_ok = false;
            if (st.causal_end != st.abs_start + static_cast<int>(st.span) - 1) mono_ok = false;
            const float expect_rope = static_cast<float>(st.abs_start) + 0.5f * static_cast<float>(st.span - 1);
            if (std::abs(st.rope_pos - expect_rope) > 1e-5f) mono_ok = false;
            for (int k = 0; k < static_cast<int>(st.span); ++k) {
                if (sc.tok_to_step[static_cast<size_t>(cursor + k)] != s) mono_ok = false;
            }
            cursor += static_cast<int>(st.span);
        }
        if (cursor != 64) mono_ok = false;
        check(mono_ok, "Issue #24: mixed schedule is strictly monotonic, gap-free, and maps RoPE/causal bounds exactly");

        // Hard static-arena max_steps cap (never overflows d_streams_)
        std::vector<uint8_t> all_exact(16, 1u);
        std::vector<float>   all_hi(16, 0.99f);
        const hf::PhotonMixedSchedule capped = hf::photon_build_mixed_schedule(
            0, 128, all_exact, all_hi, 0.62f, 0.85f, 1.0f, /*max_steps=*/32);
        check(capped.num_steps <= 32 && capped.tok_to_step.size() == 128,
              "Issue #24: max_steps hard cap strictly bounds num_steps <= arena MC");
    }

    std::printf("== photon prefix layout: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
