#include "fixed_frame_controller.hpp"

#include <atomic>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hf::fixed_frame;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// Simple whitespace word tokenizer for deterministic CPU unit testing.
struct ToyTokenizer {
    std::vector<std::string> id2str;
    std::unordered_map<std::string, int64_t> str2id;

    int64_t intern(const std::string& tok) {
        auto it = str2id.find(tok);
        if (it != str2id.end()) return it->second;
        int64_t id = static_cast<int64_t>(id2str.size());
        id2str.push_back(tok);
        str2id[tok] = id;
        return id;
    }

    std::vector<int64_t> encode(const std::string& text) {
        std::vector<int64_t> out;
        size_t i = 0;
        while (i < text.size()) {
            size_t j = i;
            if (text[i] == ' ' || text[i] == '\n') {
                j = i + 1;
            } else {
                while (j < text.size() && text[j] != ' ' && text[j] != '\n') ++j;
            }
            out.push_back(intern(text.substr(i, j - i)));
            i = j;
        }
        return out;
    }

    std::string decode_one(int64_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= id2str.size()) return {};
        return id2str[static_cast<size_t>(id)];
    }

    std::string decode_all(const int64_t* toks, int n) const {
        std::string s;
        for (int i = 0; i < n; ++i) s += decode_one(toks[i]);
        return s;
    }
};

} // namespace

int main() {
    // 1. Auto-tiering invariants
    {
        const size_t mg_page_bytes = 2ULL * 13ULL * 128ULL * 256ULL * 2ULL; // 1.625 MiB/128-tok page
        FixedFrameConfig c32 = FixedFrameConfig::tier_4k();
        check(FixedFrameConfig::auto_tier_for_vram(c32, 6ULL << 30, 4, mg_page_bytes, /*check_env=*/false),
              "auto_tier upgrades to 32K on 6 GiB free KV VRAM with 4 slots");
        check(c32.frame_cap() == 32768 && c32.verbatim_tail_cap() == 24448,
              "32K tier has 32768 total and 24448 verbatim tail");

        FixedFrameConfig c16 = FixedFrameConfig::tier_4k();
        check(FixedFrameConfig::auto_tier_for_vram(c16, 4ULL << 30, 8, mg_page_bytes, /*check_env=*/false),
              "auto_tier selects 16K on 4 GiB free KV VRAM with 8 slots");
        check(c16.frame_cap() == 16384 && c16.verbatim_tail_cap() == 10112,
              "16K tier has 16384 total and 10112 verbatim tail");

        FixedFrameConfig c4 = FixedFrameConfig::tier_4k();
        check(!FixedFrameConfig::auto_tier_for_vram(c4, 512ULL << 20, 4, mg_page_bytes, /*check_env=*/false),
              "auto_tier keeps 4K on tight 512 MiB VRAM");
        check(c4.frame_cap() == 4096, "4K tier unchanged on tight VRAM");
    }

    // 2. FixedFrameCursors state machine invariants
    {
        const auto cfg = FixedFrameConfig::tier_32k();
        FixedFrameCursors cur;
        cur.on_append(32768);
        check(cur.phys_pos == 32768 && cur.logical_pos == 32768 && cur.swa_pos == 32768 && !cur.is_compacted(),
              "cursors before first compaction are aligned and uncompacted");

        cur.on_compact(1024);
        check(cur.phys_pos == 31744 && cur.logical_pos == 32768 && cur.swa_pos == 32768 && cur.is_compacted(),
              "compaction shrinks phys_pos while keeping logical_pos and swa_pos strictly monotonic");

        cur.on_append(512);
        check(cur.phys_pos == 32256 && cur.logical_pos == 33280 && cur.swa_pos == 33280,
              "post-compaction append advances all 3 cursors cleanly");

        // Rewind within verbatim tail succeeds; rewind into gist/recalled fails
        check(cur.can_rewind_to(33000, 33280, cfg), "can_rewind_to allows rewind inside verbatim window");
        check(!cur.can_rewind_to(5000, 33280, cfg), "can_rewind_to rejects rewind past tail_start on compacted slot");

        cur.on_rewind_raw(33000, 33280);
        check(cur.phys_pos == 31976 && cur.logical_pos == 33000 && cur.swa_pos == 33000,
              "on_rewind_raw trims phys/logical/swa consistently");

        // PHOTON compression end guard
        cur.on_photon_append(500, 4, 35000);
        check(cur.photon_compressed_end == 35000, "on_photon_append records photon_compressed_end");
        check(!cur.can_rewind_to(34000, 35000, cfg), "can_rewind_to rejects rewind before photon_compressed_end");

        // Media-omission history rebind shifts logical_pos & photon_compressed_end, preserves phys & swa
        const int saved_phys = cur.phys_pos;
        const int64_t saved_swa = cur.swa_pos;
        cur.on_media_omit_rebind(34279, -721);
        check(cur.phys_pos == saved_phys && cur.swa_pos == saved_swa &&
                  cur.logical_pos == 34279 && cur.photon_compressed_end == 34279,
              "on_media_omit_rebind shifts logical/photon_end while keeping phys_pos and swa_pos invariant");

        // Host prefix restore sets logical_pos & swa_pos instead of leaving them at 0
        cur.on_host_restore(17473, 17473);
        check(cur.phys_pos == 17473 && cur.logical_pos == 17473 && cur.swa_pos == 17473 &&
                  cur.photon_compressed_end == 0 && !cur.is_compacted(),
              "on_host_restore initializes phys/logical/swa cleanly");
    }

    // 3. Shared policy helpers (warm PHOTON guard & logical slot0_protected)
    {
        check(FixedFrameSlotController::should_allow_warm_photon(0, 8192),
              "cold prefill allows PHOTON below 32K");
        check(!FixedFrameSlotController::should_allow_warm_photon(17473, 18600),
              "warm fixed-frame turn blocks PHOTON on 18.6K fresh file read");
        check(FixedFrameSlotController::should_allow_warm_photon(17473, 33000),
              "warm fixed-frame turn allows PHOTON on >=32K replay");

        // Slot 0 at 209K logical must stay protected against 209.6K side request with 17.4K host snap
        check(FixedFrameSlotController::is_slot0_protected(
                  /*allow_elastic=*/true, /*slot0_occupied=*/false, /*slot0_stale=*/false,
                  /*slot0_logical=*/209875, /*prompt_len=*/209664,
                  /*prefer_host=*/true, /*host_snap_lcp=*/17473),
              "slot0_protected shields warm 209K logical slot 0 against shorter side request + 17K host snap");
        check(!FixedFrameSlotController::is_slot0_protected(
                  true, false, true, 209875, 209664, true, 17473),
              "stale slot 0 can be preempted by >=16K request");
    }

    // 4. FixedFrameSlotController: Sub-band 1 pinning, conversation-only Bloom, and 20-file LRU
    {
        ToyTokenizer tok;
        FixedFrameSlotController ctrl(4, FixedFrameChatFraming::chatml());
        const auto cfg = FixedFrameConfig::tier_4k();

        std::string last_rehyd_text;
        int last_rehyd_off = -1;
        bool last_mask_tail = false;
        auto rehyd_cb = [&](int /*slot*/, const int64_t* t, int n, int off, bool mask_tail) {
            last_rehyd_text = tok.decode_all(t, n);
            last_rehyd_off = off;
            last_mask_tail = mask_tail;
        };
        auto dec_cb = [&](int64_t id) { return tok.decode_one(id); };
        auto enc_cb = [&](const std::string& s) { return tok.encode(s); };

        // Pin Sub-band 1 with tool schema + initial user goal
        const int pin_len = ctrl.pin_subband1(
            0, cfg,
            "// Function schemas\nbash(): {\"type\":\"object\"}",
            "Create a 3D pagoda in src/world/pagoda.sculta",
            enc_cb, rehyd_cb);
        check(pin_len > 0 && last_rehyd_off == 0 && last_mask_tail,
              "pin_subband1 writes at offset 0 with unused-tail masking");
        check(last_rehyd_text.find("<|im_start|>system\n") == 0 &&
                  last_rehyd_text.find("pagoda.sculta") != std::string::npos,
              "pin_subband1 uses configured ChatML framing and includes initial user request");

        // Build prompt with unrelated "himmelblau" archive inside system prompt [0, sys_end)
        // and real Pagoda workspace paths inside conversation [sys_end, end)
        std::string sys_txt = "<|im_start|>system\nArchive: himmelblau offline auth demo\n<|im_end|>\n";
        auto pids = tok.encode(sys_txt);
        const int sys_end = static_cast<int>(pids.size());

        std::string conv_txt = "Inspecting src/world/pagoda.sculta and src/render/sky_gradient.py with KRONOS_NEEDLE_77 ";
        for (int i = 0; i < 1600; ++i) conv_txt += "padding_token ";
        auto conv_ids = tok.encode(conv_txt);
        pids.insert(pids.end(), conv_ids.begin(), conv_ids.end());

        // Incremental known-files ledger
        ctrl.update_known_files(0, pids, sys_end, static_cast<int>(pids.size()), dec_cb);
        check(ctrl.meta(0).known_files.size() >= 2, "update_known_files extracts workspace file paths");
        check(ctrl.refresh_known_files_subband2(0, cfg, cfg.frame_cap(), sys_end, pids.size(), enc_cb, rehyd_cb),
              "refresh_known_files_subband2 writes file ledger to Sub-band 2");
        check(last_rehyd_off == pin_len && last_rehyd_text.find("pagoda.sculta") != std::string::npos,
              "refresh_known_files_subband2 preserves Sub-band 1 offset");
        check(!ctrl.refresh_known_files_subband2(0, cfg, cfg.frame_cap(), sys_end, pids.size(), enc_cb, rehyd_cb),
              "refresh_known_files_subband2 deduplicates identical file ledger via hash");

        // Bloom spill: system-prompt archive "himmelblau" MUST NOT leak into Sub-band 2!
        hf::WholeSymbolBloom bloom;
        bloom.add_compressed_range(0, sys_end + 100);
        FixedFrameSlotController::index_bloom_spill(bloom, pids, dec_cb);
        std::atomic<uint64_t> fp_cnt{0};
        check(!ctrl.rehydrate_warm_bloom(
                  0, cfg, bloom, pids, sys_end, pids.size(), {"himmelblau"}, fp_cnt, dec_cb, enc_cb, rehyd_cb),
              "rehydrate_warm_bloom blocks system-prompt-only symbols (himmelblau) from leaking into [recalled]");
        check(ctrl.rehydrate_warm_bloom(
                  0, cfg, bloom, pids, sys_end, pids.size(), {"KRONOS_NEEDLE_77"}, fp_cnt, dec_cb, enc_cb, rehyd_cb),
              "rehydrate_warm_bloom recalls evicted conversation symbol into Sub-band 2");
        check(last_rehyd_off == pin_len && last_rehyd_text.find("KRONOS_NEEDLE_77") != std::string::npos &&
                  last_rehyd_text.find("himmelblau") == std::string::npos,
              "rehydrate_warm_bloom writes conversation span after Sub-band 1 with zero system archive bleed");

        // Reset on host-restore clears pinned_tool_len + known_files cleanly
        ctrl.reset_slot(0);
        check(ctrl.meta(0).pinned_tool_len == 0 && ctrl.meta(0).known_files.empty() &&
                  ctrl.meta(0).rehydrated_syms.empty(),
              "reset_slot clears all fixed-frame slot metadata");
    }

    std::printf("[test_fixed_frame_controller] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
