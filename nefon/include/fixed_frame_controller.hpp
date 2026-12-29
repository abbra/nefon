#pragma once

// ============================================================================
// Engine-Agnostic Fixed-Frame KV Configuration, Cursor State Machine,
// and Per-Slot Recalled-Band Controller (Pure C++20 — zero CUDA/HIP headers)
//
// Shared across Muse-Glimmer, Inkling-2-Mini, and any future Fixed-Frame engine
// so tiering, cursor transitions, Sub-band 1/2 [recalled] pinning, conversation-
// scoped Bloom recall, incremental 20-file LRU tracking, warm PHOTON guards,
// and logical slot-0 protection follow one tested contract.
// ============================================================================

#include "bounded_log_mass_bias.hpp"
#include "orbital_memory.hpp"
#include "tool_schema_index.hpp"
#include "whole_symbol_bloom.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {
namespace fixed_frame {

struct FixedFrameConfig {
    int anchor_cap   = 128;   // Permanent attention sinks / system prefix (never merged)
    int gist_cap     = 1536;  // Cosine-merged persistent memory wells
    int recalled_cap = 1024;  // Per-turn orbital verbatim rehydration band
    int bridge_cap   = 256;   // Eviction staging band absorbed into gist on compaction
    int window_cap   = 1152;  // Exact verbatim recent sliding window

    float lambda_mass        = 0.08f;  // Logarithmic anti-monopoly damping on well mass
    float sharpness_mass_cap = 64.0f;  // Extra monopoly penalty once mass exceeds this cap
    float sharpness_penalty  = 0.15f;  // Penalty applied when mass >= sharpness_mass_cap
    float mass_bias_alpha    = 0.55f;  // Bounded log-mass bias slope
    float mass_bias_max      = 1.25f;  // Bounded log-mass bias cap

    int frame_cap() const {
        return anchor_cap + gist_cap + recalled_cap + bridge_cap + window_cap;
    }
    int gist_start() const { return anchor_cap; }
    int recalled_start() const { return anchor_cap + gist_cap; }
    int tail_start() const { return anchor_cap + gist_cap + recalled_cap; }
    int window_start() const { return anchor_cap + gist_cap + recalled_cap + bridge_cap; }
    int verbatim_tail_cap() const { return bridge_cap + window_cap; }

    static FixedFrameConfig tier_4k() {
        // Total = 4096 tokens (32 x 128-tok pages)
        FixedFrameConfig c;
        c.anchor_cap   = 128;
        c.gist_cap     = 1536;
        c.recalled_cap = 1024;
        c.bridge_cap   = 256;
        c.window_cap   = 1152;
        return c;
    }

    static FixedFrameConfig tier_8k() {
        // Total = 8192 tokens (64 x 128-tok pages)
        FixedFrameConfig c;
        c.anchor_cap   = 128;
        c.gist_cap     = 3200;
        c.recalled_cap = 1536;
        c.bridge_cap   = 256;
        c.window_cap   = 3072;
        return c;
    }

    static FixedFrameConfig tier_16k() {
        // Total = 16384 tokens (128 x 128-tok pages, 10,112 verbatim recent tokens)
        FixedFrameConfig c;
        c.anchor_cap   = 128;
        c.gist_cap     = 4096;
        c.recalled_cap = 2048;
        c.bridge_cap   = 512;
        c.window_cap   = 9600;
        return c;
    }

    static FixedFrameConfig tier_32k() {
        // Total = 32768 tokens (256 x 128-tok pages, 24,448 verbatim recent tokens)
        FixedFrameConfig c;
        c.anchor_cap   = 128;
        c.gist_cap     = 6144;
        c.recalled_cap = 2048;
        c.bridge_cap   = 1024;
        c.window_cap   = 23424;
        return c;
    }

    static FixedFrameConfig muse_glimmer_default() {
        return tier_4k();
    }

    static FixedFrameConfig inkling2_default() {
        return tier_4k();
    }

    static FixedFrameConfig qwen4_default() {
        // Total = 2048 tokens (10 global QSA layers x 2 KV heads x 256D x 2B x 2 = ~40 MiB/slot)
        FixedFrameConfig c;
        c.anchor_cap   = 64;
        c.gist_cap     = 768;
        c.recalled_cap = 512;
        c.bridge_cap   = 128;
        c.window_cap   = 576;
        return c;
    }

    static bool has_explicit_size_env() {
        auto non_empty = [](const char* k) {
            const char* v = std::getenv(k);
            return v != nullptr && v[0] != '\0';
        };
        return non_empty("NEFON_FIXED_FRAME_CAP") ||
               non_empty("NEFON_FIXED_FRAME_WINDOW") ||
               non_empty("NEFON_FIXED_FRAME_GIST") ||
               non_empty("NEFON_FIXED_FRAME_RECALLED");
    }

    // Auto-tier a default 4K Fixed-Frame config upward to 32K / 16K / 8K when spare VRAM
    // allows (keeping >= 2.0 / 1.5 / 1.0 GiB headroom for drafter/vision/runtime buffers).
    // Returns true if upgraded. Respects any explicit NEFON_FIXED_FRAME_* size override.
    static bool auto_tier_for_vram(
        FixedFrameConfig& cfg,
        size_t avail_for_kv_bytes,
        int max_batch_slots,
        size_t kv_page_bytes_128tok,
        bool check_env = true)
    {
        if (cfg.frame_cap() != 4096 || max_batch_slots <= 0 || kv_page_bytes_128tok == 0) {
            return false;
        }
        if (check_env && has_explicit_size_env()) {
            return false;
        }
        const size_t slots = static_cast<size_t>(max_batch_slots);
        const size_t need_32k = slots * 256ULL * kv_page_bytes_128tok + (2048ULL << 20);
        const size_t need_16k = slots * 128ULL * kv_page_bytes_128tok + (1536ULL << 20);
        const size_t need_8k  = slots *  64ULL * kv_page_bytes_128tok + (1024ULL << 20);
        auto apply_dims = [&](const FixedFrameConfig& t) {
            cfg.anchor_cap   = t.anchor_cap;
            cfg.gist_cap     = t.gist_cap;
            cfg.recalled_cap = t.recalled_cap;
            cfg.bridge_cap   = t.bridge_cap;
            cfg.window_cap   = t.window_cap;
        };
        if (avail_for_kv_bytes >= need_32k) {
            apply_dims(tier_32k());
            return true;
        }
        if (avail_for_kv_bytes >= need_16k) {
            apply_dims(tier_16k());
            return true;
        }
        if (avail_for_kv_bytes >= need_8k) {
            apply_dims(tier_8k());
            return true;
        }
        return false;
    }

    static FixedFrameConfig from_env(const FixedFrameConfig& base) {
        FixedFrameConfig c = base;
        auto env_i = [](const char* k, int cur, int lo, int hi) -> int {
            const char* v = std::getenv(k);
            if (!v || !v[0]) return cur;
            return std::clamp(std::atoi(v), lo, hi);
        };
        auto env_f = [](const char* k, float cur, float lo, float hi) -> float {
            const char* v = std::getenv(k);
            if (!v || !v[0]) return cur;
            return std::clamp(static_cast<float>(std::atof(v)), lo, hi);
        };
        c.anchor_cap   = env_i("NEFON_FIXED_FRAME_ANCHOR",   c.anchor_cap,   16, 2048);
        c.gist_cap     = env_i("NEFON_FIXED_FRAME_GIST",     c.gist_cap,     64, 16384);
        c.recalled_cap = env_i("NEFON_FIXED_FRAME_RECALLED", c.recalled_cap, 0,  8192);
        c.bridge_cap   = env_i("NEFON_FIXED_FRAME_BRIDGE",   c.bridge_cap,   16, 4096);
        c.window_cap   = env_i("NEFON_FIXED_FRAME_WINDOW",   c.window_cap,   64, 32768);
        c.lambda_mass        = env_f("NEFON_FIXED_FRAME_LAMBDA",     c.lambda_mass,        0.0f, 2.0f);
        c.sharpness_mass_cap = env_f("NEFON_FIXED_FRAME_MASS_CAP",   c.sharpness_mass_cap, 2.0f, 1e6f);
        c.mass_bias_alpha    = env_f("NEFON_FIXED_FRAME_BIAS_ALPHA", c.mass_bias_alpha,    0.0f, 2.0f);
        c.mass_bias_max      = env_f("NEFON_FIXED_FRAME_BIAS_MAX",   c.mass_bias_max,      0.0f, 4.0f);

        // Optional total-cap override scales gist+window cleanly while staying 128-aligned.
        if (const char* cap_s = std::getenv("NEFON_FIXED_FRAME_CAP"); cap_s && cap_s[0]) {
            int target = std::clamp(std::atoi(cap_s), 512, 65536);
            target = ((target + 127) / 128) * 128;
            int fixed = c.anchor_cap + c.recalled_cap + c.bridge_cap;
            if (target > fixed + 128) {
                int rem = target - fixed;
                c.gist_cap   = ((rem * 3 / 5) / 16) * 16;
                c.gist_cap   = std::max(64, c.gist_cap);
                c.window_cap = std::max(64, rem - c.gist_cap);
            }
        }
        return c;
    }

    // Exact per-slot global KV + gist mass + logit bias VRAM footprint in bytes.
    static size_t bytes_per_slot(int n_global_layers, int n_kv_heads, int head_dim,
                                 const FixedFrameConfig& cfg, size_t elem_bytes = 2) {
        const size_t kv_bytes = 2ULL * static_cast<size_t>(n_global_layers) *
                                static_cast<size_t>(cfg.frame_cap()) *
                                static_cast<size_t>(n_kv_heads) *
                                static_cast<size_t>(head_dim) * elem_bytes;
        const size_t mass_bytes = static_cast<size_t>(n_global_layers) *
                                  static_cast<size_t>(n_kv_heads) *
                                  static_cast<size_t>(cfg.gist_cap) * sizeof(float);
        const size_t bias_bytes = static_cast<size_t>(cfg.frame_cap()) * sizeof(float);
        return kv_bytes + mass_bytes + bias_bytes;
    }
};

inline bool fixed_frame_env_enabled() {
    const char* v = std::getenv("NEFON_FIXED_FRAME_KV");
    if (v && v[0]) return std::atoi(v) != 0;
    const char* kv = std::getenv("NEFON_KV_CACHE");
    if (kv && (std::strcmp(kv, "fixed-frame") == 0 || std::strcmp(kv, "fixed_frame") == 0)) {
        return true;
    }
    return false;
}

// ============================================================================
// FixedFrameCursors: Per-slot cursor invariants across compaction, PHOTON,
// rewind, host prefix restore, and media-omission history rebinding.
// ============================================================================
struct FixedFrameCursors {
    int phys_pos = 0;               // Physical global frame position in [0, frame_cap]
    int64_t logical_pos = 0;        // Monotonic logical token count (matches slot_history.size())
    int64_t swa_pos = 0;            // Monotonic contiguous SWA ring position
    int photon_compressed_end = 0;  // Raw logical end offset of PHOTON-compressed prefix

    void reset() {
        phys_pos = 0;
        logical_pos = 0;
        swa_pos = 0;
        photon_compressed_end = 0;
    }

    bool is_compacted() const {
        return logical_pos > static_cast<int64_t>(phys_pos);
    }

    void on_append(int count) {
        if (count <= 0) return;
        phys_pos += count;
        logical_pos += static_cast<int64_t>(count);
        swa_pos += static_cast<int64_t>(count);
    }

    void on_photon_append(int m_out, int c_ratio, int raw_end) {
        if (m_out > 0) {
            phys_pos += m_out;
            swa_pos += static_cast<int64_t>(m_out);
            logical_pos += static_cast<int64_t>(m_out) * static_cast<int64_t>(std::max(1, c_ratio));
        }
        if (raw_end > photon_compressed_end) {
            photon_compressed_end = raw_end;
        }
    }

    void on_compact(int eff_bridge) {
        if (eff_bridge <= 0) return;
        phys_pos = std::max(0, phys_pos - eff_bridge);
        // logical_pos and swa_pos remain strictly monotonic across compaction.
    }

    bool can_rewind_to(int new_raw_pos, int cur_raw_pos, const FixedFrameConfig& cfg) const {
        if (new_raw_pos < 0 || new_raw_pos > cur_raw_pos) return false;
        const int trim = cur_raw_pos - new_raw_pos;
        const int new_phys = phys_pos - trim;
        if (new_phys < 0 || new_phys > phys_pos) return false;
        if (is_compacted() && new_phys < cfg.tail_start()) return false;
        if (new_raw_pos < photon_compressed_end) return false;
        return true;
    }

    void on_rewind_raw(int new_raw_pos, int cur_raw_pos) {
        const int trim = std::max(0, cur_raw_pos - new_raw_pos);
        phys_pos = std::max(0, phys_pos - trim);
        logical_pos = static_cast<int64_t>(std::max(0, new_raw_pos));
        swa_pos = std::max<int64_t>(phys_pos, swa_pos - static_cast<int64_t>(trim));
    }

    void on_rewind_phys(int new_phys) {
        const int clamped = std::clamp(new_phys, 0, phys_pos);
        const int trim = phys_pos - clamped;
        phys_pos = clamped;
        if (trim > 0) {
            logical_pos = std::max<int64_t>(phys_pos, logical_pos - static_cast<int64_t>(trim));
            swa_pos = std::max<int64_t>(phys_pos, swa_pos - static_cast<int64_t>(trim));
        }
    }

    void on_host_restore(int restored_phys, int64_t restored_raw_len) {
        phys_pos = std::max(0, restored_phys);
        logical_pos = std::max<int64_t>(phys_pos, restored_raw_len);
        swa_pos = static_cast<int64_t>(phys_pos);
        photon_compressed_end = 0;
    }

    void on_media_omit_rebind(int64_t new_raw_len, int64_t delta) {
        // Keep phys_pos and swa_pos untouched so Global frame & SWA relative window stay intact.
        logical_pos = std::max<int64_t>(0, new_raw_len);
        if (photon_compressed_end > 0) {
            photon_compressed_end = static_cast<int>(
                std::max<int64_t>(0, static_cast<int64_t>(photon_compressed_end) + delta));
        }
    }

    void on_session_restore(int restored_phys, int64_t restored_logical, int64_t restored_swa, int restored_photon_end) {
        phys_pos = std::max(0, restored_phys);
        logical_pos = std::max<int64_t>(phys_pos, restored_logical);
        swa_pos = std::max<int64_t>(0, restored_swa);
        photon_compressed_end = std::max(0, restored_photon_end);
    }
};

// ============================================================================
// FixedFrameSlotController: Engine-agnostic HTTP/batch-loop policy & [recalled]
// band manager (Sub-band 1 pinned tools + initial goal, Sub-band 2 conversation
// Orbital/Bloom recall + 20-file LRU ledger + -1e4f unused tail masking).
// ============================================================================
struct FixedFrameChatFraming {
    std::string sys_open;   // e.g. "<|start|>system<|message|>" or "<|im_start|>system\n"
    std::string sys_close;  // e.g. "<|eot|>" or "<|im_end|>\n"

    static FixedFrameChatFraming muse_glimmer() {
        return {"<|start|>system<|message|>", "<|eot|>"};
    }
    static FixedFrameChatFraming inkling2() {
        return {"<|message_system|><|content_text|>", "<|end_message|>"};
    }
    static FixedFrameChatFraming chatml() {
        return {"<|im_start|>system\n", "<|im_end|>\n"};
    }
};

struct FixedFrameSlotMeta {
    int pinned_tool_len = 0;
    std::unordered_set<std::string> rehydrated_syms;
    std::vector<std::string> known_files;
    int known_files_scan_end = 0;
    uint64_t last_files_hash = 0;

    void reset() {
        pinned_tool_len = 0;
        rehydrated_syms.clear();
        known_files.clear();
        known_files_scan_end = 0;
        last_files_hash = 0;
    }
};

class FixedFrameSlotController {
public:
    static constexpr size_t kMinBoilerplatePrefixHit = 128;
    static constexpr size_t kWarmPhotonMinDelta = 32768;
    static constexpr size_t kMaxKnownFiles = 20;

    using DecodeOneFn = std::function<std::string(int64_t)>;
    using EncodeFn    = std::function<std::vector<int64_t>(const std::string&)>;
    using RehydrateFn = std::function<void(int slot, const int64_t* toks, int count, int offset, bool mask_tail)>;

    explicit FixedFrameSlotController(int max_slots = 1,
                                      FixedFrameChatFraming framing = FixedFrameChatFraming::muse_glimmer())
        : slots_(static_cast<size_t>(std::max(1, max_slots))), framing_(std::move(framing)) {}

    void resize(int max_slots) {
        slots_.assign(static_cast<size_t>(std::max(1, max_slots)), FixedFrameSlotMeta{});
    }

    int max_slots() const { return static_cast<int>(slots_.size()); }
    const FixedFrameChatFraming& framing() const { return framing_; }

    FixedFrameSlotMeta& meta(int slot) { return slots_[static_cast<size_t>(slot)]; }
    const FixedFrameSlotMeta& meta(int slot) const { return slots_[static_cast<size_t>(slot)]; }

    void reset_slot(int slot) {
        if (slot >= 0 && slot < static_cast<int>(slots_.size())) {
            slots_[static_cast<size_t>(slot)].reset();
        }
    }

    // Shared warm-PHOTON policy: never 4x-pool fresh < 32K file reads / tool outputs on warm
    // fixed-frame slots (prevents blurring file paths and triggering re-read loops).
    static bool should_allow_warm_photon(size_t prefill_offset, size_t photon_delta) {
        return (prefill_offset == 0) || (photon_delta >= kWarmPhotonMinDelta);
    }

    // Shared slot-0 protection policy: always compare against logical history length (never
    // compacted physical slot_pos), and only allow host restore to preempt a live slot 0 when
    // host_snap_lcp exceeds slot0_logical (or slot 0 is stale).
    static bool is_slot0_protected(
        bool allow_elastic,
        bool slot0_occupied,
        bool slot0_stale,
        size_t slot0_logical,
        size_t prompt_len,
        bool prefer_host,
        size_t host_snap_lcp)
    {
        if (!allow_elastic || slot0_occupied || slot0_logical < 4096) return false;
        if (prompt_len >= 16384 && (slot0_stale || prompt_len > slot0_logical)) return false;
        if (prefer_host && host_snap_lcp >= 16384 && (slot0_stale || host_snap_lcp > slot0_logical)) return false;
        return true;
    }

    // Incremental per-slot 20-file LRU ledger scanned only over newly appended conversation tokens.
    void update_known_files(
        int slot,
        const std::vector<int64_t>& prompt_ids,
        int sys_end,
        int scan_to,
        const DecodeOneFn& decode_one)
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || sys_end <= 0) return;
        auto& sm = slots_[static_cast<size_t>(slot)];
        const int end_i = std::min(scan_to, static_cast<int>(prompt_ids.size()));
        if (end_i <= sys_end) return;
        int from_i = sm.known_files_scan_end;
        if (from_i < sys_end || from_i > end_i) from_i = sys_end;
        if (from_i >= end_i) return;
        // Scan incrementally in bounded 32K slices so each conversation token is decoded at most once.
        const int slice_end = std::min(end_i, from_i + 32768);
        std::string chunk;
        chunk.reserve(static_cast<size_t>(slice_end - from_i) * 4);
        for (int i = from_i; i < slice_end; ++i) {
            chunk += decode_one(prompt_ids[static_cast<size_t>(i)]);
        }
        sm.known_files_scan_end = slice_end;
        const auto newly_seen = hf::extract_recent_file_paths(chunk, kMaxKnownFiles);
        for (const auto& p : newly_seen) {
            const std::string norm = hf::normalize_whole_symbol(p);
            sm.known_files.erase(
                std::remove_if(sm.known_files.begin(), sm.known_files.end(),
                               [&](const std::string& e) { return hf::normalize_whole_symbol(e) == norm; }),
                sm.known_files.end());
            sm.known_files.push_back(p);
        }
        if (sm.known_files.size() > kMaxKnownFiles) {
            sm.known_files.erase(
                sm.known_files.begin(),
                sm.known_files.begin() + static_cast<ptrdiff_t>(sm.known_files.size() - kMaxKnownFiles));
        }
    }

    // Hash-deduplicated Sub-band 2 refresh of `[Known workspace files from this session: ...]`.
    bool refresh_known_files_subband2(
        int slot,
        const FixedFrameConfig& cfg,
        int slot_phys_pos,
        int sys_end,
        size_t hit_lcp,
        const EncodeFn& encode,
        const RehydrateFn& rehydrate)
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return false;
        auto& sm = slots_[static_cast<size_t>(slot)];
        const int evict_end = static_cast<int>(hit_lcp) - cfg.window_cap;
        const int pin_len = sm.pinned_tool_len;
        if (sys_end <= 0 || evict_end <= sys_end || sm.known_files.empty() ||
            slot_phys_pos < cfg.recalled_start() + pin_len ||
            cfg.recalled_cap - pin_len < 64) {
            return false;
        }
        std::string fline = framing_.sys_open + "[Known workspace files from this session: ";
        uint64_t fh = 14695981039346656037ULL;
        for (size_t pi = 0; pi < sm.known_files.size(); ++pi) {
            if (pi > 0) fline += ", ";
            fline += sm.known_files[pi];
            for (unsigned char ch : sm.known_files[pi]) { fh ^= ch; fh *= 1099511628211ULL; }
            fh ^= 0xffULL; fh *= 1099511628211ULL;
        }
        fline += "]" + framing_.sys_close;
        if (fh == sm.last_files_hash) return false;
        sm.last_files_hash = fh;
        const auto ftoks = encode(fline);
        const int flen = std::min(static_cast<int>(ftoks.size()), cfg.recalled_cap - pin_len);
        if (flen <= 0) return false;
        rehydrate(slot, ftoks.data(), flen, pin_len, /*mask_tail=*/true);
        return true;
    }

    // Pin Sub-band 1 `[0, pin_len)` with a caller-formatted native tool block + optional
    // initial user goal excerpt, masking any unused tail with -1e4f.
    int pin_subband1(
        int slot,
        const FixedFrameConfig& cfg,
        const std::string& tool_block_body,
        const std::string& initial_user_goal,
        const EncodeFn& encode,
        const RehydrateFn& rehydrate)
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || cfg.recalled_cap < 128) return 0;
        const int max_pin_toks = std::min(std::max(256, (cfg.recalled_cap * 3) / 5), cfg.recalled_cap - 128);
        if (max_pin_toks < 64) return 0;
        if (tool_block_body.empty() && initial_user_goal.empty()) return 0;

        std::string combined = framing_.sys_open;
        if (!tool_block_body.empty()) {
            combined += tool_block_body;
        }
        if (!initial_user_goal.empty()) {
            if (!tool_block_body.empty()) combined += "\n\n";
            combined += "[Initial user request for this session]\n";
            combined += initial_user_goal;
        }
        combined += framing_.sys_close;

        const auto pin_toks = encode(combined);
        if (pin_toks.empty()) return 0;
        const int pin_len = std::min(static_cast<int>(pin_toks.size()), max_pin_toks);
        rehydrate(slot, pin_toks.data(), pin_len, /*offset=*/0, /*mask_tail=*/true);
        slots_[static_cast<size_t>(slot)].pinned_tool_len = pin_len;
        return pin_len;
    }

    // Cold/post-restore Orbital rehydration: preserves Sub-band 1 and fills Sub-band 2
    // strictly from evicted CONVERSATION turns `[sys_end, exclude_after)` (never bare
    // system instructions).
    void rehydrate_cold(
        int slot,
        const FixedFrameConfig& cfg,
        const std::vector<int64_t>& prompt_ids,
        int sys_end,
        const DecodeOneFn& decode_one,
        const EncodeFn& encode,
        const RehydrateFn& rehydrate,
        const std::vector<std::string>* bloom_boost_symbols = nullptr)
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
        if (cfg.recalled_cap <= 0 || prompt_ids.size() <= static_cast<size_t>(cfg.frame_cap())) return;
        auto& sm = slots_[static_cast<size_t>(slot)];
        const int tool_len = std::clamp(sm.pinned_tool_len, 0, cfg.recalled_cap);
        const int dyn_cap = cfg.recalled_cap - tool_len;
        if (dyn_cap < 64) return;

        const int n_tok = static_cast<int>(prompt_ids.size());
        const int64_t exclude_after = std::max<int64_t>(0, static_cast<int64_t>(n_tok) - cfg.window_cap);
        if (sys_end >= exclude_after) return;

        std::string recent_files_line;
        {
            const int scan_from = std::max(sys_end, static_cast<int>(exclude_after) - 8192);
            std::string conv_tail;
            conv_tail.reserve(static_cast<size_t>(std::max(0, static_cast<int>(exclude_after) - scan_from)) * 4);
            for (int i = scan_from; i < static_cast<int>(exclude_after); ++i) {
                conv_tail += decode_one(prompt_ids[static_cast<size_t>(i)]);
            }
            const auto paths = hf::extract_recent_file_paths(conv_tail, 16);
            if (!paths.empty()) {
                recent_files_line = "[Recent workspace files: ";
                for (size_t pi = 0; pi < paths.size(); ++pi) {
                    if (pi > 0) recent_files_line += ", ";
                    recent_files_line += paths[pi];
                }
                recent_files_line += "]\n";
            }
        }

        const int tail_len = std::min(512, std::max(64, cfg.window_cap / 2));
        const int query_start = std::max(0, n_tok - tail_len);
        std::string query_text;
        query_text.reserve(static_cast<size_t>(n_tok - query_start) * 4 + 256);
        std::vector<int64_t> query_toks(prompt_ids.begin() + query_start, prompt_ids.end());
        for (int i = query_start; i < n_tok; ++i) {
            query_text += decode_one(prompt_ids[static_cast<size_t>(i)]);
        }
        if (bloom_boost_symbols != nullptr && !bloom_boost_symbols->empty()) {
            query_text += '\n';
            for (const auto& sym : *bloom_boost_symbols) {
                query_text += sym;
                query_text += ' ';
            }
        }

        hf::OrbitalMemoryStore store;
        const int step = 192;
        for (int off = sys_end; off < exclude_after; off += step) {
            const int end = std::min(static_cast<int>(exclude_after), off + step);
            std::string ptext;
            ptext.reserve(static_cast<size_t>(end - off) * 4);
            std::vector<int64_t> ptoks(prompt_ids.begin() + off, prompt_ids.begin() + end);
            for (int i = off; i < end; ++i) {
                ptext += decode_one(prompt_ids[static_cast<size_t>(i)]);
            }
            store.add_passage(std::move(ptext), std::move(ptoks), off);
        }
        const auto plan = store.rehydrate_for_query(query_text, dyn_cap - 48, exclude_after, query_toks);
        if (plan.total_tokens > 0 || !recent_files_line.empty()) {
            const auto hdr = encode(framing_.sys_open + recent_files_line + "[Recalled earlier conversation]\n");
            const auto ftr = encode("\n" + framing_.sys_close);
            std::vector<int64_t> wrapped;
            wrapped.reserve(static_cast<size_t>(dyn_cap));
            wrapped.insert(wrapped.end(), hdr.begin(), hdr.end());
            const int max_body = std::max(0, dyn_cap - static_cast<int>(hdr.size() + ftr.size()));
            const int take_body = std::min(plan.total_tokens, max_body);
            wrapped.insert(wrapped.end(), plan.tokens.begin(), plan.tokens.begin() + take_body);
            wrapped.insert(wrapped.end(), ftr.begin(), ftr.end());
            rehydrate(slot, wrapped.data(), static_cast<int>(wrapped.size()), tool_len, /*mask_tail=*/true);

            sm.rehydrated_syms.clear();
            std::string rtext;
            rtext.reserve(static_cast<size_t>(take_body) * 4);
            for (int i = 0; i < take_body; ++i) rtext += decode_one(plan.tokens[static_cast<size_t>(i)]);
            for (auto& sym : hf::extract_whole_symbols(rtext, 512)) {
                sm.rehydrated_syms.insert(std::move(sym));
            }
        }
    }

    // Warm-turn targeted Bloom recall into Sub-band 2 `[pinned_tool_len, recalled_cap)`:
    // strictly scoped to evicted conversation ranges `[sys_end, hit_lcp)` so unrelated
    // system-prompt memories never enter `[recalled]`.
    bool rehydrate_warm_bloom(
        int slot,
        const FixedFrameConfig& cfg,
        const hf::WholeSymbolBloom& bloom,
        const std::vector<int64_t>& prompt_ids,
        int sys_end,
        size_t hit_lcp,
        const std::vector<std::string>& esc_syms,
        std::atomic<uint64_t>& fp_cnt,
        const DecodeOneFn& decode_one,
        const EncodeFn& encode,
        const RehydrateFn& rehydrate)
    {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || esc_syms.empty()) return false;
        auto& sm = slots_[static_cast<size_t>(slot)];
        const int pin_len = std::clamp(sm.pinned_tool_len, 0, cfg.recalled_cap);
        const int dyn_cap = cfg.recalled_cap - pin_len;
        if (dyn_cap < 64) return false;

        std::vector<std::string> new_syms;
        new_syms.reserve(esc_syms.size());
        for (const auto& s : esc_syms) {
            const std::string norm = hf::normalize_whole_symbol(s);
            if (!norm.empty() && sm.rehydrated_syms.count(norm) == 0) {
                new_syms.push_back(norm);
            }
        }
        if (new_syms.empty()) return false;

        int warm_cap = std::min(dyn_cap, 384);
        if (const char* ew = std::getenv("NEFON_BLOOM_WARM_REHYDRATE_CAP"); ew && ew[0] != '\0') {
            warm_cap = std::clamp(std::atoi(ew), 64, dyn_cap);
        }

        std::vector<std::pair<int, int>> conv_ranges;
        conv_ranges.reserve(bloom.compressed_ranges().size());
        for (const auto& iv : bloom.compressed_ranges()) {
            const int b = std::max(iv.first, sys_end);
            if (iv.second > b) conv_ranges.emplace_back(b, iv.second);
        }
        if (conv_ranges.empty()) return false;

        const auto conv_hdr = encode(framing_.sys_open + "[Recalled earlier context]\n");
        const auto ref_ftr = encode("\n" + framing_.sys_close);
        const int frame_overhead = static_cast<int>(conv_hdr.size() + ref_ftr.size());
        const int body_cap = std::max(32, warm_cap - frame_overhead);

        const auto spans = hf::verify_and_locate_compressed_symbol_spans(
            prompt_ids.data(),
            static_cast<int>(hit_lcp),
            decode_one,
            conv_ranges,
            new_syms,
            /*halo_tokens=*/48,
            /*max_total_tokens=*/body_cap);
        if (spans.empty()) {
            fp_cnt.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        std::string recent_files_line;
        if (!sm.known_files.empty()) {
            recent_files_line = "[Known workspace files from this session: ";
            for (size_t pi = 0; pi < sm.known_files.size(); ++pi) {
                if (pi > 0) recent_files_line += ", ";
                recent_files_line += sm.known_files[pi];
            }
            recent_files_line += "]\n";
        } else if (static_cast<int>(hit_lcp) > sys_end) {
            const int evict_end = std::max(sys_end, static_cast<int>(hit_lcp) - cfg.window_cap);
            if (evict_end > sys_end) {
                const int scan_from = std::max(sys_end, evict_end - 8192);
                std::string conv_tail;
                conv_tail.reserve(static_cast<size_t>(evict_end - scan_from) * 4);
                for (int i = scan_from; i < evict_end; ++i) {
                    conv_tail += decode_one(prompt_ids[static_cast<size_t>(i)]);
                }
                const auto paths = hf::extract_recent_file_paths(conv_tail, 12);
                if (!paths.empty()) {
                    recent_files_line = "[Recent workspace files: ";
                    for (size_t pi = 0; pi < paths.size(); ++pi) {
                        if (pi > 0) recent_files_line += ", ";
                        recent_files_line += paths[pi];
                    }
                    recent_files_line += "]\n";
                }
            }
        }
        const auto hdr = recent_files_line.empty()
            ? conv_hdr
            : encode(framing_.sys_open + recent_files_line + "[Recalled earlier context]\n");
        std::vector<int64_t> rehyd_toks;
        rehyd_toks.reserve(static_cast<size_t>(warm_cap));
        rehyd_toks.insert(rehyd_toks.end(), hdr.begin(), hdr.end());
        const int max_end = std::max(static_cast<int>(hdr.size()), warm_cap - static_cast<int>(ref_ftr.size()));
        for (const auto& iv : spans) {
            const int b = std::clamp(iv.first, 0, static_cast<int>(prompt_ids.size()));
            const int e = std::clamp(iv.second, b, static_cast<int>(prompt_ids.size()));
            for (int i = b; i < e && static_cast<int>(rehyd_toks.size()) < max_end; ++i) {
                rehyd_toks.push_back(prompt_ids[static_cast<size_t>(i)]);
            }
            if (static_cast<int>(rehyd_toks.size()) >= max_end) break;
        }
        if (rehyd_toks.size() <= hdr.size()) return false;
        rehyd_toks.insert(rehyd_toks.end(), ref_ftr.begin(), ref_ftr.end());

        rehydrate(slot, rehyd_toks.data(), static_cast<int>(rehyd_toks.size()), pin_len, /*mask_tail=*/true);
        if (sm.rehydrated_syms.size() > 1024) sm.rehydrated_syms.clear();
        std::string rtext;
        rtext.reserve(rehyd_toks.size() * 4);
        for (int64_t tid : rehyd_toks) rtext += decode_one(tid);
        for (auto& sym : hf::extract_whole_symbols(rtext, 256)) {
            sm.rehydrated_syms.insert(std::move(sym));
        }
        for (const auto& ns : new_syms) sm.rehydrated_syms.insert(ns);
        return true;
    }

    // Index a slot's evicted/compressed ranges into its WholeSymbolBloom, excluding symbols
    // already verbatim in the head [0, 512) and recent tail [n - 2048, n).
    static void index_bloom_spill(
        hf::WholeSymbolBloom& bloom,
        const std::vector<int64_t>& prompt_ids,
        const DecodeOneFn& decode_one)
    {
        if (!hf::bloom_spill_guard_enabled() || !bloom.has_evictions() || prompt_ids.empty()) return;
        const int n_tok = static_cast<int>(prompt_ids.size());
        std::unordered_set<std::string> kept_syms;
        auto collect_kept = [&](int b, int e) {
            b = std::clamp(b, 0, n_tok);
            e = std::clamp(e, b, n_tok);
            if (b >= e) return;
            std::string txt;
            txt.reserve(static_cast<size_t>(e - b) * 4);
            for (int i = b; i < e; ++i) txt += decode_one(prompt_ids[static_cast<size_t>(i)]);
            for (auto& s : hf::extract_whole_symbols(txt, 512)) kept_syms.insert(std::move(s));
        };
        collect_kept(0, std::min(512, n_tok));
        collect_kept(std::max(0, n_tok - 2048), n_tok);

        for (const auto& r : bloom.compressed_ranges()) {
            const int r0 = std::clamp(r.first, 0, n_tok);
            const int r1 = std::clamp(r.second, r0, n_tok);
            if (r1 <= r0) continue;
            std::string txt;
            txt.reserve(static_cast<size_t>(r1 - r0) * 4);
            for (int i = r0; i < r1; ++i) txt += decode_one(prompt_ids[static_cast<size_t>(i)]);
            (void)bloom.insert_text(txt, &kept_syms, 512);
        }
    }

private:
    std::vector<FixedFrameSlotMeta> slots_;
    FixedFrameChatFraming framing_;
};

} // namespace fixed_frame
} // namespace hf
